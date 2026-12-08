// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <baremetal/archive.h>
#include <baremetal/device.h>

#include "json_write.h"
#include "patch_test.h"

// The constant the kernel source carries, and the value it adds after the
// product. The edited archive replaces the constant with one a caller names;
// the control keeps both, which is what its outputs are checked against.
#define KERNEL_FACTOR 3.14159f
#define KERNEL_ADDEND 2.71828f

// The bytes of the kernel's 3.14159f constant in the order the file holds
// them, which are the bytes a run searches for.
static const unsigned char literal_bytes[4] = {0xd0, 0x0f, 0x49, 0x40};

// The entry point the control is compiled under. Metal hands back the same
// MTLFunction for the same source and options while an earlier one is alive,
// even from a new MTLLibrary, and a function keeps the pipeline state it was
// first given; the control's own name gives it a source, a function and an
// archive key of its own. The longer name moves __compute and grows the
// archive's __GPU_LD_MD, so the two archives differ in layout as well as in the
// replaced bytes.
#define CONTROL_KERNEL "scale_unedited"

// The section of the GPU slice that holds the kernel's machine code and the
// constants it reads beside it.
static const char compute_segment[] = "__TEXT";
static const char compute_section[] = "__compute";

// Threads one threadgroup of the dispatch holds. 256 divides the element count
// exactly, so no threadgroup runs partly filled.
#define THREADS_PER_GROUP 256

// Dispatches one run makes: the edited archive and the control.
#define DISPATCH_COUNT 2u

#define MH_MAGIC_64 0xfeedfacfu
#define LC_SEGMENT_64 0x19u
#define MACH_HEADER_64_BYTES 32u
#define MACH_SEGMENT_64_BYTES 72u
#define MACH_SECTION_64_BYTES 80u
#define MACH_NAME_BYTES 16u

static uint32_t read_u32(const unsigned char *at)
{
    uint32_t value = 0;
    memcpy(&value, at, sizeof value);
    return value;
}

static uint64_t read_u64(const unsigned char *at)
{
    uint64_t value = 0;
    memcpy(&value, at, sizeof value);
    return value;
}

// Copies a name field, which fills its sixteen bytes and carries no terminator
// when it uses all of them, out as a string.
static void copy_name(char *out, size_t capacity, const unsigned char *field)
{
    size_t length = 0;
    while (length < MACH_NAME_BYTES && field[length] != '\0' &&
           length + 1 < capacity) {
        out[length] = (char)field[length];
        length++;
    }
    out[length] = '\0';
}

// Finds the section of the object at the start of the __compute section that
// holds offset, counted from the start of that object. The object is a 64-bit
// Mach-O header of its own, so its section headers sit inside the bytes of the
// archive and nothing in the archive API walks them.
//
// Returns 1 and fills name when a section covers offset, and 0 when the bytes
// there are not a 64-bit Mach-O header or no section does.
static int find_nested_section(const unsigned char *object, size_t size,
                               uint64_t offset, char *name, size_t capacity)
{
    if (object == NULL || name == NULL || size < MACH_HEADER_64_BYTES ||
        read_u32(object) != MH_MAGIC_64) {
        return 0;
    }

    uint32_t command_count = read_u32(object + 16);
    uint32_t commands_size = read_u32(object + 20);
    if (commands_size > size - MACH_HEADER_64_BYTES) {
        return 0;
    }

    size_t at = MACH_HEADER_64_BYTES;
    for (uint32_t i = 0; i < command_count; i++) {
        if (at + 8 > size) {
            return 0;
        }
        uint32_t command = read_u32(object + at);
        uint32_t command_size = read_u32(object + at + 4);
        if (command_size < 8 || command_size > size - at) {
            return 0;
        }

        if (command == LC_SEGMENT_64 && command_size >= MACH_SEGMENT_64_BYTES) {
            uint32_t section_count = read_u32(object + at + 64);
            size_t section_at = at + MACH_SEGMENT_64_BYTES;
            for (uint32_t s = 0; s < section_count; s++) {
                if (at + command_size - section_at < MACH_SECTION_64_BYTES) {
                    return 0;
                }
                uint64_t section_offset = read_u32(object + section_at + 48);
                uint64_t section_size = read_u64(object + section_at + 40);
                if (section_offset <= size &&
                    section_size <= size - section_offset &&
                    offset >= section_offset &&
                    offset - section_offset < section_size) {
                    char segment[BM_PATCH_SECTION_BYTES];
                    char section[BM_PATCH_SECTION_BYTES];
                    copy_name(segment, sizeof segment, object + section_at + 16);
                    copy_name(section, sizeof section, object + section_at);
                    snprintf(name, capacity, "%s,%s", segment, section);
                    return 1;
                }
                section_at += MACH_SECTION_64_BYTES;
            }
        }
        at += command_size;
    }
    return 0;
}

bm_patch_literal bm_patch_find_literal(const unsigned char *bytes, size_t size)
{
    bm_patch_literal found;
    memset(&found, 0, sizeof found);

    if (bytes == NULL || size < sizeof literal_bytes) {
        return found;
    }
    for (size_t at = 0; at <= size - sizeof literal_bytes; at++) {
        if (memcmp(bytes + at, literal_bytes, sizeof literal_bytes) != 0) {
            continue;
        }
        found.total++;
        if (found.count < BM_PATCH_MAX_MATCHES) {
            found.offsets[found.count] = at;
            found.count++;
        }
    }
    return found;
}

bm_patch_verdict bm_patch_literal_verdict(size_t matches)
{
    return matches == 1 ? BM_PATCH_NO_VERDICT : BM_PATCH_LITERAL_NOT_UNIQUE;
}

// The value of index * value + addend computed in one fused multiply-add.
static float reference_fma(uint64_t index, float value)
{
    return fmaf((float)index, value, KERNEL_ADDEND);
}

// The same value with the product rounded to float before the sum. The product
// is stored before it is added, so a compiler cannot fuse the two operations
// and change which way the result rounds.
static float reference_steps(uint64_t index, float value)
{
    volatile float product = (float)index * value;
    return product + KERNEL_ADDEND;
}

// Two NaNs hold no value to compare, so a run that writes NaN over the constant
// stays checkable: an output that is NaN where the reference is NaN is the
// output the reference predicts.
static int same_value(float output, float expected)
{
    return output == expected || (isnan(output) && isnan(expected));
}

static float reference_value(bm_patch_reference reference, uint64_t index,
                             float value)
{
    return reference == BM_PATCH_REFERENCE_MUL_ADD ? reference_steps(index, value)
                                                   : reference_fma(index, value);
}

static bm_patch_check compare_outputs(const float *outputs, uint32_t count,
                                      float value)
{
    uint64_t fma = 0;
    uint64_t steps = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (!same_value(outputs[i], reference_fma(i, value))) {
            fma++;
        }
        if (!same_value(outputs[i], reference_steps(i, value))) {
            steps++;
        }
    }

    bm_patch_check result;
    memset(&result, 0, sizeof result);
    result.reference =
        fma <= steps ? BM_PATCH_REFERENCE_FMA : BM_PATCH_REFERENCE_MUL_ADD;
    result.mismatches = fma <= steps ? fma : steps;

    for (uint32_t i = 0; result.mismatches > 0 && i < count &&
                         result.first_count < BM_PATCH_MAX_MISMATCHES;
         i++) {
        float expected = reference_value(result.reference, i, value);
        if (!same_value(outputs[i], expected)) {
            bm_patch_mismatch *entry = &result.first[result.first_count++];
            entry->index = i;
            entry->expected = expected;
            entry->actual = outputs[i];
        }
    }
    return result;
}

static int same_outputs(const float *one, const float *other, uint32_t count)
{
    for (uint32_t i = 0; i < count; i++) {
        if (!same_value(one[i], other[i])) {
            return 0;
        }
    }
    return 1;
}

void bm_patch_judge(const float *edited, const float *control, uint32_t count,
                    float value, bm_patch_judgement *out)
{
    out->edited = compare_outputs(edited, count, value);
    out->control = compare_outputs(control, count, KERNEL_FACTOR);

    // The control is what shows the outputs a pipeline built from the unedited
    // bytes produces, so neither verdict stands on a control that did not
    // produce them: a pipeline that ran the edited bytes for both archives
    // gives identical outputs, and they are not the unedited ones.
    if (out->edited.mismatches == 0 && out->control.mismatches == 0) {
        out->verdict = BM_PATCH_EDITED_CODE_RAN;
    } else if (out->control.mismatches == 0 &&
               same_outputs(edited, control, count)) {
        out->verdict = BM_PATCH_ORIGINAL_CODE_RAN;
    } else {
        out->verdict = BM_PATCH_NO_VERDICT;
    }
}

// The SIP state this run ran under, read rather than assumed: a run under a
// disabled SIP says nothing about one under an enabled SIP.
static void read_sip(char *out, size_t capacity)
{
    snprintf(out, capacity, "unknown");

    FILE *status = popen("/usr/bin/csrutil status 2>/dev/null", "r");
    if (status == NULL) {
        return;
    }
    char text[512];
    size_t used = fread(text, 1, sizeof text - 1, status);
    text[used] = '\0';
    int closed = pclose(status);
    (void)closed;

    if (strstr(text, "status: enabled") != NULL) {
        snprintf(out, capacity, "enabled");
    } else if (strstr(text, "status: disabled") != NULL) {
        snprintf(out, capacity, "disabled");
    }
}

static void set_message(const bm_patch_options *options, const char *text)
{
    // The first failure is the one worth printing: a later step that could not
    // run because of it says less than the step that stopped the run.
    if (options->message == NULL || options->message_size == 0 ||
        options->message[0] != '\0') {
        return;
    }
    snprintf(options->message, options->message_size, "%s", text);
}

// Files one run writes and removes. A path the run did not create, such as the
// archive a caller named, is never on this list.
typedef struct temp_files {
    char paths[3][BM_PATCH_PATH_BYTES];
    size_t count;
} temp_files;

static int temp_add(temp_files *files, char *out)
{
    if (files->count >= sizeof files->paths / sizeof files->paths[0]) {
        return 0;
    }

    const char *directory = getenv("TMPDIR");
    if (directory == NULL) {
        directory = "/tmp";
    }
    size_t length = strlen(directory);
    int written;
    if (length > 0 && directory[length - 1] == '/') {
        written =
            snprintf(out, BM_PATCH_PATH_BYTES, "%sbm-patch-test-XXXXXX", directory);
    } else {
        written = snprintf(out, BM_PATCH_PATH_BYTES, "%s/bm-patch-test-XXXXXX",
                           directory);
    }
    if (written < 0 || (size_t)written >= BM_PATCH_PATH_BYTES) {
        return 0;
    }

    int descriptor = mkstemp(out);
    if (descriptor < 0) {
        out[0] = '\0';
        return 0;
    }
    close(descriptor);
    snprintf(files->paths[files->count], BM_PATCH_PATH_BYTES, "%s", out);
    files->count++;
    return 1;
}

static void temp_remove(temp_files *files)
{
    for (size_t i = 0; i < files->count; i++) {
        unlink(files->paths[i]);
    }
    files->count = 0;
}

static int is_name_byte(char byte)
{
    return (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') ||
           (byte >= '0' && byte <= '9') || byte == '_';
}

int bm_patch_function_name_valid(const char *name)
{
    if (name == NULL || name[0] == '\0' || (name[0] >= '0' && name[0] <= '9')) {
        return 0;
    }
    size_t length = 0;
    for (; name[length] != '\0'; length++) {
        if (!is_name_byte(name[length]) ||
            length + 1 >= BM_PATCH_FUNCTION_BYTES) {
            return 0;
        }
    }
    return 1;
}

// Replaces every whole-word occurrence of the kernel's entry point in source
// with name, writing the result to out when it is not null, and returns how
// many there were.
static size_t rename_entry_point(const char *source, const char *name, char *out)
{
    const size_t from = sizeof BM_PATCH_KERNEL - 1;
    const size_t to = strlen(name);
    size_t count = 0;
    size_t written = 0;

    for (size_t at = 0; source[at] != '\0';) {
        int match = strncmp(source + at, BM_PATCH_KERNEL, from) == 0 &&
                    (at == 0 || !is_name_byte(source[at - 1])) &&
                    !is_name_byte(source[at + from]);
        if (match) {
            if (out != NULL) {
                memcpy(out + written, name, to);
            }
            written += to;
            at += from;
            count++;
            continue;
        }
        if (out != NULL) {
            out[written] = source[at];
        }
        written++;
        at++;
    }
    if (out != NULL) {
        out[written] = '\0';
    }
    return count;
}

// The source with its entry point renamed to name, which the caller frees, or
// null with the message set when the source never names its entry point or the
// copy cannot be allocated.
static char *renamed_source(const bm_patch_options *options, const char *source,
                            const char *name)
{
    size_t matches = rename_entry_point(source, name, NULL);
    if (matches == 0) {
        set_message(options, "the source does not name its entry point");
        return NULL;
    }
    size_t length = strlen(source) - matches * (sizeof BM_PATCH_KERNEL - 1) +
                    matches * strlen(name);
    char *renamed = malloc(length + 1);
    if (renamed == NULL) {
        set_message(options, "the renamed source cannot be allocated");
        return NULL;
    }
    rename_entry_point(source, name, renamed);
    return renamed;
}

static NSString *renamed_string(const bm_patch_options *options,
                                NSString *source, const char *name)
{
    char *renamed = renamed_source(options, source.UTF8String, name);
    if (renamed == NULL) {
        return nil;
    }
    NSString *result = [NSString stringWithUTF8String:renamed];
    free(renamed);
    return result;
}

// Writes the kernel source to path with the control's entry point name in it,
// so the control archive and the library built for it carry a function of
// their own.
static bm_status write_control_source(const bm_patch_options *options,
                                      const char *path)
{
    FILE *file = fopen(options->source_path, "rb");
    if (file == NULL) {
        set_message(options, "the source cannot be read");
        return BM_ERR_READ;
    }
    long size = -1;
    if (fseek(file, 0, SEEK_END) == 0) {
        size = ftell(file);
    }
    if (size < 0 || fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        set_message(options, "the source cannot be read");
        return BM_ERR_READ;
    }

    size_t capacity = (size_t)size;
    char *source = malloc(capacity + 1);
    if (source == NULL) {
        fclose(file);
        return BM_ERR_MEMORY;
    }
    size_t used = fread(source, 1, capacity, file);
    fclose(file);
    source[used] = '\0';

    char *renamed = renamed_source(options, source, CONTROL_KERNEL);
    free(source);
    if (renamed == NULL) {
        return BM_ERR_ARG;
    }

    bm_status status = BM_OK;
    FILE *out = fopen(path, "wb");
    if (out == NULL) {
        status = BM_ERR_WRITE;
    } else {
        size_t length = strlen(renamed);
        if (fwrite(renamed, 1, length, out) != length) {
            status = BM_ERR_WRITE;
        }
        if (fclose(out) != 0) {
            status = BM_ERR_WRITE;
        }
    }
    free(renamed);
    if (status != BM_OK) {
        set_message(options, "the control source cannot be written");
    }
    return status;
}

// Compiles source_path into a new archive at path under function, keeping the
// message Metal gave when it does not.
static bm_status compile_archive(const bm_patch_options *options,
                                 const char *source_path, const char *function,
                                 const char *path)
{
    char message[BM_PATCH_ERROR_BYTES];
    message[0] = '\0';

    bm_status status = bm_archive_compile(source_path, function, path, message,
                                          sizeof message);
    if (status != BM_OK) {
        set_message(options, message[0] != '\0' ? message
                                                : bm_status_str(status));
    }
    return status;
}

bm_status bm_patch_replace_literal(bm_archive *archive, float value,
                                   bm_patch_report *report)
{
    if (archive == NULL || report == NULL) {
        return BM_ERR_ARG;
    }
    bm_archive_section *compute =
        bm_archive_find_section(archive, compute_segment, compute_section);
    if (compute == NULL) {
        return BM_ERR_FORMAT;
    }

    report->literal_searched = 1;
    report->matches = bm_patch_find_literal(archive->bytes + compute->file_offset,
                                           (size_t)compute->size);
    if (bm_patch_literal_verdict(report->matches.total) != BM_PATCH_NO_VERDICT) {
        return BM_OK;
    }

    uint64_t offset = report->matches.offsets[0];
    report->literal_found = 1;
    report->literal_offset = offset;
    report->literal_file_offset = compute->file_offset + offset;

    // The bytes the archive carries are the evidence for the value it held, so
    // the report reads them instead of assuming the constant in the source.
    float held = 0;
    memcpy(&held, archive->bytes + report->literal_file_offset, sizeof held);
    report->old_value = held;

    find_nested_section(archive->bytes + compute->file_offset,
                        (size_t)compute->size, offset, report->literal_section,
                        sizeof report->literal_section);

    return bm_archive_patch(archive, compute_segment, compute_section, offset,
                            &value, sizeof value);
}

// Replaces the kernel's constant in the archive just compiled at path, leaving
// the report holding where the bytes were and what they held.
static bm_status patch_archive(const bm_patch_options *options, const char *path,
                               bm_patch_report *report)
{
    bm_archive archive;
    bm_status status = bm_archive_open(path, &archive);
    if (status != BM_OK) {
        set_message(options, "the archive Metal wrote cannot be read back");
        return status;
    }

    status = bm_patch_replace_literal(&archive, options->value, report);
    if (status == BM_ERR_FORMAT) {
        set_message(options, "the archive holds no __TEXT,__compute section");
    } else if (status != BM_OK) {
        set_message(options, "the constant cannot be replaced in place");
    } else if (report->literal_found) {
        status = bm_archive_write(&archive, path);
        if (status != BM_OK) {
            set_message(options, "the patched archive cannot be written");
        }
    }
    bm_archive_close(&archive);
    return status;
}

// Builds the two archives the run loads: the control, compiled from the source
// with its entry point renamed, and the edited one, either compiled from the
// source and patched here or the file a caller named.
static bm_status prepare_archives(const bm_patch_options *options,
                                  bm_patch_report *report, temp_files *temps,
                                  char *control_source_path, char *control_path,
                                  char *edited_path)
{
    if (!temp_add(temps, control_source_path)) {
        set_message(options, "no temporary file can be created");
        return BM_ERR_WRITE;
    }
    bm_status status = write_control_source(options, control_source_path);
    if (status != BM_OK) {
        return status;
    }

    if (!temp_add(temps, control_path)) {
        set_message(options, "no temporary file can be created");
        return BM_ERR_WRITE;
    }
    status = compile_archive(options, control_source_path, CONTROL_KERNEL,
                             control_path);
    if (status != BM_OK) {
        return status;
    }

    if (options->archive_path != NULL) {
        snprintf(edited_path, BM_PATCH_PATH_BYTES, "%s", options->archive_path);
        snprintf(report->archive, sizeof report->archive, "%s",
                 options->archive_path);
        return BM_OK;
    }

    if (!temp_add(temps, edited_path)) {
        set_message(options, "no temporary file can be created");
        return BM_ERR_WRITE;
    }
    status = compile_archive(options, options->source_path, BM_PATCH_KERNEL,
                             edited_path);
    if (status != BM_OK) {
        return status;
    }
    return patch_archive(options, edited_path, report);
}

static void set_error(bm_patch_report *report, NSError *error)
{
    if (error == nil) {
        return;
    }
    report->error = 1;

    const char *domain = error.domain.UTF8String;
    snprintf(report->error_domain, sizeof report->error_domain, "%s",
             domain != NULL ? domain : "");
    report->error_code = (long)error.code;

    const char *description = error.localizedDescription.UTF8String;
    snprintf(report->error_description, sizeof report->error_description, "%s",
             description != NULL ? description : "");
}

// The pipeline for function, built with the fail-on-miss option from the one
// archive it is handed. The option proves only that the archive holds a
// pipeline under the function's key: Metal keeps a pipeline state with the
// MTLFunction, shared by the functions of one MTLLibrary, and a function that
// already has one gets it back from any archive holding that key. A run builds
// each archive's pipeline from a library of its own, used once, and proves
// which bytes ran by the outputs rather than by this call.
static id<MTLComputePipelineState>
new_pipeline(id<MTLDevice> device, id<MTLFunction> function,
             id<MTLBinaryArchive> archive, NSError **error)
{
    MTLComputePipelineDescriptor *descriptor =
        [MTLComputePipelineDescriptor new];
    descriptor.computeFunction = function;
    descriptor.binaryArchives = @[ archive ];
    return [device
        newComputePipelineStateWithDescriptor:descriptor
                                      options:
                                          MTLPipelineOptionFailOnBinaryArchiveMiss
                                   reflection:nil
                                        error:error];
}

static id<MTLBinaryArchive> load_archive(id<MTLDevice> device, NSString *path,
                                        NSError **error)
{
    MTLBinaryArchiveDescriptor *descriptor = [MTLBinaryArchiveDescriptor new];
    descriptor.url = [NSURL fileURLWithPath:path];
    return [device newBinaryArchiveWithDescriptor:descriptor error:error];
}

static uint64_t wall_ns(const struct timespec *start, const struct timespec *end)
{
    int64_t seconds = (int64_t)(end->tv_sec - start->tv_sec);
    int64_t nanos = (int64_t)(end->tv_nsec - start->tv_nsec);
    int64_t total = seconds * 1000000000 + nanos;
    return total > 0 ? (uint64_t)total : 0;
}

// Runs the kernel over count elements whose value is their index, and copies the
// outputs out. ns receives the time the command buffer reports on the GPU, or
// the wall time of the wait when it reports none, which is the only sample a run
// keeps of the dispatch.
static int dispatch_kernel(id<MTLCommandQueue> queue,
                           id<MTLComputePipelineState> pipeline,
                           id<MTLBuffer> buffer, float *outputs, uint32_t count,
                           uint64_t *ns, bm_patch_report *report)
{
    float *contents = buffer.contents;
    for (uint32_t i = 0; i < count; i++) {
        contents[i] = (float)i;
    }

    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    if (encoder == nil) {
        report->error = 1;
        snprintf(report->error_description, sizeof report->error_description,
                 "the command buffer refused an encoder");
        return 0;
    }

    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:buffer offset:0 atIndex:0];
    [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(THREADS_PER_GROUP, 1, 1)];
    [encoder endEncoding];

    struct timespec before;
    struct timespec after;
    clock_gettime(CLOCK_MONOTONIC, &before);
    [command commit];
    [command waitUntilCompleted];
    clock_gettime(CLOCK_MONOTONIC, &after);

    if (command.error != nil) {
        set_error(report, command.error);
        return 0;
    }

    double gpu = command.GPUEndTime - command.GPUStartTime;
    *ns = gpu > 0 ? (uint64_t)llround(gpu * 1e9) : wall_ns(&before, &after);
    memcpy(outputs, contents, (size_t)count * sizeof *outputs);
    return 1;
}

// Loads both archives, builds both pipelines from them, and runs both
// dispatches. Returns BM_OK when both ran, with rejected set and the error
// recorded when macOS refused the edited archive or its pipeline, and a status
// when the run could not get that far.
static bm_status run_gpu(const bm_patch_options *options, const char *edited_path,
                         const char *control_path, float *edited_outputs,
                         float *control_outputs, bm_patch_report *report,
                         uint64_t *elapsed)
{
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            set_message(options, "this machine has no Metal device");
            return BM_ERR_METAL;
        }

        NSString *edited_name = [NSString stringWithUTF8String:edited_path];
        NSString *control_name = [NSString stringWithUTF8String:control_path];
        NSString *source_name =
            [NSString stringWithUTF8String:options->source_path];
        NSString *function_name =
            [NSString stringWithUTF8String:options->function];
        if (edited_name == nil || control_name == nil || source_name == nil ||
            function_name == nil) {
            set_message(options, "a path or name is not valid UTF-8");
            return BM_ERR_ARG;
        }

        NSError *error = nil;
        NSString *source =
            [NSString stringWithContentsOfFile:source_name
                                      encoding:NSUTF8StringEncoding
                                         error:&error];
        if (source == nil) {
            set_message(options, "the source cannot be read as UTF-8 text");
            return BM_ERR_READ;
        }
        // A function other than the entry point is the kernel renamed, so
        // Metal has a pipeline it can build while no archive here holds one.
        int renamed = strcmp(options->function, BM_PATCH_KERNEL) != 0;
        NSString *edited_source =
            renamed ? renamed_string(options, source, options->function) : source;
        NSString *control_source =
            renamed_string(options, source, CONTROL_KERNEL);
        if (edited_source == nil || control_source == nil) {
            return BM_ERR_ARG;
        }

        // One library per archive, each used for one pipeline and compiled
        // with the options the archives were, from sources that differ in the
        // entry point's name.
        id<MTLLibrary> library =
            [device newLibraryWithSource:edited_source options:nil error:&error];
        if (library == nil) {
            set_message(options, renamed ? "the source does not compile with "
                                           "its entry point under that name"
                                         : "the source did not compile");
            return renamed ? BM_ERR_ARG : BM_ERR_METAL;
        }
        id<MTLLibrary> control_library =
            [device newLibraryWithSource:control_source options:nil error:&error];
        if (control_library == nil) {
            set_message(options, "the control source did not compile");
            return BM_ERR_METAL;
        }
        id<MTLFunction> function = [library newFunctionWithName:function_name];
        if (function == nil) {
            set_message(options, "the source defines no function with that name");
            return BM_ERR_ARG;
        }
        id<MTLFunction> control_function =
            [control_library newFunctionWithName:@CONTROL_KERNEL];
        if (control_function == nil) {
            set_message(options, "the control source defines no control kernel");
            return BM_ERR_ARG;
        }

        // The edited archive comes first, so a refusal of it ends the run
        // before the control does any work.
        error = nil;
        id<MTLBinaryArchive> edited = load_archive(device, edited_name, &error);
        if (edited == nil) {
            set_error(report, error);
            report->rejected = 1;
            return BM_OK;
        }
        error = nil;
        id<MTLComputePipelineState> edited_pipeline =
            new_pipeline(device, function, edited, &error);
        if (edited_pipeline == nil) {
            set_error(report, error);
            report->rejected = 1;
            return BM_OK;
        }

        error = nil;
        id<MTLBinaryArchive> control = load_archive(device, control_name, &error);
        if (control == nil) {
            set_error(report, error);
            set_message(options, "the control archive was refused");
            return BM_ERR_METAL;
        }
        error = nil;
        id<MTLComputePipelineState> control_pipeline =
            new_pipeline(device, control_function, control, &error);
        if (control_pipeline == nil) {
            set_error(report, error);
            set_message(options, "the control pipeline was refused");
            return BM_ERR_METAL;
        }

        NSUInteger bytes = (NSUInteger)BM_PATCH_ELEMENTS * sizeof(float);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLBuffer> edited_buffer =
            [device newBufferWithLength:bytes
                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> control_buffer =
            [device newBufferWithLength:bytes
                               options:MTLResourceStorageModeShared];
        if (queue == nil || edited_buffer == nil || control_buffer == nil) {
            set_message(options, "the device refused a queue or a buffer");
            return BM_ERR_MEMORY;
        }

        if (!dispatch_kernel(queue, edited_pipeline, edited_buffer,
                             edited_outputs, BM_PATCH_ELEMENTS, &elapsed[0],
                             report)) {
            set_message(options, "the edited dispatch failed");
            return BM_ERR_METAL;
        }
        if (!dispatch_kernel(queue, control_pipeline, control_buffer,
                             control_outputs, BM_PATCH_ELEMENTS, &elapsed[1],
                             report)) {
            set_message(options, "the control dispatch failed");
            return BM_ERR_METAL;
        }
    }
    return BM_OK;
}

static void copy_mismatches(bm_patch_mismatch *to, size_t *count,
                            const bm_patch_check *from)
{
    memcpy(to, from->first, from->first_count * sizeof *to);
    *count = from->first_count;
}

// Records what the outputs of both dispatches decide, and BM_ERR_MISMATCH when
// they decide no verdict.
static bm_status finish_run(bm_patch_report *report, const float *edited,
                            const float *control)
{
    bm_patch_judgement judgement;
    bm_patch_judge(edited, control, BM_PATCH_ELEMENTS, report->new_value,
                   &judgement);

    report->mismatches = judgement.edited.mismatches;
    report->reference = judgement.edited.reference;
    copy_mismatches(report->first_mismatches, &report->first_mismatch_count,
                    &judgement.edited);
    report->control_mismatches = judgement.control.mismatches;
    report->control_reference = judgement.control.reference;
    copy_mismatches(report->control_first_mismatches,
                    &report->control_first_mismatch_count, &judgement.control);

    memcpy(report->outputs, edited, BM_PATCH_ECHO * sizeof report->outputs[0]);
    memcpy(report->control_outputs, control,
           BM_PATCH_ECHO * sizeof report->control_outputs[0]);

    report->verdict = judgement.verdict;
    return judgement.verdict == BM_PATCH_NO_VERDICT ? BM_ERR_MISMATCH : BM_OK;
}

static bm_status fill_result(bm_result *result, const bm_patch_options *options,
                             const uint64_t *elapsed)
{
    char value[32];
    int written = snprintf(value, sizeof value, "%.9g", (double)options->value);
    if (written < 0) {
        return BM_ERR_WRITE;
    }

    bm_status status = bm_result_set_name(result, "patch-test");
    if (status == BM_OK) {
        status = bm_result_add_param(result, "value", value);
    }
    if (status == BM_OK) {
        status = bm_result_add_param(result, "function", options->function);
    }
    if (status == BM_OK) {
        status = bm_result_add_param(result, "source", options->source_path);
    }
    if (status == BM_OK && options->archive_path != NULL) {
        status = bm_result_add_param(result, "archive", options->archive_path);
    }
    if (status == BM_OK && elapsed != NULL) {
        for (size_t i = 0; status == BM_OK && i < DISPATCH_COUNT; i++) {
            status = bm_samples_push(&result->samples, elapsed[i]);
        }
        if (status == BM_OK) {
            status = bm_summary_compute(&result->samples, &result->summary);
        }
    }
    return status;
}

bm_status bm_patch_test_run(const bm_patch_options *options, bm_patch_test *out)
{
    if (options == NULL || out == NULL || options->source_path == NULL ||
        !bm_patch_function_name_valid(options->function)) {
        return BM_ERR_ARG;
    }
    if (options->message != NULL && options->message_size > 0) {
        options->message[0] = '\0';
    }

    memset(out, 0, sizeof *out);
    bm_result_init(&out->result);

    bm_patch_report *report = calloc(1, sizeof *report);
    if (report == NULL) {
        return BM_ERR_MEMORY;
    }
    report->verdict = BM_PATCH_NO_VERDICT;
    report->elements = BM_PATCH_ELEMENTS;
    report->new_value = options->value;
    snprintf(report->source, sizeof report->source, "%s", options->source_path);
    snprintf(report->function, sizeof report->function, "%s", options->function);
    read_sip(report->sip, sizeof report->sip);

    bm_device_info machine;
    if (bm_device_info_read(&machine) == BM_OK) {
        snprintf(report->macos_build, sizeof report->macos_build, "%s",
                 machine.macos_build);
    }

    // The result owns the report from here on, so every ending releases it.
    bm_attachment details = {"details", bm_patch_report_write_json, report, free};
    bm_status status = bm_result_attach(&out->result, &details);
    if (status != BM_OK) {
        free(report);
        bm_result_free(&out->result);
        return status;
    }
    out->report = report;

    temp_files temps;
    memset(&temps, 0, sizeof temps);
    char control_source_path[BM_PATCH_PATH_BYTES] = "";
    char control_path[BM_PATCH_PATH_BYTES] = "";
    char edited_path[BM_PATCH_PATH_BYTES] = "";

    status = prepare_archives(options, report, &temps, control_source_path,
                              control_path, edited_path);
    if (status == BM_OK && report->literal_searched && !report->literal_found) {
        report->verdict = bm_patch_literal_verdict(report->matches.total);
    }

    float *edited_outputs = NULL;
    float *control_outputs = NULL;
    uint64_t elapsed[DISPATCH_COUNT] = {0, 0};
    int dispatched = 0;

    if (status == BM_OK && report->verdict == BM_PATCH_NO_VERDICT) {
        edited_outputs = malloc(BM_PATCH_ELEMENTS * sizeof *edited_outputs);
        control_outputs = malloc(BM_PATCH_ELEMENTS * sizeof *control_outputs);
        if (edited_outputs == NULL || control_outputs == NULL) {
            set_message(options, "the output buffers cannot be allocated");
            status = BM_ERR_MEMORY;
        }
    }
    if (status == BM_OK && report->verdict == BM_PATCH_NO_VERDICT) {
        status = run_gpu(options, edited_path, control_path, edited_outputs,
                         control_outputs, report, elapsed);
        if (status == BM_OK && report->rejected) {
            report->verdict = BM_PATCH_REJECTED;
        } else if (status == BM_OK) {
            dispatched = 1;
            report->dispatched = 1;
            status = finish_run(report, edited_outputs, control_outputs);
        }
    }
    if (status == BM_OK || status == BM_ERR_MISMATCH) {
        bm_status filled =
            fill_result(&out->result, options, dispatched ? elapsed : NULL);
        if (filled != BM_OK) {
            status = filled;
        }
    }

    free(edited_outputs);
    free(control_outputs);
    temp_remove(&temps);

    if (status == BM_ERR_MISMATCH) {
        set_message(options, report->control_mismatches != 0
                                 ? "the unedited archive did not produce the "
                                   "kernel's own output"
                                 : "the edited output matched neither the new "
                                   "value nor the unedited output");
    } else if (status != BM_OK) {
        set_message(options, bm_status_str(status));
        bm_result_free(&out->result);
        out->report = NULL;
    }
    return status;
}

void bm_patch_test_free(bm_patch_test *test)
{
    if (test == NULL) {
        return;
    }
    bm_result_free(&test->result);
    test->report = NULL;
}

const char *bm_patch_verdict_name(bm_patch_verdict verdict)
{
    switch (verdict) {
    case BM_PATCH_REJECTED:
        return "rejected";
    case BM_PATCH_EDITED_CODE_RAN:
        return "edited_code_ran";
    case BM_PATCH_ORIGINAL_CODE_RAN:
        return "original_code_ran";
    case BM_PATCH_LITERAL_NOT_UNIQUE:
        return "literal_not_unique";
    case BM_PATCH_NO_VERDICT:
        break;
    }
    return NULL;
}

const char *bm_patch_reference_name(bm_patch_reference reference)
{
    return reference == BM_PATCH_REFERENCE_MUL_ADD ? "mul_add" : "fma";
}

// A JSON object written field by field, so every field goes through one place
// that knows where the comma and the newline belong.
typedef struct json_object {
    FILE *out;
    int indent;
    int depth;
    bm_status status;
    int fields;
} json_object;

static void object_begin(json_object *object, FILE *out, int indent, int depth)
{
    object->out = out;
    object->indent = indent;
    object->depth = depth;
    object->fields = 0;
    object->status = fputs("{\n", out) < 0 ? BM_ERR_WRITE : BM_OK;
}

static void object_field(json_object *object, const char *name)
{
    if (object->status != BM_OK) {
        return;
    }
    if (object->fields > 0) {
        object->status = bm_json_write_end(object->out, 0);
    }
    object->fields++;
    if (object->status == BM_OK) {
        object->status = bm_json_write_name(object->out, object->indent,
                                            object->depth + 1, name);
    }
}

static void object_end(json_object *object)
{
    if (object->status == BM_OK) {
        object->status = bm_json_write_end(object->out, 1);
    }
    if (object->status == BM_OK) {
        object->status = bm_json_write_indent(object->out, object->indent,
                                             object->depth);
    }
    if (object->status == BM_OK && fputc('}', object->out) < 0) {
        object->status = BM_ERR_WRITE;
    }
}

static void object_null(json_object *object)
{
    if (object->status == BM_OK && fputs("null", object->out) < 0) {
        object->status = BM_ERR_WRITE;
    }
}

static void object_string(json_object *object, const char *text)
{
    if (object->status == BM_OK) {
        object->status = bm_json_write_string(object->out, text);
    }
}

static void object_unsigned(json_object *object, uint64_t value)
{
    if (object->status == BM_OK &&
        fprintf(object->out, "%llu", (unsigned long long)value) < 0) {
        object->status = BM_ERR_WRITE;
    }
}

static void object_long(json_object *object, long value)
{
    if (object->status == BM_OK &&
        fprintf(object->out, "%ld", value) < 0) {
        object->status = BM_ERR_WRITE;
    }
}

static void object_bool(json_object *object, int value)
{
    if (object->status == BM_OK &&
        fputs(value ? "true" : "false", object->out) < 0) {
        object->status = BM_ERR_WRITE;
    }
}

// An offset, written as hexadecimal digits the way the archive commands print
// one, so a reader compares it with otool and bm archive dump without a
// conversion.
static void object_offset(json_object *object, uint64_t value)
{
    char text[24];
    int written =
        snprintf(text, sizeof text, "0x%llx", (unsigned long long)value);
    if (written < 0) {
        object->status = BM_ERR_WRITE;
        return;
    }
    object_string(object, text);
}

// A value of the run. JSON has no number for one that is not finite, so NaN and
// the infinities are written as the strings that name them rather than as an
// invalid document.
static void object_float(json_object *object, double value)
{
    if (object->status != BM_OK) {
        return;
    }
    if (isnan(value)) {
        object_string(object, "nan");
    } else if (isinf(value)) {
        object_string(object, value > 0 ? "inf" : "-inf");
    } else {
        object->status = bm_json_write_double(object->out, value);
    }
}

// One entry of an array: a newline, or the comma that ends the entry before it,
// and then enough indent to sit one level inside the field's key.
static void object_array_entry(json_object *object, size_t index)
{
    if (object->status != BM_OK) {
        return;
    }
    if (fputs(index > 0 ? ",\n" : "\n", object->out) < 0) {
        object->status = BM_ERR_WRITE;
        return;
    }
    object->status = bm_json_write_indent(object->out, object->indent,
                                          object->depth + 2);
}

static void object_array_end(json_object *object, size_t count)
{
    if (object->status != BM_OK) {
        return;
    }
    if (count == 0) {
        if (fputs("]", object->out) < 0) {
            object->status = BM_ERR_WRITE;
        }
        return;
    }
    if (fputs("\n", object->out) < 0) {
        object->status = BM_ERR_WRITE;
        return;
    }
    object->status = bm_json_write_indent(object->out, object->indent,
                                          object->depth + 1);
    if (object->status == BM_OK && fputc(']', object->out) < 0) {
        object->status = BM_ERR_WRITE;
    }
}

static void write_offset_array(json_object *object, const uint64_t *values,
                               size_t count)
{
    if (object->status != BM_OK) {
        return;
    }
    if (fputs("[", object->out) < 0) {
        object->status = BM_ERR_WRITE;
        return;
    }
    for (size_t i = 0; object->status == BM_OK && i < count; i++) {
        object_array_entry(object, i);
        object_offset(object, values[i]);
    }
    object_array_end(object, count);
}

static void write_float_array(json_object *object, const float *values,
                              size_t count)
{
    if (object->status != BM_OK) {
        return;
    }
    if (fputs("[", object->out) < 0) {
        object->status = BM_ERR_WRITE;
        return;
    }
    for (size_t i = 0; object->status == BM_OK && i < count; i++) {
        object_array_entry(object, i);
        object_float(object, (double)values[i]);
    }
    object_array_end(object, count);
}

static void write_mismatch_array(json_object *object,
                                 const bm_patch_mismatch *values, size_t count)
{
    if (object->status != BM_OK) {
        return;
    }
    if (fputs("[", object->out) < 0) {
        object->status = BM_ERR_WRITE;
        return;
    }
    for (size_t i = 0; object->status == BM_OK && i < count; i++) {
        object_array_entry(object, i);
        json_object entry;
        object_begin(&entry, object->out, object->indent, object->depth + 2);
        object_field(&entry, "index");
        object_unsigned(&entry, values[i].index);
        object_field(&entry, "expected");
        object_float(&entry, (double)values[i].expected);
        object_field(&entry, "actual");
        object_float(&entry, (double)values[i].actual);
        object_end(&entry);
        object->status = entry.status;
    }
    object_array_end(object, count);
}

static void prefixed_field(json_object *object, const char *prefix,
                           const char *name)
{
    char field[48];
    snprintf(field, sizeof field, "%s%s", prefix, name);
    object_field(object, field);
}

// The fields one dispatch decides, each named with prefix, or null for every
// one of them when the run dispatched nothing.
static void write_dispatch(json_object *object, const char *prefix,
                           uint64_t mismatches, bm_patch_reference reference,
                           const float *outputs,
                           const bm_patch_mismatch *first, size_t first_count,
                           int dispatched)
{
    prefixed_field(object, prefix, "mismatches");
    if (dispatched) {
        object_unsigned(object, mismatches);
    } else {
        object_null(object);
    }

    prefixed_field(object, prefix, "reference");
    if (dispatched) {
        object_string(object, bm_patch_reference_name(reference));
    } else {
        object_null(object);
    }

    prefixed_field(object, prefix, "outputs");
    if (dispatched) {
        write_float_array(object, outputs, BM_PATCH_ECHO);
    } else {
        object_null(object);
    }

    prefixed_field(object, prefix, "first_mismatches");
    if (dispatched) {
        write_mismatch_array(object, first, first_count);
    } else {
        object_null(object);
    }
}

static void write_error(json_object *object, const bm_patch_report *report)
{
    if (!report->error) {
        object_null(object);
        return;
    }
    if (object->status != BM_OK) {
        return;
    }

    json_object error;
    object_begin(&error, object->out, object->indent, object->depth + 1);

    object_field(&error, "domain");
    object_string(&error, report->error_domain);
    object_field(&error, "code");
    object_long(&error, report->error_code);
    object_field(&error, "description");
    object_string(&error, report->error_description);
    object_end(&error);

    object->status = error.status;
}

bm_status bm_patch_report_write_json(FILE *out, const void *ctx, int indent,
                                     int depth)
{
    const bm_patch_report *report = ctx;
    if (out == NULL || report == NULL) {
        return BM_ERR_ARG;
    }

    json_object object;
    object_begin(&object, out, indent, depth);

    object_field(&object, "verdict");
    const char *verdict = bm_patch_verdict_name(report->verdict);
    if (verdict == NULL) {
        object_null(&object);
    } else {
        object_string(&object, verdict);
    }

    object_field(&object, "rejected");
    object_bool(&object, report->rejected);

    object_field(&object, "sip");
    object_string(&object, report->sip);

    object_field(&object, "macos_build");
    object_string(&object, report->macos_build);

    object_field(&object, "source");
    object_string(&object, report->source);

    object_field(&object, "function");
    object_string(&object, report->function);

    if (report->archive[0] != '\0') {
        object_field(&object, "archive");
        object_string(&object, report->archive);
    }

    object_field(&object, "elements");
    object_unsigned(&object, report->elements);

    object_field(&object, "dispatched");
    object_bool(&object, report->dispatched);

    object_field(&object, "old_value");
    if (report->literal_found) {
        object_float(&object, (double)report->old_value);
    } else {
        object_null(&object);
    }

    object_field(&object, "new_value");
    object_float(&object, (double)report->new_value);

    object_field(&object, "literal_searched");
    object_bool(&object, report->literal_searched);

    object_field(&object, "literal_section");
    if (report->literal_found && report->literal_section[0] != '\0') {
        object_string(&object, report->literal_section);
    } else {
        object_null(&object);
    }

    object_field(&object, "literal_offset");
    if (report->literal_found) {
        object_offset(&object, report->literal_offset);
    } else {
        object_null(&object);
    }

    object_field(&object, "literal_file_offset");
    if (report->literal_found) {
        object_offset(&object, report->literal_file_offset);
    } else {
        object_null(&object);
    }

    object_field(&object, "literal_matches");
    if (report->literal_searched) {
        object_unsigned(&object, (uint64_t)report->matches.total);
    } else {
        object_null(&object);
    }

    object_field(&object, "match_offsets");
    if (report->literal_searched) {
        write_offset_array(&object, report->matches.offsets,
                           report->matches.count);
    } else {
        object_null(&object);
    }

    write_dispatch(&object, "", report->mismatches, report->reference,
                   report->outputs, report->first_mismatches,
                   report->first_mismatch_count, report->dispatched);
    write_dispatch(&object, "control_", report->control_mismatches,
                   report->control_reference, report->control_outputs,
                   report->control_first_mismatches,
                   report->control_first_mismatch_count, report->dispatched);

    object_field(&object, "error");
    write_error(&object, report);

    object_end(&object);
    return object.status;
}
