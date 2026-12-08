// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdio.h>

#include <baremetal/archive.h>

static void set_message(char *message, size_t message_size, const char *text)
{
    if (message == NULL || message_size == 0) {
        return;
    }
    snprintf(message, message_size, "%s", text);
}

static void set_error_message(char *message, size_t message_size,
                              NSError *error, const char *fallback)
{
    if (message == NULL || message_size == 0) {
        return;
    }

    const char *text = NULL;
    if (error != nil) {
        text = error.localizedDescription.UTF8String;
    }
    snprintf(message, message_size, "%s", text != NULL ? text : fallback);
}

bm_status bm_archive_compile(const char *source_path, const char *function,
                             const char *out_path, char *message,
                             size_t message_size)
{
    if (source_path == NULL || function == NULL || out_path == NULL) {
        return BM_ERR_ARG;
    }
    if (message != NULL && message_size > 0) {
        message[0] = '\0';
    }

    // A path or name that is not UTF-8 makes no string at all, and handing nil
    // to a URL or to Metal raises rather than returning an error, so each one
    // is refused here.
    NSString *source_name = [NSString stringWithUTF8String:source_path];
    NSString *function_name = [NSString stringWithUTF8String:function];
    NSString *out_name = [NSString stringWithUTF8String:out_path];
    if (source_name == nil || function_name == nil || out_name == nil) {
        set_message(message, message_size,
                    "a path or name is not valid UTF-8");
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        NSError *error = nil;

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            set_message(message, message_size, "this machine has no Metal device");
            return BM_ERR_METAL;
        }

        NSString *source = [NSString stringWithContentsOfFile:source_name
                                                     encoding:NSUTF8StringEncoding
                                                        error:&error];
        if (source == nil) {
            set_error_message(message, message_size, error,
                              "the source cannot be read as UTF-8 text");
            return BM_ERR_READ;
        }

        id<MTLLibrary> library = [device newLibraryWithSource:source
                                                     options:nil
                                                       error:&error];
        if (library == nil) {
            set_error_message(message, message_size, error,
                              "the source did not compile");
            return BM_ERR_METAL;
        }

        id<MTLFunction> compute = [library newFunctionWithName:function_name];
        if (compute == nil) {
            set_message(message, message_size,
                        "the source defines no function with that name");
            return BM_ERR_ARG;
        }

        MTLComputePipelineDescriptor *pipeline =
            [MTLComputePipelineDescriptor new];
        pipeline.computeFunction = compute;

        // An archive descriptor with no URL starts an empty archive, which
        // keeps the file to the one pipeline added here.
        id<MTLBinaryArchive> archive =
            [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new]
                                             error:&error];
        if (archive == nil) {
            set_error_message(message, message_size, error,
                              "Metal did not create a binary archive");
            return BM_ERR_METAL;
        }

        if (![archive addComputePipelineFunctionsWithDescriptor:pipeline
                                                          error:&error]) {
            set_error_message(message, message_size, error,
                              "Metal did not add the pipeline to the archive");
            return BM_ERR_METAL;
        }

        NSURL *url = [NSURL fileURLWithPath:out_name];
        if (![archive serializeToURL:url error:&error]) {
            set_error_message(message, message_size, error,
                              "Metal did not serialize the archive");
            return BM_ERR_WRITE;
        }
    }

    return BM_OK;
}
