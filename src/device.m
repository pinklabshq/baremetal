// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <IOKit/IOKitLib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/baremetal.h>

#define BM_READ(expr)                                                          \
    do {                                                                       \
        bm_status status_ = (expr);                                            \
        if (status_ != BM_OK) {                                                \
            return status_;                                                    \
        }                                                                      \
    } while (0)

static bm_status sysctl_length(const char *name, size_t *out)
{
    size_t length = 0;

    if (sysctlbyname(name, NULL, &length, NULL, 0) != 0) {
        return BM_ERR_SYSCTL;
    }
    *out = length;
    return BM_OK;
}

// A size is a 32-bit integer on one sysctl name and a 64-bit integer on
// another, so the length sysctl reports decides how to read it.
static bm_status read_u64(const char *name, size_t *out)
{
    size_t length = 0;

    BM_READ(sysctl_length(name, &length));

    if (length == sizeof(uint32_t)) {
        uint32_t narrow = 0;
        if (sysctlbyname(name, &narrow, &length, NULL, 0) != 0 ||
            length != sizeof narrow) {
            return BM_ERR_SYSCTL;
        }
        *out = narrow;
        return BM_OK;
    }

    if (length == sizeof(uint64_t)) {
        uint64_t wide = 0;
        if (sysctlbyname(name, &wide, &length, NULL, 0) != 0 ||
            length != sizeof wide) {
            return BM_ERR_SYSCTL;
        }
        *out = (size_t)wide;
        return BM_OK;
    }

    return BM_ERR_SYSCTL;
}

static bm_status read_int(const char *name, int *out)
{
    int value = 0;
    size_t length = sizeof value;

    if (sysctlbyname(name, &value, &length, NULL, 0) != 0 ||
        length != sizeof value) {
        return BM_ERR_SYSCTL;
    }
    *out = value;
    return BM_OK;
}

static bm_status read_string(const char *name, char *out, size_t capacity)
{
    size_t length = capacity;

    if (sysctlbyname(name, out, &length, NULL, 0) != 0) {
        return BM_ERR_SYSCTL;
    }
    if (length == 0) {
        return BM_ERR_SYSCTL;
    }
    out[length < capacity ? length - 1 : capacity - 1] = '\0';
    return BM_OK;
}

// The accelerator node carries the core count as a property and the generation
// and variant inside GPUConfigurationVariable. The Metal device on an M4 Pro
// reports its architecture name, which is its own naming scheme, so the
// registry is the source for both numbers.
static bm_status read_gpu_facts(bm_device_info *info)
{
    io_iterator_t services = 0;
    io_service_t service = 0;
    bm_status status = BM_ERR_IOKIT;

    if (IOServiceGetMatchingServices(kIOMainPortDefault,
                                     IOServiceMatching("AGXAccelerator"),
                                     &services) != KERN_SUCCESS) {
        return BM_ERR_IOKIT;
    }

    while (status != BM_OK && (service = IOIteratorNext(services)) != 0) {
        CFTypeRef cores = IORegistryEntryCreateCFProperty(
            service, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        CFTypeRef config = IORegistryEntryCreateCFProperty(
            service, CFSTR("GPUConfigurationVariable"), kCFAllocatorDefault, 0);

        if (cores != NULL && config != NULL &&
            CFGetTypeID(cores) == CFNumberGetTypeID() &&
            CFGetTypeID(config) == CFDictionaryGetTypeID()) {
            int core_count = 0;
            int generation = 0;
            char variant[sizeof info->gpu_variant] = {0};

            CFTypeRef gen = CFDictionaryGetValue(config, CFSTR("gpu_gen"));
            CFTypeRef var = CFDictionaryGetValue(config, CFSTR("gpu_var"));

            if (gen != NULL && CFGetTypeID(gen) == CFNumberGetTypeID() &&
                var != NULL && CFGetTypeID(var) == CFStringGetTypeID() &&
                CFStringGetCString(var, variant, sizeof variant,
                                   kCFStringEncodingUTF8)) {
                CFNumberGetValue(cores, kCFNumberIntType, &core_count);
                CFNumberGetValue(gen, kCFNumberIntType, &generation);
                info->gpu_cores = core_count;
                info->gpu_gen = generation;
                memcpy(info->gpu_variant, variant, sizeof info->gpu_variant);
                status = BM_OK;
            }
        }

        if (cores != NULL) {
            CFRelease(cores);
        }
        if (config != NULL) {
            CFRelease(config);
        }
        IOObjectRelease(service);
    }

    IOObjectRelease(services);
    return status;
}

static bm_status read_metal(bm_device_info *info)
{
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            return BM_ERR_METAL;
        }

        info->gpu_working_set_bytes = (size_t)[device recommendedMaxWorkingSetSize];
    }
    return BM_OK;
}

bm_status bm_device_info_read(bm_device_info *out)
{
    int perf_levels = 0;

    if (out == NULL) {
        return BM_ERR_ARG;
    }
    memset(out, 0, sizeof *out);

    BM_READ(read_int("hw.nperflevels", &perf_levels));
    if (perf_levels != 2) {
        return BM_ERR_UNSUPPORTED;
    }

    BM_READ(read_string("machdep.cpu.brand_string", out->chip, sizeof out->chip));
    BM_READ(read_string("hw.model", out->model, sizeof out->model));
    BM_READ(read_int("hw.perflevel0.physicalcpu", &out->p_cores));
    BM_READ(read_int("hw.perflevel1.physicalcpu", &out->e_cores));
    BM_READ(read_u64("hw.perflevel0.l1icachesize", &out->p_cache.l1i_bytes));
    BM_READ(read_u64("hw.perflevel0.l1dcachesize", &out->p_cache.l1d_bytes));
    BM_READ(read_u64("hw.perflevel0.l2cachesize", &out->p_cache.l2_bytes));
    BM_READ(read_u64("hw.perflevel1.l1icachesize", &out->e_cache.l1i_bytes));
    BM_READ(read_u64("hw.perflevel1.l1dcachesize", &out->e_cache.l1d_bytes));
    BM_READ(read_u64("hw.perflevel1.l2cachesize", &out->e_cache.l2_bytes));
    BM_READ(read_u64("hw.cachelinesize", &out->cache_line_bytes));
    BM_READ(read_u64("hw.pagesize", &out->page_bytes));
    BM_READ(read_u64("hw.memsize", &out->memory_bytes));
    BM_READ(read_string("kern.osproductversion", out->macos_product_version,
                        sizeof out->macos_product_version));
    BM_READ(read_string("kern.osversion", out->macos_build, sizeof out->macos_build));
    BM_READ(read_gpu_facts(out));

    return read_metal(out);
}
