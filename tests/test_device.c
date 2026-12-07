// SPDX-License-Identifier: Apache-2.0
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/baremetal.h>

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static int sysctl_size(const char *name, size_t *out)
{
    unsigned char buffer[sizeof(uint64_t)];
    size_t length = sizeof buffer;

    if (sysctlbyname(name, buffer, &length, NULL, 0) != 0) {
        return -1;
    }
    if (length == sizeof(uint32_t)) {
        uint32_t narrow = 0;
        memcpy(&narrow, buffer, sizeof narrow);
        *out = narrow;
        return 0;
    }
    if (length == sizeof(uint64_t)) {
        uint64_t wide = 0;
        memcpy(&wide, buffer, sizeof wide);
        *out = (size_t)wide;
        return 0;
    }
    return -1;
}

static int sysctl_int(const char *name, int *out)
{
    return sysctlbyname(name, out, &(size_t){sizeof *out}, NULL, 0);
}

static int sysctl_text(const char *name, char *out, size_t capacity)
{
    size_t length = capacity;

    if (sysctlbyname(name, out, &length, NULL, 0) != 0 || length == 0) {
        return -1;
    }
    return 0;
}

static void check_size(const char *name, size_t actual)
{
    size_t expected = 0;

    if (sysctl_size(name, &expected) != 0) {
        fprintf(stderr, "%s: sysctl read failed\n", name);
        failures++;
        return;
    }
    if (actual != expected) {
        fprintf(stderr, "%s: sysctl says %zu, device info says %zu\n", name,
                expected, actual);
        failures++;
    }
}

static void check_int(const char *name, int actual)
{
    int expected = 0;

    if (sysctl_int(name, &expected) != 0) {
        fprintf(stderr, "%s: sysctl read failed\n", name);
        failures++;
        return;
    }
    if (actual != expected) {
        fprintf(stderr, "%s: sysctl says %d, device info says %d\n", name,
                expected, actual);
        failures++;
    }
}

static void check_text(const char *name, const char *actual)
{
    char expected[256] = {0};

    if (sysctl_text(name, expected, sizeof expected) != 0) {
        fprintf(stderr, "%s: sysctl read failed\n", name);
        failures++;
        return;
    }
    if (strcmp(expected, actual) != 0) {
        fprintf(stderr, "%s: sysctl says '%s', device info says '%s'\n", name,
                expected, actual);
        failures++;
    }
}

// The accelerator node carries the core count as a property and the generation
// and variant inside GPUConfigurationVariable, so the test reads those three
// out of ioreg rather than through the library it is checking.
static int ioreg_gpu_facts(int *cores, int *gen, char *variant,
                           size_t capacity)
{
    static const char cores_key[] = "\"gpu-core-count\" = ";
    static const char gen_key[] = "\"gpu_gen\"=";
    static const char variant_key[] = "\"gpu_var\"=\"";

    FILE *pipe = popen("ioreg -rc AGXAccelerator -d 1", "r");
    if (pipe == NULL) {
        return -1;
    }

    char line[4096];

    *cores = -1;
    *gen = -1;
    variant[0] = '\0';

    while (fgets(line, sizeof line, pipe) != NULL) {
        char *at = strstr(line, cores_key);
        if (at != NULL) {
            *cores = atoi(at + sizeof cores_key - 1);
        }

        at = strstr(line, gen_key);
        if (at != NULL) {
            *gen = atoi(at + sizeof gen_key - 1);
        }

        at = strstr(line, variant_key);
        if (at != NULL) {
            char *value = at + sizeof variant_key - 1;
            char *closing = strchr(value, '"');
            if (closing != NULL && (size_t)(closing - value) < capacity) {
                memcpy(variant, value, (size_t)(closing - value));
                variant[closing - value] = '\0';
            }
        }
    }

    pclose(pipe);

    if (*cores <= 0 || *gen <= 0 || variant[0] == '\0') {
        return -1;
    }
    return 0;
}

int main(void)
{
    bm_device_info info;

    CHECK(bm_device_info_read(NULL) == BM_ERR_ARG);

    if (bm_device_info_read(&info) != BM_OK) {
        fprintf(stderr, "device info read failed\n");
        return EXIT_FAILURE;
    }

    check_text("machdep.cpu.brand_string", info.chip);
    check_text("hw.model", info.model);
    check_int("hw.perflevel0.physicalcpu", info.p_cores);
    check_int("hw.perflevel1.physicalcpu", info.e_cores);
    check_size("hw.perflevel0.l1icachesize", info.p_cache.l1i_bytes);
    check_size("hw.perflevel0.l1dcachesize", info.p_cache.l1d_bytes);
    check_size("hw.perflevel0.l2cachesize", info.p_cache.l2_bytes);
    check_size("hw.perflevel1.l1icachesize", info.e_cache.l1i_bytes);
    check_size("hw.perflevel1.l1dcachesize", info.e_cache.l1d_bytes);
    check_size("hw.perflevel1.l2cachesize", info.e_cache.l2_bytes);
    check_size("hw.cachelinesize", info.cache_line_bytes);
    check_size("hw.pagesize", info.page_bytes);
    check_size("hw.memsize", info.memory_bytes);
    check_text("kern.osproductversion", info.macos_product_version);
    check_text("kern.osversion", info.macos_build);

    CHECK(info.gpu_working_set_bytes > 0);

    int registry_cores = -1;
    int registry_gen = -1;
    char registry_variant[16] = {0};

    if (ioreg_gpu_facts(&registry_cores, &registry_gen, registry_variant,
                        sizeof registry_variant) != 0) {
        fprintf(stderr, "cannot read the GPU facts from the registry\n");
        failures++;
    } else {
        if (info.gpu_cores != registry_cores) {
            fprintf(stderr,
                    "gpu_cores: registry says %d, device info says %d\n",
                    registry_cores, info.gpu_cores);
            failures++;
        }
        if (info.gpu_gen != registry_gen) {
            fprintf(stderr, "gpu_gen: registry says %d, device info says %d\n",
                    registry_gen, info.gpu_gen);
            failures++;
        }
        if (strcmp(info.gpu_variant, registry_variant) != 0) {
            fprintf(stderr,
                    "gpu_variant: registry says '%s', device info says '%s'\n",
                    registry_variant, info.gpu_variant);
            failures++;
        }
    }

    printf("chip=%s gpu_gen=%d (registry %d) gpu_variant=%s (registry %s) "
           "gpu_cores=%d (registry %d) p_cores=%d e_cores=%d\n",
           info.chip, info.gpu_gen, registry_gen, info.gpu_variant,
           registry_variant, info.gpu_cores, registry_cores, info.p_cores,
           info.e_cores);

    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
