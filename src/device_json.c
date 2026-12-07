// SPDX-License-Identifier: Apache-2.0
#include <stdio.h>
#include <string.h>

#include <baremetal/device.h>

#include "json_write.h"

static bm_status write_string_field(FILE *out, int indent, int level,
                                    const char *name, const char *value,
                                    int last)
{
    bm_status status = bm_json_write_name(out, indent, level, name);
    if (status != BM_OK) {
        return status;
    }
    status = bm_json_write_string(out, value);
    if (status != BM_OK) {
        return status;
    }
    return bm_json_write_end(out, last);
}

static bm_status write_int_field(FILE *out, int indent, int level,
                                 const char *name, int value, int last)
{
    bm_status status = bm_json_write_name(out, indent, level, name);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fprintf(out, "%d", value));
    return bm_json_write_end(out, last);
}

static bm_status write_size_field(FILE *out, int indent, int level,
                                  const char *name, size_t value, int last)
{
    bm_status status = bm_json_write_name(out, indent, level, name);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fprintf(out, "%zu", value));
    return bm_json_write_end(out, last);
}

static bm_status write_cache_field(FILE *out, int indent, int level,
                                   const char *name,
                                   const bm_cache_sizes *sizes, int last)
{
    bm_status status = bm_json_write_name(out, indent, level, name);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fprintf(out, "{ \"l1i_bytes\": %zu, \"l1d_bytes\": %zu, "
                          "\"l2_bytes\": %zu }",
                     sizes->l1i_bytes, sizes->l1d_bytes, sizes->l2_bytes));
    return bm_json_write_end(out, last);
}

bm_status bm_device_info_write_json(FILE *out, const bm_device_info *info,
                                    int indent, int depth)
{
    int key_level = 0;
    int cache_level = 0;

    if (out == NULL || info == NULL || indent < 0 || depth < 0) {
        return BM_ERR_ARG;
    }

    key_level = depth + 1;
    cache_level = depth + 2;

    BM_WRITE(fputs("{\n", out));

    bm_status status =
        write_string_field(out, indent, key_level, "chip", info->chip, 0);
    if (status == BM_OK) {
        status = write_string_field(out, indent, key_level, "model", info->model,
                                    0);
    }
    if (status == BM_OK) {
        status =
            write_int_field(out, indent, key_level, "gpu_gen", info->gpu_gen, 0);
    }
    if (status == BM_OK) {
        status = write_string_field(out, indent, key_level, "gpu_variant",
                                    info->gpu_variant, 0);
    }
    if (status == BM_OK) {
        status = write_int_field(out, indent, key_level, "gpu_cores",
                                 info->gpu_cores, 0);
    }
    if (status == BM_OK) {
        status =
            write_int_field(out, indent, key_level, "p_cores", info->p_cores, 0);
    }
    if (status == BM_OK) {
        status =
            write_int_field(out, indent, key_level, "e_cores", info->e_cores, 0);
    }
    if (status == BM_OK) {
        status = write_size_field(out, indent, key_level, "cache_line_bytes",
                                  info->cache_line_bytes, 0);
    }
    if (status == BM_OK) {
        status = write_size_field(out, indent, key_level, "page_bytes",
                                  info->page_bytes, 0);
    }
    if (status == BM_OK) {
        status = write_size_field(out, indent, key_level, "memory_bytes",
                                  info->memory_bytes, 0);
    }
    if (status == BM_OK) {
        status = write_size_field(out, indent, key_level,
                                  "gpu_working_set_bytes",
                                  info->gpu_working_set_bytes, 0);
    }
    if (status == BM_OK) {
        status = bm_json_write_name(out, indent, key_level, "cache");
    }
    if (status == BM_OK) {
        BM_WRITE(fputs("{\n", out));
        status = write_cache_field(out, indent, cache_level, "p",
                                   &info->p_cache, 0);
    }
    if (status == BM_OK) {
        status = write_cache_field(out, indent, cache_level, "e",
                                   &info->e_cache, 1);
    }
    if (status == BM_OK) {
        status = bm_json_write_indent(out, indent, key_level);
    }
    if (status == BM_OK) {
        BM_WRITE(fputs("},\n", out));
        status = bm_json_write_indent(out, indent, key_level);
    }
    if (status == BM_OK) {
        status = bm_json_write_string(out, "os");
    }
    if (status == BM_OK) {
        BM_WRITE(fputs(": { \"product_version\": ", out));
        status = bm_json_write_string(out, info->macos_product_version);
    }
    if (status == BM_OK) {
        BM_WRITE(fputs(", \"build\": ", out));
        status = bm_json_write_string(out, info->macos_build);
    }
    if (status == BM_OK) {
        BM_WRITE(fputs(" }\n", out));
        status = bm_json_write_indent(out, indent, depth);
    }
    if (status != BM_OK) {
        return status;
    }

    BM_WRITE(fputs("}", out));
    return BM_OK;
}
