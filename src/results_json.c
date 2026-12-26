// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <baremetal/results.h>

#include "json_write.h"

#define BM_JSON_INDENT 2

// The samples are the bulk of a document, so they are formatted into one buffer
// and written in chunks rather than one stdio call per value. A megabyte-sized
// set of samples has to leave this writer in well under a second.
#define BM_SAMPLE_BUFFER_BYTES 65536
#define BM_SAMPLES_PER_LINE 16

// Random characters after the dot in a temporary file's name.
#define BM_TEMP_SUFFIX 6

// Depth of each part of the document, in indent steps. The document object sits
// at the outermost level, so its keys sit one step in.
enum {
    LEVEL_DOCUMENT = 1,
    LEVEL_RESULT = 2,
    LEVEL_RESULT_KEY = 3,
    LEVEL_SUMMARY_KEY = 4,
    LEVEL_RATE_KEY = 4,
    LEVEL_PARAMETER = 4,
};

static bm_status write_u64_field(FILE *out, int level, const char *name,
                                 uint64_t value, int last)
{
    bm_status status = bm_json_write_name(out, BM_JSON_INDENT, level, name);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fprintf(out, "%" PRIu64, value));
    return bm_json_write_end(out, last);
}

static bm_status write_double_field(FILE *out, int level, const char *name,
                                    double value, int last)
{
    bm_status status = bm_json_write_name(out, BM_JSON_INDENT, level, name);
    if (status != BM_OK) {
        return status;
    }
    status = bm_json_write_double(out, value);
    if (status != BM_OK) {
        return status;
    }
    return bm_json_write_end(out, last);
}

static bm_status write_string_field(FILE *out, int level, const char *name,
                                    const char *value, int last)
{
    bm_status status = bm_json_write_name(out, BM_JSON_INDENT, level, name);
    if (status != BM_OK) {
        return status;
    }
    status = bm_json_write_string(out, value);
    if (status != BM_OK) {
        return status;
    }
    return bm_json_write_end(out, last);
}

// The keys a result's attached objects may take, in the order the writer
// writes them.
static const char *const attachment_keys[] = {"clocks", "timer", "details"};

#define ATTACHMENT_KEY_COUNT                                                   \
    (sizeof attachment_keys / sizeof attachment_keys[0])

static const char *known_attachment_key(const char *key)
{
    for (size_t i = 0; i < ATTACHMENT_KEY_COUNT; i++) {
        if (strcmp(key, attachment_keys[i]) == 0) {
            return attachment_keys[i];
        }
    }
    return NULL;
}

static const bm_attachment *find_attachment(const bm_result *result,
                                            const char *key)
{
    for (size_t i = 0; i < result->attachment_count; i++) {
        if (strcmp(result->attachments[i].key, key) == 0) {
            return &result->attachments[i];
        }
    }
    return NULL;
}

bm_status bm_result_attach(bm_result *result, const bm_attachment *attachment)
{
    if (result == NULL || attachment == NULL || attachment->key == NULL ||
        attachment->write == NULL) {
        return BM_ERR_ARG;
    }
    const char *key = known_attachment_key(attachment->key);
    if (key == NULL || find_attachment(result, key) != NULL ||
        result->attachment_count >= BM_RESULT_MAX_ATTACHMENTS) {
        return BM_ERR_ARG;
    }

    bm_attachment *slot = &result->attachments[result->attachment_count++];
    *slot = *attachment;
    slot->key = key;
    return BM_OK;
}

static bm_status write_null_field(FILE *out, int level, const char *name,
                                  int last)
{
    bm_status status = bm_json_write_name(out, BM_JSON_INDENT, level, name);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("null", out));
    return bm_json_write_end(out, last);
}

// Sixteen values per line, each line indented one step past the key. A line
// stays short enough to read when a grep matches it, and the indent stays a
// small part of the document. The caller has already refused a result with no
// samples, so the array holds at least one.
static bm_status write_samples_field(FILE *out, int level, const char *name,
                                     const bm_samples *samples, int last)
{
    char buffer[BM_SAMPLE_BUFFER_BYTES];
    size_t used = 0;
    size_t indent = (size_t)(BM_JSON_INDENT * (level + 1));

    bm_status status = bm_json_write_name(out, BM_JSON_INDENT, level, name);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("[\n", out));

    for (size_t i = 0; i < samples->count; i++) {
        uint64_t value = samples->values[i];
        char digits[20];
        size_t digits_used = 0;

        do {
            digits[digits_used++] = (char)('0' + (int)(value % 10));
            value /= 10;
        } while (value != 0);

        // One value is at most the indent, twenty digits and two separator
        // bytes, so the buffer holds it once these bytes are free.
        if (used + indent + digits_used + 2 > sizeof buffer) {
            if (fwrite(buffer, 1, used, out) != used) {
                return BM_ERR_WRITE;
            }
            used = 0;
        }

        if (i % BM_SAMPLES_PER_LINE == 0) {
            memset(buffer + used, ' ', indent);
            used += indent;
        }
        while (digits_used > 0) {
            buffer[used++] = digits[--digits_used];
        }
        if (i + 1 == samples->count) {
            buffer[used++] = '\n';
        } else if ((i + 1) % BM_SAMPLES_PER_LINE == 0) {
            buffer[used++] = ',';
            buffer[used++] = '\n';
        } else {
            buffer[used++] = ',';
            buffer[used++] = ' ';
        }
    }

    if (fwrite(buffer, 1, used, out) != used) {
        return BM_ERR_WRITE;
    }

    status = bm_json_write_indent(out, BM_JSON_INDENT, level);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("]", out));
    return bm_json_write_end(out, last);
}

static bm_status write_summary_field(FILE *out, const bm_summary *summary,
                                     int last)
{
    bm_status status = bm_json_write_name(out, BM_JSON_INDENT, LEVEL_RESULT_KEY,
                                          "summary");
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("{\n", out));

    status = write_u64_field(out, LEVEL_SUMMARY_KEY, "n", (uint64_t)summary->n,
                             0);
    if (status == BM_OK) {
        status = write_u64_field(out, LEVEL_SUMMARY_KEY, "min", summary->min, 0);
    }
    if (status == BM_OK) {
        status = write_double_field(out, LEVEL_SUMMARY_KEY, "p5", summary->p5,
                                    0);
    }
    if (status == BM_OK) {
        status = write_double_field(out, LEVEL_SUMMARY_KEY, "median",
                                    summary->median, 0);
    }
    if (status == BM_OK) {
        status = write_double_field(out, LEVEL_SUMMARY_KEY, "p95", summary->p95,
                                    0);
    }
    if (status == BM_OK) {
        status = write_u64_field(out, LEVEL_SUMMARY_KEY, "max", summary->max, 0);
    }
    if (status == BM_OK) {
        status = write_double_field(out, LEVEL_SUMMARY_KEY, "mad", summary->mad,
                                    1);
    }
    if (status != BM_OK) {
        return status;
    }

    status = bm_json_write_indent(out, BM_JSON_INDENT, LEVEL_RESULT_KEY);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("}", out));
    return bm_json_write_end(out, last);
}

// The rate statistics in the order the document lists them, each from the
// nanosecond statistic of the opposite rank.
static void rate_values(const bm_result *result, double values[5])
{
    const bm_rate *rate = &result->rate;
    const bm_summary *summary = &result->summary;

    values[0] = bm_rate_from_ns(rate, summary->median);
    values[1] = bm_rate_from_ns(rate, summary->p95);
    values[2] = bm_rate_from_ns(rate, summary->p5);
    values[3] = bm_rate_from_ns(rate, (double)summary->max);
    values[4] = bm_rate_from_ns(rate, (double)summary->min);
}

static const char *const rate_names[5] = {"median", "p5", "p95", "min", "max"};

static bm_status write_rate_field(FILE *out, const bm_result *result,
                                  int last)
{
    if (result->rate.unit == NULL) {
        return write_null_field(out, LEVEL_RESULT_KEY, "rate", last);
    }

    bm_status status = bm_json_write_name(out, BM_JSON_INDENT, LEVEL_RESULT_KEY,
                                          "rate");
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("{\n", out));

    double values[5];
    rate_values(result, values);
    status = write_string_field(out, LEVEL_RATE_KEY, "unit",
                                result->rate.unit, 0);
    if (status == BM_OK) {
        status = write_double_field(out, LEVEL_RATE_KEY, "work_per_sample",
                                    result->rate.work_per_sample, 0);
    }
    if (status == BM_OK) {
        status = write_double_field(out, LEVEL_RATE_KEY, "scale",
                                    result->rate.scale, 0);
    }
    for (int i = 0; i < 5 && status == BM_OK; i++) {
        status = write_double_field(out, LEVEL_RATE_KEY, rate_names[i],
                                    values[i], i == 4);
    }
    if (status != BM_OK) {
        return status;
    }

    status = bm_json_write_indent(out, BM_JSON_INDENT, LEVEL_RESULT_KEY);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("}", out));
    return bm_json_write_end(out, last);
}

static bm_status write_parameters_field(FILE *out, const bm_result *result,
                                        int last)
{
    bm_status status = bm_json_write_name(out, BM_JSON_INDENT, LEVEL_RESULT_KEY,
                                          "parameters");
    if (status != BM_OK) {
        return status;
    }
    if (result->param_count == 0) {
        BM_WRITE(fputs("[]", out));
        return bm_json_write_end(out, last);
    }

    BM_WRITE(fputs("[\n", out));
    for (size_t i = 0; i < result->param_count; i++) {
        const bm_param *param = &result->params[i];
        int last_param = i + 1 == result->param_count;

        status = bm_json_write_indent(out, BM_JSON_INDENT, LEVEL_PARAMETER);
        if (status == BM_OK) {
            BM_WRITE(fputs("{ \"key\": ", out));
        }
        if (status == BM_OK) {
            status = bm_json_write_string(out, param->key);
        }
        if (status == BM_OK) {
            BM_WRITE(fputs(", \"value\": ", out));
        }
        if (status == BM_OK) {
            status = bm_json_write_string(out, param->value);
        }
        if (status == BM_OK) {
            BM_WRITE(fputs(" }", out));
        }
        if (status == BM_OK) {
            status = bm_json_write_end(out, last_param);
        }
        if (status != BM_OK) {
            return status;
        }
    }

    status = bm_json_write_indent(out, BM_JSON_INDENT, LEVEL_RESULT_KEY);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("]", out));
    return bm_json_write_end(out, last);
}

static bm_status write_attachment_field(FILE *out, const bm_result *result,
                                        const char *key, int last)
{
    const bm_attachment *attachment = find_attachment(result, key);
    if (attachment == NULL) {
        return write_null_field(out, LEVEL_RESULT_KEY, key, last);
    }

    bm_status status = bm_json_write_name(out, BM_JSON_INDENT, LEVEL_RESULT_KEY,
                                          key);
    if (status != BM_OK) {
        return status;
    }
    status = attachment->write(out, attachment->ctx, BM_JSON_INDENT,
                               LEVEL_RESULT_KEY);
    if (status != BM_OK) {
        return status;
    }
    return bm_json_write_end(out, last);
}

static bm_status write_result(FILE *out, const bm_result *result, int last)
{
    bm_status status = bm_json_write_indent(out, BM_JSON_INDENT, LEVEL_RESULT);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("{\n", out));

    status = write_string_field(out, LEVEL_RESULT_KEY, "name", result->name, 0);
    if (status == BM_OK) {
        status = write_parameters_field(out, result, 0);
    }
    if (status == BM_OK) {
        status = write_string_field(out, LEVEL_RESULT_KEY, "unit", "ns", 0);
    }
    if (status == BM_OK) {
        status = write_summary_field(out, &result->summary, 0);
    }
    if (status == BM_OK) {
        status = write_rate_field(out, result, 0);
    }
    if (status == BM_OK) {
        status = write_samples_field(out, LEVEL_RESULT_KEY, "samples_ns",
                                     &result->samples, 0);
    }
    for (size_t i = 0; i < ATTACHMENT_KEY_COUNT && status == BM_OK; i++) {
        status = write_attachment_field(out, result, attachment_keys[i],
                                        i + 1 == ATTACHMENT_KEY_COUNT);
    }
    if (status != BM_OK) {
        return status;
    }

    status = bm_json_write_indent(out, BM_JSON_INDENT, LEVEL_RESULT);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("}", out));
    return bm_json_write_end(out, last);
}

// The writer is the boundary, so a result that would produce a document a
// reader cannot trust is refused here rather than written out.
static bm_status validate_result(const bm_result *result)
{
    if (result->name == NULL) {
        return BM_ERR_ARG;
    }
    if (result->param_count > 0 && result->params == NULL) {
        return BM_ERR_ARG;
    }
    for (size_t i = 0; i < result->param_count; i++) {
        if (result->params[i].key == NULL || result->params[i].value == NULL) {
            return BM_ERR_ARG;
        }
        for (size_t j = 0; j < i; j++) {
            if (strcmp(result->params[i].key, result->params[j].key) == 0) {
                return BM_ERR_ARG;
            }
        }
    }
    if (result->samples.count == 0) {
        return BM_ERR_EMPTY;
    }
    if (result->samples.values == NULL) {
        return BM_ERR_ARG;
    }
    // A summary that does not cover the samples it claims to describe would let
    // a reader compute a different answer from the one recorded.
    if (result->summary.n != result->samples.count) {
        return BM_ERR_ARG;
    }
    // A statistic a reader cannot compute with is not written at all.
    if (!isfinite(result->summary.p5) || !isfinite(result->summary.median) ||
        !isfinite(result->summary.p95) || !isfinite(result->summary.mad)) {
        return BM_ERR_NONFINITE;
    }
    if (result->rate.unit != NULL) {
        if (!isfinite(result->rate.work_per_sample) ||
            !isfinite(result->rate.scale)) {
            return BM_ERR_NONFINITE;
        }
        if (result->rate.unit[0] == '\0' ||
            !(result->rate.work_per_sample > 0.0) ||
            !(result->rate.scale > 0.0)) {
            return BM_ERR_ARG;
        }
        double values[5];
        rate_values(result, values);
        for (int i = 0; i < 5; i++) {
            if (!isfinite(values[i])) {
                return BM_ERR_NONFINITE;
            }
        }
    }
    // An attachment written under a key the schema does not list, or twice
    // under one key, would make a document that does not validate.
    if (result->attachment_count > BM_RESULT_MAX_ATTACHMENTS) {
        return BM_ERR_ARG;
    }
    for (size_t i = 0; i < result->attachment_count; i++) {
        const bm_attachment *attachment = &result->attachments[i];
        if (attachment->key == NULL || attachment->write == NULL ||
            known_attachment_key(attachment->key) == NULL) {
            return BM_ERR_ARG;
        }
        for (size_t j = 0; j < i; j++) {
            if (strcmp(result->attachments[j].key, attachment->key) == 0) {
                return BM_ERR_ARG;
            }
        }
    }
    return BM_OK;
}

bm_status bm_results_write_json(FILE *out, const bm_device_info *machine,
                                const bm_result *results, size_t count)
{
    if (out == NULL || machine == NULL || (count > 0 && results == NULL)) {
        return BM_ERR_ARG;
    }
    for (size_t i = 0; i < count; i++) {
        bm_status status = validate_result(&results[i]);
        if (status != BM_OK) {
            return status;
        }
    }

    BM_WRITE(fputs("{\n", out));

    bm_status status = write_u64_field(out, LEVEL_DOCUMENT, "schema_version", 1,
                                       0);
    if (status == BM_OK) {
        status = bm_json_write_name(out, BM_JSON_INDENT, LEVEL_DOCUMENT,
                                    "machine");
    }
    if (status == BM_OK) {
        status = bm_device_info_write_json(out, machine, BM_JSON_INDENT,
                                           LEVEL_DOCUMENT);
    }
    if (status == BM_OK) {
        BM_WRITE(fputs(",\n", out));
        status = bm_json_write_name(out, BM_JSON_INDENT, LEVEL_DOCUMENT,
                                    "results");
    }
    if (status != BM_OK) {
        return status;
    }

    if (count == 0) {
        BM_WRITE(fputs("[]\n", out));
    } else {
        BM_WRITE(fputs("[\n", out));
        for (size_t i = 0; i < count; i++) {
            status = write_result(out, &results[i], i + 1 == count);
            if (status != BM_OK) {
                return status;
            }
        }
        status = bm_json_write_indent(out, BM_JSON_INDENT, LEVEL_DOCUMENT);
        if (status != BM_OK) {
            return status;
        }
        BM_WRITE(fputs("]\n", out));
    }

    BM_WRITE(fputs("}\n", out));
    return BM_OK;
}

// Creates a file named path plus a dot and random characters, refused if the
// name already exists. The mode is 0666 and open applies the umask to it, so
// the document gets the permissions every other file this user creates does.
// Returns the descriptor, or -1 with errno set.
static int create_temp(const char *path, size_t length, char *temp)
{
    static const char letters[] =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

    memcpy(temp, path, length);
    temp[length] = '.';
    for (int attempt = 0; attempt < 100; attempt++) {
        for (size_t i = 0; i < BM_TEMP_SUFFIX; i++) {
            temp[length + 1 + i] =
                letters[arc4random_uniform(sizeof letters - 1)];
        }
        temp[length + 1 + BM_TEMP_SUFFIX] = '\0';
        int fd = open(temp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
        if (fd >= 0 || errno != EEXIST) {
            return fd;
        }
    }
    errno = EEXIST;
    return -1;
}

bm_status bm_results_write_json_file(const char *path,
                                     const bm_device_info *machine,
                                     const bm_result *results, size_t count)
{
    if (path == NULL || machine == NULL || (count > 0 && results == NULL)) {
        return BM_ERR_ARG;
    }

    size_t length = strlen(path);
    if (length > SIZE_MAX - BM_TEMP_SUFFIX - 2) {
        return BM_ERR_MEMORY;
    }
    char *temp = malloc(length + BM_TEMP_SUFFIX + 2);
    if (temp == NULL) {
        return BM_ERR_MEMORY;
    }

    // A document that replaces a regular file keeps that file's permissions,
    // so rewriting a private document leaves it private.
    struct stat existing;
    int keep_mode = lstat(path, &existing) == 0 && S_ISREG(existing.st_mode);

    int fd = create_temp(path, length, temp);
    if (fd >= 0 && keep_mode &&
        fchmod(fd, existing.st_mode & (S_IRWXU | S_IRWXG | S_IRWXO)) != 0) {
        int error = errno;
        close(fd);
        unlink(temp);
        errno = error;
        fd = -1;
    }
    if (fd < 0) {
        int error = errno;
        free(temp);
        errno = error;
        return BM_ERR_WRITE;
    }

    bm_status status = BM_OK;
    int error = 0;
    FILE *file = fdopen(fd, "w");
    if (file == NULL) {
        status = BM_ERR_WRITE;
        error = errno;
        close(fd);
    } else {
        status = bm_results_write_json(file, machine, results, count);
        if (status == BM_ERR_WRITE) {
            error = errno;
        }
        if (status == BM_OK && fflush(file) != 0) {
            status = BM_ERR_WRITE;
            error = errno;
        }
        if (fclose(file) != 0 && status == BM_OK) {
            status = BM_ERR_WRITE;
            error = errno;
        }
    }

    if (status == BM_OK && rename(temp, path) != 0) {
        status = BM_ERR_WRITE;
        error = errno;
    }
    if (status != BM_OK) {
        unlink(temp);
        if (error != 0) {
            errno = error;
        }
    }
    free(temp);
    return status;
}
