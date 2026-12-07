// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_JSON_WRITE_H
#define BAREMETAL_JSON_WRITE_H

#include <stdio.h>

#include <baremetal/status.h>

// fprintf, fputs and fputc report a failure as a negative value, and only a
// negative value is promised, so the test is not against EOF.
#define BM_WRITE(expr)                                                         \
    do {                                                                       \
        if ((expr) < 0) {                                                      \
            return BM_ERR_WRITE;                                               \
        }                                                                      \
    } while (0)

// Writes text as a JSON string, with the quotation mark, the reverse solidus
// and the control characters RFC 8259 requires escaped and every other byte
// written as it is.
static inline bm_status bm_json_write_string(FILE *out, const char *text)
{
    BM_WRITE(fputc('"', out));
    for (const unsigned char *at = (const unsigned char *)text; *at != '\0';
         at++) {
        switch (*at) {
        case '"':
            BM_WRITE(fputs("\\\"", out));
            break;
        case '\\':
            BM_WRITE(fputs("\\\\", out));
            break;
        case '\b':
            BM_WRITE(fputs("\\b", out));
            break;
        case '\f':
            BM_WRITE(fputs("\\f", out));
            break;
        case '\n':
            BM_WRITE(fputs("\\n", out));
            break;
        case '\r':
            BM_WRITE(fputs("\\r", out));
            break;
        case '\t':
            BM_WRITE(fputs("\\t", out));
            break;
        default:
            if (*at < 0x20) {
                BM_WRITE(fprintf(out, "\\u%04x", *at));
            } else {
                BM_WRITE(fputc(*at, out));
            }
            break;
        }
    }
    BM_WRITE(fputc('"', out));
    return BM_OK;
}

// Writes indent * level spaces, so a key at level sits that far in.
static inline bm_status bm_json_write_indent(FILE *out, int indent, int level)
{
    for (int i = 0; i < indent * level; i++) {
        BM_WRITE(fputc(' ', out));
    }
    return BM_OK;
}

// Writes a key indented to level, followed by the colon that introduces its
// value.
static inline bm_status bm_json_write_name(FILE *out, int indent, int level,
                                           const char *name)
{
    bm_status status = bm_json_write_indent(out, indent, level);
    if (status != BM_OK) {
        return status;
    }
    status = bm_json_write_string(out, name);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs(": ", out));
    return BM_OK;
}

// Ends a field: a comma when another one follows it, a newline when it is the
// last in its object.
static inline bm_status bm_json_write_end(FILE *out, int last)
{
    BM_WRITE(fputs(last ? "\n" : ",\n", out));
    return BM_OK;
}

#endif
