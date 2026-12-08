// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_JSON_WRITE_H
#define BAREMETAL_JSON_WRITE_H

#include <stddef.h>
#include <stdio.h>
#include <xlocale.h>

#include <baremetal/status.h>

// fprintf, fputs and fputc report a failure as a negative value, and only a
// negative value is promised, so the test is not against EOF.
#define BM_WRITE(expr)                                                         \
    do {                                                                       \
        if ((expr) < 0) {                                                      \
            return BM_ERR_WRITE;                                               \
        }                                                                      \
    } while (0)

// The length of the well-formed UTF-8 sequence that starts at text, or the
// length of the longest prefix of one when the sequence is cut short or holds
// a byte it cannot, which is 1 for a byte that cannot start a sequence at all.
// valid is set to 1 only for a whole, well-formed sequence. The ranges are the
// ones in table 3-7 of the Unicode standard, so overlong forms, surrogates and
// code points past U+10FFFF are refused.
static inline size_t bm_json_utf8_length(const unsigned char *text, int *valid)
{
    unsigned char lead = text[0];
    unsigned char low = 0x80;
    unsigned char high = 0xbf;
    size_t length = 0;

    if (lead < 0x80) {
        *valid = 1;
        return 1;
    }
    if (lead >= 0xc2 && lead <= 0xdf) {
        length = 2;
    } else if (lead >= 0xe0 && lead <= 0xef) {
        length = 3;
        low = lead == 0xe0 ? 0xa0 : 0x80;
        high = lead == 0xed ? 0x9f : 0xbf;
    } else if (lead >= 0xf0 && lead <= 0xf4) {
        length = 4;
        low = lead == 0xf0 ? 0x90 : 0x80;
        high = lead == 0xf4 ? 0x8f : 0xbf;
    } else {
        *valid = 0;
        return 1;
    }

    for (size_t i = 1; i < length; i++) {
        unsigned char next = text[i];
        if (next < low || next > high) {
            *valid = 0;
            return i;
        }
        low = 0x80;
        high = 0xbf;
    }
    *valid = 1;
    return length;
}

// Writes text as a JSON string, with the quotation mark, the reverse solidus
// and the control characters RFC 8259 requires escaped. RFC 8259 also requires
// UTF-8, so each sequence that is not well-formed UTF-8 becomes one U+FFFD
// replacement character, the same substitution Python's "replace" error handler
// makes, and every document stays readable by a strict parser.
static inline bm_status bm_json_write_string(FILE *out, const char *text)
{
    BM_WRITE(fputc('"', out));
    const unsigned char *at = (const unsigned char *)text;
    while (*at != '\0') {
        if (*at >= 0x80) {
            int valid = 0;
            size_t length = bm_json_utf8_length(at, &valid);
            if (valid) {
                if (fwrite(at, 1, length, out) != length) {
                    return BM_ERR_WRITE;
                }
            } else {
                BM_WRITE(fputs("\xef\xbf\xbd", out));
            }
            at += length;
            continue;
        }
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
        at++;
    }
    BM_WRITE(fputc('"', out));
    return BM_OK;
}

// Writes value with %.17g, enough digits to read back the same double. The
// format runs in the C locale whatever the process locale is, because a host
// program that sets LC_NUMERIC to a locale with a decimal comma would
// otherwise get 50,5 and an invalid document.
static inline bm_status bm_json_write_double(FILE *out, double value)
{
    BM_WRITE(fprintf_l(out, NULL, "%.17g", value));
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
