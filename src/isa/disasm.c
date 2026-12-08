// SPDX-License-Identifier: Apache-2.0
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include <baremetal/isa.h>

bm_status bm_isa_decode(const unsigned char *bytes, size_t available,
                        size_t offset, bm_insn *insn)
{
    if (bytes == NULL || insn == NULL) {
        return BM_ERR_ARG;
    }
    memset(insn, 0, sizeof *insn);
    insn->offset = offset;
    size_t length = bm_isa_length(bytes, available);
    if (length == 0 || length > available || length > BM_ISA_MAX_LENGTH) {
        return BM_ERR_FORMAT;
    }
    insn->length = (uint8_t)length;
    insn->encoding = bm_isa_match(bytes, length);
    if (insn->encoding != NULL) {
        for (size_t f = 0; f < insn->encoding->field_count; f++) {
            insn->values[f] =
                bm_isa_field_value(bytes, &insn->encoding->fields[f]);
        }
    }
    return BM_OK;
}

// Fields whose confirm rows proved only the values up to highest.
static const struct {
    const char *mnemonic;
    const char *field;
    uint64_t highest;
} partly_confirmed[] = {
    // Bits 46 and 47 of the index: the compiler sets bit 47 after an iadd
    // (r128 to r186 in the corpus), and flipping it changes every element in
    // a way no confirm row predicts.
    {"ld", "idx", 63},
};

int bm_isa_value_confirmed(const bm_isa_encoding *row, size_t field,
                           uint64_t value)
{
    if (row == NULL || field >= row->field_count ||
        row->fields[field].confirm == NULL) {
        return 0;
    }
    for (size_t p = 0; p < sizeof partly_confirmed / sizeof partly_confirmed[0];
         p++) {
        if (strcmp(row->mnemonic, partly_confirmed[p].mnemonic) == 0 &&
            strcmp(row->fields[field].name, partly_confirmed[p].field) == 0) {
            return value <= partly_confirmed[p].highest;
        }
    }
    return 1;
}

struct text {
    char *out;
    size_t size;
    size_t used;
    int overflow;
};

static void put(struct text *t, const char *format, ...)
{
    va_list arguments;
    va_start(arguments, format);
    int n = vsnprintf(t->out + t->used, t->size - t->used, format, arguments);
    va_end(arguments);
    if (n < 0 || (size_t)n >= t->size - t->used) {
        t->overflow = 1;
        t->used = t->size - 1;
        return;
    }
    t->used += (size_t)n;
}

bm_status bm_isa_format(const bm_insn *insn, const unsigned char *bytes,
                        int mark, char *out, size_t size)
{
    if (insn == NULL || out == NULL || size == 0 ||
        (insn->encoding == NULL && bytes == NULL)) {
        return BM_ERR_ARG;
    }
    struct text t = {out, size, 0, 0};
    out[0] = '\0';
    const bm_isa_encoding *row = insn->encoding;
    if (row == NULL) {
        put(&t, ".raw 0x");
        for (size_t b = 0; b < insn->length; b++) {
            put(&t, "%02x", bytes[b]);
        }
        return t.overflow ? BM_ERR_RANGE : BM_OK;
    }
    put(&t, "%s", row->mnemonic);
    for (size_t f = 0; f < row->field_count; f++) {
        const bm_isa_field *field = &row->fields[f];
        if (field->kind == BM_ISA_FIELD_FLAG && insn->values[f] != 0) {
            put(&t, ".%s%s", field->name,
                mark && !bm_isa_value_confirmed(row, f, 1) ? "?" : "");
        }
    }
    size_t operands = 0;
    for (size_t f = 0; f < row->field_count; f++) {
        const bm_isa_field *field = &row->fields[f];
        uint64_t value = insn->values[f];
        const char *unconfirmed =
            mark && !bm_isa_value_confirmed(row, f, value) ? "?" : "";
        if (field->kind == BM_ISA_FIELD_UNKNOWN ||
            field->kind == BM_ISA_FIELD_FLAG) {
            continue;
        }
        put(&t, operands++ == 0 ? " " : ", ");
        switch (field->kind) {
        case BM_ISA_FIELD_REGISTER:
            put(&t, "r%llu", (unsigned long long)value);
            break;
        case BM_ISA_FIELD_UNIFORM:
            put(&t, "u%llu", (unsigned long long)value);
            break;
        case BM_ISA_FIELD_FLOAT:
            put(&t, "%gf", (double)bm_isa_float_decode(value));
            break;
        default:
            put(&t, "%llu", (unsigned long long)value);
            break;
        }
        put(&t, "%s", unconfirmed);
    }
    for (size_t f = 0; f < row->field_count; f++) {
        const bm_isa_field *field = &row->fields[f];
        if (field->kind == BM_ISA_FIELD_UNKNOWN && insn->values[f] != 0) {
            put(&t, " %s=0x%llx", field->name,
                (unsigned long long)insn->values[f]);
        }
    }
    return t.overflow ? BM_ERR_RANGE : BM_OK;
}

static bm_status write_line(FILE *out, const unsigned char *body,
                            const bm_insn *insn, int asm_syntax)
{
    char text[512];
    bm_status status =
        bm_isa_format(insn, body + insn->offset, 1, text, sizeof text);
    if (status != BM_OK) {
        return status;
    }
    if (!asm_syntax) {
        char bytes[3 * BM_ISA_MAX_LENGTH + 1] = "";
        for (size_t b = 0; b < insn->length; b++) {
            snprintf(bytes + 3 * b, sizeof bytes - 3 * b, "%02x ",
                     body[insn->offset + b]);
        }
        bytes[3 * insn->length - 1] = '\0';
        if (fprintf(out, "0x%04zx  %-41s  ", insn->offset, bytes) < 0) {
            return BM_ERR_WRITE;
        }
    }
    return fprintf(out, "%s\n", text) < 0 ? BM_ERR_WRITE : BM_OK;
}

bm_status bm_isa_disassemble(FILE *out, const unsigned char *body, size_t size,
                             int asm_syntax)
{
    if (out == NULL || body == NULL) {
        return BM_ERR_ARG;
    }
    size_t at = 0;
    while (at < size) {
        bm_insn insn;
        bm_status status = bm_isa_decode(body + at, size - at, at, &insn);
        if (status != BM_OK) {
            return status;
        }
        if ((status = write_line(out, body, &insn, asm_syntax)) != BM_OK) {
            return status;
        }
        at += insn.length;
        if (insn.encoding != bm_isa_stop()) {
            continue;
        }
        size_t fill = at;
        while (fill + 2 <= size &&
               (body[fill] | body[fill + 1] << 8) == BM_ISA_G16_FILL) {
            fill += 2;
        }
        if (fill > at) {
            if (!asm_syntax &&
                fprintf(out, "0x%04zx  %-41s  ", at, "") < 0) {
                return BM_ERR_WRITE;
            }
            if (fprintf(out, ".pad %zu\n", fill - at) < 0) {
                return BM_ERR_WRITE;
            }
            at = fill;
        }
    }
    return BM_OK;
}
