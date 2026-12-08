// SPDX-License-Identifier: Apache-2.0
#include <stdio.h>
#include <string.h>

#include <baremetal/isa.h>

uint64_t bm_isa_field_value(const unsigned char *bytes,
                            const bm_isa_field *field)
{
    uint64_t value = 0;
    for (unsigned bit = 0; bit < field->width; bit++) {
        unsigned at = field->offset + bit;
        value |= (uint64_t)((bytes[at / 8] >> (at % 8)) & 1u) << bit;
    }
    return value;
}

const bm_isa_encoding *bm_isa_match(const unsigned char *bytes, size_t length)
{
    for (size_t r = 0; r < bm_isa_g16_count; r++) {
        const bm_isa_encoding *row = &bm_isa_g16[r];
        if (row->length != length) {
            continue;
        }
        size_t b = 0;
        while (b < length &&
               (bytes[b] & row->match_mask[b]) == row->match_bits[b]) {
            b++;
        }
        if (b == length) {
            return row;
        }
    }
    return NULL;
}

static void record(bm_insn *insns, size_t capacity, size_t *count,
                   const unsigned char *body, size_t offset, size_t length,
                   const bm_isa_encoding *row)
{
    if (*count < capacity) {
        bm_insn *insn = &insns[*count];
        memset(insn, 0, sizeof *insn);
        insn->offset = offset;
        insn->length = (uint8_t)length;
        insn->encoding = row;
        if (row != NULL) {
            for (size_t f = 0; f < row->field_count && f < BM_ISA_MAX_FIELDS;
                 f++) {
                insn->values[f] = bm_isa_field_value(body + offset,
                                                     &row->fields[f]);
            }
        }
    }
    (*count)++;
}

// Walks one program from at, recording instructions until a stop. Returns the
// offset after the stop, or sets the fault fields and returns 0.
static size_t walk_program(const unsigned char *body, size_t at, size_t limit,
                           bm_insn *insns, size_t capacity, size_t *count,
                           bm_isa_body *result)
{
    for (;;) {
        size_t left = limit - at;
        size_t length = bm_isa_length(body + at, left);
        if (length == 0 || length > left) {
            result->fault_offset = at;
            result->fault_left = left;
            result->fault_needed = length;
            return 0;
        }
        const bm_isa_encoding *row = bm_isa_match(body + at, length);
        record(insns, capacity, count, body, at, length, row);
        result->unknown += row == NULL;
        at += length;
        if (row == bm_isa_stop()) {
            return at;
        }
    }
}

bm_status bm_isa_segment(const unsigned char *body, size_t size,
                         const size_t *starts, const char *const *names,
                         size_t start_count, bm_insn *insns, size_t capacity,
                         size_t *count, bm_isa_body *result)
{
    if (body == NULL || starts == NULL || count == NULL || result == NULL ||
        start_count == 0 || start_count > BM_ISA_MAX_RANGES ||
        (insns == NULL && capacity != 0)) {
        return BM_ERR_ARG;
    }
    memset(result, 0, sizeof *result);
    *count = 0;
    for (size_t p = 0; p < start_count; p++) {
        if (starts[p] >= size || (p > 0 && starts[p] <= starts[p - 1])) {
            return BM_ERR_ARG;
        }
    }

    for (size_t p = 0; p < start_count; p++) {
        size_t limit = p + 1 < start_count ? starts[p + 1] : size;
        bm_isa_range *range = &result->ranges[result->range_count++];
        snprintf(range->name, sizeof range->name, "%s",
                 names != NULL && names[p] != NULL ? names[p] : "");
        range->start = starts[p];
        size_t end = walk_program(body, starts[p], limit, insns, capacity,
                                  count, result);
        if (end == 0) {
            range->end = result->fault_offset;
            result->code_bytes += size - range->start;
            return BM_ERR_FORMAT;
        }
        range->end = end;
        result->code_bytes += end - range->start;
        result->segmented_bytes += end - range->start;
        result->padding_bytes += limit - end;
    }
    return BM_OK;
}

bm_status bm_isa_program_starts(const unsigned char *body, size_t size,
                                size_t *starts, size_t capacity,
                                size_t *count, bm_isa_body *result)
{
    if (body == NULL || starts == NULL || count == NULL || result == NULL) {
        return BM_ERR_ARG;
    }
    memset(result, 0, sizeof *result);
    *count = 0;
    size_t at = 0;
    while (at < size) {
        if (*count == capacity) {
            return BM_ERR_RANGE;
        }
        size_t start = at;
        starts[(*count)++] = at;
        size_t ignored = 0;
        at = walk_program(body, at, size, NULL, 0, &ignored, result);
        if (at == 0) {
            result->code_bytes += size - start;
            return BM_ERR_FORMAT;
        }
        result->code_bytes += at - start;
        result->segmented_bytes += at - start;
        size_t code_end = at;
        while (at + 2 <= size &&
               (body[at] | body[at + 1] << 8) == BM_ISA_G16_FILL) {
            at += 2;
        }
        result->padding_bytes += at - code_end;
    }
    return BM_OK;
}
