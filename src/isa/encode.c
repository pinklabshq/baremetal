// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <string.h>

#include <baremetal/isa.h>

bm_status bm_isa_encode(const bm_isa_encoding *row, const uint64_t *values,
                        unsigned char *out)
{
    if (row == NULL || out == NULL || (values == NULL && row->field_count)) {
        return BM_ERR_ARG;
    }
    unsigned char bytes[BM_ISA_MAX_LENGTH];
    memcpy(bytes, row->match_bits, row->length);
    for (size_t f = 0; f < row->field_count; f++) {
        const bm_isa_field *field = &row->fields[f];
        if (field->width < 64 && values[f] >> field->width != 0) {
            return BM_ERR_RANGE;
        }
        for (unsigned bit = 0; bit < field->width; bit++) {
            unsigned at = field->offset + bit;
            unsigned char mask = (unsigned char)(1u << (at % 8));
            if ((values[f] >> bit) & 1u) {
                bytes[at / 8] |= mask;
            } else {
                bytes[at / 8] &= (unsigned char)~mask;
            }
        }
    }
    memcpy(out, bytes, row->length);
    return BM_OK;
}

// A compact float literal is six bits, eeemmm: an exponent biased by 3 and a
// three-bit fraction, with exponent 0 holding m / 32 and no sign.
float bm_isa_float_decode(uint64_t field)
{
    unsigned exponent = (unsigned)(field >> 3) & 7u;
    unsigned fraction = (unsigned)field & 7u;
    if (exponent == 0) {
        return (float)fraction / 32.0f;
    }
    float value = 1.0f + (float)fraction / 8.0f;
    for (unsigned e = 3; e < exponent; e++) {
        value *= 2.0f;
    }
    for (unsigned e = exponent; e < 3; e++) {
        value /= 2.0f;
    }
    return value;
}

bm_status bm_isa_float_encode(float value, uint64_t *field)
{
    if (field == NULL) {
        return BM_ERR_ARG;
    }
    for (uint64_t candidate = 0; candidate < 64; candidate++) {
        if (bm_isa_float_decode(candidate) == value &&
            !(value == 0.0f && signbit(value))) {
            *field = candidate;
            return BM_OK;
        }
    }
    return BM_ERR_RANGE;
}
