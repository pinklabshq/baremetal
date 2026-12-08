// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <baremetal/archive.h>
#include <baremetal/corpus.h>
#include <baremetal/device.h>

#include "json_write.h"

// The nested Mach-O that __TEXT,__compute holds. Only the load commands that
// describe the code section and its symbols are read, and every field is
// bounds checked against the section, because those bytes come from a compiled
// artifact.
#define NESTED_MAGIC_64 0xfeedfacfu
#define NESTED_HEADER_BYTES 32u
#define NESTED_LC_SYMTAB 0x2u
#define NESTED_LC_SEGMENT_64 0x19u
#define NESTED_SEGMENT_BYTES 72u
#define NESTED_SECTION_BYTES 80u
#define NESTED_NLIST_BYTES 16u
#define NESTED_N_TYPE_MASK 0x0eu
#define NESTED_N_SECT 0x0eu

// The single token the operation axis substitutes, and the name an entry
// carries for it.
typedef enum corpus_op {
    CORPUS_OP_ADD = 0,
    CORPUS_OP_SUB,
    CORPUS_OP_MUL,
    CORPUS_OP_FMA,
    CORPUS_OP_MIN,
    CORPUS_OP_MAX,
    CORPUS_OP_NEG,
    CORPUS_OP_ABS,
    CORPUS_OP_IADD,
    CORPUS_OP_IMUL,
    CORPUS_OP_SHL,
    CORPUS_OP_COUNT
} corpus_op;

static const struct {
    const char *token;
    const char *name;
} op_tokens[CORPUS_OP_COUNT] = {
    {"fadd", "fadd"}, {"fsub", "fsub"}, {"fmul", "fmul"},
    {"ffma", "ffma"}, {"fmin", "fmin"}, {"fmax", "fmax"},
    {"fneg", "fneg"}, {"fabsv", "fabs"}, {"iadd", "iadd"},
    {"imul", "imul"}, {"ishl", "ishl"},
};

// The operations integer storage can run. A float operation on integer storage
// would have to convert a float back to an integer, and the machine and C do not
// agree on that conversion outside the range of the type, so those rows are not
// generated at all.
static int op_runs_on_integers(corpus_op op)
{
    switch (op) {
    case CORPUS_OP_ADD:
    case CORPUS_OP_SUB:
    case CORPUS_OP_MUL:
    case CORPUS_OP_IADD:
    case CORPUS_OP_IMUL:
    case CORPUS_OP_SHL:
        return 1;
    default:
        return 0;
    }
}

// Negate and absolute value read one operand, so the scaled y and every value
// after the first are dead in their rows.
static int op_is_unary(corpus_op op)
{
    return op == CORPUS_OP_NEG || op == CORPUS_OP_ABS;
}

static const char *const type_tokens[] = {"float", "half", "int", "uint",
                                          "short"};
static const char *const type_names[] = {"f32", "f16", "i32", "u32", "i16"};
#define TYPE_COUNT (sizeof type_names / sizeof type_names[0])

static const char *const axis_names[] = {"operation", "constant", "register",
                                         "address",   "thread",   "special"};

static const char *const position_tokens[] = {
    "thread_position_in_grid", "thread_position_in_threadgroup",
    "thread_index_in_simdgroup"};

static const char *const position_names[] = {"grid", "group", "lane"};

static const uint32_t live_values[] = {2, 4, 8, 16, 32, 64, 128};
#define LIVE_COUNT (sizeof live_values / sizeof live_values[0])

// The float literals the constant axis substitutes, and the integer literals it
// substitutes into integer storage.
static const struct {
    const char *name;
    const char *token;
    float value;
} float_constants[] = {
    {"0", "0.0f", 0.0f},
    {"1", "1.0f", 1.0f},
    {"1p5", "1.5f", 1.5f},
    {"2p5", "2.5f", 2.5f},
    {"neg1", "-1.0f", -1.0f},
    {"3p14159", "3.14159f", 3.14159f},
    {"1e30", "1e30f", 1e30f},
};
#define FLOAT_CONSTANT_COUNT                                                     \
    (sizeof float_constants / sizeof float_constants[0])

static const struct {
    const char *name;
    const char *token;
    float value;
} integer_constants[] = {
    {"1", "1", 1.0f},       {"255", "255", 255.0f},     {"256", "256", 256.0f},
    {"65535", "65535", 65535.0f}, {"65536", "65536", 65536.0f},
};
#define INTEGER_CONSTANT_COUNT                                                   \
    (sizeof integer_constants / sizeof integer_constants[0])

// The literals an operation is crossed with: one the encoding carries as an
// immediate, a second immediate, and one it pools.
static const size_t crossed_constants[] = {2, 3, 5};
#define CROSSED_CONSTANT_COUNT                                                   \
    (sizeof crossed_constants / sizeof crossed_constants[0])

static const uint32_t offset_values[] = {0, 1, 2, 64, 4096};
#define OFFSET_COUNT (sizeof offset_values / sizeof offset_values[0])

const char *bm_corpus_axis_name(bm_corpus_axis axis)
{
    if ((size_t)axis >= sizeof axis_names / sizeof axis_names[0]) {
        return "unknown";
    }
    return axis_names[axis];
}

const char *bm_corpus_type_name(bm_corpus_type type)
{
    if ((size_t)type >= TYPE_COUNT) {
        return "unknown";
    }
    return type_names[type];
}

size_t bm_corpus_type_size(bm_corpus_type type)
{
    switch (type) {
    case BM_CORPUS_TYPE_F32:
    case BM_CORPUS_TYPE_I32:
    case BM_CORPUS_TYPE_U32:
        return 4;
    case BM_CORPUS_TYPE_F16:
    case BM_CORPUS_TYPE_I16:
        return 2;
    }
    return 0;
}

static int type_is_integer(bm_corpus_type type)
{
    return type != BM_CORPUS_TYPE_F32 && type != BM_CORPUS_TYPE_F16;
}

// How many elements a row writes. A grid position reaches every element, and a
// group or lane position only reaches the indices below one group or one SIMD
// group, which every later thread rewrites with the same value.
static uint32_t corpus_write_width(const bm_corpus_entry *entry,
                                   const bm_corpus_inputs *inputs)
{
    switch (entry->position) {
    case 1:
        return inputs->threads_per_group;
    case 2:
        return BM_CORPUS_SIMD_WIDTH;
    default:
        return inputs->elements;
    }
}

// The arithmetic of one row, in the storage type the row declares. Integer
// arithmetic runs in uint32_t, where it wraps, and truncates to the unsigned
// type of the storage width, which is what the instruction does, so an
// overflow agrees on both sides. A narrower operand would promote to int,
// where an overflow is undefined.
#define CORPUS_INTEGER_OPS(SUFFIX, CT, UT)                                       \
    static inline CT convert_##SUFFIX(float value)                               \
    {                                                                            \
        return (CT)(UT)(int64_t)value;                                           \
    }                                                                            \
    static inline CT op_add_##SUFFIX(CT u, CT w)                                 \
    {                                                                            \
        return (CT)(UT)((uint32_t)(UT)u + (uint32_t)(UT)w);                      \
    }                                                                            \
    static inline CT op_sub_##SUFFIX(CT u, CT w)                                 \
    {                                                                            \
        return (CT)(UT)((uint32_t)(UT)u - (uint32_t)(UT)w);                      \
    }                                                                            \
    static inline CT op_mul_##SUFFIX(CT u, CT w)                                 \
    {                                                                            \
        return (CT)(UT)((uint32_t)(UT)u * (uint32_t)(UT)w);                      \
    }                                                                            \
    static inline CT op_shl_##SUFFIX(CT u, CT w)                                 \
    {                                                                            \
        return (CT)(UT)((uint32_t)(int32_t)u << ((uint32_t)(int32_t)w & 7u));    \
    }

#define CORPUS_FLOAT_OPS(SUFFIX, CT)                                             \
    static inline CT convert_##SUFFIX(float value) { return (CT)value; }         \
    static inline CT op_add_##SUFFIX(CT u, CT w) { return (CT)(u + w); }         \
    static inline CT op_sub_##SUFFIX(CT u, CT w) { return (CT)(u - w); }         \
    static inline CT op_mul_##SUFFIX(CT u, CT w) { return (CT)(u * w); }         \
    static inline CT op_shl_##SUFFIX(CT u, CT w)                                 \
    {                                                                            \
        return (CT)(int32_t)((uint32_t)(int32_t)u                                \
                             << ((uint32_t)(int32_t)w & 7u));                    \
    }

// One dispatch per operation, so the loop below reads the same way whatever the
// row's operation is. The float operations convert through float, as the
// source does, and integer add and multiply wrap through 32 bits.
#define CORPUS_APPLY(SUFFIX, CT)                                                 \
    static inline CT apply_##SUFFIX(const bm_corpus_entry *entry, CT u, CT w,    \
                                    float a)                                     \
    {                                                                            \
        float first = (float)u;                                                  \
        float second = (float)w;                                                 \
        switch ((corpus_op)entry->op) {                                          \
        case CORPUS_OP_ADD:                                                      \
            return op_add_##SUFFIX(u, w);                                        \
        case CORPUS_OP_SUB:                                                      \
            return op_sub_##SUFFIX(u, w);                                        \
        case CORPUS_OP_MUL:                                                      \
            return op_mul_##SUFFIX(u, w);                                        \
        case CORPUS_OP_FMA:                                                      \
            return (CT)__builtin_fmaf(first, second, a);                         \
        case CORPUS_OP_MIN:                                                      \
            return (CT)(first < second ? first : second);                        \
        case CORPUS_OP_MAX:                                                      \
            return (CT)(first > second ? first : second);                        \
        case CORPUS_OP_NEG:                                                      \
            return (CT)(-first);                                                 \
        case CORPUS_OP_ABS:                                                      \
            return (CT)__builtin_fabsf(first);                                   \
        case CORPUS_OP_IADD:                                                     \
            return (CT)(int32_t)((uint32_t)(int32_t)u + (uint32_t)(int32_t)w);   \
        case CORPUS_OP_IMUL:                                                     \
            return (CT)(int32_t)((uint32_t)(int32_t)u * (uint32_t)(int32_t)w);   \
        case CORPUS_OP_SHL:                                                      \
            return op_shl_##SUFFIX(u, w);                                        \
        case CORPUS_OP_COUNT:                                                    \
            break;                                                               \
        }                                                                        \
        return (CT)0;                                                            \
    }

// The base kernel, in C: the first value combined with the scaled y, then every
// later value in order and again in reverse.
#define CORPUS_REFERENCE(SUFFIX, CT)                                             \
    static void reference_##SUFFIX(const bm_corpus_entry *entry,                 \
                                   const bm_corpus_inputs *inputs,               \
                                   uint32_t index, void *out)                    \
    {                                                                            \
        if (index >= corpus_write_width(entry, inputs)) {                        \
            *(CT *)out = (CT)0;                                                  \
            return;                                                              \
        }                                                                        \
        const CT *x = (const CT *)inputs->x;                                     \
        const CT *y = (const CT *)inputs->y;                                     \
        const CT *v = (entry->buffer == 'y' ? y : x) + index + entry->offset;    \
        CT scaled = op_mul_##SUFFIX(convert_##SUFFIX(inputs->constant),          \
                                    y[index]);                                   \
        CT acc = apply_##SUFFIX(entry, v[0], scaled, inputs->a);                 \
        for (uint32_t j = 1; j < entry->live; j++) {                             \
            acc = apply_##SUFFIX(entry, acc, v[j], inputs->a);                   \
        }                                                                        \
        for (uint32_t j = entry->live - 1; j > 0; j--) {                         \
            acc = apply_##SUFFIX(entry, acc, v[j], inputs->a);                   \
        }                                                                        \
        *(CT *)out = acc;                                                        \
    }

CORPUS_FLOAT_OPS(f32, float)
CORPUS_FLOAT_OPS(f16, _Float16)
CORPUS_INTEGER_OPS(i32, int32_t, uint32_t)
CORPUS_INTEGER_OPS(u32, uint32_t, uint32_t)
CORPUS_INTEGER_OPS(i16, int16_t, uint16_t)
CORPUS_APPLY(f32, float)
CORPUS_APPLY(f16, _Float16)
CORPUS_APPLY(i32, int32_t)
CORPUS_APPLY(u32, uint32_t)
CORPUS_APPLY(i16, int16_t)
CORPUS_REFERENCE(f32, float)
CORPUS_REFERENCE(f16, _Float16)
CORPUS_REFERENCE(i32, int32_t)
CORPUS_REFERENCE(u32, uint32_t)
CORPUS_REFERENCE(i16, int16_t)

static bm_corpus_reference reference_for(bm_corpus_type type)
{
    switch (type) {
    case BM_CORPUS_TYPE_F32:
        return reference_f32;
    case BM_CORPUS_TYPE_F16:
        return reference_f16;
    case BM_CORPUS_TYPE_I32:
        return reference_i32;
    case BM_CORPUS_TYPE_U32:
        return reference_u32;
    case BM_CORPUS_TYPE_I16:
        return reference_i16;
    }
    return reference_f32;
}

static void reference_saxpy(const bm_corpus_entry *entry,
                            const bm_corpus_inputs *inputs, uint32_t index,
                            void *out)
{
    (void)entry;
    const float *x = (const float *)inputs->x;
    const float *y = (const float *)inputs->y;
    *(float *)out = __builtin_fmaf(inputs->a, x[index], y[index]);
}

static void reference_tid_tg(const bm_corpus_entry *entry,
                             const bm_corpus_inputs *inputs, uint32_t index,
                             void *out)
{
    (void)entry;
    *(float *)out = (float)(index % inputs->threads_per_group);
}

#define SPDX_LINE "// SPDX-License-Identifier: Apache-2.0\n"

static const char saxpy_source[] =
    SPDX_LINE
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "kernel void " BM_CORPUS_FUNCTION "(device float *out [[buffer(0)]],\n"
    "                 const device float *x [[buffer(1)]],\n"
    "                 const device float *y [[buffer(2)]],\n"
    "                 constant float &a [[buffer(3)]],\n"
    "                 uint i [[thread_position_in_grid]])\n"
    "{\n"
    "    out[i] = fma(a, x[i], y[i]);\n"
    "}\n";

// Two special-register reads: the grid position picks the element and the
// threadgroup position is the value, so replacing one selector with the other
// changes every output a group writes after its first.
static const char tid_tg_source[] =
    SPDX_LINE
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "kernel void " BM_CORPUS_FUNCTION "(device float *out [[buffer(0)]],\n"
    "                 const device float *x [[buffer(1)]],\n"
    "                 const device float *y [[buffer(2)]],\n"
    "                 constant float &a [[buffer(3)]],\n"
    "                 uint i [[thread_position_in_grid]],\n"
    "                 uint lid [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    out[i] = (float)lid;\n"
    "}\n";

// The source of every other row. Each axis owns one define, so two rows of one
// axis differ in exactly one token of this text.
//
// A row loads LIVE distinct elements, combines the first with K times y, then
// folds in every later value and folds them in again in reverse. The second
// pass needs every value after the first pass ends, and MTLMathModeSafe forbids
// reassociating the chain, so all LIVE values stay live in registers at once.
static const char source_template[] =
    SPDX_LINE
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "#define TYPE %s\n"
    "#define OP %s\n"
    "#define K %s\n"
    "#define LIVE %u\n"
    "#define BUF %s\n"
    "#define OFF %u\n"
    "#define POS %s\n"
    "\n"
    "#define fadd(u, w) ((TYPE)((u) + (w)))\n"
    "#define fsub(u, w) ((TYPE)((u) - (w)))\n"
    "#define fmul(u, w) ((TYPE)((u) * (w)))\n"
    "#define ffma(u, w) ((TYPE)metal::fma((float)(u), (float)(w), a))\n"
    "#define fmin(u, w) ((TYPE)metal::min((float)(u), (float)(w)))\n"
    "#define fmax(u, w) ((TYPE)metal::max((float)(u), (float)(w)))\n"
    "#define fneg(u, w) ((TYPE)(-(float)(u)))\n"
    "#define fabsv(u, w) ((TYPE)metal::fabs((float)(u)))\n"
    "#define iadd(u, w) ((TYPE)(int)((uint)(int)(u) + (uint)(int)(w)))\n"
    "#define imul(u, w) ((TYPE)(int)((uint)(int)(u) * (uint)(int)(w)))\n"
    "#define ishl(u, w) ((TYPE)(int)((uint)(int)(u) << ((uint)(int)(w) & 7u)))\n"
    "\n"
    "kernel void " BM_CORPUS_FUNCTION "(device TYPE *out [[buffer(0)]],\n"
    "                 const device TYPE *x [[buffer(1)]],\n"
    "                 const device TYPE *y [[buffer(2)]],\n"
    "                 constant float &a [[buffer(3)]],\n"
    "                 uint i [[POS]])\n"
    "{\n"
    "    TYPE v[LIVE];\n"
    "    _Pragma(\"clang loop unroll(full)\")\n"
    "    for (int j = 0; j < LIVE; ++j) {\n"
    "        v[j] = BUF[i + OFF + j];\n"
    "    }\n"
    "    TYPE acc = OP(v[0], (TYPE)K * y[i]);\n"
    "    _Pragma(\"clang loop unroll(full)\")\n"
    "    for (int j = 1; j < LIVE; ++j) {\n"
    "        acc = OP(acc, v[j]);\n"
    "    }\n"
    "    _Pragma(\"clang loop unroll(full)\")\n"
    "    for (int j = LIVE - 1; j > 0; --j) {\n"
    "        acc = OP(acc, v[j]);\n"
    "    }\n"
    "    out[i] = acc;\n"
    "}\n";

static bm_corpus_entry rows[BM_CORPUS_MAX_ROWS];
static size_t row_count;
static int rows_built;

static bm_corpus_entry *push_row(const char *name, bm_corpus_axis axis,
                                 const char *value, corpus_op op,
                                 bm_corpus_type type, char buffer,
                                 uint32_t offset, uint32_t live,
                                 uint32_t position, const char *constant_text,
                                 float constant)
{
    if (row_count == BM_CORPUS_MAX_ROWS) {
        return NULL;
    }
    // A float literal of an integer value on integer storage renders to the
    // same name as the integer literal, so the row that already holds the name
    // stays.
    for (size_t i = 0; i < row_count; i++) {
        if (strcmp(rows[i].name, name) == 0) {
            return NULL;
        }
    }
    bm_corpus_entry *row = &rows[row_count];
    memset(row, 0, sizeof *row);
    snprintf(row->name, sizeof row->name, "%s", name);
    snprintf(row->value, sizeof row->value, "%s", value);
    snprintf(row->constant_text, sizeof row->constant_text, "%s",
             constant_text);
    row->changes = (uint8_t)((op != CORPUS_OP_ADD ? 1 : 0) +
                             (type != BM_CORPUS_TYPE_F32 ? 1 : 0) +
                             (strcmp(constant_text, "1.0f") != 0 ? 1 : 0) +
                             (live != 1 ? 1 : 0) + (offset != 0 ? 1 : 0) +
                             (position != 0 ? 1 : 0) +
                             (buffer != 'x' ? 1 : 0));
    row->axis = axis;
    row->op = op;
    row->type = type;
    row->buffer = buffer;
    row->offset = offset;
    row->live = live;
    row->position = position;
    row->constant = constant;
    row->reference = reference_for(type);
    row_count++;
    return row;
}

static void push_special_row(const char *name, const char *source,
                             bm_corpus_reference reference)
{
    bm_corpus_entry *row =
        push_row(name, BM_CORPUS_AXIS_SPECIAL, name, CORPUS_OP_ADD,
                 BM_CORPUS_TYPE_F32, 'x', 0, 1, 0, "1.0f", 1.0f);
    if (row != NULL) {
        row->source = source;
        row->reference = reference;
        row->changes = 0;
    }
}

// An integer literal only reaches an integer immediate on integer storage, so
// those rows carry their own type and stand apart from the float literals.
static void push_constant_rows(void)
{
    static const bm_corpus_type types[] = {
        BM_CORPUS_TYPE_F32, BM_CORPUS_TYPE_F16, BM_CORPUS_TYPE_I32};
    char name[BM_CORPUS_NAME_BYTES];
    char value[24];

    for (size_t c = 0; c < INTEGER_CONSTANT_COUNT; c++) {
        snprintf(name, sizeof name, "const-i32-%s", integer_constants[c].name);
        snprintf(value, sizeof value, "i32-%s", integer_constants[c].name);
        push_row(name, BM_CORPUS_AXIS_CONSTANT, value, CORPUS_OP_ADD,
                 BM_CORPUS_TYPE_I32, 'x', 0, 1, 0, integer_constants[c].token,
                 integer_constants[c].value);
    }

    for (size_t c = 0; c < FLOAT_CONSTANT_COUNT; c++) {
        for (size_t t = 0; t < sizeof types / sizeof types[0]; t++) {
            // A literal outside the range of the storage type converts to a
            // value the language leaves undefined, so no reference can predict
            // what the machine writes.
            if (types[t] == BM_CORPUS_TYPE_I32 &&
                (float_constants[c].value > 2147483647.0f ||
                 float_constants[c].value < -2147483648.0f)) {
                continue;
            }
            snprintf(name, sizeof name, "const-%s-%s",
                     bm_corpus_type_name(types[t]), float_constants[c].name);
            snprintf(value, sizeof value, "%s-%s",
                     bm_corpus_type_name(types[t]), float_constants[c].name);
            push_row(name, BM_CORPUS_AXIS_CONSTANT, value, CORPUS_OP_ADD,
                     types[t], 'x', 0, 1, 0, float_constants[c].token,
                     float_constants[c].value);
        }
    }
}

static void push_address_rows(void)
{
    static const bm_corpus_type types[] = {BM_CORPUS_TYPE_F32,
                                           BM_CORPUS_TYPE_I32};
    char name[BM_CORPUS_NAME_BYTES];
    char value[24];

    // The output buffer is written by the same dispatch, so a row that read it
    // would depend on thread order; the axis reads the two input buffers only.
    push_row("addr-buf-2", BM_CORPUS_AXIS_ADDRESS, "buf-2", CORPUS_OP_ADD,
             BM_CORPUS_TYPE_F32, 'y', 0, 1, 0, "1.0f", 1.0f);
    for (size_t t = 0; t < sizeof types / sizeof types[0]; t++) {
        for (size_t o = 0; o < OFFSET_COUNT; o++) {
            if (types[t] == BM_CORPUS_TYPE_F32) {
                snprintf(name, sizeof name, "addr-off-%u", offset_values[o]);
                snprintf(value, sizeof value, "off-%u", offset_values[o]);
            } else {
                snprintf(name, sizeof name, "addr-%s-off-%u",
                         bm_corpus_type_name(types[t]), offset_values[o]);
                snprintf(value, sizeof value, "%s-off-%u",
                         bm_corpus_type_name(types[t]), offset_values[o]);
            }
            push_row(name, BM_CORPUS_AXIS_ADDRESS, value, CORPUS_OP_ADD,
                     types[t], 'x', offset_values[o], 1, 0, "1.0f", 1.0f);
        }
    }
}

static void push_register_rows(void)
{
    static const bm_corpus_type types[] = {
        BM_CORPUS_TYPE_F32, BM_CORPUS_TYPE_F16, BM_CORPUS_TYPE_I32};
    char name[BM_CORPUS_NAME_BYTES];
    char value[24];

    for (size_t t = 0; t < sizeof types / sizeof types[0]; t++) {
        for (size_t v = 0; v < LIVE_COUNT; v++) {
            if (types[t] == BM_CORPUS_TYPE_F32) {
                snprintf(name, sizeof name, "reg-%u", live_values[v]);
                snprintf(value, sizeof value, "%u", live_values[v]);
            } else {
                snprintf(name, sizeof name, "reg-%s-%u",
                         bm_corpus_type_name(types[t]), live_values[v]);
                snprintf(value, sizeof value, "%s-%u",
                         bm_corpus_type_name(types[t]), live_values[v]);
            }
            push_row(name, BM_CORPUS_AXIS_REGISTER, value, CORPUS_OP_ADD,
                     types[t], 'x', 0, live_values[v], 0, "1.0f", 1.0f);
        }
    }
}

static void push_thread_rows(void)
{
    static const bm_corpus_type types[] = {
        BM_CORPUS_TYPE_F32, BM_CORPUS_TYPE_F16, BM_CORPUS_TYPE_I32};
    char name[BM_CORPUS_NAME_BYTES];
    char value[24];

    for (size_t t = 0; t < sizeof types / sizeof types[0]; t++) {
        for (size_t p = 1; p < sizeof position_names / sizeof position_names[0];
             p++) {
            if (types[t] == BM_CORPUS_TYPE_F32) {
                snprintf(name, sizeof name, "tid-%s", position_names[p]);
                snprintf(value, sizeof value, "%s", position_names[p]);
            } else {
                snprintf(name, sizeof name, "tid-%s-%s",
                         bm_corpus_type_name(types[t]), position_names[p]);
                snprintf(value, sizeof value, "%s-%s",
                         bm_corpus_type_name(types[t]), position_names[p]);
            }
            push_row(name, BM_CORPUS_AXIS_THREAD, value, CORPUS_OP_ADD,
                     types[t], 'x', 0, 1, (uint32_t)p, "1.0f", 1.0f);
        }
    }
}

// Every operation but add crossed with a literal, a live count and an offset,
// which reaches forms no single axis does. Add is left out because add crossed
// with an axis value is that axis's own row. The one-operand operations ignore
// the literal and every value after the first, so they cross the offset only.
// Integer operations on float storage stay out of the long chains, whose
// intermediate values would leave the range of int.
static void push_crossed_rows(void)
{
    char name[BM_CORPUS_NAME_BYTES];
    char value[24];

    for (corpus_op op = CORPUS_OP_SUB; op < CORPUS_OP_COUNT; op++) {
        if (op_is_unary(op)) {
            continue;
        }
        for (size_t c = 0; c < CROSSED_CONSTANT_COUNT; c++) {
            size_t k = crossed_constants[c];
            snprintf(name, sizeof name, "op-%s-k%s", op_tokens[op].name,
                     float_constants[k].name);
            snprintf(value, sizeof value, "%s-k%s", op_tokens[op].name,
                     float_constants[k].name);
            push_row(name, BM_CORPUS_AXIS_OPERATION, value, op,
                     BM_CORPUS_TYPE_F32, 'x', 0, 1, 0, float_constants[k].token,
                     float_constants[k].value);
        }
    }

    for (corpus_op op = CORPUS_OP_SUB; op < CORPUS_OP_COUNT; op++) {
        if (op_is_unary(op) || op == CORPUS_OP_SHL) {
            continue;
        }
        snprintf(name, sizeof name, "op-%s-l8", op_tokens[op].name);
        snprintf(value, sizeof value, "%s-l8", op_tokens[op].name);
        push_row(name, BM_CORPUS_AXIS_OPERATION, value, op, BM_CORPUS_TYPE_F32,
                 'x', 0, 8, 0, "1.0f", 1.0f);
    }

    for (corpus_op op = CORPUS_OP_SUB; op <= CORPUS_OP_MAX; op++) {
        snprintf(name, sizeof name, "op-%s-l64", op_tokens[op].name);
        snprintf(value, sizeof value, "%s-l64", op_tokens[op].name);
        push_row(name, BM_CORPUS_AXIS_OPERATION, value, op, BM_CORPUS_TYPE_F32,
                 'x', 0, 64, 0, "1.0f", 1.0f);
    }

    for (corpus_op op = CORPUS_OP_SUB; op < CORPUS_OP_COUNT; op++) {
        snprintf(name, sizeof name, "op-%s-o1", op_tokens[op].name);
        snprintf(value, sizeof value, "%s-o1", op_tokens[op].name);
        push_row(name, BM_CORPUS_AXIS_OPERATION, value, op, BM_CORPUS_TYPE_F32,
                 'x', 1, 1, 0, "1.0f", 1.0f);
    }
}

static void build_rows(void)
{
    if (rows_built) {
        return;
    }
    rows_built = 1;
    row_count = 0;

    char name[BM_CORPUS_NAME_BYTES];
    char value[24];

    push_row("base", BM_CORPUS_AXIS_OPERATION, "fadd-f32", CORPUS_OP_ADD,
             BM_CORPUS_TYPE_F32, 'x', 0, 1, 0, "1.0f", 1.0f);

    for (bm_corpus_type type = BM_CORPUS_TYPE_F32;
         type <= BM_CORPUS_TYPE_I16; type++) {
        for (corpus_op op = CORPUS_OP_ADD; op < CORPUS_OP_COUNT; op++) {
            if (type_is_integer(type) && !op_runs_on_integers(op)) {
                continue;
            }
            snprintf(name, sizeof name, "op-%s-%s", op_tokens[op].name,
                     bm_corpus_type_name(type));
            snprintf(value, sizeof value, "%s-%s", op_tokens[op].name,
                     bm_corpus_type_name(type));
            push_row(name, BM_CORPUS_AXIS_OPERATION, value, op, type, 'x', 0, 1,
                     0, "1.0f", 1.0f);
        }
    }

    push_constant_rows();
    push_register_rows();
    push_address_rows();
    push_thread_rows();
    push_special_row("saxpy-f32", saxpy_source, reference_saxpy);
    push_special_row("tid-tg", tid_tg_source, reference_tid_tg);
    push_crossed_rows();
}

size_t bm_corpus_count(void)
{
    build_rows();
    return row_count;
}

bm_corpus_entry *bm_corpus_entry_at(size_t index)
{
    build_rows();
    if (index >= row_count) {
        return NULL;
    }
    return &rows[index];
}

bm_corpus_entry *bm_corpus_find(const char *name)
{
    build_rows();
    if (name == NULL) {
        return NULL;
    }
    for (size_t i = 0; i < row_count; i++) {
        if (strcmp(rows[i].name, name) == 0) {
            return &rows[i];
        }
    }
    return NULL;
}

int bm_corpus_reads_constant(const bm_corpus_entry *entry)
{
    return entry != NULL && entry->source == NULL &&
           !op_is_unary((corpus_op)entry->op);
}

// The function a row of the base kernel computes, with every spelling that
// computes the same thing brought to one form.
typedef struct corpus_function {
    bm_corpus_type type;
    corpus_op op;
    double constant;
    uint32_t live;
    uint32_t offset;
    char buffer;
    uint32_t position;
} corpus_function;

static corpus_function function_of(const bm_corpus_entry *entry)
{
    corpus_function function;
    memset(&function, 0, sizeof function);
    function.type = entry->type;
    function.op = (corpus_op)entry->op;
    function.live = entry->live;
    function.offset = entry->offset;
    function.buffer = entry->buffer;
    function.position = entry->position;

    switch (entry->type) {
    case BM_CORPUS_TYPE_F32:
        function.constant = entry->constant;
        break;
    case BM_CORPUS_TYPE_F16:
        function.constant = (double)(_Float16)entry->constant;
        break;
    default:
        function.constant = (double)(int64_t)entry->constant;
        if (function.op == CORPUS_OP_IADD) {
            function.op = CORPUS_OP_ADD;
        } else if (function.op == CORPUS_OP_IMUL) {
            function.op = CORPUS_OP_MUL;
        }
        break;
    }
    if (function.op == CORPUS_OP_SUB) {
        function.op = CORPUS_OP_ADD;
        function.constant = -function.constant;
    }
    if (op_is_unary(function.op)) {
        function.constant = 0.0;
    }
    return function;
}

int bm_corpus_same_function(const bm_corpus_entry *first,
                            const bm_corpus_entry *second)
{
    if (first == NULL || second == NULL) {
        return 0;
    }
    if (first->source != NULL || second->source != NULL) {
        return first->source == second->source;
    }
    corpus_function left = function_of(first);
    corpus_function right = function_of(second);
    return left.type == right.type && left.op == right.op &&
           left.constant == right.constant && left.live == right.live &&
           left.offset == right.offset && left.buffer == right.buffer &&
           left.position == right.position;
}

void bm_corpus_sha256(const void *bytes, size_t size, char out[65])
{
    static const unsigned char empty = 0;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(bytes != NULL ? bytes : &empty, (CC_LONG)size, digest);
    static const char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof digest; i++) {
        out[i * 2] = digits[digest[i] >> 4];
        out[i * 2 + 1] = digits[digest[i] & 0x0fu];
    }
    out[64] = '\0';
}

bm_status bm_corpus_environment(char *arch, size_t arch_size, char *build,
                               size_t build_size)
{
    if (arch == NULL || build == NULL || arch_size == 0 || build_size == 0) {
        return BM_ERR_ARG;
    }
    bm_device_info info;
    bm_status status = bm_device_info_read(&info);
    if (status != BM_OK) {
        return status;
    }
    snprintf(build, build_size, "%s", info.macos_build);

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            return BM_ERR_METAL;
        }
        snprintf(arch, arch_size, "%s", device.architecture.name.UTF8String);
    }
    return BM_OK;
}

bm_status bm_corpus_source(const bm_corpus_entry *entry, char *out, size_t size)
{
    if (entry == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    int written;
    if (entry->source != NULL) {
        written = snprintf(out, size, "%s", entry->source);
    } else {
        written = snprintf(out, size, source_template, type_tokens[entry->type],
                           op_tokens[entry->op].token, entry->constant_text,
                           entry->live, entry->buffer == 'y' ? "y" : "x",
                           entry->offset, position_tokens[entry->position]);
    }
    if (written < 0) {
        return BM_ERR_WRITE;
    }
    if ((size_t)written >= size) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

static uint32_t read_u32(const unsigned char *bytes)
{
    uint32_t value;
    memcpy(&value, bytes, sizeof value);
    return value;
}

static uint64_t read_u64(const unsigned char *bytes)
{
    uint64_t value;
    memcpy(&value, bytes, sizeof value);
    return value;
}

// Reads the symbols of the text section from LC_SYMTAB, as offsets into the
// body, sorted by offset.
static bm_status read_programs(const unsigned char *bytes, size_t size,
                               size_t symtab, uint32_t text_index,
                               uint64_t text_address, uint64_t text_size,
                               bm_corpus_code *code)
{
    uint32_t symbol_offset = read_u32(bytes + symtab + 8);
    uint32_t symbol_count = read_u32(bytes + symtab + 12);
    uint32_t string_offset = read_u32(bytes + symtab + 16);
    uint32_t string_size = read_u32(bytes + symtab + 20);
    if ((uint64_t)symbol_offset + (uint64_t)symbol_count * NESTED_NLIST_BYTES >
            size ||
        (uint64_t)string_offset + string_size > size) {
        return BM_ERR_FORMAT;
    }

    for (uint32_t s = 0; s < symbol_count; s++) {
        const unsigned char *symbol =
            bytes + symbol_offset + (size_t)s * NESTED_NLIST_BYTES;
        uint32_t name_index = read_u32(symbol);
        unsigned char kind = symbol[4];
        unsigned char section = symbol[5];
        uint64_t address = read_u64(symbol + 8);
        if ((kind & NESTED_N_TYPE_MASK) != NESTED_N_SECT ||
            section != text_index) {
            continue;
        }
        if (name_index >= string_size || address < text_address ||
            address - text_address >= text_size) {
            return BM_ERR_FORMAT;
        }
        if (code->program_count == BM_CORPUS_MAX_PROGRAMS) {
            return BM_ERR_FORMAT;
        }
        const char *name = (const char *)bytes + string_offset + name_index;
        size_t length = strnlen(name, string_size - name_index);
        if (length == string_size - name_index ||
            length >= BM_CORPUS_NAME_BYTES) {
            return BM_ERR_FORMAT;
        }
        bm_corpus_program *program = &code->programs[code->program_count++];
        memcpy(program->name, name, length);
        program->name[length] = '\0';
        program->offset = address - text_address;
    }

    for (size_t i = 1; i < code->program_count; i++) {
        bm_corpus_program held = code->programs[i];
        size_t j = i;
        while (j > 0 && code->programs[j - 1].offset > held.offset) {
            code->programs[j] = code->programs[j - 1];
            j--;
        }
        code->programs[j] = held;
    }
    return BM_OK;
}

// The section's own size covers the metadata and the counters as well, and the
// counters change on every compile, so a comparison of the whole section fails
// on two compiles of one kernel. The text section is what the machine runs.
bm_status bm_corpus_code_range(const unsigned char *bytes, size_t size,
                               bm_corpus_code *code)
{
    if (bytes == NULL || code == NULL || size < NESTED_HEADER_BYTES ||
        read_u32(bytes) != NESTED_MAGIC_64) {
        return BM_ERR_FORMAT;
    }
    memset(code, 0, sizeof *code);

    uint32_t command_count = read_u32(bytes + 16);
    size_t at = NESTED_HEADER_BYTES;
    size_t symtab = 0;
    uint32_t section_index = 0;
    uint32_t text_index = 0;
    uint64_t text_address = 0;
    for (uint32_t command = 0; command < command_count; command++) {
        if (at + 8 > size) {
            return BM_ERR_FORMAT;
        }
        uint32_t kind = read_u32(bytes + at);
        uint32_t command_size = read_u32(bytes + at + 4);
        if (command_size < 8 || at + command_size > size) {
            return BM_ERR_FORMAT;
        }

        if (kind == NESTED_LC_SYMTAB) {
            if (command_size < 24) {
                return BM_ERR_FORMAT;
            }
            symtab = at;
        } else if (kind == NESTED_LC_SEGMENT_64) {
            if (command_size < NESTED_SEGMENT_BYTES) {
                return BM_ERR_FORMAT;
            }
            uint32_t section_count = read_u32(bytes + at + 64);
            if (NESTED_SEGMENT_BYTES +
                    (size_t)section_count * NESTED_SECTION_BYTES >
                command_size) {
                return BM_ERR_FORMAT;
            }
            for (uint32_t section = 0; section < section_count; section++) {
                const unsigned char *header =
                    bytes + at + NESTED_SEGMENT_BYTES +
                    (size_t)section * NESTED_SECTION_BYTES;
                section_index++;
                if (text_index != 0 || memcmp(header, "__text", 7) != 0 ||
                    memcmp(header + 16, "__TEXT", 7) != 0) {
                    continue;
                }
                uint64_t section_size = read_u64(header + 40);
                uint32_t section_offset = read_u32(header + 48);
                if (section_size == 0 ||
                    (uint64_t)section_offset + section_size > size) {
                    return BM_ERR_FORMAT;
                }
                text_index = section_index;
                text_address = read_u64(header + 32);
                code->offset = section_offset;
                code->size = (size_t)section_size;
            }
        }
        at += command_size;
    }
    if (text_index == 0) {
        return BM_ERR_FORMAT;
    }
    if (symtab != 0) {
        return read_programs(bytes, size, symtab, text_index, text_address,
                             code->size, code);
    }
    return BM_OK;
}

static void set_message(char *message, size_t message_size, const char *text)
{
    if (message != NULL && message_size > 0) {
        snprintf(message, message_size, "%s", text);
    }
}

static void set_error_message(char *message, size_t message_size,
                              NSError *error, const char *fallback)
{
    if (message == NULL || message_size == 0) {
        return;
    }
    const char *text = error != nil ? error.localizedDescription.UTF8String
                                    : NULL;
    snprintf(message, message_size, "%s", text != NULL ? text : fallback);
}

// The options every row compiles with, on the generating side and on the
// reloading side. They decide the machine code, and they are part of the key a
// pipeline is looked up by in an archive.
static MTLCompileOptions *compile_options(void)
{
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    return options;
}

static id<MTLFunction> compile_function(id<MTLDevice> device,
                                        const bm_corpus_entry *entry,
                                        bm_status *status, char *message,
                                        size_t message_size)
{
    char source[BM_CORPUS_SOURCE_BYTES];
    if (bm_corpus_source(entry, source, sizeof source) != BM_OK) {
        set_message(message, message_size, "the source is too long");
        *status = BM_ERR_ARG;
        return nil;
    }
    NSError *error = nil;
    id<MTLLibrary> library =
        [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                             options:compile_options()
                               error:&error];
    if (library == nil) {
        set_error_message(message, message_size, error,
                          "the source did not compile");
        *status = BM_ERR_METAL;
        return nil;
    }
    id<MTLFunction> function = [library newFunctionWithName:@BM_CORPUS_FUNCTION];
    if (function == nil) {
        set_message(message, message_size,
                    "the source defines no " BM_CORPUS_FUNCTION " function");
        *status = BM_ERR_METAL;
        return nil;
    }
    *status = BM_OK;
    return function;
}

bm_status bm_corpus_compile(const bm_corpus_entry *entry,
                            const char *archive_path, char *message,
                            size_t message_size)
{
    if (entry == NULL || archive_path == NULL) {
        return BM_ERR_ARG;
    }
    bm_status status = BM_OK;
    @autoreleasepool {
        NSError *error = nil;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            set_message(message, message_size,
                        "this machine has no Metal device");
            return BM_ERR_METAL;
        }
        id<MTLFunction> function =
            compile_function(device, entry, &status, message, message_size);
        if (function == nil) {
            return status;
        }

        MTLComputePipelineDescriptor *descriptor =
            [MTLComputePipelineDescriptor new];
        descriptor.computeFunction = function;
        id<MTLBinaryArchive> archive =
            [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new]
                                             error:&error];
        if (archive == nil) {
            set_error_message(message, message_size, error,
                              "Metal did not create a binary archive");
            return BM_ERR_METAL;
        }
        if (![archive addComputePipelineFunctionsWithDescriptor:descriptor
                                                         error:&error]) {
            set_error_message(message, message_size, error,
                              "Metal did not add the pipeline to the archive");
            return BM_ERR_METAL;
        }
        NSURL *url = [NSURL
            fileURLWithPath:[NSString stringWithUTF8String:archive_path]];
        if (![archive serializeToURL:url error:&error]) {
            set_error_message(message, message_size, error,
                              "Metal did not serialize the archive");
            return BM_ERR_WRITE;
        }
    }
    return BM_OK;
}

// Opens a serialized archive and finds the row's code inside it. The caller
// closes the archive.
static bm_status open_code(const char *archive_path, bm_archive *archive,
                           bm_archive_section **compute, bm_corpus_code *code,
                           char *message, size_t message_size)
{
    bm_status status = bm_archive_open(archive_path, archive);
    if (status != BM_OK) {
        set_message(message, message_size, "the archive does not open");
        return status;
    }
    *compute = bm_archive_find_section(archive, "__TEXT", "__compute");
    if (*compute == NULL) {
        bm_archive_close(archive);
        set_message(message, message_size,
                    "the archive holds no __TEXT,__compute section");
        return BM_ERR_FORMAT;
    }
    status = bm_corpus_code_range(archive->bytes + (*compute)->file_offset,
                                  (size_t)(*compute)->size, code);
    if (status != BM_OK) {
        bm_archive_close(archive);
        set_message(message, message_size,
                    "__TEXT,__compute holds no nested text section");
    }
    return status;
}

static bm_status generate_row(const char *directory, bm_corpus_entry *row,
                              char *message, size_t message_size)
{
    char archive_path[1024];
    snprintf(archive_path, sizeof archive_path, "%s/%s.archive", directory,
             row->name);
    bm_status status =
        bm_corpus_compile(row, archive_path, message, message_size);
    if (status != BM_OK) {
        remove(archive_path);
        return status;
    }

    bm_archive archive;
    bm_archive_section *compute = NULL;
    bm_corpus_code code;
    status = open_code(archive_path, &archive, &compute, &code, message,
                       message_size);
    remove(archive_path);
    if (status != BM_OK) {
        return status;
    }

    unsigned char *copy = malloc(code.size);
    if (copy == NULL) {
        bm_archive_close(&archive);
        return BM_ERR_MEMORY;
    }
    memcpy(copy, archive.bytes + compute->file_offset + code.offset, code.size);
    free(row->body);
    row->body = copy;
    row->code = code;
    row->compute_offset = compute->offset;
    row->compute_size = compute->size;
    bm_archive_close(&archive);
    return BM_OK;
}

bm_status bm_corpus_generate(char *message, size_t message_size)
{
    build_rows();
    if (message != NULL && message_size > 0) {
        message[0] = '\0';
    }

    char directory[] = "/tmp/bm-corpus-XXXXXX";
    if (mkdtemp(directory) == NULL) {
        return BM_ERR_WRITE;
    }

    bm_status status = BM_OK;
    for (size_t i = 0; i < row_count; i++) {
        char detail[512] = "";
        status = generate_row(directory, &rows[i], detail, sizeof detail);
        if (status != BM_OK) {
            if (message != NULL && message_size > 0) {
                snprintf(message, message_size, "%s: %s", rows[i].name,
                         detail[0] != '\0' ? detail : bm_status_str(status));
            }
            break;
        }
    }

    rmdir(directory);
    return status;
}

void bm_corpus_release(void)
{
    for (size_t i = 0; i < BM_CORPUS_MAX_ROWS; i++) {
        free(rows[i].body);
        rows[i].body = NULL;
        memset(&rows[i].code, 0, sizeof rows[i].code);
    }
}

void bm_corpus_distinct(size_t *sources, size_t *bodies)
{
    build_rows();
    static char left[BM_CORPUS_SOURCE_BYTES];
    static char right[BM_CORPUS_SOURCE_BYTES];
    size_t source_count = 0;
    size_t body_count = 0;
    for (size_t i = 0; i < row_count; i++) {
        int new_source = 1;
        int new_body = 1;
        bm_corpus_source(&rows[i], left, sizeof left);
        for (size_t j = 0; j < i && (new_source || new_body); j++) {
            bm_corpus_source(&rows[j], right, sizeof right);
            if (strcmp(left, right) == 0) {
                new_source = 0;
            }
            if (rows[i].body != NULL && rows[j].body != NULL &&
                rows[i].code.size == rows[j].code.size &&
                memcmp(rows[i].body, rows[j].body, rows[i].code.size) == 0) {
                new_body = 0;
            }
        }
        source_count += (size_t)new_source;
        body_count += (size_t)new_body;
    }
    if (sources != NULL) {
        *sources = source_count;
    }
    if (bodies != NULL) {
        *bodies = body_count;
    }
}

static bm_status write_entry(FILE *out, const bm_corpus_entry *row,
                             const char *arch, const char *build, int last)
{
    char digest[65];
    bm_corpus_sha256(row->body, row->code.size, digest);
    bm_status status;
#define WRITE_STRING(text)                                                       \
    do {                                                                         \
        status = bm_json_write_string(out, (text));                              \
        if (status != BM_OK) {                                                   \
            return status;                                                       \
        }                                                                        \
    } while (0)

    BM_WRITE(fputs("    {\"name\": ", out));
    WRITE_STRING(row->name);
    BM_WRITE(fputs(", \"axis\": ", out));
    WRITE_STRING(bm_corpus_axis_name(row->axis));
    BM_WRITE(fputs(", \"value\": ", out));
    WRITE_STRING(row->value);
    BM_WRITE(fputs(", \"type\": ", out));
    WRITE_STRING(bm_corpus_type_name(row->type));
    BM_WRITE(fputs(",\n     \"options\": {\"function\": ", out));
    WRITE_STRING(BM_CORPUS_FUNCTION);
    BM_WRITE(fputs(", \"math_mode\": \"safe\"},\n", out));
    BM_WRITE(fprintf(out,
                     "     \"body\": {\"size\": %zu, \"offset\": %llu, "
                     "\"sha256\": \"%s\"},\n     \"programs\": [",
                     row->code.size, (unsigned long long)row->code.offset,
                     digest));
    for (size_t p = 0; p < row->code.program_count; p++) {
        BM_WRITE(fputs(p == 0 ? "{\"name\": " : ", {\"name\": ", out));
        WRITE_STRING(row->code.programs[p].name);
        BM_WRITE(fprintf(out, ", \"offset\": %llu}",
                         (unsigned long long)row->code.programs[p].offset));
    }
    BM_WRITE(fprintf(out,
                     "],\n     \"compute\": {\"offset\": %llu, \"size\": "
                     "%llu},\n     \"arch\": ",
                     (unsigned long long)row->compute_offset,
                     (unsigned long long)row->compute_size));
    WRITE_STRING(arch);
    BM_WRITE(fputs(", \"build\": ", out));
    WRITE_STRING(build);
    BM_WRITE(fputs(last ? "}\n" : "},\n", out));
#undef WRITE_STRING
    return BM_OK;
}

bm_status bm_corpus_write_index(FILE *out, const char *arch, const char *build)
{
    if (out == NULL || arch == NULL || build == NULL) {
        return BM_ERR_ARG;
    }
    build_rows();
    size_t sources = 0;
    size_t bodies = 0;
    bm_corpus_distinct(&sources, &bodies);

    BM_WRITE(fprintf(out,
                     "{\n  \"kernels\": %zu,\n  \"sources\": %zu,\n"
                     "  \"bodies\": %zu,\n  \"arch\": ",
                     row_count, sources, bodies));
    bm_status status = bm_json_write_string(out, arch);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs(",\n  \"build\": ", out));
    status = bm_json_write_string(out, build);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs(",\n  \"entries\": [\n", out));
    for (size_t i = 0; i < row_count; i++) {
        if (rows[i].body == NULL) {
            return BM_ERR_ARG;
        }
        status = write_entry(out, &rows[i], arch, build, i + 1 == row_count);
        if (status != BM_OK) {
            return status;
        }
    }
    BM_WRITE(fputs("  ]\n}\n", out));
    return BM_OK;
}

// Creates path and every parent it needs. An existing directory is not an
// error, so a run can overwrite a corpus in place.
static int ensure_directory(const char *path)
{
    char buffer[1024];
    size_t length = strlen(path);
    if (length == 0 || length >= sizeof buffer) {
        errno = ENAMETOOLONG;
        return 0;
    }
    memcpy(buffer, path, length + 1);
    for (size_t i = 1; i <= length; i++) {
        if (buffer[i] != '/' && buffer[i] != '\0') {
            continue;
        }
        char saved = buffer[i];
        buffer[i] = '\0';
        if (mkdir(buffer, 0777) != 0 && errno != EEXIST) {
            return 0;
        }
        buffer[i] = saved;
    }
    return 1;
}

static bm_status write_file(const char *path, const void *bytes, size_t size,
                            char *message, size_t message_size)
{
    FILE *file = fopen(path, "wb");
    if (file == NULL) {
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size, "cannot write %s: %s", path,
                     strerror(errno));
        }
        return BM_ERR_WRITE;
    }
    size_t written = fwrite(bytes, 1, size, file);
    if (fclose(file) != 0 || written != size) {
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size, "cannot write %s", path);
        }
        return BM_ERR_WRITE;
    }
    return BM_OK;
}

bm_status bm_corpus_write(const char *directory, const char *arch,
                          const char *build, char *message,
                          size_t message_size)
{
    if (directory == NULL || arch == NULL || build == NULL) {
        return BM_ERR_ARG;
    }
    build_rows();
    if (!ensure_directory(directory)) {
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size, "cannot create %s: %s", directory,
                     strerror(errno));
        }
        return BM_ERR_WRITE;
    }

    char path[1024];
    char source[BM_CORPUS_SOURCE_BYTES];
    for (size_t i = 0; i < row_count; i++) {
        const bm_corpus_entry *row = &rows[i];
        if (row->body == NULL) {
            set_message(message, message_size, "the corpus is not generated");
            return BM_ERR_ARG;
        }
        bm_status status = bm_corpus_source(row, source, sizeof source);
        if (status != BM_OK) {
            return status;
        }
        snprintf(path, sizeof path, "%s/%s.metal", directory, row->name);
        status = write_file(path, source, strlen(source), message, message_size);
        if (status != BM_OK) {
            return status;
        }
        snprintf(path, sizeof path, "%s/%s.bin", directory, row->name);
        status = write_file(path, row->body, row->code.size, message,
                            message_size);
        if (status != BM_OK) {
            return status;
        }
    }

    snprintf(path, sizeof path, "%s/index.json", directory);
    FILE *index = fopen(path, "wb");
    if (index == NULL) {
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size, "cannot write %s: %s", path,
                     strerror(errno));
        }
        return BM_ERR_WRITE;
    }
    bm_status status = bm_corpus_write_index(index, arch, build);
    if (fclose(index) != 0 && status == BM_OK) {
        status = BM_ERR_WRITE;
    }
    if (status != BM_OK) {
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size, "cannot write %s", path);
        }
    }
    return status;
}

// Reads the whole file at path. Returns NULL with errno set when it cannot.
static unsigned char *read_whole(const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return NULL;
    }
    size_t capacity = 4096;
    size_t length = 0;
    unsigned char *bytes = malloc(capacity);
    while (bytes != NULL) {
        length += fread(bytes + length, 1, capacity - length, file);
        if (length < capacity) {
            break;
        }
        unsigned char *grown = realloc(bytes, capacity * 2);
        if (grown == NULL) {
            free(bytes);
            bytes = NULL;
            errno = ENOMEM;
            break;
        }
        bytes = grown;
        capacity *= 2;
    }
    if (bytes != NULL && ferror(file)) {
        free(bytes);
        bytes = NULL;
        errno = EIO;
    }
    fclose(file);
    *size = length;
    return bytes;
}

// Compares stored bytes with generated ones and reports the first offset that
// differs. Returns 1 when they differ.
static int report_difference(FILE *report, const char *what,
                             const unsigned char *stored, size_t stored_size,
                             const unsigned char *generated,
                             size_t generated_size)
{
    size_t limit = stored_size < generated_size ? stored_size : generated_size;
    for (size_t i = 0; i < limit; i++) {
        if (stored[i] != generated[i]) {
            fprintf(report,
                    "%s differs at offset %zu: stored 0x%02x, generated "
                    "0x%02x\n",
                    what, i, stored[i], generated[i]);
            return 1;
        }
    }
    if (stored_size != generated_size) {
        fprintf(report,
                "%s differs at offset %zu: stored length %zu, generated %zu\n",
                what, limit, stored_size, generated_size);
        return 1;
    }
    return 0;
}

// The index is compared line by line, so a difference names the entry whose
// line it is.
static int report_index_difference(FILE *report, const char *stored,
                                   size_t stored_size, const char *generated,
                                   size_t generated_size)
{
    size_t line = 1;
    size_t start = 0;
    size_t limit = stored_size < generated_size ? stored_size : generated_size;
    for (size_t i = 0; i < limit; i++) {
        if (stored[i] != generated[i]) {
            size_t stored_end = i;
            while (stored_end < stored_size && stored[stored_end] != '\n') {
                stored_end++;
            }
            size_t generated_end = i;
            while (generated_end < generated_size &&
                   generated[generated_end] != '\n') {
                generated_end++;
            }
            fprintf(report,
                    "index.json differs at line %zu: stored '%.*s', generated "
                    "'%.*s'\n",
                    line, (int)(stored_end - start), stored + start,
                    (int)(generated_end - start), generated + start);
            return 1;
        }
        if (stored[i] == '\n') {
            line++;
            start = i + 1;
        }
    }
    if (stored_size != generated_size) {
        fprintf(report, "index.json differs at line %zu: stored length %zu, "
                        "generated %zu\n",
                line, stored_size, generated_size);
        return 1;
    }
    return 0;
}

bm_status bm_corpus_check(const char *directory, const char *arch,
                          const char *build, FILE *report,
                          size_t *differences)
{
    if (directory == NULL || arch == NULL || build == NULL || report == NULL ||
        differences == NULL) {
        return BM_ERR_ARG;
    }
    build_rows();
    *differences = 0;

    char path[1024];
    char what[BM_CORPUS_NAME_BYTES + 16];
    char source[BM_CORPUS_SOURCE_BYTES];
    for (size_t i = 0; i < row_count; i++) {
        const bm_corpus_entry *row = &rows[i];
        if (row->body == NULL) {
            return BM_ERR_ARG;
        }

        snprintf(path, sizeof path, "%s/%s.bin", directory, row->name);
        size_t size = 0;
        unsigned char *stored = read_whole(path, &size);
        if (stored == NULL) {
            fprintf(report, "%s: cannot read %s: %s\n", row->name, path,
                    strerror(errno));
            (*differences)++;
        } else {
            snprintf(what, sizeof what, "%s: body", row->name);
            *differences += (size_t)report_difference(
                report, what, stored, size, row->body, row->code.size);
            free(stored);
        }

        bm_status status = bm_corpus_source(row, source, sizeof source);
        if (status != BM_OK) {
            return status;
        }
        snprintf(path, sizeof path, "%s/%s.metal", directory, row->name);
        stored = read_whole(path, &size);
        if (stored == NULL) {
            fprintf(report, "%s: cannot read %s: %s\n", row->name, path,
                    strerror(errno));
            (*differences)++;
        } else {
            snprintf(what, sizeof what, "%s: source", row->name);
            *differences += (size_t)report_difference(
                report, what, stored, size, (const unsigned char *)source,
                strlen(source));
            free(stored);
        }
    }

    char *generated = NULL;
    size_t generated_size = 0;
    FILE *memory = open_memstream(&generated, &generated_size);
    if (memory == NULL) {
        return BM_ERR_MEMORY;
    }
    bm_status status = bm_corpus_write_index(memory, arch, build);
    if (fclose(memory) != 0 && status == BM_OK) {
        status = BM_ERR_WRITE;
    }
    if (status != BM_OK) {
        free(generated);
        return status;
    }
    snprintf(path, sizeof path, "%s/index.json", directory);
    size_t size = 0;
    unsigned char *stored = read_whole(path, &size);
    if (stored == NULL) {
        fprintf(report, "cannot read %s: %s\n", path, strerror(errno));
        (*differences)++;
    } else {
        *differences += (size_t)report_index_difference(
            report, (const char *)stored, size, generated, generated_size);
        free(stored);
    }
    free(generated);
    return BM_OK;
}

// A value spread over every bit, so the inputs of nearby and distant indices
// are unrelated and no offset the address axis reads lands on a repeat.
static uint32_t mix(uint32_t value)
{
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    value ^= value >> 16;
    return value;
}

// The inputs every run reads. x holds values of both signs above and below one
// that are not powers of two, and y holds signed powers of two, so every
// operation gives a different answer from every other and K times y is exact
// for every literal: fusing it into the add the row does is rounded once either
// way. Every value is exact in half, and none is zero, so no chain meets 0
// times infinity.
static void fill_inputs(bm_corpus_type type, void *x, void *y, uint32_t stride)
{
    static const float float_x[] = {0.75f,  -1.25f, 1.75f,  -2.25f,
                                    2.75f,  -3.25f, 3.75f,  -1.5f,
                                    -0.75f, 1.25f,  -1.75f, 2.25f,
                                    -2.75f, 3.25f,  -3.75f, 1.5f};
    static const float float_y[] = {0.5f, -1.0f, 2.0f, -4.0f,
                                    -0.5f, 1.0f, -2.0f, 4.0f};
    static const int32_t int_x[] = {1,  -2, 3,  -5, 6,  -7, 9,  -11,
                                    -1, 2,  -3, 5,  -6, 7,  -9, 11};
    static const int32_t int_y[] = {1, -2, 4, -8, -1, 2, -4, 8};
    static const uint32_t uint_x[] = {3u,  5u,          6u,  7u,
                                      9u,  11u,         13u, 0x80000003u,
                                      17u, 0xfffffff5u, 19u, 0x7ffffffdu,
                                      23u, 0xc0000001u, 29u, 0x90000000u};
    static const uint32_t uint_y[] = {1u, 2u, 4u, 8u, 3u, 5u, 6u, 7u};

    for (uint32_t i = 0; i < stride; i++) {
        uint32_t first = mix(i) % 16u;
        uint32_t second = mix(i ^ 0x9e3779b9u) % 8u;
        switch (type) {
        case BM_CORPUS_TYPE_F32:
            ((float *)x)[i] = float_x[first];
            ((float *)y)[i] = float_y[second];
            break;
        case BM_CORPUS_TYPE_F16:
            ((_Float16 *)x)[i] = (_Float16)float_x[first];
            ((_Float16 *)y)[i] = (_Float16)float_y[second];
            break;
        case BM_CORPUS_TYPE_I32:
            ((int32_t *)x)[i] = int_x[first];
            ((int32_t *)y)[i] = int_y[second];
            break;
        case BM_CORPUS_TYPE_U32:
            ((uint32_t *)x)[i] = uint_x[first];
            ((uint32_t *)y)[i] = uint_y[second];
            break;
        case BM_CORPUS_TYPE_I16:
            ((int16_t *)x)[i] = (int16_t)int_x[first];
            ((int16_t *)y)[i] = (int16_t)int_y[second];
            break;
        }
    }
}

void bm_corpus_output_free(bm_corpus_output *output)
{
    if (output == NULL) {
        return;
    }
    free(output->x);
    free(output->y);
    free(output->out);
    output->x = NULL;
    output->y = NULL;
    output->out = NULL;
}

static bm_status allocate_output(const bm_corpus_entry *entry,
                                 uint32_t elements, bm_corpus_output *output)
{
    memset(output, 0, sizeof *output);
    output->type = entry->type;
    output->elements = elements;
    output->stride = elements + BM_CORPUS_HEADROOM;
    size_t bytes = (size_t)output->stride * bm_corpus_type_size(entry->type);
    output->x = calloc(1, bytes);
    output->y = calloc(1, bytes);
    output->out = calloc(1, bytes);
    if (output->x == NULL || output->y == NULL || output->out == NULL) {
        bm_corpus_output_free(output);
        return BM_ERR_MEMORY;
    }
    fill_inputs(entry->type, output->x, output->y, output->stride);
    return BM_OK;
}

static bm_status run_pipeline(id<MTLDevice> device,
                              id<MTLComputePipelineState> pipeline,
                              bm_corpus_output *output, char *message,
                              size_t message_size)
{
    NSUInteger maximum = pipeline.maxTotalThreadsPerThreadgroup;
    if (maximum < BM_CORPUS_SIMD_WIDTH) {
        set_message(message, message_size,
                    "the pipeline runs fewer than one SIMD group");
        return BM_ERR_UNSUPPORTED;
    }
    NSUInteger width = maximum < BM_CORPUS_THREADS_PER_GROUP
                           ? maximum
                           : BM_CORPUS_THREADS_PER_GROUP;
    width -= width % BM_CORPUS_SIMD_WIDTH;
    output->threads_per_group = (uint32_t)width;

    size_t bytes = (size_t)output->stride * bm_corpus_type_size(output->type);
    float a = 2.0f;
    id<MTLBuffer> out_buffer =
        [device newBufferWithBytes:output->out
                            length:bytes
                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> x_buffer =
        [device newBufferWithBytes:output->x
                            length:bytes
                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> y_buffer =
        [device newBufferWithBytes:output->y
                            length:bytes
                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> a_buffer =
        [device newBufferWithBytes:&a
                            length:sizeof a
                           options:MTLResourceStorageModeShared];
    if (out_buffer == nil || x_buffer == nil || y_buffer == nil ||
        a_buffer == nil) {
        set_message(message, message_size, "Metal did not allocate a buffer");
        return BM_ERR_MEMORY;
    }

    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:out_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];
    [encoder setBuffer:a_buffer offset:0 atIndex:3];
    [encoder dispatchThreads:MTLSizeMake(output->elements, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
        set_error_message(message, message_size, command.error,
                          "the command buffer did not complete");
        return BM_ERR_METAL;
    }
    memcpy(output->out, out_buffer.contents, bytes);
    return BM_OK;
}

bm_status bm_corpus_execute(const bm_corpus_entry *entry,
                            const char *archive_path, uint32_t elements,
                            bm_corpus_output *output, char *message,
                            size_t message_size)
{
    if (entry == NULL || archive_path == NULL || output == NULL ||
        elements == 0) {
        return BM_ERR_ARG;
    }
    bm_status status = allocate_output(entry, elements, output);
    if (status != BM_OK) {
        return status;
    }

    @autoreleasepool {
        NSError *error = nil;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            set_message(message, message_size,
                        "this machine has no Metal device");
            status = BM_ERR_METAL;
        }

        id<MTLFunction> function = nil;
        if (status == BM_OK) {
            function =
                compile_function(device, entry, &status, message, message_size);
        }

        id<MTLBinaryArchive> archive = nil;
        if (status == BM_OK) {
            MTLBinaryArchiveDescriptor *descriptor =
                [MTLBinaryArchiveDescriptor new];
            descriptor.url = [NSURL
                fileURLWithPath:[NSString stringWithUTF8String:archive_path]];
            archive = [device newBinaryArchiveWithDescriptor:descriptor
                                                       error:&error];
            if (archive == nil) {
                set_error_message(message, message_size, error,
                                  "Metal did not open the archive");
                status = BM_ERR_METAL;
            }
        }

        // Without the option a miss compiles the function from source and runs
        // it, which would hide a patch behind the code it was meant to replace.
        id<MTLComputePipelineState> pipeline = nil;
        if (status == BM_OK) {
            MTLComputePipelineDescriptor *descriptor =
                [MTLComputePipelineDescriptor new];
            descriptor.computeFunction = function;
            descriptor.binaryArchives = @[ archive ];
            pipeline = [device
                newComputePipelineStateWithDescriptor:descriptor
                                              options:
                                                  MTLPipelineOptionFailOnBinaryArchiveMiss
                                           reflection:nil
                                                error:&error];
            if (pipeline == nil) {
                set_error_message(message, message_size, error,
                                  "the archive holds no pipeline for the row");
                status = BM_ERR_METAL;
            }
        }

        if (status == BM_OK) {
            status = run_pipeline(device, pipeline, output, message,
                                  message_size);
        }
    }

    if (status != BM_OK) {
        bm_corpus_output_free(output);
    }
    return status;
}

// Writes the file at body_path over the row's code in the archive. The file
// must be exactly as long as the code it replaces.
static bm_status patch_body(const char *archive_path, const char *body_path,
                            char *message, size_t message_size)
{
    bm_archive archive;
    bm_archive_section *compute = NULL;
    bm_corpus_code code;
    bm_status status = open_code(archive_path, &archive, &compute, &code,
                                 message, message_size);
    if (status != BM_OK) {
        return status;
    }

    size_t size = 0;
    unsigned char *body = read_whole(body_path, &size);
    if (body == NULL) {
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size, "cannot read %s: %s", body_path,
                     strerror(errno));
        }
        status = BM_ERR_READ;
    } else if (size != code.size) {
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size,
                     "the body is %zu bytes, the row's code is %zu", size,
                     code.size);
        }
        status = BM_ERR_ARG;
    } else {
        status = bm_archive_patch(&archive, "__TEXT", "__compute", code.offset,
                                  body, code.size);
        if (status == BM_OK) {
            status = bm_archive_write(&archive, archive_path);
        }
    }
    free(body);
    bm_archive_close(&archive);
    return status;
}

bm_status bm_corpus_dispatch(const char *name, const char *body_path,
                             uint32_t elements, bm_corpus_output *output,
                             char *message, size_t message_size)
{
    if (name == NULL || output == NULL || elements == 0) {
        return BM_ERR_ARG;
    }
    if (message != NULL && message_size > 0) {
        message[0] = '\0';
    }
    const bm_corpus_entry *row = bm_corpus_find(name);
    if (row == NULL) {
        set_message(message, message_size, "no row by that name");
        return BM_ERR_ARG;
    }

    char directory[] = "/tmp/bm-run-XXXXXX";
    if (mkdtemp(directory) == NULL) {
        return BM_ERR_WRITE;
    }
    char archive_path[1024];
    snprintf(archive_path, sizeof archive_path, "%s/row.archive", directory);

    bm_status status =
        bm_corpus_compile(row, archive_path, message, message_size);
    if (status == BM_OK && body_path != NULL) {
        status = patch_body(archive_path, body_path, message, message_size);
    }
    if (status == BM_OK) {
        status = bm_corpus_execute(row, archive_path, elements, output, message,
                                   message_size);
    }
    remove(archive_path);
    rmdir(directory);
    return status;
}

bm_status bm_corpus_compare(const bm_corpus_entry *entry,
                            const bm_corpus_output *output, int have_constant,
                            float constant, bm_corpus_result *result,
                            char *message, size_t message_size)
{
    if (entry == NULL || output == NULL || result == NULL ||
        output->out == NULL) {
        return BM_ERR_ARG;
    }
    if (entry->type != output->type) {
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size,
                     "the reference %s stores %s, the output holds %s",
                     entry->name, bm_corpus_type_name(entry->type),
                     bm_corpus_type_name(output->type));
        }
        return BM_ERR_ARG;
    }
    if (have_constant && !bm_corpus_reads_constant(entry)) {
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size,
                     "the reference %s does not read a literal", entry->name);
        }
        return BM_ERR_ARG;
    }

    bm_corpus_inputs inputs;
    memset(&inputs, 0, sizeof inputs);
    inputs.x = output->x;
    inputs.y = output->y;
    inputs.elements = output->elements;
    inputs.stride = output->stride;
    inputs.threads_per_group = output->threads_per_group;
    inputs.a = 2.0f;
    inputs.constant = have_constant ? constant : entry->constant;

    size_t type_size = bm_corpus_type_size(entry->type);
    unsigned char expected[8];
    uint32_t mismatches = 0;
    uint32_t first = output->elements;
    for (uint32_t i = 0; i < output->elements; i++) {
        entry->reference(entry, &inputs, i, expected);
        if (memcmp((const unsigned char *)output->out + (size_t)i * type_size,
                   expected, type_size) != 0) {
            if (mismatches == 0) {
                first = i;
            }
            mismatches++;
        }
    }
    result->elements = output->elements;
    result->mismatches = mismatches;
    result->first_mismatch = first;
    return BM_OK;
}

bm_status bm_corpus_cross(const bm_corpus_output *outputs, FILE *report,
                          bm_corpus_cross_result *result, char *message,
                          size_t message_size)
{
    if (outputs == NULL || report == NULL || result == NULL) {
        return BM_ERR_ARG;
    }
    memset(result, 0, sizeof *result);
    size_t count = bm_corpus_count();
    for (size_t i = 0; i < count; i++) {
        const bm_corpus_entry *row = bm_corpus_entry_at(i);
        for (size_t j = 0; j < count; j++) {
            const bm_corpus_entry *reference = bm_corpus_entry_at(j);
            if (reference->type != row->type) {
                continue;
            }
            bm_corpus_result compared;
            bm_status status = bm_corpus_compare(reference, &outputs[i], 0,
                                                 0.0f, &compared, message,
                                                 message_size);
            if (status != BM_OK) {
                return status;
            }
            int same = i == j || bm_corpus_same_function(row, reference);
            if (i != j) {
                result->pairs++;
                result->mismatched += compared.mismatches != 0;
                result->equal += (size_t)same;
            }
            if (same && compared.mismatches != 0) {
                fprintf(report,
                        "%s computes the same function as %s but differs at "
                        "%u elements, first %u\n",
                        row->name, reference->name, compared.mismatches,
                        compared.first_mismatch);
                result->unexpected++;
            } else if (!same && compared.mismatches == 0) {
                fprintf(report,
                        "%s matches the reference of %s at every element\n",
                        row->name, reference->name);
                result->unexpected++;
            }
        }
    }
    return BM_OK;
}

bm_status bm_corpus_run(const char *name, const char *body_path,
                        const char *ref_name, int have_constant, float constant,
                        uint32_t elements, bm_corpus_result *result,
                        char *message, size_t message_size)
{
    if (name == NULL || result == NULL || elements == 0) {
        return BM_ERR_ARG;
    }
    if (message != NULL && message_size > 0) {
        message[0] = '\0';
    }
    const bm_corpus_entry *row = bm_corpus_find(name);
    if (row == NULL) {
        set_message(message, message_size, "no row by that name");
        return BM_ERR_ARG;
    }
    const bm_corpus_entry *target = row;
    if (ref_name != NULL) {
        target = bm_corpus_find(ref_name);
        if (target == NULL) {
            set_message(message, message_size, "no reference row by that name");
            return BM_ERR_ARG;
        }
    }
    // Checked before the dispatch, so a reference that cannot be compared
    // costs no compile.
    if (target->type != row->type) {
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size,
                     "%s stores %s and the reference %s stores %s", row->name,
                     bm_corpus_type_name(row->type), target->name,
                     bm_corpus_type_name(target->type));
        }
        return BM_ERR_ARG;
    }
    if (have_constant && !bm_corpus_reads_constant(target)) {
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size,
                     "the reference %s does not read a literal", target->name);
        }
        return BM_ERR_ARG;
    }

    bm_corpus_output output;
    bm_status status = bm_corpus_dispatch(name, body_path, elements, &output,
                                          message, message_size);
    if (status != BM_OK) {
        return status;
    }
    status = bm_corpus_compare(target, &output, have_constant, constant, result,
                               message, message_size);
    bm_corpus_output_free(&output);
    return status;
}

// Values the held-out kernels draw from. Most lie outside the matrix, so a
// length rule read off the matrix meets operands it was never shown.
static const char *const held_float_constants[] = {
    "0.25f", "0.75f", "3.0f", "-2.5f", "6.5f", "100.0f", "0.1f", "-7.0f",
    "1e-3f", "2.0f"};
static const char *const held_integer_constants[] = {"3",    "7",    "100",
                                                     "1000", "4095", "123456"};
static const uint32_t held_live[] = {3, 5, 6, 10, 12, 20, 24, 48};
static const uint32_t held_offsets[] = {3, 5, 7, 16, 100, 1000, 2048};

enum held_axis {
    HELD_OPERATION = 0,
    HELD_CONSTANT,
    HELD_REGISTER,
    HELD_ADDRESS,
    HELD_THREAD,
    HELD_AXIS_COUNT
};

static const char *const held_axis_names[] = {"op", "const", "reg", "addr",
                                              "tid"};

static const bm_corpus_axis held_axis_kinds[] = {
    BM_CORPUS_AXIS_OPERATION, BM_CORPUS_AXIS_CONSTANT,
    BM_CORPUS_AXIS_REGISTER, BM_CORPUS_AXIS_ADDRESS, BM_CORPUS_AXIS_THREAD};

static uint64_t held_next(uint64_t *state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static size_t held_pick(uint64_t *state, size_t count)
{
    return (size_t)(held_next(state) % count);
}

// Sets one axis of row away from the base kernel and appends what it chose to
// value.
static void held_apply(enum held_axis axis, bm_corpus_entry *row,
                       uint64_t *state, char *value, size_t value_size)
{
    size_t used = strlen(value);
    char *at = value + used;
    size_t left = value_size - used;
    switch (axis) {
    case HELD_OPERATION: {
        row->type = (bm_corpus_type)held_pick(state, TYPE_COUNT);
        corpus_op op;
        do {
            op = (corpus_op)held_pick(state, CORPUS_OP_COUNT);
        } while (op == CORPUS_OP_ADD ||
                 (type_is_integer(row->type) && !op_runs_on_integers(op)));
        row->op = op;
        snprintf(at, left, "%s-%s", op_tokens[op].name,
                 type_names[row->type]);
        break;
    }
    case HELD_CONSTANT:
        if (type_is_integer(row->type) && held_pick(state, 2) == 0) {
            snprintf(row->constant_text, sizeof row->constant_text, "%s",
                     held_integer_constants[held_pick(
                         state, sizeof held_integer_constants /
                                    sizeof held_integer_constants[0])]);
        } else {
            snprintf(row->constant_text, sizeof row->constant_text, "%s",
                     held_float_constants[held_pick(
                         state, sizeof held_float_constants /
                                    sizeof held_float_constants[0])]);
        }
        row->constant = strtof(row->constant_text, NULL);
        snprintf(at, left, "k%s", row->constant_text);
        break;
    case HELD_REGISTER:
        row->live = held_live[held_pick(state, sizeof held_live /
                                                   sizeof held_live[0])];
        snprintf(at, left, "l%u", row->live);
        break;
    case HELD_ADDRESS:
        if (held_pick(state, 4) == 0) {
            row->buffer = 'y';
            snprintf(at, left, "bufy");
        } else {
            row->offset = held_offsets[held_pick(
                state, sizeof held_offsets / sizeof held_offsets[0])];
            snprintf(at, left, "o%u", row->offset);
        }
        break;
    case HELD_THREAD:
        row->position = 1 + (uint32_t)held_pick(state, 2);
        snprintf(at, left, "%s", position_names[row->position]);
        break;
    case HELD_AXIS_COUNT:
        break;
    }
}

bm_status bm_corpus_write_random(const char *directory, size_t count,
                                 uint64_t seed, const char *arch,
                                 const char *build, char *message,
                                 size_t message_size)
{
    if (directory == NULL || arch == NULL || build == NULL || count == 0 ||
        count > BM_CORPUS_MAX_ROWS) {
        return BM_ERR_ARG;
    }
    build_rows();
    if (!ensure_directory(directory)) {
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size, "cannot create %s: %s", directory,
                     strerror(errno));
        }
        return BM_ERR_WRITE;
    }

    static bm_corpus_entry held[BM_CORPUS_MAX_ROWS];
    static char sources[BM_CORPUS_MAX_ROWS][BM_CORPUS_SOURCE_BYTES];
    static char known[BM_CORPUS_SOURCE_BYTES];
    uint64_t state = seed;
    bm_status status = BM_OK;
    size_t made = 0;

    for (size_t attempt = 0; made < count && attempt < count * 64; attempt++) {
        bm_corpus_entry *row = &held[made];
        memset(row, 0, sizeof *row);
        row->type = BM_CORPUS_TYPE_F32;
        row->op = CORPUS_OP_ADD;
        row->live = 1;
        row->buffer = 'x';
        snprintf(row->constant_text, sizeof row->constant_text, "1.0f");
        row->constant = 1.0f;

        enum held_axis first = (enum held_axis)held_pick(&state, HELD_AXIS_COUNT);
        enum held_axis second;
        do {
            second = (enum held_axis)held_pick(&state, HELD_AXIS_COUNT);
        } while (second == first);
        // The operation picks the storage type, which the literal reads.
        if (second == HELD_OPERATION) {
            enum held_axis swap = first;
            first = second;
            second = swap;
        }
        char value[24] = "";
        held_apply(first, row, &state, value, sizeof value);
        strncat(value, "+", sizeof value - strlen(value) - 1);
        held_apply(second, row, &state, value, sizeof value);
        snprintf(row->value, sizeof row->value, "%s", value);
        snprintf(row->name, sizeof row->name, "held-%02zu-%s-%s", made,
                 held_axis_names[first], held_axis_names[second]);
        row->axis = held_axis_kinds[first];
        row->changes = 2;
        row->reference = reference_for(row->type);

        if (bm_corpus_source(row, sources[made], sizeof sources[made]) !=
            BM_OK) {
            continue;
        }
        int seen = 0;
        for (size_t i = 0; i < row_count && !seen; i++) {
            bm_corpus_source(&rows[i], known, sizeof known);
            seen = strcmp(known, sources[made]) == 0;
        }
        for (size_t i = 0; i < made && !seen; i++) {
            seen = strcmp(sources[i], sources[made]) == 0;
        }
        if (!seen) {
            made++;
        }
    }
    if (made < count) {
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size,
                     "only %zu distinct held-out kernels from seed %llu", made,
                     (unsigned long long)seed);
        }
        return BM_ERR_ARG;
    }

    char path[1024];
    for (size_t i = 0; i < made && status == BM_OK; i++) {
        char detail[512] = "";
        status = generate_row(directory, &held[i], detail, sizeof detail);
        if (status != BM_OK) {
            if (message != NULL && message_size > 0) {
                snprintf(message, message_size, "%s: %s", held[i].name,
                         detail[0] != '\0' ? detail : bm_status_str(status));
            }
            break;
        }
        snprintf(path, sizeof path, "%s/%s.metal", directory, held[i].name);
        status = write_file(path, sources[i], strlen(sources[i]), message,
                            message_size);
        if (status == BM_OK) {
            snprintf(path, sizeof path, "%s/%s.bin", directory, held[i].name);
            status = write_file(path, held[i].body, held[i].code.size, message,
                                message_size);
        }
    }

    if (status == BM_OK) {
        snprintf(path, sizeof path, "%s/index.json", directory);
        FILE *index = fopen(path, "wb");
        if (index == NULL) {
            status = BM_ERR_WRITE;
        } else {
            if (fprintf(index,
                        "{\n  \"kernels\": %zu,\n  \"seed\": %llu,\n"
                        "  \"entries\": [\n",
                        made, (unsigned long long)seed) < 0) {
                status = BM_ERR_WRITE;
            }
            for (size_t i = 0; i < made && status == BM_OK; i++) {
                status = write_entry(index, &held[i], arch, build,
                                     i + 1 == made);
            }
            if (status == BM_OK && fputs("  ]\n}\n", index) < 0) {
                status = BM_ERR_WRITE;
            }
            if (fclose(index) != 0 && status == BM_OK) {
                status = BM_ERR_WRITE;
            }
        }
        if (status != BM_OK && message != NULL && message_size > 0) {
            snprintf(message, message_size, "cannot write %s", path);
        }
    }

    for (size_t i = 0; i < made; i++) {
        free(held[i].body);
        held[i].body = NULL;
    }
    return status;
}
