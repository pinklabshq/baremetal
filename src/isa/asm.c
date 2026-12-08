// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/isa.h>

#define LINE_BYTES 512
#define TOKEN_BYTES 64
#define MAX_SUFFIXES 8
#define MAX_OPERANDS 8
#define MAX_UNKS 8
#define MAX_PAD (1u << 20)

struct operand {
    char text[TOKEN_BYTES];
    int marked;
};

struct named_value {
    char name[TOKEN_BYTES];
    char value[TOKEN_BYTES];
};

// One instruction line split into its parts, before any row is chosen.
struct statement {
    char mnemonic[TOKEN_BYTES];
    char suffixes[MAX_SUFFIXES][TOKEN_BYTES];
    int suffix_marked[MAX_SUFFIXES];
    size_t suffix_count;
    int long_form;
    struct operand operands[MAX_OPERANDS];
    size_t operand_count;
    struct named_value unks[MAX_UNKS];
    size_t unk_count;
};

static void say(char *message, const char *format, ...)
{
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(message, sizeof ((bm_isa_asm_error *)0)->message, format,
              arguments);
    va_end(arguments);
}

static int is_space(char c)
{
    return c == ' ' || c == '\t';
}

static int is_operand(const bm_isa_field *field)
{
    return field->kind != BM_ISA_FIELD_UNKNOWN &&
           field->kind != BM_ISA_FIELD_FLAG;
}

static int is_hex(const char *text)
{
    return text[0] == '0' && (text[1] == 'x' || text[1] == 'X');
}

static int hex_digit(char c)
{
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    return -1;
}

#define LEADING_ZERO (-2)

// Reads a whole decimal or 0x hexadecimal number. A decimal with a leading
// zero returns LEADING_ZERO: C would read it as octal, so it is refused rather
// than read either way.
static int parse_integer(const char *text, uint64_t *value)
{
    int base = is_hex(text) ? 16 : 10;
    const char *digits = base == 16 ? text + 2 : text;
    int first = hex_digit(digits[0]);
    if (first < 0 || first >= base) {
        return -1;
    }
    char *end = NULL;
    errno = 0;
    *value = strtoull(digits, &end, base);
    if (errno != 0 || *end != '\0') {
        return -1;
    }
    return base == 10 && digits[0] == '0' && digits[1] != '\0' ? LEADING_ZERO
                                                               : 0;
}

// The digits of a decimal without its leading zeros.
static const char *without_zeros(const char *digits)
{
    while (digits[0] == '0' && digits[1] != '\0') {
        digits++;
    }
    return digits;
}

// Splits text after the mnemonic into operands and name=value fields.
static int split_operands(const char *p, struct statement *s, char *message)
{
    int after_comma = 0;
    for (;;) {
        while (is_space(*p)) {
            p++;
        }
        if (*p == '\0') {
            if (after_comma) {
                say(message, "missing operand after ','");
                return -1;
            }
            return 0;
        }
        if (*p == ',') {
            say(message, "empty operand");
            return -1;
        }
        size_t length = strcspn(p, " \t,");
        char token[TOKEN_BYTES];
        if (length >= sizeof token) {
            say(message, "operand '%.*s...' is too long", 16, p);
            return -1;
        }
        memcpy(token, p, length);
        token[length] = '\0';
        p += length;
        char *equals = strchr(token, '=');
        if (equals != NULL) {
            if (after_comma) {
                say(message, "expected an operand after ',', got '%s'", token);
                return -1;
            }
            if (s->unk_count == MAX_UNKS) {
                say(message, "too many name=value fields");
                return -1;
            }
            struct named_value *unk = &s->unks[s->unk_count++];
            *equals = '\0';
            snprintf(unk->name, sizeof unk->name, "%s", token);
            snprintf(unk->value, sizeof unk->value, "%s", equals + 1);
        } else {
            if (s->unk_count > 0) {
                say(message, "operand '%s' follows a name=value field", token);
                return -1;
            }
            if (s->operand_count > 0 && !after_comma) {
                say(message, "missing ',' before '%s'", token);
                return -1;
            }
            if (s->operand_count == MAX_OPERANDS) {
                say(message, "too many operands");
                return -1;
            }
            struct operand *operand = &s->operands[s->operand_count++];
            operand->marked = length > 1 && token[length - 1] == '?';
            if (operand->marked) {
                token[length - 1] = '\0';
            }
            snprintf(operand->text, sizeof operand->text, "%s", token);
        }
        while (is_space(*p)) {
            p++;
        }
        after_comma = *p == ',';
        if (after_comma) {
            if (equals != NULL) {
                say(message, "',' after a name=value field");
                return -1;
            }
            p++;
        }
    }
}

static int parse_statement(char *head, const char *rest, struct statement *s,
                           char *message)
{
    memset(s, 0, sizeof *s);
    char *save = NULL;
    char *part = strtok_r(head, ".", &save);
    if (part == NULL || strlen(part) >= sizeof s->mnemonic) {
        say(message, "cannot read mnemonic '%s'", head);
        return -1;
    }
    snprintf(s->mnemonic, sizeof s->mnemonic, "%s", part);
    while ((part = strtok_r(NULL, ".", &save)) != NULL) {
        if (strcmp(part, "l") == 0) {
            s->long_form = 1;
            continue;
        }
        if (s->suffix_count == MAX_SUFFIXES ||
            strlen(part) >= sizeof s->suffixes[0]) {
            say(message, "cannot read suffix '.%s'", part);
            return -1;
        }
        size_t length = strlen(part);
        s->suffix_marked[s->suffix_count] = length > 1 && part[length - 1] == '?';
        if (s->suffix_marked[s->suffix_count]) {
            part[length - 1] = '\0';
        }
        snprintf(s->suffixes[s->suffix_count++], sizeof s->suffixes[0], "%s",
                 part);
    }
    return split_operands(rest, s, message);
}

// Canonical form of a decimal: its significant digits without leading or
// trailing zeros, and the power of ten they are scaled by. Zero has no digits.
struct decimal {
    char digits[48];
    long scale;
};

static int canonical(const char *text, size_t length, struct decimal *d)
{
    memset(d, 0, sizeof *d);
    size_t at = 0;
    if (at < length && (text[at] == '+' || text[at] == '-')) {
        at++;
    }
    size_t used = 0;
    long fraction = 0;
    int point = 0;
    int digits = 0;
    for (; at < length; at++) {
        char c = text[at];
        if (c == '.' && !point) {
            point = 1;
        } else if (c >= '0' && c <= '9') {
            digits = 1;
            if (used == 0 && c == '0') {
                fraction += point;
                continue;
            }
            if (used + 1 >= sizeof d->digits) {
                return -1;
            }
            d->digits[used++] = c;
            fraction += point;
        } else {
            break;
        }
    }
    if (!digits) {
        return -1;
    }
    long exponent = 0;
    if (at < length && (text[at] == 'e' || text[at] == 'E')) {
        char *end = NULL;
        exponent = strtol(text + at + 1, &end, 10);
        if (end != text + length || exponent > 1000 || exponent < -1000) {
            return -1;
        }
        at = length;
    }
    if (at != length) {
        return -1;
    }
    d->scale = exponent - fraction;
    while (used > 0 && d->digits[used - 1] == '0') {
        d->digits[--used] = '\0';
        d->scale++;
    }
    if (used == 0) {
        d->scale = 0;
    }
    return 0;
}

// Whether the decimal text equals the compact literal field exactly. Every
// compact value is a multiple of 1/32, so value * 100000 is an integer.
static int decimal_is_exact(const char *text, size_t length, uint64_t field)
{
    struct decimal written;
    struct decimal held;
    char exact[32];
    snprintf(exact, sizeof exact, "%.0f",
             (double)bm_isa_float_decode(field) * 100000.0);
    if (canonical(text, length, &written) != 0 ||
        canonical(exact, strlen(exact), &held) != 0) {
        return 0;
    }
    held.scale -= held.digits[0] != '\0' ? 5 : 0;
    return strcmp(written.digits, held.digits) == 0 &&
           written.scale == held.scale;
}

// Names the compact literals on either side of value, or why none is near.
static void nearest(double value, char *out, size_t size)
{
    if (signbit(value)) {
        snprintf(out, size, "; the literal has no sign bit");
        return;
    }
    double below = -INFINITY;
    double above = INFINITY;
    for (uint64_t field = 0; field < 64; field++) {
        double held = bm_isa_float_decode(field);
        if (held <= value && held > below) {
            below = held;
        }
        if (held >= value && held < above) {
            above = held;
        }
    }
    if (isfinite(below) && isfinite(above)) {
        snprintf(out, size, "; the nearest are %gf and %gf", below, above);
    } else if (isfinite(below) || isfinite(above)) {
        snprintf(out, size, "; the nearest is %gf",
                 isfinite(below) ? below : above);
    } else {
        out[0] = '\0';
    }
}

static int float_field(const char *text, uint64_t *field, char *message)
{
    size_t length = strlen(text);
    float value;
    if (is_hex(text)) {
        uint64_t bits;
        if (parse_integer(text, &bits) != 0 || bits > UINT32_MAX) {
            say(message, "'%s' is not the bits of a 32-bit float", text);
            return -1;
        }
        uint32_t word = (uint32_t)bits;
        memcpy(&value, &word, sizeof value);
    } else {
        char *end = NULL;
        value = strtof(text, &end);
        if (length < 2 || text[length - 1] != 'f' || end != text + length - 1) {
            say(message, "cannot read float literal '%s'", text);
            return -1;
        }
    }
    if (bm_isa_float_encode(value, field) != BM_OK) {
        char hint[64];
        nearest(value, hint, sizeof hint);
        if (is_hex(text)) {
            say(message, "%s (%gf) has no 6-bit literal form%s", text,
                (double)value, hint);
        } else {
            say(message, "%s has no 6-bit literal form%s", text, hint);
        }
        return -1;
    }
    if (!is_hex(text) && !decimal_is_exact(text, length - 1, *field)) {
        say(message, "%s is not exactly %gf", text,
            (double)bm_isa_float_decode(*field));
        return -1;
    }
    return 0;
}

// The values of field confirm rows cover, as "r0 to r63".
static void confirmed_range(const bm_isa_encoding *row, size_t f,
                            const char *prefix, char *out, size_t size)
{
    unsigned width = row->fields[f].width < 12 ? row->fields[f].width : 12;
    uint64_t low = UINT64_MAX;
    uint64_t high = 0;
    for (uint64_t v = 0; v < (1ull << width); v++) {
        if (bm_isa_value_confirmed(row, f, v)) {
            low = v < low ? v : low;
            high = v;
        }
    }
    if (low == UINT64_MAX) {
        snprintf(out, size, "no value");
    } else {
        snprintf(out, size, "%s%llu to %s%llu", prefix,
                 (unsigned long long)low, prefix, (unsigned long long)high);
    }
}

static const char *kind_wanted(bm_isa_field_kind kind)
{
    switch (kind) {
    case BM_ISA_FIELD_REGISTER:
        return "a register r<n>";
    case BM_ISA_FIELD_UNIFORM:
        return "a uniform u<n>";
    case BM_ISA_FIELD_FLOAT:
        return "a float literal (<value>f or 0x<bits>)";
    default:
        return "an integer";
    }
}

// Whether text has the form field's kind takes, without checking its range.
static int kind_fits(const bm_isa_field *field, const char *text)
{
    uint64_t ignored;
    switch (field->kind) {
    case BM_ISA_FIELD_REGISTER:
        return text[0] == 'r' && parse_integer(text + 1, &ignored) != -1 &&
               !is_hex(text + 1);
    case BM_ISA_FIELD_UNIFORM:
        return text[0] == 'u' && parse_integer(text + 1, &ignored) != -1 &&
               !is_hex(text + 1);
    case BM_ISA_FIELD_FLOAT:
        if (is_hex(text)) {
            return 1;
        }
        size_t length = strlen(text);
        char *end = NULL;
        strtof(text, &end);
        return length > 1 && text[length - 1] == 'f' && end == text + length - 1;
    default:
        return parse_integer(text, &ignored) != -1;
    }
}

// The operand no row of a mnemonic took, and each kind a row wanted there.
struct kind_miss {
    size_t operand;
    unsigned kinds;
    const char *field;
    const char *text;
};

static void say_kind(char *message, const char *mnemonic,
                     const struct kind_miss *miss)
{
    char wanted[96] = "";
    for (unsigned kind = 0; kind <= BM_ISA_FIELD_FLAG; kind++) {
        const char *name = kind_wanted((bm_isa_field_kind)kind);
        if ((miss->kinds >> kind & 1u) && strstr(wanted, name) == NULL) {
            snprintf(wanted + strlen(wanted), sizeof wanted - strlen(wanted),
                     "%s%s", wanted[0] ? " or " : "", name);
        }
    }
    char *end = NULL;
    strtof(miss->text, &end);
    int float_without_f = (miss->kinds >> BM_ISA_FIELD_FLOAT & 1u) &&
                          end != miss->text && *end == '\0';
    say(message, "%s %s takes %s, got '%s'%s", mnemonic, miss->field, wanted,
        miss->text, float_without_f ? "; a float literal ends in f" : "");
}

// How far a row got before it refused a statement; a later stage names the
// more useful error.
enum stage {
    STAGE_COUNT = 1,
    STAGE_KIND,
    STAGE_NAMES,
    STAGE_VALUES,
    STAGE_SHADOWED,
    STAGE_FITS,
};

static enum stage try_row(const bm_isa_encoding *row,
                          const struct statement *s, uint64_t *values,
                          unsigned char *bytes, struct kind_miss *miss,
                          char *message)
{
    size_t operand_fields = 0;
    char names[96] = "";
    for (size_t f = 0; f < row->field_count; f++) {
        if (is_operand(&row->fields[f])) {
            snprintf(names + strlen(names), sizeof names - strlen(names),
                     "%s%s", operand_fields++ ? ", " : "",
                     row->fields[f].name);
        }
    }
    if (operand_fields != s->operand_count) {
        say(message, "%s takes %zu operand%s (%s), got %zu", row->mnemonic,
            operand_fields, operand_fields == 1 ? "" : "s", names,
            s->operand_count);
        return STAGE_COUNT;
    }
    size_t index[MAX_OPERANDS];
    size_t o = 0;
    for (size_t f = 0; f < row->field_count; f++) {
        if (!is_operand(&row->fields[f])) {
            continue;
        }
        if (!kind_fits(&row->fields[f], s->operands[o].text)) {
            *miss = (struct kind_miss){o, 1u << row->fields[f].kind,
                                       row->fields[f].name,
                                       s->operands[o].text};
            say_kind(message, row->mnemonic, miss);
            return STAGE_KIND;
        }
        index[o++] = f;
    }

    memset(values, 0, BM_ISA_MAX_FIELDS * sizeof *values);
    int marked[BM_ISA_MAX_FIELDS] = {0};
    int seen[BM_ISA_MAX_FIELDS] = {0};
    for (size_t x = 0; x < s->suffix_count; x++) {
        size_t f = 0;
        while (f < row->field_count &&
               !(row->fields[f].kind == BM_ISA_FIELD_FLAG &&
                 strcmp(row->fields[f].name, s->suffixes[x]) == 0)) {
            f++;
        }
        if (f == row->field_count) {
            say(message, "%s has no flag .%s", row->mnemonic, s->suffixes[x]);
            return STAGE_NAMES;
        }
        if (seen[f]++) {
            say(message, "flag .%s appears twice", s->suffixes[x]);
            return STAGE_NAMES;
        }
        values[f] = 1;
        marked[f] = s->suffix_marked[x];
    }
    for (size_t u = 0; u < s->unk_count; u++) {
        size_t f = 0;
        while (f < row->field_count &&
               !(row->fields[f].kind == BM_ISA_FIELD_UNKNOWN &&
                 strcmp(row->fields[f].name, s->unks[u].name) == 0)) {
            f++;
        }
        if (f == row->field_count) {
            say(message, "%s has no field %s", row->mnemonic, s->unks[u].name);
            return STAGE_NAMES;
        }
        if (seen[f]++) {
            say(message, "field %s appears twice", s->unks[u].name);
            return STAGE_NAMES;
        }
        const bm_isa_field *field = &row->fields[f];
        int parsed = parse_integer(s->unks[u].value, &values[f]);
        if (parsed == LEADING_ZERO) {
            say(message, "%s=%s has a leading zero; write %s=%s, or 0x for hex",
                s->unks[u].name, s->unks[u].value, s->unks[u].name,
                without_zeros(s->unks[u].value));
            return STAGE_VALUES;
        }
        if (parsed != 0 ||
            (field->width < 64 && values[f] >> field->width != 0)) {
            say(message, "%s=%s does not fit %s %s (%u bit%s)",
                s->unks[u].name, s->unks[u].value, row->mnemonic,
                field->name, field->width, field->width == 1 ? "" : "s");
            return STAGE_VALUES;
        }
    }

    for (o = 0; o < s->operand_count; o++) {
        size_t f = index[o];
        const bm_isa_field *field = &row->fields[f];
        const char *text = s->operands[o].text;
        marked[f] = s->operands[o].marked;
        uint64_t limit = field->width < 64 ? (1ull << field->width) - 1
                                           : UINT64_MAX;
        switch (field->kind) {
        case BM_ISA_FIELD_REGISTER:
        case BM_ISA_FIELD_UNIFORM:
            if (parse_integer(text + 1, &values[f]) == LEADING_ZERO) {
                say(message, "%s has a leading zero; write %c%s", text, text[0],
                    without_zeros(text + 1));
                return STAGE_VALUES;
            }
            if (values[f] > limit) {
                say(message, "%s does not fit %s %s (%c0 to %c%llu)", text,
                    row->mnemonic, field->name, text[0], text[0],
                    (unsigned long long)limit);
                return STAGE_VALUES;
            }
            break;
        case BM_ISA_FIELD_FLOAT:
            if (float_field(text, &values[f], message) != 0) {
                return STAGE_VALUES;
            }
            break;
        default:
            if (parse_integer(text, &values[f]) == LEADING_ZERO) {
                say(message, "%s has a leading zero; write %s, or 0x for hex",
                    text, without_zeros(text));
                return STAGE_VALUES;
            }
            if (values[f] > limit) {
                say(message, "%s does not fit %s %s (0 to %llu)", text,
                    row->mnemonic, field->name, (unsigned long long)limit);
                return STAGE_VALUES;
            }
            break;
        }
    }

    for (size_t f = 0; f < row->field_count; f++) {
        const bm_isa_field *field = &row->fields[f];
        int present = field->kind != BM_ISA_FIELD_FLAG || values[f] != 0;
        if (field->kind == BM_ISA_FIELD_UNKNOWN || !present || marked[f] ||
            bm_isa_value_confirmed(row, f, values[f])) {
            continue;
        }
        char range[64];
        const char *prefix = field->kind == BM_ISA_FIELD_REGISTER  ? "r"
                             : field->kind == BM_ISA_FIELD_UNIFORM ? "u"
                                                                   : "";
        confirmed_range(row, f, prefix, range, sizeof range);
        if (field->kind == BM_ISA_FIELD_FLAG) {
            say(message, "%s .%s is unconfirmed; write .%s? to emit it as it "
                         "stands",
                row->mnemonic, field->name, field->name);
        } else {
            say(message, "%s %s %s%llu is unconfirmed (confirm rows cover %s); "
                         "write %s%llu? to emit it as it stands",
                row->mnemonic, field->name, prefix,
                (unsigned long long)values[f], range, prefix,
                (unsigned long long)values[f]);
        }
        return STAGE_VALUES;
    }

    if (bm_isa_encode(row, values, bytes) != BM_OK) {
        say(message, "%s: a value does not fit its field", row->mnemonic);
        return STAGE_VALUES;
    }
    const bm_isa_encoding *decoded = bm_isa_match(bytes, row->length);
    if (decoded != row || bm_isa_length(bytes, row->length) != row->length) {
        say(message, "these %s bits decode as %s, an earlier row; write that "
                     "row instead",
            row->mnemonic, decoded != NULL ? decoded->mnemonic : ".raw");
        return STAGE_SHADOWED;
    }
    return STAGE_FITS;
}

struct output {
    unsigned char *bytes;
    size_t size;
    size_t capacity;
};

static int emit(struct output *out, const unsigned char *bytes, size_t size)
{
    if (out->size + size > out->capacity) {
        size_t capacity = out->capacity ? out->capacity : 1024;
        while (capacity < out->size + size) {
            capacity *= 2;
        }
        unsigned char *grown = realloc(out->bytes, capacity);
        if (grown == NULL) {
            return -1;
        }
        out->bytes = grown;
        out->capacity = capacity;
    }
    memcpy(out->bytes + out->size, bytes, size);
    out->size += size;
    return 0;
}

static bm_status instruction(char *head, const char *rest,
                             struct output *out, char *message)
{
    struct statement s;
    if (parse_statement(head, rest, &s, message) != 0) {
        return BM_ERR_FORMAT;
    }
    const bm_isa_encoding *chosen = NULL;
    unsigned char chosen_bytes[BM_ISA_MAX_LENGTH];
    enum stage best = 0;
    struct kind_miss kind = {0, 0, NULL, NULL};
    int known = 0;
    for (size_t r = 0; r < bm_isa_g16_count; r++) {
        const bm_isa_encoding *row = &bm_isa_g16[r];
        if (strcmp(row->mnemonic, s.mnemonic) != 0) {
            continue;
        }
        known = 1;
        uint64_t values[BM_ISA_MAX_FIELDS];
        unsigned char bytes[BM_ISA_MAX_LENGTH];
        char why[sizeof ((bm_isa_asm_error *)0)->message];
        struct kind_miss miss = {0, 0, NULL, NULL};
        enum stage reached = try_row(row, &s, values, bytes, &miss, why);
        if (reached == STAGE_FITS) {
            if (chosen == NULL ||
                (s.long_form ? row->length > chosen->length
                             : row->length < chosen->length)) {
                chosen = row;
                memcpy(chosen_bytes, bytes, row->length);
            }
        } else if (reached == STAGE_KIND && best == STAGE_KIND &&
                   miss.operand == kind.operand) {
            kind.kinds |= miss.kinds;
            say_kind(message, s.mnemonic, &kind);
        } else if (reached > best ||
                   (reached == STAGE_KIND && best == STAGE_KIND &&
                    miss.operand > kind.operand)) {
            best = reached;
            kind = miss;
            memcpy(message, why, sizeof why);
        }
    }
    if (!known) {
        say(message, "unknown mnemonic '%s'", s.mnemonic);
        return BM_ERR_FORMAT;
    }
    if (chosen == NULL) {
        return BM_ERR_FORMAT;
    }
    return emit(out, chosen_bytes, chosen->length) == 0 ? BM_OK
                                                       : BM_ERR_MEMORY;
}

static bm_status raw(const char *rest, struct output *out, char *message)
{
    while (is_space(*rest)) {
        rest++;
    }
    size_t digits = strcspn(rest, " \t");
    const char *after = rest + digits;
    while (is_space(*after)) {
        after++;
    }
    if (!is_hex(rest) || *after != '\0') {
        say(message, ".raw takes one 0x<hex> operand");
        return BM_ERR_FORMAT;
    }
    rest += 2;
    digits -= 2;
    if (digits == 0 || digits % 2 != 0 || digits / 2 > BM_ISA_MAX_LENGTH) {
        say(message, ".raw takes 1 to %d whole bytes, got %zu hex digits",
            BM_ISA_MAX_LENGTH, digits);
        return BM_ERR_FORMAT;
    }
    unsigned char bytes[BM_ISA_MAX_LENGTH];
    for (size_t b = 0; b < digits / 2; b++) {
        int high = hex_digit(rest[2 * b]);
        int low = hex_digit(rest[2 * b + 1]);
        if (high < 0 || low < 0) {
            say(message, ".raw takes hex digits only");
            return BM_ERR_FORMAT;
        }
        bytes[b] = (unsigned char)(high << 4 | low);
    }
    size_t length = bm_isa_length(bytes, digits / 2);
    if (length != digits / 2) {
        say(message, ".raw holds %zu bytes, but the length rule reads %zu "
                     "from them",
            digits / 2, length);
        return BM_ERR_FORMAT;
    }
    return emit(out, bytes, length) == 0 ? BM_OK : BM_ERR_MEMORY;
}

static bm_status pad(const char *rest, struct output *out, char *message)
{
    while (is_space(*rest)) {
        rest++;
    }
    char text[TOKEN_BYTES];
    snprintf(text, sizeof text, "%s", rest);
    size_t end = strlen(text);
    while (end > 0 && is_space(text[end - 1])) {
        text[--end] = '\0';
    }
    uint64_t count;
    int parsed = parse_integer(text, &count);
    if (parsed == LEADING_ZERO) {
        say(message, ".pad %s has a leading zero; write .pad %s, or 0x for hex",
            text, without_zeros(text));
        return BM_ERR_FORMAT;
    }
    if (parsed != 0 || count == 0 || count > MAX_PAD) {
        say(message, ".pad takes a byte count from 2 to %u", MAX_PAD);
        return BM_ERR_FORMAT;
    }
    if (count % 2 != 0) {
        say(message, ".pad %llu is odd: fill comes in 2-byte halfwords",
            (unsigned long long)count);
        return BM_ERR_FORMAT;
    }
    const unsigned char fill[2] = {BM_ISA_G16_FILL & 0xff,
                                   BM_ISA_G16_FILL >> 8};
    for (uint64_t b = 0; b < count; b += 2) {
        if (emit(out, fill, 2) != 0) {
            return BM_ERR_MEMORY;
        }
    }
    return BM_OK;
}

bm_status bm_isa_assemble(const char *text, size_t length,
                          unsigned char **bytes, size_t *size,
                          size_t *instructions, bm_isa_asm_error *error)
{
    if (text == NULL || bytes == NULL || size == NULL ||
        instructions == NULL || error == NULL) {
        return BM_ERR_ARG;
    }
    memset(error, 0, sizeof *error);
    *bytes = NULL;
    *size = 0;
    *instructions = 0;
    struct output out = {NULL, 0, 0};
    size_t count = 0;
    size_t at = 0;
    bm_status status = BM_OK;
    while (at < length && status == BM_OK) {
        error->line++;
        size_t end = at;
        while (end < length && text[end] != '\n') {
            end++;
        }
        size_t used = end - at;
        const char *comment = memchr(text + at, ';', used);
        if (comment != NULL) {
            used = (size_t)(comment - (text + at));
        }
        char line[LINE_BYTES];
        if (used >= sizeof line) {
            say(error->message, "line is longer than %d bytes", LINE_BYTES - 1);
            status = BM_ERR_FORMAT;
            break;
        }
        memcpy(line, text + at, used);
        line[used] = '\0';
        if (memchr(line, '\0', used) != NULL) {
            say(error->message, "line holds a NUL byte");
            status = BM_ERR_FORMAT;
            break;
        }
        at = end + 1;
        while (used > 0 && (is_space(line[used - 1]) || line[used - 1] == '\r')) {
            line[--used] = '\0';
        }
        char *head = line;
        while (is_space(*head)) {
            head++;
        }
        if (*head == '\0') {
            continue;
        }
        char *rest = head + strcspn(head, " \t");
        if (*rest != '\0') {
            *rest++ = '\0';
        }
        if (strcmp(head, ".pad") == 0) {
            status = pad(rest, &out, error->message);
        } else if (strcmp(head, ".raw") == 0) {
            status = raw(rest, &out, error->message);
            count++;
        } else if (head[0] == '.') {
            say(error->message, "unknown directive '%s'", head);
            status = BM_ERR_FORMAT;
        } else {
            status = instruction(head, rest, &out, error->message);
            count++;
        }
    }
    if (status != BM_OK) {
        if (status == BM_ERR_MEMORY) {
            say(error->message, "out of memory");
        }
        free(out.bytes);
        return status;
    }
    error->line = 0;
    *bytes = out.bytes;
    *size = out.size;
    *instructions = count;
    return BM_OK;
}
