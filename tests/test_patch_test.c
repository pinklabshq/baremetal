// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <baremetal/archive.h>
#include <baremetal/baremetal.h>

#include "patch_test.h"

// The kernel the hardware check compiles, so a run edits a real archive.
#ifndef BM_KERNEL_PATH
#define BM_KERNEL_PATH "tests/kernels/scale.metal"
#endif

#define LITERAL_3_14159 "\xd0\x0f\x49\x40"

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

// A buffer of size bytes with the literal copied into each offset listed, so a
// search meets exactly the number of matches the case is about.
static unsigned char *buffer_with(const size_t *offsets, size_t count,
                                  size_t size)
{
    unsigned char *bytes = calloc(size, 1);
    if (bytes == NULL) {
        fprintf(stderr, "cannot allocate %zu bytes\n", size);
        exit(EXIT_FAILURE);
    }
    for (size_t i = 0; i < count; i++) {
        memcpy(bytes + offsets[i], LITERAL_3_14159, 4);
    }
    return bytes;
}

static void check_no_match(void)
{
    unsigned char bytes[64];
    memset(bytes, 0, sizeof bytes);

    bm_patch_literal found = bm_patch_find_literal(bytes, sizeof bytes);
    CHECK(found.total == 0);
    CHECK(found.count == 0);
    CHECK(bm_patch_literal_verdict(found.total) == BM_PATCH_LITERAL_NOT_UNIQUE);

    // A buffer too short to hold the literal at all holds no match either.
    memcpy(bytes, LITERAL_3_14159, 3);
    found = bm_patch_find_literal(bytes, 3);
    CHECK(found.total == 0);
    CHECK(bm_patch_literal_verdict(found.total) == BM_PATCH_LITERAL_NOT_UNIQUE);

    found = bm_patch_find_literal(NULL, 64);
    CHECK(found.total == 0);
    CHECK(found.count == 0);
}

static void check_one_match(void)
{
    // The last four bytes are the last place a match can start, so an offset
    // near the end of the buffer is where an off-by-one shows.
    const size_t offsets[] = {60};
    unsigned char *bytes = buffer_with(offsets, 1, 64);

    bm_patch_literal found = bm_patch_find_literal(bytes, 64);
    CHECK(found.total == 1);
    CHECK(found.count == 1);
    CHECK(found.offsets[0] == 60);
    CHECK(bm_patch_literal_verdict(found.total) == BM_PATCH_NO_VERDICT);
    free(bytes);
}

static void check_two_matches(void)
{
    const size_t offsets[] = {8, 40};
    unsigned char *bytes = buffer_with(offsets, 2, 64);

    bm_patch_literal found = bm_patch_find_literal(bytes, 64);
    CHECK(found.total == 2);
    CHECK(found.count == 2);
    CHECK(found.offsets[0] == 8);
    CHECK(found.offsets[1] == 40);
    CHECK(bm_patch_literal_verdict(found.total) == BM_PATCH_LITERAL_NOT_UNIQUE);
    free(bytes);
}

// A buffer holding more matches than a report lists keeps the count exact and
// lists the first BM_PATCH_MAX_MATCHES of them.
static void check_many_matches(void)
{
    size_t offsets[BM_PATCH_MAX_MATCHES + 4];
    for (size_t i = 0; i < sizeof offsets / sizeof offsets[0]; i++) {
        offsets[i] = i * 8;
    }
    size_t size = offsets[sizeof offsets / sizeof offsets[0] - 1] + 4;
    unsigned char *bytes = buffer_with(offsets, sizeof offsets / sizeof offsets[0],
                                       size);

    bm_patch_literal found = bm_patch_find_literal(bytes, size);
    CHECK(found.total == sizeof offsets / sizeof offsets[0]);
    CHECK(found.count == BM_PATCH_MAX_MATCHES);
    CHECK(found.offsets[0] == 0);
    CHECK(found.offsets[BM_PATCH_MAX_MATCHES - 1] ==
          (BM_PATCH_MAX_MATCHES - 1) * 8);
    free(bytes);
}

static void check_function_names(void)
{
    CHECK(bm_patch_function_name_valid("scale"));
    CHECK(bm_patch_function_name_valid("_k2"));
    CHECK(!bm_patch_function_name_valid(NULL));
    CHECK(!bm_patch_function_name_valid(""));
    CHECK(!bm_patch_function_name_valid("2k"));
    CHECK(!bm_patch_function_name_valid("a b"));
    CHECK(!bm_patch_function_name_valid("q\"\\"));
    CHECK(!bm_patch_function_name_valid("tab\there"));
    CHECK(!bm_patch_function_name_valid("\xc3\xb1"));

    // The longest name the report holds whole, and one byte past it.
    char name[BM_PATCH_FUNCTION_BYTES + 1];
    memset(name, 'k', sizeof name);
    name[BM_PATCH_FUNCTION_BYTES - 1] = '\0';
    CHECK(bm_patch_function_name_valid(name));
    name[BM_PATCH_FUNCTION_BYTES - 1] = 'k';
    name[BM_PATCH_FUNCTION_BYTES] = '\0';
    CHECK(!bm_patch_function_name_valid(name));
}

// An archive whose only section is a __TEXT,__compute of section_size bytes at
// file_offset into bytes, so the replacement can be checked without Metal.
static void archive_over(bm_archive *archive, unsigned char *bytes, size_t size,
                         uint64_t file_offset, uint64_t section_size)
{
    memset(archive, 0, sizeof *archive);
    archive->bytes = bytes;
    archive->size = size;
    archive->gpu_slice = -1;
    archive->section_count = 1;
    bm_archive_section *section = &archive->sections[0];
    snprintf(section->segment, sizeof section->segment, "__TEXT");
    snprintf(section->name, sizeof section->name, "__compute");
    section->file_offset = file_offset;
    section->offset = file_offset;
    section->size = section_size;
}

// The replacement writes only when the search inside __compute found the
// constant exactly once; two matches leave every byte as it was.
static void check_replace_literal(void)
{
    const float value = 10.0f;
    const size_t two[] = {16 + 8, 16 + 40};
    unsigned char *bytes = buffer_with(two, 2, 96);
    unsigned char before[96];
    memcpy(before, bytes, sizeof before);

    bm_archive archive;
    archive_over(&archive, bytes, 96, 16, 64);
    bm_patch_report report;
    memset(&report, 0, sizeof report);
    CHECK(bm_patch_replace_literal(&archive, value, &report) == BM_OK);
    CHECK(report.literal_searched == 1);
    CHECK(report.literal_found == 0);
    CHECK(report.matches.total == 2);
    CHECK(memcmp(bytes, before, sizeof before) == 0);
    CHECK(bm_patch_literal_verdict(report.matches.total) ==
          BM_PATCH_LITERAL_NOT_UNIQUE);
    free(bytes);

    // A copy of the bytes before __compute starts is not the constant the
    // kernel reads, so one match inside the section is the only one counted.
    const size_t one[] = {4, 16 + 40};
    bytes = buffer_with(one, 2, 96);
    archive_over(&archive, bytes, 96, 16, 64);
    memset(&report, 0, sizeof report);
    CHECK(bm_patch_replace_literal(&archive, value, &report) == BM_OK);
    CHECK(report.literal_found == 1);
    CHECK(report.matches.total == 1);
    CHECK(report.literal_offset == 40);
    CHECK(report.literal_file_offset == 56);
    CHECK(report.old_value == 3.14159f);
    CHECK(memcmp(bytes + 56, &value, sizeof value) == 0);
    CHECK(memcmp(bytes + 4, LITERAL_3_14159, 4) == 0);
    free(bytes);

    unsigned char empty[32];
    memset(empty, 0, sizeof empty);
    archive_over(&archive, empty, sizeof empty, 0, sizeof empty);
    snprintf(archive.sections[0].name, sizeof archive.sections[0].name,
             "__other");
    memset(&report, 0, sizeof report);
    CHECK(bm_patch_replace_literal(&archive, value, &report) == BM_ERR_FORMAT);
    CHECK(bm_patch_replace_literal(NULL, value, &report) == BM_ERR_ARG);
}

#define JUDGE_COUNT 16u

// Output i of the kernel run with value, as the fused reference computes it.
static void kernel_outputs(float *out, float value)
{
    for (uint32_t i = 0; i < JUDGE_COUNT; i++) {
        out[i] = fmaf((float)i, value, 2.71828f);
    }
}

// The verdict rule on outputs whose answer is known, so each way a run can
// end is decided here without a GPU.
static void check_judge(void)
{
    float edited[JUDGE_COUNT];
    float control[JUDGE_COUNT];
    bm_patch_judgement judgement;

    kernel_outputs(edited, 10.0f);
    kernel_outputs(control, 3.14159f);
    bm_patch_judge(edited, control, JUDGE_COUNT, 10.0f, &judgement);
    CHECK(judgement.verdict == BM_PATCH_EDITED_CODE_RAN);
    CHECK(judgement.edited.mismatches == 0);
    CHECK(judgement.control.mismatches == 0);
    CHECK(judgement.edited.first_count == 0);

    // The last element is counted like every other.
    edited[JUDGE_COUNT - 1] += 1.0f;
    bm_patch_judge(edited, control, JUDGE_COUNT, 10.0f, &judgement);
    CHECK(judgement.verdict == BM_PATCH_NO_VERDICT);
    CHECK(judgement.edited.mismatches == 1);
    CHECK(judgement.edited.first_count == 1);
    CHECK(judgement.edited.first[0].index == JUDGE_COUNT - 1);
    CHECK(judgement.control.mismatches == 0);

    // NaN written over the constant makes every edited output NaN, and NaN
    // where the reference is NaN is the output it predicts.
    kernel_outputs(edited, NAN);
    CHECK(isnan(edited[0]) && isnan(edited[JUDGE_COUNT - 1]));
    bm_patch_judge(edited, control, JUDGE_COUNT, NAN, &judgement);
    CHECK(judgement.verdict == BM_PATCH_EDITED_CODE_RAN);
    CHECK(judgement.edited.mismatches == 0);

    // Both pipelines ran the unedited bytes.
    kernel_outputs(edited, 3.14159f);
    bm_patch_judge(edited, control, JUDGE_COUNT, 10.0f, &judgement);
    CHECK(judgement.verdict == BM_PATCH_ORIGINAL_CODE_RAN);
    CHECK(judgement.edited.mismatches == JUDGE_COUNT - 1);
    CHECK(judgement.control.mismatches == 0);

    // An edited output that differs from the unedited one only in its last
    // element is not the unedited output, so it decides nothing.
    kernel_outputs(edited, 3.14159f);
    edited[JUDGE_COUNT - 1] += 1.0f;
    bm_patch_judge(edited, control, JUDGE_COUNT, 10.0f, &judgement);
    CHECK(judgement.verdict == BM_PATCH_NO_VERDICT);
    CHECK(judgement.control.mismatches == 0);

    // Both pipelines ran the edited bytes: the outputs are identical, but they
    // are not the unedited output, so the control proves nothing and neither
    // verdict stands.
    kernel_outputs(edited, 10.0f);
    kernel_outputs(control, 10.0f);
    bm_patch_judge(edited, control, JUDGE_COUNT, 10.0f, &judgement);
    CHECK(judgement.verdict == BM_PATCH_NO_VERDICT);
    CHECK(judgement.verdict != BM_PATCH_ORIGINAL_CODE_RAN);
    CHECK(judgement.edited.mismatches == 0);
    CHECK(judgement.control.mismatches == JUDGE_COUNT - 1);
    CHECK(judgement.control.first_count == BM_PATCH_MAX_MISMATCHES);
    CHECK(judgement.control.first[0].index == 1);

    // Identical outputs that match no reference at all decide nothing either.
    for (uint32_t i = 0; i < JUDGE_COUNT; i++) {
        edited[i] = -1.0f;
        control[i] = -1.0f;
    }
    bm_patch_judge(edited, control, JUDGE_COUNT, 10.0f, &judgement);
    CHECK(judgement.verdict == BM_PATCH_NO_VERDICT);

    // The edited output matches neither the new value nor the unedited output,
    // while the control is clean.
    kernel_outputs(control, 3.14159f);
    bm_patch_judge(edited, control, JUDGE_COUNT, 10.0f, &judgement);
    CHECK(judgement.verdict == BM_PATCH_NO_VERDICT);
    CHECK(judgement.edited.mismatches == JUDGE_COUNT);
    CHECK(judgement.control.mismatches == 0);
    CHECK(judgement.edited.first[0].index == 0);
    CHECK(judgement.edited.first[0].actual == -1.0f);

    // The kernel's own value writes the same bytes back, so the edited and the
    // control outputs are one and the first rule decides.
    kernel_outputs(edited, 3.14159f);
    bm_patch_judge(edited, control, JUDGE_COUNT, 3.14159f, &judgement);
    CHECK(judgement.verdict == BM_PATCH_EDITED_CODE_RAN);
}

// Writes report and returns the text, which the caller frees, or null.
static char *report_text(const bm_patch_report *report)
{
    char *text = NULL;
    size_t length = 0;
    FILE *stream = open_memstream(&text, &length);
    CHECK(stream != NULL);
    if (stream == NULL) {
        return NULL;
    }
    bm_status status = bm_patch_report_write_json(stream, report, 2, 0);
    CHECK(fclose(stream) == 0);
    CHECK(status == BM_OK);
    CHECK(text != NULL);
    // The object ends where it started rather than with a newline, so it can
    // stand inside a larger document.
    CHECK(text != NULL && length > 0 && text[length - 1] == '}');
    return text;
}

static int holds(const char *text, const char *field)
{
    int found = text != NULL && strstr(text, field) != NULL;
    if (!found) {
        fprintf(stderr, "the report lacks %s\n", field);
    }
    return found;
}

// The report a run writes is what a reader sees first, so it has to hold the
// verdict and the fields the run decided.
static void check_report_json(void)
{
    bm_patch_report report;
    memset(&report, 0, sizeof report);
    report.verdict = BM_PATCH_EDITED_CODE_RAN;
    report.elements = BM_PATCH_ELEMENTS;
    report.dispatched = 1;
    report.new_value = 10.0f;
    report.literal_searched = 1;
    report.literal_found = 1;
    report.old_value = 3.14159f;
    snprintf(report.sip, sizeof report.sip, "enabled");
    snprintf(report.macos_build, sizeof report.macos_build, "26B123");
    snprintf(report.literal_section, sizeof report.literal_section,
             "__GPU_METADATA,__compute");
    report.literal_offset = 0x438;
    report.literal_file_offset = 0x1cf8;
    report.matches.total = 1;
    report.matches.count = 1;
    report.matches.offsets[0] = 0x438;
    report.outputs[0] = 2.71828f;

    char *text = report_text(&report);
    CHECK(holds(text, "\"verdict\": \"edited_code_ran\""));
    CHECK(holds(text, "\"rejected\": false"));
    CHECK(holds(text, "\"sip\": \"enabled\""));
    CHECK(holds(text, "\"literal_section\": \"__GPU_METADATA,__compute\""));
    CHECK(holds(text, "\"literal_offset\": \"0x438\""));
    CHECK(holds(text, "\"literal_file_offset\": \"0x1cf8\""));
    CHECK(holds(text, "\"match_offsets\": ["));
    CHECK(holds(text, "\n  \"mismatches\": 0"));
    CHECK(holds(text, "\n  \"reference\": \"fma\""));
    CHECK(holds(text, "\n  \"first_mismatches\": []"));
    free(text);

    // A run whose output matches no reference reaches no verdict, and lists
    // the outputs that differed.
    report.verdict = BM_PATCH_NO_VERDICT;
    report.mismatches = 1048575;
    report.first_mismatch_count = 1;
    report.first_mismatches[0].index = 1;
    report.first_mismatches[0].expected = 12.71828f;
    report.first_mismatches[0].actual = 0.0f;
    report.new_value = NAN;

    text = report_text(&report);
    CHECK(holds(text, "\"verdict\": null"));
    CHECK(holds(text, "\"new_value\": \"nan\""));
    CHECK(holds(text, "\n  \"mismatches\": 1048575"));
    CHECK(holds(text, "\"index\": 1,"));
    CHECK(holds(text, "\"actual\": 0\n"));
    free(text);

    // A run that loaded a caller's archive searched nothing and dispatched
    // nothing, so it reports neither where the literal is nor any count.
    memset(&report, 0, sizeof report);
    report.verdict = BM_PATCH_REJECTED;
    report.rejected = 1;
    report.new_value = 10.0f;
    snprintf(report.archive, sizeof report.archive, "corrupt.bin");

    text = report_text(&report);
    CHECK(holds(text, "\"verdict\": \"rejected\""));
    CHECK(holds(text, "\"literal_section\": null"));
    CHECK(holds(text, "\"literal_offset\": null"));
    CHECK(holds(text, "\"literal_file_offset\": null"));
    CHECK(holds(text, "\"old_value\": null"));
    CHECK(holds(text, "\"literal_matches\": null"));
    CHECK(holds(text, "\"match_offsets\": null"));
    CHECK(holds(text, "\n  \"mismatches\": null"));
    CHECK(holds(text, "\n  \"reference\": null"));
    CHECK(holds(text, "\"control_mismatches\": null"));
    CHECK(holds(text, "\"control_reference\": null"));
    CHECK(holds(text, "\n  \"outputs\": null"));
    CHECK(holds(text, "\n  \"first_mismatches\": null"));
    free(text);

    // A search that found the literal twice read no single offset or value.
    report.verdict = BM_PATCH_LITERAL_NOT_UNIQUE;
    report.rejected = 0;
    report.archive[0] = '\0';
    report.literal_searched = 1;
    report.matches.total = 2;
    report.matches.count = 2;
    report.matches.offsets[0] = 0x10;
    report.matches.offsets[1] = 0x438;

    text = report_text(&report);
    CHECK(holds(text, "\"literal_matches\": 2"));
    CHECK(holds(text, "\"0x10\""));
    CHECK(holds(text, "\"literal_offset\": null"));
    CHECK(holds(text, "\"old_value\": null"));
    free(text);
}

// The whole run, on the GPU this machine has: the edited archive must produce
// the output of the value written over the constant, and the unedited one the
// output of the constant it still carries.
static void check_hardware(void)
{
    bm_patch_options options;
    memset(&options, 0, sizeof options);
    options.source_path = BM_KERNEL_PATH;
    options.function = BM_PATCH_KERNEL;
    options.value = 10.0f;
    char message[512];
    options.message = message;
    options.message_size = sizeof message;

    bm_patch_test test;
    bm_status status = bm_patch_test_run(&options, &test);
    if (status != BM_OK) {
        fprintf(stderr, "the run failed: %s\n", message);
        failures++;
        return;
    }

    const bm_patch_report *report = test.report;
    CHECK(report != NULL);
    if (report == NULL) {
        bm_patch_test_free(&test);
        return;
    }

    CHECK(report->verdict == BM_PATCH_EDITED_CODE_RAN);
    CHECK(report->rejected == 0);
    CHECK(report->mismatches == 0);
    CHECK(report->control_mismatches == 0);
    CHECK(report->literal_searched == 1);
    CHECK(report->literal_found == 1);
    CHECK(report->matches.total == 1);
    CHECK(report->old_value == 3.14159f);
    CHECK(report->new_value == 10.0f);
    // The constant sits in the pooled constants the program reads, not in the
    // machine code of the entry point.
    CHECK(strcmp(report->literal_section, "__TEXT,__text") != 0);
    CHECK(report->literal_section[0] != '\0');
    CHECK(report->sip[0] != '\0');
    CHECK(report->macos_build[0] != '\0');

    // Element 0 multiplies 0, so it is the kernel's own addend whichever value
    // the constant holds, and element 1 is 10 higher when the edit took.
    CHECK(report->outputs[0] == 2.71828f);
    CHECK(report->outputs[1] == 12.71828f);

    // One sample per dispatch, each a time the GPU reported.
    CHECK(test.result.samples.count == 2);
    CHECK(test.result.summary.n == 2);
    CHECK(test.result.samples.values[0] > 0);
    CHECK(test.result.samples.values[1] > 0);

    bm_patch_test_free(&test);
    CHECK(test.report == NULL);
}

static uint32_t read_u32(const unsigned char *at)
{
    uint32_t value = 0;
    memcpy(&value, at, sizeof value);
    return value;
}

// The offset of the nested __TEXT,__text section inside the object that
// __compute holds, or 0 when the object names none.
static uint64_t nested_text_offset(const unsigned char *object, size_t size)
{
    if (size < 32 || read_u32(object) != 0xfeedfacfu) {
        return 0;
    }
    uint32_t commands = read_u32(object + 16);
    size_t at = 32;
    for (uint32_t i = 0; i < commands && at + 8 <= size; i++) {
        uint32_t command = read_u32(object + at);
        uint32_t command_size = read_u32(object + at + 4);
        if (command_size < 8 || command_size > size - at) {
            return 0;
        }
        if (command == 0x19u && command_size >= 72) {
            uint32_t sections = read_u32(object + at + 64);
            for (uint32_t k = 0; k < sections; k++) {
                size_t section = at + 72 + (size_t)k * 80;
                if (section + 80 > at + command_size) {
                    return 0;
                }
                if (strncmp((const char *)object + section, "__text", 16) == 0 &&
                    strncmp((const char *)object + section + 16, "__TEXT", 16) ==
                        0) {
                    return read_u32(object + section + 48);
                }
            }
        }
        at += command_size;
    }
    return 0;
}

// An archive of the kernel whose machine code has four bytes overwritten, so
// the GPU runs code that produces neither the edited nor the unedited output.
static int write_corrupted_code(char *path, size_t capacity)
{
    snprintf(path, capacity, "%s/bm-patch-test-code-XXXXXX",
             getenv("TMPDIR") != NULL ? getenv("TMPDIR") : "/tmp");
    int descriptor = mkstemp(path);
    if (descriptor < 0) {
        return 0;
    }
    close(descriptor);

    char message[256];
    if (bm_archive_compile(BM_KERNEL_PATH, BM_PATCH_KERNEL, path, message,
                           sizeof message) != BM_OK) {
        fprintf(stderr, "the kernel did not compile: %s\n", message);
        return 0;
    }
    bm_archive archive;
    if (bm_archive_open(path, &archive) != BM_OK) {
        return 0;
    }
    bm_archive_section *compute =
        bm_archive_find_section(&archive, "__TEXT", "__compute");
    uint64_t text = compute == NULL
                        ? 0
                        : nested_text_offset(archive.bytes + compute->file_offset,
                                             (size_t)compute->size);
    const unsigned char ones[4] = {0xff, 0xff, 0xff, 0xff};
    int written = text != 0 &&
                  bm_archive_patch(&archive, "__TEXT", "__compute", text + 0x40,
                                   ones, sizeof ones) == BM_OK &&
                  bm_archive_write(&archive, path) == BM_OK;
    bm_archive_close(&archive);
    return written;
}

// A run whose edited output matches no reference keeps its report: the
// verdict stays unreached, and the counts and the first differing outputs are
// there to read.
static void check_neither_reference(void)
{
    char archive[512];
    if (!write_corrupted_code(archive, sizeof archive)) {
        fprintf(stderr, "the corrupted archive cannot be written\n");
        failures++;
        return;
    }

    bm_patch_options options;
    memset(&options, 0, sizeof options);
    options.source_path = BM_KERNEL_PATH;
    options.function = BM_PATCH_KERNEL;
    options.archive_path = archive;
    options.value = 10.0f;
    char message[512];
    options.message = message;
    options.message_size = sizeof message;

    bm_patch_test test;
    bm_status status = bm_patch_test_run(&options, &test);
    unlink(archive);
    CHECK(status == BM_ERR_MISMATCH);
    CHECK(test.report != NULL);
    if (test.report == NULL) {
        return;
    }

    const bm_patch_report *report = test.report;
    CHECK(report->verdict == BM_PATCH_NO_VERDICT);
    CHECK(report->dispatched == 1);
    CHECK(report->literal_searched == 0);
    CHECK(report->literal_found == 0);
    CHECK(report->mismatches > 0);
    CHECK(report->control_mismatches == 0);
    CHECK(report->first_mismatch_count > 0);
    if (report->first_mismatch_count > 0) {
        const bm_patch_mismatch *first = &report->first_mismatches[0];
        CHECK(first->index < BM_PATCH_ELEMENTS);
        CHECK(!(first->actual == first->expected));
    }
    CHECK(report->control_first_mismatch_count == 0);
    CHECK(test.result.samples.count == 2);

    char *text = report_text(report);
    CHECK(holds(text, "\"verdict\": null"));
    CHECK(holds(text, "\"literal_offset\": null"));
    CHECK(holds(text, "\"old_value\": null"));
    CHECK(holds(text, "\n  \"first_mismatches\": [\n"));
    free(text);
    bm_patch_test_free(&test);
}

// A pipeline function no archive holds is refused by fail-on-miss, and the
// run reports the refusal with no count it did not make.
static void check_missing_function(void)
{
    bm_patch_options options;
    memset(&options, 0, sizeof options);
    options.source_path = BM_KERNEL_PATH;
    options.function = "other_kernel";
    options.value = 10.0f;
    char message[512];
    options.message = message;
    options.message_size = sizeof message;

    bm_patch_test test;
    bm_status status = bm_patch_test_run(&options, &test);
    CHECK(status == BM_OK);
    if (status != BM_OK) {
        fprintf(stderr, "the run failed: %s\n", message);
        return;
    }
    const bm_patch_report *report = test.report;
    CHECK(report->verdict == BM_PATCH_REJECTED);
    CHECK(report->rejected == 1);
    CHECK(report->error == 1);
    CHECK(report->dispatched == 0);
    CHECK(report->literal_found == 1);

    char *text = report_text(report);
    CHECK(holds(text, "\"verdict\": \"rejected\""));
    CHECK(holds(text, "\n  \"mismatches\": null"));
    CHECK(holds(text, "\n  \"reference\": null"));
    CHECK(holds(text, "\"control_mismatches\": null"));
    free(text);
    bm_patch_test_free(&test);

    // A name that is not an identifier never reaches Metal.
    options.function = "a b";
    CHECK(bm_patch_test_run(&options, &test) == BM_ERR_ARG);
}

int main(int argc, char **argv)
{
    // The search, the replacement, the verdict and the writer need no
    // hardware, so they run wherever the tests are built; the run itself needs
    // the GPU.
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        check_hardware();
        check_neither_reference();
        check_missing_function();
    } else {
        check_no_match();
        check_one_match();
        check_two_matches();
        check_many_matches();
        check_function_names();
        check_replace_literal();
        check_judge();
        check_report_json();
    }

    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
