// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <locale.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <baremetal/baremetal.h>

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static void make_temp(char *path, size_t capacity)
{
    snprintf(path, capacity, "/tmp/bm-results-XXXXXX");
    int fd = mkstemp(path);
    if (fd < 0) {
        fprintf(stderr, "cannot create a temporary file\n");
        exit(EXIT_FAILURE);
    }
    close(fd);
}

static size_t read_file(const char *path, char *buffer, size_t capacity)
{
    FILE *file = fopen(path, "r");
    if (file == NULL) {
        return 0;
    }
    size_t used = fread(buffer, 1, capacity - 1, file);
    buffer[used] = '\0';
    fclose(file);
    return used;
}

static void fill_machine(bm_device_info *info)
{
    memset(info, 0, sizeof *info);
    snprintf(info->chip, sizeof info->chip, "%s", "Q\"uo\\te\nline\t2\x01");
    snprintf(info->model, sizeof info->model, "M1");
    info->gpu_gen = 1;
    snprintf(info->gpu_variant, sizeof info->gpu_variant, "G");
    info->gpu_cores = 2;
    info->p_cores = 3;
    info->e_cores = 4;
    info->p_cache.l1i_bytes = 5;
    info->p_cache.l1d_bytes = 6;
    info->p_cache.l2_bytes = 7;
    info->e_cache.l1i_bytes = 8;
    info->e_cache.l1d_bytes = 9;
    info->e_cache.l2_bytes = 10;
    info->cache_line_bytes = 11;
    info->page_bytes = 12;
    info->memory_bytes = 13;
    info->gpu_working_set_bytes = 14;
    snprintf(info->macos_product_version, sizeof info->macos_product_version,
             "1.2");
    snprintf(info->macos_build, sizeof info->macos_build, "X");
}

// One sample past 2^53, which is where a double stops counting one by one, and
// a string holding the three characters a JSON writer has to escape first.
static void fill_result(bm_result *result)
{
    bm_result_init(result);
    CHECK(bm_result_set_name(result, "quote\" backslash\\ newline\n") == BM_OK);
    CHECK(bm_result_add_param(result, "count", "1") == BM_OK);
    CHECK(bm_samples_push(&result->samples, 9007199254740993ULL) == BM_OK);
    CHECK(bm_summary_compute(&result->samples, &result->summary) == BM_OK);
}

// The exact bytes, so the layout of a document cannot drift between releases
// and the integers past 2^53 stay exact where a double cannot count them.
static const char expected_document[] =
        "{\n"
        "  \"schema_version\": 1,\n"
        "  \"machine\": {\n"
        "    \"chip\": \"Q\\\"uo\\\\te\\nline\\t2\\u0001\",\n"
        "    \"model\": \"M1\",\n"
        "    \"gpu_gen\": 1,\n"
        "    \"gpu_variant\": \"G\",\n"
        "    \"gpu_cores\": 2,\n"
        "    \"p_cores\": 3,\n"
        "    \"e_cores\": 4,\n"
        "    \"cache_line_bytes\": 11,\n"
        "    \"page_bytes\": 12,\n"
        "    \"memory_bytes\": 13,\n"
        "    \"gpu_working_set_bytes\": 14,\n"
        "    \"cache\": {\n"
        "      \"p\": { \"l1i_bytes\": 5, \"l1d_bytes\": 6, \"l2_bytes\": 7 },\n"
        "      \"e\": { \"l1i_bytes\": 8, \"l1d_bytes\": 9, \"l2_bytes\": 10 }\n"
        "    },\n"
        "    \"os\": { \"product_version\": \"1.2\", \"build\": \"X\" }\n"
        "  },\n"
        "  \"results\": [\n"
        "    {\n"
        "      \"name\": \"quote\\\" backslash\\\\ newline\\n\",\n"
        "      \"parameters\": [\n"
        "        { \"key\": \"count\", \"value\": \"1\" }\n"
        "      ],\n"
        "      \"unit\": \"ns\",\n"
        "      \"summary\": {\n"
        "        \"n\": 1,\n"
        "        \"min\": 9007199254740993,\n"
        "        \"p5\": 9007199254740992,\n"
        "        \"median\": 9007199254740992,\n"
        "        \"p95\": 9007199254740992,\n"
        "        \"max\": 9007199254740993,\n"
        "        \"mad\": 0\n"
        "      },\n"
        "      \"rate\": null,\n"
        "      \"samples_ns\": [\n"
        "        9007199254740993\n"
        "      ],\n"
        "      \"clocks\": null,\n"
        "      \"timer\": null,\n"
        "      \"details\": null\n"
        "    }\n"
        "  ]\n"
        "}\n";

// A timer self-test as the code that measures one might attach it. The writer
// knows nothing of its fields; it only places the object this function writes.
struct fake_timer {
    double tick_ns;
    uint64_t reads;
};

static int fake_timer_frees;

static bm_status write_fake_timer(FILE *out, const void *ctx, int indent,
                                  int depth)
{
    const struct fake_timer *timer = ctx;
    int inner = indent * (depth + 1);
    int clock = indent * (depth + 2);

    if (fprintf(out,
                "{\n%*s\"cntfrq_hz\": 1000000000,\n"
                "%*s\"clocks\": {\n"
                "%*s\"cntvct_el0\": { \"tick_ns\": 1, \"min_delta_ns\": 17, "
                "\"read_cost_ns\": 8.75, \"reads\": %llu },\n"
                "%*s\"mach_absolute_time\": { \"tick_ns\": %.17g, "
                "\"min_delta_ns\": %.17g, \"read_cost_ns\": 4.75, "
                "\"reads\": %llu }\n"
                "%*s},\n"
                "%*s\"gpu\": { \"dispatches\": 1000, \"min_delta_ns\": 1417 }\n"
                "%*s}",
                inner, "", inner, "", clock, "",
                (unsigned long long)timer->reads, clock, "", timer->tick_ns,
                timer->tick_ns, (unsigned long long)timer->reads, inner, "",
                inner, "", indent * depth, "") < 0) {
        return BM_ERR_WRITE;
    }
    return BM_OK;
}

static void free_fake_timer(void *ctx)
{
    fake_timer_frees++;
    free(ctx);
}

static bm_status attach_fake_timer(bm_result *result)
{
    struct fake_timer *timer = malloc(sizeof *timer);
    if (timer == NULL) {
        return BM_ERR_MEMORY;
    }
    timer->tick_ns = 125.0 / 3.0;
    timer->reads = 100000;

    bm_attachment attachment = {"timer", write_fake_timer, timer,
                                free_fake_timer};
    bm_status status = bm_result_attach(result, &attachment);
    if (status != BM_OK) {
        free(timer);
    }
    return status;
}

// A benchmark's own fields, nested as it likes. The writer places the object
// without knowing its shape, as it does for the timer.
struct fake_details {
    int svl_bits;
    int p_units;
    int e_units;
};

static int fake_details_frees;

static bm_status write_fake_details(FILE *out, const void *ctx, int indent,
                                    int depth)
{
    const struct fake_details *details = ctx;
    int inner = indent * (depth + 1);

    if (fprintf(out,
                "{\n%*s\"svl_bits\": %d,\n"
                "%*s\"units\": { \"p\": %d, \"e\": %d }\n%*s}",
                inner, "", details->svl_bits, inner, "", details->p_units,
                details->e_units, indent * depth, "") < 0) {
        return BM_ERR_WRITE;
    }
    return BM_OK;
}

static void free_fake_details(void *ctx)
{
    fake_details_frees++;
    free(ctx);
}

static bm_status attach_fake_details(bm_result *result)
{
    struct fake_details *details = malloc(sizeof *details);
    if (details == NULL) {
        return BM_ERR_MEMORY;
    }
    details->svl_bits = 512;
    details->p_units = 10;
    details->e_units = 4;

    bm_attachment attachment = {"details", write_fake_details, details,
                                free_fake_details};
    bm_status status = bm_result_attach(result, &attachment);
    if (status != BM_OK) {
        free(details);
    }
    return status;
}

static const char expected_timer[] =
        "      \"timer\": {\n"
        "        \"cntfrq_hz\": 1000000000,\n"
        "        \"clocks\": {\n"
        "          \"cntvct_el0\": { \"tick_ns\": 1, \"min_delta_ns\": 17, "
        "\"read_cost_ns\": 8.75, \"reads\": 100000 },\n"
        "          \"mach_absolute_time\": { \"tick_ns\": 41.666666666666664, "
        "\"min_delta_ns\": 41.666666666666664, \"read_cost_ns\": 4.75, "
        "\"reads\": 100000 }\n"
        "        },\n"
        "        \"gpu\": { \"dispatches\": 1000, \"min_delta_ns\": 1417 }\n"
        "      },\n";

static const char expected_details[] =
        "      \"details\": {\n"
        "        \"svl_bits\": 512,\n"
        "        \"units\": { \"p\": 10, \"e\": 4 }\n"
        "      }\n";

// Copies source to buffer with the first line that starts with line replaced
// by replacement.
static void replace_line(char *buffer, size_t capacity, const char *source,
                         const char *line, const char *replacement)
{
    const char *start = strstr(source, line);
    const char *rest = strchr(start, '\n') + 1;
    snprintf(buffer, capacity, "%.*s%s%s", (int)(start - source), source,
             replacement, rest);
}

static void check_document(void)
{
    bm_device_info info;
    bm_result result;
    char path[64];
    char written[4096];

    fill_machine(&info);
    fill_result(&result);
    make_temp(path, sizeof path);

    FILE *out = fopen(path, "w");
    CHECK(out != NULL);
    if (out != NULL) {
        CHECK(bm_results_write_json(out, &info, &result, 1) == BM_OK);
        CHECK(fclose(out) == 0);
    }

    read_file(path, written, sizeof written);
    CHECK(strcmp(written, expected_document) == 0);
    if (strcmp(written, expected_document) != 0) {
        fprintf(stderr, "document:\n%s\n", written);
    }
    unlink(path);
    bm_result_free(&result);
}

static void check_attachment(void)
{
    bm_device_info info;
    bm_result result;
    char path[64];
    char written[4096];
    char expected[4096];

    fill_machine(&info);
    fill_result(&result);
    CHECK(attach_fake_timer(&result) == BM_OK);
    CHECK(result.attachment_count == 1);
    make_temp(path, sizeof path);

    FILE *out = fopen(path, "w");
    CHECK(out != NULL);
    if (out != NULL) {
        CHECK(bm_results_write_json(out, &info, &result, 1) == BM_OK);
        CHECK(fclose(out) == 0);
    }

    read_file(path, written, sizeof written);
    replace_line(expected, sizeof expected, expected_document,
                 "      \"timer\": null", expected_timer);
    CHECK(strcmp(written, expected) == 0);
    if (strcmp(written, expected) != 0) {
        fprintf(stderr, "document:\n%s\n", written);
    }
    unlink(path);

    fake_timer_frees = 0;
    bm_result_free(&result);
    CHECK(fake_timer_frees == 1);
    CHECK(result.attachment_count == 0);
}

// A details object is attached the same way and sits after the timer whatever
// order the two were attached in.
static void check_details(void)
{
    bm_device_info info;
    bm_result result;
    char path[64];
    char written[4096];
    char with_timer[4096];
    char expected[4096];

    fill_machine(&info);
    fill_result(&result);
    CHECK(attach_fake_details(&result) == BM_OK);
    CHECK(attach_fake_timer(&result) == BM_OK);
    CHECK(attach_fake_details(&result) == BM_ERR_ARG);
    CHECK(result.attachment_count == 2);
    make_temp(path, sizeof path);

    FILE *out = fopen(path, "w");
    CHECK(out != NULL);
    if (out != NULL) {
        CHECK(bm_results_write_json(out, &info, &result, 1) == BM_OK);
        CHECK(fclose(out) == 0);
    }

    read_file(path, written, sizeof written);
    replace_line(with_timer, sizeof with_timer, expected_document,
                 "      \"timer\": null", expected_timer);
    replace_line(expected, sizeof expected, with_timer,
                 "      \"details\": null", expected_details);
    CHECK(strcmp(written, expected) == 0);
    if (strcmp(written, expected) != 0) {
        fprintf(stderr, "document:\n%s\n", written);
    }
    unlink(path);

    fake_timer_frees = 0;
    fake_details_frees = 0;
    bm_result_free(&result);
    CHECK(fake_timer_frees == 1);
    CHECK(fake_details_frees == 1);
}

static bm_status write_nothing(FILE *out, const void *ctx, int indent,
                               int depth)
{
    (void)out;
    (void)ctx;
    (void)indent;
    (void)depth;
    return BM_ERR_WRITE;
}

// Only the keys the schema lists are accepted, each once, and the writer
// refuses a result whose attachments were filled in by hand around that rule.
static void check_attachment_rejections(void)
{
    bm_device_info info;
    bm_result result;
    int ctx = 0;

    fill_machine(&info);
    fill_result(&result);

    bm_attachment unknown = {"power", write_nothing, &ctx, NULL};
    CHECK(bm_result_attach(&result, &unknown) == BM_ERR_ARG);
    bm_attachment no_writer = {"timer", NULL, &ctx, NULL};
    CHECK(bm_result_attach(&result, &no_writer) == BM_ERR_ARG);
    bm_attachment no_key = {NULL, write_nothing, &ctx, NULL};
    CHECK(bm_result_attach(&result, &no_key) == BM_ERR_ARG);
    CHECK(bm_result_attach(&result, NULL) == BM_ERR_ARG);
    CHECK(result.attachment_count == 0);

    char key[8];
    snprintf(key, sizeof key, "clocks");
    bm_attachment clocks = {key, write_nothing, &ctx, NULL};
    CHECK(bm_result_attach(&result, &clocks) == BM_OK);
    snprintf(key, sizeof key, "xxxxxx");
    CHECK(strcmp(result.attachments[0].key, "clocks") == 0);
    snprintf(key, sizeof key, "clocks");
    CHECK(bm_result_attach(&result, &clocks) == BM_ERR_ARG);
    CHECK(result.attachment_count == 1);

    FILE *sink = fopen("/dev/null", "w");
    CHECK(sink != NULL);
    if (sink != NULL) {
        CHECK(bm_results_write_json(sink, &info, &result, 1) == BM_ERR_WRITE);
        fclose(sink);
    }

    result.attachments[1] = result.attachments[0];
    result.attachment_count = 2;
    CHECK(bm_results_write_json(stdout, &info, &result, 1) == BM_ERR_ARG);

    result.attachments[1].key = "power";
    CHECK(bm_results_write_json(stdout, &info, &result, 1) == BM_ERR_ARG);

    result.attachments[1].key = NULL;
    CHECK(bm_results_write_json(stdout, &info, &result, 1) == BM_ERR_ARG);

    result.attachment_count = 0;
    bm_result_free(&result);
}

// A rate block is derived from the nanosecond summary and leaves the summary
// alone. The expected numbers are what Python's 1e6 / (ns * 1e-9) / 1e9 gives
// for the summary of 1000, 2000 and 4000 ns, whose p5 is 1100 and p95 3800.
static void check_rate(void)
{
    bm_device_info info;
    bm_result result;
    char unit[8];
    char path[64];
    char written[4096];

    fill_machine(&info);
    bm_result_init(&result);
    CHECK(bm_result_set_name(&result, "copy") == BM_OK);
    CHECK(bm_samples_push(&result.samples, 2000) == BM_OK);
    CHECK(bm_samples_push(&result.samples, 4000) == BM_OK);
    CHECK(bm_samples_push(&result.samples, 1000) == BM_OK);
    CHECK(bm_summary_compute(&result.samples, &result.summary) == BM_OK);
    snprintf(unit, sizeof unit, "GB/s");
    bm_rate rate = {unit, 1e6, 1e9};
    CHECK(bm_result_set_rate(&result, &rate) == BM_OK);
    snprintf(unit, sizeof unit, "XXXX");
    CHECK(bm_rate_from_ns(&result.rate, 2000.0) == 1e6 / (2000.0 * 1e-9) / 1e9);
    make_temp(path, sizeof path);

    FILE *out = fopen(path, "w");
    CHECK(out != NULL);
    if (out != NULL) {
        CHECK(bm_results_write_json(out, &info, &result, 1) == BM_OK);
        CHECK(fclose(out) == 0);
    }

    read_file(path, written, sizeof written);
    CHECK(strstr(written,
                 "      \"unit\": \"ns\",\n"
                 "      \"summary\": {\n"
                 "        \"n\": 3,\n"
                 "        \"min\": 1000,\n"
                 "        \"p5\": 1100,\n"
                 "        \"median\": 2000,\n"
                 "        \"p95\": 3800,\n"
                 "        \"max\": 4000,\n"
                 "        \"mad\": 1000\n"
                 "      },\n"
                 "      \"rate\": {\n"
                 "        \"unit\": \"GB/s\",\n"
                 "        \"work_per_sample\": 1000000,\n"
                 "        \"scale\": 1000000000,\n"
                 "        \"median\": 499.99999999999994,\n"
                 "        \"p5\": 263.15789473684208,\n"
                 "        \"p95\": 909.09090909090901,\n"
                 "        \"min\": 249.99999999999997,\n"
                 "        \"max\": 999.99999999999989\n"
                 "      },\n"
                 "      \"samples_ns\": [\n"
                 "        2000, 4000, 1000\n"
                 "      ],\n") != NULL);
    if (strstr(written, "\"rate\": {") == NULL) {
        fprintf(stderr, "document:\n%s\n", written);
    }
    unlink(path);

    bm_rate bad = {"GB/s", 0.0, 1e9};
    CHECK(bm_result_set_rate(&result, &bad) == BM_ERR_ARG);
    bad.work_per_sample = -1.0;
    CHECK(bm_result_set_rate(&result, &bad) == BM_ERR_ARG);
    bad.work_per_sample = NAN;
    CHECK(bm_result_set_rate(&result, &bad) == BM_ERR_NONFINITE);
    bad.work_per_sample = 1.0;
    bad.scale = INFINITY;
    CHECK(bm_result_set_rate(&result, &bad) == BM_ERR_NONFINITE);
    bad.scale = 1.0;
    bad.unit = "";
    CHECK(bm_result_set_rate(&result, &bad) == BM_ERR_ARG);
    bad.unit = NULL;
    CHECK(bm_result_set_rate(&result, &bad) == BM_ERR_ARG);
    CHECK(bm_result_set_rate(&result, NULL) == BM_ERR_ARG);
    CHECK(strcmp(result.rate.unit, "GB/s") == 0);
    CHECK(result.rate.work_per_sample == 1e6);

    // A time of 0 has no finite rate, so the document is refused.
    CHECK(bm_samples_push(&result.samples, 0) == BM_OK);
    CHECK(bm_summary_compute(&result.samples, &result.summary) == BM_OK);
    CHECK(bm_results_write_json(stdout, &info, &result, 1) == BM_ERR_NONFINITE);

    bm_result_free(&result);
    CHECK(result.rate.unit == NULL);
}

// Thirty-three samples fill two lines of sixteen and leave one value on a
// third, so the document shows both a full line's end and a short last line.
static void check_sample_lines(void)
{
    bm_device_info info;
    bm_result result;
    char path[64];
    char written[4096];

    fill_machine(&info);
    bm_result_init(&result);
    CHECK(bm_result_set_name(&result, "lines") == BM_OK);
    for (uint64_t value = 1; value <= 33; value++) {
        CHECK(bm_samples_push(&result.samples, value) == BM_OK);
    }
    CHECK(bm_summary_compute(&result.samples, &result.summary) == BM_OK);
    make_temp(path, sizeof path);

    FILE *out = fopen(path, "w");
    CHECK(out != NULL);
    if (out != NULL) {
        CHECK(bm_results_write_json(out, &info, &result, 1) == BM_OK);
        CHECK(fclose(out) == 0);
    }

    read_file(path, written, sizeof written);
    CHECK(strstr(written,
                 "      \"samples_ns\": [\n"
                 "        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, "
                 "16,\n"
                 "        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, "
                 "30, 31, 32,\n"
                 "        33\n"
                 "      ],\n") != NULL);
    unlink(path);
    bm_result_free(&result);
}

static void check_empty_results(void)
{
    bm_device_info info;
    char path[64];
    char written[4096];

    fill_machine(&info);
    make_temp(path, sizeof path);

    FILE *out = fopen(path, "w");
    CHECK(out != NULL);
    if (out != NULL) {
        CHECK(bm_results_write_json(out, &info, NULL, 0) == BM_OK);
        CHECK(fclose(out) == 0);
    }

    read_file(path, written, sizeof written);
    CHECK(strstr(written, "\n  \"results\": []\n}\n") != NULL);
    CHECK(written[0] == '{');
    unlink(path);
}

// Two parameters cover the separator and the closing bracket of the list, which
// a single one leaves out. The second is built in a buffer that is overwritten
// before the write, so the document shows the result kept its own copy.
static void check_two_parameters(void)
{
    bm_device_info info;
    bm_result result;
    char key[16];
    char value[16];
    char path[64];
    char written[4096];

    fill_machine(&info);
    fill_result(&result);
    snprintf(key, sizeof key, "policy");
    snprintf(value, sizeof value, "warmup=5");
    CHECK(bm_result_add_param(&result, key, value) == BM_OK);
    snprintf(key, sizeof key, "XXXXXX");
    snprintf(value, sizeof value, "XXXXXXXX");
    make_temp(path, sizeof path);

    FILE *out = fopen(path, "w");
    CHECK(out != NULL);
    if (out != NULL) {
        CHECK(bm_results_write_json(out, &info, &result, 1) == BM_OK);
        CHECK(fclose(out) == 0);
    }

    read_file(path, written, sizeof written);
    CHECK(strstr(written, "      \"parameters\": [\n"
                          "        { \"key\": \"count\", \"value\": \"1\" },\n"
                          "        { \"key\": \"policy\", \"value\": "
                          "\"warmup=5\" }\n"
                          "      ],\n") != NULL);
    unlink(path);
    bm_result_free(&result);
}

// Each sequence that is not well-formed UTF-8 becomes one U+FFFD, the way
// Python's "replace" handler decodes the same bytes, and well-formed sequences
// of every length pass through.
static void check_utf8(void)
{
    bm_device_info info;
    bm_result result;
    char path[64];
    char written[4096];

    fill_machine(&info);
    fill_result(&result);
    CHECK(bm_result_set_name(&result,
                             "A\xff" "B \xe2\x82x \xc3\xa9 \xed\xa0\x80 "
                             "\xf4\x90\x80\x80 \xc0\xaf \xf0\x9f\x98\x80 "
                             "\xe2\x82") == BM_OK);
    make_temp(path, sizeof path);

    FILE *out = fopen(path, "w");
    CHECK(out != NULL);
    if (out != NULL) {
        CHECK(bm_results_write_json(out, &info, &result, 1) == BM_OK);
        CHECK(fclose(out) == 0);
    }

    read_file(path, written, sizeof written);
    CHECK(strstr(written,
                 "\"name\": \"A\xef\xbf\xbd" "B \xef\xbf\xbdx \xc3\xa9 "
                 "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd "
                 "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd "
                 "\xef\xbf\xbd\xef\xbf\xbd \xf0\x9f\x98\x80 \xef\xbf\xbd\",\n") !=
          NULL);
    unlink(path);
    bm_result_free(&result);
}

// The exit status ctest reads as a skip.
#define EXIT_SKIP 77

// A host program can switch to a locale with a decimal comma; the document
// still needs a decimal point to be JSON. Returns EXIT_SKIP when this system
// has no decimal-comma locale to switch to.
static int check_locale(void)
{
    bm_device_info info;
    bm_result result;
    char path[64];
    char written[4096];

    if (setlocale(LC_ALL, "de_DE.UTF-8") == NULL) {
        fprintf(stderr, "de_DE.UTF-8 is not installed\n");
        return EXIT_SKIP;
    }
    fill_machine(&info);
    fill_result(&result);
    bm_samples_free(&result.samples);
    CHECK(bm_samples_push(&result.samples, 1) == BM_OK);
    CHECK(bm_samples_push(&result.samples, 2) == BM_OK);
    CHECK(bm_summary_compute(&result.samples, &result.summary) == BM_OK);
    make_temp(path, sizeof path);

    FILE *out = fopen(path, "w");
    CHECK(out != NULL);
    if (out != NULL) {
        CHECK(bm_results_write_json(out, &info, &result, 1) == BM_OK);
        CHECK(fclose(out) == 0);
    }
    setlocale(LC_ALL, "C");

    read_file(path, written, sizeof written);
    CHECK(strstr(written, "\"median\": 1.5,\n") != NULL);
    CHECK(strstr(written, "\"mad\": 0.5\n") != NULL);
    unlink(path);
    bm_result_free(&result);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

static void check_rejections(void)
{
    bm_device_info info;
    bm_result result;

    fill_machine(&info);
    fill_result(&result);

    CHECK(bm_results_write_json(NULL, &info, &result, 1) == BM_ERR_ARG);
    CHECK(bm_results_write_json(stdout, NULL, &result, 1) == BM_ERR_ARG);
    CHECK(bm_results_write_json(stdout, &info, NULL, 1) == BM_ERR_ARG);

    result.summary.median = NAN;
    CHECK(bm_results_write_json(stdout, &info, &result, 1) == BM_ERR_NONFINITE);

    result.summary.median = INFINITY;
    CHECK(bm_results_write_json(stdout, &info, &result, 1) == BM_ERR_NONFINITE);

    result.summary.median = 1.0;
    result.summary.mad = NAN;
    CHECK(bm_results_write_json(stdout, &info, &result, 1) == BM_ERR_NONFINITE);

    result.summary.mad = 0.0;
    result.summary.n = 2;
    CHECK(bm_results_write_json(stdout, &info, &result, 1) == BM_ERR_ARG);

    result.summary.n = 1;
    result.samples.count = 0;
    CHECK(bm_results_write_json(stdout, &info, &result, 1) == BM_ERR_EMPTY);
    result.samples.count = 1;

    char *name = result.name;
    result.name = NULL;
    CHECK(bm_results_write_json(stdout, &info, &result, 1) == BM_ERR_ARG);
    result.name = name;

    CHECK(bm_result_add_param(&result, "other", "2") == BM_OK);
    char *other = result.params[1].key;
    result.params[1].key = result.params[0].key;
    CHECK(bm_results_write_json(stdout, &info, &result, 1) == BM_ERR_ARG);
    result.params[1].key = other;

    bm_result_free(&result);
}

static void check_ownership(void)
{
    bm_result result;

    bm_result_init(&result);
    CHECK(bm_result_set_name(&result, "first") == BM_OK);
    CHECK(bm_result_set_name(&result, "second") == BM_OK);
    CHECK(strcmp(result.name, "second") == 0);
    CHECK(bm_result_set_name(&result, NULL) == BM_ERR_ARG);
    CHECK(bm_result_set_name(NULL, "x") == BM_ERR_ARG);

    for (int i = 0; i < 20; i++) {
        char key[16];
        snprintf(key, sizeof key, "k%d", i);
        CHECK(bm_result_add_param(&result, key, "v") == BM_OK);
    }
    CHECK(result.param_count == 20);
    CHECK(bm_result_add_param(&result, "k3", "again") == BM_ERR_ARG);
    CHECK(bm_result_add_param(&result, NULL, "v") == BM_ERR_ARG);
    CHECK(bm_result_add_param(&result, "k", NULL) == BM_ERR_ARG);
    CHECK(result.param_count == 20);
    CHECK(strcmp(result.params[19].key, "k19") == 0);

    CHECK(bm_samples_push(&result.samples, 1) == BM_OK);
    bm_result_free(&result);
    CHECK(result.name == NULL);
    CHECK(result.params == NULL);
    CHECK(result.param_count == 0);
    CHECK(result.samples.values == NULL);
    CHECK(result.samples.count == 0);

    bm_result_free(&result);
    bm_result_free(NULL);
}

// A file write leaves the old document in place when the new one cannot be
// produced, so a reader never sees half a document.
static void check_file(void)
{
    bm_device_info info;
    bm_result result;
    char path[64];
    struct stat st;

    fill_machine(&info);
    fill_result(&result);
    snprintf(path, sizeof path, "/tmp/bm-results-%d.json", (int)getpid());
    unlink(path);

    // A new file gets 0666 less the umask, which only an open with 0666 gives
    // under every mask.
    static const mode_t masks[] = {077, 022, 0};
    static const mode_t modes[] = {0600, 0644, 0666};
    mode_t mask = umask(0);
    for (size_t i = 0; i < sizeof masks / sizeof masks[0]; i++) {
        unlink(path);
        umask(masks[i]);
        CHECK(bm_results_write_json_file(path, &info, &result, 1) == BM_OK);
        CHECK(stat(path, &st) == 0);
        CHECK((st.st_mode & 0777) == modes[i]);
    }

    // Rewriting an existing file keeps its mode, whatever the umask.
    CHECK(chmod(path, 0600) == 0);
    umask(022);
    CHECK(bm_results_write_json_file(path, &info, &result, 1) == BM_OK);
    CHECK(stat(path, &st) == 0);
    CHECK((st.st_mode & 0777) == 0600);

    // A symbolic link is replaced by a new file, and its target is untouched.
    char target[64];
    snprintf(target, sizeof target, "%s.target", path);
    unlink(path);
    unlink(target);
    FILE *file = fopen(target, "w");
    CHECK(file != NULL);
    if (file != NULL) {
        fclose(file);
    }
    CHECK(chmod(target, 0600) == 0);
    CHECK(symlink(target, path) == 0);
    CHECK(bm_results_write_json_file(path, &info, &result, 1) == BM_OK);
    CHECK(lstat(path, &st) == 0);
    CHECK(S_ISREG(st.st_mode));
    CHECK((st.st_mode & 0777) == 0644);
    CHECK(stat(target, &st) == 0);
    CHECK(st.st_size == 0);
    unlink(target);
    umask(mask);

    result.summary.median = NAN;
    errno = 0;
    CHECK(bm_results_write_json_file(path, &info, &result, 1) ==
          BM_ERR_NONFINITE);
    CHECK(stat(path, &st) == 0);
    CHECK(st.st_size > 0);

    char written[4096];
    read_file(path, written, sizeof written);
    CHECK(strcmp(written, expected_document) == 0);
    unlink(path);

    errno = 0;
    CHECK(bm_results_write_json_file("/nonexistent/bm-results.json", &info,
                                     &result, 1) == BM_ERR_WRITE);
    CHECK(errno == ENOENT);
    CHECK(stat("/nonexistent/bm-results.json", &st) != 0);

    bm_result_free(&result);
}

// With --locale, runs only the locale check, which ctest registers apart so
// that a system without the locale skips it alone. With a path, writes the
// document check_details expects to that file and stops, so it can be checked
// against the schema outside this program.
int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--locale") == 0) {
        return check_locale();
    }
    if (argc == 2) {
        bm_device_info info;
        bm_result result;
        fill_machine(&info);
        fill_result(&result);
        CHECK(attach_fake_timer(&result) == BM_OK);
        CHECK(attach_fake_details(&result) == BM_OK);
        CHECK(bm_results_write_json_file(argv[1], &info, &result, 1) == BM_OK);
        bm_result_free(&result);
        return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    check_document();
    check_attachment();
    check_details();
    check_attachment_rejections();
    check_rate();
    check_sample_lines();
    check_empty_results();
    check_two_parameters();
    check_utf8();
    check_rejections();
    check_ownership();
    check_file();

    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
