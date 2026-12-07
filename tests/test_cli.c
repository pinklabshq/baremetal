// SPDX-License-Identifier: Apache-2.0
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include <baremetal/baremetal.h>

#ifndef BM_BINARY
#define BM_BINARY "bm"
#endif

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static void make_temp(char *path, size_t capacity, const char *tag)
{
    snprintf(path, capacity, "/tmp/bm-cli-%s-XXXXXX", tag);
    int fd = mkstemp(path);
    if (fd < 0) {
        fprintf(stderr, "cannot create a temporary file for %s\n", tag);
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

// Runs command through the shell and returns its exit status, keeping its
// standard output in out when out is not NULL.
static int run_command(const char *command, char *out, size_t capacity)
{
    FILE *pipe = popen(command, "r");
    if (pipe == NULL) {
        return -1;
    }

    size_t used = 0;
    int ch;
    while ((ch = fgetc(pipe)) != EOF) {
        if (out != NULL && used + 1 < capacity) {
            out[used++] = (char)ch;
        }
    }
    if (out != NULL) {
        out[used] = '\0';
    }

    int status = pclose(pipe);
    if (status == -1 || !WIFEXITED(status)) {
        return -1;
    }
    return WEXITSTATUS(status);
}

static void fill_info(bm_device_info *info)
{
    static const char chip[] = "Q\"uo\\te\nline\t2\x01";

    memset(info, 0, sizeof *info);
    snprintf(info->chip, sizeof info->chip, "%s", chip);
    snprintf(info->model, sizeof info->model, "Mac16,7");
    info->gpu_gen = 16;
    snprintf(info->gpu_variant, sizeof info->gpu_variant, "S");
    info->gpu_cores = 20;
    info->p_cores = 10;
    info->e_cores = 4;
    info->p_cache.l1i_bytes = 196608;
    info->p_cache.l1d_bytes = 131072;
    info->p_cache.l2_bytes = 16777216;
    info->e_cache.l1i_bytes = 131072;
    info->e_cache.l1d_bytes = 65536;
    info->e_cache.l2_bytes = 4194304;
    info->cache_line_bytes = 128;
    info->page_bytes = 16384;
    info->memory_bytes = 25769803776;
    info->gpu_working_set_bytes = 19069665280;
    snprintf(info->macos_product_version, sizeof info->macos_product_version,
             "27.2");
    snprintf(info->macos_build, sizeof info->macos_build, "26B123");
}

// The writer leaves the closing brace at depth * indent spaces and writes no
// newline, so the same object can be a value inside a larger document.
static void check_writer(void)
{
    static const char chip[] = "Q\"uo\\te\nline\t2\x01";
    static const char flat_line[] =
        "  \"chip\": \"Q\\\"uo\\\\te\\nline\\t2\\u0001\",\n";
    static const char document[] = "{\n"
        "  \"machine\": {\n"
        "    \"chip\": \"Q\\\"uo\\\\te\\nline\\t2\\u0001\",\n"
        "    \"model\": \"Mac16,7\",\n"
        "    \"gpu_gen\": 16,\n"
        "    \"gpu_variant\": \"S\",\n"
        "    \"gpu_cores\": 20,\n"
        "    \"p_cores\": 10,\n"
        "    \"e_cores\": 4,\n"
        "    \"cache_line_bytes\": 128,\n"
        "    \"page_bytes\": 16384,\n"
        "    \"memory_bytes\": 25769803776,\n"
        "    \"gpu_working_set_bytes\": 19069665280,\n"
        "    \"cache\": {\n"
        "      \"p\": { \"l1i_bytes\": 196608, \"l1d_bytes\": 131072, "
        "\"l2_bytes\": 16777216 },\n"
        "      \"e\": { \"l1i_bytes\": 131072, \"l1d_bytes\": 65536, "
        "\"l2_bytes\": 4194304 }\n"
        "    },\n"
        "    \"os\": { \"product_version\": \"27.2\", \"build\": \"26B123\" }\n"
        "  },\n"
        "  \"results\": []\n"
        "}\n";

    bm_device_info info;
    fill_info(&info);

    char flat[1024];
    char nested[4096];
    char raw[256];
    char written[4096];
    char command[512];

    make_temp(flat, sizeof flat, "flat");
    make_temp(nested, sizeof nested, "nested");
    make_temp(raw, sizeof raw, "chip");

    CHECK(bm_device_info_write_json(NULL, &info, 2, 0) == BM_ERR_ARG);
    CHECK(bm_device_info_write_json(stdout, NULL, 2, 0) == BM_ERR_ARG);

    FILE *out = fopen(flat, "w");
    CHECK(out != NULL);
    if (out != NULL) {
        CHECK(bm_device_info_write_json(out, &info, 2, 0) == BM_OK);
        CHECK(fclose(out) == 0);
    }

    size_t flat_used = read_file(flat, written, sizeof written);
    CHECK(flat_used > 0);
    CHECK(strstr(written, flat_line) != NULL);
    CHECK(flat_used > 0 && written[flat_used - 1] == '}');

    out = fopen(nested, "w");
    CHECK(out != NULL);
    if (out != NULL) {
        CHECK(fputs("{\n  \"machine\": ", out) >= 0);
        CHECK(bm_device_info_write_json(out, &info, 2, 1) == BM_OK);
        CHECK(fputs(",\n  \"results\": []\n}\n", out) >= 0);
        CHECK(fclose(out) == 0);
    }

    read_file(nested, written, sizeof written);
    CHECK(strcmp(written, document) == 0);
    if (strcmp(written, document) != 0) {
        fprintf(stderr, "nested document:\n%s\n", written);
    }

    FILE *plain = fopen(raw, "w");
    CHECK(plain != NULL);
    if (plain != NULL) {
        fputs(chip, plain);
        CHECK(fclose(plain) == 0);
    }

    snprintf(command, sizeof command,
             "python3 -c 'import json,sys;"
             "d=json.load(open(sys.argv[1]));"
             "e=open(sys.argv[2],\"rb\").read();"
             "sys.exit(0 if d[\"machine\"][\"chip\"].encode()==e else 1)' "
             "'%s' '%s' 2>/dev/null",
             nested, raw);
    CHECK(run_command(command, NULL, 0) == 0);

    unlink(flat);
    unlink(nested);
    unlink(raw);
}

static void check_info(void)
{
    char output[4096];
    char path[64];
    char command[512];

    snprintf(command, sizeof command, "\"%s\" info 2>/dev/null", BM_BINARY);
    CHECK(run_command(command, output, sizeof output) == 0);
    CHECK(output[0] == '{');

    make_temp(path, sizeof path, "stdout");
    FILE *file = fopen(path, "w");
    CHECK(file != NULL);
    if (file != NULL) {
        fputs(output, file);
        fclose(file);
    }

    snprintf(command, sizeof command,
             "python3 -m json.tool <'%s' >/dev/null 2>&1", path);
    CHECK(run_command(command, NULL, 0) == 0);

    unlink(path);
}

static void check_exit_codes(void)
{
    char output[4096];
    char errors[512];
    char path[64];
    char path_err[64];
    char command[512];

    make_temp(path, sizeof path, "empty");
    snprintf(command, sizeof command, "\"%s\" >'%s' 2>/dev/null", BM_BINARY,
             path);
    CHECK(run_command(command, output, sizeof output) == 2);
    CHECK(read_file(path, output, sizeof output) == 0);
    unlink(path);

    make_temp(path, sizeof path, "unknown-out");
    make_temp(path_err, sizeof path_err, "unknown-err");
    snprintf(command, sizeof command, "\"%s\" nosuchcommand >'%s' 2>'%s'",
             BM_BINARY, path, path_err);
    CHECK(run_command(command, NULL, 0) == 2);
    CHECK(read_file(path, output, sizeof output) == 0);
    read_file(path_err, errors, sizeof errors);
    CHECK(strstr(errors, "bm: unknown command 'nosuchcommand'") != NULL);
    unlink(path);
    unlink(path_err);

    make_temp(path, sizeof path, "bogus");
    snprintf(command, sizeof command,
             "\"%s\" info --bogus >/dev/null 2>'%s'", BM_BINARY, path);
    CHECK(run_command(command, NULL, 0) == 2);
    read_file(path, output, sizeof output);
    CHECK(strstr(output, "bm: info: unknown option '--bogus'") != NULL);
    unlink(path);

    snprintf(command, sizeof command, "\"%s\" info --json-out x >/dev/null 2>&1",
             BM_BINARY);
    CHECK(run_command(command, NULL, 0) == 2);
}

int main(void)
{
    check_writer();
    check_info();
    check_exit_codes();

    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
