// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include <baremetal/baremetal.h>
#include <baremetal/archive.h>
#include <baremetal/corpus.h>
#include <baremetal/isa.h>

#include "gpu_saxpy.h"

#ifndef BM_SOURCE_DIR
#define BM_SOURCE_DIR "."
#endif
#ifndef BM_BINARY
#define BM_BINARY "build/bm"
#endif

#define LISTING BM_SOURCE_DIR "/tests/kernels/saxpy.s"
#define HOST BM_SOURCE_DIR "/tests/kernels/saxpy_host.metal"
#define FIXTURE BM_SOURCE_DIR "/tests/fixtures/saxpy_host.archive"

// The host kernel's FMA sits after sr (4 bytes) and two loads (14 each), and
// names the uniform that holds a in bits 25 to 30, as `bm gpu disasm
// tests/kernels/saxpy_host.metal` lists it: unk1=0x221 of the catch-all row
// is u8. saxpy.s reads a from that same uniform.
#define HOST_FMA_OFFSET 0x20u
#define A_UNIFORM 8u

// saxpy.s with its ffma split into the multiply the compiler writes for
// `p = x[i] * a; out[i] = p + y[i]` (copied from its listing) and a named
// fadd, so the body is 4 bytes longer than the one it replaces.
static const char split_listing[] =
    "sr 160\n"
    "ld.wait r0, u1, r1 unk0=0x1 unk1=0x1\n"
    "ld.wait r2, u2, r1\n"
    "unk_090005000000 unk0=0x1 unk1=0x225 unk2=0x3080\n"
    "fadd r0, r2\n"
    "st r0, u0\n"
    "stop\n";

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static char *read_file(const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL || fseek(file, 0, SEEK_END) != 0) {
        if (file != NULL) {
            fclose(file);
        }
        return NULL;
    }
    long length = ftell(file);
    char *bytes = length >= 0 ? malloc((size_t)length + 1) : NULL;
    if (bytes != NULL &&
        (fseek(file, 0, SEEK_SET) != 0 ||
         fread(bytes, 1, (size_t)length, file) != (size_t)length)) {
        free(bytes);
        bytes = NULL;
    }
    fclose(file);
    if (bytes != NULL) {
        bytes[length] = '\0';
        *size = (size_t)length;
    }
    return bytes;
}

static unsigned char *assemble(const char *text, size_t length, size_t *size)
{
    unsigned char *bytes = NULL;
    size_t instructions = 0;
    bm_isa_asm_error error;
    if (bm_isa_assemble(text, length, &bytes, size, &instructions, &error) !=
        BM_OK) {
        fprintf(stderr, "line %zu: %s\n", error.line, error.message);
        return NULL;
    }
    return bytes;
}

// Assembles saxpy.s, lists the bytes in assembly syntax, assembles that
// listing and checks both byte strings are the same.
static unsigned char *check_round_trip(size_t *size)
{
    size_t length = 0;
    char *text = read_file(LISTING, &length);
    CHECK(text != NULL);
    if (text == NULL) {
        return NULL;
    }
    unsigned char *bytes = assemble(text, length, size);
    free(text);
    CHECK(bytes != NULL);
    if (bytes == NULL) {
        return NULL;
    }

    char *listing = NULL;
    size_t listing_length = 0;
    FILE *out = open_memstream(&listing, &listing_length);
    CHECK(out != NULL && bm_isa_disassemble(out, bytes, *size, 1) == BM_OK);
    if (out != NULL) {
        fclose(out);
    }
    size_t again_size = 0;
    unsigned char *again =
        listing != NULL ? assemble(listing, listing_length, &again_size) : NULL;
    CHECK(again != NULL && again_size == *size &&
          memcmp(again, bytes, *size) == 0);
    printf("saxpy.s bytes=%zu listed and assembled again: %s\n", *size,
           again != NULL && again_size == *size &&
                   memcmp(again, bytes, *size) == 0
               ? "identical"
               : "DIFFERENT");
    free(again);
    free(listing);
    return bytes;
}

// The host computes fma(a, x, -y), which differs from saxpy wherever y is not
// zero, so a run that matches the saxpy reference ran the spliced code. Its
// FMA reads a from u8, the uniform the listing names.
static void check_host(const bm_archive *host, const unsigned char *code,
                       size_t size)
{
    uint64_t at = 0;
    size_t program_size = 0;
    CHECK(bm_saxpy_find_program(host, &at, &program_size) == BM_OK);
    CHECK(program_size > HOST_FMA_OFFSET + 8);
    if (program_size <= HOST_FMA_OFFSET + 8) {
        return;
    }
    const bm_isa_field s1 = {"s1", 25, 6, BM_ISA_FIELD_UNIFORM, NULL};
    uint64_t host_a = bm_isa_field_value(host->bytes + at + HOST_FMA_OFFSET, &s1);
    uint64_t listing_a = bm_isa_field_value(code + HOST_FMA_OFFSET, &s1);
    CHECK(host_a == A_UNIFORM);
    CHECK(listing_a == A_UNIFORM);
    CHECK(size == program_size);
    printf("host fma at _agc.main+0x%x reads u%llu, saxpy.s reads u%llu\n",
           HOST_FMA_OFFSET, (unsigned long long)host_a,
           (unsigned long long)listing_a);
}

// Where the nested __TEXT,__text of the archive's __TEXT,__compute starts,
// counted from the start of the file.
static int text_start(bm_archive *archive, uint64_t *file_offset)
{
    bm_archive_section *compute =
        bm_archive_find_section(archive, "__TEXT", "__compute");
    bm_corpus_code code;
    if (compute == NULL ||
        bm_corpus_code_range(archive->bytes + compute->file_offset,
                             (size_t)compute->size, &code) != BM_OK) {
        return 0;
    }
    *file_offset = compute->file_offset + code.offset;
    return 1;
}

// Splices code over the fixture's _agc.main, writes the rebuilt archive, opens
// it again and checks the program holds code byte for byte, with the text
// before it, the constant program and its fill, unchanged.
static void check_splice(const char *label, const unsigned char *code,
                         size_t size)
{
    bm_archive host;
    CHECK(bm_archive_open(FIXTURE, &host) == BM_OK);
    uint64_t at = 0;
    size_t old_size = 0;
    CHECK(bm_saxpy_find_program(&host, &at, &old_size) == BM_OK);
    uint64_t text = 0;
    CHECK(text_start(&host, &text));
    size_t before = (size_t)(at - text);
    unsigned char *prefix = malloc(before);
    CHECK(prefix != NULL);
    if (prefix == NULL || text == 0) {
        free(prefix);
        bm_archive_close(&host);
        return;
    }
    memcpy(prefix, host.bytes + text, before);
    if (size == old_size) {
        check_host(&host, code, size);
    }

    bm_archive_rebuild *report = malloc(sizeof *report);
    CHECK(report != NULL);
    CHECK(report != NULL &&
          bm_saxpy_splice(&host, code, size, report) == BM_OK);
    char path[] = "/tmp/bm-saxpy-test-XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    if (fd >= 0) {
        close(fd);
    }
    CHECK(bm_archive_write(&host, path) == BM_OK);
    bm_archive_close(&host);

    bm_archive rebuilt;
    CHECK(bm_archive_open(path, &rebuilt) == BM_OK);
    uint64_t new_at = 0;
    size_t new_size = 0;
    CHECK(bm_saxpy_find_program(&rebuilt, &new_at, &new_size) == BM_OK);
    int same = new_size == size &&
               memcmp(rebuilt.bytes + new_at, code, size) == 0;
    CHECK(same);
    uint64_t new_text = 0;
    int prefix_kept = text_start(&rebuilt, &new_text) &&
                      new_at - new_text == before &&
                      memcmp(rebuilt.bytes + new_text, prefix, before) == 0;
    CHECK(prefix_kept);
    printf("%s: _agc.main %zu -> %zu bytes, code range %s the listing, "
           "%zu bytes before it %s\n",
           label, old_size, new_size, same ? "equals" : "DIFFERS FROM", before,
           prefix_kept ? "kept" : "CHANGED");
    bm_archive_close(&rebuilt);
    remove(path);
    free(report);
    free(prefix);
}

static uint32_t bits(float value)
{
    uint32_t word;
    memcpy(&word, &value, sizeof word);
    return word;
}

// The two references differ where the product rounds, and the special set
// visits every class in turn.
static void check_inputs(void)
{
    enum { N = 4096 };
    static float x[N];
    static float y[N];
    bm_saxpy_options options = {.n = N, .a = 2.5f};
    bm_saxpy_inputs(&options, N, x, y);
    uint32_t differ = 0;
    uint32_t subnormal = 0;
    for (uint32_t i = 0; i < N; i++) {
        float fused = bm_saxpy_reference_value(BM_SAXPY_REF_FUSED, 2.5f, x[i], y[i]);
        float separate =
            bm_saxpy_reference_value(BM_SAXPY_REF_SEPARATE, 2.5f, x[i], y[i]);
        differ += bits(fused) != bits(separate);
        subnormal += fpclassify(x[i] * 2.5f) == FP_SUBNORMAL ||
                     fpclassify(fused) == FP_SUBNORMAL ||
                     fpclassify(x[i]) != FP_NORMAL ||
                     fpclassify(y[i]) != FP_NORMAL;
        CHECK(bm_saxpy_class_of(&options, i) == BM_SAXPY_NORMAL);
    }
    CHECK(differ > 0);
    CHECK(subnormal == 0);

    options.special = 1;
    bm_saxpy_inputs(&options, N, x, y);
    uint32_t seen[BM_SAXPY_CLASS_COUNT] = {0};
    uint32_t subnormal_results = 0;
    for (uint32_t i = 0; i < N; i++) {
        bm_saxpy_class class_id = bm_saxpy_class_of(&options, i);
        seen[class_id]++;
        float fused = bm_saxpy_reference_value(BM_SAXPY_REF_FUSED, 2.5f, x[i], y[i]);
        if (class_id == BM_SAXPY_SUBNORMAL_RESULT) {
            subnormal_results += fpclassify(fused) == FP_SUBNORMAL;
        } else if (class_id == BM_SAXPY_NAN) {
            CHECK(isnan(x[i]) || isnan(y[i]));
        } else if (class_id == BM_SAXPY_INFINITY) {
            CHECK(isinf(x[i]) || isinf(y[i]));
        }
    }
    for (int c = 0; c < BM_SAXPY_CLASS_COUNT; c++) {
        CHECK(seen[c] > 0);
    }
    CHECK(subnormal_results > 0);
    printf("inputs: normal set has %u of %u elements where one rounding and "
           "two differ, no subnormal; special set %u subnormal results\n",
           differ, N, subnormal_results);
}

static int run_unit(void)
{
    size_t size = 0;
    unsigned char *code = check_round_trip(&size);
    if (code != NULL) {
        check_splice("saxpy.s", code, size);
    }
    size_t split_size = 0;
    unsigned char *split =
        assemble(split_listing, strlen(split_listing), &split_size);
    CHECK(split != NULL && split_size == size + 4);
    if (split != NULL) {
        check_splice("split fma", split, split_size);
    }
    check_inputs();
    free(code);
    free(split);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

// Runs the command at the size the plan names and fails on any mismatch.
static int run_hardware(void)
{
    const char *command =
        BM_BINARY " gpu saxpy --asm " LISTING " --host " HOST
                  " --n 16777216 --a 2.5";
    FILE *pipe = popen(command, "r");
    CHECK(pipe != NULL);
    if (pipe == NULL) {
        return EXIT_FAILURE;
    }
    char line[512] = "";
    char *got = fgets(line, sizeof line, pipe);
    int status = pclose(pipe);
    printf("%s", line);
    CHECK(got != NULL);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(strncmp(line, "saxpy source=asm n=16777216 a=2.5 mismatches=0 gpu_ms=",
                  strlen("saxpy source=asm n=16777216 a=2.5 mismatches=0 "
                         "gpu_ms=")) == 0);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        return run_hardware();
    }
    return run_unit();
}
