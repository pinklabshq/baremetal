// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/isa.h>

const char cmd_gpu_asm_summary[] = "assemble a listing into a body";

static void asm_usage(FILE *out)
{
    fprintf(out,
            "usage: bm gpu asm <file.s | -> -o <out.bin>\n\n"
            "Assembles a listing in the syntax 'bm gpu disasm --syntax asm'\n"
            "prints, one instruction per line, and writes its bytes. A ';'\n"
            "starts a comment. Registers are r<n> and uniforms u<n> with n in\n"
            "decimal, integers decimal or 0x hex, and a decimal never has a\n"
            "leading zero. Float literals are <value>f or their 32-bit bits\n"
            "in hex; a literal must equal one of the 64 compact values\n"
            "exactly. A value no confirm row covers (ld idx above r63) needs\n"
            "the listing's '?' mark. '.pad <bytes>' writes fill halfwords and\n"
            "'.raw 0x<hex>' writes one instruction's bytes verbatim. '.l'\n"
            "after a mnemonic picks its longest row. Prints the instruction\n"
            "count and the byte length. A line that does not assemble prints\n"
            "'<file>:<line>: <message>' and exits 2.\n");
}

static char *read_all(FILE *file, size_t *size)
{
    char *text = NULL;
    size_t capacity = 0;
    *size = 0;
    for (;;) {
        if (*size == capacity) {
            capacity = capacity ? 2 * capacity : 65536;
            char *grown = realloc(text, capacity);
            if (grown == NULL) {
                free(text);
                return NULL;
            }
            text = grown;
        }
        size_t got = fread(text + *size, 1, capacity - *size, file);
        *size += got;
        if (got == 0) {
            break;
        }
    }
    if (ferror(file)) {
        free(text);
        return NULL;
    }
    return text;
}

int cmd_gpu_asm(int argc, char **argv)
{
    const char *input = NULL;
    const char *output = NULL;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            asm_usage(stdout);
            return EXIT_SUCCESS;
        } else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            output = argv[++i];
        } else if ((argv[i][0] != '-' || strcmp(argv[i], "-") == 0) &&
                   input == NULL) {
            input = argv[i];
        } else {
            fprintf(stderr, "bm: gpu asm: unexpected argument '%s'\n", argv[i]);
            asm_usage(stderr);
            return 2;
        }
    }
    if (input == NULL || output == NULL) {
        asm_usage(stderr);
        return 2;
    }
    int from_stdin = strcmp(input, "-") == 0;
    FILE *file = from_stdin ? stdin : fopen(input, "rb");
    if (file == NULL) {
        fprintf(stderr, "bm: gpu asm: %s: %s\n", input, strerror(errno));
        return EXIT_FAILURE;
    }
    size_t length = 0;
    char *text = read_all(file, &length);
    if (!from_stdin) {
        fclose(file);
    }
    if (text == NULL) {
        fprintf(stderr, "bm: gpu asm: cannot read %s\n", input);
        return EXIT_FAILURE;
    }
    unsigned char *bytes = NULL;
    size_t size = 0;
    size_t instructions = 0;
    bm_isa_asm_error error;
    bm_status status =
        bm_isa_assemble(text, length, &bytes, &size, &instructions, &error);
    free(text);
    if (status != BM_OK) {
        fprintf(stderr, "%s:%zu: %s\n", from_stdin ? "<stdin>" : input,
                error.line, error.message);
        return 2;
    }
    FILE *out = fopen(output, "wb");
    int written = out != NULL && fwrite(bytes, 1, size, out) == size;
    if (out != NULL && fclose(out) != 0) {
        written = 0;
    }
    free(bytes);
    if (!written) {
        fprintf(stderr, "bm: gpu asm: cannot write %s\n", output);
        return EXIT_FAILURE;
    }
    printf("asm instructions=%zu bytes=%zu\n", instructions, size);
    return EXIT_SUCCESS;
}
