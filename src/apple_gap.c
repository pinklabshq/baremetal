// SPDX-License-Identifier: Apache-2.0
#include "apple_gap.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

const char bm_apple_kernel_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void add_one(device const float *a [[buffer(0)]],\n"
    "                    device const float *b [[buffer(1)]],\n"
    "                    device float *c [[buffer(2)]],\n"
    "                    uint i [[thread_position_in_grid]])\n"
    "{\n"
    "    c[i] = a[i] + b[i];\n"
    "}\n"
    "#define STEP(T) \\\n"
    "    v0 = fma(v0, m, k); v1 = fma(v1, m, k); v2 = fma(v2, m, k); \\\n"
    "    v3 = fma(v3, m, k); v4 = fma(v4, m, k); v5 = fma(v5, m, k); \\\n"
    "    v6 = fma(v6, m, k); v7 = fma(v7, m, k); v8 = fma(v8, m, k); \\\n"
    "    v9 = fma(v9, m, k); va = fma(va, m, k); vb = fma(vb, m, k); \\\n"
    "    vc = fma(vc, m, k); vd = fma(vd, m, k); ve = fma(ve, m, k); \\\n"
    "    vf = fma(vf, m, k);\n"
    "#define PEAK(NAME, T) \\\n"
    "kernel void NAME(device float *out [[buffer(0)]], \\\n"
    "                 constant uint &trips [[buffer(1)]], \\\n"
    "                 constant float2 &mk [[buffer(2)]], \\\n"
    "                 uint i [[thread_position_in_grid]]) \\\n"
    "{ \\\n"
    "    T m = T(mk.x), k = T(mk.y); \\\n"
    "    T s = T(float(i & 255u) * 0x1p-8f); \\\n"
    "    T v0 = s, v1 = s * T(0.5), v2 = s * T(0.25), v3 = s * T(0.125); \\\n"
    "    T v4 = -s, v5 = -v1, v6 = -v2, v7 = -v3; \\\n"
    "    T v8 = s + T(1), v9 = v1 + T(1), va = v2 + T(1), vb = v3 + T(1); \\\n"
    "    T vc = v4 + T(2), vd = v5 + T(2), ve = v6 + T(2), vf = v7 + T(2); \\\n"
    "    for (uint t = 0; t < trips; t++) { \\\n"
    "        STEP(T) STEP(T) STEP(T) STEP(T) \\\n"
    "    } \\\n"
    "    T sum = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7)) + \\\n"
    "            ((v8 + v9) + (va + vb)) + ((vc + vd) + (ve + vf)); \\\n"
    "    out[i] = float(sum); \\\n"
    "}\n"
    "PEAK(peak_f32, float)\n"
    "PEAK(peak_f16, half)\n";

static uint32_t xorshift32(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

bm_status bm_apple_parse_size(const char *text, uint64_t dims[3], int *count)
{
    if (text == NULL || dims == NULL || count == NULL) {
        return BM_ERR_ARG;
    }
    int found = 0;
    const char *p = text;
    for (;;) {
        if (found == 3 || *p < '1' || *p > '9') {
            return BM_ERR_FORMAT;
        }
        char *end = NULL;
        errno = 0;
        unsigned long long value = strtoull(p, &end, 10);
        if (errno != 0 || value > (1ull << 31)) {
            return BM_ERR_FORMAT;
        }
        dims[found++] = value;
        if (*end == '\0') {
            break;
        }
        if (*end != 'x') {
            return BM_ERR_FORMAT;
        }
        p = end + 1;
    }
    *count = found;
    return BM_OK;
}

double bm_apple_ideal_ns(double bytes, double gbs, double flops, double tflops)
{
    double memory = bytes > 0 && gbs > 0 ? bytes / gbs : 0.0;
    double compute = flops > 0 && tflops > 0 ? flops / (tflops * 1e3) : 0.0;
    return memory > compute ? memory : compute;
}

bm_status bm_apple_case_work(const char *name, const uint64_t dims[3],
                             int count, bm_apple_work *out)
{
    if (name == NULL || dims == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    int gemm = strncmp(name, "gemm.", 5) == 0 || strcmp(name, "cpu.sgemm") == 0;
    int gemv = strcmp(name, "gemv") == 0;
    if (count != (gemm ? 3 : gemv ? 2 : 1)) {
        return BM_ERR_FORMAT;
    }
    double n = (double)dims[0];
    bm_apple_work work = {0, 0, 0};
    if (gemm) {
        double m = (double)dims[0];
        double cols = (double)dims[1];
        double k = (double)dims[2];
        size_t length = strlen(name);
        double element = length > 4 && strcmp(name + length - 4, ".f16") == 0
                             ? 2.0
                             : 4.0;
        work.bytes = element * (m * k + k * cols + m * cols);
        work.flops = 2.0 * m * cols * k;
    } else if (gemv) {
        double rows = (double)dims[0];
        double cols = (double)dims[1];
        work.bytes = 4.0 * (rows * cols + cols + rows);
        work.flops = 2.0 * rows * cols;
    } else if (strncmp(name, "peak.", 5) == 0) {
        work.flops = 2.0 * n * BM_APPLE_PEAK_TRIPS * BM_APPLE_PEAK_FMAS_PER_TRIP;
    } else if (strncmp(name, "launch.", 7) == 0) {
        work.ops = n;
    } else if (strcmp(name, "add") == 0 || strcmp(name, "cpu.vadd") == 0) {
        work.bytes = 12.0 * n;
        work.flops = n;
    } else if (strcmp(name, "fma") == 0 || strcmp(name, "cpu.saxpy") == 0) {
        work.bytes = 12.0 * n;
        work.flops = 2.0 * n;
    } else if (strcmp(name, "sum") == 0) {
        work.bytes = 4.0 * n;
        work.flops = n;
    } else if (strcmp(name, "fused") == 0) {
        work.bytes = 8.0 * n;
        work.flops = 3.0 * n;
    } else if (strcmp(name, "cpu.sdot") == 0) {
        work.bytes = 8.0 * n;
        work.flops = 2.0 * n;
    } else {
        return BM_ERR_FORMAT;
    }
    *out = work;
    return BM_OK;
}

double bm_apple_per_call_ns(double sample_ns, uint32_t calls)
{
    return sample_ns / (calls > 0 ? (double)calls : 1.0);
}

bm_status bm_apple_gap_compute(double median_ns, double ideal_ns,
                               bm_apple_gap *out)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(median_ns) || !isfinite(ideal_ns) || median_ns <= 0 ||
        ideal_ns <= 0) {
        return BM_ERR_RANGE;
    }
    out->ideal_ns = ideal_ns;
    out->fraction = ideal_ns / median_ns;
    out->saved_ns = median_ns - ideal_ns;
    return BM_OK;
}

void bm_apple_fill(float *x, size_t n, uint32_t seed)
{
    uint32_t state = seed != 0 ? seed : 1;
    for (size_t i = 0; i < n; i++) {
        int k = (int)(xorshift32(&state) >> 21) - 1024;
        x[i] = (float)k / 1024.0f;
    }
}

uint64_t bm_apple_fill_sparse(float *x, size_t n, float one,
                              uint64_t max_ones, uint32_t seed)
{
    uint32_t state = seed != 0 ? seed : 1;
    uint64_t ones = 0;
    for (size_t i = 0; i < n; i++) {
        int last = i + 1 == n;
        int draw = (xorshift32(&state) >> 28) == 0;
        int set = i == 0 || last || (draw && ones + 2 <= max_ones);
        x[i] = set ? one : 0.0f;
        ones += (uint64_t)set;
    }
    return ones;
}

uint64_t bm_apple_count_differ(const uint32_t *got, const uint32_t *want,
                               size_t n)
{
    uint64_t differ = 0;
    for (size_t i = 0; i < n; i++) {
        differ += got[i] != want[i];
    }
    return differ;
}

static uint32_t bits_of(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    return bits;
}

void bm_apple_check_axpy(float a, const float *x, const float *y,
                         const float *out, size_t n,
                         bm_apple_axpy_check *check)
{
    memset(check, 0, sizeof *check);
    for (size_t i = 0; i < n; i++) {
        volatile float product = a * x[i];
        float separate = product + y[i];
        float fused = fmaf(a, x[i], y[i]);
        uint32_t got = bits_of(out[i]);
        int is_fused = got == bits_of(fused);
        int is_separate = got == bits_of(separate);
        check->fused += (uint64_t)is_fused;
        check->separate += (uint64_t)is_separate;
        check->mismatches += (uint64_t)(!is_fused && !is_separate);
    }
}

void bm_apple_check_dot(const float *a, size_t a_stride, const float *b,
                        size_t b_stride, size_t k, float got, double u_acc,
                        double u_out, bm_apple_float_check *check)
{
    double reference = 0.0;
    double magnitude = 0.0;
    for (size_t i = 0; i < k; i++) {
        double term = (double)a[i * a_stride] *
                      (b != NULL ? (double)b[i * b_stride] : 1.0);
        reference += term;
        magnitude += fabs(term);
    }
    check->reference = reference;
    check->tolerance = (double)k * u_acc * magnitude + u_out * fabs(reference);
    check->error = fabs((double)got - reference);
    check->pass = isfinite(got) && check->error <= check->tolerance;
}

void bm_apple_check_dot_exact(const float *a, size_t a_stride, const float *b,
                              size_t b_stride, size_t k, float got,
                              bm_apple_float_check *check)
{
    double reference = 0.0;
    double magnitude = 0.0;
    int integers = 1;
    for (size_t i = 0; i < k; i++) {
        double term = (double)a[i * a_stride] *
                      (b != NULL ? (double)b[i * b_stride] : 1.0);
        integers &= term == floor(term);
        reference += term;
        magnitude += fabs(term);
    }
    check->reference = reference;
    check->tolerance = 0.0;
    check->error = fabs((double)got - reference);
    check->pass = integers && magnitude <= 16777216.0 &&
                  (double)got == reference;
}

void bm_apple_sample_indices(uint64_t m, uint64_t n, uint32_t seed,
                             uint64_t *index, size_t count)
{
    const uint64_t corners[4] = {0, n - 1, (m - 1) * n, m * n - 1};
    uint32_t state = seed != 0 ? seed : 1;
    for (size_t e = 0; e < count; e++) {
        if (e < 4) {
            index[e] = corners[e];
            continue;
        }
        uint64_t draw = ((uint64_t)xorshift32(&state) << 32) |
                        xorshift32(&state);
        index[e] = draw % (m * n);
    }
}
