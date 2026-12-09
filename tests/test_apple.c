// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

#include "apple_gap.h"

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static int close_to(double got, double want)
{
    return fabs(got - want) <= 1e-9 * fabs(want);
}

static void test_parse_size(void)
{
    uint64_t dims[3] = {0, 0, 0};
    int count = 0;
    CHECK(bm_apple_parse_size("4096", dims, &count) == BM_OK);
    CHECK(count == 1 && dims[0] == 4096);
    CHECK(bm_apple_parse_size("1x4096x17", dims, &count) == BM_OK);
    CHECK(count == 3 && dims[0] == 1 && dims[1] == 4096 && dims[2] == 17);
    CHECK(bm_apple_parse_size("256x8", dims, &count) == BM_OK);
    CHECK(count == 2 && dims[0] == 256 && dims[1] == 8);
    CHECK(bm_apple_parse_size("2147483648", dims, &count) == BM_OK);
    const char *bad[] = {"",      "0",       "01",         "4x",
                         "x4",    "1x2x3x4", "2147483649", "-1",
                         "1 2",   "4X4",     "+4",         "4x0x4"};
    for (size_t b = 0; b < sizeof bad / sizeof bad[0]; b++) {
        CHECK(bm_apple_parse_size(bad[b], dims, &count) == BM_ERR_FORMAT);
    }
    CHECK(bm_apple_parse_size(NULL, dims, &count) == BM_ERR_ARG);
}

static void test_ceilings(void)
{
    // 12 bytes per element of 16,777,216 elements at 247 GB/s.
    double bytes = 12.0 * 16777216.0;
    CHECK(close_to(bm_apple_ideal_ns(bytes, 247.0, 0, 0), bytes / 247.0));
    // A 4096 cube in float32: 2 * 4096^3 flops at 8 TFLOPS is 17.18 ms,
    // far longer than its 201 MB at 247 GB/s, 0.81 ms.
    double flops = 2.0 * 4096.0 * 4096.0 * 4096.0;
    double gemm_bytes = 3.0 * 4.0 * 4096.0 * 4096.0;
    CHECK(close_to(bm_apple_ideal_ns(gemm_bytes, 247.0, flops, 8.0),
                   flops / 8e3));
    // M = 1 turns the same K and N into a bandwidth-bound product.
    double gemv_flops = 2.0 * 4096.0 * 4096.0;
    double gemv_bytes = 4.0 * (4096.0 + 4096.0 * 4096.0 + 4096.0);
    CHECK(close_to(bm_apple_ideal_ns(gemv_bytes, 247.0, gemv_flops, 8.0),
                   gemv_bytes / 247.0));
    CHECK(bm_apple_ideal_ns(0, 247.0, 0, 8.0) == 0.0);
    CHECK(bm_apple_ideal_ns(100.0, 0, 100.0, 0) == 0.0);

    bm_apple_gap gap;
    CHECK(bm_apple_gap_compute(200.0, 50.0, &gap) == BM_OK);
    CHECK(gap.ideal_ns == 50.0 && gap.fraction == 0.25 &&
          gap.saved_ns == 150.0);
    // A median under the ideal passes the ceiling: fraction above 1 and a
    // negative saving, reported rather than clamped.
    CHECK(bm_apple_gap_compute(40.0, 50.0, &gap) == BM_OK);
    CHECK(gap.fraction == 1.25 && gap.saved_ns == -10.0);
    bm_apple_gap untouched = {1, 2, 3};
    gap = untouched;
    CHECK(bm_apple_gap_compute(0.0, 50.0, &gap) == BM_ERR_RANGE);
    CHECK(bm_apple_gap_compute(100.0, 0.0, &gap) == BM_ERR_RANGE);
    CHECK(bm_apple_gap_compute(NAN, 1.0, &gap) == BM_ERR_RANGE);
    CHECK(bm_apple_gap_compute(1.0, INFINITY, &gap) == BM_ERR_RANGE);
    CHECK(gap.ideal_ns == 1 && gap.fraction == 2 && gap.saved_ns == 3);
    CHECK(bm_apple_gap_compute(1.0, 1.0, NULL) == BM_ERR_ARG);
}

static void test_fill(void)
{
    enum { N = 4096 };
    static float x[N];
    static float again[N];
    bm_apple_fill(x, N, 7);
    bm_apple_fill(again, N, 7);
    CHECK(memcmp(x, again, sizeof x) == 0);
    int negative = 0;
    for (int i = 0; i < N; i++) {
        float scaled = x[i] * 1024.0f;
        CHECK(x[i] >= -1.0f && x[i] < 1.0f);
        CHECK(scaled == floorf(scaled));
        CHECK((float)(_Float16)x[i] == x[i]);
        negative += x[i] < 0;
    }
    CHECK(negative > N / 4 && negative < 3 * N / 4);
}

static void test_exact_checks(void)
{
    uint32_t want[4] = {1, 2, 3, 0x7fc00000u};
    uint32_t got[4] = {1, 2, 3, 0x7fc00000u};
    CHECK(bm_apple_count_differ(got, want, 4) == 0);
    got[1] = 0x80000000u;
    got[3] = 0x7fc00001u;
    CHECK(bm_apple_count_differ(got, want, 4) == 2);

    // 0.1f * x + y rounds differently fused and separately for some inputs:
    // find three, then make one output each way and one neither way.
    enum { N = 3 };
    float a = 0.1f;
    float x[N];
    float y[N];
    float out[N];
    int found = 0;
    for (int k = 1; found < N && k < 100000; k++) {
        float xi = 1.0f + (float)k * 0x1p-20f;
        float yi = -0.1f - (float)k * 0x1p-23f;
        volatile float product = a * xi;
        if (fmaf(a, xi, yi) != product + yi) {
            x[found] = xi;
            y[found] = yi;
            found++;
        }
    }
    CHECK(found == N);
    volatile float p0 = a * x[1];
    out[0] = fmaf(a, x[0], y[0]);
    out[1] = p0 + y[1];
    out[2] = nextafterf(fmaf(a, x[2], y[2]), INFINITY);
    volatile float p2 = a * x[2];
    if (out[2] == p2 + y[2]) {
        out[2] = nextafterf(out[2], INFINITY);
    }
    bm_apple_axpy_check axpy;
    bm_apple_check_axpy(a, x, y, out, N, &axpy);
    CHECK(axpy.fused == 1 && axpy.separate == 1 && axpy.mismatches == 1);
    // A zero, of either sign, where 0.5 * 1 + 1 belongs is a mismatch.
    float one = 1.0f;
    float zeros[2] = {0.0f, -0.0f};
    bm_apple_check_axpy(0.5f, &one, &one, &zeros[0], 1, &axpy);
    CHECK(axpy.mismatches == 1);
    bm_apple_check_axpy(0.5f, &one, &one, &zeros[1], 1, &axpy);
    CHECK(axpy.mismatches == 1);
}

static void test_bounded_checks(void)
{
    float a[4] = {0.5f, -0.25f, 1.0f, 0.125f};
    float b[8] = {2.0f, 9.0f, 4.0f, 9.0f, -1.0f, 9.0f, 8.0f, 9.0f};
    // 0.5 * 2 - 0.25 * 4 + 1 * -1 + 0.125 * 8 = 0, reading b with stride 2.
    bm_apple_float_check check;
    bm_apple_check_dot(a, 1, b, 2, 4, 0.0f, BM_APPLE_U_F32, BM_APPLE_U_F32,
                       &check);
    CHECK(check.pass && check.reference == 0.0 && check.error == 0.0);
    // sum |ab| = 4, so the float32 bound is 4 * 2^-24 * 4.
    CHECK(close_to(check.tolerance, 16.0 * BM_APPLE_U_F32));
    bm_apple_check_dot(a, 1, b, 2, 4, (float)(15.0 * BM_APPLE_U_F32),
                       BM_APPLE_U_F32, BM_APPLE_U_F32, &check);
    CHECK(check.pass);
    bm_apple_check_dot(a, 1, b, 2, 4, (float)(17.0 * BM_APPLE_U_F32),
                       BM_APPLE_U_F32, BM_APPLE_U_F32, &check);
    CHECK(!check.pass);
    bm_apple_check_dot(a, 1, b, 2, 4, NAN, BM_APPLE_U_F32, BM_APPLE_U_F32,
                       &check);
    CHECK(!check.pass);
    bm_apple_check_dot(a, 1, b, 2, 4, INFINITY, 1.0, 1.0, &check);
    CHECK(!check.pass);
    // A plain sum with b null: 0.5 - 0.25 + 1 + 0.125 = 1.375, and the
    // float16 output term adds 2^-11 * 1.375 to the bound.
    bm_apple_check_dot(a, 1, NULL, 0, 4, 1.375f, BM_APPLE_U_F32,
                       BM_APPLE_U_F16, &check);
    CHECK(check.pass && check.reference == 1.375);
    CHECK(close_to(check.tolerance,
                   4.0 * BM_APPLE_U_F32 * 1.875 + BM_APPLE_U_F16 * 1.375));
    bm_apple_check_dot(a, 1, NULL, 0, 4, 1.376f, BM_APPLE_U_F32,
                       BM_APPLE_U_F16, &check);
    CHECK(!check.pass);
}

static void test_case_work(void)
{
    const struct {
        const char *name;
        uint64_t dims[3];
        int count;
        double bytes;
        double flops;
        double ops;
    } want[] = {
        {"add", {1024}, 1, 12288, 1024, 0},
        {"fma", {1024}, 1, 12288, 2048, 0},
        {"sum", {1024}, 1, 4096, 1024, 0},
        {"fused", {1024}, 1, 8192, 3072, 0},
        {"cpu.vadd", {16}, 1, 192, 16, 0},
        {"cpu.saxpy", {16}, 1, 192, 32, 0},
        {"cpu.sdot", {16}, 1, 128, 32, 0},
        {"gemv", {256, 128}, 2, 132608, 65536, 0},
        {"gemm.mps.f32", {8, 4, 2}, 3, 224, 128, 0},
        {"gemm.graph.f32", {8, 4, 2}, 3, 224, 128, 0},
        {"gemm.mps.f16", {8, 4, 2}, 3, 112, 128, 0},
        {"gemm.graph.f16", {8, 4, 2}, 3, 112, 128, 0},
        {"gemm.graph0.f16", {8, 4, 2}, 3, 112, 128, 0},
        {"cpu.sgemm", {8, 4, 2}, 3, 224, 128, 0},
        {"peak.f32", {1048576}, 1, 0, 34359738368.0, 0},
        {"peak.f16", {2}, 1, 0, 65536, 0},
        {"launch.own", {256}, 1, 0, 0, 256},
        {"launch.graph", {16}, 1, 0, 0, 16},
    };
    for (size_t w = 0; w < sizeof want / sizeof want[0]; w++) {
        bm_apple_work work = {-1, -1, -1};
        int ok = bm_apple_case_work(want[w].name, want[w].dims, want[w].count,
                                    &work) == BM_OK &&
                 work.bytes == want[w].bytes && work.flops == want[w].flops &&
                 work.ops == want[w].ops;
        if (!ok) {
            fprintf(stderr, "%s: bytes %.0f flops %.0f ops %.0f\n",
                    want[w].name, work.bytes, work.flops, work.ops);
        }
        CHECK(ok);
    }
    const uint64_t dims[3] = {64, 64, 64};
    bm_apple_work untouched = {1, 2, 3};
    bm_apple_work work = untouched;
    CHECK(bm_apple_case_work("gemm.mps.f32", dims, 2, &work) == BM_ERR_FORMAT);
    CHECK(bm_apple_case_work("gemv", dims, 3, &work) == BM_ERR_FORMAT);
    CHECK(bm_apple_case_work("add", dims, 2, &work) == BM_ERR_FORMAT);
    CHECK(bm_apple_case_work("copy", dims, 1, &work) == BM_ERR_FORMAT);
    CHECK(work.bytes == 1 && work.flops == 2 && work.ops == 3);
    CHECK(bm_apple_case_work(NULL, dims, 1, &work) == BM_ERR_ARG);
    CHECK(bm_apple_case_work("add", dims, 1, NULL) == BM_ERR_ARG);

    // A sample of 64 back-to-back calls of 1,000 ns each.
    CHECK(bm_apple_per_call_ns(64000.0, 64) == 1000.0);
    CHECK(bm_apple_per_call_ns(1000.0, 1) == 1000.0);
    CHECK(bm_apple_per_call_ns(1000.0, 0) == 1000.0);
}

static size_t count_of(const char *text, const char *word)
{
    size_t count = 0;
    for (const char *at = strstr(text, word); at != NULL;
         at = strstr(at + 1, word)) {
        count++;
    }
    return count;
}

// The peak rate is the flops the kernel does over its time, so the count of
// multiply-adds per trip must be the count in the source: the fma calls in one
// STEP times the STEPs in the loop (every use but the definition).
static void test_peak_source(void)
{
    size_t fmas = count_of(bm_apple_kernel_source, "fma(");
    size_t steps = count_of(bm_apple_kernel_source, "STEP(T)") - 1;
    CHECK(fmas == 16 && steps == 4);
    CHECK(fmas * steps == BM_APPLE_PEAK_FMAS_PER_TRIP);
    CHECK(count_of(bm_apple_kernel_source, "kernel void") == 2);
    CHECK(count_of(bm_apple_kernel_source, "PEAK(peak_") == 2);
}

static float sum_forward(const float *x, size_t n)
{
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        sum += x[i];
    }
    return sum;
}

static float sum_backward(const float *x, size_t n)
{
    float sum = 0.0f;
    for (size_t i = n; i-- > 0;) {
        sum += x[i];
    }
    return sum;
}

static float sum_pairwise(const float *x, size_t n)
{
    if (n == 1) {
        return x[0];
    }
    return sum_pairwise(x, n / 2) + sum_pairwise(x + n / 2, n - n / 2);
}

static void test_exact_reductions(void)
{
    enum { N = 1 << 20 };
    float *x = malloc(N * sizeof(float));
    float *y = malloc(N * sizeof(float));
    float *t = malloc(N * sizeof(float));
    CHECK(x != NULL && y != NULL && t != NULL);
    if (x == NULL || y == NULL || t == NULL) {
        free(x);
        free(y);
        free(t);
        return;
    }
    uint64_t ones = bm_apple_fill_sparse(x, N, 1.0f, 1u << 24, 0x9e3779b9u);
    CHECK(x[0] == 1.0f && x[N - 1] == 1.0f);
    CHECK(ones > N / 20 && ones < N / 12);
    uint64_t again = 0;
    double first_half = 0.0;
    for (size_t i = 0; i < N; i++) {
        CHECK(x[i] == 0.0f || x[i] == 1.0f);
        again += x[i] == 1.0f;
        first_half += i < N / 2 ? x[i] : 0.0f;
    }
    CHECK(again == ones);
    CHECK(bm_apple_fill_sparse(t, 4096, 2.0f, 5, 3) == 5);
    CHECK(t[0] == 2.0f && t[4095] == 2.0f);

    // Any summation order gives the reference exactly, and no wrong answer
    // passes: not 0, twice or minus the sum, nor the first half alone.
    bm_apple_float_check check;
    float orders[3] = {sum_forward(x, N), sum_backward(x, N),
                       sum_pairwise(x, N)};
    for (int o = 0; o < 3; o++) {
        bm_apple_check_dot_exact(x, 1, NULL, 0, N, orders[o], &check);
        CHECK(check.pass && check.reference == (double)ones &&
              check.tolerance == 0.0);
    }
    float wrong[4] = {0.0f, 2.0f * (float)ones, -(float)ones,
                      (float)first_half};
    for (int w = 0; w < 4; w++) {
        bm_apple_check_dot_exact(x, 1, NULL, 0, N, wrong[w], &check);
        CHECK(!check.pass);
    }
    bm_apple_check_dot_exact(x, 1, NULL, 0, N, nextafterf((float)ones, 0.0f),
                             &check);
    CHECK(!check.pass);

    // A dot of two such arrays, and the fused sum(0.5 * x + y) with x in
    // {0, 2} and y in {0, 1}: every term is an integer.
    bm_apple_fill_sparse(y, N, 1.0f, 1u << 24, 0x2545f491u);
    double dot = 0.0;
    float dot_f = 0.0f;
    for (size_t i = 0; i < N; i++) {
        dot += (double)x[i] * y[i];
        dot_f += x[i] * y[i];
    }
    bm_apple_check_dot_exact(x, 1, y, 1, N, dot_f, &check);
    CHECK(check.pass && check.reference == dot && dot >= 2.0);
    bm_apple_check_dot_exact(x, 1, y, 1, N, 0.0f, &check);
    CHECK(!check.pass);
    bm_apple_fill_sparse(x, N, 2.0f, 1u << 22, 0x9e3779b9u);
    for (size_t i = 0; i < N; i++) {
        t[i] = fmaf(0.5f, x[i], y[i]);
    }
    bm_apple_check_dot_exact(t, 1, NULL, 0, N, sum_backward(t, N), &check);
    CHECK(check.pass);

    // k / 1024 inputs are not integers, and 2^25 ones are past 2^24: neither
    // meets the condition, so even the right answer fails.
    bm_apple_fill(t, 1024, 7);
    bm_apple_check_dot_exact(t, 1, NULL, 0, 1024, sum_forward(t, 1024),
                             &check);
    CHECK(!check.pass);
    for (size_t i = 0; i < N; i++) {
        t[i] = 32.0f;
    }
    bm_apple_check_dot_exact(t, 1, NULL, 0, N, 33554432.0f, &check);
    CHECK(!check.pass && check.reference == 33554432.0);
    free(x);
    free(y);
    free(t);
}

static void test_sample_indices(void)
{
    uint64_t index[64];
    bm_apple_sample_indices(3, 5, 9, index, 64);
    CHECK(index[0] == 0 && index[1] == 4 && index[2] == 10 && index[3] == 14);
    for (int e = 0; e < 64; e++) {
        CHECK(index[e] < 15);
    }
    bm_apple_sample_indices(1, 1, 9, index, 8);
    for (int e = 0; e < 8; e++) {
        CHECK(index[e] == 0);
    }
}

static int run_unit(void)
{
    test_parse_size();
    test_ceilings();
    test_fill();
    test_exact_checks();
    test_bounded_checks();
    test_sample_indices();
    test_case_work();
    test_peak_source();
    test_exact_reductions();
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

// The fastest rate any case could report on this machine with room to spare,
// by what it is counted in, so a slip of a factor of ten in the work or the
// time shows.
static double sane_limit(const char *label)
{
    if (strcmp(label, "GB/s") == 0) {
        return 3000.0;
    }
    if (strcmp(label, "TFLOPS") == 0) {
        return 40.0;
    }
    if (strcmp(label, "GFLOPS") == 0) {
        return 20000.0;
    }
    if (strcmp(label, "Mops/s") == 0) {
        return 1000.0;
    }
    return 0.0;
}

// The work a printed rate and per-call median imply, in what the case
// counts: rate in label times the median in ns.
static double implied_work(const char *label, double rate, double median_ns)
{
    double per_ns = strcmp(label, "TFLOPS") == 0   ? 1e3
                    : strcmp(label, "Mops/s") == 0 ? 1e-3
                                                   : 1.0;
    return rate * median_ns * per_ns;
}

// Checks one printed result against the arithmetic it must follow: the rate
// at the per-call median does the case's work in bm_apple_case_work, and the
// saving and fraction describe the same ideal, saved = median * (1 - fraction).
static void check_arithmetic(const char *line, const char *name,
                             const char *label, double rate)
{
    char size[64] = "";
    unsigned calls = 0;
    double median = 0.0;
    const char *at_size = strstr(line, " size=");
    const char *at_calls = strstr(line, " calls=");
    const char *at_median = strstr(line, " median_ns=");
    CHECK(at_size != NULL && sscanf(at_size, " size=%63s", size) == 1);
    CHECK(at_calls != NULL && sscanf(at_calls, " calls=%u", &calls) == 1);
    CHECK(at_median != NULL &&
          sscanf(at_median, " median_ns=%lf", &median) == 1);
    uint64_t dims[3];
    int count = 0;
    bm_apple_work work;
    CHECK(bm_apple_parse_size(size, dims, &count) == BM_OK &&
          bm_apple_case_work(name, dims, count, &work) == BM_OK);
    double want = strcmp(label, "GB/s") == 0  ? work.bytes
                  : strcmp(label, "Mops/s") == 0 ? work.ops
                                                 : work.flops;
    double implied = implied_work(label, rate, median);
    int rate_ok = want > 0 && fabs(implied - want) <= 0.01 * want;
    if (!rate_ok) {
        fprintf(stderr, "%s %s: rate implies %.6g, the case does %.6g\n",
                name, size, implied, want);
    }
    CHECK(rate_ok);

    double fraction = 0.0;
    double saved = 0.0;
    const char *at_fraction = strstr(line, " fraction=");
    const char *at_saved = strstr(line, " saved_ns=");
    CHECK(at_fraction != NULL && at_saved != NULL);
    if (at_fraction == NULL || at_saved == NULL ||
        sscanf(at_fraction, " fraction=%lf", &fraction) != 1 ||
        sscanf(at_saved, " saved_ns=%lf", &saved) != 1) {
        return;
    }
    double expect = median * (1.0 - fraction);
    int gap_ok = fabs(saved - expect) <= 1e-4 * median + 0.2;
    if (!gap_ok) {
        fprintf(stderr, "%s %s: saved %.1f ns, median %.1f ns at fraction "
                "%.4f gives %.1f\n", name, size, saved, median, fraction,
                expect);
    }
    CHECK(gap_ok);
}

static int run_hardware(void)
{
    const char *command = BM_BINARY " apple all --quick";
    FILE *pipe = popen(command, "r");
    CHECK(pipe != NULL);
    if (pipe == NULL) {
        return EXIT_FAILURE;
    }
    char line[2048];
    char seen[32][32];
    size_t seen_count = 0;
    while (fgets(line, sizeof line, pipe) != NULL) {
        printf("%s", line);
        char name[64] = "";
        char label[16] = "";
        double rate = 0.0;
        const char *at = strstr(line, " rate=");
        CHECK(sscanf(line, "apple.%63s", name) == 1);
        CHECK(at != NULL && sscanf(at, " rate=%lf%15[^ ]", &rate, label) == 2);
        CHECK(strstr(line, " check=pass ") != NULL);
        double limit = sane_limit(label);
        CHECK(limit > 0 && isfinite(rate) && rate > 0 && rate < limit);
        check_arithmetic(line, name, label, rate);
        size_t s = 0;
        while (s < seen_count && strcmp(seen[s], name) != 0) {
            s++;
        }
        if (s == seen_count && seen_count < 32) {
            snprintf(seen[seen_count++], sizeof seen[0], "%s", name);
        }
    }
    int status = pclose(pipe);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);

    FILE *list = popen(BM_BINARY " apple list", "r");
    CHECK(list != NULL);
    size_t cases = 0;
    while (list != NULL && fgets(line, sizeof line, list) != NULL) {
        line[strcspn(line, "\n")] = '\0';
        int found = 0;
        for (size_t s = 0; s < seen_count; s++) {
            found |= strcmp(seen[s], line) == 0;
        }
        if (!found) {
            fprintf(stderr, "case %s printed no result\n", line);
        }
        CHECK(found);
        cases++;
    }
    if (list != NULL) {
        CHECK(pclose(list) == 0);
    }
    CHECK(cases == 23);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        return run_hardware();
    }
    return run_unit();
}
