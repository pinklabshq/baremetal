// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "apple.h"
#include "apple_gap.h"

// Entries of a matrix product the check recomputes in double.
#define APPLE_CPU_GEMM_CHECKS 256

// A sample times enough calls back to back to cover about this many elements
// or flops, so a call shorter than the counter's 41.667 ns step still gets a
// time: 16 elements of cblas_saxpy timed alone read 0 ns at the median.
#define APPLE_CPU_ELEMENTS_PER_SAMPLE 65536.0
#define APPLE_CPU_FLOPS_PER_SAMPLE 4194304.0

typedef struct cpu_case {
    float *x;
    float *y;
    float *z;
    float a;
    float dot;
    int m;
    int n;
    int k;
    uint32_t calls;
} cpu_case;

static void run_saxpy(void *ctx)
{
    cpu_case *c = ctx;
    for (uint32_t i = 0; i < c->calls; i++) {
        cblas_saxpy(c->n, c->a, c->x, 1, c->y, 1);
    }
}

static void run_sdot(void *ctx)
{
    cpu_case *c = ctx;
    for (uint32_t i = 0; i < c->calls; i++) {
        c->dot = cblas_sdot(c->n, c->x, 1, c->y, 1);
    }
}

static void run_vadd(void *ctx)
{
    cpu_case *c = ctx;
    for (uint32_t i = 0; i < c->calls; i++) {
        vDSP_vadd(c->x, 1, c->y, 1, c->z, 1, (vDSP_Length)c->n);
    }
}

static void run_sgemm(void *ctx)
{
    cpu_case *c = ctx;
    for (uint32_t i = 0; i < c->calls; i++) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, c->m, c->n,
                    c->k, 1.0f, c->x, c->k, c->y, c->n, 0.0f, c->z, c->n);
    }
}

static void check_sgemm(const cpu_case *c, apple_outcome *out)
{
    uint64_t index[APPLE_CPU_GEMM_CHECKS];
    bm_apple_sample_indices((uint64_t)c->m, (uint64_t)c->n, 0x51u, index,
                            APPLE_CPU_GEMM_CHECKS);
    double worst = 0.0;
    double worst_tolerance = 0.0;
    uint64_t failed = 0;
    for (size_t e = 0; e < APPLE_CPU_GEMM_CHECKS; e++) {
        uint64_t row = index[e] / (uint64_t)c->n;
        uint64_t col = index[e] % (uint64_t)c->n;
        bm_apple_float_check check;
        bm_apple_check_dot(c->x + row * (uint64_t)c->k, 1, c->y + col,
                           (size_t)c->n, (size_t)c->k, c->z[index[e]],
                           BM_APPLE_U_F32, BM_APPLE_U_F32, &check);
        failed += (uint64_t)!check.pass;
        if (check.error >= worst) {
            worst = check.error;
            worst_tolerance = check.tolerance;
        }
    }
    out->check_pass = failed == 0;
    snprintf(out->check, sizeof out->check,
             "sampled=%d failed=%llu max_err=%.3g tol_at_max=%.3g",
             APPLE_CPU_GEMM_CHECKS, (unsigned long long)failed, worst,
             worst_tolerance);
}

static void check_bits(const float *got, const float *want, size_t n,
                       apple_outcome *out)
{
    uint64_t differ = bm_apple_count_differ((const uint32_t *)got,
                                            (const uint32_t *)want, n);
    out->check_pass = differ == 0;
    snprintf(out->check, sizeof out->check, "exact mismatches=%llu",
             (unsigned long long)differ);
}

bm_status apple_cpu_run(const apple_request *request, bm_result *result,
                        apple_outcome *out, char *message, size_t message_size)
{
    memset(out, 0, sizeof *out);
    out->calls = 1;
    const char *name = request->name;
    int gemm = strcmp(name, "cpu.sgemm") == 0;
    bm_apple_work work;
    if (bm_apple_case_work(name, request->dims, request->dim_count, &work) !=
        BM_OK) {
        snprintf(message, message_size, "%s takes a size of %s", name,
                 gemm ? "MxNxK" : "n");
        return BM_ERR_ARG;
    }
    out->bytes = work.bytes;
    out->flops = work.flops;
    for (int d = 0; d < request->dim_count; d++) {
        if (request->dims[d] > (1u << 30)) {
            snprintf(message, message_size, "%s: a dimension past 2^30", name);
            return BM_ERR_ARG;
        }
    }
    cpu_case c = {.a = 0.5f, .n = (int)request->dims[0]};
    size_t x_count = c.n;
    size_t y_count = c.n;
    size_t z_count = c.n;
    if (gemm) {
        c.m = (int)request->dims[0];
        c.n = (int)request->dims[1];
        c.k = (int)request->dims[2];
        x_count = (size_t)c.m * c.k;
        y_count = (size_t)c.k * c.n;
        z_count = (size_t)c.m * c.n;
    }
    c.x = malloc(x_count * sizeof(float));
    c.y = malloc(y_count * sizeof(float));
    c.z = malloc(z_count * sizeof(float));
    float *want = malloc(z_count * sizeof(float));
    bm_status status = BM_OK;
    if (c.x == NULL || c.y == NULL || c.z == NULL || want == NULL) {
        snprintf(message, message_size, "%s: cannot allocate the arrays", name);
        status = BM_ERR_MEMORY;
        goto done;
    }
    bm_apple_fill(c.x, x_count, 0x9e3779b9u);
    bm_apple_fill(c.y, y_count, 0x2545f491u);

    bm_workload workload = NULL;
    if (strcmp(name, "cpu.saxpy") == 0) {
        workload = run_saxpy;
        memcpy(want, c.y, y_count * sizeof(float));
        c.calls = 1;
        run_saxpy(&c);
        bm_apple_axpy_check axpy;
        bm_apple_check_axpy(c.a, c.x, want, c.y, (size_t)c.n, &axpy);
        out->check_pass = axpy.mismatches == 0;
        snprintf(out->check, sizeof out->check,
                 "fused=%llu separate=%llu mismatches=%llu",
                 (unsigned long long)axpy.fused,
                 (unsigned long long)axpy.separate,
                 (unsigned long long)axpy.mismatches);
    } else if (strcmp(name, "cpu.sdot") == 0) {
        workload = run_sdot;
    } else if (strcmp(name, "cpu.vadd") == 0) {
        workload = run_vadd;
        for (int i = 0; i < c.n; i++) {
            want[i] = c.x[i] + c.y[i];
        }
    } else if (gemm) {
        workload = run_sgemm;
    } else {
        snprintf(message, message_size, "unknown case '%s'", name);
        status = BM_ERR_ARG;
        goto done;
    }

    double per_sample = gemm ? APPLE_CPU_FLOPS_PER_SAMPLE / out->flops
                             : APPLE_CPU_ELEMENTS_PER_SAMPLE / (double)c.n;
    c.calls = per_sample > 1.0 ? (uint32_t)per_sample : 1;
    out->calls = c.calls;
    bm_run_policy policy = apple_policy(request->reps);
    char result_name[64];
    snprintf(result_name, sizeof result_name, "apple.%s", name);
    status = bm_run(result_name, &policy, workload, &c, NULL, result);
    if (status != BM_OK) {
        snprintf(message, message_size, "%s: the run failed", name);
        goto done;
    }

    if (strcmp(name, "cpu.sdot") == 0) {
        bm_apple_float_check check;
        bm_apple_check_dot(c.x, 1, c.y, 1, (size_t)c.n, c.dot, BM_APPLE_U_F32,
                           BM_APPLE_U_F32, &check);
        // One more call on inputs in {0, 1}, whose dot every summation order
        // gives exactly, checked bit for bit.
        bm_apple_fill_sparse(c.x, x_count, 1.0f, 1u << 24, 0x9e3779b9u);
        bm_apple_fill_sparse(c.y, y_count, 1.0f, 1u << 24, 0x2545f491u);
        float exact_dot = cblas_sdot(c.n, c.x, 1, c.y, 1);
        bm_apple_float_check exact;
        bm_apple_check_dot_exact(c.x, 1, c.y, 1, (size_t)c.n, exact_dot,
                                 &exact);
        out->check_pass = check.pass && exact.pass;
        snprintf(out->check, sizeof out->check,
                 "err=%.3g tol=%.3g; exact got=%.9g ref=%.9g", check.error,
                 check.tolerance, (double)exact_dot, exact.reference);
    } else if (strcmp(name, "cpu.vadd") == 0) {
        check_bits(c.z, want, (size_t)c.n, out);
    } else if (gemm) {
        check_sgemm(&c, out);
    }

    status = apple_rate(result, out, gemm ? "GFLOPS" : "GB/s",
                        c.calls * (gemm ? out->flops : out->bytes), 1e9);
    if (status == BM_OK) {
        status = apple_param(result, "calls_per_sample", "%u", c.calls);
    }
    if (status == BM_OK) {
        status = apple_param(result, "library", "%s", "Accelerate");
    }
done:
    free(c.x);
    free(c.y);
    free(c.z);
    free(want);
    return status;
}
