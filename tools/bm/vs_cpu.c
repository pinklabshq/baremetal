// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "apple_gap.h"
#include "vs.h"

#include <baremetal/linalg.h>
#include <baremetal/results.h>
#include <baremetal/sme.h>
#include <baremetal/timing.h>

// As bm apple: a sample covers about 65536 elements or 4M flops, so a call
// shorter than the counter's 41.667 ns step still gets a time.
#define VS_ELEMENTS_PER_SAMPLE 65536.0
#define VS_FLOPS_PER_SAMPLE 4194304.0
#define VS_GEMM_CHECKS 256
// A candidate's trial: 1 ms of warm samples, then this many timed ones.
#define VS_TRIAL_SAMPLES 9
#define VS_MAX_CANDIDATES 4

typedef enum cpu_op { OP_VADD, OP_SDOT, OP_SAXPY, OP_SGEMM, OP_DGEMM } cpu_op;

// Every call a side can make. Ours is the library's routine, the streaming
// one or the split one; the rest are Accelerate's public calls that compute
// the same result.
typedef enum cpu_call {
    CALL_OURS,
    CALL_NEON,
    CALL_SME,
    CALL_VDSP_VADD,
    CALL_VDSP_VSMA,
    CALL_CBLAS_SDOT,
    CALL_VDSP_DOTPR,
    CALL_CBLAS_SAXPY,
    CALL_CATLAS_SAXPBY,
    CALL_CBLAS_SGEMM,
    CALL_VDSP_MMUL,
    CALL_CBLAS_SGEMV,
    CALL_CBLAS_SGEMV_T,
    CALL_CBLAS_SGER,
    CALL_CBLAS_DGEMM,
    CALL_VDSP_MMULD,
    CALL_CBLAS_DGEMV,
    CALL_CBLAS_DGEMV_T,
    CALL_CBLAS_DGER,
} cpu_call;

static const char *const call_names[] = {
    [CALL_OURS] = "ours",
    [CALL_NEON] = "bm_neon",
    [CALL_SME] = "bm_sme",
    [CALL_VDSP_VADD] = "vDSP_vadd",
    [CALL_VDSP_VSMA] = "vDSP_vsma",
    [CALL_CBLAS_SDOT] = "cblas_sdot",
    [CALL_VDSP_DOTPR] = "vDSP_dotpr",
    [CALL_CBLAS_SAXPY] = "cblas_saxpy",
    [CALL_CATLAS_SAXPBY] = "catlas_saxpby",
    [CALL_CBLAS_SGEMM] = "cblas_sgemm",
    [CALL_VDSP_MMUL] = "vDSP_mmul",
    [CALL_CBLAS_SGEMV] = "cblas_sgemv",
    [CALL_CBLAS_SGEMV_T] = "cblas_sgemv(trans)",
    [CALL_CBLAS_SGER] = "vDSP_vclr+cblas_sger",
    [CALL_CBLAS_DGEMM] = "cblas_dgemm",
    [CALL_VDSP_MMULD] = "vDSP_mmulD",
    [CALL_CBLAS_DGEMV] = "cblas_dgemv",
    [CALL_CBLAS_DGEMV_T] = "cblas_dgemv(trans)",
    [CALL_CBLAS_DGER] = "vDSP_vclrD+cblas_dger",
};

typedef struct cpu_pair {
    cpu_op op;
    // The base is ours on one thread and ours is ours split on every call,
    // whatever its size: the comparison the parallel threshold comes from.
    int split;
    int corrupt;
    cpu_call call[2];
    float a;
    size_t m;
    size_t n;
    size_t k;
    // Each side reads its own copy of the inputs and writes its own outputs,
    // so neither side's timing depends on where the other left them.
    float *x[2];
    float *y[2];
    float *out[2];
    double *xd[2];
    double *yd[2];
    double *outd[2];
    float dot[2];
    uint32_t calls;
    double tick_ns;
} cpu_pair;

static void configure_side(const cpu_pair *p, int side)
{
    if (!p->split) {
        bm_linalg_configure(NULL);
        return;
    }
    bm_linalg_config config = {.threads = side == VS_BASE ? 1 : 0,
                               .parallel_bytes = 0};
    bm_linalg_configure(&config);
}

static bm_status run_calls(cpu_pair *p, int side, uint32_t calls)
{
    const float *x = p->x[side];
    const float *y = p->y[side];
    float *out = p->out[side];
    const double *xd = p->xd[side];
    const double *yd = p->yd[side];
    double *outd = p->outd[side];
    int m = (int)p->m;
    int n = (int)p->n;
    int k = (int)p->k;
    float one = 1.0f;
    for (uint32_t i = 0; i < calls; i++) {
        switch (p->call[side]) {
        case CALL_SME:
            switch (p->op) {
            case OP_VADD:
                bm_sme_vadd(x, y, out, p->n);
                break;
            case OP_SAXPY:
                bm_sme_saxpy(p->n, p->a, x, out);
                break;
            case OP_SDOT:
                p->dot[side] = bm_sme_sdot(x, y, p->n);
                break;
            case OP_SGEMM: {
                bm_status status = bm_sme_sgemm(p->m, p->n, p->k, x, y, out, 0);
                if (status != BM_OK) {
                    return status;
                }
                break;
            }
            case OP_DGEMM: {
                bm_status status =
                    bm_sme_dgemm(p->m, p->n, p->k, xd, yd, outd, 0);
                if (status != BM_OK) {
                    return status;
                }
                break;
            }
            }
            break;
        case CALL_OURS:
            switch (p->op) {
            case OP_VADD:
                bm_vadd(x, y, out, p->n);
                break;
            case OP_SAXPY:
                bm_saxpy(p->n, p->a, x, out);
                break;
            case OP_SDOT:
                p->dot[side] = bm_sdot(x, y, p->n);
                break;
            case OP_SGEMM: {
                bm_status status = bm_sgemm_skinny(p->m, p->n, p->k, x, y, out);
                if (status != BM_OK) {
                    return status;
                }
                break;
            }
            case OP_DGEMM:
                return BM_ERR_ARG;
            }
            break;
        case CALL_NEON:
            switch (p->op) {
            case OP_VADD:
                bm_neon_vadd(x, y, out, p->n);
                break;
            case OP_SAXPY:
                bm_neon_saxpy(p->n, p->a, x, out);
                break;
            case OP_SDOT:
                p->dot[side] = bm_neon_sdot(x, y, p->n);
                break;
            case OP_SGEMM: {
                bm_status status =
                    bm_neon_sgemm_skinny(p->m, p->n, p->k, x, y, out);
                if (status != BM_OK) {
                    return status;
                }
                break;
            }
            case OP_DGEMM:
                return BM_ERR_ARG;
            }
            break;
        case CALL_VDSP_VADD:
            vDSP_vadd(x, 1, y, 1, out, 1, p->n);
            break;
        case CALL_VDSP_VSMA:
            vDSP_vsma(x, 1, &one, y, 1, out, 1, p->n);
            break;
        case CALL_CBLAS_SDOT:
            p->dot[side] = cblas_sdot(n, x, 1, y, 1);
            break;
        case CALL_VDSP_DOTPR:
            vDSP_dotpr(x, 1, y, 1, &p->dot[side], p->n);
            break;
        case CALL_CBLAS_SAXPY:
            cblas_saxpy(n, p->a, x, 1, out, 1);
            break;
        case CALL_CATLAS_SAXPBY:
            catlas_saxpby(n, p->a, x, 1, 1.0f, out, 1);
            break;
        case CALL_CBLAS_SGEMM:
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k,
                        1.0f, x, k, y, n, 0.0f, out, n);
            break;
        case CALL_VDSP_MMUL:
            vDSP_mmul(x, 1, y, 1, out, 1, p->m, p->n, p->k);
            break;
        case CALL_CBLAS_SGEMV:
            cblas_sgemv(CblasRowMajor, CblasNoTrans, m, k, 1.0f, x, k, y, 1,
                        0.0f, out, 1);
            break;
        case CALL_CBLAS_SGEMV_T:
            cblas_sgemv(CblasRowMajor, CblasTrans, k, n, 1.0f, y, n, x, 1,
                        0.0f, out, 1);
            break;
        case CALL_CBLAS_SGER:
            vDSP_vclr(out, 1, p->m * p->n);
            cblas_sger(CblasRowMajor, m, n, 1.0f, x, 1, y, 1, out, n);
            break;
        case CALL_CBLAS_DGEMM:
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0,
                        xd, k, yd, n, 0.0, outd, n);
            break;
        case CALL_VDSP_MMULD:
            vDSP_mmulD(xd, 1, yd, 1, outd, 1, p->m, p->n, p->k);
            break;
        case CALL_CBLAS_DGEMV:
            cblas_dgemv(CblasRowMajor, CblasNoTrans, m, k, 1.0, xd, k, yd, 1,
                        0.0, outd, 1);
            break;
        case CALL_CBLAS_DGEMV_T:
            cblas_dgemv(CblasRowMajor, CblasTrans, k, n, 1.0, yd, n, xd, 1, 0.0,
                        outd, 1);
            break;
        case CALL_CBLAS_DGER:
            vDSP_vclrD(outd, 1, p->m * p->n);
            cblas_dger(CblasRowMajor, m, n, 1.0, xd, 1, yd, 1, outd, n);
            break;
        }
    }
    return BM_OK;
}

static bm_status cpu_sample(void *state, int side, uint32_t calls,
                            uint64_t *ns)
{
    cpu_pair *p = state;
    configure_side(p, side);
    uint64_t begin = bm_cpu_ticks();
    bm_status status = run_calls(p, side, calls);
    uint64_t end = bm_cpu_ticks();
    *ns = (uint64_t)llround((double)(end - begin) * p->tick_ns);
    return status;
}

static void cpu_release(void *state)
{
    cpu_pair *p = state;
    bm_linalg_configure(NULL);
    for (int side = 0; side < 2; side++) {
        free(p->x[side]);
        free(p->y[side]);
        free(p->out[side]);
        free(p->xd[side]);
        free(p->yd[side]);
        free(p->outd[side]);
    }
    free(p);
}

static void check_bits(const float *got, const float *want, size_t n, int *pass,
                       char *text, size_t size)
{
    uint64_t differ = bm_apple_count_differ((const uint32_t *)got,
                                            (const uint32_t *)want, n);
    *pass = differ == 0;
    snprintf(text, size, "exact mismatches=%llu", (unsigned long long)differ);
}

static void check_gemm(const cpu_pair *p, const float *c, int *pass,
                       char *text, size_t size)
{
    uint64_t index[VS_GEMM_CHECKS];
    bm_apple_sample_indices(p->m, p->n, 0x51u, index, VS_GEMM_CHECKS);
    double worst = 0.0;
    double worst_tolerance = 0.0;
    uint64_t failed = 0;
    for (size_t e = 0; e < VS_GEMM_CHECKS; e++) {
        uint64_t row = index[e] / p->n;
        uint64_t col = index[e] % p->n;
        bm_apple_float_check check;
        bm_apple_check_dot(p->x[0] + row * p->k, 1, p->y[0] + col, p->n, p->k,
                           c[index[e]], BM_APPLE_U_F32, BM_APPLE_U_F32, &check);
        failed += (uint64_t)!check.pass;
        if (check.error >= worst) {
            worst = check.error;
            worst_tolerance = check.tolerance;
        }
    }
    *pass = failed == 0;
    snprintf(text, size, "sampled=%d failed=%llu max_err=%.3g tol_at_max=%.3g",
             VS_GEMM_CHECKS, (unsigned long long)failed, worst,
             worst_tolerance);
}

// Inputs are k/1024 in [-1, 1): every product is an exact multiple of 2^-20,
// so for K <= 2^30 every dot product in any summation order is bit-for-bit
// exact in IEEE-754 double (max_err == 0).
static void check_dgemm(const cpu_pair *p, const double *c, int *pass,
                        char *text, size_t size)
{
    uint64_t index[VS_GEMM_CHECKS];
    bm_apple_sample_indices(p->m, p->n, 0x51u, index, VS_GEMM_CHECKS);
    double worst = 0.0;
    uint64_t failed = 0;
    for (size_t e = 0; e < VS_GEMM_CHECKS; e++) {
        const uint64_t row = index[e] / p->n;
        const uint64_t col = index[e] % p->n;
        const double *ar = p->xd[0] + row * p->k;
        const double *bc = p->yd[0] + col;
        double ref = 0.0;
        for (size_t i = 0; i < p->k; i++) {
            ref += ar[i] * bc[i * p->n];
        }
        const double got = c[index[e]];
        const double err = fabs(got - ref);
        const int ok = isfinite(got) && got == ref;
        failed += (uint64_t)!ok;
        if (!isfinite(got)) {
            worst = NAN;
        } else if (!isnan(worst) && err > worst) {
            worst = err;
        }
    }
    *pass = failed == 0;
    snprintf(text, size, "sampled=%d failed=%llu max_err=%.3g tol=0",
             VS_GEMM_CHECKS, (unsigned long long)failed, worst);
}

// Runs one call of side, with its current call, on fresh outputs and checks
// it. want holds x + y for vadd and the original y for saxpy.
static bm_status check_side(cpu_pair *p, int side, const float *want,
                            int *pass, char *text, size_t size)
{
    size_t outputs =
        (p->op == OP_SGEMM || p->op == OP_DGEMM) ? p->m * p->n : p->n;
    if (p->op == OP_SAXPY) {
        memcpy(p->out[side], want, p->n * sizeof(float));
    } else if (p->op == OP_DGEMM && p->outd[side] != NULL) {
        memset(p->outd[side], 0xff, outputs * sizeof(double));
    } else if (p->out[side] != NULL) {
        memset(p->out[side], 0xff, outputs * sizeof(float));
    }
    configure_side(p, side);
    bm_status status = run_calls(p, side, 1);
    if (status != BM_OK) {
        return status;
    }
    if (p->corrupt == side) {
        p->dot[side] = NAN;
        if (p->out[side] != NULL) {
            p->out[side][0] = NAN;
        }
        if (p->outd[side] != NULL) {
            p->outd[side][0] = NAN;
        }
    }
    switch (p->op) {
    case OP_VADD:
        check_bits(p->out[side], want, p->n, pass, text, size);
        break;
    case OP_SAXPY: {
        bm_apple_axpy_check axpy;
        bm_apple_check_axpy(p->a, p->x[0], want, p->out[side], p->n, &axpy);
        *pass = axpy.mismatches == 0;
        snprintf(text, size, "fused=%llu separate=%llu mismatches=%llu",
                 (unsigned long long)axpy.fused,
                 (unsigned long long)axpy.separate,
                 (unsigned long long)axpy.mismatches);
        break;
    }
    case OP_SDOT: {
        bm_apple_float_check check;
        bm_apple_check_dot(p->x[0], 1, p->y[0], 1, p->n, p->dot[side],
                           BM_APPLE_U_F32, BM_APPLE_U_F32, &check);
        *pass = check.pass;
        snprintf(text, size, "err=%.3g tol=%.3g", check.error,
                 check.tolerance);
        break;
    }
    case OP_SGEMM:
        check_gemm(p, p->out[side], pass, text, size);
        break;
    case OP_DGEMM:
        check_dgemm(p, p->outd[side], pass, text, size);
        break;
    }
    return BM_OK;
}

static int compare_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

// The base side's median time per call with its current call: 1 ms of warm
// samples, then VS_TRIAL_SAMPLES timed ones.
static bm_status trial(cpu_pair *p, double *per_call_ns)
{
    uint64_t times[VS_TRIAL_SAMPLES];
    uint64_t warmed = 0;
    while (warmed < 1000000) {
        uint64_t ns = 0;
        bm_status status = cpu_sample(p, VS_BASE, p->calls, &ns);
        if (status != BM_OK) {
            return status;
        }
        warmed += ns > 0 ? ns : 1;
    }
    for (int i = 0; i < VS_TRIAL_SAMPLES; i++) {
        bm_status status = cpu_sample(p, VS_BASE, p->calls, &times[i]);
        if (status != BM_OK) {
            return status;
        }
    }
    qsort(times, VS_TRIAL_SAMPLES, sizeof times[0], compare_u64);
    *per_call_ns = (double)times[VS_TRIAL_SAMPLES / 2] / p->calls;
    return BM_OK;
}

// The Accelerate calls that compute a case. The GEMV and GER forms only
// exist for the shapes with N, M or K of 1.
static int candidates(const cpu_pair *p, cpu_call *out)
{
    int count = 0;
    switch (p->op) {
    case OP_VADD:
        out[count++] = CALL_VDSP_VADD;
        out[count++] = CALL_VDSP_VSMA;
        break;
    case OP_SDOT:
        out[count++] = CALL_CBLAS_SDOT;
        out[count++] = CALL_VDSP_DOTPR;
        break;
    case OP_SAXPY:
        out[count++] = CALL_CBLAS_SAXPY;
        out[count++] = CALL_CATLAS_SAXPBY;
        break;
    case OP_SGEMM:
        out[count++] = CALL_CBLAS_SGEMM;
        out[count++] = CALL_VDSP_MMUL;
        if (p->n == 1) {
            out[count++] = CALL_CBLAS_SGEMV;
        } else if (p->m == 1) {
            out[count++] = CALL_CBLAS_SGEMV_T;
        } else if (p->k == 1) {
            out[count++] = CALL_CBLAS_SGER;
        }
        break;
    case OP_DGEMM:
        out[count++] = CALL_CBLAS_DGEMM;
        out[count++] = CALL_VDSP_MMULD;
        if (p->n == 1) {
            out[count++] = CALL_CBLAS_DGEMV;
        } else if (p->m == 1) {
            out[count++] = CALL_CBLAS_DGEMV_T;
        } else if (p->k == 1) {
            out[count++] = CALL_CBLAS_DGER;
        }
        break;
    }
    return count;
}

// Checks ours, then checks and times every Accelerate candidate and keeps the
// fastest that passed. A run whose every candidate failed keeps the first and
// its failed check.
static bm_status check_and_choose(cpu_pair *p, vs_pair *pair, float *want)
{
    if (p->op == OP_SAXPY) {
        memcpy(want, p->y[0], p->n * sizeof(float));
    } else if (p->op == OP_VADD) {
        for (size_t i = 0; i < p->n; i++) {
            want[i] = p->x[0][i] + p->y[0][i];
        }
    }
    bm_status status = check_side(p, VS_OURS, want, &pair->check_pass[VS_OURS],
                                  pair->check[VS_OURS],
                                  sizeof pair->check[VS_OURS]);
    if (status != BM_OK) {
        return status;
    }
    if (p->split) {
        snprintf(pair->base_call, sizeof pair->base_call, "ours 1 thread");
        return check_side(p, VS_BASE, want, &pair->check_pass[VS_BASE],
                          pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
    }
    cpu_call calls[VS_MAX_CANDIDATES];
    int count = candidates(p, calls);
    int best = -1;
    double best_ns = INFINITY;
    size_t used = 0;
    pair->trials[0] = '\0';
    for (int c = 0; c < count; c++) {
        p->call[VS_BASE] = calls[c];
        int pass = 0;
        char text[sizeof pair->check[0]];
        status = check_side(p, VS_BASE, want, &pass, text, sizeof text);
        if (status != BM_OK) {
            return status;
        }
        double ns = INFINITY;
        if (pass) {
            if (p->op == OP_SAXPY) {
                memcpy(p->out[VS_BASE], want, p->n * sizeof(float));
            }
            status = trial(p, &ns);
            if (status != BM_OK) {
                return status;
            }
        }
        if (used < sizeof pair->trials) {
            used += (size_t)snprintf(pair->trials + used,
                                     sizeof pair->trials - used, "%s%s=%.4g",
                                     c == 0 ? "" : " ", call_names[calls[c]],
                                     ns);
        }
        if (best < 0 || ns < best_ns) {
            best = c;
            best_ns = ns;
            pair->check_pass[VS_BASE] = pass;
            memcpy(pair->check[VS_BASE], text, sizeof text);
        }
    }
    p->call[VS_BASE] = calls[best];
    snprintf(pair->base_call, sizeof pair->base_call, "%s",
             call_names[calls[best]]);
    return BM_OK;
}

static float *alloc_floats(size_t count)
{
    return malloc((count > 0 ? count : 1) * sizeof(float));
}

static double *alloc_doubles(size_t count)
{
    return malloc((count > 0 ? count : 1) * sizeof(double));
}

static void fill_doubles(double *x, size_t n, uint32_t seed)
{
    uint32_t state = seed != 0 ? seed : 1;
    for (size_t i = 0; i < n; i++) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        const int k = (int)(state >> 21) - 1024;
        x[i] = (double)k / 1024.0;
    }
}

bm_status vs_cpu_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    const char *name = request->name;
    int split = strncmp(name, "split.", 6) == 0;
    int streaming = strncmp(name, "sme.", 4) == 0;
    int neon = strncmp(name, "neon.", 5) == 0;
    // sgemm/dgemm are whole products, which the skinny cases exclude by shape.
    int square = 0;
    const char *op_name = split       ? name + 6
                          : streaming ? name + 4
                          : neon      ? name + 5
                                      : name;
    cpu_op op;
    if (strcmp(op_name, "vadd") == 0) {
        op = OP_VADD;
    } else if (strcmp(op_name, "sdot") == 0) {
        op = OP_SDOT;
    } else if (strcmp(op_name, "saxpy") == 0) {
        op = OP_SAXPY;
    } else if (strcmp(op_name, "sgemm.skinny") == 0) {
        op = OP_SGEMM;
    } else if (strcmp(op_name, "sgemm") == 0) {
        op = OP_SGEMM;
        square = 1;
    } else if (streaming && strcmp(op_name, "dgemm") == 0) {
        op = OP_DGEMM;
        square = 1;
    } else {
        snprintf(message, message_size, "no CPU case named '%s'", name);
        return BM_ERR_ARG;
    }
    if (streaming && !bm_sme_present()) {
        snprintf(message, message_size, "%s: this CPU has no SME2", name);
        return BM_ERR_UNSUPPORTED;
    }
    if (op == OP_DGEMM && !bm_sme_f64_present()) {
        snprintf(message, message_size, "%s: this CPU has no FEAT_SME_F64F64",
                 name);
        return BM_ERR_UNSUPPORTED;
    }
    const int is_gemm = op == OP_SGEMM || op == OP_DGEMM;
    int dims = is_gemm ? 3 : 1;
    if (request->dim_count != dims) {
        snprintf(message, message_size, "%s takes a size of %s", name,
                 dims == 3 ? "MxNxK" : "n");
        return BM_ERR_ARG;
    }
    for (int d = 0; d < dims; d++) {
        if (request->dims[d] > (1u << 30)) {
            snprintf(message, message_size, "%s: a dimension past 2^30", name);
            return BM_ERR_ARG;
        }
    }
    cpu_pair *p = calloc(1, sizeof *p);
    if (p == NULL) {
        snprintf(message, message_size, "%s: out of memory", name);
        return BM_ERR_MEMORY;
    }
    p->op = op;
    p->split = split;
    p->corrupt = request->corrupt;
    // A split case times the pool on its own, so both of its sides stay on the
    // NEON loops. A neon case asks for the NEON loops against Accelerate, and
    // the plain cases ask for the dispatched routine.
    p->call[VS_BASE] = split ? CALL_NEON : CALL_OURS;
    p->call[VS_OURS] = streaming ? CALL_SME
                       : (split || neon) ? CALL_NEON
                                         : CALL_OURS;
    p->a = 0.5f;
    p->tick_ns = 1e9 / (double)bm_cpu_counter_hz();
    size_t x_count, y_count, out_count;
    if (is_gemm) {
        p->m = request->dims[0];
        p->n = request->dims[1];
        p->k = request->dims[2];
        x_count = p->m * p->k;
        y_count = p->k * p->n;
        out_count = p->m * p->n;
        if (!square && p->m > BM_SGEMM_SKINNY_MAX &&
            p->n > BM_SGEMM_SKINNY_MAX && p->k > BM_SGEMM_SKINNY_MAX) {
            free(p);
            snprintf(message, message_size,
                     "%s: one of M, N, K must be at most %d", name,
                     BM_SGEMM_SKINNY_MAX);
            return BM_ERR_ARG;
        }
        const double elem = op == OP_DGEMM ? 8.0 : 4.0;
        pair->bytes =
            elem * ((double)x_count + (double)y_count + (double)out_count);
        pair->flops = 2.0 * (double)p->m * (double)p->n * (double)p->k;
    } else {
        p->n = request->dims[0];
        x_count = p->n;
        y_count = p->n;
        out_count = op == OP_SDOT ? 0 : p->n;
        pair->bytes = (op == OP_SDOT ? 8.0 : 12.0) * (double)p->n;
        pair->flops = (op == OP_VADD ? 1.0 : 2.0) * (double)p->n;
    }
    int allocated = 1;
    if (op == OP_DGEMM) {
        for (int side = 0; side < 2; side++) {
            p->xd[side] = alloc_doubles(x_count);
            p->yd[side] = alloc_doubles(y_count);
            p->outd[side] = alloc_doubles(out_count);
            allocated = allocated && p->xd[side] != NULL &&
                        p->yd[side] != NULL && p->outd[side] != NULL;
        }
    } else {
        for (int side = 0; side < 2; side++) {
            p->x[side] = alloc_floats(x_count);
            p->y[side] = alloc_floats(y_count);
            if (out_count > 0) {
                p->out[side] = alloc_floats(out_count);
                allocated = allocated && p->out[side] != NULL;
            }
            allocated = allocated && p->x[side] != NULL && p->y[side] != NULL;
        }
    }
    float *want = alloc_floats(is_gemm ? 0 : p->n);
    if (!allocated || want == NULL) {
        free(want);
        cpu_release(p);
        snprintf(message, message_size, "%s: cannot allocate the arrays", name);
        return BM_ERR_MEMORY;
    }
    if (op == OP_DGEMM) {
        fill_doubles(p->xd[0], x_count, 0x9e3779b9u);
        fill_doubles(p->yd[0], y_count, 0x2545f491u);
        memcpy(p->xd[1], p->xd[0], x_count * sizeof(double));
        memcpy(p->yd[1], p->yd[0], y_count * sizeof(double));
    } else {
        bm_apple_fill(p->x[0], x_count, 0x9e3779b9u);
        bm_apple_fill(p->y[0], y_count, 0x2545f491u);
        memcpy(p->x[1], p->x[0], x_count * sizeof(float));
        memcpy(p->y[1], p->y[0], y_count * sizeof(float));
    }

    double per_sample = is_gemm ? VS_FLOPS_PER_SAMPLE / pair->flops
                                : VS_ELEMENTS_PER_SAMPLE / (double)p->n;
    p->calls = per_sample > 1.0 ? (uint32_t)per_sample : 1;
    bm_status status = check_and_choose(p, pair, want);
    free(want);
    if (status != BM_OK) {
        cpu_release(p);
        snprintf(message, message_size, "%s: %s", name, bm_status_str(status));
        return status;
    }
    pair->calls = p->calls;
    pair->state = p;
    pair->sample = cpu_sample;
    pair->release = cpu_release;
    return BM_OK;
}
