// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <dlfcn.h>
#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/lapack.h>
#include <baremetal/timing.h>

#include "vs.h"

#define VS_LAPACK_SPIN_TIMEOUT_NS 60000000000ull

typedef enum {
    CASE_CPU_POTRF_F64 = 0,
    CASE_CPU_GETRF_F64,
    CASE_CPU_TRSM_F64,
    CASE_GPU_TRSM_F32,
    CASE_HETERO_POTRF_F32,
    CASE_HETERO_GETRF_F32,
} lapack_case_kind;

typedef enum {
    BASE_ACCEL_NEW = 0,
    BASE_ACCEL_LEGACY,
    BASE_CBLAS_TRSM,
    BASE_MPS_WAIT,
    BASE_MPS_EV,
} lapack_base_kind;

typedef int (*legacy_dpotrf_fn)(char *, int *, double *, int *, int *);
typedef int (*legacy_spotrf_fn)(char *, int *, float *, int *, int *);
typedef int (*legacy_dgetrf_fn)(int *, int *, double *, int *, int *, int *);
typedef int (*legacy_sgetrf_fn)(int *, int *, float *, int *, int *, int *);

typedef struct {
    lapack_case_kind kind;
    lapack_base_kind base_kind;
    size_t m, n;
    int corrupt;

    // FP64 CPU buffers
    double *d_a_orig;
    double *d_a_col_orig;
    double *d_a_ours;
    double *d_a_base;
    double *d_b_orig;
    double *d_b_ours;
    double *d_b_base;

    // FP32 shared Metal + CPU buffers
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> ev;
    uint64_t ev_sig;
    bm_gpu_lapack *eng;

    id<MTLBuffer> f_a_src;  // immutable original A (row-major)
    id<MTLBuffer> f_a_ours; // in-place buffer for ours
    id<MTLBuffer> f_a_mps;  // MPS output matrix
    id<MTLBuffer> f_b_src;  // immutable original B (TRSM)
    id<MTLBuffer> f_b_ours; // in-place B for ours (TRSM)
    id<MTLBuffer> f_b_mps;  // MPS solution matrix (TRSM)
    id<MTLBuffer> f_piv_mps;
    id<MTLBuffer> f_st_mps;

    float *f_a_col_orig; // immutable pre-transposed column-major A (GETRF)
    float *f_a_acc;      // Accelerate in-place work buffer
    float *f_b_acc;      // Accelerate cblas_strsm work buffer

    // Pivot arrays
    int32_t *ipiv_ours;
    __LAPACK_int *ipiv_new;
    int *ipiv_leg;

    // Cached MPS kernels & matrix wrappers
    MPSMatrix *mps_mA;
    MPSMatrix *mps_mR;
    MPSMatrix *mps_mB;
    MPSMatrix *mps_mX;
    MPSMatrix *mps_mP;
    MPSMatrixSolveTriangular *mps_trsm;
    MPSMatrixDecompositionCholesky *mps_chol;
    MPSMatrixDecompositionLU *mps_lu;

    // Dynamic legacy Accelerate entry points (if present)
    legacy_dpotrf_fn leg_dpotrf;
    legacy_spotrf_fn leg_spotrf;
    legacy_dgetrf_fn leg_dgetrf;
    legacy_sgetrf_fn leg_sgetrf;
} vs_lapack_state;

// ---------------------------------------------------------------------------
// Deterministic PRNG & Input Matrix Generators
// ---------------------------------------------------------------------------

static uint64_t xorshift64(uint64_t *st)
{
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static double rand_f64(uint64_t *st)
{
    return (double)(xorshift64(st) >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

static void fill_spd_f64(double *a, size_t n, uint64_t seed)
{
    uint64_t st = seed;
    const double scale = 0.25 / sqrt((double)(n > 1u ? n : 1u));
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j <= i; j++) {
            double v = (i == j) ? (2.5 + 0.5 * fabs(rand_f64(&st)))
                                : (rand_f64(&st) * scale);
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
    }
    // Guarantee strict positive definiteness across all sizes up to 6144:
    // diagonally dominant symmetric matrix with row off-diag sum < 0.25*sqrt(n).
    const double boost = 0.5 * sqrt((double)n) + 2.0;
    for (size_t i = 0u; i < n; i++) {
        a[i * n + i] += boost;
    }
}

static void fill_spd_f32(float *a, size_t n, uint64_t seed)
{
    uint64_t st = seed;
    const double scale = 0.25 / sqrt((double)(n > 1u ? n : 1u));
    const double boost = 0.5 * sqrt((double)n) + 2.0;
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j <= i; j++) {
            float v = (float)((i == j) ? (boost + 2.5 + 0.5 * fabs(rand_f64(&st)))
                                       : (rand_f64(&st) * scale));
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
    }
}

static void fill_general_f64(double *a, size_t m, size_t n, uint64_t seed)
{
    uint64_t st = seed;
    const double scale = 1.0 / sqrt((double)(m > 1u ? m : 1u));
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            double v = rand_f64(&st) * scale;
            if (i == j) {
                v += 1.5;
            }
            a[i * n + j] = v;
        }
    }
}

static void fill_general_f32(float *a, size_t m, size_t n, uint64_t seed)
{
    uint64_t st = seed;
    const double scale = 1.0 / sqrt((double)(m > 1u ? m : 1u));
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < n; j++) {
            double v = rand_f64(&st) * scale;
            if (i == j) {
                v += 1.5;
            }
            a[i * n + j] = (float)v;
        }
    }
}

static void fill_lower_tri_f64(double *a, size_t m, uint64_t seed)
{
    uint64_t st = seed;
    const double scale = 0.2 / sqrt((double)(m > 1u ? m : 1u));
    memset(a, 0, m * m * sizeof(double));
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < i; j++) {
            a[i * m + j] = rand_f64(&st) * scale;
        }
        const double sign = (xorshift64(&st) & 1u) ? 1.0 : -1.0;
        a[i * m + i] = sign * (2.0 + 0.5 * fabs(rand_f64(&st)));
    }
}

static void fill_lower_tri_f32(float *a, size_t m, uint64_t seed)
{
    uint64_t st = seed;
    const double scale = 0.2 / sqrt((double)(m > 1u ? m : 1u));
    memset(a, 0, m * m * sizeof(float));
    for (size_t i = 0u; i < m; i++) {
        for (size_t j = 0u; j < i; j++) {
            a[i * m + j] = (float)(rand_f64(&st) * scale);
        }
        const double sign = (xorshift64(&st) & 1u) ? 1.0 : -1.0;
        a[i * m + i] = (float)(sign * (2.0 + 0.5 * fabs(rand_f64(&st))));
    }
}

// ---------------------------------------------------------------------------
// Exact Infinity-Norm Backward Residual Checks (double accumulation)
// ---------------------------------------------------------------------------

static double inf_norm_f64(const double *a, size_t m, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < m; i++) {
        double sum = 0.0;
        for (size_t j = 0u; j < n; j++) {
            double v = fabs(a[i * n + j]);
            if (!isfinite(v)) {
                return INFINITY;
            }
            sum += v;
        }
        if (sum > mx) {
            mx = sum;
        }
    }
    return mx;
}

static double check_potrf_lower_f64(size_t n, const double *orig,
                                    const double *fac, double eps)
{
    double *l = (double *)calloc(n * n, sizeof(double));
    double *prod = (double *)malloc(n * n * sizeof(double));
    if (l == NULL || prod == NULL) {
        free(prod);
        free(l);
        return INFINITY;
    }
    for (size_t i = 0u; i < n; i++) {
        memcpy(l + i * n, fac + i * n, (i + 1u) * sizeof(double));
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)n, (int)n,
                1.0, l, (int)n, l, (int)n, 0.0, prod, (int)n);
    for (size_t i = 0u; i < n * n; i++) {
        prod[i] -= orig[i];
    }
    const double nr = inf_norm_f64(prod, n, n);
    const double na = inf_norm_f64(orig, n, n);
    free(prod);
    free(l);
    return nr / ((double)n * na * eps);
}

static double check_potrf_lower_f32(size_t n, const float *orig,
                                    const float *fac)
{
    double *od = (double *)malloc(n * n * sizeof(double));
    double *fd = (double *)malloc(n * n * sizeof(double));
    if (od == NULL || fd == NULL) {
        free(fd);
        free(od);
        return INFINITY;
    }
    for (size_t i = 0u; i < n * n; i++) {
        od[i] = (double)orig[i];
        fd[i] = (double)fac[i];
    }
    const double res = check_potrf_lower_f64(n, od, fd, ldexp(1.0, -23));
    free(fd);
    free(od);
    return res;
}

static double check_getrf_row_f64(size_t n, const double *orig,
                                  const double *fac, const int32_t *ipiv,
                                  double eps)
{
    double *pa = (double *)malloc(n * n * sizeof(double));
    double *lm = (double *)calloc(n * n, sizeof(double));
    double *um = (double *)calloc(n * n, sizeof(double));
    double *prod = (double *)malloc(n * n * sizeof(double));
    if (!pa || !lm || !um || !prod) {
        free(prod);
        free(um);
        free(lm);
        free(pa);
        return INFINITY;
    }
    memcpy(pa, orig, n * n * sizeof(double));
    for (size_t i = 0u; i < n; i++) {
        if (ipiv[i] < 0 || (size_t)ipiv[i] >= n) {
            free(prod);
            free(um);
            free(lm);
            free(pa);
            return INFINITY;
        }
        size_t p = (size_t)ipiv[i];
        if (p != i) {
            for (size_t j = 0u; j < n; j++) {
                double t = pa[i * n + j];
                pa[i * n + j] = pa[p * n + j];
                pa[p * n + j] = t;
            }
        }
    }
    for (size_t i = 0u; i < n; i++) {
        lm[i * n + i] = 1.0;
        for (size_t j = 0u; j < i; j++) {
            lm[i * n + j] = fac[i * n + j];
        }
        for (size_t j = i; j < n; j++) {
            um[i * n + j] = fac[i * n + j];
        }
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n,
                (int)n, 1.0, lm, (int)n, um, (int)n, 0.0, prod, (int)n);
    for (size_t i = 0u; i < n * n; i++) {
        prod[i] -= pa[i];
    }
    const double nr = inf_norm_f64(prod, n, n);
    const double na = inf_norm_f64(orig, n, n);
    free(prod);
    free(um);
    free(lm);
    free(pa);
    return nr / ((double)n * na * eps);
}

// Column-major LAPACK backward residual ||P_1based * A_col - L_col * U_col||.
static double check_getrf_col_f64(size_t n, const double *orig_col,
                                  const double *fac_col, const int *ipiv1,
                                  double eps)
{
    double *pa = (double *)malloc(n * n * sizeof(double));
    double *lm = (double *)calloc(n * n, sizeof(double));
    double *um = (double *)calloc(n * n, sizeof(double));
    double *prod = (double *)malloc(n * n * sizeof(double));
    if (!pa || !lm || !um || !prod) {
        free(prod);
        free(um);
        free(lm);
        free(pa);
        return INFINITY;
    }
    // Convert orig_col to row-major for standard row-swap and cblas_dgemm.
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            pa[i * n + j] = orig_col[j * n + i];
        }
    }
    const double na = inf_norm_f64(pa, n, n);
    for (size_t i = 0u; i < n; i++) {
        if (ipiv1[i] < 1 || (size_t)ipiv1[i] > n) {
            free(prod);
            free(um);
            free(lm);
            free(pa);
            return INFINITY;
        }
        size_t p = (size_t)(ipiv1[i] - 1);
        if (p != i) {
            for (size_t j = 0u; j < n; j++) {
                double t = pa[i * n + j];
                pa[i * n + j] = pa[p * n + j];
                pa[p * n + j] = t;
            }
        }
    }
    for (size_t i = 0u; i < n; i++) {
        lm[i * n + i] = 1.0;
        for (size_t j = 0u; j < i; j++) {
            lm[i * n + j] = fac_col[j * n + i];
        }
        for (size_t j = i; j < n; j++) {
            um[i * n + j] = fac_col[j * n + i];
        }
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n,
                (int)n, 1.0, lm, (int)n, um, (int)n, 0.0, prod, (int)n);
    for (size_t i = 0u; i < n * n; i++) {
        prod[i] -= pa[i];
    }
    const double nr = inf_norm_f64(prod, n, n);
    free(prod);
    free(um);
    free(lm);
    free(pa);
    return nr / ((double)n * na * eps);
}

static double check_getrf_row_f32(size_t n, const float *orig, const float *fac,
                                  const int32_t *ipiv)
{
    double *od = (double *)malloc(n * n * sizeof(double));
    double *fd = (double *)malloc(n * n * sizeof(double));
    if (!od || !fd) {
        free(fd);
        free(od);
        return INFINITY;
    }
    for (size_t i = 0u; i < n * n; i++) {
        od[i] = (double)orig[i];
        fd[i] = (double)fac[i];
    }
    const double res = check_getrf_row_f64(n, od, fd, ipiv, ldexp(1.0, -23));
    free(fd);
    free(od);
    return res;
}

static double check_getrf_col_f32(size_t n, const float *orig_col,
                                  const float *fac_col, const int *ipiv1)
{
    double *od = (double *)malloc(n * n * sizeof(double));
    double *fd = (double *)malloc(n * n * sizeof(double));
    if (!od || !fd) {
        free(fd);
        free(od);
        return INFINITY;
    }
    for (size_t i = 0u; i < n * n; i++) {
        od[i] = (double)orig_col[i];
        fd[i] = (double)fac_col[i];
    }
    const double res = check_getrf_col_f64(n, od, fd, ipiv1, ldexp(1.0, -23));
    free(fd);
    free(od);
    return res;
}

static double check_trsm_left_lower_f64(size_t m, size_t n, const double *a,
                                        const double *b_orig, const double *x,
                                        double eps)
{
    double *prod = (double *)malloc(m * n * sizeof(double));
    if (!prod) {
        return INFINITY;
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)n,
                (int)m, 1.0, a, (int)m, x, (int)n, 0.0, prod, (int)n);
    for (size_t i = 0u; i < m * n; i++) {
        prod[i] -= b_orig[i];
    }
    const double nr = inf_norm_f64(prod, m, n);
    const double na = inf_norm_f64(a, m, m);
    const double nx = inf_norm_f64(x, m, n);
    free(prod);
    return nr / ((double)m * na * nx * eps);
}

static double check_trsm_left_lower_f32(size_t m, size_t n, const float *a,
                                        const float *b_orig, const float *x)
{
    double *ad = (double *)malloc(m * m * sizeof(double));
    double *bd = (double *)malloc(m * n * sizeof(double));
    double *xd = (double *)malloc(m * n * sizeof(double));
    if (!ad || !bd || !xd) {
        free(xd);
        free(bd);
        free(ad);
        return INFINITY;
    }
    for (size_t i = 0u; i < m * m; i++) {
        ad[i] = (double)a[i];
    }
    for (size_t i = 0u; i < m * n; i++) {
        bd[i] = (double)b_orig[i];
        xd[i] = (double)x[i];
    }
    const double res =
        check_trsm_left_lower_f64(m, n, ad, bd, xd, ldexp(1.0, -23));
    free(xd);
    free(bd);
    free(ad);
    return res;
}

// ---------------------------------------------------------------------------
// Single-Call Execution Helpers (MPS Wait / .ev Spin-Wait / Accelerate / Ours)
// ---------------------------------------------------------------------------

static bm_status wait_mps_ev(vs_lapack_state *st, id<MTLCommandBuffer> cb,
                             uint64_t sig)
{
    const uint64_t t0 = bm_cpu_now_ns();
    while (st->ev.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - t0 > VS_LAPACK_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    atomic_thread_fence(memory_order_acquire);
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static void restore_input(vs_lapack_state *st, int side,
                          lapack_base_kind bkind)
{
    const size_t n = st->n;
    const size_t m = st->m;
    switch (st->kind) {
    case CASE_CPU_POTRF_F64:
        if (side == VS_OURS) {
            memcpy(st->d_a_ours, st->d_a_orig, n * n * sizeof(double));
        } else {
            memcpy(st->d_a_base, st->d_a_orig, n * n * sizeof(double));
        }
        break;
    case CASE_CPU_GETRF_F64:
        if (side == VS_OURS) {
            memcpy(st->d_a_ours, st->d_a_orig, n * n * sizeof(double));
        } else {
            memcpy(st->d_a_base, st->d_a_col_orig, n * n * sizeof(double));
        }
        break;
    case CASE_CPU_TRSM_F64:
        if (side == VS_OURS) {
            memcpy(st->d_b_ours, st->d_b_orig, m * n * sizeof(double));
        } else {
            memcpy(st->d_b_base, st->d_b_orig, m * n * sizeof(double));
        }
        break;
    case CASE_GPU_TRSM_F32:
        if (side == VS_OURS) {
            memcpy(st->f_b_ours.contents, st->f_b_src.contents,
                   m * n * sizeof(float));
        } else if (bkind == BASE_CBLAS_TRSM) {
            memcpy(st->f_b_acc, st->f_b_src.contents, m * n * sizeof(float));
        }
        break;
    case CASE_HETERO_POTRF_F32:
        if (side == VS_OURS) {
            memcpy(st->f_a_ours.contents, st->f_a_src.contents,
                   n * n * sizeof(float));
        } else if (bkind == BASE_ACCEL_NEW || bkind == BASE_ACCEL_LEGACY) {
            memcpy(st->f_a_acc, st->f_a_src.contents, n * n * sizeof(float));
        }
        break;
    case CASE_HETERO_GETRF_F32:
        if (side == VS_OURS) {
            memcpy(st->f_a_ours.contents, st->f_a_src.contents,
                   n * n * sizeof(float));
        } else if (bkind == BASE_ACCEL_NEW || bkind == BASE_ACCEL_LEGACY) {
            memcpy(st->f_a_acc, st->f_a_col_orig, n * n * sizeof(float));
        }
        break;
    }
}

static bm_status run_ours_once(vs_lapack_state *st)
{
    int32_t info = 0;
    bm_status rc = BM_OK;
    switch (st->kind) {
    case CASE_CPU_POTRF_F64:
        rc = bm_cpu_dpotrf(BM_LAPACK_LOWER, st->n, st->d_a_ours, st->n, &info,
                           0u);
        return (rc == BM_OK && info == 0) ? BM_OK : BM_ERR_GPU;
    case CASE_CPU_GETRF_F64:
        rc = bm_cpu_dgetrf(st->n, st->n, st->d_a_ours, st->n, st->ipiv_ours,
                           &info, 0u);
        return (rc == BM_OK && info == 0) ? BM_OK : BM_ERR_GPU;
    case CASE_CPU_TRSM_F64:
        return bm_cpu_dtrsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                            BM_LAPACK_NON_UNIT, st->m, st->n, 1.0, st->d_a_orig,
                            st->m, st->d_b_ours, st->n, 0u);
    case CASE_GPU_TRSM_F32:
        return bm_gpu_lapack_strsm(
            st->eng, BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
            BM_LAPACK_NON_UNIT, st->m, st->n, 1.0f,
            (__bridge void *)st->f_a_src, 0u, st->m,
            (__bridge void *)st->f_b_ours, 0u, st->n);
    case CASE_HETERO_POTRF_F32:
        rc = bm_gpu_lapack_spotrf(st->eng, BM_LAPACK_LOWER, st->n,
                                  (__bridge void *)st->f_a_ours, 0u, st->n,
                                  &info);
        return (rc == BM_OK && info == 0) ? BM_OK : BM_ERR_GPU;
    case CASE_HETERO_GETRF_F32:
        rc = bm_gpu_lapack_sgetrf(st->eng, st->n, st->n,
                                  (__bridge void *)st->f_a_ours, 0u, st->n,
                                  st->ipiv_ours, &info);
        return (rc == BM_OK && info == 0) ? BM_OK : BM_ERR_GPU;
    }
    return BM_ERR_ARG;
}

static bm_status run_base_once(vs_lapack_state *st, lapack_base_kind bkind)
{
    @autoreleasepool {
        char u_char = 'U';
        __LAPACK_int ni = (__LAPACK_int)st->n;
        __LAPACK_int ainfo = 0;
        int nleg = (int)st->n;
        int ileg = 0;

        switch (st->kind) {
        case CASE_CPU_POTRF_F64:
            if (bkind == BASE_ACCEL_NEW) {
                dpotrf_(&u_char, &ni, st->d_a_base, &ni, &ainfo);
                return ainfo == 0 ? BM_OK : BM_ERR_ARG;
            }
            if (st->leg_dpotrf != NULL) {
                st->leg_dpotrf(&u_char, &nleg, st->d_a_base, &nleg, &ileg);
                return ileg == 0 ? BM_OK : BM_ERR_ARG;
            }
            return BM_ERR_UNSUPPORTED;

        case CASE_CPU_GETRF_F64:
            if (bkind == BASE_ACCEL_NEW) {
                dgetrf_(&ni, &ni, st->d_a_base, &ni, st->ipiv_new, &ainfo);
                return ainfo == 0 ? BM_OK : BM_ERR_ARG;
            }
            if (st->leg_dgetrf != NULL) {
                st->leg_dgetrf(&nleg, &nleg, st->d_a_base, &nleg, st->ipiv_leg,
                               &ileg);
                return ileg == 0 ? BM_OK : BM_ERR_ARG;
            }
            return BM_ERR_UNSUPPORTED;

        case CASE_CPU_TRSM_F64:
            cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans,
                        CblasNonUnit, (int)st->m, (int)st->n, 1.0, st->d_a_orig,
                        (int)st->m, st->d_b_base, (int)st->n);
            return BM_OK;

        case CASE_GPU_TRSM_F32:
            if (bkind == BASE_CBLAS_TRSM) {
                cblas_strsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans,
                            CblasNonUnit, (int)st->m, (int)st->n, 1.0f,
                            (const float *)st->f_a_src.contents, (int)st->m,
                            st->f_b_acc, (int)st->n);
                return BM_OK;
            }
            {
                id<MTLCommandBuffer> cb = [st->queue commandBuffer];
                [st->mps_trsm encodeToCommandBuffer:cb
                                       sourceMatrix:st->mps_mA
                                rightHandSideMatrix:st->mps_mB
                                     solutionMatrix:st->mps_mX];
                if (bkind == BASE_MPS_EV) {
                    uint64_t sig = ++st->ev_sig;
                    [cb encodeSignalEvent:st->ev value:sig];
                    [cb commit];
                    return wait_mps_ev(st, cb, sig);
                }
                [cb commit];
                [cb waitUntilCompleted];
                return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU
                                                                : BM_OK;
            }

        case CASE_HETERO_POTRF_F32:
            if (bkind == BASE_ACCEL_NEW) {
                spotrf_(&u_char, &ni, st->f_a_acc, &ni, &ainfo);
                return ainfo == 0 ? BM_OK : BM_ERR_ARG;
            }
            if (bkind == BASE_ACCEL_LEGACY && st->leg_spotrf != NULL) {
                st->leg_spotrf(&u_char, &nleg, st->f_a_acc, &nleg, &ileg);
                return ileg == 0 ? BM_OK : BM_ERR_ARG;
            }
            if (bkind == BASE_MPS_WAIT || bkind == BASE_MPS_EV) {
                *(int32_t *)st->f_st_mps.contents = 0;
                id<MTLCommandBuffer> cb = [st->queue commandBuffer];
                [st->mps_chol encodeToCommandBuffer:cb
                                       sourceMatrix:st->mps_mA
                                       resultMatrix:st->mps_mR
                                             status:st->f_st_mps];
                if (bkind == BASE_MPS_EV) {
                    uint64_t sig = ++st->ev_sig;
                    [cb encodeSignalEvent:st->ev value:sig];
                    [cb commit];
                    bm_status ws = wait_mps_ev(st, cb, sig);
                    return (ws == BM_OK &&
                            *(const int32_t *)st->f_st_mps.contents == 0)
                               ? BM_OK
                               : BM_ERR_GPU;
                }
                [cb commit];
                [cb waitUntilCompleted];
                return (cb.status != MTLCommandBufferStatusError &&
                        *(const int32_t *)st->f_st_mps.contents == 0)
                           ? BM_OK
                           : BM_ERR_GPU;
            }
            return BM_ERR_UNSUPPORTED;

        case CASE_HETERO_GETRF_F32:
            if (bkind == BASE_ACCEL_NEW) {
                sgetrf_(&ni, &ni, st->f_a_acc, &ni, st->ipiv_new, &ainfo);
                return ainfo == 0 ? BM_OK : BM_ERR_ARG;
            }
            if (bkind == BASE_ACCEL_LEGACY && st->leg_sgetrf != NULL) {
                st->leg_sgetrf(&nleg, &nleg, st->f_a_acc, &nleg, st->ipiv_leg,
                               &ileg);
                return ileg == 0 ? BM_OK : BM_ERR_ARG;
            }
            if (bkind == BASE_MPS_WAIT || bkind == BASE_MPS_EV) {
                *(int32_t *)st->f_st_mps.contents = 0;
                id<MTLCommandBuffer> cb = [st->queue commandBuffer];
                [st->mps_lu encodeToCommandBuffer:cb
                                     sourceMatrix:st->mps_mA
                                     resultMatrix:st->mps_mR
                                     pivotIndices:st->mps_mP
                                           status:st->f_st_mps];
                if (bkind == BASE_MPS_EV) {
                    uint64_t sig = ++st->ev_sig;
                    [cb encodeSignalEvent:st->ev value:sig];
                    [cb commit];
                    bm_status ws = wait_mps_ev(st, cb, sig);
                    return (ws == BM_OK &&
                            *(const int32_t *)st->f_st_mps.contents == 0)
                               ? BM_OK
                               : BM_ERR_GPU;
                }
                [cb commit];
                [cb waitUntilCompleted];
                return (cb.status != MTLCommandBufferStatusError &&
                        *(const int32_t *)st->f_st_mps.contents == 0)
                           ? BM_OK
                           : BM_ERR_GPU;
            }
            return BM_ERR_UNSUPPORTED;
        }
        return BM_ERR_ARG;
    }
}

static double verify_ours(vs_lapack_state *st, int corrupt, double *limit_out)
{
    const double eps64 = ldexp(1.0, -52);
    switch (st->kind) {
    case CASE_CPU_POTRF_F64:
        *limit_out = 10.0;
        if (corrupt) {
            st->d_a_ours[0] = NAN;
        }
        return check_potrf_lower_f64(st->n, st->d_a_orig, st->d_a_ours, eps64);
    case CASE_CPU_GETRF_F64:
        *limit_out = 20.0;
        if (corrupt) {
            st->d_a_ours[0] = NAN;
        }
        return check_getrf_row_f64(st->n, st->d_a_orig, st->d_a_ours,
                                   st->ipiv_ours, eps64);
    case CASE_CPU_TRSM_F64:
        *limit_out = 10.0;
        if (corrupt) {
            st->d_b_ours[0] = NAN;
        }
        return check_trsm_left_lower_f64(st->m, st->n, st->d_a_orig,
                                         st->d_b_orig, st->d_b_ours, eps64);
    case CASE_GPU_TRSM_F32:
        *limit_out = 10.0;
        if (corrupt) {
            ((float *)st->f_b_ours.contents)[0] = NAN;
        }
        return check_trsm_left_lower_f32(
            st->m, st->n, (const float *)st->f_a_src.contents,
            (const float *)st->f_b_src.contents,
            (const float *)st->f_b_ours.contents);
    case CASE_HETERO_POTRF_F32:
        *limit_out = 10.0;
        if (corrupt) {
            ((float *)st->f_a_ours.contents)[0] = NAN;
        }
        return check_potrf_lower_f32(st->n, (const float *)st->f_a_src.contents,
                                     (const float *)st->f_a_ours.contents);
    case CASE_HETERO_GETRF_F32:
        *limit_out = 20.0;
        if (corrupt) {
            ((float *)st->f_a_ours.contents)[0] = NAN;
        }
        return check_getrf_row_f32(st->n, (const float *)st->f_a_src.contents,
                                   (const float *)st->f_a_ours.contents,
                                   st->ipiv_ours);
    }
    *limit_out = 10.0;
    return INFINITY;
}

static double verify_base(vs_lapack_state *st, lapack_base_kind bkind,
                          int corrupt, double *limit_out)
{
    const double eps64 = ldexp(1.0, -52);
    switch (st->kind) {
    case CASE_CPU_POTRF_F64:
        *limit_out = 10.0;
        if (corrupt) {
            st->d_a_base[0] = NAN;
        }
        return check_potrf_lower_f64(st->n, st->d_a_orig, st->d_a_base, eps64);
    case CASE_CPU_GETRF_F64: {
        *limit_out = 20.0;
        if (corrupt) {
            st->d_a_base[0] = NAN;
        }
        int *ipiv_tmp = (int *)malloc(st->n * sizeof(int));
        if (!ipiv_tmp) {
            return INFINITY;
        }
        for (size_t i = 0u; i < st->n; i++) {
            ipiv_tmp[i] =
                (bkind == BASE_ACCEL_NEW) ? (int)st->ipiv_new[i] : st->ipiv_leg[i];
        }
        double r = check_getrf_col_f64(st->n, st->d_a_col_orig, st->d_a_base,
                                       ipiv_tmp, eps64);
        free(ipiv_tmp);
        return r;
    }
    case CASE_CPU_TRSM_F64:
        *limit_out = 10.0;
        if (corrupt) {
            st->d_b_base[0] = NAN;
        }
        return check_trsm_left_lower_f64(st->m, st->n, st->d_a_orig,
                                         st->d_b_orig, st->d_b_base, eps64);
    case CASE_GPU_TRSM_F32:
        *limit_out = 10.0;
        if (bkind == BASE_CBLAS_TRSM) {
            if (corrupt) {
                st->f_b_acc[0] = NAN;
            }
            return check_trsm_left_lower_f32(
                st->m, st->n, (const float *)st->f_a_src.contents,
                (const float *)st->f_b_src.contents, st->f_b_acc);
        }
        if (corrupt) {
            ((float *)st->f_b_mps.contents)[0] = NAN;
        }
        return check_trsm_left_lower_f32(
            st->m, st->n, (const float *)st->f_a_src.contents,
            (const float *)st->f_b_src.contents,
            (const float *)st->f_b_mps.contents);
    case CASE_HETERO_POTRF_F32:
        *limit_out = 10.0;
        if (bkind == BASE_ACCEL_NEW || bkind == BASE_ACCEL_LEGACY) {
            if (corrupt) {
                st->f_a_acc[0] = NAN;
            }
            return check_potrf_lower_f32(
                st->n, (const float *)st->f_a_src.contents, st->f_a_acc);
        }
        if (corrupt) {
            ((float *)st->f_a_mps.contents)[0] = NAN;
        }
        return check_potrf_lower_f32(st->n, (const float *)st->f_a_src.contents,
                                     (const float *)st->f_a_mps.contents);
    case CASE_HETERO_GETRF_F32:
        *limit_out = 20.0;
        if (bkind == BASE_ACCEL_NEW || bkind == BASE_ACCEL_LEGACY) {
            if (corrupt) {
                st->f_a_acc[0] = NAN;
            }
            int *ipiv_tmp = (int *)malloc(st->n * sizeof(int));
            if (!ipiv_tmp) {
                return INFINITY;
            }
            for (size_t i = 0u; i < st->n; i++) {
                ipiv_tmp[i] = (bkind == BASE_ACCEL_NEW) ? (int)st->ipiv_new[i]
                                                        : st->ipiv_leg[i];
            }
            double r = check_getrf_col_f32(st->n, st->f_a_col_orig, st->f_a_acc,
                                           ipiv_tmp);
            free(ipiv_tmp);
            return r;
        }
        if (corrupt) {
            ((float *)st->f_a_mps.contents)[0] = NAN;
        }
        return check_getrf_row_f32(st->n, (const float *)st->f_a_src.contents,
                                   (const float *)st->f_a_mps.contents,
                                   (const int32_t *)st->f_piv_mps.contents);
    }
    *limit_out = 10.0;
    return INFINITY;
}

static bm_status vs_lapack_sample(void *vstate, int side, uint32_t calls,
                                  uint64_t *ns)
{
    vs_lapack_state *st = (vs_lapack_state *)vstate;
    uint64_t total = 0ull;
    for (uint32_t c = 0u; c < calls; c++) {
        restore_input(st, side, st->base_kind);
        const uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = (side == VS_OURS) ? run_ours_once(st)
                                         : run_base_once(st, st->base_kind);
        const uint64_t dt = bm_cpu_now_ns() - t0;
        if (rc != BM_OK) {
            return rc;
        }
        total += dt;
    }
    *ns = total;
    return BM_OK;
}

static void vs_lapack_release(void *vstate)
{
    if (vstate == NULL) {
        return;
    }
    vs_lapack_state *st = (vs_lapack_state *)vstate;
    @autoreleasepool {
        bm_gpu_lapack_free(st->eng);
        free(st->d_a_orig);
        free(st->d_a_col_orig);
        free(st->d_a_ours);
        free(st->d_a_base);
        free(st->d_b_orig);
        free(st->d_b_ours);
        free(st->d_b_base);
        free(st->f_a_col_orig);
        free(st->f_a_acc);
        free(st->f_b_acc);
        free(st->ipiv_ours);
        free(st->ipiv_new);
        free(st->ipiv_leg);
        st->f_a_src = nil;
        st->f_a_ours = nil;
        st->f_a_mps = nil;
        st->f_b_src = nil;
        st->f_b_ours = nil;
        st->f_b_mps = nil;
        st->f_piv_mps = nil;
        st->f_st_mps = nil;
        st->mps_mA = nil;
        st->mps_mR = nil;
        st->mps_mB = nil;
        st->mps_mX = nil;
        st->mps_mP = nil;
        st->mps_trsm = nil;
        st->mps_chol = nil;
        st->mps_lu = nil;
        st->ev = nil;
        st->queue = nil;
        st->dev = nil;
        free(st);
    }
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint64_t trial_base(vs_lapack_state *st, lapack_base_kind bkind,
                           int *ok_out)
{
    *ok_out = 0;
    restore_input(st, VS_BASE, bkind);
    if (run_base_once(st, bkind) != BM_OK) {
        return UINT64_MAX;
    }
    double lim = 10.0;
    double res = verify_base(st, bkind, 0, &lim);
    if (!isfinite(res) || res > lim) {
        return UINT64_MAX;
    }
    *ok_out = 1;

    uint64_t times[5];
    const int ntrials = (st->n >= 4096u || st->m >= 4096u) ? 3 : 5;
    for (int t = 0; t < ntrials; t++) {
        restore_input(st, VS_BASE, bkind);
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_base_once(st, bkind);
        uint64_t dt = bm_cpu_now_ns() - t0;
        if (rc != BM_OK) {
            *ok_out = 0;
            return UINT64_MAX;
        }
        times[t] = dt;
    }
    qsort(times, (size_t)ntrials, sizeof times[0], cmp_u64);
    return times[ntrials / 2];
}

bm_status vs_lapack_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);

    lapack_case_kind kind;
    int need_2d = 0;
    if (strcmp(request->name, "cpu.potrf.f64") == 0) {
        kind = CASE_CPU_POTRF_F64;
    } else if (strcmp(request->name, "cpu.getrf.f64") == 0) {
        kind = CASE_CPU_GETRF_F64;
    } else if (strcmp(request->name, "cpu.trsm.f64") == 0) {
        kind = CASE_CPU_TRSM_F64;
        need_2d = 1;
    } else if (strcmp(request->name, "gpu.trsm.f32") == 0) {
        kind = CASE_GPU_TRSM_F32;
        need_2d = 1;
    } else if (strcmp(request->name, "lapack.hetero.potrf.f32") == 0) {
        kind = CASE_HETERO_POTRF_F32;
    } else if (strcmp(request->name, "lapack.hetero.getrf.f32") == 0) {
        kind = CASE_HETERO_GETRF_F32;
    } else {
        snprintf(message, message_size, "unknown LAPACK case %s",
                 request->name);
        return BM_ERR_ARG;
    }

    size_t m = 0u, n = 0u;
    if (need_2d) {
        if (request->dim_count == 1) {
            m = (size_t)request->dims[0];
            n = m;
        } else if (request->dim_count == 2) {
            m = (size_t)request->dims[0];
            n = (size_t)request->dims[1];
        } else {
            snprintf(message, message_size, "expected M or MxN for %s",
                     request->name);
            return BM_ERR_ARG;
        }
    } else {
        if (request->dim_count != 1) {
            snprintf(message, message_size, "expected N for %s", request->name);
            return BM_ERR_ARG;
        }
        m = (size_t)request->dims[0];
        n = m;
    }
    if (m == 0u || n == 0u) {
        snprintf(message, message_size, "dimensions must be positive");
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        vs_lapack_state *st = (vs_lapack_state *)calloc(1u, sizeof *st);
        if (st == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        st->kind = kind;
        st->m = m;
        st->n = n;
        st->corrupt = request->corrupt;
        st->leg_dpotrf = (legacy_dpotrf_fn)dlsym(RTLD_DEFAULT, "dpotrf_");
        st->leg_spotrf = (legacy_spotrf_fn)dlsym(RTLD_DEFAULT, "spotrf_");
        st->leg_dgetrf = (legacy_dgetrf_fn)dlsym(RTLD_DEFAULT, "dgetrf_");
        st->leg_sgetrf = (legacy_sgetrf_fn)dlsym(RTLD_DEFAULT, "sgetrf_");

        const int is_gpu_case =
            (kind == CASE_GPU_TRSM_F32 || kind == CASE_HETERO_POTRF_F32 ||
             kind == CASE_HETERO_GETRF_F32);
        if (is_gpu_case) {
            st->dev = MTLCreateSystemDefaultDevice();
            if (st->dev == nil) {
                vs_lapack_release(st);
                snprintf(message, message_size, "no Metal device available");
                return BM_ERR_METAL;
            }
            st->queue = [st->dev newCommandQueue];
            st->ev = [st->dev newSharedEvent];
            if (st->queue == nil || st->ev == nil) {
                vs_lapack_release(st);
                snprintf(message, message_size,
                         "failed to create Metal queue or shared event");
                return BM_ERR_METAL;
            }
            const bm_lapack_exec exec_mode =
                (kind == CASE_GPU_TRSM_F32) ? BM_LAPACK_GPU : BM_LAPACK_HETERO;
            bm_status cst = bm_gpu_lapack_create(
                (__bridge void *)st->dev, (__bridge void *)st->queue, exec_mode,
                &st->eng, message, message_size);
            if (cst != BM_OK) {
                vs_lapack_release(st);
                return cst;
            }
        }

        // Allocate and initialize immutable inputs & per-side workspaces.
        if (kind == CASE_CPU_POTRF_F64) {
            st->d_a_orig = (double *)malloc(n * n * sizeof(double));
            st->d_a_ours = (double *)malloc(n * n * sizeof(double));
            st->d_a_base = (double *)malloc(n * n * sizeof(double));
            if (!st->d_a_orig || !st->d_a_ours || !st->d_a_base) {
                vs_lapack_release(st);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            fill_spd_f64(st->d_a_orig, n, 1001ULL + n);
            pair->flops = (double)n * (double)n * (double)n / 3.0;
            pair->bytes = (double)n * (double)n * sizeof(double);
        } else if (kind == CASE_CPU_GETRF_F64) {
            st->d_a_orig = (double *)malloc(n * n * sizeof(double));
            st->d_a_col_orig = (double *)malloc(n * n * sizeof(double));
            st->d_a_ours = (double *)malloc(n * n * sizeof(double));
            st->d_a_base = (double *)malloc(n * n * sizeof(double));
            st->ipiv_ours = (int32_t *)malloc(n * sizeof(int32_t));
            st->ipiv_new = (__LAPACK_int *)malloc(n * sizeof(__LAPACK_int));
            st->ipiv_leg = (int *)malloc(n * sizeof(int));
            if (!st->d_a_orig || !st->d_a_col_orig || !st->d_a_ours ||
                !st->d_a_base || !st->ipiv_ours || !st->ipiv_new ||
                !st->ipiv_leg) {
                vs_lapack_release(st);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            fill_general_f64(st->d_a_orig, n, n, 2001ULL + n);
            for (size_t i = 0u; i < n; i++) {
                for (size_t j = 0u; j < n; j++) {
                    st->d_a_col_orig[j * n + i] = st->d_a_orig[i * n + j];
                }
            }
            pair->flops = 2.0 * (double)n * (double)n * (double)n / 3.0;
            pair->bytes = (double)n * (double)n * sizeof(double);
        } else if (kind == CASE_CPU_TRSM_F64) {
            st->d_a_orig = (double *)malloc(m * m * sizeof(double));
            st->d_b_orig = (double *)malloc(m * n * sizeof(double));
            st->d_b_ours = (double *)malloc(m * n * sizeof(double));
            st->d_b_base = (double *)malloc(m * n * sizeof(double));
            if (!st->d_a_orig || !st->d_b_orig || !st->d_b_ours ||
                !st->d_b_base) {
                vs_lapack_release(st);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            fill_lower_tri_f64(st->d_a_orig, m, 3001ULL + m);
            fill_general_f64(st->d_b_orig, m, n, 3501ULL + m * 17u + n);
            pair->flops = (double)m * (double)m * (double)n;
            pair->bytes = ((double)m * (double)m * 0.5 +
                           2.0 * (double)m * (double)n) *
                          sizeof(double);
        } else if (kind == CASE_GPU_TRSM_F32) {
            st->f_a_src = [st->dev newBufferWithLength:m * m * sizeof(float)
                                               options:MTLResourceStorageModeShared];
            st->f_b_src = [st->dev newBufferWithLength:m * n * sizeof(float)
                                               options:MTLResourceStorageModeShared];
            st->f_b_ours = [st->dev newBufferWithLength:m * n * sizeof(float)
                                                options:MTLResourceStorageModeShared];
            st->f_b_mps = [st->dev newBufferWithLength:m * n * sizeof(float)
                                               options:MTLResourceStorageModeShared];
            st->f_b_acc = (float *)malloc(m * n * sizeof(float));
            if (!st->f_a_src || !st->f_b_src || !st->f_b_ours || !st->f_b_mps ||
                !st->f_b_acc) {
                vs_lapack_release(st);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            fill_lower_tri_f32((float *)st->f_a_src.contents, m, 4001ULL + m);
            fill_general_f32((float *)st->f_b_src.contents, m, n,
                             4501ULL + m * 17u + n);
            MPSMatrixDescriptor *ad =
                [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                      columns:m
                                                     rowBytes:m * sizeof(float)
                                                     dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor *bd =
                [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                      columns:n
                                                     rowBytes:n * sizeof(float)
                                                     dataType:MPSDataTypeFloat32];
            st->mps_mA = [[MPSMatrix alloc] initWithBuffer:st->f_a_src
                                                descriptor:ad];
            st->mps_mB = [[MPSMatrix alloc] initWithBuffer:st->f_b_src
                                                descriptor:bd];
            st->mps_mX = [[MPSMatrix alloc] initWithBuffer:st->f_b_mps
                                                descriptor:bd];
            st->mps_trsm = [[MPSMatrixSolveTriangular alloc]
                initWithDevice:st->dev
                         right:NO
                         upper:NO
                     transpose:NO
                          unit:NO
                         order:m
           numberOfRightHandSides:n
                         alpha:1.0];
            pair->flops = (double)m * (double)m * (double)n;
            pair->bytes = ((double)m * (double)m * 0.5 +
                           2.0 * (double)m * (double)n) *
                          sizeof(float);
        } else if (kind == CASE_HETERO_POTRF_F32) {
            st->f_a_src = [st->dev newBufferWithLength:n * n * sizeof(float)
                                               options:MTLResourceStorageModeShared];
            st->f_a_ours = [st->dev newBufferWithLength:n * n * sizeof(float)
                                                options:MTLResourceStorageModeShared];
            st->f_a_mps = [st->dev newBufferWithLength:n * n * sizeof(float)
                                               options:MTLResourceStorageModeShared];
            st->f_st_mps =
                [st->dev newBufferWithLength:sizeof(int32_t)
                                     options:MTLResourceStorageModeShared];
            st->f_a_acc = (float *)malloc(n * n * sizeof(float));
            if (!st->f_a_src || !st->f_a_ours || !st->f_a_mps ||
                !st->f_st_mps || !st->f_a_acc) {
                vs_lapack_release(st);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            fill_spd_f32((float *)st->f_a_src.contents, n, 5001ULL + n);
            MPSMatrixDescriptor *ad =
                [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                      columns:n
                                                     rowBytes:n * sizeof(float)
                                                     dataType:MPSDataTypeFloat32];
            st->mps_mA = [[MPSMatrix alloc] initWithBuffer:st->f_a_src
                                                descriptor:ad];
            st->mps_mR = [[MPSMatrix alloc] initWithBuffer:st->f_a_mps
                                                descriptor:ad];
            st->mps_chol =
                [[MPSMatrixDecompositionCholesky alloc] initWithDevice:st->dev
                                                                 lower:YES
                                                                 order:n];
            pair->flops = (double)n * (double)n * (double)n / 3.0;
            pair->bytes = (double)n * (double)n * sizeof(float);
        } else {
            st->f_a_src = [st->dev newBufferWithLength:n * n * sizeof(float)
                                               options:MTLResourceStorageModeShared];
            st->f_a_ours = [st->dev newBufferWithLength:n * n * sizeof(float)
                                                options:MTLResourceStorageModeShared];
            st->f_a_mps = [st->dev newBufferWithLength:n * n * sizeof(float)
                                               options:MTLResourceStorageModeShared];
            st->f_piv_mps =
                [st->dev newBufferWithLength:n * sizeof(uint32_t)
                                     options:MTLResourceStorageModeShared];
            st->f_st_mps =
                [st->dev newBufferWithLength:sizeof(int32_t)
                                     options:MTLResourceStorageModeShared];
            st->f_a_col_orig = (float *)malloc(n * n * sizeof(float));
            st->f_a_acc = (float *)malloc(n * n * sizeof(float));
            st->ipiv_ours = (int32_t *)malloc(n * sizeof(int32_t));
            st->ipiv_new = (__LAPACK_int *)malloc(n * sizeof(__LAPACK_int));
            st->ipiv_leg = (int *)malloc(n * sizeof(int));
            if (!st->f_a_src || !st->f_a_ours || !st->f_a_mps ||
                !st->f_piv_mps || !st->f_st_mps || !st->f_a_col_orig ||
                !st->f_a_acc || !st->ipiv_ours || !st->ipiv_new ||
                !st->ipiv_leg) {
                vs_lapack_release(st);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            float *srcp = (float *)st->f_a_src.contents;
            fill_general_f32(srcp, n, n, 6001ULL + n);
            for (size_t i = 0u; i < n; i++) {
                for (size_t j = 0u; j < n; j++) {
                    st->f_a_col_orig[j * n + i] = srcp[i * n + j];
                }
            }
            MPSMatrixDescriptor *ad =
                [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                                      columns:n
                                                     rowBytes:n * sizeof(float)
                                                     dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor *pd =
                [MPSMatrixDescriptor matrixDescriptorWithRows:1
                                                      columns:n
                                                     rowBytes:n * sizeof(uint32_t)
                                                     dataType:MPSDataTypeUInt32];
            st->mps_mA = [[MPSMatrix alloc] initWithBuffer:st->f_a_src
                                                descriptor:ad];
            st->mps_mR = [[MPSMatrix alloc] initWithBuffer:st->f_a_mps
                                                descriptor:ad];
            st->mps_mP = [[MPSMatrix alloc] initWithBuffer:st->f_piv_mps
                                                descriptor:pd];
            st->mps_lu = [[MPSMatrixDecompositionLU alloc] initWithDevice:st->dev
                                                                     rows:n
                                                                  columns:n];
            pair->flops = 2.0 * (double)n * (double)n * (double)n / 3.0;
            pair->bytes = (double)n * (double)n * sizeof(float);
        }

        // Run and verify our implementation once (applying --corrupt ours if requested).
        restore_input(st, VS_OURS, BASE_ACCEL_NEW);
        bm_status ost = run_ours_once(st);
        double olim = 10.0;
        double ores =
            (ost == BM_OK)
                ? verify_ours(st, request->corrupt == VS_OURS, &olim)
                : INFINITY;
        pair->check_pass[VS_OURS] = (ost == BM_OK && isfinite(ores) &&
                                     ores <= olim);
        snprintf(pair->check[VS_OURS], sizeof pair->check[VS_OURS],
                 "resid=%.3g (limit %.0f)", ores, olim);

        // Trial all candidate Apple baselines and pick the fastest passing one.
        typedef struct {
            lapack_base_kind kind;
            const char *name;
        } lapack_cand;
        lapack_cand cands[4];
        int ncands = 0;
        if (kind == CASE_CPU_POTRF_F64) {
            cands[ncands++] = (lapack_cand){BASE_ACCEL_NEW, "dpotrf$NEWLAPACK"};
            if (st->leg_dpotrf != NULL) {
                cands[ncands++] = (lapack_cand){BASE_ACCEL_LEGACY, "dpotrf_"};
            }
        } else if (kind == CASE_CPU_GETRF_F64) {
            cands[ncands++] = (lapack_cand){BASE_ACCEL_NEW, "dgetrf$NEWLAPACK"};
            if (st->leg_dgetrf != NULL) {
                cands[ncands++] = (lapack_cand){BASE_ACCEL_LEGACY, "dgetrf_"};
            }
        } else if (kind == CASE_CPU_TRSM_F64) {
            cands[ncands++] = (lapack_cand){BASE_CBLAS_TRSM, "cblas_dtrsm"};
        } else if (kind == CASE_GPU_TRSM_F32) {
            cands[ncands++] = (lapack_cand){BASE_MPS_EV, "mps.trsm.ev"};
            cands[ncands++] = (lapack_cand){BASE_MPS_WAIT, "mps.trsm.wait"};
            cands[ncands++] = (lapack_cand){BASE_CBLAS_TRSM, "cblas_strsm"};
        } else if (kind == CASE_HETERO_POTRF_F32) {
            cands[ncands++] = (lapack_cand){BASE_ACCEL_NEW, "spotrf$NEWLAPACK"};
            if (st->leg_spotrf != NULL) {
                cands[ncands++] = (lapack_cand){BASE_ACCEL_LEGACY, "spotrf_"};
            }
            cands[ncands++] = (lapack_cand){BASE_MPS_EV, "mps.potrf.ev"};
            cands[ncands++] = (lapack_cand){BASE_MPS_WAIT, "mps.potrf.wait"};
        } else {
            cands[ncands++] = (lapack_cand){BASE_ACCEL_NEW, "sgetrf$NEWLAPACK"};
            if (st->leg_sgetrf != NULL) {
                cands[ncands++] = (lapack_cand){BASE_ACCEL_LEGACY, "sgetrf_"};
            }
            cands[ncands++] = (lapack_cand){BASE_MPS_EV, "mps.getrf.ev"};
            cands[ncands++] = (lapack_cand){BASE_MPS_WAIT, "mps.getrf.wait"};
        }

        uint64_t best_ns = UINT64_MAX;
        int best_idx = -1;
        size_t tpos = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < ncands; ci++) {
            int ok = 0;
            uint64_t ns = trial_base(st, cands[ci].kind, &ok);
            size_t rem = sizeof pair->trials - tpos;
            if (rem > 1u) {
                int w = ok ? snprintf(pair->trials + tpos, rem, "%s%s=%.0f",
                                      tpos ? " " : "", cands[ci].name,
                                      (double)ns)
                           : snprintf(pair->trials + tpos, rem, "%s%s=FAIL",
                                      tpos ? " " : "", cands[ci].name);
                if (w > 0) {
                    tpos += (size_t)w < rem ? (size_t)w : (rem - 1u);
                }
            }
            if (ok && ns < best_ns) {
                best_ns = ns;
                best_idx = ci;
            }
        }
        if (best_idx < 0) {
            best_idx = 0;
        }
        st->base_kind = cands[best_idx].kind;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 cands[best_idx].name);

        // Final verification pass on the winning base (applying --corrupt base).
        restore_input(st, VS_BASE, st->base_kind);
        bm_status bst = run_base_once(st, st->base_kind);
        double blim = 10.0;
        double bres =
            (bst == BM_OK)
                ? verify_base(st, st->base_kind, request->corrupt == VS_BASE,
                              &blim)
                : INFINITY;
        pair->check_pass[VS_BASE] = (bst == BM_OK && isfinite(bres) &&
                                     bres <= blim);
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE],
                 "resid=%.3g (limit %.0f)", bres, blim);

        // One call per hot sample for medium/large matrices; batch tiny ones.
        const size_t maxd = m > n ? m : n;
        pair->calls = (maxd <= 128u) ? 4u : ((maxd <= 256u) ? 2u : 1u);
        pair->state = st;
        pair->sample = vs_lapack_sample;
        pair->release = vs_lapack_release;
        return BM_OK;
    }
}
