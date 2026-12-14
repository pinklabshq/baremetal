// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/solver.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define SOLVER_VS_TRIAL_SAMPLES 3
#define SOLVER_VS_MAX_CANDS 4

typedef enum solver_vs_kind {
    SVS_CPU_PCG_F64 = 0,
    SVS_GPU_PCG_F32 = 1,
    SVS_HETERO_PCG_F64 = 2,
    SVS_GPU_BICG_F32 = 3,
    SVS_GPU_GMRES_F32 = 4,
    SVS_CPU_BICG_F64 = 5,
} solver_vs_kind;

typedef enum solver_cand_kind {
    SCAND_CG_ORD = 0,
    SCAND_CG_SYM = 1,
    SCAND_GMRES_30 = 2,
    SCAND_DQGMRES_30 = 3,
    SCAND_DQGMRES_16 = 4,
} solver_cand_kind;

static id<MTLDevice> g_svs_dev;
static id<MTLCommandQueue> g_svs_q;

static bm_status open_svs_metal(char *message, size_t message_size)
{
    if (g_svs_dev != nil) {
        return BM_OK;
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (q == nil) {
        snprintf(message, message_size, "Metal refused command queue");
        return BM_ERR_METAL;
    }
    g_svs_dev = dev;
    g_svs_q = q;
    return BM_OK;
}

static uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static void silent_sparse_err(const char *msg)
{
    (void)msg;
}

// ---------------------------------------------------------------------------
// Deterministic 3D PDE / Advection-Diffusion CSR + CSC Matrix Builders
// ---------------------------------------------------------------------------

typedef struct svs_csr {
    uint32_t n;
    uint32_t nnz;
    uint32_t *rp;
    uint32_t *ci;
    double *val64;
    float *val32;
} svs_csr;

static void svs_csr_free(svs_csr *m)
{
    free(m->rp);
    free(m->ci);
    free(m->val64);
    free(m->val32);
    memset(m, 0, sizeof *m);
}

static bm_status build_3d_7pt(uint32_t nx, uint32_t ny, uint32_t nz, double kx,
                              double ky, double kz, double ax, double ay,
                              double az, double shift, int is_f64, svs_csr *out)
{
    memset(out, 0, sizeof *out);
    uint64_t n64 = (uint64_t)nx * ny * nz;
    if (n64 == 0ull || n64 > UINT32_MAX / 7u) {
        return BM_ERR_RANGE;
    }
    const uint32_t n = (uint32_t)n64;
    const size_t cap = (size_t)n * 7u;
    out->n = n;
    out->rp = malloc(((size_t)n + 1u) * sizeof(uint32_t));
    out->ci = malloc(cap * sizeof(uint32_t));
    if (is_f64) {
        out->val64 = malloc(cap * sizeof(double));
    } else {
        out->val32 = malloc(cap * sizeof(float));
    }
    if (!out->rp || !out->ci || (is_f64 ? !out->val64 : !out->val32)) {
        svs_csr_free(out);
        return BM_ERR_MEMORY;
    }

    const uint32_t stride_z = nx * ny;
    uint32_t nnz = 0u;
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                const uint32_t r = z * stride_z + y * nx + x;
                out->rp[r] = nnz;
                // Spatially varying anisotropic diagonal exercises Jacobi
                // preconditioning honestly on both sides.
                const double diag =
                    2.0 * (kx + ky + kz) + fabs(ax) + fabs(ay) + fabs(az) +
                    shift + 0.5 * (double)((x + 3u * y + 5u * z) & 7u);
                if (z > 0u) {
                    double w = -kz - (az > 0.0 ? az : 0.0);
                    out->ci[nnz] = r - stride_z;
                    if (is_f64) {
                        out->val64[nnz] = w;
                    } else {
                        out->val32[nnz] = (float)w;
                    }
                    nnz++;
                }
                if (y > 0u) {
                    double w = -ky - (ay > 0.0 ? ay : 0.0);
                    out->ci[nnz] = r - nx;
                    if (is_f64) {
                        out->val64[nnz] = w;
                    } else {
                        out->val32[nnz] = (float)w;
                    }
                    nnz++;
                }
                if (x > 0u) {
                    double w = -kx - (ax > 0.0 ? ax : 0.0);
                    out->ci[nnz] = r - 1u;
                    if (is_f64) {
                        out->val64[nnz] = w;
                    } else {
                        out->val32[nnz] = (float)w;
                    }
                    nnz++;
                }
                out->ci[nnz] = r;
                if (is_f64) {
                    out->val64[nnz] = diag;
                } else {
                    out->val32[nnz] = (float)diag;
                }
                nnz++;
                if (x + 1u < nx) {
                    double w = -kx + (ax < 0.0 ? ax : 0.0);
                    out->ci[nnz] = r + 1u;
                    if (is_f64) {
                        out->val64[nnz] = w;
                    } else {
                        out->val32[nnz] = (float)w;
                    }
                    nnz++;
                }
                if (y + 1u < ny) {
                    double w = -ky + (ay < 0.0 ? ay : 0.0);
                    out->ci[nnz] = r + nx;
                    if (is_f64) {
                        out->val64[nnz] = w;
                    } else {
                        out->val32[nnz] = (float)w;
                    }
                    nnz++;
                }
                if (z + 1u < nz) {
                    double w = -kz + (az < 0.0 ? az : 0.0);
                    out->ci[nnz] = r + stride_z;
                    if (is_f64) {
                        out->val64[nnz] = w;
                    } else {
                        out->val32[nnz] = (float)w;
                    }
                    nnz++;
                }
            }
        }
    }
    out->rp[n] = nnz;
    out->nnz = nnz;
    return BM_OK;
}

static bm_status build_3d_27pt(uint32_t nx, uint32_t ny, uint32_t nz,
                               double shift, int is_f64, svs_csr *out)
{
    memset(out, 0, sizeof *out);
    uint64_t n64 = (uint64_t)nx * ny * nz;
    if (n64 == 0ull || n64 > UINT32_MAX / 27u) {
        return BM_ERR_RANGE;
    }
    const uint32_t n = (uint32_t)n64;
    const size_t cap = (size_t)n * 27u;
    out->n = n;
    out->rp = malloc(((size_t)n + 1u) * sizeof(uint32_t));
    out->ci = malloc(cap * sizeof(uint32_t));
    if (is_f64) {
        out->val64 = malloc(cap * sizeof(double));
    } else {
        out->val32 = malloc(cap * sizeof(float));
    }
    if (!out->rp || !out->ci || (is_f64 ? !out->val64 : !out->val32)) {
        svs_csr_free(out);
        return BM_ERR_MEMORY;
    }

    const uint32_t stride_z = nx * ny;
    uint32_t nnz = 0u;
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                const uint32_t r = z * stride_z + y * nx + x;
                out->rp[r] = nnz;
                uint32_t diag_p = nnz;
                double off_sum = 0.0;
                for (int dz = -1; dz <= 1; dz++) {
                    int zz = (int)z + dz;
                    if (zz < 0 || zz >= (int)nz) {
                        continue;
                    }
                    for (int dy = -1; dy <= 1; dy++) {
                        int yy = (int)y + dy;
                        if (yy < 0 || yy >= (int)ny) {
                            continue;
                        }
                        for (int dx = -1; dx <= 1; dx++) {
                            int xx = (int)x + dx;
                            if (xx < 0 || xx >= (int)nx) {
                                continue;
                            }
                            uint32_t c = (uint32_t)zz * stride_z +
                                         (uint32_t)yy * nx + (uint32_t)xx;
                            int dist = abs(dx) + abs(dy) + abs(dz);
                            out->ci[nnz] = c;
                            if (dist == 0) {
                                diag_p = nnz;
                            } else {
                                double w = (dist == 1)
                                               ? -1.0
                                               : ((dist == 2) ? -0.25 : -0.0625);
                                if (is_f64) {
                                    out->val64[nnz] = w;
                                } else {
                                    out->val32[nnz] = (float)w;
                                }
                                off_sum += -w;
                            }
                            nnz++;
                        }
                    }
                }
                double dv = off_sum + shift +
                            0.5 * (double)((x + 3u * y + 5u * z) & 7u);
                if (is_f64) {
                    out->val64[diag_p] = dv;
                } else {
                    out->val32[diag_p] = (float)dv;
                }
            }
        }
    }
    out->rp[n] = nnz;
    out->nnz = nnz;
    return BM_OK;
}

// Convert general CSR to exact CSC for Apple Accelerate SparseSolve.
static bm_status csr_to_csc(const svs_csr *m, int is_f64, long **col_starts_out,
                            int **row_inds_out, void **vals_out)
{
    const uint32_t n = m->n;
    const uint32_t nnz = m->nnz;
    long *cs = calloc((size_t)n + 1u, sizeof(long));
    int *ri = malloc((size_t)(nnz > 0u ? nnz : 1u) * sizeof(int));
    void *vals = malloc((size_t)(nnz > 0u ? nnz : 1u) *
                        (is_f64 ? sizeof(double) : sizeof(float)));
    long *pos = malloc((size_t)n * sizeof(long));
    if (!cs || !ri || !vals || !pos) {
        free(cs);
        free(ri);
        free(vals);
        free(pos);
        return BM_ERR_MEMORY;
    }
    for (uint32_t p = 0u; p < nnz; p++) {
        cs[m->ci[p] + 1u]++;
    }
    for (uint32_t c = 0u; c < n; c++) {
        cs[c + 1u] += cs[c];
        pos[c] = cs[c];
    }
    if (is_f64) {
        double *dv = (double *)vals;
        for (uint32_t r = 0u; r < n; r++) {
            for (uint32_t p = m->rp[r]; p < m->rp[r + 1u]; p++) {
                long dst = pos[m->ci[p]]++;
                ri[dst] = (int)r;
                dv[dst] = m->val64[p];
            }
        }
    } else {
        float *fv = (float *)vals;
        for (uint32_t r = 0u; r < n; r++) {
            for (uint32_t p = m->rp[r]; p < m->rp[r + 1u]; p++) {
                long dst = pos[m->ci[p]]++;
                ri[dst] = (int)r;
                fv[dst] = m->val32[p];
            }
        }
    }
    free(pos);
    *col_starts_out = cs;
    *row_inds_out = ri;
    *vals_out = vals;
    return BM_OK;
}

// Extract lower-triangle CSC from symmetric CSR (A == A^T) for SparseSymmetric.
static bm_status csr_to_sym_lower_csc(const svs_csr *m, int is_f64,
                                      long **col_starts_out, int **row_inds_out,
                                      void **vals_out)
{
    const uint32_t n = m->n;
    long *cs = calloc((size_t)n + 1u, sizeof(long));
    if (!cs) {
        return BM_ERR_MEMORY;
    }
    uint64_t lnnz = 0ull;
    for (uint32_t c = 0u; c < n; c++) {
        // Because A is symmetric, row c of CSR equals column c of CSC; lower
        // triangle entries in column c have row index >= c.
        for (uint32_t p = m->rp[c]; p < m->rp[c + 1u]; p++) {
            if (m->ci[p] >= c) {
                lnnz++;
            }
        }
        cs[c + 1u] = (long)lnnz;
    }
    int *ri = malloc((size_t)(lnnz > 0u ? lnnz : 1u) * sizeof(int));
    void *vals = malloc((size_t)(lnnz > 0u ? lnnz : 1u) *
                        (is_f64 ? sizeof(double) : sizeof(float)));
    if (!ri || !vals) {
        free(cs);
        free(ri);
        free(vals);
        return BM_ERR_MEMORY;
    }
    uint64_t k = 0ull;
    if (is_f64) {
        double *dv = (double *)vals;
        for (uint32_t c = 0u; c < n; c++) {
            for (uint32_t p = m->rp[c]; p < m->rp[c + 1u]; p++) {
                if (m->ci[p] >= c) {
                    ri[k] = (int)m->ci[p];
                    dv[k] = m->val64[p];
                    k++;
                }
            }
        }
    } else {
        float *fv = (float *)vals;
        for (uint32_t c = 0u; c < n; c++) {
            for (uint32_t p = m->rp[c]; p < m->rp[c + 1u]; p++) {
                if (m->ci[p] >= c) {
                    ri[k] = (int)m->ci[p];
                    fv[k] = m->val32[p];
                    k++;
                }
            }
        }
    }
    *col_starts_out = cs;
    *row_inds_out = ri;
    *vals_out = vals;
    return BM_OK;
}

// Pure-double exact true relative residual across 100% of rows.
static double verify_true_residual(const svs_csr *m, int is_f64, const void *b,
                                   const void *x)
{
    double rn2 = 0.0, bn2 = 0.0;
    if (is_f64) {
        const double *bv = (const double *)b;
        const double *xv = (const double *)x;
        for (uint32_t r = 0u; r < m->n; r++) {
            double ax = 0.0;
            for (uint32_t p = m->rp[r]; p < m->rp[r + 1u]; p++) {
                ax = fma(m->val64[p], xv[m->ci[p]], ax);
            }
            double ri = bv[r] - ax;
            if (!isfinite(ri)) {
                return INFINITY;
            }
            rn2 = fma(ri, ri, rn2);
            bn2 = fma(bv[r], bv[r], bn2);
        }
    } else {
        const float *bv = (const float *)b;
        const float *xv = (const float *)x;
        for (uint32_t r = 0u; r < m->n; r++) {
            double ax = 0.0;
            for (uint32_t p = m->rp[r]; p < m->rp[r + 1u]; p++) {
                ax = fma((double)m->val32[p], (double)xv[m->ci[p]], ax);
            }
            double bi = (double)bv[r];
            double ri = bi - ax;
            if (!isfinite(ri)) {
                return INFINITY;
            }
            rn2 = fma(ri, ri, rn2);
            bn2 = fma(bi, bi, bn2);
        }
    }
    double bn = sqrt(bn2);
    double rn = sqrt(rn2);
    return (bn > 0.0) ? (rn / bn) : rn;
}

// ---------------------------------------------------------------------------
// Benchmark Pair State
// ---------------------------------------------------------------------------

typedef struct svs_state {
    solver_vs_kind kind;
    int is_f64;
    int is_spd;
    int uses_gpu;
    uint32_t n;
    uint32_t nnz;
    double rtol;
    uint32_t max_iters;
    uint32_t restart_m;

    svs_csr csr;

    // Ours
    bm_cpu_solver *cpu_plan;
    bm_gpu_solver *gpu_plan;
    void *ours_b_host;
    void *ours_x_host;
    id<MTLBuffer> ours_b_buf;
    id<MTLBuffer> ours_x_buf;
    bm_solver_params ours_params;

    // Apple Accelerate SparseSolve (matrix + preconditioner pre-built)
    long *csc_cs;
    int *csc_ri;
    void *csc_vals;
    long *sym_cs;
    int *sym_ri;
    void *sym_vals;

    SparseMatrix_Double sp_ord_d;
    SparseMatrix_Double sp_sym_d;
    SparseMatrix_Float sp_ord_f;
    SparseMatrix_Float sp_sym_f;
    SparseOpaquePreconditioner_Double pre_ord_d;
    SparseOpaquePreconditioner_Double pre_sym_d;
    SparseOpaquePreconditioner_Float pre_ord_f;
    SparseOpaquePreconditioner_Float pre_sym_f;
    int has_pre_ord;
    int has_pre_sym;

    void *base_b;
    void *base_x;
    solver_cand_kind base_cand;
    double base_rtol;
} svs_state;

static SparseIterativeMethod make_apple_method(solver_cand_kind cand,
                                               uint32_t max_iters, double rtol)
{
    if (cand == SCAND_CG_ORD || cand == SCAND_CG_SYM) {
        SparseCGOptions opts;
        memset(&opts, 0, sizeof opts);
        opts.reportError = silent_sparse_err;
        opts.maxIterations = (int)max_iters;
        opts.atol = 0.0;
        opts.rtol = rtol;
        return SparseConjugateGradient(opts);
    }
    SparseGMRESOptions opts;
    memset(&opts, 0, sizeof opts);
    opts.reportError = silent_sparse_err;
    opts.maxIterations = (int)max_iters;
    opts.atol = 0.0;
    opts.rtol = rtol;
    if (cand == SCAND_GMRES_30) {
        opts.variant = SparseVariantGMRES;
        opts.nvec = 30;
    } else if (cand == SCAND_DQGMRES_30) {
        opts.variant = SparseVariantDQGMRES;
        opts.nvec = 30;
    } else {
        opts.variant = SparseVariantDQGMRES;
        opts.nvec = 16;
    }
    return SparseGMRES(opts);
}

static SparseIterativeStatus_t run_apple_once(svs_state *st,
                                              solver_cand_kind cand,
                                              double rtol)
{
    SparseIterativeMethod meth = make_apple_method(cand, st->max_iters, rtol);
    if (st->is_f64) {
        DenseVector_Double db = {.count = (int)st->n,
                                 .data = (double *)st->base_b};
        DenseVector_Double dx = {.count = (int)st->n,
                                 .data = (double *)st->base_x};
        if (cand == SCAND_CG_SYM) {
            return SparseSolve(meth, st->sp_sym_d, db, dx, st->pre_sym_d);
        }
        return SparseSolve(meth, st->sp_ord_d, db, dx, st->pre_ord_d);
    }
    DenseVector_Float db = {.count = (int)st->n, .data = (float *)st->base_b};
    DenseVector_Float dx = {.count = (int)st->n, .data = (float *)st->base_x};
    if (cand == SCAND_CG_SYM) {
        return SparseSolve(meth, st->sp_sym_f, db, dx, st->pre_sym_f);
    }
    return SparseSolve(meth, st->sp_ord_f, db, dx, st->pre_ord_f);
}

static bm_status run_ours_once(svs_state *st, bm_solver_info *info)
{
    if (!st->uses_gpu) {
        if (st->kind == SVS_CPU_PCG_F64) {
            return bm_cpu_solver_pcg(st->cpu_plan, st->ours_b_host,
                                     st->ours_x_host, &st->ours_params, info);
        }
        return bm_cpu_solver_bicgstab(st->cpu_plan, st->ours_b_host,
                                      st->ours_x_host, &st->ours_params, info);
    }
    if (st->kind == SVS_GPU_PCG_F32 || st->kind == SVS_HETERO_PCG_F64) {
        return bm_gpu_solver_pcg(st->gpu_plan, (__bridge void *)st->ours_b_buf,
                                 (__bridge void *)st->ours_x_buf,
                                 &st->ours_params, info);
    }
    if (st->kind == SVS_GPU_BICG_F32) {
        return bm_gpu_solver_bicgstab(
            st->gpu_plan, (__bridge void *)st->ours_b_buf,
            (__bridge void *)st->ours_x_buf, &st->ours_params, info);
    }
    return bm_gpu_solver_gmres(st->gpu_plan, (__bridge void *)st->ours_b_buf,
                               (__bridge void *)st->ours_x_buf,
                               &st->ours_params, info);
}

static bm_status svs_sample(void *vstate, int side, uint32_t calls,
                            uint64_t *ns)
{
    svs_state *st = (svs_state *)vstate;
    const size_t x_bytes =
        (size_t)st->n * (st->is_f64 ? sizeof(double) : sizeof(float));
    uint64_t total = 0ull;

    for (uint32_t c = 0u; c < calls; c++) {
        if (side == VS_OURS) {
            // Fresh x = 0 strictly outside timing.
            void *xp = st->uses_gpu ? st->ours_x_buf.contents : st->ours_x_host;
            memset(xp, 0, x_bytes);
            const uint64_t t0 = bm_cpu_now_ns();
            bm_status s = run_ours_once(st, NULL);
            const uint64_t t1 = bm_cpu_now_ns();
            if (s != BM_OK) {
                return s;
            }
            total += (t1 - t0);
        } else {
            // Fresh x = 0 strictly outside timing.
            memset(st->base_x, 0, x_bytes);
            const uint64_t t0 = bm_cpu_now_ns();
            SparseIterativeStatus_t ast =
                run_apple_once(st, st->base_cand, st->base_rtol);
            const uint64_t t1 = bm_cpu_now_ns();
            if (ast != SparseIterativeConverged) {
                return BM_ERR_MISMATCH;
            }
            total += (t1 - t0);
        }
    }
    *ns = total;
    return BM_OK;
}

static void svs_release(void *vstate)
{
    svs_state *st = (svs_state *)vstate;
    if (st == NULL) {
        return;
    }
    if (st->has_pre_ord) {
        if (st->is_f64) {
            SparseCleanup(st->pre_ord_d);
        } else {
            SparseCleanup(st->pre_ord_f);
        }
    }
    if (st->has_pre_sym) {
        if (st->is_f64) {
            SparseCleanup(st->pre_sym_d);
        } else {
            SparseCleanup(st->pre_sym_f);
        }
    }
    bm_cpu_solver_free(st->cpu_plan);
    bm_gpu_solver_free(st->gpu_plan);
    st->ours_b_buf = nil;
    st->ours_x_buf = nil;
    free(st->ours_b_host);
    free(st->ours_x_host);
    free(st->base_b);
    free(st->base_x);
    free(st->csc_cs);
    free(st->csc_ri);
    free(st->csc_vals);
    free(st->sym_cs);
    free(st->sym_ri);
    free(st->sym_vals);
    svs_csr_free(&st->csr);
    free(st);
}

static const char *cand_name(solver_cand_kind c)
{
    switch (c) {
    case SCAND_CG_ORD:
        return "spcg.ord";
    case SCAND_CG_SYM:
        return "spcg.sym";
    case SCAND_GMRES_30:
        return "spgmres.30";
    case SCAND_DQGMRES_30:
        return "spdqgmres.30";
    case SCAND_DQGMRES_16:
        return "spdqgmres.16";
    }
    return "sparse";
}

bm_status vs_solver_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) {
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);

    solver_vs_kind kind;
    if (strcmp(request->name, "cpu.solver.pcg.f64") == 0) {
        kind = SVS_CPU_PCG_F64;
    } else if (strcmp(request->name, "gpu.solver.pcg.f32") == 0) {
        kind = SVS_GPU_PCG_F32;
    } else if (strcmp(request->name, "solver.hetero.pcg.f64") == 0) {
        kind = SVS_HETERO_PCG_F64;
    } else if (strcmp(request->name, "gpu.solver.bicgstab.f32") == 0) {
        kind = SVS_GPU_BICG_F32;
    } else if (strcmp(request->name, "gpu.solver.gmres.f32") == 0) {
        kind = SVS_GPU_GMRES_F32;
    } else if (strcmp(request->name, "cpu.solver.bicgstab.f64") == 0) {
        kind = SVS_CPU_BICG_F64;
    } else {
        snprintf(message, message_size, "unknown solver case: %s",
                 request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != 3 && request->dim_count != 4) {
        snprintf(message, message_size,
                 "%s expects Nx x Ny x Nz (or Nx x Ny x Nz x stencil)",
                 request->name);
        return BM_ERR_ARG;
    }
    const uint32_t nx = (uint32_t)request->dims[0];
    const uint32_t ny = (uint32_t)request->dims[1];
    const uint32_t nz = (uint32_t)request->dims[2];
    const uint32_t stencil =
        (request->dim_count == 4) ? (uint32_t)request->dims[3] : 7u;
    if (nx == 0u || ny == 0u || nz == 0u || (stencil != 7u && stencil != 27u)) {
        snprintf(message, message_size, "invalid 3D grid dimensions/stencil");
        return BM_ERR_ARG;
    }

    const int is_f64 = (kind == SVS_CPU_PCG_F64 ||
                        kind == SVS_HETERO_PCG_F64 || kind == SVS_CPU_BICG_F64);
    const int is_spd = (kind == SVS_CPU_PCG_F64 || kind == SVS_GPU_PCG_F32 ||
                        kind == SVS_HETERO_PCG_F64);
    const int uses_gpu = (kind == SVS_GPU_PCG_F32 ||
                          kind == SVS_HETERO_PCG_F64 ||
                          kind == SVS_GPU_BICG_F32 || kind == SVS_GPU_GMRES_F32);

    if (uses_gpu) {
        bm_status mst = open_svs_metal(message, message_size);
        if (mst != BM_OK) {
            return mst;
        }
    }

    svs_state *st = calloc(1u, sizeof *st);
    if (st == NULL) {
        return BM_ERR_MEMORY;
    }
    st->kind = kind;
    st->is_f64 = is_f64;
    st->is_spd = is_spd;
    st->uses_gpu = uses_gpu;
    st->rtol = is_f64 ? 1e-10 : 1e-5;
    st->max_iters = 2000u;
    st->restart_m = 30u;

    bm_status s;
    if (is_spd && stencil == 27u) {
        s = build_3d_27pt(nx, ny, nz, 0.05, is_f64, &st->csr);
    } else if (is_spd) {
        s = build_3d_7pt(nx, ny, nz, 1.0, 2.5, 0.7, 0.0, 0.0, 0.0, 0.05,
                         is_f64, &st->csr);
    } else {
        s = build_3d_7pt(nx, ny, nz, 1.0, 1.5, 0.8, 1.4, -0.9, 0.6, 0.1,
                         is_f64, &st->csr);
    }
    if (s != BM_OK) {
        svs_release(st);
        snprintf(message, message_size, "failed to construct 3D CSR matrix");
        return s;
    }
    st->n = st->csr.n;
    st->nnz = st->csr.nnz;
    const size_t eb = is_f64 ? sizeof(double) : sizeof(float);
    const size_t vec_bytes = (size_t)st->n * eb;

    // Deterministic smooth + oscillatory RHS b, replicated into separate buffers.
    st->base_b = malloc(vec_bytes);
    st->base_x = calloc(1u, vec_bytes);
    if (!st->base_b || !st->base_x) {
        svs_release(st);
        return BM_ERR_MEMORY;
    }
    uint64_t seed = 0x5017E99ull ^ ((uint64_t)st->n << 16);
    if (is_f64) {
        double *bp = (double *)st->base_b;
        for (uint32_t i = 0u; i < st->n; i++) {
            int v = (int)(sm64(&seed) >> 54) - 512;
            bp[i] = (double)v / 512.0;
        }
    } else {
        float *bp = (float *)st->base_b;
        for (uint32_t i = 0u; i < st->n; i++) {
            int v = (int)(sm64(&seed) >> 54) - 512;
            bp[i] = (float)v / 512.0f;
        }
    }

    // Create our solver plan & dedicated input/output buffers outside timing.
    bm_solver_desc desc = {
        .dtype = is_f64 ? BM_SOLVER_F64 : BM_SOLVER_F32,
        .storage = BM_SOLVER_STORAGE_FULL,
        .precond = BM_SOLVER_PRECOND_JACOBI,
        .n = st->n,
        .nnz = st->nnz,
        .block_size = 0u,
    };
    const void *vals_src =
        is_f64 ? (const void *)st->csr.val64 : (const void *)st->csr.val32;
    if (!uses_gpu) {
        st->ours_b_host = malloc(vec_bytes);
        st->ours_x_host = calloc(1u, vec_bytes);
        if (!st->ours_b_host || !st->ours_x_host) {
            svs_release(st);
            return BM_ERR_MEMORY;
        }
        memcpy(st->ours_b_host, st->base_b, vec_bytes);
        s = bm_cpu_solver_create(&desc, st->csr.rp, st->csr.ci, vals_src, 0u,
                                 &st->cpu_plan);
    } else {
        st->ours_b_buf =
            [g_svs_dev newBufferWithLength:vec_bytes
                                   options:MTLResourceStorageModeShared];
        st->ours_x_buf =
            [g_svs_dev newBufferWithLength:vec_bytes
                                   options:MTLResourceStorageModeShared];
        if (st->ours_b_buf == nil || st->ours_x_buf == nil) {
            svs_release(st);
            return BM_ERR_MEMORY;
        }
        memcpy(st->ours_b_buf.contents, st->base_b, vec_bytes);
        memset(st->ours_x_buf.contents, 0, vec_bytes);
        bm_solver_mode mode = (kind == SVS_HETERO_PCG_F64) ? BM_SOLVER_HETERO
                                                           : BM_SOLVER_GPU;
        s = bm_gpu_solver_create((__bridge void *)g_svs_dev,
                                 (__bridge void *)g_svs_q, mode, &desc,
                                 st->csr.rp, st->csr.ci, vals_src,
                                 &st->gpu_plan, message, message_size);
    }
    if (s != BM_OK) {
        svs_release(st);
        return s;
    }
    st->ours_params.rtol = st->rtol;
    st->ours_params.atol = 0.0;
    st->ours_params.max_iters = st->max_iters;
    st->ours_params.restart_m = st->restart_m;

    // Pre-build Apple Accelerate SparseMatrix and SparsePreconditionerDiagonal
    // strictly outside timing.
    s = csr_to_csc(&st->csr, is_f64, &st->csc_cs, &st->csc_ri, &st->csc_vals);
    if (s != BM_OK) {
        svs_release(st);
        return s;
    }
    SparseMatrixStructure ord_st = {
        .rowCount = (int)st->n,
        .columnCount = (int)st->n,
        .columnStarts = st->csc_cs,
        .rowIndices = st->csc_ri,
        .attributes = {.kind = SparseOrdinary},
        .blockSize = 1,
    };
    if (is_f64) {
        st->sp_ord_d = (SparseMatrix_Double){.structure = ord_st,
                                             .data = (double *)st->csc_vals};
        st->pre_ord_d =
            SparseCreatePreconditioner(SparsePreconditionerDiagonal,
                                       st->sp_ord_d);
    } else {
        st->sp_ord_f = (SparseMatrix_Float){.structure = ord_st,
                                            .data = (float *)st->csc_vals};
        st->pre_ord_f =
            SparseCreatePreconditioner(SparsePreconditionerDiagonal,
                                       st->sp_ord_f);
    }
    st->has_pre_ord = 1;

    if (is_spd) {
        s = csr_to_sym_lower_csc(&st->csr, is_f64, &st->sym_cs, &st->sym_ri,
                                 &st->sym_vals);
        if (s != BM_OK) {
            svs_release(st);
            return s;
        }
        SparseMatrixStructure sym_st = {
            .rowCount = (int)st->n,
            .columnCount = (int)st->n,
            .columnStarts = st->sym_cs,
            .rowIndices = st->sym_ri,
            .attributes = {.kind = SparseSymmetric,
                           .triangle = SparseLowerTriangle},
            .blockSize = 1,
        };
        if (is_f64) {
            st->sp_sym_d =
                (SparseMatrix_Double){.structure = sym_st,
                                      .data = (double *)st->sym_vals};
            st->pre_sym_d =
                SparseCreatePreconditioner(SparsePreconditionerDiagonal,
                                           st->sp_sym_d);
        } else {
            st->sp_sym_f =
                (SparseMatrix_Float){.structure = sym_st,
                                     .data = (float *)st->sym_vals};
            st->pre_sym_f =
                SparseCreatePreconditioner(SparsePreconditionerDiagonal,
                                           st->sp_sym_f);
        }
        st->has_pre_sym = 1;
    }

    // Run ours once on fresh x = 0 and verify exact pure-double true residual.
    void *ours_x = uses_gpu ? st->ours_x_buf.contents : st->ours_x_host;
    memset(ours_x, 0, vec_bytes);
    bm_solver_info ours_info;
    memset(&ours_info, 0, sizeof ours_info);
    s = run_ours_once(st, &ours_info);
    if (s != BM_OK) {
        svs_release(st);
        snprintf(message, message_size, "our solver failed (%s)",
                 bm_status_str(s));
        return s;
    }
    if (request->corrupt == VS_OURS) {
        if (is_f64) {
            ((double *)ours_x)[0] = NAN;
        } else {
            ((float *)ours_x)[0] = NAN;
        }
    }
    const double ours_res =
        verify_true_residual(&st->csr, is_f64, st->base_b, ours_x);
    pair->check_pass[VS_OURS] = (isfinite(ours_res) && ours_res <= st->rtol);
    snprintf(pair->check[VS_OURS], sizeof pair->check[VS_OURS],
             "rel_res=%.3e tol=%.1e iters=%u", ours_res, st->rtol,
             ours_info.iters);

    // Trial Apple candidates, verifying exact pure-double true residual on each.
    solver_cand_kind cands[SOLVER_VS_MAX_CANDS];
    int n_cands = 0;
    if (is_spd) {
        cands[n_cands++] = SCAND_CG_ORD;
        cands[n_cands++] = SCAND_CG_SYM;
    } else if (kind == SVS_GPU_GMRES_F32) {
        cands[n_cands++] = SCAND_GMRES_30;
        cands[n_cands++] = SCAND_DQGMRES_30;
    } else {
        cands[n_cands++] = SCAND_GMRES_30;
        cands[n_cands++] = SCAND_DQGMRES_30;
        cands[n_cands++] = SCAND_DQGMRES_16;
    }

    double best_ns = INFINITY;
    solver_cand_kind best_cand = cands[0];
    double best_rtol = st->rtol;
    double best_res = INFINITY;
    size_t tpos = 0u;

    for (int ci = 0; ci < n_cands; ci++) {
        solver_cand_kind ck = cands[ci];
        double cand_rtol = st->rtol;
        double cand_res = INFINITY;
        int ok = 0;

        // If recursive residual stops slightly above true residual, tighten
        // Apple's target to 0.85 * rtol so Apple gets a fair exact pass.
        for (int attempt = 0; attempt < 2; attempt++) {
            memset(st->base_x, 0, vec_bytes);
            SparseIterativeStatus_t ast = run_apple_once(st, ck, cand_rtol);
            cand_res =
                verify_true_residual(&st->csr, is_f64, st->base_b, st->base_x);
            if (ast == SparseIterativeConverged && isfinite(cand_res) &&
                cand_res <= st->rtol) {
                ok = 1;
                break;
            }
            cand_rtol = 0.85 * st->rtol;
        }

        double med_ns = INFINITY;
        if (ok) {
            double samps[SOLVER_VS_TRIAL_SAMPLES];
            for (int r = 0; r < SOLVER_VS_TRIAL_SAMPLES; r++) {
                memset(st->base_x, 0, vec_bytes);
                uint64_t t0 = bm_cpu_now_ns();
                (void)run_apple_once(st, ck, cand_rtol);
                uint64_t t1 = bm_cpu_now_ns();
                samps[r] = (double)(t1 - t0);
            }
            qsort(samps, SOLVER_VS_TRIAL_SAMPLES, sizeof(double), cmp_double);
            med_ns = samps[SOLVER_VS_TRIAL_SAMPLES / 2];
            if (med_ns < best_ns) {
                best_ns = med_ns;
                best_cand = ck;
                best_rtol = cand_rtol;
                best_res = cand_res;
            }
        }
        int nw = snprintf(pair->trials + tpos, sizeof pair->trials - tpos,
                          "%s%s=%.1f", ci > 0 ? " " : "", cand_name(ck),
                          med_ns);
        if (nw > 0 && tpos + (size_t)nw < sizeof pair->trials) {
            tpos += (size_t)nw;
        }
    }

    st->base_cand = best_cand;
    st->base_rtol = best_rtol;
    snprintf(pair->base_call, sizeof pair->base_call, "%s",
             cand_name(best_cand));

    // Final verified base solve (with --corrupt base injection before check).
    memset(st->base_x, 0, vec_bytes);
    SparseIterativeStatus_t bast =
        run_apple_once(st, st->base_cand, st->base_rtol);
    if (request->corrupt == VS_BASE) {
        if (is_f64) {
            ((double *)st->base_x)[0] = NAN;
        } else {
            ((float *)st->base_x)[0] = NAN;
        }
    }
    const double base_res =
        verify_true_residual(&st->csr, is_f64, st->base_b, st->base_x);
    pair->check_pass[VS_BASE] = (bast == SparseIterativeConverged &&
                                 isfinite(base_res) && base_res <= st->rtol);
    snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE],
             "rel_res=%.3e tol=%.1e", base_res, st->rtol);
    (void)best_res;

    // Ideal Krylov bytes & FLOPs for one solve (based on converged iteration count).
    const double it_d = (ours_info.iters > 0u) ? (double)ours_info.iters : 1.0;
    const double nnz_d = (double)st->nnz;
    const double n_d = (double)st->n;
    const double eb_d = (double)eb;
    if (is_spd) {
        pair->bytes = it_d * (nnz_d * (eb_d + 4.0) + n_d * (4.0 + 8.0 * eb_d));
        pair->flops = it_d * (2.0 * nnz_d + 10.0 * n_d);
    } else if (kind == SVS_GPU_GMRES_F32) {
        pair->bytes = it_d * (nnz_d * (eb_d + 4.0) + n_d * (4.0 + 16.0 * eb_d));
        pair->flops = it_d * (2.0 * nnz_d + 24.0 * n_d);
    } else {
        pair->bytes =
            it_d * (2.0 * nnz_d * (eb_d + 4.0) + n_d * (8.0 + 14.0 * eb_d));
        pair->flops = it_d * (4.0 * nnz_d + 18.0 * n_d);
    }

    pair->state = st;
    pair->sample = svs_sample;
    pair->release = svs_release;
    pair->calls = 1u;
    return BM_OK;
}
