// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/sparse.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define SP_GPU_TRIAL_SAMPLES 5
#define SP_GPU_TRIAL_WARM_NS 15000000ull
#define SP_CPU_TRIAL_SAMPLES 7
#define SP_CPU_TRIAL_WARM_NS 3000000ull
#define SP_SPIN_TIMEOUT_NS 30000000000ull
#define SP_MAX_CANDS 6

typedef enum sp_vs_kind {
    SP_VS_CPU_SPMV_F64 = 0,
    SP_VS_GPU_SPMV_F32 = 1,
    SP_VS_GPU_CSR_F32 = 2,
    SP_VS_GPU_BSR_F16 = 3,
    SP_VS_CPU_BSR_F32 = 4,
    SP_VS_HETERO_BSR_F16 = 5,
} sp_vs_kind;

typedef enum sp_cand_type {
    SC_ACC_SPMV_D = 0,
    SC_ACC_SOLVE_D = 1,
    SC_ACC_SPMV_F = 2,
    SC_ACC_SOLVE_F = 3,
    SC_ACC_SPMM_F = 4,
    SC_ACC_BSR_F32 = 5,
    SC_CBLAS_SGEMM = 6,
    SC_MPS_MM = 7,
    SC_MPSG_L1 = 8,
    SC_MPSG_L0 = 9,
    SC_MPSG_EX = 10,
} sp_cand_type;

static id<MTLDevice> sp_dev;
static id<MTLCommandQueue> sp_q;
static id<MTLSharedEvent> sp_ev;
static uint64_t sp_sig;

static bm_status open_metal(char *message, size_t message_size)
{
    if (sp_dev != nil) {
        return BM_OK;
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (q == nil || ev == nil) {
        snprintf(message, message_size,
                 "Metal refused command queue or shared event");
        return BM_ERR_METAL;
    }
    sp_dev = dev;
    sp_q = q;
    sp_ev = ev;
    return BM_OK;
}

static uint32_t xorshift32(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static inline uint16_t f32_to_f16(float v)
{
    _Float16 h = (_Float16)v;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}

static inline float f16_to_f32(uint16_t b)
{
    _Float16 h;
    memcpy(&h, &b, 2);
    return (float)h;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static void fill_vals(void *dst, bm_sparse_dtype dtype, size_t count,
                      uint32_t seed, double scale)
{
    uint32_t s = seed | 1u;
    if (dtype == BM_SPARSE_F64) {
        double *p = dst;
        for (size_t i = 0u; i < count; i++) {
            int v = (int)(xorshift32(&s) >> 21) - 1024;
            p[i] = ((double)v / 1024.0) * scale;
        }
    } else if (dtype == BM_SPARSE_F32) {
        float *p = dst;
        for (size_t i = 0u; i < count; i++) {
            int v = (int)(xorshift32(&s) >> 21) - 1024;
            p[i] = (float)(((double)v / 1024.0) * scale);
        }
    } else {
        uint16_t *p = dst;
        for (size_t i = 0u; i < count; i++) {
            int v = (int)(xorshift32(&s) >> 21) - 1024;
            p[i] = f32_to_f16((float)(((double)v / 1024.0) * scale));
        }
    }
}

// Stratified random ascending unique column generator: O(deg) with zero duplicates
// and strictly increasing indices in [0, k).
static void fill_sorted_row_cols(uint32_t *dst, uint32_t k, uint32_t deg,
                                 uint32_t *seed)
{
    if (deg == 0u) {
        return;
    }
    if (deg >= k) {
        for (uint32_t c = 0u; c < k; c++) {
            dst[c] = c;
        }
        return;
    }
    for (uint32_t t = 0u; t < deg; t++) {
        uint32_t lo = (uint32_t)(((uint64_t)t * k) / deg);
        uint32_t hi = (uint32_t)(((uint64_t)(t + 1u) * k) / deg);
        uint32_t span = hi > lo ? (hi - lo) : 1u;
        dst[t] = lo + (xorshift32(seed) % span);
    }
}

// Generates a CSR or BSR structure. When powerlaw != 0 (used on 65536x65536x64
// SpMV), embeds 16 full-width hub rows (65536 non-zeros each) + 128 medium-hub
// rows (4096 non-zeros each) + short/medium tail rows totaling ~m*avg_deg nnz.
static bm_status build_sparse_structure(uint32_t rows, uint32_t cols,
                                        uint32_t avg_deg, int powerlaw,
                                        uint32_t seed, uint32_t **rp_out,
                                        uint32_t **ci_out, uint32_t *nnz_out)
{
    if (rows == 0u || cols == 0u) {
        return BM_ERR_ARG;
    }
    if (avg_deg > cols) {
        avg_deg = cols;
    }
    if (avg_deg == 0u) {
        avg_deg = 1u;
    }

    uint32_t *deg = calloc((size_t)rows, sizeof(uint32_t));
    uint32_t *rp = malloc(((size_t)rows + 1u) * sizeof(uint32_t));
    if (!deg || !rp) {
        free(deg);
        free(rp);
        return BM_ERR_MEMORY;
    }

    uint32_t s = seed | 1u;
    uint64_t total = 0u;
    if (powerlaw && rows >= 4096u && cols >= 4096u) {
        uint32_t n_hub = 16u;
        uint32_t hub_step = rows / n_hub;
        uint32_t n_med = 128u;
        uint32_t med_step = rows / n_med;
        uint64_t target = (uint64_t)rows * avg_deg;
        uint64_t hub_nnz = (uint64_t)n_hub * cols;
        uint32_t med_deg = cols >= 4096u ? 4096u : cols;
        uint64_t med_nnz = (uint64_t)n_med * med_deg;
        uint64_t rem_target =
            target > (hub_nnz + med_nnz) ? (target - hub_nnz - med_nnz) : rows;
        uint32_t rem_rows = rows - n_hub - n_med;
        uint32_t base_deg = (uint32_t)(rem_target / (rem_rows > 0u ? rem_rows : 1u));
        if (base_deg < 4u) {
            base_deg = 4u;
        }
        for (uint32_t r = 0u; r < rows; r++) {
            uint32_t d;
            if (hub_step > 0u && (r % hub_step) == 0u &&
                (r / hub_step) < n_hub) {
                d = cols;
            } else if (med_step > 0u && (r % med_step) == (med_step / 2u) &&
                       (r / med_step) < n_med) {
                d = med_deg;
            } else {
                uint32_t u = xorshift32(&s) & 31u;
                if (u < 3u) {
                    d = u; // 0, 1, 2 short/empty rows
                } else if (u < 8u) {
                    d = 4u + (u & 3u); // short bucket <= 8
                } else {
                    uint32_t lo = base_deg / 2u;
                    uint32_t span = base_deg + 1u;
                    d = lo + (xorshift32(&s) % span);
                }
                if (d > cols) {
                    d = cols;
                }
            }
            deg[r] = d;
            total += d;
        }
    } else {
        for (uint32_t r = 0u; r < rows; r++) {
            deg[r] = avg_deg;
            total += avg_deg;
        }
    }

    if (total > UINT32_MAX) {
        free(deg);
        free(rp);
        return BM_ERR_ARG;
    }

    uint32_t *ci = malloc((size_t)(total > 0u ? total : 1u) * sizeof(uint32_t));
    if (!ci) {
        free(deg);
        free(rp);
        return BM_ERR_MEMORY;
    }

    uint32_t off = 0u;
    for (uint32_t r = 0u; r < rows; r++) {
        rp[r] = off;
        fill_sorted_row_cols(ci + off, cols, deg[r], &s);
        off += deg[r];
    }
    rp[rows] = off;
    free(deg);
    *rp_out = rp;
    *ci_out = ci;
    *nnz_out = off;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 100%-element pure-double reference (fast parallel CSR + cblas_dgemm BSR)
// ---------------------------------------------------------------------------

static bm_status build_double_ref(const bm_sparse_desc *d,
                                  const uint32_t *row_ptr,
                                  const uint32_t *col_idx, const void *vals,
                                  const void *b_ptr, double *ref_out,
                                  double *abs_out)
{
    uint32_t m = d->m, n = d->n;
    bm_sparse_dtype dt = d->dtype;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    if (d->format == BM_SPARSE_CSR) {
        dispatch_apply(m, dq, ^(size_t r) {
            uint32_t p0 = row_ptr[r];
            uint32_t p1 = row_ptr[r + 1u];
            double *rr = ref_out + r * n;
            double *aa = abs_out + r * n;
            for (uint32_t j = 0u; j < n; j++) {
                rr[j] = 0.0;
                aa[j] = 0.0;
            }
            for (uint32_t p = p0; p < p1; p++) {
                uint32_t c = col_idx[p];
                double av;
                if (dt == BM_SPARSE_F64) {
                    av = ((const double *)vals)[p];
                } else if (dt == BM_SPARSE_F32) {
                    av = (double)((const float *)vals)[p];
                } else {
                    av = (double)f16_to_f32(((const uint16_t *)vals)[p]);
                }
                double aav = fabs(av);
                size_t boff = (size_t)c * n;
                if (dt == BM_SPARSE_F64) {
                    const double *br = (const double *)b_ptr + boff;
                    for (uint32_t j = 0u; j < n; j++) {
                        double bv = br[j];
                        rr[j] += av * bv;
                        aa[j] += aav * fabs(bv);
                    }
                } else if (dt == BM_SPARSE_F32) {
                    const float *br = (const float *)b_ptr + boff;
                    for (uint32_t j = 0u; j < n; j++) {
                        double bv = (double)br[j];
                        rr[j] += av * bv;
                        aa[j] += aav * fabs(bv);
                    }
                } else {
                    const uint16_t *br = (const uint16_t *)b_ptr + boff;
                    for (uint32_t j = 0u; j < n; j++) {
                        double bv = (double)f16_to_f32(br[j]);
                        rr[j] += av * bv;
                        aa[j] += aav * fabs(bv);
                    }
                }
            }
        });
        return BM_OK;
    }

    // BSR: pack each block-row's active blocks into dense [bs, deg*bs] and
    // [deg*bs, N] double panels and call exact 53-bit IEEE-754 cblas_dgemm.
    uint32_t bs = d->block_size;
    uint32_t mb = m / bs;
    uint32_t max_deg = 0u;
    for (uint32_t br = 0u; br < mb; br++) {
        uint32_t dg = row_ptr[br + 1u] - row_ptr[br];
        if (dg > max_deg) {
            max_deg = dg;
        }
    }
    if (max_deg == 0u) {
        memset(ref_out, 0, (size_t)m * n * sizeof(double));
        memset(abs_out, 0, (size_t)m * n * sizeof(double));
        return BM_OK;
    }

    size_t k_max = (size_t)max_deg * bs;
    double *a_pan = malloc((size_t)bs * k_max * sizeof(double));
    double *a_abs = malloc((size_t)bs * k_max * sizeof(double));
    double *b_pan = malloc(k_max * n * sizeof(double));
    double *b_abs = malloc(k_max * n * sizeof(double));
    if (!a_pan || !a_abs || !b_pan || !b_abs) {
        free(a_pan);
        free(a_abs);
        free(b_pan);
        free(b_abs);
        return BM_ERR_MEMORY;
    }

    size_t blk_el = (size_t)bs * bs;
    for (uint32_t br = 0u; br < mb; br++) {
        uint32_t p0 = row_ptr[br];
        uint32_t p1 = row_ptr[br + 1u];
        uint32_t deg = p1 - p0;
        double *r_dst = ref_out + (size_t)br * bs * n;
        double *a_dst = abs_out + (size_t)br * bs * n;
        if (deg == 0u) {
            memset(r_dst, 0, (size_t)bs * n * sizeof(double));
            memset(a_dst, 0, (size_t)bs * n * sizeof(double));
            continue;
        }
        size_t k_row = (size_t)deg * bs;
        for (uint32_t t = 0u; t < deg; t++) {
            uint32_t p = p0 + t;
            size_t base = (size_t)p * blk_el;
            for (uint32_t lr = 0u; lr < bs; lr++) {
                double *ar = a_pan + (size_t)lr * k_row + (size_t)t * bs;
                double *aa = a_abs + (size_t)lr * k_row + (size_t)t * bs;
                for (uint32_t lc = 0u; lc < bs; lc++) {
                    size_t idx = base + (size_t)lr * bs + lc;
                    double v =
                        dt == BM_SPARSE_F16
                            ? (double)f16_to_f32(((const uint16_t *)vals)[idx])
                            : (dt == BM_SPARSE_F32
                                   ? (double)((const float *)vals)[idx]
                                   : ((const double *)vals)[idx]);
                    ar[lc] = v;
                    aa[lc] = fabs(v);
                }
            }
        }
        dispatch_apply(deg, dq, ^(size_t t) {
            uint32_t bc = col_idx[p0 + t];
            for (uint32_t lc = 0u; lc < bs; lc++) {
                size_t sr = (size_t)bc * bs + lc;
                double *bp = b_pan + ((size_t)t * bs + lc) * n;
                double *ba = b_abs + ((size_t)t * bs + lc) * n;
                if (dt == BM_SPARSE_F16) {
                    const uint16_t *src = (const uint16_t *)b_ptr + sr * n;
                    for (uint32_t j = 0u; j < n; j++) {
                        double v = (double)f16_to_f32(src[j]);
                        bp[j] = v;
                        ba[j] = fabs(v);
                    }
                } else if (dt == BM_SPARSE_F32) {
                    const float *src = (const float *)b_ptr + sr * n;
                    for (uint32_t j = 0u; j < n; j++) {
                        double v = (double)src[j];
                        bp[j] = v;
                        ba[j] = fabs(v);
                    }
                } else {
                    const double *src = (const double *)b_ptr + sr * n;
                    for (uint32_t j = 0u; j < n; j++) {
                        double v = src[j];
                        bp[j] = v;
                        ba[j] = fabs(v);
                    }
                }
            }
        });
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)bs, (int)n,
                    (int)k_row, 1.0, a_pan, (int)k_row, b_pan, (int)n, 0.0,
                    r_dst, (int)n);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)bs, (int)n,
                    (int)k_row, 1.0, a_abs, (int)k_row, b_abs, (int)n, 0.0,
                    a_dst, (int)n);
    }

    free(a_pan);
    free(a_abs);
    free(b_pan);
    free(b_abs);
    return BM_OK;
}

static void check_sparse_out(const bm_sparse_desc *d, const uint32_t *row_ptr,
                             const void *got_ptr, const double *ref,
                             const double *abss, double gpu_ns, int *pass_out,
                             char *txt, size_t txt_sz)
{
    uint32_t m = d->m, n = d->n, bs = d->block_size;
    bm_sparse_dtype dt = d->dtype;
    size_t elems = (size_t)m * n;

    const double u_acc = (dt == BM_SPARSE_F64)
                             ? ldexp(1.0, -52)
                             : (dt == BM_SPARSE_F16 ? ldexp(1.0, -24)
                                                    : ldexp(1.0, -23));
    const double u_out = (dt == BM_SPARSE_F64)
                             ? ldexp(1.0, -52)
                             : (dt == BM_SPARSE_F16 ? ldexp(1.0, -11)
                                                    : ldexp(1.0, -23));
    const double floor_tol = (dt == BM_SPARSE_F64) ? 1e-12 : 0.0;
    const char *bname = (dt == BM_SPARSE_F64) ? "acc_f64" : "acc_f32";

    size_t bad = 0u;
    double max_err = 0.0;
    double max_rat = 0.0;
    for (uint32_t r = 0u; r < m; r++) {
        uint32_t br = (d->format == BM_SPARSE_BSR) ? (r / bs) : r;
        uint32_t k_eff = (row_ptr[br + 1u] - row_ptr[br]) * bs;
        if (k_eff == 0u) {
            k_eff = 1u;
        }
        size_t base = (size_t)r * n;
        for (uint32_t j = 0u; j < n; j++) {
            size_t idx = base + j;
            double g;
            if (dt == BM_SPARSE_F64) {
                g = ((const double *)got_ptr)[idx];
            } else if (dt == BM_SPARSE_F32) {
                g = (double)((const float *)got_ptr)[idx];
            } else {
                g = (double)f16_to_f32(((const uint16_t *)got_ptr)[idx]);
            }
            double tol = (double)k_eff * u_acc * abss[idx] +
                         u_out * fabs(ref[idx]);
            if (tol < floor_tol) {
                tol = floor_tol;
            }
            double err = fabs(g - ref[idx]);
            if (!isfinite(g) || err > tol) {
                bad++;
            }
            if (isfinite(err) && err > max_err) {
                max_err = err;
            }
            double rat = tol > 0.0 ? (err / tol) : (err > 0.0 ? 1e9 : 0.0);
            if (isfinite(rat) && rat > max_rat) {
                max_rat = rat;
            }
        }
    }

    *pass_out = (bad == 0u) ? 1 : 0;
    if (bad == 0u) {
        if (gpu_ns > 0.0) {
            snprintf(txt, txt_sz,
                     "ok %zu/%zu max_err=%.2e bound=%s (ratio=%.2f, "
                     "gpu=%.1fus)",
                     elems, elems, max_err, bname, max_rat, gpu_ns / 1e3);
        } else {
            snprintf(txt, txt_sz,
                     "ok %zu/%zu max_err=%.2e bound=%s (ratio=%.2f)", elems,
                     elems, max_err, bname, max_rat);
        }
    } else {
        snprintf(txt, txt_sz,
                 "FAIL %zu/%zu bad max_err=%.2e bound=%s (ratio=%.2f)", bad,
                 elems, max_err, bname, max_rat);
    }
}

// ---------------------------------------------------------------------------
// State & Lifecycle
// ---------------------------------------------------------------------------

typedef struct sp_vs_state {
    sp_vs_kind kind;
    bm_sparse_desc desc;
    int ours_is_gpu;
    int ours_is_hetero;
    int base_is_gpu;
    int base_use_event;
    int ours_use_event;
    uint32_t calls;
    int corrupt;

    int cand_count;
    sp_cand_type cand_types[SP_MAX_CANDS];
    const char *cand_name[SP_MAX_CANDS];
    int cand_is_gpu[SP_MAX_CANDS];
    int base_idx;
    double base_gpu_ns;
    double ours_gpu_ns;

    // Sparse structure (retained for Accelerate Sparse/Solve zero-copy CSC)
    uint32_t *row_ptr;
    uint32_t *col_idx;
    void *vals_ours;
    void *vals_base;

    // CPU engines & host buffers
    bm_cpu_sparse *cpu;
    void *cb[2];
    void *cc[2];

    // Accelerate Sparse BLAS (BLAS.h)
    sparse_matrix_double acc_d;
    sparse_matrix_float acc_f;
    float *acc_b_f32;
    float *acc_c_f32;

    // Accelerate Sparse/Solve.h (transposed CSC = zero-copy CSR)
    long *solve_col_starts;
    int *solve_row_ind;
    SparseMatrix_Double solve_d;
    SparseMatrix_Float solve_f;
    int has_solve_d;
    int has_solve_f;

    // Dense A for cblas_sgemm (CPU BSR baseline)
    float *a_dense_f32;

    // GPU engines & Metal buffers
    bm_gpu_sparse *gpu;
    id<MTLBuffer> b_buf[2];
    id<MTLBuffer> c_buf[2];
    id<MTLBuffer> a_dense_mtl;

    // Apple MPSMatrixMultiplication
    MPSMatrixMultiplication *mps_mm;
    MPSMatrix *mps_mat_a;
    MPSMatrix *mps_mat_b;
    MPSMatrix *mps_mat_c;

    // Apple MPSGraph (L1, L0, executable)
    MPSGraph *mpsg;
    MPSGraphTensor *t_a, *t_b, *t_c;
    MPSGraphTensorData *td_a, *td_b, *td_c;
    NSDictionary *feeds;
    NSDictionary *res_dict;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    NSArray<MPSGraphTensorData *> *ex_in;
    NSArray<MPSGraphTensorData *> *ex_out;
} sp_vs_state;

static void sparse_release(void *state)
{
    sp_vs_state *st = state;
    if (st == NULL) {
        return;
    }
    @autoreleasepool {
        bm_gpu_sparse_free(st->gpu);
        bm_cpu_sparse_free(st->cpu);
        if (st->acc_d != NULL) {
            sparse_matrix_destroy(st->acc_d);
            st->acc_d = NULL;
        }
        if (st->acc_f != NULL) {
            sparse_matrix_destroy(st->acc_f);
            st->acc_f = NULL;
        }
        for (int s = 0; s < 2; s++) {
            free(st->cb[s]);
            free(st->cc[s]);
            st->b_buf[s] = nil;
            st->c_buf[s] = nil;
        }
        st->a_dense_mtl = nil;
        st->mps_mm = nil;
        st->mps_mat_a = nil;
        st->mps_mat_b = nil;
        st->mps_mat_c = nil;
        st->mpsg = nil;
        st->t_a = nil;
        st->t_b = nil;
        st->t_c = nil;
        st->td_a = nil;
        st->td_b = nil;
        st->td_c = nil;
        st->feeds = nil;
        st->res_dict = nil;
        st->ed_l1 = nil;
        st->ed_l0 = nil;
        st->ex_l1 = nil;
        st->ex_in = nil;
        st->ex_out = nil;
        free(st->row_ptr);
        free(st->col_idx);
        free(st->vals_ours);
        free(st->vals_base);
        free(st->acc_b_f32);
        free(st->acc_c_f32);
        free(st->solve_col_starts);
        free(st->solve_row_ind);
        free(st->a_dense_f32);
        free(st);
    }
}

// ---------------------------------------------------------------------------
// GPU Wait & Runners
// ---------------------------------------------------------------------------

static bm_status wait_cb(id<MTLCommandBuffer> cb, int use_event,
                         double *gpu_ns_out)
{
    if (use_event && gpu_ns_out == NULL) {
        uint64_t val = ++sp_sig;
        [cb encodeSignalEvent:sp_ev value:val];
        [cb commit];
        uint64_t deadline = bm_cpu_now_ns() + SP_SPIN_TIMEOUT_NS;
        while (sp_ev.signaledValue < val) {
            if (bm_cpu_now_ns() > deadline) {
                [sp_ev waitUntilSignaledValue:val timeoutMS:1000];
                if (sp_ev.signaledValue < val) {
                    return BM_ERR_GPU;
                }
                break;
            }
            __asm__ volatile("yield");
        }
        return BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        return BM_ERR_GPU;
    }
    if (gpu_ns_out != NULL) {
        CFTimeInterval s = cb.GPUStartTime;
        CFTimeInterval e = cb.GPUEndTime;
        *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
    }
    return BM_OK;
}

static bm_status run_ours_once(const sp_vs_state *st, int use_event,
                               double *gpu_ns_out)
{
    if (!st->ours_is_gpu) {
        return bm_cpu_sparse_run(st->cpu, 1.0, 0.0, st->cb[VS_OURS],
                                 st->cc[VS_OURS]);
    }
    if (st->ours_is_hetero) {
        return bm_gpu_sparse_run(st->gpu, 1.0, 0.0,
                                 (__bridge void *)st->b_buf[VS_OURS],
                                 (__bridge void *)st->c_buf[VS_OURS],
                                 BM_SPARSE_HETERO, gpu_ns_out);
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [sp_q commandBufferWithUnretainedReferences];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status s = bm_gpu_sparse_encode(
            st->gpu, (__bridge void *)cb, 1.0, 0.0,
            (__bridge void *)st->b_buf[VS_OURS], 0u,
            (__bridge void *)st->c_buf[VS_OURS], 0u);
        if (s != BM_OK) {
            return s;
        }
        return wait_cb(cb, use_event, gpu_ns_out);
    }
}

static bm_status run_base_once(const sp_vs_state *st, sp_cand_type ct,
                               int use_event, double *gpu_ns_out)
{
    uint32_t m = st->desc.m, k = st->desc.k, n = st->desc.n;
    switch (ct) {
    case SC_ACC_SPMV_D: {
        double *y = st->cc[VS_BASE];
        memset(y, 0, (size_t)m * sizeof(double));
        sparse_status rc = sparse_matrix_vector_product_dense_double(
            CblasNoTrans, 1.0, st->acc_d, st->cb[VS_BASE], 1, y, 1);
        return rc == SPARSE_SUCCESS ? BM_OK : BM_ERR_ARG;
    }
    case SC_ACC_SOLVE_D: {
        DenseVector_Double X = {.count = (int)k, .data = st->cb[VS_BASE]};
        DenseVector_Double Y = {.count = (int)m, .data = st->cc[VS_BASE]};
        SparseMultiply(1.0, st->solve_d, X, Y);
        return BM_OK;
    }
    case SC_ACC_SPMV_F: {
        float *y = st->ours_is_gpu ? (float *)st->c_buf[VS_BASE].contents
                                   : (float *)st->cc[VS_BASE];
        const float *x = st->ours_is_gpu
                             ? (const float *)st->b_buf[VS_BASE].contents
                             : (const float *)st->cb[VS_BASE];
        memset(y, 0, (size_t)m * sizeof(float));
        sparse_status rc = sparse_matrix_vector_product_dense_float(
            CblasNoTrans, 1.0f, st->acc_f, x, 1, y, 1);
        return rc == SPARSE_SUCCESS ? BM_OK : BM_ERR_ARG;
    }
    case SC_ACC_SOLVE_F: {
        float *x = st->ours_is_gpu ? (float *)st->b_buf[VS_BASE].contents
                                   : (float *)st->cb[VS_BASE];
        float *y = st->ours_is_gpu ? (float *)st->c_buf[VS_BASE].contents
                                   : (float *)st->cc[VS_BASE];
        DenseVector_Float X = {.count = (int)k, .data = x};
        DenseVector_Float Y = {.count = (int)m, .data = y};
        SparseMultiply(1.0f, st->solve_f, X, Y);
        return BM_OK;
    }
    case SC_ACC_SPMM_F: {
        float *c = (float *)st->c_buf[VS_BASE].contents;
        const float *b = (const float *)st->b_buf[VS_BASE].contents;
        memset(c, 0, (size_t)m * n * sizeof(float));
        sparse_status rc = sparse_matrix_product_dense_float(
            CblasRowMajor, CblasNoTrans, (sparse_dimension)n, 1.0f, st->acc_f,
            b, (sparse_stride)n, c, (sparse_stride)n);
        return rc == SPARSE_SUCCESS ? BM_OK : BM_ERR_ARG;
    }
    case SC_ACC_BSR_F32: {
        float *c = st->desc.dtype == BM_SPARSE_F16 ? st->acc_c_f32
                                                   : (float *)st->cc[VS_BASE];
        const float *b = st->desc.dtype == BM_SPARSE_F16
                             ? st->acc_b_f32
                             : (const float *)st->cb[VS_BASE];
        memset(c, 0, (size_t)m * n * sizeof(float));
        sparse_status rc = sparse_matrix_product_dense_float(
            CblasRowMajor, CblasNoTrans, (sparse_dimension)n, 1.0f, st->acc_f,
            b, (sparse_stride)n, c, (sparse_stride)n);
        return rc == SPARSE_SUCCESS ? BM_OK : BM_ERR_ARG;
    }
    case SC_CBLAS_SGEMM: {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)n,
                    (int)k, 1.0f, st->a_dense_f32, (int)k, st->cb[VS_BASE],
                    (int)n, 0.0f, st->cc[VS_BASE], (int)n);
        return BM_OK;
    }
    case SC_MPS_MM: {
        @autoreleasepool {
            id<MTLCommandBuffer> cb =
                [sp_q commandBufferWithUnretainedReferences];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            [st->mps_mm encodeToCommandBuffer:cb
                                   leftMatrix:st->mps_mat_a
                                  rightMatrix:st->mps_mat_b
                                 resultMatrix:st->mps_mat_c];
            return wait_cb(cb, use_event, gpu_ns_out);
        }
    }
    case SC_MPSG_L1:
    case SC_MPSG_L0: {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:sp_q];
            if (mcb == nil) {
                return BM_ERR_METAL;
            }
            MPSGraphExecutionDescriptor *ed =
                (ct == SC_MPSG_L1) ? st->ed_l1 : st->ed_l0;
            [st->mpsg encodeToCommandBuffer:mcb
                                      feeds:st->feeds
                           targetOperations:nil
                          resultsDictionary:st->res_dict
                        executionDescriptor:ed];
            return wait_cb(mcb, use_event, gpu_ns_out);
        }
    }
    case SC_MPSG_EX: {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:sp_q];
            if (mcb == nil) {
                return BM_ERR_METAL;
            }
            [st->ex_l1 encodeToCommandBuffer:mcb
                                 inputsArray:st->ex_in
                                resultsArray:st->ex_out
                         executionDescriptor:nil];
            return wait_cb(mcb, use_event, gpu_ns_out);
        }
    }
    }
    return BM_ERR_ARG;
}

static bm_status trial_base(const sp_vs_state *st, sp_cand_type ct, int is_gpu,
                            int use_event, double *med_ns, double *med_gpu_ns)
{
    uint64_t warm_cap = is_gpu ? SP_GPU_TRIAL_WARM_NS : SP_CPU_TRIAL_WARM_NS;
    int max_samples = is_gpu ? SP_GPU_TRIAL_SAMPLES : SP_CPU_TRIAL_SAMPLES;
    uint32_t calls = is_gpu ? 1u : st->calls;

    uint64_t w0 = bm_cpu_now_ns();
    uint64_t one_ns = 0u;
    do {
        uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t i = 0u; i < calls; i++) {
            bm_status s = run_base_once(st, ct, use_event, NULL);
            if (s != BM_OK) {
                return s;
            }
        }
        one_ns = bm_cpu_now_ns() - t0;
    } while (bm_cpu_now_ns() - w0 < warm_cap);

    // For very slow fallback baselines (>50 ms per call), 3 timed samples keep
    // prepare snappy without compromising the median.
    int n_samp = (one_ns > 50000000ull && max_samples > 3) ? 3 : max_samples;
    double ws[SP_CPU_TRIAL_SAMPLES];
    double gs[SP_CPU_TRIAL_SAMPLES];
    for (int i = 0; i < n_samp; i++) {
        double g = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t j = 0u; j < calls; j++) {
            bm_status s = run_base_once(st, ct, use_event,
                                        (is_gpu && med_gpu_ns != NULL) ? &g
                                                                       : NULL);
            if (s != BM_OK) {
                return s;
            }
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        ws[i] = (double)dt / (double)calls;
        gs[i] = g;
    }
    qsort(ws, (size_t)n_samp, sizeof ws[0], cmp_double);
    *med_ns = ws[n_samp / 2];
    if (med_gpu_ns != NULL) {
        qsort(gs, (size_t)n_samp, sizeof gs[0], cmp_double);
        *med_gpu_ns = gs[n_samp / 2];
    }
    return BM_OK;
}

static bm_status trial_ours_gpu(const sp_vs_state *st, int use_event,
                                double *med_ns, double *med_gpu_ns)
{
    uint64_t w0 = bm_cpu_now_ns();
    int w_iters = 0;
    // Give hetero at least 5 warmup calls so adaptive GPU/CPU split calibrates.
    int min_w = st->ours_is_hetero ? 5 : 1;
    do {
        bm_status s = run_ours_once(st, use_event, NULL);
        if (s != BM_OK) {
            return s;
        }
        w_iters++;
    } while (w_iters < min_w || bm_cpu_now_ns() - w0 < SP_GPU_TRIAL_WARM_NS);

    double ws[SP_GPU_TRIAL_SAMPLES];
    double gs[SP_GPU_TRIAL_SAMPLES];
    for (int i = 0; i < SP_GPU_TRIAL_SAMPLES; i++) {
        double g = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s =
            run_ours_once(st, use_event, med_gpu_ns != NULL ? &g : NULL);
        uint64_t dt = bm_cpu_now_ns() - t0;
        if (s != BM_OK) {
            return s;
        }
        ws[i] = (double)dt;
        gs[i] = g;
    }
    qsort(ws, SP_GPU_TRIAL_SAMPLES, sizeof ws[0], cmp_double);
    *med_ns = ws[SP_GPU_TRIAL_SAMPLES / 2];
    if (med_gpu_ns != NULL) {
        qsort(gs, SP_GPU_TRIAL_SAMPLES, sizeof gs[0], cmp_double);
        *med_gpu_ns = gs[SP_GPU_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status sparse_sample(void *state, int side, uint32_t calls,
                               uint64_t *ns)
{
    sp_vs_state *st = state;
    uint64_t t0 = bm_cpu_now_ns();
    if (side == VS_OURS) {
        for (uint32_t i = 0u; i < calls; i++) {
            bm_status s = run_ours_once(st, st->ours_use_event, NULL);
            if (s != BM_OK) {
                return s;
            }
        }
    } else {
        sp_cand_type ct = st->cand_types[st->base_idx];
        for (uint32_t i = 0u; i < calls; i++) {
            bm_status s = run_base_once(st, ct, st->base_use_event, NULL);
            if (s != BM_OK) {
                return s;
            }
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Apple Baseline Construction Helpers
// ---------------------------------------------------------------------------

static bm_status build_acc_point_d(sp_vs_state *st)
{
    uint32_t m = st->desc.m, k = st->desc.k, nnz = st->desc.nnz;
    st->acc_d =
        sparse_matrix_create_double((sparse_dimension)m, (sparse_dimension)k);
    if (st->acc_d == NULL) {
        return BM_ERR_MEMORY;
    }
    sparse_index *jb = malloc((size_t)k * sizeof(sparse_index));
    if (!jb) {
        return BM_ERR_MEMORY;
    }
    const double *vals = st->vals_base;
    for (uint32_t r = 0u; r < m; r++) {
        uint32_t p0 = st->row_ptr[r], p1 = st->row_ptr[r + 1u];
        if (p1 == p0) {
            continue;
        }
        for (uint32_t p = p0; p < p1; p++) {
            jb[p - p0] = (sparse_index)st->col_idx[p];
        }
        sparse_insert_row_double(st->acc_d, (sparse_index)r,
                                 (sparse_index)(p1 - p0), vals + p0, jb);
    }
    free(jb);
    sparse_commit(st->acc_d);

    st->solve_col_starts = malloc(((size_t)m + 1u) * sizeof(long));
    st->solve_row_ind =
        malloc((size_t)(nnz > 0u ? nnz : 1u) * sizeof(int));
    if (!st->solve_col_starts || !st->solve_row_ind) {
        return BM_ERR_MEMORY;
    }
    for (uint32_t r = 0u; r <= m; r++) {
        st->solve_col_starts[r] = (long)st->row_ptr[r];
    }
    for (uint32_t p = 0u; p < nnz; p++) {
        st->solve_row_ind[p] = (int)st->col_idx[p];
    }
    SparseMatrixStructure sm = {
        .rowCount = (int)k,
        .columnCount = (int)m,
        .columnStarts = st->solve_col_starts,
        .rowIndices = st->solve_row_ind,
        .attributes = {.transpose = true},
        .blockSize = 1,
    };
    st->solve_d =
        (SparseMatrix_Double){.structure = sm, .data = st->vals_base};
    st->has_solve_d = 1;
    return BM_OK;
}

static bm_status build_acc_point_f(sp_vs_state *st, int want_solve)
{
    uint32_t m = st->desc.m, k = st->desc.k, nnz = st->desc.nnz;
    st->acc_f =
        sparse_matrix_create_float((sparse_dimension)m, (sparse_dimension)k);
    if (st->acc_f == NULL) {
        return BM_ERR_MEMORY;
    }
    sparse_index *jb = malloc((size_t)k * sizeof(sparse_index));
    if (!jb) {
        return BM_ERR_MEMORY;
    }
    const float *vals = st->vals_base;
    for (uint32_t r = 0u; r < m; r++) {
        uint32_t p0 = st->row_ptr[r], p1 = st->row_ptr[r + 1u];
        if (p1 == p0) {
            continue;
        }
        for (uint32_t p = p0; p < p1; p++) {
            jb[p - p0] = (sparse_index)st->col_idx[p];
        }
        sparse_insert_row_float(st->acc_f, (sparse_index)r,
                                (sparse_index)(p1 - p0), vals + p0, jb);
    }
    free(jb);
    sparse_commit(st->acc_f);

    if (want_solve) {
        st->solve_col_starts = malloc(((size_t)m + 1u) * sizeof(long));
        st->solve_row_ind =
            malloc((size_t)(nnz > 0u ? nnz : 1u) * sizeof(int));
        if (!st->solve_col_starts || !st->solve_row_ind) {
            return BM_ERR_MEMORY;
        }
        for (uint32_t r = 0u; r <= m; r++) {
            st->solve_col_starts[r] = (long)st->row_ptr[r];
        }
        for (uint32_t p = 0u; p < nnz; p++) {
            st->solve_row_ind[p] = (int)st->col_idx[p];
        }
        SparseMatrixStructure sm = {
            .rowCount = (int)k,
            .columnCount = (int)m,
            .columnStarts = st->solve_col_starts,
            .rowIndices = st->solve_row_ind,
            .attributes = {.transpose = true},
            .blockSize = 1,
        };
        st->solve_f =
            (SparseMatrix_Float){.structure = sm, .data = st->vals_base};
        st->has_solve_f = 1;
    }
    return BM_OK;
}

static bm_status build_acc_bsr_f32(sp_vs_state *st)
{
    uint32_t bs = st->desc.block_size;
    uint32_t mb = st->desc.m / bs;
    uint32_t kb = st->desc.k / bs;
    size_t blk_el = (size_t)bs * bs;
    st->acc_f = sparse_matrix_block_create_float(
        (sparse_dimension)mb, (sparse_dimension)kb, (sparse_dimension)bs,
        (sparse_dimension)bs);
    if (st->acc_f == NULL) {
        return BM_ERR_MEMORY;
    }
    float *tmp_blk = NULL;
    if (st->desc.dtype == BM_SPARSE_F16) {
        tmp_blk = malloc(blk_el * sizeof(float));
        if (!tmp_blk) {
            return BM_ERR_MEMORY;
        }
    }
    for (uint32_t br = 0u; br < mb; br++) {
        for (uint32_t p = st->row_ptr[br]; p < st->row_ptr[br + 1u]; p++) {
            const float *src;
            if (st->desc.dtype == BM_SPARSE_F16) {
                const uint16_t *hb =
                    (const uint16_t *)st->vals_base + (size_t)p * blk_el;
                for (size_t e = 0u; e < blk_el; e++) {
                    tmp_blk[e] = f16_to_f32(hb[e]);
                }
                src = tmp_blk;
            } else {
                src = (const float *)st->vals_base + (size_t)p * blk_el;
            }
            sparse_insert_block_float(st->acc_f, src, (sparse_stride)bs, 1,
                                      (sparse_index)br,
                                      (sparse_index)st->col_idx[p]);
        }
    }
    free(tmp_blk);
    sparse_commit(st->acc_f);

    if (st->desc.dtype == BM_SPARSE_F16) {
        size_t b_el = (size_t)st->desc.k * st->desc.n;
        size_t c_el = (size_t)st->desc.m * st->desc.n;
        st->acc_b_f32 = malloc(b_el * sizeof(float));
        st->acc_c_f32 = malloc(c_el * sizeof(float));
        if (!st->acc_b_f32 || !st->acc_c_f32) {
            return BM_ERR_MEMORY;
        }
        const uint16_t *hb = st->b_buf[VS_BASE].contents;
        for (size_t i = 0u; i < b_el; i++) {
            st->acc_b_f32[i] = f16_to_f32(hb[i]);
        }
    }
    return BM_OK;
}

static void materialize_dense_a(const bm_sparse_desc *d,
                                const uint32_t *row_ptr,
                                const uint32_t *col_idx, const void *vals,
                                void *dst)
{
    size_t elem_b = (d->dtype == BM_SPARSE_F16) ? 2u : 4u;
    memset(dst, 0, (size_t)d->m * d->k * elem_b);
    if (d->format == BM_SPARSE_CSR) {
        if (d->dtype == BM_SPARSE_F32) {
            float *ad = dst;
            const float *vv = vals;
            for (uint32_t r = 0u; r < d->m; r++) {
                float *row = ad + (size_t)r * d->k;
                for (uint32_t p = row_ptr[r]; p < row_ptr[r + 1u]; p++) {
                    row[col_idx[p]] = vv[p];
                }
            }
        } else {
            uint16_t *ad = dst;
            const uint16_t *vv = vals;
            for (uint32_t r = 0u; r < d->m; r++) {
                uint16_t *row = ad + (size_t)r * d->k;
                for (uint32_t p = row_ptr[r]; p < row_ptr[r + 1u]; p++) {
                    row[col_idx[p]] = vv[p];
                }
            }
        }
        return;
    }

    uint32_t bs = d->block_size;
    uint32_t mb = d->m / bs;
    size_t blk_el = (size_t)bs * bs;
    for (uint32_t br = 0u; br < mb; br++) {
        for (uint32_t p = row_ptr[br]; p < row_ptr[br + 1u]; p++) {
            uint32_t bc = col_idx[p];
            for (uint32_t lr = 0u; lr < bs; lr++) {
                size_t dst_off =
                    ((size_t)(br * bs + lr) * d->k + (size_t)bc * bs) * elem_b;
                size_t src_off = ((size_t)p * blk_el + (size_t)lr * bs) * elem_b;
                memcpy((uint8_t *)dst + dst_off, (const uint8_t *)vals + src_off,
                       (size_t)bs * elem_b);
            }
        }
    }
}

static bm_status build_apple_dense_gpu_baselines(sp_vs_state *st,
                                                 char *message,
                                                 size_t message_size)
{
    uint32_t m = st->desc.m, n = st->desc.n, k = st->desc.k;
    int is_f16 = (st->desc.dtype == BM_SPARSE_F16);
    size_t elem_b = is_f16 ? 2u : 4u;
    size_t a_bytes = (size_t)m * k * elem_b;

    st->a_dense_mtl = [sp_dev newBufferWithLength:a_bytes
                                          options:MTLResourceStorageModeShared];
    if (st->a_dense_mtl == nil) {
        snprintf(message, message_size,
                 "Metal refused dense baseline A buffer (%zu bytes)", a_bytes);
        return BM_ERR_MEMORY;
    }
    materialize_dense_a(&st->desc, st->row_ptr, st->col_idx, st->vals_base,
                        st->a_dense_mtl.contents);

    MPSDataType dt = is_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;

    // 1. MPSMatrixMultiplication
    MPSMatrixDescriptor *da =
        [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                              columns:k
                                             rowBytes:(NSUInteger)k * elem_b
                                             dataType:dt];
    MPSMatrixDescriptor *db =
        [MPSMatrixDescriptor matrixDescriptorWithRows:k
                                              columns:n
                                             rowBytes:(NSUInteger)n * elem_b
                                             dataType:dt];
    MPSMatrixDescriptor *dc =
        [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                              columns:n
                                             rowBytes:(NSUInteger)n * elem_b
                                             dataType:dt];
    st->mps_mat_a = [[MPSMatrix alloc] initWithBuffer:st->a_dense_mtl
                                           descriptor:da];
    st->mps_mat_b = [[MPSMatrix alloc] initWithBuffer:st->b_buf[VS_BASE]
                                           descriptor:db];
    st->mps_mat_c = [[MPSMatrix alloc] initWithBuffer:st->c_buf[VS_BASE]
                                           descriptor:dc];
    st->mps_mm = [[MPSMatrixMultiplication alloc] initWithDevice:sp_dev
                                                   transposeLeft:NO
                                                  transposeRight:NO
                                                      resultRows:m
                                                   resultColumns:n
                                                 interiorColumns:k
                                                           alpha:1.0
                                                            beta:0.0];
    if (!st->mps_mat_a || !st->mps_mat_b || !st->mps_mat_c || !st->mps_mm) {
        snprintf(message, message_size, "failed to create MPSMatrixMultiplication");
        return BM_ERR_METAL;
    }

    // 2. MPSGraph (L1, L0, compiled executable)
    st->mpsg = [MPSGraph new];
    st->t_a = [st->mpsg placeholderWithShape:@[ @(m), @(k) ]
                                    dataType:dt
                                        name:@"A"];
    st->t_b = [st->mpsg placeholderWithShape:@[ @(k), @(n) ]
                                    dataType:dt
                                        name:@"B"];
    st->t_c = [st->mpsg matrixMultiplicationWithPrimaryTensor:st->t_a
                                              secondaryTensor:st->t_b
                                                         name:@"C"];
    st->td_a = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->a_dense_mtl
                                                       shape:@[ @(m), @(k) ]
                                                    dataType:dt];
    st->td_b = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_buf[VS_BASE]
                                                       shape:@[ @(k), @(n) ]
                                                    dataType:dt];
    st->td_c = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->c_buf[VS_BASE]
                                                       shape:@[ @(m), @(n) ]
                                                    dataType:dt];
    st->feeds = @{st->t_a : st->td_a, st->t_b : st->td_b};
    st->res_dict = @{st->t_c : st->td_c};

    MPSGraphCompilationDescriptor *cd_l1 = [MPSGraphCompilationDescriptor new];
    cd_l1.optimizationLevel = MPSGraphOptimizationLevel1;
    st->ed_l1 = [MPSGraphExecutionDescriptor new];
    st->ed_l1.compilationDescriptor = cd_l1;

    MPSGraphCompilationDescriptor *cd_l0 = [MPSGraphCompilationDescriptor new];
    cd_l0.optimizationLevel = MPSGraphOptimizationLevel0;
    st->ed_l0 = [MPSGraphExecutionDescriptor new];
    st->ed_l0.compilationDescriptor = cd_l0;

    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:sp_dev];
    MPSGraphShapedType *st_a =
        [[MPSGraphShapedType alloc] initWithShape:@[ @(m), @(k) ] dataType:dt];
    MPSGraphShapedType *st_b =
        [[MPSGraphShapedType alloc] initWithShape:@[ @(k), @(n) ] dataType:dt];
    st->ex_l1 = [st->mpsg compileWithDevice:gdev
                                      feeds:@{st->t_a : st_a, st->t_b : st_b}
                              targetTensors:@[ st->t_c ]
                           targetOperations:nil
                      compilationDescriptor:cd_l1];
    if (st->ex_l1 != nil) {
        NSMutableArray<MPSGraphTensorData *> *arr = [NSMutableArray array];
        for (MPSGraphTensor *ft in st->ex_l1.feedTensors) {
            if (ft == st->t_a) {
                [arr addObject:st->td_a];
            } else if (ft == st->t_b) {
                [arr addObject:st->td_b];
            }
        }
        st->ex_in = arr;
        st->ex_out = @[ st->td_c ];
    }
    return BM_OK;
}

static void copy_acc_f32_to_f16_buf(const float *src, uint16_t *dst,
                                    size_t count)
{
    for (size_t i = 0u; i < count; i++) {
        dst[i] = f32_to_f16(src[i]);
    }
}

// ---------------------------------------------------------------------------
// Entry Point: vs_sparse_prepare
// ---------------------------------------------------------------------------

bm_status vs_sparse_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    if (!request || !pair || !request->name) {
        return BM_ERR_ARG;
    }

    sp_vs_kind kind;
    if (strcmp(request->name, "cpu.spmv.f64") == 0) {
        kind = SP_VS_CPU_SPMV_F64;
    } else if (strcmp(request->name, "gpu.spmv.f32") == 0) {
        kind = SP_VS_GPU_SPMV_F32;
    } else if (strcmp(request->name, "gpu.spmm.csr.f32") == 0) {
        kind = SP_VS_GPU_CSR_F32;
    } else if (strcmp(request->name, "gpu.spmm.bsr.f16") == 0) {
        kind = SP_VS_GPU_BSR_F16;
    } else if (strcmp(request->name, "cpu.spmm.bsr.f32") == 0) {
        kind = SP_VS_CPU_BSR_F32;
    } else if (strcmp(request->name, "sparse.hetero.bsr.f16") == 0) {
        kind = SP_VS_HETERO_BSR_F16;
    } else {
        snprintf(message, message_size, "unknown sparse vs case %s",
                 request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != 3 || request->dims[0] == 0u ||
        request->dims[1] == 0u || request->dims[2] == 0u) {
        snprintf(message, message_size, "%s expects 3 positive dimensions",
                 request->name);
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        memset(pair, 0, sizeof *pair);
        sp_vs_state *st = calloc(1u, sizeof *st);
        if (!st) {
            return BM_ERR_MEMORY;
        }
        st->kind = kind;
        st->corrupt = request->corrupt;

        int is_spmv = (kind == SP_VS_CPU_SPMV_F64 || kind == SP_VS_GPU_SPMV_F32);
        int is_bsr = (kind == SP_VS_GPU_BSR_F16 || kind == SP_VS_CPU_BSR_F32 ||
                      kind == SP_VS_HETERO_BSR_F16);
        st->ours_is_gpu =
            (kind == SP_VS_GPU_SPMV_F32 || kind == SP_VS_GPU_CSR_F32 ||
             kind == SP_VS_GPU_BSR_F16 || kind == SP_VS_HETERO_BSR_F16);
        st->ours_is_hetero = (kind == SP_VS_HETERO_BSR_F16);

        uint32_t m = (uint32_t)request->dims[0];
        uint32_t k, n, avg_deg;
        int powerlaw = 0;

        if (is_spmv) {
            k = (uint32_t)request->dims[1];
            n = 1u;
            avg_deg = (uint32_t)request->dims[2];
            // Adversarial power-law hub-row benchmark at 65536x65536x64.
            powerlaw = (m == 65536u && k == 65536u && avg_deg == 64u);
        } else {
            n = (uint32_t)request->dims[1];
            k = (uint32_t)request->dims[2];
            if (is_bsr) {
                if ((m % 32u) != 0u || (k % 32u) != 0u) {
                    sparse_release(st);
                    snprintf(message, message_size,
                             "%s requires M and K divisible by 32",
                             request->name);
                    return BM_ERR_ARG;
                }
                uint32_t kb = k / 32u;
                // 85% block sparsity -> 15% active 32x32 blocks.
                avg_deg = (kb * 15u + 50u) / 100u;
                if (avg_deg == 0u) {
                    avg_deg = 1u;
                }
            } else {
                // CSR SpMM: 95% sparsity -> 5% active entries per row.
                avg_deg = k / 20u;
                if (avg_deg == 0u) {
                    avg_deg = 1u;
                }
            }
        }

        bm_sparse_dtype dt = (kind == SP_VS_CPU_SPMV_F64)
                                 ? BM_SPARSE_F64
                                 : ((kind == SP_VS_GPU_BSR_F16 ||
                                     kind == SP_VS_HETERO_BSR_F16)
                                        ? BM_SPARSE_F16
                                        : BM_SPARSE_F32);
        uint32_t bs = is_bsr ? 32u : 1u;
        uint32_t rows = m / bs;
        uint32_t cols = k / bs;

        uint32_t seed =
            0x9000u ^ ((uint32_t)kind * 97u) ^ (m * 17u) ^ (n * 31u) ^ (k * 131u);
        uint32_t nnz = 0u;
        bm_status status = build_sparse_structure(
            rows, cols, avg_deg, powerlaw, seed, &st->row_ptr, &st->col_idx,
            &nnz);
        if (status != BM_OK) {
            sparse_release(st);
            snprintf(message, message_size,
                     "failed to generate sparse matrix structure");
            return status;
        }

        bm_sparse_desc desc = {
            .format = is_bsr ? BM_SPARSE_BSR : BM_SPARSE_CSR,
            .dtype = dt,
            .m = m,
            .k = k,
            .n = n,
            .nnz = nnz,
            .block_size = bs,
        };
        st->desc = desc;

        size_t elem_b = (dt == BM_SPARSE_F64) ? 8u
                                              : (dt == BM_SPARSE_F32 ? 4u : 2u);
        size_t val_bytes = bm_sparse_values_bytes(&desc);
        size_t val_elems = val_bytes / elem_b;
        size_t b_elems = (size_t)k * n;
        size_t c_elems = (size_t)m * n;
        size_t b_bytes = b_elems * elem_b;
        size_t c_bytes = c_elems * elem_b;

        st->vals_ours = malloc(val_bytes > 0u ? val_bytes : 8u);
        st->vals_base = malloc(val_bytes > 0u ? val_bytes : 8u);
        if (!st->vals_ours || !st->vals_base) {
            sparse_release(st);
            return BM_ERR_MEMORY;
        }
        double val_scale = is_bsr ? 0.5 : (is_spmv ? 1.0 : 0.5);
        fill_vals(st->vals_ours, dt, val_elems, seed ^ 0x1357u, val_scale);
        memcpy(st->vals_base, st->vals_ours, val_bytes);

        if (st->ours_is_gpu) {
            status = open_metal(message, message_size);
            if (status != BM_OK) {
                sparse_release(st);
                return status;
            }
            for (int s = 0; s < 2; s++) {
                st->b_buf[s] =
                    [sp_dev newBufferWithLength:b_bytes
                                        options:MTLResourceStorageModeShared];
                st->c_buf[s] =
                    [sp_dev newBufferWithLength:c_bytes
                                        options:MTLResourceStorageModeShared];
                if (!st->b_buf[s] || !st->c_buf[s]) {
                    sparse_release(st);
                    snprintf(message, message_size,
                             "Metal refused B/C shared buffers");
                    return BM_ERR_MEMORY;
                }
            }
            fill_vals(st->b_buf[VS_OURS].contents, dt, b_elems, seed ^ 0x2468u,
                      val_scale);
            memcpy(st->b_buf[VS_BASE].contents, st->b_buf[VS_OURS].contents,
                   b_bytes);
        } else {
            for (int s = 0; s < 2; s++) {
                st->cb[s] = malloc(b_bytes);
                st->cc[s] = malloc(c_bytes);
                if (!st->cb[s] || !st->cc[s]) {
                    sparse_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            fill_vals(st->cb[VS_OURS], dt, b_elems, seed ^ 0x2468u, val_scale);
            memcpy(st->cb[VS_BASE], st->cb[VS_OURS], b_bytes);
        }

        // Exact 100%-element pure-double reference
        double *ref = malloc(c_elems * sizeof(double));
        double *abss = malloc(c_elems * sizeof(double));
        if (!ref || !abss) {
            free(ref);
            free(abss);
            sparse_release(st);
            return BM_ERR_MEMORY;
        }
        const void *b_ref_ptr =
            st->ours_is_gpu ? st->b_buf[VS_OURS].contents : st->cb[VS_OURS];
        status = build_double_ref(&desc, st->row_ptr, st->col_idx,
                                  st->vals_ours, b_ref_ptr, ref, abss);
        if (status != BM_OK) {
            free(ref);
            free(abss);
            sparse_release(st);
            return status;
        }

        // Compute ideal bytes & flops
        double scalar_nnz = (double)nnz * (double)bs * (double)bs;
        pair->bytes = (double)val_bytes + (double)nnz * sizeof(uint32_t) +
                      (double)(rows + 1u) * sizeof(uint32_t) +
                      (double)b_bytes + (double)c_bytes;
        pair->flops = 2.0 * scalar_nnz * (double)n;

        // Calls per hot sample: 1 for GPU/HETERO, scaled to ~4M flops for CPU
        if (st->ours_is_gpu) {
            st->calls = 1u;
        } else {
            uint32_t c = pair->flops < 4e6 ? (uint32_t)(4e6 / pair->flops) : 1u;
            if (c < 1u) {
                c = 1u;
            }
            if (c > 64u) {
                c = 64u;
            }
            st->calls = c;
        }
        pair->calls = st->calls;

        // Build our plan
        if (st->ours_is_gpu) {
            status = bm_gpu_sparse_create(
                (__bridge void *)sp_dev, (__bridge void *)sp_q, &desc,
                st->row_ptr, st->col_idx, st->vals_ours, &st->gpu, message,
                message_size);
            if (status == BM_OK) {
                status = bm_gpu_sparse_prepare(
                    st->gpu,
                    st->ours_is_hetero ? BM_SPARSE_HETERO : BM_SPARSE_GPU,
                    message, message_size);
            }
        } else {
            status = bm_cpu_sparse_create(&desc, st->row_ptr, st->col_idx,
                                          st->vals_ours, 0u, &st->cpu);
        }
        if (status != BM_OK) {
            free(ref);
            free(abss);
            sparse_release(st);
            return status;
        }

        // Build Apple baselines for this case
        st->cand_count = 0;
        if (kind == SP_VS_CPU_SPMV_F64) {
            status = build_acc_point_d(st);
            if (status != BM_OK) {
                free(ref);
                free(abss);
                sparse_release(st);
                return status;
            }
            st->cand_types[0] = SC_ACC_SPMV_D;
            st->cand_name[0] = "acc.spmv.d";
            st->cand_is_gpu[0] = 0;
            st->cand_types[1] = SC_ACC_SOLVE_D;
            st->cand_name[1] = "acc.solve.d";
            st->cand_is_gpu[1] = 0;
            st->cand_count = 2;
        } else if (kind == SP_VS_GPU_SPMV_F32) {
            status = build_acc_point_f(st, 1);
            if (status != BM_OK) {
                free(ref);
                free(abss);
                sparse_release(st);
                return status;
            }
            st->cand_types[0] = SC_ACC_SPMV_F;
            st->cand_name[0] = "acc.spmv.f";
            st->cand_is_gpu[0] = 0;
            st->cand_types[1] = SC_ACC_SOLVE_F;
            st->cand_name[1] = "acc.solve.f";
            st->cand_is_gpu[1] = 0;
            st->cand_count = 2;
        } else if (kind == SP_VS_GPU_CSR_F32) {
            status = build_acc_point_f(st, 0);
            if (status == BM_OK) {
                status = build_apple_dense_gpu_baselines(st, message,
                                                         message_size);
            }
            if (status != BM_OK) {
                free(ref);
                free(abss);
                sparse_release(st);
                return status;
            }
            st->cand_types[st->cand_count] = SC_ACC_SPMM_F;
            st->cand_name[st->cand_count] = "acc.spmm.f";
            st->cand_is_gpu[st->cand_count++] = 0;
            st->cand_types[st->cand_count] = SC_MPS_MM;
            st->cand_name[st->cand_count] = "mps.mm";
            st->cand_is_gpu[st->cand_count++] = 1;
            st->cand_types[st->cand_count] = SC_MPSG_L1;
            st->cand_name[st->cand_count] = "mpsg.l1";
            st->cand_is_gpu[st->cand_count++] = 1;
            st->cand_types[st->cand_count] = SC_MPSG_L0;
            st->cand_name[st->cand_count] = "mpsg.l0";
            st->cand_is_gpu[st->cand_count++] = 1;
            if (st->ex_l1 != nil) {
                st->cand_types[st->cand_count] = SC_MPSG_EX;
                st->cand_name[st->cand_count] = "mpsg.ex";
                st->cand_is_gpu[st->cand_count++] = 1;
            }
        } else if (kind == SP_VS_GPU_BSR_F16 || kind == SP_VS_HETERO_BSR_F16) {
            status = build_acc_bsr_f32(st);
            if (status == BM_OK) {
                status = build_apple_dense_gpu_baselines(st, message,
                                                         message_size);
            }
            if (status != BM_OK) {
                free(ref);
                free(abss);
                sparse_release(st);
                return status;
            }
            st->cand_types[st->cand_count] = SC_ACC_BSR_F32;
            st->cand_name[st->cand_count] = "acc.bsr.f32";
            st->cand_is_gpu[st->cand_count++] = 0;
            st->cand_types[st->cand_count] = SC_MPS_MM;
            st->cand_name[st->cand_count] = "mps.mm";
            st->cand_is_gpu[st->cand_count++] = 1;
            st->cand_types[st->cand_count] = SC_MPSG_L1;
            st->cand_name[st->cand_count] = "mpsg.l1";
            st->cand_is_gpu[st->cand_count++] = 1;
            st->cand_types[st->cand_count] = SC_MPSG_L0;
            st->cand_name[st->cand_count] = "mpsg.l0";
            st->cand_is_gpu[st->cand_count++] = 1;
            if (st->ex_l1 != nil) {
                st->cand_types[st->cand_count] = SC_MPSG_EX;
                st->cand_name[st->cand_count] = "mpsg.ex";
                st->cand_is_gpu[st->cand_count++] = 1;
            }
        } else {
            // SP_VS_CPU_BSR_F32: Accelerate native 32x32 BSR vs dense cblas_sgemm
            status = build_acc_bsr_f32(st);
            if (status == BM_OK) {
                st->a_dense_f32 = malloc((size_t)m * k * sizeof(float));
                if (!st->a_dense_f32) {
                    status = BM_ERR_MEMORY;
                } else {
                    materialize_dense_a(&desc, st->row_ptr, st->col_idx,
                                        st->vals_base, st->a_dense_f32);
                }
            }
            if (status != BM_OK) {
                free(ref);
                free(abss);
                sparse_release(st);
                return status;
            }
            st->cand_types[0] = SC_ACC_BSR_F32;
            st->cand_name[0] = "acc.bsr.f32";
            st->cand_is_gpu[0] = 0;
            st->cand_types[1] = SC_CBLAS_SGEMM;
            st->cand_name[1] = "cblas_sgemm";
            st->cand_is_gpu[1] = 0;
            st->cand_count = 2;
        }

        // Race every Apple baseline (disqualifying any that fail accuracy)
        int best = -1;
        double best_ns = INFINITY;
        double best_gpu_ns = 0.0;
        size_t used = 0u;
        pair->trials[0] = '\0';

        void *base_out_ptr =
            st->ours_is_gpu ? st->c_buf[VS_BASE].contents : st->cc[VS_BASE];
        void *ours_out_ptr =
            st->ours_is_gpu ? st->c_buf[VS_OURS].contents : st->cc[VS_OURS];

        for (int ci = 0; ci < st->cand_count; ci++) {
            sp_cand_type ct = st->cand_types[ci];
            int cgpu = st->cand_is_gpu[ci];
            memset(base_out_ptr, 0, c_bytes);
            bm_status cs = run_base_once(st, ct, 0, NULL);
            int cpass = 0;
            char ctxt[160] = "";
            if (cs == BM_OK) {
                if (ct == SC_ACC_BSR_F32 && dt == BM_SPARSE_F16) {
                    copy_acc_f32_to_f16_buf(st->acc_c_f32, base_out_ptr,
                                            c_elems);
                }
                check_sparse_out(&desc, st->row_ptr, base_out_ptr, ref, abss,
                                 0.0, &cpass, ctxt, sizeof ctxt);
            }
            if (cs == BM_OK && cpass) {
                double wns = INFINITY, gns = 0.0;
                cs = trial_base(st, ct, cgpu, 0, &wns, cgpu ? &gns : NULL);
                if (cs == BM_OK && isfinite(wns) && wns > 0.0) {
                    if (used < sizeof pair->trials) {
                        int wr = snprintf(pair->trials + used,
                                          sizeof pair->trials - used,
                                          "%s%s=%.0f", used == 0u ? "" : " ",
                                          st->cand_name[ci], wns);
                        if (wr > 0) {
                            used += (size_t)wr;
                        }
                    }
                    if (wns < best_ns) {
                        best = ci;
                        best_ns = wns;
                        best_gpu_ns = gns;
                    }
                }
            }
        }

        if (best < 0) {
            free(ref);
            free(abss);
            sparse_release(st);
            snprintf(message, message_size,
                     "%s: no Apple baseline passed accuracy check",
                     request->name);
            return BM_ERR_GPU;
        }
        st->base_idx = best;
        st->base_is_gpu = st->cand_is_gpu[best];
        st->base_gpu_ns = best_gpu_ns;
        st->base_use_event = 0;

        // Symmetric MTLSharedEvent (.ev) spin-wait trial if winning base is GPU
        if (st->base_is_gpu) {
            double ev_ns = INFINITY;
            status = trial_base(st, st->cand_types[best], 1, 1, &ev_ns, NULL);
            if (status != BM_OK) {
                free(ref);
                free(abss);
                sparse_release(st);
                return status;
            }
            if (isfinite(ev_ns) && ev_ns > 0.0 && used < sizeof pair->trials) {
                int wr = snprintf(pair->trials + used,
                                  sizeof pair->trials - used, " %s.ev=%.0f",
                                  st->cand_name[best], ev_ns);
                if (wr > 0) {
                    used += (size_t)wr;
                }
            }
            st->base_use_event = (ev_ns < best_ns) ? 1 : 0;
        }

        // Final verified check run of winning Apple baseline
        memset(base_out_ptr, 0, c_bytes);
        status = run_base_once(st, st->cand_types[best], st->base_use_event,
                               NULL);
        if (status != BM_OK) {
            free(ref);
            free(abss);
            sparse_release(st);
            return status;
        }
        if (st->cand_types[best] == SC_ACC_BSR_F32 && dt == BM_SPARSE_F16) {
            copy_acc_f32_to_f16_buf(st->acc_c_f32, base_out_ptr, c_elems);
        }
        check_sparse_out(&desc, st->row_ptr, base_out_ptr, ref, abss,
                         st->base_is_gpu ? st->base_gpu_ns : 0.0,
                         &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                         sizeof pair->check[VS_BASE]);

        // Trial and verify ours
        if (st->ours_is_gpu) {
            double ow_wait = INFINITY, ow_ev = INFINITY;
            status = trial_ours_gpu(st, 0, &ow_wait, &st->ours_gpu_ns);
            if (status == BM_OK && !st->ours_is_hetero) {
                status = trial_ours_gpu(st, 1, &ow_ev, NULL);
            }
            if (status != BM_OK) {
                free(ref);
                free(abss);
                sparse_release(st);
                return status;
            }
            st->ours_use_event =
                st->ours_is_hetero ? 1 : ((ow_ev < ow_wait) ? 1 : 0);
        }

        memset(ours_out_ptr, 0, c_bytes);
        status = run_ours_once(st, st->ours_use_event, NULL);
        if (status != BM_OK) {
            free(ref);
            free(abss);
            sparse_release(st);
            return status;
        }
        check_sparse_out(&desc, st->row_ptr, ours_out_ptr, ref, abss,
                         st->ours_is_gpu ? st->ours_gpu_ns : 0.0,
                         &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                         sizeof pair->check[VS_OURS]);

        // --corrupt ours|base verification
        if (st->corrupt == VS_OURS || st->corrupt == VS_BASE) {
            int s = st->corrupt;
            void *p = (s == VS_OURS) ? ours_out_ptr : base_out_ptr;
            if (dt == BM_SPARSE_F64) {
                ((double *)p)[0] = NAN;
            } else if (dt == BM_SPARSE_F32) {
                ((float *)p)[0] = NAN;
            } else {
                ((uint16_t *)p)[0] = 0x7e00u;
            }
            check_sparse_out(&desc, st->row_ptr, p, ref, abss,
                             (s == VS_OURS)
                                 ? (st->ours_is_gpu ? st->ours_gpu_ns : 0.0)
                                 : (st->base_is_gpu ? st->base_gpu_ns : 0.0),
                             &pair->check_pass[s], pair->check[s],
                             sizeof pair->check[s]);
        }

        free(ref);
        free(abss);

        pair->state = st;
        pair->sample = sparse_sample;
        pair->release = sparse_release;
        snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
                 st->cand_name[st->base_idx],
                 (st->base_is_gpu && st->base_use_event) ? ".ev" : "");
    }
    return BM_OK;
}
