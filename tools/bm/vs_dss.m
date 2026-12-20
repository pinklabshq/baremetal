// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK 1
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

#include <baremetal/dss.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define DVS_THREADS 10u
#define DVS_MAX_RAM_BYTES (6ull << 30)
#define DVS_DENSE_MAX_BYTES (1ull << 30)
#define DVS_DENSE_MAX_N 1024u
#define DVS_TRIAL_SAMPLES 3
#define DVS_TRIAL_WARM_NS 15000000ull
#define DVS_SPIN_TIMEOUT_NS 60000000000ull
#define DVS_MAX_CANDS 16
#define DVS_BACKWARD_TOL 1e-5
#define DVS_TRSV_TOL 1e-4

typedef enum dvs_kind {
    DK_CHOL_FACTOR = 0,
    DK_CHOL_SOLVE = 1,
    DK_LDLT_FACTOR = 2,
    DK_LU_FACTOR = 3,
    DK_BATCH_CHOL = 4,
    DK_TRSV = 5,
} dvs_kind;

// Families of base calls: Accelerate SparseSolvers on the calling thread
// (its own threads inside), SparseSolvers split over 10 GCD workers by
// matrix or by right-hand side, $NEWLAPACK dense Cholesky over 10 GCD
// workers, and MPSGraph dense batched inverse and product.
enum { CF_SPARSE = 0, CF_SPARSE_GCD = 1, CF_LAPACK_GCD = 2, CF_MPSG = 3 };
enum { MG_EX_L1 = 0, MG_EX_L0 = 1, MG_L1 = 2, MG_L0 = 3 };

typedef struct dvs_cand {
    int family;
    SparseFactorization_t ftype;
    SparseOrder_t order;
    int mg;
} dvs_cand;

typedef struct dvs_apple {
    int live;
    SparseOpaqueSymbolicFactorization sym;
    SparseOpaqueFactorization_Float *fac;
    uint32_t nfac;
    SparseOpaqueSubfactor_Float sub;
    int has_sub;
    void *fws[DVS_THREADS];
    void *sws[DVS_THREADS];
} dvs_apple;

typedef struct dvs_mg {
    int live;
    MPSGraph *g;
    MPSGraphTensor *ta;
    MPSGraphTensor *tb;
    MPSGraphTensor *tx;
    MPSGraphExecutionDescriptor *ed1;
    MPSGraphExecutionDescriptor *ed0;
    MPSGraphExecutable *ex1;
    MPSGraphExecutable *ex0;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *in1;
    NSArray<MPSGraphTensorData *> *out1;
    NSArray<MPSGraphTensorData *> *in0;
    NSArray<MPSGraphTensorData *> *out0;
} dvs_mg;

typedef struct dvs_state {
    dvs_kind kind;
    uint32_t dkind;
    uint32_t n;
    uint32_t batch;
    uint32_t nrhs;
    uint32_t dim;
    uint32_t gx, gy, gz;
    uint64_t nnz;
    uint32_t *rp;
    uint32_t *ci;
    long *a_cs;
    int *a_ri;
    uint64_t *tr;
    float *v0;
    float *b0;
    int *user_order;
    uint32_t *perm;
    double *anorm;

    bm_gpu_dss *eng;
    bm_dss_symbolic *sym;
    bm_dss_symbolic_info si;
    bm_dss_params prm;
    const char *ours_order;
    id<MTLBuffer> o_vals;
    id<MTLBuffer> o_fac;
    id<MTLBuffer> o_piv;
    id<MTLBuffer> o_b;
    id<MTLBuffer> o_x;
    id<MTLBuffer> o_sum;

    float *b_vals;
    float *b_rhs;
    float *b_x;
    dvs_apple ap;
    dvs_cand best;
    float *dn[DVS_THREADS];
    int dense_ok;
    id<MTLBuffer> mg_a;
    id<MTLBuffer> mg_b;
    id<MTLBuffer> mg_x;
    dvs_mg mg;

    int exact_ok;
    uint32_t ex_pos;
    uint32_t ex_neg;
    double ex_logdet;
} dvs_state;

static id<MTLDevice> g_dvs_dev;
static id<MTLCommandQueue> g_dvs_q;
static id<MTLSharedEvent> g_dvs_ev;
static uint64_t g_dvs_sig;

static bm_status dvs_open_metal(char *msg, size_t msz)
{
    if (g_dvs_dev != nil) return BM_OK;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(msg, msz, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (q == nil || ev == nil) {
        snprintf(msg, msz, "Metal refused command queue or shared event");
        return BM_ERR_METAL;
    }
    g_dvs_dev = dev;
    g_dvs_q = q;
    g_dvs_ev = ev;
    return BM_OK;
}

static bm_status wait_cb(id<MTLCommandBuffer> cb)
{
    const uint64_t sig = ++g_dvs_sig;
    [cb encodeSignalEvent:g_dvs_ev value:sig];
    [cb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_dvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > DVS_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_u(uint64_t *s)
{
    return (double)(sm64(s) >> 11) * 0x1.0p-53;
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static void *aligned_bytes(size_t bytes)
{
    void *p = NULL;
    if (bytes < 64u) bytes = 64u;
    bytes = (bytes + 63u) & ~(size_t)63u;
    if (posix_memalign(&p, 64u, bytes) != 0) return NULL;
    return p;
}

static id<MTLBuffer> alloc_shared(size_t bytes)
{
    return [g_dvs_dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                                  options:MTLResourceStorageModeShared];
}

static inline size_t part_lo(size_t total, size_t tid)
{
    return (total * tid) / DVS_THREADS;
}

#define DVS_PAR(...)                                                           \
    dispatch_apply(DVS_THREADS,                                                \
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),     \
                   ^(size_t tid_) __VA_ARGS__)

static void dvs_silent_err(const char *message)
{
    (void)message;
}

// ---------------------------------------------------------------------------
// Grid matrices
// ---------------------------------------------------------------------------

// Splits n into a box: exact for powers of two, else the smallest cube or
// square that holds n with the nodes past n dropped.
static void grid_dims(uint32_t n, uint32_t dim, uint32_t *gx, uint32_t *gy,
                      uint32_t *gz)
{
    if ((n & (n - 1u)) == 0u) {
        uint32_t lg = 0u;
        while ((1u << lg) < n) lg++;
        if (dim == 3u) {
            const uint32_t a = lg / 3u, b = (lg - a) / 2u, c = lg - a - b;
            *gx = 1u << a;
            *gy = 1u << b;
            *gz = 1u << c;
        } else {
            const uint32_t a = lg / 2u, b = lg - a;
            *gx = 1u << a;
            *gy = 1u << b;
            *gz = 1u;
        }
        return;
    }
    if (dim == 3u) {
        uint32_t s = (uint32_t)cbrt((double)n);
        if (s < 1u) s = 1u;
        *gx = s;
        *gy = s;
        *gz = (uint32_t)(((uint64_t)n + (uint64_t)s * s - 1u) / ((uint64_t)s * s));
    } else {
        uint32_t s = (uint32_t)sqrt((double)n);
        if (s < 1u) s = 1u;
        *gx = s;
        *gy = (uint32_t)(((uint64_t)n + s - 1u) / s);
        *gz = 1u;
    }
}

// Pattern of the 5-point (2D) or 7-point (3D) grid graph: the lower
// triangle for symmetric kinds, the full pattern for LU. The Apple arrays
// are the same pattern read as CSC (the upper triangle for symmetric kinds).
static int build_pattern(dvs_state *st)
{
    const uint32_t n = st->n, gx = st->gx, gxy = st->gx * st->gy;
    const int full = st->dkind == BM_DSS_KIND_UNSYM;
    const uint32_t per = full ? (2u * st->dim + 1u) : (st->dim + 1u);
    st->rp = (uint32_t *)malloc(((size_t)n + 1u) * sizeof(uint32_t));
    st->ci = (uint32_t *)malloc((size_t)n * per * sizeof(uint32_t));
    if (st->rp == NULL || st->ci == NULL) return 0;
    uint64_t k = 0u;
    st->rp[0] = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t x = i % gx, y = (i / gx) % st->gy, z = i / gxy;
        if (st->dim == 3u && z > 0u) st->ci[k++] = i - gxy;
        if (y > 0u) st->ci[k++] = i - gx;
        if (x > 0u) st->ci[k++] = i - 1u;
        st->ci[k++] = i;
        if (full) {
            if (x + 1u < gx && i + 1u < n) st->ci[k++] = i + 1u;
            if (y + 1u < st->gy && i + gx < n) st->ci[k++] = i + gx;
            if (st->dim == 3u && i + gxy < n) st->ci[k++] = i + gxy;
        }
        st->rp[i + 1u] = (uint32_t)k;
    }
    st->nnz = k;
    st->a_cs = (long *)malloc(((size_t)n + 1u) * sizeof(long));
    st->a_ri = (int *)malloc((size_t)k * sizeof(int));
    st->tr = (uint64_t *)malloc((size_t)k * sizeof(uint64_t));
    if (st->a_cs == NULL || st->a_ri == NULL || st->tr == NULL) return 0;
    for (uint32_t i = 0u; i <= n; i++) st->a_cs[i] = (long)st->rp[i];
    for (uint64_t t = 0u; t < k; t++) st->a_ri[t] = (int)st->ci[t];
    // CSR entry (i, j) sits in CSC column j at the slot of row i, which for
    // a symmetric pattern is the CSR slot of (j, i).
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t t = st->rp[i]; t < st->rp[i + 1u]; t++) {
            if (!full) {
                st->tr[t] = t;
                continue;
            }
            const uint32_t j = st->ci[t];
            uint32_t lo = st->rp[j], hi = st->rp[j + 1u];
            while (lo < hi) {
                const uint32_t mid = (lo + hi) / 2u;
                if (st->ci[mid] < i) lo = mid + 1u;
                else hi = mid;
            }
            st->tr[t] = lo;
        }
    }
    return 1;
}

// Random-coefficient diffusion (SPD), constant-coefficient shifted Laplacian
// (symmetric indefinite Helmholtz) and upwind convection-diffusion (LU), one
// matrix per batch entry.
static void fill_values(dvs_state *st, float *v, uint64_t seed, double sigma)
{
    const uint32_t n = st->n;
    if (st->dkind == BM_DSS_KIND_SYM) {
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t t = st->rp[i]; t < st->rp[i + 1u]; t++) {
                v[t] = st->ci[t] == i ? (float)(2.0 * st->dim - sigma) : -1.0f;
            }
        }
        return;
    }
    double *dsum = (double *)calloc(n, sizeof(double));
    if (dsum == NULL) {
        memset(v, 0, st->nnz * sizeof(float));
        return;
    }
    uint64_t s = seed;
    if (st->dkind == BM_DSS_KIND_SPD) {
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t t = st->rp[i]; t < st->rp[i + 1u]; t++) {
                const uint32_t j = st->ci[t];
                if (j == i) continue;
                const double w = 0.5 + rng_u(&s);
                v[t] = (float)(-w);
                dsum[i] += w;
                dsum[j] += w;
            }
        }
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t t = st->rp[i]; t < st->rp[i + 1u]; t++) {
                if (st->ci[t] == i) {
                    v[t] = (float)(dsum[i] + 0.05 + 0.1 * rng_u(&s));
                }
            }
        }
        free(dsum);
        return;
    }
    const double pe = 0.3 + 0.4 * rng_u(&s);
    const uint32_t gxy = st->gx * st->gy;
    for (uint32_t i = 0u; i < n; i++) {
        double off = 0.0;
        for (uint32_t t = st->rp[i]; t < st->rp[i + 1u]; t++) {
            const uint32_t j = st->ci[t];
            if (j == i) continue;
            const uint32_t d = (j + 1u == i || i + 1u == j) ? 0u
                               : (j + st->gx == i || i + st->gx == j) ? 1u
                                                                       : 2u;
            const double c = pe / (double)(1u << d);
            const double w = 0.8 + 0.4 * rng_u(&s);
            const double a = (j < i ? -(1.0 + c) : -(1.0 - c)) * w;
            v[t] = (float)a;
            off += fabs(a);
        }
        dsum[i] = off;
        (void)gxy;
    }
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t t = st->rp[i]; t < st->rp[i + 1u]; t++) {
            if (st->ci[t] == i) v[t] = (float)(dsum[i] + 0.1 + 0.1 * rng_u(&s));
        }
    }
    free(dsum);
}

// Shift of the Helmholtz case: the middle of the widest gap between
// neighbouring Laplacian eigenvalues among the lowest 4% to 8%, so about
// 6% of the eigenvalues turn negative and no pivot comes near zero. On a
// whole box the eigenvalues are known in closed form, and so are the
// inertia and log|det|.
static double helmholtz_shift(dvs_state *st)
{
    const uint32_t gx = st->gx, gy = st->gy, gz = st->dim == 3u ? st->gz : 1u;
    const uint64_t cnt = (uint64_t)gx * gy * gz;
    double *ev = (double *)malloc((size_t)cnt * sizeof(double));
    if (ev == NULL) return 0.5;
    uint64_t k = 0u;
    for (uint32_t c = 1u; c <= gz; c++) {
        const double mz = st->dim == 3u ? 2.0 - 2.0 * cos(M_PI * c / (gz + 1.0)) : 0.0;
        for (uint32_t b = 1u; b <= gy; b++) {
            const double my = 2.0 - 2.0 * cos(M_PI * b / (gy + 1.0));
            for (uint32_t a = 1u; a <= gx; a++) {
                ev[k++] = 2.0 - 2.0 * cos(M_PI * a / (gx + 1.0)) + my + mz;
            }
        }
    }
    qsort(ev, (size_t)cnt, sizeof(double), cmp_double);
    uint64_t lo = cnt / 25u, hi = cnt / 12u;
    if (lo < 1u) lo = 1u;
    if (hi <= lo) hi = lo + 1u;
    if (hi >= cnt) hi = cnt - 1u;
    double sigma = 0.5 * (ev[0] + ev[cnt > 1u ? 1u : 0u]);
    double gap = -1.0;
    for (uint64_t i = lo; i <= hi && i < cnt; i++) {
        const double g = ev[i] - ev[i - 1u];
        if (g > gap) {
            gap = g;
            sigma = 0.5 * (ev[i] + ev[i - 1u]);
        }
    }
    st->exact_ok = cnt == st->n;
    if (st->exact_ok) {
        uint32_t neg = 0u;
        double ld = 0.0;
        for (uint64_t i = 0u; i < cnt; i++) {
            if (ev[i] < sigma) neg++;
            ld += log(fabs(ev[i] - sigma));
        }
        st->ex_neg = neg;
        st->ex_pos = st->n - neg;
        st->ex_logdet = ld;
    }
    free(ev);
    return sigma;
}

// A x in double for one matrix in CSR order.
static void csr_mul(const dvs_state *st, const float *v, const double *x,
                    double *y)
{
    const int sym = st->dkind != BM_DSS_KIND_UNSYM;
    memset(y, 0, (size_t)st->n * sizeof(double));
    for (uint32_t i = 0u; i < st->n; i++) {
        double acc = 0.0;
        for (uint32_t t = st->rp[i]; t < st->rp[i + 1u]; t++) {
            const uint32_t j = st->ci[t];
            acc += (double)v[t] * x[j];
            if (sym && j != i) y[j] += (double)v[t] * x[i];
        }
        y[i] += acc;
    }
}

static double frob(const dvs_state *st, const float *v)
{
    const int sym = st->dkind != BM_DSS_KIND_UNSYM;
    double s = 0.0;
    for (uint32_t i = 0u; i < st->n; i++) {
        for (uint32_t t = st->rp[i]; t < st->rp[i + 1u]; t++) {
            const double a = (double)v[t] * v[t];
            s += (sym && st->ci[t] != i) ? 2.0 * a : a;
        }
    }
    return sqrt(s);
}

// ||A x - b||_2 / (||A||_F ||x||_2 + ||b||_2) in double; non-finite input
// gives infinity.
static double backward_error(const dvs_state *st, uint32_t m, const float *x,
                             const float *b, double *xd, double *yd)
{
    const float *v = st->v0 + (size_t)m * st->nnz;
    double xn = 0.0, bn = 0.0;
    for (uint32_t i = 0u; i < st->n; i++) {
        if (!isfinite(x[i]) || !isfinite(b[i])) return INFINITY;
        xd[i] = (double)x[i];
        xn += xd[i] * xd[i];
        bn += (double)b[i] * b[i];
    }
    csr_mul(st, v, xd, yd);
    double rn = 0.0;
    for (uint32_t i = 0u; i < st->n; i++) {
        const double r = yd[i] - (double)b[i];
        rn += r * r;
    }
    const double den = st->anorm[m] * sqrt(xn) + sqrt(bn);
    return den > 0.0 ? sqrt(rn) / den : sqrt(rn);
}

// ---------------------------------------------------------------------------
// Accelerate SparseSolvers
// ---------------------------------------------------------------------------

static SparseMatrix_Float apple_matrix(const dvs_state *st, float *vals)
{
    SparseMatrix_Float A;
    memset(&A, 0, sizeof A);
    A.structure.rowCount = (int)st->n;
    A.structure.columnCount = (int)st->n;
    A.structure.columnStarts = st->a_cs;
    A.structure.rowIndices = st->a_ri;
    if (st->dkind == BM_DSS_KIND_UNSYM) {
        A.structure.attributes.kind = SparseOrdinary;
    } else {
        A.structure.attributes.kind = SparseSymmetric;
        A.structure.attributes.triangle = SparseUpperTriangle;
    }
    A.structure.blockSize = 1;
    A.data = vals;
    return A;
}

static DenseMatrix_Float dense_cols(const dvs_state *st, float *p, uint32_t k)
{
    DenseMatrix_Float d;
    memset(&d, 0, sizeof d);
    d.rowCount = (int)st->n;
    d.columnCount = (int)k;
    d.columnStride = (int)st->n;
    d.data = p;
    return d;
}

static void apple_clear(dvs_apple *ap)
{
    if (ap->has_sub) SparseCleanup(ap->sub);
    if (ap->fac != NULL) {
        for (uint32_t b = 0u; b < ap->nfac; b++) SparseCleanup(ap->fac[b]);
        free(ap->fac);
    }
    if (ap->live) SparseCleanup(ap->sym);
    for (uint32_t t = 0u; t < DVS_THREADS; t++) {
        free(ap->fws[t]);
        free(ap->sws[t]);
    }
    memset(ap, 0, sizeof *ap);
}

static int uses_apple(const dvs_cand *c)
{
    return c->family == CF_SPARSE || c->family == CF_SPARSE_GCD;
}

static int is_factor_kind(dvs_kind k)
{
    return k == DK_CHOL_FACTOR || k == DK_LDLT_FACTOR || k == DK_LU_FACTOR;
}

static bm_status apple_setup(dvs_state *st, const dvs_cand *c, dvs_apple *ap)
{
    memset(ap, 0, sizeof *ap);
    SparseSymbolicFactorOptions so;
    memset(&so, 0, sizeof so);
    so.control = SparseDefaultControl;
    so.orderMethod = c->order;
    so.order = c->order == SparseOrderUser ? st->user_order : NULL;
    so.malloc = malloc;
    so.free = free;
    so.reportError = dvs_silent_err;
    SparseMatrix_Float A0 = apple_matrix(st, st->b_vals);
    ap->sym = SparseFactor(c->ftype, A0.structure, so);
    if (ap->sym.status != SparseStatusOK) return BM_ERR_RANGE;
    ap->live = 1;
    const uint32_t nf =
        (is_factor_kind(st->kind) || st->kind == DK_BATCH_CHOL) ? st->batch : 1u;
    ap->fac = (SparseOpaqueFactorization_Float *)calloc(nf, sizeof *ap->fac);
    if (ap->fac == NULL) return BM_ERR_MEMORY;
    for (uint32_t b = 0u; b < nf; b++) {
        ap->fac[b] = SparseFactor(
            ap->sym, apple_matrix(st, st->b_vals + (size_t)b * st->nnz));
        ap->nfac = b + 1u;
        if (ap->fac[b].status != SparseStatusOK) return BM_ERR_RANGE;
    }
    size_t sws = ap->fac[0].solveWorkspaceRequiredStatic +
                 (size_t)st->nrhs * ap->fac[0].solveWorkspaceRequiredPerRHS;
    if (st->kind == DK_TRSV) {
        ap->sub = SparseCreateSubfactor(SparseSubfactorL, ap->fac[0]);
        ap->has_sub = 1;
        sws = ap->sub.workspaceRequiredStatic +
              (size_t)st->nrhs * ap->sub.workspaceRequiredPerRHS;
    }
    for (uint32_t t = 0u; t < DVS_THREADS; t++) {
        ap->fws[t] = aligned_bytes(ap->sym.workspaceSize_Float);
        ap->sws[t] = aligned_bytes(sws);
        if (ap->fws[t] == NULL || ap->sws[t] == NULL) return BM_ERR_MEMORY;
    }
    return BM_OK;
}

static int refactor_one(dvs_state *st, dvs_apple *ap, uint32_t b, void *ws)
{
    SparseRefactor(apple_matrix(st, st->b_vals + (size_t)b * st->nnz),
                   &ap->fac[b], ws);
    return ap->fac[b].status == SparseStatusOK;
}

static int solve_one(dvs_state *st, dvs_apple *ap, uint32_t b, void *ws)
{
    const size_t off = (size_t)b * st->nrhs * st->n;
    SparseSolve(ap->fac[b], dense_cols(st, st->b_rhs + off, st->nrhs),
                dense_cols(st, st->b_x + off, st->nrhs), ws);
    return 1;
}

// ---------------------------------------------------------------------------
// Dense baselines: $NEWLAPACK spotrf_/spotrs_ and MPSGraph inverse
// ---------------------------------------------------------------------------

static void densify(const dvs_state *st, uint32_t b, float *d)
{
    const size_t n = st->n;
    const float *v = st->b_vals + (size_t)b * st->nnz;
    memset(d, 0, n * n * sizeof(float));
    for (uint32_t i = 0u; i < st->n; i++) {
        for (uint32_t t = st->rp[i]; t < st->rp[i + 1u]; t++) {
            const uint32_t j = st->ci[t];
            d[(size_t)i + (size_t)j * n] = v[t];
            d[(size_t)j + (size_t)i * n] = v[t];
        }
    }
}

static int lapack_chol_one(dvs_state *st, uint32_t b, float *d)
{
    densify(st, b, d);
    __LAPACK_int n = (__LAPACK_int)st->n, one = 1, info = 0;
    spotrf_("L", &n, d, &n, &info);
    if (info != 0) return 0;
    float *x = st->b_x + (size_t)b * st->n;
    memcpy(x, st->b_rhs + (size_t)b * st->n, (size_t)st->n * sizeof(float));
    spotrs_("L", &n, &one, d, &n, x, &n, &info);
    return info == 0;
}

static NSArray<MPSGraphTensorData *> *map_order(
    NSArray<MPSGraphTensor *> *want, NSArray<MPSGraphTensor *> *src,
    NSArray<MPSGraphTensorData *> *vals)
{
    NSMutableArray<MPSGraphTensorData *> *out =
        [NSMutableArray arrayWithCapacity:want.count];
    for (MPSGraphTensor *w in want) {
        MPSGraphTensorData *found = nil;
        for (NSUInteger i = 0u; i < src.count; i++) {
            if (src[i] == w) {
                found = vals[i];
                break;
            }
        }
        if (found == nil) return nil;
        [out addObject:found];
    }
    return out;
}

static void mg_clear(dvs_mg *m)
{
    m->g = nil;
    m->ta = nil;
    m->tb = nil;
    m->tx = nil;
    m->ed1 = nil;
    m->ed0 = nil;
    m->ex1 = nil;
    m->ex0 = nil;
    m->feeds = nil;
    m->results = nil;
    m->in1 = nil;
    m->out1 = nil;
    m->in0 = nil;
    m->out0 = nil;
    m->live = 0;
}

// x = inverse(A) b over the batch, A densified from the sparse values.
static int mg_build(dvs_state *st)
{
    dvs_mg *m = &st->mg;
    if (m->live) return 1;
    @try {
        MPSGraph *g = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *sa = @[ @(st->batch), @(st->n), @(st->n) ];
        NSArray<NSNumber *> *sb = @[ @(st->batch), @(st->n), @1 ];
        MPSGraphTensor *ta = [g placeholderWithShape:sa
                                            dataType:MPSDataTypeFloat32
                                                name:nil];
        MPSGraphTensor *tb = [g placeholderWithShape:sb
                                            dataType:MPSDataTypeFloat32
                                                name:nil];
        MPSGraphTensor *inv = [g inverseOfTensor:ta name:nil];
        MPSGraphTensor *tx = [g matrixMultiplicationWithPrimaryTensor:inv
                                                      secondaryTensor:tb
                                                                 name:nil];
        MPSGraphCompilationDescriptor *cd1 =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd1.optimizationLevel = MPSGraphOptimizationLevel1;
        MPSGraphCompilationDescriptor *cd0 =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd0.optimizationLevel = MPSGraphOptimizationLevel0;
        m->ed1 = [[MPSGraphExecutionDescriptor alloc] init];
        m->ed1.compilationDescriptor = cd1;
        m->ed0 = [[MPSGraphExecutionDescriptor alloc] init];
        m->ed0.compilationDescriptor = cd0;
        MPSGraphShapedType *ty_a =
            [[MPSGraphShapedType alloc] initWithShape:sa
                                             dataType:MPSDataTypeFloat32];
        MPSGraphShapedType *ty_b =
            [[MPSGraphShapedType alloc] initWithShape:sb
                                             dataType:MPSDataTypeFloat32];
        MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_dvs_dev];
        NSDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fd =
            @{ta : ty_a, tb : ty_b};
        m->ex1 = [g compileWithDevice:mdev
                                feeds:fd
                        targetTensors:@[ tx ]
                     targetOperations:nil
                compilationDescriptor:cd1];
        m->ex0 = [g compileWithDevice:mdev
                                feeds:fd
                        targetTensors:@[ tx ]
                     targetOperations:nil
                compilationDescriptor:cd0];
        MPSGraphTensorData *da =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a
                                                    shape:sa
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *db =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b
                                                    shape:sb
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dx =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_x
                                                    shape:sb
                                                 dataType:MPSDataTypeFloat32];
        m->g = g;
        m->ta = ta;
        m->tb = tb;
        m->tx = tx;
        m->feeds = @{ta : da, tb : db};
        m->results = @{tx : dx};
        NSArray<MPSGraphTensor *> *fsrc = @[ ta, tb ];
        NSArray<MPSGraphTensorData *> *fval = @[ da, db ];
        m->in1 = m->ex1 ? map_order(m->ex1.feedTensors, fsrc, fval) : nil;
        m->in0 = m->ex0 ? map_order(m->ex0.feedTensors, fsrc, fval) : nil;
        m->out1 = @[ dx ];
        m->out0 = @[ dx ];
        m->live = 1;
    } @catch (NSException *e) {
        (void)e;
        mg_clear(m);
        return 0;
    }
    return 1;
}

static bm_status mg_run(dvs_state *st, int mode)
{
    dvs_mg *m = &st->mg;
    if (!m->live) return BM_ERR_UNSUPPORTED;
    const size_t nn = (size_t)st->n * st->n;
    float *a = (float *)st->mg_a.contents;
    DVS_PAR({
        const size_t lo = part_lo(st->batch, tid_), hi = part_lo(st->batch, tid_ + 1u);
        for (size_t b = lo; b < hi; b++) densify(st, (uint32_t)b, a + b * nn);
    });
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_dvs_q];
    switch (mode) {
    case MG_L1:
        [m->g encodeToCommandBuffer:mcb
                              feeds:m->feeds
                   targetOperations:nil
                  resultsDictionary:m->results
                executionDescriptor:m->ed1];
        break;
    case MG_L0:
        [m->g encodeToCommandBuffer:mcb
                              feeds:m->feeds
                   targetOperations:nil
                  resultsDictionary:m->results
                executionDescriptor:m->ed0];
        break;
    case MG_EX_L1:
        if (m->ex1 == nil || m->in1 == nil) return BM_ERR_METAL;
        [m->ex1 encodeToCommandBuffer:mcb
                          inputsArray:m->in1
                         resultsArray:m->out1
                  executionDescriptor:nil];
        break;
    default:
        if (m->ex0 == nil || m->in0 == nil) return BM_ERR_METAL;
        [m->ex0 encodeToCommandBuffer:mcb
                          inputsArray:m->in0
                         resultsArray:m->out0
                  executionDescriptor:nil];
        break;
    }
    const uint64_t sig = ++g_dvs_sig;
    [mcb encodeSignalEvent:g_dvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_dvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > DVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    if (mcb.status == MTLCommandBufferStatusError) return BM_ERR_GPU;
    memcpy(st->b_x, st->mg_x.contents, (size_t)st->batch * st->n * sizeof(float));
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Runs
// ---------------------------------------------------------------------------

static void cand_name(const dvs_cand *c, char *out, size_t sz)
{
    const char *f = "?";
    switch ((int)c->ftype) {
    case SparseFactorizationCholesky: f = "chol"; break;
    case SparseFactorizationLDLT: f = "ldlt"; break;
    case SparseFactorizationLDLTUnpivoted: f = "ldltU"; break;
    case SparseFactorizationLDLTSBK: f = "ldltSBK"; break;
    case SparseFactorizationLDLTTPP: f = "ldltTPP"; break;
    case SparseFactorizationQR: f = "qr"; break;
    case SparseFactorizationLU: f = "lu"; break;
    case SparseFactorizationLUUnpivoted: f = "luU"; break;
    case SparseFactorizationLUSPP: f = "luSPP"; break;
    case SparseFactorizationLUTPP: f = "luTPP"; break;
    default: break;
    }
    const char *o = "def";
    switch ((int)c->order) {
    case SparseOrderAMD: o = "amd"; break;
    case SparseOrderMetis: o = "metis"; break;
    case SparseOrderMTMetis: o = "mtmetis"; break;
    case SparseOrderUser: o = "ours"; break;
    default: break;
    }
    if (c->family == CF_LAPACK_GCD) {
        snprintf(out, sz, "gcd/spotrf");
    } else if (c->family == CF_MPSG) {
        static const char *mn[4] = {"mpsg.exL1", "mpsg.exL0", "mpsg.L1",
                                    "mpsg.L0"};
        snprintf(out, sz, "%s", mn[c->mg & 3]);
    } else {
        snprintf(out, sz, "%s%s/%s", c->family == CF_SPARSE_GCD ? "gcd/" : "",
                 f, o);
    }
}

static bm_status run_base(dvs_state *st, const dvs_cand *c)
{
    dvs_apple *ap = &st->ap;
    if (c->family == CF_MPSG) return mg_run(st, c->mg);
    if (c->family == CF_LAPACK_GCD) {
        __block int ok = 1;
        DVS_PAR({
            const size_t lo = part_lo(st->batch, tid_);
            const size_t hi = part_lo(st->batch, tid_ + 1u);
            for (size_t b = lo; b < hi; b++) {
                if (!lapack_chol_one(st, (uint32_t)b, st->dn[tid_])) ok = 0;
            }
        });
        return ok ? BM_OK : BM_ERR_RANGE;
    }
    if (!ap->live) return BM_ERR_ARG;
    switch (st->kind) {
    case DK_CHOL_FACTOR:
    case DK_LDLT_FACTOR:
    case DK_LU_FACTOR:
    case DK_BATCH_CHOL: {
        const int solve = st->kind == DK_BATCH_CHOL;
        if (c->family == CF_SPARSE) {
            for (uint32_t b = 0u; b < st->batch; b++) {
                if (!refactor_one(st, ap, b, ap->fws[0])) return BM_ERR_RANGE;
                if (solve) solve_one(st, ap, b, ap->sws[0]);
            }
            return BM_OK;
        }
        __block int ok = 1;
        DVS_PAR({
            const size_t lo = part_lo(st->batch, tid_);
            const size_t hi = part_lo(st->batch, tid_ + 1u);
            for (size_t b = lo; b < hi; b++) {
                if (!refactor_one(st, ap, (uint32_t)b, ap->fws[tid_])) ok = 0;
                else if (solve) solve_one(st, ap, (uint32_t)b, ap->sws[tid_]);
            }
        });
        return ok ? BM_OK : BM_ERR_RANGE;
    }
    case DK_CHOL_SOLVE:
    case DK_TRSV: {
        const int tri = st->kind == DK_TRSV;
        if (c->family == CF_SPARSE) {
            DenseMatrix_Float B = dense_cols(st, st->b_rhs, st->nrhs);
            DenseMatrix_Float X = dense_cols(st, st->b_x, st->nrhs);
            if (tri) SparseSolve(ap->sub, B, X, ap->sws[0]);
            else SparseSolve(ap->fac[0], B, X, ap->sws[0]);
            return BM_OK;
        }
        DVS_PAR({
            const size_t lo = part_lo(st->nrhs, tid_);
            const size_t hi = part_lo(st->nrhs, tid_ + 1u);
            if (hi > lo) {
                const size_t off = lo * st->n;
                DenseMatrix_Float B =
                    dense_cols(st, st->b_rhs + off, (uint32_t)(hi - lo));
                DenseMatrix_Float X =
                    dense_cols(st, st->b_x + off, (uint32_t)(hi - lo));
                if (tri) SparseSolve(ap->sub, B, X, ap->sws[tid_]);
                else SparseSolve(ap->fac[0], B, X, ap->sws[tid_]);
            }
        });
        return BM_OK;
    }
    }
    return BM_ERR_ARG;
}

static bm_status run_ours(dvs_state *st, int with_summary)
{
    void *vals = (__bridge void *)st->o_vals;
    void *fac = (__bridge void *)st->o_fac;
    void *piv = (__bridge void *)st->o_piv;
    void *b = (__bridge void *)st->o_b;
    void *x = (__bridge void *)st->o_x;
    bm_dss_factor_desc fd = {.batch = st->batch, .shift = 0.0f,
                             .pivot_tau = 0.0f, .flags = 0u};
    switch (st->kind) {
    case DK_CHOL_FACTOR:
        return bm_gpu_dss_chol_factor_f32(st->eng, st->sym, &fd, vals, fac,
                                          NULL, &st->prm, NULL);
    case DK_LDLT_FACTOR:
        return bm_gpu_dss_ldlt_factor_f32(st->eng, st->sym, &fd, vals, fac, piv,
                                          NULL, NULL, &st->prm, NULL);
    case DK_LU_FACTOR:
        return bm_gpu_dss_lu_factor_f32(st->eng, st->sym, &fd, vals, fac, piv,
                                        NULL, &st->prm, NULL);
    case DK_CHOL_SOLVE: {
        bm_dss_solve_desc sd = {.batch = 1u, .nrhs = st->nrhs, .refine = 0u,
                                .flags = 0u};
        return bm_gpu_dss_chol_solve_f32(st->eng, st->sym, &sd, fac, vals, b, x,
                                         &st->prm, NULL);
    }
    case DK_BATCH_CHOL:
    case DK_TRSV: {
        id<MTLCommandBuffer> cb = [g_dvs_q commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        void *cbp = (__bridge void *)cb;
        void *sum = with_summary ? (__bridge void *)st->o_sum : NULL;
        bm_status s;
        if (st->kind == DK_BATCH_CHOL) {
            s = bm_gpu_dss_chol_factor_f32_encode(st->eng, cbp, st->sym, &fd,
                                                  vals, 0u, fac, 0u, NULL, 0u,
                                                  sum, 0u, &st->prm);
            if (s == BM_OK) {
                bm_dss_solve_desc sd = {.batch = st->batch, .nrhs = 1u,
                                        .refine = 0u, .flags = 0u};
                s = bm_gpu_dss_chol_solve_f32_encode(
                    st->eng, cbp, st->sym, &sd, fac, 0u, vals, 0u, b, 0u, x, 0u,
                    sum, with_summary ? 16u : 0u, &st->prm);
            }
        } else {
            bm_dss_trsv_desc td = {.batch = 1u, .nrhs = st->nrhs,
                                   .op = BM_DSS_TRSV_L, .refine = 0u,
                                   .flags = 0u};
            s = bm_gpu_dss_trsv_f32_encode(st->eng, cbp, st->sym, &td, fac, 0u,
                                           NULL, 0u, b, 0u, x, 0u, sum, 0u,
                                           &st->prm);
        }
        if (s != BM_OK) {
            [cb commit];
            [cb waitUntilCompleted];
            return s;
        }
        return wait_cb(cb);
    }
    }
    return BM_ERR_ARG;
}

// ---------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------

static int check_factor(dvs_state *st, int side, int corrupt, char *msg,
                        size_t msz)
{
    const uint32_t n = st->n, B = st->batch;
    float *x = (float *)calloc((size_t)B * n, sizeof(float));
    double *xd = (double *)malloc((size_t)n * sizeof(double));
    double *yd = (double *)malloc((size_t)n * sizeof(double));
    if (x == NULL || xd == NULL || yd == NULL) {
        free(x);
        free(xd);
        free(yd);
        snprintf(msg, msz, "out of memory for the check");
        return 0;
    }
    int ok = 1;
    if (side == VS_OURS) {
        bm_dss_solve_desc sd = {.batch = B, .nrhs = 1u, .refine = 0u,
                                .flags = 0u};
        const float *fac = (const float *)st->o_fac.contents;
        const int32_t *piv = (const int32_t *)st->o_piv.contents;
        bm_status s;
        if (st->kind == DK_CHOL_FACTOR) {
            s = bm_cpu_dss_chol_solve_f32(st->sym, &sd, fac, NULL, st->b0, x,
                                          &st->prm, NULL);
        } else if (st->kind == DK_LDLT_FACTOR) {
            s = bm_cpu_dss_ldlt_solve_f32(st->sym, &sd, fac, piv, NULL, st->b0,
                                          x, &st->prm, NULL);
        } else {
            s = bm_cpu_dss_lu_solve_f32(st->sym, &sd, fac, piv, NULL, st->b0, x,
                                        &st->prm, NULL);
        }
        if (s != BM_OK) {
            snprintf(msg, msz, "solve with our factor failed (%d)", (int)s);
            ok = 0;
        }
    } else {
        for (uint32_t b = 0u; b < B && ok; b++) {
            DenseVector_Float bv = {.count = (int)n,
                                    .data = st->b0 + (size_t)b * n};
            DenseVector_Float xv = {.count = (int)n,
                                    .data = x + (size_t)b * n};
            if (st->ap.fac[b].status != SparseStatusOK) {
                snprintf(msg, msz, "Apple factorization %u failed (%d)", b,
                         (int)st->ap.fac[b].status);
                ok = 0;
                break;
            }
            SparseSolve(st->ap.fac[b], bv, xv);
        }
    }
    if (ok) {
        if (corrupt) x[0] = NAN;
        double worst = 0.0;
        for (uint32_t b = 0u; b < B; b++) {
            const double e = backward_error(st, b, x + (size_t)b * n,
                                            st->b0 + (size_t)b * n, xd, yd);
            if (!(e <= worst)) worst = e;
        }
        ok = worst <= DVS_BACKWARD_TOL;
        snprintf(msg, msz,
                 "solve with the factor: backward error %.3g over %u "
                 "matrices (limit %.0e)",
                 worst, B, DVS_BACKWARD_TOL);
    }
    if (ok && side == VS_OURS && st->kind == DK_LDLT_FACTOR && st->exact_ok) {
        // Inertia and log|det| of matrix 0 against the closed form.
        id<MTLBuffer> det = alloc_shared((size_t)B * 8u);
        id<MTLBuffer> in = alloc_shared((size_t)B * 12u);
        if (det == nil || in == nil) {
            ok = 0;
            const size_t used = strlen(msg);
            snprintf(msg + used, msz - used, "; out of memory for inertia check");
        } else {
            bm_dss_factor_desc fd = {.batch = B};
            bm_status s = bm_gpu_dss_ldlt_factor_f32(
                st->eng, st->sym, &fd, (__bridge void *)st->o_vals,
                (__bridge void *)st->o_fac, (__bridge void *)st->o_piv,
                (__bridge void *)det, (__bridge void *)in, &st->prm, NULL);
            const uint32_t *iv = (const uint32_t *)in.contents;
            const float *dv = (const float *)det.contents;
            const double rel = fabs((double)dv[0] - st->ex_logdet) /
                               fmax(1.0, fabs(st->ex_logdet));
            if (s != BM_OK || iv[0] != st->ex_pos || iv[1] != st->ex_neg ||
                iv[2] != 0u || !(rel <= 1e-4)) {
                ok = 0;
            }
            const size_t used = strlen(msg);
            snprintf(msg + used, msz - used,
                     "; inertia (%u,%u,%u) want (%u,%u,0), log|det| rel err %.2g",
                     iv[0], iv[1], iv[2], st->ex_pos, st->ex_neg, rel);
        }
    }
    free(x);
    free(xd);
    free(yd);
    return ok;
}

static int check_solutions(dvs_state *st, int side, int corrupt, char *msg,
                           size_t msz)
{
    const uint32_t n = st->n;
    const uint32_t cols = st->kind == DK_BATCH_CHOL ? st->batch : st->nrhs;
    float *x = side == VS_OURS ? (float *)st->o_x.contents : st->b_x;
    double *xd = (double *)malloc((size_t)n * sizeof(double));
    double *yd = (double *)malloc((size_t)n * sizeof(double));
    if (xd == NULL || yd == NULL) {
        free(xd);
        free(yd);
        snprintf(msg, msz, "out of memory for the check");
        return 0;
    }
    if (corrupt) x[0] = NAN;
    double worst = 0.0;
    for (uint32_t c = 0u; c < cols; c++) {
        const uint32_t m = st->kind == DK_BATCH_CHOL ? c : 0u;
        const double e = backward_error(st, m, x + (size_t)c * n,
                                        st->b0 + (size_t)c * n, xd, yd);
        if (!(e <= worst)) worst = e;
    }
    free(xd);
    free(yd);
    int ok = worst <= DVS_BACKWARD_TOL;
    if (side == VS_OURS && st->kind == DK_BATCH_CHOL) {
        const float *sv = (const float *)st->o_sum.contents;
        if (sv[3] != 0.0f || sv[7] != 0.0f) ok = 0;
        snprintf(msg, msz,
                 "backward error %.3g over %u systems (limit %.0e), summary "
                 "status %g/%g",
                 worst, cols, DVS_BACKWARD_TOL, (double)sv[3], (double)sv[7]);
    } else {
        snprintf(msg, msz, "backward error %.3g over %u systems (limit %.0e)",
                 worst, cols, DVS_BACKWARD_TOL);
    }
    return ok;
}

// Ours: L^T z = y on the CPU, x = P^T z must solve A x = P^T b. Apple: its
// own L times its solution must give back the right-hand sides.
static int check_trsv(dvs_state *st, int side, int corrupt, char *msg,
                      size_t msz)
{
    const uint32_t n = st->n, K = st->nrhs;
    const size_t tot = (size_t)K * n;
    if (side == VS_BASE) {
        if (corrupt) st->b_x[0] = NAN;
        float *t = (float *)malloc(tot * sizeof(float));
        if (t == NULL) {
            snprintf(msg, msz, "out of memory for the check");
            return 0;
        }
        for (size_t i = 0u; i < tot; i++) {
            if (!isfinite(st->b_x[i])) {
                free(t);
                snprintf(msg, msz, "non-finite solution entry %zu", i);
                return 0;
            }
        }
        SparseMultiply(st->ap.sub, dense_cols(st, st->b_x, K),
                       dense_cols(st, t, K));
        double worst = 0.0;
        for (uint32_t c = 0u; c < K; c++) {
            double rn = 0.0, bn = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                const double r =
                    (double)t[(size_t)c * n + i] - st->b_rhs[(size_t)c * n + i];
                rn = fmax(rn, fabs(r));
                bn = fmax(bn, fabs((double)st->b_rhs[(size_t)c * n + i]));
            }
            const double e = bn > 0.0 ? rn / bn : rn;
            if (!(e <= worst)) worst = e;
        }
        free(t);
        const int ok = worst <= DVS_TRSV_TOL;
        snprintf(msg, msz,
                 "max |L x - b| / max |b| %.3g over %u columns (limit %.0e)",
                 worst, K, DVS_TRSV_TOL);
        return ok;
    }
    float *y = (float *)st->o_x.contents;
    if (corrupt) y[0] = NAN;
    float *z = (float *)malloc(tot * sizeof(float));
    float *xs = (float *)malloc(tot * sizeof(float));
    float *bs = (float *)malloc(tot * sizeof(float));
    double *xd = (double *)malloc((size_t)n * sizeof(double));
    double *yd = (double *)malloc((size_t)n * sizeof(double));
    int ok = z != NULL && xs != NULL && bs != NULL && xd != NULL && yd != NULL;
    double worst = INFINITY;
    if (ok) {
        bm_dss_trsv_desc td = {.batch = 1u, .nrhs = K, .op = BM_DSS_TRSV_LT,
                               .refine = 0u, .flags = 0u};
        bm_status s = bm_cpu_dss_trsv_f32(st->sym, &td,
                                          (const float *)st->o_fac.contents,
                                          NULL, y, z, &st->prm, NULL);
        if (s == BM_OK) {
            const float *bp = (const float *)st->o_b.contents;
            for (uint32_t c = 0u; c < K; c++) {
                for (uint32_t k = 0u; k < n; k++) {
                    xs[(size_t)c * n + st->perm[k]] = z[(size_t)c * n + k];
                    bs[(size_t)c * n + st->perm[k]] = bp[(size_t)c * n + k];
                }
            }
            worst = 0.0;
            for (uint32_t c = 0u; c < K; c++) {
                const double e = backward_error(st, 0u, xs + (size_t)c * n,
                                                bs + (size_t)c * n, xd, yd);
                if (!(e <= worst)) worst = e;
            }
        } else if (s == BM_ERR_NONFINITE) {
            worst = INFINITY;
        }
        ok = worst <= DVS_BACKWARD_TOL;
    }
    snprintf(msg, msz,
             "L^T solve of the output then P^T: backward error %.3g over %u "
             "columns (limit %.0e)",
             worst, K, DVS_BACKWARD_TOL);
    free(z);
    free(xs);
    free(bs);
    free(xd);
    free(yd);
    return ok;
}

static int check_side(dvs_state *st, int side, int corrupt, char *msg,
                      size_t msz)
{
    if (is_factor_kind(st->kind)) return check_factor(st, side, corrupt, msg, msz);
    if (st->kind == DK_TRSV) return check_trsv(st, side, corrupt, msg, msz);
    return check_solutions(st, side, corrupt, msg, msz);
}

// ---------------------------------------------------------------------------
// vs plumbing
// ---------------------------------------------------------------------------

static bm_status dvs_sample(void *state_ptr, int side, uint32_t calls,
                            uint64_t *ns)
{
    dvs_state *st = (dvs_state *)state_ptr;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status s = side == VS_OURS ? run_ours(st, 0) : run_base(st, &st->best);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void dvs_release(void *state_ptr)
{
    dvs_state *st = (dvs_state *)state_ptr;
    if (st == NULL) return;
    @autoreleasepool {
        apple_clear(&st->ap);
        mg_clear(&st->mg);
        if (st->eng != NULL) bm_gpu_dss_free(st->eng);
        if (st->sym != NULL) bm_dss_symbolic_free(st->sym);
        st->o_vals = nil;
        st->o_fac = nil;
        st->o_piv = nil;
        st->o_b = nil;
        st->o_x = nil;
        st->o_sum = nil;
        st->mg_a = nil;
        st->mg_b = nil;
        st->mg_x = nil;
        for (uint32_t t = 0u; t < DVS_THREADS; t++) free(st->dn[t]);
        free(st->rp);
        free(st->ci);
        free(st->a_cs);
        free(st->a_ri);
        free(st->tr);
        free(st->v0);
        free(st->b0);
        free(st->user_order);
        free(st->perm);
        free(st->anorm);
        free(st->b_vals);
        free(st->b_rhs);
        free(st->b_x);
        free(st);
    }
}

static int add_cand(dvs_cand *c, int *n, int family, SparseFactorization_t ft,
                    SparseOrder_t ord, int mg)
{
    if (*n >= DVS_MAX_CANDS) return 0;
    c[*n].family = family;
    c[*n].ftype = ft;
    c[*n].order = ord;
    c[*n].mg = mg;
    (*n)++;
    return 1;
}

static int list_cands(const dvs_state *st, dvs_cand *c)
{
    int n = 0, no = 0;
    SparseOrder_t ords[5];
    ords[no++] = SparseOrderDefault;
    ords[no++] = SparseOrderAMD;
    ords[no++] = SparseOrderMetis;
    if (@available(macOS 26.0, *)) ords[no++] = SparseOrderMTMetis;
    ords[no++] = SparseOrderUser;
    switch (st->kind) {
    case DK_CHOL_FACTOR:
        for (int i = 0; i < no; i++) {
            add_cand(c, &n, CF_SPARSE, SparseFactorizationCholesky, ords[i], 0);
        }
        if (st->batch > 1u) {
            for (int i = 0; i < no; i++) {
                add_cand(c, &n, CF_SPARSE_GCD, SparseFactorizationCholesky,
                         ords[i], 0);
            }
        }
        break;
    case DK_CHOL_SOLVE:
    case DK_TRSV:
        for (int i = 0; i < no; i++) {
            add_cand(c, &n, CF_SPARSE, SparseFactorizationCholesky, ords[i], 0);
        }
        if (st->nrhs > 1u) {
            for (int i = 0; i < no; i++) {
                add_cand(c, &n, CF_SPARSE_GCD, SparseFactorizationCholesky,
                         ords[i], 0);
            }
        }
        break;
    case DK_LDLT_FACTOR:
        for (int i = 0; i < no; i++) {
            add_cand(c, &n, CF_SPARSE, SparseFactorizationLDLTTPP, ords[i], 0);
        }
        add_cand(c, &n, CF_SPARSE, SparseFactorizationLDLT, SparseOrderDefault, 0);
        add_cand(c, &n, CF_SPARSE, SparseFactorizationLDLTSBK, SparseOrderDefault,
                 0);
        add_cand(c, &n, CF_SPARSE, SparseFactorizationLDLTUnpivoted,
                 SparseOrderDefault, 0);
        if (st->batch > 1u) {
            add_cand(c, &n, CF_SPARSE_GCD, SparseFactorizationLDLTTPP,
                     SparseOrderDefault, 0);
            add_cand(c, &n, CF_SPARSE_GCD, SparseFactorizationLDLTTPP,
                     SparseOrderUser, 0);
            add_cand(c, &n, CF_SPARSE_GCD, SparseFactorizationLDLTSBK,
                     SparseOrderDefault, 0);
            add_cand(c, &n, CF_SPARSE_GCD, SparseFactorizationLDLTUnpivoted,
                     SparseOrderDefault, 0);
        }
        break;
    case DK_LU_FACTOR: {
        SparseFactorization_t lus[4];
        int nl = 0;
        if (@available(macOS 15.5, *)) {
            lus[nl++] = SparseFactorizationLU;
            lus[nl++] = SparseFactorizationLUTPP;
            lus[nl++] = SparseFactorizationLUSPP;
            lus[nl++] = SparseFactorizationLUUnpivoted;
        }
        for (int i = 0; i < nl; i++) {
            add_cand(c, &n, CF_SPARSE, lus[i], SparseOrderDefault, 0);
        }
        if (nl > 0) {
            add_cand(c, &n, CF_SPARSE, lus[0], SparseOrderAMD, 0);
            add_cand(c, &n, CF_SPARSE, lus[0], SparseOrderMetis, 0);
            add_cand(c, &n, CF_SPARSE, lus[0], SparseOrderUser, 0);
        }
        add_cand(c, &n, CF_SPARSE, SparseFactorizationQR, SparseOrderDefault, 0);
        if (st->batch > 1u) {
            for (int i = 0; i < nl; i++) {
                add_cand(c, &n, CF_SPARSE_GCD, lus[i], SparseOrderDefault, 0);
            }
            if (nl > 0) {
                add_cand(c, &n, CF_SPARSE_GCD, lus[0], SparseOrderUser, 0);
            }
            add_cand(c, &n, CF_SPARSE_GCD, SparseFactorizationQR,
                     SparseOrderDefault, 0);
        }
        break;
    }
    case DK_BATCH_CHOL:
        add_cand(c, &n, CF_SPARSE, SparseFactorizationCholesky,
                 SparseOrderDefault, 0);
        add_cand(c, &n, CF_SPARSE, SparseFactorizationCholesky, SparseOrderUser,
                 0);
        for (int i = 0; i < no; i++) {
            add_cand(c, &n, CF_SPARSE_GCD, SparseFactorizationCholesky, ords[i],
                     0);
        }
        if (st->dense_ok) {
            add_cand(c, &n, CF_LAPACK_GCD, SparseFactorizationCholesky,
                     SparseOrderDefault, 0);
            for (int m = 0; m < 4; m++) {
                add_cand(c, &n, CF_MPSG, SparseFactorizationCholesky,
                         SparseOrderDefault, m);
            }
        }
        break;
    }
    return n;
}

// Lists the trials in buf, whole entries only and as many as fit: the
// passing candidates from fastest to slowest, so the chosen base comes first.
// With no passing candidate it lists each one as FAIL.
static void trials_list(char *buf, size_t sz, char names[][32],
                        const double *med, int n)
{
    int order[DVS_MAX_CANDS];
    int m = 0;
    for (int i = 0; i < n; i++) {
        if (!isfinite(med[i])) continue;
        int j = m++;
        while (j > 0 && shown_4g(med[order[j - 1]]) > shown_4g(med[i])) {
            order[j] = order[j - 1];
            j--;
        }
        order[j] = i;
    }
    const int all = m == 0;
    if (all) {
        for (int i = 0; i < n; i++) order[i] = i;
        m = n;
    }
    size_t pos = 0u;
    buf[0] = '\0';
    for (int k = 0; k < m; k++) {
        const int i = order[k];
        char item[64];
        const int nw =
            all ? snprintf(item, sizeof item, "%s%s=FAIL", pos ? " " : "",
                           names[i])
                : snprintf(item, sizeof item, "%s%s=%.4g", pos ? " " : "",
                           names[i], med[i]);
        if (nw <= 0 || (size_t)nw >= sizeof item || pos + (size_t)nw >= sz) {
            break;
        }
        memcpy(buf + pos, item, (size_t)nw + 1u);
        pos += (size_t)nw;
    }
}

// Sets up one base candidate. Returns BM_OK when it can run.
static bm_status cand_setup(dvs_state *st, const dvs_cand *c)
{
    if (uses_apple(c)) return apple_setup(st, c, &st->ap);
    if (c->family == CF_LAPACK_GCD) {
        for (uint32_t t = 0u; t < DVS_THREADS; t++) {
            if (st->dn[t] == NULL) {
                st->dn[t] = (float *)aligned_bytes((size_t)st->n * st->n *
                                                   sizeof(float));
                if (st->dn[t] == NULL) return BM_ERR_MEMORY;
            }
        }
        return BM_OK;
    }
    if (st->mg_a == nil) {
        st->mg_a = alloc_shared((size_t)st->batch * st->n * st->n * sizeof(float));
        st->mg_b = alloc_shared((size_t)st->batch * st->n * sizeof(float));
        st->mg_x = alloc_shared((size_t)st->batch * st->n * sizeof(float));
        if (st->mg_a == nil || st->mg_b == nil || st->mg_x == nil) {
            return BM_ERR_MEMORY;
        }
        memcpy(st->mg_b.contents, st->b_rhs,
               (size_t)st->batch * st->n * sizeof(float));
    }
    return mg_build(st) ? BM_OK : BM_ERR_UNSUPPORTED;
}

static void cand_teardown(dvs_state *st, const dvs_cand *c)
{
    if (uses_apple(c)) apple_clear(&st->ap);
}

static bm_status pick_ours_order(dvs_state *st)
{
    bm_dss_symbolic *best = NULL;
    double best_flops = INFINITY;
    const uint32_t ords[2] = {BM_DSS_ORDER_ND, BM_DSS_ORDER_AMD};
    for (int i = 0; i < 2; i++) {
        bm_dss_analyze_desc ad = {.n = st->n, .kind = st->dkind,
                                  .order = ords[i], .relax = 0u, .flags = 0u};
        bm_dss_symbolic *s = NULL;
        bm_status rs = bm_dss_analyze_f32(&ad, st->rp, st->ci, NULL, &s);
        if (rs != BM_OK) {
            if (best != NULL) bm_dss_symbolic_free(best);
            return rs;
        }
        bm_dss_symbolic_info si;
        bm_dss_symbolic_get_info(s, &si);
        if (si.factor_flops < best_flops) {
            if (best != NULL) bm_dss_symbolic_free(best);
            best = s;
            best_flops = si.factor_flops;
            st->ours_order = i == 0 ? "ND" : "AMD";
        } else {
            bm_dss_symbolic_free(s);
        }
    }
    st->sym = best;
    return bm_dss_symbolic_get_info(best, &st->si);
}

bm_status vs_dss_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) return BM_ERR_ARG;
    memset(pair, 0, sizeof *pair);

    dvs_kind kind;
    uint32_t dkind = BM_DSS_KIND_SPD, dim = 3u;
    bm_dss_mode mode = BM_DSS_HETERO;
    if (strcmp(request->name, "dss.hetero.chol_factor.f32") == 0) {
        kind = DK_CHOL_FACTOR;
    } else if (strcmp(request->name, "dss.hetero.chol_solve.f32") == 0) {
        kind = DK_CHOL_SOLVE;
    } else if (strcmp(request->name, "dss.hetero.ldlt_factor.f32") == 0) {
        kind = DK_LDLT_FACTOR;
        dkind = BM_DSS_KIND_SYM;
    } else if (strcmp(request->name, "dss.hetero.lu_factor.f32") == 0) {
        kind = DK_LU_FACTOR;
        dkind = BM_DSS_KIND_UNSYM;
    } else if (strcmp(request->name, "gpu.dss.batch_chol.f32") == 0) {
        kind = DK_BATCH_CHOL;
        mode = BM_DSS_GPU;
        dim = 2u;
    } else if (strcmp(request->name, "gpu.dss.trsv_levelset.f32") == 0) {
        kind = DK_TRSV;
        mode = BM_DSS_GPU;
    } else {
        snprintf(message, message_size, "unknown dss vs case '%s'",
                 request->name);
        return BM_ERR_ARG;
    }
    if (request->dim_count != 2) {
        snprintf(message, message_size, "%s wants 2 dimensions", request->name);
        return BM_ERR_ARG;
    }
    for (int i = 0; i < 2; i++) {
        if (request->dims[i] == 0ull ||
            request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
            snprintf(message, message_size, "%s dimension %d out of range",
                     request->name, i);
            return BM_ERR_RANGE;
        }
    }
    uint32_t n, batch = 1u, nrhs = 1u;
    if (kind == DK_BATCH_CHOL) {
        batch = (uint32_t)request->dims[0];
        n = (uint32_t)request->dims[1];
    } else if (kind == DK_CHOL_SOLVE || kind == DK_TRSV) {
        n = (uint32_t)request->dims[0];
        nrhs = (uint32_t)request->dims[1];
    } else {
        n = (uint32_t)request->dims[0];
        batch = (uint32_t)request->dims[1];
    }
    if (n < 8u || n > BM_DSS_MAX_N || batch > BM_DSS_MAX_BATCH ||
        nrhs > BM_DSS_MAX_RHS) {
        snprintf(message, message_size, "%s dimensions exceed API limits",
                 request->name);
        return BM_ERR_RANGE;
    }
    // Pattern, values and right-hand sides before anything is allocated:
    // index arrays, three copies of the values and three of the vectors.
    const uint64_t per = dkind == BM_DSS_KIND_UNSYM ? 2ull * dim + 1ull : dim + 1ull;
    const uint64_t nnz_est = (uint64_t)n * per;
    const uint64_t pre_bytes = ((uint64_t)n + 1ull) * 12ull + nnz_est * 16ull +
                               3ull * batch * nnz_est * 4ull +
                               3ull * batch * nrhs * (uint64_t)n * 4ull;
    if (pre_bytes > DVS_MAX_RAM_BYTES) {
        snprintf(message, message_size, "%s exceeds the 6 GiB memory cap",
                 request->name);
        return BM_ERR_RANGE;
    }

    @autoreleasepool {
        bm_status ms = dvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;
        dvs_state *st = (dvs_state *)calloc(1u, sizeof *st);
        if (st == NULL) return BM_ERR_MEMORY;
        st->kind = kind;
        st->dkind = dkind;
        st->n = n;
        st->batch = batch;
        st->nrhs = nrhs;
        st->dim = dim;
        st->prm.threads = 0u;
        st->prm.flags = 0u;
        grid_dims(n, dim, &st->gx, &st->gy, &st->gz);
        if (!build_pattern(st)) {
            dvs_release(st);
            snprintf(message, message_size, "out of memory for the pattern");
            return BM_ERR_MEMORY;
        }
        const uint64_t nnz = st->nnz;
        ms = pick_ours_order(st);
        if (ms != BM_OK) {
            dvs_release(st);
            snprintf(message, message_size, "symbolic analysis failed (%d)",
                     (int)ms);
            return ms;
        }
        const uint64_t ff = st->si.factor_floats;
        const uint64_t dense_bytes = (uint64_t)batch * n * n * 4ull;
        st->dense_ok = kind == DK_BATCH_CHOL && n <= DVS_DENSE_MAX_N &&
                       dense_bytes <= DVS_DENSE_MAX_BYTES;
        const uint64_t post_bytes =
            pre_bytes + 3ull * batch * ff * 4ull + batch * st->si.piv_ints * 4ull +
            (st->dense_ok ? dense_bytes : 0ull);
        if (post_bytes > DVS_MAX_RAM_BYTES) {
            dvs_release(st);
            snprintf(message, message_size,
                     "%s factors exceed the 6 GiB memory cap", request->name);
            return BM_ERR_RANGE;
        }

        const size_t vbytes = (size_t)batch * nnz * sizeof(float);
        const size_t xbytes = (size_t)batch * nrhs * n * sizeof(float);
        st->v0 = (float *)malloc(vbytes);
        st->b0 = (float *)malloc(xbytes);
        st->b_vals = (float *)malloc(vbytes);
        st->b_rhs = (float *)malloc(xbytes);
        st->b_x = (float *)calloc(1u, xbytes);
        st->anorm = (double *)malloc((size_t)batch * sizeof(double));
        st->perm = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        st->user_order = (int *)malloc(2u * (size_t)n * sizeof(int));
        if (st->v0 == NULL || st->b0 == NULL || st->b_vals == NULL ||
            st->b_rhs == NULL || st->b_x == NULL || st->anorm == NULL ||
            st->perm == NULL || st->user_order == NULL) {
            dvs_release(st);
            snprintf(message, message_size, "out of memory for the inputs");
            return BM_ERR_MEMORY;
        }
        const double sigma = dkind == BM_DSS_KIND_SYM ? helmholtz_shift(st) : 0.0;
        uint64_t seed = 0xD55155ull ^ ((uint64_t)kind << 40) ^
                        ((uint64_t)n << 8) ^ batch ^ ((uint64_t)nrhs << 24);
        for (uint32_t b = 0u; b < batch; b++) {
            fill_values(st, st->v0 + (size_t)b * nnz, sm64(&seed), sigma);
            st->anorm[b] = frob(st, st->v0 + (size_t)b * nnz);
        }
        for (size_t i = 0u; i < (size_t)batch * nrhs * n; i++) {
            st->b0[i] = (float)(2.0 * rng_u(&seed) - 1.0);
        }
        for (uint32_t b = 0u; b < batch; b++) {
            const float *src = st->v0 + (size_t)b * nnz;
            float *dst = st->b_vals + (size_t)b * nnz;
            for (uint64_t t = 0u; t < nnz; t++) dst[st->tr[t]] = src[t];
        }
        memcpy(st->b_rhs, st->b0, xbytes);
        // SparseSolvers reads a user order as each row's new position, the
        // inverse of the elimination order.
        bm_dss_symbolic_get_perm(st->sym, st->perm, NULL);
        for (uint32_t k = 0u; k < n; k++) {
            st->user_order[st->perm[k]] = (int)k;
            st->user_order[n + st->perm[k]] = (int)k;
        }

        ms = bm_gpu_dss_create((__bridge void *)g_dvs_dev,
                               (__bridge void *)g_dvs_q, mode, &st->eng,
                               message, message_size);
        if (ms != BM_OK) {
            dvs_release(st);
            return ms;
        }
        st->o_vals = alloc_shared(vbytes);
        st->o_fac = alloc_shared((size_t)batch * ff * sizeof(float));
        st->o_piv = alloc_shared((size_t)batch * st->si.piv_ints * 4u);
        st->o_b = alloc_shared(xbytes);
        st->o_x = alloc_shared(xbytes);
        st->o_sum = alloc_shared(32u);
        if (st->o_vals == nil || st->o_fac == nil || st->o_piv == nil ||
            st->o_b == nil || st->o_x == nil || st->o_sum == nil) {
            dvs_release(st);
            snprintf(message, message_size, "out of Metal buffer memory");
            return BM_ERR_MEMORY;
        }
        memcpy(st->o_vals.contents, st->v0, vbytes);
        memcpy(st->o_b.contents, st->b0, xbytes);
        if (kind == DK_CHOL_SOLVE || kind == DK_TRSV) {
            bm_dss_factor_desc fd = {.batch = 1u};
            ms = bm_cpu_dss_chol_factor_f32(st->sym, &fd, st->v0,
                                            (float *)st->o_fac.contents, NULL,
                                            &st->prm, NULL);
            if (ms != BM_OK) {
                dvs_release(st);
                snprintf(message, message_size, "our CPU factor failed (%d)",
                         (int)ms);
                return ms;
            }
        }

        const double fflops = st->si.factor_flops, sflops = st->si.solve_flops;
        switch (kind) {
        case DK_CHOL_FACTOR:
        case DK_LDLT_FACTOR:
        case DK_LU_FACTOR:
            pair->flops = (double)batch * fflops;
            pair->bytes = (double)batch * ((double)nnz + (double)ff +
                                           (double)st->si.piv_ints) * 4.0;
            break;
        case DK_CHOL_SOLVE:
            pair->flops = (double)nrhs * sflops;
            pair->bytes = ((double)ff + 2.0 * nrhs * (double)n) * 4.0;
            break;
        case DK_TRSV:
            pair->flops = 0.5 * (double)nrhs * sflops;
            pair->bytes = (0.5 * (double)ff + 2.0 * nrhs * (double)n) * 4.0;
            break;
        case DK_BATCH_CHOL:
            pair->flops = (double)batch * (fflops + sflops);
            pair->bytes = (double)batch *
                          ((double)nnz + (double)ff + 2.0 * (double)n) * 4.0;
            break;
        }

        dvs_cand cands[DVS_MAX_CANDS];
        const int n_cands = list_cands(st, cands);
        double best_ns = INFINITY;
        int best_idx = -1;
        char names[DVS_MAX_CANDS][32];
        double meds[DVS_MAX_CANDS];
        for (int ci = 0; ci < n_cands; ci++) {
            cand_name(&cands[ci], names[ci], sizeof names[ci]);
            double med = INFINITY;
            bm_status cs = cand_setup(st, &cands[ci]);
            char chk[160];
            if (cs == BM_OK && run_base(st, &cands[ci]) == BM_OK &&
                (memcpy(&st->best, &cands[ci], sizeof st->best),
                 check_side(st, VS_BASE, 0, chk, sizeof chk))) {
                const uint64_t wt0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - wt0 < DVS_TRIAL_WARM_NS) {
                    if (run_base(st, &cands[ci]) != BM_OK) break;
                }
                double samp[DVS_TRIAL_SAMPLES];
                for (int k = 0; k < DVS_TRIAL_SAMPLES; k++) {
                    const uint64_t s0 = bm_cpu_now_ns();
                    samp[k] = run_base(st, &cands[ci]) == BM_OK
                                  ? (double)(bm_cpu_now_ns() - s0)
                                  : INFINITY;
                }
                qsort(samp, DVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
                med = samp[DVS_TRIAL_SAMPLES / 2];
                // A candidate must pass on its last timed run too: an
                // unstable factorization can pass once and fail the next.
                if (!check_side(st, VS_BASE, 0, chk, sizeof chk)) med = INFINITY;
            }
            meds[ci] = med;
            if (isfinite(med) && shown_4g(med) < shown_4g(best_ns)) {
                best_ns = med;
                best_idx = ci;
            }
            cand_teardown(st, &cands[ci]);
        }
        char trials_buf[sizeof pair->trials];
        trials_list(trials_buf, sizeof trials_buf, names, meds, n_cands);
        if (best_idx < 0) {
            dvs_release(st);
            snprintf(message, message_size,
                     "no Apple baseline passed its check (%s)", trials_buf);
            return BM_ERR_NONFINITE;
        }
        st->best = cands[best_idx];
        ms = cand_setup(st, &st->best);
        if (ms != BM_OK) {
            dvs_release(st);
            snprintf(message, message_size, "the fastest baseline failed set-up");
            return ms;
        }
        cand_name(&st->best, pair->base_call, sizeof pair->base_call);
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);

        bm_status bs = run_base(st, &st->best);
        bm_status os = run_ours(st, 1);
        if (bs != BM_OK) {
            snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE],
                     "Apple baseline returned %d", (int)bs);
            pair->check_pass[VS_BASE] = 0;
        } else {
            pair->check_pass[VS_BASE] = check_side(
                st, VS_BASE, request->corrupt == VS_BASE, pair->check[VS_BASE],
                sizeof pair->check[VS_BASE]);
        }
        if (os != BM_OK) {
            snprintf(pair->check[VS_OURS], sizeof pair->check[VS_OURS],
                     "our call returned %d", (int)os);
            pair->check_pass[VS_OURS] = 0;
        } else {
            pair->check_pass[VS_OURS] = check_side(
                st, VS_OURS, request->corrupt == VS_OURS, pair->check[VS_OURS],
                sizeof pair->check[VS_OURS]);
        }
        if (pair->check_pass[VS_OURS]) {
            const size_t used = strlen(pair->check[VS_OURS]);
            snprintf(pair->check[VS_OURS] + used,
                     sizeof pair->check[VS_OURS] - used, "; %s order",
                     st->ours_order);
        }

        const uint64_t o0 = bm_cpu_now_ns();
        run_ours(st, 0);
        const double our_ns = (double)(bm_cpu_now_ns() - o0);
        const double faster = our_ns < best_ns ? our_ns : best_ns;
        uint32_t calls = faster > 0.0 ? (uint32_t)(5e6 / faster) : 1u;
        if (calls < 1u) calls = 1u;
        if (calls > 64u) calls = 64u;

        pair->state = st;
        pair->sample = dvs_sample;
        pair->release = dvs_release;
        pair->calls = calls;
        return BM_OK;
    }
}
