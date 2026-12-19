// SPDX-License-Identifier: Apache-2.0
//
// bm vs cases for the Voronoi engine. Apple ships no Voronoi, power-diagram,
// transport or distance-transform routine, so each case races the engine
// against 10-core GCD implementations written here, with no allocation
// inside a timed call: a face-list polyhedron clipper over a uniform grid
// with the security-radius stop (cells, power cells, Lloyd steps and the
// Newton transport solve, whose linear systems also run on Accelerate's
// sparse multiply and vDSP), and the separable lower-envelope distance
// transform in 64-bit integers. The same clipper compiled in double is the
// reference the cell, Lloyd and transport checks use; the distance
// transform is checked bit for bit against brute force on sampled voxels and
// between the two sides on every voxel.
#ifndef VVS_KERNEL_PASS
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dispatch/dispatch.h>
#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/status.h>
#include <baremetal/timing.h>
#include <baremetal/voronoi.h>

#define VVS_THREADS 10u
#define VVS_BLOCK 128u
#define VVS_TRIAL_SAMPLES 3
#define VVS_TRIAL_WARM_NS 15000000ull
#define VVS_SPIN_TIMEOUT_NS 60000000000ull
#define VVS_MAX_RAM_BYTES (6ull << 30)
#define VVS_SEED 149u
#define VVS_MAXF 96
#define VVS_MAXV 48
#define VVS_CAND 2048
#define VVS_NBR 64u
#define VVS_OCC 2.0
#define VVS_MAX_G 1024u
#define VVS_EDT_SAMPLES 4096u
#define VVS_EDT_DENSITY 1.0e-3
#define VVS_TOL_CELLS 1.0e-5
#define VVS_TOL_CVT 1.0e-4
#define VVS_TOL_SDOT_PSI 1.0e-4
#define VVS_TOL_SDOT_MASS 1.0e-3
#define VVS_TOL_SDOT_L2 1.0e-4
#define VVS_SDOT_TRIALS 8u
#define VVS_CG_TOL 1.0e-4f
#define VVS_MAX_CG 200u

typedef enum vvs_kind {
    VK_CELLS = 0,
    VK_POWER,
    VK_CVT,
    VK_SDOT,
    VK_EDT
} vvs_kind;

typedef enum vvs_cand { VC_GCD = 0, VC_GCD_ACCEL } vvs_cand;

static id<MTLDevice> g_vvs_dev;
static id<MTLCommandQueue> g_vvs_q;
static id<MTLSharedEvent> g_vvs_ev;
static uint64_t g_vvs_sig;

static bm_status vvs_open_metal(char *message, size_t message_size)
{
    if (g_vvs_dev != nil) return BM_OK;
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
    g_vvs_dev = dev;
    g_vvs_q = q;
    g_vvs_ev = ev;
    return BM_OK;
}

static bm_status vvs_wait(id<MTLCommandBuffer> cb)
{
    const uint64_t sig = ++g_vvs_sig;
    [cb encodeSignalEvent:g_vvs_ev value:sig];
    [cb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_vvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > VVS_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static inline uint64_t vvs_sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double vvs_u01(uint64_t *s)
{
    return (double)(vvs_sm64(s) >> 11) * (1.0 / 9007199254740992.0);
}

static int vvs_cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double vvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> vvs_buf(size_t bytes)
{
    id<MTLBuffer> b =
        [g_vvs_dev newBufferWithLength:(bytes > 0u ? bytes : 4u)
                               options:MTLResourceStorageModeShared];
    if (b != nil) memset(b.contents, 0, b.length);
    return b;
}

static bm_voronoi_buf vvs_vb(id<MTLBuffer> b)
{
    bm_voronoi_buf r = {b != nil ? (__bridge void *)b : NULL, 0u};
    return r;
}

// ---------------------------------------------------------------------------
// The uniform grid: about VVS_OCC sites a cell, sorted by cell
// ---------------------------------------------------------------------------

typedef struct vvs_grid {
    uint32_t g[3];
    double h[3], inv[3];
    uint32_t ncell;
    uint32_t *start; // [ncell + 1]
    uint32_t *count; // [ncell]
    uint32_t *order; // [n]
    uint32_t *cell;  // [n]
} vvs_grid;

static int vvs_grid_alloc(vvs_grid *G, uint32_t n, const float L[3])
{
    const double vol = (double)L[0] * L[1] * L[2];
    const double h = cbrt(vol * VVS_OCC / (double)n);
    uint64_t nc = 1u;
    for (int a = 0; a < 3; a++) {
        double ga = floor((double)L[a] / h);
        if (ga < 1.0) ga = 1.0;
        if (ga > (double)VVS_MAX_G) ga = (double)VVS_MAX_G;
        G->g[a] = (uint32_t)ga;
        G->h[a] = (double)L[a] / ga;
        G->inv[a] = ga / (double)L[a];
        nc *= G->g[a];
    }
    G->ncell = (uint32_t)nc;
    G->start = (uint32_t *)calloc(nc + 1u, sizeof(uint32_t));
    G->count = (uint32_t *)calloc(nc, sizeof(uint32_t));
    G->order = (uint32_t *)calloc(n, sizeof(uint32_t));
    G->cell = (uint32_t *)calloc(n, sizeof(uint32_t));
    return G->start && G->count && G->order && G->cell;
}

static void vvs_grid_free(vvs_grid *G)
{
    free(G->start);
    free(G->count);
    free(G->order);
    free(G->cell);
    memset(G, 0, sizeof *G);
}

static inline uint32_t vvs_cell_coord(const vvs_grid *G, int a, double x)
{
    double c = floor(x * G->inv[a]);
    if (c < 0.0) c = 0.0;
    if (c > (double)(G->g[a] - 1u)) c = (double)(G->g[a] - 1u);
    return (uint32_t)c;
}

// ---------------------------------------------------------------------------
// The clipper, compiled for float (the GCD side) and for double (the
// reference)
// ---------------------------------------------------------------------------

struct vvs_state;

#define VVS_KERNEL_PASS 1
#define VT float
#define VVS_FN(x) vvs_f_##x
#define VVS_SQRT sqrtf
#define VVS_FLOAT 1
#include __FILE__
#undef VT
#undef VVS_FN
#undef VVS_SQRT
#undef VVS_FLOAT
#define VT double
#define VVS_FN(x) vvs_d_##x
#define VVS_SQRT sqrt
#define VVS_FLOAT 0
#include __FILE__
#undef VT
#undef VVS_FN
#undef VVS_SQRT
#undef VVS_FLOAT

// ---------------------------------------------------------------------------
// The distance transform: rows along x, then lower envelopes along y and z in
// 64-bit integers, the smaller index winning ties
// ---------------------------------------------------------------------------

typedef struct vvs_line {
    uint32_t s[BM_VORONOI_EDT_MAX_DIM];
    uint64_t z[BM_VORONOI_EDT_MAX_DIM];
    uint64_t f[BM_VORONOI_EDT_MAX_DIM];
    uint64_t g[BM_VORONOI_EDT_MAX_DIM];
    int32_t ax[BM_VORONOI_EDT_MAX_DIM];
    int32_t ay[BM_VORONOI_EDT_MAX_DIM];
} vvs_line;

typedef struct vvs_edt {
    uint32_t nx, ny, nz;
    uint64_t W[3];
    int32_t e;
    const uint8_t *mask;
    float *dist;
    uint32_t *index;
    int32_t *fx, *fy; // feature x and y of each voxel after the y pass
    vvs_line *lines;  // one per thread
} vvs_edt;

// The first point at or after which parabola u lies strictly below
// parabola v (v < u), clamped to n.
static inline uint64_t vvs_first_below(uint64_t fv, uint64_t fu, uint64_t W,
                                       uint32_t v, uint32_t u, uint32_t n)
{
    const int64_t num = (int64_t)fu - (int64_t)fv +
                        (int64_t)W * ((int64_t)u * u - (int64_t)v * v);
    const int64_t den = 2 * (int64_t)W * (int64_t)(u - v);
    int64_t q = num >= 0 ? num / den + 1 : -((-num) / den);
    if (q < 0) q = 0;
    return q >= (int64_t)n ? n : (uint64_t)q;
}

// Lower envelope of f[q] + W (t - q)^2: returns the parabola count; s[k] is
// the k-th parabola and z[k] the first point it owns.
static uint32_t vvs_envelope(vvs_line *L, const uint64_t *f, uint32_t n,
                             uint64_t W)
{
    int32_t k = -1;
    for (uint32_t q = 0u; q < n; q++) {
        if (f[q] == UINT64_MAX) continue;
        for (;;) {
            if (k < 0) break;
            const uint64_t t = L->z[k];
            const uint64_t da = t > L->s[k] ? t - L->s[k] : L->s[k] - t;
            const uint64_t db = t > q ? t - q : q - t;
            const uint64_t a = L->f[k] + W * da * da;
            const uint64_t b = f[q] + W * db * db;
            if (b < a) {
                k--;
                continue;
            }
            break;
        }
        if (k < 0) {
            k = 0;
            L->s[0] = q;
            L->z[0] = 0u;
            L->f[0] = f[q];
            continue;
        }
        const uint64_t t = vvs_first_below(L->f[k], f[q], W, L->s[k], q, n);
        if (t < n) {
            k++;
            L->s[k] = q;
            L->z[k] = t;
            L->f[k] = f[q];
        }
    }
    return (uint32_t)(k + 1);
}

static void vvs_edt_plane(const vvs_edt *E, uint32_t z, vvs_line *L)
{
    const uint32_t nx = E->nx, ny = E->ny;
    const size_t base = (size_t)z * ny * nx;
    // Rows: the nearest feature along x, the left one on ties.
    for (uint32_t y = 0u; y < ny; y++) {
        const uint8_t *m = E->mask + base + (size_t)y * nx;
        int32_t *fx = E->fx + base + (size_t)y * nx;
        int32_t last = -1;
        for (uint32_t x = 0u; x < nx; x++) {
            if (m[x]) last = (int32_t)x;
            fx[x] = last;
        }
        int32_t next = -1;
        for (uint32_t x = nx; x-- > 0u;) {
            if (m[x]) next = (int32_t)x;
            if (next >= 0 && (fx[x] < 0 || next - (int32_t)x < (int32_t)x - fx[x])) {
                fx[x] = next;
            }
        }
    }
    // Columns along y.
    for (uint32_t x = 0u; x < nx; x++) {
        for (uint32_t y = 0u; y < ny; y++) {
            const int32_t f = E->fx[base + (size_t)y * nx + x];
            L->ax[y] = f;
            const int64_t d = (int64_t)f - (int64_t)x;
            L->g[y] = f < 0 ? UINT64_MAX : (uint64_t)(d * d) * E->W[0];
        }
        const uint32_t m = vvs_envelope(L, L->g, ny, E->W[1]);
        uint32_t k = 0u;
        for (uint32_t y = 0u; y < ny; y++) {
            int32_t ox = -1, oy = -1;
            if (m > 0u) {
                while (k + 1u < m && L->z[k + 1u] <= y) k++;
                oy = (int32_t)L->s[k];
                ox = L->ax[oy];
            }
            E->fy[base + (size_t)y * nx + x] = oy;
            L->ay[y] = ox;
        }
        for (uint32_t y = 0u; y < ny; y++) {
            E->fx[base + (size_t)y * nx + x] = L->ay[y];
        }
    }
}

static void vvs_edt_column(const vvs_edt *E, uint32_t y, vvs_line *L)
{
    const uint32_t nx = E->nx, ny = E->ny, nz = E->nz;
    const size_t plane = (size_t)ny * nx;
    for (uint32_t x = 0u; x < nx; x++) {
        const size_t b = (size_t)y * nx + x;
        for (uint32_t z = 0u; z < nz; z++) {
            const int32_t fx = E->fx[b + z * plane], fy = E->fy[b + z * plane];
            L->ax[z] = fx;
            L->ay[z] = fy;
            if (fx < 0) {
                L->g[z] = UINT64_MAX;
            } else {
                const int64_t dx = (int64_t)fx - x, dy = (int64_t)fy - y;
                L->g[z] = (uint64_t)(dx * dx) * E->W[0] +
                          (uint64_t)(dy * dy) * E->W[1];
            }
        }
        const uint32_t m = vvs_envelope(L, L->g, nz, E->W[2]);
        uint32_t k = 0u;
        for (uint32_t z = 0u; z < nz; z++) {
            float d = INFINITY;
            uint32_t idx = BM_VORONOI_NONE;
            if (m > 0u) {
                while (k + 1u < m && L->z[k + 1u] <= z) k++;
                const uint32_t s = L->s[k];
                const uint64_t dz = s > z ? s - z : z - s;
                d = bm_voronoi_edt_to_f32(L->f[k] + E->W[2] * dz * dz, E->e);
                idx = (uint32_t)(((size_t)s * ny + (uint32_t)L->ay[s]) * nx +
                                 (uint32_t)L->ax[s]);
            }
            E->dist[b + z * plane] = d;
            E->index[b + z * plane] = idx;
        }
    }
}

static void vvs_edt_run(const vvs_edt *E)
{
    dispatch_queue_t gq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const uint32_t nz = E->nz, ny = E->ny;
    dispatch_apply(VVS_THREADS, gq, ^(size_t t) {
        const uint32_t lo = (uint32_t)((uint64_t)nz * t / VVS_THREADS);
        const uint32_t hi = (uint32_t)((uint64_t)nz * (t + 1u) / VVS_THREADS);
        for (uint32_t z = lo; z < hi; z++) vvs_edt_plane(E, z, &E->lines[t]);
    });
    dispatch_apply(VVS_THREADS, gq, ^(size_t t) {
        const uint32_t lo = (uint32_t)((uint64_t)ny * t / VVS_THREADS);
        const uint32_t hi = (uint32_t)((uint64_t)ny * (t + 1u) / VVS_THREADS);
        for (uint32_t y = lo; y < hi; y++) vvs_edt_column(E, y, &E->lines[t]);
    });
}

// ---------------------------------------------------------------------------
// Case state
// ---------------------------------------------------------------------------

typedef struct vvs_state {
    vvs_kind kind;
    bm_voronoi_mode mode;
    uint32_t n, iters, newton;
    float L[3];
    bm_gpu_voronoi *eng;
    vvs_cand base_cand;
    // Inputs (float) and the double reference copies.
    float *sites, *wts, *mass;
    double *dsites, *dwts, *dmass;
    // Ours.
    id<MTLBuffer> o_sites, o_wts, o_mass, o_w0, o_psi;
    id<MTLBuffer> o_out[8];
    id<MTLBuffer> o_sites_out, o_vol, o_energy, o_sum;
    id<MTLBuffer> o_mask, o_dist, o_index;
    bm_voronoi_params cp;
    bm_voronoi_cvt_params vp;
    bm_voronoi_sdot_params sp;
    bm_voronoi_edt_params ep;
    // The GCD side.
    vvs_grid grid;
    vvs_f_cell *fcells;
    vvs_f_out fo, fo2;
    float *b_sites_b, *b_energy, *b_psi, *b_wt;
    vvs_f_sd fsd;
    vvs_edt edt;
    float *b_dist;
    uint32_t *b_index;
    uint8_t *mask;
    // Accelerate's sparse multiply for the transport solve.
    long *acc_cols;
    int *acc_rows;
    float *acc_vals;
} vvs_state;

static void vvs_release(void *ptr)
{
    vvs_state *st = (vvs_state *)ptr;
    if (st == NULL) return;
    @autoreleasepool {
        if (st->eng != NULL) bm_gpu_voronoi_free(st->eng);
        st->o_sites = nil;
        st->o_wts = nil;
        st->o_mass = nil;
        st->o_w0 = nil;
        st->o_psi = nil;
        for (int k = 0; k < 8; k++) st->o_out[k] = nil;
        st->o_sites_out = nil;
        st->o_vol = nil;
        st->o_energy = nil;
        st->o_sum = nil;
        st->o_mask = nil;
        st->o_dist = nil;
        st->o_index = nil;
        free(st->sites);
        free(st->wts);
        free(st->mass);
        free(st->dsites);
        free(st->dwts);
        free(st->dmass);
        vvs_grid_free(&st->grid);
        free(st->fcells);
        vvs_f_out_free(&st->fo);
        vvs_f_out_free(&st->fo2);
        free(st->b_sites_b);
        free(st->b_energy);
        free(st->b_psi);
        free(st->b_wt);
        vvs_f_sd_free(&st->fsd);
        free(st->edt.fx);
        free(st->edt.fy);
        free(st->edt.lines);
        free(st->b_dist);
        free(st->b_index);
        free(st->mask);
        free(st->acc_cols);
        free(st->acc_rows);
        free(st->acc_vals);
        free(st);
    }
}

// ---------------------------------------------------------------------------
// The GCD side's transport solve with Accelerate's sparse multiply and vDSP
// in its conjugate gradients
// ---------------------------------------------------------------------------

// The volume Hessian of the table as a sparse matrix: row i holds -h_ij by
// ascending j, duplicates merged, and the row sum on the diagonal.
static SparseMatrix_Float vvs_accel_matrix(vvs_state *st, const vvs_f_out *o)
{
    const uint32_t n = st->n, mx = o->mx;
    long nnz = 0;
    for (uint32_t i = 0u; i < n; i++) {
        st->acc_cols[i] = nnz;
        int *rows = st->acc_rows + nnz;
        float *vals = st->acc_vals + nnz;
        int cnt = 0;
        float diag = 0.0f;
        for (uint32_t e = 0u; e < o->deg[i]; e++) {
            const int j = (int)o->nbr[(size_t)i * mx + e];
            const float h = o->hess[(size_t)i * mx + e];
            diag += h;
            int at = cnt;
            while (at > 0 && rows[at - 1] > j) at--;
            if (at > 0 && rows[at - 1] == j) {
                vals[at - 1] -= h;
                continue;
            }
            memmove(rows + at + 1, rows + at, (size_t)(cnt - at) * sizeof(int));
            memmove(vals + at + 1, vals + at, (size_t)(cnt - at) * sizeof(float));
            rows[at] = j;
            vals[at] = -h;
            cnt++;
        }
        int at = cnt;
        while (at > 0 && rows[at - 1] > (int)i) at--;
        memmove(rows + at + 1, rows + at, (size_t)(cnt - at) * sizeof(int));
        memmove(vals + at + 1, vals + at, (size_t)(cnt - at) * sizeof(float));
        rows[at] = (int)i;
        vals[at] = diag;
        cnt++;
        nnz += cnt;
    }
    st->acc_cols[n] = nnz;
    SparseMatrixStructure s;
    memset(&s, 0, sizeof s);
    s.rowCount = (int)n;
    s.columnCount = (int)n;
    s.columnStarts = st->acc_cols;
    s.rowIndices = st->acc_rows;
    s.attributes.kind = SparseOrdinary;
    s.blockSize = 1;
    SparseMatrix_Float A = {s, st->acc_vals};
    return A;
}

// Jacobi-preconditioned conjugate gradients on H delta = g in the zero-mean
// subspace, with Accelerate doing the products and vDSP the vector updates.
static uint32_t vvs_accel_cg(vvs_state *st, const vvs_f_out *o, const float *g,
                             float *x, vvs_f_sd *S, uint32_t max_cg,
                             float cg_tol)
{
    const uint32_t n = st->n;
    const vDSP_Length N = n;
    SparseMatrix_Float A = vvs_accel_matrix(st, o);
    float *r = S->r, *z = S->z, *p = S->p, *q = S->q, *dg = S->dg;
    for (uint32_t i = 0u; i < n; i++) {
        float d = 0.0f;
        for (uint32_t e = 0u; e < o->deg[i]; e++) {
            d += o->hess[(size_t)i * o->mx + e];
        }
        dg[i] = d > 0.0f ? 1.0f / d : 0.0f;
    }
    memset(x, 0, n * sizeof(float));
    memcpy(r, g, n * sizeof(float));
    float mean = 0.0f;
    vDSP_meanv(r, 1, &mean, N);
    mean = -mean;
    vDSP_vsadd(r, 1, &mean, r, 1, N);
    float r0 = 0.0f;
    vDSP_svesq(r, 1, &r0, N);
    const float stop = cg_tol * cg_tol * r0;
    vDSP_vmul(r, 1, dg, 1, z, 1, N);
    vDSP_meanv(z, 1, &mean, N);
    mean = -mean;
    vDSP_vsadd(z, 1, &mean, z, 1, N);
    memcpy(p, z, n * sizeof(float));
    float rz = 0.0f;
    vDSP_dotpr(r, 1, z, 1, &rz, N);
    uint32_t it = 0u;
    float rr = r0;
    while (it < max_cg && rr > stop && rz > 0.0f) {
        DenseVector_Float pv = {(int)n, p}, qv = {(int)n, q};
        SparseMultiply(A, pv, qv);
        float pq = 0.0f;
        vDSP_dotpr(p, 1, q, 1, &pq, N);
        if (!(pq > 0.0f)) break;
        float a = rz / pq;
        vDSP_vsma(p, 1, &a, x, 1, x, 1, N);
        a = -a;
        vDSP_vsma(q, 1, &a, r, 1, r, 1, N);
        vDSP_svesq(r, 1, &rr, N);
        vDSP_vmul(r, 1, dg, 1, z, 1, N);
        vDSP_meanv(z, 1, &mean, N);
        mean = -mean;
        vDSP_vsadd(z, 1, &mean, z, 1, N);
        float rzn = 0.0f;
        vDSP_dotpr(r, 1, z, 1, &rzn, N);
        float be = rzn / rz;
        rz = rzn;
        vDSP_vsma(p, 1, &be, z, 1, p, 1, N);
        it++;
    }
    return it;
}

// ---------------------------------------------------------------------------
// Ours and the base side
// ---------------------------------------------------------------------------

static bm_status vvs_run_ours(vvs_state *st, int with_summary)
{
    // info and the summary stay NULL inside every timed call.
    switch (st->kind) {
    case VK_CELLS:
    case VK_POWER: {
        bm_voronoi_gpu_cells_out go;
        memset(&go, 0, sizeof go);
        go.volume = vvs_vb(st->o_out[0]);
        go.centroid = vvs_vb(st->o_out[1]);
        go.area = vvs_vb(st->o_out[2]);
        go.moment = vvs_vb(st->o_out[3]);
        go.topo = vvs_vb(st->o_out[4]);
        go.nbr = vvs_vb(st->o_out[5]);
        go.nbr_area = vvs_vb(st->o_out[6]);
        go.nbr_hess = vvs_vb(st->o_out[7]);
        if (st->kind == VK_CELLS) {
            return bm_gpu_voronoi_cells3d_f32(st->eng, st->n,
                                              vvs_vb(st->o_sites), &go, &st->cp,
                                              NULL);
        }
        return bm_gpu_voronoi_power3d_f32(st->eng, st->n, vvs_vb(st->o_sites),
                                          vvs_vb(st->o_wts), &go, &st->cp,
                                          NULL);
    }
    case VK_EDT:
        return bm_gpu_voronoi_edt3d_f32(st->eng, vvs_vb(st->o_mask),
                                        vvs_vb(st->o_dist),
                                        vvs_vb(st->o_index), &st->ep, NULL);
    default:
        break;
    }
    id<MTLCommandBuffer> cb = [g_vvs_q commandBuffer];
    if (cb == nil) return BM_ERR_METAL;
    const bm_voronoi_buf sum = with_summary ? vvs_vb(st->o_sum)
                                            : vvs_vb(nil);
    bm_status s;
    if (st->kind == VK_CVT) {
        s = bm_gpu_voronoi_cvt3d_f32_encode(
            st->eng, (__bridge void *)cb, st->n, vvs_vb(st->o_sites),
            vvs_vb(st->o_sites_out), vvs_vb(st->o_vol), vvs_vb(st->o_energy),
            sum, &st->vp);
    } else {
        // The solve updates the weights in place: each call starts again
        // from zero.
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        if (bl == nil) return BM_ERR_METAL;
        [bl copyFromBuffer:st->o_w0
              sourceOffset:0
                  toBuffer:st->o_psi
         destinationOffset:0
                      size:(size_t)st->n * 4u];
        [bl endEncoding];
        s = bm_gpu_voronoi_sdot3d_f32_encode(
            st->eng, (__bridge void *)cb, st->n, vvs_vb(st->o_sites),
            vvs_vb(st->o_mass), vvs_vb(st->o_psi), vvs_vb(st->o_vol), sum,
            &st->sp);
    }
    if (s != BM_OK) return s;
    const bm_status ws = vvs_wait(cb);
    if (ws != BM_OK) return ws;
    if (with_summary) {
        const uint32_t code = ((const uint32_t *)st->o_sum.contents)[2];
        if (code == 1u) return BM_ERR_NONFINITE;
        if (code == 2u) return BM_ERR_RANGE;
    }
    return BM_OK;
}

static bm_status vvs_run_base(vvs_state *st, vvs_cand c)
{
    switch (st->kind) {
    case VK_CELLS:
    case VK_POWER: {
        vvs_f_ctx X;
        vvs_f_ctx_init(&X, st->n, st->sites, st->kind == VK_POWER ? st->wts : NULL,
                       st->L, 0, &st->grid, st->fcells);
        vvs_f_grid_build(&st->grid, st->n, st->sites);
        return vvs_f_run(&X, &st->fo) ? BM_ERR_RANGE : BM_OK;
    }
    case VK_CVT:
        return vvs_f_cvt(st->n, st->sites, st->b_sites_b, st->b_energy, st->L,
                         0, st->iters, 1.0f, &st->grid, st->fcells, &st->fo)
                   ? BM_ERR_RANGE
                   : BM_OK;
    case VK_SDOT: {
        memset(st->b_psi, 0, (size_t)st->n * sizeof(float));
        vvs_f_sd *S = &st->fsd;
        S->accel = c == VC_GCD_ACCEL ? st : NULL;
        const int r = vvs_f_sdot(st->n, st->sites, st->mass, st->b_psi,
                                 st->b_wt, st->L, 0, st->newton, VVS_MAX_CG,
                                 0.0f, VVS_CG_TOL, &st->grid, st->fcells,
                                 &st->fo, &st->fo2, S);
        return r < 0 ? BM_ERR_RANGE : BM_OK;
    }
    default:
        vvs_edt_run(&st->edt);
        return BM_OK;
    }
}

static const char *vvs_cand_name(const vvs_state *st, vvs_cand c)
{
    switch (st->kind) {
    case VK_EDT: return "gcd.10c.envelope.u64";
    case VK_SDOT:
        return c == VC_GCD_ACCEL ? "gcd.10c+accelerate.sparse.vdsp"
                                 : "gcd.10c";
    default: return "gcd.10c";
    }
}

static bm_status vvs_sample(void *ptr, int side, uint32_t calls, uint64_t *ns)
{
    vvs_state *st = (vvs_state *)ptr;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        const bm_status ms = side == VS_OURS ? vvs_run_ours(st, 0)
                                             : vvs_run_base(st, st->base_cand);
        if (ms != BM_OK) return ms;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// References and checks
// ---------------------------------------------------------------------------

// Relative L2 error of got against ref; NaN when got holds a non-finite.
static double vvs_rel_l2(const float *got, const double *ref, size_t n,
                         size_t stride)
{
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const float g = got[i * stride];
        if (!isfinite(g)) return NAN;
        const double d = (double)g - ref[i * stride];
        e2 += d * d;
        r2 += ref[i * stride] * ref[i * stride];
    }
    return r2 > 0.0 ? sqrt(e2 / r2) : sqrt(e2);
}

static inline uint32_t vvs_bits(const float *d, size_t v, int corrupt)
{
    const float x = corrupt && v == 0u ? NAN : d[v];
    uint32_t b;
    memcpy(&b, &x, sizeof b);
    return b;
}

typedef struct vvs_ref {
    double *vol, *cen, *diag, *sites, *energy, *psi;
    float *dist;
    uint32_t *index;
} vvs_ref;

static void vvs_ref_free(vvs_ref *r)
{
    free(r->vol);
    free(r->cen);
    free(r->diag);
    free(r->sites);
    free(r->energy);
    free(r->psi);
    free(r->dist);
    free(r->index);
    memset(r, 0, sizeof *r);
}

// Brute-force distances and indices of sampled voxels.
static int vvs_edt_samples(const vvs_state *st, uint32_t *vox, float *dist,
                           uint32_t *idx)
{
    const uint32_t nx = st->ep.dims[0], ny = st->ep.dims[1],
                   nz = st->ep.dims[2];
    const size_t N = (size_t)nx * ny * nz;
    uint64_t s = VVS_SEED ^ 0xED7u;
    size_t nf = 0u;
    for (size_t v = 0u; v < N; v++) nf += st->mask[v] != 0u;
    uint32_t *feat = (uint32_t *)malloc((nf > 0u ? nf : 1u) * sizeof(uint32_t));
    if (feat == NULL) return 0;
    nf = 0u;
    for (size_t v = 0u; v < N; v++) {
        if (st->mask[v]) feat[nf++] = (uint32_t)v;
    }
    for (uint32_t k = 0u; k < VVS_EDT_SAMPLES; k++) {
        vox[k] = (uint32_t)(vvs_sm64(&s) % N);
    }
    const uint64_t *W = st->edt.W;
    const int32_t e = st->edt.e;
    dispatch_apply(VVS_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t t) {
                       const uint32_t lo = VVS_EDT_SAMPLES * (uint32_t)t / VVS_THREADS;
                       const uint32_t hi =
                           VVS_EDT_SAMPLES * (uint32_t)(t + 1u) / VVS_THREADS;
                       for (uint32_t k = lo; k < hi; k++) {
                           const uint32_t v = vox[k];
                           const int64_t x = v % nx, y = (v / nx) % ny,
                                         z = v / ((size_t)nx * ny);
                           uint64_t best = UINT64_MAX;
                           uint32_t bi = BM_VORONOI_NONE;
                           for (size_t f = 0u; f < nf; f++) {
                               const uint32_t u = feat[f];
                               const int64_t dx = (int64_t)(u % nx) - x,
                                             dy = (int64_t)((u / nx) % ny) - y,
                                             dz = (int64_t)(u / ((size_t)nx * ny)) - z;
                               const uint64_t d2 = W[0] * (uint64_t)(dx * dx) +
                                                   W[1] * (uint64_t)(dy * dy) +
                                                   W[2] * (uint64_t)(dz * dz);
                               if (d2 < best) {
                                   best = d2;
                                   bi = u;
                               }
                           }
                           dist[k] = nf ? bm_voronoi_edt_to_f32(best, e) : INFINITY;
                           idx[k] = bi;
                       }
                   });
    free(feat);
    return 1;
}

static int vvs_reference(vvs_state *st, vvs_ref *r)
{
    const uint32_t n = st->n;
    if (st->kind == VK_EDT) {
        r->dist = (float *)calloc(VVS_EDT_SAMPLES, sizeof(float));
        r->index = (uint32_t *)calloc(VVS_EDT_SAMPLES * 2u, sizeof(uint32_t));
        if (r->dist == NULL || r->index == NULL) return 0;
        return vvs_edt_samples(st, r->index + VVS_EDT_SAMPLES, r->dist, r->index);
    }
    vvs_grid G;
    memset(&G, 0, sizeof G);
    if (!vvs_grid_alloc(&G, n, st->L)) {
        vvs_grid_free(&G);
        return 0;
    }
    vvs_d_cell *cells = (vvs_d_cell *)calloc(VVS_THREADS, sizeof(vvs_d_cell));
    vvs_d_out o, o2;
    memset(&o, 0, sizeof o);
    memset(&o2, 0, sizeof o2);
    const uint32_t mx = st->kind == VK_CELLS || st->kind == VK_CVT ? 0u
                                                                   : VVS_NBR;
    int ok = cells != NULL && vvs_d_out_alloc(&o, n, mx) &&
             vvs_d_out_alloc(&o2, n, mx);
    if (ok && (st->kind == VK_CELLS || st->kind == VK_POWER)) {
        vvs_d_ctx X;
        vvs_d_ctx_init(&X, n, st->dsites, st->kind == VK_POWER ? st->dwts : NULL,
                       st->L, 0, &G, cells);
        vvs_d_grid_build(&G, n, st->dsites);
        ok = vvs_d_run(&X, &o) == 0;
        r->vol = (double *)malloc((size_t)n * sizeof(double));
        r->cen = (double *)malloc((size_t)n * 3u * sizeof(double));
        r->diag = (double *)calloc(n, sizeof(double));
        ok = ok && r->vol && r->cen && r->diag;
        if (ok) {
            memcpy(r->vol, o.vol, (size_t)n * sizeof(double));
            memcpy(r->cen, o.cen, (size_t)n * 3u * sizeof(double));
            for (uint32_t i = 0u; i < n && mx > 0u; i++) {
                for (uint32_t e = 0u; e < o.deg[i]; e++) {
                    r->diag[i] += o.hess[(size_t)i * mx + e];
                }
            }
        }
    } else if (ok && st->kind == VK_CVT) {
        r->sites = (double *)malloc((size_t)n * 3u * sizeof(double));
        r->energy = (double *)malloc((st->iters + 1u) * sizeof(double));
        ok = r->sites && r->energy;
        if (ok) {
            ok = vvs_d_cvt(n, st->dsites, r->sites, r->energy, st->L, 0,
                           st->iters, 1.0, &G, cells, &o) == 0;
        }
    } else if (ok) {
        r->psi = (double *)calloc(n, sizeof(double));
        r->vol = (double *)calloc(n, sizeof(double));
        double *wt = (double *)calloc(n, sizeof(double));
        vvs_d_sd S;
        memset(&S, 0, sizeof S);
        ok = r->psi && r->vol && wt && vvs_d_sd_alloc(&S, n);
        if (ok) {
            ok = vvs_d_sdot(n, st->dsites, st->dmass, r->psi, wt, st->L, 0,
                            BM_VORONOI_MAX_NEWTON, 1000u, 1e-8, 1e-8, &G,
                            cells, &o, &o2, &S) >= 0;
            memcpy(r->vol, o.vol, (size_t)n * sizeof(double));
        }
        vvs_d_sd_free(&S);
        free(wt);
    }
    vvs_d_out_free(&o);
    vvs_d_out_free(&o2);
    free(cells);
    vvs_grid_free(&G);
    return ok;
}

// Checks one side's output; corrupt replaces its first value with a NaN
// first, so the check must fail.
static void vvs_verify(vvs_state *st, const vvs_ref *r, int side, int corrupt,
                       int *pass, char *chk, size_t chk_sz)
{
    const uint32_t n = st->n;
    const int ours = side == VS_OURS;
    switch (st->kind) {
    case VK_CELLS:
    case VK_POWER: {
        float *vol = ours ? (float *)st->o_out[0].contents : st->fo.vol;
        const float *cen = ours ? (const float *)st->o_out[1].contents
                                : st->fo.cen;
        if (corrupt) vol[0] = NAN;
        const double ev = vvs_rel_l2(vol, r->vol, n, 1u);
        // First moments V c: the centroid of a nearly empty power cell
        // moves with the last bits of its volume.
        double e2 = 0.0, m2 = 0.0;
        for (size_t k = 0u; k < (size_t)n * 3u; k++) {
            const double a = (double)vol[k / 3u] * cen[k];
            const double b = r->vol[k / 3u] * r->cen[k];
            e2 += (a - b) * (a - b);
            m2 += b * b;
        }
        const double ec = sqrt(e2 / m2);
        double sv = 0.0;
        for (uint32_t i = 0u; i < n; i++) sv += vol[i];
        const double vtot = (double)st->L[0] * st->L[1] * st->L[2];
        const double ep = fabs(sv - vtot) / vtot;
        uint32_t euler = 0u;
        double eh = 0.0;
        if (ours) {
            const uint32_t *t = (const uint32_t *)st->o_out[4].contents;
            for (uint32_t i = 0u; i < n; i++) {
                euler += vol[i] > 0.0f && t[4u * i] + t[4u * i + 2u] !=
                                              t[4u * i + 1u] + 2u;
            }
        }
        if (st->kind == VK_POWER) {
            float *dg = (float *)malloc((size_t)n * sizeof(float));
            const uint32_t mx = VVS_NBR;
            for (uint32_t i = 0u; i < n && dg != NULL; i++) {
                double d = 0.0;
                if (ours) {
                    const uint32_t nf = ((const uint32_t *)st->o_out[4]
                                             .contents)[4u * i + 3u];
                    const float *h = (const float *)st->o_out[7].contents;
                    for (uint32_t e = 0u; e < nf; e++) d += h[(size_t)i * mx + e];
                } else {
                    for (uint32_t e = 0u; e < st->fo.deg[i]; e++) {
                        d += st->fo.hess[(size_t)i * mx + e];
                    }
                }
                dg[i] = (float)d;
            }
            eh = dg != NULL ? vvs_rel_l2(dg, r->diag, n, 1u) : NAN;
            free(dg);
        }
        *pass = isfinite(ev) && isfinite(ec) && isfinite(ep) &&
                ev <= VVS_TOL_CELLS && ec <= VVS_TOL_CELLS &&
                ep <= VVS_TOL_CELLS && euler == 0u &&
                (st->kind == VK_CELLS || (isfinite(eh) && eh <= VVS_TOL_CELLS));
        if (st->kind == VK_POWER) {
            snprintf(chk, chk_sz,
                     "rel_l2 V=%.2e Vc=%.2e sum_h=%.2e |sumV-Vol|=%.1e "
                     "euler_bad=%u",
                     ev, ec, eh, ep, euler);
        } else {
            snprintf(chk, chk_sz,
                     "rel_l2 V=%.2e Vc=%.2e |sumV-Vol|=%.1e euler_bad=%u", ev,
                     ec, ep, euler);
        }
        break;
    }
    case VK_CVT: {
        float *so = ours ? (float *)st->o_sites_out.contents : st->b_sites_b;
        const float *en = ours ? (const float *)st->o_energy.contents
                               : st->b_energy;
        if (corrupt) so[0] = NAN;
        const double es = vvs_rel_l2(so, r->sites, (size_t)n * 3u, 1u);
        const double ee = vvs_rel_l2(en, r->energy, st->iters + 1u, 1u);
        double rise = -INFINITY;
        for (uint32_t k = 0u; k < st->iters; k++) {
            rise = fmax(rise, (double)en[k + 1u] - en[k]);
        }
        *pass = isfinite(es) && isfinite(ee) && isfinite(rise) &&
                isfinite(en[0]) && en[0] > 0.0f && es <= VVS_TOL_CVT &&
                ee <= VVS_TOL_CVT && rise <= 1e-6 * en[0];
        snprintf(chk, chk_sz, "rel_l2 sites=%.2e E=%.2e max_rise/E0=%.1e", es,
                 ee, rise / en[0]);
        break;
    }
    case VK_SDOT: {
        float *psi = ours ? (float *)st->o_psi.contents : st->b_psi;
        const float *vol = ours ? (const float *)st->o_vol.contents : st->fo.vol;
        if (corrupt) psi[0] = NAN;
        const double ew = vvs_rel_l2(psi, r->psi, n, 1u);
        double mrel = 0.0, e2 = 0.0, m2 = 0.0, sum = 0.0, sabs = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            const double d = (double)vol[i] - st->dmass[i];
            mrel = fmax(mrel, fabs(d) / st->dmass[i]);
            e2 += d * d;
            m2 += st->dmass[i] * st->dmass[i];
            sum += psi[i];
            sabs += fabs(psi[i]);
        }
        const double el = sqrt(e2 / m2);
        const double gauge = sabs > 0.0 ? fabs(sum) / sabs : 0.0;
        *pass = isfinite(ew) && isfinite(mrel) && isfinite(el) &&
                isfinite(gauge) && ew <= VVS_TOL_SDOT_PSI &&
                mrel <= VVS_TOL_SDOT_MASS && el <= VVS_TOL_SDOT_L2 &&
                gauge <= 1e-5;
        snprintf(chk, chk_sz,
                 "rel_l2 psi=%.2e max|V-nu|/nu=%.2e |V-nu|/|nu|=%.2e "
                 "|sum psi|/sum|psi|=%.1e",
                 ew, mrel, el, gauge);
        break;
    }
    default: {
        // The other side's output stays intact for its own check, so the
        // corruption is applied as the values are read.
        const float *d = ours ? (const float *)st->o_dist.contents : st->b_dist;
        const uint32_t *ix = ours ? (const uint32_t *)st->o_index.contents
                                  : st->b_index;
        const float *od = ours ? st->b_dist : (const float *)st->o_dist.contents;
        const uint32_t *oi = ours ? st->b_index
                                  : (const uint32_t *)st->o_index.contents;
        uint32_t bad = 0u;
        for (uint32_t k = 0u; k < VVS_EDT_SAMPLES; k++) {
            const uint32_t v = r->index[VVS_EDT_SAMPLES + k];
            bad += vvs_bits(d, v, corrupt) != vvs_bits(r->dist, k, 0) ||
                   ix[v] != r->index[k];
        }
        const size_t N = (size_t)st->ep.dims[0] * st->ep.dims[1] * st->ep.dims[2];
        size_t diff = 0u;
        for (size_t v = 0u; v < N; v++) {
            diff += vvs_bits(d, v, corrupt) != vvs_bits(od, v, 0) ||
                    ix[v] != oi[v];
        }
        *pass = bad == 0u && diff == 0u;
        snprintf(chk, chk_sz,
                 "exact: %u/%u brute-force samples differ, %zu voxels differ "
                 "between the sides",
                 bad, VVS_EDT_SAMPLES, diff);
        break;
    }
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

static bm_status vvs_fail(vvs_state *st, vvs_ref *r, bm_status s,
                          char *message, size_t message_size, const char *what)
{
    if (what != NULL) snprintf(message, message_size, "%s", what);
    vvs_ref_free(r);
    vvs_release(st);
    return s;
}

bm_status vs_voronoi_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL || request->name == NULL) {
            return BM_ERR_ARG;
        }
        memset(pair, 0, sizeof *pair);
        vvs_kind kind;
        bm_voronoi_mode mode;
        int want_dims;
        const char *nm = request->name;
        if (strcmp(nm, "voronoi.hetero.cells3d.f32") == 0) {
            kind = VK_CELLS;
            mode = BM_VORONOI_HETERO;
            want_dims = 1;
        } else if (strcmp(nm, "voronoi.hetero.power3d.f32") == 0) {
            kind = VK_POWER;
            mode = BM_VORONOI_HETERO;
            want_dims = 1;
        } else if (strcmp(nm, "gpu.voronoi.cvt3d.f32") == 0) {
            kind = VK_CVT;
            mode = BM_VORONOI_GPU;
            want_dims = 2;
        } else if (strcmp(nm, "gpu.voronoi.sdot3d.f32") == 0) {
            kind = VK_SDOT;
            mode = BM_VORONOI_GPU;
            want_dims = 2;
        } else if (strcmp(nm, "voronoi.hetero.edt3d.f32") == 0) {
            kind = VK_EDT;
            mode = BM_VORONOI_HETERO;
            want_dims = 3;
        } else if (strcmp(nm, "gpu.voronoi.cells3d.f32") == 0) {
            kind = VK_CELLS;
            mode = BM_VORONOI_GPU;
            want_dims = 1;
        } else {
            snprintf(message, message_size, "unknown voronoi case %s", nm);
            return BM_ERR_ARG;
        }
        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dimension(s)", nm,
                     want_dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
                snprintf(message, message_size, "dimension %d out of range", i);
                return BM_ERR_ARG;
            }
        }
        uint32_t n = 0u, iters = 0u, nx = 0u, ny = 0u, nz = 0u;
        size_t ram = 0u;
        if (kind == VK_EDT) {
            nz = (uint32_t)request->dims[0];
            ny = (uint32_t)request->dims[1];
            nx = (uint32_t)request->dims[2];
            const uint64_t nv = (uint64_t)nx * ny * nz;
            if (nx > BM_VORONOI_EDT_MAX_DIM || ny > BM_VORONOI_EDT_MAX_DIM ||
                nz > BM_VORONOI_EDT_MAX_DIM || nv > BM_VORONOI_EDT_MAX_VOXELS) {
                snprintf(message, message_size,
                         "%s: each side at most %u and at most %u voxels", nm,
                         BM_VORONOI_EDT_MAX_DIM, BM_VORONOI_EDT_MAX_VOXELS);
                return BM_ERR_RANGE;
            }
            ram = (size_t)nv * (2u + 4u * 4u + 8u);
        } else {
            n = (uint32_t)request->dims[0];
            iters = want_dims > 1 ? (uint32_t)request->dims[1] : 0u;
            if (n > BM_VORONOI_MAX_SITES ||
                (kind == VK_CVT && iters > BM_VORONOI_MAX_ITERS) ||
                (kind == VK_SDOT && iters > BM_VORONOI_MAX_NEWTON)) {
                snprintf(message, message_size, "%s: size out of range", nm);
                return BM_ERR_RANGE;
            }
            const size_t per = 4u * (3u + 3u + 4u + 4u + 4u) +
                               8u * (3u + 3u + 4u) +
                               (kind == VK_POWER || kind == VK_SDOT
                                    ? 3u * 12u * VVS_NBR
                                    : 0u);
            ram = (size_t)n * per;
        }
        if (ram > VVS_MAX_RAM_BYTES) {
            snprintf(message, message_size,
                     "%s needs about %.1f GiB, over the %.0f GiB cap", nm,
                     (double)ram / (double)(1ull << 30),
                     (double)VVS_MAX_RAM_BYTES / (double)(1ull << 30));
            return BM_ERR_RANGE;
        }
        bm_status ms = vvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;
        vvs_state *st = (vvs_state *)calloc(1u, sizeof *st);
        vvs_ref ref;
        memset(&ref, 0, sizeof ref);
        if (st == NULL) return BM_ERR_MEMORY;
        st->kind = kind;
        st->mode = mode;
        st->n = n;
        st->iters = kind == VK_CVT ? iters : 0u;
        st->newton = kind == VK_SDOT ? iters : 0u;
        st->L[0] = st->L[1] = st->L[2] = 1.0f;
        char cmsg[256] = {0};
        ms = bm_gpu_voronoi_create((__bridge void *)g_vvs_dev,
                                   (__bridge void *)g_vvs_q, mode, &st->eng,
                                   cmsg, sizeof cmsg);
        if (ms != BM_OK) {
            return vvs_fail(st, &ref, ms, message, message_size, cmsg);
        }
        uint64_t seed = VVS_SEED;
        if (kind == VK_EDT) {
            const size_t N = (size_t)nx * ny * nz;
            st->ep = (bm_voronoi_edt_params){{nx, ny, nz}, {0.8f, 1.0f, 1.25f},
                                             VVS_THREADS, 0u};
            st->mask = (uint8_t *)calloc(N, 1u);
            st->b_dist = (float *)calloc(N, sizeof(float));
            st->b_index = (uint32_t *)calloc(N, sizeof(uint32_t));
            st->edt.fx = (int32_t *)calloc(N, sizeof(int32_t));
            st->edt.fy = (int32_t *)calloc(N, sizeof(int32_t));
            st->edt.lines = (vvs_line *)calloc(VVS_THREADS, sizeof(vvs_line));
            st->o_mask = vvs_buf(N);
            st->o_dist = vvs_buf(N * 4u);
            st->o_index = vvs_buf(N * 4u);
            if (!st->mask || !st->b_dist || !st->b_index || !st->edt.fx ||
                !st->edt.fy || !st->edt.lines || st->o_mask == nil ||
                st->o_dist == nil || st->o_index == nil) {
                return vvs_fail(st, &ref, BM_ERR_MEMORY, message,
                                message_size, "out of memory");
            }
            for (size_t v = 0u; v < N; v++) {
                st->mask[v] = vvs_u01(&seed) < VVS_EDT_DENSITY ? 1u : 0u;
            }
            st->mask[N / 2u] = 1u;
            memcpy(st->o_mask.contents, st->mask, N);
            st->edt.nx = nx;
            st->edt.ny = ny;
            st->edt.nz = nz;
            st->edt.mask = st->mask;
            st->edt.dist = st->b_dist;
            st->edt.index = st->b_index;
            if (bm_voronoi_edt_metric(&st->ep, st->edt.W, &st->edt.e) != BM_OK) {
                return vvs_fail(st, &ref, BM_ERR_RANGE, message, message_size,
                                "metric");
            }
        } else {
            st->sites = (float *)malloc((size_t)n * 12u);
            st->dsites = (double *)malloc((size_t)n * 3u * sizeof(double));
            if (st->sites == NULL || st->dsites == NULL) {
                return vvs_fail(st, &ref, BM_ERR_MEMORY, message,
                                message_size, "out of memory");
            }
            for (size_t k = 0u; k < (size_t)n * 3u; k++) {
                float v = (float)vvs_u01(&seed);
                if (v >= 1.0f) v = 0.0f;
                st->sites[k] = v;
                st->dsites[k] = v;
            }
            const double h2 = pow(1.0 / n, 2.0 / 3.0);
            if (kind == VK_POWER) {
                st->wts = (float *)malloc((size_t)n * 4u);
                st->dwts = (double *)malloc((size_t)n * sizeof(double));
                if (st->wts == NULL || st->dwts == NULL) {
                    return vvs_fail(st, &ref, BM_ERR_MEMORY, message,
                                    message_size, "out of memory");
                }
                for (uint32_t i = 0u; i < n; i++) {
                    st->wts[i] = (float)((vvs_u01(&seed) - 0.5) * 0.8 * h2);
                    st->dwts[i] = st->wts[i];
                }
            }
            if (kind == VK_SDOT) {
                st->mass = (float *)malloc((size_t)n * 4u);
                st->dmass = (double *)malloc((size_t)n * sizeof(double));
                if (st->mass == NULL || st->dmass == NULL) {
                    return vvs_fail(st, &ref, BM_ERR_MEMORY, message,
                                    message_size, "out of memory");
                }
                double sum = 0.0;
                for (uint32_t i = 0u; i < n; i++) {
                    const double x = st->sites[3u * i] - 0.5,
                                 y = st->sites[3u * i + 1u] - 0.5;
                    st->dmass[i] = (1.0 + 1.5 * exp(-6.0 * (x * x + y * y))) *
                                   (0.9 + 0.2 * vvs_u01(&seed));
                    sum += st->dmass[i];
                }
                for (uint32_t i = 0u; i < n; i++) {
                    st->mass[i] = (float)(st->dmass[i] / sum);
                    st->dmass[i] = st->mass[i];
                }
            }
            const uint32_t mx = kind == VK_POWER || kind == VK_SDOT ? VVS_NBR
                                                                    : 0u;
            st->fcells = (vvs_f_cell *)calloc(VVS_THREADS, sizeof(vvs_f_cell));
            if (!vvs_grid_alloc(&st->grid, n, st->L) || st->fcells == NULL ||
                !vvs_f_out_alloc(&st->fo, n, mx) ||
                (kind == VK_SDOT && (!vvs_f_out_alloc(&st->fo2, n, mx) ||
                                     !vvs_f_sd_alloc(&st->fsd, n)))) {
                return vvs_fail(st, &ref, BM_ERR_MEMORY, message,
                                message_size, "out of memory");
            }
            st->o_sites = vvs_buf((size_t)n * 12u);
            if (st->o_sites == nil) {
                return vvs_fail(st, &ref, BM_ERR_MEMORY, message,
                                message_size, "out of memory");
            }
            memcpy(st->o_sites.contents, st->sites, (size_t)n * 12u);
            if (kind == VK_CELLS || kind == VK_POWER) {
                st->cp = (bm_voronoi_params){{1.0f, 1.0f, 1.0f}, 0u, mx, 0u};
                static const size_t per[8] = {4u, 12u, 4u, 4u, 16u, 4u, 4u, 4u};
                for (int k = 0; k < 8; k++) {
                    if (k >= 5 && mx == 0u) continue;
                    st->o_out[k] = vvs_buf((size_t)n * per[k] *
                                           (k >= 5 ? mx : 1u));
                    if (st->o_out[k] == nil) {
                        return vvs_fail(st, &ref, BM_ERR_MEMORY, message,
                                        message_size, "out of memory");
                    }
                }
                if (kind == VK_POWER) {
                    st->o_wts = vvs_buf((size_t)n * 4u);
                    if (st->o_wts == nil) {
                        return vvs_fail(st, &ref, BM_ERR_MEMORY, message,
                                        message_size, "out of memory");
                    }
                    memcpy(st->o_wts.contents, st->wts, (size_t)n * 4u);
                }
            } else if (kind == VK_CVT) {
                st->vp = (bm_voronoi_cvt_params){{1.0f, 1.0f, 1.0f}, 0u,
                                                 iters, 1.0f, 0u};
                st->o_sites_out = vvs_buf((size_t)n * 12u);
                st->o_vol = vvs_buf((size_t)n * 4u);
                st->o_energy = vvs_buf((iters + 1u) * 4u);
                st->o_sum = vvs_buf(BM_VORONOI_SUMMARY_WORDS * 4u);
                st->b_sites_b = (float *)malloc((size_t)n * 12u);
                st->b_energy = (float *)malloc((iters + 1u) * 4u);
                if (st->o_sites_out == nil || st->o_vol == nil ||
                    st->o_energy == nil || st->o_sum == nil ||
                    !st->b_sites_b || !st->b_energy) {
                    return vvs_fail(st, &ref, BM_ERR_MEMORY, message,
                                    message_size, "out of memory");
                }
            } else {
                st->sp = (bm_voronoi_sdot_params){{1.0f, 1.0f, 1.0f}, 0u,
                                                  iters, VVS_MAX_CG, 0.0f,
                                                  VVS_CG_TOL, 0u};
                st->o_mass = vvs_buf((size_t)n * 4u);
                st->o_w0 = vvs_buf((size_t)n * 4u);
                st->o_psi = vvs_buf((size_t)n * 4u);
                st->o_vol = vvs_buf((size_t)n * 4u);
                st->o_sum = vvs_buf(BM_VORONOI_SUMMARY_WORDS * 4u);
                st->b_psi = (float *)calloc(n, sizeof(float));
                st->b_wt = (float *)calloc(n, sizeof(float));
                const size_t nnz = (size_t)n * (VVS_NBR + 1u);
                st->acc_cols = (long *)calloc(n + 1u, sizeof(long));
                st->acc_rows = (int *)calloc(nnz, sizeof(int));
                st->acc_vals = (float *)calloc(nnz, sizeof(float));
                if (st->o_mass == nil || st->o_w0 == nil || st->o_psi == nil ||
                    st->o_vol == nil || st->o_sum == nil || !st->b_psi ||
                    !st->b_wt || !st->acc_cols || !st->acc_rows ||
                    !st->acc_vals) {
                    return vvs_fail(st, &ref, BM_ERR_MEMORY, message,
                                    message_size, "out of memory");
                }
                memcpy(st->o_mass.contents, st->mass, (size_t)n * 4u);
            }
        }

        // The reference, then ours once, every output checked.
        if (!vvs_reference(st, &ref)) {
            return vvs_fail(st, &ref, BM_ERR_MEMORY, message, message_size,
                            "the reference failed");
        }
        ms = vvs_run_ours(st, 1);
        if (ms != BM_OK) {
            char what[96];
            snprintf(what, sizeof what, "ours execution failed (%d)", (int)ms);
            return vvs_fail(st, &ref, ms, message, message_size, what);
        }
        if (kind == VK_EDT) {
            // The base runs first so both sides' checks see each other.
            vvs_edt_run(&st->edt);
        }
        vvs_verify(st, &ref, VS_OURS, request->corrupt == VS_OURS,
                   &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                   sizeof pair->check[VS_OURS]);

        vvs_cand cands[2];
        int ncands = 0;
        cands[ncands++] = VC_GCD;
        if (kind == VK_SDOT) cands[ncands++] = VC_GCD_ACCEL;
        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < ncands; ci++) {
            const vvs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            const bm_status bs = vvs_run_base(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                vvs_verify(st, &ref, VS_BASE, request->corrupt == VS_BASE,
                           &c_pass, c_chk, sizeof c_chk);
            }
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    const uint64_t w0 = bm_cpu_now_ns();
                    int w_runs = 0;
                    while (w_runs < 1 ||
                           (bm_cpu_now_ns() - w0 < VVS_TRIAL_WARM_NS &&
                            w_runs < 3)) {
                        if (vvs_run_base(st, c) != BM_OK) break;
                        w_runs++;
                    }
                    double samples[VVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < VVS_TRIAL_SAMPLES; r++) {
                        const uint64_t t0 = bm_cpu_now_ns();
                        if (vvs_run_base(st, c) != BM_OK) {
                            ok_s = 0;
                            break;
                        }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, VVS_TRIAL_SAMPLES, sizeof(double),
                              vvs_cmp_double);
                        med_ns = samples[VVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            const char *cname = vvs_cand_name(st, c);
            if (tpos + 1u < sizeof pair->trials) {
                const size_t rem = sizeof pair->trials - tpos;
                const int nwr = snprintf(pair->trials + tpos, rem, "%s%s=%.4g",
                                         tpos > 0u ? " " : "", cname, med_ns);
                if (nwr > 0) {
                    tpos = (size_t)nwr < rem ? tpos + (size_t)nwr
                                             : sizeof pair->trials - 1u;
                }
            }
            const double sh = isfinite(med_ns) ? vvs_shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best_idx < 0) {
                best_shown = sh;
                best_idx = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }
        vvs_ref_free(&ref);
        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            vvs_release(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 vvs_cand_name(st, st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s",
                 best_chk);

        // Ideal work: one pass over inputs and outputs, and about 40 clipped
        // candidate planes of a 15-face cell per site and pass.
        const double dn = (double)n, clip = 40.0 * 15.0 * 5.0 * 8.0;
        switch (kind) {
        case VK_CELLS:
            pair->bytes = dn * (12.0 + 40.0);
            pair->flops = dn * clip;
            break;
        case VK_POWER:
            pair->bytes = dn * (16.0 + 40.0 + 12.0 * VVS_NBR);
            pair->flops = dn * clip;
            break;
        case VK_CVT:
            pair->bytes = (iters + 1.0) * dn * (12.0 + 20.0);
            pair->flops = (iters + 1.0) * dn * clip;
            break;
        case VK_SDOT:
            pair->bytes = 3.0 * iters * dn * (16.0 + 8.0 * 16.0);
            pair->flops = 3.0 * iters * dn * clip;
            break;
        default: {
            const double nv = (double)nx * ny * nz;
            pair->bytes = nv * (1.0 + 8.0);
            pair->flops = nv * 3.0 * 12.0;
            break;
        }
        }
        pair->calls = 1u;
        pair->state = st;
        pair->sample = vvs_sample;
        pair->release = vvs_release;
        return BM_OK;
    }
}

#else // VVS_KERNEL_PASS

// One cell as faces, each a polygon counterclockwise seen from outside,
// around the site at the origin. A clip's new face is chained from the
// pieces of the cutting line in the faces it crosses: each crossing point
// carries the edge it lies on as its key, so the chain never depends on two
// faces rounding a point alike.
// A site that may cut the cell: the offset q from the site (through the
// periodic image), the plane n . x <= d with n = q, and the plane's distance
// from the site, by which a batch is sorted.
typedef struct VVS_FN(cand) {
    VT q[3];
    VT q2, d, key;
    uint32_t j;
} VVS_FN(cand);

typedef struct VVS_FN(cell) {
    int nf;
    int nv[VVS_MAXF];
    int32_t id[VVS_MAXF];
    VT qd[VVS_MAXF];
    VT v[VVS_MAXF][VVS_MAXV][3];
    VT tmp[VVS_MAXV][3];
    VT cs[VVS_MAXF][3];
    VT csk[VVS_MAXF][6], cek[VVS_MAXF][6];
    unsigned char used[VVS_MAXF];
    VT r2;
    int nc;
    VVS_FN(cand) cand[VVS_CAND];
} VVS_FN(cell);

typedef struct VVS_FN(out) {
    uint32_t n, mx;
    VT *vol, *cen, *area, *mom;
    uint32_t *deg;
    uint32_t *nbr;
    VT *hess;
} VVS_FN(out);

static int VVS_FN(out_alloc)(VVS_FN(out) *o, uint32_t n, uint32_t mx)
{
    o->n = n;
    o->mx = mx;
    o->vol = (VT *)calloc(n, sizeof(VT));
    o->cen = (VT *)calloc((size_t)n * 3u, sizeof(VT));
    o->area = (VT *)calloc(n, sizeof(VT));
    o->mom = (VT *)calloc(n, sizeof(VT));
    o->deg = (uint32_t *)calloc(n, sizeof(uint32_t));
    o->nbr = mx ? (uint32_t *)calloc((size_t)n * mx, sizeof(uint32_t)) : NULL;
    o->hess = mx ? (VT *)calloc((size_t)n * mx, sizeof(VT)) : NULL;
    return o->vol && o->cen && o->area && o->mom && o->deg &&
           (mx == 0u || (o->nbr && o->hess));
}

static void VVS_FN(out_free)(VVS_FN(out) *o)
{
    free(o->vol);
    free(o->cen);
    free(o->area);
    free(o->mom);
    free(o->deg);
    free(o->nbr);
    free(o->hess);
    memset(o, 0, sizeof *o);
}

typedef struct VVS_FN(ctx) {
    uint32_t n;
    const VT *s, *w;
    VT L[3];
    int periodic;
    VT wmax;
    vvs_grid *G;
    VVS_FN(cell) *cells;
} VVS_FN(ctx);

static void VVS_FN(ctx_init)(VVS_FN(ctx) *X, uint32_t n, const VT *s,
                             const VT *w, const float L[3], int periodic,
                             vvs_grid *G, VVS_FN(cell) *cells)
{
    X->n = n;
    X->s = s;
    X->w = w;
    for (int a = 0; a < 3; a++) X->L[a] = (VT)L[a];
    X->periodic = periodic;
    X->G = G;
    X->cells = cells;
    VT m = 0;
    if (w != NULL) {
        m = w[0];
        for (uint32_t i = 1u; i < n; i++) m = w[i] > m ? w[i] : m;
    }
    X->wmax = m;
}

static void VVS_FN(grid_build)(vvs_grid *G, uint32_t n, const VT *s)
{
    memset(G->count, 0, (size_t)G->ncell * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t cx = vvs_cell_coord(G, 0, (double)s[3u * i]);
        const uint32_t cy = vvs_cell_coord(G, 1, (double)s[3u * i + 1u]);
        const uint32_t cz = vvs_cell_coord(G, 2, (double)s[3u * i + 2u]);
        const uint32_t c = (cz * G->g[1] + cy) * G->g[0] + cx;
        G->cell[i] = c;
        G->count[c]++;
    }
    uint32_t acc = 0u;
    for (uint32_t c = 0u; c < G->ncell; c++) {
        G->start[c] = acc;
        acc += G->count[c];
        G->count[c] = G->start[c];
    }
    G->start[G->ncell] = acc;
    for (uint32_t i = 0u; i < n; i++) G->order[G->count[G->cell[i]]++] = i;
}

static void VVS_FN(init)(VVS_FN(cell) *c, const VT lo[3], const VT hi[3])
{
    static const int ax[3][2] = {{1, 2}, {2, 0}, {0, 1}};
    c->nf = 6;
    for (int k = 0; k < 6; k++) {
        const int a = k >> 1, pos = k & 1;
        const int u = ax[a][pos ? 0 : 1], w = ax[a][pos ? 1 : 0];
        const VT cu[4] = {lo[u], hi[u], hi[u], lo[u]};
        const VT cw[4] = {lo[w], lo[w], hi[w], hi[w]};
        c->nv[k] = 4;
        c->id[k] = -1;
        c->qd[k] = 0;
        for (int q = 0; q < 4; q++) {
            c->v[k][q][a] = pos ? hi[a] : lo[a];
            c->v[k][q][u] = cu[q];
            c->v[k][q][w] = cw[q];
        }
    }
    VT r2 = 0;
    for (int a = 0; a < 3; a++) {
        const VT m = -lo[a] > hi[a] ? -lo[a] : hi[a];
        r2 += m * m;
    }
    c->r2 = r2;
}

static void VVS_FN(radius)(VVS_FN(cell) *c)
{
    VT r2 = 0;
    for (int f = 0; f < c->nf; f++) {
        for (int q = 0; q < c->nv[f]; q++) {
            const VT *v = c->v[f][q];
            const VT t = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            r2 = t > r2 ? t : r2;
        }
    }
    c->r2 = r2;
}

// The point where the plane cuts the edge a-b, computed from the endpoints
// in a fixed order, and the edge's key.
static inline void VVS_FN(cross)(const VT *a, const VT *b, const VT n[3], VT d,
                                 VT *x, VT *key)
{
    const int swap = memcmp(a, b, 3u * sizeof(VT)) > 0;
    const VT *p = swap ? b : a, *q = swap ? a : b;
    const VT sp = n[0] * p[0] + n[1] * p[1] + n[2] * p[2] - d;
    const VT sq = n[0] * q[0] + n[1] * q[1] + n[2] * q[2] - d;
    const VT t = sp / (sp - sq);
    for (int k = 0; k < 3; k++) {
        x[k] = p[k] + t * (q[k] - p[k]);
        key[k] = p[k];
        key[3 + k] = q[k];
    }
}

// Clips by n . x <= d. Returns 0 when the plane misses, 1 when it cut, -1
// when the cell outgrows its arrays.
static int VVS_FN(clip)(VVS_FN(cell) *c, const VT n[3], VT d, int32_t id,
                        VT qd)
{
    int any = 0;
    for (int f = 0; f < c->nf && !any; f++) {
        for (int q = 0; q < c->nv[f]; q++) {
            const VT *v = c->v[f][q];
            if (n[0] * v[0] + n[1] * v[1] + n[2] * v[2] > d) {
                any = 1;
                break;
            }
        }
    }
    if (!any) return 0;
    int m = 0, ncap = 0;
    for (int f = 0; f < c->nf; f++) {
        const int nv = c->nv[f];
        VT s[VVS_MAXV];
        int nin = 0;
        for (int q = 0; q < nv; q++) {
            const VT *v = c->v[f][q];
            s[q] = n[0] * v[0] + n[1] * v[1] + n[2] * v[2] - d;
            nin += s[q] <= 0;
        }
        if (nin == 0) continue;
        if (nin == nv) {
            if (m != f) {
                c->nv[m] = nv;
                c->id[m] = c->id[f];
                c->qd[m] = c->qd[f];
                memcpy(c->v[m], c->v[f], (size_t)nv * sizeof c->v[0][0]);
            }
            m++;
            continue;
        }
        // Each run of outside vertices is a gap: the face leaves the kept
        // side at an exit and comes back at the next entry, and the new face
        // runs the other way, entry to exit.
        VT ex[VVS_MAXV][3], exk[VVS_MAXV][6], en[VVS_MAXV][3], enk[VVS_MAXV][6];
        int k = 0, ne = 0, ns = 0;
        for (int q = 0; q < nv; q++) {
            const int qb = q + 1 == nv ? 0 : q + 1;
            if (s[q] <= 0) {
                if (k >= VVS_MAXV) return -1;
                memcpy(c->tmp[k++], c->v[f][q], sizeof c->tmp[0]);
            }
            if ((s[q] <= 0) != (s[qb] <= 0)) {
                if (k >= VVS_MAXV) return -1;
                if (s[q] <= 0) {
                    VVS_FN(cross)(c->v[f][q], c->v[f][qb], n, d, ex[ne],
                                  exk[ne]);
                    memcpy(c->tmp[k++], ex[ne++], sizeof c->tmp[0]);
                } else {
                    VVS_FN(cross)(c->v[f][q], c->v[f][qb], n, d, en[ns],
                                  enk[ns]);
                    memcpy(c->tmp[k++], en[ns++], sizeof c->tmp[0]);
                }
            }
        }
        if (ne != ns || ncap + ne > VVS_MAXF) return -1;
        const int shift = s[0] <= 0 ? 0 : 1;
        for (int g = 0; g < ne; g++) {
            const int e = (g + shift) % ne;
            memcpy(c->cs[ncap], en[e], sizeof c->cs[0]);
            memcpy(c->csk[ncap], enk[e], sizeof c->csk[0]);
            memcpy(c->cek[ncap], exk[g], sizeof c->cek[0]);
            ncap++;
        }
        c->nv[m] = k;
        c->id[m] = c->id[f];
        c->qd[m] = c->qd[f];
        memcpy(c->v[m], c->tmp, (size_t)k * sizeof c->tmp[0]);
        m++;
    }
    c->nf = m;
    if (m == 0 || ncap == 0) return 1;
    // Every crossing point starts one piece and ends another, so the pieces
    // close into loops; each loop of three or more points is a face.
    memset(c->used, 0, (size_t)ncap);
    for (int st = 0; st < ncap; st++) {
        if (c->used[st]) continue;
        if (c->nf >= VVS_MAXF) return -1;
        const int f = c->nf;
        int k = 0, cur = st;
        for (;;) {
            if (k >= VVS_MAXV) return -1;
            c->used[cur] = 1u;
            memcpy(c->v[f][k++], c->cs[cur], sizeof c->cs[0]);
            int nxt = -1;
            for (int j = 0; j < ncap; j++) {
                if ((j == st || !c->used[j]) &&
                    memcmp(c->csk[j], c->cek[cur], sizeof c->csk[0]) == 0) {
                    nxt = j;
                    break;
                }
            }
            if (nxt < 0) return -1;
            if (nxt == st) break;
            cur = nxt;
        }
        if (k >= 3) {
            c->nv[f] = k;
            c->id[f] = id;
            c->qd[f] = qd;
            c->nf = f + 1;
        }
    }
    return 1;
}

// Clips by the gathered candidates, nearest plane first. Returns 1 when the
// cell is done (empty), -1 on a failure, else 0.
static int VVS_FN(flush)(VVS_FN(cell) *c)
{
    for (int a = 1; a < c->nc; a++) {
        const VVS_FN(cand) e = c->cand[a];
        int b = a;
        while (b > 0 && c->cand[b - 1].key > e.key) {
            c->cand[b] = c->cand[b - 1];
            b--;
        }
        c->cand[b] = e;
    }
    for (int k = 0; k < c->nc; k++) {
        const VVS_FN(cand) *e = &c->cand[k];
        if (e->d > 0 && e->d * e->d >= e->q2 * c->r2) continue;
        const int cut = VVS_FN(clip)(c, e->q, e->d, (int32_t)e->j,
                                     VVS_SQRT(e->q2));
        if (cut < 0) return -1;
        if (c->nf == 0) return 1;
        if (cut) VVS_FN(radius)(c);
    }
    c->nc = 0;
    return 0;
}

// Gathers the sites of the grid cells at Chebyshev distance r from ci.
// Returns 1 when a coincident site takes the whole cell, -1 on a failure,
// else 0.
static int VVS_FN(gather)(const VVS_FN(ctx) *X, uint32_t i, const int64_t ci[3],
                          int64_t r, VVS_FN(cell) *c)
{
    const vvs_grid *G = X->G;
    const VT *p = X->s + 3u * i;
    const VT wi = X->w != NULL ? X->w[i] : 0;
    for (int64_t dz = -r; dz <= r; dz++) {
        for (int64_t dy = -r; dy <= r; dy++) {
            const int edge = dz == -r || dz == r || dy == -r || dy == r;
            const int64_t step = edge || r == 0 ? 1 : 2 * r;
            for (int64_t dx = -r; dx <= r; dx += step) {
                const int64_t dd[3] = {dx, dy, dz};
                int64_t cc[3];
                VT sh[3];
                int out = 0;
                for (int a = 0; a < 3; a++) {
                    const int64_t g = G->g[a];
                    int64_t v = ci[a] + dd[a];
                    sh[a] = 0;
                    if (X->periodic) {
                        const int64_t w = v >= 0 ? v / g : -((-v + g - 1) / g);
                        sh[a] = (VT)w * X->L[a];
                        v -= w * g;
                    } else if (v < 0 || v >= g) {
                        out = 1;
                    }
                    cc[a] = v;
                }
                if (out) continue;
                const uint32_t cell =
                    (uint32_t)((cc[2] * G->g[1] + cc[1]) * G->g[0] + cc[0]);
                for (uint32_t k = G->start[cell]; k < G->start[cell + 1u]; k++) {
                    const uint32_t j = G->order[k];
                    const VT q[3] = {X->s[3u * j] + sh[0] - p[0],
                                     X->s[3u * j + 1u] + sh[1] - p[1],
                                     X->s[3u * j + 2u] + sh[2] - p[2]};
                    const VT q2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
                    const VT wj = X->w != NULL ? X->w[j] : 0;
                    if (q2 == 0) {
                        if (j != i && (wj > wi || (wj == wi && j < i))) {
                            c->nf = 0;
                            return 1;
                        }
                        continue;
                    }
                    // The cell only shrinks, so a plane beyond its radius
                    // now never cuts it and need not be sorted.
                    const VT d = (q2 + wi - wj) / 2;
                    if (d > 0 && d * d >= q2 * c->r2) continue;
                    if (c->nc == VVS_CAND) {
                        const int fr = VVS_FN(flush)(c);
                        if (fr != 0) return fr;
                    }
                    VVS_FN(cand) *e = &c->cand[c->nc++];
                    memcpy(e->q, q, sizeof q);
                    e->q2 = q2;
                    e->d = d;
                    e->key = d / VVS_SQRT(q2);
                    e->j = j;
                }
            }
        }
    }
    return 0;
}

// The cell of site i: rings 0 and 1 as the first batch, then one batch per
// ring, each clipped nearest plane first, until no further site can reach
// the cell. Returns 0, or -1 on a failure.
static int VVS_FN(build)(const VVS_FN(ctx) *X, uint32_t i, VVS_FN(cell) *c)
{
    const vvs_grid *G = X->G;
    const VT *p = X->s + 3u * i;
    const VT wi = X->w != NULL ? X->w[i] : 0;
    VT lo[3], hi[3];
    for (int a = 0; a < 3; a++) {
        lo[a] = X->periodic ? -X->L[a] / 2 : -p[a];
        hi[a] = X->periodic ? X->L[a] / 2 : X->L[a] - p[a];
    }
    VVS_FN(init)(c, lo, hi);
    c->nc = 0;
    int64_t ci[3];
    for (int a = 0; a < 3; a++) ci[a] = vvs_cell_coord(G, a, (double)p[a]);
    for (int64_t r = 0;; r++) {
        int fr = VVS_FN(gather)(X, i, ci, r, c);
        if (fr == 0 && r == 0) {
            r = 1;
            fr = VVS_FN(gather)(X, i, ci, r, c);
        }
        if (fr == 0) fr = VVS_FN(flush)(c);
        if (fr != 0) return fr < 0 ? -1 : 0;
        // Distance from p to anything outside the block within r of its
        // cell; done when no further site can reach the cell.
        VT m = (VT)INFINITY;
        for (int a = 0; a < 3; a++) {
            const VT slack = (VT)(1e-5 * G->h[a]);
            const int64_t lo_c = ci[a] - r, hi_c = ci[a] + r + 1;
            if (X->periodic || lo_c > 0) {
                const VT dd = p[a] - (VT)((double)lo_c * G->h[a]) - slack;
                m = dd < m ? dd : m;
            }
            if (X->periodic || hi_c < (int64_t)G->g[a]) {
                const VT dd = (VT)((double)hi_c * G->h[a]) - p[a] - slack;
                m = dd < m ? dd : m;
            }
        }
        if (!(m < (VT)INFINITY)) return 0;
        if (m < 0) m = 0;
        const VT R = VVS_SQRT(c->r2) * (VT)1.000001;
        if (m >= R && m * (m - 2 * R) + wi - X->wmax >= 0) return 0;
        if (r > 4096) return -1;
    }
}

// Volume, centroid (relative to the site), area, moment and the neighbour
// faces' h_ij of a built cell.
static void VVS_FN(measure)(const VVS_FN(cell) *c, VT *vol, VT cen[3],
                            VT *area, VT *mom, uint32_t *nbr, VT *hess,
                            uint32_t mx, uint32_t *deg, int *over)
{
    double v = 0.0, cx = 0.0, cy = 0.0, cz = 0.0, ar = 0.0, mo = 0.0;
    uint32_t nn = 0u;
    for (int f = 0; f < c->nf; f++) {
        const VT *a = c->v[f][0];
        double fa = 0.0;
        for (int q = 1; q + 1 < c->nv[f]; q++) {
            const VT *b = c->v[f][q], *e = c->v[f][q + 1];
            const double u[3] = {(double)b[0] - a[0], (double)b[1] - a[1],
                                 (double)b[2] - a[2]};
            const double w[3] = {(double)e[0] - a[0], (double)e[1] - a[1],
                                 (double)e[2] - a[2]};
            const double x[3] = {u[1] * w[2] - u[2] * w[1],
                                 u[2] * w[0] - u[0] * w[2],
                                 u[0] * w[1] - u[1] * w[0]};
            fa += 0.5 * sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
            const double t = ((double)a[0] * ((double)b[1] * e[2] - (double)b[2] * e[1]) -
                              (double)a[1] * ((double)b[0] * e[2] - (double)b[2] * e[0]) +
                              (double)a[2] * ((double)b[0] * e[1] - (double)b[1] * e[0])) /
                             6.0;
            v += t;
            cx += t * ((double)a[0] + b[0] + e[0]) / 4.0;
            cy += t * ((double)a[1] + b[1] + e[1]) / 4.0;
            cz += t * ((double)a[2] + b[2] + e[2]) / 4.0;
            const double s0 = (double)a[0] + b[0] + e[0],
                         s1 = (double)a[1] + b[1] + e[1],
                         s2 = (double)a[2] + b[2] + e[2];
            mo += t / 20.0 *
                  ((double)a[0] * a[0] + (double)a[1] * a[1] + (double)a[2] * a[2] +
                   (double)b[0] * b[0] + (double)b[1] * b[1] + (double)b[2] * b[2] +
                   (double)e[0] * e[0] + (double)e[1] * e[1] + (double)e[2] * e[2] +
                   s0 * s0 + s1 * s1 + s2 * s2);
        }
        ar += fa;
        if (mx > 0u && c->id[f] >= 0) {
            if (nn < mx) {
                nbr[nn] = (uint32_t)c->id[f];
                hess[nn] = (VT)(fa / (2.0 * (double)c->qd[f]));
                nn++;
            } else {
                *over = 1;
            }
        }
    }
    *vol = (VT)v;
    cen[0] = (VT)(v > 0.0 ? cx / v : 0.0);
    cen[1] = (VT)(v > 0.0 ? cy / v : 0.0);
    cen[2] = (VT)(v > 0.0 ? cz / v : 0.0);
    *area = (VT)ar;
    *mom = (VT)mo;
    if (deg != NULL) *deg = nn;
}

typedef struct VVS_FN(job) {
    const VVS_FN(ctx) *X;
    VVS_FN(out) *o;
    _Atomic uint32_t next;
    _Atomic int fail;
} VVS_FN(job);

// Every cell on VVS_THREADS GCD workers, sites handed out in blocks.
// Centroids are absolute (periodic: wrapped). Returns nonzero on a failure.
static int VVS_FN(run)(const VVS_FN(ctx) *X, VVS_FN(out) *o)
{
    VVS_FN(job) J;
    J.X = X;
    J.o = o;
    atomic_init(&J.next, 0u);
    atomic_init(&J.fail, 0);
    VVS_FN(job) *jp = &J;
    dispatch_apply(VVS_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t t) {
                       VVS_FN(cell) *c = &jp->X->cells[t];
                       const uint32_t n = jp->X->n, mx = jp->o->mx;
                       for (;;) {
                           const uint32_t i0 = atomic_fetch_add(&jp->next, VVS_BLOCK);
                           if (i0 >= n) break;
                           const uint32_t i1 = i0 + VVS_BLOCK < n ? i0 + VVS_BLOCK : n;
                           for (uint32_t i = i0; i < i1; i++) {
                               int over = 0;
                               if (VVS_FN(build)(jp->X, i, c) != 0) {
                                   atomic_store(&jp->fail, 1);
                                   c->nf = 0;
                               }
                               VT rel[3];
                               VVS_FN(measure)(c, &jp->o->vol[i], rel, &jp->o->area[i],
                                               &jp->o->mom[i],
                                               mx ? jp->o->nbr + (size_t)i * mx : NULL,
                                               mx ? jp->o->hess + (size_t)i * mx : NULL,
                                               mx, &jp->o->deg[i], &over);
                               if (over) atomic_store(&jp->fail, 1);
                               for (int a = 0; a < 3; a++) {
                                   VT v = jp->X->s[3u * i + (uint32_t)a] + rel[a];
                                   if (jp->X->periodic) {
                                       const VT L = jp->X->L[a];
                                       v -= L * (VT)floor((double)(v / L));
                                       if (v >= L) v = 0;
                                   }
                                   jp->o->cen[3u * i + (uint32_t)a] = v;
                               }
                               // cen holds the absolute centroid; mom the
                               // second moment about the site.
                           }
                       }
                   });
    return atomic_load(&J.fail);
}

// iters Lloyd steps from s0: the sites end in out, the energies in
// energy [iters + 1] and the last cells in o. Returns nonzero on a failure.
static int VVS_FN(cvt)(uint32_t n, const VT *s0, VT *out, VT *energy,
                       const float L[3], int periodic, uint32_t iters,
                       VT omega, vvs_grid *G, VVS_FN(cell) *cells,
                       VVS_FN(out) *o)
{
    memcpy(out, s0, (size_t)n * 3u * sizeof(VT));
    for (uint32_t k = 0u; k <= iters; k++) {
        VVS_FN(ctx) X;
        VVS_FN(ctx_init)(&X, n, out, NULL, L, periodic, G, cells);
        VVS_FN(grid_build)(G, n, out);
        if (VVS_FN(run)(&X, o) != 0) return 1;
        double e = 0.0;
        for (uint32_t i = 0u; i < n; i++) e += (double)o->mom[i];
        energy[k] = (VT)e;
        if (k == iters) break;
        for (uint32_t i = 0u; i < n; i++) {
            for (int ax = 0; ax < 3; ax++) {
                const uint32_t q = 3u * i + (uint32_t)ax;
                const VT La = (VT)L[ax];
                VT c = o->cen[q] - out[q];
                if (periodic) c -= La * (VT)floor((double)(c / La) + 0.5);
                VT v = out[q] + omega * c;
                if (periodic) {
                    v -= La * (VT)floor((double)(v / La));
                    if (v >= La) v = 0;
                } else {
                    v = v < 0 ? 0 : (v > La ? La : v);
                }
                out[q] = v;
            }
        }
    }
    return 0;
}

// Newton on the transport dual, as the engine runs it: Jacobi-PCG in the
// zero-mean subspace, then step lengths 1, 1/2, ... kept when every cell
// stays above half the smallest mass or starting volume and |V - nu|_1
// shrinks by 1 - alpha / 2.
typedef struct VVS_FN(sd) {
    VT *r, *z, *p, *q, *dg, *delta, *g;
    void *accel; // the case state when Accelerate runs the PCG (float only)
    uint32_t steps, cg;
} VVS_FN(sd);

#if VVS_FLOAT
static uint32_t vvs_accel_cg(struct vvs_state *st, const VVS_FN(out) *o,
                             const VT *g, VT *x, VVS_FN(sd) *S,
                             uint32_t max_cg, VT cg_tol);
#endif

static int VVS_FN(sd_alloc)(VVS_FN(sd) *S, uint32_t n)
{
    S->r = (VT *)calloc(n, sizeof(VT));
    S->z = (VT *)calloc(n, sizeof(VT));
    S->p = (VT *)calloc(n, sizeof(VT));
    S->q = (VT *)calloc(n, sizeof(VT));
    S->dg = (VT *)calloc(n, sizeof(VT));
    S->delta = (VT *)calloc(n, sizeof(VT));
    S->g = (VT *)calloc(n, sizeof(VT));
    return S->r && S->z && S->p && S->q && S->dg && S->delta && S->g;
}

static void VVS_FN(sd_free)(VVS_FN(sd) *S)
{
    free(S->r);
    free(S->z);
    free(S->p);
    free(S->q);
    free(S->dg);
    free(S->delta);
    free(S->g);
    memset(S, 0, sizeof *S);
}

static void VVS_FN(center)(VT *x, uint32_t n)
{
    double m = 0.0;
    for (uint32_t i = 0u; i < n; i++) m += (double)x[i];
    const VT mv = (VT)(m / n);
    for (uint32_t i = 0u; i < n; i++) x[i] -= mv;
}

// Per-thread partial sums, one cache line each, added in thread order so
// the totals do not depend on scheduling.
typedef struct VVS_FN(part) {
    double v[8];
} VVS_FN(part);

static double VVS_FN(total)(const VVS_FN(part) *pt, int k)
{
    double s = 0.0;
    for (uint32_t t = 0u; t < VVS_THREADS; t++) s += pt[t].v[k];
    return s;
}

// Jacobi-preconditioned conjugate gradients on H x = g in the zero-mean
// subspace, every vector pass split over the GCD workers and fused where
// the recurrence allows: q = H p with p . q, then the x, r and z updates
// with |r|^2 and sum z, then the centring of z with r . z, then p.
static uint32_t VVS_FN(pcg)(const VVS_FN(out) *o, const VT *g, VT *x,
                            VVS_FN(sd) *S, uint32_t max_cg, VT cg_tol)
{
    const uint32_t n = o->n, mx = o->mx;
    VVS_FN(part) pt[VVS_THREADS];
    VVS_FN(part) *ptp = pt;
    VT *r = S->r, *z = S->z, *p = S->p, *q = S->q, *dg = S->dg;
    const uint32_t *deg = o->deg, *nbr = o->nbr;
    const VT *hs = o->hess;
    dispatch_queue_t gq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    __block VT al = 0, be = 0, mz = 0, mr = 0;
#define VVS_RANGE                                                              \
    const uint32_t lo = (uint32_t)((uint64_t)n * t / VVS_THREADS);            \
    const uint32_t hi = (uint32_t)((uint64_t)n * (t + 1u) / VVS_THREADS);     \
    memset(&ptp[t], 0, sizeof ptp[t])
    dispatch_apply(VVS_THREADS, gq, ^(size_t t) {
        VVS_RANGE;
        for (uint32_t i = lo; i < hi; i++) {
            VT d = 0;
            for (uint32_t e = 0u; e < deg[i]; e++) d += hs[(size_t)i * mx + e];
            dg[i] = d > 0 ? 1 / d : 0;
            x[i] = 0;
            r[i] = g[i];
            ptp[t].v[0] += (double)g[i];
        }
    });
    mr = (VT)(VVS_FN(total)(pt, 0) / n);
    dispatch_apply(VVS_THREADS, gq, ^(size_t t) {
        VVS_RANGE;
        for (uint32_t i = lo; i < hi; i++) {
            r[i] -= mr;
            z[i] = r[i] * dg[i];
            ptp[t].v[0] += (double)r[i] * r[i];
            ptp[t].v[1] += (double)z[i];
        }
    });
    const double r0 = VVS_FN(total)(pt, 0);
    mz = (VT)(VVS_FN(total)(pt, 1) / n);
    dispatch_apply(VVS_THREADS, gq, ^(size_t t) {
        VVS_RANGE;
        for (uint32_t i = lo; i < hi; i++) {
            z[i] -= mz;
            p[i] = z[i];
            ptp[t].v[0] += (double)r[i] * z[i];
        }
    });
    double rz = VVS_FN(total)(pt, 0), rr = r0;
    const double stop = (double)cg_tol * cg_tol * r0;
    uint32_t it = 0u;
    while (it < max_cg && rr > stop && rz > 0.0) {
        dispatch_apply(VVS_THREADS, gq, ^(size_t t) {
            VVS_RANGE;
            for (uint32_t i = lo; i < hi; i++) {
                VT y = 0;
                for (uint32_t e = 0u; e < deg[i]; e++) {
                    y += hs[(size_t)i * mx + e] *
                         (p[i] - p[nbr[(size_t)i * mx + e]]);
                }
                q[i] = y;
                ptp[t].v[0] += (double)p[i] * y;
            }
        });
        const double pq = VVS_FN(total)(pt, 0);
        if (!(pq > 0.0)) break;
        al = (VT)(rz / pq);
        dispatch_apply(VVS_THREADS, gq, ^(size_t t) {
            VVS_RANGE;
            for (uint32_t i = lo; i < hi; i++) {
                x[i] += al * p[i];
                r[i] -= al * q[i];
                z[i] = r[i] * dg[i];
                ptp[t].v[0] += (double)r[i] * r[i];
                ptp[t].v[1] += (double)z[i];
            }
        });
        rr = VVS_FN(total)(pt, 0);
        mz = (VT)(VVS_FN(total)(pt, 1) / n);
        dispatch_apply(VVS_THREADS, gq, ^(size_t t) {
            VVS_RANGE;
            for (uint32_t i = lo; i < hi; i++) {
                z[i] -= mz;
                ptp[t].v[0] += (double)r[i] * z[i];
            }
        });
        const double rzn = VVS_FN(total)(pt, 0);
        be = (VT)(rzn / rz);
        rz = rzn;
        dispatch_apply(VVS_THREADS, gq, ^(size_t t) {
            const uint32_t lo = (uint32_t)((uint64_t)n * t / VVS_THREADS);
            const uint32_t hi = (uint32_t)((uint64_t)n * (t + 1u) / VVS_THREADS);
            for (uint32_t i = lo; i < hi; i++) p[i] = z[i] + be * p[i];
        });
        it++;
    }
#undef VVS_RANGE
    return it;
}

// Returns the Newton steps taken, or -1 on a failure. psi starts the solve
// and receives the zero-mean solution; o holds the final volumes.
static int VVS_FN(sdot)(uint32_t n, const VT *s, const VT *nu, VT *psi, VT *wt,
                        const float L[3], int periodic, uint32_t max_newton,
                        uint32_t max_cg, VT tol, VT cg_tol, vvs_grid *G,
                        VVS_FN(cell) *cells, VVS_FN(out) *o,
                        VVS_FN(out) *o2, VVS_FN(sd) *S)
{
    VVS_FN(center)(psi, n);
    VVS_FN(grid_build)(G, n, s);
    VVS_FN(ctx) X;
    VVS_FN(ctx_init)(&X, n, s, psi, L, periodic, G, cells);
    if (VVS_FN(run)(&X, o) != 0) return -1;
    double numin = INFINITY, v0min = INFINITY, nn2 = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        numin = fmin(numin, (double)nu[i]);
        v0min = fmin(v0min, (double)o->vol[i]);
        nn2 += (double)nu[i] * nu[i];
    }
    if (!(v0min > 0.0)) return -1;
    const double eps = 0.5 * fmin(numin, v0min);
    S->steps = 0u;
    S->cg = 0u;
    int it = 0;
    for (; it < (int)max_newton; it++) {
        double l1 = 0.0, l2 = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            S->g[i] = nu[i] - o->vol[i];
            l1 += fabs((double)S->g[i]);
            l2 += (double)S->g[i] * S->g[i];
        }
        if (tol > 0 && sqrt(l2 / nn2) <= (double)tol) break;
#if VVS_FLOAT
        if (S->accel != NULL) {
            S->cg += vvs_accel_cg((struct vvs_state *)S->accel, o, S->g,
                                  S->delta, S, max_cg, cg_tol);
        } else {
            S->cg += VVS_FN(pcg)(o, S->g, S->delta, S, max_cg, cg_tol);
        }
#else
        S->cg += VVS_FN(pcg)(o, S->g, S->delta, S, max_cg, cg_tol);
#endif
        VT alpha = 1;
        int ok = 0;
        for (uint32_t tr = 0u; tr < VVS_SDOT_TRIALS; tr++, alpha /= 2) {
            for (uint32_t i = 0u; i < n; i++) wt[i] = psi[i] + alpha * S->delta[i];
            VVS_FN(ctx) Y;
            VVS_FN(ctx_init)(&Y, n, s, wt, L, periodic, G, cells);
            if (VVS_FN(run)(&Y, o2) != 0) return -1;
            double t1 = 0.0, vmin = INFINITY;
            for (uint32_t i = 0u; i < n; i++) {
                t1 += fabs((double)nu[i] - o2->vol[i]);
                vmin = fmin(vmin, (double)o2->vol[i]);
            }
            if (vmin >= eps && t1 <= (1.0 - 0.5 * (double)alpha) * l1) {
                ok = 1;
                break;
            }
        }
        if (!ok) break;
        memcpy(psi, wt, (size_t)n * sizeof(VT));
        VVS_FN(center)(psi, n);
        const VVS_FN(out) tmp = *o;
        *o = *o2;
        *o2 = tmp;
    }
    S->steps = (uint32_t)it;
    return it;
}

#endif // VVS_KERNEL_PASS
