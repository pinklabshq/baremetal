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

#include <baremetal/fem.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define FEMVS_CPU_THREADS 10u
#define FEMVS_TRIAL_SAMPLES 3
#define FEMVS_TRIAL_WARM_NS 15000000ull
#define FEMVS_SPIN_TIMEOUT_NS 60000000000ull
#define FEMVS_MAX_CANDS 6
// Keep total allocation strictly inside 24 GiB unified memory.
#define FEMVS_MAX_RAM_BYTES (6ull << 30)
// MPSGraph materializes per-tet 3x3 tensors + scatter intermediates (~400 B/tet).
#define FEMVS_MPSG_MAX_TETS 1600000u

typedef enum femvs_kind {
    FVS_GPU_NH = 0,
    FVS_HETERO_NH = 1,
    FVS_GPU_STIFF = 2,
    FVS_HETERO_STIFF = 3,
    FVS_GPU_PCG = 4,
    FVS_GPU_EXPLICIT = 5,
} femvs_kind;

typedef enum femvs_cand {
    FC_GCD_10C = 0,
    FC_CPU_1T = 1,
    FC_MPSG_L1 = 2,
    FC_MPSG_L0 = 3,
    FC_MPSG_EX_L1 = 4,
    FC_MPSG_EX_L0 = 5,
    FC_ACC_SYM = 6,
    FC_ACC_ORD = 7,
} femvs_cand;

static id<MTLDevice> g_fvs_dev;
static id<MTLCommandQueue> g_fvs_q;
static id<MTLSharedEvent> g_fvs_ev;
static uint64_t g_fvs_sig;

static bm_status fvs_open_metal(char *message, size_t message_size)
{
    if (g_fvs_dev != nil) {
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
    g_fvs_dev = dev;
    g_fvs_q = q;
    g_fvs_ev = ev;
    return BM_OK;
}

static void silent_sparse_err(const char *msg)
{
    (void)msg;
}

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_sym(uint64_t *s)
{
    return ((double)(sm64(s) >> 11) * 0x1.0p-53) * 2.0 - 1.0;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_fvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_fvs_sig;
        [mcb encodeSignalEvent:g_fvs_ev value:sig];
        [mcb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_fvs_ev.signaledValue < sig) {
            if (bm_cpu_now_ns() - t0 > FEMVS_SPIN_TIMEOUT_NS) {
                [mcb waitUntilCompleted];
                break;
            }
            __asm__ volatile("yield");
        }
        return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [mcb commit];
    [mcb waitUntilCompleted];
    return mcb.status == MTLCommandBufferStatusCompleted ? BM_OK : BM_ERR_GPU;
}

// ---------------------------------------------------------------------------
// Deterministic Conforming 5-Tet Cube Mesh Builder
// ---------------------------------------------------------------------------

static inline uint32_t gvid(uint32_t ix, uint32_t iy, uint32_t iz, uint32_t vx,
                            uint32_t vy)
{
    return (iz * vy + iy) * vx + ix;
}

static void build_cube_mesh(uint32_t nx, uint32_t ny, uint32_t nz, float *x0,
                            uint32_t *tets)
{
    const uint32_t vx = nx + 1u, vy = ny + 1u, vz = nz + 1u;
    const double hx = 1.0 / (double)nx;
    const double hy = 1.0 / (double)ny;
    const double hz = 1.0 / (double)nz;
    for (uint32_t iz = 0u; iz < vz; iz++) {
        for (uint32_t iy = 0u; iy < vy; iy++) {
            for (uint32_t ix = 0u; ix < vx; ix++) {
                uint32_t v = gvid(ix, iy, iz, vx, vy);
                x0[3u * (size_t)v + 0u] = (float)((double)ix * hx);
                x0[3u * (size_t)v + 1u] = (float)((double)iy * hy);
                x0[3u * (size_t)v + 2u] = (float)((double)iz * hz);
            }
        }
    }
    uint32_t e = 0u;
    for (uint32_t iz = 0u; iz < nz; iz++) {
        for (uint32_t iy = 0u; iy < ny; iy++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                uint32_t c000 = gvid(ix, iy, iz, vx, vy);
                uint32_t c100 = gvid(ix + 1u, iy, iz, vx, vy);
                uint32_t c010 = gvid(ix, iy + 1u, iz, vx, vy);
                uint32_t c110 = gvid(ix + 1u, iy + 1u, iz, vx, vy);
                uint32_t c001 = gvid(ix, iy, iz + 1u, vx, vy);
                uint32_t c101 = gvid(ix + 1u, iy, iz + 1u, vx, vy);
                uint32_t c011 = gvid(ix, iy + 1u, iz + 1u, vx, vy);
                uint32_t c111 = gvid(ix + 1u, iy + 1u, iz + 1u, vx, vy);
                uint32_t t5[5][4];
                if (((ix + iy + iz) & 1u) == 0u) {
                    uint32_t tmp[5][4] = {
                        {c100, c110, c000, c101},
                        {c010, c000, c110, c011},
                        {c001, c000, c011, c101},
                        {c111, c110, c101, c011},
                        {c000, c110, c011, c101},
                    };
                    memcpy(t5, tmp, sizeof t5);
                } else {
                    uint32_t tmp[5][4] = {
                        {c000, c100, c010, c001},
                        {c110, c010, c100, c111},
                        {c101, c100, c001, c111},
                        {c011, c010, c111, c001},
                        {c100, c010, c001, c111},
                    };
                    memcpy(t5, tmp, sizeof t5);
                }
                for (int k = 0; k < 5; k++) {
                    tets[4u * (size_t)e + 0u] = t5[k][0];
                    tets[4u * (size_t)e + 1u] = t5[k][1];
                    tets[4u * (size_t)e + 2u] = t5[k][2];
                    tets[4u * (size_t)e + 3u] = t5[k][3];
                    e++;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fast O(N_v) Exact Global Stiffness CSC Assembly for Apple Accelerate Sparse
// ---------------------------------------------------------------------------
// On a structured (nx+1)x(ny+1)x(nz+1) mesh, every vertex connects only to
// vertices with (dx, dy, dz) in {-1, 0, +1}^3. Using the 14 lower-triangle
// relative offsets (u >= v) assembles the exact 3*N_v x 3*N_v symmetric
// stiffness matrix A = alpha_m * M + K (with optional Dirichlet identity rows)
// in one pass with zero hash tables.

static inline int lower_slot_idx(int dx, int dy, int dz)
{
    if (dz == 0) {
        if (dy == 0) return dx == 0 ? 0 : 1; // (0,0,0)=0, (1,0,0)=1
        // dy == 1, dx in {-1, 0, 1} -> 2, 3, 4
        return 3 + dx;
    }
    // dz == 1, dy in {-1,0,1}, dx in {-1,0,1} -> 5..13
    return 5 + (dy + 1) * 3 + (dx + 1);
}

static bm_status assemble_global_csc(
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t nv, uint32_t nt,
    const uint32_t *tets, const float *dm_inv, const float *vol,
    const float *mass, float alpha_m, float mu, float lam,
    const uint8_t *fixed, long **sym_cs_out, int **sym_ri_out,
    float **sym_val_out, long **ord_cs_out, int **ord_ri_out,
    float **ord_val_out)
{
    const uint32_t vx = nx + 1u, vy = ny + 1u;
    const size_t st_floats = (size_t)nv * 14u * 9u;
    // Lower-triangle 3x3 blocks stored in double during assembly, then cast to f32.
    float *blocks = (float *)calloc(st_floats, sizeof(float));
    if (blocks == NULL) {
        return BM_ERR_MEMORY;
    }

    for (uint32_t e = 0u; e < nt; e++) {
        const uint32_t iv[4] = {tets[4u * (size_t)e + 0u],
                                tets[4u * (size_t)e + 1u],
                                tets[4u * (size_t)e + 2u],
                                tets[4u * (size_t)e + 3u]};
        const float *m = dm_inv + (size_t)e * 9u;
        double g[4][3];
        g[1][0] = m[0]; g[1][1] = m[1]; g[1][2] = m[2];
        g[2][0] = m[3]; g[2][1] = m[4]; g[2][2] = m[5];
        g[3][0] = m[6]; g[3][1] = m[7]; g[3][2] = m[8];
        g[0][0] = -(g[1][0] + g[2][0] + g[3][0]);
        g[0][1] = -(g[1][1] + g[2][1] + g[3][1]);
        g[0][2] = -(g[1][2] + g[2][2] + g[3][2]);
        const double ve = (double)vol[e];
        const double vmu = ve * (double)mu;
        const double vlam = ve * (double)lam;

        for (int a = 0; a < 4; a++) {
            for (int b = 0; b < 4; b++) {
                const uint32_t row_v = iv[a];
                const uint32_t col_v = iv[b];
                if (row_v < col_v) continue; // lower triangle: row_v >= col_v
                if (fixed != NULL && (fixed[row_v] || fixed[col_v])) continue;

                const int cx = (int)(col_v % vx);
                const int cy = (int)((col_v / vx) % vy);
                const int cz = (int)(col_v / (vx * vy));
                const int rx = (int)(row_v % vx);
                const int ry = (int)((row_v / vx) % vy);
                const int rz = (int)(row_v / (vx * vy));
                const int slot = lower_slot_idx(rx - cx, ry - cy, rz - cz);
                float *B = blocks + ((size_t)col_v * 14u + (size_t)slot) * 9u;
                const double dot_ab = g[a][0] * g[b][0] + g[a][1] * g[b][1] +
                                      g[a][2] * g[b][2];
                for (int r = 0; r < 3; r++) {
                    for (int c = 0; c < 3; c++) {
                        double val = (r == c ? vmu * dot_ab : 0.0) +
                                     vmu * g[b][r] * g[a][c] +
                                     vlam * g[a][r] * g[b][c];
                        B[r * 3 + c] += (float)val;
                    }
                }
            }
        }
    }

    // Add alpha_m * M on free diagonal blocks, identity on fixed diagonal blocks.
    for (uint32_t v = 0u; v < nv; v++) {
        float *B0 = blocks + ((size_t)v * 14u) * 9u;
        if (fixed != NULL && fixed[v] != 0u) {
            memset(B0, 0, 9u * sizeof(float));
            B0[0] = 1.0f;
            B0[4] = 1.0f;
            B0[8] = 1.0f;
        } else if (alpha_m > 0.0f && mass != NULL) {
            const float w = alpha_m * mass[v];
            B0[0] += w;
            B0[4] += w;
            B0[8] += w;
        }
    }

    static const int kOff[14][3] = {
        {0, 0, 0},  {1, 0, 0},  {-1, 1, 0}, {0, 1, 0},  {1, 1, 0},
        {-1, -1, 1},{0, -1, 1}, {1, -1, 1}, {-1, 0, 1}, {0, 0, 1},
        {1, 0, 1},  {-1, 1, 1}, {0, 1, 1},  {1, 1, 1}};

    const uint32_t n3 = nv * 3u;
    long *sym_cs = (long *)calloc((size_t)n3 + 1u, sizeof(long));
    long *ord_cnt = ord_cs_out != NULL ? (long *)calloc((size_t)n3 + 1u, sizeof(long)) : NULL;
    if (sym_cs == NULL || (ord_cs_out != NULL && ord_cnt == NULL)) {
        free(blocks);
        free(sym_cs);
        free(ord_cnt);
        return BM_ERR_MEMORY;
    }

    // Pass 1: count nonzeros per column for symmetric lower CSC (and full CSC).
    size_t sym_nnz = 0u;
    for (uint32_t cv = 0u; cv < nv; cv++) {
        const int cx = (int)(cv % vx);
        const int cy = (int)((cv / vx) % vy);
        const int cz = (int)(cv / (vx * vy));
        for (int cc = 0; cc < 3; cc++) {
            const uint32_t col = 3u * cv + (uint32_t)cc;
            for (int s = 0; s < 14; s++) {
                const int rx = cx + kOff[s][0];
                const int ry = cy + kOff[s][1];
                const int rz = cz + kOff[s][2];
                if (rx < 0 || rx > (int)nx || ry < 0 || ry > (int)ny ||
                    rz < 0 || rz > (int)nz) {
                    continue;
                }
                const float *B = blocks + ((size_t)cv * 14u + (size_t)s) * 9u;
                // Check if block has any nonzero entry.
                int nz_blk = 0;
                for (int k = 0; k < 9; k++) {
                    if (B[k] != 0.0f) { nz_blk = 1; break; }
                }
                if (!nz_blk) continue;
                const uint32_t rv = gvid((uint32_t)rx, (uint32_t)ry,
                                         (uint32_t)rz, vx, vy);
                const int r_start = (s == 0) ? cc : 0;
                for (int rc = r_start; rc < 3; rc++) {
                    const uint32_t row = 3u * rv + (uint32_t)rc;
                    sym_nnz++;
                    if (ord_cnt != NULL) {
                        ord_cnt[col + 1u]++;
                        if (row != col) ord_cnt[row + 1u]++;
                    }
                }
            }
            sym_cs[col + 1u] = (long)sym_nnz;
        }
    }

    int *sym_ri = (int *)malloc((sym_nnz > 0u ? sym_nnz : 1u) * sizeof(int));
    float *sym_val =
        (float *)malloc((sym_nnz > 0u ? sym_nnz : 1u) * sizeof(float));
    if (sym_ri == NULL || sym_val == NULL) {
        free(blocks);
        free(sym_cs);
        free(ord_cnt);
        free(sym_ri);
        free(sym_val);
        return BM_ERR_MEMORY;
    }

    size_t pos = 0u;
    for (uint32_t cv = 0u; cv < nv; cv++) {
        const int cx = (int)(cv % vx);
        const int cy = (int)((cv / vx) % vy);
        const int cz = (int)(cv / (vx * vy));
        for (int cc = 0; cc < 3; cc++) {
            for (int s = 0; s < 14; s++) {
                const int rx = cx + kOff[s][0];
                const int ry = cy + kOff[s][1];
                const int rz = cz + kOff[s][2];
                if (rx < 0 || rx > (int)nx || ry < 0 || ry > (int)ny ||
                    rz < 0 || rz > (int)nz) {
                    continue;
                }
                const float *B = blocks + ((size_t)cv * 14u + (size_t)s) * 9u;
                int nz_blk = 0;
                for (int k = 0; k < 9; k++) {
                    if (B[k] != 0.0f) { nz_blk = 1; break; }
                }
                if (!nz_blk) continue;
                const uint32_t rv = gvid((uint32_t)rx, (uint32_t)ry,
                                         (uint32_t)rz, vx, vy);
                const int r_start = (s == 0) ? cc : 0;
                for (int rc = r_start; rc < 3; rc++) {
                    sym_ri[pos] = (int)(3u * rv + (uint32_t)rc);
                    sym_val[pos] = B[rc * 3 + cc];
                    pos++;
                }
            }
        }
    }
    free(blocks);

    *sym_cs_out = sym_cs;
    *sym_ri_out = sym_ri;
    *sym_val_out = sym_val;

    if (ord_cs_out != NULL) {
        for (uint32_t c = 0u; c < n3; c++) {
            ord_cnt[c + 1u] += ord_cnt[c];
        }
        const size_t ord_nnz = (size_t)ord_cnt[n3];
        int *ord_ri = (int *)malloc((ord_nnz > 0u ? ord_nnz : 1u) * sizeof(int));
        float *ord_val =
            (float *)malloc((ord_nnz > 0u ? ord_nnz : 1u) * sizeof(float));
        long *cur = (long *)malloc((size_t)n3 * sizeof(long));
        if (ord_ri == NULL || ord_val == NULL || cur == NULL) {
            free(ord_cnt);
            free(ord_ri);
            free(ord_val);
            free(cur);
            return BM_ERR_MEMORY;
        }
        memcpy(cur, ord_cnt, (size_t)n3 * sizeof(long));
        for (uint32_t c = 0u; c < n3; c++) {
            for (long p = sym_cs[c]; p < sym_cs[c + 1u]; p++) {
                const uint32_t r = (uint32_t)sym_ri[p];
                const float v = sym_val[p];
                long dst = cur[c]++;
                ord_ri[dst] = (int)r;
                ord_val[dst] = v;
                if (r != c) {
                    long dst2 = cur[r]++;
                    ord_ri[dst2] = (int)c;
                    ord_val[dst2] = v;
                }
            }
        }
        free(cur);
        *ord_cs_out = ord_cnt;
        *ord_ri_out = ord_ri;
        *ord_val_out = ord_val;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Independent 100%-Element Pure-Double References (Parallelized for Prepare)
// ---------------------------------------------------------------------------

typedef struct gcd_bbox_ws {
    uint32_t n_parts;
    uint32_t t_lo[FEMVS_CPU_THREADS];
    uint32_t t_hi[FEMVS_CPU_THREADS];
    uint32_t v_lo[FEMVS_CPU_THREADS];
    uint32_t v_hi[FEMVS_CPU_THREADS];
    size_t off[FEMVS_CPU_THREADS];
    float *buf;
    size_t total_floats;
} gcd_bbox_ws;

static bm_status gcd_bbox_init(gcd_bbox_ws *ws, uint32_t nv, uint32_t nt,
                               const uint32_t *tets, uint32_t n_parts)
{
    memset(ws, 0, sizeof *ws);
    ws->n_parts = n_parts;
    size_t off = 0u;
    for (uint32_t p = 0u; p < n_parts; p++) {
        uint32_t lo = (uint32_t)(((uint64_t)nt * p) / n_parts);
        uint32_t hi = (uint32_t)(((uint64_t)nt * (p + 1u)) / n_parts);
        ws->t_lo[p] = lo;
        ws->t_hi[p] = hi;
        uint32_t mn = nv, mx = 0u;
        for (uint32_t e = lo; e < hi; e++) {
            for (int k = 0; k < 4; k++) {
                uint32_t v = tets[4u * (size_t)e + (size_t)k];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
        }
        ws->v_lo[p] = mn;
        ws->v_hi[p] = mx + 1u;
        ws->off[p] = off;
        size_t flt = (size_t)(ws->v_hi[p] - ws->v_lo[p]) * 3u;
        flt = (flt + 31u) & ~(size_t)31u;
        off += flt;
    }
    ws->total_floats = off;
    ws->buf = (float *)calloc(off > 0u ? off : 32u, sizeof(float));
    return ws->buf != NULL ? BM_OK : BM_ERR_MEMORY;
}

static void gcd_bbox_free(gcd_bbox_ws *ws)
{
    free(ws->buf);
    memset(ws, 0, sizeof *ws);
}

// Strong zero-malloc 10-core GCD Stable Neo-Hookean baseline!
static double gcd_nh_run(const gcd_bbox_ws *ws, uint32_t nv, const float *x,
                         const uint32_t *tets, const float *dm_inv,
                         const float *vol, float mu, float lam, float *f_out,
                         int want_e)
{
    double part_e_arr[FEMVS_CPU_THREADS];
    double *part_e = part_e_arr;
    const float lamt = lam + mu;
    dispatch_apply(
        ws->n_parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t p) {
            const uint32_t lo = ws->t_lo[p], hi = ws->t_hi[p];
            const uint32_t vb = ws->v_lo[p];
            const size_t span = (size_t)(ws->v_hi[p] - vb);
            float *fl = ws->buf + ws->off[p];
            memset(fl, 0, span * 3u * sizeof(float));
            double es = 0.0;
            for (uint32_t e = lo; e < hi; e++) {
                uint32_t i0 = tets[4u * (size_t)e + 0u];
                uint32_t i1 = tets[4u * (size_t)e + 1u];
                uint32_t i2 = tets[4u * (size_t)e + 2u];
                uint32_t i3 = tets[4u * (size_t)e + 3u];
                const float *p0 = x + (size_t)i0 * 3u;
                const float *p1 = x + (size_t)i1 * 3u;
                const float *p2 = x + (size_t)i2 * 3u;
                const float *p3 = x + (size_t)i3 * 3u;
                float ds00 = p1[0] - p0[0], ds01 = p2[0] - p0[0], ds02 = p3[0] - p0[0];
                float ds10 = p1[1] - p0[1], ds11 = p2[1] - p0[1], ds12 = p3[1] - p0[1];
                float ds20 = p1[2] - p0[2], ds21 = p2[2] - p0[2], ds22 = p3[2] - p0[2];
                const float *m = dm_inv + (size_t)e * 9u;
                float m00 = m[0], m01 = m[1], m02 = m[2];
                float m10 = m[3], m11 = m[4], m12 = m[5];
                float m20 = m[6], m21 = m[7], m22 = m[8];
                float f00 = fmaf(ds00, m00, fmaf(ds01, m10, ds02 * m20));
                float f01 = fmaf(ds00, m01, fmaf(ds01, m11, ds02 * m21));
                float f02 = fmaf(ds00, m02, fmaf(ds01, m12, ds02 * m22));
                float f10 = fmaf(ds10, m00, fmaf(ds11, m10, ds12 * m20));
                float f11 = fmaf(ds10, m01, fmaf(ds11, m11, ds12 * m21));
                float f12 = fmaf(ds10, m02, fmaf(ds11, m12, ds12 * m22));
                float f20 = fmaf(ds20, m00, fmaf(ds21, m10, ds22 * m20));
                float f21 = fmaf(ds20, m01, fmaf(ds21, m11, ds22 * m21));
                float f22 = fmaf(ds20, m02, fmaf(ds21, m12, ds22 * m22));
                float c00 = fmaf(f11, f22, -f21 * f12);
                float c10 = fmaf(f21, f02, -f01 * f22);
                float c20 = fmaf(f01, f12, -f11 * f02);
                float c01 = fmaf(f12, f20, -f22 * f10);
                float c11 = fmaf(f22, f00, -f02 * f20);
                float c21 = fmaf(f02, f10, -f12 * f00);
                float c02 = fmaf(f10, f21, -f20 * f11);
                float c12 = fmaf(f20, f01, -f00 * f21);
                float c22 = fmaf(f00, f11, -f10 * f01);
                float J = fmaf(f00, c00, fmaf(f10, c10, f20 * c20));
                float jm1 = J - 1.0f;
                float sc = fmaf(lamt, jm1, -mu);
                float P00 = fmaf(mu, f00, sc * c00), P01 = fmaf(mu, f01, sc * c01), P02 = fmaf(mu, f02, sc * c02);
                float P10 = fmaf(mu, f10, sc * c10), P11 = fmaf(mu, f11, sc * c11), P12 = fmaf(mu, f12, sc * c12);
                float P20 = fmaf(mu, f20, sc * c20), P21 = fmaf(mu, f21, sc * c21), P22 = fmaf(mu, f22, sc * c22);
                float ve = vol[e], nv_e = -ve;
                float f1x = nv_e * fmaf(P00, m00, fmaf(P01, m01, P02 * m02));
                float f1y = nv_e * fmaf(P10, m00, fmaf(P11, m01, P12 * m02));
                float f1z = nv_e * fmaf(P20, m00, fmaf(P21, m01, P22 * m02));
                float f2x = nv_e * fmaf(P00, m10, fmaf(P01, m11, P02 * m12));
                float f2y = nv_e * fmaf(P10, m10, fmaf(P11, m11, P12 * m12));
                float f2z = nv_e * fmaf(P20, m10, fmaf(P21, m11, P22 * m12));
                float f3x = nv_e * fmaf(P00, m20, fmaf(P01, m21, P02 * m22));
                float f3y = nv_e * fmaf(P10, m20, fmaf(P11, m21, P12 * m22));
                float f3z = nv_e * fmaf(P20, m20, fmaf(P21, m21, P22 * m22));
                float *q0 = fl + (size_t)(i0 - vb) * 3u;
                float *q1 = fl + (size_t)(i1 - vb) * 3u;
                float *q2 = fl + (size_t)(i2 - vb) * 3u;
                float *q3 = fl + (size_t)(i3 - vb) * 3u;
                q0[0] -= (f1x + f2x + f3x); q0[1] -= (f1y + f2y + f3y); q0[2] -= (f1z + f2z + f3z);
                q1[0] += f1x; q1[1] += f1y; q1[2] += f1z;
                q2[0] += f2x; q2[1] += f2y; q2[2] += f2z;
                q3[0] += f3x; q3[1] += f3y; q3[2] += f3z;
                if (want_e) {
                    float ic = f00*f00 + f01*f01 + f02*f02 + f10*f10 + f11*f11 +
                               f12*f12 + f20*f20 + f21*f21 + f22*f22;
                    es += (double)ve * (0.5 * (double)mu * ((double)ic - 3.0) -
                                        (double)mu * (double)jm1 +
                                        0.5 * (double)lamt * (double)jm1 * (double)jm1);
                }
            }
            part_e[p] = es;
        });

    dispatch_apply(
        ws->n_parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t t) {
            uint32_t vlo = (uint32_t)(((uint64_t)nv * t) / ws->n_parts);
            uint32_t vhi = (uint32_t)(((uint64_t)nv * (t + 1u)) / ws->n_parts);
            memset(f_out + (size_t)vlo * 3u, 0,
                   (size_t)(vhi - vlo) * 3u * sizeof(float));
            for (uint32_t p = 0u; p < ws->n_parts; p++) {
                uint32_t ov0 = vlo > ws->v_lo[p] ? vlo : ws->v_lo[p];
                uint32_t ov1 = vhi < ws->v_hi[p] ? vhi : ws->v_hi[p];
                if (ov0 >= ov1) continue;
                float *d = f_out + (size_t)ov0 * 3u;
                const float *s =
                    ws->buf + ws->off[p] + (size_t)(ov0 - ws->v_lo[p]) * 3u;
                const size_t cnt = (size_t)(ov1 - ov0) * 3u;
                for (size_t i = 0u; i < cnt; i++) d[i] += s[i];
            }
        });

    double tot = 0.0;
    for (uint32_t p = 0u; p < ws->n_parts; p++) tot += part_e[p];
    return tot;
}

// Strong zero-malloc 10-core GCD matrix-free K*u baseline!
static void gcd_stiff_run(const gcd_bbox_ws *ws, uint32_t nv, const float *u,
                          const uint32_t *tets, const float *dm_inv,
                          const float *vol, const float *mass, float alpha_m,
                          float mu, float lam, float *y_out)
{
    dispatch_apply(
        ws->n_parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t p) {
            const uint32_t lo = ws->t_lo[p], hi = ws->t_hi[p];
            const uint32_t vb = ws->v_lo[p];
            const size_t span = (size_t)(ws->v_hi[p] - vb);
            float *yl = ws->buf + ws->off[p];
            memset(yl, 0, span * 3u * sizeof(float));
            const float two_mu = 2.0f * mu;
            for (uint32_t e = lo; e < hi; e++) {
                uint32_t i0 = tets[4u * (size_t)e + 0u];
                uint32_t i1 = tets[4u * (size_t)e + 1u];
                uint32_t i2 = tets[4u * (size_t)e + 2u];
                uint32_t i3 = tets[4u * (size_t)e + 3u];
                const float *u0 = u + (size_t)i0 * 3u;
                const float *u1 = u + (size_t)i1 * 3u;
                const float *u2 = u + (size_t)i2 * 3u;
                const float *u3 = u + (size_t)i3 * 3u;
                float du00 = u1[0] - u0[0], du01 = u2[0] - u0[0], du02 = u3[0] - u0[0];
                float du10 = u1[1] - u0[1], du11 = u2[1] - u0[1], du12 = u3[1] - u0[1];
                float du20 = u1[2] - u0[2], du21 = u2[2] - u0[2], du22 = u3[2] - u0[2];
                const float *m = dm_inv + (size_t)e * 9u;
                float m00 = m[0], m01 = m[1], m02 = m[2];
                float m10 = m[3], m11 = m[4], m12 = m[5];
                float m20 = m[6], m21 = m[7], m22 = m[8];
                float g00 = fmaf(du00, m00, fmaf(du01, m10, du02 * m20));
                float g01 = fmaf(du00, m01, fmaf(du01, m11, du02 * m21));
                float g02 = fmaf(du00, m02, fmaf(du01, m12, du02 * m22));
                float g10 = fmaf(du10, m00, fmaf(du11, m10, du12 * m20));
                float g11 = fmaf(du10, m01, fmaf(du11, m11, du12 * m21));
                float g12 = fmaf(du10, m02, fmaf(du11, m12, du12 * m22));
                float g20 = fmaf(du20, m00, fmaf(du21, m10, du22 * m20));
                float g21 = fmaf(du20, m01, fmaf(du21, m11, du22 * m21));
                float g22 = fmaf(du20, m02, fmaf(du21, m12, du22 * m22));
                float ltr = lam * (g00 + g11 + g22);
                float s00 = fmaf(two_mu, g00, ltr);
                float s11 = fmaf(two_mu, g11, ltr);
                float s22 = fmaf(two_mu, g22, ltr);
                float s01 = mu * (g01 + g10);
                float s02 = mu * (g02 + g20);
                float s12 = mu * (g12 + g21);
                float ve = vol[e];
                float y1x = ve * fmaf(s00, m00, fmaf(s01, m01, s02 * m02));
                float y1y = ve * fmaf(s01, m00, fmaf(s11, m01, s12 * m02));
                float y1z = ve * fmaf(s02, m00, fmaf(s12, m01, s22 * m02));
                float y2x = ve * fmaf(s00, m10, fmaf(s01, m11, s02 * m12));
                float y2y = ve * fmaf(s01, m10, fmaf(s11, m11, s12 * m12));
                float y2z = ve * fmaf(s02, m10, fmaf(s12, m11, s22 * m12));
                float y3x = ve * fmaf(s00, m20, fmaf(s01, m21, s02 * m22));
                float y3y = ve * fmaf(s01, m20, fmaf(s11, m21, s12 * m22));
                float y3z = ve * fmaf(s02, m20, fmaf(s12, m21, s22 * m22));
                float *q0 = yl + (size_t)(i0 - vb) * 3u;
                float *q1 = yl + (size_t)(i1 - vb) * 3u;
                float *q2 = yl + (size_t)(i2 - vb) * 3u;
                float *q3 = yl + (size_t)(i3 - vb) * 3u;
                q0[0] -= (y1x + y2x + y3x); q0[1] -= (y1y + y2y + y3y); q0[2] -= (y1z + y2z + y3z);
                q1[0] += y1x; q1[1] += y1y; q1[2] += y1z;
                q2[0] += y2x; q2[1] += y2y; q2[2] += y2z;
                q3[0] += y3x; q3[1] += y3y; q3[2] += y3z;
            }
        });

    dispatch_apply(
        ws->n_parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t t) {
            uint32_t vlo = (uint32_t)(((uint64_t)nv * t) / ws->n_parts);
            uint32_t vhi = (uint32_t)(((uint64_t)nv * (t + 1u)) / ws->n_parts);
            memset(y_out + (size_t)vlo * 3u, 0,
                   (size_t)(vhi - vlo) * 3u * sizeof(float));
            for (uint32_t p = 0u; p < ws->n_parts; p++) {
                uint32_t ov0 = vlo > ws->v_lo[p] ? vlo : ws->v_lo[p];
                uint32_t ov1 = vhi < ws->v_hi[p] ? vhi : ws->v_hi[p];
                if (ov0 >= ov1) continue;
                float *d = y_out + (size_t)ov0 * 3u;
                const float *s =
                    ws->buf + ws->off[p] + (size_t)(ov0 - ws->v_lo[p]) * 3u;
                const size_t cnt = (size_t)(ov1 - ov0) * 3u;
                for (size_t i = 0u; i < cnt; i++) d[i] += s[i];
            }
            if (alpha_m > 0.0f && mass != NULL) {
                for (uint32_t v = vlo; v < vhi; v++) {
                    float w = alpha_m * mass[v];
                    float *yv = y_out + (size_t)v * 3u;
                    const float *uv = u + (size_t)v * 3u;
                    yv[0] = fmaf(w, uv[0], yv[0]);
                    yv[1] = fmaf(w, uv[1], yv[1]);
                    yv[2] = fmaf(w, uv[2], yv[2]);
                }
            }
        });
}

// Pure-double references for 100%-element verification during prepare.
static double ref_nh_f64(uint32_t nv, uint32_t nt, const double *x,
                         const uint32_t *tets, const float *dm_inv,
                         const float *vol, double mu, double lam, double *f_out)
{
    memset(f_out, 0, (size_t)nv * 3u * sizeof(double));
    const double lamt = lam + mu;
    double etot = 0.0;
    for (uint32_t e = 0u; e < nt; e++) {
        uint32_t i0 = tets[4u * (size_t)e + 0u], i1 = tets[4u * (size_t)e + 1u];
        uint32_t i2 = tets[4u * (size_t)e + 2u], i3 = tets[4u * (size_t)e + 3u];
        double Ds[3][3];
        for (int r = 0; r < 3; r++) {
            Ds[r][0] = x[3u * (size_t)i1 + r] - x[3u * (size_t)i0 + r];
            Ds[r][1] = x[3u * (size_t)i2 + r] - x[3u * (size_t)i0 + r];
            Ds[r][2] = x[3u * (size_t)i3 + r] - x[3u * (size_t)i0 + r];
        }
        const float *m = dm_inv + (size_t)e * 9u;
        double F[3][3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                F[r][c] = Ds[r][0] * (double)m[c] + Ds[r][1] * (double)m[3 + c] +
                          Ds[r][2] * (double)m[6 + c];
        double C[3][3];
        C[0][0] = F[1][1] * F[2][2] - F[2][1] * F[1][2];
        C[1][0] = F[2][1] * F[0][2] - F[0][1] * F[2][2];
        C[2][0] = F[0][1] * F[1][2] - F[1][1] * F[0][2];
        C[0][1] = F[1][2] * F[2][0] - F[2][2] * F[1][0];
        C[1][1] = F[2][2] * F[0][0] - F[0][2] * F[2][0];
        C[2][1] = F[0][2] * F[1][0] - F[1][2] * F[0][0];
        C[0][2] = F[1][0] * F[2][1] - F[2][0] * F[1][1];
        C[1][2] = F[2][0] * F[0][1] - F[0][0] * F[2][1];
        C[2][2] = F[0][0] * F[1][1] - F[1][0] * F[0][1];
        double J = F[0][0] * C[0][0] + F[1][0] * C[1][0] + F[2][0] * C[2][0];
        double jm1 = J - 1.0;
        double ic = 0.0;
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) ic += F[r][c] * F[r][c];
        double ve = (double)vol[e];
        etot += ve * (0.5 * mu * (ic - 3.0) - mu * jm1 + 0.5 * lamt * jm1 * jm1);
        double sc = lamt * jm1 - mu;
        double P[3][3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) P[r][c] = mu * F[r][c] + sc * C[r][c];
        double H[3][3];
        for (int r = 0; r < 3; r++)
            for (int a = 0; a < 3; a++)
                H[r][a] = -ve * (P[r][0] * (double)m[3 * a] +
                                 P[r][1] * (double)m[3 * a + 1] +
                                 P[r][2] * (double)m[3 * a + 2]);
        for (int r = 0; r < 3; r++) {
            f_out[3u * (size_t)i0 + r] -= (H[r][0] + H[r][1] + H[r][2]);
            f_out[3u * (size_t)i1 + r] += H[r][0];
            f_out[3u * (size_t)i2 + r] += H[r][1];
            f_out[3u * (size_t)i3 + r] += H[r][2];
        }
    }
    return etot;
}

static void ref_stiff_f64(uint32_t nv, uint32_t nt, const double *u,
                          const uint32_t *tets, const float *dm_inv,
                          const float *vol, const float *mass, double alpha_m,
                          double mu, double lam, double *y_out)
{
    memset(y_out, 0, (size_t)nv * 3u * sizeof(double));
    for (uint32_t e = 0u; e < nt; e++) {
        uint32_t i0 = tets[4u * (size_t)e + 0u], i1 = tets[4u * (size_t)e + 1u];
        uint32_t i2 = tets[4u * (size_t)e + 2u], i3 = tets[4u * (size_t)e + 3u];
        double dU[3][3];
        for (int r = 0; r < 3; r++) {
            dU[r][0] = u[3u * (size_t)i1 + r] - u[3u * (size_t)i0 + r];
            dU[r][1] = u[3u * (size_t)i2 + r] - u[3u * (size_t)i0 + r];
            dU[r][2] = u[3u * (size_t)i3 + r] - u[3u * (size_t)i0 + r];
        }
        const float *m = dm_inv + (size_t)e * 9u;
        double G[3][3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                G[r][c] = dU[r][0] * (double)m[c] + dU[r][1] * (double)m[3 + c] +
                          dU[r][2] * (double)m[6 + c];
        double tr = G[0][0] + G[1][1] + G[2][2];
        double S[3][3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                S[r][c] = mu * (G[r][c] + G[c][r]) + (r == c ? lam * tr : 0.0);
        double ve = (double)vol[e];
        double H[3][3];
        for (int r = 0; r < 3; r++)
            for (int a = 0; a < 3; a++)
                H[r][a] = ve * (S[r][0] * (double)m[3 * a] +
                                S[r][1] * (double)m[3 * a + 1] +
                                S[r][2] * (double)m[3 * a + 2]);
        for (int r = 0; r < 3; r++) {
            y_out[3u * (size_t)i0 + r] -= (H[r][0] + H[r][1] + H[r][2]);
            y_out[3u * (size_t)i1 + r] += H[r][0];
            y_out[3u * (size_t)i2 + r] += H[r][1];
            y_out[3u * (size_t)i3 + r] += H[r][2];
        }
    }
    if (alpha_m > 0.0 && mass != NULL) {
        for (uint32_t v = 0u; v < nv; v++) {
            double w = alpha_m * (double)mass[v];
            y_out[3u * (size_t)v + 0u] += w * u[3u * (size_t)v + 0u];
            y_out[3u * (size_t)v + 1u] += w * u[3u * (size_t)v + 1u];
            y_out[3u * (size_t)v + 2u] += w * u[3u * (size_t)v + 2u];
        }
    }
}

static void check_vec_strict(const float *got, const double *ref, size_t n,
                             double rel_tol, double abs_scale_tol, int *pass,
                             double *rel_out, double *abs_out)
{
    double num = 0.0, den = 0.0, mabs = 0.0, rmax = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i])) {
            *pass = 0;
            *rel_out = INFINITY;
            *abs_out = INFINITY;
            return;
        }
        double d = (double)got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
        double ad = fabs(d);
        if (ad > mabs) mabs = ad;
        double ar = fabs(ref[i]);
        if (ar > rmax) rmax = ar;
    }
    double rl2 = den > 0.0 ? sqrt(num / den) : sqrt(num);
    *rel_out = rl2;
    *abs_out = mabs;
    *pass = (rl2 <= rel_tol) && (mabs <= abs_scale_tol * (rmax + 1.0));
}

// ---------------------------------------------------------------------------
// Zero-Malloc GCD PCG & Explicit Verlet Baselines + MPSGraph Neo-Hookean
// ---------------------------------------------------------------------------

static void gcd_pcg_run(const gcd_bbox_ws *ws, uint32_t nv,
                        const uint32_t *tets, const float *dm_inv,
                        const float *vol, const float *mass, float alpha_m,
                        float mu, float lam, const uint8_t *fixed,
                        const float *rhs, const float *diag_inv,
                        uint32_t max_iters, double rtol, float *u_out,
                        float *r_buf, float *z_buf, float *p_buf, float *q_buf)
{
    const size_t n3 = (size_t)nv * 3u;
    memset(u_out, 0, n3 * sizeof(float));
    double pr2_arr[FEMVS_CPU_THREADS], prz_arr[FEMVS_CPU_THREADS];
    double *pr2 = pr2_arr;
    double *prz = prz_arr;
    dispatch_apply(
        ws->n_parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t t) {
            uint32_t lo = (uint32_t)(((uint64_t)nv * t) / ws->n_parts);
            uint32_t hi = (uint32_t)(((uint64_t)nv * (t + 1u)) / ws->n_parts);
            double a = 0.0, b = 0.0;
            for (uint32_t v = lo; v < hi; v++) {
                size_t k = (size_t)v * 3u;
                if (fixed[v] != 0u) {
                    r_buf[k] = r_buf[k + 1u] = r_buf[k + 2u] = 0.0f;
                    z_buf[k] = z_buf[k + 1u] = z_buf[k + 2u] = 0.0f;
                    p_buf[k] = p_buf[k + 1u] = p_buf[k + 2u] = 0.0f;
                    continue;
                }
                float r0 = rhs[k], r1 = rhs[k + 1u], r2v = rhs[k + 2u];
                r_buf[k] = r0; r_buf[k + 1u] = r1; r_buf[k + 2u] = r2v;
                const float *D = diag_inv + (size_t)v * 9u;
                float z0 = fmaf(D[0], r0, fmaf(D[1], r1, D[2] * r2v));
                float z1 = fmaf(D[3], r0, fmaf(D[4], r1, D[5] * r2v));
                float z2 = fmaf(D[6], r0, fmaf(D[7], r1, D[8] * r2v));
                z_buf[k] = p_buf[k] = z0;
                z_buf[k + 1u] = p_buf[k + 1u] = z1;
                z_buf[k + 2u] = p_buf[k + 2u] = z2;
                a += (double)r0 * r0 + (double)r1 * r1 + (double)r2v * r2v;
                b += (double)r0 * z0 + (double)r1 * z1 + (double)r2v * z2;
            }
            pr2[t] = a;
            prz[t] = b;
        });
    double r2 = 0.0, rz = 0.0;
    for (uint32_t t = 0u; t < ws->n_parts; t++) { r2 += pr2[t]; rz += prz[t]; }
    double tol2 = rtol * rtol * r2;
    if (r2 == 0.0 || r2 <= tol2) return;

    for (uint32_t it = 0u; it < max_iters; it++) {
        gcd_stiff_run(ws, nv, p_buf, tets, dm_inv, vol, mass, alpha_m, mu, lam,
                      q_buf);
        dispatch_apply(
            ws->n_parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t t) {
                uint32_t lo = (uint32_t)(((uint64_t)nv * t) / ws->n_parts);
                uint32_t hi = (uint32_t)(((uint64_t)nv * (t + 1u)) / ws->n_parts);
                double s = 0.0;
                for (uint32_t v = lo; v < hi; v++) {
                    size_t k = (size_t)v * 3u;
                    if (fixed[v] != 0u) {
                        q_buf[k] = q_buf[k + 1u] = q_buf[k + 2u] = 0.0f;
                        continue;
                    }
                    s += (double)p_buf[k] * q_buf[k] +
                         (double)p_buf[k + 1u] * q_buf[k + 1u] +
                         (double)p_buf[k + 2u] * q_buf[k + 2u];
                }
                pr2[t] = s;
            });
        double pq = 0.0;
        for (uint32_t t = 0u; t < ws->n_parts; t++) pq += pr2[t];
        if (!(pq > 0.0)) break;
        const float alpha = (float)(rz / pq);
        dispatch_apply(
            ws->n_parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t t) {
                uint32_t lo = (uint32_t)(((uint64_t)nv * t) / ws->n_parts);
                uint32_t hi = (uint32_t)(((uint64_t)nv * (t + 1u)) / ws->n_parts);
                double a = 0.0, b = 0.0;
                for (uint32_t v = lo; v < hi; v++) {
                    if (fixed[v] != 0u) continue;
                    size_t k = (size_t)v * 3u;
                    u_out[k] = fmaf(alpha, p_buf[k], u_out[k]);
                    u_out[k + 1u] = fmaf(alpha, p_buf[k + 1u], u_out[k + 1u]);
                    u_out[k + 2u] = fmaf(alpha, p_buf[k + 2u], u_out[k + 2u]);
                    float r0 = fmaf(-alpha, q_buf[k], r_buf[k]);
                    float r1 = fmaf(-alpha, q_buf[k + 1u], r_buf[k + 1u]);
                    float r2v = fmaf(-alpha, q_buf[k + 2u], r_buf[k + 2u]);
                    r_buf[k] = r0; r_buf[k + 1u] = r1; r_buf[k + 2u] = r2v;
                    const float *D = diag_inv + (size_t)v * 9u;
                    float z0 = fmaf(D[0], r0, fmaf(D[1], r1, D[2] * r2v));
                    float z1 = fmaf(D[3], r0, fmaf(D[4], r1, D[5] * r2v));
                    float z2 = fmaf(D[6], r0, fmaf(D[7], r1, D[8] * r2v));
                    z_buf[k] = z0; z_buf[k + 1u] = z1; z_buf[k + 2u] = z2;
                    a += (double)r0 * r0 + (double)r1 * r1 + (double)r2v * r2v;
                    b += (double)r0 * z0 + (double)r1 * z1 + (double)r2v * z2;
                }
                pr2[t] = a;
                prz[t] = b;
            });
        double r2n = 0.0, rzn = 0.0;
        for (uint32_t t = 0u; t < ws->n_parts; t++) { r2n += pr2[t]; rzn += prz[t]; }
        if (r2n <= tol2) break;
        const float beta = (rz > 0.0) ? (float)(rzn / rz) : 0.0f;
        rz = rzn;
        if (it + 1u < max_iters) {
            dispatch_apply(
                ws->n_parts,
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                ^(size_t t) {
                    size_t lo = (n3 * t) / ws->n_parts;
                    size_t hi = (n3 * (t + 1u)) / ws->n_parts;
                    for (size_t i = lo; i < hi; i++) {
                        p_buf[i] = fmaf(beta, p_buf[i], z_buf[i]);
                    }
                });
        }
    }
}

static void gcd_explicit_verlet_run(
    const gcd_bbox_ws *ws, uint32_t nv, const uint32_t *tets,
    const float *dm_inv, const float *vol, const float *mass,
    const uint8_t *fixed, float mu, float lam, float dt, float damp, float gy,
    uint32_t n_steps, float *x_io, float *v_io, float *f_buf)
{
    gcd_nh_run(ws, nv, x_io, tets, dm_inv, vol, mu, lam, f_buf, 0);
    const float hdt = 0.5f * dt;
    for (uint32_t s = 0u; s < n_steps; s++) {
        dispatch_apply(
            ws->n_parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t t) {
                uint32_t lo = (uint32_t)(((uint64_t)nv * t) / ws->n_parts);
                uint32_t hi = (uint32_t)(((uint64_t)nv * (t + 1u)) / ws->n_parts);
                for (uint32_t i = lo; i < hi; i++) {
                    size_t k = (size_t)i * 3u;
                    if (fixed[i] != 0u) {
                        v_io[k] = v_io[k + 1u] = v_io[k + 2u] = 0.0f;
                        continue;
                    }
                    float im = mass[i] > 0.0f ? (1.0f / mass[i]) : 0.0f;
                    float vx = fmaf(hdt, im * f_buf[k], v_io[k]);
                    float vy = fmaf(hdt, fmaf(im, f_buf[k + 1u], gy), v_io[k + 1u]);
                    float vz = fmaf(hdt, im * f_buf[k + 2u], v_io[k + 2u]);
                    v_io[k] = vx; v_io[k + 1u] = vy; v_io[k + 2u] = vz;
                    x_io[k] = fmaf(dt, vx, x_io[k]);
                    x_io[k + 1u] = fmaf(dt, vy, x_io[k + 1u]);
                    x_io[k + 2u] = fmaf(dt, vz, x_io[k + 2u]);
                }
            });
        gcd_nh_run(ws, nv, x_io, tets, dm_inv, vol, mu, lam, f_buf, 0);
        dispatch_apply(
            ws->n_parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t t) {
                uint32_t lo = (uint32_t)(((uint64_t)nv * t) / ws->n_parts);
                uint32_t hi = (uint32_t)(((uint64_t)nv * (t + 1u)) / ws->n_parts);
                for (uint32_t i = lo; i < hi; i++) {
                    size_t k = (size_t)i * 3u;
                    if (fixed[i] != 0u) {
                        v_io[k] = v_io[k + 1u] = v_io[k + 2u] = 0.0f;
                        continue;
                    }
                    float im = mass[i] > 0.0f ? (1.0f / mass[i]) : 0.0f;
                    v_io[k] = damp * fmaf(hdt, im * f_buf[k], v_io[k]);
                    v_io[k + 1u] = damp * fmaf(hdt, fmaf(im, f_buf[k + 1u], gy),
                                               v_io[k + 1u]);
                    v_io[k + 2u] = damp * fmaf(hdt, im * f_buf[k + 2u],
                                               v_io[k + 2u]);
                }
            });
    }
}

typedef struct mpsg_nh_ctx {
    MPSGraph *graph;
    MPSGraphTensor *t_x;
    MPSGraphTensor *t_f_out;
    MPSGraphTensor *t_e_out;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    MPSGraphTensorData *td_x;
    id<MTLBuffer> x_buf;
    id<MTLBuffer> f_buf;
    id<MTLBuffer> e_buf;
    MPSGraphTensorData *td_f;
    MPSGraphTensorData *td_e;
} mpsg_nh_ctx;

static MPSGraphTensor *mps_cross3(MPSGraph *g, MPSGraphTensor *a,
                                  MPSGraphTensor *b)
{
    MPSGraphTensor *ax = [g sliceTensor:a dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *ay = [g sliceTensor:a dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *az = [g sliceTensor:a dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *bx = [g sliceTensor:b dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *by = [g sliceTensor:b dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *bz = [g sliceTensor:b dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *cx =
        [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ay
                                                           secondaryTensor:bz
                                                                      name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:az
                                                           secondaryTensor:by
                                                                      name:nil]
                                   name:nil];
    MPSGraphTensor *cy =
        [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:az
                                                           secondaryTensor:bx
                                                                      name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:ax
                                                           secondaryTensor:bz
                                                                      name:nil]
                                   name:nil];
    MPSGraphTensor *cz =
        [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ax
                                                           secondaryTensor:by
                                                                      name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:ay
                                                           secondaryTensor:bx
                                                                      name:nil]
                                   name:nil];
    return [g concatTensors:@[ cx, cy, cz ] dimension:1 name:nil];
}

static int build_mpsg_nh(mpsg_nh_ctx *m, uint32_t nv, uint32_t nt,
                         const float *x_in, const uint32_t *tets,
                         const float *dm_inv, const float *vol, float mu,
                         float lam)
{
    m->graph = nil;
    m->t_x = nil;
    m->t_f_out = nil;
    m->t_e_out = nil;
    m->ex_l1 = nil;
    m->ex_l0 = nil;
    m->td_x = nil;
    m->x_buf = nil;
    m->f_buf = nil;
    m->e_buf = nil;
    m->td_f = nil;
    m->td_e = nil;
    if (nt > FEMVS_MPSG_MAX_TETS) {
        return 0;
    }
    @autoreleasepool {
        MPSGraph *g = [[MPSGraph alloc] init];
        if (g == nil) return 0;

        NSNumber *n_nv = @(nv), *n_nt = @(nt);
        MPSGraphTensor *tx = [g placeholderWithShape:@[ n_nv, @3 ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"x"];
        // Constant topology & rest-pose tensors folded into the graph.
        int32_t *i0 = (int32_t *)malloc((size_t)nt * sizeof(int32_t));
        int32_t *i1 = (int32_t *)malloc((size_t)nt * sizeof(int32_t));
        int32_t *i2 = (int32_t *)malloc((size_t)nt * sizeof(int32_t));
        int32_t *i3 = (int32_t *)malloc((size_t)nt * sizeof(int32_t));
        int32_t *iall = (int32_t *)malloc((size_t)nt * 4u * sizeof(int32_t));
        if (!i0 || !i1 || !i2 || !i3 || !iall) {
            free(i0); free(i1); free(i2); free(i3); free(iall);
            return 0;
        }
        for (uint32_t e = 0u; e < nt; e++) {
            i0[e] = (int32_t)tets[4u * (size_t)e + 0u];
            i1[e] = (int32_t)tets[4u * (size_t)e + 1u];
            i2[e] = (int32_t)tets[4u * (size_t)e + 2u];
            i3[e] = (int32_t)tets[4u * (size_t)e + 3u];
            iall[e] = i0[e];
            iall[(size_t)nt + e] = i1[e];
            iall[2u * (size_t)nt + e] = i2[e];
            iall[3u * (size_t)nt + e] = i3[e];
        }
        MPSGraphTensor *ti0 =
            [g constantWithData:[NSData dataWithBytes:i0
                                               length:(size_t)nt * 4u]
                          shape:@[ n_nt ]
                       dataType:MPSDataTypeInt32];
        MPSGraphTensor *ti1 =
            [g constantWithData:[NSData dataWithBytes:i1
                                               length:(size_t)nt * 4u]
                          shape:@[ n_nt ]
                       dataType:MPSDataTypeInt32];
        MPSGraphTensor *ti2 =
            [g constantWithData:[NSData dataWithBytes:i2
                                               length:(size_t)nt * 4u]
                          shape:@[ n_nt ]
                       dataType:MPSDataTypeInt32];
        MPSGraphTensor *ti3 =
            [g constantWithData:[NSData dataWithBytes:i3
                                               length:(size_t)nt * 4u]
                          shape:@[ n_nt ]
                       dataType:MPSDataTypeInt32];
        MPSGraphTensor *tiall =
            [g constantWithData:[NSData dataWithBytes:iall
                                               length:(size_t)nt * 16u]
                          shape:@[ @(4u * nt), @1 ]
                       dataType:MPSDataTypeInt32];
        free(i0); free(i1); free(i2); free(i3); free(iall);

        MPSGraphTensor *tdm =
            [g constantWithData:[NSData dataWithBytes:dm_inv
                                               length:(size_t)nt * 36u]
                          shape:@[ n_nt, @3, @3 ]
                       dataType:MPSDataTypeFloat32];
        MPSGraphTensor *tdmT =
            [g transposeTensor:tdm dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *tvol =
            [g constantWithData:[NSData dataWithBytes:vol
                                               length:(size_t)nt * 4u]
                          shape:@[ n_nt, @1, @1 ]
                       dataType:MPSDataTypeFloat32];

        MPSGraphTensor *p0 = [g gatherWithUpdatesTensor:tx
                                          indicesTensor:ti0
                                                   axis:0
                                        batchDimensions:0
                                                   name:nil];
        MPSGraphTensor *d1 = [g subtractionWithPrimaryTensor:
                                    [g gatherWithUpdatesTensor:tx
                                                 indicesTensor:ti1
                                                          axis:0
                                               batchDimensions:0
                                                          name:nil]
                                             secondaryTensor:p0
                                                        name:nil];
        MPSGraphTensor *d2 = [g subtractionWithPrimaryTensor:
                                    [g gatherWithUpdatesTensor:tx
                                                 indicesTensor:ti2
                                                          axis:0
                                               batchDimensions:0
                                                          name:nil]
                                             secondaryTensor:p0
                                                        name:nil];
        MPSGraphTensor *d3 = [g subtractionWithPrimaryTensor:
                                    [g gatherWithUpdatesTensor:tx
                                                 indicesTensor:ti3
                                                          axis:0
                                               batchDimensions:0
                                                          name:nil]
                                             secondaryTensor:p0
                                                        name:nil];
        MPSGraphTensor *Ds =
            [g stackTensors:@[ d1, d2, d3 ] axis:2 name:nil]; // [nt, 3, 3]
        MPSGraphTensor *F = [g matrixMultiplicationWithPrimaryTensor:Ds
                                                     secondaryTensor:tdm
                                                                name:nil];
        MPSGraphTensor *fc0 =
            [g reshapeTensor:[g sliceTensor:F dimension:2 start:0 length:1 name:nil]
                   withShape:@[ n_nt, @3 ]
                        name:nil];
        MPSGraphTensor *fc1 =
            [g reshapeTensor:[g sliceTensor:F dimension:2 start:1 length:1 name:nil]
                   withShape:@[ n_nt, @3 ]
                        name:nil];
        MPSGraphTensor *fc2 =
            [g reshapeTensor:[g sliceTensor:F dimension:2 start:2 length:1 name:nil]
                   withShape:@[ n_nt, @3 ]
                        name:nil];
        MPSGraphTensor *c0 = mps_cross3(g, fc1, fc2);
        MPSGraphTensor *c1 = mps_cross3(g, fc2, fc0);
        MPSGraphTensor *c2 = mps_cross3(g, fc0, fc1);
        MPSGraphTensor *cof = [g stackTensors:@[ c0, c1, c2 ] axis:2 name:nil];

        MPSGraphTensor *J =
            [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:fc0
                                                         secondaryTensor:c0
                                                                    name:nil]
                                 axes:@[ @1 ]
                                 name:nil]; // [nt, 1]
        MPSGraphTensor *one = [g constantWithScalar:1.0
                                           dataType:MPSDataTypeFloat32];
        MPSGraphTensor *jm1 = [g subtractionWithPrimaryTensor:J
                                              secondaryTensor:one
                                                         name:nil];
        MPSGraphTensor *tmu = [g constantWithScalar:(double)mu
                                           dataType:MPSDataTypeFloat32];
        MPSGraphTensor *tlamt = [g constantWithScalar:(double)(lam + mu)
                                             dataType:MPSDataTypeFloat32];
        MPSGraphTensor *sc =
            [g reshapeTensor:[g subtractionWithPrimaryTensor:
                                    [g multiplicationWithPrimaryTensor:tlamt
                                                       secondaryTensor:jm1
                                                                  name:nil]
                                             secondaryTensor:tmu
                                                        name:nil]
                   withShape:@[ n_nt, @1, @1 ]
                        name:nil];
        MPSGraphTensor *P =
            [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tmu
                                                            secondaryTensor:F
                                                                       name:nil]
                         secondaryTensor:[g multiplicationWithPrimaryTensor:sc
                                                            secondaryTensor:cof
                                                                       name:nil]
                                    name:nil];
        MPSGraphTensor *nvol = [g negativeWithTensor:tvol name:nil];
        MPSGraphTensor *H =
            [g multiplicationWithPrimaryTensor:nvol
                               secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:P
                                                                        secondaryTensor:tdmT
                                                                                   name:nil]
                                          name:nil]; // [nt, 3, 3]
        MPSGraphTensor *f1 =
            [g reshapeTensor:[g sliceTensor:H dimension:2 start:0 length:1 name:nil]
                   withShape:@[ n_nt, @3 ]
                        name:nil];
        MPSGraphTensor *f2 =
            [g reshapeTensor:[g sliceTensor:H dimension:2 start:1 length:1 name:nil]
                   withShape:@[ n_nt, @3 ]
                        name:nil];
        MPSGraphTensor *f3 =
            [g reshapeTensor:[g sliceTensor:H dimension:2 start:2 length:1 name:nil]
                   withShape:@[ n_nt, @3 ]
                        name:nil];
        MPSGraphTensor *f0 =
            [g negativeWithTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:f1
                                                                            secondaryTensor:f2
                                                                                       name:nil]
                                               secondaryTensor:f3
                                                          name:nil]
                             name:nil];
        MPSGraphTensor *fall =
            [g concatTensors:@[ f0, f1, f2, f3 ] dimension:0 name:nil];
        MPSGraphTensor *zeros = [g constantWithScalar:0.0
                                                shape:@[ n_nv, @3 ]
                                             dataType:MPSDataTypeFloat32];
        MPSGraphTensor *f_out =
            [g scatterNDWithDataTensor:zeros
                         updatesTensor:fall
                         indicesTensor:tiall
                       batchDimensions:0
                                  mode:MPSGraphScatterModeAdd
                                  name:@"f_out"];

        // Elastic energy scalar [1]
        MPSGraphTensor *ic =
            [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:F
                                                         secondaryTensor:F
                                                                    name:nil]
                                 axes:@[ @1, @2 ]
                                 name:nil]; // [nt, 1, 1]
        MPSGraphTensor *ic2 = [g reshapeTensor:ic withShape:@[ n_nt, @1 ] name:nil];
        MPSGraphTensor *half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *three = [g constantWithScalar:3.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *term1 =
            [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:half
                                                                  secondaryTensor:tmu
                                                                             name:nil]
                               secondaryTensor:[g subtractionWithPrimaryTensor:ic2
                                                               secondaryTensor:three
                                                                          name:nil]
                                          name:nil];
        MPSGraphTensor *term2 = [g multiplicationWithPrimaryTensor:tmu
                                                   secondaryTensor:jm1
                                                              name:nil];
        MPSGraphTensor *term3 =
            [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:half
                                                                  secondaryTensor:tlamt
                                                                             name:nil]
                               secondaryTensor:[g multiplicationWithPrimaryTensor:jm1
                                                                  secondaryTensor:jm1
                                                                             name:nil]
                                          name:nil];
        MPSGraphTensor *psi =
            [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:term1
                                                         secondaryTensor:term2
                                                                    name:nil]
                         secondaryTensor:term3
                                    name:nil];
        MPSGraphTensor *vol2 = [g reshapeTensor:tvol withShape:@[ n_nt, @1 ] name:nil];
        MPSGraphTensor *e_out =
            [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:vol2
                                                                          secondaryTensor:psi
                                                                                     name:nil]
                                                  axes:@[ @0, @1 ]
                                                  name:nil]
                   withShape:@[ @1 ]
                        name:@"e_out"];

        m->x_buf = alloc_shared((size_t)nv * 3u * sizeof(float));
        m->f_buf = alloc_shared((size_t)nv * 3u * sizeof(float));
        m->e_buf = alloc_shared(sizeof(float));
        if (m->x_buf == nil || m->f_buf == nil || m->e_buf == nil) return 0;
        memcpy(m->x_buf.contents, x_in, (size_t)nv * 3u * sizeof(float));

        m->td_x = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->x_buf
                                                          shape:@[ n_nv, @3 ]
                                                       dataType:MPSDataTypeFloat32];
        m->td_f = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->f_buf
                                                          shape:@[ n_nv, @3 ]
                                                       dataType:MPSDataTypeFloat32];
        m->td_e = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->e_buf
                                                          shape:@[ @1 ]
                                                       dataType:MPSDataTypeFloat32];

        MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_fvs_dev];
        MPSGraphShapedType *stx =
            [[MPSGraphShapedType alloc] initWithShape:@[ n_nv, @3 ]
                                             dataType:MPSDataTypeFloat32];
        MPSGraphCompilationDescriptor *cd1 =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd1.optimizationLevel = MPSGraphOptimizationLevel1;
        MPSGraphCompilationDescriptor *cd0 =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd0.optimizationLevel = MPSGraphOptimizationLevel0;

        m->ex_l1 = [g compileWithDevice:mdev
                                  feeds:@{tx : stx}
                          targetTensors:@[ f_out, e_out ]
                       targetOperations:nil
                  compilationDescriptor:cd1];
        m->ex_l0 = [g compileWithDevice:mdev
                                  feeds:@{tx : stx}
                          targetTensors:@[ f_out, e_out ]
                       targetOperations:nil
                  compilationDescriptor:cd0];

        m->graph = g;
        m->t_x = tx;
        m->t_f_out = f_out;
        m->t_e_out = e_out;
        return 1;
    }
}

static bm_status run_mpsg_nh_once(mpsg_nh_ctx *m, femvs_cand cand)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_fvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        if (cand == FC_MPSG_EX_L1 || cand == FC_MPSG_EX_L0) {
            MPSGraphExecutable *ex =
                (cand == FC_MPSG_EX_L1) ? m->ex_l1 : m->ex_l0;
            if (ex == nil) return BM_ERR_UNSUPPORTED;
            MPSGraphExecutableExecutionDescriptor *ed =
                [[MPSGraphExecutableExecutionDescriptor alloc] init];
            [ex encodeToCommandBuffer:mcb
                          inputsArray:@[ m->td_x ]
                         resultsArray:@[ m->td_f, m->td_e ]
                  executionDescriptor:ed];
        } else {
            MPSGraphExecutionDescriptor *ed =
                [[MPSGraphExecutionDescriptor alloc] init];
            MPSGraphCompilationDescriptor *cd =
                [[MPSGraphCompilationDescriptor alloc] init];
            cd.optimizationLevel = (cand == FC_MPSG_L1)
                                       ? MPSGraphOptimizationLevel1
                                       : MPSGraphOptimizationLevel0;
            ed.compilationDescriptor = cd;
            [m->graph encodeToCommandBuffer:mcb
                                      feeds:@{m->t_x : m->td_x}
                           targetOperations:nil
                          resultsDictionary:@{
                              m->t_f_out : m->td_f,
                              m->t_e_out : m->td_e
                          }
                        executionDescriptor:ed];
        }
        return wait_mps_cb(mcb, 1);
    }
}

// ---------------------------------------------------------------------------
// Head-to-Head Pair State, Sampler, Release, & Prepare
// ---------------------------------------------------------------------------

typedef struct femvs_state {
    femvs_kind kind;
    uint32_t nx, ny, nz, n_steps;
    uint32_t nv, nt;
    float mu, lam, alpha_m, rho, dt, damp, gy;
    uint32_t pcg_max_iters;
    double pcg_rtol;

    bm_gpu_fem *ours_ctx;
    bm_fem_tet_coloring ours_col;
    int use_coloring;

    // Shared mesh + ours buffers
    id<MTLBuffer> x_buf;
    id<MTLBuffer> v_buf;
    id<MTLBuffer> tets_buf;
    id<MTLBuffer> dm_buf;
    id<MTLBuffer> vol_buf;
    id<MTLBuffer> mass_buf;
    id<MTLBuffer> fixed_buf;
    id<MTLBuffer> rhs_buf;
    id<MTLBuffer> diag_buf;
    id<MTLBuffer> out_buf;
    float *x_init;
    float *v_init;
    double ours_last_e;
    uint32_t ours_pcg_iters;

    // Base inputs/outputs/scratch (100% pre-allocated, zero malloc in sample!)
    float *base_x;
    float *base_v;
    float *base_out;
    float *base_f_tmp;
    float *base_r;
    float *base_z;
    float *base_p;
    float *base_q;
    uint32_t *base_tets;
    float *base_dm;
    float *base_vol;
    float *base_mass;
    uint8_t *base_fixed;
    float *base_rhs;
    float *base_diag;
    gcd_bbox_ws gcd10;
    gcd_bbox_ws gcd1;

    // Accelerate Sparse BLAS (stiffness & PCG)
    long *sym_cs;
    int *sym_ri;
    float *sym_val;
    long *ord_cs;
    int *ord_ri;
    float *ord_val;
    SparseMatrix_Float sp_sym;
    SparseMatrix_Float sp_ord;
    SparseOpaquePreconditioner_Float pre_sym;
    SparseOpaquePreconditioner_Float pre_ord;
    int has_sym;
    int has_ord;
    int has_pre_sym;
    int has_pre_ord;

    // MPSGraph (Neo-Hookean)
    mpsg_nh_ctx mpsg;
    int has_mpsg;

    femvs_cand base_cand;
} femvs_state;

static bm_status run_ours_once(femvs_state *st, bm_fem_pcg_info *pcg_info)
{
    const bm_fem_material mat = {.mu = st->mu, .lambda = st->lam};
    const bm_fem_tet_coloring *col = st->use_coloring ? &st->ours_col : NULL;
    if (st->kind == FVS_GPU_NH || st->kind == FVS_HETERO_NH) {
        return bm_gpu_fem_tet_neohookean_f32(
            st->ours_ctx, st->nv, st->nt, (__bridge void *)st->x_buf,
            (__bridge void *)st->tets_buf, (__bridge void *)st->dm_buf,
            (__bridge void *)st->vol_buf, &mat, NULL, col,
            (__bridge void *)st->out_buf, &st->ours_last_e, NULL, NULL);
    }
    if (st->kind == FVS_GPU_STIFF || st->kind == FVS_HETERO_STIFF) {
        return bm_gpu_fem_tet_stiffness_f32(
            st->ours_ctx, st->nv, st->nt, (__bridge void *)st->x_buf,
            (__bridge void *)st->tets_buf, (__bridge void *)st->dm_buf,
            (__bridge void *)st->vol_buf, (__bridge void *)st->mass_buf,
            st->alpha_m, &mat, NULL, col, (__bridge void *)st->out_buf, NULL,
            NULL);
    }
    if (st->kind == FVS_GPU_PCG) {
        bm_fem_pcg_params pp = {.mu = st->mu,
                                .lambda = st->lam,
                                .alpha_m = st->alpha_m,
                                .max_iters = st->pcg_max_iters,
                                .rtol = st->pcg_rtol,
                                .threads = 0u,
                                .flags = 0u};
        return bm_gpu_fem_tet_pcg_solve_f32(
            st->ours_ctx, st->nv, st->nt, (__bridge void *)st->tets_buf,
            (__bridge void *)st->dm_buf, (__bridge void *)st->vol_buf,
            (__bridge void *)st->mass_buf, NULL, (__bridge void *)st->fixed_buf,
            NULL, (__bridge void *)st->rhs_buf, (__bridge void *)st->diag_buf,
            col, (__bridge void *)st->out_buf, &pp, pcg_info);
    }
    bm_fem_explicit_params ep = {.mu = st->mu,
                                 .lambda = st->lam,
                                 .dt = st->dt,
                                 .damping = 0.0f,
                                 .gx = 0.0f,
                                 .gy = st->gy,
                                 .gz = 0.0f,
                                 .n_steps = st->n_steps,
                                 .threads = 0u,
                                 .flags = BM_FEM_EXPLICIT_VERLET};
    return bm_gpu_fem_tet_explicit_steps_f32(
        st->ours_ctx, st->nv, st->nt, (__bridge void *)st->tets_buf,
        (__bridge void *)st->dm_buf, (__bridge void *)st->vol_buf,
        (__bridge void *)st->mass_buf, NULL, (__bridge void *)st->fixed_buf,
        NULL, col, (__bridge void *)st->x_buf, (__bridge void *)st->v_buf, NULL,
        &ep, NULL);
}

static bm_status run_base_cand(femvs_state *st, femvs_cand cand, double *e_out)
{
    if (e_out) *e_out = 0.0;
    if (st->kind == FVS_GPU_NH || st->kind == FVS_HETERO_NH) {
        if (cand == FC_GCD_10C) {
            double e = gcd_nh_run(&st->gcd10, st->nv, st->base_x, st->base_tets,
                                  st->base_dm, st->base_vol, st->mu, st->lam,
                                  st->base_out, 1);
            if (e_out) *e_out = e;
            return BM_OK;
        }
        bm_status s = run_mpsg_nh_once(&st->mpsg, cand);
        if (s == BM_OK && e_out != NULL) {
            *e_out = (double)((const float *)st->mpsg.e_buf.contents)[0];
        }
        return s;
    }
    if (st->kind == FVS_GPU_STIFF || st->kind == FVS_HETERO_STIFF) {
        if (cand == FC_GCD_10C) {
            gcd_stiff_run(&st->gcd10, st->nv, st->base_x, st->base_tets,
                          st->base_dm, st->base_vol, st->base_mass, st->alpha_m,
                          st->mu, st->lam, st->base_out);
            return BM_OK;
        }
        DenseVector_Float dx = {.count = (int)(st->nv * 3u),
                                .data = st->base_x};
        DenseVector_Float dy = {.count = (int)(st->nv * 3u),
                                .data = st->base_out};
        if (cand == FC_ACC_SYM) {
            SparseMultiply(st->sp_sym, dx, dy);
        } else {
            SparseMultiply(st->sp_ord, dx, dy);
        }
        return BM_OK;
    }
    if (st->kind == FVS_GPU_PCG) {
        if (cand == FC_GCD_10C) {
            gcd_pcg_run(&st->gcd10, st->nv, st->base_tets, st->base_dm,
                        st->base_vol, st->base_mass, st->alpha_m, st->mu,
                        st->lam, st->base_fixed, st->base_rhs, st->base_diag,
                        st->pcg_max_iters, st->pcg_rtol, st->base_out,
                        st->base_r, st->base_z, st->base_p, st->base_q);
            return BM_OK;
        }
        SparseCGOptions opts;
        memset(&opts, 0, sizeof opts);
        opts.reportError = silent_sparse_err;
        opts.maxIterations = (int)st->pcg_max_iters;
        opts.atol = 0.0;
        opts.rtol = st->pcg_rtol;
        SparseIterativeMethod meth = SparseConjugateGradient(opts);
        DenseVector_Float db = {.count = (int)(st->nv * 3u),
                                .data = st->base_rhs};
        DenseVector_Float du = {.count = (int)(st->nv * 3u),
                                .data = st->base_out};
        SparseIterativeStatus_t ast =
            (cand == FC_ACC_SYM)
                ? SparseSolve(meth, st->sp_sym, db, du, st->pre_sym)
                : SparseSolve(meth, st->sp_ord, db, du, st->pre_ord);
        return ast == SparseIterativeConverged ? BM_OK : BM_ERR_MISMATCH;
    }
    if (cand == FC_GCD_10C) {
        gcd_explicit_verlet_run(&st->gcd10, st->nv, st->base_tets, st->base_dm,
                                st->base_vol, st->base_mass, st->base_fixed,
                                st->mu, st->lam, st->dt, st->damp, st->gy,
                                st->n_steps, st->base_x, st->base_v,
                                st->base_f_tmp);
        return BM_OK;
    }
    gcd_explicit_verlet_run(&st->gcd1, st->nv, st->base_tets, st->base_dm,
                            st->base_vol, st->base_mass, st->base_fixed, st->mu,
                            st->lam, st->dt, st->damp, st->gy, st->n_steps,
                            st->base_x, st->base_v, st->base_f_tmp);
    return BM_OK;
}

static bm_status femvs_sample(void *vstate, int side, uint32_t calls,
                              uint64_t *ns)
{
    femvs_state *st = (femvs_state *)vstate;
    const size_t x_b = (size_t)st->nv * 3u * sizeof(float);
    uint64_t total = 0ull;
    for (uint32_t c = 0u; c < calls; c++) {
        if (side == VS_OURS) {
            if (st->kind == FVS_GPU_EXPLICIT) {
                // Restore initial (x, v) strictly outside timing.
                memcpy(st->x_buf.contents, st->x_init, x_b);
                memcpy(st->v_buf.contents, st->v_init, x_b);
            } else if (st->kind == FVS_GPU_PCG) {
                memset(st->out_buf.contents, 0, x_b);
            }
            const uint64_t t0 = bm_cpu_now_ns();
            bm_status s = run_ours_once(st, NULL);
            const uint64_t t1 = bm_cpu_now_ns();
            if (s != BM_OK) return s;
            total += (t1 - t0);
        } else {
            if (st->kind == FVS_GPU_EXPLICIT) {
                memcpy(st->base_x, st->x_init, x_b);
                memcpy(st->base_v, st->v_init, x_b);
            } else if (st->kind == FVS_GPU_PCG) {
                memset(st->base_out, 0, x_b);
            }
            const uint64_t t0 = bm_cpu_now_ns();
            bm_status s = run_base_cand(st, st->base_cand, NULL);
            const uint64_t t1 = bm_cpu_now_ns();
            if (s != BM_OK) return s;
            total += (t1 - t0);
        }
    }
    *ns = total;
    return BM_OK;
}

static void femvs_release(void *vstate)
{
    femvs_state *st = (femvs_state *)vstate;
    if (st == NULL) return;
    if (st->has_pre_sym) SparseCleanup(st->pre_sym);
    if (st->has_pre_ord) SparseCleanup(st->pre_ord);
    bm_fem_tet_coloring_free(&st->ours_col);
    bm_gpu_fem_free(st->ours_ctx);
    st->x_buf = nil;
    st->v_buf = nil;
    st->tets_buf = nil;
    st->dm_buf = nil;
    st->vol_buf = nil;
    st->mass_buf = nil;
    st->fixed_buf = nil;
    st->rhs_buf = nil;
    st->diag_buf = nil;
    st->out_buf = nil;
    st->mpsg.graph = nil;
    st->mpsg.t_x = nil;
    st->mpsg.t_f_out = nil;
    st->mpsg.t_e_out = nil;
    st->mpsg.ex_l1 = nil;
    st->mpsg.ex_l0 = nil;
    st->mpsg.td_x = nil;
    st->mpsg.td_f = nil;
    st->mpsg.td_e = nil;
    st->mpsg.x_buf = nil;
    st->mpsg.f_buf = nil;
    st->mpsg.e_buf = nil;
    free(st->x_init);
    free(st->v_init);
    free(st->base_x);
    free(st->base_v);
    free(st->base_out);
    free(st->base_f_tmp);
    free(st->base_r);
    free(st->base_z);
    free(st->base_p);
    free(st->base_q);
    free(st->base_tets);
    free(st->base_dm);
    free(st->base_vol);
    free(st->base_mass);
    free(st->base_fixed);
    free(st->base_rhs);
    free(st->base_diag);
    free(st->sym_cs);
    free(st->sym_ri);
    free(st->sym_val);
    free(st->ord_cs);
    free(st->ord_ri);
    free(st->ord_val);
    gcd_bbox_free(&st->gcd10);
    gcd_bbox_free(&st->gcd1);
    free(st);
}

static int parse_fem_kind(const char *name, femvs_kind *out)
{
    if (strcmp(name, "gpu.fem.neohookean.f32") == 0) {
        *out = FVS_GPU_NH; return 1;
    }
    if (strcmp(name, "fem.hetero.neohookean.f32") == 0) {
        *out = FVS_HETERO_NH; return 1;
    }
    if (strcmp(name, "gpu.fem.stiffness.f32") == 0) {
        *out = FVS_GPU_STIFF; return 1;
    }
    if (strcmp(name, "fem.hetero.stiffness.f32") == 0) {
        *out = FVS_HETERO_STIFF; return 1;
    }
    if (strcmp(name, "gpu.fem.pcg.f32") == 0) {
        *out = FVS_GPU_PCG; return 1;
    }
    if (strcmp(name, "gpu.fem.explicit.f32") == 0) {
        *out = FVS_GPU_EXPLICIT; return 1;
    }
    return 0;
}

static const char *cand_name(femvs_kind k, femvs_cand c)
{
    if (c == FC_GCD_10C) {
        if (k == FVS_GPU_NH || k == FVS_HETERO_NH) return "gcd.nh.10c";
        if (k == FVS_GPU_STIFF || k == FVS_HETERO_STIFF) return "gcd.stiff.10c";
        if (k == FVS_GPU_PCG) return "gcd.pcg.10c";
        return "gcd.exp.10c";
    }
    if (c == FC_CPU_1T) return "cpu.exp.1t";
    if (c == FC_MPSG_L1) return "mpsg.L1.ev";
    if (c == FC_MPSG_L0) return "mpsg.L0.ev";
    if (c == FC_MPSG_EX_L1) return "mpsg.exL1.ev";
    if (c == FC_MPSG_EX_L0) return "mpsg.exL0.ev";
    if (c == FC_ACC_SYM) {
        return k == FVS_GPU_PCG ? "acc.cg.sym" : "acc.spmv.sym";
    }
    return k == FVS_GPU_PCG ? "acc.cg.ord" : "acc.spmv.ord";
}

bm_status vs_fem_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    femvs_kind kind;
    if (!parse_fem_kind(request->name, &kind)) {
        snprintf(message, message_size, "unknown fem case: %s", request->name);
        return BM_ERR_ARG;
    }
    const int want_dims = (kind == FVS_GPU_EXPLICIT) ? 4 : 3;
    if (request->dim_count != want_dims) {
        snprintf(message, message_size, "%s expects %d dimensions",
                 request->name, want_dims);
        return BM_ERR_ARG;
    }
    const uint64_t nx64 = request->dims[0];
    const uint64_t ny64 = request->dims[1];
    const uint64_t nz64 = request->dims[2];
    const uint64_t steps64 =
        (kind == FVS_GPU_EXPLICIT) ? request->dims[3] : 1ull;
    if (nx64 < 2ull || ny64 < 2ull || nz64 < 2ull || nx64 > 256ull ||
        ny64 > 256ull || nz64 > 256ull || steps64 < 1ull || steps64 > 256ull) {
        snprintf(message, message_size, "FEM dimensions out of range");
        return BM_ERR_RANGE;
    }
    const uint64_t nv64 = (nx64 + 1ull) * (ny64 + 1ull) * (nz64 + 1ull);
    const uint64_t nt64 = 5ull * nx64 * ny64 * nz64;
    if (nv64 > (1ull << 24) || nt64 > (1ull << 26)) {
        snprintf(message, message_size, "FEM mesh exceeds element limit");
        return BM_ERR_RANGE;
    }
    // Enforce strict 24 GiB host RAM safety budget (6 GiB per case).
    const uint64_t est_ram = nt64 * 140ull + nv64 * 800ull;
    if (est_ram > FEMVS_MAX_RAM_BYTES) {
        snprintf(message, message_size,
                 "FEM problem exceeds 6 GiB memory budget");
        return BM_ERR_RANGE;
    }

    bm_status st_m = fvs_open_metal(message, message_size);
    if (st_m != BM_OK) return st_m;

    femvs_state *st = (femvs_state *)calloc(1u, sizeof(femvs_state));
    if (st == NULL) {
        snprintf(message, message_size, "out of memory allocating fem state");
        return BM_ERR_MEMORY;
    }
    st->kind = kind;
    st->nx = (uint32_t)nx64;
    st->ny = (uint32_t)ny64;
    st->nz = (uint32_t)nz64;
    st->n_steps = (uint32_t)steps64;
    st->nv = (uint32_t)nv64;
    st->nt = (uint32_t)nt64;
    st->mu = 10.0f;
    st->lam = 15.0f;
    st->rho = 1.0f;
    st->alpha_m = (kind == FVS_GPU_PCG) ? 0.0f : 1.0f;
    st->pcg_max_iters = 400u;
    st->pcg_rtol = 1e-4;
    const uint32_t nmax =
        (st->nx > st->ny ? (st->nx > st->nz ? st->nx : st->nz)
                         : (st->ny > st->nz ? st->ny : st->nz));
    const double cp = sqrt(((double)st->lam + 2.0 * (double)st->mu) / st->rho);
    st->dt = (float)(0.20 / ((double)nmax * cp));
    st->damp = 1.0f;
    st->gy = -9.8f;

    const bm_fem_mode mode =
        (kind == FVS_HETERO_NH || kind == FVS_HETERO_STIFF) ? BM_FEM_HETERO
                                                            : BM_FEM_GPU;
    bm_status cs = bm_gpu_fem_create((__bridge void *)g_fvs_dev,
                                     (__bridge void *)g_fvs_q, mode,
                                     &st->ours_ctx, message, message_size);
    if (cs != BM_OK) {
        femvs_release(st);
        return cs;
    }

    const size_t x_b = (size_t)st->nv * 3u * sizeof(float);
    const size_t t_b = (size_t)st->nt * 4u * sizeof(uint32_t);
    const size_t d_b = (size_t)st->nt * 9u * sizeof(float);
    const size_t v_b = (size_t)st->nt * sizeof(float);
    const size_t m_b = (size_t)st->nv * sizeof(float);
    const size_t di_b = (size_t)st->nv * 9u * sizeof(float);

    st->x_buf = alloc_shared(x_b);
    st->v_buf = alloc_shared(x_b);
    st->tets_buf = alloc_shared(t_b);
    st->dm_buf = alloc_shared(d_b);
    st->vol_buf = alloc_shared(v_b);
    st->mass_buf = alloc_shared(m_b);
    st->fixed_buf = alloc_shared(st->nv);
    st->rhs_buf = alloc_shared(x_b);
    st->diag_buf = alloc_shared(di_b);
    st->out_buf = alloc_shared(x_b);

    st->x_init = (float *)malloc(x_b);
    st->v_init = (float *)calloc(st->nv * 3u, sizeof(float));
    st->base_x = (float *)malloc(x_b);
    st->base_v = (float *)calloc(st->nv * 3u, sizeof(float));
    st->base_out = (float *)calloc(st->nv * 3u, sizeof(float));
    st->base_tets = (uint32_t *)malloc(t_b);
    st->base_dm = (float *)malloc(d_b);
    st->base_vol = (float *)malloc(v_b);
    st->base_mass = (float *)malloc(m_b);
    st->base_fixed = (uint8_t *)calloc(st->nv, 1u);
    st->base_rhs = (float *)calloc(st->nv * 3u, sizeof(float));
    st->base_diag = (float *)malloc(di_b);
    if (!st->x_buf || !st->v_buf || !st->tets_buf || !st->dm_buf ||
        !st->vol_buf || !st->mass_buf || !st->fixed_buf || !st->rhs_buf ||
        !st->diag_buf || !st->out_buf || !st->x_init || !st->v_init ||
        !st->base_x || !st->base_v || !st->base_out || !st->base_tets ||
        !st->base_dm || !st->base_vol || !st->base_mass || !st->base_fixed ||
        !st->base_rhs || !st->base_diag) {
        snprintf(message, message_size, "out of memory allocating FEM buffers");
        femvs_release(st);
        return BM_ERR_MEMORY;
    }

    float *x0 = (float *)malloc(x_b);
    if (!x0) {
        snprintf(message, message_size, "out of memory allocating x0");
        femvs_release(st);
        return BM_ERR_MEMORY;
    }
    build_cube_mesh(st->nx, st->ny, st->nz, x0, st->base_tets);
    bm_status ps = bm_cpu_fem_tet_prep_f32(st->nv, st->nt, x0, st->base_tets,
                                           st->rho, st->base_dm, st->base_vol,
                                           st->base_mass, NULL, NULL);
    if (ps != BM_OK) {
        free(x0);
        snprintf(message, message_size, "mesh prep failed (%d)", (int)ps);
        femvs_release(st);
        return ps;
    }

    uint64_t rng = 0x46454D313138ull ^ ((uint64_t)st->nt << 8);
    for (uint32_t i = 0u; i < st->nv; i++) {
        const float px = x0[3u * (size_t)i + 0u];
        const float py = x0[3u * (size_t)i + 1u];
        const float pz = x0[3u * (size_t)i + 2u];
        if (kind == FVS_GPU_PCG) {
            // Classic 3D static linear elasticity Dirichlet boundary-value cube
            // (all 6 exterior faces clamped, smooth interior body force rhs).
            if (px < 1e-6f || px > 1.0f - 1e-6f || py < 1e-6f ||
                py > 1.0f - 1e-6f || pz < 1e-6f || pz > 1.0f - 1e-6f) {
                st->base_fixed[i] = 1u;
            }
        } else if (pz < 1e-6f) {
            st->base_fixed[i] = 1u;
        }
        if (kind == FVS_GPU_NH || kind == FVS_HETERO_NH ||
            kind == FVS_GPU_EXPLICIT) {
            const float stretch = (kind == FVS_GPU_EXPLICIT) ? 0.04f : 0.08f;
            st->x_init[3u * (size_t)i + 0u] =
                px * (1.0f + stretch) + 0.03f * py +
                (float)(0.004 * rng_sym(&rng));
            st->x_init[3u * (size_t)i + 1u] =
                py * (1.0f - 0.5f * stretch) - 0.02f * pz +
                (float)(0.004 * rng_sym(&rng));
            st->x_init[3u * (size_t)i + 2u] =
                pz * (1.0f + 0.6f * stretch) + 0.02f * px +
                (float)(0.004 * rng_sym(&rng));
        } else {
            // Smooth + oscillatory displacement field u for K*u.
            st->x_init[3u * (size_t)i + 0u] =
                0.05f * sinf(3.14159f * px) * cosf(2.0f * py) +
                (float)(0.01 * rng_sym(&rng));
            st->x_init[3u * (size_t)i + 1u] =
                -0.04f * cosf(3.14159f * py) * pz +
                (float)(0.01 * rng_sym(&rng));
            st->x_init[3u * (size_t)i + 2u] =
                0.03f * sinf(2.5f * pz) + (float)(0.01 * rng_sym(&rng));
        }
        if (st->base_fixed[i] == 0u) {
            st->base_rhs[3u * (size_t)i + 0u] =
                st->base_mass[i] * (0.8f * sinf(3.14159f * px) + 0.2f);
            st->base_rhs[3u * (size_t)i + 1u] = -9.8f * st->base_mass[i];
            st->base_rhs[3u * (size_t)i + 2u] =
                st->base_mass[i] * (0.5f * cosf(3.14159f * py));
        }
    }
    free(x0);

    const bm_fem_material mat = {.mu = st->mu, .lambda = st->lam};
    bm_status ds = bm_cpu_fem_tet_diag_f32(
        st->nv, st->nt, st->base_tets, st->base_dm, st->base_vol, st->base_mass,
        st->alpha_m, &mat, NULL, NULL, st->base_diag, NULL);
    if (ds != BM_OK) {
        snprintf(message, message_size, "diag prep failed (%d)", (int)ds);
        femvs_release(st);
        return ds;
    }

    memcpy(st->x_buf.contents, st->x_init, x_b);
    memcpy(st->v_buf.contents, st->v_init, x_b);
    memcpy(st->tets_buf.contents, st->base_tets, t_b);
    memcpy(st->dm_buf.contents, st->base_dm, d_b);
    memcpy(st->vol_buf.contents, st->base_vol, v_b);
    memcpy(st->mass_buf.contents, st->base_mass, m_b);
    memcpy(st->fixed_buf.contents, st->base_fixed, st->nv);
    memcpy(st->rhs_buf.contents, st->base_rhs, x_b);
    memcpy(st->diag_buf.contents, st->base_diag, di_b);
    memcpy(st->base_x, st->x_init, x_b);
    memcpy(st->base_v, st->v_init, x_b);

    if (gcd_bbox_init(&st->gcd10, st->nv, st->nt, st->base_tets,
                      FEMVS_CPU_THREADS) != BM_OK ||
        gcd_bbox_init(&st->gcd1, st->nv, st->nt, st->base_tets, 1u) != BM_OK) {
        snprintf(message, message_size, "out of memory allocating GCD scratch");
        femvs_release(st);
        return BM_ERR_MEMORY;
    }
    if (kind == FVS_GPU_PCG) {
        st->base_r = (float *)malloc(x_b);
        st->base_z = (float *)malloc(x_b);
        st->base_p = (float *)malloc(x_b);
        st->base_q = (float *)malloc(x_b);
        if (!st->base_r || !st->base_z || !st->base_p || !st->base_q) {
            snprintf(message, message_size, "out of memory for GCD PCG");
            femvs_release(st);
            return BM_ERR_MEMORY;
        }
    }
    if (kind == FVS_GPU_EXPLICIT) {
        st->base_f_tmp = (float *)malloc(x_b);
        if (!st->base_f_tmp) {
            snprintf(message, message_size, "out of memory for GCD explicit");
            femvs_release(st);
            return BM_ERR_MEMORY;
        }
    }

    // Build Accelerate Sparse BLAS matrices for stiffness & PCG baselines!
    if (kind == FVS_GPU_STIFF || kind == FVS_HETERO_STIFF ||
        kind == FVS_GPU_PCG) {
        const uint8_t *fix_csc = (kind == FVS_GPU_PCG) ? st->base_fixed : NULL;
        bm_status as = assemble_global_csc(
            st->nx, st->ny, st->nz, st->nv, st->nt, st->base_tets, st->base_dm,
            st->base_vol, st->base_mass, st->alpha_m, st->mu, st->lam, fix_csc,
            &st->sym_cs, &st->sym_ri, &st->sym_val, &st->ord_cs, &st->ord_ri,
            &st->ord_val);
        if (as == BM_OK) {
            const int n3 = (int)(st->nv * 3u);
            SparseAttributes_t asy = {.kind = SparseSymmetric,
                                      .triangle = SparseLowerTriangle};
            SparseAttributes_t aor = {.kind = SparseOrdinary};
            st->sp_sym = (SparseMatrix_Float){
                .structure = {.rowCount = n3,
                              .columnCount = n3,
                              .columnStarts = st->sym_cs,
                              .rowIndices = st->sym_ri,
                              .attributes = asy,
                              .blockSize = 1},
                .data = st->sym_val};
            st->sp_ord = (SparseMatrix_Float){
                .structure = {.rowCount = n3,
                              .columnCount = n3,
                              .columnStarts = st->ord_cs,
                              .rowIndices = st->ord_ri,
                              .attributes = aor,
                              .blockSize = 1},
                .data = st->ord_val};
            st->has_sym = 1;
            st->has_ord = 1;
            if (kind == FVS_GPU_PCG) {
                st->pre_sym =
                    SparseCreatePreconditioner(SparsePreconditionerDiagonal,
                                               st->sp_sym);
                st->pre_ord =
                    SparseCreatePreconditioner(SparsePreconditionerDiagonal,
                                               st->sp_ord);
                st->has_pre_sym = 1;
                st->has_pre_ord = 1;
            }
        }
    }

    // Build MPSGraph Neo-Hookean candidate when inside memory budget.
    if (kind == FVS_GPU_NH || kind == FVS_HETERO_NH) {
        st->has_mpsg =
            build_mpsg_nh(&st->mpsg, st->nv, st->nt, st->x_init, st->base_tets,
                          st->base_dm, st->base_vol, st->mu, st->lam);
    }

    // Compute independent 100%-element pure-double reference.
    const size_t n3 = (size_t)st->nv * 3u;
    double *ref_a = (double *)calloc(n3, sizeof(double));
    double *ref_b = (double *)calloc(n3, sizeof(double));
    double *xd = (double *)malloc(n3 * sizeof(double));
    if (!ref_a || !ref_b || !xd) {
        free(ref_a); free(ref_b); free(xd);
        snprintf(message, message_size, "out of memory for double reference");
        femvs_release(st);
        return BM_ERR_MEMORY;
    }
    for (size_t i = 0u; i < n3; i++) xd[i] = (double)st->x_init[i];
    double ref_e = 0.0;
    double rhs_norm_d = 0.0;
    if (kind == FVS_GPU_NH || kind == FVS_HETERO_NH) {
        ref_e = ref_nh_f64(st->nv, st->nt, xd, st->base_tets, st->base_dm,
                           st->base_vol, st->mu, st->lam, ref_a);
    } else if (kind == FVS_GPU_STIFF || kind == FVS_HETERO_STIFF) {
        ref_stiff_f64(st->nv, st->nt, xd, st->base_tets, st->base_dm,
                      st->base_vol, st->base_mass, st->alpha_m, st->mu, st->lam,
                      ref_a);
    } else if (kind == FVS_GPU_PCG) {
        for (uint32_t i = 0u; i < st->nv; i++) {
            if (st->base_fixed[i]) continue;
            for (int k = 0; k < 3; k++) {
                double r = (double)st->base_rhs[3u * (size_t)i + k];
                rhs_norm_d += r * r;
            }
        }
        rhs_norm_d = sqrt(rhs_norm_d);
    } else {
        // Explicit multi-step pure-double Velocity-Verlet reference!
        for (size_t i = 0u; i < n3; i++) {
            ref_a[i] = (double)st->x_init[i];
            ref_b[i] = (double)st->v_init[i];
        }
        double *fd = (double *)calloc(n3, sizeof(double));
        if (!fd) {
            free(ref_a); free(ref_b); free(xd);
            femvs_release(st);
            return BM_ERR_MEMORY;
        }
        ref_nh_f64(st->nv, st->nt, ref_a, st->base_tets, st->base_dm,
                   st->base_vol, st->mu, st->lam, fd);
        const double hdt = 0.5 * (double)st->dt;
        for (uint32_t s = 0u; s < st->n_steps; s++) {
            for (uint32_t i = 0u; i < st->nv; i++) {
                if (st->base_fixed[i]) {
                    ref_b[3u * (size_t)i] = ref_b[3u * (size_t)i + 1u] =
                        ref_b[3u * (size_t)i + 2u] = 0.0;
                    continue;
                }
                double im =
                    st->base_mass[i] > 0.0f ? (1.0 / (double)st->base_mass[i]) : 0.0;
                double g[3] = {0.0, (double)st->gy, 0.0};
                for (int k = 0; k < 3; k++) {
                    size_t idx = 3u * (size_t)i + (size_t)k;
                    ref_b[idx] += hdt * (g[k] + im * fd[idx]);
                    ref_a[idx] += (double)st->dt * ref_b[idx];
                }
            }
            ref_nh_f64(st->nv, st->nt, ref_a, st->base_tets, st->base_dm,
                       st->base_vol, st->mu, st->lam, fd);
            for (uint32_t i = 0u; i < st->nv; i++) {
                if (st->base_fixed[i]) {
                    ref_b[3u * (size_t)i] = ref_b[3u * (size_t)i + 1u] =
                        ref_b[3u * (size_t)i + 2u] = 0.0;
                    continue;
                }
                double im =
                    st->base_mass[i] > 0.0f ? (1.0 / (double)st->base_mass[i]) : 0.0;
                double g[3] = {0.0, (double)st->gy, 0.0};
                for (int k = 0; k < 3; k++) {
                    size_t idx = 3u * (size_t)i + (size_t)k;
                    ref_b[idx] += hdt * (g[k] + im * fd[idx]);
                }
            }
        }
        free(fd);
    }

    // Run OURS once and verify 100% of outputs (honoring --corrupt ours).
    if (kind == FVS_GPU_EXPLICIT) {
        memcpy(st->x_buf.contents, st->x_init, x_b);
        memcpy(st->v_buf.contents, st->v_init, x_b);
    } else if (kind == FVS_GPU_PCG) {
        memset(st->out_buf.contents, 0, x_b);
    }
    bm_fem_pcg_info pinfo;
    memset(&pinfo, 0, sizeof pinfo);
    bm_status os = run_ours_once(st, kind == FVS_GPU_PCG ? &pinfo : NULL);
    if (kind == FVS_GPU_PCG) {
        st->ours_pcg_iters = pinfo.iters > 0u ? pinfo.iters : 1u;
    }
    if (os != BM_OK) {
        free(ref_a); free(ref_b); free(xd);
        snprintf(message, message_size, "ours execution failed (%d)", (int)os);
        femvs_release(st);
        return os;
    }
    float *ours_primary =
        (kind == FVS_GPU_EXPLICIT) ? (float *)st->x_buf.contents
                                   : (float *)st->out_buf.contents;
    if (request->corrupt == VS_OURS) {
        ours_primary[0] = NAN;
    }

    if (kind == FVS_GPU_NH || kind == FVS_HETERO_NH) {
        int pass = 0;
        double rl2 = 0.0, mabs = 0.0;
        check_vec_strict(ours_primary, ref_a, n3, 1e-4, 1e-3, &pass, &rl2,
                         &mabs);
        double erel = fabs(st->ours_last_e - ref_e) / (fabs(ref_e) + 1e-9);
        pass = pass && isfinite(st->ours_last_e) && erel <= 1e-4;
        pair->check_pass[VS_OURS] = pass;
        snprintf(pair->check[VS_OURS], sizeof pair->check[VS_OURS],
                 "rel_l2=%.2e max_abs=%.2e e_rel=%.2e", rl2, mabs, erel);
    } else if (kind == FVS_GPU_STIFF || kind == FVS_HETERO_STIFF) {
        int pass = 0;
        double rl2 = 0.0, mabs = 0.0;
        check_vec_strict(ours_primary, ref_a, n3, 1e-4, 1e-3, &pass, &rl2,
                         &mabs);
        pair->check_pass[VS_OURS] = pass;
        snprintf(pair->check[VS_OURS], sizeof pair->check[VS_OURS],
                 "rel_l2=%.2e max_abs=%.2e", rl2, mabs);
    } else if (kind == FVS_GPU_PCG) {
        int finite_ok = 1;
        for (size_t i = 0u; i < n3; i++) {
            if (!isfinite(ours_primary[i])) { finite_ok = 0; break; }
            xd[i] = (double)ours_primary[i];
        }
        double true_rel = INFINITY;
        double bc_err = 0.0;
        if (finite_ok) {
            ref_stiff_f64(st->nv, st->nt, xd, st->base_tets, st->base_dm,
                          st->base_vol, st->base_mass, st->alpha_m, st->mu,
                          st->lam, ref_a);
            double r2 = 0.0;
            for (uint32_t i = 0u; i < st->nv; i++) {
                if (st->base_fixed[i]) {
                    for (int k = 0; k < 3; k++) {
                        double e = fabs((double)ours_primary[3u * (size_t)i + k]);
                        if (e > bc_err) bc_err = e;
                    }
                    continue;
                }
                for (int k = 0; k < 3; k++) {
                    double d = (double)st->base_rhs[3u * (size_t)i + k] -
                               ref_a[3u * (size_t)i + k];
                    r2 += d * d;
                }
            }
            true_rel = rhs_norm_d > 0.0 ? (sqrt(r2) / rhs_norm_d) : sqrt(r2);
        }
        pair->check_pass[VS_OURS] =
            finite_ok && (true_rel <= 5e-4) && (bc_err == 0.0);
        snprintf(pair->check[VS_OURS], sizeof pair->check[VS_OURS],
                 "true_rel=%.2e bc_err=%.1e", true_rel, bc_err);
    } else {
        int px = 0, pv = 0;
        double rx = 0.0, ax = 0.0, rv = 0.0, av = 0.0;
        check_vec_strict(ours_primary, ref_a, n3, 1e-4, 1e-3, &px, &rx, &ax);
        check_vec_strict((const float *)st->v_buf.contents, ref_b, n3, 5e-4,
                         5e-3, &pv, &rv, &av);
        pair->check_pass[VS_OURS] = px && pv;
        snprintf(pair->check[VS_OURS], sizeof pair->check[VS_OURS],
                 "x_rel=%.2e v_rel=%.2e", rx, rv);
    }

    // Enumerate, verify, and trial all base candidates; pick fastest passing!
    femvs_cand cands[FEMVS_MAX_CANDS];
    int ncands = 0;
    if (kind == FVS_GPU_NH || kind == FVS_HETERO_NH) {
        cands[ncands++] = FC_GCD_10C;
        if (st->has_mpsg) {
            cands[ncands++] = FC_MPSG_L1;
            cands[ncands++] = FC_MPSG_L0;
            cands[ncands++] = FC_MPSG_EX_L1;
            cands[ncands++] = FC_MPSG_EX_L0;
        }
    } else if (kind == FVS_GPU_STIFF || kind == FVS_HETERO_STIFF) {
        cands[ncands++] = FC_GCD_10C;
        if (st->has_sym) cands[ncands++] = FC_ACC_SYM;
        if (st->has_ord) cands[ncands++] = FC_ACC_ORD;
    } else if (kind == FVS_GPU_PCG) {
        cands[ncands++] = FC_GCD_10C;
        if (st->has_sym) cands[ncands++] = FC_ACC_SYM;
        if (st->has_ord) cands[ncands++] = FC_ACC_ORD;
    } else {
        cands[ncands++] = FC_GCD_10C;
        cands[ncands++] = FC_CPU_1T;
    }

    double best_shown = INFINITY;
    int best_idx = -1;
    int best_pass = 0;
    char best_chk[160] = "no passing baseline";
    size_t tpos = 0u;
    pair->trials[0] = '\0';

    for (int ci = 0; ci < ncands; ci++) {
        femvs_cand c = cands[ci];
        if (kind == FVS_GPU_EXPLICIT) {
            memcpy(st->base_x, st->x_init, x_b);
            memcpy(st->base_v, st->v_init, x_b);
        } else if (kind == FVS_GPU_PCG) {
            memset(st->base_out, 0, x_b);
        }
        double be = 0.0;
        bm_status bs = run_base_cand(st, c, &be);
        int c_pass = 0;
        char c_chk[160] = "failed";
        if (bs == BM_OK) {
            float *bp =
                (kind == FVS_GPU_EXPLICIT)
                    ? st->base_x
                    : ((c >= FC_MPSG_L1 && c <= FC_MPSG_EX_L0)
                           ? (float *)st->mpsg.f_buf.contents
                           : st->base_out);
            if (request->corrupt == VS_BASE) {
                bp[0] = NAN;
            }
            if (kind == FVS_GPU_NH || kind == FVS_HETERO_NH) {
                double rl2 = 0.0, mabs = 0.0;
                check_vec_strict(bp, ref_a, n3, 1e-4, 1e-3, &c_pass, &rl2,
                                 &mabs);
                double erel = fabs(be - ref_e) / (fabs(ref_e) + 1e-9);
                c_pass = c_pass && isfinite(be) && erel <= 1e-4;
                snprintf(c_chk, sizeof c_chk,
                         "rel_l2=%.2e max_abs=%.2e e_rel=%.2e", rl2, mabs, erel);
            } else if (kind == FVS_GPU_STIFF || kind == FVS_HETERO_STIFF) {
                double rl2 = 0.0, mabs = 0.0;
                check_vec_strict(bp, ref_a, n3, 1e-4, 1e-3, &c_pass, &rl2,
                                 &mabs);
                snprintf(c_chk, sizeof c_chk, "rel_l2=%.2e max_abs=%.2e", rl2,
                         mabs);
            } else if (kind == FVS_GPU_PCG) {
                int fin = 1;
                for (size_t i = 0u; i < n3; i++) {
                    if (!isfinite(bp[i])) { fin = 0; break; }
                    xd[i] = (double)bp[i];
                }
                double true_rel = INFINITY;
                double bc_err = 0.0;
                if (fin) {
                    ref_stiff_f64(st->nv, st->nt, xd, st->base_tets,
                                  st->base_dm, st->base_vol, st->base_mass,
                                  st->alpha_m, st->mu, st->lam, ref_a);
                    double r2 = 0.0;
                    for (uint32_t i = 0u; i < st->nv; i++) {
                        if (st->base_fixed[i]) {
                            for (int k = 0; k < 3; k++) {
                                double e = fabs((double)bp[3u * (size_t)i + k]);
                                if (e > bc_err) bc_err = e;
                            }
                            continue;
                        }
                        for (int k = 0; k < 3; k++) {
                            double d = (double)st->base_rhs[3u * (size_t)i + k] -
                                       ref_a[3u * (size_t)i + k];
                            r2 += d * d;
                        }
                    }
                    true_rel =
                        rhs_norm_d > 0.0 ? (sqrt(r2) / rhs_norm_d) : sqrt(r2);
                }
                c_pass = fin && (true_rel <= 5e-4) && (bc_err == 0.0);
                snprintf(c_chk, sizeof c_chk, "true_rel=%.2e bc_err=%.1e",
                         true_rel, bc_err);
            } else {
                int px = 0, pv = 0;
                double rx = 0.0, ax = 0.0, rv = 0.0, av = 0.0;
                check_vec_strict(bp, ref_a, n3, 1e-4, 1e-3, &px, &rx, &ax);
                check_vec_strict(st->base_v, ref_b, n3, 5e-4, 5e-3, &pv, &rv,
                                 &av);
                c_pass = px && pv;
                snprintf(c_chk, sizeof c_chk, "x_rel=%.2e v_rel=%.2e", rx, rv);
            }
        }

        double med_ns = INFINITY;
        if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
            uint64_t w0 = bm_cpu_now_ns();
            int w_runs = 0;
            while (w_runs < 1 ||
                   (bm_cpu_now_ns() - w0 < FEMVS_TRIAL_WARM_NS && w_runs < 3)) {
                if (kind == FVS_GPU_EXPLICIT) {
                    memcpy(st->base_x, st->x_init, x_b);
                    memcpy(st->base_v, st->v_init, x_b);
                } else if (kind == FVS_GPU_PCG) {
                    memset(st->base_out, 0, x_b);
                }
                if (run_base_cand(st, c, NULL) != BM_OK) break;
                w_runs++;
            }
            double samples[FEMVS_TRIAL_SAMPLES];
            int ok_s = 1;
            for (int r = 0; r < FEMVS_TRIAL_SAMPLES; r++) {
                if (kind == FVS_GPU_EXPLICIT) {
                    memcpy(st->base_x, st->x_init, x_b);
                    memcpy(st->base_v, st->v_init, x_b);
                } else if (kind == FVS_GPU_PCG) {
                    memset(st->base_out, 0, x_b);
                }
                uint64_t t0 = bm_cpu_now_ns();
                if (run_base_cand(st, c, NULL) != BM_OK) { ok_s = 0; break; }
                uint64_t t1 = bm_cpu_now_ns();
                samples[r] = (double)(t1 - t0);
            }
            if (ok_s) {
                qsort(samples, FEMVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
                med_ns = samples[FEMVS_TRIAL_SAMPLES / 2];
            }
        }

        const char *cname = cand_name(kind, c);
        if (tpos + 32u < sizeof pair->trials) {
            int nwr = snprintf(pair->trials + tpos, sizeof pair->trials - tpos,
                               "%s%s=%.4g", tpos > 0u ? " " : "", cname,
                               isfinite(med_ns) ? med_ns : INFINITY);
            if (nwr > 0) tpos += (size_t)nwr;
        }
        double sh = isfinite(med_ns) ? shown_4g(med_ns) : INFINITY;
        if (sh < best_shown || best_idx < 0) {
            best_shown = sh;
            best_idx = ci;
            best_pass = c_pass;
            snprintf(best_chk, sizeof best_chk, "%s", c_chk);
        }
    }

    free(ref_a);
    free(ref_b);
    free(xd);

    if (best_idx < 0) {
        snprintf(message, message_size, "no baseline candidate succeeded");
        femvs_release(st);
        return BM_ERR_UNSUPPORTED;
    }
    st->base_cand = cands[best_idx];
    snprintf(pair->base_call, sizeof pair->base_call, "%s",
             cand_name(kind, st->base_cand));
    pair->check_pass[VS_BASE] = best_pass;
    snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

    // Ideal memory bytes and arithmetic FLOPs per call.
    const double ideal_tet_bytes =
        (double)st->nt * 56.0 + (double)st->nv * 24.0;
    if (kind == FVS_GPU_NH || kind == FVS_HETERO_NH) {
        pair->bytes = ideal_tet_bytes;
        pair->flops = (double)st->nt * 210.0;
    } else if (kind == FVS_GPU_STIFF || kind == FVS_HETERO_STIFF) {
        pair->bytes = ideal_tet_bytes + (double)st->nv * 4.0;
        pair->flops = (double)st->nt * 168.0 + (double)st->nv * 6.0;
    } else if (kind == FVS_GPU_PCG) {
        const double iters =
            (double)(st->ours_pcg_iters > 0u ? st->ours_pcg_iters : 1u);
        pair->bytes = (ideal_tet_bytes + (double)st->nv * 120.0) * iters;
        pair->flops = (double)st->nt * 168.0 * iters;
    } else {
        pair->bytes =
            (ideal_tet_bytes + (double)st->nv * 40.0) * (double)(st->n_steps + 1u);
        pair->flops = (double)st->nt * 210.0 * (double)(st->n_steps + 1u);
    }
    pair->calls = 1u;
    pair->state = st;
    pair->sample = femvs_sample;
    pair->release = femvs_release;
    return BM_OK;
}
