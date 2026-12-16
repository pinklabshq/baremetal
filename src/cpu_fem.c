// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/fem.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON 3D Matrix-Free Tetrahedral FEM engine:
//   - Rest-pose Dm_inv, signed volume, and lumped mass preparation
//   - Inversion-safe Stable Neo-Hookean hyperelastic nodal forces and energy
//     (4-tet simultaneous NEON FMA microkernels, bounding-box thread-local
//     zero-atomic accumulation, and optional conflict-free element coloring)
//   - Matrix-free linear elasticity operator y = (alpha_m * M + K) * u
//   - Exact 3x3 symmetric vertex block-Jacobi inverse diag_inv
//   - Matrix-free 3x3 Block-Jacobi PCG solver with Dirichlet BCs
//   - Multi-step Symplectic Euler and Velocity-Verlet explicit dynamics

#define FEM_CPU_SCRATCH_SLOTS 4u
#define FEM_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define FEM_CPU_BBOX_LIMIT_BYTES (28u * 1024u * 1024u)
#define FEM_MAX_ELEMS ((size_t)1u << 30)

static pthread_once_t g_fem_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_fem_pcores = 1u;

static void detect_fem_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_FEM_MAX_THREADS) {
        cores = BM_FEM_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_fem_pcores = cores;
}

static uint32_t fem_pcores(void)
{
    pthread_once(&g_fem_pcores_once, detect_fem_pcores);
    return g_fem_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? fem_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) {
        n = BM_SME_MAX_THREADS;
    }
    if (min_per_thread > 0u) {
        uint64_t cap = work_items / min_per_thread;
        if (cap < 1u) {
            cap = 1u;
        }
        if ((uint64_t)n > cap) {
            n = (uint32_t)cap;
        }
    }
    if ((uint64_t)n > work_items) {
        n = work_items > 0u ? (uint32_t)work_items : 1u;
    }
    return n < 1u ? 1u : n;
}

// ---------------------------------------------------------------------------
// Bounded CPU Scratch Cache (<= 32 MiB Total, __attribute__((destructor)))
// ---------------------------------------------------------------------------

typedef struct fem_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} fem_scratch_slot;

static pthread_mutex_t g_fem_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static fem_scratch_slot g_fem_scratch[FEM_CPU_SCRATCH_SLOTS];
static size_t g_fem_scratch_total_cap = 0u;

static void *fem_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 64u;
    }
    *slot_out = -1;
    if (bytes <= FEM_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_fem_scratch_lock);
        for (uint32_t i = 0u; i < FEM_CPU_SCRATCH_SLOTS; i++) {
            if (!g_fem_scratch[i].in_use && g_fem_scratch[i].cap >= bytes) {
                g_fem_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_fem_scratch[i].ptr;
                pthread_mutex_unlock(&g_fem_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < FEM_CPU_SCRATCH_SLOTS; i++) {
            if (!g_fem_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_fem_scratch[i].cap;
                if (g_fem_scratch_total_cap - cur_cap + new_cap <=
                    FEM_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_fem_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_fem_scratch_lock);
                        return NULL;
                    }
                    g_fem_scratch_total_cap =
                        g_fem_scratch_total_cap - cur_cap + new_cap;
                    g_fem_scratch[i].ptr = np;
                    g_fem_scratch[i].cap = new_cap;
                    g_fem_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_fem_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_fem_scratch_lock);
    }
    return malloc(bytes);
}

static void fem_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_fem_scratch_lock);
        g_fem_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_fem_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_fem_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_fem_scratch_lock);
    for (uint32_t i = 0u; i < FEM_CPU_SCRATCH_SLOTS; i++) {
        free(g_fem_scratch[i].ptr);
        g_fem_scratch[i].ptr = NULL;
        g_fem_scratch[i].cap = 0u;
        g_fem_scratch[i].in_use = 0;
    }
    g_fem_scratch_total_cap = 0u;
    pthread_mutex_unlock(&g_fem_scratch_lock);
}

// ---------------------------------------------------------------------------
// Overflow, Overlap, & Parameter Validation
// ---------------------------------------------------------------------------

static inline int ptrs_overlap(const void *a, size_t a_bytes, const void *b,
                               size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    const uintptr_t pa = (uintptr_t)a;
    const uintptr_t pb = (uintptr_t)b;
    if (pa == pb) {
        return 1;
    }
    if (pa < pb) {
        return (pb - pa) < a_bytes;
    }
    return (pa - pb) < b_bytes;
}

static inline int check_mesh_dims(uint32_t n_verts, uint32_t n_tets)
{
    if (n_verts < 4u || n_tets < 1u) {
        return 0;
    }
    if ((size_t)n_verts > FEM_MAX_ELEMS / 9u ||
        (size_t)n_tets > FEM_MAX_ELEMS / 9u) {
        return 0;
    }
    return 1;
}

static int check_coloring(const bm_fem_tet_coloring *c, uint32_t n_verts,
                          uint32_t n_tets)
{
    if (c == NULL) {
        return 1;
    }
    if (c->n_verts != n_verts || c->n_tets != n_tets || c->n_colors == 0u ||
        c->n_colors > n_tets || c->color_offsets == NULL) {
        return 0;
    }
    if (c->color_offsets[0] != 0u || c->color_offsets[c->n_colors] != n_tets) {
        return 0;
    }
    for (uint32_t i = 0u; i < c->n_colors; i++) {
        if (c->color_offsets[i] > c->color_offsets[i + 1u]) {
            return 0;
        }
    }
    return 1;
}

bm_status bm_fem_params_check(const bm_fem_params *params,
                              uint32_t allowed_flags)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_FEM_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((params->flags & ~allowed_flags) != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_fem_material_check(const bm_fem_material *mat)
{
    if (mat == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(mat->mu) || !isfinite(mat->lambda) || mat->mu <= 0.0f ||
        mat->lambda <= 0.0f) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_fem_pcg_params_check(const bm_fem_pcg_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_FEM_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((params->flags & ~BM_FEM_PCG_FIXED_ITERS) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->mu) || !isfinite(params->lambda) ||
        params->mu <= 0.0f || params->lambda <= 0.0f) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->alpha_m) || params->alpha_m < 0.0f) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->rtol) || params->rtol < 0.0) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_fem_explicit_params_check(const bm_fem_explicit_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_FEM_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((params->flags & ~BM_FEM_EXPLICIT_VERLET) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->mu) || !isfinite(params->lambda) ||
        params->mu <= 0.0f || params->lambda <= 0.0f) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->dt) || params->dt <= 0.0f) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->damping) || params->damping < 0.0f) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->gx) || !isfinite(params->gy) ||
        !isfinite(params->gz)) {
        return BM_ERR_ARG;
    }
    if (params->n_steps == 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Conflict-Free Greedy Element Coloring & Coalesced Mesh Reordering
// ---------------------------------------------------------------------------

bm_status bm_fem_tet_coloring_build(uint32_t n_verts, uint32_t n_tets,
                                    const uint32_t *tets,
                                    bm_fem_tet_coloring *out)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    memset(out, 0, sizeof *out);
    if (!check_mesh_dims(n_verts, n_tets) || tets == NULL) {
        return BM_ERR_ARG;
    }

    uint32_t *tet_color = (uint32_t *)malloc((size_t)n_tets * sizeof(uint32_t));
    uint64_t *v_mask = (uint64_t *)calloc((size_t)n_verts, sizeof(uint64_t));
    uint32_t *pending = NULL;
    uint32_t *next_pending = NULL;
    if (tet_color == NULL || v_mask == NULL) {
        free(tet_color);
        free(v_mask);
        return BM_ERR_MEMORY;
    }

    uint32_t n_colors = 0u;
    uint32_t n_overflow = 0u;

    // Pass 0: colors [0, 64) in one single sequential pass.
    for (uint32_t e = 0u; e < n_tets; e++) {
        const uint32_t v0 = tets[4u * e + 0u];
        const uint32_t v1 = tets[4u * e + 1u];
        const uint32_t v2 = tets[4u * e + 2u];
        const uint32_t v3 = tets[4u * e + 3u];
        if (v0 >= n_verts || v1 >= n_verts || v2 >= n_verts || v3 >= n_verts) {
            free(tet_color);
            free(v_mask);
            return BM_ERR_RANGE;
        }
        const uint64_t used = v_mask[v0] | v_mask[v1] | v_mask[v2] | v_mask[v3];
        const uint64_t avail = ~used;
        if (avail != 0ull) {
            const uint32_t c = (uint32_t)__builtin_ctzll(avail);
            const uint64_t bit = 1ull << c;
            v_mask[v0] |= bit;
            v_mask[v1] |= bit;
            v_mask[v2] |= bit;
            v_mask[v3] |= bit;
            tet_color[e] = c;
            if (c + 1u > n_colors) {
                n_colors = c + 1u;
            }
        } else {
            tet_color[e] = UINT32_MAX;
            n_overflow++;
        }
    }

    // Overflow chunks for ultra-high-valence meshes (colors 64+, 128+, ...).
    if (n_overflow > 0u) {
        pending = (uint32_t *)malloc((size_t)n_overflow * sizeof(uint32_t));
        next_pending = (uint32_t *)malloc((size_t)n_overflow * sizeof(uint32_t));
        if (pending == NULL || next_pending == NULL) {
            free(pending);
            free(next_pending);
            free(tet_color);
            free(v_mask);
            return BM_ERR_MEMORY;
        }
        uint32_t cnt = 0u;
        for (uint32_t e = 0u; e < n_tets; e++) {
            if (tet_color[e] == UINT32_MAX) {
                pending[cnt++] = e;
            }
        }
        uint32_t base_c = 64u;
        while (cnt > 0u) {
            memset(v_mask, 0, (size_t)n_verts * sizeof(uint64_t));
            uint32_t n_next = 0u;
            for (uint32_t i = 0u; i < cnt; i++) {
                const uint32_t e = pending[i];
                const uint32_t v0 = tets[4u * e + 0u];
                const uint32_t v1 = tets[4u * e + 1u];
                const uint32_t v2 = tets[4u * e + 2u];
                const uint32_t v3 = tets[4u * e + 3u];
                const uint64_t avail =
                    ~(v_mask[v0] | v_mask[v1] | v_mask[v2] | v_mask[v3]);
                if (avail != 0ull) {
                    const uint32_t c = (uint32_t)__builtin_ctzll(avail);
                    const uint64_t bit = 1ull << c;
                    v_mask[v0] |= bit;
                    v_mask[v1] |= bit;
                    v_mask[v2] |= bit;
                    v_mask[v3] |= bit;
                    const uint32_t gc = base_c + c;
                    tet_color[e] = gc;
                    if (gc + 1u > n_colors) {
                        n_colors = gc + 1u;
                    }
                } else {
                    next_pending[n_next++] = e;
                }
            }
            uint32_t *tmp = pending;
            pending = next_pending;
            next_pending = tmp;
            cnt = n_next;
            base_c += 64u;
        }
        free(pending);
        free(next_pending);
    }
    free(v_mask);

    uint32_t *offsets =
        (uint32_t *)calloc((size_t)n_colors + 1u, sizeof(uint32_t));
    uint32_t *order = (uint32_t *)malloc((size_t)n_tets * sizeof(uint32_t));
    uint32_t *cursor = (uint32_t *)malloc((size_t)n_colors * sizeof(uint32_t));
    if (offsets == NULL || order == NULL || cursor == NULL) {
        free(offsets);
        free(order);
        free(cursor);
        free(tet_color);
        return BM_ERR_MEMORY;
    }
    for (uint32_t e = 0u; e < n_tets; e++) {
        offsets[tet_color[e] + 1u]++;
    }
    for (uint32_t c = 0u; c < n_colors; c++) {
        offsets[c + 1u] += offsets[c];
        cursor[c] = offsets[c];
    }
    for (uint32_t e = 0u; e < n_tets; e++) {
        const uint32_t c = tet_color[e];
        order[cursor[c]++] = e;
    }
    free(cursor);
    free(tet_color);

    out->n_verts = n_verts;
    out->n_tets = n_tets;
    out->n_colors = n_colors;
    out->color_offsets = offsets;
    out->tet_order = order;
    return BM_OK;
}

void bm_fem_tet_coloring_free(bm_fem_tet_coloring *coloring)
{
    if (coloring == NULL) {
        return;
    }
    free(coloring->color_offsets);
    free(coloring->tet_order);
    memset(coloring, 0, sizeof *coloring);
}

bm_status bm_fem_tet_reorder_f32(const bm_fem_tet_coloring *src_coloring,
                                 const uint32_t *tets_in,
                                 const float *dm_inv_in, const float *vol_in,
                                 const float *tet_lame_in, uint32_t *tets_out,
                                 float *dm_inv_out, float *vol_out,
                                 float *tet_lame_out,
                                 bm_fem_tet_coloring *dst_coloring_out)
{
    if (src_coloring == NULL ||
        !check_coloring(src_coloring, src_coloring->n_verts,
                        src_coloring->n_tets) ||
        tets_in == NULL || dm_inv_in == NULL || vol_in == NULL ||
        tets_out == NULL || dm_inv_out == NULL || vol_out == NULL) {
        return BM_ERR_ARG;
    }
    if ((tet_lame_in == NULL) != (tet_lame_out == NULL)) {
        return BM_ERR_ARG;
    }
    const uint32_t n_tets = src_coloring->n_tets;
    const size_t tb = (size_t)n_tets * 4u * sizeof(uint32_t);
    const size_t db = (size_t)n_tets * 9u * sizeof(float);
    const size_t vb = (size_t)n_tets * sizeof(float);
    const size_t lb = (size_t)n_tets * 2u * sizeof(float);
    if (ptrs_overlap(tets_out, tb, tets_in, tb) ||
        ptrs_overlap(dm_inv_out, db, dm_inv_in, db) ||
        ptrs_overlap(vol_out, vb, vol_in, vb) ||
        (tet_lame_in != NULL &&
         ptrs_overlap(tet_lame_out, lb, tet_lame_in, lb))) {
        return BM_ERR_ARG;
    }

    for (uint32_t k = 0u; k < n_tets; k++) {
        const uint32_t src =
            src_coloring->tet_order != NULL ? src_coloring->tet_order[k] : k;
        if (src >= n_tets) {
            return BM_ERR_RANGE;
        }
        memcpy(tets_out + (size_t)k * 4u, tets_in + (size_t)src * 4u,
               4u * sizeof(uint32_t));
        memcpy(dm_inv_out + (size_t)k * 9u, dm_inv_in + (size_t)src * 9u,
               9u * sizeof(float));
        vol_out[k] = vol_in[src];
        if (tet_lame_in != NULL) {
            tet_lame_out[2u * (size_t)k + 0u] =
                tet_lame_in[2u * (size_t)src + 0u];
            tet_lame_out[2u * (size_t)k + 1u] =
                tet_lame_in[2u * (size_t)src + 1u];
        }
    }

    if (dst_coloring_out != NULL) {
        memset(dst_coloring_out, 0, sizeof *dst_coloring_out);
        uint32_t *off = (uint32_t *)malloc(
            ((size_t)src_coloring->n_colors + 1u) * sizeof(uint32_t));
        if (off == NULL) {
            return BM_ERR_MEMORY;
        }
        memcpy(off, src_coloring->color_offsets,
               ((size_t)src_coloring->n_colors + 1u) * sizeof(uint32_t));
        dst_coloring_out->n_verts = src_coloring->n_verts;
        dst_coloring_out->n_tets = n_tets;
        dst_coloring_out->n_colors = src_coloring->n_colors;
        dst_coloring_out->color_offsets = off;
        dst_coloring_out->tet_order = NULL;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Fast NEON Vector Helpers & Hidden Hetero Helpers
// ---------------------------------------------------------------------------

typedef struct fem_vec_add_ctx {
    float *dst;
    const float *src;
    size_t n;
    uint32_t threads;
} fem_vec_add_ctx;

static void fem_vec_add_worker(void *vctx, uint32_t tid)
{
    const fem_vec_add_ctx *c = (const fem_vec_add_ctx *)vctx;
    const size_t lo = (c->n * (size_t)tid) / (size_t)c->threads;
    const size_t hi = (c->n * (size_t)(tid + 1u)) / (size_t)c->threads;
    float *dst = c->dst;
    const float *src = c->src;
    size_t i = lo;
    for (; i + 16u <= hi; i += 16u) {
        float32x4_t a0 = vld1q_f32(dst + i);
        float32x4_t a1 = vld1q_f32(dst + i + 4u);
        float32x4_t a2 = vld1q_f32(dst + i + 8u);
        float32x4_t a3 = vld1q_f32(dst + i + 12u);
        float32x4_t b0 = vld1q_f32(src + i);
        float32x4_t b1 = vld1q_f32(src + i + 4u);
        float32x4_t b2 = vld1q_f32(src + i + 8u);
        float32x4_t b3 = vld1q_f32(src + i + 12u);
        vst1q_f32(dst + i, vaddq_f32(a0, b0));
        vst1q_f32(dst + i + 4u, vaddq_f32(a1, b1));
        vst1q_f32(dst + i + 8u, vaddq_f32(a2, b2));
        vst1q_f32(dst + i + 12u, vaddq_f32(a3, b3));
    }
    for (; i + 4u <= hi; i += 4u) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
    for (; i < hi; i++) {
        dst[i] += src[i];
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_fem_vec_add_neon(float *dst, const float *src, size_t count,
                        uint32_t threads)
{
    if (count == 0u) {
        return;
    }
    uint32_t t = resolve_threads(threads, count, 16384u);
    fem_vec_add_ctx ctx = {dst, src, count, t};
    if (t <= 1u) {
        fem_vec_add_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(fem_vec_add_worker, &ctx, t);
    }
}

// ---------------------------------------------------------------------------
// Bounding-Box Partition Planner (Zero-Atomic, L2-Hot, TSan-Clean)
// ---------------------------------------------------------------------------

typedef struct fem_bbox_plan {
    uint32_t n_parts;
    uint32_t t_lo[BM_FEM_MAX_THREADS];
    uint32_t t_hi[BM_FEM_MAX_THREADS];
    uint32_t v_lo[BM_FEM_MAX_THREADS];
    uint32_t v_hi[BM_FEM_MAX_THREADS]; // exclusive
    size_t buf_off[BM_FEM_MAX_THREADS];
    size_t total_floats;
    uint32_t oob_found;
} fem_bbox_plan;

typedef struct fem_bbox_scan_ctx {
    const uint32_t *tets;
    uint32_t n_verts;
    fem_bbox_plan *plan;
} fem_bbox_scan_ctx;

static void fem_bbox_scan_worker(void *vctx, uint32_t tid)
{
    fem_bbox_scan_ctx *c = (fem_bbox_scan_ctx *)vctx;
    fem_bbox_plan *p = c->plan;
    const uint32_t lo = p->t_lo[tid];
    const uint32_t hi = p->t_hi[tid];
    const uint32_t nv = c->n_verts;
    const uint32_t *tets = c->tets;
    uint32_t vmin = nv;
    uint32_t vmax = 0u;
    uint32_t bad = 0u;
    for (uint32_t e = lo; e < hi; e++) {
        const uint32_t v0 = tets[4u * e + 0u];
        const uint32_t v1 = tets[4u * e + 1u];
        const uint32_t v2 = tets[4u * e + 2u];
        const uint32_t v3 = tets[4u * e + 3u];
        uint32_t mn = v0 < v1 ? v0 : v1;
        uint32_t mn2 = v2 < v3 ? v2 : v3;
        if (mn2 < mn) mn = mn2;
        uint32_t mx = v0 > v1 ? v0 : v1;
        uint32_t mx2 = v2 > v3 ? v2 : v3;
        if (mx2 > mx) mx = mx2;
        if (mx >= nv) {
            bad = 1u;
        } else {
            if (mn < vmin) vmin = mn;
            if (mx > vmax) vmax = mx;
        }
    }
    if (bad != 0u || lo >= hi) {
        p->v_lo[tid] = bad != 0u ? UINT32_MAX : 0u;
        p->v_hi[tid] = 0u;
    } else {
        p->v_lo[tid] = vmin;
        p->v_hi[tid] = vmax + 1u;
    }
}

static void fem_plan_bboxes(const uint32_t *tets, uint32_t n_verts,
                            uint32_t t_start, uint32_t t_end, uint32_t n_parts,
                            uint32_t floats_per_vert, fem_bbox_plan *plan)
{
    memset(plan, 0, sizeof *plan);
    plan->n_parts = n_parts;
    const uint32_t count = t_end - t_start;
    for (uint32_t i = 0u; i < n_parts; i++) {
        plan->t_lo[i] = t_start + (uint32_t)(((uint64_t)count * i) / n_parts);
        plan->t_hi[i] =
            t_start + (uint32_t)(((uint64_t)count * (i + 1u)) / n_parts);
    }
    fem_bbox_scan_ctx sc = {tets, n_verts, plan};
    if (n_parts <= 1u) {
        fem_bbox_scan_worker(&sc, 0u);
    } else {
        bm_sme_pool_run(fem_bbox_scan_worker, &sc, n_parts);
    }
    size_t off = 0u;
    for (uint32_t i = 0u; i < n_parts; i++) {
        if (plan->v_lo[i] == UINT32_MAX) {
            plan->oob_found = 1u;
            return;
        }
        plan->buf_off[i] = off;
        const size_t span = (size_t)(plan->v_hi[i] - plan->v_lo[i]);
        // Align each thread's scratch buffer to 32 floats (128 B cache line).
        size_t flt = span * (size_t)floats_per_vert;
        flt = (flt + 31u) & ~(size_t)31u;
        off += flt;
    }
    plan->total_floats = off;
}

typedef struct fem_bbox_merge_ctx {
    float *dst;
    const float *scratch;
    const fem_bbox_plan *plan;
    uint32_t v_begin;
    uint32_t v_end;
    uint32_t fpv;
    uint32_t threads;
    int overwrite;
} fem_bbox_merge_ctx;

static void fem_bbox_merge_worker(void *vctx, uint32_t tid)
{
    const fem_bbox_merge_ctx *c = (const fem_bbox_merge_ctx *)vctx;
    const fem_bbox_plan *p = c->plan;
    const uint32_t total_v = c->v_end - c->v_begin;
    const uint32_t lo_v =
        c->v_begin + (uint32_t)(((uint64_t)total_v * tid) / c->threads);
    const uint32_t hi_v =
        c->v_begin + (uint32_t)(((uint64_t)total_v * (tid + 1u)) / c->threads);
    if (lo_v >= hi_v) {
        return;
    }
    const size_t fpv = (size_t)c->fpv;
    float *dst = c->dst;
    if (c->overwrite) {
        memset(dst + (size_t)lo_v * fpv, 0,
               (size_t)(hi_v - lo_v) * fpv * sizeof(float));
    }
    for (uint32_t part = 0u; part < p->n_parts; part++) {
        const uint32_t pv0 = p->v_lo[part];
        const uint32_t pv1 = p->v_hi[part];
        const uint32_t ov0 = lo_v > pv0 ? lo_v : pv0;
        const uint32_t ov1 = hi_v < pv1 ? hi_v : pv1;
        if (ov0 >= ov1) {
            continue;
        }
        float *d = dst + (size_t)ov0 * fpv;
        const float *s = c->scratch + p->buf_off[part] +
                         (size_t)(ov0 - pv0) * fpv;
        const size_t cnt = (size_t)(ov1 - ov0) * fpv;
        size_t i = 0u;
        for (; i + 16u <= cnt; i += 16u) {
            vst1q_f32(d + i, vaddq_f32(vld1q_f32(d + i), vld1q_f32(s + i)));
            vst1q_f32(d + i + 4u,
                      vaddq_f32(vld1q_f32(d + i + 4u), vld1q_f32(s + i + 4u)));
            vst1q_f32(d + i + 8u,
                      vaddq_f32(vld1q_f32(d + i + 8u), vld1q_f32(s + i + 8u)));
            vst1q_f32(d + i + 12u, vaddq_f32(vld1q_f32(d + i + 12u),
                                             vld1q_f32(s + i + 12u)));
        }
        for (; i + 4u <= cnt; i += 4u) {
            vst1q_f32(d + i, vaddq_f32(vld1q_f32(d + i), vld1q_f32(s + i)));
        }
        for (; i < cnt; i++) {
            d[i] += s[i];
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Rest-Pose Geometry & Lumped-Mass Preparation
// ---------------------------------------------------------------------------

typedef struct fem_prep_ctx {
    const float *x0;
    const uint32_t *tets;
    float rho;
    float *dm_inv_out;
    float *vol_out;
    float *mass_scratch;
    const fem_bbox_plan *plan;
    uint32_t deg[BM_FEM_MAX_THREADS];
    double vol_sum[BM_FEM_MAX_THREADS];
} fem_prep_ctx;

static void fem_prep_worker(void *vctx, uint32_t tid)
{
    fem_prep_ctx *c = (fem_prep_ctx *)vctx;
    const fem_bbox_plan *p = c->plan;
    const uint32_t lo = p->t_lo[tid];
    const uint32_t hi = p->t_hi[tid];
    const uint32_t v0_base = p->v_lo[tid];
    const size_t span = (size_t)(p->v_hi[tid] - v0_base);
    float *mloc = c->mass_scratch + p->buf_off[tid];
    if (span > 0u) {
        memset(mloc, 0, span * sizeof(float));
    }
    const float *x0 = c->x0;
    const uint32_t *tets = c->tets;
    float *dm_inv = c->dm_inv_out;
    float *vol = c->vol_out;
    const double rho_q = 0.25 * (double)c->rho;
    uint32_t deg = 0u;
    double vsum = 0.0;

    for (uint32_t e = lo; e < hi; e++) {
        const uint32_t i0 = tets[4u * e + 0u];
        const uint32_t i1 = tets[4u * e + 1u];
        const uint32_t i2 = tets[4u * e + 2u];
        const uint32_t i3 = tets[4u * e + 3u];
        const double p0x = (double)x0[3u * (size_t)i0 + 0u];
        const double p0y = (double)x0[3u * (size_t)i0 + 1u];
        const double p0z = (double)x0[3u * (size_t)i0 + 2u];
        const double e1x = (double)x0[3u * (size_t)i1 + 0u] - p0x;
        const double e1y = (double)x0[3u * (size_t)i1 + 1u] - p0y;
        const double e1z = (double)x0[3u * (size_t)i1 + 2u] - p0z;
        const double e2x = (double)x0[3u * (size_t)i2 + 0u] - p0x;
        const double e2y = (double)x0[3u * (size_t)i2 + 1u] - p0y;
        const double e2z = (double)x0[3u * (size_t)i2 + 2u] - p0z;
        const double e3x = (double)x0[3u * (size_t)i3 + 0u] - p0x;
        const double e3y = (double)x0[3u * (size_t)i3 + 1u] - p0y;
        const double e3z = (double)x0[3u * (size_t)i3 + 2u] - p0z;

        const double c0x = e2y * e3z - e2z * e3y;
        const double c0y = e2z * e3x - e2x * e3z;
        const double c0z = e2x * e3y - e2y * e3x;
        const double det = e1x * c0x + e1y * c0y + e1z * c0z;
        const double ve = det * (1.0 / 6.0);
        float *dm = dm_inv + (size_t)e * 9u;
        if (!isfinite(det) || !(ve > 0.0) || (float)ve <= 0.0f ||
            !isfinite((float)ve)) {
            deg++;
            vol[e] = isfinite(ve) ? (float)ve : 0.0f;
            memset(dm, 0, 9u * sizeof(float));
            continue;
        }
        const double inv_det = 1.0 / det;
        const double c1x = e3y * e1z - e3z * e1y;
        const double c1y = e3z * e1x - e3x * e1z;
        const double c1z = e3x * e1y - e3y * e1x;
        const double c2x = e1y * e2z - e1z * e2y;
        const double c2y = e1z * e2x - e1x * e2z;
        const double c2z = e1x * e2y - e1y * e2x;

        dm[0] = (float)(c0x * inv_det);
        dm[1] = (float)(c0y * inv_det);
        dm[2] = (float)(c0z * inv_det);
        dm[3] = (float)(c1x * inv_det);
        dm[4] = (float)(c1y * inv_det);
        dm[5] = (float)(c1z * inv_det);
        dm[6] = (float)(c2x * inv_det);
        dm[7] = (float)(c2y * inv_det);
        dm[8] = (float)(c2z * inv_det);
        vol[e] = (float)ve;
        vsum += ve;

        const float mq = (float)(rho_q * ve);
        mloc[i0 - v0_base] += mq;
        mloc[i1 - v0_base] += mq;
        mloc[i2 - v0_base] += mq;
        mloc[i3 - v0_base] += mq;
    }
    c->deg[tid] = deg;
    c->vol_sum[tid] = vsum;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_fem_tet_prep_range(uint32_t n_verts, const float *x0,
                          const uint32_t *tets, float rho, float *dm_inv_out,
                          float *vol_out, float *mass_out, int overwrite_mass,
                          uint32_t t_start, uint32_t t_end, uint32_t threads,
                          uint32_t *deg_out, uint32_t *oob_out,
                          double *vol_sum_out, uint32_t *vmin_out,
                          uint32_t *vmax_out)
{
    if (deg_out) *deg_out = 0u;
    if (oob_out) *oob_out = 0u;
    if (vol_sum_out) *vol_sum_out = 0.0;
    if (vmin_out) *vmin_out = 0u;
    if (vmax_out) *vmax_out = 0u;
    if (t_start >= t_end) {
        if (overwrite_mass) {
            memset(mass_out, 0, (size_t)n_verts * sizeof(float));
        }
        return BM_OK;
    }

    const uint32_t count = t_end - t_start;
    uint32_t n_parts = resolve_threads(threads, count, 2048u);

    fem_bbox_plan plan;
    fem_plan_bboxes(tets, n_verts, t_start, t_end, n_parts, 1u, &plan);
    if (plan.oob_found != 0u) {
        if (oob_out) *oob_out = 1u;
        return BM_ERR_RANGE;
    }

    // If total bbox scratch exceeds limit, reduce n_parts cleanly.
    while (n_parts > 1u &&
           plan.total_floats * sizeof(float) > FEM_CPU_BBOX_LIMIT_BYTES) {
        n_parts = (n_parts + 1u) / 2u;
        fem_plan_bboxes(tets, n_verts, t_start, t_end, n_parts, 1u, &plan);
    }

    // Single-threaded direct fallback if even 1-part bbox exceeds limit.
    if (n_parts == 1u && overwrite_mass) {
        memset(mass_out, 0, (size_t)n_verts * sizeof(float));
        const double rho_q = 0.25 * (double)rho;
        uint32_t deg = 0u;
        double vsum = 0.0;
        for (uint32_t e = t_start; e < t_end; e++) {
            const uint32_t i0 = tets[4u * e + 0u];
            const uint32_t i1 = tets[4u * e + 1u];
            const uint32_t i2 = tets[4u * e + 2u];
            const uint32_t i3 = tets[4u * e + 3u];
            const double p0x = (double)x0[3u * (size_t)i0 + 0u];
            const double p0y = (double)x0[3u * (size_t)i0 + 1u];
            const double p0z = (double)x0[3u * (size_t)i0 + 2u];
            const double e1x = (double)x0[3u * (size_t)i1 + 0u] - p0x;
            const double e1y = (double)x0[3u * (size_t)i1 + 1u] - p0y;
            const double e1z = (double)x0[3u * (size_t)i1 + 2u] - p0z;
            const double e2x = (double)x0[3u * (size_t)i2 + 0u] - p0x;
            const double e2y = (double)x0[3u * (size_t)i2 + 1u] - p0y;
            const double e2z = (double)x0[3u * (size_t)i2 + 2u] - p0z;
            const double e3x = (double)x0[3u * (size_t)i3 + 0u] - p0x;
            const double e3y = (double)x0[3u * (size_t)i3 + 1u] - p0y;
            const double e3z = (double)x0[3u * (size_t)i3 + 2u] - p0z;
            const double c0x = e2y * e3z - e2z * e3y;
            const double c0y = e2z * e3x - e2x * e3z;
            const double c0z = e2x * e3y - e2y * e3x;
            const double det = e1x * c0x + e1y * c0y + e1z * c0z;
            const double ve = det * (1.0 / 6.0);
            float *dm = dm_inv_out + (size_t)e * 9u;
            if (!isfinite(det) || !(ve > 0.0) || (float)ve <= 0.0f ||
                !isfinite((float)ve)) {
                deg++;
                vol_out[e] = isfinite(ve) ? (float)ve : 0.0f;
                memset(dm, 0, 9u * sizeof(float));
                continue;
            }
            const double inv_det = 1.0 / det;
            dm[0] = (float)(c0x * inv_det);
            dm[1] = (float)(c0y * inv_det);
            dm[2] = (float)(c0z * inv_det);
            dm[3] = (float)((e3y * e1z - e3z * e1y) * inv_det);
            dm[4] = (float)((e3z * e1x - e3x * e1z) * inv_det);
            dm[5] = (float)((e3x * e1y - e3y * e1x) * inv_det);
            dm[6] = (float)((e1y * e2z - e1z * e2y) * inv_det);
            dm[7] = (float)((e1z * e2x - e1x * e2z) * inv_det);
            dm[8] = (float)((e1x * e2y - e1y * e2x) * inv_det);
            vol_out[e] = (float)ve;
            vsum += ve;
            const float mq = (float)(rho_q * ve);
            mass_out[i0] += mq;
            mass_out[i1] += mq;
            mass_out[i2] += mq;
            mass_out[i3] += mq;
        }
        if (deg_out) *deg_out = deg;
        if (vol_sum_out) *vol_sum_out = vsum;
        if (vmin_out) *vmin_out = plan.v_lo[0];
        if (vmax_out) *vmax_out = plan.v_hi[0];
        return deg > 0u ? BM_ERR_FORMAT : BM_OK;
    }

    int sc_slot = -1;
    float *sc = (float *)fem_scratch_borrow(
        (plan.total_floats > 0u ? plan.total_floats : 16u) * sizeof(float),
        &sc_slot);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }

    fem_prep_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.x0 = x0;
    ctx.tets = tets;
    ctx.rho = rho;
    ctx.dm_inv_out = dm_inv_out;
    ctx.vol_out = vol_out;
    ctx.mass_scratch = sc;
    ctx.plan = &plan;

    if (n_parts <= 1u) {
        fem_prep_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(fem_prep_worker, &ctx, n_parts);
    }

    uint32_t tot_deg = 0u;
    double tot_vol = 0.0;
    uint32_t g_vlo = n_verts;
    uint32_t g_vhi = 0u;
    for (uint32_t i = 0u; i < n_parts; i++) {
        tot_deg += ctx.deg[i];
        tot_vol += ctx.vol_sum[i];
        if (plan.v_hi[i] > plan.v_lo[i]) {
            if (plan.v_lo[i] < g_vlo) g_vlo = plan.v_lo[i];
            if (plan.v_hi[i] > g_vhi) g_vhi = plan.v_hi[i];
        }
    }
    if (g_vlo >= g_vhi) {
        g_vlo = 0u;
        g_vhi = 0u;
    }

    if (overwrite_mass) {
        if (g_vlo > 0u) {
            memset(mass_out, 0, (size_t)g_vlo * sizeof(float));
        }
        if (g_vhi < n_verts) {
            memset(mass_out + g_vhi, 0,
                   (size_t)(n_verts - g_vhi) * sizeof(float));
        }
    }
    if (g_vhi > g_vlo) {
        uint32_t mt = resolve_threads(threads, g_vhi - g_vlo, 4096u);
        fem_bbox_merge_ctx mc = {mass_out, sc, &plan, g_vlo,
                                 g_vhi,    1u, mt,    overwrite_mass};
        if (mt <= 1u) {
            fem_bbox_merge_worker(&mc, 0u);
        } else {
            bm_sme_pool_run(fem_bbox_merge_worker, &mc, mt);
        }
    }
    fem_scratch_release(sc_slot, sc);

    if (deg_out) *deg_out = tot_deg;
    if (vol_sum_out) *vol_sum_out = tot_vol;
    if (vmin_out) *vmin_out = g_vlo;
    if (vmax_out) *vmax_out = g_vhi;
    return tot_deg > 0u ? BM_ERR_FORMAT : BM_OK;
}

bm_status bm_cpu_fem_tet_prep_f32(uint32_t n_verts, uint32_t n_tets,
                                  const float *x0, const uint32_t *tets,
                                  float rho, float *dm_inv_out, float *vol_out,
                                  float *mass_out, const bm_fem_params *params,
                                  bm_fem_prep_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    bm_status st = bm_fem_params_check(params, 0u);
    if (st != BM_OK) {
        return st;
    }
    if (!check_mesh_dims(n_verts, n_tets) || x0 == NULL || tets == NULL ||
        dm_inv_out == NULL || vol_out == NULL || mass_out == NULL ||
        !isfinite(rho) || rho <= 0.0f) {
        return BM_ERR_ARG;
    }
    const size_t x_b = (size_t)n_verts * 3u * sizeof(float);
    const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
    const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
    const size_t v_b = (size_t)n_tets * sizeof(float);
    const size_t m_b = (size_t)n_verts * sizeof(float);
    if (ptrs_overlap(dm_inv_out, d_b, x0, x_b) ||
        ptrs_overlap(dm_inv_out, d_b, tets, t_b) ||
        ptrs_overlap(vol_out, v_b, x0, x_b) ||
        ptrs_overlap(vol_out, v_b, tets, t_b) ||
        ptrs_overlap(mass_out, m_b, x0, x_b) ||
        ptrs_overlap(mass_out, m_b, tets, t_b) ||
        ptrs_overlap(dm_inv_out, d_b, vol_out, v_b) ||
        ptrs_overlap(dm_inv_out, d_b, mass_out, m_b) ||
        ptrs_overlap(vol_out, v_b, mass_out, m_b)) {
        return BM_ERR_ARG;
    }

    uint32_t deg = 0u, oob = 0u;
    double vsum = 0.0;
    const uint32_t req_t = params != NULL ? params->threads : 0u;
    st = bm_cpu_fem_tet_prep_range(n_verts, x0, tets, rho, dm_inv_out, vol_out,
                                   mass_out, 1, 0u, n_tets, req_t, &deg, &oob,
                                   &vsum, NULL, NULL);
    if (info != NULL) {
        info->degenerate_tets = deg;
        info->oob_tets = oob;
        info->total_volume = vsum;
        info->total_mass = vsum * (double)rho;
    }
    return st;
}

// ---------------------------------------------------------------------------
// 2. Stable Neo-Hookean Hyperelastic Forces & Strain Energy (4-Tet NEON)
// ---------------------------------------------------------------------------

static inline double nh_tet_scalar(uint32_t e, const float *x,
                                   const uint32_t *tets, const float *dm_inv,
                                   const float *vol, float mu_g, float lam_g,
                                   const float *tet_lame, uint32_t v0_base,
                                   float *floc)
{
    const uint32_t i0 = tets[4u * e + 0u];
    const uint32_t i1 = tets[4u * e + 1u];
    const uint32_t i2 = tets[4u * e + 2u];
    const uint32_t i3 = tets[4u * e + 3u];
    const float *p0 = x + (size_t)i0 * 3u;
    const float *p1 = x + (size_t)i1 * 3u;
    const float *p2 = x + (size_t)i2 * 3u;
    const float *p3 = x + (size_t)i3 * 3u;

    const float ds00 = p1[0] - p0[0], ds01 = p2[0] - p0[0], ds02 = p3[0] - p0[0];
    const float ds10 = p1[1] - p0[1], ds11 = p2[1] - p0[1], ds12 = p3[1] - p0[1];
    const float ds20 = p1[2] - p0[2], ds21 = p2[2] - p0[2], ds22 = p3[2] - p0[2];

    const float *m = dm_inv + (size_t)e * 9u;
    const float m00 = m[0], m01 = m[1], m02 = m[2];
    const float m10 = m[3], m11 = m[4], m12 = m[5];
    const float m20 = m[6], m21 = m[7], m22 = m[8];

    const float f00 = fmaf(ds00, m00, fmaf(ds01, m10, ds02 * m20));
    const float f01 = fmaf(ds00, m01, fmaf(ds01, m11, ds02 * m21));
    const float f02 = fmaf(ds00, m02, fmaf(ds01, m12, ds02 * m22));
    const float f10 = fmaf(ds10, m00, fmaf(ds11, m10, ds12 * m20));
    const float f11 = fmaf(ds10, m01, fmaf(ds11, m11, ds12 * m21));
    const float f12 = fmaf(ds10, m02, fmaf(ds11, m12, ds12 * m22));
    const float f20 = fmaf(ds20, m00, fmaf(ds21, m10, ds22 * m20));
    const float f21 = fmaf(ds20, m01, fmaf(ds21, m11, ds22 * m21));
    const float f22 = fmaf(ds20, m02, fmaf(ds21, m12, ds22 * m22));

    const float c00 = fmaf(f11, f22, -f21 * f12);
    const float c10 = fmaf(f21, f02, -f01 * f22);
    const float c20 = fmaf(f01, f12, -f11 * f02);
    const float c01 = fmaf(f12, f20, -f22 * f10);
    const float c11 = fmaf(f22, f00, -f02 * f20);
    const float c21 = fmaf(f02, f10, -f12 * f00);
    const float c02 = fmaf(f10, f21, -f20 * f11);
    const float c12 = fmaf(f20, f01, -f00 * f21);
    const float c22 = fmaf(f00, f11, -f10 * f01);

    const float J = fmaf(f00, c00, fmaf(f10, c10, f20 * c20));
    const float jm1 = J - 1.0f;
    const float ic = fmaf(f00, f00,
                          fmaf(f01, f01,
                               fmaf(f02, f02,
                                    fmaf(f10, f10,
                                         fmaf(f11, f11,
                                              fmaf(f12, f12,
                                                   fmaf(f20, f20,
                                                        fmaf(f21, f21,
                                                             f22 * f22))))))));

    const float mu = tet_lame != NULL ? tet_lame[2u * (size_t)e + 0u] : mu_g;
    const float lam = tet_lame != NULL ? tet_lame[2u * (size_t)e + 1u] : lam_g;
    const float lamt = lam + mu;
    const float ve = vol[e];
    const float sc = fmaf(lamt, jm1, -mu);

    const float P00 = fmaf(mu, f00, sc * c00);
    const float P01 = fmaf(mu, f01, sc * c01);
    const float P02 = fmaf(mu, f02, sc * c02);
    const float P10 = fmaf(mu, f10, sc * c10);
    const float P11 = fmaf(mu, f11, sc * c11);
    const float P12 = fmaf(mu, f12, sc * c12);
    const float P20 = fmaf(mu, f20, sc * c20);
    const float P21 = fmaf(mu, f21, sc * c21);
    const float P22 = fmaf(mu, f22, sc * c22);

    const float nv = -ve;
    const float f1x = nv * fmaf(P00, m00, fmaf(P01, m01, P02 * m02));
    const float f1y = nv * fmaf(P10, m00, fmaf(P11, m01, P12 * m02));
    const float f1z = nv * fmaf(P20, m00, fmaf(P21, m01, P22 * m02));
    const float f2x = nv * fmaf(P00, m10, fmaf(P01, m11, P02 * m12));
    const float f2y = nv * fmaf(P10, m10, fmaf(P11, m11, P12 * m12));
    const float f2z = nv * fmaf(P20, m10, fmaf(P21, m11, P22 * m12));
    const float f3x = nv * fmaf(P00, m20, fmaf(P01, m21, P02 * m22));
    const float f3y = nv * fmaf(P10, m20, fmaf(P11, m21, P12 * m22));
    const float f3z = nv * fmaf(P20, m20, fmaf(P21, m21, P22 * m22));

    float *q0 = floc + (size_t)(i0 - v0_base) * 3u;
    float *q1 = floc + (size_t)(i1 - v0_base) * 3u;
    float *q2 = floc + (size_t)(i2 - v0_base) * 3u;
    float *q3 = floc + (size_t)(i3 - v0_base) * 3u;
    q0[0] -= (f1x + f2x + f3x);
    q0[1] -= (f1y + f2y + f3y);
    q0[2] -= (f1z + f2z + f3z);
    q1[0] += f1x;
    q1[1] += f1y;
    q1[2] += f1z;
    q2[0] += f2x;
    q2[1] += f2y;
    q2[2] += f2z;
    q3[0] += f3x;
    q3[1] += f3y;
    q3[2] += f3z;

    const double psi = 0.5 * (double)mu * ((double)ic - 3.0) -
                       (double)mu * (double)jm1 +
                       0.5 * (double)lamt * (double)jm1 * (double)jm1;
    return (double)ve * psi;
}

static double nh_tet4_neon(const uint32_t e4[4], const float *x,
                           const uint32_t *tets, const float *dm_inv,
                           const float *vol, float mu_g, float lam_g,
                           const float *tet_lame, uint32_t v0_base, float *floc,
                           int want_energy)
{
    uint32_t i0[4], i1[4], i2[4], i3[4];
    float ds00a[4], ds01a[4], ds02a[4];
    float ds10a[4], ds11a[4], ds12a[4];
    float ds20a[4], ds21a[4], ds22a[4];
    float m00a[4], m01a[4], m02a[4];
    float m10a[4], m11a[4], m12a[4];
    float m20a[4], m21a[4], m22a[4];
    float va[4], mua[4], lama[4];

    for (int k = 0; k < 4; k++) {
        const uint32_t e = e4[k];
        i0[k] = tets[4u * e + 0u];
        i1[k] = tets[4u * e + 1u];
        i2[k] = tets[4u * e + 2u];
        i3[k] = tets[4u * e + 3u];
        const float *p0 = x + (size_t)i0[k] * 3u;
        const float *p1 = x + (size_t)i1[k] * 3u;
        const float *p2 = x + (size_t)i2[k] * 3u;
        const float *p3 = x + (size_t)i3[k] * 3u;
        ds00a[k] = p1[0] - p0[0];
        ds01a[k] = p2[0] - p0[0];
        ds02a[k] = p3[0] - p0[0];
        ds10a[k] = p1[1] - p0[1];
        ds11a[k] = p2[1] - p0[1];
        ds12a[k] = p3[1] - p0[1];
        ds20a[k] = p1[2] - p0[2];
        ds21a[k] = p2[2] - p0[2];
        ds22a[k] = p3[2] - p0[2];
        const float *m = dm_inv + (size_t)e * 9u;
        m00a[k] = m[0];
        m01a[k] = m[1];
        m02a[k] = m[2];
        m10a[k] = m[3];
        m11a[k] = m[4];
        m12a[k] = m[5];
        m20a[k] = m[6];
        m21a[k] = m[7];
        m22a[k] = m[8];
        va[k] = vol[e];
        if (tet_lame != NULL) {
            mua[k] = tet_lame[2u * (size_t)e + 0u];
            lama[k] = tet_lame[2u * (size_t)e + 1u];
        }
    }

    const float32x4_t ds00 = vld1q_f32(ds00a), ds01 = vld1q_f32(ds01a),
                      ds02 = vld1q_f32(ds02a);
    const float32x4_t ds10 = vld1q_f32(ds10a), ds11 = vld1q_f32(ds11a),
                      ds12 = vld1q_f32(ds12a);
    const float32x4_t ds20 = vld1q_f32(ds20a), ds21 = vld1q_f32(ds21a),
                      ds22 = vld1q_f32(ds22a);
    const float32x4_t m00 = vld1q_f32(m00a), m01 = vld1q_f32(m01a),
                      m02 = vld1q_f32(m02a);
    const float32x4_t m10 = vld1q_f32(m10a), m11 = vld1q_f32(m11a),
                      m12 = vld1q_f32(m12a);
    const float32x4_t m20 = vld1q_f32(m20a), m21 = vld1q_f32(m21a),
                      m22 = vld1q_f32(m22a);

    const float32x4_t f00 = vfmaq_f32(vfmaq_f32(vmulq_f32(ds02, m20), ds01, m10),
                                      ds00, m00);
    const float32x4_t f01 = vfmaq_f32(vfmaq_f32(vmulq_f32(ds02, m21), ds01, m11),
                                      ds00, m01);
    const float32x4_t f02 = vfmaq_f32(vfmaq_f32(vmulq_f32(ds02, m22), ds01, m12),
                                      ds00, m02);
    const float32x4_t f10 = vfmaq_f32(vfmaq_f32(vmulq_f32(ds12, m20), ds11, m10),
                                      ds10, m00);
    const float32x4_t f11 = vfmaq_f32(vfmaq_f32(vmulq_f32(ds12, m21), ds11, m11),
                                      ds10, m01);
    const float32x4_t f12 = vfmaq_f32(vfmaq_f32(vmulq_f32(ds12, m22), ds11, m12),
                                      ds10, m02);
    const float32x4_t f20 = vfmaq_f32(vfmaq_f32(vmulq_f32(ds22, m20), ds21, m10),
                                      ds20, m00);
    const float32x4_t f21 = vfmaq_f32(vfmaq_f32(vmulq_f32(ds22, m21), ds21, m11),
                                      ds20, m01);
    const float32x4_t f22 = vfmaq_f32(vfmaq_f32(vmulq_f32(ds22, m22), ds21, m12),
                                      ds20, m02);

    const float32x4_t c00 = vfmsq_f32(vmulq_f32(f11, f22), f21, f12);
    const float32x4_t c10 = vfmsq_f32(vmulq_f32(f21, f02), f01, f22);
    const float32x4_t c20 = vfmsq_f32(vmulq_f32(f01, f12), f11, f02);
    const float32x4_t c01 = vfmsq_f32(vmulq_f32(f12, f20), f22, f10);
    const float32x4_t c11 = vfmsq_f32(vmulq_f32(f22, f00), f02, f20);
    const float32x4_t c21 = vfmsq_f32(vmulq_f32(f02, f10), f12, f00);
    const float32x4_t c02 = vfmsq_f32(vmulq_f32(f10, f21), f20, f11);
    const float32x4_t c12 = vfmsq_f32(vmulq_f32(f20, f01), f00, f21);
    const float32x4_t c22 = vfmsq_f32(vmulq_f32(f00, f11), f10, f01);

    const float32x4_t J =
        vfmaq_f32(vfmaq_f32(vmulq_f32(f20, c20), f10, c10), f00, c00);
    const float32x4_t jm1 = vsubq_f32(J, vdupq_n_f32(1.0f));

    const float32x4_t vmu =
        tet_lame != NULL ? vld1q_f32(mua) : vdupq_n_f32(mu_g);
    const float32x4_t vlam =
        tet_lame != NULL ? vld1q_f32(lama) : vdupq_n_f32(lam_g);
    const float32x4_t vlamt = vaddq_f32(vlam, vmu);
    const float32x4_t sc = vfmaq_f32(vnegq_f32(vmu), vlamt, jm1);
    const float32x4_t nv = vnegq_f32(vld1q_f32(va));

    const float32x4_t P00 = vfmaq_f32(vmulq_f32(sc, c00), vmu, f00);
    const float32x4_t P01 = vfmaq_f32(vmulq_f32(sc, c01), vmu, f01);
    const float32x4_t P02 = vfmaq_f32(vmulq_f32(sc, c02), vmu, f02);
    const float32x4_t P10 = vfmaq_f32(vmulq_f32(sc, c10), vmu, f10);
    const float32x4_t P11 = vfmaq_f32(vmulq_f32(sc, c11), vmu, f11);
    const float32x4_t P12 = vfmaq_f32(vmulq_f32(sc, c12), vmu, f12);
    const float32x4_t P20 = vfmaq_f32(vmulq_f32(sc, c20), vmu, f20);
    const float32x4_t P21 = vfmaq_f32(vmulq_f32(sc, c21), vmu, f21);
    const float32x4_t P22 = vfmaq_f32(vmulq_f32(sc, c22), vmu, f22);

    float h1x[4], h1y[4], h1z[4];
    float h2x[4], h2y[4], h2z[4];
    float h3x[4], h3y[4], h3z[4];
    vst1q_f32(h1x, vmulq_f32(nv, vfmaq_f32(vfmaq_f32(vmulq_f32(P02, m02), P01,
                                                     m01),
                                           P00, m00)));
    vst1q_f32(h1y, vmulq_f32(nv, vfmaq_f32(vfmaq_f32(vmulq_f32(P12, m02), P11,
                                                     m01),
                                           P10, m00)));
    vst1q_f32(h1z, vmulq_f32(nv, vfmaq_f32(vfmaq_f32(vmulq_f32(P22, m02), P21,
                                                     m01),
                                           P20, m00)));
    vst1q_f32(h2x, vmulq_f32(nv, vfmaq_f32(vfmaq_f32(vmulq_f32(P02, m12), P01,
                                                     m11),
                                           P00, m10)));
    vst1q_f32(h2y, vmulq_f32(nv, vfmaq_f32(vfmaq_f32(vmulq_f32(P12, m12), P11,
                                                     m11),
                                           P10, m10)));
    vst1q_f32(h2z, vmulq_f32(nv, vfmaq_f32(vfmaq_f32(vmulq_f32(P22, m12), P21,
                                                     m11),
                                           P20, m10)));
    vst1q_f32(h3x, vmulq_f32(nv, vfmaq_f32(vfmaq_f32(vmulq_f32(P02, m22), P01,
                                                     m21),
                                           P00, m20)));
    vst1q_f32(h3y, vmulq_f32(nv, vfmaq_f32(vfmaq_f32(vmulq_f32(P12, m22), P11,
                                                     m21),
                                           P10, m20)));
    vst1q_f32(h3z, vmulq_f32(nv, vfmaq_f32(vfmaq_f32(vmulq_f32(P22, m22), P21,
                                                     m21),
                                           P20, m20)));

    for (int k = 0; k < 4; k++) {
        float *q0 = floc + (size_t)(i0[k] - v0_base) * 3u;
        float *q1 = floc + (size_t)(i1[k] - v0_base) * 3u;
        float *q2 = floc + (size_t)(i2[k] - v0_base) * 3u;
        float *q3 = floc + (size_t)(i3[k] - v0_base) * 3u;
        q0[0] -= (h1x[k] + h2x[k] + h3x[k]);
        q0[1] -= (h1y[k] + h2y[k] + h3y[k]);
        q0[2] -= (h1z[k] + h2z[k] + h3z[k]);
        q1[0] += h1x[k];
        q1[1] += h1y[k];
        q1[2] += h1z[k];
        q2[0] += h2x[k];
        q2[1] += h2y[k];
        q2[2] += h2z[k];
        q3[0] += h3x[k];
        q3[1] += h3y[k];
        q3[2] += h3z[k];
    }

    if (!want_energy) {
        return 0.0;
    }
    float32x4_t ic = vmulq_f32(f00, f00);
    ic = vfmaq_f32(ic, f01, f01);
    ic = vfmaq_f32(ic, f02, f02);
    ic = vfmaq_f32(ic, f10, f10);
    ic = vfmaq_f32(ic, f11, f11);
    ic = vfmaq_f32(ic, f12, f12);
    ic = vfmaq_f32(ic, f20, f20);
    ic = vfmaq_f32(ic, f21, f21);
    ic = vfmaq_f32(ic, f22, f22);
    float ica[4], jm1a[4];
    vst1q_f32(ica, ic);
    vst1q_f32(jm1a, jm1);
    double esum = 0.0;
    for (int k = 0; k < 4; k++) {
        const double mu = tet_lame != NULL ? (double)mua[k] : (double)mu_g;
        const double lam = tet_lame != NULL ? (double)lama[k] : (double)lam_g;
        const double jm = (double)jm1a[k];
        const double psi = 0.5 * mu * ((double)ica[k] - 3.0) - mu * jm +
                           0.5 * (lam + mu) * jm * jm;
        esum += (double)va[k] * psi;
    }
    return esum;
}

typedef struct fem_nh_bbox_ctx {
    const float *x;
    const uint32_t *tets;
    const float *dm_inv;
    const float *vol;
    float mu;
    float lam;
    const float *tet_lame;
    float *scratch;
    const fem_bbox_plan *plan;
    int want_energy;
    double energy[BM_FEM_MAX_THREADS];
} fem_nh_bbox_ctx;

static void fem_nh_bbox_worker(void *vctx, uint32_t tid)
{
    fem_nh_bbox_ctx *c = (fem_nh_bbox_ctx *)vctx;
    const fem_bbox_plan *p = c->plan;
    const uint32_t lo = p->t_lo[tid];
    const uint32_t hi = p->t_hi[tid];
    const uint32_t v0_base = p->v_lo[tid];
    const size_t span = (size_t)(p->v_hi[tid] - v0_base);
    float *floc = c->scratch + p->buf_off[tid];
    if (span > 0u) {
        memset(floc, 0, span * 3u * sizeof(float));
    }
    double esum = 0.0;
    uint32_t e = lo;
    for (; e + 4u <= hi; e += 4u) {
        const uint32_t e4[4] = {e, e + 1u, e + 2u, e + 3u};
        esum += nh_tet4_neon(e4, c->x, c->tets, c->dm_inv, c->vol, c->mu,
                             c->lam, c->tet_lame, v0_base, floc,
                             c->want_energy);
    }
    for (; e < hi; e++) {
        esum += nh_tet_scalar(e, c->x, c->tets, c->dm_inv, c->vol, c->mu,
                              c->lam, c->tet_lame, v0_base, floc);
    }
    c->energy[tid] = esum;
}

typedef struct fem_nh_color_ctx {
    const float *x;
    const uint32_t *tets;
    const float *dm_inv;
    const float *vol;
    float mu;
    float lam;
    const float *tet_lame;
    const uint32_t *tet_order;
    uint32_t c_lo;
    uint32_t c_hi;
    uint32_t threads;
    float *f_out;
    int want_energy;
    double energy[BM_FEM_MAX_THREADS];
} fem_nh_color_ctx;

static void fem_nh_color_worker(void *vctx, uint32_t tid)
{
    fem_nh_color_ctx *c = (fem_nh_color_ctx *)vctx;
    const uint32_t cnt = c->c_hi - c->c_lo;
    const uint32_t lo =
        c->c_lo + (uint32_t)(((uint64_t)cnt * tid) / c->threads);
    const uint32_t hi =
        c->c_lo + (uint32_t)(((uint64_t)cnt * (tid + 1u)) / c->threads);
    double esum = 0.0;
    uint32_t k = lo;
    if (c->tet_order == NULL) {
        for (; k + 4u <= hi; k += 4u) {
            const uint32_t e4[4] = {k, k + 1u, k + 2u, k + 3u};
            esum += nh_tet4_neon(e4, c->x, c->tets, c->dm_inv, c->vol, c->mu,
                                 c->lam, c->tet_lame, 0u, c->f_out,
                                 c->want_energy);
        }
        for (; k < hi; k++) {
            esum += nh_tet_scalar(k, c->x, c->tets, c->dm_inv, c->vol, c->mu,
                                  c->lam, c->tet_lame, 0u, c->f_out);
        }
    } else {
        for (; k + 4u <= hi; k += 4u) {
            const uint32_t e4[4] = {c->tet_order[k], c->tet_order[k + 1u],
                                    c->tet_order[k + 2u], c->tet_order[k + 3u]};
            esum += nh_tet4_neon(e4, c->x, c->tets, c->dm_inv, c->vol, c->mu,
                                 c->lam, c->tet_lame, 0u, c->f_out,
                                 c->want_energy);
        }
        for (; k < hi; k++) {
            esum += nh_tet_scalar(c->tet_order[k], c->x, c->tets, c->dm_inv,
                                  c->vol, c->mu, c->lam, c->tet_lame, 0u,
                                  c->f_out);
        }
    }
    c->energy[tid] = esum;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_fem_tet_neohookean_range(uint32_t n_verts, const float *x,
                                const uint32_t *tets, const float *dm_inv,
                                const float *vol, float mu, float lam,
                                const float *tet_lame, float *f_out,
                                int accumulate, uint32_t t_start,
                                uint32_t t_end, uint32_t threads,
                                int want_energy, double *energy_out,
                                uint32_t *vmin_out, uint32_t *vmax_out)
{
    if (energy_out) *energy_out = 0.0;
    if (vmin_out) *vmin_out = 0u;
    if (vmax_out) *vmax_out = 0u;
    if (t_start >= t_end) {
        if (!accumulate) {
            memset(f_out, 0, (size_t)n_verts * 3u * sizeof(float));
        }
        return BM_OK;
    }

    const uint32_t count = t_end - t_start;
    uint32_t n_parts = resolve_threads(threads, count, 1024u);

    fem_bbox_plan plan;
    fem_plan_bboxes(tets, n_verts, t_start, t_end, n_parts, 3u, &plan);
    if (plan.oob_found != 0u) {
        return BM_ERR_RANGE;
    }

    while (n_parts > 1u &&
           plan.total_floats * sizeof(float) > FEM_CPU_BBOX_LIMIT_BYTES) {
        n_parts = (n_parts + 1u) / 2u;
        fem_plan_bboxes(tets, n_verts, t_start, t_end, n_parts, 3u, &plan);
    }

    // Direct 1-thread path avoids scratch allocation completely!
    if (n_parts == 1u) {
        const uint32_t vlo = plan.v_lo[0];
        const uint32_t vhi = plan.v_hi[0];
        if (!accumulate) {
            if (vmin_out != NULL) {
                memset(f_out + (size_t)vlo * 3u, 0,
                       (size_t)(vhi - vlo) * 3u * sizeof(float));
            } else {
                memset(f_out, 0, (size_t)n_verts * 3u * sizeof(float));
            }
        }
        double esum = 0.0;
        uint32_t e = t_start;
        for (; e + 4u <= t_end; e += 4u) {
            const uint32_t e4[4] = {e, e + 1u, e + 2u, e + 3u};
            esum += nh_tet4_neon(e4, x, tets, dm_inv, vol, mu, lam, tet_lame,
                                 0u, f_out, want_energy);
        }
        for (; e < t_end; e++) {
            esum += nh_tet_scalar(e, x, tets, dm_inv, vol, mu, lam, tet_lame,
                                  0u, f_out);
        }
        if (energy_out) *energy_out = esum;
        if (vmin_out) *vmin_out = vlo;
        if (vmax_out) *vmax_out = vhi;
        return BM_OK;
    }

    int sc_slot = -1;
    float *sc = (float *)fem_scratch_borrow(
        (plan.total_floats > 0u ? plan.total_floats : 32u) * sizeof(float),
        &sc_slot);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }

    fem_nh_bbox_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.x = x;
    ctx.tets = tets;
    ctx.dm_inv = dm_inv;
    ctx.vol = vol;
    ctx.mu = mu;
    ctx.lam = lam;
    ctx.tet_lame = tet_lame;
    ctx.scratch = sc;
    ctx.plan = &plan;
    ctx.want_energy = want_energy;

    bm_sme_pool_run(fem_nh_bbox_worker, &ctx, n_parts);

    double esum = 0.0;
    uint32_t g_vlo = n_verts;
    uint32_t g_vhi = 0u;
    for (uint32_t i = 0u; i < n_parts; i++) {
        esum += ctx.energy[i];
        if (plan.v_hi[i] > plan.v_lo[i]) {
            if (plan.v_lo[i] < g_vlo) g_vlo = plan.v_lo[i];
            if (plan.v_hi[i] > g_vhi) g_vhi = plan.v_hi[i];
        }
    }
    if (g_vlo >= g_vhi) {
        g_vlo = 0u;
        g_vhi = 0u;
    }

    if (!accumulate && vmin_out == NULL) {
        if (g_vlo > 0u) {
            memset(f_out, 0, (size_t)g_vlo * 3u * sizeof(float));
        }
        if (g_vhi < n_verts) {
            memset(f_out + (size_t)g_vhi * 3u, 0,
                   (size_t)(n_verts - g_vhi) * 3u * sizeof(float));
        }
    }
    if (g_vhi > g_vlo) {
        uint32_t mt = resolve_threads(threads, g_vhi - g_vlo, 4096u);
        fem_bbox_merge_ctx mc = {f_out, sc, &plan, g_vlo,
                                 g_vhi, 3u, mt,    !accumulate};
        if (mt <= 1u) {
            fem_bbox_merge_worker(&mc, 0u);
        } else {
            bm_sme_pool_run(fem_bbox_merge_worker, &mc, mt);
        }
    }
    fem_scratch_release(sc_slot, sc);

    if (energy_out) *energy_out = esum;
    if (vmin_out) *vmin_out = g_vlo;
    if (vmax_out) *vmax_out = g_vhi;
    return BM_OK;
}

bm_status bm_cpu_fem_tet_neohookean_f32(
    uint32_t n_verts, uint32_t n_tets, const float *x, const uint32_t *tets,
    const float *dm_inv, const float *vol, const bm_fem_material *mat,
    const float *tet_lame, const bm_fem_tet_coloring *coloring, float *f_out,
    double *energy_out, const bm_fem_params *params,
    bm_fem_neohookean_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (energy_out != NULL) {
        *energy_out = 0.0;
    }
    bm_status st = bm_fem_params_check(params, BM_FEM_FORCE_ACCUMULATE);
    if (st != BM_OK) {
        return st;
    }
    if (tet_lame == NULL) {
        st = bm_fem_material_check(mat);
        if (st != BM_OK) {
            return st;
        }
    }
    if (!check_mesh_dims(n_verts, n_tets) || x == NULL || tets == NULL ||
        dm_inv == NULL || vol == NULL || f_out == NULL ||
        !check_coloring(coloring, n_verts, n_tets)) {
        return BM_ERR_ARG;
    }

    const size_t x_b = (size_t)n_verts * 3u * sizeof(float);
    const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
    const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
    const size_t v_b = (size_t)n_tets * sizeof(float);
    const size_t l_b = (size_t)n_tets * 2u * sizeof(float);
    if (ptrs_overlap(f_out, x_b, x, x_b) ||
        ptrs_overlap(f_out, x_b, tets, t_b) ||
        ptrs_overlap(f_out, x_b, dm_inv, d_b) ||
        ptrs_overlap(f_out, x_b, vol, v_b) ||
        (tet_lame != NULL && ptrs_overlap(f_out, x_b, tet_lame, l_b))) {
        return BM_ERR_ARG;
    }

    const int acc =
        (params != NULL && (params->flags & BM_FEM_FORCE_ACCUMULATE) != 0u);
    const uint32_t req_t = params != NULL ? params->threads : 0u;
    const int want_e = (energy_out != NULL || info != NULL);
    const float mu = mat != NULL ? mat->mu : 1.0f;
    const float lam = mat != NULL ? mat->lambda : 1.0f;

    if (coloring != NULL) {
        // Validate vertex indices before conflict-free colored accumulation.
        for (uint32_t e = 0u; e < n_tets; e++) {
            const uint32_t idx =
                coloring->tet_order != NULL ? coloring->tet_order[e] : e;
            if (idx >= n_tets) {
                return BM_ERR_RANGE;
            }
            if (tets[4u * idx + 0u] >= n_verts ||
                tets[4u * idx + 1u] >= n_verts ||
                tets[4u * idx + 2u] >= n_verts ||
                tets[4u * idx + 3u] >= n_verts) {
                return BM_ERR_RANGE;
            }
        }
        if (!acc) {
            memset(f_out, 0, x_b);
        }
        double total_e = 0.0;
        for (uint32_t col = 0u; col < coloring->n_colors; col++) {
            const uint32_t lo = coloring->color_offsets[col];
            const uint32_t hi = coloring->color_offsets[col + 1u];
            if (lo >= hi) {
                continue;
            }
            uint32_t nt = resolve_threads(req_t, hi - lo, 512u);
            fem_nh_color_ctx cc;
            memset(&cc, 0, sizeof cc);
            cc.x = x;
            cc.tets = tets;
            cc.dm_inv = dm_inv;
            cc.vol = vol;
            cc.mu = mu;
            cc.lam = lam;
            cc.tet_lame = tet_lame;
            cc.tet_order = coloring->tet_order;
            cc.c_lo = lo;
            cc.c_hi = hi;
            cc.threads = nt;
            cc.f_out = f_out;
            cc.want_energy = want_e;
            if (nt <= 1u) {
                fem_nh_color_worker(&cc, 0u);
            } else {
                bm_sme_pool_run(fem_nh_color_worker, &cc, nt);
            }
            for (uint32_t i = 0u; i < nt; i++) {
                total_e += cc.energy[i];
            }
        }
        if (energy_out != NULL) *energy_out = total_e;
        if (info != NULL) info->elastic_energy = total_e;
        return BM_OK;
    }

    double total_e = 0.0;
    st = bm_cpu_fem_tet_neohookean_range(n_verts, x, tets, dm_inv, vol, mu, lam,
                                         tet_lame, f_out, acc, 0u, n_tets,
                                         req_t, want_e, &total_e, NULL, NULL);
    if (st == BM_OK) {
        if (energy_out != NULL) *energy_out = total_e;
        if (info != NULL) info->elastic_energy = total_e;
    }
    return st;
}

// ---------------------------------------------------------------------------
// 3. Matrix-Free Linear Elasticity Operator y = (alpha_m * M + K) * u
// ---------------------------------------------------------------------------

static inline void stiff_tet_scalar(uint32_t e, const float *u,
                                    const uint32_t *tets, const float *dm_inv,
                                    const float *vol, float mu_g, float lam_g,
                                    const float *tet_lame, uint32_t v0_base,
                                    float *yloc)
{
    const uint32_t i0 = tets[4u * e + 0u];
    const uint32_t i1 = tets[4u * e + 1u];
    const uint32_t i2 = tets[4u * e + 2u];
    const uint32_t i3 = tets[4u * e + 3u];
    const float *u0 = u + (size_t)i0 * 3u;
    const float *u1 = u + (size_t)i1 * 3u;
    const float *u2 = u + (size_t)i2 * 3u;
    const float *u3 = u + (size_t)i3 * 3u;

    const float du00 = u1[0] - u0[0], du01 = u2[0] - u0[0], du02 = u3[0] - u0[0];
    const float du10 = u1[1] - u0[1], du11 = u2[1] - u0[1], du12 = u3[1] - u0[1];
    const float du20 = u1[2] - u0[2], du21 = u2[2] - u0[2], du22 = u3[2] - u0[2];

    const float *m = dm_inv + (size_t)e * 9u;
    const float m00 = m[0], m01 = m[1], m02 = m[2];
    const float m10 = m[3], m11 = m[4], m12 = m[5];
    const float m20 = m[6], m21 = m[7], m22 = m[8];

    const float g00 = fmaf(du00, m00, fmaf(du01, m10, du02 * m20));
    const float g01 = fmaf(du00, m01, fmaf(du01, m11, du02 * m21));
    const float g02 = fmaf(du00, m02, fmaf(du01, m12, du02 * m22));
    const float g10 = fmaf(du10, m00, fmaf(du11, m10, du12 * m20));
    const float g11 = fmaf(du10, m01, fmaf(du11, m11, du12 * m21));
    const float g12 = fmaf(du10, m02, fmaf(du11, m12, du12 * m22));
    const float g20 = fmaf(du20, m00, fmaf(du21, m10, du22 * m20));
    const float g21 = fmaf(du20, m01, fmaf(du21, m11, du22 * m21));
    const float g22 = fmaf(du20, m02, fmaf(du21, m12, du22 * m22));

    const float mu = tet_lame != NULL ? tet_lame[2u * (size_t)e + 0u] : mu_g;
    const float lam = tet_lame != NULL ? tet_lame[2u * (size_t)e + 1u] : lam_g;
    const float two_mu = 2.0f * mu;
    const float ltr = lam * (g00 + g11 + g22);

    const float s00 = fmaf(two_mu, g00, ltr);
    const float s11 = fmaf(two_mu, g11, ltr);
    const float s22 = fmaf(two_mu, g22, ltr);
    const float s01 = mu * (g01 + g10);
    const float s02 = mu * (g02 + g20);
    const float s12 = mu * (g12 + g21);

    const float ve = vol[e];
    const float y1x = ve * fmaf(s00, m00, fmaf(s01, m01, s02 * m02));
    const float y1y = ve * fmaf(s01, m00, fmaf(s11, m01, s12 * m02));
    const float y1z = ve * fmaf(s02, m00, fmaf(s12, m01, s22 * m02));
    const float y2x = ve * fmaf(s00, m10, fmaf(s01, m11, s02 * m12));
    const float y2y = ve * fmaf(s01, m10, fmaf(s11, m11, s12 * m12));
    const float y2z = ve * fmaf(s02, m10, fmaf(s12, m11, s22 * m12));
    const float y3x = ve * fmaf(s00, m20, fmaf(s01, m21, s02 * m22));
    const float y3y = ve * fmaf(s01, m20, fmaf(s11, m21, s12 * m22));
    const float y3z = ve * fmaf(s02, m20, fmaf(s12, m21, s22 * m22));

    float *q0 = yloc + (size_t)(i0 - v0_base) * 3u;
    float *q1 = yloc + (size_t)(i1 - v0_base) * 3u;
    float *q2 = yloc + (size_t)(i2 - v0_base) * 3u;
    float *q3 = yloc + (size_t)(i3 - v0_base) * 3u;
    q0[0] -= (y1x + y2x + y3x);
    q0[1] -= (y1y + y2y + y3y);
    q0[2] -= (y1z + y2z + y3z);
    q1[0] += y1x;
    q1[1] += y1y;
    q1[2] += y1z;
    q2[0] += y2x;
    q2[1] += y2y;
    q2[2] += y2z;
    q3[0] += y3x;
    q3[1] += y3y;
    q3[2] += y3z;
}

static void stiff_tet4_neon(const uint32_t e4[4], const float *u,
                            const uint32_t *tets, const float *dm_inv,
                            const float *vol, float mu_g, float lam_g,
                            const float *tet_lame, uint32_t v0_base,
                            float *yloc)
{
    uint32_t i0[4], i1[4], i2[4], i3[4];
    float du00a[4], du01a[4], du02a[4];
    float du10a[4], du11a[4], du12a[4];
    float du20a[4], du21a[4], du22a[4];
    float m00a[4], m01a[4], m02a[4];
    float m10a[4], m11a[4], m12a[4];
    float m20a[4], m21a[4], m22a[4];
    float va[4], mua[4], lama[4];

    for (int k = 0; k < 4; k++) {
        const uint32_t e = e4[k];
        i0[k] = tets[4u * e + 0u];
        i1[k] = tets[4u * e + 1u];
        i2[k] = tets[4u * e + 2u];
        i3[k] = tets[4u * e + 3u];
        const float *u0 = u + (size_t)i0[k] * 3u;
        const float *u1 = u + (size_t)i1[k] * 3u;
        const float *u2 = u + (size_t)i2[k] * 3u;
        const float *u3 = u + (size_t)i3[k] * 3u;
        du00a[k] = u1[0] - u0[0];
        du01a[k] = u2[0] - u0[0];
        du02a[k] = u3[0] - u0[0];
        du10a[k] = u1[1] - u0[1];
        du11a[k] = u2[1] - u0[1];
        du12a[k] = u3[1] - u0[1];
        du20a[k] = u1[2] - u0[2];
        du21a[k] = u2[2] - u0[2];
        du22a[k] = u3[2] - u0[2];
        const float *m = dm_inv + (size_t)e * 9u;
        m00a[k] = m[0];
        m01a[k] = m[1];
        m02a[k] = m[2];
        m10a[k] = m[3];
        m11a[k] = m[4];
        m12a[k] = m[5];
        m20a[k] = m[6];
        m21a[k] = m[7];
        m22a[k] = m[8];
        va[k] = vol[e];
        if (tet_lame != NULL) {
            mua[k] = tet_lame[2u * (size_t)e + 0u];
            lama[k] = tet_lame[2u * (size_t)e + 1u];
        }
    }

    const float32x4_t du00 = vld1q_f32(du00a), du01 = vld1q_f32(du01a),
                      du02 = vld1q_f32(du02a);
    const float32x4_t du10 = vld1q_f32(du10a), du11 = vld1q_f32(du11a),
                      du12 = vld1q_f32(du12a);
    const float32x4_t du20 = vld1q_f32(du20a), du21 = vld1q_f32(du21a),
                      du22 = vld1q_f32(du22a);
    const float32x4_t m00 = vld1q_f32(m00a), m01 = vld1q_f32(m01a),
                      m02 = vld1q_f32(m02a);
    const float32x4_t m10 = vld1q_f32(m10a), m11 = vld1q_f32(m11a),
                      m12 = vld1q_f32(m12a);
    const float32x4_t m20 = vld1q_f32(m20a), m21 = vld1q_f32(m21a),
                      m22 = vld1q_f32(m22a);

    const float32x4_t g00 =
        vfmaq_f32(vfmaq_f32(vmulq_f32(du02, m20), du01, m10), du00, m00);
    const float32x4_t g01 =
        vfmaq_f32(vfmaq_f32(vmulq_f32(du02, m21), du01, m11), du00, m01);
    const float32x4_t g02 =
        vfmaq_f32(vfmaq_f32(vmulq_f32(du02, m22), du01, m12), du00, m02);
    const float32x4_t g10 =
        vfmaq_f32(vfmaq_f32(vmulq_f32(du12, m20), du11, m10), du10, m00);
    const float32x4_t g11 =
        vfmaq_f32(vfmaq_f32(vmulq_f32(du12, m21), du11, m11), du10, m01);
    const float32x4_t g12 =
        vfmaq_f32(vfmaq_f32(vmulq_f32(du12, m22), du11, m12), du10, m02);
    const float32x4_t g20 =
        vfmaq_f32(vfmaq_f32(vmulq_f32(du22, m20), du21, m10), du20, m00);
    const float32x4_t g21 =
        vfmaq_f32(vfmaq_f32(vmulq_f32(du22, m21), du21, m11), du20, m01);
    const float32x4_t g22 =
        vfmaq_f32(vfmaq_f32(vmulq_f32(du22, m22), du21, m12), du20, m02);

    const float32x4_t vmu =
        tet_lame != NULL ? vld1q_f32(mua) : vdupq_n_f32(mu_g);
    const float32x4_t vlam =
        tet_lame != NULL ? vld1q_f32(lama) : vdupq_n_f32(lam_g);
    const float32x4_t v2mu = vaddq_f32(vmu, vmu);
    const float32x4_t ltr = vmulq_f32(vlam, vaddq_f32(vaddq_f32(g00, g11), g22));

    const float32x4_t s00 = vfmaq_f32(ltr, v2mu, g00);
    const float32x4_t s11 = vfmaq_f32(ltr, v2mu, g11);
    const float32x4_t s22 = vfmaq_f32(ltr, v2mu, g22);
    const float32x4_t s01 = vmulq_f32(vmu, vaddq_f32(g01, g10));
    const float32x4_t s02 = vmulq_f32(vmu, vaddq_f32(g02, g20));
    const float32x4_t s12 = vmulq_f32(vmu, vaddq_f32(g12, g21));
    const float32x4_t vv = vld1q_f32(va);

    float y1x[4], y1y[4], y1z[4];
    float y2x[4], y2y[4], y2z[4];
    float y3x[4], y3y[4], y3z[4];
    vst1q_f32(y1x, vmulq_f32(vv, vfmaq_f32(vfmaq_f32(vmulq_f32(s02, m02), s01,
                                                     m01),
                                           s00, m00)));
    vst1q_f32(y1y, vmulq_f32(vv, vfmaq_f32(vfmaq_f32(vmulq_f32(s12, m02), s11,
                                                     m01),
                                           s01, m00)));
    vst1q_f32(y1z, vmulq_f32(vv, vfmaq_f32(vfmaq_f32(vmulq_f32(s22, m02), s12,
                                                     m01),
                                           s02, m00)));
    vst1q_f32(y2x, vmulq_f32(vv, vfmaq_f32(vfmaq_f32(vmulq_f32(s02, m12), s01,
                                                     m11),
                                           s00, m10)));
    vst1q_f32(y2y, vmulq_f32(vv, vfmaq_f32(vfmaq_f32(vmulq_f32(s12, m12), s11,
                                                     m11),
                                           s01, m10)));
    vst1q_f32(y2z, vmulq_f32(vv, vfmaq_f32(vfmaq_f32(vmulq_f32(s22, m12), s12,
                                                     m11),
                                           s02, m10)));
    vst1q_f32(y3x, vmulq_f32(vv, vfmaq_f32(vfmaq_f32(vmulq_f32(s02, m22), s01,
                                                     m21),
                                           s00, m20)));
    vst1q_f32(y3y, vmulq_f32(vv, vfmaq_f32(vfmaq_f32(vmulq_f32(s12, m22), s11,
                                                     m21),
                                           s01, m20)));
    vst1q_f32(y3z, vmulq_f32(vv, vfmaq_f32(vfmaq_f32(vmulq_f32(s22, m22), s12,
                                                     m21),
                                           s02, m20)));

    for (int k = 0; k < 4; k++) {
        float *q0 = yloc + (size_t)(i0[k] - v0_base) * 3u;
        float *q1 = yloc + (size_t)(i1[k] - v0_base) * 3u;
        float *q2 = yloc + (size_t)(i2[k] - v0_base) * 3u;
        float *q3 = yloc + (size_t)(i3[k] - v0_base) * 3u;
        q0[0] -= (y1x[k] + y2x[k] + y3x[k]);
        q0[1] -= (y1y[k] + y2y[k] + y3y[k]);
        q0[2] -= (y1z[k] + y2z[k] + y3z[k]);
        q1[0] += y1x[k];
        q1[1] += y1y[k];
        q1[2] += y1z[k];
        q2[0] += y2x[k];
        q2[1] += y2y[k];
        q2[2] += y2z[k];
        q3[0] += y3x[k];
        q3[1] += y3y[k];
        q3[2] += y3z[k];
    }
}

typedef struct fem_stiff_bbox_ctx {
    const float *u;
    const uint32_t *tets;
    const float *dm_inv;
    const float *vol;
    float mu;
    float lam;
    const float *tet_lame;
    float *scratch;
    const fem_bbox_plan *plan;
} fem_stiff_bbox_ctx;

static void fem_stiff_bbox_worker(void *vctx, uint32_t tid)
{
    fem_stiff_bbox_ctx *c = (fem_stiff_bbox_ctx *)vctx;
    const fem_bbox_plan *p = c->plan;
    const uint32_t lo = p->t_lo[tid];
    const uint32_t hi = p->t_hi[tid];
    const uint32_t v0_base = p->v_lo[tid];
    const size_t span = (size_t)(p->v_hi[tid] - v0_base);
    float *yloc = c->scratch + p->buf_off[tid];
    if (span > 0u) {
        memset(yloc, 0, span * 3u * sizeof(float));
    }
    uint32_t e = lo;
    for (; e + 4u <= hi; e += 4u) {
        const uint32_t e4[4] = {e, e + 1u, e + 2u, e + 3u};
        stiff_tet4_neon(e4, c->u, c->tets, c->dm_inv, c->vol, c->mu, c->lam,
                        c->tet_lame, v0_base, yloc);
    }
    for (; e < hi; e++) {
        stiff_tet_scalar(e, c->u, c->tets, c->dm_inv, c->vol, c->mu, c->lam,
                         c->tet_lame, v0_base, yloc);
    }
}

typedef struct fem_stiff_color_ctx {
    const float *u;
    const uint32_t *tets;
    const float *dm_inv;
    const float *vol;
    float mu;
    float lam;
    const float *tet_lame;
    const uint32_t *tet_order;
    uint32_t c_lo;
    uint32_t c_hi;
    uint32_t threads;
    float *y_out;
} fem_stiff_color_ctx;

static void fem_stiff_color_worker(void *vctx, uint32_t tid)
{
    fem_stiff_color_ctx *c = (fem_stiff_color_ctx *)vctx;
    const uint32_t cnt = c->c_hi - c->c_lo;
    const uint32_t lo =
        c->c_lo + (uint32_t)(((uint64_t)cnt * tid) / c->threads);
    const uint32_t hi =
        c->c_lo + (uint32_t)(((uint64_t)cnt * (tid + 1u)) / c->threads);
    uint32_t k = lo;
    if (c->tet_order == NULL) {
        for (; k + 4u <= hi; k += 4u) {
            const uint32_t e4[4] = {k, k + 1u, k + 2u, k + 3u};
            stiff_tet4_neon(e4, c->u, c->tets, c->dm_inv, c->vol, c->mu, c->lam,
                            c->tet_lame, 0u, c->y_out);
        }
        for (; k < hi; k++) {
            stiff_tet_scalar(k, c->u, c->tets, c->dm_inv, c->vol, c->mu, c->lam,
                             c->tet_lame, 0u, c->y_out);
        }
    } else {
        for (; k + 4u <= hi; k += 4u) {
            const uint32_t e4[4] = {c->tet_order[k], c->tet_order[k + 1u],
                                    c->tet_order[k + 2u], c->tet_order[k + 3u]};
            stiff_tet4_neon(e4, c->u, c->tets, c->dm_inv, c->vol, c->mu, c->lam,
                            c->tet_lame, 0u, c->y_out);
        }
        for (; k < hi; k++) {
            stiff_tet_scalar(c->tet_order[k], c->u, c->tets, c->dm_inv, c->vol,
                             c->mu, c->lam, c->tet_lame, 0u, c->y_out);
        }
    }
}

typedef struct fem_mass_add_ctx {
    float *y;
    const float *u;
    const float *mass;
    float alpha_m;
    uint32_t n_verts;
    uint32_t threads;
} fem_mass_add_ctx;

static void fem_mass_add_worker(void *vctx, uint32_t tid)
{
    const fem_mass_add_ctx *c = (const fem_mass_add_ctx *)vctx;
    const uint32_t lo =
        (uint32_t)(((uint64_t)c->n_verts * tid) / c->threads);
    const uint32_t hi =
        (uint32_t)(((uint64_t)c->n_verts * (tid + 1u)) / c->threads);
    const float am = c->alpha_m;
    for (uint32_t v = lo; v < hi; v++) {
        const float w = am * c->mass[v];
        float *yv = c->y + (size_t)v * 3u;
        const float *uv = c->u + (size_t)v * 3u;
        yv[0] = fmaf(w, uv[0], yv[0]);
        yv[1] = fmaf(w, uv[1], yv[1]);
        yv[2] = fmaf(w, uv[2], yv[2]);
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_fem_mass_add_neon(float *y, const float *u, const float *mass,
                         float alpha_m, uint32_t n_verts, uint32_t threads)
{
    if (alpha_m == 0.0f || mass == NULL || n_verts == 0u) {
        return;
    }
    uint32_t nt = resolve_threads(threads, n_verts, 8192u);
    fem_mass_add_ctx ctx = {y, u, mass, alpha_m, n_verts, nt};
    if (nt <= 1u) {
        fem_mass_add_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(fem_mass_add_worker, &ctx, nt);
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_fem_tet_stiffness_range(uint32_t n_verts, const float *u,
                               const uint32_t *tets, const float *dm_inv,
                               const float *vol, float mu, float lam,
                               const float *tet_lame, float *y_out,
                               int accumulate, uint32_t t_start, uint32_t t_end,
                               uint32_t threads, uint32_t *vmin_out,
                               uint32_t *vmax_out)
{
    if (vmin_out) *vmin_out = 0u;
    if (vmax_out) *vmax_out = 0u;
    if (t_start >= t_end) {
        if (!accumulate) {
            memset(y_out, 0, (size_t)n_verts * 3u * sizeof(float));
        }
        return BM_OK;
    }

    const uint32_t count = t_end - t_start;
    uint32_t n_parts = resolve_threads(threads, count, 1024u);

    fem_bbox_plan plan;
    fem_plan_bboxes(tets, n_verts, t_start, t_end, n_parts, 3u, &plan);
    if (plan.oob_found != 0u) {
        return BM_ERR_RANGE;
    }

    while (n_parts > 1u &&
           plan.total_floats * sizeof(float) > FEM_CPU_BBOX_LIMIT_BYTES) {
        n_parts = (n_parts + 1u) / 2u;
        fem_plan_bboxes(tets, n_verts, t_start, t_end, n_parts, 3u, &plan);
    }

    if (n_parts == 1u) {
        const uint32_t vlo = plan.v_lo[0];
        const uint32_t vhi = plan.v_hi[0];
        if (!accumulate) {
            if (vmin_out != NULL) {
                memset(y_out + (size_t)vlo * 3u, 0,
                       (size_t)(vhi - vlo) * 3u * sizeof(float));
            } else {
                memset(y_out, 0, (size_t)n_verts * 3u * sizeof(float));
            }
        }
        uint32_t e = t_start;
        for (; e + 4u <= t_end; e += 4u) {
            const uint32_t e4[4] = {e, e + 1u, e + 2u, e + 3u};
            stiff_tet4_neon(e4, u, tets, dm_inv, vol, mu, lam, tet_lame, 0u,
                            y_out);
        }
        for (; e < t_end; e++) {
            stiff_tet_scalar(e, u, tets, dm_inv, vol, mu, lam, tet_lame, 0u,
                             y_out);
        }
        if (vmin_out) *vmin_out = vlo;
        if (vmax_out) *vmax_out = vhi;
        return BM_OK;
    }

    int sc_slot = -1;
    float *sc = (float *)fem_scratch_borrow(
        (plan.total_floats > 0u ? plan.total_floats : 32u) * sizeof(float),
        &sc_slot);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }

    fem_stiff_bbox_ctx ctx = {u,   tets,     dm_inv, vol,  mu,
                              lam, tet_lame, sc,     &plan};
    bm_sme_pool_run(fem_stiff_bbox_worker, &ctx, n_parts);

    uint32_t g_vlo = n_verts;
    uint32_t g_vhi = 0u;
    for (uint32_t i = 0u; i < n_parts; i++) {
        if (plan.v_hi[i] > plan.v_lo[i]) {
            if (plan.v_lo[i] < g_vlo) g_vlo = plan.v_lo[i];
            if (plan.v_hi[i] > g_vhi) g_vhi = plan.v_hi[i];
        }
    }
    if (g_vlo >= g_vhi) {
        g_vlo = 0u;
        g_vhi = 0u;
    }

    if (!accumulate && vmin_out == NULL) {
        if (g_vlo > 0u) {
            memset(y_out, 0, (size_t)g_vlo * 3u * sizeof(float));
        }
        if (g_vhi < n_verts) {
            memset(y_out + (size_t)g_vhi * 3u, 0,
                   (size_t)(n_verts - g_vhi) * 3u * sizeof(float));
        }
    }
    if (g_vhi > g_vlo) {
        uint32_t mt = resolve_threads(threads, g_vhi - g_vlo, 4096u);
        fem_bbox_merge_ctx mc = {y_out, sc, &plan, g_vlo,
                                 g_vhi, 3u, mt,    !accumulate};
        if (mt <= 1u) {
            fem_bbox_merge_worker(&mc, 0u);
        } else {
            bm_sme_pool_run(fem_bbox_merge_worker, &mc, mt);
        }
    }
    fem_scratch_release(sc_slot, sc);

    if (vmin_out) *vmin_out = g_vlo;
    if (vmax_out) *vmax_out = g_vhi;
    return BM_OK;
}

bm_status bm_cpu_fem_tet_stiffness_f32(
    uint32_t n_verts, uint32_t n_tets, const float *u, const uint32_t *tets,
    const float *dm_inv, const float *vol, const float *mass, float alpha_m,
    const bm_fem_material *mat, const float *tet_lame,
    const bm_fem_tet_coloring *coloring, float *y_out,
    const bm_fem_params *params, bm_fem_stiffness_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    bm_status st = bm_fem_params_check(params, BM_FEM_FORCE_ACCUMULATE);
    if (st != BM_OK) {
        return st;
    }
    if (tet_lame == NULL) {
        st = bm_fem_material_check(mat);
        if (st != BM_OK) {
            return st;
        }
    }
    if (!check_mesh_dims(n_verts, n_tets) || u == NULL || tets == NULL ||
        dm_inv == NULL || vol == NULL || y_out == NULL ||
        !isfinite(alpha_m) || alpha_m < 0.0f ||
        (alpha_m > 0.0f && mass == NULL) ||
        !check_coloring(coloring, n_verts, n_tets)) {
        return BM_ERR_ARG;
    }

    const size_t x_b = (size_t)n_verts * 3u * sizeof(float);
    const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
    const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
    const size_t v_b = (size_t)n_tets * sizeof(float);
    const size_t m_b = (size_t)n_verts * sizeof(float);
    const size_t l_b = (size_t)n_tets * 2u * sizeof(float);
    if (ptrs_overlap(y_out, x_b, u, x_b) ||
        ptrs_overlap(y_out, x_b, tets, t_b) ||
        ptrs_overlap(y_out, x_b, dm_inv, d_b) ||
        ptrs_overlap(y_out, x_b, vol, v_b) ||
        (mass != NULL && ptrs_overlap(y_out, x_b, mass, m_b)) ||
        (tet_lame != NULL && ptrs_overlap(y_out, x_b, tet_lame, l_b))) {
        return BM_ERR_ARG;
    }

    const int acc =
        (params != NULL && (params->flags & BM_FEM_FORCE_ACCUMULATE) != 0u);
    const uint32_t req_t = params != NULL ? params->threads : 0u;
    const float mu = mat != NULL ? mat->mu : 1.0f;
    const float lam = mat != NULL ? mat->lambda : 1.0f;

    if (coloring != NULL) {
        for (uint32_t e = 0u; e < n_tets; e++) {
            const uint32_t idx =
                coloring->tet_order != NULL ? coloring->tet_order[e] : e;
            if (idx >= n_tets) {
                return BM_ERR_RANGE;
            }
            if (tets[4u * idx + 0u] >= n_verts ||
                tets[4u * idx + 1u] >= n_verts ||
                tets[4u * idx + 2u] >= n_verts ||
                tets[4u * idx + 3u] >= n_verts) {
                return BM_ERR_RANGE;
            }
        }
        if (!acc) {
            memset(y_out, 0, x_b);
        }
        for (uint32_t col = 0u; col < coloring->n_colors; col++) {
            const uint32_t lo = coloring->color_offsets[col];
            const uint32_t hi = coloring->color_offsets[col + 1u];
            if (lo >= hi) {
                continue;
            }
            uint32_t nt = resolve_threads(req_t, hi - lo, 512u);
            fem_stiff_color_ctx cc = {
                u,  tets, dm_inv, vol, mu, lam, tet_lame, coloring->tet_order,
                lo, hi,   nt,     y_out};
            if (nt <= 1u) {
                fem_stiff_color_worker(&cc, 0u);
            } else {
                bm_sme_pool_run(fem_stiff_color_worker, &cc, nt);
            }
        }
    } else {
        st = bm_cpu_fem_tet_stiffness_range(n_verts, u, tets, dm_inv, vol, mu,
                                            lam, tet_lame, y_out, acc, 0u,
                                            n_tets, req_t, NULL, NULL);
        if (st != BM_OK) {
            return st;
        }
    }

    if (alpha_m > 0.0f) {
        bm_cpu_fem_mass_add_neon(y_out, u, mass, alpha_m, n_verts, req_t);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 4. Exact 3x3 Block-Jacobi Diagonal Inverse diag_inv[N_v x 9]
// ---------------------------------------------------------------------------

static inline void diag_accum_g(float *s6, float vmu, float vlm, float gx,
                                float gy, float gz)
{
    const float g2 = fmaf(gx, gx, fmaf(gy, gy, gz * gz));
    const float sm = vmu * g2;
    s6[0] += fmaf(vlm * gx, gx, sm);
    s6[1] += vlm * gx * gy;
    s6[2] += vlm * gx * gz;
    s6[3] += fmaf(vlm * gy, gy, sm);
    s6[4] += vlm * gy * gz;
    s6[5] += fmaf(vlm * gz, gz, sm);
}

static inline void diag_tet_scalar(uint32_t e, const uint32_t *tets,
                                   const float *dm_inv, const float *vol,
                                   float mu_g, float lam_g,
                                   const float *tet_lame, uint32_t v0_base,
                                   float *s6loc)
{
    const uint32_t i0 = tets[4u * e + 0u];
    const uint32_t i1 = tets[4u * e + 1u];
    const uint32_t i2 = tets[4u * e + 2u];
    const uint32_t i3 = tets[4u * e + 3u];
    const float *m = dm_inv + (size_t)e * 9u;
    const float g1x = m[0], g1y = m[1], g1z = m[2];
    const float g2x = m[3], g2y = m[4], g2z = m[5];
    const float g3x = m[6], g3y = m[7], g3z = m[8];
    const float g0x = -(g1x + g2x + g3x);
    const float g0y = -(g1y + g2y + g3y);
    const float g0z = -(g1z + g2z + g3z);
    const float mu = tet_lame != NULL ? tet_lame[2u * (size_t)e + 0u] : mu_g;
    const float lam = tet_lame != NULL ? tet_lame[2u * (size_t)e + 1u] : lam_g;
    const float ve = vol[e];
    const float vmu = ve * mu;
    const float vlm = ve * (lam + mu);
    diag_accum_g(s6loc + (size_t)(i0 - v0_base) * 6u, vmu, vlm, g0x, g0y, g0z);
    diag_accum_g(s6loc + (size_t)(i1 - v0_base) * 6u, vmu, vlm, g1x, g1y, g1z);
    diag_accum_g(s6loc + (size_t)(i2 - v0_base) * 6u, vmu, vlm, g2x, g2y, g2z);
    diag_accum_g(s6loc + (size_t)(i3 - v0_base) * 6u, vmu, vlm, g3x, g3y, g3z);
}

typedef struct fem_diag_bbox_ctx {
    const uint32_t *tets;
    const float *dm_inv;
    const float *vol;
    float mu;
    float lam;
    const float *tet_lame;
    float *scratch;
    const fem_bbox_plan *plan;
} fem_diag_bbox_ctx;

static void fem_diag_bbox_worker(void *vctx, uint32_t tid)
{
    fem_diag_bbox_ctx *c = (fem_diag_bbox_ctx *)vctx;
    const fem_bbox_plan *p = c->plan;
    const uint32_t lo = p->t_lo[tid];
    const uint32_t hi = p->t_hi[tid];
    const uint32_t v0_base = p->v_lo[tid];
    const size_t span = (size_t)(p->v_hi[tid] - v0_base);
    float *s6loc = c->scratch + p->buf_off[tid];
    if (span > 0u) {
        memset(s6loc, 0, span * 6u * sizeof(float));
    }
    for (uint32_t e = lo; e < hi; e++) {
        diag_tet_scalar(e, c->tets, c->dm_inv, c->vol, c->mu, c->lam,
                        c->tet_lame, v0_base, s6loc);
    }
}

typedef struct fem_diag_inv_ctx {
    const float *sym6;
    const float *mass;
    float alpha_m;
    float *diag_inv_out;
    uint32_t n_verts;
    uint32_t threads;
} fem_diag_inv_ctx;

static void fem_diag_inv_worker(void *vctx, uint32_t tid)
{
    const fem_diag_inv_ctx *c = (const fem_diag_inv_ctx *)vctx;
    const uint32_t lo =
        (uint32_t)(((uint64_t)c->n_verts * tid) / c->threads);
    const uint32_t hi =
        (uint32_t)(((uint64_t)c->n_verts * (tid + 1u)) / c->threads);
    const double am = (double)c->alpha_m;
    for (uint32_t v = lo; v < hi; v++) {
        const float *s = c->sym6 + (size_t)v * 6u;
        const double ms =
            (c->mass != NULL && am > 0.0) ? am * (double)c->mass[v] : 0.0;
        const double a = (double)s[0] + ms;
        const double d = (double)s[1];
        const double e = (double)s[2];
        const double b = (double)s[3] + ms;
        const double f = (double)s[4];
        const double g = (double)s[5] + ms;

        const double c00 = b * g - f * f;
        const double c11 = a * g - e * e;
        const double c22 = a * b - d * d;
        const double c01 = e * f - d * g;
        const double c02 = d * f - b * e;
        const double c12 = d * e - a * f;
        const double det = a * c00 + d * c01 + e * c02;
        const double tr = fabs(a) + fabs(b) + fabs(g);
        float *out = c->diag_inv_out + (size_t)v * 9u;
        if (isfinite(det) && det > 1e-30 * tr * tr * tr && det > 0.0) {
            const double inv = 1.0 / det;
            out[0] = (float)(c00 * inv);
            out[1] = (float)(c01 * inv);
            out[2] = (float)(c02 * inv);
            out[3] = out[1];
            out[4] = (float)(c11 * inv);
            out[5] = (float)(c12 * inv);
            out[6] = out[2];
            out[7] = out[5];
            out[8] = (float)(c22 * inv);
        } else {
            out[0] = a > 1e-30 ? (float)(1.0 / a) : 1.0f;
            out[1] = 0.0f;
            out[2] = 0.0f;
            out[3] = 0.0f;
            out[4] = b > 1e-30 ? (float)(1.0 / b) : 1.0f;
            out[5] = 0.0f;
            out[6] = 0.0f;
            out[7] = 0.0f;
            out[8] = g > 1e-30 ? (float)(1.0 / g) : 1.0f;
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_fem_tet_diag_sym6_range(uint32_t n_verts, const uint32_t *tets,
                               const float *dm_inv, const float *vol, float mu,
                               float lam, const float *tet_lame,
                               float *sym6_out, int accumulate,
                               uint32_t t_start, uint32_t t_end,
                               uint32_t threads, uint32_t *vmin_out,
                               uint32_t *vmax_out)
{
    if (vmin_out) *vmin_out = 0u;
    if (vmax_out) *vmax_out = 0u;
    if (t_start >= t_end) {
        if (!accumulate) {
            memset(sym6_out, 0, (size_t)n_verts * 6u * sizeof(float));
        }
        return BM_OK;
    }

    const uint32_t count = t_end - t_start;
    uint32_t n_parts = resolve_threads(threads, count, 1024u);

    fem_bbox_plan plan;
    fem_plan_bboxes(tets, n_verts, t_start, t_end, n_parts, 6u, &plan);
    if (plan.oob_found != 0u) {
        return BM_ERR_RANGE;
    }
    while (n_parts > 1u &&
           plan.total_floats * sizeof(float) > FEM_CPU_BBOX_LIMIT_BYTES) {
        n_parts = (n_parts + 1u) / 2u;
        fem_plan_bboxes(tets, n_verts, t_start, t_end, n_parts, 6u, &plan);
    }

    if (n_parts == 1u) {
        const uint32_t vlo = plan.v_lo[0];
        const uint32_t vhi = plan.v_hi[0];
        if (!accumulate) {
            if (vmin_out != NULL) {
                memset(sym6_out + (size_t)vlo * 6u, 0,
                       (size_t)(vhi - vlo) * 6u * sizeof(float));
            } else {
                memset(sym6_out, 0, (size_t)n_verts * 6u * sizeof(float));
            }
        }
        for (uint32_t e = t_start; e < t_end; e++) {
            diag_tet_scalar(e, tets, dm_inv, vol, mu, lam, tet_lame, 0u,
                            sym6_out);
        }
        if (vmin_out) *vmin_out = vlo;
        if (vmax_out) *vmax_out = vhi;
        return BM_OK;
    }

    int sc_slot = -1;
    float *sc = (float *)fem_scratch_borrow(
        (plan.total_floats > 0u ? plan.total_floats : 32u) * sizeof(float),
        &sc_slot);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    fem_diag_bbox_ctx ctx = {tets,     dm_inv, vol, mu,
                             lam,      tet_lame, sc, &plan};
    bm_sme_pool_run(fem_diag_bbox_worker, &ctx, n_parts);

    uint32_t g_vlo = n_verts;
    uint32_t g_vhi = 0u;
    for (uint32_t i = 0u; i < n_parts; i++) {
        if (plan.v_hi[i] > plan.v_lo[i]) {
            if (plan.v_lo[i] < g_vlo) g_vlo = plan.v_lo[i];
            if (plan.v_hi[i] > g_vhi) g_vhi = plan.v_hi[i];
        }
    }
    if (g_vlo >= g_vhi) {
        g_vlo = 0u;
        g_vhi = 0u;
    }
    if (!accumulate && vmin_out == NULL) {
        if (g_vlo > 0u) {
            memset(sym6_out, 0, (size_t)g_vlo * 6u * sizeof(float));
        }
        if (g_vhi < n_verts) {
            memset(sym6_out + (size_t)g_vhi * 6u, 0,
                   (size_t)(n_verts - g_vhi) * 6u * sizeof(float));
        }
    }
    if (g_vhi > g_vlo) {
        uint32_t mt = resolve_threads(threads, g_vhi - g_vlo, 4096u);
        fem_bbox_merge_ctx mc = {sym6_out, sc, &plan, g_vlo,
                                 g_vhi,    6u, mt,    !accumulate};
        if (mt <= 1u) {
            fem_bbox_merge_worker(&mc, 0u);
        } else {
            bm_sme_pool_run(fem_bbox_merge_worker, &mc, mt);
        }
    }
    fem_scratch_release(sc_slot, sc);

    if (vmin_out) *vmin_out = g_vlo;
    if (vmax_out) *vmax_out = g_vhi;
    return BM_OK;
}

__attribute__((visibility("hidden"))) void
bm_cpu_fem_diag_invert_sym6(uint32_t n_verts, const float *sym6,
                            const float *mass, float alpha_m,
                            float *diag_inv_out, uint32_t threads)
{
    uint32_t nt = resolve_threads(threads, n_verts, 4096u);
    fem_diag_inv_ctx ctx = {sym6, mass, alpha_m, diag_inv_out, n_verts, nt};
    if (nt <= 1u) {
        fem_diag_inv_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(fem_diag_inv_worker, &ctx, nt);
    }
}

bm_status bm_cpu_fem_tet_diag_f32(
    uint32_t n_verts, uint32_t n_tets, const uint32_t *tets,
    const float *dm_inv, const float *vol, const float *mass, float alpha_m,
    const bm_fem_material *mat, const float *tet_lame,
    const bm_fem_tet_coloring *coloring, float *diag_inv_out,
    const bm_fem_params *params)
{
    bm_status st = bm_fem_params_check(params, 0u);
    if (st != BM_OK) {
        return st;
    }
    if (tet_lame == NULL) {
        st = bm_fem_material_check(mat);
        if (st != BM_OK) {
            return st;
        }
    }
    if (!check_mesh_dims(n_verts, n_tets) || tets == NULL || dm_inv == NULL ||
        vol == NULL || diag_inv_out == NULL || !isfinite(alpha_m) ||
        alpha_m < 0.0f || (alpha_m > 0.0f && mass == NULL) ||
        !check_coloring(coloring, n_verts, n_tets)) {
        return BM_ERR_ARG;
    }

    const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
    const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
    const size_t v_b = (size_t)n_tets * sizeof(float);
    const size_t m_b = (size_t)n_verts * sizeof(float);
    const size_t l_b = (size_t)n_tets * 2u * sizeof(float);
    const size_t out_b = (size_t)n_verts * 9u * sizeof(float);
    if (ptrs_overlap(diag_inv_out, out_b, tets, t_b) ||
        ptrs_overlap(diag_inv_out, out_b, dm_inv, d_b) ||
        ptrs_overlap(diag_inv_out, out_b, vol, v_b) ||
        (mass != NULL && ptrs_overlap(diag_inv_out, out_b, mass, m_b)) ||
        (tet_lame != NULL &&
         ptrs_overlap(diag_inv_out, out_b, tet_lame, l_b))) {
        return BM_ERR_ARG;
    }

    const uint32_t req_t = params != NULL ? params->threads : 0u;
    const float mu = mat != NULL ? mat->mu : 1.0f;
    const float lam = mat != NULL ? mat->lambda : 1.0f;

    int s6_slot = -1;
    float *sym6 = (float *)fem_scratch_borrow(
        (size_t)n_verts * 6u * sizeof(float), &s6_slot);
    if (sym6 == NULL) {
        return BM_ERR_MEMORY;
    }

    st = bm_cpu_fem_tet_diag_sym6_range(n_verts, tets, dm_inv, vol, mu, lam,
                                        tet_lame, sym6, 0, 0u, n_tets, req_t,
                                        NULL, NULL);
    if (st == BM_OK) {
        bm_cpu_fem_diag_invert_sym6(n_verts, sym6, mass, alpha_m, diag_inv_out,
                                    req_t);
    }
    fem_scratch_release(s6_slot, sym6);
    return st;
}

// ---------------------------------------------------------------------------
// 5. Matrix-Free 3x3 Block-Jacobi PCG Solver (10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct fem_pcg_vec_ctx {
    uint32_t n_verts;
    uint32_t threads;
    const uint8_t *fixed;
    const float *mass;
    const float *diag_inv;
    const float *rhs;
    float *u;
    float *r;
    float *z;
    float *p;
    float *q;
    float alpha_m;
    float scalar;
    double part_a[BM_FEM_MAX_THREADS];
    double part_b[BM_FEM_MAX_THREADS];
} fem_pcg_vec_ctx;

static void pcg_init_worker(void *vctx, uint32_t tid)
{
    fem_pcg_vec_ctx *c = (fem_pcg_vec_ctx *)vctx;
    const uint32_t lo =
        (uint32_t)(((uint64_t)c->n_verts * tid) / c->threads);
    const uint32_t hi =
        (uint32_t)(((uint64_t)c->n_verts * (tid + 1u)) / c->threads);
    double r2 = 0.0, rz = 0.0;
    for (uint32_t v = lo; v < hi; v++) {
        float *rv = c->r + (size_t)v * 3u;
        float *zv = c->z + (size_t)v * 3u;
        float *pv = c->p + (size_t)v * 3u;
        if (c->fixed != NULL && c->fixed[v] != 0u) {
            rv[0] = rv[1] = rv[2] = 0.0f;
            zv[0] = zv[1] = zv[2] = 0.0f;
            pv[0] = pv[1] = pv[2] = 0.0f;
            continue;
        }
        const float *bv = c->rhs + (size_t)v * 3u;
        const float *qv = c->q != NULL ? (c->q + (size_t)v * 3u) : NULL;
        const float r0 = qv != NULL ? (bv[0] - qv[0]) : bv[0];
        const float r1 = qv != NULL ? (bv[1] - qv[1]) : bv[1];
        const float r2v = qv != NULL ? (bv[2] - qv[2]) : bv[2];
        rv[0] = r0;
        rv[1] = r1;
        rv[2] = r2v;
        const float *D = c->diag_inv + (size_t)v * 9u;
        const float z0 = fmaf(D[0], r0, fmaf(D[1], r1, D[2] * r2v));
        const float z1 = fmaf(D[3], r0, fmaf(D[4], r1, D[5] * r2v));
        const float z2 = fmaf(D[6], r0, fmaf(D[7], r1, D[8] * r2v));
        zv[0] = z0;
        zv[1] = z1;
        zv[2] = z2;
        pv[0] = z0;
        pv[1] = z1;
        pv[2] = z2;
        r2 += (double)r0 * r0 + (double)r1 * r1 + (double)r2v * r2v;
        rz += (double)r0 * z0 + (double)r1 * z1 + (double)r2v * z2;
    }
    c->part_a[tid] = r2;
    c->part_b[tid] = rz;
}

static void pcg_mask_pq_worker(void *vctx, uint32_t tid)
{
    fem_pcg_vec_ctx *c = (fem_pcg_vec_ctx *)vctx;
    const uint32_t lo =
        (uint32_t)(((uint64_t)c->n_verts * tid) / c->threads);
    const uint32_t hi =
        (uint32_t)(((uint64_t)c->n_verts * (tid + 1u)) / c->threads);
    const float am = c->alpha_m;
    double pq = 0.0;
    for (uint32_t v = lo; v < hi; v++) {
        float *qv = c->q + (size_t)v * 3u;
        if (c->fixed != NULL && c->fixed[v] != 0u) {
            qv[0] = qv[1] = qv[2] = 0.0f;
            continue;
        }
        const float *pv = c->p + (size_t)v * 3u;
        if (am > 0.0f && c->mass != NULL) {
            const float w = am * c->mass[v];
            qv[0] = fmaf(w, pv[0], qv[0]);
            qv[1] = fmaf(w, pv[1], qv[1]);
            qv[2] = fmaf(w, pv[2], qv[2]);
        }
        pq += (double)pv[0] * qv[0] + (double)pv[1] * qv[1] +
              (double)pv[2] * qv[2];
    }
    c->part_a[tid] = pq;
}

static void pcg_update_urz_worker(void *vctx, uint32_t tid)
{
    fem_pcg_vec_ctx *c = (fem_pcg_vec_ctx *)vctx;
    const uint32_t lo =
        (uint32_t)(((uint64_t)c->n_verts * tid) / c->threads);
    const uint32_t hi =
        (uint32_t)(((uint64_t)c->n_verts * (tid + 1u)) / c->threads);
    const float a = c->scalar;
    double r2 = 0.0, rz = 0.0;
    for (uint32_t v = lo; v < hi; v++) {
        if (c->fixed != NULL && c->fixed[v] != 0u) {
            continue;
        }
        float *uv = c->u + (size_t)v * 3u;
        float *rv = c->r + (size_t)v * 3u;
        float *zv = c->z + (size_t)v * 3u;
        const float *pv = c->p + (size_t)v * 3u;
        const float *qv = c->q + (size_t)v * 3u;
        uv[0] = fmaf(a, pv[0], uv[0]);
        uv[1] = fmaf(a, pv[1], uv[1]);
        uv[2] = fmaf(a, pv[2], uv[2]);
        const float r0 = fmaf(-a, qv[0], rv[0]);
        const float r1 = fmaf(-a, qv[1], rv[1]);
        const float r2v = fmaf(-a, qv[2], rv[2]);
        rv[0] = r0;
        rv[1] = r1;
        rv[2] = r2v;
        const float *D = c->diag_inv + (size_t)v * 9u;
        const float z0 = fmaf(D[0], r0, fmaf(D[1], r1, D[2] * r2v));
        const float z1 = fmaf(D[3], r0, fmaf(D[4], r1, D[5] * r2v));
        const float z2 = fmaf(D[6], r0, fmaf(D[7], r1, D[8] * r2v));
        zv[0] = z0;
        zv[1] = z1;
        zv[2] = z2;
        r2 += (double)r0 * r0 + (double)r1 * r1 + (double)r2v * r2v;
        rz += (double)r0 * z0 + (double)r1 * z1 + (double)r2v * z2;
    }
    c->part_a[tid] = r2;
    c->part_b[tid] = rz;
}

static void pcg_update_p_worker(void *vctx, uint32_t tid)
{
    fem_pcg_vec_ctx *c = (fem_pcg_vec_ctx *)vctx;
    const size_t n3 = (size_t)c->n_verts * 3u;
    const size_t lo = (n3 * tid) / c->threads;
    const size_t hi = (n3 * (tid + 1u)) / c->threads;
    const float b = c->scalar;
    const float32x4_t vb = vdupq_n_f32(b);
    float *p = c->p;
    const float *z = c->z;
    size_t i = lo;
    for (; i + 8u <= hi; i += 8u) {
        vst1q_f32(p + i, vfmaq_f32(vld1q_f32(z + i), vb, vld1q_f32(p + i)));
        vst1q_f32(p + i + 4u,
                  vfmaq_f32(vld1q_f32(z + i + 4u), vb, vld1q_f32(p + i + 4u)));
    }
    for (; i < hi; i++) {
        p[i] = fmaf(b, p[i], z[i]);
    }
}

bm_status bm_cpu_fem_tet_pcg_solve_f32(
    uint32_t n_verts, uint32_t n_tets, const uint32_t *tets,
    const float *dm_inv, const float *vol, const float *mass,
    const float *tet_lame, const uint8_t *fixed, const float *u_bc,
    const float *rhs, const float *diag_inv,
    const bm_fem_tet_coloring *coloring, float *u_out,
    const bm_fem_pcg_params *params, bm_fem_pcg_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    bm_status st = bm_fem_pcg_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    const float mu = params != NULL ? params->mu : 1.0f;
    const float lam = params != NULL ? params->lambda : 1.0f;
    const float alpha_m = params != NULL ? params->alpha_m : 0.0f;
    const uint32_t max_iters =
        (params != NULL && params->max_iters > 0u) ? params->max_iters : 200u;
    const double rtol =
        (params != NULL && params->rtol > 0.0) ? params->rtol : 1e-5;
    const uint32_t req_t = params != NULL ? params->threads : 0u;
    const int fixed_iters =
        (params != NULL && (params->flags & BM_FEM_PCG_FIXED_ITERS) != 0u);

    if (!check_mesh_dims(n_verts, n_tets) || tets == NULL || dm_inv == NULL ||
        vol == NULL || rhs == NULL || u_out == NULL ||
        (alpha_m > 0.0f && mass == NULL) ||
        !check_coloring(coloring, n_verts, n_tets)) {
        return BM_ERR_ARG;
    }

    const size_t x_b = (size_t)n_verts * 3u * sizeof(float);
    const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
    const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
    const size_t v_b = (size_t)n_tets * sizeof(float);
    const size_t m_b = (size_t)n_verts * sizeof(float);
    const size_t l_b = (size_t)n_tets * 2u * sizeof(float);
    const size_t di_b = (size_t)n_verts * 9u * sizeof(float);
    if (ptrs_overlap(u_out, x_b, tets, t_b) ||
        ptrs_overlap(u_out, x_b, dm_inv, d_b) ||
        ptrs_overlap(u_out, x_b, vol, v_b) ||
        ptrs_overlap(u_out, x_b, rhs, x_b) ||
        (mass != NULL && ptrs_overlap(u_out, x_b, mass, m_b)) ||
        (tet_lame != NULL && ptrs_overlap(u_out, x_b, tet_lame, l_b)) ||
        (fixed != NULL && ptrs_overlap(u_out, x_b, fixed, (size_t)n_verts)) ||
        (u_bc != NULL && ptrs_overlap(u_out, x_b, u_bc, x_b)) ||
        (diag_inv != NULL && ptrs_overlap(u_out, x_b, diag_inv, di_b))) {
        return BM_ERR_ARG;
    }

    const bm_fem_material mat = {mu, lam};
    const bm_fem_params fp = {req_t, 0u};

    // Allocate r, z, p, q (4 * 3 * N_v floats) + optional diag_inv (9 * N_v).
    const size_t n3 = (size_t)n_verts * 3u;
    const size_t need_floats = 4u * n3 + (diag_inv == NULL ? 3u * n3 : 0u);
    int ws_slot = -1;
    float *ws = (float *)fem_scratch_borrow(need_floats * sizeof(float),
                                            &ws_slot);
    if (ws == NULL) {
        return BM_ERR_MEMORY;
    }
    float *r_buf = ws;
    float *z_buf = ws + n3;
    float *p_buf = ws + 2u * n3;
    float *q_buf = ws + 3u * n3;
    const float *d_inv = diag_inv;
    if (diag_inv == NULL) {
        float *d_tmp = ws + 4u * n3;
        st = bm_cpu_fem_tet_diag_f32(n_verts, n_tets, tets, dm_inv, vol, mass,
                                     alpha_m, &mat, tet_lame, coloring, d_tmp,
                                     &fp);
        if (st != BM_OK) {
            fem_scratch_release(ws_slot, ws);
            return st;
        }
        d_inv = d_tmp;
    }

    // Initialize u_out: u_bc on fixed vertices, 0 on free vertices.
    int has_nonzero_bc = 0;
    if (fixed != NULL && u_bc != NULL) {
        for (uint32_t v = 0u; v < n_verts; v++) {
            float *uv = u_out + (size_t)v * 3u;
            if (fixed[v] != 0u) {
                const float *bv = u_bc + (size_t)v * 3u;
                uv[0] = bv[0];
                uv[1] = bv[1];
                uv[2] = bv[2];
                if (bv[0] != 0.0f || bv[1] != 0.0f || bv[2] != 0.0f) {
                    has_nonzero_bc = 1;
                }
            } else {
                uv[0] = uv[1] = uv[2] = 0.0f;
            }
        }
    } else {
        memset(u_out, 0, x_b);
    }

    if (has_nonzero_bc) {
        st = bm_cpu_fem_tet_stiffness_f32(n_verts, n_tets, u_out, tets, dm_inv,
                                          vol, mass, alpha_m, &mat, tet_lame,
                                          coloring, q_buf, &fp, NULL);
        if (st != BM_OK) {
            fem_scratch_release(ws_slot, ws);
            return st;
        }
    }

    const uint32_t vt = resolve_threads(req_t, n_verts, 4096u);
    fem_pcg_vec_ctx vc;
    memset(&vc, 0, sizeof vc);
    vc.n_verts = n_verts;
    vc.threads = vt;
    vc.fixed = fixed;
    vc.mass = mass;
    vc.diag_inv = d_inv;
    vc.rhs = rhs;
    vc.u = u_out;
    vc.r = r_buf;
    vc.z = z_buf;
    vc.p = p_buf;
    vc.q = has_nonzero_bc ? q_buf : NULL;
    vc.alpha_m = alpha_m;

    if (vt <= 1u) {
        pcg_init_worker(&vc, 0u);
    } else {
        bm_sme_pool_run(pcg_init_worker, &vc, vt);
    }
    double r2 = 0.0, rz = 0.0;
    for (uint32_t i = 0u; i < vt; i++) {
        r2 += vc.part_a[i];
        rz += vc.part_b[i];
    }
    const double r0_norm = sqrt(r2);
    const double tol_abs2 = rtol * rtol * r2;
    vc.q = q_buf;

    uint32_t iters = 0u;
    int converged = 0;
    if (r0_norm == 0.0 || (!fixed_iters && r2 <= tol_abs2)) {
        converged = 1;
    }

    // Validate tets once when 0 iterations ran (so OOB indices always fail).
    if (converged && !has_nonzero_bc && diag_inv != NULL) {
        for (uint32_t e = 0u; e < n_tets; e++) {
            if (tets[4u * e + 0u] >= n_verts ||
                tets[4u * e + 1u] >= n_verts ||
                tets[4u * e + 2u] >= n_verts ||
                tets[4u * e + 3u] >= n_verts) {
                fem_scratch_release(ws_slot, ws);
                return BM_ERR_RANGE;
            }
        }
    }

    for (uint32_t it = 0u; !converged && it < max_iters; it++) {
        // q = K * p (mass shift fused into pcg_mask_pq_worker).
        st = bm_cpu_fem_tet_stiffness_f32(n_verts, n_tets, p_buf, tets, dm_inv,
                                          vol, NULL, 0.0f, &mat, tet_lame,
                                          coloring, q_buf, &fp, NULL);
        if (st != BM_OK) {
            fem_scratch_release(ws_slot, ws);
            return st;
        }
        if (vt <= 1u) {
            pcg_mask_pq_worker(&vc, 0u);
        } else {
            bm_sme_pool_run(pcg_mask_pq_worker, &vc, vt);
        }
        double pq = 0.0;
        for (uint32_t i = 0u; i < vt; i++) {
            pq += vc.part_a[i];
        }
        if (!(pq > 0.0) || !isfinite(pq) || !isfinite(rz)) {
            break;
        }
        vc.scalar = (float)(rz / pq);
        if (vt <= 1u) {
            pcg_update_urz_worker(&vc, 0u);
        } else {
            bm_sme_pool_run(pcg_update_urz_worker, &vc, vt);
        }
        double r2_new = 0.0, rz_new = 0.0;
        for (uint32_t i = 0u; i < vt; i++) {
            r2_new += vc.part_a[i];
            rz_new += vc.part_b[i];
        }
        iters = it + 1u;
        r2 = r2_new;
        if (!fixed_iters && r2 <= tol_abs2) {
            converged = 1;
            break;
        }
        if (it + 1u < max_iters) {
            const double beta = (rz > 0.0) ? (rz_new / rz) : 0.0;
            rz = rz_new;
            vc.scalar = (float)beta;
            if (vt <= 1u) {
                pcg_update_p_worker(&vc, 0u);
            } else {
                bm_sme_pool_run(pcg_update_p_worker, &vc, vt);
            }
        }
    }

    fem_scratch_release(ws_slot, ws);

    if (info != NULL) {
        info->iters = iters;
        info->converged = converged;
        info->rhs_norm = r0_norm;
        info->rel_residual = r0_norm > 0.0 ? (sqrt(r2) / r0_norm) : 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 6. Multi-Step Explicit Symplectic Hyperelastic Dynamics (10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct fem_exp_step_ctx {
    uint32_t n_verts;
    uint32_t threads;
    const float *f_int;
    const float *f_ext;
    const float *mass;
    const uint8_t *fixed;
    float *x;
    float *v;
    float dt;
    float damp;
    float gx, gy, gz;
    int mode; // 0 = symplectic euler, 1 = verlet half1+drift, 2 = verlet half2
    double ke[BM_FEM_MAX_THREADS];
} fem_exp_step_ctx;

static void fem_exp_step_worker(void *vctx, uint32_t tid)
{
    fem_exp_step_ctx *c = (fem_exp_step_ctx *)vctx;
    const uint32_t lo =
        (uint32_t)(((uint64_t)c->n_verts * tid) / c->threads);
    const uint32_t hi =
        (uint32_t)(((uint64_t)c->n_verts * (tid + 1u)) / c->threads);
    const float dt = c->dt;
    const float half_dt = 0.5f * dt;
    const float damp = c->damp;
    const float gx = c->gx, gy = c->gy, gz = c->gz;
    double ke = 0.0;

    for (uint32_t i = lo; i < hi; i++) {
        float *xi = c->x + (size_t)i * 3u;
        float *vi = c->v + (size_t)i * 3u;
        if (c->fixed != NULL && c->fixed[i] != 0u) {
            vi[0] = vi[1] = vi[2] = 0.0f;
            continue;
        }
        const float m = c->mass[i];
        const float inv_m = (m > 0.0f) ? (1.0f / m) : 0.0f;
        const float *fi = c->f_int + (size_t)i * 3u;
        const float *fe = c->f_ext != NULL ? (c->f_ext + (size_t)i * 3u) : NULL;
        const float fx = fe != NULL ? (fi[0] + fe[0]) : fi[0];
        const float fy = fe != NULL ? (fi[1] + fe[1]) : fi[1];
        const float fz = fe != NULL ? (fi[2] + fe[2]) : fi[2];
        const float ax = fmaf(inv_m, fx, gx);
        const float ay = fmaf(inv_m, fy, gy);
        const float az = fmaf(inv_m, fz, gz);

        if (c->mode == 0) {
            const float vnx = damp * fmaf(dt, ax, vi[0]);
            const float vny = damp * fmaf(dt, ay, vi[1]);
            const float vnz = damp * fmaf(dt, az, vi[2]);
            vi[0] = vnx;
            vi[1] = vny;
            vi[2] = vnz;
            xi[0] = fmaf(dt, vnx, xi[0]);
            xi[1] = fmaf(dt, vny, xi[1]);
            xi[2] = fmaf(dt, vnz, xi[2]);
            ke += 0.5 * (double)m *
                  ((double)vnx * vnx + (double)vny * vny + (double)vnz * vnz);
        } else if (c->mode == 1) {
            const float vhx = fmaf(half_dt, ax, vi[0]);
            const float vhy = fmaf(half_dt, ay, vi[1]);
            const float vhz = fmaf(half_dt, az, vi[2]);
            vi[0] = vhx;
            vi[1] = vhy;
            vi[2] = vhz;
            xi[0] = fmaf(dt, vhx, xi[0]);
            xi[1] = fmaf(dt, vhy, xi[1]);
            xi[2] = fmaf(dt, vhz, xi[2]);
        } else {
            const float vnx = damp * fmaf(half_dt, ax, vi[0]);
            const float vny = damp * fmaf(half_dt, ay, vi[1]);
            const float vnz = damp * fmaf(half_dt, az, vi[2]);
            vi[0] = vnx;
            vi[1] = vny;
            vi[2] = vnz;
            ke += 0.5 * (double)m *
                  ((double)vnx * vnx + (double)vny * vny + (double)vnz * vnz);
        }
    }
    c->ke[tid] = ke;
}

bm_status bm_cpu_fem_tet_explicit_steps_f32(
    uint32_t n_verts, uint32_t n_tets, const uint32_t *tets,
    const float *dm_inv, const float *vol, const float *mass,
    const float *tet_lame, const uint8_t *fixed, const float *f_ext,
    const bm_fem_tet_coloring *coloring, float *x_io, float *v_io, float *f_out,
    const bm_fem_explicit_params *params, bm_fem_explicit_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    bm_status st = bm_fem_explicit_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    const float mu = params != NULL ? params->mu : 1.0f;
    const float lam = params != NULL ? params->lambda : 1.0f;
    const float dt = params != NULL ? params->dt : 1e-3f;
    const float damping = params != NULL ? params->damping : 0.0f;
    const float gx = params != NULL ? params->gx : 0.0f;
    const float gy = params != NULL ? params->gy : 0.0f;
    const float gz = params != NULL ? params->gz : 0.0f;
    const uint32_t n_steps = params != NULL ? params->n_steps : 1u;
    const uint32_t req_t = params != NULL ? params->threads : 0u;
    const int is_verlet =
        (params != NULL && (params->flags & BM_FEM_EXPLICIT_VERLET) != 0u);

    if (!check_mesh_dims(n_verts, n_tets) || tets == NULL || dm_inv == NULL ||
        vol == NULL || mass == NULL || x_io == NULL || v_io == NULL ||
        !check_coloring(coloring, n_verts, n_tets)) {
        return BM_ERR_ARG;
    }

    const size_t x_b = (size_t)n_verts * 3u * sizeof(float);
    const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
    const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
    const size_t v_b = (size_t)n_tets * sizeof(float);
    const size_t m_b = (size_t)n_verts * sizeof(float);
    const size_t l_b = (size_t)n_tets * 2u * sizeof(float);
    if (ptrs_overlap(x_io, x_b, v_io, x_b) ||
        ptrs_overlap(x_io, x_b, tets, t_b) ||
        ptrs_overlap(x_io, x_b, dm_inv, d_b) ||
        ptrs_overlap(x_io, x_b, vol, v_b) ||
        ptrs_overlap(x_io, x_b, mass, m_b) ||
        ptrs_overlap(v_io, x_b, tets, t_b) ||
        ptrs_overlap(v_io, x_b, dm_inv, d_b) ||
        ptrs_overlap(v_io, x_b, vol, v_b) ||
        ptrs_overlap(v_io, x_b, mass, m_b) ||
        (tet_lame != NULL && (ptrs_overlap(x_io, x_b, tet_lame, l_b) ||
                              ptrs_overlap(v_io, x_b, tet_lame, l_b))) ||
        (fixed != NULL && (ptrs_overlap(x_io, x_b, fixed, (size_t)n_verts) ||
                           ptrs_overlap(v_io, x_b, fixed, (size_t)n_verts))) ||
        (f_ext != NULL && (ptrs_overlap(x_io, x_b, f_ext, x_b) ||
                           ptrs_overlap(v_io, x_b, f_ext, x_b))) ||
        (f_out != NULL &&
         (ptrs_overlap(f_out, x_b, x_io, x_b) ||
          ptrs_overlap(f_out, x_b, v_io, x_b) ||
          ptrs_overlap(f_out, x_b, tets, t_b) ||
          ptrs_overlap(f_out, x_b, dm_inv, d_b) ||
          ptrs_overlap(f_out, x_b, vol, v_b) ||
          ptrs_overlap(f_out, x_b, mass, m_b) ||
          (tet_lame != NULL && ptrs_overlap(f_out, x_b, tet_lame, l_b)) ||
          (fixed != NULL &&
           ptrs_overlap(f_out, x_b, fixed, (size_t)n_verts)) ||
          (f_ext != NULL && ptrs_overlap(f_out, x_b, f_ext, x_b))))) {
        return BM_ERR_ARG;
    }

    int f_slot = -1;
    float *f_buf = f_out;
    if (f_buf == NULL) {
        f_buf = (float *)fem_scratch_borrow(x_b, &f_slot);
        if (f_buf == NULL) {
            return BM_ERR_MEMORY;
        }
    }

    const bm_fem_material mat = {mu, lam};
    const bm_fem_params fp = {req_t, 0u};
    const float damp =
        damping == 0.0f ? 1.0f : (float)exp(-(double)damping * (double)dt);
    const uint32_t vt = resolve_threads(req_t, n_verts, 4096u);
    fem_exp_step_ctx sc;
    memset(&sc, 0, sizeof sc);
    sc.n_verts = n_verts;
    sc.threads = vt;
    sc.f_int = f_buf;
    sc.f_ext = f_ext;
    sc.mass = mass;
    sc.fixed = fixed;
    sc.x = x_io;
    sc.v = v_io;
    sc.dt = dt;
    sc.damp = damp;
    sc.gx = gx;
    sc.gy = gy;
    sc.gz = gz;

    double last_pe = 0.0;
    double last_ke = 0.0;

    if (!is_verlet) {
        sc.mode = 0;
        for (uint32_t s = 0u; s < n_steps; s++) {
            double pe = 0.0;
            const int want_e = (info != NULL && s + 1u == n_steps);
            st = bm_cpu_fem_tet_neohookean_f32(
                n_verts, n_tets, x_io, tets, dm_inv, vol, &mat, tet_lame,
                coloring, f_buf, want_e ? &pe : NULL, &fp, NULL);
            if (st != BM_OK) {
                if (f_out == NULL) fem_scratch_release(f_slot, f_buf);
                return st;
            }
            if (vt <= 1u) {
                fem_exp_step_worker(&sc, 0u);
            } else {
                bm_sme_pool_run(fem_exp_step_worker, &sc, vt);
            }
            if (want_e) {
                last_pe = pe;
                last_ke = 0.0;
                for (uint32_t i = 0u; i < vt; i++) last_ke += sc.ke[i];
            }
        }
    } else {
        st = bm_cpu_fem_tet_neohookean_f32(n_verts, n_tets, x_io, tets, dm_inv,
                                           vol, &mat, tet_lame, coloring, f_buf,
                                           NULL, &fp, NULL);
        if (st != BM_OK) {
            if (f_out == NULL) fem_scratch_release(f_slot, f_buf);
            return st;
        }
        for (uint32_t s = 0u; s < n_steps; s++) {
            sc.mode = 1;
            if (vt <= 1u) {
                fem_exp_step_worker(&sc, 0u);
            } else {
                bm_sme_pool_run(fem_exp_step_worker, &sc, vt);
            }
            double pe = 0.0;
            const int want_e = (info != NULL && s + 1u == n_steps);
            st = bm_cpu_fem_tet_neohookean_f32(
                n_verts, n_tets, x_io, tets, dm_inv, vol, &mat, tet_lame,
                coloring, f_buf, want_e ? &pe : NULL, &fp, NULL);
            if (st != BM_OK) {
                if (f_out == NULL) fem_scratch_release(f_slot, f_buf);
                return st;
            }
            sc.mode = 2;
            if (vt <= 1u) {
                fem_exp_step_worker(&sc, 0u);
            } else {
                bm_sme_pool_run(fem_exp_step_worker, &sc, vt);
            }
            if (want_e) {
                last_pe = pe;
                last_ke = 0.0;
                for (uint32_t i = 0u; i < vt; i++) last_ke += sc.ke[i];
            }
        }
    }

    if (f_out == NULL) {
        fem_scratch_release(f_slot, f_buf);
    }
    if (info != NULL) {
        info->kinetic_energy = last_ke;
        info->elastic_energy = last_pe;
    }
    return BM_OK;
}
