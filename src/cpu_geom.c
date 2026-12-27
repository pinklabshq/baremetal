// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/geom.h>

#include "sme_pool.h"

#define GEOM_SCRATCH_CAP_BYTES ((size_t)32u << 20)
#define GEOM_SCRATCH_SLOTS 2
#define GEOM_DEFAULT_TRI_LEAF 2u
#define GEOM_DEFAULT_PT_LEAF 4u
#define GEOM_RADIX_BITS 10u
#define GEOM_RADIX_BINS (1u << GEOM_RADIX_BITS)
#define GEOM_RADIX_MASK (GEOM_RADIX_BINS - 1u)
#define GEOM_STACK_CAP 96u
#define GEOM_LEAF_FLAG 0x80000000u
#define GEOM_LEAF_START_MASK 0x03FFFFFFu
#define GEOM_LEAF_CNT_SHIFT 26u
#define GEOM_LEAF_CNT_MASK 0x1Fu
#define GEOM_TILE_RAYS 256u
#define GEOM_TILE_QUERIES 256u
#define GEOM_PAR_BUILD_MIN 4096u
#define GEOM_PAR_QUERY_MIN 512u
#define GEOM_CONTAIN_MARGIN 0.999999f

// ---------------------------------------------------------------------------
// Core Detection, Overflow Helpers, & Bounded Thread-Safe Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_geom_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_geom_pcores = 2u;

static void geom_detect_pcores(void)
{
    int raw = 0;
    size_t sz = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &sz, NULL, 0) != 0 ||
        raw < 1) {
        g_geom_pcores = 2u;
        return;
    }
    uint32_t c = (uint32_t)raw;
    if (c > BM_GEOM_MAX_THREADS) {
        c = BM_GEOM_MAX_THREADS;
    }
    g_geom_pcores = c;
}

static uint32_t geom_pcores(void)
{
    pthread_once(&g_geom_pcores_once, geom_detect_pcores);
    return g_geom_pcores;
}

static uint32_t geom_resolve_threads(uint32_t requested)
{
    const uint32_t pc = geom_pcores();
    if (requested == 0u) {
        return pc;
    }
    return requested < pc ? requested : pc;
}

static inline size_t geom_align_up(size_t x, size_t a)
{
    return (x + a - 1u) & ~(a - 1u);
}

static int geom_mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static int geom_ranges_overlap(const void *a, size_t a_bytes, const void *b,
                               size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    const uintptr_t a0 = (uintptr_t)a;
    const uintptr_t b0 = (uintptr_t)b;
    return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

static void *geom_aligned_alloc(size_t bytes)
{
    void *p = NULL;
    const size_t cap = geom_align_up(bytes > 0u ? bytes : 128u, 128u);
    if (posix_memalign(&p, 128u, cap) != 0) {
        return NULL;
    }
    return p;
}

typedef struct geom_scratch_slot {
    void *ptr;
    size_t bytes;
} geom_scratch_slot;

static pthread_mutex_t g_geom_scratch_mu = PTHREAD_MUTEX_INITIALIZER;
static geom_scratch_slot g_geom_scratch[GEOM_SCRATCH_SLOTS];

static void *geom_scratch_acquire(size_t need, size_t *out_bytes)
{
    const size_t cap = geom_align_up(need > 0u ? need : 128u, 128u);
    if (cap <= GEOM_SCRATCH_CAP_BYTES &&
        pthread_mutex_trylock(&g_geom_scratch_mu) == 0) {
        int best = -1;
        for (int i = 0; i < GEOM_SCRATCH_SLOTS; i++) {
            if (g_geom_scratch[i].ptr != NULL &&
                g_geom_scratch[i].bytes >= cap) {
                if (best < 0 ||
                    g_geom_scratch[i].bytes < g_geom_scratch[best].bytes) {
                    best = i;
                }
            }
        }
        if (best >= 0) {
            void *p = g_geom_scratch[best].ptr;
            *out_bytes = g_geom_scratch[best].bytes;
            g_geom_scratch[best].ptr = NULL;
            g_geom_scratch[best].bytes = 0u;
            pthread_mutex_unlock(&g_geom_scratch_mu);
            return p;
        }
        pthread_mutex_unlock(&g_geom_scratch_mu);
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 128u, cap) != 0) {
        *out_bytes = 0u;
        return NULL;
    }
    *out_bytes = cap;
    return raw;
}

static void geom_scratch_release(void *ptr, size_t bytes)
{
    if (ptr == NULL) {
        return;
    }
    void *evict = ptr;
    if (bytes <= GEOM_SCRATCH_CAP_BYTES &&
        pthread_mutex_trylock(&g_geom_scratch_mu) == 0) {
        size_t total = 0u;
        int empty = -1;
        int smallest = 0;
        for (int i = 0; i < GEOM_SCRATCH_SLOTS; i++) {
            total += g_geom_scratch[i].bytes;
            if (g_geom_scratch[i].ptr == NULL && empty < 0) {
                empty = i;
            }
            if (g_geom_scratch[i].bytes < g_geom_scratch[smallest].bytes) {
                smallest = i;
            }
        }
        if (empty >= 0 && total + bytes <= GEOM_SCRATCH_CAP_BYTES) {
            g_geom_scratch[empty].ptr = ptr;
            g_geom_scratch[empty].bytes = bytes;
            evict = NULL;
        } else if (empty < 0 && bytes > g_geom_scratch[smallest].bytes &&
                   (total - g_geom_scratch[smallest].bytes + bytes) <=
                       GEOM_SCRATCH_CAP_BYTES) {
            evict = g_geom_scratch[smallest].ptr;
            g_geom_scratch[smallest].ptr = ptr;
            g_geom_scratch[smallest].bytes = bytes;
        }
        pthread_mutex_unlock(&g_geom_scratch_mu);
    }
    free(evict);
}

__attribute__((destructor)) static void geom_scratch_fini(void)
{
    pthread_mutex_lock(&g_geom_scratch_mu);
    for (int i = 0; i < GEOM_SCRATCH_SLOTS; i++) {
        free(g_geom_scratch[i].ptr);
        g_geom_scratch[i].ptr = NULL;
        g_geom_scratch[i].bytes = 0u;
    }
    pthread_mutex_unlock(&g_geom_scratch_mu);
}

// ---------------------------------------------------------------------------
// Public Validators
// ---------------------------------------------------------------------------

static int geom_is_tri_kind(bm_geom_prim_kind k)
{
    return k == BM_GEOM_PRIM_TRIS || k == BM_GEOM_PRIM_INDEXED_TRIS;
}

static int geom_is_point_kind(bm_geom_prim_kind k)
{
    return k == BM_GEOM_PRIM_POINTS_F3 || k == BM_GEOM_PRIM_POINTS_F4;
}

bm_status bm_geom_bvh_desc_check(const bm_geom_bvh_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (!geom_is_tri_kind(desc->kind) && !geom_is_point_kind(desc->kind)) {
        return BM_ERR_ARG;
    }
    if (desc->n_prims == 0u || desc->n_prims > BM_GEOM_MAX_PRIMS) {
        return BM_ERR_ARG;
    }
    if (desc->kind == BM_GEOM_PRIM_INDEXED_TRIS) {
        if (desc->n_vertices < 3u) {
            return BM_ERR_ARG;
        }
        if (desc->vertex_stride != 0u && desc->vertex_stride != 3u &&
            desc->vertex_stride != 4u) {
            return BM_ERR_ARG;
        }
        size_t tmp = 0u;
        const size_t vs = desc->vertex_stride == 0u ? 3u : desc->vertex_stride;
        if (geom_mul_sz_ovf((size_t)desc->n_vertices, vs * sizeof(float),
                            &tmp) ||
            geom_mul_sz_ovf((size_t)desc->n_prims, 3u * sizeof(uint32_t),
                            &tmp)) {
            return BM_ERR_RANGE;
        }
    }
    if (desc->leaf_size > BM_GEOM_MAX_LEAF_SIZE) {
        return BM_ERR_ARG;
    }
    if (desc->threads > BM_GEOM_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_geom_ray_params_check(const bm_geom_ray_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_GEOM_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((params->flags & ~BM_GEOM_RAY_BACKFACE_CULL) != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_geom_query_params_check(const bm_geom_query_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_GEOM_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (params->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_geom_icp_params_check(const bm_geom_icp_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (!isfinite(params->max_dist)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->tol) || params->tol < 0.0) {
        return BM_ERR_ARG;
    }
    if (params->threads > BM_GEOM_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((params->flags & ~(BM_GEOM_ICP_FIXED_ITERS | BM_GEOM_ICP_SRC_F4)) !=
        0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Watertight 2-ULP AABB Padding (DAZ/FTZ-Safe Across CPU & Apple G16 GPU)
// ---------------------------------------------------------------------------

static inline float geom_pad_up_2ulp(float x)
{
    if (!isfinite(x)) {
        return x;
    }
    if (x == 0.0f) {
        return 0x1.0p-125f;
    }
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof u);
    if ((u & 0x80000000u) == 0u) {
        if (u < 0x00800000u) {
            return 0x1.0p-125f;
        }
        u = (u <= 0x7F7FFFFDu) ? (u + 2u) : 0x7F7FFFFFu;
    } else {
        const uint32_t mag = u & 0x7FFFFFFFu;
        if (mag <= 0x00800002u) {
            return 0x1.0p-125f;
        }
        u = 0x80000000u | (mag - 2u);
    }
    float r = 0.0f;
    memcpy(&r, &u, sizeof r);
    return r;
}

static inline float geom_pad_down_2ulp(float x)
{
    return -geom_pad_up_2ulp(-x);
}

static inline uint32_t geom_expand_bits_10(uint32_t v)
{
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

static inline uint32_t geom_morton30(float cx, float cy, float cz,
                                     const float cmin[3], const float scale[3])
{
    float fx = (cx - cmin[0]) * scale[0];
    float fy = (cy - cmin[1]) * scale[1];
    float fz = (cz - cmin[2]) * scale[2];
    fx = fminf(fmaxf(fx, 0.0f), 1023.0f);
    fy = fminf(fmaxf(fy, 0.0f), 1023.0f);
    fz = fminf(fmaxf(fz, 0.0f), 1023.0f);
    const uint32_t qx = (uint32_t)fx;
    const uint32_t qy = (uint32_t)fy;
    const uint32_t qz = (uint32_t)fz;
    return (geom_expand_bits_10(qx) << 2) | (geom_expand_bits_10(qy) << 1) |
           geom_expand_bits_10(qz);
}

// ---------------------------------------------------------------------------
// Internal BVH Representation (64-Byte Dual-Child Nodes, 48B Tris, 16B Pts)
// ---------------------------------------------------------------------------

typedef struct cpu_bvh_node64 {
    float lmin[3];
    uint32_t left;
    float lmax[3];
    uint32_t right;
    float rmin[3];
    uint32_t parent;
    float rmax[3];
    uint32_t sub_cnt;
} cpu_bvh_node64;

typedef struct cpu_tri48 {
    float v0[3];
    uint32_t orig_idx;
    float e1[3];
    uint32_t pad1;
    float e2[3];
    uint32_t pad2;
} cpu_tri48;

typedef struct cpu_pt16 {
    float x;
    float y;
    float z;
    uint32_t orig_idx;
} cpu_pt16;

struct bm_cpu_geom_bvh {
    bm_geom_bvh_desc desc;
    uint32_t n_prims;
    uint32_t n_nodes;
    uint32_t leaf_size;
    uint32_t vertex_stride;
    bm_geom_aabb root_aabb;
    cpu_bvh_node64 *nodes;
    uint32_t *leaf_parent;
    uint32_t *sorted_to_orig;
    cpu_tri48 *tris;
    cpu_pt16 *pts;
};

static inline int load_prim_tri(bm_geom_prim_kind kind, uint32_t vstride,
                                uint32_t n_verts, const void *geom_data,
                                const uint32_t *indices, uint32_t idx,
                                float v0[3], float v1[3], float v2[3])
{
    if (kind == BM_GEOM_PRIM_TRIS) {
        const bm_geom_tri *t = ((const bm_geom_tri *)geom_data) + idx;
        v0[0] = t->v0[0];
        v0[1] = t->v0[1];
        v0[2] = t->v0[2];
        v1[0] = t->v1[0];
        v1[1] = t->v1[1];
        v1[2] = t->v1[2];
        v2[0] = t->v2[0];
        v2[1] = t->v2[1];
        v2[2] = t->v2[2];
        return 1;
    }
    const uint32_t i0 = indices[(size_t)idx * 3u + 0u];
    const uint32_t i1 = indices[(size_t)idx * 3u + 1u];
    const uint32_t i2 = indices[(size_t)idx * 3u + 2u];
    if (i0 >= n_verts || i1 >= n_verts || i2 >= n_verts) {
        return 0;
    }
    const float *vf = (const float *)geom_data;
    const float *p0 = vf + (size_t)i0 * vstride;
    const float *p1 = vf + (size_t)i1 * vstride;
    const float *p2 = vf + (size_t)i2 * vstride;
    v0[0] = p0[0];
    v0[1] = p0[1];
    v0[2] = p0[2];
    v1[0] = p1[0];
    v1[1] = p1[1];
    v1[2] = p1[2];
    v2[0] = p2[0];
    v2[1] = p2[1];
    v2[2] = p2[2];
    return 1;
}

static inline void load_prim_point(bm_geom_prim_kind kind,
                                   const void *geom_data, uint32_t idx,
                                   float p[3])
{
    if (kind == BM_GEOM_PRIM_POINTS_F3) {
        const float *f = ((const float *)geom_data) + (size_t)idx * 3u;
        p[0] = f[0];
        p[1] = f[1];
        p[2] = f[2];
    } else {
        const bm_geom_vec4f *v = ((const bm_geom_vec4f *)geom_data) + idx;
        p[0] = v->x;
        p[1] = v->y;
        p[2] = v->z;
    }
}

static inline int is_finite3(const float p[3])
{
    return isfinite(p[0]) && isfinite(p[1]) && isfinite(p[2]);
}

// ---------------------------------------------------------------------------
// Parallel LBVH Construction (Scene Bounds -> Morton -> 3x10b LSD -> Karras ->
// Atomic Bottom-Up Refit)
// ---------------------------------------------------------------------------

typedef struct bounds_part_res {
    float cmin[3];
    float cmax[3];
    int err_range;
    int err_nonfinite;
    uint32_t pad[24];
} bounds_part_res;

typedef struct bounds_job {
    bm_geom_prim_kind kind;
    uint32_t n_prims;
    uint32_t n_verts;
    uint32_t vstride;
    uint32_t n_parts;
    const void *geom_data;
    const uint32_t *indices;
    bounds_part_res *res;
} bounds_job;

static void bounds_worker(void *vctx, uint32_t part)
{
    bounds_job *j = (bounds_job *)vctx;
    const uint32_t lo =
        (uint32_t)(((uint64_t)part * j->n_prims) / j->n_parts);
    const uint32_t hi =
        (uint32_t)(((uint64_t)(part + 1u) * j->n_prims) / j->n_parts);
    float mn[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
    float mx[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    int err_rng = 0;
    int err_nf = 0;

    if (geom_is_tri_kind(j->kind)) {
        for (uint32_t i = lo; i < hi; i++) {
            float v0[3], v1[3], v2[3];
            if (!load_prim_tri(j->kind, j->vstride, j->n_verts, j->geom_data,
                               j->indices, i, v0, v1, v2)) {
                err_rng = 1;
                break;
            }
            if (!is_finite3(v0) || !is_finite3(v1) || !is_finite3(v2)) {
                err_nf = 1;
                break;
            }
            for (int a = 0; a < 3; a++) {
                const float lo_a = fminf(v0[a], fminf(v1[a], v2[a]));
                const float hi_a = fmaxf(v0[a], fmaxf(v1[a], v2[a]));
                const float c = 0.5f * (lo_a + hi_a);
                if (c < mn[a]) {
                    mn[a] = c;
                }
                if (c > mx[a]) {
                    mx[a] = c;
                }
            }
        }
    } else {
        for (uint32_t i = lo; i < hi; i++) {
            float p[3];
            load_prim_point(j->kind, j->geom_data, i, p);
            if (!is_finite3(p)) {
                err_nf = 1;
                break;
            }
            for (int a = 0; a < 3; a++) {
                if (p[a] < mn[a]) {
                    mn[a] = p[a];
                }
                if (p[a] > mx[a]) {
                    mx[a] = p[a];
                }
            }
        }
    }

    bounds_part_res *r = &j->res[part];
    r->cmin[0] = mn[0];
    r->cmin[1] = mn[1];
    r->cmin[2] = mn[2];
    r->cmax[0] = mx[0];
    r->cmax[1] = mx[1];
    r->cmax[2] = mx[2];
    r->err_range = err_rng;
    r->err_nonfinite = err_nf;
}

typedef struct morton_job {
    bm_geom_prim_kind kind;
    uint32_t n_prims;
    uint32_t n_verts;
    uint32_t vstride;
    uint32_t n_parts;
    float cmin[3];
    float scale[3];
    const void *geom_data;
    const uint32_t *indices;
    uint32_t *morton_out;
    uint32_t *idx_out;
    uint32_t *hists;
} morton_job;

static void morton_hist0_worker(void *vctx, uint32_t part)
{
    morton_job *j = (morton_job *)vctx;
    const uint32_t lo =
        (uint32_t)(((uint64_t)part * j->n_prims) / j->n_parts);
    const uint32_t hi =
        (uint32_t)(((uint64_t)(part + 1u) * j->n_prims) / j->n_parts);
    uint32_t *h = j->hists + (size_t)part * GEOM_RADIX_BINS;
    memset(h, 0, GEOM_RADIX_BINS * sizeof(uint32_t));

    if (geom_is_tri_kind(j->kind)) {
        for (uint32_t i = lo; i < hi; i++) {
            float v0[3], v1[3], v2[3];
            load_prim_tri(j->kind, j->vstride, j->n_verts, j->geom_data,
                          j->indices, i, v0, v1, v2);
            const float cx =
                0.5f * (fminf(v0[0], fminf(v1[0], v2[0])) +
                        fmaxf(v0[0], fmaxf(v1[0], v2[0])));
            const float cy =
                0.5f * (fminf(v0[1], fminf(v1[1], v2[1])) +
                        fmaxf(v0[1], fmaxf(v1[1], v2[1])));
            const float cz =
                0.5f * (fminf(v0[2], fminf(v1[2], v2[2])) +
                        fmaxf(v0[2], fmaxf(v1[2], v2[2])));
            const uint32_t m = geom_morton30(cx, cy, cz, j->cmin, j->scale);
            j->morton_out[i] = m;
            j->idx_out[i] = i;
            h[m & GEOM_RADIX_MASK]++;
        }
    } else {
        for (uint32_t i = lo; i < hi; i++) {
            float p[3];
            load_prim_point(j->kind, j->geom_data, i, p);
            const uint32_t m =
                geom_morton30(p[0], p[1], p[2], j->cmin, j->scale);
            j->morton_out[i] = m;
            j->idx_out[i] = i;
            h[m & GEOM_RADIX_MASK]++;
        }
    }
}

typedef struct radix_job {
    uint32_t n;
    uint32_t n_parts;
    uint32_t shift;
    const uint32_t *in_k;
    const uint32_t *in_v;
    uint32_t *out_k;
    uint32_t *out_v;
    uint32_t *hists;
} radix_job;

static void radix_hist_worker(void *vctx, uint32_t part)
{
    radix_job *j = (radix_job *)vctx;
    const uint32_t lo = (uint32_t)(((uint64_t)part * j->n) / j->n_parts);
    const uint32_t hi = (uint32_t)(((uint64_t)(part + 1u) * j->n) / j->n_parts);
    uint32_t *h = j->hists + (size_t)part * GEOM_RADIX_BINS;
    memset(h, 0, GEOM_RADIX_BINS * sizeof(uint32_t));
    const uint32_t sh = j->shift;
    const uint32_t *in_k = j->in_k;
    for (uint32_t i = lo; i < hi; i++) {
        h[(in_k[i] >> sh) & GEOM_RADIX_MASK]++;
    }
}

static void radix_scatter_worker(void *vctx, uint32_t part)
{
    radix_job *j = (radix_job *)vctx;
    const uint32_t lo = (uint32_t)(((uint64_t)part * j->n) / j->n_parts);
    const uint32_t hi = (uint32_t)(((uint64_t)(part + 1u) * j->n) / j->n_parts);
    uint32_t off[GEOM_RADIX_BINS];
    memcpy(off, j->hists + (size_t)part * GEOM_RADIX_BINS, sizeof off);
    const uint32_t sh = j->shift;
    const uint32_t *in_k = j->in_k;
    const uint32_t *in_v = j->in_v;
    uint32_t *out_k = j->out_k;
    uint32_t *out_v = j->out_v;
    for (uint32_t i = lo; i < hi; i++) {
        const uint32_t k = in_k[i];
        const uint32_t b = (k >> sh) & GEOM_RADIX_MASK;
        const uint32_t dst = off[b]++;
        out_k[dst] = k;
        out_v[dst] = in_v[i];
    }
}

static void radix_prefix_sum_hists(uint32_t *hists, uint32_t n_parts)
{
    uint32_t total = 0u;
    for (uint32_t b = 0u; b < GEOM_RADIX_BINS; b++) {
        for (uint32_t p = 0u; p < n_parts; p++) {
            uint32_t *slot = &hists[(size_t)p * GEOM_RADIX_BINS + b];
            const uint32_t c = *slot;
            *slot = total;
            total += c;
        }
    }
}

// ---------------------------------------------------------------------------
// Refinement of quantised Morton runs
//
// A maximal run of equal 30-bit Morton codes is ordered by primitive index, so
// its members interleave in space while every node inside the run carries an
// AABB covering the whole run: an exact traversal cannot prune there and the
// query costs one distance test per point of the run. Long runs are therefore
// re-keyed by a second 30-bit Morton code over the run's own bounding box,
// which keeps the sorted order monotone (the run stays contiguous) and
// restores spatial splits inside it. Short runs are left alone: a run of k
// points costs at most k extra tests per query, which the batched leaves
// already absorb, and re-keying it would cost a full pass over the run.
// ---------------------------------------------------------------------------
#define GEOM_REFINE_MIN_RUN 32u
#define GEOM_REFINE_PAR_MIN 8192u
#define GEOM_REFINED_FLAG 0x80000000u

static inline void geom_prim_center(bm_geom_prim_kind kind, uint32_t vstride,
                                    uint32_t n_verts, const void *geom_data,
                                    const uint32_t *indices, uint32_t idx,
                                    float c[3])
{
    if (geom_is_tri_kind(kind)) {
        float v0[3], v1[3], v2[3];
        (void)load_prim_tri(kind, vstride, n_verts, geom_data, indices, idx,
                            v0, v1, v2);
        for (int a = 0; a < 3; a++) {
            /* bounds are validated before the build, so the load cannot fail */
            const float lo = fminf(v0[a], fminf(v1[a], v2[a]));
            const float hi = fmaxf(v0[a], fmaxf(v1[a], v2[a]));
            c[a] = 0.5f * (lo + hi);
        }
    } else {
        load_prim_point(kind, geom_data, idx, c);
    }
}

typedef struct refine_job {
    bm_geom_prim_kind kind;
    const void *geom_data;
    const uint32_t *indices;
    uint32_t n_verts;
    uint32_t vstride;
    uint32_t min_run;
    uint32_t n_parts;
    uint32_t *codes;
    uint32_t *fine;
    uint32_t *order;
    uint32_t *gk;
    uint32_t *gv;
    uint32_t *tk;
    uint32_t *tv;
    uint32_t *hists;
} refine_job;

// Combines per-part boxes of a run and derives the fine digit scale. Returns
// the number of axes that can separate (-1 when a box is not finite).
static int refine_digit_scale(const float bmin[][3], const float bmax[][3],
                              uint32_t n_box, float cmin[3], float cmax[3],
                              float scale[3])
{
    for (int a = 0; a < 3; a++) {
        float lo = FLT_MAX;
        float hi = -FLT_MAX;
        for (uint32_t p = 0u; p < n_box; p++) {
            if (bmin[p][a] < lo) {
                lo = bmin[p][a];
            }
            if (bmax[p][a] > hi) {
                hi = bmax[p][a];
            }
        }
        cmin[a] = lo;
        cmax[a] = hi;
    }
    int separable = 0;
    for (int a = 0; a < 3; a++) {
        const float ext = cmax[a] - cmin[a];
        if (!isfinite(ext)) {
            return -1;
        }
        if (ext > 0.0f) {
            scale[a] = 1023.0f / ext;
            separable++;
        } else {
            scale[a] = 0.0f;
        }
    }
    return separable;
}

// Re-keys the run [s, s + m) by its own tight bounds. Returns 1 when the run
// was re-keyed; 0 when the run is a single location and nothing can separate
// it. An axis with zero extent inside the run contributes a constant digit and
// is still re-keyed on the remaining axes.
static int refine_run(refine_job *j, uint32_t s, uint32_t m)
{
    float cmin[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
    float cmax[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (uint32_t k = 0u; k < m; k++) {
        float c[3];
        geom_prim_center(j->kind, j->vstride, j->n_verts, j->geom_data,
                         j->indices, j->order[s + k], c);
        for (int a = 0; a < 3; a++) {
            if (c[a] < cmin[a]) {
                cmin[a] = c[a];
            }
            if (c[a] > cmax[a]) {
                cmax[a] = c[a];
            }
        }
    }
    float scale[3];
    const int separable = refine_digit_scale(&cmin, &cmax, 1u, cmin, cmax, scale);
    if (separable <= 0) {
        return 0;
    }

    for (uint32_t k = 0u; k < m; k++) {
        float c[3];
        geom_prim_center(j->kind, j->vstride, j->n_verts, j->geom_data,
                         j->indices, j->order[s + k], c);
        j->gk[k] = geom_morton30(c[0], c[1], c[2], cmin, scale);
        j->gv[k] = j->order[s + k];
    }

    // Three stable 10-bit LSD passes: equal fine codes keep index order, so the
    // re-keyed run stays deterministic.
    uint32_t *pk = j->gk;
    uint32_t *pv = j->gv;
    uint32_t *tk = j->tk;
    uint32_t *tv = j->tv;
    for (uint32_t sh = 0u; sh < 30u; sh += GEOM_RADIX_BITS) {
        memset(j->hists, 0, GEOM_RADIX_BINS * sizeof(uint32_t));
        for (uint32_t k = 0u; k < m; k++) {
            j->hists[(pk[k] >> sh) & GEOM_RADIX_MASK]++;
        }
        uint32_t total = 0u;
        for (uint32_t b = 0u; b < GEOM_RADIX_BINS; b++) {
            const uint32_t c = j->hists[b];
            j->hists[b] = total;
            total += c;
        }
        for (uint32_t k = 0u; k < m; k++) {
            const uint32_t b = (pk[k] >> sh) & GEOM_RADIX_MASK;
            const uint32_t dst = j->hists[b]++;
            tk[dst] = pk[k];
            tv[dst] = pv[k];
        }
        uint32_t *swap_k = pk;
        pk = tk;
        tk = swap_k;
        uint32_t *swap_v = pv;
        pv = tv;
        tv = swap_v;
    }

    for (uint32_t k = 0u; k < m; k++) {
        j->order[s + k] = pv[k];
        j->fine[s + k] = pk[k];
        j->codes[s + k] |= GEOM_REFINED_FLAG;
    }
    return 1;
}

// A long run is re-keyed across the pool: its bounding box, its gather pass, the
// three radix passes and the write-back are all element-parallel over the run,
// and every stage produces the same values as the sequential path (min/max are
// exact, the LSD passes stay stable), so the tree does not depend on the split.
typedef struct refine_par_ctx {
    refine_job *rj;
    uint32_t s;
    uint32_t m;
    uint32_t n_parts;
    uint32_t *pk;
    uint32_t *pv;
    float cmin[3];
    float scale[3];
    float bmin[BM_GEOM_MAX_THREADS][3];
    float bmax[BM_GEOM_MAX_THREADS][3];
} refine_par_ctx;

static inline void refine_part_range(uint32_t part, uint32_t n_parts, uint32_t m,
                                     uint32_t *lo, uint32_t *hi)
{
    *lo = (uint32_t)(((uint64_t)part * m) / n_parts);
    *hi = (uint32_t)(((uint64_t)(part + 1u) * m) / n_parts);
}

static void refine_bbox_worker(void *vctx, uint32_t part)
{
    refine_par_ctx *c = (refine_par_ctx *)vctx;
    refine_job *j = c->rj;
    uint32_t lo = 0u, hi = 0u;
    refine_part_range(part, c->n_parts, c->m, &lo, &hi);
    float mn[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
    float mx[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (uint32_t k = lo; k < hi; k++) {
        float p[3];
        geom_prim_center(j->kind, j->vstride, j->n_verts, j->geom_data,
                         j->indices, j->order[c->s + k], p);
        for (int a = 0; a < 3; a++) {
            if (p[a] < mn[a]) {
                mn[a] = p[a];
            }
            if (p[a] > mx[a]) {
                mx[a] = p[a];
            }
        }
    }
    for (int a = 0; a < 3; a++) {
        c->bmin[part][a] = mn[a];
        c->bmax[part][a] = mx[a];
    }
}

static void refine_gather_worker(void *vctx, uint32_t part)
{
    refine_par_ctx *c = (refine_par_ctx *)vctx;
    refine_job *j = c->rj;
    uint32_t lo = 0u, hi = 0u;
    refine_part_range(part, c->n_parts, c->m, &lo, &hi);
    for (uint32_t k = lo; k < hi; k++) {
        float p[3];
        const uint32_t orig = j->order[c->s + k];
        geom_prim_center(j->kind, j->vstride, j->n_verts, j->geom_data,
                         j->indices, orig, p);
        j->gk[k] = geom_morton30(p[0], p[1], p[2], c->cmin, c->scale);
        j->gv[k] = orig;
    }
}

static void refine_writeback_worker(void *vctx, uint32_t part)
{
    refine_par_ctx *c = (refine_par_ctx *)vctx;
    refine_job *j = c->rj;
    uint32_t lo = 0u, hi = 0u;
    refine_part_range(part, c->n_parts, c->m, &lo, &hi);
    for (uint32_t k = lo; k < hi; k++) {
        j->order[c->s + k] = c->pv[k];
        j->fine[c->s + k] = c->pk[k];
        j->codes[c->s + k] |= GEOM_REFINED_FLAG;
    }
}

static int refine_run_par(refine_job *j, uint32_t s, uint32_t m)
{
    refine_par_ctx c = {.rj = j, .s = s, .m = m, .n_parts = j->n_parts};
    bm_sme_pool_run(refine_bbox_worker, &c, c.n_parts);
    float cmax[3];
    float scale[3];
    const int separable =
        refine_digit_scale(c.bmin, c.bmax, c.n_parts, c.cmin, cmax, scale);
    if (separable <= 0) {
        return 0;
    }
    for (int a = 0; a < 3; a++) {
        c.scale[a] = scale[a];
    }
    bm_sme_pool_run(refine_gather_worker, &c, c.n_parts);

    uint32_t *pk = j->gk;
    uint32_t *pv = j->gv;
    uint32_t *tk = j->tk;
    uint32_t *tv = j->tv;
    radix_job rj = {
        .n = m,
        .n_parts = c.n_parts,
        .shift = 0u,
        .in_k = pk,
        .in_v = pv,
        .out_k = tk,
        .out_v = tv,
        .hists = j->hists,
    };
    for (uint32_t sh = 0u; sh < 30u; sh += GEOM_RADIX_BITS) {
        rj.shift = sh;
        rj.in_k = pk;
        rj.in_v = pv;
        rj.out_k = tk;
        rj.out_v = tv;
        bm_sme_pool_run(radix_hist_worker, &rj, c.n_parts);
        radix_prefix_sum_hists(j->hists, c.n_parts);
        bm_sme_pool_run(radix_scatter_worker, &rj, c.n_parts);
        uint32_t *swap_k = pk;
        pk = tk;
        tk = swap_k;
        uint32_t *swap_v = pv;
        pv = tv;
        tv = swap_v;
    }
    c.pk = pk;
    c.pv = pv;
    bm_sme_pool_run(refine_writeback_worker, &c, c.n_parts);
    return 1;
}

typedef void (*geom_run_hit)(void *ctx, uint32_t start, uint32_t len);

// A run is worth re-keying once it is long enough to dominate a query. Runs
// shorter than 1/128 of the cloud cost at most that many distance tests, which
// the leaf batches already absorb, while re-keying them would cost a pass over
// the whole run.
static inline uint32_t geom_refine_min_run(uint32_t n)
{
    const uint32_t scaled = n / 128u;
    return scaled > GEOM_REFINE_MIN_RUN ? scaled : GEOM_REFINE_MIN_RUN;
}

// True when some maximal run of equal codes is at least `len` long. Equal codes
// are sorted, so this is exactly "codes[i] == codes[i + len - 1] for some i",
// which vectorises without any run bookkeeping.
static int geom_has_long_run(const uint32_t *codes, uint32_t n, uint32_t len)
{
    if (len < 2u || n < len) {
        return 0;
    }
    const uint32_t sh = len - 1u;
    const uint32_t last = n - len;
    uint32_t i = 0u;
    for (; i + 4u <= last + 1u; i += 4u) {
        const uint32x4_t a = vld1q_u32(codes + i);
        const uint32x4_t b = vld1q_u32(codes + i + sh);
        if (vmaxvq_u32(vceqq_u32(a, b)) != 0u) {
            return 1;
        }
    }
    for (; i <= last; i++) {
        if (codes[i] == codes[i + sh]) {
            return 1;
        }
    }
    return 0;
}

// Walks the maximal runs of equal codes and returns the longest one. This is
// only reached when geom_has_long_run() has already found a run worth
// re-keying, so it stays a plain sequential pass.
static uint32_t geom_walk_runs(const uint32_t *codes, uint32_t n,
                               geom_run_hit hit, void *ctx)
{
    uint32_t max_run = 0u;
    uint32_t s = 0u;
    for (uint32_t i = 1u; i <= n; i++) {
        if (i == n || codes[i] != codes[s]) {
            const uint32_t len = i - s;
            if (len > max_run) {
                max_run = len;
            }
            if (hit != NULL) {
                hit(ctx, s, len);
            }
            s = i;
        }
    }
    return max_run;
}

static void refine_run_hit(void *ctx, uint32_t start, uint32_t len)
{
    refine_job *rj = (refine_job *)ctx;
    if (len < rj->min_run) {
        return;
    }
    if (len >= GEOM_REFINE_PAR_MIN && rj->n_parts > 1u) {
        (void)refine_run_par(rj, start, len);
    } else {
        (void)refine_run(rj, start, len);
    }
}

static void geom_refine_runs(const bm_geom_bvh_desc *desc, const void *geom_data,
                             const uint32_t *indices, uint32_t n_verts,
                             uint32_t vstride, uint32_t n, uint32_t *codes,
                             uint32_t *fine, uint32_t *order,
                             const float scene_scale[3], uint32_t n_parts)
{
    if (!(scene_scale[0] > 0.0f) && !(scene_scale[1] > 0.0f) &&
        !(scene_scale[2] > 0.0f)) {
        // Every primitive is at one point: no code can separate them.
        return;
    }
    const uint32_t min_run = geom_refine_min_run(n);
    if (!geom_has_long_run(codes, n, min_run)) {
        return;
    }
    const uint32_t max_run = geom_walk_runs(codes, n, NULL, NULL);
    if (max_run < min_run) {
        return;
    }

    const size_t buf_bytes = (size_t)max_run * sizeof(uint32_t);
    uint32_t *gk = (uint32_t *)geom_aligned_alloc(buf_bytes);
    uint32_t *gv = (uint32_t *)geom_aligned_alloc(buf_bytes);
    uint32_t *tk = (uint32_t *)geom_aligned_alloc(buf_bytes);
    uint32_t *tv = (uint32_t *)geom_aligned_alloc(buf_bytes);
    uint32_t *hists = (uint32_t *)geom_aligned_alloc(
        (size_t)GEOM_RADIX_BINS * n_parts * sizeof(uint32_t));
    if (gk == NULL || gv == NULL || tk == NULL || tv == NULL ||
        hists == NULL) {
        // Refinement only ever helps the query: fall back to the plain
        // index-ordered runs rather than failing the build.
        free(gk);
        free(gv);
        free(tk);
        free(tv);
        free(hists);
        return;
    }

    refine_job rj = {
        .kind = desc->kind,
        .geom_data = geom_data,
        .indices = indices,
        .n_verts = n_verts,
        .vstride = vstride,
        .codes = codes,
        .fine = fine,
        .order = order,
        .gk = gk,
        .gv = gv,
        .tk = tk,
        .tv = tv,
        .hists = hists,
    };
    rj.min_run = min_run;
    rj.n_parts = n_parts;
    (void)geom_walk_runs(codes, n, refine_run_hit, &rj);

    free(gk);
    free(gv);
    free(tk);
    free(tv);
    free(hists);
}

static inline int karras_delta(const uint32_t *codes, const uint32_t *fine,
                               int n, int i, int j)
{
    if (j < 0 || j >= n) {
        return -1;
    }
    const uint32_t ki = codes[i];
    const uint32_t kj = codes[j];
    const uint32_t ci = ki & ~GEOM_REFINED_FLAG;
    const uint32_t cj = kj & ~GEOM_REFINED_FLAG;
    if (ci != cj) {
        return __builtin_clz(ci ^ cj);
    }
    if ((ki & GEOM_REFINED_FLAG) != 0u) {
        const uint32_t fi = fine[i];
        const uint32_t fj = fine[j];
        if (fi != fj) {
            return 32 + __builtin_clz(fi ^ fj);
        }
    }
    return 64 + __builtin_clz((uint32_t)i ^ (uint32_t)j);
}

typedef struct karras_job {
    const uint32_t *codes;
    const uint32_t *fine;
    uint32_t n_prims;
    uint32_t leaf_size;
    uint32_t n_parts;
    cpu_bvh_node64 *nodes;
    uint32_t *leaf_parent;
} karras_job;

static void karras_topo_worker(void *vctx, uint32_t part)
{
    karras_job *jb = (karras_job *)vctx;
    const uint32_t n_nodes = jb->n_prims - 1u;
    const uint32_t lo = (uint32_t)(((uint64_t)part * n_nodes) / jb->n_parts);
    const uint32_t hi =
        (uint32_t)(((uint64_t)(part + 1u) * n_nodes) / jb->n_parts);
    const uint32_t *codes = jb->codes;
    const uint32_t *fine = jb->fine;
    const int n = (int)jb->n_prims;
    const uint32_t lsz = jb->leaf_size;
    cpu_bvh_node64 *nodes = jb->nodes;
    uint32_t *leaf_parent = jb->leaf_parent;

    for (uint32_t ui = lo; ui < hi; ui++) {
        const int i = (int)ui;
        const int d = (karras_delta(codes, fine, n, i, i + 1) -
                       karras_delta(codes, fine, n, i, i - 1)) >= 0
                          ? 1
                          : -1;
        const int d_min = karras_delta(codes, fine, n, i, i - d);
        int l_max = 2;
        while (karras_delta(codes, fine, n, i, i + l_max * d) > d_min) {
            l_max <<= 1;
        }
        int l = 0;
        for (int t = l_max >> 1; t >= 1; t >>= 1) {
            if (karras_delta(codes, fine, n, i, i + (l + t) * d) > d_min) {
                l += t;
            }
        }
        const int j = i + l * d;
        const int d_node = karras_delta(codes, fine, n, i, j);
        int s_lo = 0;
        int s_hi = l;
        while (s_hi - s_lo > 1) {
            const int mid = s_lo + ((s_hi - s_lo) >> 1);
            if (karras_delta(codes, fine, n, i, i + mid * d) > d_node) {
                s_lo = mid;
            } else {
                s_hi = mid;
            }
        }
        const int gamma = i + s_lo * d + (d < 0 ? -1 : 0);
        const int first = (i < j) ? i : j;
        const int last = (i > j) ? i : j;
        const uint32_t l_cnt = (uint32_t)(gamma - first + 1);
        const uint32_t r_cnt = (uint32_t)(last - gamma);

        if (first == gamma) {
            leaf_parent[gamma] = (ui << 1) | 0u;
        } else {
            nodes[gamma].parent = (ui << 1) | 0u;
        }
        if (last == gamma + 1) {
            leaf_parent[gamma + 1] = (ui << 1) | 1u;
        } else {
            nodes[gamma + 1].parent = (ui << 1) | 1u;
        }

        if (l_cnt <= lsz) {
            nodes[ui].left = GEOM_LEAF_FLAG |
                             ((l_cnt - 1u) << GEOM_LEAF_CNT_SHIFT) |
                             (uint32_t)first;
        } else {
            nodes[ui].left = (uint32_t)gamma;
        }
        if (r_cnt <= lsz) {
            nodes[ui].right = GEOM_LEAF_FLAG |
                              ((r_cnt - 1u) << GEOM_LEAF_CNT_SHIFT) |
                              (uint32_t)(gamma + 1);
        } else {
            nodes[ui].right = (uint32_t)(gamma + 1);
        }
        nodes[ui].sub_cnt = (uint32_t)(last - first + 1);
        if (ui == 0u) {
            nodes[0].parent = 0xFFFFFFFFu;
        }
    }
}

typedef struct refit_job {
    bm_cpu_geom_bvh *bvh;
    const void *geom_data;
    const uint32_t *indices;
    uint32_t n_parts;
    int validate_inputs;
    _Atomic uint32_t *visit;
    _Atomic int err_range;
    _Atomic int err_nonfinite;
    bm_geom_aabb root_aabb;
} refit_job;

static void gather_refit_worker(void *vctx, uint32_t part)
{
    refit_job *jb = (refit_job *)vctx;
    bm_cpu_geom_bvh *bvh = jb->bvh;
    const uint32_t n = bvh->n_prims;
    const uint32_t lo = (uint32_t)(((uint64_t)part * n) / jb->n_parts);
    const uint32_t hi = (uint32_t)(((uint64_t)(part + 1u) * n) / jb->n_parts);
    const bm_geom_prim_kind kind = bvh->desc.kind;
    cpu_bvh_node64 *nodes = bvh->nodes;
    const uint32_t *leaf_parent = bvh->leaf_parent;
    const uint32_t *s2o = bvh->sorted_to_orig;

    for (uint32_t k = lo; k < hi; k++) {
        const uint32_t orig = s2o[k];
        float mn[3], mx[3];
        if (geom_is_tri_kind(kind)) {
            float v0[3], v1[3], v2[3];
            if (!load_prim_tri(kind, bvh->vertex_stride, bvh->desc.n_vertices,
                               jb->geom_data, jb->indices, orig, v0, v1, v2)) {
                atomic_store_explicit(&jb->err_range, 1, memory_order_relaxed);
                return;
            }
            if (jb->validate_inputs &&
                (!is_finite3(v0) || !is_finite3(v1) || !is_finite3(v2))) {
                atomic_store_explicit(&jb->err_nonfinite, 1,
                                      memory_order_relaxed);
                return;
            }
            cpu_tri48 *dt = &bvh->tris[k];
            dt->v0[0] = v0[0];
            dt->v0[1] = v0[1];
            dt->v0[2] = v0[2];
            dt->orig_idx = orig;
            dt->e1[0] = v1[0] - v0[0];
            dt->e1[1] = v1[1] - v0[1];
            dt->e1[2] = v1[2] - v0[2];
            dt->pad1 = 0u;
            dt->e2[0] = v2[0] - v0[0];
            dt->e2[1] = v2[1] - v0[1];
            dt->e2[2] = v2[2] - v0[2];
            dt->pad2 = 0u;
            for (int a = 0; a < 3; a++) {
                mn[a] = geom_pad_down_2ulp(fminf(v0[a], fminf(v1[a], v2[a])));
                mx[a] = geom_pad_up_2ulp(fmaxf(v0[a], fmaxf(v1[a], v2[a])));
            }
        } else {
            float p[3];
            load_prim_point(kind, jb->geom_data, orig, p);
            if (jb->validate_inputs && !is_finite3(p)) {
                atomic_store_explicit(&jb->err_nonfinite, 1,
                                      memory_order_relaxed);
                return;
            }
            cpu_pt16 *dp = &bvh->pts[k];
            dp->x = p[0];
            dp->y = p[1];
            dp->z = p[2];
            dp->orig_idx = orig;
            for (int a = 0; a < 3; a++) {
                mn[a] = geom_pad_down_2ulp(p[a]);
                mx[a] = geom_pad_up_2ulp(p[a]);
            }
        }

        if (n == 1u) {
            jb->root_aabb.bmin[0] = mn[0];
            jb->root_aabb.bmin[1] = mn[1];
            jb->root_aabb.bmin[2] = mn[2];
            jb->root_aabb.bmax[0] = mx[0];
            jb->root_aabb.bmax[1] = mx[1];
            jb->root_aabb.bmax[2] = mx[2];
            continue;
        }

        uint32_t cur_p = leaf_parent[k];
        while (cur_p != 0xFFFFFFFFu) {
            const uint32_t p = cur_p >> 1;
            const uint32_t side = cur_p & 1u;
            if (side == 0u) {
                nodes[p].lmin[0] = mn[0];
                nodes[p].lmin[1] = mn[1];
                nodes[p].lmin[2] = mn[2];
                nodes[p].lmax[0] = mx[0];
                nodes[p].lmax[1] = mx[1];
                nodes[p].lmax[2] = mx[2];
            } else {
                nodes[p].rmin[0] = mn[0];
                nodes[p].rmin[1] = mn[1];
                nodes[p].rmin[2] = mn[2];
                nodes[p].rmax[0] = mx[0];
                nodes[p].rmax[1] = mx[1];
                nodes[p].rmax[2] = mx[2];
            }
            const uint32_t prev = atomic_fetch_add_explicit(
                &jb->visit[p], 1u, memory_order_acq_rel);
            if (prev == 0u) {
                break;
            }
            mn[0] = fminf(nodes[p].lmin[0], nodes[p].rmin[0]);
            mn[1] = fminf(nodes[p].lmin[1], nodes[p].rmin[1]);
            mn[2] = fminf(nodes[p].lmin[2], nodes[p].rmin[2]);
            mx[0] = fmaxf(nodes[p].lmax[0], nodes[p].rmax[0]);
            mx[1] = fmaxf(nodes[p].lmax[1], nodes[p].rmax[1]);
            mx[2] = fmaxf(nodes[p].lmax[2], nodes[p].rmax[2]);
            cur_p = nodes[p].parent;
            if (cur_p == 0xFFFFFFFFu) {
                jb->root_aabb.bmin[0] = mn[0];
                jb->root_aabb.bmin[1] = mn[1];
                jb->root_aabb.bmin[2] = mn[2];
                jb->root_aabb.bmax[0] = mx[0];
                jb->root_aabb.bmax[1] = mx[1];
                jb->root_aabb.bmax[2] = mx[2];
            }
        }
    }
}

static void fill_bvh_info(const bm_cpu_geom_bvh *bvh, bm_geom_info *info)
{
    if (info == NULL) {
        return;
    }
    memset(info, 0, sizeof *info);
    info->gpu_ns = 0.0;
    info->n_prims = bvh->n_prims;
    info->n_nodes = bvh->n_nodes;
    info->leaf_size = bvh->leaf_size;
    info->root_aabb = bvh->root_aabb;
}

bm_status bm_cpu_geom_bvh_create(const bm_geom_bvh_desc *desc,
                                 const void *geom_data,
                                 const uint32_t *indices,
                                 bm_cpu_geom_bvh **out, bm_geom_info *info)
{
    if (out == NULL || geom_data == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_geom_bvh_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (desc->kind == BM_GEOM_PRIM_INDEXED_TRIS && indices == NULL) {
        return BM_ERR_ARG;
    }

    const uint32_t n = desc->n_prims;
    const uint32_t n_nodes = (n > 1u) ? (n - 1u) : 0u;
    const uint32_t lsz =
        (desc->leaf_size != 0u)
            ? desc->leaf_size
            : (geom_is_tri_kind(desc->kind) ? GEOM_DEFAULT_TRI_LEAF
                                            : GEOM_DEFAULT_PT_LEAF);
    const uint32_t vstride =
        (desc->kind == BM_GEOM_PRIM_INDEXED_TRIS)
            ? (desc->vertex_stride == 0u ? 3u : desc->vertex_stride)
            : 0u;
    const uint32_t threads = geom_resolve_threads(desc->threads);
    const uint32_t n_parts = (n >= GEOM_PAR_BUILD_MIN) ? threads : 1u;

    bounds_part_res bres[BM_GEOM_MAX_THREADS];
    bounds_job bj = {
        .kind = desc->kind,
        .n_prims = n,
        .n_verts = desc->n_vertices,
        .vstride = vstride,
        .n_parts = n_parts,
        .geom_data = geom_data,
        .indices = indices,
        .res = bres,
    };
    if (n_parts > 1u) {
        bm_sme_pool_run(bounds_worker, &bj, n_parts);
    } else {
        bounds_worker(&bj, 0u);
    }

    float cmin[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
    float cmax[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (uint32_t p = 0u; p < n_parts; p++) {
        if (bres[p].err_range) {
            return BM_ERR_RANGE;
        }
        if (bres[p].err_nonfinite) {
            return BM_ERR_NONFINITE;
        }
        for (int a = 0; a < 3; a++) {
            if (bres[p].cmin[a] < cmin[a]) {
                cmin[a] = bres[p].cmin[a];
            }
            if (bres[p].cmax[a] > cmax[a]) {
                cmax[a] = bres[p].cmax[a];
            }
        }
    }
    float scale[3];
    for (int a = 0; a < 3; a++) {
        const float ext = cmax[a] - cmin[a];
        scale[a] = (ext > 0.0f && isfinite(ext)) ? (1023.0f / ext) : 0.0f;
    }

    bm_cpu_geom_bvh *bvh =
        (bm_cpu_geom_bvh *)calloc(1u, sizeof(bm_cpu_geom_bvh));
    if (bvh == NULL) {
        return BM_ERR_MEMORY;
    }
    bvh->desc = *desc;
    bvh->n_prims = n;
    bvh->n_nodes = n_nodes;
    bvh->leaf_size = lsz;
    bvh->vertex_stride = vstride;

    bvh->sorted_to_orig =
        (uint32_t *)geom_aligned_alloc((size_t)n * sizeof(uint32_t));
    if (n_nodes > 0u) {
        bvh->nodes = (cpu_bvh_node64 *)geom_aligned_alloc(
            (size_t)n_nodes * sizeof(cpu_bvh_node64));
        bvh->leaf_parent =
            (uint32_t *)geom_aligned_alloc((size_t)n * sizeof(uint32_t));
    }
    if (geom_is_tri_kind(desc->kind)) {
        bvh->tris = (cpu_tri48 *)geom_aligned_alloc(((size_t)n + 4u) *
                                                    sizeof(cpu_tri48));
    } else {
        bvh->pts = (cpu_pt16 *)geom_aligned_alloc(((size_t)n + 4u) *
                                                  sizeof(cpu_pt16));
    }

    if (bvh->sorted_to_orig == NULL ||
        (n_nodes > 0u && (bvh->nodes == NULL || bvh->leaf_parent == NULL)) ||
        (geom_is_tri_kind(desc->kind) && bvh->tris == NULL) ||
        (geom_is_point_kind(desc->kind) && bvh->pts == NULL)) {
        bm_cpu_geom_bvh_free(bvh);
        return BM_ERR_MEMORY;
    }
    // Zero-init padding tail entries to keep SIMD loads deterministic.
    if (bvh->tris != NULL) {
        memset(bvh->tris + n, 0, 4u * sizeof(cpu_tri48));
    }
    if (bvh->pts != NULL) {
        memset(bvh->pts + n, 0, 4u * sizeof(cpu_pt16));
    }

    const size_t off_k0 = 0u;
    const size_t off_k1 = geom_align_up(off_k0 + (size_t)n * 4u, 128u);
    const size_t off_v0 = geom_align_up(off_k1 + (size_t)n * 4u, 128u);
    const size_t off_hists = geom_align_up(off_v0 + (size_t)n * 4u, 128u);
    const size_t off_visit = geom_align_up(
        off_hists + (size_t)n_parts * GEOM_RADIX_BINS * 4u, 128u);
    const size_t need =
        geom_align_up(off_visit + (size_t)(n_nodes > 0u ? n_nodes : 1u) * 4u,
                      128u);

    size_t sc_bytes = 0u;
    uint8_t *sc = (uint8_t *)geom_scratch_acquire(need, &sc_bytes);
    if (sc == NULL) {
        bm_cpu_geom_bvh_free(bvh);
        return BM_ERR_MEMORY;
    }

    uint32_t *k0 = (uint32_t *)(sc + off_k0);
    uint32_t *k1 = (uint32_t *)(sc + off_k1);
    uint32_t *v0 = (uint32_t *)(sc + off_v0);
    uint32_t *hists = (uint32_t *)(sc + off_hists);
    _Atomic uint32_t *visit = (_Atomic uint32_t *)(sc + off_visit);
    uint32_t *v1 = bvh->sorted_to_orig;

    if (n == 1u) {
        v1[0] = 0u;
    } else {
        morton_job mj = {
            .kind = desc->kind,
            .n_prims = n,
            .n_verts = desc->n_vertices,
            .vstride = vstride,
            .n_parts = n_parts,
            .cmin = {cmin[0], cmin[1], cmin[2]},
            .scale = {scale[0], scale[1], scale[2]},
            .geom_data = geom_data,
            .indices = indices,
            .morton_out = k0,
            .idx_out = v0,
            .hists = hists,
        };
        if (n_parts > 1u) {
            bm_sme_pool_run(morton_hist0_worker, &mj, n_parts);
        } else {
            morton_hist0_worker(&mj, 0u);
        }

        // Pass 0 (bits 0..9): k0,v0 -> k1,v1
        radix_prefix_sum_hists(hists, n_parts);
        radix_job rj = {
            .n = n,
            .n_parts = n_parts,
            .shift = 0u,
            .in_k = k0,
            .in_v = v0,
            .out_k = k1,
            .out_v = v1,
            .hists = hists,
        };
        if (n_parts > 1u) {
            bm_sme_pool_run(radix_scatter_worker, &rj, n_parts);
        } else {
            radix_scatter_worker(&rj, 0u);
        }

        // Pass 1 (bits 10..19): k1,v1 -> k0,v0
        rj.shift = 10u;
        rj.in_k = k1;
        rj.in_v = v1;
        rj.out_k = k0;
        rj.out_v = v0;
        if (n_parts > 1u) {
            bm_sme_pool_run(radix_hist_worker, &rj, n_parts);
            radix_prefix_sum_hists(hists, n_parts);
            bm_sme_pool_run(radix_scatter_worker, &rj, n_parts);
        } else {
            radix_hist_worker(&rj, 0u);
            radix_prefix_sum_hists(hists, 1u);
            radix_scatter_worker(&rj, 0u);
        }

        // Pass 2 (bits 20..29): k0,v0 -> k1,v1 (sorted_to_orig == v1!)
        rj.shift = 20u;
        rj.in_k = k0;
        rj.in_v = v0;
        rj.out_k = k1;
        rj.out_v = v1;
        if (n_parts > 1u) {
            bm_sme_pool_run(radix_hist_worker, &rj, n_parts);
            radix_prefix_sum_hists(hists, n_parts);
            bm_sme_pool_run(radix_scatter_worker, &rj, n_parts);
        } else {
            radix_hist_worker(&rj, 0u);
            radix_prefix_sum_hists(hists, 1u);
            radix_scatter_worker(&rj, 0u);
        }

        geom_refine_runs(desc, geom_data, indices, desc->n_vertices, vstride, n,
                         k1, v0, v1, scale, n_parts);

        karras_job kj = {
            .codes = k1,
            .fine = v0,
            .n_prims = n,
            .leaf_size = lsz,
            .n_parts = n_parts,
            .nodes = bvh->nodes,
            .leaf_parent = bvh->leaf_parent,
        };
        if (n_parts > 1u) {
            bm_sme_pool_run(karras_topo_worker, &kj, n_parts);
        } else {
            karras_topo_worker(&kj, 0u);
        }
        memset((void *)visit, 0, (size_t)n_nodes * sizeof(uint32_t));
    }

    refit_job rfj = {
        .bvh = bvh,
        .geom_data = geom_data,
        .indices = indices,
        .n_parts = n_parts,
        .validate_inputs = 0,
        .visit = visit,
    };
    atomic_init(&rfj.err_range, 0);
    atomic_init(&rfj.err_nonfinite, 0);
    if (n_parts > 1u) {
        bm_sme_pool_run(gather_refit_worker, &rfj, n_parts);
    } else {
        gather_refit_worker(&rfj, 0u);
    }
    bvh->root_aabb = rfj.root_aabb;

    geom_scratch_release(sc, sc_bytes);
    fill_bvh_info(bvh, info);
    *out = bvh;
    return BM_OK;
}

bm_status bm_cpu_geom_bvh_refit(bm_cpu_geom_bvh *bvh, const void *geom_data,
                                const uint32_t *indices, bm_geom_info *info)
{
    if (bvh == NULL || geom_data == NULL) {
        return BM_ERR_ARG;
    }
    if (bvh->desc.kind == BM_GEOM_PRIM_INDEXED_TRIS && indices == NULL) {
        return BM_ERR_ARG;
    }

    const uint32_t n = bvh->n_prims;
    const uint32_t n_nodes = bvh->n_nodes;
    const uint32_t threads = geom_resolve_threads(bvh->desc.threads);
    const uint32_t n_parts = (n >= GEOM_PAR_BUILD_MIN) ? threads : 1u;

    bounds_part_res bres[BM_GEOM_MAX_THREADS];
    bounds_job bj = {
        .kind = bvh->desc.kind,
        .n_prims = n,
        .n_verts = bvh->desc.n_vertices,
        .vstride = bvh->vertex_stride,
        .n_parts = n_parts,
        .geom_data = geom_data,
        .indices = indices,
        .res = bres,
    };
    if (n_parts > 1u) {
        bm_sme_pool_run(bounds_worker, &bj, n_parts);
    } else {
        bounds_worker(&bj, 0u);
    }
    for (uint32_t p = 0u; p < n_parts; p++) {
        if (bres[p].err_range) {
            return BM_ERR_RANGE;
        }
        if (bres[p].err_nonfinite) {
            return BM_ERR_NONFINITE;
        }
    }

    size_t sc_bytes = 0u;
    const size_t need =
        (size_t)(n_nodes > 0u ? n_nodes : 1u) * sizeof(uint32_t);
    _Atomic uint32_t *visit =
        (_Atomic uint32_t *)geom_scratch_acquire(need, &sc_bytes);
    if (visit == NULL) {
        return BM_ERR_MEMORY;
    }
    if (n_nodes > 0u) {
        memset((void *)visit, 0, (size_t)n_nodes * sizeof(uint32_t));
    }

    refit_job rfj = {
        .bvh = bvh,
        .geom_data = geom_data,
        .indices = indices,
        .n_parts = n_parts,
        .validate_inputs = 1,
        .visit = visit,
    };
    atomic_init(&rfj.err_range, 0);
    atomic_init(&rfj.err_nonfinite, 0);
    if (n_parts > 1u) {
        bm_sme_pool_run(gather_refit_worker, &rfj, n_parts);
    } else {
        gather_refit_worker(&rfj, 0u);
    }
    geom_scratch_release((void *)visit, sc_bytes);

    if (atomic_load_explicit(&rfj.err_range, memory_order_relaxed)) {
        return BM_ERR_RANGE;
    }
    if (atomic_load_explicit(&rfj.err_nonfinite, memory_order_relaxed)) {
        return BM_ERR_NONFINITE;
    }
    bvh->root_aabb = rfj.root_aabb;
    fill_bvh_info(bvh, info);
    return BM_OK;
}

void bm_cpu_geom_bvh_free(bm_cpu_geom_bvh *bvh)
{
    if (bvh == NULL) {
        return;
    }
    free(bvh->nodes);
    free(bvh->leaf_parent);
    free(bvh->sorted_to_orig);
    free(bvh->tris);
    free(bvh->pts);
    free(bvh);
}

__attribute__((visibility("hidden"))) void
bm_cpu_geom_bvh_get_root_aabb(const bm_cpu_geom_bvh *bvh, bm_geom_aabb *out)
{
    if (bvh != NULL && out != NULL) {
        *out = bvh->root_aabb;
    }
}

// ---------------------------------------------------------------------------
// Watertight Moller-Trumbore Ray-Triangle Traversal (NEON 4-Wide Leaves)
// ---------------------------------------------------------------------------

static inline int ray_aabb_slab(const float orig[3], const float inv_d[3],
                                const int neg[3], float t_min, float t_max,
                                const float bmin[3], const float bmax[3],
                                float *t_near_out)
{
    const float lx = neg[0] ? bmax[0] : bmin[0];
    const float hx = neg[0] ? bmin[0] : bmax[0];
    const float ly = neg[1] ? bmax[1] : bmin[1];
    const float hy = neg[1] ? bmin[1] : bmax[1];
    const float lz = neg[2] ? bmax[2] : bmin[2];
    const float hz = neg[2] ? bmin[2] : bmax[2];

    const float tx0 = (lx - orig[0]) * inv_d[0];
    const float tx1 = (hx - orig[0]) * inv_d[0];
    const float ty0 = (ly - orig[1]) * inv_d[1];
    const float ty1 = (hy - orig[1]) * inv_d[1];
    const float tz0 = (lz - orig[2]) * inv_d[2];
    const float tz1 = (hz - orig[2]) * inv_d[2];

    // IEEE-754 fmaxf/fminf (ARM64 fmaxnm/fminnm) preserve the finite bound
    // when 0 * +-Inf yields NaN on an exact boundary plane with dir[a] == 0.
    float tn = fmaxf(t_min, tx0);
    tn = fmaxf(tn, ty0);
    tn = fmaxf(tn, tz0);
    float tf = fminf(t_max, tx1);
    tf = fminf(tf, ty1);
    tf = fminf(tf, tz1);
    *t_near_out = tn;
    return tn <= tf;
}

static inline void ray_test_tri_scalar(const cpu_tri48 *tri,
                                       const float orig[3], const float dir[3],
                                       float t_min, uint32_t cull_backface,
                                       float *best_t, float *best_u,
                                       float *best_v, uint32_t *best_idx)
{
    const float e1x = tri->e1[0], e1y = tri->e1[1], e1z = tri->e1[2];
    const float e2x = tri->e2[0], e2y = tri->e2[1], e2z = tri->e2[2];
    const float px = dir[1] * e2z - dir[2] * e2y;
    const float py = dir[2] * e2x - dir[0] * e2z;
    const float pz = dir[0] * e2y - dir[1] * e2x;
    const float det = e1x * px + e1y * py + e1z * pz;
    if (cull_backface ? (det <= 0.0f) : (det == 0.0f)) {
        return;
    }
    const float sgn = (det < 0.0f) ? -1.0f : 1.0f;
    const float adet = det * sgn;
    const float tx = orig[0] - tri->v0[0];
    const float ty = orig[1] - tri->v0[1];
    const float tz = orig[2] - tri->v0[2];
    const float u_num = (tx * px + ty * py + tz * pz) * sgn;
    if (u_num < 0.0f || u_num > adet) {
        return;
    }
    const float qx = ty * e1z - tz * e1y;
    const float qy = tz * e1x - tx * e1z;
    const float qz = tx * e1y - ty * e1x;
    const float v_num = (dir[0] * qx + dir[1] * qy + dir[2] * qz) * sgn;
    if (v_num < 0.0f || u_num + v_num > adet) {
        return;
    }
    const float inv_adet = 1.0f / adet;
    const float t = ((e2x * qx + e2y * qy + e2z * qz) * sgn) * inv_adet;
    const float bt = *best_t;
    if (t >= t_min &&
        (t < bt || (t == bt && tri->orig_idx < *best_idx))) {
        *best_t = t;
        *best_u = u_num * inv_adet;
        *best_v = v_num * inv_adet;
        *best_idx = tri->orig_idx;
    }
}

static inline void ray_test_tri_leaf_neon(const cpu_tri48 *tris, uint32_t start,
                                          uint32_t cnt, const float orig[3],
                                          const float dir[3], float t_min,
                                          uint32_t cull_backface, float *best_t,
                                          float *best_u, float *best_v,
                                          uint32_t *best_idx)
{
    uint32_t k = 0u;
    if (cnt >= 4u) {
        const float32x4_t ox = vdupq_n_f32(orig[0]);
        const float32x4_t oy = vdupq_n_f32(orig[1]);
        const float32x4_t oz = vdupq_n_f32(orig[2]);
        const float32x4_t dx = vdupq_n_f32(dir[0]);
        const float32x4_t dy = vdupq_n_f32(dir[1]);
        const float32x4_t dz = vdupq_n_f32(dir[2]);
        const float32x4_t zero = vdupq_n_f32(0.0f);
        const float32x4_t pos1 = vdupq_n_f32(1.0f);
        const float32x4_t neg1 = vdupq_n_f32(-1.0f);

        for (; k + 4u <= cnt; k += 4u) {
            const cpu_tri48 *t0 = &tris[start + k + 0u];
            const cpu_tri48 *t1 = &tris[start + k + 1u];
            const cpu_tri48 *t2 = &tris[start + k + 2u];
            const cpu_tri48 *t3 = &tris[start + k + 3u];

            // Transpose 4 triangles' v0, e1, e2 into 4-wide NEON SoA elements.
            const float32x4_t r0 = vld1q_f32(t0->v0);
            const float32x4_t r1 = vld1q_f32(t1->v0);
            const float32x4_t r2 = vld1q_f32(t2->v0);
            const float32x4_t r3 = vld1q_f32(t3->v0);
            const float32x4_t tr0 = vtrn1q_f32(r0, r1);
            const float32x4_t tr1 = vtrn2q_f32(r0, r1);
            const float32x4_t tr2 = vtrn1q_f32(r2, r3);
            const float32x4_t tr3 = vtrn2q_f32(r2, r3);
            const float32x4_t v0x = vcombine_f32(vget_low_f32(tr0), vget_low_f32(tr2));
            const float32x4_t v0y = vcombine_f32(vget_low_f32(tr1), vget_low_f32(tr3));
            const float32x4_t v0z = vcombine_f32(vget_high_f32(tr0), vget_high_f32(tr2));

            const float32x4_t a0 = vld1q_f32(t0->e1);
            const float32x4_t a1 = vld1q_f32(t1->e1);
            const float32x4_t a2 = vld1q_f32(t2->e1);
            const float32x4_t a3 = vld1q_f32(t3->e1);
            const float32x4_t ta0 = vtrn1q_f32(a0, a1);
            const float32x4_t ta1 = vtrn2q_f32(a0, a1);
            const float32x4_t ta2 = vtrn1q_f32(a2, a3);
            const float32x4_t ta3 = vtrn2q_f32(a2, a3);
            const float32x4_t e1x = vcombine_f32(vget_low_f32(ta0), vget_low_f32(ta2));
            const float32x4_t e1y = vcombine_f32(vget_low_f32(ta1), vget_low_f32(ta3));
            const float32x4_t e1z = vcombine_f32(vget_high_f32(ta0), vget_high_f32(ta2));

            const float32x4_t b0 = vld1q_f32(t0->e2);
            const float32x4_t b1 = vld1q_f32(t1->e2);
            const float32x4_t b2 = vld1q_f32(t2->e2);
            const float32x4_t b3 = vld1q_f32(t3->e2);
            const float32x4_t tb0 = vtrn1q_f32(b0, b1);
            const float32x4_t tb1 = vtrn2q_f32(b0, b1);
            const float32x4_t tb2 = vtrn1q_f32(b2, b3);
            const float32x4_t tb3 = vtrn2q_f32(b2, b3);
            const float32x4_t e2x = vcombine_f32(vget_low_f32(tb0), vget_low_f32(tb2));
            const float32x4_t e2y = vcombine_f32(vget_low_f32(tb1), vget_low_f32(tb3));
            const float32x4_t e2z = vcombine_f32(vget_high_f32(tb0), vget_high_f32(tb2));

            const float32x4_t px = vfmsq_f32(vmulq_f32(dy, e2z), dz, e2y);
            const float32x4_t py = vfmsq_f32(vmulq_f32(dz, e2x), dx, e2z);
            const float32x4_t pz = vfmsq_f32(vmulq_f32(dx, e2y), dy, e2x);
            const float32x4_t det = vfmaq_f32(
                vfmaq_f32(vmulq_f32(e1x, px), e1y, py), e1z, pz);

            uint32x4_t mask = cull_backface
                                  ? vcgtq_f32(det, zero)
                                  : vmvnq_u32(vceqq_f32(det, zero));
            if (vmaxvq_u32(mask) == 0u) {
                continue;
            }
            const float32x4_t sgn = vbslq_f32(vcltq_f32(det, zero), neg1, pos1);
            const float32x4_t adet = vmulq_f32(det, sgn);

            const float32x4_t tx = vsubq_f32(ox, v0x);
            const float32x4_t ty = vsubq_f32(oy, v0y);
            const float32x4_t tz = vsubq_f32(oz, v0z);
            const float32x4_t u_num = vmulq_f32(
                vfmaq_f32(vfmaq_f32(vmulq_f32(tx, px), ty, py), tz, pz), sgn);
            mask = vandq_u32(mask, vcgeq_f32(u_num, zero));
            mask = vandq_u32(mask, vcleq_f32(u_num, adet));
            if (vmaxvq_u32(mask) == 0u) {
                continue;
            }

            const float32x4_t qx = vfmsq_f32(vmulq_f32(ty, e1z), tz, e1y);
            const float32x4_t qy = vfmsq_f32(vmulq_f32(tz, e1x), tx, e1z);
            const float32x4_t qz = vfmsq_f32(vmulq_f32(tx, e1y), ty, e1x);
            const float32x4_t v_num = vmulq_f32(
                vfmaq_f32(vfmaq_f32(vmulq_f32(dx, qx), dy, qy), dz, qz), sgn);
            mask = vandq_u32(mask, vcgeq_f32(v_num, zero));
            mask = vandq_u32(mask, vcleq_f32(vaddq_f32(u_num, v_num), adet));
            if (vmaxvq_u32(mask) == 0u) {
                continue;
            }

            const float32x4_t t_num = vmulq_f32(
                vfmaq_f32(vfmaq_f32(vmulq_f32(e2x, qx), e2y, qy), e2z, qz),
                sgn);
            const float32x4_t inv_adet = vdivq_f32(pos1, adet);
            const float32x4_t tv = vmulq_f32(t_num, inv_adet);
            const float32x4_t uv = vmulq_f32(u_num, inv_adet);
            const float32x4_t vv = vmulq_f32(v_num, inv_adet);

            uint32_t m_arr[4];
            float t_arr[4], u_arr[4], v_arr[4];
            vst1q_u32(m_arr, mask);
            vst1q_f32(t_arr, tv);
            vst1q_f32(u_arr, uv);
            vst1q_f32(v_arr, vv);
            const uint32_t ids[4] = {t0->orig_idx, t1->orig_idx, t2->orig_idx,
                                     t3->orig_idx};
            for (int li = 0; li < 4; li++) {
                if (m_arr[li] != 0u) {
                    const float t = t_arr[li];
                    const float bt = *best_t;
                    if (t >= t_min &&
                        (t < bt || (t == bt && ids[li] < *best_idx))) {
                        *best_t = t;
                        *best_u = u_arr[li];
                        *best_v = v_arr[li];
                        *best_idx = ids[li];
                    }
                }
            }
        }
    }
    for (; k < cnt; k++) {
        ray_test_tri_scalar(&tris[start + k], orig, dir, t_min, cull_backface,
                            best_t, best_u, best_v, best_idx);
    }
}

static inline int ray_test_tri_anyhit_leaf(const cpu_tri48 *tris,
                                           uint32_t start, uint32_t cnt,
                                           const float orig[3],
                                           const float dir[3], float t_min,
                                           float t_max, uint32_t cull_backface)
{
    float bt = t_max;
    float bu = 0.0f;
    float bv = 0.0f;
    uint32_t bidx = BM_GEOM_INVALID_IDX;
    ray_test_tri_leaf_neon(tris, start, cnt, orig, dir, t_min, cull_backface,
                           &bt, &bu, &bv, &bidx);
    return bidx != BM_GEOM_INVALID_IDX;
}

static inline bm_geom_hit trace_ray_closest(const bm_cpu_geom_bvh *bvh,
                                            const bm_geom_ray *r,
                                            uint32_t cull_backface)
{
    bm_geom_hit hit;
    hit.t = r->t_max;
    hit.u = 0.0f;
    hit.v = 0.0f;
    hit.tri_idx = BM_GEOM_INVALID_IDX;

    const float orig[3] = {r->origin[0], r->origin[1], r->origin[2]};
    const float dir[3] = {r->dir[0], r->dir[1], r->dir[2]};
    const float t_min = r->t_min;
    const float t_max = r->t_max;
    if (!is_finite3(orig) || !is_finite3(dir) || !isfinite(t_min) ||
        !isfinite(t_max) ||
        (dir[0] == 0.0f && dir[1] == 0.0f && dir[2] == 0.0f) ||
        !(t_min <= t_max)) {
        return hit;
    }

    if (bvh->n_prims <= bvh->leaf_size) {
        ray_test_tri_leaf_neon(bvh->tris, 0u, bvh->n_prims, orig, dir, t_min,
                               cull_backface, &hit.t, &hit.u, &hit.v,
                               &hit.tri_idx);
        return hit;
    }

    const float inv_d[3] = {1.0f / dir[0], 1.0f / dir[1], 1.0f / dir[2]};
    const int neg[3] = {signbit(inv_d[0]) != 0, signbit(inv_d[1]) != 0,
                        signbit(inv_d[2]) != 0};
    const cpu_bvh_node64 *nodes = bvh->nodes;
    const cpu_tri48 *tris = bvh->tris;

    uint32_t st_node[GEOM_STACK_CAP];
    float st_t[GEOM_STACK_CAP];
    uint32_t sp = 0u;
    uint32_t cur = 0u;

    for (;;) {
        const cpu_bvh_node64 *nd = &nodes[cur];
        float tl = 0.0f, tr = 0.0f;
        const int hl = ray_aabb_slab(orig, inv_d, neg, t_min, hit.t, nd->lmin,
                                     nd->lmax, &tl);
        const int hr = ray_aabb_slab(orig, inv_d, neg, t_min, hit.t, nd->rmin,
                                     nd->rmax, &tr);

        uint32_t c_near = 0u, c_far = 0u;
        float t_far = 0.0f;
        int do_near = 0, do_far = 0;

        if (hl && hr) {
            if (tl <= tr) {
                c_near = nd->left;
                c_far = nd->right;
                t_far = tr;
            } else {
                c_near = nd->right;
                c_far = nd->left;
                t_far = tl;
            }
            do_near = 1;
            do_far = 1;
        } else if (hl) {
            c_near = nd->left;
            do_near = 1;
        } else if (hr) {
            c_near = nd->right;
            do_near = 1;
        }

        // Process leaf children immediately before popping stack.
        if (do_near && (c_near & GEOM_LEAF_FLAG) != 0u) {
            const uint32_t start = c_near & GEOM_LEAF_START_MASK;
            const uint32_t cnt =
                ((c_near >> GEOM_LEAF_CNT_SHIFT) & GEOM_LEAF_CNT_MASK) + 1u;
            ray_test_tri_leaf_neon(tris, start, cnt, orig, dir, t_min,
                                   cull_backface, &hit.t, &hit.u, &hit.v,
                                   &hit.tri_idx);
            do_near = 0;
        }
        if (do_far && t_far <= hit.t && (c_far & GEOM_LEAF_FLAG) != 0u) {
            const uint32_t start = c_far & GEOM_LEAF_START_MASK;
            const uint32_t cnt =
                ((c_far >> GEOM_LEAF_CNT_SHIFT) & GEOM_LEAF_CNT_MASK) + 1u;
            ray_test_tri_leaf_neon(tris, start, cnt, orig, dir, t_min,
                                   cull_backface, &hit.t, &hit.u, &hit.v,
                                   &hit.tri_idx);
            do_far = 0;
        } else if (do_far && t_far > hit.t) {
            do_far = 0;
        }

        if (do_near && do_far) {
            if (sp < GEOM_STACK_CAP) {
                st_node[sp] = c_far;
                st_t[sp] = t_far;
                sp++;
            }
            cur = c_near;
            continue;
        }
        if (do_near) {
            cur = c_near;
            continue;
        }
        if (do_far) {
            cur = c_far;
            continue;
        }

        int found_next = 0;
        while (sp > 0u) {
            sp--;
            if (st_t[sp] <= hit.t) {
                cur = st_node[sp];
                found_next = 1;
                break;
            }
        }
        if (!found_next) {
            break;
        }
    }
    return hit;
}

static inline uint32_t trace_ray_anyhit(const bm_cpu_geom_bvh *bvh,
                                        const bm_geom_ray *r,
                                        uint32_t cull_backface)
{
    const float orig[3] = {r->origin[0], r->origin[1], r->origin[2]};
    const float dir[3] = {r->dir[0], r->dir[1], r->dir[2]};
    const float t_min = r->t_min;
    const float t_max = r->t_max;
    if (!is_finite3(orig) || !is_finite3(dir) || !isfinite(t_min) ||
        !isfinite(t_max) ||
        (dir[0] == 0.0f && dir[1] == 0.0f && dir[2] == 0.0f) ||
        !(t_min <= t_max)) {
        return 0u;
    }

    if (bvh->n_prims <= bvh->leaf_size) {
        return (uint32_t)ray_test_tri_anyhit_leaf(
            bvh->tris, 0u, bvh->n_prims, orig, dir, t_min, t_max, cull_backface);
    }

    const float inv_d[3] = {1.0f / dir[0], 1.0f / dir[1], 1.0f / dir[2]};
    const int neg[3] = {signbit(inv_d[0]) != 0, signbit(inv_d[1]) != 0,
                        signbit(inv_d[2]) != 0};
    const cpu_bvh_node64 *nodes = bvh->nodes;
    const cpu_tri48 *tris = bvh->tris;

    uint32_t st_node[GEOM_STACK_CAP];
    uint32_t sp = 0u;
    uint32_t cur = 0u;

    for (;;) {
        const cpu_bvh_node64 *nd = &nodes[cur];
        float tl = 0.0f, tr = 0.0f;
        const int hl = ray_aabb_slab(orig, inv_d, neg, t_min, t_max, nd->lmin,
                                     nd->lmax, &tl);
        const int hr = ray_aabb_slab(orig, inv_d, neg, t_min, t_max, nd->rmin,
                                     nd->rmax, &tr);

        uint32_t c0 = 0u, c1 = 0u;
        int d0 = 0, d1 = 0;
        if (hl && hr) {
            if (tl <= tr) {
                c0 = nd->left;
                c1 = nd->right;
            } else {
                c0 = nd->right;
                c1 = nd->left;
            }
            d0 = 1;
            d1 = 1;
        } else if (hl) {
            c0 = nd->left;
            d0 = 1;
        } else if (hr) {
            c0 = nd->right;
            d0 = 1;
        }

        if (d0 && (c0 & GEOM_LEAF_FLAG) != 0u) {
            const uint32_t start = c0 & GEOM_LEAF_START_MASK;
            const uint32_t cnt =
                ((c0 >> GEOM_LEAF_CNT_SHIFT) & GEOM_LEAF_CNT_MASK) + 1u;
            if (ray_test_tri_anyhit_leaf(tris, start, cnt, orig, dir, t_min,
                                         t_max, cull_backface)) {
                return 1u;
            }
            d0 = 0;
        }
        if (d1 && (c1 & GEOM_LEAF_FLAG) != 0u) {
            const uint32_t start = c1 & GEOM_LEAF_START_MASK;
            const uint32_t cnt =
                ((c1 >> GEOM_LEAF_CNT_SHIFT) & GEOM_LEAF_CNT_MASK) + 1u;
            if (ray_test_tri_anyhit_leaf(tris, start, cnt, orig, dir, t_min,
                                         t_max, cull_backface)) {
                return 1u;
            }
            d1 = 0;
        }

        if (d0 && d1) {
            if (sp < GEOM_STACK_CAP) {
                st_node[sp++] = c1;
            }
            cur = c0;
            continue;
        }
        if (d0) {
            cur = c0;
            continue;
        }
        if (d1) {
            cur = c1;
            continue;
        }
        if (sp == 0u) {
            return 0u;
        }
        cur = st_node[--sp];
    }
}

typedef struct ray_slice_job {
    const bm_cpu_geom_bvh *bvh;
    const bm_geom_ray *rays;
    bm_geom_hit *hits;
    uint32_t *hit_mask;
    uint32_t start;
    uint32_t end;
    uint32_t cull;
    _Atomic uint32_t next;
} ray_slice_job;

static void raycast_worker(void *vctx, uint32_t part)
{
    (void)part;
    ray_slice_job *j = (ray_slice_job *)vctx;
    for (;;) {
        const uint32_t lo = atomic_fetch_add_explicit(&j->next, GEOM_TILE_RAYS,
                                                      memory_order_relaxed);
        if (lo >= j->end) {
            break;
        }
        const uint32_t hi =
            (lo + GEOM_TILE_RAYS < j->end) ? (lo + GEOM_TILE_RAYS) : j->end;
        for (uint32_t r = lo; r < hi; r++) {
            j->hits[r] = trace_ray_closest(j->bvh, &j->rays[r], j->cull);
        }
    }
}

static void anyhit_worker(void *vctx, uint32_t part)
{
    (void)part;
    ray_slice_job *j = (ray_slice_job *)vctx;
    for (;;) {
        const uint32_t lo = atomic_fetch_add_explicit(&j->next, GEOM_TILE_RAYS,
                                                      memory_order_relaxed);
        if (lo >= j->end) {
            break;
        }
        const uint32_t hi =
            (lo + GEOM_TILE_RAYS < j->end) ? (lo + GEOM_TILE_RAYS) : j->end;
        for (uint32_t r = lo; r < hi; r++) {
            j->hit_mask[r] = trace_ray_anyhit(j->bvh, &j->rays[r], j->cull);
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_geom_raycast_slice(const bm_cpu_geom_bvh *bvh, uint32_t start,
                          uint32_t count, const bm_geom_ray *rays,
                          bm_geom_hit *hits, uint32_t flags, uint32_t threads)
{
    if (count == 0u) {
        return BM_OK;
    }
    const uint32_t t = geom_resolve_threads(threads);
    const uint32_t cull = (flags & BM_GEOM_RAY_BACKFACE_CULL) != 0u ? 1u : 0u;
    if (t <= 1u || count < GEOM_PAR_QUERY_MIN) {
        for (uint32_t r = start; r < start + count; r++) {
            hits[r] = trace_ray_closest(bvh, &rays[r], cull);
        }
        return BM_OK;
    }
    ray_slice_job jb = {
        .bvh = bvh,
        .rays = rays,
        .hits = hits,
        .hit_mask = NULL,
        .start = start,
        .end = start + count,
        .cull = cull,
    };
    atomic_init(&jb.next, start);
    bm_sme_pool_run(raycast_worker, &jb, t);
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_geom_anyhit_slice(const bm_cpu_geom_bvh *bvh, uint32_t start,
                         uint32_t count, const bm_geom_ray *rays,
                         uint32_t *hit_mask, uint32_t flags, uint32_t threads)
{
    if (count == 0u) {
        return BM_OK;
    }
    const uint32_t t = geom_resolve_threads(threads);
    const uint32_t cull = (flags & BM_GEOM_RAY_BACKFACE_CULL) != 0u ? 1u : 0u;
    if (t <= 1u || count < GEOM_PAR_QUERY_MIN) {
        for (uint32_t r = start; r < start + count; r++) {
            hit_mask[r] = trace_ray_anyhit(bvh, &rays[r], cull);
        }
        return BM_OK;
    }
    ray_slice_job jb = {
        .bvh = bvh,
        .rays = rays,
        .hits = NULL,
        .hit_mask = hit_mask,
        .start = start,
        .end = start + count,
        .cull = cull,
    };
    atomic_init(&jb.next, start);
    bm_sme_pool_run(anyhit_worker, &jb, t);
    return BM_OK;
}

bm_status bm_cpu_geom_raycast(const bm_cpu_geom_bvh *bvh, uint32_t n_rays,
                              const bm_geom_ray *rays, bm_geom_hit *hits,
                              const bm_geom_ray_params *params,
                              bm_geom_info *info)
{
    if (bvh == NULL || !geom_is_tri_kind(bvh->desc.kind) || n_rays == 0u ||
        rays == NULL || hits == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_geom_ray_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (geom_ranges_overlap(rays, (size_t)n_rays * sizeof(bm_geom_ray), hits,
                            (size_t)n_rays * sizeof(bm_geom_hit))) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const uint32_t flags = params != NULL ? params->flags : 0u;
    st = bm_cpu_geom_raycast_slice(bvh, 0u, n_rays, rays, hits, flags, threads);
    if (st == BM_OK) {
        fill_bvh_info(bvh, info);
    }
    return st;
}

bm_status bm_cpu_geom_anyhit(const bm_cpu_geom_bvh *bvh, uint32_t n_rays,
                             const bm_geom_ray *rays, uint32_t *hit_mask,
                             const bm_geom_ray_params *params,
                             bm_geom_info *info)
{
    if (bvh == NULL || !geom_is_tri_kind(bvh->desc.kind) || n_rays == 0u ||
        rays == NULL || hit_mask == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_geom_ray_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (geom_ranges_overlap(rays, (size_t)n_rays * sizeof(bm_geom_ray),
                            hit_mask, (size_t)n_rays * sizeof(uint32_t))) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const uint32_t flags = params != NULL ? params->flags : 0u;
    st = bm_cpu_geom_anyhit_slice(bvh, 0u, n_rays, rays, hit_mask, flags,
                                  threads);
    if (st == BM_OK) {
        fill_bvh_info(bvh, info);
    }
    return st;
}

// ---------------------------------------------------------------------------
// Exact 3D Point-Cloud 1-NN & Ball-Radius Count (NEON ld4 4-Wide Leaves)
// ---------------------------------------------------------------------------

static inline float min_aabb_dist_sq(const float q[3], const float bmin[3],
                                     const float bmax[3])
{
    const float dx = fmaxf(fmaxf(bmin[0] - q[0], 0.0f), q[0] - bmax[0]);
    const float dy = fmaxf(fmaxf(bmin[1] - q[1], 0.0f), q[1] - bmax[1]);
    const float dz = fmaxf(fmaxf(bmin[2] - q[2], 0.0f), q[2] - bmax[2]);
    return fmaf(dz, dz, fmaf(dy, dy, dx * dx));
}

static inline float max_aabb_dist_sq(const float q[3], const float bmin[3],
                                     const float bmax[3])
{
    const float fx = fmaxf(fabsf(q[0] - bmin[0]), fabsf(q[0] - bmax[0]));
    const float fy = fmaxf(fabsf(q[1] - bmin[1]), fabsf(q[1] - bmax[1]));
    const float fz = fmaxf(fabsf(q[2] - bmin[2]), fabsf(q[2] - bmax[2]));
    return fmaf(fz, fz, fmaf(fy, fy, fx * fx));
}

static inline void nn_test_leaf_neon(const cpu_pt16 *pts, uint32_t start,
                                     uint32_t cnt, const float q[3],
                                     float *best_d2, uint32_t *best_idx,
                                     float *best_pt)
{
    uint32_t k = 0u;
    float bd2 = *best_d2;
    uint32_t bidx = *best_idx;
    if (cnt >= 4u) {
        const float32x4_t qx = vdupq_n_f32(q[0]);
        const float32x4_t qy = vdupq_n_f32(q[1]);
        const float32x4_t qz = vdupq_n_f32(q[2]);
        for (; k + 4u <= cnt; k += 4u) {
            const float32x4x4_t p4 =
                vld4q_f32((const float *)&pts[start + k]);
            const float32x4_t dx = vsubq_f32(p4.val[0], qx);
            const float32x4_t dy = vsubq_f32(p4.val[1], qy);
            const float32x4_t dz = vsubq_f32(p4.val[2], qz);
            const float32x4_t d2 = vfmaq_f32(
                vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
            const float mn = vminvq_f32(d2);
            if (mn <= bd2) {
                float d_arr[4];
                vst1q_f32(d_arr, d2);
                for (uint32_t li = 0u; li < 4u; li++) {
                    const float d = d_arr[li];
                    const cpu_pt16 *pt = &pts[start + k + li];
                    if (d < bd2 || (d == bd2 && pt->orig_idx < bidx)) {
                        bd2 = d;
                        bidx = pt->orig_idx;
                        if (best_pt != NULL) {
                            best_pt[0] = pt->x;
                            best_pt[1] = pt->y;
                            best_pt[2] = pt->z;
                        }
                    }
                }
            }
        }
    }
    for (; k < cnt; k++) {
        const cpu_pt16 *pt = &pts[start + k];
        const float dx = pt->x - q[0];
        const float dy = pt->y - q[1];
        const float dz = pt->z - q[2];
        const float d = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
        if (d < bd2 || (d == bd2 && pt->orig_idx < bidx)) {
            bd2 = d;
            bidx = pt->orig_idx;
            if (best_pt != NULL) {
                best_pt[0] = pt->x;
                best_pt[1] = pt->y;
                best_pt[2] = pt->z;
            }
        }
    }
    *best_d2 = bd2;
    *best_idx = bidx;
}

static inline void query_point_nn(const bm_cpu_geom_bvh *bvh, const float q[3],
                                  uint32_t *out_idx, float *out_d2,
                                  float *out_pt)
{
    float best_d2 = INFINITY;
    uint32_t best_idx = BM_GEOM_INVALID_IDX;
    if (bvh->n_prims <= bvh->leaf_size) {
        nn_test_leaf_neon(bvh->pts, 0u, bvh->n_prims, q, &best_d2, &best_idx,
                          out_pt);
        *out_idx = best_idx;
        if (out_d2 != NULL) {
            *out_d2 = best_d2;
        }
        return;
    }

    const cpu_bvh_node64 *nodes = bvh->nodes;
    const cpu_pt16 *pts = bvh->pts;
    uint32_t st_node[GEOM_STACK_CAP];
    float st_d2[GEOM_STACK_CAP];
    uint32_t sp = 0u;
    uint32_t cur = 0u;

    for (;;) {
        const cpu_bvh_node64 *nd = &nodes[cur];
        const float dl = min_aabb_dist_sq(q, nd->lmin, nd->lmax);
        const float dr = min_aabb_dist_sq(q, nd->rmin, nd->rmax);

        uint32_t c_near, c_far;
        float d_near, d_far;
        if (dl <= dr) {
            c_near = nd->left;
            d_near = dl;
            c_far = nd->right;
            d_far = dr;
        } else {
            c_near = nd->right;
            d_near = dr;
            c_far = nd->left;
            d_far = dl;
        }

        int do_near = (d_near <= best_d2);
        int do_far = (d_far <= best_d2);

        if (do_near && (c_near & GEOM_LEAF_FLAG) != 0u) {
            const uint32_t start = c_near & GEOM_LEAF_START_MASK;
            const uint32_t cnt =
                ((c_near >> GEOM_LEAF_CNT_SHIFT) & GEOM_LEAF_CNT_MASK) + 1u;
            nn_test_leaf_neon(pts, start, cnt, q, &best_d2, &best_idx, out_pt);
            do_near = 0;
            if (d_far > best_d2) {
                do_far = 0;
            }
        }
        if (do_far && (c_far & GEOM_LEAF_FLAG) != 0u) {
            const uint32_t start = c_far & GEOM_LEAF_START_MASK;
            const uint32_t cnt =
                ((c_far >> GEOM_LEAF_CNT_SHIFT) & GEOM_LEAF_CNT_MASK) + 1u;
            nn_test_leaf_neon(pts, start, cnt, q, &best_d2, &best_idx, out_pt);
            do_far = 0;
        }

        if (do_near && do_far) {
            if (sp < GEOM_STACK_CAP) {
                st_node[sp] = c_far;
                st_d2[sp] = d_far;
                sp++;
            }
            cur = c_near;
            continue;
        }
        if (do_near) {
            cur = c_near;
            continue;
        }
        if (do_far) {
            cur = c_far;
            continue;
        }

        int found_next = 0;
        while (sp > 0u) {
            sp--;
            if (st_d2[sp] <= best_d2) {
                cur = st_node[sp];
                found_next = 1;
                break;
            }
        }
        if (!found_next) {
            break;
        }
    }

    *out_idx = best_idx;
    if (out_d2 != NULL) {
        *out_d2 = best_d2;
    }
}

static inline uint32_t radius_test_leaf_neon(const cpu_pt16 *pts,
                                             uint32_t start, uint32_t cnt,
                                             const float q[3], float r2)
{
    uint32_t k = 0u;
    uint32_t acc = 0u;
    if (cnt >= 4u) {
        const float32x4_t qx = vdupq_n_f32(q[0]);
        const float32x4_t qy = vdupq_n_f32(q[1]);
        const float32x4_t qz = vdupq_n_f32(q[2]);
        const float32x4_t r2v = vdupq_n_f32(r2);
        uint32x4_t cv = vdupq_n_u32(0u);
        for (; k + 4u <= cnt; k += 4u) {
            const float32x4x4_t p4 =
                vld4q_f32((const float *)&pts[start + k]);
            const float32x4_t dx = vsubq_f32(p4.val[0], qx);
            const float32x4_t dy = vsubq_f32(p4.val[1], qy);
            const float32x4_t dz = vsubq_f32(p4.val[2], qz);
            const float32x4_t d2 = vfmaq_f32(
                vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
            const uint32x4_t hit = vcleq_f32(d2, r2v);
            cv = vsubq_u32(cv, hit);
        }
        acc += vaddvq_u32(cv);
    }
    for (; k < cnt; k++) {
        const cpu_pt16 *pt = &pts[start + k];
        const float dx = pt->x - q[0];
        const float dy = pt->y - q[1];
        const float dz = pt->z - q[2];
        const float d2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
        if (d2 <= r2) {
            acc++;
        }
    }
    return acc;
}

static inline uint32_t query_radius_count(const bm_cpu_geom_bvh *bvh,
                                          const float q[3], float r2,
                                          float r2_safe)
{
    if (bvh->n_prims <= bvh->leaf_size) {
        return radius_test_leaf_neon(bvh->pts, 0u, bvh->n_prims, q, r2);
    }
    const cpu_bvh_node64 *nodes = bvh->nodes;
    const cpu_pt16 *pts = bvh->pts;
    uint32_t st_node[GEOM_STACK_CAP];
    uint32_t sp = 0u;
    uint32_t cur = 0u;
    uint32_t total = 0u;

    for (;;) {
        const cpu_bvh_node64 *nd = &nodes[cur];

        // Complete-containment short-circuit for dense balls.
        float umin[3], umax[3];
        umin[0] = fminf(nd->lmin[0], nd->rmin[0]);
        umin[1] = fminf(nd->lmin[1], nd->rmin[1]);
        umin[2] = fminf(nd->lmin[2], nd->rmin[2]);
        umax[0] = fmaxf(nd->lmax[0], nd->rmax[0]);
        umax[1] = fmaxf(nd->lmax[1], nd->rmax[1]);
        umax[2] = fmaxf(nd->lmax[2], nd->rmax[2]);
        if (max_aabb_dist_sq(q, umin, umax) < r2_safe) {
            total += nd->sub_cnt;
            if (sp == 0u) {
                break;
            }
            cur = st_node[--sp];
            continue;
        }

        const int hl = (min_aabb_dist_sq(q, nd->lmin, nd->lmax) <= r2);
        const int hr = (min_aabb_dist_sq(q, nd->rmin, nd->rmax) <= r2);
        uint32_t c0 = nd->left;
        uint32_t c1 = nd->right;
        int d0 = hl;
        int d1 = hr;

        if (d0 && (c0 & GEOM_LEAF_FLAG) != 0u) {
            const uint32_t start = c0 & GEOM_LEAF_START_MASK;
            const uint32_t cnt =
                ((c0 >> GEOM_LEAF_CNT_SHIFT) & GEOM_LEAF_CNT_MASK) + 1u;
            total += radius_test_leaf_neon(pts, start, cnt, q, r2);
            d0 = 0;
        }
        if (d1 && (c1 & GEOM_LEAF_FLAG) != 0u) {
            const uint32_t start = c1 & GEOM_LEAF_START_MASK;
            const uint32_t cnt =
                ((c1 >> GEOM_LEAF_CNT_SHIFT) & GEOM_LEAF_CNT_MASK) + 1u;
            total += radius_test_leaf_neon(pts, start, cnt, q, r2);
            d1 = 0;
        }

        if (d0 && d1) {
            if (sp < GEOM_STACK_CAP) {
                st_node[sp++] = c1;
            }
            cur = c0;
            continue;
        }
        if (d0) {
            cur = c0;
            continue;
        }
        if (d1) {
            cur = c1;
            continue;
        }
        if (sp == 0u) {
            break;
        }
        cur = st_node[--sp];
    }
    return total;
}

typedef struct pt_query_job {
    const bm_cpu_geom_bvh *bvh;
    const void *queries;
    bm_geom_prim_kind query_kind;
    uint32_t *out_u32;
    float *out_f32;
    float r2;
    float r2_safe;
    uint32_t end;
    _Atomic uint32_t next;
} pt_query_job;

static void point_nn_worker(void *vctx, uint32_t part)
{
    (void)part;
    pt_query_job *j = (pt_query_job *)vctx;
    for (;;) {
        const uint32_t lo = atomic_fetch_add_explicit(
            &j->next, GEOM_TILE_QUERIES, memory_order_relaxed);
        if (lo >= j->end) {
            break;
        }
        const uint32_t hi = (lo + GEOM_TILE_QUERIES < j->end)
                                ? (lo + GEOM_TILE_QUERIES)
                                : j->end;
        for (uint32_t i = lo; i < hi; i++) {
            float q[3];
            load_prim_point(j->query_kind, j->queries, i, q);
            float d2 = 0.0f;
            uint32_t idx = BM_GEOM_INVALID_IDX;
            query_point_nn(j->bvh, q, &idx, j->out_f32 != NULL ? &d2 : NULL,
                           NULL);
            j->out_u32[i] = idx;
            if (j->out_f32 != NULL) {
                j->out_f32[i] = d2;
            }
        }
    }
}

static void radius_count_worker(void *vctx, uint32_t part)
{
    (void)part;
    pt_query_job *j = (pt_query_job *)vctx;
    for (;;) {
        const uint32_t lo = atomic_fetch_add_explicit(
            &j->next, GEOM_TILE_QUERIES, memory_order_relaxed);
        if (lo >= j->end) {
            break;
        }
        const uint32_t hi = (lo + GEOM_TILE_QUERIES < j->end)
                                ? (lo + GEOM_TILE_QUERIES)
                                : j->end;
        for (uint32_t i = lo; i < hi; i++) {
            float q[3];
            load_prim_point(j->query_kind, j->queries, i, q);
            j->out_u32[i] =
                query_radius_count(j->bvh, q, j->r2, j->r2_safe);
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_geom_point_nn_slice(const bm_cpu_geom_bvh *bvh, uint32_t start,
                           uint32_t count, const void *queries,
                           bm_geom_prim_kind query_kind, uint32_t *best_idx,
                           float *best_dist_sq, uint32_t threads)
{
    if (count == 0u) {
        return BM_OK;
    }
    const uint32_t t = geom_resolve_threads(threads);
    if (t <= 1u || count < GEOM_PAR_QUERY_MIN) {
        for (uint32_t i = start; i < start + count; i++) {
            float q[3];
            load_prim_point(query_kind, queries, i, q);
            float d2 = 0.0f;
            uint32_t idx = BM_GEOM_INVALID_IDX;
            query_point_nn(bvh, q, &idx, best_dist_sq != NULL ? &d2 : NULL,
                           NULL);
            best_idx[i] = idx;
            if (best_dist_sq != NULL) {
                best_dist_sq[i] = d2;
            }
        }
        return BM_OK;
    }
    pt_query_job jb = {
        .bvh = bvh,
        .queries = queries,
        .query_kind = query_kind,
        .out_u32 = best_idx,
        .out_f32 = best_dist_sq,
        .end = start + count,
    };
    atomic_init(&jb.next, start);
    bm_sme_pool_run(point_nn_worker, &jb, t);
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_geom_radius_count_slice(const bm_cpu_geom_bvh *bvh, uint32_t start,
                               uint32_t count, const void *queries,
                               bm_geom_prim_kind query_kind, float radius,
                               uint32_t *counts, uint32_t threads)
{
    if (count == 0u) {
        return BM_OK;
    }
    const double r2d = (double)radius * (double)radius;
    const float r2 = (r2d > (double)FLT_MAX) ? INFINITY : (float)r2d;
    const float r2_safe =
        isfinite(r2) ? (r2 * GEOM_CONTAIN_MARGIN) : (0.5f * FLT_MAX);
    const uint32_t t = geom_resolve_threads(threads);
    if (t <= 1u || count < GEOM_PAR_QUERY_MIN) {
        for (uint32_t i = start; i < start + count; i++) {
            float q[3];
            load_prim_point(query_kind, queries, i, q);
            counts[i] = query_radius_count(bvh, q, r2, r2_safe);
        }
        return BM_OK;
    }
    pt_query_job jb = {
        .bvh = bvh,
        .queries = queries,
        .query_kind = query_kind,
        .out_u32 = counts,
        .out_f32 = NULL,
        .r2 = r2,
        .r2_safe = r2_safe,
        .end = start + count,
    };
    atomic_init(&jb.next, start);
    bm_sme_pool_run(radius_count_worker, &jb, t);
    return BM_OK;
}

bm_status bm_cpu_geom_point_nn(const bm_cpu_geom_bvh *bvh, uint32_t n_queries,
                               const void *queries,
                               bm_geom_prim_kind query_kind, uint32_t *best_idx,
                               float *best_dist_sq,
                               const bm_geom_query_params *params,
                               bm_geom_info *info)
{
    if (bvh == NULL || !geom_is_point_kind(bvh->desc.kind) ||
        n_queries == 0u || queries == NULL || !geom_is_point_kind(query_kind) ||
        best_idx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_geom_query_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    const size_t q_bytes =
        (size_t)n_queries *
        (query_kind == BM_GEOM_PRIM_POINTS_F4 ? 16u : 12u);
    const size_t o_bytes = (size_t)n_queries * sizeof(uint32_t);
    if (geom_ranges_overlap(queries, q_bytes, best_idx, o_bytes) ||
        (best_dist_sq != NULL &&
         (geom_ranges_overlap(queries, q_bytes, best_dist_sq, o_bytes) ||
          geom_ranges_overlap(best_idx, o_bytes, best_dist_sq, o_bytes)))) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    st = bm_cpu_geom_point_nn_slice(bvh, 0u, n_queries, queries, query_kind,
                                    best_idx, best_dist_sq, threads);
    if (st == BM_OK) {
        fill_bvh_info(bvh, info);
    }
    return st;
}

bm_status bm_cpu_geom_radius_count(const bm_cpu_geom_bvh *bvh,
                                   uint32_t n_queries, const void *queries,
                                   bm_geom_prim_kind query_kind, float radius,
                                   uint32_t *counts,
                                   const bm_geom_query_params *params,
                                   bm_geom_info *info)
{
    if (bvh == NULL || !geom_is_point_kind(bvh->desc.kind) ||
        n_queries == 0u || queries == NULL || !geom_is_point_kind(query_kind) ||
        !isfinite(radius) || radius < 0.0f || counts == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_geom_query_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    const size_t q_bytes =
        (size_t)n_queries *
        (query_kind == BM_GEOM_PRIM_POINTS_F4 ? 16u : 12u);
    const size_t o_bytes = (size_t)n_queries * sizeof(uint32_t);
    if (geom_ranges_overlap(queries, q_bytes, counts, o_bytes)) {
        return BM_ERR_ARG;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    st = bm_cpu_geom_radius_count_slice(bvh, 0u, n_queries, queries, query_kind,
                                        radius, counts, threads);
    if (st == BM_OK) {
        fill_bvh_info(bvh, info);
    }
    return st;
}

// ---------------------------------------------------------------------------
// Fused Rigid 3D ICP Registration & Exact Float64 3x3 Kabsch Jacobi SVD
// ---------------------------------------------------------------------------

typedef struct bm_geom_icp_moments_d {
    uint64_t count;
    double sum_dp[3];
    double sum_dq[3];
    double sum_dpdq[9];
    double sum_dp2;
    double sum_dq2;
    int err_nonfinite;
} bm_geom_icp_moments_d;

typedef struct icp_part_moments {
    bm_geom_icp_moments_d m;
    uint64_t pad[8];
} icp_part_moments;

typedef struct icp_accum_job {
    const bm_cpu_geom_bvh *bvh;
    const void *src;
    bm_geom_prim_kind src_kind;
    float R[9];
    float t[3];
    float shift_p[3];
    float shift_q[3];
    float max_d2;
    int use_max_dist;
    uint32_t end;
    _Atomic uint32_t next;
    icp_part_moments *parts;
} icp_accum_job;

static void icp_accum_worker(void *vctx, uint32_t part)
{
    icp_accum_job *j = (icp_accum_job *)vctx;
    bm_geom_icp_moments_d m;
    memset(&m, 0, sizeof m);
    const float *R = j->R;
    const float *t = j->t;
    const float spx = j->shift_p[0], spy = j->shift_p[1], spz = j->shift_p[2];
    const float sqx = j->shift_q[0], sqy = j->shift_q[1], sqz = j->shift_q[2];

    for (;;) {
        const uint32_t lo = atomic_fetch_add_explicit(
            &j->next, GEOM_TILE_QUERIES, memory_order_relaxed);
        if (lo >= j->end) {
            break;
        }
        const uint32_t hi = (lo + GEOM_TILE_QUERIES < j->end)
                                ? (lo + GEOM_TILE_QUERIES)
                                : j->end;
        for (uint32_t i = lo; i < hi; i++) {
            float p[3];
            load_prim_point(j->src_kind, j->src, i, p);
            if (!is_finite3(p)) {
                m.err_nonfinite = 1;
                continue;
            }
            float pt[3];
            pt[0] = R[0] * p[0] + R[1] * p[1] + R[2] * p[2] + t[0];
            pt[1] = R[3] * p[0] + R[4] * p[1] + R[5] * p[2] + t[1];
            pt[2] = R[6] * p[0] + R[7] * p[1] + R[8] * p[2] + t[2];
            uint32_t nn_idx = BM_GEOM_INVALID_IDX;
            float d2 = INFINITY;
            float qn[3] = {0.0f, 0.0f, 0.0f};
            query_point_nn(j->bvh, pt, &nn_idx, &d2, qn);
            if (nn_idx == BM_GEOM_INVALID_IDX) {
                continue;
            }
            if (j->use_max_dist && d2 > j->max_d2) {
                continue;
            }
            const double dpx = (double)p[0] - (double)spx;
            const double dpy = (double)p[1] - (double)spy;
            const double dpz = (double)p[2] - (double)spz;
            const double dqx = (double)qn[0] - (double)sqx;
            const double dqy = (double)qn[1] - (double)sqy;
            const double dqz = (double)qn[2] - (double)sqz;

            m.count++;
            m.sum_dp[0] += dpx;
            m.sum_dp[1] += dpy;
            m.sum_dp[2] += dpz;
            m.sum_dq[0] += dqx;
            m.sum_dq[1] += dqy;
            m.sum_dq[2] += dqz;
            m.sum_dpdq[0] += dpx * dqx;
            m.sum_dpdq[1] += dpx * dqy;
            m.sum_dpdq[2] += dpx * dqz;
            m.sum_dpdq[3] += dpy * dqx;
            m.sum_dpdq[4] += dpy * dqy;
            m.sum_dpdq[5] += dpy * dqz;
            m.sum_dpdq[6] += dpz * dqx;
            m.sum_dpdq[7] += dpz * dqy;
            m.sum_dpdq[8] += dpz * dqz;
            m.sum_dp2 += dpx * dpx + dpy * dpy + dpz * dpz;
            m.sum_dq2 += dqx * dqx + dqy * dqy + dqz * dqz;
        }
    }
    j->parts[part].m = m;
}

__attribute__((visibility("hidden"))) void
bm_cpu_geom_icp_accum_slice(const bm_cpu_geom_bvh *target_bvh, uint32_t start,
                            uint32_t count, const void *src_points,
                            int src_is_f4, const float R[9], const float t[3],
                            const float shift_p[3], const float shift_q[3],
                            float max_dist_sq, int use_max_dist,
                            uint32_t threads, bm_geom_icp_moments_d *out)
{
    memset(out, 0, sizeof *out);
    if (count == 0u) {
        return;
    }
    const bm_geom_prim_kind sk =
        src_is_f4 ? BM_GEOM_PRIM_POINTS_F4 : BM_GEOM_PRIM_POINTS_F3;
    const uint32_t nt = (count >= GEOM_PAR_QUERY_MIN)
                            ? geom_resolve_threads(threads)
                            : 1u;
    icp_part_moments parts[BM_GEOM_MAX_THREADS];
    memset(parts, 0, (size_t)nt * sizeof(icp_part_moments));

    icp_accum_job jb = {
        .bvh = target_bvh,
        .src = src_points,
        .src_kind = sk,
        .max_d2 = max_dist_sq,
        .use_max_dist = use_max_dist,
        .end = start + count,
        .parts = parts,
    };
    memcpy(jb.R, R, 9u * sizeof(float));
    memcpy(jb.t, t, 3u * sizeof(float));
    memcpy(jb.shift_p, shift_p, 3u * sizeof(float));
    memcpy(jb.shift_q, shift_q, 3u * sizeof(float));
    atomic_init(&jb.next, start);

    if (nt > 1u) {
        bm_sme_pool_run(icp_accum_worker, &jb, nt);
    } else {
        icp_accum_worker(&jb, 0u);
    }

    for (uint32_t p = 0u; p < nt; p++) {
        const bm_geom_icp_moments_d *pm = &parts[p].m;
        out->count += pm->count;
        for (int a = 0; a < 3; a++) {
            out->sum_dp[a] += pm->sum_dp[a];
            out->sum_dq[a] += pm->sum_dq[a];
        }
        for (int a = 0; a < 9; a++) {
            out->sum_dpdq[a] += pm->sum_dpdq[a];
        }
        out->sum_dp2 += pm->sum_dp2;
        out->sum_dq2 += pm->sum_dq2;
        out->err_nonfinite |= pm->err_nonfinite;
    }
}

static inline double det3x3_d(const double M[3][3])
{
    return M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) -
           M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
           M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
}

static inline void cross3_d(const double a[3], const double b[3], double c[3])
{
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

// Exact float64 3x3 Kabsch SVD solver via one-sided Jacobi rotations on H =
// sum (p_i - mu_p)(q_i - mu_q)^T, enforcing proper rotation det(R) == +1.
__attribute__((visibility("hidden"))) void
bm_cpu_geom_kabsch_solve(const bm_geom_icp_moments_d *m, const float shift_p[3],
                         const float shift_q[3], float R_out[9], float t_out[3],
                         double *rmse_out)
{
    if (m->count == 0u) {
        if (rmse_out != NULL) {
            *rmse_out = 0.0;
        }
        return;
    }
    const double inv_n = 1.0 / (double)m->count;
    const double mdp[3] = {m->sum_dp[0] * inv_n, m->sum_dp[1] * inv_n,
                           m->sum_dp[2] * inv_n};
    const double mdq[3] = {m->sum_dq[0] * inv_n, m->sum_dq[1] * inv_n,
                           m->sum_dq[2] * inv_n};
    const double mu_p[3] = {(double)shift_p[0] + mdp[0],
                            (double)shift_p[1] + mdp[1],
                            (double)shift_p[2] + mdp[2]};
    const double mu_q[3] = {(double)shift_q[0] + mdq[0],
                            (double)shift_q[1] + mdq[1],
                            (double)shift_q[2] + mdq[2]};

    double H[3][3];
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            H[a][b] = m->sum_dpdq[a * 3 + b] -
                      (double)m->count * mdp[a] * mdq[b];
        }
    }

    // One-sided Jacobi SVD: B = H * V with mutually orthogonal columns.
    double B[3][3], V[3][3];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            B[r][c] = H[r][c];
            V[r][c] = (r == c) ? 1.0 : 0.0;
        }
    }

    static const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sweep = 0; sweep < 40; sweep++) {
        int rotated = 0;
        for (int pi = 0; pi < 3; pi++) {
            const int p = pairs[pi][0];
            const int q = pairs[pi][1];
            const double alpha =
                B[0][p] * B[0][p] + B[1][p] * B[1][p] + B[2][p] * B[2][p];
            const double beta =
                B[0][q] * B[0][q] + B[1][q] * B[1][q] + B[2][q] * B[2][q];
            const double gamma =
                B[0][p] * B[0][q] + B[1][p] * B[1][q] + B[2][p] * B[2][q];
            const double ab = sqrt(alpha * beta);
            if (ab == 0.0 || fabs(gamma) <= 1e-15 * ab) {
                continue;
            }
            rotated = 1;
            const double zeta = (beta - alpha) / (2.0 * gamma);
            const double t =
                copysign(1.0 / (fabs(zeta) + sqrt(1.0 + zeta * zeta)), zeta);
            const double c = 1.0 / sqrt(1.0 + t * t);
            const double s = c * t;
            for (int r = 0; r < 3; r++) {
                const double bp = B[r][p];
                const double bq = B[r][q];
                B[r][p] = c * bp - s * bq;
                B[r][q] = s * bp + c * bq;
                const double vp = V[r][p];
                const double vq = V[r][q];
                V[r][p] = c * vp - s * vq;
                V[r][q] = s * vp + c * vq;
            }
        }
        if (!rotated) {
            break;
        }
    }

    double sv[3];
    int ord[3] = {0, 1, 2};
    for (int c = 0; c < 3; c++) {
        sv[c] = sqrt(B[0][c] * B[0][c] + B[1][c] * B[1][c] + B[2][c] * B[2][c]);
    }
    if (sv[ord[0]] < sv[ord[1]]) {
        int tmp = ord[0];
        ord[0] = ord[1];
        ord[1] = tmp;
    }
    if (sv[ord[1]] < sv[ord[2]]) {
        int tmp = ord[1];
        ord[1] = ord[2];
        ord[2] = tmp;
    }
    if (sv[ord[0]] < sv[ord[1]]) {
        int tmp = ord[0];
        ord[0] = ord[1];
        ord[1] = tmp;
    }

    double Bs[3][3], Vs[3][3], s_sorted[3];
    for (int c = 0; c < 3; c++) {
        const int src = ord[c];
        s_sorted[c] = sv[src];
        for (int r = 0; r < 3; r++) {
            Bs[r][c] = B[r][src];
            Vs[r][c] = V[r][src];
        }
    }

    double Rd[3][3];
    if (s_sorted[0] <= 1e-30) {
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                Rd[r][c] = (r == c) ? 1.0 : 0.0;
            }
        }
    } else {
        double u0[3] = {Bs[0][0] / s_sorted[0], Bs[1][0] / s_sorted[0],
                        Bs[2][0] / s_sorted[0]};
        double u1[3];
        if (s_sorted[1] > 1e-14 * s_sorted[0]) {
            const double d01 = u0[0] * Bs[0][1] + u0[1] * Bs[1][1] +
                               u0[2] * Bs[2][1];
            u1[0] = Bs[0][1] - d01 * u0[0];
            u1[1] = Bs[1][1] - d01 * u0[1];
            u1[2] = Bs[2][1] - d01 * u0[2];
            const double n1 =
                sqrt(u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]);
            u1[0] /= n1;
            u1[1] /= n1;
            u1[2] /= n1;
        } else {
            double e[3] = {0.0, 0.0, 0.0};
            if (fabs(u0[0]) <= fabs(u0[1]) && fabs(u0[0]) <= fabs(u0[2])) {
                e[0] = 1.0;
            } else if (fabs(u0[1]) <= fabs(u0[2])) {
                e[1] = 1.0;
            } else {
                e[2] = 1.0;
            }
            cross3_d(u0, e, u1);
            const double n1 =
                sqrt(u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]);
            u1[0] /= n1;
            u1[1] /= n1;
            u1[2] /= n1;
        }
        double u2[3];
        cross3_d(u0, u1, u2);
        if (s_sorted[2] > 1e-14 * s_sorted[0]) {
            const double d2 =
                u2[0] * Bs[0][2] + u2[1] * Bs[1][2] + u2[2] * Bs[2][2];
            if (d2 < 0.0) {
                u2[0] = -u2[0];
                u2[1] = -u2[1];
                u2[2] = -u2[2];
            }
        }
        double U[3][3] = {
            {u0[0], u1[0], u2[0]},
            {u0[1], u1[1], u2[1]},
            {u0[2], u1[2], u2[2]},
        };
        const double det_vu = det3x3_d(Vs) * det3x3_d(U);
        const double s2_sign = (det_vu < 0.0) ? -1.0 : 1.0;

        // R = Vs * diag(1, 1, s2_sign) * U^T
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                Rd[r][c] = Vs[r][0] * U[c][0] + Vs[r][1] * U[c][1] +
                           s2_sign * Vs[r][2] * U[c][2];
            }
        }
    }

    double td[3];
    for (int r = 0; r < 3; r++) {
        td[r] = mu_q[r] - (Rd[r][0] * mu_p[0] + Rd[r][1] * mu_p[1] +
                           Rd[r][2] * mu_p[2]);
        for (int c = 0; c < 3; c++) {
            R_out[r * 3 + c] = (float)Rd[r][c];
        }
        t_out[r] = (float)td[r];
    }

    if (rmse_out != NULL) {
        const double ss_p =
            m->sum_dp2 - (double)m->count * (mdp[0] * mdp[0] + mdp[1] * mdp[1] +
                                             mdp[2] * mdp[2]);
        const double ss_q =
            m->sum_dq2 - (double)m->count * (mdq[0] * mdq[0] + mdq[1] * mdq[1] +
                                             mdq[2] * mdq[2]);
        double tr_rh = 0.0;
        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) {
                tr_rh += Rd[a][b] * H[b][a];
            }
        }
        const double err2 = ss_p + ss_q - 2.0 * tr_rh;
        *rmse_out = sqrt((err2 > 0.0 ? err2 : 0.0) * inv_n);
    }
}

static bm_status cpu_icp_run(const bm_cpu_geom_bvh *target_bvh, uint32_t n_src,
                             const void *src_points, const float *r_init,
                             const float *t_init,
                             const bm_geom_icp_params *params,
                             uint32_t default_iters, bm_geom_icp_info *out)
{
    if (target_bvh == NULL || !geom_is_point_kind(target_bvh->desc.kind) ||
        n_src == 0u || src_points == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_geom_icp_params_check(params);
    if (st != BM_OK) {
        return st;
    }

    const uint32_t max_iters =
        (params != NULL && params->max_iters != 0u) ? params->max_iters
                                                    : default_iters;
    const float max_dist = (params != NULL) ? params->max_dist : 0.0f;
    const int use_max_dist = (max_dist > 0.0f) ? 1 : 0;
    const double md2 = (double)max_dist * (double)max_dist;
    const float max_d2 = (md2 > (double)FLT_MAX) ? INFINITY : (float)md2;
    const double tol =
        (params != NULL && params->tol > 0.0) ? params->tol : 1e-6;
    const uint32_t threads = (params != NULL) ? params->threads : 0u;
    const uint32_t flags = (params != NULL) ? params->flags : 0u;
    const int fixed_iters = (flags & BM_GEOM_ICP_FIXED_ITERS) != 0u;
    const int src_is_f4 = (flags & BM_GEOM_ICP_SRC_F4) != 0u;

    float R[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    float t[3] = {0.0f, 0.0f, 0.0f};
    if (r_init != NULL) {
        for (int i = 0; i < 9; i++) {
            if (!isfinite(r_init[i])) {
                return BM_ERR_NONFINITE;
            }
            R[i] = r_init[i];
        }
    }
    if (t_init != NULL) {
        for (int i = 0; i < 3; i++) {
            if (!isfinite(t_init[i])) {
                return BM_ERR_NONFINITE;
            }
            t[i] = t_init[i];
        }
    }

    float shift_p[3];
    load_prim_point(src_is_f4 ? BM_GEOM_PRIM_POINTS_F4 : BM_GEOM_PRIM_POINTS_F3,
                    src_points, 0u, shift_p);
    if (!is_finite3(shift_p)) {
        return BM_ERR_NONFINITE;
    }
    const float shift_q[3] = {
        0.5f * (target_bvh->root_aabb.bmin[0] + target_bvh->root_aabb.bmax[0]),
        0.5f * (target_bvh->root_aabb.bmin[1] + target_bvh->root_aabb.bmax[1]),
        0.5f * (target_bvh->root_aabb.bmin[2] + target_bvh->root_aabb.bmax[2]),
    };

    double prev_rmse = INFINITY;
    double rmse = 0.0;
    uint32_t inliers = 0u;
    uint32_t iters_done = 0u;
    int converged = 0;

    for (uint32_t it = 0u; it < max_iters; it++) {
        bm_geom_icp_moments_d m;
        bm_cpu_geom_icp_accum_slice(target_bvh, 0u, n_src, src_points,
                                    src_is_f4, R, t, shift_p, shift_q, max_d2,
                                    use_max_dist, threads, &m);
        if (m.err_nonfinite) {
            return BM_ERR_NONFINITE;
        }
        iters_done = it + 1u;
        inliers = (uint32_t)m.count;
        if (m.count == 0u) {
            rmse = 0.0;
            converged = 0;
            break;
        }
        float R_next[9], t_next[3];
        bm_cpu_geom_kabsch_solve(&m, shift_p, shift_q, R_next, t_next, &rmse);

        double max_delta = 0.0;
        for (int i = 0; i < 9; i++) {
            const double d = fabs((double)R_next[i] - (double)R[i]);
            if (d > max_delta) {
                max_delta = d;
            }
        }
        for (int i = 0; i < 3; i++) {
            const double d = fabs((double)t_next[i] - (double)t[i]);
            if (d > max_delta) {
                max_delta = d;
            }
        }
        memcpy(R, R_next, sizeof R);
        memcpy(t, t_next, sizeof t);

        if (!fixed_iters && it > 0u &&
            (fabs(prev_rmse - rmse) <= tol && max_delta <= tol)) {
            converged = 1;
            break;
        }
        prev_rmse = rmse;
    }

    memset(out, 0, sizeof *out);
    memcpy(out->R, R, sizeof R);
    memcpy(out->t, t, sizeof t);
    out->rmse = rmse;
    out->inliers = inliers;
    out->iters = iters_done;
    out->converged = converged;
    out->gpu_ns = 0.0;
    return BM_OK;
}

bm_status bm_cpu_geom_icp_step(const bm_cpu_geom_bvh *target_bvh,
                               uint32_t n_src, const void *src_points,
                               const float *r_init, const float *t_init,
                               const bm_geom_icp_params *params,
                               bm_geom_icp_info *out)
{
    bm_geom_icp_params p;
    if (params != NULL) {
        bm_status st = bm_geom_icp_params_check(params);
        if (st != BM_OK) {
            return st;
        }
        p = *params;
    } else {
        memset(&p, 0, sizeof p);
    }
    p.max_iters = 1u;
    p.flags |= BM_GEOM_ICP_FIXED_ITERS;
    return cpu_icp_run(target_bvh, n_src, src_points, r_init, t_init, &p, 1u,
                       out);
}

bm_status bm_cpu_geom_icp_fit(const bm_cpu_geom_bvh *target_bvh, uint32_t n_src,
                              const void *src_points, const float *r_init,
                              const float *t_init,
                              const bm_geom_icp_params *params,
                              bm_geom_icp_info *out)
{
    return cpu_icp_run(target_bvh, n_src, src_points, r_init, t_init, params,
                       10u, out);
}
