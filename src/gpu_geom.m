// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <baremetal/geom.h>
#include <baremetal/timing.h>

typedef struct bm_geom_icp_moments_d {
    uint64_t count;
    double sum_dp[3];
    double sum_dq[3];
    double sum_dpdq[9];
    double sum_dp2;
    double sum_dq2;
    int err_nonfinite;
} bm_geom_icp_moments_d;

// Hidden CPU slice and Kabsch entry points defined in src/cpu_geom.c.
__attribute__((visibility("hidden"))) void
bm_cpu_geom_bvh_get_root_aabb(const bm_cpu_geom_bvh *bvh, bm_geom_aabb *out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_geom_raycast_slice(const bm_cpu_geom_bvh *bvh, uint32_t start,
                          uint32_t count, const bm_geom_ray *rays,
                          bm_geom_hit *hits, uint32_t flags, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_geom_anyhit_slice(const bm_cpu_geom_bvh *bvh, uint32_t start,
                         uint32_t count, const bm_geom_ray *rays,
                         uint32_t *hit_mask, uint32_t flags, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_geom_point_nn_slice(const bm_cpu_geom_bvh *bvh, uint32_t start,
                           uint32_t count, const void *queries,
                           bm_geom_prim_kind query_kind, uint32_t *best_idx,
                           float *best_dist_sq, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_geom_radius_count_slice(const bm_cpu_geom_bvh *bvh, uint32_t start,
                               uint32_t count, const void *queries,
                               bm_geom_prim_kind query_kind, float radius,
                               uint32_t *counts, uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_geom_icp_accum_slice(const bm_cpu_geom_bvh *target_bvh, uint32_t start,
                            uint32_t count, const void *src_points,
                            int src_is_f4, const float R[9], const float t[3],
                            const float shift_p[3], const float shift_q[3],
                            float max_dist_sq, int use_max_dist,
                            uint32_t threads, bm_geom_icp_moments_d *out);

__attribute__((visibility("hidden"))) void
bm_cpu_geom_kabsch_solve(const bm_geom_icp_moments_d *m, const float shift_p[3],
                         const float shift_q[3], float R_out[9], float t_out[3],
                         double *rmse_out);

#define GEOM_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define GEOM_HETERO_RATE_WEIGHT 0.5
#define GEOM_HETERO_SNAP_RATIO 1.35
#define GEOM_HETERO_OVERHEAD_CAP_NS 2000000ull
#define GEOM_HETERO_HYSTERESIS 0.015
#define GEOM_HETERO_MIN_FRAC 0.15
#define GEOM_HETERO_MAX_FRAC 0.96
#define GEOM_HETERO_CAL_CALLS 4u
#define GEOM_SORT_TILE 4096u
#define GEOM_BOUNDS_MAX_TG 160u
#define GEOM_ICP_MAX_TG 640u
#define GEOM_DEFAULT_TRI_LEAF 2u
#define GEOM_DEFAULT_PT_LEAF 4u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int is_tri_kind(bm_geom_prim_kind k)
{
    return k == BM_GEOM_PRIM_TRIS || k == BM_GEOM_PRIM_INDEXED_TRIS;
}

static inline int is_point_kind(bm_geom_prim_kind k)
{
    return k == BM_GEOM_PRIM_POINTS_F3 || k == BM_GEOM_PRIM_POINTS_F4;
}

static inline int is_buf_private(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_buf_range(id<MTLBuffer> buf, id<MTLDevice> dev,
                                  size_t off, size_t need, size_t align)
{
    if (buf == nil || buf.device != dev || (off % align) != 0u) {
        return 0;
    }
    if (off > buf.length || need > buf.length - off) {
        return 0;
    }
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) {
        return 0;
    }
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

static inline uint64_t host_uptime_ns(void)
{
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static inline uint32_t clamp_tg(id<MTLComputePipelineState> pso, uint32_t want)
{
    const uint32_t lim = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    uint32_t tg = want < lim ? want : lim;
    return tg < 1u ? 1u : tg;
}

static inline uint32_t align_tg_simd(id<MTLComputePipelineState> pso,
                                     uint32_t want)
{
    uint32_t tg = clamp_tg(pso, want);
    if (tg >= 32u) {
        tg &= ~31u;
    }
    return tg < 1u ? 1u : tg;
}

static uint64_t hash_u64(uint64_t h, uint64_t v)
{
    return (h * 1315423911ull) ^ v;
}

// Minimum element step so GPU [0, split) and CPU [split, total) land on
// strictly disjoint 128-byte Apple Silicon cache lines in MTLStorageModeShared.
static inline uint64_t cacheline_step_u64(uint64_t row_bytes)
{
    uint64_t r = row_bytes & 127ull;
    if (r == 0ull) {
        return 1ull;
    }
    uint64_t a = r;
    uint64_t b = 128ull;
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return 128ull / a;
}

static inline uint32_t hetero_aligned_split(uint32_t total, uint64_t align,
                                            double frac)
{
    if (align == 0ull) {
        align = 1ull;
    }
    if ((uint64_t)total < 2ull * align) {
        return 0u;
    }
    const uint64_t max_gpu = (((uint64_t)total - align) / align) * align;
    if (max_gpu < align) {
        return 0u;
    }
    double raw = floor((double)total * frac + 0.5);
    if (raw < (double)align) {
        raw = (double)align;
    }
    uint64_t g = (uint64_t)raw;
    g = ((g + align / 2ull) / align) * align;
    if (g < align) {
        g = align;
    }
    if (g > max_gpu) {
        g = max_gpu;
    }
    return (uint32_t)g;
}

// ---------------------------------------------------------------------------
// Shared Host / Metal MSL Parameter & Data Layouts
// ---------------------------------------------------------------------------

typedef struct gpu_bvh_build_p {
    uint32_t n_prims;
    uint32_t n_verts;
    uint32_t vstride;
    uint32_t kind;
    uint32_t leaf_size;
    uint32_t ntg_bounds;
    uint32_t num_tiles;
    uint32_t pad0;
} gpu_bvh_build_p;

typedef struct gpu_sort_p {
    uint32_t n;
    uint32_t num_tiles;
    uint32_t tiles_per_chunk;
    uint32_t num_chunks;
    uint32_t shift;
    uint32_t gen_idx;
    uint32_t pad0;
    uint32_t pad1;
} gpu_sort_p;

typedef struct gpu_scene_meta {
    float cmin[4];
    float cmax[4];
    float scale[4];
    float root_min[4];
    float root_max[4];
    uint32_t err_range;
    uint32_t err_nonfinite;
    uint32_t pad[2];
} gpu_scene_meta;

typedef struct gpu_ray_p {
    uint32_t n_prims;
    uint32_t leaf_size;
    uint32_t r_start;
    uint32_t r_count;
    uint32_t cull_backface;
    uint32_t pad[3];
} gpu_ray_p;

typedef struct gpu_pt_query_p {
    uint32_t n_prims;
    uint32_t leaf_size;
    uint32_t q_start;
    uint32_t q_count;
    uint32_t query_is_f4;
    uint32_t has_dist;
    float r2;
    float r2_safe;
} gpu_pt_query_p;

typedef struct gpu_icp_p {
    uint32_t n_prims;
    uint32_t leaf_size;
    uint32_t q_start;
    uint32_t q_count;
    uint32_t src_is_f4;
    uint32_t use_max_dist;
    uint32_t ntg;
    float max_d2;
    float R[12]; // rows stored as 3x float4 (xyz used)
    float t[4];
    float shift_p[4];
    float shift_q[4];
} gpu_icp_p;

// 18 compensated float2 sums + uint count + padding = 160 bytes per TG.
typedef struct gpu_icp_part_m {
    uint32_t count;
    uint32_t err_nonfinite;
    uint32_t pad[2];
    float sum_dp[6];   // 3x float2
    float sum_dq[6];   // 3x float2
    float sum_dpdq[18]; // 9x float2
    float sum_dp2[2];  // float2
    float sum_dq2[2];  // float2
    float pad2[2];
} gpu_icp_part_m;

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part A:
// Parallel Karras 2012 LBVH Build, 4-Pass 8-Bit LSD Radix Sort, & Atomic Refit
// ---------------------------------------------------------------------------

static NSString *const kGeomMslPartA = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "constant uint kLeafFlag = 0x80000000u;\n"
    "constant uint kLeafStartMask = 0x03FFFFFFu;\n"
    "constant uint kLeafCntShift = 26u;\n"
    "constant uint kLeafCntMask = 0x1Fu;\n"
    "constant uint kInvalidIdx = 0xFFFFFFFFu;\n"
    "constant uint kSortTile = 4096u;\n"
    "\n"
    "struct BuildParams {\n"
    "    uint n_prims;\n"
    "    uint n_verts;\n"
    "    uint vstride;\n"
    "    uint kind;\n"
    "    uint leaf_size;\n"
    "    uint ntg_bounds;\n"
    "    uint num_tiles;\n"
    "    uint pad0;\n"
    "};\n"
    "\n"
    "struct SortParams {\n"
    "    uint n;\n"
    "    uint num_tiles;\n"
    "    uint tiles_per_chunk;\n"
    "    uint num_chunks;\n"
    "    uint shift;\n"
    "    uint gen_idx;\n"
    "    uint pad0;\n"
    "    uint pad1;\n"
    "};\n"
    "\n"
    "struct SceneMeta {\n"
    "    float4 cmin;\n"
    "    float4 cmax;\n"
    "    float4 scale;\n"
    "    float4 root_min;\n"
    "    float4 root_max;\n"
    "    uint err_range;\n"
    "    uint err_nonfinite;\n"
    "    uint pad0;\n"
    "    uint pad1;\n"
    "};\n"
    "\n"
    "struct BvhNode64 {\n"
    "    float lmin_x, lmin_y, lmin_z; uint left;\n"
    "    float lmax_x, lmax_y, lmax_z; uint right;\n"
    "    float rmin_x, rmin_y, rmin_z; uint parent;\n"
    "    float rmax_x, rmax_y, rmax_z; uint sub_cnt;\n"
    "};\n"
    "\n"
    "struct Tri48 {\n"
    "    float4 v0_idx;\n"
    "    float4 e1_pad;\n"
    "    float4 e2_pad;\n"
    "};\n"
    "\n"
    "struct Ray32 {\n"
    "    float ox, oy, oz, t_min;\n"
    "    float dx, dy, dz, t_max;\n"
    "};\n"
    "\n"
    "struct Hit16 {\n"
    "    float t;\n"
    "    float u;\n"
    "    float v;\n"
    "    uint tri_idx;\n"
    "};\n"
    "\n"
    "static inline float pad_up_2ulp(float x) {\n"
    "    if (!isfinite(x)) return x;\n"
    "    if (x == 0.0f) return 0x1.0p-125f;\n"
    "    uint u = as_type<uint>(x);\n"
    "    if ((u & 0x80000000u) == 0u) {\n"
    "        if (u < 0x00800000u) return 0x1.0p-125f;\n"
    "        u = (u <= 0x7F7FFFFDu) ? (u + 2u) : 0x7F7FFFFFu;\n"
    "    } else {\n"
    "        uint mag = u & 0x7FFFFFFFu;\n"
    "        if (mag <= 0x00800002u) return 0x1.0p-125f;\n"
    "        u = 0x80000000u | (mag - 2u);\n"
    "    }\n"
    "    return as_type<float>(u);\n"
    "}\n"
    "\n"
    "static inline float pad_down_2ulp(float x) {\n"
    "    return -pad_up_2ulp(-x);\n"
    "}\n"
    "\n"
    "static inline uint expand_bits_10(uint v) {\n"
    "    v = (v * 0x00010001u) & 0xFF0000FFu;\n"
    "    v = (v * 0x00000101u) & 0x0F00F00Fu;\n"
    "    v = (v * 0x00000011u) & 0xC30C30C3u;\n"
    "    v = (v * 0x00000005u) & 0x49249249u;\n"
    "    return v;\n"
    "}\n"
    "\n"
    "static inline uint morton30(float3 c, float3 cmin, float3 scale) {\n"
    "    float3 q = clamp((c - cmin) * scale, float3(0.0f), float3(1023.0f));\n"
    "    return (expand_bits_10(uint(q.x)) << 2) |\n"
    "           (expand_bits_10(uint(q.y)) << 1) |\n"
    "           expand_bits_10(uint(q.z));\n"
    "}\n"
    "\n"
    "static inline bool load_tri_gpu(uint kind, uint vstride, uint n_verts,\n"
    "                                const device float *geom,\n"
    "                                const device uint *indices, uint idx,\n"
    "                                thread float3 &v0, thread float3 &v1,\n"
    "                                thread float3 &v2) {\n"
    "    if (kind == 0u) {\n"
    "        ulong base = (ulong)idx * 9ul;\n"
    "        v0 = float3(geom[base + 0ul], geom[base + 1ul], geom[base + 2ul]);\n"
    "        v1 = float3(geom[base + 3ul], geom[base + 4ul], geom[base + 5ul]);\n"
    "        v2 = float3(geom[base + 6ul], geom[base + 7ul], geom[base + 8ul]);\n"
    "        return true;\n"
    "    }\n"
    "    ulong ib = (ulong)idx * 3ul;\n"
    "    uint i0 = indices[ib + 0ul];\n"
    "    uint i1 = indices[ib + 1ul];\n"
    "    uint i2 = indices[ib + 2ul];\n"
    "    if (i0 >= n_verts || i1 >= n_verts || i2 >= n_verts) return false;\n"
    "    ulong p0 = (ulong)i0 * vstride;\n"
    "    ulong p1 = (ulong)i1 * vstride;\n"
    "    ulong p2 = (ulong)i2 * vstride;\n"
    "    v0 = float3(geom[p0 + 0ul], geom[p0 + 1ul], geom[p0 + 2ul]);\n"
    "    v1 = float3(geom[p1 + 0ul], geom[p1 + 1ul], geom[p1 + 2ul]);\n"
    "    v2 = float3(geom[p2 + 0ul], geom[p2 + 1ul], geom[p2 + 2ul]);\n"
    "    return true;\n"
    "}\n"
    "\n"
    "static inline float3 load_pt_gpu(uint kind, const device float *geom, uint idx) {\n"
    "    if (kind == 2u) {\n"
    "        ulong b = (ulong)idx * 3ul;\n"
    "        return float3(geom[b + 0ul], geom[b + 1ul], geom[b + 2ul]);\n"
    "    }\n"
    "    const device float4 *g4 = reinterpret_cast<const device float4 *>(geom);\n"
    "    return g4[idx].xyz;\n"
    "}\n"
    "\n"
    "static inline bool finite3(float3 v) {\n"
    "    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);\n"
    "}\n"
    "\n"
    "kernel void bvh_bounds_part(\n"
    "    const device float *geom [[buffer(0)]],\n"
    "    const device uint *indices [[buffer(1)]],\n"
    "    device float4 *part_min [[buffer(2)]],\n"
    "    device float4 *part_max [[buffer(3)]],\n"
    "    device uint *part_err [[buffer(4)]],\n"
    "    constant BuildParams &P [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float3 smin[8];\n"
    "    threadgroup float3 smax[8];\n"
    "    threadgroup uint serr[8];\n"
    "    if (lid < 8u) { smin[lid] = float3(FLT_MAX); smax[lid] = float3(-FLT_MAX); serr[lid] = 0u; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint r0 = uint(((ulong)tgid * P.n_prims) / P.ntg_bounds);\n"
    "    uint r1 = uint(((ulong)(tgid + 1u) * P.n_prims) / P.ntg_bounds);\n"
    "    float3 mn = float3(FLT_MAX);\n"
    "    float3 mx = float3(-FLT_MAX);\n"
    "    uint err = 0u;\n"
    "    if (P.kind <= 1u) {\n"
    "        for (uint i = r0 + lid; i < r1; i += 256u) {\n"
    "            float3 v0, v1, v2;\n"
    "            if (!load_tri_gpu(P.kind, P.vstride, P.n_verts, geom, indices, i, v0, v1, v2)) {\n"
    "                err |= 1u;\n"
    "                break;\n"
    "            }\n"
    "            if (!finite3(v0) || !finite3(v1) || !finite3(v2)) {\n"
    "                err |= 2u;\n"
    "                break;\n"
    "            }\n"
    "            float3 tmn = min(v0, min(v1, v2));\n"
    "            float3 tmx = max(v0, max(v1, v2));\n"
    "            float3 c = 0.5f * (tmn + tmx);\n"
    "            mn = min(mn, c);\n"
    "            mx = max(mx, c);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = r0 + lid; i < r1; i += 256u) {\n"
    "            float3 p = load_pt_gpu(P.kind, geom, i);\n"
    "            if (!finite3(p)) {\n"
    "                err |= 2u;\n"
    "                break;\n"
    "            }\n"
    "            mn = min(mn, p);\n"
    "            mx = max(mx, p);\n"
    "        }\n"
    "    }\n"
    "    mn = float3(simd_min(mn.x), simd_min(mn.y), simd_min(mn.z));\n"
    "    mx = float3(simd_max(mx.x), simd_max(mx.y), simd_max(mx.z));\n"
    "    err = simd_or(err);\n"
    "    if (sgl == 0u) {\n"
    "        smin[sg] = mn; smax[sg] = mx; serr[sg] = err;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        float3 fmn = smin[0], fmx = smax[0];\n"
    "        uint ferr = serr[0];\n"
    "        for (uint u = 1u; u < 8u; u++) {\n"
    "            fmn = min(fmn, smin[u]);\n"
    "            fmx = max(fmx, smax[u]);\n"
    "            ferr |= serr[u];\n"
    "        }\n"
    "        part_min[tgid] = float4(fmn, 0.0f);\n"
    "        part_max[tgid] = float4(fmx, 0.0f);\n"
    "        part_err[tgid] = ferr;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void bvh_bounds_fin(\n"
    "    const device float4 *part_min [[buffer(0)]],\n"
    "    const device float4 *part_max [[buffer(1)]],\n"
    "    const device uint *part_err [[buffer(2)]],\n"
    "    device SceneMeta *meta [[buffer(3)]],\n"
    "    constant BuildParams &P [[buffer(4)]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    if (lid != 0u) return;\n"
    "    float3 mn = float3(FLT_MAX);\n"
    "    float3 mx = float3(-FLT_MAX);\n"
    "    uint err = 0u;\n"
    "    for (uint i = 0u; i < P.ntg_bounds; i++) {\n"
    "        mn = min(mn, part_min[i].xyz);\n"
    "        mx = max(mx, part_max[i].xyz);\n"
    "        err |= part_err[i];\n"
    "    }\n"
    "    float3 ext = mx - mn;\n"
    "    float3 sc = float3(\n"
    "        (ext.x > 0.0f && isfinite(ext.x)) ? (1023.0f / ext.x) : 0.0f,\n"
    "        (ext.y > 0.0f && isfinite(ext.y)) ? (1023.0f / ext.y) : 0.0f,\n"
    "        (ext.z > 0.0f && isfinite(ext.z)) ? (1023.0f / ext.z) : 0.0f);\n"
    "    meta->cmin = float4(mn, 0.0f);\n"
    "    meta->cmax = float4(mx, 0.0f);\n"
    "    meta->scale = float4(sc, 0.0f);\n"
    "    meta->err_range = (err & 1u);\n"
    "    meta->err_nonfinite = (err >> 1) & 1u;\n"
    "}\n"
    "\n"
    "// Fused Morton-code generation + Pass-0 8-bit tile-major histogram.\n"
    "kernel void bvh_morton_hist0(\n"
    "    const device float *geom [[buffer(0)]],\n"
    "    const device uint *indices [[buffer(1)]],\n"
    "    const device SceneMeta *meta [[buffer(2)]],\n"
    "    device uint *morton_out [[buffer(3)]],\n"
    "    device uint *th [[buffer(4)]],\n"
    "    constant BuildParams &P [[buffer(5)]],\n"
    "    uint tid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    threadgroup atomic_uint h[512];\n"
    "    atomic_store_explicit(&h[lid], 0u, memory_order_relaxed);\n"
    "    atomic_store_explicit(&h[256u + lid], 0u, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint bank = (lid & 1u) * 256u;\n"
    "    float3 cmin = meta->cmin.xyz;\n"
    "    float3 scale = meta->scale.xyz;\n"
    "    uint base = tid * kSortTile;\n"
    "    uint end = min(base + kSortTile, P.n_prims);\n"
    "    if (P.kind <= 1u) {\n"
    "        for (uint i = base + lid; i < end; i += 256u) {\n"
    "            float3 v0, v1, v2;\n"
    "            bool ok = load_tri_gpu(P.kind, P.vstride, P.n_verts, geom, indices, i, v0, v1, v2);\n"
    "            float3 c = ok ? (0.5f * (min(v0, min(v1, v2)) + max(v0, max(v1, v2)))) : cmin;\n"
    "            uint m = morton30(c, cmin, scale);\n"
    "            morton_out[i] = m;\n"
    "            atomic_fetch_add_explicit(&h[bank + (m & 0xFFu)], 1u, memory_order_relaxed);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = base + lid; i < end; i += 256u) {\n"
    "            float3 p = load_pt_gpu(P.kind, geom, i);\n"
    "            uint m = morton30(p, cmin, scale);\n"
    "            morton_out[i] = m;\n"
    "            atomic_fetch_add_explicit(&h[bank + (m & 0xFFu)], 1u, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    th[tid * 256u + lid] =\n"
    "        atomic_load_explicit(&h[lid], memory_order_relaxed) +\n"
    "        atomic_load_explicit(&h[256u + lid], memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void geom_sort_hist_4k(\n"
    "    const device uint *in_k [[buffer(0)]],\n"
    "    device uint *th [[buffer(1)]],\n"
    "    constant SortParams &p [[buffer(2)]],\n"
    "    uint tid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    threadgroup atomic_uint h[512];\n"
    "    atomic_store_explicit(&h[lid], 0u, memory_order_relaxed);\n"
    "    atomic_store_explicit(&h[256u + lid], 0u, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint bank = (lid & 1u) * 256u;\n"
    "    uint base = tid * kSortTile;\n"
    "    uint end = min(base + kSortTile, p.n);\n"
    "    if (end - base == kSortTile) {\n"
    "        const device uint4 *in4 = reinterpret_cast<const device uint4 *>(in_k + base);\n"
    "        for (uint v = 0u; v < 4u; v++) {\n"
    "            uint4 k = in4[v * 256u + lid];\n"
    "            atomic_fetch_add_explicit(&h[bank + ((k.x >> p.shift) & 0xFFu)], 1u, memory_order_relaxed);\n"
    "            atomic_fetch_add_explicit(&h[bank + ((k.y >> p.shift) & 0xFFu)], 1u, memory_order_relaxed);\n"
    "            atomic_fetch_add_explicit(&h[bank + ((k.z >> p.shift) & 0xFFu)], 1u, memory_order_relaxed);\n"
    "            atomic_fetch_add_explicit(&h[bank + ((k.w >> p.shift) & 0xFFu)], 1u, memory_order_relaxed);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = base + lid; i < end; i += 256u) {\n"
    "            uint k = in_k[i];\n"
    "            atomic_fetch_add_explicit(&h[bank + ((k >> p.shift) & 0xFFu)], 1u, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    th[tid * 256u + lid] =\n"
    "        atomic_load_explicit(&h[lid], memory_order_relaxed) +\n"
    "        atomic_load_explicit(&h[256u + lid], memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void geom_sort_scan_chunks(\n"
    "    device uint *th [[buffer(0)]],\n"
    "    device uint *cs [[buffer(1)]],\n"
    "    constant SortParams &p [[buffer(2)]],\n"
    "    uint ch [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    uint t0 = ch * p.tiles_per_chunk;\n"
    "    uint t1 = min(t0 + p.tiles_per_chunk, p.num_tiles);\n"
    "    uint run = 0u;\n"
    "    for (uint t = t0; t < t1; t++) {\n"
    "        uint idx = t * 256u + lid;\n"
    "        uint c = th[idx];\n"
    "        th[idx] = run;\n"
    "        run += c;\n"
    "    }\n"
    "    cs[ch * 256u + lid] = run;\n"
    "}\n"
    "\n"
    "kernel void geom_sort_scan_global(\n"
    "    device uint *cs [[buffer(0)]],\n"
    "    constant SortParams &p [[buffer(1)]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    threadgroup uint st[8];\n"
    "    uint sum = 0u;\n"
    "    for (uint ch = 0u; ch < p.num_chunks; ch++) {\n"
    "        uint idx = ch * 256u + lid;\n"
    "        uint c = cs[idx];\n"
    "        cs[idx] = sum;\n"
    "        sum += c;\n"
    "    }\n"
    "    uint sg = lid >> 5, ln = lid & 31u;\n"
    "    uint sg_pre = simd_prefix_exclusive_sum(sum);\n"
    "    if (ln == 31u) st[sg] = sg_pre + sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        uint x = (ln < 8u) ? st[ln] : 0u;\n"
    "        uint xp = simd_prefix_exclusive_sum(x);\n"
    "        if (ln < 8u) st[ln] = xp;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint doff = st[sg] + sg_pre;\n"
    "    for (uint ch = 0u; ch < p.num_chunks; ch++) {\n"
    "        cs[ch * 256u + lid] += doff;\n"
    "    }\n"
    "}\n"
    "\n"
    "#define GEOM_BALLOT_KV(GIDX, KO, VO, RO) do { \\\n"
    "    bool valid = ((GIDX) < p.n); \\\n"
    "    uint kv = valid ? in_k[(GIDX)] : 0u; \\\n"
    "    uint vv = valid ? (p.gen_idx != 0u ? (GIDX) : in_v[(GIDX)]) : 0u; \\\n"
    "    KO = kv; VO = vv; \\\n"
    "    uint dig = (kv >> p.shift) & 0xFFu; \\\n"
    "    uint eq = uint((simd_vote::vote_t)simd_ballot(valid)); \\\n"
    "    for (uint b = 0u; b < 8u; b++) { \\\n"
    "        uint bit = (dig >> b) & 1u; \\\n"
    "        uint bal = uint((simd_vote::vote_t)simd_ballot(bit != 0u)); \\\n"
    "        eq &= (bit ? bal : ~bal); \\\n"
    "    } \\\n"
    "    uint pre = popcount(eq & lt_mask); \\\n"
    "    ushort bc = valid ? sg_hist[sg * 256u + dig] : 0; \\\n"
    "    RO = bc + (ushort)pre; \\\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "    if (valid && pre == 0u) sg_hist[sg * 256u + dig] = bc + (ushort)popcount(eq); \\\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "} while (0)\n"
    "\n"
    "// 256-thread 2x2048 sub-tiled 4096-key local-sort + coalesced KV scatter.\n"
    "kernel void geom_sort_scatter_4k_kv(\n"
    "    const device uint *in_k [[buffer(0)]],\n"
    "    const device uint *in_v [[buffer(1)]],\n"
    "    device uint *out_k [[buffer(2)]],\n"
    "    device uint *out_v [[buffer(3)]],\n"
    "    const device uint *th [[buffer(4)]],\n"
    "    const device uint *cs [[buffer(5)]],\n"
    "    constant SortParams &p [[buffer(6)]],\n"
    "    uint tid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    threadgroup ushort sg_hist[8u * 256u];\n"
    "    threadgroup ushort bin_off[256u];\n"
    "    threadgroup uint g_off[256u];\n"
    "    threadgroup uint base_off[256u];\n"
    "    threadgroup uint smem_k[2048u];\n"
    "    threadgroup uint smem_v[2048u];\n"
    "    threadgroup uint st[8];\n"
    "    uint ch = tid / p.tiles_per_chunk;\n"
    "    g_off[lid] = cs[ch * 256u + lid] + th[tid * 256u + lid];\n"
    "    uint sg = lid >> 5, ln = lid & 31u;\n"
    "    uint lt_mask = (1u << ln) - 1u;\n"
    "    uint tile_base = tid * kSortTile;\n"
    "    for (uint sub = 0u; sub < 2u; sub++) {\n"
    "        uint sub_base = tile_base + sub * 2048u;\n"
    "        if (sub_base >= p.n) break;\n"
    "        for (uint i = 0u; i < 8u; i++) sg_hist[i * 256u + lid] = 0;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint sg_base = sub_base + sg * 256u;\n"
    "        uint k0, k1, k2, k3, k4, k5, k6, k7;\n"
    "        uint v0, v1, v2, v3, v4, v5, v6, v7;\n"
    "        ushort r0, r1, r2, r3, r4, r5, r6, r7;\n"
    "        GEOM_BALLOT_KV(sg_base + 0u * 32u + ln, k0, v0, r0);\n"
    "        GEOM_BALLOT_KV(sg_base + 1u * 32u + ln, k1, v1, r1);\n"
    "        GEOM_BALLOT_KV(sg_base + 2u * 32u + ln, k2, v2, r2);\n"
    "        GEOM_BALLOT_KV(sg_base + 3u * 32u + ln, k3, v3, r3);\n"
    "        GEOM_BALLOT_KV(sg_base + 4u * 32u + ln, k4, v4, r4);\n"
    "        GEOM_BALLOT_KV(sg_base + 5u * 32u + ln, k5, v5, r5);\n"
    "        GEOM_BALLOT_KV(sg_base + 6u * 32u + ln, k6, v6, r6);\n"
    "        GEOM_BALLOT_KV(sg_base + 7u * 32u + ln, k7, v7, r7);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        ushort run = 0;\n"
    "        for (uint s = 0u; s < 8u; s++) {\n"
    "            ushort c = sg_hist[s * 256u + lid];\n"
    "            sg_hist[s * 256u + lid] = run;\n"
    "            run += c;\n"
    "        }\n"
    "        uint sp = simd_prefix_exclusive_sum((uint)run);\n"
    "        if (ln == 31u) st[sg] = sp + (uint)run;\n"
    "        bin_off[lid] = (ushort)sp;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) {\n"
    "            uint x = (ln < 8u) ? st[ln] : 0u;\n"
    "            uint xp = simd_prefix_exclusive_sum(x);\n"
    "            if (ln < 8u) st[ln] = xp;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint bo = st[sg] + (uint)bin_off[lid];\n"
    "        bin_off[lid] = (ushort)bo;\n"
    "        uint go = g_off[lid];\n"
    "        base_off[lid] = go - bo;\n"
    "        g_off[lid] = go + (uint)run;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#define GEOM_PUT_KV(E, KV, VV, RV) do { \\\n"
    "    if (sg_base + (E) * 32u + ln < p.n) { \\\n"
    "        uint d = ((KV) >> p.shift) & 0xFFu; \\\n"
    "        uint pos = (uint)bin_off[d] + (uint)sg_hist[sg * 256u + d] + (uint)(RV); \\\n"
    "        smem_k[pos] = (KV); smem_v[pos] = (VV); \\\n"
    "    } \\\n"
    "} while (0)\n"
    "        GEOM_PUT_KV(0u, k0, v0, r0); GEOM_PUT_KV(1u, k1, v1, r1);\n"
    "        GEOM_PUT_KV(2u, k2, v2, r2); GEOM_PUT_KV(3u, k3, v3, r3);\n"
    "        GEOM_PUT_KV(4u, k4, v4, r4); GEOM_PUT_KV(5u, k5, v5, r5);\n"
    "        GEOM_PUT_KV(6u, k6, v6, r6); GEOM_PUT_KV(7u, k7, v7, r7);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint valid_n = min(2048u, p.n - sub_base);\n"
    "        for (uint e = 0u; e < 8u; e++) {\n"
    "            uint idx = e * 256u + lid;\n"
    "            if (idx < valid_n) {\n"
    "                uint kv = smem_k[idx];\n"
    "                uint dig = (kv >> p.shift) & 0xFFu;\n"
    "                uint dst = base_off[dig] + idx;\n"
    "                out_k[dst] = kv;\n"
    "                out_v[dst] = smem_v[idx];\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline int karras_delta_gpu(const device uint *codes, int n, int i, uint ki, int j) {\n"
    "    if (j < 0 || j >= n) return -1;\n"
    "    uint kj = codes[j];\n"
    "    if (ki == kj) return 32 + int(clz(uint(i) ^ uint(j)));\n"
    "    return int(clz(ki ^ kj));\n"
    "}\n"
    "\n"
    "kernel void bvh_karras_topo(\n"
    "    const device uint *codes [[buffer(0)]],\n"
    "    device BvhNode64 *nodes [[buffer(1)]],\n"
    "    device uint *leaf_parent [[buffer(2)]],\n"
    "    device uint *visit [[buffer(3)]],\n"
    "    constant BuildParams &P [[buffer(4)]],\n"
    "    uint ui [[thread_position_in_grid]]) {\n"
    "    uint n_nodes = P.n_prims - 1u;\n"
    "    if (ui >= n_nodes) return;\n"
    "    visit[ui] = 0u;\n"
    "    int n = int(P.n_prims);\n"
    "    int i = int(ui);\n"
    "    uint ki = codes[i];\n"
    "    int d = (karras_delta_gpu(codes, n, i, ki, i + 1) - karras_delta_gpu(codes, n, i, ki, i - 1)) >= 0 ? 1 : -1;\n"
    "    int d_min = karras_delta_gpu(codes, n, i, ki, i - d);\n"
    "    int l_max = 2;\n"
    "    while (karras_delta_gpu(codes, n, i, ki, i + l_max * d) > d_min) l_max <<= 1;\n"
    "    int l = 0;\n"
    "    for (int t = l_max >> 1; t >= 1; t >>= 1) {\n"
    "        if (karras_delta_gpu(codes, n, i, ki, i + (l + t) * d) > d_min) l += t;\n"
    "    }\n"
    "    int j = i + l * d;\n"
    "    int d_node = karras_delta_gpu(codes, n, i, ki, j);\n"
    "    int s_lo = 0, s_hi = l;\n"
    "    while (s_hi - s_lo > 1) {\n"
    "        int mid = s_lo + ((s_hi - s_lo) >> 1);\n"
    "        if (karras_delta_gpu(codes, n, i, ki, i + mid * d) > d_node) s_lo = mid;\n"
    "        else s_hi = mid;\n"
    "    }\n"
    "    int gamma = i + s_lo * d + (d < 0 ? -1 : 0);\n"
    "    int first = min(i, j);\n"
    "    int last = max(i, j);\n"
    "    uint l_cnt = uint(gamma - first + 1);\n"
    "    uint r_cnt = uint(last - gamma);\n"
    "    if (first == gamma) leaf_parent[gamma] = (ui << 1) | 0u;\n"
    "    else nodes[gamma].parent = (ui << 1) | 0u;\n"
    "    if (last == gamma + 1) leaf_parent[gamma + 1] = (ui << 1) | 1u;\n"
    "    else nodes[gamma + 1].parent = (ui << 1) | 1u;\n"
    "    nodes[ui].left = (l_cnt <= P.leaf_size)\n"
    "        ? (kLeafFlag | ((l_cnt - 1u) << kLeafCntShift) | uint(first))\n"
    "        : uint(gamma);\n"
    "    nodes[ui].right = (r_cnt <= P.leaf_size)\n"
    "        ? (kLeafFlag | ((r_cnt - 1u) << kLeafCntShift) | uint(gamma + 1))\n"
    "        : uint(gamma + 1);\n"
    "    nodes[ui].sub_cnt = uint(last - first + 1);\n"
    "    if (ui == 0u) nodes[0].parent = 0xFFFFFFFFu;\n"
    "}\n"
    "\n"
    "kernel void bvh_zero_visit(\n"
    "    device uint *visit [[buffer(0)]],\n"
    "    constant BuildParams &P [[buffer(1)]],\n"
    "    uint ui [[thread_position_in_grid]]) {\n"
    "    if (ui + 1u < P.n_prims) visit[ui] = 0u;\n"
    "}\n"
    "\n"
    "// L2-coherent bottom-up atomic AABB refit fused with Morton-ordered gather.\n"
    "kernel void bvh_gather_refit(\n"
    "    const device float *geom [[buffer(0)]],\n"
    "    const device uint *indices [[buffer(1)]],\n"
    "    const device uint *s2o [[buffer(2)]],\n"
    "    const device uint *leaf_parent [[buffer(3)]],\n"
    "    device coherent(device) uint *nodes_u32 [[buffer(4)]],\n"
    "    device atomic_uint *visit [[buffer(5)]],\n"
    "    device Tri48 *out_tris [[buffer(6)]],\n"
    "    device float4 *out_pts [[buffer(7)]],\n"
    "    device SceneMeta *meta [[buffer(8)]],\n"
    "    constant BuildParams &P [[buffer(9)]],\n"
    "    uint k [[thread_position_in_grid]]) {\n"
    "    if (k >= P.n_prims) return;\n"
    "    uint orig = (P.n_prims == 1u) ? 0u : s2o[k];\n"
    "    float3 mn, mx;\n"
    "    if (P.kind <= 1u) {\n"
    "        float3 v0, v1, v2;\n"
    "        bool ok = load_tri_gpu(P.kind, P.vstride, P.n_verts, geom, indices, orig, v0, v1, v2);\n"
    "        if (!ok) { v0 = float3(0.0f); v1 = float3(0.0f); v2 = float3(0.0f); }\n"
    "        Tri48 t;\n"
    "        t.v0_idx = float4(v0, as_type<float>(orig));\n"
    "        t.e1_pad = float4(v1 - v0, 0.0f);\n"
    "        t.e2_pad = float4(v2 - v0, 0.0f);\n"
    "        out_tris[k] = t;\n"
    "        float3 tmn = min(v0, min(v1, v2));\n"
    "        float3 tmx = max(v0, max(v1, v2));\n"
    "        mn = float3(pad_down_2ulp(tmn.x), pad_down_2ulp(tmn.y), pad_down_2ulp(tmn.z));\n"
    "        mx = float3(pad_up_2ulp(tmx.x), pad_up_2ulp(tmx.y), pad_up_2ulp(tmx.z));\n"
    "    } else {\n"
    "        float3 p = load_pt_gpu(P.kind, geom, orig);\n"
    "        out_pts[k] = float4(p, as_type<float>(orig));\n"
    "        mn = float3(pad_down_2ulp(p.x), pad_down_2ulp(p.y), pad_down_2ulp(p.z));\n"
    "        mx = float3(pad_up_2ulp(p.x), pad_up_2ulp(p.y), pad_up_2ulp(p.z));\n"
    "    }\n"
    "    if (P.n_prims == 1u) {\n"
    "        meta->root_min = float4(mn, 0.0f);\n"
    "        meta->root_max = float4(mx, 0.0f);\n"
    "        return;\n"
    "    }\n"
    "    uint cur_p = leaf_parent[k];\n"
    "    while (cur_p != 0xFFFFFFFFu) {\n"
    "        uint p = cur_p >> 1;\n"
    "        uint side = cur_p & 1u;\n"
    "        ulong base = (ulong)p * 16ul;\n"
    "        ulong off_mn = (side == 0u) ? (base + 0ul) : (base + 8ul);\n"
    "        ulong off_mx = (side == 0u) ? (base + 4ul) : (base + 12ul);\n"
    "        nodes_u32[off_mn + 0ul] = as_type<uint>(mn.x);\n"
    "        nodes_u32[off_mn + 1ul] = as_type<uint>(mn.y);\n"
    "        nodes_u32[off_mn + 2ul] = as_type<uint>(mn.z);\n"
    "        nodes_u32[off_mx + 0ul] = as_type<uint>(mx.x);\n"
    "        nodes_u32[off_mx + 1ul] = as_type<uint>(mx.y);\n"
    "        nodes_u32[off_mx + 2ul] = as_type<uint>(mx.z);\n"
    "        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);\n"
    "        uint prev = atomic_fetch_add_explicit(&visit[p], 1u, memory_order_relaxed);\n"
    "        if (prev == 0u) break;\n"
    "        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);\n"
    "        ulong o_mn = (side == 0u) ? (base + 8ul) : (base + 0ul);\n"
    "        ulong o_mx = (side == 0u) ? (base + 12ul) : (base + 4ul);\n"
    "        float3 omn = float3(\n"
    "            as_type<float>(nodes_u32[o_mn + 0ul]),\n"
    "            as_type<float>(nodes_u32[o_mn + 1ul]),\n"
    "            as_type<float>(nodes_u32[o_mn + 2ul]));\n"
    "        float3 omx = float3(\n"
    "            as_type<float>(nodes_u32[o_mx + 0ul]),\n"
    "            as_type<float>(nodes_u32[o_mx + 1ul]),\n"
    "            as_type<float>(nodes_u32[o_mx + 2ul]));\n"
    "        mn = min(mn, omn);\n"
    "        mx = max(mx, omx);\n"
    "        cur_p = nodes_u32[base + 11ul];\n"
    "        if (cur_p == 0xFFFFFFFFu) {\n"
    "            meta->root_min = float4(mn, 0.0f);\n"
    "            meta->root_max = float4(mx, 0.0f);\n"
    "        }\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part B:
// Raycast, Anyhit, Exact 3D Point 1-NN, Ball-Radius Count, & Fused ICP
// ---------------------------------------------------------------------------

static NSString *const kGeomMslPartB = @
    "\n"
    "struct RayParams {\n"
    "    uint n_prims;\n"
    "    uint leaf_size;\n"
    "    uint r_start;\n"
    "    uint r_count;\n"
    "    uint cull_backface;\n"
    "    uint pad0, pad1, pad2;\n"
    "};\n"
    "\n"
    "struct PtQueryParams {\n"
    "    uint n_prims;\n"
    "    uint leaf_size;\n"
    "    uint q_start;\n"
    "    uint q_count;\n"
    "    uint query_is_f4;\n"
    "    uint has_dist;\n"
    "    float r2;\n"
    "    float r2_safe;\n"
    "};\n"
    "\n"
    "struct IcpParams {\n"
    "    uint n_prims;\n"
    "    uint leaf_size;\n"
    "    uint q_start;\n"
    "    uint q_count;\n"
    "    uint src_is_f4;\n"
    "    uint use_max_dist;\n"
    "    uint ntg;\n"
    "    float max_d2;\n"
    "    float4 R0, R1, R2;\n"
    "    float4 t;\n"
    "    float4 shift_p;\n"
    "    float4 shift_q;\n"
    "};\n"
    "\n"
    "struct IcpPartMoments {\n"
    "    uint count;\n"
    "    uint err_nonfinite;\n"
    "    uint pad0, pad1;\n"
    "    float2 sum_dp[3];\n"
    "    float2 sum_dq[3];\n"
    "    float2 sum_dpdq[9];\n"
    "    float2 sum_dp2;\n"
    "    float2 sum_dq2;\n"
    "    float2 pad2;\n"
    "};\n"
    "\n"
    "static inline float2 twosum_add(float2 a, float b) {\n"
    "    float s = a.x + b;\n"
    "    float v = s - a.x;\n"
    "    float e = (a.x - (s - v)) + (b - v);\n"
    "    return float2(s, a.y + e);\n"
    "}\n"
    "\n"
    "static inline float2 twosum_pair(float2 a, float2 b) {\n"
    "    float s = a.x + b.x;\n"
    "    float v = s - a.x;\n"
    "    float e = (a.x - (s - v)) + (b.x - v);\n"
    "    return float2(s, a.y + b.y + e);\n"
    "}\n"
    "\n"
    "static inline float2 simd_twosum(float2 v) {\n"
    "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
    "        float ox = simd_shuffle_down(v.x, off);\n"
    "        float oy = simd_shuffle_down(v.y, off);\n"
    "        v = twosum_pair(v, float2(ox, oy));\n"
    "    }\n"
    "    return v;\n"
    "}\n"
    "\n"
    "static inline bool ray_aabb_hit(float3 orig, float3 inv_d, bool3 neg,\n"
    "                                float t_min, float t_max,\n"
    "                                float3 bmin, float3 bmax,\n"
    "                                thread float &t_near_out) {\n"
    "    float3 lo = select(bmin, bmax, neg);\n"
    "    float3 hi = select(bmax, bmin, neg);\n"
    "    float3 t0 = (lo - orig) * inv_d;\n"
    "    float3 t1 = (hi - orig) * inv_d;\n"
    "    float tn = fmax(fmax(t_min, t0.x), fmax(t0.y, t0.z));\n"
    "    float tf = fmin(fmin(t_max, t1.x), fmin(t1.y, t1.z));\n"
    "    t_near_out = tn;\n"
    "    return tn <= tf;\n"
    "}\n"
    "\n"
    "static inline void test_tri_closest(const device Tri48 *tris, uint start,\n"
    "                                    uint cnt, float3 orig, float3 dir,\n"
    "                                    float t_min, uint cull,\n"
    "                                    thread float &bt, thread float &bu,\n"
    "                                    thread float &bv, thread uint &bidx) {\n"
    "    for (uint k = 0u; k < cnt; k++) {\n"
    "        Tri48 tr = tris[start + k];\n"
    "        float3 e1 = tr.e1_pad.xyz;\n"
    "        float3 e2 = tr.e2_pad.xyz;\n"
    "        float3 pvec = cross(dir, e2);\n"
    "        float det = dot(e1, pvec);\n"
    "        if (cull != 0u ? (det <= 0.0f) : (det == 0.0f)) continue;\n"
    "        float sgn = (det < 0.0f) ? -1.0f : 1.0f;\n"
    "        float adet = det * sgn;\n"
    "        float3 tvec = orig - tr.v0_idx.xyz;\n"
    "        float u_num = dot(tvec, pvec) * sgn;\n"
    "        if (u_num < 0.0f || u_num > adet) continue;\n"
    "        float3 qvec = cross(tvec, e1);\n"
    "        float v_num = dot(dir, qvec) * sgn;\n"
    "        if (v_num < 0.0f || (u_num + v_num) > adet) continue;\n"
    "        float inv_a = 1.0f / adet;\n"
    "        float t = (dot(e2, qvec) * sgn) * inv_a;\n"
    "        uint tidx = as_type<uint>(tr.v0_idx.w);\n"
    "        if (t >= t_min && (t < bt || (t == bt && tidx < bidx))) {\n"
    "            bt = t;\n"
    "            bu = u_num * inv_a;\n"
    "            bv = v_num * inv_a;\n"
    "            bidx = tidx;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline bool test_tri_any(const device Tri48 *tris, uint start,\n"
    "                                uint cnt, float3 orig, float3 dir,\n"
    "                                float t_min, float t_max, uint cull) {\n"
    "    for (uint k = 0u; k < cnt; k++) {\n"
    "        Tri48 tr = tris[start + k];\n"
    "        float3 e1 = tr.e1_pad.xyz;\n"
    "        float3 e2 = tr.e2_pad.xyz;\n"
    "        float3 pvec = cross(dir, e2);\n"
    "        float det = dot(e1, pvec);\n"
    "        if (cull != 0u ? (det <= 0.0f) : (det == 0.0f)) continue;\n"
    "        float sgn = (det < 0.0f) ? -1.0f : 1.0f;\n"
    "        float adet = det * sgn;\n"
    "        float3 tvec = orig - tr.v0_idx.xyz;\n"
    "        float u_num = dot(tvec, pvec) * sgn;\n"
    "        if (u_num < 0.0f || u_num > adet) continue;\n"
    "        float3 qvec = cross(tvec, e1);\n"
    "        float v_num = dot(dir, qvec) * sgn;\n"
    "        if (v_num < 0.0f || (u_num + v_num) > adet) continue;\n"
    "        float t = (dot(e2, qvec) * sgn) / adet;\n"
    "        if (t >= t_min && t <= t_max) return true;\n"
    "    }\n"
    "    return false;\n"
    "}\n"
    "\n"
    "// High-occupancy thread-private stack (0 B TG mem; max Karras depth <= 56).\n"
    "kernel void geom_raycast_f32(\n"
    "    const device float4 *nodes4 [[buffer(0)]],\n"
    "    const device Tri48 *tris [[buffer(1)]],\n"
    "    const device Ray32 *rays [[buffer(2)]],\n"
    "    device Hit16 *hits [[buffer(3)]],\n"
    "    constant RayParams &P [[buffer(4)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.r_count) return;\n"
    "    uint r_idx = P.r_start + gid;\n"
    "    Ray32 r = rays[r_idx];\n"
    "    float3 orig = float3(r.ox, r.oy, r.oz);\n"
    "    float3 dir = float3(r.dx, r.dy, r.dz);\n"
    "    float bt = r.t_max, bu = 0.0f, bv = 0.0f;\n"
    "    uint bidx = kInvalidIdx;\n"
    "    if (!finite3(orig) || !finite3(dir) || !isfinite(r.t_min) || !isfinite(r.t_max) ||\n"
    "        (dir.x == 0.0f && dir.y == 0.0f && dir.z == 0.0f) || !(r.t_min <= r.t_max)) {\n"
    "        hits[r_idx] = Hit16{bt, bu, bv, bidx};\n"
    "        return;\n"
    "    }\n"
    "    if (P.n_prims <= P.leaf_size) {\n"
    "        test_tri_closest(tris, 0u, P.n_prims, orig, dir, r.t_min, P.cull_backface, bt, bu, bv, bidx);\n"
    "        hits[r_idx] = Hit16{bt, bu, bv, bidx};\n"
    "        return;\n"
    "    }\n"
    "    float3 inv_d = 1.0f / dir;\n"
    "    bool3 neg = bool3(signbit(inv_d.x), signbit(inv_d.y), signbit(inv_d.z));\n"
    "    uint st_n[64];\n"
    "    uint sp = 0u;\n"
    "    uint cur = 0u;\n"
    "    for (;;) {\n"
    "        ulong nb = (ulong)cur * 4ul;\n"
    "        float4 n0 = nodes4[nb + 0ul];\n"
    "        float4 n1 = nodes4[nb + 1ul];\n"
    "        float4 n2 = nodes4[nb + 2ul];\n"
    "        float4 n3 = nodes4[nb + 3ul];\n"
    "        float tl = 0.0f, tr = 0.0f;\n"
    "        bool hl = ray_aabb_hit(orig, inv_d, neg, r.t_min, bt, n0.xyz, n1.xyz, tl);\n"
    "        bool hr = ray_aabb_hit(orig, inv_d, neg, r.t_min, bt, n2.xyz, n3.xyz, tr);\n"
    "        uint lc = as_type<uint>(n0.w);\n"
    "        uint rc = as_type<uint>(n1.w);\n"
    "        uint c_near = 0u, c_far = 0u;\n"
    "        float t_far = 0.0f;\n"
    "        bool do_near = false, do_far = false;\n"
    "        if (hl && hr) {\n"
    "            if (tl <= tr) { c_near = lc; c_far = rc; t_far = tr; }\n"
    "            else          { c_near = rc; c_far = lc; t_far = tl; }\n"
    "            do_near = true; do_far = true;\n"
    "        } else if (hl) {\n"
    "            c_near = lc; do_near = true;\n"
    "        } else if (hr) {\n"
    "            c_near = rc; do_near = true;\n"
    "        }\n"
    "        if (do_near && (c_near & kLeafFlag) != 0u) {\n"
    "            uint st = c_near & kLeafStartMask;\n"
    "            uint cnt = ((c_near >> kLeafCntShift) & kLeafCntMask) + 1u;\n"
    "            test_tri_closest(tris, st, cnt, orig, dir, r.t_min, P.cull_backface, bt, bu, bv, bidx);\n"
    "            do_near = false;\n"
    "        }\n"
    "        if (do_far && t_far <= bt && (c_far & kLeafFlag) != 0u) {\n"
    "            uint st = c_far & kLeafStartMask;\n"
    "            uint cnt = ((c_far >> kLeafCntShift) & kLeafCntMask) + 1u;\n"
    "            test_tri_closest(tris, st, cnt, orig, dir, r.t_min, P.cull_backface, bt, bu, bv, bidx);\n"
    "            do_far = false;\n"
    "        } else if (do_far && t_far > bt) {\n"
    "            do_far = false;\n"
    "        }\n"
    "        if (do_near && do_far) {\n"
    "            if (sp < 64u) st_n[sp++] = c_far;\n"
    "            cur = c_near;\n"
    "            continue;\n"
    "        }\n"
    "        if (do_near) { cur = c_near; continue; }\n"
    "        if (do_far) { cur = c_far; continue; }\n"
    "        if (sp == 0u) break;\n"
    "        cur = st_n[--sp];\n"
    "    }\n"
    "    hits[r_idx] = Hit16{bt, bu, bv, bidx};\n"
    "}\n"
    "\n"
    "kernel void geom_anyhit_f32(\n"
    "    const device float4 *nodes4 [[buffer(0)]],\n"
    "    const device Tri48 *tris [[buffer(1)]],\n"
    "    const device Ray32 *rays [[buffer(2)]],\n"
    "    device uint *hit_mask [[buffer(3)]],\n"
    "    constant RayParams &P [[buffer(4)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.r_count) return;\n"
    "    uint r_idx = P.r_start + gid;\n"
    "    Ray32 r = rays[r_idx];\n"
    "    float3 orig = float3(r.ox, r.oy, r.oz);\n"
    "    float3 dir = float3(r.dx, r.dy, r.dz);\n"
    "    if (!finite3(orig) || !finite3(dir) || !isfinite(r.t_min) || !isfinite(r.t_max) ||\n"
    "        (dir.x == 0.0f && dir.y == 0.0f && dir.z == 0.0f) || !(r.t_min <= r.t_max)) {\n"
    "        hit_mask[r_idx] = 0u;\n"
    "        return;\n"
    "    }\n"
    "    if (P.n_prims <= P.leaf_size) {\n"
    "        hit_mask[r_idx] = test_tri_any(tris, 0u, P.n_prims, orig, dir, r.t_min, r.t_max, P.cull_backface) ? 1u : 0u;\n"
    "        return;\n"
    "    }\n"
    "    float3 inv_d = 1.0f / dir;\n"
    "    bool3 neg = bool3(signbit(inv_d.x), signbit(inv_d.y), signbit(inv_d.z));\n"
    "    uint st_n[64];\n"
    "    uint sp = 0u;\n"
    "    uint cur = 0u;\n"
    "    for (;;) {\n"
    "        ulong nb = (ulong)cur * 4ul;\n"
    "        float4 n0 = nodes4[nb + 0ul];\n"
    "        float4 n1 = nodes4[nb + 1ul];\n"
    "        float4 n2 = nodes4[nb + 2ul];\n"
    "        float4 n3 = nodes4[nb + 3ul];\n"
    "        float tl = 0.0f, tr = 0.0f;\n"
    "        bool hl = ray_aabb_hit(orig, inv_d, neg, r.t_min, r.t_max, n0.xyz, n1.xyz, tl);\n"
    "        bool hr = ray_aabb_hit(orig, inv_d, neg, r.t_min, r.t_max, n2.xyz, n3.xyz, tr);\n"
    "        uint lc = as_type<uint>(n0.w);\n"
    "        uint rc = as_type<uint>(n1.w);\n"
    "        uint c0 = 0u, c1 = 0u;\n"
    "        bool d0 = false, d1 = false;\n"
    "        if (hl && hr) {\n"
    "            if (tl <= tr) { c0 = lc; c1 = rc; } else { c0 = rc; c1 = lc; }\n"
    "            d0 = true; d1 = true;\n"
    "        } else if (hl) { c0 = lc; d0 = true; }\n"
    "        else if (hr) { c0 = rc; d0 = true; }\n"
    "        if (d0 && (c0 & kLeafFlag) != 0u) {\n"
    "            if (test_tri_any(tris, c0 & kLeafStartMask, ((c0 >> kLeafCntShift) & kLeafCntMask) + 1u,\n"
    "                             orig, dir, r.t_min, r.t_max, P.cull_backface)) {\n"
    "                hit_mask[r_idx] = 1u;\n"
    "                return;\n"
    "            }\n"
    "            d0 = false;\n"
    "        }\n"
    "        if (d1 && (c1 & kLeafFlag) != 0u) {\n"
    "            if (test_tri_any(tris, c1 & kLeafStartMask, ((c1 >> kLeafCntShift) & kLeafCntMask) + 1u,\n"
    "                             orig, dir, r.t_min, r.t_max, P.cull_backface)) {\n"
    "                hit_mask[r_idx] = 1u;\n"
    "                return;\n"
    "            }\n"
    "            d1 = false;\n"
    "        }\n"
    "        if (d0 && d1) {\n"
    "            if (sp < 64u) st_n[sp++] = c1;\n"
    "            cur = c0;\n"
    "            continue;\n"
    "        }\n"
    "        if (d0) { cur = c0; continue; }\n"
    "        if (d1) { cur = c1; continue; }\n"
    "        if (sp == 0u) { hit_mask[r_idx] = 0u; return; }\n"
    "        cur = st_n[--sp];\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline float min_box_d2(float3 q, float3 bmin, float3 bmax) {\n"
    "    float3 d = max(max(bmin - q, float3(0.0f)), q - bmax);\n"
    "    return fma(d.z, d.z, fma(d.y, d.y, d.x * d.x));\n"
    "}\n"
    "\n"
    "static inline float max_box_d2(float3 q, float3 bmin, float3 bmax) {\n"
    "    float3 d = max(fabs(q - bmin), fabs(q - bmax));\n"
    "    return fma(d.z, d.z, fma(d.y, d.y, d.x * d.x));\n"
    "}\n"
    "\n"
    "static inline void nn_leaf_gpu(const device float4 *pts, uint start, uint cnt,\n"
    "                               float3 q, thread float &bd2, thread uint &bidx,\n"
    "                               thread float3 &bpt) {\n"
    "    for (uint k = 0u; k < cnt; k++) {\n"
    "        float4 p = pts[start + k];\n"
    "        float3 d = p.xyz - q;\n"
    "        float d2 = fma(d.z, d.z, fma(d.y, d.y, d.x * d.x));\n"
    "        uint pidx = as_type<uint>(p.w);\n"
    "        if (d2 < bd2 || (d2 == bd2 && pidx < bidx)) {\n"
    "            bd2 = d2;\n"
    "            bidx = pidx;\n"
    "            bpt = p.xyz;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void run_point_nn_gpu(const device float4 *nodes4,\n"
    "                                    const device float4 *pts,\n"
    "                                    uint n_prims, uint leaf_size, float3 q,\n"
    "                                    thread float &bd2, thread uint &bidx,\n"
    "                                    thread float3 &bpt) {\n"
    "    bd2 = INFINITY;\n"
    "    bidx = kInvalidIdx;\n"
    "    bpt = float3(0.0f);\n"
    "    if (n_prims <= leaf_size) {\n"
    "        nn_leaf_gpu(pts, 0u, n_prims, q, bd2, bidx, bpt);\n"
    "        return;\n"
    "    }\n"
    "    uint st_n[64];\n"
    "    uint sp = 0u;\n"
    "    uint cur = 0u;\n"
    "    for (;;) {\n"
    "        ulong nb = (ulong)cur * 4ul;\n"
    "        float4 n0 = nodes4[nb + 0ul];\n"
    "        float4 n1 = nodes4[nb + 1ul];\n"
    "        float4 n2 = nodes4[nb + 2ul];\n"
    "        float4 n3 = nodes4[nb + 3ul];\n"
    "        float dl = min_box_d2(q, n0.xyz, n1.xyz);\n"
    "        float dr = min_box_d2(q, n2.xyz, n3.xyz);\n"
    "        uint lc = as_type<uint>(n0.w);\n"
    "        uint rc = as_type<uint>(n1.w);\n"
    "        uint c_near, c_far;\n"
    "        float d_near, d_far;\n"
    "        if (dl <= dr) { c_near = lc; d_near = dl; c_far = rc; d_far = dr; }\n"
    "        else          { c_near = rc; d_near = dr; c_far = lc; d_far = dl; }\n"
    "        bool do_near = (d_near <= bd2);\n"
    "        bool do_far = (d_far <= bd2);\n"
    "        if (do_near && (c_near & kLeafFlag) != 0u) {\n"
    "            nn_leaf_gpu(pts, c_near & kLeafStartMask,\n"
    "                        ((c_near >> kLeafCntShift) & kLeafCntMask) + 1u,\n"
    "                        q, bd2, bidx, bpt);\n"
    "            do_near = false;\n"
    "            if (d_far > bd2) do_far = false;\n"
    "        }\n"
    "        if (do_far && (c_far & kLeafFlag) != 0u) {\n"
    "            nn_leaf_gpu(pts, c_far & kLeafStartMask,\n"
    "                        ((c_far >> kLeafCntShift) & kLeafCntMask) + 1u,\n"
    "                        q, bd2, bidx, bpt);\n"
    "            do_far = false;\n"
    "        }\n"
    "        if (do_near && do_far) {\n"
    "            if (sp < 64u) st_n[sp++] = c_far;\n"
    "            cur = c_near;\n"
    "            continue;\n"
    "        }\n"
    "        if (do_near) { cur = c_near; continue; }\n"
    "        if (do_far) { cur = c_far; continue; }\n"
    "        if (sp == 0u) break;\n"
    "        cur = st_n[--sp];\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void geom_point_nn_f32(\n"
    "    const device float4 *nodes4 [[buffer(0)]],\n"
    "    const device float4 *pts [[buffer(1)]],\n"
    "    const device float *queries [[buffer(2)]],\n"
    "    device uint *best_idx [[buffer(3)]],\n"
    "    device float *best_d2 [[buffer(4)]],\n"
    "    constant PtQueryParams &P [[buffer(5)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.q_count) return;\n"
    "    uint q_idx = P.q_start + gid;\n"
    "    float3 q = load_pt_gpu(P.query_is_f4 != 0u ? 3u : 2u, queries, q_idx);\n"
    "    float bd2; uint bidx; float3 bpt;\n"
    "    run_point_nn_gpu(nodes4, pts, P.n_prims, P.leaf_size, q, bd2, bidx, bpt);\n"
    "    best_idx[q_idx] = bidx;\n"
    "    if (P.has_dist != 0u) best_d2[q_idx] = bd2;\n"
    "}\n"
    "\n"
    "static inline uint radius_leaf_gpu(const device float4 *pts, uint start,\n"
    "                                   uint cnt, float3 q, float r2) {\n"
    "    uint acc = 0u;\n"
    "    for (uint k = 0u; k < cnt; k++) {\n"
    "        float3 d = pts[start + k].xyz - q;\n"
    "        float d2 = fma(d.z, d.z, fma(d.y, d.y, d.x * d.x));\n"
    "        acc += (d2 <= r2) ? 1u : 0u;\n"
    "    }\n"
    "    return acc;\n"
    "}\n"
    "\n"
    "kernel void geom_radius_count_f32(\n"
    "    const device float4 *nodes4 [[buffer(0)]],\n"
    "    const device float4 *pts [[buffer(1)]],\n"
    "    const device float *queries [[buffer(2)]],\n"
    "    device uint *counts [[buffer(3)]],\n"
    "    constant PtQueryParams &P [[buffer(4)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.q_count) return;\n"
    "    uint q_idx = P.q_start + gid;\n"
    "    float3 q = load_pt_gpu(P.query_is_f4 != 0u ? 3u : 2u, queries, q_idx);\n"
    "    if (P.n_prims <= P.leaf_size) {\n"
    "        counts[q_idx] = radius_leaf_gpu(pts, 0u, P.n_prims, q, P.r2);\n"
    "        return;\n"
    "    }\n"
    "    uint st_n[64];\n"
    "    uint sp = 0u;\n"
    "    uint cur = 0u;\n"
    "    uint total = 0u;\n"
    "    for (;;) {\n"
    "        ulong nb = (ulong)cur * 4ul;\n"
    "        float4 n0 = nodes4[nb + 0ul];\n"
    "        float4 n1 = nodes4[nb + 1ul];\n"
    "        float4 n2 = nodes4[nb + 2ul];\n"
    "        float4 n3 = nodes4[nb + 3ul];\n"
    "        float3 umin = min(n0.xyz, n2.xyz);\n"
    "        float3 umax = max(n1.xyz, n3.xyz);\n"
    "        if (max_box_d2(q, umin, umax) < P.r2_safe) {\n"
    "            total += as_type<uint>(n3.w);\n"
    "            if (sp == 0u) break;\n"
    "            cur = st_n[--sp];\n"
    "            continue;\n"
    "        }\n"
    "        bool d0 = (min_box_d2(q, n0.xyz, n1.xyz) <= P.r2);\n"
    "        bool d1 = (min_box_d2(q, n2.xyz, n3.xyz) <= P.r2);\n"
    "        uint c0 = as_type<uint>(n0.w);\n"
    "        uint c1 = as_type<uint>(n1.w);\n"
    "        if (d0 && (c0 & kLeafFlag) != 0u) {\n"
    "            total += radius_leaf_gpu(pts, c0 & kLeafStartMask,\n"
    "                                     ((c0 >> kLeafCntShift) & kLeafCntMask) + 1u, q, P.r2);\n"
    "            d0 = false;\n"
    "        }\n"
    "        if (d1 && (c1 & kLeafFlag) != 0u) {\n"
    "            total += radius_leaf_gpu(pts, c1 & kLeafStartMask,\n"
    "                                     ((c1 >> kLeafCntShift) & kLeafCntMask) + 1u, q, P.r2);\n"
    "            d1 = false;\n"
    "        }\n"
    "        if (d0 && d1) {\n"
    "            if (sp < 64u) st_n[sp++] = c1;\n"
    "            cur = c0;\n"
    "            continue;\n"
    "        }\n"
    "        if (d0) { cur = c0; continue; }\n"
    "        if (d1) { cur = c1; continue; }\n"
    "        if (sp == 0u) break;\n"
    "        cur = st_n[--sp];\n"
    "    }\n"
    "    counts[q_idx] = total;\n"
    "}\n"
    "\n"
    "// Fused zero-materialization ICP correspondence + 48-bit TwoSum moments.\n"
    "kernel void geom_icp_accum_f32(\n"
    "    const device float4 *nodes4 [[buffer(0)]],\n"
    "    const device float4 *pts [[buffer(1)]],\n"
    "    const device float *src [[buffer(2)]],\n"
    "    device IcpPartMoments *part_out [[buffer(3)]],\n"
    "    constant IcpParams &P [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint s_cnt[2];\n"
    "    threadgroup uint s_err[2];\n"
    "    threadgroup float2 s_vec[2][17];\n"
    "    if (lid < 2u) {\n"
    "        s_cnt[lid] = 0u; s_err[lid] = 0u;\n"
    "        for (uint u = 0u; u < 17u; u++) s_vec[lid][u] = float2(0.0f);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint r0 = P.q_start + uint(((ulong)tgid * P.q_count) / P.ntg);\n"
    "    uint r1 = P.q_start + uint(((ulong)(tgid + 1u) * P.q_count) / P.ntg);\n"
    "    uint cnt = 0u;\n"
    "    uint err = 0u;\n"
    "    float2 dp0(0.0f), dp1(0.0f), dp2(0.0f);\n"
    "    float2 dq0(0.0f), dq1(0.0f), dq2(0.0f);\n"
    "    float2 h00(0.0f), h01(0.0f), h02(0.0f);\n"
    "    float2 h10(0.0f), h11(0.0f), h12(0.0f);\n"
    "    float2 h20(0.0f), h21(0.0f), h22(0.0f);\n"
    "    float2 sp2(0.0f), sq2(0.0f);\n"
    "    float3 r_row0 = P.R0.xyz, r_row1 = P.R1.xyz, r_row2 = P.R2.xyz;\n"
    "    float3 tv = P.t.xyz, sh_p = P.shift_p.xyz, sh_q = P.shift_q.xyz;\n"
    "    for (uint i = r0 + lid; i < r1; i += 64u) {\n"
    "        float3 p = load_pt_gpu(P.src_is_f4 != 0u ? 3u : 2u, src, i);\n"
    "        if (!finite3(p)) { err = 1u; continue; }\n"
    "        float3 pt = float3(dot(r_row0, p) + tv.x, dot(r_row1, p) + tv.y, dot(r_row2, p) + tv.z);\n"
    "        float bd2; uint bidx; float3 qn;\n"
    "        run_point_nn_gpu(nodes4, pts, P.n_prims, P.leaf_size, pt, bd2, bidx, qn);\n"
    "        if (bidx == kInvalidIdx) continue;\n"
    "        if (P.use_max_dist != 0u && bd2 > P.max_d2) continue;\n"
    "        float3 dp = p - sh_p;\n"
    "        float3 dq = qn - sh_q;\n"
    "        cnt++;\n"
    "        dp0 = twosum_add(dp0, dp.x); dp1 = twosum_add(dp1, dp.y); dp2 = twosum_add(dp2, dp.z);\n"
    "        dq0 = twosum_add(dq0, dq.x); dq1 = twosum_add(dq1, dq.y); dq2 = twosum_add(dq2, dq.z);\n"
    "        h00 = twosum_add(h00, dp.x * dq.x); h01 = twosum_add(h01, dp.x * dq.y); h02 = twosum_add(h02, dp.x * dq.z);\n"
    "        h10 = twosum_add(h10, dp.y * dq.x); h11 = twosum_add(h11, dp.y * dq.y); h12 = twosum_add(h12, dp.y * dq.z);\n"
    "        h20 = twosum_add(h20, dp.z * dq.x); h21 = twosum_add(h21, dp.z * dq.y); h22 = twosum_add(h22, dp.z * dq.z);\n"
    "        sp2 = twosum_add(sp2, dot(dp, dp));\n"
    "        sq2 = twosum_add(sq2, dot(dq, dq));\n"
    "    }\n"
    "    cnt = simd_sum(cnt);\n"
    "    err = simd_or(err);\n"
    "    dp0 = simd_twosum(dp0); dp1 = simd_twosum(dp1); dp2 = simd_twosum(dp2);\n"
    "    dq0 = simd_twosum(dq0); dq1 = simd_twosum(dq1); dq2 = simd_twosum(dq2);\n"
    "    h00 = simd_twosum(h00); h01 = simd_twosum(h01); h02 = simd_twosum(h02);\n"
    "    h10 = simd_twosum(h10); h11 = simd_twosum(h11); h12 = simd_twosum(h12);\n"
    "    h20 = simd_twosum(h20); h21 = simd_twosum(h21); h22 = simd_twosum(h22);\n"
    "    sp2 = simd_twosum(sp2); sq2 = simd_twosum(sq2);\n"
    "    if (sgl == 0u) {\n"
    "        s_cnt[sg] = cnt; s_err[sg] = err;\n"
    "        s_vec[sg][0] = dp0; s_vec[sg][1] = dp1; s_vec[sg][2] = dp2;\n"
    "        s_vec[sg][3] = dq0; s_vec[sg][4] = dq1; s_vec[sg][5] = dq2;\n"
    "        s_vec[sg][6] = h00; s_vec[sg][7] = h01; s_vec[sg][8] = h02;\n"
    "        s_vec[sg][9] = h10; s_vec[sg][10] = h11; s_vec[sg][11] = h12;\n"
    "        s_vec[sg][12] = h20; s_vec[sg][13] = h21; s_vec[sg][14] = h22;\n"
    "        s_vec[sg][15] = sp2; s_vec[sg][16] = sq2;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        device IcpPartMoments &o = part_out[tgid];\n"
    "        o.count = s_cnt[0] + s_cnt[1];\n"
    "        o.err_nonfinite = s_err[0] | s_err[1];\n"
    "        o.pad0 = 0u; o.pad1 = 0u;\n"
    "        for (uint u = 0u; u < 3u; u++) o.sum_dp[u] = twosum_pair(s_vec[0][u], s_vec[1][u]);\n"
    "        for (uint u = 0u; u < 3u; u++) o.sum_dq[u] = twosum_pair(s_vec[0][3u + u], s_vec[1][3u + u]);\n"
    "        for (uint u = 0u; u < 9u; u++) o.sum_dpdq[u] = twosum_pair(s_vec[0][6u + u], s_vec[1][6u + u]);\n"
    "        o.sum_dp2 = twosum_pair(s_vec[0][15], s_vec[1][15]);\n"
    "        o.sum_dq2 = twosum_pair(s_vec[0][16], s_vec[1][16]);\n"
    "        o.pad2 = float2(0.0f);\n"
    "    }\n"
    "}\n";

static NSString *const kGeomMslPartC = @
    "\n"
    "kernel void geom_icp_shift_p0(\n"
    "    const device float *src [[buffer(0)]],\n"
    "    device float4 *out_p0 [[buffer(1)]],\n"
    "    constant uint &src_is_f4 [[buffer(2)]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    if (lid != 0u) return;\n"
    "    float3 p = load_pt_gpu(src_is_f4 != 0u ? 3u : 2u, src, 0u);\n"
    "    out_p0[0] = float4(p, finite3(p) ? 0.0f : 1.0f);\n"
    "}\n";

// ---------------------------------------------------------------------------
// Per-Device Compiled Pipeline Cache with ARC Cleanup on Partial Failure
// ---------------------------------------------------------------------------

typedef struct geom_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> bvh_bounds_part;
    id<MTLComputePipelineState> bvh_bounds_fin;
    id<MTLComputePipelineState> bvh_morton_hist0;
    id<MTLComputePipelineState> sort_hist_4k;
    id<MTLComputePipelineState> sort_scan_chunks;
    id<MTLComputePipelineState> sort_scan_global;
    id<MTLComputePipelineState> sort_scatter_4k_kv;
    id<MTLComputePipelineState> bvh_karras_topo;
    id<MTLComputePipelineState> bvh_zero_visit;
    id<MTLComputePipelineState> bvh_gather_refit;
    id<MTLComputePipelineState> raycast_f32;
    id<MTLComputePipelineState> anyhit_f32;
    id<MTLComputePipelineState> point_nn_f32;
    id<MTLComputePipelineState> radius_count_f32;
    id<MTLComputePipelineState> icp_accum_f32;
    id<MTLComputePipelineState> icp_shift_p0;
    struct geom_gpu_cache *next;
} geom_gpu_cache;

static pthread_mutex_t g_geom_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static geom_gpu_cache *g_geom_cache_head = NULL;

static void clear_geom_cache(geom_gpu_cache *c)
{
    if (c == NULL) {
        return;
    }
    c->dev = nil;
    c->lib = nil;
    c->bvh_bounds_part = nil;
    c->bvh_bounds_fin = nil;
    c->bvh_morton_hist0 = nil;
    c->sort_hist_4k = nil;
    c->sort_scan_chunks = nil;
    c->sort_scan_global = nil;
    c->sort_scatter_4k_kv = nil;
    c->bvh_karras_topo = nil;
    c->bvh_zero_visit = nil;
    c->bvh_gather_refit = nil;
    c->raycast_f32 = nil;
    c->anyhit_f32 = nil;
    c->point_nn_f32 = nil;
    c->radius_count_f32 = nil;
    c->icp_accum_f32 = nil;
    c->icp_shift_p0 = nil;
}

static id<MTLComputePipelineState>
make_geom_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, char *msg,
              size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "missing Metal kernel: %s", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msg_sz > 0u) {
        snprintf(msg, msg_sz, "PSO %s failed: %s", name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static geom_gpu_cache *get_geom_gpu_cache(id<MTLDevice> dev, char *msg,
                                          size_t msg_sz)
{
    pthread_mutex_lock(&g_geom_cache_lock);
    for (geom_gpu_cache *cur = g_geom_cache_head; cur != NULL;
         cur = cur->next) {
        if (cur->dev == dev) {
            pthread_mutex_unlock(&g_geom_cache_lock);
            return cur;
        }
    }

    NSString *src = [[kGeomMslPartA stringByAppendingString:kGeomMslPartB]
        stringByAppendingString:kGeomMslPartC];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_2;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_geom_cache_lock);
        return NULL;
    }

    geom_gpu_cache *node =
        (geom_gpu_cache *)calloc(1u, sizeof(geom_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of memory allocating shader cache");
        pthread_mutex_unlock(&g_geom_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;
    node->bvh_bounds_part =
        make_geom_pso(dev, lib, @"bvh_bounds_part", msg, msg_sz);
    node->bvh_bounds_fin =
        make_geom_pso(dev, lib, @"bvh_bounds_fin", msg, msg_sz);
    node->bvh_morton_hist0 =
        make_geom_pso(dev, lib, @"bvh_morton_hist0", msg, msg_sz);
    node->sort_hist_4k =
        make_geom_pso(dev, lib, @"geom_sort_hist_4k", msg, msg_sz);
    node->sort_scan_chunks =
        make_geom_pso(dev, lib, @"geom_sort_scan_chunks", msg, msg_sz);
    node->sort_scan_global =
        make_geom_pso(dev, lib, @"geom_sort_scan_global", msg, msg_sz);
    node->sort_scatter_4k_kv =
        make_geom_pso(dev, lib, @"geom_sort_scatter_4k_kv", msg, msg_sz);
    node->bvh_karras_topo =
        make_geom_pso(dev, lib, @"bvh_karras_topo", msg, msg_sz);
    node->bvh_zero_visit =
        make_geom_pso(dev, lib, @"bvh_zero_visit", msg, msg_sz);
    node->bvh_gather_refit =
        make_geom_pso(dev, lib, @"bvh_gather_refit", msg, msg_sz);
    node->raycast_f32 =
        make_geom_pso(dev, lib, @"geom_raycast_f32", msg, msg_sz);
    node->anyhit_f32 =
        make_geom_pso(dev, lib, @"geom_anyhit_f32", msg, msg_sz);
    node->point_nn_f32 =
        make_geom_pso(dev, lib, @"geom_point_nn_f32", msg, msg_sz);
    node->radius_count_f32 =
        make_geom_pso(dev, lib, @"geom_radius_count_f32", msg, msg_sz);
    node->icp_accum_f32 =
        make_geom_pso(dev, lib, @"geom_icp_accum_f32", msg, msg_sz);
    node->icp_shift_p0 =
        make_geom_pso(dev, lib, @"geom_icp_shift_p0", msg, msg_sz);

    const int ok = (node->bvh_bounds_part != nil &&
                    node->bvh_bounds_fin != nil &&
                    node->bvh_morton_hist0 != nil &&
                    node->sort_hist_4k != nil &&
                    node->sort_scan_chunks != nil &&
                    node->sort_scan_global != nil &&
                    node->sort_scatter_4k_kv != nil &&
                    node->bvh_karras_topo != nil &&
                    node->bvh_zero_visit != nil &&
                    node->bvh_gather_refit != nil &&
                    node->raycast_f32 != nil && node->anyhit_f32 != nil &&
                    node->point_nn_f32 != nil &&
                    node->radius_count_f32 != nil &&
                    node->icp_accum_f32 != nil && node->icp_shift_p0 != nil);
    if (!ok) {
        clear_geom_cache(node);
        free(node);
        pthread_mutex_unlock(&g_geom_cache_lock);
        return NULL;
    }

    node->next = g_geom_cache_head;
    g_geom_cache_head = node;
    pthread_mutex_unlock(&g_geom_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    GSC_PRIV_PART_MIN = 0,  // bounds part_min
    GSC_PRIV_PART_MAX = 1,  // bounds part_max
    GSC_PRIV_PART_ERR = 2,  // bounds part_err
    GSC_PRIV_K0 = 3,        // radix keys 0
    GSC_PRIV_K1 = 4,        // radix keys 1
    GSC_PRIV_V0 = 5,        // radix vals 0
    GSC_PRIV_TH = 6,        // tile histograms
    GSC_PRIV_CS = 7,        // chunk sums
    GSC_PRIV_VISIT = 8,     // bottom-up refit atomic visit counters
    GSC_PRIV_DUMMY_OUT = 9, // per-slot writable sink (never handle-shared!)
    GSC_PRIV_COUNT = 10
};

enum {
    GSC_SH_META = 0, // gpu_scene_meta / shift_p0
    GSC_SH_ICP = 1,  // gpu_icp_part_m[GEOM_ICP_MAX_TG]
    GSC_SH_COUNT = 2
};

@interface BmGeomScratch : NSObject {
  @public
    id<MTLBuffer> _priv[GSC_PRIV_COUNT];
    id<MTLBuffer> _shared[GSC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmGeomScratch
- (void)dealloc
{
    for (int i = 0; i < GSC_PRIV_COUNT; i++) {
        _priv[i] = nil;
    }
    for (int i = 0; i < GSC_SH_COUNT; i++) {
        _shared[i] = nil;
    }
}
@end

static int ensure_g_priv(BmGeomScratch *sc, id<MTLDevice> dev, int slot,
                         size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_priv[slot] == nil || sc->_priv[slot].length < need) {
        sc->_priv[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModePrivate];
    }
    return sc->_priv[slot] != nil;
}

static int ensure_g_shared(BmGeomScratch *sc, id<MTLDevice> dev, int slot,
                           size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_shared[slot] == nil || sc->_shared[slot].length < need) {
        sc->_shared[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModeShared];
    }
    return sc->_shared[slot] != nil;
}

@interface BmGeomScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmGeomScratch *> *_slots;
}
- (BmGeomScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmGeomScratch *)sc;
@end

@implementation BmGeomScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] init];
    }
    return self;
}

- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}

- (BmGeomScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmGeomScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmGeomScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmGeomScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}

- (void)recycle:(BmGeomScratch *)sc
{
    if (sc == nil) {
        return;
    }
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) {
        [_slots addObject:sc];
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Engine & BVH Handles, Synchronization, & Adaptive Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    GEOM_OP_RAYCAST = 0,
    GEOM_OP_ANYHIT = 1,
    GEOM_OP_POINT_NN = 2,
    GEOM_OP_RADIUS = 3,
    GEOM_OP_ICP = 4,
    GEOM_OP_COUNT = 5
};

typedef struct geom_hetero_state {
    double gpu_frac;
    uint64_t shape_key;
    uint32_t calls;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} geom_hetero_state;

struct bm_gpu_geom {
    bm_geom_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    geom_gpu_cache *cache;

    BmGeomScratch *sync_scratch;
    BmGeomScratchPool *encode_pool;

    float user_split_frac;
    geom_hetero_state hetero[GEOM_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_geom_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static geom_gpu_cache *lazy_cache_build(bm_gpu_geom *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    geom_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_geom_build_lock);
    if (c->cache == NULL) {
        geom_gpu_cache *built = get_geom_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    geom_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_geom_build_lock);
    return out;
}

static geom_gpu_cache *lazy_cache_get(const bm_gpu_geom *ctx_in)
{
    return lazy_cache_build((bm_gpu_geom *)ctx_in, NULL, 0u);
}

struct bm_gpu_geom_bvh {
    id<MTLDevice> dev;
    bm_geom_bvh_desc desc;
    uint32_t n_prims;
    uint32_t n_nodes;
    uint32_t leaf_size;
    uint32_t vertex_stride;
    bm_geom_aabb root_aabb;

    // Immutable private GPU BVH storage (nil when built under BM_GEOM_CPU).
    id<MTLBuffer> gpu_nodes;
    id<MTLBuffer> gpu_leaf_parent;
    id<MTLBuffer> gpu_s2o;
    id<MTLBuffer> gpu_tris;
    id<MTLBuffer> gpu_pts;
    id<MTLBuffer> gpu_meta;

    // Paired CPU BVH (NULL when built GPU-only or from private buffers).
    bm_cpu_geom_bvh *cpu_bvh;
};

static bm_status wait_event_spin(bm_gpu_geom *ctx, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + GEOM_GPU_SPIN_TIMEOUT_NS;
    while (ctx->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_geom *ctx,
                                        id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        if (gpu_ns_out != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime;
            const CFTimeInterval ge = cb.GPUEndTime;
            *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
        return BM_OK;
    }
    const uint64_t sig = ++ctx->signal;
    [cb encodeSignalEvent:ctx->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(ctx, sig);
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return st;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) {
        return;
    }
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * GEOM_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = GEOM_HETERO_RATE_WEIGHT * cur +
                (1.0 - GEOM_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > GEOM_HETERO_OVERHEAD_CAP_NS) {
        return;
    }
    const double cur = (double)ns;
    if (*slot <= 0.0 || cur < (*slot) / GEOM_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = GEOM_HETERO_RATE_WEIGHT * cur +
                (1.0 - GEOM_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static double hetero_pick_frac_locked(bm_gpu_geom *ctx, int op, uint64_t key,
                                      double default_frac, int *cal_wait_out)
{
    geom_hetero_state *hs = &ctx->hetero[op];
    if (hs->shape_key != key) {
        hs->shape_key = key;
        hs->calls = 0u;
        hs->gpu_rate = 0.0;
        hs->cpu_rate = 0.0;
        hs->gpu_launch_ns = 0.0;
        hs->gpu_frac = default_frac;
    }
    if (ctx->user_split_frac > 0.0f) {
        *cal_wait_out = 0;
        return (double)ctx->user_split_frac;
    }
    // Shape-key-aware calibration: waitUntilCompleted on calls 0..3 so
    // GPUStartTime/GPUEndTime are guaranteed populated before updating rates.
    *cal_wait_out = (hs->calls < GEOM_HETERO_CAL_CALLS) ? 1 : 0;
    return hs->gpu_frac;
}

static void hetero_record_locked(bm_gpu_geom *ctx, int op, uint64_t key,
                                 double total_work, double gpu_work,
                                 double cpu_work, uint64_t commit_ns,
                                 id<MTLCommandBuffer> cb, uint64_t cpu_dur_ns,
                                 uint64_t gpu_wall_ns, int did_wait_ts)
{
    geom_hetero_state *hs = &ctx->hetero[op];
    if (hs->shape_key != key) {
        return;
    }
    hs->calls++;
    if (ctx->user_split_frac > 0.0f) {
        return;
    }
    if (cpu_dur_ns > 0ull && cpu_work > 0.0) {
        update_rate(&hs->cpu_rate, cpu_work, cpu_dur_ns);
    }
    int solved_from_rates = 0;
    if (did_wait_ts && cb != nil) {
        const uint64_t gs = host_sec_ns(cb.GPUStartTime);
        const uint64_t ge = host_sec_ns(cb.GPUEndTime);
        if (ge > gs && gs > 0ull && gpu_work > 0.0) {
            update_rate(&hs->gpu_rate, gpu_work, ge - gs);
            if (gs > commit_ns) {
                update_latency(&hs->gpu_launch_ns, gs - commit_ns);
            }
        }
        solved_from_rates = 1;
    } else if (gpu_wall_ns > 0ull && gpu_work > 0.0) {
        // Steady-state closed-loop control without waitUntilCompleted:
        // gpu_wall_ns = w1 - c0, cpu_dur_ns = c1 - c0, spin_ns = w1 - c1.
        if (gpu_wall_ns > cpu_dur_ns + 25000ull) {
            // GPU finished strictly after CPU -> gpu_wall_ns is true GPU wall.
            const uint64_t launch = (uint64_t)hs->gpu_launch_ns;
            const uint64_t g_exec =
                (gpu_wall_ns > launch + 10000ull) ? (gpu_wall_ns - launch)
                                                  : (gpu_wall_ns / 2ull);
            update_rate(&hs->gpu_rate, gpu_work, g_exec);
            solved_from_rates = 1;
        } else if (gpu_wall_ns <= cpu_dur_ns + 10000ull &&
                   cpu_dur_ns > 150000ull) {
            // GPU already finished before CPU -> shift work toward GPU so
            // cold-start calibration cannot trap steady-state throughput.
            double f = hs->gpu_frac + 0.035;
            if (f > GEOM_HETERO_MAX_FRAC) {
                f = GEOM_HETERO_MAX_FRAC;
            }
            hs->gpu_frac = f;
            const double est_exec =
                fmax((double)cpu_dur_ns - hs->gpu_launch_ns, 10000.0);
            const double lb_rate = gpu_work / est_exec;
            if (lb_rate > hs->gpu_rate) {
                hs->gpu_rate = lb_rate;
            }
            return;
        }
    }
    if (solved_from_rates && hs->gpu_rate > 0.0 && hs->cpu_rate > 0.0 &&
        total_work > 0.0) {
        // Equalize completion time: launch_ns + f*W/r_g = (1-f)*W/r_c
        const double inv_g = 1.0 / hs->gpu_rate;
        const double inv_c = 1.0 / hs->cpu_rate;
        double f = (total_work * inv_c - hs->gpu_launch_ns) /
                   (total_work * (inv_g + inv_c));
        if (f < GEOM_HETERO_MIN_FRAC) {
            f = GEOM_HETERO_MIN_FRAC;
        }
        if (f > GEOM_HETERO_MAX_FRAC) {
            f = GEOM_HETERO_MAX_FRAC;
        }
        if (fabs(f - hs->gpu_frac) > GEOM_HETERO_HYSTERESIS) {
            hs->gpu_frac = f;
        }
    }
}

static bm_status geom_input_bytes(const bm_geom_bvh_desc *desc,
                                  size_t *geom_bytes_out,
                                  size_t *idx_bytes_out,
                                  size_t *geom_align_out)
{
    const uint32_t n = desc->n_prims;
    size_t gb = 0u;
    size_t ib = 0u;
    size_t ga = 4u;
    if (desc->kind == BM_GEOM_PRIM_TRIS) {
        if (mul_sz_ovf((size_t)n, sizeof(bm_geom_tri), &gb)) {
            return BM_ERR_RANGE;
        }
        ga = 4u;
    } else if (desc->kind == BM_GEOM_PRIM_INDEXED_TRIS) {
        const size_t vs =
            desc->vertex_stride == 0u ? 3u : (size_t)desc->vertex_stride;
        if (mul_sz_ovf((size_t)desc->n_vertices, vs * sizeof(float), &gb) ||
            mul_sz_ovf((size_t)n, 3u * sizeof(uint32_t), &ib)) {
            return BM_ERR_RANGE;
        }
        ga = (vs == 4u) ? 16u : 4u;
    } else if (desc->kind == BM_GEOM_PRIM_POINTS_F3) {
        if (mul_sz_ovf((size_t)n, 3u * sizeof(float), &gb)) {
            return BM_ERR_RANGE;
        }
        ga = 4u;
    } else if (desc->kind == BM_GEOM_PRIM_POINTS_F4) {
        if (mul_sz_ovf((size_t)n, sizeof(bm_geom_vec4f), &gb)) {
            return BM_ERR_RANGE;
        }
        ga = 16u;
    } else {
        return BM_ERR_ARG;
    }
    *geom_bytes_out = gb;
    *idx_bytes_out = ib;
    *geom_align_out = ga;
    return BM_OK;
}

static void fill_gpu_bvh_info(const bm_gpu_geom_bvh *bvh, double gpu_ns,
                              bm_geom_info *info)
{
    if (info == NULL) {
        return;
    }
    memset(info, 0, sizeof *info);
    info->gpu_ns = gpu_ns;
    info->n_prims = bvh->n_prims;
    info->n_nodes = bvh->n_nodes;
    info->leaf_size = bvh->leaf_size;
    info->root_aabb = bvh->root_aabb;
}

// ---------------------------------------------------------------------------
// Context Creation, Destruction, & Split Override
// ---------------------------------------------------------------------------

bm_status bm_gpu_geom_create(void *device, void *queue, bm_geom_mode mode,
                             bm_gpu_geom **out, char *message,
                             size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "out pointer is NULL");
        return BM_ERR_ARG;
    }
    if (mode != BM_GEOM_AUTO && mode != BM_GEOM_GPU && mode != BM_GEOM_CPU &&
        mode != BM_GEOM_HETERO) {
        set_msg(message, message_size, "invalid bm_geom_mode");
        return BM_ERR_ARG;
    }

    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
    if (dev != nil && q != nil && q.device != dev) {
        set_msg(message, message_size, "command queue device mismatch");
        return BM_ERR_ARG;
    }
    if (dev == nil && q != nil) {
        dev = q.device;
    }
    if (dev == nil) {
        dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
    }
    if (q == nil) {
        q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "failed to create command queue");
            return BM_ERR_METAL;
        }
    }


    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (ev == nil) {
        set_msg(message, message_size, "failed to create MTLSharedEvent");
        return BM_ERR_METAL;
    }

    BmGeomScratch *sync_sc = [[BmGeomScratch alloc] init];
    BmGeomScratchPool *pool = [[BmGeomScratchPool alloc] init];
    if (sync_sc == nil || pool == nil) {
        set_msg(message, message_size, "failed to allocate scratch pool");
        return BM_ERR_MEMORY;
    }

    bm_gpu_geom *ctx = (bm_gpu_geom *)calloc(1u, sizeof(bm_gpu_geom));
    if (ctx == NULL) {
        set_msg(message, message_size, "out of memory allocating bm_gpu_geom");
        return BM_ERR_MEMORY;
    }
    ctx->mode = mode;
    ctx->dev = dev;
    ctx->queue = q;
    ctx->event = ev;
    ctx->signal = 0ull;
    ctx->sync_scratch = sync_sc;
    ctx->encode_pool = pool;
    ctx->user_split_frac = 0.0f;
    pthread_mutex_init(&ctx->lock, NULL);

    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_GEOM_CPU && mode != BM_GEOM_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_geom_free(ctx);
        return BM_ERR_METAL;
    }
    *out = ctx;
    return BM_OK;
}

void bm_gpu_geom_free(bm_gpu_geom *ctx)
{
    if (ctx == NULL) {
        return;
    }
    pthread_mutex_destroy(&ctx->lock);
    ctx->dev = nil;
    ctx->queue = nil;
    ctx->event = nil;
    ctx->sync_scratch = nil;
    ctx->encode_pool = nil;
    free(ctx);
}

bm_status bm_gpu_geom_set_split(bm_gpu_geom *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac > 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = (gpu_frac <= 0.0f) ? 0.0f : gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// GPU LBVH Build, Rebuild, & Refit Encoding
// ---------------------------------------------------------------------------

static void compute_sort_chunks(uint32_t num_tiles, uint32_t *tpc_out,
                                uint32_t *nchunks_out)
{
    uint32_t nchunks = (num_tiles < 32u) ? num_tiles : 32u;
    if (nchunks == 0u) {
        nchunks = 1u;
    }
    uint32_t tpc = (num_tiles + nchunks - 1u) / nchunks;
    nchunks = (num_tiles + tpc - 1u) / tpc;
    *tpc_out = tpc;
    *nchunks_out = nchunks;
}

static bm_status encode_gpu_bvh_build(bm_gpu_geom *ctx,
                                      id<MTLCommandBuffer> cb,
                                      bm_gpu_geom_bvh *bvh,
                                      id<MTLBuffer> geom_buf, size_t geom_off,
                                      id<MTLBuffer> idx_buf, size_t idx_off,
                                      BmGeomScratch *sc)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t n = bvh->n_prims;
    const uint32_t n_nodes = bvh->n_nodes;
    const uint32_t ntg_bounds =
        (n < GEOM_BOUNDS_MAX_TG) ? n : GEOM_BOUNDS_MAX_TG;
    const uint32_t num_tiles = (n + GEOM_SORT_TILE - 1u) / GEOM_SORT_TILE;
    uint32_t tpc = 1u, nchunks = 1u;
    compute_sort_chunks(num_tiles, &tpc, &nchunks);

    // Multi-grid scratch sizing: every reused slot sized to max across passes.
    if (!ensure_g_priv(sc, ctx->dev, GSC_PRIV_PART_MIN,
                       (size_t)ntg_bounds * 16u) ||
        !ensure_g_priv(sc, ctx->dev, GSC_PRIV_PART_MAX,
                       (size_t)ntg_bounds * 16u) ||
        !ensure_g_priv(sc, ctx->dev, GSC_PRIV_PART_ERR,
                       (size_t)ntg_bounds * 4u) ||
        !ensure_g_priv(sc, ctx->dev, GSC_PRIV_K0, (size_t)n * 4u) ||
        !ensure_g_priv(sc, ctx->dev, GSC_PRIV_K1, (size_t)n * 4u) ||
        !ensure_g_priv(sc, ctx->dev, GSC_PRIV_V0, (size_t)n * 4u) ||
        !ensure_g_priv(sc, ctx->dev, GSC_PRIV_TH,
                       (size_t)num_tiles * 256u * 4u) ||
        !ensure_g_priv(sc, ctx->dev, GSC_PRIV_CS,
                       (size_t)nchunks * 256u * 4u) ||
        !ensure_g_priv(sc, ctx->dev, GSC_PRIV_VISIT,
                       (size_t)(n_nodes > 0u ? n_nodes : 1u) * 4u) ||
        !ensure_g_priv(sc, ctx->dev, GSC_PRIV_DUMMY_OUT, 64u)) {
        return BM_ERR_MEMORY;
    }

    id<MTLBuffer> idx_bind = (idx_buf != nil) ? idx_buf : sc->_priv[GSC_PRIV_DUMMY_OUT];
    size_t idx_bind_off = (idx_buf != nil) ? idx_off : 0u;
    id<MTLBuffer> tri_bind =
        (bvh->gpu_tris != nil) ? bvh->gpu_tris : sc->_priv[GSC_PRIV_DUMMY_OUT];
    id<MTLBuffer> pt_bind =
        (bvh->gpu_pts != nil) ? bvh->gpu_pts : sc->_priv[GSC_PRIV_DUMMY_OUT];
    id<MTLBuffer> node_bind =
        (bvh->gpu_nodes != nil) ? bvh->gpu_nodes : sc->_priv[GSC_PRIV_DUMMY_OUT];
    id<MTLBuffer> lp_bind = (bvh->gpu_leaf_parent != nil)
                                ? bvh->gpu_leaf_parent
                                : sc->_priv[GSC_PRIV_DUMMY_OUT];

    gpu_bvh_build_p bp = {
        .n_prims = n,
        .n_verts = bvh->desc.n_vertices,
        .vstride = bvh->vertex_stride,
        .kind = (uint32_t)bvh->desc.kind,
        .leaf_size = bvh->leaf_size,
        .ntg_bounds = ntg_bounds,
        .num_tiles = num_tiles,
        .pad0 = 0u,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    geom_gpu_cache *ca = lazy_cache_get(ctx);

    // 1. Scene centroid bounds + finite/index validation.
    if (ca->bvh_bounds_part.maxTotalThreadsPerThreadgroup < 256u) {
        [enc endEncoding];
        return BM_ERR_UNSUPPORTED;
    }
    [enc setComputePipelineState:ca->bvh_bounds_part];
    [enc setBuffer:geom_buf offset:geom_off atIndex:0];
    [enc setBuffer:idx_bind offset:idx_bind_off atIndex:1];
    [enc setBuffer:sc->_priv[GSC_PRIV_PART_MIN] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[GSC_PRIV_PART_MAX] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[GSC_PRIV_PART_ERR] offset:0 atIndex:4];
    [enc setBytes:&bp length:sizeof bp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ntg_bounds, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

    [enc setComputePipelineState:ca->bvh_bounds_fin];
    [enc setBuffer:sc->_priv[GSC_PRIV_PART_MIN] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[GSC_PRIV_PART_MAX] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[GSC_PRIV_PART_ERR] offset:0 atIndex:2];
    [enc setBuffer:bvh->gpu_meta offset:0 atIndex:3];
    [enc setBytes:&bp length:sizeof bp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    if (n > 1u) {
        if (ca->bvh_morton_hist0.maxTotalThreadsPerThreadgroup < 256u ||
            ca->sort_hist_4k.maxTotalThreadsPerThreadgroup < 256u ||
            ca->sort_scan_chunks.maxTotalThreadsPerThreadgroup < 256u ||
            ca->sort_scan_global.maxTotalThreadsPerThreadgroup < 256u ||
            ca->sort_scatter_4k_kv.maxTotalThreadsPerThreadgroup < 256u) {
            [enc endEncoding];
            return BM_ERR_UNSUPPORTED;
        }
        // 2. Fused 30-bit Morton generation + Pass-0 8-bit tile histogram.
        [enc setComputePipelineState:ca->bvh_morton_hist0];
        [enc setBuffer:geom_buf offset:geom_off atIndex:0];
        [enc setBuffer:idx_bind offset:idx_bind_off atIndex:1];
        [enc setBuffer:bvh->gpu_meta offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[GSC_PRIV_K0] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[GSC_PRIV_TH] offset:0 atIndex:4];
        [enc setBytes:&bp length:sizeof bp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

        // 3. 4-pass 8-bit tile-major LSD radix sort (30 bits: shifts 0,8,16,24)
        //    Pass 0: K0,(gen) -> K1,V0
        //    Pass 1: K1,V0    -> K0,s2o
        //    Pass 2: K0,s2o   -> K1,V0
        //    Pass 3: K1,V0    -> K0,s2o  (final sorted keys in K0, vals in s2o!)
        id<MTLBuffer> k_bufs[2] = {sc->_priv[GSC_PRIV_K0],
                                   sc->_priv[GSC_PRIV_K1]};
        id<MTLBuffer> v_bufs[2] = {bvh->gpu_s2o, sc->_priv[GSC_PRIV_V0]};
        for (uint32_t pass = 0u; pass < 4u; pass++) {
            const uint32_t src_i = pass & 1u;
            const uint32_t dst_i = src_i ^ 1u;
            gpu_sort_p sp = {
                .n = n,
                .num_tiles = num_tiles,
                .tiles_per_chunk = tpc,
                .num_chunks = nchunks,
                .shift = pass * 8u,
                .gen_idx = (pass == 0u) ? 1u : 0u,
                .pad0 = 0u,
                .pad1 = 0u,
            };
            if (pass > 0u) {
                [enc setComputePipelineState:ca->sort_hist_4k];
                [enc setBuffer:k_bufs[src_i] offset:0 atIndex:0];
                [enc setBuffer:sc->_priv[GSC_PRIV_TH] offset:0 atIndex:1];
                [enc setBytes:&sp length:sizeof sp atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
            }
            [enc setComputePipelineState:ca->sort_scan_chunks];
            [enc setBuffer:sc->_priv[GSC_PRIV_TH] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[GSC_PRIV_CS] offset:0 atIndex:1];
            [enc setBytes:&sp length:sizeof sp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(nchunks, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

            [enc setComputePipelineState:ca->sort_scan_global];
            [enc setBuffer:sc->_priv[GSC_PRIV_CS] offset:0 atIndex:0];
            [enc setBytes:&sp length:sizeof sp atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

            [enc setComputePipelineState:ca->sort_scatter_4k_kv];
            [enc setBuffer:k_bufs[src_i] offset:0 atIndex:0];
            [enc setBuffer:v_bufs[src_i] offset:0 atIndex:1];
            [enc setBuffer:k_bufs[dst_i] offset:0 atIndex:2];
            [enc setBuffer:v_bufs[dst_i] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[GSC_PRIV_TH] offset:0 atIndex:4];
            [enc setBuffer:sc->_priv[GSC_PRIV_CS] offset:0 atIndex:5];
            [enc setBytes:&sp length:sizeof sp atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
        }

        // 4. Parallel Karras 2012 binary radix-tree topology + zero visit[].
        [enc setComputePipelineState:ca->bvh_karras_topo];
        [enc setBuffer:sc->_priv[GSC_PRIV_K0] offset:0 atIndex:0];
        [enc setBuffer:node_bind offset:0 atIndex:1];
        [enc setBuffer:lp_bind offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[GSC_PRIV_VISIT] offset:0 atIndex:3];
        [enc setBytes:&bp length:sizeof bp atIndex:4];
        const uint32_t tg_k = align_tg_simd(ca->bvh_karras_topo, 256u);
        const uint32_t g_k = (n_nodes + tg_k - 1u) / tg_k;
        [enc dispatchThreadgroups:MTLSizeMake(g_k, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_k, 1, 1)];
    }

    // 5. Fused primitive gather + L2-coherent bottom-up atomic AABB refit.
    [enc setComputePipelineState:ca->bvh_gather_refit];
    [enc setBuffer:geom_buf offset:geom_off atIndex:0];
    [enc setBuffer:idx_bind offset:idx_bind_off atIndex:1];
    [enc setBuffer:bvh->gpu_s2o offset:0 atIndex:2];
    [enc setBuffer:lp_bind offset:0 atIndex:3];
    [enc setBuffer:node_bind offset:0 atIndex:4];
    [enc setBuffer:sc->_priv[GSC_PRIV_VISIT] offset:0 atIndex:5];
    [enc setBuffer:tri_bind offset:0 atIndex:6];
    [enc setBuffer:pt_bind offset:0 atIndex:7];
    [enc setBuffer:bvh->gpu_meta offset:0 atIndex:8];
    [enc setBytes:&bp length:sizeof bp atIndex:9];
    const uint32_t tg_r = align_tg_simd(ca->bvh_gather_refit, 256u);
    const uint32_t g_r = (n + tg_r - 1u) / tg_r;
    [enc dispatchThreadgroups:MTLSizeMake(g_r, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_r, 1, 1)];

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_gpu_bvh_refit(bm_gpu_geom *ctx,
                                      id<MTLCommandBuffer> cb,
                                      bm_gpu_geom_bvh *bvh,
                                      id<MTLBuffer> geom_buf, size_t geom_off,
                                      id<MTLBuffer> idx_buf, size_t idx_off,
                                      BmGeomScratch *sc)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t n = bvh->n_prims;
    const uint32_t n_nodes = bvh->n_nodes;
    if (!ensure_g_priv(sc, ctx->dev, GSC_PRIV_VISIT,
                       (size_t)(n_nodes > 0u ? n_nodes : 1u) * 4u) ||
        !ensure_g_priv(sc, ctx->dev, GSC_PRIV_DUMMY_OUT, 64u)) {
        return BM_ERR_MEMORY;
    }

    id<MTLBuffer> idx_bind = (idx_buf != nil) ? idx_buf : sc->_priv[GSC_PRIV_DUMMY_OUT];
    size_t idx_bind_off = (idx_buf != nil) ? idx_off : 0u;
    id<MTLBuffer> tri_bind =
        (bvh->gpu_tris != nil) ? bvh->gpu_tris : sc->_priv[GSC_PRIV_DUMMY_OUT];
    id<MTLBuffer> pt_bind =
        (bvh->gpu_pts != nil) ? bvh->gpu_pts : sc->_priv[GSC_PRIV_DUMMY_OUT];
    id<MTLBuffer> node_bind =
        (bvh->gpu_nodes != nil) ? bvh->gpu_nodes : sc->_priv[GSC_PRIV_DUMMY_OUT];
    id<MTLBuffer> lp_bind = (bvh->gpu_leaf_parent != nil)
                                ? bvh->gpu_leaf_parent
                                : sc->_priv[GSC_PRIV_DUMMY_OUT];

    gpu_bvh_build_p bp = {
        .n_prims = n,
        .n_verts = bvh->desc.n_vertices,
        .vstride = bvh->vertex_stride,
        .kind = (uint32_t)bvh->desc.kind,
        .leaf_size = bvh->leaf_size,
        .ntg_bounds = 1u,
        .num_tiles = 1u,
        .pad0 = 0u,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    geom_gpu_cache *ca = lazy_cache_get(ctx);

    if (n_nodes > 0u) {
        [enc setComputePipelineState:ca->bvh_zero_visit];
        [enc setBuffer:sc->_priv[GSC_PRIV_VISIT] offset:0 atIndex:0];
        [enc setBytes:&bp length:sizeof bp atIndex:1];
        const uint32_t tg_z = align_tg_simd(ca->bvh_zero_visit, 256u);
        const uint32_t g_z = (n_nodes + tg_z - 1u) / tg_z;
        [enc dispatchThreadgroups:MTLSizeMake(g_z, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_z, 1, 1)];
    }

    [enc setComputePipelineState:ca->bvh_gather_refit];
    [enc setBuffer:geom_buf offset:geom_off atIndex:0];
    [enc setBuffer:idx_bind offset:idx_bind_off atIndex:1];
    [enc setBuffer:bvh->gpu_s2o offset:0 atIndex:2];
    [enc setBuffer:lp_bind offset:0 atIndex:3];
    [enc setBuffer:node_bind offset:0 atIndex:4];
    [enc setBuffer:sc->_priv[GSC_PRIV_VISIT] offset:0 atIndex:5];
    [enc setBuffer:tri_bind offset:0 atIndex:6];
    [enc setBuffer:pt_bind offset:0 atIndex:7];
    [enc setBuffer:bvh->gpu_meta offset:0 atIndex:8];
    [enc setBytes:&bp length:sizeof bp atIndex:9];
    const uint32_t tg_r = align_tg_simd(ca->bvh_gather_refit, 256u);
    const uint32_t g_r = (n + tg_r - 1u) / tg_r;
    [enc dispatchThreadgroups:MTLSizeMake(g_r, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_r, 1, 1)];

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_geom_bvh_create(bm_gpu_geom *ctx, const bm_geom_bvh_desc *desc,
                                 void *geom_buf_p, void *indices_buf_p,
                                 bm_gpu_geom_bvh **out, bm_geom_info *info)
{
    if (ctx == NULL || out == NULL || geom_buf_p == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_geom_bvh_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (desc->kind == BM_GEOM_PRIM_INDEXED_TRIS && indices_buf_p == NULL) {
        return BM_ERR_ARG;
    }

    size_t g_bytes = 0u, i_bytes = 0u, g_align = 4u;
    st = geom_input_bytes(desc, &g_bytes, &i_bytes, &g_align);
    if (st != BM_OK) {
        return st;
    }

    id<MTLBuffer> geom_buf = (__bridge id<MTLBuffer>)geom_buf_p;
    id<MTLBuffer> idx_buf = (__bridge id<MTLBuffer>)indices_buf_p;
    if (!check_buf_range(geom_buf, ctx->dev, 0u, g_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (desc->kind == BM_GEOM_PRIM_INDEXED_TRIS &&
        !check_buf_range(idx_buf, ctx->dev, 0u, i_bytes, 4u)) {
        return BM_ERR_ARG;
    }

    const int any_priv =
        is_buf_private(geom_buf) ||
        (desc->kind == BM_GEOM_PRIM_INDEXED_TRIS && is_buf_private(idx_buf));
    if ((ctx->mode == BM_GEOM_CPU || ctx->mode == BM_GEOM_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const int need_gpu = (ctx->mode != BM_GEOM_CPU);
    const int need_cpu =
        (ctx->mode == BM_GEOM_CPU || ctx->mode == BM_GEOM_HETERO ||
         (ctx->mode == BM_GEOM_AUTO && !any_priv));

    const uint32_t n = desc->n_prims;
    const uint32_t n_nodes = (n > 1u) ? (n - 1u) : 0u;
    const uint32_t lsz =
        (desc->leaf_size != 0u)
            ? desc->leaf_size
            : (is_tri_kind(desc->kind) ? GEOM_DEFAULT_TRI_LEAF
                                       : GEOM_DEFAULT_PT_LEAF);
    const uint32_t vstride =
        (desc->kind == BM_GEOM_PRIM_INDEXED_TRIS)
            ? (desc->vertex_stride == 0u ? 3u : desc->vertex_stride)
            : 0u;

    bm_gpu_geom_bvh *bvh =
        (bm_gpu_geom_bvh *)calloc(1u, sizeof(bm_gpu_geom_bvh));
    if (bvh == NULL) {
        return BM_ERR_MEMORY;
    }
    bvh->dev = ctx->dev;
    bvh->desc = *desc;
    bvh->n_prims = n;
    bvh->n_nodes = n_nodes;
    bvh->leaf_size = lsz;
    bvh->vertex_stride = vstride;

    if (need_gpu) {
        bvh->gpu_s2o = [ctx->dev
            newBufferWithLength:(size_t)n * sizeof(uint32_t)
                        options:MTLResourceStorageModePrivate];
        bvh->gpu_meta = [ctx->dev
            newBufferWithLength:sizeof(gpu_scene_meta)
                        options:MTLResourceStorageModeShared];
        if (n_nodes > 0u) {
            bvh->gpu_nodes = [ctx->dev
                newBufferWithLength:(size_t)n_nodes * 64u
                            options:MTLResourceStorageModePrivate];
            bvh->gpu_leaf_parent = [ctx->dev
                newBufferWithLength:(size_t)n * sizeof(uint32_t)
                            options:MTLResourceStorageModePrivate];
        }
        if (is_tri_kind(desc->kind)) {
            bvh->gpu_tris = [ctx->dev
                newBufferWithLength:(size_t)n * 48u
                            options:MTLResourceStorageModePrivate];
        } else {
            bvh->gpu_pts = [ctx->dev
                newBufferWithLength:(size_t)n * 16u
                            options:MTLResourceStorageModePrivate];
        }
        if (bvh->gpu_s2o == nil || bvh->gpu_meta == nil ||
            (n_nodes > 0u &&
             (bvh->gpu_nodes == nil || bvh->gpu_leaf_parent == nil)) ||
            (is_tri_kind(desc->kind) && bvh->gpu_tris == nil) ||
            (is_point_kind(desc->kind) && bvh->gpu_pts == nil)) {
            bm_gpu_geom_bvh_free(bvh);
            return BM_ERR_MEMORY;
        }
    }

    double gpu_ns = 0.0;
    if (need_gpu && need_cpu) {
        // Overlap GPU private BVH construction with 10-core CPU paired build.
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            bm_gpu_geom_bvh_free(bvh);
            return BM_ERR_METAL;
        }
        st = encode_gpu_bvh_build(ctx, cb, bvh, geom_buf, 0u, idx_buf, 0u,
                                  ctx->sync_scratch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            bm_gpu_geom_bvh_free(bvh);
            return st;
        }
        const int want_ts = (info != NULL);
        uint64_t sig = 0ull;
        if (!want_ts) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        [cb commit];

        bm_status cpu_st = bm_cpu_geom_bvh_create(
            desc, geom_buf.contents,
            idx_buf != nil ? (const uint32_t *)idx_buf.contents : NULL,
            &bvh->cpu_bvh, NULL);

        bm_status gpu_st = BM_OK;
        if (want_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            } else {
                const CFTimeInterval gs = cb.GPUStartTime;
                const CFTimeInterval ge = cb.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_st = wait_event_spin(ctx, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        const gpu_scene_meta *meta =
            (const gpu_scene_meta *)bvh->gpu_meta.contents;
        const uint32_t err_r = meta->err_range;
        const uint32_t err_nf = meta->err_nonfinite;
        if (gpu_st == BM_OK && err_r == 0u && err_nf == 0u) {
            for (int a = 0; a < 3; a++) {
                bvh->root_aabb.bmin[a] = meta->root_min[a];
                bvh->root_aabb.bmax[a] = meta->root_max[a];
            }
        }
        pthread_mutex_unlock(&ctx->lock);

        if (cpu_st != BM_OK) {
            bm_gpu_geom_bvh_free(bvh);
            return cpu_st;
        }
        if (gpu_st != BM_OK) {
            bm_gpu_geom_bvh_free(bvh);
            return gpu_st;
        }
        if (err_r != 0u) {
            bm_gpu_geom_bvh_free(bvh);
            return BM_ERR_RANGE;
        }
        if (err_nf != 0u) {
            bm_gpu_geom_bvh_free(bvh);
            return BM_ERR_NONFINITE;
        }
    } else if (need_gpu) {
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            bm_gpu_geom_bvh_free(bvh);
            return BM_ERR_METAL;
        }
        st = encode_gpu_bvh_build(ctx, cb, bvh, geom_buf, 0u, idx_buf, 0u,
                                  ctx->sync_scratch);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
        }
        const gpu_scene_meta *meta =
            (const gpu_scene_meta *)bvh->gpu_meta.contents;
        const uint32_t err_r = meta->err_range;
        const uint32_t err_nf = meta->err_nonfinite;
        if (st == BM_OK && err_r == 0u && err_nf == 0u) {
            for (int a = 0; a < 3; a++) {
                bvh->root_aabb.bmin[a] = meta->root_min[a];
                bvh->root_aabb.bmax[a] = meta->root_max[a];
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) {
            bm_gpu_geom_bvh_free(bvh);
            return st;
        }
        if (err_r != 0u) {
            bm_gpu_geom_bvh_free(bvh);
            return BM_ERR_RANGE;
        }
        if (err_nf != 0u) {
            bm_gpu_geom_bvh_free(bvh);
            return BM_ERR_NONFINITE;
        }
    } else {
        st = bm_cpu_geom_bvh_create(
            desc, geom_buf.contents,
            idx_buf != nil ? (const uint32_t *)idx_buf.contents : NULL,
            &bvh->cpu_bvh, NULL);
        if (st != BM_OK) {
            bm_gpu_geom_bvh_free(bvh);
            return st;
        }
        bm_cpu_geom_bvh_get_root_aabb(bvh->cpu_bvh, &bvh->root_aabb);
    }

    fill_gpu_bvh_info(bvh, gpu_ns, info);
    *out = bvh;
    return BM_OK;
}

bm_status bm_gpu_geom_bvh_rebuild(bm_gpu_geom *ctx, bm_gpu_geom_bvh *bvh,
                                  void *geom_buf_p, void *indices_buf_p,
                                  bm_geom_info *info)
{
    if (ctx == NULL || bvh == NULL || bvh->dev != ctx->dev ||
        geom_buf_p == NULL) {
        return BM_ERR_ARG;
    }
    if (bvh->desc.kind == BM_GEOM_PRIM_INDEXED_TRIS && indices_buf_p == NULL) {
        return BM_ERR_ARG;
    }
    size_t g_bytes = 0u, i_bytes = 0u, g_align = 4u;
    bm_status st = geom_input_bytes(&bvh->desc, &g_bytes, &i_bytes, &g_align);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> geom_buf = (__bridge id<MTLBuffer>)geom_buf_p;
    id<MTLBuffer> idx_buf = (__bridge id<MTLBuffer>)indices_buf_p;
    if (!check_buf_range(geom_buf, ctx->dev, 0u, g_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (bvh->desc.kind == BM_GEOM_PRIM_INDEXED_TRIS &&
        !check_buf_range(idx_buf, ctx->dev, 0u, i_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    const int any_priv =
        is_buf_private(geom_buf) ||
        (bvh->desc.kind == BM_GEOM_PRIM_INDEXED_TRIS &&
         is_buf_private(idx_buf));
    if ((ctx->mode == BM_GEOM_CPU || ctx->mode == BM_GEOM_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const int do_gpu = (bvh->gpu_meta != nil && ctx->mode != BM_GEOM_CPU);
    const int do_cpu = (bvh->cpu_bvh != NULL && !any_priv);
    if (!do_gpu && !do_cpu) {
        return BM_ERR_ARG;
    }

    double gpu_ns = 0.0;
    if (do_gpu) {
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_gpu_bvh_build(ctx, cb, bvh, geom_buf, 0u, idx_buf, 0u,
                                  ctx->sync_scratch);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
        }
        const gpu_scene_meta *meta =
            (const gpu_scene_meta *)bvh->gpu_meta.contents;
        const uint32_t err_r = meta->err_range;
        const uint32_t err_nf = meta->err_nonfinite;
        if (st == BM_OK && err_r == 0u && err_nf == 0u) {
            for (int a = 0; a < 3; a++) {
                bvh->root_aabb.bmin[a] = meta->root_min[a];
                bvh->root_aabb.bmax[a] = meta->root_max[a];
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) {
            return st;
        }
        if (err_r != 0u) {
            return BM_ERR_RANGE;
        }
        if (err_nf != 0u) {
            return BM_ERR_NONFINITE;
        }
        if (!do_cpu && bvh->cpu_bvh != NULL) {
            // Private GPU rebuild invalidates any paired CPU BVH; drop it
            // cleanly rather than leaving stale CPU geometry behind.
            bm_cpu_geom_bvh_free(bvh->cpu_bvh);
            bvh->cpu_bvh = NULL;
        }
    }
    if (do_cpu) {
        bm_cpu_geom_bvh *new_cpu = NULL;
        st = bm_cpu_geom_bvh_create(
            &bvh->desc, geom_buf.contents,
            idx_buf != nil ? (const uint32_t *)idx_buf.contents : NULL,
            &new_cpu, NULL);
        if (st != BM_OK) {
            return st;
        }
        bm_cpu_geom_bvh_free(bvh->cpu_bvh);
        bvh->cpu_bvh = new_cpu;
        if (!do_gpu) {
            bm_cpu_geom_bvh_get_root_aabb(bvh->cpu_bvh, &bvh->root_aabb);
        }
    }
    fill_gpu_bvh_info(bvh, gpu_ns, info);
    return BM_OK;
}

bm_status bm_gpu_geom_bvh_refit_encode(bm_gpu_geom *ctx, void *cb_p,
                                       bm_gpu_geom_bvh *bvh, void *geom_buf_p,
                                       size_t geom_off, void *indices_buf_p,
                                       size_t indices_off)
{
    if (ctx == NULL || cb_p == NULL || bvh == NULL || bvh->dev != ctx->dev ||
        bvh->gpu_meta == nil || geom_buf_p == NULL) {
        return BM_ERR_ARG;
    }
    if (bvh->desc.kind == BM_GEOM_PRIM_INDEXED_TRIS && indices_buf_p == NULL) {
        return BM_ERR_ARG;
    }
    size_t g_bytes = 0u, i_bytes = 0u, g_align = 4u;
    bm_status st = geom_input_bytes(&bvh->desc, &g_bytes, &i_bytes, &g_align);
    if (st != BM_OK) {
        return st;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_p;
    id<MTLBuffer> geom_buf = (__bridge id<MTLBuffer>)geom_buf_p;
    id<MTLBuffer> idx_buf = (__bridge id<MTLBuffer>)indices_buf_p;
    if (cb.device != ctx->dev ||
        !check_buf_range(geom_buf, ctx->dev, geom_off, g_bytes, g_align)) {
        return BM_ERR_ARG;
    }
    if (bvh->desc.kind == BM_GEOM_PRIM_INDEXED_TRIS &&
        !check_buf_range(idx_buf, ctx->dev, indices_off, i_bytes, 4u)) {
        return BM_ERR_ARG;
    }

    BmGeomScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_MEMORY;
    }
    st = encode_gpu_bvh_refit(ctx, cb, bvh, geom_buf, geom_off, idx_buf,
                              indices_off, sc);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        if (bvh->cpu_bvh != NULL) {
            // Encoded GPU refit invalidates any paired CPU BVH; drop it cleanly
            // rather than leaving stale CPU geometry behind.
            bm_cpu_geom_bvh_free(bvh->cpu_bvh);
            bvh->cpu_bvh = NULL;
        }
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_geom_bvh_refit(bm_gpu_geom *ctx, bm_gpu_geom_bvh *bvh,
                                void *geom_buf_p, void *indices_buf_p,
                                bm_geom_info *info)
{
    if (ctx == NULL || bvh == NULL || bvh->dev != ctx->dev ||
        geom_buf_p == NULL) {
        return BM_ERR_ARG;
    }
    if (bvh->desc.kind == BM_GEOM_PRIM_INDEXED_TRIS && indices_buf_p == NULL) {
        return BM_ERR_ARG;
    }
    size_t g_bytes = 0u, i_bytes = 0u, g_align = 4u;
    bm_status st = geom_input_bytes(&bvh->desc, &g_bytes, &i_bytes, &g_align);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> geom_buf = (__bridge id<MTLBuffer>)geom_buf_p;
    id<MTLBuffer> idx_buf = (__bridge id<MTLBuffer>)indices_buf_p;
    if (!check_buf_range(geom_buf, ctx->dev, 0u, g_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (bvh->desc.kind == BM_GEOM_PRIM_INDEXED_TRIS &&
        !check_buf_range(idx_buf, ctx->dev, 0u, i_bytes, 4u)) {
        return BM_ERR_ARG;
    }
    const int any_priv =
        is_buf_private(geom_buf) ||
        (bvh->desc.kind == BM_GEOM_PRIM_INDEXED_TRIS &&
         is_buf_private(idx_buf));
    if ((ctx->mode == BM_GEOM_CPU || ctx->mode == BM_GEOM_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const int do_cpu = (bvh->cpu_bvh != NULL && !any_priv);
    const int do_gpu = (bvh->gpu_meta != nil && ctx->mode != BM_GEOM_CPU);
    if (!do_cpu && !do_gpu) {
        return BM_ERR_ARG;
    }

    if (do_cpu) {
        st = bm_cpu_geom_bvh_refit(
            bvh->cpu_bvh, geom_buf.contents,
            idx_buf != nil ? (const uint32_t *)idx_buf.contents : NULL, NULL);
        if (st != BM_OK) {
            return st;
        }
        bm_cpu_geom_bvh_get_root_aabb(bvh->cpu_bvh, &bvh->root_aabb);
    }

    double gpu_ns = 0.0;
    if (do_gpu) {
        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_gpu_bvh_refit(ctx, cb, bvh, geom_buf, 0u, idx_buf, 0u,
                                  ctx->sync_scratch);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
        }
        if (st == BM_OK) {
            const gpu_scene_meta *meta =
                (const gpu_scene_meta *)bvh->gpu_meta.contents;
            for (int a = 0; a < 3; a++) {
                bvh->root_aabb.bmin[a] = meta->root_min[a];
                bvh->root_aabb.bmax[a] = meta->root_max[a];
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) {
            return st;
        }
        if (!do_cpu && bvh->cpu_bvh != NULL) {
            // Private GPU refit invalidates any paired CPU BVH; drop it cleanly
            // rather than leaving stale CPU geometry behind.
            bm_cpu_geom_bvh_free(bvh->cpu_bvh);
            bvh->cpu_bvh = NULL;
        }
    }
    fill_gpu_bvh_info(bvh, gpu_ns, info);
    return BM_OK;
}

void bm_gpu_geom_bvh_free(bm_gpu_geom_bvh *bvh)
{
    if (bvh == NULL) {
        return;
    }
    bvh->dev = nil;
    bvh->gpu_nodes = nil;
    bvh->gpu_leaf_parent = nil;
    bvh->gpu_s2o = nil;
    bvh->gpu_tris = nil;
    bvh->gpu_pts = nil;
    bvh->gpu_meta = nil;
    bm_cpu_geom_bvh_free(bvh->cpu_bvh);
    free(bvh);
}

// ---------------------------------------------------------------------------
// Composable Single-CB Metal Encoders (Zero Host Waits, Private/Shared OK)
// ---------------------------------------------------------------------------

static bm_status encode_raycast_slice(bm_gpu_geom *ctx, id<MTLCommandBuffer> cb,
                                      const bm_gpu_geom_bvh *bvh,
                                      uint32_t r_start, uint32_t r_count,
                                      id<MTLBuffer> rays_buf, size_t rays_off,
                                      id<MTLBuffer> hits_buf, size_t hits_off,
                                      uint32_t flags, BmGeomScratch *sc)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (r_count == 0u) {
        return BM_OK;
    }
    if (!ensure_g_priv(sc, ctx->dev, GSC_PRIV_DUMMY_OUT, 64u)) {
        return BM_ERR_MEMORY;
    }
    id<MTLBuffer> node_bind =
        (bvh->gpu_nodes != nil) ? bvh->gpu_nodes : sc->_priv[GSC_PRIV_DUMMY_OUT];
    gpu_ray_p rp = {
        .n_prims = bvh->n_prims,
        .leaf_size = bvh->leaf_size,
        .r_start = r_start,
        .r_count = r_count,
        .cull_backface = (flags & BM_GEOM_RAY_BACKFACE_CULL) != 0u ? 1u : 0u,
    };
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputePipelineState> pso = lazy_cache_get(ctx)->raycast_f32;
    const uint32_t tg = clamp_tg(pso, 64u);
    const uint32_t ntg = (r_count + tg - 1u) / tg;
    [enc setComputePipelineState:pso];
    [enc setBuffer:node_bind offset:0 atIndex:0];
    [enc setBuffer:bvh->gpu_tris offset:0 atIndex:1];
    [enc setBuffer:rays_buf offset:rays_off atIndex:2];
    [enc setBuffer:hits_buf offset:hits_off atIndex:3];
    [enc setBytes:&rp length:sizeof rp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_anyhit_slice(bm_gpu_geom *ctx, id<MTLCommandBuffer> cb,
                                     const bm_gpu_geom_bvh *bvh,
                                     uint32_t r_start, uint32_t r_count,
                                     id<MTLBuffer> rays_buf, size_t rays_off,
                                     id<MTLBuffer> mask_buf, size_t mask_off,
                                     uint32_t flags, BmGeomScratch *sc)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (r_count == 0u) {
        return BM_OK;
    }
    if (!ensure_g_priv(sc, ctx->dev, GSC_PRIV_DUMMY_OUT, 64u)) {
        return BM_ERR_MEMORY;
    }
    id<MTLBuffer> node_bind =
        (bvh->gpu_nodes != nil) ? bvh->gpu_nodes : sc->_priv[GSC_PRIV_DUMMY_OUT];
    gpu_ray_p rp = {
        .n_prims = bvh->n_prims,
        .leaf_size = bvh->leaf_size,
        .r_start = r_start,
        .r_count = r_count,
        .cull_backface = (flags & BM_GEOM_RAY_BACKFACE_CULL) != 0u ? 1u : 0u,
    };
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputePipelineState> pso = lazy_cache_get(ctx)->anyhit_f32;
    const uint32_t tg = clamp_tg(pso, 64u);
    const uint32_t ntg = (r_count + tg - 1u) / tg;
    [enc setComputePipelineState:pso];
    [enc setBuffer:node_bind offset:0 atIndex:0];
    [enc setBuffer:bvh->gpu_tris offset:0 atIndex:1];
    [enc setBuffer:rays_buf offset:rays_off atIndex:2];
    [enc setBuffer:mask_buf offset:mask_off atIndex:3];
    [enc setBytes:&rp length:sizeof rp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_point_nn_slice(
    bm_gpu_geom *ctx, id<MTLCommandBuffer> cb, const bm_gpu_geom_bvh *bvh,
    uint32_t q_start, uint32_t q_count, id<MTLBuffer> q_buf, size_t q_off,
    bm_geom_prim_kind q_kind, id<MTLBuffer> idx_buf, size_t idx_off,
    id<MTLBuffer> dist_buf, size_t dist_off, BmGeomScratch *sc)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (q_count == 0u) {
        return BM_OK;
    }
    if (!ensure_g_priv(sc, ctx->dev, GSC_PRIV_DUMMY_OUT, 64u)) {
        return BM_ERR_MEMORY;
    }
    id<MTLBuffer> node_bind =
        (bvh->gpu_nodes != nil) ? bvh->gpu_nodes : sc->_priv[GSC_PRIV_DUMMY_OUT];
    id<MTLBuffer> dist_bind =
        (dist_buf != nil) ? dist_buf : sc->_priv[GSC_PRIV_DUMMY_OUT];
    size_t dist_bind_off = (dist_buf != nil) ? dist_off : 0u;
    gpu_pt_query_p qp = {
        .n_prims = bvh->n_prims,
        .leaf_size = bvh->leaf_size,
        .q_start = q_start,
        .q_count = q_count,
        .query_is_f4 = (q_kind == BM_GEOM_PRIM_POINTS_F4) ? 1u : 0u,
        .has_dist = (dist_buf != nil) ? 1u : 0u,
        .r2 = 0.0f,
        .r2_safe = 0.0f,
    };
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputePipelineState> pso = lazy_cache_get(ctx)->point_nn_f32;
    const uint32_t tg = clamp_tg(pso, 64u);
    const uint32_t ntg = (q_count + tg - 1u) / tg;
    [enc setComputePipelineState:pso];
    [enc setBuffer:node_bind offset:0 atIndex:0];
    [enc setBuffer:bvh->gpu_pts offset:0 atIndex:1];
    [enc setBuffer:q_buf offset:q_off atIndex:2];
    [enc setBuffer:idx_buf offset:idx_off atIndex:3];
    [enc setBuffer:dist_bind offset:dist_bind_off atIndex:4];
    [enc setBytes:&qp length:sizeof qp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_radius_slice(bm_gpu_geom *ctx, id<MTLCommandBuffer> cb,
                                     const bm_gpu_geom_bvh *bvh,
                                     uint32_t q_start, uint32_t q_count,
                                     id<MTLBuffer> q_buf, size_t q_off,
                                     bm_geom_prim_kind q_kind, float radius,
                                     id<MTLBuffer> cnt_buf, size_t cnt_off,
                                     BmGeomScratch *sc)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (q_count == 0u) {
        return BM_OK;
    }
    if (!ensure_g_priv(sc, ctx->dev, GSC_PRIV_DUMMY_OUT, 64u)) {
        return BM_ERR_MEMORY;
    }
    const double r2d = (double)radius * (double)radius;
    const float r2 = (r2d > (double)FLT_MAX) ? INFINITY : (float)r2d;
    const float r2_safe =
        isfinite(r2) ? (r2 * 0.999999f) : (0.5f * FLT_MAX);
    id<MTLBuffer> node_bind =
        (bvh->gpu_nodes != nil) ? bvh->gpu_nodes : sc->_priv[GSC_PRIV_DUMMY_OUT];
    gpu_pt_query_p qp = {
        .n_prims = bvh->n_prims,
        .leaf_size = bvh->leaf_size,
        .q_start = q_start,
        .q_count = q_count,
        .query_is_f4 = (q_kind == BM_GEOM_PRIM_POINTS_F4) ? 1u : 0u,
        .has_dist = 0u,
        .r2 = r2,
        .r2_safe = r2_safe,
    };
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputePipelineState> pso = lazy_cache_get(ctx)->radius_count_f32;
    const uint32_t tg = clamp_tg(pso, 64u);
    const uint32_t ntg = (q_count + tg - 1u) / tg;
    [enc setComputePipelineState:pso];
    [enc setBuffer:node_bind offset:0 atIndex:0];
    [enc setBuffer:bvh->gpu_pts offset:0 atIndex:1];
    [enc setBuffer:q_buf offset:q_off atIndex:2];
    [enc setBuffer:cnt_buf offset:cnt_off atIndex:3];
    [enc setBytes:&qp length:sizeof qp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_geom_raycast_encode(bm_gpu_geom *ctx, void *cb_p,
                                     const bm_gpu_geom_bvh *bvh,
                                     uint32_t n_rays, void *rays_buf_p,
                                     size_t rays_off, void *hits_buf_p,
                                     size_t hits_off,
                                     const bm_geom_ray_params *params)
{
    if (ctx == NULL || cb_p == NULL || bvh == NULL || bvh->dev != ctx->dev ||
        !is_tri_kind(bvh->desc.kind) || bvh->gpu_tris == nil || n_rays == 0u ||
        rays_buf_p == NULL || hits_buf_p == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_geom_ray_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    size_t r_bytes = 0u, h_bytes = 0u;
    if (mul_sz_ovf((size_t)n_rays, sizeof(bm_geom_ray), &r_bytes) ||
        mul_sz_ovf((size_t)n_rays, sizeof(bm_geom_hit), &h_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_p;
    id<MTLBuffer> rays_buf = (__bridge id<MTLBuffer>)rays_buf_p;
    id<MTLBuffer> hits_buf = (__bridge id<MTLBuffer>)hits_buf_p;
    if (cb.device != ctx->dev ||
        !check_buf_range(rays_buf, ctx->dev, rays_off, r_bytes, 16u) ||
        !check_buf_range(hits_buf, ctx->dev, hits_off, h_bytes, 16u) ||
        bufs_overlap(rays_buf, rays_off, r_bytes, hits_buf, hits_off, h_bytes)) {
        return BM_ERR_ARG;
    }
    BmGeomScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_MEMORY;
    }
    const uint32_t flags = params != NULL ? params->flags : 0u;
    st = encode_raycast_slice(ctx, cb, bvh, 0u, n_rays, rays_buf, rays_off,
                              hits_buf, hits_off, flags, sc);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_geom_anyhit_encode(bm_gpu_geom *ctx, void *cb_p,
                                    const bm_gpu_geom_bvh *bvh, uint32_t n_rays,
                                    void *rays_buf_p, size_t rays_off,
                                    void *hit_mask_buf_p, size_t hit_mask_off,
                                    const bm_geom_ray_params *params)
{
    if (ctx == NULL || cb_p == NULL || bvh == NULL || bvh->dev != ctx->dev ||
        !is_tri_kind(bvh->desc.kind) || bvh->gpu_tris == nil || n_rays == 0u ||
        rays_buf_p == NULL || hit_mask_buf_p == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_geom_ray_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    size_t r_bytes = 0u, m_bytes = 0u;
    if (mul_sz_ovf((size_t)n_rays, sizeof(bm_geom_ray), &r_bytes) ||
        mul_sz_ovf((size_t)n_rays, sizeof(uint32_t), &m_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_p;
    id<MTLBuffer> rays_buf = (__bridge id<MTLBuffer>)rays_buf_p;
    id<MTLBuffer> mask_buf = (__bridge id<MTLBuffer>)hit_mask_buf_p;
    if (cb.device != ctx->dev ||
        !check_buf_range(rays_buf, ctx->dev, rays_off, r_bytes, 16u) ||
        !check_buf_range(mask_buf, ctx->dev, hit_mask_off, m_bytes, 4u) ||
        bufs_overlap(rays_buf, rays_off, r_bytes, mask_buf, hit_mask_off,
                     m_bytes)) {
        return BM_ERR_ARG;
    }
    BmGeomScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_MEMORY;
    }
    const uint32_t flags = params != NULL ? params->flags : 0u;
    st = encode_anyhit_slice(ctx, cb, bvh, 0u, n_rays, rays_buf, rays_off,
                             mask_buf, hit_mask_off, flags, sc);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_geom_point_nn_encode(
    bm_gpu_geom *ctx, void *cb_p, const bm_gpu_geom_bvh *bvh,
    uint32_t n_queries, void *queries_buf_p, size_t queries_off,
    bm_geom_prim_kind query_kind, void *best_idx_buf_p, size_t best_idx_off,
    void *best_dist_sq_buf_p, size_t best_dist_sq_off,
    const bm_geom_query_params *params)
{
    if (ctx == NULL || cb_p == NULL || bvh == NULL || bvh->dev != ctx->dev ||
        !is_point_kind(bvh->desc.kind) || bvh->gpu_pts == nil ||
        n_queries == 0u || queries_buf_p == NULL ||
        !is_point_kind(query_kind) || best_idx_buf_p == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_geom_query_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    const size_t q_elem = (query_kind == BM_GEOM_PRIM_POINTS_F4) ? 16u : 12u;
    const size_t q_align = (query_kind == BM_GEOM_PRIM_POINTS_F4) ? 16u : 4u;
    size_t q_bytes = 0u, o_bytes = 0u;
    if (mul_sz_ovf((size_t)n_queries, q_elem, &q_bytes) ||
        mul_sz_ovf((size_t)n_queries, sizeof(uint32_t), &o_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_p;
    id<MTLBuffer> q_buf = (__bridge id<MTLBuffer>)queries_buf_p;
    id<MTLBuffer> idx_buf = (__bridge id<MTLBuffer>)best_idx_buf_p;
    id<MTLBuffer> dist_buf = (__bridge id<MTLBuffer>)best_dist_sq_buf_p;
    if (cb.device != ctx->dev ||
        !check_buf_range(q_buf, ctx->dev, queries_off, q_bytes, q_align) ||
        !check_buf_range(idx_buf, ctx->dev, best_idx_off, o_bytes, 4u) ||
        bufs_overlap(q_buf, queries_off, q_bytes, idx_buf, best_idx_off,
                     o_bytes)) {
        return BM_ERR_ARG;
    }
    if (dist_buf != nil) {
        if (!check_buf_range(dist_buf, ctx->dev, best_dist_sq_off, o_bytes,
                             4u) ||
            bufs_overlap(q_buf, queries_off, q_bytes, dist_buf,
                         best_dist_sq_off, o_bytes) ||
            bufs_overlap(idx_buf, best_idx_off, o_bytes, dist_buf,
                         best_dist_sq_off, o_bytes)) {
            return BM_ERR_ARG;
        }
    }
    BmGeomScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_MEMORY;
    }
    st = encode_point_nn_slice(ctx, cb, bvh, 0u, n_queries, q_buf, queries_off,
                               query_kind, idx_buf, best_idx_off, dist_buf,
                               best_dist_sq_off, sc);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_geom_radius_count_encode(
    bm_gpu_geom *ctx, void *cb_p, const bm_gpu_geom_bvh *bvh,
    uint32_t n_queries, void *queries_buf_p, size_t queries_off,
    bm_geom_prim_kind query_kind, float radius, void *counts_buf_p,
    size_t counts_off, const bm_geom_query_params *params)
{
    if (ctx == NULL || cb_p == NULL || bvh == NULL || bvh->dev != ctx->dev ||
        !is_point_kind(bvh->desc.kind) || bvh->gpu_pts == nil ||
        n_queries == 0u || queries_buf_p == NULL ||
        !is_point_kind(query_kind) || !isfinite(radius) || radius < 0.0f ||
        counts_buf_p == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_geom_query_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    const size_t q_elem = (query_kind == BM_GEOM_PRIM_POINTS_F4) ? 16u : 12u;
    const size_t q_align = (query_kind == BM_GEOM_PRIM_POINTS_F4) ? 16u : 4u;
    size_t q_bytes = 0u, o_bytes = 0u;
    if (mul_sz_ovf((size_t)n_queries, q_elem, &q_bytes) ||
        mul_sz_ovf((size_t)n_queries, sizeof(uint32_t), &o_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_p;
    id<MTLBuffer> q_buf = (__bridge id<MTLBuffer>)queries_buf_p;
    id<MTLBuffer> cnt_buf = (__bridge id<MTLBuffer>)counts_buf_p;
    if (cb.device != ctx->dev ||
        !check_buf_range(q_buf, ctx->dev, queries_off, q_bytes, q_align) ||
        !check_buf_range(cnt_buf, ctx->dev, counts_off, o_bytes, 4u) ||
        bufs_overlap(q_buf, queries_off, q_bytes, cnt_buf, counts_off, o_bytes)) {
        return BM_ERR_ARG;
    }
    BmGeomScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_MEMORY;
    }
    st = encode_radius_slice(ctx, cb, bvh, 0u, n_queries, q_buf, queries_off,
                             query_kind, radius, cnt_buf, counts_off, sc);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

// ---------------------------------------------------------------------------
// Synchronous Raycast, Anyhit, Point 1-NN, & Radius Count (GPU/CPU/HETERO/AUTO)
// ---------------------------------------------------------------------------

bm_status bm_gpu_geom_raycast(bm_gpu_geom *ctx, const bm_gpu_geom_bvh *bvh,
                              uint32_t n_rays, void *rays_buf_p,
                              void *hits_buf_p,
                              const bm_geom_ray_params *params,
                              bm_geom_info *info)
{
    if (ctx == NULL || bvh == NULL || bvh->dev != ctx->dev ||
        !is_tri_kind(bvh->desc.kind) || n_rays == 0u || rays_buf_p == NULL ||
        hits_buf_p == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_geom_ray_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    size_t r_bytes = 0u, h_bytes = 0u;
    if (mul_sz_ovf((size_t)n_rays, sizeof(bm_geom_ray), &r_bytes) ||
        mul_sz_ovf((size_t)n_rays, sizeof(bm_geom_hit), &h_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> rays_buf = (__bridge id<MTLBuffer>)rays_buf_p;
    id<MTLBuffer> hits_buf = (__bridge id<MTLBuffer>)hits_buf_p;
    if (!check_buf_range(rays_buf, ctx->dev, 0u, r_bytes, 16u) ||
        !check_buf_range(hits_buf, ctx->dev, 0u, h_bytes, 16u) ||
        bufs_overlap(rays_buf, 0u, r_bytes, hits_buf, 0u, h_bytes)) {
        return BM_ERR_ARG;
    }

    const int any_priv = is_buf_private(rays_buf) || is_buf_private(hits_buf);
    if ((ctx->mode == BM_GEOM_CPU || ctx->mode == BM_GEOM_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t threads = params != NULL ? params->threads : 0u;
    const uint32_t flags = params != NULL ? params->flags : 0u;

    bm_geom_mode eff = ctx->mode;
    if (eff == BM_GEOM_AUTO) {
        if (any_priv || bvh->cpu_bvh == NULL) {
            eff = BM_GEOM_GPU;
        } else if (n_rays >= 65536u && bvh->gpu_tris != nil) {
            eff = BM_GEOM_HETERO;
        } else if (n_rays >= 2048u && bvh->gpu_tris != nil) {
            eff = BM_GEOM_GPU;
        } else {
            eff = BM_GEOM_CPU;
        }
    }

    if (eff == BM_GEOM_CPU) {
        if (bvh->cpu_bvh == NULL) {
            return BM_ERR_ARG;
        }
        st = bm_cpu_geom_raycast_slice(bvh->cpu_bvh, 0u, n_rays,
                                       (const bm_geom_ray *)rays_buf.contents,
                                       (bm_geom_hit *)hits_buf.contents, flags,
                                       threads);
        if (st == BM_OK) {
            fill_gpu_bvh_info(bvh, 0.0, info);
        }
        return st;
    }

    if (bvh->gpu_tris == nil) {
        return BM_ERR_ARG;
    }

    const uint64_t align = cacheline_step_u64(sizeof(bm_geom_hit));
    if (eff == BM_GEOM_HETERO) {
        if (bvh->cpu_bvh == NULL) {
            return BM_ERR_ARG;
        }
        const uint64_t key =
            hash_u64(hash_u64(bvh->n_prims, n_rays), (uint64_t)flags);
        pthread_mutex_lock(&ctx->lock);
        int cal_wait = 0;
        const double frac =
            hetero_pick_frac_locked(ctx, GEOM_OP_RAYCAST, key, 0.91, &cal_wait);
        const uint32_t g_r = hetero_aligned_split(n_rays, align, frac);
        if (g_r == 0u || g_r >= n_rays) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            double gpu_ns = 0.0;
            st = (cb != nil)
                     ? encode_raycast_slice(ctx, cb, bvh, 0u, n_rays, rays_buf,
                                            0u, hits_buf, 0u, flags,
                                            ctx->sync_scratch)
                     : BM_ERR_METAL;
            if (st == BM_OK) {
                st = commit_and_wait_locked(ctx, cb, 0,
                                            info != NULL ? &gpu_ns : NULL);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st == BM_OK) {
                fill_gpu_bvh_info(bvh, gpu_ns, info);
            }
            return st;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_raycast_slice(ctx, cb, bvh, 0u, g_r, rays_buf, 0u, hits_buf,
                                  0u, flags, ctx->sync_scratch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const int want_ts = cal_wait || (info != NULL);
        uint64_t sig = 0ull;
        if (!want_ts) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        const uint64_t commit_ns = host_uptime_ns();
        [cb commit];

        const uint64_t c0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_geom_raycast_slice(
            bvh->cpu_bvh, g_r, n_rays - g_r,
            (const bm_geom_ray *)rays_buf.contents,
            (bm_geom_hit *)hits_buf.contents, flags, threads);
        const uint64_t cpu_dur = bm_cpu_now_ns() - c0;

        double gpu_ns = 0.0;
        bm_status gpu_st = BM_OK;
        if (want_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            } else {
                const CFTimeInterval gs = cb.GPUStartTime;
                const CFTimeInterval ge = cb.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_st = wait_event_spin(ctx, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        const uint64_t gpu_wall = bm_cpu_now_ns() - c0;
        if (cpu_st == BM_OK && gpu_st == BM_OK) {
            hetero_record_locked(ctx, GEOM_OP_RAYCAST, key, (double)n_rays,
                                 (double)g_r, (double)(n_rays - g_r), commit_ns,
                                 cb, cpu_dur, gpu_wall, want_ts);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (cpu_st != BM_OK) {
            return cpu_st;
        }
        if (gpu_st != BM_OK) {
            return gpu_st;
        }
        fill_gpu_bvh_info(bvh, gpu_ns, info);
        return BM_OK;
    }

    // Pure GPU path.
    double gpu_ns = 0.0;
    pthread_mutex_lock(&ctx->lock);
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    st = (cb != nil)
             ? encode_raycast_slice(ctx, cb, bvh, 0u, n_rays, rays_buf, 0u,
                                    hits_buf, 0u, flags, ctx->sync_scratch)
             : BM_ERR_METAL;
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
    }
    pthread_mutex_unlock(&ctx->lock);
    if (st == BM_OK) {
        fill_gpu_bvh_info(bvh, gpu_ns, info);
    }
    return st;
}

bm_status bm_gpu_geom_anyhit(bm_gpu_geom *ctx, const bm_gpu_geom_bvh *bvh,
                             uint32_t n_rays, void *rays_buf_p,
                             void *hit_mask_buf_p,
                             const bm_geom_ray_params *params,
                             bm_geom_info *info)
{
    if (ctx == NULL || bvh == NULL || bvh->dev != ctx->dev ||
        !is_tri_kind(bvh->desc.kind) || n_rays == 0u || rays_buf_p == NULL ||
        hit_mask_buf_p == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_geom_ray_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    size_t r_bytes = 0u, m_bytes = 0u;
    if (mul_sz_ovf((size_t)n_rays, sizeof(bm_geom_ray), &r_bytes) ||
        mul_sz_ovf((size_t)n_rays, sizeof(uint32_t), &m_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> rays_buf = (__bridge id<MTLBuffer>)rays_buf_p;
    id<MTLBuffer> mask_buf = (__bridge id<MTLBuffer>)hit_mask_buf_p;
    if (!check_buf_range(rays_buf, ctx->dev, 0u, r_bytes, 16u) ||
        !check_buf_range(mask_buf, ctx->dev, 0u, m_bytes, 4u) ||
        bufs_overlap(rays_buf, 0u, r_bytes, mask_buf, 0u, m_bytes)) {
        return BM_ERR_ARG;
    }
    const int any_priv = is_buf_private(rays_buf) || is_buf_private(mask_buf);
    if ((ctx->mode == BM_GEOM_CPU || ctx->mode == BM_GEOM_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t threads = params != NULL ? params->threads : 0u;
    const uint32_t flags = params != NULL ? params->flags : 0u;
    bm_geom_mode eff = ctx->mode;
    if (eff == BM_GEOM_AUTO) {
        if (any_priv || bvh->cpu_bvh == NULL) {
            eff = BM_GEOM_GPU;
        } else if (n_rays >= 65536u && bvh->gpu_tris != nil) {
            eff = BM_GEOM_HETERO;
        } else if (n_rays >= 2048u && bvh->gpu_tris != nil) {
            eff = BM_GEOM_GPU;
        } else {
            eff = BM_GEOM_CPU;
        }
    }

    if (eff == BM_GEOM_CPU) {
        if (bvh->cpu_bvh == NULL) {
            return BM_ERR_ARG;
        }
        st = bm_cpu_geom_anyhit_slice(bvh->cpu_bvh, 0u, n_rays,
                                      (const bm_geom_ray *)rays_buf.contents,
                                      (uint32_t *)mask_buf.contents, flags,
                                      threads);
        if (st == BM_OK) {
            fill_gpu_bvh_info(bvh, 0.0, info);
        }
        return st;
    }
    if (bvh->gpu_tris == nil) {
        return BM_ERR_ARG;
    }

    const uint64_t align = cacheline_step_u64(sizeof(uint32_t));
    if (eff == BM_GEOM_HETERO) {
        if (bvh->cpu_bvh == NULL) {
            return BM_ERR_ARG;
        }
        const uint64_t key =
            hash_u64(hash_u64(bvh->n_prims, n_rays), (uint64_t)flags);
        pthread_mutex_lock(&ctx->lock);
        int cal_wait = 0;
        const double frac =
            hetero_pick_frac_locked(ctx, GEOM_OP_ANYHIT, key, 0.91, &cal_wait);
        const uint32_t g_r = hetero_aligned_split(n_rays, align, frac);
        if (g_r == 0u || g_r >= n_rays) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            double gpu_ns = 0.0;
            st = (cb != nil)
                     ? encode_anyhit_slice(ctx, cb, bvh, 0u, n_rays, rays_buf,
                                           0u, mask_buf, 0u, flags,
                                           ctx->sync_scratch)
                     : BM_ERR_METAL;
            if (st == BM_OK) {
                st = commit_and_wait_locked(ctx, cb, 0,
                                            info != NULL ? &gpu_ns : NULL);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st == BM_OK) {
                fill_gpu_bvh_info(bvh, gpu_ns, info);
            }
            return st;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_anyhit_slice(ctx, cb, bvh, 0u, g_r, rays_buf, 0u, mask_buf,
                                 0u, flags, ctx->sync_scratch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const int want_ts = cal_wait || (info != NULL);
        uint64_t sig = 0ull;
        if (!want_ts) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        const uint64_t commit_ns = host_uptime_ns();
        [cb commit];

        const uint64_t c0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_geom_anyhit_slice(
            bvh->cpu_bvh, g_r, n_rays - g_r,
            (const bm_geom_ray *)rays_buf.contents,
            (uint32_t *)mask_buf.contents, flags, threads);
        const uint64_t cpu_dur = bm_cpu_now_ns() - c0;

        double gpu_ns = 0.0;
        bm_status gpu_st = BM_OK;
        if (want_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            } else {
                const CFTimeInterval gs = cb.GPUStartTime;
                const CFTimeInterval ge = cb.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_st = wait_event_spin(ctx, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        const uint64_t gpu_wall = bm_cpu_now_ns() - c0;
        if (cpu_st == BM_OK && gpu_st == BM_OK) {
            hetero_record_locked(ctx, GEOM_OP_ANYHIT, key, (double)n_rays,
                                 (double)g_r, (double)(n_rays - g_r), commit_ns,
                                 cb, cpu_dur, gpu_wall, want_ts);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (cpu_st != BM_OK) {
            return cpu_st;
        }
        if (gpu_st != BM_OK) {
            return gpu_st;
        }
        fill_gpu_bvh_info(bvh, gpu_ns, info);
        return BM_OK;
    }

    double gpu_ns = 0.0;
    pthread_mutex_lock(&ctx->lock);
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    st = (cb != nil)
             ? encode_anyhit_slice(ctx, cb, bvh, 0u, n_rays, rays_buf, 0u,
                                   mask_buf, 0u, flags, ctx->sync_scratch)
             : BM_ERR_METAL;
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
    }
    pthread_mutex_unlock(&ctx->lock);
    if (st == BM_OK) {
        fill_gpu_bvh_info(bvh, gpu_ns, info);
    }
    return st;
}

bm_status bm_gpu_geom_point_nn(bm_gpu_geom *ctx, const bm_gpu_geom_bvh *bvh,
                               uint32_t n_queries, void *queries_buf_p,
                               bm_geom_prim_kind query_kind,
                               void *best_idx_buf_p, void *best_dist_sq_buf_p,
                               const bm_geom_query_params *params,
                               bm_geom_info *info)
{
    if (ctx == NULL || bvh == NULL || bvh->dev != ctx->dev ||
        !is_point_kind(bvh->desc.kind) || n_queries == 0u ||
        queries_buf_p == NULL || !is_point_kind(query_kind) ||
        best_idx_buf_p == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_geom_query_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    const size_t q_elem = (query_kind == BM_GEOM_PRIM_POINTS_F4) ? 16u : 12u;
    const size_t q_align = (query_kind == BM_GEOM_PRIM_POINTS_F4) ? 16u : 4u;
    size_t q_bytes = 0u, o_bytes = 0u;
    if (mul_sz_ovf((size_t)n_queries, q_elem, &q_bytes) ||
        mul_sz_ovf((size_t)n_queries, sizeof(uint32_t), &o_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> q_buf = (__bridge id<MTLBuffer>)queries_buf_p;
    id<MTLBuffer> idx_buf = (__bridge id<MTLBuffer>)best_idx_buf_p;
    id<MTLBuffer> dist_buf = (__bridge id<MTLBuffer>)best_dist_sq_buf_p;
    if (!check_buf_range(q_buf, ctx->dev, 0u, q_bytes, q_align) ||
        !check_buf_range(idx_buf, ctx->dev, 0u, o_bytes, 4u) ||
        bufs_overlap(q_buf, 0u, q_bytes, idx_buf, 0u, o_bytes)) {
        return BM_ERR_ARG;
    }
    if (dist_buf != nil) {
        if (!check_buf_range(dist_buf, ctx->dev, 0u, o_bytes, 4u) ||
            bufs_overlap(q_buf, 0u, q_bytes, dist_buf, 0u, o_bytes) ||
            bufs_overlap(idx_buf, 0u, o_bytes, dist_buf, 0u, o_bytes)) {
            return BM_ERR_ARG;
        }
    }

    const int any_priv = is_buf_private(q_buf) || is_buf_private(idx_buf) ||
                         (dist_buf != nil && is_buf_private(dist_buf));
    if ((ctx->mode == BM_GEOM_CPU || ctx->mode == BM_GEOM_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t threads = params != NULL ? params->threads : 0u;
    bm_geom_mode eff = ctx->mode;
    if (eff == BM_GEOM_AUTO) {
        if (any_priv || bvh->cpu_bvh == NULL) {
            eff = BM_GEOM_GPU;
        } else if (n_queries >= 65536u && bvh->gpu_pts != nil) {
            eff = BM_GEOM_HETERO;
        } else if (n_queries >= 2048u && bvh->gpu_pts != nil) {
            eff = BM_GEOM_GPU;
        } else {
            eff = BM_GEOM_CPU;
        }
    }

    if (eff == BM_GEOM_CPU) {
        if (bvh->cpu_bvh == NULL) {
            return BM_ERR_ARG;
        }
        st = bm_cpu_geom_point_nn_slice(
            bvh->cpu_bvh, 0u, n_queries, q_buf.contents, query_kind,
            (uint32_t *)idx_buf.contents,
            dist_buf != nil ? (float *)dist_buf.contents : NULL, threads);
        if (st == BM_OK) {
            fill_gpu_bvh_info(bvh, 0.0, info);
        }
        return st;
    }
    if (bvh->gpu_pts == nil) {
        return BM_ERR_ARG;
    }

    const uint64_t align = cacheline_step_u64(sizeof(uint32_t));
    if (eff == BM_GEOM_HETERO) {
        if (bvh->cpu_bvh == NULL) {
            return BM_ERR_ARG;
        }
        const uint64_t key =
            hash_u64(hash_u64(bvh->n_prims, n_queries), (uint64_t)query_kind);
        pthread_mutex_lock(&ctx->lock);
        int cal_wait = 0;
        const double frac = hetero_pick_frac_locked(ctx, GEOM_OP_POINT_NN, key,
                                                    0.91, &cal_wait);
        const uint32_t g_q = hetero_aligned_split(n_queries, align, frac);
        if (g_q == 0u || g_q >= n_queries) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            double gpu_ns = 0.0;
            st = (cb != nil)
                     ? encode_point_nn_slice(ctx, cb, bvh, 0u, n_queries, q_buf,
                                             0u, query_kind, idx_buf, 0u,
                                             dist_buf, 0u, ctx->sync_scratch)
                     : BM_ERR_METAL;
            if (st == BM_OK) {
                st = commit_and_wait_locked(ctx, cb, 0,
                                            info != NULL ? &gpu_ns : NULL);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st == BM_OK) {
                fill_gpu_bvh_info(bvh, gpu_ns, info);
            }
            return st;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_point_nn_slice(ctx, cb, bvh, 0u, g_q, q_buf, 0u, query_kind,
                                   idx_buf, 0u, dist_buf, 0u,
                                   ctx->sync_scratch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const int want_ts = cal_wait || (info != NULL);
        uint64_t sig = 0ull;
        if (!want_ts) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        const uint64_t commit_ns = host_uptime_ns();
        [cb commit];

        const uint64_t c0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_geom_point_nn_slice(
            bvh->cpu_bvh, g_q, n_queries - g_q, q_buf.contents, query_kind,
            (uint32_t *)idx_buf.contents,
            dist_buf != nil ? (float *)dist_buf.contents : NULL, threads);
        const uint64_t cpu_dur = bm_cpu_now_ns() - c0;

        double gpu_ns = 0.0;
        bm_status gpu_st = BM_OK;
        if (want_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            } else {
                const CFTimeInterval gs = cb.GPUStartTime;
                const CFTimeInterval ge = cb.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_st = wait_event_spin(ctx, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        const uint64_t gpu_wall = bm_cpu_now_ns() - c0;
        if (cpu_st == BM_OK && gpu_st == BM_OK) {
            hetero_record_locked(ctx, GEOM_OP_POINT_NN, key, (double)n_queries,
                                 (double)g_q, (double)(n_queries - g_q),
                                 commit_ns, cb, cpu_dur, gpu_wall, want_ts);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (cpu_st != BM_OK) {
            return cpu_st;
        }
        if (gpu_st != BM_OK) {
            return gpu_st;
        }
        fill_gpu_bvh_info(bvh, gpu_ns, info);
        return BM_OK;
    }

    double gpu_ns = 0.0;
    pthread_mutex_lock(&ctx->lock);
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    st = (cb != nil)
             ? encode_point_nn_slice(ctx, cb, bvh, 0u, n_queries, q_buf, 0u,
                                     query_kind, idx_buf, 0u, dist_buf, 0u,
                                     ctx->sync_scratch)
             : BM_ERR_METAL;
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
    }
    pthread_mutex_unlock(&ctx->lock);
    if (st == BM_OK) {
        fill_gpu_bvh_info(bvh, gpu_ns, info);
    }
    return st;
}

bm_status bm_gpu_geom_radius_count(bm_gpu_geom *ctx, const bm_gpu_geom_bvh *bvh,
                                   uint32_t n_queries, void *queries_buf_p,
                                   bm_geom_prim_kind query_kind, float radius,
                                   void *counts_buf_p,
                                   const bm_geom_query_params *params,
                                   bm_geom_info *info)
{
    if (ctx == NULL || bvh == NULL || bvh->dev != ctx->dev ||
        !is_point_kind(bvh->desc.kind) || n_queries == 0u ||
        queries_buf_p == NULL || !is_point_kind(query_kind) ||
        !isfinite(radius) || radius < 0.0f || counts_buf_p == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_geom_query_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    const size_t q_elem = (query_kind == BM_GEOM_PRIM_POINTS_F4) ? 16u : 12u;
    const size_t q_align = (query_kind == BM_GEOM_PRIM_POINTS_F4) ? 16u : 4u;
    size_t q_bytes = 0u, o_bytes = 0u;
    if (mul_sz_ovf((size_t)n_queries, q_elem, &q_bytes) ||
        mul_sz_ovf((size_t)n_queries, sizeof(uint32_t), &o_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> q_buf = (__bridge id<MTLBuffer>)queries_buf_p;
    id<MTLBuffer> cnt_buf = (__bridge id<MTLBuffer>)counts_buf_p;
    if (!check_buf_range(q_buf, ctx->dev, 0u, q_bytes, q_align) ||
        !check_buf_range(cnt_buf, ctx->dev, 0u, o_bytes, 4u) ||
        bufs_overlap(q_buf, 0u, q_bytes, cnt_buf, 0u, o_bytes)) {
        return BM_ERR_ARG;
    }
    const int any_priv = is_buf_private(q_buf) || is_buf_private(cnt_buf);
    if ((ctx->mode == BM_GEOM_CPU || ctx->mode == BM_GEOM_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t threads = params != NULL ? params->threads : 0u;
    bm_geom_mode eff = ctx->mode;
    if (eff == BM_GEOM_AUTO) {
        if (any_priv || bvh->cpu_bvh == NULL) {
            eff = BM_GEOM_GPU;
        } else if (n_queries >= 65536u && bvh->gpu_pts != nil) {
            eff = BM_GEOM_HETERO;
        } else if (n_queries >= 2048u && bvh->gpu_pts != nil) {
            eff = BM_GEOM_GPU;
        } else {
            eff = BM_GEOM_CPU;
        }
    }

    if (eff == BM_GEOM_CPU) {
        if (bvh->cpu_bvh == NULL) {
            return BM_ERR_ARG;
        }
        st = bm_cpu_geom_radius_count_slice(
            bvh->cpu_bvh, 0u, n_queries, q_buf.contents, query_kind, radius,
            (uint32_t *)cnt_buf.contents, threads);
        if (st == BM_OK) {
            fill_gpu_bvh_info(bvh, 0.0, info);
        }
        return st;
    }
    if (bvh->gpu_pts == nil) {
        return BM_ERR_ARG;
    }

    const uint64_t align = cacheline_step_u64(sizeof(uint32_t));
    if (eff == BM_GEOM_HETERO) {
        if (bvh->cpu_bvh == NULL) {
            return BM_ERR_ARG;
        }
        uint32_t r_bits = 0u;
        memcpy(&r_bits, &radius, sizeof r_bits);
        const uint64_t key =
            hash_u64(hash_u64(bvh->n_prims, n_queries), (uint64_t)r_bits);
        pthread_mutex_lock(&ctx->lock);
        int cal_wait = 0;
        const double frac = hetero_pick_frac_locked(ctx, GEOM_OP_RADIUS, key,
                                                    0.91, &cal_wait);
        const uint32_t g_q = hetero_aligned_split(n_queries, align, frac);
        if (g_q == 0u || g_q >= n_queries) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            double gpu_ns = 0.0;
            st = (cb != nil)
                     ? encode_radius_slice(ctx, cb, bvh, 0u, n_queries, q_buf,
                                           0u, query_kind, radius, cnt_buf, 0u,
                                           ctx->sync_scratch)
                     : BM_ERR_METAL;
            if (st == BM_OK) {
                st = commit_and_wait_locked(ctx, cb, 0,
                                            info != NULL ? &gpu_ns : NULL);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st == BM_OK) {
                fill_gpu_bvh_info(bvh, gpu_ns, info);
            }
            return st;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_radius_slice(ctx, cb, bvh, 0u, g_q, q_buf, 0u, query_kind,
                                 radius, cnt_buf, 0u, ctx->sync_scratch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const int want_ts = cal_wait || (info != NULL);
        uint64_t sig = 0ull;
        if (!want_ts) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        const uint64_t commit_ns = host_uptime_ns();
        [cb commit];

        const uint64_t c0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_geom_radius_count_slice(
            bvh->cpu_bvh, g_q, n_queries - g_q, q_buf.contents, query_kind,
            radius, (uint32_t *)cnt_buf.contents, threads);
        const uint64_t cpu_dur = bm_cpu_now_ns() - c0;

        double gpu_ns = 0.0;
        bm_status gpu_st = BM_OK;
        if (want_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            } else {
                const CFTimeInterval gs = cb.GPUStartTime;
                const CFTimeInterval ge = cb.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_st = wait_event_spin(ctx, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        const uint64_t gpu_wall = bm_cpu_now_ns() - c0;
        if (cpu_st == BM_OK && gpu_st == BM_OK) {
            hetero_record_locked(ctx, GEOM_OP_RADIUS, key, (double)n_queries,
                                 (double)g_q, (double)(n_queries - g_q),
                                 commit_ns, cb, cpu_dur, gpu_wall, want_ts);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (cpu_st != BM_OK) {
            return cpu_st;
        }
        if (gpu_st != BM_OK) {
            return gpu_st;
        }
        fill_gpu_bvh_info(bvh, gpu_ns, info);
        return BM_OK;
    }

    double gpu_ns = 0.0;
    pthread_mutex_lock(&ctx->lock);
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    st = (cb != nil)
             ? encode_radius_slice(ctx, cb, bvh, 0u, n_queries, q_buf, 0u,
                                   query_kind, radius, cnt_buf, 0u,
                                   ctx->sync_scratch)
             : BM_ERR_METAL;
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
    }
    pthread_mutex_unlock(&ctx->lock);
    if (st == BM_OK) {
        fill_gpu_bvh_info(bvh, gpu_ns, info);
    }
    return st;
}

// ---------------------------------------------------------------------------
// Fused Rigid 3D ICP Registration (GPU / CPU / HETERO / AUTO)
// ---------------------------------------------------------------------------

static void reduce_gpu_icp_parts(const gpu_icp_part_m *parts, uint32_t ntg,
                                 bm_geom_icp_moments_d *acc, int *err_nf_out)
{
    int nf = 0;
    for (uint32_t p = 0u; p < ntg; p++) {
        const gpu_icp_part_m *pm = &parts[p];
        if (pm->err_nonfinite != 0u) {
            nf = 1;
        }
        acc->count += pm->count;
        for (int a = 0; a < 3; a++) {
            acc->sum_dp[a] +=
                (double)pm->sum_dp[2 * a] + (double)pm->sum_dp[2 * a + 1];
            acc->sum_dq[a] +=
                (double)pm->sum_dq[2 * a] + (double)pm->sum_dq[2 * a + 1];
        }
        for (int a = 0; a < 9; a++) {
            acc->sum_dpdq[a] +=
                (double)pm->sum_dpdq[2 * a] + (double)pm->sum_dpdq[2 * a + 1];
        }
        acc->sum_dp2 += (double)pm->sum_dp2[0] + (double)pm->sum_dp2[1];
        acc->sum_dq2 += (double)pm->sum_dq2[0] + (double)pm->sum_dq2[1];
    }
    if (err_nf_out != NULL) {
        *err_nf_out = nf;
    }
}

static bm_status encode_icp_accum(bm_gpu_geom *ctx, id<MTLCommandBuffer> cb,
                                  const bm_gpu_geom_bvh *bvh, uint32_t q_start,
                                  uint32_t q_count, id<MTLBuffer> src_buf,
                                  int src_is_f4, const float R[9],
                                  const float t[3], const float shift_p[3],
                                  const float shift_q[3], float max_d2,
                                  int use_max_dist, uint32_t ntg,
                                  BmGeomScratch *sc)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (!ensure_g_priv(sc, ctx->dev, GSC_PRIV_DUMMY_OUT, 64u) ||
        !ensure_g_shared(sc, ctx->dev, GSC_SH_ICP,
                         (size_t)ntg * sizeof(gpu_icp_part_m))) {
        return BM_ERR_MEMORY;
    }
    id<MTLBuffer> node_bind =
        (bvh->gpu_nodes != nil) ? bvh->gpu_nodes : sc->_priv[GSC_PRIV_DUMMY_OUT];
    gpu_icp_p ip;
    memset(&ip, 0, sizeof ip);
    ip.n_prims = bvh->n_prims;
    ip.leaf_size = bvh->leaf_size;
    ip.q_start = q_start;
    ip.q_count = q_count;
    ip.src_is_f4 = src_is_f4 ? 1u : 0u;
    ip.use_max_dist = use_max_dist ? 1u : 0u;
    ip.ntg = ntg;
    ip.max_d2 = max_d2;
    ip.R[0] = R[0]; ip.R[1] = R[1]; ip.R[2] = R[2];
    ip.R[4] = R[3]; ip.R[5] = R[4]; ip.R[6] = R[5];
    ip.R[8] = R[6]; ip.R[9] = R[7]; ip.R[10] = R[8];
    ip.t[0] = t[0]; ip.t[1] = t[1]; ip.t[2] = t[2];
    ip.shift_p[0] = shift_p[0]; ip.shift_p[1] = shift_p[1]; ip.shift_p[2] = shift_p[2];
    ip.shift_q[0] = shift_q[0]; ip.shift_q[1] = shift_q[1]; ip.shift_q[2] = shift_q[2];

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputePipelineState> pso = lazy_cache_get(ctx)->icp_accum_f32;
    if (pso.maxTotalThreadsPerThreadgroup < 64u) {
        [enc endEncoding];
        return BM_ERR_UNSUPPORTED;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:node_bind offset:0 atIndex:0];
    [enc setBuffer:bvh->gpu_pts offset:0 atIndex:1];
    [enc setBuffer:src_buf offset:0 atIndex:2];
    [enc setBuffer:sc->_shared[GSC_SH_ICP] offset:0 atIndex:3];
    [enc setBytes:&ip length:sizeof ip atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64u, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status gpu_icp_run(bm_gpu_geom *ctx,
                             const bm_gpu_geom_bvh *target_bvh, uint32_t n_src,
                             void *src_buf_p, const float *r_init,
                             const float *t_init,
                             const bm_geom_icp_params *params,
                             uint32_t default_iters, bm_geom_icp_info *out)
{
    if (ctx == NULL || target_bvh == NULL || target_bvh->dev != ctx->dev ||
        !is_point_kind(target_bvh->desc.kind) || n_src == 0u ||
        src_buf_p == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_geom_icp_params_check(params);
    if (st != BM_OK) {
        return st;
    }

    const uint32_t flags = params != NULL ? params->flags : 0u;
    const int src_is_f4 = (flags & BM_GEOM_ICP_SRC_F4) != 0u;
    const int fixed_iters = (flags & BM_GEOM_ICP_FIXED_ITERS) != 0u;
    const size_t s_elem = src_is_f4 ? 16u : 12u;
    const size_t s_align = src_is_f4 ? 16u : 4u;
    size_t s_bytes = 0u;
    if (mul_sz_ovf((size_t)n_src, s_elem, &s_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> src_buf = (__bridge id<MTLBuffer>)src_buf_p;
    if (!check_buf_range(src_buf, ctx->dev, 0u, s_bytes, s_align)) {
        return BM_ERR_ARG;
    }
    const int src_priv = is_buf_private(src_buf);
    if ((ctx->mode == BM_GEOM_CPU || ctx->mode == BM_GEOM_HETERO) && src_priv) {
        return BM_ERR_ARG;
    }

    bm_geom_mode eff = ctx->mode;
    if (eff == BM_GEOM_AUTO) {
        if (src_priv || target_bvh->cpu_bvh == NULL) {
            eff = BM_GEOM_GPU;
        } else if (n_src >= 32768u && target_bvh->gpu_pts != nil) {
            eff = BM_GEOM_HETERO;
        } else if (n_src >= 2048u && target_bvh->gpu_pts != nil) {
            eff = BM_GEOM_GPU;
        } else {
            eff = BM_GEOM_CPU;
        }
    }

    if (eff == BM_GEOM_CPU) {
        if (target_bvh->cpu_bvh == NULL) {
            return BM_ERR_ARG;
        }
        bm_geom_icp_params cp;
        if (params != NULL) {
            cp = *params;
        } else {
            memset(&cp, 0, sizeof cp);
        }
        if (cp.max_iters == 0u) {
            cp.max_iters = default_iters;
        }
        return bm_cpu_geom_icp_fit(target_bvh->cpu_bvh, n_src, src_buf.contents,
                                   r_init, t_init, &cp, out);
    }

    if (target_bvh->gpu_pts == nil) {
        return BM_ERR_ARG;
    }
    if (eff == BM_GEOM_HETERO && target_bvh->cpu_bvh == NULL) {
        return BM_ERR_ARG;
    }

    const uint32_t max_iters =
        (params != NULL && params->max_iters != 0u) ? params->max_iters
                                                    : default_iters;
    const float max_dist = params != NULL ? params->max_dist : 0.0f;
    const int use_max_dist = (max_dist > 0.0f) ? 1 : 0;
    const double md2 = (double)max_dist * (double)max_dist;
    const float max_d2 = (md2 > (double)FLT_MAX) ? INFINITY : (float)md2;
    const double tol =
        (params != NULL && params->tol > 0.0) ? params->tol : 1e-6;
    const uint32_t threads = params != NULL ? params->threads : 0u;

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

    const float shift_q[3] = {
        0.5f * (target_bvh->root_aabb.bmin[0] + target_bvh->root_aabb.bmax[0]),
        0.5f * (target_bvh->root_aabb.bmin[1] + target_bvh->root_aabb.bmax[1]),
        0.5f * (target_bvh->root_aabb.bmin[2] + target_bvh->root_aabb.bmax[2]),
    };

    float shift_p[3] = {0.0f, 0.0f, 0.0f};
    pthread_mutex_lock(&ctx->lock);
    if (!src_priv) {
        const float *sf = (const float *)src_buf.contents;
        shift_p[0] = sf[0];
        shift_p[1] = sf[1];
        shift_p[2] = sf[2];
        if (!isfinite(shift_p[0]) || !isfinite(shift_p[1]) ||
            !isfinite(shift_p[2])) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_NONFINITE;
        }
    } else {
        if (!ensure_g_shared(ctx->sync_scratch, ctx->dev, GSC_SH_META, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb0 = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> e0 = [cb0 computeCommandEncoder];
        if (cb0 == nil || e0 == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        uint32_t f4 = src_is_f4 ? 1u : 0u;
        [e0 setComputePipelineState:lazy_cache_get(ctx)->icp_shift_p0];
        [e0 setBuffer:src_buf offset:0 atIndex:0];
        [e0 setBuffer:ctx->sync_scratch->_shared[GSC_SH_META]
               offset:0
              atIndex:1];
        [e0 setBytes:&f4 length:sizeof f4 atIndex:2];
        [e0 dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [e0 endEncoding];
        st = commit_and_wait_locked(ctx, cb0, 0, NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const float *p0 =
            (const float *)ctx->sync_scratch->_shared[GSC_SH_META].contents;
        if (p0[3] != 0.0f) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_NONFINITE;
        }
        shift_p[0] = p0[0];
        shift_p[1] = p0[1];
        shift_p[2] = p0[2];
    }

    const uint64_t align = cacheline_step_u64(s_elem);
    const uint64_t key =
        hash_u64(hash_u64(target_bvh->n_prims, n_src), (uint64_t)use_max_dist);
    double prev_rmse = INFINITY;
    double rmse = 0.0;
    double gpu_ns = 0.0;
    uint32_t inliers = 0u;
    uint32_t iters_done = 0u;
    int converged = 0;

    for (uint32_t it = 0u; it < max_iters; it++) {
        int cal_wait = 0;
        uint32_t g_n = n_src;
        if (eff == BM_GEOM_HETERO) {
            const double frac = hetero_pick_frac_locked(ctx, GEOM_OP_ICP, key,
                                                        0.91, &cal_wait);
            const uint32_t split = hetero_aligned_split(n_src, align, frac);
            if (split > 0u && split < n_src) {
                g_n = split;
            }
        }
        const uint32_t ntg_want = (g_n + 255u) / 256u;
        const uint32_t ntg =
            ntg_want < 1u ? 1u
                          : (ntg_want > GEOM_ICP_MAX_TG ? GEOM_ICP_MAX_TG
                                                        : ntg_want);

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_icp_accum(ctx, cb, target_bvh, 0u, g_n, src_buf, src_is_f4,
                              R, t, shift_p, shift_q, max_d2, use_max_dist, ntg,
                              ctx->sync_scratch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        uint64_t sig = 0ull;
        if (!cal_wait) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        const uint64_t commit_ns = host_uptime_ns();
        [cb commit];

        bm_geom_icp_moments_d m_cpu;
        memset(&m_cpu, 0, sizeof m_cpu);
        uint64_t cpu_dur = 0ull;
        const uint64_t c0 = bm_cpu_now_ns();
        if (g_n < n_src) {
            bm_cpu_geom_icp_accum_slice(target_bvh->cpu_bvh, g_n, n_src - g_n,
                                        src_buf.contents, src_is_f4, R, t,
                                        shift_p, shift_q, max_d2, use_max_dist,
                                        threads, &m_cpu);
            cpu_dur = bm_cpu_now_ns() - c0;
        }

        if (cal_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            const CFTimeInterval gs = cb.GPUStartTime;
            const CFTimeInterval ge = cb.GPUEndTime;
            gpu_ns += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        } else {
            st = wait_event_spin(ctx, sig);
            if (st != BM_OK || cb.status == MTLCommandBufferStatusError) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
        }

        const uint64_t gpu_wall = bm_cpu_now_ns() - c0;
        if (eff == BM_GEOM_HETERO && g_n < n_src) {
            hetero_record_locked(ctx, GEOM_OP_ICP, key, (double)n_src,
                                 (double)g_n, (double)(n_src - g_n), commit_ns,
                                 cb, cpu_dur, gpu_wall, cal_wait);
        }

        bm_geom_icp_moments_d m_tot = m_cpu;
        int err_nf = 0;
        reduce_gpu_icp_parts(
            (const gpu_icp_part_m *)ctx->sync_scratch->_shared[GSC_SH_ICP]
                .contents,
            ntg, &m_tot, &err_nf);
        if (err_nf || m_tot.err_nonfinite) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_NONFINITE;
        }

        iters_done = it + 1u;
        inliers = (uint32_t)m_tot.count;
        if (m_tot.count == 0u) {
            rmse = 0.0;
            converged = 0;
            break;
        }

        float R_next[9], t_next[3];
        bm_cpu_geom_kabsch_solve(&m_tot, shift_p, shift_q, R_next, t_next,
                                 &rmse);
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

    pthread_mutex_unlock(&ctx->lock);
    memset(out, 0, sizeof *out);
    memcpy(out->R, R, sizeof R);
    memcpy(out->t, t, sizeof t);
    out->rmse = rmse;
    out->inliers = inliers;
    out->iters = iters_done;
    out->converged = converged;
    out->gpu_ns = gpu_ns;
    return BM_OK;
}

bm_status bm_gpu_geom_icp_step(bm_gpu_geom *ctx,
                               const bm_gpu_geom_bvh *target_bvh,
                               uint32_t n_src, void *src_buf,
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
    return gpu_icp_run(ctx, target_bvh, n_src, src_buf, r_init, t_init, &p, 1u,
                       out);
}

bm_status bm_gpu_geom_icp_fit(bm_gpu_geom *ctx,
                              const bm_gpu_geom_bvh *target_bvh, uint32_t n_src,
                              void *src_buf, const float *r_init,
                              const float *t_init,
                              const bm_geom_icp_params *params,
                              bm_geom_icp_info *out)
{
    return gpu_icp_run(ctx, target_bvh, n_src, src_buf, r_init, t_init, params,
                       10u, out);
}
