// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "linalg_pool.h"
#include <baremetal/cad.h>
#include <baremetal/timing.h>

#define HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range workers and verified MC tables from src/cpu_cad.c.
HIDDEN const uint8_t *bm_cad_mc_tri_count_table(void);
HIDDEN const uint8_t *bm_cad_mc_tri_table(void);
HIDDEN bm_status bm_cad_validate_curves(const bm_cad_curve_desc *desc,
                                        const float *ctrl, const float *knots);
HIDDEN bm_status bm_cad_validate_patches(uint32_t n_patches, uint32_t nu_ctrl,
                                         uint32_t nv_ctrl, uint32_t deg_u,
                                         uint32_t deg_v, uint32_t flags,
                                         const float *ctrl,
                                         const float *knots_u,
                                         const float *knots_v);
HIDDEN bm_status bm_cad_cpu_curve_eval_range(
    const bm_cad_curve_desc *desc, const float *ctrl, const float *knots,
    const float *u, const uint32_t *curve_ids, uint32_t lo, uint32_t hi,
    float *pos_out, float *d1_out, float *d2_out, float *tangent_out,
    float *kappa_out, float *tau_out, uint32_t threads);
HIDDEN bm_status bm_cad_cpu_surf_eval_range(
    const bm_cad_surf_desc *desc, const float *ctrl, const float *knots_u,
    const float *knots_v, const float *uv, const uint32_t *patch_ids,
    uint32_t lo, uint32_t hi, float *pos_out, float *normal_out, float *du_out,
    float *dv_out, float *duu_out, float *duv_out, float *dvv_out,
    bm_cad_surf_ff *ff_out, float *curv_out, uint32_t threads);
HIDDEN bm_status bm_cad_cpu_closest_point_range(
    const bm_cad_closest_desc *desc, const float *ctrl, const float *knots_u,
    const float *knots_v, const float *queries, const uint32_t *patch_ids,
    uint32_t lo, uint32_t hi, float *uv_out, float *pos_out, float *normal_out,
    uint32_t *patch_out, uint32_t *iters_out, uint32_t threads,
    uint32_t *conv_out);
HIDDEN bm_status bm_cad_cpu_ray_nurbs_range(
    const bm_cad_ray_desc *desc, const float *ctrl, const float *knots_u,
    const float *knots_v, const bm_cad_ray *rays, uint32_t lo, uint32_t hi,
    bm_cad_ray_hit *hits_out, uint32_t threads, uint32_t *hits_cnt_out);

// ---------------------------------------------------------------------------
// Constants, validation helpers, and parameter blocks
// ---------------------------------------------------------------------------

#define CAD_SPIN_TIMEOUT_NS 60000000000ull
#define CAD_TG 256u
#define CAD_ST_RANGE 1u
#define CAD_ST_NONFIN 2u
#define CAD_MAX_SCRATCH_TOTAL ((uint64_t)4u << 30)

#define CAD_HETERO_CAL_CALLS 2u
#define CAD_HETERO_RATE_WEIGHT 0.40
#define CAD_HETERO_SNAP_RATIO 1.35
#define CAD_HETERO_OH_CAP_NS 200000ull
#define CAD_HETERO_MIN_FRAC 0.08
#define CAD_HETERO_MAX_FRAC 0.992
#define CAD_HETERO_HYSTERESIS 0.015
#define CAD_HETERO_INIT_FRAC 0.82
#define CAD_HETERO_RECAL_CALLS 64u
#define CAD_HETERO_PROBE_SHIFT_MAX 6u
#define CAD_HETERO_CLEAR_WIN 0.60
#define CAD_HETERO_WALL_CREEP 1.0625

enum {
    CAD_OP_CURVE = 0,
    CAD_OP_SURF = 1,
    CAD_OP_CP = 2,
    CAD_OP_RAY = 3,
    CAD_OP_COUNT = 4
};

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_cad_mode m)
{
    return m >= BM_CAD_AUTO && m <= BM_CAD_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

// 4-byte aligned range check with strict 32-bit offset wraparound guard.
static inline int check_range(id<MTLBuffer> buf, id<MTLDevice> dev, size_t off,
                              uint64_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > (uint64_t)(buf.length - off)) return 0;
    if (need > (uint64_t)UINT32_MAX || off > (uint64_t)UINT32_MAX - need) {
        return 0;
    }
    return 1;
}

typedef struct cad_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    uint64_t len;
} cad_mtl_range;

static inline int mtl_ranges_overlap(cad_mtl_range a, cad_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0ull || b.len == 0ull ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (uint64_t)(b.off - a.off) < a.len;
    return (uint64_t)(a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const cad_mtl_range *outs, size_t n_outs,
                              const cad_mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0ull) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (mtl_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (mtl_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline uint32_t div_up_u32(uint32_t a, uint32_t b)
{
    return (a + b - 1u) / b;
}

static uint64_t mix_key(uint64_t a, uint64_t b, uint64_t c, uint64_t d)
{
    uint64_t h = a * 0x9e3779b97f4a7c15ull;
    h ^= (b + 0xbf58476d1ce4e5b9ull + (h << 6) + (h >> 2));
    h ^= (c + 0x94d049bb133111ebull + (h << 6) + (h >> 2));
    h ^= (d + 0x517cc1b727220a95ull + (h << 6) + (h >> 2));
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    return h == 0ull ? 1ull : h;
}

static uint32_t resolve_threads(const bm_cad_params *params, uint64_t work)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    const size_t cap = work > (1ull << 30) ? (size_t)(1ull << 30) : (size_t)work;
    uint32_t nt = bm_linalg_parts_for(cap);
    if (nt == 0u) nt = 1u;
    if (nt > BM_CAD_MAX_THREADS) nt = BM_CAD_MAX_THREADS;
    return nt;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_GPU || b == BM_ERR_GPU) return BM_ERR_GPU;
    if (a == BM_ERR_METAL || b == BM_ERR_METAL) return BM_ERR_METAL;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_status(uint32_t f)
{
    if ((f & CAD_ST_NONFIN) != 0u) return BM_ERR_NONFINITE;
    if ((f & CAD_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static void host_vec4_stats(const float *v4, uint32_t count, double *rms_out,
                            double *peak_out)
{
    double pk = 0.0;
    for (uint32_t i = 0u; i < count; i++) {
        const float *p = v4 + (size_t)i * 4u;
        for (int c = 0; c < 3; c++) {
            const double a = fabs((double)p[c]);
            if (a > pk) pk = a;
        }
    }
    double rms = 0.0;
    if (pk > 0.0 && count > 0u) {
        double ssq = 0.0;
        for (uint32_t i = 0u; i < count; i++) {
            const float *p = v4 + (size_t)i * 4u;
            for (int c = 0; c < 3; c++) {
                const double r = (double)p[c] / pk;
                ssq += r * r;
            }
        }
        rms = pk * sqrt(ssq / (3.0 * (double)count));
    }
    *rms_out = rms;
    *peak_out = pk;
}

static void host_ray_stats(const bm_cad_ray_hit *hits, uint32_t n_rays,
                           uint32_t *hcnt_out, double *rms_out,
                           double *peak_out)
{
    uint32_t hcnt = 0u;
    double pk = 0.0;
    for (uint32_t r = 0u; r < n_rays; r++) {
        if (hits[r].patch != BM_CAD_INVALID) {
            hcnt++;
            const double a = fabs((double)hits[r].t);
            if (a > pk) pk = a;
        }
    }
    double rms = 0.0;
    if (pk > 0.0 && hcnt > 0u) {
        double ssq = 0.0;
        for (uint32_t r = 0u; r < n_rays; r++) {
            if (hits[r].patch != BM_CAD_INVALID) {
                const double q = (double)hits[r].t / pk;
                ssq += q * q;
            }
        }
        rms = pk * sqrt(ssq / (double)hcnt);
    }
    *hcnt_out = hcnt;
    *rms_out = rms;
    *peak_out = pk;
}

// ---------------------------------------------------------------------------
// Host / MSL parameter blocks
// ---------------------------------------------------------------------------

typedef struct cad_curve_p {
    uint32_t n_curves;
    uint32_t n_ctrl;
    uint32_t degree;
    uint32_t n_eval;
    uint32_t total_eval;
    uint32_t flags;
    uint32_t k_max;
    uint32_t out_mask;
} cad_curve_p;

typedef struct cad_surf_p {
    uint32_t n_patches;
    uint32_t nu_ctrl;
    uint32_t nv_ctrl;
    uint32_t deg_u;
    uint32_t deg_v;
    uint32_t n_eval;
    uint32_t total_eval;
    uint32_t flags;
    uint32_t max_der;
    uint32_t out_mask;
    uint32_t pad0;
    uint32_t pad1;
} cad_surf_p;

typedef struct cad_tess_p {
    uint32_t n_patches;
    uint32_t nu_ctrl;
    uint32_t nv_ctrl;
    uint32_t deg_u;
    uint32_t deg_v;
    float chord_tol;
    uint32_t min_div;
    uint32_t max_div;
    uint32_t max_verts;
    uint32_t max_tris;
    uint32_t flags;
    uint32_t out_mask;
    uint32_t splits_per_patch;
    uint32_t n_scan_blks;
    uint32_t pad0;
    uint32_t pad1;
} cad_tess_p;

typedef struct cad_cp_p {
    uint32_t n_patches;
    uint32_t nu_ctrl;
    uint32_t nv_ctrl;
    uint32_t deg_u;
    uint32_t deg_v;
    uint32_t n_queries;
    uint32_t seed_grid;
    uint32_t max_iters;
    float tol;
    uint32_t flags;
    uint32_t out_mask;
    uint32_t pad0;
} cad_cp_p;

typedef struct cad_ray_p {
    uint32_t n_patches;
    uint32_t nu_ctrl;
    uint32_t nv_ctrl;
    uint32_t deg_u;
    uint32_t deg_v;
    uint32_t n_rays;
    uint32_t sub_grid;
    uint32_t max_iters;
    float tol;
    uint32_t flags;
    uint32_t n_nodes;
    uint32_t pad0;
} cad_ray_p;

typedef struct cad_csg_p {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t n_ops;
    float ox, oy, oz;
    float hx, hy, hz;
    float iso_level;
    uint32_t max_verts;
    uint32_t max_tris;
    uint32_t flags;
    uint32_t nbx;
    uint32_t nby;
    uint32_t nbz;
    uint32_t n_blk;
    uint32_t n_scan_blks;
    uint32_t pad0;
} cad_csg_p;

typedef struct cad_sum_p {
    uint32_t count;
    uint32_t kind; // 0 = float4 xyz (count), 1 = float4 xyz (counts[0]), 2 = ray_hit t
    uint32_t pad0;
    uint32_t pad1;
} cad_sum_p;

// ---------------------------------------------------------------------------
// Metal Shading Language source (compiled at runtime with MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *cad_msl_part1(void)
{
    return @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#pragma clang fp contract(off)\n"
    "\n"
    "constant uint CAD_TG = 256u;\n"
    "constant uint CAD_ST_RANGE = 1u;\n"
    "constant uint CAD_ST_NONFIN = 2u;\n"
    "constant uint CAD_FLAG_SHARED = 1u;\n"
    "constant uint CAD_INVALID = 0xFFFFFFFFu;\n"
    "constant float CAD_SLAB_EPS = 1.0e-5f;\n"
    "constant uint CAD_TESS_PROBE = 9u;\n"
    "constant uint k_cad_fast [[function_constant(0)]];\n"
    "\n"
    "struct CurveP {\n"
    "    uint n_curves, n_ctrl, degree, n_eval, total_eval, flags, k_max, out_mask;\n"
    "};\n"
    "struct SurfP {\n"
    "    uint n_patches, nu_ctrl, nv_ctrl, deg_u, deg_v, n_eval, total_eval, flags;\n"
    "    uint max_der, out_mask, pad0, pad1;\n"
    "};\n"
    "struct TessP {\n"
    "    uint n_patches, nu_ctrl, nv_ctrl, deg_u, deg_v;\n"
    "    float chord_tol;\n"
    "    uint min_div, max_div, max_verts, max_tris, flags, out_mask;\n"
    "    uint splits_per_patch, n_scan_blks, pad0, pad1;\n"
    "};\n"
    "struct CpP {\n"
    "    uint n_patches, nu_ctrl, nv_ctrl, deg_u, deg_v, n_queries, seed_grid, max_iters;\n"
    "    float tol;\n"
    "    uint flags, out_mask, pad0;\n"
    "};\n"
    "struct RayP {\n"
    "    uint n_patches, nu_ctrl, nv_ctrl, deg_u, deg_v, n_rays, sub_grid, max_iters;\n"
    "    float tol;\n"
    "    uint flags, n_nodes, pad0;\n"
    "};\n"
    "struct CsgP {\n"
    "    uint nx, ny, nz, n_ops;\n"
    "    float ox, oy, oz, hx, hy, hz, iso_level;\n"
    "    uint max_verts, max_tris, flags, nbx, nby, nbz, n_blk, n_scan_blks, pad0;\n"
    "};\n"
    "struct SumP { uint count, kind, pad0, pad1; };\n"
    "struct SurfFF { float E, F, G, L, M, N, pad0, pad1; };\n"
    "struct CadRay { packed_float3 org; float tmin; packed_float3 dir; float tmax; };\n"
    "struct CadRayHit {\n"
    "    packed_float3 pos; float t;\n"
    "    packed_float3 normal; uint patch;\n"
    "    float u; float v; uint iters; uint pad;\n"
    "};\n"
    "struct CsgOp { uint opcode; uint pad0; uint pad1; uint pad2; float a[16]; };\n"
    "struct CadAABB { packed_float3 bmin; float pad0; packed_float3 bmax; float pad1; };\n"
    "struct CadSeed { float x, y, z, u, v, pad; };\n"
    "struct CadSubBox { packed_float3 bmin; float u_mid; packed_float3 bmax; float v_mid; };\n"
    "struct CadBvhNode {\n"
    "    packed_float3 lmin; uint left;\n"
    "    packed_float3 lmax; uint lcount;\n"
    "    packed_float3 rmin; uint right;\n"
    "    packed_float3 rmax; uint rcount;\n"
    "};\n"
    "\n"
    "static inline float v3_dot(float3 a, float3 b) {\n"
    "    return fma(a.z, b.z, fma(a.y, b.y, a.x * b.x));\n"
    "}\n"
    "static inline float3 v3_cross(float3 a, float3 b) {\n"
    "    return float3(fma(a.y, b.z, -(a.z * b.y)),\n"
    "                  fma(a.z, b.x, -(a.x * b.z)),\n"
    "                  fma(a.x, b.y, -(a.y * b.x)));\n"
    "}\n"
    "static inline float v3_maxabs(float3 v) {\n"
    "    return max(fabs(v.x), max(fabs(v.y), fabs(v.z)));\n"
    "}\n"
    "static inline bool v3_isfinite(float3 v) {\n"
    "    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);\n"
    "}\n"
    "static inline float norm3_safe(float3 v) {\n"
    "    const float m = v3_maxabs(v);\n"
    "    if (!isfinite(m)) return m;\n"
    "    if (m == 0.0f) return 0.0f;\n"
    "    if (m >= 1.0e-15f && m <= 1.0e15f) {\n"
    "        return sqrt(fma(v.z, v.z, fma(v.y, v.y, v.x * v.x)));\n"
    "    }\n"
    "    const float3 s = v / m;\n"
    "    return m * sqrt(fma(s.z, s.z, fma(s.y, s.y, s.x * s.x)));\n"
    "}\n"
    "static inline float norm2_safe(float x, float y) {\n"
    "    const float m = max(fabs(x), fabs(y));\n"
    "    if (!isfinite(m)) return m;\n"
    "    if (m == 0.0f) return 0.0f;\n"
    "    if (m >= 1.0e-15f && m <= 1.0e15f) return sqrt(fma(y, y, x * x));\n"
    "    const float sx = x / m, sy = y / m;\n"
    "    return m * sqrt(fma(sy, sy, sx * sx));\n"
    "}\n"
    "static inline float3 v3_normalize_safe(float3 v, thread float &len_out) {\n"
    "    const float m = v3_maxabs(v);\n"
    "    if (!isfinite(m) || m == 0.0f) { len_out = m; return float3(0.0f); }\n"
    "    if (m >= 1.0e-15f && m <= 1.0e15f) {\n"
    "        const float l = sqrt(fma(v.z, v.z, fma(v.y, v.y, v.x * v.x)));\n"
    "        len_out = l;\n"
    "        return l > 0.0f ? (v / l) : float3(0.0f);\n"
    "    }\n"
    "    const float3 s = v / m;\n"
    "    const float sl = sqrt(fma(s.z, s.z, fma(s.y, s.y, s.x * s.x)));\n"
    "    len_out = m * sl;\n"
    "    return sl > 0.0f ? (s / sl) : float3(0.0f);\n"
    "}\n"
    "\n"
    "// Scaled sum-of-squares state (direct / sc division, overflow & FTZ safe).\n"
    "struct Ssq { float sc; float ssq; };\n"
    "static inline void ssq_add(thread Ssq &s, float x) {\n"
    "    const float ax = fabs(x);\n"
    "    if (ax == 0.0f) return;\n"
    "    if (s.sc == 0.0f) { s.sc = ax; s.ssq = 1.0f; return; }\n"
    "    if (ax > s.sc) {\n"
    "        const float r = s.sc / ax;\n"
    "        s.ssq = fma(s.ssq, r * r, 1.0f);\n"
    "        s.sc = ax;\n"
    "    } else {\n"
    "        const float r = ax / s.sc;\n"
    "        s.ssq = fma(r, r, s.ssq);\n"
    "    }\n"
    "}\n"
    "static inline Ssq ssq_merge(Ssq a, Ssq b) {\n"
    "    if (b.sc == 0.0f) return a;\n"
    "    if (a.sc == 0.0f) return b;\n"
    "    if (b.sc > a.sc) { Ssq t = a; a = b; b = t; }\n"
    "    const float r = b.sc / a.sc;\n"
    "    a.ssq = fma(b.ssq, r * r, a.ssq);\n"
    "    return a;\n"
    "}\n"
    "\n"
    "static inline uint find_span_dev(uint n_ctrl, uint p, float u, device const float *U) {\n"
    "    if (u >= U[n_ctrl]) {\n"
    "        uint s = n_ctrl - 1u;\n"
    "        while (s > p && U[s] >= U[n_ctrl]) s--;\n"
    "        return s;\n"
    "    }\n"
    "    if (u <= U[p]) {\n"
    "        uint s = p;\n"
    "        while (s + 1u < n_ctrl && U[s + 1u] <= U[p]) s++;\n"
    "        return s;\n"
    "    }\n"
    "    uint lo = p, hi = n_ctrl, mid = (lo + hi) >> 1;\n"
    "    while (u < U[mid] || u >= U[mid + 1u]) {\n"
    "        if (u < U[mid]) hi = mid; else lo = mid;\n"
    "        mid = (lo + hi) >> 1;\n"
    "    }\n"
    "    return mid;\n"
    "}\n"
    "\n"
    "static inline void basis_ders_dev(uint span, float u, uint p, uint max_der,\n"
    "                                  device const float *U, thread float ders[4][8]) {\n"
    "    float ndu[8][8];\n"
    "    float left[8], right[8];\n"
    "    ndu[0][0] = 1.0f;\n"
    "    for (uint j = 1u; j <= p; j++) {\n"
    "        left[j] = u - U[span + 1u - j];\n"
    "        right[j] = U[span + j] - u;\n"
    "        float saved = 0.0f;\n"
    "        for (uint r = 0u; r < j; r++) {\n"
    "            const float denom = right[r + 1u] + left[j - r];\n"
    "            ndu[j][r] = denom;\n"
    "            const float temp = ndu[r][j - 1u] / denom;\n"
    "            ndu[r][j] = fma(right[r + 1u], temp, saved);\n"
    "            saved = left[j - r] * temp;\n"
    "        }\n"
    "        ndu[j][j] = saved;\n"
    "    }\n"
    "    for (uint j = 0u; j <= p; j++) ders[0][j] = ndu[j][p];\n"
    "    const uint n_der = min(max_der, p);\n"
    "    for (uint k = 1u; k <= max_der; k++)\n"
    "        for (uint j = 0u; j <= p; j++) ders[k][j] = 0.0f;\n"
    "    if (n_der == 0u) return;\n"
    "    float a[2][4];\n"
    "    for (uint r = 0u; r <= p; r++) {\n"
    "        uint s1 = 0u, s2 = 1u;\n"
    "        a[0][0] = 1.0f;\n"
    "        for (uint k = 1u; k <= n_der; k++) {\n"
    "            float d = 0.0f;\n"
    "            const int rk = int(r) - int(k);\n"
    "            const int pk = int(p) - int(k);\n"
    "            if (int(r) >= int(k)) {\n"
    "                a[s2][0] = a[s1][0] / ndu[pk + 1][rk];\n"
    "                d = a[s2][0] * ndu[rk][pk];\n"
    "            }\n"
    "            const int j1 = (rk >= -1) ? 1 : -rk;\n"
    "            const int j2 = (int(r) - 1 <= pk) ? int(k) - 1 : int(p) - int(r);\n"
    "            for (int j = j1; j <= j2; j++) {\n"
    "                a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][rk + j];\n"
    "                d = fma(a[s2][j], ndu[rk + j][pk], d);\n"
    "            }\n"
    "            if (int(r) <= pk) {\n"
    "                a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r];\n"
    "                d = fma(a[s2][k], ndu[r][pk], d);\n"
    "            }\n"
    "            ders[k][r] = d;\n"
    "            uint tmp = s1; s1 = s2; s2 = tmp;\n"
    "        }\n"
    "    }\n"
    "    float fac = float(p);\n"
    "    for (uint k = 1u; k <= n_der; k++) {\n"
    "        for (uint j = 0u; j <= p; j++) ders[k][j] *= fac;\n"
    "        fac *= float(p - k);\n"
    "    }\n"
    "}\n"
    "\n"
    "struct SurfEv {\n"
    "    float3 pos, du, dv, duu, duv, dvv, normal;\n"
    "    SurfFF ff;\n"
    "    float4 curv;\n"
    "};\n"
    "\n"
    "static inline void basis_p3_dev(uint sp, float u, uint max_der,\n"
    "                                device const float *U,\n"
    "                                thread float4 &N, thread float4 &D1,\n"
    "                                thread float4 &D2, thread float4 &D3) {\n"
    "    const float k0 = U[sp - 2u], k1 = U[sp - 1u], k2 = U[sp];\n"
    "    const float k3 = U[sp + 1u], k4 = U[sp + 2u], k5 = U[sp + 3u];\n"
    "    const float d10 = k3 - k2;\n"
    "    const float b10 = (k3 - u) / d10, b11 = (u - k2) / d10;\n"
    "    const float d20 = k3 - k1, d21 = k4 - k2;\n"
    "    const float q0 = b10 / d20, q1 = b11 / d21;\n"
    "    const float b20 = (k3 - u) * q0;\n"
    "    const float b21 = fma(u - k1, q0, (k4 - u) * q1);\n"
    "    const float b22 = (u - k2) * q1;\n"
    "    const float d30 = k3 - k0, d31 = k4 - k1, d32 = k5 - k2;\n"
    "    const float t0 = b20 / d30, t1 = b21 / d31, t2 = b22 / d32;\n"
    "    N = float4((k3 - u) * t0, fma(u - k0, t0, (k4 - u) * t1),\n"
    "               fma(u - k1, t1, (k5 - u) * t2), (u - k2) * t2);\n"
    "    if (max_der >= 1u) {\n"
    "        D1 = float4(-3.0f * t0, 3.0f * (t0 - t1), 3.0f * (t1 - t2), 3.0f * t2);\n"
    "    }\n"
    "    if (max_der >= 2u) {\n"
    "        const float u0 = q0 / d30, u1 = (q0 - q1) / d31, u2 = q1 / d32;\n"
    "        D2 = float4(6.0f * u0, -6.0f * (u0 + u1), 6.0f * (u1 - u2), 6.0f * u2);\n"
    "    }\n"
    "    if (max_der >= 3u) {\n"
    "        const float i20 = (1.0f / d10) / d20, i21 = (1.0f / d10) / d21;\n"
    "        const float c0 = i20 / d30, c1 = (i20 + i21) / d31, c2 = i21 / d32;\n"
    "        D3 = float4(-6.0f * c0, 6.0f * (c0 + c1), -6.0f * (c1 + c2), 6.0f * c2);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void eval_surf_dev(uint nuc, uint nvc, uint pu, uint pv,\n"
    "                                 device const float4 *cp, device const float *ku,\n"
    "                                 device const float *kv, float u, float v,\n"
    "                                 uint max_der, bool want_n, bool want_ff,\n"
    "                                 bool want_c, thread SurfEv &out,\n"
    "                                 thread uint &fl) {\n"
    "    const uint su = find_span_dev(nuc, pu, u, ku);\n"
    "    const uint sv = find_span_dev(nvc, pv, v, kv);\n"
    "    float4 H00 = 0.0f, H10 = 0.0f, H01 = 0.0f, H20 = 0.0f, H11 = 0.0f, H02 = 0.0f;\n"
    "    int pe = 0, we = 0;\n"
    "    bool do_scale = false;\n"
    "    float pu_sc = 1.0f;\n"
    "    if (k_cad_fast == 3u) {\n"
    "        float4 bu0, bu1 = 0.0f, bu2 = 0.0f, bu3 = 0.0f;\n"
    "        float4 bv0, bv1 = 0.0f, bv2 = 0.0f, bv3 = 0.0f;\n"
    "        basis_p3_dev(su, u, max_der, ku, bu0, bu1, bu2, bu3);\n"
    "        basis_p3_dev(sv, v, max_der, kv, bv0, bv1, bv2, bv3);\n"
    "        float p_max = 0.0f, w_max = 0.0f;\n"
    "        for (uint i = 0u; i < 4u; i++) {\n"
    "            const uint rb = (su - 3u + i) * nvc + (sv - 3u);\n"
    "            const float4 q0 = cp[rb + 0u], q1 = cp[rb + 1u], q2 = cp[rb + 2u], q3 = cp[rb + 3u];\n"
    "            p_max = max(p_max, max(max(v3_maxabs(q0.xyz), v3_maxabs(q1.xyz)), max(v3_maxabs(q2.xyz), v3_maxabs(q3.xyz))));\n"
    "            w_max = max(w_max, max(max(q0.w, q1.w), max(q2.w, q3.w)));\n"
    "            const float4 h0 = float4(q0.xyz * q0.w, q0.w);\n"
    "            const float4 h1 = float4(q1.xyz * q1.w, q1.w);\n"
    "            const float4 h2 = float4(q2.xyz * q2.w, q2.w);\n"
    "            const float4 h3 = float4(q3.xyz * q3.w, q3.w);\n"
    "            const float4 t0 = fma(h3, bv0.w, fma(h2, bv0.z, fma(h1, bv0.y, h0 * bv0.x)));\n"
    "            const float ui0 = (i == 0u) ? bu0.x : ((i == 1u) ? bu0.y : ((i == 2u) ? bu0.z : bu0.w));\n"
    "            H00 = fma(t0, ui0, H00);\n"
    "            if (max_der >= 1u) {\n"
    "                const float4 t1 = fma(h3, bv1.w, fma(h2, bv1.z, fma(h1, bv1.y, h0 * bv1.x)));\n"
    "                const float ui1 = (i == 0u) ? bu1.x : ((i == 1u) ? bu1.y : ((i == 2u) ? bu1.z : bu1.w));\n"
    "                H10 = fma(t0, ui1, H10);\n"
    "                H01 = fma(t1, ui0, H01);\n"
    "                if (max_der >= 2u) {\n"
    "                    const float4 t2 = fma(h3, bv2.w, fma(h2, bv2.z, fma(h1, bv2.y, h0 * bv2.x)));\n"
    "                    const float ui2 = (i == 0u) ? bu2.x : ((i == 1u) ? bu2.y : ((i == 2u) ? bu2.z : bu2.w));\n"
    "                    H20 = fma(t0, ui2, H20);\n"
    "                    H11 = fma(t1, ui1, H11);\n"
    "                    H02 = fma(t2, ui0, H02);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if ((p_max > 0.0f && (p_max < 1.0e-8f || p_max > 1.0e8f)) ||\n"
    "            (w_max < 1.0e-8f || w_max > 1.0e8f)) {\n"
    "            if (p_max > 0.0f) (void)frexp(p_max, pe);\n"
    "            (void)frexp(w_max, we);\n"
    "            do_scale = true;\n"
    "            const float ps = ldexp(1.0f, -pe), ws = ldexp(1.0f, -we);\n"
    "            pu_sc = ldexp(1.0f, pe);\n"
    "            H00 = 0.0f; H10 = 0.0f; H01 = 0.0f; H20 = 0.0f; H11 = 0.0f; H02 = 0.0f;\n"
    "            for (uint i = 0u; i < 4u; i++) {\n"
    "                const uint rb = (su - 3u + i) * nvc + (sv - 3u);\n"
    "                const float4 q0 = cp[rb + 0u], q1 = cp[rb + 1u], q2 = cp[rb + 2u], q3 = cp[rb + 3u];\n"
    "                const float4 h0 = float4((q0.xyz * ps) * (q0.w * ws), q0.w * ws);\n"
    "                const float4 h1 = float4((q1.xyz * ps) * (q1.w * ws), q1.w * ws);\n"
    "                const float4 h2 = float4((q2.xyz * ps) * (q2.w * ws), q2.w * ws);\n"
    "                const float4 h3 = float4((q3.xyz * ps) * (q3.w * ws), q3.w * ws);\n"
    "                const float4 t0 = fma(h3, bv0.w, fma(h2, bv0.z, fma(h1, bv0.y, h0 * bv0.x)));\n"
    "                const float ui0 = (i == 0u) ? bu0.x : ((i == 1u) ? bu0.y : ((i == 2u) ? bu0.z : bu0.w));\n"
    "                H00 = fma(t0, ui0, H00);\n"
    "                if (max_der >= 1u) {\n"
    "                    const float4 t1 = fma(h3, bv1.w, fma(h2, bv1.z, fma(h1, bv1.y, h0 * bv1.x)));\n"
    "                    const float ui1 = (i == 0u) ? bu1.x : ((i == 1u) ? bu1.y : ((i == 2u) ? bu1.z : bu1.w));\n"
    "                    H10 = fma(t0, ui1, H10);\n"
    "                    H01 = fma(t1, ui0, H01);\n"
    "                    if (max_der >= 2u) {\n"
    "                        const float4 t2 = fma(h3, bv2.w, fma(h2, bv2.z, fma(h1, bv2.y, h0 * bv2.x)));\n"
    "                        const float ui2 = (i == 0u) ? bu2.x : ((i == 1u) ? bu2.y : ((i == 2u) ? bu2.z : bu2.w));\n"
    "                        H20 = fma(t0, ui2, H20);\n"
    "                        H11 = fma(t1, ui1, H11);\n"
    "                        H02 = fma(t2, ui0, H02);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        float du_b[4][8], dv_b[4][8];\n"
    "        basis_ders_dev(su, u, pu, max_der, ku, du_b);\n"
    "        basis_ders_dev(sv, v, pv, max_der, kv, dv_b);\n"
    "        float p_max = 0.0f, w_max = 0.0f;\n"
    "        for (uint i = 0u; i <= pu; i++) {\n"
    "            const uint rbase = (su - pu + i) * nvc + (sv - pv);\n"
    "            for (uint j = 0u; j <= pv; j++) {\n"
    "                const float4 q = cp[rbase + j];\n"
    "                p_max = max(p_max, v3_maxabs(q.xyz));\n"
    "                w_max = max(w_max, q.w);\n"
    "            }\n"
    "        }\n"
    "        if ((p_max > 0.0f && (p_max < 1.0e-8f || p_max > 1.0e8f)) ||\n"
    "            (w_max < 1.0e-8f || w_max > 1.0e8f)) {\n"
    "            if (p_max > 0.0f) (void)frexp(p_max, pe);\n"
    "            (void)frexp(w_max, we);\n"
    "            do_scale = true;\n"
    "        }\n"
    "        const float ps = do_scale ? ldexp(1.0f, -pe) : 1.0f;\n"
    "        const float ws = do_scale ? ldexp(1.0f, -we) : 1.0f;\n"
    "        pu_sc = do_scale ? ldexp(1.0f, pe) : 1.0f;\n"
    "        for (uint i = 0u; i <= pu; i++) {\n"
    "            const uint rbase = (su - pu + i) * nvc + (sv - pv);\n"
    "            float4 t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;\n"
    "            for (uint j = 0u; j <= pv; j++) {\n"
    "                float4 q = cp[rbase + j];\n"
    "                const float3 p3 = do_scale ? (q.xyz * ps) : q.xyz;\n"
    "                const float wj = do_scale ? (q.w * ws) : q.w;\n"
    "                const float4 hw = float4(p3 * wj, wj);\n"
    "                t0 = fma(hw, dv_b[0][j], t0);\n"
    "                if (max_der >= 1u) t1 = fma(hw, dv_b[1][j], t1);\n"
    "                if (max_der >= 2u) t2 = fma(hw, dv_b[2][j], t2);\n"
    "            }\n"
    "            H00 = fma(t0, du_b[0][i], H00);\n"
    "            if (max_der >= 1u) {\n"
    "                H10 = fma(t0, du_b[1][i], H10);\n"
    "                H01 = fma(t1, du_b[0][i], H01);\n"
    "            }\n"
    "            if (max_der >= 2u) {\n"
    "                H20 = fma(t0, du_b[2][i], H20);\n"
    "                H11 = fma(t1, du_b[1][i], H11);\n"
    "                H02 = fma(t2, du_b[0][i], H02);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (H00.w < 1.0e-30f) {\n"
    "        float du_b[4][8], dv_b[4][8];\n"
    "        basis_ders_dev(su, u, pu, max_der, ku, du_b);\n"
    "        basis_ders_dev(sv, v, pv, max_der, kv, dv_b);\n"
    "        float w_act = 0.0f;\n"
    "        for (uint i = 0u; i <= pu; i++) {\n"
    "            if (!(du_b[0][i] > 0.0f)) continue;\n"
    "            const uint rbase = (su - pu + i) * nvc + (sv - pv);\n"
    "            for (uint j = 0u; j <= pv; j++) {\n"
    "                if (dv_b[0][j] > 0.0f) w_act = max(w_act, cp[rbase + j].w);\n"
    "            }\n"
    "        }\n"
    "        if (w_act > 0.0f) {\n"
    "            int wae = 0;\n"
    "            (void)frexp(w_act, wae);\n"
    "            const float ps_a = do_scale ? ldexp(1.0f, -pe) : 1.0f;\n"
    "            const float ws_a = ldexp(1.0f, -wae);\n"
    "            H00 = 0.0f; H10 = 0.0f; H01 = 0.0f; H20 = 0.0f; H11 = 0.0f; H02 = 0.0f;\n"
    "            for (uint i = 0u; i <= pu; i++) {\n"
    "                const uint rbase = (su - pu + i) * nvc + (sv - pv);\n"
    "                float4 t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;\n"
    "                for (uint j = 0u; j <= pv; j++) {\n"
    "                    const float4 q = cp[rbase + j];\n"
    "                    const float3 p3 = do_scale ? (q.xyz * ps_a) : q.xyz;\n"
    "                    const float wj = q.w * ws_a;\n"
    "                    const float4 hw = float4(p3 * wj, wj);\n"
    "                    if (dv_b[0][j] != 0.0f) t0 = fma(hw, dv_b[0][j], t0);\n"
    "                    if (max_der >= 1u && dv_b[1][j] != 0.0f) t1 = fma(hw, dv_b[1][j], t1);\n"
    "                    if (max_der >= 2u && dv_b[2][j] != 0.0f) t2 = fma(hw, dv_b[2][j], t2);\n"
    "                }\n"
    "                if (du_b[0][i] != 0.0f) H00 = fma(t0, du_b[0][i], H00);\n"
    "                if (max_der >= 1u) {\n"
    "                    if (du_b[1][i] != 0.0f) H10 = fma(t0, du_b[1][i], H10);\n"
    "                    if (du_b[0][i] != 0.0f) H01 = fma(t1, du_b[0][i], H01);\n"
    "                }\n"
    "                if (max_der >= 2u) {\n"
    "                    if (du_b[2][i] != 0.0f) H20 = fma(t0, du_b[2][i], H20);\n"
    "                    if (du_b[1][i] != 0.0f) H11 = fma(t1, du_b[1][i], H11);\n"
    "                    if (du_b[0][i] != 0.0f) H02 = fma(t2, du_b[0][i], H02);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    const float w00 = H00.w;\n"
    "    const float3 sn = H00.xyz / w00;\n"
    "    out.pos = do_scale ? (sn * pu_sc) : sn;\n"
    "    if (!v3_isfinite(out.pos)) fl |= CAD_ST_NONFIN;\n"
    "    if (max_der == 0u) return;\n"
    "    const float3 sun = fma(-H10.w, sn, H10.xyz) / w00;\n"
    "    const float3 svn = fma(-H01.w, sn, H01.xyz) / w00;\n"
    "    out.du = do_scale ? (sun * pu_sc) : sun;\n"
    "    out.dv = do_scale ? (svn * pu_sc) : svn;\n"
    "    if (!v3_isfinite(out.du) || !v3_isfinite(out.dv)) fl |= CAD_ST_NONFIN;\n"
    "    float nlen = 0.0f;\n"
    "    float3 nhat = float3(0.0f);\n"
    "    int de = 0;\n"
    "    bool do_dscale = false;\n"
    "    float3 sus = sun, svs = svn;\n"
    "    if (want_n || want_ff || want_c) {\n"
    "        const float d1m = max(v3_maxabs(sun), v3_maxabs(svn));\n"
    "        if (d1m > 0.0f && (d1m < 1.0e-6f || d1m > 1.0e6f)) {\n"
    "            (void)frexp(d1m, de);\n"
    "            do_dscale = true;\n"
    "            sus = float3(ldexp(sun.x, -de), ldexp(sun.y, -de), ldexp(sun.z, -de));\n"
    "            svs = float3(ldexp(svn.x, -de), ldexp(svn.y, -de), ldexp(svn.z, -de));\n"
    "        }\n"
    "        nhat = v3_normalize_safe(v3_cross(sus, svs), nlen);\n"
    "        out.normal = nhat;\n"
    "        if (!v3_isfinite(nhat)) fl |= CAD_ST_NONFIN;\n"
    "    }\n"
    "    if (max_der < 2u) return;\n"
    "    const float3 suun = fma(-H20.w, sn, fma(-2.0f * H10.w, sun, H20.xyz)) / w00;\n"
    "    const float3 suvn = fma(-H11.w, sn, fma(-H01.w, sun, fma(-H10.w, svn, H11.xyz))) / w00;\n"
    "    const float3 svvn = fma(-H02.w, sn, fma(-2.0f * H01.w, svn, H02.xyz)) / w00;\n"
    "    out.duu = do_scale ? (suun * pu_sc) : suun;\n"
    "    out.duv = do_scale ? (suvn * pu_sc) : suvn;\n"
    "    out.dvv = do_scale ? (svvn * pu_sc) : svvn;\n"
    "    if (!v3_isfinite(out.duu) || !v3_isfinite(out.duv) || !v3_isfinite(out.dvv)) fl |= CAD_ST_NONFIN;\n"
    "    if (!want_ff && !want_c) return;\n"
    "    const float3 suus = do_dscale ? float3(ldexp(suun.x, -2 * de), ldexp(suun.y, -2 * de), ldexp(suun.z, -2 * de)) : suun;\n"
    "    const float3 suvs = do_dscale ? float3(ldexp(suvn.x, -2 * de), ldexp(suvn.y, -2 * de), ldexp(suvn.z, -2 * de)) : suvn;\n"
    "    const float3 svvs = do_dscale ? float3(ldexp(svvn.x, -2 * de), ldexp(svvn.y, -2 * de), ldexp(svvn.z, -2 * de)) : svvn;\n"
    "    const float En = v3_dot(sus, sus), Fn = v3_dot(sus, svs), Gn = v3_dot(svs, svs);\n"
    "    const float Ln = v3_dot(suus, nhat), Mn = v3_dot(suvs, nhat), Nn = v3_dot(svvs, nhat);\n"
    "    if (want_ff) {\n"
    "        const int eff_e1 = 2 * (pe + de), eff_e2 = pe + 2 * de;\n"
    "        out.ff.E = (do_scale || do_dscale) ? ldexp(En, eff_e1) : En;\n"
    "        out.ff.F = (do_scale || do_dscale) ? ldexp(Fn, eff_e1) : Fn;\n"
    "        out.ff.G = (do_scale || do_dscale) ? ldexp(Gn, eff_e1) : Gn;\n"
    "        out.ff.L = (do_scale || do_dscale) ? ldexp(Ln, eff_e2) : Ln;\n"
    "        out.ff.M = (do_scale || do_dscale) ? ldexp(Mn, eff_e2) : Mn;\n"
    "        out.ff.N = (do_scale || do_dscale) ? ldexp(Nn, eff_e2) : Nn;\n"
    "        out.ff.pad0 = 0.0f; out.ff.pad1 = 0.0f;\n"
    "        if (!isfinite(out.ff.E) || !isfinite(out.ff.F) || !isfinite(out.ff.G) ||\n"
    "            !isfinite(out.ff.L) || !isfinite(out.ff.M) || !isfinite(out.ff.N)) fl |= CAD_ST_NONFIN;\n"
    "    }\n"
    "    if (want_c) {\n"
    "        float Kn = 0.0f, Hn = 0.0f, k1n = 0.0f, k2n = 0.0f;\n"
    "        if (nlen > 0.0f) {\n"
    "            const float det1 = nlen * nlen;\n"
    "            if (det1 > 0.0f) {\n"
    "                const float mn2 = Mn * Mn;\n"
    "                const float ln_m2 = fma(Ln, Nn, -mn2) + fma(-Mn, Mn, mn2);\n"
    "                const float fm = Fn * Mn;\n"
    "                const float fm_e = fma(-Fn, Mn, fm);\n"
    "                const float gl_fm = fma(Gn, Ln, -fm) + fm_e;\n"
    "                const float en_fm = fma(En, Nn, -fm) + fm_e;\n"
    "                const float fn_p = Fn * Nn;\n"
    "                const float gm_fn = fma(Gn, Mn, -fn_p) + fma(-Fn, Nn, fn_p);\n"
    "                const float fl_p = Fn * Ln;\n"
    "                const float em_fl = fma(En, Mn, -fl_p) + fma(-Fn, Ln, fl_p);\n"
    "                Kn = ln_m2 / det1;\n"
    "                Hn = (gl_fm + en_fm) / (2.0f * det1);\n"
    "                const float hdiff = (gl_fm - en_fm) / (2.0f * det1);\n"
    "                const float b0 = gm_fn / det1;\n"
    "                const float c0 = em_fl / det1;\n"
    "                const float rd = sqrt(max(0.0f, fma(hdiff, hdiff, b0 * c0)));\n"
    "                k1n = Hn + rd; k2n = Hn - rd;\n"
    "            }\n"
    "        }\n"
    "        out.curv = float4(do_scale ? ldexp(Kn, -2 * pe) : Kn,\n"
    "                          do_scale ? ldexp(Hn, -pe) : Hn,\n"
    "                          do_scale ? ldexp(k1n, -pe) : k1n,\n"
    "                          do_scale ? ldexp(k2n, -pe) : k2n);\n"
    "        if (!isfinite(out.curv.x) || !isfinite(out.curv.y) ||\n"
    "            !isfinite(out.curv.z) || !isfinite(out.curv.w)) fl |= CAD_ST_NONFIN;\n"
    "    }\n"
    "}\n"
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Utility, validation, and scaled summary kernels\n"
    "// -------------------------------------------------------------------\n"
    "kernel void cad_zero_u32(device uint *buf [[buffer(0)]],\n"
    "                         constant uint &n [[buffer(1)]],\n"
    "                         uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < n) buf[gid] = 0u;\n"
    "}\n"
    "\n"
    "kernel void cad_val_curves(device const float4 *ctrl [[buffer(0)]],\n"
    "                           device const float *knots [[buffer(1)]],\n"
    "                           device atomic_uint *st_buf [[buffer(2)]],\n"
    "                           constant CurveP &P [[buffer(3)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    const uint tot_cp = P.n_curves * P.n_ctrl;\n"
    "    const uint nk_sets = (P.flags & CAD_FLAG_SHARED) != 0u ? 1u : P.n_curves;\n"
    "    const uint nk = P.n_ctrl + P.degree + 1u;\n"
    "    uint fl = 0u;\n"
    "    if (gid < tot_cp) {\n"
    "        const float4 q = ctrl[gid];\n"
    "        if (!isfinite(q.x) || !isfinite(q.y) || !isfinite(q.z) || !isfinite(q.w)) fl |= CAD_ST_NONFIN;\n"
    "        else if (q.w <= 0.0f) fl |= CAD_ST_RANGE;\n"
    "    }\n"
    "    if (gid < nk_sets * nk) {\n"
    "        const uint c = gid / nk;\n"
    "        const uint i = gid - c * nk;\n"
    "        const float ki = knots[gid];\n"
    "        if (!isfinite(ki)) fl |= CAD_ST_NONFIN;\n"
    "        else {\n"
    "            if (i > 0u) {\n"
    "                const float kp = knots[gid - 1u];\n"
    "                if (isfinite(kp) && ki < kp) fl |= CAD_ST_RANGE;\n"
    "            }\n"
    "            if (i == P.n_ctrl) {\n"
    "                const float kd = knots[c * nk + P.degree];\n"
    "                if (isfinite(kd) && !(kd < ki)) fl |= CAD_ST_RANGE;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (fl != 0u) atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void cad_val_patches(device const float4 *ctrl [[buffer(0)]],\n"
    "                            device const float *ku [[buffer(1)]],\n"
    "                            device const float *kv [[buffer(2)]],\n"
    "                            device atomic_uint *st_buf [[buffer(3)]],\n"
    "                            constant SurfP &P [[buffer(4)]],\n"
    "                            uint gid [[thread_position_in_grid]]) {\n"
    "    const uint tot_cp = P.n_patches * P.nu_ctrl * P.nv_ctrl;\n"
    "    const uint nk_sets = (P.flags & CAD_FLAG_SHARED) != 0u ? 1u : P.n_patches;\n"
    "    const uint nku = P.nu_ctrl + P.deg_u + 1u;\n"
    "    const uint nkv = P.nv_ctrl + P.deg_v + 1u;\n"
    "    uint fl = 0u;\n"
    "    if (gid < tot_cp) {\n"
    "        const float4 q = ctrl[gid];\n"
    "        if (!isfinite(q.x) || !isfinite(q.y) || !isfinite(q.z) || !isfinite(q.w)) fl |= CAD_ST_NONFIN;\n"
    "        else if (q.w <= 0.0f) fl |= CAD_ST_RANGE;\n"
    "    }\n"
    "    if (gid < nk_sets * nku) {\n"
    "        const uint p = gid / nku;\n"
    "        const uint i = gid - p * nku;\n"
    "        const float ki = ku[gid];\n"
    "        if (!isfinite(ki)) fl |= CAD_ST_NONFIN;\n"
    "        else {\n"
    "            if (i > 0u && isfinite(ku[gid - 1u]) && ki < ku[gid - 1u]) fl |= CAD_ST_RANGE;\n"
    "            if (i == P.nu_ctrl && isfinite(ku[p * nku + P.deg_u]) && !(ku[p * nku + P.deg_u] < ki)) fl |= CAD_ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    if (gid < nk_sets * nkv) {\n"
    "        const uint p = gid / nkv;\n"
    "        const uint i = gid - p * nkv;\n"
    "        const float ki = kv[gid];\n"
    "        if (!isfinite(ki)) fl |= CAD_ST_NONFIN;\n"
    "        else {\n"
    "            if (i > 0u && isfinite(kv[gid - 1u]) && ki < kv[gid - 1u]) fl |= CAD_ST_RANGE;\n"
    "            if (i == P.nv_ctrl && isfinite(kv[p * nkv + P.deg_v]) && !(kv[p * nkv + P.deg_v] < ki)) fl |= CAD_ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    if (fl != 0u) atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void cad_summary(device const float4 *v4 [[buffer(0)]],\n"
    "                        device const CadRayHit *hits [[buffer(1)]],\n"
    "                        device const uint *counts [[buffer(2)]],\n"
    "                        device const uint *aux_cnt [[buffer(3)]],\n"
    "                        device const uint *st_buf [[buffer(4)]],\n"
    "                        device float *sum_out [[buffer(5)]],\n"
    "                        constant SumP &P [[buffer(6)]],\n"
    "                        uint tid [[thread_index_in_threadgroup]],\n"
    "                        uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                        uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    const uint st = st_buf[0];\n"
    "    if (st != 0u) {\n"
    "        if (tid == 0u) {\n"
    "            sum_out[0] = 0.0f; sum_out[1] = 0.0f; sum_out[2] = 0.0f;\n"
    "            sum_out[3] = ((st & CAD_ST_NONFIN) != 0u) ? 1.0f : 2.0f;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    const uint cnt = (P.kind == 1u) ? counts[0] : P.count;\n"
    "    Ssq loc = {0.0f, 0.0f};\n"
    "    uint valid_n = 0u;\n"
    "    if (P.kind == 2u) {\n"
    "        for (uint i = tid; i < cnt; i += CAD_TG) {\n"
    "            if (hits[i].patch != CAD_INVALID) {\n"
    "                ssq_add(loc, hits[i].t);\n"
    "                valid_n++;\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = tid; i < cnt; i += CAD_TG) {\n"
    "            const float4 q = v4[i];\n"
    "            ssq_add(loc, q.x); ssq_add(loc, q.y); ssq_add(loc, q.z);\n"
    "        }\n"
    "        valid_n = cnt;\n"
    "    }\n"
    "    threadgroup float tg_sc[8];\n"
    "    threadgroup float tg_sq[8];\n"
    "    threadgroup uint tg_vn[8];\n"
    "    // Simdgroup tree merge\n"
    "    for (uint off = 16u; off > 0u; off >>= 1) {\n"
    "        Ssq o = {simd_shuffle_down(loc.sc, off), simd_shuffle_down(loc.ssq, off)};\n"
    "        loc = ssq_merge(loc, o);\n"
    "    }\n"
    "    const uint sg_vn = (P.kind == 2u) ? simd_sum(valid_n) : 0u;\n"
    "    if (sgl == 0u) { tg_sc[sg] = loc.sc; tg_sq[sg] = loc.ssq; tg_vn[sg] = sg_vn; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        Ssq tot = {0.0f, 0.0f};\n"
    "        uint vn = 0u;\n"
    "        for (uint k = 0u; k < 8u; k++) {\n"
    "            tot = ssq_merge(tot, Ssq{tg_sc[k], tg_sq[k]});\n"
    "            vn += tg_vn[k];\n"
    "        }\n"
    "        const float denom = (P.kind == 2u) ? float(max(vn, 1u)) : float(max(cnt, 1u)) * 3.0f;\n"
    "        const float rms = (tot.sc > 0.0f && ((P.kind == 2u) ? (vn > 0u) : (cnt > 0u))) ? (tot.sc * sqrt(tot.ssq / denom)) : 0.0f;\n"
    "        sum_out[0] = rms;\n"
    "        sum_out[1] = tot.sc;\n"
    "        sum_out[2] = (P.kind == 1u) ? float(counts[1]) : ((P.kind == 2u) ? float(vn) : float(aux_cnt[0]));\n"
    "        sum_out[3] = 0.0f;\n"
    "    }\n"
    "}\n"
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Pillar 1: Batched Rational NURBS Curve Evaluation\n"
    "// -------------------------------------------------------------------\n"
    "kernel void cad_curve_eval(device const float4 *ctrl [[buffer(0)]],\n"
    "                           device const float *knots [[buffer(1)]],\n"
    "                           device const float *u_arr [[buffer(2)]],\n"
    "                           device const uint *curve_ids [[buffer(3)]],\n"
    "                           device float4 *pos_out [[buffer(4)]],\n"
    "                           device float4 *d1_out [[buffer(5)]],\n"
    "                           device float4 *d2_out [[buffer(6)]],\n"
    "                           device float4 *tan_out [[buffer(7)]],\n"
    "                           device float *kap_out [[buffer(8)]],\n"
    "                           device float *tau_out [[buffer(9)]],\n"
    "                           device atomic_uint *st_buf [[buffer(10)]],\n"
    "                           constant CurveP &P [[buffer(11)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.n_eval) return;\n"
    "    const float u = u_arr[gid];\n"
    "    uint fl = 0u;\n"
    "    if (!isfinite(u)) fl |= CAD_ST_NONFIN;\n"
    "    uint cid = 0u;\n"
    "    if ((P.out_mask & 1u) != 0u) {\n"
    "        cid = curve_ids[gid];\n"
    "        if (cid >= P.n_curves) fl |= CAD_ST_RANGE;\n"
    "    } else if (P.n_curves > 1u) {\n"
    "        cid = gid / (P.total_eval / P.n_curves);\n"
    "    }\n"
    "    const uint pre_st = atomic_load_explicit(&st_buf[0], memory_order_relaxed);\n"
    "    if (fl != 0u) {\n"
    "        atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    if (pre_st != 0u) return;\n"
    "    const uint nk = P.n_ctrl + P.degree + 1u;\n"
    "    device const float *kc = ((P.flags & CAD_FLAG_SHARED) != 0u) ? knots : (knots + cid * nk);\n"
    "    if (u < kc[P.degree] || u > kc[P.n_ctrl]) {\n"
    "        atomic_fetch_or_explicit(&st_buf[0], CAD_ST_RANGE, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    device const float4 *cc = ctrl + cid * P.n_ctrl;\n"
    "    const uint p = P.degree;\n"
    "    const uint span = find_span_dev(P.n_ctrl, p, u, kc);\n"
    "    int pe = 0, we = 0;\n"
    "    bool do_scale = false;\n"
    "    float pu_sc = 1.0f;\n"
    "    float4 H0 = 0.0f, H1 = 0.0f, H2 = 0.0f, H3 = 0.0f;\n"
    "    if (k_cad_fast == 3u) {\n"
    "        float4 N, D1 = 0.0f, D2 = 0.0f, D3 = 0.0f;\n"
    "        basis_p3_dev(span, u, P.k_max, kc, N, D1, D2, D3);\n"
    "        const float4 q0 = cc[span - 3u], q1 = cc[span - 2u], q2 = cc[span - 1u], q3 = cc[span];\n"
    "        const float p_max = max(max(v3_maxabs(q0.xyz), v3_maxabs(q1.xyz)), max(v3_maxabs(q2.xyz), v3_maxabs(q3.xyz)));\n"
    "        const float w_max = max(max(q0.w, q1.w), max(q2.w, q3.w));\n"
    "        float ps = 1.0f, ws = 1.0f;\n"
    "        if ((p_max > 0.0f && (p_max < 1.0e-8f || p_max > 1.0e8f)) || (w_max < 1.0e-8f || w_max > 1.0e8f)) {\n"
    "            if (p_max > 0.0f) (void)frexp(p_max, pe); (void)frexp(w_max, we);\n"
    "            do_scale = true; ps = ldexp(1.0f, -pe); ws = ldexp(1.0f, -we); pu_sc = ldexp(1.0f, pe);\n"
    "        }\n"
    "        const float4 h0 = float4((q0.xyz * ps) * (q0.w * ws), q0.w * ws);\n"
    "        const float4 h1 = float4((q1.xyz * ps) * (q1.w * ws), q1.w * ws);\n"
    "        const float4 h2 = float4((q2.xyz * ps) * (q2.w * ws), q2.w * ws);\n"
    "        const float4 h3 = float4((q3.xyz * ps) * (q3.w * ws), q3.w * ws);\n"
    "        H0 = fma(h3, N.w, fma(h2, N.z, fma(h1, N.y, h0 * N.x)));\n"
    "        if (P.k_max >= 1u) H1 = fma(h3, D1.w, fma(h2, D1.z, fma(h1, D1.y, h0 * D1.x)));\n"
    "        if (P.k_max >= 2u) H2 = fma(h3, D2.w, fma(h2, D2.z, fma(h1, D2.y, h0 * D2.x)));\n"
    "        if (P.k_max >= 3u) H3 = fma(h3, D3.w, fma(h2, D3.z, fma(h1, D3.y, h0 * D3.x)));\n"
    "    } else if (k_cad_fast == 5u) {\n"
    "        const float k0 = kc[span-4u], k1 = kc[span-3u], k2 = kc[span-2u], k3 = kc[span-1u], k4 = kc[span];\n"
    "        const float k5 = kc[span+1u], k6 = kc[span+2u], k7 = kc[span+3u], k8 = kc[span+4u], k9 = kc[span+5u];\n"
    "        const float d10 = k5 - k4;\n"
    "        const float b10 = (k5 - u) / d10, b11 = (u - k4) / d10;\n"
    "        const float d20 = k5 - k3, d21 = k6 - k4;\n"
    "        const float t20 = b10 / d20, t21 = b11 / d21;\n"
    "        const float b20 = (k5 - u) * t20, b21 = fma(u - k3, t20, (k6 - u) * t21), b22 = (u - k4) * t21;\n"
    "        const float d30 = k5 - k2, d31 = k6 - k3, d32 = k7 - k4;\n"
    "        const float t30 = b20 / d30, t31 = b21 / d31, t32 = b22 / d32;\n"
    "        const float b30 = (k5 - u) * t30, b31 = fma(u - k2, t30, (k6 - u) * t31);\n"
    "        const float b32 = fma(u - k3, t31, (k7 - u) * t32), b33 = (u - k4) * t32;\n"
    "        const float d40 = k5 - k1, d41 = k6 - k2, d42 = k7 - k3, d43 = k8 - k4;\n"
    "        const float t40 = b30 / d40, t41 = b31 / d41, t42 = b32 / d42, t43 = b33 / d43;\n"
    "        const float b40 = (k5 - u) * t40, b41 = fma(u - k1, t40, (k6 - u) * t41);\n"
    "        const float b42 = fma(u - k2, t41, (k7 - u) * t42), b43 = fma(u - k3, t42, (k8 - u) * t43);\n"
    "        const float b44 = (u - k4) * t43;\n"
    "        const float d50 = k5 - k0, d51 = k6 - k1, d52 = k7 - k2, d53 = k8 - k3, d54 = k9 - k4;\n"
    "        const float s0 = b40 / d50, s1 = b41 / d51, s2 = b42 / d52, s3 = b43 / d53, s4 = b44 / d54;\n"
    "        const float n0 = (k5 - u) * s0, n1 = fma(u - k0, s0, (k6 - u) * s1);\n"
    "        const float n2 = fma(u - k1, s1, (k7 - u) * s2), n3 = fma(u - k2, s2, (k8 - u) * s3);\n"
    "        const float n4 = fma(u - k3, s3, (k9 - u) * s4), n5 = (u - k4) * s4;\n"
    "        const float4 q0 = cc[span-5u], q1 = cc[span-4u], q2 = cc[span-3u];\n"
    "        const float4 q3 = cc[span-2u], q4 = cc[span-1u], q5 = cc[span];\n"
    "        const float p_max = max(max(max(v3_maxabs(q0.xyz), v3_maxabs(q1.xyz)), max(v3_maxabs(q2.xyz), v3_maxabs(q3.xyz))), max(v3_maxabs(q4.xyz), v3_maxabs(q5.xyz)));\n"
    "        const float w_max = max(max(max(q0.w, q1.w), max(q2.w, q3.w)), max(q4.w, q5.w));\n"
    "        float ps = 1.0f, ws = 1.0f;\n"
    "        if ((p_max > 0.0f && (p_max < 1.0e-8f || p_max > 1.0e8f)) || (w_max < 1.0e-8f || w_max > 1.0e8f)) {\n"
    "            if (p_max > 0.0f) (void)frexp(p_max, pe); (void)frexp(w_max, we);\n"
    "            do_scale = true; ps = ldexp(1.0f, -pe); ws = ldexp(1.0f, -we); pu_sc = ldexp(1.0f, pe);\n"
    "        }\n"
    "        const float4 h0 = float4((q0.xyz * ps) * (q0.w * ws), q0.w * ws);\n"
    "        const float4 h1 = float4((q1.xyz * ps) * (q1.w * ws), q1.w * ws);\n"
    "        const float4 h2 = float4((q2.xyz * ps) * (q2.w * ws), q2.w * ws);\n"
    "        const float4 h3 = float4((q3.xyz * ps) * (q3.w * ws), q3.w * ws);\n"
    "        const float4 h4 = float4((q4.xyz * ps) * (q4.w * ws), q4.w * ws);\n"
    "        const float4 h5 = float4((q5.xyz * ps) * (q5.w * ws), q5.w * ws);\n"
    "        H0 = fma(h5, n5, fma(h4, n4, fma(h3, n3, fma(h2, n2, fma(h1, n1, h0 * n0)))));\n"
    "        if (P.k_max >= 1u) {\n"
    "            H1 = 5.0f * fma(h5, s4, fma(h4, s3 - s4, fma(h3, s2 - s3, fma(h2, s1 - s2, fma(h1, s0 - s1, -h0 * s0)))));\n"
    "        }\n"
    "        if (P.k_max >= 2u) {\n"
    "            const float u0 = -t40 / d50, u1 = (t40 - t41) / d51, u2 = (t41 - t42) / d52, u3 = (t42 - t43) / d53, u4 = t43 / d54;\n"
    "            H2 = 20.0f * fma(h5, u4, fma(h4, u3 - u4, fma(h3, u2 - u3, fma(h2, u1 - u2, fma(h1, u0 - u1, -h0 * u0)))));\n"
    "        }\n"
    "        if (P.k_max >= 3u) {\n"
    "            const float r0 = -t30 / d40, r1 = (t30 - t31) / d41, r2 = (t31 - t32) / d42, r3 = t32 / d43;\n"
    "            const float v0 = -r0 / d50, v1 = (r0 - r1) / d51, v2 = (r1 - r2) / d52, v3 = (r2 - r3) / d53, v4 = r3 / d54;\n"
    "            H3 = 60.0f * fma(h5, v4, fma(h4, v3 - v4, fma(h3, v2 - v3, fma(h2, v1 - v2, fma(h1, v0 - v1, -h0 * v0)))));\n"
    "        }\n"
    "    } else {\n"
    "        float ders[4][8];\n"
    "        basis_ders_dev(span, u, p, P.k_max, kc, ders);\n"
    "        float p_max = 0.0f, w_max = 0.0f;\n"
    "        for (uint j = 0u; j <= p; j++) {\n"
    "            const float4 q = cc[span - p + j];\n"
    "            p_max = max(p_max, v3_maxabs(q.xyz));\n"
    "            w_max = max(w_max, q.w);\n"
    "        }\n"
    "        if ((p_max > 0.0f && (p_max < 1.0e-8f || p_max > 1.0e8f)) ||\n"
    "            (w_max < 1.0e-8f || w_max > 1.0e8f)) {\n"
    "            if (p_max > 0.0f) (void)frexp(p_max, pe);\n"
    "            (void)frexp(w_max, we);\n"
    "            do_scale = true;\n"
    "        }\n"
    "        const float ps = do_scale ? ldexp(1.0f, -pe) : 1.0f;\n"
    "        const float ws = do_scale ? ldexp(1.0f, -we) : 1.0f;\n"
    "        pu_sc = do_scale ? ldexp(1.0f, pe) : 1.0f;\n"
    "        for (uint j = 0u; j <= p; j++) {\n"
    "            const float4 q = cc[span - p + j];\n"
    "            const float3 p3 = do_scale ? (q.xyz * ps) : q.xyz;\n"
    "            const float wj = do_scale ? (q.w * ws) : q.w;\n"
    "            const float4 hw = float4(p3 * wj, wj);\n"
    "            H0 = fma(hw, ders[0][j], H0);\n"
    "            if (P.k_max >= 1u) H1 = fma(hw, ders[1][j], H1);\n"
    "            if (P.k_max >= 2u) H2 = fma(hw, ders[2][j], H2);\n"
    "            if (P.k_max >= 3u) H3 = fma(hw, ders[3][j], H3);\n"
    "        }\n"
    "    }\n"
    "    if (H0.w < 1.0e-30f) {\n"
    "        float ders[4][8];\n"
    "        basis_ders_dev(span, u, p, P.k_max, kc, ders);\n"
    "        float w_act = 0.0f;\n"
    "        for (uint j = 0u; j <= p; j++) {\n"
    "            if (ders[0][j] > 0.0f) w_act = max(w_act, cc[span - p + j].w);\n"
    "        }\n"
    "        if (w_act > 0.0f) {\n"
    "            int wae = 0;\n"
    "            (void)frexp(w_act, wae);\n"
    "            const float ps_a = do_scale ? ldexp(1.0f, -pe) : 1.0f;\n"
    "            const float ws_a = ldexp(1.0f, -wae);\n"
    "            H0 = 0.0f; H1 = 0.0f; H2 = 0.0f; H3 = 0.0f;\n"
    "            for (uint j = 0u; j <= p; j++) {\n"
    "                const float4 q = cc[span - p + j];\n"
    "                const float3 p3 = do_scale ? (q.xyz * ps_a) : q.xyz;\n"
    "                const float wj = q.w * ws_a;\n"
    "                const float4 hw = float4(p3 * wj, wj);\n"
    "                if (ders[0][j] != 0.0f) H0 = fma(hw, ders[0][j], H0);\n"
    "                if (P.k_max >= 1u && ders[1][j] != 0.0f) H1 = fma(hw, ders[1][j], H1);\n"
    "                if (P.k_max >= 2u && ders[2][j] != 0.0f) H2 = fma(hw, ders[2][j], H2);\n"
    "                if (P.k_max >= 3u && ders[3][j] != 0.0f) H3 = fma(hw, ders[3][j], H3);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    const float w0 = H0.w;\n"
    "    const float3 cn = H0.xyz / w0;\n"
    "    const float3 pos = do_scale ? (cn * pu_sc) : cn;\n"
    "    if (!v3_isfinite(pos)) fl |= CAD_ST_NONFIN;\n"
    "    pos_out[gid] = float4(pos, 0.0f);\n"
    "    if (P.k_max >= 1u) {\n"
    "        const float3 c1n = fma(-H1.w, cn, H1.xyz) / w0;\n"
    "        if ((P.out_mask & 2u) != 0u) {\n"
    "            const float3 d1 = do_scale ? (c1n * pu_sc) : c1n;\n"
    "            if (!v3_isfinite(d1)) fl |= CAD_ST_NONFIN;\n"
    "            d1_out[gid] = float4(d1, 0.0f);\n"
    "        }\n"
    "        float l1 = 0.0f;\n"
    "        const float3 tn = v3_normalize_safe(c1n, l1);\n"
    "        if ((P.out_mask & 8u) != 0u) {\n"
    "            if (!v3_isfinite(tn)) fl |= CAD_ST_NONFIN;\n"
    "            tan_out[gid] = float4(tn, 0.0f);\n"
    "        }\n"
    "        if (P.k_max >= 2u) {\n"
    "            const float3 c2n = fma(-H2.w, cn, fma(-2.0f * H1.w, c1n, H2.xyz)) / w0;\n"
    "            if ((P.out_mask & 4u) != 0u) {\n"
    "                const float3 d2 = do_scale ? (c2n * pu_sc) : c2n;\n"
    "                if (!v3_isfinite(d2)) fl |= CAD_ST_NONFIN;\n"
    "                d2_out[gid] = float4(d2, 0.0f);\n"
    "            }\n"
    "            int de = 0;\n"
    "            const bool do_dscale = (l1 > 0.0f && (l1 < 1.0e-6f || l1 > 1.0e6f));\n"
    "            if (do_dscale) (void)frexp(l1, de);\n"
    "            const float3 c1s = do_dscale ? float3(ldexp(c1n.x, -de), ldexp(c1n.y, -de), ldexp(c1n.z, -de)) : c1n;\n"
    "            const float3 c2s = do_dscale ? float3(ldexp(c2n.x, -2 * de), ldexp(c2n.y, -2 * de), ldexp(c2n.z, -2 * de)) : c2n;\n"
    "            const float l1s = do_dscale ? ldexp(l1, -de) : l1;\n"
    "            const float3 bn = v3_cross(c1s, c2s);\n"
    "            const float lb = norm3_safe(bn);\n"
    "            if ((P.out_mask & 16u) != 0u) {\n"
    "                float kn = (l1s > 0.0f && lb > 0.0f) ? (((lb / l1s) / l1s) / l1s) : 0.0f;\n"
    "                const float kap = do_scale ? ldexp(kn, -pe) : kn;\n"
    "                if (!isfinite(kap)) fl |= CAD_ST_NONFIN;\n"
    "                kap_out[gid] = kap;\n"
    "            }\n"
    "            if (P.k_max >= 3u && (P.out_mask & 32u) != 0u) {\n"
    "                const float3 c3n = fma(-H3.w, cn, fma(-3.0f * H2.w, c1n, fma(-3.0f * H1.w, c2n, H3.xyz))) / w0;\n"
    "                const float3 c3s = do_dscale ? float3(ldexp(c3n.x, -3 * de), ldexp(c3n.y, -3 * de), ldexp(c3n.z, -3 * de)) : c3n;\n"
    "                const float l2s = norm3_safe(c2s);\n"
    "                float taun = 0.0f;\n"
    "                if (lb > 1.0e-12f * l1s * (l2s + 1.0e-30f)) {\n"
    "                    taun = (v3_dot(bn, c3s) / lb) / lb;\n"
    "                }\n"
    "                const float tau = do_scale ? ldexp(taun, -pe) : taun;\n"
    "                if (!isfinite(tau)) fl |= CAD_ST_NONFIN;\n"
    "                tau_out[gid] = tau;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (fl != 0u) atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Pillar 2: Batched Tensor-Product Rational NURBS Surface Evaluation\n"
    "// -------------------------------------------------------------------\n"
    "kernel void cad_surf_eval(device const float4 *ctrl [[buffer(0)]],\n"
    "                          device const float *ku [[buffer(1)]],\n"
    "                          device const float *kv [[buffer(2)]],\n"
    "                          device const float2 *uv_arr [[buffer(3)]],\n"
    "                          device const uint *patch_ids [[buffer(4)]],\n"
    "                          device float4 *pos_out [[buffer(5)]],\n"
    "                          device float4 *nrm_out [[buffer(6)]],\n"
    "                          device float4 *du_out [[buffer(7)]],\n"
    "                          device float4 *dv_out [[buffer(8)]],\n"
    "                          device float4 *duu_out [[buffer(9)]],\n"
    "                          device float4 *duv_out [[buffer(10)]],\n"
    "                          device float4 *dvv_out [[buffer(11)]],\n"
    "                          device SurfFF *ff_out [[buffer(12)]],\n"
    "                          device float4 *curv_out [[buffer(13)]],\n"
    "                          device atomic_uint *st_buf [[buffer(14)]],\n"
    "                          constant SurfP &P [[buffer(15)]],\n"
    "                          uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.n_eval) return;\n"
    "    const float2 uv = uv_arr[gid];\n"
    "    uint fl = 0u;\n"
    "    if (!isfinite(uv.x) || !isfinite(uv.y)) fl |= CAD_ST_NONFIN;\n"
    "    uint pid = 0u;\n"
    "    if ((P.out_mask & 1u) != 0u) {\n"
    "        pid = patch_ids[gid];\n"
    "        if (pid >= P.n_patches) fl |= CAD_ST_RANGE;\n"
    "    } else if (P.n_patches > 1u) {\n"
    "        pid = gid / (P.total_eval / P.n_patches);\n"
    "    }\n"
    "    const uint pre_st = atomic_load_explicit(&st_buf[0], memory_order_relaxed);\n"
    "    if (fl != 0u) {\n"
    "        atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    if (pre_st != 0u) return;\n"
    "    const uint nku = P.nu_ctrl + P.deg_u + 1u;\n"
    "    const uint nkv = P.nv_ctrl + P.deg_v + 1u;\n"
    "    device const float *kup = ((P.flags & CAD_FLAG_SHARED) != 0u) ? ku : (ku + pid * nku);\n"
    "    device const float *kvp = ((P.flags & CAD_FLAG_SHARED) != 0u) ? kv : (kv + pid * nkv);\n"
    "    if (uv.x < kup[P.deg_u] || uv.x > kup[P.nu_ctrl] || uv.y < kvp[P.deg_v] || uv.y > kvp[P.nv_ctrl]) {\n"
    "        atomic_fetch_or_explicit(&st_buf[0], CAD_ST_RANGE, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    device const float4 *cp = ctrl + pid * (P.nu_ctrl * P.nv_ctrl);\n"
    "    SurfEv ev;\n"
    "    eval_surf_dev(P.nu_ctrl, P.nv_ctrl, P.deg_u, P.deg_v, cp, kup, kvp,\n"
    "                  uv.x, uv.y, P.max_der, (P.out_mask & 2u) != 0u,\n"
    "                  (P.out_mask & 128u) != 0u, (P.out_mask & 256u) != 0u, ev, fl);\n"
    "    pos_out[gid] = float4(ev.pos, 0.0f);\n"
    "    if ((P.out_mask & 2u) != 0u) nrm_out[gid] = float4(ev.normal, 0.0f);\n"
    "    if ((P.out_mask & 4u) != 0u) du_out[gid] = float4(ev.du, 0.0f);\n"
    "    if ((P.out_mask & 8u) != 0u) dv_out[gid] = float4(ev.dv, 0.0f);\n"
    "    if ((P.out_mask & 16u) != 0u) duu_out[gid] = float4(ev.duu, 0.0f);\n"
    "    if ((P.out_mask & 32u) != 0u) duv_out[gid] = float4(ev.duv, 0.0f);\n"
    "    if ((P.out_mask & 64u) != 0u) dvv_out[gid] = float4(ev.dvv, 0.0f);\n"
    "    if ((P.out_mask & 128u) != 0u) ff_out[gid] = ev.ff;\n"
    "    if ((P.out_mask & 256u) != 0u) curv_out[gid] = ev.curv;\n"
    "    if (fl != 0u) atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "}\n";
}

static NSString *cad_msl_part2(void)
{
    return @
    "// -------------------------------------------------------------------\n"
    "// Pillar 3: Single-CB Adaptive Chordal-Error NURBS Tessellation\n"
    "// -------------------------------------------------------------------\n"
    "static inline uint tess_div_bound(float span_len, float m_diag, float tol,\n"
    "                                  uint min_d, uint max_d) {\n"
    "    if (!(m_diag > 0.0f) || !(span_len > 0.0f)) return min_d;\n"
    "    const float ratio = m_diag / (3.2f * tol);\n"
    "    if (!isfinite(ratio)) return max_d;\n"
    "    const float nf = ceil(span_len * sqrt(ratio));\n"
    "    if (!isfinite(nf) || nf >= float(max_d)) return max_d;\n"
    "    const uint n = uint(nf);\n"
    "    return n < min_d ? min_d : n;\n"
    "}\n"
    "\n"
    "kernel void cad_tess_measure(device const float4 *ctrl [[buffer(0)]],\n"
    "                             device const float *ku [[buffer(1)]],\n"
    "                             device const float *kv [[buffer(2)]],\n"
    "                             device uint *nu_arr [[buffer(3)]],\n"
    "                             device uint *nv_arr [[buffer(4)]],\n"
    "                             device uint *vc_arr [[buffer(5)]],\n"
    "                             device uint *tc_arr [[buffer(6)]],\n"
    "                             device uint2 *pdivs_out [[buffer(7)]],\n"
    "                             device atomic_uint *st_buf [[buffer(8)]],\n"
    "                             constant TessP &P [[buffer(9)]],\n"
    "                             uint p [[threadgroup_position_in_grid]],\n"
    "                             uint tid [[thread_index_in_threadgroup]],\n"
    "                             uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                             uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    if (p >= P.n_patches) return;\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "    const uint nku = P.nu_ctrl + P.deg_u + 1u;\n"
    "    const uint nkv = P.nv_ctrl + P.deg_v + 1u;\n"
    "    device const float *kup = ((P.flags & CAD_FLAG_SHARED) != 0u) ? ku : (ku + p * nku);\n"
    "    device const float *kvp = ((P.flags & CAD_FLAG_SHARED) != 0u) ? kv : (kv + p * nkv);\n"
    "    device const float4 *cp = ctrl + p * (P.nu_ctrl * P.nv_ctrl);\n"
    "    const float u0 = kup[P.deg_u], u1 = kup[P.nu_ctrl];\n"
    "    const float v0 = kvp[P.deg_v], v1 = kvp[P.nv_ctrl];\n"
    "    const float du = u1 - u0, dv = v1 - v0;\n"
    "    float luu = 0.0f, luv = 0.0f, lvv = 0.0f;\n"
    "    uint fl = 0u;\n"
    "    if (tid < CAD_TESS_PROBE * CAD_TESS_PROBE) {\n"
    "        const uint iu = tid / CAD_TESS_PROBE;\n"
    "        const uint iv = tid - iu * CAD_TESS_PROBE;\n"
    "        const float u = fma(float(iu) / float(CAD_TESS_PROBE - 1u), du, u0);\n"
    "        const float v = fma(float(iv) / float(CAD_TESS_PROBE - 1u), dv, v0);\n"
    "        SurfEv ev;\n"
    "        eval_surf_dev(P.nu_ctrl, P.nv_ctrl, P.deg_u, P.deg_v, cp, kup, kvp,\n"
    "                      u, v, 2u, false, false, false, ev, fl);\n"
    "        luu = norm3_safe(ev.duu);\n"
    "        luv = norm3_safe(ev.duv);\n"
    "        lvv = norm3_safe(ev.dvv);\n"
    "    }\n"
    "    if (fl != 0u) atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "    luu = simd_max(luu); luv = simd_max(luv); lvv = simd_max(lvv);\n"
    "    threadgroup float tg_uu[4], tg_uv[4], tg_vv[4];\n"
    "    if (sgl == 0u) { tg_uu[sg] = luu; tg_uv[sg] = luv; tg_vv[sg] = lvv; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        const float m_uu = max(max(tg_uu[0], tg_uu[1]), max(tg_uu[2], tg_uu[3]));\n"
    "        const float m_uv = max(max(tg_uv[0], tg_uv[1]), max(tg_uv[2], tg_uv[3]));\n"
    "        const float m_vv = max(max(tg_vv[0], tg_vv[1]), max(tg_vv[2], tg_vv[3]));\n"
    "        const uint nu = tess_div_bound(du, m_uu + m_uv, P.chord_tol, P.min_div, P.max_div);\n"
    "        const uint nv = tess_div_bound(dv, m_vv + m_uv, P.chord_tol, P.min_div, P.max_div);\n"
    "        nu_arr[p] = nu; nv_arr[p] = nv;\n"
    "        vc_arr[p] = (nu + 1u) * (nv + 1u);\n"
    "        tc_arr[p] = 2u * nu * nv;\n"
    "        if ((P.out_mask & 2u) != 0u) pdivs_out[p] = uint2(nu, nv);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void cad_tess_scan_blk(device const uint *vc [[buffer(0)]],\n"
    "                              device const uint *tc [[buffer(1)]],\n"
    "                              device uint *v_off [[buffer(2)]],\n"
    "                              device uint *t_off [[buffer(3)]],\n"
    "                              device uint *blk_v [[buffer(4)]],\n"
    "                              device uint *blk_t [[buffer(5)]],\n"
    "                              device const uint *st_buf [[buffer(6)]],\n"
    "                              constant TessP &P [[buffer(7)]],\n"
    "                              uint tgid [[threadgroup_position_in_grid]],\n"
    "                              uint tid [[thread_index_in_threadgroup]],\n"
    "                              uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                              uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    const uint gid = tgid * CAD_TG + tid;\n"
    "    const bool ok = (st_buf[0] == 0u && gid < P.n_patches);\n"
    "    const uint vv = ok ? vc[gid] : 0u;\n"
    "    const uint tt = ok ? tc[gid] : 0u;\n"
    "    const uint v_ex = simd_prefix_exclusive_sum(vv);\n"
    "    const uint t_ex = simd_prefix_exclusive_sum(tt);\n"
    "    threadgroup uint sg_v[8], sg_t[8];\n"
    "    if (sgl == 31u) { sg_v[sg] = v_ex + vv; sg_t[sg] = t_ex + tt; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint av = 0u, at = 0u;\n"
    "        for (uint k = 0u; k < 8u; k++) {\n"
    "            const uint dv = sg_v[k], dt = sg_t[k];\n"
    "            sg_v[k] = av; sg_t[k] = at;\n"
    "            av += dv; at += dt;\n"
    "        }\n"
    "        blk_v[tgid] = av; blk_t[tgid] = at;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (gid < P.n_patches) {\n"
    "        v_off[gid] = sg_v[sg] + v_ex;\n"
    "        t_off[gid] = sg_t[sg] + t_ex;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void cad_tess_scan_top(device uint *blk_v [[buffer(0)]],\n"
    "                              device uint *blk_t [[buffer(1)]],\n"
    "                              device uint *counts_out [[buffer(2)]],\n"
    "                              device uint *ind_args [[buffer(3)]],\n"
    "                              device atomic_uint *st_buf [[buffer(4)]],\n"
    "                              constant TessP &P [[buffer(5)]],\n"
    "                              uint tid [[thread_index_in_threadgroup]]) {\n"
    "    if (tid != 0u) return;\n"
    "    const uint st = atomic_load_explicit(&st_buf[0], memory_order_relaxed);\n"
    "    if (st != 0u) {\n"
    "        counts_out[0] = 0u; counts_out[1] = 0u;\n"
    "        ind_args[0] = 0u; ind_args[1] = 1u; ind_args[2] = 1u;\n"
    "        ind_args[3] = 0u; ind_args[4] = 1u; ind_args[5] = 1u;\n"
    "        return;\n"
    "    }\n"
    "    ulong tv = 0ul, tt = 0ul;\n"
    "    for (uint b = 0u; b < P.n_scan_blks; b++) {\n"
    "        const uint dv = blk_v[b], dt = blk_t[b];\n"
    "        blk_v[b] = uint(tv); blk_t[b] = uint(tt);\n"
    "        tv += dv; tt += dt;\n"
    "    }\n"
    "    const uint c0 = (tv <= 0xFFFFFFFFul) ? uint(tv) : 0xFFFFFFFFu;\n"
    "    const uint c1 = (tt <= 0xFFFFFFFFul) ? uint(tt) : 0xFFFFFFFFu;\n"
    "    counts_out[0] = c0; counts_out[1] = c1;\n"
    "    atomic_store_explicit(&st_buf[2], c0, memory_order_relaxed);\n"
    "    atomic_store_explicit(&st_buf[3], c1, memory_order_relaxed);\n"
    "    if (tv > ulong(P.max_verts) || tt > ulong(P.max_tris)) {\n"
    "        atomic_fetch_or_explicit(&st_buf[0], CAD_ST_RANGE, memory_order_relaxed);\n"
    "        ind_args[0] = 0u; ind_args[1] = 1u; ind_args[2] = 1u;\n"
    "        ind_args[3] = 0u; ind_args[4] = 1u; ind_args[5] = 1u;\n"
    "        return;\n"
    "    }\n"
    "    ind_args[0] = P.n_patches * P.splits_per_patch; ind_args[1] = 1u; ind_args[2] = 1u;\n"
    "    ind_args[3] = P.n_patches; ind_args[4] = 1u; ind_args[5] = 1u;\n"
    "}\n"
    "\n"
    "kernel void cad_tess_scan_add(device uint *v_off [[buffer(0)]],\n"
    "                              device uint *t_off [[buffer(1)]],\n"
    "                              device const uint *blk_v [[buffer(2)]],\n"
    "                              device const uint *blk_t [[buffer(3)]],\n"
    "                              device const uint *st_buf [[buffer(4)]],\n"
    "                              constant TessP &P [[buffer(5)]],\n"
    "                              uint tgid [[threadgroup_position_in_grid]],\n"
    "                              uint tid [[thread_index_in_threadgroup]]) {\n"
    "    if (st_buf[0] != 0u) return;\n"
    "    const uint gid = tgid * CAD_TG + tid;\n"
    "    if (gid < P.n_patches) {\n"
    "        v_off[gid] += blk_v[tgid];\n"
    "        t_off[gid] += blk_t[tgid];\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void cad_tess_emit_verts(device const float4 *ctrl [[buffer(0)]],\n"
    "                                device const float *ku [[buffer(1)]],\n"
    "                                device const float *kv [[buffer(2)]],\n"
    "                                device const uint *nu_arr [[buffer(3)]],\n"
    "                                device const uint *nv_arr [[buffer(4)]],\n"
    "                                device const uint *v_off [[buffer(5)]],\n"
    "                                device float4 *verts_out [[buffer(6)]],\n"
    "                                device float4 *nrms_out [[buffer(7)]],\n"
    "                                device float2 *uvs_out [[buffer(8)]],\n"
    "                                device atomic_uint *st_buf [[buffer(9)]],\n"
    "                                constant TessP &P [[buffer(10)]],\n"
    "                                uint tgid [[threadgroup_position_in_grid]],\n"
    "                                uint tid [[thread_index_in_threadgroup]],\n"
    "                                uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                                uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "    const uint splits = P.splits_per_patch;\n"
    "    const uint p = tgid / splits;\n"
    "    const uint sp = tgid - p * splits;\n"
    "    if (p >= P.n_patches) return;\n"
    "    const uint nuc = P.nu_ctrl, nvc = P.nv_ctrl;\n"
    "    const uint pu = P.deg_u, pv = P.deg_v;\n"
    "    const uint nku = nuc + pu + 1u, nkv = nvc + pv + 1u;\n"
    "    device const float *kup = ((P.flags & CAD_FLAG_SHARED) != 0u) ? ku : (ku + p * nku);\n"
    "    device const float *kvp = ((P.flags & CAD_FLAG_SHARED) != 0u) ? kv : (kv + p * nkv);\n"
    "    device const float4 *cp_dev = ctrl + p * (nuc * nvc);\n"
    "    const uint nu = nu_arr[p], nv = nv_arr[p];\n"
    "    const uint nv1 = nv + 1u, vb = v_off[p];\n"
    "    const float u0 = kup[pu], u1 = kup[nuc], du = u1 - u0;\n"
    "    const float v0 = kvp[pv], v1 = kvp[nvc], dv = v1 - v0;\n"
    "    uint fl = 0u;\n"
    "\n"
    "    if (nuc * nvc <= 256u && nvc <= 16u) {\n"
    "        threadgroup float4 tg_cp[256];\n"
    "        threadgroup float4 tg_r0[8][16];\n"
    "        threadgroup float4 tg_ru[8][16];\n"
    "        threadgroup float tg_pm[8], tg_wm[8];\n"
    "        const uint ncp = nuc * nvc;\n"
    "        float lpm = 0.0f, lwm = 0.0f;\n"
    "        if (tid < ncp) {\n"
    "            const float4 q = cp_dev[tid];\n"
    "            tg_cp[tid] = q;\n"
    "            lpm = v3_maxabs(q.xyz); lwm = q.w;\n"
    "        }\n"
    "        lpm = simd_max(lpm); lwm = simd_max(lwm);\n"
    "        if (sgl == 0u) { tg_pm[sg] = lpm; tg_wm[sg] = lwm; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float p_max = 0.0f, w_max = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) {\n"
    "            p_max = max(p_max, tg_pm[k]);\n"
    "            w_max = max(w_max, tg_wm[k]);\n"
    "        }\n"
    "        int pe = 0, we = 0;\n"
    "        bool do_scale = false;\n"
    "        if ((p_max > 0.0f && (p_max < 1.0e-8f || p_max > 1.0e8f)) ||\n"
    "            (w_max < 1.0e-8f || w_max > 1.0e8f)) {\n"
    "            if (p_max > 0.0f) (void)frexp(p_max, pe);\n"
    "            (void)frexp(w_max, we);\n"
    "            do_scale = true;\n"
    "        }\n"
    "        const float ps = do_scale ? ldexp(1.0f, -pe) : 1.0f;\n"
    "        const float ws = do_scale ? ldexp(1.0f, -we) : 1.0f;\n"
    "        const float pu_sc = do_scale ? ldexp(1.0f, pe) : 1.0f;\n"
    "        // Row-precontracted simdgroup loop (uniform iu across all 32 slots)\n"
    "        for (uint iu = sp + sg * splits; iu <= nu; iu += 8u * splits) {\n"
    "            const float u = (iu == nu) ? u1 : fma(float(iu) / float(nu), du, u0);\n"
    "            const uint su = find_span_dev(nuc, pu, u, kup);\n"
    "            if (k_cad_fast == 3u) {\n"
    "                float4 bu0, bu1 = 0.0f, bu2 = 0.0f, bu3 = 0.0f;\n"
    "                basis_p3_dev(su, u, 1u, kup, bu0, bu1, bu2, bu3);\n"
    "                if (sgl < nvc) {\n"
    "                    const float4 q0 = tg_cp[(su - 3u) * nvc + sgl];\n"
    "                    const float4 q1 = tg_cp[(su - 2u) * nvc + sgl];\n"
    "                    const float4 q2 = tg_cp[(su - 1u) * nvc + sgl];\n"
    "                    const float4 q3 = tg_cp[su * nvc + sgl];\n"
    "                    const float4 h0 = float4((q0.xyz * ps) * (q0.w * ws), q0.w * ws);\n"
    "                    const float4 h1 = float4((q1.xyz * ps) * (q1.w * ws), q1.w * ws);\n"
    "                    const float4 h2 = float4((q2.xyz * ps) * (q2.w * ws), q2.w * ws);\n"
    "                    const float4 h3 = float4((q3.xyz * ps) * (q3.w * ws), q3.w * ws);\n"
    "                    tg_r0[sg][sgl] = fma(h3, bu0.w, fma(h2, bu0.z, fma(h1, bu0.y, h0 * bu0.x)));\n"
    "                    tg_ru[sg][sgl] = fma(h3, bu1.w, fma(h2, bu1.z, fma(h1, bu1.y, h0 * bu1.x)));\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint iv = sgl; iv <= nv; iv += 32u) {\n"
    "                    const float v = (iv == nv) ? v1 : fma(float(iv) / float(nv), dv, v0);\n"
    "                    const uint sv = find_span_dev(nvc, 3u, v, kvp);\n"
    "                    float4 bv0, bv1 = 0.0f, bv2 = 0.0f, bv3 = 0.0f;\n"
    "                    basis_p3_dev(sv, v, 1u, kvp, bv0, bv1, bv2, bv3);\n"
    "                    const float4 r0 = tg_r0[sg][sv - 3u], r1 = tg_r0[sg][sv - 2u];\n"
    "                    const float4 r2 = tg_r0[sg][sv - 1u], r3 = tg_r0[sg][sv];\n"
    "                    const float4 u0r = tg_ru[sg][sv - 3u], u1r = tg_ru[sg][sv - 2u];\n"
    "                    const float4 u2r = tg_ru[sg][sv - 1u], u3r = tg_ru[sg][sv];\n"
    "                    const float4 H00 = fma(r3, bv0.w, fma(r2, bv0.z, fma(r1, bv0.y, r0 * bv0.x)));\n"
    "                    const float4 H10 = fma(u3r, bv0.w, fma(u2r, bv0.z, fma(u1r, bv0.y, u0r * bv0.x)));\n"
    "                    const float4 H01 = fma(r3, bv1.w, fma(r2, bv1.z, fma(r1, bv1.y, r0 * bv1.x)));\n"
    "                    const float w00 = H00.w;\n"
    "                    const float3 sn = H00.xyz / w00;\n"
    "                    const float3 sun = fma(-H10.w, sn, H10.xyz) / w00;\n"
    "                    const float3 svn = fma(-H01.w, sn, H01.xyz) / w00;\n"
    "                    const float3 pos = do_scale ? (sn * pu_sc) : sn;\n"
    "                    float nlen = 0.0f;\n"
    "                    const float3 nhat = v3_normalize_safe(v3_cross(sun, svn), nlen);\n"
    "                    if (!v3_isfinite(pos) || !v3_isfinite(nhat)) fl |= CAD_ST_NONFIN;\n"
    "                    const uint vid = vb + iu * nv1 + iv;\n"
    "                    verts_out[vid] = float4(pos, 0.0f);\n"
    "                    nrms_out[vid] = float4(nhat, 0.0f);\n"
    "                    if ((P.out_mask & 1u) != 0u) uvs_out[vid] = float2(u, v);\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            } else {\n"
    "                float du_b[4][8];\n"
    "                basis_ders_dev(su, u, pu, 1u, kup, du_b);\n"
    "                if (sgl < nvc) {\n"
    "                    float4 r0 = 0.0f, ru = 0.0f;\n"
    "                    for (uint i = 0u; i <= pu; i++) {\n"
    "                        const float4 q = tg_cp[(su - pu + i) * nvc + sgl];\n"
    "                        const float3 p3 = do_scale ? (q.xyz * ps) : q.xyz;\n"
    "                        const float wj = do_scale ? (q.w * ws) : q.w;\n"
    "                        const float4 hw = float4(p3 * wj, wj);\n"
    "                        r0 = fma(hw, du_b[0][i], r0);\n"
    "                        ru = fma(hw, du_b[1][i], ru);\n"
    "                    }\n"
    "                    tg_r0[sg][sgl] = r0;\n"
    "                    tg_ru[sg][sgl] = ru;\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint iv = sgl; iv <= nv; iv += 32u) {\n"
    "                    const float v = (iv == nv) ? v1 : fma(float(iv) / float(nv), dv, v0);\n"
    "                    const uint sv = find_span_dev(nvc, pv, v, kvp);\n"
    "                    float dv_b[4][8];\n"
    "                    basis_ders_dev(sv, v, pv, 1u, kvp, dv_b);\n"
    "                    float4 H00 = 0.0f, H10 = 0.0f, H01 = 0.0f;\n"
    "                    for (uint c = 0u; c <= pv; c++) {\n"
    "                        const uint col = sv - pv + c;\n"
    "                        const float4 r0 = tg_r0[sg][col];\n"
    "                        const float4 ru = tg_ru[sg][col];\n"
    "                        H00 = fma(r0, dv_b[0][c], H00);\n"
    "                        H10 = fma(ru, dv_b[0][c], H10);\n"
    "                        H01 = fma(r0, dv_b[1][c], H01);\n"
    "                    }\n"
    "                    const float w00 = H00.w;\n"
    "                    const float3 sn = H00.xyz / w00;\n"
    "                    const float3 sun = fma(-H10.w, sn, H10.xyz) / w00;\n"
    "                    const float3 svn = fma(-H01.w, sn, H01.xyz) / w00;\n"
    "                    const float3 pos = do_scale ? (sn * pu_sc) : sn;\n"
    "                    float nlen = 0.0f;\n"
    "                    const float3 nhat = v3_normalize_safe(v3_cross(sun, svn), nlen);\n"
    "                    if (!v3_isfinite(pos) || !v3_isfinite(nhat)) fl |= CAD_ST_NONFIN;\n"
    "                    const uint vid = vb + iu * nv1 + iv;\n"
    "                    verts_out[vid] = float4(pos, 0.0f);\n"
    "                    nrms_out[vid] = float4(nhat, 0.0f);\n"
    "                    if ((P.out_mask & 1u) != 0u) uvs_out[vid] = float2(u, v);\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        const uint vc = (nu + 1u) * nv1;\n"
    "        for (uint lv = sp * CAD_TG + tid; lv < vc; lv += splits * CAD_TG) {\n"
    "            const uint iu = lv / nv1;\n"
    "            const uint iv = lv - iu * nv1;\n"
    "            const float u = (iu == nu) ? u1 : fma(float(iu) / float(nu), du, u0);\n"
    "            const float v = (iv == nv) ? v1 : fma(float(iv) / float(nv), dv, v0);\n"
    "            SurfEv ev;\n"
    "            eval_surf_dev(nuc, nvc, pu, pv, cp_dev, kup, kvp, u, v, 1u, true, false, false, ev, fl);\n"
    "            const uint vid = vb + lv;\n"
    "            verts_out[vid] = float4(ev.pos, 0.0f);\n"
    "            nrms_out[vid] = float4(ev.normal, 0.0f);\n"
    "            if ((P.out_mask & 1u) != 0u) uvs_out[vid] = float2(u, v);\n"
    "        }\n"
    "    }\n"
    "    if (fl != 0u) atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void cad_tess_emit_tris(device const uint *nu_arr [[buffer(0)]],\n"
    "                               device const uint *nv_arr [[buffer(1)]],\n"
    "                               device const uint *v_off [[buffer(2)]],\n"
    "                               device const uint *t_off [[buffer(3)]],\n"
    "                               device uint *indices_out [[buffer(4)]],\n"
    "                               device const uint *st_buf [[buffer(5)]],\n"
    "                               constant TessP &P [[buffer(6)]],\n"
    "                               uint p [[threadgroup_position_in_grid]],\n"
    "                               uint tid [[thread_index_in_threadgroup]]) {\n"
    "    if (st_buf[0] != 0u || p >= P.n_patches) return;\n"
    "    const uint nu = nu_arr[p], nv = nv_arr[p];\n"
    "    const uint nv1 = nv + 1u, vb = v_off[p], tb = t_off[p];\n"
    "    const uint nq = nu * nv;\n"
    "    for (uint q = tid; q < nq; q += CAD_TG) {\n"
    "        const uint iu = q / nv;\n"
    "        const uint iv = q - iu * nv;\n"
    "        const uint i00 = vb + iu * nv1 + iv;\n"
    "        const uint i01 = i00 + 1u;\n"
    "        const uint i10 = i00 + nv1;\n"
    "        const uint i11 = i10 + 1u;\n"
    "        const uint o = (tb + 2u * q) * 3u;\n"
    "        indices_out[o + 0u] = i00; indices_out[o + 1u] = i10; indices_out[o + 2u] = i11;\n"
    "        indices_out[o + 3u] = i00; indices_out[o + 4u] = i11; indices_out[o + 5u] = i01;\n"
    "    }\n"
    "}\n"
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Pillar 4: Damped Newton Closest-Point Projection\n"
    "// -------------------------------------------------------------------\n"
    "static inline float aabb_d2_sc(float3 bmin, float3 bmax, float3 q, float sc) {\n"
    "    const float3 d = max(max(bmin * sc - q, float3(0.0f)), q - bmax * sc);\n"
    "    return v3_dot(d, d);\n"
    "}\n"
    "\n"
    "kernel void cad_cp_precompute(device const float4 *ctrl [[buffer(0)]],\n"
    "                              device const float *ku [[buffer(1)]],\n"
    "                              device const float *kv [[buffer(2)]],\n"
    "                              device CadAABB *aabbs [[buffer(3)]],\n"
    "                              device CadSeed *seeds [[buffer(4)]],\n"
    "                              device atomic_uint *st_buf [[buffer(5)]],\n"
    "                              constant CpP &P [[buffer(6)]],\n"
    "                              uint p [[threadgroup_position_in_grid]],\n"
    "                              uint tid [[thread_index_in_threadgroup]],\n"
    "                              uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                              uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    if (p >= P.n_patches) return;\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "    const uint ncp = P.nu_ctrl * P.nv_ctrl;\n"
    "    device const float4 *cp = ctrl + p * ncp;\n"
    "    float3 mn = float3(FLT_MAX), mx = float3(-FLT_MAX);\n"
    "    for (uint k = tid; k < ncp; k += CAD_TG) {\n"
    "        const float3 q = cp[k].xyz;\n"
    "        mn = min(mn, q); mx = max(mx, q);\n"
    "    }\n"
    "    mn = float3(simd_min(mn.x), simd_min(mn.y), simd_min(mn.z));\n"
    "    mx = float3(simd_max(mx.x), simd_max(mx.y), simd_max(mx.z));\n"
    "    threadgroup float3 tg_mn[8], tg_mx[8];\n"
    "    if (sgl == 0u) { tg_mn[sg] = mn; tg_mx[sg] = mx; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float3 b0 = tg_mn[0], b1 = tg_mx[0];\n"
    "        for (uint k = 1u; k < 8u; k++) { b0 = min(b0, tg_mn[k]); b1 = max(b1, tg_mx[k]); }\n"
    "        aabbs[p].bmin = b0; aabbs[p].pad0 = 0.0f;\n"
    "        aabbs[p].bmax = b1; aabbs[p].pad1 = 0.0f;\n"
    "    }\n"
    "    const uint nku = P.nu_ctrl + P.deg_u + 1u;\n"
    "    const uint nkv = P.nv_ctrl + P.deg_v + 1u;\n"
    "    device const float *kup = ((P.flags & CAD_FLAG_SHARED) != 0u) ? ku : (ku + p * nku);\n"
    "    device const float *kvp = ((P.flags & CAD_FLAG_SHARED) != 0u) ? kv : (kv + p * nkv);\n"
    "    const float u0 = kup[P.deg_u], u1 = kup[P.nu_ctrl], du = u1 - u0;\n"
    "    const float v0 = kvp[P.deg_v], v1 = kvp[P.nv_ctrl], dv = v1 - v0;\n"
    "    const uint sgr = P.seed_grid, sg2 = sgr * sgr;\n"
    "    uint fl = 0u;\n"
    "    for (uint s = tid; s < sg2; s += CAD_TG) {\n"
    "        const uint iu = s / sgr, iv = s - iu * sgr;\n"
    "        const float u = fma((float(iu) + 0.5f) / float(sgr), du, u0);\n"
    "        const float v = fma((float(iv) + 0.5f) / float(sgr), dv, v0);\n"
    "        SurfEv ev;\n"
    "        eval_surf_dev(P.nu_ctrl, P.nv_ctrl, P.deg_u, P.deg_v, cp, kup, kvp,\n"
    "                      u, v, 0u, false, false, false, ev, fl);\n"
    "        seeds[p * sg2 + s] = CadSeed{ev.pos.x, ev.pos.y, ev.pos.z, u, v, 0.0f};\n"
    "    }\n"
    "    if (fl != 0u) atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "static inline void newton_cp_dev(uint nuc, uint nvc, uint pu, uint pv,\n"
    "                                 device const float4 *cp, device const float *kup,\n"
    "                                 device const float *kvp, float3 q_raw, float q_sc,\n"
    "                                 float u_init, float v_init, uint max_iters, float tol,\n"
    "                                 thread float &u_io, thread float &v_io,\n"
    "                                 thread float3 &pos_out, thread float3 &nrm_out,\n"
    "                                 thread float &d2_out, thread float &raw_g_out,\n"
    "                                 thread uint &it_out, thread uint &fl) {\n"
    "    const float umin = kup[pu], umax = kup[nuc], du_dom = umax - umin;\n"
    "    const float vmin = kvp[pv], vmax = kvp[nvc], dv_dom = vmax - vmin;\n"
    "    const float3 q = q_raw * q_sc;\n"
    "    float u = clamp(u_init, umin, umax);\n"
    "    float v = clamp(v_init, vmin, vmax);\n"
    "    SurfEv ev;\n"
    "    eval_surf_dev(nuc, nvc, pu, pv, cp, kup, kvp, u, v, 2u, true, false, false, ev, fl);\n"
    "    float3 r = ev.pos * q_sc - q;\n"
    "    float d2 = v3_dot(r, r);\n"
    "    uint it = 0u;\n"
    "    for (; it < max_iters; it++) {\n"
    "        const float3 su = ev.du * q_sc, sv = ev.dv * q_sc;\n"
    "        const float3 suu = ev.duu * q_sc, suv = ev.duv * q_sc, svv = ev.dvv * q_sc;\n"
    "        const float gu = v3_dot(r, su), gv = v3_dot(r, sv);\n"
    "        const float Guu = v3_dot(su, su), Guv = v3_dot(su, sv), Gvv = v3_dot(sv, sv);\n"
    "        const float trG = Guu + Gvv;\n"
    "        const bool fix_u = ((u <= umin && gu >= 0.0f) || (u >= umax && gu <= 0.0f));\n"
    "        const bool fix_v = ((v <= vmin && gv >= 0.0f) || (v >= vmax && gv <= 0.0f));\n"
    "        const float g_norm = norm2_safe(fix_u ? 0.0f : gu, fix_v ? 0.0f : gv);\n"
    "        const float g_scale = max(1.0f, sqrt(d2) * sqrt(max(trG, 1.0e-30f)));\n"
    "        if (g_norm <= tol * 0.1f * g_scale || (fix_u && fix_v)) break;\n"
    "        float du_s = 0.0f, dv_s = 0.0f;\n"
    "        const float Huu = Guu + v3_dot(r, suu);\n"
    "        const float Huv = Guv + v3_dot(r, suv);\n"
    "        const float Hvv = Gvv + v3_dot(r, svv);\n"
    "        if (fix_u) {\n"
    "            dv_s = -gv / ((Hvv > 1.0e-6f * trG) ? Hvv : (Gvv + 1.0e-6f * trG + 1.0e-30f));\n"
    "        } else if (fix_v) {\n"
    "            du_s = -gu / ((Huu > 1.0e-6f * trG) ? Huu : (Guu + 1.0e-6f * trG + 1.0e-30f));\n"
    "        } else {\n"
    "            const float detH = fma(Huu, Hvv, -(Huv * Huv));\n"
    "            if (Huu > 1.0e-6f * trG && Hvv > 1.0e-6f * trG && detH > 1.0e-10f * trG * trG) {\n"
    "                du_s = -(fma(Hvv, gu, -(Huv * gv))) / detH;\n"
    "                dv_s = -(fma(Huu, gv, -(Huv * gu))) / detH;\n"
    "            } else {\n"
    "                const float damp = 1.0e-6f * trG + 1.0e-30f;\n"
    "                const float a00 = Guu + damp, a11 = Gvv + damp;\n"
    "                const float detG = fma(a00, a11, -(Guv * Guv));\n"
    "                if (detG > 0.0f) {\n"
    "                    du_s = -(fma(a11, gu, -(Guv * gv))) / detG;\n"
    "                    dv_s = -(fma(a00, gv, -(Guv * gu))) / detG;\n"
    "                } else {\n"
    "                    du_s = -gu / (trG + 1.0e-30f); dv_s = -gv / (trG + 1.0e-30f);\n"
    "                }\n"
    "            }\n"
    "            if (fma(gu, du_s, gv * dv_s) >= 0.0f) {\n"
    "                const float damp = 1.0e-4f * trG + 1.0e-30f;\n"
    "                const float a00 = Guu + damp, a11 = Gvv + damp;\n"
    "                const float detG = fma(a00, a11, -(Guv * Guv));\n"
    "                if (detG > 0.0f) {\n"
    "                    du_s = -(fma(a11, gu, -(Guv * gv))) / detG;\n"
    "                    dv_s = -(fma(a00, gv, -(Guv * gu))) / detG;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        du_s = clamp(du_s, -0.5f * du_dom, 0.5f * du_dom);\n"
    "        dv_s = clamp(dv_s, -0.5f * dv_dom, 0.5f * dv_dom);\n"
    "        float alpha = 1.0f;\n"
    "        bool acc = false;\n"
    "        float nu = u, nv = v, nd2 = d2;\n"
    "        SurfEv nev = ev;\n"
    "        float3 nr = r;\n"
    "        for (int ls = 0; ls < 8; ls++) {\n"
    "            nu = clamp(fma(alpha, du_s, u), umin, umax);\n"
    "            nv = clamp(fma(alpha, dv_s, v), vmin, vmax);\n"
    "            if (nu == u && nv == v) break;\n"
    "            eval_surf_dev(nuc, nvc, pu, pv, cp, kup, kvp, nu, nv, 2u, true, false, false, nev, fl);\n"
    "            nr = nev.pos * q_sc - q;\n"
    "            nd2 = v3_dot(nr, nr);\n"
    "            if (nd2 <= d2) { acc = true; break; }\n"
    "            if (ls == 0 && nd2 <= d2 * (1.0f + 4.0e-6f) + 1.0e-12f) {\n"
    "                const float ngu = v3_dot(nr, nev.du * q_sc);\n"
    "                const float ngv = v3_dot(nr, nev.dv * q_sc);\n"
    "                const bool nfu = ((nu <= umin && ngu >= 0.0f) || (nu >= umax && ngu <= 0.0f));\n"
    "                const bool nfv = ((nv <= vmin && ngv >= 0.0f) || (nv >= vmax && ngv <= 0.0f));\n"
    "                const float ngn = norm2_safe(nfu ? 0.0f : ngu, nfv ? 0.0f : ngv);\n"
    "                if (ngn < 0.75f * g_norm) { acc = true; break; }\n"
    "            }\n"
    "            alpha *= 0.5f;\n"
    "        }\n"
    "        if (!acc) break;\n"
    "        const float su_st = fabs(nu - u), sv_st = fabs(nv - v);\n"
    "        u = nu; v = nv; ev = nev; r = nr; d2 = nd2;\n"
    "        if (su_st <= tol * 0.1f * du_dom && sv_st <= tol * 0.1f * dv_dom && g_norm <= tol * g_scale) {\n"
    "            it++; break;\n"
    "        }\n"
    "    }\n"
    "    const float3 su_f = ev.du * q_sc, sv_f = ev.dv * q_sc;\n"
    "    const float tg_f = v3_dot(su_f, su_f) + v3_dot(sv_f, sv_f);\n"
    "    u_io = u; v_io = v; pos_out = ev.pos; nrm_out = ev.normal; d2_out = d2;\n"
    "    raw_g_out = norm2_safe(v3_dot(r, su_f), v3_dot(r, sv_f)) / sqrt(max(tg_f, 1.0e-30f));\n"
    "    it_out = it;\n"
    "}\n"
    "\n"
    "kernel void cad_cp_solve(device const float4 *ctrl [[buffer(0)]],\n"
    "                         device const float *ku [[buffer(1)]],\n"
    "                         device const float *kv [[buffer(2)]],\n"
    "                         device const float4 *queries [[buffer(3)]],\n"
    "                         device const uint *patch_ids [[buffer(4)]],\n"
    "                         device const CadAABB *aabbs [[buffer(5)]],\n"
    "                         device const CadSeed *seeds [[buffer(6)]],\n"
    "                         device float2 *uv_out [[buffer(7)]],\n"
    "                         device float4 *pos_out [[buffer(8)]],\n"
    "                         device float4 *nrm_out [[buffer(9)]],\n"
    "                         device uint *patch_out [[buffer(10)]],\n"
    "                         device uint *iters_out [[buffer(11)]],\n"
    "                         device atomic_uint *aux_cnt [[buffer(12)]],\n"
    "                         device atomic_uint *st_buf [[buffer(13)]],\n"
    "                         constant CpP &P [[buffer(14)]],\n"
    "                         uint gid [[thread_position_in_grid]],\n"
    "                         uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint sgr = P.seed_grid, sg2 = sgr * sgr;\n"
    "    const uint tot_seeds = P.n_patches * sg2;\n"
    "    const bool use_tg = (P.n_patches <= 64u && tot_seeds <= 512u);\n"
    "    threadgroup CadAABB tg_box[64];\n"
    "    threadgroup CadSeed tg_sd[512];\n"
    "    if (use_tg) {\n"
    "        for (uint i = tid; i < P.n_patches; i += CAD_TG) tg_box[i] = aabbs[i];\n"
    "        for (uint i = tid; i < tot_seeds; i += CAD_TG) tg_sd[i] = seeds[i];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (gid >= P.n_queries) return;\n"
    "    const float3 q_raw = queries[gid].xyz;\n"
    "    uint fl = 0u;\n"
    "    if (!v3_isfinite(q_raw)) fl |= CAD_ST_NONFIN;\n"
    "    uint p_start = 0u, p_end = P.n_patches;\n"
    "    if ((P.out_mask & 1u) != 0u) {\n"
    "        const uint pid = patch_ids[gid];\n"
    "        if (pid >= P.n_patches) fl |= CAD_ST_RANGE;\n"
    "        else { p_start = pid; p_end = pid + 1u; }\n"
    "    }\n"
    "    const uint pre_st = atomic_load_explicit(&st_buf[0], memory_order_relaxed);\n"
    "    if (fl != 0u) { atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed); return; }\n"
    "    if (pre_st != 0u) return;\n"
    "\n"
    "    float smax = v3_maxabs(q_raw);\n"
    "    for (uint p = p_start; p < p_end; p++) {\n"
    "        const float3 b0 = float3(use_tg ? tg_box[p].bmin : aabbs[p].bmin);\n"
    "        const float3 b1 = float3(use_tg ? tg_box[p].bmax : aabbs[p].bmax);\n"
    "        smax = max(smax, max(v3_maxabs(b0), v3_maxabs(b1)));\n"
    "    }\n"
    "    int qe = 0;\n"
    "    float q_sc = 1.0f;\n"
    "    if (smax > 0.0f && (smax < 1.0e-8f || smax > 1.0e8f)) {\n"
    "        (void)frexp(smax, qe); q_sc = ldexp(1.0f, -qe);\n"
    "    }\n"
    "    const float3 qs = q_raw * q_sc;\n"
    "    const uint nku = P.nu_ctrl + P.deg_u + 1u, nkv = P.nv_ctrl + P.deg_v + 1u;\n"
    "    const uint ncp = P.nu_ctrl * P.nv_ctrl;\n"
    "\n"
    "    uint init_p = p_start, init_s = 0u;\n"
    "    float init_d2 = FLT_MAX;\n"
    "    for (uint p = p_start; p < p_end; p++) {\n"
    "        const float3 b0 = float3(use_tg ? tg_box[p].bmin : aabbs[p].bmin);\n"
    "        const float3 b1 = float3(use_tg ? tg_box[p].bmax : aabbs[p].bmax);\n"
    "        if (aabb_d2_sc(b0, b1, qs, q_sc) >= init_d2) continue;\n"
    "        const uint base = p * sg2;\n"
    "        for (uint s = 0u; s < sg2; s++) {\n"
    "            const CadSeed sd = use_tg ? tg_sd[base + s] : seeds[base + s];\n"
    "            const float3 d = float3(sd.x, sd.y, sd.z) * q_sc - qs;\n"
    "            const float d2 = v3_dot(d, d);\n"
    "            if (d2 < init_d2) { init_d2 = d2; init_p = p; init_s = s; }\n"
    "        }\n"
    "    }\n"
    "    float best_u = 0.0f, best_v = 0.0f, best_d2 = FLT_MAX, best_g = FLT_MAX;\n"
    "    float3 best_pos = float3(0.0f), best_nrm = float3(0.0f);\n"
    "    uint best_p = init_p, best_it = 0u;\n"
    "    {\n"
    "        device const float4 *cp = ctrl + init_p * ncp;\n"
    "        device const float *kup = ((P.flags & CAD_FLAG_SHARED) != 0u) ? ku : (ku + init_p * nku);\n"
    "        device const float *kvp = ((P.flags & CAD_FLAG_SHARED) != 0u) ? kv : (kv + init_p * nkv);\n"
    "        const CadSeed sd = use_tg ? tg_sd[init_p * sg2 + init_s] : seeds[init_p * sg2 + init_s];\n"
    "        newton_cp_dev(P.nu_ctrl, P.nv_ctrl, P.deg_u, P.deg_v, cp, kup, kvp,\n"
    "                      q_raw, q_sc, sd.u, sd.v, P.max_iters, P.tol,\n"
    "                      best_u, best_v, best_pos, best_nrm, best_d2, best_g, best_it, fl);\n"
    "    }\n"
    "    for (uint p = p_start; p < p_end; p++) {\n"
    "        const float3 b0 = float3(use_tg ? tg_box[p].bmin : aabbs[p].bmin);\n"
    "        const float3 b1 = float3(use_tg ? tg_box[p].bmax : aabbs[p].bmax);\n"
    "        if (aabb_d2_sc(b0, b1, qs, q_sc) > best_d2 * (1.0f + 1.0e-5f)) continue;\n"
    "        const uint base = p * sg2;\n"
    "        uint s0 = 0u, s1 = CAD_INVALID;\n"
    "        float d0 = FLT_MAX, d1 = FLT_MAX;\n"
    "        for (uint s = 0u; s < sg2; s++) {\n"
    "            const CadSeed sd = use_tg ? tg_sd[base + s] : seeds[base + s];\n"
    "            const float3 d = float3(sd.x, sd.y, sd.z) * q_sc - qs;\n"
    "            const float d2 = v3_dot(d, d);\n"
    "            if (d2 < d0) { d0 = d2; s0 = s; }\n"
    "        }\n"
    "        const int i0 = int(s0 / sgr), j0 = int(s0 - uint(i0) * sgr);\n"
    "        for (uint s = 0u; s < sg2; s++) {\n"
    "            const int is = int(s / sgr), js = int(s - uint(is) * sgr);\n"
    "            if (abs(is - i0) <= 1 && abs(js - j0) <= 1) continue;\n"
    "            const CadSeed sd = use_tg ? tg_sd[base + s] : seeds[base + s];\n"
    "            const float3 d = float3(sd.x, sd.y, sd.z) * q_sc - qs;\n"
    "            const float d2 = v3_dot(d, d);\n"
    "            if (d2 < d1) { d1 = d2; s1 = s; }\n"
    "        }\n"
    "        device const float4 *cp = ctrl + p * ncp;\n"
    "        device const float *kup = ((P.flags & CAD_FLAG_SHARED) != 0u) ? ku : (ku + p * nku);\n"
    "        device const float *kvp = ((P.flags & CAD_FLAG_SHARED) != 0u) ? kv : (kv + p * nkv);\n"
    "        const uint cands[2] = {s0, s1};\n"
    "        for (int ci = 0; ci < 2; ci++) {\n"
    "            const uint cs = cands[ci];\n"
    "            if (cs == CAD_INVALID || (p == init_p && cs == init_s)) continue;\n"
    "            const CadSeed sd = use_tg ? tg_sd[base + cs] : seeds[base + cs];\n"
    "            float cu, cv, cd2, cg; float3 cpos, cnrm; uint cit;\n"
    "            newton_cp_dev(P.nu_ctrl, P.nv_ctrl, P.deg_u, P.deg_v, cp, kup, kvp,\n"
    "                          q_raw, q_sc, sd.u, sd.v, P.max_iters, P.tol,\n"
    "                          cu, cv, cpos, cnrm, cd2, cg, cit, fl);\n"
    "            const float tie_eps = 1.0e-6f * max(best_d2, 1.0e-12f);\n"
    "            if (cd2 < best_d2 - tie_eps || (fabs(cd2 - best_d2) <= tie_eps && cg < best_g)) {\n"
    "                best_d2 = cd2; best_g = cg; best_p = p; best_u = cu; best_v = cv;\n"
    "                best_pos = cpos; best_nrm = cnrm; best_it = cit;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    const float dist = (q_sc != 1.0f) ? ldexp(sqrt(best_d2), qe) : sqrt(best_d2);\n"
    "    if (!isfinite(dist) || !v3_isfinite(best_pos)) fl |= CAD_ST_NONFIN;\n"
    "    uv_out[gid] = float2(best_u, best_v);\n"
    "    pos_out[gid] = float4(best_pos, dist);\n"
    "    if ((P.out_mask & 2u) != 0u) nrm_out[gid] = float4(best_nrm, 0.0f);\n"
    "    if ((P.out_mask & 4u) != 0u) patch_out[gid] = best_p;\n"
    "    if ((P.out_mask & 8u) != 0u) iters_out[gid] = best_it;\n"
    "    if (best_it < P.max_iters) atomic_fetch_add_explicit(&aux_cnt[0], 1u, memory_order_relaxed);\n"
    "    if (fl != 0u) atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Pillar 5: Direct Analytical Ray-NURBS Surface Intersection\n"
    "// -------------------------------------------------------------------\n"
    "static inline bool ray_box_hit_safe_dev(float3 org, float3 dir, float tmin,\n"
    "                                        float tmax, float3 bmin, float3 bmax,\n"
    "                                        thread float &te_out) {\n"
    "    float t0 = tmin, t1 = tmax;\n"
    "    for (int a = 0; a < 3; a++) {\n"
    "        const float da = dir[a], oa = org[a], mn = bmin[a], mx = bmax[a];\n"
    "        if (da == 0.0f) {\n"
    "            if (oa < mn || oa > mx) return false;\n"
    "            continue;\n"
    "        }\n"
    "        const float ta = (mn - oa) / da;\n"
    "        const float tb = (mx - oa) / da;\n"
    "        const float tn = min(ta, tb);\n"
    "        float tf = max(ta, tb);\n"
    "        tf = tf * (tf < 0.0f ? (1.0f - CAD_SLAB_EPS) : (1.0f + CAD_SLAB_EPS));\n"
    "        t0 = max(t0, tn);\n"
    "        t1 = min(t1, tf);\n"
    "        if (t0 > t1) return false;\n"
    "    }\n"
    "    te_out = t0;\n"
    "    return true;\n"
    "}\n"
    "\n"
    "kernel void cad_ray_precompute(device const float4 *ctrl [[buffer(0)]],\n"
    "                               device const float *ku [[buffer(1)]],\n"
    "                               device const float *kv [[buffer(2)]],\n"
    "                               device CadAABB *p_boxes [[buffer(3)]],\n"
    "                               device CadSubBox *s_boxes [[buffer(4)]],\n"
    "                               device atomic_uint *st_buf [[buffer(5)]],\n"
    "                               constant RayP &P [[buffer(6)]],\n"
    "                               uint p [[threadgroup_position_in_grid]],\n"
    "                               uint tid [[thread_index_in_threadgroup]],\n"
    "                               uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                               uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    if (p >= P.n_patches) return;\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "    const uint ncp = P.nu_ctrl * P.nv_ctrl;\n"
    "    device const float4 *cp = ctrl + p * ncp;\n"
    "    float3 mn = float3(FLT_MAX), mx = float3(-FLT_MAX);\n"
    "    for (uint k = tid; k < ncp; k += CAD_TG) {\n"
    "        const float3 q = cp[k].xyz;\n"
    "        mn = min(mn, q); mx = max(mx, q);\n"
    "    }\n"
    "    mn = float3(simd_min(mn.x), simd_min(mn.y), simd_min(mn.z));\n"
    "    mx = float3(simd_max(mx.x), simd_max(mx.y), simd_max(mx.z));\n"
    "    threadgroup float3 tg_mn[8], tg_mx[8];\n"
    "    threadgroup float3 tg_p0, tg_p1;\n"
    "    threadgroup float tg_ext;\n"
    "    if (sgl == 0u) { tg_mn[sg] = mn; tg_mx[sg] = mx; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float3 b0 = tg_mn[0], b1 = tg_mx[0];\n"
    "        for (uint k = 1u; k < 8u; k++) { b0 = min(b0, tg_mn[k]); b1 = max(b1, tg_mx[k]); }\n"
    "        const float ext = max(b1.x - b0.x, max(b1.y - b0.y, b1.z - b0.z)) * 1.0e-5f + 1.0e-7f;\n"
    "        tg_p0 = b0 - ext; tg_p1 = b1 + ext; tg_ext = ext;\n"
    "        p_boxes[p].bmin = tg_p0; p_boxes[p].pad0 = 0.0f;\n"
    "        p_boxes[p].bmax = tg_p1; p_boxes[p].pad1 = 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint nku = P.nu_ctrl + P.deg_u + 1u, nkv = P.nv_ctrl + P.deg_v + 1u;\n"
    "    device const float *kup = ((P.flags & CAD_FLAG_SHARED) != 0u) ? ku : (ku + p * nku);\n"
    "    device const float *kvp = ((P.flags & CAD_FLAG_SHARED) != 0u) ? kv : (kv + p * nkv);\n"
    "    const float u0 = kup[P.deg_u], u1 = kup[P.nu_ctrl];\n"
    "    const float v0 = kvp[P.deg_v], v1 = kvp[P.nv_ctrl];\n"
    "    const uint sgr = P.sub_grid, sg2 = sgr * sgr;\n"
    "    const float hu = (u1 - u0) / float(sgr), hv = (v1 - v0) / float(sgr);\n"
    "    uint fl = 0u;\n"
    "    for (uint s = tid; s < sg2; s += CAD_TG) {\n"
    "        const uint iu = s / sgr, iv = s - iu * sgr;\n"
    "        const float ua = fma(float(iu), hu, u0);\n"
    "        const float ub = (iu + 1u == sgr) ? u1 : fma(float(iu + 1u), hu, u0);\n"
    "        const float va = fma(float(iv), hv, v0);\n"
    "        const float vb = (iv + 1u == sgr) ? v1 : fma(float(iv + 1u), hv, v0);\n"
    "        float3 smin = float3(FLT_MAX), smax = float3(-FLT_MAX);\n"
    "        float m_uu = 0.0f, m_uv = 0.0f, m_vv = 0.0f;\n"
    "        for (int su = 0; su < 3; su++) {\n"
    "            const float u = (su == 0) ? ua : ((su == 2) ? ub : 0.5f * (ua + ub));\n"
    "            for (int sv = 0; sv < 3; sv++) {\n"
    "                const float v = (sv == 0) ? va : ((sv == 2) ? vb : 0.5f * (va + vb));\n"
    "                SurfEv ev;\n"
    "                eval_surf_dev(P.nu_ctrl, P.nv_ctrl, P.deg_u, P.deg_v, cp, kup, kvp,\n"
    "                              u, v, 2u, false, false, false, ev, fl);\n"
    "                smin = min(smin, ev.pos); smax = max(smax, ev.pos);\n"
    "                m_uu = max(m_uu, norm3_safe(ev.duu));\n"
    "                m_uv = max(m_uv, norm3_safe(ev.duv));\n"
    "                m_vv = max(m_vv, norm3_safe(ev.dvv));\n"
    "            }\n"
    "        }\n"
    "        const float pad = 0.25f * (hu * hu * m_uu + 2.0f * hu * hv * m_uv + hv * hv * m_vv) + tg_ext;\n"
    "        s_boxes[p * sg2 + s] = CadSubBox{packed_float3(max(tg_p0, smin - pad)), 0.5f * (ua + ub),\n"
    "                                         packed_float3(min(tg_p1, smax + pad)), 0.5f * (va + vb)};\n"
    "    }\n"
    "    if (fl != 0u) atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void cad_ray_build_bvh(device const CadAABB *boxes [[buffer(0)]],\n"
    "                              device uint *order [[buffer(1)]],\n"
    "                              device CadBvhNode *nodes [[buffer(2)]],\n"
    "                              device const uint *st_buf [[buffer(3)]],\n"
    "                              constant RayP &P [[buffer(4)]],\n"
    "                              uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u || st_buf[0] != 0u) return;\n"
    "    const uint np = P.n_patches;\n"
    "    for (uint i = 0u; i < np; i++) order[i] = i;\n"
    "    uint st_lo[64], st_hi[64], st_nd[64];\n"
    "    uint sp = 0u;\n"
    "    uint n_nodes = 1u;\n"
    "    st_lo[0] = 0u; st_hi[0] = np; st_nd[0] = 0u; sp = 1u;\n"
    "    while (sp > 0u) {\n"
    "        sp--;\n"
    "        const uint lo = st_lo[sp], hi = st_hi[sp], ni = st_nd[sp];\n"
    "        const uint cnt = hi - lo;\n"
    "        if (cnt <= 2u) {\n"
    "            const uint p0 = order[lo];\n"
    "            nodes[ni].lmin = boxes[p0].bmin; nodes[ni].lmax = boxes[p0].bmax;\n"
    "            nodes[ni].left = p0; nodes[ni].lcount = 1u;\n"
    "            if (cnt == 2u) {\n"
    "                const uint p1 = order[lo + 1u];\n"
    "                nodes[ni].rmin = boxes[p1].bmin; nodes[ni].rmax = boxes[p1].bmax;\n"
    "                nodes[ni].right = p1; nodes[ni].rcount = 1u;\n"
    "            } else {\n"
    "                nodes[ni].rmin = float3(FLT_MAX); nodes[ni].rmax = float3(-FLT_MAX);\n"
    "                nodes[ni].right = CAD_INVALID; nodes[ni].rcount = 0u;\n"
    "            }\n"
    "            continue;\n"
    "        }\n"
    "        float3 cmin = float3(FLT_MAX), cmax = float3(-FLT_MAX);\n"
    "        for (uint i = lo; i < hi; i++) {\n"
    "            const CadAABB b = boxes[order[i]];\n"
    "            const float3 c = 0.5f * (float3(b.bmin) + float3(b.bmax));\n"
    "            cmin = min(cmin, c); cmax = max(cmax, c);\n"
    "        }\n"
    "        const float3 ce = cmax - cmin;\n"
    "        int ax = (ce.y > ce.x && ce.y >= ce.z) ? 1 : ((ce.z > ce.x && ce.z > ce.y) ? 2 : 0);\n"
    "        const float piv = 0.5f * (cmin[ax] + cmax[ax]);\n"
    "        uint mid = lo;\n"
    "        if (ce[ax] > 0.0f) {\n"
    "            uint i = lo, j = hi;\n"
    "            while (i < j) {\n"
    "                const CadAABB b = boxes[order[i]];\n"
    "                if (0.5f * (b.bmin[ax] + b.bmax[ax]) < piv) i++;\n"
    "                else { j--; uint t = order[i]; order[i] = order[j]; order[j] = t; }\n"
    "            }\n"
    "            mid = i;\n"
    "        }\n"
    "        if (mid == lo || mid == hi || mid - lo < (cnt >> 2) || hi - mid < (cnt >> 2)) {\n"
    "            mid = lo + (cnt >> 1);\n"
    "        }\n"
    "        float3 l0 = float3(FLT_MAX), l1 = float3(-FLT_MAX);\n"
    "        for (uint i = lo; i < mid; i++) {\n"
    "            l0 = min(l0, float3(boxes[order[i]].bmin)); l1 = max(l1, float3(boxes[order[i]].bmax));\n"
    "        }\n"
    "        float3 r0 = float3(FLT_MAX), r1 = float3(-FLT_MAX);\n"
    "        for (uint i = mid; i < hi; i++) {\n"
    "            r0 = min(r0, float3(boxes[order[i]].bmin)); r1 = max(r1, float3(boxes[order[i]].bmax));\n"
    "        }\n"
    "        nodes[ni].lmin = l0; nodes[ni].lmax = l1;\n"
    "        nodes[ni].rmin = r0; nodes[ni].rmax = r1;\n"
    "        const uint lsz = mid - lo, rsz = hi - mid;\n"
    "        uint lc = 0u, rc = 0u;\n"
    "        if (lsz == 1u) { nodes[ni].left = order[lo]; nodes[ni].lcount = 1u; }\n"
    "        else { lc = n_nodes++; nodes[ni].left = lc; nodes[ni].lcount = 0u; }\n"
    "        if (rsz == 1u) { nodes[ni].right = order[mid]; nodes[ni].rcount = 1u; }\n"
    "        else { rc = n_nodes++; nodes[ni].right = rc; nodes[ni].rcount = 0u; }\n"
    "        // Push larger subtree first so smaller subtree is processed next (depth <= 16).\n"
    "        if (lsz >= rsz) {\n"
    "            if (lsz > 1u && sp < 64u) { st_lo[sp] = lo; st_hi[sp] = mid; st_nd[sp] = lc; sp++; }\n"
    "            if (rsz > 1u && sp < 64u) { st_lo[sp] = mid; st_hi[sp] = hi; st_nd[sp] = rc; sp++; }\n"
    "        } else {\n"
    "            if (rsz > 1u && sp < 64u) { st_lo[sp] = mid; st_hi[sp] = hi; st_nd[sp] = rc; sp++; }\n"
    "            if (lsz > 1u && sp < 64u) { st_lo[sp] = lo; st_hi[sp] = mid; st_nd[sp] = lc; sp++; }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void ray_test_patch_dev(constant RayP &P, uint pid,\n"
    "                                      device const float4 *ctrl, device const float *ku,\n"
    "                                      device const float *kv, device const CadSubBox *sboxes,\n"
    "                                      float3 org, float3 dir, float3 d_hat, float d_len,\n"
    "                                      float3 P1, float3 P2, float tmin,\n"
    "                                      thread CadRayHit &best, thread float &best_t,\n"
    "                                      thread uint &fl) {\n"
    "    const uint nuc = P.nu_ctrl, nvc = P.nv_ctrl, pu = P.deg_u, pv = P.deg_v;\n"
    "    const uint nku = nuc + pu + 1u, nkv = nvc + pv + 1u;\n"
    "    device const float4 *cp = ctrl + pid * (nuc * nvc);\n"
    "    device const float *kup = ((P.flags & CAD_FLAG_SHARED) != 0u) ? ku : (ku + pid * nku);\n"
    "    device const float *kvp = ((P.flags & CAD_FLAG_SHARED) != 0u) ? kv : (kv + pid * nkv);\n"
    "    const uint sg2 = P.sub_grid * P.sub_grid;\n"
    "    device const CadSubBox *sb_p = sboxes + pid * sg2;\n"
    "    const float umin = kup[pu], umax = kup[nuc], du_dom = umax - umin;\n"
    "    const float vmin = kvp[pv], vmax = kvp[nvc], dv_dom = vmax - vmin;\n"
    "\n"
    "    // Small front-to-back top-16 cell queue in registers (for sub_grid <= 4, sg2 <= 16).\n"
    "    // For larger sub_grid, direct loop with best_t culling.\n"
    "    uint q_idx[32];\n"
    "    float q_t[32];\n"
    "    uint q_cnt = 0u;\n"
    "    const bool use_sort = (sg2 <= 32u);\n"
    "    for (uint s = 0u; s < sg2; s++) {\n"
    "        float te = 0.0f;\n"
    "        if (!ray_box_hit_safe_dev(org, dir, tmin, best_t, float3(sb_p[s].bmin), float3(sb_p[s].bmax), te)) continue;\n"
    "        if (use_sort) {\n"
    "            uint pos = q_cnt++;\n"
    "            while (pos > 0u && q_t[pos - 1u] > te) {\n"
    "                q_t[pos] = q_t[pos - 1u]; q_idx[pos] = q_idx[pos - 1u]; pos--;\n"
    "            }\n"
    "            q_t[pos] = te; q_idx[pos] = s;\n"
    "        } else {\n"
    "            // Direct Kajiya Newton\n"
    "            float u = clamp(sb_p[s].u_mid, umin, umax);\n"
    "            float v = clamp(sb_p[s].v_mid, vmin, vmax);\n"
    "            SurfEv ev;\n"
    "            eval_surf_dev(nuc, nvc, pu, pv, cp, kup, kvp, u, v, 1u, true, false, false, ev, fl);\n"
    "            float3 ds = ev.pos - org;\n"
    "            float f1 = v3_dot(P1, ds), f2 = v3_dot(P2, ds), err = norm2_safe(f1, f2);\n"
    "            uint it = 0u;\n"
    "            for (; it < P.max_iters; it++) {\n"
    "                const float sr = max(1.0f, norm3_safe(ev.pos) * 1.0e-3f);\n"
    "                if (err <= P.tol * 0.05f * sr) break;\n"
    "                const float j00 = v3_dot(P1, ev.du), j01 = v3_dot(P1, ev.dv);\n"
    "                const float j10 = v3_dot(P2, ev.du), j11 = v3_dot(P2, ev.dv);\n"
    "                const float det = fma(j00, j11, -(j01 * j10));\n"
    "                const float jn2 = fma(j00, j00, fma(j01, j01, fma(j10, j10, j11 * j11)));\n"
    "                float du_s = 0.0f, dv_s = 0.0f;\n"
    "                if (fabs(det) > 1.0e-10f * jn2 && jn2 > 0.0f) {\n"
    "                    du_s = -(fma(j11, f1, -(j01 * f2))) / det;\n"
    "                    dv_s = -(fma(j00, f2, -(j10 * f1))) / det;\n"
    "                } else if (jn2 > 0.0f) {\n"
    "                    const float g0 = fma(j00, f1, j10 * f2), g1 = fma(j01, f1, j11 * f2);\n"
    "                    const float lam = 1.0e-6f * jn2 + 1.0e-30f;\n"
    "                    const float a00 = fma(j00, j00, j10 * j10) + lam;\n"
    "                    const float a01 = fma(j00, j01, j10 * j11);\n"
    "                    const float a11 = fma(j01, j01, j11 * j11) + lam;\n"
    "                    const float ad = fma(a00, a11, -(a01 * a01));\n"
    "                    if (ad > 0.0f) {\n"
    "                        du_s = -(fma(a11, g0, -(a01 * g1))) / ad;\n"
    "                        dv_s = -(fma(a00, g1, -(a01 * g0))) / ad;\n"
    "                    } else break;\n"
    "                } else break;\n"
    "                du_s = clamp(du_s, -0.5f * du_dom, 0.5f * du_dom);\n"
    "                dv_s = clamp(dv_s, -0.5f * dv_dom, 0.5f * dv_dom);\n"
    "                float alpha = 1.0f; bool acc = false;\n"
    "                float nu = u, nv = v, nf1 = f1, nf2 = f2, nerr = err; SurfEv nev = ev;\n"
    "                for (int ls = 0; ls < 5; ls++) {\n"
    "                    nu = clamp(fma(alpha, du_s, u), umin, umax);\n"
    "                    nv = clamp(fma(alpha, dv_s, v), vmin, vmax);\n"
    "                    if (nu == u && nv == v) break;\n"
    "                    eval_surf_dev(nuc, nvc, pu, pv, cp, kup, kvp, nu, nv, 1u, true, false, false, nev, fl);\n"
    "                    const float3 nds = nev.pos - org;\n"
    "                    nf1 = v3_dot(P1, nds); nf2 = v3_dot(P2, nds); nerr = norm2_safe(nf1, nf2);\n"
    "                    if (nerr < err || ls == 4) { acc = (nerr <= err); break; }\n"
    "                    alpha *= 0.5f;\n"
    "                }\n"
    "                if (!acc) break;\n"
    "                const float su_s = fabs(nu - u), sv_s = fabs(nv - v);\n"
    "                u = nu; v = nv; f1 = nf1; f2 = nf2; err = nerr; ev = nev;\n"
    "                if (su_s <= 1.0e-7f * du_dom && sv_s <= 1.0e-7f * dv_dom && err <= P.tol * sr) { it++; break; }\n"
    "            }\n"
    "            const float sr = max(1.0f, norm3_safe(ev.pos) * 1.0e-3f);\n"
    "            if (err <= P.tol * sr) {\n"
    "                const float t = v3_dot(d_hat, ev.pos - org) / d_len;\n"
    "                if (isfinite(t) && t >= tmin && t < best_t) {\n"
    "                    if (norm3_safe(fma(t, dir, org) - ev.pos) <= P.tol * sr) {\n"
    "                        best_t = t; best.pos = ev.pos; best.t = t;\n"
    "                        best.normal = ev.normal; best.patch = pid;\n"
    "                        best.u = u; best.v = v; best.iters = it; best.pad = 0u;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (use_sort) {\n"
    "        for (uint k = 0u; k < q_cnt; k++) {\n"
    "            if (q_t[k] > best_t) break;\n"
    "            const CadSubBox sb = sb_p[q_idx[k]];\n"
    "            float u = clamp(sb.u_mid, umin, umax);\n"
    "            float v = clamp(sb.v_mid, vmin, vmax);\n"
    "            SurfEv ev;\n"
    "            eval_surf_dev(nuc, nvc, pu, pv, cp, kup, kvp, u, v, 1u, true, false, false, ev, fl);\n"
    "            float3 ds = ev.pos - org;\n"
    "            float f1 = v3_dot(P1, ds), f2 = v3_dot(P2, ds), err = norm2_safe(f1, f2);\n"
    "            uint it = 0u;\n"
    "            for (; it < P.max_iters; it++) {\n"
    "                const float sr = max(1.0f, norm3_safe(ev.pos) * 1.0e-3f);\n"
    "                if (err <= P.tol * 0.05f * sr) break;\n"
    "                const float j00 = v3_dot(P1, ev.du), j01 = v3_dot(P1, ev.dv);\n"
    "                const float j10 = v3_dot(P2, ev.du), j11 = v3_dot(P2, ev.dv);\n"
    "                const float det = fma(j00, j11, -(j01 * j10));\n"
    "                const float jn2 = fma(j00, j00, fma(j01, j01, fma(j10, j10, j11 * j11)));\n"
    "                float du_s = 0.0f, dv_s = 0.0f;\n"
    "                if (fabs(det) > 1.0e-10f * jn2 && jn2 > 0.0f) {\n"
    "                    du_s = -(fma(j11, f1, -(j01 * f2))) / det;\n"
    "                    dv_s = -(fma(j00, f2, -(j10 * f1))) / det;\n"
    "                } else if (jn2 > 0.0f) {\n"
    "                    const float g0 = fma(j00, f1, j10 * f2), g1 = fma(j01, f1, j11 * f2);\n"
    "                    const float lam = 1.0e-6f * jn2 + 1.0e-30f;\n"
    "                    const float a00 = fma(j00, j00, j10 * j10) + lam;\n"
    "                    const float a01 = fma(j00, j01, j10 * j11);\n"
    "                    const float a11 = fma(j01, j01, j11 * j11) + lam;\n"
    "                    const float ad = fma(a00, a11, -(a01 * a01));\n"
    "                    if (ad > 0.0f) {\n"
    "                        du_s = -(fma(a11, g0, -(a01 * g1))) / ad;\n"
    "                        dv_s = -(fma(a00, g1, -(a01 * g0))) / ad;\n"
    "                    } else break;\n"
    "                } else break;\n"
    "                du_s = clamp(du_s, -0.5f * du_dom, 0.5f * du_dom);\n"
    "                dv_s = clamp(dv_s, -0.5f * dv_dom, 0.5f * dv_dom);\n"
    "                float alpha = 1.0f; bool acc = false;\n"
    "                float nu = u, nv = v, nf1 = f1, nf2 = f2, nerr = err; SurfEv nev = ev;\n"
    "                for (int ls = 0; ls < 5; ls++) {\n"
    "                    nu = clamp(fma(alpha, du_s, u), umin, umax);\n"
    "                    nv = clamp(fma(alpha, dv_s, v), vmin, vmax);\n"
    "                    if (nu == u && nv == v) break;\n"
    "                    eval_surf_dev(nuc, nvc, pu, pv, cp, kup, kvp, nu, nv, 1u, true, false, false, nev, fl);\n"
    "                    const float3 nds = nev.pos - org;\n"
    "                    nf1 = v3_dot(P1, nds); nf2 = v3_dot(P2, nds); nerr = norm2_safe(nf1, nf2);\n"
    "                    if (nerr < err || ls == 4) { acc = (nerr <= err); break; }\n"
    "                    alpha *= 0.5f;\n"
    "                }\n"
    "                if (!acc) break;\n"
    "                const float su_s = fabs(nu - u), sv_s = fabs(nv - v);\n"
    "                u = nu; v = nv; f1 = nf1; f2 = nf2; err = nerr; ev = nev;\n"
    "                if (su_s <= 1.0e-7f * du_dom && sv_s <= 1.0e-7f * dv_dom && err <= P.tol * sr) { it++; break; }\n"
    "            }\n"
    "            const float sr = max(1.0f, norm3_safe(ev.pos) * 1.0e-3f);\n"
    "            if (err <= P.tol * sr) {\n"
    "                const float t = v3_dot(d_hat, ev.pos - org) / d_len;\n"
    "                if (isfinite(t) && t >= tmin && t < best_t) {\n"
    "                    if (norm3_safe(fma(t, dir, org) - ev.pos) <= P.tol * sr) {\n"
    "                        best_t = t; best.pos = ev.pos; best.t = t;\n"
    "                        best.normal = ev.normal; best.patch = pid;\n"
    "                        best.u = u; best.v = v; best.iters = it; best.pad = 0u;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void cad_ray_trace(device const float4 *ctrl [[buffer(0)]],\n"
    "                          device const float *ku [[buffer(1)]],\n"
    "                          device const float *kv [[buffer(2)]],\n"
    "                          device const CadRay *rays [[buffer(3)]],\n"
    "                          device const CadBvhNode *nodes [[buffer(4)]],\n"
    "                          device const CadSubBox *sboxes [[buffer(5)]],\n"
    "                          device CadRayHit *hits_out [[buffer(6)]],\n"
    "                          device atomic_uint *st_buf [[buffer(7)]],\n"
    "                          constant RayP &P [[buffer(8)]],\n"
    "                          uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.n_rays) return;\n"
    "    const CadRay ray = rays[gid];\n"
    "    const float3 org = float3(ray.org), dir = float3(ray.dir);\n"
    "    uint fl = 0u;\n"
    "    if (!v3_isfinite(org) || !v3_isfinite(dir) || !isfinite(ray.tmin) || !isfinite(ray.tmax)) {\n"
    "        fl |= CAD_ST_NONFIN;\n"
    "    }\n"
    "    float d_len = 0.0f;\n"
    "    const float3 d_hat = v3_normalize_safe(dir, d_len);\n"
    "    if (!isfinite(d_len)) fl |= CAD_ST_NONFIN;\n"
    "    else if (d_len <= 0.0f || ray.tmin < 0.0f || ray.tmax < ray.tmin) fl |= CAD_ST_RANGE;\n"
    "    const uint pre_st = atomic_load_explicit(&st_buf[0], memory_order_relaxed);\n"
    "    if (fl != 0u) { atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed); return; }\n"
    "    if (pre_st != 0u) return;\n"
    "\n"
    "    const float ax = fabs(d_hat.x), ay = fabs(d_hat.y), az = fabs(d_hat.z);\n"
    "    const float3 ref_e = (ax <= ay && ax <= az) ? float3(1, 0, 0) : ((ay <= az) ? float3(0, 1, 0) : float3(0, 0, 1));\n"
    "    float tmp_l = 0.0f;\n"
    "    const float3 P1 = v3_normalize_safe(v3_cross(d_hat, ref_e), tmp_l);\n"
    "    const float3 P2 = v3_cross(d_hat, P1);\n"
    "\n"
    "    CadRayHit best;\n"
    "    best.pos = float3(0.0f); best.t = -1.0f; best.normal = float3(0.0f);\n"
    "    best.patch = CAD_INVALID; best.u = 0.0f; best.v = 0.0f; best.iters = 0u; best.pad = 0u;\n"
    "    float best_t = ray.tmax;\n"
    "\n"
    "    uint stack[64];\n"
    "    uint sp = 0u;\n"
    "    stack[sp++] = 0u;\n"
    "    while (sp > 0u) {\n"
    "        const CadBvhNode nd = nodes[stack[--sp]];\n"
    "        float tl = 0.0f, tr = 0.0f;\n"
    "        const bool hl = ray_box_hit_safe_dev(org, dir, ray.tmin, best_t, float3(nd.lmin), float3(nd.lmax), tl);\n"
    "        const bool hr = (nd.right != CAD_INVALID) &&\n"
    "                        ray_box_hit_safe_dev(org, dir, ray.tmin, best_t, float3(nd.rmin), float3(nd.rmax), tr);\n"
    "        if (hl && hr) {\n"
    "            if (tl <= tr) {\n"
    "                if (nd.lcount > 0u) {\n"
    "                    ray_test_patch_dev(P, nd.left, ctrl, ku, kv, sboxes, org, dir, d_hat, d_len, P1, P2, ray.tmin, best, best_t, fl);\n"
    "                    if (tr <= best_t) {\n"
    "                        if (nd.rcount > 0u) ray_test_patch_dev(P, nd.right, ctrl, ku, kv, sboxes, org, dir, d_hat, d_len, P1, P2, ray.tmin, best, best_t, fl);\n"
    "                        else if (sp < 64u) stack[sp++] = nd.right;\n"
    "                    }\n"
    "                } else {\n"
    "                    if (nd.rcount > 0u) {\n"
    "                        if (sp < 64u) stack[sp++] = nd.left;\n"
    "                        ray_test_patch_dev(P, nd.right, ctrl, ku, kv, sboxes, org, dir, d_hat, d_len, P1, P2, ray.tmin, best, best_t, fl);\n"
    "                    } else if (sp + 2u <= 64u) {\n"
    "                        stack[sp++] = nd.right; stack[sp++] = nd.left;\n"
    "                    }\n"
    "                }\n"
    "            } else {\n"
    "                if (nd.rcount > 0u) {\n"
    "                    ray_test_patch_dev(P, nd.right, ctrl, ku, kv, sboxes, org, dir, d_hat, d_len, P1, P2, ray.tmin, best, best_t, fl);\n"
    "                    if (tl <= best_t) {\n"
    "                        if (nd.lcount > 0u) ray_test_patch_dev(P, nd.left, ctrl, ku, kv, sboxes, org, dir, d_hat, d_len, P1, P2, ray.tmin, best, best_t, fl);\n"
    "                        else if (sp < 64u) stack[sp++] = nd.left;\n"
    "                    }\n"
    "                } else {\n"
    "                    if (nd.lcount > 0u) {\n"
    "                        if (sp < 64u) stack[sp++] = nd.right;\n"
    "                        ray_test_patch_dev(P, nd.left, ctrl, ku, kv, sboxes, org, dir, d_hat, d_len, P1, P2, ray.tmin, best, best_t, fl);\n"
    "                    } else if (sp + 2u <= 64u) {\n"
    "                        stack[sp++] = nd.left; stack[sp++] = nd.right;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        } else if (hl) {\n"
    "            if (nd.lcount > 0u) ray_test_patch_dev(P, nd.left, ctrl, ku, kv, sboxes, org, dir, d_hat, d_len, P1, P2, ray.tmin, best, best_t, fl);\n"
    "            else if (sp < 64u) stack[sp++] = nd.left;\n"
    "        } else if (hr) {\n"
    "            if (nd.rcount > 0u) ray_test_patch_dev(P, nd.right, ctrl, ku, kv, sboxes, org, dir, d_hat, d_len, P1, P2, ray.tmin, best, best_t, fl);\n"
    "            else if (sp < 64u) stack[sp++] = nd.right;\n"
    "        }\n"
    "    }\n"
    "    hits_out[gid] = best;\n"
    "    if (fl != 0u) atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "}\n";
}

static NSString *cad_msl_part3(void)
{
    return @
    "// -------------------------------------------------------------------\n"
    "// Pillar 6: Single-CB CSG SDF Evaluation & Parallel Marching Cubes\n"
    "// -------------------------------------------------------------------\n"
    "static inline float csg_smin_dev(float a, float b, float k) {\n"
    "    const float h = max(k - fabs(a - b), 0.0f) / k;\n"
    "    return min(a, b) - h * h * k * 0.25f;\n"
    "}\n"
    "\n"
    "static inline float4 csg_smin4_dev(float4 a, float4 b, float k) {\n"
    "    const float4 h = max(k - fabs(a - b), float4(0.0f)) / k;\n"
    "    return min(a, b) - h * h * (k * 0.25f);\n"
    "}\n"
    "\n"
    "static inline float4 eval_csg_fast4_dev(uint n_ops, constant CsgOp *ops,\n"
    "                                        float4 px, float4 py, float4 pz) {\n"
    "    float4 v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;\n"
    "    float4 sx = px, sy = py, sz = pz;\n"
    "    float s_sav = 1.0f;\n"
    "    int sp = 0;\n"
    "    for (uint i = 0u; i < n_ops; i++) {\n"
    "        const uint code = ops[i].opcode;\n"
    "        constant float *a = ops[i].a;\n"
    "        if (code <= 7u) {\n"
    "            float4 val = 0.0f;\n"
    "            if (code == 0u) {\n"
    "                const float4 dx = px - a[4], dy = py - a[5], dz = pz - a[6];\n"
    "                val = sqrt(fma(dz, dz, fma(dy, dy, dx * dx))) - a[0];\n"
    "            } else if (code == 1u) {\n"
    "                const float4 dx = fabs(px - a[4]) - a[0], dy = fabs(py - a[5]) - a[1], dz = fabs(pz - a[6]) - a[2];\n"
    "                const float4 mx = max(dx, 0.0f), my = max(dy, 0.0f), mz = max(dz, 0.0f);\n"
    "                val = sqrt(fma(mz, mz, fma(my, my, mx * mx))) + min(max(dx, max(dy, dz)), 0.0f);\n"
    "            } else if (code == 2u) {\n"
    "                const float4 dx = fabs(px - a[4]) - a[0], dy = fabs(py - a[5]) - a[1], dz = fabs(pz - a[6]) - a[2];\n"
    "                const float4 mx = max(dx, 0.0f), my = max(dy, 0.0f), mz = max(dz, 0.0f);\n"
    "                val = sqrt(fma(mz, mz, fma(my, my, mx * mx))) + min(max(dx, max(dy, dz)), 0.0f) - a[3];\n"
    "            } else if (code == 3u) {\n"
    "                const float4 qx = px - a[4], qy = py - a[5], qz = pz - a[6];\n"
    "                const float4 dr = sqrt(fma(qy, qy, qx * qx)) - a[0], dh = fabs(qz) - a[1];\n"
    "                const float4 mr = max(dr, 0.0f), mh = max(dh, 0.0f);\n"
    "                val = sqrt(fma(mh, mh, mr * mr)) + min(max(dr, dh), 0.0f);\n"
    "            } else if (code == 4u) {\n"
    "                const float4 qx_v = px - a[4], qy_v = py - a[5], qz_v = pz - a[6];\n"
    "                const float r = a[0], hh = 0.5f * a[1];\n"
    "                const float4 qx = sqrt(fma(qy_v, qy_v, qx_v * qx_v)), qy = qz_v;\n"
    "                const float4 ca_x = qx - min(qx, select(float4(0.0f), float4(r), qy < 0.0f));\n"
    "                const float4 ca_y = fabs(qy) - hh;\n"
    "                const float k2x = -r, k2y = 2.0f * hh, k2d = fma(k2y, k2y, k2x * k2x);\n"
    "                const float4 tb = clamp(fma(hh - qy, k2y, (-qx) * k2x) / k2d, 0.0f, 1.0f);\n"
    "                const float4 cb_x = fma(k2x, tb, qx), cb_y = fma(k2y, tb, qy - hh);\n"
    "                const float4 sgn = select(float4(1.0f), float4(-1.0f), (cb_x < 0.0f) & (ca_y < 0.0f));\n"
    "                val = sgn * min(sqrt(fma(ca_y, ca_y, ca_x * ca_x)), sqrt(fma(cb_y, cb_y, cb_x * cb_x)));\n"
    "            } else if (code == 5u) {\n"
    "                const float4 qx = px - a[4], qy = py - a[5], qz = pz - a[6];\n"
    "                const float4 tr = sqrt(fma(qy, qy, qx * qx)) - a[0];\n"
    "                val = sqrt(fma(qz, qz, tr * tr)) - a[1];\n"
    "            } else if (code == 6u) {\n"
    "                const float4 qx = px - a[4], qy = py - a[5], qz = pz - a[6];\n"
    "                const float4 dz = qz - clamp(qz, -a[1], a[1]);\n"
    "                val = sqrt(fma(dz, dz, fma(qy, qy, qx * qx))) - a[0];\n"
    "            } else {\n"
    "                float nl = 0.0f;\n"
    "                const float3 nh = v3_normalize_safe(float3(a[0], a[1], a[2]), nl);\n"
    "                val = fma(nh.z, pz, fma(nh.y, py, fma(nh.x, px, a[3])));\n"
    "            }\n"
    "            if (sp == 0) v0 = val; else if (sp == 1) v1 = val; else if (sp == 2) v2 = val; else v3 = val;\n"
    "            sp++;\n"
    "        } else if (code <= 13u) {\n"
    "            sp--;\n"
    "            const float4 b = (sp == 1) ? v1 : ((sp == 2) ? v2 : v3);\n"
    "            float4 l = (sp == 1) ? v0 : ((sp == 2) ? v1 : v2);\n"
    "            if (code == 8u) l = min(l, b);\n"
    "            else if (code == 9u) l = max(l, b);\n"
    "            else if (code == 10u) l = max(l, -b);\n"
    "            else if (code == 11u) l = csg_smin4_dev(l, b, a[0]);\n"
    "            else if (code == 12u) l = -csg_smin4_dev(-l, -b, a[0]);\n"
    "            else l = -csg_smin4_dev(-l, b, a[0]);\n"
    "            if (sp == 1) v0 = l; else if (sp == 2) v1 = l; else v2 = l;\n"
    "        } else if (code == 14u) {\n"
    "            sx = px; sy = py; sz = pz; s_sav = (a[12] > 0.0f) ? a[12] : 1.0f;\n"
    "            const float4 nx = fma(a[0], px, fma(a[1], py, fma(a[2], pz, a[3])));\n"
    "            const float4 ny = fma(a[4], px, fma(a[5], py, fma(a[6], pz, a[7])));\n"
    "            const float4 nz = fma(a[8], px, fma(a[9], py, fma(a[10], pz, a[11])));\n"
    "            px = nx; py = ny; pz = nz;\n"
    "        } else if (code == 15u) {\n"
    "            px = sx; py = sy; pz = sz;\n"
    "            if (sp == 1) v0 *= s_sav; else if (sp == 2) v1 *= s_sav; else if (sp == 3) v2 *= s_sav; else v3 *= s_sav;\n"
    "        }\n"
    "    }\n"
    "    return v0;\n"
    "}\n"
    "\n"
    "static inline float eval_csg_fast_dev(uint n_ops, constant CsgOp *ops,\n"
    "                                      float3 p_world) {\n"
    "    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;\n"
    "    float3 p = p_world, p_sav = p_world;\n"
    "    float s_sav = 1.0f;\n"
    "    int sp = 0;\n"
    "    for (uint i = 0u; i < n_ops; i++) {\n"
    "        const uint code = ops[i].opcode;\n"
    "        constant float *a = ops[i].a;\n"
    "        if (code <= 7u) {\n"
    "            float val = 0.0f;\n"
    "            if (code == 0u) {\n"
    "                val = norm3_safe(p - float3(a[4], a[5], a[6])) - a[0];\n"
    "            } else if (code == 1u) {\n"
    "                const float3 d = fabs(p - float3(a[4], a[5], a[6])) - float3(a[0], a[1], a[2]);\n"
    "                val = norm3_safe(max(d, float3(0.0f))) + min(max(d.x, max(d.y, d.z)), 0.0f);\n"
    "            } else if (code == 2u) {\n"
    "                const float3 d = fabs(p - float3(a[4], a[5], a[6])) - float3(a[0], a[1], a[2]);\n"
    "                val = norm3_safe(max(d, float3(0.0f))) + min(max(d.x, max(d.y, d.z)), 0.0f) - a[3];\n"
    "            } else if (code == 3u) {\n"
    "                const float3 q = p - float3(a[4], a[5], a[6]);\n"
    "                const float dx = norm2_safe(q.x, q.y) - a[0], dy = fabs(q.z) - a[1];\n"
    "                val = norm2_safe(max(dx, 0.0f), max(dy, 0.0f)) + min(max(dx, dy), 0.0f);\n"
    "            } else if (code == 4u) {\n"
    "                const float3 q = p - float3(a[4], a[5], a[6]);\n"
    "                const float r = a[0], hh = 0.5f * a[1];\n"
    "                const float qx = norm2_safe(q.x, q.y), qy = q.z;\n"
    "                const float ca_x = qx - min(qx, qy < 0.0f ? r : 0.0f), ca_y = fabs(qy) - hh;\n"
    "                const float k2x = -r, k2y = 2.0f * hh;\n"
    "                const float klen = norm2_safe(k2x, k2y);\n"
    "                const float ux = k2x / klen, uy = k2y / klen;\n"
    "                const float tb = clamp(fma(hh - qy, uy, (-qx) * ux) / klen, 0.0f, 1.0f);\n"
    "                const float cb_x = fma(k2x, tb, qx), cb_y = fma(k2y, tb, qy - hh);\n"
    "                const float sgn = (cb_x < 0.0f && ca_y < 0.0f) ? -1.0f : 1.0f;\n"
    "                val = sgn * min(norm2_safe(ca_x, ca_y), norm2_safe(cb_x, cb_y));\n"
    "            } else if (code == 5u) {\n"
    "                const float3 q = p - float3(a[4], a[5], a[6]);\n"
    "                val = norm2_safe(norm2_safe(q.x, q.y) - a[0], q.z) - a[1];\n"
    "            } else if (code == 6u) {\n"
    "                const float3 q = p - float3(a[4], a[5], a[6]);\n"
    "                val = norm3_safe(float3(q.x, q.y, q.z - clamp(q.z, -a[1], a[1]))) - a[0];\n"
    "            } else {\n"
    "                float nl = 0.0f;\n"
    "                val = v3_dot(v3_normalize_safe(float3(a[0], a[1], a[2]), nl), p) + a[3];\n"
    "            }\n"
    "            if (sp == 0) v0 = val; else if (sp == 1) v1 = val; else if (sp == 2) v2 = val; else v3 = val;\n"
    "            sp++;\n"
    "        } else if (code <= 13u) {\n"
    "            sp--;\n"
    "            const float b = (sp == 1) ? v1 : ((sp == 2) ? v2 : v3);\n"
    "            float l = (sp == 1) ? v0 : ((sp == 2) ? v1 : v2);\n"
    "            if (code == 8u) l = min(l, b);\n"
    "            else if (code == 9u) l = max(l, b);\n"
    "            else if (code == 10u) l = max(l, -b);\n"
    "            else if (code == 11u) l = csg_smin_dev(l, b, a[0]);\n"
    "            else if (code == 12u) l = -csg_smin_dev(-l, -b, a[0]);\n"
    "            else l = -csg_smin_dev(-l, b, a[0]);\n"
    "            if (sp == 1) v0 = l; else if (sp == 2) v1 = l; else v2 = l;\n"
    "        } else if (code == 14u) {\n"
    "            p_sav = p; s_sav = (a[12] > 0.0f) ? a[12] : 1.0f;\n"
    "            p = float3(fma(a[0], p.x, fma(a[1], p.y, fma(a[2], p.z, a[3]))),\n"
    "                       fma(a[4], p.x, fma(a[5], p.y, fma(a[6], p.z, a[7]))),\n"
    "                       fma(a[8], p.x, fma(a[9], p.y, fma(a[10], p.z, a[11]))));\n"
    "        } else if (code == 15u) {\n"
    "            p = p_sav;\n"
    "            if (sp == 1) v0 *= s_sav; else if (sp == 2) v1 *= s_sav; else if (sp == 3) v2 *= s_sav; else v3 *= s_sav;\n"
    "        }\n"
    "    }\n"
    "    return v0;\n"
    "}\n"
    "\n"
    "static inline float eval_csg_deep_dev(uint n_ops, constant CsgOp *ops,\n"
    "                                      float3 p_world) {\n"
    "    float vstack[32];\n"
    "    float3 pstack[8];\n"
    "    float sstack[8];\n"
    "    int sp = 0, xp = 0;\n"
    "    float3 p = p_world;\n"
    "    for (uint i = 0u; i < n_ops; i++) {\n"
    "        const uint code = ops[i].opcode;\n"
    "        constant float *a = ops[i].a;\n"
    "        if (code == 0u) {\n"
    "            vstack[sp++] = norm3_safe(p - float3(a[4], a[5], a[6])) - a[0];\n"
    "        } else if (code == 1u) {\n"
    "            const float3 d = fabs(p - float3(a[4], a[5], a[6])) - float3(a[0], a[1], a[2]);\n"
    "            vstack[sp++] = norm3_safe(max(d, float3(0.0f))) + min(max(d.x, max(d.y, d.z)), 0.0f);\n"
    "        } else if (code == 2u) {\n"
    "            const float3 d = fabs(p - float3(a[4], a[5], a[6])) - float3(a[0], a[1], a[2]);\n"
    "            vstack[sp++] = norm3_safe(max(d, float3(0.0f))) + min(max(d.x, max(d.y, d.z)), 0.0f) - a[3];\n"
    "        } else if (code == 3u) {\n"
    "            const float3 q = p - float3(a[4], a[5], a[6]);\n"
    "            const float dx = norm2_safe(q.x, q.y) - a[0], dy = fabs(q.z) - a[1];\n"
    "            vstack[sp++] = norm2_safe(max(dx, 0.0f), max(dy, 0.0f)) + min(max(dx, dy), 0.0f);\n"
    "        } else if (code == 4u) {\n"
    "            const float3 q = p - float3(a[4], a[5], a[6]);\n"
    "            const float r = a[0], hh = 0.5f * a[1];\n"
    "            const float qx = norm2_safe(q.x, q.y), qy = q.z;\n"
    "            const float ca_x = qx - min(qx, qy < 0.0f ? r : 0.0f);\n"
    "            const float ca_y = fabs(qy) - hh;\n"
    "            const float k2x = -r, k2y = 2.0f * hh;\n"
    "            const float klen = norm2_safe(k2x, k2y);\n"
    "            const float ux = k2x / klen, uy = k2y / klen;\n"
    "            const float tb = clamp(fma(hh - qy, uy, (-qx) * ux) / klen, 0.0f, 1.0f);\n"
    "            const float cb_x = fma(k2x, tb, qx), cb_y = fma(k2y, tb, qy - hh);\n"
    "            const float sgn = (cb_x < 0.0f && ca_y < 0.0f) ? -1.0f : 1.0f;\n"
    "            vstack[sp++] = sgn * min(norm2_safe(ca_x, ca_y), norm2_safe(cb_x, cb_y));\n"
    "        } else if (code == 5u) {\n"
    "            const float3 q = p - float3(a[4], a[5], a[6]);\n"
    "            vstack[sp++] = norm2_safe(norm2_safe(q.x, q.y) - a[0], q.z) - a[1];\n"
    "        } else if (code == 6u) {\n"
    "            const float3 q = p - float3(a[4], a[5], a[6]);\n"
    "            const float qz = q.z - clamp(q.z, -a[1], a[1]);\n"
    "            vstack[sp++] = norm3_safe(float3(q.x, q.y, qz)) - a[0];\n"
    "        } else if (code == 7u) {\n"
    "            float nl = 0.0f;\n"
    "            const float3 nh = v3_normalize_safe(float3(a[0], a[1], a[2]), nl);\n"
    "            vstack[sp++] = v3_dot(nh, p) + a[3];\n"
    "        } else if (code == 8u) {\n"
    "            const float b = vstack[--sp]; vstack[sp - 1] = min(vstack[sp - 1], b);\n"
    "        } else if (code == 9u) {\n"
    "            const float b = vstack[--sp]; vstack[sp - 1] = max(vstack[sp - 1], b);\n"
    "        } else if (code == 10u) {\n"
    "            const float b = vstack[--sp]; vstack[sp - 1] = max(vstack[sp - 1], -b);\n"
    "        } else if (code == 11u) {\n"
    "            const float b = vstack[--sp]; vstack[sp - 1] = csg_smin_dev(vstack[sp - 1], b, a[0]);\n"
    "        } else if (code == 12u) {\n"
    "            const float b = vstack[--sp]; vstack[sp - 1] = -csg_smin_dev(-vstack[sp - 1], -b, a[0]);\n"
    "        } else if (code == 13u) {\n"
    "            const float b = vstack[--sp]; vstack[sp - 1] = -csg_smin_dev(-vstack[sp - 1], b, a[0]);\n"
    "        } else if (code == 14u) {\n"
    "            pstack[xp] = p; sstack[xp] = (a[12] > 0.0f) ? a[12] : 1.0f; xp++;\n"
    "            p = float3(fma(a[0], p.x, fma(a[1], p.y, fma(a[2], p.z, a[3]))),\n"
    "                       fma(a[4], p.x, fma(a[5], p.y, fma(a[6], p.z, a[7]))),\n"
    "                       fma(a[8], p.x, fma(a[9], p.y, fma(a[10], p.z, a[11]))));\n"
    "        } else if (code == 15u) {\n"
    "            xp--; p = pstack[xp]; vstack[sp - 1] *= sstack[xp];\n"
    "        }\n"
    "    }\n"
    "    return vstack[0];\n"
    "}\n"
    "\n"
    "kernel void cad_val_csg_ops(device const CsgOp *ops [[buffer(0)]],\n"
    "                            device atomic_uint *st_buf [[buffer(1)]],\n"
    "                            device uint *ind_args [[buffer(2)]],\n"
    "                            constant CsgP &P [[buffer(3)]],\n"
    "                            uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    uint fl = 0u;\n"
    "    int sp = 0, xp = 0, max_sp = 0, max_xp = 0;\n"
    "    float max_p = max(max(fabs(P.ox), fabs(P.oy)), fabs(P.oz));\n"
    "    max_p = max(max_p, max(fabs(fma(float(P.nx), P.hx, P.ox)), max(fabs(fma(float(P.ny), P.hy, P.oy)), fabs(fma(float(P.nz), P.hz, P.oz)))));\n"
    "    for (uint i = 0u; i < P.n_ops; i++) {\n"
    "        const uint code = ops[i].opcode;\n"
    "        if (code > 15u) { fl |= CAD_ST_RANGE; continue; }\n"
    "        for (int k = 0; k < 16; k++) {\n"
    "            const float ak = ops[i].a[k];\n"
    "            if (!isfinite(ak)) fl |= CAD_ST_NONFIN;\n"
    "            else max_p = max(max_p, fabs(ak));\n"
    "        }\n"
    "        const device float *a = ops[i].a;\n"
    "        if (code == 0u) { if (a[0] <= 0.0f) fl |= CAD_ST_RANGE; sp++; }\n"
    "        else if (code == 1u) { if (a[0] <= 0.0f || a[1] <= 0.0f || a[2] <= 0.0f) fl |= CAD_ST_RANGE; sp++; }\n"
    "        else if (code == 2u) { if (a[0] <= 0.0f || a[1] <= 0.0f || a[2] <= 0.0f || a[3] < 0.0f) fl |= CAD_ST_RANGE; sp++; }\n"
    "        else if (code == 3u || code == 4u || code == 5u) { if (a[0] <= 0.0f || a[1] <= 0.0f) fl |= CAD_ST_RANGE; sp++; }\n"
    "        else if (code == 6u) { if (a[0] <= 0.0f || a[1] < 0.0f) fl |= CAD_ST_RANGE; sp++; }\n"
    "        else if (code == 7u) {\n"
    "            const float nl = norm3_safe(float3(a[0], a[1], a[2]));\n"
    "            if (!isfinite(nl)) fl |= CAD_ST_NONFIN;\n"
    "            else if (nl <= 0.0f) fl |= CAD_ST_RANGE;\n"
    "            sp++;\n"
    "        } else if (code == 8u || code == 9u || code == 10u) {\n"
    "            if (sp < 2) fl |= CAD_ST_RANGE; else sp--;\n"
    "        } else if (code == 11u || code == 12u || code == 13u) {\n"
    "            if (a[0] <= 0.0f) fl |= CAD_ST_RANGE;\n"
    "            if (sp < 2) fl |= CAD_ST_RANGE; else sp--;\n"
    "        } else if (code == 14u) {\n"
    "            if (a[12] < 0.0f) fl |= CAD_ST_RANGE;\n"
    "            xp++; if (xp > 8) fl |= CAD_ST_RANGE;\n"
    "        } else if (code == 15u) {\n"
    "            if (xp <= 0 || sp < 1) fl |= CAD_ST_RANGE; else xp--;\n"
    "        }\n"
    "        if (sp > max_sp) max_sp = sp;\n"
    "        if (xp > max_xp) max_xp = xp;\n"
    "        if (sp > 32) fl |= CAD_ST_RANGE;\n"
    "    }\n"
    "    if (sp != 1 || xp != 0) fl |= CAD_ST_RANGE;\n"
    "    const float min_h = min(P.hx, min(P.hy, P.hz));\n"
    "    const uint deep = (max_sp > 4 || max_xp > 1 || max_p > 1.0e5f || max_p < 1.0e-4f || min_h < 1.0e-5f) ? 1u : 0u;\n"
    "    atomic_store_explicit(&st_buf[1], deep, memory_order_relaxed);\n"
    "    if (fl != 0u) atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "    const uint n_tg = (fl == 0u) ? ((P.nx * P.ny * P.nz + CAD_TG - 1u) / CAD_TG) : 0u;\n"
    "    ind_args[4] = (fl == 0u && deep == 0u) ? ((P.nx + 31u) >> 5) : 0u;\n"
    "    ind_args[5] = (P.ny + 7u) >> 3;\n"
    "    ind_args[6] = P.nz;\n"
    "    ind_args[8] = (deep != 0u) ? n_tg : 0u; ind_args[9] = 1u; ind_args[10] = 1u;\n"
    "}\n"
    "\n"
    "kernel void cad_csg_sdf_eval(constant CsgOp *ops_c [[buffer(0)]],\n"
    "                             device float *sdf_out [[buffer(1)]],\n"
    "                             device atomic_uint *st_buf [[buffer(2)]],\n"
    "                             constant CsgP &P [[buffer(3)]],\n"
    "                             uint3 gid3 [[thread_position_in_grid]]) {\n"
    "    if (k_cad_fast == 1u) {\n"
    "        const uint ix0 = gid3.x << 2;\n"
    "        const uint iy = gid3.y;\n"
    "        const uint iz = gid3.z;\n"
    "        if (ix0 >= P.nx || iy >= P.ny || iz >= P.nz) return;\n"
    "        const float px0 = fma(float(ix0), P.hx, P.ox);\n"
    "        const float4 px = float4(px0, px0 + P.hx, fma(2.0f, P.hx, px0), fma(3.0f, P.hx, px0));\n"
    "        const float4 py = float4(fma(float(iy), P.hy, P.oy));\n"
    "        const float4 pz = float4(fma(float(iz), P.hz, P.oz));\n"
    "        const float4 v = eval_csg_fast4_dev(P.n_ops, ops_c, px, py, pz);\n"
    "        const ulong base = (ulong(iz) * ulong(P.ny) + ulong(iy)) * ulong(P.nx) + ulong(ix0);\n"
    "        if (ix0 + 3u < P.nx) {\n"
    "            if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w))\n"
    "                atomic_fetch_or_explicit(&st_buf[0], CAD_ST_NONFIN, memory_order_relaxed);\n"
    "            sdf_out[base + 0ul] = v.x;\n"
    "            sdf_out[base + 1ul] = v.y;\n"
    "            sdf_out[base + 2ul] = v.z;\n"
    "            sdf_out[base + 3ul] = v.w;\n"
    "        } else {\n"
    "            for (uint c = 0u; c < 4u && ix0 + c < P.nx; c++) {\n"
    "                const float vc = v[c];\n"
    "                if (!isfinite(vc)) atomic_fetch_or_explicit(&st_buf[0], CAD_ST_NONFIN, memory_order_relaxed);\n"
    "                sdf_out[base + c] = vc;\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        const uint gid = gid3.x;\n"
    "        const ulong tot = ulong(P.nx) * ulong(P.ny) * ulong(P.nz);\n"
    "        if (ulong(gid) >= tot) return;\n"
    "        const ulong plane = ulong(P.nx) * ulong(P.ny);\n"
    "        const uint iz = uint(ulong(gid) / plane);\n"
    "        const uint rem = uint(ulong(gid) - ulong(iz) * plane);\n"
    "        const uint iy = rem / P.nx;\n"
    "        const uint ix = rem - iy * P.nx;\n"
    "        const float3 p = float3(fma(float(ix), P.hx, P.ox),\n"
    "                                fma(float(iy), P.hy, P.oy),\n"
    "                                fma(float(iz), P.hz, P.oz));\n"
    "        const float v = eval_csg_deep_dev(P.n_ops, ops_c, p);\n"
    "        if (!isfinite(v)) atomic_fetch_or_explicit(&st_buf[0], CAD_ST_NONFIN, memory_order_relaxed);\n"
    "        sdf_out[gid] = v;\n"
    "    }\n"
    "}\n"
    "\n"
    "// 8x8x4 (256-thread) block Marching Cubes counting with 9x9x5 TG-SRAM halo.\n"
    "kernel void cad_mc_count_blocks(device const float *sdf [[buffer(0)]],\n"
    "                                device const uchar *mc_cnt [[buffer(1)]],\n"
    "                                device uint *cell_meta [[buffer(2)]],\n"
    "                                device uint *blk_v [[buffer(3)]],\n"
    "                                device uint *blk_t [[buffer(4)]],\n"
    "                                device const uint *st_buf [[buffer(5)]],\n"
    "                                constant CsgP &P [[buffer(6)]],\n"
    "                                uint blk [[threadgroup_position_in_grid]],\n"
    "                                uint tid [[thread_index_in_threadgroup]],\n"
    "                                uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                                uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    if (blk >= P.n_blk) return;\n"
    "    if (st_buf[0] != 0u) {\n"
    "        if (tid == 0u) { blk_v[blk] = 0u; blk_t[blk] = 0u; }\n"
    "        return;\n"
    "    }\n"
    "    const uint bz = blk / (P.nbx * P.nby);\n"
    "    const uint rem = blk - bz * (P.nbx * P.nby);\n"
    "    const uint by = rem / P.nbx;\n"
    "    const uint bx = rem - by * P.nbx;\n"
    "    const uint gx0 = bx << 3, gy0 = by << 3, gz0 = bz << 2;\n"
    "    const ulong plane = ulong(P.nx) * ulong(P.ny);\n"
    "    const float iso = P.iso_level;\n"
    "\n"
    "    // Cooperatively load 9x9x5 = 405 SDF values into TG-SRAM.\n"
    "    threadgroup float halo[405];\n"
    "    for (uint h = tid; h < 405u; h += CAD_TG) {\n"
    "        const uint hz = h / 81u;\n"
    "        const uint hr = h - hz * 81u;\n"
    "        const uint hy = hr / 9u;\n"
    "        const uint hx = hr - hy * 9u;\n"
    "        const uint gx = gx0 + hx, gy = gy0 + hy, gz = gz0 + hz;\n"
    "        halo[h] = (gx < P.nx && gy < P.ny && gz < P.nz)\n"
    "                      ? sdf[ulong(gz) * plane + ulong(gy) * P.nx + gx]\n"
    "                      : iso;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    const uint lx = tid & 7u, ly = (tid >> 3) & 7u, lz = tid >> 6;\n"
    "    const uint gx = gx0 + lx, gy = gy0 + ly, gz = gz0 + lz;\n"
    "    uint mask3 = 0u, case_id = 0u;\n"
    "    if (gx < P.nx && gy < P.ny && gz < P.nz) {\n"
    "        const uint hi0 = lz * 81u + ly * 9u + lx;\n"
    "        const bool in0 = halo[hi0] < iso;\n"
    "        if (gx + 1u < P.nx && ((halo[hi0 + 1u] < iso) != in0)) mask3 |= 1u;\n"
    "        if (gy + 1u < P.ny && ((halo[hi0 + 9u] < iso) != in0)) mask3 |= 2u;\n"
    "        if (gz + 1u < P.nz && ((halo[hi0 + 81u] < iso) != in0)) mask3 |= 4u;\n"
    "        if (gx + 1u < P.nx && gy + 1u < P.ny && gz + 1u < P.nz) {\n"
    "            if (in0) case_id |= 1u;\n"
    "            if (halo[hi0 + 1u] < iso) case_id |= 2u;\n"
    "            if (halo[hi0 + 9u] < iso) case_id |= 4u;\n"
    "            if (halo[hi0 + 10u] < iso) case_id |= 8u;\n"
    "            if (halo[hi0 + 81u] < iso) case_id |= 16u;\n"
    "            if (halo[hi0 + 82u] < iso) case_id |= 32u;\n"
    "            if (halo[hi0 + 90u] < iso) case_id |= 64u;\n"
    "            if (halo[hi0 + 91u] < iso) case_id |= 128u;\n"
    "        }\n"
    "    }\n"
    "    const uint nv = popcount(mask3);\n"
    "    const uint nt = uint(mc_cnt[case_id]);\n"
    "    const uint v_ex = simd_prefix_exclusive_sum(nv);\n"
    "    const uint t_ex = simd_prefix_exclusive_sum(nt);\n"
    "    threadgroup uint sg_v[8], sg_t[8];\n"
    "    if (sgl == 31u) { sg_v[sg] = v_ex + nv; sg_t[sg] = t_ex + nt; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint av = 0u, at = 0u;\n"
    "        for (uint k = 0u; k < 8u; k++) {\n"
    "            const uint dv = sg_v[k], dt = sg_t[k];\n"
    "            sg_v[k] = av; sg_t[k] = at;\n"
    "            av += dv; at += dt;\n"
    "        }\n"
    "        blk_v[blk] = av; blk_t[blk] = at;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (gx < P.nx && gy < P.ny && gz < P.nz) {\n"
    "        const uint lv = sg_v[sg] + v_ex;\n"
    "        const uint lt = sg_t[sg] + t_ex;\n"
    "        cell_meta[ulong(gz) * plane + ulong(gy) * P.nx + gx] =\n"
    "            case_id | (mask3 << 8) | (lv << 11) | (lt << 21);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void cad_mc_scan_blk(device const uint *blk_v [[buffer(0)]],\n"
    "                            device const uint *blk_t [[buffer(1)]],\n"
    "                            device uint *blk_v_off [[buffer(2)]],\n"
    "                            device uint *blk_t_off [[buffer(3)]],\n"
    "                            device uint *blk_a_off [[buffer(4)]],\n"
    "                            device uint *sb_v [[buffer(5)]],\n"
    "                            device uint *sb_t [[buffer(6)]],\n"
    "                            device uint *sb_a [[buffer(7)]],\n"
    "                            device const uint *st_buf [[buffer(8)]],\n"
    "                            constant CsgP &P [[buffer(9)]],\n"
    "                            uint tgid [[threadgroup_position_in_grid]],\n"
    "                            uint tid [[thread_index_in_threadgroup]],\n"
    "                            uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                            uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    const uint gid = tgid * CAD_TG + tid;\n"
    "    const bool ok = (st_buf[0] == 0u && gid < P.n_blk);\n"
    "    const uint vv = ok ? blk_v[gid] : 0u;\n"
    "    const uint tt = ok ? blk_t[gid] : 0u;\n"
    "    const uint aa = (vv > 0u || tt > 0u) ? 1u : 0u;\n"
    "    const uint ve = simd_prefix_exclusive_sum(vv);\n"
    "    const uint te = simd_prefix_exclusive_sum(tt);\n"
    "    const uint ae = simd_prefix_exclusive_sum(aa);\n"
    "    threadgroup uint sv[8], st[8], sa[8];\n"
    "    if (sgl == 31u) { sv[sg] = ve + vv; st[sg] = te + tt; sa[sg] = ae + aa; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint av = 0u, at = 0u, aac = 0u;\n"
    "        for (uint k = 0u; k < 8u; k++) {\n"
    "            const uint dv = sv[k], dt = st[k], da = sa[k];\n"
    "            sv[k] = av; st[k] = at; sa[k] = aac;\n"
    "            av += dv; at += dt; aac += da;\n"
    "        }\n"
    "        sb_v[tgid] = av; sb_t[tgid] = at; sb_a[tgid] = aac;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (gid < P.n_blk) {\n"
    "        blk_v_off[gid] = sv[sg] + ve;\n"
    "        blk_t_off[gid] = st[sg] + te;\n"
    "        blk_a_off[gid] = sa[sg] + ae;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void cad_mc_scan_top(device uint *sb_v [[buffer(0)]],\n"
    "                            device uint *sb_t [[buffer(1)]],\n"
    "                            device uint *sb_a [[buffer(2)]],\n"
    "                            device uint *counts_out [[buffer(3)]],\n"
    "                            device uint *ind_args [[buffer(4)]],\n"
    "                            device atomic_uint *st_buf [[buffer(5)]],\n"
    "                            constant CsgP &P [[buffer(6)]],\n"
    "                            uint tid [[thread_index_in_threadgroup]]) {\n"
    "    if (tid != 0u) return;\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) {\n"
    "        counts_out[0] = 0u; counts_out[1] = 0u;\n"
    "        ind_args[0] = 0u; ind_args[1] = 1u; ind_args[2] = 1u;\n"
    "        ind_args[12] = 0u; ind_args[13] = 1u; ind_args[14] = 1u;\n"
    "        return;\n"
    "    }\n"
    "    ulong tv = 0ul, tt = 0ul, ta = 0ul;\n"
    "    for (uint b = 0u; b < P.n_scan_blks; b++) {\n"
    "        const uint dv = sb_v[b], dt = sb_t[b], da = sb_a[b];\n"
    "        sb_v[b] = uint(tv); sb_t[b] = uint(tt); sb_a[b] = uint(ta);\n"
    "        tv += dv; tt += dt; ta += da;\n"
    "    }\n"
    "    const uint c0 = (tv <= 0xFFFFFFFFul) ? uint(tv) : 0xFFFFFFFFu;\n"
    "    const uint c1 = (tt <= 0xFFFFFFFFul) ? uint(tt) : 0xFFFFFFFFu;\n"
    "    counts_out[0] = c0; counts_out[1] = c1;\n"
    "    atomic_store_explicit(&st_buf[2], c0, memory_order_relaxed);\n"
    "    atomic_store_explicit(&st_buf[3], c1, memory_order_relaxed);\n"
    "    if (tv > ulong(P.max_verts) || tt > ulong(P.max_tris)) {\n"
    "        atomic_fetch_or_explicit(&st_buf[0], CAD_ST_RANGE, memory_order_relaxed);\n"
    "        ind_args[0] = 0u; ind_args[1] = 1u; ind_args[2] = 1u;\n"
    "        ind_args[12] = 0u; ind_args[13] = 1u; ind_args[14] = 1u;\n"
    "        return;\n"
    "    }\n"
    "    const uint deep = atomic_load_explicit(&st_buf[1], memory_order_relaxed);\n"
    "    ind_args[0] = (deep == 0u) ? uint(ta) : 0u; ind_args[1] = 1u; ind_args[2] = 1u;\n"
    "    ind_args[12] = (deep != 0u) ? uint(ta) : 0u; ind_args[13] = 1u; ind_args[14] = 1u;\n"
    "}\n"
    "\n"
    "kernel void cad_mc_scan_add(device const uint *blk_v [[buffer(0)]],\n"
    "                            device const uint *blk_t [[buffer(1)]],\n"
    "                            device uint *blk_v_off [[buffer(2)]],\n"
    "                            device uint *blk_t_off [[buffer(3)]],\n"
    "                            device const uint *blk_a_off [[buffer(4)]],\n"
    "                            device const uint *sb_v [[buffer(5)]],\n"
    "                            device const uint *sb_t [[buffer(6)]],\n"
    "                            device const uint *sb_a [[buffer(7)]],\n"
    "                            device uint *act_blks [[buffer(8)]],\n"
    "                            device const uint *st_buf [[buffer(9)]],\n"
    "                            constant CsgP &P [[buffer(10)]],\n"
    "                            uint tgid [[threadgroup_position_in_grid]],\n"
    "                            uint tid [[thread_index_in_threadgroup]]) {\n"
    "    if (st_buf[0] != 0u) return;\n"
    "    const uint gid = tgid * CAD_TG + tid;\n"
    "    if (gid < P.n_blk) {\n"
    "        blk_v_off[gid] += sb_v[tgid];\n"
    "        blk_t_off[gid] += sb_t[tgid];\n"
    "        if (blk_v[gid] > 0u || blk_t[gid] > 0u) {\n"
    "            act_blks[sb_a[tgid] + blk_a_off[gid]] = gid;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline uint mc_lookup_vid_dev(constant CsgP &P,\n"
    "                                     device const uint *cell_meta,\n"
    "                                     device const uint *blk_v_off,\n"
    "                                     uint gx, uint gy, uint gz, uint axis) {\n"
    "    const ulong plane = ulong(P.nx) * ulong(P.ny);\n"
    "    const uint meta = cell_meta[ulong(gz) * plane + ulong(gy) * P.nx + gx];\n"
    "    const uint mask3 = (meta >> 8) & 7u;\n"
    "    const uint lv = (meta >> 11) & 1023u;\n"
    "    const uint blk = ((gz >> 2) * P.nby + (gy >> 3)) * P.nbx + (gx >> 3);\n"
    "    const uint sub = (axis == 0u) ? 0u : ((axis == 1u) ? (mask3 & 1u) : ((mask3 & 1u) + ((mask3 >> 1) & 1u)));\n"
    "    return blk_v_off[blk] + lv + sub;\n"
    "}\n"
    "\n"
    "constant uchar k_mc_own[12][4] = {\n"
    "    {0,0,0,0},{0,1,0,0},{0,0,1,0},{0,1,1,0},\n"
    "    {0,0,0,1},{1,0,0,1},{0,0,1,1},{1,0,1,1},\n"
    "    {0,0,0,2},{1,0,0,2},{0,1,0,2},{1,1,0,2}\n"
    "};\n"
    "\n"
    "kernel void cad_mc_emit(constant CsgOp *ops [[buffer(0)]],\n"
    "                        device const float *sdf [[buffer(1)]],\n"
    "                        device const uint *cell_meta [[buffer(2)]],\n"
    "                        device const uint *blk_v_off [[buffer(3)]],\n"
    "                        device const uint *blk_t_off [[buffer(4)]],\n"
    "                        device const uint *act_blks [[buffer(5)]],\n"
    "                        device const uchar *mc_cnt [[buffer(6)]],\n"
    "                        device const uchar *mc_tbl [[buffer(7)]],\n"
    "                        device float4 *verts_out [[buffer(8)]],\n"
    "                        device float4 *nrms_out [[buffer(9)]],\n"
    "                        device uint *indices_out [[buffer(10)]],\n"
    "                        device atomic_uint *st_buf [[buffer(11)]],\n"
    "                        constant CsgP &P [[buffer(12)]],\n"
    "                        uint tgid [[threadgroup_position_in_grid]],\n"
    "                        uint tid [[thread_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "    const uint blk = act_blks[tgid];\n"
    "    const uint bz = blk / (P.nbx * P.nby);\n"
    "    const uint rem = blk - bz * (P.nbx * P.nby);\n"
    "    const uint by = rem / P.nbx;\n"
    "    const uint bx = rem - by * P.nbx;\n"
    "    const uint gx = (bx << 3) + (tid & 7u);\n"
    "    const uint gy = (by << 3) + ((tid >> 3) & 7u);\n"
    "    const uint gz = (bz << 2) + (tid >> 6);\n"
    "    if (gx >= P.nx || gy >= P.ny || gz >= P.nz) return;\n"
    "\n"
    "    const ulong plane = ulong(P.nx) * ulong(P.ny);\n"
    "    const ulong vidx = ulong(gz) * plane + ulong(gy) * P.nx + gx;\n"
    "    const uint meta = cell_meta[vidx];\n"
    "    const uint case_id = meta & 255u;\n"
    "    const uint mask3 = (meta >> 8) & 7u;\n"
    "    const float h_min = min(P.hx, min(P.hy, P.hz));\n"
    "    const bool lin_only = (P.flags & 1u) != 0u;\n"
    "\n"
    "    if (mask3 != 0u) {\n"
    "        uint vid = blk_v_off[blk] + ((meta >> 11) & 1023u);\n"
    "        const float3 p0 = float3(fma(float(gx), P.hx, P.ox),\n"
    "                                 fma(float(gy), P.hy, P.oy),\n"
    "                                 fma(float(gz), P.hz, P.oz));\n"
    "        const float s0 = sdf[vidx];\n"
    "        for (uint ax = 0u; ax < 3u; ax++) {\n"
    "            if ((mask3 & (1u << ax)) == 0u) continue;\n"
    "            const float3 p1 = (ax == 0u) ? float3(p0.x + P.hx, p0.y, p0.z)\n"
    "                            : (ax == 1u) ? float3(p0.x, p0.y + P.hy, p0.z)\n"
    "                                         : float3(p0.x, p0.y, p0.z + P.hz);\n"
    "            const float s1 = (ax == 0u) ? sdf[vidx + 1ul]\n"
    "                           : (ax == 1u) ? sdf[vidx + P.nx]\n"
    "                                        : sdf[vidx + plane];\n"
    "            float t0 = 0.0f, f0 = s0 - P.iso_level;\n"
    "            float t1 = 1.0f, f1 = s1 - P.iso_level;\n"
    "            const float df0 = f1 - f0;\n"
    "            float t = (df0 != 0.0f) ? clamp(-f0 / df0, 0.0f, 1.0f) : 0.5f;\n"
    "            if (!lin_only) {\n"
    "                int stag = 0;\n"
    "                for (int it = 0; it < 10; it++) {\n"
    "                    const float3 pm = fma(t, p1 - p0, p0);\n"
    "                    const float fm = ((k_cad_fast == 1u) ? eval_csg_fast_dev(P.n_ops, ops, pm)\n"
    "                                                         : eval_csg_deep_dev(P.n_ops, ops, pm)) - P.iso_level;\n"
    "                    if (fabs(fm) <= 1.0e-4f * h_min) break;\n"
    "                    const int side = ((fm < 0.0f) == (f0 < 0.0f)) ? -1 : 1;\n"
    "                    if (side == -1) { t0 = t; f0 = fm; }\n"
    "                    else { t1 = t; f1 = fm; }\n"
    "                    if (side == stag) {\n"
    "                        t = 0.5f * (t0 + t1); stag = 0;\n"
    "                    } else {\n"
    "                        const float df = f1 - f0;\n"
    "                        t = (df != 0.0f) ? clamp(t0 - f0 * (t1 - t0) / df, t0, t1) : 0.5f * (t0 + t1);\n"
    "                        stag = side;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            const float3 vp = fma(t, p1 - p0, p0);\n"
    "            const float eps = max(1.0e-3f * h_min, 1.0e-5f * max(1.0f, v3_maxabs(vp)));\n"
    "            float g_x, g_y, g_z;\n"
    "            if (k_cad_fast == 1u) {\n"
    "                g_x = eval_csg_fast_dev(P.n_ops, ops, vp + float3(eps, 0, 0)) - eval_csg_fast_dev(P.n_ops, ops, vp - float3(eps, 0, 0));\n"
    "                g_y = eval_csg_fast_dev(P.n_ops, ops, vp + float3(0, eps, 0)) - eval_csg_fast_dev(P.n_ops, ops, vp - float3(0, eps, 0));\n"
    "                g_z = eval_csg_fast_dev(P.n_ops, ops, vp + float3(0, 0, eps)) - eval_csg_fast_dev(P.n_ops, ops, vp - float3(0, 0, eps));\n"
    "            } else {\n"
    "                g_x = eval_csg_deep_dev(P.n_ops, ops, vp + float3(eps, 0, 0)) - eval_csg_deep_dev(P.n_ops, ops, vp - float3(eps, 0, 0));\n"
    "                g_y = eval_csg_deep_dev(P.n_ops, ops, vp + float3(0, eps, 0)) - eval_csg_deep_dev(P.n_ops, ops, vp - float3(0, eps, 0));\n"
    "                g_z = eval_csg_deep_dev(P.n_ops, ops, vp + float3(0, 0, eps)) - eval_csg_deep_dev(P.n_ops, ops, vp - float3(0, 0, eps));\n"
    "            }\n"
    "            float nl = 0.0f;\n"
    "            const float3 vn = v3_normalize_safe(float3(g_x, g_y, g_z), nl);\n"
    "            if (!v3_isfinite(vp) || !v3_isfinite(vn)) {\n"
    "                atomic_fetch_or_explicit(&st_buf[0], CAD_ST_NONFIN, memory_order_relaxed);\n"
    "            }\n"
    "            verts_out[vid] = float4(vp, 0.0f);\n"
    "            nrms_out[vid] = float4(vn, 0.0f);\n"
    "            vid++;\n"
    "        }\n"
    "    }\n"
    "    const uint nt = uint(mc_cnt[case_id]);\n"
    "    if (nt > 0u) {\n"
    "        const uint t_base = blk_t_off[blk] + (meta >> 21);\n"
    "        const uint row_off = case_id * 15u;\n"
    "        for (uint t = 0u; t < nt; t++) {\n"
    "            const uint o = (t_base + t) * 3u;\n"
    "            for (uint c = 0u; c < 3u; c++) {\n"
    "                const uint e = uint(mc_tbl[row_off + t * 3u + c]);\n"
    "                indices_out[o + c] = mc_lookup_vid_dev(\n"
    "                    P, cell_meta, blk_v_off, gx + k_mc_own[e][0],\n"
    "                    gy + k_mc_own[e][1], gz + k_mc_own[e][2], k_mc_own[e][3]);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n";
}

// ---------------------------------------------------------------------------
// Pipeline cache (runtime MSL compile with MTLMathModeSafe, ARC-safe cleanup)
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_VAL_CURVES,
    K_VAL_PATCHES,
    K_SUMMARY,
    K_CURVE_EVAL,
    K_SURF_EVAL,
    K_TESS_MEASURE,
    K_TESS_SCAN_BLK,
    K_TESS_SCAN_TOP,
    K_TESS_SCAN_ADD,
    K_TESS_EMIT_V,
    K_TESS_EMIT_T,
    K_CP_PRECOMPUTE,
    K_CP_SOLVE,
    K_RAY_PRECOMPUTE,
    K_RAY_BUILD_BVH,
    K_RAY_TRACE,
    K_VAL_CSG_OPS,
    K_CSG_SDF_EVAL,
    K_MC_COUNT,
    K_MC_SCAN_BLK,
    K_MC_SCAN_TOP,
    K_MC_SCAN_ADD,
    K_MC_EMIT,
    K_CURVE_EVAL_P3,
    K_CURVE_EVAL_P5,
    K_SURF_EVAL_P3,
    K_TESS_EMIT_V_P3,
    K_CP_SOLVE_P3,
    K_RAY_TRACE_P3,
    K_CSG_SDF_DEEP,
    K_MC_EMIT_DEEP,
    K_COUNT
};

static const char *const k_cad_names[K_COUNT] = {
    "cad_zero_u32",       "cad_val_curves",      "cad_val_patches",
    "cad_summary",        "cad_curve_eval",      "cad_surf_eval",
    "cad_tess_measure",   "cad_tess_scan_blk",   "cad_tess_scan_top",
    "cad_tess_scan_add",  "cad_tess_emit_verts", "cad_tess_emit_tris",
    "cad_cp_precompute",  "cad_cp_solve",        "cad_ray_precompute",
    "cad_ray_build_bvh",  "cad_ray_trace",       "cad_val_csg_ops",
    "cad_csg_sdf_eval",   "cad_mc_count_blocks", "cad_mc_scan_blk",
    "cad_mc_scan_top",    "cad_mc_scan_add",     "cad_mc_emit",
    "cad_curve_eval",     "cad_curve_eval",      "cad_surf_eval",
    "cad_tess_emit_verts","cad_cp_solve",        "cad_ray_trace",
    "cad_csg_sdf_eval",   "cad_mc_emit"};

static const uint32_t k_cad_fast_val[K_COUNT] = {
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u,
    3u, 5u, 3u, 3u, 3u, 3u, 0u, 0u};

static const int k_cad_need_simd32[K_COUNT] = {
    0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0,
    1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0,
    0, 0, 0, 1, 0, 0, 0, 0};

typedef struct cad_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
    id<MTLBuffer> mc_cnt_buf;
    id<MTLBuffer> mc_tbl_buf;
} cad_gpu_cache;

static pthread_mutex_t g_cad_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static cad_gpu_cache *g_cad_caches[8];
static size_t g_cad_cache_count = 0u;

static void free_cad_cache(cad_gpu_cache *c)
{
    if (c == NULL) return;
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
    c->mc_cnt_buf = nil;
    c->mc_tbl_buf = nil;
    c->lib = nil;
    c->dev = nil;
    free(c);
}

static __attribute__((destructor)) void gpu_cad_cache_cleanup(void)
{
    pthread_mutex_lock(&g_cad_cache_lock);
    for (size_t i = 0u; i < g_cad_cache_count; i++) {
        free_cad_cache(g_cad_caches[i]);
        g_cad_caches[i] = NULL;
    }
    g_cad_cache_count = 0u;
    pthread_mutex_unlock(&g_cad_cache_lock);
}

static cad_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                         size_t msz)
{
    pthread_mutex_lock(&g_cad_cache_lock);
    for (size_t i = 0u; i < g_cad_cache_count; i++) {
        if (g_cad_caches[i] != NULL && g_cad_caches[i]->dev == dev) {
            cad_gpu_cache *hit = g_cad_caches[i];
            pthread_mutex_unlock(&g_cad_cache_lock);
            return hit;
        }
    }
    if (g_cad_cache_count >= 8u) {
        set_msg(msg, msz, "too many Metal devices for cad shader cache");
        pthread_mutex_unlock(&g_cad_cache_lock);
        return NULL;
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSString *src = [NSString stringWithFormat:@"%@%@%@", cad_msl_part1(),
                                               cad_msl_part2(),
                                               cad_msl_part3()];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        pthread_mutex_unlock(&g_cad_cache_lock);
        return NULL;
    }
    cad_gpu_cache *c = (cad_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msz, "out of memory for cad shader cache");
        pthread_mutex_unlock(&g_cad_cache_lock);
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;
    for (int i = 0; i < K_COUNT; i++) {
        MTLFunctionConstantValues *fcv = [[MTLFunctionConstantValues alloc] init];
        const uint32_t fv = k_cad_fast_val[i];
        [fcv setConstantValue:&fv type:MTLDataTypeUInt atIndex:0];
        id<MTLFunction> fn = [lib newFunctionWithName:@(k_cad_names[i])
                                       constantValues:fcv
                                                error:&err];
        id<MTLComputePipelineState> pso = nil;
        if (fn != nil) {
            pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        }
        if (pso == nil) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "pipeline %s unavailable", k_cad_names[i]);
            }
            free_cad_cache(c);
            pthread_mutex_unlock(&g_cad_cache_lock);
            return NULL;
        }
        if (k_cad_need_simd32[i] && pso.threadExecutionWidth != 32u) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "pipeline %s requires 32-wide simdgroups",
                         k_cad_names[i]);
            }
            free_cad_cache(c);
            pthread_mutex_unlock(&g_cad_cache_lock);
            return NULL;
        }
        c->pso[i] = pso;
    }
    c->mc_cnt_buf = [dev newBufferWithBytes:bm_cad_mc_tri_count_table()
                                     length:256u
                                    options:MTLResourceStorageModeShared];
    c->mc_tbl_buf = [dev newBufferWithBytes:bm_cad_mc_tri_table()
                                     length:256u * 15u
                                    options:MTLResourceStorageModeShared];
    if (c->mc_cnt_buf == nil || c->mc_tbl_buf == nil) {
        set_msg(msg, msz, "failed to allocate MC lookup tables");
        free_cad_cache(c);
        pthread_mutex_unlock(&g_cad_cache_lock);
        return NULL;
    }
    g_cad_caches[g_cad_cache_count++] = c;
    pthread_mutex_unlock(&g_cad_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Per-slot MTLSharedEvent scratch pool (zero addCompletedHandler)
// ---------------------------------------------------------------------------

enum {
    SC_P_0 = 0,
    SC_P_1,
    SC_P_2,
    SC_P_3,
    SC_P_4,
    SC_P_5,
    SC_P_6,
    SC_P_7,
    SC_P_8,
    SC_P_9,
    SC_P_10,
    SC_P_11,
    SC_P_CNT
};

enum {
    SC_S_STATUS = 0,
    SC_S_SUMMARY,
    SC_S_AUX,
    SC_S_DUMMY,
    SC_S_CNT
};

@interface BmCadScratch : NSObject {
@public
    id<MTLBuffer> _priv[SC_P_CNT];
    id<MTLBuffer> _sh[SC_S_CNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmCadScratch
@end

static inline int scratch_add(uint64_t *tot, uint64_t bytes)
{
    if (bytes < 64ull) bytes = 64ull;
    if (bytes > (uint64_t)UINT32_MAX || *tot > CAD_MAX_SCRATCH_TOTAL - bytes) {
        return 0;
    }
    *tot += bytes;
    return 1;
}

static id<MTLBuffer> ensure_priv(BmCadScratch *sc, id<MTLDevice> dev, int idx,
                                 uint64_t bytes)
{
    if (bytes < 64ull) bytes = 64ull;
    if (bytes > (uint64_t)UINT32_MAX) return nil;
    if (sc->_priv[idx] != nil && sc->_priv[idx].length >= bytes) {
        return sc->_priv[idx];
    }
    sc->_priv[idx] = nil;
    sc->_priv[idx] = [dev newBufferWithLength:(NSUInteger)bytes
                                      options:MTLResourceStorageModePrivate];
    return sc->_priv[idx];
}

static id<MTLBuffer> ensure_sh(BmCadScratch *sc, id<MTLDevice> dev, int idx,
                               uint64_t bytes)
{
    if (bytes < 64ull) bytes = 64ull;
    if (bytes > (uint64_t)UINT32_MAX) return nil;
    if (sc->_sh[idx] != nil && sc->_sh[idx].length >= bytes) {
        return sc->_sh[idx];
    }
    sc->_sh[idx] = nil;
    sc->_sh[idx] = [dev newBufferWithLength:(NSUInteger)bytes
                                    options:MTLResourceStorageModeShared];
    return sc->_sh[idx];
}

@interface BmCadScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmCadScratch *> *_slots;
}
- (BmCadScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmCadScratch *)sc;
@end

@implementation BmCadScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] initWithCapacity:16u];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmCadScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmCadScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmCadScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmCadScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0ull;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmCadScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 16u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle & warm-clock EMA HETERO calibration tracker
// ---------------------------------------------------------------------------

typedef struct cad_hetero_tr {
    uint64_t key;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_oh_ns;
    double cpu_alone_ns;
    double split_wall_ns;
    uint32_t calls;
    uint32_t probe_shift;
    uint32_t next_probe_call;
    int cpu_only;
} cad_hetero_tr;

struct bm_gpu_cad {
    bm_cad_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    cad_gpu_cache *cache;
    BmCadScratch *sync_sc;
    BmCadScratchPool *enc_pool;
    float user_split_frac;
    cad_hetero_tr hetero[CAD_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_cad_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static cad_gpu_cache *lazy_cache_build(bm_gpu_cad *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    cad_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_cad_build_lock);
    if (c->cache == NULL) {
        cad_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    cad_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_cad_build_lock);
    return out;
}

static cad_gpu_cache *lazy_cache_get(const bm_gpu_cad *ctx_in)
{
    return lazy_cache_build((bm_gpu_cad *)ctx_in, NULL, 0u);
}

static uint64_t choose_gpu_items(uint64_t items, double frac, uint64_t step)
{
    if (step == 0ull || items <= step || frac <= 0.0) return 0ull;
    const uint64_t max_g = ((items - 1ull) / step) * step;
    if (max_g < step) return 0ull;
    uint64_t g = (uint64_t)floor(frac * (double)items / (double)step + 0.5) * step;
    if (g < step) g = step;
    if (g > max_g) g = max_g;
    return g;
}

static void hetero_reset_if_key(cad_hetero_tr *tr, uint64_t key)
{
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = CAD_HETERO_INIT_FRAC;
    }
}

static int hetero_want_cal_wait(bm_gpu_cad *ctx, uint32_t op, uint64_t key)
{
    if (ctx->user_split_frac > 0.0f) return 0;
    cad_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    if (tr->calls < CAD_HETERO_CAL_CALLS) return 1;
    if ((tr->calls & (CAD_HETERO_RECAL_CALLS - 1u)) == 0u) return 1;
    return 0;
}

static int hetero_alone_probe_due(bm_gpu_cad *ctx, uint32_t op, uint64_t key)
{
    if (ctx->user_split_frac > 0.0f) return 0;
    cad_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    if (tr->calls < CAD_HETERO_CAL_CALLS) return 0;
    if ((tr->calls & (CAD_HETERO_RECAL_CALLS - 1u)) == 32u) {
        if (tr->cpu_alone_ns <= 0.0 ||
            tr->split_wall_ns > tr->cpu_alone_ns * CAD_HETERO_CLEAR_WIN) {
            return 1;
        }
    }
    return 0;
}

static double hetero_choose_frac(bm_gpu_cad *ctx, uint32_t op, uint64_t key)
{
    if (ctx->user_split_frac > 0.0f) return (double)ctx->user_split_frac;
    cad_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    if (tr->cpu_only) {
        if (tr->calls >= tr->next_probe_call) {
            return tr->gpu_frac > CAD_HETERO_MIN_FRAC ? tr->gpu_frac
                                                      : CAD_HETERO_INIT_FRAC;
        }
        return 0.0;
    }
    return tr->gpu_frac;
}

static void hetero_record_cpu_only(bm_gpu_cad *ctx, uint32_t op, uint64_t key,
                                   double work, uint64_t cpu_ns)
{
    if (ctx->user_split_frac > 0.0f) return;
    cad_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    const double t = (double)(cpu_ns > 0ull ? cpu_ns : 1ull);
    tr->cpu_alone_ns =
        tr->cpu_alone_ns <= 0.0 ? t : (0.5 * tr->cpu_alone_ns + 0.5 * t);
    tr->cpu_rate = work / tr->cpu_alone_ns;
    tr->calls++;
}

static void hetero_record_split(bm_gpu_cad *ctx, uint32_t op, uint64_t key,
                                double work, uint64_t split, uint64_t items,
                                uint64_t gpu_ns, uint64_t cpu_ns,
                                uint64_t wall_ns, int has_gpu_ts)
{
    if (ctx->user_split_frac > 0.0f) return;
    cad_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    const double f_used = (double)split / (double)items;
    const double w_g = work * f_used;
    const double w_c = work * (1.0 - f_used);
    const double c_t = (double)(cpu_ns > 0ull ? cpu_ns : 1ull);
    const double w_t = (double)(wall_ns > 0ull ? wall_ns : 1ull);
    const double cr_new = w_c / c_t;
    tr->cpu_rate =
        tr->cpu_rate <= 0.0
            ? cr_new
            : ((cr_new > tr->cpu_rate * CAD_HETERO_SNAP_RATIO ||
                tr->cpu_rate > cr_new * CAD_HETERO_SNAP_RATIO)
                   ? cr_new
                   : (1.0 - CAD_HETERO_RATE_WEIGHT) * tr->cpu_rate +
                         CAD_HETERO_RATE_WEIGHT * cr_new);
    tr->split_wall_ns =
        tr->split_wall_ns <= 0.0 ? w_t : (0.5 * tr->split_wall_ns + 0.5 * w_t);

    if (has_gpu_ts && gpu_ns > 0ull) {
        const double gr_new = w_g / (double)gpu_ns;
        tr->gpu_rate =
            tr->gpu_rate <= 0.0
                ? gr_new
                : ((gr_new > tr->gpu_rate * CAD_HETERO_SNAP_RATIO ||
                    tr->gpu_rate > gr_new * CAD_HETERO_SNAP_RATIO)
                       ? gr_new
                       : (1.0 - CAD_HETERO_RATE_WEIGHT) * tr->gpu_rate +
                             CAD_HETERO_RATE_WEIGHT * gr_new);
        if (w_t > c_t + 5e4 && w_t > (double)gpu_ns) {
            double oh = w_t - (double)gpu_ns;
            if (oh > (double)CAD_HETERO_OH_CAP_NS) oh = (double)CAD_HETERO_OH_CAP_NS;
            tr->gpu_oh_ns =
                tr->gpu_oh_ns <= 0.0 ? oh : (0.5 * tr->gpu_oh_ns + 0.5 * oh);
        }
    }

    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        const double num = work / tr->cpu_rate - tr->gpu_oh_ns;
        const double den = work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double nf = den > 0.0 ? num / den : CAD_HETERO_INIT_FRAC;
        if (nf < CAD_HETERO_MIN_FRAC) {
            tr->cpu_only = 1;
            if (tr->probe_shift < CAD_HETERO_PROBE_SHIFT_MAX) tr->probe_shift++;
            tr->next_probe_call =
                tr->calls + (CAD_HETERO_RECAL_CALLS << tr->probe_shift);
        } else {
            if (nf > CAD_HETERO_MAX_FRAC) nf = CAD_HETERO_MAX_FRAC;
            if (fabs(nf - tr->gpu_frac) > CAD_HETERO_HYSTERESIS) {
                tr->gpu_frac = nf;
            }
            if (tr->cpu_alone_ns > 0.0 &&
                w_t > tr->cpu_alone_ns * CAD_HETERO_WALL_CREEP) {
                tr->cpu_only = 1;
                if (tr->probe_shift < CAD_HETERO_PROBE_SHIFT_MAX) tr->probe_shift++;
                tr->next_probe_call =
                    tr->calls + (CAD_HETERO_RECAL_CALLS << tr->probe_shift);
            } else {
                tr->cpu_only = 0;
                tr->probe_shift = 0u;
            }
        }
    }
    tr->calls++;
}

bm_status bm_gpu_cad_create(void *device, void *queue, bm_cad_mode mode,
                            bm_gpu_cad **out, char *message,
                            size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_cad_create");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size, "command queue device mismatch");
            return BM_ERR_ARG;
        }
        if (dev == nil) {
            dev = q != nil ? q.device : MTLCreateSystemDefaultDevice();
        }
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "Metal refused a command queue");
            return BM_ERR_METAL;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmCadScratch *sc = [[BmCadScratch alloc] init];
        BmCadScratchPool *pool = [[BmCadScratchPool alloc] init];
        if (ev == nil || sc == nil || pool == nil) {
            set_msg(message, message_size, "failed to allocate Metal scratch");
            return BM_ERR_METAL;
        }
        sc.doneEvent = [dev newSharedEvent];
        if (sc.doneEvent == nil) {
            set_msg(message, message_size, "failed to allocate scratch event");
            return BM_ERR_METAL;
        }
        bm_gpu_cad *ctx = (bm_gpu_cad *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        ctx->mode = mode;
        ctx->dev = dev;
        ctx->queue = q;
        ctx->event = ev;
        ctx->sync_sc = sc;
        ctx->enc_pool = pool;
        pthread_mutex_init(&ctx->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_CAD_CPU && mode != BM_CAD_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_cad_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_cad_free(bm_gpu_cad *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->enc_pool = nil;
        ctx->sync_sc = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_cad_set_split(bm_gpu_cad *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) memset(ctx->hetero, 0, sizeof ctx->hetero);
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

static bm_status wait_event_spin(bm_gpu_cad *ctx, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + CAD_SPIN_TIMEOUT_NS;
    while (ctx->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_cad *ctx, id<MTLCommandBuffer> cb,
                                        int need_ts, double *gpu_ns_out)
{
    if (need_ts) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
        if (gpu_ns_out != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
            *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
        return BM_OK;
    }
    const uint64_t sig = ++ctx->signal;
    [cb encodeSignalEvent:ctx->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(ctx, sig);
    if (st != BM_OK) {
        [cb waitUntilCompleted];
        return BM_ERR_GPU;
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc, cad_gpu_cache *c,
                         id<MTLBuffer> buf, uint32_t n)
{
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:buf offset:0u atIndex:0];
    [enc setBytes:&n length:sizeof n atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(n, CAD_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];
}

static void enc_summary(id<MTLComputeCommandEncoder> enc, cad_gpu_cache *c,
                        id<MTLBuffer> dummy, id<MTLBuffer> v4, size_t v4_off,
                        id<MTLBuffer> hits, size_t hits_off,
                        id<MTLBuffer> counts, size_t counts_off,
                        id<MTLBuffer> aux_cnt, id<MTLBuffer> st_buf,
                        id<MTLBuffer> sum_out, size_t sum_off, cad_sum_p sp)
{
    [enc setComputePipelineState:c->pso[K_SUMMARY]];
    [enc setBuffer:(v4 != nil ? v4 : dummy) offset:(v4 != nil ? v4_off : 0u) atIndex:0];
    [enc setBuffer:(hits != nil ? hits : dummy) offset:(hits != nil ? hits_off : 0u) atIndex:1];
    [enc setBuffer:(counts != nil ? counts : dummy) offset:(counts != nil ? counts_off : 0u) atIndex:2];
    [enc setBuffer:(aux_cnt != nil ? aux_cnt : dummy) offset:0u atIndex:3];
    [enc setBuffer:st_buf offset:0u atIndex:4];
    [enc setBuffer:sum_out offset:sum_off atIndex:5];
    [enc setBytes:&sp length:sizeof sp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// Pillar 1: Curve Eval GPU / _encode / HETERO
// ---------------------------------------------------------------------------

static void curve_encode_core(
    id<MTLComputeCommandEncoder> enc, cad_gpu_cache *c, id<MTLBuffer> st_buf,
    id<MTLBuffer> dummy, const bm_cad_curve_desc *desc, uint32_t count,
    int do_val, id<MTLBuffer> ctrl_buf, size_t ctrl_off,
    id<MTLBuffer> knots_buf, size_t knots_off, id<MTLBuffer> u_buf,
    size_t u_off, id<MTLBuffer> cid_buf, size_t cid_off,
    id<MTLBuffer> pos_buf, size_t pos_off, id<MTLBuffer> d1_buf, size_t d1_off,
    id<MTLBuffer> d2_buf, size_t d2_off, id<MTLBuffer> tan_buf, size_t tan_off,
    id<MTLBuffer> kap_buf, size_t kap_off, id<MTLBuffer> tau_buf,
    size_t tau_off, id<MTLBuffer> sum_buf, size_t sum_off)
{
    enc_zero_u32(enc, c, st_buf, 1u);
    const uint32_t k_max =
        tau_buf != nil ? 3u
        : (d2_buf != nil || kap_buf != nil) ? 2u
        : (d1_buf != nil || tan_buf != nil) ? 1u
                                            : 0u;
    uint32_t mask = 0u;
    if (cid_buf != nil) mask |= 1u;
    if (d1_buf != nil) mask |= 2u;
    if (d2_buf != nil) mask |= 4u;
    if (tan_buf != nil) mask |= 8u;
    if (kap_buf != nil) mask |= 16u;
    if (tau_buf != nil) mask |= 32u;
    cad_curve_p p = {desc->n_curves, desc->n_ctrl, desc->degree, count,
                     desc->n_eval,   desc->flags,  k_max,        mask};

    if (do_val) {
        const uint32_t tot_cp = desc->n_curves * desc->n_ctrl;
        const uint32_t nk_sets =
            (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1u : desc->n_curves;
        const uint32_t tot_k = nk_sets * (desc->n_ctrl + desc->degree + 1u);
        const uint32_t vn = tot_cp > tot_k ? tot_cp : tot_k;
        [enc setComputePipelineState:c->pso[K_VAL_CURVES]];
        [enc setBuffer:ctrl_buf offset:ctrl_off atIndex:0];
        [enc setBuffer:knots_buf offset:knots_off atIndex:1];
        [enc setBuffer:st_buf offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(vn, CAD_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];
    }

    const int cpso = (desc->degree == 3u) ? K_CURVE_EVAL_P3
                   : (desc->degree == 5u) ? K_CURVE_EVAL_P5
                                          : K_CURVE_EVAL;
    [enc setComputePipelineState:c->pso[cpso]];
    [enc setBuffer:ctrl_buf offset:ctrl_off atIndex:0];
    [enc setBuffer:knots_buf offset:knots_off atIndex:1];
    [enc setBuffer:u_buf offset:u_off atIndex:2];
    [enc setBuffer:(cid_buf != nil ? cid_buf : dummy)
            offset:(cid_buf != nil ? cid_off : 0u)
           atIndex:3];
    [enc setBuffer:pos_buf offset:pos_off atIndex:4];
    [enc setBuffer:(d1_buf != nil ? d1_buf : dummy)
            offset:(d1_buf != nil ? d1_off : 0u)
           atIndex:5];
    [enc setBuffer:(d2_buf != nil ? d2_buf : dummy)
            offset:(d2_buf != nil ? d2_off : 0u)
           atIndex:6];
    [enc setBuffer:(tan_buf != nil ? tan_buf : dummy)
            offset:(tan_buf != nil ? tan_off : 0u)
           atIndex:7];
    [enc setBuffer:(kap_buf != nil ? kap_buf : dummy)
            offset:(kap_buf != nil ? kap_off : 0u)
           atIndex:8];
    [enc setBuffer:(tau_buf != nil ? tau_buf : dummy)
            offset:(tau_buf != nil ? tau_off : 0u)
           atIndex:9];
    [enc setBuffer:st_buf offset:0u atIndex:10];
    [enc setBytes:&p length:sizeof p atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(count, CAD_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];

    if (sum_buf != nil) {
        cad_sum_p sp = {count, 0u, 0u, 0u};
        enc_summary(enc, c, dummy, pos_buf, pos_off, nil, 0u, nil, 0u, dummy,
                    st_buf, sum_buf, sum_off, sp);
    }
}

bm_status bm_gpu_cad_curve_eval_f32_encode(
    bm_gpu_cad *ctx, void *cb_ptr, const bm_cad_curve_desc *desc,
    void *ctrl_ptr, size_t ctrl_off, void *knots_ptr, size_t knots_off,
    void *u_ptr, size_t u_off, void *cid_ptr, size_t cid_off, void *pos_ptr,
    size_t pos_off, void *d1_ptr, size_t d1_off, void *d2_ptr, size_t d2_off,
    void *tan_ptr, size_t tan_off, void *kap_ptr, size_t kap_off, void *tau_ptr,
    size_t tau_off, void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || ctrl_ptr == NULL ||
        knots_ptr == NULL || u_ptr == NULL || pos_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_curve_desc_check(desc);
    if (st != BM_OK) return st;
    if (cid_ptr == NULL && desc->n_curves > 1u &&
        (desc->n_eval % desc->n_curves) != 0u) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> ctrl_buf = (__bridge id<MTLBuffer>)ctrl_ptr;
        id<MTLBuffer> knots_buf = (__bridge id<MTLBuffer>)knots_ptr;
        id<MTLBuffer> u_buf = (__bridge id<MTLBuffer>)u_ptr;
        id<MTLBuffer> cid_buf = (__bridge id<MTLBuffer>)cid_ptr;
        id<MTLBuffer> pos_buf = (__bridge id<MTLBuffer>)pos_ptr;
        id<MTLBuffer> d1_buf = (__bridge id<MTLBuffer>)d1_ptr;
        id<MTLBuffer> d2_buf = (__bridge id<MTLBuffer>)d2_ptr;
        id<MTLBuffer> tan_buf = (__bridge id<MTLBuffer>)tan_ptr;
        id<MTLBuffer> kap_buf = (__bridge id<MTLBuffer>)kap_ptr;
        id<MTLBuffer> tau_buf = (__bridge id<MTLBuffer>)tau_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t ne = desc->n_eval;
        const uint64_t nk_sets =
            (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1ull : desc->n_curves;
        const uint64_t cb_b = (uint64_t)desc->n_curves * desc->n_ctrl * 16ull;
        const uint64_t kb_b = nk_sets * (desc->n_ctrl + desc->degree + 1u) * 4ull;
        if (!check_range(ctrl_buf, ctx->dev, ctrl_off, cb_b) ||
            !check_range(knots_buf, ctx->dev, knots_off, kb_b) ||
            !check_range(u_buf, ctx->dev, u_off, ne * 4ull) ||
            (cid_buf != nil && !check_range(cid_buf, ctx->dev, cid_off, ne * 4ull)) ||
            !check_range(pos_buf, ctx->dev, pos_off, ne * 16ull) ||
            (d1_buf != nil && !check_range(d1_buf, ctx->dev, d1_off, ne * 16ull)) ||
            (d2_buf != nil && !check_range(d2_buf, ctx->dev, d2_off, ne * 16ull)) ||
            (tan_buf != nil && !check_range(tan_buf, ctx->dev, tan_off, ne * 16ull)) ||
            (kap_buf != nil && !check_range(kap_buf, ctx->dev, kap_off, ne * 4ull)) ||
            (tau_buf != nil && !check_range(tau_buf, ctx->dev, tau_off, ne * 4ull)) ||
            (sum_buf != nil && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const cad_mtl_range outs[7] = {
            {pos_buf, pos_off, ne * 16ull},
            {d1_buf, d1_off, d1_buf ? ne * 16ull : 0ull},
            {d2_buf, d2_off, d2_buf ? ne * 16ull : 0ull},
            {tan_buf, tan_off, tan_buf ? ne * 16ull : 0ull},
            {kap_buf, kap_off, kap_buf ? ne * 4ull : 0ull},
            {tau_buf, tau_off, tau_buf ? ne * 4ull : 0ull},
            {sum_buf, sum_off, sum_buf ? 16ull : 0ull}};
        const cad_mtl_range ins[4] = {
            {ctrl_buf, ctrl_off, cb_b},
            {knots_buf, knots_off, kb_b},
            {u_buf, u_off, ne * 4ull},
            {cid_buf, cid_off, cid_buf ? ne * 4ull : 0ull}};
        if (check_mtl_overlaps(outs, 7u, ins, 4u)) return BM_ERR_ARG;

        BmCadScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        id<MTLBuffer> st_buf = ensure_sh(sc, ctx->dev, SC_S_STATUS, 64ull);
        id<MTLBuffer> dummy = ensure_sh(sc, ctx->dev, SC_S_DUMMY, 64ull);
        if (st_buf == nil || dummy == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        curve_encode_core(enc, lazy_cache_get(ctx), st_buf, dummy, desc, desc->n_eval, 1,
                          ctrl_buf, ctrl_off, knots_buf, knots_off, u_buf,
                          u_off, cid_buf, cid_off, pos_buf, pos_off, d1_buf,
                          d1_off, d2_buf, d2_off, tan_buf, tan_off, kap_buf,
                          kap_off, tau_buf, tau_off, sum_buf, sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_cad_curve_eval_f32(bm_gpu_cad *ctx,
                                    const bm_cad_curve_desc *desc,
                                    void *ctrl_ptr, void *knots_ptr,
                                    void *u_ptr, void *cid_ptr, void *pos_ptr,
                                    void *d1_ptr, void *d2_ptr, void *tan_ptr,
                                    void *kap_ptr, void *tau_ptr,
                                    const bm_cad_params *params,
                                    bm_cad_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || ctrl_ptr == NULL || knots_ptr == NULL ||
        u_ptr == NULL || pos_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_params_check(params);
    if (st != BM_OK) return st;
    st = bm_cad_curve_desc_check(desc);
    if (st != BM_OK) return st;
    if (cid_ptr == NULL && desc->n_curves > 1u &&
        (desc->n_eval % desc->n_curves) != 0u) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> ctrl_buf = (__bridge id<MTLBuffer>)ctrl_ptr;
        id<MTLBuffer> knots_buf = (__bridge id<MTLBuffer>)knots_ptr;
        id<MTLBuffer> u_buf = (__bridge id<MTLBuffer>)u_ptr;
        id<MTLBuffer> cid_buf = (__bridge id<MTLBuffer>)cid_ptr;
        id<MTLBuffer> pos_buf = (__bridge id<MTLBuffer>)pos_ptr;
        id<MTLBuffer> d1_buf = (__bridge id<MTLBuffer>)d1_ptr;
        id<MTLBuffer> d2_buf = (__bridge id<MTLBuffer>)d2_ptr;
        id<MTLBuffer> tan_buf = (__bridge id<MTLBuffer>)tan_ptr;
        id<MTLBuffer> kap_buf = (__bridge id<MTLBuffer>)kap_ptr;
        id<MTLBuffer> tau_buf = (__bridge id<MTLBuffer>)tau_ptr;

        const uint64_t ne = desc->n_eval;
        const uint64_t nk_sets =
            (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1ull : desc->n_curves;
        const uint64_t cb_b = (uint64_t)desc->n_curves * desc->n_ctrl * 16ull;
        const uint64_t kb_b = nk_sets * (desc->n_ctrl + desc->degree + 1u) * 4ull;
        if (!check_range(ctrl_buf, ctx->dev, 0u, cb_b) ||
            !check_range(knots_buf, ctx->dev, 0u, kb_b) ||
            !check_range(u_buf, ctx->dev, 0u, ne * 4ull) ||
            (cid_buf != nil && !check_range(cid_buf, ctx->dev, 0u, ne * 4ull)) ||
            !check_range(pos_buf, ctx->dev, 0u, ne * 16ull) ||
            (d1_buf != nil && !check_range(d1_buf, ctx->dev, 0u, ne * 16ull)) ||
            (d2_buf != nil && !check_range(d2_buf, ctx->dev, 0u, ne * 16ull)) ||
            (tan_buf != nil && !check_range(tan_buf, ctx->dev, 0u, ne * 16ull)) ||
            (kap_buf != nil && !check_range(kap_buf, ctx->dev, 0u, ne * 4ull)) ||
            (tau_buf != nil && !check_range(tau_buf, ctx->dev, 0u, ne * 4ull))) {
            return BM_ERR_ARG;
        }
        const cad_mtl_range outs[6] = {
            {pos_buf, 0u, ne * 16ull},
            {d1_buf, 0u, d1_buf ? ne * 16ull : 0ull},
            {d2_buf, 0u, d2_buf ? ne * 16ull : 0ull},
            {tan_buf, 0u, tan_buf ? ne * 16ull : 0ull},
            {kap_buf, 0u, kap_buf ? ne * 4ull : 0ull},
            {tau_buf, 0u, tau_buf ? ne * 4ull : 0ull}};
        const cad_mtl_range ins[4] = {
            {ctrl_buf, 0u, cb_b},
            {knots_buf, 0u, kb_b},
            {u_buf, 0u, ne * 4ull},
            {cid_buf, 0u, cid_buf ? ne * 4ull : 0ull}};
        if (check_mtl_overlaps(outs, 6u, ins, 4u)) return BM_ERR_ARG;

        const int has_priv =
            is_private_buf(ctrl_buf) || is_private_buf(knots_buf) ||
            is_private_buf(u_buf) || is_private_buf(cid_buf) ||
            is_private_buf(pos_buf) || is_private_buf(d1_buf) ||
            is_private_buf(d2_buf) || is_private_buf(tan_buf) ||
            is_private_buf(kap_buf) || is_private_buf(tau_buf);
        if (has_priv &&
            (ctx->mode == BM_CAD_CPU || ctx->mode == BM_CAD_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t work = ne * ((uint64_t)desc->degree + 1ull) * 16ull;
        const uint32_t nt = resolve_threads(params, work);
        bm_cad_mode eff = ctx->mode;
        if (eff == BM_CAD_AUTO) {
            eff = (!has_priv && work < 400000ull) ? BM_CAD_CPU : BM_CAD_GPU;
        }
        const uint64_t step = 32ull; // 128B aligned across float & float4 outputs
        if (eff == BM_CAD_HETERO && ne <= step) {
            eff = work < 400000ull ? BM_CAD_CPU : BM_CAD_GPU;
        }

        if (eff == BM_CAD_CPU) {
            return bm_cpu_cad_curve_eval_f32(
                desc, (const float *)ctrl_buf.contents,
                (const float *)knots_buf.contents, (const float *)u_buf.contents,
                cid_buf ? (const uint32_t *)cid_buf.contents : NULL,
                (float *)pos_buf.contents,
                d1_buf ? (float *)d1_buf.contents : NULL,
                d2_buf ? (float *)d2_buf.contents : NULL,
                tan_buf ? (float *)tan_buf.contents : NULL,
                kap_buf ? (float *)kap_buf.contents : NULL,
                tau_buf ? (float *)tau_buf.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_CAD_HETERO) {
            const float *ctrl_p = (const float *)ctrl_buf.contents;
            const float *knots_p = (const float *)knots_buf.contents;
            const float *u_p = (const float *)u_buf.contents;
            st = bm_cad_validate_curves(desc, ctrl_p, knots_p);
            if (st != BM_OK) {
                if (st != BM_ERR_NONFINITE) {
                    for (uint32_t k = 0u; k < desc->n_eval; k++) {
                        if (!isfinite(u_p[k])) { st = BM_ERR_NONFINITE; break; }
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t key =
                mix_key(CAD_OP_CURVE,
                        ((uint64_t)desc->n_curves << 32) | desc->degree, ne,
                        ((uint64_t)nt << 1) | (info != NULL ? 1ull : 0ull));
            const int cal_wait = hetero_want_cal_wait(ctx, CAD_OP_CURVE, key);
            const double frac = hetero_choose_frac(ctx, CAD_OP_CURVE, key);
            uint64_t split = choose_gpu_items(ne, frac, step);
            if (split != 0ull &&
                hetero_alone_probe_due(ctx, CAD_OP_CURVE, key)) {
                split = 0ull;
            }
            if (split == 0ull) {
                const uint64_t ct0 = bm_cpu_now_ns();
                st = bm_cpu_cad_curve_eval_f32(
                    desc, ctrl_p, knots_p, u_p,
                    cid_buf ? (const uint32_t *)cid_buf.contents : NULL,
                    (float *)pos_buf.contents,
                    d1_buf ? (float *)d1_buf.contents : NULL,
                    d2_buf ? (float *)d2_buf.contents : NULL,
                    tan_buf ? (float *)tan_buf.contents : NULL,
                    kap_buf ? (float *)kap_buf.contents : NULL,
                    tau_buf ? (float *)tau_buf.contents : NULL, params, info);
                const uint64_t ct1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, CAD_OP_CURVE, key, (double)work,
                                           ct1 - ct0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            id<MTLBuffer> st_buf =
                ensure_sh(ctx->sync_sc, ctx->dev, SC_S_STATUS, 64ull);
            id<MTLBuffer> dummy =
                ensure_sh(ctx->sync_sc, ctx->dev, SC_S_DUMMY, 64ull);
            id<MTLCommandBuffer> cb =
                (st_buf != nil && dummy != nil) ? [ctx->queue commandBuffer] : nil;
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            curve_encode_core(enc, lazy_cache_get(ctx), st_buf, dummy, desc,
                              (uint32_t)split, 0, ctrl_buf, 0u, knots_buf, 0u,
                              u_buf, 0u, cid_buf, 0u, pos_buf, 0u, d1_buf, 0u,
                              d2_buf, 0u, tan_buf, 0u, kap_buf, 0u, tau_buf, 0u,
                              nil, 0u);
            [enc endEncoding];

            const uint64_t tw0 = bm_cpu_now_ns();
            const int need_ts = cal_wait || (info != NULL);
            const uint64_t sig = need_ts ? 0ull : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];

            const uint64_t ct0 = bm_cpu_now_ns();
            bm_status cst = bm_cad_cpu_curve_eval_range(
                desc, ctrl_p, knots_p, u_p,
                cid_buf ? (const uint32_t *)cid_buf.contents : NULL,
                (uint32_t)split, desc->n_eval, (float *)pos_buf.contents,
                d1_buf ? (float *)d1_buf.contents : NULL,
                d2_buf ? (float *)d2_buf.contents : NULL,
                tan_buf ? (float *)tan_buf.contents : NULL,
                kap_buf ? (float *)kap_buf.contents : NULL,
                tau_buf ? (float *)tau_buf.contents : NULL, nt);
            const uint64_t cpu_ns = bm_cpu_now_ns() - ct0;

            double gns = 0.0;
            bm_status gst = BM_OK;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                    gns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                }
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst != BM_OK) [cb waitUntilCompleted];
                else if (cb.status == MTLCommandBufferStatusError) gst = BM_ERR_GPU;
            }
            if (gst == BM_OK) {
                gst = flags_status(((const uint32_t *)st_buf.contents)[0]);
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            st = merge_err(gst, cst);
            if (st == BM_OK) {
                hetero_record_split(ctx, CAD_OP_CURVE, key, (double)work, split,
                                    ne, (uint64_t)gns, cpu_ns, wall_ns, need_ts);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st != BM_OK) return st;
            if (info != NULL) {
                info->gpu_items = split;
                info->cpu_items = ne - split;
                info->gpu_ns = gns;
                host_vec4_stats((const float *)pos_buf.contents, desc->n_eval,
                                &info->output_rms, &info->output_peak);
            }
            return BM_OK;
        }

        // Pure GPU path
        id<MTLBuffer> st_buf =
            ensure_sh(ctx->sync_sc, ctx->dev, SC_S_STATUS, 64ull);
        id<MTLBuffer> dummy =
            ensure_sh(ctx->sync_sc, ctx->dev, SC_S_DUMMY, 64ull);
        id<MTLBuffer> sum_sc =
            info != NULL ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull)
                         : nil;
        id<MTLCommandBuffer> cb =
            (st_buf != nil && dummy != nil && (info == NULL || sum_sc != nil))
                ? [ctx->queue commandBuffer]
                : nil;
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        curve_encode_core(enc, lazy_cache_get(ctx), st_buf, dummy, desc, desc->n_eval, 1,
                          ctrl_buf, 0u, knots_buf, 0u, u_buf, 0u, cid_buf, 0u,
                          pos_buf, 0u, d1_buf, 0u, d2_buf, 0u, tan_buf, 0u,
                          kap_buf, 0u, tau_buf, 0u, sum_sc, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        if (st == BM_OK) {
            st = flags_status(((const uint32_t *)st_buf.contents)[0]);
        }
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            info->gpu_items = ne;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Pillar 2: Surface Eval GPU / _encode / HETERO
// ---------------------------------------------------------------------------

static void enc_val_patches(id<MTLComputeCommandEncoder> enc, cad_gpu_cache *c,
                            id<MTLBuffer> st_buf, uint32_t np, uint32_t nuc,
                            uint32_t nvc, uint32_t pu, uint32_t pv,
                            uint32_t flags, id<MTLBuffer> ctrl_buf,
                            size_t ctrl_off, id<MTLBuffer> ku_buf,
                            size_t ku_off, id<MTLBuffer> kv_buf, size_t kv_off)
{
    cad_surf_p vp = {np, nuc, nvc, pu, pv, 0u, 0u, flags, 0u, 0u, 0u, 0u};
    const uint32_t tot_cp = np * nuc * nvc;
    const uint32_t nk_sets = (flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1u : np;
    const uint32_t tku = nk_sets * (nuc + pu + 1u);
    const uint32_t tkv = nk_sets * (nvc + pv + 1u);
    uint32_t vn = tot_cp > tku ? tot_cp : tku;
    if (tkv > vn) vn = tkv;
    [enc setComputePipelineState:c->pso[K_VAL_PATCHES]];
    [enc setBuffer:ctrl_buf offset:ctrl_off atIndex:0];
    [enc setBuffer:ku_buf offset:ku_off atIndex:1];
    [enc setBuffer:kv_buf offset:kv_off atIndex:2];
    [enc setBuffer:st_buf offset:0u atIndex:3];
    [enc setBytes:&vp length:sizeof vp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(vn, CAD_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];
}

static void surf_encode_core(
    id<MTLComputeCommandEncoder> enc, cad_gpu_cache *c, id<MTLBuffer> st_buf,
    id<MTLBuffer> dummy, const bm_cad_surf_desc *desc, uint32_t count,
    int do_val, id<MTLBuffer> ctrl_buf, size_t ctrl_off, id<MTLBuffer> ku_buf,
    size_t ku_off, id<MTLBuffer> kv_buf, size_t kv_off, id<MTLBuffer> uv_buf,
    size_t uv_off, id<MTLBuffer> pid_buf, size_t pid_off, id<MTLBuffer> pos_buf,
    size_t pos_off, id<MTLBuffer> nrm_buf, size_t nrm_off, id<MTLBuffer> du_buf,
    size_t du_off, id<MTLBuffer> dv_buf, size_t dv_off, id<MTLBuffer> duu_buf,
    size_t duu_off, id<MTLBuffer> duv_buf, size_t duv_off,
    id<MTLBuffer> dvv_buf, size_t dvv_off, id<MTLBuffer> ff_buf, size_t ff_off,
    id<MTLBuffer> curv_buf, size_t curv_off, id<MTLBuffer> sum_buf,
    size_t sum_off)
{
    enc_zero_u32(enc, c, st_buf, 1u);
    if (do_val) {
        enc_val_patches(enc, c, st_buf, desc->n_patches, desc->nu_ctrl,
                        desc->nv_ctrl, desc->deg_u, desc->deg_v, desc->flags,
                        ctrl_buf, ctrl_off, ku_buf, ku_off, kv_buf, kv_off);
    }
    const uint32_t max_der =
        (duu_buf != nil || duv_buf != nil || dvv_buf != nil || ff_buf != nil ||
         curv_buf != nil)
            ? 2u
        : (nrm_buf != nil || du_buf != nil || dv_buf != nil) ? 1u
                                                             : 0u;
    uint32_t mask = 0u;
    if (pid_buf != nil) mask |= 1u;
    if (nrm_buf != nil) mask |= 2u;
    if (du_buf != nil) mask |= 4u;
    if (dv_buf != nil) mask |= 8u;
    if (duu_buf != nil) mask |= 16u;
    if (duv_buf != nil) mask |= 32u;
    if (dvv_buf != nil) mask |= 64u;
    if (ff_buf != nil) mask |= 128u;
    if (curv_buf != nil) mask |= 256u;
    cad_surf_p p = {desc->n_patches, desc->nu_ctrl, desc->nv_ctrl,
                    desc->deg_u,     desc->deg_v,   count,
                    desc->n_eval,    desc->flags,   max_der,
                    mask,            0u,            0u};
    const int spso =
        (desc->deg_u == 3u && desc->deg_v == 3u) ? K_SURF_EVAL_P3 : K_SURF_EVAL;
    [enc setComputePipelineState:c->pso[spso]];
    [enc setBuffer:ctrl_buf offset:ctrl_off atIndex:0];
    [enc setBuffer:ku_buf offset:ku_off atIndex:1];
    [enc setBuffer:kv_buf offset:kv_off atIndex:2];
    [enc setBuffer:uv_buf offset:uv_off atIndex:3];
    [enc setBuffer:(pid_buf ? pid_buf : dummy) offset:(pid_buf ? pid_off : 0u) atIndex:4];
    [enc setBuffer:pos_buf offset:pos_off atIndex:5];
    [enc setBuffer:(nrm_buf ? nrm_buf : dummy) offset:(nrm_buf ? nrm_off : 0u) atIndex:6];
    [enc setBuffer:(du_buf ? du_buf : dummy) offset:(du_buf ? du_off : 0u) atIndex:7];
    [enc setBuffer:(dv_buf ? dv_buf : dummy) offset:(dv_buf ? dv_off : 0u) atIndex:8];
    [enc setBuffer:(duu_buf ? duu_buf : dummy) offset:(duu_buf ? duu_off : 0u) atIndex:9];
    [enc setBuffer:(duv_buf ? duv_buf : dummy) offset:(duv_buf ? duv_off : 0u) atIndex:10];
    [enc setBuffer:(dvv_buf ? dvv_buf : dummy) offset:(dvv_buf ? dvv_off : 0u) atIndex:11];
    [enc setBuffer:(ff_buf ? ff_buf : dummy) offset:(ff_buf ? ff_off : 0u) atIndex:12];
    [enc setBuffer:(curv_buf ? curv_buf : dummy) offset:(curv_buf ? curv_off : 0u) atIndex:13];
    [enc setBuffer:st_buf offset:0u atIndex:14];
    [enc setBytes:&p length:sizeof p atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(count, CAD_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];

    if (sum_buf != nil) {
        cad_sum_p sp = {count, 0u, 0u, 0u};
        enc_summary(enc, c, dummy, pos_buf, pos_off, nil, 0u, nil, 0u, dummy,
                    st_buf, sum_buf, sum_off, sp);
    }
}

bm_status bm_gpu_cad_surf_eval_f32_encode(
    bm_gpu_cad *ctx, void *cb_ptr, const bm_cad_surf_desc *desc, void *ctrl_ptr,
    size_t ctrl_off, void *ku_ptr, size_t ku_off, void *kv_ptr, size_t kv_off,
    void *uv_ptr, size_t uv_off, void *pid_ptr, size_t pid_off, void *pos_ptr,
    size_t pos_off, void *nrm_ptr, size_t nrm_off, void *du_ptr, size_t du_off,
    void *dv_ptr, size_t dv_off, void *duu_ptr, size_t duu_off, void *duv_ptr,
    size_t duv_off, void *dvv_ptr, size_t dvv_off, void *ff_ptr, size_t ff_off,
    void *curv_ptr, size_t curv_off, void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || ctrl_ptr == NULL ||
        ku_ptr == NULL || kv_ptr == NULL || uv_ptr == NULL || pos_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_surf_desc_check(desc);
    if (st != BM_OK) return st;
    if (pid_ptr == NULL && desc->n_patches > 1u &&
        (desc->n_eval % desc->n_patches) != 0u) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> ctrl_buf = (__bridge id<MTLBuffer>)ctrl_ptr;
        id<MTLBuffer> ku_buf = (__bridge id<MTLBuffer>)ku_ptr;
        id<MTLBuffer> kv_buf = (__bridge id<MTLBuffer>)kv_ptr;
        id<MTLBuffer> uv_buf = (__bridge id<MTLBuffer>)uv_ptr;
        id<MTLBuffer> pid_buf = (__bridge id<MTLBuffer>)pid_ptr;
        id<MTLBuffer> pos_buf = (__bridge id<MTLBuffer>)pos_ptr;
        id<MTLBuffer> nrm_buf = (__bridge id<MTLBuffer>)nrm_ptr;
        id<MTLBuffer> du_buf = (__bridge id<MTLBuffer>)du_ptr;
        id<MTLBuffer> dv_buf = (__bridge id<MTLBuffer>)dv_ptr;
        id<MTLBuffer> duu_buf = (__bridge id<MTLBuffer>)duu_ptr;
        id<MTLBuffer> duv_buf = (__bridge id<MTLBuffer>)duv_ptr;
        id<MTLBuffer> dvv_buf = (__bridge id<MTLBuffer>)dvv_ptr;
        id<MTLBuffer> ff_buf = (__bridge id<MTLBuffer>)ff_ptr;
        id<MTLBuffer> curv_buf = (__bridge id<MTLBuffer>)curv_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t ne = desc->n_eval;
        const uint64_t nk_sets =
            (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1ull : desc->n_patches;
        const uint64_t cb_b =
            (uint64_t)desc->n_patches * desc->nu_ctrl * desc->nv_ctrl * 16ull;
        const uint64_t ku_b = nk_sets * (desc->nu_ctrl + desc->deg_u + 1u) * 4ull;
        const uint64_t kv_b = nk_sets * (desc->nv_ctrl + desc->deg_v + 1u) * 4ull;
        if (!check_range(ctrl_buf, ctx->dev, ctrl_off, cb_b) ||
            !check_range(ku_buf, ctx->dev, ku_off, ku_b) ||
            !check_range(kv_buf, ctx->dev, kv_off, kv_b) ||
            !check_range(uv_buf, ctx->dev, uv_off, ne * 8ull) ||
            (pid_buf != nil && !check_range(pid_buf, ctx->dev, pid_off, ne * 4ull)) ||
            !check_range(pos_buf, ctx->dev, pos_off, ne * 16ull) ||
            (nrm_buf != nil && !check_range(nrm_buf, ctx->dev, nrm_off, ne * 16ull)) ||
            (du_buf != nil && !check_range(du_buf, ctx->dev, du_off, ne * 16ull)) ||
            (dv_buf != nil && !check_range(dv_buf, ctx->dev, dv_off, ne * 16ull)) ||
            (duu_buf != nil && !check_range(duu_buf, ctx->dev, duu_off, ne * 16ull)) ||
            (duv_buf != nil && !check_range(duv_buf, ctx->dev, duv_off, ne * 16ull)) ||
            (dvv_buf != nil && !check_range(dvv_buf, ctx->dev, dvv_off, ne * 16ull)) ||
            (ff_buf != nil && !check_range(ff_buf, ctx->dev, ff_off, ne * 32ull)) ||
            (curv_buf != nil && !check_range(curv_buf, ctx->dev, curv_off, ne * 16ull)) ||
            (sum_buf != nil && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const cad_mtl_range outs[10] = {
            {pos_buf, pos_off, ne * 16ull},
            {nrm_buf, nrm_off, nrm_buf ? ne * 16ull : 0ull},
            {du_buf, du_off, du_buf ? ne * 16ull : 0ull},
            {dv_buf, dv_off, dv_buf ? ne * 16ull : 0ull},
            {duu_buf, duu_off, duu_buf ? ne * 16ull : 0ull},
            {duv_buf, duv_off, duv_buf ? ne * 16ull : 0ull},
            {dvv_buf, dvv_off, dvv_buf ? ne * 16ull : 0ull},
            {ff_buf, ff_off, ff_buf ? ne * 32ull : 0ull},
            {curv_buf, curv_off, curv_buf ? ne * 16ull : 0ull},
            {sum_buf, sum_off, sum_buf ? 16ull : 0ull}};
        const cad_mtl_range ins[5] = {
            {ctrl_buf, ctrl_off, cb_b},
            {ku_buf, ku_off, ku_b},
            {kv_buf, kv_off, kv_b},
            {uv_buf, uv_off, ne * 8ull},
            {pid_buf, pid_off, pid_buf ? ne * 4ull : 0ull}};
        if (check_mtl_overlaps(outs, 10u, ins, 5u)) return BM_ERR_ARG;

        BmCadScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        id<MTLBuffer> st_buf = ensure_sh(sc, ctx->dev, SC_S_STATUS, 64ull);
        id<MTLBuffer> dummy = ensure_sh(sc, ctx->dev, SC_S_DUMMY, 64ull);
        if (st_buf == nil || dummy == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        surf_encode_core(enc, lazy_cache_get(ctx), st_buf, dummy, desc, desc->n_eval, 1,
                         ctrl_buf, ctrl_off, ku_buf, ku_off, kv_buf, kv_off,
                         uv_buf, uv_off, pid_buf, pid_off, pos_buf, pos_off,
                         nrm_buf, nrm_off, du_buf, du_off, dv_buf, dv_off,
                         duu_buf, duu_off, duv_buf, duv_off, dvv_buf, dvv_off,
                         ff_buf, ff_off, curv_buf, curv_off, sum_buf, sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_cad_surf_eval_f32(
    bm_gpu_cad *ctx, const bm_cad_surf_desc *desc, void *ctrl_ptr, void *ku_ptr,
    void *kv_ptr, void *uv_ptr, void *pid_ptr, void *pos_ptr, void *nrm_ptr,
    void *du_ptr, void *dv_ptr, void *duu_ptr, void *duv_ptr, void *dvv_ptr,
    void *ff_ptr, void *curv_ptr, const bm_cad_params *params,
    bm_cad_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || ctrl_ptr == NULL || ku_ptr == NULL ||
        kv_ptr == NULL || uv_ptr == NULL || pos_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_params_check(params);
    if (st != BM_OK) return st;
    st = bm_cad_surf_desc_check(desc);
    if (st != BM_OK) return st;
    if (pid_ptr == NULL && desc->n_patches > 1u &&
        (desc->n_eval % desc->n_patches) != 0u) {
        return BM_ERR_RANGE;
    }
    @autoreleasepool {
        id<MTLBuffer> ctrl_buf = (__bridge id<MTLBuffer>)ctrl_ptr;
        id<MTLBuffer> ku_buf = (__bridge id<MTLBuffer>)ku_ptr;
        id<MTLBuffer> kv_buf = (__bridge id<MTLBuffer>)kv_ptr;
        id<MTLBuffer> uv_buf = (__bridge id<MTLBuffer>)uv_ptr;
        id<MTLBuffer> pid_buf = (__bridge id<MTLBuffer>)pid_ptr;
        id<MTLBuffer> pos_buf = (__bridge id<MTLBuffer>)pos_ptr;
        id<MTLBuffer> nrm_buf = (__bridge id<MTLBuffer>)nrm_ptr;
        id<MTLBuffer> du_buf = (__bridge id<MTLBuffer>)du_ptr;
        id<MTLBuffer> dv_buf = (__bridge id<MTLBuffer>)dv_ptr;
        id<MTLBuffer> duu_buf = (__bridge id<MTLBuffer>)duu_ptr;
        id<MTLBuffer> duv_buf = (__bridge id<MTLBuffer>)duv_ptr;
        id<MTLBuffer> dvv_buf = (__bridge id<MTLBuffer>)dvv_ptr;
        id<MTLBuffer> ff_buf = (__bridge id<MTLBuffer>)ff_ptr;
        id<MTLBuffer> curv_buf = (__bridge id<MTLBuffer>)curv_ptr;

        const uint64_t ne = desc->n_eval;
        const uint64_t nk_sets =
            (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1ull : desc->n_patches;
        const uint64_t cb_b =
            (uint64_t)desc->n_patches * desc->nu_ctrl * desc->nv_ctrl * 16ull;
        const uint64_t ku_b = nk_sets * (desc->nu_ctrl + desc->deg_u + 1u) * 4ull;
        const uint64_t kv_b = nk_sets * (desc->nv_ctrl + desc->deg_v + 1u) * 4ull;
        if (!check_range(ctrl_buf, ctx->dev, 0u, cb_b) ||
            !check_range(ku_buf, ctx->dev, 0u, ku_b) ||
            !check_range(kv_buf, ctx->dev, 0u, kv_b) ||
            !check_range(uv_buf, ctx->dev, 0u, ne * 8ull) ||
            (pid_buf != nil && !check_range(pid_buf, ctx->dev, 0u, ne * 4ull)) ||
            !check_range(pos_buf, ctx->dev, 0u, ne * 16ull) ||
            (nrm_buf != nil && !check_range(nrm_buf, ctx->dev, 0u, ne * 16ull)) ||
            (du_buf != nil && !check_range(du_buf, ctx->dev, 0u, ne * 16ull)) ||
            (dv_buf != nil && !check_range(dv_buf, ctx->dev, 0u, ne * 16ull)) ||
            (duu_buf != nil && !check_range(duu_buf, ctx->dev, 0u, ne * 16ull)) ||
            (duv_buf != nil && !check_range(duv_buf, ctx->dev, 0u, ne * 16ull)) ||
            (dvv_buf != nil && !check_range(dvv_buf, ctx->dev, 0u, ne * 16ull)) ||
            (ff_buf != nil && !check_range(ff_buf, ctx->dev, 0u, ne * 32ull)) ||
            (curv_buf != nil && !check_range(curv_buf, ctx->dev, 0u, ne * 16ull))) {
            return BM_ERR_ARG;
        }
        const cad_mtl_range outs[9] = {
            {pos_buf, 0u, ne * 16ull},
            {nrm_buf, 0u, nrm_buf ? ne * 16ull : 0ull},
            {du_buf, 0u, du_buf ? ne * 16ull : 0ull},
            {dv_buf, 0u, dv_buf ? ne * 16ull : 0ull},
            {duu_buf, 0u, duu_buf ? ne * 16ull : 0ull},
            {duv_buf, 0u, duv_buf ? ne * 16ull : 0ull},
            {dvv_buf, 0u, dvv_buf ? ne * 16ull : 0ull},
            {ff_buf, 0u, ff_buf ? ne * 32ull : 0ull},
            {curv_buf, 0u, curv_buf ? ne * 16ull : 0ull}};
        const cad_mtl_range ins[5] = {
            {ctrl_buf, 0u, cb_b},
            {ku_buf, 0u, ku_b},
            {kv_buf, 0u, kv_b},
            {uv_buf, 0u, ne * 8ull},
            {pid_buf, 0u, pid_buf ? ne * 4ull : 0ull}};
        if (check_mtl_overlaps(outs, 9u, ins, 5u)) return BM_ERR_ARG;

        const int has_priv =
            is_private_buf(ctrl_buf) || is_private_buf(ku_buf) ||
            is_private_buf(kv_buf) || is_private_buf(uv_buf) ||
            is_private_buf(pid_buf) || is_private_buf(pos_buf) ||
            is_private_buf(nrm_buf) || is_private_buf(du_buf) ||
            is_private_buf(dv_buf) || is_private_buf(duu_buf) ||
            is_private_buf(duv_buf) || is_private_buf(dvv_buf) ||
            is_private_buf(ff_buf) || is_private_buf(curv_buf);
        if (has_priv &&
            (ctx->mode == BM_CAD_CPU || ctx->mode == BM_CAD_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t work = ne * (desc->deg_u + 1ull) * (desc->deg_v + 1ull) * 8ull;
        const uint32_t nt = resolve_threads(params, work);
        bm_cad_mode eff = ctx->mode;
        if (eff == BM_CAD_AUTO) {
            eff = (!has_priv && work < 400000ull) ? BM_CAD_CPU : BM_CAD_GPU;
        }
        const uint64_t step = 8ull; // 128B aligned across float4 (16B) & ff (32B)
        if (eff == BM_CAD_HETERO && ne <= step) {
            eff = work < 400000ull ? BM_CAD_CPU : BM_CAD_GPU;
        }

        if (eff == BM_CAD_CPU) {
            return bm_cpu_cad_surf_eval_f32(
                desc, (const float *)ctrl_buf.contents,
                (const float *)ku_buf.contents, (const float *)kv_buf.contents,
                (const float *)uv_buf.contents,
                pid_buf ? (const uint32_t *)pid_buf.contents : NULL,
                (float *)pos_buf.contents,
                nrm_buf ? (float *)nrm_buf.contents : NULL,
                du_buf ? (float *)du_buf.contents : NULL,
                dv_buf ? (float *)dv_buf.contents : NULL,
                duu_buf ? (float *)duu_buf.contents : NULL,
                duv_buf ? (float *)duv_buf.contents : NULL,
                dvv_buf ? (float *)dvv_buf.contents : NULL,
                ff_buf ? (bm_cad_surf_ff *)ff_buf.contents : NULL,
                curv_buf ? (float *)curv_buf.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_CAD_HETERO) {
            const float *ctrl_p = (const float *)ctrl_buf.contents;
            const float *ku_p = (const float *)ku_buf.contents;
            const float *kv_p = (const float *)kv_buf.contents;
            const float *uv_p = (const float *)uv_buf.contents;
            st = bm_cad_validate_patches(desc->n_patches, desc->nu_ctrl,
                                         desc->nv_ctrl, desc->deg_u,
                                         desc->deg_v, desc->flags, ctrl_p, ku_p,
                                         kv_p);
            if (st != BM_OK) {
                if (st != BM_ERR_NONFINITE) {
                    for (uint32_t k = 0u; k < desc->n_eval * 2u; k++) {
                        if (!isfinite(uv_p[k])) { st = BM_ERR_NONFINITE; break; }
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t key =
                mix_key(CAD_OP_SURF,
                        ((uint64_t)desc->n_patches << 32) |
                            ((uint64_t)desc->deg_u << 8) | desc->deg_v,
                        ne, ((uint64_t)nt << 1) | (info != NULL ? 1ull : 0ull));
            const int cal_wait = hetero_want_cal_wait(ctx, CAD_OP_SURF, key);
            const double frac = hetero_choose_frac(ctx, CAD_OP_SURF, key);
            uint64_t split = choose_gpu_items(ne, frac, step);
            if (split != 0ull && hetero_alone_probe_due(ctx, CAD_OP_SURF, key)) {
                split = 0ull;
            }
            if (split == 0ull) {
                const uint64_t ct0 = bm_cpu_now_ns();
                st = bm_cpu_cad_surf_eval_f32(
                    desc, ctrl_p, ku_p, kv_p, uv_p,
                    pid_buf ? (const uint32_t *)pid_buf.contents : NULL,
                    (float *)pos_buf.contents,
                    nrm_buf ? (float *)nrm_buf.contents : NULL,
                    du_buf ? (float *)du_buf.contents : NULL,
                    dv_buf ? (float *)dv_buf.contents : NULL,
                    duu_buf ? (float *)duu_buf.contents : NULL,
                    duv_buf ? (float *)duv_buf.contents : NULL,
                    dvv_buf ? (float *)dvv_buf.contents : NULL,
                    ff_buf ? (bm_cad_surf_ff *)ff_buf.contents : NULL,
                    curv_buf ? (float *)curv_buf.contents : NULL, params, info);
                const uint64_t ct1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, CAD_OP_SURF, key, (double)work,
                                           ct1 - ct0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            id<MTLBuffer> st_buf =
                ensure_sh(ctx->sync_sc, ctx->dev, SC_S_STATUS, 64ull);
            id<MTLBuffer> dummy =
                ensure_sh(ctx->sync_sc, ctx->dev, SC_S_DUMMY, 64ull);
            id<MTLCommandBuffer> cb =
                (st_buf != nil && dummy != nil) ? [ctx->queue commandBuffer] : nil;
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            surf_encode_core(enc, lazy_cache_get(ctx), st_buf, dummy, desc,
                             (uint32_t)split, 0, ctrl_buf, 0u, ku_buf, 0u,
                             kv_buf, 0u, uv_buf, 0u, pid_buf, 0u, pos_buf, 0u,
                             nrm_buf, 0u, du_buf, 0u, dv_buf, 0u, duu_buf, 0u,
                             duv_buf, 0u, dvv_buf, 0u, ff_buf, 0u, curv_buf, 0u,
                             nil, 0u);
            [enc endEncoding];

            const uint64_t tw0 = bm_cpu_now_ns();
            const int need_ts = cal_wait || (info != NULL);
            const uint64_t sig = need_ts ? 0ull : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];

            const uint64_t ct0 = bm_cpu_now_ns();
            bm_status cst = bm_cad_cpu_surf_eval_range(
                desc, ctrl_p, ku_p, kv_p, uv_p,
                pid_buf ? (const uint32_t *)pid_buf.contents : NULL,
                (uint32_t)split, desc->n_eval, (float *)pos_buf.contents,
                nrm_buf ? (float *)nrm_buf.contents : NULL,
                du_buf ? (float *)du_buf.contents : NULL,
                dv_buf ? (float *)dv_buf.contents : NULL,
                duu_buf ? (float *)duu_buf.contents : NULL,
                duv_buf ? (float *)duv_buf.contents : NULL,
                dvv_buf ? (float *)dvv_buf.contents : NULL,
                ff_buf ? (bm_cad_surf_ff *)ff_buf.contents : NULL,
                curv_buf ? (float *)curv_buf.contents : NULL, nt);
            const uint64_t cpu_ns = bm_cpu_now_ns() - ct0;

            double gns = 0.0;
            bm_status gst = BM_OK;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                    gns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                }
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst != BM_OK) [cb waitUntilCompleted];
                else if (cb.status == MTLCommandBufferStatusError) gst = BM_ERR_GPU;
            }
            if (gst == BM_OK) {
                gst = flags_status(((const uint32_t *)st_buf.contents)[0]);
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            st = merge_err(gst, cst);
            if (st == BM_OK) {
                hetero_record_split(ctx, CAD_OP_SURF, key, (double)work, split,
                                    ne, (uint64_t)gns, cpu_ns, wall_ns, need_ts);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st != BM_OK) return st;
            if (info != NULL) {
                info->gpu_items = split;
                info->cpu_items = ne - split;
                info->gpu_ns = gns;
                host_vec4_stats((const float *)pos_buf.contents, desc->n_eval,
                                &info->output_rms, &info->output_peak);
            }
            return BM_OK;
        }

        // Pure GPU path
        id<MTLBuffer> st_buf =
            ensure_sh(ctx->sync_sc, ctx->dev, SC_S_STATUS, 64ull);
        id<MTLBuffer> dummy =
            ensure_sh(ctx->sync_sc, ctx->dev, SC_S_DUMMY, 64ull);
        id<MTLBuffer> sum_sc =
            info != NULL ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull)
                         : nil;
        id<MTLCommandBuffer> cb =
            (st_buf != nil && dummy != nil && (info == NULL || sum_sc != nil))
                ? [ctx->queue commandBuffer]
                : nil;
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        surf_encode_core(enc, lazy_cache_get(ctx), st_buf, dummy, desc, desc->n_eval, 1,
                         ctrl_buf, 0u, ku_buf, 0u, kv_buf, 0u, uv_buf, 0u,
                         pid_buf, 0u, pos_buf, 0u, nrm_buf, 0u, du_buf, 0u,
                         dv_buf, 0u, duu_buf, 0u, duv_buf, 0u, dvv_buf, 0u,
                         ff_buf, 0u, curv_buf, 0u, sum_sc, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        if (st == BM_OK) {
            st = flags_status(((const uint32_t *)st_buf.contents)[0]);
        }
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            info->gpu_items = ne;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Pillar 3: Single-CB Adaptive Surface Tessellation GPU / _encode
// ---------------------------------------------------------------------------

typedef struct tess_prep_s {
    id<MTLBuffer> nu, nv, vc, tc, v_off, t_off, blk_v, blk_t, ind;
    id<MTLBuffer> st_buf, dummy;
    uint32_t n_scan_blks;
} tess_prep_s;

static bm_status tess_prep(id<MTLDevice> dev, BmCadScratch *sc, uint32_t np,
                           tess_prep_s *out)
{
    const uint32_t nsb = div_up_u32(np, CAD_TG);
    const uint64_t np_b = (uint64_t)np * 4ull;
    const uint64_t nsb_b = (uint64_t)nsb * 4ull;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, np_b) || !scratch_add(&tot, np_b) ||
        !scratch_add(&tot, np_b) || !scratch_add(&tot, np_b) ||
        !scratch_add(&tot, np_b) || !scratch_add(&tot, np_b) ||
        !scratch_add(&tot, nsb_b) || !scratch_add(&tot, nsb_b) ||
        !scratch_add(&tot, 64ull) || !scratch_add(&tot, 128ull)) {
        return BM_ERR_MEMORY;
    }
    out->nu = ensure_priv(sc, dev, SC_P_0, np_b);
    out->nv = ensure_priv(sc, dev, SC_P_1, np_b);
    out->vc = ensure_priv(sc, dev, SC_P_2, np_b);
    out->tc = ensure_priv(sc, dev, SC_P_3, np_b);
    out->v_off = ensure_priv(sc, dev, SC_P_4, np_b);
    out->t_off = ensure_priv(sc, dev, SC_P_5, np_b);
    out->blk_v = ensure_priv(sc, dev, SC_P_6, nsb_b);
    out->blk_t = ensure_priv(sc, dev, SC_P_7, nsb_b);
    out->ind = ensure_priv(sc, dev, SC_P_8, 64ull);
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    out->n_scan_blks = nsb;
    if (out->nu == nil || out->nv == nil || out->vc == nil || out->tc == nil ||
        out->v_off == nil || out->t_off == nil || out->blk_v == nil ||
        out->blk_t == nil || out->ind == nil || out->st_buf == nil ||
        out->dummy == nil) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static void tess_encode_core(
    id<MTLComputeCommandEncoder> enc, cad_gpu_cache *c, const tess_prep_s *pr,
    const bm_cad_tess_desc *desc, id<MTLBuffer> ctrl_buf, size_t ctrl_off,
    id<MTLBuffer> ku_buf, size_t ku_off, id<MTLBuffer> kv_buf, size_t kv_off,
    id<MTLBuffer> verts_buf, size_t verts_off, id<MTLBuffer> nrms_buf,
    size_t nrms_off, id<MTLBuffer> uvs_buf, size_t uvs_off,
    id<MTLBuffer> idx_buf, size_t idx_off, id<MTLBuffer> pdivs_buf,
    size_t pdivs_off, id<MTLBuffer> cnt_buf, size_t cnt_off,
    id<MTLBuffer> sum_buf, size_t sum_off)
{
    enc_zero_u32(enc, c, pr->st_buf, 4u);
    enc_zero_u32(enc, c, pr->ind, 6u);
    enc_val_patches(enc, c, pr->st_buf, desc->n_patches, desc->nu_ctrl,
                    desc->nv_ctrl, desc->deg_u, desc->deg_v, desc->flags,
                    ctrl_buf, ctrl_off, ku_buf, ku_off, kv_buf, kv_off);

    const uint32_t min_d = desc->min_div == 0u ? 2u : desc->min_div;
    const uint32_t max_d = desc->max_div == 0u ? 256u : desc->max_div;
    const uint32_t splits = desc->n_patches < 128u ? 4u : 1u;
    uint32_t om = 0u;
    if (uvs_buf != nil) om |= 1u;
    if (pdivs_buf != nil) om |= 2u;
    cad_tess_p p = {desc->n_patches, desc->nu_ctrl, desc->nv_ctrl,
                    desc->deg_u,     desc->deg_v,   desc->chord_tol,
                    min_d,           max_d,         desc->max_verts,
                    desc->max_tris,  desc->flags,   om,
                    splits,          pr->n_scan_blks, 0u, 0u};

    [enc setComputePipelineState:c->pso[K_TESS_MEASURE]];
    [enc setBuffer:ctrl_buf offset:ctrl_off atIndex:0];
    [enc setBuffer:ku_buf offset:ku_off atIndex:1];
    [enc setBuffer:kv_buf offset:kv_off atIndex:2];
    [enc setBuffer:pr->nu offset:0u atIndex:3];
    [enc setBuffer:pr->nv offset:0u atIndex:4];
    [enc setBuffer:pr->vc offset:0u atIndex:5];
    [enc setBuffer:pr->tc offset:0u atIndex:6];
    [enc setBuffer:(pdivs_buf ? pdivs_buf : pr->dummy)
            offset:(pdivs_buf ? pdivs_off : 0u)
           atIndex:7];
    [enc setBuffer:pr->st_buf offset:0u atIndex:8];
    [enc setBytes:&p length:sizeof p atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(desc->n_patches, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_TESS_SCAN_BLK]];
    [enc setBuffer:pr->vc offset:0u atIndex:0];
    [enc setBuffer:pr->tc offset:0u atIndex:1];
    [enc setBuffer:pr->v_off offset:0u atIndex:2];
    [enc setBuffer:pr->t_off offset:0u atIndex:3];
    [enc setBuffer:pr->blk_v offset:0u atIndex:4];
    [enc setBuffer:pr->blk_t offset:0u atIndex:5];
    [enc setBuffer:pr->st_buf offset:0u atIndex:6];
    [enc setBytes:&p length:sizeof p atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(pr->n_scan_blks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_TESS_SCAN_TOP]];
    [enc setBuffer:pr->blk_v offset:0u atIndex:0];
    [enc setBuffer:pr->blk_t offset:0u atIndex:1];
    [enc setBuffer:cnt_buf offset:cnt_off atIndex:2];
    [enc setBuffer:pr->ind offset:0u atIndex:3];
    [enc setBuffer:pr->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    if (pr->n_scan_blks > 1u) {
        [enc setComputePipelineState:c->pso[K_TESS_SCAN_ADD]];
        [enc setBuffer:pr->v_off offset:0u atIndex:0];
        [enc setBuffer:pr->t_off offset:0u atIndex:1];
        [enc setBuffer:pr->blk_v offset:0u atIndex:2];
        [enc setBuffer:pr->blk_t offset:0u atIndex:3];
        [enc setBuffer:pr->st_buf offset:0u atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(pr->n_scan_blks, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];
    }

    const int tpso = (desc->deg_u == 3u && desc->deg_v == 3u) ? K_TESS_EMIT_V_P3
                                                              : K_TESS_EMIT_V;
    [enc setComputePipelineState:c->pso[tpso]];
    [enc setBuffer:ctrl_buf offset:ctrl_off atIndex:0];
    [enc setBuffer:ku_buf offset:ku_off atIndex:1];
    [enc setBuffer:kv_buf offset:kv_off atIndex:2];
    [enc setBuffer:pr->nu offset:0u atIndex:3];
    [enc setBuffer:pr->nv offset:0u atIndex:4];
    [enc setBuffer:pr->v_off offset:0u atIndex:5];
    [enc setBuffer:verts_buf offset:verts_off atIndex:6];
    [enc setBuffer:nrms_buf offset:nrms_off atIndex:7];
    [enc setBuffer:(uvs_buf ? uvs_buf : pr->dummy)
            offset:(uvs_buf ? uvs_off : 0u)
           atIndex:8];
    [enc setBuffer:pr->st_buf offset:0u atIndex:9];
    [enc setBytes:&p length:sizeof p atIndex:10];
    [enc dispatchThreadgroupsWithIndirectBuffer:pr->ind
                           indirectBufferOffset:0u
                          threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_TESS_EMIT_T]];
    [enc setBuffer:pr->nu offset:0u atIndex:0];
    [enc setBuffer:pr->nv offset:0u atIndex:1];
    [enc setBuffer:pr->v_off offset:0u atIndex:2];
    [enc setBuffer:pr->t_off offset:0u atIndex:3];
    [enc setBuffer:idx_buf offset:idx_off atIndex:4];
    [enc setBuffer:pr->st_buf offset:0u atIndex:5];
    [enc setBytes:&p length:sizeof p atIndex:6];
    [enc dispatchThreadgroupsWithIndirectBuffer:pr->ind
                           indirectBufferOffset:12u
                          threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];

    if (sum_buf != nil) {
        cad_sum_p sp = {0u, 1u, 0u, 0u};
        enc_summary(enc, c, pr->dummy, verts_buf, verts_off, nil, 0u, cnt_buf,
                    cnt_off, pr->dummy, pr->st_buf, sum_buf, sum_off, sp);
    }
}

bm_status bm_gpu_cad_surf_tessellate_f32_encode(
    bm_gpu_cad *ctx, void *cb_ptr, const bm_cad_tess_desc *desc, void *ctrl_ptr,
    size_t ctrl_off, void *ku_ptr, size_t ku_off, void *kv_ptr, size_t kv_off,
    void *verts_ptr, size_t verts_off, void *nrms_ptr, size_t nrms_off,
    void *uvs_ptr, size_t uvs_off, void *idx_ptr, size_t idx_off,
    void *pdivs_ptr, size_t pdivs_off, void *cnt_ptr, size_t cnt_off,
    void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || ctrl_ptr == NULL ||
        ku_ptr == NULL || kv_ptr == NULL || verts_ptr == NULL ||
        nrms_ptr == NULL || idx_ptr == NULL || cnt_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_tess_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> ctrl_buf = (__bridge id<MTLBuffer>)ctrl_ptr;
        id<MTLBuffer> ku_buf = (__bridge id<MTLBuffer>)ku_ptr;
        id<MTLBuffer> kv_buf = (__bridge id<MTLBuffer>)kv_ptr;
        id<MTLBuffer> verts_buf = (__bridge id<MTLBuffer>)verts_ptr;
        id<MTLBuffer> nrms_buf = (__bridge id<MTLBuffer>)nrms_ptr;
        id<MTLBuffer> uvs_buf = (__bridge id<MTLBuffer>)uvs_ptr;
        id<MTLBuffer> idx_buf = (__bridge id<MTLBuffer>)idx_ptr;
        id<MTLBuffer> pdivs_buf = (__bridge id<MTLBuffer>)pdivs_ptr;
        id<MTLBuffer> cnt_buf = (__bridge id<MTLBuffer>)cnt_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t nk_sets =
            (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1ull : desc->n_patches;
        const uint64_t cb_b =
            (uint64_t)desc->n_patches * desc->nu_ctrl * desc->nv_ctrl * 16ull;
        const uint64_t ku_b = nk_sets * (desc->nu_ctrl + desc->deg_u + 1u) * 4ull;
        const uint64_t kv_b = nk_sets * (desc->nv_ctrl + desc->deg_v + 1u) * 4ull;
        const uint64_t vb_b = (uint64_t)desc->max_verts * 16ull;
        const uint64_t tb_b = (uint64_t)desc->max_tris * 12ull;
        if (!check_range(ctrl_buf, ctx->dev, ctrl_off, cb_b) ||
            !check_range(ku_buf, ctx->dev, ku_off, ku_b) ||
            !check_range(kv_buf, ctx->dev, kv_off, kv_b) ||
            !check_range(verts_buf, ctx->dev, verts_off, vb_b) ||
            !check_range(nrms_buf, ctx->dev, nrms_off, vb_b) ||
            (uvs_buf != nil && !check_range(uvs_buf, ctx->dev, uvs_off, (uint64_t)desc->max_verts * 8ull)) ||
            !check_range(idx_buf, ctx->dev, idx_off, tb_b) ||
            (pdivs_buf != nil && !check_range(pdivs_buf, ctx->dev, pdivs_off, (uint64_t)desc->n_patches * 8ull)) ||
            !check_range(cnt_buf, ctx->dev, cnt_off, 8ull) ||
            (sum_buf != nil && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const cad_mtl_range outs[7] = {
            {verts_buf, verts_off, vb_b},
            {nrms_buf, nrms_off, vb_b},
            {uvs_buf, uvs_off, uvs_buf ? (uint64_t)desc->max_verts * 8ull : 0ull},
            {idx_buf, idx_off, tb_b},
            {pdivs_buf, pdivs_off, pdivs_buf ? (uint64_t)desc->n_patches * 8ull : 0ull},
            {cnt_buf, cnt_off, 8ull},
            {sum_buf, sum_off, sum_buf ? 16ull : 0ull}};
        const cad_mtl_range ins[3] = {
            {ctrl_buf, ctrl_off, cb_b},
            {ku_buf, ku_off, ku_b},
            {kv_buf, kv_off, kv_b}};
        if (check_mtl_overlaps(outs, 7u, ins, 3u)) return BM_ERR_ARG;

        BmCadScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        tess_prep_s pr;
        st = tess_prep(ctx->dev, sc, desc->n_patches, &pr);
        if (st != BM_OK) {
            [ctx->enc_pool recycle:sc];
            return st;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        tess_encode_core(enc, lazy_cache_get(ctx), &pr, desc, ctrl_buf, ctrl_off, ku_buf,
                         ku_off, kv_buf, kv_off, verts_buf, verts_off, nrms_buf,
                         nrms_off, uvs_buf, uvs_off, idx_buf, idx_off,
                         pdivs_buf, pdivs_off, cnt_buf, cnt_off, sum_buf,
                         sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_cad_surf_tessellate_f32(
    bm_gpu_cad *ctx, const bm_cad_tess_desc *desc, void *ctrl_ptr, void *ku_ptr,
    void *kv_ptr, void *verts_ptr, void *nrms_ptr, void *uvs_ptr, void *idx_ptr,
    void *pdivs_ptr, void *cnt_ptr, const bm_cad_params *params,
    bm_cad_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || ctrl_ptr == NULL || ku_ptr == NULL ||
        kv_ptr == NULL || verts_ptr == NULL || nrms_ptr == NULL ||
        idx_ptr == NULL || cnt_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_params_check(params);
    if (st != BM_OK) return st;
    st = bm_cad_tess_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> ctrl_buf = (__bridge id<MTLBuffer>)ctrl_ptr;
        id<MTLBuffer> ku_buf = (__bridge id<MTLBuffer>)ku_ptr;
        id<MTLBuffer> kv_buf = (__bridge id<MTLBuffer>)kv_ptr;
        id<MTLBuffer> verts_buf = (__bridge id<MTLBuffer>)verts_ptr;
        id<MTLBuffer> nrms_buf = (__bridge id<MTLBuffer>)nrms_ptr;
        id<MTLBuffer> uvs_buf = (__bridge id<MTLBuffer>)uvs_ptr;
        id<MTLBuffer> idx_buf = (__bridge id<MTLBuffer>)idx_ptr;
        id<MTLBuffer> pdivs_buf = (__bridge id<MTLBuffer>)pdivs_ptr;
        id<MTLBuffer> cnt_buf = (__bridge id<MTLBuffer>)cnt_ptr;

        const uint64_t nk_sets =
            (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1ull : desc->n_patches;
        const uint64_t cb_b =
            (uint64_t)desc->n_patches * desc->nu_ctrl * desc->nv_ctrl * 16ull;
        const uint64_t ku_b = nk_sets * (desc->nu_ctrl + desc->deg_u + 1u) * 4ull;
        const uint64_t kv_b = nk_sets * (desc->nv_ctrl + desc->deg_v + 1u) * 4ull;
        const uint64_t vb_b = (uint64_t)desc->max_verts * 16ull;
        const uint64_t tb_b = (uint64_t)desc->max_tris * 12ull;
        if (!check_range(ctrl_buf, ctx->dev, 0u, cb_b) ||
            !check_range(ku_buf, ctx->dev, 0u, ku_b) ||
            !check_range(kv_buf, ctx->dev, 0u, kv_b) ||
            !check_range(verts_buf, ctx->dev, 0u, vb_b) ||
            !check_range(nrms_buf, ctx->dev, 0u, vb_b) ||
            (uvs_buf != nil && !check_range(uvs_buf, ctx->dev, 0u, (uint64_t)desc->max_verts * 8ull)) ||
            !check_range(idx_buf, ctx->dev, 0u, tb_b) ||
            (pdivs_buf != nil && !check_range(pdivs_buf, ctx->dev, 0u, (uint64_t)desc->n_patches * 8ull)) ||
            !check_range(cnt_buf, ctx->dev, 0u, 8ull)) {
            return BM_ERR_ARG;
        }
        const cad_mtl_range outs[6] = {
            {verts_buf, 0u, vb_b},
            {nrms_buf, 0u, vb_b},
            {uvs_buf, 0u, uvs_buf ? (uint64_t)desc->max_verts * 8ull : 0ull},
            {idx_buf, 0u, tb_b},
            {pdivs_buf, 0u, pdivs_buf ? (uint64_t)desc->n_patches * 8ull : 0ull},
            {cnt_buf, 0u, 8ull}};
        const cad_mtl_range ins[3] = {
            {ctrl_buf, 0u, cb_b},
            {ku_buf, 0u, ku_b},
            {kv_buf, 0u, kv_b}};
        if (check_mtl_overlaps(outs, 6u, ins, 3u)) return BM_ERR_ARG;

        const int has_priv =
            is_private_buf(ctrl_buf) || is_private_buf(ku_buf) ||
            is_private_buf(kv_buf) || is_private_buf(verts_buf) ||
            is_private_buf(nrms_buf) || is_private_buf(uvs_buf) ||
            is_private_buf(idx_buf) || is_private_buf(pdivs_buf) ||
            is_private_buf(cnt_buf);
        if (has_priv &&
            (ctx->mode == BM_CAD_CPU || ctx->mode == BM_CAD_HETERO)) {
            return BM_ERR_ARG;
        }

        bm_cad_mode eff = ctx->mode;
        if (eff == BM_CAD_AUTO) {
            eff = (!has_priv && desc->n_patches <= 4u && desc->max_verts <= 4096u)
                      ? BM_CAD_CPU
                      : BM_CAD_GPU;
        }
        if (eff == BM_CAD_CPU) {
            return bm_cpu_cad_surf_tessellate_f32(
                desc, (const float *)ctrl_buf.contents,
                (const float *)ku_buf.contents, (const float *)kv_buf.contents,
                (float *)verts_buf.contents, (float *)nrms_buf.contents,
                uvs_buf ? (float *)uvs_buf.contents : NULL,
                (uint32_t *)idx_buf.contents,
                pdivs_buf ? (uint32_t *)pdivs_buf.contents : NULL,
                (uint32_t *)cnt_buf.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        tess_prep_s pr;
        st = tess_prep(ctx->dev, ctx->sync_sc, desc->n_patches, &pr);
        id<MTLBuffer> sum_sc =
            (st == BM_OK && info != NULL)
                ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull)
                : nil;
        if (st != BM_OK || (info != NULL && sum_sc == nil)) {
            pthread_mutex_unlock(&ctx->lock);
            return st != BM_OK ? st : BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        tess_encode_core(enc, lazy_cache_get(ctx), &pr, desc, ctrl_buf, 0u, ku_buf, 0u,
                         kv_buf, 0u, verts_buf, 0u, nrms_buf, 0u, uvs_buf, 0u,
                         idx_buf, 0u, pdivs_buf, 0u, cnt_buf, 0u, sum_sc, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        if (st == BM_OK) {
            st = flags_status(((const uint32_t *)pr.st_buf.contents)[0]);
        }
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            const uint32_t *stp = (const uint32_t *)pr.st_buf.contents;
            info->gpu_items = desc->n_patches;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
            info->total_verts = stp[2];
            info->total_tris = stp[3];
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Pillar 4: Damped Newton Closest-Point Projection GPU / _encode / HETERO
// ---------------------------------------------------------------------------

typedef struct cp_prep_s {
    id<MTLBuffer> aabbs, seeds, aux_cnt, st_buf, dummy;
    uint32_t sg;
} cp_prep_s;

static bm_status cp_prep(id<MTLDevice> dev, BmCadScratch *sc, uint32_t np,
                         uint32_t sg, cp_prep_s *out)
{
    const uint64_t ab_b = (uint64_t)np * 32ull;
    const uint64_t sd_b = (uint64_t)np * (uint64_t)sg * (uint64_t)sg * 24ull;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, ab_b) || !scratch_add(&tot, sd_b) ||
        !scratch_add(&tot, 192ull)) {
        return BM_ERR_MEMORY;
    }
    out->aabbs = ensure_priv(sc, dev, SC_P_0, ab_b);
    out->seeds = ensure_priv(sc, dev, SC_P_1, sd_b);
    out->aux_cnt = ensure_sh(sc, dev, SC_S_AUX, 64ull);
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    out->sg = sg;
    if (out->aabbs == nil || out->seeds == nil || out->aux_cnt == nil ||
        out->st_buf == nil || out->dummy == nil) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static void cp_encode_core(
    id<MTLComputeCommandEncoder> enc, cad_gpu_cache *c, const cp_prep_s *pr,
    const bm_cad_closest_desc *desc, uint32_t count, int do_val,
    id<MTLBuffer> ctrl_buf, size_t ctrl_off, id<MTLBuffer> ku_buf,
    size_t ku_off, id<MTLBuffer> kv_buf, size_t kv_off, id<MTLBuffer> q_buf,
    size_t q_off, id<MTLBuffer> pid_buf, size_t pid_off, id<MTLBuffer> uv_buf,
    size_t uv_off, id<MTLBuffer> pos_buf, size_t pos_off, id<MTLBuffer> nrm_buf,
    size_t nrm_off, id<MTLBuffer> pout_buf, size_t pout_off,
    id<MTLBuffer> it_buf, size_t it_off, id<MTLBuffer> sum_buf, size_t sum_off)
{
    enc_zero_u32(enc, c, pr->st_buf, 1u);
    enc_zero_u32(enc, c, pr->aux_cnt, 1u);
    if (do_val) {
        enc_val_patches(enc, c, pr->st_buf, desc->n_patches, desc->nu_ctrl,
                        desc->nv_ctrl, desc->deg_u, desc->deg_v, desc->flags,
                        ctrl_buf, ctrl_off, ku_buf, ku_off, kv_buf, kv_off);
    }
    const uint32_t max_it = desc->max_iters == 0u ? 20u : desc->max_iters;
    const float tol = desc->tol == 0.0f ? 1.0e-6f : desc->tol;
    uint32_t om = 0u;
    if (pid_buf != nil) om |= 1u;
    if (nrm_buf != nil) om |= 2u;
    if (pout_buf != nil) om |= 4u;
    if (it_buf != nil) om |= 8u;
    cad_cp_p p = {desc->n_patches, desc->nu_ctrl, desc->nv_ctrl, desc->deg_u,
                  desc->deg_v,     count,         pr->sg,        max_it,
                  tol,             desc->flags,   om,            0u};

    [enc setComputePipelineState:c->pso[K_CP_PRECOMPUTE]];
    [enc setBuffer:ctrl_buf offset:ctrl_off atIndex:0];
    [enc setBuffer:ku_buf offset:ku_off atIndex:1];
    [enc setBuffer:kv_buf offset:kv_off atIndex:2];
    [enc setBuffer:pr->aabbs offset:0u atIndex:3];
    [enc setBuffer:pr->seeds offset:0u atIndex:4];
    [enc setBuffer:pr->st_buf offset:0u atIndex:5];
    [enc setBytes:&p length:sizeof p atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(desc->n_patches, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];

    const int cp_pso =
        (desc->deg_u == 3u && desc->deg_v == 3u) ? K_CP_SOLVE_P3 : K_CP_SOLVE;
    [enc setComputePipelineState:c->pso[cp_pso]];
    [enc setBuffer:ctrl_buf offset:ctrl_off atIndex:0];
    [enc setBuffer:ku_buf offset:ku_off atIndex:1];
    [enc setBuffer:kv_buf offset:kv_off atIndex:2];
    [enc setBuffer:q_buf offset:q_off atIndex:3];
    [enc setBuffer:(pid_buf ? pid_buf : pr->dummy) offset:(pid_buf ? pid_off : 0u) atIndex:4];
    [enc setBuffer:pr->aabbs offset:0u atIndex:5];
    [enc setBuffer:pr->seeds offset:0u atIndex:6];
    [enc setBuffer:uv_buf offset:uv_off atIndex:7];
    [enc setBuffer:pos_buf offset:pos_off atIndex:8];
    [enc setBuffer:(nrm_buf ? nrm_buf : pr->dummy) offset:(nrm_buf ? nrm_off : 0u) atIndex:9];
    [enc setBuffer:(pout_buf ? pout_buf : pr->dummy) offset:(pout_buf ? pout_off : 0u) atIndex:10];
    [enc setBuffer:(it_buf ? it_buf : pr->dummy) offset:(it_buf ? it_off : 0u) atIndex:11];
    [enc setBuffer:pr->aux_cnt offset:0u atIndex:12];
    [enc setBuffer:pr->st_buf offset:0u atIndex:13];
    [enc setBytes:&p length:sizeof p atIndex:14];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(count, CAD_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];

    if (sum_buf != nil) {
        cad_sum_p sp = {count, 0u, 0u, 0u};
        enc_summary(enc, c, pr->dummy, pos_buf, pos_off, nil, 0u, nil, 0u,
                    pr->aux_cnt, pr->st_buf, sum_buf, sum_off, sp);
    }
}

bm_status bm_gpu_cad_closest_point_f32_encode(
    bm_gpu_cad *ctx, void *cb_ptr, const bm_cad_closest_desc *desc,
    void *ctrl_ptr, size_t ctrl_off, void *ku_ptr, size_t ku_off, void *kv_ptr,
    size_t kv_off, void *q_ptr, size_t q_off, void *pid_ptr, size_t pid_off,
    void *uv_ptr, size_t uv_off, void *pos_ptr, size_t pos_off, void *nrm_ptr,
    size_t nrm_off, void *pout_ptr, size_t pout_off, void *it_ptr,
    size_t it_off, void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || ctrl_ptr == NULL ||
        ku_ptr == NULL || kv_ptr == NULL || q_ptr == NULL || uv_ptr == NULL ||
        pos_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_closest_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> ctrl_buf = (__bridge id<MTLBuffer>)ctrl_ptr;
        id<MTLBuffer> ku_buf = (__bridge id<MTLBuffer>)ku_ptr;
        id<MTLBuffer> kv_buf = (__bridge id<MTLBuffer>)kv_ptr;
        id<MTLBuffer> q_buf = (__bridge id<MTLBuffer>)q_ptr;
        id<MTLBuffer> pid_buf = (__bridge id<MTLBuffer>)pid_ptr;
        id<MTLBuffer> uv_buf = (__bridge id<MTLBuffer>)uv_ptr;
        id<MTLBuffer> pos_buf = (__bridge id<MTLBuffer>)pos_ptr;
        id<MTLBuffer> nrm_buf = (__bridge id<MTLBuffer>)nrm_ptr;
        id<MTLBuffer> pout_buf = (__bridge id<MTLBuffer>)pout_ptr;
        id<MTLBuffer> it_buf = (__bridge id<MTLBuffer>)it_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t nq = desc->n_queries;
        const uint64_t nk_sets =
            (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1ull : desc->n_patches;
        const uint64_t cb_b =
            (uint64_t)desc->n_patches * desc->nu_ctrl * desc->nv_ctrl * 16ull;
        const uint64_t ku_b = nk_sets * (desc->nu_ctrl + desc->deg_u + 1u) * 4ull;
        const uint64_t kv_b = nk_sets * (desc->nv_ctrl + desc->deg_v + 1u) * 4ull;
        if (!check_range(ctrl_buf, ctx->dev, ctrl_off, cb_b) ||
            !check_range(ku_buf, ctx->dev, ku_off, ku_b) ||
            !check_range(kv_buf, ctx->dev, kv_off, kv_b) ||
            !check_range(q_buf, ctx->dev, q_off, nq * 16ull) ||
            (pid_buf != nil && !check_range(pid_buf, ctx->dev, pid_off, nq * 4ull)) ||
            !check_range(uv_buf, ctx->dev, uv_off, nq * 8ull) ||
            !check_range(pos_buf, ctx->dev, pos_off, nq * 16ull) ||
            (nrm_buf != nil && !check_range(nrm_buf, ctx->dev, nrm_off, nq * 16ull)) ||
            (pout_buf != nil && !check_range(pout_buf, ctx->dev, pout_off, nq * 4ull)) ||
            (it_buf != nil && !check_range(it_buf, ctx->dev, it_off, nq * 4ull)) ||
            (sum_buf != nil && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const cad_mtl_range outs[6] = {
            {uv_buf, uv_off, nq * 8ull},
            {pos_buf, pos_off, nq * 16ull},
            {nrm_buf, nrm_off, nrm_buf ? nq * 16ull : 0ull},
            {pout_buf, pout_off, pout_buf ? nq * 4ull : 0ull},
            {it_buf, it_off, it_buf ? nq * 4ull : 0ull},
            {sum_buf, sum_off, sum_buf ? 16ull : 0ull}};
        const cad_mtl_range ins[5] = {
            {ctrl_buf, ctrl_off, cb_b},
            {ku_buf, ku_off, ku_b},
            {kv_buf, kv_off, kv_b},
            {q_buf, q_off, nq * 16ull},
            {pid_buf, pid_off, pid_buf ? nq * 4ull : 0ull}};
        if (check_mtl_overlaps(outs, 6u, ins, 5u)) return BM_ERR_ARG;

        BmCadScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        cp_prep_s pr;
        st = cp_prep(ctx->dev, sc, desc->n_patches,
                     desc->seed_grid == 0u ? 5u : desc->seed_grid, &pr);
        if (st != BM_OK) {
            [ctx->enc_pool recycle:sc];
            return st;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        cp_encode_core(enc, lazy_cache_get(ctx), &pr, desc, desc->n_queries, 1, ctrl_buf,
                       ctrl_off, ku_buf, ku_off, kv_buf, kv_off, q_buf, q_off,
                       pid_buf, pid_off, uv_buf, uv_off, pos_buf, pos_off,
                       nrm_buf, nrm_off, pout_buf, pout_off, it_buf, it_off,
                       sum_buf, sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_cad_closest_point_f32(
    bm_gpu_cad *ctx, const bm_cad_closest_desc *desc, void *ctrl_ptr,
    void *ku_ptr, void *kv_ptr, void *q_ptr, void *pid_ptr, void *uv_ptr,
    void *pos_ptr, void *nrm_ptr, void *pout_ptr, void *it_ptr,
    const bm_cad_params *params, bm_cad_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || ctrl_ptr == NULL || ku_ptr == NULL ||
        kv_ptr == NULL || q_ptr == NULL || uv_ptr == NULL || pos_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_params_check(params);
    if (st != BM_OK) return st;
    st = bm_cad_closest_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> ctrl_buf = (__bridge id<MTLBuffer>)ctrl_ptr;
        id<MTLBuffer> ku_buf = (__bridge id<MTLBuffer>)ku_ptr;
        id<MTLBuffer> kv_buf = (__bridge id<MTLBuffer>)kv_ptr;
        id<MTLBuffer> q_buf = (__bridge id<MTLBuffer>)q_ptr;
        id<MTLBuffer> pid_buf = (__bridge id<MTLBuffer>)pid_ptr;
        id<MTLBuffer> uv_buf = (__bridge id<MTLBuffer>)uv_ptr;
        id<MTLBuffer> pos_buf = (__bridge id<MTLBuffer>)pos_ptr;
        id<MTLBuffer> nrm_buf = (__bridge id<MTLBuffer>)nrm_ptr;
        id<MTLBuffer> pout_buf = (__bridge id<MTLBuffer>)pout_ptr;
        id<MTLBuffer> it_buf = (__bridge id<MTLBuffer>)it_ptr;

        const uint64_t nq = desc->n_queries;
        const uint64_t nk_sets =
            (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1ull : desc->n_patches;
        const uint64_t cb_b =
            (uint64_t)desc->n_patches * desc->nu_ctrl * desc->nv_ctrl * 16ull;
        const uint64_t ku_b = nk_sets * (desc->nu_ctrl + desc->deg_u + 1u) * 4ull;
        const uint64_t kv_b = nk_sets * (desc->nv_ctrl + desc->deg_v + 1u) * 4ull;
        if (!check_range(ctrl_buf, ctx->dev, 0u, cb_b) ||
            !check_range(ku_buf, ctx->dev, 0u, ku_b) ||
            !check_range(kv_buf, ctx->dev, 0u, kv_b) ||
            !check_range(q_buf, ctx->dev, 0u, nq * 16ull) ||
            (pid_buf != nil && !check_range(pid_buf, ctx->dev, 0u, nq * 4ull)) ||
            !check_range(uv_buf, ctx->dev, 0u, nq * 8ull) ||
            !check_range(pos_buf, ctx->dev, 0u, nq * 16ull) ||
            (nrm_buf != nil && !check_range(nrm_buf, ctx->dev, 0u, nq * 16ull)) ||
            (pout_buf != nil && !check_range(pout_buf, ctx->dev, 0u, nq * 4ull)) ||
            (it_buf != nil && !check_range(it_buf, ctx->dev, 0u, nq * 4ull))) {
            return BM_ERR_ARG;
        }
        const cad_mtl_range outs[5] = {
            {uv_buf, 0u, nq * 8ull},
            {pos_buf, 0u, nq * 16ull},
            {nrm_buf, 0u, nrm_buf ? nq * 16ull : 0ull},
            {pout_buf, 0u, pout_buf ? nq * 4ull : 0ull},
            {it_buf, 0u, it_buf ? nq * 4ull : 0ull}};
        const cad_mtl_range ins[5] = {
            {ctrl_buf, 0u, cb_b},
            {ku_buf, 0u, ku_b},
            {kv_buf, 0u, kv_b},
            {q_buf, 0u, nq * 16ull},
            {pid_buf, 0u, pid_buf ? nq * 4ull : 0ull}};
        if (check_mtl_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

        const int has_priv =
            is_private_buf(ctrl_buf) || is_private_buf(ku_buf) ||
            is_private_buf(kv_buf) || is_private_buf(q_buf) ||
            is_private_buf(pid_buf) || is_private_buf(uv_buf) ||
            is_private_buf(pos_buf) || is_private_buf(nrm_buf) ||
            is_private_buf(pout_buf) || is_private_buf(it_buf);
        if (has_priv &&
            (ctx->mode == BM_CAD_CPU || ctx->mode == BM_CAD_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t work = nq * desc->n_patches * 64ull;
        const uint32_t nt = resolve_threads(params, work);
        bm_cad_mode eff = ctx->mode;
        if (eff == BM_CAD_AUTO) {
            eff = (!has_priv && work < 400000ull) ? BM_CAD_CPU : BM_CAD_GPU;
        }
        const uint64_t step = 32ull;
        if (eff == BM_CAD_HETERO && nq <= step) {
            eff = work < 400000ull ? BM_CAD_CPU : BM_CAD_GPU;
        }

        if (eff == BM_CAD_CPU) {
            return bm_cpu_cad_closest_point_f32(
                desc, (const float *)ctrl_buf.contents,
                (const float *)ku_buf.contents, (const float *)kv_buf.contents,
                (const float *)q_buf.contents,
                pid_buf ? (const uint32_t *)pid_buf.contents : NULL,
                (float *)uv_buf.contents, (float *)pos_buf.contents,
                nrm_buf ? (float *)nrm_buf.contents : NULL,
                pout_buf ? (uint32_t *)pout_buf.contents : NULL,
                it_buf ? (uint32_t *)it_buf.contents : NULL, params, info);
        }

        const uint32_t sg = desc->seed_grid == 0u ? 5u : desc->seed_grid;
        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_CAD_HETERO) {
            const float *ctrl_p = (const float *)ctrl_buf.contents;
            const float *ku_p = (const float *)ku_buf.contents;
            const float *kv_p = (const float *)kv_buf.contents;
            const float *q_p = (const float *)q_buf.contents;
            st = bm_cad_validate_patches(desc->n_patches, desc->nu_ctrl,
                                         desc->nv_ctrl, desc->deg_u,
                                         desc->deg_v, desc->flags, ctrl_p, ku_p,
                                         kv_p);
            if (st != BM_OK) {
                if (st != BM_ERR_NONFINITE) {
                    for (uint32_t k = 0u; k < desc->n_queries; k++) {
                        const float *qp = q_p + (size_t)k * 4u;
                        if (!isfinite(qp[0]) || !isfinite(qp[1]) ||
                            !isfinite(qp[2])) {
                            st = BM_ERR_NONFINITE;
                            break;
                        }
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t key =
                mix_key(CAD_OP_CP, ((uint64_t)desc->n_patches << 32) | sg, nq,
                        ((uint64_t)nt << 1) | (info != NULL ? 1ull : 0ull));
            const int cal_wait = hetero_want_cal_wait(ctx, CAD_OP_CP, key);
            const double frac = hetero_choose_frac(ctx, CAD_OP_CP, key);
            uint64_t split = choose_gpu_items(nq, frac, step);
            if (split != 0ull && hetero_alone_probe_due(ctx, CAD_OP_CP, key)) {
                split = 0ull;
            }
            if (split == 0ull) {
                const uint64_t ct0 = bm_cpu_now_ns();
                st = bm_cpu_cad_closest_point_f32(
                    desc, ctrl_p, ku_p, kv_p, q_p,
                    pid_buf ? (const uint32_t *)pid_buf.contents : NULL,
                    (float *)uv_buf.contents, (float *)pos_buf.contents,
                    nrm_buf ? (float *)nrm_buf.contents : NULL,
                    pout_buf ? (uint32_t *)pout_buf.contents : NULL,
                    it_buf ? (uint32_t *)it_buf.contents : NULL, params, info);
                const uint64_t ct1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, CAD_OP_CP, key, (double)work,
                                           ct1 - ct0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            cp_prep_s pr;
            st = cp_prep(ctx->dev, ctx->sync_sc, desc->n_patches, sg, &pr);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            cp_encode_core(enc, lazy_cache_get(ctx), &pr, desc, (uint32_t)split, 0,
                           ctrl_buf, 0u, ku_buf, 0u, kv_buf, 0u, q_buf, 0u,
                           pid_buf, 0u, uv_buf, 0u, pos_buf, 0u, nrm_buf, 0u,
                           pout_buf, 0u, it_buf, 0u, nil, 0u);
            [enc endEncoding];

            const uint64_t tw0 = bm_cpu_now_ns();
            const int need_ts = cal_wait || (info != NULL);
            const uint64_t sig = need_ts ? 0ull : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];

            const uint64_t ct0 = bm_cpu_now_ns();
            uint32_t c_conv = 0u;
            bm_status cst = bm_cad_cpu_closest_point_range(
                desc, ctrl_p, ku_p, kv_p, q_p,
                pid_buf ? (const uint32_t *)pid_buf.contents : NULL,
                (uint32_t)split, desc->n_queries, (float *)uv_buf.contents,
                (float *)pos_buf.contents,
                nrm_buf ? (float *)nrm_buf.contents : NULL,
                pout_buf ? (uint32_t *)pout_buf.contents : NULL,
                it_buf ? (uint32_t *)it_buf.contents : NULL, nt, &c_conv);
            const uint64_t cpu_ns = bm_cpu_now_ns() - ct0;

            double gns = 0.0;
            bm_status gst = BM_OK;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                    gns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                }
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst != BM_OK) [cb waitUntilCompleted];
                else if (cb.status == MTLCommandBufferStatusError) gst = BM_ERR_GPU;
            }
            if (gst == BM_OK) {
                gst = flags_status(((const uint32_t *)pr.st_buf.contents)[0]);
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            st = merge_err(gst, cst);
            if (st == BM_OK) {
                hetero_record_split(ctx, CAD_OP_CP, key, (double)work, split,
                                    nq, (uint64_t)gns, cpu_ns, wall_ns, need_ts);
            }
            const uint32_t g_conv = ((const uint32_t *)pr.aux_cnt.contents)[0];
            pthread_mutex_unlock(&ctx->lock);
            if (st != BM_OK) return st;
            if (info != NULL) {
                info->gpu_items = split;
                info->cpu_items = nq - split;
                info->gpu_ns = gns;
                info->hit_or_conv_count = g_conv + c_conv;
                host_vec4_stats((const float *)pos_buf.contents,
                                desc->n_queries, &info->output_rms,
                                &info->output_peak);
            }
            return BM_OK;
        }

        // Pure GPU path
        cp_prep_s pr;
        st = cp_prep(ctx->dev, ctx->sync_sc, desc->n_patches, sg, &pr);
        id<MTLBuffer> sum_sc =
            (st == BM_OK && info != NULL)
                ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull)
                : nil;
        if (st != BM_OK || (info != NULL && sum_sc == nil)) {
            pthread_mutex_unlock(&ctx->lock);
            return st != BM_OK ? st : BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        cp_encode_core(enc, lazy_cache_get(ctx), &pr, desc, desc->n_queries, 1, ctrl_buf,
                       0u, ku_buf, 0u, kv_buf, 0u, q_buf, 0u, pid_buf, 0u,
                       uv_buf, 0u, pos_buf, 0u, nrm_buf, 0u, pout_buf, 0u,
                       it_buf, 0u, sum_sc, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        if (st == BM_OK) {
            st = flags_status(((const uint32_t *)pr.st_buf.contents)[0]);
        }
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            info->gpu_items = nq;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
            info->hit_or_conv_count = ((const uint32_t *)pr.aux_cnt.contents)[0];
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Pillar 5: Direct Analytical Ray-NURBS Intersection GPU / _encode / HETERO
// ---------------------------------------------------------------------------

typedef struct ray_prep_s {
    id<MTLBuffer> p_boxes, s_boxes, order, nodes, st_buf, dummy;
    uint32_t sg, n_nodes;
} ray_prep_s;

static bm_status ray_prep(id<MTLDevice> dev, BmCadScratch *sc, uint32_t np,
                          uint32_t sg, ray_prep_s *out)
{
    const uint32_t nn = np > 1u ? (np - 1u) : 1u;
    const uint64_t pb_b = (uint64_t)np * 32ull;
    const uint64_t sb_b = (uint64_t)np * (uint64_t)sg * (uint64_t)sg * 32ull;
    const uint64_t or_b = (uint64_t)np * 4ull;
    const uint64_t nd_b = (uint64_t)nn * 64ull;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, pb_b) || !scratch_add(&tot, sb_b) ||
        !scratch_add(&tot, or_b) || !scratch_add(&tot, nd_b) ||
        !scratch_add(&tot, 128ull)) {
        return BM_ERR_MEMORY;
    }
    out->p_boxes = ensure_priv(sc, dev, SC_P_0, pb_b);
    out->s_boxes = ensure_priv(sc, dev, SC_P_1, sb_b);
    out->order = ensure_priv(sc, dev, SC_P_2, or_b);
    out->nodes = ensure_priv(sc, dev, SC_P_3, nd_b);
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    out->sg = sg;
    out->n_nodes = nn;
    if (out->p_boxes == nil || out->s_boxes == nil || out->order == nil ||
        out->nodes == nil || out->st_buf == nil || out->dummy == nil) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static void ray_encode_core(
    id<MTLComputeCommandEncoder> enc, cad_gpu_cache *c, const ray_prep_s *pr,
    const bm_cad_ray_desc *desc, uint32_t count, int do_val,
    id<MTLBuffer> ctrl_buf, size_t ctrl_off, id<MTLBuffer> ku_buf,
    size_t ku_off, id<MTLBuffer> kv_buf, size_t kv_off, id<MTLBuffer> rays_buf,
    size_t rays_off, id<MTLBuffer> hits_buf, size_t hits_off,
    id<MTLBuffer> sum_buf, size_t sum_off)
{
    enc_zero_u32(enc, c, pr->st_buf, 1u);
    if (do_val) {
        enc_val_patches(enc, c, pr->st_buf, desc->n_patches, desc->nu_ctrl,
                        desc->nv_ctrl, desc->deg_u, desc->deg_v, desc->flags,
                        ctrl_buf, ctrl_off, ku_buf, ku_off, kv_buf, kv_off);
    }
    const uint32_t max_it = desc->max_iters == 0u ? 20u : desc->max_iters;
    const float tol = desc->tol == 0.0f ? 1.0e-5f : desc->tol;
    cad_ray_p p = {desc->n_patches, desc->nu_ctrl, desc->nv_ctrl, desc->deg_u,
                   desc->deg_v,     count,         pr->sg,        max_it,
                   tol,             desc->flags,   pr->n_nodes,   0u};

    [enc setComputePipelineState:c->pso[K_RAY_PRECOMPUTE]];
    [enc setBuffer:ctrl_buf offset:ctrl_off atIndex:0];
    [enc setBuffer:ku_buf offset:ku_off atIndex:1];
    [enc setBuffer:kv_buf offset:kv_off atIndex:2];
    [enc setBuffer:pr->p_boxes offset:0u atIndex:3];
    [enc setBuffer:pr->s_boxes offset:0u atIndex:4];
    [enc setBuffer:pr->st_buf offset:0u atIndex:5];
    [enc setBytes:&p length:sizeof p atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(desc->n_patches, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_RAY_BUILD_BVH]];
    [enc setBuffer:pr->p_boxes offset:0u atIndex:0];
    [enc setBuffer:pr->order offset:0u atIndex:1];
    [enc setBuffer:pr->nodes offset:0u atIndex:2];
    [enc setBuffer:pr->st_buf offset:0u atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    const int r_pso =
        (desc->deg_u == 3u && desc->deg_v == 3u) ? K_RAY_TRACE_P3 : K_RAY_TRACE;
    [enc setComputePipelineState:c->pso[r_pso]];
    [enc setBuffer:ctrl_buf offset:ctrl_off atIndex:0];
    [enc setBuffer:ku_buf offset:ku_off atIndex:1];
    [enc setBuffer:kv_buf offset:kv_off atIndex:2];
    [enc setBuffer:rays_buf offset:rays_off atIndex:3];
    [enc setBuffer:pr->nodes offset:0u atIndex:4];
    [enc setBuffer:pr->s_boxes offset:0u atIndex:5];
    [enc setBuffer:hits_buf offset:hits_off atIndex:6];
    [enc setBuffer:pr->st_buf offset:0u atIndex:7];
    [enc setBytes:&p length:sizeof p atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(count, CAD_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];

    if (sum_buf != nil) {
        cad_sum_p sp = {count, 2u, 0u, 0u};
        enc_summary(enc, c, pr->dummy, nil, 0u, hits_buf, hits_off, nil, 0u,
                    pr->dummy, pr->st_buf, sum_buf, sum_off, sp);
    }
}

bm_status bm_gpu_cad_ray_nurbs_f32_encode(
    bm_gpu_cad *ctx, void *cb_ptr, const bm_cad_ray_desc *desc, void *ctrl_ptr,
    size_t ctrl_off, void *ku_ptr, size_t ku_off, void *kv_ptr, size_t kv_off,
    void *rays_ptr, size_t rays_off, void *hits_ptr, size_t hits_off,
    void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || ctrl_ptr == NULL ||
        ku_ptr == NULL || kv_ptr == NULL || rays_ptr == NULL ||
        hits_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_ray_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> ctrl_buf = (__bridge id<MTLBuffer>)ctrl_ptr;
        id<MTLBuffer> ku_buf = (__bridge id<MTLBuffer>)ku_ptr;
        id<MTLBuffer> kv_buf = (__bridge id<MTLBuffer>)kv_ptr;
        id<MTLBuffer> rays_buf = (__bridge id<MTLBuffer>)rays_ptr;
        id<MTLBuffer> hits_buf = (__bridge id<MTLBuffer>)hits_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t nr = desc->n_rays;
        const uint64_t nk_sets =
            (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1ull : desc->n_patches;
        const uint64_t cb_b =
            (uint64_t)desc->n_patches * desc->nu_ctrl * desc->nv_ctrl * 16ull;
        const uint64_t ku_b = nk_sets * (desc->nu_ctrl + desc->deg_u + 1u) * 4ull;
        const uint64_t kv_b = nk_sets * (desc->nv_ctrl + desc->deg_v + 1u) * 4ull;
        const uint64_t rb_b = nr * sizeof(bm_cad_ray);
        const uint64_t hb_b = nr * sizeof(bm_cad_ray_hit);
        if (!check_range(ctrl_buf, ctx->dev, ctrl_off, cb_b) ||
            !check_range(ku_buf, ctx->dev, ku_off, ku_b) ||
            !check_range(kv_buf, ctx->dev, kv_off, kv_b) ||
            !check_range(rays_buf, ctx->dev, rays_off, rb_b) ||
            !check_range(hits_buf, ctx->dev, hits_off, hb_b) ||
            (sum_buf != nil && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const cad_mtl_range outs[2] = {
            {hits_buf, hits_off, hb_b},
            {sum_buf, sum_off, sum_buf ? 16ull : 0ull}};
        const cad_mtl_range ins[4] = {
            {ctrl_buf, ctrl_off, cb_b},
            {ku_buf, ku_off, ku_b},
            {kv_buf, kv_off, kv_b},
            {rays_buf, rays_off, rb_b}};
        if (check_mtl_overlaps(outs, 2u, ins, 4u)) return BM_ERR_ARG;

        BmCadScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        ray_prep_s pr;
        st = ray_prep(ctx->dev, sc, desc->n_patches,
                      desc->sub_grid == 0u ? 4u : desc->sub_grid, &pr);
        if (st != BM_OK) {
            [ctx->enc_pool recycle:sc];
            return st;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        ray_encode_core(enc, lazy_cache_get(ctx), &pr, desc, desc->n_rays, 1, ctrl_buf,
                        ctrl_off, ku_buf, ku_off, kv_buf, kv_off, rays_buf,
                        rays_off, hits_buf, hits_off, sum_buf, sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_cad_ray_nurbs_f32(bm_gpu_cad *ctx, const bm_cad_ray_desc *desc,
                                   void *ctrl_ptr, void *ku_ptr, void *kv_ptr,
                                   void *rays_ptr, void *hits_ptr,
                                   const bm_cad_params *params,
                                   bm_cad_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || ctrl_ptr == NULL || ku_ptr == NULL ||
        kv_ptr == NULL || rays_ptr == NULL || hits_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_params_check(params);
    if (st != BM_OK) return st;
    st = bm_cad_ray_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> ctrl_buf = (__bridge id<MTLBuffer>)ctrl_ptr;
        id<MTLBuffer> ku_buf = (__bridge id<MTLBuffer>)ku_ptr;
        id<MTLBuffer> kv_buf = (__bridge id<MTLBuffer>)kv_ptr;
        id<MTLBuffer> rays_buf = (__bridge id<MTLBuffer>)rays_ptr;
        id<MTLBuffer> hits_buf = (__bridge id<MTLBuffer>)hits_ptr;

        const uint64_t nr = desc->n_rays;
        const uint64_t nk_sets =
            (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1ull : desc->n_patches;
        const uint64_t cb_b =
            (uint64_t)desc->n_patches * desc->nu_ctrl * desc->nv_ctrl * 16ull;
        const uint64_t ku_b = nk_sets * (desc->nu_ctrl + desc->deg_u + 1u) * 4ull;
        const uint64_t kv_b = nk_sets * (desc->nv_ctrl + desc->deg_v + 1u) * 4ull;
        const uint64_t rb_b = nr * sizeof(bm_cad_ray);
        const uint64_t hb_b = nr * sizeof(bm_cad_ray_hit);
        if (!check_range(ctrl_buf, ctx->dev, 0u, cb_b) ||
            !check_range(ku_buf, ctx->dev, 0u, ku_b) ||
            !check_range(kv_buf, ctx->dev, 0u, kv_b) ||
            !check_range(rays_buf, ctx->dev, 0u, rb_b) ||
            !check_range(hits_buf, ctx->dev, 0u, hb_b)) {
            return BM_ERR_ARG;
        }
        const cad_mtl_range outs[1] = {{hits_buf, 0u, hb_b}};
        const cad_mtl_range ins[4] = {
            {ctrl_buf, 0u, cb_b},
            {ku_buf, 0u, ku_b},
            {kv_buf, 0u, kv_b},
            {rays_buf, 0u, rb_b}};
        if (check_mtl_overlaps(outs, 1u, ins, 4u)) return BM_ERR_ARG;

        const int has_priv =
            is_private_buf(ctrl_buf) || is_private_buf(ku_buf) ||
            is_private_buf(kv_buf) || is_private_buf(rays_buf) ||
            is_private_buf(hits_buf);
        if (has_priv &&
            (ctx->mode == BM_CAD_CPU || ctx->mode == BM_CAD_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t work = nr * 256ull;
        const uint32_t nt = resolve_threads(params, work);
        bm_cad_mode eff = ctx->mode;
        if (eff == BM_CAD_AUTO) {
            eff = (!has_priv && work < 400000ull) ? BM_CAD_CPU : BM_CAD_GPU;
        }
        const uint64_t step = 8ull; // 8 * 48B = 384B = 3 * 128B cache lines
        if (eff == BM_CAD_HETERO && nr <= step) {
            eff = work < 400000ull ? BM_CAD_CPU : BM_CAD_GPU;
        }

        if (eff == BM_CAD_CPU) {
            return bm_cpu_cad_ray_nurbs_f32(
                desc, (const float *)ctrl_buf.contents,
                (const float *)ku_buf.contents, (const float *)kv_buf.contents,
                (const bm_cad_ray *)rays_buf.contents,
                (bm_cad_ray_hit *)hits_buf.contents, params, info);
        }

        const uint32_t sg = desc->sub_grid == 0u ? 4u : desc->sub_grid;
        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_CAD_HETERO) {
            const float *ctrl_p = (const float *)ctrl_buf.contents;
            const float *ku_p = (const float *)ku_buf.contents;
            const float *kv_p = (const float *)kv_buf.contents;
            const bm_cad_ray *rays_p = (const bm_cad_ray *)rays_buf.contents;
            st = bm_cad_validate_patches(desc->n_patches, desc->nu_ctrl,
                                         desc->nv_ctrl, desc->deg_u,
                                         desc->deg_v, desc->flags, ctrl_p, ku_p,
                                         kv_p);
            if (st != BM_OK) {
                if (st != BM_ERR_NONFINITE) {
                    for (uint32_t r = 0u; r < desc->n_rays; r++) {
                        const bm_cad_ray *rp = &rays_p[r];
                        if (!isfinite(rp->org[0]) || !isfinite(rp->org[1]) ||
                            !isfinite(rp->org[2]) || !isfinite(rp->dir[0]) ||
                            !isfinite(rp->dir[1]) || !isfinite(rp->dir[2]) ||
                            !isfinite(rp->tmin) || !isfinite(rp->tmax)) {
                            st = BM_ERR_NONFINITE;
                            break;
                        }
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t key =
                mix_key(CAD_OP_RAY, ((uint64_t)desc->n_patches << 32) | sg, nr,
                        ((uint64_t)nt << 1) | (info != NULL ? 1ull : 0ull));
            const int cal_wait = hetero_want_cal_wait(ctx, CAD_OP_RAY, key);
            const double frac = hetero_choose_frac(ctx, CAD_OP_RAY, key);
            uint64_t split = choose_gpu_items(nr, frac, step);
            if (split != 0ull && hetero_alone_probe_due(ctx, CAD_OP_RAY, key)) {
                split = 0ull;
            }
            if (split == 0ull) {
                const uint64_t ct0 = bm_cpu_now_ns();
                st = bm_cpu_cad_ray_nurbs_f32(
                    desc, ctrl_p, ku_p, kv_p, rays_p,
                    (bm_cad_ray_hit *)hits_buf.contents, params, info);
                const uint64_t ct1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, CAD_OP_RAY, key, (double)work,
                                           ct1 - ct0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            ray_prep_s pr;
            st = ray_prep(ctx->dev, ctx->sync_sc, desc->n_patches, sg, &pr);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            ray_encode_core(enc, lazy_cache_get(ctx), &pr, desc, (uint32_t)split, 0,
                            ctrl_buf, 0u, ku_buf, 0u, kv_buf, 0u, rays_buf, 0u,
                            hits_buf, 0u, nil, 0u);
            [enc endEncoding];

            const uint64_t tw0 = bm_cpu_now_ns();
            const int need_ts = cal_wait || (info != NULL);
            const uint64_t sig = need_ts ? 0ull : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];

            const uint64_t ct0 = bm_cpu_now_ns();
            uint32_t c_hits = 0u;
            bm_status cst = bm_cad_cpu_ray_nurbs_range(
                desc, ctrl_p, ku_p, kv_p, rays_p, (uint32_t)split, desc->n_rays,
                (bm_cad_ray_hit *)hits_buf.contents, nt, &c_hits);
            const uint64_t cpu_ns = bm_cpu_now_ns() - ct0;

            double gns = 0.0;
            bm_status gst = BM_OK;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) gst = BM_ERR_GPU;
                else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                    gns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                }
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst != BM_OK) [cb waitUntilCompleted];
                else if (cb.status == MTLCommandBufferStatusError) gst = BM_ERR_GPU;
            }
            if (gst == BM_OK) {
                gst = flags_status(((const uint32_t *)pr.st_buf.contents)[0]);
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            st = merge_err(gst, cst);
            if (st == BM_OK) {
                hetero_record_split(ctx, CAD_OP_RAY, key, (double)work, split,
                                    nr, (uint64_t)gns, cpu_ns, wall_ns, need_ts);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st != BM_OK) return st;
            if (info != NULL) {
                info->gpu_items = split;
                info->cpu_items = nr - split;
                info->gpu_ns = gns;
                host_ray_stats((const bm_cad_ray_hit *)hits_buf.contents,
                               desc->n_rays, &info->hit_or_conv_count,
                               &info->output_rms, &info->output_peak);
            }
            return BM_OK;
        }

        // Pure GPU path
        ray_prep_s pr;
        st = ray_prep(ctx->dev, ctx->sync_sc, desc->n_patches, sg, &pr);
        id<MTLBuffer> sum_sc =
            (st == BM_OK && info != NULL)
                ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull)
                : nil;
        if (st != BM_OK || (info != NULL && sum_sc == nil)) {
            pthread_mutex_unlock(&ctx->lock);
            return st != BM_OK ? st : BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        ray_encode_core(enc, lazy_cache_get(ctx), &pr, desc, desc->n_rays, 1, ctrl_buf,
                        0u, ku_buf, 0u, kv_buf, 0u, rays_buf, 0u, hits_buf, 0u,
                        sum_sc, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        if (st == BM_OK) {
            st = flags_status(((const uint32_t *)pr.st_buf.contents)[0]);
        }
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            info->gpu_items = nr;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
            info->hit_or_conv_count = (uint32_t)sm[2];
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Pillar 6: Single-CB CSG SDF + 8x8x4 Block-Order Marching Cubes GPU / _encode
// ---------------------------------------------------------------------------

typedef struct csg_prep_s {
    id<MTLBuffer> sdf_sc, cell_meta, blk_v, blk_t, blk_v_off, blk_t_off,
        blk_a_off, act_blks, sb_v, sb_t, sb_a, ind;
    id<MTLBuffer> st_buf, dummy;
    uint32_t nbx, nby, nbz, n_blk, n_scan_blks;
} csg_prep_s;

static bm_status csg_prep(id<MTLDevice> dev, BmCadScratch *sc,
                          const bm_cad_csg_desc *desc, int need_sdf_sc,
                          csg_prep_s *out)
{
    const uint64_t n_vox =
        (uint64_t)desc->nx * (uint64_t)desc->ny * (uint64_t)desc->nz;
    const uint32_t nbx = (desc->nx + 7u) >> 3;
    const uint32_t nby = (desc->ny + 7u) >> 3;
    const uint32_t nbz = (desc->nz + 3u) >> 2;
    const uint32_t n_blk = nbx * nby * nbz;
    const uint32_t nsb = div_up_u32(n_blk, CAD_TG);
    const uint64_t vox_b = n_vox * 4ull;
    const uint64_t blk_b = (uint64_t)n_blk * 4ull;
    const uint64_t sb_b = (uint64_t)nsb * 4ull;

    uint64_t tot = 0ull;
    if ((need_sdf_sc && !scratch_add(&tot, vox_b)) ||
        !scratch_add(&tot, vox_b) || !scratch_add(&tot, blk_b) ||
        !scratch_add(&tot, blk_b) || !scratch_add(&tot, blk_b) ||
        !scratch_add(&tot, blk_b) || !scratch_add(&tot, blk_b) ||
        !scratch_add(&tot, blk_b) || !scratch_add(&tot, sb_b) ||
        !scratch_add(&tot, sb_b) || !scratch_add(&tot, sb_b) ||
        !scratch_add(&tot, 192ull)) {
        return BM_ERR_MEMORY;
    }
    out->sdf_sc = need_sdf_sc ? ensure_priv(sc, dev, SC_P_0, vox_b) : nil;
    out->cell_meta = ensure_priv(sc, dev, SC_P_1, vox_b);
    out->blk_v = ensure_priv(sc, dev, SC_P_2, blk_b);
    out->blk_t = ensure_priv(sc, dev, SC_P_3, blk_b);
    out->blk_v_off = ensure_priv(sc, dev, SC_P_4, blk_b);
    out->blk_t_off = ensure_priv(sc, dev, SC_P_5, blk_b);
    out->blk_a_off = ensure_priv(sc, dev, SC_P_6, blk_b);
    out->act_blks = ensure_priv(sc, dev, SC_P_7, blk_b);
    out->sb_v = ensure_priv(sc, dev, SC_P_8, sb_b);
    out->sb_t = ensure_priv(sc, dev, SC_P_9, sb_b);
    out->sb_a = ensure_priv(sc, dev, SC_P_10, sb_b);
    out->ind = ensure_priv(sc, dev, SC_P_11, 64ull);
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    out->nbx = nbx; out->nby = nby; out->nbz = nbz;
    out->n_blk = n_blk; out->n_scan_blks = nsb;
    if ((need_sdf_sc && out->sdf_sc == nil) || out->cell_meta == nil ||
        out->blk_v == nil || out->blk_t == nil || out->blk_v_off == nil ||
        out->blk_t_off == nil || out->blk_a_off == nil || out->act_blks == nil ||
        out->sb_v == nil || out->sb_t == nil || out->sb_a == nil ||
        out->ind == nil || out->st_buf == nil || out->dummy == nil) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static void csg_encode_core(
    id<MTLComputeCommandEncoder> enc, cad_gpu_cache *c, const csg_prep_s *pr,
    const bm_cad_csg_desc *desc, id<MTLBuffer> ops_buf, size_t ops_off,
    id<MTLBuffer> sdf_buf, size_t sdf_off, id<MTLBuffer> verts_buf,
    size_t verts_off, id<MTLBuffer> nrms_buf, size_t nrms_off,
    id<MTLBuffer> idx_buf, size_t idx_off, id<MTLBuffer> cnt_buf,
    size_t cnt_off, id<MTLBuffer> sum_buf, size_t sum_off)
{
    enc_zero_u32(enc, c, pr->st_buf, 4u);
    enc_zero_u32(enc, c, pr->ind, 16u);
    cad_csg_p p = {desc->nx,        desc->ny,        desc->nz,
                   desc->n_ops,     desc->origin[0], desc->origin[1],
                   desc->origin[2], desc->spacing[0], desc->spacing[1],
                   desc->spacing[2], desc->iso_level, desc->max_verts,
                   desc->max_tris,  desc->flags,     pr->nbx,
                   pr->nby,         pr->nbz,         pr->n_blk,
                   pr->n_scan_blks, 0u};

    id<MTLBuffer> use_sdf = sdf_buf != nil ? sdf_buf : pr->sdf_sc;
    const size_t use_sdf_off = sdf_buf != nil ? sdf_off : 0u;

    [enc setComputePipelineState:c->pso[K_VAL_CSG_OPS]];
    [enc setBuffer:ops_buf offset:ops_off atIndex:0];
    [enc setBuffer:pr->st_buf offset:0u atIndex:1];
    [enc setBuffer:pr->ind offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_CSG_SDF_EVAL]];
    [enc setBuffer:ops_buf offset:ops_off atIndex:0];
    [enc setBuffer:use_sdf offset:use_sdf_off atIndex:1];
    [enc setBuffer:pr->st_buf offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:pr->ind
                           indirectBufferOffset:16u
                          threadsPerThreadgroup:MTLSizeMake(8u, 8u, 1u)];

    [enc setComputePipelineState:c->pso[K_CSG_SDF_DEEP]];
    [enc setBuffer:ops_buf offset:ops_off atIndex:0];
    [enc setBuffer:use_sdf offset:use_sdf_off atIndex:1];
    [enc setBuffer:pr->st_buf offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:pr->ind
                           indirectBufferOffset:32u
                          threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_MC_COUNT]];
    [enc setBuffer:use_sdf offset:use_sdf_off atIndex:0];
    [enc setBuffer:c->mc_cnt_buf offset:0u atIndex:1];
    [enc setBuffer:pr->cell_meta offset:0u atIndex:2];
    [enc setBuffer:pr->blk_v offset:0u atIndex:3];
    [enc setBuffer:pr->blk_t offset:0u atIndex:4];
    [enc setBuffer:pr->st_buf offset:0u atIndex:5];
    [enc setBytes:&p length:sizeof p atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(pr->n_blk, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_MC_SCAN_BLK]];
    [enc setBuffer:pr->blk_v offset:0u atIndex:0];
    [enc setBuffer:pr->blk_t offset:0u atIndex:1];
    [enc setBuffer:pr->blk_v_off offset:0u atIndex:2];
    [enc setBuffer:pr->blk_t_off offset:0u atIndex:3];
    [enc setBuffer:pr->blk_a_off offset:0u atIndex:4];
    [enc setBuffer:pr->sb_v offset:0u atIndex:5];
    [enc setBuffer:pr->sb_t offset:0u atIndex:6];
    [enc setBuffer:pr->sb_a offset:0u atIndex:7];
    [enc setBuffer:pr->st_buf offset:0u atIndex:8];
    [enc setBytes:&p length:sizeof p atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(pr->n_scan_blks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_MC_SCAN_TOP]];
    [enc setBuffer:pr->sb_v offset:0u atIndex:0];
    [enc setBuffer:pr->sb_t offset:0u atIndex:1];
    [enc setBuffer:pr->sb_a offset:0u atIndex:2];
    [enc setBuffer:cnt_buf offset:cnt_off atIndex:3];
    [enc setBuffer:pr->ind offset:0u atIndex:4];
    [enc setBuffer:pr->st_buf offset:0u atIndex:5];
    [enc setBytes:&p length:sizeof p atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_MC_SCAN_ADD]];
    [enc setBuffer:pr->blk_v offset:0u atIndex:0];
    [enc setBuffer:pr->blk_t offset:0u atIndex:1];
    [enc setBuffer:pr->blk_v_off offset:0u atIndex:2];
    [enc setBuffer:pr->blk_t_off offset:0u atIndex:3];
    [enc setBuffer:pr->blk_a_off offset:0u atIndex:4];
    [enc setBuffer:pr->sb_v offset:0u atIndex:5];
    [enc setBuffer:pr->sb_t offset:0u atIndex:6];
    [enc setBuffer:pr->sb_a offset:0u atIndex:7];
    [enc setBuffer:pr->act_blks offset:0u atIndex:8];
    [enc setBuffer:pr->st_buf offset:0u atIndex:9];
    [enc setBytes:&p length:sizeof p atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(pr->n_scan_blks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_MC_EMIT]];
    [enc setBuffer:ops_buf offset:ops_off atIndex:0];
    [enc setBuffer:use_sdf offset:use_sdf_off atIndex:1];
    [enc setBuffer:pr->cell_meta offset:0u atIndex:2];
    [enc setBuffer:pr->blk_v_off offset:0u atIndex:3];
    [enc setBuffer:pr->blk_t_off offset:0u atIndex:4];
    [enc setBuffer:pr->act_blks offset:0u atIndex:5];
    [enc setBuffer:c->mc_cnt_buf offset:0u atIndex:6];
    [enc setBuffer:c->mc_tbl_buf offset:0u atIndex:7];
    [enc setBuffer:verts_buf offset:verts_off atIndex:8];
    [enc setBuffer:nrms_buf offset:nrms_off atIndex:9];
    [enc setBuffer:idx_buf offset:idx_off atIndex:10];
    [enc setBuffer:pr->st_buf offset:0u atIndex:11];
    [enc setBytes:&p length:sizeof p atIndex:12];
    [enc dispatchThreadgroupsWithIndirectBuffer:pr->ind
                           indirectBufferOffset:0u
                          threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_MC_EMIT_DEEP]];
    [enc setBuffer:ops_buf offset:ops_off atIndex:0];
    [enc setBuffer:use_sdf offset:use_sdf_off atIndex:1];
    [enc setBuffer:pr->cell_meta offset:0u atIndex:2];
    [enc setBuffer:pr->blk_v_off offset:0u atIndex:3];
    [enc setBuffer:pr->blk_t_off offset:0u atIndex:4];
    [enc setBuffer:pr->act_blks offset:0u atIndex:5];
    [enc setBuffer:c->mc_cnt_buf offset:0u atIndex:6];
    [enc setBuffer:c->mc_tbl_buf offset:0u atIndex:7];
    [enc setBuffer:verts_buf offset:verts_off atIndex:8];
    [enc setBuffer:nrms_buf offset:nrms_off atIndex:9];
    [enc setBuffer:idx_buf offset:idx_off atIndex:10];
    [enc setBuffer:pr->st_buf offset:0u atIndex:11];
    [enc setBytes:&p length:sizeof p atIndex:12];
    [enc dispatchThreadgroupsWithIndirectBuffer:pr->ind
                           indirectBufferOffset:48u
                          threadsPerThreadgroup:MTLSizeMake(CAD_TG, 1u, 1u)];

    if (sum_buf != nil) {
        cad_sum_p sp = {0u, 1u, 0u, 0u};
        enc_summary(enc, c, pr->dummy, verts_buf, verts_off, nil, 0u, cnt_buf,
                    cnt_off, pr->dummy, pr->st_buf, sum_buf, sum_off, sp);
    }
}

bm_status bm_gpu_cad_csg_sdf_mc_f32_encode(
    bm_gpu_cad *ctx, void *cb_ptr, const bm_cad_csg_desc *desc, void *ops_ptr,
    size_t ops_off, void *sdf_ptr, size_t sdf_off, void *verts_ptr,
    size_t verts_off, void *nrms_ptr, size_t nrms_off, void *idx_ptr,
    size_t idx_off, void *cnt_ptr, size_t cnt_off, void *sum_ptr,
    size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || ops_ptr == NULL ||
        verts_ptr == NULL || nrms_ptr == NULL || idx_ptr == NULL ||
        cnt_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_csg_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> ops_buf = (__bridge id<MTLBuffer>)ops_ptr;
        id<MTLBuffer> sdf_buf = (__bridge id<MTLBuffer>)sdf_ptr;
        id<MTLBuffer> verts_buf = (__bridge id<MTLBuffer>)verts_ptr;
        id<MTLBuffer> nrms_buf = (__bridge id<MTLBuffer>)nrms_ptr;
        id<MTLBuffer> idx_buf = (__bridge id<MTLBuffer>)idx_ptr;
        id<MTLBuffer> cnt_buf = (__bridge id<MTLBuffer>)cnt_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t ops_b = (uint64_t)desc->n_ops * sizeof(bm_cad_csg_op);
        const uint64_t sdf_b =
            (uint64_t)desc->nx * desc->ny * desc->nz * 4ull;
        const uint64_t vb_b = (uint64_t)desc->max_verts * 16ull;
        const uint64_t tb_b = (uint64_t)desc->max_tris * 12ull;
        if (!check_range(ops_buf, ctx->dev, ops_off, ops_b) ||
            (sdf_buf != nil && !check_range(sdf_buf, ctx->dev, sdf_off, sdf_b)) ||
            !check_range(verts_buf, ctx->dev, verts_off, vb_b) ||
            !check_range(nrms_buf, ctx->dev, nrms_off, vb_b) ||
            !check_range(idx_buf, ctx->dev, idx_off, tb_b) ||
            !check_range(cnt_buf, ctx->dev, cnt_off, 8ull) ||
            (sum_buf != nil && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const cad_mtl_range outs[6] = {
            {sdf_buf, sdf_off, sdf_buf ? sdf_b : 0ull},
            {verts_buf, verts_off, vb_b},
            {nrms_buf, nrms_off, vb_b},
            {idx_buf, idx_off, tb_b},
            {cnt_buf, cnt_off, 8ull},
            {sum_buf, sum_off, sum_buf ? 16ull : 0ull}};
        const cad_mtl_range ins[1] = {{ops_buf, ops_off, ops_b}};
        if (check_mtl_overlaps(outs, 6u, ins, 1u)) return BM_ERR_ARG;

        BmCadScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        csg_prep_s pr;
        st = csg_prep(ctx->dev, sc, desc, sdf_buf == nil, &pr);
        if (st != BM_OK) {
            [ctx->enc_pool recycle:sc];
            return st;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        csg_encode_core(enc, lazy_cache_get(ctx), &pr, desc, ops_buf, ops_off, sdf_buf,
                        sdf_off, verts_buf, verts_off, nrms_buf, nrms_off,
                        idx_buf, idx_off, cnt_buf, cnt_off, sum_buf, sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_cad_csg_sdf_mc_f32(bm_gpu_cad *ctx,
                                    const bm_cad_csg_desc *desc, void *ops_ptr,
                                    void *sdf_ptr, void *verts_ptr,
                                    void *nrms_ptr, void *idx_ptr,
                                    void *cnt_ptr, const bm_cad_params *params,
                                    bm_cad_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || ops_ptr == NULL || verts_ptr == NULL ||
        nrms_ptr == NULL || idx_ptr == NULL || cnt_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_params_check(params);
    if (st != BM_OK) return st;
    st = bm_cad_csg_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> ops_buf = (__bridge id<MTLBuffer>)ops_ptr;
        id<MTLBuffer> sdf_buf = (__bridge id<MTLBuffer>)sdf_ptr;
        id<MTLBuffer> verts_buf = (__bridge id<MTLBuffer>)verts_ptr;
        id<MTLBuffer> nrms_buf = (__bridge id<MTLBuffer>)nrms_ptr;
        id<MTLBuffer> idx_buf = (__bridge id<MTLBuffer>)idx_ptr;
        id<MTLBuffer> cnt_buf = (__bridge id<MTLBuffer>)cnt_ptr;

        const uint64_t ops_b = (uint64_t)desc->n_ops * sizeof(bm_cad_csg_op);
        const uint64_t n_vox =
            (uint64_t)desc->nx * desc->ny * desc->nz;
        const uint64_t sdf_b = n_vox * 4ull;
        const uint64_t vb_b = (uint64_t)desc->max_verts * 16ull;
        const uint64_t tb_b = (uint64_t)desc->max_tris * 12ull;
        if (!check_range(ops_buf, ctx->dev, 0u, ops_b) ||
            (sdf_buf != nil && !check_range(sdf_buf, ctx->dev, 0u, sdf_b)) ||
            !check_range(verts_buf, ctx->dev, 0u, vb_b) ||
            !check_range(nrms_buf, ctx->dev, 0u, vb_b) ||
            !check_range(idx_buf, ctx->dev, 0u, tb_b) ||
            !check_range(cnt_buf, ctx->dev, 0u, 8ull)) {
            return BM_ERR_ARG;
        }
        const cad_mtl_range outs[5] = {
            {sdf_buf, 0u, sdf_buf ? sdf_b : 0ull},
            {verts_buf, 0u, vb_b},
            {nrms_buf, 0u, vb_b},
            {idx_buf, 0u, tb_b},
            {cnt_buf, 0u, 8ull}};
        const cad_mtl_range ins[1] = {{ops_buf, 0u, ops_b}};
        if (check_mtl_overlaps(outs, 5u, ins, 1u)) return BM_ERR_ARG;

        const int has_priv =
            is_private_buf(ops_buf) || is_private_buf(sdf_buf) ||
            is_private_buf(verts_buf) || is_private_buf(nrms_buf) ||
            is_private_buf(idx_buf) || is_private_buf(cnt_buf);
        if (has_priv &&
            (ctx->mode == BM_CAD_CPU || ctx->mode == BM_CAD_HETERO)) {
            return BM_ERR_ARG;
        }

        bm_cad_mode eff = ctx->mode;
        if (eff == BM_CAD_AUTO) {
            eff = (!has_priv && n_vox < 65536ull) ? BM_CAD_CPU : BM_CAD_GPU;
        }
        if (eff == BM_CAD_CPU) {
            return bm_cpu_cad_csg_sdf_mc_f32(
                desc, (const bm_cad_csg_op *)ops_buf.contents,
                sdf_buf ? (float *)sdf_buf.contents : NULL,
                (float *)verts_buf.contents, (float *)nrms_buf.contents,
                (uint32_t *)idx_buf.contents, (uint32_t *)cnt_buf.contents,
                params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        csg_prep_s pr;
        st = csg_prep(ctx->dev, ctx->sync_sc, desc, sdf_buf == nil, &pr);
        id<MTLBuffer> sum_sc =
            (st == BM_OK && info != NULL)
                ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull)
                : nil;
        if (st != BM_OK || (info != NULL && sum_sc == nil)) {
            pthread_mutex_unlock(&ctx->lock);
            return st != BM_OK ? st : BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        csg_encode_core(enc, lazy_cache_get(ctx), &pr, desc, ops_buf, 0u, sdf_buf, 0u,
                        verts_buf, 0u, nrms_buf, 0u, idx_buf, 0u, cnt_buf, 0u,
                        sum_sc, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        if (st == BM_OK) {
            st = flags_status(((const uint32_t *)pr.st_buf.contents)[0]);
        }
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            const uint32_t *stp = (const uint32_t *)pr.st_buf.contents;
            info->gpu_items = n_vox;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
            info->total_verts = stp[2];
            info->total_tris = stp[3];
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}
