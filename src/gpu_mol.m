// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/mol.h>
#include <baremetal/timing.h>

#define MOL_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range helpers from src/cpu_mol.c
MOL_HIDDEN uint32_t bm_mol_pcores(void);
MOL_HIDDEN bm_status bm_mol_cpu_sasa_range(
    const float *pos_rad, const float *gamma, float *area_out,
    uint32_t *exposed_out, const bm_mol_sasa_params *params, uint32_t i0,
    uint32_t i1, double *area_sum_out, double *energy_sum_out, double *ssq_out,
    double *peak_out);
MOL_HIDDEN bm_status bm_mol_cpu_gbsa_pass1_range(
    const float *pos_rad, const float *charges, const float *scales,
    float *born_rad_out, float *dR_dI_out, const bm_mol_gbsa_params *params,
    uint32_t i0, uint32_t i1);
MOL_HIDDEN bm_status bm_mol_cpu_gbsa_pass2_range(
    const float *pos_rad, const float *charges, const float *born_rad,
    const float *dR_dI, float *force_out, float *B_out,
    const bm_mol_gbsa_params *params, uint32_t i0, uint32_t i1,
    double *energy_out);
MOL_HIDDEN bm_status bm_mol_cpu_gbsa_pass3_range(
    const float *pos_rad, const float *charges, const float *scales,
    const float *B_in, float *force_out, const bm_mol_gbsa_params *params,
    uint32_t i0, uint32_t i1, double *ssq_out, double *peak_out);
MOL_HIDDEN bm_status bm_mol_cpu_kabsch_range(
    const float *mobile, const float *ref, const float *weights, float *rot_out,
    float *trans_out, float *rmsd_out, float *aligned_out,
    const bm_mol_kabsch_params *params, uint32_t b0, uint32_t b1,
    double *sum_rmsd_out, double *ssq_out, double *peak_out);
MOL_HIDDEN bm_status bm_mol_cpu_contact_range(
    const float *coords, const float *native_mask, float *dist_out,
    float *contact_out, float *q_out, uint32_t *rdf_counts_out,
    const bm_mol_contact_params *params, uint32_t b0, uint32_t b1,
    double *sum_q_out, double *ssq_out, double *peak_out);
MOL_HIDDEN void bm_mol_rdf_normalize(const uint32_t *counts, float *gr_out,
                                     const bm_mol_contact_params *p);

#define MOL_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define MOL_POOL_KEEP 8u
#define MOL_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define MOL_TG 256u
#define MOL_SCAN_ELEMS 512u
#define MOL_SUM_BYTES ((size_t)BM_MOL_SUMMARY_WORDS * sizeof(uint32_t))
#define MOL_ST_NONFINITE 1u
#define MOL_ST_RANGE 2u
#define MOL_PB_MAX_LEVELS 10u

#define MOL_HETERO_CAL_CALLS 4u
#define MOL_HETERO_WINDOW 64u
#define MOL_HETERO_ALONE_TICK 32u
#define MOL_HETERO_MIN_FRAC 0.05
#define MOL_HETERO_MAX_FRAC 0.97
#define MOL_HETERO_HYSTERESIS 0.02
#define MOL_HETERO_RATE_ALPHA 0.50
#define MOL_HETERO_SNAP_RATIO 1.25
#define MOL_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_mol_mode m)
{
    return m >= BM_MOL_AUTO && m <= BM_MOL_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

// 4-byte offset alignment, buffer length, and 32-bit shader-offset wrap guard.
static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need)
{
    if (buf == nil || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct mol_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} mol_mtl_range;

static inline int mtl_ranges_overlap(mol_mtl_range a, mol_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const mol_mtl_range *outs, size_t n_outs,
                              const mol_mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (mtl_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (mtl_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline uint32_t div_up(uint32_t a, uint32_t b)
{
    return (a + b - 1u) / b;
}

static inline int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) return a > b ? a : b;
    return (a / gcd_u64(a, b)) * b;
}

static uint64_t cacheline_step_u64(uint64_t item_bytes)
{
    uint64_t r = item_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & MOL_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & MOL_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

// Shared host/device structs (verified via _Static_assert)
typedef struct MolSsq {
    float sc;
    float ss;
} MolSsq;

typedef struct MolStatHost {
    uint32_t status_flags;
    uint32_t count;
    float total;
    float aux;
    MolSsq ssq;
    float peak;
    float extra;
} MolStatHost;

_Static_assert(sizeof(MolSsq) == 8u, "MolSsq layout");
_Static_assert(sizeof(MolStatHost) == 32u, "MolStatHost layout");
_Static_assert(sizeof(bm_mol_dock_pose) == 16u, "bm_mol_dock_pose layout");

typedef struct MolSasaGridG {
    float ox, oy, oz, cs;
    uint32_t nx, ny, nz, n_cells;
} MolSasaGridG;

_Static_assert(sizeof(MolSasaGridG) == 32u, "MolSasaGridG layout");

typedef struct MolSasaP {
    uint32_t n;
    uint32_t n_pts;
    float probe_radius;
    uint32_t has_gamma;
    uint32_t has_exposed;
    uint32_t i_start;
    uint32_t i_end;
    uint32_t n_blocks;
} MolSasaP;

typedef struct MolGbsaP {
    uint32_t n;
    uint32_t i_start;
    uint32_t i_end;
    uint32_t has_scales;
    uint32_t has_forces;
    float tau;
    float offset;
    float alpha;
    float beta;
    float gamma;
    uint32_t n_blocks;
    uint32_t pad0;
} MolGbsaP;

typedef struct MolPbLvP {
    uint32_t nx, ny, nz;
    uint32_t cnx, cny, cnz;
    float inv_h2;
    float h3;
    uint32_t nonlinear;
    uint32_t fixed_bc;
    uint32_t is_vertex;
    uint32_t color;
    uint32_t iters;
    uint32_t clamp_step;
    uint32_t has_init;
    uint32_t write_keff;
} MolPbLvP;

typedef struct MolDockP {
    uint32_t nx, ny, nz;
    uint32_t n_lig;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t top_k;
    uint32_t has_corr;
    float h;
    float ox, oy, oz;
    float inv_n;
    uint32_t dir;
    uint32_t n_blocks;
    uint32_t total_b;
} MolDockP;

typedef struct MolKabschRefG {
    float mean_x, mean_y, mean_z, sy;
    float eq_scaled, w_sum, pad0, pad1;
} MolKabschRefG;

_Static_assert(sizeof(MolKabschRefG) == 32u, "MolKabschRefG layout");

typedef struct MolKabschP {
    uint32_t n_atoms;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t has_weights;
    uint32_t has_aligned;
    uint32_t n_blocks;
    uint32_t pad0, pad1;
} MolKabschP;

typedef struct MolContactP {
    uint32_t n_atoms;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t total_batch;
    float r0;
    float beta;
    float rdf_r_max;
    uint32_t n_bins;
    float box_x;
    float box_y;
    float box_z;
    uint32_t has_mask;
    uint32_t has_dist;
    uint32_t has_contact;
    uint32_t has_q;
    uint32_t has_rdf_c;
    uint32_t has_rdf_g;
    uint32_t pad0, pad1, pad2;
} MolContactP;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal Shading Language Source (MTLMathModeSafe)
// Part 1: Common Utilities, Scan, SASA & OBC-II GBSA
// ---------------------------------------------------------------------------

static NSString *mol_metal_source_part1(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint MOL_ST_NONFINITE = 1u;\n"
        "constant uint MOL_ST_RANGE = 2u;\n"
        "constant float MOL_PI = 3.14159265358979323846f;\n"
        "\n"
        "struct MolSsq { float sc; float ss; };\n"
        "struct MolStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint count;\n"
        "    float total;\n"
        "    float aux;\n"
        "    MolSsq ssq;\n"
        "    float peak;\n"
        "    float extra;\n"
        "};\n"
        "struct MolSasaGridG {\n"
        "    float ox, oy, oz, cs;\n"
        "    uint nx, ny, nz, n_cells;\n"
        "};\n"
        "struct MolSasaP {\n"
        "    uint n, n_pts;\n"
        "    float probe_radius;\n"
        "    uint has_gamma, has_exposed, i_start, i_end, n_blocks;\n"
        "};\n"
        "struct MolGbsaP {\n"
        "    uint n, i_start, i_end, has_scales, has_forces;\n"
        "    float tau, offset, alpha, beta, gamma;\n"
        "    uint n_blocks, pad0;\n"
        "};\n"
        "struct MolPbLvP {\n"
        "    uint nx, ny, nz, cnx, cny, cnz;\n"
        "    float inv_h2, h3;\n"
        "    uint nonlinear, fixed_bc, is_vertex, color, iters, clamp_step, has_init, write_keff;\n"
        "};\n"
        "struct MolDockPose { uint tx, ty, tz; float score; };\n"
        "struct MolDockP {\n"
        "    uint nx, ny, nz, n_lig, b_start, b_count, top_k, has_corr;\n"
        "    float h, ox, oy, oz, inv_n;\n"
        "    uint dir, n_blocks, total_b;\n"
        "};\n"
        "struct MolKabschRefG {\n"
        "    float mean_x, mean_y, mean_z, sy;\n"
        "    float eq_scaled, w_sum, pad0, pad1;\n"
        "};\n"
        "struct MolKabschP {\n"
        "    uint n_atoms, b_start, b_count, has_weights, has_aligned, n_blocks, pad0, pad1;\n"
        "};\n"
        "struct MolContactP {\n"
        "    uint n_atoms, b_start, b_count, total_batch;\n"
        "    float r0, beta, rdf_r_max;\n"
        "    uint n_bins;\n"
        "    float box_x, box_y, box_z;\n"
        "    uint has_mask, has_dist, has_contact, has_q, has_rdf_c, has_rdf_g;\n"
        "    uint pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "static inline void atomic_add_f32(device atomic_uint *addr, float val) {\n"
        "    uint old_u = atomic_load_explicit(addr, memory_order_relaxed);\n"
        "    for (;;) {\n"
        "        float next_f = as_type<float>(old_u) + val;\n"
        "        uint next_u = as_type<uint>(next_f);\n"
        "        if (atomic_compare_exchange_weak_explicit(addr, &old_u, next_u,\n"
        "                memory_order_relaxed, memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float norm3_safe(float3 v) {\n"
        "    float m = max(fabs(v.x), max(fabs(v.y), fabs(v.z)));\n"
        "    if (m == 0.0f) return 0.0f;\n"
        "    if (!isfinite(m)) return m;\n"
        "    float3 s = v / m;\n"
        "    return m * sqrt(dot(s, s));\n"
        "}\n"
        "\n"
        "static inline MolSsq ssq_add(MolSsq a, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f) return a;\n"
        "    if (a.sc == 0.0f) return {ax, 1.0f};\n"
        "    if (ax <= a.sc) {\n"
        "        float r = ax / a.sc;\n"
        "        a.ss += r * r;\n"
        "    } else {\n"
        "        float r = a.sc / ax;\n"
        "        a.ss = 1.0f + a.ss * (r * r);\n"
        "        a.sc = ax;\n"
        "    }\n"
        "    return a;\n"
        "}\n"
        "\n"
        "static inline MolSsq ssq_merge(MolSsq a, MolSsq b) {\n"
        "    if (b.sc == 0.0f) return a;\n"
        "    if (a.sc == 0.0f) return b;\n"
        "    if (a.sc >= b.sc) {\n"
        "        float r = b.sc / a.sc;\n"
        "        a.ss += b.ss * (r * r);\n"
        "        return a;\n"
        "    } else {\n"
        "        float r = a.sc / b.sc;\n"
        "        b.ss += a.ss * (r * r);\n"
        "        return b;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void write_summary_words(device uint *sum_out, uint fl, uint cnt,\n"
        "                                       float w0, float w1, float w2) {\n"
        "    float sf = (fl & MOL_ST_NONFINITE) != 0u ? 1.0f\n"
        "             : ((fl & MOL_ST_RANGE) != 0u ? 2.0f : 0.0f);\n"
        "    sum_out[3] = as_type<uint>(sf);\n"
        "    sum_out[5] = fl;\n"
        "    if (fl != 0u) {\n"
        "        sum_out[0] = 0u; sum_out[1] = 0u; sum_out[2] = 0u;\n"
        "        sum_out[4] = 0u; sum_out[6] = 0u; sum_out[7] = 0u;\n"
        "    } else {\n"
        "        sum_out[0] = as_type<uint>(w0);\n"
        "        sum_out[1] = as_type<uint>(w1);\n"
        "        sum_out[2] = as_type<uint>(w2);\n"
        "        sum_out[4] = cnt;\n"
        "        sum_out[6] = 0u;\n"
        "        sum_out[7] = 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mol_zero_u32(device uint *dst [[buffer(0)]],\n"
        "                         constant uint &count [[buffer(1)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    uint base = gid << 2;\n"
        "    if (base + 3u < count) {\n"
        "        dst[base] = 0u; dst[base + 1u] = 0u;\n"
        "        dst[base + 2u] = 0u; dst[base + 3u] = 0u;\n"
        "    } else {\n"
        "        for (uint k = 0u; k < 4u; k++) {\n"
        "            if (base + k < count) dst[base + k] = 0u;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mol_copy_u32(device const uint *src [[buffer(0)]],\n"
        "                         device uint *dst [[buffer(1)]],\n"
        "                         constant uint &count [[buffer(2)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < count) dst[gid] = src[gid];\n"
        "}\n"
        "\n"
        "// Exclusive prefix scan (512 elements per 256-thread TG)\n"
        "kernel void mol_scan_blocks(device const uint *in_a [[buffer(0)]],\n"
        "                            device uint *out_a [[buffer(1)]],\n"
        "                            device uint *blk_sum [[buffer(2)]],\n"
        "                            constant uint &n [[buffer(3)]],\n"
        "                            uint lid [[thread_position_in_threadgroup]],\n"
        "                            uint bid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tmp[512];\n"
        "    uint base = bid * 512u;\n"
        "    uint i0 = base + lid;\n"
        "    uint i1 = base + lid + 256u;\n"
        "    tmp[lid] = i0 < n ? in_a[i0] : 0u;\n"
        "    tmp[lid + 256u] = i1 < n ? in_a[i1] : 0u;\n"
        "    uint offset = 1u;\n"
        "    for (uint d = 256u; d > 0u; d >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < d) {\n"
        "            uint ai = offset * (2u * lid + 1u) - 1u;\n"
        "            uint bi = offset * (2u * lid + 2u) - 1u;\n"
        "            tmp[bi] += tmp[ai];\n"
        "        }\n"
        "        offset <<= 1u;\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        blk_sum[bid] = tmp[511];\n"
        "        tmp[511] = 0u;\n"
        "    }\n"
        "    for (uint d = 1u; d < 512u; d <<= 1u) {\n"
        "        offset >>= 1u;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < d) {\n"
        "            uint ai = offset * (2u * lid + 1u) - 1u;\n"
        "            uint bi = offset * (2u * lid + 2u) - 1u;\n"
        "            uint t = tmp[ai];\n"
        "            tmp[ai] = tmp[bi];\n"
        "            tmp[bi] += t;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (i0 < n) out_a[i0] = tmp[lid];\n"
        "    if (i1 < n) out_a[i1] = tmp[lid + 256u];\n"
        "    if (bid == 0u && lid == 0u && n <= 512u) out_a[n] = blk_sum[0];\n"
        "}\n"
        "\n"
        "kernel void mol_scan_add(device uint *out_a [[buffer(0)]],\n"
        "                         device const uint *blk_off [[buffer(1)]],\n"
        "                         device const uint *blk_sum [[buffer(2)]],\n"
        "                         constant uint &n [[buffer(3)]],\n"
        "                         uint lid [[thread_position_in_threadgroup]],\n"
        "                         uint bid [[threadgroup_position_in_grid]]) {\n"
        "    uint add = blk_off[bid];\n"
        "    uint base = bid * 512u;\n"
        "    uint i0 = base + lid;\n"
        "    uint i1 = base + lid + 256u;\n"
        "    if (i0 < n) out_a[i0] += add;\n"
        "    if (i1 < n) out_a[i1] += add;\n"
        "    uint last_b = (n + 511u) / 512u - 1u;\n"
        "    if (bid == last_b && lid == 0u) out_a[n] = add + blk_sum[last_b];\n"
        "}\n"
        "\n"
        "// ---------------- 1. Shrake-Rupley SASA Kernels ----------------\n"
        "struct SasaBboxBlk { float mn_x, mn_y, mn_z, mx_x, mx_y, mx_z, r_max, pad; };\n"
        "\n"
        "kernel void mol_sasa_bbox_p1(\n"
        "    device const float4 *pos_rad [[buffer(0)]],\n"
        "    device const float *gamma [[buffer(1)]],\n"
        "    device SasaBboxBlk *blks [[buffer(2)]],\n"
        "    device MolStat *stat [[buffer(3)]],\n"
        "    constant MolSasaP &P [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]],\n"
        "    uint nbg [[threadgroups_per_grid]]) {\n"
        "    float mnx = FLT_MAX, mny = FLT_MAX, mnz = FLT_MAX;\n"
        "    float mxx = -FLT_MAX, mxy = -FLT_MAX, mxz = -FLT_MAX, rmax = 0.0f;\n"
        "    uint fl = 0u;\n"
        "    uint stride = nbg * 256u;\n"
        "    for (uint i = bid * 256u + lid; i < P.n; i += stride) {\n"
        "        float4 pr = pos_rad[i];\n"
        "        if (!isfinite(pr.x) || !isfinite(pr.y) || !isfinite(pr.z) || !isfinite(pr.w)) {\n"
        "            fl |= MOL_ST_NONFINITE;\n"
        "        } else if (pr.w < 0.0f) {\n"
        "            fl |= MOL_ST_RANGE;\n"
        "        } else {\n"
        "            mnx = min(mnx, pr.x); mny = min(mny, pr.y); mnz = min(mnz, pr.z);\n"
        "            mxx = max(mxx, pr.x); mxy = max(mxy, pr.y); mxz = max(mxz, pr.z);\n"
        "            rmax = max(rmax, pr.w + P.probe_radius);\n"
        "        }\n"
        "        if (P.has_gamma != 0u && !isfinite(gamma[i])) fl |= MOL_ST_NONFINITE;\n"
        "    }\n"
        "    if (fl != 0u) atomic_fetch_or_explicit(&stat->status_flags, fl, memory_order_relaxed);\n"
        "    threadgroup float s_mnx[256], s_mny[256], s_mnz[256];\n"
        "    threadgroup float s_mxx[256], s_mxy[256], s_mxz[256], s_rm[256];\n"
        "    s_mnx[lid] = mnx; s_mny[lid] = mny; s_mnz[lid] = mnz;\n"
        "    s_mxx[lid] = mxx; s_mxy[lid] = mxy; s_mxz[lid] = mxz; s_rm[lid] = rmax;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            s_mnx[lid] = min(s_mnx[lid], s_mnx[lid + s]);\n"
        "            s_mny[lid] = min(s_mny[lid], s_mny[lid + s]);\n"
        "            s_mnz[lid] = min(s_mnz[lid], s_mnz[lid + s]);\n"
        "            s_mxx[lid] = max(s_mxx[lid], s_mxx[lid + s]);\n"
        "            s_mxy[lid] = max(s_mxy[lid], s_mxy[lid + s]);\n"
        "            s_mxz[lid] = max(s_mxz[lid], s_mxz[lid + s]);\n"
        "            s_rm[lid] = max(s_rm[lid], s_rm[lid + s]);\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        blks[bid] = {s_mnx[0], s_mny[0], s_mnz[0], s_mxx[0], s_mxy[0], s_mxz[0], s_rm[0], 0.0f};\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mol_sasa_bbox_p2(\n"
        "    device const SasaBboxBlk *blks [[buffer(0)]],\n"
        "    device MolSasaGridG *g_out [[buffer(1)]],\n"
        "    constant MolSasaP &P [[buffer(2)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    float mnx = FLT_MAX, mny = FLT_MAX, mnz = FLT_MAX;\n"
        "    float mxx = -FLT_MAX, mxy = -FLT_MAX, mxz = -FLT_MAX, rmax = 0.0f;\n"
        "    if (lid < P.n_blocks) {\n"
        "        SasaBboxBlk b = blks[lid];\n"
        "        mnx = b.mn_x; mny = b.mn_y; mnz = b.mn_z;\n"
        "        mxx = b.mx_x; mxy = b.mx_y; mxz = b.mx_z; rmax = b.r_max;\n"
        "    }\n"
        "    threadgroup float s_mnx[256], s_mny[256], s_mnz[256];\n"
        "    threadgroup float s_mxx[256], s_mxy[256], s_mxz[256], s_rm[256];\n"
        "    s_mnx[lid] = mnx; s_mny[lid] = mny; s_mnz[lid] = mnz;\n"
        "    s_mxx[lid] = mxx; s_mxy[lid] = mxy; s_mxz[lid] = mxz; s_rm[lid] = rmax;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            s_mnx[lid] = min(s_mnx[lid], s_mnx[lid + s]);\n"
        "            s_mny[lid] = min(s_mny[lid], s_mny[lid + s]);\n"
        "            s_mnz[lid] = min(s_mnz[lid], s_mnz[lid + s]);\n"
        "            s_mxx[lid] = max(s_mxx[lid], s_mxx[lid + s]);\n"
        "            s_mxy[lid] = max(s_mxy[lid], s_mxy[lid + s]);\n"
        "            s_mxz[lid] = max(s_mxz[lid], s_mxz[lid + s]);\n"
        "            s_rm[lid] = max(s_rm[lid], s_rm[lid + s]);\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        float hx = 0.5f * s_mxx[0] - 0.5f * s_mnx[0];\n"
        "        float hy = 0.5f * s_mxy[0] - 0.5f * s_mny[0];\n"
        "        float hz = 0.5f * s_mxz[0] - 0.5f * s_mnz[0];\n"
        "        float hms = max(hx, max(hy, hz));\n"
        "        float hcs = s_rm[0] * 1.0001f;\n"
        "        if (hcs <= 0.0f) hcs = hms > 0.0f ? hms : 0.5f;\n"
        "        float min_hcs = hms / 63.0f;\n"
        "        if (min_hcs > hcs) hcs = min_hcs;\n"
        "        float cs = 2.0f * hcs;\n"
        "        uint nx, ny, nz;\n"
        "        if (!isfinite(cs) || !(hcs > 0.0f)) {\n"
        "            cs = FLT_MAX; nx = 1u; ny = 1u; nz = 1u;\n"
        "        } else {\n"
        "            nx = clamp(uint(floor(hx / hcs)) + 1u, 1u, 64u);\n"
        "            ny = clamp(uint(floor(hy / hcs)) + 1u, 1u, 64u);\n"
        "            nz = clamp(uint(floor(hz / hcs)) + 1u, 1u, 64u);\n"
        "        }\n"
        "        *g_out = {s_mnx[0], s_mny[0], s_mnz[0], cs, nx, ny, nz, nx * ny * nz};\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline uint sasa_cell_dev(MolSasaGridG g, float3 p, thread uint3 &c3) {\n"
        "    float hcs = 0.5f * g.cs;\n"
        "    int ix = g.nx > 1u ? clamp(int(floor((0.5f * p.x - 0.5f * g.ox) / hcs)), 0, int(g.nx) - 1) : 0;\n"
        "    int iy = g.ny > 1u ? clamp(int(floor((0.5f * p.y - 0.5f * g.oy) / hcs)), 0, int(g.ny) - 1) : 0;\n"
        "    int iz = g.nz > 1u ? clamp(int(floor((0.5f * p.z - 0.5f * g.oz) / hcs)), 0, int(g.nz) - 1) : 0;\n"
        "    c3 = uint3(uint(ix), uint(iy), uint(iz));\n"
        "    return (uint(iz) * g.ny + uint(iy)) * g.nx + uint(ix);\n"
        "}\n"
        "\n"
        "kernel void mol_sasa_bin(\n"
        "    device const float4 *pos_rad [[buffer(0)]],\n"
        "    device const MolSasaGridG *g_ptr [[buffer(1)]],\n"
        "    device uint *atom_cid [[buffer(2)]],\n"
        "    device atomic_uint *cell_cnt [[buffer(3)]],\n"
        "    device const MolStat *stat [[buffer(4)]],\n"
        "    constant MolSasaP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n) return;\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    MolSasaGridG g = *g_ptr;\n"
        "    uint3 c3;\n"
        "    uint cid = sasa_cell_dev(g, pos_rad[gid].xyz, c3);\n"
        "    atom_cid[gid] = cid;\n"
        "    atomic_fetch_add_explicit(&cell_cnt[cid], 1u, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void mol_sasa_scatter(\n"
        "    device const float4 *pos_rad [[buffer(0)]],\n"
        "    device const uint *atom_cid [[buffer(1)]],\n"
        "    device atomic_uint *cell_cur [[buffer(2)]],\n"
        "    device uint *cell_atoms [[buffer(3)]],\n"
        "    device float4 *sorted_pr [[buffer(4)]],\n"
        "    device const MolStat *stat [[buffer(5)]],\n"
        "    constant MolSasaP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n) return;\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint cid = atom_cid[gid];\n"
        "    uint dst = atomic_fetch_add_explicit(&cell_cur[cid], 1u, memory_order_relaxed);\n"
        "    cell_atoms[dst] = gid;\n"
        "    float4 pr = pos_rad[gid];\n"
        "    sorted_pr[dst] = float4(pr.xyz, pr.w + P.probe_radius);\n"
        "}\n"
        "\n"
        "// Simdgroup-32 cooperative Shrake-Rupley SASA kernel (8 atoms per 256-thread TG)\n"
        "kernel void mol_sasa_eval_sg32(\n"
        "    device const float4 *pos_rad [[buffer(0)]],\n"
        "    device const float4 *sorted_pr [[buffer(1)]],\n"
        "    device const uint *cell_off [[buffer(2)]],\n"
        "    device const uint *cell_atoms [[buffer(3)]],\n"
        "    device const MolSasaGridG *g_ptr [[buffer(4)]],\n"
        "    device const float4 *sphere_pts [[buffer(5)]],\n"
        "    device float *area_out [[buffer(6)]],\n"
        "    device uint *exposed_out [[buffer(7)]],\n"
        "    device MolStat *stat [[buffer(8)]],\n"
        "    constant MolSasaP &P [[buffer(9)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]],\n"
        "    uint simd_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint tid_sg [[thread_index_in_simdgroup]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint atom_local = bid * 8u + simd_id;\n"
        "    uint span = P.i_end - P.i_start;\n"
        "    if (atom_local >= span) return;\n"
        "    uint orig_i = (P.i_start == 0u && P.i_end == P.n) ? cell_atoms[atom_local]\n"
        "                                                      : (P.i_start + atom_local);\n"
        "    float4 pri = pos_rad[orig_i];\n"
        "    float3 pi = pri.xyz;\n"
        "    float ri = pri.w + P.probe_radius;\n"
        "    if (!isfinite(ri)) {\n"
        "        if (tid_sg == 0u) {\n"
        "            atomic_fetch_or_explicit(&stat->status_flags, MOL_ST_RANGE, memory_order_relaxed);\n"
        "            area_out[orig_i] = 0.0f;\n"
        "            if (P.has_exposed != 0u) exposed_out[orig_i] = 0u;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    if (ri <= 0.0f) {\n"
        "        if (tid_sg == 0u) {\n"
        "            area_out[orig_i] = 0.0f;\n"
        "            if (P.has_exposed != 0u) exposed_out[orig_i] = 0u;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    MolSasaGridG g = *g_ptr;\n"
        "    uint3 c3;\n"
        "    (void)sasa_cell_dev(g, pi, c3);\n"
        "    uint xlo = c3.x > 0u ? c3.x - 1u : 0u;\n"
        "    uint xhi = c3.x + 1u < g.nx ? c3.x + 1u : g.nx - 1u;\n"
        "    uint ylo = c3.y > 0u ? c3.y - 1u : 0u;\n"
        "    uint yhi = c3.y + 1u < g.ny ? c3.y + 1u : g.ny - 1u;\n"
        "    uint zlo = c3.z > 0u ? c3.z - 1u : 0u;\n"
        "    uint zhi = c3.z + 1u < g.nz ? c3.z + 1u : g.nz - 1u;\n"
        "\n"
        "    uint n_my = 0u;\n"
        "    uint alive = 0u;\n"
        "    float3 my_u[8];\n"
        "    for (uint k = tid_sg; k < P.n_pts; k += 32u) {\n"
        "        if (n_my < 8u) my_u[n_my] = sphere_pts[k].xyz;\n"
        "        alive |= (1u << n_my);\n"
        "        n_my++;\n"
        "    }\n"
        "    threadgroup float4 nb_buf[8][32];\n"
        "    bool done = false;\n"
        "    for (uint zz = zlo; zz <= zhi && !done; zz++) {\n"
        "        for (uint yy = ylo; yy <= yhi && !done; yy++) {\n"
        "            uint base_c = (zz * g.ny + yy) * g.nx;\n"
        "            for (uint xx = xlo; xx <= xhi && !done; xx++) {\n"
        "                uint cid = base_c + xx;\n"
        "                uint s = cell_off[cid];\n"
        "                uint e = cell_off[cid + 1u];\n"
        "                for (uint base_p = s; base_p < e && !done; base_p += 32u) {\n"
        "                    uint p = base_p + tid_sg;\n"
        "                    bool valid = false;\n"
        "                    bool buried = false;\n"
        "                    float4 occ = float4(0.0f);\n"
        "                    if (p < e) {\n"
        "                        uint j = cell_atoms[p];\n"
        "                        if (j != orig_i) {\n"
        "                            float4 prj = sorted_pr[p];\n"
        "                            float rj = prj.w;\n"
        "                            if (isfinite(rj) && rj > 0.0f) {\n"
        "                                float3 dv = prj.xyz - pi;\n"
        "                                float d2 = dot(dv, dv);\n"
        "                                bool extreme = (ri > 1e18f || rj > 1e18f || !(d2 < 1e30f) || !(d2 > 1e-30f));\n"
        "                                if (!extreme) {\n"
        "                                    float rsum = ri + rj;\n"
        "                                    if (d2 < rsum * rsum) {\n"
        "                                        float d = sqrt(d2);\n"
        "                                        if (rj > d + ri) {\n"
        "                                            buried = true;\n"
        "                                        } else if (ri < d + rj) {\n"
        "                                            float3 nv = dv / d;\n"
        "                                            float t = (d / (2.0f * ri)) +\n"
        "                                                ((ri - rj) / (2.0f * ri)) * ((ri + rj) / d);\n"
        "                                            occ = float4(nv, t);\n"
        "                                            valid = true;\n"
        "                                        }\n"
        "                                    }\n"
        "                                } else {\n"
        "                                    float3 hdv = 0.5f * prj.xyz - 0.5f * pi;\n"
        "                                    float hd = norm3_safe(hdv);\n"
        "                                    float sc = max(hd, max(0.5f * ri, 0.5f * rj));\n"
        "                                    if (sc > 0.0f && isfinite(hd)) {\n"
        "                                        float ds = hd / sc, ris = (0.5f * ri) / sc, rjs = (0.5f * rj) / sc;\n"
        "                                        if (ds < ris + rjs) {\n"
        "                                            if (ds == 0.0f) {\n"
        "                                                if (rjs > ris) buried = true;\n"
        "                                            } else if (rjs > ds + ris) {\n"
        "                                                buried = true;\n"
        "                                            } else if (ris < ds + rjs) {\n"
        "                                                float3 nv = (hdv / sc) / ds;\n"
        "                                                float t = (ds / (2.0f * ris)) +\n"
        "                                                    ((ris - rjs) / (2.0f * ris)) * ((ris + rjs) / ds);\n"
        "                                                occ = float4(nv, t);\n"
        "                                                valid = true;\n"
        "                                            }\n"
        "                                        }\n"
        "                                    }\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    if (simd_any(buried)) { alive = 0u; done = true; break; }\n"
        "                    uint rank = simd_prefix_exclusive_sum(valid ? 1u : 0u);\n"
        "                    uint nv = simd_sum(valid ? 1u : 0u);\n"
        "                    if (valid) nb_buf[simd_id][rank] = occ;\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if (nv > 0u && alive != 0u) {\n"
        "                        uint mask = alive;\n"
        "                        for (uint b = 0u; b < n_my; b++) {\n"
        "                            if (((mask >> b) & 1u) == 0u) continue;\n"
        "                            float3 u = (b < 8u) ? my_u[b] : sphere_pts[tid_sg + b * 32u].xyz;\n"
        "                            for (uint q = 0u; q < nv; q++) {\n"
        "                                float4 o = nb_buf[simd_id][q];\n"
        "                                if (dot(u, o.xyz) > o.w) {\n"
        "                                    mask &= ~(1u << b);\n"
        "                                    break;\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                        alive = mask;\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if (simd_all(alive == 0u)) { done = true; break; }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint exposed = simd_sum(popcount(alive));\n"
        "    if (tid_sg == 0u) {\n"
        "        float area = (exposed == 0u) ? 0.0f\n"
        "                                     : ((4.0f * MOL_PI / float(P.n_pts)) * ri * ri * float(exposed));\n"
        "        if (!isfinite(area)) {\n"
        "            atomic_fetch_or_explicit(&stat->status_flags, MOL_ST_RANGE, memory_order_relaxed);\n"
        "            area = 0.0f;\n"
        "        }\n"
        "        area_out[orig_i] = area;\n"
        "        if (P.has_exposed != 0u) exposed_out[orig_i] = exposed;\n"
        "    }\n"
        "}\n"
        "\n"
        "struct SasaRedBlk { float sum_a, sum_e, peak; uint exp_cnt; MolSsq ssq; };\n"
        "\n"
        "kernel void mol_sasa_red_p1(\n"
        "    device const float *area [[buffer(0)]],\n"
        "    device const float *gamma [[buffer(1)]],\n"
        "    device const uint *exposed [[buffer(2)]],\n"
        "    device SasaRedBlk *blks [[buffer(3)]],\n"
        "    device const MolStat *stat [[buffer(4)]],\n"
        "    constant MolSasaP &P [[buffer(5)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]],\n"
        "    uint nbg [[threadgroups_per_grid]]) {\n"
        "    float sa = 0.0f, ca = 0.0f, se = 0.0f, ce = 0.0f, pk = 0.0f;\n"
        "    uint ec = 0u;\n"
        "    MolSsq sq = {0.0f, 0.0f};\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    if (fl == 0u) {\n"
        "        uint stride = nbg * 256u;\n"
        "        for (uint i = P.i_start + bid * 256u + lid; i < P.i_end; i += stride) {\n"
        "            float a = area[i];\n"
        "            float ya = a - ca; float ta = sa + ya; ca = (ta - sa) - ya; sa = ta;\n"
        "            if (P.has_gamma != 0u) {\n"
        "                float e = gamma[i] * a;\n"
        "                float ye = e - ce; float te = se + ye; ce = (te - se) - ye; se = te;\n"
        "            }\n"
        "            if (P.has_exposed != 0u) ec += exposed[i];\n"
        "            sq = ssq_add(sq, a);\n"
        "            pk = max(pk, a);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float t_a[256], t_e[256], t_pk[256];\n"
        "    threadgroup uint t_ec[256];\n"
        "    threadgroup MolSsq t_sq[256];\n"
        "    t_a[lid] = sa; t_e[lid] = se; t_pk[lid] = pk; t_ec[lid] = ec; t_sq[lid] = sq;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            t_a[lid] += t_a[lid + s];\n"
        "            t_e[lid] += t_e[lid + s];\n"
        "            t_pk[lid] = max(t_pk[lid], t_pk[lid + s]);\n"
        "            t_ec[lid] += t_ec[lid + s];\n"
        "            t_sq[lid] = ssq_merge(t_sq[lid], t_sq[lid + s]);\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) blks[bid] = {t_a[0], t_e[0], t_pk[0], t_ec[0], t_sq[0]};\n"
        "}\n"
        "\n"
        "kernel void mol_sasa_red_p2(\n"
        "    device const SasaRedBlk *blks [[buffer(0)]],\n"
        "    device MolStat *stat [[buffer(1)]],\n"
        "    device uint *sum_out [[buffer(2)]],\n"
        "    constant MolSasaP &P [[buffer(3)]],\n"
        "    constant uint &has_sum [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    SasaRedBlk b = lid < P.n_blocks ? blks[lid] : SasaRedBlk{0.0f, 0.0f, 0.0f, 0u, {0.0f, 0.0f}};\n"
        "    threadgroup float t_a[256], t_e[256], t_pk[256];\n"
        "    threadgroup uint t_ec[256];\n"
        "    threadgroup MolSsq t_sq[256];\n"
        "    t_a[lid] = b.sum_a; t_e[lid] = b.sum_e; t_pk[lid] = b.peak;\n"
        "    t_ec[lid] = b.exp_cnt; t_sq[lid] = b.ssq;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            t_a[lid] += t_a[lid + s];\n"
        "            t_e[lid] += t_e[lid + s];\n"
        "            t_pk[lid] = max(t_pk[lid], t_pk[lid + s]);\n"
        "            t_ec[lid] += t_ec[lid + s];\n"
        "            t_sq[lid] = ssq_merge(t_sq[lid], t_sq[lid + s]);\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "        stat->total = t_a[0];\n"
        "        stat->aux = t_e[0];\n"
        "        stat->ssq = t_sq[0];\n"
        "        stat->peak = t_pk[0];\n"
        "        atomic_store_explicit(&stat->count, t_ec[0], memory_order_relaxed);\n"
        "        if (has_sum != 0u) write_summary_words(sum_out, fl, t_ec[0], t_a[0], t_e[0], t_pk[0]);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------- 2. OBC-II Generalized Born (GBSA) Kernels ----------------\n"
        "static inline float hct_eval_dev(float r, float a, float b) {\n"
        "    if (r + b <= a || r <= 0.0f || b <= 0.0f) return 0.0f;\n"
        "    if (r >= a + b) {\n"
        "        float t = b / r;\n"
        "        if (t < 0.25f) {\n"
        "            float t2 = t * t;\n"
        "            float poly = fma(t2, fma(t2, fma(t2, fma(t2, 0.45454547f, 0.44444445f),\n"
        "                             0.42857143f), 0.40000001f), 0.33333334f);\n"
        "            return ((t * t2) / r) * poly;\n"
        "        }\n"
        "    }\n"
        "    float s = max(r, max(a, b));\n"
        "    float rs = r / s, as = a / s, bs = b / s;\n"
        "    float U = rs + bs;\n"
        "    float L = max(as, fabs(rs - bs));\n"
        "    float invL = 1.0f / L, invU = 1.0f / U;\n"
        "    float term = (invL - invU) + 0.25f * (rs - (bs * bs) / rs) * (invU * invU - invL * invL)\n"
        "                 + (0.5f / rs) * log(L / U);\n"
        "    float h = 0.5f * term;\n"
        "    if (as < bs - rs) h += (1.0f / as - invL);\n"
        "    return h / s;\n"
        "}\n"
        "\n"
        "static inline float hct_deriv_dev(float r, float a, float b) {\n"
        "    if (r + b <= a || r <= 0.0f || b <= 0.0f) return 0.0f;\n"
        "    if (r >= a + b) {\n"
        "        float t = b / r;\n"
        "        if (t < 0.25f) {\n"
        "            float t2 = t * t;\n"
        "            float poly = fma(t2, fma(t2, fma(t2, fma(t2, 5.45454550f, 4.44444466f),\n"
        "                             3.42857146f), 2.40000010f), 1.33333337f);\n"
        "            return -(((t * t2) / r) / r) * poly;\n"
        "        }\n"
        "    }\n"
        "    float s = max(r, max(a, b));\n"
        "    float rs = r / s, as = a / s, bs = b / s;\n"
        "    float U = rs + bs;\n"
        "    float L = max(as, fabs(rs - bs));\n"
        "    float invL = 1.0f / L, invU = 1.0f / U;\n"
        "    float br = bs / rs;\n"
        "    float dh = 0.125f * (1.0f + br * br) * (invU * invU - invL * invL)\n"
        "               - (0.25f / (rs * rs)) * log(L / U);\n"
        "    return (dh / s) / s;\n"
        "}\n"
        "\n"
        "kernel void mol_gbsa_validate(\n"
        "    device const float4 *pos_rad [[buffer(0)]],\n"
        "    device const float *charges [[buffer(1)]],\n"
        "    device const float *scales [[buffer(2)]],\n"
        "    device float4 *geom [[buffer(3)]],\n"
        "    device float4 *aux [[buffer(4)]],\n"
        "    device MolStat *stat [[buffer(5)]],\n"
        "    constant MolGbsaP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n) return;\n"
        "    float4 pr = pos_rad[gid];\n"
        "    float q = charges[gid];\n"
        "    float sc = P.has_scales != 0u ? scales[gid] : 0.85f;\n"
        "    uint fl = 0u;\n"
        "    if (!isfinite(pr.x) || !isfinite(pr.y) || !isfinite(pr.z) ||\n"
        "        !isfinite(pr.w) || !isfinite(q) || !isfinite(sc)) {\n"
        "        fl |= MOL_ST_NONFINITE;\n"
        "    } else if (pr.w <= P.offset || sc <= 0.0f) {\n"
        "        fl |= MOL_ST_RANGE;\n"
        "    } else {\n"
        "        float rho = pr.w - P.offset;\n"
        "        float srho = sc * rho;\n"
        "        if (!isfinite(rho) || !isfinite(srho)) {\n"
        "            fl |= MOL_ST_RANGE;\n"
        "        } else {\n"
        "            geom[gid] = float4(pr.xyz, rho);\n"
        "            aux[gid] = float4(q, srho, pr.w, 0.0f);\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) atomic_fetch_or_explicit(&stat->status_flags, fl, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void mol_gbsa_pass1(\n"
        "    device const float4 *geom [[buffer(0)]],\n"
        "    device const float4 *aux [[buffer(1)]],\n"
        "    device float *born_rad [[buffer(2)]],\n"
        "    device float *dR_dI [[buffer(3)]],\n"
        "    device MolStat *stat [[buffer(4)]],\n"
        "    constant MolGbsaP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint i = P.i_start + gid;\n"
        "    bool active = (i < P.i_end);\n"
        "    float4 gi = active ? geom[i] : float4(0.0f);\n"
        "    float4 ai_v = active ? aux[i] : float4(0.0f);\n"
        "    float3 pi = gi.xyz;\n"
        "    float rho_i = gi.w;\n"
        "    float rraw = ai_v.z;\n"
        "    float sum_I = 0.0f;\n"
        "    threadgroup float4 tg_pos[128];\n"
        "    threadgroup float tg_srho[128];\n"
        "    for (uint j0 = 0u; j0 < P.n; j0 += 128u) {\n"
        "        if (lid < 128u) {\n"
        "            uint jj = j0 + lid;\n"
        "            if (jj < P.n) {\n"
        "                tg_pos[lid] = geom[jj];\n"
        "                tg_srho[lid] = aux[jj].y;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (active) {\n"
        "            uint lim = min(128u, P.n - j0);\n"
        "            for (uint t = 0u; t < lim; t++) {\n"
        "                uint jj = j0 + t;\n"
        "                if (jj == i) continue;\n"
        "                float3 dv = pi - tg_pos[t].xyz;\n"
        "                float d2 = dot(dv, dv);\n"
        "                float b = tg_srho[t];\n"
        "                float h;\n"
        "                if (d2 > 1e-30f && d2 < 1e30f) {\n"
        "                    float inv_r = rsqrt(d2);\n"
        "                    float ab = rho_i + b;\n"
        "                    float tv = b * inv_r;\n"
        "                    if (tv < 0.25f && d2 >= ab * ab) {\n"
        "                        float t2 = tv * tv;\n"
        "                        float poly = fma(t2, fma(t2, fma(t2, fma(t2, 0.45454547f, 0.44444445f),\n"
        "                                         0.42857143f), 0.40000001f), 0.33333334f);\n"
        "                        h = (tv * t2 * inv_r) * poly;\n"
        "                    } else {\n"
        "                        h = hct_eval_dev(d2 * inv_r, rho_i, b);\n"
        "                    }\n"
        "                } else {\n"
        "                    h = hct_eval_dev(norm3_safe(dv), rho_i, b);\n"
        "                }\n"
        "                sum_I += h;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (!active) return;\n"
        "    float psi = rho_i * sum_I;\n"
        "    float u = fma(psi, fma(psi, fma(P.gamma, psi, -P.beta), P.alpha), 0.0f);\n"
        "    float du = P.alpha - 2.0f * P.beta * psi + 3.0f * P.gamma * psi * psi;\n"
        "    float au = fabs(u);\n"
        "    float e_m2 = exp(-2.0f * au);\n"
        "    float th = (au <= 10.0f) ? tanh(u) : copysign(1.0f - (2.0f * e_m2) / (1.0f + e_m2), u);\n"
        "    float sech = (2.0f * exp(-au)) / (1.0f + e_m2);\n"
        "    float inv_R = (P.offset == 0.0f && u > 0.0f)\n"
        "                  ? (((2.0f * e_m2) / (1.0f + e_m2)) / rraw)\n"
        "                  : (1.0f / rho_i - th / rraw);\n"
        "    if (!(inv_R > 0.0f) || !isfinite(inv_R)) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, MOL_ST_RANGE, memory_order_relaxed);\n"
        "        born_rad[i] = rho_i; dR_dI[i] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    float R = 1.0f / inv_R;\n"
        "    float dR_k = (au > 45.0f) ? 0.0f : ((rho_i / rraw) * (sech * sech) * du);\n"
        "    if (!isfinite(R) || !isfinite(dR_k)) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, MOL_ST_RANGE, memory_order_relaxed);\n"
        "    }\n"
        "    born_rad[i] = R;\n"
        "    dR_dI[i] = dR_k;\n"
        "}\n"
        "\n"
        "kernel void mol_gbsa_pass2(\n"
        "    device const float4 *geom [[buffer(0)]],\n"
        "    device const float4 *aux [[buffer(1)]],\n"
        "    device const float *born_rad [[buffer(2)]],\n"
        "    device const float *dR_dI [[buffer(3)]],\n"
        "    device float4 *force_out [[buffer(4)]],\n"
        "    device float *B_out [[buffer(5)]],\n"
        "    device float *e_atom [[buffer(6)]],\n"
        "    device MolStat *stat [[buffer(7)]],\n"
        "    constant MolGbsaP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint i = P.i_start + gid;\n"
        "    bool active = (i < P.i_end);\n"
        "    float3 pi = active ? geom[i].xyz : float3(0.0f);\n"
        "    float qi = active ? aux[i].x : 0.0f;\n"
        "    float Ri = active ? born_rad[i] : 1.0f;\n"
        "    bool ri_norm = (Ri > 1e-14f && Ri < 1e14f);\n"
        "    float esum = active ? ((qi * qi) / Ri) : 0.0f;\n"
        "    float ecomp = 0.0f;\n"
        "    float bsum = active ? (qi * qi) : 0.0f;\n"
        "    float bcomp = 0.0f;\n"
        "    float3 fdir = float3(0.0f);\n"
        "    threadgroup float4 tg_pr[128];\n"
        "    threadgroup float tg_q[128];\n"
        "    for (uint j0 = 0u; j0 < P.n; j0 += 128u) {\n"
        "        if (lid < 128u) {\n"
        "            uint jj = j0 + lid;\n"
        "            if (jj < P.n) {\n"
        "                tg_pr[lid] = float4(geom[jj].xyz, born_rad[jj]);\n"
        "                tg_q[lid] = aux[jj].x;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (active) {\n"
        "            uint lim = min(128u, P.n - j0);\n"
        "            for (uint t = 0u; t < lim; t++) {\n"
        "                uint jj = j0 + t;\n"
        "                if (jj == i) continue;\n"
        "                float4 prj = tg_pr[t];\n"
        "                float3 dv = pi - prj.xyz;\n"
        "                float Rj = prj.w;\n"
        "                float qq = qi * tg_q[t];\n"
        "                float d2 = dot(dv, dv);\n"
        "                float f, expD, expD_1pD, D, q_f, q_f3, bt;\n"
        "                if (ri_norm && Rj > 1e-14f && Rj < 1e14f && d2 < 1e28f) {\n"
        "                    float RR = Ri * Rj;\n"
        "                    D = 0.25f * (d2 / RR);\n"
        "                    if (D < 88.0f) {\n"
        "                        expD = exp(-D);\n"
        "                        expD_1pD = expD * (1.0f + D);\n"
        "                    } else {\n"
        "                        expD = 0.0f;\n"
        "                        expD_1pD = 0.0f;\n"
        "                    }\n"
        "                    float f2 = fma(RR, expD, d2);\n"
        "                    float inv_f = rsqrt(f2);\n"
        "                    float inv_f2 = inv_f * inv_f;\n"
        "                    q_f = qq * inv_f;\n"
        "                    q_f3 = q_f * inv_f2;\n"
        "                    bt = (qq * (Ri * inv_f)) * ((RR * inv_f2) * expD_1pD);\n"
        "                } else {\n"
        "                    float d = norm3_safe(dv);\n"
        "                    float s = max(d, max(Ri, Rj));\n"
        "                    float ds = d / s, ris = Ri / s, rjs = Rj / s;\n"
        "                    float rrs = ris * rjs;\n"
        "                    D = (rrs > 0.0f) ? (0.25f * ((ds * ds) / rrs)) : 100.0f;\n"
        "                    if (D < 88.0f) {\n"
        "                        expD = exp(-D);\n"
        "                        expD_1pD = expD * (1.0f + D);\n"
        "                    } else {\n"
        "                        expD = 0.0f;\n"
        "                        expD_1pD = 0.0f;\n"
        "                    }\n"
        "                    float fs = sqrt(fma(rrs, expD, ds * ds));\n"
        "                    f = fs * s;\n"
        "                    q_f = qq / f;\n"
        "                    q_f3 = (q_f / f) / f;\n"
        "                    bt = (qq * (ris / fs)) * ((rrs / (fs * fs)) * expD_1pD);\n"
        "                }\n"
        "                float ye = q_f - ecomp; float te = esum + ye; ecomp = (te - esum) - ye; esum = te;\n"
        "                if (P.has_forces != 0u) {\n"
        "                    float dc = q_f3 * fma(-0.25f, expD, 1.0f);\n"
        "                    fdir = fma(dv, dc, fdir);\n"
        "                    float yb = bt - bcomp; float tb = bsum + yb; bcomp = (tb - bsum) - yb; bsum = tb;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (!active) return;\n"
        "    float ei = -0.5f * P.tau * esum;\n"
        "    e_atom[i] = ei;\n"
        "    if (!isfinite(ei)) atomic_fetch_or_explicit(&stat->status_flags, MOL_ST_RANGE, memory_order_relaxed);\n"
        "    if (P.has_forces != 0u) {\n"
        "        float B = dR_dI[i] * (0.5f * P.tau * bsum);\n"
        "        float3 F = -P.tau * fdir;\n"
        "        if (!isfinite(B) || !isfinite(F.x) || !isfinite(F.y) || !isfinite(F.z)) {\n"
        "            atomic_fetch_or_explicit(&stat->status_flags, MOL_ST_RANGE, memory_order_relaxed);\n"
        "        }\n"
        "        B_out[i] = B;\n"
        "        force_out[i] = float4(F, 0.0f);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mol_gbsa_pass3(\n"
        "    device const float4 *geom [[buffer(0)]],\n"
        "    device const float4 *aux [[buffer(1)]],\n"
        "    device const float *B_in [[buffer(2)]],\n"
        "    device float4 *force_out [[buffer(3)]],\n"
        "    device MolStat *stat [[buffer(4)]],\n"
        "    constant MolGbsaP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint i = P.i_start + gid;\n"
        "    bool active = (i < P.i_end);\n"
        "    float4 gi = active ? geom[i] : float4(0.0f);\n"
        "    float3 pi = gi.xyz;\n"
        "    float ai = gi.w;\n"
        "    float bi = active ? aux[i].y : 0.0f;\n"
        "    float Bi = active ? B_in[i] : 0.0f;\n"
        "    float3 fb = float3(0.0f);\n"
        "    threadgroup float4 tg_pos[128];\n"
        "    threadgroup float2 tg_sb[128];\n"
        "    for (uint j0 = 0u; j0 < P.n; j0 += 128u) {\n"
        "        if (lid < 128u) {\n"
        "            uint jj = j0 + lid;\n"
        "            if (jj < P.n) {\n"
        "                tg_pos[lid] = geom[jj];\n"
        "                tg_sb[lid] = float2(aux[jj].y, B_in[jj]);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (active) {\n"
        "            uint lim = min(128u, P.n - j0);\n"
        "            for (uint t = 0u; t < lim; t++) {\n"
        "                uint jj = j0 + t;\n"
        "                if (jj == i) continue;\n"
        "                float4 gj = tg_pos[t];\n"
        "                float3 dv = pi - gj.xyz;\n"
        "                float d2 = dot(dv, dv);\n"
        "                float2 sb = tg_sb[t];\n"
        "                float coef;\n"
        "                if (d2 > 1e-30f && d2 < 1e30f) {\n"
        "                    float inv_r = rsqrt(d2);\n"
        "                    float inv_r2 = inv_r * inv_r;\n"
        "                    float t1 = sb.x * inv_r;\n"
        "                    float ab1 = ai + sb.x;\n"
        "                    float dh_ij;\n"
        "                    if (t1 < 0.25f && d2 >= ab1 * ab1) {\n"
        "                        float t2 = t1 * t1;\n"
        "                        float poly = fma(t2, fma(t2, fma(t2, fma(t2, 5.45454550f, 4.44444466f),\n"
        "                                         3.42857146f), 2.40000010f), 1.33333337f);\n"
        "                        dh_ij = -(t1 * t2 * inv_r2) * poly;\n"
        "                    } else {\n"
        "                        dh_ij = hct_deriv_dev(d2 * inv_r, ai, sb.x);\n"
        "                    }\n"
        "                    float t3 = bi * inv_r;\n"
        "                    float ab2 = gj.w + bi;\n"
        "                    float dh_ji;\n"
        "                    if (t3 < 0.25f && d2 >= ab2 * ab2) {\n"
        "                        float t2 = t3 * t3;\n"
        "                        float poly = fma(t2, fma(t2, fma(t2, fma(t2, 5.45454550f, 4.44444466f),\n"
        "                                         3.42857146f), 2.40000010f), 1.33333337f);\n"
        "                        dh_ji = -(t3 * t2 * inv_r2) * poly;\n"
        "                    } else {\n"
        "                        dh_ji = hct_deriv_dev(d2 * inv_r, gj.w, bi);\n"
        "                    }\n"
        "                    coef = -(Bi * dh_ij + sb.y * dh_ji) * inv_r;\n"
        "                } else {\n"
        "                    float d = norm3_safe(dv);\n"
        "                    if (d <= 0.0f) continue;\n"
        "                    float dh_ij = hct_deriv_dev(d, ai, sb.x);\n"
        "                    float dh_ji = hct_deriv_dev(d, gj.w, bi);\n"
        "                    coef = -(Bi * dh_ij + sb.y * dh_ji) / d;\n"
        "                }\n"
        "                fb = fma(dv, coef, fb);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (!active) return;\n"
        "    float3 ft = force_out[i].xyz + fb;\n"
        "    if (!isfinite(ft.x) || !isfinite(ft.y) || !isfinite(ft.z)) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, MOL_ST_RANGE, memory_order_relaxed);\n"
        "    }\n"
        "    force_out[i] = float4(ft, 0.0f);\n"
        "}\n"
        "\n"
        "struct GbsaRedBlk { float sum_e, peak; MolSsq ssq; };\n"
        "\n"
        "kernel void mol_gbsa_red_p1(\n"
        "    device const float *e_atom [[buffer(0)]],\n"
        "    device const float4 *force_out [[buffer(1)]],\n"
        "    device const float *born_rad [[buffer(2)]],\n"
        "    device GbsaRedBlk *blks [[buffer(3)]],\n"
        "    device const MolStat *stat [[buffer(4)]],\n"
        "    constant MolGbsaP &P [[buffer(5)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]],\n"
        "    uint nbg [[threadgroups_per_grid]]) {\n"
        "    float se = 0.0f, ce = 0.0f, pk = 0.0f;\n"
        "    MolSsq sq = {0.0f, 0.0f};\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    if (fl == 0u) {\n"
        "        uint stride = nbg * 256u;\n"
        "        for (uint i = P.i_start + bid * 256u + lid; i < P.i_end; i += stride) {\n"
        "            float e = e_atom[i];\n"
        "            float ye = e - ce; float te = se + ye; ce = (te - se) - ye; se = te;\n"
        "            float mag = P.has_forces != 0u ? norm3_safe(force_out[i].xyz) : fabs(born_rad[i]);\n"
        "            sq = ssq_add(sq, mag);\n"
        "            pk = max(pk, mag);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float t_e[256], t_pk[256];\n"
        "    threadgroup MolSsq t_sq[256];\n"
        "    t_e[lid] = se; t_pk[lid] = pk; t_sq[lid] = sq;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            t_e[lid] += t_e[lid + s];\n"
        "            t_pk[lid] = max(t_pk[lid], t_pk[lid + s]);\n"
        "            t_sq[lid] = ssq_merge(t_sq[lid], t_sq[lid + s]);\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) blks[bid] = {t_e[0], t_pk[0], t_sq[0]};\n"
        "}\n"
        "\n"
        "kernel void mol_gbsa_red_p2(\n"
        "    device const GbsaRedBlk *blks [[buffer(0)]],\n"
        "    device MolStat *stat [[buffer(1)]],\n"
        "    device uint *sum_out [[buffer(2)]],\n"
        "    constant MolGbsaP &P [[buffer(3)]],\n"
        "    constant uint &has_sum [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    GbsaRedBlk b = lid < P.n_blocks ? blks[lid] : GbsaRedBlk{0.0f, 0.0f, {0.0f, 0.0f}};\n"
        "    threadgroup float t_e[256], t_pk[256];\n"
        "    threadgroup MolSsq t_sq[256];\n"
        "    t_e[lid] = b.sum_e; t_pk[lid] = b.peak; t_sq[lid] = b.ssq;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            t_e[lid] += t_e[lid + s];\n"
        "            t_pk[lid] = max(t_pk[lid], t_pk[lid + s]);\n"
        "            t_sq[lid] = ssq_merge(t_sq[lid], t_sq[lid + s]);\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "        float rms = t_sq[0].sc * sqrt(t_sq[0].ss / float(max(P.i_end - P.i_start, 1u)));\n"
        "        stat->total = t_e[0];\n"
        "        stat->ssq = t_sq[0];\n"
        "        stat->peak = t_pk[0];\n"
        "        if (has_sum != 0u) write_summary_words(sum_out, fl, P.n, t_e[0], rms, t_pk[0]);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal Shading Language Source (MTLMathModeSafe)
// Part 2: 3D NPBE Multigrid, 3D FFT Docking, Kabsch SO(3) & Contact Maps/RDF
// ---------------------------------------------------------------------------

static NSString *mol_metal_source_part2(void)
{
    static const char src[] =
        "// ---------------- 3. 3D Linearized & Nonlinear PB Multigrid ----------------\n"
        "static inline float harmonic_mean_dev(float a, float b) {\n"
        "    return a >= b ? (2.0f * b) / (1.0f + b / a) : (2.0f * a) / (1.0f + a / b);\n"
        "}\n"
        "\n"
        "static inline float pb_sinh_safe(float u) {\n"
        "    return sinh(clamp(u, -80.0f, 80.0f));\n"
        "}\n"
        "\n"
        "static inline float pb_cosh_safe(float u) {\n"
        "    return cosh(min(fabs(u), 40.0f));\n"
        "}\n"
        "\n"
        "static inline float pb_newton_step_dev(float u, float s_diag, float s_nb,\n"
        "                                       float k2, float rhs, uint nonlinear) {\n"
        "    if (nonlinear == 0u || k2 <= 0.0f) {\n"
        "        float den = s_diag + k2;\n"
        "        return den > 0.0f ? (rhs + s_nb) / den : 0.0f;\n"
        "    }\n"
        "    for (int it = 0; it < 2; it++) {\n"
        "        float au = fabs(u);\n"
        "        float delta;\n"
        "        if (au <= 40.0f) {\n"
        "            float sh = sinh(u);\n"
        "            float ch = cosh(u);\n"
        "            float g = s_diag * u - s_nb + k2 * sh - rhs;\n"
        "            float gp = s_diag + k2 * ch;\n"
        "            delta = (gp > 0.0f && isfinite(g) && isfinite(gp)) ? (-g / gp) : 0.0f;\n"
        "        } else {\n"
        "            float lin_rhs = rhs + s_nb - s_diag * u;\n"
        "            float ar = fabs(lin_rhs) / k2;\n"
        "            if (ar > 1.0f && isfinite(ar)) {\n"
        "                float target = copysign(log(2.0f * ar), lin_rhs);\n"
        "                delta = target - u;\n"
        "            } else {\n"
        "                delta = -copysign(4.0f, u);\n"
        "            }\n"
        "        }\n"
        "        delta = clamp(delta, -4.0f, 4.0f);\n"
        "        u += delta;\n"
        "        if (fabs(delta) < 1e-6f) break;\n"
        "    }\n"
        "    return u;\n"
        "}\n"
        "\n"
        "kernel void mol_pb_validate_init(\n"
        "    device const float *eps [[buffer(0)]],\n"
        "    device const float *k2 [[buffer(1)]],\n"
        "    device const float *rho [[buffer(2)]],\n"
        "    device const float *phi_init [[buffer(3)]],\n"
        "    device float *phi_out [[buffer(4)]],\n"
        "    device MolStat *stat [[buffer(5)]],\n"
        "    constant MolPbLvP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    ulong n = ulong(P.nx) * ulong(P.ny) * ulong(P.nz);\n"
        "    if (ulong(gid) >= n) return;\n"
        "    float e = eps[gid], k = k2[gid], r = rho[gid];\n"
        "    float p0 = P.has_init != 0u ? phi_init[gid] : 0.0f;\n"
        "    uint fl = 0u;\n"
        "    if (!isfinite(e) || !isfinite(k) || !isfinite(r) || !isfinite(p0)) fl |= MOL_ST_NONFINITE;\n"
        "    else if (e <= 0.0f || k < 0.0f) fl |= MOL_ST_RANGE;\n"
        "    if (fl != 0u) atomic_fetch_or_explicit(&stat->status_flags, fl, memory_order_relaxed);\n"
        "    phi_out[gid] = p0;\n"
        "}\n"
        "\n"
        "kernel void mol_pb_rbgs(\n"
        "    device float *phi [[buffer(0)]],\n"
        "    device const float *eps [[buffer(1)]],\n"
        "    device const float *k2 [[buffer(2)]],\n"
        "    device const float *rhs [[buffer(3)]],\n"
        "    device const MolStat *stat [[buffer(4)]],\n"
        "    constant MolPbLvP &P [[buffer(5)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint z_lo = P.fixed_bc != 0u ? 1u : 0u;\n"
        "    uint y_lo = P.fixed_bc != 0u ? 1u : 0u;\n"
        "    uint x_lo = P.fixed_bc != 0u ? 1u : 0u;\n"
        "    uint z_hi = P.fixed_bc != 0u ? (P.nz - 1u) : P.nz;\n"
        "    uint y_hi = P.fixed_bc != 0u ? (P.ny - 1u) : P.ny;\n"
        "    uint x_hi = P.fixed_bc != 0u ? (P.nx - 1u) : P.nx;\n"
        "    uint z = z_lo + gid.z;\n"
        "    uint y = y_lo + gid.y;\n"
        "    if (z >= z_hi || y >= y_hi) return;\n"
        "    uint x0 = x_lo + (((x_lo + y + z) & 1u) != P.color ? 1u : 0u);\n"
        "    uint x = x0 + (gid.x << 1);\n"
        "    if (x >= x_hi) return;\n"
        "    ulong nx = ulong(P.nx), plane = nx * ulong(P.ny);\n"
        "    ulong idx = ulong(z) * plane + ulong(y) * nx + ulong(x);\n"
        "    float ec = eps[idx];\n"
        "    float exm = x > 0u ? harmonic_mean_dev(ec, eps[idx - 1ul]) : (2.0f * ec);\n"
        "    float exp_ = x + 1u < P.nx ? harmonic_mean_dev(ec, eps[idx + 1ul]) : (2.0f * ec);\n"
        "    float eym = y > 0u ? harmonic_mean_dev(ec, eps[idx - nx]) : (2.0f * ec);\n"
        "    float eyp = y + 1u < P.ny ? harmonic_mean_dev(ec, eps[idx + nx]) : (2.0f * ec);\n"
        "    float ezm = z > 0u ? harmonic_mean_dev(ec, eps[idx - plane]) : (2.0f * ec);\n"
        "    float ezp = z + 1u < P.nz ? harmonic_mean_dev(ec, eps[idx + plane]) : (2.0f * ec);\n"
        "    float pxm = x > 0u ? phi[idx - 1ul] : 0.0f;\n"
        "    float pxp = x + 1u < P.nx ? phi[idx + 1ul] : 0.0f;\n"
        "    float pym = y > 0u ? phi[idx - nx] : 0.0f;\n"
        "    float pyp = y + 1u < P.ny ? phi[idx + nx] : 0.0f;\n"
        "    float pzm = z > 0u ? phi[idx - plane] : 0.0f;\n"
        "    float pzp = z + 1u < P.nz ? phi[idx + plane] : 0.0f;\n"
        "    float s_diag = (exm + exp_ + eym + eyp + ezm + ezp) * P.inv_h2;\n"
        "    float s_nb = (exm * pxm + exp_ * pxp + eym * pym + eyp * pyp +\n"
        "                  ezm * pzm + ezp * pzp) * P.inv_h2;\n"
        "    phi[idx] = pb_newton_step_dev(phi[idx], s_diag, s_nb, k2[idx], rhs[idx], P.nonlinear);\n"
        "}\n"
        "\n"
        "// Coarsest-level exact RB-GS solver completely in threadgroup SRAM (n <= 512)\n"
        "kernel void mol_pb_coarse_tg(\n"
        "    device float *phi [[buffer(0)]],\n"
        "    device const float *eps [[buffer(1)]],\n"
        "    device const float *k2 [[buffer(2)]],\n"
        "    device const float *rhs [[buffer(3)]],\n"
        "    device const MolStat *stat [[buffer(4)]],\n"
        "    constant MolPbLvP &P [[buffer(5)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint nx = P.nx, ny = P.ny, nz = P.nz;\n"
        "    uint plane = nx * ny, n = plane * nz;\n"
        "    threadgroup float sm_p[512], sm_e[512], sm_k[512], sm_r[512];\n"
        "    for (uint i = lid; i < n; i += 256u) {\n"
        "        sm_p[i] = phi[i]; sm_e[i] = eps[i]; sm_k[i] = k2[i]; sm_r[i] = rhs[i];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint it = 0u; it < P.iters; it++) {\n"
        "        for (uint col = 0u; col < 2u; col++) {\n"
        "            for (uint i = lid; i < n; i += 256u) {\n"
        "                uint z = i / plane;\n"
        "                uint rem = i - z * plane;\n"
        "                uint y = rem / nx;\n"
        "                uint x = rem - y * nx;\n"
        "                if (((x + y + z) & 1u) != col) continue;\n"
        "                if (P.fixed_bc != 0u && (x == 0u || x + 1u == nx ||\n"
        "                    y == 0u || y + 1u == ny || z == 0u || z + 1u == nz)) continue;\n"
        "                float ec = sm_e[i];\n"
        "                float exm = x > 0u ? harmonic_mean_dev(ec, sm_e[i - 1u]) : (2.0f * ec);\n"
        "                float exp_ = x + 1u < nx ? harmonic_mean_dev(ec, sm_e[i + 1u]) : (2.0f * ec);\n"
        "                float eym = y > 0u ? harmonic_mean_dev(ec, sm_e[i - nx]) : (2.0f * ec);\n"
        "                float eyp = y + 1u < ny ? harmonic_mean_dev(ec, sm_e[i + nx]) : (2.0f * ec);\n"
        "                float ezm = z > 0u ? harmonic_mean_dev(ec, sm_e[i - plane]) : (2.0f * ec);\n"
        "                float ezp = z + 1u < nz ? harmonic_mean_dev(ec, sm_e[i + plane]) : (2.0f * ec);\n"
        "                float pxm = x > 0u ? sm_p[i - 1u] : 0.0f;\n"
        "                float pxp = x + 1u < nx ? sm_p[i + 1u] : 0.0f;\n"
        "                float pym = y > 0u ? sm_p[i - nx] : 0.0f;\n"
        "                float pyp = y + 1u < ny ? sm_p[i + nx] : 0.0f;\n"
        "                float pzm = z > 0u ? sm_p[i - plane] : 0.0f;\n"
        "                float pzp = z + 1u < nz ? sm_p[i + plane] : 0.0f;\n"
        "                float s_diag = (exm + exp_ + eym + eyp + ezm + ezp) * P.inv_h2;\n"
        "                float s_nb = (exm * pxm + exp_ * pxp + eym * pym + eyp * pyp +\n"
        "                              ezm * pzm + ezp * pzp) * P.inv_h2;\n"
        "                float den = s_diag + sm_k[i];\n"
        "                sm_p[i] = den > 0.0f ? (sm_r[i] + s_nb) / den : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    for (uint i = lid; i < n; i += 256u) phi[i] = sm_p[i];\n"
        "}\n"
        "\n"
        "kernel void mol_pb_resid(\n"
        "    device const float *phi [[buffer(0)]],\n"
        "    device const float *eps [[buffer(1)]],\n"
        "    device const float *k2 [[buffer(2)]],\n"
        "    device const float *rhs [[buffer(3)]],\n"
        "    device float *r_out [[buffer(4)]],\n"
        "    device float *keff_out [[buffer(5)]],\n"
        "    device const MolStat *stat [[buffer(6)]],\n"
        "    constant MolPbLvP &P [[buffer(7)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint x = gid.x, y = gid.y, z = gid.z;\n"
        "    if (x >= P.nx || y >= P.ny || z >= P.nz) return;\n"
        "    ulong nx = ulong(P.nx), plane = nx * ulong(P.ny);\n"
        "    ulong idx = ulong(z) * plane + ulong(y) * nx + ulong(x);\n"
        "    if (P.fixed_bc != 0u && (x == 0u || x + 1u == P.nx ||\n"
        "        y == 0u || y + 1u == P.ny || z == 0u || z + 1u == P.nz)) {\n"
        "        r_out[idx] = 0.0f;\n"
        "        if (P.write_keff != 0u) keff_out[idx] = k2[idx];\n"
        "        return;\n"
        "    }\n"
        "    float ec = eps[idx], pc = phi[idx];\n"
        "    float exm = x > 0u ? harmonic_mean_dev(ec, eps[idx - 1ul]) : (2.0f * ec);\n"
        "    float exp_ = x + 1u < P.nx ? harmonic_mean_dev(ec, eps[idx + 1ul]) : (2.0f * ec);\n"
        "    float eym = y > 0u ? harmonic_mean_dev(ec, eps[idx - nx]) : (2.0f * ec);\n"
        "    float eyp = y + 1u < P.ny ? harmonic_mean_dev(ec, eps[idx + nx]) : (2.0f * ec);\n"
        "    float ezm = z > 0u ? harmonic_mean_dev(ec, eps[idx - plane]) : (2.0f * ec);\n"
        "    float ezp = z + 1u < P.nz ? harmonic_mean_dev(ec, eps[idx + plane]) : (2.0f * ec);\n"
        "    float pxm = x > 0u ? phi[idx - 1ul] : 0.0f;\n"
        "    float pxp = x + 1u < P.nx ? phi[idx + 1ul] : 0.0f;\n"
        "    float pym = y > 0u ? phi[idx - nx] : 0.0f;\n"
        "    float pyp = y + 1u < P.ny ? phi[idx + nx] : 0.0f;\n"
        "    float pzm = z > 0u ? phi[idx - plane] : 0.0f;\n"
        "    float pzp = z + 1u < P.nz ? phi[idx + plane] : 0.0f;\n"
        "    float lap = (exm * (pc - pxm) + exp_ * (pc - pxp) + eym * (pc - pym) +\n"
        "                 eyp * (pc - pyp) + ezm * (pc - pzm) + ezp * (pc - pzp)) * P.inv_h2;\n"
        "    float k2c = k2[idx];\n"
        "    float nl = P.nonlinear != 0u ? (k2c > 0.0f ? k2c * pb_sinh_safe(pc) : 0.0f) : (k2c * pc);\n"
        "    r_out[idx] = rhs[idx] - (lap + nl);\n"
        "    if (P.write_keff != 0u) {\n"
        "        float ke = P.nonlinear != 0u ? (k2c > 0.0f ? k2c * pb_cosh_safe(pc) : 0.0f) : k2c;\n"
        "        keff_out[idx] = min(ke, 1e18f);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mol_pb_restrict(\n"
        "    device const float *src0 [[buffer(0)]],\n"
        "    device const float *src1 [[buffer(1)]],\n"
        "    device const float *src2 [[buffer(2)]],\n"
        "    device float *dst0 [[buffer(3)]],\n"
        "    device float *dst1 [[buffer(4)]],\n"
        "    device float *dst2 [[buffer(5)]],\n"
        "    device const MolStat *stat [[buffer(6)]],\n"
        "    constant MolPbLvP &P [[buffer(7)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint cx = gid.x, cy = gid.y, cz = gid.z;\n"
        "    if (cx >= P.cnx || cy >= P.cny || cz >= P.cnz) return;\n"
        "    ulong fnx = ulong(P.nx), fplane = fnx * ulong(P.ny);\n"
        "    ulong cnx = ulong(P.cnx), cplane = cnx * ulong(P.cny);\n"
        "    ulong cidx = ulong(cz) * cplane + ulong(cy) * cnx + ulong(cx);\n"
        "    bool w1 = (P.color & 1u) != 0u;\n"
        "    bool w2 = (P.color & 2u) != 0u;\n"
        "    if (P.is_vertex == 0u) {\n"
        "        ulong b0 = ulong(cz << 1) * fplane + ulong(cy << 1) * fnx + ulong(cx << 1);\n"
        "        ulong b1 = b0 + fplane;\n"
        "        dst0[cidx] = 0.125f * ((src0[b0] + src0[b0 + 1ul] + src0[b0 + fnx] + src0[b0 + fnx + 1ul]) +\n"
        "                               (src0[b1] + src0[b1 + 1ul] + src0[b1 + fnx] + src0[b1 + fnx + 1ul]));\n"
        "        if (w1) {\n"
        "            dst1[cidx] = 0.125f * ((src1[b0] + src1[b0 + 1ul] + src1[b0 + fnx] + src1[b0 + fnx + 1ul]) +\n"
        "                                   (src1[b1] + src1[b1 + 1ul] + src1[b1 + fnx] + src1[b1 + fnx + 1ul]));\n"
        "        }\n"
        "        if (w2) {\n"
        "            dst2[cidx] = 0.125f * ((src2[b0] + src2[b0 + 1ul] + src2[b0 + fnx] + src2[b0 + fnx + 1ul]) +\n"
        "                                   (src2[b1] + src2[b1 + 1ul] + src2[b1 + fnx] + src2[b1 + fnx + 1ul]));\n"
        "        }\n"
        "    } else {\n"
        "        ulong fidx = ulong(cz << 1) * fplane + ulong(cy << 1) * fnx + ulong(cx << 1);\n"
        "        if (cx == 0u || cx + 1u == P.cnx || cy == 0u || cy + 1u == P.cny || cz == 0u || cz + 1u == P.cnz) {\n"
        "            dst0[cidx] = 0.0f;\n"
        "            if (w1) dst1[cidx] = src1[fidx];\n"
        "            if (w2) dst2[cidx] = src2[fidx];\n"
        "            return;\n"
        "        }\n"
        "        float rs = 0.0f, es = 0.0f, ks = 0.0f;\n"
        "        for (int dz = -1; dz <= 1; dz++) {\n"
        "            float wz = dz == 0 ? 0.5f : 0.25f;\n"
        "            for (int dy = -1; dy <= 1; dy++) {\n"
        "                float wyz = wz * (dy == 0 ? 0.5f : 0.25f);\n"
        "                ulong rbase = ulong(int(cz << 1) + dz) * fplane + ulong(int(cy << 1) + dy) * fnx + ulong(cx << 1);\n"
        "                for (int dx = -1; dx <= 1; dx++) {\n"
        "                    float w = wyz * (dx == 0 ? 0.5f : 0.25f);\n"
        "                    ulong fi = ulong(long(rbase) + long(dx));\n"
        "                    rs += w * src0[fi];\n"
        "                    if (w1) es += w * src1[fi];\n"
        "                    if (w2) ks += w * src2[fi];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        dst0[cidx] = rs;\n"
        "        if (w1) dst1[cidx] = es;\n"
        "        if (w2) dst2[cidx] = ks;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float pb_c_ld_dev(device const float *e, ulong plane, uint nx, uint ny, uint nz,\n"
        "                                int x, int y, int z) {\n"
        "    float sgn = 1.0f;\n"
        "    if (x < 0) { x = 0; sgn = -sgn; } else if (x >= int(nx)) { x = int(nx) - 1; sgn = -sgn; }\n"
        "    if (y < 0) { y = 0; sgn = -sgn; } else if (y >= int(ny)) { y = int(ny) - 1; sgn = -sgn; }\n"
        "    if (z < 0) { z = 0; sgn = -sgn; } else if (z >= int(nz)) { z = int(nz) - 1; sgn = -sgn; }\n"
        "    return sgn * e[ulong(z) * plane + ulong(y) * ulong(nx) + ulong(x)];\n"
        "}\n"
        "\n"
        "kernel void mol_pb_prolong_add(\n"
        "    device const float *e_c [[buffer(0)]],\n"
        "    device float *p_f [[buffer(1)]],\n"
        "    device const MolStat *stat [[buffer(2)]],\n"
        "    constant MolPbLvP &P [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint fx = gid.x, fy = gid.y, fz = gid.z;\n"
        "    if (fx >= P.nx || fy >= P.ny || fz >= P.nz) return;\n"
        "    if (P.fixed_bc != 0u && (fx == 0u || fx + 1u == P.nx ||\n"
        "        fy == 0u || fy + 1u == P.ny || fz == 0u || fz + 1u == P.nz)) return;\n"
        "    ulong fnx = ulong(P.nx), fplane = fnx * ulong(P.ny);\n"
        "    ulong cnx = ulong(P.cnx), cplane = cnx * ulong(P.cny);\n"
        "    float corr;\n"
        "    if (P.is_vertex == 0u) {\n"
        "        int cx0 = int(fx >> 1), cx1 = cx0 + ((fx & 1u) != 0u ? 1 : -1);\n"
        "        int cy0 = int(fy >> 1), cy1 = cy0 + ((fy & 1u) != 0u ? 1 : -1);\n"
        "        int cz0 = int(fz >> 1), cz1 = cz0 + ((fz & 1u) != 0u ? 1 : -1);\n"
        "        float v000 = pb_c_ld_dev(e_c, cplane, P.cnx, P.cny, P.cnz, cx0, cy0, cz0);\n"
        "        float v100 = pb_c_ld_dev(e_c, cplane, P.cnx, P.cny, P.cnz, cx1, cy0, cz0);\n"
        "        float v010 = pb_c_ld_dev(e_c, cplane, P.cnx, P.cny, P.cnz, cx0, cy1, cz0);\n"
        "        float v110 = pb_c_ld_dev(e_c, cplane, P.cnx, P.cny, P.cnz, cx1, cy1, cz0);\n"
        "        float v001 = pb_c_ld_dev(e_c, cplane, P.cnx, P.cny, P.cnz, cx0, cy0, cz1);\n"
        "        float v101 = pb_c_ld_dev(e_c, cplane, P.cnx, P.cny, P.cnz, cx1, cy0, cz1);\n"
        "        float v011 = pb_c_ld_dev(e_c, cplane, P.cnx, P.cny, P.cnz, cx0, cy1, cz1);\n"
        "        float v111 = pb_c_ld_dev(e_c, cplane, P.cnx, P.cny, P.cnz, cx1, cy1, cz1);\n"
        "        float c00 = 0.75f * v000 + 0.25f * v100;\n"
        "        float c10 = 0.75f * v010 + 0.25f * v110;\n"
        "        float c01 = 0.75f * v001 + 0.25f * v101;\n"
        "        float c11 = 0.75f * v011 + 0.25f * v111;\n"
        "        corr = 0.75f * (0.75f * c00 + 0.25f * c10) + 0.25f * (0.75f * c01 + 0.25f * c11);\n"
        "    } else {\n"
        "        uint cx0 = fx >> 1, cx1 = (fx & 1u) != 0u ? (cx0 + 1u) : cx0;\n"
        "        uint cy0 = fy >> 1, cy1 = (fy & 1u) != 0u ? (cy0 + 1u) : cy0;\n"
        "        uint cz0 = fz >> 1, cz1 = (fz & 1u) != 0u ? (cz0 + 1u) : cz0;\n"
        "        corr = 0.125f * (\n"
        "            e_c[ulong(cz0) * cplane + ulong(cy0) * cnx + ulong(cx0)] +\n"
        "            e_c[ulong(cz0) * cplane + ulong(cy0) * cnx + ulong(cx1)] +\n"
        "            e_c[ulong(cz0) * cplane + ulong(cy1) * cnx + ulong(cx0)] +\n"
        "            e_c[ulong(cz0) * cplane + ulong(cy1) * cnx + ulong(cx1)] +\n"
        "            e_c[ulong(cz1) * cplane + ulong(cy0) * cnx + ulong(cx0)] +\n"
        "            e_c[ulong(cz1) * cplane + ulong(cy0) * cnx + ulong(cx1)] +\n"
        "            e_c[ulong(cz1) * cplane + ulong(cy1) * cnx + ulong(cx0)] +\n"
        "            e_c[ulong(cz1) * cplane + ulong(cy1) * cnx + ulong(cx1)]);\n"
        "    }\n"
        "    if (P.clamp_step != 0u) corr = clamp(corr, -8.0f, 8.0f);\n"
        "    p_f[ulong(fz) * fplane + ulong(fy) * fnx + ulong(fx)] += corr;\n"
        "}\n"
        "\n"
        "struct PbRedBlk { MolSsq r_sq, b_sq, p_sq; float elec_e, peak; };\n"
        "\n"
        "kernel void mol_pb_sum_p1(\n"
        "    device const float *phi [[buffer(0)]],\n"
        "    device const float *r_arr [[buffer(1)]],\n"
        "    device const float *rho [[buffer(2)]],\n"
        "    device PbRedBlk *blks [[buffer(3)]],\n"
        "    device MolStat *stat [[buffer(4)]],\n"
        "    constant MolPbLvP &P [[buffer(5)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]],\n"
        "    uint nbg [[threadgroups_per_grid]]) {\n"
        "    MolSsq rs = {0.0f, 0.0f}, bs = {0.0f, 0.0f}, ps = {0.0f, 0.0f};\n"
        "    float ee = 0.0f, ec = 0.0f, pk = 0.0f;\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    ulong n = ulong(P.nx) * ulong(P.ny) * ulong(P.nz);\n"
        "    ulong stride = ulong(nbg) * 256ul;\n"
        "    uint loc_fl = 0u;\n"
        "    if (fl == 0u) {\n"
        "        for (ulong i = ulong(bid) * 256ul + ulong(lid); i < n; i += stride) {\n"
        "            float p = phi[i], rv = r_arr[i], rh = rho[i];\n"
        "            if (!isfinite(p) || !isfinite(rv)) { loc_fl |= MOL_ST_RANGE; continue; }\n"
        "            rs = ssq_add(rs, rv);\n"
        "            bs = ssq_add(bs, rh);\n"
        "            ps = ssq_add(ps, p);\n"
        "            pk = max(pk, fabs(p));\n"
        "            float t = 0.5f * rh * p;\n"
        "            float y = t - ec; float s = ee + y; ec = (s - ee) - y; ee = s;\n"
        "        }\n"
        "    }\n"
        "    if (loc_fl != 0u) atomic_fetch_or_explicit(&stat->status_flags, loc_fl, memory_order_relaxed);\n"
        "    threadgroup MolSsq t_rs[256], t_bs[256], t_ps[256];\n"
        "    threadgroup float t_ee[256], t_pk[256];\n"
        "    t_rs[lid] = rs; t_bs[lid] = bs; t_ps[lid] = ps; t_ee[lid] = ee; t_pk[lid] = pk;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            t_rs[lid] = ssq_merge(t_rs[lid], t_rs[lid + s]);\n"
        "            t_bs[lid] = ssq_merge(t_bs[lid], t_bs[lid + s]);\n"
        "            t_ps[lid] = ssq_merge(t_ps[lid], t_ps[lid + s]);\n"
        "            t_ee[lid] += t_ee[lid + s];\n"
        "            t_pk[lid] = max(t_pk[lid], t_pk[lid + s]);\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) blks[bid] = {t_rs[0], t_bs[0], t_ps[0], t_ee[0], t_pk[0]};\n"
        "}\n"
        "\n"
        "kernel void mol_pb_sum_p2(\n"
        "    device const PbRedBlk *blks [[buffer(0)]],\n"
        "    device MolStat *stat [[buffer(1)]],\n"
        "    device uint *sum_out [[buffer(2)]],\n"
        "    constant MolPbLvP &P [[buffer(3)]],\n"
        "    constant uint4 &meta [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    PbRedBlk b = lid < meta.x ? blks[lid] : PbRedBlk{{0,0},{0,0},{0,0},0,0};\n"
        "    threadgroup MolSsq t_rs[256], t_bs[256], t_ps[256];\n"
        "    threadgroup float t_ee[256], t_pk[256];\n"
        "    t_rs[lid] = b.r_sq; t_bs[lid] = b.b_sq; t_ps[lid] = b.p_sq;\n"
        "    t_ee[lid] = b.elec_e; t_pk[lid] = b.peak;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            t_rs[lid] = ssq_merge(t_rs[lid], t_rs[lid + s]);\n"
        "            t_bs[lid] = ssq_merge(t_bs[lid], t_bs[lid + s]);\n"
        "            t_ps[lid] = ssq_merge(t_ps[lid], t_ps[lid + s]);\n"
        "            t_ee[lid] += t_ee[lid + s];\n"
        "            t_pk[lid] = max(t_pk[lid], t_pk[lid + s]);\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "        float rel = (t_bs[0].sc > 0.0f && t_bs[0].ss > 0.0f)\n"
        "                    ? ((t_rs[0].sc / t_bs[0].sc) * sqrt(t_rs[0].ss / t_bs[0].ss))\n"
        "                    : (t_rs[0].sc * sqrt(t_rs[0].ss));\n"
        "        float energy = t_ee[0] * P.h3;\n"
        "        stat->total = energy;\n"
        "        stat->aux = rel;\n"
        "        stat->ssq = t_ps[0];\n"
        "        stat->peak = t_pk[0];\n"
        "        atomic_store_explicit(&stat->count, meta.y, memory_order_relaxed);\n"
        "        if (meta.z != 0u) write_summary_words(sum_out, fl, meta.y, energy, rel, t_pk[0]);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------- 4. 3D FFT Rigid-Body Protein Docking ----------------\n"
        "static inline uint bitrev_u32(uint v, uint bits) {\n"
        "    return reverse_bits(v) >> (32u - bits);\n"
        "}\n"
        "\n"
        "static inline float2 cmul(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "\n"
        "static inline float2 cmul_conj_a(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, a.y * b.y), fma(a.x, b.y, -a.y * b.x));\n"
        "}\n"
        "\n"
        "kernel void mol_dock_validate(\n"
        "    device const float2 *rec [[buffer(0)]],\n"
        "    device const float4 *lig_pos [[buffer(1)]],\n"
        "    device const float2 *lig_val [[buffer(2)]],\n"
        "    device const float *rots [[buffer(3)]],\n"
        "    device MolStat *stat [[buffer(4)]],\n"
        "    constant MolDockP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    ulong n_vox = ulong(P.nx) * ulong(P.ny) * ulong(P.nz);\n"
        "    uint fl = 0u;\n"
        "    if (ulong(gid) < n_vox) {\n"
        "        float2 r = rec[gid];\n"
        "        if (!isfinite(r.x) || !isfinite(r.y)) fl |= MOL_ST_NONFINITE;\n"
        "    }\n"
        "    if (gid < P.n_lig) {\n"
        "        float4 p = lig_pos[gid]; float2 v = lig_val[gid];\n"
        "        if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z) ||\n"
        "            !isfinite(v.x) || !isfinite(v.y)) fl |= MOL_ST_NONFINITE;\n"
        "    }\n"
        "    if (gid < P.total_b * 9u) {\n"
        "        if (!isfinite(rots[gid])) fl |= MOL_ST_NONFINITE;\n"
        "    }\n"
        "    if (fl != 0u) atomic_fetch_or_explicit(&stat->status_flags, fl, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void mol_dock_voxelize(\n"
        "    device const float4 *lig_pos [[buffer(0)]],\n"
        "    device const float2 *lig_val [[buffer(1)]],\n"
        "    device const float *rots [[buffer(2)]],\n"
        "    device atomic_uint *grid_u32 [[buffer(3)]],\n"
        "    device MolStat *stat [[buffer(4)]],\n"
        "    constant MolDockP &P [[buffer(5)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint a = gid.x, bl = gid.y;\n"
        "    if (a >= P.n_lig || bl >= P.b_count) return;\n"
        "    uint b = P.b_start + bl;\n"
        "    device const float *R = rots + ulong(b) * 9ul;\n"
        "    float3 p = lig_pos[a].xyz;\n"
        "    float2 val = lig_val[a];\n"
        "    float rx = R[0] * p.x + R[1] * p.y + R[2] * p.z;\n"
        "    float ry = R[3] * p.x + R[4] * p.y + R[5] * p.z;\n"
        "    float rz = R[6] * p.x + R[7] * p.y + R[8] * p.z;\n"
        "    float gx = (rx + P.ox) / P.h;\n"
        "    float gy = (ry + P.oy) / P.h;\n"
        "    float gz = (rz + P.oz) / P.h;\n"
        "    if (!isfinite(gx) || !isfinite(gy) || !isfinite(gz)) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, MOL_ST_RANGE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    float fx0 = floor(gx), fy0 = floor(gy), fz0 = floor(gz);\n"
        "    float fx = gx - fx0, fy = gy - fy0, fz = gz - fz0;\n"
        "    uint mx = P.nx - 1u, my = P.ny - 1u, mz = P.nz - 1u;\n"
        "    float rx0 = fmod(fx0, float(P.nx)); if (rx0 < 0.0f) rx0 += float(P.nx);\n"
        "    float ry0 = fmod(fy0, float(P.ny)); if (ry0 < 0.0f) ry0 += float(P.ny);\n"
        "    float rz0 = fmod(fz0, float(P.nz)); if (rz0 < 0.0f) rz0 += float(P.nz);\n"
        "    uint x0 = uint(rx0) & mx;\n"
        "    uint y0 = uint(ry0) & my;\n"
        "    uint z0 = uint(rz0) & mz;\n"
        "    uint xs[2] = {x0, (x0 + 1u) & mx};\n"
        "    uint ys[2] = {y0, (y0 + 1u) & my};\n"
        "    uint zs[2] = {z0, (z0 + 1u) & mz};\n"
        "    float wxs[2] = {1.0f - fx, fx};\n"
        "    float wys[2] = {1.0f - fy, fy};\n"
        "    float wzs[2] = {1.0f - fz, fz};\n"
        "    ulong n_vox = ulong(P.nx) * ulong(P.ny) * ulong(P.nz);\n"
        "    ulong bbase = ulong(bl) * n_vox;\n"
        "    for (int dz = 0; dz < 2; dz++) {\n"
        "        for (int dy = 0; dy < 2; dy++) {\n"
        "            float wyz = wzs[dz] * wys[dy];\n"
        "            ulong row = bbase + (ulong(zs[dz]) * ulong(P.ny) + ulong(ys[dy])) * ulong(P.nx);\n"
        "            for (int dx = 0; dx < 2; dx++) {\n"
        "                float w = wyz * wxs[dx];\n"
        "                if (w == 0.0f) continue;\n"
        "                ulong idx = (row + ulong(xs[dx])) * 2ul;\n"
        "                if (val.x != 0.0f) atomic_add_f32(&grid_u32[idx], val.x * w);\n"
        "                if (val.y != 0.0f) atomic_add_f32(&grid_u32[idx + 1ul], val.y * w);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Coalesced X-axis batched 1D FFT (512 elements per 256-thread TG; works for nx in 8..256)\n"
        "kernel void mol_fft_x(\n"
        "    device const float2 *in_g [[buffer(0)]],\n"
        "    device float2 *out_g [[buffer(1)]],\n"
        "    device const MolStat *stat [[buffer(2)]],\n"
        "    constant MolDockP &P [[buffer(3)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint2 bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint nx = P.nx;\n"
        "    uint bits = ctz(nx);\n"
        "    uint half_n = nx >> 1;\n"
        "    uint rows_tg = 512u / nx;\n"
        "    uint r_loc = lid / half_n;\n"
        "    uint t_row = lid - r_loc * half_n;\n"
        "    uint total_rows = P.ny * P.nz;\n"
        "    uint row_idx = bid.x * rows_tg + r_loc;\n"
        "    ulong n_vox = ulong(nx) * ulong(total_rows);\n"
        "    ulong bbase = ulong(bid.y) * n_vox;\n"
        "    threadgroup float2 sm[512];\n"
        "    threadgroup float2 tw[128];\n"
        "    float sign = P.dir == 0u ? -1.0f : 1.0f;\n"
        "    if (lid < half_n) {\n"
        "        float ang = sign * (MOL_PI * float(lid) / float(half_n));\n"
        "        tw[lid] = float2(cos(ang), sin(ang));\n"
        "    }\n"
        "    if (row_idx < total_rows) {\n"
        "        ulong rbase = bbase + ulong(row_idx) * ulong(nx);\n"
        "        sm[r_loc * nx + bitrev_u32(t_row, bits)] = in_g[rbase + t_row];\n"
        "        sm[r_loc * nx + bitrev_u32(t_row + half_n, bits)] = in_g[rbase + t_row + half_n];\n"
        "    }\n"
        "    for (uint s = 0u; s < bits; s++) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint m = 1u << s;\n"
        "        uint k = t_row & (m - 1u);\n"
        "        uint blk = t_row >> s;\n"
        "        uint u = r_loc * nx + (blk << (s + 1u)) + k;\n"
        "        uint v = u + m;\n"
        "        float2 w = tw[k << (bits - 1u - s)];\n"
        "        float2 a = sm[u], b = cmul(sm[v], w);\n"
        "        sm[u] = a + b;\n"
        "        sm[v] = a - b;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (row_idx < total_rows) {\n"
        "        ulong rbase = bbase + ulong(row_idx) * ulong(nx);\n"
        "        out_g[rbase + t_row] = sm[r_loc * nx + t_row];\n"
        "        out_g[rbase + t_row + half_n] = sm[r_loc * nx + t_row + half_n];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Coalesced Y-axis batched 1D FFT (dynamic TG SRAM, padded stride = ny+1 for 0 bank conflicts)\n"
        "kernel void mol_fft_y(\n"
        "    device float2 *grid [[buffer(0)]],\n"
        "    device const MolStat *stat [[buffer(1)]],\n"
        "    constant MolDockP &P [[buffer(2)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint3 bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint nx = P.nx, ny = P.ny;\n"
        "    uint cols = (ny <= 64u && nx >= 16u) ? 16u : 8u;\n"
        "    uint cmask = cols - 1u;\n"
        "    uint csh = (cols == 16u) ? 4u : 3u;\n"
        "    uint st_y = ny + 1u;\n"
        "    uint x0 = bid.x * cols;\n"
        "    uint z = bid.y, bl = bid.z;\n"
        "    uint bits = ctz(ny);\n"
        "    uint half_n = ny >> 1;\n"
        "    ulong plane = ulong(nx) * ulong(ny);\n"
        "    ulong zbase = ulong(bl) * plane * ulong(P.nz) + ulong(z) * plane + ulong(x0);\n"
        "    threadgroup float2 tw[128];\n"
        "    float sign = P.dir == 0u ? -1.0f : 1.0f;\n"
        "    if (lid < half_n) {\n"
        "        float ang = sign * (MOL_PI * float(lid) / float(half_n));\n"
        "        tw[lid] = float2(cos(ang), sin(ang));\n"
        "    }\n"
        "    uint tot = cols * ny;\n"
        "    for (uint i = lid; i < tot; i += 256u) {\n"
        "        uint cx = i & cmask;\n"
        "        uint y = i >> csh;\n"
        "        sm[cx * st_y + bitrev_u32(y, bits)] = grid[zbase + ulong(y) * ulong(nx) + ulong(cx)];\n"
        "    }\n"
        "    uint tot_bf = cols * half_n;\n"
        "    for (uint s = 0u; s < bits; s++) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint m = 1u << s;\n"
        "        uint sh = bits - 1u - s;\n"
        "        for (uint bf = lid; bf < tot_bf; bf += 256u) {\n"
        "            uint cx = bf / half_n;\n"
        "            uint t = bf - cx * half_n;\n"
        "            uint k = t & (m - 1u);\n"
        "            uint blk = t >> s;\n"
        "            uint u = cx * st_y + (blk << (s + 1u)) + k;\n"
        "            uint v = u + m;\n"
        "            float2 w = tw[k << sh];\n"
        "            float2 a = sm[u], b = cmul(sm[v], w);\n"
        "            sm[u] = a + b;\n"
        "            sm[v] = a - b;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = lid; i < tot; i += 256u) {\n"
        "        uint cx = i & cmask;\n"
        "        uint y = i >> csh;\n"
        "        grid[zbase + ulong(y) * ulong(nx) + ulong(cx)] = sm[cx * st_y + y];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Coalesced Z-axis forward FFT (dynamic TG SRAM, for receptor grid once)\n"
        "kernel void mol_fft_z_fwd(\n"
        "    device float2 *grid [[buffer(0)]],\n"
        "    device const MolStat *stat [[buffer(1)]],\n"
        "    constant MolDockP &P [[buffer(2)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint2 bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint nx = P.nx, nz = P.nz;\n"
        "    uint cols = (nz <= 64u && nx >= 16u) ? 16u : 8u;\n"
        "    uint cmask = cols - 1u;\n"
        "    uint csh = (cols == 16u) ? 4u : 3u;\n"
        "    uint st_z = nz + 1u;\n"
        "    uint x0 = bid.x * cols;\n"
        "    uint y = bid.y;\n"
        "    uint bits = ctz(nz);\n"
        "    uint half_n = nz >> 1;\n"
        "    ulong plane = ulong(nx) * ulong(P.ny);\n"
        "    ulong ybase = ulong(y) * ulong(nx) + ulong(x0);\n"
        "    threadgroup float2 tw[128];\n"
        "    if (lid < half_n) {\n"
        "        float ang = -(MOL_PI * float(lid) / float(half_n));\n"
        "        tw[lid] = float2(cos(ang), sin(ang));\n"
        "    }\n"
        "    uint tot = cols * nz;\n"
        "    for (uint i = lid; i < tot; i += 256u) {\n"
        "        uint cx = i & cmask;\n"
        "        uint z = i >> csh;\n"
        "        sm[cx * st_z + bitrev_u32(z, bits)] = grid[ulong(z) * plane + ybase + ulong(cx)];\n"
        "    }\n"
        "    uint tot_bf = cols * half_n;\n"
        "    for (uint s = 0u; s < bits; s++) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint m = 1u << s;\n"
        "        uint sh = bits - 1u - s;\n"
        "        for (uint bf = lid; bf < tot_bf; bf += 256u) {\n"
        "            uint cx = bf / half_n;\n"
        "            uint t = bf - cx * half_n;\n"
        "            uint k = t & (m - 1u);\n"
        "            uint blk = t >> s;\n"
        "            uint u = cx * st_z + (blk << (s + 1u)) + k;\n"
        "            uint v = u + m;\n"
        "            float2 w = tw[k << sh];\n"
        "            float2 a = sm[u], b = cmul(sm[v], w);\n"
        "            sm[u] = a + b;\n"
        "            sm[v] = a - b;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = lid; i < tot; i += 256u) {\n"
        "        uint cx = i & cmask;\n"
        "        uint z = i >> csh;\n"
        "        grid[ulong(z) * plane + ybase + ulong(cx)] = sm[cx * st_z + z];\n"
        "    }\n"
        "}\n"
        "\n"
        "// FUSED Z-Forward FFT -> conj(R_hat) * L_hat -> Z-Inverse FFT (dynamic TG SRAM, 0 bank conflicts)\n"
        "kernel void mol_fft_z_mul_iz(\n"
        "    device const float2 *rec_hat [[buffer(0)]],\n"
        "    device float2 *grid [[buffer(1)]],\n"
        "    device const MolStat *stat [[buffer(2)]],\n"
        "    constant MolDockP &P [[buffer(3)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint3 bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint nx = P.nx, nz = P.nz;\n"
        "    uint cols = (nz <= 64u && nx >= 16u) ? 16u : 8u;\n"
        "    uint cmask = cols - 1u;\n"
        "    uint csh = (cols == 16u) ? 4u : 3u;\n"
        "    uint st_z = nz + 1u;\n"
        "    uint x0 = bid.x * cols;\n"
        "    uint y = bid.y, bl = bid.z;\n"
        "    uint bits = ctz(nz);\n"
        "    uint half_n = nz >> 1;\n"
        "    ulong plane = ulong(nx) * ulong(P.ny);\n"
        "    ulong n_vox = plane * ulong(nz);\n"
        "    ulong r_ybase = ulong(y) * ulong(nx) + ulong(x0);\n"
        "    ulong g_ybase = ulong(bl) * n_vox + r_ybase;\n"
        "    threadgroup float2 tw[128];\n"
        "    if (lid < half_n) {\n"
        "        float ang = -(MOL_PI * float(lid) / float(half_n));\n"
        "        tw[lid] = float2(cos(ang), sin(ang));\n"
        "    }\n"
        "    uint tot = cols * nz;\n"
        "    for (uint i = lid; i < tot; i += 256u) {\n"
        "        uint cx = i & cmask;\n"
        "        uint z = i >> csh;\n"
        "        sm[cx * st_z + bitrev_u32(z, bits)] = grid[ulong(z) * plane + g_ybase + ulong(cx)];\n"
        "    }\n"
        "    uint tot_bf = cols * half_n;\n"
        "    for (uint s = 0u; s < bits; s++) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint m = 1u << s;\n"
        "        uint sh = bits - 1u - s;\n"
        "        for (uint bf = lid; bf < tot_bf; bf += 256u) {\n"
        "            uint cx = bf / half_n;\n"
        "            uint t = bf - cx * half_n;\n"
        "            uint k = t & (m - 1u);\n"
        "            uint blk = t >> s;\n"
        "            uint u = cx * st_z + (blk << (s + 1u)) + k;\n"
        "            uint v = u + m;\n"
        "            float2 w = tw[k << sh];\n"
        "            float2 a = sm[u], b = cmul(sm[v], w);\n"
        "            sm[u] = a + b;\n"
        "            sm[v] = a - b;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Pointwise spectral multiply conj(R_hat) * L_hat (coalesced X reads)\n"
        "    for (uint i = lid; i < tot; i += 256u) {\n"
        "        uint cx = i & cmask;\n"
        "        uint z = i >> csh;\n"
        "        float2 r = rec_hat[ulong(z) * plane + r_ybase + ulong(cx)];\n"
        "        sm[cx * st_z + z] = cmul_conj_a(r, sm[cx * st_z + z]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // In-place bit reversal for Inverse Z-FFT\n"
        "    for (uint i = lid; i < tot; i += 256u) {\n"
        "        uint cx = i / nz;\n"
        "        uint z = i - cx * nz;\n"
        "        uint rev = bitrev_u32(z, bits);\n"
        "        if (z < rev) {\n"
        "            float2 tmp = sm[cx * st_z + z];\n"
        "            sm[cx * st_z + z] = sm[cx * st_z + rev];\n"
        "            sm[cx * st_z + rev] = tmp;\n"
        "        }\n"
        "    }\n"
        "    for (uint s = 0u; s < bits; s++) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint m = 1u << s;\n"
        "        uint sh = bits - 1u - s;\n"
        "        for (uint bf = lid; bf < tot_bf; bf += 256u) {\n"
        "            uint cx = bf / half_n;\n"
        "            uint t = bf - cx * half_n;\n"
        "            uint k = t & (m - 1u);\n"
        "            uint blk = t >> s;\n"
        "            uint u = cx * st_z + (blk << (s + 1u)) + k;\n"
        "            uint v = u + m;\n"
        "            float2 wf = tw[k << sh];\n"
        "            float2 w = float2(wf.x, -wf.y);\n"
        "            float2 a = sm[u], b = cmul(sm[v], w);\n"
        "            sm[u] = a + b;\n"
        "            sm[v] = a - b;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = lid; i < tot; i += 256u) {\n"
        "        uint cx = i & cmask;\n"
        "        uint z = i >> csh;\n"
        "        grid[ulong(z) * plane + g_ybase + ulong(cx)] = sm[cx * st_z + z];\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline bool dock_better(float sa, uint ia, float sb, uint ib) {\n"
        "    return (sa != sb) ? (sa > sb) : (ia < ib);\n"
        "}\n"
        "\n"
        "// Register-resident 64-point 1D FFT across 1 simdgroup (32 threads, 2 elems/thread, 0 TG barriers!)\n"
        "static inline void fft64_sg32(thread float2 &a, thread float2 &b,\n"
        "                              uint tid_sg, float sign,\n"
        "                              thread const float2 tw_a[4],\n"
        "                              thread const float2 tw_b[4]) {\n"
        "    // Stage 0 (m = 1): local pair\n"
        "    { float2 t = a; a = t + b; b = t - b; }\n"
        "    // Stage 1 (m = 2, d = 1): w_a = (1, 0), w_b = (0, sign)\n"
        "    {\n"
        "        bool hi = (tid_sg & 1u) != 0u;\n"
        "        float2 pa = simd_shuffle_xor(a, 1u);\n"
        "        float2 pb = simd_shuffle_xor(b, 1u);\n"
        "        float2 ua = hi ? pa : a, va = hi ? a : pa;\n"
        "        float2 ub = hi ? pb : b, vb = hi ? b : pb;\n"
        "        float2 tb = float2(-sign * vb.y, sign * vb.x);\n"
        "        a = hi ? (ua - va) : (ua + va);\n"
        "        b = hi ? (ub - tb) : (ub + tb);\n"
        "    }\n"
        "    // Stages 2..5 (m = 4, 8, 16, 32; d = 2, 4, 8, 16)\n"
        "    for (uint si = 0u; si < 4u; si++) {\n"
        "        uint d = 2u << si;\n"
        "        bool hi = (tid_sg & d) != 0u;\n"
        "        float2 pa = simd_shuffle_xor(a, d);\n"
        "        float2 pb = simd_shuffle_xor(b, d);\n"
        "        float2 ua = hi ? pa : a, va = hi ? a : pa;\n"
        "        float2 ub = hi ? pb : b, vb = hi ? b : pb;\n"
        "        float2 ta = cmul(va, tw_a[si]);\n"
        "        float2 tb = cmul(vb, tw_b[si]);\n"
        "        a = hi ? (ua - ta) : (ua + ta);\n"
        "        b = hi ? (ub - tb) : (ub + tb);\n"
        "    }\n"
        "}\n"
        "\n"
        "// FUSED 2D 64x64 Forward XY-FFT (1 global read + 1 global write, 2 TG barriers, XOR-swizzled 0 bank conflicts)\n"
        "kernel void mol_fft_xy_fwd_64(\n"
        "    device const float2 *in_g [[buffer(0)]],\n"
        "    device float2 *out_g [[buffer(1)]],\n"
        "    device const MolStat *stat [[buffer(2)]],\n"
        "    constant MolDockP &P [[buffer(3)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint simd_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint tid_sg [[thread_index_in_simdgroup]],\n"
        "    uint2 bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint z = bid.x, bl = bid.y;\n"
        "    ulong zbase = ulong(bl) * 4096ul * ulong(P.nz) + ulong(z) * 4096ul;\n"
        "    float2 tw_a[4], tw_b[4];\n"
        "    for (uint si = 0u; si < 4u; si++) {\n"
        "        uint m = 4u << si;\n"
        "        uint ka = (tid_sg << 1) & (m - 1u);\n"
        "        float aa = -(MOL_PI * float(ka) / float(m));\n"
        "        float ab = -(MOL_PI * float(ka + 1u) / float(m));\n"
        "        tw_a[si] = float2(cos(aa), sin(aa));\n"
        "        tw_b[si] = float2(cos(ab), sin(ab));\n"
        "    }\n"
        "    uint br0 = reverse_bits(tid_sg << 1) >> 26u;\n"
        "    uint br1 = reverse_bits((tid_sg << 1) + 1u) >> 26u;\n"
        "    uint p0 = tid_sg << 1, p1 = p0 + 1u;\n"
        "    // Step 1: 8 X-rows per simdgroup -> XOR-swizzled TG transpose\n"
        "    for (uint r = 0u; r < 8u; r++) {\n"
        "        uint y = simd_id + (r << 3);\n"
        "        ulong rbase = zbase + ulong(y) * 64ul;\n"
        "        float2 a = in_g[rbase + br0], b = in_g[rbase + br1];\n"
        "        fft64_sg32(a, b, tid_sg, -1.0f, tw_a, tw_b);\n"
        "        sm[y * 64u + (p0 ^ y)] = a;\n"
        "        sm[y * 64u + (p1 ^ y)] = b;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Step 2: 8 Y-columns per simdgroup in-place in TG SRAM\n"
        "    for (uint c = 0u; c < 8u; c++) {\n"
        "        uint x = simd_id + (c << 3);\n"
        "        float2 a = sm[br0 * 64u + (x ^ br0)];\n"
        "        float2 b = sm[br1 * 64u + (x ^ br1)];\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        fft64_sg32(a, b, tid_sg, -1.0f, tw_a, tw_b);\n"
        "        sm[p0 * 64u + (x ^ p0)] = a;\n"
        "        sm[p1 * 64u + (x ^ p1)] = b;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Step 3: Coalesced store back to out_g\n"
        "    for (uint r = 0u; r < 8u; r++) {\n"
        "        uint y = simd_id + (r << 3);\n"
        "        ulong rbase = zbase + ulong(y) * 64ul;\n"
        "        out_g[rbase + tid_sg] = sm[y * 64u + (tid_sg ^ y)];\n"
        "        out_g[rbase + tid_sg + 32u] = sm[y * 64u + ((tid_sg + 32u) ^ y)];\n"
        "    }\n"
        "}\n"
        "\n"
        "// FUSED 2D 64x64 Inverse YX-FFT + Optional corr_out + Slice Top-K (1 global read, 2 TG barriers, reuses sm!)\n"
        "kernel void mol_fft_xy_inv_topk_64(\n"
        "    device const float2 *in_g [[buffer(0)]],\n"
        "    device float *corr_out [[buffer(1)]],\n"
        "    device float *blk_s [[buffer(2)]],\n"
        "    device uint *blk_i [[buffer(3)]],\n"
        "    device MolStat *stat [[buffer(4)]],\n"
        "    constant MolDockP &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint simd_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint tid_sg [[thread_index_in_simdgroup]],\n"
        "    uint2 bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint z = bid.x, bl = bid.y;\n"
        "    uint b = P.b_start + bl;\n"
        "    ulong n_vox = 4096ul * ulong(P.nz);\n"
        "    ulong zbase = ulong(bl) * n_vox + ulong(z) * 4096ul;\n"
        "    ulong cbase = ulong(b) * n_vox + ulong(z) * 4096ul;\n"
        "    float2 tw_a[4], tw_b[4];\n"
        "    for (uint si = 0u; si < 4u; si++) {\n"
        "        uint m = 4u << si;\n"
        "        uint ka = (tid_sg << 1) & (m - 1u);\n"
        "        float aa = +(MOL_PI * float(ka) / float(m));\n"
        "        float ab = +(MOL_PI * float(ka + 1u) / float(m));\n"
        "        tw_a[si] = float2(cos(aa), sin(aa));\n"
        "        tw_b[si] = float2(cos(ab), sin(ab));\n"
        "    }\n"
        "    uint br0 = reverse_bits(tid_sg << 1) >> 26u;\n"
        "    uint br1 = reverse_bits((tid_sg << 1) + 1u) >> 26u;\n"
        "    uint p0 = tid_sg << 1, p1 = p0 + 1u;\n"
        "    // Step 1: Coalesced load into XOR-swizzled TG SRAM\n"
        "    for (uint r = 0u; r < 8u; r++) {\n"
        "        uint y = simd_id + (r << 3);\n"
        "        ulong rbase = zbase + ulong(y) * 64ul;\n"
        "        sm[y * 64u + (tid_sg ^ y)] = in_g[rbase + tid_sg];\n"
        "        sm[y * 64u + ((tid_sg + 32u) ^ y)] = in_g[rbase + tid_sg + 32u];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Step 2: 8 Inverse Y-columns per simdgroup\n"
        "    for (uint c = 0u; c < 8u; c++) {\n"
        "        uint x = simd_id + (c << 3);\n"
        "        float2 a = sm[br0 * 64u + (x ^ br0)];\n"
        "        float2 b = sm[br1 * 64u + (x ^ br1)];\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        fft64_sg32(a, b, tid_sg, +1.0f, tw_a, tw_b);\n"
        "        sm[p0 * 64u + (x ^ p0)] = a;\n"
        "        sm[p1 * 64u + (x ^ p1)] = b;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Step 3: 8 Inverse X-rows per simdgroup -> keep 16 scores in registers\n"
        "    float my_v[16];\n"
        "    uint my_i[16];\n"
        "    uint loc_fl = 0u;\n"
        "    uint z_off = z * 4096u;\n"
        "    for (uint r = 0u; r < 8u; r++) {\n"
        "        uint y = simd_id + (r << 3);\n"
        "        float2 a = sm[y * 64u + (br0 ^ y)];\n"
        "        float2 b = sm[y * 64u + (br1 ^ y)];\n"
        "        fft64_sg32(a, b, tid_sg, +1.0f, tw_a, tw_b);\n"
        "        float v0 = a.x * P.inv_n, v1 = b.x * P.inv_n;\n"
        "        if (!isfinite(v0)) { loc_fl |= MOL_ST_RANGE; v0 = 0.0f; }\n"
        "        if (!isfinite(v1)) { loc_fl |= MOL_ST_RANGE; v1 = 0.0f; }\n"
        "        uint i0 = z_off + y * 64u + p0;\n"
        "        uint i1 = z_off + y * 64u + p1;\n"
        "        my_v[r * 2u + 0u] = v0; my_i[r * 2u + 0u] = i0;\n"
        "        my_v[r * 2u + 1u] = v1; my_i[r * 2u + 1u] = i1;\n"
        "        if (P.has_corr != 0u) {\n"
        "            corr_out[cbase + ulong(y * 64u + p0)] = v0;\n"
        "            corr_out[cbase + ulong(y * 64u + p1)] = v1;\n"
        "        }\n"
        "    }\n"
        "    if (loc_fl != 0u) atomic_fetch_or_explicit(&stat->status_flags, loc_fl, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Step 4: Reuse dead sm buffer for K-pass exact slice Top-K reduction (0 extra TG SRAM)\n"
        "    threadgroup float *red_s = (threadgroup float *)sm;\n"
        "    threadgroup uint *red_i = (threadgroup uint *)(red_s + 256u);\n"
        "    threadgroup float *tk_s = (threadgroup float *)(red_i + 256u);\n"
        "    threadgroup uint *tk_i = (threadgroup uint *)(tk_s + 64u);\n"
        "    uint K = P.top_k;\n"
        "    for (uint pick = 0u; pick < K; pick++) {\n"
        "        float bs = my_v[0]; uint bi = my_i[0]; uint bq = 0u;\n"
        "        for (uint q = 1u; q < 16u; q++) {\n"
        "            if (dock_better(my_v[q], my_i[q], bs, bi)) { bs = my_v[q]; bi = my_i[q]; bq = q; }\n"
        "        }\n"
        "        red_s[lid] = bs; red_i[lid] = bi;\n"
        "        for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid < s && dock_better(red_s[lid + s], red_i[lid + s], red_s[lid], red_i[lid])) {\n"
        "                red_s[lid] = red_s[lid + s]; red_i[lid] = red_i[lid + s];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint wi = red_i[0];\n"
        "        if (lid == 0u) { tk_s[pick] = red_s[0]; tk_i[pick] = wi; }\n"
        "        if (bi == wi) { my_v[bq] = -FLT_MAX; my_i[bq] = 0xFFFFFFFFu; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    ulong out_off = (ulong(bl) * ulong(P.n_blocks) + ulong(z)) * ulong(K);\n"
        "    if (lid < K) {\n"
        "        blk_s[out_off + lid] = tk_s[lid];\n"
        "        blk_i[out_off + lid] = tk_i[lid];\n"
        "    }\n"
        "}\n"
        "\n"
        "// FUSED Inverse X-FFT + Optional corr_out Write + Fast-Skip Block Top-K Extraction\n"
        "kernel void mol_fft_x_inv_topk(\n"
        "    device const float2 *in_g [[buffer(0)]],\n"
        "    device float *corr_out [[buffer(1)]],\n"
        "    device float *blk_s [[buffer(2)]],\n"
        "    device uint *blk_i [[buffer(3)]],\n"
        "    device MolStat *stat [[buffer(4)]],\n"
        "    constant MolDockP &P [[buffer(5)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint2 bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint nx = P.nx;\n"
        "    uint bits = ctz(nx);\n"
        "    uint half_n = nx >> 1;\n"
        "    uint rows_tg = 512u / nx;\n"
        "    uint r_loc = lid / half_n;\n"
        "    uint t_row = lid - r_loc * half_n;\n"
        "    uint total_rows = P.ny * P.nz;\n"
        "    uint n_groups = (total_rows + rows_tg - 1u) / rows_tg;\n"
        "    ulong n_vox = ulong(nx) * ulong(total_rows);\n"
        "    uint bl = bid.y;\n"
        "    uint b = P.b_start + bl;\n"
        "    ulong bbase = ulong(bl) * n_vox;\n"
        "    ulong cbase = ulong(b) * n_vox;\n"
        "    uint K = P.top_k;\n"
        "\n"
        "    threadgroup float2 sm[512];\n"
        "    threadgroup float2 tw[128];\n"
        "    threadgroup float tk_s[64];\n"
        "    threadgroup uint tk_i[64];\n"
        "    threadgroup float red_s[256];\n"
        "    threadgroup uint red_i[256];\n"
        "    threadgroup atomic_uint sh_any;\n"
        "    threadgroup uint sh_cont;\n"
        "    if (lid < half_n) {\n"
        "        float ang = +(MOL_PI * float(lid) / float(half_n));\n"
        "        tw[lid] = float2(cos(ang), sin(ang));\n"
        "    }\n"
        "    if (lid < K) { tk_s[lid] = -FLT_MAX; tk_i[lid] = 0xFFFFFFFFu; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint loc_fl = 0u;\n"
        "    for (uint g = bid.x; g < n_groups; g += P.n_blocks) {\n"
        "        uint row_idx = g * rows_tg + r_loc;\n"
        "        if (row_idx < total_rows) {\n"
        "            ulong rbase = bbase + ulong(row_idx) * ulong(nx);\n"
        "            sm[r_loc * nx + bitrev_u32(t_row, bits)] = in_g[rbase + t_row];\n"
        "            sm[r_loc * nx + bitrev_u32(t_row + half_n, bits)] = in_g[rbase + t_row + half_n];\n"
        "        }\n"
        "        for (uint s = 0u; s < bits; s++) {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint m = 1u << s;\n"
        "            uint k = t_row & (m - 1u);\n"
        "            uint blk = t_row >> s;\n"
        "            uint u = r_loc * nx + (blk << (s + 1u)) + k;\n"
        "            uint v = u + m;\n"
        "            float2 w = tw[k << (bits - 1u - s)];\n"
        "            float2 a = sm[u], bv = cmul(sm[v], w);\n"
        "            sm[u] = a + bv;\n"
        "            sm[v] = a - bv;\n"
        "        }\n"
        "        if (lid == 0u) atomic_store_explicit(&sh_any, 0u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float v0 = -FLT_MAX, v1 = -FLT_MAX;\n"
        "        uint i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu;\n"
        "        if (row_idx < total_rows) {\n"
        "            v0 = sm[r_loc * nx + t_row].x * P.inv_n;\n"
        "            v1 = sm[r_loc * nx + t_row + half_n].x * P.inv_n;\n"
        "            i0 = row_idx * nx + t_row;\n"
        "            i1 = row_idx * nx + t_row + half_n;\n"
        "            if (!isfinite(v0)) { loc_fl |= MOL_ST_RANGE; v0 = 0.0f; }\n"
        "            if (!isfinite(v1)) { loc_fl |= MOL_ST_RANGE; v1 = 0.0f; }\n"
        "            if (P.has_corr != 0u) {\n"
        "                corr_out[cbase + ulong(i0)] = v0;\n"
        "                corr_out[cbase + ulong(i1)] = v1;\n"
        "            }\n"
        "        }\n"
        "        float thresh_s = tk_s[K - 1u];\n"
        "        uint thresh_i = tk_i[K - 1u];\n"
        "        bool h0 = (i0 != 0xFFFFFFFFu) && dock_better(v0, i0, thresh_s, thresh_i);\n"
        "        bool h1 = (i1 != 0xFFFFFFFFu) && dock_better(v1, i1, thresh_s, thresh_i);\n"
        "        if (h0 || h1) atomic_store_explicit(&sh_any, 1u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (atomic_load_explicit(&sh_any, memory_order_relaxed) != 0u) {\n"
        "            for (uint pick = 0u; pick < K; pick++) {\n"
        "                float bs = -FLT_MAX; uint bi = 0xFFFFFFFFu;\n"
        "                if (h0) { bs = v0; bi = i0; }\n"
        "                if (h1 && dock_better(v1, i1, bs, bi)) { bs = v1; bi = i1; }\n"
        "                red_s[lid] = bs; red_i[lid] = bi;\n"
        "                for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if (lid < s && dock_better(red_s[lid + s], red_i[lid + s], red_s[lid], red_i[lid])) {\n"
        "                        red_s[lid] = red_s[lid + s]; red_i[lid] = red_i[lid + s];\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float ws = red_s[0]; uint wi = red_i[0];\n"
        "                if (lid == 0u) {\n"
        "                    if (wi != 0xFFFFFFFFu && dock_better(ws, wi, tk_s[K - 1u], tk_i[K - 1u])) {\n"
        "                        uint pos = K - 1u;\n"
        "                        while (pos > 0u && dock_better(ws, wi, tk_s[pos - 1u], tk_i[pos - 1u])) {\n"
        "                            tk_s[pos] = tk_s[pos - 1u]; tk_i[pos] = tk_i[pos - 1u]; pos--;\n"
        "                        }\n"
        "                        tk_s[pos] = ws; tk_i[pos] = wi;\n"
        "                        sh_cont = 1u;\n"
        "                    } else {\n"
        "                        sh_cont = 0u;\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (sh_cont == 0u) break;\n"
        "                if (h0 && i0 == wi) h0 = false;\n"
        "                if (h1 && i1 == wi) h1 = false;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (loc_fl != 0u) atomic_fetch_or_explicit(&stat->status_flags, loc_fl, memory_order_relaxed);\n"
        "    ulong out_off = (ulong(bl) * ulong(P.n_blocks) + ulong(bid.x)) * ulong(K);\n"
        "    if (lid < K) {\n"
        "        blk_s[out_off + lid] = tk_s[lid];\n"
        "        blk_i[out_off + lid] = tk_i[lid];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mol_dock_topk_merge(\n"
        "    device const float *blk_s [[buffer(0)]],\n"
        "    device const uint *blk_i [[buffer(1)]],\n"
        "    device MolDockPose *poses_out [[buffer(2)]],\n"
        "    device const MolStat *stat [[buffer(3)]],\n"
        "    constant MolDockP &P [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint bl = bid;\n"
        "    uint b = P.b_start + bl;\n"
        "    uint K = P.top_k;\n"
        "    uint total_cand = P.n_blocks * K;\n"
        "    ulong base = ulong(bl) * ulong(total_cand);\n"
        "    threadgroup float tk_s[64];\n"
        "    threadgroup uint tk_i[64];\n"
        "    threadgroup float red_s[256];\n"
        "    threadgroup uint red_i[256];\n"
        "    if (lid < K) { tk_s[lid] = -FLT_MAX; tk_i[lid] = 0xFFFFFFFFu; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Extract exact global Top-K by K parallel argmax passes over total_cand <= 16384\n"
        "    for (uint pick = 0u; pick < K; pick++) {\n"
        "        float bs = -FLT_MAX; uint bi = 0xFFFFFFFFu;\n"
        "        for (uint j = lid; j < total_cand; j += 256u) {\n"
        "            float sc = blk_s[base + j];\n"
        "            uint idx = blk_i[base + j];\n"
        "            if (idx == 0xFFFFFFFFu) continue;\n"
        "            bool dup = false;\n"
        "            for (uint p = 0u; p < pick; p++) { if (tk_i[p] == idx) { dup = true; break; } }\n"
        "            if (!dup && dock_better(sc, idx, bs, bi)) { bs = sc; bi = idx; }\n"
        "        }\n"
        "        red_s[lid] = bs; red_i[lid] = bi;\n"
        "        for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid < s && dock_better(red_s[lid + s], red_i[lid + s], red_s[lid], red_i[lid])) {\n"
        "                red_s[lid] = red_s[lid + s]; red_i[lid] = red_i[lid + s];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 0u) { tk_s[pick] = red_s[0]; tk_i[pick] = red_i[0]; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint plane = P.nx * P.ny;\n"
        "    if (lid < K) {\n"
        "        uint idx = tk_i[lid];\n"
        "        uint tz = idx / plane;\n"
        "        uint rem = idx - tz * plane;\n"
        "        uint ty = rem / P.nx;\n"
        "        uint tx = rem - ty * P.nx;\n"
        "        poses_out[ulong(b) * ulong(K) + ulong(lid)] = {tx, ty, tz, tk_s[lid]};\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mol_dock_summary(\n"
        "    device const MolDockPose *poses [[buffer(0)]],\n"
        "    device MolStat *stat [[buffer(1)]],\n"
        "    device uint *sum_out [[buffer(2)]],\n"
        "    constant MolDockP &P [[buffer(3)]],\n"
        "    constant uint &has_sum [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    uint n_tot = P.total_b * P.top_k;\n"
        "    float best = -FLT_MAX;\n"
        "    MolSsq sq = {0.0f, 0.0f};\n"
        "    if (fl == 0u) {\n"
        "        for (uint i = lid; i < n_tot; i += 256u) {\n"
        "            float sc = poses[i].score;\n"
        "            best = max(best, sc);\n"
        "            sq = ssq_add(sq, sc);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float t_b[256];\n"
        "    threadgroup MolSsq t_sq[256];\n"
        "    t_b[lid] = best; t_sq[lid] = sq;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            t_b[lid] = max(t_b[lid], t_b[lid + s]);\n"
        "            t_sq[lid] = ssq_merge(t_sq[lid], t_sq[lid + s]);\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        float rms = t_sq[0].sc * sqrt(t_sq[0].ss / float(max(n_tot, 1u)));\n"
        "        stat->total = t_b[0];\n"
        "        stat->ssq = t_sq[0];\n"
        "        stat->peak = fabs(t_b[0]);\n"
        "        if (has_sum != 0u) write_summary_words(sum_out, fl, n_tot, t_b[0], rms, fabs(t_b[0]));\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------- 5. Batched Horn Quaternion Kabsch SO(3) & RMSD ----------------\n"
        "kernel void mol_kabsch_ref(\n"
        "    device const float4 *ref [[buffer(0)]],\n"
        "    device const float *weights [[buffer(1)]],\n"
        "    device float4 *ref_c [[buffer(2)]],\n"
        "    device MolKabschRefG *rg [[buffer(3)]],\n"
        "    device MolStat *stat [[buffer(4)]],\n"
        "    constant MolKabschP &P [[buffer(5)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint N = P.n_atoms;\n"
        "    float sm = 0.0f, wm = 0.0f;\n"
        "    uint fl = 0u;\n"
        "    for (uint i = lid; i < N; i += 256u) {\n"
        "        float4 r = ref[i];\n"
        "        float w = P.has_weights != 0u ? weights[i] : 1.0f;\n"
        "        if (!isfinite(r.x) || !isfinite(r.y) || !isfinite(r.z) || !isfinite(w)) {\n"
        "            fl |= MOL_ST_NONFINITE;\n"
        "        } else if (w < 0.0f) {\n"
        "            fl |= MOL_ST_RANGE;\n"
        "        } else {\n"
        "            sm = max(sm, max(fabs(r.x), max(fabs(r.y), fabs(r.z))));\n"
        "            wm = max(wm, w);\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) atomic_fetch_or_explicit(&stat->status_flags, fl, memory_order_relaxed);\n"
        "    threadgroup float t_m[256], t_w[256], t_x[256], t_y[256], t_z[256];\n"
        "    t_m[lid] = sm; t_w[lid] = wm;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) { t_m[lid] = max(t_m[lid], t_m[lid + s]); t_w[lid] = max(t_w[lid], t_w[lid + s]); }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float sy = t_m[0] > 0.0f ? t_m[0] : 1.0f;\n"
        "    float wmax = t_w[0];\n"
        "    if (lid == 0u && !(wmax > 0.0f)) {\n"
        "        atomic_fetch_or_explicit(&stat->status_flags, MOL_ST_RANGE, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "\n"
        "    float ws = 0.0f, bx = 0.0f, by = 0.0f, bz = 0.0f;\n"
        "    for (uint i = lid; i < N; i += 256u) {\n"
        "        float4 r = ref[i];\n"
        "        float wn = P.has_weights != 0u ? (weights[i] / wmax) : 1.0f;\n"
        "        ws += wn;\n"
        "        bx += wn * (r.x / sy); by += wn * (r.y / sy); bz += wn * (r.z / sy);\n"
        "    }\n"
        "    t_w[lid] = ws; t_x[lid] = bx; t_y[lid] = by; t_z[lid] = bz;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            t_w[lid] += t_w[lid + s];\n"
        "            t_x[lid] += t_x[lid + s]; t_y[lid] += t_y[lid + s]; t_z[lid] += t_z[lid + s];\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float wsum = t_w[0];\n"
        "    float3 bty = float3(t_x[0] / wsum, t_y[0] / wsum, t_z[0] / wsum);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float eq = 0.0f;\n"
        "    for (uint i = lid; i < N; i += 256u) {\n"
        "        float4 r = ref[i];\n"
        "        float wn = P.has_weights != 0u ? (weights[i] / wmax) : 1.0f;\n"
        "        float3 q = (r.xyz / sy) - bty;\n"
        "        ref_c[i] = float4(q, wn);\n"
        "        eq += wn * dot(q, q);\n"
        "    }\n"
        "    t_w[lid] = eq;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) t_w[lid] += t_w[lid + s];\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        *rg = {bty.x * sy, bty.y * sy, bty.z * sy, sy, t_w[0] / wsum, wsum, 0.0f, 0.0f};\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float horn_jacobi_4x4(thread float A[16], thread float q_out[4]) {\n"
        "    float V[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};\n"
        "    float kmax = 0.0f;\n"
        "    for (int i = 0; i < 16; i++) kmax = max(kmax, fabs(A[i]));\n"
        "    if (kmax == 0.0f || !isfinite(kmax)) {\n"
        "        q_out[0] = 1.0f; q_out[1] = 0.0f; q_out[2] = 0.0f; q_out[3] = 0.0f;\n"
        "        return 0.0f;\n"
        "    }\n"
        "    for (int i = 0; i < 16; i++) A[i] = A[i] / kmax;\n"
        "    for (int sw = 0; sw < 16; sw++) {\n"
        "        float off = fabs(A[1]) + fabs(A[2]) + fabs(A[3]) + fabs(A[6]) + fabs(A[7]) + fabs(A[11]);\n"
        "        if (off < 1e-7f) break;\n"
        "        for (int p = 0; p < 3; p++) {\n"
        "            for (int q = p + 1; q < 4; q++) {\n"
        "                float apq = A[p * 4 + q];\n"
        "                if (fabs(apq) < 1e-8f) continue;\n"
        "                float tau = (A[q * 4 + q] - A[p * 4 + p]) / (2.0f * apq);\n"
        "                float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(1.0f + tau * tau)))\n"
        "                                        : (-1.0f / (-tau + sqrt(1.0f + tau * tau)));\n"
        "                float cs = 1.0f / sqrt(1.0f + t * t);\n"
        "                float sn = t * cs;\n"
        "                A[p * 4 + p] -= t * apq;\n"
        "                A[q * 4 + q] += t * apq;\n"
        "                A[p * 4 + q] = 0.0f; A[q * 4 + p] = 0.0f;\n"
        "                for (int r = 0; r < 4; r++) {\n"
        "                    if (r == p || r == q) continue;\n"
        "                    float arp = A[r * 4 + p], arq = A[r * 4 + q];\n"
        "                    float np = cs * arp - sn * arq;\n"
        "                    float nq = sn * arp + cs * arq;\n"
        "                    A[r * 4 + p] = np; A[p * 4 + r] = np;\n"
        "                    A[r * 4 + q] = nq; A[q * 4 + r] = nq;\n"
        "                }\n"
        "                for (int r = 0; r < 4; r++) {\n"
        "                    float vrp = V[r * 4 + p], vrq = V[r * 4 + q];\n"
        "                    V[r * 4 + p] = cs * vrp - sn * vrq;\n"
        "                    V[r * 4 + q] = sn * vrp + cs * vrq;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    int best = 0;\n"
        "    for (int i = 1; i < 4; i++) if (A[i * 4 + i] > A[best * 4 + best]) best = i;\n"
        "    float q0 = V[0 * 4 + best], q1 = V[1 * 4 + best], q2 = V[2 * 4 + best], q3 = V[3 * 4 + best];\n"
        "    float m = max(max(fabs(q0), fabs(q1)), max(fabs(q2), fabs(q3)));\n"
        "    if (m == 0.0f) { q_out[0] = 1.0f; q_out[1] = 0.0f; q_out[2] = 0.0f; q_out[3] = 0.0f; }\n"
        "    else {\n"
        "        float s0 = q0 / m, s1 = q1 / m, s2 = q2 / m, s3 = q3 / m;\n"
        "        float nrm = m * sqrt(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3);\n"
        "        q_out[0] = q0 / nrm; q_out[1] = q1 / nrm; q_out[2] = q2 / nrm; q_out[3] = q3 / nrm;\n"
        "    }\n"
        "    return A[best * 4 + best] * kmax;\n"
        "}\n"
        "\n"
        "kernel void mol_kabsch_frames(\n"
        "    device const float4 *mobile [[buffer(0)]],\n"
        "    device const float4 *ref [[buffer(1)]],\n"
        "    device const float4 *ref_c [[buffer(2)]],\n"
        "    device const MolKabschRefG *rg_ptr [[buffer(3)]],\n"
        "    device float *rot_out [[buffer(4)]],\n"
        "    device float4 *trans_out [[buffer(5)]],\n"
        "    device float *rmsd_out [[buffer(6)]],\n"
        "    device float4 *aligned_out [[buffer(7)]],\n"
        "    device MolStat *stat [[buffer(8)]],\n"
        "    constant MolKabschP &P [[buffer(9)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint bid [[threadgroup_position_in_grid]]) {\n"
        "    uint prev_fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    if ((prev_fl & MOL_ST_NONFINITE) != 0u) return;\n"
        "    uint b = P.b_start + bid;\n"
        "    uint N = P.n_atoms;\n"
        "    device const float4 *mob = mobile + ulong(b) * ulong(N);\n"
        "    if (prev_fl != 0u) {\n"
        "        uint bad_nf = 0u;\n"
        "        for (uint i = lid; i < N; i += 256u) {\n"
        "            float3 p = mob[i].xyz;\n"
        "            if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z)) bad_nf = 1u;\n"
        "        }\n"
        "        if (bad_nf != 0u) atomic_fetch_or_explicit(&stat->status_flags, MOL_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    MolKabschRefG rg = *rg_ptr;\n"
        "\n"
        "    threadgroup float sm_max[256];\n"
        "    threadgroup float sm_v[13][256];\n"
        "    threadgroup float sh_R[9];\n"
        "    threadgroup float sh_barx[3];\n"
        "    threadgroup float sh_t[3];\n"
        "    threadgroup uint sh_flag;\n"
        "\n"
        "    float4 m0 = mob[0];\n"
        "    float3 anchor = m0.xyz;\n"
        "    float lmax = 0.0f;\n"
        "    uint bad = 0u;\n"
        "    float mx = 0.0f, my = 0.0f, mz = 0.0f, ep = 0.0f;\n"
        "    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f,\n"
        "          s5 = 0.0f, s6 = 0.0f, s7 = 0.0f, s8 = 0.0f;\n"
        "    for (uint i = lid; i < N; i += 256u) {\n"
        "        float3 p = mob[i].xyz;\n"
        "        if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z)) { bad = 1u; continue; }\n"
        "        float am = max(fabs(p.x), max(fabs(p.y), fabs(p.z)));\n"
        "        lmax = max(lmax, am);\n"
        "        float4 rq = ref_c[i];\n"
        "        float w = rq.w;\n"
        "        float3 d = p - anchor;\n"
        "        float3 wd = w * d;\n"
        "        mx += wd.x; my += wd.y; mz += wd.z;\n"
        "        ep += dot(wd, d);\n"
        "        s0 = fma(wd.x, rq.x, s0); s1 = fma(wd.x, rq.y, s1); s2 = fma(wd.x, rq.z, s2);\n"
        "        s3 = fma(wd.y, rq.x, s3); s4 = fma(wd.y, rq.y, s4); s5 = fma(wd.y, rq.z, s5);\n"
        "        s6 = fma(wd.z, rq.x, s6); s7 = fma(wd.z, rq.y, s7); s8 = fma(wd.z, rq.z, s8);\n"
        "    }\n"
        "    if (bad != 0u) atomic_fetch_or_explicit(&stat->status_flags, MOL_ST_NONFINITE, memory_order_relaxed);\n"
        "    sm_max[lid] = bad != 0u ? INFINITY : lmax;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) sm_max[lid] = max(sm_max[lid], sm_max[lid + s]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float frame_max = sm_max[0];\n"
        "    if (!isfinite(frame_max)) return;\n"
        "    bool need_scaled = (frame_max > 1e14f) || (frame_max > 0.0f && frame_max < 1e-14f) ||\n"
        "                       (rg.sy > 1e14f) || (rg.sy > 0.0f && rg.sy < 1e-14f);\n"
        "    float sx = frame_max > 0.0f ? frame_max : 1.0f;\n"
        "\n"
        "    if (need_scaled) {\n"
        "        // Exact sx-normalized 2-pass fallback (immune to 1e-18f FTZ and 1e18f overflow)\n"
        "        float bx = 0.0f, by = 0.0f, bz = 0.0f;\n"
        "        for (uint i = lid; i < N; i += 256u) {\n"
        "            float w = ref_c[i].w;\n"
        "            float3 p = mob[i].xyz / sx;\n"
        "            bx += w * p.x; by += w * p.y; bz += w * p.z;\n"
        "        }\n"
        "        sm_v[0][lid] = bx; sm_v[1][lid] = by; sm_v[2][lid] = bz;\n"
        "        for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid < s) {\n"
        "                sm_v[0][lid] += sm_v[0][lid + s];\n"
        "                sm_v[1][lid] += sm_v[1][lid + s];\n"
        "                sm_v[2][lid] += sm_v[2][lid + s];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float3 btx = float3(sm_v[0][0] / rg.w_sum, sm_v[1][0] / rg.w_sum, sm_v[2][0] / rg.w_sum);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        s0=0; s1=0; s2=0; s3=0; s4=0; s5=0; s6=0; s7=0; s8=0;\n"
        "        for (uint i = lid; i < N; i += 256u) {\n"
        "            float4 rq = ref_c[i]; float w = rq.w;\n"
        "            float3 p = (mob[i].xyz / sx) - btx;\n"
        "            float3 wp = w * p;\n"
        "            s0 = fma(wp.x, rq.x, s0); s1 = fma(wp.x, rq.y, s1); s2 = fma(wp.x, rq.z, s2);\n"
        "            s3 = fma(wp.y, rq.x, s3); s4 = fma(wp.y, rq.y, s4); s5 = fma(wp.y, rq.z, s5);\n"
        "            s6 = fma(wp.z, rq.x, s6); s7 = fma(wp.z, rq.y, s7); s8 = fma(wp.z, rq.z, s8);\n"
        "        }\n"
        "        mx = btx.x * sx; my = btx.y * sx; mz = btx.z * sx; ep = 0.0f;\n"
        "    }\n"
        "\n"
        "    sm_v[0][lid] = mx; sm_v[1][lid] = my; sm_v[2][lid] = mz; sm_v[3][lid] = ep;\n"
        "    sm_v[4][lid] = s0; sm_v[5][lid] = s1; sm_v[6][lid] = s2;\n"
        "    sm_v[7][lid] = s3; sm_v[8][lid] = s4; sm_v[9][lid] = s5;\n"
        "    sm_v[10][lid] = s6; sm_v[11][lid] = s7; sm_v[12][lid] = s8;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            for (int k = 0; k < 13; k++) sm_v[k][lid] += sm_v[k][lid + s];\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    if (lid == 0u) {\n"
        "        float invW = 1.0f / rg.w_sum;\n"
        "        float3 barx;\n"
        "        float ep_n = 0.0f;\n"
        "        float S[9];\n"
        "        if (!need_scaled) {\n"
        "            float3 md = float3(sm_v[0][0], sm_v[1][0], sm_v[2][0]) * invW;\n"
        "            barx = anchor + md;\n"
        "            ep_n = max(sm_v[3][0] * invW - dot(md, md), 0.0f);\n"
        "            float sc = invW * rg.sy;\n"
        "            for (int k = 0; k < 9; k++) S[k] = sm_v[4 + k][0] * sc;\n"
        "        } else {\n"
        "            barx = float3(mx, my, mz);\n"
        "            for (int k = 0; k < 9; k++) S[k] = sm_v[4 + k][0] * invW;\n"
        "        }\n"
        "        float K[16];\n"
        "        K[0]  = S[0] + S[4] + S[8];\n"
        "        K[5]  = S[0] - S[4] - S[8];\n"
        "        K[10] = -S[0] + S[4] - S[8];\n"
        "        K[15] = -S[0] - S[4] + S[8];\n"
        "        K[1] = K[4]  = S[5] - S[7];\n"
        "        K[2] = K[8]  = S[6] - S[2];\n"
        "        K[3] = K[12] = S[1] - S[3];\n"
        "        K[6] = K[9]  = S[1] + S[3];\n"
        "        K[7] = K[13] = S[2] + S[6];\n"
        "        K[11] = K[14] = S[5] + S[7];\n"
        "        float q[4];\n"
        "        float lam = horn_jacobi_4x4(K, q);\n"
        "        float qw = q[0], qx = q[1], qy = q[2], qz = q[3];\n"
        "        float R[9];\n"
        "        R[0] = qw*qw + qx*qx - qy*qy - qz*qz;\n"
        "        R[1] = 2.0f * (qx*qy - qw*qz);\n"
        "        R[2] = 2.0f * (qx*qz + qw*qy);\n"
        "        R[3] = 2.0f * (qx*qy + qw*qz);\n"
        "        R[4] = qw*qw - qx*qx + qy*qy - qz*qz;\n"
        "        R[5] = 2.0f * (qy*qz - qw*qx);\n"
        "        R[6] = 2.0f * (qx*qz - qw*qy);\n"
        "        R[7] = 2.0f * (qy*qz + qw*qx);\n"
        "        R[8] = qw*qw - qx*qx - qy*qy + qz*qz;\n"
        "        float3 t;\n"
        "        t.x = rg.mean_x - (R[0]*barx.x + R[1]*barx.y + R[2]*barx.z);\n"
        "        t.y = rg.mean_y - (R[3]*barx.x + R[4]*barx.y + R[5]*barx.z);\n"
        "        t.z = rg.mean_z - (R[6]*barx.x + R[7]*barx.y + R[8]*barx.z);\n"
        "        for (int k = 0; k < 9; k++) { sh_R[k] = R[k]; rot_out[ulong(b) * 9ul + k] = R[k]; }\n"
        "        sh_barx[0] = barx.x; sh_barx[1] = barx.y; sh_barx[2] = barx.z;\n"
        "        sh_t[0] = t.x; sh_t[1] = t.y; sh_t[2] = t.z;\n"
        "        trans_out[b] = float4(t, 0.0f);\n"
        "        if (!isfinite(t.x) || !isfinite(t.y) || !isfinite(t.z)) {\n"
        "            atomic_fetch_or_explicit(&stat->status_flags, MOL_ST_RANGE, memory_order_relaxed);\n"
        "        }\n"
        "        float eq_u = rg.eq_scaled * rg.sy * rg.sy;\n"
        "        float fmsd = ep_n + eq_u - 2.0f * lam;\n"
        "        bool need_dir = need_scaled || (P.has_aligned != 0u) || (fmsd <= 5e-3f * (ep_n + eq_u));\n"
        "        sh_flag = need_dir ? 1u : 0u;\n"
        "        if (!need_dir) {\n"
        "            float rv = fmsd > 0.0f ? sqrt(fmsd) : 0.0f;\n"
        "            rmsd_out[b] = rv;\n"
        "            if (!isfinite(rv)) atomic_fetch_or_explicit(&stat->status_flags, MOL_ST_RANGE, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sh_flag != 0u) {\n"
        "        float R0=sh_R[0], R1=sh_R[1], R2=sh_R[2], R3=sh_R[3], R4=sh_R[4],\n"
        "              R5=sh_R[5], R6=sh_R[6], R7=sh_R[7], R8=sh_R[8];\n"
        "        float3 barx = float3(sh_barx[0], sh_barx[1], sh_barx[2]);\n"
        "        float3 bary = float3(rg.mean_x, rg.mean_y, rg.mean_z);\n"
        "        float3 tv = float3(sh_t[0], sh_t[1], sh_t[2]);\n"
        "        float sc_r = max(sx, rg.sy);\n"
        "        if (sc_r == 0.0f) sc_r = 1.0f;\n"
        "        float msd = 0.0f;\n"
        "        device float4 *aout = aligned_out + ulong(b) * ulong(N);\n"
        "        uint lfl = 0u;\n"
        "        for (uint i = lid; i < N; i += 256u) {\n"
        "            float3 x = mob[i].xyz;\n"
        "            float3 y = ref[i].xyz;\n"
        "            float w = ref_c[i].w;\n"
        "            float3 ps = (x - barx) / sc_r;\n"
        "            float3 qs = (y - bary) / sc_r;\n"
        "            float3 rp = float3(R0*ps.x + R1*ps.y + R2*ps.z,\n"
        "                               R3*ps.x + R4*ps.y + R5*ps.z,\n"
        "                               R6*ps.x + R7*ps.y + R8*ps.z);\n"
        "            float3 dd = rp - qs;\n"
        "            msd += w * dot(dd, dd);\n"
        "            if (P.has_aligned != 0u) {\n"
        "                float3 al = float3(R0*x.x + R1*x.y + R2*x.z + tv.x,\n"
        "                                   R3*x.x + R4*x.y + R5*x.z + tv.y,\n"
        "                                   R6*x.x + R7*x.y + R8*x.z + tv.z);\n"
        "                if (!isfinite(al.x) || !isfinite(al.y) || !isfinite(al.z)) lfl |= MOL_ST_RANGE;\n"
        "                aout[i] = float4(al, 0.0f);\n"
        "            }\n"
        "        }\n"
        "        if (lfl != 0u) atomic_fetch_or_explicit(&stat->status_flags, lfl, memory_order_relaxed);\n"
        "        sm_max[lid] = msd;\n"
        "        for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid < s) sm_max[lid] += sm_max[lid + s];\n"
        "        }\n"
        "        if (lid == 0u) {\n"
        "            float rv = sc_r * sqrt(max(sm_max[0] / rg.w_sum, 0.0f));\n"
        "            if (!isfinite(rv)) atomic_fetch_or_explicit(&stat->status_flags, MOL_ST_RANGE, memory_order_relaxed);\n"
        "            rmsd_out[b] = rv;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mol_kabsch_summary(\n"
        "    device const float *rmsd [[buffer(0)]],\n"
        "    device MolStat *stat [[buffer(1)]],\n"
        "    device uint *sum_out [[buffer(2)]],\n"
        "    constant MolKabschP &P [[buffer(3)]],\n"
        "    constant uint &has_sum [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    float sr = 0.0f, pk = 0.0f;\n"
        "    MolSsq sq = {0.0f, 0.0f};\n"
        "    if (fl == 0u) {\n"
        "        for (uint i = lid; i < P.b_count; i += 256u) {\n"
        "            float r = rmsd[P.b_start + i];\n"
        "            sr += r; pk = max(pk, r); sq = ssq_add(sq, r);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float t_r[256], t_pk[256];\n"
        "    threadgroup MolSsq t_sq[256];\n"
        "    t_r[lid] = sr; t_pk[lid] = pk; t_sq[lid] = sq;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            t_r[lid] += t_r[lid + s];\n"
        "            t_pk[lid] = max(t_pk[lid], t_pk[lid + s]);\n"
        "            t_sq[lid] = ssq_merge(t_sq[lid], t_sq[lid + s]);\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        float mean_r = t_r[0] / float(max(P.b_count, 1u));\n"
        "        float rms = t_sq[0].sc * sqrt(t_sq[0].ss / float(max(P.b_count, 1u)));\n"
        "        stat->total = t_r[0];\n"
        "        stat->ssq = t_sq[0];\n"
        "        stat->peak = t_pk[0];\n"
        "        if (has_sum != 0u) write_summary_words(sum_out, fl, P.b_count, mean_r, rms, t_pk[0]);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------- 6. Batched Contact Maps, Distances, Q(b) & RDF g(r) ----------------\n"
        "kernel void mol_contact_validate(\n"
        "    device const float4 *coords [[buffer(0)]],\n"
        "    device const float *native_mask [[buffer(1)]],\n"
        "    device atomic_uint *denom_out [[buffer(2)]],\n"
        "    device MolStat *stat [[buffer(3)]],\n"
        "    constant MolContactP &P [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    ulong n_tot = ulong(P.b_count) * ulong(P.n_atoms);\n"
        "    uint fl = 0u;\n"
        "    if (ulong(gid) < n_tot) {\n"
        "        float4 c = coords[ulong(P.b_start) * ulong(P.n_atoms) + ulong(gid)];\n"
        "        if (!isfinite(c.x) || !isfinite(c.y) || !isfinite(c.z)) fl |= MOL_ST_NONFINITE;\n"
        "    }\n"
        "    if (P.has_mask != 0u) {\n"
        "        ulong nn = ulong(P.n_atoms) * ulong(P.n_atoms);\n"
        "        if (ulong(gid) < nn) {\n"
        "            uint i = gid / P.n_atoms, j = gid - i * P.n_atoms;\n"
        "            if (i < j) {\n"
        "                float m = native_mask[gid];\n"
        "                if (!isfinite(m)) fl |= MOL_ST_NONFINITE;\n"
        "                else if (m > 0.5f) atomic_fetch_add_explicit(denom_out, 1u, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) atomic_fetch_or_explicit(&stat->status_flags, fl, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "static inline float min_img_dev(float d, float L) {\n"
        "    return L > 0.0f ? (d - L * rint(d / L)) : d;\n"
        "}\n"
        "\n"
        "// 32x32 upper-triangle tiled contact map + coalesced transposed symmetric write + privatized RDF\n"
        "kernel void mol_contact_eval(\n"
        "    device const float4 *coords [[buffer(0)]],\n"
        "    device const float *native_mask [[buffer(1)]],\n"
        "    device float *dist_out [[buffer(2)]],\n"
        "    device float *contact_out [[buffer(3)]],\n"
        "    device atomic_uint *q_accum [[buffer(4)]],\n"
        "    device atomic_uint *rdf_counts [[buffer(5)]],\n"
        "    device MolStat *stat [[buffer(6)]],\n"
        "    constant MolContactP &P [[buffer(7)]],\n"
        "    uint3 lid2 [[thread_position_in_threadgroup]],\n"
        "    uint3 bid3 [[threadgroup_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&stat->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint ti = bid3.y, tj = bid3.x;\n"
        "    if (tj < ti) return;\n"
        "    uint b = P.b_start + bid3.z;\n"
        "    uint N = P.n_atoms;\n"
        "    uint i0 = ti * 32u, j0 = tj * 32u;\n"
        "    uint lid = lid2.y * 16u + lid2.x;\n"
        "\n"
        "    threadgroup float4 s_ci[32], s_cj[32];\n"
        "    threadgroup float s_dt[32][33];\n"
        "    threadgroup float s_ct[32][33];\n"
        "    threadgroup atomic_uint tg_hist[256];\n"
        "    threadgroup float tg_q[256];\n"
        "\n"
        "    if (lid < 32u) {\n"
        "        s_ci[lid] = (i0 + lid < N) ? coords[ulong(b) * ulong(N) + ulong(i0 + lid)] : float4(0.0f);\n"
        "        s_cj[lid] = (j0 + lid < N) ? coords[ulong(b) * ulong(N) + ulong(j0 + lid)] : float4(0.0f);\n"
        "    }\n"
        "    bool priv_rdf = (P.n_bins > 0u && P.n_bins <= 256u && (P.has_rdf_c != 0u || P.has_rdf_g != 0u));\n"
        "    bool do_rdf = (P.n_bins > 0u && (P.has_rdf_c != 0u || P.has_rdf_g != 0u));\n"
        "    if (priv_rdf && lid < P.n_bins) {\n"
        "        atomic_store_explicit(&tg_hist[lid], 0u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    ulong nn = ulong(N) * ulong(N);\n"
        "    ulong foff = ulong(b) * nn;\n"
        "    float q_loc = 0.0f;\n"
        "    uint lfl = 0u;\n"
        "\n"
        "    for (uint di = 0u; di < 2u; di++) {\n"
        "        uint li = lid2.y + di * 16u;\n"
        "        uint gi = i0 + li;\n"
        "        float3 pi = s_ci[li].xyz;\n"
        "        for (uint dj = 0u; dj < 2u; dj++) {\n"
        "            uint lj = lid2.x + dj * 16u;\n"
        "            uint gj = j0 + lj;\n"
        "            float dv_s = 0.0f, cv_s = 0.0f;\n"
        "            if (gi < N && gj < N) {\n"
        "                if (gi != gj) {\n"
        "                    float3 pj = s_cj[lj].xyz;\n"
        "                    float3 diff = float3(min_img_dev(pi.x - pj.x, P.box_x),\n"
        "                                         min_img_dev(pi.y - pj.y, P.box_y),\n"
        "                                         min_img_dev(pi.z - pj.z, P.box_z));\n"
        "                    float d = norm3_safe(diff);\n"
        "                    if (!isfinite(d)) { lfl |= MOL_ST_RANGE; d = 0.0f; }\n"
        "                    dv_s = d;\n"
        "                    if (P.beta == 0.0f) {\n"
        "                        cv_s = d < P.r0 ? 1.0f : 0.0f;\n"
        "                    } else {\n"
        "                        float z = P.beta * (P.r0 - d);\n"
        "                        if (z >= 0.0f) cv_s = 1.0f / (1.0f + exp(-z));\n"
        "                        else { float e = exp(z); cv_s = e / (1.0f + e); }\n"
        "                    }\n"
        "                    if (gi < gj) {\n"
        "                        if (do_rdf && d < P.rdf_r_max) {\n"
        "                            uint bin = min(uint((d / P.rdf_r_max) * float(P.n_bins)), P.n_bins - 1u);\n"
        "                            if (priv_rdf) atomic_fetch_add_explicit(&tg_hist[bin], 1u, memory_order_relaxed);\n"
        "                            else atomic_fetch_add_explicit(&rdf_counts[bin], 1u, memory_order_relaxed);\n"
        "                        }\n"
        "                        if (P.has_mask == 0u || native_mask[ulong(gi) * ulong(N) + ulong(gj)] > 0.5f) {\n"
        "                            q_loc += cv_s;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                if (P.has_dist != 0u) dist_out[foff + ulong(gi) * ulong(N) + ulong(gj)] = dv_s;\n"
        "                if (P.has_contact != 0u) contact_out[foff + ulong(gi) * ulong(N) + ulong(gj)] = cv_s;\n"
        "            }\n"
        "            if (tj > ti) {\n"
        "                if (P.has_dist != 0u) s_dt[li][lj] = dv_s;\n"
        "                if (P.has_contact != 0u) s_ct[li][lj] = cv_s;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (lfl != 0u) atomic_fetch_or_explicit(&stat->status_flags, lfl, memory_order_relaxed);\n"
        "    tg_q[lid] = q_loc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Coalesced symmetric transpose write for off-diagonal tiles\n"
        "    if (tj > ti) {\n"
        "        for (uint di = 0u; di < 2u; di++) {\n"
        "            uint lj = lid2.y + di * 16u;\n"
        "            uint gj = j0 + lj;\n"
        "            if (gj >= N) continue;\n"
        "            for (uint dj = 0u; dj < 2u; dj++) {\n"
        "                uint li = lid2.x + dj * 16u;\n"
        "                uint gi = i0 + li;\n"
        "                if (gi >= N) continue;\n"
        "                if (P.has_dist != 0u) dist_out[foff + ulong(gj) * ulong(N) + ulong(gi)] = s_dt[li][lj];\n"
        "                if (P.has_contact != 0u) contact_out[foff + ulong(gj) * ulong(N) + ulong(gi)] = s_ct[li][lj];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (priv_rdf && lid < P.n_bins) {\n"
        "        uint c = atomic_load_explicit(&tg_hist[lid], memory_order_relaxed);\n"
        "        if (c != 0u) atomic_fetch_add_explicit(&rdf_counts[lid], c, memory_order_relaxed);\n"
        "    }\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) tg_q[lid] += tg_q[lid + s];\n"
        "    }\n"
        "    if (lid == 0u && tg_q[0] != 0.0f) {\n"
        "        atomic_add_f32(&q_accum[b], tg_q[0]);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mol_contact_finalize(\n"
        "    device const float *q_accum [[buffer(0)]],\n"
        "    device const uint *denom_in [[buffer(1)]],\n"
        "    device float *q_out [[buffer(2)]],\n"
        "    device const uint *rdf_counts [[buffer(3)]],\n"
        "    device float *rdf_gr [[buffer(4)]],\n"
        "    device MolStat *stat [[buffer(5)]],\n"
        "    device uint *sum_out [[buffer(6)]],\n"
        "    constant MolContactP &P [[buffer(7)]],\n"
        "    constant uint &has_sum [[buffer(8)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint fl = atomic_load_explicit(&stat->status_flags, memory_order_relaxed);\n"
        "    float denom = P.has_mask != 0u ? float(denom_in[0])\n"
        "                                   : (0.5f * float(P.n_atoms) * float(P.n_atoms - 1u));\n"
        "    float sq_sum = 0.0f, pk = 0.0f;\n"
        "    MolSsq sq = {0.0f, 0.0f};\n"
        "    if (fl == 0u) {\n"
        "        for (uint i = lid; i < P.b_count; i += 256u) {\n"
        "            uint b = P.b_start + i;\n"
        "            float qv = denom > 0.0f ? (q_accum[b] / denom) : 0.0f;\n"
        "            if (P.has_q != 0u) q_out[b] = qv;\n"
        "            sq_sum += qv;\n"
        "            pk = max(pk, qv);\n"
        "            sq = ssq_add(sq, qv);\n"
        "        }\n"
        "        if (P.has_rdf_g != 0u && P.n_bins > 0u) {\n"
        "            float nb = float(P.n_bins);\n"
        "            float nb2 = nb * nb;\n"
        "            float vol_ratio = (P.box_x > 0.0f && P.box_y > 0.0f && P.box_z > 0.0f)\n"
        "                              ? (((P.box_x / P.rdf_r_max) * (P.box_y / P.rdf_r_max) *\n"
        "                                  (P.box_z / P.rdf_r_max)) * (3.0f / (4.0f * MOL_PI)))\n"
        "                              : 1.0f;\n"
        "            float inv_pair = (2.0f * vol_ratio) /\n"
        "                             (float(P.total_batch) * float(P.n_atoms) * float(P.n_atoms));\n"
        "            for (uint k = lid; k < P.n_bins; k += 256u) {\n"
        "                float shell_n = float(3u * k * k + 3u * k + 1u);\n"
        "                rdf_gr[k] = float(rdf_counts[k]) * inv_pair * ((nb / shell_n) * nb2);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint pair_c = 0u;\n"
        "    if (fl == 0u && (P.has_rdf_c != 0u || P.has_rdf_g != 0u) && P.n_bins > 0u) {\n"
        "        for (uint k = lid; k < P.n_bins; k += 256u) pair_c += rdf_counts[k];\n"
        "    }\n"
        "    threadgroup float t_q[256], t_pk[256];\n"
        "    threadgroup MolSsq t_sq[256];\n"
        "    threadgroup uint t_pc[256];\n"
        "    t_q[lid] = sq_sum; t_pk[lid] = pk; t_sq[lid] = sq; t_pc[lid] = pair_c;\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < s) {\n"
        "            t_q[lid] += t_q[lid + s];\n"
        "            t_pk[lid] = max(t_pk[lid], t_pk[lid + s]);\n"
        "            t_sq[lid] = ssq_merge(t_sq[lid], t_sq[lid + s]);\n"
        "            t_pc[lid] += t_pc[lid + s];\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        float mean_q = t_q[0] / float(max(P.b_count, 1u));\n"
        "        float rms = t_sq[0].sc * sqrt(t_sq[0].ss / float(max(P.b_count, 1u)));\n"
        "        stat->total = t_q[0];\n"
        "        stat->aux = float(t_pc[0]);\n"
        "        stat->ssq = t_sq[0];\n"
        "        stat->peak = t_pk[0];\n"
        "        atomic_store_explicit(&stat->count, t_pc[0], memory_order_relaxed);\n"
        "        if (has_sum != 0u) write_summary_words(sum_out, fl, P.b_count, mean_q, rms, t_pk[0]);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary & Compute Pipelines (ARC-Safe Cleanup)
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_COPY_U32,
    K_SCAN_BLOCKS,
    K_SCAN_ADD,
    K_SASA_BBOX_P1,
    K_SASA_BBOX_P2,
    K_SASA_BIN,
    K_SASA_SCATTER,
    K_SASA_EVAL_SG32,
    K_SASA_RED_P1,
    K_SASA_RED_P2,
    K_GBSA_VALIDATE,
    K_GBSA_PASS1,
    K_GBSA_PASS2,
    K_GBSA_PASS3,
    K_GBSA_RED_P1,
    K_GBSA_RED_P2,
    K_PB_VALIDATE_INIT,
    K_PB_RBGS,
    K_PB_COARSE_TG,
    K_PB_RESID,
    K_PB_RESTRICT,
    K_PB_PROLONG_ADD,
    K_PB_SUM_P1,
    K_PB_SUM_P2,
    K_DOCK_VALIDATE,
    K_DOCK_VOXELIZE,
    K_FFT_X,
    K_FFT_Y,
    K_FFT_Z_FWD,
    K_FFT_Z_MUL_IZ,
    K_FFT_X_INV_TOPK,
    K_FFT_XY_FWD_64,
    K_FFT_XY_INV_TOPK_64,
    K_DOCK_TOPK_MERGE,
    K_DOCK_SUMMARY,
    K_KABSCH_REF,
    K_KABSCH_FRAMES,
    K_KABSCH_SUMMARY,
    K_CONTACT_VALIDATE,
    K_CONTACT_EVAL,
    K_CONTACT_FINALIZE,
    K_COUNT
};

static const char *const k_mol_names[K_COUNT] = {
    "mol_zero_u32",       "mol_copy_u32",       "mol_scan_blocks",
    "mol_scan_add",       "mol_sasa_bbox_p1",   "mol_sasa_bbox_p2",
    "mol_sasa_bin",       "mol_sasa_scatter",   "mol_sasa_eval_sg32",
    "mol_sasa_red_p1",    "mol_sasa_red_p2",    "mol_gbsa_validate",
    "mol_gbsa_pass1",     "mol_gbsa_pass2",     "mol_gbsa_pass3",
    "mol_gbsa_red_p1",    "mol_gbsa_red_p2",    "mol_pb_validate_init",
    "mol_pb_rbgs",        "mol_pb_coarse_tg",   "mol_pb_resid",
    "mol_pb_restrict",    "mol_pb_prolong_add", "mol_pb_sum_p1",
    "mol_pb_sum_p2",      "mol_dock_validate",  "mol_dock_voxelize",
    "mol_fft_x",          "mol_fft_y",          "mol_fft_z_fwd",
    "mol_fft_z_mul_iz",   "mol_fft_x_inv_topk", "mol_fft_xy_fwd_64",
    "mol_fft_xy_inv_topk_64", "mol_dock_topk_merge",
    "mol_dock_summary",   "mol_kabsch_ref",     "mol_kabsch_frames",
    "mol_kabsch_summary", "mol_contact_validate","mol_contact_eval",
    "mol_contact_finalize",
};

typedef struct mol_gpu_cache {
    __unsafe_unretained id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
    struct mol_gpu_cache *next;
} mol_gpu_cache;

static pthread_mutex_t g_mol_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static mol_gpu_cache *g_mol_cache_head = NULL;

static void clear_mol_cache(mol_gpu_cache *c)
{
    if (c == NULL) return;
    c->lib = nil;
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
}

static mol_gpu_cache *get_mol_gpu_cache(id<MTLDevice> dev, char *msg,
                                        size_t msz)
{
    pthread_mutex_lock(&g_mol_cache_lock);
    for (mol_gpu_cache *p = g_mol_cache_head; p != NULL; p = p->next) {
        if (p->dev == dev) {
            pthread_mutex_unlock(&g_mol_cache_lock);
            return p;
        }
    }
    NSString *src = [mol_metal_source_part1()
        stringByAppendingString:mol_metal_source_part2()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile mol Metal library");
        pthread_mutex_unlock(&g_mol_cache_lock);
        return NULL;
    }
    mol_gpu_cache *node = (mol_gpu_cache *)calloc(1u, sizeof(mol_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msz, "out of memory allocating mol GPU cache");
        pthread_mutex_unlock(&g_mol_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;
    int ok = 1;
    for (int i = 0; i < K_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:k_mol_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            set_msg(msg, msz, "missing mol Metal kernel function");
            ok = 0;
            break;
        }
        node->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (node->pso[i] == nil) {
            set_msg(msg, msz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "failed to build mol compute pipeline");
            ok = 0;
            break;
        }
    }
    if (!ok) {
        clear_mol_cache(node);
        free(node);
        pthread_mutex_unlock(&g_mol_cache_lock);
        return NULL;
    }
    node->next = g_mol_cache_head;
    g_mol_cache_head = node;
    pthread_mutex_unlock(&g_mol_cache_lock);
    return node;
}

static inline int pso_fits(const mol_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k] != nil && c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

// Strict threadExecutionWidth == 32u guard for simdgroup-32 PSOs.
static inline int pso_fits_sg32(const mol_gpu_cache *c, int k, uint32_t tg)
{
    return pso_fits(c, k, tg) && c->pso[k].threadExecutionWidth == 32u;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, 4 GiB Cap)
// ---------------------------------------------------------------------------

enum {
    SC_A = 0,
    SC_B,
    SC_C,
    SC_D,
    SC_E,
    SC_F,
    SC_G,
    SC_H,
    SC_I,
    SC_J,
    SC_K,
    SC_DUMMY,
    SC_PRIV_COUNT
};

enum {
    SH_STAT = 0,
    SH_AUX0,
    SH_AUX1,
    SH_AUX2,
    SH_COUNT
};

typedef struct mol_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} mol_need;

@interface BmMolScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmMolScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

@interface BmMolScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmMolScratch *> *_free;
}
- (BmMolScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmMolScratch *)sc;
@end

@implementation BmMolScratchPool
- (instancetype)init
{
    if ((self = [super init]) != nil) {
        pthread_mutex_init(&_lock, NULL);
        _free = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmMolScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmMolScratch *picked = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmMolScratch *cand = _free[i];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            picked = cand;
            [_free removeObjectAtIndex:i];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (picked != nil) return picked;
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (ev == nil) return nil;
    BmMolScratch *sc = [[BmMolScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = ev;
    sc.doneSig = 0ull;
    return sc;
}
- (void)recycle:(BmMolScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < MOL_POOL_KEEP) {
        [_free addObject:sc];
    } else {
        for (NSUInteger i = 0u; i < _free.count; i++) {
            if (_free[i].doneEvent.signaledValue >= _free[i].doneSig) {
                _free[i] = sc;
                break;
            }
        }
    }
    pthread_mutex_unlock(&_lock);
}
@end

static int sc_prepare(BmMolScratch *sc, id<MTLDevice> dev, const mol_need *need)
{
    size_t total = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > MOL_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > MOL_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        size_t sz = req > 64u ? req : 64u;
        if (sc->_priv[i] == nil || sc->_priv[i].length < sz) {
            sc->_priv[i] =
                [dev newBufferWithLength:sz
                                 options:MTLResourceStorageModePrivate];
            if (sc->_priv[i] == nil) return 0;
        }
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        size_t sz = req > 64u ? req : 64u;
        if (sc->_sh[i] == nil || sc->_sh[i].length < sz) {
            sc->_sh[i] =
                [dev newBufferWithLength:sz
                                 options:MTLResourceStorageModeShared];
            if (sc->_sh[i] == nil) return 0;
        }
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Adaptive Shape-Keyed HETERO Tracker & Context Lifecycle
// ---------------------------------------------------------------------------

enum {
    MOP_SASA = 0,
    MOP_GBSA = 1,
    MOP_KABSCH = 2,
    MOP_CONTACT = 3,
    MOP_COUNT = 4
};

#define MOL_HETERO_SLOTS 8u

typedef struct mol_hetero_track {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double frac;
} mol_hetero_track;

struct bm_gpu_mol {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    mol_gpu_cache *cache;
    BmMolScratchPool *pool;
    bm_mol_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    mol_hetero_track tracks[MOP_COUNT][MOL_HETERO_SLOTS];
    uint32_t next_evict[MOP_COUNT];
};

static pthread_mutex_t g_mol_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static mol_gpu_cache *lazy_cache_build(bm_gpu_mol *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    mol_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_mol_build_lock);
    if (c->cache == NULL) {
        mol_gpu_cache *built = get_mol_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    mol_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_mol_build_lock);
    return out;
}

static mol_gpu_cache *lazy_cache_get(const bm_gpu_mol *ctx_in)
{
    return lazy_cache_build((bm_gpu_mol *)ctx_in, NULL, 0u);
}

static inline uint64_t mol_shape_key(uint32_t op, uint64_t a, uint64_t b,
                                     uint64_t c, uint64_t d)
{
    uint64_t h = ((uint64_t)op + 1ull) * 0x9E3779B97F4A7C15ull;
    h ^= a * 0xBF58476D1CE4E5B9ull;
    h ^= (b + 0x94D049BB133111EBull + (h << 6) + (h >> 2));
    h ^= (c + 0x517CC1B727220A95ull + (h << 6) + (h >> 2));
    h ^= (d + 0xD6E8FEB86659FD93ull + (h << 6) + (h >> 2));
    h ^= h >> 31;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static mol_hetero_track *hetero_find_locked(bm_gpu_mol *ctx, uint32_t op,
                                            uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < MOL_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % MOL_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    mol_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

static double hetero_choose_frac(bm_gpu_mol *ctx, uint32_t op, uint64_t key,
                                 double init_frac, int *is_probe_out)
{
    *is_probe_out = 0;
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return (double)ov;
    }
    mol_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    double f = tr->frac;
    if (tr->calls < MOL_HETERO_CAL_CALLS) {
        *is_probe_out = 1;
        f = init_frac;
    } else if (tr->recal != 0u) {
        *is_probe_out = 1;
        if (f <= 0.0) f = MOL_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = init_frac;
    } else if (tr->calls == MOL_HETERO_ALONE_TICK) {
        *is_probe_out = 2;
        f = 1.0;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_mol *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    mol_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    tr->calls++;
    tr->recal = ((tr->calls & (MOL_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;

    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            tr->gpu_rate = tr->gpu_rate <= 0.0
                               ? r
                               : (1.0 - MOL_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     MOL_HETERO_RATE_ALPHA * r;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    if (c_items > 0u && g_items == 0u) {
        if (tr->cpu_alone_ns <= 0.0 || wall_ns < tr->cpu_alone_ns * 0.9) {
            tr->cpu_alone_ns = wall_ns;
        } else {
            tr->cpu_alone_ns = 0.5 * tr->cpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)c_items / wall_ns;
            tr->cpu_rate = tr->cpu_rate <= 0.0
                               ? r
                               : (1.0 - MOL_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     MOL_HETERO_RATE_ALPHA * r;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }

    double oh = (double)MOL_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns > oh ? (g_ns - 0.5 * oh) : g_ns;
        double gr = (double)g_items / eff_g;
        if (tr->gpu_rate <= 0.0 || gr > tr->gpu_rate * MOL_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * MOL_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - MOL_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           MOL_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->cpu_rate <= 0.0 || cr > tr->cpu_rate * MOL_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * MOL_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - MOL_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           MOL_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < MOL_HETERO_MIN_FRAC) nf = 0.0;
        else if (nf > MOL_HETERO_MAX_FRAC) nf = 1.0;
        if (tr->gpu_alone_ns > 0.0 && wall_ns > tr->gpu_alone_ns * 1.03) {
            nf = 1.0;
        }
        if (fabs(nf - tr->frac) >= MOL_HETERO_HYSTERESIS || tr->frac <= 0.0 ||
            tr->frac >= 1.0) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static uint32_t choose_aligned_split(uint32_t total, double frac, uint64_t step)
{
    if (total <= 1u || step == 0ull || step >= (uint64_t)total) return 0u;
    if (frac <= 0.0 || frac >= 1.0) return 0u;
    uint64_t max_k = ((uint64_t)total - 1ull) / step;
    if (max_k == 0ull) return 0u;
    double raw = (frac * (double)total) / (double)step;
    uint64_t k = (uint64_t)(raw + 0.5);
    if (k < 1ull) k = 1ull;
    if (k > max_k) k = max_k;
    return (uint32_t)(k * step);
}

bm_status bm_gpu_mol_create(void *device, void *queue, bm_mol_mode mode,
                            bm_gpu_mol **out, char *message,
                            size_t message_size)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_mol_mode");
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev == nil && q != nil) dev = q.device;
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                set_msg(message, message_size, "no Metal device available");
                return BM_ERR_METAL;
            }
        }
        if (q != nil && q.device != dev) {
            set_msg(message, message_size, "queue device mismatch");
            return BM_ERR_ARG;
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size,
                        "failed to create Metal command queue");
                return BM_ERR_METAL;
            }
        }
        BmMolScratchPool *pool = [[BmMolScratchPool alloc] init];
        if (pool == nil) {
            set_msg(message, message_size, "failed to create scratch pool");
            return BM_ERR_MEMORY;
        }
        bm_gpu_mol *ctx = (bm_gpu_mol *)calloc(1u, sizeof(bm_gpu_mol));
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory allocating context");
            return BM_ERR_MEMORY;
        }
        ctx->dev = dev;
        ctx->queue = q;
        ctx->pool = pool;
        ctx->mode = mode;
        ctx->split_override = 0.0f;
        pthread_mutex_init(&ctx->cal_lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_MOL_CPU && mode != BM_MOL_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_mol_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_mol_free(bm_gpu_mol *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->cal_lock);
        ctx->pool = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_mol_set_split(bm_gpu_mol *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

static inline int any_private_bufs(const bm_mol_buf *bufs, size_t count)
{
    for (size_t i = 0u; i < count; i++) {
        if (bufs[i].buf != NULL &&
            is_private_buf((__bridge id<MTLBuffer>)bufs[i].buf)) {
            return 1;
        }
    }
    return 0;
}

static inline void *shared_ptr(bm_mol_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (uint8_t *)mb.contents + b.off;
}

static bm_status wait_cb_sc(id<MTLCommandBuffer> cb, BmMolScratch *sc,
                            int want_gpu_ts, double *gpu_ns_out)
{
    const uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sc.doneSig) {
        if (bm_cpu_now_ns() - t0 > MOL_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    if (want_gpu_ts) {
        [cb waitUntilCompleted];
        if (gpu_ns_out != NULL) {
            CFTimeInterval s = cb.GPUStartTime, e = cb.GPUEndTime;
            *gpu_ns_out = (e > s) ? (e - s) * 1e9 : 0.0;
        }
    } else if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// Low-Level Compute Encoding Helpers
// ---------------------------------------------------------------------------

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc,
                         const mol_gpu_cache *c, id<MTLBuffer> buf, size_t off,
                         uint32_t count)
{
    if (count == 0u) return;
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&count length:sizeof(count) atIndex:1];
    uint32_t n4 = div_up(count, 4u);
    uint32_t tg = n4 < MOL_TG ? n4 : MOL_TG;
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n4, tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void enc_copy_u32(id<MTLComputeCommandEncoder> enc,
                         const mol_gpu_cache *c, id<MTLBuffer> src,
                         size_t src_off, id<MTLBuffer> dst, size_t dst_off,
                         uint32_t count)
{
    if (count == 0u) return;
    [enc setComputePipelineState:c->pso[K_COPY_U32]];
    [enc setBuffer:src offset:src_off atIndex:0];
    [enc setBuffer:dst offset:dst_off atIndex:1];
    [enc setBytes:&count length:sizeof(count) atIndex:2];
    uint32_t tg = count < MOL_TG ? count : MOL_TG;
    [enc dispatchThreadgroups:MTLSizeMake(div_up(count, tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

// 2-level exclusive prefix scan (supports n <= 262,144 cells)
static void enc_scan_u32_2lv(id<MTLComputeCommandEncoder> enc,
                             const mol_gpu_cache *c, BmMolScratch *sc,
                             id<MTLBuffer> in_b, id<MTLBuffer> out_b,
                             size_t out_off, uint32_t n)
{
    uint32_t b1 = div_up(n, MOL_SCAN_ELEMS);
    [enc setComputePipelineState:c->pso[K_SCAN_BLOCKS]];
    [enc setBuffer:in_b offset:0 atIndex:0];
    [enc setBuffer:out_b offset:out_off atIndex:1];
    [enc setBuffer:sc->_priv[SC_I] offset:0 atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(b1, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
    if (b1 == 1u) return;

    [enc setComputePipelineState:c->pso[K_SCAN_BLOCKS]];
    [enc setBuffer:sc->_priv[SC_I] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_J] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_K] offset:0 atIndex:2];
    [enc setBytes:&b1 length:sizeof(b1) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_SCAN_ADD]];
    [enc setBuffer:out_b offset:out_off atIndex:0];
    [enc setBuffer:sc->_priv[SC_J] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_I] offset:0 atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(b1, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// Composable Single-Command-Buffer Metal _encode Implementations
// ---------------------------------------------------------------------------

// 1. SASA _encode
static bm_status encode_sasa_internal(
    bm_gpu_mol *ctx, id<MTLCommandBuffer> cb, bm_mol_buf pos_rad,
    bm_mol_buf gamma, bm_mol_buf area_out, bm_mol_buf exposed_out,
    bm_mol_buf summary, const bm_mol_sasa_params *params, uint32_t i_start,
    uint32_t i_end, int want_summary, BmMolScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_mol_sasa_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> pr_b = (__bridge id<MTLBuffer>)pos_rad.buf;
    id<MTLBuffer> gm_b = (__bridge id<MTLBuffer>)gamma.buf;
    id<MTLBuffer> ar_b = (__bridge id<MTLBuffer>)area_out.buf;
    id<MTLBuffer> ex_b = (__bridge id<MTLBuffer>)exposed_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    const uint32_t n = params->n;
    const size_t pr_len = (size_t)n * 16u;
    const size_t f1_len = (size_t)n * 4u;
    if (!check_range(pr_b, pos_rad.off, pr_len) ||
        !check_range(ar_b, area_out.off, f1_len)) {
        return BM_ERR_ARG;
    }
    if (gm_b != nil && !check_range(gm_b, gamma.off, f1_len)) return BM_ERR_ARG;
    if (ex_b != nil && !check_range(ex_b, exposed_out.off, f1_len)) {
        return BM_ERR_ARG;
    }
    if (sum_b != nil && !check_range(sum_b, summary.off, MOL_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    mol_mtl_range outs[3] = {
        {ar_b, area_out.off, f1_len},
        {ex_b, exposed_out.off, ex_b != nil ? f1_len : 0u},
        {sum_b, summary.off, sum_b != nil ? MOL_SUM_BYTES : 0u},
    };
    mol_mtl_range ins[2] = {
        {pr_b, pos_rad.off, pr_len},
        {gm_b, gamma.off, gm_b != nil ? f1_len : 0u},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    const mol_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, MOL_TG) || !pso_fits(c, K_COPY_U32, MOL_TG) ||
        !pso_fits(c, K_SCAN_BLOCKS, MOL_TG) ||
        !pso_fits(c, K_SCAN_ADD, MOL_TG) ||
        !pso_fits(c, K_SASA_BBOX_P1, MOL_TG) ||
        !pso_fits(c, K_SASA_BBOX_P2, MOL_TG) ||
        !pso_fits(c, K_SASA_BIN, MOL_TG) ||
        !pso_fits(c, K_SASA_SCATTER, MOL_TG) ||
        !pso_fits_sg32(c, K_SASA_EVAL_SG32, MOL_TG) ||
        !pso_fits(c, K_SASA_RED_P1, MOL_TG) ||
        !pso_fits(c, K_SASA_RED_P2, MOL_TG)) {
        return BM_ERR_METAL;
    }

    const uint32_t max_cells = 64u * 64u * 64u; // 262,144
    mol_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_A] = 256u * 32u;                          // bbox / red blocks
    need.priv[SC_B] = 64u;                                 // MolSasaGridG
    need.priv[SC_C] = (size_t)n * 4u;                      // atom_cid
    need.priv[SC_D] = (size_t)max_cells * 4u;              // cell_cnt
    need.priv[SC_E] = (size_t)(max_cells + 1u) * 4u;       // cell_off
    need.priv[SC_F] = (size_t)max_cells * 4u;              // cell_cur
    need.priv[SC_G] = (size_t)n * 4u;                      // cell_atoms
    need.priv[SC_H] = pr_len;                              // sorted_pr
    need.priv[SC_I] = 1024u * 4u;                          // scan blk_sum
    need.priv[SC_J] = 1024u * 4u;                          // scan blk_off
    need.priv[SC_K] = 64u;                                 // scan lvl2
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;
    need.sh[SH_AUX0] = (size_t)params->n_sphere_pts * 16u; // Fibonacci sphere

    BmMolScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    bm_mol_fibonacci_sphere(params->n_sphere_pts,
                            (float *)sc->_sh[SH_AUX0].contents);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint32_t span = i_end > i_start ? (i_end - i_start) : 0u;
    uint32_t bblk = div_up(n, MOL_TG);
    if (bblk > 256u) bblk = 256u;
    MolSasaP sp = {n, params->n_sphere_pts, params->probe_radius,
                   gm_b != nil ? 1u : 0u, ex_b != nil ? 1u : 0u, i_start, i_end,
                   bblk};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);
    enc_zero_u32(enc, c, sc->_priv[SC_D], 0u, max_cells);

    [enc setComputePipelineState:c->pso[K_SASA_BBOX_P1]];
    [enc setBuffer:pr_b offset:pos_rad.off atIndex:0];
    [enc setBuffer:(gm_b != nil ? gm_b : sc->_priv[SC_DUMMY])
            offset:(gm_b != nil ? gamma.off : 0u)
           atIndex:1];
    [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:2];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(bblk, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_SASA_BBOX_P2]];
    [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:1];
    [enc setBytes:&sp length:sizeof(sp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_SASA_BIN]];
    [enc setBuffer:pr_b offset:pos_rad.off atIndex:0];
    [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_C] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_D] offset:0 atIndex:3];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
    [enc setBytes:&sp length:sizeof(sp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, MOL_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

    enc_scan_u32_2lv(enc, c, sc, sc->_priv[SC_D], sc->_priv[SC_E], 0u,
                     max_cells);
    enc_copy_u32(enc, c, sc->_priv[SC_E], 0u, sc->_priv[SC_F], 0u, max_cells);

    [enc setComputePipelineState:c->pso[K_SASA_SCATTER]];
    [enc setBuffer:pr_b offset:pos_rad.off atIndex:0];
    [enc setBuffer:sc->_priv[SC_C] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_F] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_G] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_H] offset:0 atIndex:4];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, MOL_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

    if (span > 0u) {
        // 8 simdgroups (atoms) per 256-thread threadgroup
        [enc setComputePipelineState:c->pso[K_SASA_EVAL_SG32]];
        [enc setBuffer:pr_b offset:pos_rad.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_H] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_E] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_G] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:4];
        [enc setBuffer:sc->_sh[SH_AUX0] offset:0 atIndex:5];
        [enc setBuffer:ar_b offset:area_out.off atIndex:6];
        [enc setBuffer:(ex_b != nil ? ex_b : sc->_priv[SC_DUMMY])
                offset:(ex_b != nil ? exposed_out.off : 0u)
               atIndex:7];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:8];
        [enc setBytes:&sp length:sizeof(sp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(span, 8u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
    }

    if (want_summary || sum_b != nil) {
        uint32_t rblk = span > 0u ? div_up(span, MOL_TG) : 1u;
        if (rblk > 256u) rblk = 256u;
        sp.n_blocks = rblk;
        [enc setComputePipelineState:c->pso[K_SASA_RED_P1]];
        [enc setBuffer:ar_b offset:area_out.off atIndex:0];
        [enc setBuffer:(gm_b != nil ? gm_b : sc->_priv[SC_DUMMY])
                offset:(gm_b != nil ? gamma.off : 0u)
               atIndex:1];
        [enc setBuffer:(ex_b != nil ? ex_b : sc->_priv[SC_DUMMY])
                offset:(ex_b != nil ? exposed_out.off : 0u)
               atIndex:2];
        [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:3];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(rblk, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

        uint32_t has_sum = sum_b != nil ? 1u : 0u;
        [enc setComputePipelineState:c->pso[K_SASA_RED_P2]];
        [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(has_sum ? sum_b : sc->_priv[SC_DUMMY])
                offset:(has_sum ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc setBytes:&has_sum length:sizeof(has_sum) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_mol_sasa_f32_encode(bm_gpu_mol *ctx, void *cb,
                                     bm_mol_buf pos_rad, bm_mol_buf gamma,
                                     bm_mol_buf area_out,
                                     bm_mol_buf exposed_out, bm_mol_buf summary,
                                     const bm_mol_sasa_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_sasa_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, pos_rad, gamma, area_out,
            exposed_out, summary, params, 0u, params->n, 0, NULL);
    }
}

// 2. GBSA _encode (all 3 passes + energy reduction in ONE single CB)
static bm_status encode_gbsa_internal(
    bm_gpu_mol *ctx, id<MTLCommandBuffer> cb, bm_mol_buf pos_rad,
    bm_mol_buf charges, bm_mol_buf scales, bm_mol_buf born_rad_out,
    bm_mol_buf force_out, bm_mol_buf summary, const bm_mol_gbsa_params *params,
    int want_summary, BmMolScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_mol_gbsa_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> pr_b = (__bridge id<MTLBuffer>)pos_rad.buf;
    id<MTLBuffer> q_b = (__bridge id<MTLBuffer>)charges.buf;
    id<MTLBuffer> sc_b = (__bridge id<MTLBuffer>)scales.buf;
    id<MTLBuffer> br_b = (__bridge id<MTLBuffer>)born_rad_out.buf;
    id<MTLBuffer> fo_b = (__bridge id<MTLBuffer>)force_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    const uint32_t n = params->n;
    const size_t f4_len = (size_t)n * 16u;
    const size_t f1_len = (size_t)n * 4u;
    if (!check_range(pr_b, pos_rad.off, f4_len) ||
        !check_range(q_b, charges.off, f1_len) ||
        !check_range(br_b, born_rad_out.off, f1_len)) {
        return BM_ERR_ARG;
    }
    if (sc_b != nil && !check_range(sc_b, scales.off, f1_len)) return BM_ERR_ARG;
    if (fo_b != nil && !check_range(fo_b, force_out.off, f4_len)) {
        return BM_ERR_ARG;
    }
    if (sum_b != nil && !check_range(sum_b, summary.off, MOL_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    mol_mtl_range outs[3] = {
        {br_b, born_rad_out.off, f1_len},
        {fo_b, force_out.off, fo_b != nil ? f4_len : 0u},
        {sum_b, summary.off, sum_b != nil ? MOL_SUM_BYTES : 0u},
    };
    mol_mtl_range ins[3] = {
        {pr_b, pos_rad.off, f4_len},
        {q_b, charges.off, f1_len},
        {sc_b, scales.off, sc_b != nil ? f1_len : 0u},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

    const mol_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, MOL_TG) ||
        !pso_fits(c, K_GBSA_VALIDATE, MOL_TG) ||
        !pso_fits(c, K_GBSA_PASS1, 128u) || !pso_fits(c, K_GBSA_PASS2, 128u) ||
        !pso_fits(c, K_GBSA_PASS3, 128u) ||
        !pso_fits(c, K_GBSA_RED_P1, MOL_TG) ||
        !pso_fits(c, K_GBSA_RED_P2, MOL_TG)) {
        return BM_ERR_METAL;
    }

    mol_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_A] = f4_len;      // geom
    need.priv[SC_B] = f4_len;      // aux
    need.priv[SC_C] = f1_len;      // dR_dI
    need.priv[SC_D] = f1_len;      // B_out
    need.priv[SC_E] = f1_len;      // e_atom
    need.priv[SC_F] = 256u * 16u;  // red blocks
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;

    BmMolScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    float tau = (float)((double)params->coulomb_const *
                        (1.0 / (double)params->eps_in -
                         1.0 / (double)params->eps_out));
    uint32_t rblk = div_up(n, MOL_TG);
    if (rblk > 256u) rblk = 256u;
    MolGbsaP gp = {n,
                   0u,
                   n,
                   sc_b != nil ? 1u : 0u,
                   fo_b != nil ? 1u : 0u,
                   tau,
                   params->radius_offset,
                   params->obc_alpha,
                   params->obc_beta,
                   params->obc_gamma,
                   rblk,
                   0u};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);

    [enc setComputePipelineState:c->pso[K_GBSA_VALIDATE]];
    [enc setBuffer:pr_b offset:pos_rad.off atIndex:0];
    [enc setBuffer:q_b offset:charges.off atIndex:1];
    [enc setBuffer:(sc_b != nil ? sc_b : sc->_priv[SC_DUMMY])
            offset:(sc_b != nil ? scales.off : 0u)
           atIndex:2];
    [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:4];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
    [enc setBytes:&gp length:sizeof(gp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, MOL_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

    uint32_t tg128 = 128u;
    [enc setComputePipelineState:c->pso[K_GBSA_PASS1]];
    [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:1];
    [enc setBuffer:br_b offset:born_rad_out.off atIndex:2];
    [enc setBuffer:sc->_priv[SC_C] offset:0 atIndex:3];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, tg128), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg128, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_GBSA_PASS2]];
    [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:1];
    [enc setBuffer:br_b offset:born_rad_out.off atIndex:2];
    [enc setBuffer:sc->_priv[SC_C] offset:0 atIndex:3];
    [enc setBuffer:(fo_b != nil ? fo_b : sc->_priv[SC_DUMMY])
            offset:(fo_b != nil ? force_out.off : 0u)
           atIndex:4];
    [enc setBuffer:sc->_priv[SC_D] offset:0 atIndex:5];
    [enc setBuffer:sc->_priv[SC_E] offset:0 atIndex:6];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
    [enc setBytes:&gp length:sizeof(gp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, tg128), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg128, 1u, 1u)];

    if (fo_b != nil) {
        [enc setComputePipelineState:c->pso[K_GBSA_PASS3]];
        [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_D] offset:0 atIndex:2];
        [enc setBuffer:fo_b offset:force_out.off atIndex:3];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n, tg128), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg128, 1u, 1u)];
    }

    if (want_summary || sum_b != nil) {
        [enc setComputePipelineState:c->pso[K_GBSA_RED_P1]];
        [enc setBuffer:sc->_priv[SC_E] offset:0 atIndex:0];
        [enc setBuffer:(fo_b != nil ? fo_b : sc->_priv[SC_DUMMY])
                offset:(fo_b != nil ? force_out.off : 0u)
               atIndex:1];
        [enc setBuffer:br_b offset:born_rad_out.off atIndex:2];
        [enc setBuffer:sc->_priv[SC_F] offset:0 atIndex:3];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(rblk, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

        uint32_t has_sum = sum_b != nil ? 1u : 0u;
        [enc setComputePipelineState:c->pso[K_GBSA_RED_P2]];
        [enc setBuffer:sc->_priv[SC_F] offset:0 atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(has_sum ? sum_b : sc->_priv[SC_DUMMY])
                offset:(has_sum ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc setBytes:&has_sum length:sizeof(has_sum) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_mol_gbsa_f32_encode(bm_gpu_mol *ctx, void *cb,
                                     bm_mol_buf pos_rad, bm_mol_buf charges,
                                     bm_mol_buf scales, bm_mol_buf born_rad_out,
                                     bm_mol_buf force_out, bm_mol_buf summary,
                                     const bm_mol_gbsa_params *params)
{
    @autoreleasepool {
        return encode_gbsa_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, pos_rad, charges, scales,
            born_rad_out, force_out, summary, params, 0, NULL);
    }
}

// 3. 3D NPBE / LPBE Multigrid V-Cycle _encode (ALL V-cycles in ONE single CB)
typedef struct gpu_pb_lv {
    uint32_t nx, ny, nz;
    size_t n_vox;
    float h, inv_h2;
    uint32_t is_vertex;
    size_t off_e, off_r, off_rhs, off_eps, off_k2;
} gpu_pb_lv;

static uint32_t gpu_pb_build_levels(uint32_t nx, uint32_t ny, uint32_t nz,
                                    float h, gpu_pb_lv lv[MOL_PB_MAX_LEVELS],
                                    size_t *ws_bytes_out, uint32_t nonlinear)
{
    uint32_t L = 0u;
    lv[0].nx = nx; lv[0].ny = ny; lv[0].nz = nz;
    lv[0].n_vox = (size_t)nx * ny * nz;
    lv[0].h = h; lv[0].inv_h2 = (1.0f / h) / h;
    lv[0].is_vertex = 1u;
    L = 1u;
    while (L < MOL_PB_MAX_LEVELS) {
        uint32_t ax = lv[L - 1u].nx, ay = lv[L - 1u].ny, az = lv[L - 1u].nz;
        if (ax >= 8u && ay >= 8u && az >= 8u && ((ax & 1u) == 0u) &&
            ((ay & 1u) == 0u) && ((az & 1u) == 0u)) {
            lv[L].nx = ax >> 1; lv[L].ny = ay >> 1; lv[L].nz = az >> 1;
            lv[L].n_vox = (size_t)lv[L].nx * lv[L].ny * lv[L].nz;
            lv[L].h = lv[L - 1u].h * 2.0f;
            lv[L].inv_h2 = (1.0f / lv[L].h) / lv[L].h;
            lv[L].is_vertex = 0u;
            L++;
        } else if (ax >= 9u && ay >= 9u && az >= 9u && ((ax & 1u) == 1u) &&
                   ((ay & 1u) == 1u) && ((az & 1u) == 1u)) {
            lv[L].nx = (ax + 1u) >> 1;
            lv[L].ny = (ay + 1u) >> 1;
            lv[L].nz = (az + 1u) >> 1;
            lv[L].n_vox = (size_t)lv[L].nx * lv[L].ny * lv[L].nz;
            lv[L].h = lv[L - 1u].h * 2.0f;
            lv[L].inv_h2 = (1.0f / lv[L].h) / lv[L].h;
            lv[L].is_vertex = 1u;
            L++;
        } else {
            break;
        }
        if (lv[L - 1u].n_vox <= 512u) break;
    }

    size_t off = 0u;
    lv[0].off_r = off; off += lv[0].n_vox * 4u;
    lv[0].off_k2 = nonlinear ? off : 0u;
    if (nonlinear) off += lv[0].n_vox * 4u;
    for (uint32_t l = 1u; l < L; l++) {
        size_t b = lv[l].n_vox * 4u;
        lv[l].off_e = off;   off += b;
        lv[l].off_r = off;   off += b;
        lv[l].off_rhs = off; off += b;
        lv[l].off_eps = off; off += b;
        lv[l].off_k2 = off;  off += b;
    }
    *ws_bytes_out = off;
    return L;
}

static void enc_pb_rbgs(id<MTLComputeCommandEncoder> enc,
                        const mol_gpu_cache *c, id<MTLBuffer> stat_b,
                        id<MTLBuffer> phi_b, size_t phi_o, id<MTLBuffer> eps_b,
                        size_t eps_o, id<MTLBuffer> k2_b, size_t k2_o,
                        id<MTLBuffer> rhs_b, size_t rhs_o, const gpu_pb_lv *lv,
                        uint32_t nonlinear, uint32_t fixed_bc, uint32_t sweeps)
{
    uint32_t x_span = fixed_bc ? (lv->nx - 2u) : lv->nx;
    uint32_t y_span = fixed_bc ? (lv->ny - 2u) : lv->ny;
    uint32_t z_span = fixed_bc ? (lv->nz - 2u) : lv->nz;
    uint32_t hx = div_up(x_span, 2u);
    MTLSize tg = MTLSizeMake(8u, 8u, 4u);
    MTLSize grid =
        MTLSizeMake(div_up(hx, 8u), div_up(y_span, 8u), div_up(z_span, 4u));
    MolPbLvP p;
    memset(&p, 0, sizeof p);
    p.nx = lv->nx; p.ny = lv->ny; p.nz = lv->nz;
    p.inv_h2 = lv->inv_h2;
    p.nonlinear = nonlinear;
    p.fixed_bc = fixed_bc;
    [enc setComputePipelineState:c->pso[K_PB_RBGS]];
    [enc setBuffer:phi_b offset:phi_o atIndex:0];
    [enc setBuffer:eps_b offset:eps_o atIndex:1];
    [enc setBuffer:k2_b offset:k2_o atIndex:2];
    [enc setBuffer:rhs_b offset:rhs_o atIndex:3];
    [enc setBuffer:stat_b offset:0 atIndex:4];
    for (uint32_t s = 0u; s < sweeps; s++) {
        for (uint32_t col = 0u; col < 2u; col++) {
            p.color = col;
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
    }
}

static bm_status encode_pb_internal(
    bm_gpu_mol *ctx, id<MTLCommandBuffer> cb, bm_mol_buf eps_map,
    bm_mol_buf kappa2_map, bm_mol_buf rho, bm_mol_buf phi_init,
    bm_mol_buf phi_out, bm_mol_buf summary, const bm_mol_pb_params *params,
    int want_summary, BmMolScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_mol_pb_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> eps_b = (__bridge id<MTLBuffer>)eps_map.buf;
    id<MTLBuffer> k2_b = (__bridge id<MTLBuffer>)kappa2_map.buf;
    id<MTLBuffer> rho_b = (__bridge id<MTLBuffer>)rho.buf;
    id<MTLBuffer> pi_b = (__bridge id<MTLBuffer>)phi_init.buf;
    id<MTLBuffer> po_b = (__bridge id<MTLBuffer>)phi_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t n_vox = (size_t)params->nx * params->ny * params->nz;
    const size_t vbytes = n_vox * 4u;
    if (!check_range(eps_b, eps_map.off, vbytes) ||
        !check_range(k2_b, kappa2_map.off, vbytes) ||
        !check_range(rho_b, rho.off, vbytes) ||
        !check_range(po_b, phi_out.off, vbytes)) {
        return BM_ERR_ARG;
    }
    if (pi_b != nil && !check_range(pi_b, phi_init.off, vbytes)) {
        return BM_ERR_ARG;
    }
    if (sum_b != nil && !check_range(sum_b, summary.off, MOL_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    mol_mtl_range outs[2] = {
        {po_b, phi_out.off, vbytes},
        {sum_b, summary.off, sum_b != nil ? MOL_SUM_BYTES : 0u},
    };
    mol_mtl_range ins[4] = {
        {eps_b, eps_map.off, vbytes},
        {k2_b, kappa2_map.off, vbytes},
        {rho_b, rho.off, vbytes},
        {pi_b, phi_init.off, pi_b != nil ? vbytes : 0u},
    };
    if (check_mtl_overlaps(outs, 2u, ins, 4u)) return BM_ERR_ARG;

    const mol_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, MOL_TG) ||
        !pso_fits(c, K_PB_VALIDATE_INIT, MOL_TG) ||
        !pso_fits(c, K_PB_RBGS, MOL_TG) ||
        !pso_fits(c, K_PB_COARSE_TG, MOL_TG) ||
        !pso_fits(c, K_PB_RESID, MOL_TG) ||
        !pso_fits(c, K_PB_RESTRICT, MOL_TG) ||
        !pso_fits(c, K_PB_PROLONG_ADD, MOL_TG) ||
        !pso_fits(c, K_PB_SUM_P1, MOL_TG) ||
        !pso_fits(c, K_PB_SUM_P2, MOL_TG)) {
        return BM_ERR_METAL;
    }

    const uint32_t nonlinear = params->eq_type == BM_MOL_PB_NONLINEAR ? 1u : 0u;
    gpu_pb_lv lv[MOL_PB_MAX_LEVELS];
    size_t ws_bytes = 0u;
    uint32_t L = gpu_pb_build_levels(params->nx, params->ny, params->nz,
                                     params->h, lv, &ws_bytes, nonlinear);
    if (ws_bytes > (size_t)UINT32_MAX) return BM_ERR_RANGE;

    mol_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_A] = ws_bytes;
    need.priv[SC_B] = 256u * 32u; // PbRedBlk
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;

    BmMolScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const uint32_t nu1 = params->nu1 == 0u ? 2u : params->nu1;
    const uint32_t nu2 = params->nu2 == 0u ? 2u : params->nu2;
    const uint32_t c_iters =
        params->coarse_iters == 0u ? 32u : params->coarse_iters;
    id<MTLBuffer> ws = sc->_priv[SC_A];
    MTLSize tg3 = MTLSizeMake(8u, 8u, 4u);

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);
    {
        MolPbLvP vp;
        memset(&vp, 0, sizeof vp);
        vp.nx = params->nx; vp.ny = params->ny; vp.nz = params->nz;
        vp.has_init = pi_b != nil ? 1u : 0u;
        [enc setComputePipelineState:c->pso[K_PB_VALIDATE_INIT]];
        [enc setBuffer:eps_b offset:eps_map.off atIndex:0];
        [enc setBuffer:k2_b offset:kappa2_map.off atIndex:1];
        [enc setBuffer:rho_b offset:rho.off atIndex:2];
        [enc setBuffer:(pi_b != nil ? pi_b : sc->_priv[SC_DUMMY])
                offset:(pi_b != nil ? phi_init.off : 0u)
               atIndex:3];
        [enc setBuffer:po_b offset:phi_out.off atIndex:4];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
        [enc setBytes:&vp length:sizeof(vp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up((uint32_t)n_vox, MOL_TG),
                                              1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
    }

    // Pre-restrict static eps hierarchy once (and k2 once for LPBE)
    for (uint32_t l = 0u; l + 1u < L; l++) {
        enc_zero_u32(enc, c, ws, lv[l].off_r, (uint32_t)lv[l].n_vox);
        MolPbLvP rp;
        memset(&rp, 0, sizeof rp);
        rp.nx = lv[l].nx; rp.ny = lv[l].ny; rp.nz = lv[l].nz;
        rp.cnx = lv[l + 1u].nx; rp.cny = lv[l + 1u].ny; rp.cnz = lv[l + 1u].nz;
        rp.is_vertex = lv[l + 1u].is_vertex;
        rp.color = nonlinear ? 1u : 3u;
        [enc setComputePipelineState:c->pso[K_PB_RESTRICT]];
        [enc setBuffer:ws offset:lv[l].off_r atIndex:0];
        [enc setBuffer:(l == 0u ? eps_b : ws)
                offset:(l == 0u ? eps_map.off : lv[l].off_eps)
               atIndex:1];
        [enc setBuffer:(l == 0u ? k2_b : ws)
                offset:(l == 0u ? kappa2_map.off : lv[l].off_k2)
               atIndex:2];
        [enc setBuffer:ws offset:lv[l + 1u].off_rhs atIndex:3];
        [enc setBuffer:ws offset:lv[l + 1u].off_eps atIndex:4];
        [enc setBuffer:ws offset:lv[l + 1u].off_k2 atIndex:5];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:6];
        [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(rp.cnx, 8u),
                                              div_up(rp.cny, 8u),
                                              div_up(rp.cnz, 4u))
            threadsPerThreadgroup:tg3];
    }

    for (uint32_t vc = 0u; vc < params->n_vcycles; vc++) {
        enc_pb_rbgs(enc, c, sc->_sh[SH_STAT], po_b, phi_out.off, eps_b,
                    eps_map.off, k2_b, kappa2_map.off, rho_b, rho.off, &lv[0],
                    nonlinear, 1u, nu1);
        if (L > 1u) {
            // Level 0 residual + Jacobian k_eff^2
            MolPbLvP res0;
            memset(&res0, 0, sizeof res0);
            res0.nx = lv[0].nx; res0.ny = lv[0].ny; res0.nz = lv[0].nz;
            res0.inv_h2 = lv[0].inv_h2;
            res0.nonlinear = nonlinear;
            res0.fixed_bc = 1u;
            res0.write_keff = nonlinear;
            [enc setComputePipelineState:c->pso[K_PB_RESID]];
            [enc setBuffer:po_b offset:phi_out.off atIndex:0];
            [enc setBuffer:eps_b offset:eps_map.off atIndex:1];
            [enc setBuffer:k2_b offset:kappa2_map.off atIndex:2];
            [enc setBuffer:rho_b offset:rho.off atIndex:3];
            [enc setBuffer:ws offset:lv[0].off_r atIndex:4];
            [enc setBuffer:(nonlinear ? ws : sc->_priv[SC_DUMMY])
                    offset:(nonlinear ? lv[0].off_k2 : 0u)
                   atIndex:5];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:6];
            [enc setBytes:&res0 length:sizeof(res0) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(lv[0].nx, 8u),
                                                  div_up(lv[0].ny, 8u),
                                                  div_up(lv[0].nz, 4u))
                threadsPerThreadgroup:tg3];

            for (uint32_t l = 0u; l + 1u < L; l++) {
                MolPbLvP rp;
                memset(&rp, 0, sizeof rp);
                rp.nx = lv[l].nx; rp.ny = lv[l].ny; rp.nz = lv[l].nz;
                rp.cnx = lv[l + 1u].nx;
                rp.cny = lv[l + 1u].ny;
                rp.cnz = lv[l + 1u].nz;
                rp.is_vertex = lv[l + 1u].is_vertex;
                rp.color = nonlinear ? 2u : 0u;
                [enc setComputePipelineState:c->pso[K_PB_RESTRICT]];
                [enc setBuffer:ws offset:lv[l].off_r atIndex:0];
                [enc setBuffer:sc->_priv[SC_DUMMY] offset:0 atIndex:1];
                [enc setBuffer:(nonlinear ? ws : sc->_priv[SC_DUMMY])
                        offset:(nonlinear ? lv[l].off_k2 : 0u)
                       atIndex:2];
                [enc setBuffer:ws offset:lv[l + 1u].off_rhs atIndex:3];
                [enc setBuffer:sc->_priv[SC_DUMMY] offset:0 atIndex:4];
                [enc setBuffer:(nonlinear ? ws : sc->_priv[SC_DUMMY])
                        offset:(nonlinear ? lv[l + 1u].off_k2 : 0u)
                       atIndex:5];
                [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:6];
                [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(div_up(rp.cnx, 8u),
                                                      div_up(rp.cny, 8u),
                                                      div_up(rp.cnz, 4u))
                    threadsPerThreadgroup:tg3];

                enc_zero_u32(enc, c, ws, lv[l + 1u].off_e,
                             (uint32_t)lv[l + 1u].n_vox);
                if (l + 2u < L) {
                    enc_pb_rbgs(enc, c, sc->_sh[SH_STAT], ws, lv[l + 1u].off_e,
                                ws, lv[l + 1u].off_eps, ws, lv[l + 1u].off_k2,
                                ws, lv[l + 1u].off_rhs, &lv[l + 1u], 0u,
                                lv[l + 1u].is_vertex, nu1);
                    MolPbLvP rl;
                    memset(&rl, 0, sizeof rl);
                    rl.nx = lv[l + 1u].nx;
                    rl.ny = lv[l + 1u].ny;
                    rl.nz = lv[l + 1u].nz;
                    rl.inv_h2 = lv[l + 1u].inv_h2;
                    rl.fixed_bc = lv[l + 1u].is_vertex;
                    [enc setComputePipelineState:c->pso[K_PB_RESID]];
                    [enc setBuffer:ws offset:lv[l + 1u].off_e atIndex:0];
                    [enc setBuffer:ws offset:lv[l + 1u].off_eps atIndex:1];
                    [enc setBuffer:ws offset:lv[l + 1u].off_k2 atIndex:2];
                    [enc setBuffer:ws offset:lv[l + 1u].off_rhs atIndex:3];
                    [enc setBuffer:ws offset:lv[l + 1u].off_r atIndex:4];
                    [enc setBuffer:sc->_priv[SC_DUMMY] offset:0 atIndex:5];
                    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:6];
                    [enc setBytes:&rl length:sizeof(rl) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(div_up(rl.nx, 8u),
                                                          div_up(rl.ny, 8u),
                                                          div_up(rl.nz, 4u))
                        threadsPerThreadgroup:tg3];
                }
            }

            // Coarsest-level solve (single-TG SRAM when <= 512 voxels)
            if (lv[L - 1u].n_vox <= 512u) {
                MolPbLvP cp;
                memset(&cp, 0, sizeof cp);
                cp.nx = lv[L - 1u].nx;
                cp.ny = lv[L - 1u].ny;
                cp.nz = lv[L - 1u].nz;
                cp.inv_h2 = lv[L - 1u].inv_h2;
                cp.fixed_bc = lv[L - 1u].is_vertex;
                cp.iters = c_iters;
                [enc setComputePipelineState:c->pso[K_PB_COARSE_TG]];
                [enc setBuffer:ws offset:lv[L - 1u].off_e atIndex:0];
                [enc setBuffer:ws offset:lv[L - 1u].off_eps atIndex:1];
                [enc setBuffer:ws offset:lv[L - 1u].off_k2 atIndex:2];
                [enc setBuffer:ws offset:lv[L - 1u].off_rhs atIndex:3];
                [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
            } else {
                enc_pb_rbgs(enc, c, sc->_sh[SH_STAT], ws, lv[L - 1u].off_e, ws,
                            lv[L - 1u].off_eps, ws, lv[L - 1u].off_k2, ws,
                            lv[L - 1u].off_rhs, &lv[L - 1u], 0u,
                            lv[L - 1u].is_vertex, c_iters);
            }

            // Prolongate & post-smooth up V-cycle
            for (int l = (int)L - 2; l >= 0; l--) {
                MolPbLvP pp;
                memset(&pp, 0, sizeof pp);
                pp.nx = lv[l].nx; pp.ny = lv[l].ny; pp.nz = lv[l].nz;
                pp.cnx = lv[l + 1].nx;
                pp.cny = lv[l + 1].ny;
                pp.cnz = lv[l + 1].nz;
                pp.is_vertex = lv[l + 1].is_vertex;
                pp.fixed_bc = (l == 0 || lv[l].is_vertex) ? 1u : 0u;
                pp.clamp_step = (l == 0 && nonlinear) ? 1u : 0u;
                [enc setComputePipelineState:c->pso[K_PB_PROLONG_ADD]];
                [enc setBuffer:ws offset:lv[l + 1].off_e atIndex:0];
                [enc setBuffer:(l == 0 ? po_b : ws)
                        offset:(l == 0 ? phi_out.off : lv[l].off_e)
                       atIndex:1];
                [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
                [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(div_up(pp.nx, 8u),
                                                      div_up(pp.ny, 8u),
                                                      div_up(pp.nz, 4u))
                    threadsPerThreadgroup:tg3];

                if (l > 0) {
                    enc_pb_rbgs(enc, c, sc->_sh[SH_STAT], ws, lv[l].off_e, ws,
                                lv[l].off_eps, ws, lv[l].off_k2, ws,
                                lv[l].off_rhs, &lv[l], 0u, lv[l].is_vertex, nu2);
                } else {
                    enc_pb_rbgs(enc, c, sc->_sh[SH_STAT], po_b, phi_out.off,
                                eps_b, eps_map.off, k2_b, kappa2_map.off, rho_b,
                                rho.off, &lv[0], nonlinear, 1u, nu2);
                }
            }
        } else {
            enc_pb_rbgs(enc, c, sc->_sh[SH_STAT], po_b, phi_out.off, eps_b,
                        eps_map.off, k2_b, kappa2_map.off, rho_b, rho.off,
                        &lv[0], nonlinear, 1u, nu2);
        }
    }

    if (want_summary || sum_b != nil) {
        MolPbLvP res0;
        memset(&res0, 0, sizeof res0);
        res0.nx = lv[0].nx; res0.ny = lv[0].ny; res0.nz = lv[0].nz;
        res0.inv_h2 = lv[0].inv_h2;
        res0.h3 = params->h * params->h * params->h;
        res0.nonlinear = nonlinear;
        res0.fixed_bc = 1u;
        [enc setComputePipelineState:c->pso[K_PB_RESID]];
        [enc setBuffer:po_b offset:phi_out.off atIndex:0];
        [enc setBuffer:eps_b offset:eps_map.off atIndex:1];
        [enc setBuffer:k2_b offset:kappa2_map.off atIndex:2];
        [enc setBuffer:rho_b offset:rho.off atIndex:3];
        [enc setBuffer:ws offset:lv[0].off_r atIndex:4];
        [enc setBuffer:sc->_priv[SC_DUMMY] offset:0 atIndex:5];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:6];
        [enc setBytes:&res0 length:sizeof(res0) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(lv[0].nx, 8u),
                                              div_up(lv[0].ny, 8u),
                                              div_up(lv[0].nz, 4u))
            threadsPerThreadgroup:tg3];

        uint32_t rblk = div_up((uint32_t)n_vox, MOL_TG);
        if (rblk > 256u) rblk = 256u;
        [enc setComputePipelineState:c->pso[K_PB_SUM_P1]];
        [enc setBuffer:po_b offset:phi_out.off atIndex:0];
        [enc setBuffer:ws offset:lv[0].off_r atIndex:1];
        [enc setBuffer:rho_b offset:rho.off atIndex:2];
        [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:3];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
        [enc setBytes:&res0 length:sizeof(res0) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(rblk, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

        uint32_t meta[4] = {rblk, params->n_vcycles, sum_b != nil ? 1u : 0u, 0u};
        [enc setComputePipelineState:c->pso[K_PB_SUM_P2]];
        [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(sum_b != nil ? sum_b : sc->_priv[SC_DUMMY])
                offset:(sum_b != nil ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:&res0 length:sizeof(res0) atIndex:3];
        [enc setBytes:meta length:sizeof(meta) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_mol_pb_solve_f32_encode(bm_gpu_mol *ctx, void *cb,
                                         bm_mol_buf eps_map,
                                         bm_mol_buf kappa2_map, bm_mol_buf rho,
                                         bm_mol_buf phi_init,
                                         bm_mol_buf phi_out, bm_mol_buf summary,
                                         const bm_mol_pb_params *params)
{
    @autoreleasepool {
        return encode_pb_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, eps_map, kappa2_map, rho,
            phi_init, phi_out, summary, params, 0, NULL);
    }
}

// 4. 3D FFT Rigid-Body Protein Docking _encode (ONE single CB!)
static bm_status encode_fft_dock_internal(
    bm_gpu_mol *ctx, id<MTLCommandBuffer> cb, bm_mol_buf rec_grid,
    bm_mol_buf lig_pos, bm_mol_buf lig_vals, bm_mol_buf rotations,
    bm_mol_buf top_poses_out, bm_mol_buf corr_out, bm_mol_buf summary,
    const bm_mol_fft_dock_params *params, int want_summary,
    BmMolScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_mol_fft_dock_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> rg_b = (__bridge id<MTLBuffer>)rec_grid.buf;
    id<MTLBuffer> lp_b = (__bridge id<MTLBuffer>)lig_pos.buf;
    id<MTLBuffer> lv_b = (__bridge id<MTLBuffer>)lig_vals.buf;
    id<MTLBuffer> rt_b = (__bridge id<MTLBuffer>)rotations.buf;
    id<MTLBuffer> tp_b = (__bridge id<MTLBuffer>)top_poses_out.buf;
    id<MTLBuffer> co_b = (__bridge id<MTLBuffer>)corr_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t n_vox = (size_t)params->nx * params->ny * params->nz;
    const size_t B = params->n_orientations;
    const size_t rg_len = n_vox * 8u;
    const size_t lp_len = (size_t)params->n_lig_atoms * 16u;
    const size_t lv_len = (size_t)params->n_lig_atoms * 8u;
    const size_t rt_len = B * 36u;
    const size_t tp_len = B * params->top_k * 16u;
    uint64_t co_len64 = 0ull;
    if (co_b != nil && (mul_u64_ovf(B, (uint64_t)n_vox * 4ull, &co_len64) ||
                        co_len64 > (uint64_t)UINT32_MAX)) {
        return BM_ERR_RANGE;
    }
    const size_t co_len = (size_t)co_len64;

    if (!check_range(rg_b, rec_grid.off, rg_len) ||
        !check_range(lp_b, lig_pos.off, lp_len) ||
        !check_range(lv_b, lig_vals.off, lv_len) ||
        !check_range(rt_b, rotations.off, rt_len) ||
        !check_range(tp_b, top_poses_out.off, tp_len)) {
        return BM_ERR_ARG;
    }
    if (co_b != nil && !check_range(co_b, corr_out.off, co_len)) {
        return BM_ERR_ARG;
    }
    if (sum_b != nil && !check_range(sum_b, summary.off, MOL_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    mol_mtl_range outs[3] = {
        {tp_b, top_poses_out.off, tp_len},
        {co_b, corr_out.off, co_b != nil ? co_len : 0u},
        {sum_b, summary.off, sum_b != nil ? MOL_SUM_BYTES : 0u},
    };
    mol_mtl_range ins[4] = {
        {rg_b, rec_grid.off, rg_len},
        {lp_b, lig_pos.off, lp_len},
        {lv_b, lig_vals.off, lv_len},
        {rt_b, rotations.off, rt_len},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

    const mol_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, MOL_TG) ||
        !pso_fits(c, K_DOCK_VALIDATE, MOL_TG) ||
        !pso_fits(c, K_DOCK_VOXELIZE, MOL_TG) ||
        !pso_fits(c, K_FFT_X, MOL_TG) || !pso_fits(c, K_FFT_Y, MOL_TG) ||
        !pso_fits(c, K_FFT_Z_FWD, MOL_TG) ||
        !pso_fits(c, K_FFT_Z_MUL_IZ, MOL_TG) ||
        !pso_fits(c, K_FFT_X_INV_TOPK, MOL_TG) ||
        !pso_fits(c, K_DOCK_TOPK_MERGE, MOL_TG) ||
        !pso_fits(c, K_DOCK_SUMMARY, MOL_TG)) {
        return BM_ERR_METAL;
    }

    const int use_xy64 =
        (params->nx == 64u && params->ny == 64u &&
         pso_fits_sg32(c, K_FFT_XY_FWD_64, MOL_TG) &&
         pso_fits_sg32(c, K_FFT_XY_INV_TOPK_64, MOL_TG) &&
         [ctx->dev maxThreadgroupMemoryLength] >= 32768u);

    // Keep 64^3 chunks SLC-resident (<= 16 MiB) and 128^3 in <= 128 MiB
    uint64_t chunk_cap = rg_len <= (4u << 20) ? (16ull << 20) : (128ull << 20);
    uint32_t max_chunk = (uint32_t)(chunk_cap / (uint64_t)rg_len);
    if (max_chunk < 1u) max_chunk = 1u;
    if (max_chunk > 32u) max_chunk = 32u;
    uint32_t chunk_b = params->n_orientations < max_chunk
                           ? params->n_orientations
                           : max_chunk;
    uint32_t rows_tg = 512u / params->nx;
    uint32_t total_rows = params->ny * params->nz;
    uint32_t n_groups = div_up(total_rows, rows_tg);
    uint32_t n_blocks = use_xy64 ? params->nz
                                 : (n_groups < 256u ? n_groups : 256u);

    mol_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_A] = rg_len;                                  // rec_hat
    need.priv[SC_B] = (size_t)chunk_b * rg_len;                // lig chunk grid
    need.priv[SC_C] = (size_t)chunk_b * n_blocks * params->top_k * 4u; // blk_s
    need.priv[SC_D] = (size_t)chunk_b * n_blocks * params->top_k * 4u; // blk_i
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;

    BmMolScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    MolDockP dp = {params->nx,
                   params->ny,
                   params->nz,
                   params->n_lig_atoms,
                   0u,
                   chunk_b,
                   params->top_k,
                   co_b != nil ? 1u : 0u,
                   params->h,
                   params->origin_x,
                   params->origin_y,
                   params->origin_z,
                   1.0f / (float)n_vox,
                   0u,
                   n_blocks,
                   params->n_orientations};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);

    uint32_t val_n = (uint32_t)n_vox;
    if (params->n_lig_atoms > val_n) val_n = params->n_lig_atoms;
    if (params->n_orientations * 9u > val_n) val_n = params->n_orientations * 9u;
    [enc setComputePipelineState:c->pso[K_DOCK_VALIDATE]];
    [enc setBuffer:rg_b offset:rec_grid.off atIndex:0];
    [enc setBuffer:lp_b offset:lig_pos.off atIndex:1];
    [enc setBuffer:lv_b offset:lig_vals.off atIndex:2];
    [enc setBuffer:rt_b offset:rotations.off atIndex:3];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
    [enc setBytes:&dp length:sizeof(dp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(val_n, MOL_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

    // Receptor 3D Forward FFT ONCE (XY -> Z) into SC_A
    uint32_t cols_y = (params->ny <= 64u && params->nx >= 16u) ? 16u : 8u;
    uint32_t cols_z = (params->nz <= 64u && params->nx >= 16u) ? 16u : 8u;
    size_t sm_y_bytes = ((size_t)cols_y * (params->ny + 1u) * 8u + 15u) & ~15u;
    size_t sm_z_bytes = ((size_t)cols_z * (params->nz + 1u) * 8u + 15u) & ~15u;
    dp.dir = 0u;
    if (use_xy64) {
        [enc setComputePipelineState:c->pso[K_FFT_XY_FWD_64]];
        [enc setBuffer:rg_b offset:rec_grid.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc setThreadgroupMemoryLength:32768u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(params->nz, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso[K_FFT_X]];
        [enc setBuffer:rg_b offset:rec_grid.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_FFT_Y]];
        [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBytes:&dp length:sizeof(dp) atIndex:2];
        [enc setThreadgroupMemoryLength:sm_y_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(params->nx / cols_y, params->nz, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
    }

    [enc setComputePipelineState:c->pso[K_FFT_Z_FWD]];
    [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:0];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
    [enc setBytes:&dp length:sizeof(dp) atIndex:2];
    [enc setThreadgroupMemoryLength:sm_z_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(params->nx / cols_z, params->ny, 1u)
        threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

    // Process orientations in chunks inside the SAME command buffer
    for (uint32_t b0 = 0u; b0 < params->n_orientations; b0 += chunk_b) {
        uint32_t bc = params->n_orientations - b0;
        if (bc > chunk_b) bc = chunk_b;
        dp.b_start = b0;
        dp.b_count = bc;

        enc_zero_u32(enc, c, sc->_priv[SC_B], 0u, (uint32_t)(bc * n_vox * 2u));

        [enc setComputePipelineState:c->pso[K_DOCK_VOXELIZE]];
        [enc setBuffer:lp_b offset:lig_pos.off atIndex:0];
        [enc setBuffer:lv_b offset:lig_vals.off atIndex:1];
        [enc setBuffer:rt_b offset:rotations.off atIndex:2];
        [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:3];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
        [enc setBytes:&dp length:sizeof(dp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(params->n_lig_atoms, MOL_TG),
                                              bc, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

        // Forward XY -> FUSED (Forward Z + conj(R_hat)*L_hat + Inv Z) -> Inv YX + Top-K
        dp.dir = 0u;
        if (use_xy64) {
            [enc setComputePipelineState:c->pso[K_FFT_XY_FWD_64]];
            [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:1];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
            [enc setBytes:&dp length:sizeof(dp) atIndex:3];
            [enc setThreadgroupMemoryLength:32768u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(params->nz, bc, 1u)
                threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
        } else {
            [enc setComputePipelineState:c->pso[K_FFT_X]];
            [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:1];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
            [enc setBytes:&dp length:sizeof(dp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_groups, bc, 1u)
                threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_FFT_Y]];
            [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:0];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
            [enc setBytes:&dp length:sizeof(dp) atIndex:2];
            [enc setThreadgroupMemoryLength:sm_y_bytes atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(params->nx / cols_y, params->nz, bc)
                threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
        }

        [enc setComputePipelineState:c->pso[K_FFT_Z_MUL_IZ]];
        [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc setThreadgroupMemoryLength:sm_z_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(params->nx / cols_z, params->ny, bc)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

        if (use_xy64) {
            [enc setComputePipelineState:c->pso[K_FFT_XY_INV_TOPK_64]];
            [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:0];
            [enc setBuffer:(co_b != nil ? co_b : sc->_priv[SC_DUMMY])
                    offset:(co_b != nil ? corr_out.off : 0u)
                   atIndex:1];
            [enc setBuffer:sc->_priv[SC_C] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[SC_D] offset:0 atIndex:3];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc setThreadgroupMemoryLength:32768u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(params->nz, bc, 1u)
                threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
        } else {
            dp.dir = 1u;
            [enc setComputePipelineState:c->pso[K_FFT_Y]];
            [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:0];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
            [enc setBytes:&dp length:sizeof(dp) atIndex:2];
            [enc setThreadgroupMemoryLength:sm_y_bytes atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(params->nx / cols_y, params->nz, bc)
                threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_FFT_X_INV_TOPK]];
            [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:0];
            [enc setBuffer:(co_b != nil ? co_b : sc->_priv[SC_DUMMY])
                    offset:(co_b != nil ? corr_out.off : 0u)
                   atIndex:1];
            [enc setBuffer:sc->_priv[SC_C] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[SC_D] offset:0 atIndex:3];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_blocks, bc, 1u)
                threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
        }

        [enc setComputePipelineState:c->pso[K_DOCK_TOPK_MERGE]];
        [enc setBuffer:sc->_priv[SC_C] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_D] offset:0 atIndex:1];
        [enc setBuffer:tp_b offset:top_poses_out.off atIndex:2];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
        [enc setBytes:&dp length:sizeof(dp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(bc, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
    }

    if (want_summary || sum_b != nil) {
        uint32_t has_sum = sum_b != nil ? 1u : 0u;
        [enc setComputePipelineState:c->pso[K_DOCK_SUMMARY]];
        [enc setBuffer:tp_b offset:top_poses_out.off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(has_sum ? sum_b : sc->_priv[SC_DUMMY])
                offset:(has_sum ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc setBytes:&has_sum length:sizeof(has_sum) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_mol_fft_dock_f32_encode(
    bm_gpu_mol *ctx, void *cb, bm_mol_buf rec_grid, bm_mol_buf lig_pos,
    bm_mol_buf lig_vals, bm_mol_buf rotations, bm_mol_buf top_poses_out,
    bm_mol_buf corr_out, bm_mol_buf summary,
    const bm_mol_fft_dock_params *params)
{
    @autoreleasepool {
        return encode_fft_dock_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, rec_grid, lig_pos, lig_vals,
            rotations, top_poses_out, corr_out, summary, params, 0, NULL);
    }
}

// 5. Batched Horn Quaternion Kabsch SO(3) & RMSD _encode
static bm_status encode_kabsch_internal(
    bm_gpu_mol *ctx, id<MTLCommandBuffer> cb, bm_mol_buf mobile, bm_mol_buf ref,
    bm_mol_buf weights, bm_mol_buf rot_out, bm_mol_buf trans_out,
    bm_mol_buf rmsd_out, bm_mol_buf aligned_out, bm_mol_buf summary,
    const bm_mol_kabsch_params *params, uint32_t b_start, uint32_t b_count,
    int want_summary, BmMolScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_mol_kabsch_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> mob_b = (__bridge id<MTLBuffer>)mobile.buf;
    id<MTLBuffer> ref_b = (__bridge id<MTLBuffer>)ref.buf;
    id<MTLBuffer> w_b = (__bridge id<MTLBuffer>)weights.buf;
    id<MTLBuffer> rot_b = (__bridge id<MTLBuffer>)rot_out.buf;
    id<MTLBuffer> tr_b = (__bridge id<MTLBuffer>)trans_out.buf;
    id<MTLBuffer> rm_b = (__bridge id<MTLBuffer>)rmsd_out.buf;
    id<MTLBuffer> al_b = (__bridge id<MTLBuffer>)aligned_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t B = params->batch, N = params->n_atoms;
    const size_t mob_len = B * N * 16u;
    const size_t ref_len = N * 16u;
    const size_t w_len = N * 4u;
    const size_t rot_len = B * 36u;
    const size_t tr_len = B * 16u;
    const size_t rm_len = B * 4u;
    if (!check_range(mob_b, mobile.off, mob_len) ||
        !check_range(ref_b, ref.off, ref_len) ||
        !check_range(rot_b, rot_out.off, rot_len) ||
        !check_range(tr_b, trans_out.off, tr_len) ||
        !check_range(rm_b, rmsd_out.off, rm_len)) {
        return BM_ERR_ARG;
    }
    if (w_b != nil && !check_range(w_b, weights.off, w_len)) return BM_ERR_ARG;
    if (al_b != nil && !check_range(al_b, aligned_out.off, mob_len)) {
        return BM_ERR_ARG;
    }
    if (sum_b != nil && !check_range(sum_b, summary.off, MOL_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    mol_mtl_range outs[5] = {
        {rot_b, rot_out.off, rot_len},
        {tr_b, trans_out.off, tr_len},
        {rm_b, rmsd_out.off, rm_len},
        {al_b, aligned_out.off, al_b != nil ? mob_len : 0u},
        {sum_b, summary.off, sum_b != nil ? MOL_SUM_BYTES : 0u},
    };
    mol_mtl_range ins[3] = {
        {mob_b, mobile.off, mob_len},
        {ref_b, ref.off, ref_len},
        {w_b, weights.off, w_b != nil ? w_len : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

    const mol_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, MOL_TG) ||
        !pso_fits(c, K_KABSCH_REF, MOL_TG) ||
        !pso_fits(c, K_KABSCH_FRAMES, MOL_TG) ||
        !pso_fits(c, K_KABSCH_SUMMARY, MOL_TG)) {
        return BM_ERR_METAL;
    }

    mol_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_A] = ref_len; // ref_c
    need.priv[SC_B] = 64u;     // MolKabschRefG
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;

    BmMolScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    MolKabschP kp = {params->n_atoms,       b_start,
                     b_count,               w_b != nil ? 1u : 0u,
                     al_b != nil ? 1u : 0u, 1u,
                     0u,                    0u};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);

    [enc setComputePipelineState:c->pso[K_KABSCH_REF]];
    [enc setBuffer:ref_b offset:ref.off atIndex:0];
    [enc setBuffer:(w_b != nil ? w_b : sc->_priv[SC_DUMMY])
            offset:(w_b != nil ? weights.off : 0u)
           atIndex:1];
    [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:3];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
    [enc setBytes:&kp length:sizeof(kp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

    if (b_count > 0u) {
        [enc setComputePipelineState:c->pso[K_KABSCH_FRAMES]];
        [enc setBuffer:mob_b offset:mobile.off atIndex:0];
        [enc setBuffer:ref_b offset:ref.off atIndex:1];
        [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:3];
        [enc setBuffer:rot_b offset:rot_out.off atIndex:4];
        [enc setBuffer:tr_b offset:trans_out.off atIndex:5];
        [enc setBuffer:rm_b offset:rmsd_out.off atIndex:6];
        [enc setBuffer:(al_b != nil ? al_b : sc->_priv[SC_DUMMY])
                offset:(al_b != nil ? aligned_out.off : 0u)
               atIndex:7];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:8];
        [enc setBytes:&kp length:sizeof(kp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
    }

    if (want_summary || sum_b != nil) {
        uint32_t has_sum = sum_b != nil ? 1u : 0u;
        [enc setComputePipelineState:c->pso[K_KABSCH_SUMMARY]];
        [enc setBuffer:rm_b offset:rmsd_out.off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(has_sum ? sum_b : sc->_priv[SC_DUMMY])
                offset:(has_sum ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:&kp length:sizeof(kp) atIndex:3];
        [enc setBytes:&has_sum length:sizeof(has_sum) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_mol_kabsch_rmsd_f32_encode(
    bm_gpu_mol *ctx, void *cb, bm_mol_buf mobile, bm_mol_buf ref,
    bm_mol_buf weights, bm_mol_buf rot_out, bm_mol_buf trans_out,
    bm_mol_buf rmsd_out, bm_mol_buf aligned_out, bm_mol_buf summary,
    const bm_mol_kabsch_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_kabsch_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, mobile, ref, weights,
            rot_out, trans_out, rmsd_out, aligned_out, summary, params, 0u,
            params->batch, 0, NULL);
    }
}

// 6. Batched Contact Maps, Distance Matrix, Q(b) & RDF g(r) _encode
static bm_status encode_contact_internal(
    bm_gpu_mol *ctx, id<MTLCommandBuffer> cb, bm_mol_buf coords,
    bm_mol_buf native_mask, bm_mol_buf dist_out, bm_mol_buf contact_out,
    bm_mol_buf q_out, bm_mol_buf rdf_counts_out, bm_mol_buf rdf_gr_out,
    bm_mol_buf summary, const bm_mol_contact_params *params, uint32_t b_start,
    uint32_t b_count, int hetero_rdf, int want_summary, BmMolScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_mol_contact_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> cr_b = (__bridge id<MTLBuffer>)coords.buf;
    id<MTLBuffer> nm_b = (__bridge id<MTLBuffer>)native_mask.buf;
    id<MTLBuffer> d_b = (__bridge id<MTLBuffer>)dist_out.buf;
    id<MTLBuffer> c_b = (__bridge id<MTLBuffer>)contact_out.buf;
    id<MTLBuffer> q_b = (__bridge id<MTLBuffer>)q_out.buf;
    id<MTLBuffer> rc_b = (__bridge id<MTLBuffer>)rdf_counts_out.buf;
    id<MTLBuffer> rg_b = (__bridge id<MTLBuffer>)rdf_gr_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    if (d_b == nil && c_b == nil && q_b == nil && rc_b == nil && rg_b == nil) {
        return BM_ERR_ARG;
    }
    if ((rc_b != nil || rg_b != nil) && params->n_bins == 0u) return BM_ERR_ARG;

    const size_t B = params->batch, N = params->n_atoms;
    const size_t cr_len = B * N * 16u;
    const size_t nm_len = N * N * 4u;
    const size_t mat_len = B * N * N * 4u;
    const size_t q_len = B * 4u;
    const size_t bin_len = (size_t)params->n_bins * 4u;

    if (!check_range(cr_b, coords.off, cr_len)) return BM_ERR_ARG;
    if (nm_b != nil && !check_range(nm_b, native_mask.off, nm_len)) {
        return BM_ERR_ARG;
    }
    if (d_b != nil && !check_range(d_b, dist_out.off, mat_len)) {
        return BM_ERR_ARG;
    }
    if (c_b != nil && !check_range(c_b, contact_out.off, mat_len)) {
        return BM_ERR_ARG;
    }
    if (q_b != nil && !check_range(q_b, q_out.off, q_len)) return BM_ERR_ARG;
    if (rc_b != nil && !check_range(rc_b, rdf_counts_out.off, bin_len)) {
        return BM_ERR_ARG;
    }
    if (rg_b != nil && !check_range(rg_b, rdf_gr_out.off, bin_len)) {
        return BM_ERR_ARG;
    }
    if (sum_b != nil && !check_range(sum_b, summary.off, MOL_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    mol_mtl_range outs[6] = {
        {d_b, dist_out.off, d_b != nil ? mat_len : 0u},
        {c_b, contact_out.off, c_b != nil ? mat_len : 0u},
        {q_b, q_out.off, q_b != nil ? q_len : 0u},
        {rc_b, rdf_counts_out.off, rc_b != nil ? bin_len : 0u},
        {rg_b, rdf_gr_out.off, rg_b != nil ? bin_len : 0u},
        {sum_b, summary.off, sum_b != nil ? MOL_SUM_BYTES : 0u},
    };
    mol_mtl_range ins[2] = {
        {cr_b, coords.off, cr_len},
        {nm_b, native_mask.off, nm_b != nil ? nm_len : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 2u)) return BM_ERR_ARG;

    const mol_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, MOL_TG) ||
        !pso_fits(c, K_CONTACT_VALIDATE, MOL_TG) ||
        !pso_fits(c, K_CONTACT_EVAL, MOL_TG) ||
        !pso_fits(c, K_CONTACT_FINALIZE, MOL_TG)) {
        return BM_ERR_METAL;
    }

    mol_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_A] = q_len;                    // q_accum
    need.priv[SC_B] = 64u;                      // native_denom
    need.priv[SC_C] = bin_len > 0u ? bin_len : 64u; // temp rdf_counts
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;
    if (hetero_rdf && bin_len > 0u) need.sh[SH_AUX0] = bin_len;

    BmMolScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLBuffer> rdf_target = nil;
    size_t rdf_target_off = 0u;
    if (hetero_rdf && params->n_bins > 0u && (rc_b != nil || rg_b != nil)) {
        rdf_target = sc->_sh[SH_AUX0];
        rdf_target_off = 0u;
    } else if (rc_b != nil) {
        rdf_target = rc_b;
        rdf_target_off = rdf_counts_out.off;
    } else {
        rdf_target = sc->_priv[SC_C];
        rdf_target_off = 0u;
    }

    MolContactP cp = {params->n_atoms,
                      b_start,
                      b_count,
                      params->batch,
                      params->r0,
                      params->beta,
                      params->rdf_r_max,
                      params->n_bins,
                      params->box_x,
                      params->box_y,
                      params->box_z,
                      nm_b != nil ? 1u : 0u,
                      d_b != nil ? 1u : 0u,
                      c_b != nil ? 1u : 0u,
                      q_b != nil ? 1u : 0u,
                      (rc_b != nil || hetero_rdf) ? 1u : 0u,
                      (rg_b != nil && !hetero_rdf) ? 1u : 0u,
                      0u,
                      0u,
                      0u};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);
    enc_zero_u32(enc, c, sc->_priv[SC_B], 0u, 4u);
    enc_zero_u32(enc, c, sc->_priv[SC_A], 0u, params->batch);
    if (params->n_bins > 0u && (rc_b != nil || rg_b != nil)) {
        enc_zero_u32(enc, c, rdf_target, rdf_target_off, params->n_bins);
    }

    uint32_t vn = b_count * params->n_atoms;
    if (nm_b != nil && params->n_atoms * params->n_atoms > vn) {
        vn = params->n_atoms * params->n_atoms;
    }
    [enc setComputePipelineState:c->pso[K_CONTACT_VALIDATE]];
    [enc setBuffer:cr_b offset:coords.off atIndex:0];
    [enc setBuffer:(nm_b != nil ? nm_b : sc->_priv[SC_DUMMY])
            offset:(nm_b != nil ? native_mask.off : 0u)
           atIndex:1];
    [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:2];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(vn, MOL_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

    if (b_count > 0u) {
        uint32_t nt = div_up(params->n_atoms, 32u);
        [enc setComputePipelineState:c->pso[K_CONTACT_EVAL]];
        [enc setBuffer:cr_b offset:coords.off atIndex:0];
        [enc setBuffer:(nm_b != nil ? nm_b : sc->_priv[SC_DUMMY])
                offset:(nm_b != nil ? native_mask.off : 0u)
               atIndex:1];
        [enc setBuffer:(d_b != nil ? d_b : sc->_priv[SC_DUMMY])
                offset:(d_b != nil ? dist_out.off : 0u)
               atIndex:2];
        [enc setBuffer:(c_b != nil ? c_b : sc->_priv[SC_DUMMY])
                offset:(c_b != nil ? contact_out.off : 0u)
               atIndex:3];
        [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:4];
        [enc setBuffer:rdf_target offset:rdf_target_off atIndex:5];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:6];
        [enc setBytes:&cp length:sizeof(cp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(nt, nt, b_count)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    }

    if (q_b != nil || (rg_b != nil && !hetero_rdf) || want_summary ||
        sum_b != nil) {
        uint32_t has_sum = sum_b != nil ? 1u : 0u;
        [enc setComputePipelineState:c->pso[K_CONTACT_FINALIZE]];
        [enc setBuffer:sc->_priv[SC_A] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_B] offset:0 atIndex:1];
        [enc setBuffer:(q_b != nil ? q_b : sc->_priv[SC_DUMMY])
                offset:(q_b != nil ? q_out.off : 0u)
               atIndex:2];
        [enc setBuffer:rdf_target offset:rdf_target_off atIndex:3];
        [enc setBuffer:((rg_b != nil && !hetero_rdf) ? rg_b : sc->_priv[SC_DUMMY])
                offset:((rg_b != nil && !hetero_rdf) ? rdf_gr_out.off : 0u)
               atIndex:4];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
        [enc setBuffer:(has_sum ? sum_b : sc->_priv[SC_DUMMY])
                offset:(has_sum ? summary.off : 0u)
               atIndex:6];
        [enc setBytes:&cp length:sizeof(cp) atIndex:7];
        [enc setBytes:&has_sum length:sizeof(has_sum) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_mol_contact_map_f32_encode(
    bm_gpu_mol *ctx, void *cb, bm_mol_buf coords, bm_mol_buf native_mask,
    bm_mol_buf dist_out, bm_mol_buf contact_out, bm_mol_buf q_out,
    bm_mol_buf rdf_counts_out, bm_mol_buf rdf_gr_out, bm_mol_buf summary,
    const bm_mol_contact_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_contact_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, coords, native_mask,
            dist_out, contact_out, q_out, rdf_counts_out, rdf_gr_out, summary,
            params, 0u, params->batch, 0, 0, NULL);
    }
}

// ---------------------------------------------------------------------------
// Synchronous GPU / CPU / AUTO / HETERO Entry Points
// ---------------------------------------------------------------------------

// 1. Synchronous SASA
bm_status bm_gpu_mol_sasa_f32(bm_gpu_mol *ctx, bm_mol_buf pos_rad,
                              bm_mol_buf gamma, bm_mol_buf area_out,
                              bm_mol_buf exposed_out, double *total_area_out,
                              double *total_energy_out,
                              const bm_mol_sasa_params *params,
                              bm_mol_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mol_sasa_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_mol_buf active[4] = {pos_rad, gamma, area_out, exposed_out};
        int has_priv = any_private_bufs(active, 4u);
        if ((ctx->mode == BM_MOL_CPU || ctx->mode == BM_MOL_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t n = params->n;
        if (!check_range((__bridge id<MTLBuffer>)pos_rad.buf, pos_rad.off,
                         (size_t)n * 16u) ||
            !check_range((__bridge id<MTLBuffer>)area_out.buf, area_out.off,
                         (size_t)n * 4u)) {
            return BM_ERR_ARG;
        }
        if (gamma.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)gamma.buf, gamma.off,
                         (size_t)n * 4u)) {
            return BM_ERR_ARG;
        }
        if (exposed_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)exposed_out.buf,
                         exposed_out.off, (size_t)n * 4u)) {
            return BM_ERR_ARG;
        }

        bm_mol_mode eff = ctx->mode;
        if (eff == BM_MOL_AUTO) {
            if (has_priv) eff = BM_MOL_GPU;
            else if (n >= 8192u) eff = BM_MOL_HETERO;
            else if (n >= 1024u) eff = BM_MOL_GPU;
            else eff = BM_MOL_CPU;
        }

        if (eff == BM_MOL_CPU) {
            return bm_cpu_mol_sasa_f32(
                (const float *)shared_ptr(pos_rad),
                (const float *)shared_ptr(gamma),
                (float *)shared_ptr(area_out),
                (uint32_t *)shared_ptr(exposed_out), total_area_out,
                total_energy_out, params, info);
        }

        uint64_t key = mol_shape_key(
            MOP_SASA, n, params->n_sphere_pts,
            (gamma.buf != NULL ? 1ull : 0ull) |
                (exposed_out.buf != NULL ? 2ull : 0ull),
            0ull);
        int want_sum = (info != NULL || total_area_out != NULL ||
                        total_energy_out != NULL);

        if (eff == BM_MOL_HETERO) {
            int is_probe = 0;
            double frac =
                hetero_choose_frac(ctx, MOP_SASA, key, 0.80, &is_probe);
            // area_out and exposed_out are 4B/atom => step = 32 atoms = 128B!
            uint32_t split = choose_aligned_split(n, frac, 32ull);

            if (frac <= 0.0 && ctx->split_override <= 0.0f) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_mol_sasa_f32(
                    (const float *)shared_ptr(pos_rad),
                    (const float *)shared_ptr(gamma),
                    (float *)shared_ptr(area_out),
                    (uint32_t *)shared_ptr(exposed_out), total_area_out,
                    total_energy_out, params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record(ctx, MOP_SASA, key, 0u, n, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.80);
                }
                return st;
            }

            if (split > 0u && split < n) {
                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) return BM_ERR_METAL;
                BmMolScratch *sc = nil;
                bm_mol_buf no_sum = {NULL, 0u};
                st = encode_sasa_internal(ctx, cb, pos_rad, gamma, area_out,
                                          exposed_out, no_sum, params, 0u,
                                          split, want_sum, &sc);
                if (st != BM_OK) return st;
                uint64_t tg0 = bm_cpu_now_ns();
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                double c_area = 0.0, c_eng = 0.0, c_ssq = 0.0, c_pk = 0.0;
                bm_status cst = bm_mol_cpu_sasa_range(
                    (const float *)shared_ptr(pos_rad),
                    (const float *)shared_ptr(gamma),
                    (float *)shared_ptr(area_out),
                    (uint32_t *)shared_ptr(exposed_out), params, split, n,
                    &c_area, &c_eng, &c_ssq, &c_pk);
                uint64_t tc1 = bm_cpu_now_ns();

                int gpu_early = (sc.doneEvent.signaledValue >= sc.doneSig);
                int want_ts = (info != NULL || is_probe != 0);
                double gpu_ns = 0.0;
                bm_status wst = wait_cb_sc(cb, sc, want_ts, &gpu_ns);
                uint64_t tg1 = bm_cpu_now_ns();
                MolStatHost stat =
                    *(const MolStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];
                if (wst != BM_OK) return wst;
                bm_status mst = merge_err(flags_to_status(stat.status_flags), cst);
                if (mst != BM_OK) return mst;

                double c_dur = (double)(tc1 - tc0);
                double g_dur = (want_ts && gpu_ns > 0.0)
                                   ? (gpu_ns + 40000.0)
                                   : (gpu_early ? (0.72 * c_dur)
                                                : (double)(tg1 - tg0));
                hetero_record(ctx, MOP_SASA, key, split, n - split, g_dur,
                              c_dur, (double)(tg1 - tw0), 0.80);

                double tot_a = (double)stat.total + c_area;
                double tot_e = (double)stat.aux + c_eng;
                if (total_area_out != NULL) *total_area_out = tot_a;
                if (total_energy_out != NULL) *total_energy_out = tot_e;
                if (info != NULL) {
                    double g_ssq = (double)stat.ssq.sc * (double)stat.ssq.sc *
                                   (double)stat.ssq.ss;
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = n - split;
                    info->total_value = tot_a;
                    info->aux_value = tot_e;
                    info->output_rms = sqrt((g_ssq + c_ssq) / (double)n);
                    info->output_peak =
                        (double)stat.peak > c_pk ? (double)stat.peak : c_pk;
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        // Pure GPU path
        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmMolScratch *sc = nil;
        bm_mol_buf no_sum = {NULL, 0u};
        st = encode_sasa_internal(ctx, cb, pos_rad, gamma, area_out,
                                  exposed_out, no_sum, params, 0u, n, want_sum,
                                  &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        MolStatHost stat = *(const MolStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (eff == BM_MOL_HETERO) {
            hetero_record(ctx, MOP_SASA, key, n, 0u, (double)(tw1 - tw0), 0.0,
                          (double)(tw1 - tw0), 0.80);
        }
        if (total_area_out != NULL) *total_area_out = (double)stat.total;
        if (total_energy_out != NULL) *total_energy_out = (double)stat.aux;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = n;
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_rms =
                (double)stat.ssq.sc * sqrt((double)stat.ssq.ss / (double)n);
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 2. Synchronous OBC-II GBSA (with concurrent 3-pass HETERO split!)
static bm_status gbsa_hetero_run(bm_gpu_mol *ctx, bm_mol_buf pos_rad,
                                 bm_mol_buf charges, bm_mol_buf scales,
                                 bm_mol_buf born_rad_out, bm_mol_buf force_out,
                                 double *energy_out,
                                 const bm_mol_gbsa_params *params,
                                 uint32_t split, int is_probe, uint64_t key,
                                 bm_mol_info *info)
{
    const uint32_t n = params->n;
    const size_t f4_len = (size_t)n * 16u;
    const size_t f1_len = (size_t)n * 4u;
    const mol_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, MOL_TG) ||
        !pso_fits(c, K_GBSA_VALIDATE, MOL_TG) ||
        !pso_fits(c, K_GBSA_PASS1, 128u) || !pso_fits(c, K_GBSA_PASS2, 128u) ||
        !pso_fits(c, K_GBSA_PASS3, 128u) ||
        !pso_fits(c, K_GBSA_RED_P1, MOL_TG) ||
        !pso_fits(c, K_GBSA_RED_P2, MOL_TG)) {
        return BM_ERR_METAL;
    }

    mol_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_A] = f4_len;     // geom
    need.priv[SC_B] = f4_len;     // aux
    need.priv[SC_E] = f1_len;     // e_atom
    need.priv[SC_F] = 256u * 16u; // red blocks
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;
    need.sh[SH_AUX0] = f1_len; // shared dR_dI
    need.sh[SH_AUX1] = f1_len; // shared B_arr

    BmMolScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLBuffer> pr_b = (__bridge id<MTLBuffer>)pos_rad.buf;
    id<MTLBuffer> q_b = (__bridge id<MTLBuffer>)charges.buf;
    id<MTLBuffer> sc_b = (__bridge id<MTLBuffer>)scales.buf;
    id<MTLBuffer> br_b = (__bridge id<MTLBuffer>)born_rad_out.buf;
    id<MTLBuffer> fo_b = (__bridge id<MTLBuffer>)force_out.buf;
    float *dr_ptr = (float *)sc->_sh[SH_AUX0].contents;
    float *b_ptr = (float *)sc->_sh[SH_AUX1].contents;

    float tau = (float)((double)params->coulomb_const *
                        (1.0 / (double)params->eps_in -
                         1.0 / (double)params->eps_out));
    uint32_t rblk = div_up(split, MOL_TG);
    if (rblk > 256u) rblk = 256u;
    MolGbsaP gp = {n,
                   0u,
                   split,
                   sc_b != nil ? 1u : 0u,
                   fo_b != nil ? 1u : 0u,
                   tau,
                   params->radius_offset,
                   params->obc_alpha,
                   params->obc_beta,
                   params->obc_gamma,
                   rblk,
                   0u};

    uint64_t tw0 = bm_cpu_now_ns();
    double gpu_tot_ns = 0.0, cpu_tot_ns = 0.0;
    int want_ts = (info != NULL || is_probe != 0);

    // --- Pass 1: GPU [0, split) || CPU [split, n) ---
    id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
    if (cb1 == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
    if (enc1 == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    enc_zero_u32(enc1, c, sc->_sh[SH_STAT], 0u, 8u);
    [enc1 setComputePipelineState:c->pso[K_GBSA_VALIDATE]];
    [enc1 setBuffer:pr_b offset:pos_rad.off atIndex:0];
    [enc1 setBuffer:q_b offset:charges.off atIndex:1];
    [enc1 setBuffer:(sc_b != nil ? sc_b : sc->_priv[SC_DUMMY])
             offset:(sc_b != nil ? scales.off : 0u)
            atIndex:2];
    [enc1 setBuffer:sc->_priv[SC_A] offset:0 atIndex:3];
    [enc1 setBuffer:sc->_priv[SC_B] offset:0 atIndex:4];
    [enc1 setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
    [enc1 setBytes:&gp length:sizeof(gp) atIndex:6];
    [enc1 dispatchThreadgroups:MTLSizeMake(div_up(n, MOL_TG), 1u, 1u)
         threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];

    [enc1 setComputePipelineState:c->pso[K_GBSA_PASS1]];
    [enc1 setBuffer:sc->_priv[SC_A] offset:0 atIndex:0];
    [enc1 setBuffer:sc->_priv[SC_B] offset:0 atIndex:1];
    [enc1 setBuffer:br_b offset:born_rad_out.off atIndex:2];
    [enc1 setBuffer:sc->_sh[SH_AUX0] offset:0 atIndex:3];
    [enc1 setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
    [enc1 setBytes:&gp length:sizeof(gp) atIndex:5];
    [enc1 dispatchThreadgroups:MTLSizeMake(div_up(split, 128u), 1u, 1u)
         threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    [enc1 endEncoding];
    uint64_t sig1 = sc.doneSig + 1ull;
    sc.doneSig = sig1;
    [cb1 encodeSignalEvent:sc.doneEvent value:sig1];
    uint64_t tg0 = bm_cpu_now_ns();
    [cb1 commit];

    uint64_t tc0 = bm_cpu_now_ns();
    bm_status cst1 = bm_mol_cpu_gbsa_pass1_range(
        (const float *)shared_ptr(pos_rad), (const float *)shared_ptr(charges),
        (const float *)shared_ptr(scales), (float *)shared_ptr(born_rad_out),
        dr_ptr, params, split, n);
    uint64_t tc1 = bm_cpu_now_ns();
    cpu_tot_ns += (double)(tc1 - tc0);
    double g1_ns = 0.0;
    bm_status wst1 = wait_cb_sc(cb1, sc, want_ts, &g1_ns);
    uint64_t tg1 = bm_cpu_now_ns();
    gpu_tot_ns += (want_ts && g1_ns > 0.0) ? g1_ns : (double)(tg1 - tg0);
    if (wst1 != BM_OK) {
        [ctx->pool recycle:sc];
        return wst1;
    }
    MolStatHost st1 = *(const MolStatHost *)sc->_sh[SH_STAT].contents;
    bm_status mst1 = merge_err(flags_to_status(st1.status_flags), cst1);
    if (mst1 != BM_OK) {
        [ctx->pool recycle:sc];
        return mst1;
    }

    // --- Pass 2: GPU [0, split) || CPU [split, n) ---
    id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
    if (cb2 == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
    if (enc2 == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    [enc2 setComputePipelineState:c->pso[K_GBSA_PASS2]];
    [enc2 setBuffer:sc->_priv[SC_A] offset:0 atIndex:0];
    [enc2 setBuffer:sc->_priv[SC_B] offset:0 atIndex:1];
    [enc2 setBuffer:br_b offset:born_rad_out.off atIndex:2];
    [enc2 setBuffer:sc->_sh[SH_AUX0] offset:0 atIndex:3];
    [enc2 setBuffer:(fo_b != nil ? fo_b : sc->_priv[SC_DUMMY])
             offset:(fo_b != nil ? force_out.off : 0u)
            atIndex:4];
    [enc2 setBuffer:sc->_sh[SH_AUX1] offset:0 atIndex:5];
    [enc2 setBuffer:sc->_priv[SC_E] offset:0 atIndex:6];
    [enc2 setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
    [enc2 setBytes:&gp length:sizeof(gp) atIndex:8];
    [enc2 dispatchThreadgroups:MTLSizeMake(div_up(split, 128u), 1u, 1u)
         threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    if (fo_b == nil && (info != NULL || energy_out != NULL)) {
        uint32_t no_s = 0u;
        [enc2 setComputePipelineState:c->pso[K_GBSA_RED_P1]];
        [enc2 setBuffer:sc->_priv[SC_E] offset:0 atIndex:0];
        [enc2 setBuffer:sc->_priv[SC_DUMMY] offset:0 atIndex:1];
        [enc2 setBuffer:br_b offset:born_rad_out.off atIndex:2];
        [enc2 setBuffer:sc->_priv[SC_F] offset:0 atIndex:3];
        [enc2 setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
        [enc2 setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc2 dispatchThreadgroups:MTLSizeMake(rblk, 1u, 1u)
             threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
        [enc2 setComputePipelineState:c->pso[K_GBSA_RED_P2]];
        [enc2 setBuffer:sc->_priv[SC_F] offset:0 atIndex:0];
        [enc2 setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc2 setBuffer:sc->_priv[SC_DUMMY] offset:0 atIndex:2];
        [enc2 setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc2 setBytes:&no_s length:sizeof(no_s) atIndex:4];
        [enc2 dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
             threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
    }
    [enc2 endEncoding];
    uint64_t sig2 = sc.doneSig + 1ull;
    sc.doneSig = sig2;
    [cb2 encodeSignalEvent:sc.doneEvent value:sig2];
    tg0 = bm_cpu_now_ns();
    [cb2 commit];

    tc0 = bm_cpu_now_ns();
    double c_energy = 0.0;
    bm_status cst2 = bm_mol_cpu_gbsa_pass2_range(
        (const float *)shared_ptr(pos_rad), (const float *)shared_ptr(charges),
        (const float *)shared_ptr(born_rad_out), dr_ptr,
        (float *)shared_ptr(force_out), b_ptr, params, split, n, &c_energy);
    tc1 = bm_cpu_now_ns();
    cpu_tot_ns += (double)(tc1 - tc0);
    double g2_ns = 0.0;
    bm_status wst2 = wait_cb_sc(cb2, sc, want_ts, &g2_ns);
    tg1 = bm_cpu_now_ns();
    gpu_tot_ns += (want_ts && g2_ns > 0.0) ? g2_ns : (double)(tg1 - tg0);
    if (wst2 != BM_OK) {
        [ctx->pool recycle:sc];
        return wst2;
    }
    MolStatHost st2 = *(const MolStatHost *)sc->_sh[SH_STAT].contents;
    bm_status mst2 = merge_err(flags_to_status(st2.status_flags), cst2);
    if (mst2 != BM_OK) {
        [ctx->pool recycle:sc];
        return mst2;
    }

    // --- Pass 3 (when force_out != NULL): GPU [0, split) || CPU [split, n) ---
    double c_ssq = 0.0, c_pk = 0.0;
    MolStatHost stf = st2;
    if (fo_b != nil) {
        id<MTLCommandBuffer> cb3 = [ctx->queue commandBuffer];
        if (cb3 == nil) {
            [ctx->pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc3 = [cb3 computeCommandEncoder];
        if (enc3 == nil) {
            [ctx->pool recycle:sc];
            return BM_ERR_METAL;
        }
        [enc3 setComputePipelineState:c->pso[K_GBSA_PASS3]];
        [enc3 setBuffer:sc->_priv[SC_A] offset:0 atIndex:0];
        [enc3 setBuffer:sc->_priv[SC_B] offset:0 atIndex:1];
        [enc3 setBuffer:sc->_sh[SH_AUX1] offset:0 atIndex:2];
        [enc3 setBuffer:fo_b offset:force_out.off atIndex:3];
        [enc3 setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
        [enc3 setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc3 dispatchThreadgroups:MTLSizeMake(div_up(split, 128u), 1u, 1u)
             threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        if (info != NULL || energy_out != NULL) {
            uint32_t no_s = 0u;
            [enc3 setComputePipelineState:c->pso[K_GBSA_RED_P1]];
            [enc3 setBuffer:sc->_priv[SC_E] offset:0 atIndex:0];
            [enc3 setBuffer:fo_b offset:force_out.off atIndex:1];
            [enc3 setBuffer:br_b offset:born_rad_out.off atIndex:2];
            [enc3 setBuffer:sc->_priv[SC_F] offset:0 atIndex:3];
            [enc3 setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
            [enc3 setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc3 dispatchThreadgroups:MTLSizeMake(rblk, 1u, 1u)
                 threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
            [enc3 setComputePipelineState:c->pso[K_GBSA_RED_P2]];
            [enc3 setBuffer:sc->_priv[SC_F] offset:0 atIndex:0];
            [enc3 setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
            [enc3 setBuffer:sc->_priv[SC_DUMMY] offset:0 atIndex:2];
            [enc3 setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc3 setBytes:&no_s length:sizeof(no_s) atIndex:4];
            [enc3 dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                 threadsPerThreadgroup:MTLSizeMake(MOL_TG, 1u, 1u)];
        }
        [enc3 endEncoding];
        uint64_t sig3 = sc.doneSig + 1ull;
        sc.doneSig = sig3;
        [cb3 encodeSignalEvent:sc.doneEvent value:sig3];
        tg0 = bm_cpu_now_ns();
        [cb3 commit];

        tc0 = bm_cpu_now_ns();
        bm_status cst3 = bm_mol_cpu_gbsa_pass3_range(
            (const float *)shared_ptr(pos_rad),
            (const float *)shared_ptr(charges),
            (const float *)shared_ptr(scales), b_ptr,
            (float *)shared_ptr(force_out), params, split, n, &c_ssq, &c_pk);
        tc1 = bm_cpu_now_ns();
        cpu_tot_ns += (double)(tc1 - tc0);
        double g3_ns = 0.0;
        bm_status wst3 = wait_cb_sc(cb3, sc, want_ts, &g3_ns);
        tg1 = bm_cpu_now_ns();
        gpu_tot_ns += (want_ts && g3_ns > 0.0) ? g3_ns : (double)(tg1 - tg0);
        stf = *(const MolStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        if (wst3 != BM_OK) return wst3;
        bm_status mst3 = merge_err(flags_to_status(stf.status_flags), cst3);
        if (mst3 != BM_OK) return mst3;
    } else {
        if (info != NULL) {
            const float *brp = (const float *)shared_ptr(born_rad_out);
            for (uint32_t i = split; i < n; i++) {
                double r = (double)brp[i];
                c_ssq += r * r;
                if (r > c_pk) c_pk = r;
            }
        }
        [ctx->pool recycle:sc];
    }

    uint64_t tw1 = bm_cpu_now_ns();
    hetero_record(ctx, MOP_GBSA, key, split, n - split, gpu_tot_ns + 40000.0,
                  cpu_tot_ns, (double)(tw1 - tw0), 0.85);

    double tot_e = (double)stf.total + c_energy;
    if (energy_out != NULL) *energy_out = tot_e;
    if (info != NULL) {
        double g_ssq =
            (double)stf.ssq.sc * (double)stf.ssq.sc * (double)stf.ssq.ss;
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = n - split;
        info->total_value = tot_e;
        info->output_rms = sqrt((g_ssq + c_ssq) / (double)n);
        info->output_peak = (double)stf.peak > c_pk ? (double)stf.peak : c_pk;
        info->gpu_ns = gpu_tot_ns;
    }
    return BM_OK;
}

bm_status bm_gpu_mol_gbsa_f32(bm_gpu_mol *ctx, bm_mol_buf pos_rad,
                              bm_mol_buf charges, bm_mol_buf scales,
                              bm_mol_buf born_rad_out, bm_mol_buf force_out,
                              double *energy_out,
                              const bm_mol_gbsa_params *params,
                              bm_mol_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mol_gbsa_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_mol_buf active[5] = {pos_rad, charges, scales, born_rad_out,
                                force_out};
        int has_priv = any_private_bufs(active, 5u);
        if ((ctx->mode == BM_MOL_CPU || ctx->mode == BM_MOL_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t n = params->n;
        if (!check_range((__bridge id<MTLBuffer>)pos_rad.buf, pos_rad.off,
                         (size_t)n * 16u) ||
            !check_range((__bridge id<MTLBuffer>)charges.buf, charges.off,
                         (size_t)n * 4u) ||
            !check_range((__bridge id<MTLBuffer>)born_rad_out.buf,
                         born_rad_out.off, (size_t)n * 4u)) {
            return BM_ERR_ARG;
        }
        if (scales.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)scales.buf, scales.off,
                         (size_t)n * 4u)) {
            return BM_ERR_ARG;
        }
        if (force_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)force_out.buf, force_out.off,
                         (size_t)n * 16u)) {
            return BM_ERR_ARG;
        }

        bm_mol_mode eff = ctx->mode;
        if (eff == BM_MOL_AUTO) {
            if (has_priv) eff = BM_MOL_GPU;
            else if (n >= 4096u) eff = BM_MOL_HETERO;
            else if (n >= 512u) eff = BM_MOL_GPU;
            else eff = BM_MOL_CPU;
        }

        if (eff == BM_MOL_CPU) {
            return bm_cpu_mol_gbsa_f32(
                (const float *)shared_ptr(pos_rad),
                (const float *)shared_ptr(charges),
                (const float *)shared_ptr(scales),
                (float *)shared_ptr(born_rad_out),
                (float *)shared_ptr(force_out), energy_out, params, info);
        }

        uint64_t key = mol_shape_key(
            MOP_GBSA, n,
            (scales.buf != NULL ? 1ull : 0ull) |
                (force_out.buf != NULL ? 2ull : 0ull),
            0ull, 0ull);
        int want_sum = (info != NULL || energy_out != NULL);

        if (eff == BM_MOL_HETERO) {
            // Check overlaps before hetero split!
            mol_mtl_range outs[2] = {
                {(__bridge id<MTLBuffer>)born_rad_out.buf, born_rad_out.off,
                 (size_t)n * 4u},
                {(__bridge id<MTLBuffer>)force_out.buf, force_out.off,
                 force_out.buf != NULL ? (size_t)n * 16u : 0u},
            };
            mol_mtl_range ins[3] = {
                {(__bridge id<MTLBuffer>)pos_rad.buf, pos_rad.off,
                 (size_t)n * 16u},
                {(__bridge id<MTLBuffer>)charges.buf, charges.off,
                 (size_t)n * 4u},
                {(__bridge id<MTLBuffer>)scales.buf, scales.off,
                 scales.buf != NULL ? (size_t)n * 4u : 0u},
            };
            if (check_mtl_overlaps(outs, 2u, ins, 3u)) return BM_ERR_ARG;

            int is_probe = 0;
            double frac =
                hetero_choose_frac(ctx, MOP_GBSA, key, 0.85, &is_probe);
            // born_rad_out (4B), dR_dI (4B), B (4B), force_out (16B) => step = 32 (128B!)
            uint32_t split = choose_aligned_split(n, frac, 32ull);

            if (frac <= 0.0 && ctx->split_override <= 0.0f) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_mol_gbsa_f32(
                    (const float *)shared_ptr(pos_rad),
                    (const float *)shared_ptr(charges),
                    (const float *)shared_ptr(scales),
                    (float *)shared_ptr(born_rad_out),
                    (float *)shared_ptr(force_out), energy_out, params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record(ctx, MOP_GBSA, key, 0u, n, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.85);
                }
                return st;
            }
            if (split > 0u && split < n) {
                return gbsa_hetero_run(ctx, pos_rad, charges, scales,
                                       born_rad_out, force_out, energy_out,
                                       params, split, is_probe, key, info);
            }
        }

        // Pure GPU single-CB path
        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmMolScratch *sc = nil;
        bm_mol_buf no_sum = {NULL, 0u};
        st = encode_gbsa_internal(ctx, cb, pos_rad, charges, scales,
                                  born_rad_out, force_out, no_sum, params,
                                  want_sum, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        MolStatHost stat = *(const MolStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (eff == BM_MOL_HETERO) {
            hetero_record(ctx, MOP_GBSA, key, n, 0u, (double)(tw1 - tw0), 0.0,
                          (double)(tw1 - tw0), 0.85);
        }
        if (energy_out != NULL) *energy_out = (double)stat.total;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = n;
            info->total_value = (double)stat.total;
            info->output_rms =
                (double)stat.ssq.sc * sqrt((double)stat.ssq.ss / (double)n);
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 3. Synchronous 3D NPBE / LPBE Multigrid Solver
bm_status bm_gpu_mol_pb_solve_f32(bm_gpu_mol *ctx, bm_mol_buf eps_map,
                                  bm_mol_buf kappa2_map, bm_mol_buf rho,
                                  bm_mol_buf phi_init, bm_mol_buf phi_out,
                                  double *rel_resid_out,
                                  const bm_mol_pb_params *params,
                                  bm_mol_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mol_pb_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_mol_buf active[5] = {eps_map, kappa2_map, rho, phi_init, phi_out};
        int has_priv = any_private_bufs(active, 5u);
        if ((ctx->mode == BM_MOL_CPU || ctx->mode == BM_MOL_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }
        const size_t n_vox = (size_t)params->nx * params->ny * params->nz;
        const size_t vbytes = n_vox * 4u;
        if (!check_range((__bridge id<MTLBuffer>)eps_map.buf, eps_map.off,
                         vbytes) ||
            !check_range((__bridge id<MTLBuffer>)kappa2_map.buf, kappa2_map.off,
                         vbytes) ||
            !check_range((__bridge id<MTLBuffer>)rho.buf, rho.off, vbytes) ||
            !check_range((__bridge id<MTLBuffer>)phi_out.buf, phi_out.off,
                         vbytes)) {
            return BM_ERR_ARG;
        }
        if (phi_init.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)phi_init.buf, phi_init.off,
                         vbytes)) {
            return BM_ERR_ARG;
        }

        bm_mol_mode eff = ctx->mode;
        if (eff == BM_MOL_AUTO) {
            if (has_priv) eff = BM_MOL_GPU;
            else if (n_vox >= 32768u) eff = BM_MOL_GPU;
            else eff = BM_MOL_CPU;
        }
        if (eff == BM_MOL_CPU) {
            return bm_cpu_mol_pb_solve_f32(
                (const float *)shared_ptr(eps_map),
                (const float *)shared_ptr(kappa2_map),
                (const float *)shared_ptr(rho),
                (const float *)shared_ptr(phi_init),
                (float *)shared_ptr(phi_out), rel_resid_out, params, info);
        }

        int want_sum = (info != NULL || rel_resid_out != NULL);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmMolScratch *sc = nil;
        bm_mol_buf no_sum = {NULL, 0u};
        st = encode_pb_internal(ctx, cb, eps_map, kappa2_map, rho, phi_init,
                                phi_out, no_sum, params, want_sum, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        MolStatHost stat = *(const MolStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (rel_resid_out != NULL) *rel_resid_out = (double)stat.aux;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint32_t)n_vox;
            info->iters_used = params->n_vcycles;
            info->converged = params->tol > 0.0f
                                  ? ((double)stat.aux <= (double)params->tol)
                                  : 1u;
            info->total_value = (double)stat.total;
            info->aux_value = (double)stat.aux;
            info->output_rms = (double)stat.ssq.sc *
                               sqrt((double)stat.ssq.ss / (double)n_vox);
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 4. Synchronous 3D FFT Rigid-Body Protein Docking
bm_status bm_gpu_mol_fft_dock_f32(bm_gpu_mol *ctx, bm_mol_buf rec_grid,
                                  bm_mol_buf lig_pos, bm_mol_buf lig_vals,
                                  bm_mol_buf rotations,
                                  bm_mol_buf top_poses_out, bm_mol_buf corr_out,
                                  const bm_mol_fft_dock_params *params,
                                  bm_mol_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mol_fft_dock_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_mol_buf active[6] = {rec_grid,  lig_pos,       lig_vals,
                                rotations, top_poses_out, corr_out};
        int has_priv = any_private_bufs(active, 6u);
        if ((ctx->mode == BM_MOL_CPU || ctx->mode == BM_MOL_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }
        const size_t n_vox = (size_t)params->nx * params->ny * params->nz;
        const size_t B = params->n_orientations;
        if (!check_range((__bridge id<MTLBuffer>)rec_grid.buf, rec_grid.off,
                         n_vox * 8u) ||
            !check_range((__bridge id<MTLBuffer>)lig_pos.buf, lig_pos.off,
                         (size_t)params->n_lig_atoms * 16u) ||
            !check_range((__bridge id<MTLBuffer>)lig_vals.buf, lig_vals.off,
                         (size_t)params->n_lig_atoms * 8u) ||
            !check_range((__bridge id<MTLBuffer>)rotations.buf, rotations.off,
                         B * 36u) ||
            !check_range((__bridge id<MTLBuffer>)top_poses_out.buf,
                         top_poses_out.off, B * params->top_k * 16u)) {
            return BM_ERR_ARG;
        }
        if (corr_out.buf != NULL) {
            uint64_t clen = 0ull;
            if (mul_u64_ovf(B, (uint64_t)n_vox * 4ull, &clen) ||
                clen > (uint64_t)UINT32_MAX) {
                return BM_ERR_RANGE;
            }
            if (!check_range((__bridge id<MTLBuffer>)corr_out.buf, corr_out.off,
                             (size_t)clen)) {
                return BM_ERR_ARG;
            }
        }

        bm_mol_mode eff = ctx->mode;
        if (eff == BM_MOL_AUTO) {
            if (has_priv) eff = BM_MOL_GPU;
            else if (n_vox >= 4096u) eff = BM_MOL_GPU;
            else eff = BM_MOL_CPU;
        }
        if (eff == BM_MOL_CPU) {
            return bm_cpu_mol_fft_dock_f32(
                (const float *)shared_ptr(rec_grid),
                (const float *)shared_ptr(lig_pos),
                (const float *)shared_ptr(lig_vals),
                (const float *)shared_ptr(rotations),
                (bm_mol_dock_pose *)shared_ptr(top_poses_out),
                (float *)shared_ptr(corr_out), params, info);
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmMolScratch *sc = nil;
        bm_mol_buf no_sum = {NULL, 0u};
        st = encode_fft_dock_internal(ctx, cb, rec_grid, lig_pos, lig_vals,
                                      rotations, top_poses_out, corr_out,
                                      no_sum, params, info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        MolStatHost stat = *(const MolStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->n_orientations;
            info->total_value = (double)stat.total;
            info->output_rms =
                (double)stat.ssq.sc *
                sqrt((double)stat.ssq.ss / (double)(B * params->top_k));
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 5. Synchronous Batched Kabsch SO(3) & RMSD
bm_status bm_gpu_mol_kabsch_rmsd_f32(bm_gpu_mol *ctx, bm_mol_buf mobile,
                                     bm_mol_buf ref, bm_mol_buf weights,
                                     bm_mol_buf rot_out, bm_mol_buf trans_out,
                                     bm_mol_buf rmsd_out,
                                     bm_mol_buf aligned_out,
                                     const bm_mol_kabsch_params *params,
                                     bm_mol_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mol_kabsch_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_mol_buf active[7] = {mobile,    ref,      weights,    rot_out,
                                trans_out, rmsd_out, aligned_out};
        int has_priv = any_private_bufs(active, 7u);
        if ((ctx->mode == BM_MOL_CPU || ctx->mode == BM_MOL_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }
        const size_t B = params->batch, N = params->n_atoms;
        if (!check_range((__bridge id<MTLBuffer>)mobile.buf, mobile.off,
                         B * N * 16u) ||
            !check_range((__bridge id<MTLBuffer>)ref.buf, ref.off, N * 16u) ||
            !check_range((__bridge id<MTLBuffer>)rot_out.buf, rot_out.off,
                         B * 36u) ||
            !check_range((__bridge id<MTLBuffer>)trans_out.buf, trans_out.off,
                         B * 16u) ||
            !check_range((__bridge id<MTLBuffer>)rmsd_out.buf, rmsd_out.off,
                         B * 4u)) {
            return BM_ERR_ARG;
        }
        if (weights.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)weights.buf, weights.off,
                         N * 4u)) {
            return BM_ERR_ARG;
        }
        if (aligned_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)aligned_out.buf,
                         aligned_out.off, B * N * 16u)) {
            return BM_ERR_ARG;
        }

        bm_mol_mode eff = ctx->mode;
        if (eff == BM_MOL_AUTO) {
            if (has_priv) eff = BM_MOL_GPU;
            else if (B * N >= 524288u && B >= 64u) eff = BM_MOL_HETERO;
            else if (B * N >= 65536u) eff = BM_MOL_GPU;
            else eff = BM_MOL_CPU;
        }

        if (eff == BM_MOL_CPU) {
            return bm_cpu_mol_kabsch_rmsd_f32(
                (const float *)shared_ptr(mobile),
                (const float *)shared_ptr(ref),
                (const float *)shared_ptr(weights),
                (float *)shared_ptr(rot_out), (float *)shared_ptr(trans_out),
                (float *)shared_ptr(rmsd_out), (float *)shared_ptr(aligned_out),
                params, info);
        }

        uint64_t key = mol_shape_key(
            MOP_KABSCH, B, N,
            (weights.buf != NULL ? 1ull : 0ull) |
                (aligned_out.buf != NULL ? 2ull : 0ull),
            0ull);

        if (eff == BM_MOL_HETERO) {
            int is_probe = 0;
            double frac =
                hetero_choose_frac(ctx, MOP_KABSCH, key, 0.72, &is_probe);
            // rot_out (36B => step 32), trans_out (16B => step 8), rmsd_out (4B => step 32)
            uint64_t step = 32ull;
            if (aligned_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64((uint64_t)N * 16ull));
            }
            uint32_t split = choose_aligned_split(params->batch, frac, step);

            if (frac <= 0.0 && ctx->split_override <= 0.0f) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_mol_kabsch_rmsd_f32(
                    (const float *)shared_ptr(mobile),
                    (const float *)shared_ptr(ref),
                    (const float *)shared_ptr(weights),
                    (float *)shared_ptr(rot_out),
                    (float *)shared_ptr(trans_out),
                    (float *)shared_ptr(rmsd_out),
                    (float *)shared_ptr(aligned_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record(ctx, MOP_KABSCH, key, 0u, params->batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.72);
                }
                return st;
            }

            if (split > 0u && split < params->batch) {
                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) return BM_ERR_METAL;
                BmMolScratch *sc = nil;
                bm_mol_buf no_sum = {NULL, 0u};
                st = encode_kabsch_internal(
                    ctx, cb, mobile, ref, weights, rot_out, trans_out, rmsd_out,
                    aligned_out, no_sum, params, 0u, split, info != NULL, &sc);
                if (st != BM_OK) return st;
                uint64_t tg0 = bm_cpu_now_ns();
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                double c_sum = 0.0, c_ssq = 0.0, c_pk = 0.0;
                bm_status cst = bm_mol_cpu_kabsch_range(
                    (const float *)shared_ptr(mobile),
                    (const float *)shared_ptr(ref),
                    (const float *)shared_ptr(weights),
                    (float *)shared_ptr(rot_out),
                    (float *)shared_ptr(trans_out),
                    (float *)shared_ptr(rmsd_out),
                    (float *)shared_ptr(aligned_out), params, split,
                    params->batch, &c_sum, &c_ssq, &c_pk);
                uint64_t tc1 = bm_cpu_now_ns();

                int gpu_early = (sc.doneEvent.signaledValue >= sc.doneSig);
                int want_ts = (info != NULL || is_probe != 0);
                double gpu_ns = 0.0;
                bm_status wst = wait_cb_sc(cb, sc, want_ts, &gpu_ns);
                uint64_t tg1 = bm_cpu_now_ns();
                MolStatHost stat =
                    *(const MolStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];
                if (wst != BM_OK) return wst;
                bm_status mst = merge_err(flags_to_status(stat.status_flags), cst);
                if (mst != BM_OK) return mst;

                double c_dur = (double)(tc1 - tc0);
                double g_dur = (want_ts && gpu_ns > 0.0)
                                   ? (gpu_ns + 40000.0)
                                   : (gpu_early ? (0.72 * c_dur)
                                                : (double)(tg1 - tg0));
                hetero_record(ctx, MOP_KABSCH, key, split,
                              params->batch - split, g_dur, c_dur,
                              (double)(tg1 - tw0), 0.72);
                if (info != NULL) {
                    double g_ssq = (double)stat.ssq.sc * (double)stat.ssq.sc *
                                   (double)stat.ssq.ss;
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = params->batch - split;
                    info->total_value =
                        ((double)stat.total + c_sum) / (double)params->batch;
                    info->output_rms =
                        sqrt((g_ssq + c_ssq) / (double)params->batch);
                    info->output_peak =
                        (double)stat.peak > c_pk ? (double)stat.peak : c_pk;
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        // Pure GPU path
        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmMolScratch *sc = nil;
        bm_mol_buf no_sum = {NULL, 0u};
        st = encode_kabsch_internal(ctx, cb, mobile, ref, weights, rot_out,
                                    trans_out, rmsd_out, aligned_out, no_sum,
                                    params, 0u, params->batch, info != NULL,
                                    &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        MolStatHost stat = *(const MolStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (eff == BM_MOL_HETERO) {
            hetero_record(ctx, MOP_KABSCH, key, params->batch, 0u,
                          (double)(tw1 - tw0), 0.0, (double)(tw1 - tw0), 0.72);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->batch;
            info->total_value = (double)stat.total / (double)params->batch;
            info->output_rms =
                (double)stat.ssq.sc *
                sqrt((double)stat.ssq.ss / (double)params->batch);
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// 6. Synchronous Batched Contact Map, Distance Matrix, Q(b) & RDF g(r)
bm_status bm_gpu_mol_contact_map_f32(bm_gpu_mol *ctx, bm_mol_buf coords,
                                     bm_mol_buf native_mask,
                                     bm_mol_buf dist_out,
                                     bm_mol_buf contact_out, bm_mol_buf q_out,
                                     bm_mol_buf rdf_counts_out,
                                     bm_mol_buf rdf_gr_out,
                                     const bm_mol_contact_params *params,
                                     bm_mol_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mol_contact_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_mol_buf active[7] = {coords,      native_mask,    dist_out,
                                contact_out, q_out,          rdf_counts_out,
                                rdf_gr_out};
        int has_priv = any_private_bufs(active, 7u);
        if ((ctx->mode == BM_MOL_CPU || ctx->mode == BM_MOL_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }
        if (dist_out.buf == NULL && contact_out.buf == NULL &&
            q_out.buf == NULL && rdf_counts_out.buf == NULL &&
            rdf_gr_out.buf == NULL) {
            return BM_ERR_ARG;
        }
        if ((rdf_counts_out.buf != NULL || rdf_gr_out.buf != NULL) &&
            params->n_bins == 0u) {
            return BM_ERR_ARG;
        }

        const size_t B = params->batch, N = params->n_atoms;
        const size_t mat_len = B * N * N * 4u;
        const size_t bin_len = (size_t)params->n_bins * 4u;
        if (!check_range((__bridge id<MTLBuffer>)coords.buf, coords.off,
                         B * N * 16u)) {
            return BM_ERR_ARG;
        }
        if (native_mask.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)native_mask.buf,
                         native_mask.off, N * N * 4u)) {
            return BM_ERR_ARG;
        }
        if (dist_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)dist_out.buf, dist_out.off,
                         mat_len)) {
            return BM_ERR_ARG;
        }
        if (contact_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)contact_out.buf,
                         contact_out.off, mat_len)) {
            return BM_ERR_ARG;
        }
        if (q_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)q_out.buf, q_out.off, B * 4u)) {
            return BM_ERR_ARG;
        }
        if (rdf_counts_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)rdf_counts_out.buf,
                         rdf_counts_out.off, bin_len)) {
            return BM_ERR_ARG;
        }
        if (rdf_gr_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)rdf_gr_out.buf, rdf_gr_out.off,
                         bin_len)) {
            return BM_ERR_ARG;
        }

        bm_mol_mode eff = ctx->mode;
        if (eff == BM_MOL_AUTO) {
            if (has_priv) eff = BM_MOL_GPU;
            else if (B * N * N >= 16777216u && B >= 64u) eff = BM_MOL_HETERO;
            else if (B * N * N >= 65536u) eff = BM_MOL_GPU;
            else eff = BM_MOL_CPU;
        }

        if (eff == BM_MOL_CPU) {
            return bm_cpu_mol_contact_map_f32(
                (const float *)shared_ptr(coords),
                (const float *)shared_ptr(native_mask),
                (float *)shared_ptr(dist_out), (float *)shared_ptr(contact_out),
                (float *)shared_ptr(q_out),
                (uint32_t *)shared_ptr(rdf_counts_out),
                (float *)shared_ptr(rdf_gr_out), params, info);
        }

        uint64_t key = mol_shape_key(
            MOP_CONTACT, B, N,
            ((uint64_t)params->n_bins << 8) |
                (dist_out.buf != NULL ? 1ull : 0ull) |
                (contact_out.buf != NULL ? 2ull : 0ull) |
                (q_out.buf != NULL ? 4ull : 0ull) |
                (native_mask.buf != NULL ? 8ull : 0ull),
            params->beta > 0.0f ? 1ull : 0ull);

        if (eff == BM_MOL_HETERO) {
            int is_probe = 0;
            double frac =
                hetero_choose_frac(ctx, MOP_CONTACT, key, 0.80, &is_probe);
            uint64_t step = 1ull;
            if (q_out.buf != NULL) step = lcm_u64(step, 32ull);
            if (dist_out.buf != NULL || contact_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64((uint64_t)N * N * 4ull));
            }
            uint32_t split = choose_aligned_split(params->batch, frac, step);

            if (frac <= 0.0 && ctx->split_override <= 0.0f) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_mol_contact_map_f32(
                    (const float *)shared_ptr(coords),
                    (const float *)shared_ptr(native_mask),
                    (float *)shared_ptr(dist_out),
                    (float *)shared_ptr(contact_out),
                    (float *)shared_ptr(q_out),
                    (uint32_t *)shared_ptr(rdf_counts_out),
                    (float *)shared_ptr(rdf_gr_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record(ctx, MOP_CONTACT, key, 0u, params->batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.80);
                }
                return st;
            }

            if (split > 0u && split < params->batch) {
                int want_rdf = (params->n_bins > 0u &&
                                (rdf_counts_out.buf != NULL ||
                                 rdf_gr_out.buf != NULL));
                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) return BM_ERR_METAL;
                BmMolScratch *sc = nil;
                bm_mol_buf no_sum = {NULL, 0u};
                st = encode_contact_internal(
                    ctx, cb, coords, native_mask, dist_out, contact_out, q_out,
                    rdf_counts_out, rdf_gr_out, no_sum, params, 0u, split,
                    want_rdf, info != NULL, &sc);
                if (st != BM_OK) return st;
                uint64_t tg0 = bm_cpu_now_ns();
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                uint32_t cpu_hist[BM_MOL_RDF_MAX_BINS];
                double c_sum_q = 0.0, c_ssq = 0.0, c_pk = 0.0;
                bm_status cst = bm_mol_cpu_contact_range(
                    (const float *)shared_ptr(coords),
                    (const float *)shared_ptr(native_mask),
                    (float *)shared_ptr(dist_out),
                    (float *)shared_ptr(contact_out),
                    (float *)shared_ptr(q_out), want_rdf ? cpu_hist : NULL,
                    params, split, params->batch, &c_sum_q, &c_ssq, &c_pk);
                uint64_t tc1 = bm_cpu_now_ns();

                int gpu_early = (sc.doneEvent.signaledValue >= sc.doneSig);
                int want_ts = (info != NULL || is_probe != 0);
                double gpu_ns = 0.0;
                bm_status wst = wait_cb_sc(cb, sc, want_ts, &gpu_ns);
                uint64_t tg1 = bm_cpu_now_ns();
                MolStatHost stat =
                    *(const MolStatHost *)sc->_sh[SH_STAT].contents;
                uint32_t merged_hist[BM_MOL_RDF_MAX_BINS];
                uint64_t tot_pairs = 0ull;
                if (wst == BM_OK && cst == BM_OK && stat.status_flags == 0u &&
                    want_rdf) {
                    const uint32_t *gh =
                        (const uint32_t *)sc->_sh[SH_AUX0].contents;
                    uint32_t *rc_dst = rdf_counts_out.buf != NULL
                                           ? (uint32_t *)shared_ptr(rdf_counts_out)
                                           : merged_hist;
                    for (uint32_t k = 0u; k < params->n_bins; k++) {
                        rc_dst[k] = gh[k] + cpu_hist[k];
                        tot_pairs += rc_dst[k];
                    }
                    if (rdf_gr_out.buf != NULL) {
                        bm_mol_rdf_normalize(
                            rc_dst, (float *)shared_ptr(rdf_gr_out), params);
                    }
                }
                [ctx->pool recycle:sc];
                if (wst != BM_OK) return wst;
                bm_status mst = merge_err(flags_to_status(stat.status_flags), cst);
                if (mst != BM_OK) return mst;

                double c_dur = (double)(tc1 - tc0);
                double g_dur = (want_ts && gpu_ns > 0.0)
                                   ? (gpu_ns + 40000.0)
                                   : (gpu_early ? (0.72 * c_dur)
                                                : (double)(tg1 - tg0));
                hetero_record(ctx, MOP_CONTACT, key, split,
                              params->batch - split, g_dur, c_dur,
                              (double)(tg1 - tw0), 0.80);
                if (info != NULL) {
                    double g_ssq = (double)stat.ssq.sc * (double)stat.ssq.sc *
                                   (double)stat.ssq.ss;
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = params->batch - split;
                    info->total_value =
                        ((double)stat.total + c_sum_q) / (double)params->batch;
                    info->aux_value = (double)tot_pairs;
                    info->output_rms =
                        sqrt((g_ssq + c_ssq) / (double)params->batch);
                    info->output_peak =
                        (double)stat.peak > c_pk ? (double)stat.peak : c_pk;
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        // Pure GPU single-CB path
        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmMolScratch *sc = nil;
        bm_mol_buf no_sum = {NULL, 0u};
        st = encode_contact_internal(ctx, cb, coords, native_mask, dist_out,
                                     contact_out, q_out, rdf_counts_out,
                                     rdf_gr_out, no_sum, params, 0u,
                                     params->batch, 0, info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        MolStatHost stat = *(const MolStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        st = flags_to_status(stat.status_flags);
        if (st != BM_OK) return st;
        if (eff == BM_MOL_HETERO) {
            hetero_record(ctx, MOP_CONTACT, key, params->batch, 0u,
                          (double)(tw1 - tw0), 0.0, (double)(tw1 - tw0), 0.80);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->batch;
            info->total_value = (double)stat.total / (double)params->batch;
            info->aux_value = (double)stat.count;
            info->output_rms =
                (double)stat.ssq.sc *
                sqrt((double)stat.ssq.ss / (double)params->batch);
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}
