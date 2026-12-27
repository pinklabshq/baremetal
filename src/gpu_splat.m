// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <arm_neon.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/splat.h>
#include <baremetal/timing.h>

#include "sme_pool.h"

// Hidden CPU range helpers defined in src/cpu_splat.c for zero-copy
// whole-machine unified-memory execution.
__attribute__((visibility("hidden"))) bm_status bm_cpu_splat_project_range_f32(
    const bm_splat_project_desc *desc, const bm_splat_project_cpu_in *in,
    const bm_splat_project_cpu_out *out, uint32_t g_start, uint32_t g_end,
    uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_splat_raster_fwd_range_f32(const bm_splat_raster_desc *desc,
                                  const bm_splat_raster_fwd_cpu_in *in,
                                  const bm_splat_raster_fwd_cpu_out *out,
                                  uint32_t ty_start, uint32_t ty_end,
                                  uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_splat_raster_bwd_range_f32(const bm_splat_raster_desc *desc,
                                  const bm_splat_raster_bwd_cpu_in *in,
                                  const bm_splat_raster_bwd_cpu_out *out,
                                  uint32_t ty_start, uint32_t ty_end,
                                  uint32_t threads);

#define SPLAT_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define SPLAT_HETERO_RATE_WEIGHT 0.5
#define SPLAT_HETERO_SNAP_RATIO 1.25
#define SPLAT_HETERO_OH_CAP_NS 2000000ull
#define SPLAT_HETERO_HYSTERESIS 0.015
#define SPLAT_HETERO_MIN_FRAC 0.15
#define SPLAT_HETERO_MAX_FRAC 0.985
#define SPLAT_SCAN_TILE 2048u
#define SPLAT_SORT_TILE 4096u
#define SPLAT_SORT_TPC 64u
#define SPLAT_MAX_BYTES ((size_t)4u << 30)

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_splat_mode m)
{
    return m >= BM_SPLAT_AUTO && m <= BM_SPLAT_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need,
                              size_t align)
{
    if (buf == nil || (align > 1u && (off % align) != 0u)) {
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

static inline int pso_supports_tg(id<MTLComputePipelineState> pso, uint32_t want)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= want;
}

static inline size_t align256(size_t v)
{
    return (v + 255u) & ~(size_t)255u;
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)(s * 1e9 + 0.5) : 0ull;
}

static uint32_t high_radix_passes(uint32_t num_tiles)
{
    if (num_tiles <= 256u) {
        return 1u;
    }
    if (num_tiles <= 65536u) {
        return 2u;
    }
    return 3u;
}

static uint64_t cacheline_step_u64(size_t item_bytes)
{
    size_t rem = item_bytes & 127u;
    if (rem == 0u) {
        return 1ull;
    }
    size_t a = 128u, b = rem;
    while (b != 0u) {
        size_t t = a % b;
        a = b;
        b = t;
    }
    return (uint64_t)(128u / a);
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) {
        return 1ull;
    }
    uint64_t x = a, y = b;
    while (y != 0ull) {
        uint64_t t = x % y;
        x = y;
        y = t;
    }
    return (a / x) * b;
}

// ---------------------------------------------------------------------------
// Shared Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_proj_params {
    float view[16];
    float fx, fy, cx, cy;
    float near_z, lim_x_tan, lim_y_tan, max_r;
    float cam_x, cam_y, cam_z, pad_f;
    uint32_t g_start, g_end, sh_degree, sh_k;
    uint32_t gx, gy, pad0, pad1;
} gpu_proj_params;

typedef struct gpu_bin_params {
    uint32_t n_gaussians;
    uint32_t gx;
    uint32_t gy;
    uint32_t num_tiles;
    uint32_t max_isects;
    uint32_t scan_tiles;
    uint32_t scan_chunks;
    uint32_t sort_tiles;
    uint32_t sort_chunks;
    uint32_t sort_tpc;
    uint32_t sort_shift;
    uint32_t write_keys;
} gpu_bin_params;

typedef struct gpu_raster_params {
    uint32_t n_gaussians;
    uint32_t max_isects;
    uint32_t width;
    uint32_t height;
    uint32_t gx;
    uint32_t ty_start;
    uint32_t ty_end;
    uint32_t has_final_T;
    uint32_t has_n_contrib;
    float bg_r;
    float bg_g;
    float bg_b;
} gpu_raster_params;

// ---------------------------------------------------------------------------
// Metal Shading Language Source (Compiled at Runtime with MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *splat_proj_bin_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct ProjP {\n"
        "    float view[16];\n"
        "    float fx, fy, cx, cy;\n"
        "    float near_z, lim_x_tan, lim_y_tan, max_r;\n"
        "    float cam_x, cam_y, cam_z, pad_f;\n"
        "    uint g_start, g_end, sh_degree, sh_k;\n"
        "    uint gx, gy, pad0, pad1;\n"
        "};\n"
        "\n"
        "struct BinP {\n"
        "    uint n_gaussians, gx, gy, num_tiles;\n"
        "    uint max_isects, scan_tiles, scan_chunks, sort_tiles;\n"
        "    uint sort_chunks, sort_tpc, sort_shift, write_keys;\n"
        "};\n"
        "\n"
        "struct TileBBox {\n"
        "    uint tx_min, ty_min, tx_max, ty_max;\n"
        "};\n"
        "\n"
        "struct TileRange {\n"
        "    uint start, end;\n"
        "};\n"
        "\n"
        "constant float SH_C0   =  0.28209479177387814f;\n"
        "constant float SH_C1   =  0.4886025119029199f;\n"
        "constant float SH_C2_0 =  1.0925484305920792f;\n"
        "constant float SH_C2_1 = -1.0925484305920792f;\n"
        "constant float SH_C2_2 =  0.31539156525252005f;\n"
        "constant float SH_C2_3 = -1.0925484305920792f;\n"
        "constant float SH_C2_4 =  0.5462742152960396f;\n"
        "constant float SH_C3_0 = -0.5900435899266435f;\n"
        "constant float SH_C3_1 =  2.890611442640554f;\n"
        "constant float SH_C3_2 = -0.4570457994644658f;\n"
        "constant float SH_C3_3 =  0.3731763325901154f;\n"
        "constant float SH_C3_4 = -0.4570457994644658f;\n"
        "constant float SH_C3_5 =  1.445305721320277f;\n"
        "constant float SH_C3_6 = -0.5900435899266435f;\n"
        "constant float ALPHA_MIN = 1.0f / 255.0f;\n"
        "\n"
        "static inline uint depth_to_ord(float d) {\n"
        "    uint bits = as_type<uint>(d);\n"
        "    uint mask = (0u - (bits >> 31)) | 0x80000000u;\n"
        "    return bits ^ mask;\n"
        "}\n"
        "\n"
        "static inline void write_culled(\n"
        "    uint i,\n"
        "    device float2 *mean2d, device packed_float3 *conic,\n"
        "    device packed_float3 *rgb, device float *depths,\n"
        "    device uint *radii, device TileBBox *bboxes,\n"
        "    device uint *touched) {\n"
        "    mean2d[i] = float2(0.0f);\n"
        "    conic[i] = packed_float3(0.0f, 0.0f, 0.0f);\n"
        "    rgb[i] = packed_float3(0.0f, 0.0f, 0.0f);\n"
        "    depths[i] = 0.0f;\n"
        "    radii[i] = 0u;\n"
        "    bboxes[i] = TileBBox{0u, 0u, 0u, 0u};\n"
        "    touched[i] = 0u;\n"
        "}\n"
        "\n"
        "static inline bool project_geom(\n"
        "    constant ProjP &p, uint i,\n"
        "    device const packed_float3 *means3d,\n"
        "    device const float4 *quats,\n"
        "    device const packed_float3 *scales,\n"
        "    device const float *opacities,\n"
        "    device float2 *mean2d, device packed_float3 *conic,\n"
        "    device packed_float3 *rgb, device float *depths,\n"
        "    device uint *radii, device TileBBox *bboxes,\n"
        "    device uint *touched, thread float3 &pos_out) {\n"
        "    float3 mp = float3(means3d[i]);\n"
        "    pos_out = mp;\n"
        "    float op = opacities[i];\n"
        "    float tx = fma(p.view[2], mp.z, fma(p.view[1], mp.y, fma(p.view[0], mp.x, p.view[3])));\n"
        "    float ty = fma(p.view[6], mp.z, fma(p.view[5], mp.y, fma(p.view[4], mp.x, p.view[7])));\n"
        "    float tz = fma(p.view[10], mp.z, fma(p.view[9], mp.y, fma(p.view[8], mp.x, p.view[11])));\n"
        "    if (!(tz > p.near_z) || !(op >= ALPHA_MIN)) {\n"
        "        write_culled(i, mean2d, conic, rgb, depths, radii, bboxes, touched);\n"
        "        return false;\n"
        "    }\n"
        "    float4 q = quats[i];\n"
        "    float n2 = dot(q, q);\n"
        "    if (n2 > 1e-24f) {\n"
        "        q *= (1.0f / sqrt(n2));\n"
        "    } else {\n"
        "        q = float4(1.0f, 0.0f, 0.0f, 0.0f);\n"
        "    }\n"
        "    float3 sc = float3(scales[i]);\n"
        "    float qw = q.x, qx = q.y, qy = q.z, qz = q.w;\n"
        "    float m00 = (1.0f - 2.0f * (qy*qy + qz*qz)) * sc.x;\n"
        "    float m01 = (2.0f * (qx*qy - qw*qz)) * sc.y;\n"
        "    float m02 = (2.0f * (qx*qz + qw*qy)) * sc.z;\n"
        "    float m10 = (2.0f * (qx*qy + qw*qz)) * sc.x;\n"
        "    float m11 = (1.0f - 2.0f * (qx*qx + qz*qz)) * sc.y;\n"
        "    float m12 = (2.0f * (qy*qz - qw*qx)) * sc.z;\n"
        "    float m20 = (2.0f * (qx*qz - qw*qy)) * sc.x;\n"
        "    float m21 = (2.0f * (qy*qz + qw*qx)) * sc.y;\n"
        "    float m22 = (1.0f - 2.0f * (qx*qx + qy*qy)) * sc.z;\n"
        "    float inv_z = 1.0f / tz;\n"
        "    float inv_z2 = inv_z * inv_z;\n"
        "    float limx = p.lim_x_tan * tz;\n"
        "    float limy = p.lim_y_tan * tz;\n"
        "    float txc = clamp(tx, -limx, limx);\n"
        "    float tyc = clamp(ty, -limy, limy);\n"
        "    float j00 = p.fx * inv_z;\n"
        "    float j02 = -p.fx * txc * inv_z2;\n"
        "    float j11 = p.fy * inv_z;\n"
        "    float j12 = -p.fy * tyc * inv_z2;\n"
        "    float t00 = fma(j02, p.view[8], j00 * p.view[0]);\n"
        "    float t01 = fma(j02, p.view[9], j00 * p.view[1]);\n"
        "    float t02 = fma(j02, p.view[10], j00 * p.view[2]);\n"
        "    float t10 = fma(j12, p.view[8], j11 * p.view[4]);\n"
        "    float t11 = fma(j12, p.view[9], j11 * p.view[5]);\n"
        "    float t12 = fma(j12, p.view[10], j11 * p.view[6]);\n"
        "    float a00 = fma(t02, m20, fma(t01, m10, t00 * m00));\n"
        "    float a01 = fma(t02, m21, fma(t01, m11, t00 * m01));\n"
        "    float a02 = fma(t02, m22, fma(t01, m12, t00 * m02));\n"
        "    float a10 = fma(t12, m20, fma(t11, m10, t10 * m00));\n"
        "    float a11 = fma(t12, m21, fma(t11, m11, t10 * m01));\n"
        "    float a12 = fma(t12, m22, fma(t11, m12, t10 * m02));\n"
        "    float c00 = fma(a02, a02, fma(a01, a01, fma(a00, a00, 0.3f)));\n"
        "    float c01 = fma(a02, a12, fma(a01, a11, a00 * a10));\n"
        "    float c11 = fma(a12, a12, fma(a11, a11, fma(a10, a10, 0.3f)));\n"
        "    float det = fma(-c01, c01, c00 * c11);\n"
        "    if (!(det > 0.0f) || !isfinite(det)) {\n"
        "        write_culled(i, mean2d, conic, rgb, depths, radii, bboxes, touched);\n"
        "        return false;\n"
        "    }\n"
        "    float u = fma(p.fx * tx, inv_z, p.cx);\n"
        "    float v = fma(p.fy * ty, inv_z, p.cy);\n"
        "    float mid = 0.5f * (c00 + c11);\n"
        "    float hd = 0.5f * (c00 - c11);\n"
        "    float lmax = mid + sqrt(fma(hd, hd, c01 * c01));\n"
        "    float rad_f = min(ceil(3.0f * sqrt(max(lmax, 0.0f))), p.max_r);\n"
        "    float gx_f = float(p.gx), gy_f = float(p.gy);\n"
        "    int tx_min = int(clamp(floor((u - rad_f) * 0.0625f), 0.0f, gx_f));\n"
        "    int ty_min = int(clamp(floor((v - rad_f) * 0.0625f), 0.0f, gy_f));\n"
        "    int tx_max = int(clamp(ceil((u + rad_f) * 0.0625f), 0.0f, gx_f));\n"
        "    int ty_max = int(clamp(ceil((v + rad_f) * 0.0625f), 0.0f, gy_f));\n"
        "    if (!isfinite(u) || !isfinite(v) || tx_min >= tx_max || ty_min >= ty_max) {\n"
        "        write_culled(i, mean2d, conic, rgb, depths, radii, bboxes, touched);\n"
        "        return false;\n"
        "    }\n"
        "    float inv_det = 1.0f / det;\n"
        "    mean2d[i] = float2(u, v);\n"
        "    conic[i] = packed_float3(c11 * inv_det, -c01 * inv_det, c00 * inv_det);\n"
        "    depths[i] = tz;\n"
        "    radii[i] = uint(max(rad_f, 0.0f));\n"
        "    bboxes[i] = TileBBox{uint(tx_min), uint(ty_min), uint(tx_max), uint(ty_max)};\n"
        "    touched[i] = uint(tx_max - tx_min) * uint(ty_max - ty_min);\n"
        "    return true;\n"
        "}\n"
        "\n"
        "// Fast specialized Degree-3 (K=16) projection + coalesced float4 SH.\n"
        "kernel void splat_project_sh3(\n"
        "    constant ProjP &p [[buffer(0)]],\n"
        "    device const packed_float3 *means3d [[buffer(1)]],\n"
        "    device const float4 *quats [[buffer(2)]],\n"
        "    device const packed_float3 *scales [[buffer(3)]],\n"
        "    device const float *opacities [[buffer(4)]],\n"
        "    device const float *sh_coeffs [[buffer(5)]],\n"
        "    device float2 *mean2d [[buffer(6)]],\n"
        "    device packed_float3 *conic [[buffer(7)]],\n"
        "    device packed_float3 *rgb [[buffer(8)]],\n"
        "    device float *depths [[buffer(9)]],\n"
        "    device uint *radii [[buffer(10)]],\n"
        "    device TileBBox *bboxes [[buffer(11)]],\n"
        "    device uint *touched [[buffer(12)]],\n"
        "    uint tid [[thread_position_in_grid]]) {\n"
        "    uint i = p.g_start + tid;\n"
        "    if (i >= p.g_end) return;\n"
        "    float3 mp;\n"
        "    if (!project_geom(p, i, means3d, quats, scales, opacities,\n"
        "                      mean2d, conic, rgb, depths, radii, bboxes, touched, mp)) {\n"
        "        return;\n"
        "    }\n"
        "    float3 d = mp - float3(p.cam_x, p.cam_y, p.cam_z);\n"
        "    float d2 = dot(d, d);\n"
        "    d = (d2 > 1e-24f) ? (d * (1.0f / sqrt(d2))) : float3(0.0f, 0.0f, 1.0f);\n"
        "    float x = d.x, y = d.y, z = d.z;\n"
        "    float xx = x*x, yy = y*y, zz = z*z, xy = x*y, yz = y*z, xz = x*z;\n"
        "    float b0  = SH_C0;\n"
        "    float b1  = -SH_C1 * y, b2 = SH_C1 * z, b3 = -SH_C1 * x;\n"
        "    float b4  = SH_C2_0 * xy, b5 = SH_C2_1 * yz;\n"
        "    float b6  = SH_C2_2 * (2.0f*zz - xx - yy);\n"
        "    float b7  = SH_C2_3 * xz, b8 = SH_C2_4 * (xx - yy);\n"
        "    float b9  = SH_C3_0 * y * (3.0f*xx - yy);\n"
        "    float b10 = SH_C3_1 * xy * z;\n"
        "    float b11 = SH_C3_2 * y * (4.0f*zz - xx - yy);\n"
        "    float b12 = SH_C3_3 * z * (2.0f*zz - 3.0f*xx - 3.0f*yy);\n"
        "    float b13 = SH_C3_4 * x * (4.0f*zz - xx - yy);\n"
        "    float b14 = SH_C3_5 * z * (xx - yy);\n"
        "    float b15 = SH_C3_6 * x * (xx - 3.0f*yy);\n"
        "    device const packed_float4 *s4 = (device const packed_float4 *)(sh_coeffs + ulong(i) * 48ul);\n"
        "    float4 v0 = float4(s4[0]),  v1 = float4(s4[1]),  v2 = float4(s4[2]);\n"
        "    float4 v3 = float4(s4[3]),  v4 = float4(s4[4]),  v5 = float4(s4[5]);\n"
        "    float4 v6 = float4(s4[6]),  v7 = float4(s4[7]),  v8 = float4(s4[8]);\n"
        "    float4 v9 = float4(s4[9]),  v10 = float4(s4[10]), v11 = float4(s4[11]);\n"
        "    float3 c = float3(0.5f);\n"
        "    c = fma(float3(b0),  float3(v0.x, v0.y, v0.z), c);\n"
        "    c = fma(float3(b1),  float3(v0.w, v1.x, v1.y), c);\n"
        "    c = fma(float3(b2),  float3(v1.z, v1.w, v2.x), c);\n"
        "    c = fma(float3(b3),  float3(v2.y, v2.z, v2.w), c);\n"
        "    c = fma(float3(b4),  float3(v3.x, v3.y, v3.z), c);\n"
        "    c = fma(float3(b5),  float3(v3.w, v4.x, v4.y), c);\n"
        "    c = fma(float3(b6),  float3(v4.z, v4.w, v5.x), c);\n"
        "    c = fma(float3(b7),  float3(v5.y, v5.z, v5.w), c);\n"
        "    c = fma(float3(b8),  float3(v6.x, v6.y, v6.z), c);\n"
        "    c = fma(float3(b9),  float3(v6.w, v7.x, v7.y), c);\n"
        "    c = fma(float3(b10), float3(v7.z, v7.w, v8.x), c);\n"
        "    c = fma(float3(b11), float3(v8.y, v8.z, v8.w), c);\n"
        "    c = fma(float3(b12), float3(v9.x, v9.y, v9.z), c);\n"
        "    c = fma(float3(b13), float3(v9.w, v10.x, v10.y), c);\n"
        "    c = fma(float3(b14), float3(v10.z, v10.w, v11.x), c);\n"
        "    c = fma(float3(b15), float3(v11.y, v11.z, v11.w), c);\n"
        "    rgb[i] = packed_float3(max(c, float3(0.0f)));\n"
        "}\n"
        "\n"
        "// General Degree 0..3 projection + SH.\n"
        "kernel void splat_project_gen(\n"
        "    constant ProjP &p [[buffer(0)]],\n"
        "    device const packed_float3 *means3d [[buffer(1)]],\n"
        "    device const float4 *quats [[buffer(2)]],\n"
        "    device const packed_float3 *scales [[buffer(3)]],\n"
        "    device const float *opacities [[buffer(4)]],\n"
        "    device const packed_float3 *sh_coeffs [[buffer(5)]],\n"
        "    device float2 *mean2d [[buffer(6)]],\n"
        "    device packed_float3 *conic [[buffer(7)]],\n"
        "    device packed_float3 *rgb [[buffer(8)]],\n"
        "    device float *depths [[buffer(9)]],\n"
        "    device uint *radii [[buffer(10)]],\n"
        "    device TileBBox *bboxes [[buffer(11)]],\n"
        "    device uint *touched [[buffer(12)]],\n"
        "    uint tid [[thread_position_in_grid]]) {\n"
        "    uint i = p.g_start + tid;\n"
        "    if (i >= p.g_end) return;\n"
        "    float3 mp;\n"
        "    if (!project_geom(p, i, means3d, quats, scales, opacities,\n"
        "                      mean2d, conic, rgb, depths, radii, bboxes, touched, mp)) {\n"
        "        return;\n"
        "    }\n"
        "    device const packed_float3 *sh = sh_coeffs + ulong(i) * ulong(p.sh_k);\n"
        "    float3 c = fma(float3(SH_C0), float3(sh[0]), float3(0.5f));\n"
        "    if (p.sh_degree >= 1u) {\n"
        "        float3 d = mp - float3(p.cam_x, p.cam_y, p.cam_z);\n"
        "        float d2 = dot(d, d);\n"
        "        d = (d2 > 1e-24f) ? (d * (1.0f / sqrt(d2))) : float3(0.0f, 0.0f, 1.0f);\n"
        "        float x = d.x, y = d.y, z = d.z;\n"
        "        c = fma(float3(-SH_C1 * y), float3(sh[1]), c);\n"
        "        c = fma(float3( SH_C1 * z), float3(sh[2]), c);\n"
        "        c = fma(float3(-SH_C1 * x), float3(sh[3]), c);\n"
        "        if (p.sh_degree >= 2u) {\n"
        "            float xx = x*x, yy = y*y, zz = z*z, xy = x*y, yz = y*z, xz = x*z;\n"
        "            c = fma(float3(SH_C2_0 * xy), float3(sh[4]), c);\n"
        "            c = fma(float3(SH_C2_1 * yz), float3(sh[5]), c);\n"
        "            c = fma(float3(SH_C2_2 * (2.0f*zz - xx - yy)), float3(sh[6]), c);\n"
        "            c = fma(float3(SH_C2_3 * xz), float3(sh[7]), c);\n"
        "            c = fma(float3(SH_C2_4 * (xx - yy)), float3(sh[8]), c);\n"
        "            if (p.sh_degree >= 3u) {\n"
        "                c = fma(float3(SH_C3_0 * y * (3.0f*xx - yy)), float3(sh[9]), c);\n"
        "                c = fma(float3(SH_C3_1 * xy * z), float3(sh[10]), c);\n"
        "                c = fma(float3(SH_C3_2 * y * (4.0f*zz - xx - yy)), float3(sh[11]), c);\n"
        "                c = fma(float3(SH_C3_3 * z * (2.0f*zz - 3.0f*xx - 3.0f*yy)), float3(sh[12]), c);\n"
        "                c = fma(float3(SH_C3_4 * x * (4.0f*zz - xx - yy)), float3(sh[13]), c);\n"
        "                c = fma(float3(SH_C3_5 * z * (xx - yy)), float3(sh[14]), c);\n"
        "                c = fma(float3(SH_C3_6 * x * (xx - 3.0f*yy)), float3(sh[15]), c);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    rgb[i] = packed_float3(max(c, float3(0.0f)));\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Stage 2: 2048-Element Exclusive Scan, Key/Val Emit, 64-Bit Radix\n"
        "// Sort (8-Bank Simdgroup Hist + <=16 KiB Sub-Tiled Scatter), & Ranges\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "kernel void splat_scan_local_u32(\n"
        "    constant BinP &p [[buffer(0)]],\n"
        "    device const uint *in_vals [[buffer(1)]],\n"
        "    device uint *offsets [[buffer(2)]],\n"
        "    device uint *tile_sums [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup uint sm[2048u];\n"
        "    threadgroup uint st[8u];\n"
        "    uint base = tgid * 2048u;\n"
        "    for (uint e = 0u; e < 8u; e++) {\n"
        "        uint idx = base + e * 256u + lid;\n"
        "        sm[e * 256u + lid] = (idx < p.n_gaussians) ? in_vals[idx] : 0u;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint lo = lid * 8u;\n"
        "    uint run = 0u;\n"
        "    for (uint j = 0u; j < 8u; j++) {\n"
        "        uint v = sm[lo + j];\n"
        "        sm[lo + j] = run;\n"
        "        run += v;\n"
        "    }\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint sp = simd_prefix_exclusive_sum(run);\n"
        "    if (ln == 31u) st[sg] = sp + run;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        uint x = (ln < 8u) ? st[ln] : 0u;\n"
        "        uint xp = simd_prefix_exclusive_sum(x);\n"
        "        if (ln < 8u) st[ln] = xp;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint off = st[sg] + sp;\n"
        "    if (lid == 255u) tile_sums[tgid] = off + run;\n"
        "    for (uint j = 0u; j < 8u; j++) sm[lo + j] += off;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint e = 0u; e < 8u; e++) {\n"
        "        uint idx = base + e * 256u + lid;\n"
        "        if (idx < p.n_gaussians) offsets[idx] = sm[e * 256u + lid];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void splat_scan_chunks_u32(\n"
        "    constant BinP &p [[buffer(0)]],\n"
        "    device uint *tile_sums [[buffer(1)]],\n"
        "    device uint *chunk_sums [[buffer(2)]],\n"
        "    uint ch [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup uint st[8u];\n"
        "    uint idx = ch * 256u + lid;\n"
        "    uint v = (idx < p.scan_tiles) ? tile_sums[idx] : 0u;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint sp = simd_prefix_exclusive_sum(v);\n"
        "    if (ln == 31u) st[sg] = sp + v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        uint x = (ln < 8u) ? st[ln] : 0u;\n"
        "        uint xp = simd_prefix_exclusive_sum(x);\n"
        "        if (ln < 8u) st[ln] = xp;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint ex = st[sg] + sp;\n"
        "    if (idx < p.scan_tiles) tile_sums[idx] = ex;\n"
        "    if (lid == 255u) chunk_sums[ch] = ex + v;\n"
        "}\n"
        "\n"
        "kernel void splat_scan_global_u32(\n"
        "    constant BinP &p [[buffer(0)]],\n"
        "    device uint *chunk_sums [[buffer(1)]],\n"
        "    device uint *isect_count [[buffer(2)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup uint st[8u];\n"
        "    ulong carry = 0ul;\n"
        "    for (uint base = 0u; base < p.scan_chunks; base += 256u) {\n"
        "        uint idx = base + lid;\n"
        "        uint v = (idx < p.scan_chunks) ? chunk_sums[idx] : 0u;\n"
        "        uint sg = lid >> 5, ln = lid & 31u;\n"
        "        uint sp = simd_prefix_exclusive_sum(v);\n"
        "        if (ln == 31u) st[sg] = sp + v;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? st[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) st[ln] = xp;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint ex = st[sg] + sp;\n"
        "        if (idx < p.scan_chunks) chunk_sums[idx] = uint(carry) + ex;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 255u) st[0] = ex + v;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        carry += ulong(st[0]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        isect_count[0] = (carry > 0xFFFFFFFFul) ? 0xFFFFFFFFu : uint(carry);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void splat_emit_isects(\n"
        "    constant BinP &p [[buffer(0)]],\n"
        "    device const uint *isect_count [[buffer(1)]],\n"
        "    device const float *depths [[buffer(2)]],\n"
        "    device const TileBBox *bboxes [[buffer(3)]],\n"
        "    device const uint *touched [[buffer(4)]],\n"
        "    device const uint *offsets [[buffer(5)]],\n"
        "    device const uint *tile_sums [[buffer(6)]],\n"
        "    device const uint *chunk_sums [[buffer(7)]],\n"
        "    device ulong *out_keys [[buffer(8)]],\n"
        "    device uint *out_vals [[buffer(9)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint M = isect_count[0];\n"
        "    if (M == 0u || M > p.max_isects || gid >= p.n_gaussians) return;\n"
        "    uint tt = touched[gid];\n"
        "    if (tt == 0u) return;\n"
        "    uint pos = offsets[gid] + tile_sums[gid >> 11] + chunk_sums[gid >> 19];\n"
        "    uint limit = min(pos + tt, M);\n"
        "    TileBBox bb = bboxes[gid];\n"
        "    uint tx_max = min(bb.tx_max, p.gx);\n"
        "    uint ty_max = min(bb.ty_max, p.gy);\n"
        "    ulong ord_d = ulong(depth_to_ord(depths[gid]));\n"
        "    for (uint ty = bb.ty_min; ty < ty_max && pos < limit; ty++) {\n"
        "        uint row = ty * p.gx;\n"
        "        for (uint tx = bb.tx_min; tx < tx_max && pos < limit; tx++) {\n"
        "            out_keys[pos] = (ulong(row + tx) << 32) | ord_d;\n"
        "            out_vals[pos] = gid;\n"
        "            pos++;\n"
        "        }\n"
        "    }\n"
        "    while (pos < limit) {\n"
        "        out_keys[pos] = ord_d;\n"
        "        out_vals[pos] = gid;\n"
        "        pos++;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 8-bank per-simdgroup privatized 8-bit histogram (8 KiB TG RAM).\n"
        "kernel void splat_rkv64_hist(\n"
        "    constant BinP &p [[buffer(0)]],\n"
        "    device const uint *isect_count [[buffer(1)]],\n"
        "    device const ulong *in_keys [[buffer(2)]],\n"
        "    device uint *th [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint M = isect_count[0];\n"
        "    if (M == 0u || M > p.max_isects) return;\n"
        "    uint active_tiles = (M + 4095u) >> 12;\n"
        "    if (tgid >= active_tiles) return;\n"
        "    threadgroup atomic_uint h[8u * 256u];\n"
        "    for (uint s = 0u; s < 8u; s++) {\n"
        "        atomic_store_explicit(&h[s * 256u + lid], 0u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint bank = (lid >> 5) * 256u;\n"
        "    uint base = tgid * 4096u;\n"
        "    uint end = min(base + 4096u, M);\n"
        "    uint sh = p.sort_shift;\n"
        "    for (uint i = base + lid; i < end; i += 256u) {\n"
        "        uint dig = uint((in_keys[i] >> sh) & 0xFFul);\n"
        "        atomic_fetch_add_explicit(&h[bank + dig], 1u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint sum = 0u;\n"
        "    for (uint s = 0u; s < 8u; s++) {\n"
        "        sum += atomic_load_explicit(&h[s * 256u + lid], memory_order_relaxed);\n"
        "    }\n"
        "    th[tgid * 256u + lid] = sum;\n"
        "}\n"
        "\n"
        "kernel void splat_rkv64_scan_chunks(\n"
        "    constant BinP &p [[buffer(0)]],\n"
        "    device const uint *isect_count [[buffer(1)]],\n"
        "    device uint *th [[buffer(2)]],\n"
        "    device uint *cs [[buffer(3)]],\n"
        "    uint ch [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint M = isect_count[0];\n"
        "    if (M == 0u || M > p.max_isects) return;\n"
        "    uint active_tiles = (M + 4095u) >> 12;\n"
        "    uint t0 = ch * p.sort_tpc;\n"
        "    if (t0 >= active_tiles) return;\n"
        "    uint t1 = min(t0 + p.sort_tpc, active_tiles);\n"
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
        "kernel void splat_rkv64_scan_global(\n"
        "    constant BinP &p [[buffer(0)]],\n"
        "    device const uint *isect_count [[buffer(1)]],\n"
        "    device uint *cs [[buffer(2)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint M = isect_count[0];\n"
        "    if (M == 0u || M > p.max_isects) return;\n"
        "    uint active_tiles = (M + 4095u) >> 12;\n"
        "    uint active_chunks = (active_tiles + p.sort_tpc - 1u) / p.sort_tpc;\n"
        "    uint sum = 0u;\n"
        "    for (uint ch = 0u; ch < active_chunks; ch++) {\n"
        "        uint idx = ch * 256u + lid;\n"
        "        uint c = cs[idx];\n"
        "        cs[idx] = sum;\n"
        "        sum += c;\n"
        "    }\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint sp = simd_prefix_exclusive_sum(sum);\n"
        "    threadgroup uint st[8u];\n"
        "    if (ln == 31u) st[sg] = sp + sum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        uint x = (ln < 8u) ? st[ln] : 0u;\n"
        "        uint xp = simd_prefix_exclusive_sum(x);\n"
        "        if (ln < 8u) st[ln] = xp;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint doff = st[sg] + sp;\n"
        "    for (uint ch = 0u; ch < active_chunks; ch++) {\n"
        "        cs[ch * 256u + lid] += doff;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 256-thread 4x1024 sub-tiled 64-bit stable KV scatter (15.9 KiB TG).\n"
        "#define SPLAT_BALLOT_STEP(E, KV, RV) do { \\\n"
        "    uint gi = sg_base + (E) * 32u + ln; \\\n"
        "    bool valid = (gi < M); \\\n"
        "    ulong kv = valid ? in_keys[gi] : 0ul; \\\n"
        "    KV = kv; \\\n"
        "    uint dig = uint((kv >> sh) & 0xFFul); \\\n"
        "    uint eq = uint((simd_vote::vote_t)simd_ballot(valid)); \\\n"
        "    for (uint bb = 0u; bb < 8u; bb++) { \\\n"
        "        uint bt = (dig >> bb) & 1u; \\\n"
        "        uint bl = uint((simd_vote::vote_t)simd_ballot(bt != 0u)); \\\n"
        "        eq &= (bt ? bl : ~bl); \\\n"
        "    } \\\n"
        "    uint pre = popcount(eq & lt_mask); \\\n"
        "    ushort bc = valid ? sg_hist[sg * 256u + dig] : 0; \\\n"
        "    RV = bc + ushort(pre); \\\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "    if (valid && pre == 0u) sg_hist[sg * 256u + dig] = bc + ushort(popcount(eq)); \\\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "} while (0)\n"
        "\n"
        "kernel void splat_rkv64_scatter(\n"
        "    constant BinP &p [[buffer(0)]],\n"
        "    device const uint *isect_count [[buffer(1)]],\n"
        "    device const ulong *in_keys [[buffer(2)]],\n"
        "    device const uint *in_vals [[buffer(3)]],\n"
        "    device const uint *th [[buffer(4)]],\n"
        "    device const uint *cs [[buffer(5)]],\n"
        "    device ulong *out_keys [[buffer(6)]],\n"
        "    device uint *out_vals [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint M = isect_count[0];\n"
        "    if (M == 0u || M > p.max_isects) return;\n"
        "    uint tile_base = tgid * 4096u;\n"
        "    if (tile_base >= M) return;\n"
        "    threadgroup ushort sg_hist[8u * 256u];\n"
        "    threadgroup ushort bin_off[256u];\n"
        "    threadgroup uint g_off[256u];\n"
        "    threadgroup uint base_off[256u];\n"
        "    threadgroup ulong smem_k[1024u];\n"
        "    threadgroup uchar smem_d[1024u];\n"
        "    threadgroup uint st[8u];\n"
        "    uint ch = tgid / p.sort_tpc;\n"
        "    g_off[lid] = cs[ch * 256u + lid] + th[tgid * 256u + lid];\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint lt_mask = (1u << ln) - 1u;\n"
        "    uint sh = p.sort_shift;\n"
        "    for (uint sub = 0u; sub < 4u; sub++) {\n"
        "        uint sub_base = tile_base + sub * 1024u;\n"
        "        if (sub_base >= M) break;\n"
        "        for (uint s = 0u; s < 8u; s++) sg_hist[s * 256u + lid] = 0;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint sg_base = sub_base + sg * 128u;\n"
        "        ulong k0, k1, k2, k3;\n"
        "        ushort r0, r1, r2, r3;\n"
        "        SPLAT_BALLOT_STEP(0u, k0, r0);\n"
        "        SPLAT_BALLOT_STEP(1u, k1, r1);\n"
        "        SPLAT_BALLOT_STEP(2u, k2, r2);\n"
        "        SPLAT_BALLOT_STEP(3u, k3, r3);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        ushort run = 0;\n"
        "        for (uint s = 0u; s < 8u; s++) {\n"
        "            ushort c = sg_hist[s * 256u + lid];\n"
        "            sg_hist[s * 256u + lid] = run;\n"
        "            run += c;\n"
        "        }\n"
        "        uint sp = simd_prefix_exclusive_sum(uint(run));\n"
        "        if (ln == 31u) st[sg] = sp + uint(run);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? st[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) st[ln] = xp;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint bo = st[sg] + sp;\n"
        "        bin_off[lid] = ushort(bo);\n"
        "        uint go = g_off[lid];\n"
        "        base_off[lid] = go - bo;\n"
        "        g_off[lid] = go + uint(run);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "#define SPLAT_PUT_K(E, KV, RV) do { \\\n"
        "    if (sg_base + (E) * 32u + ln < M) { \\\n"
        "        uint d = uint(((KV) >> sh) & 0xFFul); \\\n"
        "        ushort lp = ushort(uint(bin_off[d]) + uint(sg_hist[sg * 256u + d]) + uint(RV)); \\\n"
        "        RV = lp; \\\n"
        "        smem_k[lp] = (KV); \\\n"
        "        smem_d[lp] = uchar(d); \\\n"
        "    } \\\n"
        "} while (0)\n"
        "        SPLAT_PUT_K(0u, k0, r0); SPLAT_PUT_K(1u, k1, r1);\n"
        "        SPLAT_PUT_K(2u, k2, r2); SPLAT_PUT_K(3u, k3, r3);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint valid_n = min(1024u, M - sub_base);\n"
        "        if (p.write_keys != 0u) {\n"
        "            for (uint e = 0u; e < 4u; e++) {\n"
        "                uint idx = e * 256u + lid;\n"
        "                if (idx < valid_n) {\n"
        "                    uint dig = uint(smem_d[idx]);\n"
        "                    out_keys[base_off[dig] + idx] = smem_k[idx];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        threadgroup uint *smem_v = (threadgroup uint *)smem_k;\n"
        "#define SPLAT_PUT_V(E, RV) do { \\\n"
        "    uint gi = sg_base + (E) * 32u + ln; \\\n"
        "    if (gi < M) smem_v[(RV)] = in_vals[gi]; \\\n"
        "} while (0)\n"
        "        SPLAT_PUT_V(0u, r0); SPLAT_PUT_V(1u, r1);\n"
        "        SPLAT_PUT_V(2u, r2); SPLAT_PUT_V(3u, r3);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint e = 0u; e < 4u; e++) {\n"
        "            uint idx = e * 256u + lid;\n"
        "            if (idx < valid_n) {\n"
        "                uint dig = uint(smem_d[idx]);\n"
        "                out_vals[base_off[dig] + idx] = smem_v[idx];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void splat_zero_ranges(\n"
        "    constant BinP &p [[buffer(0)]],\n"
        "    device TileRange *ranges [[buffer(1)]],\n"
        "    uint tid [[thread_position_in_grid]]) {\n"
        "    if (tid < p.num_tiles) ranges[tid] = TileRange{0u, 0u};\n"
        "}\n"
        "\n"
        "kernel void splat_extract_ranges(\n"
        "    constant BinP &p [[buffer(0)]],\n"
        "    device const uint *isect_count [[buffer(1)]],\n"
        "    device const ulong *sorted_keys [[buffer(2)]],\n"
        "    device TileRange *ranges [[buffer(3)]],\n"
        "    uint i [[thread_position_in_grid]]) {\n"
        "    uint M = isect_count[0];\n"
        "    if (M == 0u || M > p.max_isects || i >= M) return;\n"
        "    uint cur = uint(sorted_keys[i] >> 32);\n"
        "    if (i == 0u) {\n"
        "        if (cur < p.num_tiles) ranges[cur].start = 0u;\n"
        "    } else {\n"
        "        uint prev = uint(sorted_keys[i - 1u] >> 32);\n"
        "        if (cur != prev) {\n"
        "            if (prev < p.num_tiles) ranges[prev].end = i;\n"
        "            if (cur < p.num_tiles) ranges[cur].start = i;\n"
        "        }\n"
        "    }\n"
        "    if (i + 1u == M) {\n"
        "        if (cur < p.num_tiles) ranges[cur].end = M;\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

static NSString *splat_raster_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct RasterP {\n"
        "    uint n_gaussians, max_isects, width, height;\n"
        "    uint gx, ty_start, ty_end, has_final_T;\n"
        "    uint has_n_contrib;\n"
        "    float bg_r, bg_g, bg_b;\n"
        "};\n"
        "\n"
        "struct TileRange {\n"
        "    uint start, end;\n"
        "};\n"
        "\n"
        "constant float ALPHA_MAX = 0.99f;\n"
        "constant float ALPHA_MIN = 1.0f / 255.0f;\n"
        "constant float T_MIN = 1e-4f;\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Stage 3: Front-to-Back 16x16 Tiled Alpha-Blending Forward Kernel\n"
        "// Stages 256 sorted Gaussians in 9.0 KiB TG memory (3 broadcast loads)\n"
        "// with WAR-safe collaborative early-T termination vote.\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "kernel void splat_raster_fwd(\n"
        "    constant RasterP &p [[buffer(0)]],\n"
        "    device const float2 *mean2d [[buffer(1)]],\n"
        "    device const packed_float3 *conic [[buffer(2)]],\n"
        "    device const packed_float3 *rgb [[buffer(3)]],\n"
        "    device const float *opacities [[buffer(4)]],\n"
        "    device const uint *sorted_vals [[buffer(5)]],\n"
        "    device const TileRange *tile_ranges [[buffer(6)]],\n"
        "    device packed_float3 *out_rgb [[buffer(7)]],\n"
        "    device float *final_T [[buffer(8)]],\n"
        "    device uint *n_contrib [[buffer(9)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 ltid [[thread_position_in_threadgroup]]) {\n"
        "    uint tx = tgid.x;\n"
        "    uint ty = p.ty_start + tgid.y;\n"
        "    uint lx = ltid.x, ly = ltid.y;\n"
        "    uint lid = ly * 16u + lx;\n"
        "    uint px = tx * 16u + lx;\n"
        "    uint py = ty * 16u + ly;\n"
        "    bool inside = (px < p.width && py < p.height);\n"
        "    bool done = !inside;\n"
        "\n"
        "    uint tile_id = ty * p.gx + tx;\n"
        "    TileRange rng = tile_ranges[tile_id];\n"
        "    uint r_start = min(rng.start, p.max_isects);\n"
        "    uint r_end = min(rng.end, p.max_isects);\n"
        "    if (r_end < r_start) r_end = r_start;\n"
        "    uint n_splats = r_end - r_start;\n"
        "\n"
        "    float fx = float(px) + 0.5f;\n"
        "    float fy = float(py) + 0.5f;\n"
        "    float3 C = float3(0.0f);\n"
        "    float T = 1.0f;\n"
        "    uint last_c = 0u;\n"
        "\n"
        "    threadgroup float4 tg_g0[256u]; // (mx, my, ca, cb)\n"
        "    threadgroup float4 tg_g1[256u]; // (cc, op, r, g)\n"
        "    threadgroup float  tg_b[256u];  // (b)\n"
        "    threadgroup uint   tg_alive[8u];\n"
        "\n"
        "    for (uint base = 0u; base < n_splats; base += 256u) {\n"
        "        uint batch_cnt = min(256u, n_splats - base);\n"
        "        if (lid < batch_cnt) {\n"
        "            uint gid = sorted_vals[r_start + base + lid];\n"
        "            if (gid < p.n_gaussians) {\n"
        "                float2 m = mean2d[gid];\n"
        "                packed_float3 cn = conic[gid];\n"
        "                packed_float3 col = rgb[gid];\n"
        "                float op = opacities[gid];\n"
        "                tg_g0[lid] = float4(m.x, m.y, cn.x, cn.y);\n"
        "                tg_g1[lid] = float4(cn.z, op, col.x, col.y);\n"
        "                tg_b[lid]  = col.z;\n"
        "            } else {\n"
        "                tg_g0[lid] = float4(0.0f);\n"
        "                tg_g1[lid] = float4(0.0f);\n"
        "                tg_b[lid]  = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (!done) {\n"
        "            for (uint k = 0u; k < batch_cnt; k++) {\n"
        "                float4 g0 = tg_g0[k];\n"
        "                float4 g1 = tg_g1[k];\n"
        "                if (g1.y < ALPHA_MIN) continue;\n"
        "                float dx = fx - g0.x;\n"
        "                float dy = fy - g0.y;\n"
        "                float pwr = fma(-g0.w, dx * dy,\n"
        "                                -0.5f * fma(g0.z, dx * dx, g1.x * dy * dy));\n"
        "                if (pwr > 0.0f || (g1.y <= 1.0f && pwr < -5.56f)) continue;\n"
        "                float alpha = min(ALPHA_MAX, g1.y * exp(pwr));\n"
        "                if (alpha < ALPHA_MIN) continue;\n"
        "                float w = alpha * T;\n"
        "                C.x = fma(g1.z, w, C.x);\n"
        "                C.y = fma(g1.w, w, C.y);\n"
        "                C.z = fma(tg_b[k], w, C.z);\n"
        "                T *= (1.0f - alpha);\n"
        "                last_c = base + k + 1u;\n"
        "                if (T < T_MIN) {\n"
        "                    done = true;\n"
        "                    break;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "\n"
        "        if (base + 256u < n_splats) {\n"
        "            bool sg_a = simd_any(!done);\n"
        "            if ((lid & 31u) == 0u) tg_alive[lid >> 5] = sg_a ? 1u : 0u;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint any_a = tg_alive[0] | tg_alive[1] | tg_alive[2] | tg_alive[3] |\n"
        "                         tg_alive[4] | tg_alive[5] | tg_alive[6] | tg_alive[7];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (any_a == 0u) break;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    if (inside) {\n"
        "        ulong pidx = ulong(py) * ulong(p.width) + ulong(px);\n"
        "        out_rgb[pidx] = packed_float3(fma(T, p.bg_r, C.x),\n"
        "                                      fma(T, p.bg_g, C.y),\n"
        "                                      fma(T, p.bg_b, C.z));\n"
        "        if (p.has_final_T != 0u) final_T[pidx] = T;\n"
        "        if (p.has_n_contrib != 0u) n_contrib[pidx] = last_c;\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Stage 4: Internal Gradient Zeroing & Back-to-Front Tile Backward\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "kernel void splat_zero_bwd_grads(\n"
        "    constant uint &n_gaussians [[buffer(0)]],\n"
        "    device float *d_rgb [[buffer(1)]],\n"
        "    device float *d_opacity [[buffer(2)]],\n"
        "    device float *d_mean2d [[buffer(3)]],\n"
        "    device float *d_conic [[buffer(4)]],\n"
        "    uint i [[thread_position_in_grid]]) {\n"
        "    if (i >= n_gaussians) return;\n"
        "    ulong i3 = ulong(i) * 3ul;\n"
        "    ulong i2 = ulong(i) * 2ul;\n"
        "    d_rgb[i3 + 0ul] = 0.0f;\n"
        "    d_rgb[i3 + 1ul] = 0.0f;\n"
        "    d_rgb[i3 + 2ul] = 0.0f;\n"
        "    d_opacity[i] = 0.0f;\n"
        "    d_mean2d[i2 + 0ul] = 0.0f;\n"
        "    d_mean2d[i2 + 1ul] = 0.0f;\n"
        "    d_conic[i3 + 0ul] = 0.0f;\n"
        "    d_conic[i3 + 1ul] = 0.0f;\n"
        "    d_conic[i3 + 2ul] = 0.0f;\n"
        "}\n"
        "\n"
        "static inline void atomic_add_f32(device atomic_uint *addr, float val) {\n"
        "    uint exp = atomic_load_explicit(addr, memory_order_relaxed);\n"
        "    bool ok = false;\n"
        "    do {\n"
        "        uint nxt = as_type<uint>(as_type<float>(exp) + val);\n"
        "        ok = atomic_compare_exchange_weak_explicit(\n"
        "            addr, &exp, nxt, memory_order_relaxed, memory_order_relaxed);\n"
        "    } while (!ok);\n"
        "}\n"
        "\n"
        "kernel void splat_raster_bwd(\n"
        "    constant RasterP &p [[buffer(0)]],\n"
        "    device const float2 *mean2d [[buffer(1)]],\n"
        "    device const packed_float3 *conic [[buffer(2)]],\n"
        "    device const packed_float3 *rgb [[buffer(3)]],\n"
        "    device const float *opacities [[buffer(4)]],\n"
        "    device const uint *sorted_vals [[buffer(5)]],\n"
        "    device const TileRange *tile_ranges [[buffer(6)]],\n"
        "    device const float *final_T [[buffer(7)]],\n"
        "    device const uint *n_contrib [[buffer(8)]],\n"
        "    device const packed_float3 *dL_dout [[buffer(9)]],\n"
        "    device atomic_uint *d_rgb [[buffer(10)]],\n"
        "    device atomic_uint *d_opacity [[buffer(11)]],\n"
        "    device atomic_uint *d_mean2d [[buffer(12)]],\n"
        "    device atomic_uint *d_conic [[buffer(13)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 ltid [[thread_position_in_threadgroup]]) {\n"
        "    uint tx = tgid.x;\n"
        "    uint ty = p.ty_start + tgid.y;\n"
        "    uint lx = ltid.x, ly = ltid.y;\n"
        "    uint lid = ly * 16u + lx;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint px = tx * 16u + lx;\n"
        "    uint py = ty * 16u + ly;\n"
        "    bool inside = (px < p.width && py < p.height);\n"
        "\n"
        "    uint tile_id = ty * p.gx + tx;\n"
        "    TileRange rng = tile_ranges[tile_id];\n"
        "    uint r_start = min(rng.start, p.max_isects);\n"
        "    uint r_end = min(rng.end, p.max_isects);\n"
        "    if (r_end <= r_start) return;\n"
        "    uint n_splats = r_end - r_start;\n"
        "\n"
        "    uint my_nc = 0u;\n"
        "    float T_cur = 1.0f;\n"
        "    float3 dL = float3(0.0f);\n"
        "    if (inside) {\n"
        "        ulong pidx = ulong(py) * ulong(p.width) + ulong(px);\n"
        "        my_nc = min(n_contrib[pidx], n_splats);\n"
        "        T_cur = final_T[pidx];\n"
        "        dL = float3(dL_dout[pidx]);\n"
        "    }\n"
        "\n"
        "    threadgroup uint tg_sg_max[8u];\n"
        "    uint sm = simd_max(my_nc);\n"
        "    if (ln == 0u) tg_sg_max[sg] = sm;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint tile_max = max(max(max(tg_sg_max[0], tg_sg_max[1]),\n"
        "                            max(tg_sg_max[2], tg_sg_max[3])),\n"
        "                        max(max(tg_sg_max[4], tg_sg_max[5]),\n"
        "                            max(tg_sg_max[6], tg_sg_max[7])));\n"
        "    if (tile_max == 0u) return;\n"
        "\n"
        "    float fx = float(px) + 0.5f;\n"
        "    float fy = float(py) + 0.5f;\n"
        "    float3 S = float3(p.bg_r, p.bg_g, p.bg_b);\n"
        "\n"
        "    threadgroup float4 tg_g0[256u];\n"
        "    threadgroup float4 tg_g1[256u];\n"
        "    threadgroup float  tg_b[256u];\n"
        "    threadgroup uint   tg_gid[256u];\n"
        "\n"
        "    for (uint batch_end = tile_max; batch_end > 0u; ) {\n"
        "        uint batch_cnt = min(256u, batch_end);\n"
        "        uint batch_start = batch_end - batch_cnt;\n"
        "        if (lid < batch_cnt) {\n"
        "            uint gid = sorted_vals[r_start + batch_start + lid];\n"
        "            tg_gid[lid] = gid;\n"
        "            if (gid < p.n_gaussians) {\n"
        "                float2 m = mean2d[gid];\n"
        "                packed_float3 cn = conic[gid];\n"
        "                packed_float3 col = rgb[gid];\n"
        "                float op = opacities[gid];\n"
        "                tg_g0[lid] = float4(m.x, m.y, cn.x, cn.y);\n"
        "                tg_g1[lid] = float4(cn.z, op, col.x, col.y);\n"
        "                tg_b[lid]  = col.z;\n"
        "            } else {\n"
        "                tg_g0[lid] = float4(0.0f);\n"
        "                tg_g1[lid] = float4(0.0f);\n"
        "                tg_b[lid]  = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        for (uint step = batch_cnt; step > 0u; step--) {\n"
        "            uint k = step - 1u;\n"
        "            uint local_idx = batch_start + k;\n"
        "            if (local_idx >= sm) continue;\n"
        "            float4 g0 = tg_g0[k];\n"
        "            float4 g1 = tg_g1[k];\n"
        "            float cb_col = tg_b[k];\n"
        "            uint gid = tg_gid[k];\n"
        "\n"
        "            bool act = (inside && local_idx < my_nc && gid < p.n_gaussians &&\n"
        "                        g1.y >= ALPHA_MIN);\n"
        "            float gr = 0.0f, gg = 0.0f, gb = 0.0f;\n"
        "            float gop = 0.0f, gu = 0.0f, gv = 0.0f;\n"
        "            float ga = 0.0f, gbc = 0.0f, gc = 0.0f;\n"
        "\n"
        "            if (act) {\n"
        "                float dx = fx - g0.x;\n"
        "                float dy = fy - g0.y;\n"
        "                float dx2 = dx * dx;\n"
        "                float dy2 = dy * dy;\n"
        "                float pwr = fma(-g0.w, dx * dy,\n"
        "                                -0.5f * fma(g0.z, dx2, g1.x * dy2));\n"
        "                if (pwr > 0.0f || (g1.y <= 1.0f && pwr < -5.56f)) {\n"
        "                    act = false;\n"
        "                } else {\n"
        "                    float G = exp(pwr);\n"
        "                    float raw_a = g1.y * G;\n"
        "                    float alpha = min(ALPHA_MAX, raw_a);\n"
        "                    if (alpha < ALPHA_MIN) {\n"
        "                        act = false;\n"
        "                    } else {\n"
        "                        float T_before = T_cur / (1.0f - alpha);\n"
        "                        T_cur = T_before;\n"
        "                        float w = T_before * alpha;\n"
        "                        gr = w * dL.x;\n"
        "                        gg = w * dL.y;\n"
        "                        gb = w * dL.z;\n"
        "                        float3 col = float3(g1.z, g1.w, cb_col);\n"
        "                        if (raw_a < ALPHA_MAX) {\n"
        "                            float dL_da = T_before * dot(dL, col - S);\n"
        "                            gop = dL_da * G;\n"
        "                            float dL_dp = dL_da * alpha;\n"
        "                            gu = dL_dp * fma(g0.z, dx, g0.w * dy);\n"
        "                            gv = dL_dp * fma(g0.w, dx, g1.x * dy);\n"
        "                            float mh_dp = -0.5f * dL_dp;\n"
        "                            ga = mh_dp * dx2;\n"
        "                            gbc = -dL_dp * dx * dy;\n"
        "                            gc = mh_dp * dy2;\n"
        "                        }\n"
        "                        S = fma(float3(alpha), col - S, S);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "\n"
        "            if (simd_any(act)) {\n"
        "                float s0 = simd_sum(gr),  s1 = simd_sum(gg),  s2 = simd_sum(gb);\n"
        "                float s3 = simd_sum(gop), s4 = simd_sum(gu),  s5 = simd_sum(gv);\n"
        "                float s6 = simd_sum(ga),  s7 = simd_sum(gbc), s8 = simd_sum(gc);\n"
        "                if (ln < 9u) {\n"
        "                    float v = (ln == 0u) ? s0 : (ln == 1u) ? s1 : (ln == 2u) ? s2 :\n"
        "                              (ln == 3u) ? s3 : (ln == 4u) ? s4 : (ln == 5u) ? s5 :\n"
        "                              (ln == 6u) ? s6 : (ln == 7u) ? s7 : s8;\n"
        "                    if (v != 0.0f) {\n"
        "                        device atomic_uint *dst =\n"
        "                            (ln < 3u) ? (d_rgb + ulong(gid) * 3ul + ln) :\n"
        "                            (ln == 3u) ? (d_opacity + gid) :\n"
        "                            (ln < 6u) ? (d_mean2d + ulong(gid) * 2ul + (ln - 4u)) :\n"
        "                                        (d_conic + ulong(gid) * 3ul + (ln - 6u));\n"
        "                        atomic_add_f32(dst, v);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "\n"
        "        batch_end = batch_start;\n"
        "        if (batch_end > 0u) {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-Device Cached Metal Libraries & Compute Pipeline States
// ---------------------------------------------------------------------------

typedef struct splat_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> pb_lib;
    id<MTLLibrary> ras_lib;

    id<MTLComputePipelineState> project_sh3;
    id<MTLComputePipelineState> project_gen;
    id<MTLComputePipelineState> scan_local_u32;
    id<MTLComputePipelineState> scan_chunks_u32;
    id<MTLComputePipelineState> scan_global_u32;
    id<MTLComputePipelineState> emit_isects;
    id<MTLComputePipelineState> rkv64_hist;
    id<MTLComputePipelineState> rkv64_scan_chunks;
    id<MTLComputePipelineState> rkv64_scan_global;
    id<MTLComputePipelineState> rkv64_scatter;
    id<MTLComputePipelineState> zero_ranges;
    id<MTLComputePipelineState> extract_ranges;
    id<MTLComputePipelineState> raster_fwd;
    id<MTLComputePipelineState> zero_bwd_grads;
    id<MTLComputePipelineState> raster_bwd;

    struct splat_gpu_cache *next;
} splat_gpu_cache;

static pthread_mutex_t g_splat_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static splat_gpu_cache *g_splat_cache_head = NULL;

static void clear_splat_cache(splat_gpu_cache *c)
{
    if (c == NULL) {
        return;
    }
    c->dev = nil;
    c->pb_lib = nil;
    c->ras_lib = nil;
    c->project_sh3 = nil;
    c->project_gen = nil;
    c->scan_local_u32 = nil;
    c->scan_chunks_u32 = nil;
    c->scan_global_u32 = nil;
    c->emit_isects = nil;
    c->rkv64_hist = nil;
    c->rkv64_scan_chunks = nil;
    c->rkv64_scan_global = nil;
    c->rkv64_scatter = nil;
    c->zero_ranges = nil;
    c->extract_ranges = nil;
    c->raster_fwd = nil;
    c->zero_bwd_grads = nil;
    c->raster_bwd = nil;
}

static id<MTLComputePipelineState> load_splat_pso(id<MTLDevice> dev,
                                                  id<MTLLibrary> lib,
                                                  const char *name, char *msg,
                                                  size_t msg_sz)
{
    NSString *fn_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (fn == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "missing Metal splat function %s", name);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msg_sz > 0u) {
        snprintf(msg, msg_sz, "Metal splat PSO %s failed: %s", name,
                 err != nil ? err.localizedDescription.UTF8String : "?");
    }
    return pso;
}

static splat_gpu_cache *get_splat_cache(id<MTLDevice> dev, char *msg,
                                        size_t msg_sz)
{
    pthread_mutex_lock(&g_splat_cache_lock);
    for (splat_gpu_cache *it = g_splat_cache_head; it != NULL; it = it->next) {
        if (it->dev == dev) {
            pthread_mutex_unlock(&g_splat_cache_lock);
            return it;
        }
    }

    splat_gpu_cache *node = (splat_gpu_cache *)calloc(1u, sizeof *node);
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of host memory for splat GPU cache");
        pthread_mutex_unlock(&g_splat_cache_lock);
        return NULL;
    }
    node->dev = dev;

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_2;

    NSError *err = nil;
    node->pb_lib = [dev newLibraryWithSource:splat_proj_bin_metal_source()
                                     options:opts
                                       error:&err];
    if (node->pb_lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal splat proj/bin compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String : "?");
        }
        clear_splat_cache(node);
        free(node);
        pthread_mutex_unlock(&g_splat_cache_lock);
        return NULL;
    }

    err = nil;
    node->ras_lib = [dev newLibraryWithSource:splat_raster_metal_source()
                                      options:opts
                                        error:&err];
    if (node->ras_lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal splat raster compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String : "?");
        }
        clear_splat_cache(node);
        free(node);
        pthread_mutex_unlock(&g_splat_cache_lock);
        return NULL;
    }

    int ok = 1;
#define LOAD_PSO(lib, field, fname)                                            \
    do {                                                                       \
        if (ok) {                                                              \
            node->field = load_splat_pso(dev, node->lib, fname, msg, msg_sz);  \
            if (node->field == nil) {                                          \
                ok = 0;                                                        \
            }                                                                  \
        }                                                                      \
    } while (0)

    LOAD_PSO(pb_lib, project_sh3, "splat_project_sh3");
    LOAD_PSO(pb_lib, project_gen, "splat_project_gen");
    LOAD_PSO(pb_lib, scan_local_u32, "splat_scan_local_u32");
    LOAD_PSO(pb_lib, scan_chunks_u32, "splat_scan_chunks_u32");
    LOAD_PSO(pb_lib, scan_global_u32, "splat_scan_global_u32");
    LOAD_PSO(pb_lib, emit_isects, "splat_emit_isects");
    LOAD_PSO(pb_lib, rkv64_hist, "splat_rkv64_hist");
    LOAD_PSO(pb_lib, rkv64_scan_chunks, "splat_rkv64_scan_chunks");
    LOAD_PSO(pb_lib, rkv64_scan_global, "splat_rkv64_scan_global");
    LOAD_PSO(pb_lib, rkv64_scatter, "splat_rkv64_scatter");
    LOAD_PSO(pb_lib, zero_ranges, "splat_zero_ranges");
    LOAD_PSO(pb_lib, extract_ranges, "splat_extract_ranges");
    LOAD_PSO(ras_lib, raster_fwd, "splat_raster_fwd");
    LOAD_PSO(ras_lib, zero_bwd_grads, "splat_zero_bwd_grads");
    LOAD_PSO(ras_lib, raster_bwd, "splat_raster_bwd");
#undef LOAD_PSO

    if (!ok) {
        clear_splat_cache(node);
        free(node);
        pthread_mutex_unlock(&g_splat_cache_lock);
        return NULL;
    }

    node->next = g_splat_cache_head;
    g_splat_cache_head = node;
    pthread_mutex_unlock(&g_splat_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Callbacks, Zero Races)
// ---------------------------------------------------------------------------

@interface BmSplatScratch : NSObject
@property(nonatomic, strong) id<MTLBuffer> privBuf;
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmSplatScratch
@end

@interface BmSplatScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmSplatScratch *> *_slots;
}
- (instancetype)init;
- (BmSplatScratch *)borrowForDevice:(id<MTLDevice>)dev bytes:(size_t)bytes;
- (void)recycle:(BmSplatScratch *)sc;
@end

@implementation BmSplatScratchPool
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

- (BmSplatScratch *)borrowForDevice:(id<MTLDevice>)dev bytes:(size_t)bytes
{
    BmSplatScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmSplatScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmSplatScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    if (bytes > 0u && (sc.privBuf == nil || sc.privBuf.length < bytes)) {
        size_t alloc_b = bytes < 4096u ? 4096u : bytes;
        sc.privBuf = [dev newBufferWithLength:alloc_b
                                      options:MTLResourceStorageModePrivate];
        if (sc.privBuf == nil) {
            return nil;
        }
    }
    return sc;
}

- (void)recycle:(BmSplatScratch *)sc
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
// Single-Source-of-Truth 256B-Aligned Scratch Layouts
// ---------------------------------------------------------------------------

typedef struct splat_bin_layout {
    uint32_t scan_tiles;
    uint32_t scan_chunks;
    uint32_t sort_tiles;
    uint32_t sort_chunks;
    uint32_t n_passes;
    size_t off_offsets;
    size_t off_tile_sums;
    size_t off_chunk_sums;
    size_t off_k_a;
    size_t off_k_b;
    size_t off_v_a;
    size_t off_v_b;
    size_t off_th;
    size_t off_cs;
    size_t off_sink_cnt;
    size_t off_sink_k;
    size_t off_sink_v;
    size_t total;
    int overflow;
} splat_bin_layout;

static int add_aligned_off(size_t *off, size_t elems, size_t elem_sz)
{
    if (elems > 0u && elem_sz > SPLAT_MAX_BYTES / elems) {
        return 0;
    }
    size_t b = align256(elems * elem_sz);
    if (b < elems * elem_sz || *off > SPLAT_MAX_BYTES - b) {
        return 0;
    }
    *off += b;
    return 1;
}

static splat_bin_layout make_bin_layout(uint32_t n_gaussians,
                                        uint32_t max_isects, uint32_t num_tiles)
{
    splat_bin_layout l;
    memset(&l, 0, sizeof l);
    uint32_t st = (n_gaussians + SPLAT_SCAN_TILE - 1u) / SPLAT_SCAN_TILE;
    if (st < 1u) st = 1u;
    uint32_t sc = (st + 255u) / 256u;
    if (sc < 1u) sc = 1u;

    uint32_t mmax = max_isects > 0u ? max_isects : 1u;
    uint32_t srt_t = (mmax + SPLAT_SORT_TILE - 1u) / SPLAT_SORT_TILE;
    if (srt_t < 1u) srt_t = 1u;
    uint32_t srt_c = (srt_t + SPLAT_SORT_TPC - 1u) / SPLAT_SORT_TPC;
    if (srt_c < 1u) srt_c = 1u;

    l.scan_tiles = st;
    l.scan_chunks = sc;
    l.sort_tiles = srt_t;
    l.sort_chunks = srt_c;
    l.n_passes = 4u + high_radix_passes(num_tiles);

    size_t off = 0u;
    int ok = 1;
    l.off_offsets = off;
    ok &= add_aligned_off(&off, n_gaussians, sizeof(uint32_t));
    l.off_tile_sums = off;
    ok &= add_aligned_off(&off, st, sizeof(uint32_t));
    l.off_chunk_sums = off;
    ok &= add_aligned_off(&off, sc, sizeof(uint32_t));
    l.off_k_a = off;
    ok &= add_aligned_off(&off, mmax, sizeof(uint64_t));
    l.off_k_b = off;
    ok &= add_aligned_off(&off, mmax, sizeof(uint64_t));
    l.off_v_a = off;
    ok &= add_aligned_off(&off, mmax, sizeof(uint32_t));
    l.off_v_b = off;
    ok &= add_aligned_off(&off, mmax, sizeof(uint32_t));
    l.off_th = off;
    ok &= add_aligned_off(&off, (size_t)srt_t * 256u, sizeof(uint32_t));
    l.off_cs = off;
    ok &= add_aligned_off(&off, (size_t)srt_c * 256u, sizeof(uint32_t));
    l.off_sink_cnt = off;
    ok &= add_aligned_off(&off, 1u, 256u);
    l.off_sink_k = off;
    ok &= add_aligned_off(&off, 1u, 256u);
    l.off_sink_v = off;
    ok &= add_aligned_off(&off, 1u, 256u);

    l.total = off;
    l.overflow = !ok;
    return l;
}

typedef struct splat_render_layout {
    splat_bin_layout bin;
    size_t off_mean2d;
    size_t off_conic;
    size_t off_rgb;
    size_t off_depths;
    size_t off_radii;
    size_t off_bboxes;
    size_t off_touched;
    size_t off_sorted_vals;
    size_t off_tile_ranges;
    size_t off_bin_base;
    size_t off_sink_T;
    size_t off_sink_nc;
    size_t total;
    int overflow;
} splat_render_layout;

static splat_render_layout make_render_layout(uint32_t N, uint32_t max_isects,
                                              uint32_t num_tiles)
{
    splat_render_layout r;
    memset(&r, 0, sizeof r);
    r.bin = make_bin_layout(N, max_isects, num_tiles);
    if (r.bin.overflow) {
        r.overflow = 1;
        return r;
    }
    uint32_t mmax = max_isects > 0u ? max_isects : 1u;
    size_t off = 0u;
    int ok = 1;
    r.off_mean2d = off;
    ok &= add_aligned_off(&off, N, BM_SPLAT_MEAN2D_BYTES);
    r.off_conic = off;
    ok &= add_aligned_off(&off, N, BM_SPLAT_CONIC_BYTES);
    r.off_rgb = off;
    ok &= add_aligned_off(&off, N, BM_SPLAT_RGB_BYTES);
    r.off_depths = off;
    ok &= add_aligned_off(&off, N, sizeof(float));
    r.off_radii = off;
    ok &= add_aligned_off(&off, N, sizeof(uint32_t));
    r.off_bboxes = off;
    ok &= add_aligned_off(&off, N, sizeof(bm_splat_tile_bbox));
    r.off_touched = off;
    ok &= add_aligned_off(&off, N, sizeof(uint32_t));
    r.off_sorted_vals = off;
    ok &= add_aligned_off(&off, mmax, sizeof(uint32_t));
    r.off_tile_ranges = off;
    ok &= add_aligned_off(&off, num_tiles, sizeof(bm_splat_tile_range));
    r.off_sink_T = off;
    ok &= add_aligned_off(&off, 1u, 256u);
    r.off_sink_nc = off;
    ok &= add_aligned_off(&off, 1u, 256u);
    r.off_bin_base = off;
    if (ok && r.bin.total <= SPLAT_MAX_BYTES - off) {
        off += r.bin.total;
    } else {
        ok = 0;
    }
    r.total = off;
    r.overflow = !ok;
    return r;
}

// ---------------------------------------------------------------------------
// bm_gpu_splat Handle, Spin-Wait, & Shape-Key-Aware 128B Hetero Tracker
// ---------------------------------------------------------------------------

typedef struct splat_hetero_track {
    uint64_t key;
    uint32_t calls;
    uint32_t gpu_ahead_streak;
    int recal;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double gpu_wake_ns;
} splat_hetero_track;

// Track slots: 0=project, 1=raster_fwd, 2=raster_bwd
#define SPLAT_TRACK_COUNT 3

struct bm_gpu_splat {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    bm_splat_mode mode;
    float pinned_split;

    splat_gpu_cache *cache;
    BmSplatScratch *exec_scratch;
    BmSplatScratchPool *encode_pool;

    // Read-only placeholder for NULL optional INPUT slots ONLY (never writable).
    id<MTLBuffer> ro_dummy_buf;
    // Host-readable shared buffer for 4-byte isect_count readbacks.
    id<MTLBuffer> shared_small;
    // Reusable host-side aligned scratch for HETERO backward CPU partial grads.
    void *cpu_tmp;
    size_t cpu_tmp_cap;

    splat_hetero_track track[SPLAT_TRACK_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_splat_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static splat_gpu_cache *lazy_cache_build(bm_gpu_splat *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    splat_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_splat_build_lock);
    if (c->cache == NULL) {
        splat_gpu_cache *built = get_splat_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    splat_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_splat_build_lock);
    return out;
}

static splat_gpu_cache *lazy_cache_get(const bm_gpu_splat *ctx_in)
{
    return lazy_cache_build((bm_gpu_splat *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_splat *eng, id<MTLCommandBuffer> cb,
                                 uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + SPLAT_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_splat *eng,
                                        id<MTLCommandBuffer> cb,
                                        double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        return BM_OK;
    }
    uint64_t sig = ++eng->signal;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    return wait_event_spin(eng, cb, sig);
}

static bm_status ensure_exec_scratch_locked(bm_gpu_splat *eng, size_t bytes)
{
    if (bytes == 0u) {
        return BM_OK;
    }
    if (eng->exec_scratch == nil) {
        eng->exec_scratch = [[BmSplatScratch alloc] init];
    }
    if (eng->exec_scratch.privBuf == nil ||
        eng->exec_scratch.privBuf.length < bytes) {
        size_t alloc_b = bytes < 4096u ? 4096u : bytes;
        eng->exec_scratch.privBuf =
            [eng->dev newBufferWithLength:alloc_b
                                  options:MTLResourceStorageModePrivate];
        if (eng->exec_scratch.privBuf == nil) {
            return BM_ERR_METAL;
        }
    }
    return BM_OK;
}

static bm_status ensure_cpu_tmp_locked(bm_gpu_splat *eng, size_t bytes)
{
    if (bytes == 0u) {
        return BM_OK;
    }
    if (eng->cpu_tmp == NULL || eng->cpu_tmp_cap < bytes) {
        size_t alloc_b = align256(bytes < 4096u ? 4096u : bytes);
        void *p = NULL;
        if (posix_memalign(&p, 128u, alloc_b) != 0 || p == NULL) {
            return BM_ERR_MEMORY;
        }
        free(eng->cpu_tmp);
        eng->cpu_tmp = p;
        eng->cpu_tmp_cap = alloc_b;
    }
    return BM_OK;
}

static double default_hetero_frac(int kind)
{
    if (kind == 0) return 0.72; // project (DRAM-bandwidth + SH)
    if (kind == 1) return 0.94; // raster_fwd (GPU ~10-15x faster than 10c NEON)
    return 0.80;                // raster_bwd (GPU ~4x faster than 10c NEON)
}

static uint32_t choose_split_aligned(const bm_gpu_splat *eng, int kind,
                                     uint64_t key, uint32_t total,
                                     uint32_t step)
{
    if (step == 0u) step = 1u;
    if (total <= step) return 0u;
    uint32_t min_g = step;
    uint32_t max_g = ((total - step) / step) * step;
    if (max_g < min_g) return 0u;

    double frac = (eng->pinned_split > 0.0f)
                      ? (double)eng->pinned_split
                      : ((eng->track[kind].key == key &&
                          eng->track[kind].gpu_frac > 0.0)
                             ? eng->track[kind].gpu_frac
                             : default_hetero_frac(kind));
    uint32_t g = (uint32_t)(frac * (double)total + 0.5);
    if (step > 1u) {
        g = ((g + step / 2u) / step) * step;
    }
    if (g < min_g) g = min_g;
    if (g > max_g) g = max_g;
    return g;
}

// Intersection-weighted 128B-aligned tile-row split using tile_ranges so
// perspective scene density (dense center vs sparse edges) never fools the
// adaptive GPU/CPU rate tracker.
static uint32_t choose_split_by_tile_work(
    const bm_gpu_splat *eng, int kind, uint64_t key, uint32_t gx, uint32_t gy,
    uint32_t max_isects, const bm_splat_tile_range *ranges, uint32_t step,
    double *total_work_out, double *gpu_work_out, double *cpu_work_out)
{
    if (step == 0u) step = 1u;
    if (gy <= step) {
        *total_work_out = (double)gy;
        *gpu_work_out = 0.0;
        *cpu_work_out = (double)gy;
        return 0u;
    }
    uint32_t min_g = step;
    uint32_t max_g = ((gy - step) / step) * step;
    if (max_g < min_g) {
        *total_work_out = (double)gy;
        *gpu_work_out = 0.0;
        *cpu_work_out = (double)gy;
        return 0u;
    }

    uint64_t pref[1025];
    pref[0] = 0ull;
    const uint64_t row_floor = (uint64_t)gx;
    for (uint32_t ty = 0u; ty < gy; ty++) {
        const bm_splat_tile_range *row = ranges + (size_t)ty * gx;
        uint64_t w = row_floor;
        for (uint32_t tx = 0u; tx < gx; tx++) {
            uint32_t s = row[tx].start < max_isects ? row[tx].start : max_isects;
            uint32_t e = row[tx].end < max_isects ? row[tx].end : max_isects;
            if (e > s) w += (uint64_t)(e - s);
        }
        pref[ty + 1u] = pref[ty] + w;
    }
    const double total_w = (double)pref[gy];
    double frac = (eng->pinned_split > 0.0f)
                      ? (double)eng->pinned_split
                      : ((eng->track[kind].key == key &&
                          eng->track[kind].gpu_frac > 0.0)
                             ? eng->track[kind].gpu_frac
                             : default_hetero_frac(kind));
    const double target = frac * total_w;
    uint32_t best_g = min_g;
    double best_diff = fabs((double)pref[min_g] - target);
    for (uint32_t g = min_g + step; g <= max_g; g += step) {
        double d = fabs((double)pref[g] - target);
        if (d < best_diff) {
            best_diff = d;
            best_g = g;
        }
    }
    *total_work_out = total_w;
    *gpu_work_out = (double)pref[best_g];
    *cpu_work_out = total_w - (double)pref[best_g];
    return best_g;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * SPLAT_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = SPLAT_HETERO_RATE_WEIGHT * cur +
                (1.0 - SPLAT_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > SPLAT_HETERO_OH_CAP_NS) return;
    double cur = (double)ns;
    if (*slot <= 0.0 || cur < (*slot) / SPLAT_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = SPLAT_HETERO_RATE_WEIGHT * cur +
                (1.0 - SPLAT_HETERO_RATE_WEIGHT) * (*slot);
    }
}

// Shape-key-aware calibration wait on calls 0..7 (and DVFS recalibration)
// for ALL BM_SPLAT_HETERO ops.
static inline int want_hetero_cal_wait(const bm_gpu_splat *eng, int kind,
                                       uint64_t key, const double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) return 1;
    return eng->pinned_split == 0.0f &&
           (eng->track[kind].key != key || eng->track[kind].calls < 5u ||
            eng->track[kind].recal != 0);
}

static void record_hetero_timing(bm_gpu_splat *eng, int kind, uint64_t key,
                                 double total_work, double gpu_work,
                                 double cpu_work, int had_ts,
                                 int gpu_already_done, id<MTLCommandBuffer> cb,
                                 uint64_t t_commit, uint64_t t_cpu0,
                                 uint64_t t_cpu1, uint64_t t_wake,
                                 double *gpu_ns_out)
{
    splat_hetero_track *tr = &eng->track[kind];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->gpu_ahead_streak = 0u;
        tr->recal = 0;
        tr->gpu_rate = 0.0;
        tr->cpu_rate = 0.0;
        tr->gpu_launch_ns = 0.0;
        tr->gpu_wake_ns = 0.0;
        tr->gpu_frac = default_hetero_frac(kind);
    }
    tr->calls++;
    uint64_t cpu_ns = t_cpu1 > t_cpu0 ? (t_cpu1 - t_cpu0) : 1ull;
    if (cpu_work > 0.0) {
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
    }
    if (had_ts) {
        tr->recal = 0;
        tr->gpu_ahead_streak = 0u;
        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        double gpu_ns_d = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        if (gpu_ns_out != NULL) {
            *gpu_ns_out = gpu_ns_d;
        }
        uint64_t gpu_ns = gpu_ns_d > 0.0 ? (uint64_t)(gpu_ns_d + 0.5) : 0ull;
        if (gpu_ns > 0ull && gpu_work > 0.0) {
            update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
            uint64_t gs_ns = host_sec_ns(gs);
            uint64_t ge_ns = host_sec_ns(ge);
            if (gs_ns > t_commit) {
                update_latency(&tr->gpu_launch_ns, gs_ns - t_commit);
            }
            // Only measure GPU wake latency when CPU actually waited on GPU.
            if (ge_ns >= t_cpu1 && t_wake > ge_ns) {
                update_latency(&tr->gpu_wake_ns, t_wake - ge_ns);
            }
        }
    } else if (gpu_already_done) {
        tr->gpu_ahead_streak++;
        if (tr->gpu_ahead_streak >= 3u &&
            (tr->calls < 32u || (tr->calls & 7u) == 0u)) {
            tr->recal = 1;
            tr->gpu_ahead_streak = 0u;
        }
    } else {
        tr->gpu_ahead_streak = 0u;
    }
    if (eng->pinned_split == 0.0f && total_work > 0.0 && tr->gpu_rate > 0.0 &&
        tr->cpu_rate > 0.0) {
        double oh = tr->gpu_launch_ns + tr->gpu_wake_ns;
        double num = total_work / tr->cpu_rate - oh;
        double den = (1.0 / tr->gpu_rate) + (1.0 / tr->cpu_rate);
        double f = (num / den) / total_work;
        if (f < SPLAT_HETERO_MIN_FRAC) f = SPLAT_HETERO_MIN_FRAC;
        if (f > SPLAT_HETERO_MAX_FRAC) f = SPLAT_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) > SPLAT_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
}

// ---------------------------------------------------------------------------
// Handle Lifecycle
// ---------------------------------------------------------------------------

bm_status bm_gpu_splat_create(void *device, void *queue, bm_splat_mode mode,
                              bm_gpu_splat **out, char *message,
                              size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_splat_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
    if (dev != nil && q != nil && q.device != dev) {
        set_msg(message, message_size, "queue device does not match device");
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
            set_msg(message, message_size, "failed to create Metal queue");
            return BM_ERR_METAL;
        }
    }


    id<MTLSharedEvent> ev = [dev newSharedEvent];
    id<MTLBuffer> ro_dummy =
        [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
    id<MTLBuffer> ssmall =
        [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
    BmSplatScratchPool *epool = [[BmSplatScratchPool alloc] init];
    if (ev == nil || ro_dummy == nil || ssmall == nil || epool == nil) {
        set_msg(message, message_size, "failed to allocate Metal splat state");
        return BM_ERR_METAL;
    }
    memset(ro_dummy.contents, 0, 256u);
    memset(ssmall.contents, 0, 256u);

    bm_gpu_splat *eng = (bm_gpu_splat *)calloc(1u, sizeof *eng);
    if (eng == NULL) {
        set_msg(message, message_size, "out of host memory");
        return BM_ERR_MEMORY;
    }
    eng->dev = dev;
    eng->queue = q;
    eng->event = ev;
    eng->signal = 0ull;
    eng->mode = mode;
    eng->pinned_split = 0.0f;
    eng->encode_pool = epool;
    eng->ro_dummy_buf = ro_dummy;
    eng->shared_small = ssmall;
    pthread_mutex_init(&eng->lock, NULL);

    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_SPLAT_CPU && mode != BM_SPLAT_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_splat_free(eng);
        return BM_ERR_METAL;
    }
    *out = eng;
    return BM_OK;
}

void bm_gpu_splat_free(bm_gpu_splat *eng)
{
    if (eng == NULL) {
        return;
    }
    pthread_mutex_destroy(&eng->lock);
    free(eng->cpu_tmp);
    eng->cpu_tmp = NULL;
    eng->cpu_tmp_cap = 0u;
    eng->exec_scratch = nil;
    eng->encode_pool = nil;
    eng->ro_dummy_buf = nil;
    eng->shared_small = nil;
    eng->event = nil;
    eng->queue = nil;
    eng->dev = nil;
    free(eng);
}

bm_status bm_gpu_splat_set_split(bm_gpu_splat *eng, float gpu_frac)
{
    if (eng == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    eng->pinned_split = gpu_frac;
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Validation Helpers (Shared Between _encode and Blocking APIs)
// ---------------------------------------------------------------------------

static bm_status validate_project_bufs(const bm_splat_project_desc *desc,
                                       const bm_splat_project_gpu_bufs *b,
                                       int *any_priv_out)
{
    if (b == NULL) return BM_ERR_ARG;
    const size_t N = desc->n_gaussians;
    const size_t K = bm_splat_sh_basis_count(desc->sh_degree);

    id<MTLBuffer> in_b[5] = {
        (__bridge id<MTLBuffer>)b->means3d,
        (__bridge id<MTLBuffer>)b->quats,
        (__bridge id<MTLBuffer>)b->scales,
        (__bridge id<MTLBuffer>)b->opacities,
        (__bridge id<MTLBuffer>)b->sh_coeffs,
    };
    const size_t in_o[5] = {b->means3d_off, b->quats_off, b->scales_off,
                            b->opacities_off, b->sh_coeffs_off};
    const size_t in_l[5] = {N * 12u, N * 16u, N * 12u, N * 4u, N * K * 12u};

    id<MTLBuffer> out_b[7] = {
        (__bridge id<MTLBuffer>)b->mean2d,
        (__bridge id<MTLBuffer>)b->conic,
        (__bridge id<MTLBuffer>)b->rgb,
        (__bridge id<MTLBuffer>)b->depths,
        (__bridge id<MTLBuffer>)b->radii,
        (__bridge id<MTLBuffer>)b->tile_bboxes,
        (__bridge id<MTLBuffer>)b->tiles_touched,
    };
    const size_t out_o[7] = {b->mean2d_off,      b->conic_off,
                             b->rgb_off,         b->depths_off,
                             b->radii_off,       b->tile_bboxes_off,
                             b->tiles_touched_off};
    const size_t out_l[7] = {N * 8u, N * 12u, N * 12u, N * 4u,
                             N * 4u, N * 16u, N * 4u};

    int priv = 0;
    for (int i = 0; i < 5; i++) {
        if (!check_range(in_b[i], in_o[i], in_l[i], 4u)) return BM_ERR_ARG;
        if (is_private_buf(in_b[i])) priv = 1;
    }
    for (int o = 0; o < 7; o++) {
        if (!check_range(out_b[o], out_o[o], out_l[o], 4u)) return BM_ERR_ARG;
        if (is_private_buf(out_b[o])) priv = 1;
    }
    for (int o = 0; o < 7; o++) {
        for (int i = 0; i < 5; i++) {
            if (bufs_overlap(out_b[o], out_o[o], out_l[o], in_b[i], in_o[i],
                             in_l[i])) {
                return BM_ERR_ARG;
            }
        }
        for (int o2 = o + 1; o2 < 7; o2++) {
            if (bufs_overlap(out_b[o], out_o[o], out_l[o], out_b[o2], out_o[o2],
                             out_l[o2])) {
                return BM_ERR_ARG;
            }
        }
    }
    if (any_priv_out != NULL) *any_priv_out = priv;
    return BM_OK;
}

static bm_status validate_bin_sort_bufs(const bm_splat_bin_sort_desc *desc,
                                        const bm_splat_bin_sort_gpu_bufs *b,
                                        int *any_priv_out)
{
    if (b == NULL) return BM_ERR_ARG;
    const size_t N = desc->n_gaussians;
    const size_t nt = bm_splat_num_tiles(desc->width, desc->height);

    id<MTLBuffer> in_b[3] = {
        (__bridge id<MTLBuffer>)b->depths,
        (__bridge id<MTLBuffer>)b->tile_bboxes,
        (__bridge id<MTLBuffer>)b->tiles_touched,
    };
    const size_t in_o[3] = {b->depths_off, b->tile_bboxes_off,
                            b->tiles_touched_off};
    const size_t in_l[3] = {N * 4u, N * sizeof(bm_splat_tile_bbox), N * 4u};

    id<MTLBuffer> sk = (__bridge id<MTLBuffer>)b->sorted_keys;
    id<MTLBuffer> sv = (__bridge id<MTLBuffer>)b->sorted_vals;
    id<MTLBuffer> tr = (__bridge id<MTLBuffer>)b->tile_ranges;
    id<MTLBuffer> ic = (__bridge id<MTLBuffer>)b->isect_count;

    const size_t sk_l = (size_t)desc->max_isects * sizeof(uint64_t);
    const size_t sv_l = (size_t)desc->max_isects * sizeof(uint32_t);
    const size_t tr_l = nt * sizeof(bm_splat_tile_range);
    const size_t ic_l = BM_SPLAT_COUNT_U32_BYTES;

    int priv = 0;
    for (int i = 0; i < 3; i++) {
        if (!check_range(in_b[i], in_o[i], in_l[i], 4u)) return BM_ERR_ARG;
        if (is_private_buf(in_b[i])) priv = 1;
    }
    if (sk != nil && desc->max_isects > 0u) {
        if (!check_range(sk, b->sorted_keys_off, sk_l, 8u)) return BM_ERR_ARG;
        if (is_private_buf(sk)) priv = 1;
    } else if (sk != nil && (b->sorted_keys_off % 8u) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->max_isects > 0u) {
        if (!check_range(sv, b->sorted_vals_off, sv_l, 4u)) return BM_ERR_ARG;
        if (is_private_buf(sv)) priv = 1;
    } else if (sv != nil && is_private_buf(sv)) {
        priv = 1;
    }
    if (!check_range(tr, b->tile_ranges_off, tr_l, 4u)) return BM_ERR_ARG;
    if (is_private_buf(tr)) priv = 1;
    if (ic != nil) {
        if (!check_range(ic, b->isect_count_off, ic_l, 4u)) return BM_ERR_ARG;
        if (is_private_buf(ic)) priv = 1;
    }

    id<MTLBuffer> out_b[4] = {sk, sv, tr, ic};
    const size_t out_o[4] = {b->sorted_keys_off, b->sorted_vals_off,
                             b->tile_ranges_off, b->isect_count_off};
    const size_t out_l[4] = {(sk != nil && desc->max_isects > 0u) ? sk_l : 0u,
                             (sv != nil && desc->max_isects > 0u) ? sv_l : 0u,
                             tr_l, ic != nil ? ic_l : 0u};
    for (int o = 0; o < 4; o++) {
        for (int i = 0; i < 3; i++) {
            if (bufs_overlap(out_b[o], out_o[o], out_l[o], in_b[i], in_o[i],
                             in_l[i])) {
                return BM_ERR_ARG;
            }
        }
        for (int o2 = o + 1; o2 < 4; o2++) {
            if (bufs_overlap(out_b[o], out_o[o], out_l[o], out_b[o2], out_o[o2],
                             out_l[o2])) {
                return BM_ERR_ARG;
            }
        }
    }
    if (any_priv_out != NULL) *any_priv_out = priv;
    return BM_OK;
}

static bm_status validate_raster_fwd_bufs(
    const bm_splat_raster_desc *desc, const bm_splat_raster_fwd_gpu_bufs *b,
    int *any_priv_out)
{
    if (b == NULL) return BM_ERR_ARG;
    const size_t N = desc->n_gaussians;
    const size_t pix = (size_t)desc->width * (size_t)desc->height;
    const size_t nt = bm_splat_num_tiles(desc->width, desc->height);

    id<MTLBuffer> in_b[6] = {
        (__bridge id<MTLBuffer>)b->mean2d,
        (__bridge id<MTLBuffer>)b->conic,
        (__bridge id<MTLBuffer>)b->rgb,
        (__bridge id<MTLBuffer>)b->opacities,
        (__bridge id<MTLBuffer>)b->sorted_vals,
        (__bridge id<MTLBuffer>)b->tile_ranges,
    };
    const size_t in_o[6] = {b->mean2d_off,      b->conic_off,
                            b->rgb_off,         b->opacities_off,
                            b->sorted_vals_off, b->tile_ranges_off};
    const size_t in_l[6] = {
        N * 8u, N * 12u, N * 12u, N * 4u,
        desc->n_isects > 0u ? (size_t)desc->n_isects * 4u : 0u,
        nt * sizeof(bm_splat_tile_range)};

    id<MTLBuffer> out_b[3] = {
        (__bridge id<MTLBuffer>)b->out_rgb,
        (__bridge id<MTLBuffer>)b->final_T,
        (__bridge id<MTLBuffer>)b->n_contrib,
    };
    const size_t out_o[3] = {b->out_rgb_off, b->final_T_off, b->n_contrib_off};
    const size_t out_l[3] = {pix * 12u, out_b[1] != nil ? pix * 4u : 0u,
                             out_b[2] != nil ? pix * 4u : 0u};

    int priv = 0;
    for (int i = 0; i < 6; i++) {
        if (i == 4 && desc->n_isects == 0u) {
            if (in_b[i] != nil && is_private_buf(in_b[i])) priv = 1;
            continue;
        }
        if (!check_range(in_b[i], in_o[i], in_l[i], 4u)) return BM_ERR_ARG;
        if (is_private_buf(in_b[i])) priv = 1;
    }
    if (!check_range(out_b[0], out_o[0], out_l[0], 4u)) return BM_ERR_ARG;
    if (is_private_buf(out_b[0])) priv = 1;
    for (int o = 1; o < 3; o++) {
        if (out_b[o] != nil) {
            if (!check_range(out_b[o], out_o[o], out_l[o], 4u)) {
                return BM_ERR_ARG;
            }
            if (is_private_buf(out_b[o])) priv = 1;
        }
    }
    for (int o = 0; o < 3; o++) {
        for (int i = 0; i < 6; i++) {
            if (bufs_overlap(out_b[o], out_o[o], out_l[o], in_b[i], in_o[i],
                             in_l[i])) {
                return BM_ERR_ARG;
            }
        }
        for (int o2 = o + 1; o2 < 3; o2++) {
            if (bufs_overlap(out_b[o], out_o[o], out_l[o], out_b[o2], out_o[o2],
                             out_l[o2])) {
                return BM_ERR_ARG;
            }
        }
    }
    if (any_priv_out != NULL) *any_priv_out = priv;
    return BM_OK;
}

static bm_status validate_raster_bwd_bufs(
    const bm_splat_raster_desc *desc, const bm_splat_raster_bwd_gpu_bufs *b,
    int *any_priv_out)
{
    if (b == NULL) return BM_ERR_ARG;
    const size_t N = desc->n_gaussians;
    const size_t pix = (size_t)desc->width * (size_t)desc->height;
    const size_t nt = bm_splat_num_tiles(desc->width, desc->height);

    id<MTLBuffer> in_b[9] = {
        (__bridge id<MTLBuffer>)b->mean2d,
        (__bridge id<MTLBuffer>)b->conic,
        (__bridge id<MTLBuffer>)b->rgb,
        (__bridge id<MTLBuffer>)b->opacities,
        (__bridge id<MTLBuffer>)b->sorted_vals,
        (__bridge id<MTLBuffer>)b->tile_ranges,
        (__bridge id<MTLBuffer>)b->final_T,
        (__bridge id<MTLBuffer>)b->n_contrib,
        (__bridge id<MTLBuffer>)b->dL_dout,
    };
    const size_t in_o[9] = {b->mean2d_off,      b->conic_off,
                            b->rgb_off,         b->opacities_off,
                            b->sorted_vals_off, b->tile_ranges_off,
                            b->final_T_off,     b->n_contrib_off,
                            b->dL_dout_off};
    const size_t in_l[9] = {
        N * 8u, N * 12u, N * 12u, N * 4u,
        desc->n_isects > 0u ? (size_t)desc->n_isects * 4u : 0u,
        nt * sizeof(bm_splat_tile_range), pix * 4u, pix * 4u, pix * 12u};

    id<MTLBuffer> out_b[4] = {
        (__bridge id<MTLBuffer>)b->d_rgb,
        (__bridge id<MTLBuffer>)b->d_opacity,
        (__bridge id<MTLBuffer>)b->d_mean2d,
        (__bridge id<MTLBuffer>)b->d_conic,
    };
    const size_t out_o[4] = {b->d_rgb_off, b->d_opacity_off, b->d_mean2d_off,
                             b->d_conic_off};
    const size_t out_l[4] = {N * 12u, N * 4u, N * 8u, N * 12u};

    int priv = 0;
    for (int i = 0; i < 9; i++) {
        if (i == 4 && desc->n_isects == 0u) {
            if (in_b[i] != nil && is_private_buf(in_b[i])) priv = 1;
            continue;
        }
        if (!check_range(in_b[i], in_o[i], in_l[i], 4u)) return BM_ERR_ARG;
        if (is_private_buf(in_b[i])) priv = 1;
    }
    for (int o = 0; o < 4; o++) {
        if (!check_range(out_b[o], out_o[o], out_l[o], 4u)) return BM_ERR_ARG;
        if (is_private_buf(out_b[o])) priv = 1;
    }
    for (int o = 0; o < 4; o++) {
        for (int i = 0; i < 9; i++) {
            if (bufs_overlap(out_b[o], out_o[o], out_l[o], in_b[i], in_o[i],
                             in_l[i])) {
                return BM_ERR_ARG;
            }
        }
        for (int o2 = o + 1; o2 < 4; o2++) {
            if (bufs_overlap(out_b[o], out_o[o], out_l[o], out_b[o2], out_o[o2],
                             out_l[o2])) {
                return BM_ERR_ARG;
            }
        }
    }
    if (any_priv_out != NULL) *any_priv_out = priv;
    return BM_OK;
}

static bm_status validate_render_bufs(const bm_splat_render_desc *desc,
                                      const bm_splat_render_gpu_bufs *b,
                                      int *any_priv_out)
{
    if (b == NULL) return BM_ERR_ARG;
    const size_t N = desc->n_gaussians;
    const size_t K = bm_splat_sh_basis_count(desc->sh_degree);
    const size_t pix = (size_t)desc->cam.width * (size_t)desc->cam.height;

    id<MTLBuffer> in_b[5] = {
        (__bridge id<MTLBuffer>)b->means3d,
        (__bridge id<MTLBuffer>)b->quats,
        (__bridge id<MTLBuffer>)b->scales,
        (__bridge id<MTLBuffer>)b->opacities,
        (__bridge id<MTLBuffer>)b->sh_coeffs,
    };
    const size_t in_o[5] = {b->means3d_off, b->quats_off, b->scales_off,
                            b->opacities_off, b->sh_coeffs_off};
    const size_t in_l[5] = {N * 12u, N * 16u, N * 12u, N * 4u, N * K * 12u};

    id<MTLBuffer> out_b[3] = {
        (__bridge id<MTLBuffer>)b->out_rgb,
        (__bridge id<MTLBuffer>)b->final_T,
        (__bridge id<MTLBuffer>)b->n_contrib,
    };
    const size_t out_o[3] = {b->out_rgb_off, b->final_T_off, b->n_contrib_off};
    const size_t out_l[3] = {pix * 12u, out_b[1] != nil ? pix * 4u : 0u,
                             out_b[2] != nil ? pix * 4u : 0u};

    int priv = 0;
    for (int i = 0; i < 5; i++) {
        if (!check_range(in_b[i], in_o[i], in_l[i], 4u)) return BM_ERR_ARG;
        if (is_private_buf(in_b[i])) priv = 1;
    }
    if (!check_range(out_b[0], out_o[0], out_l[0], 4u)) return BM_ERR_ARG;
    if (is_private_buf(out_b[0])) priv = 1;
    for (int o = 1; o < 3; o++) {
        if (out_b[o] != nil) {
            if (!check_range(out_b[o], out_o[o], out_l[o], 4u)) {
                return BM_ERR_ARG;
            }
            if (is_private_buf(out_b[o])) priv = 1;
        }
    }
    for (int o = 0; o < 3; o++) {
        for (int i = 0; i < 5; i++) {
            if (bufs_overlap(out_b[o], out_o[o], out_l[o], in_b[i], in_o[i],
                             in_l[i])) {
                return BM_ERR_ARG;
            }
        }
        for (int o2 = o + 1; o2 < 3; o2++) {
            if (bufs_overlap(out_b[o], out_o[o], out_l[o], out_b[o2], out_o[o2],
                             out_l[o2])) {
                return BM_ERR_ARG;
            }
        }
    }
    if (any_priv_out != NULL) *any_priv_out = priv;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal GPU Stage Encoders (Called Inside an Open Compute Encoder or CB)
// ---------------------------------------------------------------------------

static bm_status encode_project_into(
    bm_gpu_splat *eng, id<MTLComputeCommandEncoder> enc,
    const bm_splat_project_desc *desc, const bm_splat_project_gpu_bufs *b,
    uint32_t g_start, uint32_t g_end)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (g_start >= g_end) return BM_OK;
    id<MTLComputePipelineState> pso =
        (desc->sh_degree == 3u) ? lazy_cache_get(eng)->project_sh3
                                : lazy_cache_get(eng)->project_gen;
    uint32_t max_tg = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    if (max_tg == 0u) return BM_ERR_UNSUPPORTED;
    uint32_t tg = 256u;
    if (tg > max_tg) tg = max_tg;

    const float *V = desc->cam.view;
    gpu_proj_params pp;
    memset(&pp, 0, sizeof pp);
    memcpy(pp.view, V, sizeof pp.view);
    pp.fx = desc->cam.fx;
    pp.fy = desc->cam.fy;
    pp.cx = desc->cam.cx;
    pp.cy = desc->cam.cy;
    pp.near_z = desc->cam.near_z;
    pp.lim_x_tan = 1.3f * (0.5f * (float)desc->cam.width / desc->cam.fx);
    pp.lim_y_tan = 1.3f * (0.5f * (float)desc->cam.height / desc->cam.fy);
    pp.max_r = (float)(desc->cam.width + desc->cam.height);
    pp.cam_x = -(V[0] * V[3] + V[4] * V[7] + V[8] * V[11]);
    pp.cam_y = -(V[1] * V[3] + V[5] * V[7] + V[9] * V[11]);
    pp.cam_z = -(V[2] * V[3] + V[6] * V[7] + V[10] * V[11]);
    pp.g_start = g_start;
    pp.g_end = g_end;
    pp.sh_degree = desc->sh_degree;
    pp.sh_k = bm_splat_sh_basis_count(desc->sh_degree);
    pp.gx = bm_splat_grid_x(desc->cam.width);
    pp.gy = bm_splat_grid_y(desc->cam.height);

    uint32_t count = g_end - g_start;
    [enc setComputePipelineState:pso];
    [enc setBytes:&pp length:sizeof pp atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->means3d
            offset:b->means3d_off
           atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->quats
            offset:b->quats_off
           atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->scales
            offset:b->scales_off
           atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->opacities
            offset:b->opacities_off
           atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->sh_coeffs
            offset:b->sh_coeffs_off
           atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->mean2d
            offset:b->mean2d_off
           atIndex:6];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->conic
            offset:b->conic_off
           atIndex:7];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->rgb
            offset:b->rgb_off
           atIndex:8];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->depths
            offset:b->depths_off
           atIndex:9];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->radii
            offset:b->radii_off
           atIndex:10];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->tile_bboxes
            offset:b->tile_bboxes_off
           atIndex:11];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->tiles_touched
            offset:b->tiles_touched_off
           atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake((count + tg - 1u) / tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    return BM_OK;
}

static bm_status check_bin_sort_psos(bm_gpu_splat *eng)
{
    if (!pso_supports_tg(lazy_cache_get(eng)->scan_local_u32, 256u) ||
        !pso_supports_tg(lazy_cache_get(eng)->scan_chunks_u32, 256u) ||
        !pso_supports_tg(lazy_cache_get(eng)->scan_global_u32, 256u) ||
        !pso_supports_tg(lazy_cache_get(eng)->emit_isects, 256u) ||
        !pso_supports_tg(lazy_cache_get(eng)->rkv64_hist, 256u) ||
        !pso_supports_tg(lazy_cache_get(eng)->rkv64_scan_chunks, 256u) ||
        !pso_supports_tg(lazy_cache_get(eng)->rkv64_scan_global, 256u) ||
        !pso_supports_tg(lazy_cache_get(eng)->rkv64_scatter, 256u) ||
        !pso_supports_tg(lazy_cache_get(eng)->zero_ranges, 256u) ||
        !pso_supports_tg(lazy_cache_get(eng)->extract_ranges, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static void encode_bin_sort_into(bm_gpu_splat *eng,
                                 id<MTLComputeCommandEncoder> enc,
                                 const bm_splat_bin_sort_desc *desc,
                                 const bm_splat_bin_sort_gpu_bufs *b,
                                 id<MTLBuffer> scratch_buf, size_t scratch_base,
                                 const splat_bin_layout *lay)
{
    const uint32_t gx = bm_splat_grid_x(desc->width);
    const uint32_t gy = bm_splat_grid_y(desc->height);
    const uint32_t num_tiles = gx * gy;

    id<MTLBuffer> ic_b = (b->isect_count != NULL)
                             ? (__bridge id<MTLBuffer>)b->isect_count
                             : scratch_buf;
    size_t ic_o = (b->isect_count != NULL)
                      ? b->isect_count_off
                      : (scratch_base + lay->off_sink_cnt);

    gpu_bin_params bp = {
        .n_gaussians = desc->n_gaussians,
        .gx = gx,
        .gy = gy,
        .num_tiles = num_tiles,
        .max_isects = desc->max_isects,
        .scan_tiles = lay->scan_tiles,
        .scan_chunks = lay->scan_chunks,
        .sort_tiles = lay->sort_tiles,
        .sort_chunks = lay->sort_chunks,
        .sort_tpc = SPLAT_SORT_TPC,
        .sort_shift = 0u,
        .write_keys = 1u,
    };

    // 1. Always zero tile_ranges so empty / overflow scenes stay clean.
    [enc setComputePipelineState:lazy_cache_get(eng)->zero_ranges];
    [enc setBytes:&bp length:sizeof bp atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->tile_ranges
            offset:b->tile_ranges_off
           atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake((num_tiles + 255u) / 256u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // 2. Two-level exclusive scan of tiles_touched -> offsets + total M.
    [enc setComputePipelineState:lazy_cache_get(eng)->scan_local_u32];
    [enc setBytes:&bp length:sizeof bp atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->tiles_touched
            offset:b->tiles_touched_off
           atIndex:1];
    [enc setBuffer:scratch_buf
            offset:scratch_base + lay->off_offsets
           atIndex:2];
    [enc setBuffer:scratch_buf
            offset:scratch_base + lay->off_tile_sums
           atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(lay->scan_tiles, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:lazy_cache_get(eng)->scan_chunks_u32];
    [enc setBytes:&bp length:sizeof bp atIndex:0];
    [enc setBuffer:scratch_buf
            offset:scratch_base + lay->off_tile_sums
           atIndex:1];
    [enc setBuffer:scratch_buf
            offset:scratch_base + lay->off_chunk_sums
           atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(lay->scan_chunks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:lazy_cache_get(eng)->scan_global_u32];
    [enc setBytes:&bp length:sizeof bp atIndex:0];
    [enc setBuffer:scratch_buf
            offset:scratch_base + lay->off_chunk_sums
           atIndex:1];
    [enc setBuffer:ic_b offset:ic_o atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (desc->max_isects == 0u) {
        return;
    }

    // 3. Emit (key, val) pairs into scratch (k_a, v_a).
    [enc setComputePipelineState:lazy_cache_get(eng)->emit_isects];
    [enc setBytes:&bp length:sizeof bp atIndex:0];
    [enc setBuffer:ic_b offset:ic_o atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->depths
            offset:b->depths_off
           atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->tile_bboxes
            offset:b->tile_bboxes_off
           atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->tiles_touched
            offset:b->tiles_touched_off
           atIndex:4];
    [enc setBuffer:scratch_buf
            offset:scratch_base + lay->off_offsets
           atIndex:5];
    [enc setBuffer:scratch_buf
            offset:scratch_base + lay->off_tile_sums
           atIndex:6];
    [enc setBuffer:scratch_buf
            offset:scratch_base + lay->off_chunk_sums
           atIndex:7];
    [enc setBuffer:scratch_buf
            offset:scratch_base + lay->off_k_a
           atIndex:8];
    [enc setBuffer:scratch_buf
            offset:scratch_base + lay->off_v_a
           atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake((desc->n_gaussians + 255u) / 256u, 1u,
                                          1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // 4. Exact n_passes 8-bit stable LSD radix sort (final pass lands directly
    //    in caller's sorted_vals and optional sorted_keys).
    id<MTLBuffer> cur_kb = scratch_buf;
    size_t cur_ko = scratch_base + lay->off_k_a;
    id<MTLBuffer> cur_vb = scratch_buf;
    size_t cur_vo = scratch_base + lay->off_v_a;
    id<MTLBuffer> alt_kb = scratch_buf;
    size_t alt_ko = scratch_base + lay->off_k_b;
    id<MTLBuffer> alt_vb = scratch_buf;
    size_t alt_vo = scratch_base + lay->off_v_b;

    id<MTLBuffer> final_kb = (b->sorted_keys != NULL)
                                 ? (__bridge id<MTLBuffer>)b->sorted_keys
                                 : alt_kb;
    size_t final_ko = (b->sorted_keys != NULL) ? b->sorted_keys_off : alt_ko;
    id<MTLBuffer> final_vb = (__bridge id<MTLBuffer>)b->sorted_vals;
    size_t final_vo = b->sorted_vals_off;

    for (uint32_t pass = 0u; pass < lay->n_passes; pass++) {
        int is_last = (pass + 1u == lay->n_passes);
        bp.sort_shift = pass * 8u;
        bp.write_keys = 1u;

        id<MTLBuffer> dst_kb = is_last ? final_kb : alt_kb;
        size_t dst_ko = is_last ? final_ko : alt_ko;
        if (is_last && b->sorted_keys == NULL) {
            // Keep final sorted keys in alternate scratch slot for range pass.
            dst_kb = alt_kb;
            dst_ko = alt_ko;
        }
        id<MTLBuffer> dst_vb = is_last ? final_vb : alt_vb;
        size_t dst_vo = is_last ? final_vo : alt_vo;

        [enc setComputePipelineState:lazy_cache_get(eng)->rkv64_hist];
        [enc setBytes:&bp length:sizeof bp atIndex:0];
        [enc setBuffer:ic_b offset:ic_o atIndex:1];
        [enc setBuffer:cur_kb offset:cur_ko atIndex:2];
        [enc setBuffer:scratch_buf
                offset:scratch_base + lay->off_th
               atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(lay->sort_tiles, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:lazy_cache_get(eng)->rkv64_scan_chunks];
        [enc setBytes:&bp length:sizeof bp atIndex:0];
        [enc setBuffer:ic_b offset:ic_o atIndex:1];
        [enc setBuffer:scratch_buf
                offset:scratch_base + lay->off_th
               atIndex:2];
        [enc setBuffer:scratch_buf
                offset:scratch_base + lay->off_cs
               atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(lay->sort_chunks, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:lazy_cache_get(eng)->rkv64_scan_global];
        [enc setBytes:&bp length:sizeof bp atIndex:0];
        [enc setBuffer:ic_b offset:ic_o atIndex:1];
        [enc setBuffer:scratch_buf
                offset:scratch_base + lay->off_cs
               atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:lazy_cache_get(eng)->rkv64_scatter];
        [enc setBytes:&bp length:sizeof bp atIndex:0];
        [enc setBuffer:ic_b offset:ic_o atIndex:1];
        [enc setBuffer:cur_kb offset:cur_ko atIndex:2];
        [enc setBuffer:cur_vb offset:cur_vo atIndex:3];
        [enc setBuffer:scratch_buf
                offset:scratch_base + lay->off_th
               atIndex:4];
        [enc setBuffer:scratch_buf
                offset:scratch_base + lay->off_cs
               atIndex:5];
        [enc setBuffer:dst_kb offset:dst_ko atIndex:6];
        [enc setBuffer:dst_vb offset:dst_vo atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(lay->sort_tiles, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        id<MTLBuffer> tkb = cur_kb;
        size_t tko = cur_ko;
        cur_kb = dst_kb;
        cur_ko = dst_ko;
        alt_kb = tkb;
        alt_ko = tko;

        id<MTLBuffer> tvb = cur_vb;
        size_t tvo = cur_vo;
        cur_vb = dst_vb;
        cur_vo = dst_vo;
        alt_vb = tvb;
        alt_vo = tvo;
    }

    // 5. Extract exact [start, end) tile ranges from final sorted keys.
    [enc setComputePipelineState:lazy_cache_get(eng)->extract_ranges];
    [enc setBytes:&bp length:sizeof bp atIndex:0];
    [enc setBuffer:ic_b offset:ic_o atIndex:1];
    [enc setBuffer:cur_kb offset:cur_ko atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->tile_ranges
            offset:b->tile_ranges_off
           atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((desc->max_isects + 255u) / 256u, 1u,
                                          1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static bm_status encode_raster_fwd_into(
    bm_gpu_splat *eng, id<MTLComputeCommandEncoder> enc,
    const bm_splat_raster_desc *desc, const bm_splat_raster_fwd_gpu_bufs *b,
    id<MTLBuffer> sink_buf, size_t sink_T_off, size_t sink_nc_off,
    uint32_t ty_start, uint32_t ty_end)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (ty_start >= ty_end) return BM_OK;
    if (!pso_supports_tg(lazy_cache_get(eng)->raster_fwd, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint32_t gx = bm_splat_grid_x(desc->width);
    gpu_raster_params rp = {
        .n_gaussians = desc->n_gaussians,
        .max_isects = desc->n_isects,
        .width = desc->width,
        .height = desc->height,
        .gx = gx,
        .ty_start = ty_start,
        .ty_end = ty_end,
        .has_final_T = b->final_T != NULL ? 1u : 0u,
        .has_n_contrib = b->n_contrib != NULL ? 1u : 0u,
        .bg_r = desc->bg_rgb[0],
        .bg_g = desc->bg_rgb[1],
        .bg_b = desc->bg_rgb[2],
    };

    id<MTLBuffer> sv_b = (b->sorted_vals != NULL)
                             ? (__bridge id<MTLBuffer>)b->sorted_vals
                             : eng->ro_dummy_buf;
    size_t sv_o = (b->sorted_vals != NULL) ? b->sorted_vals_off : 0u;
    id<MTLBuffer> ft_b =
        (b->final_T != NULL) ? (__bridge id<MTLBuffer>)b->final_T : sink_buf;
    size_t ft_o = (b->final_T != NULL) ? b->final_T_off : sink_T_off;
    id<MTLBuffer> nc_b = (b->n_contrib != NULL)
                             ? (__bridge id<MTLBuffer>)b->n_contrib
                             : sink_buf;
    size_t nc_o = (b->n_contrib != NULL) ? b->n_contrib_off : sink_nc_off;

    [enc setComputePipelineState:lazy_cache_get(eng)->raster_fwd];
    [enc setBytes:&rp length:sizeof rp atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->mean2d
            offset:b->mean2d_off
           atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->conic
            offset:b->conic_off
           atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->rgb
            offset:b->rgb_off
           atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->opacities
            offset:b->opacities_off
           atIndex:4];
    [enc setBuffer:sv_b offset:sv_o atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->tile_ranges
            offset:b->tile_ranges_off
           atIndex:6];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->out_rgb
            offset:b->out_rgb_off
           atIndex:7];
    [enc setBuffer:ft_b offset:ft_o atIndex:8];
    [enc setBuffer:nc_b offset:nc_o atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(gx, ty_end - ty_start, 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    return BM_OK;
}

static bm_status encode_raster_bwd_into(
    bm_gpu_splat *eng, id<MTLComputeCommandEncoder> enc,
    const bm_splat_raster_desc *desc, const bm_splat_raster_bwd_gpu_bufs *b,
    uint32_t ty_start, uint32_t ty_end)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (!pso_supports_tg(lazy_cache_get(eng)->zero_bwd_grads, 256u) ||
        !pso_supports_tg(lazy_cache_get(eng)->raster_bwd, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    // 1. Always zero gradient outputs internally before accumulating.
    uint32_t n_g = desc->n_gaussians;
    [enc setComputePipelineState:lazy_cache_get(eng)->zero_bwd_grads];
    [enc setBytes:&n_g length:sizeof n_g atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->d_rgb
            offset:b->d_rgb_off
           atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->d_opacity
            offset:b->d_opacity_off
           atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->d_mean2d
            offset:b->d_mean2d_off
           atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->d_conic
            offset:b->d_conic_off
           atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((n_g + 255u) / 256u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (ty_start >= ty_end || desc->n_isects == 0u) {
        return BM_OK;
    }

    const uint32_t gx = bm_splat_grid_x(desc->width);
    gpu_raster_params rp = {
        .n_gaussians = desc->n_gaussians,
        .max_isects = desc->n_isects,
        .width = desc->width,
        .height = desc->height,
        .gx = gx,
        .ty_start = ty_start,
        .ty_end = ty_end,
        .has_final_T = 1u,
        .has_n_contrib = 1u,
        .bg_r = desc->bg_rgb[0],
        .bg_g = desc->bg_rgb[1],
        .bg_b = desc->bg_rgb[2],
    };

    [enc setComputePipelineState:lazy_cache_get(eng)->raster_bwd];
    [enc setBytes:&rp length:sizeof rp atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->mean2d
            offset:b->mean2d_off
           atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->conic
            offset:b->conic_off
           atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->rgb
            offset:b->rgb_off
           atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->opacities
            offset:b->opacities_off
           atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->sorted_vals
            offset:b->sorted_vals_off
           atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->tile_ranges
            offset:b->tile_ranges_off
           atIndex:6];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->final_T
            offset:b->final_T_off
           atIndex:7];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->n_contrib
            offset:b->n_contrib_off
           atIndex:8];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->dL_dout
            offset:b->dL_dout_off
           atIndex:9];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->d_rgb
            offset:b->d_rgb_off
           atIndex:10];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->d_opacity
            offset:b->d_opacity_off
           atIndex:11];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->d_mean2d
            offset:b->d_mean2d_off
           atIndex:12];
    [enc setBuffer:(__bridge id<MTLBuffer>)b->d_conic
            offset:b->d_conic_off
           atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake(gx, ty_end - ty_start, 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs (Per-Slot MTLSharedEvent Pool)
// ---------------------------------------------------------------------------

bm_status bm_gpu_splat_project_f32_encode(
    bm_gpu_splat *eng, void *command_buffer,
    const bm_splat_project_desc *desc,
    const bm_splat_project_gpu_bufs *bufs)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (eng == NULL || command_buffer == NULL) return BM_ERR_ARG;
    bm_status st = bm_splat_project_desc_check(desc);
    if (st != BM_OK) return st;
    st = validate_project_bufs(desc, bufs, NULL);
    if (st != BM_OK) return st;

    id<MTLComputePipelineState> pso =
        (desc->sh_degree == 3u) ? lazy_cache_get(eng)->project_sh3
                                : lazy_cache_get(eng)->project_gen;
    if (pso == nil || pso.maxTotalThreadsPerThreadgroup == 0u) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    st = encode_project_into(eng, enc, desc, bufs, 0u, desc->n_gaussians);
    [enc endEncoding];
    return st;
}

bm_status bm_gpu_splat_bin_sort_encode(
    bm_gpu_splat *eng, void *command_buffer,
    const bm_splat_bin_sort_desc *desc,
    const bm_splat_bin_sort_gpu_bufs *bufs)
{
    if (eng == NULL || command_buffer == NULL) return BM_ERR_ARG;
    bm_status st = bm_splat_bin_sort_desc_check(desc);
    if (st != BM_OK) return st;
    st = validate_bin_sort_bufs(desc, bufs, NULL);
    if (st != BM_OK) return st;
    st = check_bin_sort_psos(eng);
    if (st != BM_OK) return st;

    uint32_t num_tiles = bm_splat_num_tiles(desc->width, desc->height);
    splat_bin_layout lay =
        make_bin_layout(desc->n_gaussians, desc->max_isects, num_tiles);
    if (lay.overflow) return BM_ERR_RANGE;

    BmSplatScratch *sc =
        [eng->encode_pool borrowForDevice:eng->dev bytes:lay.total];
    if (sc == nil) return BM_ERR_METAL;

    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [eng->encode_pool recycle:sc];
        return BM_ERR_METAL;
    }
    encode_bin_sort_into(eng, enc, desc, bufs, sc.privBuf, 0u, &lay);
    [enc endEncoding];

    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    [eng->encode_pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_splat_raster_fwd_f32_encode(
    bm_gpu_splat *eng, void *command_buffer,
    const bm_splat_raster_desc *desc,
    const bm_splat_raster_fwd_gpu_bufs *bufs)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (eng == NULL || command_buffer == NULL) return BM_ERR_ARG;
    bm_status st = bm_splat_raster_desc_check(desc);
    if (st != BM_OK) return st;
    st = validate_raster_fwd_bufs(desc, bufs, NULL);
    if (st != BM_OK) return st;
    if (!pso_supports_tg(lazy_cache_get(eng)->raster_fwd, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    int need_sink = (bufs->final_T == NULL || bufs->n_contrib == NULL);
    BmSplatScratch *sc = nil;
    if (need_sink) {
        sc = [eng->encode_pool borrowForDevice:eng->dev bytes:512u];
        if (sc == nil) return BM_ERR_METAL;
    }

    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        if (sc != nil) [eng->encode_pool recycle:sc];
        return BM_ERR_METAL;
    }
    st = encode_raster_fwd_into(eng, enc, desc, bufs,
                                sc != nil ? sc.privBuf : nil, 0u, 256u, 0u,
                                bm_splat_grid_y(desc->height));
    [enc endEncoding];

    if (sc != nil) {
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
    }
    return st;
}

bm_status bm_gpu_splat_raster_bwd_f32_encode(
    bm_gpu_splat *eng, void *command_buffer,
    const bm_splat_raster_desc *desc,
    const bm_splat_raster_bwd_gpu_bufs *bufs)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (eng == NULL || command_buffer == NULL) return BM_ERR_ARG;
    bm_status st = bm_splat_raster_desc_check(desc);
    if (st != BM_OK) return st;
    st = validate_raster_bwd_bufs(desc, bufs, NULL);
    if (st != BM_OK) return st;
    if (!pso_supports_tg(lazy_cache_get(eng)->zero_bwd_grads, 256u) ||
        !pso_supports_tg(lazy_cache_get(eng)->raster_bwd, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    st = encode_raster_bwd_into(eng, enc, desc, bufs, 0u,
                                bm_splat_grid_y(desc->height));
    [enc endEncoding];
    return st;
}

// ---------------------------------------------------------------------------
// Host Buffer Pointer Extraction Helpers (Only Called on Non-Private Buffers)
// ---------------------------------------------------------------------------

static inline void *shared_ptr(void *buf_v, size_t off)
{
    if (buf_v == NULL) return NULL;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf_v;
    return (uint8_t *)b.contents + off;
}

static bm_splat_project_cpu_in project_cpu_in(const bm_splat_project_gpu_bufs *b)
{
    return (bm_splat_project_cpu_in){
        .means3d = (const float *)shared_ptr(b->means3d, b->means3d_off),
        .quats = (const float *)shared_ptr(b->quats, b->quats_off),
        .scales = (const float *)shared_ptr(b->scales, b->scales_off),
        .opacities = (const float *)shared_ptr(b->opacities, b->opacities_off),
        .sh_coeffs = (const float *)shared_ptr(b->sh_coeffs, b->sh_coeffs_off),
    };
}

static bm_splat_project_cpu_out
project_cpu_out(const bm_splat_project_gpu_bufs *b)
{
    return (bm_splat_project_cpu_out){
        .mean2d = (float *)shared_ptr(b->mean2d, b->mean2d_off),
        .conic = (float *)shared_ptr(b->conic, b->conic_off),
        .rgb = (float *)shared_ptr(b->rgb, b->rgb_off),
        .depths = (float *)shared_ptr(b->depths, b->depths_off),
        .radii = (uint32_t *)shared_ptr(b->radii, b->radii_off),
        .tile_bboxes =
            (bm_splat_tile_bbox *)shared_ptr(b->tile_bboxes, b->tile_bboxes_off),
        .tiles_touched =
            (uint32_t *)shared_ptr(b->tiles_touched, b->tiles_touched_off),
    };
}

// ---------------------------------------------------------------------------
// 10-Core NEON Gradient Merge Helper for Whole-Machine HETERO Backward
// ---------------------------------------------------------------------------

typedef struct grad_add_ctx {
    float *dst;
    const float *src;
    size_t count;
    uint32_t parts;
} grad_add_ctx;

static void grad_add_worker(void *vctx, uint32_t part)
{
    const grad_add_ctx *c = (const grad_add_ctx *)vctx;
    size_t i0 = (c->count * part) / c->parts;
    size_t i1 = (c->count * (part + 1u)) / c->parts;
    size_t i = i0;
    for (; i + 4u <= i1; i += 4u) {
        vst1q_f32(c->dst + i,
                  vaddq_f32(vld1q_f32(c->dst + i), vld1q_f32(c->src + i)));
    }
    for (; i < i1; i++) {
        c->dst[i] += c->src[i];
    }
}

static void add_float_array(float *dst, const float *src, size_t count)
{
    if (count == 0u) return;
    if (count < 16384u) {
        grad_add_ctx ctx = {dst, src, count, 1u};
        grad_add_worker(&ctx, 0u);
        return;
    }
    grad_add_ctx ctx = {dst, src, count, 8u};
    bm_sme_pool_run(grad_add_worker, &ctx, 8u);
}

// ---------------------------------------------------------------------------
// Public Blocking APIs (CPU / GPU / HETERO / AUTO)
// ---------------------------------------------------------------------------

bm_status bm_gpu_splat_project_f32(bm_gpu_splat *eng,
                                   const bm_splat_project_desc *desc,
                                   const bm_splat_project_gpu_bufs *bufs,
                                   double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    if (eng == NULL) return BM_ERR_ARG;
    bm_status st = bm_splat_project_desc_check(desc);
    if (st != BM_OK) return st;
    int any_priv = 0;
    st = validate_project_bufs(desc, bufs, &any_priv);
    if (st != BM_OK) return st;

    if (any_priv &&
        (eng->mode == BM_SPLAT_CPU || eng->mode == BM_SPLAT_HETERO)) {
        return BM_ERR_ARG;
    }

    bm_splat_mode run_mode = eng->mode;
    if (run_mode == BM_SPLAT_AUTO) {
        if (any_priv) {
            run_mode = BM_SPLAT_GPU;
        } else if (desc->n_gaussians < 16384u) {
            run_mode = BM_SPLAT_CPU;
        } else if (desc->n_gaussians >= 131072u) {
            run_mode = BM_SPLAT_HETERO;
        } else {
            run_mode = BM_SPLAT_GPU;
        }
    }

    if (run_mode == BM_SPLAT_CPU) {
        bm_splat_project_cpu_in cin = project_cpu_in(bufs);
        bm_splat_project_cpu_out cout = project_cpu_out(bufs);
        return bm_cpu_splat_project_range_f32(desc, &cin, &cout, 0u,
                                              desc->n_gaussians, 0u);
    }

    id<MTLComputePipelineState> pso =
        (desc->sh_degree == 3u) ? lazy_cache_get(eng)->project_sh3
                                : lazy_cache_get(eng)->project_gen;
    if (pso == nil || pso.maxTotalThreadsPerThreadgroup == 0u) {
        return BM_ERR_UNSUPPORTED;
    }

    pthread_mutex_lock(&eng->lock);
    // Strict 128B cache-line step across all 7 output buffers (4/8/12/16 B).
    uint64_t step64 = 1ull;
    step64 = lcm_u64(step64, cacheline_step_u64(BM_SPLAT_MEAN2D_BYTES));
    step64 = lcm_u64(step64, cacheline_step_u64(BM_SPLAT_CONIC_BYTES));
    step64 = lcm_u64(step64, cacheline_step_u64(BM_SPLAT_RGB_BYTES));
    step64 = lcm_u64(step64, cacheline_step_u64(sizeof(float)));
    step64 = lcm_u64(step64, cacheline_step_u64(BM_SPLAT_TILE_BBOX_BYTES));
    uint32_t step = (uint32_t)step64; // 32 Gaussians

    // Also ensure base offsets are 128B-disjoint if a non-zero offset is used;
    // when all offsets are multiples of 128B (or 0), g_n * elem_sz is exact
    // 128B aligned; otherwise fall back safely to GPU-only to guarantee zero
    // cross-device cacheline sharing.
    int offs_ok = ((bufs->mean2d_off & 127u) == 0u) &&
                  ((bufs->conic_off & 127u) == 0u) &&
                  ((bufs->rgb_off & 127u) == 0u) &&
                  ((bufs->depths_off & 127u) == 0u) &&
                  ((bufs->radii_off & 127u) == 0u) &&
                  ((bufs->tile_bboxes_off & 127u) == 0u) &&
                  ((bufs->tiles_touched_off & 127u) == 0u);

    uint64_t key = ((uint64_t)desc->n_gaussians << 32) ^
                   ((uint64_t)desc->sh_degree << 28) ^
                   ((uint64_t)desc->cam.width << 14) ^
                   (uint64_t)desc->cam.height;
    uint32_t g_n = (run_mode == BM_SPLAT_HETERO && offs_ok)
                       ? choose_split_aligned(eng, 0, key, desc->n_gaussians,
                                              step)
                       : desc->n_gaussians;

    if (g_n == 0u) {
        pthread_mutex_unlock(&eng->lock);
        bm_splat_project_cpu_in cin = project_cpu_in(bufs);
        bm_splat_project_cpu_out cout = project_cpu_out(bufs);
        return bm_cpu_splat_project_range_f32(desc, &cin, &cout, 0u,
                                              desc->n_gaussians, 0u);
    }

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    st = encode_project_into(eng, enc, desc, bufs, 0u, g_n);
    [enc endEncoding];
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    if (g_n == desc->n_gaussians) {
        st = commit_and_wait_locked(eng, cb, gpu_ns_out);
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    // Concurrent BM_SPLAT_HETERO: GPU [0, g_n), 10-core NEON [g_n, N).
    int cal_wait = want_hetero_cal_wait(eng, 0, key, gpu_ns_out);
    uint64_t sig = 0ull;
    if (!cal_wait) {
        sig = ++eng->signal;
        [cb encodeSignalEvent:eng->event value:sig];
    }
    uint64_t t_commit = bm_cpu_now_ns();
    [cb commit];

    bm_splat_project_cpu_in cin = project_cpu_in(bufs);
    bm_splat_project_cpu_out cout = project_cpu_out(bufs);
    uint64_t t_cpu0 = bm_cpu_now_ns();
    bm_status cst = bm_cpu_splat_project_range_f32(
        desc, &cin, &cout, g_n, desc->n_gaussians, 0u);
    uint64_t t_cpu1 = bm_cpu_now_ns();

    bm_status gst = BM_OK;
    int gpu_already_done = 0;
    if (cal_wait) {
        [cb waitUntilCompleted];
        gst = (cb.status == MTLCommandBufferStatusCompleted) ? BM_OK
                                                             : BM_ERR_GPU;
    } else {
        gpu_already_done = (eng->event.signaledValue >= sig);
        gst = wait_event_spin(eng, cb, sig);
    }
    uint64_t t_wake = bm_cpu_now_ns();

    if (gst == BM_OK && cst == BM_OK) {
        record_hetero_timing(eng, 0, key, (double)desc->n_gaussians,
                             (double)g_n, (double)(desc->n_gaussians - g_n),
                             cal_wait, gpu_already_done, cb, t_commit, t_cpu0,
                             t_cpu1, t_wake, gpu_ns_out);
    }
    pthread_mutex_unlock(&eng->lock);
    return gst != BM_OK ? gst : cst;
}

bm_status bm_gpu_splat_bin_sort(bm_gpu_splat *eng,
                                const bm_splat_bin_sort_desc *desc,
                                const bm_splat_bin_sort_gpu_bufs *bufs,
                                uint32_t *out_isect_count, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    if (eng == NULL) return BM_ERR_ARG;
    bm_status st = bm_splat_bin_sort_desc_check(desc);
    if (st != BM_OK) return st;
    int any_priv = 0;
    st = validate_bin_sort_bufs(desc, bufs, &any_priv);
    if (st != BM_OK) return st;

    if (any_priv &&
        (eng->mode == BM_SPLAT_CPU || eng->mode == BM_SPLAT_HETERO)) {
        return BM_ERR_ARG;
    }

    bm_splat_mode run_mode = eng->mode;
    if (run_mode == BM_SPLAT_AUTO) {
        if (any_priv) {
            run_mode = BM_SPLAT_GPU;
        } else if (desc->n_gaussians < 8192u && desc->max_isects < 32768u) {
            run_mode = BM_SPLAT_CPU;
        } else {
            run_mode = BM_SPLAT_GPU;
        }
    }

    if (run_mode == BM_SPLAT_CPU) {
        bm_splat_bin_sort_cpu_in cin = {
            .depths = (const float *)shared_ptr(bufs->depths, bufs->depths_off),
            .tile_bboxes = (const bm_splat_tile_bbox *)shared_ptr(
                bufs->tile_bboxes, bufs->tile_bboxes_off),
            .tiles_touched = (const uint32_t *)shared_ptr(
                bufs->tiles_touched, bufs->tiles_touched_off),
        };
        bm_splat_bin_sort_cpu_out cout = {
            .sorted_keys = (uint64_t *)shared_ptr(bufs->sorted_keys,
                                                  bufs->sorted_keys_off),
            .sorted_vals = (uint32_t *)shared_ptr(bufs->sorted_vals,
                                                  bufs->sorted_vals_off),
            .tile_ranges = (bm_splat_tile_range *)shared_ptr(
                bufs->tile_ranges, bufs->tile_ranges_off),
        };
        uint32_t M = 0u;
        st = bm_cpu_splat_bin_sort(desc, &cin, &cout, &M, 0u);
        if (out_isect_count != NULL) *out_isect_count = M;
        if (bufs->isect_count != NULL) {
            uint32_t *icp =
                (uint32_t *)shared_ptr(bufs->isect_count, bufs->isect_count_off);
            *icp = M;
        }
        return st;
    }

    st = check_bin_sort_psos(eng);
    if (st != BM_OK) return st;

    uint32_t num_tiles = bm_splat_num_tiles(desc->width, desc->height);
    splat_bin_layout lay =
        make_bin_layout(desc->n_gaussians, desc->max_isects, num_tiles);
    if (lay.overflow) return BM_ERR_RANGE;

    pthread_mutex_lock(&eng->lock);
    st = ensure_exec_scratch_locked(eng, lay.total);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    // Write isect_count into host-readable eng->shared_small (and blit to
    // caller's isect_count buffer if provided) so we can check M > max_isects
    // cleanly even when caller's isect_count buffer is MTLStorageModePrivate.
    bm_splat_bin_sort_gpu_bufs local_b = *bufs;
    local_b.isect_count = (__bridge void *)eng->shared_small;
    local_b.isect_count_off = 0u;

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    encode_bin_sort_into(eng, enc, desc, &local_b, eng->exec_scratch.privBuf,
                         0u, &lay);
    [enc endEncoding];

    if (bufs->isect_count != NULL) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (blit == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        [blit copyFromBuffer:eng->shared_small
                sourceOffset:0u
                    toBuffer:(__bridge id<MTLBuffer>)bufs->isect_count
           destinationOffset:bufs->isect_count_off
                        size:BM_SPLAT_COUNT_U32_BYTES];
        [blit endEncoding];
    }

    st = commit_and_wait_locked(eng, cb, gpu_ns_out);
    uint32_t M = 0u;
    if (st == BM_OK) {
        M = *(const uint32_t *)eng->shared_small.contents;
    }
    pthread_mutex_unlock(&eng->lock);

    if (st != BM_OK) {
        return st;
    }
    if (out_isect_count != NULL) {
        *out_isect_count = M;
    }
    if (M > desc->max_isects) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gpu_splat_raster_fwd_f32(bm_gpu_splat *eng,
                                      const bm_splat_raster_desc *desc,
                                      const bm_splat_raster_fwd_gpu_bufs *bufs,
                                      double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    if (eng == NULL) return BM_ERR_ARG;
    bm_status st = bm_splat_raster_desc_check(desc);
    if (st != BM_OK) return st;
    int any_priv = 0;
    st = validate_raster_fwd_bufs(desc, bufs, &any_priv);
    if (st != BM_OK) return st;

    if (any_priv &&
        (eng->mode == BM_SPLAT_CPU || eng->mode == BM_SPLAT_HETERO)) {
        return BM_ERR_ARG;
    }

    const uint32_t gy = bm_splat_grid_y(desc->height);
    bm_splat_mode run_mode = eng->mode;
    if (run_mode == BM_SPLAT_AUTO) {
        if (any_priv) {
            run_mode = BM_SPLAT_GPU;
        } else if (desc->n_isects == 0u ||
                   ((uint64_t)desc->width * desc->height < 65536ull &&
                    desc->n_isects < 16384u)) {
            run_mode = BM_SPLAT_CPU;
        } else if (gy >= 32u && desc->n_isects >= 200000u) {
            run_mode = BM_SPLAT_HETERO;
        } else {
            run_mode = BM_SPLAT_GPU;
        }
    }

    if (run_mode == BM_SPLAT_CPU) {
        bm_splat_raster_fwd_cpu_in cin = {
            .mean2d = (const float *)shared_ptr(bufs->mean2d, bufs->mean2d_off),
            .conic = (const float *)shared_ptr(bufs->conic, bufs->conic_off),
            .rgb = (const float *)shared_ptr(bufs->rgb, bufs->rgb_off),
            .opacities =
                (const float *)shared_ptr(bufs->opacities, bufs->opacities_off),
            .sorted_vals = (const uint32_t *)shared_ptr(bufs->sorted_vals,
                                                        bufs->sorted_vals_off),
            .tile_ranges = (const bm_splat_tile_range *)shared_ptr(
                bufs->tile_ranges, bufs->tile_ranges_off),
        };
        bm_splat_raster_fwd_cpu_out cout = {
            .out_rgb = (float *)shared_ptr(bufs->out_rgb, bufs->out_rgb_off),
            .final_T = (float *)shared_ptr(bufs->final_T, bufs->final_T_off),
            .n_contrib =
                (uint32_t *)shared_ptr(bufs->n_contrib, bufs->n_contrib_off),
        };
        return bm_cpu_splat_raster_fwd_range_f32(desc, &cin, &cout, 0u, gy, 0u);
    }

    if (!pso_supports_tg(lazy_cache_get(eng)->raster_fwd, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    pthread_mutex_lock(&eng->lock);
    st = ensure_exec_scratch_locked(eng, 512u);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    // Strict 128B cache-line tile-row step across out_rgb (16*W*12 B) and
    // final_T/n_contrib (16*W*4 B).
    uint64_t row_rgb_b = (uint64_t)BM_SPLAT_TILE_SIZE * desc->width * 12ull;
    uint64_t row_u32_b = (uint64_t)BM_SPLAT_TILE_SIZE * desc->width * 4ull;
    uint64_t step64 =
        lcm_u64(cacheline_step_u64((size_t)row_rgb_b),
                cacheline_step_u64((size_t)row_u32_b));
    uint32_t step = (uint32_t)step64;
    int offs_ok = ((bufs->out_rgb_off & 127u) == 0u) &&
                  (bufs->final_T == NULL || (bufs->final_T_off & 127u) == 0u) &&
                  (bufs->n_contrib == NULL ||
                   (bufs->n_contrib_off & 127u) == 0u);

    uint64_t key = ((uint64_t)desc->n_gaussians << 32) ^
                   ((uint64_t)desc->width << 16) ^ (uint64_t)desc->height ^
                   ((uint64_t)(desc->n_isects >> 10) << 48);
    double total_work = (double)gy, gpu_work = (double)gy, cpu_work = 0.0;
    uint32_t g_ty = gy;
    if (run_mode == BM_SPLAT_HETERO && offs_ok) {
        const bm_splat_tile_range *ranges =
            (const bm_splat_tile_range *)shared_ptr(bufs->tile_ranges,
                                                    bufs->tile_ranges_off);
        g_ty = choose_split_by_tile_work(
            eng, 1, key, bm_splat_grid_x(desc->width), gy, desc->n_isects,
            ranges, step, &total_work, &gpu_work, &cpu_work);
    }

    if (g_ty == 0u) {
        pthread_mutex_unlock(&eng->lock);
        bm_splat_raster_fwd_cpu_in cin = {
            .mean2d = (const float *)shared_ptr(bufs->mean2d, bufs->mean2d_off),
            .conic = (const float *)shared_ptr(bufs->conic, bufs->conic_off),
            .rgb = (const float *)shared_ptr(bufs->rgb, bufs->rgb_off),
            .opacities =
                (const float *)shared_ptr(bufs->opacities, bufs->opacities_off),
            .sorted_vals = (const uint32_t *)shared_ptr(bufs->sorted_vals,
                                                        bufs->sorted_vals_off),
            .tile_ranges = (const bm_splat_tile_range *)shared_ptr(
                bufs->tile_ranges, bufs->tile_ranges_off),
        };
        bm_splat_raster_fwd_cpu_out cout = {
            .out_rgb = (float *)shared_ptr(bufs->out_rgb, bufs->out_rgb_off),
            .final_T = (float *)shared_ptr(bufs->final_T, bufs->final_T_off),
            .n_contrib =
                (uint32_t *)shared_ptr(bufs->n_contrib, bufs->n_contrib_off),
        };
        return bm_cpu_splat_raster_fwd_range_f32(desc, &cin, &cout, 0u, gy, 0u);
    }

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    st = encode_raster_fwd_into(eng, enc, desc, bufs, eng->exec_scratch.privBuf,
                                0u, 256u, 0u, g_ty);
    [enc endEncoding];
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    if (g_ty == gy) {
        st = commit_and_wait_locked(eng, cb, gpu_ns_out);
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    // Concurrent BM_SPLAT_HETERO: GPU tile rows [0, g_ty), CPU [g_ty, gy).
    int cal_wait = want_hetero_cal_wait(eng, 1, key, gpu_ns_out);
    uint64_t sig = 0ull;
    if (!cal_wait) {
        sig = ++eng->signal;
        [cb encodeSignalEvent:eng->event value:sig];
    }
    uint64_t t_commit = bm_cpu_now_ns();
    [cb commit];

    bm_splat_raster_fwd_cpu_in cin = {
        .mean2d = (const float *)shared_ptr(bufs->mean2d, bufs->mean2d_off),
        .conic = (const float *)shared_ptr(bufs->conic, bufs->conic_off),
        .rgb = (const float *)shared_ptr(bufs->rgb, bufs->rgb_off),
        .opacities =
            (const float *)shared_ptr(bufs->opacities, bufs->opacities_off),
        .sorted_vals = (const uint32_t *)shared_ptr(bufs->sorted_vals,
                                                    bufs->sorted_vals_off),
        .tile_ranges = (const bm_splat_tile_range *)shared_ptr(
            bufs->tile_ranges, bufs->tile_ranges_off),
    };
    bm_splat_raster_fwd_cpu_out cout = {
        .out_rgb = (float *)shared_ptr(bufs->out_rgb, bufs->out_rgb_off),
        .final_T = (float *)shared_ptr(bufs->final_T, bufs->final_T_off),
        .n_contrib =
            (uint32_t *)shared_ptr(bufs->n_contrib, bufs->n_contrib_off),
    };
    uint64_t t_cpu0 = bm_cpu_now_ns();
    bm_status cst =
        bm_cpu_splat_raster_fwd_range_f32(desc, &cin, &cout, g_ty, gy, 0u);
    uint64_t t_cpu1 = bm_cpu_now_ns();

    bm_status gst = BM_OK;
    int gpu_already_done = 0;
    if (cal_wait) {
        [cb waitUntilCompleted];
        gst = (cb.status == MTLCommandBufferStatusCompleted) ? BM_OK
                                                             : BM_ERR_GPU;
    } else {
        gpu_already_done = (eng->event.signaledValue >= sig);
        gst = wait_event_spin(eng, cb, sig);
    }
    uint64_t t_wake = bm_cpu_now_ns();

    if (gst == BM_OK && cst == BM_OK) {
        record_hetero_timing(eng, 1, key, total_work, gpu_work, cpu_work,
                             cal_wait, gpu_already_done, cb, t_commit, t_cpu0,
                             t_cpu1, t_wake, gpu_ns_out);
    }
    pthread_mutex_unlock(&eng->lock);
    return gst != BM_OK ? gst : cst;
}

bm_status bm_gpu_splat_raster_bwd_f32(bm_gpu_splat *eng,
                                      const bm_splat_raster_desc *desc,
                                      const bm_splat_raster_bwd_gpu_bufs *bufs,
                                      double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    if (eng == NULL) return BM_ERR_ARG;
    bm_status st = bm_splat_raster_desc_check(desc);
    if (st != BM_OK) return st;
    int any_priv = 0;
    st = validate_raster_bwd_bufs(desc, bufs, &any_priv);
    if (st != BM_OK) return st;

    if (any_priv &&
        (eng->mode == BM_SPLAT_CPU || eng->mode == BM_SPLAT_HETERO)) {
        return BM_ERR_ARG;
    }

    const uint32_t gy = bm_splat_grid_y(desc->height);
    bm_splat_mode run_mode = eng->mode;
    if (run_mode == BM_SPLAT_AUTO) {
        if (any_priv) {
            run_mode = BM_SPLAT_GPU;
        } else if (desc->n_isects == 0u ||
                   ((uint64_t)desc->width * desc->height < 65536ull &&
                    desc->n_isects < 16384u)) {
            run_mode = BM_SPLAT_CPU;
        } else {
            run_mode = BM_SPLAT_GPU;
        }
    }

    if (run_mode == BM_SPLAT_CPU) {
        bm_splat_raster_bwd_cpu_in cin = {
            .mean2d = (const float *)shared_ptr(bufs->mean2d, bufs->mean2d_off),
            .conic = (const float *)shared_ptr(bufs->conic, bufs->conic_off),
            .rgb = (const float *)shared_ptr(bufs->rgb, bufs->rgb_off),
            .opacities =
                (const float *)shared_ptr(bufs->opacities, bufs->opacities_off),
            .sorted_vals = (const uint32_t *)shared_ptr(bufs->sorted_vals,
                                                        bufs->sorted_vals_off),
            .tile_ranges = (const bm_splat_tile_range *)shared_ptr(
                bufs->tile_ranges, bufs->tile_ranges_off),
            .final_T =
                (const float *)shared_ptr(bufs->final_T, bufs->final_T_off),
            .n_contrib = (const uint32_t *)shared_ptr(bufs->n_contrib,
                                                      bufs->n_contrib_off),
            .dL_dout =
                (const float *)shared_ptr(bufs->dL_dout, bufs->dL_dout_off),
        };
        bm_splat_raster_bwd_cpu_out cout = {
            .d_rgb = (float *)shared_ptr(bufs->d_rgb, bufs->d_rgb_off),
            .d_opacity =
                (float *)shared_ptr(bufs->d_opacity, bufs->d_opacity_off),
            .d_mean2d = (float *)shared_ptr(bufs->d_mean2d, bufs->d_mean2d_off),
            .d_conic = (float *)shared_ptr(bufs->d_conic, bufs->d_conic_off),
        };
        return bm_cpu_splat_raster_bwd_range_f32(desc, &cin, &cout, 0u, gy, 0u);
    }

    if (!pso_supports_tg(lazy_cache_get(eng)->zero_bwd_grads, 256u) ||
        !pso_supports_tg(lazy_cache_get(eng)->raster_bwd, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    pthread_mutex_lock(&eng->lock);
    uint64_t key = ((uint64_t)desc->n_gaussians << 32) ^
                   ((uint64_t)desc->width << 16) ^ (uint64_t)desc->height ^
                   ((uint64_t)(desc->n_isects >> 10) << 48);
    double total_work = (double)gy, gpu_work = (double)gy, cpu_work = 0.0;
    uint32_t g_ty = gy;
    if (run_mode == BM_SPLAT_HETERO && desc->n_isects > 0u) {
        const bm_splat_tile_range *ranges =
            (const bm_splat_tile_range *)shared_ptr(bufs->tile_ranges,
                                                    bufs->tile_ranges_off);
        g_ty = choose_split_by_tile_work(
            eng, 2, key, bm_splat_grid_x(desc->width), gy, desc->n_isects,
            ranges, 1u, &total_work, &gpu_work, &cpu_work);
    }

    if (g_ty == 0u) {
        pthread_mutex_unlock(&eng->lock);
        bm_splat_raster_bwd_cpu_in cin = {
            .mean2d = (const float *)shared_ptr(bufs->mean2d, bufs->mean2d_off),
            .conic = (const float *)shared_ptr(bufs->conic, bufs->conic_off),
            .rgb = (const float *)shared_ptr(bufs->rgb, bufs->rgb_off),
            .opacities =
                (const float *)shared_ptr(bufs->opacities, bufs->opacities_off),
            .sorted_vals = (const uint32_t *)shared_ptr(bufs->sorted_vals,
                                                        bufs->sorted_vals_off),
            .tile_ranges = (const bm_splat_tile_range *)shared_ptr(
                bufs->tile_ranges, bufs->tile_ranges_off),
            .final_T =
                (const float *)shared_ptr(bufs->final_T, bufs->final_T_off),
            .n_contrib = (const uint32_t *)shared_ptr(bufs->n_contrib,
                                                      bufs->n_contrib_off),
            .dL_dout =
                (const float *)shared_ptr(bufs->dL_dout, bufs->dL_dout_off),
        };
        bm_splat_raster_bwd_cpu_out cout = {
            .d_rgb = (float *)shared_ptr(bufs->d_rgb, bufs->d_rgb_off),
            .d_opacity =
                (float *)shared_ptr(bufs->d_opacity, bufs->d_opacity_off),
            .d_mean2d = (float *)shared_ptr(bufs->d_mean2d, bufs->d_mean2d_off),
            .d_conic = (float *)shared_ptr(bufs->d_conic, bufs->d_conic_off),
        };
        return bm_cpu_splat_raster_bwd_range_f32(desc, &cin, &cout, 0u, gy, 0u);
    }

    size_t N = desc->n_gaussians;
    size_t tmp_rgb_off = 0u;
    size_t tmp_op_off = align256(N * 12u);
    size_t tmp_m2d_off = tmp_op_off + align256(N * 4u);
    size_t tmp_con_off = tmp_m2d_off + align256(N * 8u);
    size_t tmp_total = tmp_con_off + align256(N * 12u);
    if (g_ty < gy) {
        st = ensure_cpu_tmp_locked(eng, tmp_total);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
    }

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    st = encode_raster_bwd_into(eng, enc, desc, bufs, 0u, g_ty);
    [enc endEncoding];
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    if (g_ty == gy) {
        st = commit_and_wait_locked(eng, cb, gpu_ns_out);
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    // Concurrent BM_SPLAT_HETERO backward: GPU accumulates [0, g_ty) into
    // caller d_* while CPU accumulates [g_ty, gy) into disjoint eng->cpu_tmp,
    // followed by a fast 10-core NEON merge after GPU completes.
    int cal_wait = want_hetero_cal_wait(eng, 2, key, gpu_ns_out);
    uint64_t sig = 0ull;
    if (!cal_wait) {
        sig = ++eng->signal;
        [cb encodeSignalEvent:eng->event value:sig];
    }
    uint64_t t_commit = bm_cpu_now_ns();
    [cb commit];

    bm_splat_raster_bwd_cpu_in cin = {
        .mean2d = (const float *)shared_ptr(bufs->mean2d, bufs->mean2d_off),
        .conic = (const float *)shared_ptr(bufs->conic, bufs->conic_off),
        .rgb = (const float *)shared_ptr(bufs->rgb, bufs->rgb_off),
        .opacities =
            (const float *)shared_ptr(bufs->opacities, bufs->opacities_off),
        .sorted_vals = (const uint32_t *)shared_ptr(bufs->sorted_vals,
                                                    bufs->sorted_vals_off),
        .tile_ranges = (const bm_splat_tile_range *)shared_ptr(
            bufs->tile_ranges, bufs->tile_ranges_off),
        .final_T = (const float *)shared_ptr(bufs->final_T, bufs->final_T_off),
        .n_contrib =
            (const uint32_t *)shared_ptr(bufs->n_contrib, bufs->n_contrib_off),
        .dL_dout = (const float *)shared_ptr(bufs->dL_dout, bufs->dL_dout_off),
    };
    uint8_t *tbase = (uint8_t *)eng->cpu_tmp;
    bm_splat_raster_bwd_cpu_out tmp_out = {
        .d_rgb = (float *)(tbase + tmp_rgb_off),
        .d_opacity = (float *)(tbase + tmp_op_off),
        .d_mean2d = (float *)(tbase + tmp_m2d_off),
        .d_conic = (float *)(tbase + tmp_con_off),
    };

    uint64_t t_cpu0 = bm_cpu_now_ns();
    bm_status cst =
        bm_cpu_splat_raster_bwd_range_f32(desc, &cin, &tmp_out, g_ty, gy, 0u);
    uint64_t t_cpu1 = bm_cpu_now_ns();

    bm_status gst = BM_OK;
    int gpu_already_done = 0;
    if (cal_wait) {
        [cb waitUntilCompleted];
        gst = (cb.status == MTLCommandBufferStatusCompleted) ? BM_OK
                                                             : BM_ERR_GPU;
    } else {
        gpu_already_done = (eng->event.signaledValue >= sig);
        gst = wait_event_spin(eng, cb, sig);
    }
    uint64_t t_wake = bm_cpu_now_ns();

    if (gst == BM_OK && cst == BM_OK) {
        add_float_array((float *)shared_ptr(bufs->d_rgb, bufs->d_rgb_off),
                        tmp_out.d_rgb, N * 3u);
        add_float_array(
            (float *)shared_ptr(bufs->d_opacity, bufs->d_opacity_off),
            tmp_out.d_opacity, N);
        add_float_array((float *)shared_ptr(bufs->d_mean2d, bufs->d_mean2d_off),
                        tmp_out.d_mean2d, N * 2u);
        add_float_array((float *)shared_ptr(bufs->d_conic, bufs->d_conic_off),
                        tmp_out.d_conic, N * 3u);
        record_hetero_timing(eng, 2, key, total_work, gpu_work, cpu_work,
                             cal_wait, gpu_already_done, cb, t_commit, t_cpu0,
                             t_cpu1, t_wake, gpu_ns_out);
    }
    pthread_mutex_unlock(&eng->lock);
    return gst != BM_OK ? gst : cst;
}

// ---------------------------------------------------------------------------
// Single-Command-Buffer End-to-End Render Pipeline (project -> bin -> raster)
// ---------------------------------------------------------------------------

bm_status bm_gpu_splat_render_f32(bm_gpu_splat *eng,
                                  const bm_splat_render_desc *desc,
                                  const bm_splat_render_gpu_bufs *bufs,
                                  uint32_t *out_isect_count, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    if (eng == NULL) return BM_ERR_ARG;
    bm_status st = bm_splat_render_desc_check(desc);
    if (st != BM_OK) return st;
    int any_priv = 0;
    st = validate_render_bufs(desc, bufs, &any_priv);
    if (st != BM_OK) return st;

    if (any_priv &&
        (eng->mode == BM_SPLAT_CPU || eng->mode == BM_SPLAT_HETERO)) {
        return BM_ERR_ARG;
    }

    bm_splat_mode run_mode = eng->mode;
    if (run_mode == BM_SPLAT_AUTO) {
        if (any_priv) {
            run_mode = BM_SPLAT_GPU;
        } else if (desc->n_gaussians < 4096u &&
                   (uint64_t)desc->cam.width * desc->cam.height < 65536ull) {
            run_mode = BM_SPLAT_CPU;
        } else {
            run_mode = BM_SPLAT_GPU;
        }
    }

    if (run_mode == BM_SPLAT_CPU) {
        bm_splat_project_cpu_in cin = {
            .means3d =
                (const float *)shared_ptr(bufs->means3d, bufs->means3d_off),
            .quats = (const float *)shared_ptr(bufs->quats, bufs->quats_off),
            .scales = (const float *)shared_ptr(bufs->scales, bufs->scales_off),
            .opacities =
                (const float *)shared_ptr(bufs->opacities, bufs->opacities_off),
            .sh_coeffs =
                (const float *)shared_ptr(bufs->sh_coeffs, bufs->sh_coeffs_off),
        };
        bm_splat_raster_fwd_cpu_out cout = {
            .out_rgb = (float *)shared_ptr(bufs->out_rgb, bufs->out_rgb_off),
            .final_T = (float *)shared_ptr(bufs->final_T, bufs->final_T_off),
            .n_contrib =
                (uint32_t *)shared_ptr(bufs->n_contrib, bufs->n_contrib_off),
        };
        return bm_cpu_splat_render_f32(desc, &cin, &cout, out_isect_count, 0u);
    }

    st = check_bin_sort_psos(eng);
    if (st != BM_OK) return st;
    if (!pso_supports_tg(lazy_cache_get(eng)->raster_fwd, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    const uint32_t num_tiles =
        bm_splat_num_tiles(desc->cam.width, desc->cam.height);
    const uint32_t gy = bm_splat_grid_y(desc->cam.height);

    // Choose capacity: explicit caller max_isects, or auto-estimate
    // max(16 * N, 262144) capped to fit cleanly inside 4 GiB.
    uint32_t cap = desc->max_isects;
    int auto_cap = (cap == 0u);
    if (auto_cap) {
        uint64_t est = (uint64_t)desc->n_gaussians * 16ull;
        if (est < 262144ull) est = 262144ull;
        if (est > 33554432ull) est = 33554432ull;
        cap = (uint32_t)est;
    }

    pthread_mutex_lock(&eng->lock);
    for (int attempt = 0; attempt < 2; attempt++) {
        splat_render_layout rlay =
            make_render_layout(desc->n_gaussians, cap, num_tiles);
        if (rlay.overflow) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_RANGE;
        }
        st = ensure_exec_scratch_locked(eng, rlay.total);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        id<MTLBuffer> sb = eng->exec_scratch.privBuf;
        void *sb_v = (__bridge void *)sb;

        bm_splat_project_desc pdesc = {
            .n_gaussians = desc->n_gaussians,
            .sh_degree = desc->sh_degree,
            .cam = desc->cam,
        };
        bm_splat_project_gpu_bufs pbufs = {
            .means3d = bufs->means3d,
            .means3d_off = bufs->means3d_off,
            .quats = bufs->quats,
            .quats_off = bufs->quats_off,
            .scales = bufs->scales,
            .scales_off = bufs->scales_off,
            .opacities = bufs->opacities,
            .opacities_off = bufs->opacities_off,
            .sh_coeffs = bufs->sh_coeffs,
            .sh_coeffs_off = bufs->sh_coeffs_off,
            .mean2d = sb_v,
            .mean2d_off = rlay.off_mean2d,
            .conic = sb_v,
            .conic_off = rlay.off_conic,
            .rgb = sb_v,
            .rgb_off = rlay.off_rgb,
            .depths = sb_v,
            .depths_off = rlay.off_depths,
            .radii = sb_v,
            .radii_off = rlay.off_radii,
            .tile_bboxes = sb_v,
            .tile_bboxes_off = rlay.off_bboxes,
            .tiles_touched = sb_v,
            .tiles_touched_off = rlay.off_touched,
        };
        bm_splat_bin_sort_desc bdesc = {
            .n_gaussians = desc->n_gaussians,
            .width = desc->cam.width,
            .height = desc->cam.height,
            .tile_size = desc->cam.tile_size,
            .max_isects = cap,
        };
        bm_splat_bin_sort_gpu_bufs bbufs = {
            .depths = sb_v,
            .depths_off = rlay.off_depths,
            .tile_bboxes = sb_v,
            .tile_bboxes_off = rlay.off_bboxes,
            .tiles_touched = sb_v,
            .tiles_touched_off = rlay.off_touched,
            .sorted_keys = NULL,
            .sorted_keys_off = 0u,
            .sorted_vals = sb_v,
            .sorted_vals_off = rlay.off_sorted_vals,
            .tile_ranges = sb_v,
            .tile_ranges_off = rlay.off_tile_ranges,
            .isect_count = (__bridge void *)eng->shared_small,
            .isect_count_off = 0u,
        };
        bm_splat_raster_desc rdesc = {
            .n_gaussians = desc->n_gaussians,
            .n_isects = cap,
            .width = desc->cam.width,
            .height = desc->cam.height,
            .tile_size = desc->cam.tile_size,
            .bg_rgb = {desc->bg_rgb[0], desc->bg_rgb[1], desc->bg_rgb[2]},
        };
        bm_splat_raster_fwd_gpu_bufs rbufs = {
            .mean2d = sb_v,
            .mean2d_off = rlay.off_mean2d,
            .conic = sb_v,
            .conic_off = rlay.off_conic,
            .rgb = sb_v,
            .rgb_off = rlay.off_rgb,
            .opacities = bufs->opacities,
            .opacities_off = bufs->opacities_off,
            .sorted_vals = sb_v,
            .sorted_vals_off = rlay.off_sorted_vals,
            .tile_ranges = sb_v,
            .tile_ranges_off = rlay.off_tile_ranges,
            .out_rgb = bufs->out_rgb,
            .out_rgb_off = bufs->out_rgb_off,
            .final_T = bufs->final_T,
            .final_T_off = bufs->final_T_off,
            .n_contrib = bufs->n_contrib,
            .n_contrib_off = bufs->n_contrib_off,
        };

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }

        st = encode_project_into(eng, enc, &pdesc, &pbufs, 0u,
                                 desc->n_gaussians);
        if (st == BM_OK) {
            encode_bin_sort_into(eng, enc, &bdesc, &bbufs, sb,
                                 rlay.off_bin_base, &rlay.bin);
            st = encode_raster_fwd_into(eng, enc, &rdesc, &rbufs, sb,
                                        rlay.off_sink_T, rlay.off_sink_nc, 0u,
                                        gy);
        }
        [enc endEncoding];
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        st = commit_and_wait_locked(eng, cb, gpu_ns_out);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        uint32_t M = *(const uint32_t *)eng->shared_small.contents;
        if (out_isect_count != NULL) {
            *out_isect_count = M;
        }
        if (M <= cap) {
            pthread_mutex_unlock(&eng->lock);
            return BM_OK;
        }
        if (!auto_cap || M == UINT32_MAX || attempt == 1) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_RANGE;
        }
        // Auto-sized capacity exceeded: grow once to exact M and retry.
        cap = M;
    }

    pthread_mutex_unlock(&eng->lock);
    return BM_ERR_RANGE;
}
