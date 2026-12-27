// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/cfd.h>
#include <baremetal/timing.h>

// Hidden CPU range-slice helpers defined in src/cpu_cfd.c for zero-copy
// whole-machine unified-memory execution.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_cfd_lbm_init_zrange(const bm_cfd_lbm_desc *desc, const float *rho,
                           const float *u, const uint8_t *solid, float *f_out,
                           uint32_t z_start, uint32_t z_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cfd_lbm_step_zrange(const bm_cfd_lbm_desc *desc, const float *f_src,
                           float *f_dst, const uint8_t *solid, uint32_t z_start,
                           uint32_t z_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cfd_lbm_macro_zrange(const bm_cfd_lbm_desc *desc, const float *f,
                            const uint8_t *solid, float *rho_out, float *u_out,
                            uint32_t z_start, uint32_t z_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cfd_advect_sl_zrange(uint32_t nx, uint32_t ny, uint32_t nz,
                            uint32_t channels, float dt_over_h, bm_cfd_bc bc,
                            const float *phi_in, const float *u, float *phi_out,
                            uint32_t z_start, uint32_t z_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cfd_advect_mc_corr_zrange(uint32_t nx, uint32_t ny, uint32_t nz,
                                 uint32_t channels, float dt_over_h,
                                 bm_cfd_bc bc, const float *phi_in,
                                 const float *phi_hat, const float *u,
                                 float *phi_out, uint32_t z_start,
                                 uint32_t z_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cfd_divergence_zrange(const bm_cfd_proj_desc *desc, const float *u,
                             float *div_out, uint32_t z_start, uint32_t z_end,
                             uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cfd_project_zrange(const bm_cfd_proj_desc *desc, const float *u_in,
                          const float *p, float *u_out, uint32_t z_start,
                          uint32_t z_end, uint32_t threads);

#define CFD_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define CFD_HETERO_CAL_CALLS 4u
#define CFD_HETERO_RATE_WEIGHT 0.5
#define CFD_HETERO_SNAP_RATIO 1.35
#define CFD_HETERO_OH_CAP_NS 2000000ull
#define CFD_HETERO_HYSTERESIS 0.02
#define CFD_HETERO_MIN_FRAC 0.25
#define CFD_HETERO_MAX_FRAC 0.98
#define CFD_COARSE_TG_MAX_CELLS 1024u
#define CFD_COARSE_TG_THREADS 256u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_cfd_mode m)
{
    return m >= BM_CFD_AUTO && m <= BM_CFD_HETERO;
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
    if (buf == nil || (off % align) != 0u) {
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

static inline int bufs_partial_overlap(id<MTLBuffer> a, size_t a_off,
                                       size_t a_len, id<MTLBuffer> b,
                                       size_t b_off, size_t b_len)
{
    if (a == b && a_off == b_off) {
        return 0;
    }
    return bufs_overlap(a, a_off, a_len, b, b_off, b_len);
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    uint64_t a = stride_bytes & 127ull;
    uint64_t b = 128ull;
    while (a != 0ull) {
        uint64_t t = b % a;
        b = a;
        a = t;
    }
    return 128ull / b;
}

static inline uint64_t shape_key_3d(uint32_t nx, uint32_t ny, uint32_t nz,
                                    uint32_t extra)
{
    uint64_t h = (uint64_t)nx * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)ny * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)nz * 0x94D049BB133111EBull;
    h ^= (uint64_t)extra * 0x517CC1B727220A95ull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

// ---------------------------------------------------------------------------
// Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_lbm_params {
    uint32_t nx, ny, nz;
    uint32_t z_start, z_end;
    float omega;
    float om1;
    float fx, fy, fz;
} gpu_lbm_params;

typedef struct gpu_advect_params {
    uint32_t nx, ny, nz, channels;
    uint32_t z_start, z_end, bc, pad0;
    float dt_over_h;
    float pad1;
} gpu_advect_params;

typedef struct gpu_mg_params {
    uint32_t nx, ny, nz;
    uint32_t cnx, cny, cnz;
    uint32_t bc, color, iters, n_colors;
    float h2;
    float inv_h2;
    float helmholtz_a;
    float dir_ghost;
} gpu_mg_params;

typedef struct gpu_proj_params {
    uint32_t nx, ny, nz;
    uint32_t z_start, z_end, bc;
    float coef;
    float pad0;
} gpu_proj_params;

typedef struct gpu_vec_params {
    uint64_t n;
} gpu_vec_params;

// ---------------------------------------------------------------------------
// Runtime-Compiled MSL Source (MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *cfd_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct LbmP {\n"
        "    uint nx, ny, nz;\n"
        "    uint z_start, z_end;\n"
        "    float omega, om1;\n"
        "    float fx, fy, fz;\n"
        "};\n"
        "struct AdvectP {\n"
        "    uint nx, ny, nz, channels;\n"
        "    uint z_start, z_end, bc, pad0;\n"
        "    float dt_over_h, pad1;\n"
        "};\n"
        "struct MgP {\n"
        "    uint nx, ny, nz;\n"
        "    uint cnx, cny, cnz;\n"
        "    uint bc, color, iters, n_colors;\n"
        "    float h2, inv_h2, helmholtz_a, dir_ghost;\n"
        "};\n"
        "struct ProjP {\n"
        "    uint nx, ny, nz;\n"
        "    uint z_start, z_end, bc;\n"
        "    float coef, pad0;\n"
        "};\n"
        "struct VecP { ulong n; };\n"
        "\n"
        "constant int kCx[19] = {0,1,-1,0,0,0,0,1,-1,1,-1,1,-1,1,-1,0,0,0,0};\n"
        "constant int kCy[19] = {0,0,0,1,-1,0,0,1,-1,-1,1,0,0,0,0,1,-1,1,-1};\n"
        "constant int kCz[19] = {0,0,0,0,0,1,-1,0,0,0,0,1,-1,-1,1,1,-1,-1,1};\n"
        "constant uint kOpp[19] = {0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15,18,17};\n"
        "\n"
        "static inline uint wdec(uint i, uint n) { return i == 0u ? (n - 1u) : (i - 1u); }\n"
        "static inline uint winc(uint i, uint n) { return (i + 1u == n) ? 0u : (i + 1u); }\n"
        "\n"
        "static inline void write_pair_eq(device float *f_out, ulong n, ulong idx,\n"
        "                                 uint qp, uint qm, float w_rho, float u2, float cu) {\n"
        "    float ev = w_rho * fma(4.5f * cu, cu, u2);\n"
        "    float od = w_rho * (3.0f * cu);\n"
        "    f_out[ulong(qp) * n + idx] = ev + od;\n"
        "    f_out[ulong(qm) * n + idx] = ev - od;\n"
        "}\n"
        "\n"
        "static inline void collide_pair(device float *f_dst, ulong n, ulong idx,\n"
        "                                uint qp, uint qm, float fp, float fm,\n"
        "                                float om, float om1, float w_rho, float u2,\n"
        "                                float cu, float force_p) {\n"
        "    float ev = w_rho * fma(4.5f * cu, cu, u2);\n"
        "    float od = w_rho * (3.0f * cu);\n"
        "    f_dst[ulong(qp) * n + idx] = fma(om, ev + od, om1 * fp) + force_p;\n"
        "    f_dst[ulong(qm) * n + idx] = fma(om, ev - od, om1 * fm) - force_p;\n"
        "}\n"
        "\n"
        "kernel void lbm_init_fluid(\n"
        "    device const float *rho_b [[buffer(0)]],\n"
        "    device const float *u_b [[buffer(1)]],\n"
        "    device float *f_out [[buffer(2)]],\n"
        "    constant LbmP &P [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x, y = gid.y, z = P.z_start + gid.z;\n"
        "    if (x >= P.nx || y >= P.ny || z >= P.z_end) return;\n"
        "    ulong plane = ulong(P.nx) * ulong(P.ny);\n"
        "    ulong n = plane * ulong(P.nz);\n"
        "    ulong idx = ulong(z) * plane + ulong(y) * ulong(P.nx) + ulong(x);\n"
        "    float rho = rho_b[idx];\n"
        "    float ux = u_b[idx], uy = u_b[n + idx], uz = u_b[2ul * n + idx];\n"
        "    float u2 = fma(-1.5f, fma(ux, ux, fma(uy, uy, uz * uz)), 1.0f);\n"
        "    f_out[idx] = (1.0f / 3.0f) * rho * u2;\n"
        "    float wf = (1.0f / 18.0f) * rho;\n"
        "    float we = (1.0f / 36.0f) * rho;\n"
        "    write_pair_eq(f_out, n, idx, 1u, 2u, wf, u2, ux);\n"
        "    write_pair_eq(f_out, n, idx, 3u, 4u, wf, u2, uy);\n"
        "    write_pair_eq(f_out, n, idx, 5u, 6u, wf, u2, uz);\n"
        "    write_pair_eq(f_out, n, idx, 7u, 8u, we, u2, ux + uy);\n"
        "    write_pair_eq(f_out, n, idx, 9u, 10u, we, u2, ux - uy);\n"
        "    write_pair_eq(f_out, n, idx, 11u, 12u, we, u2, ux + uz);\n"
        "    write_pair_eq(f_out, n, idx, 13u, 14u, we, u2, ux - uz);\n"
        "    write_pair_eq(f_out, n, idx, 15u, 16u, we, u2, uy + uz);\n"
        "    write_pair_eq(f_out, n, idx, 17u, 18u, we, u2, uy - uz);\n"
        "}\n"
        "\n"
        "kernel void lbm_init_solid(\n"
        "    device const float *rho_b [[buffer(0)]],\n"
        "    device const float *u_b [[buffer(1)]],\n"
        "    device const uchar *solid [[buffer(2)]],\n"
        "    device float *f_out [[buffer(3)]],\n"
        "    constant LbmP &P [[buffer(4)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x, y = gid.y, z = P.z_start + gid.z;\n"
        "    if (x >= P.nx || y >= P.ny || z >= P.z_end) return;\n"
        "    ulong plane = ulong(P.nx) * ulong(P.ny);\n"
        "    ulong n = plane * ulong(P.nz);\n"
        "    ulong idx = ulong(z) * plane + ulong(y) * ulong(P.nx) + ulong(x);\n"
        "    if (solid[idx] != 0u) {\n"
        "        for (uint q = 0u; q < 19u; q++) f_out[ulong(q) * n + idx] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    float rho = rho_b[idx];\n"
        "    float ux = u_b[idx], uy = u_b[n + idx], uz = u_b[2ul * n + idx];\n"
        "    float u2 = fma(-1.5f, fma(ux, ux, fma(uy, uy, uz * uz)), 1.0f);\n"
        "    f_out[idx] = (1.0f / 3.0f) * rho * u2;\n"
        "    float wf = (1.0f / 18.0f) * rho;\n"
        "    float we = (1.0f / 36.0f) * rho;\n"
        "    write_pair_eq(f_out, n, idx, 1u, 2u, wf, u2, ux);\n"
        "    write_pair_eq(f_out, n, idx, 3u, 4u, wf, u2, uy);\n"
        "    write_pair_eq(f_out, n, idx, 5u, 6u, wf, u2, uz);\n"
        "    write_pair_eq(f_out, n, idx, 7u, 8u, we, u2, ux + uy);\n"
        "    write_pair_eq(f_out, n, idx, 9u, 10u, we, u2, ux - uy);\n"
        "    write_pair_eq(f_out, n, idx, 11u, 12u, we, u2, ux + uz);\n"
        "    write_pair_eq(f_out, n, idx, 13u, 14u, we, u2, ux - uz);\n"
        "    write_pair_eq(f_out, n, idx, 15u, 16u, we, u2, uy + uz);\n"
        "    write_pair_eq(f_out, n, idx, 17u, 18u, we, u2, uy - uz);\n"
        "}\n"
        "\n"
        "kernel void lbm_step_fluid(\n"
        "    device const float *f_src [[buffer(0)]],\n"
        "    device float *f_dst [[buffer(1)]],\n"
        "    constant LbmP &P [[buffer(2)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x, y = gid.y, z = P.z_start + gid.z;\n"
        "    if (x >= P.nx || y >= P.ny || z >= P.z_end) return;\n"
        "    uint xm = wdec(x, P.nx), xp = winc(x, P.nx);\n"
        "    uint ym = wdec(y, P.ny), yp = winc(y, P.ny);\n"
        "    uint zm = wdec(z, P.nz), zp = winc(z, P.nz);\n"
        "    ulong nx = ulong(P.nx);\n"
        "    ulong plane = nx * ulong(P.ny);\n"
        "    ulong n = plane * ulong(P.nz);\n"
        "    ulong z0 = ulong(z) * plane, zm_b = ulong(zm) * plane, zp_b = ulong(zp) * plane;\n"
        "    ulong y0 = ulong(y) * nx, ym_b = ulong(ym) * nx, yp_b = ulong(yp) * nx;\n"
        "    ulong idx = z0 + y0 + ulong(x);\n"
        "\n"
        "    float f0  = f_src[0ul  * n + idx];\n"
        "    float f1  = f_src[1ul  * n + z0   + y0   + ulong(xm)];\n"
        "    float f2  = f_src[2ul  * n + z0   + y0   + ulong(xp)];\n"
        "    float f3  = f_src[3ul  * n + z0   + ym_b + ulong(x)];\n"
        "    float f4  = f_src[4ul  * n + z0   + yp_b + ulong(x)];\n"
        "    float f5  = f_src[5ul  * n + zm_b + y0   + ulong(x)];\n"
        "    float f6  = f_src[6ul  * n + zp_b + y0   + ulong(x)];\n"
        "    float f7  = f_src[7ul  * n + z0   + ym_b + ulong(xm)];\n"
        "    float f8  = f_src[8ul  * n + z0   + yp_b + ulong(xp)];\n"
        "    float f9  = f_src[9ul  * n + z0   + yp_b + ulong(xm)];\n"
        "    float f10 = f_src[10ul * n + z0   + ym_b + ulong(xp)];\n"
        "    float f11 = f_src[11ul * n + zm_b + y0   + ulong(xm)];\n"
        "    float f12 = f_src[12ul * n + zp_b + y0   + ulong(xp)];\n"
        "    float f13 = f_src[13ul * n + zp_b + y0   + ulong(xm)];\n"
        "    float f14 = f_src[14ul * n + zm_b + y0   + ulong(xp)];\n"
        "    float f15 = f_src[15ul * n + zm_b + ym_b + ulong(x)];\n"
        "    float f16 = f_src[16ul * n + zp_b + yp_b + ulong(x)];\n"
        "    float f17 = f_src[17ul * n + zp_b + ym_b + ulong(x)];\n"
        "    float f18 = f_src[18ul * n + zm_b + yp_b + ulong(x)];\n"
        "\n"
        "    float rho = (((f0 + f1 + f2) + (f3 + f4 + f5 + f6)) +\n"
        "                 ((f7 + f8 + f9 + f10) + (f11 + f12 + f13 + f14)) +\n"
        "                 (f15 + f16 + f17 + f18));\n"
        "    float mx = (f1 - f2) + (f7 - f8) + (f9 - f10) + (f11 - f12) + (f13 - f14);\n"
        "    float my = (f3 - f4) + (f7 - f8) - (f9 - f10) + (f15 - f16) + (f17 - f18);\n"
        "    float mz = (f5 - f6) + (f11 - f12) - (f13 - f14) + (f15 - f16) - (f17 - f18);\n"
        "    float invr = rho > 0.0f ? (1.0f / rho) : 0.0f;\n"
        "    float ux = mx * invr, uy = my * invr, uz = mz * invr;\n"
        "    float u2 = fma(-1.5f, fma(ux, ux, fma(uy, uy, uz * uz)), 1.0f);\n"
        "    float om = P.omega, om1 = P.om1;\n"
        "    f_dst[idx] = fma(om, (1.0f / 3.0f) * rho * u2, om1 * f0);\n"
        "    float wf = (1.0f / 18.0f) * rho;\n"
        "    float we = (1.0f / 36.0f) * rho;\n"
        "    float cf = 1.0f / 6.0f;\n"
        "    float ce = 1.0f / 12.0f;\n"
        "    collide_pair(f_dst, n, idx, 1u,  2u,  f1,  f2,  om, om1, wf, u2, ux,      cf * P.fx);\n"
        "    collide_pair(f_dst, n, idx, 3u,  4u,  f3,  f4,  om, om1, wf, u2, uy,      cf * P.fy);\n"
        "    collide_pair(f_dst, n, idx, 5u,  6u,  f5,  f6,  om, om1, wf, u2, uz,      cf * P.fz);\n"
        "    collide_pair(f_dst, n, idx, 7u,  8u,  f7,  f8,  om, om1, we, u2, ux + uy, ce * (P.fx + P.fy));\n"
        "    collide_pair(f_dst, n, idx, 9u,  10u, f9,  f10, om, om1, we, u2, ux - uy, ce * (P.fx - P.fy));\n"
        "    collide_pair(f_dst, n, idx, 11u, 12u, f11, f12, om, om1, we, u2, ux + uz, ce * (P.fx + P.fz));\n"
        "    collide_pair(f_dst, n, idx, 13u, 14u, f13, f14, om, om1, we, u2, ux - uz, ce * (P.fx - P.fz));\n"
        "    collide_pair(f_dst, n, idx, 15u, 16u, f15, f16, om, om1, we, u2, uy + uz, ce * (P.fy + P.fz));\n"
        "    collide_pair(f_dst, n, idx, 17u, 18u, f17, f18, om, om1, we, u2, uy - uz, ce * (P.fy - P.fz));\n"
        "}\n"
        "\n"
        "kernel void lbm_step_solid(\n"
        "    device const float *f_src [[buffer(0)]],\n"
        "    device float *f_dst [[buffer(1)]],\n"
        "    device const uchar *solid [[buffer(2)]],\n"
        "    constant LbmP &P [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x, y = gid.y, z = P.z_start + gid.z;\n"
        "    if (x >= P.nx || y >= P.ny || z >= P.z_end) return;\n"
        "    ulong nx = ulong(P.nx);\n"
        "    ulong plane = nx * ulong(P.ny);\n"
        "    ulong n = plane * ulong(P.nz);\n"
        "    ulong idx = ulong(z) * plane + ulong(y) * nx + ulong(x);\n"
        "    if (solid[idx] != 0u) {\n"
        "        for (uint q = 0u; q < 19u; q++) f_dst[ulong(q) * n + idx] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    uint xs[3] = {wdec(x, P.nx), x, winc(x, P.nx)};\n"
        "    uint ys[3] = {wdec(y, P.ny), y, winc(y, P.ny)};\n"
        "    uint zs[3] = {wdec(z, P.nz), z, winc(z, P.nz)};\n"
        "    float fi[19];\n"
        "    fi[0] = f_src[idx];\n"
        "    for (uint q = 1u; q < 19u; q++) {\n"
        "        uint sx = xs[1 - kCx[q]];\n"
        "        uint sy = ys[1 - kCy[q]];\n"
        "        uint sz = zs[1 - kCz[q]];\n"
        "        ulong sidx = ulong(sz) * plane + ulong(sy) * nx + ulong(sx);\n"
        "        fi[q] = (solid[sidx] != 0u)\n"
        "                    ? f_src[ulong(kOpp[q]) * n + idx]\n"
        "                    : f_src[ulong(q) * n + sidx];\n"
        "    }\n"
        "    float rho = fi[0];\n"
        "    for (uint q = 1u; q < 19u; q++) rho += fi[q];\n"
        "    float mx = (fi[1] - fi[2]) + (fi[7] - fi[8]) + (fi[9] - fi[10]) + (fi[11] - fi[12]) + (fi[13] - fi[14]);\n"
        "    float my = (fi[3] - fi[4]) + (fi[7] - fi[8]) - (fi[9] - fi[10]) + (fi[15] - fi[16]) + (fi[17] - fi[18]);\n"
        "    float mz = (fi[5] - fi[6]) + (fi[11] - fi[12]) - (fi[13] - fi[14]) + (fi[15] - fi[16]) - (fi[17] - fi[18]);\n"
        "    float invr = rho > 0.0f ? (1.0f / rho) : 0.0f;\n"
        "    float ux = mx * invr, uy = my * invr, uz = mz * invr;\n"
        "    float u2 = fma(-1.5f, fma(ux, ux, fma(uy, uy, uz * uz)), 1.0f);\n"
        "    float om = P.omega, om1 = P.om1;\n"
        "    f_dst[idx] = fma(om, (1.0f / 3.0f) * rho * u2, om1 * fi[0]);\n"
        "    float wf = (1.0f / 18.0f) * rho, we = (1.0f / 36.0f) * rho;\n"
        "    float cf = 1.0f / 6.0f, ce = 1.0f / 12.0f;\n"
        "    collide_pair(f_dst, n, idx, 1u,  2u,  fi[1],  fi[2],  om, om1, wf, u2, ux,      cf * P.fx);\n"
        "    collide_pair(f_dst, n, idx, 3u,  4u,  fi[3],  fi[4],  om, om1, wf, u2, uy,      cf * P.fy);\n"
        "    collide_pair(f_dst, n, idx, 5u,  6u,  fi[5],  fi[6],  om, om1, wf, u2, uz,      cf * P.fz);\n"
        "    collide_pair(f_dst, n, idx, 7u,  8u,  fi[7],  fi[8],  om, om1, we, u2, ux + uy, ce * (P.fx + P.fy));\n"
        "    collide_pair(f_dst, n, idx, 9u,  10u, fi[9],  fi[10], om, om1, we, u2, ux - uy, ce * (P.fx - P.fy));\n"
        "    collide_pair(f_dst, n, idx, 11u, 12u, fi[11], fi[12], om, om1, we, u2, ux + uz, ce * (P.fx + P.fz));\n"
        "    collide_pair(f_dst, n, idx, 13u, 14u, fi[13], fi[14], om, om1, we, u2, ux - uz, ce * (P.fx - P.fz));\n"
        "    collide_pair(f_dst, n, idx, 15u, 16u, fi[15], fi[16], om, om1, we, u2, uy + uz, ce * (P.fy + P.fz));\n"
        "    collide_pair(f_dst, n, idx, 17u, 18u, fi[17], fi[18], om, om1, we, u2, uy - uz, ce * (P.fy - P.fz));\n"
        "}\n"
        "\n"
        "kernel void lbm_macro_fluid(\n"
        "    device const float *f [[buffer(0)]],\n"
        "    device float *rho_out [[buffer(1)]],\n"
        "    device float *u_out [[buffer(2)]],\n"
        "    constant LbmP &P [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x, y = gid.y, z = P.z_start + gid.z;\n"
        "    if (x >= P.nx || y >= P.ny || z >= P.z_end) return;\n"
        "    ulong plane = ulong(P.nx) * ulong(P.ny);\n"
        "    ulong n = plane * ulong(P.nz);\n"
        "    ulong idx = ulong(z) * plane + ulong(y) * ulong(P.nx) + ulong(x);\n"
        "    float f0 = f[idx];\n"
        "    float f1 = f[1ul*n+idx], f2 = f[2ul*n+idx], f3 = f[3ul*n+idx], f4 = f[4ul*n+idx];\n"
        "    float f5 = f[5ul*n+idx], f6 = f[6ul*n+idx], f7 = f[7ul*n+idx], f8 = f[8ul*n+idx];\n"
        "    float f9 = f[9ul*n+idx], f10 = f[10ul*n+idx], f11 = f[11ul*n+idx], f12 = f[12ul*n+idx];\n"
        "    float f13 = f[13ul*n+idx], f14 = f[14ul*n+idx], f15 = f[15ul*n+idx], f16 = f[16ul*n+idx];\n"
        "    float f17 = f[17ul*n+idx], f18 = f[18ul*n+idx];\n"
        "    float rho = (((f0 + f1 + f2) + (f3 + f4 + f5 + f6)) +\n"
        "                 ((f7 + f8 + f9 + f10) + (f11 + f12 + f13 + f14)) +\n"
        "                 (f15 + f16 + f17 + f18));\n"
        "    float mx = (f1 - f2) + (f7 - f8) + (f9 - f10) + (f11 - f12) + (f13 - f14);\n"
        "    float my = (f3 - f4) + (f7 - f8) - (f9 - f10) + (f15 - f16) + (f17 - f18);\n"
        "    float mz = (f5 - f6) + (f11 - f12) - (f13 - f14) + (f15 - f16) - (f17 - f18);\n"
        "    float invr = rho > 0.0f ? (1.0f / rho) : 0.0f;\n"
        "    rho_out[idx] = rho;\n"
        "    u_out[idx] = mx * invr;\n"
        "    u_out[n + idx] = my * invr;\n"
        "    u_out[2ul * n + idx] = mz * invr;\n"
        "}\n"
        "\n"
        "kernel void lbm_macro_solid(\n"
        "    device const float *f [[buffer(0)]],\n"
        "    device const uchar *solid [[buffer(1)]],\n"
        "    device float *rho_out [[buffer(2)]],\n"
        "    device float *u_out [[buffer(3)]],\n"
        "    constant LbmP &P [[buffer(4)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x, y = gid.y, z = P.z_start + gid.z;\n"
        "    if (x >= P.nx || y >= P.ny || z >= P.z_end) return;\n"
        "    ulong plane = ulong(P.nx) * ulong(P.ny);\n"
        "    ulong n = plane * ulong(P.nz);\n"
        "    ulong idx = ulong(z) * plane + ulong(y) * ulong(P.nx) + ulong(x);\n"
        "    if (solid[idx] != 0u) {\n"
        "        rho_out[idx] = 0.0f;\n"
        "        u_out[idx] = 0.0f; u_out[n + idx] = 0.0f; u_out[2ul * n + idx] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    float f0 = f[idx];\n"
        "    float f1 = f[1ul*n+idx], f2 = f[2ul*n+idx], f3 = f[3ul*n+idx], f4 = f[4ul*n+idx];\n"
        "    float f5 = f[5ul*n+idx], f6 = f[6ul*n+idx], f7 = f[7ul*n+idx], f8 = f[8ul*n+idx];\n"
        "    float f9 = f[9ul*n+idx], f10 = f[10ul*n+idx], f11 = f[11ul*n+idx], f12 = f[12ul*n+idx];\n"
        "    float f13 = f[13ul*n+idx], f14 = f[14ul*n+idx], f15 = f[15ul*n+idx], f16 = f[16ul*n+idx];\n"
        "    float f17 = f[17ul*n+idx], f18 = f[18ul*n+idx];\n"
        "    float rho = (((f0 + f1 + f2) + (f3 + f4 + f5 + f6)) +\n"
        "                 ((f7 + f8 + f9 + f10) + (f11 + f12 + f13 + f14)) +\n"
        "                 (f15 + f16 + f17 + f18));\n"
        "    float mx = (f1 - f2) + (f7 - f8) + (f9 - f10) + (f11 - f12) + (f13 - f14);\n"
        "    float my = (f3 - f4) + (f7 - f8) - (f9 - f10) + (f15 - f16) + (f17 - f18);\n"
        "    float mz = (f5 - f6) + (f11 - f12) - (f13 - f14) + (f15 - f16) - (f17 - f18);\n"
        "    float invr = rho > 0.0f ? (1.0f / rho) : 0.0f;\n"
        "    rho_out[idx] = rho;\n"
        "    u_out[idx] = mx * invr;\n"
        "    u_out[n + idx] = my * invr;\n"
        "    u_out[2ul * n + idx] = mz * invr;\n"
        "}\n"
        "\n"
        "static inline uint exact_large_f32_mod(float p, uint dim) {\n"
        "    uint bits = as_type<uint>(p);\n"
        "    uint sign = bits >> 31;\n"
        "    uint s = ((bits >> 23) & 0xffu) - 150u;\n"
        "    uint r = ((bits & 0x7fffffu) | 0x800000u) % dim;\n"
        "    uint base = 2u % dim;\n"
        "    while (s > 0u) {\n"
        "        if ((s & 1u) != 0u) r = (r * base) % dim;\n"
        "        base = (base * base) % dim;\n"
        "        s >>= 1;\n"
        "    }\n"
        "    if (sign != 0u && r != 0u) r = dim - r;\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline void sample_axis(float p, uint dim, uint bc,\n"
        "                               thread int &i0, thread int &i1, thread float &fr) {\n"
        "    if (!isfinite(p)) {\n"
        "        int oob = (bc == 0u) ? -1 : 0;\n"
        "        i0 = oob; i1 = oob; fr = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    if (bc == 2u) {\n"
        "        if (!(p >= -8388608.0f && p <= 8388608.0f)) {\n"
        "            uint r = exact_large_f32_mod(p, dim);\n"
        "            i0 = int(r);\n"
        "            i1 = (r + 1u < dim) ? int(r + 1u) : 0;\n"
        "            fr = 0.0f;\n"
        "            return;\n"
        "        }\n"
        "        if ((dim & (dim - 1u)) == 0u) {\n"
        "            float fl = floor(p);\n"
        "            int k0 = int(fl);\n"
        "            uint m = dim - 1u;\n"
        "            i0 = int(uint(k0) & m);\n"
        "            i1 = int((uint(k0) + 1u) & m);\n"
        "            fr = p - fl;\n"
        "            return;\n"
        "        }\n"
        "        float fd = float(dim);\n"
        "        float w = p - floor(p / fd) * fd;\n"
        "        if (w < 0.0f) w += fd;\n"
        "        if (!(w >= 0.0f && w < fd)) w = 0.0f;\n"
        "        int k0 = int(floor(w));\n"
        "        k0 = clamp(k0, 0, int(dim) - 1);\n"
        "        i0 = k0;\n"
        "        i1 = (k0 + 1 < int(dim)) ? (k0 + 1) : 0;\n"
        "        fr = w - float(k0);\n"
        "    } else if (bc == 1u) {\n"
        "        float hi = float(dim - 1u);\n"
        "        float w = clamp(p, 0.0f, hi);\n"
        "        int k0 = int(floor(w));\n"
        "        if (k0 >= int(dim) - 1) {\n"
        "            i0 = int(dim) - 1; i1 = i0; fr = 0.0f;\n"
        "        } else {\n"
        "            i0 = k0; i1 = k0 + 1; fr = w - float(k0);\n"
        "        }\n"
        "    } else {\n"
        "        if (!(p >= -1.0f && p < float(dim))) {\n"
        "            i0 = -1; i1 = -1; fr = 0.0f;\n"
        "            return;\n"
        "        }\n"
        "        int k0 = int(floor(p));\n"
        "        fr = p - float(k0);\n"
        "        i0 = (k0 >= 0 && k0 < int(dim)) ? k0 : -1;\n"
        "        i1 = (k0 + 1 >= 0 && k0 + 1 < int(dim)) ? (k0 + 1) : -1;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float ld_dir(device const float *a, ulong plane, ulong nx,\n"
        "                           int ix, int iy, int iz) {\n"
        "    if (ix < 0 || iy < 0 || iz < 0) return 0.0f;\n"
        "    return a[ulong(iz) * plane + ulong(iy) * nx + ulong(ix)];\n"
        "}\n"
        "\n"
        "static inline float trilin_sample(device const float *src, ulong plane, ulong nx,\n"
        "                                  int ix0, int ix1, int iy0, int iy1, int iz0, int iz1,\n"
        "                                  float fx, float fy, float fz, uint bc) {\n"
        "    float v000, v100, v010, v110, v001, v101, v011, v111;\n"
        "    if (bc == 0u && (ix0 < 0 || ix1 < 0 || iy0 < 0 || iy1 < 0 || iz0 < 0 || iz1 < 0)) {\n"
        "        v000 = ld_dir(src, plane, nx, ix0, iy0, iz0);\n"
        "        v100 = ld_dir(src, plane, nx, ix1, iy0, iz0);\n"
        "        v010 = ld_dir(src, plane, nx, ix0, iy1, iz0);\n"
        "        v110 = ld_dir(src, plane, nx, ix1, iy1, iz0);\n"
        "        v001 = ld_dir(src, plane, nx, ix0, iy0, iz1);\n"
        "        v101 = ld_dir(src, plane, nx, ix1, iy0, iz1);\n"
        "        v011 = ld_dir(src, plane, nx, ix0, iy1, iz1);\n"
        "        v111 = ld_dir(src, plane, nx, ix1, iy1, iz1);\n"
        "    } else {\n"
        "        ulong z0 = ulong(iz0) * plane, z1 = ulong(iz1) * plane;\n"
        "        ulong y0 = ulong(iy0) * nx,    y1 = ulong(iy1) * nx;\n"
        "        v000 = src[z0 + y0 + ulong(ix0)]; v100 = src[z0 + y0 + ulong(ix1)];\n"
        "        v010 = src[z0 + y1 + ulong(ix0)]; v110 = src[z0 + y1 + ulong(ix1)];\n"
        "        v001 = src[z1 + y0 + ulong(ix0)]; v101 = src[z1 + y0 + ulong(ix1)];\n"
        "        v011 = src[z1 + y1 + ulong(ix0)]; v111 = src[z1 + y1 + ulong(ix1)];\n"
        "    }\n"
        "    float c00 = fma(fx, v100 - v000, v000);\n"
        "    float c10 = fma(fx, v110 - v010, v010);\n"
        "    float c01 = fma(fx, v101 - v001, v001);\n"
        "    float c11 = fma(fx, v111 - v011, v011);\n"
        "    float c0  = fma(fy, c10 - c00, c00);\n"
        "    float c1  = fma(fy, c11 - c01, c01);\n"
        "    return fma(fz, c1 - c0, c0);\n"
        "}\n"
        "\n"
        "static inline float2 minmax8_sample(device const float *src, ulong plane, ulong nx,\n"
        "                                    int ix0, int ix1, int iy0, int iy1, int iz0, int iz1,\n"
        "                                    uint bc) {\n"
        "    float v000, v100, v010, v110, v001, v101, v011, v111;\n"
        "    if (bc == 0u && (ix0 < 0 || ix1 < 0 || iy0 < 0 || iy1 < 0 || iz0 < 0 || iz1 < 0)) {\n"
        "        v000 = ld_dir(src, plane, nx, ix0, iy0, iz0);\n"
        "        v100 = ld_dir(src, plane, nx, ix1, iy0, iz0);\n"
        "        v010 = ld_dir(src, plane, nx, ix0, iy1, iz0);\n"
        "        v110 = ld_dir(src, plane, nx, ix1, iy1, iz0);\n"
        "        v001 = ld_dir(src, plane, nx, ix0, iy0, iz1);\n"
        "        v101 = ld_dir(src, plane, nx, ix1, iy0, iz1);\n"
        "        v011 = ld_dir(src, plane, nx, ix0, iy1, iz1);\n"
        "        v111 = ld_dir(src, plane, nx, ix1, iy1, iz1);\n"
        "    } else {\n"
        "        ulong z0 = ulong(iz0) * plane, z1 = ulong(iz1) * plane;\n"
        "        ulong y0 = ulong(iy0) * nx,    y1 = ulong(iy1) * nx;\n"
        "        v000 = src[z0 + y0 + ulong(ix0)]; v100 = src[z0 + y0 + ulong(ix1)];\n"
        "        v010 = src[z0 + y1 + ulong(ix0)]; v110 = src[z0 + y1 + ulong(ix1)];\n"
        "        v001 = src[z1 + y0 + ulong(ix0)]; v101 = src[z1 + y0 + ulong(ix1)];\n"
        "        v011 = src[z1 + y1 + ulong(ix0)]; v111 = src[z1 + y1 + ulong(ix1)];\n"
        "    }\n"
        "    float lo = min(min(min(v000, v100), min(v010, v110)),\n"
        "                   min(min(v001, v101), min(v011, v111)));\n"
        "    float hi = max(max(max(v000, v100), max(v010, v110)),\n"
        "                   max(max(v001, v101), max(v011, v111)));\n"
        "    return float2(lo, hi);\n"
        "}\n"
        "\n"
        "kernel void advect_sl(\n"
        "    device const float *phi_in [[buffer(0)]],\n"
        "    device const float *u_b [[buffer(1)]],\n"
        "    device float *phi_out [[buffer(2)]],\n"
        "    constant AdvectP &P [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x, y = gid.y, z = P.z_start + gid.z;\n"
        "    if (x >= P.nx || y >= P.ny || z >= P.z_end) return;\n"
        "    ulong nx = ulong(P.nx), plane = nx * ulong(P.ny), n = plane * ulong(P.nz);\n"
        "    ulong idx = ulong(z) * plane + ulong(y) * nx + ulong(x);\n"
        "    float px = float(x) - P.dt_over_h * u_b[idx];\n"
        "    float py = float(y) - P.dt_over_h * u_b[n + idx];\n"
        "    float pz = float(z) - P.dt_over_h * u_b[2ul * n + idx];\n"
        "    int ix0, ix1, iy0, iy1, iz0, iz1;\n"
        "    float fx, fy, fz;\n"
        "    sample_axis(px, P.nx, P.bc, ix0, ix1, fx);\n"
        "    sample_axis(py, P.ny, P.bc, iy0, iy1, fy);\n"
        "    sample_axis(pz, P.nz, P.bc, iz0, iz1, fz);\n"
        "    for (uint ch = 0u; ch < P.channels; ch++) {\n"
        "        ulong co = ulong(ch) * n;\n"
        "        phi_out[co + idx] = trilin_sample(phi_in + co, plane, nx,\n"
        "            ix0, ix1, iy0, iy1, iz0, iz1, fx, fy, fz, P.bc);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void advect_mc_corr(\n"
        "    device const float *phi_in [[buffer(0)]],\n"
        "    device const float *phi_hat [[buffer(1)]],\n"
        "    device const float *u_b [[buffer(2)]],\n"
        "    device float *phi_out [[buffer(3)]],\n"
        "    constant AdvectP &P [[buffer(4)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x, y = gid.y, z = P.z_start + gid.z;\n"
        "    if (x >= P.nx || y >= P.ny || z >= P.z_end) return;\n"
        "    ulong nx = ulong(P.nx), plane = nx * ulong(P.ny), n = plane * ulong(P.nz);\n"
        "    ulong idx = ulong(z) * plane + ulong(y) * nx + ulong(x);\n"
        "    float dux = P.dt_over_h * u_b[idx];\n"
        "    float duy = P.dt_over_h * u_b[n + idx];\n"
        "    float duz = P.dt_over_h * u_b[2ul * n + idx];\n"
        "    int rx0, rx1, ry0, ry1, rz0, rz1;\n"
        "    float rfx, rfy, rfz;\n"
        "    sample_axis(float(x) + dux, P.nx, P.bc, rx0, rx1, rfx);\n"
        "    sample_axis(float(y) + duy, P.ny, P.bc, ry0, ry1, rfy);\n"
        "    sample_axis(float(z) + duz, P.nz, P.bc, rz0, rz1, rfz);\n"
        "    int fx0, fx1, fy0, fy1, fz0, fz1;\n"
        "    float ffx, ffy, ffz;\n"
        "    sample_axis(float(x) - dux, P.nx, P.bc, fx0, fx1, ffx);\n"
        "    sample_axis(float(y) - duy, P.ny, P.bc, fy0, fy1, ffy);\n"
        "    sample_axis(float(z) - duz, P.nz, P.bc, fz0, fz1, ffz);\n"
        "    for (uint ch = 0u; ch < P.channels; ch++) {\n"
        "        ulong co = ulong(ch) * n;\n"
        "        float rev = trilin_sample(phi_hat + co, plane, nx,\n"
        "            rx0, rx1, ry0, ry1, rz0, rz1, rfx, rfy, rfz, P.bc);\n"
        "        float2 mm = minmax8_sample(phi_in + co, plane, nx,\n"
        "            fx0, fx1, fy0, fy1, fz0, fz1, P.bc);\n"
        "        float corr = fma(0.5f, phi_in[co + idx] - rev, phi_hat[co + idx]);\n"
        "        phi_out[co + idx] = clamp(corr, mm.x, mm.y);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float mg_ld(device const float *p, ulong plane, uint nx, uint ny, uint nz,\n"
        "                          int x, int y, int z, uint bc, float dir_ghost) {\n"
        "    float scale = 1.0f;\n"
        "    if (bc == 0u) {\n"
        "        if (dir_ghost == 0.0f) {\n"
        "            if (x < 0 || x >= int(nx) || y < 0 || y >= int(ny) || z < 0 || z >= int(nz)) return 0.0f;\n"
        "        } else {\n"
        "            if (x < 0) { x = 0; scale *= -dir_ghost; } else if (x >= int(nx)) { x = int(nx) - 1; scale *= -dir_ghost; }\n"
        "            if (y < 0) { y = 0; scale *= -dir_ghost; } else if (y >= int(ny)) { y = int(ny) - 1; scale *= -dir_ghost; }\n"
        "            if (z < 0) { z = 0; scale *= -dir_ghost; } else if (z >= int(nz)) { z = int(nz) - 1; scale *= -dir_ghost; }\n"
        "        }\n"
        "    } else if (bc == 1u) {\n"
        "        x = clamp(x, 0, int(nx) - 1);\n"
        "        y = clamp(y, 0, int(ny) - 1);\n"
        "        z = clamp(z, 0, int(nz) - 1);\n"
        "    } else {\n"
        "        if (x < 0) x += int(nx); else if (x >= int(nx)) x -= int(nx);\n"
        "        if (y < 0) y += int(ny); else if (y >= int(ny)) y -= int(ny);\n"
        "        if (z < 0) z += int(nz); else if (z >= int(nz)) z -= int(nz);\n"
        "    }\n"
        "    return scale * p[ulong(z) * plane + ulong(y) * ulong(nx) + ulong(x)];\n"
        "}\n"
        "\n"
        "static inline uint torus_3color(uint x, uint y, uint z, uint nx, uint ny, uint nz) {\n"
        "    uint cx = (((nx & 1u) != 0u) && (x + 1u == nx)) ? 2u : (x & 1u);\n"
        "    uint cy = (((ny & 1u) != 0u) && (y + 1u == ny)) ? 2u : (y & 1u);\n"
        "    uint cz = (((nz & 1u) != 0u) && (z + 1u == nz)) ? 2u : (z & 1u);\n"
        "    return (cx + cy + cz) % 3u;\n"
        "}\n"
        "\n"
        "kernel void mg_rbgs(\n"
        "    device float *p [[buffer(0)]],\n"
        "    device const float *rhs [[buffer(1)]],\n"
        "    constant MgP &P [[buffer(2)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint y = gid.y, z = gid.z;\n"
        "    uint x;\n"
        "    if (P.n_colors == 3u) {\n"
        "        x = gid.x;\n"
        "        if (x >= P.nx || y >= P.ny || z >= P.nz) return;\n"
        "        if (torus_3color(x, y, z, P.nx, P.ny, P.nz) != P.color) return;\n"
        "    } else {\n"
        "        x = (gid.x << 1) + ((y + z + P.color) & 1u);\n"
        "        if (x >= P.nx || y >= P.ny || z >= P.nz) return;\n"
        "    }\n"
        "    ulong nx = ulong(P.nx), plane = nx * ulong(P.ny);\n"
        "    ulong idx = ulong(z) * plane + ulong(y) * nx + ulong(x);\n"
        "    float sum, deg = 6.0f;\n"
        "    if (x > 0u && x + 1u < P.nx && y > 0u && y + 1u < P.ny && z > 0u && z + 1u < P.nz) {\n"
        "        sum = (p[idx - 1ul] + p[idx + 1ul]) + (p[idx - nx] + p[idx + nx]) +\n"
        "              (p[idx - plane] + p[idx + plane]);\n"
        "        if (P.helmholtz_a > 0.0f) {\n"
        "            p[idx] = fma(P.helmholtz_a, sum, rhs[idx]) / fma(P.helmholtz_a, 6.0f, 1.0f);\n"
        "        } else {\n"
        "            p[idx] = fma(P.h2, rhs[idx], sum) * (1.0f / 6.0f);\n"
        "        }\n"
        "        return;\n"
        "    } else if (P.bc == 1u) {\n"
        "        sum = 0.0f; float d = 0.0f;\n"
        "        if (x > 0u)        { sum += p[idx - 1ul];   d += 1.0f; }\n"
        "        if (x + 1u < P.nx) { sum += p[idx + 1ul];   d += 1.0f; }\n"
        "        if (y > 0u)        { sum += p[idx - nx];    d += 1.0f; }\n"
        "        if (y + 1u < P.ny) { sum += p[idx + nx];    d += 1.0f; }\n"
        "        if (z > 0u)        { sum += p[idx - plane]; d += 1.0f; }\n"
        "        if (z + 1u < P.nz) { sum += p[idx + plane]; d += 1.0f; }\n"
        "        deg = d;\n"
        "    } else if (P.bc == 0u && P.dir_ghost > 0.0f) {\n"
        "        sum = 0.0f; float oob = 0.0f;\n"
        "        if (x > 0u)        { sum += p[idx - 1ul];   } else { oob += 1.0f; }\n"
        "        if (x + 1u < P.nx) { sum += p[idx + 1ul];   } else { oob += 1.0f; }\n"
        "        if (y > 0u)        { sum += p[idx - nx];    } else { oob += 1.0f; }\n"
        "        if (y + 1u < P.ny) { sum += p[idx + nx];    } else { oob += 1.0f; }\n"
        "        if (z > 0u)        { sum += p[idx - plane]; } else { oob += 1.0f; }\n"
        "        if (z + 1u < P.nz) { sum += p[idx + plane]; } else { oob += 1.0f; }\n"
        "        deg = fma(P.dir_ghost, oob, 6.0f);\n"
        "    } else {\n"
        "        sum = mg_ld(p, plane, P.nx, P.ny, P.nz, int(x)-1, int(y), int(z), P.bc, 0.0f) +\n"
        "              mg_ld(p, plane, P.nx, P.ny, P.nz, int(x)+1, int(y), int(z), P.bc, 0.0f) +\n"
        "              mg_ld(p, plane, P.nx, P.ny, P.nz, int(x), int(y)-1, int(z), P.bc, 0.0f) +\n"
        "              mg_ld(p, plane, P.nx, P.ny, P.nz, int(x), int(y)+1, int(z), P.bc, 0.0f) +\n"
        "              mg_ld(p, plane, P.nx, P.ny, P.nz, int(x), int(y), int(z)-1, P.bc, 0.0f) +\n"
        "              mg_ld(p, plane, P.nx, P.ny, P.nz, int(x), int(y), int(z)+1, P.bc, 0.0f);\n"
        "    }\n"
        "    if (P.helmholtz_a > 0.0f) {\n"
        "        p[idx] = fma(P.helmholtz_a, sum, rhs[idx]) / fma(P.helmholtz_a, deg, 1.0f);\n"
        "    } else {\n"
        "        p[idx] = deg > 0.0f ? (fma(P.h2, rhs[idx], sum) / deg) : 0.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float tg_ld(threadgroup const float *sm, uint plane, uint nx, uint ny, uint nz,\n"
        "                          int x, int y, int z, uint bc) {\n"
        "    if (bc == 0u) {\n"
        "        if (x < 0 || x >= int(nx) || y < 0 || y >= int(ny) || z < 0 || z >= int(nz)) return 0.0f;\n"
        "    } else if (bc == 1u) {\n"
        "        x = clamp(x, 0, int(nx) - 1);\n"
        "        y = clamp(y, 0, int(ny) - 1);\n"
        "        z = clamp(z, 0, int(nz) - 1);\n"
        "    } else {\n"
        "        if (x < 0) x += int(nx); else if (x >= int(nx)) x -= int(nx);\n"
        "        if (y < 0) y += int(ny); else if (y >= int(ny)) y -= int(ny);\n"
        "        if (z < 0) z += int(nz); else if (z >= int(nz)) z -= int(nz);\n"
        "    }\n"
        "    return sm[uint(z) * plane + uint(y) * nx + uint(x)];\n"
        "}\n"
        "\n"
        "kernel void mg_coarse_rbgs_tg(\n"
        "    device float *p [[buffer(0)]],\n"
        "    device const float *rhs [[buffer(1)]],\n"
        "    constant MgP &P [[buffer(2)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float sm_p[1024];\n"
        "    threadgroup float sm_r[1024];\n"
        "    uint nx = P.nx, ny = P.ny, nz = P.nz;\n"
        "    uint plane = nx * ny;\n"
        "    uint n = plane * nz;\n"
        "    for (uint i = lid; i < n; i += 256u) {\n"
        "        sm_p[i] = p[i];\n"
        "        sm_r[i] = rhs[i];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint nc = P.n_colors == 3u ? 3u : 2u;\n"
        "    for (uint it = 0u; it < P.iters; it++) {\n"
        "        for (uint col = 0u; col < nc; col++) {\n"
        "            for (uint i = lid; i < n; i += 256u) {\n"
        "                uint z = i / plane;\n"
        "                uint rem = i - z * plane;\n"
        "                uint y = rem / nx;\n"
        "                uint x = rem - y * nx;\n"
        "                uint mc = (nc == 3u) ? torus_3color(x, y, z, nx, ny, nz) : ((x + y + z) & 1u);\n"
        "                if (mc != col) continue;\n"
        "                float sum, deg = 6.0f;\n"
        "                if (P.bc == 1u) {\n"
        "                    sum = 0.0f; float d = 0.0f;\n"
        "                    if (x > 0u)      { sum += sm_p[i - 1u];    d += 1.0f; }\n"
        "                    if (x + 1u < nx) { sum += sm_p[i + 1u];    d += 1.0f; }\n"
        "                    if (y > 0u)      { sum += sm_p[i - nx];    d += 1.0f; }\n"
        "                    if (y + 1u < ny) { sum += sm_p[i + nx];    d += 1.0f; }\n"
        "                    if (z > 0u)      { sum += sm_p[i - plane]; d += 1.0f; }\n"
        "                    if (z + 1u < nz) { sum += sm_p[i + plane]; d += 1.0f; }\n"
        "                    deg = d;\n"
        "                } else if (P.bc == 0u && P.dir_ghost > 0.0f) {\n"
        "                    sum = 0.0f; float oob = 0.0f;\n"
        "                    if (x > 0u)      { sum += sm_p[i - 1u];    } else { oob += 1.0f; }\n"
        "                    if (x + 1u < nx) { sum += sm_p[i + 1u];    } else { oob += 1.0f; }\n"
        "                    if (y > 0u)      { sum += sm_p[i - nx];    } else { oob += 1.0f; }\n"
        "                    if (y + 1u < ny) { sum += sm_p[i + nx];    } else { oob += 1.0f; }\n"
        "                    if (z > 0u)      { sum += sm_p[i - plane]; } else { oob += 1.0f; }\n"
        "                    if (z + 1u < nz) { sum += sm_p[i + plane]; } else { oob += 1.0f; }\n"
        "                    deg = fma(P.dir_ghost, oob, 6.0f);\n"
        "                } else {\n"
        "                    sum = tg_ld(sm_p, plane, nx, ny, nz, int(x)-1, int(y), int(z), P.bc) +\n"
        "                          tg_ld(sm_p, plane, nx, ny, nz, int(x)+1, int(y), int(z), P.bc) +\n"
        "                          tg_ld(sm_p, plane, nx, ny, nz, int(x), int(y)-1, int(z), P.bc) +\n"
        "                          tg_ld(sm_p, plane, nx, ny, nz, int(x), int(y)+1, int(z), P.bc) +\n"
        "                          tg_ld(sm_p, plane, nx, ny, nz, int(x), int(y), int(z)-1, P.bc) +\n"
        "                          tg_ld(sm_p, plane, nx, ny, nz, int(x), int(y), int(z)+1, P.bc);\n"
        "                }\n"
        "                sm_p[i] = deg > 0.0f ? (fma(P.h2, sm_r[i], sum) / deg) : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    for (uint i = lid; i < n; i += 256u) {\n"
        "        p[i] = sm_p[i];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mg_resid(\n"
        "    device const float *p [[buffer(0)]],\n"
        "    device const float *rhs [[buffer(1)]],\n"
        "    device float *r_out [[buffer(2)]],\n"
        "    constant MgP &P [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x, y = gid.y, z = gid.z;\n"
        "    if (x >= P.nx || y >= P.ny || z >= P.nz) return;\n"
        "    ulong nx = ulong(P.nx), plane = nx * ulong(P.ny);\n"
        "    ulong idx = ulong(z) * plane + ulong(y) * nx + ulong(x);\n"
        "    float s;\n"
        "    if (x > 0u && x + 1u < P.nx && y > 0u && y + 1u < P.ny && z > 0u && z + 1u < P.nz) {\n"
        "        s = (p[idx - 1ul] + p[idx + 1ul]) + (p[idx - nx] + p[idx + nx]) +\n"
        "            (p[idx - plane] + p[idx + plane]);\n"
        "    } else {\n"
        "        s = mg_ld(p, plane, P.nx, P.ny, P.nz, int(x)-1, int(y), int(z), P.bc, P.dir_ghost) +\n"
        "            mg_ld(p, plane, P.nx, P.ny, P.nz, int(x)+1, int(y), int(z), P.bc, P.dir_ghost) +\n"
        "            mg_ld(p, plane, P.nx, P.ny, P.nz, int(x), int(y)-1, int(z), P.bc, P.dir_ghost) +\n"
        "            mg_ld(p, plane, P.nx, P.ny, P.nz, int(x), int(y)+1, int(z), P.bc, P.dir_ghost) +\n"
        "            mg_ld(p, plane, P.nx, P.ny, P.nz, int(x), int(y), int(z)-1, P.bc, P.dir_ghost) +\n"
        "            mg_ld(p, plane, P.nx, P.ny, P.nz, int(x), int(y), int(z)+1, P.bc, P.dir_ghost);\n"
        "    }\n"
        "    r_out[idx] = rhs[idx] - (6.0f * p[idx] - s) * P.inv_h2;\n"
        "}\n"
        "\n"
        "kernel void mg_restrict_27(\n"
        "    device const float *r_fine [[buffer(0)]],\n"
        "    device float *rhs_c [[buffer(1)]],\n"
        "    constant MgP &P [[buffer(2)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint cx = gid.x, cy = gid.y, cz = gid.z;\n"
        "    if (cx >= P.cnx || cy >= P.cny || cz >= P.cnz) return;\n"
        "    ulong fnx = ulong(P.nx), fplane = fnx * ulong(P.ny);\n"
        "    ulong cplane = ulong(P.cnx) * ulong(P.cny);\n"
        "    ulong base = ulong(cz << 1) * fplane + ulong(cy << 1) * fnx + ulong(cx << 1);\n"
        "    float s0 = (r_fine[base] + r_fine[base + 1ul]) +\n"
        "               (r_fine[base + fnx] + r_fine[base + fnx + 1ul]);\n"
        "    ulong b1 = base + fplane;\n"
        "    float s1 = (r_fine[b1] + r_fine[b1 + 1ul]) +\n"
        "               (r_fine[b1 + fnx] + r_fine[b1 + fnx + 1ul]);\n"
        "    rhs_c[ulong(cz) * cplane + ulong(cy) * ulong(P.cnx) + ulong(cx)] = 0.125f * (s0 + s1);\n"
        "}\n"
        "\n"
        "kernel void mg_prolong_add(\n"
        "    device const float *e_c [[buffer(0)]],\n"
        "    device float *p_f [[buffer(1)]],\n"
        "    constant MgP &P [[buffer(2)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint fx = gid.x, fy = gid.y, fz = gid.z;\n"
        "    if (fx >= P.nx || fy >= P.ny || fz >= P.nz) return;\n"
        "    int cx0 = int(fx >> 1), cx1 = cx0 + ((fx & 1u) != 0u ? 1 : -1);\n"
        "    int cy0 = int(fy >> 1), cy1 = cy0 + ((fy & 1u) != 0u ? 1 : -1);\n"
        "    int cz0 = int(fz >> 1), cz1 = cz0 + ((fz & 1u) != 0u ? 1 : -1);\n"
        "    ulong fnx = ulong(P.nx), fplane = fnx * ulong(P.ny);\n"
        "    ulong cnx = ulong(P.cnx), cplane = cnx * ulong(P.cny);\n"
        "    float v000, v100, v010, v110, v001, v101, v011, v111;\n"
        "    if (cx1 >= 0 && cx1 < int(P.cnx) && cy1 >= 0 && cy1 < int(P.cny) && cz1 >= 0 && cz1 < int(P.cnz)) {\n"
        "        ulong z0 = ulong(cz0) * cplane, z1 = ulong(cz1) * cplane;\n"
        "        ulong y0 = ulong(cy0) * cnx,    y1 = ulong(cy1) * cnx;\n"
        "        v000 = e_c[z0 + y0 + ulong(cx0)]; v100 = e_c[z0 + y0 + ulong(cx1)];\n"
        "        v010 = e_c[z0 + y1 + ulong(cx0)]; v110 = e_c[z0 + y1 + ulong(cx1)];\n"
        "        v001 = e_c[z1 + y0 + ulong(cx0)]; v101 = e_c[z1 + y0 + ulong(cx1)];\n"
        "        v011 = e_c[z1 + y1 + ulong(cx0)]; v111 = e_c[z1 + y1 + ulong(cx1)];\n"
        "    } else {\n"
        "        v000 = mg_ld(e_c, cplane, P.cnx, P.cny, P.cnz, cx0, cy0, cz0, P.bc, P.dir_ghost);\n"
        "        v100 = mg_ld(e_c, cplane, P.cnx, P.cny, P.cnz, cx1, cy0, cz0, P.bc, P.dir_ghost);\n"
        "        v010 = mg_ld(e_c, cplane, P.cnx, P.cny, P.cnz, cx0, cy1, cz0, P.bc, P.dir_ghost);\n"
        "        v110 = mg_ld(e_c, cplane, P.cnx, P.cny, P.cnz, cx1, cy1, cz0, P.bc, P.dir_ghost);\n"
        "        v001 = mg_ld(e_c, cplane, P.cnx, P.cny, P.cnz, cx0, cy0, cz1, P.bc, P.dir_ghost);\n"
        "        v101 = mg_ld(e_c, cplane, P.cnx, P.cny, P.cnz, cx1, cy0, cz1, P.bc, P.dir_ghost);\n"
        "        v011 = mg_ld(e_c, cplane, P.cnx, P.cny, P.cnz, cx0, cy1, cz1, P.bc, P.dir_ghost);\n"
        "        v111 = mg_ld(e_c, cplane, P.cnx, P.cny, P.cnz, cx1, cy1, cz1, P.bc, P.dir_ghost);\n"
        "    }\n"
        "    float c00 = 0.75f * v000 + 0.25f * v100;\n"
        "    float c10 = 0.75f * v010 + 0.25f * v110;\n"
        "    float c01 = 0.75f * v001 + 0.25f * v101;\n"
        "    float c11 = 0.75f * v011 + 0.25f * v111;\n"
        "    float c0  = 0.75f * c00  + 0.25f * c10;\n"
        "    float c1  = 0.75f * c01  + 0.25f * c11;\n"
        "    p_f[ulong(fz) * fplane + ulong(fy) * fnx + ulong(fx)] += 0.75f * c0 + 0.25f * c1;\n"
        "}\n"
        "\n"
        "kernel void cfd_divergence(\n"
        "    device const float *u_b [[buffer(0)]],\n"
        "    device float *div_out [[buffer(1)]],\n"
        "    constant ProjP &P [[buffer(2)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x, y = gid.y, z = P.z_start + gid.z;\n"
        "    if (x >= P.nx || y >= P.ny || z >= P.z_end) return;\n"
        "    ulong nx = ulong(P.nx), plane = nx * ulong(P.ny), n = plane * ulong(P.nz);\n"
        "    ulong idx = ulong(z) * plane + ulong(y) * nx + ulong(x);\n"
        "    device const float *ux = u_b, *uy = u_b + n, *uz = u_b + 2ul * n;\n"
        "    float dx, dy, dz;\n"
        "    if (x > 0u && x + 1u < P.nx && y > 0u && y + 1u < P.ny && z > 0u && z + 1u < P.nz) {\n"
        "        dx = ux[idx + 1ul] - ux[idx - 1ul];\n"
        "        dy = uy[idx + nx]  - uy[idx - nx];\n"
        "        dz = uz[idx + plane] - uz[idx - plane];\n"
        "    } else {\n"
        "        dx = mg_ld(ux, plane, P.nx, P.ny, P.nz, int(x)+1, int(y), int(z), P.bc, 0.0f) -\n"
        "             mg_ld(ux, plane, P.nx, P.ny, P.nz, int(x)-1, int(y), int(z), P.bc, 0.0f);\n"
        "        dy = mg_ld(uy, plane, P.nx, P.ny, P.nz, int(x), int(y)+1, int(z), P.bc, 0.0f) -\n"
        "             mg_ld(uy, plane, P.nx, P.ny, P.nz, int(x), int(y)-1, int(z), P.bc, 0.0f);\n"
        "        dz = mg_ld(uz, plane, P.nx, P.ny, P.nz, int(x), int(y), int(z)+1, P.bc, 0.0f) -\n"
        "             mg_ld(uz, plane, P.nx, P.ny, P.nz, int(x), int(y), int(z)-1, P.bc, 0.0f);\n"
        "    }\n"
        "    div_out[idx] = P.coef * (dx + dy + dz);\n"
        "}\n"
        "\n"
        "kernel void cfd_project(\n"
        "    device const float *u_in [[buffer(0)]],\n"
        "    device const float *p [[buffer(1)]],\n"
        "    device float *u_out [[buffer(2)]],\n"
        "    constant ProjP &P [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x, y = gid.y, z = P.z_start + gid.z;\n"
        "    if (x >= P.nx || y >= P.ny || z >= P.z_end) return;\n"
        "    ulong nx = ulong(P.nx), plane = nx * ulong(P.ny), n = plane * ulong(P.nz);\n"
        "    ulong idx = ulong(z) * plane + ulong(y) * nx + ulong(x);\n"
        "    float gx, gy, gz;\n"
        "    if (x > 0u && x + 1u < P.nx && y > 0u && y + 1u < P.ny && z > 0u && z + 1u < P.nz) {\n"
        "        gx = p[idx + 1ul]   - p[idx - 1ul];\n"
        "        gy = p[idx + nx]    - p[idx - nx];\n"
        "        gz = p[idx + plane] - p[idx - plane];\n"
        "    } else {\n"
        "        gx = mg_ld(p, plane, P.nx, P.ny, P.nz, int(x)+1, int(y), int(z), P.bc, 0.0f) -\n"
        "             mg_ld(p, plane, P.nx, P.ny, P.nz, int(x)-1, int(y), int(z), P.bc, 0.0f);\n"
        "        gy = mg_ld(p, plane, P.nx, P.ny, P.nz, int(x), int(y)+1, int(z), P.bc, 0.0f) -\n"
        "             mg_ld(p, plane, P.nx, P.ny, P.nz, int(x), int(y)-1, int(z), P.bc, 0.0f);\n"
        "        gz = mg_ld(p, plane, P.nx, P.ny, P.nz, int(x), int(y), int(z)+1, P.bc, 0.0f) -\n"
        "             mg_ld(p, plane, P.nx, P.ny, P.nz, int(x), int(y), int(z)-1, P.bc, 0.0f);\n"
        "    }\n"
        "    u_out[idx]           = fma(-P.coef, gx, u_in[idx]);\n"
        "    u_out[n + idx]       = fma(-P.coef, gy, u_in[n + idx]);\n"
        "    u_out[2ul * n + idx] = fma(-P.coef, gz, u_in[2ul * n + idx]);\n"
        "}\n"
        "\n"
        "kernel void cfd_zero_f32(\n"
        "    device float *dst [[buffer(0)]],\n"
        "    constant VecP &P [[buffer(1)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    ulong i = ulong(gid);\n"
        "    if (i < P.n) dst[i] = 0.0f;\n"
        "}\n"
        "\n"
        "kernel void cfd_copy_f32(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    constant VecP &P [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    ulong i = ulong(gid);\n"
        "    if (i < P.n) dst[i] = src[i];\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary & Pipelines (clear_cfd_cache ARC Cleanup)
// ---------------------------------------------------------------------------

typedef struct cfd_gpu_cache {
    __unsafe_unretained id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> lbm_init_fluid;
    id<MTLComputePipelineState> lbm_init_solid;
    id<MTLComputePipelineState> lbm_step_fluid;
    id<MTLComputePipelineState> lbm_step_solid;
    id<MTLComputePipelineState> lbm_macro_fluid;
    id<MTLComputePipelineState> lbm_macro_solid;
    id<MTLComputePipelineState> advect_sl;
    id<MTLComputePipelineState> advect_mc_corr;
    id<MTLComputePipelineState> mg_rbgs;
    id<MTLComputePipelineState> mg_coarse_rbgs_tg;
    id<MTLComputePipelineState> mg_resid;
    id<MTLComputePipelineState> mg_restrict_27;
    id<MTLComputePipelineState> mg_prolong_add;
    id<MTLComputePipelineState> cfd_divergence;
    id<MTLComputePipelineState> cfd_project;
    id<MTLComputePipelineState> cfd_zero_f32;
    id<MTLComputePipelineState> cfd_copy_f32;
    struct cfd_gpu_cache *next;
} cfd_gpu_cache;

static pthread_mutex_t g_cfd_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static cfd_gpu_cache *g_cfd_cache_head = NULL;

static void clear_cfd_cache(cfd_gpu_cache *c)
{
    if (c == NULL) {
        return;
    }
    c->lib = nil;
    c->lbm_init_fluid = nil;
    c->lbm_init_solid = nil;
    c->lbm_step_fluid = nil;
    c->lbm_step_solid = nil;
    c->lbm_macro_fluid = nil;
    c->lbm_macro_solid = nil;
    c->advect_sl = nil;
    c->advect_mc_corr = nil;
    c->mg_rbgs = nil;
    c->mg_coarse_rbgs_tg = nil;
    c->mg_resid = nil;
    c->mg_restrict_27 = nil;
    c->mg_prolong_add = nil;
    c->cfd_divergence = nil;
    c->cfd_project = nil;
    c->cfd_zero_f32 = nil;
    c->cfd_copy_f32 = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        set_msg(msg, msz, "missing Metal kernel function");
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to build Metal compute pipeline");
    }
    return pso;
}

static cfd_gpu_cache *get_cfd_gpu_cache(id<MTLDevice> dev, char *msg,
                                        size_t msz)
{
    pthread_mutex_lock(&g_cfd_cache_lock);
    for (cfd_gpu_cache *p = g_cfd_cache_head; p != NULL; p = p->next) {
        if (p->dev == dev) {
            pthread_mutex_unlock(&g_cfd_cache_lock);
            return p;
        }
    }

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib =
        [dev newLibraryWithSource:cfd_metal_source() options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile CFD Metal library");
        pthread_mutex_unlock(&g_cfd_cache_lock);
        return NULL;
    }

    cfd_gpu_cache *node = (cfd_gpu_cache *)calloc(1u, sizeof(cfd_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msz, "out of memory allocating CFD GPU cache");
        pthread_mutex_unlock(&g_cfd_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;
    node->lbm_init_fluid = make_pso(dev, lib, @"lbm_init_fluid", msg, msz);
    node->lbm_init_solid = make_pso(dev, lib, @"lbm_init_solid", msg, msz);
    node->lbm_step_fluid = make_pso(dev, lib, @"lbm_step_fluid", msg, msz);
    node->lbm_step_solid = make_pso(dev, lib, @"lbm_step_solid", msg, msz);
    node->lbm_macro_fluid = make_pso(dev, lib, @"lbm_macro_fluid", msg, msz);
    node->lbm_macro_solid = make_pso(dev, lib, @"lbm_macro_solid", msg, msz);
    node->advect_sl = make_pso(dev, lib, @"advect_sl", msg, msz);
    node->advect_mc_corr = make_pso(dev, lib, @"advect_mc_corr", msg, msz);
    node->mg_rbgs = make_pso(dev, lib, @"mg_rbgs", msg, msz);
    node->mg_coarse_rbgs_tg = make_pso(dev, lib, @"mg_coarse_rbgs_tg", msg, msz);
    node->mg_resid = make_pso(dev, lib, @"mg_resid", msg, msz);
    node->mg_restrict_27 = make_pso(dev, lib, @"mg_restrict_27", msg, msz);
    node->mg_prolong_add = make_pso(dev, lib, @"mg_prolong_add", msg, msz);
    node->cfd_divergence = make_pso(dev, lib, @"cfd_divergence", msg, msz);
    node->cfd_project = make_pso(dev, lib, @"cfd_project", msg, msz);
    node->cfd_zero_f32 = make_pso(dev, lib, @"cfd_zero_f32", msg, msz);
    node->cfd_copy_f32 = make_pso(dev, lib, @"cfd_copy_f32", msg, msz);

    const int ok =
        (node->lbm_init_fluid != nil && node->lbm_init_solid != nil &&
         node->lbm_step_fluid != nil && node->lbm_step_solid != nil &&
         node->lbm_macro_fluid != nil && node->lbm_macro_solid != nil &&
         node->advect_sl != nil && node->advect_mc_corr != nil &&
         node->mg_rbgs != nil && node->mg_coarse_rbgs_tg != nil &&
         node->mg_resid != nil && node->mg_restrict_27 != nil &&
         node->mg_prolong_add != nil && node->cfd_divergence != nil &&
         node->cfd_project != nil && node->cfd_zero_f32 != nil &&
         node->cfd_copy_f32 != nil);
    if (!ok) {
        clear_cfd_cache(node);
        free(node);
        pthread_mutex_unlock(&g_cfd_cache_lock);
        return NULL;
    }

    node->next = g_cfd_cache_head;
    g_cfd_cache_head = node;
    pthread_mutex_unlock(&g_cfd_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    CFD_SC_PRIV_A = 0, // phi_hat / u_star
    CFD_SC_PRIV_B = 1, // MG r_tmp + coarse levels
    CFD_SC_PRIV_C = 2, // NS rhs / diff_rhs / phi_hat
    CFD_SC_PRIV_D = 3, // NS diffusion rhs
    CFD_SC_PRIV_COUNT = 4
};

enum {
    CFD_SC_SH_HAT = 0, // shared phi_hat for HETERO MacCormack
    CFD_SC_SH_COUNT = 1
};

@interface BmCfdScratch : NSObject {
  @public
    id<MTLBuffer> _priv[CFD_SC_PRIV_COUNT];
    id<MTLBuffer> _sh[CFD_SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmCfdScratch
- (void)dealloc
{
    for (int i = 0; i < CFD_SC_PRIV_COUNT; i++) {
        _priv[i] = nil;
    }
    for (int i = 0; i < CFD_SC_SH_COUNT; i++) {
        _sh[i] = nil;
    }
}
@end

static int ensure_priv(BmCfdScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_sh(BmCfdScratch *sc, id<MTLDevice> dev, int slot,
                     size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_sh[slot] == nil || sc->_sh[slot].length < need) {
        sc->_sh[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModeShared];
    }
    return sc->_sh[slot] != nil;
}

@interface BmCfdScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmCfdScratch *> *_slots;
}
- (BmCfdScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmCfdScratch *)sc;
@end

@implementation BmCfdScratchPool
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
- (BmCfdScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmCfdScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmCfdScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmCfdScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}
- (void)recycle:(BmCfdScratch *)sc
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
// Engine Handle, Sync, & Shape-Key-Aware Adaptive Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    CFD_OP_LBM_INIT = 0,
    CFD_OP_LBM_STEP = 1,
    CFD_OP_LBM_MACRO = 2,
    CFD_OP_ADVECT_SL = 3,
    CFD_OP_ADVECT_MC = 4,
    CFD_OP_DIV = 5,
    CFD_OP_PROJ = 6,
    CFD_OP_COUNT = 7
};

typedef struct cfd_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t early_streak;
    uint32_t recal;
    uint32_t recal_done;
    uint32_t analytical_pending;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} cfd_hetero_state;

struct bm_gpu_cfd {
    bm_cfd_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    cfd_gpu_cache *cache;
    BmCfdScratch *sync_scratch;
    BmCfdScratchPool *encode_pool;
    float user_split_frac;
    cfd_hetero_state hetero[CFD_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_cfd_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static cfd_gpu_cache *lazy_cache_build(bm_gpu_cfd *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    cfd_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_cfd_build_lock);
    if (c->cache == NULL) {
        cfd_gpu_cache *built = get_cfd_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    cfd_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_cfd_build_lock);
    return out;
}

static cfd_gpu_cache *lazy_cache_get(const bm_gpu_cfd *ctx_in)
{
    return lazy_cache_build((bm_gpu_cfd *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_cfd *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + CFD_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_cfd *eng,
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
    const uint64_t sig = ++eng->signal;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(eng, sig);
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
    if (*slot <= 0.0 || cur > (*slot) * CFD_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = CFD_HETERO_RATE_WEIGHT * cur +
                (1.0 - CFD_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > CFD_HETERO_OH_CAP_NS) {
        return;
    }
    if (*slot <= 0.0 || (double)ns * CFD_HETERO_SNAP_RATIO < *slot) {
        *slot = (double)ns;
    } else {
        *slot = CFD_HETERO_RATE_WEIGHT * (double)ns +
                (1.0 - CFD_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_cfd *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) {
        return 0;
    }
    cfd_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < CFD_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_cfd *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) {
            f = 0.001;
        }
        if (f > 0.999) {
            f = 0.999;
        }
        return f;
    }
    cfd_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->early_streak = 0u;
        tr->recal = 0u;
        tr->recal_done = 0u;
        tr->analytical_pending = 0u;
        tr->gpu_frac = init_frac;
        tr->gpu_rate = 0.0;
        tr->cpu_rate = 0.0;
        tr->gpu_launch_ns = 0.0;
    }
    if (tr->analytical_pending != 0u && tr->gpu_rate > 0.0 &&
        tr->cpu_rate > 0.0 && total_work > 0.0) {
        tr->analytical_pending = 0u;
        const double denom = tr->gpu_rate + tr->cpu_rate;
        double f = (tr->gpu_rate / denom) *
                   (1.0 - (tr->cpu_rate * tr->gpu_launch_ns) / total_work);
        if (f <= 0.0) {
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < CFD_HETERO_MIN_FRAC) {
            f = CFD_HETERO_MIN_FRAC;
        }
        if (f > CFD_HETERO_MAX_FRAC) {
            f = CFD_HETERO_MAX_FRAC;
        }
        if (fabs(f - tr->gpu_frac) > CFD_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    return tr->gpu_frac;
}

static void hetero_record(bm_gpu_cfd *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work,
                          uint64_t commit_uptime_ns, id<MTLCommandBuffer> cb,
                          uint64_t cpu_dur_ns, uint64_t gpu_wall_ns,
                          int used_wait_ts, int gpu_early)
{
    if (eng->user_split_frac > 0.0f) {
        return;
    }
    cfd_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        return;
    }
    const uint32_t prev_calls = tr->calls++;
    if (prev_calls == 0u) {
        return;
    }
    update_rate(&tr->cpu_rate, cpu_work, cpu_dur_ns);
    const double total_work = gpu_work + cpu_work;
    if (used_wait_ts) {
        tr->recal = 0u;
        tr->early_streak = 0u;
        const uint64_t gs = host_sec_ns(cb.GPUStartTime);
        const uint64_t ge = host_sec_ns(cb.GPUEndTime);
        if (ge > gs && gs > 0ull) {
            const uint64_t gpu_exec_ns = ge - gs;
            update_rate(&tr->gpu_rate, gpu_work, gpu_exec_ns);
            const uint64_t launch_ns =
                (gs > commit_uptime_ns) ? (gs - commit_uptime_ns) : 0ull;
            if (launch_ns > 0ull) {
                update_latency(&tr->gpu_launch_ns, launch_ns);
            }
            tr->analytical_pending = 1u;
        }
    } else if (gpu_early) {
        tr->early_streak++;
        if (tr->gpu_frac < CFD_HETERO_MAX_FRAC - 0.005) {
            if (tr->recal_done == 0u) {
                double nf = tr->gpu_frac + 0.04;
                if (nf > CFD_HETERO_MAX_FRAC) {
                    nf = CFD_HETERO_MAX_FRAC;
                }
                tr->gpu_frac = nf;
            } else if (tr->early_streak >= 3u) {
                double nf = tr->gpu_frac + 0.01;
                if (nf > CFD_HETERO_MAX_FRAC) {
                    nf = CFD_HETERO_MAX_FRAC;
                }
                tr->gpu_frac = nf;
                tr->early_streak = 0u;
            }
        }
    } else if (gpu_wall_ns > 0ull && cpu_dur_ns > 0ull) {
        tr->early_streak = 0u;
        tr->recal_done = 1u;
        const double diff = (double)gpu_wall_ns - (double)cpu_dur_ns;
        const double scale =
            (double)(gpu_wall_ns > cpu_dur_ns ? gpu_wall_ns : cpu_dur_ns);
        if (tr->gpu_frac <= CFD_HETERO_MIN_FRAC + 1e-6 && tr->cpu_rate > 0.0 &&
            (double)gpu_wall_ns > (total_work / tr->cpu_rate) * 1.03) {
            tr->gpu_frac = 0.0;
        } else if (scale > 0.0 && diff > 0.04 * scale) {
            double step = -0.20 * (diff / scale);
            if (step < -0.08) {
                step = -0.08;
            }
            double nf = tr->gpu_frac + step;
            if (nf < CFD_HETERO_MIN_FRAC) {
                nf = CFD_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = nf;
        }
    }
}

// Computes a strictly 128B cache-line-disjoint z-slab split across all
// channels on MTLStorageModeShared.
// - Fast path (channels == 1 or vol_bytes % 128 == 0):
//     GPU writes [0, gz), CPU writes [gz, nz), guard_z == 0,
//     gz is an exact multiple of cacheline_step_u64(plane_bytes) clamped to
//     [step, ((nz - step) / step) * step].
// - Odd multi-plane path (channels > 1 && vol_bytes % 128 != 0):
//     guard_z = ceil(128 / plane_bytes).
//     GPU writes [guard_z, gz), CPU writes [gz + guard_z, nz) concurrently,
//     and seam slabs [0, guard_z) and [gz, gz + guard_z) are filled after join!
typedef struct cfd_z_split {
    int can_split;
    uint32_t gpu_z0;
    uint32_t gpu_z1;
    uint32_t cpu_z0;
    uint32_t cpu_z1;
    uint32_t guard_z;
} cfd_z_split;

static cfd_z_split plan_hetero_z_split(uint32_t nx, uint32_t ny, uint32_t nz,
                                       uint32_t channels, double frac)
{
    cfd_z_split sp;
    memset(&sp, 0, sizeof sp);
    if (nz < 2u || frac <= 0.0 || frac >= 1.0) {
        return sp;
    }
    const uint64_t plane_bytes = (uint64_t)nx * (uint64_t)ny * sizeof(float);
    const uint64_t vol_bytes = plane_bytes * (uint64_t)nz;
    if (channels <= 1u || (vol_bytes & 127ull) == 0ull) {
        const uint64_t step = cacheline_step_u64(plane_bytes);
        if ((uint64_t)nz < 2ull * step) {
            return sp;
        }
        const uint64_t max_gpu = (((uint64_t)nz - step) / step) * step;
        if (max_gpu < step) {
            return sp;
        }
        uint64_t raw = (uint64_t)llround(frac * (double)nz);
        uint64_t gz = ((raw + step / 2ull) / step) * step;
        if (gz < step) {
            gz = step;
        }
        if (gz > max_gpu) {
            gz = max_gpu;
        }
        sp.can_split = 1;
        sp.gpu_z0 = 0u;
        sp.gpu_z1 = (uint32_t)gz;
        sp.cpu_z0 = (uint32_t)gz;
        sp.cpu_z1 = nz;
        sp.guard_z = 0u;
        return sp;
    }
    // Odd multi-plane buffer: reserve >= 128B guard slabs at 0 and seam!
    const uint64_t g64 = (128ull + plane_bytes - 1ull) / plane_bytes;
    if (g64 > (uint64_t)nz || (uint64_t)nz < 2ull * g64 + 2ull) {
        return sp;
    }
    const uint32_t g = (uint32_t)g64;
    const uint32_t avail = nz - 2u * g;
    uint32_t g_cnt = (uint32_t)llround(frac * (double)avail);
    if (g_cnt < 1u) {
        g_cnt = 1u;
    }
    if (g_cnt >= avail) {
        g_cnt = avail - 1u;
    }
    sp.can_split = 1;
    sp.gpu_z0 = g;
    sp.gpu_z1 = g + g_cnt;
    sp.cpu_z0 = g + g_cnt + g;
    sp.cpu_z1 = nz;
    sp.guard_z = g;
    return sp;
}

bm_status bm_gpu_cfd_create(void *device, void *queue, bm_cfd_mode mode,
                            bm_gpu_cfd **out, char *message,
                            size_t message_size)
{
    if (message != NULL && message_size > 0u) {
        message[0] = '\0';
    }
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_cfd_create");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "queue.device does not match device");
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
                set_msg(message, message_size,
                        "failed to create Metal command queue");
                return BM_ERR_METAL;
            }
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmCfdScratch *sync_sc = [[BmCfdScratch alloc] init];
        BmCfdScratchPool *pool = [[BmCfdScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal synchronization resources");
            return BM_ERR_METAL;
        }
        bm_gpu_cfd *eng = (bm_gpu_cfd *)calloc(1u, sizeof(bm_gpu_cfd));
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory allocating handle");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->signal = 0ull;
        eng->sync_scratch = sync_sc;
        eng->encode_pool = pool;
        eng->user_split_frac = 0.0f;
        pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_CFD_CPU && mode != BM_CFD_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_cfd_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_cfd_free(bm_gpu_cfd *ctx)
{
    if (ctx == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->encode_pool = nil;
        ctx->sync_scratch = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
    }
    free(ctx);
}

bm_status bm_gpu_cfd_set_split(bm_gpu_cfd *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Dispatch & Multigrid Layout Helpers (Strict Pre-Encoder Validation)
// ---------------------------------------------------------------------------

static inline MTLSize choose_tg_3d(id<MTLComputePipelineState> pso, uint32_t nx,
                                   uint32_t ny)
{
    NSUInteger max_t = pso.maxTotalThreadsPerThreadgroup;
    NSUInteger tx = nx >= 32u ? 32u : (nx >= 16u ? 16u : (nx >= 8u ? 8u : 4u));
    NSUInteger ty = ny >= 8u ? 8u : (ny >= 4u ? 4u : (ny >= 2u ? 2u : 1u));
    while (tx * ty > 128u && ty > 1u) {
        ty >>= 1;
    }
    while (tx * ty > max_t && ty > 1u) {
        ty >>= 1;
    }
    while (tx * ty > max_t && tx > 1u) {
        tx >>= 1;
    }
    return MTLSizeMake(tx > 0u ? tx : 1u, ty > 0u ? ty : 1u, 1u);
}

static bm_status check_pso_tg(id<MTLComputePipelineState> pso, NSUInteger need)
{
    if (pso == nil || pso.maxTotalThreadsPerThreadgroup < need) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

typedef struct mg_gpu_layout {
    uint32_t n_levels;
    uint32_t nx[BM_CFD_MG_MAX_LEVELS];
    uint32_t ny[BM_CFD_MG_MAX_LEVELS];
    uint32_t nz[BM_CFD_MG_MAX_LEVELS];
    float h[BM_CFD_MG_MAX_LEVELS];
    size_t cells[BM_CFD_MG_MAX_LEVELS];
    size_t r_off; // byte offset of shared residual buffer r_tmp
    size_t p_off[BM_CFD_MG_MAX_LEVELS];
    size_t rhs_off[BM_CFD_MG_MAX_LEVELS];
    size_t total_bytes;
} mg_gpu_layout;

static inline size_t align256(size_t v)
{
    return (v + 255u) & ~(size_t)255u;
}

static void build_mg_layout(uint32_t nx, uint32_t ny, uint32_t nz, float h,
                            mg_gpu_layout *L)
{
    memset(L, 0, sizeof *L);
    L->n_levels = bm_cfd_mg_level_count(nx, ny, nz);
    L->nx[0] = nx;
    L->ny[0] = ny;
    L->nz[0] = nz;
    L->h[0] = h;
    L->cells[0] = (size_t)nx * ny * nz;
    size_t off = 0u;
    if (L->n_levels > 1u) {
        L->r_off = off;
        off += align256(L->cells[0] * sizeof(float));
        for (uint32_t l = 1u; l < L->n_levels; l++) {
            L->nx[l] = L->nx[l - 1u] >> 1;
            L->ny[l] = L->ny[l - 1u] >> 1;
            L->nz[l] = L->nz[l - 1u] >> 1;
            L->h[l] = L->h[l - 1u] * 2.0f;
            L->cells[l] = (size_t)L->nx[l] * L->ny[l] * L->nz[l];
            L->p_off[l] = off;
            off += align256(L->cells[l] * sizeof(float));
            L->rhs_off[l] = off;
            off += align256(L->cells[l] * sizeof(float));
        }
    }
    L->total_bytes = off;
}

static void encode_zero_f32(id<MTLComputeCommandEncoder> enc,
                            cfd_gpu_cache *cache, id<MTLBuffer> buf,
                            size_t off, uint64_t n)
{
    if (n == 0ull) {
        return;
    }
    gpu_vec_params vp = {n};
    [enc setComputePipelineState:cache->cfd_zero_f32];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&vp length:sizeof vp atIndex:1];
    NSUInteger tg = 256u;
    if (tg > cache->cfd_zero_f32.maxTotalThreadsPerThreadgroup) {
        tg = cache->cfd_zero_f32.maxTotalThreadsPerThreadgroup;
    }
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_copy_f32(id<MTLComputeCommandEncoder> enc,
                            cfd_gpu_cache *cache, id<MTLBuffer> src,
                            size_t src_off, id<MTLBuffer> dst, size_t dst_off,
                            uint64_t n)
{
    if (n == 0ull) {
        return;
    }
    gpu_vec_params vp = {n};
    [enc setComputePipelineState:cache->cfd_copy_f32];
    [enc setBuffer:src offset:src_off atIndex:0];
    [enc setBuffer:dst offset:dst_off atIndex:1];
    [enc setBytes:&vp length:sizeof vp atIndex:2];
    NSUInteger tg = 256u;
    if (tg > cache->cfd_copy_f32.maxTotalThreadsPerThreadgroup) {
        tg = cache->cfd_copy_f32.maxTotalThreadsPerThreadgroup;
    }
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_lbm_init_range(id<MTLComputeCommandEncoder> enc,
                                  cfd_gpu_cache *cache,
                                  const bm_cfd_lbm_desc *desc,
                                  id<MTLBuffer> rho_b, size_t rho_off,
                                  id<MTLBuffer> u_b, size_t u_off,
                                  id<MTLBuffer> solid_b, size_t solid_off,
                                  id<MTLBuffer> f_out, size_t f_out_off,
                                  uint32_t z_start, uint32_t z_end)
{
    if (z_start >= z_end) {
        return;
    }
    gpu_lbm_params P = {desc->nx, desc->ny, desc->nz, z_start, z_end,
                        desc->omega, 1.0f - desc->omega, desc->fx, desc->fy,
                        desc->fz};
    id<MTLComputePipelineState> pso =
        solid_b != nil ? cache->lbm_init_solid : cache->lbm_init_fluid;
    [enc setComputePipelineState:pso];
    [enc setBuffer:rho_b offset:rho_off atIndex:0];
    [enc setBuffer:u_b offset:u_off atIndex:1];
    if (solid_b != nil) {
        [enc setBuffer:solid_b offset:solid_off atIndex:2];
        [enc setBuffer:f_out offset:f_out_off atIndex:3];
        [enc setBytes:&P length:sizeof P atIndex:4];
    } else {
        [enc setBuffer:f_out offset:f_out_off atIndex:2];
        [enc setBytes:&P length:sizeof P atIndex:3];
    }
    MTLSize tg = choose_tg_3d(pso, desc->nx, desc->ny);
    [enc dispatchThreads:MTLSizeMake(desc->nx, desc->ny, z_end - z_start)
        threadsPerThreadgroup:tg];
}

static void encode_lbm_step_one(id<MTLComputeCommandEncoder> enc,
                                cfd_gpu_cache *cache,
                                const bm_cfd_lbm_desc *desc,
                                id<MTLBuffer> f_src, size_t f_src_off,
                                id<MTLBuffer> f_dst, size_t f_dst_off,
                                id<MTLBuffer> solid_b, size_t solid_off,
                                uint32_t z_start, uint32_t z_end)
{
    if (z_start >= z_end) {
        return;
    }
    gpu_lbm_params P = {desc->nx, desc->ny, desc->nz, z_start, z_end,
                        desc->omega, 1.0f - desc->omega, desc->fx, desc->fy,
                        desc->fz};
    id<MTLComputePipelineState> pso =
        solid_b != nil ? cache->lbm_step_solid : cache->lbm_step_fluid;
    [enc setComputePipelineState:pso];
    [enc setBuffer:f_src offset:f_src_off atIndex:0];
    [enc setBuffer:f_dst offset:f_dst_off atIndex:1];
    if (solid_b != nil) {
        [enc setBuffer:solid_b offset:solid_off atIndex:2];
        [enc setBytes:&P length:sizeof P atIndex:3];
    } else {
        [enc setBytes:&P length:sizeof P atIndex:2];
    }
    MTLSize tg = choose_tg_3d(pso, desc->nx, desc->ny);
    [enc dispatchThreads:MTLSizeMake(desc->nx, desc->ny, z_end - z_start)
        threadsPerThreadgroup:tg];
}

static void encode_lbm_macro_range(id<MTLComputeCommandEncoder> enc,
                                   cfd_gpu_cache *cache,
                                   const bm_cfd_lbm_desc *desc,
                                   id<MTLBuffer> f_b, size_t f_off,
                                   id<MTLBuffer> solid_b, size_t solid_off,
                                   id<MTLBuffer> rho_out, size_t rho_off,
                                   id<MTLBuffer> u_out, size_t u_off,
                                   uint32_t z_start, uint32_t z_end)
{
    if (z_start >= z_end) {
        return;
    }
    gpu_lbm_params P = {desc->nx, desc->ny, desc->nz, z_start, z_end,
                        desc->omega, 1.0f - desc->omega, desc->fx, desc->fy,
                        desc->fz};
    id<MTLComputePipelineState> pso =
        solid_b != nil ? cache->lbm_macro_solid : cache->lbm_macro_fluid;
    [enc setComputePipelineState:pso];
    [enc setBuffer:f_b offset:f_off atIndex:0];
    if (solid_b != nil) {
        [enc setBuffer:solid_b offset:solid_off atIndex:1];
        [enc setBuffer:rho_out offset:rho_off atIndex:2];
        [enc setBuffer:u_out offset:u_off atIndex:3];
        [enc setBytes:&P length:sizeof P atIndex:4];
    } else {
        [enc setBuffer:rho_out offset:rho_off atIndex:1];
        [enc setBuffer:u_out offset:u_off atIndex:2];
        [enc setBytes:&P length:sizeof P atIndex:3];
    }
    MTLSize tg = choose_tg_3d(pso, desc->nx, desc->ny);
    [enc dispatchThreads:MTLSizeMake(desc->nx, desc->ny, z_end - z_start)
        threadsPerThreadgroup:tg];
}

static void encode_advect_sl_range(id<MTLComputeCommandEncoder> enc,
                                   cfd_gpu_cache *cache, uint32_t nx,
                                   uint32_t ny, uint32_t nz, uint32_t channels,
                                   float dt_over_h, bm_cfd_bc bc,
                                   id<MTLBuffer> phi_in, size_t phi_in_off,
                                   id<MTLBuffer> u_b, size_t u_off,
                                   id<MTLBuffer> phi_out, size_t phi_out_off,
                                   uint32_t z_start, uint32_t z_end)
{
    if (z_start >= z_end) {
        return;
    }
    gpu_advect_params P = {nx, ny, nz, channels, z_start, z_end, (uint32_t)bc,
                           0u, dt_over_h, 0.0f};
    [enc setComputePipelineState:cache->advect_sl];
    [enc setBuffer:phi_in offset:phi_in_off atIndex:0];
    [enc setBuffer:u_b offset:u_off atIndex:1];
    [enc setBuffer:phi_out offset:phi_out_off atIndex:2];
    [enc setBytes:&P length:sizeof P atIndex:3];
    MTLSize tg = choose_tg_3d(cache->advect_sl, nx, ny);
    [enc dispatchThreads:MTLSizeMake(nx, ny, z_end - z_start)
        threadsPerThreadgroup:tg];
}

static void encode_advect_mc_range(id<MTLComputeCommandEncoder> enc,
                                   cfd_gpu_cache *cache, uint32_t nx,
                                   uint32_t ny, uint32_t nz, uint32_t channels,
                                   float dt_over_h, bm_cfd_bc bc,
                                   id<MTLBuffer> phi_in, size_t phi_in_off,
                                   id<MTLBuffer> phi_hat, size_t phi_hat_off,
                                   id<MTLBuffer> u_b, size_t u_off,
                                   id<MTLBuffer> phi_out, size_t phi_out_off,
                                   uint32_t z_start, uint32_t z_end)
{
    if (z_start >= z_end) {
        return;
    }
    gpu_advect_params P = {nx, ny, nz, channels, z_start, z_end, (uint32_t)bc,
                           0u, dt_over_h, 0.0f};
    [enc setComputePipelineState:cache->advect_mc_corr];
    [enc setBuffer:phi_in offset:phi_in_off atIndex:0];
    [enc setBuffer:phi_hat offset:phi_hat_off atIndex:1];
    [enc setBuffer:u_b offset:u_off atIndex:2];
    [enc setBuffer:phi_out offset:phi_out_off atIndex:3];
    [enc setBytes:&P length:sizeof P atIndex:4];
    MTLSize tg = choose_tg_3d(cache->advect_mc_corr, nx, ny);
    [enc dispatchThreads:MTLSizeMake(nx, ny, z_end - z_start)
        threadsPerThreadgroup:tg];
}

static inline float mg_dir_ghost(bm_cfd_bc bc, uint32_t level)
{
    if (bc != BM_CFD_BC_DIRICHLET || level == 0u) {
        return 0.0f;
    }
    const float s = (float)(1u << level);
    return (s - 1.0f) / (s + 1.0f);
}

static inline uint32_t mg_color_count(bm_cfd_bc bc, uint32_t nx, uint32_t ny,
                                      uint32_t nz)
{
    return (bc == BM_CFD_BC_PERIODIC && ((nx | ny | nz) & 1u) != 0u) ? 3u : 2u;
}

static void encode_mg_rbgs_sweeps(id<MTLComputeCommandEncoder> enc,
                                  cfd_gpu_cache *cache, id<MTLBuffer> p_b,
                                  size_t p_off, id<MTLBuffer> rhs_b,
                                  size_t rhs_off, uint32_t nx, uint32_t ny,
                                  uint32_t nz, float h, float helmholtz_a,
                                  bm_cfd_bc bc, float dir_ghost,
                                  uint32_t iters)
{
    if (iters == 0u) {
        return;
    }
    const uint32_t n_colors = mg_color_count(bc, nx, ny, nz);
    const uint32_t gx = (n_colors == 3u) ? nx : ((nx + 1u) >> 1);
    MTLSize tg = choose_tg_3d(cache->mg_rbgs, gx, ny);
    gpu_mg_params P = {nx, ny, nz, 0u, 0u, 0u, (uint32_t)bc, 0u, iters,
                       n_colors, h * h, 1.0f / (h * h), helmholtz_a, dir_ghost};
    [enc setComputePipelineState:cache->mg_rbgs];
    [enc setBuffer:p_b offset:p_off atIndex:0];
    [enc setBuffer:rhs_b offset:rhs_off atIndex:1];
    for (uint32_t it = 0u; it < iters; it++) {
        for (uint32_t col = 0u; col < n_colors; col++) {
            P.color = col;
            [enc setBytes:&P length:sizeof P atIndex:2];
            [enc dispatchThreads:MTLSizeMake(gx, ny, nz)
                threadsPerThreadgroup:tg];
        }
    }
}

static void encode_poisson_mg_core(id<MTLComputeCommandEncoder> enc,
                                   cfd_gpu_cache *cache,
                                   const bm_cfd_poisson_desc *desc,
                                   const mg_gpu_layout *L, id<MTLBuffer> rhs0,
                                   size_t rhs0_off, id<MTLBuffer> p0,
                                   size_t p0_off, id<MTLBuffer> mg_scratch)
{
    const uint32_t n_levels = L->n_levels;
    const uint32_t bot = n_levels - 1u;
    const int use_tg_coarse = (L->cells[bot] <= CFD_COARSE_TG_MAX_CELLS);

    for (uint32_t v = 0u; v < desc->n_vcycles; v++) {
        if (n_levels == 1u) {
            if (use_tg_coarse) {
                const uint32_t nc =
                    mg_color_count(desc->bc, L->nx[0], L->ny[0], L->nz[0]);
                gpu_mg_params P = {L->nx[0], L->ny[0], L->nz[0], 0u, 0u, 0u,
                                   (uint32_t)desc->bc, 0u, desc->coarse_iters,
                                   nc, L->h[0] * L->h[0],
                                   1.0f / (L->h[0] * L->h[0]), 0.0f, 0.0f};
                [enc setComputePipelineState:cache->mg_coarse_rbgs_tg];
                [enc setBuffer:p0 offset:p0_off atIndex:0];
                [enc setBuffer:rhs0 offset:rhs0_off atIndex:1];
                [enc setBytes:&P length:sizeof P atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(CFD_COARSE_TG_THREADS, 1u,
                                                      1u)];
            } else {
                encode_mg_rbgs_sweeps(enc, cache, p0, p0_off, rhs0, rhs0_off,
                                      L->nx[0], L->ny[0], L->nz[0], L->h[0],
                                      0.0f, desc->bc, 0.0f, desc->coarse_iters);
            }
            continue;
        }

        // Downward leg
        for (uint32_t l = 0u; l + 1u < n_levels; l++) {
            const float dg = mg_dir_ghost(desc->bc, l);
            id<MTLBuffer> pl = (l == 0u) ? p0 : mg_scratch;
            size_t pl_off = (l == 0u) ? p0_off : L->p_off[l];
            id<MTLBuffer> rl = (l == 0u) ? rhs0 : mg_scratch;
            size_t rl_off = (l == 0u) ? rhs0_off : L->rhs_off[l];

            if (desc->nu_pre > 0u) {
                encode_mg_rbgs_sweeps(enc, cache, pl, pl_off, rl, rl_off,
                                      L->nx[l], L->ny[l], L->nz[l], L->h[l],
                                      0.0f, desc->bc, dg, desc->nu_pre);
            }
            {
                gpu_mg_params P = {L->nx[l], L->ny[l], L->nz[l],
                                   L->nx[l + 1u], L->ny[l + 1u], L->nz[l + 1u],
                                   (uint32_t)desc->bc, 0u, 0u, 0u,
                                   L->h[l] * L->h[l],
                                   1.0f / (L->h[l] * L->h[l]), 0.0f, dg};
                [enc setComputePipelineState:cache->mg_resid];
                [enc setBuffer:pl offset:pl_off atIndex:0];
                [enc setBuffer:rl offset:rl_off atIndex:1];
                [enc setBuffer:mg_scratch offset:L->r_off atIndex:2];
                [enc setBytes:&P length:sizeof P atIndex:3];
                MTLSize tg = choose_tg_3d(cache->mg_resid, L->nx[l], L->ny[l]);
                [enc dispatchThreads:MTLSizeMake(L->nx[l], L->ny[l], L->nz[l])
                    threadsPerThreadgroup:tg];

                [enc setComputePipelineState:cache->mg_restrict_27];
                [enc setBuffer:mg_scratch offset:L->r_off atIndex:0];
                [enc setBuffer:mg_scratch offset:L->rhs_off[l + 1u] atIndex:1];
                [enc setBytes:&P length:sizeof P atIndex:2];
                MTLSize tgc = choose_tg_3d(cache->mg_restrict_27,
                                           L->nx[l + 1u], L->ny[l + 1u]);
                [enc dispatchThreads:MTLSizeMake(L->nx[l + 1u], L->ny[l + 1u],
                                                 L->nz[l + 1u])
                    threadsPerThreadgroup:tgc];

                encode_zero_f32(enc, cache, mg_scratch, L->p_off[l + 1u],
                                (uint64_t)L->cells[l + 1u]);
            }
        }

        // Coarsest solve
        const float bot_dg = mg_dir_ghost(desc->bc, bot);
        if (use_tg_coarse) {
            const uint32_t bot_nc =
                mg_color_count(desc->bc, L->nx[bot], L->ny[bot], L->nz[bot]);
            gpu_mg_params P = {L->nx[bot], L->ny[bot], L->nz[bot], 0u, 0u, 0u,
                               (uint32_t)desc->bc, 0u, desc->coarse_iters,
                               bot_nc, L->h[bot] * L->h[bot],
                               1.0f / (L->h[bot] * L->h[bot]), 0.0f, bot_dg};
            [enc setComputePipelineState:cache->mg_coarse_rbgs_tg];
            [enc setBuffer:mg_scratch offset:L->p_off[bot] atIndex:0];
            [enc setBuffer:mg_scratch offset:L->rhs_off[bot] atIndex:1];
            [enc setBytes:&P length:sizeof P atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(CFD_COARSE_TG_THREADS, 1u,
                                                  1u)];
        } else {
            encode_mg_rbgs_sweeps(enc, cache, mg_scratch, L->p_off[bot],
                                  mg_scratch, L->rhs_off[bot], L->nx[bot],
                                  L->ny[bot], L->nz[bot], L->h[bot], 0.0f,
                                  desc->bc, bot_dg, desc->coarse_iters);
        }

        // Upward leg
        for (uint32_t l = n_levels - 1u; l > 0u; l--) {
            const uint32_t f = l - 1u;
            const float l_dg = mg_dir_ghost(desc->bc, l);
            const float f_dg = mg_dir_ghost(desc->bc, f);
            id<MTLBuffer> pf = (f == 0u) ? p0 : mg_scratch;
            size_t pf_off = (f == 0u) ? p0_off : L->p_off[f];
            id<MTLBuffer> rf = (f == 0u) ? rhs0 : mg_scratch;
            size_t rf_off = (f == 0u) ? rhs0_off : L->rhs_off[f];

            gpu_mg_params P = {L->nx[f], L->ny[f], L->nz[f], L->nx[l],
                               L->ny[l], L->nz[l], (uint32_t)desc->bc, 0u, 0u,
                               0u, L->h[f] * L->h[f],
                               1.0f / (L->h[f] * L->h[f]), 0.0f, l_dg};
            [enc setComputePipelineState:cache->mg_prolong_add];
            [enc setBuffer:mg_scratch offset:L->p_off[l] atIndex:0];
            [enc setBuffer:pf offset:pf_off atIndex:1];
            [enc setBytes:&P length:sizeof P atIndex:2];
            MTLSize tgp =
                choose_tg_3d(cache->mg_prolong_add, L->nx[f], L->ny[f]);
            [enc dispatchThreads:MTLSizeMake(L->nx[f], L->ny[f], L->nz[f])
                threadsPerThreadgroup:tgp];

            if (desc->nu_post > 0u) {
                encode_mg_rbgs_sweeps(enc, cache, pf, pf_off, rf, rf_off,
                                      L->nx[f], L->ny[f], L->nz[f], L->h[f],
                                      0.0f, desc->bc, f_dg, desc->nu_post);
            }
        }
    }
}

static void encode_div_range(id<MTLComputeCommandEncoder> enc,
                             cfd_gpu_cache *cache, const bm_cfd_proj_desc *desc,
                             id<MTLBuffer> u_b, size_t u_off,
                             id<MTLBuffer> div_out, size_t div_off,
                             uint32_t z_start, uint32_t z_end)
{
    if (z_start >= z_end) {
        return;
    }
    gpu_proj_params P = {desc->nx, desc->ny, desc->nz, z_start, z_end,
                         (uint32_t)desc->bc, desc->scale / (2.0f * desc->h),
                         0.0f};
    [enc setComputePipelineState:cache->cfd_divergence];
    [enc setBuffer:u_b offset:u_off atIndex:0];
    [enc setBuffer:div_out offset:div_off atIndex:1];
    [enc setBytes:&P length:sizeof P atIndex:2];
    MTLSize tg = choose_tg_3d(cache->cfd_divergence, desc->nx, desc->ny);
    [enc dispatchThreads:MTLSizeMake(desc->nx, desc->ny, z_end - z_start)
        threadsPerThreadgroup:tg];
}

static void encode_project_range(id<MTLComputeCommandEncoder> enc,
                                 cfd_gpu_cache *cache,
                                 const bm_cfd_proj_desc *desc,
                                 id<MTLBuffer> u_in, size_t u_in_off,
                                 id<MTLBuffer> p_b, size_t p_off,
                                 id<MTLBuffer> u_out, size_t u_out_off,
                                 uint32_t z_start, uint32_t z_end)
{
    if (z_start >= z_end) {
        return;
    }
    gpu_proj_params P = {desc->nx, desc->ny, desc->nz, z_start, z_end,
                         (uint32_t)desc->bc, desc->scale / (2.0f * desc->h),
                         0.0f};
    [enc setComputePipelineState:cache->cfd_project];
    [enc setBuffer:u_in offset:u_in_off atIndex:0];
    [enc setBuffer:p_b offset:p_off atIndex:1];
    [enc setBuffer:u_out offset:u_out_off atIndex:2];
    [enc setBytes:&P length:sizeof P atIndex:3];
    MTLSize tg = choose_tg_3d(cache->cfd_project, desc->nx, desc->ny);
    [enc dispatchThreads:MTLSizeMake(desc->nx, desc->ny, z_end - z_start)
        threadsPerThreadgroup:tg];
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs (Zero Completion Handlers)
// ---------------------------------------------------------------------------

bm_status bm_gpu_cfd_lbm_d3q19_init_f32_encode(
    bm_gpu_cfd *ctx, void *cb_ptr, const bm_cfd_lbm_desc *desc, void *rho_ptr,
    size_t rho_off, void *u_ptr, size_t u_off, void *solid_ptr,
    size_t solid_off, void *f_out_ptr, size_t f_out_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cfd_lbm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> rho_b = (__bridge id<MTLBuffer>)rho_ptr;
        id<MTLBuffer> u_b = (__bridge id<MTLBuffer>)u_ptr;
        id<MTLBuffer> solid_b = (__bridge id<MTLBuffer>)solid_ptr;
        id<MTLBuffer> f_out = (__bridge id<MTLBuffer>)f_out_ptr;
        const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t r_bytes = n * sizeof(float);
        const size_t u_bytes = n * 3u * sizeof(float);
        const size_t f_bytes = n * BM_CFD_LBM_Q * sizeof(float);
        if (!check_range(rho_b, rho_off, r_bytes, 4u) ||
            !check_range(u_b, u_off, u_bytes, 4u) ||
            !check_range(f_out, f_out_off, f_bytes, 4u) ||
            (solid_b != nil && !check_range(solid_b, solid_off, n, 1u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(f_out, f_out_off, f_bytes, rho_b, rho_off, r_bytes) ||
            bufs_overlap(f_out, f_out_off, f_bytes, u_b, u_off, u_bytes) ||
            (solid_b != nil &&
             bufs_overlap(f_out, f_out_off, f_bytes, solid_b, solid_off, n))) {
            return BM_ERR_ARG;
        }
        id<MTLComputePipelineState> pso = solid_b != nil
                                              ? lazy_cache_get(ctx)->lbm_init_solid
                                              : lazy_cache_get(ctx)->lbm_init_fluid;
        if (check_pso_tg(pso, 1u) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_lbm_init_range(enc, lazy_cache_get(ctx), desc, rho_b, rho_off, u_b, u_off,
                              solid_b, solid_off, f_out, f_out_off, 0u,
                              desc->nz);
        [enc endEncoding];
        return BM_OK;
    }
}

bm_status bm_gpu_cfd_lbm_d3q19_step_f32_encode(
    bm_gpu_cfd *ctx, void *cb_ptr, const bm_cfd_lbm_desc *desc, void *f_a_ptr,
    size_t f_a_off, void *f_b_ptr, size_t f_b_off, void *solid_ptr,
    size_t solid_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cfd_lbm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> f_a = (__bridge id<MTLBuffer>)f_a_ptr;
        id<MTLBuffer> f_b = (__bridge id<MTLBuffer>)f_b_ptr;
        id<MTLBuffer> solid_b = (__bridge id<MTLBuffer>)solid_ptr;
        const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t f_bytes = n * BM_CFD_LBM_Q * sizeof(float);
        if (!check_range(f_a, f_a_off, f_bytes, 4u) ||
            !check_range(f_b, f_b_off, f_bytes, 4u) ||
            (solid_b != nil && !check_range(solid_b, solid_off, n, 1u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(f_a, f_a_off, f_bytes, f_b, f_b_off, f_bytes) ||
            (solid_b != nil &&
             (bufs_overlap(f_a, f_a_off, f_bytes, solid_b, solid_off, n) ||
              bufs_overlap(f_b, f_b_off, f_bytes, solid_b, solid_off, n)))) {
            return BM_ERR_ARG;
        }
        id<MTLComputePipelineState> pso = solid_b != nil
                                              ? lazy_cache_get(ctx)->lbm_step_solid
                                              : lazy_cache_get(ctx)->lbm_step_fluid;
        if (check_pso_tg(pso, 1u) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        for (uint32_t s = 0u; s < desc->n_steps; s++) {
            id<MTLBuffer> src = (s & 1u) == 0u ? f_a : f_b;
            size_t soff = (s & 1u) == 0u ? f_a_off : f_b_off;
            id<MTLBuffer> dst = (s & 1u) == 0u ? f_b : f_a;
            size_t doff = (s & 1u) == 0u ? f_b_off : f_a_off;
            encode_lbm_step_one(enc, lazy_cache_get(ctx), desc, src, soff, dst, doff,
                                solid_b, solid_off, 0u, desc->nz);
        }
        [enc endEncoding];
        return BM_OK;
    }
}

bm_status bm_gpu_cfd_lbm_d3q19_macro_f32_encode(
    bm_gpu_cfd *ctx, void *cb_ptr, const bm_cfd_lbm_desc *desc, void *f_ptr,
    size_t f_off, void *solid_ptr, size_t solid_off, void *rho_out_ptr,
    size_t rho_out_off, void *u_out_ptr, size_t u_out_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cfd_lbm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> f_b = (__bridge id<MTLBuffer>)f_ptr;
        id<MTLBuffer> solid_b = (__bridge id<MTLBuffer>)solid_ptr;
        id<MTLBuffer> rho_out = (__bridge id<MTLBuffer>)rho_out_ptr;
        id<MTLBuffer> u_out = (__bridge id<MTLBuffer>)u_out_ptr;
        const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t f_bytes = n * BM_CFD_LBM_Q * sizeof(float);
        const size_t r_bytes = n * sizeof(float);
        const size_t u_bytes = n * 3u * sizeof(float);
        if (!check_range(f_b, f_off, f_bytes, 4u) ||
            !check_range(rho_out, rho_out_off, r_bytes, 4u) ||
            !check_range(u_out, u_out_off, u_bytes, 4u) ||
            (solid_b != nil && !check_range(solid_b, solid_off, n, 1u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(rho_out, rho_out_off, r_bytes, u_out, u_out_off,
                         u_bytes) ||
            bufs_overlap(rho_out, rho_out_off, r_bytes, f_b, f_off, f_bytes) ||
            bufs_overlap(u_out, u_out_off, u_bytes, f_b, f_off, f_bytes) ||
            (solid_b != nil &&
             (bufs_overlap(rho_out, rho_out_off, r_bytes, solid_b, solid_off,
                           n) ||
              bufs_overlap(u_out, u_out_off, u_bytes, solid_b, solid_off,
                           n)))) {
            return BM_ERR_ARG;
        }
        id<MTLComputePipelineState> pso = solid_b != nil
                                              ? lazy_cache_get(ctx)->lbm_macro_solid
                                              : lazy_cache_get(ctx)->lbm_macro_fluid;
        if (check_pso_tg(pso, 1u) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_lbm_macro_range(enc, lazy_cache_get(ctx), desc, f_b, f_off, solid_b,
                               solid_off, rho_out, rho_out_off, u_out,
                               u_out_off, 0u, desc->nz);
        [enc endEncoding];
        return BM_OK;
    }
}

bm_status bm_gpu_cfd_advect_f32_encode(
    bm_gpu_cfd *ctx, void *cb_ptr, const bm_cfd_advect_desc *desc,
    void *phi_in_ptr, size_t phi_in_off, void *u_ptr, size_t u_off,
    void *phi_out_ptr, size_t phi_out_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cfd_advect_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> phi_in = (__bridge id<MTLBuffer>)phi_in_ptr;
        id<MTLBuffer> u_b = (__bridge id<MTLBuffer>)u_ptr;
        id<MTLBuffer> phi_out = (__bridge id<MTLBuffer>)phi_out_ptr;
        const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t p_bytes = n * desc->channels * sizeof(float);
        const size_t u_bytes = n * 3u * sizeof(float);
        if (!check_range(phi_in, phi_in_off, p_bytes, 4u) ||
            !check_range(u_b, u_off, u_bytes, 4u) ||
            !check_range(phi_out, phi_out_off, p_bytes, 4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(phi_out, phi_out_off, p_bytes, phi_in, phi_in_off,
                         p_bytes) ||
            bufs_overlap(phi_out, phi_out_off, p_bytes, u_b, u_off, u_bytes)) {
            return BM_ERR_ARG;
        }
        if (check_pso_tg(lazy_cache_get(ctx)->advect_sl, 1u) != BM_OK ||
            (desc->method == BM_CFD_ADVECT_MACCORMACK &&
             check_pso_tg(lazy_cache_get(ctx)->advect_mc_corr, 1u) != BM_OK)) {
            return BM_ERR_UNSUPPORTED;
        }
        const float dt_over_h = desc->dt / desc->h;
        if (desc->method == BM_CFD_ADVECT_SEMI_LAGRANGIAN) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            encode_advect_sl_range(enc, lazy_cache_get(ctx), desc->nx, desc->ny,
                                   desc->nz, desc->channels, dt_over_h,
                                   desc->bc, phi_in, phi_in_off, u_b, u_off,
                                   phi_out, phi_out_off, 0u, desc->nz);
            [enc endEncoding];
            return BM_OK;
        }
        // Pre-allocate scratch BEFORE opening any compute encoder
        BmCfdScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) {
            return BM_ERR_METAL;
        }
        if (!ensure_priv(sc, ctx->dev, CFD_SC_PRIV_A, p_bytes)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        encode_advect_sl_range(enc, lazy_cache_get(ctx), desc->nx, desc->ny, desc->nz,
                               desc->channels, dt_over_h, desc->bc, phi_in,
                               phi_in_off, u_b, u_off, sc->_priv[CFD_SC_PRIV_A],
                               0u, 0u, desc->nz);
        encode_advect_mc_range(enc, lazy_cache_get(ctx), desc->nx, desc->ny, desc->nz,
                               desc->channels, dt_over_h, desc->bc, phi_in,
                               phi_in_off, sc->_priv[CFD_SC_PRIV_A], 0u, u_b,
                               u_off, phi_out, phi_out_off, 0u, desc->nz);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_cfd_poisson_mg_f32_encode(bm_gpu_cfd *ctx, void *cb_ptr,
                                           const bm_cfd_poisson_desc *desc,
                                           void *rhs_ptr, size_t rhs_off,
                                           void *p_io_ptr, size_t p_io_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cfd_poisson_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> rhs_b = (__bridge id<MTLBuffer>)rhs_ptr;
        id<MTLBuffer> p_b = (__bridge id<MTLBuffer>)p_io_ptr;
        const size_t n0 = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t bytes = n0 * sizeof(float);
        if (!check_range(rhs_b, rhs_off, bytes, 4u) ||
            !check_range(p_b, p_io_off, bytes, 4u) ||
            bufs_overlap(p_b, p_io_off, bytes, rhs_b, rhs_off, bytes)) {
            return BM_ERR_ARG;
        }
        mg_gpu_layout L;
        build_mg_layout(desc->nx, desc->ny, desc->nz, desc->h, &L);
        const uint32_t bot = L.n_levels - 1u;
        if (check_pso_tg(lazy_cache_get(ctx)->mg_rbgs, 1u) != BM_OK ||
            check_pso_tg(lazy_cache_get(ctx)->mg_resid, 1u) != BM_OK ||
            check_pso_tg(lazy_cache_get(ctx)->mg_restrict_27, 1u) != BM_OK ||
            check_pso_tg(lazy_cache_get(ctx)->mg_prolong_add, 1u) != BM_OK ||
            check_pso_tg(lazy_cache_get(ctx)->cfd_zero_f32, 1u) != BM_OK ||
            (L.cells[bot] <= CFD_COARSE_TG_MAX_CELLS &&
             check_pso_tg(lazy_cache_get(ctx)->mg_coarse_rbgs_tg,
                          CFD_COARSE_TG_THREADS) != BM_OK)) {
            return BM_ERR_UNSUPPORTED;
        }
        BmCfdScratch *sc = nil;
        if (L.total_bytes > 0u) {
            sc = [ctx->encode_pool borrowForDevice:ctx->dev];
            if (sc == nil) {
                return BM_ERR_METAL;
            }
            if (!ensure_priv(sc, ctx->dev, CFD_SC_PRIV_B, L.total_bytes)) {
                [ctx->encode_pool recycle:sc];
                return BM_ERR_MEMORY;
            }
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            if (sc != nil) {
                [ctx->encode_pool recycle:sc];
            }
            return BM_ERR_METAL;
        }
        encode_poisson_mg_core(enc, lazy_cache_get(ctx), desc, &L, rhs_b, rhs_off, p_b,
                               p_io_off,
                               sc != nil ? sc->_priv[CFD_SC_PRIV_B] : nil);
        [enc endEncoding];
        if (sc != nil) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
            [ctx->encode_pool recycle:sc];
        }
        return BM_OK;
    }
}

bm_status bm_gpu_cfd_divergence_f32_encode(bm_gpu_cfd *ctx, void *cb_ptr,
                                           const bm_cfd_proj_desc *desc,
                                           void *u_ptr, size_t u_off,
                                           void *div_out_ptr,
                                           size_t div_out_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cfd_proj_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> u_b = (__bridge id<MTLBuffer>)u_ptr;
        id<MTLBuffer> div_out = (__bridge id<MTLBuffer>)div_out_ptr;
        const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t u_bytes = n * 3u * sizeof(float);
        const size_t d_bytes = n * sizeof(float);
        if (!check_range(u_b, u_off, u_bytes, 4u) ||
            !check_range(div_out, div_out_off, d_bytes, 4u) ||
            bufs_overlap(div_out, div_out_off, d_bytes, u_b, u_off, u_bytes)) {
            return BM_ERR_ARG;
        }
        if (check_pso_tg(lazy_cache_get(ctx)->cfd_divergence, 1u) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_div_range(enc, lazy_cache_get(ctx), desc, u_b, u_off, div_out,
                         div_out_off, 0u, desc->nz);
        [enc endEncoding];
        return BM_OK;
    }
}

bm_status bm_gpu_cfd_project_f32_encode(bm_gpu_cfd *ctx, void *cb_ptr,
                                        const bm_cfd_proj_desc *desc,
                                        void *u_in_ptr, size_t u_in_off,
                                        void *p_ptr, size_t p_off,
                                        void *u_out_ptr, size_t u_out_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cfd_proj_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> u_in = (__bridge id<MTLBuffer>)u_in_ptr;
        id<MTLBuffer> p_b = (__bridge id<MTLBuffer>)p_ptr;
        id<MTLBuffer> u_out = (__bridge id<MTLBuffer>)u_out_ptr;
        const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t u_bytes = n * 3u * sizeof(float);
        const size_t p_bytes = n * sizeof(float);
        if (!check_range(u_in, u_in_off, u_bytes, 4u) ||
            !check_range(p_b, p_off, p_bytes, 4u) ||
            !check_range(u_out, u_out_off, u_bytes, 4u) ||
            bufs_partial_overlap(u_out, u_out_off, u_bytes, u_in, u_in_off,
                                 u_bytes) ||
            bufs_overlap(u_out, u_out_off, u_bytes, p_b, p_off, p_bytes)) {
            return BM_ERR_ARG;
        }
        if (check_pso_tg(lazy_cache_get(ctx)->cfd_project, 1u) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        encode_project_range(enc, lazy_cache_get(ctx), desc, u_in, u_in_off, p_b, p_off,
                             u_out, u_out_off, 0u, desc->nz);
        [enc endEncoding];
        return BM_OK;
    }
}

static bm_status encode_ns_step_with_scratch(
    cfd_gpu_cache *cache, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmCfdScratch *sc, const bm_cfd_ns_desc *desc, id<MTLBuffer> u_in,
    size_t u_in_off, id<MTLBuffer> u_out, size_t u_out_off, id<MTLBuffer> p_io,
    size_t p_io_off)
{
    const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
    const size_t u_bytes = n * 3u * sizeof(float);
    const size_t p_bytes = n * sizeof(float);
    const int do_mc = (desc->advect_method == BM_CFD_ADVECT_MACCORMACK);
    const int do_diff = (desc->nu > 0.0f && desc->diffuse_iters > 0u);

    mg_gpu_layout L;
    build_mg_layout(desc->nx, desc->ny, desc->nz, desc->h, &L);
    const uint32_t bot = L.n_levels - 1u;
    if (check_pso_tg(cache->advect_sl, 1u) != BM_OK ||
        (do_mc && check_pso_tg(cache->advect_mc_corr, 1u) != BM_OK) ||
        check_pso_tg(cache->cfd_divergence, 1u) != BM_OK ||
        check_pso_tg(cache->cfd_project, 1u) != BM_OK ||
        check_pso_tg(cache->mg_rbgs, 1u) != BM_OK ||
        check_pso_tg(cache->mg_resid, 1u) != BM_OK ||
        check_pso_tg(cache->mg_restrict_27, 1u) != BM_OK ||
        check_pso_tg(cache->mg_prolong_add, 1u) != BM_OK ||
        check_pso_tg(cache->cfd_zero_f32, 1u) != BM_OK ||
        (do_diff && check_pso_tg(cache->cfd_copy_f32, 1u) != BM_OK) ||
        (L.cells[bot] <= CFD_COARSE_TG_MAX_CELLS &&
         check_pso_tg(cache->mg_coarse_rbgs_tg, CFD_COARSE_TG_THREADS) !=
             BM_OK)) {
        return BM_ERR_UNSUPPORTED;
    }

    // Pre-allocate ALL scratch slots BEFORE opening any compute encoder.
    // Slot C is reused for MacCormack phi_hat (u_bytes) and Poisson rhs
    // (p_bytes), so size it to max(u_bytes, p_bytes).
    const size_t slot_c_bytes = do_mc ? u_bytes : p_bytes;
    if (!ensure_priv(sc, dev, CFD_SC_PRIV_A, u_bytes) ||
        (L.total_bytes > 0u &&
         !ensure_priv(sc, dev, CFD_SC_PRIV_B, L.total_bytes)) ||
        !ensure_priv(sc, dev, CFD_SC_PRIV_C, slot_c_bytes) ||
        (do_diff && !ensure_priv(sc, dev, CFD_SC_PRIV_D, p_bytes))) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    id<MTLBuffer> u_star = sc->_priv[CFD_SC_PRIV_A];
    id<MTLBuffer> mg_buf = L.total_bytes > 0u ? sc->_priv[CFD_SC_PRIV_B] : nil;
    id<MTLBuffer> slot_c = sc->_priv[CFD_SC_PRIV_C];
    const float dt_over_h = desc->dt / desc->h;

    // 1. Advect u_in -> u_star
    if (!do_mc) {
        encode_advect_sl_range(enc, cache, desc->nx, desc->ny, desc->nz, 3u,
                               dt_over_h, desc->bc, u_in, u_in_off, u_in,
                               u_in_off, u_star, 0u, 0u, desc->nz);
    } else {
        encode_advect_sl_range(enc, cache, desc->nx, desc->ny, desc->nz, 3u,
                               dt_over_h, desc->bc, u_in, u_in_off, u_in,
                               u_in_off, slot_c, 0u, 0u, desc->nz);
        encode_advect_mc_range(enc, cache, desc->nx, desc->ny, desc->nz, 3u,
                               dt_over_h, desc->bc, u_in, u_in_off, slot_c, 0u,
                               u_in, u_in_off, u_star, 0u, 0u, desc->nz);
    }

    // 2. Optional implicit backward-Euler viscous diffusion
    if (do_diff) {
        const float ha = (desc->dt * desc->nu) / (desc->h * desc->h);
        id<MTLBuffer> diff_rhs = sc->_priv[CFD_SC_PRIV_D];
        for (uint32_t ch = 0u; ch < 3u; ch++) {
            const size_t coff = (size_t)ch * p_bytes;
            encode_copy_f32(enc, cache, u_star, coff, diff_rhs, 0u,
                            (uint64_t)n);
            encode_mg_rbgs_sweeps(enc, cache, u_star, coff, diff_rhs, 0u,
                                  desc->nx, desc->ny, desc->nz, desc->h, ha,
                                  desc->bc, 0.0f, desc->diffuse_iters);
        }
    }

    // 3. Divergence RHS = (-1 / dt) * div(u_star) into slot_c
    bm_cfd_proj_desc dd = {desc->nx, desc->ny, desc->nz, desc->h,
                           -1.0f / desc->dt, desc->bc};
    encode_div_range(enc, cache, &dd, u_star, 0u, slot_c, 0u, 0u, desc->nz);

    // 4. Multigrid Pressure Poisson (-Delta_h p = rhs)
    if (desc->warm_start == 0u) {
        encode_zero_f32(enc, cache, p_io, p_io_off, (uint64_t)n);
    }
    bm_cfd_poisson_desc pd = {desc->nx,          desc->ny,     desc->nz,
                              desc->h,           desc->bc,     desc->n_vcycles,
                              desc->nu_pre,      desc->nu_post,
                              desc->coarse_iters};
    encode_poisson_mg_core(enc, cache, &pd, &L, slot_c, 0u, p_io, p_io_off,
                           mg_buf);

    // 5. Pressure gradient projection u_out = u_star - dt * grad(p)
    bm_cfd_proj_desc prd = {desc->nx, desc->ny, desc->nz, desc->h, desc->dt,
                            desc->bc};
    encode_project_range(enc, cache, &prd, u_star, 0u, p_io, p_io_off, u_out,
                         u_out_off, 0u, desc->nz);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_cfd_ns_step_f32_encode(bm_gpu_cfd *ctx, void *cb_ptr,
                                        const bm_cfd_ns_desc *desc,
                                        void *u_in_ptr, size_t u_in_off,
                                        void *u_out_ptr, size_t u_out_off,
                                        void *p_io_ptr, size_t p_io_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cfd_ns_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> u_in = (__bridge id<MTLBuffer>)u_in_ptr;
        id<MTLBuffer> u_out = (__bridge id<MTLBuffer>)u_out_ptr;
        id<MTLBuffer> p_io = (__bridge id<MTLBuffer>)p_io_ptr;
        const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t u_bytes = n * 3u * sizeof(float);
        const size_t p_bytes = n * sizeof(float);
        if (!check_range(u_in, u_in_off, u_bytes, 4u) ||
            !check_range(u_out, u_out_off, u_bytes, 4u) ||
            !check_range(p_io, p_io_off, p_bytes, 4u) ||
            bufs_partial_overlap(u_out, u_out_off, u_bytes, u_in, u_in_off,
                                 u_bytes) ||
            bufs_overlap(p_io, p_io_off, p_bytes, u_in, u_in_off, u_bytes) ||
            bufs_overlap(p_io, p_io_off, p_bytes, u_out, u_out_off, u_bytes)) {
            return BM_ERR_ARG;
        }
        BmCfdScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) {
            return BM_ERR_METAL;
        }
        st = encode_ns_step_with_scratch(lazy_cache_get(ctx), ctx->dev, cb, sc, desc,
                                         u_in, u_in_off, u_out, u_out_off, p_io,
                                         p_io_off);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

// ---------------------------------------------------------------------------
// Synchronous Whole-Machine Execution Helpers & Public APIs
// ---------------------------------------------------------------------------

static inline bm_cfd_mode resolve_mode(bm_cfd_mode configured, int any_priv,
                                       size_t cells, size_t cpu_max_cells,
                                       size_t hetero_min_cells)
{
    if (configured == BM_CFD_GPU) {
        return BM_CFD_GPU;
    }
    if (configured == BM_CFD_CPU) {
        return BM_CFD_CPU;
    }
    if (configured == BM_CFD_HETERO) {
        return BM_CFD_HETERO;
    }
    if (any_priv) {
        return BM_CFD_GPU;
    }
    if (cells <= cpu_max_cells) {
        return BM_CFD_CPU;
    }
    if (cells >= hetero_min_cells) {
        return BM_CFD_HETERO;
    }
    return BM_CFD_GPU;
}

static inline void fill_info(bm_cfd_info *info, double gpu_ns, uint64_t bi,
                             uint64_t bo)
{
    if (info != NULL) {
        info->gpu_ns = gpu_ns;
        info->bytes_in = bi;
        info->bytes_out = bo;
    }
}

bm_status bm_gpu_cfd_lbm_d3q19_init_f32(bm_gpu_cfd *ctx,
                                        const bm_cfd_lbm_desc *desc,
                                        void *rho_ptr, void *u_ptr,
                                        void *solid_ptr, void *f_out_ptr,
                                        const bm_cfd_params *params,
                                        bm_cfd_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cfd_lbm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cfd_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> rho_b = (__bridge id<MTLBuffer>)rho_ptr;
        id<MTLBuffer> u_b = (__bridge id<MTLBuffer>)u_ptr;
        id<MTLBuffer> solid_b = (__bridge id<MTLBuffer>)solid_ptr;
        id<MTLBuffer> f_out = (__bridge id<MTLBuffer>)f_out_ptr;
        const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t r_bytes = n * sizeof(float);
        const size_t u_bytes = n * 3u * sizeof(float);
        const size_t f_bytes = n * BM_CFD_LBM_Q * sizeof(float);
        if (!check_range(rho_b, 0u, r_bytes, 4u) ||
            !check_range(u_b, 0u, u_bytes, 4u) ||
            !check_range(f_out, 0u, f_bytes, 4u) ||
            (solid_b != nil && !check_range(solid_b, 0u, n, 1u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(f_out, 0u, f_bytes, rho_b, 0u, r_bytes) ||
            bufs_overlap(f_out, 0u, f_bytes, u_b, 0u, u_bytes) ||
            (solid_b != nil && bufs_overlap(f_out, 0u, f_bytes, solid_b, 0u, n))) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(rho_b) || is_private_buf(u_b) ||
                             is_private_buf(f_out) ||
                             (solid_b != nil && is_private_buf(solid_b));
        if ((ctx->mode == BM_CFD_CPU || ctx->mode == BM_CFD_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t bi = (uint64_t)r_bytes + u_bytes +
                            (solid_b != nil ? (uint64_t)n : 0ull);
        const uint64_t bo = (uint64_t)f_bytes;
        const bm_cfd_mode eff =
            resolve_mode(ctx->mode, any_priv, n, 16384u, 1048576u);

        if (eff == BM_CFD_CPU) {
            st = bm_cpu_cfd_lbm_init_zrange(
                desc, (const float *)rho_b.contents, (const float *)u_b.contents,
                solid_b != nil ? (const uint8_t *)solid_b.contents : NULL,
                (float *)f_out.contents, 0u, desc->nz,
                params ? params->threads : 0u);
            if (st == BM_OK) {
                fill_info(info, 0.0, bi, bo);
            }
            return st;
        }

        pthread_mutex_lock(&ctx->lock);
        id<MTLComputePipelineState> pso = solid_b != nil
                                              ? lazy_cache_get(ctx)->lbm_init_solid
                                              : lazy_cache_get(ctx)->lbm_init_fluid;
        if (check_pso_tg(pso, 1u) != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_UNSUPPORTED;
        }
        const uint64_t key =
            shape_key_3d(desc->nx, desc->ny, desc->nz, solid_b != nil ? 1u : 0u);
        cfd_z_split sp;
        memset(&sp, 0, sizeof sp);
        double frac = 1.0;
        if (eff == BM_CFD_HETERO) {
            frac = hetero_choose_frac(ctx, CFD_OP_LBM_INIT, key, (double)n,
                                      0.65);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                st = bm_cpu_cfd_lbm_init_zrange(
                    desc, (const float *)rho_b.contents,
                    (const float *)u_b.contents,
                    solid_b != nil ? (const uint8_t *)solid_b.contents : NULL,
                    (float *)f_out.contents, 0u, desc->nz,
                    params ? params->threads : 0u);
                if (st == BM_OK) {
                    fill_info(info, 0.0, bi, bo);
                }
                return st;
            }
            sp = plan_hetero_z_split(desc->nx, desc->ny, desc->nz,
                                     BM_CFD_LBM_Q, frac);
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        const uint32_t gz0 = sp.can_split ? sp.gpu_z0 : 0u;
        const uint32_t gz1 = sp.can_split ? sp.gpu_z1 : desc->nz;
        encode_lbm_init_range(enc, lazy_cache_get(ctx), desc, rho_b, 0u, u_b, 0u,
                              solid_b, 0u, f_out, 0u, gz0, gz1);
        [enc endEncoding];

        double gpu_ns = 0.0;
        if (!sp.can_split) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
            pthread_mutex_unlock(&ctx->lock);
            if (st == BM_OK) {
                fill_info(info, gpu_ns, bi, bo);
            }
            return st;
        }

        const int cal_wait =
            want_hetero_cal_wait(ctx, CFD_OP_LBM_INIT, key) || (info != NULL);
        const uint64_t sig = cal_wait ? 0ull : ++ctx->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        const uint64_t commit_up =
            host_sec_ns([NSProcessInfo processInfo].systemUptime);
        const uint64_t t_commit = bm_cpu_now_ns();
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        st = bm_cpu_cfd_lbm_init_zrange(
            desc, (const float *)rho_b.contents, (const float *)u_b.contents,
            solid_b != nil ? (const uint8_t *)solid_b.contents : NULL,
            (float *)f_out.contents, sp.cpu_z0, sp.cpu_z1,
            params ? params->threads : 0u);
        const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

        int gpu_early = 0;
        bm_status gst = BM_OK;
        if (cal_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            } else if (info != NULL) {
                CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            gst = wait_event_spin(ctx, sig);
            if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gst = BM_ERR_GPU;
            }
        }
        const uint64_t gpu_wall = bm_cpu_now_ns() - t_commit;
        if (st == BM_OK && gst == BM_OK) {
            const double gw = (double)(gz1 - gz0) * (double)desc->nx * desc->ny;
            const double cw =
                (double)(sp.cpu_z1 - sp.cpu_z0) * (double)desc->nx * desc->ny;
            hetero_record(ctx, CFD_OP_LBM_INIT, key, gw, cw, commit_up, cb,
                          cpu_dur, gpu_wall, cal_wait, gpu_early);
        }
        pthread_mutex_unlock(&ctx->lock);

        if (st == BM_OK && gst == BM_OK && sp.guard_z > 0u) {
            st = bm_cpu_cfd_lbm_init_zrange(
                desc, (const float *)rho_b.contents, (const float *)u_b.contents,
                solid_b != nil ? (const uint8_t *)solid_b.contents : NULL,
                (float *)f_out.contents, 0u, sp.guard_z,
                params ? params->threads : 0u);
            if (st == BM_OK) {
                st = bm_cpu_cfd_lbm_init_zrange(
                    desc, (const float *)rho_b.contents,
                    (const float *)u_b.contents,
                    solid_b != nil ? (const uint8_t *)solid_b.contents : NULL,
                    (float *)f_out.contents, sp.gpu_z1, sp.cpu_z0,
                    params ? params->threads : 0u);
            }
        }
        if (gst != BM_OK) {
            return gst;
        }
        if (st == BM_OK) {
            fill_info(info, gpu_ns, bi, bo);
        }
        return st;
    }
}

bm_status bm_gpu_cfd_lbm_d3q19_step_f32(bm_gpu_cfd *ctx,
                                        const bm_cfd_lbm_desc *desc,
                                        void *f_a_ptr, void *f_b_ptr,
                                        void *solid_ptr,
                                        const bm_cfd_params *params,
                                        bm_cfd_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cfd_lbm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cfd_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> f_a = (__bridge id<MTLBuffer>)f_a_ptr;
        id<MTLBuffer> f_b = (__bridge id<MTLBuffer>)f_b_ptr;
        id<MTLBuffer> solid_b = (__bridge id<MTLBuffer>)solid_ptr;
        const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t f_bytes = n * BM_CFD_LBM_Q * sizeof(float);
        if (!check_range(f_a, 0u, f_bytes, 4u) ||
            !check_range(f_b, 0u, f_bytes, 4u) ||
            (solid_b != nil && !check_range(solid_b, 0u, n, 1u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(f_a, 0u, f_bytes, f_b, 0u, f_bytes) ||
            (solid_b != nil &&
             (bufs_overlap(f_a, 0u, f_bytes, solid_b, 0u, n) ||
              bufs_overlap(f_b, 0u, f_bytes, solid_b, 0u, n)))) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(f_a) || is_private_buf(f_b) ||
                             (solid_b != nil && is_private_buf(solid_b));
        if ((ctx->mode == BM_CFD_CPU || ctx->mode == BM_CFD_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t bi =
            ((uint64_t)f_bytes + (solid_b != nil ? (uint64_t)n : 0ull)) *
            desc->n_steps;
        const uint64_t bo = (uint64_t)f_bytes * desc->n_steps;
        // Multi-step AUTO prefers single-CB GPU (zero host barrier between steps);
        // single-step SLC-resident grids [131072, 1048576] use HETERO on shared
        // buffers, while DRAM-saturated grids > 1M route directly to GPU.
        const bm_cfd_mode eff =
            (ctx->mode == BM_CFD_AUTO && !any_priv && desc->n_steps == 1u &&
             n >= 131072u && n <= 1048576u)
                ? BM_CFD_HETERO
                : resolve_mode(ctx->mode, any_priv, n, 16384u, SIZE_MAX);

        if (eff == BM_CFD_CPU) {
            st = bm_cpu_cfd_lbm_d3q19_step_f32(
                desc, (float *)f_a.contents, (float *)f_b.contents,
                solid_b != nil ? (const uint8_t *)solid_b.contents : NULL,
                params);
            if (st == BM_OK) {
                fill_info(info, 0.0, bi, bo);
            }
            return st;
        }

        pthread_mutex_lock(&ctx->lock);
        id<MTLComputePipelineState> pso = solid_b != nil
                                              ? lazy_cache_get(ctx)->lbm_step_solid
                                              : lazy_cache_get(ctx)->lbm_step_fluid;
        if (check_pso_tg(pso, 1u) != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_UNSUPPORTED;
        }

        double gpu_ns = 0.0;
        if (eff == BM_CFD_GPU) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            for (uint32_t s = 0u; s < desc->n_steps; s++) {
                id<MTLBuffer> src = (s & 1u) == 0u ? f_a : f_b;
                id<MTLBuffer> dst = (s & 1u) == 0u ? f_b : f_a;
                encode_lbm_step_one(enc, lazy_cache_get(ctx), desc, src, 0u, dst, 0u,
                                    solid_b, 0u, 0u, desc->nz);
            }
            [enc endEncoding];
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
            pthread_mutex_unlock(&ctx->lock);
            if (st == BM_OK) {
                fill_info(info, gpu_ns, bi, bo);
            }
            return st;
        }

        // BM_CFD_HETERO: single-step or stepped sync across GPU + 10 P-cores
        const uint64_t key = shape_key_3d(
            desc->nx, desc->ny, desc->nz, solid_b != nil ? 1u : 0u);
        const uint32_t threads = params ? params->threads : 0u;
        const uint8_t *solid_p =
            solid_b != nil ? (const uint8_t *)solid_b.contents : NULL;

        for (uint32_t s = 0u; s < desc->n_steps; s++) {
            id<MTLBuffer> src = (s & 1u) == 0u ? f_a : f_b;
            id<MTLBuffer> dst = (s & 1u) == 0u ? f_b : f_a;
            const double frac = hetero_choose_frac(ctx, CFD_OP_LBM_STEP, key,
                                                   (double)n, 0.80);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                st = bm_cpu_cfd_lbm_step_zrange(desc, (const float *)src.contents,
                                                (float *)dst.contents, solid_p,
                                                0u, desc->nz, threads);
                if (st != BM_OK) {
                    return st;
                }
                pthread_mutex_lock(&ctx->lock);
                continue;
            }
            cfd_z_split sp = plan_hetero_z_split(desc->nx, desc->ny, desc->nz,
                                                 BM_CFD_LBM_Q, frac);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            const uint32_t gz0 = sp.can_split ? sp.gpu_z0 : 0u;
            const uint32_t gz1 = sp.can_split ? sp.gpu_z1 : desc->nz;
            encode_lbm_step_one(enc, lazy_cache_get(ctx), desc, src, 0u, dst, 0u,
                                solid_b, 0u, gz0, gz1);
            [enc endEncoding];

            if (!sp.can_split) {
                st = commit_and_wait_locked(ctx, cb, 0,
                                            info != NULL ? &gpu_ns : NULL);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                continue;
            }

            const int cal_wait =
                want_hetero_cal_wait(ctx, CFD_OP_LBM_STEP, key) ||
                (info != NULL);
            const uint64_t sig = cal_wait ? 0ull : ++ctx->signal;
            if (!cal_wait) {
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            const uint64_t commit_up =
                host_sec_ns([NSProcessInfo processInfo].systemUptime);
            const uint64_t t_commit = bm_cpu_now_ns();
            [cb commit];

            const uint64_t t_cpu0 = bm_cpu_now_ns();
            st = bm_cpu_cfd_lbm_step_zrange(desc, (const float *)src.contents,
                                            (float *)dst.contents, solid_p,
                                            sp.cpu_z0, sp.cpu_z1, threads);
            const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

            int gpu_early = 0;
            bm_status gst = BM_OK;
            if (cal_wait) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gst = BM_ERR_GPU;
                } else if (info != NULL) {
                    CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    gpu_ns += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else {
                gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
            }
            const uint64_t gpu_wall = bm_cpu_now_ns() - t_commit;
            if (st == BM_OK && gst == BM_OK) {
                const double gw =
                    (double)(gz1 - gz0) * (double)desc->nx * desc->ny;
                const double cw = (double)(sp.cpu_z1 - sp.cpu_z0) *
                                  (double)desc->nx * desc->ny;
                hetero_record(ctx, CFD_OP_LBM_STEP, key, gw, cw, commit_up, cb,
                              cpu_dur, gpu_wall, cal_wait, gpu_early);
            }
            if (gst != BM_OK || st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return gst != BM_OK ? gst : st;
            }
            if (sp.guard_z > 0u) {
                st = bm_cpu_cfd_lbm_step_zrange(
                    desc, (const float *)src.contents, (float *)dst.contents,
                    solid_p, 0u, sp.guard_z, threads);
                if (st == BM_OK) {
                    st = bm_cpu_cfd_lbm_step_zrange(
                        desc, (const float *)src.contents,
                        (float *)dst.contents, solid_p, sp.gpu_z1, sp.cpu_z0,
                        threads);
                }
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        fill_info(info, gpu_ns, bi, bo);
        return BM_OK;
    }
}

bm_status bm_gpu_cfd_lbm_d3q19_macro_f32(bm_gpu_cfd *ctx,
                                         const bm_cfd_lbm_desc *desc,
                                         void *f_ptr, void *solid_ptr,
                                         void *rho_out_ptr, void *u_out_ptr,
                                         const bm_cfd_params *params,
                                         bm_cfd_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cfd_lbm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cfd_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> f_b = (__bridge id<MTLBuffer>)f_ptr;
        id<MTLBuffer> solid_b = (__bridge id<MTLBuffer>)solid_ptr;
        id<MTLBuffer> rho_out = (__bridge id<MTLBuffer>)rho_out_ptr;
        id<MTLBuffer> u_out = (__bridge id<MTLBuffer>)u_out_ptr;
        const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t f_bytes = n * BM_CFD_LBM_Q * sizeof(float);
        const size_t r_bytes = n * sizeof(float);
        const size_t u_bytes = n * 3u * sizeof(float);
        if (!check_range(f_b, 0u, f_bytes, 4u) ||
            !check_range(rho_out, 0u, r_bytes, 4u) ||
            !check_range(u_out, 0u, u_bytes, 4u) ||
            (solid_b != nil && !check_range(solid_b, 0u, n, 1u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(rho_out, 0u, r_bytes, u_out, 0u, u_bytes) ||
            bufs_overlap(rho_out, 0u, r_bytes, f_b, 0u, f_bytes) ||
            bufs_overlap(u_out, 0u, u_bytes, f_b, 0u, f_bytes) ||
            (solid_b != nil &&
             (bufs_overlap(rho_out, 0u, r_bytes, solid_b, 0u, n) ||
              bufs_overlap(u_out, 0u, u_bytes, solid_b, 0u, n)))) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(f_b) || is_private_buf(rho_out) ||
                             is_private_buf(u_out) ||
                             (solid_b != nil && is_private_buf(solid_b));
        if ((ctx->mode == BM_CFD_CPU || ctx->mode == BM_CFD_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t bi =
            (uint64_t)f_bytes + (solid_b != nil ? (uint64_t)n : 0ull);
        const uint64_t bo = (uint64_t)r_bytes + u_bytes;
        const bm_cfd_mode eff =
            resolve_mode(ctx->mode, any_priv, n, 16384u, 1048576u);

        if (eff == BM_CFD_CPU) {
            st = bm_cpu_cfd_lbm_macro_zrange(
                desc, (const float *)f_b.contents,
                solid_b != nil ? (const uint8_t *)solid_b.contents : NULL,
                (float *)rho_out.contents, (float *)u_out.contents, 0u,
                desc->nz, params ? params->threads : 0u);
            if (st == BM_OK) {
                fill_info(info, 0.0, bi, bo);
            }
            return st;
        }

        pthread_mutex_lock(&ctx->lock);
        id<MTLComputePipelineState> pso = solid_b != nil
                                              ? lazy_cache_get(ctx)->lbm_macro_solid
                                              : lazy_cache_get(ctx)->lbm_macro_fluid;
        if (check_pso_tg(pso, 1u) != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_UNSUPPORTED;
        }
        const uint64_t key =
            shape_key_3d(desc->nx, desc->ny, desc->nz, solid_b != nil ? 1u : 0u);
        cfd_z_split sp;
        memset(&sp, 0, sizeof sp);
        if (eff == BM_CFD_HETERO) {
            const double frac = hetero_choose_frac(ctx, CFD_OP_LBM_MACRO, key,
                                                   (double)n, 0.65);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                st = bm_cpu_cfd_lbm_macro_zrange(
                    desc, (const float *)f_b.contents,
                    solid_b != nil ? (const uint8_t *)solid_b.contents : NULL,
                    (float *)rho_out.contents, (float *)u_out.contents, 0u,
                    desc->nz, params ? params->threads : 0u);
                if (st == BM_OK) {
                    fill_info(info, 0.0, bi, bo);
                }
                return st;
            }
            sp = plan_hetero_z_split(desc->nx, desc->ny, desc->nz, 3u, frac);
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        const uint32_t gz0 = sp.can_split ? sp.gpu_z0 : 0u;
        const uint32_t gz1 = sp.can_split ? sp.gpu_z1 : desc->nz;
        encode_lbm_macro_range(enc, lazy_cache_get(ctx), desc, f_b, 0u, solid_b, 0u,
                               rho_out, 0u, u_out, 0u, gz0, gz1);
        [enc endEncoding];

        double gpu_ns = 0.0;
        if (!sp.can_split) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
            pthread_mutex_unlock(&ctx->lock);
            if (st == BM_OK) {
                fill_info(info, gpu_ns, bi, bo);
            }
            return st;
        }

        const int cal_wait =
            want_hetero_cal_wait(ctx, CFD_OP_LBM_MACRO, key) || (info != NULL);
        const uint64_t sig = cal_wait ? 0ull : ++ctx->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        const uint64_t commit_up =
            host_sec_ns([NSProcessInfo processInfo].systemUptime);
        const uint64_t t_commit = bm_cpu_now_ns();
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        st = bm_cpu_cfd_lbm_macro_zrange(
            desc, (const float *)f_b.contents,
            solid_b != nil ? (const uint8_t *)solid_b.contents : NULL,
            (float *)rho_out.contents, (float *)u_out.contents, sp.cpu_z0,
            sp.cpu_z1, params ? params->threads : 0u);
        const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

        int gpu_early = 0;
        bm_status gst = BM_OK;
        if (cal_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            } else if (info != NULL) {
                CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            gst = wait_event_spin(ctx, sig);
            if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gst = BM_ERR_GPU;
            }
        }
        const uint64_t gpu_wall = bm_cpu_now_ns() - t_commit;
        if (st == BM_OK && gst == BM_OK) {
            const double gw = (double)(gz1 - gz0) * (double)desc->nx * desc->ny;
            const double cw =
                (double)(sp.cpu_z1 - sp.cpu_z0) * (double)desc->nx * desc->ny;
            hetero_record(ctx, CFD_OP_LBM_MACRO, key, gw, cw, commit_up, cb,
                          cpu_dur, gpu_wall, cal_wait, gpu_early);
        }
        pthread_mutex_unlock(&ctx->lock);

        if (st == BM_OK && gst == BM_OK && sp.guard_z > 0u) {
            const uint8_t *sp_ptr =
                solid_b != nil ? (const uint8_t *)solid_b.contents : NULL;
            st = bm_cpu_cfd_lbm_macro_zrange(
                desc, (const float *)f_b.contents, sp_ptr,
                (float *)rho_out.contents, (float *)u_out.contents, 0u,
                sp.guard_z, params ? params->threads : 0u);
            if (st == BM_OK) {
                st = bm_cpu_cfd_lbm_macro_zrange(
                    desc, (const float *)f_b.contents, sp_ptr,
                    (float *)rho_out.contents, (float *)u_out.contents,
                    sp.gpu_z1, sp.cpu_z0, params ? params->threads : 0u);
            }
        }
        if (gst != BM_OK) {
            return gst;
        }
        if (st == BM_OK) {
            fill_info(info, gpu_ns, bi, bo);
        }
        return st;
    }
}

bm_status bm_gpu_cfd_advect_f32(bm_gpu_cfd *ctx, const bm_cfd_advect_desc *desc,
                                void *phi_in_ptr, void *u_ptr,
                                void *phi_out_ptr, const bm_cfd_params *params,
                                bm_cfd_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cfd_advect_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cfd_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> phi_in = (__bridge id<MTLBuffer>)phi_in_ptr;
        id<MTLBuffer> u_b = (__bridge id<MTLBuffer>)u_ptr;
        id<MTLBuffer> phi_out = (__bridge id<MTLBuffer>)phi_out_ptr;
        const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t p_bytes = n * desc->channels * sizeof(float);
        const size_t u_bytes = n * 3u * sizeof(float);
        if (!check_range(phi_in, 0u, p_bytes, 4u) ||
            !check_range(u_b, 0u, u_bytes, 4u) ||
            !check_range(phi_out, 0u, p_bytes, 4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(phi_out, 0u, p_bytes, phi_in, 0u, p_bytes) ||
            bufs_overlap(phi_out, 0u, p_bytes, u_b, 0u, u_bytes)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(phi_in) || is_private_buf(u_b) ||
                             is_private_buf(phi_out);
        if ((ctx->mode == BM_CFD_CPU || ctx->mode == BM_CFD_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t bi = (uint64_t)(phi_in == u_b ? u_bytes
                                                     : (p_bytes + u_bytes));
        const uint64_t bo = (uint64_t)p_bytes;
        const int is_mc = (desc->method == BM_CFD_ADVECT_MACCORMACK);
        const bm_cfd_mode eff =
            resolve_mode(ctx->mode, any_priv, n, 16384u,
                         is_mc ? SIZE_MAX : 1048576u);

        if (eff == BM_CFD_CPU) {
            st = bm_cpu_cfd_advect_f32(desc, (const float *)phi_in.contents,
                                       (const float *)u_b.contents,
                                       (float *)phi_out.contents, params);
            if (st == BM_OK) {
                fill_info(info, 0.0, bi, bo);
            }
            return st;
        }

        const float dt_over_h = desc->dt / desc->h;
        pthread_mutex_lock(&ctx->lock);
        if (check_pso_tg(lazy_cache_get(ctx)->advect_sl, 1u) != BM_OK ||
            (is_mc && check_pso_tg(lazy_cache_get(ctx)->advect_mc_corr, 1u) != BM_OK)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_UNSUPPORTED;
        }

        double gpu_ns = 0.0;
        if (eff == BM_CFD_GPU) {
            if (is_mc &&
                !ensure_priv(ctx->sync_scratch, ctx->dev, CFD_SC_PRIV_A,
                             p_bytes)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            if (!is_mc) {
                encode_advect_sl_range(enc, lazy_cache_get(ctx), desc->nx, desc->ny,
                                       desc->nz, desc->channels, dt_over_h,
                                       desc->bc, phi_in, 0u, u_b, 0u, phi_out,
                                       0u, 0u, desc->nz);
            } else {
                id<MTLBuffer> hat = ctx->sync_scratch->_priv[CFD_SC_PRIV_A];
                encode_advect_sl_range(enc, lazy_cache_get(ctx), desc->nx, desc->ny,
                                       desc->nz, desc->channels, dt_over_h,
                                       desc->bc, phi_in, 0u, u_b, 0u, hat, 0u,
                                       0u, desc->nz);
                encode_advect_mc_range(enc, lazy_cache_get(ctx), desc->nx, desc->ny,
                                       desc->nz, desc->channels, dt_over_h,
                                       desc->bc, phi_in, 0u, hat, 0u, u_b, 0u,
                                       phi_out, 0u, 0u, desc->nz);
            }
            [enc endEncoding];
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
            pthread_mutex_unlock(&ctx->lock);
            if (st == BM_OK) {
                fill_info(info, gpu_ns, bi, bo);
            }
            return st;
        }

        // BM_CFD_HETERO (independent adaptive splits for Pass 1 SL and Pass 2 MC)
        const uint64_t key =
            shape_key_3d(desc->nx, desc->ny, desc->nz,
                         desc->channels * 8u + (uint32_t)desc->bc);
        const double frac1 =
            hetero_choose_frac(ctx, CFD_OP_ADVECT_SL, key, (double)n, 0.88);
        const double frac2 =
            is_mc ? hetero_choose_frac(ctx, CFD_OP_ADVECT_MC, key, (double)n,
                                       0.88)
                  : 0.0;
        if (frac1 <= 0.0 && (!is_mc || frac2 <= 0.0)) {
            pthread_mutex_unlock(&ctx->lock);
            st = bm_cpu_cfd_advect_f32(desc, (const float *)phi_in.contents,
                                       (const float *)u_b.contents,
                                       (float *)phi_out.contents, params);
            if (st == BM_OK) {
                fill_info(info, 0.0, bi, bo);
            }
            return st;
        }
        cfd_z_split sp1 = plan_hetero_z_split(desc->nx, desc->ny, desc->nz,
                                              desc->channels, frac1);
        cfd_z_split sp2;
        memset(&sp2, 0, sizeof sp2);
        if (is_mc) {
            sp2 = plan_hetero_z_split(desc->nx, desc->ny, desc->nz,
                                      desc->channels, frac2);
        }
        if (is_mc &&
            !ensure_sh(ctx->sync_scratch, ctx->dev, CFD_SC_SH_HAT, p_bytes)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        const uint32_t threads = params ? params->threads : 0u;
        const float *phi_p = (const float *)phi_in.contents;
        const float *u_p = (const float *)u_b.contents;
        float *out_p = (float *)phi_out.contents;

        if (!sp1.can_split && frac1 > 0.0 &&
            (!is_mc || (!sp2.can_split && frac2 > 0.0))) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            if (!is_mc) {
                encode_advect_sl_range(enc, lazy_cache_get(ctx), desc->nx, desc->ny,
                                       desc->nz, desc->channels, dt_over_h,
                                       desc->bc, phi_in, 0u, u_b, 0u, phi_out,
                                       0u, 0u, desc->nz);
            } else {
                id<MTLBuffer> hat = ctx->sync_scratch->_sh[CFD_SC_SH_HAT];
                encode_advect_sl_range(enc, lazy_cache_get(ctx), desc->nx, desc->ny,
                                       desc->nz, desc->channels, dt_over_h,
                                       desc->bc, phi_in, 0u, u_b, 0u, hat, 0u,
                                       0u, desc->nz);
                encode_advect_mc_range(enc, lazy_cache_get(ctx), desc->nx, desc->ny,
                                       desc->nz, desc->channels, dt_over_h,
                                       desc->bc, phi_in, 0u, hat, 0u, u_b, 0u,
                                       phi_out, 0u, 0u, desc->nz);
            }
            [enc endEncoding];
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
            pthread_mutex_unlock(&ctx->lock);
            if (st == BM_OK) {
                fill_info(info, gpu_ns, bi, bo);
            }
            return st;
        }

        // Pass 1: Semi-Lagrangian (into phi_out directly if SL, or shared hat if MC)
        id<MTLBuffer> p1_dst =
            is_mc ? ctx->sync_scratch->_sh[CFD_SC_SH_HAT] : phi_out;
        float *p1_dst_p = (float *)p1_dst.contents;
        {
            const int cal1 =
                want_hetero_cal_wait(ctx, CFD_OP_ADVECT_SL, key) ||
                (info != NULL);
            if (frac1 <= 0.0) {
                st = bm_cpu_cfd_advect_sl_zrange(
                    desc->nx, desc->ny, desc->nz, desc->channels, dt_over_h,
                    desc->bc, phi_p, u_p, p1_dst_p, 0u, desc->nz, threads);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
            } else if (!sp1.can_split) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb != nil ? [cb computeCommandEncoder] : nil;
                if (enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                encode_advect_sl_range(enc, lazy_cache_get(ctx), desc->nx, desc->ny,
                                       desc->nz, desc->channels, dt_over_h,
                                       desc->bc, phi_in, 0u, u_b, 0u, p1_dst,
                                       0u, 0u, desc->nz);
                [enc endEncoding];
                st = commit_and_wait_locked(ctx, cb, 0,
                                            info != NULL ? &gpu_ns : NULL);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
            } else {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb != nil ? [cb computeCommandEncoder] : nil;
                if (enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                encode_advect_sl_range(enc, lazy_cache_get(ctx), desc->nx, desc->ny,
                                       desc->nz, desc->channels, dt_over_h,
                                       desc->bc, phi_in, 0u, u_b, 0u, p1_dst,
                                       0u, sp1.gpu_z0, sp1.gpu_z1);
                [enc endEncoding];
                const uint64_t sig = cal1 ? 0ull : ++ctx->signal;
                if (!cal1) {
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                const uint64_t commit_up =
                    host_sec_ns([NSProcessInfo processInfo].systemUptime);
                const uint64_t t_commit = bm_cpu_now_ns();
                [cb commit];

                const uint64_t t_cpu0 = bm_cpu_now_ns();
                st = bm_cpu_cfd_advect_sl_zrange(
                    desc->nx, desc->ny, desc->nz, desc->channels, dt_over_h,
                    desc->bc, phi_p, u_p, p1_dst_p, sp1.cpu_z0, sp1.cpu_z1,
                    threads);
                const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

                int gpu_early = 0;
                bm_status gst = BM_OK;
                if (cal1) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (info != NULL) {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t gpu_wall = bm_cpu_now_ns() - t_commit;
                if (st == BM_OK && gst == BM_OK) {
                    const double gw = (double)(sp1.gpu_z1 - sp1.gpu_z0) *
                                      (double)desc->nx * desc->ny;
                    const double cw = (double)(sp1.cpu_z1 - sp1.cpu_z0) *
                                      (double)desc->nx * desc->ny;
                    hetero_record(ctx, CFD_OP_ADVECT_SL, key, gw, cw, commit_up,
                                  cb, cpu_dur, gpu_wall, cal1, gpu_early);
                }
                if (gst != BM_OK || st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return gst != BM_OK ? gst : st;
                }
                if (sp1.guard_z > 0u) {
                    st = bm_cpu_cfd_advect_sl_zrange(
                        desc->nx, desc->ny, desc->nz, desc->channels, dt_over_h,
                        desc->bc, phi_p, u_p, p1_dst_p, 0u, sp1.guard_z,
                        threads);
                    if (st == BM_OK) {
                        st = bm_cpu_cfd_advect_sl_zrange(
                            desc->nx, desc->ny, desc->nz, desc->channels,
                            dt_over_h, desc->bc, phi_p, u_p, p1_dst_p,
                            sp1.gpu_z1, sp1.cpu_z0, threads);
                    }
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                }
            }
        }

        // Pass 2 (MacCormack corrector + min/max limiter)
        if (is_mc) {
            const int cal2 =
                want_hetero_cal_wait(ctx, CFD_OP_ADVECT_MC, key) ||
                (info != NULL);
            if (frac2 <= 0.0) {
                st = bm_cpu_cfd_advect_mc_corr_zrange(
                    desc->nx, desc->ny, desc->nz, desc->channels, dt_over_h,
                    desc->bc, phi_p, p1_dst_p, u_p, out_p, 0u, desc->nz,
                    threads);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
            } else if (!sp2.can_split) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb != nil ? [cb computeCommandEncoder] : nil;
                if (enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                encode_advect_mc_range(enc, lazy_cache_get(ctx), desc->nx, desc->ny,
                                       desc->nz, desc->channels, dt_over_h,
                                       desc->bc, phi_in, 0u, p1_dst, 0u, u_b,
                                       0u, phi_out, 0u, 0u, desc->nz);
                [enc endEncoding];
                st = commit_and_wait_locked(ctx, cb, 0,
                                            info != NULL ? &gpu_ns : NULL);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
            } else {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb != nil ? [cb computeCommandEncoder] : nil;
                if (enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                encode_advect_mc_range(enc, lazy_cache_get(ctx), desc->nx, desc->ny,
                                       desc->nz, desc->channels, dt_over_h,
                                       desc->bc, phi_in, 0u, p1_dst, 0u, u_b,
                                       0u, phi_out, 0u, sp2.gpu_z0, sp2.gpu_z1);
                [enc endEncoding];
                const uint64_t sig = cal2 ? 0ull : ++ctx->signal;
                if (!cal2) {
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                const uint64_t commit_up =
                    host_sec_ns([NSProcessInfo processInfo].systemUptime);
                const uint64_t t_commit = bm_cpu_now_ns();
                [cb commit];

                const uint64_t t_cpu0 = bm_cpu_now_ns();
                st = bm_cpu_cfd_advect_mc_corr_zrange(
                    desc->nx, desc->ny, desc->nz, desc->channels, dt_over_h,
                    desc->bc, phi_p, p1_dst_p, u_p, out_p, sp2.cpu_z0,
                    sp2.cpu_z1, threads);
                const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

                int gpu_early = 0;
                bm_status gst = BM_OK;
                if (cal2) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (info != NULL) {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t gpu_wall = bm_cpu_now_ns() - t_commit;
                if (st == BM_OK && gst == BM_OK) {
                    const double gw = (double)(sp2.gpu_z1 - sp2.gpu_z0) *
                                      (double)desc->nx * desc->ny;
                    const double cw = (double)(sp2.cpu_z1 - sp2.cpu_z0) *
                                      (double)desc->nx * desc->ny;
                    hetero_record(ctx, CFD_OP_ADVECT_MC, key, gw, cw, commit_up,
                                  cb, cpu_dur, gpu_wall, cal2, gpu_early);
                }
                if (gst != BM_OK || st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return gst != BM_OK ? gst : st;
                }
                if (sp2.guard_z > 0u) {
                    st = bm_cpu_cfd_advect_mc_corr_zrange(
                        desc->nx, desc->ny, desc->nz, desc->channels, dt_over_h,
                        desc->bc, phi_p, p1_dst_p, u_p, out_p, 0u, sp2.guard_z,
                        threads);
                    if (st == BM_OK) {
                        st = bm_cpu_cfd_advect_mc_corr_zrange(
                            desc->nx, desc->ny, desc->nz, desc->channels,
                            dt_over_h, desc->bc, phi_p, p1_dst_p, u_p, out_p,
                            sp2.gpu_z1, sp2.cpu_z0, threads);
                    }
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        fill_info(info, gpu_ns, bi, bo);
        return BM_OK;
    }
}

bm_status bm_gpu_cfd_poisson_mg_f32(bm_gpu_cfd *ctx,
                                    const bm_cfd_poisson_desc *desc,
                                    void *rhs_ptr, void *p_io_ptr,
                                    const bm_cfd_params *params,
                                    bm_cfd_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cfd_poisson_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cfd_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> rhs_b = (__bridge id<MTLBuffer>)rhs_ptr;
        id<MTLBuffer> p_b = (__bridge id<MTLBuffer>)p_io_ptr;
        const size_t n0 = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t bytes = n0 * sizeof(float);
        if (!check_range(rhs_b, 0u, bytes, 4u) ||
            !check_range(p_b, 0u, bytes, 4u) ||
            bufs_overlap(p_b, 0u, bytes, rhs_b, 0u, bytes)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(rhs_b) || is_private_buf(p_b);
        if ((ctx->mode == BM_CFD_CPU || ctx->mode == BM_CFD_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t bi = (uint64_t)bytes * 2ull;
        const uint64_t bo = (uint64_t)bytes;
        // Tightly coupled V-cycle hierarchy runs as a single command buffer on
        // GPU past L2 CPU cutoff (32^3).
        const bm_cfd_mode eff =
            (ctx->mode == BM_CFD_CPU)
                ? BM_CFD_CPU
                : ((ctx->mode == BM_CFD_AUTO && !any_priv && n0 <= 32768u)
                       ? BM_CFD_CPU
                       : BM_CFD_GPU);

        if (eff == BM_CFD_CPU) {
            st = bm_cpu_cfd_poisson_mg_f32(desc, (const float *)rhs_b.contents,
                                           (float *)p_b.contents, params);
            if (st == BM_OK) {
                fill_info(info, 0.0, bi, bo);
            }
            return st;
        }

        mg_gpu_layout L;
        build_mg_layout(desc->nx, desc->ny, desc->nz, desc->h, &L);
        const uint32_t bot = L.n_levels - 1u;
        pthread_mutex_lock(&ctx->lock);
        if (check_pso_tg(lazy_cache_get(ctx)->mg_rbgs, 1u) != BM_OK ||
            check_pso_tg(lazy_cache_get(ctx)->mg_resid, 1u) != BM_OK ||
            check_pso_tg(lazy_cache_get(ctx)->mg_restrict_27, 1u) != BM_OK ||
            check_pso_tg(lazy_cache_get(ctx)->mg_prolong_add, 1u) != BM_OK ||
            check_pso_tg(lazy_cache_get(ctx)->cfd_zero_f32, 1u) != BM_OK ||
            (L.cells[bot] <= CFD_COARSE_TG_MAX_CELLS &&
             check_pso_tg(lazy_cache_get(ctx)->mg_coarse_rbgs_tg,
                          CFD_COARSE_TG_THREADS) != BM_OK)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_UNSUPPORTED;
        }
        if (L.total_bytes > 0u &&
            !ensure_priv(ctx->sync_scratch, ctx->dev, CFD_SC_PRIV_B,
                         L.total_bytes)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        encode_poisson_mg_core(
            enc, lazy_cache_get(ctx), desc, &L, rhs_b, 0u, p_b, 0u,
            L.total_bytes > 0u ? ctx->sync_scratch->_priv[CFD_SC_PRIV_B] : nil);
        [enc endEncoding];
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK) {
            fill_info(info, gpu_ns, bi, bo);
        }
        return st;
    }
}

bm_status bm_gpu_cfd_divergence_f32(bm_gpu_cfd *ctx,
                                    const bm_cfd_proj_desc *desc, void *u_ptr,
                                    void *div_out_ptr,
                                    const bm_cfd_params *params,
                                    bm_cfd_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cfd_proj_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cfd_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> u_b = (__bridge id<MTLBuffer>)u_ptr;
        id<MTLBuffer> div_out = (__bridge id<MTLBuffer>)div_out_ptr;
        const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t u_bytes = n * 3u * sizeof(float);
        const size_t d_bytes = n * sizeof(float);
        if (!check_range(u_b, 0u, u_bytes, 4u) ||
            !check_range(div_out, 0u, d_bytes, 4u) ||
            bufs_overlap(div_out, 0u, d_bytes, u_b, 0u, u_bytes)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(u_b) || is_private_buf(div_out);
        if ((ctx->mode == BM_CFD_CPU || ctx->mode == BM_CFD_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t bi = (uint64_t)u_bytes;
        const uint64_t bo = (uint64_t)d_bytes;
        const bm_cfd_mode eff =
            resolve_mode(ctx->mode, any_priv, n, 2097153u, 2097153u);

        if (eff == BM_CFD_CPU) {
            st = bm_cpu_cfd_divergence_zrange(
                desc, (const float *)u_b.contents, (float *)div_out.contents,
                0u, desc->nz, params ? params->threads : 0u);
            if (st == BM_OK) {
                fill_info(info, 0.0, bi, bo);
            }
            return st;
        }

        pthread_mutex_lock(&ctx->lock);
        if (check_pso_tg(lazy_cache_get(ctx)->cfd_divergence, 1u) != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_UNSUPPORTED;
        }
        const uint64_t key =
            shape_key_3d(desc->nx, desc->ny, desc->nz, (uint32_t)desc->bc);
        cfd_z_split sp;
        memset(&sp, 0, sizeof sp);
        if (eff == BM_CFD_HETERO) {
            const double frac =
                hetero_choose_frac(ctx, CFD_OP_DIV, key, (double)n, 0.55);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                st = bm_cpu_cfd_divergence_zrange(
                    desc, (const float *)u_b.contents,
                    (float *)div_out.contents, 0u, desc->nz,
                    params ? params->threads : 0u);
                if (st == BM_OK) {
                    fill_info(info, 0.0, bi, bo);
                }
                return st;
            }
            sp = plan_hetero_z_split(desc->nx, desc->ny, desc->nz, 1u, frac);
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        const uint32_t gz0 = sp.can_split ? sp.gpu_z0 : 0u;
        const uint32_t gz1 = sp.can_split ? sp.gpu_z1 : desc->nz;
        encode_div_range(enc, lazy_cache_get(ctx), desc, u_b, 0u, div_out, 0u, gz0, gz1);
        [enc endEncoding];

        double gpu_ns = 0.0;
        if (!sp.can_split) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
            pthread_mutex_unlock(&ctx->lock);
            if (st == BM_OK) {
                fill_info(info, gpu_ns, bi, bo);
            }
            return st;
        }

        const int cal_wait =
            want_hetero_cal_wait(ctx, CFD_OP_DIV, key) || (info != NULL);
        const uint64_t sig = cal_wait ? 0ull : ++ctx->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        const uint64_t commit_up =
            host_sec_ns([NSProcessInfo processInfo].systemUptime);
        const uint64_t t_commit = bm_cpu_now_ns();
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        st = bm_cpu_cfd_divergence_zrange(
            desc, (const float *)u_b.contents, (float *)div_out.contents,
            sp.cpu_z0, sp.cpu_z1, params ? params->threads : 0u);
        const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

        int gpu_early = 0;
        bm_status gst = BM_OK;
        if (cal_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            } else if (info != NULL) {
                CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            gst = wait_event_spin(ctx, sig);
            if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gst = BM_ERR_GPU;
            }
        }
        const uint64_t gpu_wall = bm_cpu_now_ns() - t_commit;
        if (st == BM_OK && gst == BM_OK) {
            const double gw = (double)(gz1 - gz0) * (double)desc->nx * desc->ny;
            const double cw =
                (double)(sp.cpu_z1 - sp.cpu_z0) * (double)desc->nx * desc->ny;
            hetero_record(ctx, CFD_OP_DIV, key, gw, cw, commit_up, cb, cpu_dur,
                          gpu_wall, cal_wait, gpu_early);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (gst != BM_OK) {
            return gst;
        }
        if (st == BM_OK) {
            fill_info(info, gpu_ns, bi, bo);
        }
        return st;
    }
}

bm_status bm_gpu_cfd_project_f32(bm_gpu_cfd *ctx, const bm_cfd_proj_desc *desc,
                                 void *u_in_ptr, void *p_ptr, void *u_out_ptr,
                                 const bm_cfd_params *params,
                                 bm_cfd_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cfd_proj_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cfd_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> u_in = (__bridge id<MTLBuffer>)u_in_ptr;
        id<MTLBuffer> p_b = (__bridge id<MTLBuffer>)p_ptr;
        id<MTLBuffer> u_out = (__bridge id<MTLBuffer>)u_out_ptr;
        const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t u_bytes = n * 3u * sizeof(float);
        const size_t p_bytes = n * sizeof(float);
        if (!check_range(u_in, 0u, u_bytes, 4u) ||
            !check_range(p_b, 0u, p_bytes, 4u) ||
            !check_range(u_out, 0u, u_bytes, 4u) ||
            bufs_partial_overlap(u_out, 0u, u_bytes, u_in, 0u, u_bytes) ||
            bufs_overlap(u_out, 0u, u_bytes, p_b, 0u, p_bytes)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(u_in) || is_private_buf(p_b) ||
                             is_private_buf(u_out);
        if ((ctx->mode == BM_CFD_CPU || ctx->mode == BM_CFD_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t bi = (uint64_t)u_bytes + p_bytes;
        const uint64_t bo = (uint64_t)u_bytes;
        const bm_cfd_mode eff =
            resolve_mode(ctx->mode, any_priv, n, 2097153u, 2097153u);

        if (eff == BM_CFD_CPU) {
            st = bm_cpu_cfd_project_zrange(
                desc, (const float *)u_in.contents, (const float *)p_b.contents,
                (float *)u_out.contents, 0u, desc->nz,
                params ? params->threads : 0u);
            if (st == BM_OK) {
                fill_info(info, 0.0, bi, bo);
            }
            return st;
        }

        pthread_mutex_lock(&ctx->lock);
        if (check_pso_tg(lazy_cache_get(ctx)->cfd_project, 1u) != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_UNSUPPORTED;
        }
        const uint64_t key =
            shape_key_3d(desc->nx, desc->ny, desc->nz, (uint32_t)desc->bc);
        cfd_z_split sp;
        memset(&sp, 0, sizeof sp);
        if (eff == BM_CFD_HETERO) {
            const double frac =
                hetero_choose_frac(ctx, CFD_OP_PROJ, key, (double)n, 0.55);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                st = bm_cpu_cfd_project_zrange(
                    desc, (const float *)u_in.contents,
                    (const float *)p_b.contents, (float *)u_out.contents, 0u,
                    desc->nz, params ? params->threads : 0u);
                if (st == BM_OK) {
                    fill_info(info, 0.0, bi, bo);
                }
                return st;
            }
            sp = plan_hetero_z_split(desc->nx, desc->ny, desc->nz, 3u, frac);
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        const uint32_t gz0 = sp.can_split ? sp.gpu_z0 : 0u;
        const uint32_t gz1 = sp.can_split ? sp.gpu_z1 : desc->nz;
        encode_project_range(enc, lazy_cache_get(ctx), desc, u_in, 0u, p_b, 0u, u_out,
                             0u, gz0, gz1);
        [enc endEncoding];

        double gpu_ns = 0.0;
        if (!sp.can_split) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
            pthread_mutex_unlock(&ctx->lock);
            if (st == BM_OK) {
                fill_info(info, gpu_ns, bi, bo);
            }
            return st;
        }

        const int cal_wait =
            want_hetero_cal_wait(ctx, CFD_OP_PROJ, key) || (info != NULL);
        const uint64_t sig = cal_wait ? 0ull : ++ctx->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        const uint64_t commit_up =
            host_sec_ns([NSProcessInfo processInfo].systemUptime);
        const uint64_t t_commit = bm_cpu_now_ns();
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        st = bm_cpu_cfd_project_zrange(
            desc, (const float *)u_in.contents, (const float *)p_b.contents,
            (float *)u_out.contents, sp.cpu_z0, sp.cpu_z1,
            params ? params->threads : 0u);
        const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

        int gpu_early = 0;
        bm_status gst = BM_OK;
        if (cal_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            } else if (info != NULL) {
                CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            gst = wait_event_spin(ctx, sig);
            if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gst = BM_ERR_GPU;
            }
        }
        const uint64_t gpu_wall = bm_cpu_now_ns() - t_commit;
        if (st == BM_OK && gst == BM_OK) {
            const double gw = (double)(gz1 - gz0) * (double)desc->nx * desc->ny;
            const double cw =
                (double)(sp.cpu_z1 - sp.cpu_z0) * (double)desc->nx * desc->ny;
            hetero_record(ctx, CFD_OP_PROJ, key, gw, cw, commit_up, cb, cpu_dur,
                          gpu_wall, cal_wait, gpu_early);
        }
        pthread_mutex_unlock(&ctx->lock);

        if (st == BM_OK && gst == BM_OK && sp.guard_z > 0u) {
            st = bm_cpu_cfd_project_zrange(
                desc, (const float *)u_in.contents, (const float *)p_b.contents,
                (float *)u_out.contents, 0u, sp.guard_z,
                params ? params->threads : 0u);
            if (st == BM_OK) {
                st = bm_cpu_cfd_project_zrange(
                    desc, (const float *)u_in.contents,
                    (const float *)p_b.contents, (float *)u_out.contents,
                    sp.gpu_z1, sp.cpu_z0, params ? params->threads : 0u);
            }
        }
        if (gst != BM_OK) {
            return gst;
        }
        if (st == BM_OK) {
            fill_info(info, gpu_ns, bi, bo);
        }
        return st;
    }
}

bm_status bm_gpu_cfd_ns_step_f32(bm_gpu_cfd *ctx, const bm_cfd_ns_desc *desc,
                                 void *u_in_ptr, void *u_out_ptr,
                                 void *p_io_ptr, const bm_cfd_params *params,
                                 bm_cfd_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cfd_ns_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_cfd_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> u_in = (__bridge id<MTLBuffer>)u_in_ptr;
        id<MTLBuffer> u_out = (__bridge id<MTLBuffer>)u_out_ptr;
        id<MTLBuffer> p_io = (__bridge id<MTLBuffer>)p_io_ptr;
        const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t u_bytes = n * 3u * sizeof(float);
        const size_t p_bytes = n * sizeof(float);
        if (!check_range(u_in, 0u, u_bytes, 4u) ||
            !check_range(u_out, 0u, u_bytes, 4u) ||
            !check_range(p_io, 0u, p_bytes, 4u) ||
            bufs_partial_overlap(u_out, 0u, u_bytes, u_in, 0u, u_bytes) ||
            bufs_overlap(p_io, 0u, p_bytes, u_in, 0u, u_bytes) ||
            bufs_overlap(p_io, 0u, p_bytes, u_out, 0u, u_bytes)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(u_in) || is_private_buf(u_out) ||
                             is_private_buf(p_io);
        if ((ctx->mode == BM_CFD_CPU || ctx->mode == BM_CFD_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t bi = (uint64_t)u_bytes + (desc->warm_start ? p_bytes : 0u);
        const uint64_t bo = (uint64_t)u_bytes + p_bytes;
        const bm_cfd_mode eff =
            (ctx->mode == BM_CFD_CPU)
                ? BM_CFD_CPU
                : ((ctx->mode == BM_CFD_AUTO && !any_priv && n <= 32768u)
                       ? BM_CFD_CPU
                       : BM_CFD_GPU);

        if (eff == BM_CFD_CPU) {
            st = bm_cpu_cfd_ns_step_f32(desc, (const float *)u_in.contents,
                                        (float *)u_out.contents,
                                        (float *)p_io.contents, params);
            if (st == BM_OK) {
                fill_info(info, 0.0, bi, bo);
            }
            return st;
        }

        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_ns_step_with_scratch(lazy_cache_get(ctx), ctx->dev, cb,
                                         ctx->sync_scratch, desc, u_in, 0u,
                                         u_out, 0u, p_io, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK) {
            fill_info(info, gpu_ns, bi, bo);
        }
        return st;
    }
}
