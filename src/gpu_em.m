// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/em.h>
#include <baremetal/timing.h>

// Shared hidden layout & precompute types from src/cpu_em.c.
typedef struct bm_em_cpml_layout {
    size_t x_off_floats;
    size_t y_off_floats;
    size_t z_off_floats;
    size_t x_comp_floats;
    size_t y_comp_floats;
    size_t z_comp_floats;
    size_t total_bytes;
} bm_em_cpml_layout;

typedef struct bm_em_ade_coeffs {
    float ca_ade;
    float cb_ade;
    float dt_half;
    uint32_t n_poles;
    uint32_t total_planes;
    uint32_t is_lorentz[BM_EM_ADE_MAX_POLES];
    uint32_t plane_off[BM_EM_ADE_MAX_POLES];
    float kp[BM_EM_ADE_MAX_POLES];
    float gp[BM_EM_ADE_MAX_POLES];
    float bp[BM_EM_ADE_MAX_POLES];
} bm_em_ade_coeffs;

__attribute__((visibility("hidden"))) int
bm_em_cpml_compute_layout(const bm_em_cpml_desc *desc, bm_em_cpml_layout *L);

__attribute__((visibility("hidden"))) void
bm_em_ade_precompute(const bm_em_ade_desc *desc, bm_em_ade_coeffs *C);

__attribute__((visibility("hidden"))) void
bm_cpu_em_h_step_zrange(const bm_em_fdtd_desc *desc, const float *e, float *h,
                        const float *mat_h, uint32_t z_start, uint32_t z_end,
                        uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_em_e_step_zrange(const bm_em_fdtd_desc *desc, float *e, const float *h,
                        const float *mat_e, const float *j_src,
                        uint32_t z_start, uint32_t z_end, uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_em_cpml_h_step_zrange(const bm_em_cpml_desc *desc, const float *e,
                             float *h, const float *mat_h, float *psi,
                             const float *coeffs, uint32_t z_start,
                             uint32_t z_end, uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_em_cpml_e_step_zrange(const bm_em_cpml_desc *desc, float *e,
                             const float *h, const float *mat_e,
                             const float *j_src, float *psi,
                             const float *coeffs, uint32_t z_start,
                             uint32_t z_end, uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_em_ade_e_step_zrange(const bm_em_ade_desc *desc, float *e,
                            const float *h, const float *mat_e,
                            const float *j_src, float *ade_state,
                            const uint8_t *disp_mask, uint32_t z_start,
                            uint32_t z_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_em_dft_accum_frange(const bm_em_dft_desc *desc, const float *e,
                           const float *h, const float *freqs, float *dft_re_io,
                           float *dft_im_io, uint32_t f_start, uint32_t f_end,
                           uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_em_poynting_frange(const bm_em_poynting_desc *desc, const float *dft_re,
                          const float *dft_im, float *s_out, float *flux_out,
                          uint32_t f_start, uint32_t f_end, uint32_t f_out_base,
                          uint32_t threads);

#define EM_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define EM_HETERO_CAL_CALLS 4u
#define EM_HETERO_RATE_WEIGHT 0.5
#define EM_HETERO_SNAP_RATIO 1.35
#define EM_HETERO_OH_CAP_NS 2000000ull
#define EM_HETERO_HYSTERESIS 0.015
#define EM_HETERO_MIN_FRAC 0.20
#define EM_HETERO_MAX_FRAC 0.98
#define EM_MAX_SCRATCH_BYTES ((size_t)4u << 30)
// AUTO mode keeps small shapes on the NEON CPU: below these cell-step (or
// monitor-point-step) counts one synchronous Metal command buffer plus its wait
// costs more than the CPU step itself. The five steps differ by up to 6x in CPU
// cost per unit, so each carries its own crossover.
#define EM_AUTO_CUT_FDTD 65536ull
#define EM_AUTO_CUT_CPML 8192ull
#define EM_AUTO_CUT_ADE 16384ull
#define EM_AUTO_CUT_DFT 16384ull
#define EM_AUTO_CUT_POYNTING 4096ull
#define EM_Z_CHUNK 8u
#define EM_POYNTING_TG 256u
#define EM_POYNTING_MAX_NTG 256u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_em_mode m)
{
    return m >= BM_EM_AUTO && m <= BM_EM_HETERO;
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

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (a != 0ull) {
        uint64_t t = b % a;
        b = a;
        a = t;
    }
    return b == 0ull ? 1ull : b;
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) {
        return 1ull;
    }
    uint64_t g = gcd_u64(a, b);
    uint64_t q = a / g;
    if (b > UINT64_MAX / q) {
        return UINT64_MAX;
    }
    return q * b;
}

static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    return 128ull / gcd_u64(stride_bytes & 127ull, 128ull);
}

static inline uint64_t shape_key_5(uint32_t a, uint32_t b, uint32_t c,
                                   uint32_t d, uint32_t e)
{
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)c * 0x94D049BB133111EBull;
    h ^= (uint64_t)d * 0x517CC1B727220A95ull;
    h ^= (uint64_t)e * 0x2545F4914F6CDD1Dull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

// ---------------------------------------------------------------------------
// Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_yee_params {
    uint32_t nx, ny, nz;
    uint32_t z_start, z_end;
    uint32_t bc;         // 0=PEC, 1=PERIODIC
    uint32_t mat_mode;   // 0=UNIFORM, 1=ISOTROPIC, 2=ANISOTROPIC
    uint32_t src_flags;  // bit 0: has_j, bit 1: hard_j
    float inv_dx, inv_dy, inv_dz;
    float a_def, b_def;
    uint32_t pad0;
} gpu_yee_params;

typedef struct gpu_cpml_params {
    uint32_t nx, ny, nz;
    uint32_t z_start, z_end;
    uint32_t pml_x, pml_y, pml_z;
    uint32_t mat_mode;
    uint32_t src_flags;
    float inv_dx, inv_dy, inv_dz;
    float a_def, b_def;
    uint32_t pad0;
    uint64_t x_off_f, y_off_f, z_off_f;
    uint64_t x_comp_f, y_comp_f, z_comp_f;
} gpu_cpml_params;

typedef struct gpu_ade_params {
    uint32_t nx, ny, nz;
    uint32_t z_start, z_end;
    uint32_t bc;
    uint32_t mat_mode;
    uint32_t src_flags;  // bit 0: has_j, bit 1: hard_j, bit 2: has_mask
    uint32_t x0, x1, y0, y1, z0, z1;
    uint32_t n_poles;
    uint32_t pad0;
    float inv_dx, inv_dy, inv_dz;
    float a_def, b_def;
    float ca_ade, cb_ade, dt_half;
    uint32_t is_lorentz[BM_EM_ADE_MAX_POLES];
    uint32_t plane_off[BM_EM_ADE_MAX_POLES];
    float kp[BM_EM_ADE_MAX_POLES];
    float gp[BM_EM_ADE_MAX_POLES];
    float bp[BM_EM_ADE_MAX_POLES];
} gpu_ade_params;

typedef struct gpu_dft_params {
    uint32_t nx, ny, nz;
    uint32_t normal_axis;
    uint32_t slice_idx;
    uint32_t u0, v0;
    uint32_t width, height;
    uint32_t n_freqs;
    uint32_t f_start, f_end;
    uint32_t step_start, n_steps;
    uint32_t zero_init;
    float dt;
    float h_time_shift;
    uint32_t pad0;
} gpu_dft_params;

typedef struct gpu_poynting_params {
    uint32_t width, height;
    uint32_t n_freqs;
    uint32_t f_start, f_end;
    uint32_t normal_axis;
    uint32_t n_tg_per_f;
    float scale; // normal_sign * cell_area
} gpu_poynting_params;

// ---------------------------------------------------------------------------
// Runtime-Compiled MSL Source (MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *em_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct YeeP {\n"
        "    uint nx, ny, nz;\n"
        "    uint z_start, z_end;\n"
        "    uint bc, mat_mode, src_flags;\n"
        "    float inv_dx, inv_dy, inv_dz;\n"
        "    float a_def, b_def;\n"
        "    uint pad0;\n"
        "};\n"
        "\n"
        "struct CpmlP {\n"
        "    uint nx, ny, nz;\n"
        "    uint z_start, z_end;\n"
        "    uint pml_x, pml_y, pml_z;\n"
        "    uint mat_mode, src_flags;\n"
        "    float inv_dx, inv_dy, inv_dz;\n"
        "    float a_def, b_def;\n"
        "    uint pad0;\n"
        "    ulong x_off_f, y_off_f, z_off_f;\n"
        "    ulong x_comp_f, y_comp_f, z_comp_f;\n"
        "};\n"
        "\n"
        "struct AdeP {\n"
        "    uint nx, ny, nz;\n"
        "    uint z_start, z_end;\n"
        "    uint bc, mat_mode, src_flags;\n"
        "    uint x0, x1, y0, y1, z0, z1;\n"
        "    uint n_poles, pad0;\n"
        "    float inv_dx, inv_dy, inv_dz;\n"
        "    float a_def, b_def;\n"
        "    float ca_ade, cb_ade, dt_half;\n"
        "    uint is_lorentz[8];\n"
        "    uint plane_off[8];\n"
        "    float kp[8];\n"
        "    float gp[8];\n"
        "    float bp[8];\n"
        "};\n"
        "\n"
        "struct DftP {\n"
        "    uint nx, ny, nz;\n"
        "    uint normal_axis, slice_idx;\n"
        "    uint u0, v0, width, height;\n"
        "    uint n_freqs, f_start, f_end;\n"
        "    uint step_start, n_steps, zero_init;\n"
        "    float dt, h_time_shift;\n"
        "    uint pad0;\n"
        "};\n"
        "\n"
        "struct PoyntingP {\n"
        "    uint width, height, n_freqs;\n"
        "    uint f_start, f_end;\n"
        "    uint normal_axis, n_tg_per_f;\n"
        "    float scale;\n"
        "};\n"
        "\n"
        "static inline void load_mat(uint mm, device const float *mat, ulong n,\n"
        "                            ulong idx, float ad, float bd,\n"
        "                            thread float &ax, thread float &ay, thread float &az,\n"
        "                            thread float &bx, thread float &by, thread float &bz) {\n"
        "    if (mm == 0u) {\n"
        "        ax = ay = az = ad;\n"
        "        bx = by = bz = bd;\n"
        "    } else if (mm == 1u) {\n"
        "        float a = mat[idx], b = mat[n + idx];\n"
        "        ax = ay = az = a;\n"
        "        bx = by = bz = b;\n"
        "    } else {\n"
        "        ax = mat[idx]; ay = mat[n + idx]; az = mat[2ul * n + idx];\n"
        "        bx = mat[3ul * n + idx]; by = mat[4ul * n + idx]; bz = mat[5ul * n + idx];\n"
        "    }\n"
        "}\n"
        "\n"
        "// 2.5D Z-streaming Yee H update: TG = (32, 4, 1), Z chunk = 8.\n"
        "// All 32 SIMD threads execute simd_shuffle_down unconditionally.\n"
        "kernel void yee_h_step(\n"
        "    device const float *e_b [[buffer(0)]],\n"
        "    device float *h_b [[buffer(1)]],\n"
        "    device const float *mat_h [[buffer(2)]],\n"
        "    constant YeeP &P [[buffer(3)]],\n"
        "    uint3 tgp [[threadgroup_position_in_grid]],\n"
        "    uint3 lid [[thread_position_in_threadgroup]]) {\n"
        "    const uint x = tgp.x * 32u + lid.x;\n"
        "    const uint y = tgp.y * 4u + lid.y;\n"
        "    const uint z0 = P.z_start + tgp.z * 8u;\n"
        "    const uint z1 = min(z0 + 8u, P.z_end);\n"
        "    const bool xy_ok = (x < P.nx && y < P.ny);\n"
        "    const bool periodic = (P.bc == 1u);\n"
        "    const ulong plane = ulong(P.nx) * ulong(P.ny);\n"
        "    const ulong n = plane * ulong(P.nz);\n"
        "    const bool has_xp = xy_ok && ((x + 1u < P.nx) || periodic);\n"
        "    const bool has_yp = xy_ok && ((y + 1u < P.ny) || periodic);\n"
        "    const uint xp = (x + 1u < P.nx) ? (x + 1u) : 0u;\n"
        "    const uint yp = (y + 1u < P.ny) ? (y + 1u) : 0u;\n"
        "    const ulong xy_off = ulong(y) * ulong(P.nx) + ulong(x);\n"
        "    const ulong yp_xy_off = ulong(yp) * ulong(P.nx) + ulong(x);\n"
        "    const ulong xp_xy_off = ulong(y) * ulong(P.nx) + ulong(xp);\n"
        "\n"
        "    float ex_cur = 0.0f, ey_cur = 0.0f;\n"
        "    if (xy_ok && z0 < z1) {\n"
        "        ulong idx0 = ulong(z0) * plane + xy_off;\n"
        "        ex_cur = e_b[idx0];\n"
        "        ey_cur = e_b[n + idx0];\n"
        "    }\n"
        "    for (uint z = z0; z < z1; z++) {\n"
        "        const ulong z_off = ulong(z) * plane;\n"
        "        const ulong idx = z_off + xy_off;\n"
        "        const bool has_zp = xy_ok && ((z + 1u < P.nz) || periodic);\n"
        "        const uint zp = (z + 1u < P.nz) ? (z + 1u) : 0u;\n"
        "        const ulong zp_idx = ulong(zp) * plane + xy_off;\n"
        "\n"
        "        float ez0 = xy_ok ? e_b[2ul * n + idx] : 0.0f;\n"
        "        // Uniform unconditional SIMD shuffle across all 32 SIMD threads\n"
        "        float sh_ey = simd_shuffle_down(ey_cur, 1u);\n"
        "        float sh_ez = simd_shuffle_down(ez0, 1u);\n"
        "\n"
        "        if (xy_ok) {\n"
        "            float ex_zp = has_zp ? e_b[zp_idx] : 0.0f;\n"
        "            float ey_zp = has_zp ? e_b[n + zp_idx] : 0.0f;\n"
        "            float ex_yp = has_yp ? e_b[z_off + yp_xy_off] : 0.0f;\n"
        "            float ez_yp = has_yp ? e_b[2ul * n + z_off + yp_xy_off] : 0.0f;\n"
        "            float ey_xp, ez_xp;\n"
        "            if (lid.x < 31u && x + 1u < P.nx) {\n"
        "                ey_xp = sh_ey;\n"
        "                ez_xp = sh_ez;\n"
        "            } else {\n"
        "                ey_xp = has_xp ? e_b[n + z_off + xp_xy_off] : 0.0f;\n"
        "                ez_xp = has_xp ? e_b[2ul * n + z_off + xp_xy_off] : 0.0f;\n"
        "            }\n"
        "\n"
        "            float curl_x = fma(ez_yp - ez0, P.inv_dy, -(ey_zp - ey_cur) * P.inv_dz);\n"
        "            float curl_y = fma(ex_zp - ex_cur, P.inv_dz, -(ez_xp - ez0) * P.inv_dx);\n"
        "            float curl_z = fma(ey_xp - ey_cur, P.inv_dx, -(ex_yp - ex_cur) * P.inv_dy);\n"
        "\n"
        "            float dax, day, daz, dbx, dby, dbz;\n"
        "            load_mat(P.mat_mode, mat_h, n, idx, P.a_def, P.b_def,\n"
        "                     dax, day, daz, dbx, dby, dbz);\n"
        "            h_b[idx]           = fma(dax, h_b[idx],           -dbx * curl_x);\n"
        "            h_b[n + idx]       = fma(day, h_b[n + idx],       -dby * curl_y);\n"
        "            h_b[2ul * n + idx] = fma(daz, h_b[2ul * n + idx], -dbz * curl_z);\n"
        "\n"
        "            ex_cur = ex_zp;\n"
        "            ey_cur = ey_zp;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 2.5D Z-streaming Yee E update: TG = (32, 4, 1), Z chunk = 8.\n"
        "kernel void yee_e_step(\n"
        "    device float *e_b [[buffer(0)]],\n"
        "    device const float *h_b [[buffer(1)]],\n"
        "    device const float *mat_e [[buffer(2)]],\n"
        "    device const float *j_b [[buffer(3)]],\n"
        "    constant YeeP &P [[buffer(4)]],\n"
        "    uint3 tgp [[threadgroup_position_in_grid]],\n"
        "    uint3 lid [[thread_position_in_threadgroup]]) {\n"
        "    const uint x = tgp.x * 32u + lid.x;\n"
        "    const uint y = tgp.y * 4u + lid.y;\n"
        "    const uint z0 = P.z_start + tgp.z * 8u;\n"
        "    const uint z1 = min(z0 + 8u, P.z_end);\n"
        "    const bool xy_ok = (x < P.nx && y < P.ny);\n"
        "    const bool periodic = (P.bc == 1u);\n"
        "    const bool has_j = ((P.src_flags & 1u) != 0u);\n"
        "    const bool hard_j = ((P.src_flags & 2u) != 0u);\n"
        "    const ulong plane = ulong(P.nx) * ulong(P.ny);\n"
        "    const ulong n = plane * ulong(P.nz);\n"
        "    const uint xm = (x > 0u) ? (x - 1u) : (P.nx - 1u);\n"
        "    const uint ym = (y > 0u) ? (y - 1u) : (P.ny - 1u);\n"
        "    const ulong xy_off = ulong(y) * ulong(P.nx) + ulong(x);\n"
        "    const ulong ym_xy_off = ulong(ym) * ulong(P.nx) + ulong(x);\n"
        "    const ulong xm_xy_off = ulong(y) * ulong(P.nx) + ulong(xm);\n"
        "\n"
        "    float hx_zm = 0.0f, hy_zm = 0.0f;\n"
        "    if (xy_ok && z0 < z1) {\n"
        "        const bool has_zm0 = (z0 > 0u) || periodic;\n"
        "        if (has_zm0) {\n"
        "            const uint zm0 = (z0 > 0u) ? (z0 - 1u) : (P.nz - 1u);\n"
        "            ulong zmi = ulong(zm0) * plane + xy_off;\n"
        "            hx_zm = h_b[zmi];\n"
        "            hy_zm = h_b[n + zmi];\n"
        "        }\n"
        "    }\n"
        "    for (uint z = z0; z < z1; z++) {\n"
        "        const ulong z_off = ulong(z) * plane;\n"
        "        const ulong idx = z_off + xy_off;\n"
        "        float hx0 = xy_ok ? h_b[idx] : 0.0f;\n"
        "        float hy0 = xy_ok ? h_b[n + idx] : 0.0f;\n"
        "        float hz0 = xy_ok ? h_b[2ul * n + idx] : 0.0f;\n"
        "        float sh_hy = simd_shuffle_up(hy0, 1u);\n"
        "        float sh_hz = simd_shuffle_up(hz0, 1u);\n"
        "\n"
        "        if (xy_ok) {\n"
        "            float hx_ym = (y > 0u || periodic) ? h_b[z_off + ym_xy_off] : 0.0f;\n"
        "            float hz_ym = (y > 0u || periodic) ? h_b[2ul * n + z_off + ym_xy_off] : 0.0f;\n"
        "            float hy_xm, hz_xm;\n"
        "            if (lid.x > 0u && x > 0u) {\n"
        "                hy_xm = sh_hy;\n"
        "                hz_xm = sh_hz;\n"
        "            } else if (x > 0u || periodic) {\n"
        "                hy_xm = h_b[n + z_off + xm_xy_off];\n"
        "                hz_xm = h_b[2ul * n + z_off + xm_xy_off];\n"
        "            } else {\n"
        "                hy_xm = 0.0f; hz_xm = 0.0f;\n"
        "            }\n"
        "            float cax, cay, caz, cbx, cby, cbz;\n"
        "            load_mat(P.mat_mode, mat_e, n, idx, P.a_def, P.b_def,\n"
        "                     cax, cay, caz, cbx, cby, cbz);\n"
        "            float jx = has_j ? j_b[idx] : 0.0f;\n"
        "            float jy = has_j ? j_b[n + idx] : 0.0f;\n"
        "            float jz = has_j ? j_b[2ul * n + idx] : 0.0f;\n"
        "\n"
        "            if (!periodic && (y == 0u || z == 0u)) {\n"
        "                e_b[idx] = 0.0f;\n"
        "            } else if (hard_j && jx != 0.0f) {\n"
        "                e_b[idx] = jx;\n"
        "            } else {\n"
        "                float cx = fma(hz0 - hz_ym, P.inv_dy, -(hy0 - hy_zm) * P.inv_dz)\n"
        "                         - (hard_j ? 0.0f : jx);\n"
        "                e_b[idx] = fma(cax, e_b[idx], cbx * cx);\n"
        "            }\n"
        "            if (!periodic && (x == 0u || z == 0u)) {\n"
        "                e_b[n + idx] = 0.0f;\n"
        "            } else if (hard_j && jy != 0.0f) {\n"
        "                e_b[n + idx] = jy;\n"
        "            } else {\n"
        "                float cy = fma(hx0 - hx_zm, P.inv_dz, -(hz0 - hz_xm) * P.inv_dx)\n"
        "                         - (hard_j ? 0.0f : jy);\n"
        "                e_b[n + idx] = fma(cay, e_b[n + idx], cby * cy);\n"
        "            }\n"
        "            if (!periodic && (x == 0u || y == 0u)) {\n"
        "                e_b[2ul * n + idx] = 0.0f;\n"
        "            } else if (hard_j && jz != 0.0f) {\n"
        "                e_b[2ul * n + idx] = jz;\n"
        "            } else {\n"
        "                float cz = fma(hy0 - hy_xm, P.inv_dx, -(hx0 - hx_ym) * P.inv_dy)\n"
        "                         - (hard_j ? 0.0f : jz);\n"
        "                e_b[2ul * n + idx] = fma(caz, e_b[2ul * n + idx], cbz * cz);\n"
        "            }\n"
        "            hx_zm = hx0;\n"
        "            hy_zm = hy0;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused 6-face Uniaxial CPML H update (face-compact psi, TG = 32x4, Z chunk = 8).\n"
        "kernel void cpml_h_step(\n"
        "    device const float *e_b [[buffer(0)]],\n"
        "    device float *h_b [[buffer(1)]],\n"
        "    device const float *mat_h [[buffer(2)]],\n"
        "    device float *psi [[buffer(3)]],\n"
        "    device const float *cf [[buffer(4)]],\n"
        "    constant CpmlP &P [[buffer(5)]],\n"
        "    uint3 tgp [[threadgroup_position_in_grid]],\n"
        "    uint3 lid [[thread_position_in_threadgroup]]) {\n"
        "    const uint x = tgp.x * 32u + lid.x;\n"
        "    const uint y = tgp.y * 4u + lid.y;\n"
        "    const uint z0 = P.z_start + tgp.z * 8u;\n"
        "    const uint z1 = min(z0 + 8u, P.z_end);\n"
        "    const bool xy_ok = (x < P.nx && y < P.ny);\n"
        "    const ulong plane = ulong(P.nx) * ulong(P.ny);\n"
        "    const ulong n = plane * ulong(P.nz);\n"
        "    const uint lx = P.pml_x, ly = P.pml_y, lz = P.pml_z;\n"
        "    const bool in_px = xy_ok && (lx > 0u) && (x < lx || x >= P.nx - lx);\n"
        "    const bool in_py = xy_ok && (ly > 0u) && (y < ly || y >= P.ny - ly);\n"
        "    const uint ix = in_px ? ((x < lx) ? x : (lx + x - (P.nx - lx))) : 0u;\n"
        "    const uint iy = in_py ? ((y < ly) ? y : (ly + y - (P.ny - ly))) : 0u;\n"
        "    const ulong cy_base = ulong(12u * lx);\n"
        "    const ulong cz_base = cy_base + ulong(12u * ly);\n"
        "    const ulong xy_off = ulong(y) * ulong(P.nx) + ulong(x);\n"
        "    const ulong yp_xy_off = ulong(y + 1u) * ulong(P.nx) + ulong(x);\n"
        "\n"
        "    float ex_cur = 0.0f, ey_cur = 0.0f;\n"
        "    if (xy_ok && z0 < z1) {\n"
        "        ulong idx0 = ulong(z0) * plane + xy_off;\n"
        "        ex_cur = e_b[idx0];\n"
        "        ey_cur = e_b[n + idx0];\n"
        "    }\n"
        "    for (uint z = z0; z < z1; z++) {\n"
        "        const ulong z_off = ulong(z) * plane;\n"
        "        const ulong idx = z_off + xy_off;\n"
        "        float ez0 = xy_ok ? e_b[2ul * n + idx] : 0.0f;\n"
        "        float sh_ey = simd_shuffle_down(ey_cur, 1u);\n"
        "        float sh_ez = simd_shuffle_down(ez0, 1u);\n"
        "\n"
        "        if (xy_ok) {\n"
        "            const bool has_yp = (y + 1u < P.ny);\n"
        "            const bool has_zp = (z + 1u < P.nz);\n"
        "            float ex_zp = has_zp ? e_b[ulong(z + 1u) * plane + xy_off] : 0.0f;\n"
        "            float ey_zp = has_zp ? e_b[n + ulong(z + 1u) * plane + xy_off] : 0.0f;\n"
        "            float ex_yp = has_yp ? e_b[z_off + yp_xy_off] : 0.0f;\n"
        "            float ez_yp = has_yp ? e_b[2ul * n + z_off + yp_xy_off] : 0.0f;\n"
        "            float ey_xp, ez_xp;\n"
        "            if (lid.x < 31u && x + 1u < P.nx) {\n"
        "                ey_xp = sh_ey;\n"
        "                ez_xp = sh_ez;\n"
        "            } else if (x + 1u < P.nx) {\n"
        "                ey_xp = e_b[n + idx + 1ul];\n"
        "                ez_xp = e_b[2ul * n + idx + 1ul];\n"
        "            } else {\n"
        "                ey_xp = 0.0f; ez_xp = 0.0f;\n"
        "            }\n"
        "\n"
        "            float dey_dx = (ey_xp - ey_cur) * P.inv_dx;\n"
        "            float dez_dx = (ez_xp - ez0) * P.inv_dx;\n"
        "            float dex_dy = (ex_yp - ex_cur) * P.inv_dy;\n"
        "            float dez_dy = (ez_yp - ez0) * P.inv_dy;\n"
        "            float dex_dz = (ex_zp - ex_cur) * P.inv_dz;\n"
        "            float dey_dz = (ey_zp - ey_cur) * P.inv_dz;\n"
        "\n"
        "            float d_ez_dx = dez_dx, d_ey_dx = dey_dx;\n"
        "            if (in_px) {\n"
        "                ulong xi = (ulong(z) * ulong(P.ny) + ulong(y)) * ulong(2u * lx) + ulong(ix);\n"
        "                float bh = cf[ulong(6u * lx + ix)];\n"
        "                float ch = cf[ulong(8u * lx + ix)];\n"
        "                float ik = cf[ulong(10u * lx + ix)];\n"
        "                ulong p0 = P.x_off_f + xi;\n"
        "                ulong p1 = p0 + P.x_comp_f;\n"
        "                float phy = fma(bh, psi[p0], ch * dez_dx);\n"
        "                float phz = fma(bh, psi[p1], ch * dey_dx);\n"
        "                psi[p0] = phy;\n"
        "                psi[p1] = phz;\n"
        "                d_ez_dx = fma(ik, dez_dx, phy);\n"
        "                d_ey_dx = fma(ik, dey_dx, phz);\n"
        "            }\n"
        "\n"
        "            float d_ez_dy = dez_dy, d_ex_dy = dex_dy;\n"
        "            if (in_py) {\n"
        "                ulong yi = (ulong(z) * ulong(2u * ly) + ulong(iy)) * ulong(P.nx) + ulong(x);\n"
        "                float bh = cf[cy_base + ulong(6u * ly + iy)];\n"
        "                float ch = cf[cy_base + ulong(8u * ly + iy)];\n"
        "                float ik = cf[cy_base + ulong(10u * ly + iy)];\n"
        "                ulong p0 = P.y_off_f + yi;\n"
        "                ulong p1 = p0 + P.y_comp_f;\n"
        "                float phx = fma(bh, psi[p0], ch * dez_dy);\n"
        "                float phz = fma(bh, psi[p1], ch * dex_dy);\n"
        "                psi[p0] = phx;\n"
        "                psi[p1] = phz;\n"
        "                d_ez_dy = fma(ik, dez_dy, phx);\n"
        "                d_ex_dy = fma(ik, dex_dy, phz);\n"
        "            }\n"
        "\n"
        "            float d_ey_dz = dey_dz, d_ex_dz = dex_dz;\n"
        "            if (lz > 0u && (z < lz || z >= P.nz - lz)) {\n"
        "                uint iz = (z < lz) ? z : (lz + z - (P.nz - lz));\n"
        "                ulong zi = (ulong(iz) * ulong(P.ny) + ulong(y)) * ulong(P.nx) + ulong(x);\n"
        "                float bh = cf[cz_base + ulong(6u * lz + iz)];\n"
        "                float ch = cf[cz_base + ulong(8u * lz + iz)];\n"
        "                float ik = cf[cz_base + ulong(10u * lz + iz)];\n"
        "                ulong p0 = P.z_off_f + zi;\n"
        "                ulong p1 = p0 + P.z_comp_f;\n"
        "                float phx = fma(bh, psi[p0], ch * dey_dz);\n"
        "                float phy = fma(bh, psi[p1], ch * dex_dz);\n"
        "                psi[p0] = phx;\n"
        "                psi[p1] = phy;\n"
        "                d_ey_dz = fma(ik, dey_dz, phx);\n"
        "                d_ex_dz = fma(ik, dex_dz, phy);\n"
        "            }\n"
        "\n"
        "            float dax, day, daz, dbx, dby, dbz;\n"
        "            load_mat(P.mat_mode, mat_h, n, idx, P.a_def, P.b_def,\n"
        "                     dax, day, daz, dbx, dby, dbz);\n"
        "            h_b[idx]           = fma(dax, h_b[idx],           -dbx * (d_ez_dy - d_ey_dz));\n"
        "            h_b[n + idx]       = fma(day, h_b[n + idx],       -dby * (d_ex_dz - d_ez_dx));\n"
        "            h_b[2ul * n + idx] = fma(daz, h_b[2ul * n + idx], -dbz * (d_ey_dx - d_ex_dy));\n"
        "\n"
        "            ex_cur = ex_zp;\n"
        "            ey_cur = ey_zp;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused 6-face Uniaxial CPML E update (face-compact psi, TG = 32x4, Z chunk = 8).\n"
        "kernel void cpml_e_step(\n"
        "    device float *e_b [[buffer(0)]],\n"
        "    device const float *h_b [[buffer(1)]],\n"
        "    device const float *mat_e [[buffer(2)]],\n"
        "    device const float *j_b [[buffer(3)]],\n"
        "    device float *psi [[buffer(4)]],\n"
        "    device const float *cf [[buffer(5)]],\n"
        "    constant CpmlP &P [[buffer(6)]],\n"
        "    uint3 tgp [[threadgroup_position_in_grid]],\n"
        "    uint3 lid [[thread_position_in_threadgroup]]) {\n"
        "    const uint x = tgp.x * 32u + lid.x;\n"
        "    const uint y = tgp.y * 4u + lid.y;\n"
        "    const uint z0 = P.z_start + tgp.z * 8u;\n"
        "    const uint z1 = min(z0 + 8u, P.z_end);\n"
        "    const bool xy_ok = (x < P.nx && y < P.ny);\n"
        "    const bool has_j = ((P.src_flags & 1u) != 0u);\n"
        "    const bool hard_j = ((P.src_flags & 2u) != 0u);\n"
        "    const ulong plane = ulong(P.nx) * ulong(P.ny);\n"
        "    const ulong n = plane * ulong(P.nz);\n"
        "    const uint lx = P.pml_x, ly = P.pml_y, lz = P.pml_z;\n"
        "    const bool in_px = xy_ok && (lx > 0u) && (x < lx || x >= P.nx - lx);\n"
        "    const bool in_py = xy_ok && (ly > 0u) && (y < ly || y >= P.ny - ly);\n"
        "    const uint ix = in_px ? ((x < lx) ? x : (lx + x - (P.nx - lx))) : 0u;\n"
        "    const uint iy = in_py ? ((y < ly) ? y : (ly + y - (P.ny - ly))) : 0u;\n"
        "    const ulong cy_base = ulong(12u * lx);\n"
        "    const ulong cz_base = cy_base + ulong(12u * ly);\n"
        "    const ulong xy_off = ulong(y) * ulong(P.nx) + ulong(x);\n"
        "    const ulong ym_xy_off = ulong(y > 0u ? (y - 1u) : 0u) * ulong(P.nx) + ulong(x);\n"
        "\n"
        "    float hx_zm = 0.0f, hy_zm = 0.0f;\n"
        "    if (xy_ok && z0 < z1 && z0 > 0u) {\n"
        "        ulong zmi = ulong(z0 - 1u) * plane + xy_off;\n"
        "        hx_zm = h_b[zmi];\n"
        "        hy_zm = h_b[n + zmi];\n"
        "    }\n"
        "    for (uint z = z0; z < z1; z++) {\n"
        "        const ulong z_off = ulong(z) * plane;\n"
        "        const ulong idx = z_off + xy_off;\n"
        "        float hx0 = xy_ok ? h_b[idx] : 0.0f;\n"
        "        float hy0 = xy_ok ? h_b[n + idx] : 0.0f;\n"
        "        float hz0 = xy_ok ? h_b[2ul * n + idx] : 0.0f;\n"
        "        float sh_hy = simd_shuffle_up(hy0, 1u);\n"
        "        float sh_hz = simd_shuffle_up(hz0, 1u);\n"
        "\n"
        "        if (xy_ok) {\n"
        "            float hx_ym = (y > 0u) ? h_b[z_off + ym_xy_off] : 0.0f;\n"
        "            float hz_ym = (y > 0u) ? h_b[2ul * n + z_off + ym_xy_off] : 0.0f;\n"
        "            float hy_xm, hz_xm;\n"
        "            if (lid.x > 0u && x > 0u) {\n"
        "                hy_xm = sh_hy;\n"
        "                hz_xm = sh_hz;\n"
        "            } else if (x > 0u) {\n"
        "                hy_xm = h_b[n + idx - 1ul];\n"
        "                hz_xm = h_b[2ul * n + idx - 1ul];\n"
        "            } else {\n"
        "                hy_xm = 0.0f; hz_xm = 0.0f;\n"
        "            }\n"
        "            const bool in_pz = (lz > 0u) && (z < lz || z >= P.nz - lz);\n"
        "            const uint iz = in_pz ? ((z < lz) ? z : (lz + z - (P.nz - lz))) : 0u;\n"
        "            const ulong zi = in_pz ? ((ulong(iz) * ulong(P.ny) + ulong(y)) * ulong(P.nx) + ulong(x)) : 0ul;\n"
        "            const ulong yi = in_py ? ((ulong(z) * ulong(2u * ly) + ulong(iy)) * ulong(P.nx) + ulong(x)) : 0ul;\n"
        "            const ulong xi = in_px ? ((ulong(z) * ulong(P.ny) + ulong(y)) * ulong(2u * lx) + ulong(ix)) : 0ul;\n"
        "\n"
        "            float cax, cay, caz, cbx, cby, cbz;\n"
        "            load_mat(P.mat_mode, mat_e, n, idx, P.a_def, P.b_def,\n"
        "                     cax, cay, caz, cbx, cby, cbz);\n"
        "            float jx = has_j ? j_b[idx] : 0.0f;\n"
        "            float jy = has_j ? j_b[n + idx] : 0.0f;\n"
        "            float jz = has_j ? j_b[2ul * n + idx] : 0.0f;\n"
        "\n"
        "            // Ex\n"
        "            if (y == 0u || z == 0u) {\n"
        "                e_b[idx] = 0.0f;\n"
        "            } else {\n"
        "                float dhz_dy = (hz0 - hz_ym) * P.inv_dy;\n"
        "                float dhy_dz = (hy0 - hy_zm) * P.inv_dz;\n"
        "                float d_hz_dy = dhz_dy, d_hy_dz = dhy_dz;\n"
        "                if (in_py) {\n"
        "                    ulong p = P.y_off_f + 2ul * P.y_comp_f + yi;\n"
        "                    float pe = fma(cf[cy_base + ulong(iy)], psi[p],\n"
        "                                   cf[cy_base + ulong(2u * ly + iy)] * dhz_dy);\n"
        "                    psi[p] = pe;\n"
        "                    d_hz_dy = fma(cf[cy_base + ulong(4u * ly + iy)], dhz_dy, pe);\n"
        "                }\n"
        "                if (in_pz) {\n"
        "                    ulong p = P.z_off_f + 2ul * P.z_comp_f + zi;\n"
        "                    float pe = fma(cf[cz_base + ulong(iz)], psi[p],\n"
        "                                   cf[cz_base + ulong(2u * lz + iz)] * dhy_dz);\n"
        "                    psi[p] = pe;\n"
        "                    d_hy_dz = fma(cf[cz_base + ulong(4u * lz + iz)], dhy_dz, pe);\n"
        "                }\n"
        "                if (hard_j && jx != 0.0f) {\n"
        "                    e_b[idx] = jx;\n"
        "                } else {\n"
        "                    e_b[idx] = fma(cax, e_b[idx], cbx * (d_hz_dy - d_hy_dz - (hard_j ? 0.0f : jx)));\n"
        "                }\n"
        "            }\n"
        "\n"
        "            // Ey\n"
        "            if (x == 0u || z == 0u) {\n"
        "                e_b[n + idx] = 0.0f;\n"
        "            } else {\n"
        "                float dhx_dz = (hx0 - hx_zm) * P.inv_dz;\n"
        "                float dhz_dx = (hz0 - hz_xm) * P.inv_dx;\n"
        "                float d_hx_dz = dhx_dz, d_hz_dx = dhz_dx;\n"
        "                if (in_pz) {\n"
        "                    ulong p = P.z_off_f + 3ul * P.z_comp_f + zi;\n"
        "                    float pe = fma(cf[cz_base + ulong(iz)], psi[p],\n"
        "                                   cf[cz_base + ulong(2u * lz + iz)] * dhx_dz);\n"
        "                    psi[p] = pe;\n"
        "                    d_hx_dz = fma(cf[cz_base + ulong(4u * lz + iz)], dhx_dz, pe);\n"
        "                }\n"
        "                if (in_px) {\n"
        "                    ulong p = P.x_off_f + 2ul * P.x_comp_f + xi;\n"
        "                    float pe = fma(cf[ulong(ix)], psi[p],\n"
        "                                   cf[ulong(2u * lx + ix)] * dhz_dx);\n"
        "                    psi[p] = pe;\n"
        "                    d_hz_dx = fma(cf[ulong(4u * lx + ix)], dhz_dx, pe);\n"
        "                }\n"
        "                if (hard_j && jy != 0.0f) {\n"
        "                    e_b[n + idx] = jy;\n"
        "                } else {\n"
        "                    e_b[n + idx] = fma(cay, e_b[n + idx], cby * (d_hx_dz - d_hz_dx - (hard_j ? 0.0f : jy)));\n"
        "                }\n"
        "            }\n"
        "\n"
        "            // Ez\n"
        "            if (x == 0u || y == 0u) {\n"
        "                e_b[2ul * n + idx] = 0.0f;\n"
        "            } else {\n"
        "                float dhy_dx = (hy0 - hy_xm) * P.inv_dx;\n"
        "                float dhx_dy = (hx0 - hx_ym) * P.inv_dy;\n"
        "                float d_hy_dx = dhy_dx, d_hx_dy = dhx_dy;\n"
        "                if (in_px) {\n"
        "                    ulong p = P.x_off_f + 3ul * P.x_comp_f + xi;\n"
        "                    float pe = fma(cf[ulong(ix)], psi[p],\n"
        "                                   cf[ulong(2u * lx + ix)] * dhy_dx);\n"
        "                    psi[p] = pe;\n"
        "                    d_hy_dx = fma(cf[ulong(4u * lx + ix)], dhy_dx, pe);\n"
        "                }\n"
        "                if (in_py) {\n"
        "                    ulong p = P.y_off_f + 3ul * P.y_comp_f + yi;\n"
        "                    float pe = fma(cf[cy_base + ulong(iy)], psi[p],\n"
        "                                   cf[cy_base + ulong(2u * ly + iy)] * dhx_dy);\n"
        "                    psi[p] = pe;\n"
        "                    d_hx_dy = fma(cf[cy_base + ulong(4u * ly + iy)], dhx_dy, pe);\n"
        "                }\n"
        "                if (hard_j && jz != 0.0f) {\n"
        "                    e_b[2ul * n + idx] = jz;\n"
        "                } else {\n"
        "                    e_b[2ul * n + idx] = fma(caz, e_b[2ul * n + idx], cbz * (d_hy_dx - d_hx_dy - (hard_j ? 0.0f : jz)));\n"
        "                }\n"
        "            }\n"
        "\n"
        "            hx_zm = hx0;\n"
        "            hy_zm = hy0;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused Multi-Pole Drude-Lorentz ADE E update (TG = 32x4, Z chunk = 8).\n"
        "kernel void ade_e_step(\n"
        "    device float *e_b [[buffer(0)]],\n"
        "    device const float *h_b [[buffer(1)]],\n"
        "    device const float *mat_e [[buffer(2)]],\n"
        "    device const float *j_b [[buffer(3)]],\n"
        "    device float *st_b [[buffer(4)]],\n"
        "    device const uchar *mask [[buffer(5)]],\n"
        "    constant AdeP &P [[buffer(6)]],\n"
        "    uint3 tgp [[threadgroup_position_in_grid]],\n"
        "    uint3 lid [[thread_position_in_threadgroup]]) {\n"
        "    const uint x = tgp.x * 32u + lid.x;\n"
        "    const uint y = tgp.y * 4u + lid.y;\n"
        "    const uint z0 = P.z_start + tgp.z * 8u;\n"
        "    const uint z1 = min(z0 + 8u, P.z_end);\n"
        "    const bool xy_ok = (x < P.nx && y < P.ny);\n"
        "    const bool periodic = (P.bc == 1u);\n"
        "    const bool has_j = ((P.src_flags & 1u) != 0u);\n"
        "    const bool hard_j = ((P.src_flags & 2u) != 0u);\n"
        "    const bool has_mask = ((P.src_flags & 4u) != 0u);\n"
        "    const ulong plane = ulong(P.nx) * ulong(P.ny);\n"
        "    const ulong n = plane * ulong(P.nz);\n"
        "    const uint xm = (x > 0u) ? (x - 1u) : (P.nx - 1u);\n"
        "    const uint ym = (y > 0u) ? (y - 1u) : (P.ny - 1u);\n"
        "    const ulong xy_off = ulong(y) * ulong(P.nx) + ulong(x);\n"
        "    const ulong ym_xy_off = ulong(ym) * ulong(P.nx) + ulong(x);\n"
        "    const ulong xm_xy_off = ulong(y) * ulong(P.nx) + ulong(xm);\n"
        "    const uint bx = P.x1 - P.x0, by = P.y1 - P.y0, bz = P.z1 - P.z0;\n"
        "    const ulong b_plane = ulong(bx) * ulong(by);\n"
        "    const ulong b_vol = b_plane * ulong(bz);\n"
        "    const bool in_xy = xy_ok && (x >= P.x0 && x < P.x1 && y >= P.y0 && y < P.y1);\n"
        "    const ulong b_xy = in_xy ? (ulong(y - P.y0) * ulong(bx) + ulong(x - P.x0)) : 0ul;\n"
        "\n"
        "    float hx_zm = 0.0f, hy_zm = 0.0f;\n"
        "    if (xy_ok && z0 < z1) {\n"
        "        const bool has_zm0 = (z0 > 0u) || periodic;\n"
        "        if (has_zm0) {\n"
        "            const uint zm0 = (z0 > 0u) ? (z0 - 1u) : (P.nz - 1u);\n"
        "            ulong zmi = ulong(zm0) * plane + xy_off;\n"
        "            hx_zm = h_b[zmi];\n"
        "            hy_zm = h_b[n + zmi];\n"
        "        }\n"
        "    }\n"
        "    for (uint z = z0; z < z1; z++) {\n"
        "        const ulong z_off = ulong(z) * plane;\n"
        "        const ulong idx = z_off + xy_off;\n"
        "        float hx0 = xy_ok ? h_b[idx] : 0.0f;\n"
        "        float hy0 = xy_ok ? h_b[n + idx] : 0.0f;\n"
        "        float hz0 = xy_ok ? h_b[2ul * n + idx] : 0.0f;\n"
        "        float sh_hy = simd_shuffle_up(hy0, 1u);\n"
        "        float sh_hz = simd_shuffle_up(hz0, 1u);\n"
        "\n"
        "        if (xy_ok) {\n"
        "            float hx_ym = (y > 0u || periodic) ? h_b[z_off + ym_xy_off] : 0.0f;\n"
        "            float hz_ym = (y > 0u || periodic) ? h_b[2ul * n + z_off + ym_xy_off] : 0.0f;\n"
        "            float hy_xm, hz_xm;\n"
        "            if (lid.x > 0u && x > 0u) {\n"
        "                hy_xm = sh_hy;\n"
        "                hz_xm = sh_hz;\n"
        "            } else if (x > 0u || periodic) {\n"
        "                hy_xm = h_b[n + z_off + xm_xy_off];\n"
        "                hz_xm = h_b[2ul * n + z_off + xm_xy_off];\n"
        "            } else {\n"
        "                hy_xm = 0.0f; hz_xm = 0.0f;\n"
        "            }\n"
        "            float jx = has_j ? j_b[idx] : 0.0f;\n"
        "            float jy = has_j ? j_b[n + idx] : 0.0f;\n"
        "            float jz = has_j ? j_b[2ul * n + idx] : 0.0f;\n"
        "            const bool in_box = in_xy && (z >= P.z0 && z < P.z1);\n"
        "            const ulong bidx = in_box ? (ulong(z - P.z0) * b_plane + b_xy) : 0ul;\n"
        "            const bool is_disp = in_box && (!has_mask || mask[bidx] != 0u);\n"
        "\n"
        "            if (!is_disp) {\n"
        "                float cax, cay, caz, cbx, cby, cbz;\n"
        "                load_mat(P.mat_mode, mat_e, n, idx, P.a_def, P.b_def,\n"
        "                         cax, cay, caz, cbx, cby, cbz);\n"
        "                if (!periodic && (y == 0u || z == 0u)) e_b[idx] = 0.0f;\n"
        "                else if (hard_j && jx != 0.0f) e_b[idx] = jx;\n"
        "                else {\n"
        "                    float cx = fma(hz0 - hz_ym, P.inv_dy, -(hy0 - hy_zm) * P.inv_dz) - (hard_j ? 0.0f : jx);\n"
        "                    e_b[idx] = fma(cax, e_b[idx], cbx * cx);\n"
        "                }\n"
        "                if (!periodic && (x == 0u || z == 0u)) e_b[n + idx] = 0.0f;\n"
        "                else if (hard_j && jy != 0.0f) e_b[n + idx] = jy;\n"
        "                else {\n"
        "                    float cy = fma(hx0 - hx_zm, P.inv_dz, -(hz0 - hz_xm) * P.inv_dx) - (hard_j ? 0.0f : jy);\n"
        "                    e_b[n + idx] = fma(cay, e_b[n + idx], cby * cy);\n"
        "                }\n"
        "                if (!periodic && (x == 0u || y == 0u)) e_b[2ul * n + idx] = 0.0f;\n"
        "                else if (hard_j && jz != 0.0f) e_b[2ul * n + idx] = jz;\n"
        "                else {\n"
        "                    float cz = fma(hy0 - hy_xm, P.inv_dx, -(hx0 - hx_ym) * P.inv_dy) - (hard_j ? 0.0f : jz);\n"
        "                    e_b[2ul * n + idx] = fma(caz, e_b[2ul * n + idx], cbz * cz);\n"
        "                }\n"
        "            } else {\n"
        "                float sjx = 0.0f, sjy = 0.0f, sjz = 0.0f;\n"
        "                for (uint p = 0u; p < P.n_poles; p++) {\n"
        "                    ulong base = ulong(P.plane_off[p]) * b_vol + bidx;\n"
        "                    float o_kp = 1.0f + P.kp[p];\n"
        "                    float tx = o_kp * st_b[base];\n"
        "                    float ty = o_kp * st_b[base + b_vol];\n"
        "                    float tz = o_kp * st_b[base + 2ul * b_vol];\n"
        "                    if (P.is_lorentz[p] != 0u) {\n"
        "                        float gp = P.gp[p];\n"
        "                        tx = fma(gp, st_b[base + 3ul * b_vol], tx);\n"
        "                        ty = fma(gp, st_b[base + 4ul * b_vol], ty);\n"
        "                        tz = fma(gp, st_b[base + 5ul * b_vol], tz);\n"
        "                    }\n"
        "                    sjx = fma(0.5f, tx, sjx);\n"
        "                    sjy = fma(0.5f, ty, sjy);\n"
        "                    sjz = fma(0.5f, tz, sjz);\n"
        "                }\n"
        "                float ex_o = e_b[idx], ey_o = e_b[n + idx], ez_o = e_b[2ul * n + idx];\n"
        "                bool pxz = (!periodic && (y == 0u || z == 0u));\n"
        "                bool pyz = (!periodic && (x == 0u || z == 0u));\n"
        "                bool pzz = (!periodic && (x == 0u || y == 0u));\n"
        "                float ex_n, ey_n, ez_n;\n"
        "                if (pxz) ex_n = 0.0f;\n"
        "                else if (hard_j && jx != 0.0f) ex_n = jx;\n"
        "                else {\n"
        "                    float cx = fma(hz0 - hz_ym, P.inv_dy, -(hy0 - hy_zm) * P.inv_dz) - (hard_j ? 0.0f : jx) - sjx;\n"
        "                    ex_n = fma(P.ca_ade, ex_o, P.cb_ade * cx);\n"
        "                }\n"
        "                if (pyz) ey_n = 0.0f;\n"
        "                else if (hard_j && jy != 0.0f) ey_n = jy;\n"
        "                else {\n"
        "                    float cy = fma(hx0 - hx_zm, P.inv_dz, -(hz0 - hz_xm) * P.inv_dx) - (hard_j ? 0.0f : jy) - sjy;\n"
        "                    ey_n = fma(P.ca_ade, ey_o, P.cb_ade * cy);\n"
        "                }\n"
        "                if (pzz) ez_n = 0.0f;\n"
        "                else if (hard_j && jz != 0.0f) ez_n = jz;\n"
        "                else {\n"
        "                    float cz = fma(hy0 - hy_xm, P.inv_dx, -(hx0 - hx_ym) * P.inv_dy) - (hard_j ? 0.0f : jz) - sjz;\n"
        "                    ez_n = fma(P.ca_ade, ez_o, P.cb_ade * cz);\n"
        "                }\n"
        "                e_b[idx] = ex_n; e_b[n + idx] = ey_n; e_b[2ul * n + idx] = ez_n;\n"
        "                float esx = ex_n + ex_o, esy = ey_n + ey_o, esz = ez_n + ez_o;\n"
        "                for (uint p = 0u; p < P.n_poles; p++) {\n"
        "                    ulong base = ulong(P.plane_off[p]) * b_vol + bidx;\n"
        "                    float kp = P.kp[p], bp = P.bp[p];\n"
        "                    bool lor = (P.is_lorentz[p] != 0u);\n"
        "                    float gp = lor ? P.gp[p] : 0.0f;\n"
        "                    // X\n"
        "                    if (pxz) {\n"
        "                        st_b[base] = 0.0f;\n"
        "                        if (lor) st_b[base + 3ul * b_vol] = 0.0f;\n"
        "                    } else {\n"
        "                        float jo = st_b[base];\n"
        "                        float jn = fma(kp, jo, bp * esx);\n"
        "                        if (lor) {\n"
        "                            float po = st_b[base + 3ul * b_vol];\n"
        "                            jn = fma(gp, po, jn);\n"
        "                            st_b[base + 3ul * b_vol] = fma(P.dt_half, jn + jo, po);\n"
        "                        }\n"
        "                        st_b[base] = jn;\n"
        "                    }\n"
        "                    // Y\n"
        "                    if (pyz) {\n"
        "                        st_b[base + b_vol] = 0.0f;\n"
        "                        if (lor) st_b[base + 4ul * b_vol] = 0.0f;\n"
        "                    } else {\n"
        "                        float jo = st_b[base + b_vol];\n"
        "                        float jn = fma(kp, jo, bp * esy);\n"
        "                        if (lor) {\n"
        "                            float po = st_b[base + 4ul * b_vol];\n"
        "                            jn = fma(gp, po, jn);\n"
        "                            st_b[base + 4ul * b_vol] = fma(P.dt_half, jn + jo, po);\n"
        "                        }\n"
        "                        st_b[base + b_vol] = jn;\n"
        "                    }\n"
        "                    // Z\n"
        "                    if (pzz) {\n"
        "                        st_b[base + 2ul * b_vol] = 0.0f;\n"
        "                        if (lor) st_b[base + 5ul * b_vol] = 0.0f;\n"
        "                    } else {\n"
        "                        float jo = st_b[base + 2ul * b_vol];\n"
        "                        float jn = fma(kp, jo, bp * esz);\n"
        "                        if (lor) {\n"
        "                            float po = st_b[base + 5ul * b_vol];\n"
        "                            jn = fma(gp, po, jn);\n"
        "                            st_b[base + 5ul * b_vol] = fma(P.dt_half, jn + jo, po);\n"
        "                        }\n"
        "                        st_b[base + 2ul * b_vol] = jn;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            hx_zm = hx0;\n"
        "            hy_zm = hy0;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Exact Decker 2-float cycle reduction for high-precision DFT phasors.\n"
        "static inline void exact_phasor(float freq, float dt, uint step_i, float shift,\n"
        "                                thread float &c_out, thread float &s_out) {\n"
        "    float p_hi = freq * dt;\n"
        "    float p_lo = fma(freq, dt, -p_hi);\n"
        "    float cyc_hi = p_hi * float(step_i);\n"
        "    float cyc_lo = fma(p_hi, float(step_i), -cyc_hi) + p_lo * float(step_i);\n"
        "    float sh_hi = p_hi * shift;\n"
        "    float sh_lo = fma(p_hi, shift, -sh_hi) + p_lo * shift;\n"
        "    float f1 = cyc_hi - rint(cyc_hi);\n"
        "    float f2 = sh_hi - rint(sh_hi);\n"
        "    float frac = (f1 + f2) + (cyc_lo + sh_lo);\n"
        "    frac -= rint(frac);\n"
        "    const float NEG_2PI_HI = -6.283185482025146484375f;\n"
        "    const float NEG_2PI_LO =  1.748455531469517154619e-7f;\n"
        "    float ang = fma(frac, NEG_2PI_HI, frac * NEG_2PI_LO);\n"
        "    float cs;\n"
        "    float sn = precise::sincos(ang, cs);\n"
        "    c_out = dt * cs;\n"
        "    s_out = dt * sn;\n"
        "}\n"
        "\n"
        "kernel void dft_build_phasors(\n"
        "    device const float *freqs [[buffer(0)]],\n"
        "    device float *ph [[buffer(1)]],\n"
        "    constant DftP &P [[buffer(2)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    const uint f_cnt = P.f_end - P.f_start;\n"
        "    const uint fl = gid.y;\n"
        "    const uint s = gid.x;\n"
        "    if (fl >= f_cnt || s >= P.n_steps) return;\n"
        "    const ulong blk = ulong(f_cnt) * ulong(P.n_steps);\n"
        "    const ulong idx = ulong(fl) * ulong(P.n_steps) + ulong(s);\n"
        "    const float fq = freqs[P.f_start + fl];\n"
        "    float ce, se, ch, sh;\n"
        "    exact_phasor(fq, P.dt, P.step_start + s, 0.0f, ce, se);\n"
        "    exact_phasor(fq, P.dt, P.step_start + s, P.h_time_shift, ch, sh);\n"
        "    ph[idx]             = ce;\n"
        "    ph[blk + idx]       = se;\n"
        "    ph[2ul * blk + idx] = ch;\n"
        "    ph[3ul * blk + idx] = sh;\n"
        "}\n"
        "\n"
        "// 4-frequency TG-staged Z-plane DFT accumulation (128 threads/TG, zero 16-way\n"
        "// cache-set conflicts, unconditional TG barriers).\n"
        "// Grid: (ceil(W*H / 128), 1, 6 * ceil((f_end - f_start) / 4)).\n"
        "kernel void dft_accum_z(\n"
        "    device const float *e_b [[buffer(0)]],\n"
        "    device const float *h_b [[buffer(1)]],\n"
        "    device const float *ph [[buffer(2)]],\n"
        "    device float *dft_re [[buffer(3)]],\n"
        "    device float *dft_im [[buffer(4)]],\n"
        "    constant DftP &P [[buffer(5)]],\n"
        "    uint3 tgp [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    const uint f_cnt = P.f_end - P.f_start;\n"
        "    const uint n_ft = (f_cnt + 3u) >> 2u;\n"
        "    const uint comp = tgp.z / n_ft;\n"
        "    const uint ft = tgp.z - comp * n_ft;\n"
        "    if (comp >= 6u) return;\n"
        "    const uint fl0 = ft * 4u;\n"
        "    const uint fl_rem = min(4u, f_cnt - fl0);\n"
        "\n"
        "    const ulong mon_plane = ulong(P.width) * ulong(P.height);\n"
        "    const ulong pix_id = ulong(tgp.x) * 128ul + ulong(lid);\n"
        "    const bool active = (pix_id < mon_plane);\n"
        "    const ulong plane = ulong(P.nx) * ulong(P.ny);\n"
        "    const ulong vol = plane * ulong(P.nz);\n"
        "    const ulong c_stride = mon_plane * ulong(P.n_freqs);\n"
        "    ulong src_base = (comp < 3u ? ulong(comp) : ulong(comp - 3u)) * vol\n"
        "                   + ulong(P.slice_idx) * plane;\n"
        "    if (active) {\n"
        "        if (P.u0 == 0u && P.v0 == 0u && P.width == P.nx && P.height == P.ny) {\n"
        "            src_base += pix_id;\n"
        "        } else {\n"
        "            ulong v = pix_id / ulong(P.width);\n"
        "            ulong u = pix_id - v * ulong(P.width);\n"
        "            src_base += (ulong(P.v0) + v) * ulong(P.nx) + (ulong(P.u0) + u);\n"
        "        }\n"
        "    }\n"
        "    device const float *src = (comp < 3u) ? e_b : h_b;\n"
        "    const ulong blk = ulong(f_cnt) * ulong(P.n_steps);\n"
        "    const ulong ph_c_base = (comp < 3u ? 0ul : 2ul * blk) + ulong(fl0) * ulong(P.n_steps);\n"
        "    const ulong ph_s_base = ph_c_base + blk;\n"
        "    const uint S = P.n_steps;\n"
        "\n"
        "    threadgroup float tg_c[128];\n"
        "    threadgroup float tg_s[128];\n"
        "    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;\n"
        "    float i0 = 0.0f, i1 = 0.0f, i2 = 0.0f, i3 = 0.0f;\n"
        "\n"
        "    for (uint s0 = 0u; s0 < S; s0 += 32u) {\n"
        "        const uint s_len = min(32u, S - s0);\n"
        "        if (lid < s_len * 4u) {\n"
        "            uint ss = lid >> 2u;\n"
        "            uint kk = lid & 3u;\n"
        "            if (kk < fl_rem) {\n"
        "                tg_c[lid] = ph[ph_c_base + ulong(kk) * ulong(S) + ulong(s0 + ss)];\n"
        "                tg_s[lid] = ph[ph_s_base + ulong(kk) * ulong(S) + ulong(s0 + ss)];\n"
        "            } else {\n"
        "                tg_c[lid] = 0.0f;\n"
        "                tg_s[lid] = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (active) {\n"
        "            for (uint ss = 0u; ss < s_len; ss++) {\n"
        "                float x = src[src_base + ulong(s0 + ss) * plane];\n"
        "                uint b = ss * 4u;\n"
        "                r0 = fma(x, tg_c[b + 0u], r0); i0 = fma(x, tg_s[b + 0u], i0);\n"
        "                r1 = fma(x, tg_c[b + 1u], r1); i1 = fma(x, tg_s[b + 1u], i1);\n"
        "                r2 = fma(x, tg_c[b + 2u], r2); i2 = fma(x, tg_s[b + 2u], i2);\n"
        "                r3 = fma(x, tg_c[b + 3u], r3); i3 = fma(x, tg_s[b + 3u], i3);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    if (active) {\n"
        "        const ulong out_base = ulong(comp) * c_stride + ulong(P.f_start + fl0) * mon_plane + pix_id;\n"
        "        if (P.zero_init != 0u) {\n"
        "            dft_re[out_base] = r0; dft_im[out_base] = i0;\n"
        "            if (fl_rem > 1u) { dft_re[out_base + mon_plane] = r1; dft_im[out_base + mon_plane] = i1; }\n"
        "            if (fl_rem > 2u) { dft_re[out_base + 2ul * mon_plane] = r2; dft_im[out_base + 2ul * mon_plane] = i2; }\n"
        "            if (fl_rem > 3u) { dft_re[out_base + 3ul * mon_plane] = r3; dft_im[out_base + 3ul * mon_plane] = i3; }\n"
        "        } else {\n"
        "            dft_re[out_base] += r0; dft_im[out_base] += i0;\n"
        "            if (fl_rem > 1u) { dft_re[out_base + mon_plane] += r1; dft_im[out_base + mon_plane] += i1; }\n"
        "            if (fl_rem > 2u) { dft_re[out_base + 2ul * mon_plane] += r2; dft_im[out_base + 2ul * mon_plane] += i2; }\n"
        "            if (fl_rem > 3u) { dft_re[out_base + 3ul * mon_plane] += r3; dft_im[out_base + 3ul * mon_plane] += i3; }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// General X/Y/Z single-step planar DFT accumulation.\n"
        "kernel void dft_accum_gen(\n"
        "    device const float *e_b [[buffer(0)]],\n"
        "    device const float *h_b [[buffer(1)]],\n"
        "    device const float *ph [[buffer(2)]],\n"
        "    device float *dft_re [[buffer(3)]],\n"
        "    device float *dft_im [[buffer(4)]],\n"
        "    constant DftP &P [[buffer(5)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    const uint u = gid.x, v = gid.y;\n"
        "    const uint f_cnt = P.f_end - P.f_start;\n"
        "    if (u >= P.width || v >= P.height || gid.z >= f_cnt) return;\n"
        "    const uint fl = gid.z;\n"
        "    const uint f = P.f_start + fl;\n"
        "    const ulong plane = ulong(P.nx) * ulong(P.ny);\n"
        "    const ulong vol = plane * ulong(P.nz);\n"
        "    const ulong mon_plane = ulong(P.width) * ulong(P.height);\n"
        "    const ulong c_stride = mon_plane * ulong(P.n_freqs);\n"
        "    const ulong pix_off = ulong(v) * ulong(P.width) + ulong(u);\n"
        "    ulong v_idx;\n"
        "    if (P.normal_axis == 2u) {\n"
        "        v_idx = ulong(P.slice_idx) * plane + ulong(P.v0 + v) * ulong(P.nx) + ulong(P.u0 + u);\n"
        "    } else if (P.normal_axis == 1u) {\n"
        "        v_idx = ulong(P.v0 + v) * plane + ulong(P.slice_idx) * ulong(P.nx) + ulong(P.u0 + u);\n"
        "    } else {\n"
        "        v_idx = ulong(P.v0 + v) * plane + ulong(P.u0 + u) * ulong(P.nx) + ulong(P.slice_idx);\n"
        "    }\n"
        "    const ulong blk = ulong(f_cnt);\n"
        "    const float ce = ph[fl], se = ph[blk + fl];\n"
        "    const float ch = ph[2ul * blk + fl], sh = ph[3ul * blk + fl];\n"
        "    for (uint c = 0u; c < 3u; c++) {\n"
        "        float ev = e_b[ulong(c) * vol + v_idx];\n"
        "        float hv = h_b[ulong(c) * vol + v_idx];\n"
        "        ulong oe = ulong(c) * c_stride + ulong(f) * mon_plane + pix_off;\n"
        "        ulong oh = ulong(c + 3u) * c_stride + ulong(f) * mon_plane + pix_off;\n"
        "        if (P.zero_init != 0u) {\n"
        "            dft_re[oe] = ev * ce; dft_im[oe] = ev * se;\n"
        "            dft_re[oh] = hv * ch; dft_im[oh] = hv * sh;\n"
        "        } else {\n"
        "            dft_re[oe] = fma(ev, ce, dft_re[oe]); dft_im[oe] = fma(ev, se, dft_im[oe]);\n"
        "            dft_re[oh] = fma(hv, ch, dft_re[oh]); dft_im[oh] = fma(hv, sh, dft_im[oh]);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Knuth TwoSum 48-bit compensated float2 addition.\n"
        "static inline float2 two_sum(float2 a, float2 b) {\n"
        "    float s = a.x + b.x;\n"
        "    float v = s - a.x;\n"
        "    float e = (a.x - (s - v)) + (b.x - v) + a.y + b.y;\n"
        "    float hi = s + e;\n"
        "    float lo = e - (hi - s);\n"
        "    return float2(hi, lo);\n"
        "}\n"
        "\n"
        "static inline float2 simd_two_sum(float2 v) {\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float oh = simd_shuffle_down(v.x, off);\n"
        "        float ol = simd_shuffle_down(v.y, off);\n"
        "        v = two_sum(v, float2(oh, ol));\n"
        "    }\n"
        "    return v;\n"
        "}\n"
        "\n"
        "// Single-pass Poynting S = 0.5 * Re(E x H*) + compensated flux partials.\n"
        "kernel void poynting_pass1(\n"
        "    device const float *dft_re [[buffer(0)]],\n"
        "    device const float *dft_im [[buffer(1)]],\n"
        "    device float *s_out [[buffer(2)]],\n"
        "    device float2 *partials [[buffer(3)]],\n"
        "    constant PoyntingP &P [[buffer(4)]],\n"
        "    uint2 tgp [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sid [[thread_index_in_simdgroup]]) {\n"
        "    const uint f = P.f_start + tgp.y;\n"
        "    if (f >= P.f_end) return;\n"
        "    const ulong pix = ulong(P.width) * ulong(P.height);\n"
        "    const ulong c_stride = pix * ulong(P.n_freqs);\n"
        "    const ulong foff = ulong(f) * pix;\n"
        "    const ulong stride = ulong(P.n_tg_per_f) * 256ul;\n"
        "    ulong idx = ulong(tgp.x) * 256ul + ulong(lid);\n"
        "\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (; idx < pix; idx += stride) {\n"
        "        const ulong o = foff + idx;\n"
        "        float exr = dft_re[0ul * c_stride + o], exi = dft_im[0ul * c_stride + o];\n"
        "        float eyr = dft_re[1ul * c_stride + o], eyi = dft_im[1ul * c_stride + o];\n"
        "        float ezr = dft_re[2ul * c_stride + o], ezi = dft_im[2ul * c_stride + o];\n"
        "        float hxr = dft_re[3ul * c_stride + o], hxi = dft_im[3ul * c_stride + o];\n"
        "        float hyr = dft_re[4ul * c_stride + o], hyi = dft_im[4ul * c_stride + o];\n"
        "        float hzr = dft_re[5ul * c_stride + o], hzi = dft_im[5ul * c_stride + o];\n"
        "\n"
        "        float sx = 0.5f * (fma(eyr, hzr, eyi * hzi) - fma(ezr, hyr, ezi * hyi));\n"
        "        float sy = 0.5f * (fma(ezr, hxr, ezi * hxi) - fma(exr, hzr, exi * hzi));\n"
        "        float sz = 0.5f * (fma(exr, hyr, exi * hyi) - fma(eyr, hxr, eyi * hxi));\n"
        "        s_out[0ul * c_stride + o] = sx;\n"
        "        s_out[1ul * c_stride + o] = sy;\n"
        "        s_out[2ul * c_stride + o] = sz;\n"
        "        float sn = (P.normal_axis == 0u) ? sx : ((P.normal_axis == 1u) ? sy : sz);\n"
        "        acc = two_sum(acc, float2(sn, 0.0f));\n"
        "    }\n"
        "\n"
        "    acc = simd_two_sum(acc);\n"
        "    threadgroup float2 tg_sum[8];\n"
        "    if (sid == 0u) {\n"
        "        tg_sum[sg] = acc;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float2 v = (sid < 8u) ? tg_sum[sid] : float2(0.0f, 0.0f);\n"
        "        v = simd_two_sum(v);\n"
        "        if (sid == 0u) {\n"
        "            partials[ulong(tgp.y) * ulong(P.n_tg_per_f) + ulong(tgp.x)] = v;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Finalize compensated flux sum per frequency (1 TG of 256 threads per f).\n"
        "kernel void poynting_reduce(\n"
        "    device const float2 *partials [[buffer(0)]],\n"
        "    device float *flux_out [[buffer(1)]],\n"
        "    constant PoyntingP &P [[buffer(2)]],\n"
        "    uint tgp [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sid [[thread_index_in_simdgroup]]) {\n"
        "    const uint f = P.f_start + tgp;\n"
        "    if (f >= P.f_end) return;\n"
        "    const ulong base = ulong(tgp) * ulong(P.n_tg_per_f);\n"
        "    float2 acc = (lid < P.n_tg_per_f) ? partials[base + ulong(lid)] : float2(0.0f, 0.0f);\n"
        "    acc = simd_two_sum(acc);\n"
        "    threadgroup float2 tg_sum[8];\n"
        "    if (sid == 0u) {\n"
        "        tg_sum[sg] = acc;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float2 v = (sid < 8u) ? tg_sum[sid] : float2(0.0f, 0.0f);\n"
        "        v = simd_two_sum(v);\n"
        "        if (sid == 0u) {\n"
        "            flux_out[f] = P.scale * (v.x + v.y);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-Device Compiled Pipeline Cache (with ARC Cleanup on Partial Failure)
// ---------------------------------------------------------------------------

typedef struct em_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> dummy_ro; // 64 B read-only placeholder; NEVER bound writable
    id<MTLComputePipelineState> yee_h_step;
    id<MTLComputePipelineState> yee_e_step;
    id<MTLComputePipelineState> cpml_h_step;
    id<MTLComputePipelineState> cpml_e_step;
    id<MTLComputePipelineState> ade_e_step;
    id<MTLComputePipelineState> dft_build_phasors;
    id<MTLComputePipelineState> dft_accum_z;
    id<MTLComputePipelineState> dft_accum_gen;
    id<MTLComputePipelineState> poynting_pass1;
    id<MTLComputePipelineState> poynting_reduce;
    struct em_gpu_cache *next;
} em_gpu_cache;

static pthread_mutex_t g_em_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static em_gpu_cache *g_em_caches = NULL;

static void clear_em_cache(em_gpu_cache *c)
{
    if (c == NULL) {
        return;
    }
    c->poynting_reduce = nil;
    c->poynting_pass1 = nil;
    c->dft_accum_gen = nil;
    c->dft_accum_z = nil;
    c->dft_build_phasors = nil;
    c->ade_e_step = nil;
    c->cpml_e_step = nil;
    c->cpml_h_step = nil;
    c->yee_e_step = nil;
    c->yee_h_step = nil;
    c->dummy_ro = nil;
    c->lib = nil;
    c->dev = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        set_msg(msg, msg_sz, "missing Metal kernel function");
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        if (err != nil) {
            set_msg(msg, msg_sz, err.localizedDescription.UTF8String);
        } else {
            set_msg(msg, msg_sz, "failed to create Metal compute pipeline");
        }
        return nil;
    }
    return pso;
}

static bm_status get_or_build_cache(id<MTLDevice> dev, em_gpu_cache **out,
                                    char *msg, size_t msg_sz)
{
    pthread_mutex_lock(&g_em_cache_lock);
    for (em_gpu_cache *it = g_em_caches; it != NULL; it = it->next) {
        if (it->dev == dev) {
            *out = it;
            pthread_mutex_unlock(&g_em_cache_lock);
            return BM_OK;
        }
    }
    pthread_mutex_unlock(&g_em_cache_lock);

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:em_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (err != nil) {
            set_msg(msg, msg_sz, err.localizedDescription.UTF8String);
        } else {
            set_msg(msg, msg_sz, "Metal shader compilation failed");
        }
        return BM_ERR_METAL;
    }

    em_gpu_cache *c = (em_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msg_sz, "out of host memory for GPU cache");
        return BM_ERR_MEMORY;
    }
    c->dev = dev;
    c->lib = lib;
    c->dummy_ro = [dev newBufferWithLength:64u
                                   options:MTLResourceStorageModePrivate];
    c->yee_h_step = make_pso(dev, lib, @"yee_h_step", msg, msg_sz);
    c->yee_e_step = make_pso(dev, lib, @"yee_e_step", msg, msg_sz);
    c->cpml_h_step = make_pso(dev, lib, @"cpml_h_step", msg, msg_sz);
    c->cpml_e_step = make_pso(dev, lib, @"cpml_e_step", msg, msg_sz);
    c->ade_e_step = make_pso(dev, lib, @"ade_e_step", msg, msg_sz);
    c->dft_build_phasors = make_pso(dev, lib, @"dft_build_phasors", msg, msg_sz);
    c->dft_accum_z = make_pso(dev, lib, @"dft_accum_z", msg, msg_sz);
    c->dft_accum_gen = make_pso(dev, lib, @"dft_accum_gen", msg, msg_sz);
    c->poynting_pass1 = make_pso(dev, lib, @"poynting_pass1", msg, msg_sz);
    c->poynting_reduce = make_pso(dev, lib, @"poynting_reduce", msg, msg_sz);

    if (c->dummy_ro == nil || c->yee_h_step == nil || c->yee_e_step == nil ||
        c->cpml_h_step == nil || c->cpml_e_step == nil ||
        c->ade_e_step == nil || c->dft_build_phasors == nil ||
        c->dft_accum_z == nil || c->dft_accum_gen == nil ||
        c->poynting_pass1 == nil || c->poynting_reduce == nil) {
        clear_em_cache(c);
        free(c);
        return BM_ERR_METAL;
    }

    pthread_mutex_lock(&g_em_cache_lock);
    for (em_gpu_cache *it = g_em_caches; it != NULL; it = it->next) {
        if (it->dev == dev) {
            *out = it;
            pthread_mutex_unlock(&g_em_cache_lock);
            clear_em_cache(c);
            free(c);
            return BM_OK;
        }
    }
    c->next = g_em_caches;
    g_em_caches = c;
    *out = c;
    pthread_mutex_unlock(&g_em_cache_lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers!)
// ---------------------------------------------------------------------------

#define EM_PRIV_SLOTS 2

enum {
    EM_SC_PHASORS = 0,
    EM_SC_PARTIALS = 1
};

@interface BmEmScratch : NSObject {
  @public
    id<MTLBuffer> _priv[EM_PRIV_SLOTS];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmEmScratch
@end

static int ensure_priv(BmEmScratch *sc, id<MTLDevice> dev, int slot,
                       size_t bytes)
{
    if (bytes > EM_MAX_SCRATCH_BYTES) {
        return 0;
    }
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_priv[slot] == nil || sc->_priv[slot].length < need) {
        sc->_priv[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModePrivate];
    }
    return sc->_priv[slot] != nil;
}

@interface BmEmScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmEmScratch *> *_slots;
}
- (BmEmScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmEmScratch *)sc;
@end

@implementation BmEmScratchPool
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
- (BmEmScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmEmScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmEmScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmEmScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}
- (void)recycle:(BmEmScratch *)sc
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
    EM_OP_FDTD = 0,
    EM_OP_CPML = 1,
    EM_OP_ADE = 2,
    EM_OP_DFT = 3,
    EM_OP_POYNTING = 4,
    EM_OP_COUNT = 5
};

typedef struct em_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t early_streak;
    uint32_t recal;
    uint32_t analytical_pending;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} em_hetero_state;

struct bm_gpu_em {
    bm_em_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    em_gpu_cache *cache;
    BmEmScratch *sync_scratch;
    BmEmScratchPool *encode_pool;
    float user_split_frac;
    em_hetero_state hetero[EM_OP_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_em *ctx, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + EM_GPU_SPIN_TIMEOUT_NS;
    while (ctx->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_em *ctx, id<MTLCommandBuffer> cb,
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
    if (*slot <= 0.0 || cur > (*slot) * EM_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = EM_HETERO_RATE_WEIGHT * cur +
                (1.0 - EM_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > EM_HETERO_OH_CAP_NS) {
        return;
    }
    if (*slot <= 0.0 || (double)ns * EM_HETERO_SNAP_RATIO < *slot) {
        *slot = (double)ns;
    } else {
        *slot = EM_HETERO_RATE_WEIGHT * (double)ns +
                (1.0 - EM_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_em *ctx, int op, uint64_t key)
{
    if (ctx->user_split_frac > 0.0f) {
        return 0;
    }
    em_hetero_state *tr = &ctx->hetero[op];
    return (tr->key != key || tr->calls < EM_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_em *ctx, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (ctx->user_split_frac > 0.0f) {
        double f = (double)ctx->user_split_frac;
        if (f < 0.001) {
            f = 0.001;
        }
        if (f > 0.999) {
            f = 0.999;
        }
        return f;
    }
    em_hetero_state *tr = &ctx->hetero[op];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->early_streak = 0u;
        tr->recal = 0u;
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
        if (f < EM_HETERO_MIN_FRAC) {
            f = EM_HETERO_MIN_FRAC;
        }
        if (f > EM_HETERO_MAX_FRAC) {
            f = EM_HETERO_MAX_FRAC;
        }
        if (fabs(f - tr->gpu_frac) > EM_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    return tr->gpu_frac;
}

static void hetero_record(bm_gpu_em *ctx, int op, uint64_t key, double gpu_work,
                          double cpu_work, uint64_t commit_uptime_ns,
                          id<MTLCommandBuffer> cb, uint64_t cpu_dur_ns,
                          uint64_t gpu_wall_ns, int used_wait_ts, int gpu_early)
{
    if (ctx->user_split_frac > 0.0f) {
        return;
    }
    em_hetero_state *tr = &ctx->hetero[op];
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
            update_rate(&tr->gpu_rate, gpu_work, ge - gs);
            const uint64_t launch_ns =
                (gs > commit_uptime_ns) ? (gs - commit_uptime_ns) : 0ull;
            if (launch_ns > 0ull) {
                update_latency(&tr->gpu_launch_ns, launch_ns);
            }
            tr->analytical_pending = 1u;
        }
    } else if (gpu_early) {
        tr->early_streak++;
        if (tr->gpu_frac < EM_HETERO_MAX_FRAC - 0.002) {
            double step = 0.25 * (1.0 - tr->gpu_frac);
            if (step < 0.005) {
                step = 0.005;
            }
            if (step > 0.04) {
                step = 0.04;
            }
            double nf = tr->gpu_frac + step;
            if (nf > EM_HETERO_MAX_FRAC) {
                nf = EM_HETERO_MAX_FRAC;
            }
            tr->gpu_frac = nf;
        }
    } else if (gpu_wall_ns > 0ull && cpu_dur_ns > 0ull) {
        tr->early_streak = 0u;
        const double diff = (double)gpu_wall_ns - (double)cpu_dur_ns;
        const double scale =
            (double)(gpu_wall_ns > cpu_dur_ns ? gpu_wall_ns : cpu_dur_ns);
        if (tr->gpu_frac <= EM_HETERO_MIN_FRAC + 1e-6 && tr->cpu_rate > 0.0 &&
            (double)gpu_wall_ns > (total_work / tr->cpu_rate) * 1.03) {
            tr->gpu_frac = 0.0;
        } else if (scale > 0.0 && diff > 0.04 * scale) {
            double rem = 1.0 - tr->gpu_frac;
            if (rem < 0.015) {
                rem = 0.015;
            }
            double step = -0.35 * rem * (diff / scale);
            if (step < -0.06) {
                step = -0.06;
            }
            double nf = tr->gpu_frac + step;
            if (nf < EM_HETERO_MIN_FRAC) {
                nf = EM_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = nf;
        }
    }
}

// ---------------------------------------------------------------------------
// Strict 128B Cache-Line-Disjoint Hetero Split Planners
// ---------------------------------------------------------------------------
// Single-CB fused H+E Yee split:
//   Case A (all_aligned):
//     GPU runs H[0, gz) + E[seam, gz) in ONE CB;
//     CPU concurrently runs H[gz, nz) + E[gz + seam, nz);
//     Post-join CPU fills E[0, seam) and E[gz, gz + seam).
//   Case B (!all_aligned, odd multi-plane volumes):
//     GPU runs H[z_lo, gz) + E[z_lo + 1, gz) in ONE CB;
//     CPU concurrently runs H[gz + g, z_hi) + E[gz + g + 1, z_hi);
//     Post-join CPU fills H seams ([0, z_lo), [gz, gz + g), [z_hi, nz)),
//     then fills E seams ([0, z_lo + 1), [gz, gz + g + 1), [z_hi, nz)).

typedef struct em_yee_split {
    int can_split;
    int case_b;
    uint32_t gpu_h0, gpu_h1;
    uint32_t gpu_e0, gpu_e1;
    uint32_t cpu_h0, cpu_h1;
    uint32_t cpu_e0, cpu_e1;
    uint32_t z_lo, gz, g, z_hi;
} em_yee_split;

static em_yee_split plan_fused_he_split(uint32_t nz, uint64_t step,
                                        uint64_t guard_g, int all_aligned,
                                        uint32_t min_edge_z, double frac)
{
    em_yee_split sp;
    memset(&sp, 0, sizeof sp);
    if (nz < 4u || frac <= 0.0 || frac >= 1.0 || step == 0ull) {
        return sp;
    }
    const uint64_t g64 = guard_g < 1ull ? 1ull : guard_g;
    if (g64 >= (uint64_t)nz) {
        return sp;
    }
    const uint32_t g = (uint32_t)g64;

    if (all_aligned) {
        uint64_t min_lo = g64 + 1ull;
        if ((uint64_t)min_edge_z > min_lo) {
            min_lo = (uint64_t)min_edge_z;
        }
        uint64_t min_gz = ((min_lo + step - 1ull) / step) * step;
        if (min_gz < step) {
            min_gz = step;
        }
        uint64_t min_hi = g64 + 1ull;
        if ((uint64_t)min_edge_z > min_hi) {
            min_hi = (uint64_t)min_edge_z;
        }
        if ((uint64_t)nz <= min_hi) {
            return sp;
        }
        uint64_t max_gz = (((uint64_t)nz - min_hi) / step) * step;
        if (min_gz > max_gz) {
            return sp;
        }
        uint64_t raw = (uint64_t)llround(frac * (double)nz);
        uint64_t gz = ((raw + step / 2ull) / step) * step;
        if (gz < min_gz) {
            gz = min_gz;
        }
        if (gz > max_gz) {
            gz = max_gz;
        }
        sp.can_split = 1;
        sp.case_b = 0;
        sp.z_lo = 0u;
        sp.gz = (uint32_t)gz;
        sp.g = g;
        sp.z_hi = nz;
        sp.gpu_h0 = 0u;
        sp.gpu_h1 = (uint32_t)gz;
        sp.gpu_e0 = g;
        sp.gpu_e1 = (uint32_t)gz;
        sp.cpu_h0 = (uint32_t)gz;
        sp.cpu_h1 = nz;
        sp.cpu_e0 = (uint32_t)gz + g;
        sp.cpu_e1 = nz;
        return sp;
    }

    // Case B: odd multi-plane volume. Reserve >= 128B guard slabs at 0 & seam
    // (and keep z-PML outside concurrent range when min_edge_z > 0).
    const uint32_t z_lo = (min_edge_z > g) ? min_edge_z : g;
    if (nz <= min_edge_z) {
        return sp;
    }
    const uint32_t z_hi = nz - min_edge_z;
    if (z_hi <= z_lo || (uint64_t)(z_hi - z_lo) < (uint64_t)g + 4ull) {
        return sp;
    }
    const uint32_t avail = (z_hi - z_lo) - g;
    uint32_t g_cnt = (uint32_t)llround(frac * (double)avail);
    if (g_cnt < 2u) {
        g_cnt = 2u;
    }
    if (g_cnt > avail - 2u) {
        g_cnt = avail - 2u;
    }
    const uint32_t gz = z_lo + g_cnt;
    sp.can_split = 1;
    sp.case_b = 1;
    sp.z_lo = z_lo;
    sp.gz = gz;
    sp.g = g;
    sp.z_hi = z_hi;
    sp.gpu_h0 = z_lo;
    sp.gpu_h1 = gz;
    sp.gpu_e0 = z_lo + 1u;
    sp.gpu_e1 = gz;
    sp.cpu_h0 = gz + g;
    sp.cpu_h1 = z_hi;
    sp.cpu_e0 = gz + g + 1u;
    sp.cpu_e1 = z_hi;
    return sp;
}

typedef struct em_slab_split {
    int can_split;
    uint32_t gpu_0, gpu_1;
    uint32_t cpu_0, cpu_1;
    uint32_t guard;
} em_slab_split;

static em_slab_split plan_slab_split(uint64_t plane_bytes, uint32_t total,
                                     uint32_t channels, double frac)
{
    em_slab_split sp;
    memset(&sp, 0, sizeof sp);
    if (total < 2u || frac <= 0.0 || frac >= 1.0 || plane_bytes == 0ull) {
        return sp;
    }
    const uint64_t vol_bytes = plane_bytes * (uint64_t)total;
    if (channels <= 1u || (vol_bytes & 127ull) == 0ull) {
        const uint64_t step = cacheline_step_u64(plane_bytes);
        if ((uint64_t)total < 2ull * step) {
            return sp;
        }
        const uint64_t max_gpu = (((uint64_t)total - step) / step) * step;
        if (max_gpu < step) {
            return sp;
        }
        uint64_t raw = (uint64_t)llround(frac * (double)total);
        uint64_t g = ((raw + step / 2ull) / step) * step;
        if (g < step) {
            g = step;
        }
        if (g > max_gpu) {
            g = max_gpu;
        }
        sp.can_split = 1;
        sp.gpu_0 = 0u;
        sp.gpu_1 = (uint32_t)g;
        sp.cpu_0 = (uint32_t)g;
        sp.cpu_1 = total;
        sp.guard = 0u;
        return sp;
    }
    const uint64_t g64 = (128ull + plane_bytes - 1ull) / plane_bytes;
    if (g64 > (uint64_t)total || (uint64_t)total < 2ull * g64 + 2ull) {
        return sp;
    }
    const uint32_t g = (uint32_t)g64;
    const uint32_t avail = total - 2u * g;
    uint32_t g_cnt = (uint32_t)llround(frac * (double)avail);
    if (g_cnt < 1u) {
        g_cnt = 1u;
    }
    if (g_cnt >= avail) {
        g_cnt = avail - 1u;
    }
    sp.can_split = 1;
    sp.gpu_0 = g;
    sp.gpu_1 = g + g_cnt;
    sp.cpu_0 = g + g_cnt + g;
    sp.cpu_1 = total;
    sp.guard = g;
    return sp;
}

// ---------------------------------------------------------------------------
// Lifecycle API
// ---------------------------------------------------------------------------

bm_status bm_gpu_em_create(void *device, void *queue, bm_em_mode mode,
                           bm_gpu_em **out, char *message,
                           size_t message_size)
{
    if (message != NULL && message_size > 0u) {
        message[0] = '\0';
    }
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_em_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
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
        }
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size, "failed to create Metal queue");
                return BM_ERR_METAL;
            }
        }
        em_gpu_cache *cache = NULL;
        bm_status st = get_or_build_cache(dev, &cache, message, message_size);
        if (st != BM_OK) {
            return st;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmEmScratch *sync_sc = [[BmEmScratch alloc] init];
        BmEmScratchPool *pool = [[BmEmScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size, "failed to allocate Metal sync state");
            return BM_ERR_METAL;
        }
        bm_gpu_em *ctx = (bm_gpu_em *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "out of host memory");
            return BM_ERR_MEMORY;
        }
        ctx->mode = mode;
        ctx->dev = dev;
        ctx->queue = q;
        ctx->event = ev;
        ctx->signal = 0ull;
        ctx->cache = cache;
        ctx->sync_scratch = sync_sc;
        ctx->encode_pool = pool;
        ctx->user_split_frac = 0.0f;
        pthread_mutex_init(&ctx->lock, NULL);
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_em_free(bm_gpu_em *ctx)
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

bm_status bm_gpu_em_set_split(bm_gpu_em *ctx, float gpu_frac)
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
// Dispatch & Internal Encoding Helpers (All Validation BEFORE Encoder!)
// ---------------------------------------------------------------------------

static bm_status check_pso_tg(id<MTLComputePipelineState> pso, NSUInteger need)
{
    if (pso == nil || pso.maxTotalThreadsPerThreadgroup < need) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static inline uint32_t choose_poynting_ntg(uint64_t pix)
{
    uint64_t n = (pix + 1023ull) / 1024ull;
    if (n < 1ull) {
        n = 1ull;
    }
    if (n > EM_POYNTING_MAX_NTG) {
        n = EM_POYNTING_MAX_NTG;
    }
    return (uint32_t)n;
}

static void encode_yee_h_range(id<MTLComputeCommandEncoder> enc,
                               em_gpu_cache *cache, const bm_em_fdtd_desc *desc,
                               id<MTLBuffer> e_b, size_t e_off,
                               id<MTLBuffer> h_b, size_t h_off,
                               id<MTLBuffer> mat_h, size_t mat_h_off,
                               uint32_t z_start, uint32_t z_end)
{
    if (z_start >= z_end) {
        return;
    }
    gpu_yee_params P = {desc->nx,
                        desc->ny,
                        desc->nz,
                        z_start,
                        z_end,
                        desc->bc == BM_EM_BC_PERIODIC ? 1u : 0u,
                        (uint32_t)desc->h_mat_mode,
                        0u,
                        1.0f / desc->dx,
                        1.0f / desc->dy,
                        1.0f / desc->dz,
                        desc->da,
                        desc->db,
                        0u};
    [enc setComputePipelineState:cache->yee_h_step];
    [enc setBuffer:e_b offset:e_off atIndex:0];
    [enc setBuffer:h_b offset:h_off atIndex:1];
    [enc setBuffer:(mat_h != nil ? mat_h : cache->dummy_ro)
            offset:(mat_h != nil ? mat_h_off : 0u)
           atIndex:2];
    [enc setBytes:&P length:sizeof P atIndex:3];
    const NSUInteger gx = (desc->nx + 31u) / 32u;
    const NSUInteger gy = (desc->ny + 3u) / 4u;
    const NSUInteger gz = ((z_end - z_start) + EM_Z_CHUNK - 1u) / EM_Z_CHUNK;
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
        threadsPerThreadgroup:MTLSizeMake(32u, 4u, 1u)];
}

static void encode_yee_e_range(id<MTLComputeCommandEncoder> enc,
                               em_gpu_cache *cache, const bm_em_fdtd_desc *desc,
                               id<MTLBuffer> e_b, size_t e_off,
                               id<MTLBuffer> h_b, size_t h_off,
                               id<MTLBuffer> mat_e, size_t mat_e_off,
                               id<MTLBuffer> j_b, size_t j_off,
                               uint32_t z_start, uint32_t z_end)
{
    if (z_start >= z_end) {
        return;
    }
    uint32_t sf = 0u;
    if (j_b != nil) {
        sf |= 1u;
        if (desc->src_mode == BM_EM_SRC_HARD) {
            sf |= 2u;
        }
    }
    gpu_yee_params P = {desc->nx,
                        desc->ny,
                        desc->nz,
                        z_start,
                        z_end,
                        desc->bc == BM_EM_BC_PERIODIC ? 1u : 0u,
                        (uint32_t)desc->e_mat_mode,
                        sf,
                        1.0f / desc->dx,
                        1.0f / desc->dy,
                        1.0f / desc->dz,
                        desc->ca,
                        desc->cb,
                        0u};
    [enc setComputePipelineState:cache->yee_e_step];
    [enc setBuffer:e_b offset:e_off atIndex:0];
    [enc setBuffer:h_b offset:h_off atIndex:1];
    [enc setBuffer:(mat_e != nil ? mat_e : cache->dummy_ro)
            offset:(mat_e != nil ? mat_e_off : 0u)
           atIndex:2];
    [enc setBuffer:(j_b != nil ? j_b : cache->dummy_ro)
            offset:(j_b != nil ? j_off : 0u)
           atIndex:3];
    [enc setBytes:&P length:sizeof P atIndex:4];
    const NSUInteger gx = (desc->nx + 31u) / 32u;
    const NSUInteger gy = (desc->ny + 3u) / 4u;
    const NSUInteger gz = ((z_end - z_start) + EM_Z_CHUNK - 1u) / EM_Z_CHUNK;
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
        threadsPerThreadgroup:MTLSizeMake(32u, 4u, 1u)];
}

static void encode_cpml_h_range(id<MTLComputeCommandEncoder> enc,
                                em_gpu_cache *cache,
                                const bm_em_cpml_desc *desc,
                                const bm_em_cpml_layout *L, id<MTLBuffer> e_b,
                                size_t e_off, id<MTLBuffer> h_b, size_t h_off,
                                id<MTLBuffer> mat_h, size_t mat_h_off,
                                id<MTLBuffer> psi_b, size_t psi_off,
                                id<MTLBuffer> cf_b, size_t cf_off,
                                uint32_t z_start, uint32_t z_end)
{
    if (z_start >= z_end) {
        return;
    }
    const bm_em_fdtd_desc *D = &desc->fdtd;
    gpu_cpml_params P = {D->nx,
                         D->ny,
                         D->nz,
                         z_start,
                         z_end,
                         desc->pml_x,
                         desc->pml_y,
                         desc->pml_z,
                         (uint32_t)D->h_mat_mode,
                         0u,
                         1.0f / D->dx,
                         1.0f / D->dy,
                         1.0f / D->dz,
                         D->da,
                         D->db,
                         0u,
                         (uint64_t)L->x_off_floats,
                         (uint64_t)L->y_off_floats,
                         (uint64_t)L->z_off_floats,
                         (uint64_t)L->x_comp_floats,
                         (uint64_t)L->y_comp_floats,
                         (uint64_t)L->z_comp_floats};
    [enc setComputePipelineState:cache->cpml_h_step];
    [enc setBuffer:e_b offset:e_off atIndex:0];
    [enc setBuffer:h_b offset:h_off atIndex:1];
    [enc setBuffer:(mat_h != nil ? mat_h : cache->dummy_ro)
            offset:(mat_h != nil ? mat_h_off : 0u)
           atIndex:2];
    [enc setBuffer:psi_b offset:psi_off atIndex:3];
    [enc setBuffer:cf_b offset:cf_off atIndex:4];
    [enc setBytes:&P length:sizeof P atIndex:5];
    const NSUInteger gx = (D->nx + 31u) / 32u;
    const NSUInteger gy = (D->ny + 3u) / 4u;
    const NSUInteger gz = ((z_end - z_start) + EM_Z_CHUNK - 1u) / EM_Z_CHUNK;
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
        threadsPerThreadgroup:MTLSizeMake(32u, 4u, 1u)];
}

static void encode_cpml_e_range(id<MTLComputeCommandEncoder> enc,
                                em_gpu_cache *cache,
                                const bm_em_cpml_desc *desc,
                                const bm_em_cpml_layout *L, id<MTLBuffer> e_b,
                                size_t e_off, id<MTLBuffer> h_b, size_t h_off,
                                id<MTLBuffer> mat_e, size_t mat_e_off,
                                id<MTLBuffer> j_b, size_t j_off,
                                id<MTLBuffer> psi_b, size_t psi_off,
                                id<MTLBuffer> cf_b, size_t cf_off,
                                uint32_t z_start, uint32_t z_end)
{
    if (z_start >= z_end) {
        return;
    }
    const bm_em_fdtd_desc *D = &desc->fdtd;
    uint32_t sf = 0u;
    if (j_b != nil) {
        sf |= 1u;
        if (D->src_mode == BM_EM_SRC_HARD) {
            sf |= 2u;
        }
    }
    gpu_cpml_params P = {D->nx,
                         D->ny,
                         D->nz,
                         z_start,
                         z_end,
                         desc->pml_x,
                         desc->pml_y,
                         desc->pml_z,
                         (uint32_t)D->e_mat_mode,
                         sf,
                         1.0f / D->dx,
                         1.0f / D->dy,
                         1.0f / D->dz,
                         D->ca,
                         D->cb,
                         0u,
                         (uint64_t)L->x_off_floats,
                         (uint64_t)L->y_off_floats,
                         (uint64_t)L->z_off_floats,
                         (uint64_t)L->x_comp_floats,
                         (uint64_t)L->y_comp_floats,
                         (uint64_t)L->z_comp_floats};
    [enc setComputePipelineState:cache->cpml_e_step];
    [enc setBuffer:e_b offset:e_off atIndex:0];
    [enc setBuffer:h_b offset:h_off atIndex:1];
    [enc setBuffer:(mat_e != nil ? mat_e : cache->dummy_ro)
            offset:(mat_e != nil ? mat_e_off : 0u)
           atIndex:2];
    [enc setBuffer:(j_b != nil ? j_b : cache->dummy_ro)
            offset:(j_b != nil ? j_off : 0u)
           atIndex:3];
    [enc setBuffer:psi_b offset:psi_off atIndex:4];
    [enc setBuffer:cf_b offset:cf_off atIndex:5];
    [enc setBytes:&P length:sizeof P atIndex:6];
    const NSUInteger gx = (D->nx + 31u) / 32u;
    const NSUInteger gy = (D->ny + 3u) / 4u;
    const NSUInteger gz = ((z_end - z_start) + EM_Z_CHUNK - 1u) / EM_Z_CHUNK;
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
        threadsPerThreadgroup:MTLSizeMake(32u, 4u, 1u)];
}

static void encode_ade_e_range(id<MTLComputeCommandEncoder> enc,
                               em_gpu_cache *cache, const bm_em_ade_desc *desc,
                               const bm_em_ade_coeffs *C, id<MTLBuffer> e_b,
                               size_t e_off, id<MTLBuffer> h_b, size_t h_off,
                               id<MTLBuffer> mat_e, size_t mat_e_off,
                               id<MTLBuffer> j_b, size_t j_off,
                               id<MTLBuffer> st_b, size_t st_off,
                               id<MTLBuffer> mask_b, size_t mask_off,
                               uint32_t z_start, uint32_t z_end)
{
    if (z_start >= z_end) {
        return;
    }
    const bm_em_fdtd_desc *D = &desc->fdtd;
    uint32_t sf = 0u;
    if (j_b != nil) {
        sf |= 1u;
        if (D->src_mode == BM_EM_SRC_HARD) {
            sf |= 2u;
        }
    }
    if (mask_b != nil) {
        sf |= 4u;
    }
    gpu_ade_params P;
    memset(&P, 0, sizeof P);
    P.nx = D->nx;
    P.ny = D->ny;
    P.nz = D->nz;
    P.z_start = z_start;
    P.z_end = z_end;
    P.bc = D->bc == BM_EM_BC_PERIODIC ? 1u : 0u;
    P.mat_mode = (uint32_t)D->e_mat_mode;
    P.src_flags = sf;
    P.x0 = desc->x0;
    P.x1 = desc->x1;
    P.y0 = desc->y0;
    P.y1 = desc->y1;
    P.z0 = desc->z0;
    P.z1 = desc->z1;
    P.n_poles = C->n_poles;
    P.inv_dx = 1.0f / D->dx;
    P.inv_dy = 1.0f / D->dy;
    P.inv_dz = 1.0f / D->dz;
    P.a_def = D->ca;
    P.b_def = D->cb;
    P.ca_ade = C->ca_ade;
    P.cb_ade = C->cb_ade;
    P.dt_half = C->dt_half;
    for (uint32_t p = 0u; p < C->n_poles; p++) {
        P.is_lorentz[p] = C->is_lorentz[p];
        P.plane_off[p] = C->plane_off[p];
        P.kp[p] = C->kp[p];
        P.gp[p] = C->gp[p];
        P.bp[p] = C->bp[p];
    }
    [enc setComputePipelineState:cache->ade_e_step];
    [enc setBuffer:e_b offset:e_off atIndex:0];
    [enc setBuffer:h_b offset:h_off atIndex:1];
    [enc setBuffer:(mat_e != nil ? mat_e : cache->dummy_ro)
            offset:(mat_e != nil ? mat_e_off : 0u)
           atIndex:2];
    [enc setBuffer:(j_b != nil ? j_b : cache->dummy_ro)
            offset:(j_b != nil ? j_off : 0u)
           atIndex:3];
    [enc setBuffer:st_b offset:st_off atIndex:4];
    [enc setBuffer:(mask_b != nil ? mask_b : cache->dummy_ro)
            offset:(mask_b != nil ? mask_off : 0u)
           atIndex:5];
    [enc setBytes:&P length:sizeof P atIndex:6];
    const NSUInteger gx = (D->nx + 31u) / 32u;
    const NSUInteger gy = (D->ny + 3u) / 4u;
    const NSUInteger gz = ((z_end - z_start) + EM_Z_CHUNK - 1u) / EM_Z_CHUNK;
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
        threadsPerThreadgroup:MTLSizeMake(32u, 4u, 1u)];
}

static void encode_dft_frange(id<MTLComputeCommandEncoder> enc,
                              em_gpu_cache *cache, const bm_em_dft_desc *desc,
                              id<MTLBuffer> e_b, size_t e_off,
                              id<MTLBuffer> h_b, size_t h_off,
                              id<MTLBuffer> freqs_b, size_t freqs_off,
                              id<MTLBuffer> ph_b, id<MTLBuffer> dft_re_b,
                              size_t dft_re_off, id<MTLBuffer> dft_im_b,
                              size_t dft_im_off, uint32_t f_start,
                              uint32_t f_end)
{
    if (f_start >= f_end) {
        return;
    }
    const uint32_t f_cnt = f_end - f_start;
    gpu_dft_params P = {desc->nx,
                        desc->ny,
                        desc->nz,
                        (uint32_t)desc->normal_axis,
                        desc->slice_idx,
                        desc->u0,
                        desc->v0,
                        desc->width,
                        desc->height,
                        desc->n_freqs,
                        f_start,
                        f_end,
                        desc->step_start,
                        desc->n_steps,
                        desc->zero_init ? 1u : 0u,
                        desc->dt,
                        desc->h_time_shift,
                        0u};
    // 1. Build phasors in private scratch
    [enc setComputePipelineState:cache->dft_build_phasors];
    [enc setBuffer:freqs_b offset:freqs_off atIndex:0];
    [enc setBuffer:ph_b offset:0u atIndex:1];
    [enc setBytes:&P length:sizeof P atIndex:2];
    {
        NSUInteger tx = desc->n_steps >= 16u ? 16u : desc->n_steps;
        NSUInteger ty = f_cnt >= 16u ? 16u : f_cnt;
        NSUInteger max_t = cache->dft_build_phasors.maxTotalThreadsPerThreadgroup;
        while (tx * ty > max_t && ty > 1u) {
            ty >>= 1;
        }
        [enc dispatchThreads:MTLSizeMake(desc->n_steps, f_cnt, 1u)
            threadsPerThreadgroup:MTLSizeMake(tx > 0u ? tx : 1u,
                                              ty > 0u ? ty : 1u, 1u)];
    }

    // 2. Accumulate DFT
    if (desc->normal_axis == BM_EM_AXIS_Z) {
        const uint32_t n_ft = (f_cnt + 3u) >> 2u;
        const uint64_t mon_plane = (uint64_t)desc->width * desc->height;
        const NSUInteger gx = (NSUInteger)((mon_plane + 127ull) / 128ull);
        [enc setComputePipelineState:cache->dft_accum_z];
        [enc setBuffer:e_b offset:e_off atIndex:0];
        [enc setBuffer:h_b offset:h_off atIndex:1];
        [enc setBuffer:ph_b offset:0u atIndex:2];
        [enc setBuffer:dft_re_b offset:dft_re_off atIndex:3];
        [enc setBuffer:dft_im_b offset:dft_im_off atIndex:4];
        [enc setBytes:&P length:sizeof P atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(gx, 1u, 6u * n_ft)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:cache->dft_accum_gen];
        [enc setBuffer:e_b offset:e_off atIndex:0];
        [enc setBuffer:h_b offset:h_off atIndex:1];
        [enc setBuffer:ph_b offset:0u atIndex:2];
        [enc setBuffer:dft_re_b offset:dft_re_off atIndex:3];
        [enc setBuffer:dft_im_b offset:dft_im_off atIndex:4];
        [enc setBytes:&P length:sizeof P atIndex:5];
        NSUInteger tx = desc->width >= 16u ? 16u : desc->width;
        NSUInteger ty = desc->height >= 8u ? 8u : desc->height;
        NSUInteger max_t = cache->dft_accum_gen.maxTotalThreadsPerThreadgroup;
        while (tx * ty > max_t && ty > 1u) {
            ty >>= 1;
        }
        while (tx * ty > max_t && tx > 1u) {
            tx >>= 1;
        }
        [enc dispatchThreads:MTLSizeMake(desc->width, desc->height, f_cnt)
            threadsPerThreadgroup:MTLSizeMake(tx > 0u ? tx : 1u,
                                              ty > 0u ? ty : 1u, 1u)];
    }
}

static void encode_poynting_frange(id<MTLComputeCommandEncoder> enc,
                                   em_gpu_cache *cache,
                                   const bm_em_poynting_desc *desc,
                                   id<MTLBuffer> dft_re_b, size_t dft_re_off,
                                   id<MTLBuffer> dft_im_b, size_t dft_im_off,
                                   id<MTLBuffer> s_out_b, size_t s_out_off,
                                   id<MTLBuffer> flux_b, size_t flux_off,
                                   id<MTLBuffer> partials_b, uint32_t f_start,
                                   uint32_t f_end)
{
    if (f_start >= f_end) {
        return;
    }
    const uint32_t f_cnt = f_end - f_start;
    const uint64_t pix = (uint64_t)desc->width * desc->height;
    const uint32_t n_tg = choose_poynting_ntg(pix);
    gpu_poynting_params P = {desc->width,
                             desc->height,
                             desc->n_freqs,
                             f_start,
                             f_end,
                             (uint32_t)desc->normal_axis,
                             n_tg,
                             desc->normal_sign * desc->cell_area};
    [enc setComputePipelineState:cache->poynting_pass1];
    [enc setBuffer:dft_re_b offset:dft_re_off atIndex:0];
    [enc setBuffer:dft_im_b offset:dft_im_off atIndex:1];
    [enc setBuffer:s_out_b offset:s_out_off atIndex:2];
    [enc setBuffer:partials_b offset:0u atIndex:3];
    [enc setBytes:&P length:sizeof P atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, f_cnt, 1u)
        threadsPerThreadgroup:MTLSizeMake(EM_POYNTING_TG, 1u, 1u)];

    [enc setComputePipelineState:cache->poynting_reduce];
    [enc setBuffer:partials_b offset:0u atIndex:0];
    [enc setBuffer:flux_b offset:flux_off atIndex:1];
    [enc setBytes:&P length:sizeof P atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(f_cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EM_POYNTING_TG, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// Public Composable Single-Command-Buffer _encode APIs
// (Validate ALL bounds, overlaps, TG limits & pre-alloc scratch BEFORE encoder)
// ---------------------------------------------------------------------------

bm_status bm_gpu_em_fdtd_step_f32_encode(
    bm_gpu_em *ctx, void *cb_ptr, const bm_em_fdtd_desc *desc, void *e_ptr,
    size_t e_off, void *h_ptr, size_t h_off, void *mat_e_ptr, size_t mat_e_off,
    void *mat_h_ptr, size_t mat_h_off, void *j_ptr, size_t j_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_em_fdtd_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> e_b = (__bridge id<MTLBuffer>)e_ptr;
        id<MTLBuffer> h_b = (__bridge id<MTLBuffer>)h_ptr;
        id<MTLBuffer> mat_e = (__bridge id<MTLBuffer>)mat_e_ptr;
        id<MTLBuffer> mat_h = (__bridge id<MTLBuffer>)mat_h_ptr;
        id<MTLBuffer> j_b = (__bridge id<MTLBuffer>)j_ptr;

        if ((desc->e_mat_mode == BM_EM_MAT_UNIFORM && mat_e != nil) ||
            (desc->e_mat_mode != BM_EM_MAT_UNIFORM && mat_e == nil) ||
            (desc->h_mat_mode == BM_EM_MAT_UNIFORM && mat_h != nil) ||
            (desc->h_mat_mode != BM_EM_MAT_UNIFORM && mat_h == nil)) {
            return BM_ERR_ARG;
        }
        const size_t f_bytes = bm_em_field_bytes(desc->nx, desc->ny, desc->nz);
        const size_t me_bytes =
            bm_em_mat_bytes(desc->nx, desc->ny, desc->nz, desc->e_mat_mode);
        const size_t mh_bytes =
            bm_em_mat_bytes(desc->nx, desc->ny, desc->nz, desc->h_mat_mode);
        if (!check_range(e_b, e_off, f_bytes, 4u) ||
            !check_range(h_b, h_off, f_bytes, 4u) ||
            (mat_e != nil && !check_range(mat_e, mat_e_off, me_bytes, 4u)) ||
            (mat_h != nil && !check_range(mat_h, mat_h_off, mh_bytes, 4u)) ||
            (j_b != nil && !check_range(j_b, j_off, f_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(e_b, e_off, f_bytes, h_b, h_off, f_bytes) ||
            bufs_overlap(e_b, e_off, f_bytes, mat_e, mat_e_off, me_bytes) ||
            bufs_overlap(e_b, e_off, f_bytes, mat_h, mat_h_off, mh_bytes) ||
            bufs_overlap(h_b, h_off, f_bytes, mat_e, mat_e_off, me_bytes) ||
            bufs_overlap(h_b, h_off, f_bytes, mat_h, mat_h_off, mh_bytes) ||
            (j_b != nil &&
             (bufs_overlap(e_b, e_off, f_bytes, j_b, j_off, f_bytes) ||
              bufs_overlap(h_b, h_off, f_bytes, j_b, j_off, f_bytes)))) {
            return BM_ERR_ARG;
        }
        if (check_pso_tg(ctx->cache->yee_h_step, 128u) != BM_OK ||
            check_pso_tg(ctx->cache->yee_e_step, 128u) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        for (uint32_t s = 0u; s < desc->n_steps; s++) {
            encode_yee_h_range(enc, ctx->cache, desc, e_b, e_off, h_b, h_off,
                               mat_h, mat_h_off, 0u, desc->nz);
            encode_yee_e_range(enc, ctx->cache, desc, e_b, e_off, h_b, h_off,
                               mat_e, mat_e_off, j_b, j_off, 0u, desc->nz);
        }
        [enc endEncoding];
        return BM_OK;
    }
}

bm_status bm_gpu_em_cpml_step_f32_encode(
    bm_gpu_em *ctx, void *cb_ptr, const bm_em_cpml_desc *desc, void *e_ptr,
    size_t e_off, void *h_ptr, size_t h_off, void *mat_e_ptr, size_t mat_e_off,
    void *mat_h_ptr, size_t mat_h_off, void *j_ptr, size_t j_off,
    void *psi_ptr, size_t psi_off, void *cf_ptr, size_t cf_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_em_cpml_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> e_b = (__bridge id<MTLBuffer>)e_ptr;
        id<MTLBuffer> h_b = (__bridge id<MTLBuffer>)h_ptr;
        id<MTLBuffer> mat_e = (__bridge id<MTLBuffer>)mat_e_ptr;
        id<MTLBuffer> mat_h = (__bridge id<MTLBuffer>)mat_h_ptr;
        id<MTLBuffer> j_b = (__bridge id<MTLBuffer>)j_ptr;
        id<MTLBuffer> psi_b = (__bridge id<MTLBuffer>)psi_ptr;
        id<MTLBuffer> cf_b = (__bridge id<MTLBuffer>)cf_ptr;

        const bm_em_fdtd_desc *D = &desc->fdtd;
        if ((D->e_mat_mode == BM_EM_MAT_UNIFORM && mat_e != nil) ||
            (D->e_mat_mode != BM_EM_MAT_UNIFORM && mat_e == nil) ||
            (D->h_mat_mode == BM_EM_MAT_UNIFORM && mat_h != nil) ||
            (D->h_mat_mode != BM_EM_MAT_UNIFORM && mat_h == nil)) {
            return BM_ERR_ARG;
        }
        bm_em_cpml_layout L;
        if (!bm_em_cpml_compute_layout(desc, &L)) {
            return BM_ERR_RANGE;
        }
        const size_t f_bytes = bm_em_field_bytes(D->nx, D->ny, D->nz);
        const size_t me_bytes =
            bm_em_mat_bytes(D->nx, D->ny, D->nz, D->e_mat_mode);
        const size_t mh_bytes =
            bm_em_mat_bytes(D->nx, D->ny, D->nz, D->h_mat_mode);
        const size_t psi_bytes = L.total_bytes;
        const size_t cf_bytes = bm_em_cpml_coeffs_bytes(desc);
        if (!check_range(e_b, e_off, f_bytes, 4u) ||
            !check_range(h_b, h_off, f_bytes, 4u) ||
            !check_range(psi_b, psi_off, psi_bytes, 4u) ||
            !check_range(cf_b, cf_off, cf_bytes, 4u) ||
            (mat_e != nil && !check_range(mat_e, mat_e_off, me_bytes, 4u)) ||
            (mat_h != nil && !check_range(mat_h, mat_h_off, mh_bytes, 4u)) ||
            (j_b != nil && !check_range(j_b, j_off, f_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[3] = {e_b, h_b, psi_b};
        const size_t o_offs[3] = {e_off, h_off, psi_off};
        const size_t o_lens[3] = {f_bytes, f_bytes, psi_bytes};
        for (int i = 0; i < 3; i++) {
            for (int k = i + 1; k < 3; k++) {
                if (bufs_overlap(outs[i], o_offs[i], o_lens[i], outs[k],
                                 o_offs[k], o_lens[k])) {
                    return BM_ERR_ARG;
                }
            }
            if (bufs_overlap(outs[i], o_offs[i], o_lens[i], mat_e, mat_e_off,
                             me_bytes) ||
                bufs_overlap(outs[i], o_offs[i], o_lens[i], mat_h, mat_h_off,
                             mh_bytes) ||
                bufs_overlap(outs[i], o_offs[i], o_lens[i], cf_b, cf_off,
                             cf_bytes) ||
                (j_b != nil && bufs_overlap(outs[i], o_offs[i], o_lens[i], j_b,
                                            j_off, f_bytes))) {
                return BM_ERR_ARG;
            }
        }
        if (check_pso_tg(ctx->cache->cpml_h_step, 128u) != BM_OK ||
            check_pso_tg(ctx->cache->cpml_e_step, 128u) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        for (uint32_t s = 0u; s < D->n_steps; s++) {
            encode_cpml_h_range(enc, ctx->cache, desc, &L, e_b, e_off, h_b,
                                h_off, mat_h, mat_h_off, psi_b, psi_off, cf_b,
                                cf_off, 0u, D->nz);
            encode_cpml_e_range(enc, ctx->cache, desc, &L, e_b, e_off, h_b,
                                h_off, mat_e, mat_e_off, j_b, j_off, psi_b,
                                psi_off, cf_b, cf_off, 0u, D->nz);
        }
        [enc endEncoding];
        return BM_OK;
    }
}

bm_status bm_gpu_em_ade_step_f32_encode(
    bm_gpu_em *ctx, void *cb_ptr, const bm_em_ade_desc *desc, void *e_ptr,
    size_t e_off, void *h_ptr, size_t h_off, void *mat_e_ptr, size_t mat_e_off,
    void *mat_h_ptr, size_t mat_h_off, void *j_ptr, size_t j_off,
    void *st_ptr, size_t st_off, void *mask_ptr, size_t mask_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_em_ade_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> e_b = (__bridge id<MTLBuffer>)e_ptr;
        id<MTLBuffer> h_b = (__bridge id<MTLBuffer>)h_ptr;
        id<MTLBuffer> mat_e = (__bridge id<MTLBuffer>)mat_e_ptr;
        id<MTLBuffer> mat_h = (__bridge id<MTLBuffer>)mat_h_ptr;
        id<MTLBuffer> j_b = (__bridge id<MTLBuffer>)j_ptr;
        id<MTLBuffer> st_b = (__bridge id<MTLBuffer>)st_ptr;
        id<MTLBuffer> mask_b = (__bridge id<MTLBuffer>)mask_ptr;

        const bm_em_fdtd_desc *D = &desc->fdtd;
        if ((D->e_mat_mode == BM_EM_MAT_UNIFORM && mat_e != nil) ||
            (D->e_mat_mode != BM_EM_MAT_UNIFORM && mat_e == nil) ||
            (D->h_mat_mode == BM_EM_MAT_UNIFORM && mat_h != nil) ||
            (D->h_mat_mode != BM_EM_MAT_UNIFORM && mat_h == nil)) {
            return BM_ERR_ARG;
        }
        const size_t f_bytes = bm_em_field_bytes(D->nx, D->ny, D->nz);
        const size_t me_bytes =
            bm_em_mat_bytes(D->nx, D->ny, D->nz, D->e_mat_mode);
        const size_t mh_bytes =
            bm_em_mat_bytes(D->nx, D->ny, D->nz, D->h_mat_mode);
        const size_t st_bytes = bm_em_ade_state_bytes(desc);
        const size_t mask_bytes = (size_t)(desc->x1 - desc->x0) *
                                  (size_t)(desc->y1 - desc->y0) *
                                  (size_t)(desc->z1 - desc->z0);
        if (!check_range(e_b, e_off, f_bytes, 4u) ||
            !check_range(h_b, h_off, f_bytes, 4u) ||
            !check_range(st_b, st_off, st_bytes, 4u) ||
            (mat_e != nil && !check_range(mat_e, mat_e_off, me_bytes, 4u)) ||
            (mat_h != nil && !check_range(mat_h, mat_h_off, mh_bytes, 4u)) ||
            (j_b != nil && !check_range(j_b, j_off, f_bytes, 4u)) ||
            (mask_b != nil && !check_range(mask_b, mask_off, mask_bytes, 1u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[3] = {e_b, h_b, st_b};
        const size_t o_offs[3] = {e_off, h_off, st_off};
        const size_t o_lens[3] = {f_bytes, f_bytes, st_bytes};
        for (int i = 0; i < 3; i++) {
            for (int k = i + 1; k < 3; k++) {
                if (bufs_overlap(outs[i], o_offs[i], o_lens[i], outs[k],
                                 o_offs[k], o_lens[k])) {
                    return BM_ERR_ARG;
                }
            }
            if (bufs_overlap(outs[i], o_offs[i], o_lens[i], mat_e, mat_e_off,
                             me_bytes) ||
                bufs_overlap(outs[i], o_offs[i], o_lens[i], mat_h, mat_h_off,
                             mh_bytes) ||
                (j_b != nil && bufs_overlap(outs[i], o_offs[i], o_lens[i], j_b,
                                            j_off, f_bytes)) ||
                (mask_b != nil && bufs_overlap(outs[i], o_offs[i], o_lens[i],
                                               mask_b, mask_off, mask_bytes))) {
                return BM_ERR_ARG;
            }
        }
        if (check_pso_tg(ctx->cache->yee_h_step, 128u) != BM_OK ||
            check_pso_tg(ctx->cache->ade_e_step, 128u) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
        bm_em_ade_coeffs C;
        bm_em_ade_precompute(desc, &C);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        for (uint32_t s = 0u; s < D->n_steps; s++) {
            encode_yee_h_range(enc, ctx->cache, D, e_b, e_off, h_b, h_off,
                               mat_h, mat_h_off, 0u, D->nz);
            encode_ade_e_range(enc, ctx->cache, desc, &C, e_b, e_off, h_b,
                               h_off, mat_e, mat_e_off, j_b, j_off, st_b,
                               st_off, mask_b, mask_off, 0u, D->nz);
        }
        [enc endEncoding];
        return BM_OK;
    }
}

bm_status bm_gpu_em_dft_accum_f32_encode(
    bm_gpu_em *ctx, void *cb_ptr, const bm_em_dft_desc *desc, void *e_ptr,
    size_t e_off, void *h_ptr, size_t h_off, void *freqs_ptr, size_t freqs_off,
    void *dft_re_ptr, size_t dft_re_off, void *dft_im_ptr, size_t dft_im_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_em_dft_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> e_b = (__bridge id<MTLBuffer>)e_ptr;
        id<MTLBuffer> h_b = (__bridge id<MTLBuffer>)h_ptr;
        id<MTLBuffer> freqs_b = (__bridge id<MTLBuffer>)freqs_ptr;
        id<MTLBuffer> dft_re_b = (__bridge id<MTLBuffer>)dft_re_ptr;
        id<MTLBuffer> dft_im_b = (__bridge id<MTLBuffer>)dft_im_ptr;

        const size_t f_bytes = bm_em_field_bytes(desc->nx, desc->ny, desc->nz);
        const size_t d_bytes = bm_em_dft_bytes(desc);
        const size_t fr_bytes = (size_t)desc->n_freqs * sizeof(float);
        if (!check_range(e_b, e_off, f_bytes, 4u) ||
            !check_range(h_b, h_off, f_bytes, 4u) ||
            !check_range(freqs_b, freqs_off, fr_bytes, 4u) ||
            !check_range(dft_re_b, dft_re_off, d_bytes, 4u) ||
            !check_range(dft_im_b, dft_im_off, d_bytes, 4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(dft_re_b, dft_re_off, d_bytes, dft_im_b, dft_im_off,
                         d_bytes) ||
            bufs_overlap(dft_re_b, dft_re_off, d_bytes, e_b, e_off, f_bytes) ||
            bufs_overlap(dft_re_b, dft_re_off, d_bytes, h_b, h_off, f_bytes) ||
            bufs_overlap(dft_re_b, dft_re_off, d_bytes, freqs_b, freqs_off,
                         fr_bytes) ||
            bufs_overlap(dft_im_b, dft_im_off, d_bytes, e_b, e_off, f_bytes) ||
            bufs_overlap(dft_im_b, dft_im_off, d_bytes, h_b, h_off, f_bytes) ||
            bufs_overlap(dft_im_b, dft_im_off, d_bytes, freqs_b, freqs_off,
                         fr_bytes)) {
            return BM_ERR_ARG;
        }
        if (check_pso_tg(ctx->cache->dft_build_phasors, 1u) != BM_OK ||
            check_pso_tg(desc->normal_axis == BM_EM_AXIS_Z
                             ? ctx->cache->dft_accum_z
                             : ctx->cache->dft_accum_gen,
                         desc->normal_axis == BM_EM_AXIS_Z ? 128u : 1u) !=
                BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
        size_t ph_elems = 0u, ph_bytes = 0u;
        if (mul_sz_ovf((size_t)desc->n_freqs, (size_t)desc->n_steps,
                       &ph_elems) ||
            mul_sz_ovf(ph_elems, 4u * sizeof(float), &ph_bytes)) {
            return BM_ERR_RANGE;
        }
        // Pre-borrow & pre-allocate scratch BEFORE opening any encoder!
        BmEmScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) {
            return BM_ERR_METAL;
        }
        if (!ensure_priv(sc, ctx->dev, EM_SC_PHASORS, ph_bytes)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        encode_dft_frange(enc, ctx->cache, desc, e_b, e_off, h_b, h_off,
                          freqs_b, freqs_off, sc->_priv[EM_SC_PHASORS],
                          dft_re_b, dft_re_off, dft_im_b, dft_im_off, 0u,
                          desc->n_freqs);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_em_poynting_f32_encode(
    bm_gpu_em *ctx, void *cb_ptr, const bm_em_poynting_desc *desc,
    void *dft_re_ptr, size_t dft_re_off, void *dft_im_ptr, size_t dft_im_off,
    void *s_out_ptr, size_t s_out_off, void *flux_ptr, size_t flux_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_em_poynting_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> dft_re_b = (__bridge id<MTLBuffer>)dft_re_ptr;
        id<MTLBuffer> dft_im_b = (__bridge id<MTLBuffer>)dft_im_ptr;
        id<MTLBuffer> s_out_b = (__bridge id<MTLBuffer>)s_out_ptr;
        id<MTLBuffer> flux_b = (__bridge id<MTLBuffer>)flux_ptr;

        const size_t pix = (size_t)desc->width * desc->height;
        const size_t d_bytes = pix * desc->n_freqs * 6u * sizeof(float);
        const size_t s_bytes = pix * desc->n_freqs * 3u * sizeof(float);
        const size_t fl_bytes = (size_t)desc->n_freqs * sizeof(float);
        if (!check_range(dft_re_b, dft_re_off, d_bytes, 4u) ||
            !check_range(dft_im_b, dft_im_off, d_bytes, 4u) ||
            !check_range(s_out_b, s_out_off, s_bytes, 4u) ||
            !check_range(flux_b, flux_off, fl_bytes, 4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(s_out_b, s_out_off, s_bytes, flux_b, flux_off,
                         fl_bytes) ||
            bufs_overlap(s_out_b, s_out_off, s_bytes, dft_re_b, dft_re_off,
                         d_bytes) ||
            bufs_overlap(s_out_b, s_out_off, s_bytes, dft_im_b, dft_im_off,
                         d_bytes) ||
            bufs_overlap(flux_b, flux_off, fl_bytes, dft_re_b, dft_re_off,
                         d_bytes) ||
            bufs_overlap(flux_b, flux_off, fl_bytes, dft_im_b, dft_im_off,
                         d_bytes)) {
            return BM_ERR_ARG;
        }
        if (check_pso_tg(ctx->cache->poynting_pass1, EM_POYNTING_TG) != BM_OK ||
            check_pso_tg(ctx->cache->poynting_reduce, EM_POYNTING_TG) !=
                BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
        const uint32_t n_tg = choose_poynting_ntg((uint64_t)pix);
        size_t part_bytes = 0u;
        if (mul_sz_ovf((size_t)desc->n_freqs * n_tg, 2u * sizeof(float),
                       &part_bytes)) {
            return BM_ERR_RANGE;
        }
        BmEmScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) {
            return BM_ERR_METAL;
        }
        if (!ensure_priv(sc, ctx->dev, EM_SC_PARTIALS, part_bytes)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        encode_poynting_frange(enc, ctx->cache, desc, dft_re_b, dft_re_off,
                               dft_im_b, dft_im_off, s_out_b, s_out_off, flux_b,
                               flux_off, sc->_priv[EM_SC_PARTIALS], 0u,
                               desc->n_freqs);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Synchronous Whole-Machine Execution Helpers & Public APIs
// ---------------------------------------------------------------------------

static inline uint64_t em_auto_work(uint64_t units, uint64_t steps)
{
    return (units != 0ull && steps > UINT64_MAX / units) ? UINT64_MAX
                                                         : units * steps;
}

static inline bm_em_mode resolve_mode(bm_em_mode configured, int any_priv,
                                      uint64_t work, uint64_t cpu_cut,
                                      int allow_hetero)
{
    if (configured == BM_EM_GPU) {
        return BM_EM_GPU;
    }
    if (configured == BM_EM_CPU) {
        return BM_EM_CPU;
    }
    if (configured == BM_EM_HETERO) {
        return BM_EM_HETERO;
    }
    // BM_EM_AUTO: private buffers never take the CPU path, small shapes stay
    // on the CPU instead of paying a submission round trip for less work than
    // the round trip costs, and only shapes that amortise a split reach HETERO.
    if (any_priv) {
        return BM_EM_GPU;
    }
    if (work < cpu_cut) {
        return BM_EM_CPU;
    }
    return allow_hetero ? BM_EM_HETERO : BM_EM_GPU;
}

static inline void fill_info(bm_em_info *info, double gpu_ns, uint64_t bi,
                             uint64_t bo)
{
    if (info != NULL) {
        info->gpu_ns = gpu_ns;
        info->bytes_in = bi;
        info->bytes_out = bo;
    }
}

bm_status bm_gpu_em_fdtd_step_f32(bm_gpu_em *ctx, const bm_em_fdtd_desc *desc,
                                  void *e_ptr, void *h_ptr, void *mat_e_ptr,
                                  void *mat_h_ptr, void *j_ptr,
                                  const bm_em_params *params, bm_em_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_em_fdtd_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_em_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> e_b = (__bridge id<MTLBuffer>)e_ptr;
        id<MTLBuffer> h_b = (__bridge id<MTLBuffer>)h_ptr;
        id<MTLBuffer> mat_e = (__bridge id<MTLBuffer>)mat_e_ptr;
        id<MTLBuffer> mat_h = (__bridge id<MTLBuffer>)mat_h_ptr;
        id<MTLBuffer> j_b = (__bridge id<MTLBuffer>)j_ptr;

        if ((desc->e_mat_mode == BM_EM_MAT_UNIFORM && mat_e != nil) ||
            (desc->e_mat_mode != BM_EM_MAT_UNIFORM && mat_e == nil) ||
            (desc->h_mat_mode == BM_EM_MAT_UNIFORM && mat_h != nil) ||
            (desc->h_mat_mode != BM_EM_MAT_UNIFORM && mat_h == nil)) {
            return BM_ERR_ARG;
        }
        const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
        const size_t f_bytes = bm_em_field_bytes(desc->nx, desc->ny, desc->nz);
        const size_t me_bytes =
            bm_em_mat_bytes(desc->nx, desc->ny, desc->nz, desc->e_mat_mode);
        const size_t mh_bytes =
            bm_em_mat_bytes(desc->nx, desc->ny, desc->nz, desc->h_mat_mode);
        if (!check_range(e_b, 0u, f_bytes, 4u) ||
            !check_range(h_b, 0u, f_bytes, 4u) ||
            (mat_e != nil && !check_range(mat_e, 0u, me_bytes, 4u)) ||
            (mat_h != nil && !check_range(mat_h, 0u, mh_bytes, 4u)) ||
            (j_b != nil && !check_range(j_b, 0u, f_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(e_b, 0u, f_bytes, h_b, 0u, f_bytes) ||
            bufs_overlap(e_b, 0u, f_bytes, mat_e, 0u, me_bytes) ||
            bufs_overlap(e_b, 0u, f_bytes, mat_h, 0u, mh_bytes) ||
            bufs_overlap(h_b, 0u, f_bytes, mat_e, 0u, me_bytes) ||
            bufs_overlap(h_b, 0u, f_bytes, mat_h, 0u, mh_bytes) ||
            (j_b != nil &&
             (bufs_overlap(e_b, 0u, f_bytes, j_b, 0u, f_bytes) ||
              bufs_overlap(h_b, 0u, f_bytes, j_b, 0u, f_bytes)))) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(e_b) || is_private_buf(h_b) ||
            (mat_e != nil && is_private_buf(mat_e)) ||
            (mat_h != nil && is_private_buf(mat_h)) ||
            (j_b != nil && is_private_buf(j_b));
        if ((ctx->mode == BM_EM_CPU || ctx->mode == BM_EM_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t bi =
            (uint64_t)desc->n_steps *
            (4ull * f_bytes + me_bytes + mh_bytes + (j_b != nil ? f_bytes : 0ull));
        const uint64_t bo = (uint64_t)desc->n_steps * (2ull * f_bytes);
        const bm_em_mode eff = resolve_mode(
            ctx->mode, any_priv, em_auto_work(n, desc->n_steps),
            EM_AUTO_CUT_FDTD, (desc->n_steps == 1u && n >= 524288u));
        const uint32_t threads = params ? params->threads : 0u;

        if (eff == BM_EM_CPU) {
            st = bm_cpu_em_fdtd_step_f32(
                desc, (float *)e_b.contents, (float *)h_b.contents,
                mat_e != nil ? (const float *)mat_e.contents : NULL,
                mat_h != nil ? (const float *)mat_h.contents : NULL,
                j_b != nil ? (const float *)j_b.contents : NULL, params);
            if (st == BM_OK) {
                fill_info(info, 0.0, bi, bo);
            }
            return st;
        }

        pthread_mutex_lock(&ctx->lock);
        if (check_pso_tg(ctx->cache->yee_h_step, 128u) != BM_OK ||
            check_pso_tg(ctx->cache->yee_e_step, 128u) != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_UNSUPPORTED;
        }
        const uint32_t extra = ((uint32_t)desc->bc) |
                               ((uint32_t)desc->e_mat_mode << 2u) |
                               ((uint32_t)desc->h_mat_mode << 4u) |
                               ((j_b != nil ? 1u : 0u) << 6u);
        const uint64_t key =
            shape_key_5(desc->nx, desc->ny, desc->nz, desc->n_steps, extra);
        em_yee_split sp;
        memset(&sp, 0, sizeof sp);

        if (eff == BM_EM_HETERO) {
            double frac = hetero_choose_frac(ctx, EM_OP_FDTD, key,
                                             (double)desc->nz, 0.65);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                st = bm_cpu_em_fdtd_step_f32(
                    desc, (float *)e_b.contents, (float *)h_b.contents,
                    mat_e != nil ? (const float *)mat_e.contents : NULL,
                    mat_h != nil ? (const float *)mat_h.contents : NULL,
                    j_b != nil ? (const float *)j_b.contents : NULL, params);
                if (st == BM_OK) {
                    fill_info(info, 0.0, bi, bo);
                }
                return st;
            }
            const uint64_t plane_b =
                (uint64_t)desc->nx * (uint64_t)desc->ny * sizeof(float);
            const uint64_t vol_b = plane_b * (uint64_t)desc->nz;
            const uint64_t step = cacheline_step_u64(plane_b);
            const uint64_t g = (128ull + plane_b - 1ull) / plane_b;
            sp = plan_fused_he_split(desc->nz, step, g,
                                     (vol_b & 127ull) == 0ull, 0u, frac);
        }

        double gpu_ns = 0.0;
        if (!sp.can_split) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            for (uint32_t s = 0u; s < desc->n_steps; s++) {
                encode_yee_h_range(enc, ctx->cache, desc, e_b, 0u, h_b, 0u,
                                   mat_h, 0u, 0u, desc->nz);
                encode_yee_e_range(enc, ctx->cache, desc, e_b, 0u, h_b, 0u,
                                   mat_e, 0u, j_b, 0u, 0u, desc->nz);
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

        // Whole-machine single-CB-per-step fused H+E hetero loop.
        float *e_ptr_c = (float *)e_b.contents;
        float *h_ptr_c = (float *)h_b.contents;
        const float *me_c =
            mat_e != nil ? (const float *)mat_e.contents : NULL;
        const float *mh_c =
            mat_h != nil ? (const float *)mat_h.contents : NULL;
        const float *j_c = j_b != nil ? (const float *)j_b.contents : NULL;

        for (uint32_t s = 0u; s < desc->n_steps; s++) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            encode_yee_h_range(enc, ctx->cache, desc, e_b, 0u, h_b, 0u, mat_h,
                               0u, sp.gpu_h0, sp.gpu_h1);
            encode_yee_e_range(enc, ctx->cache, desc, e_b, 0u, h_b, 0u, mat_e,
                               0u, j_b, 0u, sp.gpu_e0, sp.gpu_e1);
            [enc endEncoding];

            const int cal_wait =
                want_hetero_cal_wait(ctx, EM_OP_FDTD, key) || (info != NULL);
            const uint64_t sig = cal_wait ? 0ull : ++ctx->signal;
            if (!cal_wait) {
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            const uint64_t commit_up =
                host_sec_ns([NSProcessInfo processInfo].systemUptime);
            const uint64_t t_commit = bm_cpu_now_ns();
            [cb commit];

            const uint64_t t_cpu0 = bm_cpu_now_ns();
            bm_cpu_em_h_step_zrange(desc, e_ptr_c, h_ptr_c, mh_c, sp.cpu_h0,
                                    sp.cpu_h1, threads);
            bm_cpu_em_e_step_zrange(desc, e_ptr_c, h_ptr_c, me_c, j_c,
                                    sp.cpu_e0, sp.cpu_e1, threads);
            const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

            int gpu_early = 0;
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
                gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                if (!gpu_early) {
                    st = wait_event_spin(ctx, sig);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                }
                if (cb.status == MTLCommandBufferStatusError) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_GPU;
                }
            }
            const uint64_t gpu_wall = bm_cpu_now_ns() - t_commit;
            const double gw =
                0.5 * (double)((sp.gpu_h1 - sp.gpu_h0) + (sp.gpu_e1 - sp.gpu_e0));
            const double cw =
                0.5 * (double)((sp.cpu_h1 - sp.cpu_h0) + (sp.cpu_e1 - sp.cpu_e0));
            hetero_record(ctx, EM_OP_FDTD, key, gw, cw, commit_up, cb, cpu_dur,
                          gpu_wall, cal_wait, gpu_early);

            // Post-join seam completion
            if (!sp.case_b) {
                bm_cpu_em_e_step_zrange(desc, e_ptr_c, h_ptr_c, me_c, j_c, 0u,
                                        sp.g, threads);
                bm_cpu_em_e_step_zrange(desc, e_ptr_c, h_ptr_c, me_c, j_c,
                                        sp.gz, sp.gz + sp.g, threads);
            } else {
                bm_cpu_em_h_step_zrange(desc, e_ptr_c, h_ptr_c, mh_c, 0u,
                                        sp.z_lo, threads);
                bm_cpu_em_h_step_zrange(desc, e_ptr_c, h_ptr_c, mh_c, sp.gz,
                                        sp.gz + sp.g, threads);
                if (sp.z_hi < desc->nz) {
                    bm_cpu_em_h_step_zrange(desc, e_ptr_c, h_ptr_c, mh_c,
                                            sp.z_hi, desc->nz, threads);
                }
                bm_cpu_em_e_step_zrange(desc, e_ptr_c, h_ptr_c, me_c, j_c, 0u,
                                        sp.z_lo + 1u, threads);
                bm_cpu_em_e_step_zrange(desc, e_ptr_c, h_ptr_c, me_c, j_c,
                                        sp.gz, sp.gz + sp.g + 1u, threads);
                if (sp.z_hi < desc->nz) {
                    bm_cpu_em_e_step_zrange(desc, e_ptr_c, h_ptr_c, me_c, j_c,
                                            sp.z_hi, desc->nz, threads);
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        fill_info(info, gpu_ns, bi, bo);
        return BM_OK;
    }
}

bm_status bm_gpu_em_cpml_step_f32(bm_gpu_em *ctx, const bm_em_cpml_desc *desc,
                                  void *e_ptr, void *h_ptr, void *mat_e_ptr,
                                  void *mat_h_ptr, void *j_ptr, void *psi_ptr,
                                  void *cf_ptr, const bm_em_params *params,
                                  bm_em_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_em_cpml_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_em_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> e_b = (__bridge id<MTLBuffer>)e_ptr;
        id<MTLBuffer> h_b = (__bridge id<MTLBuffer>)h_ptr;
        id<MTLBuffer> mat_e = (__bridge id<MTLBuffer>)mat_e_ptr;
        id<MTLBuffer> mat_h = (__bridge id<MTLBuffer>)mat_h_ptr;
        id<MTLBuffer> j_b = (__bridge id<MTLBuffer>)j_ptr;
        id<MTLBuffer> psi_b = (__bridge id<MTLBuffer>)psi_ptr;
        id<MTLBuffer> cf_b = (__bridge id<MTLBuffer>)cf_ptr;

        const bm_em_fdtd_desc *D = &desc->fdtd;
        if ((D->e_mat_mode == BM_EM_MAT_UNIFORM && mat_e != nil) ||
            (D->e_mat_mode != BM_EM_MAT_UNIFORM && mat_e == nil) ||
            (D->h_mat_mode == BM_EM_MAT_UNIFORM && mat_h != nil) ||
            (D->h_mat_mode != BM_EM_MAT_UNIFORM && mat_h == nil)) {
            return BM_ERR_ARG;
        }
        bm_em_cpml_layout L;
        if (!bm_em_cpml_compute_layout(desc, &L)) {
            return BM_ERR_RANGE;
        }
        const size_t n = (size_t)D->nx * D->ny * D->nz;
        const size_t f_bytes = bm_em_field_bytes(D->nx, D->ny, D->nz);
        const size_t me_bytes =
            bm_em_mat_bytes(D->nx, D->ny, D->nz, D->e_mat_mode);
        const size_t mh_bytes =
            bm_em_mat_bytes(D->nx, D->ny, D->nz, D->h_mat_mode);
        const size_t psi_bytes = L.total_bytes;
        const size_t cf_bytes = bm_em_cpml_coeffs_bytes(desc);
        if (!check_range(e_b, 0u, f_bytes, 4u) ||
            !check_range(h_b, 0u, f_bytes, 4u) ||
            !check_range(psi_b, 0u, psi_bytes, 4u) ||
            !check_range(cf_b, 0u, cf_bytes, 4u) ||
            (mat_e != nil && !check_range(mat_e, 0u, me_bytes, 4u)) ||
            (mat_h != nil && !check_range(mat_h, 0u, mh_bytes, 4u)) ||
            (j_b != nil && !check_range(j_b, 0u, f_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[3] = {e_b, h_b, psi_b};
        const size_t o_lens[3] = {f_bytes, f_bytes, psi_bytes};
        for (int i = 0; i < 3; i++) {
            for (int k = i + 1; k < 3; k++) {
                if (bufs_overlap(outs[i], 0u, o_lens[i], outs[k], 0u,
                                 o_lens[k])) {
                    return BM_ERR_ARG;
                }
            }
            if (bufs_overlap(outs[i], 0u, o_lens[i], mat_e, 0u, me_bytes) ||
                bufs_overlap(outs[i], 0u, o_lens[i], mat_h, 0u, mh_bytes) ||
                bufs_overlap(outs[i], 0u, o_lens[i], cf_b, 0u, cf_bytes) ||
                (j_b != nil &&
                 bufs_overlap(outs[i], 0u, o_lens[i], j_b, 0u, f_bytes))) {
                return BM_ERR_ARG;
            }
        }
        const int any_priv =
            is_private_buf(e_b) || is_private_buf(h_b) ||
            is_private_buf(psi_b) || is_private_buf(cf_b) ||
            (mat_e != nil && is_private_buf(mat_e)) ||
            (mat_h != nil && is_private_buf(mat_h)) ||
            (j_b != nil && is_private_buf(j_b));
        if ((ctx->mode == BM_EM_CPU || ctx->mode == BM_EM_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t bi =
            (uint64_t)D->n_steps *
            (4ull * f_bytes + psi_bytes + cf_bytes + me_bytes + mh_bytes +
             (j_b != nil ? f_bytes : 0ull));
        const uint64_t bo = (uint64_t)D->n_steps * (2ull * f_bytes + psi_bytes);
        const bm_em_mode eff = resolve_mode(
            ctx->mode, any_priv, em_auto_work(n, D->n_steps),
            EM_AUTO_CUT_CPML, (D->n_steps == 1u && n >= 524288u));
        const uint32_t threads = params ? params->threads : 0u;

        if (eff == BM_EM_CPU) {
            st = bm_cpu_em_cpml_step_f32(
                desc, (float *)e_b.contents, (float *)h_b.contents,
                mat_e != nil ? (const float *)mat_e.contents : NULL,
                mat_h != nil ? (const float *)mat_h.contents : NULL,
                j_b != nil ? (const float *)j_b.contents : NULL,
                (float *)psi_b.contents, (const float *)cf_b.contents, params);
            if (st == BM_OK) {
                fill_info(info, 0.0, bi, bo);
            }
            return st;
        }

        pthread_mutex_lock(&ctx->lock);
        if (check_pso_tg(ctx->cache->cpml_h_step, 128u) != BM_OK ||
            check_pso_tg(ctx->cache->cpml_e_step, 128u) != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_UNSUPPORTED;
        }
        const uint32_t extra = (desc->pml_x) | (desc->pml_y << 8u) |
                               (desc->pml_z << 16u) |
                               ((uint32_t)D->e_mat_mode << 24u);
        const uint64_t key =
            shape_key_5(D->nx, D->ny, D->nz, D->n_steps, extra);
        em_yee_split sp;
        memset(&sp, 0, sizeof sp);

        if (eff == BM_EM_HETERO) {
            double frac = hetero_choose_frac(ctx, EM_OP_CPML, key,
                                             (double)D->nz, 0.70);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                st = bm_cpu_em_cpml_step_f32(
                    desc, (float *)e_b.contents, (float *)h_b.contents,
                    mat_e != nil ? (const float *)mat_e.contents : NULL,
                    mat_h != nil ? (const float *)mat_h.contents : NULL,
                    j_b != nil ? (const float *)j_b.contents : NULL,
                    (float *)psi_b.contents, (const float *)cf_b.contents,
                    params);
                if (st == BM_OK) {
                    fill_info(info, 0.0, bi, bo);
                }
                return st;
            }
            const uint64_t plane_e =
                (uint64_t)D->nx * (uint64_t)D->ny * sizeof(float);
            const uint64_t vol_e = plane_e * (uint64_t)D->nz;
            uint64_t step = cacheline_step_u64(plane_e);
            uint64_t g = (128ull + plane_e - 1ull) / plane_e;
            int all_aligned = ((vol_e & 127ull) == 0ull);
            if (desc->pml_x > 0u) {
                const uint64_t px_b =
                    (uint64_t)D->ny * (2ull * desc->pml_x) * sizeof(float);
                step = lcm_u64(step, cacheline_step_u64(px_b));
                uint64_t gx = (128ull + px_b - 1ull) / px_b;
                if (gx > g) {
                    g = gx;
                }
                if (((px_b * (uint64_t)D->nz) & 127ull) != 0ull) {
                    all_aligned = 0;
                }
            }
            if (desc->pml_y > 0u) {
                const uint64_t py_b =
                    (uint64_t)D->nx * (2ull * desc->pml_y) * sizeof(float);
                step = lcm_u64(step, cacheline_step_u64(py_b));
                uint64_t gy = (128ull + py_b - 1ull) / py_b;
                if (gy > g) {
                    g = gy;
                }
                if (((py_b * (uint64_t)D->nz) & 127ull) != 0ull) {
                    all_aligned = 0;
                }
            }
            if (desc->pml_z > 0u) {
                if ((((uint64_t)desc->pml_z * plane_e) & 127ull) != 0ull) {
                    all_aligned = 0;
                }
            }
            if (step < (uint64_t)D->nz) {
                sp = plan_fused_he_split(D->nz, step, g, all_aligned,
                                         desc->pml_z, frac);
            }
        }

        double gpu_ns = 0.0;
        if (!sp.can_split) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            for (uint32_t s = 0u; s < D->n_steps; s++) {
                encode_cpml_h_range(enc, ctx->cache, desc, &L, e_b, 0u, h_b, 0u,
                                    mat_h, 0u, psi_b, 0u, cf_b, 0u, 0u, D->nz);
                encode_cpml_e_range(enc, ctx->cache, desc, &L, e_b, 0u, h_b, 0u,
                                    mat_e, 0u, j_b, 0u, psi_b, 0u, cf_b, 0u, 0u,
                                    D->nz);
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

        float *e_c = (float *)e_b.contents;
        float *h_c = (float *)h_b.contents;
        const float *me_c =
            mat_e != nil ? (const float *)mat_e.contents : NULL;
        const float *mh_c =
            mat_h != nil ? (const float *)mat_h.contents : NULL;
        const float *j_c = j_b != nil ? (const float *)j_b.contents : NULL;
        float *psi_c = (float *)psi_b.contents;
        const float *cf_c = (const float *)cf_b.contents;

        for (uint32_t s = 0u; s < D->n_steps; s++) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            encode_cpml_h_range(enc, ctx->cache, desc, &L, e_b, 0u, h_b, 0u,
                                mat_h, 0u, psi_b, 0u, cf_b, 0u, sp.gpu_h0,
                                sp.gpu_h1);
            encode_cpml_e_range(enc, ctx->cache, desc, &L, e_b, 0u, h_b, 0u,
                                mat_e, 0u, j_b, 0u, psi_b, 0u, cf_b, 0u,
                                sp.gpu_e0, sp.gpu_e1);
            [enc endEncoding];

            const int cal_wait =
                want_hetero_cal_wait(ctx, EM_OP_CPML, key) || (info != NULL);
            const uint64_t sig = cal_wait ? 0ull : ++ctx->signal;
            if (!cal_wait) {
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            const uint64_t commit_up =
                host_sec_ns([NSProcessInfo processInfo].systemUptime);
            const uint64_t t_commit = bm_cpu_now_ns();
            [cb commit];

            const uint64_t t_cpu0 = bm_cpu_now_ns();
            bm_cpu_em_cpml_h_step_zrange(desc, e_c, h_c, mh_c, psi_c, cf_c,
                                         sp.cpu_h0, sp.cpu_h1, threads);
            bm_cpu_em_cpml_e_step_zrange(desc, e_c, h_c, me_c, j_c, psi_c, cf_c,
                                         sp.cpu_e0, sp.cpu_e1, threads);
            const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

            int gpu_early = 0;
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
                gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                if (!gpu_early) {
                    st = wait_event_spin(ctx, sig);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                }
                if (cb.status == MTLCommandBufferStatusError) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_GPU;
                }
            }
            const uint64_t gpu_wall = bm_cpu_now_ns() - t_commit;
            const double gw =
                0.5 * (double)((sp.gpu_h1 - sp.gpu_h0) + (sp.gpu_e1 - sp.gpu_e0));
            const double cw =
                0.5 * (double)((sp.cpu_h1 - sp.cpu_h0) + (sp.cpu_e1 - sp.cpu_e0));
            hetero_record(ctx, EM_OP_CPML, key, gw, cw, commit_up, cb, cpu_dur,
                          gpu_wall, cal_wait, gpu_early);

            if (!sp.case_b) {
                bm_cpu_em_cpml_e_step_zrange(desc, e_c, h_c, me_c, j_c, psi_c,
                                             cf_c, 0u, sp.g, threads);
                bm_cpu_em_cpml_e_step_zrange(desc, e_c, h_c, me_c, j_c, psi_c,
                                             cf_c, sp.gz, sp.gz + sp.g,
                                             threads);
            } else {
                bm_cpu_em_cpml_h_step_zrange(desc, e_c, h_c, mh_c, psi_c, cf_c,
                                             0u, sp.z_lo, threads);
                bm_cpu_em_cpml_h_step_zrange(desc, e_c, h_c, mh_c, psi_c, cf_c,
                                             sp.gz, sp.gz + sp.g, threads);
                if (sp.z_hi < D->nz) {
                    bm_cpu_em_cpml_h_step_zrange(desc, e_c, h_c, mh_c, psi_c,
                                                 cf_c, sp.z_hi, D->nz, threads);
                }
                bm_cpu_em_cpml_e_step_zrange(desc, e_c, h_c, me_c, j_c, psi_c,
                                             cf_c, 0u, sp.z_lo + 1u, threads);
                bm_cpu_em_cpml_e_step_zrange(desc, e_c, h_c, me_c, j_c, psi_c,
                                             cf_c, sp.gz, sp.gz + sp.g + 1u,
                                             threads);
                if (sp.z_hi < D->nz) {
                    bm_cpu_em_cpml_e_step_zrange(desc, e_c, h_c, me_c, j_c,
                                                 psi_c, cf_c, sp.z_hi, D->nz,
                                                 threads);
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        fill_info(info, gpu_ns, bi, bo);
        return BM_OK;
    }
}

bm_status bm_gpu_em_ade_step_f32(bm_gpu_em *ctx, const bm_em_ade_desc *desc,
                                 void *e_ptr, void *h_ptr, void *mat_e_ptr,
                                 void *mat_h_ptr, void *j_ptr, void *st_ptr,
                                 void *mask_ptr, const bm_em_params *params,
                                 bm_em_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_em_ade_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_em_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> e_b = (__bridge id<MTLBuffer>)e_ptr;
        id<MTLBuffer> h_b = (__bridge id<MTLBuffer>)h_ptr;
        id<MTLBuffer> mat_e = (__bridge id<MTLBuffer>)mat_e_ptr;
        id<MTLBuffer> mat_h = (__bridge id<MTLBuffer>)mat_h_ptr;
        id<MTLBuffer> j_b = (__bridge id<MTLBuffer>)j_ptr;
        id<MTLBuffer> st_b = (__bridge id<MTLBuffer>)st_ptr;
        id<MTLBuffer> mask_b = (__bridge id<MTLBuffer>)mask_ptr;

        const bm_em_fdtd_desc *D = &desc->fdtd;
        if ((D->e_mat_mode == BM_EM_MAT_UNIFORM && mat_e != nil) ||
            (D->e_mat_mode != BM_EM_MAT_UNIFORM && mat_e == nil) ||
            (D->h_mat_mode == BM_EM_MAT_UNIFORM && mat_h != nil) ||
            (D->h_mat_mode != BM_EM_MAT_UNIFORM && mat_h == nil)) {
            return BM_ERR_ARG;
        }
        const size_t n = (size_t)D->nx * D->ny * D->nz;
        const size_t f_bytes = bm_em_field_bytes(D->nx, D->ny, D->nz);
        const size_t me_bytes =
            bm_em_mat_bytes(D->nx, D->ny, D->nz, D->e_mat_mode);
        const size_t mh_bytes =
            bm_em_mat_bytes(D->nx, D->ny, D->nz, D->h_mat_mode);
        const size_t st_bytes = bm_em_ade_state_bytes(desc);
        const size_t mask_bytes = (size_t)(desc->x1 - desc->x0) *
                                  (size_t)(desc->y1 - desc->y0) *
                                  (size_t)(desc->z1 - desc->z0);
        if (!check_range(e_b, 0u, f_bytes, 4u) ||
            !check_range(h_b, 0u, f_bytes, 4u) ||
            !check_range(st_b, 0u, st_bytes, 4u) ||
            (mat_e != nil && !check_range(mat_e, 0u, me_bytes, 4u)) ||
            (mat_h != nil && !check_range(mat_h, 0u, mh_bytes, 4u)) ||
            (j_b != nil && !check_range(j_b, 0u, f_bytes, 4u)) ||
            (mask_b != nil && !check_range(mask_b, 0u, mask_bytes, 1u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[3] = {e_b, h_b, st_b};
        const size_t o_lens[3] = {f_bytes, f_bytes, st_bytes};
        for (int i = 0; i < 3; i++) {
            for (int k = i + 1; k < 3; k++) {
                if (bufs_overlap(outs[i], 0u, o_lens[i], outs[k], 0u,
                                 o_lens[k])) {
                    return BM_ERR_ARG;
                }
            }
            if (bufs_overlap(outs[i], 0u, o_lens[i], mat_e, 0u, me_bytes) ||
                bufs_overlap(outs[i], 0u, o_lens[i], mat_h, 0u, mh_bytes) ||
                (j_b != nil &&
                 bufs_overlap(outs[i], 0u, o_lens[i], j_b, 0u, f_bytes)) ||
                (mask_b != nil &&
                 bufs_overlap(outs[i], 0u, o_lens[i], mask_b, 0u,
                              mask_bytes))) {
                return BM_ERR_ARG;
            }
        }
        const int any_priv =
            is_private_buf(e_b) || is_private_buf(h_b) ||
            is_private_buf(st_b) ||
            (mat_e != nil && is_private_buf(mat_e)) ||
            (mat_h != nil && is_private_buf(mat_h)) ||
            (j_b != nil && is_private_buf(j_b)) ||
            (mask_b != nil && is_private_buf(mask_b));
        if ((ctx->mode == BM_EM_CPU || ctx->mode == BM_EM_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t bi =
            (uint64_t)D->n_steps *
            (4ull * f_bytes + st_bytes + me_bytes + mh_bytes +
             (j_b != nil ? f_bytes : 0ull) +
             (mask_b != nil ? mask_bytes : 0ull));
        const uint64_t bo = (uint64_t)D->n_steps * (2ull * f_bytes + st_bytes);
        const bm_em_mode eff = resolve_mode(
            ctx->mode, any_priv, em_auto_work(n, D->n_steps),
            EM_AUTO_CUT_ADE, (D->n_steps == 1u && n >= 524288u));
        const uint32_t threads = params ? params->threads : 0u;

        if (eff == BM_EM_CPU) {
            st = bm_cpu_em_ade_step_f32(
                desc, (float *)e_b.contents, (float *)h_b.contents,
                mat_e != nil ? (const float *)mat_e.contents : NULL,
                mat_h != nil ? (const float *)mat_h.contents : NULL,
                j_b != nil ? (const float *)j_b.contents : NULL,
                (float *)st_b.contents,
                mask_b != nil ? (const uint8_t *)mask_b.contents : NULL,
                params);
            if (st == BM_OK) {
                fill_info(info, 0.0, bi, bo);
            }
            return st;
        }

        pthread_mutex_lock(&ctx->lock);
        if (check_pso_tg(ctx->cache->yee_h_step, 128u) != BM_OK ||
            check_pso_tg(ctx->cache->ade_e_step, 128u) != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_UNSUPPORTED;
        }
        bm_em_ade_coeffs C;
        bm_em_ade_precompute(desc, &C);
        const uint32_t extra = (desc->n_poles) | ((uint32_t)D->bc << 4u) |
                               ((mask_b != nil ? 1u : 0u) << 8u);
        const uint64_t key =
            shape_key_5(D->nx, D->ny, D->nz, D->n_steps, extra);
        em_yee_split sp;
        memset(&sp, 0, sizeof sp);

        if (eff == BM_EM_HETERO) {
            double frac = hetero_choose_frac(ctx, EM_OP_ADE, key,
                                             (double)D->nz, 0.70);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                st = bm_cpu_em_ade_step_f32(
                    desc, (float *)e_b.contents, (float *)h_b.contents,
                    mat_e != nil ? (const float *)mat_e.contents : NULL,
                    mat_h != nil ? (const float *)mat_h.contents : NULL,
                    j_b != nil ? (const float *)j_b.contents : NULL,
                    (float *)st_b.contents,
                    mask_b != nil ? (const uint8_t *)mask_b.contents : NULL,
                    params);
                if (st == BM_OK) {
                    fill_info(info, 0.0, bi, bo);
                }
                return st;
            }
            const uint64_t plane_e =
                (uint64_t)D->nx * (uint64_t)D->ny * sizeof(float);
            const uint64_t vol_e = plane_e * (uint64_t)D->nz;
            const uint64_t plane_a = (uint64_t)(desc->x1 - desc->x0) *
                                     (uint64_t)(desc->y1 - desc->y0) *
                                     sizeof(float);
            const uint64_t vol_a = plane_a * (uint64_t)(desc->z1 - desc->z0);
            const int ade_aligned =
                ((vol_a & 127ull) == 0ull) &&
                ((((uint64_t)desc->z0 * plane_a) & 127ull) == 0ull);
            const int full_z_box = (desc->z0 == 0u && desc->z1 == D->nz);
            if (ade_aligned || full_z_box) {
                uint64_t step = lcm_u64(cacheline_step_u64(plane_e),
                                        cacheline_step_u64(plane_a));
                uint64_t g = (128ull + plane_e - 1ull) / plane_e;
                uint64_t ga = (128ull + plane_a - 1ull) / plane_a;
                if (ga > g) {
                    g = ga;
                }
                int all_aligned = ((vol_e & 127ull) == 0ull) && ade_aligned;
                if (step < (uint64_t)D->nz) {
                    sp = plan_fused_he_split(D->nz, step, g, all_aligned, 0u,
                                             frac);
                }
            }
        }

        double gpu_ns = 0.0;
        if (!sp.can_split) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            for (uint32_t s = 0u; s < D->n_steps; s++) {
                encode_yee_h_range(enc, ctx->cache, D, e_b, 0u, h_b, 0u, mat_h,
                                   0u, 0u, D->nz);
                encode_ade_e_range(enc, ctx->cache, desc, &C, e_b, 0u, h_b, 0u,
                                   mat_e, 0u, j_b, 0u, st_b, 0u, mask_b, 0u, 0u,
                                   D->nz);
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

        float *e_c = (float *)e_b.contents;
        float *h_c = (float *)h_b.contents;
        const float *me_c =
            mat_e != nil ? (const float *)mat_e.contents : NULL;
        const float *mh_c =
            mat_h != nil ? (const float *)mat_h.contents : NULL;
        const float *j_c = j_b != nil ? (const float *)j_b.contents : NULL;
        float *st_c = (float *)st_b.contents;
        const uint8_t *mk_c =
            mask_b != nil ? (const uint8_t *)mask_b.contents : NULL;

        for (uint32_t s = 0u; s < D->n_steps; s++) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            encode_yee_h_range(enc, ctx->cache, D, e_b, 0u, h_b, 0u, mat_h, 0u,
                               sp.gpu_h0, sp.gpu_h1);
            encode_ade_e_range(enc, ctx->cache, desc, &C, e_b, 0u, h_b, 0u,
                               mat_e, 0u, j_b, 0u, st_b, 0u, mask_b, 0u,
                               sp.gpu_e0, sp.gpu_e1);
            [enc endEncoding];

            const int cal_wait =
                want_hetero_cal_wait(ctx, EM_OP_ADE, key) || (info != NULL);
            const uint64_t sig = cal_wait ? 0ull : ++ctx->signal;
            if (!cal_wait) {
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            const uint64_t commit_up =
                host_sec_ns([NSProcessInfo processInfo].systemUptime);
            const uint64_t t_commit = bm_cpu_now_ns();
            [cb commit];

            const uint64_t t_cpu0 = bm_cpu_now_ns();
            bm_cpu_em_h_step_zrange(D, e_c, h_c, mh_c, sp.cpu_h0, sp.cpu_h1,
                                    threads);
            bm_cpu_em_ade_e_step_zrange(desc, e_c, h_c, me_c, j_c, st_c, mk_c,
                                        sp.cpu_e0, sp.cpu_e1, threads);
            const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

            int gpu_early = 0;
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
                gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                if (!gpu_early) {
                    st = wait_event_spin(ctx, sig);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                }
                if (cb.status == MTLCommandBufferStatusError) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_GPU;
                }
            }
            const uint64_t gpu_wall = bm_cpu_now_ns() - t_commit;
            const double gw =
                0.5 * (double)((sp.gpu_h1 - sp.gpu_h0) + (sp.gpu_e1 - sp.gpu_e0));
            const double cw =
                0.5 * (double)((sp.cpu_h1 - sp.cpu_h0) + (sp.cpu_e1 - sp.cpu_e0));
            hetero_record(ctx, EM_OP_ADE, key, gw, cw, commit_up, cb, cpu_dur,
                          gpu_wall, cal_wait, gpu_early);

            if (!sp.case_b) {
                bm_cpu_em_ade_e_step_zrange(desc, e_c, h_c, me_c, j_c, st_c,
                                            mk_c, 0u, sp.g, threads);
                bm_cpu_em_ade_e_step_zrange(desc, e_c, h_c, me_c, j_c, st_c,
                                            mk_c, sp.gz, sp.gz + sp.g, threads);
            } else {
                bm_cpu_em_h_step_zrange(D, e_c, h_c, mh_c, 0u, sp.z_lo,
                                        threads);
                bm_cpu_em_h_step_zrange(D, e_c, h_c, mh_c, sp.gz, sp.gz + sp.g,
                                        threads);
                if (sp.z_hi < D->nz) {
                    bm_cpu_em_h_step_zrange(D, e_c, h_c, mh_c, sp.z_hi, D->nz,
                                            threads);
                }
                bm_cpu_em_ade_e_step_zrange(desc, e_c, h_c, me_c, j_c, st_c,
                                            mk_c, 0u, sp.z_lo + 1u, threads);
                bm_cpu_em_ade_e_step_zrange(desc, e_c, h_c, me_c, j_c, st_c,
                                            mk_c, sp.gz, sp.gz + sp.g + 1u,
                                            threads);
                if (sp.z_hi < D->nz) {
                    bm_cpu_em_ade_e_step_zrange(desc, e_c, h_c, me_c, j_c, st_c,
                                                mk_c, sp.z_hi, D->nz, threads);
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        fill_info(info, gpu_ns, bi, bo);
        return BM_OK;
    }
}

bm_status bm_gpu_em_dft_accum_f32(bm_gpu_em *ctx, const bm_em_dft_desc *desc,
                                  void *e_ptr, void *h_ptr, void *freqs_ptr,
                                  void *dft_re_ptr, void *dft_im_ptr,
                                  const bm_em_params *params, bm_em_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_em_dft_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_em_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> e_b = (__bridge id<MTLBuffer>)e_ptr;
        id<MTLBuffer> h_b = (__bridge id<MTLBuffer>)h_ptr;
        id<MTLBuffer> freqs_b = (__bridge id<MTLBuffer>)freqs_ptr;
        id<MTLBuffer> dft_re_b = (__bridge id<MTLBuffer>)dft_re_ptr;
        id<MTLBuffer> dft_im_b = (__bridge id<MTLBuffer>)dft_im_ptr;

        const size_t f_bytes = bm_em_field_bytes(desc->nx, desc->ny, desc->nz);
        const size_t d_bytes = bm_em_dft_bytes(desc);
        const size_t fr_bytes = (size_t)desc->n_freqs * sizeof(float);
        if (!check_range(e_b, 0u, f_bytes, 4u) ||
            !check_range(h_b, 0u, f_bytes, 4u) ||
            !check_range(freqs_b, 0u, fr_bytes, 4u) ||
            !check_range(dft_re_b, 0u, d_bytes, 4u) ||
            !check_range(dft_im_b, 0u, d_bytes, 4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(dft_re_b, 0u, d_bytes, dft_im_b, 0u, d_bytes) ||
            bufs_overlap(dft_re_b, 0u, d_bytes, e_b, 0u, f_bytes) ||
            bufs_overlap(dft_re_b, 0u, d_bytes, h_b, 0u, f_bytes) ||
            bufs_overlap(dft_re_b, 0u, d_bytes, freqs_b, 0u, fr_bytes) ||
            bufs_overlap(dft_im_b, 0u, d_bytes, e_b, 0u, f_bytes) ||
            bufs_overlap(dft_im_b, 0u, d_bytes, h_b, 0u, f_bytes) ||
            bufs_overlap(dft_im_b, 0u, d_bytes, freqs_b, 0u, fr_bytes)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(e_b) || is_private_buf(h_b) ||
                             is_private_buf(freqs_b) ||
                             is_private_buf(dft_re_b) ||
                             is_private_buf(dft_im_b);
        if ((ctx->mode == BM_EM_CPU || ctx->mode == BM_EM_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t pix = (uint64_t)desc->width * desc->height;
        const uint64_t mon_in =
            6ull * pix * desc->n_steps * sizeof(float) + fr_bytes;
        const uint64_t bi =
            mon_in + (desc->zero_init ? 0ull : (2ull * (uint64_t)d_bytes));
        const uint64_t bo = 2ull * (uint64_t)d_bytes;
        const bm_em_mode eff = resolve_mode(
            ctx->mode, any_priv, em_auto_work(pix * desc->n_freqs, desc->n_steps),
            EM_AUTO_CUT_DFT, (pix * desc->n_freqs >= 524288ull));
        const uint32_t threads = params ? params->threads : 0u;

        if (!is_private_buf(freqs_b)) {
            const float *fp = (const float *)freqs_b.contents;
            for (uint32_t f = 0u; f < desc->n_freqs; f++) {
                if (!isfinite(fp[f])) {
                    return BM_ERR_NONFINITE;
                }
            }
        }

        if (eff == BM_EM_CPU) {
            st = bm_cpu_em_dft_accum_f32(
                desc, (const float *)e_b.contents, (const float *)h_b.contents,
                (const float *)freqs_b.contents, (float *)dft_re_b.contents,
                (float *)dft_im_b.contents, params);
            if (st == BM_OK) {
                fill_info(info, 0.0, bi, bo);
            }
            return st;
        }

        pthread_mutex_lock(&ctx->lock);
        if (check_pso_tg(ctx->cache->dft_build_phasors, 1u) != BM_OK ||
            check_pso_tg(desc->normal_axis == BM_EM_AXIS_Z
                             ? ctx->cache->dft_accum_z
                             : ctx->cache->dft_accum_gen,
                         desc->normal_axis == BM_EM_AXIS_Z ? 128u : 1u) !=
                BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_UNSUPPORTED;
        }
        const uint64_t key =
            shape_key_5(desc->width, desc->height, desc->n_freqs, desc->n_steps,
                        (uint32_t)desc->normal_axis | (desc->zero_init ? 4u : 0u));
        em_slab_split sp;
        memset(&sp, 0, sizeof sp);

        if (eff == BM_EM_HETERO) {
            double frac = hetero_choose_frac(ctx, EM_OP_DFT, key,
                                             (double)desc->n_freqs, 0.65);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                st = bm_cpu_em_dft_accum_f32(
                    desc, (const float *)e_b.contents,
                    (const float *)h_b.contents,
                    (const float *)freqs_b.contents, (float *)dft_re_b.contents,
                    (float *)dft_im_b.contents, params);
                if (st == BM_OK) {
                    fill_info(info, 0.0, bi, bo);
                }
                return st;
            }
            sp = plan_slab_split(pix * sizeof(float), desc->n_freqs, 6u, frac);
        }

        const uint32_t gf0 = sp.can_split ? sp.gpu_0 : 0u;
        const uint32_t gf1 = sp.can_split ? sp.gpu_1 : desc->n_freqs;
        size_t ph_elems = 0u, ph_bytes = 0u;
        if (mul_sz_ovf((size_t)(gf1 - gf0), (size_t)desc->n_steps, &ph_elems) ||
            mul_sz_ovf(ph_elems, 4u * sizeof(float), &ph_bytes) ||
            !ensure_priv(ctx->sync_scratch, ctx->dev, EM_SC_PHASORS,
                         ph_bytes)) {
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
        encode_dft_frange(enc, ctx->cache, desc, e_b, 0u, h_b, 0u, freqs_b, 0u,
                          ctx->sync_scratch->_priv[EM_SC_PHASORS], dft_re_b, 0u,
                          dft_im_b, 0u, gf0, gf1);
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
            want_hetero_cal_wait(ctx, EM_OP_DFT, key) || (info != NULL);
        const uint64_t sig = cal_wait ? 0ull : ++ctx->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        const uint64_t commit_up =
            host_sec_ns([NSProcessInfo processInfo].systemUptime);
        const uint64_t t_commit = bm_cpu_now_ns();
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_em_dft_accum_frange(
            desc, (const float *)e_b.contents, (const float *)h_b.contents,
            (const float *)freqs_b.contents, (float *)dft_re_b.contents,
            (float *)dft_im_b.contents, sp.cpu_0, sp.cpu_1, threads);
        const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

        int gpu_early = 0;
        bm_status gpu_st = BM_OK;
        if (cal_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            } else {
                const CFTimeInterval gs = cb.GPUStartTime;
                const CFTimeInterval ge = cb.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            if (!gpu_early) {
                gpu_st = wait_event_spin(ctx, sig);
            }
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        const uint64_t gpu_wall = bm_cpu_now_ns() - t_commit;
        if (gpu_st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return gpu_st;
        }
        if (cpu_st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return cpu_st;
        }
        hetero_record(ctx, EM_OP_DFT, key, (double)(sp.gpu_1 - sp.gpu_0),
                      (double)(sp.cpu_1 - sp.cpu_0), commit_up, cb, cpu_dur,
                      gpu_wall, cal_wait, gpu_early);

        if (sp.guard > 0u) {
            st = bm_cpu_em_dft_accum_frange(
                desc, (const float *)e_b.contents, (const float *)h_b.contents,
                (const float *)freqs_b.contents, (float *)dft_re_b.contents,
                (float *)dft_im_b.contents, 0u, sp.guard, threads);
            if (st == BM_OK) {
                st = bm_cpu_em_dft_accum_frange(
                    desc, (const float *)e_b.contents,
                    (const float *)h_b.contents,
                    (const float *)freqs_b.contents, (float *)dft_re_b.contents,
                    (float *)dft_im_b.contents, sp.gpu_1, sp.gpu_1 + sp.guard,
                    threads);
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK) {
            fill_info(info, gpu_ns, bi, bo);
        }
        return st;
    }
}

bm_status bm_gpu_em_poynting_f32(bm_gpu_em *ctx,
                                 const bm_em_poynting_desc *desc,
                                 void *dft_re_ptr, void *dft_im_ptr,
                                 void *s_out_ptr, void *flux_ptr,
                                 const bm_em_params *params, bm_em_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_em_poynting_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_em_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> dft_re_b = (__bridge id<MTLBuffer>)dft_re_ptr;
        id<MTLBuffer> dft_im_b = (__bridge id<MTLBuffer>)dft_im_ptr;
        id<MTLBuffer> s_out_b = (__bridge id<MTLBuffer>)s_out_ptr;
        id<MTLBuffer> flux_b = (__bridge id<MTLBuffer>)flux_ptr;

        const size_t pix = (size_t)desc->width * desc->height;
        const size_t d_bytes = pix * desc->n_freqs * 6u * sizeof(float);
        const size_t s_bytes = pix * desc->n_freqs * 3u * sizeof(float);
        const size_t fl_bytes = (size_t)desc->n_freqs * sizeof(float);
        if (!check_range(dft_re_b, 0u, d_bytes, 4u) ||
            !check_range(dft_im_b, 0u, d_bytes, 4u) ||
            !check_range(s_out_b, 0u, s_bytes, 4u) ||
            !check_range(flux_b, 0u, fl_bytes, 4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(s_out_b, 0u, s_bytes, flux_b, 0u, fl_bytes) ||
            bufs_overlap(s_out_b, 0u, s_bytes, dft_re_b, 0u, d_bytes) ||
            bufs_overlap(s_out_b, 0u, s_bytes, dft_im_b, 0u, d_bytes) ||
            bufs_overlap(flux_b, 0u, fl_bytes, dft_re_b, 0u, d_bytes) ||
            bufs_overlap(flux_b, 0u, fl_bytes, dft_im_b, 0u, d_bytes)) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(dft_re_b) || is_private_buf(dft_im_b) ||
            is_private_buf(s_out_b) || is_private_buf(flux_b);
        if ((ctx->mode == BM_EM_CPU || ctx->mode == BM_EM_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t bi = 2ull * (uint64_t)d_bytes;
        const uint64_t bo = (uint64_t)s_bytes + (uint64_t)fl_bytes;
        const bm_em_mode eff = resolve_mode(
            ctx->mode, any_priv, em_auto_work(pix, desc->n_freqs),
            EM_AUTO_CUT_POYNTING,
            ((uint64_t)pix * desc->n_freqs >= 524288ull));
        const uint32_t threads = params ? params->threads : 0u;

        if (eff == BM_EM_CPU) {
            st = bm_cpu_em_poynting_f32(
                desc, (const float *)dft_re_b.contents,
                (const float *)dft_im_b.contents, (float *)s_out_b.contents,
                (float *)flux_b.contents, params);
            if (st == BM_OK) {
                fill_info(info, 0.0, bi, bo);
            }
            return st;
        }

        pthread_mutex_lock(&ctx->lock);
        if (check_pso_tg(ctx->cache->poynting_pass1, EM_POYNTING_TG) != BM_OK ||
            check_pso_tg(ctx->cache->poynting_reduce, EM_POYNTING_TG) !=
                BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_UNSUPPORTED;
        }
        const uint64_t key =
            shape_key_5(desc->width, desc->height, desc->n_freqs,
                        (uint32_t)desc->normal_axis, 0u);
        em_slab_split sp;
        memset(&sp, 0, sizeof sp);

        if (eff == BM_EM_HETERO) {
            double frac = hetero_choose_frac(ctx, EM_OP_POYNTING, key,
                                             (double)desc->n_freqs, 0.65);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                st = bm_cpu_em_poynting_f32(
                    desc, (const float *)dft_re_b.contents,
                    (const float *)dft_im_b.contents, (float *)s_out_b.contents,
                    (float *)flux_b.contents, params);
                if (st == BM_OK) {
                    fill_info(info, 0.0, bi, bo);
                }
                return st;
            }
            sp = plan_slab_split((uint64_t)pix * sizeof(float), desc->n_freqs,
                                 3u, frac);
        }

        const uint32_t gf0 = sp.can_split ? sp.gpu_0 : 0u;
        const uint32_t gf1 = sp.can_split ? sp.gpu_1 : desc->n_freqs;
        const uint32_t n_tg = choose_poynting_ntg((uint64_t)pix);
        size_t part_bytes = 0u;
        if (mul_sz_ovf((size_t)(gf1 - gf0) * n_tg, 2u * sizeof(float),
                       &part_bytes) ||
            !ensure_priv(ctx->sync_scratch, ctx->dev, EM_SC_PARTIALS,
                         part_bytes)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        float cpu_flux_stack[256];
        float *cpu_flux = NULL;
        const uint32_t cpu_f_cnt = sp.can_split ? (sp.cpu_1 - sp.cpu_0) : 0u;
        if (sp.can_split) {
            if (cpu_f_cnt <= 256u) {
                cpu_flux = cpu_flux_stack;
            } else {
                cpu_flux = (float *)malloc((size_t)cpu_f_cnt * sizeof(float));
                if (cpu_flux == NULL) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            if (cpu_flux != NULL && cpu_flux != cpu_flux_stack) {
                free(cpu_flux);
            }
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        encode_poynting_frange(enc, ctx->cache, desc, dft_re_b, 0u, dft_im_b,
                               0u, s_out_b, 0u, flux_b, 0u,
                               ctx->sync_scratch->_priv[EM_SC_PARTIALS], gf0,
                               gf1);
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
            want_hetero_cal_wait(ctx, EM_OP_POYNTING, key) || (info != NULL);
        const uint64_t sig = cal_wait ? 0ull : ++ctx->signal;
        if (!cal_wait) {
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        const uint64_t commit_up =
            host_sec_ns([NSProcessInfo processInfo].systemUptime);
        const uint64_t t_commit = bm_cpu_now_ns();
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_cpu_em_poynting_frange(desc, (const float *)dft_re_b.contents,
                                  (const float *)dft_im_b.contents,
                                  (float *)s_out_b.contents, cpu_flux, sp.cpu_0,
                                  sp.cpu_1, sp.cpu_0, threads);
        const uint64_t cpu_dur = bm_cpu_now_ns() - t_cpu0;

        int gpu_early = 0;
        bm_status gpu_st = BM_OK;
        if (cal_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            } else {
                const CFTimeInterval gs = cb.GPUStartTime;
                const CFTimeInterval ge = cb.GPUEndTime;
                gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            if (!gpu_early) {
                gpu_st = wait_event_spin(ctx, sig);
            }
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }
        const uint64_t gpu_wall = bm_cpu_now_ns() - t_commit;
        if (gpu_st != BM_OK) {
            if (cpu_flux != cpu_flux_stack) {
                free(cpu_flux);
            }
            pthread_mutex_unlock(&ctx->lock);
            return gpu_st;
        }
        hetero_record(ctx, EM_OP_POYNTING, key, (double)(sp.gpu_1 - sp.gpu_0),
                      (double)(sp.cpu_1 - sp.cpu_0), commit_up, cb, cpu_dur,
                      gpu_wall, cal_wait, gpu_early);

        // Post-join: copy CPU flux values into flux_out and fill any guard seams.
        float *flux_c = (float *)flux_b.contents;
        memcpy(flux_c + sp.cpu_0, cpu_flux, (size_t)cpu_f_cnt * sizeof(float));
        if (cpu_flux != cpu_flux_stack) {
            free(cpu_flux);
        }
        if (sp.guard > 0u) {
            bm_cpu_em_poynting_frange(desc, (const float *)dft_re_b.contents,
                                      (const float *)dft_im_b.contents,
                                      (float *)s_out_b.contents, flux_c, 0u,
                                      sp.guard, 0u, threads);
            bm_cpu_em_poynting_frange(desc, (const float *)dft_re_b.contents,
                                      (const float *)dft_im_b.contents,
                                      (float *)s_out_b.contents, flux_c,
                                      sp.gpu_1, sp.gpu_1 + sp.guard, 0u,
                                      threads);
        }
        pthread_mutex_unlock(&ctx->lock);
        fill_info(info, gpu_ns, bi, bo);
        return BM_OK;
    }
}
