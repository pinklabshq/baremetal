// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/nbody.h>
#include <baremetal/timing.h>

// Hidden CPU helpers defined in src/cpu_nbody.c for zero-copy whole-machine
// unified-memory execution.
__attribute__((visibility("hidden"))) void
bm_nbody_lj_grid_dims(float lx, float ly, float lz, float min_h, uint32_t n,
                      uint32_t *nx_out, uint32_t *ny_out, uint32_t *nz_out);

__attribute__((visibility("hidden"))) bm_status bm_cpu_nbody_direct_range(
    const bm_nbody_direct_desc *desc, const bm_nbody_vec4f *pos_mass,
    bm_nbody_vec4f *acc_pot, uint32_t i_start, uint32_t i_end,
    uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_nbody_lj_build_cells(
    const bm_nbody_vec4f *pos_in, uint32_t n, float lx, float ly, float lz,
    uint32_t nx, uint32_t ny, uint32_t nz, bm_nbody_vec4f *sorted_pos,
    uint32_t *sorted_orig, uint32_t *cell_start, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_nbody_lj_forces_sorted_range(
    const bm_nbody_lj_desc *desc, const bm_nbody_vec4f *sorted_pos,
    const uint32_t *sorted_orig, const uint32_t *cell_start, uint32_t nx,
    uint32_t ny, uint32_t nz, uint32_t s_start, uint32_t s_end,
    bm_nbody_vec4f *force_out, int write_sorted_order,
    bm_nbody_lj_thermo *thermo_out, uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_nbody_lj_scatter_forces(const bm_nbody_vec4f *sorted_force,
                               const uint32_t *sorted_orig,
                               bm_nbody_vec4f *force_out, uint32_t count,
                               uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_nbody_kde_direct_range(
    const bm_nbody_kde_desc *desc, const bm_nbody_vec4f *pos_mass,
    float *rho_out, uint32_t i_start, uint32_t i_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_nbody_kde_cell_sorted_range(const bm_nbody_kde_desc *desc,
                                   const bm_nbody_vec4f *spos,
                                   const uint32_t *sorig,
                                   const uint32_t *cstart, uint32_t nx,
                                   uint32_t ny, uint32_t nz, uint32_t s_start,
                                   uint32_t s_end, float *rho_out,
                                   int write_sorted_order, uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_nbody_kde_scatter_rho(const float *sorted_rho,
                             const uint32_t *sorted_orig, float *rho_out,
                             uint32_t count, uint32_t threads);

#define NBODY_PI 3.14159265358979323846264338327950288
#define NBODY_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define NBODY_HETERO_RATE_WEIGHT 0.5
#define NBODY_HETERO_SNAP_RATIO 1.35
#define NBODY_HETERO_OH_CAP_NS 2000000ull
#define NBODY_HETERO_HYSTERESIS 0.015
#define NBODY_HETERO_MIN_FRAC 0.45
#define NBODY_HETERO_MAX_FRAC 0.97

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_nbody_mode m)
{
    return m >= BM_NBODY_AUTO && m <= BM_NBODY_HETERO;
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

static inline uint32_t clamp_tg(id<MTLComputePipelineState> pso, uint32_t want)
{
    uint32_t mx = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    return want <= mx ? want : mx;
}

static inline float effective_lj_rcut(const bm_nbody_lj_desc *d)
{
    return d->r_cut == 0.0f ? (2.5f * d->sigma) : d->r_cut;
}

static void lj_shift_constants(const bm_nbody_lj_desc *d, float *rc_out,
                               float *v_cut_out, float *f_cut_out)
{
    float rc = effective_lj_rcut(d);
    double sr = (double)d->sigma / (double)rc;
    double sr2 = sr * sr;
    double sr6 = sr2 * sr2 * sr2;
    double sr12 = sr6 * sr6;
    double vc = 4.0 * (double)d->eps * (sr12 - sr6);
    double fc = 24.0 * (double)d->eps * (2.0 * sr12 - sr6) / (double)rc;
    *rc_out = rc;
    *v_cut_out = (d->shift_mode == BM_NBODY_LJ_SHIFT_NONE) ? 0.0f : (float)vc;
    *f_cut_out = (d->shift_mode == BM_NBODY_LJ_SHIFT_FORCE) ? (float)fc : 0.0f;
}

static double kde_norm_factor(bm_nbody_kde_kernel k, double h)
{
    double h3 = h * h * h;
    if (k == BM_NBODY_KDE_GAUSSIAN) {
        double s = h * sqrt(2.0 * NBODY_PI);
        return 1.0 / (s * s * s);
    }
    if (k == BM_NBODY_KDE_EPANECHNIKOV) {
        return 15.0 / (8.0 * NBODY_PI * h3);
    }
    return 1.0 / (NBODY_PI * h3);
}

// ---------------------------------------------------------------------------
// Shared Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_direct_params {
    uint32_t n;
    uint32_t i_start;
    uint32_t i_end;
    uint32_t compute_pot;
    uint32_t verlet_mode; // 0=direct, 1=init, 2=step, 3=final
    uint32_t has_acc_out;
    uint32_t copy_pos;
    uint32_t split_j;
    float G;
    float eps2;
    float dt;
    float hdt;
} gpu_direct_params;

typedef struct gpu_lj_grid_params {
    uint32_t n;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t ncells;
    uint32_t nblocks;
    uint32_t conditional;
    uint32_t has_vel;
    uint32_t has_force_in;
    uint32_t has_force_out;
    float lx;
    float ly;
    float lz;
    float inv_lx;
    float inv_ly;
    float inv_lz;
    float dt;
    float hdt;
    float max_disp2;
    uint32_t force_rebuild;
} gpu_lj_grid_params;

typedef struct gpu_lj_force_params {
    uint32_t n;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t ncells;
    uint32_t s_start;
    uint32_t s_end;
    uint32_t write_sorted;
    uint32_t want_thermo;
    uint32_t shift_mode;
    uint32_t num_tgs;
    uint32_t pad0;
    float lx;
    float ly;
    float lz;
    float hlx;
    float hly;
    float hlz;
    float sigma2;
    float eps4;
    float eps24;
    float rc;
    float rc2;
    float v_cut;
    float f_cut;
    float pad1;
} gpu_lj_force_params;

typedef struct gpu_kde_params {
    uint32_t n;
    uint32_t i_start;
    uint32_t i_end;
    uint32_t kernel_kind;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t ncells;
    uint32_t write_sorted;
    uint32_t pad0;
    float lx;
    float ly;
    float lz;
    float hlx;
    float hly;
    float hlz;
    float inv_h2;
    float norm;
    float pad1;
    float pad2;
} gpu_kde_params;

// ---------------------------------------------------------------------------
// Metal Shader Library Source (Compiled at Runtime under MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *nbody_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct DirectP {\n"
        "    uint n, i_start, i_end, compute_pot;\n"
        "    uint verlet_mode, has_acc_out, copy_pos, split_j;\n"
        "    float G, eps2, dt, hdt;\n"
        "};\n"
        "\n"
        "struct LjGridP {\n"
        "    uint n, nx, ny, nz, ncells, nblocks;\n"
        "    uint conditional, has_vel, has_force_in, has_force_out;\n"
        "    float lx, ly, lz, inv_lx, inv_ly, inv_lz;\n"
        "    float dt, hdt, max_disp2;\n"
        "    uint force_rebuild;\n"
        "};\n"
        "\n"
        "struct LjForceP {\n"
        "    uint n, nx, ny, nz, ncells, s_start, s_end;\n"
        "    uint write_sorted, want_thermo, shift_mode, num_tgs, pad0;\n"
        "    float lx, ly, lz, hlx, hly, hlz;\n"
        "    float sigma2, eps4, eps24, rc, rc2, v_cut, f_cut, pad1;\n"
        "};\n"
        "\n"
        "struct KdeP {\n"
        "    uint n, i_start, i_end, kernel_kind;\n"
        "    uint nx, ny, nz, ncells, write_sorted, pad0;\n"
        "    float lx, ly, lz, hlx, hly, hlz;\n"
        "    float inv_h2, norm, pad1, pad2;\n"
        "};\n"
        "\n"
        "// On M4 G16, native fast::rsqrt already delivers ~23-bit single precision\n"
        "// (identical rel_l2=9.42e-7 vs double to precise::rsqrt) at 1.2x-1.6x speed.\n"
        "static inline float nbody_rsqrt(float r2) {\n"
        "    return metal::fast::rsqrt(r2);\n"
        "}\n"
        "\n"
        "static inline void write_direct_epilogue(\n"
        "    uint idx, float4 tp, float3 a, float pot, constant DirectP &p,\n"
        "    device const float4 *vel_in, device float4 *pos_out,\n"
        "    device float4 *vel_out, device float4 *acc_out)\n"
        "{\n"
        "    float3 ag = a * p.G;\n"
        "    float pg = (p.compute_pot != 0u) ? (-p.G * pot) : 0.0f;\n"
        "    if (p.verlet_mode == 0u) {\n"
        "        acc_out[idx] = float4(ag, pg);\n"
        "    } else if (p.verlet_mode == 1u) {\n"
        "        float3 v0 = vel_in[idx].xyz;\n"
        "        float3 vh = fma(float3(p.hdt), ag, v0);\n"
        "        float3 xn = fma(float3(p.dt), vh, tp.xyz);\n"
        "        pos_out[idx] = float4(xn, tp.w);\n"
        "        vel_out[idx] = float4(vh, 0.0f);\n"
        "    } else if (p.verlet_mode == 2u) {\n"
        "        float3 vh = vel_in[idx].xyz;\n"
        "        float3 vn = fma(float3(p.hdt), ag, vh);\n"
        "        float3 vh_next = fma(float3(p.hdt), ag, vn);\n"
        "        float3 xn = fma(float3(p.dt), vh_next, tp.xyz);\n"
        "        pos_out[idx] = float4(xn, tp.w);\n"
        "        vel_out[idx] = float4(vh_next, 0.0f);\n"
        "    } else {\n"
        "        float3 vh = vel_in[idx].xyz;\n"
        "        float3 vn = fma(float3(p.hdt), ag, vh);\n"
        "        vel_out[idx] = float4(vn, 0.0f);\n"
        "        if (p.copy_pos != 0u) {\n"
        "            pos_out[idx] = tp;\n"
        "        }\n"
        "        if (p.has_acc_out != 0u) {\n"
        "            acc_out[idx] = float4(ag, pg);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "#define PAIR_STEP_NOPOT(tp, s, ax, ay, az, eps2) do { \\\n"
        "    float dx = s.x - tp.x; float dy = s.y - tp.y; float dz = s.z - tp.z; \\\n"
        "    float r2 = fma(dx, dx, fma(dy, dy, fma(dz, dz, eps2))); \\\n"
        "    float inv = nbody_rsqrt(r2); \\\n"
        "    float sc = (s.w * inv) * (inv * inv); \\\n"
        "    ax = fma(dx, sc, ax); ay = fma(dy, sc, ay); az = fma(dz, sc, az); \\\n"
        "} while (0)\n"
        "\n"
        "#define PAIR_STEP_POT(tp, ti, s, sj, ax, ay, az, pot, eps2, check_self) do { \\\n"
        "    float dx = s.x - tp.x; float dy = s.y - tp.y; float dz = s.z - tp.z; \\\n"
        "    float r2 = fma(dx, dx, fma(dy, dy, fma(dz, dz, eps2))); \\\n"
        "    float inv = nbody_rsqrt(r2); \\\n"
        "    float mi = s.w * inv; \\\n"
        "    float sc = mi * (inv * inv); \\\n"
        "    ax = fma(dx, sc, ax); ay = fma(dy, sc, ay); az = fma(dz, sc, az); \\\n"
        "    if (check_self) { pot += (sj == ti) ? 0.0f : mi; } else { pot += mi; } \\\n"
        "} while (0)\n"
        "\n"
        "// 128-thread, 2-target/thread low-register tiled N-Body (2 KiB TG RAM, N >= 48K)\n"
        "kernel void nbody_direct_t128_r2(\n"
        "    device const float4 *pos_in [[buffer(0)]],\n"
        "    device const float4 *vel_in [[buffer(1)]],\n"
        "    device float4 *pos_out [[buffer(2)]],\n"
        "    device float4 *vel_out [[buffer(3)]],\n"
        "    device float4 *acc_out [[buffer(4)]],\n"
        "    constant DirectP &p [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float4 sh[128];\n"
        "    uint base = p.i_start + tgid * 256u + lid;\n"
        "    uint i0 = base, i1 = base + 128u;\n"
        "    float3 tp0 = (i0 < p.i_end) ? pos_in[i0].xyz : float3(0.0f);\n"
        "    float3 tp1 = (i1 < p.i_end) ? pos_in[i1].xyz : float3(0.0f);\n"
        "    float ax0 = 0.0f, ay0 = 0.0f, az0 = 0.0f, pt0 = 0.0f;\n"
        "    float ax1 = 0.0f, ay1 = 0.0f, az1 = 0.0f, pt1 = 0.0f;\n"
        "    float eps2 = p.eps2;\n"
        "    uint n = p.n;\n"
        "    bool do_pot = (p.compute_pot != 0u);\n"
        "    for (uint t = 0u; t < n; t += 128u) {\n"
        "        uint j = t + lid;\n"
        "        sh[lid] = (j < n) ? pos_in[j] : float4(0.0f);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint cnt = min(128u, n - t);\n"
        "        if (!do_pot) {\n"
        "            for (uint k = 0u; k < cnt; k++) {\n"
        "                float4 s = sh[k];\n"
        "                PAIR_STEP_NOPOT(tp0, s, ax0, ay0, az0, eps2);\n"
        "                PAIR_STEP_NOPOT(tp1, s, ax1, ay1, az1, eps2);\n"
        "            }\n"
        "        } else {\n"
        "            bool diag = (t + 128u > p.i_start + tgid * 256u) &&\n"
        "                        (t < p.i_start + tgid * 256u + 256u);\n"
        "            if (diag) {\n"
        "                for (uint k = 0u; k < cnt; k++) {\n"
        "                    float4 s = sh[k]; uint sj = t + k;\n"
        "                    PAIR_STEP_POT(tp0, i0, s, sj, ax0, ay0, az0, pt0, eps2, true);\n"
        "                    PAIR_STEP_POT(tp1, i1, s, sj, ax1, ay1, az1, pt1, eps2, true);\n"
        "                }\n"
        "            } else {\n"
        "                for (uint k = 0u; k < cnt; k++) {\n"
        "                    float4 s = sh[k]; uint sj = t + k;\n"
        "                    PAIR_STEP_POT(tp0, i0, s, sj, ax0, ay0, az0, pt0, eps2, false);\n"
        "                    PAIR_STEP_POT(tp1, i1, s, sj, ax1, ay1, az1, pt1, eps2, false);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (i0 < p.i_end) write_direct_epilogue(i0, pos_in[i0], float3(ax0, ay0, az0), pt0, p, vel_in, pos_out, vel_out, acc_out);\n"
        "    if (i1 < p.i_end) write_direct_epilogue(i1, pos_in[i1], float3(ax1, ay1, az1), pt1, p, vel_in, pos_out, vel_out, acc_out);\n"
        "}\n"
        "\n"
        "// 64-thread, 2-target/thread low-register tiled N-Body (1 KiB TG RAM, N ~ 32K)\n"
        "kernel void nbody_direct_t64_r2(\n"
        "    device const float4 *pos_in [[buffer(0)]],\n"
        "    device const float4 *vel_in [[buffer(1)]],\n"
        "    device float4 *pos_out [[buffer(2)]],\n"
        "    device float4 *vel_out [[buffer(3)]],\n"
        "    device float4 *acc_out [[buffer(4)]],\n"
        "    constant DirectP &p [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float4 sh[64];\n"
        "    uint base = p.i_start + tgid * 128u + lid;\n"
        "    uint i0 = base, i1 = base + 64u;\n"
        "    float3 tp0 = (i0 < p.i_end) ? pos_in[i0].xyz : float3(0.0f);\n"
        "    float3 tp1 = (i1 < p.i_end) ? pos_in[i1].xyz : float3(0.0f);\n"
        "    float ax0 = 0.0f, ay0 = 0.0f, az0 = 0.0f, pt0 = 0.0f;\n"
        "    float ax1 = 0.0f, ay1 = 0.0f, az1 = 0.0f, pt1 = 0.0f;\n"
        "    float eps2 = p.eps2;\n"
        "    uint n = p.n;\n"
        "    bool do_pot = (p.compute_pot != 0u);\n"
        "    for (uint t = 0u; t < n; t += 64u) {\n"
        "        uint j = t + lid;\n"
        "        sh[lid] = (j < n) ? pos_in[j] : float4(0.0f);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint cnt = min(64u, n - t);\n"
        "        if (!do_pot) {\n"
        "            for (uint k = 0u; k < cnt; k++) {\n"
        "                float4 s = sh[k];\n"
        "                PAIR_STEP_NOPOT(tp0, s, ax0, ay0, az0, eps2);\n"
        "                PAIR_STEP_NOPOT(tp1, s, ax1, ay1, az1, eps2);\n"
        "            }\n"
        "        } else {\n"
        "            bool diag = (t + 64u > p.i_start + tgid * 128u) &&\n"
        "                        (t < p.i_start + tgid * 128u + 128u);\n"
        "            if (diag) {\n"
        "                for (uint k = 0u; k < cnt; k++) {\n"
        "                    float4 s = sh[k]; uint sj = t + k;\n"
        "                    PAIR_STEP_POT(tp0, i0, s, sj, ax0, ay0, az0, pt0, eps2, true);\n"
        "                    PAIR_STEP_POT(tp1, i1, s, sj, ax1, ay1, az1, pt1, eps2, true);\n"
        "                }\n"
        "            } else {\n"
        "                for (uint k = 0u; k < cnt; k++) {\n"
        "                    float4 s = sh[k]; uint sj = t + k;\n"
        "                    PAIR_STEP_POT(tp0, i0, s, sj, ax0, ay0, az0, pt0, eps2, false);\n"
        "                    PAIR_STEP_POT(tp1, i1, s, sj, ax1, ay1, az1, pt1, eps2, false);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (i0 < p.i_end) write_direct_epilogue(i0, pos_in[i0], float3(ax0, ay0, az0), pt0, p, vel_in, pos_out, vel_out, acc_out);\n"
        "    if (i1 < p.i_end) write_direct_epilogue(i1, pos_in[i1], float3(ax1, ay1, az1), pt1, p, vel_in, pos_out, vel_out, acc_out);\n"
        "}\n"
        "\n"
        "// 2D Split-J barrier-free simd_broadcast N-Body (32 threads, 0 B TG RAM, N=2K-16K)\n"
        "kernel void nbody_direct_splitj_t32_r2(\n"
        "    device const float4 *pos_in [[buffer(0)]],\n"
        "    device float4 *partials [[buffer(1)]],\n"
        "    constant DirectP &p [[buffer(2)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 lid2 [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint lid = lid2.x;\n"
        "    uint base = p.i_start + tgid.x * 64u + lid;\n"
        "    uint i0 = base, i1 = base + 32u;\n"
        "    uint sidx = tgid.y;\n"
        "    uint j_start = uint((ulong(p.n) * sidx) / p.split_j);\n"
        "    uint j_end = uint((ulong(p.n) * (sidx + 1u)) / p.split_j);\n"
        "    float3 tp0 = (i0 < p.i_end) ? pos_in[i0].xyz : float3(0.0f);\n"
        "    float3 tp1 = (i1 < p.i_end) ? pos_in[i1].xyz : float3(0.0f);\n"
        "    float ax0 = 0.0f, ay0 = 0.0f, az0 = 0.0f, pt0 = 0.0f;\n"
        "    float ax1 = 0.0f, ay1 = 0.0f, az1 = 0.0f, pt1 = 0.0f;\n"
        "    float eps2 = p.eps2;\n"
        "    bool do_pot = (p.compute_pot != 0u);\n"
        "    for (uint t = j_start; t < j_end; t += 32u) {\n"
        "        uint j = t + lid;\n"
        "        float4 my_s = (j < j_end) ? pos_in[j] : float4(0.0f);\n"
        "        uint cnt = min(32u, j_end - t);\n"
        "        if (!do_pot) {\n"
        "            for (uint k = 0u; k < cnt; k++) {\n"
        "                float4 s = simd_broadcast(my_s, ushort(k));\n"
        "                PAIR_STEP_NOPOT(tp0, s, ax0, ay0, az0, eps2);\n"
        "                PAIR_STEP_NOPOT(tp1, s, ax1, ay1, az1, eps2);\n"
        "            }\n"
        "        } else {\n"
        "            for (uint k = 0u; k < cnt; k++) {\n"
        "                float4 s = simd_broadcast(my_s, ushort(k));\n"
        "                uint sj = t + k;\n"
        "                PAIR_STEP_POT(tp0, i0, s, sj, ax0, ay0, az0, pt0, eps2, true);\n"
        "                PAIR_STEP_POT(tp1, i1, s, sj, ax1, ay1, az1, pt1, eps2, true);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint count = p.i_end - p.i_start;\n"
        "    ulong soff = ulong(sidx) * count;\n"
        "    if (i0 < p.i_end) partials[soff + (i0 - p.i_start)] = float4(ax0, ay0, az0, pt0);\n"
        "    if (i1 < p.i_end) partials[soff + (i1 - p.i_start)] = float4(ax1, ay1, az1, pt1);\n"
        "}\n"
        "\n"
        "kernel void nbody_direct_splitj_reduce(\n"
        "    device const float4 *pos_in [[buffer(0)]],\n"
        "    device const float4 *vel_in [[buffer(1)]],\n"
        "    device const float4 *partials [[buffer(2)]],\n"
        "    device float4 *pos_out [[buffer(3)]],\n"
        "    device float4 *vel_out [[buffer(4)]],\n"
        "    device float4 *acc_out [[buffer(5)]],\n"
        "    constant DirectP &p [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    uint count = p.i_end - p.i_start;\n"
        "    if (gid >= count) return;\n"
        "    float4 sum = float4(0.0f);\n"
        "    for (uint s = 0u; s < p.split_j; s++) {\n"
        "        sum += partials[ulong(s) * count + gid];\n"
        "    }\n"
        "    uint idx = p.i_start + gid;\n"
        "    write_direct_epilogue(idx, pos_in[idx], sum.xyz, sum.w, p,\n"
        "                          vel_in, pos_out, vel_out, acc_out);\n"
        "}\n"
        "\n"
        "kernel void nbody_verlet_kick_drift(\n"
        "    device const float4 *pos_in [[buffer(0)]],\n"
        "    device const float4 *vel_in [[buffer(1)]],\n"
        "    device const float4 *acc_in [[buffer(2)]],\n"
        "    device float4 *pos_out [[buffer(3)]],\n"
        "    device float4 *vel_out [[buffer(4)]],\n"
        "    constant DirectP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.n) return;\n"
        "    float4 pm = pos_in[gid];\n"
        "    float3 vh = fma(float3(p.hdt), acc_in[gid].xyz, vel_in[gid].xyz);\n"
        "    float3 xn = fma(float3(p.dt), vh, pm.xyz);\n"
        "    pos_out[gid] = float4(xn, pm.w);\n"
        "    vel_out[gid] = float4(vh, 0.0f);\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

static NSString *nbody_cell_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct LjGridP {\n"
        "    uint n, nx, ny, nz, ncells, nblocks;\n"
        "    uint conditional, has_vel, has_force_in, has_force_out;\n"
        "    float lx, ly, lz, inv_lx, inv_ly, inv_lz;\n"
        "    float dt, hdt, max_disp2;\n"
        "    uint force_rebuild;\n"
        "};\n"
        "\n"
        "struct LjForceP {\n"
        "    uint n, nx, ny, nz, ncells, s_start, s_end;\n"
        "    uint write_sorted, want_thermo, shift_mode, num_tgs, pad0;\n"
        "    float lx, ly, lz, hlx, hly, hlz;\n"
        "    float sigma2, eps4, eps24, rc, rc2, v_cut, f_cut, pad1;\n"
        "};\n"
        "\n"
        "struct KdeP {\n"
        "    uint n, i_start, i_end, kernel_kind;\n"
        "    uint nx, ny, nz, ncells, write_sorted, pad0;\n"
        "    float lx, ly, lz, hlx, hly, hlz;\n"
        "    float inv_h2, norm, pad1, pad2;\n"
        "};\n"
        "\n"
        "// On M4 G16, native fast::rsqrt already delivers ~23-bit single precision\n"
        "// (identical rel_l2=9.42e-7 vs double to precise::rsqrt) at 1.2x-1.6x speed.\n"
        "static inline float nbody_rsqrt(float r2) {\n"
        "    return metal::fast::rsqrt(r2);\n"
        "}\n"
        "\n"
        "static inline float wrap_f32(float x, float L) {\n"
        "    float w = x - L * floor(x / L);\n"
        "    return (w >= L || w < 0.0f) ? 0.0f : w;\n"
        "}\n"
        "\n"
        "static inline uint coord_cell(float w, float inv_L, uint nc) {\n"
        "    int c = int(floor(w * inv_L * float(nc)));\n"
        "    return uint(clamp(c, 0, int(nc) - 1));\n"
        "}\n"
        "\n"
        "static inline float min_img(float d, float L, float hL) {\n"
        "    d -= select(0.0f, L, d > hL);\n"
        "    d += select(0.0f, L, d < -hL);\n"
        "    return d;\n"
        "}\n"
        "\n"
        "static inline uint find_cell_bin(device const uint *cstart, uint ncells, uint s) {\n"
        "    uint lo = 0u, hi = ncells;\n"
        "    while (lo + 1u < hi) {\n"
        "        uint mid = lo + ((hi - lo) >> 1);\n"
        "        if (cstart[mid] <= s) lo = mid; else hi = mid;\n"
        "    }\n"
        "    while (lo + 1u < ncells && cstart[lo + 1u] <= s) lo++;\n"
        "    return lo;\n"
        "}\n"
        "\n"
        "kernel void lj_zero_counts(\n"
        "    device uint *cell_count [[buffer(0)]],\n"
        "    device const uint *flag [[buffer(1)]],\n"
        "    constant LjGridP &p [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (p.conditional != 0u && flag[0] == 0u) return;\n"
        "    if (gid < p.ncells) cell_count[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void lj_bin_count(\n"
        "    device const float4 *pos_in [[buffer(0)]],\n"
        "    device atomic_uint *cell_count [[buffer(1)]],\n"
        "    device uint *part_cell [[buffer(2)]],\n"
        "    device uint *part_slot [[buffer(3)]],\n"
        "    device const uint *flag [[buffer(4)]],\n"
        "    constant LjGridP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (p.conditional != 0u && flag[0] == 0u) return;\n"
        "    if (gid >= p.n) return;\n"
        "    float4 pm = pos_in[gid];\n"
        "    float wx = wrap_f32(pm.x, p.lx);\n"
        "    float wy = wrap_f32(pm.y, p.ly);\n"
        "    float wz = wrap_f32(pm.z, p.lz);\n"
        "    uint cx = coord_cell(wx, p.inv_lx, p.nx);\n"
        "    uint cy = coord_cell(wy, p.inv_ly, p.ny);\n"
        "    uint cz = coord_cell(wz, p.inv_lz, p.nz);\n"
        "    uint cid = (cz * p.ny + cy) * p.nx + cx;\n"
        "    uint slot = atomic_fetch_add_explicit(&cell_count[cid], 1u, memory_order_relaxed);\n"
        "    part_cell[gid] = cid;\n"
        "    part_slot[gid] = slot;\n"
        "}\n"
        "\n"
        "kernel void lj_scan_blocks(\n"
        "    device const uint *cell_count [[buffer(0)]],\n"
        "    device uint *cell_start [[buffer(1)]],\n"
        "    device uint *block_sums [[buffer(2)]],\n"
        "    device const uint *flag [[buffer(3)]],\n"
        "    constant LjGridP &p [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_idx [[thread_index_in_simdgroup]])\n"
        "{\n"
        "    threadgroup uint sg_tot[8];\n"
        "    threadgroup uint sg_pref[8];\n"
        "    threadgroup uint tg_total;\n"
        "    if (p.conditional != 0u && flag[0] == 0u) return;\n"
        "    uint base = tgid * 512u;\n"
        "    uint i0 = base + 2u * lid;\n"
        "    uint i1 = i0 + 1u;\n"
        "    uint a = (i0 < p.ncells) ? cell_count[i0] : 0u;\n"
        "    uint b = (i1 < p.ncells) ? cell_count[i1] : 0u;\n"
        "    uint ps = a + b;\n"
        "    uint sg_off = simd_prefix_exclusive_sum(ps);\n"
        "    if (sg_idx == 31u) sg_tot[sg_id] = sg_off + ps;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg_id == 0u) {\n"
        "        uint v = (sg_idx < 8u) ? sg_tot[sg_idx] : 0u;\n"
        "        uint pr = simd_prefix_exclusive_sum(v);\n"
        "        if (sg_idx < 8u) sg_pref[sg_idx] = pr;\n"
        "        if (sg_idx == 7u) tg_total = pr + v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint exc = sg_pref[sg_id] + sg_off;\n"
        "    if (i0 < p.ncells) cell_start[i0] = exc;\n"
        "    if (i1 < p.ncells) cell_start[i1] = exc + a;\n"
        "    if (lid == 0u) block_sums[tgid] = tg_total;\n"
        "}\n"
        "\n"
        "kernel void lj_scan_top(\n"
        "    device uint *block_sums [[buffer(0)]],\n"
        "    device uint *cell_start [[buffer(1)]],\n"
        "    device const uint *flag [[buffer(2)]],\n"
        "    constant LjGridP &p [[buffer(3)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_idx [[thread_index_in_simdgroup]])\n"
        "{\n"
        "    threadgroup uint sg_tot[8];\n"
        "    threadgroup uint sg_pref[8];\n"
        "    threadgroup uint tg_total;\n"
        "    if (p.conditional != 0u && flag[0] == 0u) return;\n"
        "    uint b0 = 4u * lid;\n"
        "    uint u0 = (b0 + 0u < p.nblocks) ? block_sums[b0 + 0u] : 0u;\n"
        "    uint u1 = (b0 + 1u < p.nblocks) ? block_sums[b0 + 1u] : 0u;\n"
        "    uint u2 = (b0 + 2u < p.nblocks) ? block_sums[b0 + 2u] : 0u;\n"
        "    uint u3 = (b0 + 3u < p.nblocks) ? block_sums[b0 + 3u] : 0u;\n"
        "    uint s = u0 + u1 + u2 + u3;\n"
        "    uint sg_off = simd_prefix_exclusive_sum(s);\n"
        "    if (sg_idx == 31u) sg_tot[sg_id] = sg_off + s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg_id == 0u) {\n"
        "        uint v = (sg_idx < 8u) ? sg_tot[sg_idx] : 0u;\n"
        "        uint pr = simd_prefix_exclusive_sum(v);\n"
        "        if (sg_idx < 8u) sg_pref[sg_idx] = pr;\n"
        "        if (sg_idx == 7u) tg_total = pr + v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint exc = sg_pref[sg_id] + sg_off;\n"
        "    if (b0 + 0u < p.nblocks) block_sums[b0 + 0u] = exc;\n"
        "    if (b0 + 1u < p.nblocks) block_sums[b0 + 1u] = exc + u0;\n"
        "    if (b0 + 2u < p.nblocks) block_sums[b0 + 2u] = exc + u0 + u1;\n"
        "    if (b0 + 3u < p.nblocks) block_sums[b0 + 3u] = exc + u0 + u1 + u2;\n"
        "    if (lid == 0u) cell_start[p.ncells] = tg_total;\n"
        "}\n"
        "\n"
        "kernel void lj_scan_add(\n"
        "    device uint *cell_start [[buffer(0)]],\n"
        "    device const uint *block_sums [[buffer(1)]],\n"
        "    device const uint *flag [[buffer(2)]],\n"
        "    constant LjGridP &p [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    if (p.conditional != 0u && flag[0] == 0u) return;\n"
        "    uint off = block_sums[tgid];\n"
        "    uint i0 = tgid * 512u + 2u * lid;\n"
        "    uint i1 = i0 + 1u;\n"
        "    if (i0 < p.ncells) cell_start[i0] += off;\n"
        "    if (i1 < p.ncells) cell_start[i1] += off;\n"
        "}\n"
        "\n"
        "kernel void lj_scatter(\n"
        "    device const float4 *pos_in [[buffer(0)]],\n"
        "    device const uint *part_cell [[buffer(1)]],\n"
        "    device const uint *part_slot [[buffer(2)]],\n"
        "    device const uint *cell_start [[buffer(3)]],\n"
        "    device float4 *sorted_pos [[buffer(4)]],\n"
        "    device uint *sorted_orig [[buffer(5)]],\n"
        "    device uint *sorted_cell [[buffer(6)]],\n"
        "    constant LjGridP &p [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.n) return;\n"
        "    uint cid = part_cell[gid];\n"
        "    uint dst = cell_start[cid] + part_slot[gid];\n"
        "    float4 pm = pos_in[gid];\n"
        "    sorted_pos[dst] = float4(wrap_f32(pm.x, p.lx),\n"
        "                             wrap_f32(pm.y, p.ly),\n"
        "                             wrap_f32(pm.z, p.lz), pm.w);\n"
        "    sorted_orig[dst] = gid;\n"
        "    sorted_cell[dst] = cid;\n"
        "}\n"
        "\n"
        "// Conditional rebuild copy+scatter for LJ Verlet neighbor skin\n"
        "kernel void lj_verlet_copy_for_rebuild(\n"
        "    device const float4 *spos [[buffer(0)]],\n"
        "    device const float4 *svel [[buffer(1)]],\n"
        "    device const uint *sorig [[buffer(2)]],\n"
        "    device float4 *tmp_pos [[buffer(3)]],\n"
        "    device float4 *tmp_vel [[buffer(4)]],\n"
        "    device uint *tmp_orig [[buffer(5)]],\n"
        "    device const uint *flag [[buffer(6)]],\n"
        "    constant LjGridP &p [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (p.conditional != 0u && flag[0] == 0u) return;\n"
        "    if (gid >= p.n) return;\n"
        "    tmp_pos[gid] = spos[gid];\n"
        "    tmp_vel[gid] = svel[gid];\n"
        "    tmp_orig[gid] = sorig[gid];\n"
        "}\n"
        "\n"
        "kernel void lj_verlet_scatter_rebuild(\n"
        "    device const float4 *tmp_pos [[buffer(0)]],\n"
        "    device const float4 *tmp_vel [[buffer(1)]],\n"
        "    device const uint *tmp_orig [[buffer(2)]],\n"
        "    device const uint *part_cell [[buffer(3)]],\n"
        "    device const uint *part_slot [[buffer(4)]],\n"
        "    device const uint *cell_start [[buffer(5)]],\n"
        "    device float4 *spos [[buffer(6)]],\n"
        "    device float4 *svel [[buffer(7)]],\n"
        "    device uint *sorig [[buffer(8)]],\n"
        "    device float4 *ref_pos [[buffer(9)]],\n"
        "    device const uint *flag [[buffer(10)]],\n"
        "    device uint *scell [[buffer(11)]],\n"
        "    constant LjGridP &p [[buffer(12)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (p.conditional != 0u && flag[0] == 0u) return;\n"
        "    if (gid >= p.n) return;\n"
        "    uint cid = part_cell[gid];\n"
        "    uint dst = cell_start[cid] + part_slot[gid];\n"
        "    float4 pm = tmp_pos[gid];\n"
        "    float4 wp = float4(wrap_f32(pm.x, p.lx),\n"
        "                       wrap_f32(pm.y, p.ly),\n"
        "                       wrap_f32(pm.z, p.lz), pm.w);\n"
        "    spos[dst] = wp;\n"
        "    ref_pos[dst] = wp;\n"
        "    svel[dst] = tmp_vel[gid];\n"
        "    sorig[dst] = tmp_orig[gid];\n"
        "    scell[dst] = cid;\n"
        "}\n"
        "\n"
        "kernel void lj_verlet_clear_flag(\n"
        "    device uint *flag [[buffer(0)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid == 0u) flag[0] = 0u;\n"
        "}\n"
        "\n"
        "kernel void lj_verlet_gather_init(\n"
        "    device const float4 *spos [[buffer(0)]],\n"
        "    device const uint *sorig [[buffer(1)]],\n"
        "    device const float4 *vel_in [[buffer(2)]],\n"
        "    device const float4 *force_in [[buffer(3)]],\n"
        "    device float4 *svel [[buffer(4)]],\n"
        "    device float4 *sforce [[buffer(5)]],\n"
        "    device float4 *ref_pos [[buffer(6)]],\n"
        "    device uint *flag [[buffer(7)]],\n"
        "    constant LjGridP &p [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid == 0u) flag[0] = 0u;\n"
        "    if (gid >= p.n) return;\n"
        "    uint oi = sorig[gid];\n"
        "    ref_pos[gid] = spos[gid];\n"
        "    float4 v = vel_in[oi];\n"
        "    svel[gid] = float4(v.xyz, 0.0f);\n"
        "    if (p.has_force_in != 0u) {\n"
        "        sforce[gid] = force_in[oi];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void lj_verlet_kick_drift(\n"
        "    device float4 *spos [[buffer(0)]],\n"
        "    device float4 *svel [[buffer(1)]],\n"
        "    device const float4 *sforce [[buffer(2)]],\n"
        "    device const float4 *ref_pos [[buffer(3)]],\n"
        "    device atomic_uint *flag [[buffer(4)]],\n"
        "    constant LjGridP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.n) return;\n"
        "    float4 pm = spos[gid];\n"
        "    float inv_m = (pm.w > 0.0f) ? (1.0f / pm.w) : 0.0f;\n"
        "    float hdt_m = p.hdt * inv_m;\n"
        "    float3 vh = fma(float3(hdt_m), sforce[gid].xyz, svel[gid].xyz);\n"
        "    svel[gid] = float4(vh, 0.0f);\n"
        "    float px = wrap_f32(fma(p.dt, vh.x, pm.x), p.lx);\n"
        "    float py = wrap_f32(fma(p.dt, vh.y, pm.y), p.ly);\n"
        "    float pz = wrap_f32(fma(p.dt, vh.z, pm.z), p.lz);\n"
        "    spos[gid] = float4(px, py, pz, pm.w);\n"
        "    if (p.force_rebuild != 0u) {\n"
        "        if (gid == 0u) atomic_store_explicit(&flag[0], 1u, memory_order_relaxed);\n"
        "    } else {\n"
        "        float4 rp = ref_pos[gid];\n"
        "        float dx = min_img(px - rp.x, p.lx, 0.5f * p.lx);\n"
        "        float dy = min_img(py - rp.y, p.ly, 0.5f * p.ly);\n"
        "        float dz = min_img(pz - rp.z, p.lz, 0.5f * p.lz);\n"
        "        if (fma(dx, dx, fma(dy, dy, dz * dz)) > p.max_disp2) {\n"
        "            atomic_store_explicit(&flag[0], 1u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void lj_verlet_kick2(\n"
        "    device const float4 *spos [[buffer(0)]],\n"
        "    device float4 *svel [[buffer(1)]],\n"
        "    device const float4 *sforce [[buffer(2)]],\n"
        "    constant LjGridP &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.n) return;\n"
        "    float m = spos[gid].w;\n"
        "    float inv_m = (m > 0.0f) ? (1.0f / m) : 0.0f;\n"
        "    float hdt_m = p.hdt * inv_m;\n"
        "    float3 v = fma(float3(hdt_m), sforce[gid].xyz, svel[gid].xyz);\n"
        "    svel[gid] = float4(v, 0.0f);\n"
        "}\n"
        "\n"
        "kernel void lj_verlet_scatter_out(\n"
        "    device const float4 *spos [[buffer(0)]],\n"
        "    device const float4 *svel [[buffer(1)]],\n"
        "    device const float4 *sforce [[buffer(2)]],\n"
        "    device const uint *sorig [[buffer(3)]],\n"
        "    device float4 *pos_out [[buffer(4)]],\n"
        "    device float4 *vel_out [[buffer(5)]],\n"
        "    device float4 *force_out [[buffer(6)]],\n"
        "    constant LjGridP &p [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.n) return;\n"
        "    uint oi = sorig[gid];\n"
        "    pos_out[oi] = spos[gid];\n"
        "    vel_out[oi] = svel[gid];\n"
        "    if (p.has_force_out != 0u) {\n"
        "        force_out[oi] = sforce[gid];\n"
        "    }\n"
        "}\n"
        "\n"
        "// 9-strip coalesced periodic 3D cell-list LJ 12-6 force & virial kernel\n"
        "// Uses pre-stored scell[s] (zero binary search) and dynamic TG size (64/128).\n"
        "kernel void lj_force_eval(\n"
        "    device const float4 *spos [[buffer(0)]],\n"
        "    device const uint *sorig [[buffer(1)]],\n"
        "    device const uint *cstart [[buffer(2)]],\n"
        "    device float4 *force_out [[buffer(3)]],\n"
        "    device float *tg_thermo [[buffer(4)]],\n"
        "    constant LjForceP &p [[buffer(5)]],\n"
        "    device const uint *scell [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]],\n"
        "    uint num_sg [[simdgroups_per_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_idx [[thread_index_in_simdgroup]])\n"
        "{\n"
        "    threadgroup float sm_t[8][8];\n"
        "    uint s = p.s_start + tgid * tg_sz + lid;\n"
        "    float fx = 0.0f, fy = 0.0f, fz = 0.0f, utot = 0.0f;\n"
        "    float wxx = 0.0f, wyy = 0.0f, wzz = 0.0f;\n"
        "    float wxy = 0.0f, wxz = 0.0f, wyz = 0.0f;\n"
        "    if (s < p.s_end) {\n"
        "        float4 pm = spos[s];\n"
        "        float px = pm.x, py = pm.y, pz = pm.z;\n"
        "        uint cid = scell[s];\n"
        "        uint nxy = p.nx * p.ny;\n"
        "        uint cz = cid / nxy;\n"
        "        uint rem = cid - cz * nxy;\n"
        "        uint cy = rem / p.nx;\n"
        "        uint cx = rem - cy * p.nx;\n"
        "        bool pot_shift = (p.shift_mode != 0u);\n"
        "        bool f_shift = (p.shift_mode == 2u);\n"
        "        bool do_th = (p.want_thermo != 0u);\n"
        "        bool is_int = (p.nx >= 5u && p.ny >= 5u && p.nz >= 5u &&\n"
        "                       cx > 0u && cx + 1u < p.nx &&\n"
        "                       cy > 0u && cy + 1u < p.ny &&\n"
        "                       cz > 0u && cz + 1u < p.nz);\n"
        "        if (is_int) {\n"
        "            // Fast path (~80%% of cells): zero periodic wrap, 9 single strips, zero min_img.\n"
        "            for (int dz = -1; dz <= 1; dz++) {\n"
        "                uint zbase = (cz + uint(dz)) * nxy;\n"
        "                for (int dy = -1; dy <= 1; dy++) {\n"
        "                    uint ybase = zbase + (cy + uint(dy)) * p.nx;\n"
        "                    uint j0 = cstart[ybase + cx - 1u];\n"
        "                    uint j1 = cstart[ybase + cx + 2u];\n"
        "                    for (uint j = j0; j < j1; j++) {\n"
        "                        float4 q = spos[j];\n"
        "                        float dx = px - q.x, dy_v = py - q.y, dz_v = pz - q.z;\n"
        "                        float r2 = fma(dx, dx, fma(dy_v, dy_v, dz_v * dz_v));\n"
        "                        if (r2 > 0.0f && r2 < p.rc2) {\n"
        "                            float inv_r = nbody_rsqrt(r2);\n"
        "                            float inv_r2 = inv_r * inv_r;\n"
        "                            float sr2 = p.sigma2 * inv_r2;\n"
        "                            float sr6 = sr2 * sr2 * sr2;\n"
        "                            float fs = p.eps24 * sr6 * fma(2.0f, sr6, -1.0f) * inv_r2;\n"
        "                            float pot = p.eps4 * sr6 * (sr6 - 1.0f);\n"
        "                            if (pot_shift) pot -= p.v_cut;\n"
        "                            if (f_shift) {\n"
        "                                fs = fma(-p.f_cut, inv_r, fs);\n"
        "                                pot = fma(p.f_cut, fma(r2, inv_r, -p.rc), pot);\n"
        "                            }\n"
        "                            float lfx = fs * dx, lfy = fs * dy_v, lfz = fs * dz_v;\n"
        "                            fx += lfx; fy += lfy; fz += lfz; utot += pot;\n"
        "                            if (do_th) {\n"
        "                                wxx = fma(dx, lfx, wxx);\n"
        "                                wyy = fma(dy_v, lfy, wyy);\n"
        "                                wzz = fma(dz_v, lfz, wzz);\n"
        "                                wxy = fma(dx, lfy, wxy);\n"
        "                                wxz = fma(dx, lfz, wxz);\n"
        "                                wyz = fma(dy_v, lfz, wyz);\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            int dz_lo = (p.nz >= 3u) ? -1 : 0;\n"
        "            int dz_hi = (p.nz >= 3u) ? 1 : int(p.nz) - 1;\n"
        "            int dy_lo = (p.ny >= 3u) ? -1 : 0;\n"
        "            int dy_hi = (p.ny >= 3u) ? 1 : int(p.ny) - 1;\n"
        "            for (int dz = dz_lo; dz <= dz_hi; dz++) {\n"
        "                uint ncz = uint((int(cz) + dz + int(p.nz)) % int(p.nz));\n"
        "                uint zbase = ncz * nxy;\n"
        "                for (int dy = dy_lo; dy <= dy_hi; dy++) {\n"
        "                    uint ncy = uint((int(cy) + dy + int(p.ny)) % int(p.ny));\n"
        "                    uint ybase = zbase + ncy * p.nx;\n"
        "                    uint a0, b0, a1 = 0u, b1 = 0u;\n"
        "                    if (p.nx <= 3u) {\n"
        "                        a0 = cstart[ybase]; b0 = cstart[ybase + p.nx];\n"
        "                    } else if (cx > 0u && cx + 1u < p.nx) {\n"
        "                        a0 = cstart[ybase + cx - 1u]; b0 = cstart[ybase + cx + 2u];\n"
        "                    } else if (cx == 0u) {\n"
        "                        a0 = cstart[ybase]; b0 = cstart[ybase + 2u];\n"
        "                        a1 = cstart[ybase + p.nx - 1u]; b1 = cstart[ybase + p.nx];\n"
        "                    } else {\n"
        "                        a0 = cstart[ybase]; b0 = cstart[ybase + 1u];\n"
        "                        a1 = cstart[ybase + p.nx - 2u]; b1 = cstart[ybase + p.nx];\n"
        "                    }\n"
        "                    for (uint pass = 0u; pass < 2u; pass++) {\n"
        "                        uint j0 = (pass == 0u) ? a0 : a1;\n"
        "                        uint j1 = (pass == 0u) ? b0 : b1;\n"
        "                        for (uint j = j0; j < j1; j++) {\n"
        "                            float4 q = spos[j];\n"
        "                            float dx = min_img(px - q.x, p.lx, p.hlx);\n"
        "                            float dy_v = min_img(py - q.y, p.ly, p.hly);\n"
        "                            float dz_v = min_img(pz - q.z, p.lz, p.hlz);\n"
        "                            float r2 = fma(dx, dx, fma(dy_v, dy_v, dz_v * dz_v));\n"
        "                            if (r2 > 0.0f && r2 < p.rc2) {\n"
        "                                float inv_r = nbody_rsqrt(r2);\n"
        "                                float inv_r2 = inv_r * inv_r;\n"
        "                                float sr2 = p.sigma2 * inv_r2;\n"
        "                                float sr6 = sr2 * sr2 * sr2;\n"
        "                                float fs = p.eps24 * sr6 * fma(2.0f, sr6, -1.0f) * inv_r2;\n"
        "                                float pot = p.eps4 * sr6 * (sr6 - 1.0f);\n"
        "                                if (pot_shift) pot -= p.v_cut;\n"
        "                                if (f_shift) {\n"
        "                                    fs = fma(-p.f_cut, inv_r, fs);\n"
        "                                    pot = fma(p.f_cut, fma(r2, inv_r, -p.rc), pot);\n"
        "                                }\n"
        "                                float lfx = fs * dx, lfy = fs * dy_v, lfz = fs * dz_v;\n"
        "                                fx += lfx; fy += lfy; fz += lfz; utot += pot;\n"
        "                                if (do_th) {\n"
        "                                    wxx = fma(dx, lfx, wxx);\n"
        "                                    wyy = fma(dy_v, lfy, wyy);\n"
        "                                    wzz = fma(dz_v, lfz, wzz);\n"
        "                                    wxy = fma(dx, lfy, wxy);\n"
        "                                    wxz = fma(dx, lfz, wxz);\n"
        "                                    wyz = fma(dy_v, lfz, wyz);\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float uh = 0.5f * utot;\n"
        "        uint out_i = (p.write_sorted != 0u) ? s : sorig[s];\n"
        "        force_out[out_i] = float4(fx, fy, fz, uh);\n"
        "        utot = uh;\n"
        "        wxx *= 0.5f; wyy *= 0.5f; wzz *= 0.5f;\n"
        "        wxy *= 0.5f; wxz *= 0.5f; wyz *= 0.5f;\n"
        "    }\n"
        "    if (p.want_thermo != 0u) {\n"
        "        float su = simd_sum(utot);\n"
        "        float s0 = simd_sum(wxx), s1 = simd_sum(wyy), s2 = simd_sum(wzz);\n"
        "        float s3 = simd_sum(wxy), s4 = simd_sum(wxz), s5 = simd_sum(wyz);\n"
        "        if (sg_idx == 0u) {\n"
        "            sm_t[sg_id][0] = su;\n"
        "            sm_t[sg_id][1] = s0; sm_t[sg_id][2] = s1; sm_t[sg_id][3] = s2;\n"
        "            sm_t[sg_id][4] = s3; sm_t[sg_id][5] = s4; sm_t[sg_id][6] = s5;\n"
        "            sm_t[sg_id][7] = 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < 8u) {\n"
        "            float tot = 0.0f;\n"
        "            for (uint k = 0u; k < num_sg; k++) tot += sm_t[k][lid];\n"
        "            tg_thermo[tgid * 8u + lid] = tot;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void lj_thermo_reduce(\n"
        "    device const float *tg_thermo [[buffer(0)]],\n"
        "    device float *thermo_out [[buffer(1)]],\n"
        "    constant LjForceP &p [[buffer(2)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_idx [[thread_index_in_simdgroup]])\n"
        "{\n"
        "    threadgroup float sm_r[8][8];\n"
        "    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;\n"
        "    float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f;\n"
        "    for (uint i = lid; i < p.num_tgs; i += 256u) {\n"
        "        uint base = i * 8u;\n"
        "        v0 += tg_thermo[base + 0u];\n"
        "        v1 += tg_thermo[base + 1u];\n"
        "        v2 += tg_thermo[base + 2u];\n"
        "        v3 += tg_thermo[base + 3u];\n"
        "        v4 += tg_thermo[base + 4u];\n"
        "        v5 += tg_thermo[base + 5u];\n"
        "        v6 += tg_thermo[base + 6u];\n"
        "    }\n"
        "    float s0 = simd_sum(v0), s1 = simd_sum(v1), s2 = simd_sum(v2);\n"
        "    float s3 = simd_sum(v3), s4 = simd_sum(v4), s5 = simd_sum(v5);\n"
        "    float s6 = simd_sum(v6);\n"
        "    if (sg_idx == 0u) {\n"
        "        sm_r[sg_id][0] = s0; sm_r[sg_id][1] = s1; sm_r[sg_id][2] = s2;\n"
        "        sm_r[sg_id][3] = s3; sm_r[sg_id][4] = s4; sm_r[sg_id][5] = s5;\n"
        "        sm_r[sg_id][6] = s6; sm_r[sg_id][7] = 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid < 8u) {\n"
        "        float tot = 0.0f;\n"
        "        for (uint k = 0u; k < 8u; k++) tot += sm_r[k][lid];\n"
        "        thermo_out[lid] = (lid < 7u) ? tot : 0.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float eval_kde_w(float q2, uint kind) {\n"
        "    if (kind == 0u) {\n"
        "        float arg = -0.5f * q2;\n"
        "        return (arg < -88.0f) ? 0.0f : precise::exp(arg);\n"
        "    }\n"
        "    if (kind == 1u) {\n"
        "        return max(0.0f, 1.0f - q2);\n"
        "    }\n"
        "    if (q2 >= 4.0f) return 0.0f;\n"
        "    float q = precise::sqrt(q2);\n"
        "    if (q < 1.0f) return fma(0.75f, q2 * q, fma(-1.5f, q2, 1.0f));\n"
        "    float t = 2.0f - q;\n"
        "    return 0.25f * t * t * t;\n"
        "}\n"
        "\n"
        "kernel void kde_direct_t64_r4(\n"
        "    device const float4 *pos_in [[buffer(0)]],\n"
        "    device float *rho_out [[buffer(1)]],\n"
        "    constant KdeP &p [[buffer(2)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    threadgroup float4 sh[64];\n"
        "    uint base = p.i_start + tgid * 256u + lid;\n"
        "    uint i0 = base, i1 = base + 64u, i2 = base + 128u, i3 = base + 192u;\n"
        "    float4 tp0 = (i0 < p.i_end) ? pos_in[i0] : float4(0.0f);\n"
        "    float4 tp1 = (i1 < p.i_end) ? pos_in[i1] : float4(0.0f);\n"
        "    float4 tp2 = (i2 < p.i_end) ? pos_in[i2] : float4(0.0f);\n"
        "    float4 tp3 = (i3 < p.i_end) ? pos_in[i3] : float4(0.0f);\n"
        "    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
        "    float ih2 = p.inv_h2;\n"
        "    uint kind = p.kernel_kind;\n"
        "    for (uint t = 0u; t < p.n; t += 64u) {\n"
        "        uint j = t + lid;\n"
        "        sh[lid] = (j < p.n) ? pos_in[j] : float4(0.0f);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint cnt = min(64u, p.n - t);\n"
        "        for (uint k = 0u; k < cnt; k++) {\n"
        "            float4 s = sh[k];\n"
        "            float3 d0 = s.xyz - tp0.xyz;\n"
        "            a0 = fma(s.w, eval_kde_w(dot(d0, d0) * ih2, kind), a0);\n"
        "            float3 d1 = s.xyz - tp1.xyz;\n"
        "            a1 = fma(s.w, eval_kde_w(dot(d1, d1) * ih2, kind), a1);\n"
        "            float3 d2 = s.xyz - tp2.xyz;\n"
        "            a2 = fma(s.w, eval_kde_w(dot(d2, d2) * ih2, kind), a2);\n"
        "            float3 d3 = s.xyz - tp3.xyz;\n"
        "            a3 = fma(s.w, eval_kde_w(dot(d3, d3) * ih2, kind), a3);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (i0 < p.i_end) rho_out[i0] = p.norm * a0;\n"
        "    if (i1 < p.i_end) rho_out[i1] = p.norm * a1;\n"
        "    if (i2 < p.i_end) rho_out[i2] = p.norm * a2;\n"
        "    if (i3 < p.i_end) rho_out[i3] = p.norm * a3;\n"
        "}\n"
        "\n"
        "kernel void kde_cell_eval(\n"
        "    device const float4 *spos [[buffer(0)]],\n"
        "    device const uint *sorig [[buffer(1)]],\n"
        "    device const uint *cstart [[buffer(2)]],\n"
        "    device float *rho_out [[buffer(3)]],\n"
        "    constant KdeP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    uint s = p.i_start + gid;\n"
        "    if (s >= p.i_end) return;\n"
        "    float4 pm = spos[s];\n"
        "    float px = pm.x, py = pm.y, pz = pm.z;\n"
        "    uint cid = find_cell_bin(cstart, p.ncells, s);\n"
        "    uint nxy = p.nx * p.ny;\n"
        "    uint cz = cid / nxy;\n"
        "    uint rem = cid - cz * nxy;\n"
        "    uint cy = rem / p.nx;\n"
        "    uint cx = rem - cy * p.nx;\n"
        "    int dz_lo = (p.nz >= 3u) ? -1 : 0;\n"
        "    int dz_hi = (p.nz >= 3u) ? 1 : int(p.nz) - 1;\n"
        "    int dy_lo = (p.ny >= 3u) ? -1 : 0;\n"
        "    int dy_hi = (p.ny >= 3u) ? 1 : int(p.ny) - 1;\n"
        "    float acc = 0.0f;\n"
        "    for (int dz = dz_lo; dz <= dz_hi; dz++) {\n"
        "        uint ncz = uint((int(cz) + dz + int(p.nz)) % int(p.nz));\n"
        "        uint zbase = ncz * nxy;\n"
        "        for (int dy = dy_lo; dy <= dy_hi; dy++) {\n"
        "            uint ncy = uint((int(cy) + dy + int(p.ny)) % int(p.ny));\n"
        "            uint ybase = zbase + ncy * p.nx;\n"
        "            uint a0, b0, a1 = 0u, b1 = 0u;\n"
        "            if (p.nx <= 3u) {\n"
        "                a0 = cstart[ybase]; b0 = cstart[ybase + p.nx];\n"
        "            } else if (cx > 0u && cx + 1u < p.nx) {\n"
        "                a0 = cstart[ybase + cx - 1u]; b0 = cstart[ybase + cx + 2u];\n"
        "            } else if (cx == 0u) {\n"
        "                a0 = cstart[ybase]; b0 = cstart[ybase + 2u];\n"
        "                a1 = cstart[ybase + p.nx - 1u]; b1 = cstart[ybase + p.nx];\n"
        "            } else {\n"
        "                a0 = cstart[ybase]; b0 = cstart[ybase + 1u];\n"
        "                a1 = cstart[ybase + p.nx - 2u]; b1 = cstart[ybase + p.nx];\n"
        "            }\n"
        "            for (uint pass = 0u; pass < 2u; pass++) {\n"
        "                uint j0 = (pass == 0u) ? a0 : a1;\n"
        "                uint j1 = (pass == 0u) ? b0 : b1;\n"
        "                for (uint j = j0; j < j1; j++) {\n"
        "                    float4 q = spos[j];\n"
        "                    float dx = min_img(px - q.x, p.lx, p.hlx);\n"
        "                    float dy_v = min_img(py - q.y, p.ly, p.hly);\n"
        "                    float dz_v = min_img(pz - q.z, p.lz, p.hlz);\n"
        "                    float q2 = fma(dx, dx, fma(dy_v, dy_v, dz_v * dz_v)) * p.inv_h2;\n"
        "                    acc = fma(q.w, eval_kde_w(q2, p.kernel_kind), acc);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint out_i = (p.write_sorted != 0u) ? s : sorig[s];\n"
        "    rho_out[out_i] = p.norm * acc;\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-Device Cached Metal Libraries & Compute Pipeline States
// ---------------------------------------------------------------------------

typedef struct nbody_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> direct_lib;
    id<MTLLibrary> cell_lib;

    id<MTLComputePipelineState> direct_t128_r2;
    id<MTLComputePipelineState> direct_t64_r2;
    id<MTLComputePipelineState> direct_splitj_t32_r2;
    id<MTLComputePipelineState> direct_splitj_reduce;
    id<MTLComputePipelineState> verlet_kick_drift;

    id<MTLComputePipelineState> lj_zero_counts;
    id<MTLComputePipelineState> lj_bin_count;
    id<MTLComputePipelineState> lj_scan_blocks;
    id<MTLComputePipelineState> lj_scan_top;
    id<MTLComputePipelineState> lj_scan_add;
    id<MTLComputePipelineState> lj_scatter;
    id<MTLComputePipelineState> lj_verlet_copy_for_rebuild;
    id<MTLComputePipelineState> lj_verlet_scatter_rebuild;
    id<MTLComputePipelineState> lj_verlet_clear_flag;
    id<MTLComputePipelineState> lj_verlet_gather_init;
    id<MTLComputePipelineState> lj_verlet_kick_drift;
    id<MTLComputePipelineState> lj_verlet_kick2;
    id<MTLComputePipelineState> lj_verlet_scatter_out;
    id<MTLComputePipelineState> lj_force_eval;
    id<MTLComputePipelineState> lj_thermo_reduce;

    id<MTLComputePipelineState> kde_direct_t64_r4;
    id<MTLComputePipelineState> kde_cell_eval;

    struct nbody_gpu_cache *next;
} nbody_gpu_cache;

static pthread_mutex_t g_nbody_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static nbody_gpu_cache *g_nbody_cache_head = NULL;

static void clear_nbody_cache(nbody_gpu_cache *node)
{
    if (node == NULL) {
        return;
    }
    node->dev = nil;
    node->direct_lib = nil;
    node->cell_lib = nil;
    node->direct_t128_r2 = nil;
    node->direct_t64_r2 = nil;
    node->direct_splitj_t32_r2 = nil;
    node->direct_splitj_reduce = nil;
    node->verlet_kick_drift = nil;
    node->lj_zero_counts = nil;
    node->lj_bin_count = nil;
    node->lj_scan_blocks = nil;
    node->lj_scan_top = nil;
    node->lj_scan_add = nil;
    node->lj_scatter = nil;
    node->lj_verlet_copy_for_rebuild = nil;
    node->lj_verlet_scatter_rebuild = nil;
    node->lj_verlet_clear_flag = nil;
    node->lj_verlet_gather_init = nil;
    node->lj_verlet_kick_drift = nil;
    node->lj_verlet_kick2 = nil;
    node->lj_verlet_scatter_out = nil;
    node->lj_force_eval = nil;
    node->lj_thermo_reduce = nil;
    node->kde_direct_t64_r4 = nil;
    node->kde_cell_eval = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib,
                                            NSString *fn_name, char *msg,
                                            size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (fn == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal function %s missing",
                     fn_name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msg_sz > 0u) {
        snprintf(msg, msg_sz, "Metal PSO %s failed: %s", fn_name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static nbody_gpu_cache *get_nbody_cache(id<MTLDevice> dev, char *msg,
                                        size_t msg_sz)
{
    pthread_mutex_lock(&g_nbody_cache_lock);
    for (nbody_gpu_cache *c = g_nbody_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_nbody_cache_lock);
            return c;
        }
    }

    nbody_gpu_cache *node = calloc(1u, sizeof *node);
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of memory for GPU nbody cache");
        pthread_mutex_unlock(&g_nbody_cache_lock);
        return NULL;
    }
    node->dev = dev;

    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_1;

    int ok = 1;
    NSError *err = nil;
    node->direct_lib = [dev newLibraryWithSource:nbody_metal_source()
                                         options:opts
                                           error:&err];
    if (node->direct_lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal nbody direct shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        ok = 0;
    }
    if (ok) {
        err = nil;
        node->cell_lib = [dev newLibraryWithSource:nbody_cell_metal_source()
                                           options:opts
                                             error:&err];
        if (node->cell_lib == nil) {
            if (msg != NULL && msg_sz > 0u) {
                snprintf(msg, msg_sz,
                         "Metal nbody cell shader compile failed: %s",
                         err != nil ? err.localizedDescription.UTF8String
                                    : "unknown");
            }
            ok = 0;
        }
    }

#define LOAD_PSO(libfield, field, name)                                        \
    do {                                                                       \
        if (ok) {                                                              \
            node->field =                                                      \
                make_pso(dev, node->libfield, @(name), msg, msg_sz);           \
            if (node->field == nil) {                                          \
                ok = 0;                                                        \
            }                                                                  \
        }                                                                      \
    } while (0)

    LOAD_PSO(direct_lib, direct_t128_r2, "nbody_direct_t128_r2");
    LOAD_PSO(direct_lib, direct_t64_r2, "nbody_direct_t64_r2");
    LOAD_PSO(direct_lib, direct_splitj_t32_r2, "nbody_direct_splitj_t32_r2");
    LOAD_PSO(direct_lib, direct_splitj_reduce, "nbody_direct_splitj_reduce");
    LOAD_PSO(direct_lib, verlet_kick_drift, "nbody_verlet_kick_drift");

    LOAD_PSO(cell_lib, lj_zero_counts, "lj_zero_counts");
    LOAD_PSO(cell_lib, lj_bin_count, "lj_bin_count");
    LOAD_PSO(cell_lib, lj_scan_blocks, "lj_scan_blocks");
    LOAD_PSO(cell_lib, lj_scan_top, "lj_scan_top");
    LOAD_PSO(cell_lib, lj_scan_add, "lj_scan_add");
    LOAD_PSO(cell_lib, lj_scatter, "lj_scatter");
    LOAD_PSO(cell_lib, lj_verlet_copy_for_rebuild, "lj_verlet_copy_for_rebuild");
    LOAD_PSO(cell_lib, lj_verlet_scatter_rebuild, "lj_verlet_scatter_rebuild");
    LOAD_PSO(cell_lib, lj_verlet_clear_flag, "lj_verlet_clear_flag");
    LOAD_PSO(cell_lib, lj_verlet_gather_init, "lj_verlet_gather_init");
    LOAD_PSO(cell_lib, lj_verlet_kick_drift, "lj_verlet_kick_drift");
    LOAD_PSO(cell_lib, lj_verlet_kick2, "lj_verlet_kick2");
    LOAD_PSO(cell_lib, lj_verlet_scatter_out, "lj_verlet_scatter_out");
    LOAD_PSO(cell_lib, lj_force_eval, "lj_force_eval");
    LOAD_PSO(cell_lib, lj_thermo_reduce, "lj_thermo_reduce");

    LOAD_PSO(cell_lib, kde_direct_t64_r4, "kde_direct_t64_r4");
    LOAD_PSO(cell_lib, kde_cell_eval, "kde_cell_eval");
#undef LOAD_PSO

    if (!ok) {
        clear_nbody_cache(node);
        free(node);
        pthread_mutex_unlock(&g_nbody_cache_lock);
        return NULL;
    }

    node->next = g_nbody_cache_head;
    g_nbody_cache_head = node;
    pthread_mutex_unlock(&g_nbody_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Callbacks, Zero Races)
// ---------------------------------------------------------------------------

@interface BmNbodyScratch : NSObject
@property(nonatomic, strong) id<MTLBuffer> privBuf; // Packed private scratch
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmNbodyScratch
@end

@interface BmNbodyScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmNbodyScratch *> *_slots;
}
- (instancetype)init;
- (BmNbodyScratch *)borrowForDevice:(id<MTLDevice>)dev bytes:(size_t)bytes;
- (void)recycle:(BmNbodyScratch *)sc;
@end

@implementation BmNbodyScratchPool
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

- (BmNbodyScratch *)borrowForDevice:(id<MTLDevice>)dev bytes:(size_t)bytes
{
    BmNbodyScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmNbodyScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmNbodyScratch alloc] init];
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

- (void)recycle:(BmNbodyScratch *)sc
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
// Packed Scratch Layout Helpers (Exact Allocation == Sub-Buffer Offsets)
// ---------------------------------------------------------------------------

static inline size_t align256(size_t v)
{
    return (v + 255u) & ~(size_t)255u;
}

typedef struct lj_scratch_layout {
    size_t off_cell_count;
    size_t off_part_cell;
    size_t off_part_slot;
    size_t off_cell_start;
    size_t off_block_sums;
    size_t off_spos;
    size_t off_sorig;
    size_t off_scell;
    size_t off_tg_thermo;
    size_t off_flag;
    size_t off_svel;
    size_t off_sforce;
    size_t off_ref_pos;
    size_t off_tmp_pos;
    size_t off_tmp_vel;
    size_t off_tmp_orig;
    size_t total;
    uint32_t nblocks;
    uint32_t num_tgs;
} lj_scratch_layout;

static lj_scratch_layout make_lj_layout(uint32_t n, uint32_t ncells,
                                        int for_verlet)
{
    lj_scratch_layout l = {0};
    l.nblocks = (ncells + 511u) / 512u;
    if (l.nblocks < 1u) l.nblocks = 1u;
    l.num_tgs = (n + 63u) / 64u;
    if (l.num_tgs < 1u) l.num_tgs = 1u;

    size_t off = 0u;
    l.off_cell_count = off;
    off += align256((size_t)ncells * sizeof(uint32_t));
    l.off_part_cell = off;
    off += align256((size_t)n * sizeof(uint32_t));
    l.off_part_slot = off;
    off += align256((size_t)n * sizeof(uint32_t));
    l.off_cell_start = off;
    off += align256((size_t)(ncells + 1u) * sizeof(uint32_t));
    l.off_block_sums = off;
    off += align256((size_t)l.nblocks * sizeof(uint32_t));
    l.off_spos = off;
    off += align256((size_t)n * sizeof(bm_nbody_vec4f));
    l.off_sorig = off;
    off += align256((size_t)n * sizeof(uint32_t));
    l.off_scell = off;
    off += align256((size_t)n * sizeof(uint32_t));
    l.off_tg_thermo = off;
    off += align256((size_t)l.num_tgs * BM_NBODY_LJ_THERMO_FLOATS * sizeof(float));
    l.off_flag = off;
    off += align256(sizeof(uint32_t));

    if (for_verlet) {
        size_t v4 = align256((size_t)n * sizeof(bm_nbody_vec4f));
        size_t u32 = align256((size_t)n * sizeof(uint32_t));
        l.off_svel = off;
        off += v4;
        l.off_sforce = off;
        off += v4;
        l.off_ref_pos = off;
        off += v4;
        l.off_tmp_pos = off;
        off += v4;
        l.off_tmp_vel = off;
        off += v4;
        l.off_tmp_orig = off;
        off += u32;
    }
    l.total = off;
    return l;
}

typedef struct verlet_scratch_layout {
    size_t off_pos0;
    size_t off_pos1;
    size_t off_vel0;
    size_t off_vel1;
    size_t off_partials;
    size_t total;
} verlet_scratch_layout;

static verlet_scratch_layout make_verlet_layout(uint32_t n, uint32_t split_j)
{
    verlet_scratch_layout l = {0};
    size_t v4 = align256((size_t)n * sizeof(bm_nbody_vec4f));
    size_t off = 0u;
    l.off_pos0 = off;
    off += v4;
    l.off_pos1 = off;
    off += v4;
    l.off_vel0 = off;
    off += v4;
    l.off_vel1 = off;
    off += v4;
    l.off_partials = off;
    if (split_j > 1u) {
        off += align256((size_t)split_j * n * sizeof(bm_nbody_vec4f));
    }
    l.total = off;
    return l;
}

// ---------------------------------------------------------------------------
// bm_gpu_nbody Handle & Adaptive Whole-Machine Split State
// ---------------------------------------------------------------------------

typedef struct nbody_hetero_track {
    uint64_t key;
    uint32_t calls;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double gpu_wake_ns;
} nbody_hetero_track;

// Track slots: 0=direct, 1=lj, 2=kde_direct, 3=kde_cell, 4=verlet
#define NBODY_TRACK_COUNT 5

struct bm_gpu_nbody {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    bm_nbody_mode mode;
    float pinned_split;

    nbody_gpu_cache *cache;
    BmNbodyScratch *exec_scratch;
    BmNbodyScratchPool *encode_pool;

    id<MTLBuffer> dummy_buf;    // 64B private placeholder for NULL optional slots
    id<MTLBuffer> shared_buf;   // Shared unified scratch for HETERO cell lists / partials
    id<MTLBuffer> shared_thermo; // Shared thermo readback buffer

    nbody_hetero_track track[NBODY_TRACK_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_nbody_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static nbody_gpu_cache *lazy_cache_build(bm_gpu_nbody *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    nbody_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_nbody_build_lock);
    if (c->cache == NULL) {
        nbody_gpu_cache *built = get_nbody_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    nbody_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_nbody_build_lock);
    return out;
}

static nbody_gpu_cache *lazy_cache_get(const bm_gpu_nbody *ctx_in)
{
    return lazy_cache_build((bm_gpu_nbody *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_nbody *eng, id<MTLCommandBuffer> cb,
                                 uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + NBODY_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_nbody *eng,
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

static bm_status ensure_exec_scratch_locked(bm_gpu_nbody *eng, size_t bytes)
{
    if (bytes == 0u) {
        return BM_OK;
    }
    if (eng->exec_scratch == nil) {
        eng->exec_scratch = [[BmNbodyScratch alloc] init];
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

static bm_status ensure_shared_buf_locked(bm_gpu_nbody *eng, size_t bytes)
{
    if (bytes == 0u) {
        return BM_OK;
    }
    if (eng->shared_buf == nil || eng->shared_buf.length < bytes) {
        size_t alloc_b = bytes < 4096u ? 4096u : bytes;
        eng->shared_buf =
            [eng->dev newBufferWithLength:alloc_b
                                  options:MTLResourceStorageModeShared];
        if (eng->shared_buf == nil) {
            return BM_ERR_METAL;
        }
    }
    return BM_OK;
}

static bm_status ensure_shared_thermo_locked(bm_gpu_nbody *eng, size_t bytes)
{
    if (bytes == 0u) {
        return BM_OK;
    }
    if (eng->shared_thermo == nil || eng->shared_thermo.length < bytes) {
        size_t alloc_b = bytes < 256u ? 256u : bytes;
        eng->shared_thermo =
            [eng->dev newBufferWithLength:alloc_b
                                  options:MTLResourceStorageModeShared];
        if (eng->shared_thermo == nil) {
            return BM_ERR_METAL;
        }
    }
    return BM_OK;
}

static uint32_t cacheline_step_u32(size_t item_bytes)
{
    size_t rem = item_bytes & 127u;
    if (rem == 0u) {
        return 1u;
    }
    size_t a = 128u, b = rem;
    while (b != 0u) {
        size_t t = a % b;
        a = b;
        b = t;
    }
    return (uint32_t)(128u / a);
}

static double default_hetero_frac(int kind)
{
    if (kind == 0 || kind == 4) {
        // Direct all-pairs N-Body: ~4.55 TF GPU vs ~0.83 TF 10-core NEON => ~0.85
        return 0.85;
    }
    if (kind == 1) {
        // Periodic cell-list LJ 12-6 MD: GPU force ~11x 10-core NEON + CB1 wake
        return 0.94;
    }
    return 0.85;
}

// Returns strictly 128-byte cache-line aligned split g in [step, max_g], or 0
// if total <= step (entire output fits in <= 1 cache line; caller runs on one
// device to preserve strict cache-line disjointness).
static uint32_t choose_split_aligned(const bm_gpu_nbody *eng, int kind,
                                     uint64_t key, uint32_t total,
                                     size_t item_bytes)
{
    uint32_t step = cacheline_step_u32(item_bytes);
    if (total <= step) {
        return 0u;
    }
    uint32_t min_g = step;
    uint32_t max_g = ((total - 1u) / step) * step;
    if (max_g < min_g) {
        return 0u;
    }
    double frac = (eng->pinned_split > 0.0f)
                      ? (double)eng->pinned_split
                      : ((eng->track[kind].key == key &&
                          eng->track[kind].gpu_frac > 0.0)
                             ? eng->track[kind].gpu_frac
                             : default_hetero_frac(kind));
    uint32_t g = (uint32_t)llround(frac * (double)total);
    if (step > 1u) {
        g = ((g + step / 2u) / step) * step;
    }
    if (g < min_g) g = min_g;
    if (g > max_g) g = max_g;
    return g;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) {
        return;
    }
    double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * NBODY_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = NBODY_HETERO_RATE_WEIGHT * cur +
                (1.0 - NBODY_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > NBODY_HETERO_OH_CAP_NS) {
        return;
    }
    double cur = (double)ns;
    if (*slot <= 0.0 || cur < (*slot) / NBODY_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = NBODY_HETERO_RATE_WEIGHT * cur +
                (1.0 - NBODY_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static inline int want_hetero_cal_wait(const bm_gpu_nbody *eng, int kind,
                                       uint64_t key, const double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        return 1;
    }
    return eng->pinned_split == 0.0f &&
           (eng->track[kind].key != key || eng->track[kind].calls < 6u);
}

static void record_hetero_timing(bm_gpu_nbody *eng, int kind, uint64_t key,
                                 uint32_t total, uint32_t gpu_n, uint32_t cpu_n,
                                 int had_ts, id<MTLCommandBuffer> cb,
                                 uint64_t t_commit, uint64_t t_cpu0,
                                 uint64_t t_cpu1, uint64_t t_wake,
                                 double *gpu_ns_out)
{
    nbody_hetero_track *tr = &eng->track[kind];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->gpu_rate = 0.0;
        tr->cpu_rate = 0.0;
        tr->gpu_frac = default_hetero_frac(kind);
    }
    int gpu_measured = 0;
    if (had_ts) {
        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        if (ge > gs && gs > 0.0) {
            uint64_t gs_ns = host_sec_ns(gs);
            uint64_t ge_ns = host_sec_ns(ge);
            uint64_t g_dur = ge_ns > gs_ns ? (ge_ns - gs_ns) : 0ull;
            if (gpu_ns_out != NULL) {
                *gpu_ns_out += (double)g_dur;
            }
            if (tr->calls >= 2u && g_dur > 0ull) {
                update_rate(&tr->gpu_rate, (double)gpu_n, g_dur);
                gpu_measured = 1;
                if (gs_ns > t_commit) {
                    update_latency(&tr->gpu_launch_ns, gs_ns - t_commit);
                }
                if (t_wake > ge_ns && t_wake > t_cpu1 + 5000ull) {
                    update_latency(&tr->gpu_wake_ns, t_wake - ge_ns);
                }
            }
        }
    } else if (tr->calls >= 2u && t_wake > t_cpu1 + 5000ull &&
               t_wake > t_commit) {
        uint64_t wall_g = t_wake - t_commit;
        double oh = tr->gpu_launch_ns + tr->gpu_wake_ns;
        uint64_t est = (double)wall_g > oh ? (wall_g - (uint64_t)oh) : wall_g;
        if (est > 0ull) {
            update_rate(&tr->gpu_rate, (double)gpu_n, est);
            gpu_measured = 1;
        }
    }
    if (tr->calls >= 2u && t_cpu1 > t_cpu0) {
        update_rate(&tr->cpu_rate, (double)cpu_n, t_cpu1 - t_cpu0);
    }
    tr->calls++;
    if (eng->pinned_split == 0.0f && tr->calls >= 3u) {
        if (!gpu_measured && !had_ts && t_wake <= t_cpu1 + 5000ull) {
            // GPU finished before CPU: nudge gpu_frac upward so split never
            // stays trapped in a CPU-bound state after cold-DVFS warm-up.
            double nf = tr->gpu_frac + 0.025;
            if (nf > NBODY_HETERO_MAX_FRAC) nf = NBODY_HETERO_MAX_FRAC;
            tr->gpu_frac = nf;
        } else if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
            double oh = tr->gpu_launch_ns + tr->gpu_wake_ns;
            if (oh < 20000.0) oh = 45000.0;
            if (oh > 65000.0) oh = 65000.0;
            double t_cpu_all = (double)total / tr->cpu_rate;
            double t_gpu_all = (double)total / tr->gpu_rate;
            if (oh > 0.25 * t_cpu_all) oh = 0.25 * t_cpu_all;
            double f = (t_cpu_all - oh) / (t_gpu_all + t_cpu_all);
            if (f < NBODY_HETERO_MIN_FRAC) f = NBODY_HETERO_MIN_FRAC;
            if (f > NBODY_HETERO_MAX_FRAC) f = NBODY_HETERO_MAX_FRAC;
            if (fabs(f - tr->gpu_frac) >= NBODY_HETERO_HYSTERESIS) {
                tr->gpu_frac = f;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public Lifecycle API
// ---------------------------------------------------------------------------

bm_status bm_gpu_nbody_create(void *device, void *queue, bm_nbody_mode mode,
                              bm_gpu_nbody **out, char *message,
                              size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size,
                "invalid argument to bm_gpu_nbody_create");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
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
        }
        if (q == nil) {
            set_msg(message, message_size,
                    "failed to create Metal command queue");
            return BM_ERR_METAL;
        }
        if (q.device != dev) {
            set_msg(message, message_size,
                    "command queue belongs to a different Metal device");
            return BM_ERR_ARG;
        }


        id<MTLSharedEvent> ev = [dev newSharedEvent];
        id<MTLBuffer> dummy =
            [dev newBufferWithLength:64u
                             options:MTLResourceStorageModePrivate];
        BmNbodyScratchPool *pool = [[BmNbodyScratchPool alloc] init];
        if (ev == nil || dummy == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal nbody engine resources");
            return BM_ERR_METAL;
        }

        bm_gpu_nbody *eng = calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->mode = mode;
        eng->dummy_buf = dummy;
        eng->encode_pool = pool;
        pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_NBODY_CPU && mode != BM_NBODY_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_nbody_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_nbody_free(bm_gpu_nbody *eng)
{
    if (eng == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&eng->lock);
        eng->dev = nil;
        eng->queue = nil;
        eng->event = nil;
        eng->exec_scratch = nil;
        eng->encode_pool = nil;
        eng->dummy_buf = nil;
        eng->shared_buf = nil;
        eng->shared_thermo = nil;
        free(eng);
    }
}

bm_status bm_gpu_nbody_set_split(bm_gpu_nbody *eng, float gpu_frac)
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
// Internal GPU Command-Buffer Encoding Helpers
// ---------------------------------------------------------------------------

static uint32_t choose_direct_split_j(uint32_t n, uint32_t target_cnt)
{
    // Measured M4 Pro winner: barrier-free simd_broadcast split-J (sj=4) wins
    // N=4096 (2.00 TF), N=8192 (3.45 TF), and N=16384 (4.49 TF).
    if (target_cnt <= 16384u && n >= 2048u) {
        if (n >= 4096u) {
            return 4u;
        }
        return 2u;
    }
    return 1u;
}

static void encode_direct_dispatch(
    bm_gpu_nbody *eng, id<MTLComputeCommandEncoder> enc,
    const gpu_direct_params *pin, id<MTLBuffer> pos_in, size_t pos_in_off,
    id<MTLBuffer> vel_in, size_t vel_in_off, id<MTLBuffer> pos_out,
    size_t pos_out_off, id<MTLBuffer> vel_out, size_t vel_out_off,
    id<MTLBuffer> acc_out, size_t acc_out_off, id<MTLBuffer> partials,
    size_t partials_off)
{
    uint32_t cnt = pin->i_end - pin->i_start;
    if (cnt == 0u) {
        return;
    }
    nbody_gpu_cache *c = lazy_cache_get(eng);
    id<MTLBuffer> vin = vel_in != nil ? vel_in : eng->dummy_buf;
    size_t voff = vel_in != nil ? vel_in_off : 0u;
    id<MTLBuffer> pout = pos_out != nil ? pos_out : eng->dummy_buf;
    size_t poff = pos_out != nil ? pos_out_off : 0u;
    id<MTLBuffer> vout = vel_out != nil ? vel_out : eng->dummy_buf;
    size_t vooff = vel_out != nil ? vel_out_off : 0u;
    id<MTLBuffer> aout = acc_out != nil ? acc_out : eng->dummy_buf;
    size_t aoff = acc_out != nil ? acc_out_off : 0u;

    if (pin->split_j > 1u && partials != nil) {
        id<MTLComputePipelineState> pso = c->direct_splitj_t32_r2;
        uint32_t tgs_x = (cnt + 63u) / 64u;
        [enc setComputePipelineState:pso];
        [enc setBuffer:pos_in offset:pos_in_off atIndex:0];
        [enc setBuffer:partials offset:partials_off atIndex:1];
        [enc setBytes:pin length:sizeof *pin atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(tgs_x, pin->split_j, 1u)
            threadsPerThreadgroup:MTLSizeMake(clamp_tg(pso, 32u), 1u, 1u)];

        id<MTLComputePipelineState> rpso = c->direct_splitj_reduce;
        uint32_t rtg = clamp_tg(rpso, 256u);
        uint32_t rtgs = (cnt + rtg - 1u) / rtg;
        [enc setComputePipelineState:rpso];
        [enc setBuffer:pos_in offset:pos_in_off atIndex:0];
        [enc setBuffer:vin offset:voff atIndex:1];
        [enc setBuffer:partials offset:partials_off atIndex:2];
        [enc setBuffer:pout offset:poff atIndex:3];
        [enc setBuffer:vout offset:vooff atIndex:4];
        [enc setBuffer:aout offset:aoff atIndex:5];
        [enc setBytes:pin length:sizeof *pin atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(rtgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(rtg, 1u, 1u)];
        return;
    }

    id<MTLComputePipelineState> pso;
    uint32_t tg_sz;
    uint32_t per_tg;
    if (cnt >= 49152u && c->direct_t128_r2.maxTotalThreadsPerThreadgroup >= 128u) {
        pso = c->direct_t128_r2;
        tg_sz = 128u;
        per_tg = 256u;
    } else {
        pso = c->direct_t64_r2;
        tg_sz = clamp_tg(pso, 64u);
        per_tg = 128u;
    }
    uint32_t ntg = (cnt + per_tg - 1u) / per_tg;
    [enc setComputePipelineState:pso];
    [enc setBuffer:pos_in offset:pos_in_off atIndex:0];
    [enc setBuffer:vin offset:voff atIndex:1];
    [enc setBuffer:pout offset:poff atIndex:2];
    [enc setBuffer:vout offset:vooff atIndex:3];
    [enc setBuffer:aout offset:aoff atIndex:4];
    [enc setBytes:pin length:sizeof *pin atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];
}

static void encode_lj_build(bm_gpu_nbody *eng, id<MTLComputeCommandEncoder> enc,
                            const gpu_lj_grid_params *gp, id<MTLBuffer> pos_in,
                            size_t pos_in_off, id<MTLBuffer> sc_buf,
                            const lj_scratch_layout *lay)
{
    nbody_gpu_cache *c = lazy_cache_get(eng);
    uint32_t tg_z = clamp_tg(c->lj_zero_counts, 256u);
    [enc setComputePipelineState:c->lj_zero_counts];
    [enc setBuffer:sc_buf offset:lay->off_cell_count atIndex:0];
    [enc setBuffer:sc_buf offset:lay->off_flag atIndex:1];
    [enc setBytes:gp length:sizeof *gp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((gp->ncells + tg_z - 1u) / tg_z, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_z, 1u, 1u)];

    uint32_t tg_b = clamp_tg(c->lj_bin_count, 256u);
    [enc setComputePipelineState:c->lj_bin_count];
    [enc setBuffer:pos_in offset:pos_in_off atIndex:0];
    [enc setBuffer:sc_buf offset:lay->off_cell_count atIndex:1];
    [enc setBuffer:sc_buf offset:lay->off_part_cell atIndex:2];
    [enc setBuffer:sc_buf offset:lay->off_part_slot atIndex:3];
    [enc setBuffer:sc_buf offset:lay->off_flag atIndex:4];
    [enc setBytes:gp length:sizeof *gp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((gp->n + tg_b - 1u) / tg_b, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_b, 1u, 1u)];

    [enc setComputePipelineState:c->lj_scan_blocks];
    [enc setBuffer:sc_buf offset:lay->off_cell_count atIndex:0];
    [enc setBuffer:sc_buf offset:lay->off_cell_start atIndex:1];
    [enc setBuffer:sc_buf offset:lay->off_block_sums atIndex:2];
    [enc setBuffer:sc_buf offset:lay->off_flag atIndex:3];
    [enc setBytes:gp length:sizeof *gp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(gp->nblocks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->lj_scan_top];
    [enc setBuffer:sc_buf offset:lay->off_block_sums atIndex:0];
    [enc setBuffer:sc_buf offset:lay->off_cell_start atIndex:1];
    [enc setBuffer:sc_buf offset:lay->off_flag atIndex:2];
    [enc setBytes:gp length:sizeof *gp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (gp->nblocks > 1u) {
        [enc setComputePipelineState:c->lj_scan_add];
        [enc setBuffer:sc_buf offset:lay->off_cell_start atIndex:0];
        [enc setBuffer:sc_buf offset:lay->off_block_sums atIndex:1];
        [enc setBuffer:sc_buf offset:lay->off_flag atIndex:2];
        [enc setBytes:gp length:sizeof *gp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(gp->nblocks, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (gp->conditional == 0u) {
        uint32_t tg_s = clamp_tg(c->lj_scatter, 256u);
        [enc setComputePipelineState:c->lj_scatter];
        [enc setBuffer:pos_in offset:pos_in_off atIndex:0];
        [enc setBuffer:sc_buf offset:lay->off_part_cell atIndex:1];
        [enc setBuffer:sc_buf offset:lay->off_part_slot atIndex:2];
        [enc setBuffer:sc_buf offset:lay->off_cell_start atIndex:3];
        [enc setBuffer:sc_buf offset:lay->off_spos atIndex:4];
        [enc setBuffer:sc_buf offset:lay->off_sorig atIndex:5];
        [enc setBuffer:sc_buf offset:lay->off_scell atIndex:6];
        [enc setBytes:gp length:sizeof *gp atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((gp->n + tg_s - 1u) / tg_s, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_s, 1u, 1u)];
    } else {
        uint32_t tg_s = clamp_tg(c->lj_verlet_scatter_rebuild, 256u);
        [enc setComputePipelineState:c->lj_verlet_scatter_rebuild];
        [enc setBuffer:sc_buf offset:lay->off_tmp_pos atIndex:0];
        [enc setBuffer:sc_buf offset:lay->off_tmp_vel atIndex:1];
        [enc setBuffer:sc_buf offset:lay->off_tmp_orig atIndex:2];
        [enc setBuffer:sc_buf offset:lay->off_part_cell atIndex:3];
        [enc setBuffer:sc_buf offset:lay->off_part_slot atIndex:4];
        [enc setBuffer:sc_buf offset:lay->off_cell_start atIndex:5];
        [enc setBuffer:sc_buf offset:lay->off_spos atIndex:6];
        [enc setBuffer:sc_buf offset:lay->off_svel atIndex:7];
        [enc setBuffer:sc_buf offset:lay->off_sorig atIndex:8];
        [enc setBuffer:sc_buf offset:lay->off_ref_pos atIndex:9];
        [enc setBuffer:sc_buf offset:lay->off_flag atIndex:10];
        [enc setBuffer:sc_buf offset:lay->off_scell atIndex:11];
        [enc setBytes:gp length:sizeof *gp atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake((gp->n + tg_s - 1u) / tg_s, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_s, 1u, 1u)];

        [enc setComputePipelineState:c->lj_verlet_clear_flag];
        [enc setBuffer:sc_buf offset:lay->off_flag atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }
}

static uint32_t fill_lj_force_params(const bm_nbody_lj_desc *d, uint32_t nx,
                                     uint32_t ny, uint32_t nz, uint32_t s_start,
                                     uint32_t s_end, uint32_t write_sorted,
                                     uint32_t want_thermo,
                                     gpu_lj_force_params *out)
{
    float rc = 0.0f, vc = 0.0f, fc = 0.0f;
    lj_shift_constants(d, &rc, &vc, &fc);
    uint32_t cnt = s_end > s_start ? (s_end - s_start) : 0u;
    // Measured M4 Pro winners: t64 for >= 128K (213 Mpart/s), t128 below.
    uint32_t tg_sz = (cnt >= 131072u) ? 64u : 128u;
    uint32_t ntg = (cnt + tg_sz - 1u) / tg_sz;
    if (ntg < 1u) ntg = 1u;
    memset(out, 0, sizeof *out);
    out->n = d->n;
    out->nx = nx;
    out->ny = ny;
    out->nz = nz;
    out->ncells = nx * ny * nz;
    out->s_start = s_start;
    out->s_end = s_end;
    out->write_sorted = write_sorted;
    out->want_thermo = want_thermo;
    out->shift_mode = (uint32_t)d->shift_mode;
    out->num_tgs = ntg;
    out->lx = d->lx;
    out->ly = d->ly;
    out->lz = d->lz;
    out->hlx = 0.5f * d->lx;
    out->hly = 0.5f * d->ly;
    out->hlz = 0.5f * d->lz;
    out->sigma2 = d->sigma * d->sigma;
    out->eps4 = 4.0f * d->eps;
    out->eps24 = 24.0f * d->eps;
    out->rc = rc;
    out->rc2 = rc * rc;
    out->v_cut = vc;
    out->f_cut = fc;
    return tg_sz;
}

// ---------------------------------------------------------------------------
// Composable Single-Command-Buffer GPU Encoders (_encode)
// ---------------------------------------------------------------------------

bm_status bm_gpu_nbody_direct_encode(bm_gpu_nbody *eng, void *command_buffer,
                                     const bm_nbody_direct_desc *desc,
                                     void *pos_mass_buf, size_t pos_mass_off,
                                     void *acc_pot_buf, size_t acc_pot_off)
{
    if (eng == NULL || command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_nbody_direct_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    float eps_f = (float)desc->eps;
    if (!isfinite((float)desc->G) || !isfinite(eps_f) || eps_f <= 0.0f ||
        !isfinite(eps_f * eps_f) || eps_f * eps_f <= 0.0f) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)pos_mass_buf;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)acc_pot_buf;
        size_t bytes = (size_t)desc->n * sizeof(bm_nbody_vec4f);
        if (!check_range(pb, pos_mass_off, bytes, 16u) ||
            !check_range(ab, acc_pot_off, bytes, 16u) ||
            bufs_overlap(pb, pos_mass_off, bytes, ab, acc_pot_off, bytes)) {
            return BM_ERR_ARG;
        }

        uint32_t sj = choose_direct_split_j(desc->n, desc->n);
        BmNbodyScratch *sc = nil;
        if (sj > 1u) {
            size_t pbytes = (size_t)sj * desc->n * sizeof(bm_nbody_vec4f);
            sc = [eng->encode_pool borrowForDevice:eng->dev bytes:pbytes];
            if (sc == nil) {
                return BM_ERR_METAL;
            }
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            if (sc != nil) [eng->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        gpu_direct_params p = {
            .n = desc->n,
            .i_start = 0u,
            .i_end = desc->n,
            .compute_pot = desc->compute_potential,
            .verlet_mode = 0u,
            .has_acc_out = 1u,
            .copy_pos = 0u,
            .split_j = sj,
            .G = (float)desc->G,
            .eps2 = eps_f * eps_f,
            .dt = 0.0f,
            .hdt = 0.0f,
        };
        encode_direct_dispatch(eng, enc, &p, pb, pos_mass_off, nil, 0u, nil, 0u,
                               nil, 0u, ab, acc_pot_off,
                               sc != nil ? sc.privBuf : nil, 0u);
        [enc endEncoding];

        if (sc != nil) {
            uint64_t next_sig = sc.doneSig + 1u;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
            [eng->encode_pool recycle:sc];
        }
        return BM_OK;
    }
}

bm_status bm_gpu_nbody_verlet_steps_encode(
    bm_gpu_nbody *eng, void *command_buffer, const bm_nbody_verlet_desc *desc,
    void *pos_in_buf, size_t pos_in_off, void *vel_in_buf, size_t vel_in_off,
    void *acc_in_buf, size_t acc_in_off, void *pos_out_buf, size_t pos_out_off,
    void *vel_out_buf, size_t vel_out_off, void *acc_out_buf,
    size_t acc_out_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (eng == NULL || command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_nbody_verlet_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    float eps_f = (float)desc->eps;
    float dt_f = (float)desc->dt;
    if (!isfinite((float)desc->G) || !isfinite(eps_f) || eps_f <= 0.0f ||
        !isfinite(eps_f * eps_f) || eps_f * eps_f <= 0.0f || !isfinite(dt_f) ||
        dt_f == 0.0f) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> pi = (__bridge id<MTLBuffer>)pos_in_buf;
        id<MTLBuffer> vi = (__bridge id<MTLBuffer>)vel_in_buf;
        id<MTLBuffer> ai = (__bridge id<MTLBuffer>)acc_in_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)pos_out_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)vel_out_buf;
        id<MTLBuffer> ao = (__bridge id<MTLBuffer>)acc_out_buf;
        size_t bytes = (size_t)desc->n * sizeof(bm_nbody_vec4f);

        if (!check_range(pi, pos_in_off, bytes, 16u) ||
            !check_range(vi, vel_in_off, bytes, 16u) ||
            !check_range(po, pos_out_off, bytes, 16u) ||
            !check_range(vo, vel_out_off, bytes, 16u)) {
            return BM_ERR_ARG;
        }
        if (ai != nil && !check_range(ai, acc_in_off, bytes, 16u)) {
            return BM_ERR_ARG;
        }
        if (ao != nil && !check_range(ao, acc_out_off, bytes, 16u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(po, pos_out_off, bytes, vo, vel_out_off, bytes) ||
            bufs_overlap(po, pos_out_off, bytes, ao, acc_out_off, bytes) ||
            bufs_overlap(vo, vel_out_off, bytes, ao, acc_out_off, bytes) ||
            bufs_partial_overlap(pi, pos_in_off, bytes, po, pos_out_off, bytes) ||
            bufs_overlap(pi, pos_in_off, bytes, vo, vel_out_off, bytes) ||
            bufs_overlap(pi, pos_in_off, bytes, ao, acc_out_off, bytes) ||
            bufs_partial_overlap(vi, vel_in_off, bytes, vo, vel_out_off, bytes) ||
            bufs_overlap(vi, vel_in_off, bytes, po, pos_out_off, bytes) ||
            bufs_overlap(vi, vel_in_off, bytes, ao, acc_out_off, bytes) ||
            bufs_partial_overlap(ai, acc_in_off, bytes, ao, acc_out_off, bytes) ||
            bufs_overlap(ai, acc_in_off, bytes, po, pos_out_off, bytes) ||
            bufs_overlap(ai, acc_in_off, bytes, vo, vel_out_off, bytes)) {
            return BM_ERR_ARG;
        }

        uint32_t sj = choose_direct_split_j(desc->n, desc->n);
        verlet_scratch_layout lay = make_verlet_layout(desc->n, sj);
        BmNbodyScratch *sc =
            [eng->encode_pool borrowForDevice:eng->dev bytes:lay.total];
        if (sc == nil) {
            return BM_ERR_METAL;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [eng->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }

        id<MTLBuffer> pbuf[2] = {sc.privBuf, sc.privBuf};
        size_t poff[2] = {lay.off_pos0, lay.off_pos1};
        id<MTLBuffer> vbuf[2] = {sc.privBuf, sc.privBuf};
        size_t voff[2] = {lay.off_vel0, lay.off_vel1};
        id<MTLBuffer> part_b = (sj > 1u) ? sc.privBuf : nil;

        gpu_direct_params p = {
            .n = desc->n,
            .i_start = 0u,
            .i_end = desc->n,
            .compute_pot = 0u,
            .verlet_mode = 1u,
            .has_acc_out = 0u,
            .copy_pos = 0u,
            .split_j = sj,
            .G = (float)desc->G,
            .eps2 = eps_f * eps_f,
            .dt = dt_f,
            .hdt = 0.5f * dt_f,
        };

        // Initial kick-drift: (pos_in, vel_in) -> (pos_1, vel_half_0) in slot 0
        if (ai != nil) {
            id<MTLComputePipelineState> kpso = lazy_cache_get(eng)->verlet_kick_drift;
            uint32_t ktg = clamp_tg(kpso, 256u);
            [enc setComputePipelineState:kpso];
            [enc setBuffer:pi offset:pos_in_off atIndex:0];
            [enc setBuffer:vi offset:vel_in_off atIndex:1];
            [enc setBuffer:ai offset:acc_in_off atIndex:2];
            [enc setBuffer:pbuf[0] offset:poff[0] atIndex:3];
            [enc setBuffer:vbuf[0] offset:voff[0] atIndex:4];
            [enc setBytes:&p length:sizeof p atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((desc->n + ktg - 1u) / ktg,
                                                  1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(ktg, 1u, 1u)];
        } else {
            p.verlet_mode = 1u;
            encode_direct_dispatch(eng, enc, &p, pi, pos_in_off, vi, vel_in_off,
                                   pbuf[0], poff[0], vbuf[0], voff[0], nil, 0u,
                                   part_b, lay.off_partials);
        }

        uint32_t cur = 0u;
        for (uint32_t step = 0u; step + 1u < desc->n_steps; step++) {
            uint32_t nxt = cur ^ 1u;
            p.verlet_mode = 2u;
            p.compute_pot = 0u;
            p.has_acc_out = 0u;
            p.copy_pos = 0u;
            encode_direct_dispatch(eng, enc, &p, pbuf[cur], poff[cur],
                                   vbuf[cur], voff[cur], pbuf[nxt], poff[nxt],
                                   vbuf[nxt], voff[nxt], nil, 0u, part_b,
                                   lay.off_partials);
            cur = nxt;
        }

        // Final step: computes F(x_{n_steps}), updates vel_out, copies pos_out,
        // and optionally writes acc_out (with potential if requested).
        p.verlet_mode = 3u;
        p.compute_pot = desc->compute_potential;
        p.has_acc_out = (ao != nil) ? 1u : 0u;
        p.copy_pos = 1u;
        encode_direct_dispatch(eng, enc, &p, pbuf[cur], poff[cur], vbuf[cur],
                               voff[cur], po, pos_out_off, vo, vel_out_off, ao,
                               acc_out_off, part_b, lay.off_partials);
        [enc endEncoding];

        uint64_t next_sig = sc.doneSig + 1u;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [eng->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_nbody_lj_forces_encode(
    bm_gpu_nbody *eng, void *command_buffer, const bm_nbody_lj_desc *desc,
    void *pos_mass_buf, size_t pos_mass_off, void *force_pot_buf,
    size_t force_pot_off, void *thermo_buf, size_t thermo_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (eng == NULL || command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_nbody_lj_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)pos_mass_buf;
        id<MTLBuffer> fb = (__bridge id<MTLBuffer>)force_pot_buf;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)thermo_buf;
        size_t bytes = (size_t)desc->n * sizeof(bm_nbody_vec4f);
        size_t tbytes = BM_NBODY_LJ_THERMO_FLOATS * sizeof(float);

        if (!check_range(pb, pos_mass_off, bytes, 16u) ||
            !check_range(fb, force_pot_off, bytes, 16u) ||
            bufs_overlap(pb, pos_mass_off, bytes, fb, force_pot_off, bytes)) {
            return BM_ERR_ARG;
        }
        if (tb != nil) {
            if (!check_range(tb, thermo_off, tbytes, 4u) ||
                bufs_overlap(tb, thermo_off, tbytes, pb, pos_mass_off, bytes) ||
                bufs_overlap(tb, thermo_off, tbytes, fb, force_pot_off, bytes)) {
                return BM_ERR_ARG;
            }
        }

        float rc = effective_lj_rcut(desc);
        uint32_t nx = 1u, ny = 1u, nz = 1u;
        bm_nbody_lj_grid_dims(desc->lx, desc->ly, desc->lz, rc, desc->n, &nx,
                              &ny, &nz);
        uint32_t ncells = nx * ny * nz;
        lj_scratch_layout lay = make_lj_layout(desc->n, ncells, 0);

        BmNbodyScratch *sc =
            [eng->encode_pool borrowForDevice:eng->dev bytes:lay.total];
        if (sc == nil) {
            return BM_ERR_METAL;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [eng->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }

        gpu_lj_grid_params gp = {
            .n = desc->n,
            .nx = nx,
            .ny = ny,
            .nz = nz,
            .ncells = ncells,
            .nblocks = lay.nblocks,
            .conditional = 0u,
            .lx = desc->lx,
            .ly = desc->ly,
            .lz = desc->lz,
            .inv_lx = 1.0f / desc->lx,
            .inv_ly = 1.0f / desc->ly,
            .inv_lz = 1.0f / desc->lz,
        };
        encode_lj_build(eng, enc, &gp, pb, pos_mass_off, sc.privBuf, &lay);

        gpu_lj_force_params fp;
        uint32_t tg_lj = fill_lj_force_params(desc, nx, ny, nz, 0u, desc->n, 0u,
                                              tb != nil ? 1u : 0u, &fp);

        [enc setComputePipelineState:lazy_cache_get(eng)->lj_force_eval];
        [enc setBuffer:sc.privBuf offset:lay.off_spos atIndex:0];
        [enc setBuffer:sc.privBuf offset:lay.off_sorig atIndex:1];
        [enc setBuffer:sc.privBuf offset:lay.off_cell_start atIndex:2];
        [enc setBuffer:fb offset:force_pot_off atIndex:3];
        [enc setBuffer:sc.privBuf offset:lay.off_tg_thermo atIndex:4];
        [enc setBytes:&fp length:sizeof fp atIndex:5];
        [enc setBuffer:sc.privBuf offset:lay.off_scell atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(fp.num_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_lj, 1u, 1u)];

        if (tb != nil) {
            [enc setComputePipelineState:lazy_cache_get(eng)->lj_thermo_reduce];
            [enc setBuffer:sc.privBuf offset:lay.off_tg_thermo atIndex:0];
            [enc setBuffer:tb offset:thermo_off atIndex:1];
            [enc setBytes:&fp length:sizeof fp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        [enc endEncoding];

        uint64_t next_sig = sc.doneSig + 1u;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [eng->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_nbody_lj_verlet_steps_encode(
    bm_gpu_nbody *eng, void *command_buffer,
    const bm_nbody_lj_verlet_desc *desc, void *pos_in_buf, size_t pos_in_off,
    void *vel_in_buf, size_t vel_in_off, void *force_in_buf,
    size_t force_in_off, void *pos_out_buf, size_t pos_out_off,
    void *vel_out_buf, size_t vel_out_off, void *force_out_buf,
    size_t force_out_off, void *thermo_buf, size_t thermo_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (eng == NULL || command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_nbody_lj_verlet_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> pi = (__bridge id<MTLBuffer>)pos_in_buf;
        id<MTLBuffer> vi = (__bridge id<MTLBuffer>)vel_in_buf;
        id<MTLBuffer> fi = (__bridge id<MTLBuffer>)force_in_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)pos_out_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)vel_out_buf;
        id<MTLBuffer> fo = (__bridge id<MTLBuffer>)force_out_buf;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)thermo_buf;
        size_t bytes = (size_t)desc->lj.n * sizeof(bm_nbody_vec4f);
        size_t tbytes = BM_NBODY_LJ_THERMO_FLOATS * sizeof(float);

        if (!check_range(pi, pos_in_off, bytes, 16u) ||
            !check_range(vi, vel_in_off, bytes, 16u) ||
            !check_range(po, pos_out_off, bytes, 16u) ||
            !check_range(vo, vel_out_off, bytes, 16u)) {
            return BM_ERR_ARG;
        }
        if (fi != nil && !check_range(fi, force_in_off, bytes, 16u)) {
            return BM_ERR_ARG;
        }
        if (fo != nil && !check_range(fo, force_out_off, bytes, 16u)) {
            return BM_ERR_ARG;
        }
        if (tb != nil && !check_range(tb, thermo_off, tbytes, 4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(po, pos_out_off, bytes, vo, vel_out_off, bytes) ||
            bufs_overlap(po, pos_out_off, bytes, fo, force_out_off, bytes) ||
            bufs_overlap(vo, vel_out_off, bytes, fo, force_out_off, bytes) ||
            bufs_partial_overlap(pi, pos_in_off, bytes, po, pos_out_off, bytes) ||
            bufs_overlap(pi, pos_in_off, bytes, vo, vel_out_off, bytes) ||
            bufs_overlap(pi, pos_in_off, bytes, fo, force_out_off, bytes) ||
            bufs_partial_overlap(vi, vel_in_off, bytes, vo, vel_out_off, bytes) ||
            bufs_overlap(vi, vel_in_off, bytes, po, pos_out_off, bytes) ||
            bufs_overlap(vi, vel_in_off, bytes, fo, force_out_off, bytes) ||
            bufs_partial_overlap(fi, force_in_off, bytes, fo, force_out_off, bytes) ||
            bufs_overlap(fi, force_in_off, bytes, po, pos_out_off, bytes) ||
            bufs_overlap(fi, force_in_off, bytes, vo, vel_out_off, bytes)) {
            return BM_ERR_ARG;
        }
        if (tb != nil) {
            if (bufs_overlap(tb, thermo_off, tbytes, pi, pos_in_off, bytes) ||
                bufs_overlap(tb, thermo_off, tbytes, vi, vel_in_off, bytes) ||
                bufs_overlap(tb, thermo_off, tbytes, fi, force_in_off, bytes) ||
                bufs_overlap(tb, thermo_off, tbytes, po, pos_out_off, bytes) ||
                bufs_overlap(tb, thermo_off, tbytes, vo, vel_out_off, bytes) ||
                bufs_overlap(tb, thermo_off, tbytes, fo, force_out_off, bytes)) {
                return BM_ERR_ARG;
            }
        }

        float rc = effective_lj_rcut(&desc->lj);
        float min_h = rc + desc->skin;
        uint32_t nx = 1u, ny = 1u, nz = 1u;
        bm_nbody_lj_grid_dims(desc->lj.lx, desc->lj.ly, desc->lj.lz, min_h,
                              desc->lj.n, &nx, &ny, &nz);
        uint32_t ncells = nx * ny * nz;
        lj_scratch_layout lay = make_lj_layout(desc->lj.n, ncells, 1);

        BmNbodyScratch *sc =
            [eng->encode_pool borrowForDevice:eng->dev bytes:lay.total];
        if (sc == nil) {
            return BM_ERR_METAL;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [eng->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }

        nbody_gpu_cache *c = lazy_cache_get(eng);
        float half_skin = 0.5f * desc->skin;
        gpu_lj_grid_params gp = {
            .n = desc->lj.n,
            .nx = nx,
            .ny = ny,
            .nz = nz,
            .ncells = ncells,
            .nblocks = lay.nblocks,
            .conditional = 0u,
            .has_vel = 1u,
            .has_force_in = (fi != nil) ? 1u : 0u,
            .has_force_out = (fo != nil) ? 1u : 0u,
            .lx = desc->lj.lx,
            .ly = desc->lj.ly,
            .lz = desc->lj.lz,
            .inv_lx = 1.0f / desc->lj.lx,
            .inv_ly = 1.0f / desc->lj.ly,
            .inv_lz = 1.0f / desc->lj.lz,
            .dt = desc->dt,
            .hdt = 0.5f * desc->dt,
            .max_disp2 = half_skin * half_skin,
            .force_rebuild = (desc->skin == 0.0f) ? 1u : 0u,
        };

        // Initial cell list build from pos_in
        encode_lj_build(eng, enc, &gp, pi, pos_in_off, sc.privBuf, &lay);

        // Gather vel_in (and optional force_in) into sorted order + save ref_pos
        uint32_t tg_g = clamp_tg(c->lj_verlet_gather_init, 256u);
        [enc setComputePipelineState:c->lj_verlet_gather_init];
        [enc setBuffer:sc.privBuf offset:lay.off_spos atIndex:0];
        [enc setBuffer:sc.privBuf offset:lay.off_sorig atIndex:1];
        [enc setBuffer:vi offset:vel_in_off atIndex:2];
        [enc setBuffer:(fi != nil ? fi : eng->dummy_buf)
                offset:(fi != nil ? force_in_off : 0u)
               atIndex:3];
        [enc setBuffer:sc.privBuf offset:lay.off_svel atIndex:4];
        [enc setBuffer:sc.privBuf offset:lay.off_sforce atIndex:5];
        [enc setBuffer:sc.privBuf offset:lay.off_ref_pos atIndex:6];
        [enc setBuffer:sc.privBuf offset:lay.off_flag atIndex:7];
        [enc setBytes:&gp length:sizeof gp atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((desc->lj.n + tg_g - 1u) / tg_g,
                                              1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_g, 1u, 1u)];

        gpu_lj_force_params fp;
        uint32_t tg_lj = fill_lj_force_params(&desc->lj, nx, ny, nz, 0u,
                                              desc->lj.n, 1u, 0u, &fp);

        if (fi == nil) {
            [enc setComputePipelineState:c->lj_force_eval];
            [enc setBuffer:sc.privBuf offset:lay.off_spos atIndex:0];
            [enc setBuffer:sc.privBuf offset:lay.off_sorig atIndex:1];
            [enc setBuffer:sc.privBuf offset:lay.off_cell_start atIndex:2];
            [enc setBuffer:sc.privBuf offset:lay.off_sforce atIndex:3];
            [enc setBuffer:sc.privBuf offset:lay.off_tg_thermo atIndex:4];
            [enc setBytes:&fp length:sizeof fp atIndex:5];
            [enc setBuffer:sc.privBuf offset:lay.off_scell atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(fp.num_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg_lj, 1u, 1u)];
        }

        uint32_t tg_kd = clamp_tg(c->lj_verlet_kick_drift, 256u);
        uint32_t tg_cp = clamp_tg(c->lj_verlet_copy_for_rebuild, 256u);
        uint32_t tg_k2 = clamp_tg(c->lj_verlet_kick2, 256u);
        gp.conditional = 1u;

        for (uint32_t step = 0u; step < desc->n_steps; step++) {
            [enc setComputePipelineState:c->lj_verlet_kick_drift];
            [enc setBuffer:sc.privBuf offset:lay.off_spos atIndex:0];
            [enc setBuffer:sc.privBuf offset:lay.off_svel atIndex:1];
            [enc setBuffer:sc.privBuf offset:lay.off_sforce atIndex:2];
            [enc setBuffer:sc.privBuf offset:lay.off_ref_pos atIndex:3];
            [enc setBuffer:sc.privBuf offset:lay.off_flag atIndex:4];
            [enc setBytes:&gp length:sizeof gp atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(
                                          (desc->lj.n + tg_kd - 1u) / tg_kd, 1u,
                                          1u)
                threadsPerThreadgroup:MTLSizeMake(tg_kd, 1u, 1u)];

            // Conditional neighbor-skin cell-list rebuild (early-returns if flag==0)
            [enc setComputePipelineState:c->lj_verlet_copy_for_rebuild];
            [enc setBuffer:sc.privBuf offset:lay.off_spos atIndex:0];
            [enc setBuffer:sc.privBuf offset:lay.off_svel atIndex:1];
            [enc setBuffer:sc.privBuf offset:lay.off_sorig atIndex:2];
            [enc setBuffer:sc.privBuf offset:lay.off_tmp_pos atIndex:3];
            [enc setBuffer:sc.privBuf offset:lay.off_tmp_vel atIndex:4];
            [enc setBuffer:sc.privBuf offset:lay.off_tmp_orig atIndex:5];
            [enc setBuffer:sc.privBuf offset:lay.off_flag atIndex:6];
            [enc setBytes:&gp length:sizeof gp atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(
                                          (desc->lj.n + tg_cp - 1u) / tg_cp, 1u,
                                          1u)
                threadsPerThreadgroup:MTLSizeMake(tg_cp, 1u, 1u)];

            encode_lj_build(eng, enc, &gp, sc.privBuf, lay.off_tmp_pos,
                            sc.privBuf, &lay);

            uint32_t do_th = (step + 1u == desc->n_steps && tb != nil) ? 1u : 0u;
            fp.want_thermo = do_th;
            [enc setComputePipelineState:c->lj_force_eval];
            [enc setBuffer:sc.privBuf offset:lay.off_spos atIndex:0];
            [enc setBuffer:sc.privBuf offset:lay.off_sorig atIndex:1];
            [enc setBuffer:sc.privBuf offset:lay.off_cell_start atIndex:2];
            [enc setBuffer:sc.privBuf offset:lay.off_sforce atIndex:3];
            [enc setBuffer:sc.privBuf offset:lay.off_tg_thermo atIndex:4];
            [enc setBytes:&fp length:sizeof fp atIndex:5];
            [enc setBuffer:sc.privBuf offset:lay.off_scell atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(fp.num_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg_lj, 1u, 1u)];

            if (do_th) {
                [enc setComputePipelineState:c->lj_thermo_reduce];
                [enc setBuffer:sc.privBuf offset:lay.off_tg_thermo atIndex:0];
                [enc setBuffer:tb offset:thermo_off atIndex:1];
                [enc setBytes:&fp length:sizeof fp atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }

            [enc setComputePipelineState:c->lj_verlet_kick2];
            [enc setBuffer:sc.privBuf offset:lay.off_spos atIndex:0];
            [enc setBuffer:sc.privBuf offset:lay.off_svel atIndex:1];
            [enc setBuffer:sc.privBuf offset:lay.off_sforce atIndex:2];
            [enc setBytes:&gp length:sizeof gp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(
                                          (desc->lj.n + tg_k2 - 1u) / tg_k2, 1u,
                                          1u)
                threadsPerThreadgroup:MTLSizeMake(tg_k2, 1u, 1u)];
        }

        uint32_t tg_so = clamp_tg(c->lj_verlet_scatter_out, 256u);
        [enc setComputePipelineState:c->lj_verlet_scatter_out];
        [enc setBuffer:sc.privBuf offset:lay.off_spos atIndex:0];
        [enc setBuffer:sc.privBuf offset:lay.off_svel atIndex:1];
        [enc setBuffer:sc.privBuf offset:lay.off_sforce atIndex:2];
        [enc setBuffer:sc.privBuf offset:lay.off_sorig atIndex:3];
        [enc setBuffer:po offset:pos_out_off atIndex:4];
        [enc setBuffer:vo offset:vel_out_off atIndex:5];
        [enc setBuffer:(fo != nil ? fo : eng->dummy_buf)
                offset:(fo != nil ? force_out_off : 0u)
               atIndex:6];
        [enc setBytes:&gp length:sizeof gp atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((desc->lj.n + tg_so - 1u) / tg_so,
                                              1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_so, 1u, 1u)];

        [enc endEncoding];

        uint64_t next_sig = sc.doneSig + 1u;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [eng->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_nbody_kde_encode(bm_gpu_nbody *eng, void *command_buffer,
                                  const bm_nbody_kde_desc *desc,
                                  void *pos_mass_buf, size_t pos_mass_off,
                                  void *rho_out_buf, size_t rho_out_off)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    if (eng == NULL || command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_nbody_kde_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)pos_mass_buf;
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)rho_out_buf;
        size_t in_b = (size_t)desc->n * sizeof(bm_nbody_vec4f);
        size_t out_b = (size_t)desc->n * sizeof(float);

        if (!check_range(pb, pos_mass_off, in_b, 16u) ||
            !check_range(rb, rho_out_off, out_b, 4u) ||
            bufs_overlap(pb, pos_mass_off, in_b, rb, rho_out_off, out_b)) {
            return BM_ERR_ARG;
        }

        float inv_h = 1.0f / desc->h;
        float norm = (float)kde_norm_factor(desc->kernel, (double)desc->h);

        if (desc->lx == 0.0f) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            gpu_kde_params kp = {
                .n = desc->n,
                .i_start = 0u,
                .i_end = desc->n,
                .kernel_kind = (uint32_t)desc->kernel,
                .inv_h2 = inv_h * inv_h,
                .norm = norm,
            };
            id<MTLComputePipelineState> pso = lazy_cache_get(eng)->kde_direct_t64_r4;
            uint32_t ntg = (desc->n + 255u) / 256u;
            [enc setComputePipelineState:pso];
            [enc setBuffer:pb offset:pos_mass_off atIndex:0];
            [enc setBuffer:rb offset:rho_out_off atIndex:1];
            [enc setBytes:&kp length:sizeof kp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(clamp_tg(pso, 64u), 1u, 1u)];
            [enc endEncoding];
            return BM_OK;
        }

        float rc = (desc->kernel == BM_NBODY_KDE_EPANECHNIKOV)
                       ? desc->h
                       : (2.0f * desc->h);
        uint32_t nx = 1u, ny = 1u, nz = 1u;
        bm_nbody_lj_grid_dims(desc->lx, desc->ly, desc->lz, rc, desc->n, &nx,
                              &ny, &nz);
        uint32_t ncells = nx * ny * nz;
        lj_scratch_layout lay = make_lj_layout(desc->n, ncells, 0);
        BmNbodyScratch *sc =
            [eng->encode_pool borrowForDevice:eng->dev bytes:lay.total];
        if (sc == nil) {
            return BM_ERR_METAL;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [eng->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }

        gpu_lj_grid_params gp = {
            .n = desc->n,
            .nx = nx,
            .ny = ny,
            .nz = nz,
            .ncells = ncells,
            .nblocks = lay.nblocks,
            .conditional = 0u,
            .lx = desc->lx,
            .ly = desc->ly,
            .lz = desc->lz,
            .inv_lx = 1.0f / desc->lx,
            .inv_ly = 1.0f / desc->ly,
            .inv_lz = 1.0f / desc->lz,
        };
        encode_lj_build(eng, enc, &gp, pb, pos_mass_off, sc.privBuf, &lay);

        gpu_kde_params kp = {
            .n = desc->n,
            .i_start = 0u,
            .i_end = desc->n,
            .kernel_kind = (uint32_t)desc->kernel,
            .nx = nx,
            .ny = ny,
            .nz = nz,
            .ncells = ncells,
            .write_sorted = 0u,
            .lx = desc->lx,
            .ly = desc->ly,
            .lz = desc->lz,
            .hlx = 0.5f * desc->lx,
            .hly = 0.5f * desc->ly,
            .hlz = 0.5f * desc->lz,
            .inv_h2 = inv_h * inv_h,
            .norm = norm,
        };
        id<MTLComputePipelineState> pso = lazy_cache_get(eng)->kde_cell_eval;
        uint32_t tg = clamp_tg(pso, 256u);
        [enc setComputePipelineState:pso];
        [enc setBuffer:sc.privBuf offset:lay.off_spos atIndex:0];
        [enc setBuffer:sc.privBuf offset:lay.off_sorig atIndex:1];
        [enc setBuffer:sc.privBuf offset:lay.off_cell_start atIndex:2];
        [enc setBuffer:rb offset:rho_out_off atIndex:3];
        [enc setBytes:&kp length:sizeof kp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((desc->n + tg - 1u) / tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        [enc endEncoding];

        uint64_t next_sig = sc.doneSig + 1u;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [eng->encode_pool recycle:sc];
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Blocking Execution APIs (AUTO / GPU / CPU / HETERO)
// ---------------------------------------------------------------------------

bm_status bm_gpu_nbody_direct(bm_gpu_nbody *eng,
                              const bm_nbody_direct_desc *desc,
                              void *pos_mass_buf, void *acc_pot_buf,
                              double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_nbody_direct_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    float eps_f = (float)desc->eps;
    if (!isfinite((float)desc->G) || !isfinite(eps_f) || eps_f <= 0.0f ||
        !isfinite(eps_f * eps_f) || eps_f * eps_f <= 0.0f) {
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)pos_mass_buf;
        id<MTLBuffer> ab = (__bridge id<MTLBuffer>)acc_pot_buf;
        size_t bytes = (size_t)desc->n * sizeof(bm_nbody_vec4f);
        if (!check_range(pb, 0u, bytes, 16u) ||
            !check_range(ab, 0u, bytes, 16u) ||
            bufs_overlap(pb, 0u, bytes, ab, 0u, bytes)) {
            return BM_ERR_ARG;
        }

        int any_priv = is_private_buf(pb) || is_private_buf(ab);
        if ((eng->mode == BM_NBODY_CPU || eng->mode == BM_NBODY_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        bm_nbody_mode run_mode = eng->mode;
        if (run_mode == BM_NBODY_AUTO) {
            if (any_priv) {
                run_mode = BM_NBODY_GPU;
            } else if (desc->n < 1024u) {
                run_mode = BM_NBODY_CPU;
            } else if (desc->n >= 8192u) {
                run_mode = BM_NBODY_HETERO;
            } else {
                run_mode = BM_NBODY_GPU;
            }
        }

        if (run_mode == BM_NBODY_CPU) {
            return bm_cpu_nbody_direct(desc,
                                       (const bm_nbody_vec4f *)pb.contents,
                                       (bm_nbody_vec4f *)ab.contents, 0u);
        }

        pthread_mutex_lock(&eng->lock);

        if (run_mode == BM_NBODY_HETERO && desc->n < 2048u &&
            eng->pinned_split == 0.0f) {
            pthread_mutex_unlock(&eng->lock);
            return bm_cpu_nbody_direct(desc,
                                       (const bm_nbody_vec4f *)pb.contents,
                                       (bm_nbody_vec4f *)ab.contents, 0u);
        }

        if (run_mode == BM_NBODY_GPU) {
            uint32_t sj = choose_direct_split_j(desc->n, desc->n);
            size_t pbytes =
                (sj > 1u) ? ((size_t)sj * desc->n * sizeof(bm_nbody_vec4f)) : 0u;
            st = ensure_exec_scratch_locked(eng, pbytes);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (cb == nil || enc == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            gpu_direct_params p = {
                .n = desc->n,
                .i_start = 0u,
                .i_end = desc->n,
                .compute_pot = desc->compute_potential,
                .verlet_mode = 0u,
                .has_acc_out = 1u,
                .copy_pos = 0u,
                .split_j = sj,
                .G = (float)desc->G,
                .eps2 = eps_f * eps_f,
            };
            encode_direct_dispatch(
                eng, enc, &p, pb, 0u, nil, 0u, nil, 0u, nil, 0u, ab, 0u,
                sj > 1u ? eng->exec_scratch.privBuf : nil, 0u);
            [enc endEncoding];
            st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // Whole-machine BM_NBODY_HETERO: strictly 128-byte cache-line disjoint
        // split [0, g_n) on GPU + [g_n, N) on 10-core NEON CPU.
        uint64_t key = ((uint64_t)desc->n << 1) | (uint64_t)desc->compute_potential;
        uint32_t g_n = choose_split_aligned(eng, 0, key, desc->n,
                                            sizeof(bm_nbody_vec4f));
        if (g_n == 0u) {
            pthread_mutex_unlock(&eng->lock);
            return bm_cpu_nbody_direct(desc,
                                       (const bm_nbody_vec4f *)pb.contents,
                                       (bm_nbody_vec4f *)ab.contents, 0u);
        }
        uint32_t c_n = desc->n - g_n;
        uint32_t sj = choose_direct_split_j(desc->n, g_n);
        size_t pbytes =
            (sj > 1u) ? ((size_t)sj * g_n * sizeof(bm_nbody_vec4f)) : 0u;
        st = ensure_exec_scratch_locked(eng, pbytes);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        gpu_direct_params p = {
            .n = desc->n,
            .i_start = 0u,
            .i_end = g_n,
            .compute_pot = desc->compute_potential,
            .verlet_mode = 0u,
            .has_acc_out = 1u,
            .copy_pos = 0u,
            .split_j = sj,
            .G = (float)desc->G,
            .eps2 = eps_f * eps_f,
        };
        encode_direct_dispatch(eng, enc, &p, pb, 0u, nil, 0u, nil, 0u, nil, 0u,
                               ab, 0u,
                               sj > 1u ? eng->exec_scratch.privBuf : nil, 0u);
        [enc endEncoding];

        int cal_wait = want_hetero_cal_wait(eng, 0, key, gpu_ns_out);
        uint64_t sig = 0u;
        if (!cal_wait) {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
        }
        uint64_t t_commit = bm_cpu_now_ns();
        [cb commit];

        uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cst = bm_cpu_nbody_direct_range(
            desc, (const bm_nbody_vec4f *)pb.contents,
            (bm_nbody_vec4f *)ab.contents, g_n, desc->n, 0u);
        uint64_t t_cpu1 = bm_cpu_now_ns();

        bm_status gst;
        if (cal_wait) {
            [cb waitUntilCompleted];
            gst = (cb.status == MTLCommandBufferStatusCompleted) ? BM_OK
                                                                 : BM_ERR_GPU;
        } else {
            gst = wait_event_spin(eng, cb, sig);
        }
        uint64_t t_wake = bm_cpu_now_ns();

        if (gst == BM_OK && cst == BM_OK) {
            record_hetero_timing(eng, 0, key, desc->n, g_n, c_n, cal_wait, cb,
                                 t_commit, t_cpu0, t_cpu1, t_wake, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return gst != BM_OK ? gst : cst;
    }
}

bm_status bm_gpu_nbody_verlet_steps(bm_gpu_nbody *eng,
                                    const bm_nbody_verlet_desc *desc,
                                    void *pos_in_buf, void *vel_in_buf,
                                    void *acc_in_buf, void *pos_out_buf,
                                    void *vel_out_buf, void *acc_out_buf,
                                    double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_nbody_verlet_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    float eps_f = (float)desc->eps;
    float dt_f = (float)desc->dt;
    if (!isfinite((float)desc->G) || !isfinite(eps_f) || eps_f <= 0.0f ||
        !isfinite(eps_f * eps_f) || eps_f * eps_f <= 0.0f || !isfinite(dt_f) ||
        dt_f == 0.0f) {
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        id<MTLBuffer> pi = (__bridge id<MTLBuffer>)pos_in_buf;
        id<MTLBuffer> vi = (__bridge id<MTLBuffer>)vel_in_buf;
        id<MTLBuffer> ai = (__bridge id<MTLBuffer>)acc_in_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)pos_out_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)vel_out_buf;
        id<MTLBuffer> ao = (__bridge id<MTLBuffer>)acc_out_buf;
        size_t bytes = (size_t)desc->n * sizeof(bm_nbody_vec4f);

        if (!check_range(pi, 0u, bytes, 16u) ||
            !check_range(vi, 0u, bytes, 16u) ||
            !check_range(po, 0u, bytes, 16u) ||
            !check_range(vo, 0u, bytes, 16u) ||
            (ai != nil && !check_range(ai, 0u, bytes, 16u)) ||
            (ao != nil && !check_range(ao, 0u, bytes, 16u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(po, 0u, bytes, vo, 0u, bytes) ||
            bufs_overlap(po, 0u, bytes, ao, 0u, bytes) ||
            bufs_overlap(vo, 0u, bytes, ao, 0u, bytes) ||
            bufs_partial_overlap(pi, 0u, bytes, po, 0u, bytes) ||
            bufs_overlap(pi, 0u, bytes, vo, 0u, bytes) ||
            bufs_overlap(pi, 0u, bytes, ao, 0u, bytes) ||
            bufs_partial_overlap(vi, 0u, bytes, vo, 0u, bytes) ||
            bufs_overlap(vi, 0u, bytes, po, 0u, bytes) ||
            bufs_overlap(vi, 0u, bytes, ao, 0u, bytes) ||
            bufs_partial_overlap(ai, 0u, bytes, ao, 0u, bytes) ||
            bufs_overlap(ai, 0u, bytes, po, 0u, bytes) ||
            bufs_overlap(ai, 0u, bytes, vo, 0u, bytes)) {
            return BM_ERR_ARG;
        }

        int any_priv = is_private_buf(pi) || is_private_buf(vi) ||
                       is_private_buf(ai) || is_private_buf(po) ||
                       is_private_buf(vo) || is_private_buf(ao);
        if ((eng->mode == BM_NBODY_CPU || eng->mode == BM_NBODY_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        bm_nbody_mode run_mode = eng->mode;
        if (run_mode == BM_NBODY_AUTO) {
            if (any_priv) {
                run_mode = BM_NBODY_GPU;
            } else if (desc->n < 1024u) {
                run_mode = BM_NBODY_CPU;
            } else if (desc->n >= 16384u) {
                run_mode = BM_NBODY_HETERO;
            } else {
                run_mode = BM_NBODY_GPU;
            }
        }

        if (run_mode == BM_NBODY_CPU) {
            return bm_cpu_nbody_verlet_steps(
                desc, (const bm_nbody_vec4f *)pi.contents,
                (const bm_nbody_vec4f *)vi.contents,
                ai != nil ? (const bm_nbody_vec4f *)ai.contents : NULL,
                (bm_nbody_vec4f *)po.contents, (bm_nbody_vec4f *)vo.contents,
                ao != nil ? (bm_nbody_vec4f *)ao.contents : NULL, 0u);
        }

        if (run_mode == BM_NBODY_GPU) {
            pthread_mutex_lock(&eng->lock);
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            st = bm_gpu_nbody_verlet_steps_encode(
                eng, (__bridge void *)cb, desc, pos_in_buf, 0u, vel_in_buf, 0u,
                acc_in_buf, 0u, pos_out_buf, 0u, vel_out_buf, 0u, acc_out_buf,
                0u);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // BM_NBODY_HETERO multi-step Verlet over shared unified buffers with
        // strictly 128-byte cache-line disjoint force partition per step.
        pthread_mutex_lock(&eng->lock);
        uint64_t key = ((uint64_t)desc->n << 1) | (uint64_t)desc->compute_potential;
        uint32_t g_n = choose_split_aligned(eng, 4, key, desc->n,
                                            sizeof(bm_nbody_vec4f));
        if (g_n == 0u) {
            pthread_mutex_unlock(&eng->lock);
            return bm_cpu_nbody_verlet_steps(
                desc, (const bm_nbody_vec4f *)pi.contents,
                (const bm_nbody_vec4f *)vi.contents,
                ai != nil ? (const bm_nbody_vec4f *)ai.contents : NULL,
                (bm_nbody_vec4f *)po.contents, (bm_nbody_vec4f *)vo.contents,
                ao != nil ? (bm_nbody_vec4f *)ao.contents : NULL, 0u);
        }

        size_t v4 = align256(bytes);
        st = ensure_shared_buf_locked(eng, 3u * v4);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        id<MTLBuffer> sb = eng->shared_buf;
        size_t off_pos = 0u, off_vel = v4, off_acc = 2u * v4;
        bm_nbody_vec4f *pptr = (bm_nbody_vec4f *)((uint8_t *)sb.contents + off_pos);
        bm_nbody_vec4f *vptr = (bm_nbody_vec4f *)((uint8_t *)sb.contents + off_vel);
        bm_nbody_vec4f *aptr = (bm_nbody_vec4f *)((uint8_t *)sb.contents + off_acc);
        memcpy(pptr, pi.contents, bytes);
        memcpy(vptr, vi.contents, bytes);

        bm_nbody_direct_desc dd = {
            .n = desc->n,
            .G = desc->G,
            .eps = desc->eps,
            .compute_potential = 0u,
        };
        float hdt = 0.5f * dt_f;
        uint32_t c_n = desc->n - g_n;
        uint32_t sj = choose_direct_split_j(desc->n, g_n);
        size_t pbytes =
            (sj > 1u) ? ((size_t)sj * g_n * sizeof(bm_nbody_vec4f)) : 0u;
        st = ensure_exec_scratch_locked(eng, pbytes);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // Helper lambda-style loop for step force eval in HETERO mode
        int have_a0 = (ai != nil);
        if (have_a0) {
            memcpy(aptr, ai.contents, bytes);
        }
        for (uint32_t phase = have_a0 ? 1u : 0u; phase <= desc->n_steps;
             phase++) {
            if (phase >= 1u) {
                for (uint32_t i = 0u; i < desc->n; i++) {
                    float vx = fmaf(hdt, aptr[i].x, vptr[i].x);
                    float vy = fmaf(hdt, aptr[i].y, vptr[i].y);
                    float vz = fmaf(hdt, aptr[i].z, vptr[i].z);
                    vptr[i] = (bm_nbody_vec4f){vx, vy, vz, 0.0f};
                    pptr[i].x = fmaf(dt_f, vx, pptr[i].x);
                    pptr[i].y = fmaf(dt_f, vy, pptr[i].y);
                    pptr[i].z = fmaf(dt_f, vz, pptr[i].z);
                }
            }
            dd.compute_potential =
                (phase == desc->n_steps) ? desc->compute_potential : 0u;
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (cb == nil || enc == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            gpu_direct_params gp = {
                .n = desc->n,
                .i_start = 0u,
                .i_end = g_n,
                .compute_pot = dd.compute_potential,
                .verlet_mode = 0u,
                .has_acc_out = 1u,
                .copy_pos = 0u,
                .split_j = sj,
                .G = (float)desc->G,
                .eps2 = eps_f * eps_f,
            };
            encode_direct_dispatch(
                eng, enc, &gp, sb, off_pos, nil, 0u, nil, 0u, nil, 0u, sb,
                off_acc, sj > 1u ? eng->exec_scratch.privBuf : nil, 0u);
            [enc endEncoding];

            int cal_wait = want_hetero_cal_wait(eng, 4, key, gpu_ns_out);
            uint64_t sig = 0u;
            if (!cal_wait) {
                sig = ++eng->signal;
                [cb encodeSignalEvent:eng->event value:sig];
            }
            uint64_t t_commit = bm_cpu_now_ns();
            [cb commit];
            uint64_t t_cpu0 = bm_cpu_now_ns();
            bm_status cst =
                bm_cpu_nbody_direct_range(&dd, pptr, aptr, g_n, desc->n, 0u);
            uint64_t t_cpu1 = bm_cpu_now_ns();
            bm_status gst;
            if (cal_wait) {
                [cb waitUntilCompleted];
                gst = (cb.status == MTLCommandBufferStatusCompleted)
                          ? BM_OK
                          : BM_ERR_GPU;
            } else {
                gst = wait_event_spin(eng, cb, sig);
            }
            uint64_t t_wake = bm_cpu_now_ns();
            if (gst != BM_OK || cst != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return gst != BM_OK ? gst : cst;
            }
            record_hetero_timing(eng, 4, key, desc->n, g_n, c_n, cal_wait, cb,
                                 t_commit, t_cpu0, t_cpu1, t_wake, gpu_ns_out);
            if (phase >= 1u) {
                for (uint32_t i = 0u; i < desc->n; i++) {
                    vptr[i].x = fmaf(hdt, aptr[i].x, vptr[i].x);
                    vptr[i].y = fmaf(hdt, aptr[i].y, vptr[i].y);
                    vptr[i].z = fmaf(hdt, aptr[i].z, vptr[i].z);
                    vptr[i].w = 0.0f;
                }
            }
        }

        memcpy(po.contents, pptr, bytes);
        memcpy(vo.contents, vptr, bytes);
        if (ao != nil) {
            memcpy(ao.contents, aptr, bytes);
        }
        pthread_mutex_unlock(&eng->lock);
        return BM_OK;
    }
}

bm_status bm_gpu_nbody_lj_forces(bm_gpu_nbody *eng,
                                 const bm_nbody_lj_desc *desc,
                                 void *pos_mass_buf, void *force_pot_buf,
                                 bm_nbody_lj_thermo *thermo_out,
                                 double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (thermo_out != NULL) {
        memset(thermo_out, 0, sizeof *thermo_out);
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_nbody_lj_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }

    @autoreleasepool {
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)pos_mass_buf;
        id<MTLBuffer> fb = (__bridge id<MTLBuffer>)force_pot_buf;
        size_t bytes = (size_t)desc->n * sizeof(bm_nbody_vec4f);
        if (!check_range(pb, 0u, bytes, 16u) ||
            !check_range(fb, 0u, bytes, 16u) ||
            bufs_overlap(pb, 0u, bytes, fb, 0u, bytes)) {
            return BM_ERR_ARG;
        }

        int any_priv = is_private_buf(pb) || is_private_buf(fb);
        if ((eng->mode == BM_NBODY_CPU || eng->mode == BM_NBODY_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        bm_nbody_mode run_mode = eng->mode;
        if (run_mode == BM_NBODY_AUTO) {
            if (any_priv) {
                run_mode = BM_NBODY_GPU;
            } else if (desc->n < 8192u) {
                run_mode = BM_NBODY_CPU;
            } else if (desc->n >= 65536u) {
                run_mode = BM_NBODY_HETERO;
            } else {
                run_mode = BM_NBODY_GPU;
            }
        }

        if (run_mode == BM_NBODY_CPU) {
            return bm_cpu_nbody_lj_forces(desc,
                                          (const bm_nbody_vec4f *)pb.contents,
                                          (bm_nbody_vec4f *)fb.contents,
                                          thermo_out, 0u);
        }

        float rc = effective_lj_rcut(desc);
        uint32_t nx = 1u, ny = 1u, nz = 1u;
        bm_nbody_lj_grid_dims(desc->lx, desc->ly, desc->lz, rc, desc->n, &nx,
                              &ny, &nz);
        uint32_t ncells = nx * ny * nz;

        pthread_mutex_lock(&eng->lock);

        if (run_mode == BM_NBODY_HETERO && desc->n < 16384u &&
            eng->pinned_split == 0.0f) {
            run_mode = BM_NBODY_GPU;
        }

        if (run_mode == BM_NBODY_GPU) {
            lj_scratch_layout lay = make_lj_layout(desc->n, ncells, 0);
            st = ensure_exec_scratch_locked(eng, lay.total);
            if (st == BM_OK && thermo_out != NULL) {
                st = ensure_shared_thermo_locked(
                    eng, (size_t)lay.num_tgs * BM_NBODY_LJ_THERMO_FLOATS *
                             sizeof(float));
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }

            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (cb == nil || enc == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }

            gpu_lj_grid_params gp = {
                .n = desc->n,
                .nx = nx,
                .ny = ny,
                .nz = nz,
                .ncells = ncells,
                .nblocks = lay.nblocks,
                .conditional = 0u,
                .lx = desc->lx,
                .ly = desc->ly,
                .lz = desc->lz,
                .inv_lx = 1.0f / desc->lx,
                .inv_ly = 1.0f / desc->ly,
                .inv_lz = 1.0f / desc->lz,
            };
            encode_lj_build(eng, enc, &gp, pb, 0u, eng->exec_scratch.privBuf,
                            &lay);

            gpu_lj_force_params fp;
            uint32_t tg_lj = fill_lj_force_params(desc, nx, ny, nz, 0u, desc->n,
                                                  0u, thermo_out != NULL ? 1u : 0u,
                                                  &fp);

            [enc setComputePipelineState:lazy_cache_get(eng)->lj_force_eval];
            [enc setBuffer:eng->exec_scratch.privBuf
                    offset:lay.off_spos
                   atIndex:0];
            [enc setBuffer:eng->exec_scratch.privBuf
                    offset:lay.off_sorig
                   atIndex:1];
            [enc setBuffer:eng->exec_scratch.privBuf
                    offset:lay.off_cell_start
                   atIndex:2];
            [enc setBuffer:fb offset:0u atIndex:3];
            [enc setBuffer:(thermo_out != NULL ? eng->shared_thermo
                                               : eng->exec_scratch.privBuf)
                    offset:(thermo_out != NULL ? 0u : lay.off_tg_thermo)
                   atIndex:4];
            [enc setBytes:&fp length:sizeof fp atIndex:5];
            [enc setBuffer:eng->exec_scratch.privBuf
                    offset:lay.off_scell
                   atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(fp.num_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg_lj, 1u, 1u)];
            [enc endEncoding];

            st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            if (st == BM_OK && thermo_out != NULL) {
                const float *tp = (const float *)eng->shared_thermo.contents;
                for (uint32_t t = 0u; t < fp.num_tgs; t++) {
                    const float *row = tp + (size_t)t * BM_NBODY_LJ_THERMO_FLOATS;
                    thermo_out->potential_energy += (double)row[0];
                    for (int k = 0; k < 6; k++) {
                        thermo_out->virial[k] += (double)row[1 + k];
                    }
                }
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // Whole-machine BM_NBODY_HETERO (Two Pipelined Metal Command Buffers):
        // 1. CB1 builds O(N) cell list into shared_buf (247 GB/s) and signals
        //    sig_build on completion so CPU wakes immediately (~100 us).
        // 2. CB2 is committed right behind CB1 on the same queue (zero GPU
        //    bubble!) to evaluate [0, g_s) directly into force_out (~92%).
        // 3. The instant CB1 signals sig_build, 10 P-cores concurrently evaluate
        //    [g_s, N) into disjoint cpu_tmp_force[0..c_s) (zero shared written
        //    cache lines with force_out!).
        // 4. After CB2 finishes, 10 P-cores scatter only the tiny ~8% tail
        //    cpu_tmp_force -> force_out and combine thermodynamics.
        uint64_t key = ((uint64_t)desc->n << 8) ^ ((uint64_t)ncells << 2) ^
                       (uint64_t)desc->shift_mode;
        uint32_t g_s = choose_split_aligned(eng, 1, key, desc->n,
                                            sizeof(bm_nbody_vec4f));
        if (g_s == 0u || g_s >= desc->n) {
            pthread_mutex_unlock(&eng->lock);
            return bm_cpu_nbody_lj_forces(desc,
                                          (const bm_nbody_vec4f *)pb.contents,
                                          (bm_nbody_vec4f *)fb.contents,
                                          thermo_out, 0u);
        }
        uint32_t c_s = desc->n - g_s;

        lj_scratch_layout lay = make_lj_layout(desc->n, ncells, 0);
        size_t off_cpu_tmp = lay.total;
        size_t total_shared =
            off_cpu_tmp + align256((size_t)c_s * sizeof(bm_nbody_vec4f));
        st = ensure_shared_buf_locked(eng, total_shared);
        gpu_lj_force_params fp;
        uint32_t tg_lj = fill_lj_force_params(desc, nx, ny, nz, 0u, g_s, 0u,
                                              thermo_out != NULL ? 1u : 0u, &fp);
        if (st == BM_OK && thermo_out != NULL) {
            st = ensure_shared_thermo_locked(
                eng, (size_t)fp.num_tgs * BM_NBODY_LJ_THERMO_FLOATS *
                         sizeof(float));
        }
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        id<MTLCommandBuffer> cb1 = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
        id<MTLCommandBuffer> cb2 = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
        if (cb1 == nil || enc1 == nil || cb2 == nil || enc2 == nil) {
            if (enc1 != nil) [enc1 endEncoding];
            if (enc2 != nil) [enc2 endEncoding];
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }

        gpu_lj_grid_params gp = {
            .n = desc->n,
            .nx = nx,
            .ny = ny,
            .nz = nz,
            .ncells = ncells,
            .nblocks = lay.nblocks,
            .conditional = 0u,
            .lx = desc->lx,
            .ly = desc->ly,
            .lz = desc->lz,
            .inv_lx = 1.0f / desc->lx,
            .inv_ly = 1.0f / desc->ly,
            .inv_lz = 1.0f / desc->lz,
        };
        encode_lj_build(eng, enc1, &gp, pb, 0u, eng->shared_buf, &lay);
        [enc1 endEncoding];

        uint64_t sig_build = ++eng->signal;
        [cb1 encodeSignalEvent:eng->event value:sig_build];

        [enc2 setComputePipelineState:lazy_cache_get(eng)->lj_force_eval];
        [enc2 setBuffer:eng->shared_buf offset:lay.off_spos atIndex:0];
        [enc2 setBuffer:eng->shared_buf offset:lay.off_sorig atIndex:1];
        [enc2 setBuffer:eng->shared_buf offset:lay.off_cell_start atIndex:2];
        [enc2 setBuffer:fb offset:0u atIndex:3];
        [enc2 setBuffer:(thermo_out != NULL ? eng->shared_thermo
                                            : eng->shared_buf)
                 offset:(thermo_out != NULL ? 0u : lay.off_tg_thermo)
                atIndex:4];
        [enc2 setBytes:&fp length:sizeof fp atIndex:5];
        [enc2 setBuffer:eng->shared_buf offset:lay.off_scell atIndex:6];
        [enc2 dispatchThreadgroups:MTLSizeMake(fp.num_tgs, 1u, 1u)
             threadsPerThreadgroup:MTLSizeMake(tg_lj, 1u, 1u)];
        [enc2 endEncoding];

        int cal_wait = want_hetero_cal_wait(eng, 1, key, gpu_ns_out);
        uint64_t sig_done = 0u;
        if (!cal_wait) {
            sig_done = ++eng->signal;
            [cb2 encodeSignalEvent:eng->event value:sig_done];
        }
        [cb1 commit];
        [cb2 commit];

        bm_status bst = wait_event_spin(eng, cb1, sig_build);
        if (bst != BM_OK) {
            [cb2 waitUntilCompleted];
            pthread_mutex_unlock(&eng->lock);
            return bst;
        }
        uint64_t t_build = bm_cpu_now_ns();

        uint8_t *sbase = (uint8_t *)eng->shared_buf.contents;
        const bm_nbody_vec4f *spos =
            (const bm_nbody_vec4f *)(sbase + lay.off_spos);
        const uint32_t *sorig = (const uint32_t *)(sbase + lay.off_sorig);
        const uint32_t *cstart = (const uint32_t *)(sbase + lay.off_cell_start);
        bm_nbody_vec4f *cpu_tmp = (bm_nbody_vec4f *)(sbase + off_cpu_tmp);

        bm_nbody_lj_thermo cpu_th = {0};
        bm_status cst = bm_cpu_nbody_lj_forces_sorted_range(
            desc, spos, sorig, cstart, nx, ny, nz, g_s, desc->n, cpu_tmp, 2,
            thermo_out != NULL ? &cpu_th : NULL, 0u);
        uint64_t t_cpu1 = bm_cpu_now_ns();

        bm_status gst;
        if (cal_wait) {
            [cb2 waitUntilCompleted];
            gst = (cb2.status == MTLCommandBufferStatusCompleted) ? BM_OK
                                                                  : BM_ERR_GPU;
        } else {
            gst = wait_event_spin(eng, cb2, sig_done);
        }
        uint64_t t_wake = bm_cpu_now_ns();

        if (gst == BM_OK && cst == BM_OK) {
            uint64_t t_sc0 = bm_cpu_now_ns();
            bm_cpu_nbody_lj_scatter_forces(cpu_tmp, sorig + g_s,
                                           (bm_nbody_vec4f *)fb.contents, c_s,
                                           0u);
            uint64_t t_sc_dur = bm_cpu_now_ns() - t_sc0;
            if (thermo_out != NULL) {
                thermo_out->potential_energy = cpu_th.potential_energy;
                for (int k = 0; k < 6; k++) {
                    thermo_out->virial[k] = cpu_th.virial[k];
                }
                const float *tp = (const float *)eng->shared_thermo.contents;
                for (uint32_t t = 0u; t < fp.num_tgs; t++) {
                    const float *row = tp + (size_t)t * BM_NBODY_LJ_THERMO_FLOATS;
                    thermo_out->potential_energy += (double)row[0];
                    for (int k = 0; k < 6; k++) {
                        thermo_out->virial[k] += (double)row[1 + k];
                    }
                }
            }
            nbody_hetero_track *tr = &eng->track[1];
            if (tr->key != key) {
                memset(tr, 0, sizeof *tr);
                tr->key = key;
                tr->gpu_frac = default_hetero_frac(1);
            }
            int gpu_measured = 0;
            if (cal_wait) {
                CFTimeInterval gs1 = cb1.GPUStartTime, ge1 = cb1.GPUEndTime;
                CFTimeInterval gs2 = cb2.GPUStartTime, ge2 = cb2.GPUEndTime;
                double b_ns = (ge1 > gs1 && gs1 > 0.0) ? (ge1 - gs1) * 1e9 : 0.0;
                double f_ns = (ge2 > gs2 && gs2 > 0.0) ? (ge2 - gs2) * 1e9 : 0.0;
                if (gpu_ns_out != NULL) {
                    *gpu_ns_out = b_ns + f_ns;
                }
                if (tr->calls >= 2u && f_ns > 1000.0) {
                    update_rate(&tr->gpu_rate, (double)g_s, (uint64_t)f_ns);
                    gpu_measured = 1;
                }
            } else if (tr->calls >= 2u && t_wake > t_cpu1 + 5000ull &&
                       t_wake > t_build) {
                update_rate(&tr->gpu_rate, (double)g_s, t_wake - t_build);
                gpu_measured = 1;
            }
            if (tr->calls >= 2u) {
                uint64_t cpu_dur = (t_cpu1 - t_build) + t_sc_dur;
                update_rate(&tr->cpu_rate, (double)c_s, cpu_dur);
            }
            tr->calls++;
            if (eng->pinned_split == 0.0f && tr->calls >= 3u) {
                if (!gpu_measured && !cal_wait && t_wake <= t_cpu1 + 5000ull) {
                    double nf = tr->gpu_frac + 0.025;
                    if (nf > NBODY_HETERO_MAX_FRAC) nf = NBODY_HETERO_MAX_FRAC;
                    tr->gpu_frac = nf;
                } else if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
                    double t_cpu_all = (double)desc->n / tr->cpu_rate;
                    double t_gpu_all = (double)desc->n / tr->gpu_rate;
                    double wake_oh = 120000.0;
                    if (wake_oh > 0.25 * t_gpu_all) wake_oh = 0.25 * t_gpu_all;
                    double f = (t_cpu_all + wake_oh) / (t_gpu_all + t_cpu_all);
                    if (f < NBODY_HETERO_MIN_FRAC) f = NBODY_HETERO_MIN_FRAC;
                    if (f > NBODY_HETERO_MAX_FRAC) f = NBODY_HETERO_MAX_FRAC;
                    if (fabs(f - tr->gpu_frac) >= NBODY_HETERO_HYSTERESIS) {
                        tr->gpu_frac = f;
                    }
                }
            }
        }

        pthread_mutex_unlock(&eng->lock);
        return gst != BM_OK ? gst : cst;
    }
}

bm_status bm_gpu_nbody_lj_verlet_steps(bm_gpu_nbody *eng,
                                       const bm_nbody_lj_verlet_desc *desc,
                                       void *pos_in_buf, void *vel_in_buf,
                                       void *force_in_buf, void *pos_out_buf,
                                       void *vel_out_buf, void *force_out_buf,
                                       bm_nbody_lj_thermo *thermo_out,
                                       double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (thermo_out != NULL) {
        memset(thermo_out, 0, sizeof *thermo_out);
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_nbody_lj_verlet_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }

    @autoreleasepool {
        id<MTLBuffer> pi = (__bridge id<MTLBuffer>)pos_in_buf;
        id<MTLBuffer> vi = (__bridge id<MTLBuffer>)vel_in_buf;
        id<MTLBuffer> fi = (__bridge id<MTLBuffer>)force_in_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)pos_out_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)vel_out_buf;
        id<MTLBuffer> fo = (__bridge id<MTLBuffer>)force_out_buf;
        size_t bytes = (size_t)desc->lj.n * sizeof(bm_nbody_vec4f);

        if (!check_range(pi, 0u, bytes, 16u) ||
            !check_range(vi, 0u, bytes, 16u) ||
            !check_range(po, 0u, bytes, 16u) ||
            !check_range(vo, 0u, bytes, 16u) ||
            (fi != nil && !check_range(fi, 0u, bytes, 16u)) ||
            (fo != nil && !check_range(fo, 0u, bytes, 16u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(po, 0u, bytes, vo, 0u, bytes) ||
            bufs_overlap(po, 0u, bytes, fo, 0u, bytes) ||
            bufs_overlap(vo, 0u, bytes, fo, 0u, bytes) ||
            bufs_partial_overlap(pi, 0u, bytes, po, 0u, bytes) ||
            bufs_overlap(pi, 0u, bytes, vo, 0u, bytes) ||
            bufs_overlap(pi, 0u, bytes, fo, 0u, bytes) ||
            bufs_partial_overlap(vi, 0u, bytes, vo, 0u, bytes) ||
            bufs_overlap(vi, 0u, bytes, po, 0u, bytes) ||
            bufs_overlap(vi, 0u, bytes, fo, 0u, bytes) ||
            bufs_partial_overlap(fi, 0u, bytes, fo, 0u, bytes) ||
            bufs_overlap(fi, 0u, bytes, po, 0u, bytes) ||
            bufs_overlap(fi, 0u, bytes, vo, 0u, bytes)) {
            return BM_ERR_ARG;
        }

        int any_priv = is_private_buf(pi) || is_private_buf(vi) ||
                       is_private_buf(fi) || is_private_buf(po) ||
                       is_private_buf(vo) || is_private_buf(fo);
        if ((eng->mode == BM_NBODY_CPU || eng->mode == BM_NBODY_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        bm_nbody_mode run_mode = eng->mode;
        if (run_mode == BM_NBODY_AUTO) {
            if (any_priv || desc->lj.n >= 8192u) {
                run_mode = BM_NBODY_GPU;
            } else {
                run_mode = BM_NBODY_CPU;
            }
        }

        if (run_mode == BM_NBODY_CPU) {
            return bm_cpu_nbody_lj_verlet_steps(
                desc, (const bm_nbody_vec4f *)pi.contents,
                (const bm_nbody_vec4f *)vi.contents,
                fi != nil ? (const bm_nbody_vec4f *)fi.contents : NULL,
                (bm_nbody_vec4f *)po.contents, (bm_nbody_vec4f *)vo.contents,
                fo != nil ? (bm_nbody_vec4f *)fo.contents : NULL, thermo_out,
                0u);
        }

        // Single-CB GPU path (also serves BM_NBODY_HETERO when n < 32768,
        // avoiding per-step host sync overhead across multi-step MD).
        if (run_mode == BM_NBODY_GPU || desc->lj.n < 32768u) {
            pthread_mutex_lock(&eng->lock);
            if (thermo_out != NULL) {
                st = ensure_shared_thermo_locked(
                    eng, BM_NBODY_LJ_THERMO_FLOATS * sizeof(float));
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
            st = bm_gpu_nbody_lj_verlet_steps_encode(
                eng, (__bridge void *)cb, desc, pos_in_buf, 0u, vel_in_buf, 0u,
                force_in_buf, 0u, pos_out_buf, 0u, vel_out_buf, 0u,
                force_out_buf, 0u,
                thermo_out != NULL ? (__bridge void *)eng->shared_thermo : NULL,
                0u);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            if (st == BM_OK && thermo_out != NULL) {
                const float *tp = (const float *)eng->shared_thermo.contents;
                thermo_out->potential_energy = (double)tp[0];
                for (int k = 0; k < 6; k++) {
                    thermo_out->virial[k] = (double)tp[1 + k];
                }
            }
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // Large-N BM_NBODY_HETERO LJ Velocity-Verlet: runs hetero force eval
        // per step over shared unified buffers.
        id<MTLBuffer> cur_pos =
            [eng->dev newBufferWithLength:bytes
                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> cur_vel =
            [eng->dev newBufferWithLength:bytes
                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> cur_f =
            [eng->dev newBufferWithLength:bytes
                                  options:MTLResourceStorageModeShared];
        if (cur_pos == nil || cur_vel == nil || cur_f == nil) {
            return BM_ERR_METAL;
        }
        bm_nbody_vec4f *pp = (bm_nbody_vec4f *)cur_pos.contents;
        bm_nbody_vec4f *vp = (bm_nbody_vec4f *)cur_vel.contents;
        bm_nbody_vec4f *fp = (bm_nbody_vec4f *)cur_f.contents;
        memcpy(pp, pi.contents, bytes);
        memcpy(vp, vi.contents, bytes);
        if (fi != nil) {
            memcpy(fp, fi.contents, bytes);
        } else {
            double gns = 0.0;
            st = bm_gpu_nbody_lj_forces(eng, &desc->lj, (__bridge void *)cur_pos,
                                        (__bridge void *)cur_f, NULL,
                                        gpu_ns_out != NULL ? &gns : NULL);
            if (st != BM_OK) return st;
            if (gpu_ns_out != NULL) *gpu_ns_out += gns;
        }

        float dt = desc->dt, hdt = 0.5f * dt;
        for (uint32_t step = 0u; step < desc->n_steps; step++) {
            for (uint32_t i = 0u; i < desc->lj.n; i++) {
                float m = pp[i].w;
                float hm = hdt * (m > 0.0f ? (1.0f / m) : 0.0f);
                float vx = fmaf(hm, fp[i].x, vp[i].x);
                float vy = fmaf(hm, fp[i].y, vp[i].y);
                float vz = fmaf(hm, fp[i].z, vp[i].z);
                vp[i] = (bm_nbody_vec4f){vx, vy, vz, 0.0f};
                float px = fmaf(dt, vx, pp[i].x);
                float py = fmaf(dt, vy, pp[i].y);
                float pz = fmaf(dt, vz, pp[i].z);
                px -= desc->lj.lx * floorf(px / desc->lj.lx);
                py -= desc->lj.ly * floorf(py / desc->lj.ly);
                pz -= desc->lj.lz * floorf(pz / desc->lj.lz);
                if (px >= desc->lj.lx || px < 0.0f) px = 0.0f;
                if (py >= desc->lj.ly || py < 0.0f) py = 0.0f;
                if (pz >= desc->lj.lz || pz < 0.0f) pz = 0.0f;
                pp[i] = (bm_nbody_vec4f){px, py, pz, m};
            }
            double gns = 0.0;
            bm_nbody_lj_thermo *th =
                (step + 1u == desc->n_steps) ? thermo_out : NULL;
            st = bm_gpu_nbody_lj_forces(eng, &desc->lj, (__bridge void *)cur_pos,
                                        (__bridge void *)cur_f, th,
                                        gpu_ns_out != NULL ? &gns : NULL);
            if (st != BM_OK) return st;
            if (gpu_ns_out != NULL) *gpu_ns_out += gns;
            for (uint32_t i = 0u; i < desc->lj.n; i++) {
                float m = pp[i].w;
                float hm = hdt * (m > 0.0f ? (1.0f / m) : 0.0f);
                vp[i].x = fmaf(hm, fp[i].x, vp[i].x);
                vp[i].y = fmaf(hm, fp[i].y, vp[i].y);
                vp[i].z = fmaf(hm, fp[i].z, vp[i].z);
                vp[i].w = 0.0f;
            }
        }

        memcpy(po.contents, pp, bytes);
        memcpy(vo.contents, vp, bytes);
        if (fo != nil) {
            memcpy(fo.contents, fp, bytes);
        }
        return BM_OK;
    }
}

bm_status bm_gpu_nbody_kde(bm_gpu_nbody *eng, const bm_nbody_kde_desc *desc,
                           void *pos_mass_buf, void *rho_out_buf,
                           double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_nbody_kde_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }

    @autoreleasepool {
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)pos_mass_buf;
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)rho_out_buf;
        size_t in_b = (size_t)desc->n * sizeof(bm_nbody_vec4f);
        size_t out_b = (size_t)desc->n * sizeof(float);

        if (!check_range(pb, 0u, in_b, 16u) ||
            !check_range(rb, 0u, out_b, 4u) ||
            bufs_overlap(pb, 0u, in_b, rb, 0u, out_b)) {
            return BM_ERR_ARG;
        }

        int any_priv = is_private_buf(pb) || is_private_buf(rb);
        if ((eng->mode == BM_NBODY_CPU || eng->mode == BM_NBODY_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        bm_nbody_mode run_mode = eng->mode;
        if (run_mode == BM_NBODY_AUTO) {
            if (any_priv) {
                run_mode = BM_NBODY_GPU;
            } else if (desc->n < 2048u) {
                run_mode = BM_NBODY_CPU;
            } else {
                run_mode = BM_NBODY_GPU;
            }
        }

        if (run_mode == BM_NBODY_CPU) {
            return bm_cpu_nbody_kde(desc, (const bm_nbody_vec4f *)pb.contents,
                                    (float *)rb.contents, 0u);
        }

        if (run_mode == BM_NBODY_GPU) {
            pthread_mutex_lock(&eng->lock);
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            st = bm_gpu_nbody_kde_encode(eng, (__bridge void *)cb, desc,
                                         pos_mass_buf, 0u, rho_out_buf, 0u);
            if (st != BM_OK) {
                pthread_mutex_unlock(&eng->lock);
                return st;
            }
            st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        // BM_NBODY_HETERO KDE: strictly 128-byte cache-line disjoint split
        // (step = 32 floats = 128 B for direct; separate sorted_rho for cell).
        float inv_h = 1.0f / desc->h;
        float norm = (float)kde_norm_factor(desc->kernel, (double)desc->h);

        pthread_mutex_lock(&eng->lock);
        if (desc->lx == 0.0f) {
            uint64_t key = ((uint64_t)desc->n << 2) | (uint64_t)desc->kernel;
            uint32_t g_n =
                choose_split_aligned(eng, 2, key, desc->n, sizeof(float));
            if (g_n == 0u) {
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_nbody_kde(desc,
                                        (const bm_nbody_vec4f *)pb.contents,
                                        (float *)rb.contents, 0u);
            }
            uint32_t c_n = desc->n - g_n;
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (cb == nil || enc == nil) {
                pthread_mutex_unlock(&eng->lock);
                return BM_ERR_METAL;
            }
            gpu_kde_params kp = {
                .n = desc->n,
                .i_start = 0u,
                .i_end = g_n,
                .kernel_kind = (uint32_t)desc->kernel,
                .inv_h2 = inv_h * inv_h,
                .norm = norm,
            };
            id<MTLComputePipelineState> pso = lazy_cache_get(eng)->kde_direct_t64_r4;
            uint32_t ntg = (g_n + 255u) / 256u;
            [enc setComputePipelineState:pso];
            [enc setBuffer:pb offset:0u atIndex:0];
            [enc setBuffer:rb offset:0u atIndex:1];
            [enc setBytes:&kp length:sizeof kp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(clamp_tg(pso, 64u), 1u, 1u)];
            [enc endEncoding];

            int cal_wait = want_hetero_cal_wait(eng, 2, key, gpu_ns_out);
            uint64_t sig = 0u;
            if (!cal_wait) {
                sig = ++eng->signal;
                [cb encodeSignalEvent:eng->event value:sig];
            }
            uint64_t t_commit = bm_cpu_now_ns();
            [cb commit];
            uint64_t t_cpu0 = bm_cpu_now_ns();
            bm_status cst = bm_cpu_nbody_kde_direct_range(
                desc, (const bm_nbody_vec4f *)pb.contents, (float *)rb.contents,
                g_n, desc->n, 0u);
            uint64_t t_cpu1 = bm_cpu_now_ns();
            bm_status gst;
            if (cal_wait) {
                [cb waitUntilCompleted];
                gst = (cb.status == MTLCommandBufferStatusCompleted)
                          ? BM_OK
                          : BM_ERR_GPU;
            } else {
                gst = wait_event_spin(eng, cb, sig);
            }
            uint64_t t_wake = bm_cpu_now_ns();
            if (gst == BM_OK && cst == BM_OK) {
                record_hetero_timing(eng, 2, key, desc->n, g_n, c_n, cal_wait,
                                     cb, t_commit, t_cpu0, t_cpu1, t_wake,
                                     gpu_ns_out);
            }
            pthread_mutex_unlock(&eng->lock);
            return gst != BM_OK ? gst : cst;
        }

        // Periodic cell-list KDE HETERO
        float rc = (desc->kernel == BM_NBODY_KDE_EPANECHNIKOV)
                       ? desc->h
                       : (2.0f * desc->h);
        uint32_t nx = 1u, ny = 1u, nz = 1u;
        bm_nbody_lj_grid_dims(desc->lx, desc->ly, desc->lz, rc, desc->n, &nx,
                              &ny, &nz);
        uint32_t ncells = nx * ny * nz;

        size_t spos_b = align256(in_b);
        size_t srho_b = align256(out_b);
        size_t sorig_b = align256((size_t)desc->n * sizeof(uint32_t));
        size_t cstart_b = align256((size_t)(ncells + 1u) * sizeof(uint32_t));
        st = ensure_shared_buf_locked(eng, spos_b + srho_b + sorig_b + cstart_b);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        uint8_t *sbase = (uint8_t *)eng->shared_buf.contents;
        size_t off_spos = 0u;
        size_t off_srho = spos_b;
        size_t off_sorig = spos_b + srho_b;
        size_t off_cstart = spos_b + srho_b + sorig_b;
        bm_nbody_vec4f *spos = (bm_nbody_vec4f *)(sbase + off_spos);
        float *srho = (float *)(sbase + off_srho);
        uint32_t *sorig = (uint32_t *)(sbase + off_sorig);
        uint32_t *cstart = (uint32_t *)(sbase + off_cstart);

        st = bm_cpu_nbody_lj_build_cells((const bm_nbody_vec4f *)pb.contents,
                                         desc->n, desc->lx, desc->ly, desc->lz,
                                         nx, ny, nz, spos, sorig, cstart, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }

        uint64_t key = ((uint64_t)desc->n << 8) ^ ((uint64_t)ncells << 2) ^
                       (uint64_t)desc->kernel;
        uint32_t g_s =
            choose_split_aligned(eng, 3, key, desc->n, sizeof(float));
        if (g_s == 0u) {
            st = bm_cpu_nbody_kde_cell_sorted_range(
                desc, spos, sorig, cstart, nx, ny, nz, 0u, desc->n,
                (float *)rb.contents, 0, 0u);
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
        uint32_t c_s = desc->n - g_s;
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        gpu_kde_params kp = {
            .n = desc->n,
            .i_start = 0u,
            .i_end = g_s,
            .kernel_kind = (uint32_t)desc->kernel,
            .nx = nx,
            .ny = ny,
            .nz = nz,
            .ncells = ncells,
            .write_sorted = 1u,
            .lx = desc->lx,
            .ly = desc->ly,
            .lz = desc->lz,
            .hlx = 0.5f * desc->lx,
            .hly = 0.5f * desc->ly,
            .hlz = 0.5f * desc->lz,
            .inv_h2 = inv_h * inv_h,
            .norm = norm,
        };
        id<MTLComputePipelineState> pso = lazy_cache_get(eng)->kde_cell_eval;
        uint32_t tg = clamp_tg(pso, 256u);
        [enc setComputePipelineState:pso];
        [enc setBuffer:eng->shared_buf offset:off_spos atIndex:0];
        [enc setBuffer:eng->shared_buf offset:off_sorig atIndex:1];
        [enc setBuffer:eng->shared_buf offset:off_cstart atIndex:2];
        [enc setBuffer:eng->shared_buf offset:off_srho atIndex:3];
        [enc setBytes:&kp length:sizeof kp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((g_s + tg - 1u) / tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        [enc endEncoding];

        int cal_wait = want_hetero_cal_wait(eng, 3, key, gpu_ns_out);
        uint64_t sig = 0u;
        if (!cal_wait) {
            sig = ++eng->signal;
            [cb encodeSignalEvent:eng->event value:sig];
        }
        uint64_t t_commit = bm_cpu_now_ns();
        [cb commit];
        uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cst = bm_cpu_nbody_kde_cell_sorted_range(
            desc, spos, sorig, cstart, nx, ny, nz, g_s, desc->n,
            (float *)rb.contents, 0, 0u);
        uint64_t t_cpu1 = bm_cpu_now_ns();
        bm_status gst;
        if (cal_wait) {
            [cb waitUntilCompleted];
            gst = (cb.status == MTLCommandBufferStatusCompleted) ? BM_OK
                                                                 : BM_ERR_GPU;
        } else {
            gst = wait_event_spin(eng, cb, sig);
        }
        uint64_t t_wake = bm_cpu_now_ns();
        if (gst == BM_OK && cst == BM_OK) {
            bm_cpu_nbody_kde_scatter_rho(srho, sorig, (float *)rb.contents, g_s,
                                         0u);
            record_hetero_timing(eng, 3, key, desc->n, g_s, c_s, cal_wait, cb,
                                 t_commit, t_cpu0, t_cpu1, t_wake, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return gst != BM_OK ? gst : cst;
    }
}
