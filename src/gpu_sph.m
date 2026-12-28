// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/sph.h>
#include <baremetal/timing.h>

// Hidden CPU range-slice workers from src/cpu_sph.c for BM_SPH_HETERO.
__attribute__((visibility("hidden"))) bm_status bm_cpu_sph_density_pressure_range(
    const float *pos_mass, const uint32_t *cell_ranges, float *rho_out,
    float *pressure_out, const bm_sph_density_params *params, uint32_t p_start,
    uint32_t p_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_sph_normals_range(
    const float *pos_mass, const float *rho, const uint32_t *cell_ranges,
    float *normals_out, const bm_sph_forces_params *params, uint32_t p_start,
    uint32_t p_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_sph_forces_range(
    const float *pos_mass, const float *vel, const float *rho,
    const float *pressure, const float *normals_opt,
    const uint32_t *cell_ranges, float *acc_out,
    const bm_sph_forces_params *params, uint32_t p_start, uint32_t p_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_sph_neighbor_query_range(
    const float *pos_mass, const float *rho, const float *attr_in,
    const uint32_t *cell_ranges, float *attr_out, uint32_t *neighbor_count_out,
    const bm_sph_query_params *params, uint32_t p_start, uint32_t p_end);

#define SPH_PI 3.14159265358979323846264338327950288
#define SPH_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define SPH_HETERO_CAL_CALLS 4u
#define SPH_HETERO_RATE_WEIGHT 0.5
#define SPH_HETERO_SNAP_RATIO 1.15
#define SPH_HETERO_OH_CAP_NS 80000ull
#define SPH_HETERO_HYSTERESIS 0.02
#define SPH_HETERO_MIN_FRAC 0.08
#define SPH_HETERO_MAX_FRAC 0.96
// Per operation, in that operation's own work unit; there is no shared default.
// The GPU pays a 90-350 us submit and wait per call, and how much particle work
// that is worth differs by operation: build_grid is a Morton sort, which the CPU
// wins per particle by 5-10x while the cores are quiet, while the neighbour loops
// trade places near n = 8192 and the multi-substep integrators near 4096-16384.
// Every cut here also has to hold when the machine's cores are busy, which is
// where the quiet-load crossings stop being the answer: as load rises the CPU
// arms lose from n = 4096 up on density_pressure (1.24x), forces (1.25x) and
// dfsph_step (1.9x), so those three keep main's cut and none of their rows moves.
// Only build_grid and wcsph_step move.
#define SPH_AUTO_GRID_MIN_WORK 20000ull
#define SPH_AUTO_DENSITY_MIN_WORK 4096ull
#define SPH_AUTO_FORCES_MIN_WORK 4096ull
#define SPH_AUTO_WCSPH_MIN_WORK 16384ull
#define SPH_AUTO_DFSPH_MIN_WORK 4096ull
#define SPH_AUTO_QUERY_MIN_WORK 4096ull
// Main's one shared cut (271494f: `work < 4096 -> CPU`). It no longer chooses the
// route; it is where the thread hint turns on, because at or above it a call is a
// row this branch newly moved onto the CPU. Below it main already ran the CPU, so
// the caller's thread count and the old code path are kept.
//
// The hint is per operation, and only where one thread also produces the same
// bytes: build_grid (n = 16384: 139 us on one thread against 744 us pooled) and
// wcsph_step (711 against 1256) take it. Neighbor_query does not - at n = 1024,
// K = 4 its CPU output differs between one thread and the pool, so its rows keep
// the caller's thread count - and the three operations that no longer move keep
// it too.
#define SPH_AUTO_ONE_THREAD_WORK 4096ull
#define SPH_DEFAULT_GAMMA 7.0f
#define SPH_DEFAULT_OMEGA 0.5f
#define SPH_DEFAULT_ETA 1.0e-3f
#define SPH_DEFAULT_DENS_ITERS 20u
#define SPH_DEFAULT_DIV_ITERS 15u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_sph_mode m)
{
    return m >= BM_SPH_AUTO && m <= BM_SPH_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need,
                              size_t align)
{
    if (buf == nil || (off % align) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) return 0;
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static inline int bufs_partial_overlap(id<MTLBuffer> a, size_t a_off,
                                       size_t a_len, id<MTLBuffer> b,
                                       size_t b_off, size_t b_len)
{
    if (a == b && a_off == b_off && a_len == b_len) return 0;
    return bufs_overlap(a, a_off, a_len, b, b_off, b_len);
}

static bm_status check_m_x_n_overlaps(id<MTLBuffer> __strong *outs,
                                      const size_t *o_offs,
                                      const size_t *o_lens, int n_outs,
                                      id<MTLBuffer> __strong *ins,
                                      const size_t *i_offs,
                                      const size_t *i_lens, int n_ins)
{
    for (int i = 0; i < n_outs; i++) {
        if (outs[i] == nil || o_lens[i] == 0u) continue;
        for (int j = i + 1; j < n_outs; j++) {
            if (outs[j] == nil || o_lens[j] == 0u) continue;
            if (bufs_overlap(outs[i], o_offs[i], o_lens[i], outs[j], o_offs[j],
                             o_lens[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < n_ins; k++) {
            if (ins[k] == nil || i_lens[k] == 0u) continue;
            if (bufs_overlap(outs[i], o_offs[i], o_lens[i], ins[k], i_offs[k],
                             i_lens[k])) {
                return BM_ERR_ARG;
            }
        }
    }
    return BM_OK;
}

static inline int check_tg_fit(id<MTLComputePipelineState> pso, uint32_t tg)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= tg;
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

static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    uint64_t g = gcd_u64(stride_bytes & 127ull, 128ull);
    return g > 0ull ? (128ull / g) : 128ull;
}

static inline uint64_t mix64(uint64_t h, uint64_t v)
{
    h ^= v * 0x9E3779B97F4A7C15ull;
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
    return h ^ (h >> 31);
}

static inline uint64_t shape_key_sph(const uint64_t *vals, int count)
{
    uint64_t h = 0xD6E8FEB86659FD93ull;
    for (int i = 0; i < count; i++) h = mix64(h, vals[i]);
    return h == 0ull ? 1ull : h;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline uint64_t f64_to_u64_nearest(double v)
{
    if (!isfinite(v) || v <= 0.0) return 0ull;
    return (uint64_t)(v + 0.5);
}

static inline float kernel_w_sigma(float h, bm_sph_kernel k)
{
    double h3 = (double)h * (double)h * (double)h;
    if (k == BM_SPH_KERNEL_CUBIC_SPLINE) return (float)(8.0 / (SPH_PI * h3));
    return (float)(21.0 / (2.0 * SPH_PI * h3));
}

static inline float kernel_grad_sigma(float h, bm_sph_kernel k)
{
    double h2 = (double)h * (double)h;
    double h5 = h2 * h2 * (double)h;
    if (k == BM_SPH_KERNEL_CUBIC_SPLINE) return (float)(48.0 / (SPH_PI * h5));
    return (float)(-210.0 / (SPH_PI * h5));
}

static inline float akinci_coh_sigma(float h)
{
    double h3 = (double)h * (double)h * (double)h;
    return (float)(32.0 / (SPH_PI * h3));
}

static inline uint32_t grid_radix_passes(uint32_t nx, uint32_t ny, uint32_t nz)
{
    uint32_t mx = nx;
    if (ny > mx) mx = ny;
    if (nz > mx) mx = nz;
    if (mx <= 1u) return 1u;
    uint32_t v = mx - 1u;
    uint32_t bits = 0u;
    while (v > 0u) {
        bits++;
        v >>= 1u;
    }
    uint32_t passes = (bits * 3u + 7u) / 8u;
    return passes < 1u ? 1u : passes;
}

static inline float eff_cell_size(const bm_sph_grid_desc *g, float h)
{
    return (g->cell_size == 0.0f && h > 0.0f) ? h : g->cell_size;
}

static void extract_plane_params(const bm_sph_bounds *b, uint32_t *has_plane,
                                 float *pnx, float *pny, float *pnz, float *pd)
{
    float pn2 = b->plane_nx * b->plane_nx + b->plane_ny * b->plane_ny +
                b->plane_nz * b->plane_nz;
    if (pn2 > 0.0f) {
        float inv_pn = 1.0f / sqrtf(pn2);
        *has_plane = 1u;
        *pnx = b->plane_nx * inv_pn;
        *pny = b->plane_ny * inv_pn;
        *pnz = b->plane_nz * inv_pn;
        *pd = b->plane_d * inv_pn;
    } else {
        *has_plane = 0u;
        *pnx = *pny = *pnz = *pd = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Host / MSL Layout-Matched Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_sph_hash_p {
    uint32_t n;
    uint32_t nx, ny, nz;
    uint32_t has_vel;
    uint32_t align_mask; // bit0: pos_in 16B, bit1: vel_in 16B
    float ox, oy, oz, inv_cs;
    float pad0, pad1;
} gpu_sph_hash_p;

typedef struct gpu_sph_radix_p {
    uint32_t n;
    uint32_t shift;
    uint32_t num_tiles;
    uint32_t tiles_per_chunk;
    uint32_t num_chunks;
    uint32_t first_pass; // 1 => generate val = idx when has_orig_in == 0
    uint32_t has_orig_in;
    uint32_t pad0;
} gpu_sph_radix_p;

typedef struct gpu_sph_reorder_p {
    uint32_t n;
    uint32_t nx, ny;
    uint32_t has_vel;
    uint32_t has_orig_in;
    uint32_t has_orig_out;
    uint32_t align_mask; // bit0:pin bit1:vin bit2:pout bit3:vout
    uint32_t pad0;
} gpu_sph_reorder_p;

typedef struct gpu_sph_density_p {
    uint32_t n;
    uint32_t p_start;
    uint32_t p_count;
    uint32_t nx, ny, nz;
    uint32_t kernel;
    uint32_t has_pres;
    uint32_t allow_neg;
    uint32_t align_mask; // bit0: pos 16B
    float ox, oy, oz, inv_cs;
    float h2, inv_h, sigma3;
    float inv_rho0, B, gamma;
} gpu_sph_density_p;

typedef struct gpu_sph_normals_p {
    uint32_t n;
    uint32_t p_start;
    uint32_t p_count;
    uint32_t nx, ny, nz;
    uint32_t kernel;
    uint32_t align_mask; // bit0: pos 16B, bit1: nrm_out 16B
    float ox, oy, oz, inv_cs;
    float h, h2, inv_h, grad_sigma;
} gpu_sph_normals_p;

typedef struct gpu_sph_forces_p {
    uint32_t n;
    uint32_t p_start;
    uint32_t p_count;
    uint32_t nx, ny, nz;
    uint32_t kernel;
    uint32_t do_pres;
    uint32_t do_st;
    uint32_t align_mask; // bit0:pos bit1:vel bit2:nrm bit3:acc
    float ox, oy, oz, inv_cs;
    float h, h2, inv_h, grad_sigma, coh_sigma, eps_v;
    float two_rho0, visc, alpha_ch, st_g;
    float gx, gy, gz, pad0;
} gpu_sph_forces_p;

typedef struct gpu_sph_integrate_p {
    uint32_t n;
    uint32_t has_acc;
    uint32_t has_plane;
    uint32_t align_mask;
    float dt;
    float min_x, min_y, min_z;
    float max_x, max_y, max_z;
    float restitution, wall_friction;
    float sx, sy, sz, sr;
    float pnx, pny, pnz, pd;
    float pad0, pad1, pad2;
} gpu_sph_integrate_p;

typedef struct gpu_sph_scatter_p {
    uint32_t n;
    uint32_t keep_sorted;
    uint32_t has_rho;
    uint32_t has_orig_out;
    uint32_t align_mask; // bit0:ps bit1:vs bit2:po bit3:vo
    uint32_t pad0, pad1, pad2;
} gpu_sph_scatter_p;

typedef struct gpu_sph_da_p {
    uint32_t n;
    uint32_t nx, ny, nz;
    uint32_t kernel;
    uint32_t pad0;
    float ox, oy, oz, inv_cs;
    float h2, inv_h, sigma3, grad_sigma, eps_alpha, pad1;
} gpu_sph_da_p;

typedef struct gpu_sph_dfsph_k_p {
    uint32_t n;
    uint32_t nx, ny, nz;
    uint32_t kernel;
    uint32_t is_div_mode;
    uint32_t write_k;
    uint32_t num_tgs;
    float ox, oy, oz, inv_cs;
    float h2, inv_h, grad_sigma;
    float dt, inv_dt, inv_dt2, rho0, inv_rho0, omega;
} gpu_sph_dfsph_k_p;

typedef struct gpu_sph_dfsph_stop_p {
    uint32_t num_tgs;
    uint32_t is_div_mode;
    uint32_t fixed_iters;
    uint32_t pad0;
    float eta;
    float pad1, pad2, pad3;
} gpu_sph_dfsph_stop_p;

typedef struct gpu_sph_dfsph_apply_p {
    uint32_t n;
    uint32_t nx, ny, nz;
    uint32_t kernel;
    uint32_t is_div_mode;
    float ox, oy, oz, inv_cs;
    float h2, inv_h, grad_sigma, dt;
    float pad0, pad1;
} gpu_sph_dfsph_apply_p;

typedef struct gpu_sph_query_p {
    uint32_t n;
    uint32_t k;
    uint32_t p_start;
    uint32_t p_count;
    uint32_t nx, ny, nz;
    uint32_t kernel;
    uint32_t mode;
    uint32_t has_ncnt;
    uint32_t align_mask; // bit0: pos 16B
    float ox, oy, oz, inv_cs;
    float h2, inv_h, sigma3, xsph_eps;
    float pad0;
} gpu_sph_query_p;

typedef struct gpu_sph_sum_p {
    uint32_t count;
    uint32_t is_dfsph;
    uint32_t pad0;
    uint32_t pad1;
} gpu_sph_sum_p;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal Shading Language Source (Part 1: Common & Radix Grid)
// ---------------------------------------------------------------------------

static NSString *sph_metal_source_part1(void)
{
    return @
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct HashP {\n"
        "    uint n; uint nx; uint ny; uint nz; uint has_vel; uint align_mask;\n"
        "    float ox; float oy; float oz; float inv_cs; float pad0; float pad1;\n"
        "};\n"
        "struct RadixP {\n"
        "    uint n; uint shift; uint num_tiles; uint tiles_per_chunk;\n"
        "    uint num_chunks; uint first_pass; uint has_orig_in; uint pad0;\n"
        "};\n"
        "struct ReorderP {\n"
        "    uint n; uint nx; uint ny; uint has_vel; uint has_orig_in;\n"
        "    uint has_orig_out; uint align_mask; uint pad0;\n"
        "};\n"
        "struct DensityP {\n"
        "    uint n; uint p_start; uint p_count; uint nx; uint ny; uint nz;\n"
        "    uint kernel_id; uint has_pres; uint allow_neg; uint align_mask;\n"
        "    float ox; float oy; float oz; float inv_cs;\n"
        "    float h2; float inv_h; float sigma3; float inv_rho0; float B; float gamma;\n"
        "};\n"
        "struct NormalsP {\n"
        "    uint n; uint p_start; uint p_count; uint nx; uint ny; uint nz;\n"
        "    uint kernel_id; uint align_mask;\n"
        "    float ox; float oy; float oz; float inv_cs;\n"
        "    float h; float h2; float inv_h; float grad_sigma;\n"
        "};\n"
        "struct ForcesP {\n"
        "    uint n; uint p_start; uint p_count; uint nx; uint ny; uint nz;\n"
        "    uint kernel_id; uint do_pres; uint do_st; uint align_mask;\n"
        "    float ox; float oy; float oz; float inv_cs;\n"
        "    float h; float h2; float inv_h; float grad_sigma; float coh_sigma; float eps_v;\n"
        "    float two_rho0; float visc; float alpha_ch; float st_g;\n"
        "    float gx; float gy; float gz; float pad0;\n"
        "};\n"
        "struct IntegrateP {\n"
        "    uint n; uint has_acc; uint has_plane; uint align_mask;\n"
        "    float dt; float min_x; float min_y; float min_z;\n"
        "    float max_x; float max_y; float max_z;\n"
        "    float restitution; float wall_friction;\n"
        "    float sx; float sy; float sz; float sr;\n"
        "    float pnx; float pny; float pnz; float pd;\n"
        "    float pad0; float pad1; float pad2;\n"
        "};\n"
        "struct ScatterP {\n"
        "    uint n; uint keep_sorted; uint has_rho; uint has_orig_out;\n"
        "    uint align_mask; uint pad0; uint pad1; uint pad2;\n"
        "};\n"
        "struct DaP {\n"
        "    uint n; uint nx; uint ny; uint nz; uint kernel_id; uint pad0;\n"
        "    float ox; float oy; float oz; float inv_cs;\n"
        "    float h2; float inv_h; float sigma3; float grad_sigma; float eps_alpha; float pad1;\n"
        "};\n"
        "struct DfsphKP {\n"
        "    uint n; uint nx; uint ny; uint nz; uint kernel_id;\n"
        "    uint is_div_mode; uint write_k; uint num_tgs;\n"
        "    float ox; float oy; float oz; float inv_cs;\n"
        "    float h2; float inv_h; float grad_sigma;\n"
        "    float dt; float inv_dt; float inv_dt2; float rho0; float inv_rho0; float omega;\n"
        "};\n"
        "struct DfsphStopP {\n"
        "    uint num_tgs; uint is_div_mode; uint fixed_iters; uint pad0;\n"
        "    float eta; float pad1; float pad2; float pad3;\n"
        "};\n"
        "struct DfsphApplyP {\n"
        "    uint n; uint nx; uint ny; uint nz; uint kernel_id; uint is_div_mode;\n"
        "    float ox; float oy; float oz; float inv_cs;\n"
        "    float h2; float inv_h; float grad_sigma; float dt; float pad0; float pad1;\n"
        "};\n"
        "struct QueryP {\n"
        "    uint n; uint k; uint p_start; uint p_count;\n"
        "    uint nx; uint ny; uint nz; uint kernel_id;\n"
        "    uint mode; uint has_ncnt; uint align_mask;\n"
        "    float ox; float oy; float oz; float inv_cs;\n"
        "    float h2; float inv_h; float sigma3; float xsph_eps; float pad0;\n"
        "};\n"
        "struct SumP {\n"
        "    uint count; uint is_dfsph; uint pad0; uint pad1;\n"
        "};\n"
        "struct DfsphState {\n"
        "    uint dens_iters; uint div_iters;\n"
        "    uint dens_stopped; uint div_stopped;\n"
        "    float dens_err; float div_err;\n"
        "    uint total_dens_iters; uint total_div_iters;\n"
        "    uint all_dens_conv; uint all_div_conv;\n"
        "    float last_dens_err; float last_div_err;\n"
        "};\n"
        "struct IndArgs {\n"
        "    uint x; uint y; uint z; uint pad;\n"
        "};\n"
        "\n"
        "static inline float2 df_two_sum(float2 a, float2 b) {\n"
        "    float s = a.x + b.x;\n"
        "    float v = s - a.x;\n"
        "    float e = (a.x - (s - v)) + (b.x - v) + a.y + b.y;\n"
        "    float hi = s + e;\n"
        "    return float2(hi, e - (hi - s));\n"
        "}\n"
        "static inline float2 df_from_u32(uint v) {\n"
        "    return df_two_sum(float2(float(v & 0xffff0000u), 0.0f),\n"
        "                      float2(float(v & 0x0000ffffu), 0.0f));\n"
        "}\n"
        "static inline void record_err(device atomic_uint *err_buf, uint code) {\n"
        "    uint cur = atomic_load_explicit(err_buf, memory_order_relaxed);\n"
        "    while (cur != 1u && (code == 1u || cur == 0u)) {\n"
        "        uint nxt = (code == 1u || cur == 1u) ? 1u : code;\n"
        "        if (nxt == cur) break;\n"
        "        if (atomic_compare_exchange_weak_explicit(err_buf, &cur, nxt,\n"
        "                memory_order_relaxed, memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "static inline float4 ld_f4(device const float *buf, ulong idx, bool al16) {\n"
        "    if (al16) return ((device const float4 *)buf)[idx];\n"
        "    ulong o = idx << 2ul;\n"
        "    return float4(buf[o], buf[o + 1ul], buf[o + 2ul], buf[o + 3ul]);\n"
        "}\n"
        "static inline void st_f4(device float *buf, ulong idx, float4 v, bool al16) {\n"
        "    if (al16) { ((device float4 *)buf)[idx] = v; return; }\n"
        "    ulong o = idx << 2ul;\n"
        "    buf[o] = v.x; buf[o + 1ul] = v.y; buf[o + 2ul] = v.z; buf[o + 3ul] = v.w;\n"
        "}\n"
        "static inline uint split_by_3(uint x) {\n"
        "    x &= 0x3FFu;\n"
        "    x = (x | (x << 16u)) & 0x030000FFu;\n"
        "    x = (x | (x <<  8u)) & 0x0300F00Fu;\n"
        "    x = (x | (x <<  4u)) & 0x030C30C3u;\n"
        "    x = (x | (x <<  2u)) & 0x09249249u;\n"
        "    return x;\n"
        "}\n"
        "static inline uint compact_by_3(uint x) {\n"
        "    x &= 0x09249249u;\n"
        "    x = (x | (x >>  2u)) & 0x030C30C3u;\n"
        "    x = (x | (x >>  4u)) & 0x0300F00Fu;\n"
        "    x = (x | (x >>  8u)) & 0x030000FFu;\n"
        "    x = (x | (x >> 16u)) & 0x000003FFu;\n"
        "    return x;\n"
        "}\n"
        "static inline uint3 cell_coords(float3 p, float3 org, float inv_cs, uint3 dims) {\n"
        "    float3 f = floor((p - org) * inv_cs);\n"
        "    uint cx = uint(clamp(f.x, 0.0f, float(dims.x - 1u)));\n"
        "    uint cy = uint(clamp(f.y, 0.0f, float(dims.y - 1u)));\n"
        "    uint cz = uint(clamp(f.z, 0.0f, float(dims.z - 1u)));\n"
        "    return uint3(cx, cy, cz);\n"
        "}\n"
        "static inline float eval_w_unscaled(float q, uint kid) {\n"
        "    if (kid == 0u) {\n"
        "        float omq = 1.0f - q;\n"
        "        float omq2 = omq * omq;\n"
        "        return (omq2 * omq2) * fma(4.0f, q, 1.0f);\n"
        "    }\n"
        "    if (q <= 0.5f) return fma(6.0f * q * q, q - 1.0f, 1.0f);\n"
        "    float omq = 1.0f - q;\n"
        "    return 2.0f * omq * omq * omq;\n"
        "}\n"
        "static inline float eval_dw_over_r(float q, float gs, uint kid) {\n"
        "    if (kid == 0u) {\n"
        "        float omq = 1.0f - q;\n"
        "        return gs * (omq * omq * omq);\n"
        "    }\n"
        "    if (q <= 0.5f) return gs * fma(3.0f, q, -2.0f);\n"
        "    float omq = 1.0f - q;\n"
        "    return -gs * ((omq * omq) / q);\n"
        "}\n"
        "static inline float eval_akinci_c(float q, float coh_s) {\n"
        "    float omq = 1.0f - q;\n"
        "    float t = (omq * omq * omq) * (q * q * q);\n"
        "    if (q <= 0.5f) return coh_s * fma(2.0f, t, -1.0f / 64.0f);\n"
        "    return coh_s * t;\n"
        "}\n"
        "\n"
        "kernel void sph_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                         constant uint &count [[buffer(1)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < count) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void sph_finalize_summary(\n"
        "    device const uint *err_buf [[buffer(0)]],\n"
        "    device const DfsphState *dst [[buffer(1)]],\n"
        "    device float *sum_out [[buffer(2)]],\n"
        "    device uint *cnt_out [[buffer(3)]],\n"
        "    constant SumP &P [[buffer(4)]]) {\n"
        "    uint ec = err_buf[0];\n"
        "    float2 df = df_from_u32(P.count);\n"
        "    sum_out[0] = df.x + df.y;\n"
        "    if (P.is_dfsph != 0u) {\n"
        "        sum_out[1] = dst->last_dens_err;\n"
        "        sum_out[2] = dst->last_div_err;\n"
        "        cnt_out[0] = dst->total_dens_iters;\n"
        "        cnt_out[1] = dst->total_div_iters;\n"
        "        cnt_out[2] = dst->all_dens_conv;\n"
        "        cnt_out[3] = dst->all_div_conv;\n"
        "    } else {\n"
        "        sum_out[1] = 0.0f;\n"
        "        sum_out[2] = 0.0f;\n"
        "        cnt_out[0] = P.count;\n"
        "        cnt_out[1] = 0u;\n"
        "        cnt_out[2] = 0u;\n"
        "        cnt_out[3] = 0u;\n"
        "    }\n"
        "    sum_out[3] = (ec == 1u) ? 1.0f : ((ec == 2u) ? 2.0f : 0.0f);\n"
        "}\n"
        "\n"
        "kernel void sph_hash_morton_f32(\n"
        "    device const float *pos_in [[buffer(0)]],\n"
        "    device const float *vel_in [[buffer(1)]],\n"
        "    device uint *keys_out [[buffer(2)]],\n"
        "    device atomic_uint *err_buf [[buffer(3)]],\n"
        "    constant HashP &P [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n) return;\n"
        "    float4 pm = ld_f4(pos_in, gid, (P.align_mask & 1u) != 0u);\n"
        "    bool nf = !isfinite(pm.x) || !isfinite(pm.y) || !isfinite(pm.z) || !isfinite(pm.w);\n"
        "    if (P.has_vel != 0u) {\n"
        "        float4 v = ld_f4(vel_in, gid, (P.align_mask & 2u) != 0u);\n"
        "        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z)) nf = true;\n"
        "    }\n"
        "    if (nf) {\n"
        "        record_err(err_buf, 1u);\n"
        "        keys_out[gid] = 0u;\n"
        "        return;\n"
        "    }\n"
        "    if (!(pm.w > 0.0f)) record_err(err_buf, 2u);\n"
        "    uint3 cc = cell_coords(pm.xyz, float3(P.ox, P.oy, P.oz), P.inv_cs,\n"
        "                           uint3(P.nx, P.ny, P.nz));\n"
        "    keys_out[gid] = split_by_3(cc.x) | (split_by_3(cc.y) << 1u) |\n"
        "                    (split_by_3(cc.z) << 2u);\n"
        "}\n"
        "\n"
        "kernel void sph_radix_hist_4k(\n"
        "    device const uint *in_keys [[buffer(0)]],\n"
        "    device uint *th [[buffer(1)]],\n"
        "    constant RadixP &P [[buffer(2)]],\n"
        "    uint tid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup atomic_uint hist[512];\n"
        "    atomic_store_explicit(&hist[lid], 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&hist[256u + lid], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint bank = (lid & 1u) * 256u;\n"
        "    uint base = tid * 4096u;\n"
        "    uint end = min(base + 4096u, P.n);\n"
        "    if (end - base == 4096u) {\n"
        "        device const uint4 *in4 = (device const uint4 *)(in_keys + base);\n"
        "        for (uint v = 0u; v < 4u; v++) {\n"
        "            uint4 k = in4[v * 256u + lid];\n"
        "            atomic_fetch_add_explicit(&hist[bank + ((k.x >> P.shift) & 0xFFu)], 1u, memory_order_relaxed);\n"
        "            atomic_fetch_add_explicit(&hist[bank + ((k.y >> P.shift) & 0xFFu)], 1u, memory_order_relaxed);\n"
        "            atomic_fetch_add_explicit(&hist[bank + ((k.z >> P.shift) & 0xFFu)], 1u, memory_order_relaxed);\n"
        "            atomic_fetch_add_explicit(&hist[bank + ((k.w >> P.shift) & 0xFFu)], 1u, memory_order_relaxed);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint i = base + lid; i < end; i += 256u) {\n"
        "            uint k = in_keys[i];\n"
        "            atomic_fetch_add_explicit(&hist[bank + ((k >> P.shift) & 0xFFu)], 1u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint c = atomic_load_explicit(&hist[lid], memory_order_relaxed) +\n"
        "             atomic_load_explicit(&hist[256u + lid], memory_order_relaxed);\n"
        "    th[tid * 256u + lid] = c;\n"
        "}\n"
        "\n"
        "kernel void sph_radix_scan_chunks(\n"
        "    device uint *th [[buffer(0)]],\n"
        "    device uint *cs [[buffer(1)]],\n"
        "    constant RadixP &P [[buffer(2)]],\n"
        "    uint ch [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint t0 = ch * P.tiles_per_chunk;\n"
        "    uint t1 = min(t0 + P.tiles_per_chunk, P.num_tiles);\n"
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
        "kernel void sph_radix_scan_global(\n"
        "    device uint *cs [[buffer(0)]],\n"
        "    constant RadixP &P [[buffer(1)]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    uint sum = 0u;\n"
        "    for (uint ch = 0u; ch < P.num_chunks; ch++) {\n"
        "        uint idx = ch * 256u + lid;\n"
        "        uint c = cs[idx];\n"
        "        cs[idx] = sum;\n"
        "        sum += c;\n"
        "    }\n"
        "    uint sg = lid >> 5u, sgl = lid & 31u;\n"
        "    uint sg_pre = simd_prefix_exclusive_sum(sum);\n"
        "    threadgroup uint st[8];\n"
        "    if (sgl == 31u) st[sg] = sg_pre + sum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        uint x = (sgl < 8u) ? st[sgl] : 0u;\n"
        "        uint xp = simd_prefix_exclusive_sum(x);\n"
        "        if (sgl < 8u) st[sgl] = xp;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint doff = st[sg] + sg_pre;\n"
        "    for (uint ch = 0u; ch < P.num_chunks; ch++) {\n"
        "        cs[ch * 256u + lid] += doff;\n"
        "    }\n"
        "}\n"
        "\n"
        "#define SPH_BALLOT_STEP(SRC, GIDX, KV_OUT, RV_OUT, SGH, SHIFT) do { \\\n"
        "    bool valid = ((GIDX) < P.n); \\\n"
        "    uint kv = valid ? (SRC)[(GIDX)] : 0u; \\\n"
        "    KV_OUT = kv; \\\n"
        "    uint dig = (kv >> (SHIFT)) & 0xFFu; \\\n"
        "    uint eq = uint((simd_vote::vote_t)simd_ballot(valid)); \\\n"
        "    for (uint b = 0u; b < 8u; b++) { \\\n"
        "        uint bit = (dig >> b) & 1u; \\\n"
        "        uint bal = uint((simd_vote::vote_t)simd_ballot(bit != 0u)); \\\n"
        "        eq &= (bit ? bal : ~bal); \\\n"
        "    } \\\n"
        "    uint pre = popcount(eq & lt_mask); \\\n"
        "    ushort bc = valid ? (SGH)[sg * 256u + dig] : 0; \\\n"
        "    RV_OUT = bc + (ushort)pre; \\\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "    if (valid && pre == 0u) (SGH)[sg * 256u + dig] = bc + (ushort)popcount(eq); \\\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
        "} while (0)\n"
        "\n"
        "kernel void sph_radix_scatter_4k_kv(\n"
        "    device const uint *in_keys [[buffer(0)]],\n"
        "    device uint *out_keys [[buffer(1)]],\n"
        "    device const uint *in_vals [[buffer(2)]],\n"
        "    device uint *out_vals [[buffer(3)]],\n"
        "    device const uint *th [[buffer(4)]],\n"
        "    device const uint *cs [[buffer(5)]],\n"
        "    constant RadixP &P [[buffer(6)]],\n"
        "    uint tid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup ushort sg_hist[16u * 256u];\n"
        "    threadgroup ushort bin_off[256u];\n"
        "    threadgroup uint base_off[256u];\n"
        "    threadgroup uint smem_buf[4096u];\n"
        "    threadgroup uchar smem_d[4096u];\n"
        "    threadgroup uint st[8];\n"
        "    for (uint i = 0u; i < 8u; i++) sg_hist[i * 512u + lid] = 0;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint sg = lid >> 5u, sgl = lid & 31u;\n"
        "    uint lt_mask = (1u << sgl) - 1u;\n"
        "    uint tile_base = tid * 4096u;\n"
        "    uint sg_base = tile_base + sg * 256u;\n"
        "    uint k0, k1, k2, k3, k4, k5, k6, k7;\n"
        "    ushort r0, r1, r2, r3, r4, r5, r6, r7;\n"
        "    SPH_BALLOT_STEP(in_keys, sg_base + 0u*32u + sgl, k0, r0, sg_hist, P.shift);\n"
        "    SPH_BALLOT_STEP(in_keys, sg_base + 1u*32u + sgl, k1, r1, sg_hist, P.shift);\n"
        "    SPH_BALLOT_STEP(in_keys, sg_base + 2u*32u + sgl, k2, r2, sg_hist, P.shift);\n"
        "    SPH_BALLOT_STEP(in_keys, sg_base + 3u*32u + sgl, k3, r3, sg_hist, P.shift);\n"
        "    SPH_BALLOT_STEP(in_keys, sg_base + 4u*32u + sgl, k4, r4, sg_hist, P.shift);\n"
        "    SPH_BALLOT_STEP(in_keys, sg_base + 5u*32u + sgl, k5, r5, sg_hist, P.shift);\n"
        "    SPH_BALLOT_STEP(in_keys, sg_base + 6u*32u + sgl, k6, r6, sg_hist, P.shift);\n"
        "    SPH_BALLOT_STEP(in_keys, sg_base + 7u*32u + sgl, k7, r7, sg_hist, P.shift);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid < 256u) {\n"
        "        ushort run = 0;\n"
        "        for (uint s = 0u; s < 16u; s++) {\n"
        "            ushort c = sg_hist[s * 256u + lid];\n"
        "            sg_hist[s * 256u + lid] = run;\n"
        "            run += c;\n"
        "        }\n"
        "        uint sp = simd_prefix_exclusive_sum((uint)run);\n"
        "        if (sgl == 31u) st[sg] = sp + (uint)run;\n"
        "        bin_off[lid] = (ushort)sp;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        uint x = (sgl < 8u) ? st[sgl] : 0u;\n"
        "        uint xp = simd_prefix_exclusive_sum(x);\n"
        "        if (sgl < 8u) st[sgl] = xp;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid < 256u) {\n"
        "        uint bo = st[sg] + (uint)bin_off[lid];\n"
        "        bin_off[lid] = (ushort)bo;\n"
        "        uint ch = tid / P.tiles_per_chunk;\n"
        "        base_off[lid] = cs[ch * 256u + lid] + th[tid * 256u + lid] - bo;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "#define SPH_PUT_KD(E, KV, RV) do { \\\n"
        "    if (sg_base + (E)*32u + sgl < P.n) { \\\n"
        "        uint d = ((KV) >> P.shift) & 0xFFu; \\\n"
        "        ushort lp = (ushort)((uint)bin_off[d] + (uint)sg_hist[sg*256u + d] + (uint)(RV)); \\\n"
        "        RV = lp; smem_buf[lp] = (KV); smem_d[lp] = (uchar)d; \\\n"
        "    } \\\n"
        "} while (0)\n"
        "    SPH_PUT_KD(0u, k0, r0); SPH_PUT_KD(1u, k1, r1);\n"
        "    SPH_PUT_KD(2u, k2, r2); SPH_PUT_KD(3u, k3, r3);\n"
        "    SPH_PUT_KD(4u, k4, r4); SPH_PUT_KD(5u, k5, r5);\n"
        "    SPH_PUT_KD(6u, k6, r6); SPH_PUT_KD(7u, k7, r7);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint valid_n = min(4096u, P.n - tile_base);\n"
        "    for (uint e = 0u; e < 8u; e++) {\n"
        "        uint idx = e * 512u + lid;\n"
        "        if (idx < valid_n) {\n"
        "            uint kv = smem_buf[idx];\n"
        "            uint dig = smem_d[idx];\n"
        "            out_keys[base_off[dig] + idx] = kv;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "#define SPH_PUT_V(E, RV) do { \\\n"
        "    uint gi = sg_base + (E)*32u + sgl; \\\n"
        "    if (gi < P.n) { \\\n"
        "        uint v = (P.first_pass != 0u) ? gi : in_vals[gi]; \\\n"
        "        smem_buf[(uint)(RV)] = v; \\\n"
        "    } \\\n"
        "} while (0)\n"
        "    SPH_PUT_V(0u, r0); SPH_PUT_V(1u, r1); SPH_PUT_V(2u, r2); SPH_PUT_V(3u, r3);\n"
        "    SPH_PUT_V(4u, r4); SPH_PUT_V(5u, r5); SPH_PUT_V(6u, r6); SPH_PUT_V(7u, r7);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint e = 0u; e < 8u; e++) {\n"
        "        uint idx = e * 512u + lid;\n"
        "        if (idx < valid_n) {\n"
        "            uint dig = smem_d[idx];\n"
        "            out_vals[base_off[dig] + idx] = smem_buf[idx];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sph_reorder_cells_f32(\n"
        "    device const uint *keys [[buffer(0)]],\n"
        "    device const uint *vals [[buffer(1)]],\n"
        "    device const float *pos_in [[buffer(2)]],\n"
        "    device const float *vel_in [[buffer(3)]],\n"
        "    device const uint *orig_in [[buffer(4)]],\n"
        "    device float *pos_out [[buffer(5)]],\n"
        "    device float *vel_out [[buffer(6)]],\n"
        "    device uint *orig_out [[buffer(7)]],\n"
        "    device uint *cell_ranges [[buffer(8)]],\n"
        "    constant ReorderP &P [[buffer(9)]],\n"
        "    uint s [[thread_position_in_grid]]) {\n"
        "    if (s >= P.n) return;\n"
        "    uint idx = vals[s];\n"
        "    float4 pm = ld_f4(pos_in, idx, (P.align_mask & 1u) != 0u);\n"
        "    st_f4(pos_out, s, pm, (P.align_mask & 4u) != 0u);\n"
        "    if (P.has_vel != 0u) {\n"
        "        float4 v = ld_f4(vel_in, idx, (P.align_mask & 2u) != 0u);\n"
        "        st_f4(vel_out, s, float4(v.xyz, 0.0f), (P.align_mask & 8u) != 0u);\n"
        "    }\n"
        "    if (P.has_orig_out != 0u) {\n"
        "        orig_out[s] = (P.has_orig_in != 0u) ? orig_in[idx] : idx;\n"
        "    }\n"
        "    uint k = keys[s];\n"
        "    if (s == 0u || keys[s - 1u] != k) {\n"
        "        uint cx = compact_by_3(k);\n"
        "        uint cy = compact_by_3(k >> 1u);\n"
        "        uint cz = compact_by_3(k >> 2u);\n"
        "        uint cid = (cz * P.ny + cy) * P.nx + cx;\n"
        "        cell_ranges[2ul * cid] = s;\n"
        "    }\n"
        "    if (s + 1u == P.n || keys[s + 1u] != k) {\n"
        "        uint cx = compact_by_3(k);\n"
        "        uint cy = compact_by_3(k >> 1u);\n"
        "        uint cz = compact_by_3(k >> 2u);\n"
        "        uint cid = (cz * P.ny + cy) * P.nx + cx;\n"
        "        cell_ranges[2ul * cid + 1ul] = s + 1u;\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal Shading Language Source (Part 2: Physics & Solvers)
// ---------------------------------------------------------------------------

static NSString *sph_metal_source_part2(void)
{
    return @
        "kernel void sph_check_cells_u32(\n"
        "    device const uint *cr [[buffer(0)]],\n"
        "    device atomic_uint *err_buf [[buffer(1)]],\n"
        "    constant uint2 &info [[buffer(2)]], // x=ncells, y=n\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= info.x) return;\n"
        "    uint s = cr[2ul * gid];\n"
        "    uint e = cr[2ul * gid + 1ul];\n"
        "    if (s > e || e > info.y) record_err(err_buf, 2u);\n"
        "}\n"
        "\n"
        "kernel void sph_density_f32(\n"
        "    device const float *pos_mass [[buffer(0)]],\n"
        "    device const uint *cr [[buffer(1)]],\n"
        "    device float *rho_out [[buffer(2)]],\n"
        "    device float *pres_out [[buffer(3)]],\n"
        "    device atomic_uint *err_buf [[buffer(4)]],\n"
        "    constant DensityP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.p_count) return;\n"
        "    uint i = P.p_start + gid;\n"
        "    bool al_pos = (P.align_mask & 1u) != 0u;\n"
        "    float4 pi = ld_f4(pos_mass, i, al_pos);\n"
        "    if (!isfinite(pi.x) || !isfinite(pi.y) || !isfinite(pi.z) || !isfinite(pi.w)) {\n"
        "        record_err(err_buf, 1u);\n"
        "        rho_out[i] = NAN;\n"
        "        if (P.has_pres != 0u) pres_out[i] = NAN;\n"
        "        return;\n"
        "    }\n"
        "    if (!(pi.w > 0.0f)) record_err(err_buf, 2u);\n"
        "    uint3 cc = cell_coords(pi.xyz, float3(P.ox, P.oy, P.oz), P.inv_cs,\n"
        "                           uint3(P.nx, P.ny, P.nz));\n"
        "    uint x0 = cc.x > 0u ? cc.x - 1u : 0u;\n"
        "    uint x1 = min(cc.x + 1u, P.nx - 1u);\n"
        "    uint y0 = cc.y > 0u ? cc.y - 1u : 0u;\n"
        "    uint y1 = min(cc.y + 1u, P.ny - 1u);\n"
        "    uint z0 = cc.z > 0u ? cc.z - 1u : 0u;\n"
        "    uint z1 = min(cc.z + 1u, P.nz - 1u);\n"
        "    float acc = 0.0f;\n"
        "    for (uint gz = z0; gz <= z1; gz++) {\n"
        "        uint zb = gz * P.ny;\n"
        "        for (uint gy = y0; gy <= y1; gy++) {\n"
        "            uint yb = (zb + gy) * P.nx;\n"
        "            for (uint gx = x0; gx <= x1; gx++) {\n"
        "                uint cid = yb + gx;\n"
        "                uint s = cr[2ul * cid];\n"
        "                uint e = cr[2ul * cid + 1ul];\n"
        "                if (s > e || e > P.n) { record_err(err_buf, 2u); continue; }\n"
        "                for (uint j = s; j < e; j++) {\n"
        "                    float4 pj = ld_f4(pos_mass, j, al_pos);\n"
        "                    float3 d = pi.xyz - pj.xyz;\n"
        "                    float r2 = dot(d, d);\n"
        "                    if (r2 < P.h2) {\n"
        "                        float q = sqrt(r2) * P.inv_h;\n"
        "                        acc = fma(pj.w, eval_w_unscaled(q, P.kernel_id), acc);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float rho = acc * P.sigma3;\n"
        "    if (!isfinite(rho)) {\n"
        "        record_err(err_buf, 1u);\n"
        "        rho_out[i] = NAN;\n"
        "        if (P.has_pres != 0u) pres_out[i] = NAN;\n"
        "        return;\n"
        "    }\n"
        "    rho_out[i] = rho;\n"
        "    if (P.has_pres != 0u) {\n"
        "        float pr = 0.0f;\n"
        "        if (P.B != 0.0f) {\n"
        "            float ratio = max(0.0f, rho * P.inv_rho0);\n"
        "            if (P.gamma == 1.0f) {\n"
        "                pr = P.B * (ratio - 1.0f);\n"
        "            } else if (P.gamma == 7.0f) {\n"
        "                float r2 = ratio * ratio;\n"
        "                float r4 = r2 * r2;\n"
        "                pr = P.B * (r4 * r2 * ratio - 1.0f);\n"
        "            } else {\n"
        "                pr = P.B * (pow(ratio, P.gamma) - 1.0f);\n"
        "            }\n"
        "            if (P.allow_neg == 0u && pr < 0.0f) pr = 0.0f;\n"
        "        }\n"
        "        if (!isfinite(pr)) { record_err(err_buf, 1u); pr = NAN; }\n"
        "        pres_out[i] = pr;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sph_normals_f32(\n"
        "    device const float *pos_mass [[buffer(0)]],\n"
        "    device const float *rho [[buffer(1)]],\n"
        "    device const uint *cr [[buffer(2)]],\n"
        "    device float *nrm_out [[buffer(3)]],\n"
        "    device atomic_uint *err_buf [[buffer(4)]],\n"
        "    constant NormalsP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.p_count) return;\n"
        "    uint i = P.p_start + gid;\n"
        "    bool al_pos = (P.align_mask & 1u) != 0u;\n"
        "    bool al_nrm = (P.align_mask & 2u) != 0u;\n"
        "    float4 pi = ld_f4(pos_mass, i, al_pos);\n"
        "    float ri = rho[i];\n"
        "    if (!isfinite(pi.x) || !isfinite(pi.y) || !isfinite(pi.z) || !isfinite(pi.w) || !isfinite(ri)) {\n"
        "        record_err(err_buf, 1u);\n"
        "        st_f4(nrm_out, i, float4(NAN, NAN, NAN, 0.0f), al_nrm);\n"
        "        return;\n"
        "    }\n"
        "    if (!(pi.w > 0.0f) || !(ri > 0.0f)) record_err(err_buf, 2u);\n"
        "    uint3 cc = cell_coords(pi.xyz, float3(P.ox, P.oy, P.oz), P.inv_cs,\n"
        "                           uint3(P.nx, P.ny, P.nz));\n"
        "    uint x0 = cc.x > 0u ? cc.x - 1u : 0u;\n"
        "    uint x1 = min(cc.x + 1u, P.nx - 1u);\n"
        "    uint y0 = cc.y > 0u ? cc.y - 1u : 0u;\n"
        "    uint y1 = min(cc.y + 1u, P.ny - 1u);\n"
        "    uint z0 = cc.z > 0u ? cc.z - 1u : 0u;\n"
        "    uint z1 = min(cc.z + 1u, P.nz - 1u);\n"
        "    float3 nsum = float3(0.0f);\n"
        "    for (uint gz = z0; gz <= z1; gz++) {\n"
        "        uint zb = gz * P.ny;\n"
        "        for (uint gy = y0; gy <= y1; gy++) {\n"
        "            uint yb = (zb + gy) * P.nx;\n"
        "            for (uint gx = x0; gx <= x1; gx++) {\n"
        "                uint cid = yb + gx;\n"
        "                uint s = cr[2ul * cid];\n"
        "                uint e = cr[2ul * cid + 1ul];\n"
        "                if (s > e || e > P.n) { record_err(err_buf, 2u); continue; }\n"
        "                for (uint j = s; j < e; j++) {\n"
        "                    float4 pj = ld_f4(pos_mass, j, al_pos);\n"
        "                    float3 d = pi.xyz - pj.xyz;\n"
        "                    float r2 = dot(d, d);\n"
        "                    if (r2 > 0.0f && r2 < P.h2) {\n"
        "                        float rj = rho[j];\n"
        "                        if (!(rj > 0.0f) || !(pj.w > 0.0f)) continue;\n"
        "                        float q = sqrt(r2) * P.inv_h;\n"
        "                        float dw = eval_dw_over_r(q, P.grad_sigma, P.kernel_id);\n"
        "                        nsum = fma((pj.w / rj) * dw, d, nsum);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float3 nout = P.h * nsum;\n"
        "    if (!isfinite(nout.x) || !isfinite(nout.y) || !isfinite(nout.z)) record_err(err_buf, 1u);\n"
        "    st_f4(nrm_out, i, float4(nout, 0.0f), al_nrm);\n"
        "}\n"
        "\n"
        "kernel void sph_forces_f32(\n"
        "    device const float *pos_mass [[buffer(0)]],\n"
        "    device const float *vel [[buffer(1)]],\n"
        "    device const float *rho [[buffer(2)]],\n"
        "    device const float *pres [[buffer(3)]],\n"
        "    device const float *nrm [[buffer(4)]],\n"
        "    device const uint *cr [[buffer(5)]],\n"
        "    device float *acc_out [[buffer(6)]],\n"
        "    device atomic_uint *err_buf [[buffer(7)]],\n"
        "    constant ForcesP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.p_count) return;\n"
        "    uint i = P.p_start + gid;\n"
        "    bool al_pos = (P.align_mask & 1u) != 0u;\n"
        "    bool al_vel = (P.align_mask & 2u) != 0u;\n"
        "    bool al_nrm = (P.align_mask & 4u) != 0u;\n"
        "    bool al_acc = (P.align_mask & 8u) != 0u;\n"
        "    float4 pi = ld_f4(pos_mass, i, al_pos);\n"
        "    float4 vi = ld_f4(vel, i, al_vel);\n"
        "    float ri = rho[i];\n"
        "    float pri = (P.do_pres != 0u) ? pres[i] : 0.0f;\n"
        "    if (!isfinite(pi.x) || !isfinite(pi.y) || !isfinite(pi.z) || !isfinite(pi.w) ||\n"
        "        !isfinite(vi.x) || !isfinite(vi.y) || !isfinite(vi.z) || !isfinite(ri) ||\n"
        "        !isfinite(pri)) {\n"
        "        record_err(err_buf, 1u);\n"
        "        st_f4(acc_out, i, float4(NAN, NAN, NAN, 0.0f), al_acc);\n"
        "        return;\n"
        "    }\n"
        "    if (!(pi.w > 0.0f) || !(ri > 0.0f)) {\n"
        "        record_err(err_buf, 2u);\n"
        "        st_f4(acc_out, i, float4(0.0f), al_acc);\n"
        "        return;\n"
        "    }\n"
        "    float inv_ri = 1.0f / ri;\n"
        "    float pr2_i = (P.do_pres != 0u) ? (pri * inv_ri * inv_ri) : 0.0f;\n"
        "    float3 ni = (P.do_st != 0u) ? ld_f4(nrm, i, al_nrm).xyz : float3(0.0f);\n"
        "    uint3 cc = cell_coords(pi.xyz, float3(P.ox, P.oy, P.oz), P.inv_cs,\n"
        "                           uint3(P.nx, P.ny, P.nz));\n"
        "    uint x0 = cc.x > 0u ? cc.x - 1u : 0u;\n"
        "    uint x1 = min(cc.x + 1u, P.nx - 1u);\n"
        "    uint y0 = cc.y > 0u ? cc.y - 1u : 0u;\n"
        "    uint y1 = min(cc.y + 1u, P.ny - 1u);\n"
        "    uint z0 = cc.z > 0u ? cc.z - 1u : 0u;\n"
        "    uint z1 = min(cc.z + 1u, P.nz - 1u);\n"
        "    bool do_visc = (P.visc > 0.0f);\n"
        "    bool do_art = (P.alpha_ch > 0.0f);\n"
        "    bool do_st = (P.do_st != 0u && P.st_g > 0.0f);\n"
        "    float3 acc = float3(0.0f);\n"
        "    for (uint gz = z0; gz <= z1; gz++) {\n"
        "        uint zb = gz * P.ny;\n"
        "        for (uint gy = y0; gy <= y1; gy++) {\n"
        "            uint yb = (zb + gy) * P.nx;\n"
        "            for (uint gx = x0; gx <= x1; gx++) {\n"
        "                uint cid = yb + gx;\n"
        "                uint s = cr[2ul * cid];\n"
        "                uint e = cr[2ul * cid + 1ul];\n"
        "                if (s > e || e > P.n) { record_err(err_buf, 2u); continue; }\n"
        "                for (uint j = s; j < e; j++) {\n"
        "                    float4 pj = ld_f4(pos_mass, j, al_pos);\n"
        "                    float3 d = pi.xyz - pj.xyz;\n"
        "                    float r2 = dot(d, d);\n"
        "                    if (r2 > 0.0f && r2 < P.h2) {\n"
        "                        float rj = rho[j];\n"
        "                        float mj = pj.w;\n"
        "                        if (!(rj > 0.0f) || !(mj > 0.0f)) continue;\n"
        "                        float r = sqrt(r2);\n"
        "                        float q = r * P.inv_h;\n"
        "                        float dw = eval_dw_over_r(q, P.grad_sigma, P.kernel_id);\n"
        "                        float inv_rj = 1.0f / rj;\n"
        "                        float radial = 0.0f;\n"
        "                        if (P.do_pres != 0u) {\n"
        "                            float pr2_j = pres[j] * inv_rj * inv_rj;\n"
        "                            radial -= mj * (pr2_i + pr2_j) * dw;\n"
        "                        }\n"
        "                        if (do_visc || do_art) {\n"
        "                            float3 dv = vi.xyz - ld_f4(vel, j, al_vel).xyz;\n"
        "                            float inv_r2e = 1.0f / (r2 + P.eps_v);\n"
        "                            if (do_visc) {\n"
        "                                float vf = P.visc * mj * (inv_ri + inv_rj) * (r2 * dw * inv_r2e);\n"
        "                                acc = fma(vf, dv, acc);\n"
        "                            }\n"
        "                            if (do_art) {\n"
        "                                float vr = dot(dv, d);\n"
        "                                if (vr < 0.0f) {\n"
        "                                    float rho_bar = 0.5f * (ri + rj);\n"
        "                                    float pi_ij = -(P.alpha_ch * vr) * (inv_r2e / rho_bar);\n"
        "                                    radial -= mj * pi_ij * dw;\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                        if (do_st) {\n"
        "                            float kij = P.two_rho0 / (ri + rj);\n"
        "                            float c_val = eval_akinci_c(q, P.coh_sigma);\n"
        "                            radial -= (kij * P.st_g * mj * c_val) / r;\n"
        "                            float mfac = (2.0f * mj) / (pi.w + mj);\n"
        "                            float3 nj = ld_f4(nrm, j, al_nrm).xyz;\n"
        "                            acc = fma(-kij * P.st_g * mfac, ni - nj, acc);\n"
        "                        }\n"
        "                        acc = fma(radial, d, acc);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    acc += float3(P.gx, P.gy, P.gz);\n"
        "    if (!isfinite(acc.x) || !isfinite(acc.y) || !isfinite(acc.z)) record_err(err_buf, 1u);\n"
        "    st_f4(acc_out, i, float4(acc, 0.0f), al_acc);\n"
        "}\n"
        "\n"
        "kernel void sph_integrate_f32(\n"
        "    device float *pos_io [[buffer(0)]],\n"
        "    device float *vel_io [[buffer(1)]],\n"
        "    device const float *acc [[buffer(2)]],\n"
        "    device atomic_uint *err_buf [[buffer(3)]],\n"
        "    constant IntegrateP &P [[buffer(4)]],\n"
        "    uint i [[thread_position_in_grid]]) {\n"
        "    if (i >= P.n) return;\n"
        "    float4 pm = ((device float4 *)pos_io)[i];\n"
        "    float4 v = ((device float4 *)vel_io)[i];\n"
        "    if (P.has_acc != 0u) {\n"
        "        float4 a = ((device const float4 *)acc)[i];\n"
        "        v.xyz = fma(P.dt, a.xyz, v.xyz);\n"
        "    }\n"
        "    pm.xyz = fma(P.dt, v.xyz, pm.xyz);\n"
        "    float e = P.restitution;\n"
        "    float damp = 1.0f - P.wall_friction;\n"
        "    if (pm.x < P.min_x) { pm.x = P.min_x; if (v.x < 0.0f) v.x = -e * v.x; v.y *= damp; v.z *= damp; }\n"
        "    else if (pm.x > P.max_x) { pm.x = P.max_x; if (v.x > 0.0f) v.x = -e * v.x; v.y *= damp; v.z *= damp; }\n"
        "    if (pm.y < P.min_y) { pm.y = P.min_y; if (v.y < 0.0f) v.y = -e * v.y; v.x *= damp; v.z *= damp; }\n"
        "    else if (pm.y > P.max_y) { pm.y = P.max_y; if (v.y > 0.0f) v.y = -e * v.y; v.x *= damp; v.z *= damp; }\n"
        "    if (pm.z < P.min_z) { pm.z = P.min_z; if (v.z < 0.0f) v.z = -e * v.z; v.x *= damp; v.y *= damp; }\n"
        "    else if (pm.z > P.max_z) { pm.z = P.max_z; if (v.z > 0.0f) v.z = -e * v.z; v.x *= damp; v.y *= damp; }\n"
        "    if (P.sr > 0.0f) {\n"
        "        float3 sc = float3(P.sx, P.sy, P.sz);\n"
        "        float3 d = pm.xyz - sc;\n"
        "        float d2 = dot(d, d);\n"
        "        if (d2 < P.sr * P.sr) {\n"
        "            float3 nv = (d2 > 1.0e-20f) ? (d * rsqrt(d2)) : float3(0.0f, 1.0f, 0.0f);\n"
        "            pm.xyz = sc + P.sr * nv;\n"
        "            float vn = dot(v.xyz, nv);\n"
        "            if (vn < 0.0f) {\n"
        "                float3 vt = v.xyz - vn * nv;\n"
        "                v.xyz = (-e * vn) * nv + damp * vt;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (P.has_plane != 0u) {\n"
        "        float3 pn = float3(P.pnx, P.pny, P.pnz);\n"
        "        float dist = dot(pn, pm.xyz) + P.pd;\n"
        "        if (dist < 0.0f) {\n"
        "            pm.xyz -= dist * pn;\n"
        "            float vn = dot(v.xyz, pn);\n"
        "            if (vn < 0.0f) {\n"
        "                float3 vt = v.xyz - vn * pn;\n"
        "                v.xyz = (-e * vn) * pn + damp * vt;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (!isfinite(pm.x) || !isfinite(pm.y) || !isfinite(pm.z) ||\n"
        "        !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z)) {\n"
        "        record_err(err_buf, 1u);\n"
        "    }\n"
        "    ((device float4 *)pos_io)[i] = pm;\n"
        "    ((device float4 *)vel_io)[i] = float4(v.xyz, 0.0f);\n"
        "}\n"
        "\n"
        "kernel void sph_vel_add_f32(\n"
        "    device float *vel_io [[buffer(0)]],\n"
        "    device const float *acc [[buffer(1)]],\n"
        "    constant uint &n [[buffer(2)]],\n"
        "    constant float &dt [[buffer(3)]],\n"
        "    uint i [[thread_position_in_grid]]) {\n"
        "    if (i >= n) return;\n"
        "    float4 v = ((device float4 *)vel_io)[i];\n"
        "    float4 a = ((device const float4 *)acc)[i];\n"
        "    ((device float4 *)vel_io)[i] = float4(fma(dt, a.xyz, v.xyz), 0.0f);\n"
        "}\n"
        "\n"
        "kernel void sph_scatter_out_f32(\n"
        "    device const float *pos_s [[buffer(0)]],\n"
        "    device const float *vel_s [[buffer(1)]],\n"
        "    device const float *rho_s [[buffer(2)]],\n"
        "    device const uint *orig_s [[buffer(3)]],\n"
        "    device float *pos_out [[buffer(4)]],\n"
        "    device float *vel_out [[buffer(5)]],\n"
        "    device float *rho_out [[buffer(6)]],\n"
        "    device uint *orig_out [[buffer(7)]],\n"
        "    constant ScatterP &P [[buffer(8)]],\n"
        "    uint s [[thread_position_in_grid]]) {\n"
        "    if (s >= P.n) return;\n"
        "    uint dst = (P.keep_sorted != 0u) ? s : orig_s[s];\n"
        "    float4 pm = ld_f4(pos_s, s, (P.align_mask & 1u) != 0u);\n"
        "    float4 v = ld_f4(vel_s, s, (P.align_mask & 2u) != 0u);\n"
        "    st_f4(pos_out, dst, pm, (P.align_mask & 4u) != 0u);\n"
        "    st_f4(vel_out, dst, float4(v.xyz, 0.0f), (P.align_mask & 8u) != 0u);\n"
        "    if (P.has_rho != 0u) rho_out[dst] = rho_s[s];\n"
        "    if (P.has_orig_out != 0u) orig_out[dst] = (P.keep_sorted != 0u) ? orig_s[s] : dst;\n"
        "}\n"
        "\n"
        "kernel void sph_dfsph_init_all(device DfsphState *st [[buffer(0)]]) {\n"
        "    st->dens_iters = 0u; st->div_iters = 0u;\n"
        "    st->dens_stopped = 0u; st->div_stopped = 0u;\n"
        "    st->dens_err = 0.0f; st->div_err = 0.0f;\n"
        "    st->total_dens_iters = 0u; st->total_div_iters = 0u;\n"
        "    st->all_dens_conv = 1u; st->all_div_conv = 1u;\n"
        "    st->last_dens_err = 0.0f; st->last_div_err = 0.0f;\n"
        "}\n"
        "\n"
        "kernel void sph_dfsph_arm_phase(\n"
        "    device DfsphState *st [[buffer(0)]],\n"
        "    device IndArgs *ind [[buffer(1)]],\n"
        "    device const uint *err_buf [[buffer(2)]],\n"
        "    constant uint2 &info [[buffer(3)]]) { // x=num_tgs, y=is_div_mode\n"
        "    uint ec = err_buf[0];\n"
        "    if (info.y == 0u) {\n"
        "        st->dens_iters = 0u;\n"
        "        st->dens_stopped = (ec != 0u) ? 2u : 0u;\n"
        "        st->dens_err = 0.0f;\n"
        "    } else {\n"
        "        st->div_iters = 0u;\n"
        "        st->div_stopped = (ec != 0u) ? 2u : 0u;\n"
        "        st->div_err = 0.0f;\n"
        "    }\n"
        "    uint gx = (ec != 0u) ? 0u : info.x;\n"
        "    ind[0] = {gx, 1u, 1u, 0u};\n"
        "    ind[1] = {0u, 1u, 1u, 0u};\n"
        "}\n"
        "\n"
        "kernel void sph_dfsph_accum_substep(device DfsphState *st [[buffer(0)]]) {\n"
        "    st->total_dens_iters += st->dens_iters;\n"
        "    st->total_div_iters += st->div_iters;\n"
        "    if (st->dens_stopped != 1u) st->all_dens_conv = 0u;\n"
        "    if (st->div_stopped != 1u) st->all_div_conv = 0u;\n"
        "    st->last_dens_err = st->dens_err;\n"
        "    st->last_div_err = st->div_err;\n"
        "}\n"
        "\n"
        "kernel void sph_dfsph_density_alpha_f32(\n"
        "    device const float *pos_mass [[buffer(0)]],\n"
        "    device const uint *cr [[buffer(1)]],\n"
        "    device float *rho_out [[buffer(2)]],\n"
        "    device float *inv_d_out [[buffer(3)]],\n"
        "    device atomic_uint *err_buf [[buffer(4)]],\n"
        "    constant DaP &P [[buffer(5)]],\n"
        "    uint i [[thread_position_in_grid]]) {\n"
        "    if (i >= P.n) return;\n"
        "    float4 pi = ((device const float4 *)pos_mass)[i];\n"
        "    if (!isfinite(pi.x) || !isfinite(pi.y) || !isfinite(pi.z) || !isfinite(pi.w)) {\n"
        "        record_err(err_buf, 1u);\n"
        "        rho_out[i] = NAN; inv_d_out[i] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    if (!(pi.w > 0.0f)) record_err(err_buf, 2u);\n"
        "    uint3 cc = cell_coords(pi.xyz, float3(P.ox, P.oy, P.oz), P.inv_cs,\n"
        "                           uint3(P.nx, P.ny, P.nz));\n"
        "    uint x0 = cc.x > 0u ? cc.x - 1u : 0u;\n"
        "    uint x1 = min(cc.x + 1u, P.nx - 1u);\n"
        "    uint y0 = cc.y > 0u ? cc.y - 1u : 0u;\n"
        "    uint y1 = min(cc.y + 1u, P.ny - 1u);\n"
        "    uint z0 = cc.z > 0u ? cc.z - 1u : 0u;\n"
        "    uint z1 = min(cc.z + 1u, P.nz - 1u);\n"
        "    float rho_acc = 0.0f;\n"
        "    float3 gsum = float3(0.0f);\n"
        "    float sum2 = 0.0f;\n"
        "    for (uint gz = z0; gz <= z1; gz++) {\n"
        "        uint zb = gz * P.ny;\n"
        "        for (uint gy = y0; gy <= y1; gy++) {\n"
        "            uint yb = (zb + gy) * P.nx;\n"
        "            for (uint gx = x0; gx <= x1; gx++) {\n"
        "                uint cid = yb + gx;\n"
        "                uint s = cr[2ul * cid];\n"
        "                uint e = cr[2ul * cid + 1ul];\n"
        "                for (uint j = s; j < e; j++) {\n"
        "                    float4 pj = ((device const float4 *)pos_mass)[j];\n"
        "                    float3 d = pi.xyz - pj.xyz;\n"
        "                    float r2 = dot(d, d);\n"
        "                    if (r2 < P.h2) {\n"
        "                        float q = sqrt(r2) * P.inv_h;\n"
        "                        rho_acc = fma(pj.w, eval_w_unscaled(q, P.kernel_id), rho_acc);\n"
        "                        if (r2 > 0.0f) {\n"
        "                            float dw = eval_dw_over_r(q, P.grad_sigma, P.kernel_id);\n"
        "                            float mdw = pj.w * dw;\n"
        "                            gsum = fma(mdw, d, gsum);\n"
        "                            sum2 = fma(pi.w * pj.w, (dw * dw) * r2, sum2);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float rho = rho_acc * P.sigma3;\n"
        "    float D = dot(gsum, gsum) + sum2;\n"
        "    if (!isfinite(rho) || !isfinite(D)) {\n"
        "        record_err(err_buf, 1u);\n"
        "        rho_out[i] = NAN; inv_d_out[i] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    rho_out[i] = rho;\n"
        "    inv_d_out[i] = (D > P.eps_alpha) ? (1.0f / D) : 0.0f;\n"
        "}\n"
        "\n"
        "kernel void sph_dfsph_compute_k_f32(\n"
        "    device const float *pos_mass [[buffer(0)]],\n"
        "    device const float *vel [[buffer(1)]],\n"
        "    device const float *rho [[buffer(2)]],\n"
        "    device const float *inv_d [[buffer(3)]],\n"
        "    device const uint *cr [[buffer(4)]],\n"
        "    device float *k_out [[buffer(5)]],\n"
        "    device float *part_max [[buffer(6)]],\n"
        "    device atomic_uint *err_buf [[buffer(7)]],\n"
        "    constant DfsphKP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint tid_g [[threadgroup_position_in_grid]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float tg_max[8];\n"
        "    float rel_err = 0.0f;\n"
        "    if (gid < P.n) {\n"
        "        float4 pi = ((device const float4 *)pos_mass)[gid];\n"
        "        float4 vi = ((device const float4 *)vel)[gid];\n"
        "        uint3 cc = cell_coords(pi.xyz, float3(P.ox, P.oy, P.oz), P.inv_cs,\n"
        "                               uint3(P.nx, P.ny, P.nz));\n"
        "        uint x0 = cc.x > 0u ? cc.x - 1u : 0u;\n"
        "        uint x1 = min(cc.x + 1u, P.nx - 1u);\n"
        "        uint y0 = cc.y > 0u ? cc.y - 1u : 0u;\n"
        "        uint y1 = min(cc.y + 1u, P.ny - 1u);\n"
        "        uint z0 = cc.z > 0u ? cc.z - 1u : 0u;\n"
        "        uint z1 = min(cc.z + 1u, P.nz - 1u);\n"
        "        float drho_dt = 0.0f;\n"
        "        for (uint gz = z0; gz <= z1; gz++) {\n"
        "            uint zb = gz * P.ny;\n"
        "            for (uint gy = y0; gy <= y1; gy++) {\n"
        "                uint yb = (zb + gy) * P.nx;\n"
        "                for (uint gx = x0; gx <= x1; gx++) {\n"
        "                    uint cid = yb + gx;\n"
        "                    uint s = cr[2ul * cid];\n"
        "                    uint e = cr[2ul * cid + 1ul];\n"
        "                    for (uint j = s; j < e; j++) {\n"
        "                        float4 pj = ((device const float4 *)pos_mass)[j];\n"
        "                        float3 d = pi.xyz - pj.xyz;\n"
        "                        float r2 = dot(d, d);\n"
        "                        if (r2 > 0.0f && r2 < P.h2) {\n"
        "                            float q = sqrt(r2) * P.inv_h;\n"
        "                            float dw = eval_dw_over_r(q, P.grad_sigma, P.kernel_id);\n"
        "                            float3 dv = vi.xyz - ((device const float4 *)vel)[j].xyz;\n"
        "                            drho_dt = fma(pj.w * dw, dot(dv, d), drho_dt);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float ki = 0.0f;\n"
        "        if (P.is_div_mode == 0u) {\n"
        "            float rho_star = fma(P.dt, drho_dt, rho[gid]);\n"
        "            float err_rho = max(0.0f, rho_star - P.rho0);\n"
        "            rel_err = err_rho * P.inv_rho0;\n"
        "            ki = P.omega * err_rho * P.inv_dt2 * inv_d[gid];\n"
        "        } else {\n"
        "            float err_div = max(0.0f, drho_dt);\n"
        "            rel_err = (P.dt * err_div) * P.inv_rho0;\n"
        "            ki = P.omega * err_div * P.inv_dt * inv_d[gid];\n"
        "        }\n"
        "        if (!isfinite(drho_dt) || !isfinite(rel_err) || !isfinite(ki)) {\n"
        "            record_err(err_buf, 1u);\n"
        "            rel_err = NAN; ki = 0.0f;\n"
        "        }\n"
        "        if (P.write_k != 0u) k_out[gid] = ki;\n"
        "    }\n"
        "    bool nf = !isfinite(rel_err);\n"
        "    float v = nf ? 0.0f : rel_err;\n"
        "    float smax = simd_max(v);\n"
        "    bool any_nf = simd_any(nf);\n"
        "    if (sgl == 0u) tg_max[sg] = any_nf ? NAN : smax;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float mx = 0.0f;\n"
        "        bool bnf = false;\n"
        "        for (uint s = 0u; s < 8u; s++) {\n"
        "            float x = tg_max[s];\n"
        "            if (!isfinite(x)) bnf = true;\n"
        "            else if (x > mx) mx = x;\n"
        "        }\n"
        "        part_max[tid_g] = bnf ? NAN : mx;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sph_dfsph_eval_stop_f32(\n"
        "    device const float *part_max [[buffer(0)]],\n"
        "    device DfsphState *st [[buffer(1)]],\n"
        "    device IndArgs *ind [[buffer(2)]],\n"
        "    device atomic_uint *err_buf [[buffer(3)]],\n"
        "    constant DfsphStopP &P [[buffer(4)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float tg_max[8];\n"
        "    uint stopped = (P.is_div_mode == 0u) ? st->dens_stopped : st->div_stopped;\n"
        "    if (stopped != 0u) return;\n"
        "    float mx = 0.0f;\n"
        "    bool nf = false;\n"
        "    for (uint i = lid; i < P.num_tgs; i += 256u) {\n"
        "        float x = part_max[i];\n"
        "        if (!isfinite(x)) nf = true;\n"
        "        else if (x > mx) mx = x;\n"
        "    }\n"
        "    float sm = simd_max(mx);\n"
        "    bool snf = simd_any(nf);\n"
        "    if (sgl == 0u) tg_max[sg] = snf ? NAN : sm;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float gmx = 0.0f;\n"
        "        uint prev_ec = atomic_load_explicit(err_buf, memory_order_relaxed);\n"
        "        bool gnf = false;\n"
        "        for (uint s = 0u; s < 8u; s++) {\n"
        "            float x = tg_max[s];\n"
        "            if (!isfinite(x)) gnf = true;\n"
        "            else if (x > gmx) gmx = x;\n"
        "        }\n"
        "        if (gnf) record_err(err_buf, 1u);\n"
        "        if (gnf || prev_ec != 0u) {\n"
        "            if (P.is_div_mode == 0u) { st->dens_stopped = 2u; st->dens_err = gnf ? NAN : gmx; }\n"
        "            else { st->div_stopped = 2u; st->div_err = gnf ? NAN : gmx; }\n"
        "            ind[0] = {0u, 1u, 1u, 0u};\n"
        "            ind[1] = {0u, 1u, 1u, 0u};\n"
        "        } else {\n"
        "            if (P.is_div_mode == 0u) st->dens_err = gmx;\n"
        "            else st->div_err = gmx;\n"
        "            if (P.fixed_iters == 0u && gmx <= P.eta) {\n"
        "                if (P.is_div_mode == 0u) st->dens_stopped = 1u;\n"
        "                else st->div_stopped = 1u;\n"
        "                ind[0] = {0u, 1u, 1u, 0u};\n"
        "                ind[1] = {0u, 1u, 1u, 0u};\n"
        "            } else {\n"
        "                if (P.is_div_mode == 0u) st->dens_iters += 1u;\n"
        "                else st->div_iters += 1u;\n"
        "                ind[1] = {P.num_tgs, 1u, 1u, 0u};\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sph_dfsph_eval_final_f32(\n"
        "    device const float *part_max [[buffer(0)]],\n"
        "    device DfsphState *st [[buffer(1)]],\n"
        "    device atomic_uint *err_buf [[buffer(2)]],\n"
        "    constant DfsphStopP &P [[buffer(3)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float tg_max[8];\n"
        "    uint stopped = (P.is_div_mode == 0u) ? st->dens_stopped : st->div_stopped;\n"
        "    if (stopped != 0u) return;\n"
        "    float mx = 0.0f;\n"
        "    bool nf = false;\n"
        "    for (uint i = lid; i < P.num_tgs; i += 256u) {\n"
        "        float x = part_max[i];\n"
        "        if (!isfinite(x)) nf = true;\n"
        "        else if (x > mx) mx = x;\n"
        "    }\n"
        "    float sm = simd_max(mx);\n"
        "    bool snf = simd_any(nf);\n"
        "    if (sgl == 0u) tg_max[sg] = snf ? NAN : sm;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float gmx = 0.0f;\n"
        "        uint prev_ec = atomic_load_explicit(err_buf, memory_order_relaxed);\n"
        "        bool gnf = false;\n"
        "        for (uint s = 0u; s < 8u; s++) {\n"
        "            float x = tg_max[s];\n"
        "            if (!isfinite(x)) gnf = true;\n"
        "            else if (x > gmx) gmx = x;\n"
        "        }\n"
        "        if (gnf) record_err(err_buf, 1u);\n"
        "        if (gnf || prev_ec != 0u) {\n"
        "            if (P.is_div_mode == 0u) { st->dens_stopped = 2u; st->dens_err = gnf ? NAN : gmx; }\n"
        "            else { st->div_stopped = 2u; st->div_err = gnf ? NAN : gmx; }\n"
        "        } else {\n"
        "            if (P.is_div_mode == 0u) {\n"
        "                st->dens_err = gmx;\n"
        "                if (gmx <= P.eta) st->dens_stopped = 1u;\n"
        "            } else {\n"
        "                st->div_err = gmx;\n"
        "                if (gmx <= P.eta) st->div_stopped = 1u;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sph_dfsph_apply_k_f32(\n"
        "    device const float *pos_mass [[buffer(0)]],\n"
        "    device const float *k_in [[buffer(1)]],\n"
        "    device const uint *cr [[buffer(2)]],\n"
        "    device float *vel_io [[buffer(3)]],\n"
        "    device const DfsphState *st [[buffer(4)]],\n"
        "    device atomic_uint *err_buf [[buffer(5)]],\n"
        "    constant DfsphApplyP &P [[buffer(6)]],\n"
        "    uint i [[thread_position_in_grid]]) {\n"
        "    if (i >= P.n) return;\n"
        "    uint stopped = (P.is_div_mode == 0u) ? st->dens_stopped : st->div_stopped;\n"
        "    if (stopped != 0u) return;\n"
        "    float4 pi = ((device const float4 *)pos_mass)[i];\n"
        "    float ki = k_in[i];\n"
        "    uint3 cc = cell_coords(pi.xyz, float3(P.ox, P.oy, P.oz), P.inv_cs,\n"
        "                           uint3(P.nx, P.ny, P.nz));\n"
        "    uint x0 = cc.x > 0u ? cc.x - 1u : 0u;\n"
        "    uint x1 = min(cc.x + 1u, P.nx - 1u);\n"
        "    uint y0 = cc.y > 0u ? cc.y - 1u : 0u;\n"
        "    uint y1 = min(cc.y + 1u, P.ny - 1u);\n"
        "    uint z0 = cc.z > 0u ? cc.z - 1u : 0u;\n"
        "    uint z1 = min(cc.z + 1u, P.nz - 1u);\n"
        "    float3 gacc = float3(0.0f);\n"
        "    for (uint gz = z0; gz <= z1; gz++) {\n"
        "        uint zb = gz * P.ny;\n"
        "        for (uint gy = y0; gy <= y1; gy++) {\n"
        "            uint yb = (zb + gy) * P.nx;\n"
        "            for (uint gx = x0; gx <= x1; gx++) {\n"
        "                uint cid = yb + gx;\n"
        "                uint s = cr[2ul * cid];\n"
        "                uint e = cr[2ul * cid + 1ul];\n"
        "                for (uint j = s; j < e; j++) {\n"
        "                    float ksum = ki + k_in[j];\n"
        "                    if (ksum == 0.0f) continue;\n"
        "                    float4 pj = ((device const float4 *)pos_mass)[j];\n"
        "                    float3 d = pi.xyz - pj.xyz;\n"
        "                    float r2 = dot(d, d);\n"
        "                    if (r2 > 0.0f && r2 < P.h2) {\n"
        "                        float q = sqrt(r2) * P.inv_h;\n"
        "                        float dw = eval_dw_over_r(q, P.grad_sigma, P.kernel_id);\n"
        "                        gacc = fma(pj.w * ksum * dw, d, gacc);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float4 v = ((device float4 *)vel_io)[i];\n"
        "    float3 nv = fma(-P.dt, gacc, v.xyz);\n"
        "    if (!isfinite(nv.x) || !isfinite(nv.y) || !isfinite(nv.z)) record_err(err_buf, 1u);\n"
        "    ((device float4 *)vel_io)[i] = float4(nv, 0.0f);\n"
        "}\n"
        "\n"
        "// 1 simdgroup (32 threads) per up-to-4 same-cell particles coalesced query (K >= 8)\n"
        "kernel void sph_query_sg_f32(\n"
        "    device const float *pos_mass [[buffer(0)]],\n"
        "    device const float *rho [[buffer(1)]],\n"
        "    device const float *attr_in [[buffer(2)]],\n"
        "    device const uint *cr [[buffer(3)]],\n"
        "    device float *attr_out [[buffer(4)]],\n"
        "    device uint *ncnt_out [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]],\n"
        "    constant QueryP &P [[buffer(7)]],\n"
        "    uint tid_g [[threadgroup_position_in_grid]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    uint g0 = (tid_g * 8u + sg) * 4u;\n"
        "    if (g0 >= P.p_count) return;\n"
        "    uint cnt = min(4u, P.p_count - g0);\n"
        "    uint i0 = P.p_start + g0;\n"
        "    uint K = P.k;\n"
        "    bool al_pos = (P.align_mask & 1u) != 0u;\n"
        "    if (cnt == 4u) {\n"
        "        float4 p0 = ld_f4(pos_mass, i0 + 0u, al_pos);\n"
        "        float4 p1 = ld_f4(pos_mass, i0 + 1u, al_pos);\n"
        "        float4 p2 = ld_f4(pos_mass, i0 + 2u, al_pos);\n"
        "        float4 p3 = ld_f4(pos_mass, i0 + 3u, al_pos);\n"
        "        float r0 = rho[i0 + 0u], r1 = rho[i0 + 1u];\n"
        "        float r2v = rho[i0 + 2u], r3 = rho[i0 + 3u];\n"
        "        bool ok4 = isfinite(p0.x) && isfinite(p0.y) && isfinite(p0.z) && isfinite(p0.w) && isfinite(r0) &&\n"
        "                   isfinite(p1.x) && isfinite(p1.y) && isfinite(p1.z) && isfinite(p1.w) && isfinite(r1) &&\n"
        "                   isfinite(p2.x) && isfinite(p2.y) && isfinite(p2.z) && isfinite(p2.w) && isfinite(r2v) &&\n"
        "                   isfinite(p3.x) && isfinite(p3.y) && isfinite(p3.z) && isfinite(p3.w) && isfinite(r3) &&\n"
        "                   (p0.w > 0.0f) && (r0 > 0.0f) && (p1.w > 0.0f) && (r1 > 0.0f) &&\n"
        "                   (p2.w > 0.0f) && (r2v > 0.0f) && (p3.w > 0.0f) && (r3 > 0.0f);\n"
        "        uint3 cc0 = uint3(0u);\n"
        "        if (ok4) {\n"
        "            float3 org = float3(P.ox, P.oy, P.oz);\n"
        "            uint3 dims = uint3(P.nx, P.ny, P.nz);\n"
        "            cc0 = cell_coords(p0.xyz, org, P.inv_cs, dims);\n"
        "            uint3 cc1 = cell_coords(p1.xyz, org, P.inv_cs, dims);\n"
        "            uint3 cc2 = cell_coords(p2.xyz, org, P.inv_cs, dims);\n"
        "            uint3 cc3 = cell_coords(p3.xyz, org, P.inv_cs, dims);\n"
        "            ok4 = all(cc1 == cc0) && all(cc2 == cc0) && all(cc3 == cc0);\n"
        "        }\n"
        "        if (ok4) {\n"
        "            bool an = false;\n"
        "            ulong b0 = ulong(i0 + 0u) * ulong(K);\n"
        "            ulong b1 = ulong(i0 + 1u) * ulong(K);\n"
        "            ulong b2 = ulong(i0 + 2u) * ulong(K);\n"
        "            ulong b3 = ulong(i0 + 3u) * ulong(K);\n"
        "            for (uint c = sgl; c < K; c += 32u) {\n"
        "                if (!isfinite(attr_in[b0 + c]) || !isfinite(attr_in[b1 + c]) ||\n"
        "                    !isfinite(attr_in[b2 + c]) || !isfinite(attr_in[b3 + c])) an = true;\n"
        "            }\n"
        "            if (!simd_any(an)) {\n"
        "                uint x0 = cc0.x > 0u ? cc0.x - 1u : 0u;\n"
        "                uint x1 = min(cc0.x + 1u, P.nx - 1u);\n"
        "                uint y0 = cc0.y > 0u ? cc0.y - 1u : 0u;\n"
        "                uint y1 = min(cc0.y + 1u, P.ny - 1u);\n"
        "                uint z0 = cc0.z > 0u ? cc0.z - 1u : 0u;\n"
        "                uint z1 = min(cc0.z + 1u, P.nz - 1u);\n"
        "                for (uint c0 = 0u; c0 < K; c0 += 64u) {\n"
        "                    uint ca = c0 + sgl, cb = c0 + 32u + sgl;\n"
        "                    bool va = ca < K, vb = cb < K;\n"
        "                    float ai0a = (P.mode == 2u && va) ? attr_in[b0 + ca] : 0.0f;\n"
        "                    float ai0b = (P.mode == 2u && vb) ? attr_in[b0 + cb] : 0.0f;\n"
        "                    float ai1a = (P.mode == 2u && va) ? attr_in[b1 + ca] : 0.0f;\n"
        "                    float ai1b = (P.mode == 2u && vb) ? attr_in[b1 + cb] : 0.0f;\n"
        "                    float ai2a = (P.mode == 2u && va) ? attr_in[b2 + ca] : 0.0f;\n"
        "                    float ai2b = (P.mode == 2u && vb) ? attr_in[b2 + cb] : 0.0f;\n"
        "                    float ai3a = (P.mode == 2u && va) ? attr_in[b3 + ca] : 0.0f;\n"
        "                    float ai3b = (P.mode == 2u && vb) ? attr_in[b3 + cb] : 0.0f;\n"
        "                    float a0a = 0.0f, a0b = 0.0f, a1a = 0.0f, a1b = 0.0f;\n"
        "                    float a2a = 0.0f, a2b = 0.0f, a3a = 0.0f, a3b = 0.0f;\n"
        "                    float ws0 = 0.0f, ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;\n"
        "                    uint nc0 = 0u, nc1 = 0u, nc2 = 0u, nc3 = 0u;\n"
        "                    for (uint gz = z0; gz <= z1; gz++) {\n"
        "                        uint zb = gz * P.ny;\n"
        "                        for (uint gy = y0; gy <= y1; gy++) {\n"
        "                            uint yb = (zb + gy) * P.nx;\n"
        "                            for (uint gx = x0; gx <= x1; gx++) {\n"
        "                                uint cid = yb + gx;\n"
        "                                uint s = cr[2ul * cid];\n"
        "                                uint e = cr[2ul * cid + 1ul];\n"
        "                                if (s > e || e > P.n) {\n"
        "                                    if (sgl == 0u) record_err(err_buf, 2u);\n"
        "                                    continue;\n"
        "                                }\n"
        "                                for (uint jb = s; jb < e; jb += 32u) {\n"
        "                                    uint j = jb + sgl;\n"
        "                                    bool h0 = false, h1 = false, h2 = false, h3 = false;\n"
        "                                    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;\n"
        "                                    if (j < e) {\n"
        "                                        float4 pj = ld_f4(pos_mass, j, al_pos);\n"
        "                                        float3 d0 = p0.xyz - pj.xyz, d1 = p1.xyz - pj.xyz;\n"
        "                                        float3 d2 = p2.xyz - pj.xyz, d3 = p3.xyz - pj.xyz;\n"
        "                                        float sq0 = dot(d0, d0), sq1 = dot(d1, d1);\n"
        "                                        float sq2 = dot(d2, d2), sq3 = dot(d3, d3);\n"
        "                                        h0 = sq0 < P.h2; h1 = sq1 < P.h2;\n"
        "                                        h2 = sq2 < P.h2; h3 = sq3 < P.h2;\n"
        "                                        if (h0 || h1 || h2 || h3) {\n"
        "                                            float rj = rho[j];\n"
        "                                            if (rj > 0.0f && pj.w > 0.0f) {\n"
        "                                                float vol = (P.mode == 2u) ? (P.xsph_eps * 2.0f * pj.w) : (pj.w / rj);\n"
        "                                                if (h0 && (P.mode != 2u || j != i0 + 0u)) {\n"
        "                                                    float w = eval_w_unscaled(sqrt(sq0) * P.inv_h, P.kernel_id) * P.sigma3;\n"
        "                                                    w0 = (P.mode == 2u) ? ((vol / (r0 + rj)) * w) : (vol * w);\n"
        "                                                }\n"
        "                                                if (h1 && (P.mode != 2u || j != i0 + 1u)) {\n"
        "                                                    float w = eval_w_unscaled(sqrt(sq1) * P.inv_h, P.kernel_id) * P.sigma3;\n"
        "                                                    w1 = (P.mode == 2u) ? ((vol / (r1 + rj)) * w) : (vol * w);\n"
        "                                                }\n"
        "                                                if (h2 && (P.mode != 2u || j != i0 + 2u)) {\n"
        "                                                    float w = eval_w_unscaled(sqrt(sq2) * P.inv_h, P.kernel_id) * P.sigma3;\n"
        "                                                    w2 = (P.mode == 2u) ? ((vol / (r2v + rj)) * w) : (vol * w);\n"
        "                                                }\n"
        "                                                if (h3 && (P.mode != 2u || j != i0 + 3u)) {\n"
        "                                                    float w = eval_w_unscaled(sqrt(sq3) * P.inv_h, P.kernel_id) * P.sigma3;\n"
        "                                                    w3 = (P.mode == 2u) ? ((vol / (r3 + rj)) * w) : (vol * w);\n"
        "                                                }\n"
        "                                            }\n"
        "                                        }\n"
        "                                    }\n"
        "                                    if (c0 == 0u && P.has_ncnt != 0u) {\n"
        "                                        nc0 += popcount(uint((simd_vote::vote_t)simd_ballot(h0)));\n"
        "                                        nc1 += popcount(uint((simd_vote::vote_t)simd_ballot(h1)));\n"
        "                                        nc2 += popcount(uint((simd_vote::vote_t)simd_ballot(h2)));\n"
        "                                        nc3 += popcount(uint((simd_vote::vote_t)simd_ballot(h3)));\n"
        "                                    }\n"
        "                                    bool any_u = (w0 != 0.0f) || (w1 != 0.0f) || (w2 != 0.0f) || (w3 != 0.0f);\n"
        "                                    uint umask = uint((simd_vote::vote_t)simd_ballot(any_u));\n"
        "                                    while (umask != 0u) {\n"
        "                                        uint b = ctz(umask);\n"
        "                                        umask &= (umask - 1u);\n"
        "                                        float wf0 = simd_broadcast(w0, b);\n"
        "                                        float wf1 = simd_broadcast(w1, b);\n"
        "                                        float wf2 = simd_broadcast(w2, b);\n"
        "                                        float wf3 = simd_broadcast(w3, b);\n"
        "                                        ws0 += wf0; ws1 += wf1; ws2 += wf2; ws3 += wf3;\n"
        "                                        ulong j_base = ulong(jb + b) * ulong(K);\n"
        "                                        float xa = va ? attr_in[j_base + ca] : 0.0f;\n"
        "                                        float xb = vb ? attr_in[j_base + cb] : 0.0f;\n"
        "                                        if (P.mode == 2u) {\n"
        "                                            a0a = fma(wf0, xa - ai0a, a0a); a0b = fma(wf0, xb - ai0b, a0b);\n"
        "                                            a1a = fma(wf1, xa - ai1a, a1a); a1b = fma(wf1, xb - ai1b, a1b);\n"
        "                                            a2a = fma(wf2, xa - ai2a, a2a); a2b = fma(wf2, xb - ai2b, a2b);\n"
        "                                            a3a = fma(wf3, xa - ai3a, a3a); a3b = fma(wf3, xb - ai3b, a3b);\n"
        "                                        } else {\n"
        "                                            a0a = fma(wf0, xa, a0a); a0b = fma(wf0, xb, a0b);\n"
        "                                            a1a = fma(wf1, xa, a1a); a1b = fma(wf1, xb, a1b);\n"
        "                                            a2a = fma(wf2, xa, a2a); a2b = fma(wf2, xb, a2b);\n"
        "                                            a3a = fma(wf3, xa, a3a); a3b = fma(wf3, xb, a3b);\n"
        "                                        }\n"
        "                                    }\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    if (P.mode == 2u) {\n"
        "                        a0a += ai0a; a0b += ai0b; a1a += ai1a; a1b += ai1b;\n"
        "                        a2a += ai2a; a2b += ai2b; a3a += ai3a; a3b += ai3b;\n"
        "                    } else if (P.mode == 1u) {\n"
        "                        float iw0 = ws0 > 0.0f ? (1.0f / ws0) : 0.0f;\n"
        "                        float iw1 = ws1 > 0.0f ? (1.0f / ws1) : 0.0f;\n"
        "                        float iw2 = ws2 > 0.0f ? (1.0f / ws2) : 0.0f;\n"
        "                        float iw3 = ws3 > 0.0f ? (1.0f / ws3) : 0.0f;\n"
        "                        a0a *= iw0; a0b *= iw0; a1a *= iw1; a1b *= iw1;\n"
        "                        a2a *= iw2; a2b *= iw2; a3a *= iw3; a3b *= iw3;\n"
        "                    }\n"
        "                    bool onf = (va && (!isfinite(a0a) || !isfinite(a1a) || !isfinite(a2a) || !isfinite(a3a))) ||\n"
        "                               (vb && (!isfinite(a0b) || !isfinite(a1b) || !isfinite(a2b) || !isfinite(a3b)));\n"
        "                    if (simd_any(onf) && sgl == 0u) record_err(err_buf, 1u);\n"
        "                    if (va) {\n"
        "                        attr_out[b0 + ca] = a0a; attr_out[b1 + ca] = a1a;\n"
        "                        attr_out[b2 + ca] = a2a; attr_out[b3 + ca] = a3a;\n"
        "                    }\n"
        "                    if (vb) {\n"
        "                        attr_out[b0 + cb] = a0b; attr_out[b1 + cb] = a1b;\n"
        "                        attr_out[b2 + cb] = a2b; attr_out[b3 + cb] = a3b;\n"
        "                    }\n"
        "                    if (c0 == 0u && P.has_ncnt != 0u && sgl == 0u) {\n"
        "                        ncnt_out[i0 + 0u] = nc0; ncnt_out[i0 + 1u] = nc1;\n"
        "                        ncnt_out[i0 + 2u] = nc2; ncnt_out[i0 + 3u] = nc3;\n"
        "                    }\n"
        "                }\n"
        "                return;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint m = 0u; m < cnt; m++) {\n"
        "        uint i = i0 + m;\n"
        "        float4 pi = ld_f4(pos_mass, i, al_pos);\n"
        "        float ri = rho[i];\n"
        "        bool self_nf = !isfinite(pi.x) || !isfinite(pi.y) || !isfinite(pi.z) ||\n"
        "                       !isfinite(pi.w) || !isfinite(ri);\n"
        "        ulong i_base = ulong(i) * ulong(K);\n"
        "        for (uint c = sgl; c < K; c += 32u) {\n"
        "            if (!isfinite(attr_in[i_base + c])) self_nf = true;\n"
        "        }\n"
        "        if (simd_any(self_nf)) {\n"
        "            if (sgl == 0u) {\n"
        "                record_err(err_buf, 1u);\n"
        "                if (P.has_ncnt != 0u) ncnt_out[i] = 0u;\n"
        "            }\n"
        "            for (uint c = sgl; c < K; c += 32u) attr_out[i_base + c] = NAN;\n"
        "            continue;\n"
        "        }\n"
        "        if (!(pi.w > 0.0f) || !(ri > 0.0f)) {\n"
        "            if (sgl == 0u) {\n"
        "                record_err(err_buf, 2u);\n"
        "                if (P.has_ncnt != 0u) ncnt_out[i] = 0u;\n"
        "            }\n"
        "            for (uint c = sgl; c < K; c += 32u) attr_out[i_base + c] = 0.0f;\n"
        "            continue;\n"
        "        }\n"
        "        uint3 cc = cell_coords(pi.xyz, float3(P.ox, P.oy, P.oz), P.inv_cs,\n"
        "                               uint3(P.nx, P.ny, P.nz));\n"
        "        uint x0 = cc.x > 0u ? cc.x - 1u : 0u;\n"
        "        uint x1 = min(cc.x + 1u, P.nx - 1u);\n"
        "        uint y0 = cc.y > 0u ? cc.y - 1u : 0u;\n"
        "        uint y1 = min(cc.y + 1u, P.ny - 1u);\n"
        "        uint z0 = cc.z > 0u ? cc.z - 1u : 0u;\n"
        "        uint z1 = min(cc.z + 1u, P.nz - 1u);\n"
        "        for (uint c0 = 0u; c0 < K; c0 += 128u) {\n"
        "            uint c_0 = c0 + sgl;\n"
        "            uint c_1 = c0 + 32u + sgl;\n"
        "            uint c_2 = c0 + 64u + sgl;\n"
        "            uint c_3 = c0 + 96u + sgl;\n"
        "            bool v0 = c_0 < K, v1 = c_1 < K, v2 = c_2 < K, v3 = c_3 < K;\n"
        "            float ai0 = (P.mode == 2u && v0) ? attr_in[i_base + c_0] : 0.0f;\n"
        "            float ai1 = (P.mode == 2u && v1) ? attr_in[i_base + c_1] : 0.0f;\n"
        "            float ai2 = (P.mode == 2u && v2) ? attr_in[i_base + c_2] : 0.0f;\n"
        "            float ai3 = (P.mode == 2u && v3) ? attr_in[i_base + c_3] : 0.0f;\n"
        "            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
        "            float w_sum = 0.0f;\n"
        "            uint ncnt = 0u;\n"
        "            for (uint gz = z0; gz <= z1; gz++) {\n"
        "                uint zb = gz * P.ny;\n"
        "                for (uint gy = y0; gy <= y1; gy++) {\n"
        "                    uint yb = (zb + gy) * P.nx;\n"
        "                    for (uint gx = x0; gx <= x1; gx++) {\n"
        "                        uint cid = yb + gx;\n"
        "                        uint s = cr[2ul * cid];\n"
        "                        uint e = cr[2ul * cid + 1ul];\n"
        "                        if (s > e || e > P.n) {\n"
        "                            if (sgl == 0u) record_err(err_buf, 2u);\n"
        "                            continue;\n"
        "                        }\n"
        "                        for (uint jb = s; jb < e; jb += 32u) {\n"
        "                            uint j = jb + sgl;\n"
        "                            bool hit = false, use_w = false;\n"
        "                            float wj_l = 0.0f;\n"
        "                            if (j < e) {\n"
        "                                float4 pj = ld_f4(pos_mass, j, al_pos);\n"
        "                                float3 d = pi.xyz - pj.xyz;\n"
        "                                float r2 = dot(d, d);\n"
        "                                if (r2 < P.h2) {\n"
        "                                    hit = true;\n"
        "                                    float rj = rho[j];\n"
        "                                    if (rj > 0.0f && pj.w > 0.0f && (P.mode != 2u || j != i)) {\n"
        "                                        float q = sqrt(r2) * P.inv_h;\n"
        "                                        float w = eval_w_unscaled(q, P.kernel_id) * P.sigma3;\n"
        "                                        wj_l = (P.mode == 2u)\n"
        "                                            ? (P.xsph_eps * ((2.0f * pj.w) / (ri + rj)) * w)\n"
        "                                            : ((pj.w / rj) * w);\n"
        "                                        use_w = true;\n"
        "                                    }\n"
        "                                }\n"
        "                            }\n"
        "                            uint hmask = uint((simd_vote::vote_t)simd_ballot(hit));\n"
        "                            ncnt += popcount(hmask);\n"
        "                            uint wmask = uint((simd_vote::vote_t)simd_ballot(use_w));\n"
        "                            while (wmask != 0u) {\n"
        "                                uint b = ctz(wmask);\n"
        "                                wmask &= (wmask - 1u);\n"
        "                                float wf = simd_broadcast(wj_l, b);\n"
        "                                w_sum += wf;\n"
        "                                ulong j_base = ulong(jb + b) * ulong(K);\n"
        "                                if (P.mode == 2u) {\n"
        "                                    if (v0) a0 = fma(wf, attr_in[j_base + c_0] - ai0, a0);\n"
        "                                    if (v1) a1 = fma(wf, attr_in[j_base + c_1] - ai1, a1);\n"
        "                                    if (v2) a2 = fma(wf, attr_in[j_base + c_2] - ai2, a2);\n"
        "                                    if (v3) a3 = fma(wf, attr_in[j_base + c_3] - ai3, a3);\n"
        "                                } else {\n"
        "                                    if (v0) a0 = fma(wf, attr_in[j_base + c_0], a0);\n"
        "                                    if (v1) a1 = fma(wf, attr_in[j_base + c_1], a1);\n"
        "                                    if (v2) a2 = fma(wf, attr_in[j_base + c_2], a2);\n"
        "                                    if (v3) a3 = fma(wf, attr_in[j_base + c_3], a3);\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            float o0 = a0, o1 = a1, o2 = a2, o3 = a3;\n"
        "            if (P.mode == 2u) {\n"
        "                o0 = ai0 + a0; o1 = ai1 + a1; o2 = ai2 + a2; o3 = ai3 + a3;\n"
        "            } else if (P.mode == 1u) {\n"
        "                float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;\n"
        "                o0 *= inv_w; o1 *= inv_w; o2 *= inv_w; o3 *= inv_w;\n"
        "            }\n"
        "            bool onf = (v0 && !isfinite(o0)) || (v1 && !isfinite(o1)) ||\n"
        "                       (v2 && !isfinite(o2)) || (v3 && !isfinite(o3));\n"
        "            if (simd_any(onf) && sgl == 0u) record_err(err_buf, 1u);\n"
        "            if (v0) attr_out[i_base + c_0] = o0;\n"
        "            if (v1) attr_out[i_base + c_1] = o1;\n"
        "            if (v2) attr_out[i_base + c_2] = o2;\n"
        "            if (v3) attr_out[i_base + c_3] = o3;\n"
        "            if (c0 == 0u && P.has_ncnt != 0u && sgl == 0u) ncnt_out[i] = ncnt;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1 thread per particle query kernel for small K (K < 8)\n"
        "kernel void sph_query_small_f32(\n"
        "    device const float *pos_mass [[buffer(0)]],\n"
        "    device const float *rho [[buffer(1)]],\n"
        "    device const float *attr_in [[buffer(2)]],\n"
        "    device const uint *cr [[buffer(3)]],\n"
        "    device float *attr_out [[buffer(4)]],\n"
        "    device uint *ncnt_out [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]],\n"
        "    constant QueryP &P [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.p_count) return;\n"
        "    uint i = P.p_start + gid;\n"
        "    uint K = P.k;\n"
        "    bool al_pos = (P.align_mask & 1u) != 0u;\n"
        "    float4 pi = ld_f4(pos_mass, i, al_pos);\n"
        "    float ri = rho[i];\n"
        "    ulong i_base = ulong(i) * ulong(K);\n"
        "    bool nf = !isfinite(pi.x) || !isfinite(pi.y) || !isfinite(pi.z) ||\n"
        "              !isfinite(pi.w) || !isfinite(ri);\n"
        "    float ai[8];\n"
        "    float acc[8];\n"
        "    for (uint c = 0u; c < K; c++) {\n"
        "        ai[c] = attr_in[i_base + c];\n"
        "        if (!isfinite(ai[c])) nf = true;\n"
        "        acc[c] = 0.0f;\n"
        "    }\n"
        "    if (nf) {\n"
        "        record_err(err_buf, 1u);\n"
        "        for (uint c = 0u; c < K; c++) attr_out[i_base + c] = NAN;\n"
        "        if (P.has_ncnt != 0u) ncnt_out[i] = 0u;\n"
        "        return;\n"
        "    }\n"
        "    if (!(pi.w > 0.0f) || !(ri > 0.0f)) {\n"
        "        record_err(err_buf, 2u);\n"
        "        for (uint c = 0u; c < K; c++) attr_out[i_base + c] = 0.0f;\n"
        "        if (P.has_ncnt != 0u) ncnt_out[i] = 0u;\n"
        "        return;\n"
        "    }\n"
        "    uint3 cc = cell_coords(pi.xyz, float3(P.ox, P.oy, P.oz), P.inv_cs,\n"
        "                           uint3(P.nx, P.ny, P.nz));\n"
        "    uint x0 = cc.x > 0u ? cc.x - 1u : 0u;\n"
        "    uint x1 = min(cc.x + 1u, P.nx - 1u);\n"
        "    uint y0 = cc.y > 0u ? cc.y - 1u : 0u;\n"
        "    uint y1 = min(cc.y + 1u, P.ny - 1u);\n"
        "    uint z0 = cc.z > 0u ? cc.z - 1u : 0u;\n"
        "    uint z1 = min(cc.z + 1u, P.nz - 1u);\n"
        "    float w_sum = 0.0f;\n"
        "    uint ncnt = 0u;\n"
        "    for (uint gz = z0; gz <= z1; gz++) {\n"
        "        uint zb = gz * P.ny;\n"
        "        for (uint gy = y0; gy <= y1; gy++) {\n"
        "            uint yb = (zb + gy) * P.nx;\n"
        "            for (uint gx = x0; gx <= x1; gx++) {\n"
        "                uint cid = yb + gx;\n"
        "                uint s = cr[2ul * cid];\n"
        "                uint e = cr[2ul * cid + 1ul];\n"
        "                if (s > e || e > P.n) { record_err(err_buf, 2u); continue; }\n"
        "                for (uint j = s; j < e; j++) {\n"
        "                    float4 pj = ld_f4(pos_mass, j, al_pos);\n"
        "                    float3 d = pi.xyz - pj.xyz;\n"
        "                    float r2 = dot(d, d);\n"
        "                    if (r2 >= P.h2) continue;\n"
        "                    ncnt++;\n"
        "                    if (P.mode == 2u && j == i) continue;\n"
        "                    float rj = rho[j];\n"
        "                    if (!(rj > 0.0f) || !(pj.w > 0.0f)) continue;\n"
        "                    float q = sqrt(r2) * P.inv_h;\n"
        "                    float w = eval_w_unscaled(q, P.kernel_id) * P.sigma3;\n"
        "                    ulong j_base = ulong(j) * ulong(K);\n"
        "                    if (P.mode == 2u) {\n"
        "                        float wf = P.xsph_eps * ((2.0f * pj.w) / (ri + rj)) * w;\n"
        "                        for (uint c = 0u; c < K; c++) acc[c] = fma(wf, attr_in[j_base + c] - ai[c], acc[c]);\n"
        "                    } else {\n"
        "                        float wf = (pj.w / rj) * w;\n"
        "                        w_sum += wf;\n"
        "                        for (uint c = 0u; c < K; c++) acc[c] = fma(wf, attr_in[j_base + c], acc[c]);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;\n"
        "    for (uint c = 0u; c < K; c++) {\n"
        "        float v = (P.mode == 2u) ? (ai[c] + acc[c]) : ((P.mode == 1u) ? (acc[c] * inv_w) : acc[c]);\n"
        "        if (!isfinite(v)) record_err(err_buf, 1u);\n"
        "        attr_out[i_base + c] = v;\n"
        "    }\n"
        "    if (P.has_ncnt != 0u) ncnt_out[i] = ncnt;\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Per-Device Cached Runtime-Compiled Metal Library & PSOs (MTLMathModeSafe)
// ---------------------------------------------------------------------------

typedef struct sph_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> finalize_summary;
    id<MTLComputePipelineState> hash_morton;
    id<MTLComputePipelineState> radix_hist_4k;
    id<MTLComputePipelineState> radix_scan_chunks;
    id<MTLComputePipelineState> radix_scan_global;
    id<MTLComputePipelineState> radix_scatter_4k_kv;
    id<MTLComputePipelineState> reorder_cells;
    id<MTLComputePipelineState> check_cells;
    id<MTLComputePipelineState> density;
    id<MTLComputePipelineState> normals;
    id<MTLComputePipelineState> forces;
    id<MTLComputePipelineState> integrate;
    id<MTLComputePipelineState> vel_add;
    id<MTLComputePipelineState> scatter_out;
    id<MTLComputePipelineState> dfsph_init_all;
    id<MTLComputePipelineState> dfsph_arm_phase;
    id<MTLComputePipelineState> dfsph_accum_substep;
    id<MTLComputePipelineState> dfsph_density_alpha;
    id<MTLComputePipelineState> dfsph_compute_k;
    id<MTLComputePipelineState> dfsph_eval_stop;
    id<MTLComputePipelineState> dfsph_eval_final;
    id<MTLComputePipelineState> dfsph_apply_k;
    id<MTLComputePipelineState> query_sg;
    id<MTLComputePipelineState> query_small;
} sph_gpu_cache;

static pthread_mutex_t g_sph_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static sph_gpu_cache *g_sph_caches[8];
static int g_sph_cache_count = 0;

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "missing Metal function %s", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "PSO %s failed: %s", name.UTF8String,
                     err != nil ? err.localizedDescription.UTF8String : "?");
        }
        return nil;
    }
    return pso;
}

static void free_sph_cache(sph_gpu_cache *c)
{
    if (c == NULL) return;
    c->dev = nil;
    c->lib = nil;
    c->ro_dummy = nil;
    c->zero_u32 = nil;
    c->finalize_summary = nil;
    c->hash_morton = nil;
    c->radix_hist_4k = nil;
    c->radix_scan_chunks = nil;
    c->radix_scan_global = nil;
    c->radix_scatter_4k_kv = nil;
    c->reorder_cells = nil;
    c->check_cells = nil;
    c->density = nil;
    c->normals = nil;
    c->forces = nil;
    c->integrate = nil;
    c->vel_add = nil;
    c->scatter_out = nil;
    c->dfsph_init_all = nil;
    c->dfsph_arm_phase = nil;
    c->dfsph_accum_substep = nil;
    c->dfsph_density_alpha = nil;
    c->dfsph_compute_k = nil;
    c->dfsph_eval_stop = nil;
    c->dfsph_eval_final = nil;
    c->dfsph_apply_k = nil;
    c->query_sg = nil;
    c->query_small = nil;
    free(c);
}

static sph_gpu_cache *get_sph_gpu_cache(id<MTLDevice> dev, char *msg,
                                        size_t msz)
{
    pthread_mutex_lock(&g_sph_cache_lock);
    for (int i = 0; i < g_sph_cache_count; i++) {
        if (g_sph_caches[i]->dev == dev) {
            sph_gpu_cache *res = g_sph_caches[i];
            pthread_mutex_unlock(&g_sph_cache_lock);
            return res;
        }
    }
    pthread_mutex_unlock(&g_sph_cache_lock);

    @autoreleasepool {
        NSString *src = [sph_metal_source_part1()
            stringByAppendingString:sph_metal_source_part2()];
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if ([opts respondsToSelector:@selector(setMathMode:)]) {
            opts.mathMode = MTLMathModeSafe;
        }
#else
        opts.fastMathEnabled = NO;
#endif
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                               options:opts
                                                 error:&err];
        if (lib == nil) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "Metal SPH compile failed: %s",
                         err != nil ? err.localizedDescription.UTF8String : "?");
            }
            return NULL;
        }
        sph_gpu_cache *c = (sph_gpu_cache *)calloc(1u, sizeof(sph_gpu_cache));
        if (c == NULL) return NULL;
        c->dev = dev;
        c->lib = lib;
        c->ro_dummy = [dev newBufferWithLength:256u
                                       options:MTLResourceStorageModePrivate];
        c->zero_u32 = make_pso(dev, lib, @"sph_zero_u32", msg, msz);
        c->finalize_summary =
            make_pso(dev, lib, @"sph_finalize_summary", msg, msz);
        c->hash_morton = make_pso(dev, lib, @"sph_hash_morton_f32", msg, msz);
        c->radix_hist_4k = make_pso(dev, lib, @"sph_radix_hist_4k", msg, msz);
        c->radix_scan_chunks =
            make_pso(dev, lib, @"sph_radix_scan_chunks", msg, msz);
        c->radix_scan_global =
            make_pso(dev, lib, @"sph_radix_scan_global", msg, msz);
        c->radix_scatter_4k_kv =
            make_pso(dev, lib, @"sph_radix_scatter_4k_kv", msg, msz);
        c->reorder_cells =
            make_pso(dev, lib, @"sph_reorder_cells_f32", msg, msz);
        c->check_cells = make_pso(dev, lib, @"sph_check_cells_u32", msg, msz);
        c->density = make_pso(dev, lib, @"sph_density_f32", msg, msz);
        c->normals = make_pso(dev, lib, @"sph_normals_f32", msg, msz);
        c->forces = make_pso(dev, lib, @"sph_forces_f32", msg, msz);
        c->integrate = make_pso(dev, lib, @"sph_integrate_f32", msg, msz);
        c->vel_add = make_pso(dev, lib, @"sph_vel_add_f32", msg, msz);
        c->scatter_out = make_pso(dev, lib, @"sph_scatter_out_f32", msg, msz);
        c->dfsph_init_all = make_pso(dev, lib, @"sph_dfsph_init_all", msg, msz);
        c->dfsph_arm_phase =
            make_pso(dev, lib, @"sph_dfsph_arm_phase", msg, msz);
        c->dfsph_accum_substep =
            make_pso(dev, lib, @"sph_dfsph_accum_substep", msg, msz);
        c->dfsph_density_alpha =
            make_pso(dev, lib, @"sph_dfsph_density_alpha_f32", msg, msz);
        c->dfsph_compute_k =
            make_pso(dev, lib, @"sph_dfsph_compute_k_f32", msg, msz);
        c->dfsph_eval_stop =
            make_pso(dev, lib, @"sph_dfsph_eval_stop_f32", msg, msz);
        c->dfsph_eval_final =
            make_pso(dev, lib, @"sph_dfsph_eval_final_f32", msg, msz);
        c->dfsph_apply_k =
            make_pso(dev, lib, @"sph_dfsph_apply_k_f32", msg, msz);
        c->query_sg = make_pso(dev, lib, @"sph_query_sg_f32", msg, msz);
        c->query_small = make_pso(dev, lib, @"sph_query_small_f32", msg, msz);

        if (c->ro_dummy == nil || c->zero_u32 == nil ||
            c->finalize_summary == nil || c->hash_morton == nil ||
            c->radix_hist_4k == nil || c->radix_scan_chunks == nil ||
            c->radix_scan_global == nil || c->radix_scatter_4k_kv == nil ||
            c->reorder_cells == nil || c->check_cells == nil ||
            c->density == nil || c->normals == nil || c->forces == nil ||
            c->integrate == nil || c->vel_add == nil || c->scatter_out == nil ||
            c->dfsph_init_all == nil || c->dfsph_arm_phase == nil ||
            c->dfsph_accum_substep == nil || c->dfsph_density_alpha == nil ||
            c->dfsph_compute_k == nil || c->dfsph_eval_stop == nil ||
            c->dfsph_eval_final == nil || c->dfsph_apply_k == nil ||
            c->query_sg == nil || c->query_small == nil) {
            free_sph_cache(c);
            return NULL;
        }

        pthread_mutex_lock(&g_sph_cache_lock);
        for (int i = 0; i < g_sph_cache_count; i++) {
            if (g_sph_caches[i]->dev == dev) {
                sph_gpu_cache *ex = g_sph_caches[i];
                pthread_mutex_unlock(&g_sph_cache_lock);
                free_sph_cache(c);
                return ex;
            }
        }
        if (g_sph_cache_count < 8) {
            g_sph_caches[g_sph_cache_count++] = c;
        }
        pthread_mutex_unlock(&g_sph_cache_lock);
        return c;
    }
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers)
// ---------------------------------------------------------------------------

enum {
    SPH_SC_PRIV_ERR = 0,
    SPH_SC_PRIV_SINK = 1,
    SPH_SC_PRIV_K0 = 2,
    SPH_SC_PRIV_K1 = 3,
    SPH_SC_PRIV_V0 = 4,
    SPH_SC_PRIV_V1 = 5,
    SPH_SC_PRIV_TH = 6,
    SPH_SC_PRIV_CS = 7,
    SPH_SC_PRIV_POS_A = 8,
    SPH_SC_PRIV_POS_B = 9,
    SPH_SC_PRIV_VEL_A = 10,
    SPH_SC_PRIV_VEL_B = 11,
    SPH_SC_PRIV_ACC = 12,
    SPH_SC_PRIV_NRM = 13,
    SPH_SC_PRIV_RHO = 14,
    SPH_SC_PRIV_PRES_INVD = 15,
    SPH_SC_PRIV_ID_A = 16,
    SPH_SC_PRIV_ID_B = 17,
    SPH_SC_PRIV_CR = 18,
    SPH_SC_PRIV_KBUF = 19,
    SPH_SC_PRIV_PMAX = 20,
    SPH_SC_PRIV_DST = 21,
    SPH_SC_PRIV_IND = 22,
    SPH_SC_PRIV_COUNT = 23
};

enum {
    SPH_SC_SH_STAT = 0, // [0..15]: float4 summary, [16..31]: uint4 exact counts
    SPH_SC_SH_NRM = 1,  // shared normals buffer for HETERO surface tension
    SPH_SC_SH_COUNT = 2
};

@interface BmSphScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SPH_SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SPH_SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmSphScratch
- (void)dealloc
{
    for (int i = 0; i < SPH_SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SPH_SC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmSphScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_sh(BmSphScratch *sc, id<MTLDevice> dev, int slot,
                     size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_sh[slot] == nil || sc->_sh[slot].length < need) {
        sc->_sh[slot] =
            [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    }
    return sc->_sh[slot] != nil;
}

@interface BmSphScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmSphScratch *> *_slots;
}
- (BmSphScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmSphScratch *)sc;
@end

@implementation BmSphScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc { pthread_mutex_destroy(&_lock); }
- (BmSphScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmSphScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmSphScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmSphScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmSphScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle Lifecycle & P-State-Resilient Adaptive BM_SPH_HETERO Tracker
// ---------------------------------------------------------------------------

enum {
    SPH_OP_DENSITY = 0,
    SPH_OP_NORMALS = 1,
    SPH_OP_FORCES = 2,
    SPH_OP_QUERY = 3,
    SPH_OP_COUNT = 4
};

typedef struct sph_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    uint32_t wake_cnt;
    uint32_t imbal_cnt;
    uint64_t last_end_ns;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} sph_hetero_state;

struct bm_gpu_sph {
    bm_sph_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    sph_gpu_cache *cache;
    BmSphScratch *sync_scratch;
    BmSphScratchPool *encode_pool;
    float user_split_frac;
    sph_hetero_state hetero[SPH_OP_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_sph *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + SPH_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_sph *eng,
                                        id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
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

static bm_status summary_err_to_status(float err_code)
{
    if (err_code == 1.0f) return BM_ERR_NONFINITE;
    if (err_code == 2.0f) return BM_ERR_RANGE;
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * SPH_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else if (cur >= *slot) {
        *slot = SPH_HETERO_RATE_WEIGHT * cur +
                (1.0 - SPH_HETERO_RATE_WEIGHT) * (*slot);
    } else {
        *slot = 0.20 * cur + 0.80 * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > SPH_HETERO_OH_CAP_NS) ns = SPH_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_sph *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    sph_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return 0;
    if (tr->calls < 2u) return 0;
    if (tr->calls < 2u + SPH_HETERO_CAL_CALLS) return 1;
    const uint64_t now = bm_cpu_now_ns();
    if (tr->last_end_ns > 0ull && now > tr->last_end_ns + 20000000ull) {
        tr->wake_cnt = 4u;
        tr->recal = 0u;
        return 0;
    }
    return tr->recal != 0u ? 1 : 0;
}

static void hetero_record_cpu_fallback(bm_gpu_sph *eng, int op, uint64_t key,
                                       double init_frac)
{
    if (eng->user_split_frac > 0.0f) return;
    sph_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    tr->calls++;
    tr->last_end_ns = bm_cpu_now_ns();
    if ((tr->calls & 63u) == 0u) {
        tr->gpu_rate = 0.0;
        tr->gpu_frac = init_frac;
        tr->recal = 1u;
    } else {
        tr->gpu_frac = 0.0;
        tr->recal = 0u;
    }
}

static double hetero_choose_frac(bm_gpu_sph *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    sph_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->recal != 0u && tr->gpu_frac <= 0.0) {
        tr->gpu_frac = SPH_HETERO_MIN_FRAC;
        return SPH_HETERO_MIN_FRAC;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        if (tr->recal != 0u && tr->gpu_frac < init_frac * 0.65 &&
            total_work / tr->cpu_rate > tr->gpu_launch_ns * 1.5) {
            return init_frac;
        }
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (f <= 0.0) {
            if (tr->recal != 0u) return SPH_HETERO_MIN_FRAC;
            return 0.0;
        }
        if (f < SPH_HETERO_MIN_FRAC) f = SPH_HETERO_MIN_FRAC;
        if (f > SPH_HETERO_MAX_FRAC) f = SPH_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= SPH_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
        return tr->gpu_frac;
    }
    return tr->gpu_frac > 0.0 ? tr->gpu_frac : init_frac;
}

static uint64_t measure_gpu_launch_ns(id<MTLCommandBuffer> cb, uint64_t wall,
                                      uint64_t gns, uint64_t cpu_ns)
{
    if (wall > cpu_ns + 5000ull && wall > gns) return wall - gns;
    if (cb.GPUStartTime > cb.kernelStartTime && cb.kernelStartTime > 0.0) {
        const double d = (cb.GPUStartTime - cb.kernelStartTime) * 1e9;
        if (d > 0.0 && d < (double)SPH_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 20000ull;
}

static void hetero_record(bm_gpu_sph *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns, uint64_t wall_ns,
                          uint64_t end_ns, int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    sph_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    int need_recal = 0;
    if (used_wait_ts && gpu_ns > 0ull) {
        const double prev_gr = tr->gpu_rate;
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
        if (prev_gr > 0.0 && tr->gpu_rate > prev_gr * SPH_HETERO_SNAP_RATIO) {
            need_recal = 1;
        }
        tr->imbal_cnt = 0u;
    } else if (wall_ns > 0ull && cpu_ns > 0ull) {
        const uint64_t wait_ns = (wall_ns > cpu_ns) ? (wall_ns - cpu_ns) : 0ull;
        if (wait_ns * 3ull > cpu_ns && wall_ns > 150000ull &&
            tr->gpu_frac > SPH_HETERO_MIN_FRAC + 0.03) {
            tr->imbal_cnt++;
            if (tr->imbal_cnt >= 3u) {
                need_recal = 1;
                tr->imbal_cnt = 0u;
            }
        } else {
            tr->imbal_cnt = 0u;
        }
    }
    if (tr->wake_cnt > 0u) {
        tr->wake_cnt--;
        if (tr->wake_cnt == 0u) need_recal = 1;
    }
    tr->last_end_ns = end_ns;
    tr->calls++;
    tr->recal = (need_recal || tr->calls == 8u || tr->calls == 16u ||
                 (tr->calls > 0u && (tr->calls & 63u) == 0u))
                    ? 1u
                    : 0u;
}

static uint32_t compute_aligned_gpu_count(uint32_t total, uint64_t align,
                                          double frac)
{
    if (align == 0ull) align = 1ull;
    if ((uint64_t)total < 2ull * align) return total;
    const uint64_t max_gpu = (((uint64_t)total - align) / align) * align;
    if (max_gpu < align) return total;
    uint64_t g = f64_to_u64_nearest((double)total * frac);
    g = ((g + align / 2ull) / align) * align;
    if (g < align) g = align;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

static bm_sph_mode resolve_mode(bm_gpu_sph *eng, int any_priv, uint64_t work,
                                uint64_t min_gpu_work)
{
    if (eng->mode == BM_SPH_CPU) return BM_SPH_CPU;
    if (eng->mode == BM_SPH_GPU) return BM_SPH_GPU;
    if (eng->mode == BM_SPH_HETERO) return BM_SPH_HETERO;
    if (any_priv) return BM_SPH_GPU;
    if (work < min_gpu_work) return BM_SPH_CPU;
    return BM_SPH_GPU;
}

// Thread count for a call AUTO resolved to the CPU: one thread for the operations
// that hold at one thread and only for the rows this branch moved there. Below
// main's cut the caller's own count is kept and the call is the old path.
static uint32_t auto_cpu_threads(bm_gpu_sph *eng, int hint, uint64_t work,
                                 uint32_t requested)
{
    if (hint && eng->mode == BM_SPH_AUTO && work >= SPH_AUTO_ONE_THREAD_WORK)
        return 1u;
    return requested;
}

bm_status bm_gpu_sph_create(void *device, void *queue, bm_sph_mode mode,
                            bm_gpu_sph **out, char *message,
                            size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_sph_create arguments");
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
        if (dev == nil && q != nil) dev = q.device;
        if (dev == nil) dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "failed to create MTLCommandQueue");
            return BM_ERR_METAL;
        }
        sph_gpu_cache *cache = get_sph_gpu_cache(dev, message, message_size);
        if (cache == NULL) return BM_ERR_METAL;
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmSphScratch *sync_sc = [[BmSphScratch alloc] init];
        BmSphScratchPool *pool = [[BmSphScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_sph *eng = (bm_gpu_sph *)calloc(1u, sizeof(bm_gpu_sph));
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->signal = 0ull;
        eng->cache = cache;
        eng->sync_scratch = sync_sc;
        eng->encode_pool = pool;
        eng->user_split_frac = 0.0f;
        pthread_mutex_init(&eng->lock, NULL);
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_sph_free(bm_gpu_sph *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_sph_set_split(bm_gpu_sph *ctx, float gpu_frac)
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

// ---------------------------------------------------------------------------
// Internal Single-CB Encoding Helpers (Pre-Allocate ALL Scratch First!)
// ---------------------------------------------------------------------------

static bm_status encode_zero_err(sph_gpu_cache *c, id<MTLCommandBuffer> cb,
                                 BmSphScratch *sc)
{
    if (!check_tg_fit(c->zero_u32, 32u)) return BM_ERR_UNSUPPORTED;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    uint32_t one = 1u;
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:0u];
    [enc setBytes:&one length:sizeof one atIndex:1u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_finalize_summary(sph_gpu_cache *c,
                                         id<MTLCommandBuffer> cb,
                                         BmSphScratch *sc,
                                         id<MTLBuffer> sum_buf, size_t sum_off,
                                         id<MTLBuffer> cnt_buf, size_t cnt_off,
                                         uint32_t count, uint32_t is_dfsph)
{
    if (!check_tg_fit(c->finalize_summary, 1u)) return BM_ERR_UNSUPPORTED;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    gpu_sph_sum_p sp = {count, is_dfsph, 0u, 0u};
    [enc setComputePipelineState:c->finalize_summary];
    [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:0u];
    [enc setBuffer:(is_dfsph != 0u ? sc->_priv[SPH_SC_PRIV_DST] : c->ro_dummy)
            offset:0u
           atIndex:1u];
    [enc setBuffer:(sum_buf != nil ? sum_buf : sc->_priv[SPH_SC_PRIV_SINK])
            offset:(sum_buf != nil ? sum_off : 0u)
           atIndex:2u];
    [enc setBuffer:(cnt_buf != nil ? cnt_buf : sc->_priv[SPH_SC_PRIV_SINK])
            offset:(cnt_buf != nil ? cnt_off : 0u)
           atIndex:3u];
    [enc setBytes:&sp length:sizeof sp atIndex:4u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static int prealloc_grid_scratch(BmSphScratch *sc, id<MTLDevice> dev,
                                 uint32_t n)
{
    const uint32_t num_tiles = (n + 4095u) / 4096u;
    const uint32_t tpc = (num_tiles + 63u) / 64u > 0u ? (num_tiles + 63u) / 64u
                                                      : 1u;
    const uint32_t nchunks = (num_tiles + tpc - 1u) / tpc;
    const size_t kv_b = (size_t)n * 4u;
    const size_t th_b = (size_t)num_tiles * 256u * 4u;
    const size_t cs_b = (size_t)nchunks * 256u * 4u;
    return ensure_priv(sc, dev, SPH_SC_PRIV_ERR, 64u) &&
           ensure_priv(sc, dev, SPH_SC_PRIV_SINK, 256u) &&
           ensure_priv(sc, dev, SPH_SC_PRIV_K0, kv_b) &&
           ensure_priv(sc, dev, SPH_SC_PRIV_K1, kv_b) &&
           ensure_priv(sc, dev, SPH_SC_PRIV_V0, kv_b) &&
           ensure_priv(sc, dev, SPH_SC_PRIV_V1, kv_b) &&
           ensure_priv(sc, dev, SPH_SC_PRIV_TH, th_b) &&
           ensure_priv(sc, dev, SPH_SC_PRIV_CS, cs_b);
}

static int check_grid_psos(sph_gpu_cache *c)
{
    return check_tg_fit(c->zero_u32, 256u) &&
           check_tg_fit(c->hash_morton, 256u) &&
           check_tg_fit(c->radix_hist_4k, 256u) &&
           check_tg_fit(c->radix_scan_chunks, 256u) &&
           check_tg_fit(c->radix_scan_global, 256u) &&
           check_tg_fit(c->radix_scatter_4k_kv, 512u) &&
           check_tg_fit(c->reorder_cells, 256u);
}

// Encodes Morton hash + radix sort + cell_ranges zero + reorder inside enc.
static void encode_grid_into_enc(
    sph_gpu_cache *c, id<MTLComputeCommandEncoder> enc, BmSphScratch *sc,
    uint32_t n, const bm_sph_grid_desc *g, float eff_cs, id<MTLBuffer> pos_in,
    size_t pos_in_off, id<MTLBuffer> vel_in, size_t vel_in_off,
    id<MTLBuffer> orig_in, size_t orig_in_off, id<MTLBuffer> pos_out,
    size_t pos_out_off, id<MTLBuffer> vel_out, size_t vel_out_off,
    id<MTLBuffer> orig_out, size_t orig_out_off, id<MTLBuffer> cr_out,
    size_t cr_out_off)
{
    const uint32_t nx = g->nx, ny = g->ny, nz = g->nz;
    const uint32_t ncells = nx * ny * nz;
    const uint32_t num_tiles = (n + 4095u) / 4096u;
    const uint32_t tpc = (num_tiles + 63u) / 64u > 0u ? (num_tiles + 63u) / 64u
                                                      : 1u;
    const uint32_t nchunks = (num_tiles + tpc - 1u) / tpc;
    const uint32_t n_passes = grid_radix_passes(nx, ny, nz);

    // 1. Morton hash + finiteness/mass validation
    gpu_sph_hash_p hp;
    memset(&hp, 0, sizeof hp);
    hp.n = n;
    hp.nx = nx;
    hp.ny = ny;
    hp.nz = nz;
    hp.has_vel = vel_in != nil ? 1u : 0u;
    hp.align_mask = ((pos_in_off & 15u) == 0u ? 1u : 0u) |
                    ((vel_in != nil && (vel_in_off & 15u) == 0u) ? 2u : 0u);
    hp.ox = g->origin_x;
    hp.oy = g->origin_y;
    hp.oz = g->origin_z;
    hp.inv_cs = 1.0f / eff_cs;

    [enc setComputePipelineState:c->hash_morton];
    [enc setBuffer:pos_in offset:pos_in_off atIndex:0u];
    [enc setBuffer:(vel_in != nil ? vel_in : c->ro_dummy)
            offset:(vel_in != nil ? vel_in_off : 0u)
           atIndex:1u];
    [enc setBuffer:sc->_priv[SPH_SC_PRIV_K0] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:3u];
    [enc setBytes:&hp length:sizeof hp atIndex:4u];
    [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // 2. Multi-pass 8-bit LSD radix sort on 30-bit Morton keys
    id<MTLBuffer> cur_k = sc->_priv[SPH_SC_PRIV_K0];
    id<MTLBuffer> nxt_k = sc->_priv[SPH_SC_PRIV_K1];
    id<MTLBuffer> cur_v = sc->_priv[SPH_SC_PRIV_V0];
    id<MTLBuffer> nxt_v = sc->_priv[SPH_SC_PRIV_V1];

    for (uint32_t pass = 0u; pass < n_passes; pass++) {
        gpu_sph_radix_p rp = {n, pass * 8u, num_tiles, tpc, nchunks,
                              pass == 0u ? 1u : 0u, 0u, 0u};

        [enc setComputePipelineState:c->radix_hist_4k];
        [enc setBuffer:cur_k offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_TH] offset:0u atIndex:1u];
        [enc setBytes:&rp length:sizeof rp atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->radix_scan_chunks];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_TH] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_CS] offset:0u atIndex:1u];
        [enc setBytes:&rp length:sizeof rp atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(nchunks, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->radix_scan_global];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_CS] offset:0u atIndex:0u];
        [enc setBytes:&rp length:sizeof rp atIndex:1u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->radix_scatter_4k_kv];
        [enc setBuffer:cur_k offset:0u atIndex:0u];
        [enc setBuffer:nxt_k offset:0u atIndex:1u];
        [enc setBuffer:cur_v offset:0u atIndex:2u];
        [enc setBuffer:nxt_v offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_TH] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_CS] offset:0u atIndex:5u];
        [enc setBytes:&rp length:sizeof rp atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(512u, 1u, 1u)];

        id<MTLBuffer> tk = cur_k;
        cur_k = nxt_k;
        nxt_k = tk;
        id<MTLBuffer> tv = cur_v;
        cur_v = nxt_v;
        nxt_v = tv;
    }

    // 3. Zero cell_ranges (2 * ncells uints)
    const uint32_t cr_u32 = ncells * 2u;
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:cr_out offset:cr_out_off atIndex:0u];
    [enc setBytes:&cr_u32 length:sizeof cr_u32 atIndex:1u];
    [enc dispatchThreads:MTLSizeMake(cr_u32, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // 4. Fused reorder + cell_ranges write
    gpu_sph_reorder_p rop;
    memset(&rop, 0, sizeof rop);
    rop.n = n;
    rop.nx = nx;
    rop.ny = ny;
    rop.has_vel = (vel_in != nil && vel_out != nil) ? 1u : 0u;
    rop.has_orig_in = orig_in != nil ? 1u : 0u;
    rop.has_orig_out = orig_out != nil ? 1u : 0u;
    rop.align_mask = ((pos_in_off & 15u) == 0u ? 1u : 0u) |
                     ((vel_in != nil && (vel_in_off & 15u) == 0u) ? 2u : 0u) |
                     ((pos_out_off & 15u) == 0u ? 4u : 0u) |
                     ((vel_out != nil && (vel_out_off & 15u) == 0u) ? 8u : 0u);

    [enc setComputePipelineState:c->reorder_cells];
    [enc setBuffer:cur_k offset:0u atIndex:0u];
    [enc setBuffer:cur_v offset:0u atIndex:1u];
    [enc setBuffer:pos_in offset:pos_in_off atIndex:2u];
    [enc setBuffer:(vel_in != nil ? vel_in : c->ro_dummy)
            offset:(vel_in != nil ? vel_in_off : 0u)
           atIndex:3u];
    [enc setBuffer:(orig_in != nil ? orig_in : c->ro_dummy)
            offset:(orig_in != nil ? orig_in_off : 0u)
           atIndex:4u];
    [enc setBuffer:pos_out offset:pos_out_off atIndex:5u];
    [enc setBuffer:(vel_out != nil ? vel_out : sc->_priv[SPH_SC_PRIV_SINK])
            offset:(vel_out != nil ? vel_out_off : 0u)
           atIndex:6u];
    [enc setBuffer:(orig_out != nil ? orig_out : sc->_priv[SPH_SC_PRIV_SINK])
            offset:(orig_out != nil ? orig_out_off : 0u)
           atIndex:7u];
    [enc setBuffer:cr_out offset:cr_out_off atIndex:8u];
    [enc setBytes:&rop length:sizeof rop atIndex:9u];
    [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

// 1. Build-grid core encoder
static bm_status encode_build_grid_core(
    bm_gpu_sph *eng, id<MTLCommandBuffer> cb, BmSphScratch *sc,
    id<MTLBuffer> pos_in, size_t pos_in_off, id<MTLBuffer> vel_in,
    size_t vel_in_off, id<MTLBuffer> orig_in, size_t orig_in_off,
    id<MTLBuffer> pos_out, size_t pos_out_off, id<MTLBuffer> vel_out,
    size_t vel_out_off, id<MTLBuffer> orig_out, size_t orig_out_off,
    id<MTLBuffer> cr_out, size_t cr_out_off, id<MTLBuffer> sum_buf,
    size_t sum_off, id<MTLBuffer> cnt_buf, size_t cnt_off,
    const bm_sph_build_grid_params *params)
{
    sph_gpu_cache *c = eng->cache;
    if (!check_grid_psos(c)) return BM_ERR_UNSUPPORTED;
    if (!prealloc_grid_scratch(sc, eng->dev, params->n)) return BM_ERR_METAL;

    bm_status zst = encode_zero_err(c, cb, sc);
    if (zst != BM_OK) return zst;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    encode_grid_into_enc(c, enc, sc, params->n, &params->grid,
                         params->grid.cell_size, pos_in, pos_in_off, vel_in,
                         vel_in_off, orig_in, orig_in_off, pos_out, pos_out_off,
                         vel_out, vel_out_off, orig_out, orig_out_off, cr_out,
                         cr_out_off);
    [enc endEncoding];

    if (sum_buf != nil || cnt_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_buf,
                                       cnt_off, params->n, 0u);
    }
    return BM_OK;
}

// 2. Density + Tait pressure core encoder
static bm_status encode_density_core(
    bm_gpu_sph *eng, id<MTLCommandBuffer> cb, BmSphScratch *sc,
    id<MTLBuffer> pos_buf, size_t pos_off, id<MTLBuffer> cr_buf, size_t cr_off,
    id<MTLBuffer> rho_buf, size_t rho_off, id<MTLBuffer> pres_buf,
    size_t pres_off, id<MTLBuffer> sum_buf, size_t sum_off,
    id<MTLBuffer> cnt_buf, size_t cnt_off, const bm_sph_density_params *params,
    uint32_t p_start, uint32_t p_count, int check_all_cells)
{
    sph_gpu_cache *c = eng->cache;
    if (!check_tg_fit(c->density, 256u) ||
        (check_all_cells && !check_tg_fit(c->check_cells, 256u))) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, eng->dev, SPH_SC_PRIV_ERR, 64u) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_SINK, 256u)) {
        return BM_ERR_METAL;
    }
    bm_status zst = encode_zero_err(c, cb, sc);
    if (zst != BM_OK) return zst;

    const float ecs = eff_cell_size(&params->grid, params->h);
    const float gamma =
        params->gamma == 0.0f ? SPH_DEFAULT_GAMMA : params->gamma;
    const float B = (params->rest_density * params->sound_speed *
                     params->sound_speed) /
                    gamma;

    gpu_sph_density_p dp;
    memset(&dp, 0, sizeof dp);
    dp.n = params->n;
    dp.p_start = p_start;
    dp.p_count = p_count;
    dp.nx = params->grid.nx;
    dp.ny = params->grid.ny;
    dp.nz = params->grid.nz;
    dp.kernel = (uint32_t)params->kernel;
    dp.has_pres = pres_buf != nil ? 1u : 0u;
    dp.allow_neg =
        (params->flags & BM_SPH_FLAG_ALLOW_NEG_PRESSURE) != 0u ? 1u : 0u;
    dp.align_mask = ((pos_off & 15u) == 0u) ? 1u : 0u;
    dp.ox = params->grid.origin_x;
    dp.oy = params->grid.origin_y;
    dp.oz = params->grid.origin_z;
    dp.inv_cs = 1.0f / ecs;
    dp.h2 = params->h * params->h;
    dp.inv_h = 1.0f / params->h;
    dp.sigma3 = kernel_w_sigma(params->h, params->kernel);
    dp.inv_rho0 = 1.0f / params->rest_density;
    dp.B = B;
    dp.gamma = gamma;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    if (check_all_cells) {
        const uint32_t ncells = dp.nx * dp.ny * dp.nz;
        uint32_t cinfo[2] = {ncells, params->n};
        [enc setComputePipelineState:c->check_cells];
        [enc setBuffer:cr_buf offset:cr_off atIndex:0u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:1u];
        [enc setBytes:cinfo length:sizeof cinfo atIndex:2u];
        [enc dispatchThreads:MTLSizeMake(ncells, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    [enc setComputePipelineState:c->density];
    [enc setBuffer:pos_buf offset:pos_off atIndex:0u];
    [enc setBuffer:cr_buf offset:cr_off atIndex:1u];
    [enc setBuffer:rho_buf offset:rho_off atIndex:2u];
    [enc setBuffer:(pres_buf != nil ? pres_buf : sc->_priv[SPH_SC_PRIV_SINK])
            offset:(pres_buf != nil ? pres_off : 0u)
           atIndex:3u];
    [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:4u];
    [enc setBytes:&dp length:sizeof dp atIndex:5u];
    [enc dispatchThreads:MTLSizeMake(p_count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];

    if (sum_buf != nil || cnt_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_buf,
                                       cnt_off, p_count, 0u);
    }
    return BM_OK;
}

// 3a. Akinci color-field normals core encoder
static bm_status encode_normals_core(
    bm_gpu_sph *eng, id<MTLCommandBuffer> cb, BmSphScratch *sc,
    id<MTLBuffer> pos_buf, size_t pos_off, id<MTLBuffer> rho_buf,
    size_t rho_off, id<MTLBuffer> cr_buf, size_t cr_off,
    id<MTLBuffer> nrm_out, size_t nrm_off, id<MTLBuffer> sum_buf,
    size_t sum_off, id<MTLBuffer> cnt_buf, size_t cnt_off,
    const bm_sph_forces_params *params, uint32_t p_start, uint32_t p_count,
    int check_all_cells)
{
    sph_gpu_cache *c = eng->cache;
    if (!check_tg_fit(c->normals, 256u) ||
        (check_all_cells && !check_tg_fit(c->check_cells, 256u))) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, eng->dev, SPH_SC_PRIV_ERR, 64u) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_SINK, 256u)) {
        return BM_ERR_METAL;
    }
    bm_status zst = encode_zero_err(c, cb, sc);
    if (zst != BM_OK) return zst;

    const float ecs = eff_cell_size(&params->grid, params->h);
    gpu_sph_normals_p np;
    memset(&np, 0, sizeof np);
    np.n = params->n;
    np.p_start = p_start;
    np.p_count = p_count;
    np.nx = params->grid.nx;
    np.ny = params->grid.ny;
    np.nz = params->grid.nz;
    np.kernel = (uint32_t)params->kernel;
    np.align_mask = ((pos_off & 15u) == 0u ? 1u : 0u) |
                    ((nrm_off & 15u) == 0u ? 2u : 0u);
    np.ox = params->grid.origin_x;
    np.oy = params->grid.origin_y;
    np.oz = params->grid.origin_z;
    np.inv_cs = 1.0f / ecs;
    np.h = params->h;
    np.h2 = params->h * params->h;
    np.inv_h = 1.0f / params->h;
    np.grad_sigma = kernel_grad_sigma(params->h, params->kernel);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    if (check_all_cells) {
        const uint32_t ncells = np.nx * np.ny * np.nz;
        uint32_t cinfo[2] = {ncells, params->n};
        [enc setComputePipelineState:c->check_cells];
        [enc setBuffer:cr_buf offset:cr_off atIndex:0u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:1u];
        [enc setBytes:cinfo length:sizeof cinfo atIndex:2u];
        [enc dispatchThreads:MTLSizeMake(ncells, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    [enc setComputePipelineState:c->normals];
    [enc setBuffer:pos_buf offset:pos_off atIndex:0u];
    [enc setBuffer:rho_buf offset:rho_off atIndex:1u];
    [enc setBuffer:cr_buf offset:cr_off atIndex:2u];
    [enc setBuffer:nrm_out offset:nrm_off atIndex:3u];
    [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:4u];
    [enc setBytes:&np length:sizeof np atIndex:5u];
    [enc dispatchThreads:MTLSizeMake(p_count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];

    if (sum_buf != nil || cnt_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_buf,
                                       cnt_off, p_count, 0u);
    }
    return BM_OK;
}

// 3b. Symmetric pressure + viscosity + Akinci forces core encoder
static bm_status encode_forces_core(
    bm_gpu_sph *eng, id<MTLCommandBuffer> cb, BmSphScratch *sc,
    id<MTLBuffer> pos_buf, size_t pos_off, id<MTLBuffer> vel_buf,
    size_t vel_off, id<MTLBuffer> rho_buf, size_t rho_off,
    id<MTLBuffer> pres_buf, size_t pres_off, id<MTLBuffer> ext_nrm_buf,
    size_t ext_nrm_off, id<MTLBuffer> cr_buf, size_t cr_off,
    id<MTLBuffer> acc_buf, size_t acc_off, id<MTLBuffer> sum_buf,
    size_t sum_off, id<MTLBuffer> cnt_buf, size_t cnt_off,
    const bm_sph_forces_params *params, uint32_t p_start, uint32_t p_count,
    int check_all_cells)
{
    sph_gpu_cache *c = eng->cache;
    const int need_nrm =
        (params->surface_tension > 0.0f && ext_nrm_buf == nil);
    if (!check_tg_fit(c->forces, 256u) ||
        (need_nrm && !check_tg_fit(c->normals, 256u)) ||
        (check_all_cells && !check_tg_fit(c->check_cells, 256u))) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, eng->dev, SPH_SC_PRIV_ERR, 64u) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_SINK, 256u)) {
        return BM_ERR_METAL;
    }
    if (need_nrm &&
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_NRM, (size_t)params->n * 16u)) {
        return BM_ERR_METAL;
    }
    bm_status zst = encode_zero_err(c, cb, sc);
    if (zst != BM_OK) return zst;

    const float ecs = eff_cell_size(&params->grid, params->h);
    const uint32_t nx = params->grid.nx, ny = params->grid.ny,
                   nz = params->grid.nz;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    if (check_all_cells) {
        const uint32_t ncells = nx * ny * nz;
        uint32_t cinfo[2] = {ncells, params->n};
        [enc setComputePipelineState:c->check_cells];
        [enc setBuffer:cr_buf offset:cr_off atIndex:0u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:1u];
        [enc setBytes:cinfo length:sizeof cinfo atIndex:2u];
        [enc dispatchThreads:MTLSizeMake(ncells, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    id<MTLBuffer> use_nrm = ext_nrm_buf;
    size_t use_nrm_off = ext_nrm_off;
    if (need_nrm) {
        use_nrm = sc->_priv[SPH_SC_PRIV_NRM];
        use_nrm_off = 0u;
        gpu_sph_normals_p np;
        memset(&np, 0, sizeof np);
        np.n = params->n;
        np.p_start = 0u;
        np.p_count = params->n;
        np.nx = nx;
        np.ny = ny;
        np.nz = nz;
        np.kernel = (uint32_t)params->kernel;
        np.align_mask = ((pos_off & 15u) == 0u ? 1u : 0u) | 2u;
        np.ox = params->grid.origin_x;
        np.oy = params->grid.origin_y;
        np.oz = params->grid.origin_z;
        np.inv_cs = 1.0f / ecs;
        np.h = params->h;
        np.h2 = params->h * params->h;
        np.inv_h = 1.0f / params->h;
        np.grad_sigma = kernel_grad_sigma(params->h, params->kernel);

        [enc setComputePipelineState:c->normals];
        [enc setBuffer:pos_buf offset:pos_off atIndex:0u];
        [enc setBuffer:rho_buf offset:rho_off atIndex:1u];
        [enc setBuffer:cr_buf offset:cr_off atIndex:2u];
        [enc setBuffer:use_nrm offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:4u];
        [enc setBytes:&np length:sizeof np atIndex:5u];
        [enc dispatchThreads:MTLSizeMake(params->n, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    gpu_sph_forces_p fp;
    memset(&fp, 0, sizeof fp);
    fp.n = params->n;
    fp.p_start = p_start;
    fp.p_count = p_count;
    fp.nx = nx;
    fp.ny = ny;
    fp.nz = nz;
    fp.kernel = (uint32_t)params->kernel;
    fp.do_pres = pres_buf != nil ? 1u : 0u;
    fp.do_st = (params->surface_tension > 0.0f && use_nrm != nil) ? 1u : 0u;
    fp.align_mask = ((pos_off & 15u) == 0u ? 1u : 0u) |
                    ((vel_off & 15u) == 0u ? 2u : 0u) |
                    ((use_nrm != nil && (use_nrm_off & 15u) == 0u) ? 4u : 0u) |
                    ((acc_off & 15u) == 0u ? 8u : 0u);
    fp.ox = params->grid.origin_x;
    fp.oy = params->grid.origin_y;
    fp.oz = params->grid.origin_z;
    fp.inv_cs = 1.0f / ecs;
    fp.h = params->h;
    fp.h2 = params->h * params->h;
    fp.inv_h = 1.0f / params->h;
    fp.grad_sigma = kernel_grad_sigma(params->h, params->kernel);
    fp.coh_sigma = akinci_coh_sigma(params->h);
    fp.eps_v = 0.01f * params->h * params->h;
    fp.two_rho0 = 2.0f * params->rest_density;
    fp.visc = params->viscosity;
    fp.alpha_ch = params->alpha_visc * params->sound_speed * params->h;
    fp.st_g = params->surface_tension;
    fp.gx = params->gx;
    fp.gy = params->gy;
    fp.gz = params->gz;

    [enc setComputePipelineState:c->forces];
    [enc setBuffer:pos_buf offset:pos_off atIndex:0u];
    [enc setBuffer:vel_buf offset:vel_off atIndex:1u];
    [enc setBuffer:rho_buf offset:rho_off atIndex:2u];
    [enc setBuffer:(pres_buf != nil ? pres_buf : c->ro_dummy)
            offset:(pres_buf != nil ? pres_off : 0u)
           atIndex:3u];
    [enc setBuffer:(use_nrm != nil ? use_nrm : c->ro_dummy)
            offset:(use_nrm != nil ? use_nrm_off : 0u)
           atIndex:4u];
    [enc setBuffer:cr_buf offset:cr_off atIndex:5u];
    [enc setBuffer:acc_buf offset:acc_off atIndex:6u];
    [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:7u];
    [enc setBytes:&fp length:sizeof fp atIndex:8u];
    [enc dispatchThreads:MTLSizeMake(p_count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];

    if (sum_buf != nil || cnt_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_buf,
                                       cnt_off, p_count, 0u);
    }
    return BM_OK;
}

// 4. Single-CB multi-substep WCSPH core encoder
static bm_status encode_wcsph_core(
    bm_gpu_sph *eng, id<MTLCommandBuffer> cb, BmSphScratch *sc,
    id<MTLBuffer> pos_in, size_t pos_in_off, id<MTLBuffer> vel_in,
    size_t vel_in_off, id<MTLBuffer> pos_out, size_t pos_out_off,
    id<MTLBuffer> vel_out, size_t vel_out_off, id<MTLBuffer> rho_out,
    size_t rho_out_off, id<MTLBuffer> orig_out, size_t orig_out_off,
    id<MTLBuffer> sum_buf, size_t sum_off, id<MTLBuffer> cnt_buf,
    size_t cnt_off, const bm_sph_wcsph_params *params)
{
    sph_gpu_cache *c = eng->cache;
    const uint32_t n = params->n;
    const uint32_t ncells = params->grid.nx * params->grid.ny * params->grid.nz;
    const int need_nrm = (params->surface_tension > 0.0f);

    if (!check_grid_psos(c) || !check_tg_fit(c->density, 256u) ||
        (need_nrm && !check_tg_fit(c->normals, 256u)) ||
        !check_tg_fit(c->forces, 256u) || !check_tg_fit(c->integrate, 256u) ||
        !check_tg_fit(c->scatter_out, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    const size_t vec_b = (size_t)n * 16u;
    const size_t sc_b = (size_t)n * 4u;
    const size_t cr_b = (size_t)ncells * 8u;
    if (!prealloc_grid_scratch(sc, eng->dev, n) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_POS_A, vec_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_POS_B, vec_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_VEL_A, vec_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_VEL_B, vec_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_ACC, vec_b) ||
        (need_nrm && !ensure_priv(sc, eng->dev, SPH_SC_PRIV_NRM, vec_b)) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_RHO, sc_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_PRES_INVD, sc_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_ID_A, sc_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_ID_B, sc_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_CR, cr_b)) {
        return BM_ERR_METAL;
    }

    bm_status zst = encode_zero_err(c, cb, sc);
    if (zst != BM_OK) return zst;

    const float ecs = eff_cell_size(&params->grid, params->h);
    const float gamma =
        params->gamma == 0.0f ? SPH_DEFAULT_GAMMA : params->gamma;
    const float B = (params->rest_density * params->sound_speed *
                     params->sound_speed) /
                    gamma;
    const float gs = kernel_grad_sigma(params->h, params->kernel);

    gpu_sph_density_p dp;
    memset(&dp, 0, sizeof dp);
    dp.n = n;
    dp.p_start = 0u;
    dp.p_count = n;
    dp.nx = params->grid.nx;
    dp.ny = params->grid.ny;
    dp.nz = params->grid.nz;
    dp.kernel = (uint32_t)params->kernel;
    dp.has_pres = 1u;
    dp.allow_neg =
        (params->flags & BM_SPH_FLAG_ALLOW_NEG_PRESSURE) != 0u ? 1u : 0u;
    dp.align_mask = 1u;
    dp.ox = params->grid.origin_x;
    dp.oy = params->grid.origin_y;
    dp.oz = params->grid.origin_z;
    dp.inv_cs = 1.0f / ecs;
    dp.h2 = params->h * params->h;
    dp.inv_h = 1.0f / params->h;
    dp.sigma3 = kernel_w_sigma(params->h, params->kernel);
    dp.inv_rho0 = 1.0f / params->rest_density;
    dp.B = B;
    dp.gamma = gamma;

    gpu_sph_normals_p np;
    memset(&np, 0, sizeof np);
    np.n = n;
    np.p_start = 0u;
    np.p_count = n;
    np.nx = dp.nx;
    np.ny = dp.ny;
    np.nz = dp.nz;
    np.kernel = dp.kernel;
    np.align_mask = 3u;
    np.ox = dp.ox;
    np.oy = dp.oy;
    np.oz = dp.oz;
    np.inv_cs = dp.inv_cs;
    np.h = params->h;
    np.h2 = dp.h2;
    np.inv_h = dp.inv_h;
    np.grad_sigma = gs;

    gpu_sph_forces_p fp;
    memset(&fp, 0, sizeof fp);
    fp.n = n;
    fp.p_start = 0u;
    fp.p_count = n;
    fp.nx = dp.nx;
    fp.ny = dp.ny;
    fp.nz = dp.nz;
    fp.kernel = dp.kernel;
    fp.do_pres = 1u;
    fp.do_st = need_nrm ? 1u : 0u;
    fp.align_mask = 0xFu;
    fp.ox = dp.ox;
    fp.oy = dp.oy;
    fp.oz = dp.oz;
    fp.inv_cs = dp.inv_cs;
    fp.h = params->h;
    fp.h2 = dp.h2;
    fp.inv_h = dp.inv_h;
    fp.grad_sigma = gs;
    fp.coh_sigma = akinci_coh_sigma(params->h);
    fp.eps_v = 0.01f * dp.h2;
    fp.two_rho0 = 2.0f * params->rest_density;
    fp.visc = params->viscosity;
    fp.alpha_ch = params->alpha_visc * params->sound_speed * params->h;
    fp.st_g = params->surface_tension;
    fp.gx = params->gx;
    fp.gy = params->gy;
    fp.gz = params->gz;

    gpu_sph_integrate_p ip;
    memset(&ip, 0, sizeof ip);
    ip.n = n;
    ip.has_acc = 1u;
    ip.dt = params->dt;
    ip.min_x = params->bounds.min_x;
    ip.min_y = params->bounds.min_y;
    ip.min_z = params->bounds.min_z;
    ip.max_x = params->bounds.max_x;
    ip.max_y = params->bounds.max_y;
    ip.max_z = params->bounds.max_z;
    ip.restitution = params->bounds.restitution;
    ip.wall_friction = params->bounds.wall_friction;
    ip.sx = params->bounds.sphere_x;
    ip.sy = params->bounds.sphere_y;
    ip.sz = params->bounds.sphere_z;
    ip.sr = params->bounds.sphere_radius;
    extract_plane_params(&params->bounds, &ip.has_plane, &ip.pnx, &ip.pny,
                         &ip.pnz, &ip.pd);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> cur_pos = pos_in;
    size_t cur_pos_off = pos_in_off;
    id<MTLBuffer> cur_vel = vel_in;
    size_t cur_vel_off = vel_in_off;
    id<MTLBuffer> cur_id = nil;
    id<MTLBuffer> dst_pos = sc->_priv[SPH_SC_PRIV_POS_A];
    id<MTLBuffer> dst_vel = sc->_priv[SPH_SC_PRIV_VEL_A];
    id<MTLBuffer> dst_id = sc->_priv[SPH_SC_PRIV_ID_A];

    for (uint32_t sub = 0u; sub < params->n_substeps; sub++) {
        encode_grid_into_enc(c, enc, sc, n, &params->grid, ecs, cur_pos,
                             cur_pos_off, cur_vel, cur_vel_off, cur_id, 0u,
                             dst_pos, 0u, dst_vel, 0u, dst_id, 0u,
                             sc->_priv[SPH_SC_PRIV_CR], 0u);

        [enc setComputePipelineState:c->density];
        [enc setBuffer:dst_pos offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_CR] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_RHO] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_PRES_INVD] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:4u];
        [enc setBytes:&dp length:sizeof dp atIndex:5u];
        [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        if (need_nrm) {
            [enc setComputePipelineState:c->normals];
            [enc setBuffer:dst_pos offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_RHO] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_CR] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_NRM] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:4u];
            [enc setBytes:&np length:sizeof np atIndex:5u];
            [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        [enc setComputePipelineState:c->forces];
        [enc setBuffer:dst_pos offset:0u atIndex:0u];
        [enc setBuffer:dst_vel offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_RHO] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_PRES_INVD] offset:0u atIndex:3u];
        [enc setBuffer:(need_nrm ? sc->_priv[SPH_SC_PRIV_NRM] : c->ro_dummy)
                offset:0u
               atIndex:4u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_CR] offset:0u atIndex:5u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ACC] offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:7u];
        [enc setBytes:&fp length:sizeof fp atIndex:8u];
        [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->integrate];
        [enc setBuffer:dst_pos offset:0u atIndex:0u];
        [enc setBuffer:dst_vel offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ACC] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:3u];
        [enc setBytes:&ip length:sizeof ip atIndex:4u];
        [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        cur_pos = dst_pos;
        cur_pos_off = 0u;
        cur_vel = dst_vel;
        cur_vel_off = 0u;
        cur_id = dst_id;
        dst_pos = (dst_pos == sc->_priv[SPH_SC_PRIV_POS_A])
                      ? sc->_priv[SPH_SC_PRIV_POS_B]
                      : sc->_priv[SPH_SC_PRIV_POS_A];
        dst_vel = (dst_vel == sc->_priv[SPH_SC_PRIV_VEL_A])
                      ? sc->_priv[SPH_SC_PRIV_VEL_B]
                      : sc->_priv[SPH_SC_PRIV_VEL_A];
        dst_id = (dst_id == sc->_priv[SPH_SC_PRIV_ID_A])
                     ? sc->_priv[SPH_SC_PRIV_ID_B]
                     : sc->_priv[SPH_SC_PRIV_ID_A];
    }

    gpu_sph_scatter_p sp;
    memset(&sp, 0, sizeof sp);
    sp.n = n;
    sp.keep_sorted = (params->flags & BM_SPH_FLAG_KEEP_SORTED) != 0u ? 1u : 0u;
    sp.has_rho = rho_out != nil ? 1u : 0u;
    sp.has_orig_out = orig_out != nil ? 1u : 0u;
    sp.align_mask = 1u | 2u | ((pos_out_off & 15u) == 0u ? 4u : 0u) |
                    ((vel_out_off & 15u) == 0u ? 8u : 0u);

    [enc setComputePipelineState:c->scatter_out];
    [enc setBuffer:cur_pos offset:0u atIndex:0u];
    [enc setBuffer:cur_vel offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[SPH_SC_PRIV_RHO] offset:0u atIndex:2u];
    [enc setBuffer:cur_id offset:0u atIndex:3u];
    [enc setBuffer:pos_out offset:pos_out_off atIndex:4u];
    [enc setBuffer:vel_out offset:vel_out_off atIndex:5u];
    [enc setBuffer:(rho_out != nil ? rho_out : sc->_priv[SPH_SC_PRIV_SINK])
            offset:(rho_out != nil ? rho_out_off : 0u)
           atIndex:6u];
    [enc setBuffer:(orig_out != nil ? orig_out : sc->_priv[SPH_SC_PRIV_SINK])
            offset:(orig_out != nil ? orig_out_off : 0u)
           atIndex:7u];
    [enc setBytes:&sp length:sizeof sp atIndex:8u];
    [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];

    if (sum_buf != nil || cnt_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_buf,
                                       cnt_off, n, 0u);
    }
    return BM_OK;
}

// 5. Single-CB DFSPH incompressible fluid solver core encoder (indirect exit!)
static bm_status encode_dfsph_core(
    bm_gpu_sph *eng, id<MTLCommandBuffer> cb, BmSphScratch *sc,
    id<MTLBuffer> pos_in, size_t pos_in_off, id<MTLBuffer> vel_in,
    size_t vel_in_off, id<MTLBuffer> pos_out, size_t pos_out_off,
    id<MTLBuffer> vel_out, size_t vel_out_off, id<MTLBuffer> rho_out,
    size_t rho_out_off, id<MTLBuffer> orig_out, size_t orig_out_off,
    id<MTLBuffer> sum_buf, size_t sum_off, id<MTLBuffer> cnt_buf,
    size_t cnt_off, const bm_sph_dfsph_params *params)
{
    sph_gpu_cache *c = eng->cache;
    const uint32_t n = params->n;
    const uint32_t ncells = params->grid.nx * params->grid.ny * params->grid.nz;
    const uint32_t num_tgs = (n + 255u) / 256u;
    const int need_nrm = (params->surface_tension > 0.0f);

    if (!check_grid_psos(c) || !check_tg_fit(c->dfsph_init_all, 1u) ||
        !check_tg_fit(c->dfsph_arm_phase, 1u) ||
        !check_tg_fit(c->dfsph_accum_substep, 1u) ||
        !check_tg_fit(c->dfsph_density_alpha, 256u) ||
        (need_nrm && !check_tg_fit(c->normals, 256u)) ||
        !check_tg_fit(c->forces, 256u) || !check_tg_fit(c->vel_add, 256u) ||
        !check_tg_fit(c->dfsph_compute_k, 256u) ||
        !check_tg_fit(c->dfsph_eval_stop, 256u) ||
        !check_tg_fit(c->dfsph_eval_final, 256u) ||
        !check_tg_fit(c->dfsph_apply_k, 256u) ||
        !check_tg_fit(c->integrate, 256u) ||
        !check_tg_fit(c->scatter_out, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    const size_t vec_b = (size_t)n * 16u;
    const size_t sc_b = (size_t)n * 4u;
    const size_t cr_b = (size_t)ncells * 8u;
    if (!prealloc_grid_scratch(sc, eng->dev, n) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_POS_A, vec_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_POS_B, vec_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_VEL_A, vec_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_VEL_B, vec_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_ACC, vec_b) ||
        (need_nrm && !ensure_priv(sc, eng->dev, SPH_SC_PRIV_NRM, vec_b)) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_RHO, sc_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_PRES_INVD, sc_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_ID_A, sc_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_ID_B, sc_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_CR, cr_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_KBUF, sc_b) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_PMAX, (size_t)num_tgs * 4u) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_DST, 128u) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_IND, 64u)) {
        return BM_ERR_METAL;
    }

    bm_status zst = encode_zero_err(c, cb, sc);
    if (zst != BM_OK) return zst;

    const float ecs = eff_cell_size(&params->grid, params->h);
    const float omega = params->omega == 0.0f ? SPH_DEFAULT_OMEGA : params->omega;
    const float eta_d =
        params->eta_density == 0.0f ? SPH_DEFAULT_ETA : params->eta_density;
    const float eta_v =
        params->eta_div == 0.0f ? SPH_DEFAULT_ETA : params->eta_div;
    const uint32_t max_di = params->max_dens_iters == 0u
                                ? SPH_DEFAULT_DENS_ITERS
                                : params->max_dens_iters;
    const uint32_t max_vi = params->max_div_iters == 0u ? SPH_DEFAULT_DIV_ITERS
                                                        : params->max_div_iters;
    const uint32_t fixed_it =
        (params->flags & BM_SPH_FLAG_DFSPH_FIXED_ITERS) != 0u ? 1u : 0u;
    const float inv_dt = 1.0f / params->dt;
    const float rh = params->rest_density / params->h;
    const float gs = kernel_grad_sigma(params->h, params->kernel);

    gpu_sph_da_p dap;
    memset(&dap, 0, sizeof dap);
    dap.n = n;
    dap.nx = params->grid.nx;
    dap.ny = params->grid.ny;
    dap.nz = params->grid.nz;
    dap.kernel = (uint32_t)params->kernel;
    dap.ox = params->grid.origin_x;
    dap.oy = params->grid.origin_y;
    dap.oz = params->grid.origin_z;
    dap.inv_cs = 1.0f / ecs;
    dap.h2 = params->h * params->h;
    dap.inv_h = 1.0f / params->h;
    dap.sigma3 = kernel_w_sigma(params->h, params->kernel);
    dap.grad_sigma = gs;
    dap.eps_alpha = 1.0e-6f * rh * rh;

    gpu_sph_normals_p np;
    memset(&np, 0, sizeof np);
    np.n = n;
    np.p_start = 0u;
    np.p_count = n;
    np.nx = dap.nx;
    np.ny = dap.ny;
    np.nz = dap.nz;
    np.kernel = dap.kernel;
    np.align_mask = 3u;
    np.ox = dap.ox;
    np.oy = dap.oy;
    np.oz = dap.oz;
    np.inv_cs = dap.inv_cs;
    np.h = params->h;
    np.h2 = dap.h2;
    np.inv_h = dap.inv_h;
    np.grad_sigma = gs;

    gpu_sph_forces_p fp;
    memset(&fp, 0, sizeof fp);
    fp.n = n;
    fp.p_start = 0u;
    fp.p_count = n;
    fp.nx = dap.nx;
    fp.ny = dap.ny;
    fp.nz = dap.nz;
    fp.kernel = dap.kernel;
    fp.do_pres = 0u;
    fp.do_st = need_nrm ? 1u : 0u;
    fp.align_mask = 0xFu;
    fp.ox = dap.ox;
    fp.oy = dap.oy;
    fp.oz = dap.oz;
    fp.inv_cs = dap.inv_cs;
    fp.h = params->h;
    fp.h2 = dap.h2;
    fp.inv_h = dap.inv_h;
    fp.grad_sigma = gs;
    fp.coh_sigma = akinci_coh_sigma(params->h);
    fp.eps_v = 0.01f * dap.h2;
    fp.two_rho0 = 2.0f * params->rest_density;
    fp.visc = params->viscosity;
    fp.alpha_ch = 0.0f;
    fp.st_g = params->surface_tension;
    fp.gx = params->gx;
    fp.gy = params->gy;
    fp.gz = params->gz;

    gpu_sph_integrate_p ip;
    memset(&ip, 0, sizeof ip);
    ip.n = n;
    ip.has_acc = 0u;
    ip.dt = params->dt;
    ip.min_x = params->bounds.min_x;
    ip.min_y = params->bounds.min_y;
    ip.min_z = params->bounds.min_z;
    ip.max_x = params->bounds.max_x;
    ip.max_y = params->bounds.max_y;
    ip.max_z = params->bounds.max_z;
    ip.restitution = params->bounds.restitution;
    ip.wall_friction = params->bounds.wall_friction;
    ip.sx = params->bounds.sphere_x;
    ip.sy = params->bounds.sphere_y;
    ip.sz = params->bounds.sphere_z;
    ip.sr = params->bounds.sphere_radius;
    extract_plane_params(&params->bounds, &ip.has_plane, &ip.pnx, &ip.pny,
                         &ip.pnz, &ip.pd);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    [enc setComputePipelineState:c->dfsph_init_all];
    [enc setBuffer:sc->_priv[SPH_SC_PRIV_DST] offset:0u atIndex:0u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    id<MTLBuffer> cur_pos = pos_in;
    size_t cur_pos_off = pos_in_off;
    id<MTLBuffer> cur_vel = vel_in;
    size_t cur_vel_off = vel_in_off;
    id<MTLBuffer> cur_id = nil;
    id<MTLBuffer> dst_pos = sc->_priv[SPH_SC_PRIV_POS_A];
    id<MTLBuffer> dst_vel = sc->_priv[SPH_SC_PRIV_VEL_A];
    id<MTLBuffer> dst_id = sc->_priv[SPH_SC_PRIV_ID_A];

    for (uint32_t sub = 0u; sub < params->n_substeps; sub++) {
        // 1. Spatial grid build
        encode_grid_into_enc(c, enc, sc, n, &params->grid, ecs, cur_pos,
                             cur_pos_off, cur_vel, cur_vel_off, cur_id, 0u,
                             dst_pos, 0u, dst_vel, 0u, dst_id, 0u,
                             sc->_priv[SPH_SC_PRIV_CR], 0u);

        // 2. Density + alpha
        [enc setComputePipelineState:c->dfsph_density_alpha];
        [enc setBuffer:dst_pos offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_CR] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_RHO] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_PRES_INVD] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:4u];
        [enc setBytes:&dap length:sizeof dap atIndex:5u];
        [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // 3. Non-pressure forces -> v* = v + dt * a_non_p
        if (need_nrm) {
            [enc setComputePipelineState:c->normals];
            [enc setBuffer:dst_pos offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_RHO] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_CR] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_NRM] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:4u];
            [enc setBytes:&np length:sizeof np atIndex:5u];
            [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        [enc setComputePipelineState:c->forces];
        [enc setBuffer:dst_pos offset:0u atIndex:0u];
        [enc setBuffer:dst_vel offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_RHO] offset:0u atIndex:2u];
        [enc setBuffer:c->ro_dummy offset:0u atIndex:3u];
        [enc setBuffer:(need_nrm ? sc->_priv[SPH_SC_PRIV_NRM] : c->ro_dummy)
                offset:0u
               atIndex:4u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_CR] offset:0u atIndex:5u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ACC] offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:7u];
        [enc setBytes:&fp length:sizeof fp atIndex:8u];
        [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        float dt_val = params->dt;
        [enc setComputePipelineState:c->vel_add];
        [enc setBuffer:dst_vel offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ACC] offset:0u atIndex:1u];
        [enc setBytes:&n length:sizeof n atIndex:2u];
        [enc setBytes:&dt_val length:sizeof dt_val atIndex:3u];
        [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // 4. Constant-density Jacobi solver (indirect early exit)
        uint32_t arm_d[2] = {num_tgs, 0u};
        [enc setComputePipelineState:c->dfsph_arm_phase];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_DST] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_IND] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:2u];
        [enc setBytes:arm_d length:sizeof arm_d atIndex:3u];
        [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        gpu_sph_dfsph_k_p dkp = {
            n,          dap.nx,     dap.ny,        dap.nz,
            dap.kernel, 0u,         1u,            num_tgs,
            dap.ox,     dap.oy,     dap.oz,        dap.inv_cs,
            dap.h2,     dap.inv_h,  gs,            params->dt,
            inv_dt,     inv_dt * inv_dt, params->rest_density,
            1.0f / params->rest_density, omega};
        gpu_sph_dfsph_stop_p dsp = {num_tgs, 0u, fixed_it, 0u, eta_d,
                                    0.0f,    0.0f, 0.0f};
        gpu_sph_dfsph_apply_p dapp = {
            n,      dap.nx, dap.ny, dap.nz, dap.kernel, 0u,
            dap.ox, dap.oy, dap.oz, dap.inv_cs, dap.h2, dap.inv_h,
            gs,     params->dt, 0.0f, 0.0f};

        for (uint32_t it = 0u; it < max_di; it++) {
            [enc setComputePipelineState:c->dfsph_compute_k];
            [enc setBuffer:dst_pos offset:0u atIndex:0u];
            [enc setBuffer:dst_vel offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_RHO] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_PRES_INVD] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_CR] offset:0u atIndex:4u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_KBUF] offset:0u atIndex:5u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_PMAX] offset:0u atIndex:6u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:7u];
            [enc setBytes:&dkp length:sizeof dkp atIndex:8u];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SPH_SC_PRIV_IND]
                                   indirectBufferOffset:0u
                                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc setComputePipelineState:c->dfsph_eval_stop];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_PMAX] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_DST] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_IND] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:3u];
            [enc setBytes:&dsp length:sizeof dsp atIndex:4u];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc setComputePipelineState:c->dfsph_apply_k];
            [enc setBuffer:dst_pos offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_KBUF] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_CR] offset:0u atIndex:2u];
            [enc setBuffer:dst_vel offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_DST] offset:0u atIndex:4u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:5u];
            [enc setBytes:&dapp length:sizeof dapp atIndex:6u];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SPH_SC_PRIV_IND]
                                   indirectBufferOffset:16u
                                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        // Final post-solve density error check
        dkp.write_k = 0u;
        [enc setComputePipelineState:c->dfsph_compute_k];
        [enc setBuffer:dst_pos offset:0u atIndex:0u];
        [enc setBuffer:dst_vel offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_RHO] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_PRES_INVD] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_CR] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_KBUF] offset:0u atIndex:5u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_PMAX] offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:7u];
        [enc setBytes:&dkp length:sizeof dkp atIndex:8u];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SPH_SC_PRIV_IND]
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->dfsph_eval_final];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_PMAX] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_DST] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:2u];
        [enc setBytes:&dsp length:sizeof dsp atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // 5. Advect positions + boundary collisions
        [enc setComputePipelineState:c->integrate];
        [enc setBuffer:dst_pos offset:0u atIndex:0u];
        [enc setBuffer:dst_vel offset:0u atIndex:1u];
        [enc setBuffer:c->ro_dummy offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:3u];
        [enc setBytes:&ip length:sizeof ip atIndex:4u];
        [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // 6. Rebuild grid at new positions & recompute rho, inv_D
        cur_pos = dst_pos;
        cur_pos_off = 0u;
        cur_vel = dst_vel;
        cur_vel_off = 0u;
        cur_id = dst_id;
        dst_pos = (dst_pos == sc->_priv[SPH_SC_PRIV_POS_A])
                      ? sc->_priv[SPH_SC_PRIV_POS_B]
                      : sc->_priv[SPH_SC_PRIV_POS_A];
        dst_vel = (dst_vel == sc->_priv[SPH_SC_PRIV_VEL_A])
                      ? sc->_priv[SPH_SC_PRIV_VEL_B]
                      : sc->_priv[SPH_SC_PRIV_VEL_A];
        dst_id = (dst_id == sc->_priv[SPH_SC_PRIV_ID_A])
                     ? sc->_priv[SPH_SC_PRIV_ID_B]
                     : sc->_priv[SPH_SC_PRIV_ID_A];

        encode_grid_into_enc(c, enc, sc, n, &params->grid, ecs, cur_pos, 0u,
                             cur_vel, 0u, cur_id, 0u, dst_pos, 0u, dst_vel, 0u,
                             dst_id, 0u, sc->_priv[SPH_SC_PRIV_CR], 0u);

        [enc setComputePipelineState:c->dfsph_density_alpha];
        [enc setBuffer:dst_pos offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_CR] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_RHO] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_PRES_INVD] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:4u];
        [enc setBytes:&dap length:sizeof dap atIndex:5u];
        [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // 7. Divergence-free Jacobi solver (indirect early exit)
        uint32_t arm_v[2] = {num_tgs, 1u};
        [enc setComputePipelineState:c->dfsph_arm_phase];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_DST] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_IND] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:2u];
        [enc setBytes:arm_v length:sizeof arm_v atIndex:3u];
        [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        dkp.is_div_mode = 1u;
        dkp.write_k = 1u;
        dsp.is_div_mode = 1u;
        dsp.eta = eta_v;
        dapp.is_div_mode = 1u;

        for (uint32_t it = 0u; it < max_vi; it++) {
            [enc setComputePipelineState:c->dfsph_compute_k];
            [enc setBuffer:dst_pos offset:0u atIndex:0u];
            [enc setBuffer:dst_vel offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_RHO] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_PRES_INVD] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_CR] offset:0u atIndex:4u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_KBUF] offset:0u atIndex:5u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_PMAX] offset:0u atIndex:6u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:7u];
            [enc setBytes:&dkp length:sizeof dkp atIndex:8u];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SPH_SC_PRIV_IND]
                                   indirectBufferOffset:0u
                                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc setComputePipelineState:c->dfsph_eval_stop];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_PMAX] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_DST] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_IND] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:3u];
            [enc setBytes:&dsp length:sizeof dsp atIndex:4u];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc setComputePipelineState:c->dfsph_apply_k];
            [enc setBuffer:dst_pos offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_KBUF] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_CR] offset:0u atIndex:2u];
            [enc setBuffer:dst_vel offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_DST] offset:0u atIndex:4u];
            [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:5u];
            [enc setBytes:&dapp length:sizeof dapp atIndex:6u];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SPH_SC_PRIV_IND]
                                   indirectBufferOffset:16u
                                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        dkp.write_k = 0u;
        [enc setComputePipelineState:c->dfsph_compute_k];
        [enc setBuffer:dst_pos offset:0u atIndex:0u];
        [enc setBuffer:dst_vel offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_RHO] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_PRES_INVD] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_CR] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_KBUF] offset:0u atIndex:5u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_PMAX] offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:7u];
        [enc setBytes:&dkp length:sizeof dkp atIndex:8u];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SPH_SC_PRIV_IND]
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->dfsph_eval_final];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_PMAX] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_DST] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:2u];
        [enc setBytes:&dsp length:sizeof dsp atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->dfsph_accum_substep];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_DST] offset:0u atIndex:0u];
        [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        cur_pos = dst_pos;
        cur_pos_off = 0u;
        cur_vel = dst_vel;
        cur_vel_off = 0u;
        cur_id = dst_id;
        dst_pos = (dst_pos == sc->_priv[SPH_SC_PRIV_POS_A])
                      ? sc->_priv[SPH_SC_PRIV_POS_B]
                      : sc->_priv[SPH_SC_PRIV_POS_A];
        dst_vel = (dst_vel == sc->_priv[SPH_SC_PRIV_VEL_A])
                      ? sc->_priv[SPH_SC_PRIV_VEL_B]
                      : sc->_priv[SPH_SC_PRIV_VEL_A];
        dst_id = (dst_id == sc->_priv[SPH_SC_PRIV_ID_A])
                     ? sc->_priv[SPH_SC_PRIV_ID_B]
                     : sc->_priv[SPH_SC_PRIV_ID_A];
    }

    gpu_sph_scatter_p sp;
    memset(&sp, 0, sizeof sp);
    sp.n = n;
    sp.keep_sorted = (params->flags & BM_SPH_FLAG_KEEP_SORTED) != 0u ? 1u : 0u;
    sp.has_rho = rho_out != nil ? 1u : 0u;
    sp.has_orig_out = orig_out != nil ? 1u : 0u;
    sp.align_mask = 1u | 2u | ((pos_out_off & 15u) == 0u ? 4u : 0u) |
                    ((vel_out_off & 15u) == 0u ? 8u : 0u);

    [enc setComputePipelineState:c->scatter_out];
    [enc setBuffer:cur_pos offset:0u atIndex:0u];
    [enc setBuffer:cur_vel offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[SPH_SC_PRIV_RHO] offset:0u atIndex:2u];
    [enc setBuffer:cur_id offset:0u atIndex:3u];
    [enc setBuffer:pos_out offset:pos_out_off atIndex:4u];
    [enc setBuffer:vel_out offset:vel_out_off atIndex:5u];
    [enc setBuffer:(rho_out != nil ? rho_out : sc->_priv[SPH_SC_PRIV_SINK])
            offset:(rho_out != nil ? rho_out_off : 0u)
           atIndex:6u];
    [enc setBuffer:(orig_out != nil ? orig_out : sc->_priv[SPH_SC_PRIV_SINK])
            offset:(orig_out != nil ? orig_out_off : 0u)
           atIndex:7u];
    [enc setBytes:&sp length:sizeof sp atIndex:8u];
    [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];

    if (sum_buf != nil || cnt_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_buf,
                                       cnt_off, n, 1u);
    }
    return BM_OK;
}

// 6. Fixed-radius multi-channel SPH neighbor query core encoder
static bm_status encode_query_core(
    bm_gpu_sph *eng, id<MTLCommandBuffer> cb, BmSphScratch *sc,
    id<MTLBuffer> pos_buf, size_t pos_off, id<MTLBuffer> rho_buf,
    size_t rho_off, id<MTLBuffer> attr_in, size_t attr_in_off,
    id<MTLBuffer> cr_buf, size_t cr_off, id<MTLBuffer> attr_out,
    size_t attr_out_off, id<MTLBuffer> ncnt_buf, size_t ncnt_off,
    id<MTLBuffer> sum_buf, size_t sum_off, id<MTLBuffer> cnt_buf,
    size_t cnt_off, const bm_sph_query_params *params, uint32_t p_start,
    uint32_t p_count, int check_all_cells)
{
    sph_gpu_cache *c = eng->cache;
    const int use_sg = (params->n_channels >= 8u);
    id<MTLComputePipelineState> pso = use_sg ? c->query_sg : c->query_small;
    const uint32_t tg_sz = 256u;
    if (!check_tg_fit(pso, tg_sz) ||
        (check_all_cells && !check_tg_fit(c->check_cells, 256u))) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, eng->dev, SPH_SC_PRIV_ERR, 64u) ||
        !ensure_priv(sc, eng->dev, SPH_SC_PRIV_SINK, 256u)) {
        return BM_ERR_METAL;
    }
    bm_status zst = encode_zero_err(c, cb, sc);
    if (zst != BM_OK) return zst;

    const float ecs = eff_cell_size(&params->grid, params->h);
    gpu_sph_query_p qp;
    memset(&qp, 0, sizeof qp);
    qp.n = params->n;
    qp.k = params->n_channels;
    qp.p_start = p_start;
    qp.p_count = p_count;
    qp.nx = params->grid.nx;
    qp.ny = params->grid.ny;
    qp.nz = params->grid.nz;
    qp.kernel = (uint32_t)params->kernel;
    qp.mode = (uint32_t)params->mode;
    qp.has_ncnt = ncnt_buf != nil ? 1u : 0u;
    qp.align_mask = ((pos_off & 15u) == 0u) ? 1u : 0u;
    qp.ox = params->grid.origin_x;
    qp.oy = params->grid.origin_y;
    qp.oz = params->grid.origin_z;
    qp.inv_cs = 1.0f / ecs;
    qp.h2 = params->h * params->h;
    qp.inv_h = 1.0f / params->h;
    qp.sigma3 = kernel_w_sigma(params->h, params->kernel);
    qp.xsph_eps = params->xsph_eps;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    if (check_all_cells) {
        const uint32_t ncells = qp.nx * qp.ny * qp.nz;
        uint32_t cinfo[2] = {ncells, params->n};
        [enc setComputePipelineState:c->check_cells];
        [enc setBuffer:cr_buf offset:cr_off atIndex:0u];
        [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:1u];
        [enc setBytes:cinfo length:sizeof cinfo atIndex:2u];
        [enc dispatchThreads:MTLSizeMake(ncells, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:pos_buf offset:pos_off atIndex:0u];
    [enc setBuffer:rho_buf offset:rho_off atIndex:1u];
    [enc setBuffer:attr_in offset:attr_in_off atIndex:2u];
    [enc setBuffer:cr_buf offset:cr_off atIndex:3u];
    [enc setBuffer:attr_out offset:attr_out_off atIndex:4u];
    [enc setBuffer:(ncnt_buf != nil ? ncnt_buf : sc->_priv[SPH_SC_PRIV_SINK])
            offset:(ncnt_buf != nil ? ncnt_off : 0u)
           atIndex:5u];
    [enc setBuffer:sc->_priv[SPH_SC_PRIV_ERR] offset:0u atIndex:6u];
    [enc setBytes:&qp length:sizeof qp atIndex:7u];
    if (use_sg) {
        const uint32_t n_groups = (p_count + 3u) >> 2u;
        const uint32_t ntg = (n_groups + 7u) >> 3u;
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    } else {
        [enc dispatchThreads:MTLSizeMake(p_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    [enc endEncoding];

    if (sum_buf != nil || cnt_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_buf,
                                       cnt_off, p_count, 0u);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs (Per-Slot MTLSharedEvent Pool)
// ---------------------------------------------------------------------------

bm_status bm_gpu_sph_build_grid_f32_encode(
    bm_gpu_sph *ctx, void *cb, void *pos_mass_in_buf, size_t pos_mass_in_off,
    void *vel_in_buf, size_t vel_in_off, void *orig_id_in_buf,
    size_t orig_id_in_off, void *pos_mass_out_buf, size_t pos_mass_out_off,
    void *vel_out_buf, size_t vel_out_off, void *orig_id_out_buf,
    size_t orig_id_out_off, void *cell_ranges_out_buf,
    size_t cell_ranges_out_off, void *summary_buf, size_t summary_off,
    const bm_sph_build_grid_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status pst = bm_sph_build_grid_params_check(params);
    if (pst != BM_OK) return pst;
    if ((vel_in_buf == NULL) != (vel_out_buf == NULL)) return BM_ERR_ARG;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> pi = (__bridge id<MTLBuffer>)pos_mass_in_buf;
        id<MTLBuffer> vi = (__bridge id<MTLBuffer>)vel_in_buf;
        id<MTLBuffer> oi = (__bridge id<MTLBuffer>)orig_id_in_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)pos_mass_out_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)vel_out_buf;
        id<MTLBuffer> oo = (__bridge id<MTLBuffer>)orig_id_out_buf;
        id<MTLBuffer> cr = (__bridge id<MTLBuffer>)cell_ranges_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        const size_t n = params->n;
        const size_t vec_b = n * 16u;
        const size_t id_b = n * 4u;
        const size_t cr_b = (size_t)params->grid.nx * (size_t)params->grid.ny *
                            (size_t)params->grid.nz * 8u;
        if (!check_range(pi, pos_mass_in_off, vec_b, 4u) ||
            !check_range(po, pos_mass_out_off, vec_b, 4u) ||
            !check_range(oo, orig_id_out_off, id_b, 4u) ||
            !check_range(cr, cell_ranges_out_off, cr_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (vi != nil && (!check_range(vi, vel_in_off, vec_b, 4u) ||
                          !check_range(vo, vel_out_off, vec_b, 4u))) {
            return BM_ERR_ARG;
        }
        if (oi != nil && !check_range(oi, orig_id_in_off, id_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (sm != nil && !check_range(sm, summary_off, 16u, 4u)) {
            return BM_ERR_ARG;
        }

        id<MTLBuffer> outs[5] = {po, vo, oo, cr, sm};
        size_t o_off[5] = {pos_mass_out_off, vel_out_off, orig_id_out_off,
                           cell_ranges_out_off, summary_off};
        size_t o_len[5] = {vec_b, vo != nil ? vec_b : 0u, id_b, cr_b,
                           sm != nil ? 16u : 0u};
        id<MTLBuffer> ins[3] = {pi, vi, oi};
        size_t i_off[3] = {pos_mass_in_off, vel_in_off, orig_id_in_off};
        size_t i_len[3] = {vec_b, vi != nil ? vec_b : 0u,
                           oi != nil ? id_b : 0u};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 5, ins, i_off, i_len, 3) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        BmSphScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_build_grid_core(
            ctx, mcb, sc, pi, pos_mass_in_off, vi, vel_in_off, oi,
            orig_id_in_off, po, pos_mass_out_off, vo, vel_out_off, oo,
            orig_id_out_off, cr, cell_ranges_out_off, sm, summary_off, nil, 0u,
            params);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_sph_density_pressure_f32_encode(
    bm_gpu_sph *ctx, void *cb, void *pos_mass_buf, size_t pos_mass_off,
    void *cell_ranges_buf, size_t cell_ranges_off, void *rho_out_buf,
    size_t rho_out_off, void *pressure_out_buf, size_t pressure_out_off,
    void *summary_buf, size_t summary_off, const bm_sph_density_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status pst = bm_sph_density_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> pm = (__bridge id<MTLBuffer>)pos_mass_buf;
        id<MTLBuffer> cr = (__bridge id<MTLBuffer>)cell_ranges_buf;
        id<MTLBuffer> ro = (__bridge id<MTLBuffer>)rho_out_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)pressure_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        const size_t n = params->n;
        const size_t vec_b = n * 16u;
        const size_t sc_b = n * 4u;
        const size_t cr_b = (size_t)params->grid.nx * (size_t)params->grid.ny *
                            (size_t)params->grid.nz * 8u;
        if (!check_range(pm, pos_mass_off, vec_b, 4u) ||
            !check_range(cr, cell_ranges_off, cr_b, 4u) ||
            !check_range(ro, rho_out_off, sc_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (po != nil && !check_range(po, pressure_out_off, sc_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (sm != nil && !check_range(sm, summary_off, 16u, 4u)) {
            return BM_ERR_ARG;
        }

        id<MTLBuffer> outs[3] = {ro, po, sm};
        size_t o_off[3] = {rho_out_off, pressure_out_off, summary_off};
        size_t o_len[3] = {sc_b, po != nil ? sc_b : 0u, sm != nil ? 16u : 0u};
        id<MTLBuffer> ins[2] = {pm, cr};
        size_t i_off[2] = {pos_mass_off, cell_ranges_off};
        size_t i_len[2] = {vec_b, cr_b};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 3, ins, i_off, i_len, 2) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        BmSphScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_density_core(
            ctx, mcb, sc, pm, pos_mass_off, cr, cell_ranges_off, ro,
            rho_out_off, po, pressure_out_off, sm, summary_off, nil, 0u, params,
            0u, params->n, 1);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_sph_forces_f32_encode(
    bm_gpu_sph *ctx, void *cb, void *pos_mass_buf, size_t pos_mass_off,
    void *vel_buf, size_t vel_off, void *rho_buf, size_t rho_off,
    void *pressure_buf, size_t pressure_off, void *cell_ranges_buf,
    size_t cell_ranges_off, void *acc_out_buf, size_t acc_out_off,
    void *summary_buf, size_t summary_off, const bm_sph_forces_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status pst = bm_sph_forces_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> pm = (__bridge id<MTLBuffer>)pos_mass_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vel_buf;
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)rho_buf;
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)pressure_buf;
        id<MTLBuffer> cr = (__bridge id<MTLBuffer>)cell_ranges_buf;
        id<MTLBuffer> ao = (__bridge id<MTLBuffer>)acc_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        const size_t n = params->n;
        const size_t vec_b = n * 16u;
        const size_t sc_b = n * 4u;
        const size_t cr_b = (size_t)params->grid.nx * (size_t)params->grid.ny *
                            (size_t)params->grid.nz * 8u;
        if (!check_range(pm, pos_mass_off, vec_b, 4u) ||
            !check_range(vb, vel_off, vec_b, 4u) ||
            !check_range(rb, rho_off, sc_b, 4u) ||
            !check_range(pb, pressure_off, sc_b, 4u) ||
            !check_range(cr, cell_ranges_off, cr_b, 4u) ||
            !check_range(ao, acc_out_off, vec_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (sm != nil && !check_range(sm, summary_off, 16u, 4u)) {
            return BM_ERR_ARG;
        }

        id<MTLBuffer> outs[2] = {ao, sm};
        size_t o_off[2] = {acc_out_off, summary_off};
        size_t o_len[2] = {vec_b, sm != nil ? 16u : 0u};
        id<MTLBuffer> ins[5] = {pm, vb, rb, pb, cr};
        size_t i_off[5] = {pos_mass_off, vel_off, rho_off, pressure_off,
                           cell_ranges_off};
        size_t i_len[5] = {vec_b, vec_b, sc_b, sc_b, cr_b};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 2, ins, i_off, i_len, 5) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        BmSphScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_forces_core(
            ctx, mcb, sc, pm, pos_mass_off, vb, vel_off, rb, rho_off, pb,
            pressure_off, nil, 0u, cr, cell_ranges_off, ao, acc_out_off, sm,
            summary_off, nil, 0u, params, 0u, params->n, 1);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

static bm_status check_step_bufs(id<MTLBuffer> pi, size_t pio, id<MTLBuffer> vi,
                                 size_t vio, id<MTLBuffer> po, size_t poo,
                                 id<MTLBuffer> vo, size_t voo, id<MTLBuffer> ro,
                                 size_t roo, id<MTLBuffer> oo, size_t ooo,
                                 id<MTLBuffer> sm, size_t smo, uint32_t n)
{
    const size_t vec_b = (size_t)n * 16u;
    const size_t sc_b = (size_t)n * 4u;
    if (!check_range(pi, pio, vec_b, 4u) || !check_range(vi, vio, vec_b, 4u) ||
        !check_range(po, poo, vec_b, 4u) || !check_range(vo, voo, vec_b, 4u)) {
        return BM_ERR_ARG;
    }
    if (ro != nil && !check_range(ro, roo, sc_b, 4u)) return BM_ERR_ARG;
    if (oo != nil && !check_range(oo, ooo, sc_b, 4u)) return BM_ERR_ARG;
    if (sm != nil && !check_range(sm, smo, 16u, 4u)) return BM_ERR_ARG;

    if (bufs_partial_overlap(po, poo, vec_b, pi, pio, vec_b) ||
        bufs_partial_overlap(vo, voo, vec_b, vi, vio, vec_b) ||
        bufs_overlap(po, poo, vec_b, vi, vio, vec_b) ||
        bufs_overlap(vo, voo, vec_b, pi, pio, vec_b) ||
        bufs_overlap(po, poo, vec_b, vo, voo, vec_b)) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> extra_outs[3] = {ro, oo, sm};
    size_t eo_off[3] = {roo, ooo, smo};
    size_t eo_len[3] = {ro != nil ? sc_b : 0u, oo != nil ? sc_b : 0u,
                        sm != nil ? 16u : 0u};
    id<MTLBuffer> other[4] = {pi, vi, po, vo};
    size_t ot_off[4] = {pio, vio, poo, voo};
    size_t ot_len[4] = {vec_b, vec_b, vec_b, vec_b};
    return check_m_x_n_overlaps(extra_outs, eo_off, eo_len, 3, other, ot_off,
                                ot_len, 4);
}

bm_status bm_gpu_sph_wcsph_step_f32_encode(
    bm_gpu_sph *ctx, void *cb, void *pos_mass_in_buf, size_t pos_mass_in_off,
    void *vel_in_buf, size_t vel_in_off, void *pos_mass_out_buf,
    size_t pos_mass_out_off, void *vel_out_buf, size_t vel_out_off,
    void *rho_out_buf, size_t rho_out_off, void *orig_id_out_buf,
    size_t orig_id_out_off, void *summary_buf, size_t summary_off,
    const bm_sph_wcsph_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status pst = bm_sph_wcsph_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> pi = (__bridge id<MTLBuffer>)pos_mass_in_buf;
        id<MTLBuffer> vi = (__bridge id<MTLBuffer>)vel_in_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)pos_mass_out_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)vel_out_buf;
        id<MTLBuffer> ro = (__bridge id<MTLBuffer>)rho_out_buf;
        id<MTLBuffer> oo = (__bridge id<MTLBuffer>)orig_id_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        bm_status bst = check_step_bufs(pi, pos_mass_in_off, vi, vel_in_off, po,
                                        pos_mass_out_off, vo, vel_out_off, ro,
                                        rho_out_off, oo, orig_id_out_off, sm,
                                        summary_off, params->n);
        if (bst != BM_OK) return bst;

        BmSphScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_wcsph_core(
            ctx, mcb, sc, pi, pos_mass_in_off, vi, vel_in_off, po,
            pos_mass_out_off, vo, vel_out_off, ro, rho_out_off, oo,
            orig_id_out_off, sm, summary_off, nil, 0u, params);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_sph_dfsph_step_f32_encode(
    bm_gpu_sph *ctx, void *cb, void *pos_mass_in_buf, size_t pos_mass_in_off,
    void *vel_in_buf, size_t vel_in_off, void *pos_mass_out_buf,
    size_t pos_mass_out_off, void *vel_out_buf, size_t vel_out_off,
    void *rho_out_buf, size_t rho_out_off, void *orig_id_out_buf,
    size_t orig_id_out_off, void *summary_buf, size_t summary_off,
    const bm_sph_dfsph_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status pst = bm_sph_dfsph_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> pi = (__bridge id<MTLBuffer>)pos_mass_in_buf;
        id<MTLBuffer> vi = (__bridge id<MTLBuffer>)vel_in_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)pos_mass_out_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)vel_out_buf;
        id<MTLBuffer> ro = (__bridge id<MTLBuffer>)rho_out_buf;
        id<MTLBuffer> oo = (__bridge id<MTLBuffer>)orig_id_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        bm_status bst = check_step_bufs(pi, pos_mass_in_off, vi, vel_in_off, po,
                                        pos_mass_out_off, vo, vel_out_off, ro,
                                        rho_out_off, oo, orig_id_out_off, sm,
                                        summary_off, params->n);
        if (bst != BM_OK) return bst;

        BmSphScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_dfsph_core(
            ctx, mcb, sc, pi, pos_mass_in_off, vi, vel_in_off, po,
            pos_mass_out_off, vo, vel_out_off, ro, rho_out_off, oo,
            orig_id_out_off, sm, summary_off, nil, 0u, params);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_sph_neighbor_query_f32_encode(
    bm_gpu_sph *ctx, void *cb, void *pos_mass_buf, size_t pos_mass_off,
    void *rho_buf, size_t rho_off, void *attr_in_buf, size_t attr_in_off,
    void *cell_ranges_buf, size_t cell_ranges_off, void *attr_out_buf,
    size_t attr_out_off, void *neighbor_count_out_buf,
    size_t neighbor_count_out_off, void *summary_buf, size_t summary_off,
    const bm_sph_query_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status pst = bm_sph_query_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> pm = (__bridge id<MTLBuffer>)pos_mass_buf;
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)rho_buf;
        id<MTLBuffer> ai = (__bridge id<MTLBuffer>)attr_in_buf;
        id<MTLBuffer> cr = (__bridge id<MTLBuffer>)cell_ranges_buf;
        id<MTLBuffer> ao = (__bridge id<MTLBuffer>)attr_out_buf;
        id<MTLBuffer> nc = (__bridge id<MTLBuffer>)neighbor_count_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        const size_t n = params->n;
        const size_t vec_b = n * 16u;
        const size_t sc_b = n * 4u;
        const size_t attr_b = n * (size_t)params->n_channels * 4u;
        const size_t cr_b = (size_t)params->grid.nx * (size_t)params->grid.ny *
                            (size_t)params->grid.nz * 8u;
        if (!check_range(pm, pos_mass_off, vec_b, 4u) ||
            !check_range(rb, rho_off, sc_b, 4u) ||
            !check_range(ai, attr_in_off, attr_b, 4u) ||
            !check_range(cr, cell_ranges_off, cr_b, 4u) ||
            !check_range(ao, attr_out_off, attr_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (nc != nil && !check_range(nc, neighbor_count_out_off, sc_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (sm != nil && !check_range(sm, summary_off, 16u, 4u)) {
            return BM_ERR_ARG;
        }

        id<MTLBuffer> outs[3] = {ao, nc, sm};
        size_t o_off[3] = {attr_out_off, neighbor_count_out_off, summary_off};
        size_t o_len[3] = {attr_b, nc != nil ? sc_b : 0u, sm != nil ? 16u : 0u};
        id<MTLBuffer> ins[4] = {pm, rb, ai, cr};
        size_t i_off[4] = {pos_mass_off, rho_off, attr_in_off, cell_ranges_off};
        size_t i_len[4] = {vec_b, sc_b, attr_b, cr_b};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 3, ins, i_off, i_len, 4) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        BmSphScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_query_core(
            ctx, mcb, sc, pm, pos_mass_off, rb, rho_off, ai, attr_in_off, cr,
            cell_ranges_off, ao, attr_out_off, nc, neighbor_count_out_off, sm,
            summary_off, nil, 0u, params, 0u, params->n, 1);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

// ---------------------------------------------------------------------------
// Public Synchronous APIs (AUTO, GPU, CPU, & Whole-Machine BM_SPH_HETERO)
// ---------------------------------------------------------------------------

// 1. Synchronous Build Grid
bm_status bm_gpu_sph_build_grid_f32(bm_gpu_sph *ctx, void *pos_mass_in_buf,
                                    void *vel_in_buf, void *orig_id_in_buf,
                                    void *pos_mass_out_buf, void *vel_out_buf,
                                    void *orig_id_out_buf,
                                    void *cell_ranges_out_buf,
                                    const bm_sph_build_grid_params *params,
                                    bm_sph_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_sph_build_grid_params_check(params);
    if (pst != BM_OK) return pst;
    if ((vel_in_buf == NULL) != (vel_out_buf == NULL)) return BM_ERR_ARG;

    @autoreleasepool {
        id<MTLBuffer> pi = (__bridge id<MTLBuffer>)pos_mass_in_buf;
        id<MTLBuffer> vi = (__bridge id<MTLBuffer>)vel_in_buf;
        id<MTLBuffer> oi = (__bridge id<MTLBuffer>)orig_id_in_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)pos_mass_out_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)vel_out_buf;
        id<MTLBuffer> oo = (__bridge id<MTLBuffer>)orig_id_out_buf;
        id<MTLBuffer> cr = (__bridge id<MTLBuffer>)cell_ranges_out_buf;

        const size_t n = params->n;
        const size_t vec_b = n * 16u;
        const size_t id_b = n * 4u;
        const size_t cr_b = (size_t)params->grid.nx * (size_t)params->grid.ny *
                            (size_t)params->grid.nz * 8u;
        if (!check_range(pi, 0u, vec_b, 4u) ||
            !check_range(po, 0u, vec_b, 4u) ||
            !check_range(oo, 0u, id_b, 4u) ||
            !check_range(cr, 0u, cr_b, 4u) ||
            (vi != nil && (!check_range(vi, 0u, vec_b, 4u) ||
                           !check_range(vo, 0u, vec_b, 4u))) ||
            (oi != nil && !check_range(oi, 0u, id_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[4] = {po, vo, oo, cr};
        size_t o_off[4] = {0u, 0u, 0u, 0u};
        size_t o_len[4] = {vec_b, vo != nil ? vec_b : 0u, id_b, cr_b};
        id<MTLBuffer> ins[3] = {pi, vi, oi};
        size_t i_off[3] = {0u, 0u, 0u};
        size_t i_len[3] = {vec_b, vi != nil ? vec_b : 0u,
                           oi != nil ? id_b : 0u};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 4, ins, i_off, i_len, 3) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_private_buf(pi) || is_private_buf(vi) ||
                             is_private_buf(oi) || is_private_buf(po) ||
                             is_private_buf(vo) || is_private_buf(oo) ||
                             is_private_buf(cr);
        if ((ctx->mode == BM_SPH_CPU || ctx->mode == BM_SPH_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work = (uint64_t)params->n;
        const bm_sph_mode eff =
            resolve_mode(ctx, any_priv, work, SPH_AUTO_GRID_MIN_WORK);
        if (eff == BM_SPH_CPU) {
            bm_sph_build_grid_params thr = *params;
            thr.threads = auto_cpu_threads(ctx, 1, work, params->threads);
            return bm_cpu_sph_build_grid_f32(
                (const float *)pi.contents,
                vi != nil ? (const float *)vi.contents : NULL,
                oi != nil ? (const uint32_t *)oi.contents : NULL,
                (float *)po.contents, vo != nil ? (float *)vo.contents : NULL,
                (uint32_t *)oo.contents, (uint32_t *)cr.contents, &thr, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmSphScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, SPH_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> st_buf = sc->_sh[SPH_SC_SH_STAT];
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status est = encode_build_grid_core(
            ctx, cb, sc, pi, 0u, vi, 0u, oi, 0u, po, 0u, vo, 0u, oo, 0u, cr, 0u,
            st_buf, 0u, st_buf, 16u, params);
        if (est != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return est;
        }
        double gns = 0.0;
        bm_status wst =
            commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
        if (wst != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return wst;
        }
        bm_status fst =
            summary_err_to_status(((const float *)st_buf.contents)[3]);
        pthread_mutex_unlock(&ctx->lock);
        if (fst == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->n;
            info->gpu_ns = gns;
        }
        return fst;
    }
}

// 2. Synchronous Density & Tait Pressure (GPU / CPU / Whole-Machine HETERO)
bm_status bm_gpu_sph_density_pressure_f32(bm_gpu_sph *ctx, void *pos_mass_buf,
                                          void *cell_ranges_buf,
                                          void *rho_out_buf,
                                          void *pressure_out_buf,
                                          const bm_sph_density_params *params,
                                          bm_sph_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_sph_density_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLBuffer> pm = (__bridge id<MTLBuffer>)pos_mass_buf;
        id<MTLBuffer> cr = (__bridge id<MTLBuffer>)cell_ranges_buf;
        id<MTLBuffer> ro = (__bridge id<MTLBuffer>)rho_out_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)pressure_out_buf;

        const size_t n = params->n;
        const size_t vec_b = n * 16u;
        const size_t sc_b = n * 4u;
        const size_t cr_b = (size_t)params->grid.nx * (size_t)params->grid.ny *
                            (size_t)params->grid.nz * 8u;
        if (!check_range(pm, 0u, vec_b, 4u) ||
            !check_range(cr, 0u, cr_b, 4u) ||
            !check_range(ro, 0u, sc_b, 4u) ||
            (po != nil && !check_range(po, 0u, sc_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {ro, po};
        size_t o_off[2] = {0u, 0u};
        size_t o_len[2] = {sc_b, po != nil ? sc_b : 0u};
        id<MTLBuffer> ins[2] = {pm, cr};
        size_t i_off[2] = {0u, 0u};
        size_t i_len[2] = {vec_b, cr_b};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 2, ins, i_off, i_len, 2) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_private_buf(pm) || is_private_buf(cr) ||
                             is_private_buf(ro) || is_private_buf(po);
        if ((ctx->mode == BM_SPH_CPU || ctx->mode == BM_SPH_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work = (uint64_t)params->n;
        const bm_sph_mode eff =
            resolve_mode(ctx, any_priv, work, SPH_AUTO_DENSITY_MIN_WORK);
        if (eff == BM_SPH_CPU) {
            bm_sph_density_params thr = *params;
            thr.threads = auto_cpu_threads(ctx, 0, work, params->threads);
            return bm_cpu_sph_density_pressure_f32(
                (const float *)pm.contents, (const uint32_t *)cr.contents,
                (float *)ro.contents, po != nil ? (float *)po.contents : NULL,
                &thr, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmSphScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, SPH_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> st_buf = sc->_sh[SPH_SC_SH_STAT];
        const uint32_t total = params->n;

        if (eff == BM_SPH_GPU) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_density_core(ctx, cb, sc, pm, 0u, cr, 0u, ro,
                                                0u, po, 0u, st_buf, 0u, st_buf,
                                                16u, params, 0u, total, 1);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            bm_status fst =
                summary_err_to_status(((const float *)st_buf.contents)[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        // BM_SPH_HETERO: 128B cache-line-disjoint GPU [0, gpu_n) + CPU [gpu_n, n)
        const uint64_t kv[6] = {
            total,
            (uint64_t)params->grid.nx | ((uint64_t)params->grid.ny << 16u) |
                ((uint64_t)params->grid.nz << 32u),
            (uint64_t)params->kernel,
            po != nil ? 1ull : 0ull,
            (uint64_t)params->flags,
            (uint64_t)(params->gamma * 100.0f)};
        const uint64_t key = shape_key_sph(kv, 6);
        const double init_frac = 0.72;
        const double frac = hetero_choose_frac(ctx, SPH_OP_DENSITY, key,
                                               (double)total, init_frac);
        if (frac <= 0.0) {
            hetero_record_cpu_fallback(ctx, SPH_OP_DENSITY, key, init_frac);
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_sph_density_pressure_f32(
                (const float *)pm.contents, (const uint32_t *)cr.contents,
                (float *)ro.contents, po != nil ? (float *)po.contents : NULL,
                params, info);
        }
        const uint64_t align = 32ull; // 32 floats = 128 B cache line
        const uint32_t gpu_n = compute_aligned_gpu_count(total, align, frac);
        if (gpu_n >= total) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_density_core(ctx, cb, sc, pm, 0u, cr, 0u, ro,
                                                0u, po, 0u, st_buf, 0u, st_buf,
                                                16u, params, 0u, total, 1);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            bm_status fst =
                summary_err_to_status(((const float *)st_buf.contents)[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        const int cal_wait = want_hetero_cal_wait(ctx, SPH_OP_DENSITY, key);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status est = encode_density_core(ctx, cb, sc, pm, 0u, cr, 0u, ro, 0u,
                                            po, 0u, st_buf, 0u, st_buf, 16u,
                                            params, 0u, gpu_n, 1);
        if (est != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return est;
        }
        const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
        if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
        const uint64_t t_c0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = bm_cpu_sph_density_pressure_range(
            (const float *)pm.contents, (const uint32_t *)cr.contents,
            (float *)ro.contents, po != nil ? (float *)po.contents : NULL,
            params, gpu_n, total);
        const uint64_t t_c1 = bm_cpu_now_ns();

        bm_status wst = BM_OK;
        uint64_t gns_u = 0ull;
        if (sig == 0ull) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) wst = BM_ERR_GPU;
            else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                gns_u = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
            }
        } else {
            wst = wait_event_spin(ctx, sig);
            if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                wst = BM_ERR_GPU;
            }
        }
        const uint64_t t_end = bm_cpu_now_ns();
        bm_status gst =
            wst == BM_OK
                ? summary_err_to_status(((const float *)st_buf.contents)[3])
                : wst;
        bm_status fst = merge_err(gst, cst);
        if (fst == BM_OK) {
            const uint64_t lns =
                (sig == 0ull && gns_u > 0ull)
                    ? measure_gpu_launch_ns(cb, t_end - t_c0, gns_u,
                                            t_c1 - t_c0)
                    : 0ull;
            hetero_record(ctx, SPH_OP_DENSITY, key, (double)gpu_n,
                          (double)(total - gpu_n), gns_u, t_c1 - t_c0, lns,
                          t_end - t_c0, t_end, sig == 0ull);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (fst == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_n;
            info->cpu_items = total - gpu_n;
            info->gpu_ns = (double)gns_u;
        }
        return fst;
    }
}

// 3. Synchronous Symmetric Forces (GPU / CPU / Whole-Machine HETERO)
bm_status bm_gpu_sph_forces_f32(bm_gpu_sph *ctx, void *pos_mass_buf,
                                void *vel_buf, void *rho_buf,
                                void *pressure_buf, void *cell_ranges_buf,
                                void *acc_out_buf,
                                const bm_sph_forces_params *params,
                                bm_sph_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_sph_forces_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLBuffer> pm = (__bridge id<MTLBuffer>)pos_mass_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vel_buf;
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)rho_buf;
        id<MTLBuffer> pb = (__bridge id<MTLBuffer>)pressure_buf;
        id<MTLBuffer> cr = (__bridge id<MTLBuffer>)cell_ranges_buf;
        id<MTLBuffer> ao = (__bridge id<MTLBuffer>)acc_out_buf;

        const size_t n = params->n;
        const size_t vec_b = n * 16u;
        const size_t sc_b = n * 4u;
        const size_t cr_b = (size_t)params->grid.nx * (size_t)params->grid.ny *
                            (size_t)params->grid.nz * 8u;
        if (!check_range(pm, 0u, vec_b, 4u) ||
            !check_range(vb, 0u, vec_b, 4u) ||
            !check_range(rb, 0u, sc_b, 4u) ||
            !check_range(pb, 0u, sc_b, 4u) ||
            !check_range(cr, 0u, cr_b, 4u) ||
            !check_range(ao, 0u, vec_b, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[1] = {ao};
        size_t o_off[1] = {0u};
        size_t o_len[1] = {vec_b};
        id<MTLBuffer> ins[5] = {pm, vb, rb, pb, cr};
        size_t i_off[5] = {0u, 0u, 0u, 0u, 0u};
        size_t i_len[5] = {vec_b, vec_b, sc_b, sc_b, cr_b};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 1, ins, i_off, i_len, 5) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_private_buf(pm) || is_private_buf(vb) ||
                             is_private_buf(rb) || is_private_buf(pb) ||
                             is_private_buf(cr) || is_private_buf(ao);
        if ((ctx->mode == BM_SPH_CPU || ctx->mode == BM_SPH_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work = (uint64_t)params->n;
        const bm_sph_mode eff =
            resolve_mode(ctx, any_priv, work, SPH_AUTO_FORCES_MIN_WORK);
        if (eff == BM_SPH_CPU) {
            bm_sph_forces_params thr = *params;
            thr.threads = auto_cpu_threads(ctx, 0, work, params->threads);
            return bm_cpu_sph_forces_f32(
                (const float *)pm.contents, (const float *)vb.contents,
                (const float *)rb.contents, (const float *)pb.contents,
                (const uint32_t *)cr.contents, (float *)ao.contents, &thr,
                info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmSphScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, SPH_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> st_buf = sc->_sh[SPH_SC_SH_STAT];
        const uint32_t total = params->n;

        if (eff == BM_SPH_GPU) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_forces_core(
                ctx, cb, sc, pm, 0u, vb, 0u, rb, 0u, pb, 0u, nil, 0u, cr, 0u,
                ao, 0u, st_buf, 0u, st_buf, 16u, params, 0u, total, 1);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            bm_status fst =
                summary_err_to_status(((const float *)st_buf.contents)[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        // BM_SPH_HETERO: 128B-disjoint GPU + CPU (2-stage when surface_tension > 0)
        const int do_st = (params->surface_tension > 0.0f);
        int cells_checked = 0;
        id<MTLBuffer> sh_nrm = nil;
        uint64_t gns_stage1 = 0ull;
        if (do_st) {
            if (!ensure_sh(sc, ctx->dev, SPH_SC_SH_NRM, vec_b)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            sh_nrm = sc->_sh[SPH_SC_SH_NRM];
            const uint64_t nkv[3] = {
                total,
                (uint64_t)params->grid.nx | ((uint64_t)params->grid.ny << 16u) |
                    ((uint64_t)params->grid.nz << 32u),
                (uint64_t)params->kernel};
            const uint64_t nkey = shape_key_sph(nkv, 3);
            const double n_init = 0.72;
            const double n_frac = hetero_choose_frac(ctx, SPH_OP_NORMALS, nkey,
                                                     (double)total, n_init);
            if (n_frac <= 0.0) {
                hetero_record_cpu_fallback(ctx, SPH_OP_NORMALS, nkey, n_init);
                bm_status nst = bm_cpu_sph_normals_range(
                    (const float *)pm.contents, (const float *)rb.contents,
                    (const uint32_t *)cr.contents, (float *)sh_nrm.contents,
                    params, 0u, total);
                if (nst != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return nst;
                }
            } else {
                const uint32_t ngpu =
                    compute_aligned_gpu_count(total, 8ull, n_frac);
                const int ncal =
                    want_hetero_cal_wait(ctx, SPH_OP_NORMALS, nkey);
                id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
                if (cb1 == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                bm_status est1 = encode_normals_core(
                    ctx, cb1, sc, pm, 0u, rb, 0u, cr, 0u, sh_nrm, 0u, st_buf,
                    0u, st_buf, 16u, params, 0u, ngpu, 1);
                if (est1 != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return est1;
                }
                const uint64_t sig1 =
                    (ncal || info != NULL) ? 0ull : ++ctx->signal;
                if (sig1 != 0ull) [cb1 encodeSignalEvent:ctx->event value:sig1];
                const uint64_t tn0 = bm_cpu_now_ns();
                [cb1 commit];
                bm_status cst1 = BM_OK;
                if (ngpu < total) {
                    cst1 = bm_cpu_sph_normals_range(
                        (const float *)pm.contents, (const float *)rb.contents,
                        (const uint32_t *)cr.contents, (float *)sh_nrm.contents,
                        params, ngpu, total);
                }
                const uint64_t tn1 = bm_cpu_now_ns();
                bm_status wst1 = BM_OK;
                if (sig1 == 0ull) {
                    [cb1 waitUntilCompleted];
                    if (cb1.status != MTLCommandBufferStatusCompleted) {
                        wst1 = BM_ERR_GPU;
                    } else if (cb1.GPUEndTime > cb1.GPUStartTime &&
                               cb1.GPUStartTime > 0.0) {
                        gns_stage1 =
                            (uint64_t)((cb1.GPUEndTime - cb1.GPUStartTime) *
                                       1e9);
                    }
                } else {
                    wst1 = wait_event_spin(ctx, sig1);
                    if (wst1 == BM_OK &&
                        cb1.status == MTLCommandBufferStatusError) {
                        wst1 = BM_ERR_GPU;
                    }
                }
                const uint64_t tn_end = bm_cpu_now_ns();
                bm_status gst1 =
                    wst1 == BM_OK
                        ? summary_err_to_status(
                              ((const float *)st_buf.contents)[3])
                        : wst1;
                bm_status fst1 = merge_err(gst1, cst1);
                if (fst1 != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return fst1;
                }
                cells_checked = 1;
                if (ngpu < total) {
                    const uint64_t lns1 =
                        (sig1 == 0ull && gns_stage1 > 0ull)
                            ? measure_gpu_launch_ns(cb1, tn_end - tn0,
                                                    gns_stage1, tn1 - tn0)
                            : 0ull;
                    hetero_record(ctx, SPH_OP_NORMALS, nkey, (double)ngpu,
                                  (double)(total - ngpu), gns_stage1, tn1 - tn0,
                                  lns1, tn_end - tn0, tn_end, sig1 == 0ull);
                }
            }
        }

        const uint64_t kv[6] = {
            total,
            (uint64_t)params->grid.nx | ((uint64_t)params->grid.ny << 16u) |
                ((uint64_t)params->grid.nz << 32u),
            (uint64_t)params->kernel,
            params->viscosity > 0.0f ? 1ull : 0ull,
            params->alpha_visc > 0.0f ? 1ull : 0ull,
            do_st ? 1ull : 0ull};
        const uint64_t key = shape_key_sph(kv, 6);
        const double init_frac = 0.72;
        const double frac = hetero_choose_frac(ctx, SPH_OP_FORCES, key,
                                               (double)total, init_frac);
        if (frac <= 0.0) {
            hetero_record_cpu_fallback(ctx, SPH_OP_FORCES, key, init_frac);
            if (!do_st) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_sph_forces_f32(
                    (const float *)pm.contents, (const float *)vb.contents,
                    (const float *)rb.contents, (const float *)pb.contents,
                    (const uint32_t *)cr.contents, (float *)ao.contents, params,
                    info);
            }
            bm_status cst = bm_cpu_sph_forces_range(
                (const float *)pm.contents, (const float *)vb.contents,
                (const float *)rb.contents, (const float *)pb.contents,
                (const float *)sh_nrm.contents, (const uint32_t *)cr.contents,
                (float *)ao.contents, params, 0u, total);
            if (!cells_checked) {
                const uint32_t *crp = (const uint32_t *)cr.contents;
                const uint32_t ncells =
                    params->grid.nx * params->grid.ny * params->grid.nz;
                bm_status crst = BM_OK;
                for (uint32_t ci = 0u; ci < ncells; ci++) {
                    if (crp[2u * ci] > crp[2u * ci + 1u] ||
                        crp[2u * ci + 1u] > total) {
                        crst = BM_ERR_RANGE;
                        break;
                    }
                }
                cst = merge_err(cst, crst);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (cst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->cpu_items = total;
                info->gpu_ns = (double)gns_stage1;
            }
            return cst;
        }
        const uint64_t align = 8ull; // 8 vec4 = 128 B cache line
        const uint32_t gpu_n = compute_aligned_gpu_count(total, align, frac);
        if (gpu_n >= total) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_forces_core(
                ctx, cb, sc, pm, 0u, vb, 0u, rb, 0u, pb, 0u, sh_nrm, 0u, cr, 0u,
                ao, 0u, st_buf, 0u, st_buf, 16u, params, 0u, total,
                cells_checked ? 0 : 1);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = (double)gns_stage1;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            bm_status fst =
                summary_err_to_status(((const float *)st_buf.contents)[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        const int cal_wait = want_hetero_cal_wait(ctx, SPH_OP_FORCES, key);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status est = encode_forces_core(
            ctx, cb, sc, pm, 0u, vb, 0u, rb, 0u, pb, 0u, sh_nrm, 0u, cr, 0u, ao,
            0u, st_buf, 0u, st_buf, 16u, params, 0u, gpu_n,
            cells_checked ? 0 : 1);
        if (est != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return est;
        }
        const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
        if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
        const uint64_t t_c0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = bm_cpu_sph_forces_range(
            (const float *)pm.contents, (const float *)vb.contents,
            (const float *)rb.contents, (const float *)pb.contents,
            sh_nrm != nil ? (const float *)sh_nrm.contents : NULL,
            (const uint32_t *)cr.contents, (float *)ao.contents, params, gpu_n,
            total);
        const uint64_t t_c1 = bm_cpu_now_ns();

        bm_status wst = BM_OK;
        uint64_t gns_u = 0ull;
        if (sig == 0ull) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) wst = BM_ERR_GPU;
            else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                gns_u = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
            }
        } else {
            wst = wait_event_spin(ctx, sig);
            if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                wst = BM_ERR_GPU;
            }
        }
        const uint64_t t_end = bm_cpu_now_ns();
        bm_status gst =
            wst == BM_OK
                ? summary_err_to_status(((const float *)st_buf.contents)[3])
                : wst;
        bm_status fst = merge_err(gst, cst);
        if (fst == BM_OK) {
            const uint64_t lns =
                (sig == 0ull && gns_u > 0ull)
                    ? measure_gpu_launch_ns(cb, t_end - t_c0, gns_u,
                                            t_c1 - t_c0)
                    : 0ull;
            hetero_record(ctx, SPH_OP_FORCES, key, (double)gpu_n,
                          (double)(total - gpu_n), gns_u, t_c1 - t_c0, lns,
                          t_end - t_c0, t_end, sig == 0ull);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (fst == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_n;
            info->cpu_items = total - gpu_n;
            info->gpu_ns = (double)(gns_stage1 + gns_u);
        }
        return fst;
    }
}

// 4. Synchronous Multi-Substep WCSPH Step
bm_status bm_gpu_sph_wcsph_step_f32(bm_gpu_sph *ctx, void *pos_mass_in_buf,
                                    void *vel_in_buf, void *pos_mass_out_buf,
                                    void *vel_out_buf, void *rho_out_buf,
                                    void *orig_id_out_buf,
                                    const bm_sph_wcsph_params *params,
                                    bm_sph_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_sph_wcsph_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLBuffer> pi = (__bridge id<MTLBuffer>)pos_mass_in_buf;
        id<MTLBuffer> vi = (__bridge id<MTLBuffer>)vel_in_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)pos_mass_out_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)vel_out_buf;
        id<MTLBuffer> ro = (__bridge id<MTLBuffer>)rho_out_buf;
        id<MTLBuffer> oo = (__bridge id<MTLBuffer>)orig_id_out_buf;

        bm_status bst = check_step_bufs(pi, 0u, vi, 0u, po, 0u, vo, 0u, ro, 0u,
                                        oo, 0u, nil, 0u, params->n);
        if (bst != BM_OK) return bst;

        const int any_priv = is_private_buf(pi) || is_private_buf(vi) ||
                             is_private_buf(po) || is_private_buf(vo) ||
                             is_private_buf(ro) || is_private_buf(oo);
        if ((ctx->mode == BM_SPH_CPU || ctx->mode == BM_SPH_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work =
            (uint64_t)params->n * (uint64_t)params->n_substeps;
        const bm_sph_mode eff =
            resolve_mode(ctx, any_priv, work, SPH_AUTO_WCSPH_MIN_WORK);
        if (eff == BM_SPH_CPU) {
            bm_sph_wcsph_params thr = *params;
            thr.threads = auto_cpu_threads(ctx, 1, work, params->threads);
            return bm_cpu_sph_wcsph_step_f32(
                (const float *)pi.contents, (const float *)vi.contents,
                (float *)po.contents, (float *)vo.contents,
                ro != nil ? (float *)ro.contents : NULL,
                oo != nil ? (uint32_t *)oo.contents : NULL, &thr, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmSphScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, SPH_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> st_buf = sc->_sh[SPH_SC_SH_STAT];
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status est = encode_wcsph_core(ctx, cb, sc, pi, 0u, vi, 0u, po, 0u,
                                          vo, 0u, ro, 0u, oo, 0u, st_buf, 0u,
                                          st_buf, 16u, params);
        if (est != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return est;
        }
        double gns = 0.0;
        bm_status wst =
            commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
        if (wst != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return wst;
        }
        bm_status fst =
            summary_err_to_status(((const float *)st_buf.contents)[3]);
        pthread_mutex_unlock(&ctx->lock);
        if (fst == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->n;
            info->gpu_ns = gns;
        }
        return fst;
    }
}

// 5. Synchronous Multi-Substep DFSPH Step
bm_status bm_gpu_sph_dfsph_step_f32(bm_gpu_sph *ctx, void *pos_mass_in_buf,
                                    void *vel_in_buf, void *pos_mass_out_buf,
                                    void *vel_out_buf, void *rho_out_buf,
                                    void *orig_id_out_buf,
                                    const bm_sph_dfsph_params *params,
                                    bm_sph_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_sph_dfsph_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLBuffer> pi = (__bridge id<MTLBuffer>)pos_mass_in_buf;
        id<MTLBuffer> vi = (__bridge id<MTLBuffer>)vel_in_buf;
        id<MTLBuffer> po = (__bridge id<MTLBuffer>)pos_mass_out_buf;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)vel_out_buf;
        id<MTLBuffer> ro = (__bridge id<MTLBuffer>)rho_out_buf;
        id<MTLBuffer> oo = (__bridge id<MTLBuffer>)orig_id_out_buf;

        bm_status bst = check_step_bufs(pi, 0u, vi, 0u, po, 0u, vo, 0u, ro, 0u,
                                        oo, 0u, nil, 0u, params->n);
        if (bst != BM_OK) return bst;

        const int any_priv = is_private_buf(pi) || is_private_buf(vi) ||
                             is_private_buf(po) || is_private_buf(vo) ||
                             is_private_buf(ro) || is_private_buf(oo);
        if ((ctx->mode == BM_SPH_CPU || ctx->mode == BM_SPH_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work =
            (uint64_t)params->n * (uint64_t)params->n_substeps;
        const bm_sph_mode eff =
            resolve_mode(ctx, any_priv, work, SPH_AUTO_DFSPH_MIN_WORK);
        if (eff == BM_SPH_CPU) {
            bm_sph_dfsph_params thr = *params;
            thr.threads = auto_cpu_threads(ctx, 0, work, params->threads);
            return bm_cpu_sph_dfsph_step_f32(
                (const float *)pi.contents, (const float *)vi.contents,
                (float *)po.contents, (float *)vo.contents,
                ro != nil ? (float *)ro.contents : NULL,
                oo != nil ? (uint32_t *)oo.contents : NULL, &thr, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmSphScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, SPH_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> st_buf = sc->_sh[SPH_SC_SH_STAT];
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status est = encode_dfsph_core(ctx, cb, sc, pi, 0u, vi, 0u, po, 0u,
                                          vo, 0u, ro, 0u, oo, 0u, st_buf, 0u,
                                          st_buf, 16u, params);
        if (est != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return est;
        }
        double gns = 0.0;
        bm_status wst =
            commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
        if (wst != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return wst;
        }
        const float *sf = (const float *)st_buf.contents;
        const uint32_t *su = (const uint32_t *)((const uint8_t *)st_buf.contents + 16u);
        bm_status fst = summary_err_to_status(sf[3]);
        const double de = (double)sf[1];
        const double ve = (double)sf[2];
        const uint32_t di = su[0], vi_it = su[1], dc = su[2], vc = su[3];
        pthread_mutex_unlock(&ctx->lock);
        if (fst == BM_OK && (!isfinite(de) || !isfinite(ve))) {
            fst = BM_ERR_NONFINITE;
        }
        if (fst == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->n;
            info->dens_iters = di;
            info->div_iters = vi_it;
            info->dens_converged = dc != 0u ? 1 : 0;
            info->div_converged = vc != 0u ? 1 : 0;
            info->max_dens_err = de;
            info->max_div_err = ve;
            info->gpu_ns = gns;
        }
        return fst;
    }
}

// 6. Synchronous Fixed-Radius Multi-Channel Neighbor Query (GPU / CPU / HETERO)
bm_status bm_gpu_sph_neighbor_query_f32(bm_gpu_sph *ctx, void *pos_mass_buf,
                                        void *rho_buf, void *attr_in_buf,
                                        void *cell_ranges_buf,
                                        void *attr_out_buf,
                                        void *neighbor_count_out_buf,
                                        const bm_sph_query_params *params,
                                        bm_sph_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_sph_query_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLBuffer> pm = (__bridge id<MTLBuffer>)pos_mass_buf;
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)rho_buf;
        id<MTLBuffer> ai = (__bridge id<MTLBuffer>)attr_in_buf;
        id<MTLBuffer> cr = (__bridge id<MTLBuffer>)cell_ranges_buf;
        id<MTLBuffer> ao = (__bridge id<MTLBuffer>)attr_out_buf;
        id<MTLBuffer> nc = (__bridge id<MTLBuffer>)neighbor_count_out_buf;

        const size_t n = params->n;
        const size_t vec_b = n * 16u;
        const size_t sc_b = n * 4u;
        const size_t attr_b = n * (size_t)params->n_channels * 4u;
        const size_t cr_b = (size_t)params->grid.nx * (size_t)params->grid.ny *
                            (size_t)params->grid.nz * 8u;
        if (!check_range(pm, 0u, vec_b, 4u) ||
            !check_range(rb, 0u, sc_b, 4u) ||
            !check_range(ai, 0u, attr_b, 4u) ||
            !check_range(cr, 0u, cr_b, 4u) ||
            !check_range(ao, 0u, attr_b, 4u) ||
            (nc != nil && !check_range(nc, 0u, sc_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {ao, nc};
        size_t o_off[2] = {0u, 0u};
        size_t o_len[2] = {attr_b, nc != nil ? sc_b : 0u};
        id<MTLBuffer> ins[4] = {pm, rb, ai, cr};
        size_t i_off[4] = {0u, 0u, 0u, 0u};
        size_t i_len[4] = {vec_b, sc_b, attr_b, cr_b};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 2, ins, i_off, i_len, 4) !=
            BM_OK) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_private_buf(pm) || is_private_buf(rb) ||
                             is_private_buf(ai) || is_private_buf(cr) ||
                             is_private_buf(ao) || is_private_buf(nc);
        if ((ctx->mode == BM_SPH_CPU || ctx->mode == BM_SPH_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work =
            (uint64_t)params->n * (uint64_t)params->n_channels;
        const bm_sph_mode eff =
            resolve_mode(ctx, any_priv, work, SPH_AUTO_QUERY_MIN_WORK);
        if (eff == BM_SPH_CPU) {
            bm_sph_query_params thr = *params;
            thr.threads = auto_cpu_threads(ctx, 0, work, params->threads);
            return bm_cpu_sph_neighbor_query_f32(
                (const float *)pm.contents, (const float *)rb.contents,
                (const float *)ai.contents, (const uint32_t *)cr.contents,
                (float *)ao.contents,
                nc != nil ? (uint32_t *)nc.contents : NULL, &thr, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmSphScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, SPH_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> st_buf = sc->_sh[SPH_SC_SH_STAT];
        const uint32_t total = params->n;

        if (eff == BM_SPH_GPU) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_query_core(
                ctx, cb, sc, pm, 0u, rb, 0u, ai, 0u, cr, 0u, ao, 0u, nc, 0u,
                st_buf, 0u, st_buf, 16u, params, 0u, total, 1);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            bm_status fst =
                summary_err_to_status(((const float *)st_buf.contents)[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        // BM_SPH_HETERO: 128B cache-line-disjoint GPU [0, gpu_n) + CPU [gpu_n, n)
        const uint64_t kv[6] = {
            total,
            params->n_channels,
            (uint64_t)params->grid.nx | ((uint64_t)params->grid.ny << 16u) |
                ((uint64_t)params->grid.nz << 32u),
            (uint64_t)params->kernel,
            (uint64_t)params->mode,
            nc != nil ? 1ull : 0ull};
        const uint64_t key = shape_key_sph(kv, 6);
        const double init_frac = 0.72;
        const double frac = hetero_choose_frac(ctx, SPH_OP_QUERY, key,
                                               (double)total, init_frac);
        if (frac <= 0.0) {
            hetero_record_cpu_fallback(ctx, SPH_OP_QUERY, key, init_frac);
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_sph_neighbor_query_f32(
                (const float *)pm.contents, (const float *)rb.contents,
                (const float *)ai.contents, (const uint32_t *)cr.contents,
                (float *)ao.contents,
                nc != nil ? (uint32_t *)nc.contents : NULL, params, info);
        }
        uint64_t align = cacheline_step_u64((uint64_t)params->n_channels * 4ull);
        if (nc != nil) align = lcm_u64(align, 32ull);
        const uint32_t gpu_n = compute_aligned_gpu_count(total, align, frac);
        if (gpu_n >= total) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_query_core(
                ctx, cb, sc, pm, 0u, rb, 0u, ai, 0u, cr, 0u, ao, 0u, nc, 0u,
                st_buf, 0u, st_buf, 16u, params, 0u, total, 1);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            bm_status fst =
                summary_err_to_status(((const float *)st_buf.contents)[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        const int cal_wait = want_hetero_cal_wait(ctx, SPH_OP_QUERY, key);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status est = encode_query_core(ctx, cb, sc, pm, 0u, rb, 0u, ai, 0u,
                                          cr, 0u, ao, 0u, nc, 0u, st_buf, 0u,
                                          st_buf, 16u, params, 0u, gpu_n, 1);
        if (est != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return est;
        }
        const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
        if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
        const uint64_t t_c0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = bm_cpu_sph_neighbor_query_range(
            (const float *)pm.contents, (const float *)rb.contents,
            (const float *)ai.contents, (const uint32_t *)cr.contents,
            (float *)ao.contents, nc != nil ? (uint32_t *)nc.contents : NULL,
            params, gpu_n, total);
        const uint64_t t_c1 = bm_cpu_now_ns();

        bm_status wst = BM_OK;
        uint64_t gns_u = 0ull;
        if (sig == 0ull) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) wst = BM_ERR_GPU;
            else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                gns_u = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
            }
        } else {
            wst = wait_event_spin(ctx, sig);
            if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                wst = BM_ERR_GPU;
            }
        }
        const uint64_t t_end = bm_cpu_now_ns();
        bm_status gst =
            wst == BM_OK
                ? summary_err_to_status(((const float *)st_buf.contents)[3])
                : wst;
        bm_status fst = merge_err(gst, cst);
        if (fst == BM_OK) {
            const uint64_t lns =
                (sig == 0ull && gns_u > 0ull)
                    ? measure_gpu_launch_ns(cb, t_end - t_c0, gns_u,
                                            t_c1 - t_c0)
                    : 0ull;
            hetero_record(ctx, SPH_OP_QUERY, key, (double)gpu_n,
                          (double)(total - gpu_n), gns_u, t_c1 - t_c0, lns,
                          t_end - t_c0, t_end, sig == 0ull);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (fst == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_n;
            info->cpu_items = total - gpu_n;
            info->gpu_ns = (double)gns_u;
        }
        return fst;
    }
}
