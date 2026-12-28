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
#include <baremetal/mat.h>
#include <baremetal/timing.h>

#define HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU validators and range workers from src/cpu_mat.c.
HIDDEN bm_status bm_mat_cpu_ch_range(const bm_mat_ch_desc *desc,
                                     const float *c_in, float *c_out,
                                     uint32_t b_lo, uint32_t b_hi,
                                     uint32_t threads, double *mean_c_out,
                                     double *free_e_out);
HIDDEN bm_status bm_mat_validate_homog(const bm_mat_homog_desc *desc,
                                       const float *lam, const float *mu,
                                       float *lam0_out, float *mu0_out);
HIDDEN bm_status bm_mat_validate_cp_range(const bm_mat_cp_desc *desc,
                                          const float *r_in, const float *g_in,
                                          const float *stress_in,
                                          const float *vel_grad, uint32_t b_lo,
                                          uint32_t b_hi, uint32_t threads);
HIDDEN bm_status bm_mat_validate_cp(const bm_mat_cp_desc *desc,
                                    const float *r_in, const float *g_in,
                                    const float *stress_in,
                                    const float *vel_grad, uint32_t threads);
HIDDEN bm_status bm_mat_cpu_cp_range(
    const bm_mat_cp_desc *desc, const float *r_in, const float *g_in,
    const float *stress_in, const float *vel_grad, uint32_t b_lo, uint32_t b_hi,
    float *r_out, float *g_out, float *stress_out, float *dp_out,
    uint32_t threads);
HIDDEN void bm_mat_eam_grid_dims(float lx, float ly, float lz, float rc,
                                 uint32_t *nx_o, uint32_t *ny_o,
                                 uint32_t *nz_o);
HIDDEN void bm_mat_eam_build_spline(const float *y, uint32_t K,
                                    int zero_end_slope, float *coeff4_out);
HIDDEN bm_status bm_mat_validate_eam(const bm_mat_eam_desc *desc,
                                     const float *pos, const float *phi_tab,
                                     const float *rho_tab, const float *emb_tab);
HIDDEN bm_status bm_mat_eam_build_cells_cpu(const float *pos, uint32_t n,
                                            float lx, float ly, float lz,
                                            uint32_t nx, uint32_t ny,
                                            uint32_t nz, float *spos4_out,
                                            uint32_t *sorig_out,
                                            uint32_t *cstart_out);
HIDDEN bm_status bm_mat_eam_pass1_range_cpu(
    const bm_mat_eam_desc *desc, float *spos4, float *sFi,
    const uint32_t *cstart, const float *rho_c4, const float *emb_c4,
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t s_lo, uint32_t s_hi,
    uint32_t threads);
HIDDEN bm_status bm_mat_eam_pass2_range_cpu(
    const bm_mat_eam_desc *desc, const float *spos4, const float *sFi,
    const uint32_t *cstart, const float *phi_c4, const float *rho_c4,
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t s_lo, uint32_t s_hi,
    float *sforce_e4_out, double virial6_out[6], uint32_t threads);
HIDDEN void bm_mat_eam_scatter_cpu(const float *sforce_e4,
                                   const uint32_t *sorig, float *force_out,
                                   float *energy_out, uint32_t n,
                                   uint32_t threads);
HIDDEN bm_status bm_mat_validate_xrd(const bm_mat_xrd_desc *desc,
                                     const float *pos, const uint32_t *species,
                                     const float *form_factors,
                                     const float *q_vals);
HIDDEN bm_status bm_mat_cpu_xrd_direct_range(
    const bm_mat_xrd_desc *desc, const float *pos, const uint32_t *species,
    const float *form_factors, const float *q_vals, uint32_t q_lo,
    uint32_t q_hi, float *intensity_out, uint32_t threads);
HIDDEN bm_status bm_mat_cpu_xrd_hist_rows(const bm_mat_xrd_desc *desc,
                                          const float *pos,
                                          const uint32_t *species,
                                          uint32_t row_lo, uint32_t row_hi,
                                          uint64_t *hist_out, uint32_t threads);
HIDDEN bm_status bm_mat_cpu_xrd_hist_to_iq(
    const bm_mat_xrd_desc *desc, const uint32_t *species,
    const float *form_factors, const float *q_vals, const uint64_t *hist64,
    float *intensity_out, uint32_t threads);

// ---------------------------------------------------------------------------
// Constants, Validation Helpers, and Host/MSL Parameter Structs
// ---------------------------------------------------------------------------

#define MAT_PI 3.14159265358979323846264338327950288
#define MAT_TWO_PI 6.28318530717958647692528676655900577
#define MAT_SPIN_TIMEOUT_NS 60000000000ull
#define MAT_TG 256u
#define MAT_ST_RANGE 1u
#define MAT_ST_NONFIN 2u
#define MAT_MAX_SCRATCH_TOTAL ((uint64_t)4u << 30)
#define MAT_TW_C2C_TOTAL 8188u
#define MAT_TW_HALF_TOTAL 4105u
#define MAT_XRD_WSCALE 64u
#define MAT_VAL_MAX_TGS 1024u

#define MAT_HETERO_RATE_WEIGHT 0.40
#define MAT_HETERO_SNAP_RATIO 1.35
#define MAT_HETERO_OH_CAP_NS 40000ull
#define MAT_HETERO_MIN_FRAC 0.08
#define MAT_HETERO_MAX_FRAC 0.992
#define MAT_HETERO_HYSTERESIS 0.015
#define MAT_HETERO_INIT_FRAC 0.85
#define MAT_HETERO_RECAL_CALLS 64u
#define MAT_HETERO_PROBE_SHIFT_MAX 6u
#define MAT_HETERO_WALL_CREEP 1.03

// AUTO's crossover to the CPU arm, one per op, because the six ops differ by
// three orders of magnitude in per-point cost. Each op keys on the work it
// actually does per call; below the value given here the CPU arm answers the
// call in less wall time than the GPU's fixed per-call cost.
//
//   ch     batch * nz * ny * nx * n_steps
//   ac     n_orders * nz * ny * nx * n_steps
//   homog  nz * ny * nx * n_comp * n_iters
//   cp     n_grains * n_steps
//   eam    n_atoms * neighbours inside r_cut
//   xrd    DIRECT n_atoms^2 * n_q, HIST n_atoms^2 + n_bins * n_q
//
// homog keeps n_iters in its term: both engines pay a fixed cost per
// iteration, but their per-call floors differ by 5.6x (0.13 ms CPU against
// 0.72 ms GPU at 2D 64x64), so at that grid the CPU wins by 3.7x at one
// iteration and loses by 1.2x at sixty.
//
// homog also needs a ceiling on the grid by itself. At 2D 128x128 (16384
// voxels) the CPU arm wins a single iteration by 1.16x and loses every longer
// call (1.00x at two iterations, 1.09x at five, 1.22x at ten), while at 8192
// voxels it wins by 1.9x at two and three iterations and only 1.02-1.14x at
// one and six; a work-only test sends the 16384-voxel grid to the slower
// engine whenever the iteration count is small. The ceiling therefore sits at
// 4096 voxels, where every measured row leads by at least 1.99x.
//
// allen_cahn's CPU arm keeps winning far past the grids first measured (2.4x
// at 4.2M point-steps, 1.8x at 16.8M), so its cut sits where the lead falls
// under 1.5x: 1.81x at 6.3M against 1.41-1.75x at 12.6M, 1.3-1.45x at 33.5M
// and 0.9-1.4x at 67M.
//
// cp carries a second condition because its alternative changes at 2048
// grains. Below that AUTO falls back to the GPU alone, and the CPU arm leads
// it by 40x at 64 grain-steps, 4.1x at 32768 and 1.9x at 65536 before it
// collapses to 1.08x at 131072. At or above 2048 grains AUTO already splits
// the call with HETERO, and the CPU arm against that split has no structure in
// the work term at all (2.2x at 9000 grain-steps, 1.2x at 16384, 0.83x at
// 24000, 1.7x at 32768), so it is not taken there.
//
// eam's cut is placed on the numbers taken at load 13, not at load 6: the CPU
// arm is pooled across the cores, so its wall time rises by half between those
// two loads and a cut set at the quiet-load crossover sends calls to the CPU
// arm at the point where it is level with the GPU (0.970 ms against 0.978 ms
// at 100602 bonds at load 13).
#define MAT_CH_CPU_MAX_WORK 65536ull
#define MAT_AC_CPU_MAX_WORK 8388608ull
#define MAT_HOMOG_CPU_MAX_WORK 262144ull
#define MAT_HOMOG_CPU_MAX_VOX 4096ull
#define MAT_CP_CPU_MAX_WORK 98304ull
#define MAT_CP_HETERO_MIN_GRAINS 2048ull
#define MAT_EAM_CPU_MAX_WORK 81920ull
#define MAT_XRD_DIRECT_CPU_MAX_WORK 65536ull
#define MAT_XRD_HIST_CPU_MAX_WORK 0ull

enum {
    MAT_OP_CH = 0,
    MAT_OP_AC = 1,
    MAT_OP_HOMOG = 2,
    MAT_OP_CP = 3,
    MAT_OP_EAM = 4,
    MAT_OP_XRD = 5,
    MAT_OP_COUNT = 6
};

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_mat_mode m)
{
    return m >= BM_MAT_AUTO && m <= BM_MAT_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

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

typedef struct mat_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    uint64_t len;
} mat_mtl_range;

static inline int mtl_ranges_overlap(mat_mtl_range a, mat_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0ull || b.len == 0ull ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (uint64_t)(b.off - a.off) < a.len;
    return (uint64_t)(a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const mat_mtl_range *outs, size_t n_outs,
                              const mat_mtl_range *ins, size_t n_ins)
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

static inline uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a == 0ull ? 1ull : a;
}

static inline uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    return (a / gcd_u64(a, b)) * b;
}

static inline uint64_t align128_step(uint64_t stride_bytes)
{
    if (stride_bytes == 0ull) return 1ull;
    return 128ull / gcd_u64(128ull, stride_bytes);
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

static uint32_t resolve_threads(const bm_mat_params *params, uint64_t work)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    const size_t cap =
        work > (1ull << 30) ? (size_t)(1ull << 30) : (size_t)work;
    uint32_t nt = bm_linalg_parts_for(cap);
    if (nt == 0u) nt = 1u;
    if (nt > BM_MAT_MAX_THREADS) nt = BM_MAT_MAX_THREADS;
    return nt;
}

static inline bm_status flags_status(uint32_t f)
{
    if ((f & MAT_ST_NONFIN) != 0u) return BM_ERR_NONFINITE;
    if ((f & MAT_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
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

static void host_vec_stats(const float *a, size_t n, double *rms_out,
                           double *peak_out)
{
    double pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double v = fabs((double)a[i]);
        if (v > pk) pk = v;
    }
    double rms = 0.0;
    if (pk > 0.0 && n > 0u) {
        double ssq = 0.0;
        for (size_t i = 0u; i < n; i++) {
            double q = (double)a[i] / pk;
            ssq += q * q;
        }
        rms = pk * sqrt(ssq / (double)n);
    }
    *rms_out = rms;
    *peak_out = pk;
}

static inline uint32_t tw_c2c_off_for(uint32_t m)
{
    uint32_t off = 0u;
    for (uint32_t k = 4u; k < m; k <<= 1u) off += k;
    return off;
}

static inline uint32_t tw_half_off_for(uint32_t m)
{
    uint32_t off = 0u;
    for (uint32_t k = 4u; k < m; k <<= 1u) off += (k >> 1u) + 1u;
    return off;
}

static inline void fft_row_cfg(uint32_t m, uint32_t *rows_per_tg,
                               uint32_t *t_per_row)
{
    if (m <= 128u) {
        *rows_per_tg = 4u;
        *t_per_row = 32u;
    } else if (m == 256u) {
        *rows_per_tg = 2u;
        *t_per_row = 32u;
    } else if (m == 512u) {
        *rows_per_tg = 2u;
        *t_per_row = 64u;
    } else if (m == 1024u) {
        *rows_per_tg = 1u;
        *t_per_row = 128u;
    } else {
        *rows_per_tg = 1u;
        *t_per_row = 256u;
    }
}

static inline void fft_col_cfg(uint32_t ny, uint32_t *k_cols, uint32_t *t_col)
{
    if (ny <= 128u) {
        *k_cols = 8u;
        *t_col = 32u;
    } else if (ny == 256u) {
        *k_cols = 4u;
        *t_col = 32u;
    } else if (ny == 512u) {
        *k_cols = 4u;
        *t_col = 64u;
    } else if (ny == 1024u) {
        *k_cols = 2u;
        *t_col = 128u;
    } else {
        *k_cols = 1u;
        *t_col = 256u;
    }
}

// ---------------------------------------------------------------------------
// Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct mat_trans_p {
    uint32_t batch, h, w, pad0;
} mat_trans_p;

typedef struct mat_ch_p {
    uint32_t batch, nz, ny, nx;
    uint32_t nxh, m, b_start, rows_per_tg;
    uint32_t tw_c2c_off, tw_half_off, mode, check_fin;
    float dkx, dky, dkz, dtm;
    float kappa, well_w, s_stab, scale;
} mat_ch_p;

typedef struct mat_ac_p {
    uint32_t nz, ny, nx, P;
    uint32_t steps_blk, pad0, pad1, pad2;
    float dt_l, kappa, alpha, beta_m2g;
    float two_gamma, inv_dx2, inv_dy2, inv_dz2;
} mat_ac_p;

typedef struct mat_hom_p {
    uint32_t nz, ny, nx, nxh;
    uint32_t nc, m, rows_per_tg, tw_c2c_off;
    uint32_t tw_half_off, mode, num_tgs, pad0;
    float dkx, dky, dkz, scale;
    float lam0_user, mu0_user, pad1, pad2;
    float macro_e[6], pad3, pad4;
} mat_hom_p;

// On-device scalar state for single-CB homogenization (auto lam0/mu0 + CG).
typedef struct mat_hom_state {
    float lam0, mu0, alpha0, inv_mu0;
    float rho, rho_new, delta, alpha_cg;
    float beta_cg, eq_num, eq_den, pad0;
} mat_hom_state;

typedef struct mat_cp_p {
    uint32_t n_grains, n_steps, lattice, b_lo;
    uint32_t b_hi, mask, pad0, pad1; // mask: 1=per_step, 2=has_sin, 4=has_dp
    float dt, lam, two_mu, g0_dt;
    float inv_m, h0, g_sat, voce_a;
    float latent_q, max_slip_inc, g_min, pad2;
} mat_cp_p;

typedef struct mat_eam_p {
    uint32_t n_atoms, n_r, n_rho, nx;
    uint32_t ny, nz, ncells, nblocks;
    uint32_t s_lo, s_hi, write_sorted, want_vir;
    uint32_t num_tgs, zero_end, pad0, pad1;
    float lx, ly, lz, hlx;
    float hly, hlz, inv_hx, inv_hy;
    float inv_hz, rc2, inv_dr, inv_drho;
} mat_eam_p;

typedef struct mat_xrd_p {
    uint32_t n_atoms, n_species, n_q, n_bins;
    uint32_t n_pairs, q_lo, q_hi, row_lo;
    uint32_t row_hi, n_strips, has_sp, pad0;
    float r_max, inv_dr, dr, pad1;
} mat_xrd_p;

typedef struct mat_sum_p {
    uint32_t n0, n1, kind, pad0;
} mat_sum_p;

// ---------------------------------------------------------------------------
// MSL Part 1: Common Utilities, TwoSum, Stockham FFT, Transpose, Summary
// ---------------------------------------------------------------------------

static NSString *mat_msl_part1(void)
{
    static const char s[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define MAT_TG 256u\n"
        "#define MAT_ST_RANGE 1u\n"
        "#define MAT_ST_NONFIN 2u\n"
        "#define MAT_XRD_WSCALE 64u\n"
        "\n"
        "struct TransP { uint batch, h, w, pad0; };\n"
        "struct ChP {\n"
        "    uint batch, nz, ny, nx, nxh, m, b_start, rows_per_tg;\n"
        "    uint tw_c2c_off, tw_half_off, mode, check_fin;\n"
        "    float dkx, dky, dkz, dtm, kappa, well_w, s_stab, scale;\n"
        "};\n"
        "struct AcP {\n"
        "    uint nz, ny, nx, P, steps_blk, pad0, pad1, pad2;\n"
        "    float dt_l, kappa, alpha, beta_m2g, two_gamma, inv_dx2, inv_dy2, inv_dz2;\n"
        "};\n"
        "struct HomP {\n"
        "    uint nz, ny, nx, nxh, nc, m, rows_per_tg, tw_c2c_off;\n"
        "    uint tw_half_off, mode, num_tgs, pad0;\n"
        "    float dkx, dky, dkz, scale, lam0_user, mu0_user, pad1, pad2;\n"
        "    float macro_e[6], pad3, pad4;\n"
        "};\n"
        "struct HomState {\n"
        "    float lam0, mu0, alpha0, inv_mu0;\n"
        "    float rho, rho_new, delta, alpha_cg;\n"
        "    float beta_cg, eq_num, eq_den, pad0;\n"
        "};\n"
        "struct CpP {\n"
        "    uint n_grains, n_steps, lattice, b_lo, b_hi, mask, pad0, pad1;\n"
        "    float dt, lam, two_mu, g0_dt, inv_m, h0, g_sat, voce_a;\n"
        "    float latent_q, max_slip_inc, g_min, pad2;\n"
        "};\n"
        "struct EamP {\n"
        "    uint n_atoms, n_r, n_rho, nx, ny, nz, ncells, nblocks;\n"
        "    uint s_lo, s_hi, write_sorted, want_vir, num_tgs, zero_end, pad0, pad1;\n"
        "    float lx, ly, lz, hlx, hly, hlz, inv_hx, inv_hy, inv_hz, rc2, inv_dr, inv_drho;\n"
        "};\n"
        "struct XrdP {\n"
        "    uint n_atoms, n_species, n_q, n_bins, n_pairs, q_lo, q_hi, row_lo;\n"
        "    uint row_hi, n_strips, has_sp, pad0;\n"
        "    float r_max, inv_dr, dr, pad1;\n"
        "};\n"
        "struct SumP { uint n0, n1, kind, pad0; };\n"
        "\n"
        "static inline void st_or(device atomic_uint *st, uint bit) {\n"
        "    atomic_fetch_or_explicit(st, bit, memory_order_relaxed);\n"
        "}\n"
        "static inline float2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    float e = (a - (s - v)) + (b - v);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 df_add(float2 a, float2 b) {\n"
        "    float2 s = df_two_sum(a.x, b.x);\n"
        "    float2 t = df_two_sum(a.y, b.y);\n"
        "    s.y += t.x;\n"
        "    s = df_two_sum(s.x, s.y);\n"
        "    s.y += t.y;\n"
        "    return df_two_sum(s.x, s.y);\n"
        "}\n"
        "static inline float2 df_add_f(float2 a, float b) {\n"
        "    float2 s = df_two_sum(a.x, b);\n"
        "    return df_two_sum(s.x, s.y + a.y);\n"
        "}\n"
        "static inline float2 ssq_add(float2 acc, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f) return acc;\n"
        "    if (acc.x == 0.0f) return float2(ax, 1.0f);\n"
        "    if (ax > acc.x) {\n"
        "        float r = acc.x / ax;\n"
        "        return float2(ax, acc.y * r * r + 1.0f);\n"
        "    }\n"
        "    float r = ax / acc.x;\n"
        "    return float2(acc.x, acc.y + r * r);\n"
        "}\n"
        "static inline float2 ssq_merge(float2 a, float2 b) {\n"
        "    if (b.x == 0.0f) return a;\n"
        "    if (a.x == 0.0f) return b;\n"
        "    if (b.x > a.x) {\n"
        "        float r = a.x / b.x;\n"
        "        return float2(b.x, b.y + a.y * r * r);\n"
        "    }\n"
        "    float r = b.x / a.x;\n"
        "    return float2(a.x, a.y + b.y * r * r);\n"
        "}\n"
        "static inline uint swz16(uint i) { return i ^ (((i >> 4) ^ (i >> 8)) & 15u); }\n"
        "static inline float2 cmul(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "static inline float2 cmul_tw(float2 a, float2 w, bool inv) {\n"
        "    float wi = inv ? -w.y : w.y;\n"
        "    return float2(fma(a.x, w.x, -a.y * wi), fma(a.x, wi, a.y * w.x));\n"
        "}\n"
        "static inline void radix4(thread float2 &x0, thread float2 &x1,\n"
        "                          thread float2 &x2, thread float2 &x3, bool inv) {\n"
        "    float2 a0 = x0 + x2, a1 = x0 - x2;\n"
        "    float2 a2 = x1 + x3, a3 = x1 - x3;\n"
        "    x0 = a0 + a2; x2 = a0 - a2;\n"
        "    if (!inv) {\n"
        "        x1 = float2(a1.x + a3.y, a1.y - a3.x);\n"
        "        x3 = float2(a1.x - a3.y, a1.y + a3.x);\n"
        "    } else {\n"
        "        x1 = float2(a1.x - a3.y, a1.y + a3.x);\n"
        "        x3 = float2(a1.x + a3.y, a1.y - a3.x);\n"
        "    }\n"
        "}\n"
        "static inline void radix8(thread float2 &x0, thread float2 &x1,\n"
        "                          thread float2 &x2, thread float2 &x3,\n"
        "                          thread float2 &x4, thread float2 &x5,\n"
        "                          thread float2 &x6, thread float2 &x7, bool inv) {\n"
        "    const float c8 = 0.7071067811865475244f;\n"
        "    float2 a0 = x0, a1 = x2, a2 = x4, a3 = x6;\n"
        "    radix4(a0, a1, a2, a3, inv);\n"
        "    float2 b0 = x1, b1 = x3, b2 = x5, b3 = x7;\n"
        "    radix4(b0, b1, b2, b3, inv);\n"
        "    x0 = a0 + b0; x4 = a0 - b0;\n"
        "    float2 t1, t2, t3;\n"
        "    if (!inv) {\n"
        "        t1 = float2((b1.x + b1.y) * c8, (b1.y - b1.x) * c8);\n"
        "        t2 = float2(b2.y, -b2.x);\n"
        "        t3 = float2((b3.y - b3.x) * c8, -(b3.x + b3.y) * c8);\n"
        "    } else {\n"
        "        t1 = float2((b1.x - b1.y) * c8, (b1.x + b1.y) * c8);\n"
        "        t2 = float2(-b2.y, b2.x);\n"
        "        t3 = float2(-(b3.x + b3.y) * c8, (b3.x - b3.y) * c8);\n"
        "    }\n"
        "    x1 = a1 + t1; x5 = a1 - t1;\n"
        "    x2 = a2 + t2; x6 = a2 - t2;\n"
        "    x3 = a3 + t3; x7 = a3 - t3;\n"
        "}\n"
        "static inline void radix16(\n"
        "    thread float2 &x0,  thread float2 &x1,  thread float2 &x2,  thread float2 &x3,\n"
        "    thread float2 &x4,  thread float2 &x5,  thread float2 &x6,  thread float2 &x7,\n"
        "    thread float2 &x8,  thread float2 &x9,  thread float2 &x10, thread float2 &x11,\n"
        "    thread float2 &x12, thread float2 &x13, thread float2 &x14, thread float2 &x15,\n"
        "    bool inv) {\n"
        "    radix4(x0, x4, x8, x12, inv); radix4(x1, x5, x9, x13, inv);\n"
        "    radix4(x2, x6, x10, x14, inv); radix4(x3, x7, x11, x15, inv);\n"
        "    const float c1 = 0.9238795325112867561f, c2 = 0.7071067811865475244f;\n"
        "    if (!inv) {\n"
        "        const float s1 = -0.3826834323650897717f;\n"
        "        x5 = cmul(x5, float2(c1, s1));\n"
        "        x6 = float2((x6.x + x6.y) * c2, (x6.y - x6.x) * c2);\n"
        "        x7 = cmul(x7, float2(-s1, -c1));\n"
        "        x9 = float2((x9.x + x9.y) * c2, (x9.y - x9.x) * c2);\n"
        "        x10 = float2(x10.y, -x10.x);\n"
        "        x11 = float2((x11.y - x11.x) * c2, -(x11.x + x11.y) * c2);\n"
        "        x13 = cmul(x13, float2(-s1, -c1));\n"
        "        x14 = float2((x14.y - x14.x) * c2, -(x14.x + x14.y) * c2);\n"
        "        x15 = cmul(x15, float2(-c1, -s1));\n"
        "    } else {\n"
        "        const float s1 = 0.3826834323650897717f;\n"
        "        x5 = cmul(x5, float2(c1, s1));\n"
        "        x6 = float2((x6.x - x6.y) * c2, (x6.x + x6.y) * c2);\n"
        "        x7 = cmul(x7, float2(s1, c1));\n"
        "        x9 = float2((x9.x - x9.y) * c2, (x9.x + x9.y) * c2);\n"
        "        x10 = float2(-x10.y, x10.x);\n"
        "        x11 = float2(-(x11.x + x11.y) * c2, (x11.x - x11.y) * c2);\n"
        "        x13 = cmul(x13, float2(s1, c1));\n"
        "        x14 = float2(-(x14.x + x14.y) * c2, (x14.x - x14.y) * c2);\n"
        "        x15 = cmul(x15, float2(-c1, -s1));\n"
        "    }\n"
        "    radix4(x0, x1, x2, x3, inv); radix4(x4, x5, x6, x7, inv);\n"
        "    radix4(x8, x9, x10, x11, inv); radix4(x12, x13, x14, x15, inv);\n"
        "    float2 t;\n"
        "    t=x1; x1=x4; x4=t; t=x2; x2=x8; x8=t; t=x3; x3=x12; x12=t;\n"
        "    t=x6; x6=x9; x9=t; t=x7; x7=x13; x13=t; t=x11; x11=x14; x14=t;\n"
        "}\n"
        "static inline void stage_r4_sm(threadgroup float2 *sm, uint base,\n"
        "                               uint N, uint M_cur, uint S, uint t,\n"
        "                               device const float2 *tw, bool inv) {\n"
        "    const uint nbf = N >> 2u, mask = N - 1u;\n"
        "    float2 v0=0, v1=0, v2=0, v3=0; uint ob = 0u;\n"
        "    bool act = (t < nbf);\n"
        "    if (act) {\n"
        "        uint j = t / M_cur, r = t & (M_cur - 1u);\n"
        "        v0 = sm[base + swz16((j + 0u * S) * M_cur + r)];\n"
        "        v1 = sm[base + swz16((j + 1u * S) * M_cur + r)];\n"
        "        v2 = sm[base + swz16((j + 2u * S) * M_cur + r)];\n"
        "        v3 = sm[base + swz16((j + 3u * S) * M_cur + r)];\n"
        "        if (M_cur > 1u && r > 0u) {\n"
        "            uint step = r * S;\n"
        "            v1 = cmul_tw(v1, tw[(1u * step) & mask], inv);\n"
        "            v2 = cmul_tw(v2, tw[(2u * step) & mask], inv);\n"
        "            v3 = cmul_tw(v3, tw[(3u * step) & mask], inv);\n"
        "        }\n"
        "        radix4(v0, v1, v2, v3, inv);\n"
        "        ob = j * (4u * M_cur) + r;\n"
        "    }\n"
        "    if (S > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (act) {\n"
        "        sm[base + swz16(ob + 0u * M_cur)] = v0; sm[base + swz16(ob + 1u * M_cur)] = v1;\n"
        "        sm[base + swz16(ob + 2u * M_cur)] = v2; sm[base + swz16(ob + 3u * M_cur)] = v3;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "static inline void stage_r8_sm(threadgroup float2 *sm, uint base,\n"
        "                               uint N, uint M_cur, uint S, uint t,\n"
        "                               device const float2 *tw, bool inv) {\n"
        "    const uint nbf = N >> 3u, mask = N - 1u;\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0; uint ob = 0u;\n"
        "    bool act = (t < nbf);\n"
        "    if (act) {\n"
        "        uint j = t / M_cur, r = t & (M_cur - 1u);\n"
        "        v0 = sm[base + swz16((j + 0u * S) * M_cur + r)];\n"
        "        v1 = sm[base + swz16((j + 1u * S) * M_cur + r)];\n"
        "        v2 = sm[base + swz16((j + 2u * S) * M_cur + r)];\n"
        "        v3 = sm[base + swz16((j + 3u * S) * M_cur + r)];\n"
        "        v4 = sm[base + swz16((j + 4u * S) * M_cur + r)];\n"
        "        v5 = sm[base + swz16((j + 5u * S) * M_cur + r)];\n"
        "        v6 = sm[base + swz16((j + 6u * S) * M_cur + r)];\n"
        "        v7 = sm[base + swz16((j + 7u * S) * M_cur + r)];\n"
        "        if (M_cur > 1u && r > 0u) {\n"
        "            uint step = r * S;\n"
        "            v1 = cmul_tw(v1, tw[(1u * step) & mask], inv);\n"
        "            v2 = cmul_tw(v2, tw[(2u * step) & mask], inv);\n"
        "            v3 = cmul_tw(v3, tw[(3u * step) & mask], inv);\n"
        "            v4 = cmul_tw(v4, tw[(4u * step) & mask], inv);\n"
        "            v5 = cmul_tw(v5, tw[(5u * step) & mask], inv);\n"
        "            v6 = cmul_tw(v6, tw[(6u * step) & mask], inv);\n"
        "            v7 = cmul_tw(v7, tw[(7u * step) & mask], inv);\n"
        "        }\n"
        "        radix8(v0,v1,v2,v3,v4,v5,v6,v7,inv);\n"
        "        ob = j * (8u * M_cur) + r;\n"
        "    }\n"
        "    if (S > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (act) {\n"
        "        sm[base + swz16(ob + 0u * M_cur)] = v0; sm[base + swz16(ob + 1u * M_cur)] = v1;\n"
        "        sm[base + swz16(ob + 2u * M_cur)] = v2; sm[base + swz16(ob + 3u * M_cur)] = v3;\n"
        "        sm[base + swz16(ob + 4u * M_cur)] = v4; sm[base + swz16(ob + 5u * M_cur)] = v5;\n"
        "        sm[base + swz16(ob + 6u * M_cur)] = v6; sm[base + swz16(ob + 7u * M_cur)] = v7;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "static inline void stage_r16_sm(threadgroup float2 *sm, uint base,\n"
        "                                uint N, uint M_cur, uint S, uint t,\n"
        "                                device const float2 *tw, bool inv) {\n"
        "    const uint nbf = N >> 4u, mask = N - 1u;\n"
        "    float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
        "    float2 v8=0,v9=0,v10=0,v11=0,v12=0,v13=0,v14=0,v15=0; uint ob = 0u;\n"
        "    bool act = (t < nbf);\n"
        "    if (act) {\n"
        "        uint j = t / M_cur, r = t & (M_cur - 1u);\n"
        "        v0  = sm[base + swz16((j +  0u * S) * M_cur + r)];\n"
        "        v1  = sm[base + swz16((j +  1u * S) * M_cur + r)];\n"
        "        v2  = sm[base + swz16((j +  2u * S) * M_cur + r)];\n"
        "        v3  = sm[base + swz16((j +  3u * S) * M_cur + r)];\n"
        "        v4  = sm[base + swz16((j +  4u * S) * M_cur + r)];\n"
        "        v5  = sm[base + swz16((j +  5u * S) * M_cur + r)];\n"
        "        v6  = sm[base + swz16((j +  6u * S) * M_cur + r)];\n"
        "        v7  = sm[base + swz16((j +  7u * S) * M_cur + r)];\n"
        "        v8  = sm[base + swz16((j +  8u * S) * M_cur + r)];\n"
        "        v9  = sm[base + swz16((j +  9u * S) * M_cur + r)];\n"
        "        v10 = sm[base + swz16((j + 10u * S) * M_cur + r)];\n"
        "        v11 = sm[base + swz16((j + 11u * S) * M_cur + r)];\n"
        "        v12 = sm[base + swz16((j + 12u * S) * M_cur + r)];\n"
        "        v13 = sm[base + swz16((j + 13u * S) * M_cur + r)];\n"
        "        v14 = sm[base + swz16((j + 14u * S) * M_cur + r)];\n"
        "        v15 = sm[base + swz16((j + 15u * S) * M_cur + r)];\n"
        "        if (M_cur > 1u && r > 0u) {\n"
        "            uint step = r * S;\n"
        "            v1  = cmul_tw(v1,  tw[( 1u * step) & mask], inv);\n"
        "            v2  = cmul_tw(v2,  tw[( 2u * step) & mask], inv);\n"
        "            v3  = cmul_tw(v3,  tw[( 3u * step) & mask], inv);\n"
        "            v4  = cmul_tw(v4,  tw[( 4u * step) & mask], inv);\n"
        "            v5  = cmul_tw(v5,  tw[( 5u * step) & mask], inv);\n"
        "            v6  = cmul_tw(v6,  tw[( 6u * step) & mask], inv);\n"
        "            v7  = cmul_tw(v7,  tw[( 7u * step) & mask], inv);\n"
        "            v8  = cmul_tw(v8,  tw[( 8u * step) & mask], inv);\n"
        "            v9  = cmul_tw(v9,  tw[( 9u * step) & mask], inv);\n"
        "            v10 = cmul_tw(v10, tw[(10u * step) & mask], inv);\n"
        "            v11 = cmul_tw(v11, tw[(11u * step) & mask], inv);\n"
        "            v12 = cmul_tw(v12, tw[(12u * step) & mask], inv);\n"
        "            v13 = cmul_tw(v13, tw[(13u * step) & mask], inv);\n"
        "            v14 = cmul_tw(v14, tw[(14u * step) & mask], inv);\n"
        "            v15 = cmul_tw(v15, tw[(15u * step) & mask], inv);\n"
        "        }\n"
        "        radix16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,inv);\n"
        "        ob = j * (16u * M_cur) + r;\n"
        "    }\n"
        "    if (S > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (act) {\n"
        "        sm[base + swz16(ob +  0u * M_cur)] = v0;  sm[base + swz16(ob +  1u * M_cur)] = v1;\n"
        "        sm[base + swz16(ob +  2u * M_cur)] = v2;  sm[base + swz16(ob +  3u * M_cur)] = v3;\n"
        "        sm[base + swz16(ob +  4u * M_cur)] = v4;  sm[base + swz16(ob +  5u * M_cur)] = v5;\n"
        "        sm[base + swz16(ob +  6u * M_cur)] = v6;  sm[base + swz16(ob +  7u * M_cur)] = v7;\n"
        "        sm[base + swz16(ob +  8u * M_cur)] = v8;  sm[base + swz16(ob +  9u * M_cur)] = v9;\n"
        "        sm[base + swz16(ob + 10u * M_cur)] = v10; sm[base + swz16(ob + 11u * M_cur)] = v11;\n"
        "        sm[base + swz16(ob + 12u * M_cur)] = v12; sm[base + swz16(ob + 13u * M_cur)] = v13;\n"
        "        sm[base + swz16(ob + 14u * M_cur)] = v14; sm[base + swz16(ob + 15u * M_cur)] = v15;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "static inline void fft_c2c_sm(threadgroup float2 *sm, uint base, uint M,\n"
        "                              uint t, device const float2 *tw, bool inv) {\n"
        "    if (M == 4u) {\n"
        "        stage_r4_sm(sm, base, 4u, 1u, 1u, t, tw, inv);\n"
        "    } else if (M == 8u) {\n"
        "        stage_r8_sm(sm, base, 8u, 1u, 1u, t, tw, inv);\n"
        "    } else if (M == 16u) {\n"
        "        stage_r16_sm(sm, base, 16u, 1u, 1u, t, tw, inv);\n"
        "    } else if (M == 32u) {\n"
        "        stage_r8_sm(sm, base, 32u, 1u, 4u, t, tw, inv);\n"
        "        stage_r4_sm(sm, base, 32u, 8u, 1u, t, tw, inv);\n"
        "    } else if (M == 64u) {\n"
        "        stage_r8_sm(sm, base, 64u, 1u, 8u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, 64u, 8u, 1u, t, tw, inv);\n"
        "    } else if (M == 128u) {\n"
        "        stage_r16_sm(sm, base, 128u, 1u, 8u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, 128u, 16u, 1u, t, tw, inv);\n"
        "    } else if (M == 256u) {\n"
        "        stage_r16_sm(sm, base, 256u, 1u, 16u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 256u, 16u, 1u, t, tw, inv);\n"
        "    } else if (M == 512u) {\n"
        "        stage_r8_sm(sm, base, 512u, 1u, 64u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, 512u, 8u, 8u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, 512u, 64u, 1u, t, tw, inv);\n"
        "    } else if (M == 1024u) {\n"
        "        stage_r8_sm(sm, base, 1024u, 1u, 128u, t, tw, inv);\n"
        "        stage_r8_sm(sm, base, 1024u, 8u, 16u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 1024u, 64u, 1u, t, tw, inv);\n"
        "    } else if (M == 2048u) {\n"
        "        stage_r8_sm(sm, base, 2048u, 1u, 256u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 2048u, 8u, 16u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 2048u, 128u, 1u, t, tw, inv);\n"
        "    } else {\n"
        "        stage_r16_sm(sm, base, 4096u, 1u, 256u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 4096u, 16u, 16u, t, tw, inv);\n"
        "        stage_r16_sm(sm, base, 4096u, 256u, 1u, t, tw, inv);\n"
        "    }\n"
        "}\n"
        "kernel void k_zero_u32(device uint *dst [[buffer(0)]],\n"
        "                       constant uint &n [[buffer(1)]],\n"
        "                       uint gid [[thread_position_in_grid]],\n"
        "                       uint gs [[threads_per_grid]]) {\n"
        "    for (uint i = gid; i < n; i += gs) dst[i] = 0u;\n"
        "}\n"
        "kernel void k_check_finite(device const float *src [[buffer(0)]],\n"
        "                           device atomic_uint *st [[buffer(1)]],\n"
        "                           constant uint &n [[buffer(2)]],\n"
        "                           uint gid [[thread_position_in_grid]],\n"
        "                           uint gs [[threads_per_grid]]) {\n"
        "    bool bad = false;\n"
        "    for (uint i = gid; i < n; i += gs) {\n"
        "        if (!isfinite(src[i])) bad = true;\n"
        "    }\n"
        "    if (bad) st_or(st, MAT_ST_NONFIN);\n"
        "}\n"
        "kernel void k_trans_c2c(device const float2 *src [[buffer(0)]],\n"
        "                        device float2 *dst [[buffer(1)]],\n"
        "                        constant TransP &P [[buffer(2)]],\n"
        "                        uint3 tgid [[threadgroup_position_in_grid]],\n"
        "                        uint3 ltid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup float tr[16][17], ti[16][17];\n"
        "    uint b = tgid.z;\n"
        "    if (b >= P.batch) return;\n"
        "    uint H = P.h, W = P.w, lx = ltid.x, ly = ltid.y;\n"
        "    uint x0 = tgid.x * 16u, y0 = tgid.y * 16u;\n"
        "    uint x = x0 + lx, y = y0 + ly;\n"
        "    ulong sl = ulong(H) * ulong(W);\n"
        "    if (x < W && y < H) {\n"
        "        float2 v = src[ulong(b) * sl + ulong(y) * W + x];\n"
        "        tr[ly][lx] = v.x; ti[ly][lx] = v.y;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint ox = y0 + lx, oy = x0 + ly;\n"
        "    if (ox < H && oy < W) {\n"
        "        dst[ulong(b) * sl + ulong(oy) * H + ox] = float2(tr[lx][ly], ti[lx][ly]);\n"
        "    }\n"
        "}\n"
        "// Summary kernel: checks status FIRST (NONFINITE > RANGE), then RMS/peak/primary.\n"
        "kernel void k_summary(device const float *a [[buffer(0)]],\n"
        "                      device const float *pri [[buffer(1)]],\n"
        "                      device const uint *st_buf [[buffer(2)]],\n"
        "                      device float *out [[buffer(3)]],\n"
        "                      constant SumP &p [[buffer(4)]],\n"
        "                      uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_ssq[MAT_TG];\n"
        "    threadgroup float s_pk[MAT_TG];\n"
        "    threadgroup float s_pri[MAT_TG];\n"
        "    threadgroup uint s_nf[MAT_TG];\n"
        "    uint flags = st_buf[0];\n"
        "    if ((flags & (MAT_ST_NONFIN | MAT_ST_RANGE)) != 0u) {\n"
        "        if (tid == 0u) {\n"
        "            float code = ((flags & MAT_ST_NONFIN) != 0u) ? 1.0f : 2.0f;\n"
        "            out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = code;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    float2 acc = float2(0.0f);\n"
        "    float pk = 0.0f;\n"
        "    uint nf = 0u;\n"
        "    for (uint i = tid; i < p.n0; i += MAT_TG) {\n"
        "        float v = a[i];\n"
        "        if (!isfinite(v)) { nf = 1u; } else {\n"
        "            float av = fabs(v);\n"
        "            if (av > pk) pk = av;\n"
        "            acc = ssq_add(acc, v);\n"
        "        }\n"
        "    }\n"
        "    float pv = 0.0f;\n"
        "    if (p.kind == 0u) {\n"
        "        for (uint i = tid; i < p.n1; i += MAT_TG) {\n"
        "            float v = pri[i];\n"
        "            if (!isfinite(v)) nf = 1u;\n"
        "            else pv += v;\n"
        "        }\n"
        "    } else if (p.kind == 1u) {\n"
        "        pv = -FLT_MAX;\n"
        "        for (uint i = tid; i < p.n1; i += MAT_TG) {\n"
        "            float v = pri[i];\n"
        "            if (!isfinite(v)) nf = 1u;\n"
        "            else if (v > pv) pv = v;\n"
        "        }\n"
        "    } else if (p.kind == 2u) {\n"
        "        if (tid == 0u && p.n1 > 0u) {\n"
        "            float v = pri[0];\n"
        "            if (!isfinite(v)) nf = 1u; else pv = v;\n"
        "        }\n"
        "    }\n"
        "    s_ssq[tid] = acc; s_pk[tid] = pk; s_pri[tid] = pv; s_nf[tid] = nf;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = MAT_TG >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            s_ssq[tid] = ssq_merge(s_ssq[tid], s_ssq[tid + off]);\n"
        "            s_pk[tid] = max(s_pk[tid], s_pk[tid + off]);\n"
        "            if (p.kind == 1u) s_pri[tid] = max(s_pri[tid], s_pri[tid + off]);\n"
        "            else s_pri[tid] += s_pri[tid + off];\n"
        "            s_nf[tid] |= s_nf[tid + off];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (s_nf[0] != 0u) {\n"
        "            out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 1.0f;\n"
        "        } else {\n"
        "            float2 fin = s_ssq[0];\n"
        "            float rms = (p.n0 > 0u && fin.x > 0.0f) ? (fin.x * sqrt(fin.y / float(p.n0))) : 0.0f;\n"
        "            float pm = (p.kind == 0u && p.n1 > 0u) ? (s_pri[0] / float(p.n1)) : s_pri[0];\n"
        "            if (p.kind == 1u && p.n1 == 0u) pm = 0.0f;\n"
        "            out[0] = rms; out[1] = s_pk[0]; out[2] = pm; out[3] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 1 (Cahn-Hilliard) & Pillar 2 (Allen-Cahn)
// ---------------------------------------------------------------------------

static NSString *mat_msl_part2(void)
{
    static const char s[] =
        "\n"
        "// Pillar 1: Cahn-Hilliard fused f'(c) + R2C rows\n"
        "static inline float ch_eval_fp(float c, uint mode, float w) {\n"
        "    if (mode == 0u) return c;\n"
        "    if (mode == 1u) return 0.5f * w * c * (1.0f - c) * (1.0f - 2.0f * c);\n"
        "    return w * c * (c * c - 1.0f);\n"
        "}\n"
        "kernel void k_ch_row_r2c(\n"
        "    device const float *in [[buffer(0)]],\n"
        "    device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    device const float2 *tw_half_all [[buffer(3)]],\n"
        "    device atomic_uint *st [[buffer(4)]],\n"
        "    constant ChP &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    uint total_rows = P.batch * P.nz * P.ny;\n"
        "    uint R = P.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint row_id = tgid * R + rl;\n"
        "    uint M = P.m, mh = M >> 1u, base = rl * M;\n"
        "    bool act = (row_id < total_rows);\n"
        "    device const float *xi = in + ulong(P.b_start * P.nz * P.ny + row_id) * ulong(P.nx);\n"
        "    device float2 *xo = out + ulong(row_id) * ulong(P.nxh);\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + P.tw_half_off;\n"
        "    bool bad = false;\n"
        "    if (act) {\n"
        "        for (uint j = t; j < M; j += t_row) {\n"
        "            float a = ch_eval_fp(xi[2u * j], P.mode, P.well_w);\n"
        "            float b = ch_eval_fp(xi[2u * j + 1u], P.mode, P.well_w);\n"
        "            if (P.check_fin != 0u && (!isfinite(a) || !isfinite(b))) bad = true;\n"
        "            sm[base + swz16(j)] = float2(a, b);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint j = t; j < M; j += t_row) sm[base + swz16(j)] = float2(0.0f);\n"
        "    }\n"
        "    if (bad) st_or(st, MAT_ST_NONFIN);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, M, t, tw_c2c, false);\n"
        "    if (act) {\n"
        "        if (t == 0u) {\n"
        "            float2 dc = sm[base + swz16(0u)];\n"
        "            xo[0u] = float2(dc.x + dc.y, 0.0f);\n"
        "            xo[M]  = float2(dc.x - dc.y, 0.0f);\n"
        "            float2 zm = sm[base + swz16(mh)];\n"
        "            xo[mh] = float2(zm.x, -zm.y);\n"
        "        }\n"
        "        for (uint k = 1u + t; k < mh; k += t_row) {\n"
        "            uint mk = M - k;\n"
        "            float2 a = sm[base + swz16(k)], b = sm[base + swz16(mk)];\n"
        "            float2 e = float2(0.5f * a.x + 0.5f * b.x, 0.5f * a.y - 0.5f * b.y);\n"
        "            float2 o = float2(0.5f * a.y + 0.5f * b.y, 0.5f * b.x - 0.5f * a.x);\n"
        "            float2 w = cmul(tw_half[k], o);\n"
        "            xo[k] = e + w;\n"
        "            xo[mk] = float2(e.x - w.x, -(e.y - w.y));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void k_ch_row_c2r(\n"
        "    device const float2 *in [[buffer(0)]],\n"
        "    device float *out [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    device const float2 *tw_half_all [[buffer(3)]],\n"
        "    device atomic_uint *st [[buffer(4)]],\n"
        "    constant ChP &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    uint total_rows = P.batch * P.nz * P.ny;\n"
        "    uint R = P.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint row_id = tgid * R + rl;\n"
        "    uint M = P.m, mh = M >> 1u, base = rl * M;\n"
        "    bool act = (row_id < total_rows);\n"
        "    device const float2 *xi = in + ulong(row_id) * ulong(P.nxh);\n"
        "    device float *xo = out + ulong(P.b_start * P.nz * P.ny + row_id) * ulong(P.nx);\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + P.tw_half_off;\n"
        "    if (act) {\n"
        "        if (t == 0u) {\n"
        "            float x0 = xi[0u].x, xm = xi[M].x;\n"
        "            sm[base + swz16(0u)] = float2(x0 + xm, x0 - xm);\n"
        "            float2 xh = xi[mh];\n"
        "            sm[base + swz16(mh)] = float2(2.0f * xh.x, -2.0f * xh.y);\n"
        "        }\n"
        "        for (uint k = 1u + t; k < mh; k += t_row) {\n"
        "            uint mk = M - k;\n"
        "            float2 a = xi[k], b = xi[mk];\n"
        "            float2 e2 = float2(a.x + b.x, a.y - b.y);\n"
        "            float2 d = float2(a.x - b.x, a.y + b.y);\n"
        "            float2 w = tw_half[k];\n"
        "            float2 o2 = float2(fma(w.x, d.x, w.y * d.y), fma(w.x, d.y, -w.y * d.x));\n"
        "            sm[base + swz16(k)]  = float2(e2.x - o2.y, e2.y + o2.x);\n"
        "            sm[base + swz16(mk)] = float2(e2.x + o2.y, -e2.y + o2.x);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint j = t; j < M; j += t_row) sm[base + swz16(j)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, M, t, tw_c2c, true);\n"
        "    bool bad = false;\n"
        "    if (act) {\n"
        "        float sc = P.scale;\n"
        "        for (uint j = t; j < M; j += t_row) {\n"
        "            float2 v = sm[base + swz16(j)] * sc;\n"
        "            if (P.check_fin != 0u && (!isfinite(v.x) || !isfinite(v.y))) bad = true;\n"
        "            xo[2u * j] = v.x; xo[2u * j + 1u] = v.y;\n"
        "        }\n"
        "    }\n"
        "    if (bad) st_or(st, MAT_ST_NONFIN);\n"
        "}\n"
        "// Contiguous 1D C2C along rows of length M (used for transposed cols and 3D)\n"
        "kernel void k_c2c_contig(\n"
        "    device const float2 *in [[buffer(0)]],\n"
        "    device float2 *out [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    constant ChP &P [[buffer(3)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    uint total = P.batch, M = P.m;\n"
        "    uint R = P.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint rid = tgid * R + rl, base = rl * M;\n"
        "    bool act = (rid < total);\n"
        "    device const float2 *xi = in + ulong(rid) * ulong(M);\n"
        "    device float2 *xo = out + ulong(rid) * ulong(M);\n"
        "    device const float2 *tw = tw_c2c_all + P.tw_c2c_off;\n"
        "    if (act) { for (uint j = t; j < M; j += t_row) sm[base + swz16(j)] = xi[j]; }\n"
        "    else     { for (uint j = t; j < M; j += t_row) sm[base + swz16(j)] = float2(0.0f); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, M, t, tw, P.mode != 0u);\n"
        "    if (act) { for (uint j = t; j < M; j += t_row) xo[j] = sm[base + swz16(j)]; }\n"
        "}\n"
        "// 2D Fused column forward FFT + Eyre semi-implicit step + column inverse FFT (non-transposed, ny<=512)\n"
        "kernel void k_ch_col_eyre_2d(\n"
        "    device float2 *gbuf [[buffer(0)]],\n"
        "    device float2 *chat [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    constant ChP &P [[buffer(3)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    uint T = T2.x, K = P.rows_per_tg, t_col = T / K;\n"
        "    uint cl = tid & (K - 1u), t = tid / K;\n"
        "    uint col = tgid.x * K + cl, b = tgid.y;\n"
        "    uint ny = P.ny, nxh = P.nxh, base = cl * ny;\n"
        "    bool act = (b < P.batch && col < nxh);\n"
        "    ulong sl = ulong(b) * ulong(ny) * ulong(nxh);\n"
        "    device float2 *gb = gbuf + sl, *cb = chat + sl;\n"
        "    device const float2 *tw = tw_c2c_all + P.tw_c2c_off;\n"
        "    if (act) { for (uint y = t; y < ny; y += t_col) sm[base + swz16(y)] = gb[ulong(y) * nxh + col]; }\n"
        "    else     { for (uint y = t; y < ny; y += t_col) sm[base + swz16(y)] = float2(0.0f); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, ny, t, tw, false);\n"
        "    if (act) {\n"
        "        if (P.mode == 0u) {\n"
        "            for (uint q = t; q < ny; q += t_col) cb[ulong(q) * nxh + col] = sm[base + swz16(q)];\n"
        "        } else {\n"
        "            float kx = P.dkx * float(col), kx2 = kx * kx;\n"
        "            for (uint q = t; q < ny; q += t_col) {\n"
        "                int qi = (q <= (ny >> 1u)) ? int(q) : (int(q) - int(ny));\n"
        "                float ky = P.dky * float(qi);\n"
        "                float k2 = kx2 + ky * ky;\n"
        "                float dtm_k2 = P.dtm * k2;\n"
        "                float num_c = 1.0f + dtm_k2 * P.s_stab;\n"
        "                float den = 1.0f + dtm_k2 * (P.kappa * k2 + P.s_stab);\n"
        "                float2 cv = cb[ulong(q) * nxh + col];\n"
        "                float2 gv = sm[base + swz16(q)];\n"
        "                float2 nv = float2(fma(num_c, cv.x, -dtm_k2 * gv.x) / den,\n"
        "                                   fma(num_c, cv.y, -dtm_k2 * gv.y) / den);\n"
        "                cb[ulong(q) * nxh + col] = nv;\n"
        "                sm[base + swz16(q)] = nv;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (P.mode != 0u) {\n"
        "        fft_c2c_sm(sm, base, ny, t, tw, true);\n"
        "        if (act) { for (uint y = t; y < ny; y += t_col) gb[ulong(y) * nxh + col] = sm[base + swz16(y)]; }\n"
        "    }\n"
        "}\n"
        "// 2D 100%-coalesced transposed column forward + Eyre + inverse (ny >= 1024)\n"
        "kernel void k_ch_col_eyre_contig(\n"
        "    device float2 *gbuf [[buffer(0)]],\n"
        "    device float2 *chat [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    constant ChP &P [[buffer(3)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    uint total_cols = P.batch * P.nxh;\n"
        "    uint R = P.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint rid = tgid * R + rl, ny = P.ny, nxh = P.nxh, base = rl * ny;\n"
        "    bool act = (rid < total_cols);\n"
        "    device float2 *gb = gbuf + ulong(rid) * ulong(ny);\n"
        "    device float2 *cb = chat + ulong(rid) * ulong(ny);\n"
        "    device const float2 *tw = tw_c2c_all + P.tw_c2c_off;\n"
        "    if (act) { for (uint y = t; y < ny; y += t_row) sm[base + swz16(y)] = gb[y]; }\n"
        "    else     { for (uint y = t; y < ny; y += t_row) sm[base + swz16(y)] = float2(0.0f); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, ny, t, tw, false);\n"
        "    if (act) {\n"
        "        if (P.mode == 0u) {\n"
        "            for (uint q = t; q < ny; q += t_row) cb[q] = sm[base + swz16(q)];\n"
        "        } else {\n"
        "            uint col = rid % nxh;\n"
        "            float kx = P.dkx * float(col), kx2 = kx * kx;\n"
        "            for (uint q = t; q < ny; q += t_row) {\n"
        "                int qi = (q <= (ny >> 1u)) ? int(q) : (int(q) - int(ny));\n"
        "                float ky = P.dky * float(qi);\n"
        "                float k2 = kx2 + ky * ky;\n"
        "                float dtm_k2 = P.dtm * k2;\n"
        "                float num_c = 1.0f + dtm_k2 * P.s_stab;\n"
        "                float den = 1.0f + dtm_k2 * (P.kappa * k2 + P.s_stab);\n"
        "                float2 cv = cb[q], gv = sm[base + swz16(q)];\n"
        "                float2 nv = float2(fma(num_c, cv.x, -dtm_k2 * gv.x) / den,\n"
        "                                   fma(num_c, cv.y, -dtm_k2 * gv.y) / den);\n"
        "                cb[q] = nv;\n"
        "                sm[base + swz16(q)] = nv;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (P.mode != 0u) {\n"
        "        fft_c2c_sm(sm, base, ny, t, tw, true);\n"
        "        if (act) { for (uint y = t; y < ny; y += t_row) gb[y] = sm[base + swz16(y)]; }\n"
        "    }\n"
        "}\n"
        "// 3D strided Y column C2C and Z depth fused Eyre kernels\n"
        "kernel void k_c2c_3d_y(\n"
        "    device float2 *buf [[buffer(0)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(1)]],\n"
        "    constant ChP &P [[buffer(2)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    uint T = T2.x, K = P.rows_per_tg, t_col = T / K;\n"
        "    uint cl = tid & (K - 1u), t = tid / K;\n"
        "    uint col = tgid.x * K + cl, bz = tgid.y;\n"
        "    uint ny = P.ny, nxh = P.nxh, base = cl * ny;\n"
        "    bool act = (bz < P.batch * P.nz && col < nxh);\n"
        "    device float2 *sl = buf + ulong(bz) * ulong(ny) * ulong(nxh);\n"
        "    device const float2 *tw = tw_c2c_all + P.tw_c2c_off;\n"
        "    if (act) { for (uint y = t; y < ny; y += t_col) sm[base + swz16(y)] = sl[ulong(y) * nxh + col]; }\n"
        "    else     { for (uint y = t; y < ny; y += t_col) sm[base + swz16(y)] = float2(0.0f); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, ny, t, tw, P.mode != 0u);\n"
        "    if (act) { for (uint y = t; y < ny; y += t_col) sl[ulong(y) * nxh + col] = sm[base + swz16(y)]; }\n"
        "}\n"
        "kernel void k_ch_depth_eyre_3d(\n"
        "    device float2 *gbuf [[buffer(0)]],\n"
        "    device float2 *chat [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    constant ChP &P [[buffer(3)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    uint T = T2.x, K = P.rows_per_tg, t_col = T / K;\n"
        "    uint cl = tid & (K - 1u), t = tid / K;\n"
        "    uint xy = tgid.x * K + cl, b = tgid.y;\n"
        "    uint plane = P.ny * P.nxh, nz = P.nz, base = cl * nz;\n"
        "    bool act = (b < P.batch && xy < plane);\n"
        "    ulong sl = ulong(b) * ulong(nz) * ulong(plane) + xy;\n"
        "    device float2 *gb = gbuf + sl, *cb = chat + sl;\n"
        "    device const float2 *tw = tw_c2c_all + P.tw_c2c_off;\n"
        "    if (act) { for (uint z = t; z < nz; z += t_col) sm[base + swz16(z)] = gb[ulong(z) * plane]; }\n"
        "    else     { for (uint z = t; z < nz; z += t_col) sm[base + swz16(z)] = float2(0.0f); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, nz, t, tw, false);\n"
        "    if (act) {\n"
        "        if (P.mode == 0u) {\n"
        "            for (uint r = t; r < nz; r += t_col) cb[ulong(r) * plane] = sm[base + swz16(r)];\n"
        "        } else {\n"
        "            uint y = xy / P.nxh, col = xy % P.nxh;\n"
        "            int qi = (y <= (P.ny >> 1u)) ? int(y) : (int(y) - int(P.ny));\n"
        "            float kx = P.dkx * float(col), ky = P.dky * float(qi);\n"
        "            float kxy2 = kx * kx + ky * ky;\n"
        "            for (uint r = t; r < nz; r += t_col) {\n"
        "                int ri = (r <= (nz >> 1u)) ? int(r) : (int(r) - int(nz));\n"
        "                float kz = P.dkz * float(ri);\n"
        "                float k2 = kxy2 + kz * kz;\n"
        "                float dtm_k2 = P.dtm * k2;\n"
        "                float num_c = 1.0f + dtm_k2 * P.s_stab;\n"
        "                float den = 1.0f + dtm_k2 * (P.kappa * k2 + P.s_stab);\n"
        "                float2 cv = cb[ulong(r) * plane], gv = sm[base + swz16(r)];\n"
        "                float2 nv = float2(fma(num_c, cv.x, -dtm_k2 * gv.x) / den,\n"
        "                                   fma(num_c, cv.y, -dtm_k2 * gv.y) / den);\n"
        "                cb[ulong(r) * plane] = nv;\n"
        "                sm[base + swz16(r)] = nv;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (P.mode != 0u) {\n"
        "        fft_c2c_sm(sm, base, nz, t, tw, true);\n"
        "        if (act) { for (uint z = t; z < nz; z += t_col) gb[ulong(z) * plane] = sm[base + swz16(z)]; }\n"
        "    }\n"
        "}\n"
        "kernel void k_ch_diag(\n"
        "    device const float *cout [[buffer(0)]],\n"
        "    device const float2 *chat [[buffer(1)]],\n"
        "    device float *diag_out [[buffer(2)]],\n"
        "    constant ChP &P [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_mc[MAT_TG], s_fb[MAT_TG], s_gr[MAT_TG];\n"
        "    uint vox = P.nz * P.ny * P.nx, tot = P.batch * vox;\n"
        "    float2 mc = float2(0.0f), fb = float2(0.0f), gr = float2(0.0f);\n"
        "    float wq = 0.25f * P.well_w;\n"
        "    for (uint i = tid; i < tot; i += MAT_TG) {\n"
        "        float c = cout[i];\n"
        "        mc = df_add_f(mc, c);\n"
        "        float t = (P.mode == 2u) ? (c * c - 1.0f) : (c * (1.0f - c));\n"
        "        fb = df_add_f(fb, wq * t * t);\n"
        "    }\n"
        "    uint spec_n = P.nz * P.ny * P.nxh, spec_tot = P.batch * spec_n;\n"
        "    bool is_trans = (P.check_fin != 0u);\n"
        "    for (uint i = tid; i < spec_tot; i += MAT_TG) {\n"
        "        uint rem = i % spec_n;\n"
        "        uint z = 0u, y = 0u, p = 0u;\n"
        "        if (is_trans) { p = rem / P.ny; y = rem % P.ny; }\n"
        "        else { z = rem / (P.ny * P.nxh); uint xy = rem % (P.ny * P.nxh); y = xy / P.nxh; p = xy % P.nxh; }\n"
        "        int qi = (y <= (P.ny >> 1u)) ? int(y) : (int(y) - int(P.ny));\n"
        "        int ri = (P.nz > 1u) ? ((z <= (P.nz >> 1u)) ? int(z) : (int(z) - int(P.nz))) : 0;\n"
        "        float kx = P.dkx * float(p), ky = P.dky * float(qi), kz = P.dkz * float(ri);\n"
        "        float k2 = kx * kx + ky * ky + kz * kz;\n"
        "        float wt = (p == 0u || p == (P.nx >> 1u)) ? 1.0f : 2.0f;\n"
        "        float2 cv = chat[i];\n"
        "        gr = df_add_f(gr, wt * k2 * (cv.x * cv.x + cv.y * cv.y));\n"
        "    }\n"
        "    s_mc[tid] = mc; s_fb[tid] = fb; s_gr[tid] = gr;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = MAT_TG >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            s_mc[tid] = df_add(s_mc[tid], s_mc[tid + off]);\n"
        "            s_fb[tid] = df_add(s_fb[tid], s_fb[tid + off]);\n"
        "            s_gr[tid] = df_add(s_gr[tid], s_gr[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        diag_out[0] = (s_mc[0].x + s_mc[0].y) / float(tot);\n"
        "        float f_bulk = (s_fb[0].x + s_fb[0].y) / float(P.batch);\n"
        "        float f_grad = 0.5f * P.kappa * ((s_gr[0].x + s_gr[0].y) / float(tot));\n"
        "        diag_out[1] = P.scale * (f_bulk + f_grad); // P.scale holds dvol\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pillar 2: Multi-Order-Parameter Allen-Cahn Grain Growth\n"
        "// Fast 4-step temporal-blocked 2D kernel (P <= 8, 24x24 input -> 16x16 output)\n"
        "kernel void k_ac_2d_tb4_p8(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    device atomic_uint *st [[buffer(2)]],\n"
        "    constant AcP &A [[buffer(3)]],\n"
        "    threadgroup float *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    const uint nx = A.nx, ny = A.ny, P = A.P;\n"
        "    const ulong plane = ulong(ny) * ulong(nx);\n"
        "    const int x0 = int(tgid.x * 16u) - 4, y0 = int(tgid.y * 16u) - 4;\n"
        "    bool bad = false;\n"
        "    for (uint idx = tid; idx < 576u; idx += 256u) {\n"
        "        uint ly = idx / 24u, lx = idx - ly * 24u;\n"
        "        int gx = (x0 + int(lx)) % int(nx); if (gx < 0) gx += int(nx);\n"
        "        int gy = (y0 + int(ly)) % int(ny); if (gy < 0) gy += int(ny);\n"
        "        ulong goff = ulong(gy) * nx + uint(gx);\n"
        "        for (uint p = 0u; p < P; p++) {\n"
        "            float v = src[ulong(p) * plane + goff];\n"
        "            sm[p * 576u + idx] = v;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint r = 0u; r < A.steps_blk; r++) {\n"
        "        uint lo = r + 1u, hi = 23u - r;\n"
        "        float nxt[3][8];\n"
        "        uint k = 0u;\n"
        "        for (uint idx = tid; idx < 576u; idx += 256u, k++) {\n"
        "            uint ly = idx / 24u, lx = idx - ly * 24u;\n"
        "            if (lx >= lo && lx < hi && ly >= lo && ly < hi) {\n"
        "                float s2 = 0.0f;\n"
        "                for (uint p = 0u; p < P; p++) {\n"
        "                    float e = sm[p * 576u + idx];\n"
        "                    s2 = fma(e, e, s2);\n"
        "                }\n"
        "                for (uint p = 0u; p < P; p++) {\n"
        "                    uint b = p * 576u;\n"
        "                    float e = sm[b + idx];\n"
        "                    float lap = (sm[b + idx - 1u] - 2.0f * e + sm[b + idx + 1u]) * A.inv_dx2 +\n"
        "                                (sm[b + idx - 24u] - 2.0f * e + sm[b + idx + 24u]) * A.inv_dy2;\n"
        "                    float react = e * fma(A.beta_m2g, e * e, fma(A.two_gamma, s2, -A.alpha));\n"
        "                    float nv = fma(-A.dt_l, fma(-A.kappa, lap, react), e);\n"
        "                    if (!isfinite(nv)) bad = true;\n"
        "                    nxt[k][p] = nv;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        k = 0u;\n"
        "        for (uint idx = tid; idx < 576u; idx += 256u, k++) {\n"
        "            uint ly = idx / 24u, lx = idx - ly * 24u;\n"
        "            if (lx >= lo && lx < hi && ly >= lo && ly < hi) {\n"
        "                for (uint p = 0u; p < P; p++) sm[p * 576u + idx] = nxt[k][p];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint lx = tid & 15u, ly = tid >> 4u;\n"
        "    uint gx = tgid.x * 16u + lx, gy = tgid.y * 16u + ly;\n"
        "    if (gx < nx && gy < ny) {\n"
        "        uint idx = (ly + 4u) * 24u + (lx + 4u);\n"
        "        ulong goff = ulong(gy) * nx + gx;\n"
        "        for (uint p = 0u; p < P; p++) dst[ulong(p) * plane + goff] = sm[p * 576u + idx];\n"
        "    }\n"
        "    if (bad) st_or(st, MAT_ST_NONFIN);\n"
        "}\n"
        "// Fast 2-step temporal-blocked 2D kernel (P <= 16, 16x16 input -> 12x12 output)\n"
        "kernel void k_ac_2d_tb2_p16(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    device atomic_uint *st [[buffer(2)]],\n"
        "    constant AcP &A [[buffer(3)]],\n"
        "    threadgroup float *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    const uint nx = A.nx, ny = A.ny, P = A.P;\n"
        "    const ulong plane = ulong(ny) * ulong(nx);\n"
        "    const uint lx = tid & 15u, ly = tid >> 4u;\n"
        "    int gx = (int(tgid.x * 12u) - 2 + int(lx)) % int(nx); if (gx < 0) gx += int(nx);\n"
        "    int gy = (int(tgid.y * 12u) - 2 + int(ly)) % int(ny); if (gy < 0) gy += int(ny);\n"
        "    ulong goff = ulong(gy) * nx + uint(gx);\n"
        "    bool bad = false;\n"
        "    for (uint p = 0u; p < P; p++) sm[p * 256u + tid] = src[ulong(p) * plane + goff];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint r = 0u; r < A.steps_blk; r++) {\n"
        "        uint lo = r + 1u, hi = 15u - r;\n"
        "        float nxt[16];\n"
        "        if (lx >= lo && lx < hi && ly >= lo && ly < hi) {\n"
        "            float s2 = 0.0f;\n"
        "            for (uint p = 0u; p < P; p++) { float e = sm[p * 256u + tid]; s2 = fma(e, e, s2); }\n"
        "            for (uint p = 0u; p < P; p++) {\n"
        "                uint b = p * 256u;\n"
        "                float e = sm[b + tid];\n"
        "                float lap = (sm[b + tid - 1u] - 2.0f * e + sm[b + tid + 1u]) * A.inv_dx2 +\n"
        "                            (sm[b + tid - 16u] - 2.0f * e + sm[b + tid + 16u]) * A.inv_dy2;\n"
        "                float react = e * fma(A.beta_m2g, e * e, fma(A.two_gamma, s2, -A.alpha));\n"
        "                float nv = fma(-A.dt_l, fma(-A.kappa, lap, react), e);\n"
        "                if (!isfinite(nv)) bad = true;\n"
        "                nxt[p] = nv;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lx >= lo && lx < hi && ly >= lo && ly < hi) {\n"
        "            for (uint p = 0u; p < P; p++) sm[p * 256u + tid] = nxt[p];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lx >= 2u && lx < 14u && ly >= 2u && ly < 14u) {\n"
        "        uint ox = tgid.x * 12u + (lx - 2u), oy = tgid.y * 12u + (ly - 2u);\n"
        "        if (ox < nx && oy < ny) {\n"
        "            ulong ooff = ulong(oy) * nx + ox;\n"
        "            for (uint p = 0u; p < P; p++) dst[ulong(p) * plane + ooff] = sm[p * 256u + tid];\n"
        "        }\n"
        "    }\n"
        "    if (bad) st_or(st, MAT_ST_NONFIN);\n"
        "}\n"
        "// General 1-step 2D/3D Allen-Cahn kernel (any P in [1, 64])\n"
        "kernel void k_ac_step_gen(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    device atomic_uint *st [[buffer(2)]],\n"
        "    constant AcP &A [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x, y = gid.y, z = gid.z;\n"
        "    if (x >= A.nx || y >= A.ny || z >= A.nz) return;\n"
        "    uint nx = A.nx, ny = A.ny, nz = A.nz, P = A.P;\n"
        "    ulong sl = ulong(ny) * ulong(nx), plane = ulong(nz) * sl;\n"
        "    uint xm = (x == 0u) ? (nx - 1u) : (x - 1u);\n"
        "    uint xp = (x + 1u == nx) ? 0u : (x + 1u);\n"
        "    uint ym = (y == 0u) ? (ny - 1u) : (y - 1u);\n"
        "    uint yp = (y + 1u == ny) ? 0u : (y + 1u);\n"
        "    uint zm = (z == 0u) ? (nz - 1u) : (z - 1u);\n"
        "    uint zp = (z + 1u == nz) ? 0u : (z + 1u);\n"
        "    ulong o = ulong(z) * sl + ulong(y) * nx + x;\n"
        "    ulong oxm = ulong(z) * sl + ulong(y) * nx + xm;\n"
        "    ulong oxp = ulong(z) * sl + ulong(y) * nx + xp;\n"
        "    ulong oym = ulong(z) * sl + ulong(ym) * nx + x;\n"
        "    ulong oyp = ulong(z) * sl + ulong(yp) * nx + x;\n"
        "    ulong ozm = ulong(zm) * sl + ulong(y) * nx + x;\n"
        "    ulong ozp = ulong(zp) * sl + ulong(y) * nx + x;\n"
        "    float s2 = 0.0f;\n"
        "    for (uint p = 0u; p < P; p++) {\n"
        "        float e = src[ulong(p) * plane + o];\n"
        "        s2 = fma(e, e, s2);\n"
        "    }\n"
        "    bool bad = false;\n"
        "    for (uint p = 0u; p < P; p++) {\n"
        "        ulong pb = ulong(p) * plane;\n"
        "        float e = src[pb + o];\n"
        "        float lap = (src[pb + oxm] - 2.0f * e + src[pb + oxp]) * A.inv_dx2 +\n"
        "                    (src[pb + oym] - 2.0f * e + src[pb + oyp]) * A.inv_dy2;\n"
        "        if (nz > 1u) lap += (src[pb + ozm] - 2.0f * e + src[pb + ozp]) * A.inv_dz2;\n"
        "        float react = e * fma(A.beta_m2g, e * e, fma(A.two_gamma, s2, -A.alpha));\n"
        "        float nv = fma(-A.dt_l, fma(-A.kappa, lap, react), e);\n"
        "        if (!isfinite(nv)) bad = true;\n"
        "        dst[pb + o] = nv;\n"
        "    }\n"
        "    if (bad) st_or(st, MAT_ST_NONFIN);\n"
        "}\n"
        "kernel void k_ac_diag(\n"
        "    device const float *eta [[buffer(0)]],\n"
        "    device float *diag_out [[buffer(1)]],\n"
        "    constant AcP &A [[buffer(2)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_sum[MAT_TG];\n"
        "    threadgroup uint s_pos[MAT_TG];\n"
        "    uint vox = A.nz * A.ny * A.nx, tot = A.P * vox;\n"
        "    float2 sum = float2(0.0f);\n"
        "    for (uint i = tid; i < tot; i += MAT_TG) sum = df_add_f(sum, eta[i]);\n"
        "    uint pc = 0u;\n"
        "    for (uint i = tid; i < vox; i += MAT_TG) if (eta[i] > 0.0f) pc++;\n"
        "    s_sum[tid] = sum; s_pos[tid] = pc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = MAT_TG >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            s_sum[tid] = df_add(s_sum[tid], s_sum[tid + off]);\n"
        "            s_pos[tid] += s_pos[tid + off];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        diag_out[0] = (s_sum[0].x + s_sum[0].y) / float(tot);\n"
        "        diag_out[1] = float(s_pos[0]) / float(vox);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 3: Pillar 3 (Single-CB FFT Lippmann-Schwinger Homogenization)
// ---------------------------------------------------------------------------

static NSString *mat_msl_part3(void)
{
    static const char s[] =
        "\n"
        "// Validate (lambda, mu) with strict NONFINITE > RANGE and reduce min/max\n"
        "kernel void k_hom_val_p1(\n"
        "    device const float *lam [[buffer(0)]],\n"
        "    device const float *mu [[buffer(1)]],\n"
        "    device float4 *tg_mm [[buffer(2)]],\n"
        "    device atomic_uint *st [[buffer(3)]],\n"
        "    constant HomP &P [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gs [[threads_per_grid]]) {\n"
        "    threadgroup float slmin[MAT_TG], slmax[MAT_TG], smmin[MAT_TG], smmax[MAT_TG];\n"
        "    uint vox = P.nz * P.ny * P.nx;\n"
        "    bool is_3d = (P.nz > 1u);\n"
        "    float lmn = FLT_MAX, lmx = -FLT_MAX, mmn = FLT_MAX, mmx = -FLT_MAX;\n"
        "    bool nf = false, rng = false;\n"
        "    for (uint i = gid; i < vox; i += gs) {\n"
        "        float lv = lam[i], mv = mu[i];\n"
        "        if (!isfinite(lv) || !isfinite(mv)) { nf = true; continue; }\n"
        "        float km = is_3d ? (lv + (2.0f / 3.0f) * mv) : (lv + mv);\n"
        "        if (!(mv > 0.0f) || !(km > 0.0f) || !isfinite(lv + 2.0f * mv)) { rng = true; continue; }\n"
        "        if (lv < lmn) lmn = lv;\n"
        "        if (lv > lmx) lmx = lv;\n"
        "        if (mv < mmn) mmn = mv;\n"
        "        if (mv > mmx) mmx = mv;\n"
        "    }\n"
        "    if (nf) st_or(st, MAT_ST_NONFIN);\n"
        "    if (rng) st_or(st, MAT_ST_RANGE);\n"
        "    slmin[tid] = lmn; slmax[tid] = lmx; smmin[tid] = mmn; smmax[tid] = mmx;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = MAT_TG >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            if (slmin[tid + off] < slmin[tid]) slmin[tid] = slmin[tid + off];\n"
        "            if (slmax[tid + off] > slmax[tid]) slmax[tid] = slmax[tid + off];\n"
        "            if (smmin[tid + off] < smmin[tid]) smmin[tid] = smmin[tid + off];\n"
        "            if (smmax[tid + off] > smmax[tid]) smmax[tid] = smmax[tid + off];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) tg_mm[tgid] = float4(slmin[0], slmax[0], smmin[0], smmax[0]);\n"
        "}\n"
        "kernel void k_hom_val_p2(\n"
        "    device const float4 *tg_mm [[buffer(0)]],\n"
        "    device HomState *hs [[buffer(1)]],\n"
        "    device atomic_uint *st [[buffer(2)]],\n"
        "    constant HomP &P [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float slmin[MAT_TG], slmax[MAT_TG], smmin[MAT_TG], smmax[MAT_TG];\n"
        "    float lmn = FLT_MAX, lmx = -FLT_MAX, mmn = FLT_MAX, mmx = -FLT_MAX;\n"
        "    for (uint i = tid; i < P.num_tgs; i += MAT_TG) {\n"
        "        float4 v = tg_mm[i];\n"
        "        if (v.x < lmn) lmn = v.x; if (v.y > lmx) lmx = v.y;\n"
        "        if (v.z < mmn) mmn = v.z; if (v.w > mmx) mmx = v.w;\n"
        "    }\n"
        "    slmin[tid] = lmn; slmax[tid] = lmx; smmin[tid] = mmn; smmax[tid] = mmx;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = MAT_TG >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            if (slmin[tid + off] < slmin[tid]) slmin[tid] = slmin[tid + off];\n"
        "            if (slmax[tid + off] > slmax[tid]) slmax[tid] = slmax[tid + off];\n"
        "            if (smmin[tid + off] < smmin[tid]) smmin[tid] = smmin[tid + off];\n"
        "            if (smmax[tid + off] > smmax[tid]) smmax[tid] = smmax[tid + off];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float l0 = (P.lam0_user == 0.0f && P.mu0_user == 0.0f) ? (0.5f * slmin[0] + 0.5f * slmax[0]) : P.lam0_user;\n"
        "        float m0 = (P.lam0_user == 0.0f && P.mu0_user == 0.0f) ? (0.5f * smmin[0] + 0.5f * smmax[0]) : P.mu0_user;\n"
        "        if (!isfinite(l0) || !isfinite(m0) || !(m0 > 0.0f) || !isfinite(l0 + 2.0f * m0) || !(l0 + 2.0f * m0 > 0.0f)) {\n"
        "            st_or(st, MAT_ST_RANGE);\n"
        "            l0 = 1.0f; m0 = 1.0f;\n"
        "        }\n"
        "        hs->lam0 = l0; hs->mu0 = m0;\n"
        "        float im0 = 1.0f / m0;\n"
        "        float a0 = ((l0 + m0) / (l0 + 2.0f * m0)) / m0;\n"
        "        if (!isfinite(im0) || !isfinite(a0)) { st_or(st, MAT_ST_NONFIN); im0 = 1.0f; a0 = 0.0f; }\n"
        "        hs->inv_mu0 = im0;\n"
        "        hs->alpha0 = a0;\n"
        "        hs->rho = 0.0f; hs->rho_new = 0.0f; hs->delta = 0.0f;\n"
        "        hs->alpha_cg = 0.0f; hs->beta_cg = 0.0f;\n"
        "        hs->eq_num = 0.0f; hs->eq_den = 0.0f; hs->pad0 = 0.0f;\n"
        "    }\n"
        "}\n"
        "kernel void k_hom_init_eps(\n"
        "    device float *eps [[buffer(0)]],\n"
        "    constant HomP &P [[buffer(1)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint vox = P.nz * P.ny * P.nx;\n"
        "    if (gid >= vox) return;\n"
        "    for (uint k = 0u; k < P.nc; k++) eps[ulong(k) * vox + gid] = P.macro_e[k];\n"
        "}\n"
        "// mode 0: plain R2C of field[nc, nz*ny, nx]; mode 1: fused (C - C0):eps R2C; mode 2: fused C:eps -> s_out & R2C\n"
        "kernel void k_hom_row_r2c(\n"
        "    device const float *eps [[buffer(0)]],\n"
        "    device const float *lam [[buffer(1)]],\n"
        "    device const float *mu [[buffer(2)]],\n"
        "    device const HomState *hs [[buffer(3)]],\n"
        "    device float2 *c_out [[buffer(4)]],\n"
        "    device float *s_out [[buffer(5)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(6)]],\n"
        "    device const float2 *tw_half_all [[buffer(7)]],\n"
        "    constant HomP &P [[buffer(8)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    uint T = T2.x, comp = tgid.y;\n"
        "    if (comp >= P.nc) return;\n"
        "    uint total_rows = P.nz * P.ny;\n"
        "    uint R = P.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint row_id = tgid.x * R + rl;\n"
        "    uint M = P.m, mh = M >> 1u, base = rl * M;\n"
        "    bool act = (row_id < total_rows);\n"
        "    ulong vox = ulong(total_rows) * ulong(P.nx);\n"
        "    ulong spec_n = ulong(total_rows) * ulong(P.nxh);\n"
        "    ulong ro = ulong(row_id) * ulong(P.nx);\n"
        "    device float2 *xo = c_out + ulong(comp) * spec_n + ulong(row_id) * ulong(P.nxh);\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + P.tw_half_off;\n"
        "    float l0 = (P.mode == 1u) ? hs->lam0 : 0.0f;\n"
        "    float m0 = (P.mode == 1u) ? hs->mu0 : 0.0f;\n"
        "    if (act) {\n"
        "        for (uint j = t; j < M; j += t_row) {\n"
        "            ulong i0 = ro + 2u * j, i1 = i0 + 1u;\n"
        "            float a, b;\n"
        "            if (P.mode == 0u) {\n"
        "                a = eps[ulong(comp) * vox + i0];\n"
        "                b = eps[ulong(comp) * vox + i1];\n"
        "            } else {\n"
        "                float la = lam[i0] - l0, ma = mu[i0] - m0;\n"
        "                float lb = lam[i1] - l0, mb = mu[i1] - m0;\n"
        "                if (comp < (P.nc == 3u ? 2u : 3u)) {\n"
        "                    float tra = eps[i0] + eps[vox + i0] + (P.nc == 6u ? eps[2ul * vox + i0] : 0.0f);\n"
        "                    float trb = eps[i1] + eps[vox + i1] + (P.nc == 6u ? eps[2ul * vox + i1] : 0.0f);\n"
        "                    a = fma(2.0f * ma, eps[ulong(comp) * vox + i0], la * tra);\n"
        "                    b = fma(2.0f * mb, eps[ulong(comp) * vox + i1], lb * trb);\n"
        "                } else {\n"
        "                    a = 2.0f * ma * eps[ulong(comp) * vox + i0];\n"
        "                    b = 2.0f * mb * eps[ulong(comp) * vox + i1];\n"
        "                }\n"
        "                if (P.mode == 2u) {\n"
        "                    s_out[ulong(comp) * vox + i0] = a;\n"
        "                    s_out[ulong(comp) * vox + i1] = b;\n"
        "                }\n"
        "            }\n"
        "            sm[base + swz16(j)] = float2(a, b);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint j = t; j < M; j += t_row) sm[base + swz16(j)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, M, t, tw_c2c, false);\n"
        "    if (act) {\n"
        "        if (t == 0u) {\n"
        "            float2 dc = sm[base + swz16(0u)];\n"
        "            xo[0u] = float2(dc.x + dc.y, 0.0f);\n"
        "            xo[M]  = float2(dc.x - dc.y, 0.0f);\n"
        "            float2 zm = sm[base + swz16(mh)];\n"
        "            xo[mh] = float2(zm.x, -zm.y);\n"
        "        }\n"
        "        for (uint k = 1u + t; k < mh; k += t_row) {\n"
        "            uint mk = M - k;\n"
        "            float2 a = sm[base + swz16(k)], b = sm[base + swz16(mk)];\n"
        "            float2 e = float2(0.5f * a.x + 0.5f * b.x, 0.5f * a.y - 0.5f * b.y);\n"
        "            float2 o = float2(0.5f * a.y + 0.5f * b.y, 0.5f * b.x - 0.5f * a.x);\n"
        "            float2 w = cmul(tw_half[k], o);\n"
        "            xo[k] = e + w;\n"
        "            xo[mk] = float2(e.x - w.x, -(e.y - w.y));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void k_hom_row_c2r(\n"
        "    device const float2 *c_in [[buffer(0)]],\n"
        "    device float *out [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    device const float2 *tw_half_all [[buffer(3)]],\n"
        "    constant HomP &P [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 T2 [[threads_per_threadgroup]]) {\n"
        "    uint T = T2.x, comp = tgid.y;\n"
        "    if (comp >= P.nc) return;\n"
        "    uint total_rows = P.nz * P.ny;\n"
        "    uint R = P.rows_per_tg, t_row = T / R;\n"
        "    uint rl = tid / t_row, t = tid & (t_row - 1u);\n"
        "    uint row_id = tgid.x * R + rl;\n"
        "    uint M = P.m, mh = M >> 1u, base = rl * M;\n"
        "    bool act = (row_id < total_rows);\n"
        "    ulong vox = ulong(total_rows) * ulong(P.nx);\n"
        "    ulong spec_n = ulong(total_rows) * ulong(P.nxh);\n"
        "    device const float2 *xi = c_in + ulong(comp) * spec_n + ulong(row_id) * ulong(P.nxh);\n"
        "    device float *xo = out + ulong(comp) * vox + ulong(row_id) * ulong(P.nx);\n"
        "    device const float2 *tw_c2c = tw_c2c_all + P.tw_c2c_off;\n"
        "    device const float2 *tw_half = tw_half_all + P.tw_half_off;\n"
        "    if (act) {\n"
        "        if (t == 0u) {\n"
        "            float x0 = xi[0u].x, xm = xi[M].x;\n"
        "            sm[base + swz16(0u)] = float2(x0 + xm, x0 - xm);\n"
        "            float2 xh = xi[mh];\n"
        "            sm[base + swz16(mh)] = float2(2.0f * xh.x, -2.0f * xh.y);\n"
        "        }\n"
        "        for (uint k = 1u + t; k < mh; k += t_row) {\n"
        "            uint mk = M - k;\n"
        "            float2 a = xi[k], b = xi[mk];\n"
        "            float2 e2 = float2(a.x + b.x, a.y - b.y);\n"
        "            float2 d = float2(a.x - b.x, a.y + b.y);\n"
        "            float2 w = tw_half[k];\n"
        "            float2 o2 = float2(fma(w.x, d.x, w.y * d.y), fma(w.x, d.y, -w.y * d.x));\n"
        "            sm[base + swz16(k)]  = float2(e2.x - o2.y, e2.y + o2.x);\n"
        "            sm[base + swz16(mk)] = float2(e2.x + o2.y, -e2.y + o2.x);\n"
        "        }\n"
        "    } else {\n"
        "        for (uint j = t; j < M; j += t_row) sm[base + swz16(j)] = float2(0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, base, M, t, tw_c2c, true);\n"
        "    if (act) {\n"
        "        float sc = P.scale;\n"
        "        for (uint j = t; j < M; j += t_row) {\n"
        "            float2 v = sm[base + swz16(j)] * sc;\n"
        "            xo[2u * j] = v.x; xo[2u * j + 1u] = v.y;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "// 2D Fused 3-component column forward FFT + -Gamma0 + column inverse FFT (ny <= 1024)\n"
        "// Holds all 3 components (xx, yy, xy) simultaneously in sm[3 * ny] (<= 24 KiB).\n"
        "kernel void k_hom_col_gamma_2d(\n"
        "    device float2 *cbuf [[buffer(0)]],\n"
        "    device const HomState *hs [[buffer(1)]],\n"
        "    device const float2 *tw_c2c_all [[buffer(2)]],\n"
        "    constant HomP &P [[buffer(3)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint T [[threads_per_threadgroup]]) {\n"
        "    uint col = tgid, ny = P.ny, nxh = P.nxh;\n"
        "    if (col >= nxh) return;\n"
        "    ulong spec_n = ulong(ny) * ulong(nxh);\n"
        "    bool is_trans = (P.mode & 2u) != 0u;\n"
        "    bool set_dc = (P.mode & 1u) != 0u;\n"
        "    device const float2 *tw = tw_c2c_all + P.tw_c2c_off;\n"
        "    for (uint c = 0u; c < 3u; c++) {\n"
        "        device float2 *sl = cbuf + ulong(c) * spec_n;\n"
        "        if (is_trans) {\n"
        "            for (uint y = tid; y < ny; y += T) sm[c * ny + swz16(y)] = sl[ulong(col) * ny + y];\n"
        "        } else {\n"
        "            for (uint y = tid; y < ny; y += T) sm[c * ny + swz16(y)] = sl[ulong(y) * nxh + col];\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, 0u, ny, tid, tw, false);\n"
        "    fft_c2c_sm(sm, ny, ny, tid, tw, false);\n"
        "    fft_c2c_sm(sm, 2u * ny, ny, tid, tw, false);\n"
        "    float inv_mu0 = hs->inv_mu0, half_im0 = 0.5f * inv_mu0, a0 = hs->alpha0;\n"
        "    float kx = (col == (P.nx >> 1u)) ? 0.0f : (P.dkx * float(col));\n"
        "    float ntot = float(ny) * float(P.nx);\n"
        "    for (uint q = tid; q < ny; q += T) {\n"
        "        uint idx = swz16(q);\n"
        "        if (col == 0u && q == 0u) {\n"
        "            sm[idx]          = set_dc ? float2(ntot * P.macro_e[0], 0.0f) : float2(0.0f);\n"
        "            sm[ny + idx]     = set_dc ? float2(ntot * P.macro_e[1], 0.0f) : float2(0.0f);\n"
        "            sm[2u * ny + idx]= set_dc ? float2(ntot * P.macro_e[2], 0.0f) : float2(0.0f);\n"
        "            continue;\n"
        "        }\n"
        "        float ky = (q == (ny >> 1u)) ? 0.0f : (P.dky * float((q < (ny >> 1u)) ? int(q) : (int(q) - int(ny))));\n"
        "        float k2 = kx * kx + ky * ky;\n"
        "        if (k2 == 0.0f) {\n"
        "            sm[idx] = float2(0.0f); sm[ny + idx] = float2(0.0f); sm[2u * ny + idx] = float2(0.0f);\n"
        "            continue;\n"
        "        }\n"
        "        float inv_k = 1.0f / sqrt(k2);\n"
        "        float nx_u = kx * inv_k, ny_u = ky * inv_k;\n"
        "        float2 t0 = sm[idx], t1 = sm[ny + idx], t2 = sm[2u * ny + idx];\n"
        "        float2 tx = t0 * nx_u + t2 * ny_u;\n"
        "        float2 ty = t2 * nx_u + t1 * ny_u;\n"
        "        float2 sc = tx * nx_u + ty * ny_u;\n"
        "        sm[idx]           = -(inv_mu0 * nx_u * tx - a0 * nx_u * nx_u * sc);\n"
        "        sm[ny + idx]      = -(inv_mu0 * ny_u * ty - a0 * ny_u * ny_u * sc);\n"
        "        sm[2u * ny + idx] = -(half_im0 * (nx_u * ty + ny_u * tx) - a0 * nx_u * ny_u * sc);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_c2c_sm(sm, 0u, ny, tid, tw, true);\n"
        "    fft_c2c_sm(sm, ny, ny, tid, tw, true);\n"
        "    fft_c2c_sm(sm, 2u * ny, ny, tid, tw, true);\n"
        "    for (uint c = 0u; c < 3u; c++) {\n"
        "        device float2 *sl = cbuf + ulong(c) * spec_n;\n"
        "        if (is_trans) {\n"
        "            for (uint y = tid; y < ny; y += T) sl[ulong(col) * ny + y] = sm[c * ny + swz16(y)];\n"
        "        } else {\n"
        "            for (uint y = tid; y < ny; y += T) sl[ulong(y) * nxh + col] = sm[c * ny + swz16(y)];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "// General 2D/3D pointwise -Gamma0 kernel (for ny > 1024 or 3D)\n"
        "kernel void k_hom_gamma_ptwise(\n"
        "    device float2 *cbuf [[buffer(0)]],\n"
        "    device const HomState *hs [[buffer(1)]],\n"
        "    constant HomP &P [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint spec_n = P.nz * P.ny * P.nxh;\n"
        "    if (gid >= spec_n) return;\n"
        "    bool is_trans = (P.mode & 2u) != 0u;\n"
        "    bool set_dc = (P.mode & 1u) != 0u;\n"
        "    uint z = 0u, y = 0u, p = 0u;\n"
        "    if (is_trans) { p = gid / P.ny; y = gid % P.ny; }\n"
        "    else { z = gid / (P.ny * P.nxh); uint xy = gid % (P.ny * P.nxh); y = xy / P.nxh; p = xy % P.nxh; }\n"
        "    if (p == 0u && y == 0u && z == 0u) {\n"
        "        float ntot = float(P.nz) * float(P.ny) * float(P.nx);\n"
        "        for (uint k = 0u; k < P.nc; k++) {\n"
        "            cbuf[ulong(k) * spec_n + gid] = set_dc ? float2(ntot * P.macro_e[k], 0.0f) : float2(0.0f);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    float kx = (p == (P.nx >> 1u)) ? 0.0f : (P.dkx * float(p));\n"
        "    float ky = (y == (P.ny >> 1u)) ? 0.0f : (P.dky * float((y < (P.ny >> 1u)) ? int(y) : (int(y) - int(P.ny))));\n"
        "    float kz = (P.nz == 1u || z == (P.nz >> 1u)) ? 0.0f : (P.dkz * float((z < (P.nz >> 1u)) ? int(z) : (int(z) - int(P.nz))));\n"
        "    float k2 = kx * kx + ky * ky + kz * kz;\n"
        "    if (k2 == 0.0f) {\n"
        "        for (uint k = 0u; k < P.nc; k++) cbuf[ulong(k) * spec_n + gid] = float2(0.0f);\n"
        "        return;\n"
        "    }\n"
        "    float inv_k = 1.0f / sqrt(k2);\n"
        "    float nx_u = kx * inv_k, ny_u = ky * inv_k, nz_u = kz * inv_k;\n"
        "    float inv_mu0 = hs->inv_mu0, half_im0 = 0.5f * inv_mu0, a0 = hs->alpha0;\n"
        "    if (P.nc == 3u) {\n"
        "        float2 t0 = cbuf[gid], t1 = cbuf[spec_n + gid], t2 = cbuf[2ul * spec_n + gid];\n"
        "        float2 tx = t0 * nx_u + t2 * ny_u, ty = t2 * nx_u + t1 * ny_u;\n"
        "        float2 sc = tx * nx_u + ty * ny_u;\n"
        "        cbuf[gid]                = -(inv_mu0 * nx_u * tx - a0 * nx_u * nx_u * sc);\n"
        "        cbuf[spec_n + gid]       = -(inv_mu0 * ny_u * ty - a0 * ny_u * ny_u * sc);\n"
        "        cbuf[2ul * spec_n + gid] = -(half_im0 * (nx_u * ty + ny_u * tx) - a0 * nx_u * ny_u * sc);\n"
        "    } else {\n"
        "        float2 a00 = cbuf[0ul * spec_n + gid], a11 = cbuf[1ul * spec_n + gid], a22 = cbuf[2ul * spec_n + gid];\n"
        "        float2 a12 = cbuf[3ul * spec_n + gid], a02 = cbuf[4ul * spec_n + gid], a01 = cbuf[5ul * spec_n + gid];\n"
        "        float2 t0 = a00 * nx_u + a01 * ny_u + a02 * nz_u;\n"
        "        float2 t1 = a01 * nx_u + a11 * ny_u + a12 * nz_u;\n"
        "        float2 t2 = a02 * nx_u + a12 * ny_u + a22 * nz_u;\n"
        "        float2 sc = t0 * nx_u + t1 * ny_u + t2 * nz_u;\n"
        "        cbuf[0ul * spec_n + gid] = -(inv_mu0 * nx_u * t0 - a0 * nx_u * nx_u * sc);\n"
        "        cbuf[1ul * spec_n + gid] = -(inv_mu0 * ny_u * t1 - a0 * ny_u * ny_u * sc);\n"
        "        cbuf[2ul * spec_n + gid] = -(inv_mu0 * nz_u * t2 - a0 * nz_u * nz_u * sc);\n"
        "        cbuf[3ul * spec_n + gid] = -(half_im0 * (ny_u * t2 + nz_u * t1) - a0 * ny_u * nz_u * sc);\n"
        "        cbuf[4ul * spec_n + gid] = -(half_im0 * (nx_u * t2 + nz_u * t0) - a0 * nx_u * nz_u * sc);\n"
        "        cbuf[5ul * spec_n + gid] = -(half_im0 * (nx_u * t1 + ny_u * t0) - a0 * nx_u * ny_u * sc);\n"
        "    }\n"
        "}\n"
        "// CG-FFT kernels (single-CB, zero host sync)\n"
        "kernel void k_hom_cg_dot_p1(\n"
        "    device const float *a [[buffer(0)]],\n"
        "    device const float *b [[buffer(1)]],\n"
        "    device float *tg_sum [[buffer(2)]],\n"
        "    constant HomP &P [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gs [[threads_per_grid]]) {\n"
        "    threadgroup float2 s_sm[MAT_TG];\n"
        "    uint vox = P.nz * P.ny * P.nx;\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint i = gid; i < vox; i += gs) {\n"
        "        float v = a[i] * b[i] + a[vox + i] * b[vox + i];\n"
        "        if (P.nc == 3u) v = fma(2.0f, a[2ul * vox + i] * b[2ul * vox + i], v);\n"
        "        else {\n"
        "            v = fma(a[2ul * vox + i], b[2ul * vox + i], v);\n"
        "            v = fma(2.0f, a[3ul * vox + i] * b[3ul * vox + i] + a[4ul * vox + i] * b[4ul * vox + i] + a[5ul * vox + i] * b[5ul * vox + i], v);\n"
        "        }\n"
        "        acc = df_add_f(acc, v);\n"
        "    }\n"
        "    s_sm[tid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = MAT_TG >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) s_sm[tid] = df_add(s_sm[tid], s_sm[tid + off]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) tg_sum[tgid] = s_sm[0].x + s_sm[0].y;\n"
        "}\n"
        "// mode 0: init rho = -dot; mode 1: delta = dot, alpha = rho/delta; mode 2: rho_new = -dot, beta = rho_new/rho\n"
        "kernel void k_hom_cg_dot_p2(\n"
        "    device const float *tg_sum [[buffer(0)]],\n"
        "    device HomState *hs [[buffer(1)]],\n"
        "    constant HomP &P [[buffer(2)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_sm[MAT_TG];\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint i = tid; i < P.num_tgs; i += MAT_TG) acc = df_add_f(acc, tg_sum[i]);\n"
        "    s_sm[tid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = MAT_TG >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) s_sm[tid] = df_add(s_sm[tid], s_sm[tid + off]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float v = s_sm[0].x + s_sm[0].y;\n"
        "        if (P.mode == 0u) {\n"
        "            hs->rho = -v;\n"
        "        } else if (P.mode == 1u) {\n"
        "            hs->delta = v;\n"
        "            hs->alpha_cg = (hs->rho > 1e-30f && v > 1e-30f) ? (hs->rho / v) : 0.0f;\n"
        "        } else {\n"
        "            float rn = -v;\n"
        "            hs->rho_new = rn;\n"
        "            hs->beta_cg = (hs->rho > 1e-30f && rn > 1e-30f) ? (rn / hs->rho) : 0.0f;\n"
        "            hs->rho = (hs->rho > 1e-30f && hs->delta > 1e-30f) ? rn : 0.0f;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "// Fused q = C:p AND delta = <p, q>_F partial sums!\n"
        "kernel void k_hom_cg_hooke_p1(\n"
        "    device const float *p_buf [[buffer(0)]],\n"
        "    device const float *lam [[buffer(1)]],\n"
        "    device const float *mu [[buffer(2)]],\n"
        "    device float *q_buf [[buffer(3)]],\n"
        "    device float *tg_sum [[buffer(4)]],\n"
        "    constant HomP &P [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gs [[threads_per_grid]]) {\n"
        "    threadgroup float2 s_sm[MAT_TG];\n"
        "    uint vox = P.nz * P.ny * P.nx;\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint i = gid; i < vox; i += gs) {\n"
        "        float lv = lam[i], two_m = 2.0f * mu[i];\n"
        "        if (P.nc == 3u) {\n"
        "            float p0 = p_buf[i], p1 = p_buf[vox + i], p2 = p_buf[2ul * vox + i];\n"
        "            float ltr = lv * (p0 + p1);\n"
        "            float q0 = fma(two_m, p0, ltr), q1 = fma(two_m, p1, ltr), q2 = two_m * p2;\n"
        "            q_buf[i] = q0; q_buf[vox + i] = q1; q_buf[2ul * vox + i] = q2;\n"
        "            acc = df_add_f(acc, p0 * q0 + p1 * q1 + 2.0f * p2 * q2);\n"
        "        } else {\n"
        "            float p0 = p_buf[i], p1 = p_buf[vox + i], p2 = p_buf[2ul * vox + i];\n"
        "            float p3 = p_buf[3ul * vox + i], p4 = p_buf[4ul * vox + i], p5 = p_buf[5ul * vox + i];\n"
        "            float ltr = lv * (p0 + p1 + p2);\n"
        "            float q0 = fma(two_m, p0, ltr), q1 = fma(two_m, p1, ltr), q2 = fma(two_m, p2, ltr);\n"
        "            float q3 = two_m * p3, q4 = two_m * p4, q5 = two_m * p5;\n"
        "            q_buf[i] = q0; q_buf[vox + i] = q1; q_buf[2ul * vox + i] = q2;\n"
        "            q_buf[3ul * vox + i] = q3; q_buf[4ul * vox + i] = q4; q_buf[5ul * vox + i] = q5;\n"
        "            acc = df_add_f(acc, p0*q0 + p1*q1 + p2*q2 + 2.0f*(p3*q3 + p4*q4 + p5*q5));\n"
        "        }\n"
        "    }\n"
        "    s_sm[tid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = MAT_TG >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) s_sm[tid] = df_add(s_sm[tid], s_sm[tid + off]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) tg_sum[tgid] = s_sm[0].x + s_sm[0].y;\n"
        "}\n"
        "kernel void k_hom_cg_axpy(\n"
        "    device float *eps [[buffer(0)]],\n"
        "    device float *s_buf [[buffer(1)]],\n"
        "    device const float *p_buf [[buffer(2)]],\n"
        "    device const float *q_buf [[buffer(3)]],\n"
        "    device const HomState *hs [[buffer(4)]],\n"
        "    constant HomP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint tot = P.nc * P.nz * P.ny * P.nx;\n"
        "    if (gid >= tot) return;\n"
        "    float a = hs->alpha_cg;\n"
        "    if (a == 0.0f) return;\n"
        "    eps[gid] = fma(a, p_buf[gid], eps[gid]);\n"
        "    s_buf[gid] = fma(a, q_buf[gid], s_buf[gid]);\n"
        "}\n"
        "kernel void k_hom_cg_upd_p(\n"
        "    device float *p_buf [[buffer(0)]],\n"
        "    device const float *z_buf [[buffer(1)]],\n"
        "    device const HomState *hs [[buffer(2)]],\n"
        "    constant HomP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint tot = P.nc * P.nz * P.ny * P.nx;\n"
        "    if (gid >= tot) return;\n"
        "    if (P.mode == 0u) { p_buf[gid] = z_buf[gid]; return; }\n"
        "    float b = hs->beta_cg;\n"
        "    p_buf[gid] = fma(b, p_buf[gid], z_buf[gid]);\n"
        "}\n"
        "kernel void k_hom_final_p1(\n"
        "    device const float *eps [[buffer(0)]],\n"
        "    device const float *lam [[buffer(1)]],\n"
        "    device const float *mu [[buffer(2)]],\n"
        "    device float *sig_out [[buffer(3)]],\n"
        "    device float *s_tmp [[buffer(4)]],\n"
        "    device float *tg_ms [[buffer(5)]],\n"
        "    device atomic_uint *st [[buffer(6)]],\n"
        "    constant HomP &P [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gs [[threads_per_grid]]) {\n"
        "    threadgroup float2 sm[6][MAT_TG];\n"
        "    if ((atomic_load_explicit(st, memory_order_relaxed) & (MAT_ST_NONFIN | MAT_ST_RANGE)) != 0u) return;\n"
        "    uint vox = P.nz * P.ny * P.nx;\n"
        "    bool write_sig = (P.mode & 1u) != 0u;\n"
        "    bool write_tmp = (P.mode & 2u) != 0u;\n"
        "    float2 acc[6]; for (uint k = 0u; k < 6u; k++) acc[k] = float2(0.0f);\n"
        "    bool bad = false;\n"
        "    for (uint i = gid; i < vox; i += gs) {\n"
        "        float lv = lam[i], two_m = 2.0f * mu[i];\n"
        "        if (P.nc == 3u) {\n"
        "            float e0 = eps[i], e1 = eps[vox + i], e2 = eps[2ul * vox + i];\n"
        "            float ltr = lv * (e0 + e1);\n"
        "            float s0 = fma(two_m, e0, ltr), s1 = fma(two_m, e1, ltr), s2 = two_m * e2;\n"
        "            if (!isfinite(e0) || !isfinite(e1) || !isfinite(e2) || !isfinite(s0) || !isfinite(s1) || !isfinite(s2)) bad = true;\n"
        "            if (write_sig) { sig_out[i] = s0; sig_out[vox + i] = s1; sig_out[2ul * vox + i] = s2; }\n"
        "            if (write_tmp) { s_tmp[i] = s0; s_tmp[vox + i] = s1; s_tmp[2ul * vox + i] = s2; }\n"
        "            acc[0] = df_add_f(acc[0], s0); acc[1] = df_add_f(acc[1], s1); acc[2] = df_add_f(acc[2], s2);\n"
        "        } else {\n"
        "            float e0 = eps[i], e1 = eps[vox + i], e2 = eps[2ul * vox + i];\n"
        "            float e3 = eps[3ul * vox + i], e4 = eps[4ul * vox + i], e5 = eps[5ul * vox + i];\n"
        "            float ltr = lv * (e0 + e1 + e2);\n"
        "            float sv[6] = { fma(two_m, e0, ltr), fma(two_m, e1, ltr), fma(two_m, e2, ltr), two_m * e3, two_m * e4, two_m * e5 };\n"
        "            if (!isfinite(e0)||!isfinite(e1)||!isfinite(e2)||!isfinite(e3)||!isfinite(e4)||!isfinite(e5)) bad = true;\n"
        "            for (uint k = 0u; k < 6u; k++) {\n"
        "                if (!isfinite(sv[k])) bad = true;\n"
        "                if (write_sig) sig_out[ulong(k) * vox + i] = sv[k];\n"
        "                if (write_tmp) s_tmp[ulong(k) * vox + i] = sv[k];\n"
        "                acc[k] = df_add_f(acc[k], sv[k]);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (bad) st_or(st, MAT_ST_NONFIN);\n"
        "    for (uint k = 0u; k < 6u; k++) sm[k][tid] = acc[k];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = MAT_TG >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            for (uint k = 0u; k < 6u; k++) sm[k][tid] = df_add(sm[k][tid], sm[k][tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid < 6u) tg_ms[tgid * 6u + tid] = sm[tid][0].x + sm[tid][0].y;\n"
        "}\n"
        "kernel void k_hom_final_p2(\n"
        "    device const float *tg_ms [[buffer(0)]],\n"
        "    device float *macro_out [[buffer(1)]],\n"
        "    device atomic_uint *st [[buffer(2)]],\n"
        "    constant HomP &P [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sm[6][MAT_TG];\n"
        "    if ((atomic_load_explicit(st, memory_order_relaxed) & (MAT_ST_NONFIN | MAT_ST_RANGE)) != 0u) return;\n"
        "    float2 acc[6]; for (uint k = 0u; k < 6u; k++) acc[k] = float2(0.0f);\n"
        "    for (uint i = tid; i < P.num_tgs; i += MAT_TG) {\n"
        "        for (uint k = 0u; k < 6u; k++) acc[k] = df_add_f(acc[k], tg_ms[i * 6u + k]);\n"
        "    }\n"
        "    for (uint k = 0u; k < 6u; k++) sm[k][tid] = acc[k];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = MAT_TG >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            for (uint k = 0u; k < 6u; k++) sm[k][tid] = df_add(sm[k][tid], sm[k][tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid < 6u) {\n"
        "        float vox = float(P.nz) * float(P.ny) * float(P.nx);\n"
        "        float v = (tid < P.nc) ? ((sm[tid][0].x + sm[tid][0].y) / vox) : 0.0f;\n"
        "        if (!isfinite(v)) st_or(st, MAT_ST_NONFIN);\n"
        "        macro_out[tid] = v;\n"
        "    }\n"
        "}\n"
        "kernel void k_hom_eq_res(\n"
        "    device const float2 *cbuf [[buffer(0)]],\n"
        "    device HomState *hs [[buffer(1)]],\n"
        "    constant HomP &P [[buffer(2)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_num[MAT_TG], s_den[MAT_TG];\n"
        "    uint spec_n = P.nz * P.ny * P.nxh;\n"
        "    float2 num = float2(0.0f), den = float2(0.0f);\n"
        "    for (uint i = tid; i < spec_n; i += MAT_TG) {\n"
        "        uint z = i / (P.ny * P.nxh), xy = i % (P.ny * P.nxh);\n"
        "        uint y = xy / P.nxh, p = xy % P.nxh;\n"
        "        float kx = (p == (P.nx >> 1u)) ? 0.0f : (P.dkx * float(p));\n"
        "        float ky = (y == (P.ny >> 1u)) ? 0.0f : (P.dky * float((y < (P.ny >> 1u)) ? int(y) : (int(y) - int(P.ny))));\n"
        "        float kz = (P.nz == 1u || z == (P.nz >> 1u)) ? 0.0f : (P.dkz * float((z < (P.nz >> 1u)) ? int(z) : (int(z) - int(P.nz))));\n"
        "        float k2 = kx * kx + ky * ky + kz * kz;\n"
        "        float wt = (p == 0u || p == (P.nx >> 1u)) ? 1.0f : 2.0f;\n"
        "        if (P.nc == 3u) {\n"
        "            float2 s0 = cbuf[i], s1 = cbuf[spec_n + i], s2 = cbuf[2ul * spec_n + i];\n"
        "            float sn = dot(s0, s0) + dot(s1, s1) + 2.0f * dot(s2, s2);\n"
        "            den = df_add_f(den, wt * sn);\n"
        "            if (k2 > 0.0f) {\n"
        "                float ik = 1.0f / sqrt(k2); float ux = kx * ik, uy = ky * ik;\n"
        "                float2 d0 = ux * s0 + uy * s2, d1 = ux * s2 + uy * s1;\n"
        "                num = df_add_f(num, wt * (dot(d0, d0) + dot(d1, d1)));\n"
        "            }\n"
        "        } else {\n"
        "            float2 s0 = cbuf[i], s1 = cbuf[spec_n + i], s2 = cbuf[2ul * spec_n + i];\n"
        "            float2 s3 = cbuf[3ul * spec_n + i], s4 = cbuf[4ul * spec_n + i], s5 = cbuf[5ul * spec_n + i];\n"
        "            float sn = dot(s0,s0)+dot(s1,s1)+dot(s2,s2)+2.0f*(dot(s3,s3)+dot(s4,s4)+dot(s5,s5));\n"
        "            den = df_add_f(den, wt * sn);\n"
        "            if (k2 > 0.0f) {\n"
        "                float ik = 1.0f / sqrt(k2); float ux = kx * ik, uy = ky * ik, uz = kz * ik;\n"
        "                float2 d0 = ux * s0 + uy * s5 + uz * s4;\n"
        "                float2 d1 = ux * s5 + uy * s1 + uz * s3;\n"
        "                float2 d2 = ux * s4 + uy * s3 + uz * s2;\n"
        "                num = df_add_f(num, wt * (dot(d0,d0) + dot(d1,d1) + dot(d2,d2)));\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    s_num[tid] = num; s_den[tid] = den;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = MAT_TG >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            s_num[tid] = df_add(s_num[tid], s_num[tid + off]);\n"
        "            s_den[tid] = df_add(s_den[tid], s_den[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        hs->eq_num = s_num[0].x + s_num[0].y;\n"
        "        hs->eq_den = s_den[0].x + s_den[0].y;\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 4: Pillar 4 (Crystal Plasticity) & Pillar 5 (EAM Many-Body)
// ---------------------------------------------------------------------------

static NSString *mat_msl_part4(void)
{
    static const char s[] =
        "\n"
        "// Pillar 4: Batched Rate-Dependent Crystal Plasticity\n"
        "constant float CP_FCC_M[12][3] = {\n"
        "    {1,1,1},{1,1,1},{1,1,1},{-1,1,1},{-1,1,1},{-1,1,1},\n"
        "    {1,-1,1},{1,-1,1},{1,-1,1},{1,1,-1},{1,1,-1},{1,1,-1}\n"
        "};\n"
        "constant float CP_FCC_S[12][3] = {\n"
        "    {0,1,-1},{-1,0,1},{1,-1,0},{0,1,-1},{1,0,1},{-1,-1,0},\n"
        "    {0,1,1},{-1,0,1},{1,1,0},{0,1,1},{1,0,1},{1,-1,0}\n"
        "};\n"
        "constant float CP_BCC_M[12][3] = {\n"
        "    {0,1,1},{0,1,1},{0,1,-1},{0,1,-1},{1,0,1},{1,0,1},\n"
        "    {1,0,-1},{1,0,-1},{1,1,0},{1,1,0},{1,-1,0},{1,-1,0}\n"
        "};\n"
        "constant float CP_BCC_S[12][3] = {\n"
        "    {1,-1,1},{-1,-1,1},{1,1,1},{-1,1,1},{-1,1,1},{-1,-1,1},\n"
        "    {1,1,1},{1,-1,1},{-1,1,1},{-1,1,-1},{1,1,1},{1,1,-1}\n"
        "};\n"
        "kernel void k_cp_val(\n"
        "    device const float *r_in [[buffer(0)]],\n"
        "    device const float *g_in [[buffer(1)]],\n"
        "    device const float *s_in [[buffer(2)]],\n"
        "    device const float *vg [[buffer(3)]],\n"
        "    device atomic_uint *st [[buffer(4)]],\n"
        "    constant CpP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gs [[threads_per_grid]]) {\n"
        "    bool per_step = (P.mask & 1u) != 0u;\n"
        "    bool has_sin = (P.mask & 2u) != 0u;\n"
        "    ulong vg_st = per_step ? (ulong(P.n_steps) * 9ul) : 9ul;\n"
        "    bool nf = false, rng = false;\n"
        "    for (uint b = gid; b < P.n_grains; b += gs) {\n"
        "        float r[9]; bool rok = true;\n"
        "        for (uint k = 0u; k < 9u; k++) {\n"
        "            r[k] = r_in[ulong(b) * 9ul + k];\n"
        "            if (!isfinite(r[k])) { nf = true; rok = false; }\n"
        "        }\n"
        "        if (rok) {\n"
        "            float e2 = 0.0f;\n"
        "            for (uint i = 0u; i < 3u; i++) {\n"
        "                for (uint j = 0u; j < 3u; j++) {\n"
        "                    float dotv = r[i]*r[j] + r[3u+i]*r[3u+j] + r[6u+i]*r[6u+j];\n"
        "                    float d = dotv - (i == j ? 1.0f : 0.0f);\n"
        "                    e2 += d * d;\n"
        "                }\n"
        "            }\n"
        "            float det = r[0]*(r[4]*r[8]-r[5]*r[7]) - r[1]*(r[3]*r[8]-r[5]*r[6]) + r[2]*(r[3]*r[7]-r[4]*r[6]);\n"
        "            if (!isfinite(e2) || !isfinite(det) || e2 > 1e-4f || det < 0.5f) rng = true;\n"
        "        }\n"
        "        for (uint a = 0u; a < 12u; a++) {\n"
        "            float gv = g_in[ulong(b) * 12ul + a];\n"
        "            if (!isfinite(gv)) nf = true;\n"
        "            else if (!(gv > 0.0f)) rng = true;\n"
        "        }\n"
        "        if (has_sin) {\n"
        "            for (uint k = 0u; k < 6u; k++) if (!isfinite(s_in[ulong(b) * 6ul + k])) nf = true;\n"
        "        }\n"
        "        for (ulong k = 0ul; k < vg_st; k++) {\n"
        "            if (!isfinite(vg[ulong(b) * vg_st + k])) nf = true;\n"
        "        }\n"
        "    }\n"
        "    if (nf) st_or(st, MAT_ST_NONFIN);\n"
        "    if (rng) st_or(st, MAT_ST_RANGE);\n"
        "}\n"
        "kernel void k_cp_step(\n"
        "    device const float *r_in [[buffer(0)]],\n"
        "    device const float *g_in [[buffer(1)]],\n"
        "    device const float *s_in [[buffer(2)]],\n"
        "    device const float *vg [[buffer(3)]],\n"
        "    device float *r_out [[buffer(4)]],\n"
        "    device float *g_out [[buffer(5)]],\n"
        "    device float *s_out [[buffer(6)]],\n"
        "    device float *dp_out [[buffer(7)]],\n"
        "    device atomic_uint *st [[buffer(8)]],\n"
        "    constant CpP &P [[buffer(9)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if ((atomic_load_explicit(st, memory_order_relaxed) & (MAT_ST_NONFIN | MAT_ST_RANGE)) != 0u) return;\n"
        "    uint b = P.b_lo + gid;\n"
        "    if (b >= P.b_hi) return;\n"
        "    const float inv_s6 = 0.40824829046386301636f;\n"
        "    bool per_step = (P.mask & 1u) != 0u;\n"
        "    bool has_sin = (P.mask & 2u) != 0u;\n"
        "    bool has_dp = (P.mask & 4u) != 0u;\n"
        "    ulong vg_st = per_step ? (ulong(P.n_steps) * 9ul) : 9ul;\n"
        "    float R[9], g[12], s[6], dp[6];\n"
        "    for (uint i = 0u; i < 9u; i++) R[i] = r_in[ulong(b) * 9ul + i];\n"
        "    for (uint a = 0u; a < 12u; a++) g[a] = g_in[ulong(b) * 12ul + a];\n"
        "    for (uint i = 0u; i < 6u; i++) { s[i] = 0.0f; dp[i] = 0.0f; }\n"
        "    if (has_sin) {\n"
        "        float sl[6];\n"
        "        for (uint i = 0u; i < 6u; i++) sl[i] = s_in[ulong(b) * 6ul + i];\n"
        "        float M[9];\n"
        "        for (uint j = 0u; j < 3u; j++) {\n"
        "            float r0 = R[j], r1 = R[3u + j], r2 = R[6u + j];\n"
        "            M[0u + j] = sl[0]*r0 + sl[5]*r1 + sl[4]*r2;\n"
        "            M[3u + j] = sl[5]*r0 + sl[1]*r1 + sl[3]*r2;\n"
        "            M[6u + j] = sl[4]*r0 + sl[3]*r1 + sl[2]*r2;\n"
        "        }\n"
        "        s[0] = R[0]*M[0] + R[3]*M[3] + R[6]*M[6];\n"
        "        s[1] = R[1]*M[1] + R[4]*M[4] + R[7]*M[7];\n"
        "        s[2] = R[2]*M[2] + R[5]*M[5] + R[8]*M[8];\n"
        "        s[3] = R[1]*M[2] + R[4]*M[5] + R[7]*M[8];\n"
        "        s[4] = R[0]*M[2] + R[3]*M[5] + R[6]*M[8];\n"
        "        s[5] = R[0]*M[1] + R[3]*M[4] + R[6]*M[7];\n"
        "    }\n"
        "    float Lc_const[9];\n"
        "    if (!per_step) { for (uint i = 0u; i < 9u; i++) Lc_const[i] = vg[ulong(b) * 9ul + i]; }\n"
        "    bool bad = false;\n"
        "    float lam_dt = P.lam * P.dt, tmu_dt = P.two_mu * P.dt;\n"
        "    for (uint step = 0u; step < P.n_steps; step++) {\n"
        "        float L[9];\n"
        "        if (!per_step) { for (uint i = 0u; i < 9u; i++) L[i] = Lc_const[i]; }\n"
        "        else { for (uint i = 0u; i < 9u; i++) L[i] = vg[ulong(b) * vg_st + ulong(step) * 9ul + i]; }\n"
        "        float LR[9], Lc[9];\n"
        "        for (uint i = 0u; i < 3u; i++) {\n"
        "            for (uint j = 0u; j < 3u; j++) {\n"
        "                LR[i*3u+j] = L[i*3u]*R[j] + L[i*3u+1u]*R[3u+j] + L[i*3u+2u]*R[6u+j];\n"
        "            }\n"
        "        }\n"
        "        for (uint i = 0u; i < 3u; i++) {\n"
        "            for (uint j = 0u; j < 3u; j++) {\n"
        "                Lc[i*3u+j] = R[i]*LR[j] + R[3u+i]*LR[3u+j] + R[6u+i]*LR[6u+j];\n"
        "            }\n"
        "        }\n"
        "        float Dc0 = Lc[0], Dc1 = Lc[4], Dc2 = Lc[8];\n"
        "        float Dc3 = 0.5f * Lc[5] + 0.5f * Lc[7];\n"
        "        float Dc4 = 0.5f * Lc[2] + 0.5f * Lc[6];\n"
        "        float Dc5 = 0.5f * Lc[1] + 0.5f * Lc[3];\n"
        "        float Wcx = 0.5f * Lc[7] - 0.5f * Lc[5];\n"
        "        float Wcy = 0.5f * Lc[2] - 0.5f * Lc[6];\n"
        "        float Wcz = 0.5f * Lc[3] - 0.5f * Lc[1];\n"
        "        float ltr = lam_dt * (Dc0 + Dc1 + Dc2);\n"
        "        float st0 = fma(tmu_dt, Dc0, s[0]) + ltr;\n"
        "        float st1 = fma(tmu_dt, Dc1, s[1]) + ltr;\n"
        "        float st2 = fma(tmu_dt, Dc2, s[2]) + ltr;\n"
        "        float st3 = fma(tmu_dt, Dc3, s[3]);\n"
        "        float st4 = fma(tmu_dt, Dc4, s[4]);\n"
        "        float st5 = fma(tmu_dt, Dc5, s[5]);\n"
        "        float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f, dp4 = 0.0f, dp5 = 0.0f;\n"
        "        float wpx = 0.0f, wpy = 0.0f, wpz = 0.0f;\n"
        "        float hdg[12]; float sum_hdg = 0.0f;\n"
        "        for (uint a = 0u; a < 12u; a++) {\n"
        "            float s0 = (P.lattice == 0u) ? CP_FCC_S[a][0] : CP_BCC_S[a][0];\n"
        "            float s1 = (P.lattice == 0u) ? CP_FCC_S[a][1] : CP_BCC_S[a][1];\n"
        "            float s2 = (P.lattice == 0u) ? CP_FCC_S[a][2] : CP_BCC_S[a][2];\n"
        "            float m0 = (P.lattice == 0u) ? CP_FCC_M[a][0] : CP_BCC_M[a][0];\n"
        "            float m1 = (P.lattice == 0u) ? CP_FCC_M[a][1] : CP_BCC_M[a][1];\n"
        "            float m2 = (P.lattice == 0u) ? CP_FCC_M[a][2] : CP_BCC_M[a][2];\n"
        "            float p0 = s0*m0*inv_s6, p1 = s1*m1*inv_s6, p2 = s2*m2*inv_s6;\n"
        "            float p3 = 0.5f*(s1*m2+s2*m1)*inv_s6, p4 = 0.5f*(s0*m2+s2*m0)*inv_s6, p5 = 0.5f*(s0*m1+s1*m0)*inv_s6;\n"
        "            float q0 = 0.5f*(s2*m1-s1*m2)*inv_s6, q1 = 0.5f*(s0*m2-s2*m0)*inv_s6, q2 = 0.5f*(s1*m0-s0*m1)*inv_s6;\n"
        "            float tau = st0*p0 + st1*p1 + st2*p2 + 2.0f*(st3*p3 + st4*p4 + st5*p5);\n"
        "            if (!isfinite(tau)) { bad = true; tau = 0.0f; }\n"
        "            float ratio = fabs(tau) / g[a];\n"
        "            if (!isfinite(ratio)) { bad = true; ratio = 0.0f; }\n"
        "            float dg_abs = 0.0f;\n"
        "            if (ratio > 0.0f) {\n"
        "                float ex = clamp(P.inv_m * log(max(ratio, 1e-37f)), -80.0f, 80.0f);\n"
        "                dg_abs = min(P.g0_dt * exp(ex), P.max_slip_inc);\n"
        "            }\n"
        "            float dg = (tau < 0.0f) ? -dg_abs : dg_abs;\n"
        "            dp0 = fma(dg, p0, dp0); dp1 = fma(dg, p1, dp1); dp2 = fma(dg, p2, dp2);\n"
        "            dp3 = fma(dg, p3, dp3); dp4 = fma(dg, p4, dp4); dp5 = fma(dg, p5, dp5);\n"
        "            wpx = fma(dg, q0, wpx); wpy = fma(dg, q1, wpy); wpz = fma(dg, q2, wpz);\n"
        "            float diff = 1.0f - g[a] / P.g_sat;\n"
        "            if (!isfinite(diff)) { bad = true; diff = 0.0f; }\n"
        "            float ad = fabs(diff);\n"
        "            float ha = P.h0;\n"
        "            if (P.voce_a != 0.0f) {\n"
        "                ha = (ad > 0.0f) ? (P.h0 * exp(clamp(P.voce_a * log(max(ad, 1e-37f)), -80.0f, 80.0f))) : 0.0f;\n"
        "            }\n"
        "            if (diff < 0.0f) ha = -ha;\n"
        "            hdg[a] = ha * dg_abs;\n"
        "            sum_hdg += hdg[a];\n"
        "        }\n"
        "        s[0] = fma(-P.two_mu, dp0, st0); s[1] = fma(-P.two_mu, dp1, st1); s[2] = fma(-P.two_mu, dp2, st2);\n"
        "        s[3] = fma(-P.two_mu, dp3, st3); s[4] = fma(-P.two_mu, dp4, st4); s[5] = fma(-P.two_mu, dp5, st5);\n"
        "        float q_sum = P.latent_q * sum_hdg, one_mq = 1.0f - P.latent_q;\n"
        "        for (uint a = 0u; a < 12u; a++) {\n"
        "            float gn = g[a] + fma(one_mq, hdg[a], q_sum);\n"
        "            if (!isfinite(gn)) bad = true;\n"
        "            else g[a] = max(gn, P.g_min);\n"
        "        }\n"
        "        float wx = fma(P.dt, Wcx, -wpx), wy = fma(P.dt, Wcy, -wpy), wz = fma(P.dt, Wcz, -wpz);\n"
        "        float th2 = wx*wx + wy*wy + wz*wz;\n"
        "        float cA = 1.0f, cB = 0.5f;\n"
        "        if (!isfinite(th2)) { bad = true; } else if (th2 < 1e-4f) {\n"
        "            cA = 1.0f - th2 * ((1.0f / 6.0f) - th2 * (1.0f / 120.0f));\n"
        "            cB = 0.5f - th2 * ((1.0f / 24.0f) - th2 * (1.0f / 720.0f));\n"
        "        } else {\n"
        "            float th = sqrt(th2);\n"
        "            cA = sin(th) / th; cB = (1.0f - cos(th)) / th2;\n"
        "        }\n"
        "        float dR[9];\n"
        "        dR[0] = 1.0f - cB*(wy*wy+wz*wz); dR[1] = cB*wx*wy - cA*wz; dR[2] = cB*wx*wz + cA*wy;\n"
        "        dR[3] = cB*wx*wy + cA*wz; dR[4] = 1.0f - cB*(wx*wx+wz*wz); dR[5] = cB*wy*wz - cA*wx;\n"
        "        dR[6] = cB*wx*wz - cA*wy; dR[7] = cB*wy*wz + cA*wx; dR[8] = 1.0f - cB*(wx*wx+wy*wy);\n"
        "        float Rn[9];\n"
        "        for (uint i = 0u; i < 3u; i++) {\n"
        "            for (uint j = 0u; j < 3u; j++) {\n"
        "                Rn[i*3u+j] = R[i*3u]*dR[j] + R[i*3u+1u]*dR[3u+j] + R[i*3u+2u]*dR[6u+j];\n"
        "            }\n"
        "        }\n"
        "        for (uint i = 0u; i < 9u; i++) R[i] = Rn[i];\n"
        "        if (step + 1u == P.n_steps) {\n"
        "            dp[0] = dp0 / P.dt; dp[1] = dp1 / P.dt; dp[2] = dp2 / P.dt;\n"
        "            dp[3] = dp3 / P.dt; dp[4] = dp4 / P.dt; dp[5] = dp5 / P.dt;\n"
        "        }\n"
        "    }\n"
        "    float M[9], slab[6];\n"
        "    for (uint i = 0u; i < 3u; i++) {\n"
        "        float r0 = R[i*3u], r1 = R[i*3u+1u], r2 = R[i*3u+2u];\n"
        "        M[i*3u]    = r0*s[0] + r1*s[5] + r2*s[4];\n"
        "        M[i*3u+1u] = r0*s[5] + r1*s[1] + r2*s[3];\n"
        "        M[i*3u+2u] = r0*s[4] + r1*s[3] + r2*s[2];\n"
        "    }\n"
        "    slab[0] = M[0]*R[0] + M[1]*R[1] + M[2]*R[2];\n"
        "    slab[1] = M[3]*R[3] + M[4]*R[4] + M[5]*R[5];\n"
        "    slab[2] = M[6]*R[6] + M[7]*R[7] + M[8]*R[8];\n"
        "    slab[3] = M[3]*R[6] + M[4]*R[7] + M[5]*R[8];\n"
        "    slab[4] = M[0]*R[6] + M[1]*R[7] + M[2]*R[8];\n"
        "    slab[5] = M[0]*R[3] + M[1]*R[4] + M[2]*R[5];\n"
        "    for (uint i = 0u; i < 9u; i++) { if (!isfinite(R[i])) bad = true; r_out[ulong(b)*9ul+i] = R[i]; }\n"
        "    for (uint a = 0u; a < 12u; a++) { if (!isfinite(g[a])) bad = true; g_out[ulong(b)*12ul+a] = g[a]; }\n"
        "    for (uint i = 0u; i < 6u; i++) { if (!isfinite(slab[i])) bad = true; s_out[ulong(b)*6ul+i] = slab[i]; }\n"
        "    if (has_dp) {\n"
        "        for (uint i = 0u; i < 3u; i++) {\n"
        "            float r0 = R[i*3u], r1 = R[i*3u+1u], r2 = R[i*3u+2u];\n"
        "            M[i*3u]    = r0*dp[0] + r1*dp[5] + r2*dp[4];\n"
        "            M[i*3u+1u] = r0*dp[5] + r1*dp[1] + r2*dp[3];\n"
        "            M[i*3u+2u] = r0*dp[4] + r1*dp[3] + r2*dp[2];\n"
        "        }\n"
        "        float dpl[6] = {\n"
        "            M[0]*R[0]+M[1]*R[1]+M[2]*R[2], M[3]*R[3]+M[4]*R[4]+M[5]*R[5],\n"
        "            M[6]*R[6]+M[7]*R[7]+M[8]*R[8], M[3]*R[6]+M[4]*R[7]+M[5]*R[8],\n"
        "            M[0]*R[6]+M[1]*R[7]+M[2]*R[8], M[0]*R[3]+M[1]*R[4]+M[2]*R[5]\n"
        "        };\n"
        "        for (uint i = 0u; i < 6u; i++) { if (!isfinite(dpl[i])) bad = true; dp_out[ulong(b)*6ul+i] = dpl[i]; }\n"
        "    }\n"
        "    if (bad) st_or(st, MAT_ST_NONFIN);\n"
        "}\n"
        "\n"
        "// Pillar 5: Embedded-Atom Method (EAM) Periodic 2-Pass Spatial Cell-List\n"
        "static inline float eam_wrap(float x, float L) {\n"
        "    float w = fmod(x, L);\n"
        "    if (w < 0.0f) w += L;\n"
        "    if (!(w >= 0.0f) || w >= L) w = 0.0f;\n"
        "    return w;\n"
        "}\n"
        "static inline float eam_min_img(float d, float L, float hL) {\n"
        "    if (d > hL) d -= L;\n"
        "    else if (d < -hL) d += L;\n"
        "    return d;\n"
        "}\n"
        "static inline float eam_eval_val(device const float4 *c, uint K, float inv_h, float x) {\n"
        "    if (!isfinite(x)) return NAN;\n"
        "    float umax = float(K - 1u);\n"
        "    if (x <= 0.0f) return c[0].x;\n"
        "    float u = x * inv_h;\n"
        "    if (!(u < umax)) return 0.0f;\n"
        "    uint k = uint(u); if (k + 1u >= K) k = K - 2u;\n"
        "    float t = u - float(k);\n"
        "    float4 ck = c[k];\n"
        "    return fma(t, fma(t, fma(t, ck.w, ck.z), ck.y), ck.x);\n"
        "}\n"
        "static inline float2 eam_eval_vd(device const float4 *c, uint K, float inv_h, float x, bool clamp_lin) {\n"
        "    if (!isfinite(x)) return float2(NAN, NAN);\n"
        "    float umax = float(K - 1u);\n"
        "    if (x <= 0.0f) return float2(c[0].x, c[0].y * inv_h);\n"
        "    float u = x * inv_h;\n"
        "    if (!(u < umax)) {\n"
        "        if (clamp_lin) {\n"
        "            float mend = c[K - 1u].y * inv_h;\n"
        "            return float2(fma(mend, x - umax / inv_h, c[K - 1u].x), mend);\n"
        "        }\n"
        "        return float2(0.0f);\n"
        "    }\n"
        "    uint k = uint(u); if (k + 1u >= K) k = K - 2u;\n"
        "    float t = u - float(k);\n"
        "    float4 ck = c[k];\n"
        "    float val = fma(t, fma(t, fma(t, ck.w, ck.z), ck.y), ck.x);\n"
        "    float der = fma(t, fma(3.0f * ck.w, t, 2.0f * ck.z), ck.y) * inv_h;\n"
        "    return float2(val, der);\n"
        "}\n"
        "kernel void k_eam_build_spline(\n"
        "    device const float *y [[buffer(0)]],\n"
        "    device float4 *c [[buffer(1)]],\n"
        "    device atomic_uint *st [[buffer(2)]],\n"
        "    constant uint &K [[buffer(3)]],\n"
        "    constant uint &zero_end [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= K) return;\n"
        "    if (!isfinite(y[gid])) st_or(st, MAT_ST_NONFIN);\n"
        "    if (gid + 1u < K) {\n"
        "        float m0 = (gid == 0u) ? (-1.5f*y[0] + 2.0f*y[1] - 0.5f*y[2]) : (0.5f*(y[gid+1u] - y[gid-1u]));\n"
        "        float m1;\n"
        "        if (gid + 1u == K - 1u) m1 = (zero_end != 0u) ? 0.0f : (1.5f*y[K-1u] - 2.0f*y[K-2u] + 0.5f*y[K-3u]);\n"
        "        else m1 = 0.5f * (y[gid + 2u] - y[gid]);\n"
        "        float dy = y[gid + 1u] - y[gid];\n"
        "        c[gid] = float4(y[gid], m0, 3.0f*dy - 2.0f*m0 - m1, -2.0f*dy + m0 + m1);\n"
        "    } else {\n"
        "        float mend = (zero_end != 0u) ? 0.0f : (1.5f*y[K-1u] - 2.0f*y[K-2u] + 0.5f*y[K-3u]);\n"
        "        c[gid] = float4(y[K-1u], mend, 0.0f, 0.0f);\n"
        "    }\n"
        "}\n"
        "kernel void k_eam_bin_count(\n"
        "    device const float *pos [[buffer(0)]],\n"
        "    device atomic_uint *counts [[buffer(1)]],\n"
        "    device uint *atom_cell [[buffer(2)]],\n"
        "    device atomic_uint *st [[buffer(3)]],\n"
        "    constant EamP &P [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_atoms) return;\n"
        "    float px = pos[ulong(gid)*3ul], py = pos[ulong(gid)*3ul+1ul], pz = pos[ulong(gid)*3ul+2ul];\n"
        "    if (!isfinite(px) || !isfinite(py) || !isfinite(pz)) {\n"
        "        st_or(st, MAT_ST_NONFIN);\n"
        "        atom_cell[gid] = 0u;\n"
        "        atomic_fetch_add_explicit(&counts[0], 1u, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    float wx = eam_wrap(px, P.lx), wy = eam_wrap(py, P.ly), wz = eam_wrap(pz, P.lz);\n"
        "    float fx = wx * P.inv_hx, fy = wy * P.inv_hy, fz = wz * P.inv_hz;\n"
        "    uint cx = !(fx < float(P.nx)) ? (P.nx - 1u) : uint(max(fx, 0.0f));\n"
        "    uint cy = !(fy < float(P.ny)) ? (P.ny - 1u) : uint(max(fy, 0.0f));\n"
        "    uint cz = !(fz < float(P.nz)) ? (P.nz - 1u) : uint(max(fz, 0.0f));\n"
        "    uint cid = (cz * P.ny + cy) * P.nx + cx;\n"
        "    atom_cell[gid] = cid;\n"
        "    atomic_fetch_add_explicit(&counts[cid], 1u, memory_order_relaxed);\n"
        "}\n"
        "kernel void k_eam_scan_p1(\n"
        "    device const uint *counts [[buffer(0)]],\n"
        "    device uint *cstart [[buffer(1)]],\n"
        "    device uint *bsums [[buffer(2)]],\n"
        "    constant EamP &P [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint sm[256];\n"
        "    uint i = tgid * 256u + tid;\n"
        "    uint v = (i < P.ncells) ? counts[i] : 0u;\n"
        "    sm[tid] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 1u; off < 256u; off <<= 1u) {\n"
        "        uint add = (tid >= off) ? sm[tid - off] : 0u;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sm[tid] += add;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (i < P.ncells) cstart[i] = sm[tid] - v;\n"
        "    if (tid == 255u) bsums[tgid] = sm[255];\n"
        "}\n"
        "kernel void k_eam_scan_p2(\n"
        "    device uint *bsums [[buffer(0)]],\n"
        "    device uint *cstart [[buffer(1)]],\n"
        "    constant EamP &P [[buffer(2)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint sm[256];\n"
        "    uint v = (tid < P.nblocks) ? bsums[tid] : 0u;\n"
        "    sm[tid] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 1u; off < 256u; off <<= 1u) {\n"
        "        uint add = (tid >= off) ? sm[tid - off] : 0u;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sm[tid] += add;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid < P.nblocks) bsums[tid] = sm[tid] - v;\n"
        "    if (tid == 255u) cstart[P.ncells] = sm[255];\n"
        "}\n"
        "kernel void k_eam_scan_p3(\n"
        "    device uint *cstart [[buffer(0)]],\n"
        "    device uint *offsets [[buffer(1)]],\n"
        "    device const uint *bsums [[buffer(2)]],\n"
        "    constant EamP &P [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint i = tgid * 256u + tid;\n"
        "    if (i < P.ncells) {\n"
        "        uint val = cstart[i] + bsums[tgid];\n"
        "        cstart[i] = val;\n"
        "        offsets[i] = val;\n"
        "    }\n"
        "}\n"
        "kernel void k_eam_scatter_atoms(\n"
        "    device const float *pos [[buffer(0)]],\n"
        "    device const uint *atom_cell [[buffer(1)]],\n"
        "    device atomic_uint *offsets [[buffer(2)]],\n"
        "    device float4 *spos [[buffer(3)]],\n"
        "    device uint *sorig [[buffer(4)]],\n"
        "    device uint *scell [[buffer(5)]],\n"
        "    constant EamP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_atoms) return;\n"
        "    uint cid = atom_cell[gid];\n"
        "    uint dst = atomic_fetch_add_explicit(&offsets[cid], 1u, memory_order_relaxed);\n"
        "    float px = pos[ulong(gid)*3ul], py = pos[ulong(gid)*3ul+1ul], pz = pos[ulong(gid)*3ul+2ul];\n"
        "    if (isfinite(px) && isfinite(py) && isfinite(pz)) {\n"
        "        spos[dst] = float4(eam_wrap(px, P.lx), eam_wrap(py, P.ly), eam_wrap(pz, P.lz), 0.0f);\n"
        "    } else {\n"
        "        spos[dst] = float4(0.0f);\n"
        "    }\n"
        "    sorig[dst] = gid;\n"
        "    scell[dst] = cid;\n"
        "}\n"
        "static inline uint eam_find_cell(device const uint *cstart, uint ncells, uint s) {\n"
        "    uint lo = 0u, hi = ncells;\n"
        "    while (lo + 1u < hi) { uint mid = lo + ((hi - lo) >> 1u); if (cstart[mid] <= s) lo = mid; else hi = mid; }\n"
        "    return lo;\n"
        "}\n"
        "kernel void k_eam_pass1(\n"
        "    device float4 *spos [[buffer(0)]],\n"
        "    device float *sFi [[buffer(1)]],\n"
        "    device const uint *cstart [[buffer(2)]],\n"
        "    device const uint *scell [[buffer(3)]],\n"
        "    device const float4 *rho_c [[buffer(4)]],\n"
        "    device const float4 *emb_c [[buffer(5)]],\n"
        "    device atomic_uint *st [[buffer(6)]],\n"
        "    constant EamP &P [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint s = P.s_lo + gid;\n"
        "    if (s >= P.s_hi) return;\n"
        "    float4 pi = spos[s];\n"
        "    float px = pi.x, py = pi.y, pz = pi.z;\n"
        "    uint cid = (P.zero_end != 0u) ? scell[s] : eam_find_cell(cstart, P.ncells, s);\n"
        "    uint nxy = P.nx * P.ny, cz = cid / nxy, rem = cid - cz * nxy, cy = rem / P.nx, cx = rem - cy * P.nx;\n"
        "    bool interior = (P.nx >= 3u && P.ny >= 3u && P.nz >= 3u && cx > 0u && cx + 1u < P.nx && cy > 0u && cy + 1u < P.ny && cz > 0u && cz + 1u < P.nz);\n"
        "    float rho_i = 0.0f;\n"
        "    if (interior) {\n"
        "        for (int dz = -1; dz <= 1; dz++) {\n"
        "            uint zb = uint(int(cz) + dz) * nxy;\n"
        "            for (int dy = -1; dy <= 1; dy++) {\n"
        "                uint yb = zb + uint(int(cy) + dy) * P.nx;\n"
        "                uint j0 = cstart[yb + cx - 1u], j1 = cstart[yb + cx + 2u];\n"
        "                for (uint j = j0; j < j1; j++) {\n"
        "                    if (j == s) continue;\n"
        "                    float4 q = spos[j];\n"
        "                    float dx = px - q.x, dyv = py - q.y, dzv = pz - q.z;\n"
        "                    float r2 = fma(dx, dx, fma(dyv, dyv, dzv * dzv));\n"
        "                    if (r2 > 0.0f && r2 < P.rc2) rho_i += eam_eval_val(rho_c, P.n_r, P.inv_dr, sqrt(r2));\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        int dz_lo = (P.nz >= 3u) ? -1 : 0, dz_hi = (P.nz >= 3u) ? 1 : int(P.nz) - 1;\n"
        "        int dy_lo = (P.ny >= 3u) ? -1 : 0, dy_hi = (P.ny >= 3u) ? 1 : int(P.ny) - 1;\n"
        "        for (int dz = dz_lo; dz <= dz_hi; dz++) {\n"
        "            uint ncz = uint((int(cz) + dz + int(P.nz)) % int(P.nz)), zb = ncz * nxy;\n"
        "            for (int dy = dy_lo; dy <= dy_hi; dy++) {\n"
        "                uint ncy = uint((int(cy) + dy + int(P.ny)) % int(P.ny)), yb = zb + ncy * P.nx;\n"
        "                uint a0, b0, a1 = 0u, b1 = 0u;\n"
        "                if (P.nx <= 3u) { a0 = cstart[yb]; b0 = cstart[yb + P.nx]; }\n"
        "                else if (cx > 0u && cx + 1u < P.nx) { a0 = cstart[yb + cx - 1u]; b0 = cstart[yb + cx + 2u]; }\n"
        "                else if (cx == 0u) { a0 = cstart[yb]; b0 = cstart[yb + 2u]; a1 = cstart[yb + P.nx - 1u]; b1 = cstart[yb + P.nx]; }\n"
        "                else { a0 = cstart[yb]; b0 = cstart[yb + 1u]; a1 = cstart[yb + P.nx - 2u]; b1 = cstart[yb + P.nx]; }\n"
        "                for (uint pass = 0u; pass < 2u; pass++) {\n"
        "                    uint j0 = (pass == 0u) ? a0 : a1, j1 = (pass == 0u) ? b0 : b1;\n"
        "                    for (uint j = j0; j < j1; j++) {\n"
        "                        if (j == s) continue;\n"
        "                        float4 q = spos[j];\n"
        "                        float dx = eam_min_img(px - q.x, P.lx, P.hlx);\n"
        "                        float dyv = eam_min_img(py - q.y, P.ly, P.hly);\n"
        "                        float dzv = eam_min_img(pz - q.z, P.lz, P.hlz);\n"
        "                        float r2 = fma(dx, dx, fma(dyv, dyv, dzv * dzv));\n"
        "                        if (r2 > 0.0f && r2 < P.rc2) rho_i += eam_eval_val(rho_c, P.n_r, P.inv_dr, sqrt(r2));\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float2 vd = eam_eval_vd(emb_c, P.n_rho, P.inv_drho, rho_i, true);\n"
        "    if (!isfinite(rho_i) || !isfinite(vd.x) || !isfinite(vd.y)) st_or(st, MAT_ST_NONFIN);\n"
        "    spos[s].w = vd.y;\n"
        "    sFi[s] = vd.x;\n"
        "}\n"
        "kernel void k_eam_pass2(\n"
        "    device const float4 *spos [[buffer(0)]],\n"
        "    device const float *sFi [[buffer(1)]],\n"
        "    device const uint *sorig [[buffer(2)]],\n"
        "    device const uint *cstart [[buffer(3)]],\n"
        "    device const uint *scell [[buffer(4)]],\n"
        "    device const float4 *phi_c [[buffer(5)]],\n"
        "    device const float4 *rho_c [[buffer(6)]],\n"
        "    device float *force_out [[buffer(7)]],\n"
        "    device float *energy_out [[buffer(8)]],\n"
        "    device float4 *sfe_out [[buffer(9)]],\n"
        "    device float *tg_vir [[buffer(10)]],\n"
        "    device atomic_uint *st [[buffer(11)]],\n"
        "    constant EamP &P [[buffer(12)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_idx [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float sm_v[8][8];\n"
        "    uint s = P.s_lo + tgid * MAT_TG + lid;\n"
        "    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f, w5 = 0.0f;\n"
        "    if (s < P.s_hi) {\n"
        "        float4 pi = spos[s];\n"
        "        float px = pi.x, py = pi.y, pz = pi.z, fpi = pi.w;\n"
        "        uint cid = (P.zero_end != 0u) ? scell[s] : eam_find_cell(cstart, P.ncells, s);\n"
        "        uint nxy = P.nx * P.ny, cz = cid / nxy, rem = cid - cz * nxy, cy = rem / P.nx, cx = rem - cy * P.nx;\n"
        "        bool interior = (P.nx >= 3u && P.ny >= 3u && P.nz >= 3u && cx > 0u && cx + 1u < P.nx && cy > 0u && cy + 1u < P.ny && cz > 0u && cz + 1u < P.nz);\n"
        "        float fx = 0.0f, fy = 0.0f, fz = 0.0f, epair = 0.0f;\n"
        "        if (interior) {\n"
        "            for (int dz = -1; dz <= 1; dz++) {\n"
        "                uint zb = uint(int(cz) + dz) * nxy;\n"
        "                for (int dy = -1; dy <= 1; dy++) {\n"
        "                    uint yb = zb + uint(int(cy) + dy) * P.nx;\n"
        "                    uint j0 = cstart[yb + cx - 1u], j1 = cstart[yb + cx + 2u];\n"
        "                    for (uint j = j0; j < j1; j++) {\n"
        "                        if (j == s) continue;\n"
        "                        float4 q = spos[j];\n"
        "                        float dx = px - q.x, dyv = py - q.y, dzv = pz - q.z;\n"
        "                        float r2 = fma(dx, dx, fma(dyv, dyv, dzv * dzv));\n"
        "                        if (r2 > 0.0f && r2 < P.rc2) {\n"
        "                            float r = sqrt(r2);\n"
        "                            float2 pv = eam_eval_vd(phi_c, P.n_r, P.inv_dr, r, false);\n"
        "                            float2 rv = eam_eval_vd(rho_c, P.n_r, P.inv_dr, r, false);\n"
        "                            float gij = -(pv.y + (fpi + q.w) * rv.y) / r;\n"
        "                            float lfx = gij * dx, lfy = gij * dyv, lfz = gij * dzv;\n"
        "                            fx += lfx; fy += lfy; fz += lfz; epair += pv.x;\n"
        "                            if (P.want_vir != 0u) {\n"
        "                                w0 = fma(dx, lfx, w0); w1 = fma(dyv, lfy, w1); w2 = fma(dzv, lfz, w2);\n"
        "                                w3 = fma(dx, lfy, w3); w4 = fma(dx, lfz, w4); w5 = fma(dyv, lfz, w5);\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            int dz_lo = (P.nz >= 3u) ? -1 : 0, dz_hi = (P.nz >= 3u) ? 1 : int(P.nz) - 1;\n"
        "            int dy_lo = (P.ny >= 3u) ? -1 : 0, dy_hi = (P.ny >= 3u) ? 1 : int(P.ny) - 1;\n"
        "            for (int dz = dz_lo; dz <= dz_hi; dz++) {\n"
        "                uint ncz = uint((int(cz) + dz + int(P.nz)) % int(P.nz)), zb = ncz * nxy;\n"
        "                for (int dy = dy_lo; dy <= dy_hi; dy++) {\n"
        "                    uint ncy = uint((int(cy) + dy + int(P.ny)) % int(P.ny)), yb = zb + ncy * P.nx;\n"
        "                    uint a0, b0, a1 = 0u, b1 = 0u;\n"
        "                    if (P.nx <= 3u) { a0 = cstart[yb]; b0 = cstart[yb + P.nx]; }\n"
        "                    else if (cx > 0u && cx + 1u < P.nx) { a0 = cstart[yb + cx - 1u]; b0 = cstart[yb + cx + 2u]; }\n"
        "                    else if (cx == 0u) { a0 = cstart[yb]; b0 = cstart[yb + 2u]; a1 = cstart[yb + P.nx - 1u]; b1 = cstart[yb + P.nx]; }\n"
        "                    else { a0 = cstart[yb]; b0 = cstart[yb + 1u]; a1 = cstart[yb + P.nx - 2u]; b1 = cstart[yb + P.nx]; }\n"
        "                    for (uint pass = 0u; pass < 2u; pass++) {\n"
        "                        uint j0 = (pass == 0u) ? a0 : a1, j1 = (pass == 0u) ? b0 : b1;\n"
        "                        for (uint j = j0; j < j1; j++) {\n"
        "                            if (j == s) continue;\n"
        "                            float4 q = spos[j];\n"
        "                            float dx = eam_min_img(px - q.x, P.lx, P.hlx);\n"
        "                            float dyv = eam_min_img(py - q.y, P.ly, P.hly);\n"
        "                            float dzv = eam_min_img(pz - q.z, P.lz, P.hlz);\n"
        "                            float r2 = fma(dx, dx, fma(dyv, dyv, dzv * dzv));\n"
        "                            if (r2 > 0.0f && r2 < P.rc2) {\n"
        "                                float r = sqrt(r2);\n"
        "                                float2 pv = eam_eval_vd(phi_c, P.n_r, P.inv_dr, r, false);\n"
        "                                float2 rv = eam_eval_vd(rho_c, P.n_r, P.inv_dr, r, false);\n"
        "                                float gij = -(pv.y + (fpi + q.w) * rv.y) / r;\n"
        "                                float lfx = gij * dx, lfy = gij * dyv, lfz = gij * dzv;\n"
        "                                fx += lfx; fy += lfy; fz += lfz; epair += pv.x;\n"
        "                                if (P.want_vir != 0u) {\n"
        "                                    w0 = fma(dx, lfx, w0); w1 = fma(dyv, lfy, w1); w2 = fma(dzv, lfz, w2);\n"
        "                                    w3 = fma(dx, lfy, w3); w4 = fma(dx, lfz, w4); w5 = fma(dyv, lfz, w5);\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float ei = sFi[s] + 0.5f * epair;\n"
        "        if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz) || !isfinite(ei)) st_or(st, MAT_ST_NONFIN);\n"
        "        if (P.write_sorted != 0u) {\n"
        "            sfe_out[s] = float4(fx, fy, fz, ei);\n"
        "        } else {\n"
        "            uint oi = sorig[s];\n"
        "            force_out[ulong(oi)*3ul] = fx; force_out[ulong(oi)*3ul+1ul] = fy; force_out[ulong(oi)*3ul+2ul] = fz;\n"
        "            energy_out[oi] = ei;\n"
        "        }\n"
        "        w0 *= 0.5f; w1 *= 0.5f; w2 *= 0.5f; w3 *= 0.5f; w4 *= 0.5f; w5 *= 0.5f;\n"
        "    }\n"
        "    if (P.want_vir != 0u) {\n"
        "        float r0 = simd_sum(w0), r1 = simd_sum(w1), r2 = simd_sum(w2);\n"
        "        float r3 = simd_sum(w3), r4 = simd_sum(w4), r5 = simd_sum(w5);\n"
        "        if (sg_idx == 0u) {\n"
        "            sm_v[sg_id][0] = r0; sm_v[sg_id][1] = r1; sm_v[sg_id][2] = r2;\n"
        "            sm_v[sg_id][3] = r3; sm_v[sg_id][4] = r4; sm_v[sg_id][5] = r5;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < 6u) {\n"
        "            float tot = 0.0f;\n"
        "            for (uint k = 0u; k < 8u; k++) tot += sm_v[k][lid];\n"
        "            tg_vir[tgid * 6u + lid] = tot;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void k_eam_virial_red(\n"
        "    device const float *tg_vir [[buffer(0)]],\n"
        "    device float *vir_out [[buffer(1)]],\n"
        "    device atomic_uint *st [[buffer(2)]],\n"
        "    constant EamP &P [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sm[6][MAT_TG];\n"
        "    if ((atomic_load_explicit(st, memory_order_relaxed) & (MAT_ST_NONFIN | MAT_ST_RANGE)) != 0u) return;\n"
        "    float2 acc[6]; for (uint k = 0u; k < 6u; k++) acc[k] = float2(0.0f);\n"
        "    for (uint i = tid; i < P.num_tgs; i += MAT_TG) {\n"
        "        for (uint k = 0u; k < 6u; k++) acc[k] = df_add_f(acc[k], tg_vir[i * 6u + k]);\n"
        "    }\n"
        "    for (uint k = 0u; k < 6u; k++) sm[k][tid] = acc[k];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = MAT_TG >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) { for (uint k = 0u; k < 6u; k++) sm[k][tid] = df_add(sm[k][tid], sm[k][tid + off]); }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid < 6u) {\n"
        "        float v = sm[tid][0].x + sm[tid][0].y;\n"
        "        if (!isfinite(v)) st_or(st, MAT_ST_NONFIN);\n"
        "        vir_out[tid] = v;\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 5: Pillar 6 (Isotropic Debye Scattering Powder XRD)
// ---------------------------------------------------------------------------

static NSString *mat_msl_part5(void)
{
    static const char s[] =
        "\n"
        "static inline uint xrd_pair_id(uint a, uint b, uint S) {\n"
        "    if (a > b) { uint t = a; a = b; b = t; }\n"
        "    return a * S - (a * (a - 1u)) / 2u + (b - a);\n"
        "}\n"
        "static inline float xrd_sinc(float x) {\n"
        "    if (isnan(x)) return NAN;\n"
        "    if (isinf(x)) return 0.0f;\n"
        "    float ax = fabs(x);\n"
        "    if (ax < 1e-3f) { float x2 = x * x; return 1.0f - x2 * ((1.0f / 6.0f) - x2 * (1.0f / 120.0f)); }\n"
        "    return sin(x) / x;\n"
        "}\n"
        "static inline float xrd_norm3(float dx, float dy, float dz) {\n"
        "    float r2 = fma(dx, dx, fma(dy, dy, dz * dz));\n"
        "    if (isfinite(r2) && r2 > 0.0f) return sqrt(r2);\n"
        "    float mx = max(fabs(dx), max(fabs(dy), fabs(dz)));\n"
        "    if (mx == 0.0f || !isfinite(mx)) return mx;\n"
        "    float sx = dx / mx, sy = dy / mx, sz = dz / mx;\n"
        "    return mx * sqrt(fma(sx, sx, fma(sy, sy, sz * sz)));\n"
        "}\n"
        "kernel void k_xrd_val(\n"
        "    device const float *pos [[buffer(0)]],\n"
        "    device const uint *sp [[buffer(1)]],\n"
        "    device const float *ff [[buffer(2)]],\n"
        "    device const float *qv [[buffer(3)]],\n"
        "    device atomic_uint *st [[buffer(4)]],\n"
        "    constant XrdP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gs [[threads_per_grid]]) {\n"
        "    bool nf = false, rng = false;\n"
        "    uint p_tot = P.n_atoms * 3u;\n"
        "    for (uint i = gid; i < p_tot; i += gs) if (!isfinite(pos[i])) nf = true;\n"
        "    uint ff_tot = P.n_species * P.n_q;\n"
        "    for (uint i = gid; i < ff_tot; i += gs) if (!isfinite(ff[i])) nf = true;\n"
        "    for (uint i = gid; i < P.n_q; i += gs) {\n"
        "        float q = qv[i];\n"
        "        if (!isfinite(q)) nf = true;\n"
        "        else if (q < 0.0f) rng = true;\n"
        "    }\n"
        "    if (P.has_sp != 0u) {\n"
        "        for (uint i = gid; i < P.n_atoms; i += gs) if (sp[i] >= P.n_species) rng = true;\n"
        "    }\n"
        "    if (nf) st_or(st, MAT_ST_NONFIN);\n"
        "    if (rng) st_or(st, MAT_ST_RANGE);\n"
        "}\n"
        "kernel void k_xrd_sp_count(\n"
        "    device const uint *sp [[buffer(0)]],\n"
        "    device atomic_uint *sp_cnt [[buffer(1)]],\n"
        "    constant XrdP &P [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (P.has_sp == 0u) {\n"
        "        if (gid == 0u) atomic_store_explicit(&sp_cnt[0], P.n_atoms, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    if (gid < P.n_atoms) {\n"
        "        uint s = sp[gid];\n"
        "        if (s < P.n_species) atomic_fetch_add_explicit(&sp_cnt[s], 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "// Exact direct pairwise sinc sum: 1 TG (256 threads) per wavevector iq\n"
        "kernel void k_xrd_direct(\n"
        "    device const float *pos [[buffer(0)]],\n"
        "    device const uint *sp [[buffer(1)]],\n"
        "    device const float *ff [[buffer(2)]],\n"
        "    device const float *qv [[buffer(3)]],\n"
        "    device const uint *sp_cnt [[buffer(4)]],\n"
        "    device float *out [[buffer(5)]],\n"
        "    device atomic_uint *st [[buffer(6)]],\n"
        "    constant XrdP &P [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float4 sh[64];\n"
        "    threadgroup float2 s_red[MAT_TG];\n"
        "    if ((atomic_load_explicit(st, memory_order_relaxed) & (MAT_ST_NONFIN | MAT_ST_RANGE)) != 0u) return;\n"
        "    uint iq = P.q_lo + tgid;\n"
        "    if (iq >= P.q_hi) return;\n"
        "    float q = qv[iq];\n"
        "    float fq[16];\n"
        "    for (uint s = 0u; s < P.n_species; s++) fq[s] = ff[ulong(s) * P.n_q + iq];\n"
        "    if (q == 0.0f) {\n"
        "        if (tid == 0u) {\n"
        "            float2 sf = float2(0.0f);\n"
        "            for (uint s = 0u; s < P.n_species; s++) sf = df_add_f(sf, float(sp_cnt[s]) * fq[s]);\n"
        "            float ssum = sf.x + sf.y;\n"
        "            float v = ssum * ssum;\n"
        "            if (!isfinite(v)) st_or(st, MAT_ST_NONFIN);\n"
        "            out[iq] = v;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    float2 acc = float2(0.0f);\n"
        "    uint N = P.n_atoms;\n"
        "    for (uint t0 = 0u; t0 < N; t0 += 64u) {\n"
        "        if (tid < 64u) {\n"
        "            uint j = t0 + tid;\n"
        "            if (j < N) {\n"
        "                uint sj = (P.has_sp != 0u) ? min(sp[j], P.n_species - 1u) : 0u;\n"
        "                sh[tid] = float4(pos[ulong(j)*3ul], pos[ulong(j)*3ul+1ul], pos[ulong(j)*3ul+2ul], fq[sj]);\n"
        "            } else sh[tid] = float4(0.0f);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint cnt = min(64u, N - t0);\n"
        "        for (uint i = tid; i < t0 + cnt; i += MAT_TG) {\n"
        "            if (i >= N) break;\n"
        "            float xi = pos[ulong(i)*3ul], yi = pos[ulong(i)*3ul+1ul], zi = pos[ulong(i)*3ul+2ul];\n"
        "            uint si = (P.has_sp != 0u) ? min(sp[i], P.n_species - 1u) : 0u;\n"
        "            float fi = fq[si];\n"
        "            uint k0 = (i + 1u > t0) ? (i + 1u - t0) : 0u;\n"
        "            float sub = 0.0f;\n"
        "            for (uint k = k0; k < cnt; k++) {\n"
        "                float4 pj = sh[k];\n"
        "                float dx = xi - pj.x, dy = yi - pj.y, dz = zi - pj.z;\n"
        "                float r = xrd_norm3(dx, dy, dz);\n"
        "                sub = fma(pj.w, xrd_sinc(q * r), sub);\n"
        "            }\n"
        "            acc = df_add_f(acc, fi * sub);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    s_red[tid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = MAT_TG >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) s_red[tid] = df_add(s_red[tid], s_red[tid + off]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float2 self = float2(0.0f);\n"
        "        for (uint s = 0u; s < P.n_species; s++) self = df_add_f(self, float(sp_cnt[s]) * fq[s] * fq[s]);\n"
        "        float2 tot = df_add(self, float2(2.0f * s_red[0].x, 2.0f * s_red[0].y));\n"
        "        float v = tot.x + tot.y;\n"
        "        if (!isfinite(v)) st_or(st, MAT_ST_NONFIN);\n"
        "        out[iq] = v;\n"
        "    }\n"
        "}\n"
        "// Fast paired-strip SRAM pair-distance histogram (n_pairs * (n_bins + 1) <= 8192)\n"
        "kernel void k_xrd_hist_sram(\n"
        "    device const float *pos [[buffer(0)]],\n"
        "    device const uint *sp [[buffer(1)]],\n"
        "    device atomic_uint *g_lo [[buffer(2)]],\n"
        "    device atomic_uint *g_hi [[buffer(3)]],\n"
        "    constant XrdP &P [[buffer(4)]],\n"
        "    threadgroup atomic_uint *sm_h [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float4 sh_j[64];\n"
        "    uint stride = P.n_bins + 1u, hlen = P.n_pairs * stride;\n"
        "    for (uint b = tid; b < hlen; b += MAT_TG) atomic_store_explicit(&sm_h[b], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint N = P.n_atoms, S = P.n_species, nb = P.n_bins;\n"
        "    float rmax2 = P.r_max * P.r_max;\n"
        "    bool fast_r2 = (rmax2 > 1e-30f && isfinite(rmax2));\n"
        "    float f_nb = float(nb);\n"
        "    uint s0 = tgid, s1 = (P.n_strips - 1u) - tgid;\n"
        "    uint strips[2] = {s0, s1};\n"
        "    uint n_do = (s0 == s1) ? 1u : 2u;\n"
        "    for (uint sp_i = 0u; sp_i < n_do; sp_i++) {\n"
        "        uint r_base = P.row_lo + strips[sp_i] * 32u;\n"
        "        uint i_loc = tid & 31u, sub_t = tid >> 5u; // 8 threads per row i\n"
        "        uint i = r_base + i_loc;\n"
        "        bool valid_i = (i < P.row_hi && i + 1u < N);\n"
        "        float xi = 0.0f, yi = 0.0f, zi = 0.0f;\n"
        "        uint si = 0u;\n"
        "        if (valid_i) {\n"
        "            xi = pos[ulong(i)*3ul]; yi = pos[ulong(i)*3ul+1ul]; zi = pos[ulong(i)*3ul+2ul];\n"
        "            si = (P.has_sp != 0u) ? min(sp[i], S - 1u) : 0u;\n"
        "        }\n"
        "        for (uint t0 = r_base; t0 < N; t0 += 64u) {\n"
        "            if (tid < 64u) {\n"
        "                uint j = t0 + tid;\n"
        "                if (j < N) {\n"
        "                    uint sj = (P.has_sp != 0u) ? min(sp[j], S - 1u) : 0u;\n"
        "                    sh_j[tid] = float4(pos[ulong(j)*3ul], pos[ulong(j)*3ul+1ul], pos[ulong(j)*3ul+2ul], as_type<float>(sj));\n"
        "                } else sh_j[tid] = float4(0.0f);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (valid_i) {\n"
        "                uint cnt = min(64u, N - t0);\n"
        "                uint k_start = (i + 1u > t0) ? (i + 1u - t0) : 0u;\n"
        "                for (uint k = k_start + sub_t; k < cnt; k += 8u) {\n"
        "                    float4 pj = sh_j[k];\n"
        "                    float dx = xi - pj.x, dy = yi - pj.y, dz = zi - pj.z;\n"
        "                    bool in_r = false; float u = 0.0f;\n"
        "                    if (fast_r2) {\n"
        "                        float r2 = fma(dx, dx, fma(dy, dy, dz * dz));\n"
        "                        if (r2 <= rmax2) { in_r = true; u = sqrt(r2) * P.inv_dr; }\n"
        "                    } else {\n"
        "                        float r = xrd_norm3(dx, dy, dz);\n"
        "                        if (r <= P.r_max) { in_r = true; u = (r / P.r_max) * f_nb; }\n"
        "                    }\n"
        "                    if (in_r) {\n"
        "                        uint m; float frac;\n"
        "                        if (!(u < f_nb)) { m = nb - 1u; frac = 1.0f; }\n"
        "                        else if (u <= 0.0f) { m = 0u; frac = 0.0f; }\n"
        "                        else { m = uint(u); frac = u - float(m); }\n"
        "                        uint w1 = min(uint(frac * float(MAT_XRD_WSCALE) + 0.5f), MAT_XRD_WSCALE);\n"
        "                        uint w0 = MAT_XRD_WSCALE - w1;\n"
        "                        uint sj = as_type<uint>(pj.w);\n"
        "                        uint pid = (S == 1u) ? 0u : ((S == 2u) ? (si + sj) : xrd_pair_id(si, sj, S));\n"
        "                        uint base_b = pid * stride;\n"
        "                        if (w0 != 0u) atomic_fetch_add_explicit(&sm_h[base_b + m], w0, memory_order_relaxed);\n"
        "                        if (w1 != 0u) atomic_fetch_add_explicit(&sm_h[base_b + m + 1u], w1, memory_order_relaxed);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    for (uint b = tid; b < hlen; b += MAT_TG) {\n"
        "        uint v = atomic_load_explicit(&sm_h[b], memory_order_relaxed);\n"
        "        if (v != 0u) {\n"
        "            uint old = atomic_fetch_add_explicit(&g_lo[b], v, memory_order_relaxed);\n"
        "            if (old + v < old) atomic_fetch_add_explicit(&g_hi[b], 1u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "// General global-atomic histogram fallback (when n_pairs * (n_bins + 1) > 8192)\n"
        "kernel void k_xrd_hist_global(\n"
        "    device const float *pos [[buffer(0)]],\n"
        "    device const uint *sp [[buffer(1)]],\n"
        "    device atomic_uint *g_lo [[buffer(2)]],\n"
        "    device atomic_uint *g_hi [[buffer(3)]],\n"
        "    constant XrdP &P [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float4 sh_j[64];\n"
        "    uint stride = P.n_bins + 1u, N = P.n_atoms, S = P.n_species, nb = P.n_bins;\n"
        "    float rmax2 = P.r_max * P.r_max;\n"
        "    bool fast_r2 = (rmax2 > 1e-30f && isfinite(rmax2));\n"
        "    float f_nb = float(nb);\n"
        "    uint s0 = tgid, s1 = (P.n_strips - 1u) - tgid;\n"
        "    uint strips[2] = {s0, s1}, n_do = (s0 == s1) ? 1u : 2u;\n"
        "    for (uint sp_i = 0u; sp_i < n_do; sp_i++) {\n"
        "        uint r_base = P.row_lo + strips[sp_i] * 32u;\n"
        "        uint i_loc = tid & 31u, sub_t = tid >> 5u;\n"
        "        uint i = r_base + i_loc;\n"
        "        bool valid_i = (i < P.row_hi && i + 1u < N);\n"
        "        float xi = 0.0f, yi = 0.0f, zi = 0.0f; uint si = 0u;\n"
        "        if (valid_i) {\n"
        "            xi = pos[ulong(i)*3ul]; yi = pos[ulong(i)*3ul+1ul]; zi = pos[ulong(i)*3ul+2ul];\n"
        "            si = (P.has_sp != 0u) ? min(sp[i], S - 1u) : 0u;\n"
        "        }\n"
        "        for (uint t0 = r_base; t0 < N; t0 += 64u) {\n"
        "            if (tid < 64u) {\n"
        "                uint j = t0 + tid;\n"
        "                if (j < N) {\n"
        "                    uint sj = (P.has_sp != 0u) ? min(sp[j], S - 1u) : 0u;\n"
        "                    sh_j[tid] = float4(pos[ulong(j)*3ul], pos[ulong(j)*3ul+1ul], pos[ulong(j)*3ul+2ul], as_type<float>(sj));\n"
        "                } else sh_j[tid] = float4(0.0f);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (valid_i) {\n"
        "                uint cnt = min(64u, N - t0);\n"
        "                uint k_start = (i + 1u > t0) ? (i + 1u - t0) : 0u;\n"
        "                for (uint k = k_start + sub_t; k < cnt; k += 8u) {\n"
        "                    float4 pj = sh_j[k];\n"
        "                    float dx = xi - pj.x, dy = yi - pj.y, dz = zi - pj.z;\n"
        "                    bool in_r = false; float u = 0.0f;\n"
        "                    if (fast_r2) {\n"
        "                        float r2 = fma(dx, dx, fma(dy, dy, dz * dz));\n"
        "                        if (r2 <= rmax2) { in_r = true; u = sqrt(r2) * P.inv_dr; }\n"
        "                    } else {\n"
        "                        float r = xrd_norm3(dx, dy, dz);\n"
        "                        if (r <= P.r_max) { in_r = true; u = (r / P.r_max) * f_nb; }\n"
        "                    }\n"
        "                    if (in_r) {\n"
        "                        uint m; float frac;\n"
        "                        if (!(u < f_nb)) { m = nb - 1u; frac = 1.0f; }\n"
        "                        else if (u <= 0.0f) { m = 0u; frac = 0.0f; }\n"
        "                        else { m = uint(u); frac = u - float(m); }\n"
        "                        uint w1 = min(uint(frac * float(MAT_XRD_WSCALE) + 0.5f), MAT_XRD_WSCALE);\n"
        "                        uint w0 = MAT_XRD_WSCALE - w1;\n"
        "                        uint base_b = (S == 1u) ? 0u : (xrd_pair_id(si, as_type<uint>(pj.w), S) * stride);\n"
        "                        if (w0 != 0u) {\n"
        "                            uint old = atomic_fetch_add_explicit(&g_lo[base_b + m], w0, memory_order_relaxed);\n"
        "                            if (old + w0 < old) atomic_fetch_add_explicit(&g_hi[base_b + m], 1u, memory_order_relaxed);\n"
        "                        }\n"
        "                        if (w1 != 0u) {\n"
        "                            uint old = atomic_fetch_add_explicit(&g_lo[base_b + m + 1u], w1, memory_order_relaxed);\n"
        "                            if (old + w1 < old) atomic_fetch_add_explicit(&g_hi[base_b + m + 1u], 1u, memory_order_relaxed);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "// Exact Fourier sinc transform of 64-bit pair-distance histogram: 1 TG per iq\n"
        "kernel void k_xrd_hist_ft(\n"
        "    device const uint *g_lo [[buffer(0)]],\n"
        "    device const uint *g_hi [[buffer(1)]],\n"
        "    device const uint *sp_cnt [[buffer(2)]],\n"
        "    device const float *ff [[buffer(3)]],\n"
        "    device const float *qv [[buffer(4)]],\n"
        "    device float *out [[buffer(5)]],\n"
        "    device atomic_uint *st [[buffer(6)]],\n"
        "    constant XrdP &P [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_red[MAT_TG];\n"
        "    if ((atomic_load_explicit(st, memory_order_relaxed) & (MAT_ST_NONFIN | MAT_ST_RANGE)) != 0u) return;\n"
        "    uint iq = P.q_lo + tgid;\n"
        "    if (iq >= P.q_hi) return;\n"
        "    float q = qv[iq], qdr = q * P.dr;\n"
        "    float fq[16];\n"
        "    for (uint s = 0u; s < P.n_species; s++) fq[s] = ff[ulong(s) * P.n_q + iq];\n"
        "    uint stride = P.n_bins + 1u;\n"
        "    const float inv_ws = 1.0f / float(MAT_XRD_WSCALE);\n"
        "    const float hi_sc = 4294967296.0f * inv_ws;\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint m = tid; m < stride; m += MAT_TG) {\n"
        "        float sc = (q == 0.0f || m == 0u) ? 1.0f : xrd_sinc(isfinite(qdr) ? (qdr * float(m)) : (q * (float(m) * P.dr)));\n"
        "        float w_sum = 0.0f;\n"
        "        uint pid = 0u;\n"
        "        for (uint a = 0u; a < P.n_species; a++) {\n"
        "            for (uint b = a; b < P.n_species; b++, pid++) {\n"
        "                uint idx = pid * stride + m;\n"
        "                float h = float(g_lo[idx]) * inv_ws + float(g_hi[idx]) * hi_sc;\n"
        "                w_sum = fma(fq[a] * fq[b], h, w_sum);\n"
        "            }\n"
        "        }\n"
        "        acc = df_add_f(acc, w_sum * sc);\n"
        "    }\n"
        "    s_red[tid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = MAT_TG >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) s_red[tid] = df_add(s_red[tid], s_red[tid + off]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float2 self = float2(0.0f);\n"
        "        for (uint s = 0u; s < P.n_species; s++) self = df_add_f(self, float(sp_cnt[s]) * fq[s] * fq[s]);\n"
        "        float2 tot = df_add(self, float2(2.0f * s_red[0].x, 2.0f * s_red[0].y));\n"
        "        float v = tot.x + tot.y;\n"
        "        if (!isfinite(v)) st_or(st, MAT_ST_NONFIN);\n"
        "        out[iq] = v;\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// Per-Device Cached Metal Libraries, Twiddles & Compute Pipeline States
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_CHECK_FIN,
    K_TRANS_C2C,
    K_SUMMARY,
    K_CH_ROW_R2C,
    K_CH_ROW_C2R,
    K_C2C_CONTIG,
    K_CH_COL_EYRE_2D,
    K_CH_COL_EYRE_CONTIG,
    K_C2C_3D_Y,
    K_CH_DEPTH_EYRE_3D,
    K_CH_DIAG,
    K_AC_2D_TB4_P8,
    K_AC_2D_TB2_P16,
    K_AC_STEP_GEN,
    K_AC_DIAG,
    K_HOM_VAL_P1,
    K_HOM_VAL_P2,
    K_HOM_INIT_EPS,
    K_HOM_ROW_R2C,
    K_HOM_ROW_C2R,
    K_HOM_COL_GAMMA_2D,
    K_HOM_GAMMA_PTWISE,
    K_HOM_CG_DOT_P1,
    K_HOM_CG_DOT_P2,
    K_HOM_CG_HOOKE_P1,
    K_HOM_CG_AXPY,
    K_HOM_CG_UPD_P,
    K_HOM_FINAL_P1,
    K_HOM_FINAL_P2,
    K_HOM_EQ_RES,
    K_CP_VAL,
    K_CP_STEP,
    K_EAM_BUILD_SPLINE,
    K_EAM_BIN_COUNT,
    K_EAM_SCAN_P1,
    K_EAM_SCAN_P2,
    K_EAM_SCAN_P3,
    K_EAM_SCATTER_ATOMS,
    K_EAM_PASS1,
    K_EAM_PASS2,
    K_EAM_VIRIAL_RED,
    K_XRD_VAL,
    K_XRD_SP_COUNT,
    K_XRD_DIRECT,
    K_XRD_HIST_SRAM,
    K_XRD_HIST_GLOBAL,
    K_XRD_HIST_FT,
    K_COUNT
};

static NSString *const k_mat_fn_names[K_COUNT] = {
    @"k_zero_u32",          @"k_check_finite",     @"k_trans_c2c",
    @"k_summary",           @"k_ch_row_r2c",       @"k_ch_row_c2r",
    @"k_c2c_contig",        @"k_ch_col_eyre_2d",   @"k_ch_col_eyre_contig",
    @"k_c2c_3d_y",          @"k_ch_depth_eyre_3d", @"k_ch_diag",
    @"k_ac_2d_tb4_p8",      @"k_ac_2d_tb2_p16",    @"k_ac_step_gen",
    @"k_ac_diag",           @"k_hom_val_p1",       @"k_hom_val_p2",
    @"k_hom_init_eps",      @"k_hom_row_r2c",      @"k_hom_row_c2r",
    @"k_hom_col_gamma_2d",  @"k_hom_gamma_ptwise", @"k_hom_cg_dot_p1",
    @"k_hom_cg_dot_p2",     @"k_hom_cg_hooke_p1",  @"k_hom_cg_axpy",
    @"k_hom_cg_upd_p",      @"k_hom_final_p1",     @"k_hom_final_p2",
    @"k_hom_eq_res",        @"k_cp_val",           @"k_cp_step",
    @"k_eam_build_spline",  @"k_eam_bin_count",    @"k_eam_scan_p1",
    @"k_eam_scan_p2",       @"k_eam_scan_p3",      @"k_eam_scatter_atoms",
    @"k_eam_pass1",         @"k_eam_pass2",        @"k_eam_virial_red",
    @"k_xrd_val",           @"k_xrd_sp_count",     @"k_xrd_direct",
    @"k_xrd_hist_sram",     @"k_xrd_hist_global",  @"k_xrd_hist_ft",
};

typedef struct mat_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
    id<MTLBuffer> tw_c2c;
    id<MTLBuffer> tw_half;
    struct mat_gpu_cache *next;
} mat_gpu_cache;

static pthread_mutex_t g_mat_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static mat_gpu_cache *g_mat_cache_head = NULL;

static void clear_mat_cache(mat_gpu_cache *c)
{
    if (c == NULL) return;
    c->dev = nil;
    c->lib = nil;
    c->tw_c2c = nil;
    c->tw_half = nil;
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
}

static mat_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                         size_t msg_sz)
{
    pthread_mutex_lock(&g_mat_cache_lock);
    for (mat_gpu_cache *c = g_mat_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_mat_cache_lock);
            return c;
        }
    }
    mat_gpu_cache *node = (mat_gpu_cache *)calloc(1u, sizeof *node);
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of memory for GPU mat cache");
        pthread_mutex_unlock(&g_mat_cache_lock);
        return NULL;
    }
    node->dev = dev;

    NSMutableString *src = [NSMutableString stringWithCapacity:65536u];
    [src appendString:mat_msl_part1()];
    [src appendString:mat_msl_part2()];
    [src appendString:mat_msl_part3()];
    [src appendString:mat_msl_part4()];
    [src appendString:mat_msl_part5()];

    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_1;
    NSError *err = nil;
    node->lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (node->lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal mat shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        clear_mat_cache(node);
        free(node);
        pthread_mutex_unlock(&g_mat_cache_lock);
        return NULL;
    }
    for (int i = 0; i < K_COUNT; i++) {
        id<MTLFunction> fn = [node->lib newFunctionWithName:k_mat_fn_names[i]];
        if (fn == nil) {
            if (msg != NULL && msg_sz > 0u) {
                snprintf(msg, msg_sz, "Metal function %s missing",
                         k_mat_fn_names[i].UTF8String);
            }
            clear_mat_cache(node);
            free(node);
            pthread_mutex_unlock(&g_mat_cache_lock);
            return NULL;
        }
        node->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (node->pso[i] == nil ||
            node->pso[i].maxTotalThreadsPerThreadgroup < MAT_TG) {
            if (msg != NULL && msg_sz > 0u) {
                snprintf(msg, msg_sz, "Metal PSO %s failed: %s",
                         k_mat_fn_names[i].UTF8String,
                         err ? err.localizedDescription.UTF8String : "tg<256");
            }
            clear_mat_cache(node);
            free(node);
            pthread_mutex_unlock(&g_mat_cache_lock);
            return NULL;
        }
    }
    if (node->pso[K_EAM_PASS2].threadExecutionWidth != 32u) {
        set_msg(msg, msg_sz, "Metal simdgroup width != 32");
        clear_mat_cache(node);
        free(node);
        pthread_mutex_unlock(&g_mat_cache_lock);
        return NULL;
    }

    // Build shared twiddle buffers once per device.
    node->tw_c2c =
        [dev newBufferWithLength:(NSUInteger)MAT_TW_C2C_TOTAL * 8u
                         options:MTLResourceStorageModeShared];
    node->tw_half =
        [dev newBufferWithLength:(NSUInteger)MAT_TW_HALF_TOTAL * 8u
                         options:MTLResourceStorageModeShared];
    if (node->tw_c2c == nil || node->tw_half == nil) {
        set_msg(msg, msg_sz, "failed to allocate FFT twiddle buffers");
        clear_mat_cache(node);
        free(node);
        pthread_mutex_unlock(&g_mat_cache_lock);
        return NULL;
    }
    float *tc = (float *)node->tw_c2c.contents;
    uint32_t off = 0u;
    for (uint32_t m = 4u; m <= 4096u; m <<= 1u) {
        const double ang = -MAT_TWO_PI / (double)m;
        for (uint32_t k = 0u; k < m; k++, off++) {
            tc[2u * off] = (float)cos(ang * (double)k);
            tc[2u * off + 1u] = (float)sin(ang * (double)k);
        }
    }
    float *th = (float *)node->tw_half.contents;
    off = 0u;
    for (uint32_t m = 4u; m <= 2048u; m <<= 1u) {
        const double ang = -MAT_PI / (double)m;
        for (uint32_t k = 0u; k <= (m >> 1u); k++, off++) {
            th[2u * off] = (float)cos(ang * (double)k);
            th[2u * off + 1u] = (float)sin(ang * (double)k);
        }
    }

    node->next = g_mat_cache_head;
    g_mat_cache_head = node;
    pthread_mutex_unlock(&g_mat_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero addCompletedHandler)
// ---------------------------------------------------------------------------

enum {
    MSC_S_STATUS = 0,
    MSC_S_DUMMY = 1,
    MSC_S_0 = 2,
    MSC_S_1 = 3,
    MSC_S_2 = 4,
    MSC_S_3 = 5,
    MSC_S_4 = 6,
    MSC_S_5 = 7,
    MSC_S_6 = 8,
    MSC_S_7 = 9,
    MSC_S_8 = 10,
    MSC_S_9 = 11,
    MSC_S_COUNT = 12,
    MSC_P_0 = 0,
    MSC_P_1 = 1,
    MSC_P_2 = 2,
    MSC_P_3 = 3,
    MSC_P_4 = 4,
    MSC_P_5 = 5,
    MSC_P_6 = 6,
    MSC_P_7 = 7,
    MSC_P_8 = 8,
    MSC_P_9 = 9,
    MSC_P_10 = 10,
    MSC_P_COUNT = 11
};

@interface BmMatScratch : NSObject {
@public
    id<MTLBuffer> _sh[MSC_S_COUNT];
    id<MTLBuffer> _priv[MSC_P_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmMatScratch
@end

static inline int scratch_add(uint64_t *tot, uint64_t add)
{
    if (add < 64ull) add = 64ull;
    if (add > (uint64_t)UINT32_MAX) return 0;
    if (add > MAT_MAX_SCRATCH_TOTAL - *tot) return 0;
    *tot += add;
    return 1;
}

static id<MTLBuffer> ensure_priv(BmMatScratch *sc, id<MTLDevice> dev, int idx,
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

static id<MTLBuffer> ensure_sh(BmMatScratch *sc, id<MTLDevice> dev, int idx,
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

@interface BmMatScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmMatScratch *> *_slots;
}
- (BmMatScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmMatScratch *)sc;
@end

@implementation BmMatScratchPool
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
- (BmMatScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmMatScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmMatScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmMatScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0ull;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmMatScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 16u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle & Adaptive Warm-Clock EMA HETERO Tracker
// ---------------------------------------------------------------------------

typedef struct mat_hetero_tr {
    uint64_t key;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_oh_ns;
    double cpu_alone_ns;
    double gpu_alone_ns;
    double split_wall_ns;
    uint32_t calls;
    uint32_t probe_shift;
    uint32_t next_probe_call;
    int cpu_only;
    int gpu_only;
} mat_hetero_tr;

struct bm_gpu_mat {
    bm_mat_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    mat_gpu_cache *cache;
    BmMatScratch *sync_sc;
    BmMatScratchPool *enc_pool;
    float user_split_frac;
    mat_hetero_tr hetero[MAT_OP_COUNT];
    pthread_mutex_t lock;
};

static uint64_t choose_gpu_items(uint64_t items, double frac, uint64_t step)
{
    if (step == 0ull || items <= step || frac <= 0.0) return 0ull;
    const uint64_t max_g = ((items - 1ull) / step) * step;
    if (max_g < step) return 0ull;
    uint64_t g =
        (uint64_t)floor(frac * (double)items / (double)step + 0.5) * step;
    if (g < step) g = step;
    if (g > max_g) g = max_g;
    return g;
}

static const double k_mat_init_frac[MAT_OP_COUNT] = {
    0.75, // MAT_OP_CH
    0.85, // MAT_OP_AC
    0.85, // MAT_OP_HOMOG
    0.92, // MAT_OP_CP
    0.88, // MAT_OP_EAM
    0.92, // MAT_OP_XRD
};

static inline double hetero_init_frac(uint32_t op)
{
    return op < MAT_OP_COUNT ? k_mat_init_frac[op] : MAT_HETERO_INIT_FRAC;
}

static void hetero_reset_if_key(mat_hetero_tr *tr, uint32_t op, uint64_t key)
{
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = hetero_init_frac(op);
    }
}

static int hetero_want_cal_wait(bm_gpu_mat *ctx, uint32_t op, uint64_t key)
{
    if (ctx->user_split_frac > 0.0f) return 0;
    mat_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, op, key);
    if (tr->calls >= 1u && tr->calls <= 4u) return 1;
    if ((tr->cpu_only || tr->gpu_only) && tr->calls >= tr->next_probe_call) {
        return 1;
    }
    if (tr->calls >= MAT_HETERO_RECAL_CALLS &&
        (tr->calls & (MAT_HETERO_RECAL_CALLS - 1u)) == 0u) {
        return 1;
    }
    return 0;
}

// Returns: 0 = run split, 1 = run CPU-alone, 2 = run GPU-alone
static int hetero_select_path(bm_gpu_mat *ctx, uint32_t op, uint64_t key,
                              double *frac_out)
{
    if (ctx->user_split_frac > 0.0f) {
        *frac_out = (double)ctx->user_split_frac;
        return 0;
    }
    mat_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, op, key);
    if (tr->calls == 3u) {
        *frac_out = 1.0;
        return 2;
    }
    if (tr->calls <= 4u) {
        *frac_out = tr->gpu_frac;
        return 0;
    }
    if (tr->cpu_only) {
        if (tr->calls >= tr->next_probe_call) {
            *frac_out = tr->gpu_frac > MAT_HETERO_MIN_FRAC
                            ? tr->gpu_frac
                            : hetero_init_frac(op);
            return 0;
        }
        *frac_out = 0.0;
        return 1;
    }
    if (tr->gpu_only) {
        if (tr->calls >= tr->next_probe_call) {
            *frac_out = tr->gpu_frac > MAT_HETERO_MIN_FRAC
                            ? tr->gpu_frac
                            : hetero_init_frac(op);
            return 0;
        }
        *frac_out = 1.0;
        return 2;
    }
    if (tr->calls >= MAT_HETERO_RECAL_CALLS / 2u) {
        const uint32_t rem = tr->calls & (MAT_HETERO_RECAL_CALLS - 1u);
        if (rem == 32u) {
            const int want_gpu_probe =
                (((tr->calls / MAT_HETERO_RECAL_CALLS) & 1u) == 0u);
            if (want_gpu_probe && tr->gpu_frac > 0.30) {
                *frac_out = 1.0;
                return 2;
            }
            if (!want_gpu_probe && tr->gpu_frac < 0.70) {
                *frac_out = 0.0;
                return 1;
            }
        }
    }
    *frac_out = tr->gpu_frac;
    return 0;
}

static void hetero_record_cpu_only(bm_gpu_mat *ctx, uint32_t op, uint64_t key,
                                   double work, uint64_t cpu_ns)
{
    if (ctx->user_split_frac > 0.0f) return;
    mat_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, op, key);
    if (tr->calls == 0u) { tr->calls++; return; }
    const double t = (double)(cpu_ns > 0ull ? cpu_ns : 1ull);
    tr->cpu_alone_ns =
        tr->cpu_alone_ns <= 0.0 ? t : (0.5 * tr->cpu_alone_ns + 0.5 * t);
    tr->cpu_rate = work / tr->cpu_alone_ns;
    tr->calls++;
}

static void hetero_record_gpu_only(bm_gpu_mat *ctx, uint32_t op, uint64_t key,
                                   double work, uint64_t wall_ns)
{
    if (ctx->user_split_frac > 0.0f) return;
    mat_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, op, key);
    if (tr->calls == 0u) { tr->calls++; return; }
    const double t = (double)(wall_ns > 0ull ? wall_ns : 1ull);
    tr->gpu_alone_ns =
        tr->gpu_alone_ns <= 0.0 ? t : (0.5 * tr->gpu_alone_ns + 0.5 * t);
    tr->gpu_rate = work / tr->gpu_alone_ns;
    tr->calls++;
}

static void hetero_record_split(bm_gpu_mat *ctx, uint32_t op, uint64_t key,
                                double work, double f_used, uint64_t gpu_ns,
                                uint64_t cpu_ns, uint64_t wall_ns,
                                int has_gpu_ts)
{
    if (ctx->user_split_frac > 0.0f) return;
    mat_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, op, key);
    if (tr->calls == 0u) { tr->calls++; return; }
    const double w_g = work * f_used;
    const double w_c = work * (1.0 - f_used);
    const double c_t = (double)(cpu_ns > 0ull ? cpu_ns : 1ull);
    const double w_t = (double)(wall_ns > 0ull ? wall_ns : 1ull);
    tr->split_wall_ns =
        tr->split_wall_ns <= 0.0 ? w_t : (0.5 * tr->split_wall_ns + 0.5 * w_t);
    if (has_gpu_ts && gpu_ns > 0ull && w_g > 0.0 && w_c > 0.0) {
        const double cr_new = w_c / c_t;
        tr->cpu_rate =
            tr->cpu_rate <= 0.0
                ? cr_new
                : ((cr_new > tr->cpu_rate * MAT_HETERO_SNAP_RATIO ||
                    tr->cpu_rate > cr_new * MAT_HETERO_SNAP_RATIO)
                       ? cr_new
                       : (1.0 - MAT_HETERO_RATE_WEIGHT) * tr->cpu_rate +
                             MAT_HETERO_RATE_WEIGHT * cr_new);
        const double gr_new = w_g / (double)gpu_ns;
        tr->gpu_rate =
            tr->gpu_rate <= 0.0
                ? gr_new
                : ((gr_new > tr->gpu_rate * MAT_HETERO_SNAP_RATIO ||
                    tr->gpu_rate > gr_new * MAT_HETERO_SNAP_RATIO)
                       ? gr_new
                       : (1.0 - MAT_HETERO_RATE_WEIGHT) * tr->gpu_rate +
                             MAT_HETERO_RATE_WEIGHT * gr_new);
        if (w_t > c_t + 5e4 && w_t > (double)gpu_ns) {
            double oh = w_t - (double)gpu_ns;
            if (oh > (double)MAT_HETERO_OH_CAP_NS) {
                oh = (double)MAT_HETERO_OH_CAP_NS;
            }
            tr->gpu_oh_ns =
                tr->gpu_oh_ns <= 0.0 ? oh : (0.5 * tr->gpu_oh_ns + 0.5 * oh);
        }
        if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
            const double num = work / tr->cpu_rate - tr->gpu_oh_ns;
            const double den = work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
            double nf = den > 0.0 ? num / den : hetero_init_frac(op);
            if (nf > MAT_HETERO_MAX_FRAC) nf = MAT_HETERO_MAX_FRAC;
            if (nf >= MAT_HETERO_MIN_FRAC &&
                (tr->calls <= 5u ||
                 fabs(nf - tr->gpu_frac) > MAT_HETERO_HYSTERESIS)) {
                tr->gpu_frac = nf;
            }
            if (tr->calls >= 4u) {
                const int want_cpu =
                    (nf < MAT_HETERO_MIN_FRAC) ||
                    (f_used <= 0.125 && (double)gpu_ns > c_t * 1.20) ||
                    (tr->cpu_alone_ns > 0.0 &&
                     w_t >= tr->cpu_alone_ns * MAT_HETERO_WALL_CREEP &&
                     (tr->gpu_alone_ns <= 0.0 ||
                      tr->cpu_alone_ns <= tr->gpu_alone_ns));
                const int want_gpu =
                    !want_cpu &&
                    ((nf >= MAT_HETERO_MAX_FRAC) ||
                     ((1.0 - f_used) <= 0.125 && c_t > (double)gpu_ns * 1.20) ||
                     (tr->gpu_alone_ns > 0.0 &&
                      w_t >= tr->gpu_alone_ns * 0.98));
                if (want_cpu) {
                    tr->cpu_only = 1;
                    tr->gpu_only = 0;
                    tr->next_probe_call =
                        tr->calls + (MAT_HETERO_RECAL_CALLS << tr->probe_shift);
                    if (tr->probe_shift < MAT_HETERO_PROBE_SHIFT_MAX) {
                        tr->probe_shift++;
                    }
                } else if (want_gpu) {
                    tr->gpu_only = 1;
                    tr->cpu_only = 0;
                    tr->next_probe_call =
                        tr->calls + (MAT_HETERO_RECAL_CALLS << tr->probe_shift);
                    if (tr->probe_shift < MAT_HETERO_PROBE_SHIFT_MAX) {
                        tr->probe_shift++;
                    }
                } else {
                    tr->cpu_only = 0;
                    tr->gpu_only = 0;
                    tr->probe_shift = 0u;
                }
            }
        }
    }
    tr->calls++;
}

bm_status bm_gpu_mat_create(void *device, void *queue, bm_mat_mode mode,
                            bm_gpu_mat **out, char *message,
                            size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_mat_create");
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
        mat_gpu_cache *cache = get_or_build_cache(dev, message, message_size);
        if (cache == NULL) return BM_ERR_METAL;
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmMatScratch *sc = [[BmMatScratch alloc] init];
        BmMatScratchPool *pool = [[BmMatScratchPool alloc] init];
        if (ev == nil || sc == nil || pool == nil) {
            set_msg(message, message_size, "failed to allocate Metal scratch");
            return BM_ERR_METAL;
        }
        sc.doneEvent = [dev newSharedEvent];
        if (sc.doneEvent == nil) {
            set_msg(message, message_size, "failed to allocate scratch event");
            return BM_ERR_METAL;
        }
        bm_gpu_mat *ctx = (bm_gpu_mat *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        ctx->mode = mode;
        ctx->dev = dev;
        ctx->queue = q;
        ctx->event = ev;
        ctx->cache = cache;
        ctx->sync_sc = sc;
        ctx->enc_pool = pool;
        pthread_mutex_init(&ctx->lock, NULL);
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_mat_free(bm_gpu_mat *ctx)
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

bm_status bm_gpu_mat_set_split(bm_gpu_mat *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) memset(ctx->hetero, 0, sizeof ctx->hetero);
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

static bm_status wait_event_spin(bm_gpu_mat *ctx, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + MAT_SPIN_TIMEOUT_NS;
    while (ctx->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_mat *ctx,
                                        id<MTLCommandBuffer> cb, int need_ts,
                                        double *gpu_ns_out)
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

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc, mat_gpu_cache *c,
                         id<MTLBuffer> buf, size_t off, uint32_t n)
{
    if (n == 0u) return;
    uint32_t tgs = div_up_u32(n, MAT_TG);
    if (tgs > MAT_VAL_MAX_TGS) tgs = MAT_VAL_MAX_TGS;
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&n length:sizeof n atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
}

static void enc_check_fin(id<MTLComputeCommandEncoder> enc, mat_gpu_cache *c,
                          id<MTLBuffer> buf, size_t off, id<MTLBuffer> st_buf,
                          uint32_t n)
{
    if (n == 0u) return;
    uint32_t tgs = div_up_u32(n, MAT_TG);
    if (tgs > MAT_VAL_MAX_TGS) tgs = MAT_VAL_MAX_TGS;
    [enc setComputePipelineState:c->pso[K_CHECK_FIN]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBuffer:st_buf offset:0u atIndex:1];
    [enc setBytes:&n length:sizeof n atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
}

static void enc_summary(id<MTLComputeCommandEncoder> enc, mat_gpu_cache *c,
                        id<MTLBuffer> dummy, id<MTLBuffer> a, size_t a_off,
                        id<MTLBuffer> pri, size_t pri_off, id<MTLBuffer> st_buf,
                        id<MTLBuffer> sum_out, size_t sum_off, mat_sum_p sp)
{
    [enc setComputePipelineState:c->pso[K_SUMMARY]];
    [enc setBuffer:(a ? a : dummy) offset:(a ? a_off : 0u) atIndex:0];
    [enc setBuffer:(pri ? pri : dummy) offset:(pri ? pri_off : 0u) atIndex:1];
    [enc setBuffer:st_buf offset:0u atIndex:2];
    [enc setBuffer:sum_out offset:sum_off atIndex:3];
    [enc setBytes:&sp length:sizeof sp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
}

static void enc_trans_c2c(id<MTLComputeCommandEncoder> enc, mat_gpu_cache *c,
                          id<MTLBuffer> src, size_t s_off, id<MTLBuffer> dst,
                          size_t d_off, uint32_t batch, uint32_t h, uint32_t w)
{
    mat_trans_p tp = {batch, h, w, 0u};
    [enc setComputePipelineState:c->pso[K_TRANS_C2C]];
    [enc setBuffer:src offset:s_off atIndex:0];
    [enc setBuffer:dst offset:d_off atIndex:1];
    [enc setBytes:&tp length:sizeof tp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(w, 16u),
                                          div_up_u32(h, 16u), batch)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
}

// ---------------------------------------------------------------------------
// Pillar 1: Semi-Implicit Spectral Cahn-Hilliard (GPU / Encode / HETERO)
// ---------------------------------------------------------------------------

typedef struct ch_sc_b {
    id<MTLBuffer> st_buf, dummy, diag_buf, sum_sh;
    id<MTLBuffer> g_row, c_hat, g_col;
} ch_sc_b;

static int ch_prep_scratch(BmMatScratch *sc, id<MTLDevice> dev,
                           const bm_mat_ch_desc *d, uint32_t b_cnt,
                           ch_sc_b *out)
{
    const uint64_t nxh = (uint64_t)(d->nx >> 1u) + 1u;
    const uint64_t spec_b =
        (uint64_t)b_cnt * d->nz * d->ny * nxh * 8ull;
    const int use_trans = (d->nz == 1u && d->ny >= 1024u);
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, spec_b) || !scratch_add(&tot, spec_b) ||
        (use_trans && !scratch_add(&tot, spec_b))) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, MSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, MSC_S_DUMMY, 64ull);
    out->diag_buf = ensure_sh(sc, dev, MSC_S_0, 64ull);
    out->sum_sh = ensure_sh(sc, dev, MSC_S_1, 64ull);
    out->g_row = ensure_priv(sc, dev, MSC_P_0, spec_b);
    out->c_hat = ensure_priv(sc, dev, MSC_P_1, spec_b);
    out->g_col = use_trans ? ensure_priv(sc, dev, MSC_P_2, spec_b) : out->g_row;
    return out->st_buf && out->dummy && out->diag_buf && out->sum_sh &&
           out->g_row && out->c_hat && out->g_col;
}

static void ch_encode_core(id<MTLComputeCommandEncoder> enc, mat_gpu_cache *c,
                           const ch_sc_b *sb, const bm_mat_ch_desc *d,
                           uint32_t b_start, uint32_t b_cnt, id<MTLBuffer> ci_b,
                           size_t ci_o, id<MTLBuffer> co_b, size_t co_o,
                           int want_diag, id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t nz = d->nz, ny = d->ny, nx = d->nx;
    const uint32_t nxh = (nx >> 1u) + 1u;
    const uint32_t M_x = nx >> 1u;
    const int use_trans = (nz == 1u && ny >= 1024u);
    const uint32_t fp_mode = (d->potential == BM_MAT_CH_SYM_11) ? 2u : 1u;

    uint32_t r_x = 1u, t_x = 32u;
    fft_row_cfg(M_x, &r_x, &t_x);
    uint32_t k_y = 1u, t_y = 32u;
    fft_col_cfg(ny, &k_y, &t_y);
    uint32_t r_y = 1u, tc_y = 32u;
    fft_row_cfg(ny, &r_y, &tc_y);
    uint32_t k_z = 1u, t_z = 32u;
    if (nz > 1u) fft_col_cfg(nz, &k_z, &t_z);

    mat_ch_p p;
    memset(&p, 0, sizeof p);
    p.batch = b_cnt; p.nz = nz; p.ny = ny; p.nx = nx; p.nxh = nxh;
    p.b_start = b_start;
    p.dkx = (float)MAT_TWO_PI / ((float)nx * d->dx);
    p.dky = (float)MAT_TWO_PI / ((float)ny * d->dy);
    p.dkz = nz > 1u ? ((float)MAT_TWO_PI / ((float)nz * d->dz)) : 0.0f;
    p.dtm = d->dt * d->mobility;
    p.kappa = d->kappa; p.well_w = d->well_w; p.s_stab = d->s_stab;
    p.scale = 1.0f / ((float)nz * (float)ny * (float)nx);

    enc_zero_u32(enc, c, sb->st_buf, 0u, 4u);

    const uint32_t tot_rows = b_cnt * nz * ny;
    const uint32_t x_tgs = div_up_u32(tot_rows, r_x);
    const NSUInteger sm_x = (NSUInteger)r_x * M_x * 8u;

    // Step -1: initial c_hat = FFT(c_in) with inline finiteness check.
    p.m = M_x; p.rows_per_tg = r_x;
    p.tw_c2c_off = tw_c2c_off_for(M_x);
    p.tw_half_off = tw_half_off_for(M_x);
    p.mode = 0u; p.check_fin = 1u;
    [enc setComputePipelineState:c->pso[K_CH_ROW_R2C]];
    [enc setBuffer:ci_b offset:ci_o atIndex:0];
    [enc setBuffer:sb->g_row offset:0u atIndex:1];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
    [enc setBuffer:c->tw_half offset:0u atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setThreadgroupMemoryLength:sm_x atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(x_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(r_x * t_x, 1u, 1u)];

    if (nz == 1u) {
        if (use_trans) {
            enc_trans_c2c(enc, c, sb->g_row, 0u, sb->g_col, 0u, b_cnt, ny, nxh);
            p.m = ny; p.rows_per_tg = r_y; p.tw_c2c_off = tw_c2c_off_for(ny);
            p.mode = 0u;
            [enc setComputePipelineState:c->pso[K_CH_COL_EYRE_CONTIG]];
            [enc setBuffer:sb->g_col offset:0u atIndex:0];
            [enc setBuffer:sb->c_hat offset:0u atIndex:1];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
            [enc setBytes:&p length:sizeof p atIndex:3];
            [enc setThreadgroupMemoryLength:(NSUInteger)r_y * ny * 8u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(b_cnt * nxh, r_y),
                                                  1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(r_y * tc_y, 1u, 1u)];
        } else {
            p.m = ny; p.rows_per_tg = k_y; p.tw_c2c_off = tw_c2c_off_for(ny);
            p.mode = 0u;
            [enc setComputePipelineState:c->pso[K_CH_COL_EYRE_2D]];
            [enc setBuffer:sb->g_row offset:0u atIndex:0];
            [enc setBuffer:sb->c_hat offset:0u atIndex:1];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
            [enc setBytes:&p length:sizeof p atIndex:3];
            [enc setThreadgroupMemoryLength:(NSUInteger)k_y * ny * 8u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(nxh, k_y), b_cnt,
                                                  1u)
                threadsPerThreadgroup:MTLSizeMake(k_y * t_y, 1u, 1u)];
        }
    } else {
        p.m = ny; p.rows_per_tg = k_y; p.tw_c2c_off = tw_c2c_off_for(ny);
        p.mode = 0u;
        [enc setComputePipelineState:c->pso[K_C2C_3D_Y]];
        [enc setBuffer:sb->g_row offset:0u atIndex:0];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc setThreadgroupMemoryLength:(NSUInteger)k_y * ny * 8u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(nxh, k_y), b_cnt * nz,
                                              1u)
            threadsPerThreadgroup:MTLSizeMake(k_y * t_y, 1u, 1u)];

        p.m = nz; p.rows_per_tg = k_z; p.tw_c2c_off = tw_c2c_off_for(nz);
        p.mode = 0u;
        [enc setComputePipelineState:c->pso[K_CH_DEPTH_EYRE_3D]];
        [enc setBuffer:sb->g_row offset:0u atIndex:0];
        [enc setBuffer:sb->c_hat offset:0u atIndex:1];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc setThreadgroupMemoryLength:(NSUInteger)k_z * nz * 8u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(ny * nxh, k_z), b_cnt,
                                              1u)
            threadsPerThreadgroup:MTLSizeMake(k_z * t_z, 1u, 1u)];
    }

    // S semi-implicit Eyre spectral steps inside one single command buffer.
    for (uint32_t s = 0u; s < d->n_steps; s++) {
        id<MTLBuffer> src_b = (s == 0u) ? ci_b : co_b;
        size_t src_o = (s == 0u) ? ci_o : co_o;

        // Pass A: f'(c) + R2C rows along X.
        p.m = M_x; p.rows_per_tg = r_x;
        p.tw_c2c_off = tw_c2c_off_for(M_x);
        p.tw_half_off = tw_half_off_for(M_x);
        p.mode = fp_mode; p.check_fin = 1u;
        [enc setComputePipelineState:c->pso[K_CH_ROW_R2C]];
        [enc setBuffer:src_b offset:src_o atIndex:0];
        [enc setBuffer:sb->g_row offset:0u atIndex:1];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
        [enc setBuffer:c->tw_half offset:0u atIndex:3];
        [enc setBuffer:sb->st_buf offset:0u atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc setThreadgroupMemoryLength:sm_x atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(x_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(r_x * t_x, 1u, 1u)];

        // Pass B: Column (and Depth for 3D) forward FFT + Eyre step + inverse FFT.
        if (nz == 1u) {
            if (use_trans) {
                enc_trans_c2c(enc, c, sb->g_row, 0u, sb->g_col, 0u, b_cnt, ny,
                              nxh);
                p.m = ny; p.rows_per_tg = r_y; p.tw_c2c_off = tw_c2c_off_for(ny);
                p.mode = 1u;
                [enc setComputePipelineState:c->pso[K_CH_COL_EYRE_CONTIG]];
                [enc setBuffer:sb->g_col offset:0u atIndex:0];
                [enc setBuffer:sb->c_hat offset:0u atIndex:1];
                [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
                [enc setBytes:&p length:sizeof p atIndex:3];
                [enc setThreadgroupMemoryLength:(NSUInteger)r_y * ny * 8u
                                        atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(
                                              div_up_u32(b_cnt * nxh, r_y), 1u,
                                              1u)
                    threadsPerThreadgroup:MTLSizeMake(r_y * tc_y, 1u, 1u)];
                enc_trans_c2c(enc, c, sb->g_col, 0u, sb->g_row, 0u, b_cnt, nxh,
                              ny);
            } else {
                p.m = ny; p.rows_per_tg = k_y; p.tw_c2c_off = tw_c2c_off_for(ny);
                p.mode = 1u;
                [enc setComputePipelineState:c->pso[K_CH_COL_EYRE_2D]];
                [enc setBuffer:sb->g_row offset:0u atIndex:0];
                [enc setBuffer:sb->c_hat offset:0u atIndex:1];
                [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
                [enc setBytes:&p length:sizeof p atIndex:3];
                [enc setThreadgroupMemoryLength:(NSUInteger)k_y * ny * 8u
                                        atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(nxh, k_y),
                                                      b_cnt, 1u)
                    threadsPerThreadgroup:MTLSizeMake(k_y * t_y, 1u, 1u)];
            }
        } else {
            p.m = ny; p.rows_per_tg = k_y; p.tw_c2c_off = tw_c2c_off_for(ny);
            p.mode = 0u;
            [enc setComputePipelineState:c->pso[K_C2C_3D_Y]];
            [enc setBuffer:sb->g_row offset:0u atIndex:0];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:1];
            [enc setBytes:&p length:sizeof p atIndex:2];
            [enc setThreadgroupMemoryLength:(NSUInteger)k_y * ny * 8u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(nxh, k_y),
                                                  b_cnt * nz, 1u)
                threadsPerThreadgroup:MTLSizeMake(k_y * t_y, 1u, 1u)];

            p.m = nz; p.rows_per_tg = k_z; p.tw_c2c_off = tw_c2c_off_for(nz);
            p.mode = 1u;
            [enc setComputePipelineState:c->pso[K_CH_DEPTH_EYRE_3D]];
            [enc setBuffer:sb->g_row offset:0u atIndex:0];
            [enc setBuffer:sb->c_hat offset:0u atIndex:1];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
            [enc setBytes:&p length:sizeof p atIndex:3];
            [enc setThreadgroupMemoryLength:(NSUInteger)k_z * nz * 8u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(ny * nxh, k_z),
                                                  b_cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(k_z * t_z, 1u, 1u)];

            p.m = ny; p.rows_per_tg = k_y; p.tw_c2c_off = tw_c2c_off_for(ny);
            p.mode = 1u;
            [enc setComputePipelineState:c->pso[K_C2C_3D_Y]];
            [enc setBuffer:sb->g_row offset:0u atIndex:0];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:1];
            [enc setBytes:&p length:sizeof p atIndex:2];
            [enc setThreadgroupMemoryLength:(NSUInteger)k_y * ny * 8u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(nxh, k_y),
                                                  b_cnt * nz, 1u)
                threadsPerThreadgroup:MTLSizeMake(k_y * t_y, 1u, 1u)];
        }

        // Pass C: C2R rows along X -> c_out.
        p.m = M_x; p.rows_per_tg = r_x;
        p.tw_c2c_off = tw_c2c_off_for(M_x);
        p.tw_half_off = tw_half_off_for(M_x);
        p.check_fin = (s + 1u == d->n_steps) ? 1u : 0u;
        [enc setComputePipelineState:c->pso[K_CH_ROW_C2R]];
        [enc setBuffer:sb->g_row offset:0u atIndex:0];
        [enc setBuffer:co_b offset:co_o atIndex:1];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
        [enc setBuffer:c->tw_half offset:0u atIndex:3];
        [enc setBuffer:sb->st_buf offset:0u atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc setThreadgroupMemoryLength:sm_x atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(x_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(r_x * t_x, 1u, 1u)];
    }

    if (want_diag) {
        p.mode = fp_mode;
        p.check_fin = use_trans ? 1u : 0u;
        p.scale = d->dx * d->dy * (nz > 1u ? d->dz : 1.0f);
        [enc setComputePipelineState:c->pso[K_CH_DIAG]];
        [enc setBuffer:co_b
                offset:co_o + (size_t)b_start * nz * ny * nx * 4u
               atIndex:0];
        [enc setBuffer:sb->c_hat offset:0u atIndex:1];
        [enc setBuffer:sb->diag_buf offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
    }
    if (sum_b != nil) {
        const uint32_t tot = b_cnt * nz * ny * nx;
        mat_sum_p sp = {tot, tot, 0u, 0u};
        enc_summary(enc, c, sb->dummy, co_b,
                    co_o + (size_t)b_start * nz * ny * nx * 4u, co_b,
                    co_o + (size_t)b_start * nz * ny * nx * 4u, sb->st_buf,
                    sum_b, sum_o, sp);
    }
}

bm_status bm_gpu_mat_cahn_hilliard_f32_encode(
    bm_gpu_mat *ctx, void *cb_ptr, const bm_mat_ch_desc *desc, void *c_in_buf,
    size_t c_in_off, void *c_out_buf, size_t c_out_off, void *summary_buf,
    size_t summary_off)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_mat_ch_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> ci_b = (__bridge id<MTLBuffer>)c_in_buf;
        id<MTLBuffer> co_b = (__bridge id<MTLBuffer>)c_out_buf;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary_buf;
        const uint64_t bytes =
            (uint64_t)desc->batch * desc->nz * desc->ny * desc->nx * 4ull;
        if (!check_range(ci_b, ctx->dev, c_in_off, bytes) ||
            !check_range(co_b, ctx->dev, c_out_off, bytes)) {
            return BM_ERR_ARG;
        }
        if (sum_b != nil && !check_range(sum_b, ctx->dev, summary_off, 16ull)) {
            return BM_ERR_ARG;
        }
        mat_mtl_range outs[2] = {
            {co_b, c_out_off, bytes},
            {sum_b, summary_off, sum_b != nil ? 16ull : 0ull}};
        mat_mtl_range ins[1] = {{ci_b, c_in_off, bytes}};
        if (check_mtl_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;

        BmMatScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        ch_sc_b sb;
        if (!ch_prep_scratch(sc, ctx->dev, desc, desc->batch, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        ch_encode_core(enc, ctx->cache, &sb, desc, 0u, desc->batch, ci_b,
                       c_in_off, co_b, c_out_off, 0, sum_b, summary_off);
        [enc endEncoding];
        sc.doneSig += 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_mat_cahn_hilliard_f32(bm_gpu_mat *ctx,
                                       const bm_mat_ch_desc *desc,
                                       void *c_in_buf, void *c_out_buf,
                                       const bm_mat_params *params,
                                       bm_mat_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mat_ch_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_mat_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> ci_b = (__bridge id<MTLBuffer>)c_in_buf;
        id<MTLBuffer> co_b = (__bridge id<MTLBuffer>)c_out_buf;
        const uint64_t vox = (uint64_t)desc->nz * desc->ny * desc->nx;
        const uint64_t bytes = (uint64_t)desc->batch * vox * 4ull;
        if (!check_range(ci_b, ctx->dev, 0u, bytes) ||
            !check_range(co_b, ctx->dev, 0u, bytes)) {
            return BM_ERR_ARG;
        }
        mat_mtl_range outs[1] = {{co_b, 0u, bytes}};
        mat_mtl_range ins[1] = {{ci_b, 0u, bytes}};
        if (check_mtl_overlaps(outs, 1u, ins, 1u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(ci_b) || is_private_buf(co_b);
        bm_mat_mode eff = ctx->mode;
        if ((eff == BM_MAT_CPU || eff == BM_MAT_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (eff == BM_MAT_AUTO) {
            // Every step of every batch plane goes into one command buffer, so
            // the GPU's dispatch cost is paid once per call and the work term
            // carries the step count.
            const uint64_t work =
                (uint64_t)desc->batch * vox * (uint64_t)desc->n_steps;
            if (!any_priv && work < MAT_CH_CPU_MAX_WORK) {
                eff = BM_MAT_CPU;
            } else {
                eff = (!any_priv && desc->batch >= 2u) ? BM_MAT_HETERO
                                                       : BM_MAT_GPU;
            }
        }
        if (eff == BM_MAT_HETERO && desc->batch < 2u) eff = BM_MAT_GPU;
        if (eff == BM_MAT_CPU) {
            return bm_cpu_mat_cahn_hilliard_f32(
                desc, (const float *)ci_b.contents, (float *)co_b.contents,
                params, info);
        }

        const uint64_t hkey =
            mix_key(desc->batch, (uint64_t)desc->nz << 32 | desc->ny, desc->nx,
                    desc->n_steps);
        const double work = (double)desc->batch * (double)vox * desc->n_steps;
        const uint32_t nt = resolve_threads(params, (uint64_t)work);

        if (eff == BM_MAT_HETERO) {
            pthread_mutex_lock(&ctx->lock);
            double frac = 0.0;
            const int path = hetero_select_path(ctx, MAT_OP_CH, hkey, &frac);
            const int want_ts =
                (info != NULL) || hetero_want_cal_wait(ctx, MAT_OP_CH, hkey);
            if (path == 1) {
                pthread_mutex_unlock(&ctx->lock);
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_mat_cahn_hilliard_f32(
                    desc, (const float *)ci_b.contents, (float *)co_b.contents,
                    params, info);
                uint64_t cns = bm_cpu_now_ns() - t0;
                pthread_mutex_lock(&ctx->lock);
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, MAT_OP_CH, hkey, work, cns);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint32_t g_cnt =
                (path == 2) ? desc->batch
                            : (uint32_t)choose_gpu_items(desc->batch, frac, 1u);
            if (g_cnt == 0u || g_cnt >= desc->batch) {
                // Fall through to pure GPU under lock.
                ch_sc_b sb;
                if (!ch_prep_scratch(ctx->sync_sc, ctx->dev, desc, desc->batch,
                                     &sb)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb ? [cb computeCommandEncoder] : nil;
                if (enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                ch_encode_core(enc, ctx->cache, &sb, desc, 0u, desc->batch,
                               ci_b, 0u, co_b, 0u, info != NULL,
                               info != NULL ? sb.sum_sh : nil, 0u);
                [enc endEncoding];
                uint64_t t0 = bm_cpu_now_ns();
                double gns = 0.0;
                st = commit_and_wait_locked(ctx, cb, want_ts, &gns);
                uint64_t wns = bm_cpu_now_ns() - t0;
                uint32_t fl = *(const uint32_t *)sb.st_buf.contents;
                float d0 = ((const float *)sb.diag_buf.contents)[0];
                float d1 = ((const float *)sb.diag_buf.contents)[1];
                float s0 = ((const float *)sb.sum_sh.contents)[0];
                float s1 = ((const float *)sb.sum_sh.contents)[1];
                if (st == BM_OK) st = flags_status(fl);
                if (st == BM_OK) {
                    hetero_record_gpu_only(ctx, MAT_OP_CH, hkey, work, wns);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (st == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = desc->batch;
                    info->gpu_ns = gns;
                    info->output_rms = s0;
                    info->output_peak = s1;
                    info->mean_conc = d0;
                    info->free_energy = d1;
                }
                return st;
            }
            // Concurrent split: [0, g_cnt) on GPU, [g_cnt, batch) on CPU.
            ch_sc_b sb;
            if (!ch_prep_scratch(ctx->sync_sc, ctx->dev, desc, g_cnt, &sb)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            ch_encode_core(enc, ctx->cache, &sb, desc, 0u, g_cnt, ci_b, 0u,
                           co_b, 0u, info != NULL, nil, 0u);
            [enc endEncoding];
            const uint64_t tw0 = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!want_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];
            const uint64_t tc0 = bm_cpu_now_ns();
            double cmc = 0.0, cfe = 0.0;
            bm_status cst = bm_mat_cpu_ch_range(
                desc, (const float *)ci_b.contents, (float *)co_b.contents,
                g_cnt, desc->batch, nt, info ? &cmc : NULL, info ? &cfe : NULL);
            const uint64_t cns = bm_cpu_now_ns() - tc0;
            double gns = 0.0;
            bm_status gst = BM_OK;
            if (want_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gst = BM_ERR_GPU;
                } else {
                    CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    gns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst != BM_OK) [cb waitUntilCompleted];
                else if (cb.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
            }
            const uint64_t wns = bm_cpu_now_ns() - tw0;
            uint32_t fl = *(const uint32_t *)sb.st_buf.contents;
            float gmc = ((const float *)sb.diag_buf.contents)[0];
            float gfe = ((const float *)sb.diag_buf.contents)[1];
            if (gst == BM_OK) gst = flags_status(fl);
            st = merge_err(gst, cst);
            if (st == BM_OK) {
                hetero_record_split(ctx, MAT_OP_CH, hkey, work,
                                    (double)g_cnt / (double)desc->batch,
                                    (uint64_t)gns, cns, wns, want_ts);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = g_cnt;
                info->cpu_items = desc->batch - g_cnt;
                info->gpu_ns = gns;
                host_vec_stats((const float *)co_b.contents,
                               (size_t)desc->batch * vox, &info->output_rms,
                               &info->output_peak);
                info->mean_conc =
                    ((double)g_cnt * gmc + (double)(desc->batch - g_cnt) * cmc) /
                    (double)desc->batch;
                info->free_energy =
                    ((double)g_cnt * gfe + (double)(desc->batch - g_cnt) * cfe) /
                    (double)desc->batch;
            }
            return st;
        }

        // Pure GPU path.
        pthread_mutex_lock(&ctx->lock);
        ch_sc_b sb;
        if (!ch_prep_scratch(ctx->sync_sc, ctx->dev, desc, desc->batch, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        ch_encode_core(enc, ctx->cache, &sb, desc, 0u, desc->batch, ci_b, 0u,
                       co_b, 0u, info != NULL, info != NULL ? sb.sum_sh : nil,
                       0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        uint32_t fl = *(const uint32_t *)sb.st_buf.contents;
        float d0 = ((const float *)sb.diag_buf.contents)[0];
        float d1 = ((const float *)sb.diag_buf.contents)[1];
        float s0 = ((const float *)sb.sum_sh.contents)[0];
        float s1 = ((const float *)sb.sum_sh.contents)[1];
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK) st = flags_status(fl);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = desc->batch;
            info->gpu_ns = gns;
            info->output_rms = s0;
            info->output_peak = s1;
            info->mean_conc = d0;
            info->free_energy = d1;
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// Pillar 2: Multi-Order-Parameter Allen-Cahn Grain Growth (GPU / Encode)
// ---------------------------------------------------------------------------

typedef struct ac_sc_b {
    id<MTLBuffer> st_buf, dummy, diag_buf, sum_sh, ping;
} ac_sc_b;

static int ac_prep_scratch(BmMatScratch *sc, id<MTLDevice> dev,
                           const bm_mat_ac_desc *d, ac_sc_b *out)
{
    const uint64_t bytes =
        (uint64_t)d->n_orders * d->nz * d->ny * d->nx * 4ull;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        (d->n_steps > 1u && !scratch_add(&tot, bytes))) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, MSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, MSC_S_DUMMY, 64ull);
    out->diag_buf = ensure_sh(sc, dev, MSC_S_0, 64ull);
    out->sum_sh = ensure_sh(sc, dev, MSC_S_1, 64ull);
    out->ping = d->n_steps > 1u ? ensure_priv(sc, dev, MSC_P_0, bytes) : out->dummy;
    return out->st_buf && out->dummy && out->diag_buf && out->sum_sh &&
           out->ping;
}

static uint32_t ac_count_dispatches(const bm_mat_ac_desc *d)
{
    uint32_t rem = d->n_steps, cnt = 0u;
    while (rem > 0u) {
        if (d->nz == 1u && d->n_orders <= 8u && rem >= 4u && d->nx >= 16u &&
            d->ny >= 16u) {
            rem -= 4u;
        } else if (d->nz == 1u && d->n_orders <= 16u && rem >= 2u &&
                   d->nx >= 12u && d->ny >= 12u) {
            rem -= 2u;
        } else {
            rem -= 1u;
        }
        cnt++;
    }
    return cnt;
}

static void ac_encode_core(id<MTLComputeCommandEncoder> enc, mat_gpu_cache *c,
                           const ac_sc_b *sb, const bm_mat_ac_desc *d,
                           id<MTLBuffer> ei_b, size_t ei_o, id<MTLBuffer> eo_b,
                           size_t eo_o, int want_diag, id<MTLBuffer> sum_b,
                           size_t sum_o)
{
    const uint32_t tot = d->n_orders * d->nz * d->ny * d->nx;
    enc_zero_u32(enc, c, sb->st_buf, 0u, 4u);
    enc_check_fin(enc, c, ei_b, ei_o, sb->st_buf, tot);

    mat_ac_p a;
    memset(&a, 0, sizeof a);
    a.nz = d->nz; a.ny = d->ny; a.nx = d->nx; a.P = d->n_orders;
    a.dt_l = d->dt * d->mobility;
    a.kappa = d->kappa; a.alpha = d->alpha;
    a.beta_m2g = d->beta - 2.0f * d->gamma;
    a.two_gamma = 2.0f * d->gamma;
    a.inv_dx2 = 1.0f / (d->dx * d->dx);
    a.inv_dy2 = 1.0f / (d->dy * d->dy);
    a.inv_dz2 = d->nz > 1u ? (1.0f / (d->dz * d->dz)) : 0.0f;

    const uint32_t ndisp = ac_count_dispatches(d);
    uint32_t rem = d->n_steps;
    for (uint32_t di = 0u; di < ndisp; di++) {
        const uint32_t left_d = ndisp - di;
        id<MTLBuffer> src_b =
            (di == 0u) ? ei_b : ((left_d & 1u) ? sb->ping : eo_b);
        size_t src_o = (di == 0u) ? ei_o : ((left_d & 1u) ? 0u : eo_o);
        id<MTLBuffer> dst_b = (left_d & 1u) ? eo_b : sb->ping;
        size_t dst_o = (left_d & 1u) ? eo_o : 0u;

        if (d->nz == 1u && d->n_orders <= 8u && rem >= 4u && d->nx >= 16u &&
            d->ny >= 16u) {
            a.steps_blk = 4u;
            [enc setComputePipelineState:c->pso[K_AC_2D_TB4_P8]];
            [enc setBuffer:src_b offset:src_o atIndex:0];
            [enc setBuffer:dst_b offset:dst_o atIndex:1];
            [enc setBuffer:sb->st_buf offset:0u atIndex:2];
            [enc setBytes:&a length:sizeof a atIndex:3];
            [enc setThreadgroupMemoryLength:(NSUInteger)d->n_orders * 576u * 4u
                                    atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(d->nx, 16u),
                                                  div_up_u32(d->ny, 16u), 1u)
                threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
            rem -= 4u;
        } else if (d->nz == 1u && d->n_orders <= 16u && rem >= 2u &&
                   d->nx >= 12u && d->ny >= 12u) {
            a.steps_blk = 2u;
            [enc setComputePipelineState:c->pso[K_AC_2D_TB2_P16]];
            [enc setBuffer:src_b offset:src_o atIndex:0];
            [enc setBuffer:dst_b offset:dst_o atIndex:1];
            [enc setBuffer:sb->st_buf offset:0u atIndex:2];
            [enc setBytes:&a length:sizeof a atIndex:3];
            [enc setThreadgroupMemoryLength:(NSUInteger)d->n_orders * 256u * 4u
                                    atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(d->nx, 12u),
                                                  div_up_u32(d->ny, 12u), 1u)
                threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
            rem -= 2u;
        } else {
            a.steps_blk = 1u;
            [enc setComputePipelineState:c->pso[K_AC_STEP_GEN]];
            [enc setBuffer:src_b offset:src_o atIndex:0];
            [enc setBuffer:dst_b offset:dst_o atIndex:1];
            [enc setBuffer:sb->st_buf offset:0u atIndex:2];
            [enc setBytes:&a length:sizeof a atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(d->nx, 16u),
                                                  div_up_u32(d->ny, 16u), d->nz)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            rem -= 1u;
        }
    }

    if (want_diag) {
        [enc setComputePipelineState:c->pso[K_AC_DIAG]];
        [enc setBuffer:eo_b offset:eo_o atIndex:0];
        [enc setBuffer:sb->diag_buf offset:0u atIndex:1];
        [enc setBytes:&a length:sizeof a atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
    }
    if (sum_b != nil) {
        mat_sum_p sp = {tot, tot, 0u, 0u};
        enc_summary(enc, c, sb->dummy, eo_b, eo_o, eo_b, eo_o, sb->st_buf,
                    sum_b, sum_o, sp);
    }
}

bm_status bm_gpu_mat_allen_cahn_f32_encode(
    bm_gpu_mat *ctx, void *cb_ptr, const bm_mat_ac_desc *desc, void *eta_in_buf,
    size_t eta_in_off, void *eta_out_buf, size_t eta_out_off, void *summary_buf,
    size_t summary_off)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_mat_ac_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> ei_b = (__bridge id<MTLBuffer>)eta_in_buf;
        id<MTLBuffer> eo_b = (__bridge id<MTLBuffer>)eta_out_buf;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary_buf;
        const uint64_t bytes =
            (uint64_t)desc->n_orders * desc->nz * desc->ny * desc->nx * 4ull;
        if (!check_range(ei_b, ctx->dev, eta_in_off, bytes) ||
            !check_range(eo_b, ctx->dev, eta_out_off, bytes)) {
            return BM_ERR_ARG;
        }
        if (sum_b != nil && !check_range(sum_b, ctx->dev, summary_off, 16ull)) {
            return BM_ERR_ARG;
        }
        mat_mtl_range outs[2] = {
            {eo_b, eta_out_off, bytes},
            {sum_b, summary_off, sum_b != nil ? 16ull : 0ull}};
        mat_mtl_range ins[1] = {{ei_b, eta_in_off, bytes}};
        if (check_mtl_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;

        BmMatScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        ac_sc_b sb;
        if (!ac_prep_scratch(sc, ctx->dev, desc, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        ac_encode_core(enc, ctx->cache, &sb, desc, ei_b, eta_in_off, eo_b,
                       eta_out_off, 0, sum_b, summary_off);
        [enc endEncoding];
        sc.doneSig += 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_mat_allen_cahn_f32(bm_gpu_mat *ctx, const bm_mat_ac_desc *desc,
                                    void *eta_in_buf, void *eta_out_buf,
                                    const bm_mat_params *params,
                                    bm_mat_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mat_ac_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_mat_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> ei_b = (__bridge id<MTLBuffer>)eta_in_buf;
        id<MTLBuffer> eo_b = (__bridge id<MTLBuffer>)eta_out_buf;
        const uint64_t bytes =
            (uint64_t)desc->n_orders * desc->nz * desc->ny * desc->nx * 4ull;
        if (!check_range(ei_b, ctx->dev, 0u, bytes) ||
            !check_range(eo_b, ctx->dev, 0u, bytes)) {
            return BM_ERR_ARG;
        }
        mat_mtl_range outs[1] = {{eo_b, 0u, bytes}};
        mat_mtl_range ins[1] = {{ei_b, 0u, bytes}};
        if (check_mtl_overlaps(outs, 1u, ins, 1u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(ei_b) || is_private_buf(eo_b);
        bm_mat_mode eff = ctx->mode;
        if ((eff == BM_MAT_CPU || eff == BM_MAT_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        // No batch field: the grid itself times the order count, and the step
        // count is the per-call work.
        const uint64_t pts =
            (uint64_t)desc->n_orders * desc->nz * desc->ny * desc->nx;
        if (eff == BM_MAT_AUTO) {
            eff = (!any_priv &&
                   pts * (uint64_t)desc->n_steps < MAT_AC_CPU_MAX_WORK)
                      ? BM_MAT_CPU
                      : BM_MAT_GPU;
        }
        if (eff == BM_MAT_HETERO) eff = BM_MAT_GPU;
        if (eff == BM_MAT_CPU) {
            return bm_cpu_mat_allen_cahn_f32(
                desc, (const float *)ei_b.contents, (float *)eo_b.contents,
                params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        ac_sc_b sb;
        if (!ac_prep_scratch(ctx->sync_sc, ctx->dev, desc, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        ac_encode_core(enc, ctx->cache, &sb, desc, ei_b, 0u, eo_b, 0u,
                       info != NULL, info != NULL ? sb.sum_sh : nil, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        uint32_t fl = *(const uint32_t *)sb.st_buf.contents;
        float d0 = ((const float *)sb.diag_buf.contents)[0];
        float d1 = ((const float *)sb.diag_buf.contents)[1];
        float s0 = ((const float *)sb.sum_sh.contents)[0];
        float s1 = ((const float *)sb.sum_sh.contents)[1];
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK) st = flags_status(fl);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint64_t)desc->nz * desc->ny * desc->nx;
            info->gpu_ns = gns;
            info->output_rms = s0;
            info->output_peak = s1;
            info->mean_order = d0;
            info->grain_area_frac = d1;
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// Pillar 3: Single-CB FFT Lippmann-Schwinger Homogenization (GPU / Encode)
// ---------------------------------------------------------------------------

typedef struct hom_sc_b {
    id<MTLBuffer> st_buf, dummy, hs_buf, sum_sh, ms_sh;
    id<MTLBuffer> c_row, c_col, s_buf, z_buf, p_buf, q_buf, tg_tmp;
} hom_sc_b;

static int hom_prep_scratch(BmMatScratch *sc, id<MTLDevice> dev,
                            const bm_mat_homog_desc *d, hom_sc_b *out)
{
    const uint32_t nc = d->nz > 1u ? 6u : 3u;
    const uint64_t vox = (uint64_t)d->nz * d->ny * d->nx;
    const uint64_t nxh = (uint64_t)(d->nx >> 1u) + 1u;
    const uint64_t spec_b = (uint64_t)nc * d->nz * d->ny * nxh * 8ull;
    const uint64_t field_b = (uint64_t)nc * vox * 4ull;
    const int use_trans = (d->nz == 1u && d->ny >= 512u);
    const int is_cg = (d->solver == BM_MAT_HOMOG_CG);
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, 128ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, 64ull) || !scratch_add(&tot, spec_b) ||
        (use_trans && !scratch_add(&tot, spec_b)) ||
        !scratch_add(&tot, field_b) || !scratch_add(&tot, 32768ull)) {
        return 0;
    }
    if (is_cg) {
        if (!scratch_add(&tot, field_b) || !scratch_add(&tot, field_b) ||
            !scratch_add(&tot, field_b)) {
            return 0;
        }
    }
    out->st_buf = ensure_sh(sc, dev, MSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, MSC_S_DUMMY, 64ull);
    out->hs_buf = ensure_sh(sc, dev, MSC_S_0, 128ull);
    out->sum_sh = ensure_sh(sc, dev, MSC_S_1, 64ull);
    out->ms_sh = ensure_sh(sc, dev, MSC_S_2, 64ull);
    out->c_row = ensure_priv(sc, dev, MSC_P_0, spec_b);
    out->c_col = use_trans ? ensure_priv(sc, dev, MSC_P_1, spec_b) : out->c_row;
    out->s_buf = ensure_priv(sc, dev, MSC_P_2, field_b);
    out->tg_tmp = ensure_priv(sc, dev, MSC_P_3, 32768ull);
    out->z_buf = is_cg ? ensure_priv(sc, dev, MSC_P_4, field_b) : out->dummy;
    out->p_buf = is_cg ? ensure_priv(sc, dev, MSC_P_5, field_b) : out->dummy;
    out->q_buf = is_cg ? ensure_priv(sc, dev, MSC_P_6, field_b) : out->dummy;
    return out->st_buf && out->dummy && out->hs_buf && out->sum_sh &&
           out->ms_sh && out->c_row && out->c_col && out->s_buf &&
           out->tg_tmp && out->z_buf && out->p_buf && out->q_buf;
}

static void hom_enc_neg_gamma(id<MTLComputeCommandEncoder> enc,
                              mat_gpu_cache *c, const hom_sc_b *sb,
                              const bm_mat_homog_desc *d, mat_hom_p *p,
                              id<MTLBuffer> in_b, size_t in_o,
                              id<MTLBuffer> lam_b, size_t lam_o,
                              id<MTLBuffer> mu_b, size_t mu_o,
                              id<MTLBuffer> out_b, size_t out_o,
                              uint32_t r2c_mode, id<MTLBuffer> s_out_b,
                              int set_dc)
{
    const uint32_t nz = d->nz, ny = d->ny, nx = d->nx;
    const uint32_t nxh = (nx >> 1u) + 1u, M_x = nx >> 1u;
    const uint32_t nc = nz > 1u ? 6u : 3u;
    const int use_trans = (nz == 1u && ny >= 512u);

    uint32_t r_x = 1u, t_x = 32u;
    fft_row_cfg(M_x, &r_x, &t_x);
    p->m = M_x; p->rows_per_tg = r_x;
    p->tw_c2c_off = tw_c2c_off_for(M_x);
    p->tw_half_off = tw_half_off_for(M_x);
    p->mode = r2c_mode;
    [enc setComputePipelineState:c->pso[K_HOM_ROW_R2C]];
    [enc setBuffer:in_b offset:in_o atIndex:0];
    [enc setBuffer:lam_b offset:lam_o atIndex:1];
    [enc setBuffer:mu_b offset:mu_o atIndex:2];
    [enc setBuffer:sb->hs_buf offset:0u atIndex:3];
    [enc setBuffer:sb->c_row offset:0u atIndex:4];
    [enc setBuffer:s_out_b offset:0u atIndex:5];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:6];
    [enc setBuffer:c->tw_half offset:0u atIndex:7];
    [enc setBytes:p length:sizeof *p atIndex:8];
    [enc setThreadgroupMemoryLength:(NSUInteger)r_x * M_x * 8u atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(nz * ny, r_x), nc, 1u)
        threadsPerThreadgroup:MTLSizeMake(r_x * t_x, 1u, 1u)];

    if (nz == 1u && ny <= 1024u) {
        if (use_trans) {
            enc_trans_c2c(enc, c, sb->c_row, 0u, sb->c_col, 0u, 3u, ny, nxh);
        }
        uint32_t ty = ny <= 256u ? 32u : (ny == 512u ? 64u : 128u);
        p->m = ny; p->tw_c2c_off = tw_c2c_off_for(ny);
        p->mode = (set_dc ? 1u : 0u) | (use_trans ? 2u : 0u);
        [enc setComputePipelineState:c->pso[K_HOM_COL_GAMMA_2D]];
        [enc setBuffer:(use_trans ? sb->c_col : sb->c_row) offset:0u atIndex:0];
        [enc setBuffer:sb->hs_buf offset:0u atIndex:1];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
        [enc setBytes:p length:sizeof *p atIndex:3];
        [enc setThreadgroupMemoryLength:(NSUInteger)3u * ny * 8u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(nxh, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];
        if (use_trans) {
            enc_trans_c2c(enc, c, sb->c_col, 0u, sb->c_row, 0u, 3u, nxh, ny);
        }
    } else if (nz == 1u) {
        // ny >= 2048: transpose -> contig C2C fwd -> pointwise -Gamma0 -> contig C2C inv -> transpose
        enc_trans_c2c(enc, c, sb->c_row, 0u, sb->c_col, 0u, 3u, ny, nxh);
        uint32_t ry = 1u, ty = 256u;
        fft_row_cfg(ny, &ry, &ty);
        mat_ch_p cp;
        memset(&cp, 0, sizeof cp);
        cp.batch = 3u * nxh; cp.m = ny; cp.rows_per_tg = ry;
        cp.tw_c2c_off = tw_c2c_off_for(ny); cp.mode = 0u;
        [enc setComputePipelineState:c->pso[K_C2C_CONTIG]];
        [enc setBuffer:sb->c_col offset:0u atIndex:0];
        [enc setBuffer:sb->c_col offset:0u atIndex:1];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc setThreadgroupMemoryLength:(NSUInteger)ry * ny * 8u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(3u * nxh, ry), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(ry * ty, 1u, 1u)];

        p->mode = (set_dc ? 1u : 0u) | 2u;
        [enc setComputePipelineState:c->pso[K_HOM_GAMMA_PTWISE]];
        [enc setBuffer:sb->c_col offset:0u atIndex:0];
        [enc setBuffer:sb->hs_buf offset:0u atIndex:1];
        [enc setBytes:p length:sizeof *p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(ny * nxh, MAT_TG), 1u,
                                              1u)
            threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

        cp.mode = 1u;
        [enc setComputePipelineState:c->pso[K_C2C_CONTIG]];
        [enc setBuffer:sb->c_col offset:0u atIndex:0];
        [enc setBuffer:sb->c_col offset:0u atIndex:1];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc setThreadgroupMemoryLength:(NSUInteger)ry * ny * 8u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(3u * nxh, ry), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(ry * ty, 1u, 1u)];
        enc_trans_c2c(enc, c, sb->c_col, 0u, sb->c_row, 0u, 3u, nxh, ny);
    } else {
        // 3D: Y fwd -> Z fwd -> pointwise -Gamma0 -> Z inv -> Y inv
        uint32_t ky = 1u, ty = 32u, kz = 1u, tz = 32u;
        fft_col_cfg(ny, &ky, &ty);
        fft_col_cfg(nz, &kz, &tz);
        mat_ch_p cp;
        memset(&cp, 0, sizeof cp);
        cp.batch = 6u; cp.nz = nz; cp.ny = ny; cp.nx = nx; cp.nxh = nxh;
        // Y forward
        cp.m = ny; cp.rows_per_tg = ky; cp.tw_c2c_off = tw_c2c_off_for(ny);
        cp.mode = 0u;
        [enc setComputePipelineState:c->pso[K_C2C_3D_Y]];
        [enc setBuffer:sb->c_row offset:0u atIndex:0];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:1];
        [enc setBytes:&cp length:sizeof cp atIndex:2];
        [enc setThreadgroupMemoryLength:(NSUInteger)ky * ny * 8u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(nxh, ky), 6u * nz, 1u)
            threadsPerThreadgroup:MTLSizeMake(ky * ty, 1u, 1u)];
        // Z forward (reuse k_ch_depth_eyre_3d mode=0 into c_row? Use c_row->c_col? No: k_c2c_3d_y works on any [B, H, W]!)
        // Notice: Z-axis of [6, nz, ny*nxh] is literally Y-axis of [6, nz, ny*nxh]!
        cp.nz = 1u; cp.ny = nz; cp.nxh = ny * nxh;
        cp.m = nz; cp.rows_per_tg = kz; cp.tw_c2c_off = tw_c2c_off_for(nz);
        cp.mode = 0u;
        [enc setComputePipelineState:c->pso[K_C2C_3D_Y]];
        [enc setBuffer:sb->c_row offset:0u atIndex:0];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:1];
        [enc setBytes:&cp length:sizeof cp atIndex:2];
        [enc setThreadgroupMemoryLength:(NSUInteger)kz * nz * 8u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(ny * nxh, kz), 6u, 1u)
            threadsPerThreadgroup:MTLSizeMake(kz * tz, 1u, 1u)];
        // Pointwise -Gamma0
        p->mode = set_dc ? 1u : 0u;
        [enc setComputePipelineState:c->pso[K_HOM_GAMMA_PTWISE]];
        [enc setBuffer:sb->c_row offset:0u atIndex:0];
        [enc setBuffer:sb->hs_buf offset:0u atIndex:1];
        [enc setBytes:p length:sizeof *p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(nz * ny * nxh, MAT_TG),
                                              1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
        // Z inverse
        cp.mode = 1u;
        [enc setComputePipelineState:c->pso[K_C2C_3D_Y]];
        [enc setBuffer:sb->c_row offset:0u atIndex:0];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:1];
        [enc setBytes:&cp length:sizeof cp atIndex:2];
        [enc setThreadgroupMemoryLength:(NSUInteger)kz * nz * 8u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(ny * nxh, kz), 6u, 1u)
            threadsPerThreadgroup:MTLSizeMake(kz * tz, 1u, 1u)];
        // Y inverse
        cp.nz = nz; cp.ny = ny; cp.nxh = nxh;
        cp.m = ny; cp.rows_per_tg = ky; cp.tw_c2c_off = tw_c2c_off_for(ny);
        cp.mode = 1u;
        [enc setComputePipelineState:c->pso[K_C2C_3D_Y]];
        [enc setBuffer:sb->c_row offset:0u atIndex:0];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:1];
        [enc setBytes:&cp length:sizeof cp atIndex:2];
        [enc setThreadgroupMemoryLength:(NSUInteger)ky * ny * 8u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(nxh, ky), 6u * nz, 1u)
            threadsPerThreadgroup:MTLSizeMake(ky * ty, 1u, 1u)];
    }

    p->m = M_x; p->rows_per_tg = r_x;
    p->tw_c2c_off = tw_c2c_off_for(M_x);
    p->tw_half_off = tw_half_off_for(M_x);
    [enc setComputePipelineState:c->pso[K_HOM_ROW_C2R]];
    [enc setBuffer:sb->c_row offset:0u atIndex:0];
    [enc setBuffer:out_b offset:out_o atIndex:1];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
    [enc setBuffer:c->tw_half offset:0u atIndex:3];
    [enc setBytes:p length:sizeof *p atIndex:4];
    [enc setThreadgroupMemoryLength:(NSUInteger)r_x * M_x * 8u atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(nz * ny, r_x), nc, 1u)
        threadsPerThreadgroup:MTLSizeMake(r_x * t_x, 1u, 1u)];
}

static void hom_encode_core(id<MTLComputeCommandEncoder> enc, mat_gpu_cache *c,
                            const hom_sc_b *sb, const bm_mat_homog_desc *d,
                            id<MTLBuffer> lam_b, size_t lam_o,
                            id<MTLBuffer> mu_b, size_t mu_o,
                            id<MTLBuffer> eps_b, size_t eps_o,
                            id<MTLBuffer> sig_b, size_t sig_o,
                            id<MTLBuffer> ms_b, size_t ms_o, int want_eq,
                            id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t nz = d->nz, ny = d->ny, nx = d->nx;
    const uint32_t nxh = (nx >> 1u) + 1u, nc = nz > 1u ? 6u : 3u;
    const uint32_t vox = nz * ny * nx;
    const uint32_t red_tgs =
        div_up_u32(vox, MAT_TG) > 256u ? 256u : div_up_u32(vox, MAT_TG);

    mat_hom_p p;
    memset(&p, 0, sizeof p);
    p.nz = nz; p.ny = ny; p.nx = nx; p.nxh = nxh; p.nc = nc;
    p.num_tgs = red_tgs;
    p.dkx = (float)MAT_TWO_PI / ((float)nx * d->dx);
    p.dky = (float)MAT_TWO_PI / ((float)ny * d->dy);
    p.dkz = nz > 1u ? ((float)MAT_TWO_PI / ((float)nz * d->dz)) : 0.0f;
    p.scale = 1.0f / (float)vox;
    p.lam0_user = d->lambda0; p.mu0_user = d->mu0;
    memcpy(p.macro_e, d->macro_strain, sizeof p.macro_e);

    enc_zero_u32(enc, c, sb->st_buf, 0u, 4u);

    // 1. Validate (lambda, mu) & compute (lam0, mu0, alpha0, inv_mu0) on GPU.
    [enc setComputePipelineState:c->pso[K_HOM_VAL_P1]];
    [enc setBuffer:lam_b offset:lam_o atIndex:0];
    [enc setBuffer:mu_b offset:mu_o atIndex:1];
    [enc setBuffer:sb->tg_tmp offset:0u atIndex:2];
    [enc setBuffer:sb->st_buf offset:0u atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(red_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_HOM_VAL_P2]];
    [enc setBuffer:sb->tg_tmp offset:0u atIndex:0];
    [enc setBuffer:sb->hs_buf offset:0u atIndex:1];
    [enc setBuffer:sb->st_buf offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

    // 2. Initialize eps_out = macro_strain.
    [enc setComputePipelineState:c->pso[K_HOM_INIT_EPS]];
    [enc setBuffer:eps_b offset:eps_o atIndex:0];
    [enc setBytes:&p length:sizeof p atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(vox, MAT_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

    if (d->solver == BM_MAT_HOMOG_BASIC) {
        for (uint32_t it = 0u; it < d->n_iters; it++) {
            hom_enc_neg_gamma(enc, c, sb, d, &p, eps_b, eps_o, lam_b, lam_o,
                              mu_b, mu_o, eps_b, eps_o, 1u, sb->dummy, 1);
        }
    } else {
        // CG-FFT: s = C:eps & z = -Gamma0 * s in one fused call!
        hom_enc_neg_gamma(enc, c, sb, d, &p, eps_b, eps_o, lam_b, lam_o, mu_b,
                          mu_o, sb->z_buf, 0u, 2u, sb->s_buf, 0);
        // p = z
        p.mode = 0u;
        const uint32_t tot_f = nc * vox;
        [enc setComputePipelineState:c->pso[K_HOM_CG_UPD_P]];
        [enc setBuffer:sb->p_buf offset:0u atIndex:0];
        [enc setBuffer:sb->z_buf offset:0u atIndex:1];
        [enc setBuffer:sb->hs_buf offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(tot_f, MAT_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
        // rho = -<s, z>_F
        [enc setComputePipelineState:c->pso[K_HOM_CG_DOT_P1]];
        [enc setBuffer:sb->s_buf offset:0u atIndex:0];
        [enc setBuffer:sb->z_buf offset:0u atIndex:1];
        [enc setBuffer:sb->tg_tmp offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(red_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
        p.mode = 0u;
        [enc setComputePipelineState:c->pso[K_HOM_CG_DOT_P2]];
        [enc setBuffer:sb->tg_tmp offset:0u atIndex:0];
        [enc setBuffer:sb->hs_buf offset:0u atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

        for (uint32_t it = 0u; it < d->n_iters; it++) {
            // q = C:p and delta = <p, q>_F
            [enc setComputePipelineState:c->pso[K_HOM_CG_HOOKE_P1]];
            [enc setBuffer:sb->p_buf offset:0u atIndex:0];
            [enc setBuffer:lam_b offset:lam_o atIndex:1];
            [enc setBuffer:mu_b offset:mu_o atIndex:2];
            [enc setBuffer:sb->q_buf offset:0u atIndex:3];
            [enc setBuffer:sb->tg_tmp offset:0u atIndex:4];
            [enc setBytes:&p length:sizeof p atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(red_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
            p.mode = 1u;
            [enc setComputePipelineState:c->pso[K_HOM_CG_DOT_P2]];
            [enc setBuffer:sb->tg_tmp offset:0u atIndex:0];
            [enc setBuffer:sb->hs_buf offset:0u atIndex:1];
            [enc setBytes:&p length:sizeof p atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
            // eps += alpha*p; s += alpha*q
            [enc setComputePipelineState:c->pso[K_HOM_CG_AXPY]];
            [enc setBuffer:eps_b offset:eps_o atIndex:0];
            [enc setBuffer:sb->s_buf offset:0u atIndex:1];
            [enc setBuffer:sb->p_buf offset:0u atIndex:2];
            [enc setBuffer:sb->q_buf offset:0u atIndex:3];
            [enc setBuffer:sb->hs_buf offset:0u atIndex:4];
            [enc setBytes:&p length:sizeof p atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(tot_f, MAT_TG), 1u,
                                                  1u)
                threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
            // z = -Gamma0 * s
            hom_enc_neg_gamma(enc, c, sb, d, &p, sb->s_buf, 0u, lam_b, lam_o,
                              mu_b, mu_o, sb->z_buf, 0u, 0u, sb->dummy, 0);
            // rho_new = -<s, z>_F, beta = rho_new / rho
            [enc setComputePipelineState:c->pso[K_HOM_CG_DOT_P1]];
            [enc setBuffer:sb->s_buf offset:0u atIndex:0];
            [enc setBuffer:sb->z_buf offset:0u atIndex:1];
            [enc setBuffer:sb->tg_tmp offset:0u atIndex:2];
            [enc setBytes:&p length:sizeof p atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(red_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
            p.mode = 2u;
            [enc setComputePipelineState:c->pso[K_HOM_CG_DOT_P2]];
            [enc setBuffer:sb->tg_tmp offset:0u atIndex:0];
            [enc setBuffer:sb->hs_buf offset:0u atIndex:1];
            [enc setBytes:&p length:sizeof p atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
            // p = z + beta * p
            p.mode = 1u;
            [enc setComputePipelineState:c->pso[K_HOM_CG_UPD_P]];
            [enc setBuffer:sb->p_buf offset:0u atIndex:0];
            [enc setBuffer:sb->z_buf offset:0u atIndex:1];
            [enc setBuffer:sb->hs_buf offset:0u atIndex:2];
            [enc setBytes:&p length:sizeof p atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(tot_f, MAT_TG), 1u,
                                                  1u)
                threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
        }
    }

    // 3. Final local stress & homogenized macro stress.
    p.mode = (sig_b != nil ? 1u : 0u) | (want_eq ? 2u : 0u);
    [enc setComputePipelineState:c->pso[K_HOM_FINAL_P1]];
    [enc setBuffer:eps_b offset:eps_o atIndex:0];
    [enc setBuffer:lam_b offset:lam_o atIndex:1];
    [enc setBuffer:mu_b offset:mu_o atIndex:2];
    [enc setBuffer:(sig_b ? sig_b : sb->dummy) offset:(sig_b ? sig_o : 0u)
           atIndex:3];
    [enc setBuffer:sb->s_buf offset:0u atIndex:4];
    [enc setBuffer:sb->tg_tmp offset:0u atIndex:5];
    [enc setBuffer:sb->st_buf offset:0u atIndex:6];
    [enc setBytes:&p length:sizeof p atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(red_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_HOM_FINAL_P2]];
    [enc setBuffer:sb->tg_tmp offset:0u atIndex:0];
    [enc setBuffer:ms_b offset:ms_o atIndex:1];
    [enc setBuffer:sb->st_buf offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

    if (want_eq) {
        // Copy macro_stress to ms_sh too (for private-buffer info reads) and FFT s_buf -> eq_res
        [enc setComputePipelineState:c->pso[K_HOM_FINAL_P2]];
        [enc setBuffer:sb->tg_tmp offset:0u atIndex:0];
        [enc setBuffer:sb->ms_sh offset:0u atIndex:1];
        [enc setBuffer:sb->st_buf offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

        const uint32_t M_x = nx >> 1u;
        uint32_t r_x = 1u, t_x = 32u, ky = 1u, ty = 32u;
        fft_row_cfg(M_x, &r_x, &t_x);
        fft_col_cfg(ny, &ky, &ty);
        p.m = M_x; p.rows_per_tg = r_x;
        p.tw_c2c_off = tw_c2c_off_for(M_x); p.tw_half_off = tw_half_off_for(M_x);
        p.mode = 0u;
        [enc setComputePipelineState:c->pso[K_HOM_ROW_R2C]];
        [enc setBuffer:sb->s_buf offset:0u atIndex:0];
        [enc setBuffer:lam_b offset:lam_o atIndex:1];
        [enc setBuffer:mu_b offset:mu_o atIndex:2];
        [enc setBuffer:sb->hs_buf offset:0u atIndex:3];
        [enc setBuffer:sb->c_row offset:0u atIndex:4];
        [enc setBuffer:sb->dummy offset:0u atIndex:5];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:6];
        [enc setBuffer:c->tw_half offset:0u atIndex:7];
        [enc setBytes:&p length:sizeof p atIndex:8];
        [enc setThreadgroupMemoryLength:(NSUInteger)r_x * M_x * 8u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(nz * ny, r_x), nc, 1u)
            threadsPerThreadgroup:MTLSizeMake(r_x * t_x, 1u, 1u)];

        mat_ch_p cp;
        memset(&cp, 0, sizeof cp);
        cp.batch = nc; cp.nz = nz; cp.ny = ny; cp.nx = nx; cp.nxh = nxh;
        cp.m = ny; cp.rows_per_tg = ky; cp.tw_c2c_off = tw_c2c_off_for(ny);
        cp.mode = 0u;
        [enc setComputePipelineState:c->pso[K_C2C_3D_Y]];
        [enc setBuffer:sb->c_row offset:0u atIndex:0];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:1];
        [enc setBytes:&cp length:sizeof cp atIndex:2];
        [enc setThreadgroupMemoryLength:(NSUInteger)ky * ny * 8u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(nxh, ky), nc * nz, 1u)
            threadsPerThreadgroup:MTLSizeMake(ky * ty, 1u, 1u)];
        if (nz > 1u) {
            uint32_t kz = 1u, tz = 32u;
            fft_col_cfg(nz, &kz, &tz);
            cp.nz = 1u; cp.ny = nz; cp.nxh = ny * nxh;
            cp.m = nz; cp.rows_per_tg = kz; cp.tw_c2c_off = tw_c2c_off_for(nz);
            [enc setComputePipelineState:c->pso[K_C2C_3D_Y]];
            [enc setBuffer:sb->c_row offset:0u atIndex:0];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:1];
            [enc setBytes:&cp length:sizeof cp atIndex:2];
            [enc setThreadgroupMemoryLength:(NSUInteger)kz * nz * 8u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(ny * nxh, kz), nc,
                                                  1u)
                threadsPerThreadgroup:MTLSizeMake(kz * tz, 1u, 1u)];
        }
        [enc setComputePipelineState:c->pso[K_HOM_EQ_RES]];
        [enc setBuffer:sb->c_row offset:0u atIndex:0];
        [enc setBuffer:sb->hs_buf offset:0u atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
    }
    if (sum_b != nil) {
        mat_sum_p sp = {nc * vox, 1u, 2u, 0u};
        enc_summary(enc, c, sb->dummy, eps_b, eps_o, ms_b, ms_o, sb->st_buf,
                    sum_b, sum_o, sp);
    }
}

bm_status bm_gpu_mat_fft_homog_f32_encode(
    bm_gpu_mat *ctx, void *cb_ptr, const bm_mat_homog_desc *desc,
    void *lambda_buf, size_t lambda_off, void *mu_buf, size_t mu_off,
    void *eps_out_buf, size_t eps_out_off, void *sig_out_buf,
    size_t sig_out_off, void *macro_sig_out_buf, size_t macro_sig_out_off,
    void *summary_buf, size_t summary_off)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_mat_homog_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> lam_b = (__bridge id<MTLBuffer>)lambda_buf;
        id<MTLBuffer> mu_b = (__bridge id<MTLBuffer>)mu_buf;
        id<MTLBuffer> eps_b = (__bridge id<MTLBuffer>)eps_out_buf;
        id<MTLBuffer> sig_b = (__bridge id<MTLBuffer>)sig_out_buf;
        id<MTLBuffer> ms_b = (__bridge id<MTLBuffer>)macro_sig_out_buf;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary_buf;
        const uint64_t vox = (uint64_t)desc->nz * desc->ny * desc->nx;
        const uint64_t vox_b = vox * 4ull;
        const uint64_t nc = desc->nz > 1u ? 6ull : 3ull;
        const uint64_t fld_b = nc * vox_b;
        if (!check_range(lam_b, ctx->dev, lambda_off, vox_b) ||
            !check_range(mu_b, ctx->dev, mu_off, vox_b) ||
            !check_range(eps_b, ctx->dev, eps_out_off, fld_b) ||
            !check_range(ms_b, ctx->dev, macro_sig_out_off, 24ull)) {
            return BM_ERR_ARG;
        }
        if (sig_b != nil && !check_range(sig_b, ctx->dev, sig_out_off, fld_b)) {
            return BM_ERR_ARG;
        }
        if (sum_b != nil && !check_range(sum_b, ctx->dev, summary_off, 16ull)) {
            return BM_ERR_ARG;
        }
        mat_mtl_range outs[4] = {
            {eps_b, eps_out_off, fld_b},
            {sig_b, sig_out_off, sig_b != nil ? fld_b : 0ull},
            {ms_b, macro_sig_out_off, 24ull},
            {sum_b, summary_off, sum_b != nil ? 16ull : 0ull}};
        mat_mtl_range ins[2] = {{lam_b, lambda_off, vox_b},
                                {mu_b, mu_off, vox_b}};
        if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

        BmMatScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        hom_sc_b sb;
        if (!hom_prep_scratch(sc, ctx->dev, desc, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        hom_encode_core(enc, ctx->cache, &sb, desc, lam_b, lambda_off, mu_b,
                        mu_off, eps_b, eps_out_off, sig_b, sig_out_off, ms_b,
                        macro_sig_out_off, 0, sum_b, summary_off);
        [enc endEncoding];
        sc.doneSig += 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_mat_fft_homog_f32(bm_gpu_mat *ctx,
                                   const bm_mat_homog_desc *desc,
                                   void *lambda_buf, void *mu_buf,
                                   void *eps_out_buf, void *sig_out_buf,
                                   void *macro_sig_out_buf,
                                   const bm_mat_params *params,
                                   bm_mat_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mat_homog_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_mat_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> lam_b = (__bridge id<MTLBuffer>)lambda_buf;
        id<MTLBuffer> mu_b = (__bridge id<MTLBuffer>)mu_buf;
        id<MTLBuffer> eps_b = (__bridge id<MTLBuffer>)eps_out_buf;
        id<MTLBuffer> sig_b = (__bridge id<MTLBuffer>)sig_out_buf;
        id<MTLBuffer> ms_b = (__bridge id<MTLBuffer>)macro_sig_out_buf;
        const uint64_t vox = (uint64_t)desc->nz * desc->ny * desc->nx;
        const uint64_t vox_b = vox * 4ull;
        const uint64_t nc = desc->nz > 1u ? 6ull : 3ull;
        const uint64_t fld_b = nc * vox_b;
        if (!check_range(lam_b, ctx->dev, 0u, vox_b) ||
            !check_range(mu_b, ctx->dev, 0u, vox_b) ||
            !check_range(eps_b, ctx->dev, 0u, fld_b) ||
            !check_range(ms_b, ctx->dev, 0u, 24ull)) {
            return BM_ERR_ARG;
        }
        if (sig_b != nil && !check_range(sig_b, ctx->dev, 0u, fld_b)) {
            return BM_ERR_ARG;
        }
        mat_mtl_range outs[3] = {
            {eps_b, 0u, fld_b},
            {sig_b, 0u, sig_b != nil ? fld_b : 0ull},
            {ms_b, 0u, 24ull}};
        mat_mtl_range ins[2] = {{lam_b, 0u, vox_b}, {mu_b, 0u, vox_b}};
        if (check_mtl_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(lam_b) || is_private_buf(mu_b) ||
                             is_private_buf(eps_b) || is_private_buf(ms_b) ||
                             (sig_b != nil && is_private_buf(sig_b));
        bm_mat_mode eff = ctx->mode;
        if ((eff == BM_MAT_CPU || eff == BM_MAT_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (eff == BM_MAT_AUTO) {
            // Grid times tensor components times iterations, with the grid
            // capped on its own account: see MAT_HOMOG_CPU_MAX_VOX.
            const uint64_t work = vox * nc * (uint64_t)desc->n_iters;
            eff = (!any_priv && vox <= MAT_HOMOG_CPU_MAX_VOX &&
                   work < MAT_HOMOG_CPU_MAX_WORK)
                      ? BM_MAT_CPU
                      : BM_MAT_GPU;
        }
        if (eff == BM_MAT_HETERO) eff = BM_MAT_GPU;
        if (eff == BM_MAT_CPU) {
            return bm_cpu_mat_fft_homog_f32(
                desc, (const float *)lam_b.contents,
                (const float *)mu_b.contents, (float *)eps_b.contents,
                sig_b ? (float *)sig_b.contents : NULL, (float *)ms_b.contents,
                params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        hom_sc_b sb;
        if (!hom_prep_scratch(ctx->sync_sc, ctx->dev, desc, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        hom_encode_core(enc, ctx->cache, &sb, desc, lam_b, 0u, mu_b, 0u, eps_b,
                        0u, sig_b, 0u, ms_b, 0u, info != NULL,
                        info != NULL ? sb.sum_sh : nil, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        uint32_t fl = *(const uint32_t *)sb.st_buf.contents;
        mat_hom_state hs = *(const mat_hom_state *)sb.hs_buf.contents;
        float ms_loc[6];
        memcpy(ms_loc, sb.ms_sh.contents, sizeof ms_loc);
        float s0 = ((const float *)sb.sum_sh.contents)[0];
        float s1 = ((const float *)sb.sum_sh.contents)[1];
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK) st = flags_status(fl);
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = vox;
            info->gpu_ns = gns;
            info->output_rms = s0;
            info->output_peak = s1;
            for (int k = 0; k < 6; k++) info->macro_stress[k] = ms_loc[k];
            info->eq_residual =
                hs.eq_den > 0.0f ? sqrt((double)hs.eq_num / (double)hs.eq_den)
                                 : 0.0;
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched Rate-Dependent Crystal Plasticity (GPU / Encode / HETERO)
// ---------------------------------------------------------------------------

typedef struct cp_sc_b {
    id<MTLBuffer> st_buf, dummy, sum_sh;
} cp_sc_b;

static int cp_prep_scratch(BmMatScratch *sc, id<MTLDevice> dev, cp_sc_b *out)
{
    out->st_buf = ensure_sh(sc, dev, MSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, MSC_S_DUMMY, 64ull);
    out->sum_sh = ensure_sh(sc, dev, MSC_S_0, 64ull);
    return out->st_buf && out->dummy && out->sum_sh;
}

static void cp_fill_params(const bm_mat_cp_desc *d, uint32_t b_lo,
                           uint32_t b_hi, int has_sin, int has_dp,
                           mat_cp_p *p)
{
    const double E = (double)d->young_e, nu = (double)d->poisson_nu;
    const double mu = E / (2.0 * (1.0 + nu));
    const double lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    memset(p, 0, sizeof *p);
    p->n_grains = d->n_grains;
    p->n_steps = d->n_steps;
    p->lattice = (uint32_t)d->lattice;
    p->b_lo = b_lo;
    p->b_hi = b_hi;
    p->mask = ((d->flags & BM_MAT_CP_VEL_GRAD_PER_STEP) ? 1u : 0u) |
              (has_sin ? 2u : 0u) | (has_dp ? 4u : 0u);
    p->dt = d->dt;
    p->lam = (float)lam;
    p->two_mu = (float)(2.0 * mu);
    p->g0_dt = d->gamma0_dot * d->dt;
    p->inv_m = (float)(1.0 / (double)d->rate_sens_m);
    p->h0 = d->h0;
    p->g_sat = d->g_sat;
    p->voce_a = d->voce_a;
    p->latent_q = d->latent_q;
    p->max_slip_inc = d->max_slip_inc;
    p->g_min = fmaxf(1e-7f * d->g_sat, 1e-30f);
}

static void cp_encode_core(
    id<MTLComputeCommandEncoder> enc, mat_gpu_cache *c, const cp_sc_b *sb,
    const bm_mat_cp_desc *d, int do_val, uint32_t b_lo, uint32_t b_hi,
    id<MTLBuffer> ri_b, size_t ri_o, id<MTLBuffer> gi_b, size_t gi_o,
    id<MTLBuffer> si_b, size_t si_o, id<MTLBuffer> vg_b, size_t vg_o,
    id<MTLBuffer> ro_b, size_t ro_o, id<MTLBuffer> go_b, size_t go_o,
    id<MTLBuffer> so_b, size_t so_o, id<MTLBuffer> dp_b, size_t dp_o,
    id<MTLBuffer> sum_b, size_t sum_o)
{
    mat_cp_p p;
    cp_fill_params(d, b_lo, b_hi, si_b != nil, dp_b != nil, &p);
    enc_zero_u32(enc, c, sb->st_buf, 0u, 4u);
    if (do_val) {
        uint32_t vtgs = div_up_u32(d->n_grains, MAT_TG);
        if (vtgs > MAT_VAL_MAX_TGS) vtgs = MAT_VAL_MAX_TGS;
        [enc setComputePipelineState:c->pso[K_CP_VAL]];
        [enc setBuffer:ri_b offset:ri_o atIndex:0];
        [enc setBuffer:gi_b offset:gi_o atIndex:1];
        [enc setBuffer:(si_b ? si_b : sb->dummy) offset:(si_b ? si_o : 0u)
               atIndex:2];
        [enc setBuffer:vg_b offset:vg_o atIndex:3];
        [enc setBuffer:sb->st_buf offset:0u atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(vtgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
    }
    const uint32_t span = b_hi > b_lo ? (b_hi - b_lo) : 0u;
    if (span > 0u) {
        [enc setComputePipelineState:c->pso[K_CP_STEP]];
        [enc setBuffer:ri_b offset:ri_o atIndex:0];
        [enc setBuffer:gi_b offset:gi_o atIndex:1];
        [enc setBuffer:(si_b ? si_b : sb->dummy) offset:(si_b ? si_o : 0u)
               atIndex:2];
        [enc setBuffer:vg_b offset:vg_o atIndex:3];
        [enc setBuffer:ro_b offset:ro_o atIndex:4];
        [enc setBuffer:go_b offset:go_o atIndex:5];
        [enc setBuffer:so_b offset:so_o atIndex:6];
        [enc setBuffer:(dp_b ? dp_b : sb->dummy) offset:(dp_b ? dp_o : 0u)
               atIndex:7];
        [enc setBuffer:sb->st_buf offset:0u atIndex:8];
        [enc setBytes:&p length:sizeof p atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(span, MAT_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
    }
    if (sum_b != nil) {
        mat_sum_p sp = {span * 6u, span * 12u, 0u, 0u};
        enc_summary(enc, c, sb->dummy, so_b, so_o + (size_t)b_lo * 24u, go_b,
                    go_o + (size_t)b_lo * 48u, sb->st_buf, sum_b, sum_o, sp);
    }
}

bm_status bm_gpu_mat_crystal_plast_f32_encode(
    bm_gpu_mat *ctx, void *cb_ptr, const bm_mat_cp_desc *desc, void *r_in_buf,
    size_t r_in_off, void *g_in_buf, size_t g_in_off, void *stress_in_buf,
    size_t stress_in_off, void *vel_grad_buf, size_t vel_grad_off,
    void *r_out_buf, size_t r_out_off, void *g_out_buf, size_t g_out_off,
    void *stress_out_buf, size_t stress_out_off, void *dp_out_buf,
    size_t dp_out_off, void *summary_buf, size_t summary_off)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_mat_cp_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> ri_b = (__bridge id<MTLBuffer>)r_in_buf;
        id<MTLBuffer> gi_b = (__bridge id<MTLBuffer>)g_in_buf;
        id<MTLBuffer> si_b = (__bridge id<MTLBuffer>)stress_in_buf;
        id<MTLBuffer> vg_b = (__bridge id<MTLBuffer>)vel_grad_buf;
        id<MTLBuffer> ro_b = (__bridge id<MTLBuffer>)r_out_buf;
        id<MTLBuffer> go_b = (__bridge id<MTLBuffer>)g_out_buf;
        id<MTLBuffer> so_b = (__bridge id<MTLBuffer>)stress_out_buf;
        id<MTLBuffer> dp_b = (__bridge id<MTLBuffer>)dp_out_buf;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary_buf;
        const uint64_t B = desc->n_grains;
        const uint64_t r_b = B * 36ull, g_b = B * 48ull, s_b = B * 24ull;
        const uint64_t vg_len =
            ((desc->flags & BM_MAT_CP_VEL_GRAD_PER_STEP) != 0u)
                ? (B * desc->n_steps * 36ull)
                : r_b;
        if (!check_range(ri_b, ctx->dev, r_in_off, r_b) ||
            !check_range(gi_b, ctx->dev, g_in_off, g_b) ||
            !check_range(vg_b, ctx->dev, vel_grad_off, vg_len) ||
            !check_range(ro_b, ctx->dev, r_out_off, r_b) ||
            !check_range(go_b, ctx->dev, g_out_off, g_b) ||
            !check_range(so_b, ctx->dev, stress_out_off, s_b)) {
            return BM_ERR_ARG;
        }
        if (si_b != nil && !check_range(si_b, ctx->dev, stress_in_off, s_b)) {
            return BM_ERR_ARG;
        }
        if (dp_b != nil && !check_range(dp_b, ctx->dev, dp_out_off, s_b)) {
            return BM_ERR_ARG;
        }
        if (sum_b != nil && !check_range(sum_b, ctx->dev, summary_off, 16ull)) {
            return BM_ERR_ARG;
        }
        mat_mtl_range outs[5] = {
            {ro_b, r_out_off, r_b},
            {go_b, g_out_off, g_b},
            {so_b, stress_out_off, s_b},
            {dp_b, dp_out_off, dp_b != nil ? s_b : 0ull},
            {sum_b, summary_off, sum_b != nil ? 16ull : 0ull}};
        mat_mtl_range ins[4] = {
            {ri_b, r_in_off, r_b},
            {gi_b, g_in_off, g_b},
            {si_b, stress_in_off, si_b != nil ? s_b : 0ull},
            {vg_b, vel_grad_off, vg_len}};
        if (check_mtl_overlaps(outs, 5u, ins, 4u)) return BM_ERR_ARG;

        BmMatScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        cp_sc_b sb;
        if (!cp_prep_scratch(sc, ctx->dev, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        cp_encode_core(enc, ctx->cache, &sb, desc, 1, 0u, desc->n_grains, ri_b,
                       r_in_off, gi_b, g_in_off, si_b, stress_in_off, vg_b,
                       vel_grad_off, ro_b, r_out_off, go_b, g_out_off, so_b,
                       stress_out_off, dp_b, dp_out_off, sum_b, summary_off);
        [enc endEncoding];
        sc.doneSig += 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

static void cp_fill_host_info(const bm_mat_cp_desc *d, const float *ro,
                              const float *go, const float *so, uint64_t g_it,
                              uint64_t c_it, double gns, bm_mat_info *info)
{
    memset(info, 0, sizeof *info);
    info->gpu_items = g_it;
    info->cpu_items = c_it;
    info->gpu_ns = gns;
    const size_t B = d->n_grains;
    host_vec_stats(so, B * 6u, &info->output_rms, &info->output_peak);
    double vm_sum = 0.0, g_sum = 0.0, max_orth = 0.0;
    for (size_t b = 0u; b < B; b++) {
        const float *s = so + b * 6u;
        double d01 = (double)s[0] - s[1], d12 = (double)s[1] - s[2],
               d20 = (double)s[2] - s[0];
        vm_sum += sqrt(0.5 * (d01 * d01 + d12 * d12 + d20 * d20) +
                       3.0 * ((double)s[3] * s[3] + (double)s[4] * s[4] +
                              (double)s[5] * s[5]));
        const float *g = go + b * 12u;
        for (int a = 0; a < 12; a++) g_sum += (double)g[a];
        const float *r = ro + b * 9u;
        double e2 = 0.0;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                double dot = (double)r[i] * r[j] + (double)r[3 + i] * r[3 + j] +
                             (double)r[6 + i] * r[6 + j];
                double dd = dot - (i == j ? 1.0 : 0.0);
                e2 += dd * dd;
            }
        }
        double oe = sqrt(e2);
        if (oe > max_orth) max_orth = oe;
    }
    info->mean_equiv_stress = vm_sum / (double)B;
    info->mean_crss = g_sum / (double)(B * 12u);
    info->max_rot_orth_err = max_orth;
}

bm_status bm_gpu_mat_crystal_plast_f32(
    bm_gpu_mat *ctx, const bm_mat_cp_desc *desc, void *r_in_buf, void *g_in_buf,
    void *stress_in_buf, void *vel_grad_buf, void *r_out_buf, void *g_out_buf,
    void *stress_out_buf, void *dp_out_buf, const bm_mat_params *params,
    bm_mat_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mat_cp_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_mat_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> ri_b = (__bridge id<MTLBuffer>)r_in_buf;
        id<MTLBuffer> gi_b = (__bridge id<MTLBuffer>)g_in_buf;
        id<MTLBuffer> si_b = (__bridge id<MTLBuffer>)stress_in_buf;
        id<MTLBuffer> vg_b = (__bridge id<MTLBuffer>)vel_grad_buf;
        id<MTLBuffer> ro_b = (__bridge id<MTLBuffer>)r_out_buf;
        id<MTLBuffer> go_b = (__bridge id<MTLBuffer>)g_out_buf;
        id<MTLBuffer> so_b = (__bridge id<MTLBuffer>)stress_out_buf;
        id<MTLBuffer> dp_b = (__bridge id<MTLBuffer>)dp_out_buf;
        const uint64_t B = desc->n_grains;
        const uint64_t r_b = B * 36ull, g_b = B * 48ull, s_b = B * 24ull;
        const uint64_t vg_len =
            ((desc->flags & BM_MAT_CP_VEL_GRAD_PER_STEP) != 0u)
                ? (B * desc->n_steps * 36ull)
                : r_b;
        if (!check_range(ri_b, ctx->dev, 0u, r_b) ||
            !check_range(gi_b, ctx->dev, 0u, g_b) ||
            !check_range(vg_b, ctx->dev, 0u, vg_len) ||
            !check_range(ro_b, ctx->dev, 0u, r_b) ||
            !check_range(go_b, ctx->dev, 0u, g_b) ||
            !check_range(so_b, ctx->dev, 0u, s_b)) {
            return BM_ERR_ARG;
        }
        if (si_b != nil && !check_range(si_b, ctx->dev, 0u, s_b)) {
            return BM_ERR_ARG;
        }
        if (dp_b != nil && !check_range(dp_b, ctx->dev, 0u, s_b)) {
            return BM_ERR_ARG;
        }
        mat_mtl_range outs[4] = {
            {ro_b, 0u, r_b},
            {go_b, 0u, g_b},
            {so_b, 0u, s_b},
            {dp_b, 0u, dp_b != nil ? s_b : 0ull}};
        mat_mtl_range ins[4] = {
            {ri_b, 0u, r_b},
            {gi_b, 0u, g_b},
            {si_b, 0u, si_b != nil ? s_b : 0ull},
            {vg_b, 0u, vg_len}};
        if (check_mtl_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(ri_b) || is_private_buf(gi_b) ||
                             is_private_buf(vg_b) || is_private_buf(ro_b) ||
                             is_private_buf(go_b) || is_private_buf(so_b) ||
                             (si_b != nil && is_private_buf(si_b)) ||
                             (dp_b != nil && is_private_buf(dp_b));
        bm_mat_mode eff = ctx->mode;
        if ((eff == BM_MAT_CPU || eff == BM_MAT_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t step128 = lcm_u64(
            lcm_u64(align128_step(36ull), align128_step(48ull)),
            align128_step(24ull));
        if (eff == BM_MAT_AUTO) {
            // Every sub-step of every grain is one command buffer, so the work
            // term carries the step count. The CPU arm is only taken below the
            // grain count where AUTO already splits a call with HETERO, where
            // its lead over the GPU alone is 1.9x to 40x; see the note above
            // on why the HETERO range is left to the split.
            const uint64_t work = B * (uint64_t)desc->n_steps;
            if (!any_priv && B < MAT_CP_HETERO_MIN_GRAINS &&
                work < MAT_CP_CPU_MAX_WORK) {
                eff = BM_MAT_CPU;
            } else {
                eff = (!any_priv && B >= MAT_CP_HETERO_MIN_GRAINS)
                          ? BM_MAT_HETERO
                          : BM_MAT_GPU;
            }
        }
        if (eff == BM_MAT_HETERO && B <= step128) eff = BM_MAT_GPU;
        if (eff == BM_MAT_CPU) {
            return bm_cpu_mat_crystal_plast_f32(
                desc, (const float *)ri_b.contents,
                (const float *)gi_b.contents,
                si_b ? (const float *)si_b.contents : NULL,
                (const float *)vg_b.contents, (float *)ro_b.contents,
                (float *)go_b.contents, (float *)so_b.contents,
                dp_b ? (float *)dp_b.contents : NULL, params, info);
        }

        const uint64_t hkey =
            mix_key(B, desc->n_steps, (uint64_t)desc->lattice, desc->flags);
        const double work = (double)B * (double)desc->n_steps;
        const uint32_t nt = resolve_threads(params, (uint64_t)work * 128ull);

        if (eff == BM_MAT_HETERO) {
            pthread_mutex_lock(&ctx->lock);
            double frac = 0.0;
            const int path = hetero_select_path(ctx, MAT_OP_CP, hkey, &frac);
            const int want_ts =
                (info != NULL) || hetero_want_cal_wait(ctx, MAT_OP_CP, hkey);
            if (path == 1) {
                pthread_mutex_unlock(&ctx->lock);
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_mat_validate_cp(
                    desc, (const float *)ri_b.contents,
                    (const float *)gi_b.contents,
                    si_b ? (const float *)si_b.contents : NULL,
                    (const float *)vg_b.contents, nt);
                if (st == BM_OK) {
                    st = bm_mat_cpu_cp_range(
                        desc, (const float *)ri_b.contents,
                        (const float *)gi_b.contents,
                        si_b ? (const float *)si_b.contents : NULL,
                        (const float *)vg_b.contents, 0u, desc->n_grains,
                        (float *)ro_b.contents, (float *)go_b.contents,
                        (float *)so_b.contents,
                        dp_b ? (float *)dp_b.contents : NULL, nt);
                }
                uint64_t cns = bm_cpu_now_ns() - t0;
                pthread_mutex_lock(&ctx->lock);
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, MAT_OP_CP, hkey, work, cns);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (st == BM_OK && info != NULL) {
                    cp_fill_host_info(desc, (const float *)ro_b.contents,
                                      (const float *)go_b.contents,
                                      (const float *)so_b.contents, 0ull, B,
                                      0.0, info);
                }
                return st;
            }
            const uint32_t split =
                (path == 2) ? desc->n_grains
                            : (uint32_t)choose_gpu_items(B, frac, step128);
            cp_sc_b sb;
            if (!cp_prep_scratch(ctx->sync_sc, ctx->dev, &sb)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            const uint32_t g_hi = (split == 0u) ? desc->n_grains : split;
            cp_encode_core(enc, ctx->cache, &sb, desc, 1, 0u, g_hi, ri_b, 0u,
                           gi_b, 0u, si_b, 0u, vg_b, 0u, ro_b, 0u, go_b, 0u,
                           so_b, 0u, dp_b, 0u, nil, 0u);
            [enc endEncoding];
            const uint64_t tw0 = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!want_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];
            uint64_t cns = 0ull;
            bm_status cst = BM_OK;
            if (g_hi < desc->n_grains) {
                uint64_t tc0 = bm_cpu_now_ns();
                cst = bm_mat_validate_cp_range(
                    desc, (const float *)ri_b.contents,
                    (const float *)gi_b.contents,
                    si_b ? (const float *)si_b.contents : NULL,
                    (const float *)vg_b.contents, g_hi, desc->n_grains, nt);
                if (cst == BM_OK) {
                    cst = bm_mat_cpu_cp_range(
                        desc, (const float *)ri_b.contents,
                        (const float *)gi_b.contents,
                        si_b ? (const float *)si_b.contents : NULL,
                        (const float *)vg_b.contents, g_hi, desc->n_grains,
                        (float *)ro_b.contents, (float *)go_b.contents,
                        (float *)so_b.contents,
                        dp_b ? (float *)dp_b.contents : NULL, nt);
                }
                cns = bm_cpu_now_ns() - tc0;
            }
            double gns = 0.0;
            bm_status gst = BM_OK;
            if (want_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gst = BM_ERR_GPU;
                } else {
                    CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    gns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst != BM_OK) [cb waitUntilCompleted];
                else if (cb.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
            }
            const uint64_t wns = bm_cpu_now_ns() - tw0;
            uint32_t fl = *(const uint32_t *)sb.st_buf.contents;
            if (gst == BM_OK) gst = flags_status(fl);
            st = merge_err(gst, cst);
            if (st == BM_OK) {
                if (g_hi == desc->n_grains) {
                    hetero_record_gpu_only(ctx, MAT_OP_CP, hkey, work, wns);
                } else {
                    hetero_record_split(ctx, MAT_OP_CP, hkey, work,
                                        (double)g_hi / (double)B, (uint64_t)gns,
                                        cns, wns, want_ts);
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st == BM_OK && info != NULL) {
                cp_fill_host_info(desc, (const float *)ro_b.contents,
                                  (const float *)go_b.contents,
                                  (const float *)so_b.contents, g_hi, B - g_hi,
                                  gns, info);
            }
            return st;
        }

        // Pure GPU path (handles private and shared buffers).
        pthread_mutex_lock(&ctx->lock);
        cp_sc_b sb;
        if (!cp_prep_scratch(ctx->sync_sc, ctx->dev, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        cp_encode_core(enc, ctx->cache, &sb, desc, 1, 0u, desc->n_grains, ri_b,
                       0u, gi_b, 0u, si_b, 0u, vg_b, 0u, ro_b, 0u, go_b, 0u,
                       so_b, 0u, dp_b, 0u, info != NULL ? sb.sum_sh : nil, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        uint32_t fl = *(const uint32_t *)sb.st_buf.contents;
        float s0 = ((const float *)sb.sum_sh.contents)[0];
        float s1 = ((const float *)sb.sum_sh.contents)[1];
        float s2 = ((const float *)sb.sum_sh.contents)[2];
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK) st = flags_status(fl);
        if (st == BM_OK && info != NULL) {
            if (!any_priv) {
                cp_fill_host_info(desc, (const float *)ro_b.contents,
                                  (const float *)go_b.contents,
                                  (const float *)so_b.contents, B, 0ull, gns,
                                  info);
            } else {
                memset(info, 0, sizeof *info);
                info->gpu_items = B;
                info->gpu_ns = gns;
                info->output_rms = s0;
                info->output_peak = s1;
                info->mean_crss = s2;
            }
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// Pillar 5: Embedded-Atom Method (EAM) Many-Body Potentials (GPU/Encode/HETERO)
// ---------------------------------------------------------------------------

typedef struct eam_sc_b {
    id<MTLBuffer> st_buf, dummy, sum_sh, vir_sh;
    id<MTLBuffer> phi_c, rho_c, emb_c;
    id<MTLBuffer> counts, offsets, bsums, atom_cell, cstart, spos, sFi, sorig,
        scell, sfe, tg_vir;
} eam_sc_b;

static int eam_prep_scratch(BmMatScratch *sc, id<MTLDevice> dev,
                            const bm_mat_eam_desc *d, int shared_cells,
                            uint32_t *nx_o, uint32_t *ny_o, uint32_t *nz_o,
                            eam_sc_b *out)
{
    uint32_t nx = 1u, ny = 1u, nz = 1u;
    bm_mat_eam_grid_dims(d->box_x, d->box_y, d->box_z, d->r_cut, &nx, &ny, &nz);
    *nx_o = nx; *ny_o = ny; *nz_o = nz;
    const uint32_t ncells = nx * ny * nz;
    const uint64_t N = d->n_atoms;
    const uint64_t rc_b = (uint64_t)d->n_r * 16ull;
    const uint64_t ec_b = (uint64_t)d->n_rho * 16ull;
    const uint64_t cell_b = ((uint64_t)ncells + 1ull) * 4ull;
    const uint64_t n4_b = N * 4ull;
    const uint64_t n16_b = N * 16ull;
    const uint64_t tv_b = (uint64_t)div_up_u32(d->n_atoms, MAT_TG) * 24ull;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, rc_b) || !scratch_add(&tot, rc_b) ||
        !scratch_add(&tot, ec_b) || !scratch_add(&tot, cell_b) ||
        !scratch_add(&tot, n16_b) || !scratch_add(&tot, n4_b) ||
        !scratch_add(&tot, n4_b) || !scratch_add(&tot, tv_b)) {
        return 0;
    }
    if (!shared_cells) {
        if (!scratch_add(&tot, cell_b) || !scratch_add(&tot, cell_b) ||
            !scratch_add(&tot, 1024ull) || !scratch_add(&tot, n4_b) ||
            !scratch_add(&tot, n4_b)) {
            return 0;
        }
    } else {
        if (!scratch_add(&tot, n16_b) || !scratch_add(&tot, n4_b)) return 0;
    }
    out->st_buf = ensure_sh(sc, dev, MSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, MSC_S_DUMMY, 64ull);
    out->sum_sh = ensure_sh(sc, dev, MSC_S_0, 64ull);
    out->vir_sh = ensure_sh(sc, dev, MSC_S_1, 64ull);
    if (shared_cells) {
        out->phi_c = ensure_sh(sc, dev, MSC_S_2, rc_b);
        out->rho_c = ensure_sh(sc, dev, MSC_S_3, rc_b);
        out->emb_c = ensure_sh(sc, dev, MSC_S_4, ec_b);
        out->cstart = ensure_sh(sc, dev, MSC_S_5, cell_b);
        out->spos = ensure_sh(sc, dev, MSC_S_6, n16_b);
        out->sFi = ensure_sh(sc, dev, MSC_S_7, n4_b);
        out->sfe = ensure_sh(sc, dev, MSC_S_8, n16_b);
        out->sorig = ensure_sh(sc, dev, MSC_S_9, n4_b);
        out->scell = out->dummy;
        out->counts = out->dummy;
        out->offsets = out->dummy;
        out->bsums = out->dummy;
        out->atom_cell = out->dummy;
        out->tg_vir = ensure_priv(sc, dev, MSC_P_0, tv_b);
    } else {
        out->phi_c = ensure_priv(sc, dev, MSC_P_0, rc_b);
        out->rho_c = ensure_priv(sc, dev, MSC_P_1, rc_b);
        out->emb_c = ensure_priv(sc, dev, MSC_P_2, ec_b);
        out->counts = ensure_priv(sc, dev, MSC_P_3, cell_b);
        out->offsets = ensure_priv(sc, dev, MSC_P_4, cell_b);
        out->bsums = ensure_priv(sc, dev, MSC_P_5, 1024ull);
        out->atom_cell = ensure_priv(sc, dev, MSC_P_6, n4_b);
        out->cstart = ensure_priv(sc, dev, MSC_P_7, cell_b);
        out->spos = ensure_priv(sc, dev, MSC_P_8, n16_b);
        out->sFi = ensure_priv(sc, dev, MSC_P_9, n4_b);
        out->sorig = ensure_priv(sc, dev, MSC_P_10, n4_b);
        out->scell = ensure_sh(sc, dev, MSC_S_2, n4_b);
        out->tg_vir = ensure_sh(sc, dev, MSC_S_3, tv_b);
        out->sfe = out->dummy;
    }
    return out->st_buf && out->dummy && out->sum_sh && out->vir_sh &&
           out->phi_c && out->rho_c && out->emb_c && out->counts &&
           out->offsets && out->bsums && out->atom_cell && out->cstart &&
           out->spos && out->sFi && out->sorig && out->scell && out->sfe &&
           out->tg_vir;
}

static void eam_fill_params(const bm_mat_eam_desc *d, uint32_t nx, uint32_t ny,
                            uint32_t nz, uint32_t s_lo, uint32_t s_hi,
                            int write_sorted, int want_vir, int use_scell,
                            mat_eam_p *p)
{
    memset(p, 0, sizeof *p);
    p->n_atoms = d->n_atoms;
    p->n_r = d->n_r;
    p->n_rho = d->n_rho;
    p->nx = nx; p->ny = ny; p->nz = nz;
    p->ncells = nx * ny * nz;
    p->nblocks = div_up_u32(p->ncells, MAT_TG);
    p->s_lo = s_lo; p->s_hi = s_hi;
    p->write_sorted = write_sorted ? 1u : 0u;
    p->want_vir = want_vir ? 1u : 0u;
    p->num_tgs = s_hi > s_lo ? div_up_u32(s_hi - s_lo, MAT_TG) : 0u;
    p->zero_end = use_scell ? 1u : 0u;
    p->lx = d->box_x; p->ly = d->box_y; p->lz = d->box_z;
    p->hlx = 0.5f * d->box_x; p->hly = 0.5f * d->box_y; p->hlz = 0.5f * d->box_z;
    p->inv_hx = (float)nx / d->box_x;
    p->inv_hy = (float)ny / d->box_y;
    p->inv_hz = (float)nz / d->box_z;
    p->rc2 = d->r_cut * d->r_cut;
    p->inv_dr = (float)(d->n_r - 1u) / d->r_cut;
    p->inv_drho = (float)(d->n_rho - 1u) / d->rho_max;
}

static void eam_encode_full_gpu(
    id<MTLComputeCommandEncoder> enc, mat_gpu_cache *c, const eam_sc_b *sb,
    const bm_mat_eam_desc *d, uint32_t nx, uint32_t ny, uint32_t nz,
    id<MTLBuffer> pos_b, size_t pos_o, id<MTLBuffer> phi_b, size_t phi_o,
    id<MTLBuffer> rho_b, size_t rho_o, id<MTLBuffer> emb_b, size_t emb_o,
    id<MTLBuffer> fo_b, size_t fo_o, id<MTLBuffer> eo_b, size_t eo_o,
    id<MTLBuffer> vo_b, size_t vo_o, int want_vir_sh, id<MTLBuffer> sum_b,
    size_t sum_o)
{
    const int want_v = (vo_b != nil || want_vir_sh);
    mat_eam_p p;
    eam_fill_params(d, nx, ny, nz, 0u, d->n_atoms, 0, want_v, 1, &p);

    enc_zero_u32(enc, c, sb->st_buf, 0u, 4u);
    enc_zero_u32(enc, c, sb->counts, 0u, p.ncells);

    // Build cubic-Hermite splines on-device (also validates finiteness of tables).
    uint32_t one = 1u, zero = 0u;
    [enc setComputePipelineState:c->pso[K_EAM_BUILD_SPLINE]];
    [enc setBuffer:phi_b offset:phi_o atIndex:0];
    [enc setBuffer:sb->phi_c offset:0u atIndex:1];
    [enc setBuffer:sb->st_buf offset:0u atIndex:2];
    [enc setBytes:&d->n_r length:4u atIndex:3];
    [enc setBytes:&one length:4u atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(d->n_r, MAT_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

    [enc setBuffer:rho_b offset:rho_o atIndex:0];
    [enc setBuffer:sb->rho_c offset:0u atIndex:1];
    [enc setBytes:&d->n_r length:4u atIndex:3];
    [enc setBytes:&one length:4u atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(d->n_r, MAT_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

    [enc setBuffer:emb_b offset:emb_o atIndex:0];
    [enc setBuffer:sb->emb_c offset:0u atIndex:1];
    [enc setBytes:&d->n_rho length:4u atIndex:3];
    [enc setBytes:&zero length:4u atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(d->n_rho, MAT_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

    // Build periodic spatial cell list on-device.
    const uint32_t at_tgs = div_up_u32(d->n_atoms, MAT_TG);
    [enc setComputePipelineState:c->pso[K_EAM_BIN_COUNT]];
    [enc setBuffer:pos_b offset:pos_o atIndex:0];
    [enc setBuffer:sb->counts offset:0u atIndex:1];
    [enc setBuffer:sb->atom_cell offset:0u atIndex:2];
    [enc setBuffer:sb->st_buf offset:0u atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(at_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_EAM_SCAN_P1]];
    [enc setBuffer:sb->counts offset:0u atIndex:0];
    [enc setBuffer:sb->cstart offset:0u atIndex:1];
    [enc setBuffer:sb->bsums offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(p.nblocks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_EAM_SCAN_P2]];
    [enc setBuffer:sb->bsums offset:0u atIndex:0];
    [enc setBuffer:sb->cstart offset:0u atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_EAM_SCAN_P3]];
    [enc setBuffer:sb->cstart offset:0u atIndex:0];
    [enc setBuffer:sb->offsets offset:0u atIndex:1];
    [enc setBuffer:sb->bsums offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(p.nblocks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_EAM_SCATTER_ATOMS]];
    [enc setBuffer:pos_b offset:pos_o atIndex:0];
    [enc setBuffer:sb->atom_cell offset:0u atIndex:1];
    [enc setBuffer:sb->offsets offset:0u atIndex:2];
    [enc setBuffer:sb->spos offset:0u atIndex:3];
    [enc setBuffer:sb->sorig offset:0u atIndex:4];
    [enc setBuffer:sb->scell offset:0u atIndex:5];
    [enc setBytes:&p length:sizeof p atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(at_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

    // Pass 1: Electron density + F(rho_i) + F'(rho_i)
    [enc setComputePipelineState:c->pso[K_EAM_PASS1]];
    [enc setBuffer:sb->spos offset:0u atIndex:0];
    [enc setBuffer:sb->sFi offset:0u atIndex:1];
    [enc setBuffer:sb->cstart offset:0u atIndex:2];
    [enc setBuffer:sb->scell offset:0u atIndex:3];
    [enc setBuffer:sb->rho_c offset:0u atIndex:4];
    [enc setBuffer:sb->emb_c offset:0u atIndex:5];
    [enc setBuffer:sb->st_buf offset:0u atIndex:6];
    [enc setBytes:&p length:sizeof p atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(at_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

    // Pass 2: Many-body forces, per-atom energies, and virial tensor
    [enc setComputePipelineState:c->pso[K_EAM_PASS2]];
    [enc setBuffer:sb->spos offset:0u atIndex:0];
    [enc setBuffer:sb->sFi offset:0u atIndex:1];
    [enc setBuffer:sb->sorig offset:0u atIndex:2];
    [enc setBuffer:sb->cstart offset:0u atIndex:3];
    [enc setBuffer:sb->scell offset:0u atIndex:4];
    [enc setBuffer:sb->phi_c offset:0u atIndex:5];
    [enc setBuffer:sb->rho_c offset:0u atIndex:6];
    [enc setBuffer:fo_b offset:fo_o atIndex:7];
    [enc setBuffer:eo_b offset:eo_o atIndex:8];
    [enc setBuffer:sb->sfe offset:0u atIndex:9];
    [enc setBuffer:sb->tg_vir offset:0u atIndex:10];
    [enc setBuffer:sb->st_buf offset:0u atIndex:11];
    [enc setBytes:&p length:sizeof p atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(at_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];

    if (vo_b != nil) {
        [enc setComputePipelineState:c->pso[K_EAM_VIRIAL_RED]];
        [enc setBuffer:sb->tg_vir offset:0u atIndex:0];
        [enc setBuffer:vo_b offset:vo_o atIndex:1];
        [enc setBuffer:sb->st_buf offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
    }
    if (want_vir_sh) {
        [enc setComputePipelineState:c->pso[K_EAM_VIRIAL_RED]];
        [enc setBuffer:sb->tg_vir offset:0u atIndex:0];
        [enc setBuffer:sb->vir_sh offset:0u atIndex:1];
        [enc setBuffer:sb->st_buf offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
    }
    if (sum_b != nil) {
        mat_sum_p sp = {d->n_atoms * 3u, d->n_atoms, 0u, 0u};
        enc_summary(enc, c, sb->dummy, fo_b, fo_o, eo_b, eo_o, sb->st_buf,
                    sum_b, sum_o, sp);
    }
}

bm_status bm_gpu_mat_eam_f32_encode(
    bm_gpu_mat *ctx, void *cb_ptr, const bm_mat_eam_desc *desc, void *pos_buf,
    size_t pos_off, void *phi_buf, size_t phi_off, void *rho_buf,
    size_t rho_off, void *emb_buf, size_t emb_off, void *force_out_buf,
    size_t force_out_off, void *energy_out_buf, size_t energy_out_off,
    void *virial_out_buf, size_t virial_out_off, void *summary_buf,
    size_t summary_off)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_mat_eam_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> pos_b = (__bridge id<MTLBuffer>)pos_buf;
        id<MTLBuffer> phi_b = (__bridge id<MTLBuffer>)phi_buf;
        id<MTLBuffer> rho_b = (__bridge id<MTLBuffer>)rho_buf;
        id<MTLBuffer> emb_b = (__bridge id<MTLBuffer>)emb_buf;
        id<MTLBuffer> fo_b = (__bridge id<MTLBuffer>)force_out_buf;
        id<MTLBuffer> eo_b = (__bridge id<MTLBuffer>)energy_out_buf;
        id<MTLBuffer> vo_b = (__bridge id<MTLBuffer>)virial_out_buf;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary_buf;
        const uint64_t N = desc->n_atoms;
        const uint64_t pos_len = N * 12ull, e_len = N * 4ull;
        const uint64_t r_len = (uint64_t)desc->n_r * 4ull;
        const uint64_t rh_len = (uint64_t)desc->n_rho * 4ull;
        if (!check_range(pos_b, ctx->dev, pos_off, pos_len) ||
            !check_range(phi_b, ctx->dev, phi_off, r_len) ||
            !check_range(rho_b, ctx->dev, rho_off, r_len) ||
            !check_range(emb_b, ctx->dev, emb_off, rh_len) ||
            !check_range(fo_b, ctx->dev, force_out_off, pos_len) ||
            !check_range(eo_b, ctx->dev, energy_out_off, e_len)) {
            return BM_ERR_ARG;
        }
        if (vo_b != nil && !check_range(vo_b, ctx->dev, virial_out_off, 24ull)) {
            return BM_ERR_ARG;
        }
        if (sum_b != nil && !check_range(sum_b, ctx->dev, summary_off, 16ull)) {
            return BM_ERR_ARG;
        }
        mat_mtl_range outs[4] = {
            {fo_b, force_out_off, pos_len},
            {eo_b, energy_out_off, e_len},
            {vo_b, virial_out_off, vo_b != nil ? 24ull : 0ull},
            {sum_b, summary_off, sum_b != nil ? 16ull : 0ull}};
        mat_mtl_range ins[4] = {{pos_b, pos_off, pos_len},
                                {phi_b, phi_off, r_len},
                                {rho_b, rho_off, r_len},
                                {emb_b, emb_off, rh_len}};
        if (check_mtl_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

        BmMatScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        eam_sc_b sb;
        uint32_t nx = 1u, ny = 1u, nz = 1u;
        if (!eam_prep_scratch(sc, ctx->dev, desc, 0, &nx, &ny, &nz, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        eam_encode_full_gpu(enc, ctx->cache, &sb, desc, nx, ny, nz, pos_b,
                            pos_off, phi_b, phi_off, rho_b, rho_off, emb_b,
                            emb_off, fo_b, force_out_off, eo_b, energy_out_off,
                            vo_b, virial_out_off, 0, sum_b, summary_off);
        [enc endEncoding];
        sc.doneSig += 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

static void eam_fill_host_info(const bm_mat_eam_desc *d, const float *fo,
                               const float *eo, const double vir[6],
                               uint64_t g_it, uint64_t c_it, double gns,
                               bm_mat_info *info)
{
    memset(info, 0, sizeof *info);
    info->gpu_items = g_it;
    info->cpu_items = c_it;
    info->gpu_ns = gns;
    const size_t N = d->n_atoms;
    host_vec_stats(fo, N * 3u, &info->output_rms, &info->output_peak);
    double etot = 0.0, mf = 0.0;
    for (size_t i = 0u; i < N; i++) {
        etot += (double)eo[i];
        double fx = fo[i * 3u], fy = fo[i * 3u + 1u], fz = fo[i * 3u + 2u];
        double fm = sqrt(fx * fx + fy * fy + fz * fz);
        if (fm > mf) mf = fm;
    }
    info->total_energy = etot;
    for (int m = 0; m < 6; m++) info->virial[m] = vir[m];
    info->max_force = mf;
}

bm_status bm_gpu_mat_eam_f32(bm_gpu_mat *ctx, const bm_mat_eam_desc *desc,
                             void *pos_buf, void *phi_buf, void *rho_buf,
                             void *emb_buf, void *force_out_buf,
                             void *energy_out_buf, void *virial_out_buf,
                             const bm_mat_params *params, bm_mat_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mat_eam_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_mat_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> pos_b = (__bridge id<MTLBuffer>)pos_buf;
        id<MTLBuffer> phi_b = (__bridge id<MTLBuffer>)phi_buf;
        id<MTLBuffer> rho_b = (__bridge id<MTLBuffer>)rho_buf;
        id<MTLBuffer> emb_b = (__bridge id<MTLBuffer>)emb_buf;
        id<MTLBuffer> fo_b = (__bridge id<MTLBuffer>)force_out_buf;
        id<MTLBuffer> eo_b = (__bridge id<MTLBuffer>)energy_out_buf;
        id<MTLBuffer> vo_b = (__bridge id<MTLBuffer>)virial_out_buf;
        const uint64_t N = desc->n_atoms;
        const uint64_t pos_len = N * 12ull, e_len = N * 4ull;
        const uint64_t r_len = (uint64_t)desc->n_r * 4ull;
        const uint64_t rh_len = (uint64_t)desc->n_rho * 4ull;
        if (!check_range(pos_b, ctx->dev, 0u, pos_len) ||
            !check_range(phi_b, ctx->dev, 0u, r_len) ||
            !check_range(rho_b, ctx->dev, 0u, r_len) ||
            !check_range(emb_b, ctx->dev, 0u, rh_len) ||
            !check_range(fo_b, ctx->dev, 0u, pos_len) ||
            !check_range(eo_b, ctx->dev, 0u, e_len)) {
            return BM_ERR_ARG;
        }
        if (vo_b != nil && !check_range(vo_b, ctx->dev, 0u, 24ull)) {
            return BM_ERR_ARG;
        }
        mat_mtl_range outs[3] = {{fo_b, 0u, pos_len},
                                 {eo_b, 0u, e_len},
                                 {vo_b, 0u, vo_b != nil ? 24ull : 0ull}};
        mat_mtl_range ins[4] = {{pos_b, 0u, pos_len},
                                {phi_b, 0u, r_len},
                                {rho_b, 0u, r_len},
                                {emb_b, 0u, rh_len}};
        if (check_mtl_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(pos_b) || is_private_buf(phi_b) ||
                             is_private_buf(rho_b) || is_private_buf(emb_b) ||
                             is_private_buf(fo_b) || is_private_buf(eo_b) ||
                             (vo_b != nil && is_private_buf(vo_b));
        bm_mat_mode eff = ctx->mode;
        if ((eff == BM_MAT_CPU || eff == BM_MAT_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t step128 = align128_step(4ull);
        // Per-atom cost is the neighbour count inside r_cut, not the atom
        // count: a denser box of the same atom count costs more per atom, and
        // 4/3 pi r_cut^3 N / V is that count for a uniform density.
        const double nbs_per_atom =
            (4.0 * MAT_PI / 3.0) *
            ((double)desc->r_cut * (double)desc->r_cut * (double)desc->r_cut) *
            (double)N /
            ((double)desc->box_x * (double)desc->box_y * (double)desc->box_z);
        const uint64_t auto_work = (uint64_t)((double)N * nbs_per_atom);
        if (eff == BM_MAT_AUTO) {
            if (!any_priv && auto_work < MAT_EAM_CPU_MAX_WORK) {
                eff = BM_MAT_CPU;
            } else {
                eff = (!any_priv && N >= 8192ull) ? BM_MAT_HETERO
                                                  : BM_MAT_GPU;
            }
        }
        if (eff == BM_MAT_HETERO && N <= step128) eff = BM_MAT_GPU;
        if (eff == BM_MAT_CPU) {
            return bm_cpu_mat_eam_f32(
                desc, (const float *)pos_b.contents,
                (const float *)phi_b.contents, (const float *)rho_b.contents,
                (const float *)emb_b.contents, (float *)fo_b.contents,
                (float *)eo_b.contents, vo_b ? (float *)vo_b.contents : NULL,
                params, info);
        }

        const uint64_t hkey =
            mix_key(N, desc->n_r, desc->n_rho, (uint64_t)llround(desc->r_cut * 1000.0));
        const double work = (double)N;
        const uint32_t nt = resolve_threads(params, N * 256ull);

        if (eff == BM_MAT_HETERO) {
            pthread_mutex_lock(&ctx->lock);
            double frac = 0.0;
            const int path = hetero_select_path(ctx, MAT_OP_EAM, hkey, &frac);
            const int want_ts =
                (info != NULL) || hetero_want_cal_wait(ctx, MAT_OP_EAM, hkey);
            if (path == 1) {
                pthread_mutex_unlock(&ctx->lock);
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_mat_eam_f32(
                    desc, (const float *)pos_b.contents,
                    (const float *)phi_b.contents,
                    (const float *)rho_b.contents,
                    (const float *)emb_b.contents, (float *)fo_b.contents,
                    (float *)eo_b.contents,
                    vo_b ? (float *)vo_b.contents : NULL, params, info);
                uint64_t cns = bm_cpu_now_ns() - t0;
                pthread_mutex_lock(&ctx->lock);
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, MAT_OP_EAM, hkey, work, cns);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint32_t split =
                (path == 2) ? desc->n_atoms
                            : (uint32_t)choose_gpu_items(N, frac, step128);
            if (split == 0u || split >= desc->n_atoms) {
                eam_sc_b sb;
                uint32_t nx = 1u, ny = 1u, nz = 1u;
                if (!eam_prep_scratch(ctx->sync_sc, ctx->dev, desc, 0, &nx, &ny,
                                      &nz, &sb)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb ? [cb computeCommandEncoder] : nil;
                if (enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                eam_encode_full_gpu(enc, ctx->cache, &sb, desc, nx, ny, nz,
                                    pos_b, 0u, phi_b, 0u, rho_b, 0u, emb_b, 0u,
                                    fo_b, 0u, eo_b, 0u, vo_b, 0u, info != NULL,
                                    nil, 0u);
                [enc endEncoding];
                uint64_t t0 = bm_cpu_now_ns();
                double gns = 0.0;
                st = commit_and_wait_locked(ctx, cb, want_ts, &gns);
                uint64_t wns = bm_cpu_now_ns() - t0;
                uint32_t fl = *(const uint32_t *)sb.st_buf.contents;
                double vir[6] = {0};
                if (info != NULL) {
                    const float *vp = (const float *)sb.vir_sh.contents;
                    for (int m = 0; m < 6; m++) vir[m] = vp[m];
                }
                if (st == BM_OK) st = flags_status(fl);
                if (st == BM_OK) {
                    hetero_record_gpu_only(ctx, MAT_OP_EAM, hkey, work, wns);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (st == BM_OK && info != NULL) {
                    eam_fill_host_info(desc, (const float *)fo_b.contents,
                                       (const float *)eo_b.contents, vir, N,
                                       0ull, gns, info);
                }
                return st;
            }

            // Concurrent 2-pass split on 128B-disjoint sorted atom indices.
            const uint64_t tw0 = bm_cpu_now_ns();
            st = bm_mat_validate_eam(desc, (const float *)pos_b.contents,
                                     (const float *)phi_b.contents,
                                     (const float *)rho_b.contents,
                                     (const float *)emb_b.contents);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            eam_sc_b sb;
            uint32_t nx = 1u, ny = 1u, nz = 1u;
            if (!eam_prep_scratch(ctx->sync_sc, ctx->dev, desc, 1, &nx, &ny,
                                  &nz, &sb)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            uint32_t *sorig = (uint32_t *)sb.sorig.contents;
            bm_mat_eam_build_spline((const float *)phi_b.contents, desc->n_r, 1,
                                    (float *)sb.phi_c.contents);
            bm_mat_eam_build_spline((const float *)rho_b.contents, desc->n_r, 1,
                                    (float *)sb.rho_c.contents);
            bm_mat_eam_build_spline((const float *)emb_b.contents, desc->n_rho,
                                    0, (float *)sb.emb_c.contents);
            st = bm_mat_eam_build_cells_cpu(
                (const float *)pos_b.contents, desc->n_atoms, desc->box_x,
                desc->box_y, desc->box_z, nx, ny, nz, (float *)sb.spos.contents,
                sorig, (uint32_t *)sb.cstart.contents);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            const int want_v = (vo_b != nil || info != NULL);
            mat_eam_p p;
            eam_fill_params(desc, nx, ny, nz, 0u, split, 1, want_v, 0, &p);

            // Pass 1 concurrent: GPU [0, split), CPU [split, N)
            id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> e1 =
                cb1 ? [cb1 computeCommandEncoder] : nil;
            if (e1 == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            enc_zero_u32(e1, ctx->cache, sb.st_buf, 0u, 4u);
            [e1 setComputePipelineState:ctx->cache->pso[K_EAM_PASS1]];
            [e1 setBuffer:sb.spos offset:0u atIndex:0];
            [e1 setBuffer:sb.sFi offset:0u atIndex:1];
            [e1 setBuffer:sb.cstart offset:0u atIndex:2];
            [e1 setBuffer:sb.dummy offset:0u atIndex:3];
            [e1 setBuffer:sb.rho_c offset:0u atIndex:4];
            [e1 setBuffer:sb.emb_c offset:0u atIndex:5];
            [e1 setBuffer:sb.st_buf offset:0u atIndex:6];
            [e1 setBytes:&p length:sizeof p atIndex:7];
            [e1 dispatchThreadgroups:MTLSizeMake(p.num_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
            [e1 endEncoding];
            uint64_t sig1 = 0ull;
            if (!want_ts) {
                sig1 = ++ctx->signal;
                [cb1 encodeSignalEvent:ctx->event value:sig1];
            }
            [cb1 commit];
            uint64_t tc1 = bm_cpu_now_ns();
            bm_status cst1 = bm_mat_eam_pass1_range_cpu(
                desc, (float *)sb.spos.contents, (float *)sb.sFi.contents,
                (const uint32_t *)sb.cstart.contents,
                (const float *)sb.rho_c.contents,
                (const float *)sb.emb_c.contents, nx, ny, nz, split,
                desc->n_atoms, nt);
            uint64_t cns1 = bm_cpu_now_ns() - tc1;
            double gns1 = 0.0;
            bm_status gst1 = BM_OK;
            if (want_ts) {
                [cb1 waitUntilCompleted];
                if (cb1.status != MTLCommandBufferStatusCompleted)
                    gst1 = BM_ERR_GPU;
                else {
                    CFTimeInterval gs = cb1.GPUStartTime, ge = cb1.GPUEndTime;
                    gns1 = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else {
                gst1 = wait_event_spin(ctx, sig1);
                if (gst1 != BM_OK) [cb1 waitUntilCompleted];
                else if (cb1.status == MTLCommandBufferStatusError)
                    gst1 = BM_ERR_GPU;
            }
            uint32_t fl1 = *(const uint32_t *)sb.st_buf.contents;
            if (gst1 == BM_OK) gst1 = flags_status(fl1);
            st = merge_err(gst1, cst1);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            // Pass 2 concurrent: GPU [0, split), CPU [split, N) into disjoint sfe[]
            id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> e2 =
                cb2 ? [cb2 computeCommandEncoder] : nil;
            if (e2 == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            [e2 setComputePipelineState:ctx->cache->pso[K_EAM_PASS2]];
            [e2 setBuffer:sb.spos offset:0u atIndex:0];
            [e2 setBuffer:sb.sFi offset:0u atIndex:1];
            [e2 setBuffer:sb.dummy offset:0u atIndex:2];
            [e2 setBuffer:sb.cstart offset:0u atIndex:3];
            [e2 setBuffer:sb.dummy offset:0u atIndex:4];
            [e2 setBuffer:sb.phi_c offset:0u atIndex:5];
            [e2 setBuffer:sb.rho_c offset:0u atIndex:6];
            [e2 setBuffer:sb.dummy offset:0u atIndex:7];
            [e2 setBuffer:sb.dummy offset:0u atIndex:8];
            [e2 setBuffer:sb.sfe offset:0u atIndex:9];
            [e2 setBuffer:sb.tg_vir offset:0u atIndex:10];
            [e2 setBuffer:sb.st_buf offset:0u atIndex:11];
            [e2 setBytes:&p length:sizeof p atIndex:12];
            [e2 dispatchThreadgroups:MTLSizeMake(p.num_tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
            if (want_v) {
                [e2 setComputePipelineState:ctx->cache->pso[K_EAM_VIRIAL_RED]];
                [e2 setBuffer:sb.tg_vir offset:0u atIndex:0];
                [e2 setBuffer:sb.vir_sh offset:0u atIndex:1];
                [e2 setBuffer:sb.st_buf offset:0u atIndex:2];
                [e2 setBytes:&p length:sizeof p atIndex:3];
                [e2 dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
            }
            [e2 endEncoding];
            uint64_t sig2 = 0ull;
            if (!want_ts) {
                sig2 = ++ctx->signal;
                [cb2 encodeSignalEvent:ctx->event value:sig2];
            }
            [cb2 commit];
            uint64_t tc2 = bm_cpu_now_ns();
            double cvir[6] = {0};
            bm_status cst2 = bm_mat_eam_pass2_range_cpu(
                desc, (const float *)sb.spos.contents,
                (const float *)sb.sFi.contents,
                (const uint32_t *)sb.cstart.contents,
                (const float *)sb.phi_c.contents,
                (const float *)sb.rho_c.contents, nx, ny, nz, split,
                desc->n_atoms, (float *)sb.sfe.contents, want_v ? cvir : NULL,
                nt);
            uint64_t cns2 = bm_cpu_now_ns() - tc2;
            double gns2 = 0.0;
            bm_status gst2 = BM_OK;
            if (want_ts) {
                [cb2 waitUntilCompleted];
                if (cb2.status != MTLCommandBufferStatusCompleted)
                    gst2 = BM_ERR_GPU;
                else {
                    CFTimeInterval gs = cb2.GPUStartTime, ge = cb2.GPUEndTime;
                    gns2 = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else {
                gst2 = wait_event_spin(ctx, sig2);
                if (gst2 != BM_OK) [cb2 waitUntilCompleted];
                else if (cb2.status == MTLCommandBufferStatusError)
                    gst2 = BM_ERR_GPU;
            }
            uint32_t fl2 = *(const uint32_t *)sb.st_buf.contents;
            if (gst2 == BM_OK) gst2 = flags_status(fl2);
            st = merge_err(gst2, cst2);
            double tvir[6] = {0};
            if (st == BM_OK) {
                bm_mat_eam_scatter_cpu((const float *)sb.sfe.contents, sorig,
                                       (float *)fo_b.contents,
                                       (float *)eo_b.contents, desc->n_atoms,
                                       nt);
                if (want_v) {
                    const float *gvp = (const float *)sb.vir_sh.contents;
                    for (int m = 0; m < 6; m++) {
                        tvir[m] = (double)gvp[m] + cvir[m];
                        if (vo_b != nil) {
                            float vf = (float)tvir[m];
                            if (!isfinite(vf)) st = BM_ERR_NONFINITE;
                            ((float *)vo_b.contents)[m] = vf;
                        }
                    }
                }
            }
            const uint64_t wns = bm_cpu_now_ns() - tw0;
            if (st == BM_OK) {
                hetero_record_split(ctx, MAT_OP_EAM, hkey, work,
                                    (double)split / (double)N,
                                    (uint64_t)(gns1 + gns2), cns1 + cns2, wns,
                                    want_ts);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st == BM_OK && info != NULL) {
                eam_fill_host_info(desc, (const float *)fo_b.contents,
                                   (const float *)eo_b.contents, tvir, split,
                                   N - split, gns1 + gns2, info);
            }
            return st;
        }

        // Pure GPU path (handles private and shared buffers).
        pthread_mutex_lock(&ctx->lock);
        eam_sc_b sb;
        uint32_t nx = 1u, ny = 1u, nz = 1u;
        if (!eam_prep_scratch(ctx->sync_sc, ctx->dev, desc, 0, &nx, &ny, &nz,
                              &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        eam_encode_full_gpu(enc, ctx->cache, &sb, desc, nx, ny, nz, pos_b, 0u,
                            phi_b, 0u, rho_b, 0u, emb_b, 0u, fo_b, 0u, eo_b, 0u,
                            vo_b, 0u, info != NULL,
                            info != NULL ? sb.sum_sh : nil, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        uint32_t fl = *(const uint32_t *)sb.st_buf.contents;
        double vir[6] = {0};
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        if (info != NULL) {
            const float *vp = (const float *)sb.vir_sh.contents;
            for (int m = 0; m < 6; m++) vir[m] = vp[m];
            s0 = ((const float *)sb.sum_sh.contents)[0];
            s1 = ((const float *)sb.sum_sh.contents)[1];
            s2 = ((const float *)sb.sum_sh.contents)[2];
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK) st = flags_status(fl);
        if (st == BM_OK && info != NULL) {
            if (!any_priv) {
                eam_fill_host_info(desc, (const float *)fo_b.contents,
                                   (const float *)eo_b.contents, vir, N, 0ull,
                                   gns, info);
            } else {
                memset(info, 0, sizeof *info);
                info->gpu_items = N;
                info->gpu_ns = gns;
                info->output_rms = s0;
                info->output_peak = s1;
                info->total_energy = (double)s2 * (double)N;
                for (int m = 0; m < 6; m++) info->virial[m] = vir[m];
            }
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// Pillar 6: Isotropic Debye Scattering Powder XRD (GPU / Encode / HETERO)
// ---------------------------------------------------------------------------

typedef struct xrd_sc_b {
    id<MTLBuffer> st_buf, dummy, sum_sh, sp_cnt, g_lo, g_hi;
} xrd_sc_b;

static int xrd_prep_scratch(BmMatScratch *sc, id<MTLDevice> dev,
                            const bm_mat_xrd_desc *d, int shared_hist,
                            xrd_sc_b *out)
{
    const uint32_t nb = d->n_bins == 0u ? 4096u : d->n_bins;
    const uint32_t n_pairs = (d->n_species * (d->n_species + 1u)) / 2u;
    const uint64_t h_b = (d->method == BM_MAT_XRD_HIST)
                             ? ((uint64_t)n_pairs * ((uint64_t)nb + 1ull) * 4ull)
                             : 64ull;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, h_b) || !scratch_add(&tot, h_b)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, MSC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, MSC_S_DUMMY, 64ull);
    out->sum_sh = ensure_sh(sc, dev, MSC_S_0, 64ull);
    out->sp_cnt = ensure_priv(sc, dev, MSC_P_0, 64ull);
    if (shared_hist) {
        out->g_lo = ensure_sh(sc, dev, MSC_S_1, h_b);
        out->g_hi = ensure_sh(sc, dev, MSC_S_2, h_b);
    } else {
        out->g_lo = ensure_priv(sc, dev, MSC_P_1, h_b);
        out->g_hi = ensure_priv(sc, dev, MSC_P_2, h_b);
    }
    return out->st_buf && out->dummy && out->sum_sh && out->sp_cnt &&
           out->g_lo && out->g_hi;
}

static void xrd_fill_params(const bm_mat_xrd_desc *d, uint32_t q_lo,
                            uint32_t q_hi, uint32_t row_lo, uint32_t row_hi,
                            int has_sp, mat_xrd_p *p)
{
    const uint32_t nb = d->n_bins == 0u ? 4096u : d->n_bins;
    memset(p, 0, sizeof *p);
    p->n_atoms = d->n_atoms;
    p->n_species = d->n_species;
    p->n_q = d->n_q;
    p->n_bins = nb;
    p->n_pairs = (d->n_species * (d->n_species + 1u)) / 2u;
    p->q_lo = q_lo;
    p->q_hi = q_hi;
    p->row_lo = row_lo;
    p->row_hi = row_hi;
    p->n_strips = row_hi > row_lo ? div_up_u32(row_hi - row_lo, 32u) : 0u;
    p->has_sp = has_sp ? 1u : 0u;
    p->r_max = d->r_max;
    p->inv_dr = d->r_max > 0.0f ? ((float)nb / d->r_max) : 0.0f;
    p->dr = d->r_max > 0.0f ? (d->r_max / (float)nb) : 0.0f;
}

static void xrd_encode_core(
    id<MTLComputeCommandEncoder> enc, mat_gpu_cache *c, const xrd_sc_b *sb,
    const bm_mat_xrd_desc *d, int do_val, uint32_t q_lo, uint32_t q_hi,
    uint32_t row_lo, uint32_t row_hi, int do_ft, id<MTLBuffer> pos_b,
    size_t pos_o, id<MTLBuffer> sp_b, size_t sp_o, id<MTLBuffer> ff_b,
    size_t ff_o, id<MTLBuffer> qv_b, size_t qv_o, id<MTLBuffer> out_b,
    size_t out_o, id<MTLBuffer> sum_b, size_t sum_o)
{
    mat_xrd_p p;
    xrd_fill_params(d, q_lo, q_hi, row_lo, row_hi, sp_b != nil, &p);
    enc_zero_u32(enc, c, sb->st_buf, 0u, 4u);
    if (do_val) {
        uint32_t vtgs = div_up_u32(d->n_atoms * 3u, MAT_TG);
        if (vtgs < div_up_u32(d->n_species * d->n_q, MAT_TG)) {
            vtgs = div_up_u32(d->n_species * d->n_q, MAT_TG);
        }
        if (vtgs > MAT_VAL_MAX_TGS) vtgs = MAT_VAL_MAX_TGS;
        if (vtgs == 0u) vtgs = 1u;
        [enc setComputePipelineState:c->pso[K_XRD_VAL]];
        [enc setBuffer:pos_b offset:pos_o atIndex:0];
        [enc setBuffer:(sp_b ? sp_b : sb->dummy) offset:(sp_b ? sp_o : 0u)
               atIndex:1];
        [enc setBuffer:ff_b offset:ff_o atIndex:2];
        [enc setBuffer:qv_b offset:qv_o atIndex:3];
        [enc setBuffer:sb->st_buf offset:0u atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(vtgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
    }
    if (do_ft) {
        enc_zero_u32(enc, c, sb->sp_cnt, 0u, d->n_species);
        [enc setComputePipelineState:c->pso[K_XRD_SP_COUNT]];
        [enc setBuffer:(sp_b ? sp_b : sb->dummy) offset:(sp_b ? sp_o : 0u)
               atIndex:0];
        [enc setBuffer:sb->sp_cnt offset:0u atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(
                                      sp_b ? div_up_u32(d->n_atoms, MAT_TG) : 1u,
                                      1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(sp_b ? MAT_TG : 1u, 1u, 1u)];
    }

    if (d->method == BM_MAT_XRD_DIRECT) {
        const uint32_t qspan = q_hi > q_lo ? (q_hi - q_lo) : 0u;
        if (qspan > 0u) {
            [enc setComputePipelineState:c->pso[K_XRD_DIRECT]];
            [enc setBuffer:pos_b offset:pos_o atIndex:0];
            [enc setBuffer:(sp_b ? sp_b : sb->dummy) offset:(sp_b ? sp_o : 0u)
                   atIndex:1];
            [enc setBuffer:ff_b offset:ff_o atIndex:2];
            [enc setBuffer:qv_b offset:qv_o atIndex:3];
            [enc setBuffer:sb->sp_cnt offset:0u atIndex:4];
            [enc setBuffer:out_b offset:out_o atIndex:5];
            [enc setBuffer:sb->st_buf offset:0u atIndex:6];
            [enc setBytes:&p length:sizeof p atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(qspan, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
        }
    } else {
        const uint32_t hlen = p.n_pairs * (p.n_bins + 1u);
        enc_zero_u32(enc, c, sb->g_lo, 0u, hlen);
        enc_zero_u32(enc, c, sb->g_hi, 0u, hlen);
        if (p.n_strips > 0u && d->n_atoms > 1u) {
            const uint32_t pair_tgs = div_up_u32(p.n_strips, 2u);
            if (hlen <= 7680u) {
                NSUInteger sm_b = ((NSUInteger)hlen * 4u + 15u) & ~(NSUInteger)15u;
                [enc setComputePipelineState:c->pso[K_XRD_HIST_SRAM]];
                [enc setBuffer:pos_b offset:pos_o atIndex:0];
                [enc setBuffer:(sp_b ? sp_b : sb->dummy)
                        offset:(sp_b ? sp_o : 0u)
                       atIndex:1];
                [enc setBuffer:sb->g_lo offset:0u atIndex:2];
                [enc setBuffer:sb->g_hi offset:0u atIndex:3];
                [enc setBytes:&p length:sizeof p atIndex:4];
                [enc setThreadgroupMemoryLength:sm_b atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(pair_tgs, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
            } else {
                [enc setComputePipelineState:c->pso[K_XRD_HIST_GLOBAL]];
                [enc setBuffer:pos_b offset:pos_o atIndex:0];
                [enc setBuffer:(sp_b ? sp_b : sb->dummy)
                        offset:(sp_b ? sp_o : 0u)
                       atIndex:1];
                [enc setBuffer:sb->g_lo offset:0u atIndex:2];
                [enc setBuffer:sb->g_hi offset:0u atIndex:3];
                [enc setBytes:&p length:sizeof p atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(pair_tgs, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
            }
        }
        if (do_ft && q_hi > q_lo) {
            [enc setComputePipelineState:c->pso[K_XRD_HIST_FT]];
            [enc setBuffer:sb->g_lo offset:0u atIndex:0];
            [enc setBuffer:sb->g_hi offset:0u atIndex:1];
            [enc setBuffer:sb->sp_cnt offset:0u atIndex:2];
            [enc setBuffer:ff_b offset:ff_o atIndex:3];
            [enc setBuffer:qv_b offset:qv_o atIndex:4];
            [enc setBuffer:out_b offset:out_o atIndex:5];
            [enc setBuffer:sb->st_buf offset:0u atIndex:6];
            [enc setBytes:&p length:sizeof p atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(q_hi - q_lo, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(MAT_TG, 1u, 1u)];
        }
    }
    if (sum_b != nil) {
        mat_sum_p sp = {d->n_q, d->n_q, 1u, 0u};
        enc_summary(enc, c, sb->dummy, out_b, out_o, out_b, out_o, sb->st_buf,
                    sum_b, sum_o, sp);
    }
}

bm_status bm_gpu_mat_debye_xrd_f32_encode(
    bm_gpu_mat *ctx, void *cb_ptr, const bm_mat_xrd_desc *desc, void *pos_buf,
    size_t pos_off, void *species_buf, size_t species_off,
    void *form_factors_buf, size_t form_factors_off, void *q_vals_buf,
    size_t q_vals_off, void *intensity_out_buf, size_t intensity_out_off,
    void *summary_buf, size_t summary_off)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_mat_xrd_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> pos_b = (__bridge id<MTLBuffer>)pos_buf;
        id<MTLBuffer> sp_b = (__bridge id<MTLBuffer>)species_buf;
        id<MTLBuffer> ff_b = (__bridge id<MTLBuffer>)form_factors_buf;
        id<MTLBuffer> qv_b = (__bridge id<MTLBuffer>)q_vals_buf;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)intensity_out_buf;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary_buf;
        if (desc->n_species > 1u && sp_b == nil) return BM_ERR_ARG;
        const uint64_t pos_len = (uint64_t)desc->n_atoms * 12ull;
        const uint64_t sp_len =
            sp_b != nil ? ((uint64_t)desc->n_atoms * 4ull) : 0ull;
        const uint64_t ff_len =
            (uint64_t)desc->n_species * desc->n_q * 4ull;
        const uint64_t q_len = (uint64_t)desc->n_q * 4ull;
        if (!check_range(pos_b, ctx->dev, pos_off, pos_len) ||
            !check_range(ff_b, ctx->dev, form_factors_off, ff_len) ||
            !check_range(qv_b, ctx->dev, q_vals_off, q_len) ||
            !check_range(out_b, ctx->dev, intensity_out_off, q_len)) {
            return BM_ERR_ARG;
        }
        if (sp_b != nil && !check_range(sp_b, ctx->dev, species_off, sp_len)) {
            return BM_ERR_ARG;
        }
        if (sum_b != nil && !check_range(sum_b, ctx->dev, summary_off, 16ull)) {
            return BM_ERR_ARG;
        }
        mat_mtl_range outs[2] = {
            {out_b, intensity_out_off, q_len},
            {sum_b, summary_off, sum_b != nil ? 16ull : 0ull}};
        mat_mtl_range ins[4] = {{pos_b, pos_off, pos_len},
                                {sp_b, species_off, sp_len},
                                {ff_b, form_factors_off, ff_len},
                                {qv_b, q_vals_off, q_len}};
        if (check_mtl_overlaps(outs, 2u, ins, 4u)) return BM_ERR_ARG;

        BmMatScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        xrd_sc_b sb;
        if (!xrd_prep_scratch(sc, ctx->dev, desc, 0, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        xrd_encode_core(enc, ctx->cache, &sb, desc, 1, 0u, desc->n_q, 0u,
                        desc->n_atoms, 1, pos_b, pos_off, sp_b, species_off,
                        ff_b, form_factors_off, qv_b, q_vals_off, out_b,
                        intensity_out_off, sum_b, summary_off);
        [enc endEncoding];
        sc.doneSig += 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

static void xrd_fill_host_info(const bm_mat_xrd_desc *d, const float *io,
                               uint64_t g_it, uint64_t c_it, double gns,
                               bm_mat_info *info)
{
    memset(info, 0, sizeof *info);
    info->gpu_items = g_it;
    info->cpu_items = c_it;
    info->gpu_ns = gns;
    host_vec_stats(io, d->n_q, &info->output_rms, &info->output_peak);
    double pk = -DBL_MAX;
    for (uint32_t k = 0u; k < d->n_q; k++) {
        if ((double)io[k] > pk) pk = (double)io[k];
    }
    info->peak_intensity = pk;
    info->zero_q_intensity = (double)io[0];
}

bm_status bm_gpu_mat_debye_xrd_f32(bm_gpu_mat *ctx, const bm_mat_xrd_desc *desc,
                                   void *pos_buf, void *species_buf,
                                   void *form_factors_buf, void *q_vals_buf,
                                   void *intensity_out_buf,
                                   const bm_mat_params *params,
                                   bm_mat_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mat_xrd_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_mat_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> pos_b = (__bridge id<MTLBuffer>)pos_buf;
        id<MTLBuffer> sp_b = (__bridge id<MTLBuffer>)species_buf;
        id<MTLBuffer> ff_b = (__bridge id<MTLBuffer>)form_factors_buf;
        id<MTLBuffer> qv_b = (__bridge id<MTLBuffer>)q_vals_buf;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)intensity_out_buf;
        if (desc->n_species > 1u && sp_b == nil) return BM_ERR_ARG;
        const uint64_t pos_len = (uint64_t)desc->n_atoms * 12ull;
        const uint64_t sp_len =
            sp_b != nil ? ((uint64_t)desc->n_atoms * 4ull) : 0ull;
        const uint64_t ff_len =
            (uint64_t)desc->n_species * desc->n_q * 4ull;
        const uint64_t q_len = (uint64_t)desc->n_q * 4ull;
        if (!check_range(pos_b, ctx->dev, 0u, pos_len) ||
            !check_range(ff_b, ctx->dev, 0u, ff_len) ||
            !check_range(qv_b, ctx->dev, 0u, q_len) ||
            !check_range(out_b, ctx->dev, 0u, q_len)) {
            return BM_ERR_ARG;
        }
        if (sp_b != nil && !check_range(sp_b, ctx->dev, 0u, sp_len)) {
            return BM_ERR_ARG;
        }
        mat_mtl_range outs[1] = {{out_b, 0u, q_len}};
        mat_mtl_range ins[4] = {{pos_b, 0u, pos_len},
                                {sp_b, 0u, sp_len},
                                {ff_b, 0u, ff_len},
                                {qv_b, 0u, q_len}};
        if (check_mtl_overlaps(outs, 1u, ins, 4u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(pos_b) || is_private_buf(ff_b) ||
                             is_private_buf(qv_b) || is_private_buf(out_b) ||
                             (sp_b != nil && is_private_buf(sp_b));
        bm_mat_mode eff = ctx->mode;
        if ((eff == BM_MAT_CPU || eff == BM_MAT_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const int can_split =
            (desc->method == BM_MAT_XRD_DIRECT) ? (desc->n_q > 32u)
                                                : (desc->n_atoms > 128u);
        // DIRECT costs n_atoms^2 * n_q pairwise sinc evaluations; HIST replaces
        // the q loop with a pair-distance histogram and a transform over
        // n_bins * n_q, so the two methods cross over at different sizes.
        const uint64_t pairs = (uint64_t)desc->n_atoms * desc->n_atoms;
        const uint64_t bins = desc->n_bins > 0u ? (uint64_t)desc->n_bins
                                                : 4096ull;
        const uint64_t auto_work =
            (desc->method == BM_MAT_XRD_DIRECT) ? pairs * desc->n_q
                                                : pairs + bins * desc->n_q;
        if (eff == BM_MAT_AUTO) {
            const uint64_t cut = (desc->method == BM_MAT_XRD_DIRECT)
                                     ? MAT_XRD_DIRECT_CPU_MAX_WORK
                                     : MAT_XRD_HIST_CPU_MAX_WORK;
            if (!any_priv && auto_work < cut) {
                eff = BM_MAT_CPU;
            } else {
                eff = (!any_priv && can_split && desc->n_atoms >= 2048u)
                          ? BM_MAT_HETERO
                          : BM_MAT_GPU;
            }
        }
        if (eff == BM_MAT_HETERO && !can_split) eff = BM_MAT_GPU;
        if (eff == BM_MAT_CPU) {
            return bm_cpu_mat_debye_xrd_f32(
                desc, (const float *)pos_b.contents,
                sp_b ? (const uint32_t *)sp_b.contents : NULL,
                (const float *)ff_b.contents, (const float *)qv_b.contents,
                (float *)out_b.contents, params, info);
        }

        const uint64_t hkey = mix_key(desc->n_atoms, desc->n_q, desc->n_species,
                                      (uint64_t)desc->method << 16 |
                                          desc->n_bins);
        const double work = (double)desc->n_atoms * (double)desc->n_atoms;
        const uint32_t nt =
            resolve_threads(params, (uint64_t)desc->n_atoms * desc->n_atoms);

        if (eff == BM_MAT_HETERO) {
            pthread_mutex_lock(&ctx->lock);
            double frac = 0.0;
            const int path = hetero_select_path(ctx, MAT_OP_XRD, hkey, &frac);
            const int want_ts =
                (info != NULL) || hetero_want_cal_wait(ctx, MAT_OP_XRD, hkey);
            if (path == 1) {
                pthread_mutex_unlock(&ctx->lock);
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_mat_debye_xrd_f32(
                    desc, (const float *)pos_b.contents,
                    sp_b ? (const uint32_t *)sp_b.contents : NULL,
                    (const float *)ff_b.contents, (const float *)qv_b.contents,
                    (float *)out_b.contents, params, info);
                uint64_t cns = bm_cpu_now_ns() - t0;
                pthread_mutex_lock(&ctx->lock);
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, MAT_OP_XRD, hkey, work, cns);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            if (path == 2) {
                xrd_sc_b sb;
                if (!xrd_prep_scratch(ctx->sync_sc, ctx->dev, desc, 0, &sb)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb ? [cb computeCommandEncoder] : nil;
                if (enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                xrd_encode_core(enc, ctx->cache, &sb, desc, 1, 0u, desc->n_q,
                                0u, desc->n_atoms, 1, pos_b, 0u, sp_b, 0u, ff_b,
                                0u, qv_b, 0u, out_b, 0u, nil, 0u);
                [enc endEncoding];
                uint64_t t0 = bm_cpu_now_ns();
                double gns = 0.0;
                st = commit_and_wait_locked(ctx, cb, want_ts, &gns);
                uint64_t wns = bm_cpu_now_ns() - t0;
                uint32_t fl = *(const uint32_t *)sb.st_buf.contents;
                if (st == BM_OK) st = flags_status(fl);
                if (st == BM_OK) {
                    hetero_record_gpu_only(ctx, MAT_OP_XRD, hkey, work, wns);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (st == BM_OK && info != NULL) {
                    xrd_fill_host_info(desc, (const float *)out_b.contents,
                                       desc->n_q, 0ull, gns, info);
                }
                return st;
            }

            if (desc->method == BM_MAT_XRD_DIRECT) {
                st = bm_mat_validate_xrd(
                    desc, (const float *)pos_b.contents,
                    sp_b ? (const uint32_t *)sp_b.contents : NULL,
                    (const float *)ff_b.contents, (const float *)qv_b.contents);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint32_t q_split =
                    (uint32_t)choose_gpu_items(desc->n_q, frac, 32ull);
                const uint32_t gq = q_split == 0u ? desc->n_q : q_split;
                xrd_sc_b sb;
                if (!xrd_prep_scratch(ctx->sync_sc, ctx->dev, desc, 0, &sb)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb ? [cb computeCommandEncoder] : nil;
                if (enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                xrd_encode_core(enc, ctx->cache, &sb, desc, 0, 0u, gq, 0u,
                                desc->n_atoms, 1, pos_b, 0u, sp_b, 0u, ff_b, 0u,
                                qv_b, 0u, out_b, 0u, nil, 0u);
                [enc endEncoding];
                const uint64_t tw0 = bm_cpu_now_ns();
                uint64_t sig = 0ull;
                if (!want_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                uint64_t cns = 0ull;
                bm_status cst = BM_OK;
                if (gq < desc->n_q) {
                    uint64_t tc0 = bm_cpu_now_ns();
                    cst = bm_mat_cpu_xrd_direct_range(
                        desc, (const float *)pos_b.contents,
                        sp_b ? (const uint32_t *)sp_b.contents : NULL,
                        (const float *)ff_b.contents,
                        (const float *)qv_b.contents, gq, desc->n_q,
                        (float *)out_b.contents, nt);
                    cns = bm_cpu_now_ns() - tc0;
                }
                double gns = 0.0;
                bm_status gst = BM_OK;
                if (want_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted)
                        gst = BM_ERR_GPU;
                    else {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst != BM_OK) [cb waitUntilCompleted];
                    else if (cb.status == MTLCommandBufferStatusError)
                        gst = BM_ERR_GPU;
                }
                const uint64_t wns = bm_cpu_now_ns() - tw0;
                uint32_t fl = *(const uint32_t *)sb.st_buf.contents;
                if (gst == BM_OK) gst = flags_status(fl);
                st = merge_err(gst, cst);
                if (st == BM_OK) {
                    if (gq == desc->n_q) {
                        hetero_record_gpu_only(ctx, MAT_OP_XRD, hkey, work,
                                               wns);
                    } else {
                        hetero_record_split(ctx, MAT_OP_XRD, hkey, work,
                                            (double)gq / (double)desc->n_q,
                                            (uint64_t)gns, cns, wns, want_ts);
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                if (st == BM_OK && info != NULL) {
                    xrd_fill_host_info(desc, (const float *)out_b.contents, gq,
                                       desc->n_q - gq, gns, info);
                }
                return st;
            }

            // HIST HETERO: exact equal-pair triangular row split into disjoint histograms!
            const uint32_t N = desc->n_atoms;
            double cf = frac;
            if (cf < 0.01) cf = 0.01;
            if (cf > 0.99) cf = 0.99;
            uint32_t r_split =
                (uint32_t)floor((double)N * (1.0 - sqrt(1.0 - cf)) / 32.0 +
                                0.5) *
                32u;
            if (r_split < 32u) r_split = 32u;
            if (r_split + 32u > N) r_split = ((N - 1u) / 32u) * 32u;
            if (r_split == 0u || r_split >= N) r_split = N / 2u;

            const uint32_t nb = desc->n_bins == 0u ? 4096u : desc->n_bins;
            const uint32_t n_pairs =
                (desc->n_species * (desc->n_species + 1u)) / 2u;
            const size_t hlen = (size_t)n_pairs * ((size_t)nb + 1u);

            xrd_sc_b sb;
            if (!xrd_prep_scratch(ctx->sync_sc, ctx->dev, desc, 1, &sb)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            uint64_t *cpu_h = (uint64_t *)malloc(hlen * sizeof(uint64_t));
            if (cpu_h == NULL) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                free(cpu_h);
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            xrd_encode_core(enc, ctx->cache, &sb, desc, 1, 0u, desc->n_q, 0u,
                            r_split, 0, pos_b, 0u, sp_b, 0u, ff_b, 0u, qv_b, 0u,
                            out_b, 0u, nil, 0u);
            [enc endEncoding];
            const uint64_t tw0 = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!want_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];
            const uint64_t tc0 = bm_cpu_now_ns();
            bm_status cst = bm_mat_cpu_xrd_hist_rows(
                desc, (const float *)pos_b.contents,
                sp_b ? (const uint32_t *)sp_b.contents : NULL, r_split, N,
                cpu_h, nt);
            const uint64_t cns = bm_cpu_now_ns() - tc0;
            double gns = 0.0;
            bm_status gst = BM_OK;
            if (want_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted)
                    gst = BM_ERR_GPU;
                else {
                    CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    gns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst != BM_OK) [cb waitUntilCompleted];
                else if (cb.status == MTLCommandBufferStatusError)
                    gst = BM_ERR_GPU;
            }
            uint32_t fl = *(const uint32_t *)sb.st_buf.contents;
            if (gst == BM_OK) gst = flags_status(fl);
            st = merge_err(gst, cst);
            if (st == BM_OK) {
                const uint32_t *glo = (const uint32_t *)sb.g_lo.contents;
                const uint32_t *ghi = (const uint32_t *)sb.g_hi.contents;
                for (size_t i = 0u; i < hlen; i++) {
                    cpu_h[i] +=
                        ((uint64_t)ghi[i] << 32) | (uint64_t)glo[i];
                }
                st = bm_mat_cpu_xrd_hist_to_iq(
                    desc, sp_b ? (const uint32_t *)sp_b.contents : NULL,
                    (const float *)ff_b.contents, (const float *)qv_b.contents,
                    cpu_h, (float *)out_b.contents, nt);
            }
            const uint64_t wns = bm_cpu_now_ns() - tw0;
            free(cpu_h);
            const double rem_r = (double)(N - r_split) / (double)N;
            const double f_used = 1.0 - rem_r * rem_r;
            if (st == BM_OK) {
                hetero_record_split(ctx, MAT_OP_XRD, hkey, work, f_used,
                                    (uint64_t)gns, cns, wns, want_ts);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st == BM_OK && info != NULL) {
                xrd_fill_host_info(desc, (const float *)out_b.contents, r_split,
                                   N - r_split, gns, info);
            }
            return st;
        }

        // Pure GPU path (handles private and shared buffers).
        pthread_mutex_lock(&ctx->lock);
        xrd_sc_b sb;
        if (!xrd_prep_scratch(ctx->sync_sc, ctx->dev, desc, 0, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        xrd_encode_core(enc, ctx->cache, &sb, desc, 1, 0u, desc->n_q, 0u,
                        desc->n_atoms, 1, pos_b, 0u, sp_b, 0u, ff_b, 0u, qv_b,
                        0u, out_b, 0u, info != NULL ? sb.sum_sh : nil, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        uint32_t fl = *(const uint32_t *)sb.st_buf.contents;
        float s0 = ((const float *)sb.sum_sh.contents)[0];
        float s1 = ((const float *)sb.sum_sh.contents)[1];
        float s2 = ((const float *)sb.sum_sh.contents)[2];
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK) st = flags_status(fl);
        if (st == BM_OK && info != NULL) {
            if (!any_priv) {
                xrd_fill_host_info(desc, (const float *)out_b.contents,
                                   desc->n_q, 0ull, gns, info);
            } else {
                memset(info, 0, sizeof *info);
                info->gpu_items = desc->n_q;
                info->gpu_ns = gns;
                info->output_rms = s0;
                info->output_peak = s1;
                info->peak_intensity = s2;
            }
        }
        return st;
    }
}
