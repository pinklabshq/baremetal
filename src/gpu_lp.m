// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/lp.h>
#include <baremetal/timing.h>

// Hidden CPU range helpers from src/cpu_lp.c for BM_LP_HETERO.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_lp_equil_scale_range_f32(uint32_t m, uint32_t n, uint32_t nnz,
                                const uint32_t *a_row_ptr,
                                const uint32_t *a_col_idx, const float *a_val,
                                const float *dr, const float *dc,
                                float *a_scaled_out, uint32_t row_start,
                                uint32_t row_end, float min_norm,
                                uint32_t threads, double *rmin_out,
                                double *rmax_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_lp_equil_sweep_range_f32(const uint32_t *a_row_ptr,
                                const uint32_t *a_col_idx, const float *a_val,
                                const float *dr, const float *dc,
                                float *r_norm_out, float *c_norm_out,
                                uint32_t m, uint32_t n, uint32_t row_start,
                                uint32_t row_end, int is_l1, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_lp_cone_range_f32(
    const bm_lp_cone_desc *desc, const uint32_t *cone_types,
    const uint32_t *cone_offsets, const float *z_in, const float *box_l,
    const float *box_u, float *x_out, uint32_t c_start, uint32_t c_end,
    uint32_t threads, int need_stats, double *max_abs_out, double *l2_out,
    double *l2_diff_out);

__attribute__((visibility("hidden"))) bm_status bm_cpu_lp_pdlp_batch_range_f32(
    const bm_lp_pdlp_desc *desc, const uint32_t *a_row_ptr,
    const uint32_t *a_col_idx, const float *a_val, const uint32_t *at_row_ptr,
    const uint32_t *at_col_idx, const float *at_val, const float *c,
    const float *l_c, const float *u_c, const float *l_x, const float *u_x,
    float *x_io, float *y_io, uint32_t b_start, uint32_t b_end,
    uint32_t threads, int validate_shared, bm_lp_pdlp_info *info_out);

__attribute__((visibility("hidden"))) bm_status bm_cpu_lp_qp_batch_range_f32(
    const bm_lp_qp_desc *desc, const uint32_t *p_row_ptr,
    const uint32_t *p_col_idx, const float *p_val, const uint32_t *a_row_ptr,
    const uint32_t *a_col_idx, const float *a_val, const uint32_t *at_row_ptr,
    const uint32_t *at_col_idx, const float *at_val, const float *q,
    const float *l, const float *u, float *x_io, float *z_io, float *y_io,
    uint32_t b_start, uint32_t b_end, uint32_t threads, int validate_shared,
    bm_lp_qp_info *info_out);

#define LP_SPIN_TIMEOUT_NS 60000000000ull
#define LP_AUTO_MIN_GPU_WORK 200000.0
#define LP_HETERO_CAL_CALLS 4u
#define LP_HETERO_RATE_WEIGHT 0.5
#define LP_HETERO_SNAP_RATIO 1.35
#define LP_HETERO_OH_CAP_NS 2000000ull
#define LP_HETERO_HYSTERESIS 0.015
#define LP_HETERO_MIN_FRAC 0.15
#define LP_HETERO_MAX_FRAC 0.96
#define LP_RED_MAX_TG_SINGLE 256u
#define LP_RED_MAX_TG_BATCH 16u
#define LP_CONE_SMALL_MAX_DIM 128u
#define LP_MAX_LARGE_CONES 4096u

enum {
    LP_OP_EQUIL = 0,
    LP_OP_PDLP = 1,
    LP_OP_QP = 2,
    LP_OP_CONE = 3,
    LP_OP_SOCP = 4,
    LP_OP_COUNT = 5
};

enum { LP_PATH_CPU = 0, LP_PATH_GPU = 1, LP_PATH_SPLIT = 2 };

// Shared 64-byte global GPU state block (mirrors MSL LpGlobalState).
typedef struct gpu_lp_global {
    uint32_t err;          // bit 0: NONFINITE, bit 1: RANGE
    uint32_t any_active;   // active flag for indirect exit
    uint32_t n_large;      // count of cones with dim > LP_CONE_SMALL_MAX_DIM
    uint32_t max_bits[3];  // canonical non-neg float maxes
    uint32_t min_bits[4];  // canonical non-neg float mins
    uint32_t sum_bits[2];  // scaled squared norms
    uint32_t scale_bits[2];// scaling factors for overflow-proof L2
    float spec_norm;       // power-iteration ||A||_2 estimate
    uint32_t pad0;
} gpu_lp_global;

_Static_assert(sizeof(gpu_lp_global) == 64u, "gpu_lp_global must be 64 bytes");

// Per-scenario PDLP/SOCP GPU state (128 bytes, mirrors MSL LpIterState).
typedef struct gpu_lp_iter_state {
    float eta;
    float omega;
    float last_eta;
    float avg_w;
    float kkt_at_rst;
    float kkt_prev;
    float b_inf;
    float c_inf;
    float b_l2;
    float c_l2;
    float p_obj;
    float d_obj;
    float rel_p;
    float rel_d;
    float rel_gap;
    float comp_slack;
    uint32_t slot;
    uint32_t accepted;
    uint32_t iters;
    uint32_t steps_since_rst;
    uint32_t restarts;
    uint32_t status;      // bm_lp_solve_status
    uint32_t converged;   // 0=running, 1=optimal, 2=numerical, 3=pinf, 4=dinf
    uint32_t use_avg_win;
    uint32_t do_restart;
    uint32_t cg_done;     // for QP inner CG: 0=running, 1=converged, 2=breakdown
    uint32_t cg_iters;    // total CG iters used
    float rho;            // QP current rho
    float cg_rz;          // QP CG r^T z
    float cg_alpha;       // QP CG step alpha
    float cg_beta;        // QP CG beta
    float cg_thresh;      // QP CG residual threshold
} gpu_lp_iter_state;

_Static_assert(sizeof(gpu_lp_iter_state) == 128u,
               "gpu_lp_iter_state must be 128 bytes");

// Host/MSL parameter structs (exact byte layout match).
typedef struct p_csr_val {
    uint32_t m;
    uint32_t n;
    uint32_t nnz;
    uint32_t pad0;
} p_csr_val;

typedef struct p_f32_val {
    uint32_t n;
    uint32_t pad0, pad1, pad2;
} p_f32_val;

typedef struct p_bnd_val {
    uint32_t n;
    uint32_t has_lo;
    uint32_t has_hi;
    uint32_t pad0;
} p_bnd_val;

typedef struct p_equil {
    uint32_t m;
    uint32_t n;
    uint32_t nnz;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t flags; // bit 0: is_l1, bit 1: capture_init, bit 2: has_a_scaled, bit 3: need_stats
    float min_norm;
    float max_scale;
    float inv_max_scale;
    uint32_t pad0, pad1, pad2;
} p_equil;

typedef struct p_cone {
    uint32_t n;
    uint32_t n_cones;
    uint32_t c_start;
    uint32_t c_end;
    uint32_t uniform_dim;
    uint32_t uniform_type;
    uint32_t has_bl;
    uint32_t has_bu;
    uint32_t allow_box;
    uint32_t dual_cone;
    uint32_t large_cap;
    uint32_t pad1;
} p_cone;

typedef struct p_pow {
    uint32_t m;
    uint32_t n;
    uint32_t nnz;
    uint32_t has_at;
    uint32_t ntg;
    uint32_t pad0, pad1, pad2;
} p_pow;

typedef struct p_pdlp {
    uint32_t m;
    uint32_t n;
    uint32_t nnz;
    uint32_t n_batch;
    uint32_t has_at;
    uint32_t has_lc, has_uc, has_lx, has_ux, has_y;
    uint32_t red_stride;
    uint32_t ntg_n;
    uint32_t ntg_m;
    uint32_t iter;
    uint32_t max_iters;
    uint32_t check_iv;
    uint32_t flags;
    float tol_p;
    float tol_d;
    float tol_g;
    float init_step;
    float init_weight;
    uint32_t pad0, pad1;
} p_pdlp;

typedef struct p_qp {
    uint32_t m;
    uint32_t n;
    uint32_t p_nnz;
    uint32_t a_nnz;
    uint32_t n_batch;
    uint32_t has_at;
    uint32_t has_l, has_u, has_z, has_y;
    uint32_t red_stride;
    uint32_t ntg_n;
    uint32_t ntg_m;
    uint32_t iter;
    uint32_t max_iters;
    uint32_t cg_max;
    uint32_t flags;
    float rho;
    float sigma;
    float alpha;
    float eps_abs;
    float eps_rel;
    float cg_tol;
    uint32_t pad0, pad1;
} p_qp;

typedef struct p_socp {
    uint32_t m;
    uint32_t n;
    uint32_t nnz;
    uint32_t n_cones;
    uint32_t has_at;
    uint32_t has_s, has_y;
    uint32_t red_stride;
    uint32_t ntg_n;
    uint32_t ntg_m;
    uint32_t ntg_c;
    uint32_t iter;
    uint32_t max_iters;
    uint32_t check_iv;
    uint32_t flags;
    uint32_t large_cap;
    float tol_p;
    float tol_d;
    float tol_g;
    float init_step;
    float init_weight;
    uint32_t pad0, pad1, pad2;
} p_socp;

typedef struct p_sum {
    uint32_t op;
    uint32_t n;
    uint32_t n_batch;
    uint32_t pad0;
} p_sum;

// ---------------------------------------------------------------------------
// Runtime-compiled Metal Shading Language Source (MTLMathModeSafe)
// Part 1: 48-bit Knuth TwoSum, validation, equilibration, cone projection,
//         and power iteration.
// ---------------------------------------------------------------------------

static const char k_lp_msl_part1[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "constant float LP_INV_SQRT2 = 0.70710678118654752440f;\n"
    "constant uint LP_CONE_SMALL_MAX = 128u;\n"
    "constant uint LP_MAX_LARGE = 4096u;\n"
    "\n"
    "struct LpGlobalState {\n"
    "    atomic_uint err;\n"
    "    atomic_uint any_active;\n"
    "    atomic_uint n_large;\n"
    "    atomic_uint max_bits[3];\n"
    "    atomic_uint min_bits[4];\n"
    "    atomic_uint sum_bits[2];\n"
    "    atomic_uint scale_bits[2];\n"
    "    float spec_norm;\n"
    "    uint pad0;\n"
    "};\n"
    "\n"
    "struct LpIterState {\n"
    "    float eta, omega, last_eta, avg_w;\n"
    "    float kkt_at_rst, kkt_prev;\n"
    "    float b_inf, c_inf, b_l2, c_l2;\n"
    "    float p_obj, d_obj, rel_p, rel_d, rel_gap, comp_slack;\n"
    "    uint slot, accepted, iters, steps_since_rst, restarts;\n"
    "    uint status, converged, use_avg_win, do_restart;\n"
    "    uint cg_done, cg_iters;\n"
    "    float rho, cg_rz, cg_alpha, cg_beta, cg_thresh;\n"
    "};\n"
    "\n"
    "struct IndArgs { uint x, y, z; };\n"
    "\n"
    "// 48-bit Knuth TwoSum compensated float2 arithmetic (MTLMathModeSafe).\n"
    "static inline float2 df_two_sum(float a, float b) {\n"
    "    float s = a + b;\n"
    "    float bb = s - a;\n"
    "    float e = (a - (s - bb)) + (b - bb);\n"
    "    return float2(s, e);\n"
    "}\n"
    "\n"
    "static inline float2 df_add(float2 a, float2 b) {\n"
    "    float2 s = df_two_sum(a.x, b.x);\n"
    "    float2 t = df_two_sum(a.y, b.y);\n"
    "    s.y += t.x;\n"
    "    s = df_two_sum(s.x, s.y);\n"
    "    s.y += t.y;\n"
    "    return df_two_sum(s.x, s.y);\n"
    "}\n"
    "\n"
    "static inline float2 df_add_f(float2 a, float b) {\n"
    "    float2 s = df_two_sum(a.x, b);\n"
    "    return df_two_sum(s.x, s.y + a.y);\n"
    "}\n"
    "\n"
    "static inline float2 simd_df_sum(float2 v) {\n"
    "    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
    "        float2 o = float2(simd_shuffle_down(v.x, off),\n"
    "                          simd_shuffle_down(v.y, off));\n"
    "        v = df_add(v, o);\n"
    "    }\n"
    "    return v;\n"
    "}\n"
    "\n"
    "static inline void atomic_max_nonneg(device atomic_uint *dst, float val) {\n"
    "    uint vb = (val == 0.0f) ? 0u : as_type<uint>(val);\n"
    "    if (vb > atomic_load_explicit(dst, memory_order_relaxed)) {\n"
    "        atomic_fetch_max_explicit(dst, vb, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void atomic_min_nonneg(device atomic_uint *dst, float val) {\n"
    "    uint vb = (val == 0.0f) ? 0u : as_type<uint>(val);\n"
    "    if (vb < atomic_load_explicit(dst, memory_order_relaxed)) {\n"
    "        atomic_fetch_min_explicit(dst, vb, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void atomic_add_f32(device atomic_uint *dst, float val) {\n"
    "    if (val == 0.0f) return;\n"
    "    uint cur = atomic_load_explicit(dst, memory_order_relaxed);\n"
    "    for (;;) {\n"
    "        float nxt = as_type<float>(cur) + val;\n"
    "        uint nb = (nxt == 0.0f) ? 0u : as_type<uint>(nxt);\n"
    "        if (atomic_compare_exchange_weak_explicit(\n"
    "                dst, &cur, nb, memory_order_relaxed,\n"
    "                memory_order_relaxed)) {\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline float det_seed_val(uint j) {\n"
    "    uint h = (j + 1u) * 2654435761u;\n"
    "    h ^= h >> 16;\n"
    "    return ((float)(h & 0xFFFFu) * (1.0f / 32768.0f)) - 0.875f;\n"
    "}\n"
    "\n"
    "kernel void lp_init_global(device LpGlobalState *g [[buffer(0)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    atomic_store_explicit(&g->err, 0u, memory_order_relaxed);\n"
    "    atomic_store_explicit(&g->any_active, 0u, memory_order_relaxed);\n"
    "    atomic_store_explicit(&g->n_large, 0u, memory_order_relaxed);\n"
    "    for (uint k = 0u; k < 3u; k++)\n"
    "        atomic_store_explicit(&g->max_bits[k], 0u, memory_order_relaxed);\n"
    "    uint fmax_u = as_type<uint>(FLT_MAX);\n"
    "    for (uint k = 0u; k < 4u; k++)\n"
    "        atomic_store_explicit(&g->min_bits[k], fmax_u, memory_order_relaxed);\n"
    "    atomic_store_explicit(&g->sum_bits[0], 0u, memory_order_relaxed);\n"
    "    atomic_store_explicit(&g->sum_bits[1], 0u, memory_order_relaxed);\n"
    "    atomic_store_explicit(&g->scale_bits[0], as_type<uint>(1.0f), memory_order_relaxed);\n"
    "    atomic_store_explicit(&g->scale_bits[1], as_type<uint>(1.0f), memory_order_relaxed);\n"
    "    g->spec_norm = 1.0f;\n"
    "}\n"
    "\n"
    "kernel void lp_zero_u32(device uint *buf [[buffer(0)]],\n"
    "                        constant uint &n [[buffer(1)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint gsz [[threads_per_grid]]) {\n"
    "    for (uint i = gid; i < n; i += gsz) buf[i] = 0u;\n"
    "}\n"
    "\n"
    "kernel void lp_zero_f32(device float *buf [[buffer(0)]],\n"
    "                        constant uint &n [[buffer(1)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint gsz [[threads_per_grid]]) {\n"
    "    for (uint i = gid; i < n; i += gsz) buf[i] = 0.0f;\n"
    "}\n"
    "\n"
    "// ---------------- Validation kernels ----------------\n"
    "struct CsrValP { uint m, n, nnz, pad0; };\n"
    "struct F32ValP { uint n, pad0, pad1, pad2; };\n"
    "struct BndValP { uint n, has_lo, has_hi, pad0; };\n"
    "\n"
    "kernel void lp_val_csr_rows(device const uint *rp [[buffer(0)]],\n"
    "                            device LpGlobalState *g [[buffer(1)]],\n"
    "                            constant CsrValP &P [[buffer(2)]],\n"
    "                            uint gid [[thread_position_in_grid]],\n"
    "                            uint gsz [[threads_per_grid]]) {\n"
    "    if (gid == 0u) {\n"
    "        if (rp[0] != 0u || rp[P.m] != P.nnz) {\n"
    "            atomic_fetch_or_explicit(&g->err, 2u, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "    uint le = 0u;\n"
    "    for (uint i = gid; i < P.m; i += gsz) {\n"
    "        if (rp[i] > rp[i + 1u]) { le = 2u; break; }\n"
    "    }\n"
    "    if (le != 0u) atomic_fetch_or_explicit(&g->err, le, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void lp_val_csr_nnz(device const uint *ci [[buffer(0)]],\n"
    "                           device const float *val [[buffer(1)]],\n"
    "                           device LpGlobalState *g [[buffer(2)]],\n"
    "                           constant CsrValP &P [[buffer(3)]],\n"
    "                           uint gid [[thread_position_in_grid]],\n"
    "                           uint gsz [[threads_per_grid]]) {\n"
    "    uint le = 0u;\n"
    "    for (uint p = gid; p < P.nnz; p += gsz) {\n"
    "        if (!isfinite(val[p])) { le |= 1u; break; }\n"
    "        if (ci[p] >= P.n) le |= 2u;\n"
    "    }\n"
    "    if (le != 0u) atomic_fetch_or_explicit(&g->err, le, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void lp_val_f32(device const float *a [[buffer(0)]],\n"
    "                       device LpGlobalState *g [[buffer(1)]],\n"
    "                       constant F32ValP &P [[buffer(2)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint gsz [[threads_per_grid]]) {\n"
    "    for (uint i = gid; i < P.n; i += gsz) {\n"
    "        if (!isfinite(a[i])) {\n"
    "            atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_val_bounds(device const float *lo [[buffer(0)]],\n"
    "                          device const float *hi [[buffer(1)]],\n"
    "                          device LpGlobalState *g [[buffer(2)]],\n"
    "                          constant BndValP &P [[buffer(3)]],\n"
    "                          uint gid [[thread_position_in_grid]],\n"
    "                          uint gsz [[threads_per_grid]]) {\n"
    "    uint le = 0u;\n"
    "    for (uint i = gid; i < P.n; i += gsz) {\n"
    "        float lv = P.has_lo != 0u ? lo[i] : -INFINITY;\n"
    "        float uv = P.has_hi != 0u ? hi[i] : INFINITY;\n"
    "        if (isnan(lv) || isnan(uv)) { le |= 1u; break; }\n"
    "        if ((isinf(lv) && lv > 0.0f) || (isinf(uv) && uv < 0.0f) || lv > uv) {\n"
    "            le |= 2u;\n"
    "        }\n"
    "    }\n"
    "    if (le != 0u) atomic_fetch_or_explicit(&g->err, le, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// ---------------- Pillar 1: Ruiz + Pock-Chambolle Equilibration ----------------\n"
    "struct EquilP {\n"
    "    uint m, n, nnz, row_start, row_end, flags;\n"
    "    float min_norm, max_scale, inv_max_scale;\n"
    "    uint pad0, pad1, pad2;\n"
    "};\n"
    "\n"
    "kernel void lp_equil_init(device float *dr [[buffer(0)]],\n"
    "                          device float *dc [[buffer(1)]],\n"
    "                          device uint *c_bits [[buffer(2)]],\n"
    "                          device LpGlobalState *g [[buffer(3)]],\n"
    "                          constant EquilP &P [[buffer(4)]],\n"
    "                          uint gid [[thread_position_in_grid]],\n"
    "                          uint gsz [[threads_per_grid]]) {\n"
    "    if (gid == 0u) {\n"
    "        atomic_store_explicit(&g->sum_bits[0], 0u, memory_order_relaxed);\n"
    "        atomic_store_explicit(&g->sum_bits[1], as_type<uint>(FLT_MAX), memory_order_relaxed);\n"
    "        atomic_store_explicit(&g->scale_bits[0], 0u, memory_order_relaxed);\n"
    "    }\n"
    "    uint mx = max(P.m, P.n);\n"
    "    for (uint i = gid; i < mx; i += gsz) {\n"
    "        if (i < P.m) dr[i] = 1.0f;\n"
    "        if (i < P.n) { dc[i] = 1.0f; c_bits[i] = 0u; }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_equil_sweep(device const uint *rp [[buffer(0)]],\n"
    "                           device const uint *ci [[buffer(1)]],\n"
    "                           device const float *val [[buffer(2)]],\n"
    "                           device const float *dr [[buffer(3)]],\n"
    "                           device const float *dc [[buffer(4)]],\n"
    "                           device float *r_norm [[buffer(5)]],\n"
    "                           device atomic_uint *c_bits [[buffer(6)]],\n"
    "                           device LpGlobalState *g [[buffer(7)]],\n"
    "                           constant EquilP &P [[buffer(8)]],\n"
    "                           uint gid [[thread_position_in_grid]],\n"
    "                           uint gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    bool is_l1 = (P.flags & 1u) != 0u;\n"
    "    bool cap_init = (P.flags & 2u) != 0u;\n"
    "    float lmin = FLT_MAX, lmax = 0.0f;\n"
    "    for (uint i = P.row_start + gid; i < P.row_end; i += gsz) {\n"
    "        float dri = dr[i];\n"
    "        uint ps = rp[i], pe = rp[i + 1u];\n"
    "        if (!is_l1) {\n"
    "            float rmax = 0.0f;\n"
    "            for (uint p = ps; p < pe; p++) {\n"
    "                uint j = ci[p];\n"
    "                float v = fabs(dri * val[p] * dc[j]);\n"
    "                if (!isfinite(v)) {\n"
    "                    atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "                    return;\n"
    "                }\n"
    "                rmax = max(rmax, v);\n"
    "                atomic_max_nonneg(&c_bits[j], v);\n"
    "            }\n"
    "            r_norm[i] = rmax;\n"
    "            if (cap_init && rmax > P.min_norm) {\n"
    "                lmin = min(lmin, rmax);\n"
    "                lmax = max(lmax, rmax);\n"
    "            }\n"
    "        } else {\n"
    "            float2 rsum = float2(0.0f, 0.0f);\n"
    "            for (uint p = ps; p < pe; p++) {\n"
    "                uint j = ci[p];\n"
    "                float v = fabs(dri * val[p] * dc[j]);\n"
    "                if (!isfinite(v)) {\n"
    "                    atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "                    return;\n"
    "                }\n"
    "                rsum = df_add_f(rsum, v);\n"
    "                atomic_add_f32(&c_bits[j], v);\n"
    "            }\n"
    "            float rf = rsum.x + rsum.y;\n"
    "            if (!isfinite(rf)) {\n"
    "                atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "                return;\n"
    "            }\n"
    "            r_norm[i] = rf;\n"
    "        }\n"
    "    }\n"
    "    if (cap_init && lmax > 0.0f) {\n"
    "        atomic_min_nonneg(&g->min_bits[0], lmin);\n"
    "        atomic_max_nonneg(&g->max_bits[0], lmax);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_equil_update_diag(device float *dr [[buffer(0)]],\n"
    "                                 device float *dc [[buffer(1)]],\n"
    "                                 device const float *r_norm [[buffer(2)]],\n"
    "                                 device atomic_uint *c_bits [[buffer(3)]],\n"
    "                                 device LpGlobalState *g [[buffer(4)]],\n"
    "                                 constant EquilP &P [[buffer(5)]],\n"
    "                                 uint gid [[thread_position_in_grid]],\n"
    "                                 uint gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint mx = max(P.m, P.n);\n"
    "    for (uint i = gid; i < mx; i += gsz) {\n"
    "        if (i < P.m) {\n"
    "            float rn = r_norm[i];\n"
    "            if (rn > P.min_norm) {\n"
    "                dr[i] = clamp(dr[i] / sqrt(rn), P.inv_max_scale, P.max_scale);\n"
    "            }\n"
    "        }\n"
    "        if (i < P.n) {\n"
    "            uint cb = atomic_exchange_explicit(&c_bits[i], 0u, memory_order_relaxed);\n"
    "            float cn = as_type<float>(cb);\n"
    "            if (!isfinite(cn)) {\n"
    "                atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "                return;\n"
    "            }\n"
    "            if (cn > P.min_norm) {\n"
    "                dc[i] = clamp(dc[i] / sqrt(cn), P.inv_max_scale, P.max_scale);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_equil_scale_final(device const uint *rp [[buffer(0)]],\n"
    "                                 device const uint *ci [[buffer(1)]],\n"
    "                                 device const float *val [[buffer(2)]],\n"
    "                                 device const float *dr [[buffer(3)]],\n"
    "                                 device const float *dc [[buffer(4)]],\n"
    "                                 device float *a_scaled [[buffer(5)]],\n"
    "                                 device atomic_uint *c_bits [[buffer(6)]],\n"
    "                                 device LpGlobalState *g [[buffer(7)]],\n"
    "                                 constant EquilP &P [[buffer(8)]],\n"
    "                                 uint gid [[thread_position_in_grid]],\n"
    "                                 uint gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    bool has_out = (P.flags & 4u) != 0u;\n"
    "    bool need_st = (P.flags & 8u) != 0u;\n"
    "    bool cap_init = (P.flags & 2u) != 0u;\n"
    "    float rmin = FLT_MAX, rmax = 0.0f;\n"
    "    float irmin = FLT_MAX, irmax = 0.0f;\n"
    "    for (uint i = P.row_start + gid; i < P.row_end; i += gsz) {\n"
    "        float dri = dr[i];\n"
    "        uint ps = rp[i], pe = rp[i + 1u];\n"
    "        float rinf = 0.0f, irinf = 0.0f;\n"
    "        for (uint p = ps; p < pe; p++) {\n"
    "            uint j = ci[p];\n"
    "            float av0 = val[p];\n"
    "            float sv = dri * av0 * dc[j];\n"
    "            if (!isfinite(sv)) {\n"
    "                atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "                return;\n"
    "            }\n"
    "            if (has_out) a_scaled[p] = sv;\n"
    "            float asv = fabs(sv);\n"
    "            rinf = max(rinf, asv);\n"
    "            if (need_st) {\n"
    "                atomic_max_nonneg(&c_bits[j], asv);\n"
    "                if (cap_init) irinf = max(irinf, fabs(av0));\n"
    "            }\n"
    "        }\n"
    "        if (need_st && rinf > P.min_norm) {\n"
    "            rmin = min(rmin, rinf);\n"
    "            rmax = max(rmax, rinf);\n"
    "        }\n"
    "        if (need_st && cap_init && irinf > P.min_norm) {\n"
    "            irmin = min(irmin, irinf);\n"
    "            irmax = max(irmax, irinf);\n"
    "        }\n"
    "    }\n"
    "    if (need_st && rmax > 0.0f) {\n"
    "        atomic_min_nonneg(&g->min_bits[1], rmin);\n"
    "        atomic_max_nonneg(&g->max_bits[1], rmax);\n"
    "    }\n"
    "    if (need_st && cap_init && irmax > 0.0f) {\n"
    "        atomic_min_nonneg(&g->min_bits[0], irmin);\n"
    "        atomic_max_nonneg(&g->max_bits[0], irmax);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_equil_stats(device const float *dr [[buffer(0)]],\n"
    "                           device const float *dc [[buffer(1)]],\n"
    "                           device atomic_uint *c_bits [[buffer(2)]],\n"
    "                           device LpGlobalState *g [[buffer(3)]],\n"
    "                           constant EquilP &P [[buffer(4)]],\n"
    "                           uint gid [[thread_position_in_grid]],\n"
    "                           uint gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    float cmin = FLT_MAX, cmax = 0.0f;\n"
    "    float drmin = FLT_MAX, drmax = 0.0f;\n"
    "    float dcmin = FLT_MAX, dcmax = 0.0f;\n"
    "    uint mx = max(P.m, P.n);\n"
    "    for (uint i = gid; i < mx; i += gsz) {\n"
    "        if (i < P.m) {\n"
    "            float d = dr[i];\n"
    "            drmin = min(drmin, d); drmax = max(drmax, d);\n"
    "        }\n"
    "        if (i < P.n) {\n"
    "            float d = dc[i];\n"
    "            dcmin = min(dcmin, d); dcmax = max(dcmax, d);\n"
    "            float cn = as_type<float>(atomic_load_explicit(&c_bits[i], memory_order_relaxed));\n"
    "            if (cn > P.min_norm) { cmin = min(cmin, cn); cmax = max(cmax, cn); }\n"
    "        }\n"
    "    }\n"
    "    if (cmax > 0.0f) {\n"
    "        atomic_min_nonneg(&g->min_bits[2], cmin);\n"
    "        atomic_max_nonneg(&g->max_bits[2], cmax);\n"
    "    }\n"
    "    if (drmax > 0.0f) {\n"
    "        atomic_min_nonneg(&g->min_bits[3], drmin);\n"
    "        atomic_max_nonneg(&g->sum_bits[0], drmax);\n"
    "    }\n"
    "    if (dcmax > 0.0f) {\n"
    "        atomic_min_nonneg(&g->sum_bits[1], dcmin);\n"
    "        atomic_max_nonneg(&g->scale_bits[0], dcmax);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------- Pillar 4A: Product-Cone Projection ----------------\n"
    "struct ConeP {\n"
    "    uint n, n_cones, c_start, c_end;\n"
    "    uint uniform_dim, uniform_type;\n"
    "    uint has_bl, has_bu, allow_box, dual_cone;\n"
    "    uint large_cap, pad1;\n"
    "};\n"
    "\n"
    "static inline bool valid_cone_td(uint t, uint d, uint allow_box) {\n"
    "    if (t > 5u) return false;\n"
    "    if (allow_box == 0u && t == 2u) return false;\n"
    "    if (d == 0u) return false;\n"
    "    if (t == 4u && d < 3u) return false;\n"
    "    return true;\n"
    "}\n"
    "\n"
    "kernel void lp_cone_val_general(device const uint *types [[buffer(0)]],\n"
    "                                device const uint *offs [[buffer(1)]],\n"
    "                                device uint *large_ids [[buffer(2)]],\n"
    "                                device IndArgs *ind_large [[buffer(3)]],\n"
    "                                device LpGlobalState *g [[buffer(4)]],\n"
    "                                constant ConeP &P [[buffer(5)]],\n"
    "                                uint gid [[thread_position_in_grid]],\n"
    "                                uint gsz [[threads_per_grid]]) {\n"
    "    if (gid == 0u) {\n"
    "        ind_large[0] = IndArgs{0u, 1u, 1u};\n"
    "        if (offs[0] != 0u || offs[P.n_cones] != P.n) {\n"
    "            atomic_fetch_or_explicit(&g->err, 2u, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "    uint le = 0u;\n"
    "    for (uint c = gid; c < P.n_cones; c += gsz) {\n"
    "        uint a = offs[c], b = offs[c + 1u], t = types[c];\n"
    "        if (b <= a || b > P.n || !valid_cone_td(t, b - a, P.allow_box)) {\n"
    "            le |= 2u;\n"
    "        } else if (c >= P.c_start && c < P.c_end && (b - a) > LP_CONE_SMALL_MAX) {\n"
    "            uint idx = atomic_fetch_add_explicit(&g->n_large, 1u, memory_order_relaxed);\n"
    "            if (idx < P.large_cap) large_ids[idx] = c;\n"
    "        }\n"
    "    }\n"
    "    if (le != 0u) atomic_fetch_or_explicit(&g->err, le, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void lp_cone_arm_large(device IndArgs *ind_large [[buffer(0)]],\n"
    "                              device LpGlobalState *g [[buffer(1)]],\n"
    "                              constant ConeP &P [[buffer(2)]],\n"
    "                              uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    if ((atomic_load_explicit(&g->err, memory_order_relaxed) & 1u) != 0u) {\n"
    "        ind_large[0] = IndArgs{0u, 1u, 1u};\n"
    "        return;\n"
    "    }\n"
    "    uint nl = (P.uniform_dim > LP_CONE_SMALL_MAX)\n"
    "                  ? (P.c_end - P.c_start)\n"
    "                  : min(atomic_load_explicit(&g->n_large, memory_order_relaxed),\n"
    "                        P.large_cap);\n"
    "    ind_large[0] = IndArgs{min(nl, LP_MAX_LARGE), 1u, 1u};\n"
    "}\n"
    "\n"
    "static inline float safe_norm_small(device const float *v, uint d,\n"
    "                                    thread bool &nf) {\n"
    "    float mx = 0.0f;\n"
    "    for (uint k = 0u; k < d; k++) {\n"
    "        float x = v[k];\n"
    "        if (!isfinite(x)) { nf = true; return 0.0f; }\n"
    "        mx = max(mx, fabs(x));\n"
    "    }\n"
    "    if (mx == 0.0f) return 0.0f;\n"
    "    if (mx < 1.0e15f && mx > 1.0e-15f) {\n"
    "        float2 sq = float2(0.0f, 0.0f);\n"
    "        for (uint k = 0u; k < d; k++) {\n"
    "            float x = v[k];\n"
    "            sq = df_add_f(sq, x * x);\n"
    "        }\n"
    "        return sqrt(max(sq.x + sq.y, 0.0f));\n"
    "    }\n"
    "    float inv = 1.0f / mx;\n"
    "    float2 sq = float2(0.0f, 0.0f);\n"
    "    for (uint k = 0u; k < d; k++) {\n"
    "        float s = v[k] * inv;\n"
    "        sq = df_add_f(sq, s * s);\n"
    "    }\n"
    "    return mx * sqrt(max(sq.x + sq.y, 0.0f));\n"
    "}\n"
    "\n"
    "static inline float hypot_safe_f(float a, float b) {\n"
    "    float aa = fabs(a), ab = fabs(b);\n"
    "    float mx = max(aa, ab);\n"
    "    if (mx == 0.0f) return 0.0f;\n"
    "    float ra = aa / mx, rb = ab / mx;\n"
    "    return mx * sqrt(ra * ra + rb * rb);\n"
    "}\n"
    "\n"
    "kernel void lp_cone_project_small(device const uint *types [[buffer(0)]],\n"
    "                                  device const uint *offs [[buffer(1)]],\n"
    "                                  device const float *z_in [[buffer(2)]],\n"
    "                                  device const float *box_l [[buffer(3)]],\n"
    "                                  device const float *box_u [[buffer(4)]],\n"
    "                                  device float *x_out [[buffer(5)]],\n"
    "                                  device LpGlobalState *g [[buffer(6)]],\n"
    "                                  constant ConeP &P [[buffer(7)]],\n"
    "                                  uint gid [[thread_position_in_grid]],\n"
    "                                  uint gsz [[threads_per_grid]]) {\n"
    "    uint total = P.c_end - P.c_start;\n"
    "    uint le = 0u;\n"
    "    for (uint idx = gid; idx < total; idx += gsz) {\n"
    "        uint c = P.c_start + idx;\n"
    "        uint a, d, ct;\n"
    "        if (P.uniform_dim > 0u) {\n"
    "            a = c * P.uniform_dim;\n"
    "            d = P.uniform_dim;\n"
    "            ct = P.uniform_type;\n"
    "        } else {\n"
    "            a = offs[c];\n"
    "            uint b = offs[c + 1u];\n"
    "            ct = types[c];\n"
    "            if (b <= a || b > P.n || !valid_cone_td(ct, b - a, P.allow_box)) {\n"
    "                le |= 2u;\n"
    "                continue;\n"
    "            }\n"
    "            d = b - a;\n"
    "        }\n"
    "        if (d > LP_CONE_SMALL_MAX) continue;\n"
    "        if (P.dual_cone != 0u) {\n"
    "            if (ct == 0u) ct = 5u;\n"
    "            else if (ct == 5u) ct = 0u;\n"
    "        }\n"
    "        device const float *z = z_in + a;\n"
    "        device float *x = x_out + a;\n"
    "        if (ct == 0u) {\n"
    "            for (uint k = 0u; k < d; k++) {\n"
    "                if (!isfinite(z[k])) { le |= 1u; break; }\n"
    "                x[k] = 0.0f;\n"
    "            }\n"
    "        } else if (ct == 5u) {\n"
    "            for (uint k = 0u; k < d; k++) {\n"
    "                float zk = z[k];\n"
    "                if (!isfinite(zk)) { le |= 1u; break; }\n"
    "                x[k] = zk;\n"
    "            }\n"
    "        } else if (ct == 1u) {\n"
    "            for (uint k = 0u; k < d; k++) {\n"
    "                float zk = z[k];\n"
    "                if (!isfinite(zk)) { le |= 1u; break; }\n"
    "                x[k] = (zk > 0.0f) ? zk : 0.0f;\n"
    "            }\n"
    "        } else if (ct == 2u) {\n"
    "            for (uint k = 0u; k < d; k++) {\n"
    "                float zk = z[k];\n"
    "                float lv = P.has_bl != 0u ? box_l[a + k] : -INFINITY;\n"
    "                float uv = P.has_bu != 0u ? box_u[a + k] : INFINITY;\n"
    "                if (!isfinite(zk) || isnan(lv) || isnan(uv)) { le |= 1u; break; }\n"
    "                if ((isinf(lv) && lv > 0.0f) || (isinf(uv) && uv < 0.0f) || lv > uv) {\n"
    "                    le |= 2u;\n"
    "                    continue;\n"
    "                }\n"
    "                x[k] = clamp(zk, lv, uv);\n"
    "            }\n"
    "        } else if (ct == 3u) {\n"
    "            float t = z[0];\n"
    "            if (!isfinite(t)) { le |= 1u; break; }\n"
    "            if (d == 1u) {\n"
    "                x[0] = (t > 0.0f) ? t : 0.0f;\n"
    "            } else {\n"
    "                bool nf = false;\n"
    "                float s = safe_norm_small(z + 1u, d - 1u, nf);\n"
    "                if (nf) { le |= 1u; break; }\n"
    "                if (s <= t) {\n"
    "                    for (uint k = 0u; k < d; k++) x[k] = z[k];\n"
    "                } else if (s <= -t) {\n"
    "                    for (uint k = 0u; k < d; k++) x[k] = 0.0f;\n"
    "                } else {\n"
    "                    float alpha = 0.5f * (1.0f + t / s);\n"
    "                    float tout = 0.5f * (t + s);\n"
    "                    x[0] = (tout > 0.0f) ? tout : 0.0f;\n"
    "                    for (uint k = 1u; k < d; k++) x[k] = z[k] * alpha;\n"
    "                }\n"
    "            }\n"
    "        } else if (ct == 4u) {\n"
    "            float u = z[0], v = z[1];\n"
    "            if (!isfinite(u) || !isfinite(v)) { le |= 1u; break; }\n"
    "            bool nf = false;\n"
    "            float wn = safe_norm_small(z + 2u, d - 2u, nf);\n"
    "            if (nf) { le |= 1u; break; }\n"
    "            float geom = (u >= 0.0f && v >= 0.0f)\n"
    "                             ? (1.4142135623730950488f * sqrt(u) * sqrt(v))\n"
    "                             : -1.0f;\n"
    "            float ngeom = (u <= 0.0f && v <= 0.0f)\n"
    "                              ? (1.4142135623730950488f * sqrt(-u) * sqrt(-v))\n"
    "                              : -1.0f;\n"
    "            if (u >= 0.0f && v >= 0.0f && wn <= geom) {\n"
    "                for (uint k = 0u; k < d; k++) x[k] = z[k];\n"
    "            } else if (u <= 0.0f && v <= 0.0f && wn <= ngeom) {\n"
    "                for (uint k = 0u; k < d; k++) x[k] = 0.0f;\n"
    "            } else {\n"
    "                float muv = max(fabs(u), fabs(v));\n"
    "                float sc = (muv > 1.0e30f) ? (1.0f / muv) : 1.0f;\n"
    "                float inv_sc = (muv > 1.0e30f) ? muv : 1.0f;\n"
    "                float us = u * sc, vs = v * sc, wns = wn * sc;\n"
    "                float td = (us + vs) * LP_INV_SQRT2;\n"
    "                float v0 = (us - vs) * LP_INV_SQRT2;\n"
    "                float s = hypot_safe_f(v0, wns);\n"
    "                if (s <= td) {\n"
    "                    for (uint k = 0u; k < d; k++) x[k] = z[k];\n"
    "                } else if (s <= -td) {\n"
    "                    for (uint k = 0u; k < d; k++) x[k] = 0.0f;\n"
    "                } else {\n"
    "                    float alpha = 0.5f * (1.0f + td / s);\n"
    "                    float tp = 0.5f * (td + s);\n"
    "                    float v0p = alpha * v0;\n"
    "                    float uo = (tp + v0p) * LP_INV_SQRT2 * inv_sc;\n"
    "                    float vo = (tp - v0p) * LP_INV_SQRT2 * inv_sc;\n"
    "                    x[0] = (uo > 0.0f) ? uo : 0.0f;\n"
    "                    x[1] = (vo > 0.0f) ? vo : 0.0f;\n"
    "                    for (uint k = 2u; k < d; k++) x[k] = z[k] * alpha;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if ((le & 1u) != 0u) break;\n"
    "    }\n"
    "    if (le != 0u) atomic_fetch_or_explicit(&g->err, le, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// Fused single-pass float4 streaming projection for uniform dim==8 SOC/RSOC.\n"
    "kernel void lp_cone_uniform8(device const float4 *z4 [[buffer(0)]],\n"
    "                             device float4 *x4 [[buffer(1)]],\n"
    "                             device LpGlobalState *g [[buffer(2)]],\n"
    "                             constant ConeP &P [[buffer(3)]],\n"
    "                             uint gid [[thread_position_in_grid]],\n"
    "                             uint gsz [[threads_per_grid]]) {\n"
    "    uint total = P.c_end - P.c_start;\n"
    "    uint le = 0u;\n"
    "    bool is_rsoc = (P.uniform_type == 4u);\n"
    "    for (uint idx = gid; idx < total; idx += gsz) {\n"
    "        ulong base = (ulong)(P.c_start + idx) * 2ul;\n"
    "        float4 a = z4[base];\n"
    "        float4 b = z4[base + 1ul];\n"
    "        if (!all(isfinite(a)) || !all(isfinite(b))) {\n"
    "            le |= 1u;\n"
    "            break;\n"
    "        }\n"
    "        float4 ma = max(fabs(a), fabs(b));\n"
    "        float mx = max(max(ma.x, ma.y), max(ma.z, ma.w));\n"
    "        if (mx == 0.0f) {\n"
    "            x4[base] = float4(0.0f);\n"
    "            x4[base + 1ul] = float4(0.0f);\n"
    "            continue;\n"
    "        }\n"
    "        float sc = 1.0f, inv_sc = 1.0f;\n"
    "        if (mx >= 1.0e15f || mx <= 1.0e-15f) {\n"
    "            sc = 1.0f / mx;\n"
    "            inv_sc = mx;\n"
    "        }\n"
    "        float4 as = a * sc, bs = b * sc;\n"
    "        if (is_rsoc) {\n"
    "            float td = (as.x + as.y) * LP_INV_SQRT2;\n"
    "            float v0 = (as.x - as.y) * LP_INV_SQRT2;\n"
    "            float w2 = as.z * as.z + as.w * as.w + dot(bs, bs);\n"
    "            float s = sqrt(v0 * v0 + w2);\n"
    "            if (s <= td) {\n"
    "                x4[base] = a;\n"
    "                x4[base + 1ul] = b;\n"
    "            } else if (s <= -td) {\n"
    "                x4[base] = float4(0.0f);\n"
    "                x4[base + 1ul] = float4(0.0f);\n"
    "            } else {\n"
    "                float al = 0.5f * (1.0f + td / s);\n"
    "                float tp = 0.5f * (td + s);\n"
    "                float v0p = al * v0;\n"
    "                float uo = max((tp + v0p) * LP_INV_SQRT2 * inv_sc, 0.0f);\n"
    "                float vo = max((tp - v0p) * LP_INV_SQRT2 * inv_sc, 0.0f);\n"
    "                x4[base] = float4(uo, vo, a.z * al, a.w * al);\n"
    "                x4[base + 1ul] = b * al;\n"
    "            }\n"
    "        } else {\n"
    "            float t = as.x;\n"
    "            float w2 = as.y * as.y + as.z * as.z + as.w * as.w + dot(bs, bs);\n"
    "            float s = sqrt(w2);\n"
    "            if (s <= t) {\n"
    "                x4[base] = a;\n"
    "                x4[base + 1ul] = b;\n"
    "            } else if (s <= -t) {\n"
    "                x4[base] = float4(0.0f);\n"
    "                x4[base + 1ul] = float4(0.0f);\n"
    "            } else {\n"
    "                float al = 0.5f * (1.0f + t / s);\n"
    "                float to = max(0.5f * (t + s) * inv_sc, 0.0f);\n"
    "                x4[base] = float4(to, a.y * al, a.z * al, a.w * al);\n"
    "                x4[base + 1ul] = b * al;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (le != 0u) atomic_fetch_or_explicit(&g->err, le, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// 256-thread TG reduction kernel for large cones (dim > 128).\n"
    "kernel void lp_cone_project_large(device const uint *types [[buffer(0)]],\n"
    "                                  device const uint *offs [[buffer(1)]],\n"
    "                                  device const uint *large_ids [[buffer(2)]],\n"
    "                                  device const float *z_in [[buffer(3)]],\n"
    "                                  device const float *box_l [[buffer(4)]],\n"
    "                                  device const float *box_u [[buffer(5)]],\n"
    "                                  device float *x_out [[buffer(6)]],\n"
    "                                  device LpGlobalState *g [[buffer(7)]],\n"
    "                                  constant ConeP &P [[buffer(8)]],\n"
    "                                  uint tgid [[threadgroup_position_in_grid]],\n"
    "                                  uint lid [[thread_index_in_threadgroup]],\n"
    "                                  uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                                  uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if ((atomic_load_explicit(&g->err, memory_order_relaxed) & 1u) != 0u) return;\n"
    "    uint nl = (P.uniform_dim > LP_CONE_SMALL_MAX)\n"
    "                  ? (P.c_end - P.c_start)\n"
    "                  : min(atomic_load_explicit(&g->n_large, memory_order_relaxed),\n"
    "                        P.large_cap);\n"
    "    threadgroup float tg_mx[8];\n"
    "    threadgroup float2 tg_sq[8];\n"
    "    threadgroup uint tg_err;\n"
    "    for (uint li = tgid; li < nl; li += LP_MAX_LARGE) {\n"
    "        uint c = (P.uniform_dim > LP_CONE_SMALL_MAX) ? (P.c_start + li)\n"
    "                                                     : large_ids[li];\n"
    "        uint a = (P.uniform_dim > 0u) ? (c * P.uniform_dim) : offs[c];\n"
    "        uint d = (P.uniform_dim > 0u) ? P.uniform_dim : (offs[c + 1u] - a);\n"
    "        uint ct = (P.uniform_dim > 0u) ? P.uniform_type : types[c];\n"
    "        if (P.dual_cone != 0u) {\n"
    "            if (ct == 0u) ct = 5u;\n"
    "            else if (ct == 5u) ct = 0u;\n"
    "        }\n"
    "        if (lid == 0u) tg_err = 0u;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        device const float *z = z_in + a;\n"
    "        device float *x = x_out + a;\n"
    "        if (ct == 0u || ct == 5u || ct == 1u || ct == 2u) {\n"
    "            uint le = 0u;\n"
    "            for (uint k = lid; k < d; k += 256u) {\n"
    "                float zk = z[k];\n"
    "                if (!isfinite(zk)) { le |= 1u; break; }\n"
    "                if (ct == 0u) x[k] = 0.0f;\n"
    "                else if (ct == 5u) x[k] = zk;\n"
    "                else if (ct == 1u) x[k] = (zk > 0.0f) ? zk : 0.0f;\n"
    "                else {\n"
    "                    float lv = P.has_bl != 0u ? box_l[a + k] : -INFINITY;\n"
    "                    float uv = P.has_bu != 0u ? box_u[a + k] : INFINITY;\n"
    "                    if (isnan(lv) || isnan(uv)) { le |= 1u; break; }\n"
    "                    if ((isinf(lv) && lv > 0.0f) || (isinf(uv) && uv < 0.0f) || lv > uv) {\n"
    "                        le |= 2u; continue;\n"
    "                    }\n"
    "                    x[k] = clamp(zk, lv, uv);\n"
    "                }\n"
    "            }\n"
    "            if (le != 0u) atomic_fetch_or_explicit(&g->err, le, memory_order_relaxed);\n"
    "            continue;\n"
    "        }\n"
    "        uint start_k = (ct == 4u) ? 2u : 1u;\n"
    "        float lmx = 0.0f;\n"
    "        uint bad = 0u;\n"
    "        if (lid == 0u) {\n"
    "            if (!isfinite(z[0])) bad = 1u;\n"
    "            if (ct == 4u && !isfinite(z[1])) bad = 1u;\n"
    "        }\n"
    "        for (uint k = start_k + lid; k < d; k += 256u) {\n"
    "            float zk = z[k];\n"
    "            if (!isfinite(zk)) { bad = 1u; break; }\n"
    "            lmx = max(lmx, fabs(zk));\n"
    "        }\n"
    "        lmx = simd_max(lmx);\n"
    "        if (simd_any(bad != 0u) && sid == 0u) tg_err = 1u;\n"
    "        if (sid == 0u) tg_mx[sg_id] = lmx;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg_id == 0u) {\n"
    "            float m0 = (sid < 8u) ? tg_mx[sid] : 0.0f;\n"
    "            m0 = simd_max(m0);\n"
    "            if (sid == 0u) tg_mx[0] = m0;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tg_err != 0u) {\n"
    "            if (lid == 0u) atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        float gmx = tg_mx[0];\n"
    "        float inv_mx = (gmx > 0.0f) ? (1.0f / gmx) : 0.0f;\n"
    "        float2 lsq = float2(0.0f, 0.0f);\n"
    "        if (gmx > 0.0f) {\n"
    "            for (uint k = start_k + lid; k < d; k += 256u) {\n"
    "                float s = z[k] * inv_mx;\n"
    "                lsq = df_add_f(lsq, s * s);\n"
    "            }\n"
    "        }\n"
    "        lsq = simd_df_sum(lsq);\n"
    "        if (sid == 0u) tg_sq[sg_id] = lsq;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg_id == 0u) {\n"
    "            float2 v = (sid < 8u) ? tg_sq[sid] : float2(0.0f, 0.0f);\n"
    "            v = simd_df_sum(v);\n"
    "            if (sid == 0u) tg_sq[0] = v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float wn = gmx * sqrt(max(tg_sq[0].x + tg_sq[0].y, 0.0f));\n"
    "        if (ct == 3u) {\n"
    "            float t = z[0];\n"
    "            if (wn <= t) {\n"
    "                for (uint k = lid; k < d; k += 256u) x[k] = z[k];\n"
    "            } else if (wn <= -t) {\n"
    "                for (uint k = lid; k < d; k += 256u) x[k] = 0.0f;\n"
    "            } else {\n"
    "                float alpha = 0.5f * (1.0f + t / wn);\n"
    "                if (lid == 0u) { float to = 0.5f * (t + wn); x[0] = to > 0.0f ? to : 0.0f; }\n"
    "                for (uint k = 1u + lid; k < d; k += 256u) x[k] = z[k] * alpha;\n"
    "            }\n"
    "        } else {\n"
    "            float u = z[0], v = z[1];\n"
    "            float geom = (u >= 0.0f && v >= 0.0f) ? (1.4142135623730950488f * sqrt(u) * sqrt(v)) : -1.0f;\n"
    "            float ngeom = (u <= 0.0f && v <= 0.0f) ? (1.4142135623730950488f * sqrt(-u) * sqrt(-v)) : -1.0f;\n"
    "            if (u >= 0.0f && v >= 0.0f && wn <= geom) {\n"
    "                for (uint k = lid; k < d; k += 256u) x[k] = z[k];\n"
    "            } else if (u <= 0.0f && v <= 0.0f && wn <= ngeom) {\n"
    "                for (uint k = lid; k < d; k += 256u) x[k] = 0.0f;\n"
    "            } else {\n"
    "                float muv = max(fabs(u), fabs(v));\n"
    "                float sc = (muv > 1.0e30f) ? (1.0f / muv) : 1.0f;\n"
    "                float inv_sc = (muv > 1.0e30f) ? muv : 1.0f;\n"
    "                float us = u * sc, vs = v * sc, wns = wn * sc;\n"
    "                float td = (us + vs) * LP_INV_SQRT2;\n"
    "                float v0 = (us - vs) * LP_INV_SQRT2;\n"
    "                float s = hypot_safe_f(v0, wns);\n"
    "                if (s <= td) {\n"
    "                    for (uint k = lid; k < d; k += 256u) x[k] = z[k];\n"
    "                } else if (s <= -td) {\n"
    "                    for (uint k = lid; k < d; k += 256u) x[k] = 0.0f;\n"
    "                } else {\n"
    "                    float alpha = 0.5f * (1.0f + td / s);\n"
    "                    if (lid == 0u) {\n"
    "                        float tp = 0.5f * (td + s), v0p = alpha * v0;\n"
    "                        float uo = (tp + v0p) * LP_INV_SQRT2 * inv_sc;\n"
    "                        float vo = (tp - v0p) * LP_INV_SQRT2 * inv_sc;\n"
    "                        x[0] = (uo > 0.0f) ? uo : 0.0f;\n"
    "                        x[1] = (vo > 0.0f) ? vo : 0.0f;\n"
    "                    }\n"
    "                    for (uint k = 2u + lid; k < d; k += 256u) x[k] = z[k] * alpha;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Overflow-proof scaled cone summary scan.\n"
    "kernel void lp_cone_scan_max(device const float *x [[buffer(0)]],\n"
    "                             device const float *z [[buffer(1)]],\n"
    "                             device LpGlobalState *g [[buffer(2)]],\n"
    "                             constant uint &n [[buffer(3)]],\n"
    "                             uint gid [[thread_position_in_grid]],\n"
    "                             uint gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    float mx = 0.0f, md = 0.0f;\n"
    "    for (uint i = gid; i < n; i += gsz) {\n"
    "        mx = max(mx, fabs(x[i]));\n"
    "        md = max(md, fabs(x[i] - z[i]));\n"
    "    }\n"
    "    mx = simd_max(mx); md = simd_max(md);\n"
    "    if (simd_is_first()) {\n"
    "        if (mx > 0.0f) atomic_max_nonneg(&g->max_bits[0], mx);\n"
    "        if (md > 0.0f) atomic_max_nonneg(&g->max_bits[1], md);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_cone_set_scale(device LpGlobalState *g [[buffer(0)]],\n"
    "                              uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    float m0 = as_type<float>(atomic_load_explicit(&g->max_bits[0], memory_order_relaxed));\n"
    "    float m1 = as_type<float>(atomic_load_explicit(&g->max_bits[1], memory_order_relaxed));\n"
    "    atomic_store_explicit(&g->scale_bits[0], as_type<uint>((m0 > 1.0e15f || (m0 > 0.0f && m0 < 1.0e-15f)) ? m0 : 1.0f), memory_order_relaxed);\n"
    "    atomic_store_explicit(&g->scale_bits[1], as_type<uint>((m1 > 1.0e15f || (m1 > 0.0f && m1 < 1.0e-15f)) ? m1 : 1.0f), memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void lp_cone_scan_l2(device const float *x [[buffer(0)]],\n"
    "                            device const float *z [[buffer(1)]],\n"
    "                            device LpGlobalState *g [[buffer(2)]],\n"
    "                            constant uint &n [[buffer(3)]],\n"
    "                            uint gid [[thread_position_in_grid]],\n"
    "                            uint gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    float inv0 = 1.0f / as_type<float>(atomic_load_explicit(&g->scale_bits[0], memory_order_relaxed));\n"
    "    float inv1 = 1.0f / as_type<float>(atomic_load_explicit(&g->scale_bits[1], memory_order_relaxed));\n"
    "    float2 s0 = float2(0.0f, 0.0f), s1 = float2(0.0f, 0.0f);\n"
    "    for (uint i = gid; i < n; i += gsz) {\n"
    "        float a = x[i] * inv0;\n"
    "        float b = (x[i] - z[i]) * inv1;\n"
    "        s0 = df_add_f(s0, a * a);\n"
    "        s1 = df_add_f(s1, b * b);\n"
    "    }\n"
    "    s0 = simd_df_sum(s0); s1 = simd_df_sum(s1);\n"
    "    if (simd_is_first()) {\n"
    "        atomic_add_f32(&g->sum_bits[0], s0.x + s0.y);\n"
    "        atomic_add_f32(&g->sum_bits[1], s1.x + s1.y);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------- Shared Power Iteration for ||A||_2 ----------------\n"
    "struct PowP { uint m, n, nnz, has_at, ntg, pad0, pad1, pad2; };\n"
    "\n"
    "kernel void lp_pow_init_v(device float *v [[buffer(0)]],\n"
    "                          device float2 *red [[buffer(1)]],\n"
    "                          device LpGlobalState *g [[buffer(2)]],\n"
    "                          constant PowP &P [[buffer(3)]],\n"
    "                          uint gid [[thread_position_in_grid]],\n"
    "                          uint gsz [[threads_per_grid]],\n"
    "                          uint tgid [[threadgroup_position_in_grid]],\n"
    "                          uint lid [[thread_index_in_threadgroup]],\n"
    "                          uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                          uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    float2 acc = float2(0.0f, 0.0f);\n"
    "    for (uint j = gid; j < P.n; j += gsz) {\n"
    "        float vj = det_seed_val(j);\n"
    "        v[j] = vj;\n"
    "        acc = df_add_f(acc, vj * vj);\n"
    "    }\n"
    "    acc = simd_df_sum(acc);\n"
    "    threadgroup float2 tg[8];\n"
    "    if (sid == 0u) tg[sg_id] = acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s = (sid < 8u) ? tg[sid] : float2(0.0f, 0.0f);\n"
    "        s = simd_df_sum(s);\n"
    "        if (sid == 0u) red[tgid] = s;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pow_norm_apply(device float *vec [[buffer(0)]],\n"
    "                              device const float2 *red [[buffer(1)]],\n"
    "                              device LpGlobalState *g [[buffer(2)]],\n"
    "                              constant uint &len [[buffer(3)]],\n"
    "                              constant uint &ntg [[buffer(4)]],\n"
    "                              constant uint &store_spec [[buffer(5)]],\n"
    "                              uint gid [[thread_position_in_grid]],\n"
    "                              uint gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    float2 s = float2(0.0f, 0.0f);\n"
    "    for (uint k = 0u; k < ntg; k++) s = df_add(s, red[k]);\n"
    "    float nrm = sqrt(max(s.x + s.y, 0.0f));\n"
    "    if (gid == 0u && store_spec != 0u) {\n"
    "        g->spec_norm = (nrm > 1.0e-8f && isfinite(nrm)) ? nrm : 1.0f;\n"
    "    }\n"
    "    if (nrm > 1.0e-30f && isfinite(nrm)) {\n"
    "        float inv = 1.0f / nrm;\n"
    "        for (uint i = gid; i < len; i += gsz) vec[i] *= inv;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pow_spmv(device const uint *rp [[buffer(0)]],\n"
    "                        device const uint *ci [[buffer(1)]],\n"
    "                        device const float *val [[buffer(2)]],\n"
    "                        device const float *x [[buffer(3)]],\n"
    "                        device float *y [[buffer(4)]],\n"
    "                        device float2 *red [[buffer(5)]],\n"
    "                        device LpGlobalState *g [[buffer(6)]],\n"
    "                        constant uint &rows [[buffer(7)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint gsz [[threads_per_grid]],\n"
    "                        uint tgid [[threadgroup_position_in_grid]],\n"
    "                        uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                        uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    float2 sq = float2(0.0f, 0.0f);\n"
    "    for (uint i = gid; i < rows; i += gsz) {\n"
    "        float2 acc = float2(0.0f, 0.0f);\n"
    "        for (uint p = rp[i], pe = rp[i + 1u]; p < pe; p++) {\n"
    "            acc = df_add_f(acc, val[p] * x[ci[p]]);\n"
    "        }\n"
    "        float yi = acc.x + acc.y;\n"
    "        y[i] = yi;\n"
    "        sq = df_add_f(sq, yi * yi);\n"
    "    }\n"
    "    sq = simd_df_sum(sq);\n"
    "    threadgroup float2 tg[8];\n"
    "    if (sid == 0u) tg[sg_id] = sq;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s = (sid < 8u) ? tg[sid] : float2(0.0f, 0.0f);\n"
    "        s = simd_df_sum(s);\n"
    "        if (sid == 0u) red[tgid] = s;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_csr_aty_scatter(device const uint *rp [[buffer(0)]],\n"
    "                               device const uint *ci [[buffer(1)]],\n"
    "                               device const float *val [[buffer(2)]],\n"
    "                               device const float *y [[buffer(3)]],\n"
    "                               device atomic_uint *aty [[buffer(4)]],\n"
    "                               device LpGlobalState *g [[buffer(5)]],\n"
    "                               constant uint &m [[buffer(6)]],\n"
    "                               constant uint &n [[buffer(7)]],\n"
    "                               uint2 gid [[thread_position_in_grid]],\n"
    "                               uint2 gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    device const float *yb = y + (ulong)b * m;\n"
    "    device atomic_uint *ob = aty + (ulong)b * n;\n"
    "    for (uint i = gid.x; i < m; i += gsz.x) {\n"
    "        float yi = yb[i];\n"
    "        if (yi == 0.0f) continue;\n"
    "        for (uint p = rp[i], pe = rp[i + 1u]; p < pe; p++) {\n"
    "            atomic_add_f32(&ob[ci[p]], val[p] * yi);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pow_red_sq(device const float *v [[buffer(0)]],\n"
    "                          device float2 *red [[buffer(1)]],\n"
    "                          device LpGlobalState *g [[buffer(2)]],\n"
    "                          constant uint &n [[buffer(3)]],\n"
    "                          uint gid [[thread_position_in_grid]],\n"
    "                          uint gsz [[threads_per_grid]],\n"
    "                          uint tgid [[threadgroup_position_in_grid]],\n"
    "                          uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                          uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    float2 sq = float2(0.0f, 0.0f);\n"
    "    for (uint i = gid; i < n; i += gsz) { float x = v[i]; sq = df_add_f(sq, x * x); }\n"
    "    sq = simd_df_sum(sq);\n"
    "    threadgroup float2 tg[8];\n"
    "    if (sid == 0u) tg[sg_id] = sq;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s = (sid < 8u) ? tg[sid] : float2(0.0f, 0.0f);\n"
    "        s = simd_df_sum(s);\n"
    "        if (sid == 0u) red[tgid] = s;\n"
    "    }\n"
    "}\n";

static const char k_lp_msl_part2[] =
    "\n"
    "// ---------------- Pillar 2: Restarted Adaptive PDLP ----------------\n"
    "struct PdlpP {\n"
    "    uint m, n, nnz, n_batch, has_at;\n"
    "    uint has_lc, has_uc, has_lx, has_ux, has_y;\n"
    "    uint red_stride, ntg_n, ntg_m, iter, max_iters, check_iv, flags;\n"
    "    float tol_p, tol_d, tol_g, init_step, init_weight;\n"
    "    uint pad0, pad1;\n"
    "};\n"
    "\n"
    "static inline float2 red_sum_ch(device const float2 *red, uint b, uint ch,\n"
    "                                uint stride, uint ntg, uint sid) {\n"
    "    ulong base = ((ulong)b * 8ul + (ulong)ch) * (ulong)stride;\n"
    "    float2 acc = float2(0.0f, 0.0f);\n"
    "    for (uint k = sid; k < ntg; k += 32u) acc = df_add(acc, red[base + k]);\n"
    "    return simd_df_sum(acc);\n"
    "}\n"
    "\n"
    "static inline float2 red_max_ch(device const float2 *red, uint b, uint ch,\n"
    "                                uint stride, uint ntg, uint sid) {\n"
    "    ulong base = ((ulong)b * 8ul + (ulong)ch) * (ulong)stride;\n"
    "    float mx = 0.0f, my = 0.0f;\n"
    "    for (uint k = sid; k < ntg; k += 32u) {\n"
    "        float2 v = red[base + k];\n"
    "        mx = max(mx, v.x); my = max(my, v.y);\n"
    "    }\n"
    "    return float2(simd_max(mx), simd_max(my));\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_init_n(device const float *c [[buffer(0)]],\n"
    "                           device const float *l_x [[buffer(1)]],\n"
    "                           device const float *u_x [[buffer(2)]],\n"
    "                           device const float *x_io [[buffer(3)]],\n"
    "                           device float *x_buf [[buffer(4)]],\n"
    "                           device float *avg_buf [[buffer(5)]],\n"
    "                           device float2 *red [[buffer(6)]],\n"
    "                           device LpGlobalState *g [[buffer(7)]],\n"
    "                           constant PdlpP &P [[buffer(8)]],\n"
    "                           uint2 gid [[thread_position_in_grid]],\n"
    "                           uint2 gsz [[threads_per_grid]],\n"
    "                           uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                           uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                           uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch) return;\n"
    "    ulong bn = (ulong)P.n_batch * P.n;\n"
    "    ulong off = (ulong)b * P.n;\n"
    "    device float *x_cur = x_buf + off;\n"
    "    device float *x_avg = avg_buf + off;\n"
    "    device float *x_rst = avg_buf + bn + off;\n"
    "    float2 cl2 = float2(0.0f, 0.0f);\n"
    "    float cinf = 0.0f;\n"
    "    for (uint j = gid.x; j < P.n; j += gsz.x) {\n"
    "        float xj = x_io[off + j];\n"
    "        if (P.has_lx != 0u && xj < l_x[off + j]) xj = l_x[off + j];\n"
    "        if (P.has_ux != 0u && xj > u_x[off + j]) xj = u_x[off + j];\n"
    "        x_cur[j] = xj;\n"
    "        x_rst[j] = xj;\n"
    "        x_avg[j] = 0.0f;\n"
    "        float cj = c[off + j];\n"
    "        cinf = max(cinf, fabs(cj));\n"
    "        cl2 = df_add_f(cl2, cj * cj);\n"
    "    }\n"
    "    cl2 = simd_df_sum(cl2); cinf = simd_max(cinf);\n"
    "    threadgroup float2 tg_sq[8]; threadgroup float tg_mx[8];\n"
    "    if (sid == 0u) { tg_sq[sg_id] = cl2; tg_mx[sg_id] = cinf; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s = (sid < 8u) ? tg_sq[sid] : float2(0.0f, 0.0f);\n"
    "        float m0 = (sid < 8u) ? tg_mx[sid] : 0.0f;\n"
    "        s = simd_df_sum(s); m0 = simd_max(m0);\n"
    "        if (sid == 0u) {\n"
    "            red[((ulong)b * 8ul + 0ul) * P.red_stride + tgid.x] = s;\n"
    "            red[((ulong)b * 8ul + 2ul) * P.red_stride + tgid.x] = float2(m0, 0.0f);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_init_m(device const uint *a_rp [[buffer(0)]],\n"
    "                           device const uint *a_ci [[buffer(1)]],\n"
    "                           device const float *a_v [[buffer(2)]],\n"
    "                           device const float *l_c [[buffer(3)]],\n"
    "                           device const float *u_c [[buffer(4)]],\n"
    "                           device const float *y_io [[buffer(5)]],\n"
    "                           device const float *x_buf [[buffer(6)]],\n"
    "                           device float *y_buf [[buffer(7)]],\n"
    "                           device float *ax_buf [[buffer(8)]],\n"
    "                           device float *avg_buf [[buffer(9)]],\n"
    "                           device float2 *red [[buffer(10)]],\n"
    "                           device LpGlobalState *g [[buffer(11)]],\n"
    "                           constant PdlpP &P [[buffer(12)]],\n"
    "                           uint2 gid [[thread_position_in_grid]],\n"
    "                           uint2 gsz [[threads_per_grid]],\n"
    "                           uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                           uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                           uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch) return;\n"
    "    ulong bn = (ulong)P.n_batch * P.n;\n"
    "    ulong bm = (ulong)P.n_batch * P.m;\n"
    "    ulong offn = (ulong)b * P.n, offm = (ulong)b * P.m;\n"
    "    device const float *x_cur = x_buf + offn;\n"
    "    device float *y_cur = y_buf + offm;\n"
    "    device float *ax_cur = ax_buf + offm;\n"
    "    device float *y_avg = avg_buf + 2ul * bn + offm;\n"
    "    device float *y_rst = avg_buf + 2ul * bn + bm + offm;\n"
    "    device float *ax_avg = avg_buf + 2ul * bn + 2ul * bm + offm;\n"
    "    float2 bl2 = float2(0.0f, 0.0f);\n"
    "    float binf = 0.0f;\n"
    "    for (uint i = gid.x; i < P.m; i += gsz.x) {\n"
    "        float yi = P.has_y != 0u ? y_io[offm + i] : 0.0f;\n"
    "        float li = P.has_lc != 0u ? l_c[offm + i] : -INFINITY;\n"
    "        float ui = P.has_uc != 0u ? u_c[offm + i] : INFINITY;\n"
    "        if (!isfinite(li) && yi > 0.0f) yi = 0.0f;\n"
    "        if (!isfinite(ui) && yi < 0.0f) yi = 0.0f;\n"
    "        y_cur[i] = yi; y_rst[i] = yi; y_avg[i] = 0.0f; ax_avg[i] = 0.0f;\n"
    "        float2 acc = float2(0.0f, 0.0f);\n"
    "        for (uint p = a_rp[i], pe = a_rp[i + 1u]; p < pe; p++) {\n"
    "            acc = df_add_f(acc, a_v[p] * x_cur[a_ci[p]]);\n"
    "        }\n"
    "        float axi = acc.x + acc.y;\n"
    "        if (!isfinite(axi)) {\n"
    "            atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        ax_cur[i] = axi;\n"
    "        float bref = 0.0f;\n"
    "        if (isfinite(li) && isfinite(ui)) bref = (fabs(li) > fabs(ui)) ? li : ui;\n"
    "        else if (isfinite(li)) bref = li;\n"
    "        else if (isfinite(ui)) bref = ui;\n"
    "        binf = max(binf, fabs(bref));\n"
    "        bl2 = df_add_f(bl2, bref * bref);\n"
    "    }\n"
    "    bl2 = simd_df_sum(bl2); binf = simd_max(binf);\n"
    "    threadgroup float2 tg_sq[8]; threadgroup float tg_mx[8];\n"
    "    if (sid == 0u) { tg_sq[sg_id] = bl2; tg_mx[sg_id] = binf; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s = (sid < 8u) ? tg_sq[sid] : float2(0.0f, 0.0f);\n"
    "        float m0 = (sid < 8u) ? tg_mx[sid] : 0.0f;\n"
    "        s = simd_df_sum(s); m0 = simd_max(m0);\n"
    "        if (sid == 0u) {\n"
    "            red[((ulong)b * 8ul + 1ul) * P.red_stride + tgid.x] = s;\n"
    "            red[((ulong)b * 8ul + 3ul) * P.red_stride + tgid.x] = float2(m0, 0.0f);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_init_ctrl(device const float2 *red [[buffer(0)]],\n"
    "                              device LpIterState *sts [[buffer(1)]],\n"
    "                              device IndArgs *ind [[buffer(2)]],\n"
    "                              device LpGlobalState *g [[buffer(3)]],\n"
    "                              constant PdlpP &P [[buffer(4)]],\n"
    "                              uint tgid [[threadgroup_position_in_grid]],\n"
    "                              uint sid [[thread_index_in_simdgroup]]) {\n"
    "    uint b = tgid;\n"
    "    if (b >= P.n_batch) return;\n"
    "    uint err = atomic_load_explicit(&g->err, memory_order_relaxed);\n"
    "    float2 cl2 = red_sum_ch(red, b, 0u, P.red_stride, P.ntg_n, sid);\n"
    "    float2 bl2 = red_sum_ch(red, b, 1u, P.red_stride, P.ntg_m, sid);\n"
    "    float2 cinf = red_max_ch(red, b, 2u, P.red_stride, P.ntg_n, sid);\n"
    "    float2 binf = red_max_ch(red, b, 3u, P.red_stride, P.ntg_m, sid);\n"
    "    if (sid != 0u) return;\n"
    "    float spec = (g->spec_norm > 1.0e-8f) ? g->spec_norm : 1.0f;\n"
    "    float eta = (P.init_step > 0.0f) ? P.init_step\n"
    "                                     : clamp(0.9f / spec, 1.0e-6f, 1.0e6f);\n"
    "    float csq = max(cl2.x + cl2.y, 0.0f), bsq = max(bl2.x + bl2.y, 0.0f);\n"
    "    float omega = 1.0f;\n"
    "    if (P.init_weight > 0.0f) omega = P.init_weight;\n"
    "    else if (csq > 1.0e-16f && bsq > 1.0e-16f) omega = clamp(sqrt(csq / bsq), 1.0e-2f, 1.0e2f);\n"
    "    LpIterState s;\n"
    "    s.eta = eta; s.omega = omega; s.last_eta = 0.0f; s.avg_w = 0.0f;\n"
    "    s.kkt_at_rst = FLT_MAX; s.kkt_prev = FLT_MAX;\n"
    "    s.b_inf = binf.x; s.c_inf = cinf.x; s.b_l2 = sqrt(bsq); s.c_l2 = sqrt(csq);\n"
    "    s.p_obj = 0.0f; s.d_obj = 0.0f; s.rel_p = 0.0f; s.rel_d = 0.0f;\n"
    "    s.rel_gap = 0.0f; s.comp_slack = 0.0f;\n"
    "    s.slot = 0u; s.accepted = 0u; s.iters = 0u; s.steps_since_rst = 0u;\n"
    "    s.restarts = 0u; s.status = 1u; s.converged = 0u; s.use_avg_win = 0u;\n"
    "    s.do_restart = 0u; s.cg_done = 0u; s.cg_iters = 0u;\n"
    "    s.rho = 0.0f; s.cg_rz = 0.0f; s.cg_alpha = 0.0f; s.cg_beta = 0.0f; s.cg_thresh = 0.0f;\n"
    "    sts[b] = s;\n"
    "    if (b == 0u) {\n"
    "        uint ok = (err == 0u) ? 1u : 0u;\n"
    "        ind[0] = IndArgs{ok ? P.ntg_n : 0u, P.n_batch, 1u};\n"
    "        ind[1] = IndArgs{ok ? P.ntg_m : 0u, P.n_batch, 1u};\n"
    "        ind[2] = IndArgs{ok ? P.n_batch : 0u, 1u, 1u};\n"
    "        ind[3] = IndArgs{(ok && P.has_at == 0u) ? P.ntg_m : 0u, P.n_batch, 1u};\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_aty_csr(device const uint *a_rp [[buffer(0)]],\n"
    "                            device const uint *a_ci [[buffer(1)]],\n"
    "                            device const float *a_v [[buffer(2)]],\n"
    "                            device const float *y_buf [[buffer(3)]],\n"
    "                            device atomic_uint *aty_tmp [[buffer(4)]],\n"
    "                            device const LpIterState *sts [[buffer(5)]],\n"
    "                            device LpGlobalState *g [[buffer(6)]],\n"
    "                            constant PdlpP &P [[buffer(7)]],\n"
    "                            uint2 gid [[thread_position_in_grid]],\n"
    "                            uint2 gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch || sts[b].converged != 0u) return;\n"
    "    ulong bm = (ulong)P.n_batch * P.m;\n"
    "    device const float *y_cur = y_buf + (ulong)sts[b].slot * bm + (ulong)b * P.m;\n"
    "    device atomic_uint *out = aty_tmp + (ulong)b * P.n;\n"
    "    for (uint i = gid.x; i < P.m; i += gsz.x) {\n"
    "        float yi = y_cur[i];\n"
    "        if (yi == 0.0f) continue;\n"
    "        for (uint p = a_rp[i], pe = a_rp[i + 1u]; p < pe; p++) {\n"
    "            atomic_add_f32(&out[a_ci[p]], a_v[p] * yi);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_primal(device const uint *at_rp [[buffer(0)]],\n"
    "                           device const uint *at_ci [[buffer(1)]],\n"
    "                           device const float *at_v [[buffer(2)]],\n"
    "                           device const float *c [[buffer(3)]],\n"
    "                           device const float *l_x [[buffer(4)]],\n"
    "                           device const float *u_x [[buffer(5)]],\n"
    "                           device float *x_buf [[buffer(6)]],\n"
    "                           device const float *y_buf [[buffer(7)]],\n"
    "                           device float *avg_buf [[buffer(8)]],\n"
    "                           device float *aty_tmp [[buffer(9)]],\n"
    "                           device float2 *red [[buffer(10)]],\n"
    "                           device const LpIterState *sts [[buffer(11)]],\n"
    "                           device LpGlobalState *g [[buffer(12)]],\n"
    "                           constant PdlpP &P [[buffer(13)]],\n"
    "                           uint2 gid [[thread_position_in_grid]],\n"
    "                           uint2 gsz [[threads_per_grid]],\n"
    "                           uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                           uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                           uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch) return;\n"
    "    LpIterState st = sts[b];\n"
    "    if (st.converged != 0u) return;\n"
    "    ulong bn = (ulong)P.n_batch * P.n;\n"
    "    ulong bm = (ulong)P.n_batch * P.m;\n"
    "    ulong offn = (ulong)b * P.n;\n"
    "    device const float *x_cur = x_buf + (ulong)st.slot * bn + offn;\n"
    "    device float *x_new = x_buf + (ulong)(st.slot ^ 1u) * bn + offn;\n"
    "    device const float *y_cur = y_buf + (ulong)st.slot * bm + (ulong)b * P.m;\n"
    "    device float *x_avg = avg_buf + offn;\n"
    "    device float *aty_b = aty_tmp + offn;\n"
    "    float tau = st.eta / st.omega;\n"
    "    float2 dx2 = float2(0.0f, 0.0f);\n"
    "    for (uint j = gid.x; j < P.n; j += gsz.x) {\n"
    "        float xj = x_cur[j];\n"
    "        if (st.accepted != 0u) x_avg[j] = fma(st.last_eta, xj, x_avg[j]);\n"
    "        float aty;\n"
    "        if (P.has_at != 0u) {\n"
    "            float2 acc = float2(0.0f, 0.0f);\n"
    "            for (uint p = at_rp[j], pe = at_rp[j + 1u]; p < pe; p++) {\n"
    "                acc = df_add_f(acc, at_v[p] * y_cur[at_ci[p]]);\n"
    "            }\n"
    "            aty = acc.x + acc.y;\n"
    "        } else {\n"
    "            aty = aty_b[j];\n"
    "            aty_b[j] = 0.0f;\n"
    "        }\n"
    "        float xn = xj - tau * (c[offn + j] - aty);\n"
    "        if (P.has_lx != 0u && xn < l_x[offn + j]) xn = l_x[offn + j];\n"
    "        if (P.has_ux != 0u && xn > u_x[offn + j]) xn = u_x[offn + j];\n"
    "        if (!isfinite(xn)) {\n"
    "            atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        x_new[j] = xn;\n"
    "        float d = xn - xj;\n"
    "        dx2 = df_add_f(dx2, d * d);\n"
    "    }\n"
    "    dx2 = simd_df_sum(dx2);\n"
    "    threadgroup float2 tg[8];\n"
    "    if (sid == 0u) tg[sg_id] = dx2;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s = (sid < 8u) ? tg[sid] : float2(0.0f, 0.0f);\n"
    "        s = simd_df_sum(s);\n"
    "        if (sid == 0u) red[((ulong)b * 8ul + 0ul) * P.red_stride + tgid.x] = s;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_dual(device const uint *a_rp [[buffer(0)]],\n"
    "                         device const uint *a_ci [[buffer(1)]],\n"
    "                         device const float *a_v [[buffer(2)]],\n"
    "                         device const float *l_c [[buffer(3)]],\n"
    "                         device const float *u_c [[buffer(4)]],\n"
    "                         device const float *x_buf [[buffer(5)]],\n"
    "                         device float *y_buf [[buffer(6)]],\n"
    "                         device float *ax_buf [[buffer(7)]],\n"
    "                         device float *avg_buf [[buffer(8)]],\n"
    "                         device float2 *red [[buffer(9)]],\n"
    "                         device const LpIterState *sts [[buffer(10)]],\n"
    "                         device LpGlobalState *g [[buffer(11)]],\n"
    "                         constant PdlpP &P [[buffer(12)]],\n"
    "                         uint2 gid [[thread_position_in_grid]],\n"
    "                         uint2 gsz [[threads_per_grid]],\n"
    "                         uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                         uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                         uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch) return;\n"
    "    LpIterState st = sts[b];\n"
    "    if (st.converged != 0u) return;\n"
    "    ulong bn = (ulong)P.n_batch * P.n;\n"
    "    ulong bm = (ulong)P.n_batch * P.m;\n"
    "    ulong offn = (ulong)b * P.n, offm = (ulong)b * P.m;\n"
    "    device const float *x_new = x_buf + (ulong)(st.slot ^ 1u) * bn + offn;\n"
    "    device const float *y_cur = y_buf + (ulong)st.slot * bm + offm;\n"
    "    device float *y_new = y_buf + (ulong)(st.slot ^ 1u) * bm + offm;\n"
    "    device const float *ax_cur = ax_buf + (ulong)st.slot * bm + offm;\n"
    "    device float *ax_new = ax_buf + (ulong)(st.slot ^ 1u) * bm + offm;\n"
    "    device float *y_avg = avg_buf + 2ul * bn + offm;\n"
    "    device float *ax_avg = avg_buf + 2ul * bn + 2ul * bm + offm;\n"
    "    float sigma = st.eta * st.omega;\n"
    "    float2 dy2 = float2(0.0f, 0.0f), inter = float2(0.0f, 0.0f);\n"
    "    for (uint i = gid.x; i < P.m; i += gsz.x) {\n"
    "        float yi = y_cur[i], axc = ax_cur[i];\n"
    "        if (st.accepted != 0u) {\n"
    "            y_avg[i] = fma(st.last_eta, yi, y_avg[i]);\n"
    "            ax_avg[i] = fma(st.last_eta, axc, ax_avg[i]);\n"
    "        }\n"
    "        float2 acc = float2(0.0f, 0.0f);\n"
    "        for (uint p = a_rp[i], pe = a_rp[i + 1u]; p < pe; p++) {\n"
    "            acc = df_add_f(acc, a_v[p] * x_new[a_ci[p]]);\n"
    "        }\n"
    "        float axn = acc.x + acc.y;\n"
    "        float ax_bar = 2.0f * axn - axc;\n"
    "        float w = yi - sigma * ax_bar;\n"
    "        float yn = 0.0f;\n"
    "        float li = P.has_lc != 0u ? l_c[offm + i] : -INFINITY;\n"
    "        float ui = P.has_uc != 0u ? u_c[offm + i] : INFINITY;\n"
    "        if (isfinite(li) && w + sigma * li > 0.0f) yn = w + sigma * li;\n"
    "        else if (isfinite(ui) && w + sigma * ui < 0.0f) yn = w + sigma * ui;\n"
    "        if (!isfinite(axn) || !isfinite(yn)) {\n"
    "            atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        ax_new[i] = axn; y_new[i] = yn;\n"
    "        float dy = yn - yi, dax = axn - axc;\n"
    "        dy2 = df_add_f(dy2, dy * dy);\n"
    "        inter = df_add_f(inter, dy * dax);\n"
    "    }\n"
    "    dy2 = simd_df_sum(dy2); inter = simd_df_sum(inter);\n"
    "    threadgroup float2 tg0[8], tg1[8];\n"
    "    if (sid == 0u) { tg0[sg_id] = dy2; tg1[sg_id] = inter; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s0 = (sid < 8u) ? tg0[sid] : float2(0.0f, 0.0f);\n"
    "        float2 s1 = (sid < 8u) ? tg1[sid] : float2(0.0f, 0.0f);\n"
    "        s0 = simd_df_sum(s0); s1 = simd_df_sum(s1);\n"
    "        if (sid == 0u) {\n"
    "            red[((ulong)b * 8ul + 1ul) * P.red_stride + tgid.x] = s0;\n"
    "            red[((ulong)b * 8ul + 2ul) * P.red_stride + tgid.x] = s1;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_step_ctrl(device const float2 *red [[buffer(0)]],\n"
    "                              device LpIterState *sts [[buffer(1)]],\n"
    "                              device LpGlobalState *g [[buffer(2)]],\n"
    "                              constant PdlpP &P [[buffer(3)]],\n"
    "                              uint tgid [[threadgroup_position_in_grid]],\n"
    "                              uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = tgid;\n"
    "    if (b >= P.n_batch) return;\n"
    "    LpIterState st = sts[b];\n"
    "    if (st.converged != 0u) return;\n"
    "    float2 dx2 = red_sum_ch(red, b, 0u, P.red_stride, P.ntg_n, sid);\n"
    "    float2 dy2 = red_sum_ch(red, b, 1u, P.red_stride, P.ntg_m, sid);\n"
    "    float2 inter = red_sum_ch(red, b, 2u, P.red_stride, P.ntg_m, sid);\n"
    "    if (sid != 0u) return;\n"
    "    st.iters = P.iter;\n"
    "    float dxs = max(dx2.x + dx2.y, 0.0f);\n"
    "    float dys = max(dy2.x + dy2.y, 0.0f);\n"
    "    float mov = 0.5f * st.omega * dxs + (0.5f / st.omega) * dys;\n"
    "    float ai = fabs(inter.x + inter.y);\n"
    "    float ebar = (ai > 1.0e-30f) ? (mov / ai) : 1.0e12f;\n"
    "    bool no_adapt = (P.flags & 4u) != 0u;\n"
    "    if (!no_adapt && st.eta > 0.99f * ebar && ai > 1.0e-30f) {\n"
    "        st.accepted = 0u;\n"
    "        st.eta = clamp(min(0.8f * ebar, 0.5f * st.eta), 1.0e-7f, 1.0e6f);\n"
    "    } else {\n"
    "        st.slot ^= 1u;\n"
    "        st.last_eta = st.eta;\n"
    "        st.avg_w += st.eta;\n"
    "        st.accepted = 1u;\n"
    "        st.steps_since_rst += 1u;\n"
    "        if (!no_adapt) {\n"
    "            float grow = st.eta * (1.0f + 0.35f / sqrt((float)P.iter));\n"
    "            st.eta = clamp(min(0.95f * ebar, grow), 1.0e-7f, 1.0e6f);\n"
    "        }\n"
    "    }\n"
    "    sts[b] = st;\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_kkt_m(device const float *l_c [[buffer(0)]],\n"
    "                          device const float *u_c [[buffer(1)]],\n"
    "                          device const float *y_buf [[buffer(2)]],\n"
    "                          device const float *ax_buf [[buffer(3)]],\n"
    "                          device float *avg_buf [[buffer(4)]],\n"
    "                          device float2 *red [[buffer(5)]],\n"
    "                          device const LpIterState *sts [[buffer(6)]],\n"
    "                          device LpGlobalState *g [[buffer(7)]],\n"
    "                          constant PdlpP &P [[buffer(8)]],\n"
    "                          uint2 gid [[thread_position_in_grid]],\n"
    "                          uint2 gsz [[threads_per_grid]],\n"
    "                          uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                          uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                          uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch) return;\n"
    "    LpIterState st = sts[b];\n"
    "    if (st.converged != 0u) return;\n"
    "    ulong bn = (ulong)P.n_batch * P.n, bm = (ulong)P.n_batch * P.m;\n"
    "    ulong offm = (ulong)b * P.m;\n"
    "    device const float *y_cur = y_buf + (ulong)st.slot * bm + offm;\n"
    "    device const float *ax_cur = ax_buf + (ulong)st.slot * bm + offm;\n"
    "    device float *y_avg = avg_buf + 2ul * bn + offm;\n"
    "    device float *ax_avg = avg_buf + 2ul * bn + 2ul * bm + offm;\n"
    "    float inv_w = (st.avg_w > 0.0f) ? (1.0f / st.avg_w) : 0.0f;\n"
    "    float rp_c = 0.0f, rp_a = 0.0f;\n"
    "    float2 hc_c = float2(0.0f, 0.0f), hc_a = float2(0.0f, 0.0f);\n"
    "    for (uint i = gid.x; i < P.m; i += gsz.x) {\n"
    "        float yi = y_cur[i], axi = ax_cur[i];\n"
    "        float ya = y_avg[i], axa = ax_avg[i];\n"
    "        if (st.accepted != 0u) {\n"
    "            ya = fma(st.last_eta, yi, ya); y_avg[i] = ya;\n"
    "            axa = fma(st.last_eta, axi, axa); ax_avg[i] = axa;\n"
    "        }\n"
    "        float li = P.has_lc != 0u ? l_c[offm + i] : -INFINITY;\n"
    "        float ui = P.has_uc != 0u ? u_c[offm + i] : INFINITY;\n"
    "        float vc = 0.0f;\n"
    "        if (isfinite(li) && axi < li) vc = max(vc, li - axi);\n"
    "        if (isfinite(ui) && axi > ui) vc = max(vc, axi - ui);\n"
    "        rp_c = max(rp_c, vc);\n"
    "        if (yi > 0.0f && isfinite(li)) hc_c = df_add_f(hc_c, li * yi);\n"
    "        if (yi < 0.0f && isfinite(ui)) hc_c = df_add_f(hc_c, ui * yi);\n"
    "        if (inv_w > 0.0f) {\n"
    "            float ys = ya * inv_w, axs = axa * inv_w;\n"
    "            float va = 0.0f;\n"
    "            if (isfinite(li) && axs < li) va = max(va, li - axs);\n"
    "            if (isfinite(ui) && axs > ui) va = max(va, axs - ui);\n"
    "            rp_a = max(rp_a, va);\n"
    "            if (ys > 0.0f && isfinite(li)) hc_a = df_add_f(hc_a, li * ys);\n"
    "            if (ys < 0.0f && isfinite(ui)) hc_a = df_add_f(hc_a, ui * ys);\n"
    "        }\n"
    "    }\n"
    "    rp_c = simd_max(rp_c); rp_a = simd_max(rp_a);\n"
    "    hc_c = simd_df_sum(hc_c); hc_a = simd_df_sum(hc_a);\n"
    "    threadgroup float tmr[8], tma[8]; threadgroup float2 thc[8], tha[8];\n"
    "    if (sid == 0u) { tmr[sg_id] = rp_c; tma[sg_id] = rp_a; thc[sg_id] = hc_c; tha[sg_id] = hc_a; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float rc = simd_max((sid < 8u) ? tmr[sid] : 0.0f);\n"
    "        float ra = simd_max((sid < 8u) ? tma[sid] : 0.0f);\n"
    "        float2 sc = simd_df_sum((sid < 8u) ? thc[sid] : float2(0.0f, 0.0f));\n"
    "        float2 sa = simd_df_sum((sid < 8u) ? tha[sid] : float2(0.0f, 0.0f));\n"
    "        if (sid == 0u) {\n"
    "            red[((ulong)b * 8ul + 1ul) * P.red_stride + tgid.x] = sc;\n"
    "            red[((ulong)b * 8ul + 3ul) * P.red_stride + tgid.x] = float2(rc, ra);\n"
    "            red[((ulong)b * 8ul + 5ul) * P.red_stride + tgid.x] = sa;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_kkt_aty_avg_csr(device const uint *a_rp [[buffer(0)]],\n"
    "                                    device const uint *a_ci [[buffer(1)]],\n"
    "                                    device const float *a_v [[buffer(2)]],\n"
    "                                    device const float *avg_buf [[buffer(3)]],\n"
    "                                    device atomic_uint *aty_avg [[buffer(4)]],\n"
    "                                    device const LpIterState *sts [[buffer(5)]],\n"
    "                                    device LpGlobalState *g [[buffer(6)]],\n"
    "                                    constant PdlpP &P [[buffer(7)]],\n"
    "                                    uint2 gid [[thread_position_in_grid]],\n"
    "                                    uint2 gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch) return;\n"
    "    LpIterState st = sts[b];\n"
    "    if (st.converged != 0u || st.avg_w <= 0.0f) return;\n"
    "    ulong bn = (ulong)P.n_batch * P.n;\n"
    "    device const float *y_avg = avg_buf + 2ul * bn + (ulong)b * P.m;\n"
    "    device atomic_uint *out = aty_avg + (ulong)b * P.n;\n"
    "    float inv_w = 1.0f / st.avg_w;\n"
    "    for (uint i = gid.x; i < P.m; i += gsz.x) {\n"
    "        float yi = y_avg[i] * inv_w;\n"
    "        if (yi == 0.0f) continue;\n"
    "        for (uint p = a_rp[i], pe = a_rp[i + 1u]; p < pe; p++) {\n"
    "            atomic_add_f32(&out[a_ci[p]], a_v[p] * yi);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_kkt_n(device const uint *at_rp [[buffer(0)]],\n"
    "                          device const uint *at_ci [[buffer(1)]],\n"
    "                          device const float *at_v [[buffer(2)]],\n"
    "                          device const float *c [[buffer(3)]],\n"
    "                          device const float *l_x [[buffer(4)]],\n"
    "                          device const float *u_x [[buffer(5)]],\n"
    "                          device const float *x_buf [[buffer(6)]],\n"
    "                          device const float *y_buf [[buffer(7)]],\n"
    "                          device float *avg_buf [[buffer(8)]],\n"
    "                          device float *aty_cur [[buffer(9)]],\n"
    "                          device float *aty_avg [[buffer(10)]],\n"
    "                          device float2 *red [[buffer(11)]],\n"
    "                          device const LpIterState *sts [[buffer(12)]],\n"
    "                          device LpGlobalState *g [[buffer(13)]],\n"
    "                          constant PdlpP &P [[buffer(14)]],\n"
    "                          uint2 gid [[thread_position_in_grid]],\n"
    "                          uint2 gsz [[threads_per_grid]],\n"
    "                          uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                          uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                          uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch) return;\n"
    "    LpIterState st = sts[b];\n"
    "    if (st.converged != 0u) return;\n"
    "    ulong bn = (ulong)P.n_batch * P.n, bm = (ulong)P.n_batch * P.m;\n"
    "    ulong offn = (ulong)b * P.n, offm = (ulong)b * P.m;\n"
    "    device const float *x_cur = x_buf + (ulong)st.slot * bn + offn;\n"
    "    device const float *y_cur = y_buf + (ulong)st.slot * bm + offm;\n"
    "    device float *x_avg = avg_buf + offn;\n"
    "    device const float *y_avg = avg_buf + 2ul * bn + offm;\n"
    "    float inv_w = (st.avg_w > 0.0f) ? (1.0f / st.avg_w) : 0.0f;\n"
    "    float rd_c = 0.0f, rd_a = 0.0f;\n"
    "    float2 po_c = float2(0.0f, 0.0f), hx_c = float2(0.0f, 0.0f);\n"
    "    float2 po_a = float2(0.0f, 0.0f), hx_a = float2(0.0f, 0.0f);\n"
    "    for (uint j = gid.x; j < P.n; j += gsz.x) {\n"
    "        float xj = x_cur[j], xa = x_avg[j];\n"
    "        if (st.accepted != 0u) { xa = fma(st.last_eta, xj, xa); x_avg[j] = xa; }\n"
    "        float cj = c[offn + j];\n"
    "        float atyc, atya = 0.0f;\n"
    "        if (P.has_at != 0u) {\n"
    "            float2 ac = float2(0.0f, 0.0f), aa = float2(0.0f, 0.0f);\n"
    "            for (uint p = at_rp[j], pe = at_rp[j + 1u]; p < pe; p++) {\n"
    "                uint row = at_ci[p]; float av = at_v[p];\n"
    "                ac = df_add_f(ac, av * y_cur[row]);\n"
    "                if (inv_w > 0.0f) aa = df_add_f(aa, av * (y_avg[row] * inv_w));\n"
    "            }\n"
    "            atyc = ac.x + ac.y; atya = aa.x + aa.y;\n"
    "        } else {\n"
    "            atyc = aty_cur[offn + j]; aty_cur[offn + j] = 0.0f;\n"
    "            atya = aty_avg[offn + j]; aty_avg[offn + j] = 0.0f;\n"
    "        }\n"
    "        float lx = P.has_lx != 0u ? l_x[offn + j] : -INFINITY;\n"
    "        float ux = P.has_ux != 0u ? u_x[offn + j] : INFINITY;\n"
    "        po_c = df_add_f(po_c, cj * xj);\n"
    "        float rc = cj - atyc;\n"
    "        float lamc = (isfinite(lx) && isfinite(ux)) ? rc\n"
    "                   : (isfinite(lx) ? max(rc, 0.0f)\n"
    "                   : (isfinite(ux) ? min(rc, 0.0f) : 0.0f));\n"
    "        rd_c = max(rd_c, fabs(rc - lamc));\n"
    "        if (lamc > 0.0f && isfinite(lx)) hx_c = df_add_f(hx_c, lx * lamc);\n"
    "        if (lamc < 0.0f && isfinite(ux)) hx_c = df_add_f(hx_c, ux * lamc);\n"
    "        if (inv_w > 0.0f) {\n"
    "            float xs = xa * inv_w;\n"
    "            po_a = df_add_f(po_a, cj * xs);\n"
    "            float ra = cj - atya;\n"
    "            float lama = (isfinite(lx) && isfinite(ux)) ? ra\n"
    "                       : (isfinite(lx) ? max(ra, 0.0f)\n"
    "                       : (isfinite(ux) ? min(ra, 0.0f) : 0.0f));\n"
    "            rd_a = max(rd_a, fabs(ra - lama));\n"
    "            if (lama > 0.0f && isfinite(lx)) hx_a = df_add_f(hx_a, lx * lama);\n"
    "            if (lama < 0.0f && isfinite(ux)) hx_a = df_add_f(hx_a, ux * lama);\n"
    "        }\n"
    "    }\n"
    "    rd_c = simd_max(rd_c); rd_a = simd_max(rd_a);\n"
    "    po_c = simd_df_sum(po_c); hx_c = simd_df_sum(hx_c);\n"
    "    po_a = simd_df_sum(po_a); hx_a = simd_df_sum(hx_a);\n"
    "    threadgroup float trc[8], tra[8];\n"
    "    threadgroup float2 tpc[8], thc[8], tpa[8], tha[8];\n"
    "    if (sid == 0u) {\n"
    "        trc[sg_id] = rd_c; tra[sg_id] = rd_a;\n"
    "        tpc[sg_id] = po_c; thc[sg_id] = hx_c;\n"
    "        tpa[sg_id] = po_a; tha[sg_id] = hx_a;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float r0 = simd_max((sid < 8u) ? trc[sid] : 0.0f);\n"
    "        float r1 = simd_max((sid < 8u) ? tra[sid] : 0.0f);\n"
    "        float2 s0 = simd_df_sum((sid < 8u) ? tpc[sid] : float2(0.0f, 0.0f));\n"
    "        float2 s2 = simd_df_sum((sid < 8u) ? thc[sid] : float2(0.0f, 0.0f));\n"
    "        float2 s4 = simd_df_sum((sid < 8u) ? tpa[sid] : float2(0.0f, 0.0f));\n"
    "        float2 s6 = simd_df_sum((sid < 8u) ? tha[sid] : float2(0.0f, 0.0f));\n"
    "        if (sid == 0u) {\n"
    "            red[((ulong)b * 8ul + 0ul) * P.red_stride + tgid.x] = s0;\n"
    "            red[((ulong)b * 8ul + 2ul) * P.red_stride + tgid.x] = s2;\n"
    "            red[((ulong)b * 8ul + 4ul) * P.red_stride + tgid.x] = s4;\n"
    "            red[((ulong)b * 8ul + 6ul) * P.red_stride + tgid.x] = s6;\n"
    "            red[((ulong)b * 8ul + 7ul) * P.red_stride + tgid.x] = float2(r0, r1);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_kkt_ctrl(device const float2 *red [[buffer(0)]],\n"
    "                             device LpIterState *sts [[buffer(1)]],\n"
    "                             device LpGlobalState *g [[buffer(2)]],\n"
    "                             constant PdlpP &P [[buffer(3)]],\n"
    "                             uint tgid [[threadgroup_position_in_grid]],\n"
    "                             uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = tgid;\n"
    "    if (b >= P.n_batch) return;\n"
    "    LpIterState st = sts[b];\n"
    "    if (st.converged != 0u) return;\n"
    "    float2 poc = red_sum_ch(red, b, 0u, P.red_stride, P.ntg_n, sid);\n"
    "    float2 hcc = red_sum_ch(red, b, 1u, P.red_stride, P.ntg_m, sid);\n"
    "    float2 hxc = red_sum_ch(red, b, 2u, P.red_stride, P.ntg_n, sid);\n"
    "    float2 rp = red_max_ch(red, b, 3u, P.red_stride, P.ntg_m, sid);\n"
    "    float2 poa = red_sum_ch(red, b, 4u, P.red_stride, P.ntg_n, sid);\n"
    "    float2 hca = red_sum_ch(red, b, 5u, P.red_stride, P.ntg_m, sid);\n"
    "    float2 hxa = red_sum_ch(red, b, 6u, P.red_stride, P.ntg_n, sid);\n"
    "    float2 rd = red_max_ch(red, b, 7u, P.red_stride, P.ntg_n, sid);\n"
    "    if (sid != 0u) return;\n"
    "    st.accepted = 0u;\n"
    "    st.do_restart = 0u;\n"
    "    float pc = poc.x + poc.y;\n"
    "    float dc = (hcc.x + hcc.y) + (hxc.x + hxc.y);\n"
    "    float rel_pc = rp.x / (1.0f + st.b_inf);\n"
    "    float rel_dc = rd.x / (1.0f + st.c_inf);\n"
    "    float rel_gc = fabs(pc - dc) / (1.0f + fabs(pc) + fabs(dc));\n"
    "    float sc_c = max(rel_pc, max(rel_dc, rel_gc));\n"
    "    bool use_avg = false;\n"
    "    float p_win = pc, d_win = dc, rp_w = rel_pc, rd_w = rel_dc, rg_w = rel_gc, sc_w = sc_c;\n"
    "    if (st.avg_w > 0.0f) {\n"
    "        float pa = poa.x + poa.y;\n"
    "        float da = (hca.x + hca.y) + (hxa.x + hxa.y);\n"
    "        float rel_pa = rp.y / (1.0f + st.b_inf);\n"
    "        float rel_da = rd.y / (1.0f + st.c_inf);\n"
    "        float rel_ga = fabs(pa - da) / (1.0f + fabs(pa) + fabs(da));\n"
    "        float sc_a = max(rel_pa, max(rel_da, rel_ga));\n"
    "        if (sc_a < sc_c) {\n"
    "            use_avg = true;\n"
    "            p_win = pa; d_win = da; rp_w = rel_pa; rd_w = rel_da; rg_w = rel_ga; sc_w = sc_a;\n"
    "        }\n"
    "    }\n"
    "    st.p_obj = p_win; st.d_obj = d_win;\n"
    "    st.rel_p = rp_w; st.rel_d = rd_w; st.rel_gap = rg_w;\n"
    "    st.use_avg_win = use_avg ? 1u : 0u;\n"
    "    bool fixed_it = (P.flags & 1u) != 0u;\n"
    "    bool no_rst = (P.flags & 2u) != 0u;\n"
    "    if (!isfinite(sc_w) || !isfinite(p_win) || !isfinite(d_win)) {\n"
    "        atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "        st.status = 4u;\n"
    "        if (!fixed_it) st.converged = 2u;\n"
    "    } else if (rp_w <= P.tol_p && rd_w <= P.tol_d && rg_w <= P.tol_g) {\n"
    "        st.status = 0u;\n"
    "        if (!fixed_it) st.converged = 1u;\n"
    "    } else {\n"
    "        st.status = 1u;\n"
    "        if (!no_rst && P.iter < P.max_iters) {\n"
    "            if (st.kkt_at_rst >= 0.5f * FLT_MAX) {\n"
    "                st.kkt_at_rst = sc_w; st.kkt_prev = sc_w;\n"
    "            } else {\n"
    "                uint art = max(64u, (uint)(0.36f * (float)P.iter));\n"
    "                bool dr = (sc_w <= 0.2f * st.kkt_at_rst) ||\n"
    "                          (sc_w <= 0.8f * st.kkt_at_rst && sc_w > st.kkt_prev) ||\n"
    "                          (st.steps_since_rst >= art);\n"
    "                if (dr) { st.do_restart = 1u; st.kkt_at_rst = sc_w; }\n"
    "                st.kkt_prev = sc_w;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    sts[b] = st;\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_apply_rst_n(device float *x_buf [[buffer(0)]],\n"
    "                                device float *avg_buf [[buffer(1)]],\n"
    "                                device float2 *red [[buffer(2)]],\n"
    "                                device const LpIterState *sts [[buffer(3)]],\n"
    "                                device LpGlobalState *g [[buffer(4)]],\n"
    "                                constant PdlpP &P [[buffer(5)]],\n"
    "                                uint2 gid [[thread_position_in_grid]],\n"
    "                                uint2 gsz [[threads_per_grid]],\n"
    "                                uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                                uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                                uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch) return;\n"
    "    LpIterState st = sts[b];\n"
    "    bool copy_win = ((st.converged == 1u || P.iter == P.max_iters) && st.use_avg_win != 0u && st.avg_w > 0.0f);\n"
    "    if (st.do_restart == 0u && !copy_win) return;\n"
    "    ulong bn = (ulong)P.n_batch * P.n, offn = (ulong)b * P.n;\n"
    "    device float *x_cur = x_buf + (ulong)st.slot * bn + offn;\n"
    "    device float *x_avg = avg_buf + offn;\n"
    "    device float *x_rst = avg_buf + bn + offn;\n"
    "    float inv_w = (st.avg_w > 0.0f) ? (1.0f / st.avg_w) : 0.0f;\n"
    "    float2 dxr = float2(0.0f, 0.0f);\n"
    "    for (uint j = gid.x; j < P.n; j += gsz.x) {\n"
    "        float xc = x_cur[j];\n"
    "        if ((copy_win || (st.do_restart != 0u && st.use_avg_win != 0u)) && inv_w > 0.0f) {\n"
    "            xc = x_avg[j] * inv_w;\n"
    "            x_cur[j] = xc;\n"
    "        }\n"
    "        if (st.do_restart != 0u) {\n"
    "            float d = xc - x_rst[j];\n"
    "            dxr = df_add_f(dxr, d * d);\n"
    "            x_rst[j] = xc; x_avg[j] = 0.0f;\n"
    "        }\n"
    "    }\n"
    "    dxr = simd_df_sum(dxr);\n"
    "    threadgroup float2 tg[8];\n"
    "    if (sid == 0u) tg[sg_id] = dxr;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s = simd_df_sum((sid < 8u) ? tg[sid] : float2(0.0f, 0.0f));\n"
    "        if (sid == 0u) red[((ulong)b * 8ul + 0ul) * P.red_stride + tgid.x] = s;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_apply_rst_m(device float *y_buf [[buffer(0)]],\n"
    "                                device float *ax_buf [[buffer(1)]],\n"
    "                                device float *avg_buf [[buffer(2)]],\n"
    "                                device float2 *red [[buffer(3)]],\n"
    "                                device const LpIterState *sts [[buffer(4)]],\n"
    "                                device LpGlobalState *g [[buffer(5)]],\n"
    "                                constant PdlpP &P [[buffer(6)]],\n"
    "                                uint2 gid [[thread_position_in_grid]],\n"
    "                                uint2 gsz [[threads_per_grid]],\n"
    "                                uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                                uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                                uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch) return;\n"
    "    LpIterState st = sts[b];\n"
    "    bool copy_win = ((st.converged == 1u || P.iter == P.max_iters) && st.use_avg_win != 0u && st.avg_w > 0.0f);\n"
    "    if (st.do_restart == 0u && !copy_win) return;\n"
    "    ulong bn = (ulong)P.n_batch * P.n, bm = (ulong)P.n_batch * P.m;\n"
    "    ulong offm = (ulong)b * P.m;\n"
    "    device float *y_cur = y_buf + (ulong)st.slot * bm + offm;\n"
    "    device float *ax_cur = ax_buf + (ulong)st.slot * bm + offm;\n"
    "    device float *y_avg = avg_buf + 2ul * bn + offm;\n"
    "    device float *y_rst = avg_buf + 2ul * bn + bm + offm;\n"
    "    device float *ax_avg = avg_buf + 2ul * bn + 2ul * bm + offm;\n"
    "    float inv_w = (st.avg_w > 0.0f) ? (1.0f / st.avg_w) : 0.0f;\n"
    "    float2 dyr = float2(0.0f, 0.0f);\n"
    "    for (uint i = gid.x; i < P.m; i += gsz.x) {\n"
    "        float yc = y_cur[i];\n"
    "        if ((copy_win || (st.do_restart != 0u && st.use_avg_win != 0u)) && inv_w > 0.0f) {\n"
    "            yc = y_avg[i] * inv_w; y_cur[i] = yc;\n"
    "            ax_cur[i] = ax_avg[i] * inv_w;\n"
    "        }\n"
    "        if (st.do_restart != 0u) {\n"
    "            float d = yc - y_rst[i];\n"
    "            dyr = df_add_f(dyr, d * d);\n"
    "            y_rst[i] = yc; y_avg[i] = 0.0f; ax_avg[i] = 0.0f;\n"
    "        }\n"
    "    }\n"
    "    dyr = simd_df_sum(dyr);\n"
    "    threadgroup float2 tg[8];\n"
    "    if (sid == 0u) tg[sg_id] = dyr;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s = simd_df_sum((sid < 8u) ? tg[sid] : float2(0.0f, 0.0f));\n"
    "        if (sid == 0u) red[((ulong)b * 8ul + 1ul) * P.red_stride + tgid.x] = s;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_finish_rst(device const float2 *red [[buffer(0)]],\n"
    "                               device LpIterState *sts [[buffer(1)]],\n"
    "                               device IndArgs *ind [[buffer(2)]],\n"
    "                               device LpGlobalState *g [[buffer(3)]],\n"
    "                               constant PdlpP &P [[buffer(4)]],\n"
    "                               uint tgid [[threadgroup_position_in_grid]],\n"
    "                               uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = tgid;\n"
    "    if (b >= P.n_batch) return;\n"
    "    LpIterState st = sts[b];\n"
    "    if (st.do_restart != 0u) {\n"
    "        float2 dxr = red_sum_ch(red, b, 0u, P.red_stride, P.ntg_n, sid);\n"
    "        float2 dyr = red_sum_ch(red, b, 1u, P.red_stride, P.ntg_m, sid);\n"
    "        if (sid == 0u) {\n"
    "            float dx = sqrt(max(dxr.x + dxr.y, 0.0f));\n"
    "            float dy = sqrt(max(dyr.x + dyr.y, 0.0f));\n"
    "            if (dx > 1.0e-10f && dy > 1.0e-10f) {\n"
    "                float lw = 0.8f * log(st.omega) + 0.2f * log(dy / dx);\n"
    "                sts[b].omega = clamp(exp(lw), 1.0e-4f, 1.0e4f);\n"
    "            }\n"
    "            sts[b].avg_w = 0.0f; sts[b].steps_since_rst = 0u;\n"
    "            sts[b].restarts = st.restarts + 1u; sts[b].do_restart = 0u;\n"
    "        }\n"
    "    } else if (sid == 0u && st.converged == 1u && st.use_avg_win != 0u) {\n"
    "        sts[b].avg_w = 0.0f;\n"
    "    }\n"
    "    if (b == 0u && sid == 0u) {\n"
    "        bool any_run = false;\n"
    "        for (uint k = 0u; k < P.n_batch; k++) {\n"
    "            if (sts[k].converged == 0u) { any_run = true; break; }\n"
    "        }\n"
    "        if (!any_run) {\n"
    "            ind[0] = IndArgs{0u, 1u, 1u};\n"
    "            ind[1] = IndArgs{0u, 1u, 1u};\n"
    "            ind[2] = IndArgs{0u, 1u, 1u};\n"
    "            ind[3] = IndArgs{0u, 1u, 1u};\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Farkas infeasibility check (primal & dual) for PDLP.\n"
    "kernel void lp_pdlp_infeas_prep(device const float *l_c [[buffer(0)]],\n"
    "                                device const float *u_c [[buffer(1)]],\n"
    "                                device const float *x_buf [[buffer(2)]],\n"
    "                                device const float *y_buf [[buffer(3)]],\n"
    "                                device const float *avg_buf [[buffer(4)]],\n"
    "                                device float *x_ray [[buffer(5)]],\n"
    "                                device float *y_ray [[buffer(6)]],\n"
    "                                device float2 *red [[buffer(7)]],\n"
    "                                device const LpIterState *sts [[buffer(8)]],\n"
    "                                device LpGlobalState *g [[buffer(9)]],\n"
    "                                constant PdlpP &P [[buffer(10)]],\n"
    "                                uint2 gid [[thread_position_in_grid]],\n"
    "                                uint2 gsz [[threads_per_grid]],\n"
    "                                uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                                uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                                uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch || sts[b].converged != 0u) return;\n"
    "    LpIterState st = sts[b];\n"
    "    ulong bn = (ulong)P.n_batch * P.n, bm = (ulong)P.n_batch * P.m;\n"
    "    ulong offn = (ulong)b * P.n, offm = (ulong)b * P.m;\n"
    "    device const float *x_cur = x_buf + (ulong)st.slot * bn + offn;\n"
    "    device const float *y_cur = y_buf + (ulong)st.slot * bm + offm;\n"
    "    device const float *x_rst = avg_buf + bn + offn;\n"
    "    device const float *y_rst = avg_buf + 2ul * bn + bm + offm;\n"
    "    float xmx = 0.0f, ymx = 0.0f;\n"
    "    for (uint j = gid.x; j < P.n; j += gsz.x) {\n"
    "        float xr = x_cur[j] - x_rst[j];\n"
    "        x_ray[offn + j] = xr;\n"
    "        xmx = max(xmx, fabs(xr));\n"
    "    }\n"
    "    for (uint i = gid.x; i < P.m; i += gsz.x) {\n"
    "        float yr = y_cur[i] - y_rst[i];\n"
    "        float li = P.has_lc != 0u ? l_c[offm + i] : -INFINITY;\n"
    "        float ui = P.has_uc != 0u ? u_c[offm + i] : INFINITY;\n"
    "        if (!isfinite(li) && yr > 0.0f) yr = 0.0f;\n"
    "        if (!isfinite(ui) && yr < 0.0f) yr = 0.0f;\n"
    "        y_ray[offm + i] = yr;\n"
    "        ymx = max(ymx, fabs(yr));\n"
    "    }\n"
    "    xmx = simd_max(xmx); ymx = simd_max(ymx);\n"
    "    threadgroup float tx[8], ty[8];\n"
    "    if (sid == 0u) { tx[sg_id] = xmx; ty[sg_id] = ymx; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float mx0 = simd_max((sid < 8u) ? tx[sid] : 0.0f);\n"
    "        float my0 = simd_max((sid < 8u) ? ty[sid] : 0.0f);\n"
    "        if (sid == 0u) {\n"
    "            red[((ulong)b * 8ul + 3ul) * P.red_stride + tgid.x] = float2(mx0, my0);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_infeas_eval(device const uint *a_rp [[buffer(0)]],\n"
    "                                device const uint *a_ci [[buffer(1)]],\n"
    "                                device const float *a_v [[buffer(2)]],\n"
    "                                device const uint *at_rp [[buffer(3)]],\n"
    "                                device const uint *at_ci [[buffer(4)]],\n"
    "                                device const float *at_v [[buffer(5)]],\n"
    "                                device const float *c [[buffer(6)]],\n"
    "                                device const float *l_c [[buffer(7)]],\n"
    "                                device const float *u_c [[buffer(8)]],\n"
    "                                device const float *l_x [[buffer(9)]],\n"
    "                                device const float *u_x [[buffer(10)]],\n"
    "                                device const float *x_ray [[buffer(11)]],\n"
    "                                device const float *y_ray [[buffer(12)]],\n"
    "                                device float *aty_ray [[buffer(13)]],\n"
    "                                device float2 *red [[buffer(14)]],\n"
    "                                device const LpIterState *sts [[buffer(15)]],\n"
    "                                device LpGlobalState *g [[buffer(16)]],\n"
    "                                constant PdlpP &P [[buffer(17)]],\n"
    "                                uint2 gid [[thread_position_in_grid]],\n"
    "                                uint2 gsz [[threads_per_grid]],\n"
    "                                uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                                uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                                uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch || sts[b].converged != 0u) return;\n"
    "    uint ntg_p = max(P.ntg_n, P.ntg_m);\n"
    "    float2 nrm = red_max_ch(red, b, 3u, P.red_stride, ntg_p, sid);\n"
    "    float inv_x = (nrm.x > 1.0e-8f) ? (1.0f / nrm.x) : 0.0f;\n"
    "    float inv_y = (nrm.y > 1.0e-8f) ? (1.0f / nrm.y) : 0.0f;\n"
    "    ulong offn = (ulong)b * P.n, offm = (ulong)b * P.m;\n"
    "    float2 hc = float2(0.0f, 0.0f), hx = float2(0.0f, 0.0f), cu = float2(0.0f, 0.0f);\n"
    "    float rd_p = 0.0f, viol_d = 0.0f;\n"
    "    for (uint i = gid.x; i < P.m; i += gsz.x) {\n"
    "        float li = P.has_lc != 0u ? l_c[offm + i] : -INFINITY;\n"
    "        float ui = P.has_uc != 0u ? u_c[offm + i] : INFINITY;\n"
    "        if (inv_y > 0.0f) {\n"
    "            float vi = y_ray[offm + i] * inv_y;\n"
    "            if (vi > 0.0f && isfinite(li)) hc = df_add_f(hc, li * vi);\n"
    "            if (vi < 0.0f && isfinite(ui)) hc = df_add_f(hc, ui * vi);\n"
    "        }\n"
    "        if (inv_x > 0.0f) {\n"
    "            float2 acc = float2(0.0f, 0.0f);\n"
    "            for (uint p = a_rp[i], pe = a_rp[i + 1u]; p < pe; p++) {\n"
    "                acc = df_add_f(acc, a_v[p] * (x_ray[offn + a_ci[p]] * inv_x));\n"
    "            }\n"
    "            float aui = acc.x + acc.y;\n"
    "            if (isfinite(li) && aui < 0.0f) viol_d = max(viol_d, -aui);\n"
    "            if (isfinite(ui) && aui > 0.0f) viol_d = max(viol_d, aui);\n"
    "        }\n"
    "    }\n"
    "    for (uint j = gid.x; j < P.n; j += gsz.x) {\n"
    "        float lx = P.has_lx != 0u ? l_x[offn + j] : -INFINITY;\n"
    "        float ux = P.has_ux != 0u ? u_x[offn + j] : INFINITY;\n"
    "        float aty_j = 0.0f;\n"
    "        if (P.has_at == 0u) {\n"
    "            aty_j = aty_ray[offn + j];\n"
    "            aty_ray[offn + j] = 0.0f;\n"
    "        }\n"
    "        if (inv_y > 0.0f) {\n"
    "            float r;\n"
    "            if (P.has_at != 0u) {\n"
    "                float2 acc = float2(0.0f, 0.0f);\n"
    "                for (uint p = at_rp[j], pe = at_rp[j + 1u]; p < pe; p++) {\n"
    "                    acc = df_add_f(acc, at_v[p] * (y_ray[offm + at_ci[p]] * inv_y));\n"
    "                }\n"
    "                r = -(acc.x + acc.y);\n"
    "            } else {\n"
    "                r = -(aty_j * inv_y);\n"
    "            }\n"
    "            float lam = (isfinite(lx) && isfinite(ux)) ? r\n"
    "                      : (isfinite(lx) ? max(r, 0.0f)\n"
    "                      : (isfinite(ux) ? min(r, 0.0f) : 0.0f));\n"
    "            rd_p = max(rd_p, fabs(r - lam));\n"
    "            if (lam > 0.0f && isfinite(lx)) hx = df_add_f(hx, lx * lam);\n"
    "            if (lam < 0.0f && isfinite(ux)) hx = df_add_f(hx, ux * lam);\n"
    "        }\n"
    "        if (inv_x > 0.0f) {\n"
    "            float uj = x_ray[offn + j] * inv_x;\n"
    "            cu = df_add_f(cu, c[offn + j] * uj);\n"
    "            if (isfinite(lx) && uj < 0.0f) viol_d = max(viol_d, -uj);\n"
    "            if (isfinite(ux) && uj > 0.0f) viol_d = max(viol_d, uj);\n"
    "        }\n"
    "    }\n"
    "    hc = simd_df_sum(hc); hx = simd_df_sum(hx); cu = simd_df_sum(cu);\n"
    "    rd_p = simd_max(rd_p); viol_d = simd_max(viol_d);\n"
    "    threadgroup float2 thc[8], thx[8], tcu[8]; threadgroup float trp[8], tvd[8];\n"
    "    if (sid == 0u) {\n"
    "        thc[sg_id] = hc; thx[sg_id] = hx; tcu[sg_id] = cu;\n"
    "        trp[sg_id] = rd_p; tvd[sg_id] = viol_d;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s0 = simd_df_sum((sid < 8u) ? thc[sid] : float2(0.0f, 0.0f));\n"
    "        float2 s1 = simd_df_sum((sid < 8u) ? thx[sid] : float2(0.0f, 0.0f));\n"
    "        float2 s2 = simd_df_sum((sid < 8u) ? tcu[sid] : float2(0.0f, 0.0f));\n"
    "        float m0 = simd_max((sid < 8u) ? trp[sid] : 0.0f);\n"
    "        float m1 = simd_max((sid < 8u) ? tvd[sid] : 0.0f);\n"
    "        if (sid == 0u) {\n"
    "            red[((ulong)b * 8ul + 4ul) * P.red_stride + tgid.x] = df_add(s0, s1);\n"
    "            red[((ulong)b * 8ul + 5ul) * P.red_stride + tgid.x] = s2;\n"
    "            red[((ulong)b * 8ul + 6ul) * P.red_stride + tgid.x] = float2(m0, m1);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_infeas_ctrl(device const float2 *red [[buffer(0)]],\n"
    "                                device LpIterState *sts [[buffer(1)]],\n"
    "                                device LpGlobalState *g [[buffer(2)]],\n"
    "                                constant PdlpP &P [[buffer(3)]],\n"
    "                                uint tgid [[threadgroup_position_in_grid]],\n"
    "                                uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = tgid;\n"
    "    if (b >= P.n_batch || sts[b].converged != 0u) return;\n"
    "    uint ntg_p = max(P.ntg_n, P.ntg_m);\n"
    "    float2 nrm = red_max_ch(red, b, 3u, P.red_stride, ntg_p, sid);\n"
    "    float2 dhom = red_sum_ch(red, b, 4u, P.red_stride, ntg_p, sid);\n"
    "    float2 cu = red_sum_ch(red, b, 5u, P.red_stride, ntg_p, sid);\n"
    "    float2 viol = red_max_ch(red, b, 6u, P.red_stride, ntg_p, sid);\n"
    "    if (sid != 0u) return;\n"
    "    LpIterState st = sts[b];\n"
    "    bool fixed_it = (P.flags & 1u) != 0u;\n"
    "    float dh = dhom.x + dhom.y, cuf = cu.x + cu.y;\n"
    "    if (nrm.y > 1.0e-8f && dh > 1.0e-5f && viol.x <= 1.0e-4f * dh) {\n"
    "        st.status = 2u; st.do_restart = 0u;\n"
    "        if (!fixed_it) st.converged = 3u;\n"
    "        sts[b] = st;\n"
    "    } else if (nrm.x > 1.0e-8f && cuf < -1.0e-5f && viol.y <= 1.0e-4f * (-cuf)) {\n"
    "        st.status = 3u; st.do_restart = 0u;\n"
    "        if (!fixed_it) st.converged = 4u;\n"
    "        sts[b] = st;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_pdlp_copy_out(device const float *x_buf [[buffer(0)]],\n"
    "                             device const float *y_buf [[buffer(1)]],\n"
    "                             device float *x_io [[buffer(2)]],\n"
    "                             device float *y_io [[buffer(3)]],\n"
    "                             device const LpIterState *sts [[buffer(4)]],\n"
    "                             device LpGlobalState *g [[buffer(5)]],\n"
    "                             constant PdlpP &P [[buffer(6)]],\n"
    "                             uint2 gid [[thread_position_in_grid]],\n"
    "                             uint2 gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch) return;\n"
    "    uint sl = sts[b].slot;\n"
    "    ulong bn = (ulong)P.n_batch * P.n, bm = (ulong)P.n_batch * P.m;\n"
    "    ulong offn = (ulong)b * P.n, offm = (ulong)b * P.m;\n"
    "    device const float *xs = x_buf + (ulong)sl * bn + offn;\n"
    "    for (uint j = gid.x; j < P.n; j += gsz.x) x_io[offn + j] = xs[j];\n"
    "    if (P.has_y != 0u) {\n"
    "        device const float *ys = y_buf + (ulong)sl * bm + offm;\n"
    "        for (uint i = gid.x; i < P.m; i += gsz.x) y_io[offm + i] = ys[i];\n"
    "    }\n"
    "}\n";

static const char k_lp_msl_part3[] =
    "\n"
    "// ---------------- Pillar 3: Sparse Convex QP ADMM + Jacobi-PCG ----------------\n"
    "struct QpP {\n"
    "    uint m, n, p_nnz, a_nnz, n_batch, has_at;\n"
    "    uint has_l, has_u, has_z, has_y;\n"
    "    uint red_stride, ntg_n, ntg_m, iter, max_iters, cg_max, flags;\n"
    "    float rho, sigma, alpha, eps_abs, eps_rel, cg_tol;\n"
    "    uint pad0, pad1;\n"
    "};\n"
    "\n"
    "kernel void lp_qp_build_diag(device const uint *p_rp [[buffer(0)]],\n"
    "                             device const uint *p_ci [[buffer(1)]],\n"
    "                             device const float *p_v [[buffer(2)]],\n"
    "                             device const uint *at_rp [[buffer(3)]],\n"
    "                             device const float *at_v [[buffer(4)]],\n"
    "                             device float *diag_buf [[buffer(5)]],\n"
    "                             device LpGlobalState *g [[buffer(6)]],\n"
    "                             constant QpP &P [[buffer(7)]],\n"
    "                             uint gid [[thread_position_in_grid]],\n"
    "                             uint gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    device float *dp = diag_buf;\n"
    "    device float *daa = diag_buf + P.n;\n"
    "    for (uint j = gid; j < P.n; j += gsz) {\n"
    "        float2 dj = float2(0.0f, 0.0f);\n"
    "        for (uint p = p_rp[j], pe = p_rp[j + 1u]; p < pe; p++) {\n"
    "            if (p_ci[p] == j) dj = df_add_f(dj, p_v[p]);\n"
    "        }\n"
    "        float dv = dj.x + dj.y;\n"
    "        if (dv < -1.0e-6f) {\n"
    "            atomic_fetch_or_explicit(&g->err, 2u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        dp[j] = (dv > 0.0f) ? dv : 0.0f;\n"
    "        if (P.m > 0u && P.has_at != 0u) {\n"
    "            float2 s2 = float2(0.0f, 0.0f);\n"
    "            for (uint p = at_rp[j], pe = at_rp[j + 1u]; p < pe; p++) {\n"
    "                float v = at_v[p];\n"
    "                s2 = df_add_f(s2, v * v);\n"
    "            }\n"
    "            float sf = s2.x + s2.y;\n"
    "            if (!isfinite(sf)) {\n"
    "                atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "                return;\n"
    "            }\n"
    "            daa[j] = sf;\n"
    "        } else {\n"
    "            daa[j] = 0.0f;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_qp_diag_aa_csr(device const uint *a_ci [[buffer(0)]],\n"
    "                              device const float *a_v [[buffer(1)]],\n"
    "                              device atomic_uint *daa_u [[buffer(2)]],\n"
    "                              device LpGlobalState *g [[buffer(3)]],\n"
    "                              constant QpP &P [[buffer(4)]],\n"
    "                              uint gid [[thread_position_in_grid]],\n"
    "                              uint gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    for (uint p = gid; p < P.a_nnz; p += gsz) {\n"
    "        float v = a_v[p];\n"
    "        float v2 = v * v;\n"
    "        if (!isfinite(v2)) {\n"
    "            atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        atomic_add_f32(&daa_u[a_ci[p]], v2);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_qp_init_n(device const float *q [[buffer(0)]],\n"
    "                         device const float *x_io [[buffer(1)]],\n"
    "                         device float *x_buf [[buffer(2)]],\n"
    "                         device float2 *red [[buffer(3)]],\n"
    "                         device LpGlobalState *g [[buffer(4)]],\n"
    "                         constant QpP &P [[buffer(5)]],\n"
    "                         uint2 gid [[thread_position_in_grid]],\n"
    "                         uint2 gsz [[threads_per_grid]],\n"
    "                         uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                         uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                         uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch) return;\n"
    "    ulong off = (ulong)b * P.n;\n"
    "    float qinf = 0.0f;\n"
    "    for (uint j = gid.x; j < P.n; j += gsz.x) {\n"
    "        x_buf[off + j] = x_io[off + j];\n"
    "        qinf = max(qinf, fabs(q[off + j]));\n"
    "    }\n"
    "    qinf = simd_max(qinf);\n"
    "    threadgroup float tg[8];\n"
    "    if (sid == 0u) tg[sg_id] = qinf;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float m0 = simd_max((sid < 8u) ? tg[sid] : 0.0f);\n"
    "        if (sid == 0u) red[((ulong)b * 8ul + 0ul) * P.red_stride + tgid.x] = float2(m0, 0.0f);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_qp_init_m(device const uint *a_rp [[buffer(0)]],\n"
    "                         device const uint *a_ci [[buffer(1)]],\n"
    "                         device const float *a_v [[buffer(2)]],\n"
    "                         device const float *l [[buffer(3)]],\n"
    "                         device const float *u [[buffer(4)]],\n"
    "                         device const float *x_buf [[buffer(5)]],\n"
    "                         device const float *z_io [[buffer(6)]],\n"
    "                         device const float *y_io [[buffer(7)]],\n"
    "                         device float *y_buf [[buffer(8)]],\n"
    "                         device LpGlobalState *g [[buffer(9)]],\n"
    "                         constant QpP &P [[buffer(10)]],\n"
    "                         uint2 gid [[thread_position_in_grid]],\n"
    "                         uint2 gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u || P.m == 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch) return;\n"
    "    ulong bm = (ulong)P.n_batch * P.m;\n"
    "    ulong offn = (ulong)b * P.n, offm = (ulong)b * P.m;\n"
    "    device const float *xb = x_buf + offn;\n"
    "    device float *zb = y_buf + offm;\n"
    "    device float *yb = y_buf + bm + offm;\n"
    "    for (uint i = gid.x; i < P.m; i += gsz.x) {\n"
    "        float zi;\n"
    "        if (P.has_z != 0u) {\n"
    "            zi = z_io[offm + i];\n"
    "        } else {\n"
    "            float2 acc = float2(0.0f, 0.0f);\n"
    "            for (uint p = a_rp[i], pe = a_rp[i + 1u]; p < pe; p++) {\n"
    "                acc = df_add_f(acc, a_v[p] * xb[a_ci[p]]);\n"
    "            }\n"
    "            zi = acc.x + acc.y;\n"
    "            float li = P.has_l != 0u ? l[offm + i] : -INFINITY;\n"
    "            float ui = P.has_u != 0u ? u[offm + i] : INFINITY;\n"
    "            if (!isfinite(zi)) {\n"
    "                atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "                return;\n"
    "            }\n"
    "            zi = clamp(zi, li, ui);\n"
    "        }\n"
    "        zb[i] = zi;\n"
    "        yb[i] = (P.has_y != 0u) ? y_io[offm + i] : 0.0f;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_qp_init_ctrl(device const float2 *red [[buffer(0)]],\n"
    "                            device LpIterState *sts [[buffer(1)]],\n"
    "                            device IndArgs *ind [[buffer(2)]],\n"
    "                            device LpGlobalState *g [[buffer(3)]],\n"
    "                            constant QpP &P [[buffer(4)]],\n"
    "                            uint tgid [[threadgroup_position_in_grid]],\n"
    "                            uint sid [[thread_index_in_simdgroup]]) {\n"
    "    uint b = tgid;\n"
    "    if (b >= P.n_batch) return;\n"
    "    uint err = atomic_load_explicit(&g->err, memory_order_relaxed);\n"
    "    float2 qi = red_max_ch(red, b, 0u, P.red_stride, P.ntg_n, sid);\n"
    "    if (sid != 0u) return;\n"
    "    LpIterState s;\n"
    "    s.eta = 0.0f; s.omega = 1.0f; s.last_eta = 0.0f; s.avg_w = 0.0f;\n"
    "    s.kkt_at_rst = 1.0f; s.kkt_prev = 1.0f;\n"
    "    s.b_inf = 0.0f; s.c_inf = qi.x; s.b_l2 = 0.0f; s.c_l2 = 0.0f;\n"
    "    s.p_obj = 0.0f; s.d_obj = 0.0f; s.rel_p = 0.0f; s.rel_d = 0.0f;\n"
    "    s.rel_gap = 0.0f; s.comp_slack = 0.0f;\n"
    "    s.slot = 0u; s.accepted = 0u; s.iters = 0u; s.steps_since_rst = 0u;\n"
    "    s.restarts = 0u; s.status = 1u; s.converged = 0u; s.use_avg_win = 0u;\n"
    "    s.do_restart = 0u; s.cg_done = 0u; s.cg_iters = 0u;\n"
    "    s.rho = P.rho; s.cg_rz = 0.0f; s.cg_alpha = 0.0f; s.cg_beta = 0.0f;\n"
    "    s.cg_thresh = 1.0e-4f;\n"
    "    sts[b] = s;\n"
    "    if (b == 0u) {\n"
    "        uint ok = (err == 0u) ? 1u : 0u;\n"
    "        ind[0] = IndArgs{ok ? P.ntg_n : 0u, P.n_batch, 1u};\n"
    "        ind[1] = IndArgs{(ok && P.m > 0u) ? P.ntg_m : 0u, P.n_batch, 1u};\n"
    "        ind[2] = IndArgs{ok ? P.n_batch : 0u, 1u, 1u};\n"
    "        ind[3] = IndArgs{(ok && P.m > 0u && P.has_at == 0u) ? P.ntg_m : 0u, P.n_batch, 1u};\n"
    "        ind[4] = IndArgs{0u, 1u, 1u};\n"
    "        ind[5] = IndArgs{0u, 1u, 1u};\n"
    "        ind[6] = IndArgs{0u, 1u, 1u};\n"
    "        ind[7] = IndArgs{0u, 1u, 1u};\n"
    "        ind[8] = IndArgs{ok, 1u, 1u};\n"
    "        ind[9] = IndArgs{0u, 1u, 1u};\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_qp_sync_ind(device const LpIterState *sts [[buffer(0)]],\n"
    "                           device IndArgs *ind [[buffer(1)]],\n"
    "                           device LpGlobalState *g [[buffer(2)]],\n"
    "                           constant QpP &P [[buffer(3)]],\n"
    "                           constant uint &mode [[buffer(4)]],\n"
    "                           uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    bool active = false;\n"
    "    for (uint k = sid; k < P.n_batch; k += 32u) {\n"
    "        if (mode == 0u) {\n"
    "            if (sts[k].converged == 0u) active = true;\n"
    "        } else {\n"
    "            if (sts[k].converged == 0u && sts[k].cg_done == 0u && sts[k].accepted == 0u) active = true;\n"
    "        }\n"
    "    }\n"
    "    bool any_act = simd_any(active);\n"
    "    if (sid != 0u) return;\n"
    "    if (mode == 0u) {\n"
    "        if (!any_act) {\n"
    "            ind[0] = IndArgs{0u, 1u, 1u}; ind[1] = IndArgs{0u, 1u, 1u};\n"
    "            ind[2] = IndArgs{0u, 1u, 1u}; ind[3] = IndArgs{0u, 1u, 1u};\n"
    "            ind[8] = IndArgs{0u, 1u, 1u};\n"
    "        }\n"
    "    } else {\n"
    "        uint ok = any_act ? 1u : 0u;\n"
    "        ind[4] = IndArgs{ok ? P.ntg_n : 0u, P.n_batch, 1u};\n"
    "        ind[5] = IndArgs{(ok && P.m > 0u) ? P.ntg_m : 0u, P.n_batch, 1u};\n"
    "        ind[6] = IndArgs{ok ? P.n_batch : 0u, 1u, 1u};\n"
    "        ind[7] = IndArgs{(ok && P.m > 0u && P.has_at == 0u) ? P.ntg_m : 0u, P.n_batch, 1u};\n"
    "        ind[9] = IndArgs{ok, 1u, 1u};\n"
    "    }\n"
    "}\n"
    "\n"
    "// Step 1 of QP ADMM iter: compute ax = A*x and rhs_m = y + rho*(ax - z).\n"
    "kernel void lp_qp_rhs_m(device const uint *a_rp [[buffer(0)]],\n"
    "                        device const uint *a_ci [[buffer(1)]],\n"
    "                        device const float *a_v [[buffer(2)]],\n"
    "                        device const float *x_buf [[buffer(3)]],\n"
    "                        device float *y_buf [[buffer(4)]],\n"
    "                        device const LpIterState *sts [[buffer(5)]],\n"
    "                        device LpGlobalState *g [[buffer(6)]],\n"
    "                        constant QpP &P [[buffer(7)]],\n"
    "                        uint2 gid [[thread_position_in_grid]],\n"
    "                        uint2 gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch || sts[b].converged != 0u) return;\n"
    "    ulong bm = (ulong)P.n_batch * P.m;\n"
    "    ulong offn = (ulong)b * P.n, offm = (ulong)b * P.m;\n"
    "    device const float *xb = x_buf + offn;\n"
    "    device const float *zb = y_buf + offm;\n"
    "    device const float *yb = y_buf + bm + offm;\n"
    "    device float *axb = y_buf + 2ul * bm + offm;\n"
    "    device float *rhsm = y_buf + 3ul * bm + offm;\n"
    "    float rho = sts[b].rho;\n"
    "    for (uint i = gid.x; i < P.m; i += gsz.x) {\n"
    "        float2 acc = float2(0.0f, 0.0f);\n"
    "        for (uint p = a_rp[i], pe = a_rp[i + 1u]; p < pe; p++) {\n"
    "            acc = df_add_f(acc, a_v[p] * xb[a_ci[p]]);\n"
    "        }\n"
    "        float axi = acc.x + acc.y;\n"
    "        float rm = yb[i] + rho * (axi - zb[i]);\n"
    "        if (!isfinite(axi) || !isfinite(rm)) {\n"
    "            atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        axb[i] = axi; rhsm[i] = rm;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_qp_aty_csr(device const uint *a_rp [[buffer(0)]],\n"
    "                          device const uint *a_ci [[buffer(1)]],\n"
    "                          device const float *a_v [[buffer(2)]],\n"
    "                          device const float *vec_m [[buffer(3)]],\n"
    "                          device atomic_uint *aty_out [[buffer(4)]],\n"
    "                          device const LpIterState *sts [[buffer(5)]],\n"
    "                          device LpGlobalState *g [[buffer(6)]],\n"
    "                          constant QpP &P [[buffer(7)]],\n"
    "                          constant uint &m_slot [[buffer(8)]],\n"
    "                          constant uint &check_cg [[buffer(9)]],\n"
    "                          uint2 gid [[thread_position_in_grid]],\n"
    "                          uint2 gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch || sts[b].converged != 0u) return;\n"
    "    if (check_cg != 0u && (sts[b].cg_done != 0u || sts[b].accepted != 0u)) return;\n"
    "    ulong bm = (ulong)P.n_batch * P.m;\n"
    "    device const float *vb = vec_m + (ulong)m_slot * bm + (ulong)b * P.m;\n"
    "    device atomic_uint *ob = aty_out + (ulong)b * P.n;\n"
    "    for (uint i = gid.x; i < P.m; i += gsz.x) {\n"
    "        float vi = vb[i];\n"
    "        if (vi == 0.0f) continue;\n"
    "        for (uint p = a_rp[i], pe = a_rp[i + 1u]; p < pe; p++) {\n"
    "            atomic_add_f32(&ob[a_ci[p]], a_v[p] * vi);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Compute r0 = -(P*x + q + A^T*rhs_m), xt=x, zcg=minv*r0, pcg=zcg, reduce rz, r_inf.\n"
    "kernel void lp_qp_cg_init(device const uint *p_rp [[buffer(0)]],\n"
    "                          device const uint *p_ci [[buffer(1)]],\n"
    "                          device const float *p_v [[buffer(2)]],\n"
    "                          device const uint *at_rp [[buffer(3)]],\n"
    "                          device const uint *at_ci [[buffer(4)]],\n"
    "                          device const float *at_v [[buffer(5)]],\n"
    "                          device const float *q [[buffer(6)]],\n"
    "                          device const float *diag_buf [[buffer(7)]],\n"
    "                          device float *x_buf [[buffer(8)]],\n"
    "                          device const float *y_buf [[buffer(9)]],\n"
    "                          device float *aty_tmp [[buffer(10)]],\n"
    "                          device float2 *red [[buffer(11)]],\n"
    "                          device const LpIterState *sts [[buffer(12)]],\n"
    "                          device LpGlobalState *g [[buffer(13)]],\n"
    "                          constant QpP &P [[buffer(14)]],\n"
    "                          uint2 gid [[thread_position_in_grid]],\n"
    "                          uint2 gsz [[threads_per_grid]],\n"
    "                          uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                          uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                          uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch || sts[b].converged != 0u) return;\n"
    "    ulong bn = (ulong)P.n_batch * P.n, bm = (ulong)P.n_batch * P.m;\n"
    "    ulong offn = (ulong)b * P.n, offm = (ulong)b * P.m;\n"
    "    device const float *xb = x_buf + offn;\n"
    "    device float *xt = x_buf + bn + offn;\n"
    "    device float *r = x_buf + 2ul * bn + offn;\n"
    "    device float *zcg = x_buf + 3ul * bn + offn;\n"
    "    device float *pcg = x_buf + 4ul * bn + offn;\n"
    "    device const float *rhsm = y_buf + 3ul * bm + offm;\n"
    "    device const float *dp = diag_buf;\n"
    "    device const float *daa = diag_buf + P.n;\n"
    "    float rho = sts[b].rho;\n"
    "    float2 rz = float2(0.0f, 0.0f);\n"
    "    float rinf = 0.0f;\n"
    "    for (uint j = gid.x; j < P.n; j += gsz.x) {\n"
    "        float2 pp = float2(0.0f, 0.0f);\n"
    "        for (uint p = p_rp[j], pe = p_rp[j + 1u]; p < pe; p++) {\n"
    "            pp = df_add_f(pp, p_v[p] * xb[p_ci[p]]);\n"
    "        }\n"
    "        float atv = 0.0f;\n"
    "        if (P.m > 0u) {\n"
    "            if (P.has_at != 0u) {\n"
    "                float2 aa = float2(0.0f, 0.0f);\n"
    "                for (uint p = at_rp[j], pe = at_rp[j + 1u]; p < pe; p++) {\n"
    "                    aa = df_add_f(aa, at_v[p] * rhsm[at_ci[p]]);\n"
    "                }\n"
    "                atv = aa.x + aa.y;\n"
    "            } else {\n"
    "                atv = aty_tmp[offn + j];\n"
    "                aty_tmp[offn + j] = 0.0f;\n"
    "            }\n"
    "        }\n"
    "        float rj = -((pp.x + pp.y) + q[offn + j] + atv);\n"
    "        if (!isfinite(rj)) {\n"
    "            atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        float dj = max(dp[j] + P.sigma + (P.m > 0u ? rho * daa[j] : 0.0f), 1.0e-8f);\n"
    "        float zj = rj / dj;\n"
    "        xt[j] = xb[j]; r[j] = rj; zcg[j] = zj; pcg[j] = zj;\n"
    "        rz = df_add_f(rz, rj * zj);\n"
    "        rinf = max(rinf, fabs(rj));\n"
    "    }\n"
    "    rz = simd_df_sum(rz); rinf = simd_max(rinf);\n"
    "    threadgroup float2 trz[8]; threadgroup float tri[8];\n"
    "    if (sid == 0u) { trz[sg_id] = rz; tri[sg_id] = rinf; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s0 = simd_df_sum((sid < 8u) ? trz[sid] : float2(0.0f, 0.0f));\n"
    "        float m0 = simd_max((sid < 8u) ? tri[sid] : 0.0f);\n"
    "        if (sid == 0u) {\n"
    "            red[((ulong)b * 8ul + 0ul) * P.red_stride + tgid.x] = s0;\n"
    "            red[((ulong)b * 8ul + 1ul) * P.red_stride + tgid.x] = float2(m0, 0.0f);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_qp_cg_init_ctrl(device const float2 *red [[buffer(0)]],\n"
    "                               device LpIterState *sts [[buffer(1)]],\n"
    "                               device IndArgs *ind [[buffer(2)]],\n"
    "                               device LpGlobalState *g [[buffer(3)]],\n"
    "                               constant QpP &P [[buffer(4)]],\n"
    "                               uint tgid [[threadgroup_position_in_grid]],\n"
    "                               uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = tgid;\n"
    "    if (b >= P.n_batch) return;\n"
    "    LpIterState st = sts[b];\n"
    "    if (st.converged == 0u) {\n"
    "        float2 rz = red_sum_ch(red, b, 0u, P.red_stride, P.ntg_n, sid);\n"
    "        float2 ri = red_max_ch(red, b, 1u, P.red_stride, P.ntg_n, sid);\n"
    "        if (sid == 0u) {\n"
    "            st.iters = P.iter;\n"
    "            float rzf = rz.x + rz.y;\n"
    "            if (!isfinite(rzf) || !isfinite(ri.x)) {\n"
    "                atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "                st.cg_done = 2u; st.accepted = 2u; st.cg_beta = 2.0f;\n"
    "            } else {\n"
    "                float tol = (P.cg_tol > 0.0f) ? P.cg_tol\n"
    "                                              : clamp(0.15f * st.kkt_prev, 1.0e-6f, 1.0e-2f);\n"
    "                float thr = tol * (1.0f + st.c_inf);\n"
    "                st.cg_rz = rzf;\n"
    "                st.cg_thresh = thr;\n"
    "                uint d0 = (ri.x <= thr || rzf <= 1.0e-30f) ? 1u : 0u;\n"
    "                st.cg_done = d0; st.accepted = d0; st.cg_beta = 0.0f;\n"
    "            }\n"
    "            sts[b] = st;\n"
    "            if (P.n_batch == 1u) {\n"
    "                uint ok = (st.cg_done == 0u) ? 1u : 0u;\n"
    "                ind[4] = IndArgs{ok ? P.ntg_n : 0u, 1u, 1u};\n"
    "                ind[5] = IndArgs{(ok && P.m > 0u) ? P.ntg_m : 0u, 1u, 1u};\n"
    "                ind[6] = IndArgs{ok, 1u, 1u};\n"
    "                ind[7] = IndArgs{(ok && P.m > 0u && P.has_at == 0u) ? P.ntg_m : 0u, 1u, 1u};\n"
    "                ind[9] = IndArgs{ok, 1u, 1u};\n"
    "            }\n"
    "        }\n"
    "    } else if (P.n_batch == 1u && sid == 0u) {\n"
    "        ind[4] = IndArgs{0u, 1u, 1u}; ind[5] = IndArgs{0u, 1u, 1u};\n"
    "        ind[6] = IndArgs{0u, 1u, 1u}; ind[7] = IndArgs{0u, 1u, 1u};\n"
    "        ind[9] = IndArgs{0u, 1u, 1u};\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_qp_cg_ap(device const uint *a_rp [[buffer(0)]],\n"
    "                        device const uint *a_ci [[buffer(1)]],\n"
    "                        device const float *a_v [[buffer(2)]],\n"
    "                        device const float *x_buf [[buffer(3)]],\n"
    "                        device float *y_buf [[buffer(4)]],\n"
    "                        device const LpIterState *sts [[buffer(5)]],\n"
    "                        device LpGlobalState *g [[buffer(6)]],\n"
    "                        constant QpP &P [[buffer(7)]],\n"
    "                        uint2 gid [[thread_position_in_grid]],\n"
    "                        uint2 gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch || sts[b].converged != 0u || sts[b].cg_done != 0u || sts[b].accepted != 0u) return;\n"
    "    ulong bn = (ulong)P.n_batch * P.n, bm = (ulong)P.n_batch * P.m;\n"
    "    device const float *pcg = x_buf + 4ul * bn + (ulong)b * P.n;\n"
    "    device float *ap = y_buf + 3ul * bm + (ulong)b * P.m;\n"
    "    for (uint i = gid.x; i < P.m; i += gsz.x) {\n"
    "        float2 acc = float2(0.0f, 0.0f);\n"
    "        for (uint p = a_rp[i], pe = a_rp[i + 1u]; p < pe; p++) {\n"
    "            acc = df_add_f(acc, a_v[p] * pcg[a_ci[p]]);\n"
    "        }\n"
    "        ap[i] = acc.x + acc.y;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_qp_cg_mv_dot(device const uint *p_rp [[buffer(0)]],\n"
    "                            device const uint *p_ci [[buffer(1)]],\n"
    "                            device const float *p_v [[buffer(2)]],\n"
    "                            device const uint *at_rp [[buffer(3)]],\n"
    "                            device const uint *at_ci [[buffer(4)]],\n"
    "                            device const float *at_v [[buffer(5)]],\n"
    "                            device float *x_buf [[buffer(6)]],\n"
    "                            device const float *y_buf [[buffer(7)]],\n"
    "                            device float *aty_tmp [[buffer(8)]],\n"
    "                            device float2 *red [[buffer(9)]],\n"
    "                            device const LpIterState *sts [[buffer(10)]],\n"
    "                            device LpGlobalState *g [[buffer(11)]],\n"
    "                            constant QpP &P [[buffer(12)]],\n"
    "                            uint2 gid [[thread_position_in_grid]],\n"
    "                            uint2 gsz [[threads_per_grid]],\n"
    "                            uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                            uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                            uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch || sts[b].converged != 0u || sts[b].cg_done != 0u || sts[b].accepted != 0u) return;\n"
    "    ulong bn = (ulong)P.n_batch * P.n, bm = (ulong)P.n_batch * P.m;\n"
    "    ulong offn = (ulong)b * P.n, offm = (ulong)b * P.m;\n"
    "    device const float *pcg = x_buf + 4ul * bn + offn;\n"
    "    device float *wcg = x_buf + 5ul * bn + offn;\n"
    "    device const float *ap = y_buf + 3ul * bm + offm;\n"
    "    float rho = sts[b].rho;\n"
    "    float2 pq = float2(0.0f, 0.0f);\n"
    "    for (uint j = gid.x; j < P.n; j += gsz.x) {\n"
    "        float2 pp = float2(0.0f, 0.0f);\n"
    "        for (uint p = p_rp[j], pe = p_rp[j + 1u]; p < pe; p++) {\n"
    "            pp = df_add_f(pp, p_v[p] * pcg[p_ci[p]]);\n"
    "        }\n"
    "        float atap = 0.0f;\n"
    "        if (P.m > 0u) {\n"
    "            if (P.has_at != 0u) {\n"
    "                float2 aa = float2(0.0f, 0.0f);\n"
    "                for (uint p = at_rp[j], pe = at_rp[j + 1u]; p < pe; p++) {\n"
    "                    aa = df_add_f(aa, at_v[p] * ap[at_ci[p]]);\n"
    "                }\n"
    "                atap = aa.x + aa.y;\n"
    "            } else {\n"
    "                atap = aty_tmp[offn + j];\n"
    "                aty_tmp[offn + j] = 0.0f;\n"
    "            }\n"
    "        }\n"
    "        float pj = pcg[j];\n"
    "        float wj = (pp.x + pp.y) + P.sigma * pj + rho * atap;\n"
    "        if (!isfinite(wj)) {\n"
    "            atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        wcg[j] = wj;\n"
    "        pq = df_add_f(pq, pj * wj);\n"
    "    }\n"
    "    pq = simd_df_sum(pq);\n"
    "    threadgroup float2 tg[8];\n"
    "    if (sid == 0u) tg[sg_id] = pq;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s = simd_df_sum((sid < 8u) ? tg[sid] : float2(0.0f, 0.0f));\n"
    "        if (sid == 0u) red[((ulong)b * 8ul + 2ul) * P.red_stride + tgid.x] = s;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_qp_cg_xr(device const float *diag_buf [[buffer(0)]],\n"
    "                        device float *x_buf [[buffer(1)]],\n"
    "                        device float2 *red [[buffer(2)]],\n"
    "                        device LpIterState *sts [[buffer(3)]],\n"
    "                        device LpGlobalState *g [[buffer(4)]],\n"
    "                        constant QpP &P [[buffer(5)]],\n"
    "                        constant uint &cg_par [[buffer(6)]],\n"
    "                        uint2 gid [[thread_position_in_grid]],\n"
    "                        uint2 gsz [[threads_per_grid]],\n"
    "                        uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                        uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                        uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch || sts[b].converged != 0u || sts[b].cg_done != 0u || sts[b].accepted != 0u) return;\n"
    "    threadgroup float tg_acg;\n"
    "    threadgroup uint tg_stop;\n"
    "    if (sg_id == 0u) {\n"
    "        float2 pq = red_sum_ch(red, b, 2u, P.red_stride, P.ntg_n, sid);\n"
    "        if (sid == 0u) {\n"
    "            float pqf = pq.x + pq.y;\n"
    "            float rz_cur = (cg_par == 0u) ? sts[b].cg_rz : sts[b].cg_alpha;\n"
    "            if (tgid.x == 0u) sts[b].cg_iters += 1u;\n"
    "            if (!isfinite(pqf)) {\n"
    "                atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "                if (tgid.x == 0u) sts[b].cg_beta = 2.0f;\n"
    "                tg_stop = 1u; tg_acg = 0.0f;\n"
    "            } else if (pqf <= 1.0e-30f) {\n"
    "                if (tgid.x == 0u) sts[b].cg_beta = 2.0f;\n"
    "                tg_stop = 1u; tg_acg = 0.0f;\n"
    "            } else {\n"
    "                if (tgid.x == 0u) sts[b].cg_beta = 0.0f;\n"
    "                tg_stop = 0u; tg_acg = rz_cur / pqf;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_stop != 0u) return;\n"
    "    ulong bn = (ulong)P.n_batch * P.n, offn = (ulong)b * P.n;\n"
    "    device float *xt = x_buf + bn + offn;\n"
    "    device float *r = x_buf + 2ul * bn + offn;\n"
    "    device float *zcg = x_buf + 3ul * bn + offn;\n"
    "    device const float *pcg = x_buf + 4ul * bn + offn;\n"
    "    device const float *wcg = x_buf + 5ul * bn + offn;\n"
    "    device const float *dp = diag_buf, *daa = diag_buf + P.n;\n"
    "    float acg = tg_acg, rho = sts[b].rho;\n"
    "    float2 rzn = float2(0.0f, 0.0f);\n"
    "    float rinf = 0.0f;\n"
    "    for (uint j = gid.x; j < P.n; j += gsz.x) {\n"
    "        float xj = fma(acg, pcg[j], xt[j]);\n"
    "        float rj = fma(-acg, wcg[j], r[j]);\n"
    "        if (!isfinite(xj) || !isfinite(rj)) {\n"
    "            atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        xt[j] = xj; r[j] = rj;\n"
    "        float dj = max(dp[j] + P.sigma + (P.m > 0u ? rho * daa[j] : 0.0f), 1.0e-8f);\n"
    "        float zj = rj / dj;\n"
    "        zcg[j] = zj;\n"
    "        rzn = df_add_f(rzn, rj * zj);\n"
    "        rinf = max(rinf, fabs(rj));\n"
    "    }\n"
    "    rzn = simd_df_sum(rzn); rinf = simd_max(rinf);\n"
    "    threadgroup float2 trz[8]; threadgroup float tri[8];\n"
    "    if (sid == 0u) { trz[sg_id] = rzn; tri[sg_id] = rinf; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s0 = simd_df_sum((sid < 8u) ? trz[sid] : float2(0.0f, 0.0f));\n"
    "        float m0 = simd_max((sid < 8u) ? tri[sid] : 0.0f);\n"
    "        if (sid == 0u) {\n"
    "            red[((ulong)b * 8ul + 0ul) * P.red_stride + tgid.x] = s0;\n"
    "            red[((ulong)b * 8ul + 1ul) * P.red_stride + tgid.x] = float2(m0, 0.0f);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_qp_cg_beta_p(device float *x_buf [[buffer(0)]],\n"
    "                            device const float2 *red [[buffer(1)]],\n"
    "                            device LpIterState *sts [[buffer(2)]],\n"
    "                            device IndArgs *ind [[buffer(3)]],\n"
    "                            device LpGlobalState *g [[buffer(4)]],\n"
    "                            constant QpP &P [[buffer(5)]],\n"
    "                            constant uint &cg_par [[buffer(6)]],\n"
    "                            uint2 gid [[thread_position_in_grid]],\n"
    "                            uint2 gsz [[threads_per_grid]],\n"
    "                            uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                            uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                            uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch || sts[b].converged != 0u) return;\n"
    "    uint cur_done = (cg_par == 0u) ? sts[b].cg_done : sts[b].accepted;\n"
    "    if (cur_done != 0u || sts[b].cg_beta != 0.0f) {\n"
    "        if (tgid.x == 0u && sg_id == 0u && sid == 0u) {\n"
    "            uint dval = (cur_done != 0u) ? cur_done : 2u;\n"
    "            if (cg_par == 0u) sts[b].accepted = dval;\n"
    "            else sts[b].cg_done = dval;\n"
    "            if (P.n_batch == 1u) {\n"
    "                ind[4] = IndArgs{0u, 1u, 1u}; ind[5] = IndArgs{0u, 1u, 1u};\n"
    "                ind[6] = IndArgs{0u, 1u, 1u}; ind[7] = IndArgs{0u, 1u, 1u};\n"
    "                ind[9] = IndArgs{0u, 1u, 1u};\n"
    "            }\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    threadgroup float tg_beta;\n"
    "    threadgroup uint tg_done;\n"
    "    if (sg_id == 0u) {\n"
    "        float2 rzn = red_sum_ch(red, b, 0u, P.red_stride, P.ntg_n, sid);\n"
    "        float2 ri = red_max_ch(red, b, 1u, P.red_stride, P.ntg_n, sid);\n"
    "        if (sid == 0u) {\n"
    "            float rzf = rzn.x + rzn.y;\n"
    "            float rz_cur = (cg_par == 0u) ? sts[b].cg_rz : sts[b].cg_alpha;\n"
    "            if (!isfinite(rzf) || !isfinite(ri.x)) {\n"
    "                atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "                tg_done = 1u; tg_beta = 0.0f;\n"
    "                if (tgid.x == 0u) {\n"
    "                    if (cg_par == 0u) sts[b].accepted = 2u;\n"
    "                    else sts[b].cg_done = 2u;\n"
    "                }\n"
    "            } else if (ri.x <= sts[b].cg_thresh || rzf <= 1.0e-30f) {\n"
    "                tg_done = 1u; tg_beta = 0.0f;\n"
    "                if (tgid.x == 0u) {\n"
    "                    if (cg_par == 0u) sts[b].accepted = 1u;\n"
    "                    else sts[b].cg_done = 1u;\n"
    "                    if (P.n_batch == 1u) {\n"
    "                        ind[4] = IndArgs{0u, 1u, 1u}; ind[5] = IndArgs{0u, 1u, 1u};\n"
    "                        ind[6] = IndArgs{0u, 1u, 1u}; ind[7] = IndArgs{0u, 1u, 1u};\n"
    "                        ind[9] = IndArgs{0u, 1u, 1u};\n"
    "                    }\n"
    "                }\n"
    "            } else {\n"
    "                tg_done = 0u; tg_beta = rzf / rz_cur;\n"
    "                if (tgid.x == 0u) {\n"
    "                    if (cg_par == 0u) { sts[b].cg_alpha = rzf; sts[b].accepted = 0u; }\n"
    "                    else { sts[b].cg_rz = rzf; sts[b].cg_done = 0u; }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_done != 0u) return;\n"
    "    ulong bn = (ulong)P.n_batch * P.n, offn = (ulong)b * P.n;\n"
    "    device const float *zcg = x_buf + 3ul * bn + offn;\n"
    "    device float *pcg = x_buf + 4ul * bn + offn;\n"
    "    float bcg = tg_beta;\n"
    "    for (uint j = gid.x; j < P.n; j += gsz.x) pcg[j] = fma(bcg, pcg[j], zcg[j]);\n"
    "}\n"
    "\n"
    "kernel void lp_qp_admm_x(device float *x_buf [[buffer(0)]],\n"
    "                         device const LpIterState *sts [[buffer(1)]],\n"
    "                         device LpGlobalState *g [[buffer(2)]],\n"
    "                         constant QpP &P [[buffer(3)]],\n"
    "                         uint2 gid [[thread_position_in_grid]],\n"
    "                         uint2 gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch || sts[b].converged != 0u) return;\n"
    "    ulong bn = (ulong)P.n_batch * P.n, offn = (ulong)b * P.n;\n"
    "    device float *xb = x_buf + offn;\n"
    "    device const float *xt = x_buf + bn + offn;\n"
    "    float al = (P.m == 0u) ? 1.0f : P.alpha, oma = 1.0f - al;\n"
    "    for (uint j = gid.x; j < P.n; j += gsz.x) {\n"
    "        float xn = fma(al, xt[j], oma * xb[j]);\n"
    "        if (!isfinite(xn)) {\n"
    "            atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        xb[j] = xn;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_qp_admm_zy(device const uint *a_rp [[buffer(0)]],\n"
    "                          device const uint *a_ci [[buffer(1)]],\n"
    "                          device const float *a_v [[buffer(2)]],\n"
    "                          device const float *l [[buffer(3)]],\n"
    "                          device const float *u [[buffer(4)]],\n"
    "                          device const float *x_buf [[buffer(5)]],\n"
    "                          device float *y_buf [[buffer(6)]],\n"
    "                          device const LpIterState *sts [[buffer(7)]],\n"
    "                          device LpGlobalState *g [[buffer(8)]],\n"
    "                          constant QpP &P [[buffer(9)]],\n"
    "                          uint2 gid [[thread_position_in_grid]],\n"
    "                          uint2 gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch || sts[b].converged != 0u) return;\n"
    "    ulong bn = (ulong)P.n_batch * P.n, bm = (ulong)P.n_batch * P.m;\n"
    "    ulong offn = (ulong)b * P.n, offm = (ulong)b * P.m;\n"
    "    device const float *xt = x_buf + bn + offn;\n"
    "    device float *zb = y_buf + offm;\n"
    "    device float *yb = y_buf + bm + offm;\n"
    "    float rho = sts[b].rho, inv_rho = 1.0f / rho;\n"
    "    float oma = 1.0f - P.alpha;\n"
    "    for (uint i = gid.x; i < P.m; i += gsz.x) {\n"
    "        float2 acc = float2(0.0f, 0.0f);\n"
    "        for (uint p = a_rp[i], pe = a_rp[i + 1u]; p < pe; p++) {\n"
    "            acc = df_add_f(acc, a_v[p] * xt[a_ci[p]]);\n"
    "        }\n"
    "        float azi = acc.x + acc.y;\n"
    "        float zhat = fma(P.alpha, azi, oma * zb[i]);\n"
    "        float li = P.has_l != 0u ? l[offm + i] : -INFINITY;\n"
    "        float ui = P.has_u != 0u ? u[offm + i] : INFINITY;\n"
    "        float zn = clamp(zhat + inv_rho * yb[i], li, ui);\n"
    "        float yn = yb[i] + rho * (zhat - zn);\n"
    "        if (!isfinite(zn) || !isfinite(yn)) {\n"
    "            atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        zb[i] = zn; yb[i] = yn;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_qp_kkt_m(device const uint *a_rp [[buffer(0)]],\n"
    "                        device const uint *a_ci [[buffer(1)]],\n"
    "                        device const float *a_v [[buffer(2)]],\n"
    "                        device const float *x_buf [[buffer(3)]],\n"
    "                        device float *y_buf [[buffer(4)]],\n"
    "                        device float2 *red [[buffer(5)]],\n"
    "                        device const LpIterState *sts [[buffer(6)]],\n"
    "                        device LpGlobalState *g [[buffer(7)]],\n"
    "                        constant QpP &P [[buffer(8)]],\n"
    "                        uint2 gid [[thread_position_in_grid]],\n"
    "                        uint2 gsz [[threads_per_grid]],\n"
    "                        uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                        uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                        uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch || sts[b].converged != 0u) return;\n"
    "    ulong bm = (ulong)P.n_batch * P.m;\n"
    "    ulong offn = (ulong)b * P.n, offm = (ulong)b * P.m;\n"
    "    device const float *xb = x_buf + offn;\n"
    "    device const float *zb = y_buf + offm;\n"
    "    device const float *yb = y_buf + bm + offm;\n"
    "    device float *axb = y_buf + 2ul * bm + offm;\n"
    "    float rpi = 0.0f, psc = 0.0f;\n"
    "    float2 yax = float2(0.0f, 0.0f), yz = float2(0.0f, 0.0f);\n"
    "    for (uint i = gid.x; i < P.m; i += gsz.x) {\n"
    "        float2 acc = float2(0.0f, 0.0f);\n"
    "        for (uint p = a_rp[i], pe = a_rp[i + 1u]; p < pe; p++) {\n"
    "            acc = df_add_f(acc, a_v[p] * xb[a_ci[p]]);\n"
    "        }\n"
    "        float axi = acc.x + acc.y, zi = zb[i], yi = yb[i];\n"
    "        axb[i] = axi;\n"
    "        rpi = max(rpi, fabs(axi - zi));\n"
    "        psc = max(psc, max(fabs(axi), fabs(zi)));\n"
    "        yax = df_add_f(yax, yi * axi);\n"
    "        yz = df_add_f(yz, yi * zi);\n"
    "    }\n"
    "    rpi = simd_max(rpi); psc = simd_max(psc);\n"
    "    yax = simd_df_sum(yax); yz = simd_df_sum(yz);\n"
    "    threadgroup float tr[8], ts[8]; threadgroup float2 t0[8], t1[8];\n"
    "    if (sid == 0u) { tr[sg_id] = rpi; ts[sg_id] = psc; t0[sg_id] = yax; t1[sg_id] = yz; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float m0 = simd_max((sid < 8u) ? tr[sid] : 0.0f);\n"
    "        float m1 = simd_max((sid < 8u) ? ts[sid] : 0.0f);\n"
    "        float2 s0 = simd_df_sum((sid < 8u) ? t0[sid] : float2(0.0f, 0.0f));\n"
    "        float2 s1 = simd_df_sum((sid < 8u) ? t1[sid] : float2(0.0f, 0.0f));\n"
    "        if (sid == 0u) {\n"
    "            red[((ulong)b * 8ul + 3ul) * P.red_stride + tgid.x] = float2(m0, m1);\n"
    "            red[((ulong)b * 8ul + 4ul) * P.red_stride + tgid.x] = s0;\n"
    "            red[((ulong)b * 8ul + 5ul) * P.red_stride + tgid.x] = s1;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_qp_kkt_n(device const uint *p_rp [[buffer(0)]],\n"
    "                        device const uint *p_ci [[buffer(1)]],\n"
    "                        device const float *p_v [[buffer(2)]],\n"
    "                        device const uint *at_rp [[buffer(3)]],\n"
    "                        device const uint *at_ci [[buffer(4)]],\n"
    "                        device const float *at_v [[buffer(5)]],\n"
    "                        device const float *q [[buffer(6)]],\n"
    "                        device const float *x_buf [[buffer(7)]],\n"
    "                        device const float *y_buf [[buffer(8)]],\n"
    "                        device float *aty_tmp [[buffer(9)]],\n"
    "                        device float2 *red [[buffer(10)]],\n"
    "                        device const LpIterState *sts [[buffer(11)]],\n"
    "                        device LpGlobalState *g [[buffer(12)]],\n"
    "                        constant QpP &P [[buffer(13)]],\n"
    "                        uint2 gid [[thread_position_in_grid]],\n"
    "                        uint2 gsz [[threads_per_grid]],\n"
    "                        uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                        uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                        uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch || sts[b].converged != 0u) return;\n"
    "    ulong bm = (ulong)P.n_batch * P.m;\n"
    "    ulong offn = (ulong)b * P.n, offm = (ulong)b * P.m;\n"
    "    device const float *xb = x_buf + offn;\n"
    "    device const float *yb = y_buf + bm + offm;\n"
    "    float rdi = 0.0f, dsc = 0.0f;\n"
    "    float2 obj = float2(0.0f, 0.0f);\n"
    "    for (uint j = gid.x; j < P.n; j += gsz.x) {\n"
    "        float2 pp = float2(0.0f, 0.0f);\n"
    "        for (uint p = p_rp[j], pe = p_rp[j + 1u]; p < pe; p++) {\n"
    "            pp = df_add_f(pp, p_v[p] * xb[p_ci[p]]);\n"
    "        }\n"
    "        float pxj = pp.x + pp.y, atyj = 0.0f;\n"
    "        if (P.m > 0u) {\n"
    "            if (P.has_at != 0u) {\n"
    "                float2 aa = float2(0.0f, 0.0f);\n"
    "                for (uint p = at_rp[j], pe = at_rp[j + 1u]; p < pe; p++) {\n"
    "                    aa = df_add_f(aa, at_v[p] * yb[at_ci[p]]);\n"
    "                }\n"
    "                atyj = aa.x + aa.y;\n"
    "            } else {\n"
    "                atyj = aty_tmp[offn + j];\n"
    "                aty_tmp[offn + j] = 0.0f;\n"
    "            }\n"
    "        }\n"
    "        float qj = q[offn + j];\n"
    "        rdi = max(rdi, fabs(pxj + qj + atyj));\n"
    "        dsc = max(dsc, max(fabs(pxj), fabs(atyj)));\n"
    "        obj = df_add_f(obj, (0.5f * pxj + qj) * xb[j]);\n"
    "    }\n"
    "    rdi = simd_max(rdi); dsc = simd_max(dsc); obj = simd_df_sum(obj);\n"
    "    threadgroup float tr[8], ts[8]; threadgroup float2 to[8];\n"
    "    if (sid == 0u) { tr[sg_id] = rdi; ts[sg_id] = dsc; to[sg_id] = obj; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float m0 = simd_max((sid < 8u) ? tr[sid] : 0.0f);\n"
    "        float m1 = simd_max((sid < 8u) ? ts[sid] : 0.0f);\n"
    "        float2 s0 = simd_df_sum((sid < 8u) ? to[sid] : float2(0.0f, 0.0f));\n"
    "        if (sid == 0u) {\n"
    "            red[((ulong)b * 8ul + 6ul) * P.red_stride + tgid.x] = float2(m0, m1);\n"
    "            red[((ulong)b * 8ul + 7ul) * P.red_stride + tgid.x] = s0;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_qp_kkt_ctrl(device const float2 *red [[buffer(0)]],\n"
    "                           device LpIterState *sts [[buffer(1)]],\n"
    "                           device IndArgs *ind [[buffer(2)]],\n"
    "                           device LpGlobalState *g [[buffer(3)]],\n"
    "                           constant QpP &P [[buffer(4)]],\n"
    "                           uint tgid [[threadgroup_position_in_grid]],\n"
    "                           uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = tgid;\n"
    "    if (b >= P.n_batch) return;\n"
    "    LpIterState st = sts[b];\n"
    "    if (st.converged == 0u) {\n"
    "        float2 pm = (P.m > 0u) ? red_max_ch(red, b, 3u, P.red_stride, P.ntg_m, sid) : float2(0.0f, 0.0f);\n"
    "        float2 yax = (P.m > 0u) ? red_sum_ch(red, b, 4u, P.red_stride, P.ntg_m, sid) : float2(0.0f, 0.0f);\n"
    "        float2 yz = (P.m > 0u) ? red_sum_ch(red, b, 5u, P.red_stride, P.ntg_m, sid) : float2(0.0f, 0.0f);\n"
    "        float2 dm = red_max_ch(red, b, 6u, P.red_stride, P.ntg_n, sid);\n"
    "        float2 obj = red_sum_ch(red, b, 7u, P.red_stride, P.ntg_n, sid);\n"
    "        if (sid == 0u) {\n"
    "            float rp = pm.x, psc = pm.y;\n"
    "            float rd = dm.x, dsc = max(dm.y, st.c_inf);\n"
    "            float ob = obj.x + obj.y;\n"
    "            float ya = yax.x + yax.y, yzf = yz.x + yz.y;\n"
    "            st.p_obj = ob; st.rel_p = rp; st.rel_d = rd;\n"
    "            st.comp_slack = fabs(ya - yzf) / (1.0f + fabs(ya) + fabs(yzf));\n"
    "            float rpn = rp / (psc > 1.0e-8f ? psc : 1.0f);\n"
    "            float rdn = rd / (dsc > 1.0e-8f ? dsc : 1.0f);\n"
    "            st.kkt_prev = max(rpn, rdn);\n"
    "            bool fixed_it = (P.flags & 1u) != 0u;\n"
    "            bool no_rho = (P.flags & 2u) != 0u;\n"
    "            if (!isfinite(rp) || !isfinite(rd) || !isfinite(ob)) {\n"
    "                atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "                st.status = 4u;\n"
    "                if (!fixed_it) st.converged = 2u;\n"
    "            } else if (rp <= P.eps_abs + P.eps_rel * psc &&\n"
    "                       rd <= P.eps_abs + P.eps_rel * dsc) {\n"
    "                st.status = 0u;\n"
    "                if (!fixed_it) st.converged = 1u;\n"
    "            } else {\n"
    "                st.status = 1u;\n"
    "                if (P.m > 0u && !no_rho && P.iter < P.max_iters &&\n"
    "                    rdn > 1.0e-12f && rpn > 1.0e-12f) {\n"
    "                    float rn = clamp(st.rho * sqrt(rpn / rdn), 1.0e-6f, 1.0e6f);\n"
    "                    if (rn > 2.0f * st.rho || rn < 0.5f * st.rho) st.rho = rn;\n"
    "                }\n"
    "            }\n"
    "            sts[b] = st;\n"
    "            if (P.n_batch == 1u && st.converged != 0u) {\n"
    "                ind[0] = IndArgs{0u, 1u, 1u}; ind[1] = IndArgs{0u, 1u, 1u};\n"
    "                ind[2] = IndArgs{0u, 1u, 1u}; ind[3] = IndArgs{0u, 1u, 1u};\n"
    "                ind[8] = IndArgs{0u, 1u, 1u};\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_qp_copy_out(device const float *x_buf [[buffer(0)]],\n"
    "                           device const float *y_buf [[buffer(1)]],\n"
    "                           device float *x_io [[buffer(2)]],\n"
    "                           device float *z_io [[buffer(3)]],\n"
    "                           device float *y_io [[buffer(4)]],\n"
    "                           device LpGlobalState *g [[buffer(5)]],\n"
    "                           constant QpP &P [[buffer(6)]],\n"
    "                           uint2 gid [[thread_position_in_grid]],\n"
    "                           uint2 gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint b = gid.y;\n"
    "    if (b >= P.n_batch) return;\n"
    "    ulong bm = (ulong)P.n_batch * P.m;\n"
    "    ulong offn = (ulong)b * P.n, offm = (ulong)b * P.m;\n"
    "    for (uint j = gid.x; j < P.n; j += gsz.x) x_io[offn + j] = x_buf[offn + j];\n"
    "    if (P.m > 0u) {\n"
    "        if (P.has_z != 0u) {\n"
    "            for (uint i = gid.x; i < P.m; i += gsz.x) z_io[offm + i] = y_buf[offm + i];\n"
    "        }\n"
    "        if (P.has_y != 0u) {\n"
    "            for (uint i = gid.x; i < P.m; i += gsz.x) y_io[offm + i] = y_buf[bm + offm + i];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------- Pillar 4B: Sparse SOCP Solver ----------------\n"
    "struct SocpP {\n"
    "    uint m, n, nnz, n_cones, has_at, has_s, has_y;\n"
    "    uint red_stride, ntg_n, ntg_m, ntg_c;\n"
    "    uint iter, max_iters, check_iv, flags, large_cap;\n"
    "    float tol_p, tol_d, tol_g, init_step, init_weight;\n"
    "    uint pad0, pad1, pad2;\n"
    "};\n"
    "\n"
    "kernel void lp_socp_init_n(device const float *c [[buffer(0)]],\n"
    "                           device const float *x_io [[buffer(1)]],\n"
    "                           device float *x_buf [[buffer(2)]],\n"
    "                           device float *avg_buf [[buffer(3)]],\n"
    "                           device float2 *red [[buffer(4)]],\n"
    "                           device LpGlobalState *g [[buffer(5)]],\n"
    "                           constant SocpP &P [[buffer(6)]],\n"
    "                           uint gid [[thread_position_in_grid]],\n"
    "                           uint gsz [[threads_per_grid]],\n"
    "                           uint tgid [[threadgroup_position_in_grid]],\n"
    "                           uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                           uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    float2 cl2 = float2(0.0f, 0.0f); float cinf = 0.0f;\n"
    "    for (uint j = gid; j < P.n; j += gsz) {\n"
    "        float xj = x_io[j];\n"
    "        x_buf[j] = xj; avg_buf[j] = 0.0f; avg_buf[P.n + j] = xj;\n"
    "        float cj = c[j];\n"
    "        cinf = max(cinf, fabs(cj));\n"
    "        cl2 = df_add_f(cl2, cj * cj);\n"
    "    }\n"
    "    cl2 = simd_df_sum(cl2); cinf = simd_max(cinf);\n"
    "    threadgroup float2 tsq[8]; threadgroup float tmx[8];\n"
    "    if (sid == 0u) { tsq[sg_id] = cl2; tmx[sg_id] = cinf; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s0 = simd_df_sum((sid < 8u) ? tsq[sid] : float2(0.0f, 0.0f));\n"
    "        float m0 = simd_max((sid < 8u) ? tmx[sid] : 0.0f);\n"
    "        if (sid == 0u) {\n"
    "            red[0ul * P.red_stride + tgid] = s0;\n"
    "            red[2ul * P.red_stride + tgid] = float2(m0, 0.0f);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_socp_init_m(device const uint *a_rp [[buffer(0)]],\n"
    "                           device const uint *a_ci [[buffer(1)]],\n"
    "                           device const float *a_v [[buffer(2)]],\n"
    "                           device const float *b_vec [[buffer(3)]],\n"
    "                           device const float *x_buf [[buffer(4)]],\n"
    "                           device const float *y_buf [[buffer(5)]],\n"
    "                           device float *ax_buf [[buffer(6)]],\n"
    "                           device float *avg_buf [[buffer(7)]],\n"
    "                           device float2 *red [[buffer(8)]],\n"
    "                           device LpGlobalState *g [[buffer(9)]],\n"
    "                           constant SocpP &P [[buffer(10)]],\n"
    "                           uint gid [[thread_position_in_grid]],\n"
    "                           uint gsz [[threads_per_grid]],\n"
    "                           uint tgid [[threadgroup_position_in_grid]],\n"
    "                           uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                           uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    device float *y_avg = avg_buf + 2ul * P.n;\n"
    "    device float *y_rst = avg_buf + 2ul * P.n + P.m;\n"
    "    device float *ax_avg = avg_buf + 2ul * P.n + 2ul * P.m;\n"
    "    float2 bl2 = float2(0.0f, 0.0f); float binf = 0.0f;\n"
    "    for (uint i = gid; i < P.m; i += gsz) {\n"
    "        y_avg[i] = 0.0f; y_rst[i] = y_buf[i]; ax_avg[i] = 0.0f;\n"
    "        float2 acc = float2(0.0f, 0.0f);\n"
    "        for (uint p = a_rp[i], pe = a_rp[i + 1u]; p < pe; p++) {\n"
    "            acc = df_add_f(acc, a_v[p] * x_buf[a_ci[p]]);\n"
    "        }\n"
    "        float axi = acc.x + acc.y;\n"
    "        if (!isfinite(axi)) {\n"
    "            atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        ax_buf[i] = axi;\n"
    "        float bi = b_vec[i];\n"
    "        binf = max(binf, fabs(bi));\n"
    "        bl2 = df_add_f(bl2, bi * bi);\n"
    "    }\n"
    "    bl2 = simd_df_sum(bl2); binf = simd_max(binf);\n"
    "    threadgroup float2 tsq[8]; threadgroup float tmx[8];\n"
    "    if (sid == 0u) { tsq[sg_id] = bl2; tmx[sg_id] = binf; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s0 = simd_df_sum((sid < 8u) ? tsq[sid] : float2(0.0f, 0.0f));\n"
    "        float m0 = simd_max((sid < 8u) ? tmx[sid] : 0.0f);\n"
    "        if (sid == 0u) {\n"
    "            red[1ul * P.red_stride + tgid] = s0;\n"
    "            red[3ul * P.red_stride + tgid] = float2(m0, 0.0f);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_socp_init_ctrl(device const float2 *red [[buffer(0)]],\n"
    "                              device LpIterState *sts [[buffer(1)]],\n"
    "                              device IndArgs *ind [[buffer(2)]],\n"
    "                              device LpGlobalState *g [[buffer(3)]],\n"
    "                              constant SocpP &P [[buffer(4)]],\n"
    "                              uint sid [[thread_index_in_simdgroup]]) {\n"
    "    uint err = atomic_load_explicit(&g->err, memory_order_relaxed);\n"
    "    float2 cl2 = red_sum_ch(red, 0u, 0u, P.red_stride, P.ntg_n, sid);\n"
    "    float2 bl2 = red_sum_ch(red, 0u, 1u, P.red_stride, P.ntg_m, sid);\n"
    "    float2 cinf = red_max_ch(red, 0u, 2u, P.red_stride, P.ntg_n, sid);\n"
    "    float2 binf = red_max_ch(red, 0u, 3u, P.red_stride, P.ntg_m, sid);\n"
    "    if (sid != 0u) return;\n"
    "    float spec = (g->spec_norm > 1.0e-8f) ? g->spec_norm : 1.0f;\n"
    "    float eta = (P.init_step > 0.0f) ? P.init_step\n"
    "                                     : clamp(0.9f / spec, 1.0e-6f, 1.0e6f);\n"
    "    float csq = max(cl2.x + cl2.y, 0.0f), bsq = max(bl2.x + bl2.y, 0.0f);\n"
    "    float omega = 1.0f;\n"
    "    if (P.init_weight > 0.0f) omega = P.init_weight;\n"
    "    else if (csq > 1.0e-16f && bsq > 1.0e-16f) omega = clamp(sqrt(csq / bsq), 1.0e-2f, 1.0e2f);\n"
    "    LpIterState s;\n"
    "    s.eta = eta; s.omega = omega; s.last_eta = 0.0f; s.avg_w = 0.0f;\n"
    "    s.kkt_at_rst = FLT_MAX; s.kkt_prev = FLT_MAX;\n"
    "    s.b_inf = binf.x; s.c_inf = cinf.x; s.b_l2 = sqrt(bsq); s.c_l2 = sqrt(csq);\n"
    "    s.p_obj = 0.0f; s.d_obj = 0.0f; s.rel_p = 0.0f; s.rel_d = 0.0f;\n"
    "    s.rel_gap = 0.0f; s.comp_slack = 0.0f;\n"
    "    s.slot = 0u; s.accepted = 0u; s.iters = 0u; s.steps_since_rst = 0u;\n"
    "    s.restarts = 0u; s.status = 1u; s.converged = 0u; s.use_avg_win = 0u;\n"
    "    s.do_restart = 0u; s.cg_done = 0u; s.cg_iters = 0u;\n"
    "    s.rho = 0.0f; s.cg_rz = 0.0f; s.cg_alpha = 0.0f; s.cg_beta = 0.0f; s.cg_thresh = 0.0f;\n"
    "    sts[0] = s;\n"
    "    uint ok = (err == 0u) ? 1u : 0u;\n"
    "    uint nl = min(atomic_load_explicit(&g->n_large, memory_order_relaxed),\n"
    "                  P.large_cap);\n"
    "    ind[0] = IndArgs{ok ? P.ntg_n : 0u, 1u, 1u};\n"
    "    ind[1] = IndArgs{ok ? P.ntg_m : 0u, 1u, 1u};\n"
    "    ind[2] = IndArgs{ok ? 1u : 0u, 1u, 1u};\n"
    "    ind[3] = IndArgs{(ok && P.has_at == 0u) ? P.ntg_m : 0u, 1u, 1u};\n"
    "    ind[4] = IndArgs{ok ? P.ntg_c : 0u, 1u, 1u};\n"
    "    ind[5] = IndArgs{ok ? min(nl, LP_MAX_LARGE) : 0u, 1u, 1u};\n"
    "}\n"
    "\n"
    "kernel void lp_socp_primal(device const uint *at_rp [[buffer(0)]],\n"
    "                           device const uint *at_ci [[buffer(1)]],\n"
    "                           device const float *at_v [[buffer(2)]],\n"
    "                           device const float *c [[buffer(3)]],\n"
    "                           device float *x_buf [[buffer(4)]],\n"
    "                           device const float *y_buf [[buffer(5)]],\n"
    "                           device float *avg_buf [[buffer(6)]],\n"
    "                           device float *aty_tmp [[buffer(7)]],\n"
    "                           device float2 *red [[buffer(8)]],\n"
    "                           device const LpIterState *sts [[buffer(9)]],\n"
    "                           device LpGlobalState *g [[buffer(10)]],\n"
    "                           constant SocpP &P [[buffer(11)]],\n"
    "                           uint gid [[thread_position_in_grid]],\n"
    "                           uint gsz [[threads_per_grid]],\n"
    "                           uint tgid [[threadgroup_position_in_grid]],\n"
    "                           uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                           uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    LpIterState st = sts[0];\n"
    "    if (st.converged != 0u) return;\n"
    "    device const float *x_cur = x_buf + (ulong)st.slot * P.n;\n"
    "    device float *x_new = x_buf + (ulong)(st.slot ^ 1u) * P.n;\n"
    "    device const float *y_cur = y_buf + (ulong)st.slot * P.m;\n"
    "    device float *x_avg = avg_buf;\n"
    "    float tau = st.eta / st.omega;\n"
    "    float2 dx2 = float2(0.0f, 0.0f);\n"
    "    for (uint j = gid; j < P.n; j += gsz) {\n"
    "        float xj = x_cur[j];\n"
    "        if (st.accepted != 0u) x_avg[j] = fma(st.last_eta, xj, x_avg[j]);\n"
    "        float aty;\n"
    "        if (P.has_at != 0u) {\n"
    "            float2 acc = float2(0.0f, 0.0f);\n"
    "            for (uint p = at_rp[j], pe = at_rp[j + 1u]; p < pe; p++) {\n"
    "                acc = df_add_f(acc, at_v[p] * y_cur[at_ci[p]]);\n"
    "            }\n"
    "            aty = acc.x + acc.y;\n"
    "        } else {\n"
    "            aty = aty_tmp[j]; aty_tmp[j] = 0.0f;\n"
    "        }\n"
    "        float xn = xj - tau * (c[j] + aty);\n"
    "        if (!isfinite(xn)) {\n"
    "            atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        x_new[j] = xn;\n"
    "        float d = xn - xj;\n"
    "        dx2 = df_add_f(dx2, d * d);\n"
    "    }\n"
    "    dx2 = simd_df_sum(dx2);\n"
    "    threadgroup float2 tg[8];\n"
    "    if (sid == 0u) tg[sg_id] = dx2;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s = simd_df_sum((sid < 8u) ? tg[sid] : float2(0.0f, 0.0f));\n"
    "        if (sid == 0u) red[0ul * P.red_stride + tgid] = s;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_socp_dual_ax(device const uint *a_rp [[buffer(0)]],\n"
    "                            device const uint *a_ci [[buffer(1)]],\n"
    "                            device const float *a_v [[buffer(2)]],\n"
    "                            device const float *b_vec [[buffer(3)]],\n"
    "                            device const float *x_buf [[buffer(4)]],\n"
    "                            device const float *y_buf [[buffer(5)]],\n"
    "                            device float *ax_buf [[buffer(6)]],\n"
    "                            device float *avg_buf [[buffer(7)]],\n"
    "                            device float *v_dual [[buffer(8)]],\n"
    "                            device const LpIterState *sts [[buffer(9)]],\n"
    "                            device LpGlobalState *g [[buffer(10)]],\n"
    "                            constant SocpP &P [[buffer(11)]],\n"
    "                            uint gid [[thread_position_in_grid]],\n"
    "                            uint gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    LpIterState st = sts[0];\n"
    "    if (st.converged != 0u) return;\n"
    "    device const float *x_new = x_buf + (ulong)(st.slot ^ 1u) * P.n;\n"
    "    device const float *y_cur = y_buf + (ulong)st.slot * P.m;\n"
    "    device const float *ax_cur = ax_buf + (ulong)st.slot * P.m;\n"
    "    device float *ax_new = ax_buf + (ulong)(st.slot ^ 1u) * P.m;\n"
    "    device float *y_avg = avg_buf + 2ul * P.n;\n"
    "    device float *ax_avg = avg_buf + 2ul * P.n + 2ul * P.m;\n"
    "    float sigma = st.eta * st.omega;\n"
    "    for (uint i = gid; i < P.m; i += gsz) {\n"
    "        float yi = y_cur[i], axc = ax_cur[i];\n"
    "        if (st.accepted != 0u) {\n"
    "            y_avg[i] = fma(st.last_eta, yi, y_avg[i]);\n"
    "            ax_avg[i] = fma(st.last_eta, axc, ax_avg[i]);\n"
    "        }\n"
    "        float2 acc = float2(0.0f, 0.0f);\n"
    "        for (uint p = a_rp[i], pe = a_rp[i + 1u]; p < pe; p++) {\n"
    "            acc = df_add_f(acc, a_v[p] * x_new[a_ci[p]]);\n"
    "        }\n"
    "        float axn = acc.x + acc.y;\n"
    "        float vd = yi + sigma * (2.0f * axn - axc - b_vec[i]);\n"
    "        if (!isfinite(axn) || !isfinite(vd)) {\n"
    "            atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        ax_new[i] = axn;\n"
    "        v_dual[i] = vd;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Slot-aware wrapper writing Proj_{K*}(v_dual) into y_buf[slot^1].\n"
    "kernel void lp_socp_proj_small(device const uint *types [[buffer(0)]],\n"
    "                               device const uint *offs [[buffer(1)]],\n"
    "                               device const float *v_in [[buffer(2)]],\n"
    "                               device float *y_buf [[buffer(3)]],\n"
    "                               device const LpIterState *sts [[buffer(4)]],\n"
    "                               device LpGlobalState *g [[buffer(5)]],\n"
    "                               constant SocpP &P [[buffer(6)]],\n"
    "                               constant uint &mode [[buffer(7)]],\n"
    "                               uint gid [[thread_position_in_grid]],\n"
    "                               uint gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    if (mode == 0u && sts[0].converged != 0u) return;\n"
    "    device float *out_base = (mode == 0u)\n"
    "                                 ? (y_buf + (ulong)(sts[0].slot ^ 1u) * P.m)\n"
    "                                 : y_buf;\n"
    "    uint dual_c = (mode == 0u || mode == 2u) ? 1u : 0u;\n"
    "    for (uint c = gid; c < P.n_cones; c += gsz) {\n"
    "        uint a = offs[c], d = offs[c + 1u] - a, ct = types[c];\n"
    "        if (d > LP_CONE_SMALL_MAX) continue;\n"
    "        if (dual_c != 0u) { if (ct == 0u) ct = 5u; else if (ct == 5u) ct = 0u; }\n"
    "        device const float *z = v_in + a;\n"
    "        device float *x = out_base + a;\n"
    "        if (ct == 0u) {\n"
    "            for (uint k = 0u; k < d; k++) {\n"
    "                if (!isfinite(z[k])) { atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed); return; }\n"
    "                x[k] = 0.0f;\n"
    "            }\n"
    "        } else if (ct == 5u) {\n"
    "            for (uint k = 0u; k < d; k++) {\n"
    "                float zk = z[k];\n"
    "                if (!isfinite(zk)) { atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed); return; }\n"
    "                x[k] = zk;\n"
    "            }\n"
    "        } else if (ct == 1u) {\n"
    "            for (uint k = 0u; k < d; k++) {\n"
    "                float zk = z[k];\n"
    "                if (!isfinite(zk)) { atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed); return; }\n"
    "                x[k] = (zk > 0.0f) ? zk : 0.0f;\n"
    "            }\n"
    "        } else if (ct == 3u) {\n"
    "            float t = z[0];\n"
    "            if (!isfinite(t)) { atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed); return; }\n"
    "            if (d == 1u) { x[0] = (t > 0.0f) ? t : 0.0f; }\n"
    "            else {\n"
    "                bool nf = false; float s = safe_norm_small(z + 1u, d - 1u, nf);\n"
    "                if (nf) { atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed); return; }\n"
    "                if (s <= t) { for (uint k = 0u; k < d; k++) x[k] = z[k]; }\n"
    "                else if (s <= -t) { for (uint k = 0u; k < d; k++) x[k] = 0.0f; }\n"
    "                else {\n"
    "                    float al = 0.5f * (1.0f + t / s), to = 0.5f * (t + s);\n"
    "                    x[0] = to > 0.0f ? to : 0.0f;\n"
    "                    for (uint k = 1u; k < d; k++) x[k] = z[k] * al;\n"
    "                }\n"
    "            }\n"
    "        } else if (ct == 4u) {\n"
    "            float u = z[0], v = z[1];\n"
    "            if (!isfinite(u) || !isfinite(v)) { atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed); return; }\n"
    "            bool nf = false; float wn = safe_norm_small(z + 2u, d - 2u, nf);\n"
    "            if (nf) { atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed); return; }\n"
    "            float geom = (u >= 0.0f && v >= 0.0f) ? (1.4142135623730950488f * sqrt(u) * sqrt(v)) : -1.0f;\n"
    "            float ngeom = (u <= 0.0f && v <= 0.0f) ? (1.4142135623730950488f * sqrt(-u) * sqrt(-v)) : -1.0f;\n"
    "            if (u >= 0.0f && v >= 0.0f && wn <= geom) { for (uint k = 0u; k < d; k++) x[k] = z[k]; }\n"
    "            else if (u <= 0.0f && v <= 0.0f && wn <= ngeom) { for (uint k = 0u; k < d; k++) x[k] = 0.0f; }\n"
    "            else {\n"
    "                float muv = max(fabs(u), fabs(v));\n"
    "                float sc = (muv > 1.0e30f) ? (1.0f / muv) : 1.0f;\n"
    "                float inv_sc = (muv > 1.0e30f) ? muv : 1.0f;\n"
    "                float us = u * sc, vs = v * sc, wns = wn * sc;\n"
    "                float td = (us + vs) * LP_INV_SQRT2, v0 = (us - vs) * LP_INV_SQRT2;\n"
    "                float s = hypot_safe_f(v0, wns);\n"
    "                if (s <= td) { for (uint k = 0u; k < d; k++) x[k] = z[k]; }\n"
    "                else if (s <= -td) { for (uint k = 0u; k < d; k++) x[k] = 0.0f; }\n"
    "                else {\n"
    "                    float al = 0.5f * (1.0f + td / s), tp = 0.5f * (td + s), v0p = al * v0;\n"
    "                    float uo = (tp + v0p) * LP_INV_SQRT2 * inv_sc;\n"
    "                    float vo = (tp - v0p) * LP_INV_SQRT2 * inv_sc;\n"
    "                    x[0] = uo > 0.0f ? uo : 0.0f; x[1] = vo > 0.0f ? vo : 0.0f;\n"
    "                    for (uint k = 2u; k < d; k++) x[k] = z[k] * al;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_socp_proj_large(device const uint *types [[buffer(0)]],\n"
    "                               device const uint *offs [[buffer(1)]],\n"
    "                               device const uint *large_ids [[buffer(2)]],\n"
    "                               device const float *v_in [[buffer(3)]],\n"
    "                               device float *y_buf [[buffer(4)]],\n"
    "                               device const LpIterState *sts [[buffer(5)]],\n"
    "                               device LpGlobalState *g [[buffer(6)]],\n"
    "                               constant SocpP &P [[buffer(7)]],\n"
    "                               constant uint &mode [[buffer(8)]],\n"
    "                               uint tgid [[threadgroup_position_in_grid]],\n"
    "                               uint lid [[thread_index_in_threadgroup]],\n"
    "                               uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                               uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    if (mode == 0u && sts[0].converged != 0u) return;\n"
    "    device float *out_base = (mode == 0u)\n"
    "                                 ? (y_buf + (ulong)(sts[0].slot ^ 1u) * P.m)\n"
    "                                 : y_buf;\n"
    "    uint dual_c = (mode == 0u || mode == 2u) ? 1u : 0u;\n"
    "    uint nl = min(atomic_load_explicit(&g->n_large, memory_order_relaxed),\n"
    "                  P.large_cap);\n"
    "    threadgroup float tg_mx[8]; threadgroup float2 tg_sq[8]; threadgroup uint tg_err;\n"
    "    for (uint li = tgid; li < nl; li += LP_MAX_LARGE) {\n"
    "        uint c = large_ids[li], a = offs[c], d = offs[c + 1u] - a, ct = types[c];\n"
    "        if (dual_c != 0u) { if (ct == 0u) ct = 5u; else if (ct == 5u) ct = 0u; }\n"
    "        if (lid == 0u) tg_err = 0u;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        device const float *z = v_in + a;\n"
    "        device float *x = out_base + a;\n"
    "        if (ct == 0u || ct == 5u || ct == 1u) {\n"
    "            uint le = 0u;\n"
    "            for (uint k = lid; k < d; k += 256u) {\n"
    "                float zk = z[k];\n"
    "                if (!isfinite(zk)) { le = 1u; break; }\n"
    "                x[k] = (ct == 0u) ? 0.0f : ((ct == 5u) ? zk : (zk > 0.0f ? zk : 0.0f));\n"
    "            }\n"
    "            if (le != 0u) atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            continue;\n"
    "        }\n"
    "        uint sk = (ct == 4u) ? 2u : 1u;\n"
    "        float lmx = 0.0f;\n"
    "        uint bad = 0u;\n"
    "        if (lid == 0u) {\n"
    "            if (!isfinite(z[0])) bad = 1u;\n"
    "            if (ct == 4u && !isfinite(z[1])) bad = 1u;\n"
    "        }\n"
    "        for (uint k = sk + lid; k < d; k += 256u) {\n"
    "            float zk = z[k];\n"
    "            if (!isfinite(zk)) { bad = 1u; break; }\n"
    "            lmx = max(lmx, fabs(zk));\n"
    "        }\n"
    "        lmx = simd_max(lmx);\n"
    "        if (simd_any(bad != 0u) && sid == 0u) tg_err = 1u;\n"
    "        if (sid == 0u) tg_mx[sg_id] = lmx;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg_id == 0u) { float m0 = simd_max((sid < 8u) ? tg_mx[sid] : 0.0f); if (sid == 0u) tg_mx[0] = m0; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tg_err != 0u) {\n"
    "            if (lid == 0u) atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        float gmx = tg_mx[0], inv_mx = gmx > 0.0f ? (1.0f / gmx) : 0.0f;\n"
    "        float2 lsq = float2(0.0f, 0.0f);\n"
    "        if (gmx > 0.0f) { for (uint k = sk + lid; k < d; k += 256u) { float s = z[k] * inv_mx; lsq = df_add_f(lsq, s * s); } }\n"
    "        lsq = simd_df_sum(lsq);\n"
    "        if (sid == 0u) tg_sq[sg_id] = lsq;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg_id == 0u) { float2 s0 = simd_df_sum((sid < 8u) ? tg_sq[sid] : float2(0.0f, 0.0f)); if (sid == 0u) tg_sq[0] = s0; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float wn = gmx * sqrt(max(tg_sq[0].x + tg_sq[0].y, 0.0f));\n"
    "        if (ct == 3u) {\n"
    "            float t = z[0];\n"
    "            if (wn <= t) { for (uint k = lid; k < d; k += 256u) x[k] = z[k]; }\n"
    "            else if (wn <= -t) { for (uint k = lid; k < d; k += 256u) x[k] = 0.0f; }\n"
    "            else {\n"
    "                float al = 0.5f * (1.0f + t / wn);\n"
    "                if (lid == 0u) { float to = 0.5f * (t + wn); x[0] = to > 0.0f ? to : 0.0f; }\n"
    "                for (uint k = 1u + lid; k < d; k += 256u) x[k] = z[k] * al;\n"
    "            }\n"
    "        } else {\n"
    "            float u = z[0], v = z[1];\n"
    "            float geom = (u >= 0.0f && v >= 0.0f) ? (1.4142135623730950488f * sqrt(u) * sqrt(v)) : -1.0f;\n"
    "            float ngeom = (u <= 0.0f && v <= 0.0f) ? (1.4142135623730950488f * sqrt(-u) * sqrt(-v)) : -1.0f;\n"
    "            if (u >= 0.0f && v >= 0.0f && wn <= geom) { for (uint k = lid; k < d; k += 256u) x[k] = z[k]; }\n"
    "            else if (u <= 0.0f && v <= 0.0f && wn <= ngeom) { for (uint k = lid; k < d; k += 256u) x[k] = 0.0f; }\n"
    "            else {\n"
    "                float muv = max(fabs(u), fabs(v));\n"
    "                float sc = (muv > 1.0e30f) ? (1.0f / muv) : 1.0f;\n"
    "                float inv_sc = (muv > 1.0e30f) ? muv : 1.0f;\n"
    "                float us = u * sc, vs = v * sc, wns = wn * sc;\n"
    "                float td = (us + vs) * LP_INV_SQRT2, v0 = (us - vs) * LP_INV_SQRT2;\n"
    "                float s = hypot_safe_f(v0, wns);\n"
    "                if (s <= td) { for (uint k = lid; k < d; k += 256u) x[k] = z[k]; }\n"
    "                else if (s <= -td) { for (uint k = lid; k < d; k += 256u) x[k] = 0.0f; }\n"
    "                else {\n"
    "                    float al = 0.5f * (1.0f + td / s);\n"
    "                    if (lid == 0u) {\n"
    "                        float tp = 0.5f * (td + s), v0p = al * v0;\n"
    "                        float uo = (tp + v0p) * LP_INV_SQRT2 * inv_sc;\n"
    "                        float vo = (tp - v0p) * LP_INV_SQRT2 * inv_sc;\n"
    "                        x[0] = uo > 0.0f ? uo : 0.0f; x[1] = vo > 0.0f ? vo : 0.0f;\n"
    "                    }\n"
    "                    for (uint k = 2u + lid; k < d; k += 256u) x[k] = z[k] * al;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_socp_dual_red(device const float *y_buf [[buffer(0)]],\n"
    "                             device const float *ax_buf [[buffer(1)]],\n"
    "                             device float2 *red [[buffer(2)]],\n"
    "                             device const LpIterState *sts [[buffer(3)]],\n"
    "                             device LpGlobalState *g [[buffer(4)]],\n"
    "                             constant SocpP &P [[buffer(5)]],\n"
    "                             uint gid [[thread_position_in_grid]],\n"
    "                             uint gsz [[threads_per_grid]],\n"
    "                             uint tgid [[threadgroup_position_in_grid]],\n"
    "                             uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                             uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    LpIterState st = sts[0];\n"
    "    if (st.converged != 0u) return;\n"
    "    device const float *y_cur = y_buf + (ulong)st.slot * P.m;\n"
    "    device const float *y_new = y_buf + (ulong)(st.slot ^ 1u) * P.m;\n"
    "    device const float *ax_cur = ax_buf + (ulong)st.slot * P.m;\n"
    "    device const float *ax_new = ax_buf + (ulong)(st.slot ^ 1u) * P.m;\n"
    "    float2 dy2 = float2(0.0f, 0.0f), inter = float2(0.0f, 0.0f);\n"
    "    for (uint i = gid; i < P.m; i += gsz) {\n"
    "        float dy = y_new[i] - y_cur[i], dax = ax_new[i] - ax_cur[i];\n"
    "        dy2 = df_add_f(dy2, dy * dy);\n"
    "        inter = df_add_f(inter, dy * dax);\n"
    "    }\n"
    "    dy2 = simd_df_sum(dy2); inter = simd_df_sum(inter);\n"
    "    threadgroup float2 t0[8], t1[8];\n"
    "    if (sid == 0u) { t0[sg_id] = dy2; t1[sg_id] = inter; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s0 = simd_df_sum((sid < 8u) ? t0[sid] : float2(0.0f, 0.0f));\n"
    "        float2 s1 = simd_df_sum((sid < 8u) ? t1[sid] : float2(0.0f, 0.0f));\n"
    "        if (sid == 0u) {\n"
    "            red[1ul * P.red_stride + tgid] = s0;\n"
    "            red[2ul * P.red_stride + tgid] = s1;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_socp_step_ctrl(device const float2 *red [[buffer(0)]],\n"
    "                              device LpIterState *sts [[buffer(1)]],\n"
    "                              device LpGlobalState *g [[buffer(2)]],\n"
    "                              constant SocpP &P [[buffer(3)]],\n"
    "                              uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    LpIterState st = sts[0];\n"
    "    if (st.converged != 0u) return;\n"
    "    float2 dx2 = red_sum_ch(red, 0u, 0u, P.red_stride, P.ntg_n, sid);\n"
    "    float2 dy2 = red_sum_ch(red, 0u, 1u, P.red_stride, P.ntg_m, sid);\n"
    "    float2 inter = red_sum_ch(red, 0u, 2u, P.red_stride, P.ntg_m, sid);\n"
    "    if (sid != 0u) return;\n"
    "    st.iters = P.iter;\n"
    "    float dxs = max(dx2.x + dx2.y, 0.0f), dys = max(dy2.x + dy2.y, 0.0f);\n"
    "    float mov = 0.5f * st.omega * dxs + (0.5f / st.omega) * dys;\n"
    "    float ai = fabs(inter.x + inter.y);\n"
    "    float ebar = (ai > 1.0e-30f) ? (mov / ai) : 1.0e12f;\n"
    "    bool no_adapt = (P.flags & 4u) != 0u;\n"
    "    if (!no_adapt && st.eta > 0.99f * ebar && ai > 1.0e-30f) {\n"
    "        st.accepted = 0u;\n"
    "        st.eta = clamp(min(0.8f * ebar, 0.5f * st.eta), 1.0e-7f, 1.0e6f);\n"
    "    } else {\n"
    "        st.slot ^= 1u; st.last_eta = st.eta; st.avg_w += st.eta;\n"
    "        st.accepted = 1u; st.steps_since_rst += 1u;\n"
    "        if (!no_adapt) {\n"
    "            float grow = st.eta * (1.0f + 0.35f / sqrt((float)P.iter));\n"
    "            st.eta = clamp(min(0.95f * ebar, grow), 1.0e-7f, 1.0e6f);\n"
    "        }\n"
    "    }\n"
    "    sts[0] = st;\n"
    "}\n"
    "\n"
    "kernel void lp_socp_kkt_prep(device const float *b_vec [[buffer(0)]],\n"
    "                             device const float *x_buf [[buffer(1)]],\n"
    "                             device const float *y_buf [[buffer(2)]],\n"
    "                             device const float *ax_buf [[buffer(3)]],\n"
    "                             device float *avg_buf [[buffer(4)]],\n"
    "                             device float *s_cur_in [[buffer(5)]],\n"
    "                             device float *s_avg_in [[buffer(6)]],\n"
    "                             device const LpIterState *sts [[buffer(7)]],\n"
    "                             device LpGlobalState *g [[buffer(8)]],\n"
    "                             constant SocpP &P [[buffer(9)]],\n"
    "                             uint gid [[thread_position_in_grid]],\n"
    "                             uint gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    LpIterState st = sts[0];\n"
    "    if (st.converged != 0u) return;\n"
    "    device const float *x_cur = x_buf + (ulong)st.slot * P.n;\n"
    "    device const float *y_cur = y_buf + (ulong)st.slot * P.m;\n"
    "    device const float *ax_cur = ax_buf + (ulong)st.slot * P.m;\n"
    "    device float *x_avg = avg_buf;\n"
    "    device float *y_avg = avg_buf + 2ul * P.n;\n"
    "    device float *ax_avg = avg_buf + 2ul * P.n + 2ul * P.m;\n"
    "    float inv_w = (st.avg_w > 0.0f) ? (1.0f / st.avg_w) : 0.0f;\n"
    "    for (uint j = gid; j < P.n; j += gsz) {\n"
    "        if (st.accepted != 0u) x_avg[j] = fma(st.last_eta, x_cur[j], x_avg[j]);\n"
    "    }\n"
    "    for (uint i = gid; i < P.m; i += gsz) {\n"
    "        float axc = ax_cur[i], axa = ax_avg[i];\n"
    "        if (st.accepted != 0u) {\n"
    "            y_avg[i] = fma(st.last_eta, y_cur[i], y_avg[i]);\n"
    "            axa = fma(st.last_eta, axc, axa); ax_avg[i] = axa;\n"
    "        }\n"
    "        float sc0 = b_vec[i] - axc;\n"
    "        float sa0 = (inv_w > 0.0f) ? (b_vec[i] - axa * inv_w) : 0.0f;\n"
    "        if (!isfinite(sc0) || !isfinite(sa0)) {\n"
    "            atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        s_cur_in[i] = sc0;\n"
    "        s_avg_in[i] = sa0;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_socp_kkt_m(device const float *b_vec [[buffer(0)]],\n"
    "                          device const float *y_buf [[buffer(1)]],\n"
    "                          device const float *ax_buf [[buffer(2)]],\n"
    "                          device const float *avg_buf [[buffer(3)]],\n"
    "                          device const float *s_cur [[buffer(4)]],\n"
    "                          device const float *s_avg [[buffer(5)]],\n"
    "                          device float2 *red [[buffer(6)]],\n"
    "                          device const LpIterState *sts [[buffer(7)]],\n"
    "                          device LpGlobalState *g [[buffer(8)]],\n"
    "                          constant SocpP &P [[buffer(9)]],\n"
    "                          uint gid [[thread_position_in_grid]],\n"
    "                          uint gsz [[threads_per_grid]],\n"
    "                          uint tgid [[threadgroup_position_in_grid]],\n"
    "                          uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                          uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    LpIterState st = sts[0];\n"
    "    if (st.converged != 0u) return;\n"
    "    device const float *y_cur = y_buf + (ulong)st.slot * P.m;\n"
    "    device const float *ax_cur = ax_buf + (ulong)st.slot * P.m;\n"
    "    device const float *y_avg = avg_buf + 2ul * P.n;\n"
    "    device const float *ax_avg = avg_buf + 2ul * P.n + 2ul * P.m;\n"
    "    float inv_w = (st.avg_w > 0.0f) ? (1.0f / st.avg_w) : 0.0f;\n"
    "    float rpc = 0.0f, rpa = 0.0f;\n"
    "    float2 doc = float2(0.0f, 0.0f), doa = float2(0.0f, 0.0f);\n"
    "    float2 syc = float2(0.0f, 0.0f), sya = float2(0.0f, 0.0f);\n"
    "    for (uint i = gid; i < P.m; i += gsz) {\n"
    "        float bi = b_vec[i], yi = y_cur[i], si = s_cur[i];\n"
    "        rpc = max(rpc, fabs(ax_cur[i] + si - bi));\n"
    "        doc = df_add_f(doc, -bi * yi);\n"
    "        syc = df_add_f(syc, si * yi);\n"
    "        if (inv_w > 0.0f) {\n"
    "            float ya = y_avg[i] * inv_w, sa = s_avg[i];\n"
    "            rpa = max(rpa, fabs(ax_avg[i] * inv_w + sa - bi));\n"
    "            doa = df_add_f(doa, -bi * ya);\n"
    "            sya = df_add_f(sya, sa * ya);\n"
    "        }\n"
    "    }\n"
    "    rpc = simd_max(rpc); rpa = simd_max(rpa);\n"
    "    doc = simd_df_sum(doc); doa = simd_df_sum(doa);\n"
    "    syc = simd_df_sum(syc); sya = simd_df_sum(sya);\n"
    "    threadgroup float trc[8], tra[8];\n"
    "    threadgroup float2 tdc[8], tda[8], tsc[8], tsa[8];\n"
    "    if (sid == 0u) {\n"
    "        trc[sg_id] = rpc; tra[sg_id] = rpa;\n"
    "        tdc[sg_id] = doc; tda[sg_id] = doa;\n"
    "        tsc[sg_id] = syc; tsa[sg_id] = sya;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float m0 = simd_max((sid < 8u) ? trc[sid] : 0.0f);\n"
    "        float m1 = simd_max((sid < 8u) ? tra[sid] : 0.0f);\n"
    "        float2 d0 = simd_df_sum((sid < 8u) ? tdc[sid] : float2(0.0f, 0.0f));\n"
    "        float2 d1 = simd_df_sum((sid < 8u) ? tda[sid] : float2(0.0f, 0.0f));\n"
    "        float2 c0 = simd_df_sum((sid < 8u) ? tsc[sid] : float2(0.0f, 0.0f));\n"
    "        float2 c1 = simd_df_sum((sid < 8u) ? tsa[sid] : float2(0.0f, 0.0f));\n"
    "        if (sid == 0u) {\n"
    "            red[1ul * P.red_stride + tgid] = d0;\n"
    "            red[2ul * P.red_stride + tgid] = c0;\n"
    "            red[3ul * P.red_stride + tgid] = float2(m0, m1);\n"
    "            red[5ul * P.red_stride + tgid] = d1;\n"
    "            red[6ul * P.red_stride + tgid] = c1;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_socp_kkt_n(device const uint *at_rp [[buffer(0)]],\n"
    "                          device const uint *at_ci [[buffer(1)]],\n"
    "                          device const float *at_v [[buffer(2)]],\n"
    "                          device const float *c [[buffer(3)]],\n"
    "                          device const float *x_buf [[buffer(4)]],\n"
    "                          device const float *y_buf [[buffer(5)]],\n"
    "                          device const float *avg_buf [[buffer(6)]],\n"
    "                          device float *aty_cur [[buffer(7)]],\n"
    "                          device float *aty_avg [[buffer(8)]],\n"
    "                          device float2 *red [[buffer(9)]],\n"
    "                          device const LpIterState *sts [[buffer(10)]],\n"
    "                          device LpGlobalState *g [[buffer(11)]],\n"
    "                          constant SocpP &P [[buffer(12)]],\n"
    "                          uint gid [[thread_position_in_grid]],\n"
    "                          uint gsz [[threads_per_grid]],\n"
    "                          uint tgid [[threadgroup_position_in_grid]],\n"
    "                          uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                          uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    LpIterState st = sts[0];\n"
    "    if (st.converged != 0u) return;\n"
    "    device const float *x_cur = x_buf + (ulong)st.slot * P.n;\n"
    "    device const float *y_cur = y_buf + (ulong)st.slot * P.m;\n"
    "    device const float *x_avg = avg_buf;\n"
    "    device const float *y_avg = avg_buf + 2ul * P.n;\n"
    "    float inv_w = (st.avg_w > 0.0f) ? (1.0f / st.avg_w) : 0.0f;\n"
    "    float rdc = 0.0f, rda = 0.0f;\n"
    "    float2 poc = float2(0.0f, 0.0f), poa = float2(0.0f, 0.0f);\n"
    "    for (uint j = gid; j < P.n; j += gsz) {\n"
    "        float cj = c[j];\n"
    "        float atyc, atya = 0.0f;\n"
    "        if (P.has_at != 0u) {\n"
    "            float2 ac = float2(0.0f, 0.0f), aa = float2(0.0f, 0.0f);\n"
    "            for (uint p = at_rp[j], pe = at_rp[j + 1u]; p < pe; p++) {\n"
    "                uint row = at_ci[p]; float av = at_v[p];\n"
    "                ac = df_add_f(ac, av * y_cur[row]);\n"
    "                if (inv_w > 0.0f) aa = df_add_f(aa, av * (y_avg[row] * inv_w));\n"
    "            }\n"
    "            atyc = ac.x + ac.y; atya = aa.x + aa.y;\n"
    "        } else {\n"
    "            atyc = aty_cur[j]; aty_cur[j] = 0.0f;\n"
    "            atya = aty_avg[j]; aty_avg[j] = 0.0f;\n"
    "        }\n"
    "        poc = df_add_f(poc, cj * x_cur[j]);\n"
    "        rdc = max(rdc, fabs(atyc + cj));\n"
    "        if (inv_w > 0.0f) {\n"
    "            poa = df_add_f(poa, cj * (x_avg[j] * inv_w));\n"
    "            rda = max(rda, fabs(atya + cj));\n"
    "        }\n"
    "    }\n"
    "    rdc = simd_max(rdc); rda = simd_max(rda);\n"
    "    poc = simd_df_sum(poc); poa = simd_df_sum(poa);\n"
    "    threadgroup float trc[8], tra[8]; threadgroup float2 tpc[8], tpa[8];\n"
    "    if (sid == 0u) { trc[sg_id] = rdc; tra[sg_id] = rda; tpc[sg_id] = poc; tpa[sg_id] = poa; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float m0 = simd_max((sid < 8u) ? trc[sid] : 0.0f);\n"
    "        float m1 = simd_max((sid < 8u) ? tra[sid] : 0.0f);\n"
    "        float2 s0 = simd_df_sum((sid < 8u) ? tpc[sid] : float2(0.0f, 0.0f));\n"
    "        float2 s1 = simd_df_sum((sid < 8u) ? tpa[sid] : float2(0.0f, 0.0f));\n"
    "        if (sid == 0u) {\n"
    "            red[0ul * P.red_stride + tgid] = s0;\n"
    "            red[4ul * P.red_stride + tgid] = s1;\n"
    "            red[7ul * P.red_stride + tgid] = float2(m0, m1);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_socp_kkt_ctrl(device const float2 *red [[buffer(0)]],\n"
    "                             device LpIterState *sts [[buffer(1)]],\n"
    "                             device LpGlobalState *g [[buffer(2)]],\n"
    "                             constant SocpP &P [[buffer(3)]],\n"
    "                             uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    LpIterState st = sts[0];\n"
    "    if (st.converged != 0u) return;\n"
    "    float2 poc = red_sum_ch(red, 0u, 0u, P.red_stride, P.ntg_n, sid);\n"
    "    float2 doc = red_sum_ch(red, 0u, 1u, P.red_stride, P.ntg_m, sid);\n"
    "    float2 syc = red_sum_ch(red, 0u, 2u, P.red_stride, P.ntg_m, sid);\n"
    "    float2 rp = red_max_ch(red, 0u, 3u, P.red_stride, P.ntg_m, sid);\n"
    "    float2 poa = red_sum_ch(red, 0u, 4u, P.red_stride, P.ntg_n, sid);\n"
    "    float2 doa = red_sum_ch(red, 0u, 5u, P.red_stride, P.ntg_m, sid);\n"
    "    float2 sya = red_sum_ch(red, 0u, 6u, P.red_stride, P.ntg_m, sid);\n"
    "    float2 rd = red_max_ch(red, 0u, 7u, P.red_stride, P.ntg_n, sid);\n"
    "    if (sid != 0u) return;\n"
    "    st.accepted = 0u; st.do_restart = 0u;\n"
    "    float pc = poc.x + poc.y, dc = doc.x + doc.y;\n"
    "    float rel_pc = rp.x / (1.0f + st.b_inf), rel_dc = rd.x / (1.0f + st.c_inf);\n"
    "    float rel_gc = fabs(pc - dc) / (1.0f + fabs(pc) + fabs(dc));\n"
    "    float sc_c = max(rel_pc, max(rel_dc, rel_gc));\n"
    "    bool use_avg = false;\n"
    "    float pw = pc, dw = dc, rpw = rel_pc, rdw = rel_dc, rgw = rel_gc, scw = sc_c;\n"
    "    float csw = fabs(syc.x + syc.y) / (1.0f + fabs(pc) + fabs(dc));\n"
    "    if (st.avg_w > 0.0f) {\n"
    "        float pa = poa.x + poa.y, da = doa.x + doa.y;\n"
    "        float rel_pa = rp.y / (1.0f + st.b_inf), rel_da = rd.y / (1.0f + st.c_inf);\n"
    "        float rel_ga = fabs(pa - da) / (1.0f + fabs(pa) + fabs(da));\n"
    "        float sc_a = max(rel_pa, max(rel_da, rel_ga));\n"
    "        if (sc_a < sc_c) {\n"
    "            use_avg = true;\n"
    "            pw = pa; dw = da; rpw = rel_pa; rdw = rel_da; rgw = rel_ga; scw = sc_a;\n"
    "            csw = fabs(sya.x + sya.y) / (1.0f + fabs(pa) + fabs(da));\n"
    "        }\n"
    "    }\n"
    "    st.p_obj = pw; st.d_obj = dw; st.rel_p = rpw; st.rel_d = rdw;\n"
    "    st.rel_gap = rgw; st.comp_slack = csw; st.use_avg_win = use_avg ? 1u : 0u;\n"
    "    bool fixed_it = (P.flags & 1u) != 0u;\n"
    "    bool no_rst = (P.flags & 2u) != 0u;\n"
    "    if (!isfinite(scw) || !isfinite(pw) || !isfinite(dw)) {\n"
    "        atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "        st.status = 4u; if (!fixed_it) st.converged = 2u;\n"
    "    } else if (rpw <= P.tol_p && rdw <= P.tol_d && rgw <= P.tol_g) {\n"
    "        st.status = 0u; if (!fixed_it) st.converged = 1u;\n"
    "    } else {\n"
    "        st.status = 1u;\n"
    "        if (!no_rst && P.iter < P.max_iters) {\n"
    "            if (st.kkt_at_rst >= 0.5f * FLT_MAX) {\n"
    "                st.kkt_at_rst = scw; st.kkt_prev = scw;\n"
    "            } else {\n"
    "                uint art = max(64u, (uint)(0.36f * (float)P.iter));\n"
    "                bool dr = (scw <= 0.2f * st.kkt_at_rst) ||\n"
    "                          (scw <= 0.8f * st.kkt_at_rst && scw > st.kkt_prev) ||\n"
    "                          (st.steps_since_rst >= art);\n"
    "                if (dr) { st.do_restart = 1u; st.kkt_at_rst = scw; }\n"
    "                st.kkt_prev = scw;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    sts[0] = st;\n"
    "}\n"
    "\n"
    "kernel void lp_socp_apply_rst_n(device float *x_buf [[buffer(0)]],\n"
    "                                device float *avg_buf [[buffer(1)]],\n"
    "                                device float2 *red [[buffer(2)]],\n"
    "                                device const LpIterState *sts [[buffer(3)]],\n"
    "                                device LpGlobalState *g [[buffer(4)]],\n"
    "                                constant SocpP &P [[buffer(5)]],\n"
    "                                uint gid [[thread_position_in_grid]],\n"
    "                                uint gsz [[threads_per_grid]],\n"
    "                                uint tgid [[threadgroup_position_in_grid]],\n"
    "                                uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                                uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    LpIterState st = sts[0];\n"
    "    bool copy_win = ((st.converged == 1u || P.iter == P.max_iters) && st.use_avg_win != 0u && st.avg_w > 0.0f);\n"
    "    if (st.do_restart == 0u && !copy_win) return;\n"
    "    device float *x_cur = x_buf + (ulong)st.slot * P.n;\n"
    "    device float *x_avg = avg_buf;\n"
    "    device float *x_rst = avg_buf + P.n;\n"
    "    float inv_w = (st.avg_w > 0.0f) ? (1.0f / st.avg_w) : 0.0f;\n"
    "    float2 dxr = float2(0.0f, 0.0f);\n"
    "    for (uint j = gid; j < P.n; j += gsz) {\n"
    "        float xc = x_cur[j];\n"
    "        if ((copy_win || (st.do_restart != 0u && st.use_avg_win != 0u)) && inv_w > 0.0f) {\n"
    "            xc = x_avg[j] * inv_w; x_cur[j] = xc;\n"
    "        }\n"
    "        if (st.do_restart != 0u) {\n"
    "            float d = xc - x_rst[j];\n"
    "            dxr = df_add_f(dxr, d * d);\n"
    "            x_rst[j] = xc; x_avg[j] = 0.0f;\n"
    "        }\n"
    "    }\n"
    "    dxr = simd_df_sum(dxr);\n"
    "    threadgroup float2 tg[8];\n"
    "    if (sid == 0u) tg[sg_id] = dxr;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s = simd_df_sum((sid < 8u) ? tg[sid] : float2(0.0f, 0.0f));\n"
    "        if (sid == 0u) red[0ul * P.red_stride + tgid] = s;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_socp_apply_rst_m(device float *y_buf [[buffer(0)]],\n"
    "                                device float *ax_buf [[buffer(1)]],\n"
    "                                device float *avg_buf [[buffer(2)]],\n"
    "                                device float2 *red [[buffer(3)]],\n"
    "                                device const LpIterState *sts [[buffer(4)]],\n"
    "                                device LpGlobalState *g [[buffer(5)]],\n"
    "                                constant SocpP &P [[buffer(6)]],\n"
    "                                uint gid [[thread_position_in_grid]],\n"
    "                                uint gsz [[threads_per_grid]],\n"
    "                                uint tgid [[threadgroup_position_in_grid]],\n"
    "                                uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                                uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    LpIterState st = sts[0];\n"
    "    bool copy_win = ((st.converged == 1u || P.iter == P.max_iters) && st.use_avg_win != 0u && st.avg_w > 0.0f);\n"
    "    if (st.do_restart == 0u && !copy_win) return;\n"
    "    device float *y_cur = y_buf + (ulong)st.slot * P.m;\n"
    "    device float *ax_cur = ax_buf + (ulong)st.slot * P.m;\n"
    "    device float *y_avg = avg_buf + 2ul * P.n;\n"
    "    device float *y_rst = avg_buf + 2ul * P.n + P.m;\n"
    "    device float *ax_avg = avg_buf + 2ul * P.n + 2ul * P.m;\n"
    "    float inv_w = (st.avg_w > 0.0f) ? (1.0f / st.avg_w) : 0.0f;\n"
    "    float2 dyr = float2(0.0f, 0.0f);\n"
    "    for (uint i = gid; i < P.m; i += gsz) {\n"
    "        float yc = y_cur[i];\n"
    "        if ((copy_win || (st.do_restart != 0u && st.use_avg_win != 0u)) && inv_w > 0.0f) {\n"
    "            yc = y_avg[i] * inv_w; y_cur[i] = yc;\n"
    "            ax_cur[i] = ax_avg[i] * inv_w;\n"
    "        }\n"
    "        if (st.do_restart != 0u) {\n"
    "            float d = yc - y_rst[i];\n"
    "            dyr = df_add_f(dyr, d * d);\n"
    "            y_rst[i] = yc; y_avg[i] = 0.0f; ax_avg[i] = 0.0f;\n"
    "        }\n"
    "    }\n"
    "    dyr = simd_df_sum(dyr);\n"
    "    threadgroup float2 tg[8];\n"
    "    if (sid == 0u) tg[sg_id] = dyr;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s = simd_df_sum((sid < 8u) ? tg[sid] : float2(0.0f, 0.0f));\n"
    "        if (sid == 0u) red[1ul * P.red_stride + tgid] = s;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_socp_infeas_prep(device const float *x_buf [[buffer(0)]],\n"
    "                                device const float *y_buf [[buffer(1)]],\n"
    "                                device const float *avg_buf [[buffer(2)]],\n"
    "                                device float *x_ray [[buffer(3)]],\n"
    "                                device float *y_ray [[buffer(4)]],\n"
    "                                device const LpIterState *sts [[buffer(5)]],\n"
    "                                device LpGlobalState *g [[buffer(6)]],\n"
    "                                constant SocpP &P [[buffer(7)]],\n"
    "                                uint gid [[thread_position_in_grid]],\n"
    "                                uint gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    LpIterState st = sts[0];\n"
    "    if (st.converged != 0u) return;\n"
    "    device const float *x_cur = x_buf + (ulong)st.slot * P.n;\n"
    "    device const float *y_cur = y_buf + (ulong)st.slot * P.m;\n"
    "    device const float *x_rst = avg_buf + P.n;\n"
    "    device const float *y_rst = avg_buf + 2ul * P.n + P.m;\n"
    "    for (uint j = gid; j < P.n; j += gsz) x_ray[j] = x_cur[j] - x_rst[j];\n"
    "    for (uint i = gid; i < P.m; i += gsz) y_ray[i] = y_cur[i] - y_rst[i];\n"
    "}\n"
    "\n"
    "kernel void lp_socp_infeas_eval1(device const uint *a_rp [[buffer(0)]],\n"
    "                                 device const uint *a_ci [[buffer(1)]],\n"
    "                                 device const float *a_v [[buffer(2)]],\n"
    "                                 device const float *x_ray [[buffer(3)]],\n"
    "                                 device const float *v_proj [[buffer(4)]],\n"
    "                                 device float *neg_ax [[buffer(5)]],\n"
    "                                 device float2 *red [[buffer(6)]],\n"
    "                                 device const LpIterState *sts [[buffer(7)]],\n"
    "                                 device LpGlobalState *g [[buffer(8)]],\n"
    "                                 constant SocpP &P [[buffer(9)]],\n"
    "                                 uint gid [[thread_position_in_grid]],\n"
    "                                 uint gsz [[threads_per_grid]],\n"
    "                                 uint tgid [[threadgroup_position_in_grid]],\n"
    "                                 uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                                 uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u || sts[0].converged != 0u) return;\n"
    "    float xmx = 0.0f, vmx = 0.0f;\n"
    "    for (uint j = gid; j < P.n; j += gsz) xmx = max(xmx, fabs(x_ray[j]));\n"
    "    for (uint i = gid; i < P.m; i += gsz) {\n"
    "        vmx = max(vmx, fabs(v_proj[i]));\n"
    "        float2 acc = float2(0.0f, 0.0f);\n"
    "        for (uint p = a_rp[i], pe = a_rp[i + 1u]; p < pe; p++) {\n"
    "            acc = df_add_f(acc, a_v[p] * x_ray[a_ci[p]]);\n"
    "        }\n"
    "        neg_ax[i] = -(acc.x + acc.y);\n"
    "    }\n"
    "    xmx = simd_max(xmx); vmx = simd_max(vmx);\n"
    "    threadgroup float tx[8], tv[8];\n"
    "    if (sid == 0u) { tx[sg_id] = xmx; tv[sg_id] = vmx; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float m0 = simd_max((sid < 8u) ? tx[sid] : 0.0f);\n"
    "        float m1 = simd_max((sid < 8u) ? tv[sid] : 0.0f);\n"
    "        if (sid == 0u) red[3ul * P.red_stride + tgid] = float2(m0, m1);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_socp_infeas_eval2(device const uint *at_rp [[buffer(0)]],\n"
    "                                 device const uint *at_ci [[buffer(1)]],\n"
    "                                 device const float *at_v [[buffer(2)]],\n"
    "                                 device const float *c [[buffer(3)]],\n"
    "                                 device const float *b_vec [[buffer(4)]],\n"
    "                                 device const float *x_ray [[buffer(5)]],\n"
    "                                 device const float *v_proj [[buffer(6)]],\n"
    "                                 device const float *neg_ax [[buffer(7)]],\n"
    "                                 device const float *neg_ax_proj [[buffer(8)]],\n"
    "                                 device float *atv_ray [[buffer(9)]],\n"
    "                                 device float2 *red [[buffer(10)]],\n"
    "                                 device const LpIterState *sts [[buffer(11)]],\n"
    "                                 device LpGlobalState *g [[buffer(12)]],\n"
    "                                 constant SocpP &P [[buffer(13)]],\n"
    "                                 uint gid [[thread_position_in_grid]],\n"
    "                                 uint gsz [[threads_per_grid]],\n"
    "                                 uint tgid [[threadgroup_position_in_grid]],\n"
    "                                 uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                                 uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u || sts[0].converged != 0u) return;\n"
    "    uint ntg_p = max(P.ntg_n, P.ntg_m);\n"
    "    float2 nrm = red_max_ch(red, 0u, 3u, P.red_stride, ntg_p, sid);\n"
    "    float inv_x = (nrm.x > 1.0e-8f) ? (1.0f / nrm.x) : 0.0f;\n"
    "    float inv_v = (nrm.y > 1.0e-8f) ? (1.0f / nrm.y) : 0.0f;\n"
    "    float2 mby = float2(0.0f, 0.0f), cu = float2(0.0f, 0.0f);\n"
    "    float rinf = 0.0f, viol = 0.0f;\n"
    "    for (uint i = gid; i < P.m; i += gsz) {\n"
    "        if (inv_v > 0.0f) mby = df_add_f(mby, -b_vec[i] * (v_proj[i] * inv_v));\n"
    "        if (inv_x > 0.0f) viol = max(viol, fabs(neg_ax[i] - neg_ax_proj[i]) * inv_x);\n"
    "    }\n"
    "    for (uint j = gid; j < P.n; j += gsz) {\n"
    "        if (inv_x > 0.0f) cu = df_add_f(cu, c[j] * (x_ray[j] * inv_x));\n"
    "        float atv_j = 0.0f;\n"
    "        if (P.has_at == 0u) { atv_j = atv_ray[j]; atv_ray[j] = 0.0f; }\n"
    "        if (inv_v > 0.0f) {\n"
    "            if (P.has_at != 0u) {\n"
    "                float2 acc = float2(0.0f, 0.0f);\n"
    "                for (uint p = at_rp[j], pe = at_rp[j + 1u]; p < pe; p++) {\n"
    "                    acc = df_add_f(acc, at_v[p] * (v_proj[at_ci[p]] * inv_v));\n"
    "                }\n"
    "                rinf = max(rinf, fabs(acc.x + acc.y));\n"
    "            } else {\n"
    "                rinf = max(rinf, fabs(atv_j * inv_v));\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    mby = simd_df_sum(mby); cu = simd_df_sum(cu);\n"
    "    rinf = simd_max(rinf); viol = simd_max(viol);\n"
    "    threadgroup float2 tm[8], tc[8]; threadgroup float tr[8], tv[8];\n"
    "    if (sid == 0u) { tm[sg_id] = mby; tc[sg_id] = cu; tr[sg_id] = rinf; tv[sg_id] = viol; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 s0 = simd_df_sum((sid < 8u) ? tm[sid] : float2(0.0f, 0.0f));\n"
    "        float2 s1 = simd_df_sum((sid < 8u) ? tc[sid] : float2(0.0f, 0.0f));\n"
    "        float m0 = simd_max((sid < 8u) ? tr[sid] : 0.0f);\n"
    "        float m1 = simd_max((sid < 8u) ? tv[sid] : 0.0f);\n"
    "        if (sid == 0u) {\n"
    "            red[4ul * P.red_stride + tgid] = s0;\n"
    "            red[5ul * P.red_stride + tgid] = s1;\n"
    "            red[6ul * P.red_stride + tgid] = float2(m0, m1);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_socp_infeas_ctrl(device const float2 *red [[buffer(0)]],\n"
    "                                device LpIterState *sts [[buffer(1)]],\n"
    "                                device LpGlobalState *g [[buffer(2)]],\n"
    "                                constant SocpP &P [[buffer(3)]],\n"
    "                                uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u || sts[0].converged != 0u) return;\n"
    "    uint ntg_p = max(P.ntg_n, P.ntg_m);\n"
    "    float2 nrm = red_max_ch(red, 0u, 3u, P.red_stride, ntg_p, sid);\n"
    "    float2 mby = red_sum_ch(red, 0u, 4u, P.red_stride, ntg_p, sid);\n"
    "    float2 cu = red_sum_ch(red, 0u, 5u, P.red_stride, ntg_p, sid);\n"
    "    float2 vr = red_max_ch(red, 0u, 6u, P.red_stride, ntg_p, sid);\n"
    "    if (sid != 0u) return;\n"
    "    LpIterState st = sts[0];\n"
    "    bool fixed_it = (P.flags & 1u) != 0u;\n"
    "    float mf = mby.x + mby.y, cf = cu.x + cu.y;\n"
    "    if (nrm.y > 1.0e-8f && mf > 1.0e-5f && vr.x <= 1.0e-4f * mf) {\n"
    "        st.status = 2u; st.do_restart = 0u; if (!fixed_it) st.converged = 3u;\n"
    "        sts[0] = st;\n"
    "    } else if (nrm.x > 1.0e-8f && cf < -1.0e-5f && vr.y <= 1.0e-4f * (-cf)) {\n"
    "        st.status = 3u; st.do_restart = 0u; if (!fixed_it) st.converged = 4u;\n"
    "        sts[0] = st;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_socp_finish_rst(device const float2 *red [[buffer(0)]],\n"
    "                               device LpIterState *sts [[buffer(1)]],\n"
    "                               device IndArgs *ind [[buffer(2)]],\n"
    "                               device LpGlobalState *g [[buffer(3)]],\n"
    "                               constant SocpP &P [[buffer(4)]],\n"
    "                               uint sid [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    LpIterState st = sts[0];\n"
    "    if (st.do_restart != 0u) {\n"
    "        float2 dxr = red_sum_ch(red, 0u, 0u, P.red_stride, P.ntg_n, sid);\n"
    "        float2 dyr = red_sum_ch(red, 0u, 1u, P.red_stride, P.ntg_m, sid);\n"
    "        if (sid == 0u) {\n"
    "            float dx = sqrt(max(dxr.x + dxr.y, 0.0f));\n"
    "            float dy = sqrt(max(dyr.x + dyr.y, 0.0f));\n"
    "            if (dx > 1.0e-10f && dy > 1.0e-10f) {\n"
    "                float lw = 0.8f * log(st.omega) + 0.2f * log(dy / dx);\n"
    "                st.omega = clamp(exp(lw), 1.0e-4f, 1.0e4f);\n"
    "            }\n"
    "            st.avg_w = 0.0f; st.steps_since_rst = 0u;\n"
    "            st.restarts += 1u; st.do_restart = 0u;\n"
    "            sts[0] = st;\n"
    "        }\n"
    "    } else if (sid == 0u && st.converged == 1u && st.use_avg_win != 0u) {\n"
    "        st.avg_w = 0.0f; sts[0] = st;\n"
    "    }\n"
    "    if (sid == 0u && sts[0].converged != 0u) {\n"
    "        for (uint k = 0u; k < 6u; k++) ind[k] = IndArgs{0u, 1u, 1u};\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_socp_prep_final_s(device const float *b_vec [[buffer(0)]],\n"
    "                                 device const float *ax_buf [[buffer(1)]],\n"
    "                                 device float *s_in [[buffer(2)]],\n"
    "                                 device const LpIterState *sts [[buffer(3)]],\n"
    "                                 device LpGlobalState *g [[buffer(4)]],\n"
    "                                 constant SocpP &P [[buffer(5)]],\n"
    "                                 uint gid [[thread_position_in_grid]],\n"
    "                                 uint gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    device const float *ax = ax_buf + (ulong)sts[0].slot * P.m;\n"
    "    for (uint i = gid; i < P.m; i += gsz) {\n"
    "        float si = b_vec[i] - ax[i];\n"
    "        if (!isfinite(si)) {\n"
    "            atomic_fetch_or_explicit(&g->err, 1u, memory_order_relaxed);\n"
    "            return;\n"
    "        }\n"
    "        s_in[i] = si;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lp_socp_copy_out(device const float *x_buf [[buffer(0)]],\n"
    "                             device const float *s_buf [[buffer(1)]],\n"
    "                             device const float *y_buf [[buffer(2)]],\n"
    "                             device float *x_io [[buffer(3)]],\n"
    "                             device float *s_io [[buffer(4)]],\n"
    "                             device float *y_io [[buffer(5)]],\n"
    "                             device const LpIterState *sts [[buffer(6)]],\n"
    "                             device LpGlobalState *g [[buffer(7)]],\n"
    "                             constant SocpP &P [[buffer(8)]],\n"
    "                             uint gid [[thread_position_in_grid]],\n"
    "                             uint gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&g->err, memory_order_relaxed) != 0u) return;\n"
    "    uint sl = sts[0].slot;\n"
    "    device const float *xs = x_buf + (ulong)sl * P.n;\n"
    "    device const float *ys = y_buf + (ulong)sl * P.m;\n"
    "    for (uint j = gid; j < P.n; j += gsz) x_io[j] = xs[j];\n"
    "    if (P.has_s != 0u) { for (uint i = gid; i < P.m; i += gsz) s_io[i] = s_buf[i]; }\n"
    "    if (P.has_y != 0u) { for (uint i = gid; i < P.m; i += gsz) y_io[i] = ys[i]; }\n"
    "}\n"
    "\n"
    "// ---------------- Optional 16-Byte GPU Summary Writer ----------------\n"
    "struct SumP { uint op, n, n_batch, pad0; };\n"
    "\n"
    "kernel void lp_write_summary(device const LpGlobalState *g [[buffer(0)]],\n"
    "                             device const LpIterState *sts [[buffer(1)]],\n"
    "                             device float *sum_out [[buffer(2)]],\n"
    "                             constant SumP &P [[buffer(3)]],\n"
    "                             uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    uint err = atomic_load_explicit(&g->err, memory_order_relaxed);\n"
    "    float ec = ((err & 1u) != 0u) ? 1.0f : (((err & 2u) != 0u) ? 2.0f : 0.0f);\n"
    "    if (err != 0u) {\n"
    "        sum_out[0] = 0.0f; sum_out[1] = 0.0f; sum_out[2] = 0.0f; sum_out[3] = ec;\n"
    "        return;\n"
    "    }\n"
    "    if (P.op == 0u) {\n"
    "        float rmin = as_type<float>(atomic_load_explicit(&g->min_bits[1], memory_order_relaxed));\n"
    "        float rmax = as_type<float>(atomic_load_explicit(&g->max_bits[1], memory_order_relaxed));\n"
    "        float cmin = as_type<float>(atomic_load_explicit(&g->min_bits[2], memory_order_relaxed));\n"
    "        float cmax = as_type<float>(atomic_load_explicit(&g->max_bits[2], memory_order_relaxed));\n"
    "        float rr = (rmax > 0.0f && rmin > 0.0f && rmin < 0.5f * FLT_MAX) ? (rmax / rmin) : 1.0f;\n"
    "        float cr = (cmax > 0.0f && cmin > 0.0f && cmin < 0.5f * FLT_MAX) ? (cmax / cmin) : 1.0f;\n"
    "        float drmax = as_type<float>(atomic_load_explicit(&g->sum_bits[0], memory_order_relaxed));\n"
    "        sum_out[0] = rr; sum_out[1] = cr; sum_out[2] = drmax; sum_out[3] = 0.0f;\n"
    "    } else if (P.op == 3u) {\n"
    "        float mx = as_type<float>(atomic_load_explicit(&g->max_bits[0], memory_order_relaxed));\n"
    "        float s0 = as_type<float>(atomic_load_explicit(&g->scale_bits[0], memory_order_relaxed));\n"
    "        float q0 = as_type<float>(atomic_load_explicit(&g->sum_bits[0], memory_order_relaxed));\n"
    "        float s1 = as_type<float>(atomic_load_explicit(&g->scale_bits[1], memory_order_relaxed));\n"
    "        float q1 = as_type<float>(atomic_load_explicit(&g->sum_bits[1], memory_order_relaxed));\n"
    "        float l2 = (q0 > 0.0f) ? (s0 * sqrt(q0)) : 0.0f;\n"
    "        float l2d = (q1 > 0.0f) ? (s1 * sqrt(q1)) : 0.0f;\n"
    "        if (!isfinite(mx) || !isfinite(l2) || !isfinite(l2d)) ec = 1.0f;\n"
    "        sum_out[0] = mx; sum_out[1] = l2; sum_out[2] = l2d; sum_out[3] = ec;\n"
    "    } else {\n"
    "        float rp = 0.0f, rd = 0.0f;\n"
    "        uint conv = 0u;\n"
    "        for (uint b = 0u; b < P.n_batch; b++) {\n"
    "            rp = max(rp, sts[b].rel_p);\n"
    "            rd = max(rd, sts[b].rel_d);\n"
    "            if (sts[b].status == 0u) conv += 1u;\n"
    "        }\n"
    "        if (!isfinite(rp) || !isfinite(rd)) ec = 1.0f;\n"
    "        sum_out[0] = rp; sum_out[1] = rd; sum_out[2] = (float)conv; sum_out[3] = ec;\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Host helpers, overlap/range checks, and cache-line math
// ---------------------------------------------------------------------------

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_lp_mode m)
{
    return m >= BM_LP_AUTO && m <= BM_LP_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range4(id<MTLBuffer> buf, size_t off, size_t bytes)
{
    if (buf == nil || (off & 3u) != 0u) return 0;
    if (off > buf.length || bytes > buf.length - off) return 0;
    return 1;
}

typedef struct mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} mtl_range;

static inline int mtl_ranges_overlap(mtl_range a, mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const mtl_range *outs, size_t n_outs,
                              const mtl_range *ins, size_t n_ins)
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

static inline bm_status check_pso_tg(id<MTLComputePipelineState> pso,
                                     NSUInteger want)
{
    if (pso == nil || pso.maxTotalThreadsPerThreadgroup < want) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static inline bm_status err_to_status(uint32_t e)
{
    if ((e & 1u) != 0u) return BM_ERR_NONFINITE;
    if ((e & 2u) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline bm_status merge_status(bm_status a, bm_status b)
{
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    if (a != BM_OK) return a;
    return b;
}

static inline float state_f32(uint32_t bits)
{
    float v = 0.0f;
    memcpy(&v, &bits, sizeof v);
    return v;
}

static inline uint64_t f32_bits(float v)
{
    uint32_t b = 0u;
    memcpy(&b, &v, sizeof b);
    return b;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a == 0ull ? 1ull : a;
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) return 1ull;
    uint64_t g = gcd_u64(a, b);
    uint64_t q = a / g;
    if (b > UINT64_MAX / q) return UINT64_MAX;
    return q * b;
}

static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    uint64_t r = stride_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
}

static uint64_t mix_key(uint64_t h, uint64_t v)
{
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

static uint64_t finish_key(uint64_t h)
{
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    return h == 0ull ? 1ull : h;
}

static inline uint32_t calc_red_ntg(uint32_t len, uint32_t cap)
{
    if (len == 0u) return 1u;
    uint32_t n = (len + 255u) / 256u;
    if (n > cap) n = cap;
    return n < 1u ? 1u : n;
}

// ---------------------------------------------------------------------------
// Per-device pipeline cache (ARC-safe cleanup on every error/race path)
// ---------------------------------------------------------------------------

typedef struct lp_gpu_cache {
    __unsafe_unretained id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> init_global;
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> zero_f32;
    id<MTLComputePipelineState> val_csr_rows;
    id<MTLComputePipelineState> val_csr_nnz;
    id<MTLComputePipelineState> val_f32;
    id<MTLComputePipelineState> val_bounds;
    id<MTLComputePipelineState> equil_init;
    id<MTLComputePipelineState> equil_sweep;
    id<MTLComputePipelineState> equil_update_diag;
    id<MTLComputePipelineState> equil_scale_final;
    id<MTLComputePipelineState> equil_stats;
    id<MTLComputePipelineState> cone_val_general;
    id<MTLComputePipelineState> cone_arm_large;
    id<MTLComputePipelineState> cone_project_small;
    id<MTLComputePipelineState> cone_uniform8;
    id<MTLComputePipelineState> cone_project_large;
    id<MTLComputePipelineState> cone_scan_max;
    id<MTLComputePipelineState> cone_set_scale;
    id<MTLComputePipelineState> cone_scan_l2;
    id<MTLComputePipelineState> pow_init_v;
    id<MTLComputePipelineState> pow_norm_apply;
    id<MTLComputePipelineState> pow_spmv;
    id<MTLComputePipelineState> csr_aty_scatter;
    id<MTLComputePipelineState> pow_red_sq;
    id<MTLComputePipelineState> pdlp_init_n;
    id<MTLComputePipelineState> pdlp_init_m;
    id<MTLComputePipelineState> pdlp_init_ctrl;
    id<MTLComputePipelineState> pdlp_aty_csr;
    id<MTLComputePipelineState> pdlp_primal;
    id<MTLComputePipelineState> pdlp_dual;
    id<MTLComputePipelineState> pdlp_step_ctrl;
    id<MTLComputePipelineState> pdlp_kkt_m;
    id<MTLComputePipelineState> pdlp_kkt_aty_avg_csr;
    id<MTLComputePipelineState> pdlp_kkt_n;
    id<MTLComputePipelineState> pdlp_kkt_ctrl;
    id<MTLComputePipelineState> pdlp_apply_rst_n;
    id<MTLComputePipelineState> pdlp_apply_rst_m;
    id<MTLComputePipelineState> pdlp_finish_rst;
    id<MTLComputePipelineState> pdlp_infeas_prep;
    id<MTLComputePipelineState> pdlp_infeas_eval;
    id<MTLComputePipelineState> pdlp_infeas_ctrl;
    id<MTLComputePipelineState> pdlp_copy_out;
    id<MTLComputePipelineState> qp_build_diag;
    id<MTLComputePipelineState> qp_diag_aa_csr;
    id<MTLComputePipelineState> qp_init_n;
    id<MTLComputePipelineState> qp_init_m;
    id<MTLComputePipelineState> qp_init_ctrl;
    id<MTLComputePipelineState> qp_sync_ind;
    id<MTLComputePipelineState> qp_rhs_m;
    id<MTLComputePipelineState> qp_aty_csr;
    id<MTLComputePipelineState> qp_cg_init;
    id<MTLComputePipelineState> qp_cg_init_ctrl;
    id<MTLComputePipelineState> qp_cg_ap;
    id<MTLComputePipelineState> qp_cg_mv_dot;
    id<MTLComputePipelineState> qp_cg_xr;
    id<MTLComputePipelineState> qp_cg_beta_p;
    id<MTLComputePipelineState> qp_admm_x;
    id<MTLComputePipelineState> qp_admm_zy;
    id<MTLComputePipelineState> qp_kkt_m;
    id<MTLComputePipelineState> qp_kkt_n;
    id<MTLComputePipelineState> qp_kkt_ctrl;
    id<MTLComputePipelineState> qp_copy_out;
    id<MTLComputePipelineState> socp_init_n;
    id<MTLComputePipelineState> socp_init_m;
    id<MTLComputePipelineState> socp_init_ctrl;
    id<MTLComputePipelineState> socp_primal;
    id<MTLComputePipelineState> socp_dual_ax;
    id<MTLComputePipelineState> socp_proj_small;
    id<MTLComputePipelineState> socp_proj_large;
    id<MTLComputePipelineState> socp_dual_red;
    id<MTLComputePipelineState> socp_step_ctrl;
    id<MTLComputePipelineState> socp_kkt_prep;
    id<MTLComputePipelineState> socp_kkt_m;
    id<MTLComputePipelineState> socp_kkt_n;
    id<MTLComputePipelineState> socp_kkt_ctrl;
    id<MTLComputePipelineState> socp_apply_rst_n;
    id<MTLComputePipelineState> socp_apply_rst_m;
    id<MTLComputePipelineState> socp_infeas_prep;
    id<MTLComputePipelineState> socp_infeas_eval1;
    id<MTLComputePipelineState> socp_infeas_eval2;
    id<MTLComputePipelineState> socp_infeas_ctrl;
    id<MTLComputePipelineState> socp_finish_rst;
    id<MTLComputePipelineState> socp_prep_final_s;
    id<MTLComputePipelineState> socp_copy_out;
    id<MTLComputePipelineState> write_summary;
} lp_gpu_cache;

static pthread_mutex_t g_lp_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static lp_gpu_cache *g_lp_caches[8];
static size_t g_lp_cache_count = 0u;

static void free_lp_cache(lp_gpu_cache *c)
{
    if (c == NULL) return;
    c->lib = nil;
    c->ro_dummy = nil;
    c->init_global = nil;
    c->zero_u32 = nil;
    c->zero_f32 = nil;
    c->val_csr_rows = nil;
    c->val_csr_nnz = nil;
    c->val_f32 = nil;
    c->val_bounds = nil;
    c->equil_init = nil;
    c->equil_sweep = nil;
    c->equil_update_diag = nil;
    c->equil_scale_final = nil;
    c->equil_stats = nil;
    c->cone_val_general = nil;
    c->cone_arm_large = nil;
    c->cone_project_small = nil;
    c->cone_uniform8 = nil;
    c->cone_project_large = nil;
    c->cone_scan_max = nil;
    c->cone_set_scale = nil;
    c->cone_scan_l2 = nil;
    c->pow_init_v = nil;
    c->pow_norm_apply = nil;
    c->pow_spmv = nil;
    c->csr_aty_scatter = nil;
    c->pow_red_sq = nil;
    c->pdlp_init_n = nil;
    c->pdlp_init_m = nil;
    c->pdlp_init_ctrl = nil;
    c->pdlp_aty_csr = nil;
    c->pdlp_primal = nil;
    c->pdlp_dual = nil;
    c->pdlp_step_ctrl = nil;
    c->pdlp_kkt_m = nil;
    c->pdlp_kkt_aty_avg_csr = nil;
    c->pdlp_kkt_n = nil;
    c->pdlp_kkt_ctrl = nil;
    c->pdlp_apply_rst_n = nil;
    c->pdlp_apply_rst_m = nil;
    c->pdlp_finish_rst = nil;
    c->pdlp_infeas_prep = nil;
    c->pdlp_infeas_eval = nil;
    c->pdlp_infeas_ctrl = nil;
    c->pdlp_copy_out = nil;
    c->qp_build_diag = nil;
    c->qp_diag_aa_csr = nil;
    c->qp_init_n = nil;
    c->qp_init_m = nil;
    c->qp_init_ctrl = nil;
    c->qp_sync_ind = nil;
    c->qp_rhs_m = nil;
    c->qp_aty_csr = nil;
    c->qp_cg_init = nil;
    c->qp_cg_init_ctrl = nil;
    c->qp_cg_ap = nil;
    c->qp_cg_mv_dot = nil;
    c->qp_cg_xr = nil;
    c->qp_cg_beta_p = nil;
    c->qp_admm_x = nil;
    c->qp_admm_zy = nil;
    c->qp_kkt_m = nil;
    c->qp_kkt_n = nil;
    c->qp_kkt_ctrl = nil;
    c->qp_copy_out = nil;
    c->socp_init_n = nil;
    c->socp_init_m = nil;
    c->socp_init_ctrl = nil;
    c->socp_primal = nil;
    c->socp_dual_ax = nil;
    c->socp_proj_small = nil;
    c->socp_proj_large = nil;
    c->socp_dual_red = nil;
    c->socp_step_ctrl = nil;
    c->socp_kkt_prep = nil;
    c->socp_kkt_m = nil;
    c->socp_kkt_n = nil;
    c->socp_kkt_ctrl = nil;
    c->socp_apply_rst_n = nil;
    c->socp_apply_rst_m = nil;
    c->socp_infeas_prep = nil;
    c->socp_infeas_eval1 = nil;
    c->socp_infeas_eval2 = nil;
    c->socp_infeas_ctrl = nil;
    c->socp_finish_rst = nil;
    c->socp_prep_final_s = nil;
    c->socp_copy_out = nil;
    c->write_summary = nil;
    free(c);
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg && msz > 0u) {
            snprintf(msg, msz, "missing Metal function %s", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg && msz > 0u) {
        snprintf(msg, msz, "pipeline %s failed: %s", name.UTF8String,
                 err ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static lp_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                        size_t msz)
{
    pthread_mutex_lock(&g_lp_cache_lock);
    for (size_t i = 0u; i < g_lp_cache_count; i++) {
        if (g_lp_caches[i] != NULL && g_lp_caches[i]->dev == dev) {
            lp_gpu_cache *hit = g_lp_caches[i];
            pthread_mutex_unlock(&g_lp_cache_lock);
            return hit;
        }
    }
    pthread_mutex_unlock(&g_lp_cache_lock);

    NSString *src = [NSString stringWithFormat:@"%s%s%s", k_lp_msl_part1,
                                               k_lp_msl_part2, k_lp_msl_part3];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        if (msg && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        return NULL;
    }

    lp_gpu_cache *c = (lp_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msz, "out of memory for lp GPU cache");
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;
    c->ro_dummy = [dev newBufferWithLength:64u
                                   options:MTLResourceStorageModeShared];
    if (c->ro_dummy == nil) {
        free_lp_cache(c);
        set_msg(msg, msz, "failed to allocate lp dummy buffer");
        return NULL;
    }
    memset(c->ro_dummy.contents, 0, 64u);

#define MAKE_P(field, fn)                                                      \
    do {                                                                       \
        c->field = make_pso(dev, lib, @fn, msg, msz);                          \
        if (c->field == nil) {                                                 \
            free_lp_cache(c);                                                  \
            return NULL;                                                       \
        }                                                                      \
    } while (0)

    MAKE_P(init_global, "lp_init_global");
    MAKE_P(zero_u32, "lp_zero_u32");
    MAKE_P(zero_f32, "lp_zero_f32");
    MAKE_P(val_csr_rows, "lp_val_csr_rows");
    MAKE_P(val_csr_nnz, "lp_val_csr_nnz");
    MAKE_P(val_f32, "lp_val_f32");
    MAKE_P(val_bounds, "lp_val_bounds");
    MAKE_P(equil_init, "lp_equil_init");
    MAKE_P(equil_sweep, "lp_equil_sweep");
    MAKE_P(equil_update_diag, "lp_equil_update_diag");
    MAKE_P(equil_scale_final, "lp_equil_scale_final");
    MAKE_P(equil_stats, "lp_equil_stats");
    MAKE_P(cone_val_general, "lp_cone_val_general");
    MAKE_P(cone_arm_large, "lp_cone_arm_large");
    MAKE_P(cone_project_small, "lp_cone_project_small");
    MAKE_P(cone_uniform8, "lp_cone_uniform8");
    MAKE_P(cone_project_large, "lp_cone_project_large");
    MAKE_P(cone_scan_max, "lp_cone_scan_max");
    MAKE_P(cone_set_scale, "lp_cone_set_scale");
    MAKE_P(cone_scan_l2, "lp_cone_scan_l2");
    MAKE_P(pow_init_v, "lp_pow_init_v");
    MAKE_P(pow_norm_apply, "lp_pow_norm_apply");
    MAKE_P(pow_spmv, "lp_pow_spmv");
    MAKE_P(csr_aty_scatter, "lp_csr_aty_scatter");
    MAKE_P(pow_red_sq, "lp_pow_red_sq");
    MAKE_P(pdlp_init_n, "lp_pdlp_init_n");
    MAKE_P(pdlp_init_m, "lp_pdlp_init_m");
    MAKE_P(pdlp_init_ctrl, "lp_pdlp_init_ctrl");
    MAKE_P(pdlp_aty_csr, "lp_pdlp_aty_csr");
    MAKE_P(pdlp_primal, "lp_pdlp_primal");
    MAKE_P(pdlp_dual, "lp_pdlp_dual");
    MAKE_P(pdlp_step_ctrl, "lp_pdlp_step_ctrl");
    MAKE_P(pdlp_kkt_m, "lp_pdlp_kkt_m");
    MAKE_P(pdlp_kkt_aty_avg_csr, "lp_pdlp_kkt_aty_avg_csr");
    MAKE_P(pdlp_kkt_n, "lp_pdlp_kkt_n");
    MAKE_P(pdlp_kkt_ctrl, "lp_pdlp_kkt_ctrl");
    MAKE_P(pdlp_apply_rst_n, "lp_pdlp_apply_rst_n");
    MAKE_P(pdlp_apply_rst_m, "lp_pdlp_apply_rst_m");
    MAKE_P(pdlp_finish_rst, "lp_pdlp_finish_rst");
    MAKE_P(pdlp_infeas_prep, "lp_pdlp_infeas_prep");
    MAKE_P(pdlp_infeas_eval, "lp_pdlp_infeas_eval");
    MAKE_P(pdlp_infeas_ctrl, "lp_pdlp_infeas_ctrl");
    MAKE_P(pdlp_copy_out, "lp_pdlp_copy_out");
    MAKE_P(qp_build_diag, "lp_qp_build_diag");
    MAKE_P(qp_diag_aa_csr, "lp_qp_diag_aa_csr");
    MAKE_P(qp_init_n, "lp_qp_init_n");
    MAKE_P(qp_init_m, "lp_qp_init_m");
    MAKE_P(qp_init_ctrl, "lp_qp_init_ctrl");
    MAKE_P(qp_sync_ind, "lp_qp_sync_ind");
    MAKE_P(qp_rhs_m, "lp_qp_rhs_m");
    MAKE_P(qp_aty_csr, "lp_qp_aty_csr");
    MAKE_P(qp_cg_init, "lp_qp_cg_init");
    MAKE_P(qp_cg_init_ctrl, "lp_qp_cg_init_ctrl");
    MAKE_P(qp_cg_ap, "lp_qp_cg_ap");
    MAKE_P(qp_cg_mv_dot, "lp_qp_cg_mv_dot");
    MAKE_P(qp_cg_xr, "lp_qp_cg_xr");
    MAKE_P(qp_cg_beta_p, "lp_qp_cg_beta_p");
    MAKE_P(qp_admm_x, "lp_qp_admm_x");
    MAKE_P(qp_admm_zy, "lp_qp_admm_zy");
    MAKE_P(qp_kkt_m, "lp_qp_kkt_m");
    MAKE_P(qp_kkt_n, "lp_qp_kkt_n");
    MAKE_P(qp_kkt_ctrl, "lp_qp_kkt_ctrl");
    MAKE_P(qp_copy_out, "lp_qp_copy_out");
    MAKE_P(socp_init_n, "lp_socp_init_n");
    MAKE_P(socp_init_m, "lp_socp_init_m");
    MAKE_P(socp_init_ctrl, "lp_socp_init_ctrl");
    MAKE_P(socp_primal, "lp_socp_primal");
    MAKE_P(socp_dual_ax, "lp_socp_dual_ax");
    MAKE_P(socp_proj_small, "lp_socp_proj_small");
    MAKE_P(socp_proj_large, "lp_socp_proj_large");
    MAKE_P(socp_dual_red, "lp_socp_dual_red");
    MAKE_P(socp_step_ctrl, "lp_socp_step_ctrl");
    MAKE_P(socp_kkt_prep, "lp_socp_kkt_prep");
    MAKE_P(socp_kkt_m, "lp_socp_kkt_m");
    MAKE_P(socp_kkt_n, "lp_socp_kkt_n");
    MAKE_P(socp_kkt_ctrl, "lp_socp_kkt_ctrl");
    MAKE_P(socp_apply_rst_n, "lp_socp_apply_rst_n");
    MAKE_P(socp_apply_rst_m, "lp_socp_apply_rst_m");
    MAKE_P(socp_infeas_prep, "lp_socp_infeas_prep");
    MAKE_P(socp_infeas_eval1, "lp_socp_infeas_eval1");
    MAKE_P(socp_infeas_eval2, "lp_socp_infeas_eval2");
    MAKE_P(socp_infeas_ctrl, "lp_socp_infeas_ctrl");
    MAKE_P(socp_finish_rst, "lp_socp_finish_rst");
    MAKE_P(socp_prep_final_s, "lp_socp_prep_final_s");
    MAKE_P(socp_copy_out, "lp_socp_copy_out");
    MAKE_P(write_summary, "lp_write_summary");
#undef MAKE_P

    pthread_mutex_lock(&g_lp_cache_lock);
    for (size_t i = 0u; i < g_lp_cache_count; i++) {
        if (g_lp_caches[i] != NULL && g_lp_caches[i]->dev == dev) {
            lp_gpu_cache *hit = g_lp_caches[i];
            pthread_mutex_unlock(&g_lp_cache_lock);
            free_lp_cache(c);
            return hit;
        }
    }
    if (g_lp_cache_count < 8u) g_lp_caches[g_lp_cache_count++] = c;
    pthread_mutex_unlock(&g_lp_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Per-slot MTLSharedEvent-gated scratch pool (zero addCompletedHandler)
// ---------------------------------------------------------------------------

enum {
    LP_SC_X = 0,       // equil r_norm / pdlp x[2] / qp x..wcg[6] / socp x[2]
    LP_SC_Y = 1,       // equil c_bits / pdlp y[2] / qp z,y,ax,ap[4] / socp y[2]
    LP_SC_AX = 2,      // pdlp ax[2] / socp ax[2]
    LP_SC_AVG = 3,     // pdlp/socp avg+rst / qp diag_p+diag_aa
    LP_SC_TMP = 4,     // pdlp/qp/socp tmp vectors (aty_cur, aty_avg, v_dual, s_cur, s_avg)
    LP_SC_RED = 5,     // 2-stage 48-bit float2 reduction partials
    LP_SC_IND = 6,     // MTLDispatchThreadgroupsIndirectArguments slots
    LP_SC_LARGE = 7,   // large cone IDs list (dim > 128)
    LP_SC_DUMMY_W = 8, // dummy writable buffer
    LP_SC_PRIV_CNT = 9
};

@interface BmLpScratch : NSObject {
@public
    id<MTLBuffer> _priv[LP_SC_PRIV_CNT];
    id<MTLBuffer> _gstate; // shared 64B LpGlobalState
    id<MTLBuffer> _istates;// shared n_batch * 128B LpIterState
    id<MTLBuffer> _het_c;  // shared n * 4B for hetero equil c_bits
    id<MTLBuffer> _het_r;  // shared m * 4B for hetero equil r_norm
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmLpScratch
@end

static int ensure_priv(BmLpScratch *sc, id<MTLDevice> dev, int idx,
                       size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (sc->_priv[idx] != nil && sc->_priv[idx].length >= bytes) return 1;
    sc->_priv[idx] = nil;
    sc->_priv[idx] = [dev newBufferWithLength:bytes
                                      options:MTLResourceStorageModePrivate];
    return sc->_priv[idx] != nil;
}

static int ensure_shared(id<MTLBuffer> __strong *slot, id<MTLDevice> dev,
                         size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (*slot != nil && (*slot).length >= bytes) return 1;
    *slot = nil;
    *slot = [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
    return *slot != nil;
}

@interface BmLpScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmLpScratch *> *_slots;
}
- (BmLpScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmLpScratch *)sc;
@end

@implementation BmLpScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] initWithCapacity:8u];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmLpScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmLpScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmLpScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmLpScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmLpScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle & Adaptive Hetero State
// ---------------------------------------------------------------------------

typedef struct lp_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double wall_ns[3];
} lp_hetero_state;

struct bm_gpu_lp {
    bm_lp_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    lp_gpu_cache *cache;
    BmLpScratch *sync_scratch;
    BmLpScratchPool *encode_pool;
    float user_split_frac;
    lp_hetero_state hetero[LP_OP_COUNT];
    // Cached host scratch for BM_LP_HETERO equilibrate (zero hot malloc/free).
    float *het_c_cpu;
    float *het_r_cpu;
    uint32_t het_cap_n;
    uint32_t het_cap_m;
    pthread_mutex_t lock;
};

static pthread_mutex_t g_lp_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static lp_gpu_cache *lazy_cache_build(bm_gpu_lp *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    lp_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_lp_build_lock);
    if (c->cache == NULL) {
        lp_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    lp_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_lp_build_lock);
    return out;
}

static lp_gpu_cache *lazy_cache_get(const bm_gpu_lp *ctx_in)
{
    return lazy_cache_build((bm_gpu_lp *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_lp *ctx, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + LP_SPIN_TIMEOUT_NS;
    while (ctx->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_lp *ctx, id<MTLCommandBuffer> cb,
                                        int force_ts, double *gpu_ns_out,
                                        uint64_t *t_done_out)
{
    const int want_ts = (force_ts != 0 || gpu_ns_out != NULL);
    const uint64_t sig = want_ts ? 0ull : ++ctx->signal;
    if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
    [cb commit];
    bm_status st = BM_OK;
    if (sig != 0ull) {
        st = wait_event_spin(ctx, sig);
        if (t_done_out != NULL) *t_done_out = bm_cpu_now_ns();
        if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
            st = BM_ERR_GPU;
        }
    } else {
        [cb waitUntilCompleted];
        if (t_done_out != NULL) *t_done_out = bm_cpu_now_ns();
        if (cb.status != MTLCommandBufferStatusCompleted) {
            st = BM_ERR_GPU;
        } else if (gpu_ns_out != NULL) {
            CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
            *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
    }
    return st;
}

// ---------------------------------------------------------------------------
// Low-level Encoder Dispatch Helpers
// ---------------------------------------------------------------------------

static void disp_1d(id<MTLComputeCommandEncoder> enc,
                    id<MTLComputePipelineState> pso, uint32_t count,
                    NSUInteger tg_w)
{
    if (count == 0u) return;
    uint32_t ntg = (count + (uint32_t)tg_w - 1u) / (uint32_t)tg_w;
    if (ntg > 65535u) ntg = 65535u;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_w, 1u, 1u)];
}

static void disp_1d_ntg(id<MTLComputeCommandEncoder> enc,
                        id<MTLComputePipelineState> pso, uint32_t ntg,
                        NSUInteger tg_w)
{
    if (ntg == 0u) return;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_w, 1u, 1u)];
}

static void disp_2d_ntg(id<MTLComputeCommandEncoder> enc,
                        id<MTLComputePipelineState> pso, uint32_t ntg_x,
                        uint32_t ntg_y, NSUInteger tg_w)
{
    if (ntg_x == 0u || ntg_y == 0u) return;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(ntg_x, ntg_y, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_w, 1u, 1u)];
}

static void disp_ind(id<MTLComputeCommandEncoder> enc,
                     id<MTLComputePipelineState> pso, id<MTLBuffer> ind_buf,
                     uint32_t slot, NSUInteger tg_w)
{
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf
                           indirectBufferOffset:(size_t)slot * 12u
                          threadsPerThreadgroup:MTLSizeMake(tg_w, 1u, 1u)];
}

static void enc_init_global(id<MTLComputeCommandEncoder> enc, lp_gpu_cache *c,
                            id<MTLBuffer> g_buf)
{
    [enc setComputePipelineState:c->init_global];
    [enc setBuffer:g_buf offset:0u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static void enc_zero_f32(id<MTLComputeCommandEncoder> enc, lp_gpu_cache *c,
                         id<MTLBuffer> buf, size_t off, uint32_t n)
{
    if (n == 0u) return;
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBytes:&n length:sizeof n atIndex:1u];
    disp_1d(enc, c->zero_f32, n, 256u);
}

static void enc_val_csr(id<MTLComputeCommandEncoder> enc, lp_gpu_cache *c,
                        id<MTLBuffer> rp, size_t rp_off, id<MTLBuffer> ci,
                        size_t ci_off, id<MTLBuffer> val, size_t val_off,
                        uint32_t m, uint32_t n, uint32_t nnz,
                        id<MTLBuffer> g_buf)
{
    p_csr_val P = {m, n, nnz, 0u};
    [enc setBuffer:rp offset:rp_off atIndex:0u];
    [enc setBuffer:g_buf offset:0u atIndex:1u];
    [enc setBytes:&P length:sizeof P atIndex:2u];
    disp_1d(enc, c->val_csr_rows, m > 0u ? m : 1u, 256u);
    if (nnz > 0u) {
        [enc setBuffer:ci offset:ci_off atIndex:0u];
        [enc setBuffer:val offset:val_off atIndex:1u];
        [enc setBuffer:g_buf offset:0u atIndex:2u];
        [enc setBytes:&P length:sizeof P atIndex:3u];
        disp_1d(enc, c->val_csr_nnz, nnz, 256u);
    }
}

static void enc_val_f32(id<MTLComputeCommandEncoder> enc, lp_gpu_cache *c,
                        id<MTLBuffer> buf, size_t off, uint32_t n,
                        id<MTLBuffer> g_buf)
{
    if (buf == nil || n == 0u) return;
    p_f32_val P = {n, 0u, 0u, 0u};
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBuffer:g_buf offset:0u atIndex:1u];
    [enc setBytes:&P length:sizeof P atIndex:2u];
    disp_1d(enc, c->val_f32, n, 256u);
}

static void enc_val_bounds(id<MTLComputeCommandEncoder> enc, lp_gpu_cache *c,
                           id<MTLBuffer> lo, size_t lo_off, id<MTLBuffer> hi,
                           size_t hi_off, uint32_t n, id<MTLBuffer> g_buf)
{
    if ((lo == nil && hi == nil) || n == 0u) return;
    p_bnd_val P = {n, lo != nil ? 1u : 0u, hi != nil ? 1u : 0u, 0u};
    [enc setBuffer:(lo ? lo : c->ro_dummy) offset:(lo ? lo_off : 0u) atIndex:0u];
    [enc setBuffer:(hi ? hi : c->ro_dummy) offset:(hi ? hi_off : 0u) atIndex:1u];
    [enc setBuffer:g_buf offset:0u atIndex:2u];
    [enc setBytes:&P length:sizeof P atIndex:3u];
    disp_1d(enc, c->val_bounds, n, 256u);
}

static void enc_power_iter(id<MTLComputeCommandEncoder> enc, lp_gpu_cache *c,
                           id<MTLBuffer> a_rp, size_t a_rp_off,
                           id<MTLBuffer> a_ci, size_t a_ci_off,
                           id<MTLBuffer> a_v, size_t a_v_off,
                           id<MTLBuffer> at_rp, size_t at_rp_off,
                           id<MTLBuffer> at_ci, size_t at_ci_off,
                           id<MTLBuffer> at_v, size_t at_v_off, uint32_t m,
                           uint32_t n, uint32_t nnz, id<MTLBuffer> v_buf,
                           id<MTLBuffer> u_buf, id<MTLBuffer> red_buf,
                           id<MTLBuffer> g_buf)
{
    if (nnz == 0u) return;
    const uint32_t ntg_n = calc_red_ntg(n, LP_RED_MAX_TG_SINGLE);
    const uint32_t ntg_m = calc_red_ntg(m, LP_RED_MAX_TG_SINGLE);
    p_pow P = {m, n, nnz, at_rp != nil ? 1u : 0u, ntg_n, 0u, 0u, 0u};

    [enc setBuffer:v_buf offset:0u atIndex:0u];
    [enc setBuffer:red_buf offset:0u atIndex:1u];
    [enc setBuffer:g_buf offset:0u atIndex:2u];
    [enc setBytes:&P length:sizeof P atIndex:3u];
    disp_1d_ntg(enc, c->pow_init_v, ntg_n, 256u);

    uint32_t store0 = 0u, store1 = 1u;
    [enc setBuffer:v_buf offset:0u atIndex:0u];
    [enc setBuffer:red_buf offset:0u atIndex:1u];
    [enc setBuffer:g_buf offset:0u atIndex:2u];
    [enc setBytes:&n length:sizeof n atIndex:3u];
    [enc setBytes:&ntg_n length:sizeof ntg_n atIndex:4u];
    [enc setBytes:&store0 length:sizeof store0 atIndex:5u];
    disp_1d_ntg(enc, c->pow_norm_apply, ntg_n, 256u);

    for (uint32_t k = 0u; k < 8u; k++) {
        // u = A * v
        [enc setBuffer:a_rp offset:a_rp_off atIndex:0u];
        [enc setBuffer:a_ci offset:a_ci_off atIndex:1u];
        [enc setBuffer:a_v offset:a_v_off atIndex:2u];
        [enc setBuffer:v_buf offset:0u atIndex:3u];
        [enc setBuffer:u_buf offset:0u atIndex:4u];
        [enc setBuffer:red_buf offset:0u atIndex:5u];
        [enc setBuffer:g_buf offset:0u atIndex:6u];
        [enc setBytes:&m length:sizeof m atIndex:7u];
        disp_1d_ntg(enc, c->pow_spmv, ntg_m, 256u);

        [enc setBuffer:u_buf offset:0u atIndex:0u];
        [enc setBuffer:red_buf offset:0u atIndex:1u];
        [enc setBuffer:g_buf offset:0u atIndex:2u];
        [enc setBytes:&m length:sizeof m atIndex:3u];
        [enc setBytes:&ntg_m length:sizeof ntg_m atIndex:4u];
        [enc setBytes:&store0 length:sizeof store0 atIndex:5u];
        disp_1d_ntg(enc, c->pow_norm_apply, ntg_m, 256u);

        // v = A^T * u
        if (at_rp != nil) {
            [enc setBuffer:at_rp offset:at_rp_off atIndex:0u];
            [enc setBuffer:at_ci offset:at_ci_off atIndex:1u];
            [enc setBuffer:at_v offset:at_v_off atIndex:2u];
            [enc setBuffer:u_buf offset:0u atIndex:3u];
            [enc setBuffer:v_buf offset:0u atIndex:4u];
            [enc setBuffer:red_buf offset:0u atIndex:5u];
            [enc setBuffer:g_buf offset:0u atIndex:6u];
            [enc setBytes:&n length:sizeof n atIndex:7u];
            disp_1d_ntg(enc, c->pow_spmv, ntg_n, 256u);
        } else {
            enc_zero_f32(enc, c, v_buf, 0u, n);
            [enc setBuffer:a_rp offset:a_rp_off atIndex:0u];
            [enc setBuffer:a_ci offset:a_ci_off atIndex:1u];
            [enc setBuffer:a_v offset:a_v_off atIndex:2u];
            [enc setBuffer:u_buf offset:0u atIndex:3u];
            [enc setBuffer:v_buf offset:0u atIndex:4u];
            [enc setBuffer:g_buf offset:0u atIndex:5u];
            [enc setBytes:&m length:sizeof m atIndex:6u];
            [enc setBytes:&n length:sizeof n atIndex:7u];
            disp_2d_ntg(enc, c->csr_aty_scatter, ntg_m, 1u, 256u);

            [enc setBuffer:v_buf offset:0u atIndex:0u];
            [enc setBuffer:red_buf offset:0u atIndex:1u];
            [enc setBuffer:g_buf offset:0u atIndex:2u];
            [enc setBytes:&n length:sizeof n atIndex:3u];
            disp_1d_ntg(enc, c->pow_red_sq, ntg_n, 256u);
        }

        uint32_t st_sp = (k == 7u) ? store1 : store0;
        [enc setBuffer:v_buf offset:0u atIndex:0u];
        [enc setBuffer:red_buf offset:0u atIndex:1u];
        [enc setBuffer:g_buf offset:0u atIndex:2u];
        [enc setBytes:&n length:sizeof n atIndex:3u];
        [enc setBytes:&ntg_n length:sizeof ntg_n atIndex:4u];
        [enc setBytes:&st_sp length:sizeof st_sp atIndex:5u];
        disp_1d_ntg(enc, c->pow_norm_apply, ntg_n, 256u);
    }
}

static void enc_write_summary(id<MTLComputeCommandEncoder> enc, lp_gpu_cache *c,
                              id<MTLBuffer> g_buf, id<MTLBuffer> st_buf,
                              id<MTLBuffer> sum_buf, size_t sum_off,
                              uint32_t op, uint32_t n, uint32_t n_batch)
{
    if (sum_buf == nil) return;
    p_sum P = {op, n, n_batch, 0u};
    [enc setComputePipelineState:c->write_summary];
    [enc setBuffer:g_buf offset:0u atIndex:0u];
    [enc setBuffer:(st_buf ? st_buf : c->ro_dummy) offset:0u atIndex:1u];
    [enc setBuffer:sum_buf offset:sum_off atIndex:2u];
    [enc setBytes:&P length:sizeof P atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// Unified Call Representation & Strict Validation
// ---------------------------------------------------------------------------

#define LP_MAX_BUFS 16

typedef struct lp_call {
    int op;
    const void *desc;
    __unsafe_unretained id<MTLBuffer> buf[LP_MAX_BUFS];
    size_t off[LP_MAX_BUFS];
    uint32_t total_items; // n_cones / m / n_batch
} lp_call;

static int call_any_private(const lp_call *c)
{
    for (int i = 0; i < LP_MAX_BUFS; i++) {
        if (is_private_buf(c->buf[i])) return 1;
    }
    return 0;
}

static bm_status validate_call(lp_call *call, id<MTLDevice> dev,
                               id<MTLBuffer> sum_b, size_t sum_off)
{
    if (call->desc == NULL) return BM_ERR_ARG;
    for (int i = 0; i < LP_MAX_BUFS; i++) {
        if (call->buf[i] != nil && call->buf[i].device != dev) {
            return BM_ERR_ARG;
        }
    }
    if (sum_b != nil) {
        if (sum_b.device != dev ||
            !check_range4(sum_b, sum_off, BM_LP_SUMMARY_FLOATS * sizeof(float))) {
            return BM_ERR_ARG;
        }
    }

    mtl_range outs[5];
    mtl_range ins[14];
    size_t n_out = 0u, n_in = 0u;
    bm_status st = BM_OK;

    switch (call->op) {
    case LP_OP_EQUIL: {
        // 0:a_rp, 1:a_ci, 2:a_v, 3:dr_out, 4:dc_out, 5:a_scaled_out
        const bm_lp_equilibrate_desc *d =
            (const bm_lp_equilibrate_desc *)call->desc;
        st = bm_lp_equilibrate_desc_check(d);
        if (st != BM_OK) return st;
        if (call->buf[0] == nil || call->buf[3] == nil || call->buf[4] == nil) {
            return BM_ERR_ARG;
        }
        if (d->nnz > 0u && (call->buf[1] == nil || call->buf[2] == nil)) {
            return BM_ERR_ARG;
        }
        const size_t rp_b = (size_t)(d->m + 1u) * sizeof(uint32_t);
        const size_t nnz_b = (size_t)d->nnz * sizeof(float);
        const size_t m_b = (size_t)d->m * sizeof(float);
        const size_t n_b = (size_t)d->n * sizeof(float);
        if (!check_range4(call->buf[0], call->off[0], rp_b) ||
            (d->nnz > 0u && (!check_range4(call->buf[1], call->off[1], nnz_b) ||
                             !check_range4(call->buf[2], call->off[2], nnz_b))) ||
            !check_range4(call->buf[3], call->off[3], m_b) ||
            !check_range4(call->buf[4], call->off[4], n_b) ||
            (call->buf[5] != nil &&
             !check_range4(call->buf[5], call->off[5], nnz_b))) {
            return BM_ERR_ARG;
        }
        outs[n_out++] = (mtl_range){call->buf[3], call->off[3], m_b};
        outs[n_out++] = (mtl_range){call->buf[4], call->off[4], n_b};
        if (call->buf[5] != nil && d->nnz > 0u) {
            outs[n_out++] = (mtl_range){call->buf[5], call->off[5], nnz_b};
        }
        ins[n_in++] = (mtl_range){call->buf[0], call->off[0], rp_b};
        if (d->nnz > 0u) {
            ins[n_in++] = (mtl_range){call->buf[1], call->off[1], nnz_b};
            ins[n_in++] = (mtl_range){call->buf[2], call->off[2], nnz_b};
        }
        call->total_items = d->m;
        break;
    }
    case LP_OP_PDLP: {
        // 0:a_rp, 1:a_ci, 2:a_v, 3:at_rp, 4:at_ci, 5:at_v, 6:c, 7:l_c,
        // 8:u_c, 9:l_x, 10:u_x, 11:x_io, 12:y_io
        const bm_lp_pdlp_desc *d = (const bm_lp_pdlp_desc *)call->desc;
        st = bm_lp_pdlp_desc_check(d);
        if (st != BM_OK) return st;
        if (call->buf[0] == nil || call->buf[6] == nil || call->buf[11] == nil) {
            return BM_ERR_ARG;
        }
        if (d->nnz > 0u && (call->buf[1] == nil || call->buf[2] == nil)) {
            return BM_ERR_ARG;
        }
        int has_at = (call->buf[3] != nil);
        if (d->nnz > 0u) {
            if ((call->buf[3] != nil) != (call->buf[4] != nil) ||
                (call->buf[3] != nil) != (call->buf[5] != nil)) {
                return BM_ERR_ARG;
            }
        } else if (!has_at && (call->buf[4] != nil || call->buf[5] != nil)) {
            return BM_ERR_ARG;
        }
        const size_t rp_b = (size_t)(d->m + 1u) * sizeof(uint32_t);
        const size_t atrp_b = (size_t)(d->n + 1u) * sizeof(uint32_t);
        const size_t nnz_b = (size_t)d->nnz * sizeof(float);
        const size_t bn_b = (size_t)d->n_batch * d->n * sizeof(float);
        const size_t bm_b = (size_t)d->n_batch * d->m * sizeof(float);
        if (!check_range4(call->buf[0], call->off[0], rp_b) ||
            (d->nnz > 0u && (!check_range4(call->buf[1], call->off[1], nnz_b) ||
                             !check_range4(call->buf[2], call->off[2], nnz_b))) ||
            (has_at && !check_range4(call->buf[3], call->off[3], atrp_b)) ||
            (has_at && d->nnz > 0u &&
             (!check_range4(call->buf[4], call->off[4], nnz_b) ||
              !check_range4(call->buf[5], call->off[5], nnz_b))) ||
            !check_range4(call->buf[6], call->off[6], bn_b) ||
            (call->buf[7] != nil && !check_range4(call->buf[7], call->off[7], bm_b)) ||
            (call->buf[8] != nil && !check_range4(call->buf[8], call->off[8], bm_b)) ||
            (call->buf[9] != nil && !check_range4(call->buf[9], call->off[9], bn_b)) ||
            (call->buf[10] != nil && !check_range4(call->buf[10], call->off[10], bn_b)) ||
            !check_range4(call->buf[11], call->off[11], bn_b) ||
            (call->buf[12] != nil && !check_range4(call->buf[12], call->off[12], bm_b))) {
            return BM_ERR_ARG;
        }
        outs[n_out++] = (mtl_range){call->buf[11], call->off[11], bn_b};
        if (call->buf[12] != nil) {
            outs[n_out++] = (mtl_range){call->buf[12], call->off[12], bm_b};
        }
        ins[n_in++] = (mtl_range){call->buf[0], call->off[0], rp_b};
        if (d->nnz > 0u) {
            ins[n_in++] = (mtl_range){call->buf[1], call->off[1], nnz_b};
            ins[n_in++] = (mtl_range){call->buf[2], call->off[2], nnz_b};
        }
        if (has_at) {
            ins[n_in++] = (mtl_range){call->buf[3], call->off[3], atrp_b};
            if (d->nnz > 0u) {
                ins[n_in++] = (mtl_range){call->buf[4], call->off[4], nnz_b};
                ins[n_in++] = (mtl_range){call->buf[5], call->off[5], nnz_b};
            }
        }
        ins[n_in++] = (mtl_range){call->buf[6], call->off[6], bn_b};
        if (call->buf[7] != nil) ins[n_in++] = (mtl_range){call->buf[7], call->off[7], bm_b};
        if (call->buf[8] != nil) ins[n_in++] = (mtl_range){call->buf[8], call->off[8], bm_b};
        if (call->buf[9] != nil) ins[n_in++] = (mtl_range){call->buf[9], call->off[9], bn_b};
        if (call->buf[10] != nil) ins[n_in++] = (mtl_range){call->buf[10], call->off[10], bn_b};
        call->total_items = d->n_batch;
        break;
    }
    case LP_OP_QP: {
        // 0:p_rp, 1:p_ci, 2:p_v, 3:a_rp, 4:a_ci, 5:a_v, 6:at_rp, 7:at_ci,
        // 8:at_v, 9:q, 10:l, 11:u, 12:x_io, 13:z_io, 14:y_io
        const bm_lp_qp_desc *d = (const bm_lp_qp_desc *)call->desc;
        st = bm_lp_qp_desc_check(d);
        if (st != BM_OK) return st;
        if (call->buf[0] == nil || call->buf[9] == nil || call->buf[12] == nil) {
            return BM_ERR_ARG;
        }
        if (d->p_nnz > 0u && (call->buf[1] == nil || call->buf[2] == nil)) {
            return BM_ERR_ARG;
        }
        if (d->m == 0u) {
            if (call->buf[3] != nil || call->buf[4] != nil || call->buf[5] != nil ||
                call->buf[6] != nil || call->buf[7] != nil || call->buf[8] != nil ||
                call->buf[10] != nil || call->buf[11] != nil ||
                call->buf[13] != nil || call->buf[14] != nil) {
                return BM_ERR_ARG;
            }
        } else {
            if (call->buf[3] == nil) return BM_ERR_ARG;
            if (d->a_nnz > 0u && (call->buf[4] == nil || call->buf[5] == nil)) {
                return BM_ERR_ARG;
            }
            int has_at = (call->buf[6] != nil);
            if (d->a_nnz > 0u) {
                if ((call->buf[6] != nil) != (call->buf[7] != nil) ||
                    (call->buf[6] != nil) != (call->buf[8] != nil)) {
                    return BM_ERR_ARG;
                }
            } else if (!has_at && (call->buf[7] != nil || call->buf[8] != nil)) {
                return BM_ERR_ARG;
            }
        }
        const size_t prp_b = (size_t)(d->n + 1u) * sizeof(uint32_t);
        const size_t pnnz_b = (size_t)d->p_nnz * sizeof(float);
        const size_t arp_b = (size_t)(d->m + 1u) * sizeof(uint32_t);
        const size_t annz_b = (size_t)d->a_nnz * sizeof(float);
        const size_t bn_b = (size_t)d->n_batch * d->n * sizeof(float);
        const size_t bm_b = (size_t)d->n_batch * d->m * sizeof(float);
        if (!check_range4(call->buf[0], call->off[0], prp_b) ||
            (d->p_nnz > 0u && (!check_range4(call->buf[1], call->off[1], pnnz_b) ||
                               !check_range4(call->buf[2], call->off[2], pnnz_b))) ||
            (d->m > 0u && !check_range4(call->buf[3], call->off[3], arp_b)) ||
            (d->a_nnz > 0u && (!check_range4(call->buf[4], call->off[4], annz_b) ||
                               !check_range4(call->buf[5], call->off[5], annz_b))) ||
            (call->buf[6] != nil && !check_range4(call->buf[6], call->off[6], prp_b)) ||
            (call->buf[6] != nil && d->a_nnz > 0u &&
             (!check_range4(call->buf[7], call->off[7], annz_b) ||
              !check_range4(call->buf[8], call->off[8], annz_b))) ||
            !check_range4(call->buf[9], call->off[9], bn_b) ||
            (call->buf[10] != nil && !check_range4(call->buf[10], call->off[10], bm_b)) ||
            (call->buf[11] != nil && !check_range4(call->buf[11], call->off[11], bm_b)) ||
            !check_range4(call->buf[12], call->off[12], bn_b) ||
            (call->buf[13] != nil && !check_range4(call->buf[13], call->off[13], bm_b)) ||
            (call->buf[14] != nil && !check_range4(call->buf[14], call->off[14], bm_b))) {
            return BM_ERR_ARG;
        }
        outs[n_out++] = (mtl_range){call->buf[12], call->off[12], bn_b};
        if (call->buf[13] != nil) outs[n_out++] = (mtl_range){call->buf[13], call->off[13], bm_b};
        if (call->buf[14] != nil) outs[n_out++] = (mtl_range){call->buf[14], call->off[14], bm_b};
        ins[n_in++] = (mtl_range){call->buf[0], call->off[0], prp_b};
        if (d->p_nnz > 0u) {
            ins[n_in++] = (mtl_range){call->buf[1], call->off[1], pnnz_b};
            ins[n_in++] = (mtl_range){call->buf[2], call->off[2], pnnz_b};
        }
        if (d->m > 0u) {
            ins[n_in++] = (mtl_range){call->buf[3], call->off[3], arp_b};
            if (d->a_nnz > 0u) {
                ins[n_in++] = (mtl_range){call->buf[4], call->off[4], annz_b};
                ins[n_in++] = (mtl_range){call->buf[5], call->off[5], annz_b};
            }
            if (call->buf[6] != nil) {
                ins[n_in++] = (mtl_range){call->buf[6], call->off[6], prp_b};
                if (d->a_nnz > 0u) {
                    ins[n_in++] = (mtl_range){call->buf[7], call->off[7], annz_b};
                    ins[n_in++] = (mtl_range){call->buf[8], call->off[8], annz_b};
                }
            }
        }
        ins[n_in++] = (mtl_range){call->buf[9], call->off[9], bn_b};
        if (call->buf[10] != nil) ins[n_in++] = (mtl_range){call->buf[10], call->off[10], bm_b};
        if (call->buf[11] != nil) ins[n_in++] = (mtl_range){call->buf[11], call->off[11], bm_b};
        call->total_items = d->n_batch;
        break;
    }
    case LP_OP_CONE: {
        // 0:types, 1:offs, 2:z_in, 3:box_l, 4:box_u, 5:x_out
        const bm_lp_cone_desc *d = (const bm_lp_cone_desc *)call->desc;
        st = bm_lp_cone_desc_check(d);
        if (st != BM_OK) return st;
        if (call->buf[2] == nil || call->buf[5] == nil) return BM_ERR_ARG;
        if (d->uniform_dim > 0u) {
            if (call->buf[0] != nil || call->buf[1] != nil) return BM_ERR_ARG;
        } else {
            if (call->buf[0] == nil || call->buf[1] == nil) return BM_ERR_ARG;
        }
        const size_t n_b = (size_t)d->n * sizeof(float);
        const size_t ct_b = (size_t)d->n_cones * sizeof(uint32_t);
        const size_t co_b = (size_t)(d->n_cones + 1u) * sizeof(uint32_t);
        if ((d->uniform_dim == 0u &&
             (!check_range4(call->buf[0], call->off[0], ct_b) ||
              !check_range4(call->buf[1], call->off[1], co_b))) ||
            !check_range4(call->buf[2], call->off[2], n_b) ||
            (call->buf[3] != nil && !check_range4(call->buf[3], call->off[3], n_b)) ||
            (call->buf[4] != nil && !check_range4(call->buf[4], call->off[4], n_b)) ||
            !check_range4(call->buf[5], call->off[5], n_b)) {
            return BM_ERR_ARG;
        }
        outs[n_out++] = (mtl_range){call->buf[5], call->off[5], n_b};
        if (d->uniform_dim == 0u) {
            ins[n_in++] = (mtl_range){call->buf[0], call->off[0], ct_b};
            ins[n_in++] = (mtl_range){call->buf[1], call->off[1], co_b};
        }
        ins[n_in++] = (mtl_range){call->buf[2], call->off[2], n_b};
        if (call->buf[3] != nil) ins[n_in++] = (mtl_range){call->buf[3], call->off[3], n_b};
        if (call->buf[4] != nil) ins[n_in++] = (mtl_range){call->buf[4], call->off[4], n_b};
        call->total_items = d->n_cones;
        break;
    }
    case LP_OP_SOCP: {
        // 0:a_rp, 1:a_ci, 2:a_v, 3:at_rp, 4:at_ci, 5:at_v, 6:c, 7:b,
        // 8:types, 9:offs, 10:x_io, 11:s_io, 12:y_io
        const bm_lp_socp_desc *d = (const bm_lp_socp_desc *)call->desc;
        st = bm_lp_socp_desc_check(d);
        if (st != BM_OK) return st;
        if (call->buf[0] == nil || call->buf[6] == nil || call->buf[7] == nil ||
            call->buf[8] == nil || call->buf[9] == nil || call->buf[10] == nil) {
            return BM_ERR_ARG;
        }
        if (d->nnz > 0u && (call->buf[1] == nil || call->buf[2] == nil)) {
            return BM_ERR_ARG;
        }
        int has_at = (call->buf[3] != nil);
        if (d->nnz > 0u) {
            if ((call->buf[3] != nil) != (call->buf[4] != nil) ||
                (call->buf[3] != nil) != (call->buf[5] != nil)) {
                return BM_ERR_ARG;
            }
        } else if (!has_at && (call->buf[4] != nil || call->buf[5] != nil)) {
            return BM_ERR_ARG;
        }
        const size_t rp_b = (size_t)(d->m + 1u) * sizeof(uint32_t);
        const size_t atrp_b = (size_t)(d->n + 1u) * sizeof(uint32_t);
        const size_t nnz_b = (size_t)d->nnz * sizeof(float);
        const size_t n_b = (size_t)d->n * sizeof(float);
        const size_t m_b = (size_t)d->m * sizeof(float);
        const size_t ct_b = (size_t)d->n_cones * sizeof(uint32_t);
        const size_t co_b = (size_t)(d->n_cones + 1u) * sizeof(uint32_t);
        if (!check_range4(call->buf[0], call->off[0], rp_b) ||
            (d->nnz > 0u && (!check_range4(call->buf[1], call->off[1], nnz_b) ||
                             !check_range4(call->buf[2], call->off[2], nnz_b))) ||
            (has_at && !check_range4(call->buf[3], call->off[3], atrp_b)) ||
            (has_at && d->nnz > 0u &&
             (!check_range4(call->buf[4], call->off[4], nnz_b) ||
              !check_range4(call->buf[5], call->off[5], nnz_b))) ||
            !check_range4(call->buf[6], call->off[6], n_b) ||
            !check_range4(call->buf[7], call->off[7], m_b) ||
            !check_range4(call->buf[8], call->off[8], ct_b) ||
            !check_range4(call->buf[9], call->off[9], co_b) ||
            !check_range4(call->buf[10], call->off[10], n_b) ||
            (call->buf[11] != nil && !check_range4(call->buf[11], call->off[11], m_b)) ||
            (call->buf[12] != nil && !check_range4(call->buf[12], call->off[12], m_b))) {
            return BM_ERR_ARG;
        }
        outs[n_out++] = (mtl_range){call->buf[10], call->off[10], n_b};
        if (call->buf[11] != nil) outs[n_out++] = (mtl_range){call->buf[11], call->off[11], m_b};
        if (call->buf[12] != nil) outs[n_out++] = (mtl_range){call->buf[12], call->off[12], m_b};
        ins[n_in++] = (mtl_range){call->buf[0], call->off[0], rp_b};
        if (d->nnz > 0u) {
            ins[n_in++] = (mtl_range){call->buf[1], call->off[1], nnz_b};
            ins[n_in++] = (mtl_range){call->buf[2], call->off[2], nnz_b};
        }
        if (has_at) {
            ins[n_in++] = (mtl_range){call->buf[3], call->off[3], atrp_b};
            if (d->nnz > 0u) {
                ins[n_in++] = (mtl_range){call->buf[4], call->off[4], nnz_b};
                ins[n_in++] = (mtl_range){call->buf[5], call->off[5], nnz_b};
            }
        }
        ins[n_in++] = (mtl_range){call->buf[6], call->off[6], n_b};
        ins[n_in++] = (mtl_range){call->buf[7], call->off[7], m_b};
        ins[n_in++] = (mtl_range){call->buf[8], call->off[8], ct_b};
        ins[n_in++] = (mtl_range){call->buf[9], call->off[9], co_b};
        call->total_items = d->n_cones;
        break;
    }
    default:
        return BM_ERR_ARG;
    }

    if (sum_b != nil) {
        outs[n_out++] =
            (mtl_range){sum_b, sum_off, BM_LP_SUMMARY_FLOATS * sizeof(float)};
    }
    if (check_mtl_overlaps(outs, n_out, ins, n_in)) return BM_ERR_ARG;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Single-CB Composable Operation Encoders (exact PSO width checks first!)
// ---------------------------------------------------------------------------

static bm_status check_op_psos(lp_gpu_cache *c, int op)
{
    bm_status st = check_pso_tg(c->init_global, 1u);
    if (st != BM_OK) return st;
    if ((st = check_pso_tg(c->zero_u32, 256u)) != BM_OK ||
        (st = check_pso_tg(c->zero_f32, 256u)) != BM_OK ||
        (st = check_pso_tg(c->val_csr_rows, 256u)) != BM_OK ||
        (st = check_pso_tg(c->val_csr_nnz, 256u)) != BM_OK ||
        (st = check_pso_tg(c->val_f32, 256u)) != BM_OK ||
        (st = check_pso_tg(c->val_bounds, 256u)) != BM_OK ||
        (st = check_pso_tg(c->write_summary, 1u)) != BM_OK) {
        return st;
    }
    switch (op) {
    case LP_OP_EQUIL:
        if ((st = check_pso_tg(c->equil_init, 256u)) != BM_OK ||
            (st = check_pso_tg(c->equil_sweep, 256u)) != BM_OK ||
            (st = check_pso_tg(c->equil_update_diag, 256u)) != BM_OK ||
            (st = check_pso_tg(c->equil_scale_final, 256u)) != BM_OK ||
            (st = check_pso_tg(c->equil_stats, 256u)) != BM_OK) {
            return st;
        }
        return BM_OK;
    case LP_OP_CONE:
        if ((st = check_pso_tg(c->cone_val_general, 256u)) != BM_OK ||
            (st = check_pso_tg(c->cone_arm_large, 1u)) != BM_OK ||
            (st = check_pso_tg(c->cone_project_small, 256u)) != BM_OK ||
            (st = check_pso_tg(c->cone_uniform8, 256u)) != BM_OK ||
            (st = check_pso_tg(c->cone_project_large, 256u)) != BM_OK ||
            (st = check_pso_tg(c->cone_scan_max, 256u)) != BM_OK ||
            (st = check_pso_tg(c->cone_set_scale, 1u)) != BM_OK ||
            (st = check_pso_tg(c->cone_scan_l2, 256u)) != BM_OK) {
            return st;
        }
        return BM_OK;
    case LP_OP_PDLP:
        if ((st = check_pso_tg(c->pow_init_v, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pow_norm_apply, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pow_spmv, 256u)) != BM_OK ||
            (st = check_pso_tg(c->csr_aty_scatter, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pow_red_sq, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_init_n, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_init_m, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_init_ctrl, 32u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_aty_csr, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_primal, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_dual, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_step_ctrl, 32u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_kkt_m, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_kkt_aty_avg_csr, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_kkt_n, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_kkt_ctrl, 32u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_apply_rst_n, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_apply_rst_m, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_finish_rst, 32u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_infeas_prep, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_infeas_eval, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_infeas_ctrl, 32u)) != BM_OK ||
            (st = check_pso_tg(c->pdlp_copy_out, 256u)) != BM_OK) {
            return st;
        }
        return BM_OK;
    case LP_OP_QP:
        if ((st = check_pso_tg(c->qp_build_diag, 256u)) != BM_OK ||
            (st = check_pso_tg(c->qp_diag_aa_csr, 256u)) != BM_OK ||
            (st = check_pso_tg(c->qp_init_n, 256u)) != BM_OK ||
            (st = check_pso_tg(c->qp_init_m, 256u)) != BM_OK ||
            (st = check_pso_tg(c->qp_init_ctrl, 32u)) != BM_OK ||
            (st = check_pso_tg(c->qp_sync_ind, 32u)) != BM_OK ||
            (st = check_pso_tg(c->qp_rhs_m, 256u)) != BM_OK ||
            (st = check_pso_tg(c->qp_aty_csr, 256u)) != BM_OK ||
            (st = check_pso_tg(c->qp_cg_init, 256u)) != BM_OK ||
            (st = check_pso_tg(c->qp_cg_init_ctrl, 32u)) != BM_OK ||
            (st = check_pso_tg(c->qp_cg_ap, 256u)) != BM_OK ||
            (st = check_pso_tg(c->qp_cg_mv_dot, 256u)) != BM_OK ||
            (st = check_pso_tg(c->qp_cg_xr, 256u)) != BM_OK ||
            (st = check_pso_tg(c->qp_cg_beta_p, 256u)) != BM_OK ||
            (st = check_pso_tg(c->qp_admm_x, 256u)) != BM_OK ||
            (st = check_pso_tg(c->qp_admm_zy, 256u)) != BM_OK ||
            (st = check_pso_tg(c->qp_kkt_m, 256u)) != BM_OK ||
            (st = check_pso_tg(c->qp_kkt_n, 256u)) != BM_OK ||
            (st = check_pso_tg(c->qp_kkt_ctrl, 32u)) != BM_OK ||
            (st = check_pso_tg(c->qp_copy_out, 256u)) != BM_OK) {
            return st;
        }
        return BM_OK;
    default:
        if ((st = check_pso_tg(c->pow_init_v, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pow_norm_apply, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pow_spmv, 256u)) != BM_OK ||
            (st = check_pso_tg(c->csr_aty_scatter, 256u)) != BM_OK ||
            (st = check_pso_tg(c->pow_red_sq, 256u)) != BM_OK ||
            (st = check_pso_tg(c->cone_val_general, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_init_n, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_init_m, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_init_ctrl, 32u)) != BM_OK ||
            (st = check_pso_tg(c->socp_primal, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_dual_ax, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_proj_small, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_proj_large, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_dual_red, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_step_ctrl, 32u)) != BM_OK ||
            (st = check_pso_tg(c->socp_kkt_prep, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_kkt_m, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_kkt_n, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_kkt_ctrl, 32u)) != BM_OK ||
            (st = check_pso_tg(c->socp_apply_rst_n, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_apply_rst_m, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_infeas_prep, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_infeas_eval1, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_infeas_eval2, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_infeas_ctrl, 32u)) != BM_OK ||
            (st = check_pso_tg(c->socp_finish_rst, 32u)) != BM_OK ||
            (st = check_pso_tg(c->socp_prep_final_s, 256u)) != BM_OK ||
            (st = check_pso_tg(c->socp_copy_out, 256u)) != BM_OK) {
            return st;
        }
        return BM_OK;
    }
}

static bm_status encode_equil(bm_gpu_lp *ctx, id<MTLCommandBuffer> cb,
                              BmLpScratch *sc, const lp_call *call,
                              int need_stats, id<MTLBuffer> sum_b,
                              size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    lp_gpu_cache *c = lazy_cache_get(ctx);
    const bm_lp_equilibrate_desc *d = (const bm_lp_equilibrate_desc *)call->desc;
    const uint32_t m = d->m, n = d->n, nnz = d->nnz;
    const uint32_t ruiz_iters =
        (d->ruiz_iters == 0u && (d->flags & BM_LP_EQUIL_ZERO_RUIZ) == 0u)
            ? 10u
            : d->ruiz_iters;
    const float min_norm = d->min_norm > 0.0f ? d->min_norm : 1.0e-6f;
    const float max_s = d->max_scale > 0.0f ? d->max_scale : 1.0e8f;

    if (!ensure_shared(&sc->_gstate, ctx->dev, sizeof(gpu_lp_global)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_X, (size_t)m * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_Y, (size_t)n * sizeof(uint32_t)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_DUMMY_W, 64u)) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_init_global(enc, c, sc->_gstate);
    enc_val_csr(enc, c, call->buf[0], call->off[0],
                nnz > 0u ? call->buf[1] : c->ro_dummy, call->off[1],
                nnz > 0u ? call->buf[2] : c->ro_dummy, call->off[2], m, n, nnz,
                sc->_gstate);

    p_equil P = {m, n, nnz, 0u, m, 0u, min_norm, max_s, 1.0f / max_s, 0u, 0u, 0u};
    [enc setBuffer:call->buf[3] offset:call->off[3] atIndex:0u];
    [enc setBuffer:call->buf[4] offset:call->off[4] atIndex:1u];
    [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:2u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:3u];
    [enc setBytes:&P length:sizeof P atIndex:4u];
    disp_1d(enc, c->equil_init, m > n ? m : n, 256u);

    id<MTLBuffer> ci_b = nnz > 0u ? call->buf[1] : c->ro_dummy;
    id<MTLBuffer> av_b = nnz > 0u ? call->buf[2] : c->ro_dummy;
    size_t ci_o = nnz > 0u ? call->off[1] : 0u;
    size_t av_o = nnz > 0u ? call->off[2] : 0u;

    for (uint32_t k = 0u; k < ruiz_iters; k++) {
        P.flags = (k == 0u && need_stats) ? 2u : 0u;
        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
        [enc setBuffer:ci_b offset:ci_o atIndex:1u];
        [enc setBuffer:av_b offset:av_o atIndex:2u];
        [enc setBuffer:call->buf[3] offset:call->off[3] atIndex:3u];
        [enc setBuffer:call->buf[4] offset:call->off[4] atIndex:4u];
        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:5u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:6u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:7u];
        [enc setBytes:&P length:sizeof P atIndex:8u];
        disp_1d(enc, c->equil_sweep, m, 256u);

        [enc setBuffer:call->buf[3] offset:call->off[3] atIndex:0u];
        [enc setBuffer:call->buf[4] offset:call->off[4] atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:3u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:4u];
        [enc setBytes:&P length:sizeof P atIndex:5u];
        disp_1d(enc, c->equil_update_diag, m > n ? m : n, 256u);
    }

    if (d->pock_chambolle != 0u) {
        P.flags = 1u;
        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
        [enc setBuffer:ci_b offset:ci_o atIndex:1u];
        [enc setBuffer:av_b offset:av_o atIndex:2u];
        [enc setBuffer:call->buf[3] offset:call->off[3] atIndex:3u];
        [enc setBuffer:call->buf[4] offset:call->off[4] atIndex:4u];
        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:5u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:6u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:7u];
        [enc setBytes:&P length:sizeof P atIndex:8u];
        disp_1d(enc, c->equil_sweep, m, 256u);

        [enc setBuffer:call->buf[3] offset:call->off[3] atIndex:0u];
        [enc setBuffer:call->buf[4] offset:call->off[4] atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:3u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:4u];
        [enc setBytes:&P length:sizeof P atIndex:5u];
        disp_1d(enc, c->equil_update_diag, m > n ? m : n, 256u);
    }

    const int has_out = (call->buf[5] != nil && nnz > 0u);
    P.flags = (has_out ? 4u : 0u) | (need_stats ? 8u : 0u) |
              ((need_stats && ruiz_iters == 0u) ? 2u : 0u);
    [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
    [enc setBuffer:ci_b offset:ci_o atIndex:1u];
    [enc setBuffer:av_b offset:av_o atIndex:2u];
    [enc setBuffer:call->buf[3] offset:call->off[3] atIndex:3u];
    [enc setBuffer:call->buf[4] offset:call->off[4] atIndex:4u];
    [enc setBuffer:(has_out ? call->buf[5] : sc->_priv[LP_SC_DUMMY_W])
            offset:(has_out ? call->off[5] : 0u)
           atIndex:5u];
    [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:6u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:7u];
    [enc setBytes:&P length:sizeof P atIndex:8u];
    disp_1d(enc, c->equil_scale_final, m, 256u);

    if (need_stats) {
        [enc setBuffer:call->buf[3] offset:call->off[3] atIndex:0u];
        [enc setBuffer:call->buf[4] offset:call->off[4] atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:2u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:3u];
        [enc setBytes:&P length:sizeof P atIndex:4u];
        disp_1d(enc, c->equil_stats, m > n ? m : n, 256u);
    }
    enc_write_summary(enc, c, sc->_gstate, nil, sum_b, sum_off, LP_OP_EQUIL, m,
                      1u);
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_cone(bm_gpu_lp *ctx, id<MTLCommandBuffer> cb,
                             BmLpScratch *sc, const lp_call *call,
                             uint32_t gpu_cones, uint32_t gpu_elems,
                             int need_stats, id<MTLBuffer> sum_b,
                             size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    lp_gpu_cache *c = lazy_cache_get(ctx);
    const bm_lp_cone_desc *d = (const bm_lp_cone_desc *)call->desc;
    const uint32_t large_cap =
        (d->uniform_dim == 0u && d->n_cones > 0u) ? d->n_cones : 1u;
    if (!ensure_shared(&sc->_gstate, ctx->dev, sizeof(gpu_lp_global)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_IND, 8u * 12u) ||
        !ensure_priv(sc, ctx->dev, LP_SC_LARGE,
                     (size_t)large_cap * sizeof(uint32_t))) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_init_global(enc, c, sc->_gstate);
    const int fast_uniform_small =
        (d->uniform_dim > 0u && d->uniform_dim <= 128u);
    if (!fast_uniform_small) {
        // Validate z_in finiteness unconditionally across [0, gpu_elems) so
        // NONFINITE strictly outranks any cone_offsets RANGE error.
        enc_val_f32(enc, c, call->buf[2], call->off[2], gpu_elems, sc->_gstate);
    }

    p_cone P = {d->n,
                d->n_cones,
                0u,
                gpu_cones,
                d->uniform_dim,
                (uint32_t)d->uniform_type,
                call->buf[3] != nil ? 1u : 0u,
                call->buf[4] != nil ? 1u : 0u,
                1u,
                0u,
                large_cap,
                0u};

    if (d->uniform_dim == 8u &&
        (d->uniform_type == BM_LP_CONE_RSOC ||
         d->uniform_type == BM_LP_CONE_SOC) &&
        (call->off[2] & 15u) == 0u && (call->off[5] & 15u) == 0u) {
        [enc setBuffer:call->buf[2] offset:call->off[2] atIndex:0u];
        [enc setBuffer:call->buf[5] offset:call->off[5] atIndex:1u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:2u];
        [enc setBytes:&P length:sizeof P atIndex:3u];
        disp_1d(enc, c->cone_uniform8, gpu_cones, 256u);
    } else {
        if (d->uniform_dim == 0u) {
            [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
            [enc setBuffer:call->buf[1] offset:call->off[1] atIndex:1u];
            [enc setBuffer:sc->_priv[LP_SC_LARGE] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[LP_SC_IND] offset:0u atIndex:3u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:4u];
            [enc setBytes:&P length:sizeof P atIndex:5u];
            disp_1d(enc, c->cone_val_general, d->n_cones, 256u);
        }

        [enc setBuffer:(d->uniform_dim == 0u ? call->buf[0] : c->ro_dummy)
                offset:(d->uniform_dim == 0u ? call->off[0] : 0u)
               atIndex:0u];
        [enc setBuffer:(d->uniform_dim == 0u ? call->buf[1] : c->ro_dummy)
                offset:(d->uniform_dim == 0u ? call->off[1] : 0u)
               atIndex:1u];
        [enc setBuffer:call->buf[2] offset:call->off[2] atIndex:2u];
        [enc setBuffer:(call->buf[3] ? call->buf[3] : c->ro_dummy)
                offset:(call->buf[3] ? call->off[3] : 0u)
               atIndex:3u];
        [enc setBuffer:(call->buf[4] ? call->buf[4] : c->ro_dummy)
                offset:(call->buf[4] ? call->off[4] : 0u)
               atIndex:4u];
        [enc setBuffer:call->buf[5] offset:call->off[5] atIndex:5u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
        [enc setBytes:&P length:sizeof P atIndex:7u];
        disp_1d(enc, c->cone_project_small, gpu_cones, 256u);

        if (!fast_uniform_small) {
            // Arm and indirectly dispatch large cones (dim > 128).
            [enc setBuffer:sc->_priv[LP_SC_IND] offset:0u atIndex:0u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:1u];
            [enc setBytes:&P length:sizeof P atIndex:2u];
            [enc setComputePipelineState:c->cone_arm_large];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

            [enc setBuffer:(d->uniform_dim == 0u ? call->buf[0] : c->ro_dummy)
                    offset:(d->uniform_dim == 0u ? call->off[0] : 0u)
                   atIndex:0u];
            [enc setBuffer:(d->uniform_dim == 0u ? call->buf[1] : c->ro_dummy)
                    offset:(d->uniform_dim == 0u ? call->off[1] : 0u)
                   atIndex:1u];
            [enc setBuffer:sc->_priv[LP_SC_LARGE] offset:0u atIndex:2u];
            [enc setBuffer:call->buf[2] offset:call->off[2] atIndex:3u];
            [enc setBuffer:(call->buf[3] ? call->buf[3] : c->ro_dummy)
                    offset:(call->buf[3] ? call->off[3] : 0u)
                   atIndex:4u];
            [enc setBuffer:(call->buf[4] ? call->buf[4] : c->ro_dummy)
                    offset:(call->buf[4] ? call->off[4] : 0u)
                   atIndex:5u];
            [enc setBuffer:call->buf[5] offset:call->off[5] atIndex:6u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:7u];
            [enc setBytes:&P length:sizeof P atIndex:8u];
            disp_ind(enc, c->cone_project_large, sc->_priv[LP_SC_IND], 0u,
                     256u);
        }
    }

    if (need_stats) {
        [enc setBuffer:call->buf[5] offset:call->off[5] atIndex:0u];
        [enc setBuffer:call->buf[2] offset:call->off[2] atIndex:1u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:2u];
        [enc setBytes:&gpu_elems length:sizeof gpu_elems atIndex:3u];
        disp_1d(enc, c->cone_scan_max, gpu_elems, 256u);

        [enc setComputePipelineState:c->cone_set_scale];
        [enc setBuffer:sc->_gstate offset:0u atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        [enc setBuffer:call->buf[5] offset:call->off[5] atIndex:0u];
        [enc setBuffer:call->buf[2] offset:call->off[2] atIndex:1u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:2u];
        [enc setBytes:&gpu_elems length:sizeof gpu_elems atIndex:3u];
        disp_1d(enc, c->cone_scan_l2, gpu_elems, 256u);
    }

    enc_write_summary(enc, c, sc->_gstate, nil, sum_b, sum_off, LP_OP_CONE,
                      gpu_elems, 1u);
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_pdlp(bm_gpu_lp *ctx, id<MTLCommandBuffer> cb,
                             BmLpScratch *sc, const lp_call *call,
                             uint32_t gpu_batch, id<MTLBuffer> sum_b,
                             size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    lp_gpu_cache *c = lazy_cache_get(ctx);
    const bm_lp_pdlp_desc *d = (const bm_lp_pdlp_desc *)call->desc;
    const uint32_t m = d->m, n = d->n, nnz = d->nnz;
    const uint32_t nb = gpu_batch;
    const uint32_t max_iters = d->max_iters > 0u ? d->max_iters : 500u;
    const uint32_t check_iv = d->check_interval > 0u ? d->check_interval : 32u;
    const uint32_t red_cap =
        (nb == 1u) ? LP_RED_MAX_TG_SINGLE : LP_RED_MAX_TG_BATCH;
    const uint32_t ntg_n = calc_red_ntg(n, red_cap);
    const uint32_t ntg_m = calc_red_ntg(m, red_cap);
    const uint32_t red_stride = ntg_n > ntg_m ? ntg_n : ntg_m;
    const uint32_t pow_stride =
        (calc_red_ntg(n, LP_RED_MAX_TG_SINGLE) >
         calc_red_ntg(m, LP_RED_MAX_TG_SINGLE))
            ? calc_red_ntg(n, LP_RED_MAX_TG_SINGLE)
            : calc_red_ntg(m, LP_RED_MAX_TG_SINGLE);
    const size_t bn = (size_t)nb * n, bm = (size_t)nb * m;
    const size_t red_elems =
        ((size_t)nb * 8u * red_stride > (size_t)pow_stride)
            ? (size_t)nb * 8u * red_stride
            : (size_t)pow_stride;

    if (!ensure_shared(&sc->_gstate, ctx->dev, sizeof(gpu_lp_global)) ||
        !ensure_shared(&sc->_istates, ctx->dev,
                       (size_t)nb * sizeof(gpu_lp_iter_state)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_X, 2u * bn * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_Y, 2u * bm * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_AX, 2u * bm * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_AVG,
                     (2u * bn + 3u * bm) * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_TMP,
                     (3u * bn + bm) * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_RED, red_elems * 2u * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_IND, 8u * 12u) ||
        !ensure_priv(sc, ctx->dev, LP_SC_DUMMY_W, 64u)) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    const int has_at = (call->buf[3] != nil);
    id<MTLBuffer> aci_b = nnz > 0u ? call->buf[1] : c->ro_dummy;
    id<MTLBuffer> av_b = nnz > 0u ? call->buf[2] : c->ro_dummy;
    size_t aci_o = nnz > 0u ? call->off[1] : 0u;
    size_t av_o = nnz > 0u ? call->off[2] : 0u;
    id<MTLBuffer> atrp_b = has_at ? call->buf[3] : c->ro_dummy;
    id<MTLBuffer> atci_b = (has_at && nnz > 0u) ? call->buf[4] : c->ro_dummy;
    id<MTLBuffer> atv_b = (has_at && nnz > 0u) ? call->buf[5] : c->ro_dummy;
    size_t atrp_o = has_at ? call->off[3] : 0u;
    size_t atci_o = (has_at && nnz > 0u) ? call->off[4] : 0u;
    size_t atv_o = (has_at && nnz > 0u) ? call->off[5] : 0u;

    enc_init_global(enc, c, sc->_gstate);
    enc_val_csr(enc, c, call->buf[0], call->off[0], aci_b, aci_o, av_b, av_o, m,
                n, nnz, sc->_gstate);
    if (has_at) {
        enc_val_csr(enc, c, atrp_b, atrp_o, atci_b, atci_o, atv_b, atv_o, n, m,
                    nnz, sc->_gstate);
    }
    enc_val_f32(enc, c, call->buf[6], call->off[6], (uint32_t)bn, sc->_gstate);
    enc_val_f32(enc, c, call->buf[11], call->off[11], (uint32_t)bn, sc->_gstate);
    if (call->buf[12] != nil) {
        enc_val_f32(enc, c, call->buf[12], call->off[12], (uint32_t)bm,
                    sc->_gstate);
    }
    enc_val_bounds(enc, c, call->buf[7], call->off[7], call->buf[8],
                   call->off[8], (uint32_t)bm, sc->_gstate);
    enc_val_bounds(enc, c, call->buf[9], call->off[9], call->buf[10],
                   call->off[10], (uint32_t)bn, sc->_gstate);

    // 8-step power iteration for ||A||_2 (reusing LP_SC_X and LP_SC_Y before init).
    if (d->init_step == 0.0f && nnz > 0u) {
        enc_power_iter(enc, c, call->buf[0], call->off[0], aci_b, aci_o, av_b,
                       av_o, has_at ? atrp_b : nil, atrp_o, atci_b, atci_o,
                       atv_b, atv_o, m, n, nnz, sc->_priv[LP_SC_X],
                       sc->_priv[LP_SC_Y], sc->_priv[LP_SC_RED], sc->_gstate);
    }

    if (!has_at) {
        enc_zero_f32(enc, c, sc->_priv[LP_SC_TMP], 0u, (uint32_t)(2u * bn));
    }

    p_pdlp P = {m,
                n,
                nnz,
                nb,
                has_at ? 1u : 0u,
                call->buf[7] != nil ? 1u : 0u,
                call->buf[8] != nil ? 1u : 0u,
                call->buf[9] != nil ? 1u : 0u,
                call->buf[10] != nil ? 1u : 0u,
                call->buf[12] != nil ? 1u : 0u,
                red_stride,
                ntg_n,
                ntg_m,
                0u,
                max_iters,
                check_iv,
                d->flags,
                d->tol_primal > 0.0f ? d->tol_primal : 1.0e-4f,
                d->tol_dual > 0.0f ? d->tol_dual : 1.0e-4f,
                d->tol_gap > 0.0f ? d->tol_gap : 1.0e-4f,
                d->init_step,
                d->init_weight,
                0u,
                0u};

    id<MTLBuffer> lc_b = call->buf[7] ? call->buf[7] : c->ro_dummy;
    id<MTLBuffer> uc_b = call->buf[8] ? call->buf[8] : c->ro_dummy;
    id<MTLBuffer> lx_b = call->buf[9] ? call->buf[9] : c->ro_dummy;
    id<MTLBuffer> ux_b = call->buf[10] ? call->buf[10] : c->ro_dummy;
    id<MTLBuffer> yio_b =
        call->buf[12] ? call->buf[12] : sc->_priv[LP_SC_DUMMY_W];
    size_t lc_o = call->buf[7] ? call->off[7] : 0u;
    size_t uc_o = call->buf[8] ? call->off[8] : 0u;
    size_t lx_o = call->buf[9] ? call->off[9] : 0u;
    size_t ux_o = call->buf[10] ? call->off[10] : 0u;
    size_t yio_o = call->buf[12] ? call->off[12] : 0u;

    // Initialize state, x_cur, y_cur, ax_cur, and indirect args.
    [enc setBuffer:call->buf[6] offset:call->off[6] atIndex:0u];
    [enc setBuffer:lx_b offset:lx_o atIndex:1u];
    [enc setBuffer:ux_b offset:ux_o atIndex:2u];
    [enc setBuffer:call->buf[11] offset:call->off[11] atIndex:3u];
    [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:4u];
    [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:5u];
    [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:6u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:7u];
    [enc setBytes:&P length:sizeof P atIndex:8u];
    disp_2d_ntg(enc, c->pdlp_init_n, ntg_n, nb, 256u);

    [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
    [enc setBuffer:aci_b offset:aci_o atIndex:1u];
    [enc setBuffer:av_b offset:av_o atIndex:2u];
    [enc setBuffer:lc_b offset:lc_o atIndex:3u];
    [enc setBuffer:uc_b offset:uc_o atIndex:4u];
    [enc setBuffer:(call->buf[12] ? call->buf[12] : c->ro_dummy)
            offset:yio_o
           atIndex:5u];
    [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:6u];
    [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:7u];
    [enc setBuffer:sc->_priv[LP_SC_AX] offset:0u atIndex:8u];
    [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:9u];
    [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:10u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:11u];
    [enc setBytes:&P length:sizeof P atIndex:12u];
    disp_2d_ntg(enc, c->pdlp_init_m, ntg_m, nb, 256u);

    [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:0u];
    [enc setBuffer:sc->_istates offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[LP_SC_IND] offset:0u atIndex:2u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:3u];
    [enc setBytes:&P length:sizeof P atIndex:4u];
    disp_1d_ntg(enc, c->pdlp_init_ctrl, nb, 32u);

    const size_t aty_avg_off = bn * sizeof(float);
    const size_t x_ray_off = 2u * bn * sizeof(float);
    const size_t y_ray_off = 3u * bn * sizeof(float);
    const int no_infeas = (d->flags & BM_LP_PDLP_NO_INFEAS_CHECK) != 0u;

    for (uint32_t it = 1u; it <= max_iters; it++) {
        P.iter = it;
        if (!has_at) {
            [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
            [enc setBuffer:aci_b offset:aci_o atIndex:1u];
            [enc setBuffer:av_b offset:av_o atIndex:2u];
            [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:0u atIndex:4u];
            [enc setBuffer:sc->_istates offset:0u atIndex:5u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
            [enc setBytes:&P length:sizeof P atIndex:7u];
            disp_ind(enc, c->pdlp_aty_csr, sc->_priv[LP_SC_IND], 3u, 256u);
        }

        [enc setBuffer:atrp_b offset:atrp_o atIndex:0u];
        [enc setBuffer:atci_b offset:atci_o atIndex:1u];
        [enc setBuffer:atv_b offset:atv_o atIndex:2u];
        [enc setBuffer:call->buf[6] offset:call->off[6] atIndex:3u];
        [enc setBuffer:lx_b offset:lx_o atIndex:4u];
        [enc setBuffer:ux_b offset:ux_o atIndex:5u];
        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:7u];
        [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:8u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:0u atIndex:9u];
        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:10u];
        [enc setBuffer:sc->_istates offset:0u atIndex:11u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:12u];
        [enc setBytes:&P length:sizeof P atIndex:13u];
        disp_ind(enc, c->pdlp_primal, sc->_priv[LP_SC_IND], 0u, 256u);

        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
        [enc setBuffer:aci_b offset:aci_o atIndex:1u];
        [enc setBuffer:av_b offset:av_o atIndex:2u];
        [enc setBuffer:lc_b offset:lc_o atIndex:3u];
        [enc setBuffer:uc_b offset:uc_o atIndex:4u];
        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:5u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[LP_SC_AX] offset:0u atIndex:7u];
        [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:8u];
        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:9u];
        [enc setBuffer:sc->_istates offset:0u atIndex:10u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:11u];
        [enc setBytes:&P length:sizeof P atIndex:12u];
        disp_ind(enc, c->pdlp_dual, sc->_priv[LP_SC_IND], 1u, 256u);

        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:0u];
        [enc setBuffer:sc->_istates offset:0u atIndex:1u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:2u];
        [enc setBytes:&P length:sizeof P atIndex:3u];
        disp_ind(enc, c->pdlp_step_ctrl, sc->_priv[LP_SC_IND], 2u, 32u);

        if ((it % check_iv != 0u) && (it != max_iters)) continue;

        // KKT evaluation + adaptive restart + infeasibility check.
        [enc setBuffer:lc_b offset:lc_o atIndex:0u];
        [enc setBuffer:uc_b offset:uc_o atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[LP_SC_AX] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:5u];
        [enc setBuffer:sc->_istates offset:0u atIndex:6u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:7u];
        [enc setBytes:&P length:sizeof P atIndex:8u];
        disp_ind(enc, c->pdlp_kkt_m, sc->_priv[LP_SC_IND], 1u, 256u);

        if (!has_at) {
            [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
            [enc setBuffer:aci_b offset:aci_o atIndex:1u];
            [enc setBuffer:av_b offset:av_o atIndex:2u];
            [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:0u atIndex:4u];
            [enc setBuffer:sc->_istates offset:0u atIndex:5u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
            [enc setBytes:&P length:sizeof P atIndex:7u];
            disp_ind(enc, c->pdlp_aty_csr, sc->_priv[LP_SC_IND], 3u, 256u);

            [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
            [enc setBuffer:aci_b offset:aci_o atIndex:1u];
            [enc setBuffer:av_b offset:av_o atIndex:2u];
            [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:aty_avg_off atIndex:4u];
            [enc setBuffer:sc->_istates offset:0u atIndex:5u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
            [enc setBytes:&P length:sizeof P atIndex:7u];
            disp_ind(enc, c->pdlp_kkt_aty_avg_csr, sc->_priv[LP_SC_IND], 3u,
                     256u);
        }

        [enc setBuffer:atrp_b offset:atrp_o atIndex:0u];
        [enc setBuffer:atci_b offset:atci_o atIndex:1u];
        [enc setBuffer:atv_b offset:atv_o atIndex:2u];
        [enc setBuffer:call->buf[6] offset:call->off[6] atIndex:3u];
        [enc setBuffer:lx_b offset:lx_o atIndex:4u];
        [enc setBuffer:ux_b offset:ux_o atIndex:5u];
        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:7u];
        [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:8u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:0u atIndex:9u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:aty_avg_off atIndex:10u];
        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:11u];
        [enc setBuffer:sc->_istates offset:0u atIndex:12u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:13u];
        [enc setBytes:&P length:sizeof P atIndex:14u];
        disp_ind(enc, c->pdlp_kkt_n, sc->_priv[LP_SC_IND], 0u, 256u);

        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:0u];
        [enc setBuffer:sc->_istates offset:0u atIndex:1u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:2u];
        [enc setBytes:&P length:sizeof P atIndex:3u];
        disp_ind(enc, c->pdlp_kkt_ctrl, sc->_priv[LP_SC_IND], 2u, 32u);

        if (!no_infeas && it >= 2u * check_iv) {
            uint32_t max_slot = (ntg_n >= ntg_m) ? 0u : 1u;
            [enc setBuffer:lc_b offset:lc_o atIndex:0u];
            [enc setBuffer:uc_b offset:uc_o atIndex:1u];
            [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:4u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:x_ray_off atIndex:5u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:y_ray_off atIndex:6u];
            [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:7u];
            [enc setBuffer:sc->_istates offset:0u atIndex:8u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:9u];
            [enc setBytes:&P length:sizeof P atIndex:10u];
            disp_ind(enc, c->pdlp_infeas_prep, sc->_priv[LP_SC_IND], max_slot,
                     256u);

            if (!has_at) {
                [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
                [enc setBuffer:aci_b offset:aci_o atIndex:1u];
                [enc setBuffer:av_b offset:av_o atIndex:2u];
                [enc setBuffer:sc->_priv[LP_SC_TMP] offset:y_ray_off atIndex:3u];
                [enc setBuffer:sc->_priv[LP_SC_TMP]
                        offset:aty_avg_off
                       atIndex:4u];
                [enc setBuffer:sc->_gstate offset:0u atIndex:5u];
                [enc setBytes:&m length:sizeof m atIndex:6u];
                [enc setBytes:&n length:sizeof n atIndex:7u];
                disp_ind(enc, c->csr_aty_scatter, sc->_priv[LP_SC_IND], 3u,
                         256u);
            }

            [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
            [enc setBuffer:aci_b offset:aci_o atIndex:1u];
            [enc setBuffer:av_b offset:av_o atIndex:2u];
            [enc setBuffer:atrp_b offset:atrp_o atIndex:3u];
            [enc setBuffer:atci_b offset:atci_o atIndex:4u];
            [enc setBuffer:atv_b offset:atv_o atIndex:5u];
            [enc setBuffer:call->buf[6] offset:call->off[6] atIndex:6u];
            [enc setBuffer:lc_b offset:lc_o atIndex:7u];
            [enc setBuffer:uc_b offset:uc_o atIndex:8u];
            [enc setBuffer:lx_b offset:lx_o atIndex:9u];
            [enc setBuffer:ux_b offset:ux_o atIndex:10u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:x_ray_off atIndex:11u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:y_ray_off atIndex:12u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:aty_avg_off atIndex:13u];
            [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:14u];
            [enc setBuffer:sc->_istates offset:0u atIndex:15u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:16u];
            [enc setBytes:&P length:sizeof P atIndex:17u];
            disp_ind(enc, c->pdlp_infeas_eval, sc->_priv[LP_SC_IND], max_slot,
                     256u);

            [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:0u];
            [enc setBuffer:sc->_istates offset:0u atIndex:1u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:2u];
            [enc setBytes:&P length:sizeof P atIndex:3u];
            disp_ind(enc, c->pdlp_infeas_ctrl, sc->_priv[LP_SC_IND], 2u, 32u);
        }

        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:2u];
        [enc setBuffer:sc->_istates offset:0u atIndex:3u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:4u];
        [enc setBytes:&P length:sizeof P atIndex:5u];
        disp_ind(enc, c->pdlp_apply_rst_n, sc->_priv[LP_SC_IND], 0u, 256u);

        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[LP_SC_AX] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:3u];
        [enc setBuffer:sc->_istates offset:0u atIndex:4u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:5u];
        [enc setBytes:&P length:sizeof P atIndex:6u];
        disp_ind(enc, c->pdlp_apply_rst_m, sc->_priv[LP_SC_IND], 1u, 256u);

        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:0u];
        [enc setBuffer:sc->_istates offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_IND] offset:0u atIndex:2u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:3u];
        [enc setBytes:&P length:sizeof P atIndex:4u];
        disp_ind(enc, c->pdlp_finish_rst, sc->_priv[LP_SC_IND], 2u, 32u);
    }

    // Copy final solution to x_io / y_io.
    [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:1u];
    [enc setBuffer:call->buf[11] offset:call->off[11] atIndex:2u];
    [enc setBuffer:yio_b offset:yio_o atIndex:3u];
    [enc setBuffer:sc->_istates offset:0u atIndex:4u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:5u];
    [enc setBytes:&P length:sizeof P atIndex:6u];
    disp_2d_ntg(enc, c->pdlp_copy_out, ntg_n > ntg_m ? ntg_n : ntg_m, nb, 256u);

    enc_write_summary(enc, c, sc->_gstate, sc->_istates, sum_b, sum_off,
                      LP_OP_PDLP, n, nb);
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_qp(bm_gpu_lp *ctx, id<MTLCommandBuffer> cb,
                           BmLpScratch *sc, const lp_call *call,
                           uint32_t gpu_batch, id<MTLBuffer> sum_b,
                           size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    lp_gpu_cache *c = lazy_cache_get(ctx);
    const bm_lp_qp_desc *d = (const bm_lp_qp_desc *)call->desc;
    const uint32_t m = d->m, n = d->n, nb = gpu_batch;
    const uint32_t max_iters = d->max_iters > 0u ? d->max_iters : 200u;
    const uint32_t cg_max = d->cg_max_iters > 0u ? d->cg_max_iters : 20u;
    const uint32_t check_iv = d->check_interval > 0u ? d->check_interval : 20u;
    const uint32_t red_cap =
        (nb == 1u) ? LP_RED_MAX_TG_SINGLE : LP_RED_MAX_TG_BATCH;
    const uint32_t ntg_n = calc_red_ntg(n, red_cap);
    const uint32_t ntg_m = m > 0u ? calc_red_ntg(m, red_cap) : 1u;
    const uint32_t red_stride = ntg_n > ntg_m ? ntg_n : ntg_m;
    const size_t bn = (size_t)nb * n;
    const size_t bm = m > 0u ? (size_t)nb * m : 1u;

    if (!ensure_shared(&sc->_gstate, ctx->dev, sizeof(gpu_lp_global)) ||
        !ensure_shared(&sc->_istates, ctx->dev,
                       (size_t)nb * sizeof(gpu_lp_iter_state)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_X, 6u * bn * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_Y, 4u * bm * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_AVG, 2u * (size_t)n * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_TMP, bn * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_RED,
                     (size_t)nb * 8u * red_stride * 2u * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_IND, 10u * 12u) ||
        !ensure_priv(sc, ctx->dev, LP_SC_DUMMY_W, 64u)) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    const int has_at = (m > 0u && call->buf[6] != nil);
    id<MTLBuffer> pci_b = d->p_nnz > 0u ? call->buf[1] : c->ro_dummy;
    id<MTLBuffer> pv_b = d->p_nnz > 0u ? call->buf[2] : c->ro_dummy;
    size_t pci_o = d->p_nnz > 0u ? call->off[1] : 0u;
    size_t pv_o = d->p_nnz > 0u ? call->off[2] : 0u;
    id<MTLBuffer> arp_b = m > 0u ? call->buf[3] : c->ro_dummy;
    id<MTLBuffer> aci_b = d->a_nnz > 0u ? call->buf[4] : c->ro_dummy;
    id<MTLBuffer> av_b = d->a_nnz > 0u ? call->buf[5] : c->ro_dummy;
    size_t arp_o = m > 0u ? call->off[3] : 0u;
    size_t aci_o = d->a_nnz > 0u ? call->off[4] : 0u;
    size_t av_o = d->a_nnz > 0u ? call->off[5] : 0u;
    id<MTLBuffer> atrp_b = has_at ? call->buf[6] : c->ro_dummy;
    id<MTLBuffer> atci_b = (has_at && d->a_nnz > 0u) ? call->buf[7] : c->ro_dummy;
    id<MTLBuffer> atv_b = (has_at && d->a_nnz > 0u) ? call->buf[8] : c->ro_dummy;
    size_t atrp_o = has_at ? call->off[6] : 0u;
    size_t atci_o = (has_at && d->a_nnz > 0u) ? call->off[7] : 0u;
    size_t atv_o = (has_at && d->a_nnz > 0u) ? call->off[8] : 0u;

    enc_init_global(enc, c, sc->_gstate);
    enc_val_csr(enc, c, call->buf[0], call->off[0], pci_b, pci_o, pv_b, pv_o, n,
                n, d->p_nnz, sc->_gstate);
    if (m > 0u) {
        enc_val_csr(enc, c, arp_b, arp_o, aci_b, aci_o, av_b, av_o, m, n,
                    d->a_nnz, sc->_gstate);
        if (has_at) {
            enc_val_csr(enc, c, atrp_b, atrp_o, atci_b, atci_o, atv_b, atv_o, n,
                        m, d->a_nnz, sc->_gstate);
        }
    }
    enc_val_f32(enc, c, call->buf[9], call->off[9], (uint32_t)bn, sc->_gstate);
    enc_val_f32(enc, c, call->buf[12], call->off[12], (uint32_t)bn, sc->_gstate);
    if (m > 0u) {
        if (call->buf[13] != nil) {
            enc_val_f32(enc, c, call->buf[13], call->off[13], (uint32_t)bm,
                        sc->_gstate);
        }
        if (call->buf[14] != nil) {
            enc_val_f32(enc, c, call->buf[14], call->off[14], (uint32_t)bm,
                        sc->_gstate);
        }
        enc_val_bounds(enc, c, call->buf[10], call->off[10], call->buf[11],
                       call->off[11], (uint32_t)bm, sc->_gstate);
    }

    p_qp P = {m,
              n,
              d->p_nnz,
              d->a_nnz,
              nb,
              has_at ? 1u : 0u,
              call->buf[10] != nil ? 1u : 0u,
              call->buf[11] != nil ? 1u : 0u,
              call->buf[13] != nil ? 1u : 0u,
              call->buf[14] != nil ? 1u : 0u,
              red_stride,
              ntg_n,
              ntg_m,
              0u,
              max_iters,
              cg_max,
              d->flags,
              d->rho > 0.0f ? d->rho : 0.1f,
              d->sigma > 0.0f ? d->sigma : 1.0e-6f,
              d->alpha > 0.0f ? d->alpha : 1.6f,
              d->eps_abs > 0.0f ? d->eps_abs : 1.0e-4f,
              d->eps_rel > 0.0f ? d->eps_rel : 1.0e-4f,
              d->cg_tol,
              0u,
              0u};

    if (m > 0u && !has_at) {
        enc_zero_f32(enc, c, sc->_priv[LP_SC_TMP], 0u, (uint32_t)bn);
    }

    // Extract diag(P) and diag(A^T A).
    [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
    [enc setBuffer:pci_b offset:pci_o atIndex:1u];
    [enc setBuffer:pv_b offset:pv_o atIndex:2u];
    [enc setBuffer:atrp_b offset:atrp_o atIndex:3u];
    [enc setBuffer:atv_b offset:atv_o atIndex:4u];
    [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:5u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
    [enc setBytes:&P length:sizeof P atIndex:7u];
    disp_1d(enc, c->qp_build_diag, n, 256u);

    if (m > 0u && !has_at && d->a_nnz > 0u) {
        [enc setBuffer:aci_b offset:aci_o atIndex:0u];
        [enc setBuffer:av_b offset:av_o atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_AVG]
                offset:(size_t)n * sizeof(float)
               atIndex:2u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:3u];
        [enc setBytes:&P length:sizeof P atIndex:4u];
        disp_1d(enc, c->qp_diag_aa_csr, d->a_nnz, 256u);
    }

    id<MTLBuffer> l_b = call->buf[10] ? call->buf[10] : c->ro_dummy;
    id<MTLBuffer> u_b = call->buf[11] ? call->buf[11] : c->ro_dummy;
    id<MTLBuffer> zio_b =
        call->buf[13] ? call->buf[13] : sc->_priv[LP_SC_DUMMY_W];
    id<MTLBuffer> yio_b =
        call->buf[14] ? call->buf[14] : sc->_priv[LP_SC_DUMMY_W];
    size_t l_o = call->buf[10] ? call->off[10] : 0u;
    size_t u_o = call->buf[11] ? call->off[11] : 0u;
    size_t zio_o = call->buf[13] ? call->off[13] : 0u;
    size_t yio_o = call->buf[14] ? call->off[14] : 0u;

    [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:0u];
    [enc setBuffer:call->buf[12] offset:call->off[12] atIndex:1u];
    [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:3u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:4u];
    [enc setBytes:&P length:sizeof P atIndex:5u];
    disp_2d_ntg(enc, c->qp_init_n, ntg_n, nb, 256u);

    if (m > 0u) {
        [enc setBuffer:arp_b offset:arp_o atIndex:0u];
        [enc setBuffer:aci_b offset:aci_o atIndex:1u];
        [enc setBuffer:av_b offset:av_o atIndex:2u];
        [enc setBuffer:l_b offset:l_o atIndex:3u];
        [enc setBuffer:u_b offset:u_o atIndex:4u];
        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:5u];
        [enc setBuffer:(call->buf[13] ? call->buf[13] : c->ro_dummy)
                offset:zio_o
               atIndex:6u];
        [enc setBuffer:(call->buf[14] ? call->buf[14] : c->ro_dummy)
                offset:yio_o
               atIndex:7u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:8u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:9u];
        [enc setBytes:&P length:sizeof P atIndex:10u];
        disp_2d_ntg(enc, c->qp_init_m, ntg_m, nb, 256u);
    }

    [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:0u];
    [enc setBuffer:sc->_istates offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[LP_SC_IND] offset:0u atIndex:2u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:3u];
    [enc setBytes:&P length:sizeof P atIndex:4u];
    disp_1d_ntg(enc, c->qp_init_ctrl, nb, 32u);

    const uint32_t slot_rhs = 3u, slot_y = 1u, chk0 = 0u, chk1 = 1u;
    const int fixed_it = (d->flags & BM_LP_QP_FIXED_ITERS) != 0u;

    for (uint32_t it = 1u; it <= max_iters; it++) {
        P.iter = it;
        if (m > 0u) {
            [enc setBuffer:arp_b offset:arp_o atIndex:0u];
            [enc setBuffer:aci_b offset:aci_o atIndex:1u];
            [enc setBuffer:av_b offset:av_o atIndex:2u];
            [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:4u];
            [enc setBuffer:sc->_istates offset:0u atIndex:5u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
            [enc setBytes:&P length:sizeof P atIndex:7u];
            disp_ind(enc, c->qp_rhs_m, sc->_priv[LP_SC_IND], 1u, 256u);

            if (!has_at) {
                [enc setBuffer:arp_b offset:arp_o atIndex:0u];
                [enc setBuffer:aci_b offset:aci_o atIndex:1u];
                [enc setBuffer:av_b offset:av_o atIndex:2u];
                [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:3u];
                [enc setBuffer:sc->_priv[LP_SC_TMP] offset:0u atIndex:4u];
                [enc setBuffer:sc->_istates offset:0u atIndex:5u];
                [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
                [enc setBytes:&P length:sizeof P atIndex:7u];
                [enc setBytes:&slot_rhs length:sizeof slot_rhs atIndex:8u];
                [enc setBytes:&chk0 length:sizeof chk0 atIndex:9u];
                disp_ind(enc, c->qp_aty_csr, sc->_priv[LP_SC_IND], 3u, 256u);
            }
        }

        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
        [enc setBuffer:pci_b offset:pci_o atIndex:1u];
        [enc setBuffer:pv_b offset:pv_o atIndex:2u];
        [enc setBuffer:atrp_b offset:atrp_o atIndex:3u];
        [enc setBuffer:atci_b offset:atci_o atIndex:4u];
        [enc setBuffer:atv_b offset:atv_o atIndex:5u];
        [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:6u];
        [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:7u];
        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:8u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:9u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:0u atIndex:10u];
        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:11u];
        [enc setBuffer:sc->_istates offset:0u atIndex:12u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:13u];
        [enc setBytes:&P length:sizeof P atIndex:14u];
        disp_ind(enc, c->qp_cg_init, sc->_priv[LP_SC_IND], 0u, 256u);

        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:0u];
        [enc setBuffer:sc->_istates offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_IND] offset:0u atIndex:2u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:3u];
        [enc setBytes:&P length:sizeof P atIndex:4u];
        disp_ind(enc, c->qp_cg_init_ctrl, sc->_priv[LP_SC_IND], 2u, 32u);

        if (nb > 1u) {
            [enc setBuffer:sc->_istates offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[LP_SC_IND] offset:0u atIndex:1u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:2u];
            [enc setBytes:&P length:sizeof P atIndex:3u];
            [enc setBytes:&chk1 length:sizeof chk1 atIndex:4u];
            disp_ind(enc, c->qp_sync_ind, sc->_priv[LP_SC_IND], 8u, 32u);
        }

        // Indirect-dispatch inner Jacobi-PCG loop (fused alpha & beta+p).
        for (uint32_t k = 0u; k < cg_max; k++) {
            const uint32_t cg_par = k & 1u;
            if (m > 0u) {
                [enc setBuffer:arp_b offset:arp_o atIndex:0u];
                [enc setBuffer:aci_b offset:aci_o atIndex:1u];
                [enc setBuffer:av_b offset:av_o atIndex:2u];
                [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:3u];
                [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:4u];
                [enc setBuffer:sc->_istates offset:0u atIndex:5u];
                [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
                [enc setBytes:&P length:sizeof P atIndex:7u];
                disp_ind(enc, c->qp_cg_ap, sc->_priv[LP_SC_IND], 5u, 256u);

                if (!has_at) {
                    [enc setBuffer:arp_b offset:arp_o atIndex:0u];
                    [enc setBuffer:aci_b offset:aci_o atIndex:1u];
                    [enc setBuffer:av_b offset:av_o atIndex:2u];
                    [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:3u];
                    [enc setBuffer:sc->_priv[LP_SC_TMP] offset:0u atIndex:4u];
                    [enc setBuffer:sc->_istates offset:0u atIndex:5u];
                    [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
                    [enc setBytes:&P length:sizeof P atIndex:7u];
                    [enc setBytes:&slot_rhs length:sizeof slot_rhs atIndex:8u];
                    [enc setBytes:&chk1 length:sizeof chk1 atIndex:9u];
                    disp_ind(enc, c->qp_aty_csr, sc->_priv[LP_SC_IND], 7u,
                             256u);
                }
            }

            [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
            [enc setBuffer:pci_b offset:pci_o atIndex:1u];
            [enc setBuffer:pv_b offset:pv_o atIndex:2u];
            [enc setBuffer:atrp_b offset:atrp_o atIndex:3u];
            [enc setBuffer:atci_b offset:atci_o atIndex:4u];
            [enc setBuffer:atv_b offset:atv_o atIndex:5u];
            [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:6u];
            [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:7u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:0u atIndex:8u];
            [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:9u];
            [enc setBuffer:sc->_istates offset:0u atIndex:10u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:11u];
            [enc setBytes:&P length:sizeof P atIndex:12u];
            disp_ind(enc, c->qp_cg_mv_dot, sc->_priv[LP_SC_IND], 4u, 256u);

            [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:2u];
            [enc setBuffer:sc->_istates offset:0u atIndex:3u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:4u];
            [enc setBytes:&P length:sizeof P atIndex:5u];
            [enc setBytes:&cg_par length:sizeof cg_par atIndex:6u];
            disp_ind(enc, c->qp_cg_xr, sc->_priv[LP_SC_IND], 4u, 256u);

            if (k + 1u < cg_max) {
                [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:0u];
                [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:1u];
                [enc setBuffer:sc->_istates offset:0u atIndex:2u];
                [enc setBuffer:sc->_priv[LP_SC_IND] offset:0u atIndex:3u];
                [enc setBuffer:sc->_gstate offset:0u atIndex:4u];
                [enc setBytes:&P length:sizeof P atIndex:5u];
                [enc setBytes:&cg_par length:sizeof cg_par atIndex:6u];
                disp_ind(enc, c->qp_cg_beta_p, sc->_priv[LP_SC_IND], 4u, 256u);

                if (nb > 1u) {
                    [enc setBuffer:sc->_istates offset:0u atIndex:0u];
                    [enc setBuffer:sc->_priv[LP_SC_IND] offset:0u atIndex:1u];
                    [enc setBuffer:sc->_gstate offset:0u atIndex:2u];
                    [enc setBytes:&P length:sizeof P atIndex:3u];
                    [enc setBytes:&chk1 length:sizeof chk1 atIndex:4u];
                    disp_ind(enc, c->qp_sync_ind, sc->_priv[LP_SC_IND], 9u,
                             32u);
                }
            }
        }

        // Over-relaxed ADMM updates.
        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:0u];
        [enc setBuffer:sc->_istates offset:0u atIndex:1u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:2u];
        [enc setBytes:&P length:sizeof P atIndex:3u];
        disp_ind(enc, c->qp_admm_x, sc->_priv[LP_SC_IND], 0u, 256u);

        if (m > 0u) {
            [enc setBuffer:arp_b offset:arp_o atIndex:0u];
            [enc setBuffer:aci_b offset:aci_o atIndex:1u];
            [enc setBuffer:av_b offset:av_o atIndex:2u];
            [enc setBuffer:l_b offset:l_o atIndex:3u];
            [enc setBuffer:u_b offset:u_o atIndex:4u];
            [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:5u];
            [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:6u];
            [enc setBuffer:sc->_istates offset:0u atIndex:7u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:8u];
            [enc setBytes:&P length:sizeof P atIndex:9u];
            disp_ind(enc, c->qp_admm_zy, sc->_priv[LP_SC_IND], 1u, 256u);
        }

        const int is_check = (it % check_iv == 0u) || (it == max_iters) ||
                             (m == 0u && !fixed_it);
        if (!is_check) continue;

        if (m > 0u) {
            [enc setBuffer:arp_b offset:arp_o atIndex:0u];
            [enc setBuffer:aci_b offset:aci_o atIndex:1u];
            [enc setBuffer:av_b offset:av_o atIndex:2u];
            [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:4u];
            [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:5u];
            [enc setBuffer:sc->_istates offset:0u atIndex:6u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:7u];
            [enc setBytes:&P length:sizeof P atIndex:8u];
            disp_ind(enc, c->qp_kkt_m, sc->_priv[LP_SC_IND], 1u, 256u);

            if (!has_at) {
                [enc setBuffer:arp_b offset:arp_o atIndex:0u];
                [enc setBuffer:aci_b offset:aci_o atIndex:1u];
                [enc setBuffer:av_b offset:av_o atIndex:2u];
                [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:3u];
                [enc setBuffer:sc->_priv[LP_SC_TMP] offset:0u atIndex:4u];
                [enc setBuffer:sc->_istates offset:0u atIndex:5u];
                [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
                [enc setBytes:&P length:sizeof P atIndex:7u];
                [enc setBytes:&slot_y length:sizeof slot_y atIndex:8u];
                [enc setBytes:&chk0 length:sizeof chk0 atIndex:9u];
                disp_ind(enc, c->qp_aty_csr, sc->_priv[LP_SC_IND], 3u, 256u);
            }
        }

        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
        [enc setBuffer:pci_b offset:pci_o atIndex:1u];
        [enc setBuffer:pv_b offset:pv_o atIndex:2u];
        [enc setBuffer:atrp_b offset:atrp_o atIndex:3u];
        [enc setBuffer:atci_b offset:atci_o atIndex:4u];
        [enc setBuffer:atv_b offset:atv_o atIndex:5u];
        [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:6u];
        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:7u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:8u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:0u atIndex:9u];
        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:10u];
        [enc setBuffer:sc->_istates offset:0u atIndex:11u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:12u];
        [enc setBytes:&P length:sizeof P atIndex:13u];
        disp_ind(enc, c->qp_kkt_n, sc->_priv[LP_SC_IND], 0u, 256u);

        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:0u];
        [enc setBuffer:sc->_istates offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_IND] offset:0u atIndex:2u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:3u];
        [enc setBytes:&P length:sizeof P atIndex:4u];
        disp_ind(enc, c->qp_kkt_ctrl, sc->_priv[LP_SC_IND], 2u, 32u);

        if (nb > 1u) {
            [enc setBuffer:sc->_istates offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[LP_SC_IND] offset:0u atIndex:1u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:2u];
            [enc setBytes:&P length:sizeof P atIndex:3u];
            [enc setBytes:&chk0 length:sizeof chk0 atIndex:4u];
            disp_ind(enc, c->qp_sync_ind, sc->_priv[LP_SC_IND], 8u, 32u);
        }
    }

    [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:1u];
    [enc setBuffer:call->buf[12] offset:call->off[12] atIndex:2u];
    [enc setBuffer:zio_b offset:zio_o atIndex:3u];
    [enc setBuffer:yio_b offset:yio_o atIndex:4u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:5u];
    [enc setBytes:&P length:sizeof P atIndex:6u];
    disp_2d_ntg(enc, c->qp_copy_out, ntg_n > ntg_m ? ntg_n : ntg_m, nb, 256u);

    enc_write_summary(enc, c, sc->_gstate, sc->_istates, sum_b, sum_off,
                      LP_OP_QP, n, nb);
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_socp(bm_gpu_lp *ctx, id<MTLCommandBuffer> cb,
                             BmLpScratch *sc, const lp_call *call,
                             id<MTLBuffer> sum_b, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    lp_gpu_cache *c = lazy_cache_get(ctx);
    const bm_lp_socp_desc *d = (const bm_lp_socp_desc *)call->desc;
    const uint32_t m = d->m, n = d->n, nnz = d->nnz, nc = d->n_cones;
    const uint32_t max_iters = d->max_iters > 0u ? d->max_iters : 500u;
    const uint32_t check_iv = d->check_interval > 0u ? d->check_interval : 32u;
    const uint32_t ntg_n = calc_red_ntg(n, LP_RED_MAX_TG_SINGLE);
    const uint32_t ntg_m = calc_red_ntg(m, LP_RED_MAX_TG_SINGLE);
    const uint32_t ntg_c = calc_red_ntg(nc, LP_RED_MAX_TG_SINGLE);
    const uint32_t red_stride = ntg_n > ntg_m ? ntg_n : ntg_m;

    // LP_SC_TMP layout: aty_cur[n], aty_avg[n], v_dual[m], s_cur_in[m],
    //                   s_cur_out[m], s_avg_in[m], s_avg_out[m]
    const size_t off_atya = (size_t)n * sizeof(float);
    const size_t off_vd = (size_t)(2u * n) * sizeof(float);
    const size_t off_sci = off_vd + (size_t)m * sizeof(float);
    const size_t off_sco = off_sci + (size_t)m * sizeof(float);
    const size_t off_sai = off_sco + (size_t)m * sizeof(float);
    const size_t off_sao = off_sai + (size_t)m * sizeof(float);
    const size_t off_xray = off_sao + (size_t)m * sizeof(float);
    const size_t tmp_bytes = off_xray + (size_t)n * sizeof(float);

    const uint32_t large_cap = nc > 0u ? nc : 1u;
    if (!ensure_shared(&sc->_gstate, ctx->dev, sizeof(gpu_lp_global)) ||
        !ensure_shared(&sc->_istates, ctx->dev, sizeof(gpu_lp_iter_state)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_X, 2u * (size_t)n * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_Y, 2u * (size_t)m * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_AX, 2u * (size_t)m * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_AVG,
                     (2u * (size_t)n + 3u * (size_t)m) * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_TMP, tmp_bytes) ||
        !ensure_priv(sc, ctx->dev, LP_SC_RED,
                     8u * (size_t)red_stride * 2u * sizeof(float)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_IND, 8u * 12u) ||
        !ensure_priv(sc, ctx->dev, LP_SC_LARGE,
                     (size_t)large_cap * sizeof(uint32_t)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_DUMMY_W, 64u)) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    const int has_at = (call->buf[3] != nil);
    id<MTLBuffer> aci_b = nnz > 0u ? call->buf[1] : c->ro_dummy;
    id<MTLBuffer> av_b = nnz > 0u ? call->buf[2] : c->ro_dummy;
    size_t aci_o = nnz > 0u ? call->off[1] : 0u;
    size_t av_o = nnz > 0u ? call->off[2] : 0u;
    id<MTLBuffer> atrp_b = has_at ? call->buf[3] : c->ro_dummy;
    id<MTLBuffer> atci_b = (has_at && nnz > 0u) ? call->buf[4] : c->ro_dummy;
    id<MTLBuffer> atv_b = (has_at && nnz > 0u) ? call->buf[5] : c->ro_dummy;
    size_t atrp_o = has_at ? call->off[3] : 0u;
    size_t atci_o = (has_at && nnz > 0u) ? call->off[4] : 0u;
    size_t atv_o = (has_at && nnz > 0u) ? call->off[5] : 0u;

    enc_init_global(enc, c, sc->_gstate);
    enc_val_csr(enc, c, call->buf[0], call->off[0], aci_b, aci_o, av_b, av_o, m,
                n, nnz, sc->_gstate);
    if (has_at) {
        enc_val_csr(enc, c, atrp_b, atrp_o, atci_b, atci_o, atv_b, atv_o, n, m,
                    nnz, sc->_gstate);
    }
    enc_val_f32(enc, c, call->buf[6], call->off[6], n, sc->_gstate);
    enc_val_f32(enc, c, call->buf[7], call->off[7], m, sc->_gstate);
    enc_val_f32(enc, c, call->buf[10], call->off[10], n, sc->_gstate);
    if (call->buf[11] != nil) {
        enc_val_f32(enc, c, call->buf[11], call->off[11], m, sc->_gstate);
    }
    if (call->buf[12] != nil) {
        enc_val_f32(enc, c, call->buf[12], call->off[12], m, sc->_gstate);
    }

    p_cone CP = {m, nc, 0u, nc, 0u, 0u, 0u, 0u, 0u, 0u, large_cap, 0u};
    [enc setBuffer:call->buf[8] offset:call->off[8] atIndex:0u];
    [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:1u];
    [enc setBuffer:sc->_priv[LP_SC_LARGE] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[LP_SC_IND] offset:0u atIndex:3u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:4u];
    [enc setBytes:&CP length:sizeof CP atIndex:5u];
    disp_1d(enc, c->cone_val_general, nc, 256u);

    if (d->init_step == 0.0f && nnz > 0u) {
        enc_power_iter(enc, c, call->buf[0], call->off[0], aci_b, aci_o, av_b,
                       av_o, has_at ? atrp_b : nil, atrp_o, atci_b, atci_o,
                       atv_b, atv_o, m, n, nnz, sc->_priv[LP_SC_X],
                       sc->_priv[LP_SC_Y], sc->_priv[LP_SC_RED], sc->_gstate);
    }

    if (!has_at) enc_zero_f32(enc, c, sc->_priv[LP_SC_TMP], 0u, 2u * n);

    p_socp P = {m,
                n,
                nnz,
                nc,
                has_at ? 1u : 0u,
                call->buf[11] != nil ? 1u : 0u,
                call->buf[12] != nil ? 1u : 0u,
                red_stride,
                ntg_n,
                ntg_m,
                ntg_c,
                0u,
                max_iters,
                check_iv,
                d->flags,
                large_cap,
                d->tol_primal > 0.0f ? d->tol_primal : 1.0e-4f,
                d->tol_dual > 0.0f ? d->tol_dual : 1.0e-4f,
                d->tol_gap > 0.0f ? d->tol_gap : 1.0e-4f,
                d->init_step,
                d->init_weight,
                0u,
                0u,
                0u};

    // Initialize y_buf[0] = Proj_{K*}(y_io) or 0.
    const uint32_t mode0 = 0u, mode1 = 1u, mode2 = 2u;
    if (call->buf[12] != nil) {
        [enc setBuffer:call->buf[8] offset:call->off[8] atIndex:0u];
        [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:1u];
        [enc setBuffer:call->buf[12] offset:call->off[12] atIndex:2u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:3u];
        [enc setBuffer:sc->_istates offset:0u atIndex:4u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:5u];
        [enc setBytes:&P length:sizeof P atIndex:6u];
        [enc setBytes:&mode2 length:sizeof mode2 atIndex:7u];
        disp_1d_ntg(enc, c->socp_proj_small, ntg_c, 256u);

        [enc setBuffer:sc->_priv[LP_SC_IND] offset:0u atIndex:0u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:1u];
        [enc setBytes:&CP length:sizeof CP atIndex:2u];
        [enc setComputePipelineState:c->cone_arm_large];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        [enc setBuffer:call->buf[8] offset:call->off[8] atIndex:0u];
        [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_LARGE] offset:0u atIndex:2u];
        [enc setBuffer:call->buf[12] offset:call->off[12] atIndex:3u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:4u];
        [enc setBuffer:sc->_istates offset:0u atIndex:5u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
        [enc setBytes:&P length:sizeof P atIndex:7u];
        [enc setBytes:&mode2 length:sizeof mode2 atIndex:8u];
        disp_ind(enc, c->socp_proj_large, sc->_priv[LP_SC_IND], 0u, 256u);
    } else {
        enc_zero_f32(enc, c, sc->_priv[LP_SC_Y], 0u, m);
    }

    [enc setBuffer:call->buf[6] offset:call->off[6] atIndex:0u];
    [enc setBuffer:call->buf[10] offset:call->off[10] atIndex:1u];
    [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:3u];
    [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:4u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:5u];
    [enc setBytes:&P length:sizeof P atIndex:6u];
    disp_1d_ntg(enc, c->socp_init_n, ntg_n, 256u);

    [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
    [enc setBuffer:aci_b offset:aci_o atIndex:1u];
    [enc setBuffer:av_b offset:av_o atIndex:2u];
    [enc setBuffer:call->buf[7] offset:call->off[7] atIndex:3u];
    [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:4u];
    [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:5u];
    [enc setBuffer:sc->_priv[LP_SC_AX] offset:0u atIndex:6u];
    [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:7u];
    [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:8u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:9u];
    [enc setBytes:&P length:sizeof P atIndex:10u];
    disp_1d_ntg(enc, c->socp_init_m, ntg_m, 256u);

    [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:0u];
    [enc setBuffer:sc->_istates offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[LP_SC_IND] offset:0u atIndex:2u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:3u];
    [enc setBytes:&P length:sizeof P atIndex:4u];
    disp_1d_ntg(enc, c->socp_init_ctrl, 1u, 32u);

    const int no_infeas = (d->flags & BM_LP_SOCP_NO_INFEAS_CHECK) != 0u;

    for (uint32_t it = 1u; it <= max_iters; it++) {
        P.iter = it;
        if (!has_at) {
            p_pdlp P_sc = {m, n, nnz, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                           0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                           0u, 0u};
            [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
            [enc setBuffer:aci_b offset:aci_o atIndex:1u];
            [enc setBuffer:av_b offset:av_o atIndex:2u];
            [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:0u atIndex:4u];
            [enc setBuffer:sc->_istates offset:0u atIndex:5u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
            [enc setBytes:&P_sc length:sizeof P_sc atIndex:7u];
            disp_ind(enc, c->pdlp_aty_csr, sc->_priv[LP_SC_IND], 3u, 256u);
        }

        [enc setBuffer:atrp_b offset:atrp_o atIndex:0u];
        [enc setBuffer:atci_b offset:atci_o atIndex:1u];
        [enc setBuffer:atv_b offset:atv_o atIndex:2u];
        [enc setBuffer:call->buf[6] offset:call->off[6] atIndex:3u];
        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:5u];
        [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:0u atIndex:7u];
        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:8u];
        [enc setBuffer:sc->_istates offset:0u atIndex:9u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:10u];
        [enc setBytes:&P length:sizeof P atIndex:11u];
        disp_ind(enc, c->socp_primal, sc->_priv[LP_SC_IND], 0u, 256u);

        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
        [enc setBuffer:aci_b offset:aci_o atIndex:1u];
        [enc setBuffer:av_b offset:av_o atIndex:2u];
        [enc setBuffer:call->buf[7] offset:call->off[7] atIndex:3u];
        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:5u];
        [enc setBuffer:sc->_priv[LP_SC_AX] offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:7u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_vd atIndex:8u];
        [enc setBuffer:sc->_istates offset:0u atIndex:9u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:10u];
        [enc setBytes:&P length:sizeof P atIndex:11u];
        disp_ind(enc, c->socp_dual_ax, sc->_priv[LP_SC_IND], 1u, 256u);

        [enc setBuffer:call->buf[8] offset:call->off[8] atIndex:0u];
        [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_vd atIndex:2u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:3u];
        [enc setBuffer:sc->_istates offset:0u atIndex:4u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:5u];
        [enc setBytes:&P length:sizeof P atIndex:6u];
        [enc setBytes:&mode0 length:sizeof mode0 atIndex:7u];
        disp_ind(enc, c->socp_proj_small, sc->_priv[LP_SC_IND], 4u, 256u);

        [enc setBuffer:call->buf[8] offset:call->off[8] atIndex:0u];
        [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_LARGE] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_vd atIndex:3u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:4u];
        [enc setBuffer:sc->_istates offset:0u atIndex:5u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
        [enc setBytes:&P length:sizeof P atIndex:7u];
        [enc setBytes:&mode0 length:sizeof mode0 atIndex:8u];
        disp_ind(enc, c->socp_proj_large, sc->_priv[LP_SC_IND], 5u, 256u);

        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[LP_SC_AX] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:2u];
        [enc setBuffer:sc->_istates offset:0u atIndex:3u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:4u];
        [enc setBytes:&P length:sizeof P atIndex:5u];
        disp_ind(enc, c->socp_dual_red, sc->_priv[LP_SC_IND], 1u, 256u);

        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:0u];
        [enc setBuffer:sc->_istates offset:0u atIndex:1u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:2u];
        [enc setBytes:&P length:sizeof P atIndex:3u];
        disp_ind(enc, c->socp_step_ctrl, sc->_priv[LP_SC_IND], 2u, 32u);

        if ((it % check_iv != 0u) && (it != max_iters)) continue;

        uint32_t max_slot = (ntg_n >= ntg_m) ? 0u : 1u;
        [enc setBuffer:call->buf[7] offset:call->off[7] atIndex:0u];
        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[LP_SC_AX] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sci atIndex:5u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sai atIndex:6u];
        [enc setBuffer:sc->_istates offset:0u atIndex:7u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:8u];
        [enc setBytes:&P length:sizeof P atIndex:9u];
        disp_ind(enc, c->socp_kkt_prep, sc->_priv[LP_SC_IND], max_slot, 256u);

        // Project s_cur_in -> s_cur_out and s_avg_in -> s_avg_out onto K.
        [enc setBuffer:call->buf[8] offset:call->off[8] atIndex:0u];
        [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sci atIndex:2u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sco atIndex:3u];
        [enc setBuffer:sc->_istates offset:0u atIndex:4u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:5u];
        [enc setBytes:&P length:sizeof P atIndex:6u];
        [enc setBytes:&mode1 length:sizeof mode1 atIndex:7u];
        disp_ind(enc, c->socp_proj_small, sc->_priv[LP_SC_IND], 4u, 256u);

        [enc setBuffer:call->buf[8] offset:call->off[8] atIndex:0u];
        [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_LARGE] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sci atIndex:3u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sco atIndex:4u];
        [enc setBuffer:sc->_istates offset:0u atIndex:5u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
        [enc setBytes:&P length:sizeof P atIndex:7u];
        [enc setBytes:&mode1 length:sizeof mode1 atIndex:8u];
        disp_ind(enc, c->socp_proj_large, sc->_priv[LP_SC_IND], 5u, 256u);

        [enc setBuffer:call->buf[8] offset:call->off[8] atIndex:0u];
        [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sai atIndex:2u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sao atIndex:3u];
        [enc setBuffer:sc->_istates offset:0u atIndex:4u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:5u];
        [enc setBytes:&P length:sizeof P atIndex:6u];
        [enc setBytes:&mode1 length:sizeof mode1 atIndex:7u];
        disp_ind(enc, c->socp_proj_small, sc->_priv[LP_SC_IND], 4u, 256u);

        [enc setBuffer:call->buf[8] offset:call->off[8] atIndex:0u];
        [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_LARGE] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sai atIndex:3u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sao atIndex:4u];
        [enc setBuffer:sc->_istates offset:0u atIndex:5u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
        [enc setBytes:&P length:sizeof P atIndex:7u];
        [enc setBytes:&mode1 length:sizeof mode1 atIndex:8u];
        disp_ind(enc, c->socp_proj_large, sc->_priv[LP_SC_IND], 5u, 256u);

        [enc setBuffer:call->buf[7] offset:call->off[7] atIndex:0u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_AX] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sco atIndex:4u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sao atIndex:5u];
        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:6u];
        [enc setBuffer:sc->_istates offset:0u atIndex:7u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:8u];
        [enc setBytes:&P length:sizeof P atIndex:9u];
        disp_ind(enc, c->socp_kkt_m, sc->_priv[LP_SC_IND], 1u, 256u);

        if (!has_at) {
            p_pdlp P_sc = {m, n, nnz, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                           0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                           0u, 0u};
            [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
            [enc setBuffer:aci_b offset:aci_o atIndex:1u];
            [enc setBuffer:av_b offset:av_o atIndex:2u];
            [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:0u atIndex:4u];
            [enc setBuffer:sc->_istates offset:0u atIndex:5u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
            [enc setBytes:&P_sc length:sizeof P_sc atIndex:7u];
            disp_ind(enc, c->pdlp_aty_csr, sc->_priv[LP_SC_IND], 3u, 256u);

            [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
            [enc setBuffer:aci_b offset:aci_o atIndex:1u];
            [enc setBuffer:av_b offset:av_o atIndex:2u];
            [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_atya atIndex:4u];
            [enc setBuffer:sc->_istates offset:0u atIndex:5u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
            [enc setBytes:&P_sc length:sizeof P_sc atIndex:7u];
            disp_ind(enc, c->pdlp_kkt_aty_avg_csr, sc->_priv[LP_SC_IND], 3u,
                     256u);
        }

        [enc setBuffer:atrp_b offset:atrp_o atIndex:0u];
        [enc setBuffer:atci_b offset:atci_o atIndex:1u];
        [enc setBuffer:atv_b offset:atv_o atIndex:2u];
        [enc setBuffer:call->buf[6] offset:call->off[6] atIndex:3u];
        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:5u];
        [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:0u atIndex:7u];
        [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_atya atIndex:8u];
        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:9u];
        [enc setBuffer:sc->_istates offset:0u atIndex:10u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:11u];
        [enc setBytes:&P length:sizeof P atIndex:12u];
        disp_ind(enc, c->socp_kkt_n, sc->_priv[LP_SC_IND], 0u, 256u);

        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:0u];
        [enc setBuffer:sc->_istates offset:0u atIndex:1u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:2u];
        [enc setBytes:&P length:sizeof P atIndex:3u];
        disp_ind(enc, c->socp_kkt_ctrl, sc->_priv[LP_SC_IND], 2u, 32u);

        if (!no_infeas && it >= 2u * check_iv) {
            // x_ray -> TMP[off_xray], y_ray -> TMP[off_sci], v_proj -> TMP[off_sco],
            // neg_ax -> TMP[off_sai], neg_ax_proj -> TMP[off_sao], atv_ray -> TMP[off_atya].
            [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_xray atIndex:3u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sci atIndex:4u];
            [enc setBuffer:sc->_istates offset:0u atIndex:5u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
            [enc setBytes:&P length:sizeof P atIndex:7u];
            disp_ind(enc, c->socp_infeas_prep, sc->_priv[LP_SC_IND], max_slot,
                     256u);

            [enc setBuffer:call->buf[8] offset:call->off[8] atIndex:0u];
            [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:1u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sci atIndex:2u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sco atIndex:3u];
            [enc setBuffer:sc->_istates offset:0u atIndex:4u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:5u];
            [enc setBytes:&P length:sizeof P atIndex:6u];
            [enc setBytes:&mode2 length:sizeof mode2 atIndex:7u];
            disp_ind(enc, c->socp_proj_small, sc->_priv[LP_SC_IND], 4u, 256u);

            [enc setBuffer:call->buf[8] offset:call->off[8] atIndex:0u];
            [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:1u];
            [enc setBuffer:sc->_priv[LP_SC_LARGE] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sci atIndex:3u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sco atIndex:4u];
            [enc setBuffer:sc->_istates offset:0u atIndex:5u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
            [enc setBytes:&P length:sizeof P atIndex:7u];
            [enc setBytes:&mode2 length:sizeof mode2 atIndex:8u];
            disp_ind(enc, c->socp_proj_large, sc->_priv[LP_SC_IND], 5u, 256u);

            if (!has_at) {
                [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
                [enc setBuffer:aci_b offset:aci_o atIndex:1u];
                [enc setBuffer:av_b offset:av_o atIndex:2u];
                [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sco atIndex:3u];
                [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_atya atIndex:4u];
                [enc setBuffer:sc->_gstate offset:0u atIndex:5u];
                [enc setBytes:&m length:sizeof m atIndex:6u];
                [enc setBytes:&n length:sizeof n atIndex:7u];
                disp_ind(enc, c->csr_aty_scatter, sc->_priv[LP_SC_IND], 3u,
                         256u);
            }

            [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
            [enc setBuffer:aci_b offset:aci_o atIndex:1u];
            [enc setBuffer:av_b offset:av_o atIndex:2u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_xray atIndex:3u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sco atIndex:4u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sai atIndex:5u];
            [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:6u];
            [enc setBuffer:sc->_istates offset:0u atIndex:7u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:8u];
            [enc setBytes:&P length:sizeof P atIndex:9u];
            disp_ind(enc, c->socp_infeas_eval1, sc->_priv[LP_SC_IND], max_slot,
                     256u);

            [enc setBuffer:call->buf[8] offset:call->off[8] atIndex:0u];
            [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:1u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sai atIndex:2u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sao atIndex:3u];
            [enc setBuffer:sc->_istates offset:0u atIndex:4u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:5u];
            [enc setBytes:&P length:sizeof P atIndex:6u];
            [enc setBytes:&mode1 length:sizeof mode1 atIndex:7u];
            disp_ind(enc, c->socp_proj_small, sc->_priv[LP_SC_IND], 4u, 256u);

            [enc setBuffer:call->buf[8] offset:call->off[8] atIndex:0u];
            [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:1u];
            [enc setBuffer:sc->_priv[LP_SC_LARGE] offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sai atIndex:3u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sao atIndex:4u];
            [enc setBuffer:sc->_istates offset:0u atIndex:5u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
            [enc setBytes:&P length:sizeof P atIndex:7u];
            [enc setBytes:&mode1 length:sizeof mode1 atIndex:8u];
            disp_ind(enc, c->socp_proj_large, sc->_priv[LP_SC_IND], 5u, 256u);

            [enc setBuffer:atrp_b offset:atrp_o atIndex:0u];
            [enc setBuffer:atci_b offset:atci_o atIndex:1u];
            [enc setBuffer:atv_b offset:atv_o atIndex:2u];
            [enc setBuffer:call->buf[6] offset:call->off[6] atIndex:3u];
            [enc setBuffer:call->buf[7] offset:call->off[7] atIndex:4u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_xray atIndex:5u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sco atIndex:6u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sai atIndex:7u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sao atIndex:8u];
            [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_atya atIndex:9u];
            [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:10u];
            [enc setBuffer:sc->_istates offset:0u atIndex:11u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:12u];
            [enc setBytes:&P length:sizeof P atIndex:13u];
            disp_ind(enc, c->socp_infeas_eval2, sc->_priv[LP_SC_IND], max_slot,
                     256u);

            [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:0u];
            [enc setBuffer:sc->_istates offset:0u atIndex:1u];
            [enc setBuffer:sc->_gstate offset:0u atIndex:2u];
            [enc setBytes:&P length:sizeof P atIndex:3u];
            disp_ind(enc, c->socp_infeas_ctrl, sc->_priv[LP_SC_IND], 2u, 32u);
        }

        [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:2u];
        [enc setBuffer:sc->_istates offset:0u atIndex:3u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:4u];
        [enc setBytes:&P length:sizeof P atIndex:5u];
        disp_ind(enc, c->socp_apply_rst_n, sc->_priv[LP_SC_IND], 0u, 256u);

        [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[LP_SC_AX] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_AVG] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:3u];
        [enc setBuffer:sc->_istates offset:0u atIndex:4u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:5u];
        [enc setBytes:&P length:sizeof P atIndex:6u];
        disp_ind(enc, c->socp_apply_rst_m, sc->_priv[LP_SC_IND], 1u, 256u);

        [enc setBuffer:sc->_priv[LP_SC_RED] offset:0u atIndex:0u];
        [enc setBuffer:sc->_istates offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[LP_SC_IND] offset:0u atIndex:2u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:3u];
        [enc setBytes:&P length:sizeof P atIndex:4u];
        disp_ind(enc, c->socp_finish_rst, sc->_priv[LP_SC_IND], 2u, 32u);
    }

    // Recompute exact final s = Proj_K(b - A * x_cur) and copy outputs.
    [enc setBuffer:call->buf[7] offset:call->off[7] atIndex:0u];
    [enc setBuffer:sc->_priv[LP_SC_AX] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sci atIndex:2u];
    [enc setBuffer:sc->_istates offset:0u atIndex:3u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:4u];
    [enc setBytes:&P length:sizeof P atIndex:5u];
    disp_1d_ntg(enc, c->socp_prep_final_s, ntg_m, 256u);

    [enc setBuffer:call->buf[8] offset:call->off[8] atIndex:0u];
    [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:1u];
    [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sci atIndex:2u];
    [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sco atIndex:3u];
    [enc setBuffer:sc->_istates offset:0u atIndex:4u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:5u];
    [enc setBytes:&P length:sizeof P atIndex:6u];
    [enc setBytes:&mode1 length:sizeof mode1 atIndex:7u];
    disp_1d_ntg(enc, c->socp_proj_small, ntg_c, 256u);

    [enc setBuffer:sc->_priv[LP_SC_IND] offset:0u atIndex:0u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:1u];
    [enc setBytes:&CP length:sizeof CP atIndex:2u];
    [enc setComputePipelineState:c->cone_arm_large];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    [enc setBuffer:call->buf[8] offset:call->off[8] atIndex:0u];
    [enc setBuffer:call->buf[9] offset:call->off[9] atIndex:1u];
    [enc setBuffer:sc->_priv[LP_SC_LARGE] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sci atIndex:3u];
    [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sco atIndex:4u];
    [enc setBuffer:sc->_istates offset:0u atIndex:5u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:6u];
    [enc setBytes:&P length:sizeof P atIndex:7u];
    [enc setBytes:&mode1 length:sizeof mode1 atIndex:8u];
    disp_ind(enc, c->socp_proj_large, sc->_priv[LP_SC_IND], 0u, 256u);

    id<MTLBuffer> sio_b =
        call->buf[11] ? call->buf[11] : sc->_priv[LP_SC_DUMMY_W];
    id<MTLBuffer> yio_b =
        call->buf[12] ? call->buf[12] : sc->_priv[LP_SC_DUMMY_W];
    [enc setBuffer:sc->_priv[LP_SC_X] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[LP_SC_TMP] offset:off_sco atIndex:1u];
    [enc setBuffer:sc->_priv[LP_SC_Y] offset:0u atIndex:2u];
    [enc setBuffer:call->buf[10] offset:call->off[10] atIndex:3u];
    [enc setBuffer:sio_b offset:(call->buf[11] ? call->off[11] : 0u) atIndex:4u];
    [enc setBuffer:yio_b offset:(call->buf[12] ? call->off[12] : 0u) atIndex:5u];
    [enc setBuffer:sc->_istates offset:0u atIndex:6u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:7u];
    [enc setBytes:&P length:sizeof P atIndex:8u];
    disp_1d_ntg(enc, c->socp_copy_out, ntg_n > ntg_m ? ntg_n : ntg_m, 256u);

    enc_write_summary(enc, c, sc->_gstate, sc->_istates, sum_b, sum_off,
                      LP_OP_SOCP, n, 1u);
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_op(bm_gpu_lp *ctx, id<MTLCommandBuffer> cb,
                           BmLpScratch *sc, const lp_call *call,
                           uint32_t gpu_items, uint32_t gpu_elems,
                           int need_stats, id<MTLBuffer> sum_b, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = check_op_psos(lazy_cache_get(ctx), call->op);
    if (st != BM_OK) return st;
    switch (call->op) {
    case LP_OP_EQUIL:
        return encode_equil(ctx, cb, sc, call, need_stats, sum_b, sum_off);
    case LP_OP_CONE:
        return encode_cone(ctx, cb, sc, call, gpu_items, gpu_elems, need_stats,
                           sum_b, sum_off);
    case LP_OP_PDLP:
        return encode_pdlp(ctx, cb, sc, call, gpu_items, sum_b, sum_off);
    case LP_OP_QP:
        return encode_qp(ctx, cb, sc, call, gpu_items, sum_b, sum_off);
    default:
        return encode_socp(ctx, cb, sc, call, sum_b, sum_off);
    }
}

// ---------------------------------------------------------------------------
// Adaptive Whole-Machine BM_LP_HETERO Engine
// ---------------------------------------------------------------------------

static int call_supports_hetero_split(const lp_call *c)
{
    if (c->op == LP_OP_CONE) {
        const bm_lp_cone_desc *d = (const bm_lp_cone_desc *)c->desc;
        return d->n_cones >= 2u;
    }
    if (c->op == LP_OP_EQUIL) {
        const bm_lp_equilibrate_desc *d =
            (const bm_lp_equilibrate_desc *)c->desc;
        return d->m >= 64u;
    }
    if (c->op == LP_OP_PDLP) {
        const bm_lp_pdlp_desc *d = (const bm_lp_pdlp_desc *)c->desc;
        return d->n_batch >= 2u;
    }
    if (c->op == LP_OP_QP) {
        const bm_lp_qp_desc *d = (const bm_lp_qp_desc *)c->desc;
        return d->n_batch >= 2u;
    }
    return 0;
}

static uint64_t call_shape_key(const lp_call *call)
{
    uint64_t h = (uint64_t)call->op + 0x9e3779b97f4a7c15ull;
    switch (call->op) {
    case LP_OP_EQUIL: {
        const bm_lp_equilibrate_desc *d =
            (const bm_lp_equilibrate_desc *)call->desc;
        h = mix_key(h, ((uint64_t)d->m << 32) | d->n);
        h = mix_key(h, ((uint64_t)d->nnz << 32) | d->ruiz_iters);
        h = mix_key(h, ((uint64_t)d->pock_chambolle << 32) | d->flags);
        h = mix_key(h, call->buf[5] != nil ? 1ull : 0ull);
        break;
    }
    case LP_OP_CONE: {
        const bm_lp_cone_desc *d = (const bm_lp_cone_desc *)call->desc;
        h = mix_key(h, ((uint64_t)d->n << 32) | d->n_cones);
        h = mix_key(h, ((uint64_t)d->uniform_dim << 32) |
                           (uint64_t)d->uniform_type);
        h = mix_key(h, (call->buf[3] != nil ? 1ull : 0ull) |
                           (call->buf[4] != nil ? 2ull : 0ull));
        break;
    }
    case LP_OP_PDLP: {
        const bm_lp_pdlp_desc *d = (const bm_lp_pdlp_desc *)call->desc;
        h = mix_key(h, ((uint64_t)d->m << 32) | d->n);
        h = mix_key(h, ((uint64_t)d->nnz << 32) | d->n_batch);
        h = mix_key(h, ((uint64_t)d->max_iters << 32) | d->check_interval);
        h = mix_key(h, ((uint64_t)d->flags << 32) |
                           (call->buf[3] != nil ? 1ull : 0ull));
        h = mix_key(h, (f32_bits(d->tol_primal) << 32) | f32_bits(d->tol_dual));
        break;
    }
    case LP_OP_QP: {
        const bm_lp_qp_desc *d = (const bm_lp_qp_desc *)call->desc;
        h = mix_key(h, ((uint64_t)d->m << 32) | d->n);
        h = mix_key(h, ((uint64_t)d->p_nnz << 32) | d->a_nnz);
        h = mix_key(h, ((uint64_t)d->n_batch << 32) | d->max_iters);
        h = mix_key(h, ((uint64_t)d->cg_max_iters << 32) | d->flags);
        h = mix_key(h, call->buf[6] != nil ? 1ull : 0ull);
        break;
    }
    default:
        h = mix_key(h, call->total_items);
        break;
    }
    return finish_key(h);
}

static double call_item_work(const lp_call *call)
{
    switch (call->op) {
    case LP_OP_EQUIL: {
        const bm_lp_equilibrate_desc *d =
            (const bm_lp_equilibrate_desc *)call->desc;
        uint32_t it = (d->ruiz_iters == 0u &&
                       (d->flags & BM_LP_EQUIL_ZERO_RUIZ) == 0u)
                          ? 10u
                          : d->ruiz_iters;
        double avg_r = d->m > 0u ? (double)d->nnz / (double)d->m : 1.0;
        return (avg_r * 4.0 + 4.0) * (double)(it + d->pock_chambolle + 1u);
    }
    case LP_OP_CONE: {
        const bm_lp_cone_desc *d = (const bm_lp_cone_desc *)call->desc;
        double avg_d = d->n_cones > 0u ? (double)d->n / (double)d->n_cones : 1.0;
        return avg_d * 6.0;
    }
    case LP_OP_PDLP: {
        const bm_lp_pdlp_desc *d = (const bm_lp_pdlp_desc *)call->desc;
        uint32_t it = d->max_iters > 0u ? d->max_iters : 500u;
        return ((double)d->nnz * 4.0 + (double)(d->n + d->m) * 8.0) *
               (double)it;
    }
    case LP_OP_QP: {
        const bm_lp_qp_desc *d = (const bm_lp_qp_desc *)call->desc;
        uint32_t it = d->max_iters > 0u ? d->max_iters : 200u;
        uint32_t cg = d->cg_max_iters > 0u ? d->cg_max_iters : 20u;
        return ((double)(d->p_nnz + 2u * d->a_nnz) * (double)cg +
                (double)(d->n + d->m) * 10.0) *
               (double)it;
    }
    default: {
        const bm_lp_socp_desc *d = (const bm_lp_socp_desc *)call->desc;
        uint32_t it = d->max_iters > 0u ? d->max_iters : 500u;
        return (((double)d->nnz * 4.0 + (double)(d->n + d->m) * 10.0) *
                (double)it) /
               (double)(d->n_cones > 0u ? d->n_cones : 1u);
    }
    }
}

static uint32_t choose_step_split(uint32_t total, double frac, uint64_t step,
                                  int pinned_user)
{
    if (total == 0u || step == 0ull || step >= (uint64_t)total) return total;
    if (!pinned_user) {
        if (frac <= 0.0) return 0u;
        if (frac >= 1.0) return total;
    }
    uint64_t g = (uint64_t)llround(frac * (double)total);
    g = ((g + step / 2ull) / step) * step;
    if (g < step) g = step;
    if (g > (uint64_t)total - step) g = ((uint64_t)total / step - 1ull) * step;
    if (g == 0ull || g >= (uint64_t)total) {
        return pinned_user ? (uint32_t)step : total;
    }
    return (uint32_t)g;
}

static double hetero_choose_frac(bm_gpu_lp *ctx, int op, uint64_t key,
                                 double total_work, double default_frac)
{
    if (ctx->user_split_frac > 0.0f) return (double)ctx->user_split_frac;
    lp_hetero_state *tr = &ctx->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = default_frac;
    }
    if (tr->calls < LP_HETERO_CAL_CALLS) return tr->gpu_frac;
    if (tr->recal != 0u) {
        double probe = tr->gpu_frac;
        if (probe < LP_HETERO_MIN_FRAC) probe = LP_HETERO_MIN_FRAC;
        if (probe > LP_HETERO_MAX_FRAC) probe = LP_HETERO_MAX_FRAC;
        return probe;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double denom = 1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate;
        double f = (total_work / tr->cpu_rate - tr->gpu_launch_ns) /
                   (total_work * denom);
        if (f <= 0.08) return 0.0;
        if (f >= 0.96) return 1.0;
        if (f < LP_HETERO_MIN_FRAC) f = LP_HETERO_MIN_FRAC;
        if (f > LP_HETERO_MAX_FRAC) f = LP_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) > LP_HETERO_HYSTERESIS) tr->gpu_frac = f;
        return tr->gpu_frac;
    }
    return tr->gpu_frac;
}

static int want_hetero_cal_wait(const bm_gpu_lp *ctx, int op, uint64_t key)
{
    if (ctx->user_split_frac > 0.0f) return 0;
    const lp_hetero_state *tr = &ctx->hetero[op];
    return tr->key != key || tr->calls < LP_HETERO_CAL_CALLS || tr->recal != 0u;
}

static uint64_t measure_gpu_launch_ns(uint64_t wall_ns, uint64_t gpu_ns,
                                      uint64_t cpu_ns)
{
    uint64_t oh = 0ull;
    if (wall_ns > gpu_ns && wall_ns > cpu_ns) oh = wall_ns - gpu_ns;
    if (oh > LP_HETERO_OH_CAP_NS) oh = LP_HETERO_OH_CAP_NS;
    return oh;
}

static void hetero_record(bm_gpu_lp *ctx, int op, uint64_t key, double gpu_work,
                          double cpu_work, uint64_t gpu_ns, uint64_t cpu_ns,
                          uint64_t launch_ns, int used_wait_ts, int path,
                          uint64_t wall_ns)
{
    if (ctx->user_split_frac > 0.0f) return;
    lp_hetero_state *tr = &ctx->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = 0.72;
    }
    if (used_wait_ts) {
        if (gpu_work > 0.0 && gpu_ns > 0ull) {
            double r = gpu_work / (double)gpu_ns;
            if (tr->gpu_rate <= 0.0 ||
                r > tr->gpu_rate * LP_HETERO_SNAP_RATIO) {
                tr->gpu_rate = r;
            } else {
                tr->gpu_rate = (1.0 - LP_HETERO_RATE_WEIGHT) * tr->gpu_rate +
                               LP_HETERO_RATE_WEIGHT * r;
            }
        }
        if (cpu_work > 0.0 && cpu_ns > 0ull) {
            double r = cpu_work / (double)cpu_ns;
            if (tr->cpu_rate <= 0.0 ||
                r > tr->cpu_rate * LP_HETERO_SNAP_RATIO) {
                tr->cpu_rate = r;
            } else {
                tr->cpu_rate = (1.0 - LP_HETERO_RATE_WEIGHT) * tr->cpu_rate +
                               LP_HETERO_RATE_WEIGHT * r;
            }
        }
        if (gpu_ns > 0ull) {
            double l = (double)launch_ns;
            if (tr->gpu_launch_ns <= 0.0 ||
                l < tr->gpu_launch_ns / LP_HETERO_SNAP_RATIO) {
                tr->gpu_launch_ns = l;
            } else {
                tr->gpu_launch_ns = 0.7 * tr->gpu_launch_ns + 0.3 * l;
            }
        }
    }
    if (wall_ns > 0ull && path >= 0 && path < 3) {
        double w = (double)wall_ns;
        tr->wall_ns[path] =
            tr->wall_ns[path] <= 0.0 ? w : (0.7 * tr->wall_ns[path] + 0.3 * w);
    }
    tr->calls += 1u;
    tr->recal = ((tr->calls & 63u) == 0u) ? 1u : 0u;
}

// ---------------------------------------------------------------------------
// Info Extraction & Pure-GPU Finiteness Parity
// ---------------------------------------------------------------------------

static bm_status fill_info_from_state(int op, const gpu_lp_global *g,
                                      const gpu_lp_iter_state *sts,
                                      uint32_t nb, double gpu_ns, void *info)
{
    if (info == NULL) return BM_OK;
    if (!isfinite(gpu_ns)) return BM_ERR_NONFINITE;
    switch (op) {
    case LP_OP_EQUIL: {
        bm_lp_equilibrate_info *o = (bm_lp_equilibrate_info *)info;
        double i_min = (double)state_f32(g->min_bits[0]);
        double i_max = (double)state_f32(g->max_bits[0]);
        double r_min = (double)state_f32(g->min_bits[1]);
        double r_max = (double)state_f32(g->max_bits[1]);
        double c_min = (double)state_f32(g->min_bits[2]);
        double c_max = (double)state_f32(g->max_bits[2]);
        double min_dr = (double)state_f32(g->min_bits[3]);
        double max_dr = (double)state_f32(g->sum_bits[0]);
        double min_dc = (double)state_f32(g->sum_bits[1]);
        double max_dc = (double)state_f32(g->scale_bits[0]);
        double ir =
            (i_max > 0.0 && i_min > 0.0 && i_min < 0.5 * FLT_MAX) ? (i_max / i_min) : 1.0;
        double rr =
            (r_max > 0.0 && r_min > 0.0 && r_min < 0.5 * FLT_MAX) ? (r_max / r_min) : 1.0;
        double cr =
            (c_max > 0.0 && c_min > 0.0 && c_min < 0.5 * FLT_MAX) ? (c_max / c_min) : 1.0;
        if (!isfinite(ir) || !isfinite(rr) || !isfinite(cr) ||
            !isfinite(min_dr) || !isfinite(max_dr) || !isfinite(min_dc) ||
            !isfinite(max_dc)) {
            return BM_ERR_NONFINITE;
        }
        o->init_row_ratio = ir;
        o->final_row_ratio = rr;
        o->final_col_ratio = cr;
        o->min_dr = min_dr;
        o->max_dr = max_dr;
        o->min_dc = min_dc;
        o->max_dc = max_dc;
        o->gpu_ns = gpu_ns;
        return BM_OK;
    }
    case LP_OP_CONE: {
        bm_lp_cone_info *o = (bm_lp_cone_info *)info;
        double mx = (double)state_f32(g->max_bits[0]);
        double s0 = (double)state_f32(g->scale_bits[0]);
        double q0 = (double)state_f32(g->sum_bits[0]);
        double s1 = (double)state_f32(g->scale_bits[1]);
        double q1 = (double)state_f32(g->sum_bits[1]);
        double l2 = (s0 > 0.0 && q0 > 0.0) ? (s0 * sqrt(q0)) : 0.0;
        double l2d = (s1 > 0.0 && q1 > 0.0) ? (s1 * sqrt(q1)) : 0.0;
        if (!isfinite(mx) || !isfinite(l2) || !isfinite(l2d)) {
            return BM_ERR_NONFINITE;
        }
        o->max_abs_out = mx;
        o->l2_out = l2;
        o->l2_diff = l2d;
        o->gpu_ns = gpu_ns;
        return BM_OK;
    }
    case LP_OP_PDLP: {
        bm_lp_pdlp_info *o = (bm_lp_pdlp_info *)info;
        uint32_t max_it = 0u, conv = 0u, rst = 0u;
        bm_lp_solve_status wst = BM_LP_STATUS_OPTIMAL;
        double rp = 0.0, rd = 0.0, rg = 0.0;
        for (uint32_t b = 0u; b < nb; b++) {
            const gpu_lp_iter_state *s = &sts[b];
            if (s->iters > max_it) max_it = s->iters;
            if (s->status == BM_LP_STATUS_OPTIMAL) conv++;
            else if (wst == BM_LP_STATUS_OPTIMAL) {
                wst = (bm_lp_solve_status)s->status;
            }
            rst += s->restarts;
            if ((double)s->rel_p > rp) rp = (double)s->rel_p;
            if ((double)s->rel_d > rd) rd = (double)s->rel_d;
            if ((double)s->rel_gap > rg) rg = (double)s->rel_gap;
        }
        double po = nb > 0u ? (double)sts[0].p_obj : 0.0;
        double do_v = nb > 0u ? (double)sts[0].d_obj : 0.0;
        if (!isfinite(po) || !isfinite(do_v) || !isfinite(rp) ||
            !isfinite(rd) || !isfinite(rg)) {
            return BM_ERR_NONFINITE;
        }
        o->status = wst;
        o->iterations = max_it;
        o->converged_count = conv;
        o->restarts = rst;
        o->primal_obj = po;
        o->dual_obj = do_v;
        o->primal_res = rp;
        o->dual_res = rd;
        o->rel_gap = rg;
        o->gpu_ns = gpu_ns;
        return BM_OK;
    }
    case LP_OP_QP: {
        bm_lp_qp_info *o = (bm_lp_qp_info *)info;
        uint32_t max_it = 0u, tot_cg = 0u, conv = 0u;
        bm_lp_solve_status wst = BM_LP_STATUS_OPTIMAL;
        double rp = 0.0, rd = 0.0, cs = 0.0;
        for (uint32_t b = 0u; b < nb; b++) {
            const gpu_lp_iter_state *s = &sts[b];
            if (s->iters > max_it) max_it = s->iters;
            tot_cg += s->cg_iters;
            if (s->status == BM_LP_STATUS_OPTIMAL) conv++;
            else if (wst == BM_LP_STATUS_OPTIMAL) {
                wst = (bm_lp_solve_status)s->status;
            }
            if ((double)s->rel_p > rp) rp = (double)s->rel_p;
            if ((double)s->rel_d > rd) rd = (double)s->rel_d;
            if ((double)s->comp_slack > cs) cs = (double)s->comp_slack;
        }
        double ob = nb > 0u ? (double)sts[0].p_obj : 0.0;
        if (!isfinite(ob) || !isfinite(rp) || !isfinite(rd) || !isfinite(cs)) {
            return BM_ERR_NONFINITE;
        }
        o->status = wst;
        o->iterations = max_it;
        o->cg_iters_total = tot_cg;
        o->converged_count = conv;
        o->objective = ob;
        o->primal_res = rp;
        o->dual_res = rd;
        o->comp_slack = cs;
        o->gpu_ns = gpu_ns;
        return BM_OK;
    }
    default: {
        bm_lp_socp_info *o = (bm_lp_socp_info *)info;
        const gpu_lp_iter_state *s = &sts[0];
        double po = (double)s->p_obj, do_v = (double)s->d_obj;
        double rp = (double)s->rel_p, rd = (double)s->rel_d;
        double rg = (double)s->rel_gap, cs = (double)s->comp_slack;
        if (!isfinite(po) || !isfinite(do_v) || !isfinite(rp) ||
            !isfinite(rd) || !isfinite(rg) || !isfinite(cs)) {
            return BM_ERR_NONFINITE;
        }
        o->status = (bm_lp_solve_status)s->status;
        o->iterations = s->iters;
        o->converged = (s->status == BM_LP_STATUS_OPTIMAL) ? 1u : 0u;
        o->restarts = s->restarts;
        o->primal_obj = po;
        o->dual_obj = do_v;
        o->primal_res = rp;
        o->dual_res = rd;
        o->rel_gap = rg;
        o->comp_slack = cs;
        o->gpu_ns = gpu_ns;
        return BM_OK;
    }
    }
}

static inline float *fptr(const lp_call *c, int i)
{
    if (c->buf[i] == nil) return NULL;
    return (float *)((char *)c->buf[i].contents + c->off[i]);
}

static inline uint32_t *uptr(const lp_call *c, int i)
{
    if (c->buf[i] == nil) return NULL;
    return (uint32_t *)((char *)c->buf[i].contents + c->off[i]);
}

static bm_status cpu_full_op(const lp_call *c, const bm_lp_params *params,
                             void *info)
{
    switch (c->op) {
    case LP_OP_EQUIL:
        return bm_cpu_lp_equilibrate_f32(
            (const bm_lp_equilibrate_desc *)c->desc, uptr(c, 0), uptr(c, 1),
            fptr(c, 2), fptr(c, 3), fptr(c, 4), fptr(c, 5), params,
            (bm_lp_equilibrate_info *)info);
    case LP_OP_PDLP:
        return bm_cpu_lp_pdlp_f32(
            (const bm_lp_pdlp_desc *)c->desc, uptr(c, 0), uptr(c, 1),
            fptr(c, 2), uptr(c, 3), uptr(c, 4), fptr(c, 5), fptr(c, 6),
            fptr(c, 7), fptr(c, 8), fptr(c, 9), fptr(c, 10), fptr(c, 11),
            fptr(c, 12), params, (bm_lp_pdlp_info *)info);
    case LP_OP_QP:
        return bm_cpu_lp_qp_admm_f32(
            (const bm_lp_qp_desc *)c->desc, uptr(c, 0), uptr(c, 1), fptr(c, 2),
            uptr(c, 3), uptr(c, 4), fptr(c, 5), uptr(c, 6), uptr(c, 7),
            fptr(c, 8), fptr(c, 9), fptr(c, 10), fptr(c, 11), fptr(c, 12),
            fptr(c, 13), fptr(c, 14), params, (bm_lp_qp_info *)info);
    case LP_OP_CONE:
        return bm_cpu_lp_cone_project_f32(
            (const bm_lp_cone_desc *)c->desc, uptr(c, 0), uptr(c, 1),
            fptr(c, 2), fptr(c, 3), fptr(c, 4), fptr(c, 5), params,
            (bm_lp_cone_info *)info);
    default:
        return bm_cpu_lp_socp_f32(
            (const bm_lp_socp_desc *)c->desc, uptr(c, 0), uptr(c, 1),
            fptr(c, 2), uptr(c, 3), uptr(c, 4), fptr(c, 5), fptr(c, 6),
            fptr(c, 7), uptr(c, 8), uptr(c, 9), fptr(c, 10), fptr(c, 11),
            fptr(c, 12), params, (bm_lp_socp_info *)info);
    }
}

static bm_status run_gpu_locked(bm_gpu_lp *ctx, const lp_call *call,
                                int force_ts, void *info, double *gpu_ns,
                                gpu_lp_global *g_out, uint64_t *t_done)
{
    BmLpScratch *sc = ctx->sync_scratch;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) return BM_ERR_METAL;
    uint32_t gpu_elems = 0u;
    if (call->op == LP_OP_CONE) {
        gpu_elems = ((const bm_lp_cone_desc *)call->desc)->n;
    }
    bm_status st = encode_op(ctx, cb, sc, call, call->total_items, gpu_elems,
                             info != NULL, nil, 0u);
    if (st != BM_OK) return st;
    *gpu_ns = 0.0;
    bm_status gst =
        commit_and_wait_locked(ctx, cb, force_ts,
                               (force_ts || info != NULL) ? gpu_ns : NULL,
                               t_done);
    if (gst != BM_OK) return gst;
    memcpy(g_out, sc->_gstate.contents, sizeof *g_out);
    return err_to_status(g_out->err);
}

// Concurrent GPU + CPU row-split Ruiz + Pock-Chambolle equilibration.
static bm_status run_equil_hetero_locked(bm_gpu_lp *ctx, const lp_call *call,
                                         uint32_t g_rows, int cal_wait,
                                         uint32_t threads, void *info,
                                         double *gpu_ns_out,
                                         uint64_t *cpu_ns_out,
                                         uint64_t *wall_ns_out,
                                         int *used_ts_out)
{
    lp_gpu_cache *c = lazy_cache_get(ctx);
    BmLpScratch *sc = ctx->sync_scratch;
    const bm_lp_equilibrate_desc *d = (const bm_lp_equilibrate_desc *)call->desc;
    const uint32_t m = d->m, n = d->n, nnz = d->nnz;
    const uint32_t ruiz_iters =
        (d->ruiz_iters == 0u && (d->flags & BM_LP_EQUIL_ZERO_RUIZ) == 0u)
            ? 10u
            : d->ruiz_iters;
    const float min_norm = d->min_norm > 0.0f ? d->min_norm : 1.0e-6f;
    const float max_s = d->max_scale > 0.0f ? d->max_scale : 1.0e8f;
    const float inv_max_s = 1.0f / max_s;

    bm_status st = check_op_psos(c, LP_OP_EQUIL);
    if (st != BM_OK) return st;

    // Validate full CSR on host first (strict NONFINITE > RANGE priority).
    const uint32_t *rp = uptr(call, 0);
    const uint32_t *ci = uptr(call, 1);
    const float *av = fptr(call, 2);
    uint32_t pre_err = 0u;
    for (uint32_t p = 0u; p < nnz; p++) {
        if (!isfinite(av[p])) {
            pre_err |= 1u;
            break;
        }
    }
    if (rp[0] != 0u || rp[m] != nnz) pre_err |= 2u;
    for (uint32_t i = 0u; i < m; i++) {
        if (rp[i] > rp[i + 1u]) {
            pre_err |= 2u;
            break;
        }
    }
    for (uint32_t p = 0u; p < nnz; p++) {
        if (ci[p] >= n) {
            pre_err |= 2u;
            break;
        }
    }
    if (pre_err != 0u) return err_to_status(pre_err);

    // Ensure cached host and shared scratch (zero hot malloc/free).
    if (ctx->het_cap_n < n) {
        float *p = (float *)malloc((size_t)n * sizeof(float));
        if (p == NULL) return BM_ERR_MEMORY;
        free(ctx->het_c_cpu);
        ctx->het_c_cpu = p;
        ctx->het_cap_n = n;
    }
    if (ctx->het_cap_m < m) {
        float *p = (float *)malloc((size_t)m * sizeof(float));
        if (p == NULL) return BM_ERR_MEMORY;
        free(ctx->het_r_cpu);
        ctx->het_r_cpu = p;
        ctx->het_cap_m = m;
    }
    if (!ensure_shared(&sc->_gstate, ctx->dev, sizeof(gpu_lp_global)) ||
        !ensure_shared(&sc->_het_r, ctx->dev, (size_t)m * sizeof(float)) ||
        !ensure_shared(&sc->_het_c, ctx->dev, (size_t)n * sizeof(uint32_t)) ||
        !ensure_priv(sc, ctx->dev, LP_SC_DUMMY_W, 64u)) {
        return BM_ERR_MEMORY;
    }

    float *dr = fptr(call, 3);
    float *dc = fptr(call, 4);
    float *a_scaled = fptr(call, 5);
    for (uint32_t i = 0u; i < m; i++) dr[i] = 1.0f;
    for (uint32_t j = 0u; j < n; j++) dc[j] = 1.0f;

    float *r_gpu = (float *)sc->_het_r.contents;
    uint32_t *c_gpu_u = (uint32_t *)sc->_het_c.contents;
    id<MTLBuffer> ci_b = nnz > 0u ? call->buf[1] : c->ro_dummy;
    id<MTLBuffer> av_b = nnz > 0u ? call->buf[2] : c->ro_dummy;
    size_t ci_o = nnz > 0u ? call->off[1] : 0u;
    size_t av_o = nnz > 0u ? call->off[2] : 0u;

    const int want_ts = cal_wait || info != NULL;
    *used_ts_out = want_ts;
    double tot_gpu_ns = 0.0;
    uint64_t tot_cpu_ns = 0ull;
    const uint64_t t_wall0 = bm_cpu_now_ns();
    double init_rr = 1.0;
    int cap_init = 0;

    const uint32_t total_passes = ruiz_iters + (d->pock_chambolle != 0u ? 1u : 0u);
    for (uint32_t pass = 0u; pass < total_passes; pass++) {
        const int is_l1 = (pass >= ruiz_iters);
        memset(c_gpu_u, 0, (size_t)n * sizeof(uint32_t));
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        enc_init_global(enc, c, sc->_gstate);
        p_equil P = {m, n, nnz, 0u, g_rows, is_l1 ? 1u : 0u,
                     min_norm, max_s, inv_max_s, 0u, 0u, 0u};
        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
        [enc setBuffer:ci_b offset:ci_o atIndex:1u];
        [enc setBuffer:av_b offset:av_o atIndex:2u];
        [enc setBuffer:call->buf[3] offset:call->off[3] atIndex:3u];
        [enc setBuffer:call->buf[4] offset:call->off[4] atIndex:4u];
        [enc setBuffer:sc->_het_r offset:0u atIndex:5u];
        [enc setBuffer:sc->_het_c offset:0u atIndex:6u];
        [enc setBuffer:sc->_gstate offset:0u atIndex:7u];
        [enc setBytes:&P length:sizeof P atIndex:8u];
        disp_1d(enc, c->equil_sweep, g_rows, 256u);
        [enc endEncoding];

        const uint64_t sig = want_ts ? 0ull : ++ctx->signal;
        if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
        [cb commit];

        const uint64_t tc0 = bm_cpu_now_ns();
        bm_status cst = bm_cpu_lp_equil_sweep_range_f32(
            rp, ci, av, dr, dc, ctx->het_r_cpu, ctx->het_c_cpu, m, n, g_rows, m,
            is_l1, threads);
        const uint64_t tc1 = bm_cpu_now_ns();
        tot_cpu_ns += tc1 - tc0;

        bm_status gst = BM_OK;
        if (sig != 0ull) {
            gst = wait_event_spin(ctx, sig);
            if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gst = BM_ERR_GPU;
            }
        } else {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            } else {
                CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                if (ge > gs && gs > 0.0) tot_gpu_ns += (ge - gs) * 1e9;
            }
        }
        if (gst != BM_OK) return gst;
        gpu_lp_global gg;
        memcpy(&gg, sc->_gstate.contents, sizeof gg);
        bm_status fst = merge_status(err_to_status(gg.err), cst);
        if (fst != BM_OK) return fst;

        if (!cap_init && !is_l1 && info != NULL) {
            double rmin = DBL_MAX, rmax = 0.0;
            for (uint32_t i = 0u; i < g_rows; i++) {
                if (r_gpu[i] > min_norm) {
                    if ((double)r_gpu[i] < rmin) rmin = (double)r_gpu[i];
                    if ((double)r_gpu[i] > rmax) rmax = (double)r_gpu[i];
                }
            }
            for (uint32_t i = g_rows; i < m; i++) {
                float v = ctx->het_r_cpu[i];
                if (v > min_norm) {
                    if ((double)v < rmin) rmin = (double)v;
                    if ((double)v > rmax) rmax = (double)v;
                }
            }
            init_rr = (rmax > 0.0 && rmin < DBL_MAX && rmin > 0.0)
                          ? (rmax / rmin)
                          : 1.0;
            cap_init = 1;
        }

        for (uint32_t i = 0u; i < g_rows; i++) {
            float rn = r_gpu[i];
            if (rn > min_norm) {
                float v = dr[i] / sqrtf(rn);
                dr[i] = v < inv_max_s ? inv_max_s : (v > max_s ? max_s : v);
            }
        }
        for (uint32_t i = g_rows; i < m; i++) {
            float rn = ctx->het_r_cpu[i];
            if (rn > min_norm) {
                float v = dr[i] / sqrtf(rn);
                dr[i] = v < inv_max_s ? inv_max_s : (v > max_s ? max_s : v);
            }
        }
        for (uint32_t j = 0u; j < n; j++) {
            float cg = state_f32(c_gpu_u[j]);
            float cc = ctx->het_c_cpu[j];
            float cn = is_l1 ? (cg + cc) : (cg > cc ? cg : cc);
            if (!isfinite(cn)) return BM_ERR_NONFINITE;
            if (cn > min_norm) {
                float v = dc[j] / sqrtf(cn);
                dc[j] = v < inv_max_s ? inv_max_s : (v > max_s ? max_s : v);
            }
        }
    }

    if (!cap_init && info != NULL) {
        double rmin = DBL_MAX, rmax = 0.0;
        for (uint32_t i = 0u; i < m; i++) {
            float ri = 0.0f;
            for (uint32_t p = rp[i], pe = rp[i + 1u]; p < pe; p++) {
                float v = fabsf(av[p]);
                if (v > ri) ri = v;
            }
            if (ri > min_norm) {
                if ((double)ri < rmin) rmin = (double)ri;
                if ((double)ri > rmax) rmax = (double)ri;
            }
        }
        init_rr = (rmax > 0.0 && rmin < DBL_MAX && rmin > 0.0) ? (rmax / rmin)
                                                               : 1.0;
        cap_init = 1;
    }

    // Final scaling pass split concurrently across GPU [0, g_rows) and CPU [g_rows, m).
    memset(c_gpu_u, 0, (size_t)n * sizeof(uint32_t));
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) return BM_ERR_METAL;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_init_global(enc, c, sc->_gstate);
    const int has_out = (call->buf[5] != nil && nnz > 0u);
    p_equil P = {m, n, nnz, 0u, g_rows,
                 (has_out ? 4u : 0u) | (info != NULL ? 8u : 0u),
                 min_norm, max_s, inv_max_s, 0u, 0u, 0u};
    [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
    [enc setBuffer:ci_b offset:ci_o atIndex:1u];
    [enc setBuffer:av_b offset:av_o atIndex:2u];
    [enc setBuffer:call->buf[3] offset:call->off[3] atIndex:3u];
    [enc setBuffer:call->buf[4] offset:call->off[4] atIndex:4u];
    [enc setBuffer:(has_out ? call->buf[5] : sc->_priv[LP_SC_DUMMY_W])
            offset:(has_out ? call->off[5] : 0u)
           atIndex:5u];
    [enc setBuffer:sc->_het_c offset:0u atIndex:6u];
    [enc setBuffer:sc->_gstate offset:0u atIndex:7u];
    [enc setBytes:&P length:sizeof P atIndex:8u];
    disp_1d(enc, c->equil_scale_final, g_rows, 256u);
    [enc endEncoding];

    const uint64_t sig = want_ts ? 0ull : ++ctx->signal;
    if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
    [cb commit];

    double c_rmin = DBL_MAX, c_rmax = 0.0;
    const uint64_t tc0 = bm_cpu_now_ns();
    bm_status cst = bm_cpu_lp_equil_scale_range_f32(
        m, n, nnz, rp, ci, av, dr, dc, a_scaled, g_rows, m, min_norm, threads,
        &c_rmin, &c_rmax);
    const uint64_t tc1 = bm_cpu_now_ns();
    tot_cpu_ns += tc1 - tc0;

    bm_status gst = BM_OK;
    if (sig != 0ull) {
        gst = wait_event_spin(ctx, sig);
        if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
            gst = BM_ERR_GPU;
        }
    } else {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            gst = BM_ERR_GPU;
        } else {
            CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
            if (ge > gs && gs > 0.0) tot_gpu_ns += (ge - gs) * 1e9;
        }
    }
    const uint64_t t_wall1 = bm_cpu_now_ns();
    if (gst != BM_OK) return gst;
    gpu_lp_global gg;
    memcpy(&gg, sc->_gstate.contents, sizeof gg);
    bm_status fst = merge_status(err_to_status(gg.err), cst);
    if (fst != BM_OK) return fst;

    if (info != NULL) {
        double g_rmin = (double)state_f32(gg.min_bits[1]);
        double g_rmax = (double)state_f32(gg.max_bits[1]);
        double rmin = g_rmin < c_rmin ? g_rmin : c_rmin;
        double rmax = g_rmax > c_rmax ? g_rmax : c_rmax;
        // Merge column norms from GPU c_gpu_u + CPU slice.
        bm_status cs2 = bm_cpu_lp_equil_sweep_range_f32(
            rp, ci, av, dr, dc, ctx->het_r_cpu, ctx->het_c_cpu, m, n, g_rows, m,
            0, threads);
        if (cs2 != BM_OK) return cs2;
        double cmin = DBL_MAX, cmax = 0.0;
        double min_dr = DBL_MAX, max_dr = 0.0, min_dc = DBL_MAX, max_dc = 0.0;
        for (uint32_t i = 0u; i < m; i++) {
            if ((double)dr[i] < min_dr) min_dr = (double)dr[i];
            if ((double)dr[i] > max_dr) max_dr = (double)dr[i];
        }
        for (uint32_t j = 0u; j < n; j++) {
            if ((double)dc[j] < min_dc) min_dc = (double)dc[j];
            if ((double)dc[j] > max_dc) max_dc = (double)dc[j];
            float cg = state_f32(c_gpu_u[j]);
            float cc = ctx->het_c_cpu[j];
            float cn = cg > cc ? cg : cc;
            if (cn > min_norm) {
                if ((double)cn < cmin) cmin = (double)cn;
                if ((double)cn > cmax) cmax = (double)cn;
            }
        }
        double frr = (rmax > 0.0 && rmin < 0.5 * FLT_MAX && rmin > 0.0)
                         ? (rmax / rmin)
                         : 1.0;
        double fcr = (cmax > 0.0 && cmin < DBL_MAX && cmin > 0.0)
                         ? (cmax / cmin)
                         : 1.0;
        if (!isfinite(init_rr) || !isfinite(frr) || !isfinite(fcr) ||
            !isfinite(min_dr) || !isfinite(max_dr) || !isfinite(min_dc) ||
            !isfinite(max_dc) || !isfinite(tot_gpu_ns)) {
            return BM_ERR_NONFINITE;
        }
        bm_lp_equilibrate_info *o = (bm_lp_equilibrate_info *)info;
        o->init_row_ratio = init_rr;
        o->final_row_ratio = frr;
        o->final_col_ratio = fcr;
        o->min_dr = min_dr;
        o->max_dr = max_dr;
        o->min_dc = min_dc;
        o->max_dc = max_dc;
        o->gpu_ns = tot_gpu_ns;
    }

    *gpu_ns_out = tot_gpu_ns;
    *cpu_ns_out = tot_cpu_ns;
    *wall_ns_out = t_wall1 - t_wall0;
    return BM_OK;
}

static uint32_t find_aligned_split(const lp_call *call, double frac, int pinned,
                                   uint32_t *gpu_elems_out)
{
    if (gpu_elems_out != NULL) *gpu_elems_out = 0u;
    if (call->op == LP_OP_CONE) {
        const bm_lp_cone_desc *d = (const bm_lp_cone_desc *)call->desc;
        if (d->uniform_dim > 0u) {
            uint64_t step = cacheline_step_u64((uint64_t)d->uniform_dim * 4ull);
            uint32_t g = choose_step_split(d->n_cones, frac, step, pinned);
            if (gpu_elems_out != NULL) *gpu_elems_out = g * d->uniform_dim;
            return g;
        }
        // General cones: validate offsets before scanning for 128B boundary.
        const uint32_t *offs = uptr(call, 1);
        if (offs == NULL || offs[0] != 0u || offs[d->n_cones] != d->n) {
            return d->n_cones;
        }
        for (uint32_t c = 0u; c < d->n_cones; c++) {
            if (offs[c + 1u] <= offs[c] || offs[c + 1u] > d->n) {
                return d->n_cones;
            }
        }
        if (!pinned && frac >= 1.0) return d->n_cones;
        uint32_t target = (uint32_t)llround(frac * (double)d->n_cones);
        if (target < 1u) target = 1u;
        if (target >= d->n_cones) target = d->n_cones - 1u;
        for (uint32_t dist = 0u; dist < d->n_cones; dist++) {
            if (target + dist < d->n_cones &&
                (offs[target + dist] & 31u) == 0u) {
                uint32_t g = target + dist;
                if (gpu_elems_out != NULL) *gpu_elems_out = offs[g];
                return g;
            }
            if (dist > 0u && target > dist &&
                (offs[target - dist] & 31u) == 0u) {
                uint32_t g = target - dist;
                if (gpu_elems_out != NULL) *gpu_elems_out = offs[g];
                return g;
            }
        }
        return d->n_cones;
    }
    if (call->op == LP_OP_EQUIL) {
        const bm_lp_equilibrate_desc *d =
            (const bm_lp_equilibrate_desc *)call->desc;
        const uint32_t *rp = uptr(call, 0);
        if (rp == NULL || rp[0] != 0u || rp[d->m] != d->nnz) return d->m;
        for (uint32_t i = 0u; i < d->m; i++) {
            if (rp[i] > rp[i + 1u]) return d->m;
        }
        if (!pinned && frac >= 1.0) return d->m;
        uint32_t target = (uint32_t)llround(frac * (double)d->m);
        target = (target + 16u) & ~31u;
        if (target < 32u) target = 32u;
        if (target >= d->m) target = (d->m - 1u) & ~31u;
        const int need_nnz_align = (call->buf[5] != nil && d->nnz > 0u);
        for (uint32_t dist = 0u; dist < d->m; dist += 32u) {
            if (target + dist < d->m &&
                (!need_nnz_align || (rp[target + dist] & 31u) == 0u)) {
                return target + dist;
            }
            if (dist > 0u && target > dist &&
                (!need_nnz_align || (rp[target - dist] & 31u) == 0u)) {
                return target - dist;
            }
        }
        return d->m;
    }
    if (call->op == LP_OP_PDLP) {
        const bm_lp_pdlp_desc *d = (const bm_lp_pdlp_desc *)call->desc;
        uint64_t step = cacheline_step_u64((uint64_t)d->n * 4ull);
        if (call->buf[12] != nil) {
            step = lcm_u64(step, cacheline_step_u64((uint64_t)d->m * 4ull));
        }
        return choose_step_split(d->n_batch, frac, step, pinned);
    }
    if (call->op == LP_OP_QP) {
        const bm_lp_qp_desc *d = (const bm_lp_qp_desc *)call->desc;
        uint64_t step = cacheline_step_u64((uint64_t)d->n * 4ull);
        if (d->m > 0u && (call->buf[13] != nil || call->buf[14] != nil)) {
            step = lcm_u64(step, cacheline_step_u64((uint64_t)d->m * 4ull));
        }
        return choose_step_split(d->n_batch, frac, step, pinned);
    }
    return call->total_items;
}

static bm_status run_sync(bm_gpu_lp *ctx, lp_call *call,
                          const bm_lp_params *params, void *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_lp_params_check(params);
    if (st != BM_OK) return st;
    st = validate_call(call, ctx->dev, nil, 0u);
    if (st != BM_OK) return st;

    const int any_priv = call_any_private(call);
    if ((ctx->mode == BM_LP_CPU || ctx->mode == BM_LP_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const double item_work = call_item_work(call);
    const double work = item_work * (double)call->total_items;
    bm_lp_mode eff = ctx->mode;
    if (eff == BM_LP_AUTO) {
        eff = (!any_priv && work < LP_AUTO_MIN_GPU_WORK) ? BM_LP_CPU
                                                         : BM_LP_GPU;
    }
    if (eff == BM_LP_CPU) return cpu_full_op(call, params, info);

    const uint32_t threads = params ? params->threads : 0u;
    const int op = call->op;

    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_LP_HETERO && call_supports_hetero_split(call)) {
        const uint64_t key = call_shape_key(call);
        const double def_frac =
            (op == LP_OP_CONE) ? 0.65 : ((op == LP_OP_PDLP) ? 0.70 : 0.72);
        const double frac = hetero_choose_frac(ctx, op, key, work, def_frac);
        const int cal_wait = want_hetero_cal_wait(ctx, op, key);
        const int pinned = ctx->user_split_frac > 0.0f;

        if (!pinned && frac <= 0.0) {
            pthread_mutex_unlock(&ctx->lock);
            const uint64_t t0 = bm_cpu_now_ns();
            bm_status cst = cpu_full_op(call, params, info);
            const uint64_t t1 = bm_cpu_now_ns();
            pthread_mutex_lock(&ctx->lock);
            if (cst == BM_OK) {
                hetero_record(ctx, op, key, 0.0, work, 0ull, t1 - t0, 0ull, 1,
                              LP_PATH_CPU, info == NULL ? t1 - t0 : 0ull);
            }
            pthread_mutex_unlock(&ctx->lock);
            return cst;
        }

        uint32_t gpu_elems = 0u;
        const uint32_t g = find_aligned_split(call, frac, pinned, &gpu_elems);

        if (g > 0u && g < call->total_items) {
            if (op == LP_OP_EQUIL) {
                double gns = 0.0;
                uint64_t cns = 0ull, wns = 0ull;
                int used_ts = 0;
                bm_status fst = run_equil_hetero_locked(
                    ctx, call, g, cal_wait, threads, info, &gns, &cns, &wns,
                    &used_ts);
                if (fst == BM_OK) {
                    const uint64_t gns_u = (uint64_t)gns;
                    const uint64_t lns =
                        used_ts ? measure_gpu_launch_ns(wns, gns_u, cns) : 0ull;
                    hetero_record(ctx, op, key, (double)g * item_work,
                                  (double)(call->total_items - g) * item_work,
                                  gns_u, cns, lns, used_ts, LP_PATH_SPLIT,
                                  info == NULL ? wns : 0ull);
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }

            // Single-CB concurrent GPU [0, g) + 10-core CPU [g, total_items).
            const uint64_t t0 = bm_cpu_now_ns();
            BmLpScratch *sc = ctx->sync_scratch;
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_op(ctx, cb, sc, call, g, gpu_elems, info != NULL, nil,
                           0u);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const int want_ts = cal_wait || info != NULL;
            const uint64_t sig = want_ts ? 0ull : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];

            double c_mx = 0.0, c_l2 = 0.0, c_l2d = 0.0;
            bm_lp_pdlp_info c_pdlp;
            bm_lp_qp_info c_qp;
            memset(&c_pdlp, 0, sizeof c_pdlp);
            memset(&c_qp, 0, sizeof c_qp);

            const uint64_t t_c0 = bm_cpu_now_ns();
            bm_status cst = BM_OK;
            if (op == LP_OP_CONE) {
                cst = bm_cpu_lp_cone_range_f32(
                    (const bm_lp_cone_desc *)call->desc, uptr(call, 0),
                    uptr(call, 1), fptr(call, 2), fptr(call, 3), fptr(call, 4),
                    fptr(call, 5), g, call->total_items, threads, info != NULL,
                    &c_mx, &c_l2, &c_l2d);
            } else if (op == LP_OP_PDLP) {
                cst = bm_cpu_lp_pdlp_batch_range_f32(
                    (const bm_lp_pdlp_desc *)call->desc, uptr(call, 0),
                    uptr(call, 1), fptr(call, 2), uptr(call, 3), uptr(call, 4),
                    fptr(call, 5), fptr(call, 6), fptr(call, 7), fptr(call, 8),
                    fptr(call, 9), fptr(call, 10), fptr(call, 11),
                    fptr(call, 12), g, call->total_items, threads, 1,
                    info != NULL ? &c_pdlp : NULL);
            } else if (op == LP_OP_QP) {
                cst = bm_cpu_lp_qp_batch_range_f32(
                    (const bm_lp_qp_desc *)call->desc, uptr(call, 0),
                    uptr(call, 1), fptr(call, 2), uptr(call, 3), uptr(call, 4),
                    fptr(call, 5), uptr(call, 6), uptr(call, 7), fptr(call, 8),
                    fptr(call, 9), fptr(call, 10), fptr(call, 11),
                    fptr(call, 12), fptr(call, 13), fptr(call, 14), g,
                    call->total_items, threads, 1, info != NULL ? &c_qp : NULL);
            }
            const uint64_t t_c1 = bm_cpu_now_ns();

            double gpu_ns = 0.0;
            bm_status gst = BM_OK;
            if (sig != 0ull) {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
            } else {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gst = BM_ERR_GPU;
                } else {
                    CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            }
            const uint64_t t_g1 = bm_cpu_now_ns();
            if (gst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return gst;
            }

            gpu_lp_global gg;
            memcpy(&gg, sc->_gstate.contents, sizeof gg);
            bm_status fst = merge_status(err_to_status(gg.err), cst);
            if (fst == BM_OK && info != NULL) {
                if (op == LP_OP_CONE) {
                    bm_lp_cone_info gi;
                    fst = fill_info_from_state(LP_OP_CONE, &gg, NULL, 1u,
                                               gpu_ns, &gi);
                    if (fst == BM_OK) {
                        double mx = gi.max_abs_out > c_mx ? gi.max_abs_out : c_mx;
                        double l2 = hypot(gi.l2_out, c_l2);
                        double l2d = hypot(gi.l2_diff, c_l2d);
                        if (!isfinite(mx) || !isfinite(l2) || !isfinite(l2d)) {
                            fst = BM_ERR_NONFINITE;
                        } else {
                            bm_lp_cone_info *o = (bm_lp_cone_info *)info;
                            o->max_abs_out = mx;
                            o->l2_out = l2;
                            o->l2_diff = l2d;
                            o->gpu_ns = gpu_ns;
                        }
                    }
                } else if (op == LP_OP_PDLP) {
                    bm_lp_pdlp_info gi;
                    fst = fill_info_from_state(
                        LP_OP_PDLP, &gg,
                        (const gpu_lp_iter_state *)sc->_istates.contents, g,
                        gpu_ns, &gi);
                    if (fst == BM_OK) {
                        bm_lp_pdlp_info *o = (bm_lp_pdlp_info *)info;
                        *o = gi;
                        if (c_pdlp.iterations > o->iterations) {
                            o->iterations = c_pdlp.iterations;
                        }
                        o->converged_count += c_pdlp.converged_count;
                        o->restarts += c_pdlp.restarts;
                        if (c_pdlp.primal_res > o->primal_res) {
                            o->primal_res = c_pdlp.primal_res;
                        }
                        if (c_pdlp.dual_res > o->dual_res) {
                            o->dual_res = c_pdlp.dual_res;
                        }
                        if (c_pdlp.rel_gap > o->rel_gap) {
                            o->rel_gap = c_pdlp.rel_gap;
                        }
                        if (o->status == BM_LP_STATUS_OPTIMAL &&
                            c_pdlp.status != BM_LP_STATUS_OPTIMAL) {
                            o->status = c_pdlp.status;
                        }
                        if (!isfinite(o->primal_res) ||
                            !isfinite(o->dual_res) || !isfinite(o->rel_gap)) {
                            fst = BM_ERR_NONFINITE;
                        }
                    }
                } else if (op == LP_OP_QP) {
                    bm_lp_qp_info gi;
                    fst = fill_info_from_state(
                        LP_OP_QP, &gg,
                        (const gpu_lp_iter_state *)sc->_istates.contents, g,
                        gpu_ns, &gi);
                    if (fst == BM_OK) {
                        bm_lp_qp_info *o = (bm_lp_qp_info *)info;
                        *o = gi;
                        if (c_qp.iterations > o->iterations) {
                            o->iterations = c_qp.iterations;
                        }
                        o->cg_iters_total += c_qp.cg_iters_total;
                        o->converged_count += c_qp.converged_count;
                        if (c_qp.primal_res > o->primal_res) {
                            o->primal_res = c_qp.primal_res;
                        }
                        if (c_qp.dual_res > o->dual_res) {
                            o->dual_res = c_qp.dual_res;
                        }
                        if (c_qp.comp_slack > o->comp_slack) {
                            o->comp_slack = c_qp.comp_slack;
                        }
                        if (o->status == BM_LP_STATUS_OPTIMAL &&
                            c_qp.status != BM_LP_STATUS_OPTIMAL) {
                            o->status = c_qp.status;
                        }
                        if (!isfinite(o->primal_res) ||
                            !isfinite(o->dual_res) ||
                            !isfinite(o->comp_slack)) {
                            fst = BM_ERR_NONFINITE;
                        }
                    }
                }
            }
            if (fst == BM_OK) {
                const uint64_t gns_u = (uint64_t)gpu_ns;
                const uint64_t cns_u = t_c1 - t_c0;
                const uint64_t lns =
                    (sig == 0ull)
                        ? measure_gpu_launch_ns(t_g1 - t_c0, gns_u, cns_u)
                        : 0ull;
                hetero_record(ctx, op, key, (double)g * item_work,
                              (double)(call->total_items - g) * item_work,
                              gns_u, cns_u, lns, sig == 0ull, LP_PATH_SPLIT,
                              info == NULL ? t_g1 - t0 : 0ull);
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }

        // Pure-GPU fallback inside HETERO (still updates recal counter!).
        double gpu_ns = 0.0;
        gpu_lp_global gg;
        uint64_t t_done = 0ull;
        const uint64_t t0 = bm_cpu_now_ns();
        bm_status gst =
            run_gpu_locked(ctx, call, cal_wait, info, &gpu_ns, &gg, &t_done);
        if (gst == BM_OK && info != NULL) {
            uint32_t nb = (op == LP_OP_PDLP || op == LP_OP_QP)
                              ? call->total_items
                              : 1u;
            const gpu_lp_iter_state *sts =
                (ctx->sync_scratch->_istates != nil)
                    ? (const gpu_lp_iter_state *)
                          ctx->sync_scratch->_istates.contents
                    : NULL;
            gst = fill_info_from_state(op, &gg, sts, nb, gpu_ns, info);
        }
        if (gst == BM_OK) {
            const uint64_t gns_u = (uint64_t)gpu_ns;
            const uint64_t wns = t_done > t0 ? t_done - t0 : 0ull;
            const uint64_t lns = (cal_wait || info != NULL) && wns > gns_u
                                     ? (wns - gns_u)
                                     : 0ull;
            hetero_record(ctx, op, key, work, 0.0, gns_u, 0ull, lns,
                          cal_wait || info != NULL, LP_PATH_GPU,
                          info == NULL ? wns : 0ull);
        }
        pthread_mutex_unlock(&ctx->lock);
        return gst;
    }

    double gpu_ns = 0.0;
    gpu_lp_global gg;
    uint64_t t_done = 0ull;
    bm_status gst = run_gpu_locked(ctx, call, 0, info, &gpu_ns, &gg, &t_done);
    if (gst == BM_OK && info != NULL) {
        uint32_t nb =
            (op == LP_OP_PDLP || op == LP_OP_QP) ? call->total_items : 1u;
        const gpu_lp_iter_state *sts =
            (ctx->sync_scratch->_istates != nil)
                ? (const gpu_lp_iter_state *)ctx->sync_scratch->_istates.contents
                : NULL;
        gst = fill_info_from_state(op, &gg, sts, nb, gpu_ns, info);
    }
    pthread_mutex_unlock(&ctx->lock);
    return gst;
}

static bm_status run_encode_public(bm_gpu_lp *ctx, void *cb_ptr, lp_call *call,
                                   void *sum_ptr, size_t sum_off,
                                   const bm_lp_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_lp_params_check(params);
    if (st != BM_OK) return st;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_ptr;
    st = validate_call(call, ctx->dev, sum_b, sum_off);
    if (st != BM_OK) return st;

    BmLpScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;

    uint32_t gpu_elems = 0u;
    if (call->op == LP_OP_CONE) {
        gpu_elems = ((const bm_lp_cone_desc *)call->desc)->n;
    }
    st = encode_op(ctx, cb, sc, call, call->total_items, gpu_elems,
                   sum_b != nil, sum_b, sum_off);
    if (st == BM_OK) {
        sc.doneSig += 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

// ---------------------------------------------------------------------------
// Public Lifecycle & Split Controls
// ---------------------------------------------------------------------------

bm_status bm_gpu_lp_create(void *device, void *queue, bm_lp_mode mode,
                           bm_gpu_lp **out, char *message, size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "out pointer is NULL");
        return BM_ERR_ARG;
    }
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_lp_mode");
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "command queue does not belong to device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) dev = q.device;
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
        if (ev == nil) {
            set_msg(message, message_size,
                    "failed to create Metal shared event");
            return BM_ERR_METAL;
        }

        BmLpScratch *sync_sc = [[BmLpScratch alloc] init];
        BmLpScratchPool *pool = [[BmLpScratchPool alloc] init];
        if (sync_sc == nil || pool == nil) {
            set_msg(message, message_size, "out of memory for lp scratch pool");
            return BM_ERR_MEMORY;
        }

        bm_gpu_lp *ctx = (bm_gpu_lp *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory for bm_gpu_lp");
            return BM_ERR_MEMORY;
        }
        ctx->mode = mode;
        ctx->dev = dev;
        ctx->queue = q;
        ctx->event = ev;
        ctx->sync_scratch = sync_sc;
        ctx->encode_pool = pool;
        pthread_mutex_init(&ctx->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_LP_CPU && mode != BM_LP_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_lp_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_lp_free(bm_gpu_lp *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        free(ctx->het_c_cpu);
        free(ctx->het_r_cpu);
        ctx->dev = nil;
        ctx->queue = nil;
        ctx->event = nil;
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        free(ctx);
    }
}

bm_status bm_gpu_lp_set_split(bm_gpu_lp *ctx, float gpu_frac)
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
// Public Composable _encode APIs
// ---------------------------------------------------------------------------

bm_status bm_gpu_lp_equilibrate_f32_encode(
    bm_gpu_lp *ctx, void *cb, const bm_lp_equilibrate_desc *desc,
    void *a_row_ptr_buf, size_t a_row_ptr_off, void *a_col_idx_buf,
    size_t a_col_idx_off, void *a_val_buf, size_t a_val_off, void *dr_out_buf,
    size_t dr_out_off, void *dc_out_buf, size_t dc_out_off,
    void *a_scaled_out_buf, size_t a_scaled_out_off, void *summary_buf,
    size_t summary_off, const bm_lp_params *params)
{
    @autoreleasepool {
        lp_call call = {.op = LP_OP_EQUIL,
                        .desc = desc,
                        .buf = {(__bridge id<MTLBuffer>)a_row_ptr_buf,
                                (__bridge id<MTLBuffer>)a_col_idx_buf,
                                (__bridge id<MTLBuffer>)a_val_buf,
                                (__bridge id<MTLBuffer>)dr_out_buf,
                                (__bridge id<MTLBuffer>)dc_out_buf,
                                (__bridge id<MTLBuffer>)a_scaled_out_buf},
                        .off = {a_row_ptr_off, a_col_idx_off, a_val_off,
                                dr_out_off, dc_out_off, a_scaled_out_off}};
        return run_encode_public(ctx, cb, &call, summary_buf, summary_off,
                                 params);
    }
}

bm_status bm_gpu_lp_pdlp_f32_encode(
    bm_gpu_lp *ctx, void *cb, const bm_lp_pdlp_desc *desc, void *a_row_ptr_buf,
    size_t a_row_ptr_off, void *a_col_idx_buf, size_t a_col_idx_off,
    void *a_val_buf, size_t a_val_off, void *at_row_ptr_buf,
    size_t at_row_ptr_off, void *at_col_idx_buf, size_t at_col_idx_off,
    void *at_val_buf, size_t at_val_off, void *c_buf, size_t c_off,
    void *l_c_buf, size_t l_c_off, void *u_c_buf, size_t u_c_off, void *l_x_buf,
    size_t l_x_off, void *u_x_buf, size_t u_x_off, void *x_io_buf,
    size_t x_io_off, void *y_io_buf, size_t y_io_off, void *summary_buf,
    size_t summary_off, const bm_lp_params *params)
{
    @autoreleasepool {
        lp_call call = {.op = LP_OP_PDLP,
                        .desc = desc,
                        .buf = {(__bridge id<MTLBuffer>)a_row_ptr_buf,
                                (__bridge id<MTLBuffer>)a_col_idx_buf,
                                (__bridge id<MTLBuffer>)a_val_buf,
                                (__bridge id<MTLBuffer>)at_row_ptr_buf,
                                (__bridge id<MTLBuffer>)at_col_idx_buf,
                                (__bridge id<MTLBuffer>)at_val_buf,
                                (__bridge id<MTLBuffer>)c_buf,
                                (__bridge id<MTLBuffer>)l_c_buf,
                                (__bridge id<MTLBuffer>)u_c_buf,
                                (__bridge id<MTLBuffer>)l_x_buf,
                                (__bridge id<MTLBuffer>)u_x_buf,
                                (__bridge id<MTLBuffer>)x_io_buf,
                                (__bridge id<MTLBuffer>)y_io_buf},
                        .off = {a_row_ptr_off, a_col_idx_off, a_val_off,
                                at_row_ptr_off, at_col_idx_off, at_val_off,
                                c_off, l_c_off, u_c_off, l_x_off, u_x_off,
                                x_io_off, y_io_off}};
        return run_encode_public(ctx, cb, &call, summary_buf, summary_off,
                                 params);
    }
}

bm_status bm_gpu_lp_qp_admm_f32_encode(
    bm_gpu_lp *ctx, void *cb, const bm_lp_qp_desc *desc, void *p_row_ptr_buf,
    size_t p_row_ptr_off, void *p_col_idx_buf, size_t p_col_idx_off,
    void *p_val_buf, size_t p_val_off, void *a_row_ptr_buf,
    size_t a_row_ptr_off, void *a_col_idx_buf, size_t a_col_idx_off,
    void *a_val_buf, size_t a_val_off, void *at_row_ptr_buf,
    size_t at_row_ptr_off, void *at_col_idx_buf, size_t at_col_idx_off,
    void *at_val_buf, size_t at_val_off, void *q_buf, size_t q_off, void *l_buf,
    size_t l_off, void *u_buf, size_t u_off, void *x_io_buf, size_t x_io_off,
    void *z_io_buf, size_t z_io_off, void *y_io_buf, size_t y_io_off,
    void *summary_buf, size_t summary_off, const bm_lp_params *params)
{
    @autoreleasepool {
        lp_call call = {.op = LP_OP_QP,
                        .desc = desc,
                        .buf = {(__bridge id<MTLBuffer>)p_row_ptr_buf,
                                (__bridge id<MTLBuffer>)p_col_idx_buf,
                                (__bridge id<MTLBuffer>)p_val_buf,
                                (__bridge id<MTLBuffer>)a_row_ptr_buf,
                                (__bridge id<MTLBuffer>)a_col_idx_buf,
                                (__bridge id<MTLBuffer>)a_val_buf,
                                (__bridge id<MTLBuffer>)at_row_ptr_buf,
                                (__bridge id<MTLBuffer>)at_col_idx_buf,
                                (__bridge id<MTLBuffer>)at_val_buf,
                                (__bridge id<MTLBuffer>)q_buf,
                                (__bridge id<MTLBuffer>)l_buf,
                                (__bridge id<MTLBuffer>)u_buf,
                                (__bridge id<MTLBuffer>)x_io_buf,
                                (__bridge id<MTLBuffer>)z_io_buf,
                                (__bridge id<MTLBuffer>)y_io_buf},
                        .off = {p_row_ptr_off, p_col_idx_off, p_val_off,
                                a_row_ptr_off, a_col_idx_off, a_val_off,
                                at_row_ptr_off, at_col_idx_off, at_val_off,
                                q_off, l_off, u_off, x_io_off, z_io_off,
                                y_io_off}};
        return run_encode_public(ctx, cb, &call, summary_buf, summary_off,
                                 params);
    }
}

bm_status bm_gpu_lp_cone_project_f32_encode(
    bm_gpu_lp *ctx, void *cb, const bm_lp_cone_desc *desc, void *cone_types_buf,
    size_t cone_types_off, void *cone_offsets_buf, size_t cone_offsets_off,
    void *z_in_buf, size_t z_in_off, void *box_l_buf, size_t box_l_off,
    void *box_u_buf, size_t box_u_off, void *x_out_buf, size_t x_out_off,
    void *summary_buf, size_t summary_off, const bm_lp_params *params)
{
    @autoreleasepool {
        lp_call call = {.op = LP_OP_CONE,
                        .desc = desc,
                        .buf = {(__bridge id<MTLBuffer>)cone_types_buf,
                                (__bridge id<MTLBuffer>)cone_offsets_buf,
                                (__bridge id<MTLBuffer>)z_in_buf,
                                (__bridge id<MTLBuffer>)box_l_buf,
                                (__bridge id<MTLBuffer>)box_u_buf,
                                (__bridge id<MTLBuffer>)x_out_buf},
                        .off = {cone_types_off, cone_offsets_off, z_in_off,
                                box_l_off, box_u_off, x_out_off}};
        return run_encode_public(ctx, cb, &call, summary_buf, summary_off,
                                 params);
    }
}

bm_status bm_gpu_lp_socp_f32_encode(
    bm_gpu_lp *ctx, void *cb, const bm_lp_socp_desc *desc, void *a_row_ptr_buf,
    size_t a_row_ptr_off, void *a_col_idx_buf, size_t a_col_idx_off,
    void *a_val_buf, size_t a_val_off, void *at_row_ptr_buf,
    size_t at_row_ptr_off, void *at_col_idx_buf, size_t at_col_idx_off,
    void *at_val_buf, size_t at_val_off, void *c_buf, size_t c_off, void *b_buf,
    size_t b_off, void *cone_types_buf, size_t cone_types_off,
    void *cone_offsets_buf, size_t cone_offsets_off, void *x_io_buf,
    size_t x_io_off, void *s_io_buf, size_t s_io_off, void *y_io_buf,
    size_t y_io_off, void *summary_buf, size_t summary_off,
    const bm_lp_params *params)
{
    @autoreleasepool {
        lp_call call = {.op = LP_OP_SOCP,
                        .desc = desc,
                        .buf = {(__bridge id<MTLBuffer>)a_row_ptr_buf,
                                (__bridge id<MTLBuffer>)a_col_idx_buf,
                                (__bridge id<MTLBuffer>)a_val_buf,
                                (__bridge id<MTLBuffer>)at_row_ptr_buf,
                                (__bridge id<MTLBuffer>)at_col_idx_buf,
                                (__bridge id<MTLBuffer>)at_val_buf,
                                (__bridge id<MTLBuffer>)c_buf,
                                (__bridge id<MTLBuffer>)b_buf,
                                (__bridge id<MTLBuffer>)cone_types_buf,
                                (__bridge id<MTLBuffer>)cone_offsets_buf,
                                (__bridge id<MTLBuffer>)x_io_buf,
                                (__bridge id<MTLBuffer>)s_io_buf,
                                (__bridge id<MTLBuffer>)y_io_buf},
                        .off = {a_row_ptr_off, a_col_idx_off, a_val_off,
                                at_row_ptr_off, at_col_idx_off, at_val_off,
                                c_off, b_off, cone_types_off, cone_offsets_off,
                                x_io_off, s_io_off, y_io_off}};
        return run_encode_public(ctx, cb, &call, summary_buf, summary_off,
                                 params);
    }
}

// ---------------------------------------------------------------------------
// Public Synchronous APIs
// ---------------------------------------------------------------------------

bm_status bm_gpu_lp_equilibrate_f32(bm_gpu_lp *ctx,
                                    const bm_lp_equilibrate_desc *desc,
                                    void *a_row_ptr_buf, void *a_col_idx_buf,
                                    void *a_val_buf, void *dr_out_buf,
                                    void *dc_out_buf, void *a_scaled_out_buf,
                                    const bm_lp_params *params,
                                    bm_lp_equilibrate_info *info)
{
    @autoreleasepool {
        lp_call call = {.op = LP_OP_EQUIL,
                        .desc = desc,
                        .buf = {(__bridge id<MTLBuffer>)a_row_ptr_buf,
                                (__bridge id<MTLBuffer>)a_col_idx_buf,
                                (__bridge id<MTLBuffer>)a_val_buf,
                                (__bridge id<MTLBuffer>)dr_out_buf,
                                (__bridge id<MTLBuffer>)dc_out_buf,
                                (__bridge id<MTLBuffer>)a_scaled_out_buf}};
        return run_sync(ctx, &call, params, info);
    }
}

bm_status bm_gpu_lp_pdlp_f32(bm_gpu_lp *ctx, const bm_lp_pdlp_desc *desc,
                             void *a_row_ptr_buf, void *a_col_idx_buf,
                             void *a_val_buf, void *at_row_ptr_buf,
                             void *at_col_idx_buf, void *at_val_buf,
                             void *c_buf, void *l_c_buf, void *u_c_buf,
                             void *l_x_buf, void *u_x_buf, void *x_io_buf,
                             void *y_io_buf, const bm_lp_params *params,
                             bm_lp_pdlp_info *info)
{
    @autoreleasepool {
        lp_call call = {.op = LP_OP_PDLP,
                        .desc = desc,
                        .buf = {(__bridge id<MTLBuffer>)a_row_ptr_buf,
                                (__bridge id<MTLBuffer>)a_col_idx_buf,
                                (__bridge id<MTLBuffer>)a_val_buf,
                                (__bridge id<MTLBuffer>)at_row_ptr_buf,
                                (__bridge id<MTLBuffer>)at_col_idx_buf,
                                (__bridge id<MTLBuffer>)at_val_buf,
                                (__bridge id<MTLBuffer>)c_buf,
                                (__bridge id<MTLBuffer>)l_c_buf,
                                (__bridge id<MTLBuffer>)u_c_buf,
                                (__bridge id<MTLBuffer>)l_x_buf,
                                (__bridge id<MTLBuffer>)u_x_buf,
                                (__bridge id<MTLBuffer>)x_io_buf,
                                (__bridge id<MTLBuffer>)y_io_buf}};
        return run_sync(ctx, &call, params, info);
    }
}

bm_status bm_gpu_lp_qp_admm_f32(bm_gpu_lp *ctx, const bm_lp_qp_desc *desc,
                                void *p_row_ptr_buf, void *p_col_idx_buf,
                                void *p_val_buf, void *a_row_ptr_buf,
                                void *a_col_idx_buf, void *a_val_buf,
                                void *at_row_ptr_buf, void *at_col_idx_buf,
                                void *at_val_buf, void *q_buf, void *l_buf,
                                void *u_buf, void *x_io_buf, void *z_io_buf,
                                void *y_io_buf, const bm_lp_params *params,
                                bm_lp_qp_info *info)
{
    @autoreleasepool {
        lp_call call = {.op = LP_OP_QP,
                        .desc = desc,
                        .buf = {(__bridge id<MTLBuffer>)p_row_ptr_buf,
                                (__bridge id<MTLBuffer>)p_col_idx_buf,
                                (__bridge id<MTLBuffer>)p_val_buf,
                                (__bridge id<MTLBuffer>)a_row_ptr_buf,
                                (__bridge id<MTLBuffer>)a_col_idx_buf,
                                (__bridge id<MTLBuffer>)a_val_buf,
                                (__bridge id<MTLBuffer>)at_row_ptr_buf,
                                (__bridge id<MTLBuffer>)at_col_idx_buf,
                                (__bridge id<MTLBuffer>)at_val_buf,
                                (__bridge id<MTLBuffer>)q_buf,
                                (__bridge id<MTLBuffer>)l_buf,
                                (__bridge id<MTLBuffer>)u_buf,
                                (__bridge id<MTLBuffer>)x_io_buf,
                                (__bridge id<MTLBuffer>)z_io_buf,
                                (__bridge id<MTLBuffer>)y_io_buf}};
        return run_sync(ctx, &call, params, info);
    }
}

bm_status bm_gpu_lp_cone_project_f32(bm_gpu_lp *ctx,
                                     const bm_lp_cone_desc *desc,
                                     void *cone_types_buf,
                                     void *cone_offsets_buf, void *z_in_buf,
                                     void *box_l_buf, void *box_u_buf,
                                     void *x_out_buf,
                                     const bm_lp_params *params,
                                     bm_lp_cone_info *info)
{
    @autoreleasepool {
        lp_call call = {.op = LP_OP_CONE,
                        .desc = desc,
                        .buf = {(__bridge id<MTLBuffer>)cone_types_buf,
                                (__bridge id<MTLBuffer>)cone_offsets_buf,
                                (__bridge id<MTLBuffer>)z_in_buf,
                                (__bridge id<MTLBuffer>)box_l_buf,
                                (__bridge id<MTLBuffer>)box_u_buf,
                                (__bridge id<MTLBuffer>)x_out_buf}};
        return run_sync(ctx, &call, params, info);
    }
}

bm_status bm_gpu_lp_socp_f32(bm_gpu_lp *ctx, const bm_lp_socp_desc *desc,
                             void *a_row_ptr_buf, void *a_col_idx_buf,
                             void *a_val_buf, void *at_row_ptr_buf,
                             void *at_col_idx_buf, void *at_val_buf,
                             void *c_buf, void *b_buf, void *cone_types_buf,
                             void *cone_offsets_buf, void *x_io_buf,
                             void *s_io_buf, void *y_io_buf,
                             const bm_lp_params *params, bm_lp_socp_info *info)
{
    @autoreleasepool {
        lp_call call = {.op = LP_OP_SOCP,
                        .desc = desc,
                        .buf = {(__bridge id<MTLBuffer>)a_row_ptr_buf,
                                (__bridge id<MTLBuffer>)a_col_idx_buf,
                                (__bridge id<MTLBuffer>)a_val_buf,
                                (__bridge id<MTLBuffer>)at_row_ptr_buf,
                                (__bridge id<MTLBuffer>)at_col_idx_buf,
                                (__bridge id<MTLBuffer>)at_val_buf,
                                (__bridge id<MTLBuffer>)c_buf,
                                (__bridge id<MTLBuffer>)b_buf,
                                (__bridge id<MTLBuffer>)cone_types_buf,
                                (__bridge id<MTLBuffer>)cone_offsets_buf,
                                (__bridge id<MTLBuffer>)x_io_buf,
                                (__bridge id<MTLBuffer>)s_io_buf,
                                (__bridge id<MTLBuffer>)y_io_buf}};
        return run_sync(ctx, &call, params, info);
    }
}
