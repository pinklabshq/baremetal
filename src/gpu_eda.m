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
#include <baremetal/eda.h>
#include <baremetal/timing.h>

#define HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU validators and range workers from src/cpu_eda.c.
HIDDEN bm_status bm_eda_validate_hpwl(const bm_eda_hpwl_desc *desc,
                                      const uint32_t *net_ptr,
                                      const uint32_t *pin_cell,
                                      const float *pin_ox, const float *pin_oy,
                                      const float *net_weight,
                                      const float *cell_x, const float *cell_y);
HIDDEN bm_status bm_eda_cpu_hpwl_range(
    const bm_eda_hpwl_desc *desc, const uint32_t *net_ptr,
    const uint32_t *pin_cell, const float *pin_ox, const float *pin_oy,
    const float *net_weight, const float *cell_x, const float *cell_y,
    uint32_t net_lo, uint32_t net_hi, int validate_range, float *grad_x_out,
    float *grad_y_out, float *net_hpwl_out, float *net_smooth_out,
    double *hpwl_out, double *smooth_out, uint32_t threads);
HIDDEN bm_status bm_eda_validate_legalize(const bm_eda_legalize_desc *desc,
                                          const uint32_t *row_ptr,
                                          const float *row_bounds,
                                          const float *cell_x_init,
                                          const float *cell_w,
                                          const float *cell_weight);
HIDDEN bm_status bm_eda_cpu_legalize_range(
    const bm_eda_legalize_desc *desc, const uint32_t *row_ptr,
    const float *row_bounds, const float *cell_x_init, const float *cell_w,
    const float *cell_weight, uint32_t row_lo, uint32_t row_hi,
    int validate_range, float *cell_x_out, double *l1_out, double *quad_out,
    double *max_out, uint32_t threads);
HIDDEN bm_status bm_eda_validate_sta(
    const bm_eda_sta_desc *desc, const uint32_t *level_ptr,
    const uint32_t *level_pins, const uint32_t *in_ptr, const uint32_t *in_src,
    const uint32_t *out_ptr, const uint32_t *out_dst, const uint32_t *out_eid,
    const bm_eda_sta_arc *arcs, const bm_eda_sta_corner *corners,
    const float *pin_slew, const float *pi_arr_late, const float *pi_arr_early,
    const float *po_req_offset, const float *po_hold_offset);
HIDDEN bm_status bm_eda_cpu_sta_range(
    const bm_eda_sta_desc *desc, const uint32_t *level_ptr,
    const uint32_t *level_pins, const uint32_t *in_ptr, const uint32_t *in_src,
    const uint32_t *out_ptr, const uint32_t *out_dst, const uint32_t *out_eid,
    const bm_eda_sta_arc *arcs, const bm_eda_sta_corner *corners,
    const float *pin_slew, const float *pi_arr_late, const float *pi_arr_early,
    const float *po_req_offset, const float *po_hold_offset, uint32_t c_lo,
    uint32_t c_hi, float *arr_late_out, float *arr_early_out,
    float *req_late_out, float *req_early_out, float *slack_setup_out,
    float *slack_hold_out, float *corner_metrics_out, uint32_t threads);

// ---------------------------------------------------------------------------
// Constants, Validation Helpers, and Parameter Blocks
// ---------------------------------------------------------------------------

#define EDA_SPIN_TIMEOUT_NS 60000000000ull
#define EDA_TG 256u
#define EDA_ST_RANGE 1u
#define EDA_ST_NONFIN 2u
#define EDA_MAX_SCRATCH_TOTAL ((uint64_t)4u << 30)
#define EDA_PI_D 3.14159265358979323846264338327950288
#define EDA_TWO_PI_D 6.28318530717958647692528676655900577
#define EDA_ROUTE_PHASES 8u

#define EDA_HETERO_CAL_CALLS 9u
#define EDA_HETERO_RATE_WEIGHT 0.40
#define EDA_HETERO_SNAP_RATIO 1.35
#define EDA_HETERO_OH_CAP_NS 200000ull
#define EDA_HETERO_MIN_FRAC 0.08
#define EDA_HETERO_MAX_FRAC 0.992
#define EDA_HETERO_HYSTERESIS 0.015
#define EDA_HETERO_INIT_FRAC 0.80
#define EDA_HETERO_RECAL_CALLS 64u
#define EDA_HETERO_PROBE_SHIFT_MAX 6u
#define EDA_HETERO_WALL_CREEP 0.99

enum {
    EDA_OP_HPWL = 0,
    EDA_OP_LEG = 1,
    EDA_OP_STA = 2,
    EDA_OP_COUNT = 3
};

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_eda_mode m)
{
    return m >= BM_EDA_AUTO && m <= BM_EDA_HETERO;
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

typedef struct eda_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    uint64_t len;
} eda_mtl_range;

static inline int mtl_ranges_overlap(eda_mtl_range a, eda_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0ull || b.len == 0ull ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (uint64_t)(b.off - a.off) < a.len;
    return (uint64_t)(a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const eda_mtl_range *outs, size_t n_outs,
                              const eda_mtl_range *ins, size_t n_ins)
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

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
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

static uint32_t resolve_threads(const bm_eda_params *params, uint64_t work)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    const size_t cap = work > (1ull << 30) ? (size_t)(1ull << 30) : (size_t)work;
    uint32_t nt = bm_linalg_parts_for(cap);
    if (nt == 0u) nt = 1u;
    if (nt > BM_EDA_MAX_THREADS) nt = BM_EDA_MAX_THREADS;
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
    if ((f & EDA_ST_NONFIN) != 0u) return BM_ERR_NONFINITE;
    if ((f & EDA_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline float bits_to_f32(uint32_t b)
{
    float f;
    memcpy(&f, &b, sizeof f);
    return f;
}

static void host_pair_stats(const float *a, const float *b, size_t n,
                            double *rms_out, double *peak_out)
{
    double pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double va = fabs((double)a[i]);
        const double vb = fabs((double)b[i]);
        if (va > pk) pk = va;
        if (vb > pk) pk = vb;
    }
    double rms = 0.0;
    if (pk > 0.0 && n > 0u) {
        double ssq = 0.0;
        for (size_t i = 0u; i < n; i++) {
            const double qa = (double)a[i] / pk;
            const double qb = (double)b[i] / pk;
            ssq += qa * qa + qb * qb;
        }
        rms = pk * sqrt(ssq / (2.0 * (double)n));
    }
    *rms_out = rms;
    *peak_out = pk;
}

static void host_vec_stats(const float *a, size_t n, double *rms_out,
                           double *peak_out)
{
    double pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double v = fabs((double)a[i]);
        if (v > pk) pk = v;
    }
    double rms = 0.0;
    if (pk > 0.0 && n > 0u) {
        double ssq = 0.0;
        for (size_t i = 0u; i < n; i++) {
            const double q = (double)a[i] / pk;
            ssq += q * q;
        }
        rms = pk * sqrt(ssq / (double)n);
    }
    *rms_out = rms;
    *peak_out = pk;
}

static inline uint32_t log2_pow2_u32(uint32_t n)
{
    uint32_t l = 0u;
    while (n > 1u) {
        n >>= 1u;
        l++;
    }
    return l;
}

// ---------------------------------------------------------------------------
// Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct eda_hpwl_p {
    uint32_t n_cells;
    uint32_t n_nets;
    uint32_t n_pins;
    uint32_t net_lo;
    uint32_t net_hi;
    uint32_t model;
    float gamma;
    uint32_t mask; // 1=ox, 2=oy, 4=w, 8=net_hpwl, 16=net_smooth, 32=write_totals
    uint32_t n_blks;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} eda_hpwl_p;

typedef struct eda_dens_p {
    uint32_t n_cells;
    uint32_t mx;
    uint32_t my;
    uint32_t log2_mx;
    uint32_t log2_my;
    uint32_t tw_off_x;
    uint32_t tw_off_y;
    uint32_t flags;
    float die_w;
    float die_h;
    float bx;
    float by;
    float target_density;
    uint32_t mask; // 1=has_fixed, 2=has_forces
    uint32_t n_bin_blks;
    uint32_t n_cell_blks;
} eda_dens_p;

typedef struct eda_place_p {
    uint32_t n_cells;
    uint32_t iter;
    uint32_t n_blks;
    uint32_t pad0;
    float die_w;
    float die_h;
    float init_lambda;
    float lambda_mult;
    float init_step;
    float min_step;
    float max_step;
    float pad1;
} eda_place_p;

typedef struct eda_leg_p {
    uint32_t n_rows;
    uint32_t n_cells;
    uint32_t row_lo;
    uint32_t row_hi;
    float x_min;
    float x_max;
    float site_width;
    uint32_t mask; // 1=row_bounds, 2=cell_weight
    uint32_t cell_lo;
    uint32_t cell_hi;
    uint32_t pad0;
    uint32_t pad1;
} eda_leg_p;

typedef struct eda_sta_p {
    uint32_t n_pins;
    uint32_t n_edges;
    uint32_t n_levels;
    uint32_t n_corners;
    uint32_t c_lo;
    uint32_t c_hi;
    uint32_t lvl_k0;
    uint32_t lvl_k1;
    uint32_t mask; // 1=slew, 2=pi_l, 4=pi_e, 8=po_r, 16=po_h
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} eda_sta_p;

typedef struct eda_route_p {
    uint32_t gx;
    uint32_t gy;
    uint32_t n_layers;
    uint32_t n_nets;
    uint32_t detour_r;
    uint32_t max_z;
    uint32_t via_cost;
    uint32_t pen;
    uint32_t hstep;
    uint32_t phase;
    uint32_t use_soft;
    uint32_t check_ovf;
} eda_route_p;

typedef struct eda_sum_p {
    uint32_t n0;
    uint32_t n1;
    uint32_t kind; // 0=pair f32, 1=single f32, 2=pair u32
    uint32_t pad0;
} eda_sum_p;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal 3.1 Shaders (MTLMathModeSafe, Zero Apple Compute)
// ---------------------------------------------------------------------------

static NSString *eda_msl_part1(void)
{
    return @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "#define EDA_TG 256u\n"
    "#define EDA_ST_RANGE 1u\n"
    "#define EDA_ST_NONFIN 2u\n"
    "#define EDA_ROUTE_BASE_COST 16u\n"
    "#define EDA_ROUTE_MAX_EDGE_COST 1000000u\n"
    "#define EDA_ROUTE_PHASES 8u\n"
    "\n"
    "// 48-bit Knuth double-float arithmetic (exact under MTLMathModeSafe).\n"
    "static inline float2 df_two_sum(float a, float b) {\n"
    "    const float s = a + b;\n"
    "    const float bb = s - a;\n"
    "    const float e = (a - (s - bb)) + (b - bb);\n"
    "    return float2(s, e);\n"
    "}\n"
    "static inline float2 df_quick_two_sum(float a, float b) {\n"
    "    const float s = a + b;\n"
    "    return float2(s, b - (s - a));\n"
    "}\n"
    "static inline float2 df_add(float2 a, float2 b) {\n"
    "    const float2 s = df_two_sum(a.x, b.x);\n"
    "    const float2 t = df_two_sum(a.y, b.y);\n"
    "    const float2 u = df_quick_two_sum(s.x, s.y + t.x);\n"
    "    return df_quick_two_sum(u.x, u.y + t.y);\n"
    "}\n"
    "static inline float2 df_add_f(float2 a, float b) {\n"
    "    const float2 s = df_two_sum(a.x, b);\n"
    "    return df_quick_two_sum(s.x, s.y + a.y);\n"
    "}\n"
    "static inline float2 df_sub(float2 a, float2 b) {\n"
    "    return df_add(a, float2(-b.x, -b.y));\n"
    "}\n"
    "static inline float2 df_mul_f(float2 a, float b) {\n"
    "    const float p = a.x * b;\n"
    "    const float e = fma(a.x, b, -p);\n"
    "    return df_quick_two_sum(p, fma(a.y, b, e));\n"
    "}\n"
    "static inline float2 df_mul(float2 a, float2 b) {\n"
    "    const float p = a.x * b.x;\n"
    "    const float e = fma(a.x, b.x, -p);\n"
    "    return df_quick_two_sum(p, fma(a.x, b.y, fma(a.y, b.x, e)));\n"
    "}\n"
    "static inline float2 df_div(float2 a, float2 b) {\n"
    "    const float q1 = a.x / b.x;\n"
    "    const float2 r = df_sub(a, df_mul_f(b, q1));\n"
    "    const float q2 = r.x / b.x;\n"
    "    const float2 r2 = df_sub(r, df_mul_f(b, q2));\n"
    "    const float q3 = r2.x / b.x;\n"
    "    const float2 s = df_quick_two_sum(q1, q2);\n"
    "    return df_add_f(s, q3);\n"
    "}\n"
    "static inline bool df_gt(float2 a, float2 b) {\n"
    "    const float2 d = df_sub(a, b);\n"
    "    return (d.x > 0.0f) || (d.x == 0.0f && d.y > 0.0f);\n"
    "}\n"
    "static inline bool df_ratio_gt(float2 q0, float2 e0, float2 q1, float2 e1) {\n"
    "    if (q0.x == 0.0f && q0.y == 0.0f) return (q1.x < 0.0f) || (q1.x == 0.0f && q1.y < 0.0f);\n"
    "    if (q1.x == 0.0f && q1.y == 0.0f) return (q0.x > 0.0f) || (q0.x == 0.0f && q0.y > 0.0f);\n"
    "    const float aq0 = fabs(q0.x), aq1 = fabs(q1.x);\n"
    "    if (aq0 > 1.0e-15f && aq0 < 1.0e15f && aq1 > 1.0e-15f && aq1 < 1.0e15f &&\n"
    "        e0.x > 1.0e-15f && e0.x < 1.0e15f && e1.x > 1.0e-15f && e1.x < 1.0e15f) {\n"
    "        return df_gt(df_mul(q0, e1), df_mul(q1, e0));\n"
    "    }\n"
    "    return df_gt(df_div(q0, e0), df_div(q1, e1));\n"
    "}\n"
    "static inline void eda_atomic_add_checked(device atomic<float> *dst, float v,\n"
    "                                          device atomic_uint *st_buf) {\n"
    "    const float prev = atomic_fetch_add_explicit(dst, v, memory_order_relaxed);\n"
    "    if (!isfinite(prev + v)) {\n"
    "        atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "static inline float2 df_simd_sum(float2 v) {\n"
    "    for (ushort d = 16u; d > 0u; d >>= 1u) {\n"
    "        const float hi = simd_shuffle_down(v.x, d);\n"
    "        const float lo = simd_shuffle_down(v.y, d);\n"
    "        v = df_add(v, float2(hi, lo));\n"
    "    }\n"
    "    return v;\n"
    "}\n"
    "\n"
    "// Scaled sum-of-squares accumulator (direct / sc, overflow/FTZ-proof).\n"
    "static inline void ssq_add(thread float &sc, thread float &ssq, float v) {\n"
    "    const float a = fabs(v);\n"
    "    if (a == 0.0f) return;\n"
    "    if (a > sc) {\n"
    "        const float r = sc / a;\n"
    "        ssq = fma(ssq, r * r, 1.0f);\n"
    "        sc = a;\n"
    "    } else {\n"
    "        const float r = a / sc;\n"
    "        ssq = fma(r, r, ssq);\n"
    "    }\n"
    "}\n"
    "static inline void ssq_merge(thread float &sc, thread float &ssq, float bsc, float bssq) {\n"
    "    if (bsc == 0.0f) return;\n"
    "    if (sc == 0.0f) { sc = bsc; ssq = bssq; return; }\n"
    "    if (bsc > sc) {\n"
    "        const float r = sc / bsc;\n"
    "        ssq = fma(ssq, r * r, bssq);\n"
    "        sc = bsc;\n"
    "    } else {\n"
    "        const float r = bsc / sc;\n"
    "        ssq = fma(bssq, r * r, ssq);\n"
    "    }\n"
    "}\n"
    "\n"
    "struct HpwlP {\n"
    "    uint n_cells, n_nets, n_pins, net_lo, net_hi, model;\n"
    "    float gamma;\n"
    "    uint mask, n_blks, p0, p1, p2;\n"
    "};\n"
    "struct DensP {\n"
    "    uint n_cells, mx, my, log2_mx, log2_my, tw_off_x, tw_off_y, flags;\n"
    "    float die_w, die_h, bx, by, target_density;\n"
    "    uint mask, n_bin_blks, n_cell_blks;\n"
    "};\n"
    "struct PlaceP {\n"
    "    uint n_cells, iter, n_blks, p0;\n"
    "    float die_w, die_h, init_lambda, lambda_mult, init_step, min_step, max_step, p1;\n"
    "};\n"
    "struct LegP {\n"
    "    uint n_rows, n_cells, row_lo, row_hi;\n"
    "    float x_min, x_max, site_width;\n"
    "    uint mask, cell_lo, cell_hi, p0, p1;\n"
    "};\n"
    "struct StaArc {\n"
    "    float d0, k_slew, k_cap, c_load, r_drv, c_wire, rc_pi, early_ratio;\n"
    "};\n"
    "struct StaCorner {\n"
    "    float ds_l, ds_e, rc_l, rc_e, slew_sc, t_clk, s_mgn, h_mgn;\n"
    "};\n"
    "struct StaP {\n"
    "    uint n_pins, n_edges, n_levels, n_corners, c_lo, c_hi, lvl_k0, lvl_k1, mask, p0, p1, p2;\n"
    "};\n"
    "struct RouteNet { uint x0, y0, x1, y1; };\n"
    "struct RoutePath { uint kind, bend_x, bend_y, length, layer_h, layer_v, via_count, cost_lo; };\n"
    "struct RouteP {\n"
    "    uint gx, gy, n_layers, n_nets, detour_r, max_z, via_cost, pen, hstep, phase, use_soft, check_ovf;\n"
    "};\n"
    "struct SumP { uint n0, n1, kind, p0; };\n"
    "\n"
    "kernel void eda_zero_u32(device uint *buf [[buffer(0)]],\n"
    "                         constant uint &n [[buffer(1)]],\n"
    "                         uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < n) buf[gid] = 0u;\n"
    "}\n"
    "\n"
    "kernel void eda_summary(device const float *a [[buffer(0)]],\n"
    "                        device const float *b [[buffer(1)]],\n"
    "                        device const uint *ua [[buffer(2)]],\n"
    "                        device const uint *ub [[buffer(3)]],\n"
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
    "            sum_out[3] = ((st & EDA_ST_NONFIN) != 0u) ? 1.0f : 2.0f;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    float sc = 0.0f, ssq = 0.0f;\n"
    "    ulong total_cnt = 0ul;\n"
    "    if (P.kind == 0u) {\n"
    "        total_cnt = ulong(P.n0) * 2ul;\n"
    "        for (uint i = tid; i < P.n0; i += EDA_TG) {\n"
    "            ssq_add(sc, ssq, a[i]);\n"
    "            ssq_add(sc, ssq, b[i]);\n"
    "        }\n"
    "    } else if (P.kind == 1u) {\n"
    "        total_cnt = ulong(P.n0);\n"
    "        for (uint i = tid; i < P.n0; i += EDA_TG) ssq_add(sc, ssq, a[i]);\n"
    "    } else {\n"
    "        total_cnt = ulong(P.n0) + ulong(P.n1);\n"
    "        for (uint i = tid; i < P.n0; i += EDA_TG) ssq_add(sc, ssq, float(ua[i]));\n"
    "        for (uint i = tid; i < P.n1; i += EDA_TG) ssq_add(sc, ssq, float(ub[i]));\n"
    "    }\n"
    "    for (ushort d = 16u; d > 0u; d >>= 1u) {\n"
    "        const float bsc = simd_shuffle_down(sc, d);\n"
    "        const float bssq = simd_shuffle_down(ssq, d);\n"
    "        ssq_merge(sc, ssq, bsc, bssq);\n"
    "    }\n"
    "    threadgroup float tg_sc[8], tg_ssq[8];\n"
    "    if (sgl == 0u) { tg_sc[sg] = sc; tg_ssq[sg] = ssq; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float msc = 0.0f, mssq = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) ssq_merge(msc, mssq, tg_sc[k], tg_ssq[k]);\n"
    "        const float rms = (msc > 0.0f && total_cnt > 0ul) ? (msc * sqrt(mssq / float(total_cnt))) : 0.0f;\n"
    "        sum_out[0] = rms;\n"
    "        sum_out[1] = msc;\n"
    "        sum_out[2] = as_type<float>(st_buf[4]);\n"
    "        sum_out[3] = 0.0f;\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------- Pillar 1: HPWL & WA/LSE Netlist Gradient ----------------\n"
    "kernel void eda_val_hpwl(device const uint *net_ptr [[buffer(0)]],\n"
    "                         device const uint *pin_cell [[buffer(1)]],\n"
    "                         device const float *pin_ox [[buffer(2)]],\n"
    "                         device const float *pin_oy [[buffer(3)]],\n"
    "                         device const float *net_w [[buffer(4)]],\n"
    "                         device const float *cx [[buffer(5)]],\n"
    "                         device const float *cy [[buffer(6)]],\n"
    "                         device atomic_uint *st_buf [[buffer(7)]],\n"
    "                         constant HpwlP &P [[buffer(8)]],\n"
    "                         uint gid [[thread_position_in_grid]]) {\n"
    "    uint fl = 0u;\n"
    "    if (gid < P.n_cells) {\n"
    "        if (!isfinite(cx[gid]) || !isfinite(cy[gid])) fl |= EDA_ST_NONFIN;\n"
    "    }\n"
    "    const uint pin_hi = (P.p1 != 0u) ? P.p1 : P.n_pins;\n"
    "    const uint p = P.p0 + gid;\n"
    "    if (p < pin_hi) {\n"
    "        if (pin_cell[p] >= P.n_cells) fl |= EDA_ST_RANGE;\n"
    "        if ((P.mask & 1u) != 0u && !isfinite(pin_ox[p])) fl |= EDA_ST_NONFIN;\n"
    "        if ((P.mask & 2u) != 0u && !isfinite(pin_oy[p])) fl |= EDA_ST_NONFIN;\n"
    "    }\n"
    "    const uint e = P.net_lo + gid;\n"
    "    if (e < P.net_hi) {\n"
    "        if (net_ptr[e] > net_ptr[e + 1u]) fl |= EDA_ST_RANGE;\n"
    "        if ((P.mask & 4u) != 0u) {\n"
    "            const float w = net_w[e];\n"
    "            if (!isfinite(w)) fl |= EDA_ST_NONFIN;\n"
    "            else if (w < 0.0f) fl |= EDA_ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    if (gid == 0u) {\n"
    "        if (net_ptr[0] != 0u || net_ptr[P.n_nets] != P.n_pins) fl |= EDA_ST_RANGE;\n"
    "    }\n"
    "    if (fl != 0u) atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void eda_wl_net_small(device const uint *net_ptr [[buffer(0)]],\n"
    "                             device const uint *pin_cell [[buffer(1)]],\n"
    "                             device const float *pin_ox [[buffer(2)]],\n"
    "                             device const float *pin_oy [[buffer(3)]],\n"
    "                             device const float *net_w [[buffer(4)]],\n"
    "                             device const float *cx [[buffer(5)]],\n"
    "                             device const float *cy [[buffer(6)]],\n"
    "                             device atomic<float> *gx_out [[buffer(7)]],\n"
    "                             device atomic<float> *gy_out [[buffer(8)]],\n"
    "                             device float *net_hpwl [[buffer(9)]],\n"
    "                             device float *net_smooth [[buffer(10)]],\n"
    "                             device uint *large_nets [[buffer(11)]],\n"
    "                             device atomic_uint *large_cnt [[buffer(12)]],\n"
    "                             device float4 *blk_tot [[buffer(13)]],\n"
    "                             device atomic_uint *st_buf [[buffer(14)]],\n"
    "                             constant HpwlP &P [[buffer(15)]],\n"
    "                             uint tgid [[threadgroup_position_in_grid]],\n"
    "                             uint tid [[thread_index_in_threadgroup]],\n"
    "                             uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                             uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    const uint st = atomic_load_explicit(&st_buf[0], memory_order_relaxed);\n"
    "    float2 h_acc = float2(0.0f), s_acc = float2(0.0f);\n"
    "    const uint e = P.net_lo + tgid * EDA_TG + tid;\n"
    "    if (st == 0u && e < P.net_hi) {\n"
    "        const uint p0 = net_ptr[e], p1 = net_ptr[e + 1u];\n"
    "        const uint deg = p1 - p0;\n"
    "        const float we = ((P.mask & 4u) != 0u) ? net_w[e] : 1.0f;\n"
    "        if (deg <= 1u || we == 0.0f) {\n"
    "            if ((P.mask & 8u) != 0u) net_hpwl[e] = 0.0f;\n"
    "            if ((P.mask & 16u) != 0u) net_smooth[e] = 0.0f;\n"
    "        } else if (deg > 64u) {\n"
    "            const uint slot = atomic_fetch_add_explicit(&large_cnt[0], 1u, memory_order_relaxed);\n"
    "            large_nets[slot] = e;\n"
    "        } else if (deg == 2u) {\n"
    "            const bool has_ox = (P.mask & 1u) != 0u, has_oy = (P.mask & 2u) != 0u;\n"
    "            const uint c0 = pin_cell[p0], c1 = pin_cell[p0 + 1u];\n"
    "            const float x0 = has_ox ? (cx[c0] + pin_ox[p0]) : cx[c0];\n"
    "            const float x1 = has_ox ? (cx[c1] + pin_ox[p0 + 1u]) : cx[c1];\n"
    "            const float y0 = has_oy ? (cy[c0] + pin_oy[p0]) : cy[c0];\n"
    "            const float y1 = has_oy ? (cy[c1] + pin_oy[p0 + 1u]) : cy[c1];\n"
    "            const float hx = fabs(x1 - x0), hy = fabs(y1 - y0);\n"
    "            if (!isfinite(hx) || !isfinite(hy)) {\n"
    "                atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "            } else {\n"
    "                const float gam = P.gamma;\n"
    "                const float ax = -hx / gam, ay = -hy / gam;\n"
    "                const float ex = (ax > -88.0f) ? exp(ax) : 0.0f;\n"
    "                const float ey = (ay > -88.0f) ? exp(ay) : 0.0f;\n"
    "                const float sx = 1.0f + ex, sy = 1.0f + ey;\n"
    "                const bool is_wa = (P.model == 0u);\n"
    "                float wx, wy, gxm, gym;\n"
    "                if (is_wa) {\n"
    "                    const float rx = (1.0f - ex) / sx, ry = (1.0f - ey) / sy;\n"
    "                    wx = hx * rx; wy = hy * ry;\n"
    "                    gxm = (hx == 0.0f) ? 0.0f : (rx + (2.0f * hx * ex) / (gam * sx * sx));\n"
    "                    gym = (hy == 0.0f) ? 0.0f : (ry + (2.0f * hy * ey) / (gam * sy * sy));\n"
    "                } else {\n"
    "                    wx = hx + 2.0f * gam * log(sx); wy = hy + 2.0f * gam * log(sy);\n"
    "                    gxm = (hx == 0.0f) ? 0.0f : (1.0f - ex) / sx;\n"
    "                    gym = (hy == 0.0f) ? 0.0f : (1.0f - ey) / sy;\n"
    "                }\n"
    "                const float w_hpwl = we * (hx + hy), w_sm = we * (wx + wy);\n"
    "                if (!isfinite(w_hpwl) || !isfinite(w_sm)) {\n"
    "                    atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "                } else {\n"
    "                    h_acc = float2(w_hpwl, 0.0f); s_acc = float2(w_sm, 0.0f);\n"
    "                    if ((P.mask & 8u) != 0u) net_hpwl[e] = w_hpwl;\n"
    "                    if ((P.mask & 16u) != 0u) net_smooth[e] = w_sm;\n"
    "                    if (c0 != c1) {\n"
    "                        const float fgx = we * ((x1 >= x0) ? gxm : -gxm);\n"
    "                        const float fgy = we * ((y1 >= y0) ? gym : -gym);\n"
    "                        if (!isfinite(fgx) || !isfinite(fgy)) {\n"
    "                            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "                        } else {\n"
    "                            if (fgx != 0.0f) {\n"
    "                                eda_atomic_add_checked(&gx_out[c1], fgx, st_buf);\n"
    "                                eda_atomic_add_checked(&gx_out[c0], -fgx, st_buf);\n"
    "                            }\n"
    "                            if (fgy != 0.0f) {\n"
    "                                eda_atomic_add_checked(&gy_out[c1], fgy, st_buf);\n"
    "                                eda_atomic_add_checked(&gy_out[c0], -fgy, st_buf);\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        } else if (deg <= 8u) {\n"
    "            const bool has_ox = (P.mask & 1u) != 0u, has_oy = (P.mask & 2u) != 0u;\n"
    "            uint cid[8];\n"
    "            float px[8], py[8];\n"
    "            float4 ev[8];\n"
    "            float xmin = FLT_MAX, xmax = -FLT_MAX, ymin = FLT_MAX, ymax = -FLT_MAX;\n"
    "            for (uint k = 0u; k < deg; k++) {\n"
    "                const uint p = p0 + k;\n"
    "                const uint c = pin_cell[p];\n"
    "                cid[k] = c;\n"
    "                const float xp = has_ox ? (cx[c] + pin_ox[p]) : cx[c];\n"
    "                const float yp = has_oy ? (cy[c] + pin_oy[p]) : cy[c];\n"
    "                px[k] = xp; py[k] = yp;\n"
    "                xmin = min(xmin, xp); xmax = max(xmax, xp);\n"
    "                ymin = min(ymin, yp); ymax = max(ymax, yp);\n"
    "            }\n"
    "            const float hx = xmax - xmin, hy = ymax - ymin;\n"
    "            if (!isfinite(hx) || !isfinite(hy)) {\n"
    "                atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "            } else {\n"
    "                const float gam = P.gamma;\n"
    "                const bool is_wa = (P.model == 0u);\n"
    "                float2 sxp = float2(0.0f), sxm = float2(0.0f), nxp = float2(0.0f), nxm = float2(0.0f);\n"
    "                float2 syp = float2(0.0f), sym = float2(0.0f), nyp = float2(0.0f), nym = float2(0.0f);\n"
    "                for (uint k = 0u; k < deg; k++) {\n"
    "                    const float xp = px[k], yp = py[k];\n"
    "                    const float axp = (xp - xmax) / gam, axm = (xmin - xp) / gam;\n"
    "                    const float ayp = (yp - ymax) / gam, aym = (ymin - yp) / gam;\n"
    "                    const float epx = (axp > -88.0f) ? exp(axp) : 0.0f;\n"
    "                    const float emx = (axm > -88.0f) ? exp(axm) : 0.0f;\n"
    "                    const float epy = (ayp > -88.0f) ? exp(ayp) : 0.0f;\n"
    "                    const float emy = (aym > -88.0f) ? exp(aym) : 0.0f;\n"
    "                    ev[k] = float4(epx, emx, epy, emy);\n"
    "                    sxp = df_add_f(sxp, epx); sxm = df_add_f(sxm, emx);\n"
    "                    syp = df_add_f(syp, epy); sym = df_add_f(sym, emy);\n"
    "                    if (is_wa) {\n"
    "                        if (epx != 0.0f) nxp = df_add_f(nxp, (xp - xmax) * epx);\n"
    "                        if (emx != 0.0f) nxm = df_add_f(nxm, (xp - xmin) * emx);\n"
    "                        if (epy != 0.0f) nyp = df_add_f(nyp, (yp - ymax) * epy);\n"
    "                        if (emy != 0.0f) nym = df_add_f(nym, (yp - ymin) * emy);\n"
    "                    }\n"
    "                }\n"
    "                const float w_hpwl = we * (hx + hy);\n"
    "                float muxp = 0.0f, muxm = 0.0f, muyp = 0.0f, muym = 0.0f, w_sm = 0.0f;\n"
    "                if (is_wa) {\n"
    "                    muxp = df_div(nxp, sxp).x; muxm = df_div(nxm, sxm).x;\n"
    "                    muyp = df_div(nyp, syp).x; muym = df_div(nym, sym).x;\n"
    "                    w_sm = we * ((hx + muxp - muxm) + (hy + muyp - muym));\n"
    "                } else {\n"
    "                    w_sm = we * ((hx + gam * (log(sxp.x) + log(sxm.x))) +\n"
    "                                 (hy + gam * (log(syp.x) + log(sym.x))));\n"
    "                }\n"
    "                if (!isfinite(w_hpwl) || !isfinite(w_sm)) {\n"
    "                    atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "                } else {\n"
    "                    h_acc = float2(w_hpwl, 0.0f); s_acc = float2(w_sm, 0.0f);\n"
    "                    if ((P.mask & 8u) != 0u) net_hpwl[e] = w_hpwl;\n"
    "                    if ((P.mask & 16u) != 0u) net_smooth[e] = w_sm;\n"
    "                    for (uint k = 0u; k < deg; k++) {\n"
    "                        const uint c = cid[k];\n"
    "                        const float xp = px[k], yp = py[k];\n"
    "                        const float4 ee = ev[k];\n"
    "                        float gx = 0.0f, gy = 0.0f;\n"
    "                        if (is_wa) {\n"
    "                            if (ee.x != 0.0f) gx += (ee.x / sxp.x) * (1.0f + ((xp - xmax) - muxp) / gam);\n"
    "                            if (ee.y != 0.0f) gx -= (ee.y / sxm.x) * (1.0f - ((xp - xmin) - muxm) / gam);\n"
    "                            if (ee.z != 0.0f) gy += (ee.z / syp.x) * (1.0f + ((yp - ymax) - muyp) / gam);\n"
    "                            if (ee.w != 0.0f) gy -= (ee.w / sym.x) * (1.0f - ((yp - ymin) - muym) / gam);\n"
    "                        } else {\n"
    "                            gx = ee.x / sxp.x - ee.y / sxm.x;\n"
    "                            gy = ee.z / syp.x - ee.w / sym.x;\n"
    "                        }\n"
    "                        const float fgx = we * gx, fgy = we * gy;\n"
    "                        if (!isfinite(fgx) || !isfinite(fgy)) {\n"
    "                            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "                        } else {\n"
    "                            if (fgx != 0.0f) eda_atomic_add_checked(&gx_out[c], fgx, st_buf);\n"
    "                            if (fgy != 0.0f) eda_atomic_add_checked(&gy_out[c], fgy, st_buf);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        } else {\n"
    "            const bool has_ox = (P.mask & 1u) != 0u;\n"
    "            const bool has_oy = (P.mask & 2u) != 0u;\n"
    "            float xmin = FLT_MAX, xmax = -FLT_MAX, ymin = FLT_MAX, ymax = -FLT_MAX;\n"
    "            for (uint p = p0; p < p1; p++) {\n"
    "                const uint c = pin_cell[p];\n"
    "                const float xp = has_ox ? (cx[c] + pin_ox[p]) : cx[c];\n"
    "                const float yp = has_oy ? (cy[c] + pin_oy[p]) : cy[c];\n"
    "                xmin = min(xmin, xp); xmax = max(xmax, xp);\n"
    "                ymin = min(ymin, yp); ymax = max(ymax, yp);\n"
    "            }\n"
    "            const float hx = xmax - xmin, hy = ymax - ymin;\n"
    "            if (!isfinite(hx) || !isfinite(hy)) {\n"
    "                atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "            } else {\n"
    "                const float gam = P.gamma;\n"
    "                const bool is_wa = (P.model == 0u);\n"
    "                float2 sxp = float2(0.0f), sxm = float2(0.0f), nxp = float2(0.0f), nxm = float2(0.0f);\n"
    "                float2 syp = float2(0.0f), sym = float2(0.0f), nyp = float2(0.0f), nym = float2(0.0f);\n"
    "                for (uint p = p0; p < p1; p++) {\n"
    "                    const uint c = pin_cell[p];\n"
    "                    const float xp = has_ox ? (cx[c] + pin_ox[p]) : cx[c];\n"
    "                    const float yp = has_oy ? (cy[c] + pin_oy[p]) : cy[c];\n"
    "                    const float axp = (xp - xmax) / gam, axm = (xmin - xp) / gam;\n"
    "                    const float ayp = (yp - ymax) / gam, aym = (ymin - yp) / gam;\n"
    "                    const float epx = (axp > -88.0f) ? exp(axp) : 0.0f;\n"
    "                    const float emx = (axm > -88.0f) ? exp(axm) : 0.0f;\n"
    "                    const float epy = (ayp > -88.0f) ? exp(ayp) : 0.0f;\n"
    "                    const float emy = (aym > -88.0f) ? exp(aym) : 0.0f;\n"
    "                    sxp = df_add_f(sxp, epx); sxm = df_add_f(sxm, emx);\n"
    "                    syp = df_add_f(syp, epy); sym = df_add_f(sym, emy);\n"
    "                    if (is_wa) {\n"
    "                        if (epx != 0.0f) nxp = df_add_f(nxp, (xp - xmax) * epx);\n"
    "                        if (emx != 0.0f) nxm = df_add_f(nxm, (xp - xmin) * emx);\n"
    "                        if (epy != 0.0f) nyp = df_add_f(nyp, (yp - ymax) * epy);\n"
    "                        if (emy != 0.0f) nym = df_add_f(nym, (yp - ymin) * emy);\n"
    "                    }\n"
    "                }\n"
    "                const float w_hpwl = we * (hx + hy);\n"
    "                float muxp = 0.0f, muxm = 0.0f, muyp = 0.0f, muym = 0.0f;\n"
    "                float w_sm = 0.0f;\n"
    "                if (is_wa) {\n"
    "                    muxp = df_div(nxp, sxp).x; muxm = df_div(nxm, sxm).x;\n"
    "                    muyp = df_div(nyp, syp).x; muym = df_div(nym, sym).x;\n"
    "                    w_sm = we * ((hx + muxp - muxm) + (hy + muyp - muym));\n"
    "                } else {\n"
    "                    w_sm = we * ((hx + gam * (log(sxp.x) + log(sxm.x))) +\n"
    "                                 (hy + gam * (log(syp.x) + log(sym.x))));\n"
    "                }\n"
    "                if (!isfinite(w_hpwl) || !isfinite(w_sm)) {\n"
    "                    atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "                } else {\n"
    "                    h_acc = float2(w_hpwl, 0.0f); s_acc = float2(w_sm, 0.0f);\n"
    "                    if ((P.mask & 8u) != 0u) net_hpwl[e] = w_hpwl;\n"
    "                    if ((P.mask & 16u) != 0u) net_smooth[e] = w_sm;\n"
    "                    for (uint p = p0; p < p1; p++) {\n"
    "                        const uint c = pin_cell[p];\n"
    "                        const float xp = has_ox ? (cx[c] + pin_ox[p]) : cx[c];\n"
    "                        const float yp = has_oy ? (cy[c] + pin_oy[p]) : cy[c];\n"
    "                        const float axp = (xp - xmax) / gam, axm = (xmin - xp) / gam;\n"
    "                        const float ayp = (yp - ymax) / gam, aym = (ymin - yp) / gam;\n"
    "                        const float epx = (axp > -88.0f) ? exp(axp) : 0.0f;\n"
    "                        const float emx = (axm > -88.0f) ? exp(axm) : 0.0f;\n"
    "                        const float epy = (ayp > -88.0f) ? exp(ayp) : 0.0f;\n"
    "                        const float emy = (aym > -88.0f) ? exp(aym) : 0.0f;\n"
    "                        float gx = 0.0f, gy = 0.0f;\n"
    "                        if (is_wa) {\n"
    "                            if (epx != 0.0f) gx += (epx / sxp.x) * (1.0f + ((xp - xmax) - muxp) / gam);\n"
    "                            if (emx != 0.0f) gx -= (emx / sxm.x) * (1.0f - ((xp - xmin) - muxm) / gam);\n"
    "                            if (epy != 0.0f) gy += (epy / syp.x) * (1.0f + ((yp - ymax) - muyp) / gam);\n"
    "                            if (emy != 0.0f) gy -= (emy / sym.x) * (1.0f - ((yp - ymin) - muym) / gam);\n"
    "                        } else {\n"
    "                            gx = epx / sxp.x - emx / sxm.x;\n"
    "                            gy = epy / syp.x - emy / sym.x;\n"
    "                        }\n"
    "                        const float fgx = we * gx, fgy = we * gy;\n"
    "                        if (!isfinite(fgx) || !isfinite(fgy)) {\n"
    "                            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "                        } else {\n"
    "                            if (fgx != 0.0f) eda_atomic_add_checked(&gx_out[c], fgx, st_buf);\n"
    "                            if (fgy != 0.0f) eda_atomic_add_checked(&gy_out[c], fgy, st_buf);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    h_acc = df_simd_sum(h_acc);\n"
    "    s_acc = df_simd_sum(s_acc);\n"
    "    threadgroup float2 sg_h[8], sg_s[8];\n"
    "    if (sgl == 0u) { sg_h[sg] = h_acc; sg_s[sg] = s_acc; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float2 th = float2(0.0f), ts = float2(0.0f);\n"
    "        for (uint k = 0u; k < 8u; k++) { th = df_add(th, sg_h[k]); ts = df_add(ts, sg_s[k]); }\n"
    "        blk_tot[tgid] = float4(th.x, th.y, ts.x, ts.y);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void eda_wl_large_prep(device const uint *large_cnt [[buffer(0)]],\n"
    "                              device uint *ind_args [[buffer(1)]],\n"
    "                              uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid == 0u) { ind_args[0] = large_cnt[0]; ind_args[1] = 1u; ind_args[2] = 1u; }\n"
    "}\n"
    "\n"
    "kernel void eda_wl_net_large(device const uint *net_ptr [[buffer(0)]],\n"
    "                             device const uint *pin_cell [[buffer(1)]],\n"
    "                             device const float *pin_ox [[buffer(2)]],\n"
    "                             device const float *pin_oy [[buffer(3)]],\n"
    "                             device const float *net_w [[buffer(4)]],\n"
    "                             device const float *cx [[buffer(5)]],\n"
    "                             device const float *cy [[buffer(6)]],\n"
    "                             device atomic<float> *gx_out [[buffer(7)]],\n"
    "                             device atomic<float> *gy_out [[buffer(8)]],\n"
    "                             device float *net_hpwl [[buffer(9)]],\n"
    "                             device float *net_smooth [[buffer(10)]],\n"
    "                             device const uint *large_nets [[buffer(11)]],\n"
    "                             device float4 *large_tot [[buffer(12)]],\n"
    "                             device atomic_uint *st_buf [[buffer(13)]],\n"
    "                             constant HpwlP &P [[buffer(14)]],\n"
    "                             uint tgid [[threadgroup_position_in_grid]],\n"
    "                             uint tid [[thread_index_in_threadgroup]],\n"
    "                             uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                             uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    const uint e = large_nets[tgid];\n"
    "    const uint p0 = net_ptr[e], p1 = net_ptr[e + 1u];\n"
    "    const float we = ((P.mask & 4u) != 0u) ? net_w[e] : 1.0f;\n"
    "    const bool has_ox = (P.mask & 1u) != 0u, has_oy = (P.mask & 2u) != 0u;\n"
    "    float xmn = FLT_MAX, xmx = -FLT_MAX, ymn = FLT_MAX, ymx = -FLT_MAX;\n"
    "    for (uint p = p0 + tid; p < p1; p += EDA_TG) {\n"
    "        const uint c = pin_cell[p];\n"
    "        const float xp = has_ox ? (cx[c] + pin_ox[p]) : cx[c];\n"
    "        const float yp = has_oy ? (cy[c] + pin_oy[p]) : cy[c];\n"
    "        xmn = min(xmn, xp); xmx = max(xmx, xp);\n"
    "        ymn = min(ymn, yp); ymx = max(ymx, yp);\n"
    "    }\n"
    "    xmn = simd_min(xmn); xmx = simd_max(xmx);\n"
    "    ymn = simd_min(ymn); ymx = simd_max(ymx);\n"
    "    threadgroup float tg_f[32];\n"
    "    if (sgl == 0u) {\n"
    "        tg_f[sg] = xmn; tg_f[8u + sg] = xmx;\n"
    "        tg_f[16u + sg] = ymn; tg_f[24u + sg] = ymx;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float a = tg_f[0], b = tg_f[8], c = tg_f[16], d = tg_f[24];\n"
    "        for (uint k = 1u; k < 8u; k++) {\n"
    "            a = min(a, tg_f[k]); b = max(b, tg_f[8u + k]);\n"
    "            c = min(c, tg_f[16u + k]); d = max(d, tg_f[24u + k]);\n"
    "        }\n"
    "        tg_f[0] = a; tg_f[1] = b; tg_f[2] = c; tg_f[3] = d;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const float xmin = tg_f[0], xmax = tg_f[1], ymin = tg_f[2], ymax = tg_f[3];\n"
    "    const float hx = xmax - xmin, hy = ymax - ymin;\n"
    "    if (!isfinite(hx) || !isfinite(hy)) {\n"
    "        if (tid == 0u) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "            large_tot[tgid] = float4(0.0f);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    const float gam = P.gamma;\n"
    "    const bool is_wa = (P.model == 0u);\n"
    "    float2 sxp = float2(0.0f), sxm = float2(0.0f), nxp = float2(0.0f), nxm = float2(0.0f);\n"
    "    float2 syp = float2(0.0f), sym = float2(0.0f), nyp = float2(0.0f), nym = float2(0.0f);\n"
    "    for (uint p = p0 + tid; p < p1; p += EDA_TG) {\n"
    "        const uint c = pin_cell[p];\n"
    "        const float xp = has_ox ? (cx[c] + pin_ox[p]) : cx[c];\n"
    "        const float yp = has_oy ? (cy[c] + pin_oy[p]) : cy[c];\n"
    "        const float axp = (xp - xmax) / gam, axm = (xmin - xp) / gam;\n"
    "        const float ayp = (yp - ymax) / gam, aym = (ymin - yp) / gam;\n"
    "        const float epx = (axp > -88.0f) ? exp(axp) : 0.0f;\n"
    "        const float emx = (axm > -88.0f) ? exp(axm) : 0.0f;\n"
    "        const float epy = (ayp > -88.0f) ? exp(ayp) : 0.0f;\n"
    "        const float emy = (aym > -88.0f) ? exp(aym) : 0.0f;\n"
    "        sxp = df_add_f(sxp, epx); sxm = df_add_f(sxm, emx);\n"
    "        syp = df_add_f(syp, epy); sym = df_add_f(sym, emy);\n"
    "        if (is_wa) {\n"
    "            if (epx != 0.0f) nxp = df_add_f(nxp, (xp - xmax) * epx);\n"
    "            if (emx != 0.0f) nxm = df_add_f(nxm, (xp - xmin) * emx);\n"
    "            if (epy != 0.0f) nyp = df_add_f(nyp, (yp - ymax) * epy);\n"
    "            if (emy != 0.0f) nym = df_add_f(nym, (yp - ymin) * emy);\n"
    "        }\n"
    "    }\n"
    "    sxp = df_simd_sum(sxp); sxm = df_simd_sum(sxm);\n"
    "    nxp = df_simd_sum(nxp); nxm = df_simd_sum(nxm);\n"
    "    syp = df_simd_sum(syp); sym = df_simd_sum(sym);\n"
    "    nyp = df_simd_sum(nyp); nym = df_simd_sum(nym);\n"
    "    threadgroup float2 tg_df[64];\n"
    "    if (sgl == 0u) {\n"
    "        tg_df[sg] = sxp; tg_df[8u + sg] = sxm; tg_df[16u + sg] = nxp; tg_df[24u + sg] = nxm;\n"
    "        tg_df[32u + sg] = syp; tg_df[40u + sg] = sym; tg_df[48u + sg] = nyp; tg_df[56u + sg] = nym;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        for (uint g = 0u; g < 8u; g++) {\n"
    "            float2 acc = float2(0.0f);\n"
    "            for (uint k = 0u; k < 8u; k++) acc = df_add(acc, tg_df[g * 8u + k]);\n"
    "            tg_df[g] = acc;\n"
    "        }\n"
    "        const float2 g_sxp = tg_df[0], g_sxm = tg_df[1], g_nxp = tg_df[2], g_nxm = tg_df[3];\n"
    "        const float2 g_syp = tg_df[4], g_sym = tg_df[5], g_nyp = tg_df[6], g_nym = tg_df[7];\n"
    "        const float w_hpwl = we * (hx + hy);\n"
    "        float muxp = 0.0f, muxm = 0.0f, muyp = 0.0f, muym = 0.0f, w_sm = 0.0f;\n"
    "        if (is_wa) {\n"
    "            muxp = df_div(g_nxp, g_sxp).x; muxm = df_div(g_nxm, g_sxm).x;\n"
    "            muyp = df_div(g_nyp, g_syp).x; muym = df_div(g_nym, g_sym).x;\n"
    "            w_sm = we * ((hx + muxp - muxm) + (hy + muyp - muym));\n"
    "        } else {\n"
    "            w_sm = we * ((hx + gam * (log(g_sxp.x) + log(g_sxm.x))) +\n"
    "                         (hy + gam * (log(g_syp.x) + log(g_sym.x))));\n"
    "        }\n"
    "        tg_f[4] = g_sxp.x; tg_f[5] = g_sxm.x; tg_f[6] = muxp; tg_f[7] = muxm;\n"
    "        tg_f[8] = g_syp.x; tg_f[9] = g_sym.x; tg_f[10] = muyp; tg_f[11] = muym;\n"
    "        if (!isfinite(w_hpwl) || !isfinite(w_sm)) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "            large_tot[tgid] = float4(0.0f);\n"
    "        } else {\n"
    "            if ((P.mask & 8u) != 0u) net_hpwl[e] = w_hpwl;\n"
    "            if ((P.mask & 16u) != 0u) net_smooth[e] = w_sm;\n"
    "            large_tot[tgid] = float4(w_hpwl, 0.0f, w_sm, 0.0f);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const float gsxp = tg_f[4], gsxm = tg_f[5], muxp = tg_f[6], muxm = tg_f[7];\n"
    "    const float gsyp = tg_f[8], gsym = tg_f[9], muyp = tg_f[10], muym = tg_f[11];\n"
    "    for (uint p = p0 + tid; p < p1; p += EDA_TG) {\n"
    "        const uint c = pin_cell[p];\n"
    "        const float xp = has_ox ? (cx[c] + pin_ox[p]) : cx[c];\n"
    "        const float yp = has_oy ? (cy[c] + pin_oy[p]) : cy[c];\n"
    "        const float axp = (xp - xmax) / gam, axm = (xmin - xp) / gam;\n"
    "        const float ayp = (yp - ymax) / gam, aym = (ymin - yp) / gam;\n"
    "        const float epx = (axp > -88.0f) ? exp(axp) : 0.0f;\n"
    "        const float emx = (axm > -88.0f) ? exp(axm) : 0.0f;\n"
    "        const float epy = (ayp > -88.0f) ? exp(ayp) : 0.0f;\n"
    "        const float emy = (aym > -88.0f) ? exp(aym) : 0.0f;\n"
    "        float gx = 0.0f, gy = 0.0f;\n"
    "        if (is_wa) {\n"
    "            if (epx != 0.0f) gx += (epx / gsxp) * (1.0f + ((xp - xmax) - muxp) / gam);\n"
    "            if (emx != 0.0f) gx -= (emx / gsxm) * (1.0f - ((xp - xmin) - muxm) / gam);\n"
    "            if (epy != 0.0f) gy += (epy / gsyp) * (1.0f + ((yp - ymax) - muyp) / gam);\n"
    "            if (emy != 0.0f) gy -= (emy / gsym) * (1.0f - ((yp - ymin) - muym) / gam);\n"
    "        } else {\n"
    "            gx = epx / gsxp - emx / gsxm;\n"
    "            gy = epy / gsyp - emy / gsym;\n"
    "        }\n"
    "        const float fgx = we * gx, fgy = we * gy;\n"
    "        if (!isfinite(fgx) || !isfinite(fgy)) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "        } else {\n"
    "            if (fgx != 0.0f) eda_atomic_add_checked(&gx_out[c], fgx, st_buf);\n"
    "            if (fgy != 0.0f) eda_atomic_add_checked(&gy_out[c], fgy, st_buf);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void eda_wl_reduce_totals(device const float4 *blk_tot [[buffer(0)]],\n"
    "                                 device const float4 *large_tot [[buffer(1)]],\n"
    "                                 device const uint *large_cnt [[buffer(2)]],\n"
    "                                 device float *totals_out [[buffer(3)]],\n"
    "                                 device atomic_uint *st_buf [[buffer(4)]],\n"
    "                                 constant HpwlP &P [[buffer(5)]],\n"
    "                                 uint tid [[thread_index_in_threadgroup]],\n"
    "                                 uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                                 uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    float2 th = float2(0.0f), ts = float2(0.0f);\n"
    "    for (uint i = tid; i < P.n_blks; i += EDA_TG) {\n"
    "        const float4 v = blk_tot[i];\n"
    "        th = df_add(th, float2(v.x, v.y));\n"
    "        ts = df_add(ts, float2(v.z, v.w));\n"
    "    }\n"
    "    const uint nl = large_cnt[0];\n"
    "    for (uint i = tid; i < nl; i += EDA_TG) {\n"
    "        const float4 v = large_tot[i];\n"
    "        th = df_add(th, float2(v.x, v.y));\n"
    "        ts = df_add(ts, float2(v.z, v.w));\n"
    "    }\n"
    "    th = df_simd_sum(th); ts = df_simd_sum(ts);\n"
    "    threadgroup float2 sg_h[8], sg_s[8];\n"
    "    if (sgl == 0u) { sg_h[sg] = th; sg_s[sg] = ts; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "        float2 fh = float2(0.0f), fs = float2(0.0f);\n"
    "        for (uint k = 0u; k < 8u; k++) { fh = df_add(fh, sg_h[k]); fs = df_add(fs, sg_s[k]); }\n"
    "        if (!isfinite(fh.x) || !isfinite(fs.x)) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "        } else {\n"
    "            if ((P.mask & 32u) != 0u) { totals_out[0] = fh.x; totals_out[1] = fs.x; }\n"
    "            atomic_store_explicit(&st_buf[4], as_type<uint>(fh.x), memory_order_relaxed);\n"
    "            atomic_store_explicit(&st_buf[5], as_type<uint>(fh.y), memory_order_relaxed);\n"
    "            atomic_store_explicit(&st_buf[6], as_type<uint>(fs.x), memory_order_relaxed);\n"
    "            atomic_store_explicit(&st_buf[7], as_type<uint>(fs.y), memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n";
}

static NSString *eda_msl_part2(void)
{
    return @
    "// ---------------- Self-Contained TG-SRAM 1D FFT/DCT/IDCT/DST-I ----------------\n"
    "// Layout in tg_mem[0 .. 3*n - 1]: [0..n-1]=buf, [n..2n-1]=re, [2n..3n-1]=im\n"
    "static void tg_fft1d(threadgroup float *tg_mem, uint n, uint log2n,\n"
    "                     uint tid, uint tg_sz, bool inv,\n"
    "                     device const float4 *tw, uint tw_off) {\n"
    "    const float sgn = inv ? -1.0f : 1.0f;\n"
    "    const uint half_n = n >> 1u;\n"
    "    const uint n2 = 2u * n;\n"
    "    for (uint st = 0u; st < log2n; st++) {\n"
    "        const uint hlen = 1u << st;\n"
    "        const uint len = hlen << 1u;\n"
    "        const uint step = n >> (st + 1u);\n"
    "        for (uint b = tid; b < half_n; b += tg_sz) {\n"
    "            const uint grp = b >> st;\n"
    "            const uint k = b & (hlen - 1u);\n"
    "            const uint i0 = grp * len + k;\n"
    "            const uint i1 = i0 + hlen;\n"
    "            const float4 tval = tw[tw_off + k * step];\n"
    "            const float wr = tval.x, wi = sgn * tval.y;\n"
    "            const float ur = tg_mem[n + i0], ui = tg_mem[n2 + i0];\n"
    "            const float vr = tg_mem[n + i1], vi = tg_mem[n2 + i1];\n"
    "            const float tr = fma(vr, wr, -(vi * wi));\n"
    "            const float ti = fma(vr, wi, vi * wr);\n"
    "            tg_mem[n + i0] = ur + tr; tg_mem[n2 + i0] = ui + ti;\n"
    "            tg_mem[n + i1] = ur - tr; tg_mem[n2 + i1] = ui - ti;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (inv) {\n"
    "        const float nf = float(n);\n"
    "        for (uint i = tid; i < n; i += tg_sz) {\n"
    "            tg_mem[n + i] = tg_mem[n + i] / nf;\n"
    "            tg_mem[n2 + i] = tg_mem[n2 + i] / nf;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "static void tg_dct2(threadgroup float *tg_mem, uint n, uint log2n,\n"
    "                    uint tid, uint tg_sz, device const float4 *tw,\n"
    "                    device const uint *bitrev, uint tw_off) {\n"
    "    const uint h = n >> 1u, n2 = 2u * n;\n"
    "    for (uint i = tid; i < n; i += tg_sz) {\n"
    "        const uint r = bitrev[tw_off + i];\n"
    "        const uint src = (r < h) ? (2u * r) : (2u * (n - 1u - r) + 1u);\n"
    "        tg_mem[n + i] = tg_mem[src];\n"
    "        tg_mem[n2 + i] = 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft1d(tg_mem, n, log2n, tid, tg_sz, false, tw, tw_off);\n"
    "    for (uint k = tid; k < n; k += tg_sz) {\n"
    "        const float4 tval = tw[tw_off + k];\n"
    "        tg_mem[k] = fma(tg_mem[n + k], tval.z, tg_mem[n2 + k] * tval.w);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "static void tg_idct2(threadgroup float *tg_mem, uint n, uint log2n,\n"
    "                     uint tid, uint tg_sz, device const float4 *tw,\n"
    "                     device const uint *bitrev, uint tw_off) {\n"
    "    const uint h = n >> 1u, n2 = 2u * n;\n"
    "    for (uint i = tid; i < n; i += tg_sz) {\n"
    "        const uint k = bitrev[tw_off + i];\n"
    "        if (k == 0u) {\n"
    "            tg_mem[n + i] = tg_mem[0]; tg_mem[n2 + i] = 0.0f;\n"
    "        } else {\n"
    "            const float a = tg_mem[k], b = -tg_mem[n - k];\n"
    "            const float4 tv = tw[tw_off + k];\n"
    "            tg_mem[n + i] = fma(a, tv.z, -(b * tv.w));\n"
    "            tg_mem[n2 + i] = fma(a, tv.w, b * tv.z);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft1d(tg_mem, n, log2n, tid, tg_sz, true, tw, tw_off);\n"
    "    for (uint i = tid; i < h; i += tg_sz) {\n"
    "        tg_mem[2u * i] = tg_mem[n + i];\n"
    "        tg_mem[2u * i + 1u] = tg_mem[n + n - 1u - i];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "static void tg_dst1(threadgroup float *tg_mem, uint n, uint log2n,\n"
    "                    uint tid, uint tg_sz, device const float4 *tw,\n"
    "                    device const uint *bitrev, uint tw_off) {\n"
    "    const uint h = n >> 1u, n2 = 2u * n;\n"
    "    for (uint i = tid; i < n; i += tg_sz) {\n"
    "        const uint k = bitrev[tw_off + i];\n"
    "        if (k == 0u) {\n"
    "            tg_mem[n + i] = 0.0f; tg_mem[n2 + i] = 0.0f;\n"
    "        } else {\n"
    "            const uint nk = n - k;\n"
    "            const float4 tvk = tw[tw_off + k];\n"
    "            const float4 tvnk = tw[tw_off + nk];\n"
    "            const float gk = tg_mem[k], gnk = tg_mem[nk];\n"
    "            const float ak = gk * tvk.z, bk = gk * tvk.w;\n"
    "            const float ank = gnk * tvnk.z, bnk = gnk * tvnk.w;\n"
    "            const float zr = bk + ak, zi = ank - bnk;\n"
    "            tg_mem[n + i] = fma(zr, tvk.z, -(zi * tvk.w));\n"
    "            tg_mem[n2 + i] = fma(zr, tvk.w, zi * tvk.z);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft1d(tg_mem, n, log2n, tid, tg_sz, true, tw, tw_off);\n"
    "    for (uint i = tid; i < h; i += tg_sz) {\n"
    "        tg_mem[2u * i] = tg_mem[n + i] + tg_mem[n2 + i];\n"
    "        tg_mem[2u * i + 1u] = tg_mem[n + n - 1u - i] - tg_mem[n2 + n - 1u - i];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) tg_mem[n - 1u] = 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "// Exact O(1) hat-basis overlap weight wx(u) and staggered face overlap qx(u).\n"
    "static inline void hat_bin_wq(float tL, float tR, float b, uint m, uint u,\n"
    "                              thread float &wx, thread float &qx) {\n"
    "    wx = 0.0f; qx = 0.0f;\n"
    "    if (u == 0u && tL < 0.5f) {\n"
    "        const float hi = min(tR, 0.5f);\n"
    "        if (hi > tL) wx += (hi - tL) * b;\n"
    "    }\n"
    "    if (u >= 1u) {\n"
    "        const float f0 = float(u) - 0.5f;\n"
    "        const float a = max(tL, f0) - f0;\n"
    "        const float bb = min(tR, f0 + 1.0f) - f0;\n"
    "        if (bb > a) wx += (bb - a) * (0.5f * (a + bb)) * b;\n"
    "    }\n"
    "    if (u + 1u < m) {\n"
    "        const float f0 = float(u) + 0.5f;\n"
    "        const float a = max(tL, f0) - f0;\n"
    "        const float bb = min(tR, f0 + 1.0f) - f0;\n"
    "        if (bb > a) {\n"
    "            const float d = bb - a;\n"
    "            wx += d * (1.0f - 0.5f * (a + bb)) * b;\n"
    "            qx = d * b;\n"
    "        }\n"
    "    }\n"
    "    if (u + 1u == m) {\n"
    "        const float rw = float(m) - 0.5f;\n"
    "        if (tR > rw) {\n"
    "            const float lo = max(tL, rw);\n"
    "            if (tR > lo) wx += (tR - lo) * b;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------- Pillar 2: Density, Poisson Potential & eField ----------------\n"
    "kernel void eda_val_density(device const float *cx [[buffer(0)]],\n"
    "                            device const float *cy [[buffer(1)]],\n"
    "                            device const float *cw [[buffer(2)]],\n"
    "                            device const float *ch [[buffer(3)]],\n"
    "                            device const float *fixed_rho [[buffer(4)]],\n"
    "                            device atomic_uint *st_buf [[buffer(5)]],\n"
    "                            constant DensP &P [[buffer(6)]],\n"
    "                            uint gid [[thread_position_in_grid]]) {\n"
    "    uint fl = 0u;\n"
    "    if (gid < P.n_cells) {\n"
    "        const float x = cx[gid], y = cy[gid], w = cw[gid], h = ch[gid];\n"
    "        if (!isfinite(x) || !isfinite(y) || !isfinite(w) || !isfinite(h)) fl |= EDA_ST_NONFIN;\n"
    "        else if (w <= 0.0f || h <= 0.0f || w > P.die_w || h > P.die_h ||\n"
    "                 x < 0.0f || y < 0.0f || x > P.die_w || y > P.die_h) fl |= EDA_ST_RANGE;\n"
    "    }\n"
    "    const uint nb = P.mx * P.my;\n"
    "    if ((P.mask & 1u) != 0u && gid < nb) {\n"
    "        const float f = fixed_rho[gid];\n"
    "        if (!isfinite(f)) fl |= EDA_ST_NONFIN;\n"
    "        else if ((P.flags & 1u) == 0u && f < 0.0f) fl |= EDA_ST_RANGE;\n"
    "    }\n"
    "    if (fl != 0u) atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void eda_dens_init_rho(device const float *fixed_rho [[buffer(0)]],\n"
    "                              device float *rho [[buffer(1)]],\n"
    "                              device const uint *st_buf [[buffer(2)]],\n"
    "                              constant DensP &P [[buffer(3)]],\n"
    "                              uint gid [[thread_position_in_grid]]) {\n"
    "    const uint nb = P.mx * P.my;\n"
    "    if (gid < nb) rho[gid] = (st_buf[0] == 0u && (P.mask & 1u) != 0u) ? fixed_rho[gid] : 0.0f;\n"
    "}\n"
    "\n"
    "kernel void eda_dens_deposit(device const float *cx [[buffer(0)]],\n"
    "                             device const float *cy [[buffer(1)]],\n"
    "                             device const float *cw [[buffer(2)]],\n"
    "                             device const float *ch [[buffer(3)]],\n"
    "                             device atomic<float> *rho [[buffer(4)]],\n"
    "                             device float2 *area_blks [[buffer(5)]],\n"
    "                             device const uint *st_buf [[buffer(6)]],\n"
    "                             constant DensP &P [[buffer(7)]],\n"
    "                             uint tgid [[threadgroup_position_in_grid]],\n"
    "                             uint tid [[thread_index_in_threadgroup]],\n"
    "                             uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                             uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    float2 a_loc = float2(0.0f);\n"
    "    const uint i = tgid * EDA_TG + tid;\n"
    "    if (st_buf[0] == 0u && i < P.n_cells) {\n"
    "        const float x = cx[i], y = cy[i], w = cw[i], h = ch[i];\n"
    "        a_loc = float2((w / P.bx) * (h / P.by), 0.0f);\n"
    "        const float tLx = clamp(x / P.bx, 0.0f, float(P.mx));\n"
    "        const float tRx = clamp((x + w) / P.bx, 0.0f, float(P.mx));\n"
    "        const float tLy = clamp(y / P.by, 0.0f, float(P.my));\n"
    "        const float tRy = clamp((y + h) / P.by, 0.0f, float(P.my));\n"
    "        if (tRx > tLx && tRy > tLy) {\n"
    "            const int jx0 = max(0, int(floor(tLx - 0.5f)));\n"
    "            const int jx1 = min(int(P.mx) - 2, int(floor(tRx - 0.5f)));\n"
    "            const uint ux0 = (tLx < 0.5f) ? 0u : uint(jx0);\n"
    "            const uint ux1 = min(P.mx - 1u, (tRx > float(P.mx) - 0.5f) ? (P.mx - 1u) : uint(jx1 + 1));\n"
    "            const int jy0 = max(0, int(floor(tLy - 0.5f)));\n"
    "            const int jy1 = min(int(P.my) - 2, int(floor(tRy - 0.5f)));\n"
    "            const uint uy0 = (tLy < 0.5f) ? 0u : uint(jy0);\n"
    "            const uint uy1 = min(P.my - 1u, (tRy > float(P.my) - 0.5f) ? (P.my - 1u) : uint(jy1 + 1));\n"
    "            for (uint v = uy0; v <= uy1; v++) {\n"
    "                float wy = 0.0f, qy = 0.0f;\n"
    "                hat_bin_wq(tLy, tRy, 1.0f, P.my, v, wy, qy);\n"
    "                if (wy == 0.0f) continue;\n"
    "                const uint row_off = v * P.mx;\n"
    "                for (uint u = ux0; u <= ux1; u++) {\n"
    "                    float wx = 0.0f, qx = 0.0f;\n"
    "                    hat_bin_wq(tLx, tRx, 1.0f, P.mx, u, wx, qx);\n"
    "                    const float add = wy * wx;\n"
    "                    if (add != 0.0f) {\n"
    "                        atomic_fetch_add_explicit(&rho[row_off + u], add, memory_order_relaxed);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    a_loc = df_simd_sum(a_loc);\n"
    "    threadgroup float2 sg_a[8];\n"
    "    if (sgl == 0u) sg_a[sg] = a_loc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float2 tot = float2(0.0f);\n"
    "        for (uint k = 0u; k < 8u; k++) tot = df_add(tot, sg_a[k]);\n"
    "        area_blks[tgid] = tot;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void eda_dct_rows(device const float *rho [[buffer(0)]],\n"
    "                         device float *tmp_a [[buffer(1)]],\n"
    "                         device const float4 *tw [[buffer(2)]],\n"
    "                         device const uint *bitrev [[buffer(3)]],\n"
    "                         device const uint *st_buf [[buffer(4)]],\n"
    "                         constant DensP &P [[buffer(5)]],\n"
    "                         threadgroup float *tg_mem [[threadgroup(0)]],\n"
    "                         uint v [[threadgroup_position_in_grid]],\n"
    "                         uint tid [[thread_index_in_threadgroup]],\n"
    "                         uint tg_sz [[threads_per_threadgroup]]) {\n"
    "    if (st_buf[0] != 0u || v >= P.my) return;\n"
    "    const uint off = v * P.mx;\n"
    "    for (uint u = tid; u < P.mx; u += tg_sz) tg_mem[u] = rho[off + u];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_dct2(tg_mem, P.mx, P.log2_mx, tid, tg_sz, tw, bitrev, P.tw_off_x);\n"
    "    for (uint k = tid; k < P.mx; k += tg_sz) tmp_a[off + k] = tg_mem[k];\n"
    "}\n"
    "\n"
    "kernel void eda_dct_cols_solve(device const float *tmp_a [[buffer(0)]],\n"
    "                               device float *tmp_b [[buffer(1)]],\n"
    "                               device const float4 *tw [[buffer(2)]],\n"
    "                               device const uint *bitrev [[buffer(3)]],\n"
    "                               device const uint *st_buf [[buffer(4)]],\n"
    "                               constant DensP &P [[buffer(5)]],\n"
    "                               threadgroup float *tg_mem [[threadgroup(0)]],\n"
    "                               uint kx [[threadgroup_position_in_grid]],\n"
    "                               uint tid [[thread_index_in_threadgroup]],\n"
    "                               uint tg_sz [[threads_per_threadgroup]]) {\n"
    "    if (st_buf[0] != 0u || kx >= P.mx) return;\n"
    "    const uint ny = P.my;\n"
    "    for (uint v = tid; v < ny; v += tg_sz) tg_mem[v] = tmp_a[v * P.mx + kx];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_dct2(tg_mem, ny, P.log2_my, tid, tg_sz, tw, bitrev, P.tw_off_y);\n"
    "    const float ax = (kx == 0u) ? 0.0f : ((2.0f * tw[P.tw_off_x + kx].w) / P.bx);\n"
    "    for (uint ky = tid; ky < ny; ky += tg_sz) {\n"
    "        float val = 0.0f;\n"
    "        if (!(kx == 0u && ky == 0u)) {\n"
    "            const float ay = (ky == 0u) ? 0.0f : ((2.0f * tw[P.tw_off_y + ky].w) / P.by);\n"
    "            const float am = max(ax, ay);\n"
    "            const float rx = ax / am, ry = ay / am;\n"
    "            const float denom = rx * rx + ry * ry;\n"
    "            val = ((tg_mem[ky] / am) / am) / denom;\n"
    "        }\n"
    "        tmp_b[ky * P.mx + kx] = val;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void eda_idct_cols(device const float *tmp_b [[buffer(0)]],\n"
    "                          device float *tmp_a [[buffer(1)]],\n"
    "                          device const float4 *tw [[buffer(2)]],\n"
    "                          device const uint *bitrev [[buffer(3)]],\n"
    "                          device const uint *st_buf [[buffer(4)]],\n"
    "                          constant DensP &P [[buffer(5)]],\n"
    "                          threadgroup float *tg_mem [[threadgroup(0)]],\n"
    "                          uint kx [[threadgroup_position_in_grid]],\n"
    "                          uint tid [[thread_index_in_threadgroup]],\n"
    "                          uint tg_sz [[threads_per_threadgroup]]) {\n"
    "    if (st_buf[0] != 0u || kx >= P.mx) return;\n"
    "    const uint ny = P.my;\n"
    "    for (uint ky = tid; ky < ny; ky += tg_sz) tg_mem[ky] = tmp_b[ky * P.mx + kx];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_idct2(tg_mem, ny, P.log2_my, tid, tg_sz, tw, bitrev, P.tw_off_y);\n"
    "    for (uint v = tid; v < ny; v += tg_sz) tmp_a[v * P.mx + kx] = tg_mem[v];\n"
    "}\n"
    "\n"
    "kernel void eda_idst_cols(device float *tmp_b [[buffer(0)]],\n"
    "                          device const float4 *tw [[buffer(1)]],\n"
    "                          device const uint *bitrev [[buffer(2)]],\n"
    "                          device const uint *st_buf [[buffer(3)]],\n"
    "                          constant DensP &P [[buffer(4)]],\n"
    "                          threadgroup float *tg_mem [[threadgroup(0)]],\n"
    "                          uint kx [[threadgroup_position_in_grid]],\n"
    "                          uint tid [[thread_index_in_threadgroup]],\n"
    "                          uint tg_sz [[threads_per_threadgroup]]) {\n"
    "    if (st_buf[0] != 0u || kx >= P.mx) return;\n"
    "    const uint ny = P.my;\n"
    "    for (uint ky = tid; ky < ny; ky += tg_sz) {\n"
    "        const float ph = tmp_b[ky * P.mx + kx];\n"
    "        tg_mem[ky] = (ky == 0u) ? 0.0f : ((2.0f * tw[P.tw_off_y + ky].w * ph) / P.by);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_dst1(tg_mem, ny, P.log2_my, tid, tg_sz, tw, bitrev, P.tw_off_y);\n"
    "    for (uint v = tid; v < ny; v += tg_sz) tmp_b[v * P.mx + kx] = tg_mem[v];\n"
    "}\n"
    "\n"
    "kernel void eda_idct_rows(device const float *src [[buffer(0)]],\n"
    "                          device float *dst [[buffer(1)]],\n"
    "                          device const float4 *tw [[buffer(2)]],\n"
    "                          device const uint *bitrev [[buffer(3)]],\n"
    "                          device const uint *st_buf [[buffer(4)]],\n"
    "                          constant DensP &P [[buffer(5)]],\n"
    "                          threadgroup float *tg_mem [[threadgroup(0)]],\n"
    "                          uint v [[threadgroup_position_in_grid]],\n"
    "                          uint tid [[thread_index_in_threadgroup]],\n"
    "                          uint tg_sz [[threads_per_threadgroup]]) {\n"
    "    if (st_buf[0] != 0u || v >= P.my) return;\n"
    "    const uint nx = P.mx, off = v * nx;\n"
    "    for (uint kx = tid; kx < nx; kx += tg_sz) tg_mem[kx] = src[off + kx];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_idct2(tg_mem, nx, P.log2_mx, tid, tg_sz, tw, bitrev, P.tw_off_x);\n"
    "    for (uint u = tid; u < nx; u += tg_sz) dst[off + u] = tg_mem[u];\n"
    "}\n"
    "\n"
    "kernel void eda_idst_rows(device const float *src [[buffer(0)]],\n"
    "                          device float *dst [[buffer(1)]],\n"
    "                          device const float4 *tw [[buffer(2)]],\n"
    "                          device const uint *bitrev [[buffer(3)]],\n"
    "                          device const uint *st_buf [[buffer(4)]],\n"
    "                          constant DensP &P [[buffer(5)]],\n"
    "                          threadgroup float *tg_mem [[threadgroup(0)]],\n"
    "                          uint v [[threadgroup_position_in_grid]],\n"
    "                          uint tid [[thread_index_in_threadgroup]],\n"
    "                          uint tg_sz [[threads_per_threadgroup]]) {\n"
    "    if (st_buf[0] != 0u || v >= P.my) return;\n"
    "    const uint nx = P.mx, off = v * nx;\n"
    "    for (uint kx = tid; kx < nx; kx += tg_sz) {\n"
    "        const float ph = src[off + kx];\n"
    "        tg_mem[kx] = (kx == 0u) ? 0.0f : ((2.0f * tw[P.tw_off_x + kx].w * ph) / P.bx);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_dst1(tg_mem, nx, P.log2_mx, tid, tg_sz, tw, bitrev, P.tw_off_x);\n"
    "    for (uint u = tid; u < nx; u += tg_sz) dst[off + u] = tg_mem[u];\n"
    "}\n"
    "\n"
    "kernel void eda_dens_metrics_blk(device const float *rho [[buffer(0)]],\n"
    "                                 device const float *phi [[buffer(1)]],\n"
    "                                 device const float *ex [[buffer(2)]],\n"
    "                                 device const float *ey [[buffer(3)]],\n"
    "                                 device float4 *blk_m [[buffer(4)]],\n"
    "                                 device float *blk_max [[buffer(5)]],\n"
    "                                 device atomic_uint *st_buf [[buffer(6)]],\n"
    "                                 constant DensP &P [[buffer(7)]],\n"
    "                                 uint tgid [[threadgroup_position_in_grid]],\n"
    "                                 uint tid [[thread_index_in_threadgroup]],\n"
    "                                 uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                                 uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    float2 e_loc = float2(0.0f), o_loc = float2(0.0f);\n"
    "    float rmax = 0.0f;\n"
    "    const uint nb = P.mx * P.my;\n"
    "    const uint k = tgid * EDA_TG + tid;\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) == 0u && k < nb) {\n"
    "        const float r = rho[k], p = phi[k], vx = ex[k], vy = ey[k];\n"
    "        if (!isfinite(r) || !isfinite(p) || !isfinite(vx) || !isfinite(vy)) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "        } else {\n"
    "            e_loc = float2(r * p, 0.0f);\n"
    "            if (r > P.target_density) o_loc = float2(r - P.target_density, 0.0f);\n"
    "            rmax = r;\n"
    "        }\n"
    "    }\n"
    "    e_loc = df_simd_sum(e_loc);\n"
    "    o_loc = df_simd_sum(o_loc);\n"
    "    rmax = simd_max(rmax);\n"
    "    threadgroup float2 sg_e[8], sg_o[8];\n"
    "    threadgroup float sg_m[8];\n"
    "    if (sgl == 0u) { sg_e[sg] = e_loc; sg_o[sg] = o_loc; sg_m[sg] = rmax; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float2 te = float2(0.0f), to = float2(0.0f);\n"
    "        float tm = 0.0f;\n"
    "        for (uint j = 0u; j < 8u; j++) {\n"
    "            te = df_add(te, sg_e[j]); to = df_add(to, sg_o[j]); tm = max(tm, sg_m[j]);\n"
    "        }\n"
    "        blk_m[tgid] = float4(te.x, te.y, to.x, to.y);\n"
    "        blk_max[tgid] = tm;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void eda_dens_metrics_top(device const float4 *blk_m [[buffer(0)]],\n"
    "                                 device const float *blk_max [[buffer(1)]],\n"
    "                                 device const float2 *area_blks [[buffer(2)]],\n"
    "                                 device float *totals_out [[buffer(3)]],\n"
    "                                 device atomic_uint *st_buf [[buffer(4)]],\n"
    "                                 constant DensP &P [[buffer(5)]],\n"
    "                                 uint tid [[thread_index_in_threadgroup]],\n"
    "                                 uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                                 uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    float2 te = float2(0.0f), to = float2(0.0f), ta = float2(0.0f);\n"
    "    float tm = 0.0f;\n"
    "    for (uint i = tid; i < P.n_bin_blks; i += EDA_TG) {\n"
    "        const float4 v = blk_m[i];\n"
    "        te = df_add(te, float2(v.x, v.y));\n"
    "        to = df_add(to, float2(v.z, v.w));\n"
    "        tm = max(tm, blk_max[i]);\n"
    "    }\n"
    "    for (uint i = tid; i < P.n_cell_blks; i += EDA_TG) ta = df_add(ta, area_blks[i]);\n"
    "    te = df_simd_sum(te); to = df_simd_sum(to); ta = df_simd_sum(ta); tm = simd_max(tm);\n"
    "    threadgroup float2 sg_e[8], sg_o[8], sg_a[8];\n"
    "    threadgroup float sg_m[8];\n"
    "    if (sgl == 0u) { sg_e[sg] = te; sg_o[sg] = to; sg_a[sg] = ta; sg_m[sg] = tm; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "        float2 fe = float2(0.0f), fo = float2(0.0f), fa = float2(0.0f);\n"
    "        float fm = 0.0f;\n"
    "        for (uint j = 0u; j < 8u; j++) {\n"
    "            fe = df_add(fe, sg_e[j]); fo = df_add(fo, sg_o[j]);\n"
    "            fa = df_add(fa, sg_a[j]); fm = max(fm, sg_m[j]);\n"
    "        }\n"
    "        const float2 e_df = df_mul_f(df_mul_f(fe, 0.5f * P.bx), P.by);\n"
    "        const float2 oa_df = df_mul_f(df_mul_f(fo, P.bx), P.by);\n"
    "        const float orat = (fa.x > 0.0f) ? df_div(fo, fa).x : 0.0f;\n"
    "        if (!isfinite(e_df.x) || !isfinite(oa_df.x) || !isfinite(orat) || !isfinite(fm)) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "        } else {\n"
    "            totals_out[0] = e_df.x; totals_out[1] = oa_df.x;\n"
    "            totals_out[2] = orat;   totals_out[3] = fm;\n"
    "            atomic_store_explicit(&st_buf[4], as_type<uint>(e_df.x), memory_order_relaxed);\n"
    "            atomic_store_explicit(&st_buf[5], as_type<uint>(e_df.y), memory_order_relaxed);\n"
    "            atomic_store_explicit(&st_buf[6], as_type<uint>(orat), memory_order_relaxed);\n"
    "            atomic_store_explicit(&st_buf[7], as_type<uint>(fm), memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void eda_dens_gather_force(device const float *cx [[buffer(0)]],\n"
    "                                  device const float *cy [[buffer(1)]],\n"
    "                                  device const float *cw [[buffer(2)]],\n"
    "                                  device const float *ch [[buffer(3)]],\n"
    "                                  device const float *ex [[buffer(4)]],\n"
    "                                  device const float *ey [[buffer(5)]],\n"
    "                                  device float *fx_out [[buffer(6)]],\n"
    "                                  device float *fy_out [[buffer(7)]],\n"
    "                                  device atomic_uint *st_buf [[buffer(8)]],\n"
    "                                  constant DensP &P [[buffer(9)]],\n"
    "                                  uint i [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u || i >= P.n_cells) return;\n"
    "    const float x = cx[i], y = cy[i], w = cw[i], h = ch[i];\n"
    "    const float tLx = clamp(x / P.bx, 0.0f, float(P.mx));\n"
    "    const float tRx = clamp((x + w) / P.bx, 0.0f, float(P.mx));\n"
    "    const float tLy = clamp(y / P.by, 0.0f, float(P.my));\n"
    "    const float tRy = clamp((y + h) / P.by, 0.0f, float(P.my));\n"
    "    if (tRx <= tLx || tRy <= tLy) { fx_out[i] = 0.0f; fy_out[i] = 0.0f; return; }\n"
    "    const int jx0 = max(0, int(floor(tLx - 0.5f)));\n"
    "    const int jx1 = min(int(P.mx) - 2, int(floor(tRx - 0.5f)));\n"
    "    const uint ux0 = (tLx < 0.5f) ? 0u : uint(jx0);\n"
    "    const uint ux1 = min(P.mx - 1u, (tRx > float(P.mx) - 0.5f) ? (P.mx - 1u) : uint(jx1 + 1));\n"
    "    const int jy0 = max(0, int(floor(tLy - 0.5f)));\n"
    "    const int jy1 = min(int(P.my) - 2, int(floor(tRy - 0.5f)));\n"
    "    const uint uy0 = (tLy < 0.5f) ? 0u : uint(jy0);\n"
    "    const uint uy1 = min(P.my - 1u, (tRy > float(P.my) - 0.5f) ? (P.my - 1u) : uint(jy1 + 1));\n"
    "    float2 fx = float2(0.0f), fy = float2(0.0f);\n"
    "    for (uint v = uy0; v <= uy1; v++) {\n"
    "        float wy = 0.0f, qy = 0.0f;\n"
    "        hat_bin_wq(tLy, tRy, P.by, P.my, v, wy, qy);\n"
    "        const uint row_off = v * P.mx;\n"
    "        float2 rx = float2(0.0f), ry = float2(0.0f);\n"
    "        for (uint u = ux0; u <= ux1; u++) {\n"
    "            float wx = 0.0f, qx = 0.0f;\n"
    "            hat_bin_wq(tLx, tRx, P.bx, P.mx, u, wx, qx);\n"
    "            if (wy != 0.0f && qx != 0.0f) rx = df_add_f(rx, qx * ex[row_off + u]);\n"
    "            if (qy != 0.0f && wx != 0.0f && v + 1u < P.my) ry = df_add_f(ry, wx * ey[row_off + u]);\n"
    "        }\n"
    "        if (wy != 0.0f) fx = df_add(fx, df_mul_f(rx, wy));\n"
    "        if (qy != 0.0f) fy = df_add(fy, df_mul_f(ry, qy));\n"
    "    }\n"
    "    if (!isfinite(fx.x) || !isfinite(fy.x)) {\n"
    "        atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "    } else {\n"
    "        fx_out[i] = fx.x; fy_out[i] = fy.x;\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------- Pillar 3: Single-CB Nesterov ePlace Glue ----------------\n"
    "// pstate layout (8 floats): [0]=ak, [1]=lam, [2]=alpha, [3]=beta, [4]=prev_hpwl, [5]=cur_hpwl\n"
    "kernel void eda_place_init(device const float *xin [[buffer(0)]],\n"
    "                           device const float *yin [[buffer(1)]],\n"
    "                           device const float *cw [[buffer(2)]],\n"
    "                           device const float *ch [[buffer(3)]],\n"
    "                           device float *vx [[buffer(4)]],\n"
    "                           device float *vy [[buffer(5)]],\n"
    "                           device float *ux [[buffer(6)]],\n"
    "                           device float *uy [[buffer(7)]],\n"
    "                           device float *pstate [[buffer(8)]],\n"
    "                           device const uint *st_buf [[buffer(9)]],\n"
    "                           constant PlaceP &P [[buffer(10)]],\n"
    "                           uint i [[thread_position_in_grid]]) {\n"
    "    if (st_buf[0] != 0u) return;\n"
    "    if (i < P.n_cells) {\n"
    "        const float x = clamp(xin[i], 0.0f, P.die_w - cw[i]);\n"
    "        const float y = clamp(yin[i], 0.0f, P.die_h - ch[i]);\n"
    "        vx[i] = x; vy[i] = y; ux[i] = x; uy[i] = y;\n"
    "    }\n"
    "    if (i == 0u) {\n"
    "        pstate[0] = 1.0f;\n"
    "        pstate[1] = P.init_lambda;\n"
    "        pstate[2] = clamp(P.init_step, P.min_step, P.max_step);\n"
    "        pstate[3] = 0.0f;\n"
    "        pstate[4] = 0.0f;\n"
    "        pstate[5] = 0.0f;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void eda_place_comb_norms(device float *gx [[buffer(0)]],\n"
    "                                 device float *gy [[buffer(1)]],\n"
    "                                 device const float *fx [[buffer(2)]],\n"
    "                                 device const float *fy [[buffer(3)]],\n"
    "                                 device const float *ux [[buffer(4)]],\n"
    "                                 device const float *uy [[buffer(5)]],\n"
    "                                 device const float *pux [[buffer(6)]],\n"
    "                                 device const float *puy [[buffer(7)]],\n"
    "                                 device const float *pgx [[buffer(8)]],\n"
    "                                 device const float *pgy [[buffer(9)]],\n"
    "                                 device const float *pstate [[buffer(10)]],\n"
    "                                 device float4 *norm_blks [[buffer(11)]],\n"
    "                                 device atomic_uint *st_buf [[buffer(12)]],\n"
    "                                 constant PlaceP &P [[buffer(13)]],\n"
    "                                 uint tgid [[threadgroup_position_in_grid]],\n"
    "                                 uint tid [[thread_index_in_threadgroup]],\n"
    "                                 uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                                 uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    float s_sc = 0.0f, s_sq = 0.0f, y_sc = 0.0f, y_sq = 0.0f;\n"
    "    const uint i = tgid * EDA_TG + tid;\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) == 0u && i < P.n_cells) {\n"
    "        const float lam = pstate[1];\n"
    "        const float nx = gx[i] - lam * fx[i];\n"
    "        const float ny = gy[i] - lam * fy[i];\n"
    "        if (!isfinite(nx) || !isfinite(ny)) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "        } else {\n"
    "            gx[i] = nx; gy[i] = ny;\n"
    "            if (P.iter > 0u) {\n"
    "                ssq_add(s_sc, s_sq, ux[i] - pux[i]);\n"
    "                ssq_add(s_sc, s_sq, uy[i] - puy[i]);\n"
    "                ssq_add(y_sc, y_sq, nx - pgx[i]);\n"
    "                ssq_add(y_sc, y_sq, ny - pgy[i]);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (P.iter > 0u) {\n"
    "        for (ushort d = 16u; d > 0u; d >>= 1u) {\n"
    "            ssq_merge(s_sc, s_sq, simd_shuffle_down(s_sc, d), simd_shuffle_down(s_sq, d));\n"
    "            ssq_merge(y_sc, y_sq, simd_shuffle_down(y_sc, d), simd_shuffle_down(y_sq, d));\n"
    "        }\n"
    "        threadgroup float4 tg_n[8];\n"
    "        if (sgl == 0u) tg_n[sg] = float4(s_sc, s_sq, y_sc, y_sq);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float msc = 0.0f, msq = 0.0f, ysc = 0.0f, ysq = 0.0f;\n"
    "            for (uint k = 0u; k < 8u; k++) {\n"
    "                const float4 q = tg_n[k];\n"
    "                ssq_merge(msc, msq, q.x, q.y);\n"
    "                ssq_merge(ysc, ysq, q.z, q.w);\n"
    "            }\n"
    "            norm_blks[tgid] = float4(msc, msq, ysc, ysq);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void eda_place_step_params(device const float4 *norm_blks [[buffer(0)]],\n"
    "                                  device const float *wl_tot [[buffer(1)]],\n"
    "                                  device float *pstate [[buffer(2)]],\n"
    "                                  device atomic_uint *st_buf [[buffer(3)]],\n"
    "                                  constant PlaceP &P [[buffer(4)]],\n"
    "                                  uint tid [[thread_index_in_threadgroup]],\n"
    "                                  uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                                  uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "    float s_sc = 0.0f, s_sq = 0.0f, y_sc = 0.0f, y_sq = 0.0f;\n"
    "    if (P.iter > 0u) {\n"
    "        for (uint i = tid; i < P.n_blks; i += EDA_TG) {\n"
    "            const float4 q = norm_blks[i];\n"
    "            ssq_merge(s_sc, s_sq, q.x, q.y);\n"
    "            ssq_merge(y_sc, y_sq, q.z, q.w);\n"
    "        }\n"
    "        for (ushort d = 16u; d > 0u; d >>= 1u) {\n"
    "            ssq_merge(s_sc, s_sq, simd_shuffle_down(s_sc, d), simd_shuffle_down(s_sq, d));\n"
    "            ssq_merge(y_sc, y_sq, simd_shuffle_down(y_sc, d), simd_shuffle_down(y_sq, d));\n"
    "        }\n"
    "        threadgroup float4 tg_n[8];\n"
    "        if (sgl == 0u) tg_n[sg] = float4(s_sc, s_sq, y_sc, y_sq);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float msc = 0.0f, msq = 0.0f, ysc = 0.0f, ysq = 0.0f;\n"
    "            for (uint k = 0u; k < 8u; k++) {\n"
    "                const float4 q = tg_n[k];\n"
    "                ssq_merge(msc, msq, q.x, q.y);\n"
    "                ssq_merge(ysc, ysq, q.z, q.w);\n"
    "            }\n"
    "            const float sn = msc * sqrt(msq);\n"
    "            const float yn = ysc * sqrt(ysq);\n"
    "            float alpha = pstate[2];\n"
    "            if (sn > 0.0f && yn > 1.0e-12f * sn) {\n"
    "                float ar = sn / yn;\n"
    "                ar = min(ar, 2.0f * alpha);\n"
    "                alpha = clamp(ar, P.min_step, P.max_step);\n"
    "            }\n"
    "            pstate[2] = alpha;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        const float ak = pstate[0];\n"
    "        const float ak_next = 0.5f * (1.0f + sqrt(1.0f + 4.0f * ak * ak));\n"
    "        pstate[3] = (ak - 1.0f) / ak_next;\n"
    "        pstate[0] = ak_next;\n"
    "        const float hpwl = wl_tot[0];\n"
    "        float mu = P.lambda_mult;\n"
    "        if (P.iter > 0u && mu > 1.0f) {\n"
    "            const float prev_h = pstate[4];\n"
    "            const float dh = hpwl - prev_h;\n"
    "            if (dh > 0.0f) {\n"
    "                const float fr = min(0.95f, dh / (prev_h + 1.0e-6f));\n"
    "                mu = pow(mu, 1.0f - fr);\n"
    "            }\n"
    "        }\n"
    "        const float nlam = pstate[1] * mu;\n"
    "        if (!isfinite(nlam)) atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "        pstate[1] = nlam;\n"
    "        pstate[4] = hpwl;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void eda_place_update_pos(device float *vx [[buffer(0)]],\n"
    "                                 device float *vy [[buffer(1)]],\n"
    "                                 device float *ux [[buffer(2)]],\n"
    "                                 device float *uy [[buffer(3)]],\n"
    "                                 device float *pux [[buffer(4)]],\n"
    "                                 device float *puy [[buffer(5)]],\n"
    "                                 device const float *gx [[buffer(6)]],\n"
    "                                 device const float *gy [[buffer(7)]],\n"
    "                                 device float *pgx [[buffer(8)]],\n"
    "                                 device float *pgy [[buffer(9)]],\n"
    "                                 device const float *cw [[buffer(10)]],\n"
    "                                 device const float *ch [[buffer(11)]],\n"
    "                                 device const float *pstate [[buffer(12)]],\n"
    "                                 device atomic_uint *st_buf [[buffer(13)]],\n"
    "                                 constant PlaceP &P [[buffer(14)]],\n"
    "                                 uint i [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u || i >= P.n_cells) return;\n"
    "    const float alpha = pstate[2], beta = pstate[3];\n"
    "    const float uxi = ux[i], uyi = uy[i];\n"
    "    const float gxi = gx[i], gyi = gy[i];\n"
    "    pux[i] = uxi; puy[i] = uyi; pgx[i] = gxi; pgy[i] = gyi;\n"
    "    const float xlim = P.die_w - cw[i], ylim = P.die_h - ch[i];\n"
    "    const float vxo = vx[i], vyo = vy[i];\n"
    "    const float rx = uxi - alpha * gxi, ry = uyi - alpha * gyi;\n"
    "    if (!isfinite(rx) || !isfinite(ry)) {\n"
    "        atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    const float vxn = clamp(rx, 0.0f, xlim);\n"
    "    const float vyn = clamp(ry, 0.0f, ylim);\n"
    "    vx[i] = vxn; vy[i] = vyn;\n"
    "    ux[i] = clamp(vxn + beta * (vxn - vxo), 0.0f, xlim);\n"
    "    uy[i] = clamp(vyn + beta * (vyn - vyo), 0.0f, ylim);\n"
    "}\n"
    "\n"
    "kernel void eda_place_write_metrics(device const float *wl_tot [[buffer(0)]],\n"
    "                                    device const float *dens_tot [[buffer(1)]],\n"
    "                                    device const float *pstate [[buffer(2)]],\n"
    "                                    device float *metrics_out [[buffer(3)]],\n"
    "                                    device atomic_uint *st_buf [[buffer(4)]],\n"
    "                                    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u || atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "    const float h = wl_tot[0], sm = wl_tot[1], ovr = dens_tot[2], lam = pstate[1];\n"
    "    if (!isfinite(h) || !isfinite(sm) || !isfinite(ovr) || !isfinite(lam)) {\n"
    "        atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    metrics_out[0] = h; metrics_out[1] = sm; metrics_out[2] = ovr; metrics_out[3] = lam;\n"
    "    atomic_store_explicit(&st_buf[4], as_type<uint>(h), memory_order_relaxed);\n"
    "    atomic_store_explicit(&st_buf[5], as_type<uint>(sm), memory_order_relaxed);\n"
    "    atomic_store_explicit(&st_buf[6], as_type<uint>(ovr), memory_order_relaxed);\n"
    "    atomic_store_explicit(&st_buf[7], as_type<uint>(dens_tot[0]), memory_order_relaxed);\n"
    "}\n";
}

static NSString *eda_msl_part3(void)
{
    return @
    "// ---------------- Pillar 4: Parallel Abacus Row Legalization ----------------\n"
    "struct LegCl { uint first, last; float2 e, q; };\n"
    "struct LegSiteCl { uint first, last; float2 e, q, w; float xs, pad; };\n"
    "\n"
    "kernel void eda_val_legalize(device const uint *row_ptr [[buffer(0)]],\n"
    "                             device const float *row_b [[buffer(1)]],\n"
    "                             device const float *x_init [[buffer(2)]],\n"
    "                             device const float *cw [[buffer(3)]],\n"
    "                             device const float *cwt [[buffer(4)]],\n"
    "                             device atomic_uint *st_buf [[buffer(5)]],\n"
    "                             constant LegP &P [[buffer(6)]],\n"
    "                             uint gid [[thread_position_in_grid]]) {\n"
    "    uint fl = 0u;\n"
    "    const uint r = P.row_lo + gid;\n"
    "    if (r < P.row_hi) {\n"
    "        if (row_ptr[r] > row_ptr[r + 1u]) fl |= EDA_ST_RANGE;\n"
    "        if ((P.mask & 1u) != 0u) {\n"
    "            const float a = row_b[2u * r], b = row_b[2u * r + 1u];\n"
    "            if (!isfinite(a) || !isfinite(b)) fl |= EDA_ST_NONFIN;\n"
    "            else if (b <= a) fl |= EDA_ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    if (gid == 0u) {\n"
    "        if (row_ptr[0] != 0u || row_ptr[P.n_rows] != P.n_cells) fl |= EDA_ST_RANGE;\n"
    "    }\n"
    "    const uint c_hi = (P.cell_hi != 0u) ? P.cell_hi : P.n_cells;\n"
    "    const uint ci = P.cell_lo + gid;\n"
    "    if (ci < c_hi) {\n"
    "        const float x = x_init[ci], w = cw[ci];\n"
    "        if (!isfinite(x) || !isfinite(w)) fl |= EDA_ST_NONFIN;\n"
    "        else if (w <= 0.0f) fl |= EDA_ST_RANGE;\n"
    "        if ((P.mask & 2u) != 0u) {\n"
    "            const float wt = cwt[ci];\n"
    "            if (!isfinite(wt)) fl |= EDA_ST_NONFIN;\n"
    "            else if (wt <= 0.0f) fl |= EDA_ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    if (fl != 0u) atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// 32-thread tree-parallel exact continuous Abacus (weighted PAVA + box clamp).\n"
    "kernel void eda_legalize_row_pava(device const uint *row_ptr [[buffer(0)]],\n"
    "                                  device const float *row_b [[buffer(1)]],\n"
    "                                  device const float *x_init [[buffer(2)]],\n"
    "                                  device const float *cw [[buffer(3)]],\n"
    "                                  device const float *cwt [[buffer(4)]],\n"
    "                                  device float *x_out [[buffer(5)]],\n"
    "                                  device LegCl *cl_buf [[buffer(6)]],\n"
    "                                  device float4 *row_tot [[buffer(7)]],\n"
    "                                  device atomic_uint *st_buf [[buffer(8)]],\n"
    "                                  constant LegP &P [[buffer(9)]],\n"
    "                                  uint tgid [[threadgroup_position_in_grid]],\n"
    "                                  uint tid [[thread_index_in_threadgroup]]) {\n"
    "    const uint r = P.row_lo + tgid;\n"
    "    if (r >= P.row_hi) return;\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) {\n"
    "        if (tid == 0u) row_tot[tgid] = float4(0.0f);\n"
    "        return;\n"
    "    }\n"
    "    const uint c0 = row_ptr[r], c1 = row_ptr[r + 1u];\n"
    "    const uint m = c1 - c0;\n"
    "    if (m == 0u) {\n"
    "        if (tid == 0u) row_tot[tgid] = float4(0.0f);\n"
    "        return;\n"
    "    }\n"
    "    const float r_xmin = ((P.mask & 1u) != 0u) ? row_b[2u * r] : P.x_min;\n"
    "    const float r_xmax = ((P.mask & 1u) != 0u) ? row_b[2u * r + 1u] : P.x_max;\n"
    "    const bool has_wt = (P.mask & 2u) != 0u;\n"
    "\n"
    "    const uint lo = uint((ulong(m) * tid) / 32ul);\n"
    "    const uint hi = uint((ulong(m) * (tid + 1u)) / 32ul);\n"
    "    float2 w_sl = float2(0.0f);\n"
    "    for (uint k = lo; k < hi; k++) w_sl = df_add_f(w_sl, cw[c0 + k]);\n"
    "\n"
    "    threadgroup float2 tg_off[32];\n"
    "    threadgroup float2 tg_wtot;\n"
    "    threadgroup uint tg_cnt[32], tg_base[32], tg_bad;\n"
    "    tg_off[tid] = w_sl;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float2 acc = float2(0.0f);\n"
    "        for (uint t = 0u; t < 32u; t++) {\n"
    "            const float2 d = tg_off[t];\n"
    "            tg_off[t] = acc;\n"
    "            acc = df_add(acc, d);\n"
    "        }\n"
    "        tg_wtot = acc;\n"
    "        const float2 cap = df_sub(float2(r_xmax, 0.0f), float2(r_xmin, 0.0f));\n"
    "        tg_bad = df_gt(acc, cap) ? 1u : 0u;\n"
    "        if (tg_bad != 0u) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_RANGE, memory_order_relaxed);\n"
    "            row_tot[tgid] = float4(0.0f);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_bad != 0u) return;\n"
    "\n"
    "    // Phase 1: independent slice PAVA in parallel across 32 threads.\n"
    "    float2 pref = tg_off[tid];\n"
    "    uint sp = 0u;\n"
    "    device LegCl *my_cl = cl_buf + c0 + lo;\n"
    "    for (uint k = lo; k < hi; k++) {\n"
    "        const uint idx = c0 + k;\n"
    "        const float wt = has_wt ? cwt[idx] : 1.0f;\n"
    "        const float2 zi = df_sub(float2(x_init[idx], 0.0f), pref);\n"
    "        LegCl cur;\n"
    "        cur.first = k; cur.last = k;\n"
    "        cur.e = float2(wt, 0.0f);\n"
    "        cur.q = df_mul_f(zi, wt);\n"
    "        if (!isfinite(cur.q.x) || !isfinite(cur.e.x)) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "        }\n"
    "        while (sp > 0u) {\n"
    "            const LegCl prev = my_cl[sp - 1u];\n"
    "            if (!df_ratio_gt(prev.q, prev.e, cur.q, cur.e)) break;\n"
    "            cur.first = prev.first;\n"
    "            cur.e = df_add(prev.e, cur.e);\n"
    "            cur.q = df_add(prev.q, cur.q);\n"
    "            if (!isfinite(cur.q.x) || !isfinite(cur.e.x)) {\n"
    "                atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "            }\n"
    "            sp--;\n"
    "        }\n"
    "        my_cl[sp++] = cur;\n"
    "        pref = df_add_f(pref, cw[idx]);\n"
    "    }\n"
    "    tg_cnt[tid] = sp;\n"
    "    tg_base[tid] = lo;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Phase 2: 5-step associative binary-tree PAVA stack merge.\n"
    "    for (uint stride = 1u; stride < 32u; stride <<= 1u) {\n"
    "        if ((tid & ((stride << 1u) - 1u)) == 0u && (tid + stride) < 32u) {\n"
    "            uint nL = tg_cnt[tid];\n"
    "            const uint nR = tg_cnt[tid + stride];\n"
    "            device LegCl *dstL = cl_buf + c0 + tg_base[tid];\n"
    "            device const LegCl *srcR = cl_buf + c0 + tg_base[tid + stride];\n"
    "            for (uint j = 0u; j < nR; j++) {\n"
    "                LegCl cur = srcR[j];\n"
    "                while (nL > 0u) {\n"
    "                    const LegCl prev = dstL[nL - 1u];\n"
    "                    if (!df_ratio_gt(prev.q, prev.e, cur.q, cur.e)) break;\n"
    "                    cur.first = prev.first;\n"
    "                    cur.e = df_add(prev.e, cur.e);\n"
    "                    cur.q = df_add(prev.q, cur.q);\n"
    "                    if (!isfinite(cur.q.x) || !isfinite(cur.e.x)) {\n"
    "                        atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "                    }\n"
    "                    nL--;\n"
    "                }\n"
    "                dstL[nL++] = cur;\n"
    "            }\n"
    "            tg_cnt[tid] = nL;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    // Phase 3: parallel binary-search scatter with exact box clamp.\n"
    "    const uint n_cl = tg_cnt[0];\n"
    "    const float2 y_lo = float2(r_xmin, 0.0f);\n"
    "    const float2 y_hi = df_sub(float2(r_xmax, 0.0f), tg_wtot);\n"
    "    if (lo < hi) {\n"
    "        uint b_lo = 0u, b_hi = n_cl - 1u;\n"
    "        while (b_lo < b_hi) {\n"
    "            const uint mid = (b_lo + b_hi) >> 1u;\n"
    "            if (cl_buf[c0 + mid].last < lo) b_lo = mid + 1u;\n"
    "            else b_hi = mid;\n"
    "        }\n"
    "        uint ci = b_lo;\n"
    "        float2 yc = df_div(cl_buf[c0 + ci].q, cl_buf[c0 + ci].e);\n"
    "        if (!isfinite(yc.x)) atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "        if (df_gt(y_lo, yc)) yc = y_lo;\n"
    "        if (df_gt(yc, y_hi)) yc = y_hi;\n"
    "        float2 pf = tg_off[tid];\n"
    "        for (uint k = lo; k < hi; k++) {\n"
    "            while (k > cl_buf[c0 + ci].last) {\n"
    "                ci++;\n"
    "                yc = df_div(cl_buf[c0 + ci].q, cl_buf[c0 + ci].e);\n"
    "                if (!isfinite(yc.x)) atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "                if (df_gt(y_lo, yc)) yc = y_lo;\n"
    "                if (df_gt(yc, y_hi)) yc = y_hi;\n"
    "            }\n"
    "            const uint idx = c0 + k;\n"
    "            float xf = df_add(yc, pf).x;\n"
    "            if (xf < r_xmin) xf = r_xmin;\n"
    "            const float lim = r_xmax - cw[idx];\n"
    "            if (xf > lim) xf = lim;\n"
    "            x_out[idx] = xf;\n"
    "            pf = df_add_f(pf, cw[idx]);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "\n"
    "    // 1-ULP float32 zero-overlap guard (32-thread parallel pre-check).\n"
    "    bool need_fix = false;\n"
    "    for (uint k = max(lo, 1u); k < hi; k++) {\n"
    "        if (x_out[c0 + k] < x_out[c0 + k - 1u] + cw[c0 + k - 1u]) { need_fix = true; break; }\n"
    "    }\n"
    "    if (tid == 0u && x_out[c0 + m - 1u] + cw[c0 + m - 1u] > r_xmax) need_fix = true;\n"
    "    if (simd_any(need_fix) && tid == 0u) {\n"
    "        for (uint k = 1u; k < m; k++) {\n"
    "            const float pe = x_out[c0 + k - 1u] + cw[c0 + k - 1u];\n"
    "            if (x_out[c0 + k] < pe) x_out[c0 + k] = pe;\n"
    "        }\n"
    "        if (x_out[c0 + m - 1u] + cw[c0 + m - 1u] > r_xmax) {\n"
    "            float lim = r_xmax - cw[c0 + m - 1u];\n"
    "            while (lim + cw[c0 + m - 1u] > r_xmax && lim > r_xmin) lim = nextafter(lim, -FLT_MAX);\n"
    "            x_out[c0 + m - 1u] = lim;\n"
    "            for (uint k = m - 1u; k > 0u; k--) {\n"
    "                const uint idx = c0 + k - 1u;\n"
    "                if (x_out[idx] + cw[idx] > x_out[idx + 1u]) {\n"
    "                    float p = x_out[idx + 1u] - cw[idx];\n"
    "                    while (p + cw[idx] > x_out[idx + 1u] && p > r_xmin) p = nextafter(p, -FLT_MAX);\n"
    "                    x_out[idx] = max(r_xmin, p);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "\n"
    "    float2 l1 = float2(0.0f), qd = float2(0.0f);\n"
    "    float md = 0.0f;\n"
    "    for (uint k = lo; k < hi; k++) {\n"
    "        const uint idx = c0 + k;\n"
    "        const float d = fabs(x_out[idx] - x_init[idx]);\n"
    "        const float wt = has_wt ? cwt[idx] : 1.0f;\n"
    "        l1 = df_add_f(l1, d);\n"
    "        qd = df_add_f(qd, wt * d * d);\n"
    "        md = max(md, d);\n"
    "    }\n"
    "    l1 = df_simd_sum(l1); qd = df_simd_sum(qd); md = simd_max(md);\n"
    "    if (tid == 0u) row_tot[tgid] = float4(l1.x, l1.y, qd.x, md);\n"
    "}\n"
    "\n"
    "// Exact site-grid snapped Abacus (1 thread per row, 48-bit df).\n"
    "kernel void eda_legalize_row_site(device const uint *row_ptr [[buffer(0)]],\n"
    "                                  device const float *row_b [[buffer(1)]],\n"
    "                                  device const float *x_init [[buffer(2)]],\n"
    "                                  device const float *cw [[buffer(3)]],\n"
    "                                  device const float *cwt [[buffer(4)]],\n"
    "                                  device float *x_out [[buffer(5)]],\n"
    "                                  device LegSiteCl *cl_buf [[buffer(6)]],\n"
    "                                  device float4 *row_tot [[buffer(7)]],\n"
    "                                  device atomic_uint *st_buf [[buffer(8)]],\n"
    "                                  constant LegP &P [[buffer(9)]],\n"
    "                                  uint gid [[thread_position_in_grid]]) {\n"
    "    const uint r = P.row_lo + gid;\n"
    "    if (r >= P.row_hi) return;\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) {\n"
    "        row_tot[gid] = float4(0.0f); return;\n"
    "    }\n"
    "    const uint c0 = row_ptr[r], c1 = row_ptr[r + 1u];\n"
    "    const uint m = c1 - c0;\n"
    "    if (m == 0u) { row_tot[gid] = float4(0.0f); return; }\n"
    "    const float r_xmin = ((P.mask & 1u) != 0u) ? row_b[2u * r] : P.x_min;\n"
    "    const float r_xmax = ((P.mask & 1u) != 0u) ? row_b[2u * r + 1u] : P.x_max;\n"
    "    const float sw = P.site_width;\n"
    "    const bool has_wt = (P.mask & 2u) != 0u;\n"
    "    float2 wtot = float2(0.0f);\n"
    "    for (uint k = 0u; k < m; k++) wtot = df_add_f(wtot, cw[c0 + k]);\n"
    "    const float2 cap = df_sub(float2(r_xmax, 0.0f), float2(r_xmin, 0.0f));\n"
    "    if (df_gt(wtot, cap)) {\n"
    "        atomic_fetch_or_explicit(&st_buf[0], EDA_ST_RANGE, memory_order_relaxed);\n"
    "        row_tot[gid] = float4(0.0f); return;\n"
    "    }\n"
    "    device LegSiteCl *cl = cl_buf + c0;\n"
    "    uint sp = 0u;\n"
    "    for (uint k = 0u; k < m; k++) {\n"
    "        const uint idx = c0 + k;\n"
    "        const float wt = has_wt ? cwt[idx] : 1.0f;\n"
    "        const float wi = cw[idx];\n"
    "        const float hi_s = r_xmin + floor((r_xmax - r_xmin - wi) / sw) * sw;\n"
    "        float xc = r_xmin + floor((x_init[idx] - r_xmin) / sw + 0.5f) * sw;\n"
    "        xc = clamp(xc, r_xmin, hi_s);\n"
    "        LegSiteCl cur;\n"
    "        cur.first = k; cur.last = k;\n"
    "        cur.e = float2(wt, 0.0f);\n"
    "        cur.q = df_mul_f(df_sub(float2(x_init[idx], 0.0f), float2(r_xmin, 0.0f)), wt);\n"
    "        cur.w = float2(wi, 0.0f);\n"
    "        cur.xs = xc; cur.pad = 0.0f;\n"
    "        if (!isfinite(cur.q.x) || !isfinite(xc)) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "            row_tot[gid] = float4(0.0f); return;\n"
    "        }\n"
    "        while (sp > 0u && df_gt(df_add(float2(cl[sp - 1u].xs, 0.0f), cl[sp - 1u].w), float2(cur.xs, 0.0f))) {\n"
    "            const LegSiteCl prev = cl[sp - 1u];\n"
    "            cur.first = prev.first;\n"
    "            const float2 ne = df_add(prev.e, cur.e);\n"
    "            const float2 nq = df_sub(df_add(prev.q, cur.q), df_mul(cur.e, prev.w));\n"
    "            const float2 nw = df_add(prev.w, cur.w);\n"
    "            const float opt_rel = df_div(nq, ne).x;\n"
    "            if (!isfinite(opt_rel)) {\n"
    "                atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "                row_tot[gid] = float4(0.0f); return;\n"
    "            }\n"
    "            const float hi_c = r_xmin + floor(df_sub(cap, nw).x / sw) * sw;\n"
    "            const float xs = clamp(r_xmin + floor(opt_rel / sw + 0.5f) * sw, r_xmin, hi_c);\n"
    "            cur.e = ne; cur.q = nq; cur.w = nw; cur.xs = xs;\n"
    "            sp--;\n"
    "        }\n"
    "        cl[sp++] = cur;\n"
    "    }\n"
    "    for (uint c = 0u; c < sp; c++) {\n"
    "        float2 off = float2(cl[c].xs, 0.0f);\n"
    "        for (uint k = cl[c].first; k <= cl[c].last; k++) {\n"
    "            const uint idx = c0 + k;\n"
    "            float xf = clamp(off.x, r_xmin, r_xmax - cw[idx]);\n"
    "            x_out[idx] = xf;\n"
    "            off = df_add_f(off, cw[idx]);\n"
    "        }\n"
    "    }\n"
    "    for (uint k = 1u; k < m; k++) {\n"
    "        const float pe = x_out[c0 + k - 1u] + cw[c0 + k - 1u];\n"
    "        if (x_out[c0 + k] < pe) x_out[c0 + k] = pe;\n"
    "    }\n"
    "    if (x_out[c0 + m - 1u] + cw[c0 + m - 1u] > r_xmax) {\n"
    "        float lim = r_xmax - cw[c0 + m - 1u];\n"
    "        while (lim + cw[c0 + m - 1u] > r_xmax && lim > r_xmin) lim = nextafter(lim, -FLT_MAX);\n"
    "        x_out[c0 + m - 1u] = lim;\n"
    "        for (uint k = m - 1u; k > 0u; k--) {\n"
    "            const uint idx = c0 + k - 1u;\n"
    "            if (x_out[idx] + cw[idx] > x_out[idx + 1u]) {\n"
    "                float p = x_out[idx + 1u] - cw[idx];\n"
    "                while (p + cw[idx] > x_out[idx + 1u] && p > r_xmin) p = nextafter(p, -FLT_MAX);\n"
    "                x_out[idx] = max(r_xmin, p);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    float2 l1 = float2(0.0f), qd = float2(0.0f);\n"
    "    float md = 0.0f;\n"
    "    for (uint k = 0u; k < m; k++) {\n"
    "        const uint idx = c0 + k;\n"
    "        const float d = fabs(x_out[idx] - x_init[idx]);\n"
    "        const float wt = has_wt ? cwt[idx] : 1.0f;\n"
    "        l1 = df_add_f(l1, d); qd = df_add_f(qd, wt * d * d); md = max(md, d);\n"
    "    }\n"
    "    row_tot[gid] = float4(l1.x, l1.y, qd.x, md);\n"
    "}\n"
    "\n"
    "kernel void eda_legalize_reduce(device const float4 *row_tot [[buffer(0)]],\n"
    "                                device float *totals_out [[buffer(1)]],\n"
    "                                device atomic_uint *st_buf [[buffer(2)]],\n"
    "                                constant LegP &P [[buffer(3)]],\n"
    "                                uint tid [[thread_index_in_threadgroup]],\n"
    "                                uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                                uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    const uint nr = P.row_hi - P.row_lo;\n"
    "    float2 l1 = float2(0.0f), qd = float2(0.0f);\n"
    "    float md = 0.0f;\n"
    "    for (uint i = tid; i < nr; i += EDA_TG) {\n"
    "        const float4 v = row_tot[i];\n"
    "        l1 = df_add(l1, float2(v.x, v.y));\n"
    "        qd = df_add_f(qd, v.z);\n"
    "        md = max(md, v.w);\n"
    "    }\n"
    "    l1 = df_simd_sum(l1); qd = df_simd_sum(qd); md = simd_max(md);\n"
    "    threadgroup float2 sg_l[8], sg_q[8];\n"
    "    threadgroup float sg_m[8];\n"
    "    if (sgl == 0u) { sg_l[sg] = l1; sg_q[sg] = qd; sg_m[sg] = md; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "        float2 fl = float2(0.0f), fq = float2(0.0f);\n"
    "        float fm = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) {\n"
    "            fl = df_add(fl, sg_l[k]); fq = df_add(fq, sg_q[k]); fm = max(fm, sg_m[k]);\n"
    "        }\n"
    "        if (!isfinite(fl.x) || !isfinite(fq.x) || !isfinite(fm)) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "        } else {\n"
    "            totals_out[0] = fl.x; totals_out[1] = fq.x; totals_out[2] = fm;\n"
    "            atomic_store_explicit(&st_buf[4], as_type<uint>(fl.x), memory_order_relaxed);\n"
    "            atomic_store_explicit(&st_buf[5], as_type<uint>(fl.y), memory_order_relaxed);\n"
    "            atomic_store_explicit(&st_buf[6], as_type<uint>(fq.x), memory_order_relaxed);\n"
    "            atomic_store_explicit(&st_buf[7], as_type<uint>(fm), memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------- Pillar 5: Multi-Corner Levelized STA ----------------\n"
    "kernel void eda_fill_u32(device uint *buf [[buffer(0)]],\n"
    "                         constant uint &n [[buffer(1)]],\n"
    "                         constant uint &val [[buffer(2)]],\n"
    "                         uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < n) buf[gid] = val;\n"
    "}\n"
    "\n"
    "kernel void eda_val_sta_data(device const uint *level_ptr [[buffer(0)]],\n"
    "                             device const uint *level_pins [[buffer(1)]],\n"
    "                             device const uint *in_ptr [[buffer(2)]],\n"
    "                             device const uint *out_ptr [[buffer(3)]],\n"
    "                             device const StaArc *arcs [[buffer(4)]],\n"
    "                             device const StaCorner *corners [[buffer(5)]],\n"
    "                             device const float *pin_slew [[buffer(6)]],\n"
    "                             device const float *pi_l [[buffer(7)]],\n"
    "                             device const float *pi_e [[buffer(8)]],\n"
    "                             device const float *po_r [[buffer(9)]],\n"
    "                             device const float *po_h [[buffer(10)]],\n"
    "                             device atomic_uint *pin_lvl [[buffer(11)]],\n"
    "                             device atomic_uint *st_buf [[buffer(12)]],\n"
    "                             constant StaP &P [[buffer(13)]],\n"
    "                             uint gid [[thread_position_in_grid]]) {\n"
    "    uint fl = 0u;\n"
    "    if (gid < P.n_edges) {\n"
    "        const StaArc a = arcs[gid];\n"
    "        if (!isfinite(a.d0) || !isfinite(a.k_slew) || !isfinite(a.k_cap) ||\n"
    "            !isfinite(a.c_load) || !isfinite(a.r_drv) || !isfinite(a.c_wire) ||\n"
    "            !isfinite(a.rc_pi) || !isfinite(a.early_ratio)) fl |= EDA_ST_NONFIN;\n"
    "        else if (a.d0 < 0.0f || a.k_slew < 0.0f || a.k_cap < 0.0f ||\n"
    "                 a.c_load < 0.0f || a.r_drv < 0.0f || a.c_wire < 0.0f ||\n"
    "                 a.rc_pi < 0.0f || a.early_ratio <= 0.0f || a.early_ratio > 1.0f) fl |= EDA_ST_RANGE;\n"
    "    }\n"
    "    if (gid < P.n_corners) {\n"
    "        const StaCorner c = corners[gid];\n"
    "        if (!isfinite(c.ds_l) || !isfinite(c.ds_e) || !isfinite(c.rc_l) ||\n"
    "            !isfinite(c.rc_e) || !isfinite(c.slew_sc) || !isfinite(c.t_clk) ||\n"
    "            !isfinite(c.s_mgn) || !isfinite(c.h_mgn)) fl |= EDA_ST_NONFIN;\n"
    "        else if (c.ds_l <= 0.0f || c.ds_e <= 0.0f || c.ds_e > c.ds_l ||\n"
    "                 c.rc_l <= 0.0f || c.rc_e <= 0.0f || c.rc_e > c.rc_l ||\n"
    "                 c.slew_sc <= 0.0f || c.t_clk <= 0.0f || c.s_mgn < 0.0f || c.h_mgn < 0.0f)\n"
    "            fl |= EDA_ST_RANGE;\n"
    "    }\n"
    "    if (gid < P.n_pins) {\n"
    "        if ((P.mask & 1u) != 0u) {\n"
    "            const float s = pin_slew[gid];\n"
    "            if (!isfinite(s)) fl |= EDA_ST_NONFIN;\n"
    "            else if (s < 0.0f) fl |= EDA_ST_RANGE;\n"
    "        }\n"
    "        if ((P.mask & 2u) != 0u && !isfinite(pi_l[gid])) fl |= EDA_ST_NONFIN;\n"
    "        if ((P.mask & 4u) != 0u && !isfinite(pi_e[gid])) fl |= EDA_ST_NONFIN;\n"
    "        if ((P.mask & 8u) != 0u && !isfinite(po_r[gid])) fl |= EDA_ST_NONFIN;\n"
    "        if ((P.mask & 16u) != 0u && !isfinite(po_h[gid])) fl |= EDA_ST_NONFIN;\n"
    "        if (in_ptr[gid] > in_ptr[gid + 1u] || out_ptr[gid] > out_ptr[gid + 1u]) fl |= EDA_ST_RANGE;\n"
    "        // Map level_pins[gid] to its level via binary search on level_ptr.\n"
    "        const uint v = level_pins[gid];\n"
    "        if (v >= P.n_pins) {\n"
    "            fl |= EDA_ST_RANGE;\n"
    "        } else {\n"
    "            uint lo = 0u, hi = P.n_levels - 1u;\n"
    "            while (lo < hi) {\n"
    "                const uint mid = (lo + hi) >> 1u;\n"
    "                if (level_ptr[mid + 1u] <= gid) lo = mid + 1u;\n"
    "                else hi = mid;\n"
    "            }\n"
    "            const uint prev = atomic_exchange_explicit(&pin_lvl[v], lo, memory_order_relaxed);\n"
    "            if (prev != 0xFFFFFFFFu) fl |= EDA_ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    if (gid < P.n_levels) {\n"
    "        if (level_ptr[gid] > level_ptr[gid + 1u]) fl |= EDA_ST_RANGE;\n"
    "    }\n"
    "    if (gid == 0u) {\n"
    "        if (level_ptr[0] != 0u || level_ptr[P.n_levels] != P.n_pins ||\n"
    "            in_ptr[0] != 0u || in_ptr[P.n_pins] != P.n_edges ||\n"
    "            out_ptr[0] != 0u || out_ptr[P.n_pins] != P.n_edges) fl |= EDA_ST_RANGE;\n"
    "    }\n"
    "    if (fl != 0u) atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void eda_val_sta_dag(device const uint *in_ptr [[buffer(0)]],\n"
    "                            device const uint *in_src [[buffer(1)]],\n"
    "                            device const uint *out_ptr [[buffer(2)]],\n"
    "                            device const uint *out_dst [[buffer(3)]],\n"
    "                            device const uint *out_eid [[buffer(4)]],\n"
    "                            device const uint *pin_lvl [[buffer(5)]],\n"
    "                            device atomic_uint *st_buf [[buffer(6)]],\n"
    "                            constant StaP &P [[buffer(7)]],\n"
    "                            uint v [[thread_position_in_grid]]) {\n"
    "    if (v >= P.n_pins) return;\n"
    "    uint fl = 0u;\n"
    "    const uint lv = pin_lvl[v];\n"
    "    if (lv == 0xFFFFFFFFu) fl |= EDA_ST_RANGE;\n"
    "    else {\n"
    "        const uint e0 = in_ptr[v], e1 = in_ptr[v + 1u];\n"
    "        if (e1 <= P.n_edges) {\n"
    "            for (uint e = e0; e < e1; e++) {\n"
    "                const uint u = in_src[e];\n"
    "                if (u >= P.n_pins || pin_lvl[u] >= lv) { fl |= EDA_ST_RANGE; break; }\n"
    "            }\n"
    "        }\n"
    "        const uint o0 = out_ptr[v], o1 = out_ptr[v + 1u];\n"
    "        if (o1 <= P.n_edges) {\n"
    "            for (uint j = o0; j < o1; j++) {\n"
    "                const uint dst = out_dst[j], eid = out_eid[j];\n"
    "                if (dst >= P.n_pins || eid >= P.n_edges || in_src[eid] != v || lv >= pin_lvl[dst]) {\n"
    "                    fl |= EDA_ST_RANGE; break;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (fl != 0u) atomic_fetch_or_explicit(&st_buf[0], fl, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void eda_sta_prep_ind(device const uint *level_ptr [[buffer(0)]],\n"
    "                             device uint *ind_args [[buffer(1)]],\n"
    "                             device const uint *st_buf [[buffer(2)]],\n"
    "                             constant StaP &P [[buffer(3)]],\n"
    "                             uint l [[thread_position_in_grid]]) {\n"
    "    if (l >= P.n_levels) return;\n"
    "    uint gx = 0u;\n"
    "    if (st_buf[0] == 0u) {\n"
    "        const uint k0 = level_ptr[l], k1 = level_ptr[l + 1u];\n"
    "        if (k1 > k0) gx = (k1 - k0 + EDA_TG - 1u) / EDA_TG;\n"
    "    }\n"
    "    const uint gy = (P.c_hi - P.c_lo + 3u) >> 2;\n"
    "    ind_args[l * 3u + 0u] = gx;\n"
    "    ind_args[l * 3u + 1u] = (gx > 0u) ? gy : 1u;\n"
    "    ind_args[l * 3u + 2u] = 1u;\n"
    "}\n"
    "\n"
    "// 4-corner-per-thread levelized forward propagation.\n"
    "kernel void eda_sta_fwd_level(device const uint *level_ptr [[buffer(0)]],\n"
    "                              device const uint *level_pins [[buffer(1)]],\n"
    "                              device const uint *in_ptr [[buffer(2)]],\n"
    "                              device const uint *in_src [[buffer(3)]],\n"
    "                              device const StaArc *arcs [[buffer(4)]],\n"
    "                              device const StaCorner *corners [[buffer(5)]],\n"
    "                              device const float *pin_slew [[buffer(6)]],\n"
    "                              device const float *pi_l [[buffer(7)]],\n"
    "                              device const float *pi_e [[buffer(8)]],\n"
    "                              device float *arr_l [[buffer(9)]],\n"
    "                              device float *arr_e [[buffer(10)]],\n"
    "                              device const uint *st_buf [[buffer(11)]],\n"
    "                              constant StaP &P [[buffer(12)]],\n"
    "                              uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (st_buf[0] != 0u) return;\n"
    "    const uint k0 = level_ptr[P.lvl_k0], k1 = level_ptr[P.lvl_k0 + 1u];\n"
    "    const uint k = k0 + gid.x;\n"
    "    const uint c0 = P.c_lo + gid.y * 4u;\n"
    "    if (k >= k1 || c0 >= P.c_hi) return;\n"
    "    const uint nc = min(4u, P.c_hi - c0);\n"
    "    const uint v = level_pins[k];\n"
    "    const uint e0 = in_ptr[v], e1 = in_ptr[v + 1u];\n"
    "    const bool use_f4 = (P.mask & 32u) != 0u;\n"
    "    device float4 *al4 = (device float4 *)arr_l;\n"
    "    device float4 *ae4 = (device float4 *)arr_e;\n"
    "    const ulong gbase4 = ulong(gid.y) * ulong(P.n_pins);\n"
    "    if (e0 == e1) {\n"
    "        const float vl = ((P.mask & 2u) != 0u) ? pi_l[v] : 0.0f;\n"
    "        const float ve = ((P.mask & 4u) != 0u) ? pi_e[v] : 0.0f;\n"
    "        if (use_f4) {\n"
    "            al4[gbase4 + ulong(v)] = float4(vl);\n"
    "            ae4[gbase4 + ulong(v)] = float4(ve);\n"
    "        } else {\n"
    "            for (uint c = 0u; c < nc; c++) {\n"
    "                const ulong off = ulong(c0 + c) * ulong(P.n_pins) + ulong(v);\n"
    "                arr_l[off] = vl; arr_e[off] = ve;\n"
    "            }\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    float4 v_dsl, v_dse, v_rcl, v_rce, v_sl;\n"
    "    for (uint c = 0u; c < 4u; c++) {\n"
    "        const StaCorner cc = corners[c0 + min(c, nc - 1u)];\n"
    "        v_dsl[c] = cc.ds_l; v_dse[c] = cc.ds_e;\n"
    "        v_rcl[c] = cc.rc_l; v_rce[c] = cc.rc_e; v_sl[c] = cc.slew_sc;\n"
    "    }\n"
    "    float4 amx = float4(-FLT_MAX), amn = float4(FLT_MAX);\n"
    "    const bool has_sl = (P.mask & 1u) != 0u;\n"
    "    for (uint e = e0; e < e1; e++) {\n"
    "        const uint u = in_src[e];\n"
    "        const StaArc a = arcs[e];\n"
    "        const float su = has_sl ? pin_slew[u] : 0.0f;\n"
    "        const float dw = fma(a.r_drv, a.c_wire, a.rc_pi);\n"
    "        const float dg0 = fma(a.k_cap, a.c_load, a.d0);\n"
    "        const float4 dg = fma(float4(a.k_slew * su), v_sl, float4(dg0));\n"
    "        const float4 dmax = fma(v_rcl, float4(dw), v_dsl * dg);\n"
    "        const float4 dmin = float4(a.early_ratio) * fma(v_rce, float4(dw), v_dse * dg);\n"
    "        float4 ul, ue;\n"
    "        if (use_f4) {\n"
    "            ul = al4[gbase4 + ulong(u)];\n"
    "            ue = ae4[gbase4 + ulong(u)];\n"
    "        } else {\n"
    "            for (uint c = 0u; c < 4u; c++) {\n"
    "                const ulong uoff = ulong(c0 + min(c, nc - 1u)) * ulong(P.n_pins) + ulong(u);\n"
    "                ul[c] = arr_l[uoff]; ue[c] = arr_e[uoff];\n"
    "            }\n"
    "        }\n"
    "        amx = max(amx, ul + dmax);\n"
    "        amn = min(amn, ue + dmin);\n"
    "    }\n"
    "    if (use_f4) {\n"
    "        al4[gbase4 + ulong(v)] = amx;\n"
    "        ae4[gbase4 + ulong(v)] = amn;\n"
    "    } else {\n"
    "        for (uint c = 0u; c < nc; c++) {\n"
    "            const ulong off = ulong(c0 + c) * ulong(P.n_pins) + ulong(v);\n"
    "            arr_l[off] = amx[c]; arr_e[off] = amn[c];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void eda_sta_bwd_level(device const uint *level_ptr [[buffer(0)]],\n"
    "                              device const uint *level_pins [[buffer(1)]],\n"
    "                              device const uint *out_ptr [[buffer(2)]],\n"
    "                              device const uint *out_dst [[buffer(3)]],\n"
    "                              device const uint *out_eid [[buffer(4)]],\n"
    "                              device const StaArc *arcs [[buffer(5)]],\n"
    "                              device const StaCorner *corners [[buffer(6)]],\n"
    "                              device const float *pin_slew [[buffer(7)]],\n"
    "                              device const float *po_r [[buffer(8)]],\n"
    "                              device const float *po_h [[buffer(9)]],\n"
    "                              device const float *arr_l [[buffer(10)]],\n"
    "                              device const float *arr_e [[buffer(11)]],\n"
    "                              device float *req_l [[buffer(12)]],\n"
    "                              device float *req_e [[buffer(13)]],\n"
    "                              device float *slk_s [[buffer(14)]],\n"
    "                              device float *slk_h [[buffer(15)]],\n"
    "                              device atomic_uint *st_buf [[buffer(16)]],\n"
    "                              constant StaP &P [[buffer(17)]],\n"
    "                              uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "    const uint k0 = level_ptr[P.lvl_k0], k1 = level_ptr[P.lvl_k0 + 1u];\n"
    "    const uint k = k0 + gid.x;\n"
    "    const uint c0 = P.c_lo + gid.y * 4u;\n"
    "    if (k >= k1 || c0 >= P.c_hi) return;\n"
    "    const uint nc = min(4u, P.c_hi - c0);\n"
    "    const uint u = level_pins[k];\n"
    "    const uint o0 = out_ptr[u], o1 = out_ptr[u + 1u];\n"
    "    const bool use_f4_a = (P.mask & 32u) != 0u;\n"
    "    const bool use_f4_r = (P.mask & 64u) != 0u;\n"
    "    device const float4 *al4 = (device const float4 *)arr_l;\n"
    "    device const float4 *ae4 = (device const float4 *)arr_e;\n"
    "    device float4 *rl4 = (device float4 *)req_l;\n"
    "    device float4 *re4 = (device float4 *)req_e;\n"
    "    const ulong gbase4 = ulong(gid.y) * ulong(P.n_pins);\n"
    "    float4 v_dsl, v_dse, v_rcl, v_rce, v_sl, v_rb, v_hb;\n"
    "    for (uint c = 0u; c < 4u; c++) {\n"
    "        const StaCorner cc = corners[c0 + min(c, nc - 1u)];\n"
    "        v_dsl[c] = cc.ds_l; v_dse[c] = cc.ds_e;\n"
    "        v_rcl[c] = cc.rc_l; v_rce[c] = cc.rc_e; v_sl[c] = cc.slew_sc;\n"
    "        v_rb[c] = cc.t_clk - cc.s_mgn; v_hb[c] = cc.h_mgn;\n"
    "    }\n"
    "    float4 rmn, rmx;\n"
    "    if (o0 == o1) {\n"
    "        const float ro = ((P.mask & 8u) != 0u) ? po_r[u] : 0.0f;\n"
    "        const float ho = ((P.mask & 16u) != 0u) ? po_h[u] : 0.0f;\n"
    "        rmn = v_rb - float4(ro);\n"
    "        rmx = v_hb + float4(ho);\n"
    "    } else {\n"
    "        const float su = ((P.mask & 1u) != 0u) ? pin_slew[u] : 0.0f;\n"
    "        rmn = float4(FLT_MAX); rmx = float4(-FLT_MAX);\n"
    "        for (uint idx = o0; idx < o1; idx++) {\n"
    "            const uint v = out_dst[idx];\n"
    "            const StaArc a = arcs[out_eid[idx]];\n"
    "            const float dw = fma(a.r_drv, a.c_wire, a.rc_pi);\n"
    "            const float dg0 = fma(a.k_cap, a.c_load, a.d0);\n"
    "            const float4 dg = fma(float4(a.k_slew * su), v_sl, float4(dg0));\n"
    "            const float4 dmax = fma(v_rcl, float4(dw), v_dsl * dg);\n"
    "            const float4 dmin = float4(a.early_ratio) * fma(v_rce, float4(dw), v_dse * dg);\n"
    "            float4 vl, ve;\n"
    "            if (use_f4_r) {\n"
    "                vl = rl4[gbase4 + ulong(v)];\n"
    "                ve = re4[gbase4 + ulong(v)];\n"
    "            } else {\n"
    "                for (uint c = 0u; c < 4u; c++) {\n"
    "                    const ulong voff = ulong(c0 + min(c, nc - 1u)) * ulong(P.n_pins) + ulong(v);\n"
    "                    vl[c] = req_l[voff]; ve[c] = req_e[voff];\n"
    "                }\n"
    "            }\n"
    "            rmn = min(rmn, vl - dmax);\n"
    "            rmx = max(rmx, ve - dmin);\n"
    "        }\n"
    "    }\n"
    "    if (use_f4_r) {\n"
    "        rl4[gbase4 + ulong(u)] = rmn;\n"
    "        re4[gbase4 + ulong(u)] = rmx;\n"
    "    } else {\n"
    "        for (uint c = 0u; c < nc; c++) {\n"
    "            const ulong off = ulong(c0 + c) * ulong(P.n_pins) + ulong(u);\n"
    "            req_l[off] = rmn[c]; req_e[off] = rmx[c];\n"
    "        }\n"
    "    }\n"
    "    float4 al_v, ae_v;\n"
    "    if (use_f4_a) {\n"
    "        al_v = al4[gbase4 + ulong(u)];\n"
    "        ae_v = ae4[gbase4 + ulong(u)];\n"
    "    } else {\n"
    "        for (uint c = 0u; c < 4u; c++) {\n"
    "            const ulong off = ulong(c0 + min(c, nc - 1u)) * ulong(P.n_pins) + ulong(u);\n"
    "            al_v[c] = arr_l[off]; ae_v[c] = arr_e[off];\n"
    "        }\n"
    "    }\n"
    "    const float4 ss_v = rmn - al_v;\n"
    "    const float4 sh_v = ae_v - rmx;\n"
    "    for (uint c = 0u; c < nc; c++) {\n"
    "        const float ss = ss_v[c], sh = sh_v[c];\n"
    "        if (!isfinite(ss) || !isfinite(sh)) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "        }\n"
    "        const ulong off = ulong(c0 + c) * ulong(P.n_pins) + ulong(u);\n"
    "        slk_s[off] = ss; slk_h[off] = sh;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void eda_sta_corner_metrics(device const float *slk_s [[buffer(0)]],\n"
    "                                   device const float *slk_h [[buffer(1)]],\n"
    "                                   device float *cm_out [[buffer(2)]],\n"
    "                                   device atomic_uint *st_buf [[buffer(3)]],\n"
    "                                   constant StaP &P [[buffer(4)]],\n"
    "                                   uint tgid [[threadgroup_position_in_grid]],\n"
    "                                   uint tid [[thread_index_in_threadgroup]],\n"
    "                                   uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                                   uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    const uint s = P.c_lo + tgid;\n"
    "    if (s >= P.c_hi || atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "    const ulong base = ulong(s) * ulong(P.n_pins);\n"
    "    float ms = FLT_MAX, mh = FLT_MAX;\n"
    "    float2 ts = float2(0.0f), th = float2(0.0f);\n"
    "    for (uint v = tid; v < P.n_pins; v += EDA_TG) {\n"
    "        const float ss = slk_s[base + v], sh = slk_h[base + v];\n"
    "        ms = min(ms, ss); mh = min(mh, sh);\n"
    "        if (ss < 0.0f) ts = df_add_f(ts, ss);\n"
    "        if (sh < 0.0f) th = df_add_f(th, sh);\n"
    "    }\n"
    "    ms = simd_min(ms); mh = simd_min(mh);\n"
    "    ts = df_simd_sum(ts); th = df_simd_sum(th);\n"
    "    threadgroup float sg_ms[8], sg_mh[8];\n"
    "    threadgroup float2 sg_ts[8], sg_th[8];\n"
    "    if (sgl == 0u) { sg_ms[sg] = ms; sg_mh[sg] = mh; sg_ts[sg] = ts; sg_th[sg] = th; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float fms = FLT_MAX, fmh = FLT_MAX;\n"
    "        float2 fts = float2(0.0f), fth = float2(0.0f);\n"
    "        for (uint k = 0u; k < 8u; k++) {\n"
    "            fms = min(fms, sg_ms[k]); fmh = min(fmh, sg_mh[k]);\n"
    "            fts = df_add(fts, sg_ts[k]); fth = df_add(fth, sg_th[k]);\n"
    "        }\n"
    "        if (!isfinite(fms) || !isfinite(fts.x) || !isfinite(fmh) || !isfinite(fth.x)) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_NONFIN, memory_order_relaxed);\n"
    "        } else {\n"
    "            cm_out[tgid * 4u + 0u] = fms; cm_out[tgid * 4u + 1u] = fts.x;\n"
    "            cm_out[tgid * 4u + 2u] = fmh; cm_out[tgid * 4u + 3u] = fth.x;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void eda_sta_mirror_global(device const float *cm_out [[buffer(0)]],\n"
    "                                  device atomic_uint *st_buf [[buffer(1)]],\n"
    "                                  constant StaP &P [[buffer(2)]],\n"
    "                                  uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u || atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "    const uint nc = P.c_hi - P.c_lo;\n"
    "    float ws = FLT_MAX, wh = FLT_MAX;\n"
    "    float2 ts = float2(0.0f), th = float2(0.0f);\n"
    "    for (uint s = 0u; s < nc; s++) {\n"
    "        ws = min(ws, cm_out[s * 4u + 0u]);\n"
    "        ts = df_add_f(ts, cm_out[s * 4u + 1u]);\n"
    "        wh = min(wh, cm_out[s * 4u + 2u]);\n"
    "        th = df_add_f(th, cm_out[s * 4u + 3u]);\n"
    "    }\n"
    "    atomic_store_explicit(&st_buf[4], as_type<uint>(ws), memory_order_relaxed);\n"
    "    atomic_store_explicit(&st_buf[5], as_type<uint>(ts.x), memory_order_relaxed);\n"
    "    atomic_store_explicit(&st_buf[6], as_type<uint>(wh), memory_order_relaxed);\n"
    "    atomic_store_explicit(&st_buf[7], as_type<uint>(th.x), memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// ---------------- Pillar 6: Parallel Congestion-Aware Global Routing ----------------\n"
    "static inline uint rt_edge_cost(uint u, uint cap, uint hist, uint pen, uint use_soft) {\n"
    "    ulong c = ulong(EDA_ROUTE_BASE_COST) + ulong(hist);\n"
    "    const uint denom = (cap > 0u) ? cap : 1u;\n"
    "    if (u + 1u > cap) {\n"
    "        const ulong ov = ulong(u + 1u - cap);\n"
    "        c += (ulong(pen) * ov * 16ul) / ulong(denom) + ulong(pen);\n"
    "    } else if (use_soft != 0u && u > 0u && ulong(u + 1u) * 8ul >= ulong(cap) * 7ul) {\n"
    "        c += ulong(pen >> 3);\n"
    "    }\n"
    "    if (c > ulong(EDA_ROUTE_MAX_EDGE_COST)) c = ulong(EDA_ROUTE_MAX_EDGE_COST);\n"
    "    return uint(c);\n"
    "}\n"
    "\n"
    "static inline ulong rt_seg_h(device const uint *hp, uint gx, uint y, uint xa, uint xb) {\n"
    "    const uint lo = min(xa, xb), hi = max(xa, xb);\n"
    "    const ulong base = ulong(y) * ulong(gx);\n"
    "    return ulong(hp[base + hi] - hp[base + lo]);\n"
    "}\n"
    "static inline ulong rt_seg_v(device const uint *vp, uint gy, uint x, uint ya, uint yb) {\n"
    "    const uint lo = min(ya, yb), hi = max(ya, yb);\n"
    "    const ulong base = ulong(x) * ulong(gy);\n"
    "    return ulong(vp[base + hi] - vp[base + lo]);\n"
    "}\n"
    "\n"
    "static inline RoutePath rt_best_path(RouteNet net, constant RouteP &P,\n"
    "                                     device const uint *hp, device const uint *vp) {\n"
    "    const uint x0 = net.x0, y0 = net.y0, x1 = net.x1, y1 = net.y1;\n"
    "    const uint nh_l = (P.n_layers + 1u) >> 1u;\n"
    "    const uint nv_l = (P.n_layers > 1u) ? (P.n_layers >> 1u) : 1u;\n"
    "    RoutePath best;\n"
    "    best.layer_h = (y0 % nh_l) * 2u;\n"
    "    best.layer_v = (P.n_layers > 1u) ? (1u + (x0 % nv_l) * 2u) : 0u;\n"
    "    if (x0 == x1 && y0 == y1) {\n"
    "        best.kind = 0u; best.bend_x = x0; best.bend_y = y0;\n"
    "        best.length = 0u; best.via_count = 0u; best.cost_lo = 0u;\n"
    "        return best;\n"
    "    }\n"
    "    const uint xmin = min(x0, x1), xmax = max(x0, x1);\n"
    "    const uint ymin = min(y0, y1), ymax = max(y0, y1);\n"
    "    const uint dx = xmax - xmin, dy = ymax - ymin;\n"
    "    ulong bc = 0xFFFFFFFFFFFFFFFFul;\n"
    "    if (dx == 0u) {\n"
    "        best.kind = 2u; best.bend_x = x0; best.bend_y = y1;\n"
    "        best.length = dy; best.via_count = 0u;\n"
    "        bc = rt_seg_v(vp, P.gy, x0, y0, y1);\n"
    "        for (uint d = 1u; d <= P.detour_r; d++) {\n"
    "            if (x0 >= d) {\n"
    "                const uint bx = x0 - d;\n"
    "                const ulong c = rt_seg_h(hp, P.gx, y0, x0, bx) + rt_seg_v(vp, P.gy, bx, y0, y1) +\n"
    "                                rt_seg_h(hp, P.gx, y1, bx, x1) + 2ul * ulong(P.via_cost);\n"
    "                if (c < bc) { bc = c; best.kind = 5u; best.bend_x = bx; best.bend_y = y0; best.length = dy + 2u * d; best.via_count = 2u; }\n"
    "            }\n"
    "            if (x0 + d < P.gx) {\n"
    "                const uint bx = x0 + d;\n"
    "                const ulong c = rt_seg_h(hp, P.gx, y0, x0, bx) + rt_seg_v(vp, P.gy, bx, y0, y1) +\n"
    "                                rt_seg_h(hp, P.gx, y1, bx, x1) + 2ul * ulong(P.via_cost);\n"
    "                if (c < bc) { bc = c; best.kind = 5u; best.bend_x = bx; best.bend_y = y0; best.length = dy + 2u * d; best.via_count = 2u; }\n"
    "            }\n"
    "        }\n"
    "        best.cost_lo = (bc > 0xFFFFFFFFul) ? 0xFFFFFFFFu : uint(bc);\n"
    "        return best;\n"
    "    }\n"
    "    if (dy == 0u) {\n"
    "        best.kind = 1u; best.bend_x = x1; best.bend_y = y0;\n"
    "        best.length = dx; best.via_count = 0u;\n"
    "        bc = rt_seg_h(hp, P.gx, y0, x0, x1);\n"
    "        for (uint d = 1u; d <= P.detour_r; d++) {\n"
    "            if (y0 >= d) {\n"
    "                const uint by = y0 - d;\n"
    "                const ulong c = rt_seg_v(vp, P.gy, x0, y0, by) + rt_seg_h(hp, P.gx, by, x0, x1) +\n"
    "                                rt_seg_v(vp, P.gy, x1, by, y1) + 2ul * ulong(P.via_cost);\n"
    "                if (c < bc) { bc = c; best.kind = 6u; best.bend_x = x0; best.bend_y = by; best.length = dx + 2u * d; best.via_count = 2u; }\n"
    "            }\n"
    "            if (y0 + d < P.gy) {\n"
    "                const uint by = y0 + d;\n"
    "                const ulong c = rt_seg_v(vp, P.gy, x0, y0, by) + rt_seg_h(hp, P.gx, by, x0, x1) +\n"
    "                                rt_seg_v(vp, P.gy, x1, by, y1) + 2ul * ulong(P.via_cost);\n"
    "                if (c < bc) { bc = c; best.kind = 6u; best.bend_x = x0; best.bend_y = by; best.length = dx + 2u * d; best.via_count = 2u; }\n"
    "            }\n"
    "        }\n"
    "        best.cost_lo = (bc > 0xFFFFFFFFul) ? 0xFFFFFFFFu : uint(bc);\n"
    "        return best;\n"
    "    }\n"
    "    // 1. L_HV\n"
    "    bc = rt_seg_h(hp, P.gx, y0, x0, x1) + rt_seg_v(vp, P.gy, x1, y0, y1) + ulong(P.via_cost);\n"
    "    best.kind = 1u; best.bend_x = x1; best.bend_y = y0; best.length = dx + dy; best.via_count = 1u;\n"
    "    // 2. L_VH\n"
    "    {\n"
    "        const ulong c = rt_seg_v(vp, P.gy, x0, y0, y1) + rt_seg_h(hp, P.gx, y1, x0, x1) + ulong(P.via_cost);\n"
    "        if (c < bc) { bc = c; best.kind = 2u; best.bend_x = x0; best.bend_y = y1; }\n"
    "    }\n"
    "    // 3. Z_HVH\n"
    "    if (dx >= 2u && P.max_z > 0u) {\n"
    "        const uint ni = dx - 1u, ns = min(ni, P.max_z);\n"
    "        for (uint s = 0u; s < ns; s++) {\n"
    "            const uint bx = xmin + 1u + uint((ulong(s) * ulong(ni)) / ulong(ns));\n"
    "            const ulong c = rt_seg_h(hp, P.gx, y0, x0, bx) + rt_seg_v(vp, P.gy, bx, y0, y1) +\n"
    "                            rt_seg_h(hp, P.gx, y1, bx, x1) + 2ul * ulong(P.via_cost);\n"
    "            if (c < bc) { bc = c; best.kind = 3u; best.bend_x = bx; best.bend_y = y0; best.length = dx + dy; best.via_count = 2u; }\n"
    "        }\n"
    "    }\n"
    "    // 4. Z_VHV\n"
    "    if (dy >= 2u && P.max_z > 0u) {\n"
    "        const uint ni = dy - 1u, ns = min(ni, P.max_z);\n"
    "        for (uint s = 0u; s < ns; s++) {\n"
    "            const uint by = ymin + 1u + uint((ulong(s) * ulong(ni)) / ulong(ns));\n"
    "            const ulong c = rt_seg_v(vp, P.gy, x0, y0, by) + rt_seg_h(hp, P.gx, by, x0, x1) +\n"
    "                            rt_seg_v(vp, P.gy, x1, by, y1) + 2ul * ulong(P.via_cost);\n"
    "            if (c < bc) { bc = c; best.kind = 4u; best.bend_x = x0; best.bend_y = by; best.length = dx + dy; best.via_count = 2u; }\n"
    "        }\n"
    "    }\n"
    "    // 5. C_HVH\n"
    "    for (uint d = 1u; d <= P.detour_r; d++) {\n"
    "        if (xmin >= d) {\n"
    "            const uint bx = xmin - d;\n"
    "            const ulong c = rt_seg_h(hp, P.gx, y0, x0, bx) + rt_seg_v(vp, P.gy, bx, y0, y1) +\n"
    "                            rt_seg_h(hp, P.gx, y1, bx, x1) + 2ul * ulong(P.via_cost);\n"
    "            if (c < bc) { bc = c; best.kind = 5u; best.bend_x = bx; best.bend_y = y0; best.length = dx + dy + 2u * d; best.via_count = 2u; }\n"
    "        }\n"
    "        if (xmax + d < P.gx) {\n"
    "            const uint bx = xmax + d;\n"
    "            const ulong c = rt_seg_h(hp, P.gx, y0, x0, bx) + rt_seg_v(vp, P.gy, bx, y0, y1) +\n"
    "                            rt_seg_h(hp, P.gx, y1, bx, x1) + 2ul * ulong(P.via_cost);\n"
    "            if (c < bc) { bc = c; best.kind = 5u; best.bend_x = bx; best.bend_y = y0; best.length = dx + dy + 2u * d; best.via_count = 2u; }\n"
    "        }\n"
    "    }\n"
    "    // 6. C_VHV\n"
    "    for (uint d = 1u; d <= P.detour_r; d++) {\n"
    "        if (ymin >= d) {\n"
    "            const uint by = ymin - d;\n"
    "            const ulong c = rt_seg_v(vp, P.gy, x0, y0, by) + rt_seg_h(hp, P.gx, by, x0, x1) +\n"
    "                            rt_seg_v(vp, P.gy, x1, by, y1) + 2ul * ulong(P.via_cost);\n"
    "            if (c < bc) { bc = c; best.kind = 6u; best.bend_x = x0; best.bend_y = by; best.length = dx + dy + 2u * d; best.via_count = 2u; }\n"
    "        }\n"
    "        if (ymax + d < P.gy) {\n"
    "            const uint by = ymax + d;\n"
    "            const ulong c = rt_seg_v(vp, P.gy, x0, y0, by) + rt_seg_h(hp, P.gx, by, x0, x1) +\n"
    "                            rt_seg_v(vp, P.gy, x1, by, y1) + 2ul * ulong(P.via_cost);\n"
    "            if (c < bc) { bc = c; best.kind = 6u; best.bend_x = x0; best.bend_y = by; best.length = dx + dy + 2u * d; best.via_count = 2u; }\n"
    "        }\n"
    "    }\n"
    "    best.cost_lo = (bc > 0xFFFFFFFFul) ? 0xFFFFFFFFu : uint(bc);\n"
    "    return best;\n"
    "}\n"
    "\n"
    "static inline void rt_apply(RouteNet net, RoutePath p, uint gx, uint delta,\n"
    "                            device atomic_uint *hu, device atomic_uint *vu) {\n"
    "    if (p.kind == 0u) return;\n"
    "    const uint x0 = net.x0, y0 = net.y0, x1 = net.x1, y1 = net.y1, hs = gx - 1u;\n"
    "    uint hx[2][3], vx[2][3];\n"
    "    int nh = 0, nv = 0;\n"
    "    if (p.kind == 1u) {\n"
    "        if (x0 != x1) { hx[nh][0] = y0; hx[nh][1] = min(x0, x1); hx[nh][2] = max(x0, x1); nh++; }\n"
    "        if (y0 != y1) { vx[nv][0] = x1; vx[nv][1] = min(y0, y1); vx[nv][2] = max(y0, y1); nv++; }\n"
    "    } else if (p.kind == 2u) {\n"
    "        if (y0 != y1) { vx[nv][0] = x0; vx[nv][1] = min(y0, y1); vx[nv][2] = max(y0, y1); nv++; }\n"
    "        if (x0 != x1) { hx[nh][0] = y1; hx[nh][1] = min(x0, x1); hx[nh][2] = max(x0, x1); nh++; }\n"
    "    } else if (p.kind == 3u || p.kind == 5u) {\n"
    "        const uint bx = p.bend_x;\n"
    "        if (x0 != bx) { hx[nh][0] = y0; hx[nh][1] = min(x0, bx); hx[nh][2] = max(x0, bx); nh++; }\n"
    "        if (y0 != y1) { vx[nv][0] = bx; vx[nv][1] = min(y0, y1); vx[nv][2] = max(y0, y1); nv++; }\n"
    "        if (bx != x1) { hx[nh][0] = y1; hx[nh][1] = min(bx, x1); hx[nh][2] = max(bx, x1); nh++; }\n"
    "    } else {\n"
    "        const uint by = p.bend_y;\n"
    "        if (y0 != by) { vx[nv][0] = x0; vx[nv][1] = min(y0, by); vx[nv][2] = max(y0, by); nv++; }\n"
    "        if (x0 != x1) { hx[nh][0] = by; hx[nh][1] = min(x0, x1); hx[nh][2] = max(x0, x1); nh++; }\n"
    "        if (by != y1) { vx[nv][0] = x1; vx[nv][1] = min(by, y1); vx[nv][2] = max(by, y1); nv++; }\n"
    "    }\n"
    "    for (int s = 0; s < nh; s++) {\n"
    "        const ulong base = ulong(hx[s][0]) * ulong(hs);\n"
    "        for (uint x = hx[s][1]; x < hx[s][2]; x++) atomic_fetch_add_explicit(&hu[base + x], delta, memory_order_relaxed);\n"
    "    }\n"
    "    for (int s = 0; s < nv; s++) {\n"
    "        const uint x = vx[s][0];\n"
    "        for (uint y = vx[s][1]; y < vx[s][2]; y++) atomic_fetch_add_explicit(&vu[ulong(y) * ulong(gx) + x], delta, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline bool rt_has_ovf(RouteNet net, RoutePath p, uint gx,\n"
    "                              device const uint *hu, device const uint *hc,\n"
    "                              device const uint *vu, device const uint *vc) {\n"
    "    if (p.kind == 0u) return false;\n"
    "    const uint x0 = net.x0, y0 = net.y0, x1 = net.x1, y1 = net.y1, hs = gx - 1u;\n"
    "    uint hx[2][3], vx[2][3];\n"
    "    int nh = 0, nv = 0;\n"
    "    if (p.kind == 1u) {\n"
    "        if (x0 != x1) { hx[nh][0] = y0; hx[nh][1] = min(x0, x1); hx[nh][2] = max(x0, x1); nh++; }\n"
    "        if (y0 != y1) { vx[nv][0] = x1; vx[nv][1] = min(y0, y1); vx[nv][2] = max(y0, y1); nv++; }\n"
    "    } else if (p.kind == 2u) {\n"
    "        if (y0 != y1) { vx[nv][0] = x0; vx[nv][1] = min(y0, y1); vx[nv][2] = max(y0, y1); nv++; }\n"
    "        if (x0 != x1) { hx[nh][0] = y1; hx[nh][1] = min(x0, x1); hx[nh][2] = max(x0, x1); nh++; }\n"
    "    } else if (p.kind == 3u || p.kind == 5u) {\n"
    "        const uint bx = p.bend_x;\n"
    "        if (x0 != bx) { hx[nh][0] = y0; hx[nh][1] = min(x0, bx); hx[nh][2] = max(x0, bx); nh++; }\n"
    "        if (y0 != y1) { vx[nv][0] = bx; vx[nv][1] = min(y0, y1); vx[nv][2] = max(y0, y1); nv++; }\n"
    "        if (bx != x1) { hx[nh][0] = y1; hx[nh][1] = min(bx, x1); hx[nh][2] = max(bx, x1); nh++; }\n"
    "    } else {\n"
    "        const uint by = p.bend_y;\n"
    "        if (y0 != by) { vx[nv][0] = x0; vx[nv][1] = min(y0, by); vx[nv][2] = max(y0, by); nv++; }\n"
    "        if (x0 != x1) { hx[nh][0] = by; hx[nh][1] = min(x0, x1); hx[nh][2] = max(x0, x1); nh++; }\n"
    "        if (by != y1) { vx[nv][0] = x1; vx[nv][1] = min(by, y1); vx[nv][2] = max(by, y1); nv++; }\n"
    "    }\n"
    "    for (int s = 0; s < nh; s++) {\n"
    "        const ulong base = ulong(hx[s][0]) * ulong(hs);\n"
    "        for (uint x = hx[s][1]; x < hx[s][2]; x++) if (hu[base + x] > hc[base + x]) return true;\n"
    "    }\n"
    "    for (int s = 0; s < nv; s++) {\n"
    "        const uint x = vx[s][0];\n"
    "        for (uint y = vx[s][1]; y < vx[s][2]; y++) { const ulong i = ulong(y) * ulong(gx) + x; if (vu[i] > vc[i]) return true; }\n"
    "    }\n"
    "    return false;\n"
    "}\n"
    "\n"
    "kernel void eda_val_route(device const RouteNet *nets [[buffer(0)]],\n"
    "                          device atomic_uint *st_buf [[buffer(1)]],\n"
    "                          constant RouteP &P [[buffer(2)]],\n"
    "                          uint i [[thread_position_in_grid]]) {\n"
    "    if (i < P.n_nets) {\n"
    "        const RouteNet n = nets[i];\n"
    "        if (n.x0 >= P.gx || n.x1 >= P.gx || n.y0 >= P.gy || n.y1 >= P.gy) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], EDA_ST_RANGE, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void eda_route_prefix_h(device const uint *hu [[buffer(0)]],\n"
    "                               device const uint *hc [[buffer(1)]],\n"
    "                               device const uint *hh [[buffer(2)]],\n"
    "                               device uint *hp [[buffer(3)]],\n"
    "                               device const uint *ovf_flag [[buffer(4)]],\n"
    "                               device const uint *st_buf [[buffer(5)]],\n"
    "                               constant RouteP &P [[buffer(6)]],\n"
    "                               uint y [[threadgroup_position_in_grid]],\n"
    "                               uint tid [[thread_index_in_threadgroup]],\n"
    "                               uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                               uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    if (st_buf[0] != 0u || y >= P.gy || (P.check_ovf != 0u && ovf_flag[0] == 0u)) return;\n"
    "    const uint len = P.gx - 1u;\n"
    "    threadgroup uint sm[2048];\n"
    "    const ulong ebase = ulong(y) * ulong(len);\n"
    "    for (uint x = tid; x < len; x += EDA_TG) {\n"
    "        sm[x] = rt_edge_cost(hu[ebase + x], hc[ebase + x], hh[ebase + x], P.pen, P.use_soft);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint lo = uint((ulong(len) * tid) / EDA_TG);\n"
    "    const uint hi = uint((ulong(len) * (tid + 1u)) / EDA_TG);\n"
    "    uint loc = 0u;\n"
    "    for (uint x = lo; x < hi; x++) { const uint v = sm[x]; sm[x] = loc; loc += v; }\n"
    "    const uint s_ex = simd_prefix_exclusive_sum(loc);\n"
    "    threadgroup uint tg_sg[8];\n"
    "    if (sgl == 31u) tg_sg[sg] = s_ex + loc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint a = 0u;\n"
    "        for (uint k = 0u; k < 8u; k++) { const uint d = tg_sg[k]; tg_sg[k] = a; a += d; }\n"
    "        hp[ulong(y) * ulong(P.gx) + len] = a;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint add = tg_sg[sg] + s_ex;\n"
    "    const ulong pbase = ulong(y) * ulong(P.gx);\n"
    "    for (uint x = lo; x < hi; x++) hp[pbase + x] = sm[x] + add;\n"
    "}\n"
    "\n"
    "kernel void eda_route_prefix_v(device const uint *vu [[buffer(0)]],\n"
    "                               device const uint *vc [[buffer(1)]],\n"
    "                               device const uint *vh [[buffer(2)]],\n"
    "                               device uint *vp [[buffer(3)]],\n"
    "                               device const uint *ovf_flag [[buffer(4)]],\n"
    "                               device const uint *st_buf [[buffer(5)]],\n"
    "                               constant RouteP &P [[buffer(6)]],\n"
    "                               uint x [[threadgroup_position_in_grid]],\n"
    "                               uint tid [[thread_index_in_threadgroup]],\n"
    "                               uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                               uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    if (st_buf[0] != 0u || x >= P.gx || (P.check_ovf != 0u && ovf_flag[0] == 0u)) return;\n"
    "    const uint len = P.gy - 1u;\n"
    "    threadgroup uint sm[2048];\n"
    "    for (uint y = tid; y < len; y += EDA_TG) {\n"
    "        const ulong e = ulong(y) * ulong(P.gx) + x;\n"
    "        sm[y] = rt_edge_cost(vu[e], vc[e], vh[e], P.pen, P.use_soft);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint lo = uint((ulong(len) * tid) / EDA_TG);\n"
    "    const uint hi = uint((ulong(len) * (tid + 1u)) / EDA_TG);\n"
    "    uint loc = 0u;\n"
    "    for (uint y = lo; y < hi; y++) { const uint v = sm[y]; sm[y] = loc; loc += v; }\n"
    "    const uint s_ex = simd_prefix_exclusive_sum(loc);\n"
    "    threadgroup uint tg_sg[8];\n"
    "    if (sgl == 31u) tg_sg[sg] = s_ex + loc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint a = 0u;\n"
    "        for (uint k = 0u; k < 8u; k++) { const uint d = tg_sg[k]; tg_sg[k] = a; a += d; }\n"
    "        vp[ulong(x) * ulong(P.gy) + len] = a;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint add = tg_sg[sg] + s_ex;\n"
    "    const ulong pbase = ulong(x) * ulong(P.gy);\n"
    "    for (uint y = lo; y < hi; y++) vp[pbase + y] = sm[y] + add;\n"
    "}\n"
    "\n"
    "kernel void eda_route_init(device const RouteNet *nets [[buffer(0)]],\n"
    "                           device const uint *hp [[buffer(1)]],\n"
    "                           device const uint *vp [[buffer(2)]],\n"
    "                           device RoutePath *paths [[buffer(3)]],\n"
    "                           device atomic_uint *hu [[buffer(4)]],\n"
    "                           device atomic_uint *vu [[buffer(5)]],\n"
    "                           device const uint *st_buf [[buffer(6)]],\n"
    "                           constant RouteP &P [[buffer(7)]],\n"
    "                           uint i [[thread_position_in_grid]]) {\n"
    "    if (st_buf[0] != 0u || i >= P.n_nets) return;\n"
    "    const RouteNet net = nets[i];\n"
    "    const RoutePath p = rt_best_path(net, P, hp, vp);\n"
    "    paths[i] = p;\n"
    "    rt_apply(net, p, P.gx, 1u, hu, vu);\n"
    "}\n"
    "\n"
    "kernel void eda_route_update_hist(device const uint *hu [[buffer(0)]],\n"
    "                                  device const uint *hc [[buffer(1)]],\n"
    "                                  device uint *hh [[buffer(2)]],\n"
    "                                  device const uint *vu [[buffer(3)]],\n"
    "                                  device const uint *vc [[buffer(4)]],\n"
    "                                  device uint *vh [[buffer(5)]],\n"
    "                                  device atomic_uint *ovf_flag [[buffer(6)]],\n"
    "                                  device const uint *st_buf [[buffer(7)]],\n"
    "                                  constant RouteP &P [[buffer(8)]],\n"
    "                                  uint gid [[thread_position_in_grid]]) {\n"
    "    if (st_buf[0] != 0u) return;\n"
    "    const uint nh = P.gy * (P.gx - 1u);\n"
    "    const uint nv = (P.gy - 1u) * P.gx;\n"
    "    if (gid < nh && hu[gid] > hc[gid]) {\n"
    "        const uint ov = hu[gid] - hc[gid];\n"
    "        const ulong nv_h = ulong(hh[gid]) + ulong(P.hstep) * ulong(ov);\n"
    "        hh[gid] = (nv_h > ulong(EDA_ROUTE_MAX_EDGE_COST)) ? EDA_ROUTE_MAX_EDGE_COST : uint(nv_h);\n"
    "        atomic_store_explicit(&ovf_flag[0], 1u, memory_order_relaxed);\n"
    "    }\n"
    "    if (gid < nv && vu[gid] > vc[gid]) {\n"
    "        const uint ov = vu[gid] - vc[gid];\n"
    "        const ulong nv_v = ulong(vh[gid]) + ulong(P.hstep) * ulong(ov);\n"
    "        vh[gid] = (nv_v > ulong(EDA_ROUTE_MAX_EDGE_COST)) ? EDA_ROUTE_MAX_EDGE_COST : uint(nv_v);\n"
    "        atomic_store_explicit(&ovf_flag[0], 1u, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void eda_route_mark_ripup(device const RouteNet *nets [[buffer(0)]],\n"
    "                                 device const RoutePath *paths [[buffer(1)]],\n"
    "                                 device const uint *hu_ro [[buffer(2)]],\n"
    "                                 device const uint *hc [[buffer(3)]],\n"
    "                                 device const uint *vu_ro [[buffer(4)]],\n"
    "                                 device const uint *vc [[buffer(5)]],\n"
    "                                 device uchar *marked [[buffer(6)]],\n"
    "                                 device const uint *ovf_flag [[buffer(7)]],\n"
    "                                 device const uint *st_buf [[buffer(8)]],\n"
    "                                 constant RouteP &P [[buffer(9)]],\n"
    "                                 uint i [[thread_position_in_grid]]) {\n"
    "    if (st_buf[0] != 0u || i >= P.n_nets || ovf_flag[0] == 0u) return;\n"
    "    if ((i & (EDA_ROUTE_PHASES - 1u)) != P.phase) { marked[i] = 0; return; }\n"
    "    marked[i] = rt_has_ovf(nets[i], paths[i], P.gx, hu_ro, hc, vu_ro, vc) ? 1 : 0;\n"
    "}\n"
    "\n"
    "kernel void eda_route_do_ripup(device const RouteNet *nets [[buffer(0)]],\n"
    "                               device const RoutePath *paths [[buffer(1)]],\n"
    "                               device const uchar *marked [[buffer(2)]],\n"
    "                               device atomic_uint *hu [[buffer(3)]],\n"
    "                               device atomic_uint *vu [[buffer(4)]],\n"
    "                               device const uint *ovf_flag [[buffer(5)]],\n"
    "                               device const uint *st_buf [[buffer(6)]],\n"
    "                               constant RouteP &P [[buffer(7)]],\n"
    "                               uint i [[thread_position_in_grid]]) {\n"
    "    if (st_buf[0] != 0u || i >= P.n_nets || ovf_flag[0] == 0u || marked[i] == 0) return;\n"
    "    rt_apply(nets[i], paths[i], P.gx, 0xFFFFFFFFu, hu, vu);\n"
    "}\n"
    "\n"
    "kernel void eda_route_reroute(device const RouteNet *nets [[buffer(0)]],\n"
    "                              device const uchar *marked [[buffer(1)]],\n"
    "                              device const uint *hp [[buffer(2)]],\n"
    "                              device const uint *vp [[buffer(3)]],\n"
    "                              device RoutePath *paths [[buffer(4)]],\n"
    "                              device atomic_uint *hu [[buffer(5)]],\n"
    "                              device atomic_uint *vu [[buffer(6)]],\n"
    "                              device const uint *ovf_flag [[buffer(7)]],\n"
    "                              device const uint *st_buf [[buffer(8)]],\n"
    "                              constant RouteP &P [[buffer(9)]],\n"
    "                              uint i [[thread_position_in_grid]]) {\n"
    "    if (st_buf[0] != 0u || i >= P.n_nets || ovf_flag[0] == 0u || marked[i] == 0) return;\n"
    "    const RouteNet net = nets[i];\n"
    "    const RoutePath p = rt_best_path(net, P, hp, vp);\n"
    "    paths[i] = p;\n"
    "    rt_apply(net, p, P.gx, 1u, hu, vu);\n"
    "}\n"
    "\n"
    "kernel void eda_route_totals(device const uint *hu [[buffer(0)]],\n"
    "                             device const uint *hc [[buffer(1)]],\n"
    "                             device const uint *vu [[buffer(2)]],\n"
    "                             device const uint *vc [[buffer(3)]],\n"
    "                             device uint *totals_out [[buffer(4)]],\n"
    "                             device atomic_uint *st_buf [[buffer(5)]],\n"
    "                             constant RouteP &P [[buffer(6)]],\n"
    "                             uint tid [[thread_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "    const uint nh = P.gy * (P.gx - 1u), nv = (P.gy - 1u) * P.gx;\n"
    "    ulong wl = 0ul, ov = 0ul;\n"
    "    for (uint e = tid; e < nh; e += EDA_TG) {\n"
    "        const uint u = hu[e], c = hc[e];\n"
    "        wl += ulong(u); if (u > c) ov += ulong(u - c);\n"
    "    }\n"
    "    for (uint e = tid; e < nv; e += EDA_TG) {\n"
    "        const uint u = vu[e], c = vc[e];\n"
    "        wl += ulong(u); if (u > c) ov += ulong(u - c);\n"
    "    }\n"
    "    threadgroup ulong tg_wl[EDA_TG], tg_ov[EDA_TG];\n"
    "    tg_wl[tid] = wl; tg_ov[tid] = ov;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        ulong twl = 0ul, tov = 0ul;\n"
    "        for (uint k = 0u; k < EDA_TG; k++) { twl += tg_wl[k]; tov += tg_ov[k]; }\n"
    "        const uint wlo = uint(twl & 0xFFFFFFFFul), whi = uint(twl >> 32);\n"
    "        const uint olo = uint(tov & 0xFFFFFFFFul), ohi = uint(tov >> 32);\n"
    "        totals_out[0] = wlo; totals_out[1] = whi; totals_out[2] = olo; totals_out[3] = ohi;\n"
    "        atomic_store_explicit(&st_buf[4], wlo, memory_order_relaxed);\n"
    "        atomic_store_explicit(&st_buf[5], whi, memory_order_relaxed);\n"
    "        atomic_store_explicit(&st_buf[6], olo, memory_order_relaxed);\n"
    "        atomic_store_explicit(&st_buf[7], ohi, memory_order_relaxed);\n"
    "    }\n"
    "}\n";
}

// ---------------------------------------------------------------------------
// Pipeline Cache & Precomputed Twiddle Tables (ARC-safe destructor)
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_FILL_U32,
    K_SUMMARY,
    K_VAL_HPWL,
    K_WL_SMALL,
    K_WL_LARGE_PREP,
    K_WL_LARGE,
    K_WL_REDUCE,
    K_VAL_DENSITY,
    K_DENS_INIT_RHO,
    K_DENS_DEPOSIT,
    K_DCT_ROWS,
    K_DCT_COLS_SOLVE,
    K_IDCT_COLS,
    K_IDST_COLS,
    K_IDCT_ROWS,
    K_IDST_ROWS,
    K_DENS_METRICS_BLK,
    K_DENS_METRICS_TOP,
    K_DENS_GATHER,
    K_PLACE_INIT,
    K_PLACE_COMB,
    K_PLACE_PARAMS,
    K_PLACE_UPDATE,
    K_PLACE_METRICS,
    K_VAL_LEG,
    K_LEG_PAVA,
    K_LEG_SITE,
    K_LEG_REDUCE,
    K_VAL_STA_DATA,
    K_VAL_STA_DAG,
    K_STA_PREP_IND,
    K_STA_FWD,
    K_STA_BWD,
    K_STA_METRICS,
    K_STA_MIRROR,
    K_VAL_ROUTE,
    K_ROUTE_PREF_H,
    K_ROUTE_PREF_V,
    K_ROUTE_INIT,
    K_ROUTE_HIST,
    K_ROUTE_MARK,
    K_ROUTE_RIPUP,
    K_ROUTE_REROUTE,
    K_ROUTE_TOTALS,
    K_COUNT
};

static const char *const k_eda_names[K_COUNT] = {
    "eda_zero_u32",       "eda_fill_u32",          "eda_summary",
    "eda_val_hpwl",       "eda_wl_net_small",      "eda_wl_large_prep",
    "eda_wl_net_large",   "eda_wl_reduce_totals",  "eda_val_density",
    "eda_dens_init_rho",  "eda_dens_deposit",      "eda_dct_rows",
    "eda_dct_cols_solve", "eda_idct_cols",        "eda_idst_cols",
    "eda_idct_rows",      "eda_idst_rows",        "eda_dens_metrics_blk",
    "eda_dens_metrics_top","eda_dens_gather_force","eda_place_init",
    "eda_place_comb_norms","eda_place_step_params","eda_place_update_pos",
    "eda_place_write_metrics","eda_val_legalize",  "eda_legalize_row_pava",
    "eda_legalize_row_site","eda_legalize_reduce", "eda_val_sta_data",
    "eda_val_sta_dag",    "eda_sta_prep_ind",      "eda_sta_fwd_level",     "eda_sta_bwd_level",
    "eda_sta_corner_metrics","eda_sta_mirror_global","eda_val_route",
    "eda_route_prefix_h", "eda_route_prefix_v",    "eda_route_init",
    "eda_route_update_hist","eda_route_mark_ripup","eda_route_do_ripup",
    "eda_route_reroute",  "eda_route_totals"};

static const int k_eda_need_simd32[K_COUNT] = {
    0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0,
    0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0};

typedef struct eda_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
    id<MTLBuffer> tw_buf;
    id<MTLBuffer> bitrev_buf;
} eda_gpu_cache;

static pthread_mutex_t g_eda_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static eda_gpu_cache *g_eda_caches[8];
static size_t g_eda_cache_count = 0u;

static void free_eda_cache(eda_gpu_cache *c)
{
    if (c == NULL) return;
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
    c->tw_buf = nil;
    c->bitrev_buf = nil;
    c->lib = nil;
    c->dev = nil;
    free(c);
}

static __attribute__((destructor)) void gpu_eda_cache_cleanup(void)
{
    pthread_mutex_lock(&g_eda_cache_lock);
    for (size_t i = 0u; i < g_eda_cache_count; i++) {
        free_eda_cache(g_eda_caches[i]);
        g_eda_caches[i] = NULL;
    }
    g_eda_cache_count = 0u;
    pthread_mutex_unlock(&g_eda_cache_lock);
}

static eda_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                         size_t msz)
{
    pthread_mutex_lock(&g_eda_cache_lock);
    for (size_t i = 0u; i < g_eda_cache_count; i++) {
        if (g_eda_caches[i] != NULL && g_eda_caches[i]->dev == dev) {
            eda_gpu_cache *hit = g_eda_caches[i];
            pthread_mutex_unlock(&g_eda_cache_lock);
            return hit;
        }
    }
    if (g_eda_cache_count >= 8u) {
        set_msg(msg, msz, "too many Metal devices for eda shader cache");
        pthread_mutex_unlock(&g_eda_cache_lock);
        return NULL;
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSString *src = [NSString stringWithFormat:@"%@%@%@", eda_msl_part1(),
                                               eda_msl_part2(),
                                               eda_msl_part3()];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        pthread_mutex_unlock(&g_eda_cache_lock);
        return NULL;
    }
    eda_gpu_cache *c = (eda_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msz, "out of memory for eda shader cache");
        pthread_mutex_unlock(&g_eda_cache_lock);
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;
    for (int i = 0; i < K_COUNT; i++) {
        id<MTLFunction> fn = [lib newFunctionWithName:@(k_eda_names[i])];
        id<MTLComputePipelineState> pso = nil;
        if (fn != nil) {
            pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        }
        if (pso == nil) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "pipeline %s unavailable (fn=%d): %s",
                         k_eda_names[i], fn != nil ? 1 : 0,
                         err ? err.localizedDescription.UTF8String : "none");
            }
            free_eda_cache(c);
            pthread_mutex_unlock(&g_eda_cache_lock);
            return NULL;
        }
        if (k_eda_need_simd32[i] && pso.threadExecutionWidth != 32u) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "pipeline %s requires 32-wide simdgroups",
                         k_eda_names[i]);
            }
            free_eda_cache(c);
            pthread_mutex_unlock(&g_eda_cache_lock);
            return NULL;
        }
        if (pso.maxTotalThreadsPerThreadgroup < EDA_TG) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "pipeline %s max TG < 256", k_eda_names[i]);
            }
            free_eda_cache(c);
            pthread_mutex_unlock(&g_eda_cache_lock);
            return NULL;
        }
        c->pso[i] = pso;
    }

    // Build shared twiddle & bitrev tables for N = 8..2048 (4088 entries).
    const uint32_t total_tw = 4088u;
    float *tw_host = (float *)malloc((size_t)total_tw * 4u * sizeof(float));
    uint32_t *br_host = (uint32_t *)malloc((size_t)total_tw * sizeof(uint32_t));
    if (tw_host == NULL || br_host == NULL) {
        free(tw_host);
        free(br_host);
        set_msg(msg, msz, "out of memory for FFT twiddle tables");
        free_eda_cache(c);
        pthread_mutex_unlock(&g_eda_cache_lock);
        return NULL;
    }
    for (uint32_t l2 = 3u; l2 <= 11u; l2++) {
        const uint32_t n = 1u << l2;
        const uint32_t off = n - 8u;
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t r = 0u, x = i;
            for (uint32_t b = 0u; b < l2; b++) {
                r = (r << 1u) | (x & 1u);
                x >>= 1u;
            }
            br_host[off + i] = r;
            const double af = -EDA_TWO_PI_D * (double)i / (double)n;
            const double ad = EDA_PI_D * (double)i / (2.0 * (double)n);
            float *dst = tw_host + (size_t)(off + i) * 4u;
            dst[0] = (float)cos(af);
            dst[1] = (float)sin(af);
            dst[2] = (float)cos(ad);
            dst[3] = (float)sin(ad);
        }
    }
    c->tw_buf = [dev newBufferWithBytes:tw_host
                                 length:(NSUInteger)((size_t)total_tw * 16u)
                                options:MTLResourceStorageModeShared];
    c->bitrev_buf = [dev newBufferWithBytes:br_host
                                     length:(NSUInteger)((size_t)total_tw * 4u)
                                    options:MTLResourceStorageModeShared];
    free(tw_host);
    free(br_host);
    if (c->tw_buf == nil || c->bitrev_buf == nil) {
        set_msg(msg, msz, "failed to allocate Metal twiddle buffers");
        free_eda_cache(c);
        pthread_mutex_unlock(&g_eda_cache_lock);
        return NULL;
    }
    g_eda_caches[g_eda_cache_count++] = c;
    pthread_mutex_unlock(&g_eda_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Per-slot MTLSharedEvent Scratch Pool (Zero addCompletedHandler)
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
    SC_P_12,
    SC_P_13,
    SC_P_14,
    SC_P_15,
    SC_P_16,
    SC_P_17,
    SC_P_CNT
};

enum {
    SC_S_STATUS = 0,
    SC_S_SUMMARY,
    SC_S_AUX,
    SC_S_DUMMY,
    SC_S_CNT
};

@interface BmEdaScratch : NSObject {
@public
    id<MTLBuffer> _priv[SC_P_CNT];
    id<MTLBuffer> _sh[SC_S_CNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmEdaScratch
@end

static inline int scratch_add(uint64_t *tot, uint64_t bytes)
{
    if (bytes < 64ull) bytes = 64ull;
    if (bytes > (uint64_t)UINT32_MAX || *tot > EDA_MAX_SCRATCH_TOTAL - bytes) {
        return 0;
    }
    *tot += bytes;
    return 1;
}

static id<MTLBuffer> ensure_priv(BmEdaScratch *sc, id<MTLDevice> dev, int idx,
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

static id<MTLBuffer> ensure_sh(BmEdaScratch *sc, id<MTLDevice> dev, int idx,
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

@interface BmEdaScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmEdaScratch *> *_slots;
}
- (BmEdaScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmEdaScratch *)sc;
@end

@implementation BmEdaScratchPool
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
- (BmEdaScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmEdaScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmEdaScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmEdaScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0ull;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmEdaScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 16u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle & Adaptive Warm-Clock EMA HETERO Tracker (CPU & GPU Alone Guards)
// ---------------------------------------------------------------------------

typedef struct eda_hetero_tr {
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
} eda_hetero_tr;

struct bm_gpu_eda {
    bm_eda_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    eda_gpu_cache *cache;
    BmEdaScratch *sync_sc;
    BmEdaScratchPool *enc_pool;
    float *hetero_gx;
    float *hetero_gy;
    uint32_t hetero_g_cap;
    float user_split_frac;
    eda_hetero_tr hetero[EDA_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_eda_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static eda_gpu_cache *lazy_cache_build(bm_gpu_eda *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    eda_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_eda_build_lock);
    if (c->cache == NULL) {
        eda_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    eda_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_eda_build_lock);
    return out;
}

static eda_gpu_cache *lazy_cache_get(const bm_gpu_eda *ctx_in)
{
    return lazy_cache_build((bm_gpu_eda *)ctx_in, NULL, 0u);
}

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

static void hetero_reset_if_key(eda_hetero_tr *tr, uint64_t key)
{
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = EDA_HETERO_INIT_FRAC;
    }
}

static int hetero_want_cal_wait(bm_gpu_eda *ctx, uint32_t op, uint64_t key)
{
    if (ctx->user_split_frac > 0.0f) return 0;
    eda_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    if (tr->calls < EDA_HETERO_CAL_CALLS) return 1;
    if ((tr->cpu_only || tr->gpu_only) && tr->calls >= tr->next_probe_call) {
        return 1;
    }
    if ((tr->calls & (EDA_HETERO_RECAL_CALLS - 1u)) == 0u) return 1;
    return 0;
}

// Returns: 0 = run split, 1 = run CPU-alone, 2 = run GPU-alone
static int hetero_select_path(bm_gpu_eda *ctx, uint32_t op, uint64_t key,
                              double *frac_out)
{
    if (ctx->user_split_frac > 0.0f) {
        *frac_out = (double)ctx->user_split_frac;
        return 0;
    }
    eda_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    // 9-call warm calibration (2 GPU warmups so G16 P-state reaches peak clock
    // before timing): 0..1=GPU warm, 2..3=GPU, 4=CPU warm, 5..6=CPU, 7..8=split.
    if (tr->calls <= 3u) {
        *frac_out = 1.0;
        return 2;
    }
    if (tr->calls <= 6u) {
        *frac_out = 0.0;
        return 1;
    }
    if (tr->cpu_only) {
        if (tr->calls >= tr->next_probe_call) {
            *frac_out = tr->gpu_frac > EDA_HETERO_MIN_FRAC
                            ? tr->gpu_frac
                            : EDA_HETERO_INIT_FRAC;
            return 0;
        }
        *frac_out = 0.0;
        return 1;
    }
    if (tr->gpu_only) {
        if (tr->calls >= tr->next_probe_call) {
            *frac_out = tr->gpu_frac > EDA_HETERO_MIN_FRAC
                            ? tr->gpu_frac
                            : EDA_HETERO_INIT_FRAC;
            return 0;
        }
        *frac_out = 1.0;
        return 2;
    }
    // Periodic alone-probes at call 32 mod 64, alternating CPU & GPU
    if (tr->calls >= EDA_HETERO_CAL_CALLS) {
        const uint32_t rem = tr->calls & (EDA_HETERO_RECAL_CALLS - 1u);
        if (rem == 32u) {
            if (((tr->calls / EDA_HETERO_RECAL_CALLS) & 1u) == 0u) {
                *frac_out = 0.0;
                return 1;
            }
            *frac_out = 1.0;
            return 2;
        }
    }
    *frac_out = tr->gpu_frac;
    return 0;
}

static void hetero_record_cpu_only(bm_gpu_eda *ctx, uint32_t op, uint64_t key,
                                   double work, uint64_t cpu_ns)
{
    if (ctx->user_split_frac > 0.0f) return;
    eda_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    if (tr->calls == 4u) {
        tr->calls++;
        return; // CPU warmup call; do not poison cpu_alone_ns
    }
    const double t = (double)(cpu_ns > 0ull ? cpu_ns : 1ull);
    if (tr->calls < EDA_HETERO_CAL_CALLS) {
        tr->cpu_alone_ns =
            (tr->cpu_alone_ns <= 0.0 || t < tr->cpu_alone_ns) ? t : tr->cpu_alone_ns;
    } else {
        tr->cpu_alone_ns =
            tr->cpu_alone_ns <= 0.0 ? t : (0.5 * tr->cpu_alone_ns + 0.5 * t);
    }
    tr->cpu_rate = work / tr->cpu_alone_ns;
    if (tr->calls == 6u && tr->gpu_alone_ns > 0.0) {
        double nf = tr->cpu_alone_ns / (tr->cpu_alone_ns + tr->gpu_alone_ns);
        if (nf < EDA_HETERO_MIN_FRAC) nf = EDA_HETERO_MIN_FRAC;
        if (nf > EDA_HETERO_MAX_FRAC) nf = EDA_HETERO_MAX_FRAC;
        tr->gpu_frac = nf;
    }
    tr->calls++;
}

static void hetero_record_gpu_only(bm_gpu_eda *ctx, uint32_t op, uint64_t key,
                                   double work, uint64_t wall_ns)
{
    if (ctx->user_split_frac > 0.0f) return;
    eda_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    if (tr->calls <= 1u) {
        tr->calls++;
        return; // GPU warmup calls; let G16 P-state ramp before timing
    }
    const double t = (double)(wall_ns > 0ull ? wall_ns : 1ull);
    if (tr->calls < EDA_HETERO_CAL_CALLS) {
        tr->gpu_alone_ns =
            (tr->gpu_alone_ns <= 0.0 || t < tr->gpu_alone_ns) ? t : tr->gpu_alone_ns;
    } else {
        tr->gpu_alone_ns =
            tr->gpu_alone_ns <= 0.0 ? t : (0.5 * tr->gpu_alone_ns + 0.5 * t);
    }
    tr->gpu_rate = work / tr->gpu_alone_ns;
    tr->calls++;
}

static void hetero_record_split(bm_gpu_eda *ctx, uint32_t op, uint64_t key,
                                double work, uint64_t split, uint64_t items,
                                uint64_t gpu_ns, uint64_t cpu_ns,
                                uint64_t wall_ns, int has_gpu_ts)
{
    if (ctx->user_split_frac > 0.0f) return;
    eda_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    if (tr->calls == 0u) {
        // Warmup call 0 primes TLS/Metal caches; do not poison rates.
        tr->calls++;
        return;
    }
    const double f_used = (double)split / (double)items;
    const double w_g = work * f_used;
    const double w_c = work * (1.0 - f_used);
    const double c_t = (double)(cpu_ns > 0ull ? cpu_ns : 1ull);
    const double w_t = (double)(wall_ns > 0ull ? wall_ns : 1ull);
    const double cr_new = w_c / c_t;
    tr->cpu_rate =
        tr->cpu_rate <= 0.0
            ? cr_new
            : ((cr_new > tr->cpu_rate * EDA_HETERO_SNAP_RATIO ||
                tr->cpu_rate > cr_new * EDA_HETERO_SNAP_RATIO)
                   ? cr_new
                   : (1.0 - EDA_HETERO_RATE_WEIGHT) * tr->cpu_rate +
                         EDA_HETERO_RATE_WEIGHT * cr_new);
    tr->split_wall_ns =
        tr->split_wall_ns <= 0.0 ? w_t : (0.5 * tr->split_wall_ns + 0.5 * w_t);

    if (has_gpu_ts && gpu_ns > 0ull) {
        const double gr_new = w_g / (double)gpu_ns;
        tr->gpu_rate =
            tr->gpu_rate <= 0.0
                ? gr_new
                : ((gr_new > tr->gpu_rate * EDA_HETERO_SNAP_RATIO ||
                    tr->gpu_rate > gr_new * EDA_HETERO_SNAP_RATIO)
                       ? gr_new
                       : (1.0 - EDA_HETERO_RATE_WEIGHT) * tr->gpu_rate +
                             EDA_HETERO_RATE_WEIGHT * gr_new);
        if (w_t > c_t + 5e4 && w_t > (double)gpu_ns) {
            double oh = w_t - (double)gpu_ns;
            if (oh > (double)EDA_HETERO_OH_CAP_NS) {
                oh = (double)EDA_HETERO_OH_CAP_NS;
            }
            tr->gpu_oh_ns =
                tr->gpu_oh_ns <= 0.0 ? oh : (0.5 * tr->gpu_oh_ns + 0.5 * oh);
        }
    }

    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        const double num = work / tr->cpu_rate - tr->gpu_oh_ns;
        const double den = work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double nf = den > 0.0 ? num / den : EDA_HETERO_INIT_FRAC;
        if (nf > EDA_HETERO_MAX_FRAC) nf = EDA_HETERO_MAX_FRAC;
        if (nf >= EDA_HETERO_MIN_FRAC &&
            fabs(nf - tr->gpu_frac) > EDA_HETERO_HYSTERESIS) {
            tr->gpu_frac = nf;
        }
        // After call 7 warms & refines the split, enforce alone-guards on
        // call >= 8 (honest full wall time vs warm 2-sample CPU & GPU alone).
        if (tr->calls >= 8u) {
            const int want_cpu =
                (nf < EDA_HETERO_MIN_FRAC) ||
                (tr->cpu_alone_ns > 0.0 &&
                 w_t >= tr->cpu_alone_ns * EDA_HETERO_WALL_CREEP &&
                 (tr->gpu_alone_ns <= 0.0 ||
                  tr->cpu_alone_ns <= tr->gpu_alone_ns));
            const int want_gpu =
                !want_cpu && tr->gpu_alone_ns > 0.0 &&
                w_t >= tr->gpu_alone_ns * EDA_HETERO_WALL_CREEP;
            if (want_cpu) {
                tr->cpu_only = 1;
                tr->gpu_only = 0;
                tr->next_probe_call =
                    tr->calls + (EDA_HETERO_RECAL_CALLS << tr->probe_shift);
                if (tr->probe_shift < EDA_HETERO_PROBE_SHIFT_MAX) {
                    tr->probe_shift++;
                }
            } else if (want_gpu) {
                tr->gpu_only = 1;
                tr->cpu_only = 0;
                tr->next_probe_call =
                    tr->calls + (EDA_HETERO_RECAL_CALLS << tr->probe_shift);
                if (tr->probe_shift < EDA_HETERO_PROBE_SHIFT_MAX) {
                    tr->probe_shift++;
                }
            } else {
                tr->cpu_only = 0;
                tr->gpu_only = 0;
                tr->probe_shift = 0u;
            }
        }
    }
    tr->calls++;
}

bm_status bm_gpu_eda_create(void *device, void *queue, bm_eda_mode mode,
                            bm_gpu_eda **out, char *message,
                            size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_eda_create");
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
        BmEdaScratch *sc = [[BmEdaScratch alloc] init];
        BmEdaScratchPool *pool = [[BmEdaScratchPool alloc] init];
        if (ev == nil || sc == nil || pool == nil) {
            set_msg(message, message_size, "failed to allocate Metal scratch");
            return BM_ERR_METAL;
        }
        sc.doneEvent = [dev newSharedEvent];
        if (sc.doneEvent == nil) {
            set_msg(message, message_size, "failed to allocate scratch event");
            return BM_ERR_METAL;
        }
        bm_gpu_eda *ctx = (bm_gpu_eda *)calloc(1u, sizeof *ctx);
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
    if (mode != BM_EDA_CPU && mode != BM_EDA_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_eda_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_eda_free(bm_gpu_eda *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        free(ctx->hetero_gx);
        free(ctx->hetero_gy);
        ctx->enc_pool = nil;
        ctx->sync_sc = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_eda_set_split(bm_gpu_eda *ctx, float gpu_frac)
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

static bm_status wait_event_spin(bm_gpu_eda *ctx, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + EDA_SPIN_TIMEOUT_NS;
    while (ctx->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_eda *ctx, id<MTLCommandBuffer> cb,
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

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc, eda_gpu_cache *c,
                         id<MTLBuffer> buf, size_t off, uint32_t n)
{
    if (n == 0u) return;
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&n length:sizeof n atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(n, EDA_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];
}

static void enc_fill_u32(id<MTLComputeCommandEncoder> enc, eda_gpu_cache *c,
                         id<MTLBuffer> buf, uint32_t n, uint32_t val)
{
    if (n == 0u) return;
    [enc setComputePipelineState:c->pso[K_FILL_U32]];
    [enc setBuffer:buf offset:0u atIndex:0];
    [enc setBytes:&n length:sizeof n atIndex:1];
    [enc setBytes:&val length:sizeof val atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(n, EDA_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];
}

static void enc_summary(id<MTLComputeCommandEncoder> enc, eda_gpu_cache *c,
                        id<MTLBuffer> dummy, id<MTLBuffer> a, size_t a_off,
                        id<MTLBuffer> b, size_t b_off, id<MTLBuffer> ua,
                        size_t ua_off, id<MTLBuffer> ub, size_t ub_off,
                        id<MTLBuffer> st_buf, id<MTLBuffer> sum_out,
                        size_t sum_off, eda_sum_p sp)
{
    [enc setComputePipelineState:c->pso[K_SUMMARY]];
    [enc setBuffer:(a ? a : dummy) offset:(a ? a_off : 0u) atIndex:0];
    [enc setBuffer:(b ? b : dummy) offset:(b ? b_off : 0u) atIndex:1];
    [enc setBuffer:(ua ? ua : dummy) offset:(ua ? ua_off : 0u) atIndex:2];
    [enc setBuffer:(ub ? ub : dummy) offset:(ub ? ub_off : 0u) atIndex:3];
    [enc setBuffer:st_buf offset:0u atIndex:4];
    [enc setBuffer:sum_out offset:sum_off atIndex:5];
    [enc setBytes:&sp length:sizeof sp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// Pillar 1: HPWL & WA/LSE Gradient (GPU / _encode / HETERO)
// ---------------------------------------------------------------------------

typedef struct hpwl_sc_b {
    id<MTLBuffer> st_buf, dummy, large_nets, large_cnt, blk_tot, large_tot, ind;
} hpwl_sc_b;

static int hpwl_prep_scratch(BmEdaScratch *sc, id<MTLDevice> dev, uint32_t span,
                             hpwl_sc_b *out)
{
    const uint32_t n_blks = div_up_u32(span, EDA_TG);
    uint64_t tot = 0ull;
    const uint64_t ln_b = (uint64_t)span * 4ull;
    const uint64_t bt_b = (uint64_t)n_blks * 16ull;
    const uint64_t lt_b = (uint64_t)span * 16ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, ln_b) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, bt_b) || !scratch_add(&tot, lt_b) ||
        !scratch_add(&tot, 64ull)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    out->large_nets = ensure_priv(sc, dev, SC_P_0, ln_b);
    out->large_cnt = ensure_priv(sc, dev, SC_P_1, 64ull);
    out->blk_tot = ensure_priv(sc, dev, SC_P_2, bt_b);
    out->large_tot = ensure_priv(sc, dev, SC_P_3, lt_b);
    out->ind = ensure_priv(sc, dev, SC_P_4, 64ull);
    return out->st_buf != nil && out->dummy != nil && out->large_nets != nil &&
           out->large_cnt != nil && out->blk_tot != nil &&
           out->large_tot != nil && out->ind != nil;
}

static void hpwl_encode_core(
    id<MTLComputeCommandEncoder> enc, eda_gpu_cache *c, const hpwl_sc_b *sb,
    const bm_eda_hpwl_desc *desc, uint32_t net_lo, uint32_t net_hi, int do_val,
    int clear_st, int write_totals, id<MTLBuffer> np_buf, size_t np_off,
    id<MTLBuffer> pc_buf, size_t pc_off, id<MTLBuffer> ox_buf, size_t ox_off,
    id<MTLBuffer> oy_buf, size_t oy_off, id<MTLBuffer> nw_buf, size_t nw_off,
    id<MTLBuffer> cx_buf, size_t cx_off, id<MTLBuffer> cy_buf, size_t cy_off,
    id<MTLBuffer> gx_buf, size_t gx_off, id<MTLBuffer> gy_buf, size_t gy_off,
    id<MTLBuffer> nh_buf, size_t nh_off, id<MTLBuffer> ns_buf, size_t ns_off,
    id<MTLBuffer> tot_buf, size_t tot_off, id<MTLBuffer> sum_buf,
    size_t sum_off)
{
    const uint32_t span = net_hi - net_lo;
    const uint32_t n_blks = div_up_u32(span, EDA_TG);
    uint32_t mask = 0u;
    if (ox_buf != nil) mask |= 1u;
    if (oy_buf != nil) mask |= 2u;
    if (nw_buf != nil) mask |= 4u;
    if (nh_buf != nil) mask |= 8u;
    if (ns_buf != nil) mask |= 16u;
    if (write_totals) mask |= 32u;
    eda_hpwl_p p = {desc->n_cells, desc->n_nets, desc->n_pins, net_lo,
                    net_hi,        (uint32_t)desc->model, desc->gamma,
                    mask,          n_blks,       0u,           0u,     0u};
    if (do_val > 1) {
        p.pad0 = 0u;
        p.pad1 = (uint32_t)do_val; // pin_hi for partial HETERO validation
    }

    if (clear_st) enc_zero_u32(enc, c, sb->st_buf, 0u, 8u);
    enc_zero_u32(enc, c, sb->large_cnt, 0u, 1u);
    enc_zero_u32(enc, c, gx_buf, gx_off, desc->n_cells);
    enc_zero_u32(enc, c, gy_buf, gy_off, desc->n_cells);

    if (do_val) {
        const uint32_t v_pins = (p.pad1 != 0u) ? p.pad1 : desc->n_pins;
        uint32_t vn = desc->n_cells;
        if (v_pins > vn) vn = v_pins;
        if (span > vn) vn = span;
        [enc setComputePipelineState:c->pso[K_VAL_HPWL]];
        [enc setBuffer:np_buf offset:np_off atIndex:0];
        [enc setBuffer:pc_buf offset:pc_off atIndex:1];
        [enc setBuffer:(ox_buf ? ox_buf : sb->dummy) offset:(ox_buf ? ox_off : 0u) atIndex:2];
        [enc setBuffer:(oy_buf ? oy_buf : sb->dummy) offset:(oy_buf ? oy_off : 0u) atIndex:3];
        [enc setBuffer:(nw_buf ? nw_buf : sb->dummy) offset:(nw_buf ? nw_off : 0u) atIndex:4];
        [enc setBuffer:cx_buf offset:cx_off atIndex:5];
        [enc setBuffer:cy_buf offset:cy_off atIndex:6];
        [enc setBuffer:sb->st_buf offset:0u atIndex:7];
        [enc setBytes:&p length:sizeof p atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(vn, EDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];
    }

    [enc setComputePipelineState:c->pso[K_WL_SMALL]];
    [enc setBuffer:np_buf offset:np_off atIndex:0];
    [enc setBuffer:pc_buf offset:pc_off atIndex:1];
    [enc setBuffer:(ox_buf ? ox_buf : sb->dummy) offset:(ox_buf ? ox_off : 0u) atIndex:2];
    [enc setBuffer:(oy_buf ? oy_buf : sb->dummy) offset:(oy_buf ? oy_off : 0u) atIndex:3];
    [enc setBuffer:(nw_buf ? nw_buf : sb->dummy) offset:(nw_buf ? nw_off : 0u) atIndex:4];
    [enc setBuffer:cx_buf offset:cx_off atIndex:5];
    [enc setBuffer:cy_buf offset:cy_off atIndex:6];
    [enc setBuffer:gx_buf offset:gx_off atIndex:7];
    [enc setBuffer:gy_buf offset:gy_off atIndex:8];
    [enc setBuffer:(nh_buf ? nh_buf : sb->dummy) offset:(nh_buf ? nh_off : 0u) atIndex:9];
    [enc setBuffer:(ns_buf ? ns_buf : sb->dummy) offset:(ns_buf ? ns_off : 0u) atIndex:10];
    [enc setBuffer:sb->large_nets offset:0u atIndex:11];
    [enc setBuffer:sb->large_cnt offset:0u atIndex:12];
    [enc setBuffer:sb->blk_tot offset:0u atIndex:13];
    [enc setBuffer:sb->st_buf offset:0u atIndex:14];
    [enc setBytes:&p length:sizeof p atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_WL_LARGE_PREP]];
    [enc setBuffer:sb->large_cnt offset:0u atIndex:0];
    [enc setBuffer:sb->ind offset:0u atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_WL_LARGE]];
    [enc setBuffer:np_buf offset:np_off atIndex:0];
    [enc setBuffer:pc_buf offset:pc_off atIndex:1];
    [enc setBuffer:(ox_buf ? ox_buf : sb->dummy) offset:(ox_buf ? ox_off : 0u) atIndex:2];
    [enc setBuffer:(oy_buf ? oy_buf : sb->dummy) offset:(oy_buf ? oy_off : 0u) atIndex:3];
    [enc setBuffer:(nw_buf ? nw_buf : sb->dummy) offset:(nw_buf ? nw_off : 0u) atIndex:4];
    [enc setBuffer:cx_buf offset:cx_off atIndex:5];
    [enc setBuffer:cy_buf offset:cy_off atIndex:6];
    [enc setBuffer:gx_buf offset:gx_off atIndex:7];
    [enc setBuffer:gy_buf offset:gy_off atIndex:8];
    [enc setBuffer:(nh_buf ? nh_buf : sb->dummy) offset:(nh_buf ? nh_off : 0u) atIndex:9];
    [enc setBuffer:(ns_buf ? ns_buf : sb->dummy) offset:(ns_buf ? ns_off : 0u) atIndex:10];
    [enc setBuffer:sb->large_nets offset:0u atIndex:11];
    [enc setBuffer:sb->large_tot offset:0u atIndex:12];
    [enc setBuffer:sb->st_buf offset:0u atIndex:13];
    [enc setBytes:&p length:sizeof p atIndex:14];
    [enc dispatchThreadgroupsWithIndirectBuffer:sb->ind
                           indirectBufferOffset:0u
                          threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_WL_REDUCE]];
    [enc setBuffer:sb->blk_tot offset:0u atIndex:0];
    [enc setBuffer:sb->large_tot offset:0u atIndex:1];
    [enc setBuffer:sb->large_cnt offset:0u atIndex:2];
    [enc setBuffer:(tot_buf ? tot_buf : sb->dummy) offset:(tot_buf ? tot_off : 0u) atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    if (sum_buf != nil) {
        eda_sum_p sp = {desc->n_cells, 0u, 0u, 0u};
        enc_summary(enc, c, sb->dummy, gx_buf, gx_off, gy_buf, gy_off, nil, 0u,
                    nil, 0u, sb->st_buf, sum_buf, sum_off, sp);
    }
}

bm_status bm_gpu_eda_hpwl_grad_f32_encode(
    bm_gpu_eda *ctx, void *cb_ptr, const bm_eda_hpwl_desc *desc, void *np_ptr,
    size_t np_off, void *pc_ptr, size_t pc_off, void *ox_ptr, size_t ox_off,
    void *oy_ptr, size_t oy_off, void *nw_ptr, size_t nw_off, void *cx_ptr,
    size_t cx_off, void *cy_ptr, size_t cy_off, void *gx_ptr, size_t gx_off,
    void *gy_ptr, size_t gy_off, void *nh_ptr, size_t nh_off, void *ns_ptr,
    size_t ns_off, void *tot_ptr, size_t tot_off, void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || np_ptr == NULL ||
        pc_ptr == NULL || cx_ptr == NULL || cy_ptr == NULL || gx_ptr == NULL ||
        gy_ptr == NULL || tot_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_eda_hpwl_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> np_buf = (__bridge id<MTLBuffer>)np_ptr;
        id<MTLBuffer> pc_buf = (__bridge id<MTLBuffer>)pc_ptr;
        id<MTLBuffer> ox_buf = (__bridge id<MTLBuffer>)ox_ptr;
        id<MTLBuffer> oy_buf = (__bridge id<MTLBuffer>)oy_ptr;
        id<MTLBuffer> nw_buf = (__bridge id<MTLBuffer>)nw_ptr;
        id<MTLBuffer> cx_buf = (__bridge id<MTLBuffer>)cx_ptr;
        id<MTLBuffer> cy_buf = (__bridge id<MTLBuffer>)cy_ptr;
        id<MTLBuffer> gx_buf = (__bridge id<MTLBuffer>)gx_ptr;
        id<MTLBuffer> gy_buf = (__bridge id<MTLBuffer>)gy_ptr;
        id<MTLBuffer> nh_buf = (__bridge id<MTLBuffer>)nh_ptr;
        id<MTLBuffer> ns_buf = (__bridge id<MTLBuffer>)ns_ptr;
        id<MTLBuffer> tot_buf = (__bridge id<MTLBuffer>)tot_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t nc_b = (uint64_t)desc->n_cells * 4ull;
        const uint64_t nn_b = (uint64_t)desc->n_nets * 4ull;
        const uint64_t np_b = (uint64_t)desc->n_pins * 4ull;
        const uint64_t ptr_b = ((uint64_t)desc->n_nets + 1ull) * 4ull;
        if (!check_range(np_buf, ctx->dev, np_off, ptr_b) ||
            !check_range(pc_buf, ctx->dev, pc_off, np_b) ||
            (ox_buf && !check_range(ox_buf, ctx->dev, ox_off, np_b)) ||
            (oy_buf && !check_range(oy_buf, ctx->dev, oy_off, np_b)) ||
            (nw_buf && !check_range(nw_buf, ctx->dev, nw_off, nn_b)) ||
            !check_range(cx_buf, ctx->dev, cx_off, nc_b) ||
            !check_range(cy_buf, ctx->dev, cy_off, nc_b) ||
            !check_range(gx_buf, ctx->dev, gx_off, nc_b) ||
            !check_range(gy_buf, ctx->dev, gy_off, nc_b) ||
            (nh_buf && !check_range(nh_buf, ctx->dev, nh_off, nn_b)) ||
            (ns_buf && !check_range(ns_buf, ctx->dev, ns_off, nn_b)) ||
            !check_range(tot_buf, ctx->dev, tot_off, 8ull) ||
            (sum_buf && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const eda_mtl_range outs[6] = {
            {gx_buf, gx_off, nc_b},
            {gy_buf, gy_off, nc_b},
            {nh_buf, nh_off, nh_buf ? nn_b : 0ull},
            {ns_buf, ns_off, ns_buf ? nn_b : 0ull},
            {tot_buf, tot_off, 8ull},
            {sum_buf, sum_off, sum_buf ? 16ull : 0ull}};
        const eda_mtl_range ins[7] = {
            {np_buf, np_off, ptr_b},
            {pc_buf, pc_off, np_b},
            {ox_buf, ox_off, ox_buf ? np_b : 0ull},
            {oy_buf, oy_off, oy_buf ? np_b : 0ull},
            {nw_buf, nw_off, nw_buf ? nn_b : 0ull},
            {cx_buf, cx_off, nc_b},
            {cy_buf, cy_off, nc_b}};
        if (check_mtl_overlaps(outs, 6u, ins, 7u)) return BM_ERR_ARG;

        BmEdaScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        hpwl_sc_b sb;
        if (!hpwl_prep_scratch(sc, ctx->dev, desc->n_nets, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        hpwl_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_nets, 1, 1, 1,
                         np_buf, np_off, pc_buf, pc_off, ox_buf, ox_off, oy_buf,
                         oy_off, nw_buf, nw_off, cx_buf, cx_off, cy_buf, cy_off,
                         gx_buf, gx_off, gy_buf, gy_off, nh_buf, nh_off, ns_buf,
                         ns_off, tot_buf, tot_off, sum_buf, sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

typedef struct eda_hmerge_job {
    float *gx_dst, *gy_dst;
    const float *gx_src, *gy_src;
    uint32_t n;
    _Atomic int err;
} eda_hmerge_job;

static void eda_hmerge_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    eda_hmerge_job *j = (eda_hmerge_job *)ctx;
    const uint32_t lo = (uint32_t)(((uint64_t)j->n * idx) / chunks);
    const uint32_t hi = (uint32_t)(((uint64_t)j->n * (idx + 1u)) / chunks);
    int bad = 0;
    for (uint32_t i = lo; i < hi; i++) {
        const float gx = j->gx_dst[i] + j->gx_src[i];
        const float gy = j->gy_dst[i] + j->gy_src[i];
        j->gx_dst[i] = gx;
        j->gy_dst[i] = gy;
        if (!isfinite(gx) || !isfinite(gy)) bad = 1;
    }
    if (bad) atomic_store_explicit(&j->err, BM_ERR_NONFINITE, memory_order_relaxed);
}

bm_status bm_gpu_eda_hpwl_grad_f32(
    bm_gpu_eda *ctx, const bm_eda_hpwl_desc *desc, void *np_ptr, void *pc_ptr,
    void *ox_ptr, void *oy_ptr, void *nw_ptr, void *cx_ptr, void *cy_ptr,
    void *gx_ptr, void *gy_ptr, void *nh_ptr, void *ns_ptr, void *tot_ptr,
    const bm_eda_params *params, bm_eda_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || np_ptr == NULL || pc_ptr == NULL ||
        cx_ptr == NULL || cy_ptr == NULL || gx_ptr == NULL || gy_ptr == NULL ||
        tot_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_eda_params_check(params);
    if (st != BM_OK) return st;
    st = bm_eda_hpwl_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> np_buf = (__bridge id<MTLBuffer>)np_ptr;
        id<MTLBuffer> pc_buf = (__bridge id<MTLBuffer>)pc_ptr;
        id<MTLBuffer> ox_buf = (__bridge id<MTLBuffer>)ox_ptr;
        id<MTLBuffer> oy_buf = (__bridge id<MTLBuffer>)oy_ptr;
        id<MTLBuffer> nw_buf = (__bridge id<MTLBuffer>)nw_ptr;
        id<MTLBuffer> cx_buf = (__bridge id<MTLBuffer>)cx_ptr;
        id<MTLBuffer> cy_buf = (__bridge id<MTLBuffer>)cy_ptr;
        id<MTLBuffer> gx_buf = (__bridge id<MTLBuffer>)gx_ptr;
        id<MTLBuffer> gy_buf = (__bridge id<MTLBuffer>)gy_ptr;
        id<MTLBuffer> nh_buf = (__bridge id<MTLBuffer>)nh_ptr;
        id<MTLBuffer> ns_buf = (__bridge id<MTLBuffer>)ns_ptr;
        id<MTLBuffer> tot_buf = (__bridge id<MTLBuffer>)tot_ptr;

        const uint64_t nc_b = (uint64_t)desc->n_cells * 4ull;
        const uint64_t nn_b = (uint64_t)desc->n_nets * 4ull;
        const uint64_t np_b = (uint64_t)desc->n_pins * 4ull;
        const uint64_t ptr_b = ((uint64_t)desc->n_nets + 1ull) * 4ull;
        if (!check_range(np_buf, ctx->dev, 0u, ptr_b) ||
            !check_range(pc_buf, ctx->dev, 0u, np_b) ||
            (ox_buf && !check_range(ox_buf, ctx->dev, 0u, np_b)) ||
            (oy_buf && !check_range(oy_buf, ctx->dev, 0u, np_b)) ||
            (nw_buf && !check_range(nw_buf, ctx->dev, 0u, nn_b)) ||
            !check_range(cx_buf, ctx->dev, 0u, nc_b) ||
            !check_range(cy_buf, ctx->dev, 0u, nc_b) ||
            !check_range(gx_buf, ctx->dev, 0u, nc_b) ||
            !check_range(gy_buf, ctx->dev, 0u, nc_b) ||
            (nh_buf && !check_range(nh_buf, ctx->dev, 0u, nn_b)) ||
            (ns_buf && !check_range(ns_buf, ctx->dev, 0u, nn_b)) ||
            !check_range(tot_buf, ctx->dev, 0u, 8ull)) {
            return BM_ERR_ARG;
        }
        const eda_mtl_range outs[5] = {
            {gx_buf, 0u, nc_b},
            {gy_buf, 0u, nc_b},
            {nh_buf, 0u, nh_buf ? nn_b : 0ull},
            {ns_buf, 0u, ns_buf ? nn_b : 0ull},
            {tot_buf, 0u, 8ull}};
        const eda_mtl_range ins[7] = {
            {np_buf, 0u, ptr_b},
            {pc_buf, 0u, np_b},
            {ox_buf, 0u, ox_buf ? np_b : 0ull},
            {oy_buf, 0u, oy_buf ? np_b : 0ull},
            {nw_buf, 0u, nw_buf ? nn_b : 0ull},
            {cx_buf, 0u, nc_b},
            {cy_buf, 0u, nc_b}};
        if (check_mtl_overlaps(outs, 5u, ins, 7u)) return BM_ERR_ARG;

        const int has_priv =
            is_private_buf(np_buf) || is_private_buf(pc_buf) ||
            is_private_buf(ox_buf) || is_private_buf(oy_buf) ||
            is_private_buf(nw_buf) || is_private_buf(cx_buf) ||
            is_private_buf(cy_buf) || is_private_buf(gx_buf) ||
            is_private_buf(gy_buf) || is_private_buf(nh_buf) ||
            is_private_buf(ns_buf) || is_private_buf(tot_buf);
        if (has_priv &&
            (ctx->mode == BM_EDA_CPU || ctx->mode == BM_EDA_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)desc->n_pins * 48ull;
        const uint32_t nt = resolve_threads(params, work);
        bm_eda_mode eff = ctx->mode;
        if (eff == BM_EDA_AUTO) {
            eff = (!has_priv && desc->n_pins < 16384u) ? BM_EDA_CPU : BM_EDA_GPU;
        }
        const uint64_t step = 32ull; // 128B aligned on net_hpwl/net_smooth
        if (eff == BM_EDA_HETERO && desc->n_nets <= step) {
            eff = desc->n_pins < 16384u ? BM_EDA_CPU : BM_EDA_GPU;
        }

        if (eff == BM_EDA_CPU) {
            return bm_cpu_eda_hpwl_grad_f32(
                desc, (const uint32_t *)np_buf.contents,
                (const uint32_t *)pc_buf.contents,
                ox_buf ? (const float *)ox_buf.contents : NULL,
                oy_buf ? (const float *)oy_buf.contents : NULL,
                nw_buf ? (const float *)nw_buf.contents : NULL,
                (const float *)cx_buf.contents, (const float *)cy_buf.contents,
                (float *)gx_buf.contents, (float *)gy_buf.contents,
                nh_buf ? (float *)nh_buf.contents : NULL,
                ns_buf ? (float *)ns_buf.contents : NULL,
                (float *)tot_buf.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_EDA_HETERO) {
            const uint32_t *np_p = (const uint32_t *)np_buf.contents;
            const uint32_t *pc_p = (const uint32_t *)pc_buf.contents;
            const float *ox_p = ox_buf ? (const float *)ox_buf.contents : NULL;
            const float *oy_p = oy_buf ? (const float *)oy_buf.contents : NULL;
            const float *nw_p = nw_buf ? (const float *)nw_buf.contents : NULL;
            const float *cx_p = (const float *)cx_buf.contents;
            const float *cy_p = (const float *)cy_buf.contents;
            const uint64_t key =
                mix_key(EDA_OP_HPWL, ((uint64_t)desc->n_cells << 32) | desc->n_nets,
                        desc->n_pins, ((uint64_t)nt << 2) | (uint64_t)desc->model);
            const int cal_wait = hetero_want_cal_wait(ctx, EDA_OP_HPWL, key);
            double frac = 0.0;
            const int path = hetero_select_path(ctx, EDA_OP_HPWL, key, &frac);

            if (path == 1) {
                const uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_eda_hpwl_grad_f32(
                    desc, np_p, pc_p, ox_p, oy_p, nw_p, cx_p, cy_p,
                    (float *)gx_buf.contents, (float *)gy_buf.contents,
                    nh_buf ? (float *)nh_buf.contents : NULL,
                    ns_buf ? (float *)ns_buf.contents : NULL,
                    (float *)tot_buf.contents, params, info);
                const uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, EDA_OP_HPWL, key, (double)work,
                                           t1 - t0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            const uint64_t split =
                (path == 2) ? (uint64_t)desc->n_nets
                            : choose_gpu_items(desc->n_nets, frac, step);
            if (split == 0ull || split >= desc->n_nets) {
                hpwl_sc_b sb;
                if (!hpwl_prep_scratch(ctx->sync_sc, ctx->dev, desc->n_nets,
                                       &sb)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                id<MTLBuffer> sum_sc =
                    info ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull)
                         : nil;
                id<MTLCommandBuffer> cb =
                    (!info || sum_sc) ? [ctx->queue commandBuffer] : nil;
                id<MTLComputeCommandEncoder> enc =
                    cb ? [cb computeCommandEncoder] : nil;
                if (enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                hpwl_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_nets,
                                 1, 1, 1, np_buf, 0u, pc_buf, 0u, ox_buf, 0u,
                                 oy_buf, 0u, nw_buf, 0u, cx_buf, 0u, cy_buf, 0u,
                                 gx_buf, 0u, gy_buf, 0u, nh_buf, 0u, ns_buf, 0u,
                                 tot_buf, 0u, sum_sc, 0u);
                [enc endEncoding];
                const uint64_t tw0 = bm_cpu_now_ns();
                double gns = 0.0;
                st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
                const uint64_t tw1 = bm_cpu_now_ns();
                const uint32_t *stp = (const uint32_t *)sb.st_buf.contents;
                if (st == BM_OK) st = flags_status(stp[0]);
                if (st == BM_OK) {
                    hetero_record_gpu_only(ctx, EDA_OP_HPWL, key, (double)work,
                                           tw1 - tw0);
                    if (info != NULL) {
                        const float *sm = (const float *)sum_sc.contents;
                        info->gpu_items = desc->n_nets;
                        info->gpu_ns = gns;
                        info->output_rms = (double)sm[0];
                        info->output_peak = (double)sm[1];
                        info->total_hpwl = (double)bits_to_f32(stp[4]) +
                                           (double)bits_to_f32(stp[5]);
                        info->total_smooth_wl = (double)bits_to_f32(stp[6]) +
                                                (double)bits_to_f32(stp[7]);
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            // O(1) CSR split sanity check; fall back to full validator on anomaly
            // to preserve exact NONFINITE > RANGE priority.
            const uint32_t sp_pin = np_p[split];
            if (np_p[0] != 0u || np_p[desc->n_nets] != desc->n_pins ||
                sp_pin > desc->n_pins) {
                st = bm_eda_validate_hpwl(desc, np_p, pc_p, ox_p, oy_p, nw_p,
                                          cx_p, cy_p);
                pthread_mutex_unlock(&ctx->lock);
                return st != BM_OK ? st : BM_ERR_RANGE;
            }

            // True concurrent HETERO split: GPU validates & computes [0, split),
            // CPU validates & computes [split, n_nets) concurrently.
            if (ctx->hetero_g_cap < desc->n_cells) {
                float *nx = (float *)malloc((size_t)desc->n_cells * sizeof(float));
                float *ny = (float *)malloc((size_t)desc->n_cells * sizeof(float));
                if (nx == NULL || ny == NULL) {
                    free(nx);
                    free(ny);
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                free(ctx->hetero_gx);
                free(ctx->hetero_gy);
                ctx->hetero_gx = nx;
                ctx->hetero_gy = ny;
                ctx->hetero_g_cap = desc->n_cells;
            }
            hpwl_sc_b sb;
            if (!hpwl_prep_scratch(ctx->sync_sc, ctx->dev, (uint32_t)split,
                                   &sb)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            const int g_val = sp_pin > 1u ? (int)sp_pin : 1;
            hpwl_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, (uint32_t)split,
                             g_val, 1, 0, np_buf, 0u, pc_buf, 0u, ox_buf, 0u,
                             oy_buf, 0u, nw_buf, 0u, cx_buf, 0u, cy_buf, 0u,
                             gx_buf, 0u, gy_buf, 0u, nh_buf, 0u, ns_buf, 0u,
                             nil, 0u, nil, 0u);
            [enc endEncoding];

            const uint64_t tw0 = bm_cpu_now_ns();
            const int need_ts = cal_wait || (info != NULL);
            const uint64_t sig = need_ts ? 0ull : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];

            const uint64_t ct0 = bm_cpu_now_ns();
            double c_hpwl = 0.0, c_sm = 0.0;
            bm_status cst = bm_eda_cpu_hpwl_range(
                desc, np_p, pc_p, ox_p, oy_p, nw_p, cx_p, cy_p, (uint32_t)split,
                desc->n_nets, 1, ctx->hetero_gx, ctx->hetero_gy,
                nh_buf ? (float *)nh_buf.contents : NULL,
                ns_buf ? (float *)ns_buf.contents : NULL, &c_hpwl, &c_sm, nt);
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
            const uint32_t *stp = (const uint32_t *)sb.st_buf.contents;
            if (gst == BM_OK) gst = flags_status(stp[0]);
            st = merge_err(gst, cst);
            if (st == BM_OK) {
                eda_hmerge_job mj = {(float *)gx_buf.contents,
                                     (float *)gy_buf.contents, ctx->hetero_gx,
                                     ctx->hetero_gy, desc->n_cells, 0};
                atomic_init(&mj.err, BM_OK);
                bm_pool_run(eda_hmerge_worker, &mj, nt, nt);
                st = (bm_status)atomic_load_explicit(&mj.err,
                                                     memory_order_relaxed);
                const double g_hpwl = (double)bits_to_f32(stp[4]) +
                                      (double)bits_to_f32(stp[5]);
                const double g_sm = (double)bits_to_f32(stp[6]) +
                                    (double)bits_to_f32(stp[7]);
                const double th = g_hpwl + c_hpwl, ts = g_sm + c_sm;
                float *tp = (float *)tot_buf.contents;
                tp[0] = (float)th;
                tp[1] = (float)ts;
                if (st == BM_OK && (!isfinite(tp[0]) || !isfinite(tp[1]))) {
                    st = BM_ERR_NONFINITE;
                }
                if (st == BM_OK) {
                    const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
                    hetero_record_split(ctx, EDA_OP_HPWL, key, (double)work,
                                        split, desc->n_nets, (uint64_t)gns,
                                        cpu_ns, wall_ns, need_ts);
                    if (info != NULL) {
                        info->gpu_items = split;
                        info->cpu_items = desc->n_nets - split;
                        info->gpu_ns = gns;
                        info->total_hpwl = th;
                        info->total_smooth_wl = ts;
                        host_pair_stats((const float *)gx_buf.contents,
                                        (const float *)gy_buf.contents,
                                        desc->n_cells, &info->output_rms,
                                        &info->output_peak);
                    }
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        // Pure GPU path
        hpwl_sc_b sb;
        if (!hpwl_prep_scratch(ctx->sync_sc, ctx->dev, desc->n_nets, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> sum_sc =
            info ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull) : nil;
        id<MTLCommandBuffer> cb =
            (!info || sum_sc) ? [ctx->queue commandBuffer] : nil;
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        hpwl_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_nets, 1, 1, 1,
                         np_buf, 0u, pc_buf, 0u, ox_buf, 0u, oy_buf, 0u, nw_buf,
                         0u, cx_buf, 0u, cy_buf, 0u, gx_buf, 0u, gy_buf, 0u,
                         nh_buf, 0u, ns_buf, 0u, tot_buf, 0u, sum_sc, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        const uint32_t *stp = (const uint32_t *)sb.st_buf.contents;
        if (st == BM_OK) st = flags_status(stp[0]);
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            info->gpu_items = desc->n_nets;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
            info->total_hpwl =
                (double)bits_to_f32(stp[4]) + (double)bits_to_f32(stp[5]);
            info->total_smooth_wl =
                (double)bits_to_f32(stp[6]) + (double)bits_to_f32(stp[7]);
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Pillar 2: 2D Electrostatic Density, Neumann Poisson Potential & eField
// ---------------------------------------------------------------------------

typedef struct dens_sc_b {
    id<MTLBuffer> st_buf, dummy, rho_loc, phi_loc, ex_loc, ey_loc;
    id<MTLBuffer> tmp_a, tmp_b, area_blks, blk_m, blk_max;
} dens_sc_b;

static int dens_prep_scratch(BmEdaScratch *sc, id<MTLDevice> dev,
                             const bm_eda_density_desc *desc, int need_rho,
                             int need_phi, int need_ex, int need_ey,
                             dens_sc_b *out)
{
    const uint64_t nb = (uint64_t)desc->mx * desc->my;
    const uint64_t nb_b = nb * 4ull;
    const uint32_t n_bb = div_up_u32((uint32_t)nb, EDA_TG);
    const uint32_t n_cb =
        desc->n_cells > 0u ? div_up_u32(desc->n_cells, EDA_TG) : 1u;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        (need_rho && !scratch_add(&tot, nb_b)) ||
        (need_phi && !scratch_add(&tot, nb_b)) ||
        (need_ex && !scratch_add(&tot, nb_b)) ||
        (need_ey && !scratch_add(&tot, nb_b)) || !scratch_add(&tot, nb_b) ||
        !scratch_add(&tot, nb_b) || !scratch_add(&tot, (uint64_t)n_cb * 8ull) ||
        !scratch_add(&tot, (uint64_t)n_bb * 16ull) ||
        !scratch_add(&tot, (uint64_t)n_bb * 4ull)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    out->rho_loc = need_rho ? ensure_priv(sc, dev, SC_P_0, nb_b) : nil;
    out->phi_loc = need_phi ? ensure_priv(sc, dev, SC_P_1, nb_b) : nil;
    out->ex_loc = need_ex ? ensure_priv(sc, dev, SC_P_2, nb_b) : nil;
    out->ey_loc = need_ey ? ensure_priv(sc, dev, SC_P_3, nb_b) : nil;
    out->tmp_a = ensure_priv(sc, dev, SC_P_4, nb_b);
    out->tmp_b = ensure_priv(sc, dev, SC_P_5, nb_b);
    out->area_blks = ensure_priv(sc, dev, SC_P_6, (uint64_t)n_cb * 8ull);
    out->blk_m = ensure_priv(sc, dev, SC_P_7, (uint64_t)n_bb * 16ull);
    out->blk_max = ensure_priv(sc, dev, SC_P_8, (uint64_t)n_bb * 4ull);
    return out->st_buf != nil && out->dummy != nil &&
           (!need_rho || out->rho_loc != nil) &&
           (!need_phi || out->phi_loc != nil) &&
           (!need_ex || out->ex_loc != nil) &&
           (!need_ey || out->ey_loc != nil) && out->tmp_a != nil &&
           out->tmp_b != nil && out->area_blks != nil && out->blk_m != nil &&
           out->blk_max != nil;
}

static void dens_encode_core(
    id<MTLComputeCommandEncoder> enc, eda_gpu_cache *c, const dens_sc_b *sb,
    const bm_eda_density_desc *desc, int do_val, int clear_st, int do_gather,
    id<MTLBuffer> cx_buf, size_t cx_off, id<MTLBuffer> cy_buf, size_t cy_off,
    id<MTLBuffer> cw_buf, size_t cw_off, id<MTLBuffer> ch_buf, size_t ch_off,
    id<MTLBuffer> fix_buf, size_t fix_off, id<MTLBuffer> rho_buf,
    size_t rho_off, id<MTLBuffer> phi_buf, size_t phi_off, id<MTLBuffer> ex_buf,
    size_t ex_off, id<MTLBuffer> ey_buf, size_t ey_off, id<MTLBuffer> fx_buf,
    size_t fx_off, id<MTLBuffer> fy_buf, size_t fy_off, id<MTLBuffer> tot_buf,
    size_t tot_off, id<MTLBuffer> sum_buf, size_t sum_off)
{
    const uint32_t nb = desc->mx * desc->my;
    const uint32_t n_bb = div_up_u32(nb, EDA_TG);
    const uint32_t n_cb =
        desc->n_cells > 0u ? div_up_u32(desc->n_cells, EDA_TG) : 0u;
    uint32_t mask = 0u;
    if (fix_buf != nil) mask |= 1u;
    if (do_gather && desc->n_cells > 0u) mask |= 2u;
    eda_dens_p p = {desc->n_cells,
                    desc->mx,
                    desc->my,
                    log2_pow2_u32(desc->mx),
                    log2_pow2_u32(desc->my),
                    desc->mx - 8u,
                    desc->my - 8u,
                    desc->flags,
                    desc->die_w,
                    desc->die_h,
                    desc->die_w / (float)desc->mx,
                    desc->die_h / (float)desc->my,
                    desc->target_density,
                    mask,
                    n_bb,
                    n_cb};

    id<MTLBuffer> rho_u = rho_buf ? rho_buf : sb->rho_loc;
    const size_t rho_uo = rho_buf ? rho_off : 0u;
    id<MTLBuffer> phi_u = phi_buf ? phi_buf : sb->phi_loc;
    const size_t phi_uo = phi_buf ? phi_off : 0u;
    id<MTLBuffer> ex_u = ex_buf ? ex_buf : sb->ex_loc;
    const size_t ex_uo = ex_buf ? ex_off : 0u;
    id<MTLBuffer> ey_u = ey_buf ? ey_buf : sb->ey_loc;
    const size_t ey_uo = ey_buf ? ey_off : 0u;

    if (clear_st) enc_zero_u32(enc, c, sb->st_buf, 0u, 8u);
    if (do_val) {
        const uint32_t vn = desc->n_cells > nb ? desc->n_cells : nb;
        [enc setComputePipelineState:c->pso[K_VAL_DENSITY]];
        [enc setBuffer:(cx_buf ? cx_buf : sb->dummy) offset:(cx_buf ? cx_off : 0u) atIndex:0];
        [enc setBuffer:(cy_buf ? cy_buf : sb->dummy) offset:(cy_buf ? cy_off : 0u) atIndex:1];
        [enc setBuffer:(cw_buf ? cw_buf : sb->dummy) offset:(cw_buf ? cw_off : 0u) atIndex:2];
        [enc setBuffer:(ch_buf ? ch_buf : sb->dummy) offset:(ch_buf ? ch_off : 0u) atIndex:3];
        [enc setBuffer:(fix_buf ? fix_buf : sb->dummy) offset:(fix_buf ? fix_off : 0u) atIndex:4];
        [enc setBuffer:sb->st_buf offset:0u atIndex:5];
        [enc setBytes:&p length:sizeof p atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(vn, EDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];
    }

    [enc setComputePipelineState:c->pso[K_DENS_INIT_RHO]];
    [enc setBuffer:(fix_buf ? fix_buf : sb->dummy) offset:(fix_buf ? fix_off : 0u) atIndex:0];
    [enc setBuffer:rho_u offset:rho_uo atIndex:1];
    [enc setBuffer:sb->st_buf offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_bb, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    if (desc->n_cells > 0u) {
        [enc setComputePipelineState:c->pso[K_DENS_DEPOSIT]];
        [enc setBuffer:cx_buf offset:cx_off atIndex:0];
        [enc setBuffer:cy_buf offset:cy_off atIndex:1];
        [enc setBuffer:cw_buf offset:cw_off atIndex:2];
        [enc setBuffer:ch_buf offset:ch_off atIndex:3];
        [enc setBuffer:rho_u offset:rho_uo atIndex:4];
        [enc setBuffer:sb->area_blks offset:0u atIndex:5];
        [enc setBuffer:sb->st_buf offset:0u atIndex:6];
        [enc setBytes:&p length:sizeof p atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_cb, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];
    }

    const uint32_t tg_x = desc->mx < EDA_TG ? desc->mx : EDA_TG;
    const uint32_t tg_y = desc->my < EDA_TG ? desc->my : EDA_TG;
    const size_t tgm_x = ((size_t)desc->mx * 3u * 4u + 15u) & ~(size_t)15u;
    const size_t tgm_y = ((size_t)desc->my * 3u * 4u + 15u) & ~(size_t)15u;

    [enc setComputePipelineState:c->pso[K_DCT_ROWS]];
    [enc setBuffer:rho_u offset:rho_uo atIndex:0];
    [enc setBuffer:sb->tmp_a offset:0u atIndex:1];
    [enc setBuffer:c->tw_buf offset:0u atIndex:2];
    [enc setBuffer:c->bitrev_buf offset:0u atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setThreadgroupMemoryLength:tgm_x atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(desc->my, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_DCT_COLS_SOLVE]];
    [enc setBuffer:sb->tmp_a offset:0u atIndex:0];
    [enc setBuffer:sb->tmp_b offset:0u atIndex:1];
    [enc setBuffer:c->tw_buf offset:0u atIndex:2];
    [enc setBuffer:c->bitrev_buf offset:0u atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setThreadgroupMemoryLength:tgm_y atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(desc->mx, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_y, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_IDCT_COLS]];
    [enc setBuffer:sb->tmp_b offset:0u atIndex:0];
    [enc setBuffer:sb->tmp_a offset:0u atIndex:1];
    [enc setBuffer:c->tw_buf offset:0u atIndex:2];
    [enc setBuffer:c->bitrev_buf offset:0u atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setThreadgroupMemoryLength:tgm_y atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(desc->mx, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_y, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_IDST_COLS]];
    [enc setBuffer:sb->tmp_b offset:0u atIndex:0];
    [enc setBuffer:c->tw_buf offset:0u atIndex:1];
    [enc setBuffer:c->bitrev_buf offset:0u atIndex:2];
    [enc setBuffer:sb->st_buf offset:0u atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc setThreadgroupMemoryLength:tgm_y atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(desc->mx, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_y, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_IDCT_ROWS]];
    [enc setBuffer:sb->tmp_a offset:0u atIndex:0];
    [enc setBuffer:phi_u offset:phi_uo atIndex:1];
    [enc setBuffer:c->tw_buf offset:0u atIndex:2];
    [enc setBuffer:c->bitrev_buf offset:0u atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setThreadgroupMemoryLength:tgm_x atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(desc->my, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_IDST_ROWS]];
    [enc setBuffer:sb->tmp_a offset:0u atIndex:0];
    [enc setBuffer:ex_u offset:ex_uo atIndex:1];
    [enc setBuffer:c->tw_buf offset:0u atIndex:2];
    [enc setBuffer:c->bitrev_buf offset:0u atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setThreadgroupMemoryLength:tgm_x atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(desc->my, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_IDCT_ROWS]];
    [enc setBuffer:sb->tmp_b offset:0u atIndex:0];
    [enc setBuffer:ey_u offset:ey_uo atIndex:1];
    [enc setBuffer:c->tw_buf offset:0u atIndex:2];
    [enc setBuffer:c->bitrev_buf offset:0u atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setThreadgroupMemoryLength:tgm_x atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(desc->my, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_DENS_METRICS_BLK]];
    [enc setBuffer:rho_u offset:rho_uo atIndex:0];
    [enc setBuffer:phi_u offset:phi_uo atIndex:1];
    [enc setBuffer:ex_u offset:ex_uo atIndex:2];
    [enc setBuffer:ey_u offset:ey_uo atIndex:3];
    [enc setBuffer:sb->blk_m offset:0u atIndex:4];
    [enc setBuffer:sb->blk_max offset:0u atIndex:5];
    [enc setBuffer:sb->st_buf offset:0u atIndex:6];
    [enc setBytes:&p length:sizeof p atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(n_bb, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_DENS_METRICS_TOP]];
    [enc setBuffer:sb->blk_m offset:0u atIndex:0];
    [enc setBuffer:sb->blk_max offset:0u atIndex:1];
    [enc setBuffer:sb->area_blks offset:0u atIndex:2];
    [enc setBuffer:tot_buf offset:tot_off atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    if (do_gather && desc->n_cells > 0u) {
        [enc setComputePipelineState:c->pso[K_DENS_GATHER]];
        [enc setBuffer:cx_buf offset:cx_off atIndex:0];
        [enc setBuffer:cy_buf offset:cy_off atIndex:1];
        [enc setBuffer:cw_buf offset:cw_off atIndex:2];
        [enc setBuffer:ch_buf offset:ch_off atIndex:3];
        [enc setBuffer:ex_u offset:ex_uo atIndex:4];
        [enc setBuffer:ey_u offset:ey_uo atIndex:5];
        [enc setBuffer:fx_buf offset:fx_off atIndex:6];
        [enc setBuffer:fy_buf offset:fy_off atIndex:7];
        [enc setBuffer:sb->st_buf offset:0u atIndex:8];
        [enc setBytes:&p length:sizeof p atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(n_cb, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];
    }

    if (sum_buf != nil) {
        if (desc->n_cells > 0u && fx_buf != nil && fy_buf != nil) {
            eda_sum_p sp = {desc->n_cells, 0u, 0u, 0u};
            enc_summary(enc, c, sb->dummy, fx_buf, fx_off, fy_buf, fy_off, nil,
                        0u, nil, 0u, sb->st_buf, sum_buf, sum_off, sp);
        } else {
            eda_sum_p sp = {nb, 0u, 1u, 0u};
            enc_summary(enc, c, sb->dummy, phi_u, phi_uo, nil, 0u, nil, 0u, nil,
                        0u, sb->st_buf, sum_buf, sum_off, sp);
        }
    }
}

bm_status bm_gpu_eda_density_efield_f32_encode(
    bm_gpu_eda *ctx, void *cb_ptr, const bm_eda_density_desc *desc,
    void *cx_ptr, size_t cx_off, void *cy_ptr, size_t cy_off, void *cw_ptr,
    size_t cw_off, void *ch_ptr, size_t ch_off, void *fix_ptr, size_t fix_off,
    void *rho_ptr, size_t rho_off, void *phi_ptr, size_t phi_off, void *ex_ptr,
    size_t ex_off, void *ey_ptr, size_t ey_off, void *fx_ptr, size_t fx_off,
    void *fy_ptr, size_t fy_off, void *tot_ptr, size_t tot_off, void *sum_ptr,
    size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || tot_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_eda_density_desc_check(desc);
    if (st != BM_OK) return st;
    if (desc->n_cells > 0u) {
        if (!cx_ptr || !cy_ptr || !cw_ptr || !ch_ptr || !fx_ptr || !fy_ptr) {
            return BM_ERR_ARG;
        }
    } else if (!fix_ptr) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> cx_buf = (__bridge id<MTLBuffer>)cx_ptr;
        id<MTLBuffer> cy_buf = (__bridge id<MTLBuffer>)cy_ptr;
        id<MTLBuffer> cw_buf = (__bridge id<MTLBuffer>)cw_ptr;
        id<MTLBuffer> ch_buf = (__bridge id<MTLBuffer>)ch_ptr;
        id<MTLBuffer> fix_buf = (__bridge id<MTLBuffer>)fix_ptr;
        id<MTLBuffer> rho_buf = (__bridge id<MTLBuffer>)rho_ptr;
        id<MTLBuffer> phi_buf = (__bridge id<MTLBuffer>)phi_ptr;
        id<MTLBuffer> ex_buf = (__bridge id<MTLBuffer>)ex_ptr;
        id<MTLBuffer> ey_buf = (__bridge id<MTLBuffer>)ey_ptr;
        id<MTLBuffer> fx_buf = (__bridge id<MTLBuffer>)fx_ptr;
        id<MTLBuffer> fy_buf = (__bridge id<MTLBuffer>)fy_ptr;
        id<MTLBuffer> tot_buf = (__bridge id<MTLBuffer>)tot_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t nc_b = (uint64_t)desc->n_cells * 4ull;
        const uint64_t nb_b = (uint64_t)desc->mx * desc->my * 4ull;
        if ((desc->n_cells > 0u &&
             (!check_range(cx_buf, ctx->dev, cx_off, nc_b) ||
              !check_range(cy_buf, ctx->dev, cy_off, nc_b) ||
              !check_range(cw_buf, ctx->dev, cw_off, nc_b) ||
              !check_range(ch_buf, ctx->dev, ch_off, nc_b) ||
              !check_range(fx_buf, ctx->dev, fx_off, nc_b) ||
              !check_range(fy_buf, ctx->dev, fy_off, nc_b))) ||
            (fix_buf && !check_range(fix_buf, ctx->dev, fix_off, nb_b)) ||
            (rho_buf && !check_range(rho_buf, ctx->dev, rho_off, nb_b)) ||
            (phi_buf && !check_range(phi_buf, ctx->dev, phi_off, nb_b)) ||
            (ex_buf && !check_range(ex_buf, ctx->dev, ex_off, nb_b)) ||
            (ey_buf && !check_range(ey_buf, ctx->dev, ey_off, nb_b)) ||
            !check_range(tot_buf, ctx->dev, tot_off, 16ull) ||
            (sum_buf && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const eda_mtl_range outs[8] = {
            {rho_buf, rho_off, rho_buf ? nb_b : 0ull},
            {phi_buf, phi_off, phi_buf ? nb_b : 0ull},
            {ex_buf, ex_off, ex_buf ? nb_b : 0ull},
            {ey_buf, ey_off, ey_buf ? nb_b : 0ull},
            {fx_buf, fx_off, fx_buf ? nc_b : 0ull},
            {fy_buf, fy_off, fy_buf ? nc_b : 0ull},
            {tot_buf, tot_off, 16ull},
            {sum_buf, sum_off, sum_buf ? 16ull : 0ull}};
        const eda_mtl_range ins[5] = {
            {cx_buf, cx_off, desc->n_cells ? nc_b : 0ull},
            {cy_buf, cy_off, desc->n_cells ? nc_b : 0ull},
            {cw_buf, cw_off, desc->n_cells ? nc_b : 0ull},
            {ch_buf, ch_off, desc->n_cells ? nc_b : 0ull},
            {fix_buf, fix_off, fix_buf ? nb_b : 0ull}};
        if (check_mtl_overlaps(outs, 8u, ins, 5u)) return BM_ERR_ARG;

        BmEdaScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        dens_sc_b sb;
        if (!dens_prep_scratch(sc, ctx->dev, desc, rho_buf == nil,
                               phi_buf == nil, ex_buf == nil, ey_buf == nil,
                               &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        dens_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 1, 1, 1, cx_buf, cx_off,
                         cy_buf, cy_off, cw_buf, cw_off, ch_buf, ch_off,
                         fix_buf, fix_off, rho_buf, rho_off, phi_buf, phi_off,
                         ex_buf, ex_off, ey_buf, ey_off, fx_buf, fx_off, fy_buf,
                         fy_off, tot_buf, tot_off, sum_buf, sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_eda_density_efield_f32(
    bm_gpu_eda *ctx, const bm_eda_density_desc *desc, void *cx_ptr,
    void *cy_ptr, void *cw_ptr, void *ch_ptr, void *fix_ptr, void *rho_ptr,
    void *phi_ptr, void *ex_ptr, void *ey_ptr, void *fx_ptr, void *fy_ptr,
    void *tot_ptr, const bm_eda_params *params, bm_eda_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || tot_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_eda_params_check(params);
    if (st != BM_OK) return st;
    st = bm_eda_density_desc_check(desc);
    if (st != BM_OK) return st;
    if (desc->n_cells > 0u) {
        if (!cx_ptr || !cy_ptr || !cw_ptr || !ch_ptr || !fx_ptr || !fy_ptr) {
            return BM_ERR_ARG;
        }
    } else if (!fix_ptr) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> cx_buf = (__bridge id<MTLBuffer>)cx_ptr;
        id<MTLBuffer> cy_buf = (__bridge id<MTLBuffer>)cy_ptr;
        id<MTLBuffer> cw_buf = (__bridge id<MTLBuffer>)cw_ptr;
        id<MTLBuffer> ch_buf = (__bridge id<MTLBuffer>)ch_ptr;
        id<MTLBuffer> fix_buf = (__bridge id<MTLBuffer>)fix_ptr;
        id<MTLBuffer> rho_buf = (__bridge id<MTLBuffer>)rho_ptr;
        id<MTLBuffer> phi_buf = (__bridge id<MTLBuffer>)phi_ptr;
        id<MTLBuffer> ex_buf = (__bridge id<MTLBuffer>)ex_ptr;
        id<MTLBuffer> ey_buf = (__bridge id<MTLBuffer>)ey_ptr;
        id<MTLBuffer> fx_buf = (__bridge id<MTLBuffer>)fx_ptr;
        id<MTLBuffer> fy_buf = (__bridge id<MTLBuffer>)fy_ptr;
        id<MTLBuffer> tot_buf = (__bridge id<MTLBuffer>)tot_ptr;

        const uint64_t nc_b = (uint64_t)desc->n_cells * 4ull;
        const uint64_t nb_b = (uint64_t)desc->mx * desc->my * 4ull;
        if ((desc->n_cells > 0u &&
             (!check_range(cx_buf, ctx->dev, 0u, nc_b) ||
              !check_range(cy_buf, ctx->dev, 0u, nc_b) ||
              !check_range(cw_buf, ctx->dev, 0u, nc_b) ||
              !check_range(ch_buf, ctx->dev, 0u, nc_b) ||
              !check_range(fx_buf, ctx->dev, 0u, nc_b) ||
              !check_range(fy_buf, ctx->dev, 0u, nc_b))) ||
            (fix_buf && !check_range(fix_buf, ctx->dev, 0u, nb_b)) ||
            (rho_buf && !check_range(rho_buf, ctx->dev, 0u, nb_b)) ||
            (phi_buf && !check_range(phi_buf, ctx->dev, 0u, nb_b)) ||
            (ex_buf && !check_range(ex_buf, ctx->dev, 0u, nb_b)) ||
            (ey_buf && !check_range(ey_buf, ctx->dev, 0u, nb_b)) ||
            !check_range(tot_buf, ctx->dev, 0u, 16ull)) {
            return BM_ERR_ARG;
        }
        const eda_mtl_range outs[7] = {
            {rho_buf, 0u, rho_buf ? nb_b : 0ull},
            {phi_buf, 0u, phi_buf ? nb_b : 0ull},
            {ex_buf, 0u, ex_buf ? nb_b : 0ull},
            {ey_buf, 0u, ey_buf ? nb_b : 0ull},
            {fx_buf, 0u, fx_buf ? nc_b : 0ull},
            {fy_buf, 0u, fy_buf ? nc_b : 0ull},
            {tot_buf, 0u, 16ull}};
        const eda_mtl_range ins[5] = {
            {cx_buf, 0u, desc->n_cells ? nc_b : 0ull},
            {cy_buf, 0u, desc->n_cells ? nc_b : 0ull},
            {cw_buf, 0u, desc->n_cells ? nc_b : 0ull},
            {ch_buf, 0u, desc->n_cells ? nc_b : 0ull},
            {fix_buf, 0u, fix_buf ? nb_b : 0ull}};
        if (check_mtl_overlaps(outs, 7u, ins, 5u)) return BM_ERR_ARG;

        const int has_priv =
            is_private_buf(cx_buf) || is_private_buf(cy_buf) ||
            is_private_buf(cw_buf) || is_private_buf(ch_buf) ||
            is_private_buf(fix_buf) || is_private_buf(rho_buf) ||
            is_private_buf(phi_buf) || is_private_buf(ex_buf) ||
            is_private_buf(ey_buf) || is_private_buf(fx_buf) ||
            is_private_buf(fy_buf) || is_private_buf(tot_buf);
        if (has_priv &&
            (ctx->mode == BM_EDA_CPU || ctx->mode == BM_EDA_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t nb = (uint64_t)desc->mx * desc->my;
        bm_eda_mode eff = ctx->mode;
        if (eff == BM_EDA_AUTO) {
            eff = (!has_priv && desc->n_cells < 4096u && nb <= 4096ull)
                      ? BM_EDA_CPU
                      : BM_EDA_GPU;
        } else if (eff == BM_EDA_HETERO) {
            eff = BM_EDA_GPU; // Single-CB coupled 2D spectral Poisson
        }

        if (eff == BM_EDA_CPU) {
            return bm_cpu_eda_density_efield_f32(
                desc, cx_buf ? (const float *)cx_buf.contents : NULL,
                cy_buf ? (const float *)cy_buf.contents : NULL,
                cw_buf ? (const float *)cw_buf.contents : NULL,
                ch_buf ? (const float *)ch_buf.contents : NULL,
                fix_buf ? (const float *)fix_buf.contents : NULL,
                rho_buf ? (float *)rho_buf.contents : NULL,
                phi_buf ? (float *)phi_buf.contents : NULL,
                ex_buf ? (float *)ex_buf.contents : NULL,
                ey_buf ? (float *)ey_buf.contents : NULL,
                fx_buf ? (float *)fx_buf.contents : NULL,
                fy_buf ? (float *)fy_buf.contents : NULL,
                (float *)tot_buf.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        dens_sc_b sb;
        if (!dens_prep_scratch(ctx->sync_sc, ctx->dev, desc, rho_buf == nil,
                               phi_buf == nil, ex_buf == nil, ey_buf == nil,
                               &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> sum_sc =
            info ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull) : nil;
        id<MTLCommandBuffer> cb =
            (!info || sum_sc) ? [ctx->queue commandBuffer] : nil;
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        dens_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 1, 1, 1, cx_buf, 0u,
                         cy_buf, 0u, cw_buf, 0u, ch_buf, 0u, fix_buf, 0u,
                         rho_buf, 0u, phi_buf, 0u, ex_buf, 0u, ey_buf, 0u,
                         fx_buf, 0u, fy_buf, 0u, tot_buf, 0u, sum_sc, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        const uint32_t *stp = (const uint32_t *)sb.st_buf.contents;
        if (st == BM_OK) st = flags_status(stp[0]);
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            info->gpu_items = desc->n_cells > 0u ? desc->n_cells : nb;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
            info->elec_energy =
                (double)bits_to_f32(stp[4]) + (double)bits_to_f32(stp[5]);
            info->overflow_ratio = (double)bits_to_f32(stp[6]);
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Pillar 3: Single-CB Multi-Step Nesterov ePlace Analytical Global Placement
// ---------------------------------------------------------------------------

typedef struct place_sc_b {
    id<MTLBuffer> st_buf, dummy;
    // Packed cell workspace (10 arrays of n_cells floats): ux, uy, pux, puy,
    // gx, gy, pgx, pgy, fx, fy -> stored in SC_P_0..SC_P_9? We have 18 priv slots!
    id<MTLBuffer> ux, uy, pux, puy, gx, gy, pgx, pgy, fx, fy;
    id<MTLBuffer> grid_slab; // 6 * nb_b: rho, phi, ex, ey, tmp_a, tmp_b
    id<MTLBuffer> wl_nets, wl_lcnt, wl_btot, wl_ltot, wl_ind;
    id<MTLBuffer> aux_slab; // pstate(64) + wl_tot(64) + dens_tot(64) + area_blks + blk_m + blk_max + norm_blks
    size_t off_rho, off_phi, off_ex, off_ey, off_ta, off_tb;
    size_t off_pstate, off_wltot, off_dtot, off_ablk, off_bm, off_bmax, off_nblk;
} place_sc_b;

static inline size_t align256(size_t x) { return (x + 255u) & ~(size_t)255u; }

static int place_prep_scratch(BmEdaScratch *sc, id<MTLDevice> dev,
                              const bm_eda_place_desc *desc, place_sc_b *out)
{
    const uint64_t nc_b = (uint64_t)desc->n_cells * 4ull;
    const uint64_t nb = (uint64_t)desc->mx * desc->my;
    const uint64_t nb_b = align256((size_t)(nb * 4ull));
    const uint32_t n_wblks = div_up_u32(desc->n_nets, EDA_TG);
    const uint32_t n_bb = div_up_u32((uint32_t)nb, EDA_TG);
    const uint32_t n_cb = div_up_u32(desc->n_cells, EDA_TG);

    out->off_rho = 0u;
    out->off_phi = nb_b;
    out->off_ex = 2u * nb_b;
    out->off_ey = 3u * nb_b;
    out->off_ta = 4u * nb_b;
    out->off_tb = 5u * nb_b;
    const uint64_t grid_b = 6ull * nb_b;

    size_t ao = 0u;
    out->off_pstate = ao; ao += 256u;
    out->off_wltot = ao; ao += 256u;
    out->off_dtot = ao; ao += 256u;
    out->off_ablk = ao; ao += align256((size_t)n_cb * 8u);
    out->off_bm = ao; ao += align256((size_t)n_bb * 16u);
    out->off_bmax = ao; ao += align256((size_t)n_bb * 4u);
    out->off_nblk = ao; ao += align256((size_t)n_cb * 16u);
    const uint64_t aux_b = (uint64_t)ao;

    const uint64_t ln_b = (uint64_t)desc->n_nets * 4ull;
    const uint64_t bt_b = (uint64_t)n_wblks * 16ull;
    const uint64_t lt_b = (uint64_t)desc->n_nets * 16ull;

    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, grid_b) || !scratch_add(&tot, aux_b) ||
        !scratch_add(&tot, ln_b) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, bt_b) || !scratch_add(&tot, lt_b) ||
        !scratch_add(&tot, 64ull)) {
        return 0;
    }
    for (int i = 0; i < 10; i++) {
        if (!scratch_add(&tot, nc_b)) return 0;
    }

    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    out->ux = ensure_priv(sc, dev, SC_P_0, nc_b);
    out->uy = ensure_priv(sc, dev, SC_P_1, nc_b);
    out->pux = ensure_priv(sc, dev, SC_P_2, nc_b);
    out->puy = ensure_priv(sc, dev, SC_P_3, nc_b);
    out->gx = ensure_priv(sc, dev, SC_P_4, nc_b);
    out->gy = ensure_priv(sc, dev, SC_P_5, nc_b);
    out->pgx = ensure_priv(sc, dev, SC_P_6, nc_b);
    out->pgy = ensure_priv(sc, dev, SC_P_7, nc_b);
    out->fx = ensure_priv(sc, dev, SC_P_8, nc_b);
    out->fy = ensure_priv(sc, dev, SC_P_9, nc_b);
    out->grid_slab = ensure_priv(sc, dev, SC_P_10, grid_b);
    out->wl_nets = ensure_priv(sc, dev, SC_P_11, ln_b);
    out->wl_lcnt = ensure_priv(sc, dev, SC_P_12, 64ull);
    out->wl_btot = ensure_priv(sc, dev, SC_P_13, bt_b);
    out->wl_ltot = ensure_priv(sc, dev, SC_P_14, lt_b);
    out->wl_ind = ensure_priv(sc, dev, SC_P_15, 64ull);
    out->aux_slab = ensure_priv(sc, dev, SC_P_16, aux_b);
    return out->st_buf && out->dummy && out->ux && out->uy && out->pux &&
           out->puy && out->gx && out->gy && out->pgx && out->pgy && out->fx &&
           out->fy && out->grid_slab && out->wl_nets && out->wl_lcnt &&
           out->wl_btot && out->wl_ltot && out->wl_ind && out->aux_slab;
}

static void place_encode_dens_slab(
    id<MTLComputeCommandEncoder> enc, eda_gpu_cache *c, const place_sc_b *sb,
    const bm_eda_density_desc *dd, int do_val, int do_gather,
    id<MTLBuffer> cx_buf, size_t cx_off, id<MTLBuffer> cy_buf, size_t cy_off,
    id<MTLBuffer> cw_buf, size_t cw_off, id<MTLBuffer> ch_buf, size_t ch_off,
    id<MTLBuffer> fix_buf, size_t fix_off)
{
    const uint32_t nb = dd->mx * dd->my;
    const uint32_t n_bb = div_up_u32(nb, EDA_TG);
    const uint32_t n_cb = div_up_u32(dd->n_cells, EDA_TG);
    uint32_t mask = (fix_buf ? 1u : 0u) | (do_gather ? 2u : 0u);
    eda_dens_p p = {dd->n_cells,
                    dd->mx,
                    dd->my,
                    log2_pow2_u32(dd->mx),
                    log2_pow2_u32(dd->my),
                    dd->mx - 8u,
                    dd->my - 8u,
                    dd->flags,
                    dd->die_w,
                    dd->die_h,
                    dd->die_w / (float)dd->mx,
                    dd->die_h / (float)dd->my,
                    dd->target_density,
                    mask,
                    n_bb,
                    n_cb};
    if (do_val) {
        const uint32_t vn = dd->n_cells > nb ? dd->n_cells : nb;
        [enc setComputePipelineState:c->pso[K_VAL_DENSITY]];
        [enc setBuffer:cx_buf offset:cx_off atIndex:0];
        [enc setBuffer:cy_buf offset:cy_off atIndex:1];
        [enc setBuffer:cw_buf offset:cw_off atIndex:2];
        [enc setBuffer:ch_buf offset:ch_off atIndex:3];
        [enc setBuffer:(fix_buf ? fix_buf : sb->dummy) offset:(fix_buf ? fix_off : 0u) atIndex:4];
        [enc setBuffer:sb->st_buf offset:0u atIndex:5];
        [enc setBytes:&p length:sizeof p atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(vn, EDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];
    }
    [enc setComputePipelineState:c->pso[K_DENS_INIT_RHO]];
    [enc setBuffer:(fix_buf ? fix_buf : sb->dummy) offset:(fix_buf ? fix_off : 0u) atIndex:0];
    [enc setBuffer:sb->grid_slab offset:sb->off_rho atIndex:1];
    [enc setBuffer:sb->st_buf offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_bb, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_DENS_DEPOSIT]];
    [enc setBuffer:cx_buf offset:cx_off atIndex:0];
    [enc setBuffer:cy_buf offset:cy_off atIndex:1];
    [enc setBuffer:cw_buf offset:cw_off atIndex:2];
    [enc setBuffer:ch_buf offset:ch_off atIndex:3];
    [enc setBuffer:sb->grid_slab offset:sb->off_rho atIndex:4];
    [enc setBuffer:sb->aux_slab offset:sb->off_ablk atIndex:5];
    [enc setBuffer:sb->st_buf offset:0u atIndex:6];
    [enc setBytes:&p length:sizeof p atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(n_cb, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    const uint32_t tg_x = dd->mx < EDA_TG ? dd->mx : EDA_TG;
    const uint32_t tg_y = dd->my < EDA_TG ? dd->my : EDA_TG;
    const size_t tgm_x = ((size_t)dd->mx * 3u * 4u + 15u) & ~(size_t)15u;
    const size_t tgm_y = ((size_t)dd->my * 3u * 4u + 15u) & ~(size_t)15u;

    [enc setComputePipelineState:c->pso[K_DCT_ROWS]];
    [enc setBuffer:sb->grid_slab offset:sb->off_rho atIndex:0];
    [enc setBuffer:sb->grid_slab offset:sb->off_ta atIndex:1];
    [enc setBuffer:c->tw_buf offset:0u atIndex:2];
    [enc setBuffer:c->bitrev_buf offset:0u atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setThreadgroupMemoryLength:tgm_x atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(dd->my, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_DCT_COLS_SOLVE]];
    [enc setBuffer:sb->grid_slab offset:sb->off_ta atIndex:0];
    [enc setBuffer:sb->grid_slab offset:sb->off_tb atIndex:1];
    [enc setBuffer:c->tw_buf offset:0u atIndex:2];
    [enc setBuffer:c->bitrev_buf offset:0u atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setThreadgroupMemoryLength:tgm_y atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(dd->mx, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_y, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_IDCT_COLS]];
    [enc setBuffer:sb->grid_slab offset:sb->off_tb atIndex:0];
    [enc setBuffer:sb->grid_slab offset:sb->off_ta atIndex:1];
    [enc setBuffer:c->tw_buf offset:0u atIndex:2];
    [enc setBuffer:c->bitrev_buf offset:0u atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setThreadgroupMemoryLength:tgm_y atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(dd->mx, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_y, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_IDST_COLS]];
    [enc setBuffer:sb->grid_slab offset:sb->off_tb atIndex:0];
    [enc setBuffer:c->tw_buf offset:0u atIndex:1];
    [enc setBuffer:c->bitrev_buf offset:0u atIndex:2];
    [enc setBuffer:sb->st_buf offset:0u atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc setThreadgroupMemoryLength:tgm_y atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(dd->mx, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_y, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_IDCT_ROWS]];
    [enc setBuffer:sb->grid_slab offset:sb->off_ta atIndex:0];
    [enc setBuffer:sb->grid_slab offset:sb->off_phi atIndex:1];
    [enc setBuffer:c->tw_buf offset:0u atIndex:2];
    [enc setBuffer:c->bitrev_buf offset:0u atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setThreadgroupMemoryLength:tgm_x atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(dd->my, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_IDST_ROWS]];
    [enc setBuffer:sb->grid_slab offset:sb->off_ta atIndex:0];
    [enc setBuffer:sb->grid_slab offset:sb->off_ex atIndex:1];
    [enc setBuffer:c->tw_buf offset:0u atIndex:2];
    [enc setBuffer:c->bitrev_buf offset:0u atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setThreadgroupMemoryLength:tgm_x atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(dd->my, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_IDCT_ROWS]];
    [enc setBuffer:sb->grid_slab offset:sb->off_tb atIndex:0];
    [enc setBuffer:sb->grid_slab offset:sb->off_ey atIndex:1];
    [enc setBuffer:c->tw_buf offset:0u atIndex:2];
    [enc setBuffer:c->bitrev_buf offset:0u atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc setThreadgroupMemoryLength:tgm_x atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(dd->my, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_DENS_METRICS_BLK]];
    [enc setBuffer:sb->grid_slab offset:sb->off_rho atIndex:0];
    [enc setBuffer:sb->grid_slab offset:sb->off_phi atIndex:1];
    [enc setBuffer:sb->grid_slab offset:sb->off_ex atIndex:2];
    [enc setBuffer:sb->grid_slab offset:sb->off_ey atIndex:3];
    [enc setBuffer:sb->aux_slab offset:sb->off_bm atIndex:4];
    [enc setBuffer:sb->aux_slab offset:sb->off_bmax atIndex:5];
    [enc setBuffer:sb->st_buf offset:0u atIndex:6];
    [enc setBytes:&p length:sizeof p atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(n_bb, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_DENS_METRICS_TOP]];
    [enc setBuffer:sb->aux_slab offset:sb->off_bm atIndex:0];
    [enc setBuffer:sb->aux_slab offset:sb->off_bmax atIndex:1];
    [enc setBuffer:sb->aux_slab offset:sb->off_ablk atIndex:2];
    [enc setBuffer:sb->aux_slab offset:sb->off_dtot atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    if (do_gather) {
        [enc setComputePipelineState:c->pso[K_DENS_GATHER]];
        [enc setBuffer:cx_buf offset:cx_off atIndex:0];
        [enc setBuffer:cy_buf offset:cy_off atIndex:1];
        [enc setBuffer:cw_buf offset:cw_off atIndex:2];
        [enc setBuffer:ch_buf offset:ch_off atIndex:3];
        [enc setBuffer:sb->grid_slab offset:sb->off_ex atIndex:4];
        [enc setBuffer:sb->grid_slab offset:sb->off_ey atIndex:5];
        [enc setBuffer:sb->fx offset:0u atIndex:6];
        [enc setBuffer:sb->fy offset:0u atIndex:7];
        [enc setBuffer:sb->st_buf offset:0u atIndex:8];
        [enc setBytes:&p length:sizeof p atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(n_cb, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];
    }
}

static void place_encode_core(
    id<MTLComputeCommandEncoder> enc, eda_gpu_cache *c, const place_sc_b *sb,
    const bm_eda_place_desc *desc, id<MTLBuffer> np_buf, size_t np_off,
    id<MTLBuffer> pc_buf, size_t pc_off, id<MTLBuffer> ox_buf, size_t ox_off,
    id<MTLBuffer> oy_buf, size_t oy_off, id<MTLBuffer> nw_buf, size_t nw_off,
    id<MTLBuffer> xi_buf, size_t xi_off, id<MTLBuffer> yi_buf, size_t yi_off,
    id<MTLBuffer> cw_buf, size_t cw_off, id<MTLBuffer> ch_buf, size_t ch_off,
    id<MTLBuffer> fix_buf, size_t fix_off, id<MTLBuffer> xo_buf, size_t xo_off,
    id<MTLBuffer> yo_buf, size_t yo_off, id<MTLBuffer> met_buf, size_t met_off,
    id<MTLBuffer> sum_buf, size_t sum_off)
{
    bm_eda_hpwl_desc hd = {desc->n_cells, desc->n_nets, desc->n_pins,
                           desc->model,   desc->gamma,  0u};
    bm_eda_density_desc dd = {desc->n_cells, desc->mx,
                              desc->my,      desc->die_w,
                              desc->die_h,   desc->target_density,
                              desc->flags};
    hpwl_sc_b hsb = {sb->st_buf, sb->dummy,   sb->wl_nets, sb->wl_lcnt,
                     sb->wl_btot, sb->wl_ltot, sb->wl_ind};
    const uint32_t n_cb = div_up_u32(desc->n_cells, EDA_TG);

    enc_zero_u32(enc, c, sb->st_buf, 0u, 8u);

    // Validate netlist + density inputs once upfront (NONFINITE > RANGE).
    {
        uint32_t mask = (ox_buf ? 1u : 0u) | (oy_buf ? 2u : 0u) |
                        (nw_buf ? 4u : 0u);
        eda_hpwl_p hp = {desc->n_cells, desc->n_nets, desc->n_pins, 0u,
                         desc->n_nets,  (uint32_t)desc->model, desc->gamma,
                         mask,          0u,           0u,           0u, 0u};
        uint32_t vn = desc->n_cells;
        if (desc->n_pins > vn) vn = desc->n_pins;
        if (desc->n_nets > vn) vn = desc->n_nets;
        [enc setComputePipelineState:c->pso[K_VAL_HPWL]];
        [enc setBuffer:np_buf offset:np_off atIndex:0];
        [enc setBuffer:pc_buf offset:pc_off atIndex:1];
        [enc setBuffer:(ox_buf ? ox_buf : sb->dummy) offset:(ox_buf ? ox_off : 0u) atIndex:2];
        [enc setBuffer:(oy_buf ? oy_buf : sb->dummy) offset:(oy_buf ? oy_off : 0u) atIndex:3];
        [enc setBuffer:(nw_buf ? nw_buf : sb->dummy) offset:(nw_buf ? nw_off : 0u) atIndex:4];
        [enc setBuffer:xi_buf offset:xi_off atIndex:5];
        [enc setBuffer:yi_buf offset:yi_off atIndex:6];
        [enc setBuffer:sb->st_buf offset:0u atIndex:7];
        [enc setBytes:&hp length:sizeof hp atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(vn, EDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

        const uint32_t nb = desc->mx * desc->my;
        eda_dens_p dp = {desc->n_cells, desc->mx, desc->my, 0u, 0u, 0u, 0u,
                         desc->flags,   desc->die_w, desc->die_h, 0.0f, 0.0f,
                         desc->target_density, fix_buf ? 1u : 0u, 0u, 0u};
        const uint32_t vd = desc->n_cells > nb ? desc->n_cells : nb;
        [enc setComputePipelineState:c->pso[K_VAL_DENSITY]];
        [enc setBuffer:xi_buf offset:xi_off atIndex:0];
        [enc setBuffer:yi_buf offset:yi_off atIndex:1];
        [enc setBuffer:cw_buf offset:cw_off atIndex:2];
        [enc setBuffer:ch_buf offset:ch_off atIndex:3];
        [enc setBuffer:(fix_buf ? fix_buf : sb->dummy) offset:(fix_buf ? fix_off : 0u) atIndex:4];
        [enc setBuffer:sb->st_buf offset:0u atIndex:5];
        [enc setBytes:&dp length:sizeof dp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(vd, EDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];
    }

    eda_place_p pp = {desc->n_cells,    0u,              n_cb,
                      0u,               desc->die_w,     desc->die_h,
                      desc->init_lambda, desc->lambda_mult, desc->init_step,
                      desc->min_step,   desc->max_step,  0.0f};
    [enc setComputePipelineState:c->pso[K_PLACE_INIT]];
    [enc setBuffer:xi_buf offset:xi_off atIndex:0];
    [enc setBuffer:yi_buf offset:yi_off atIndex:1];
    [enc setBuffer:cw_buf offset:cw_off atIndex:2];
    [enc setBuffer:ch_buf offset:ch_off atIndex:3];
    [enc setBuffer:xo_buf offset:xo_off atIndex:4];
    [enc setBuffer:yo_buf offset:yo_off atIndex:5];
    [enc setBuffer:sb->ux offset:0u atIndex:6];
    [enc setBuffer:sb->uy offset:0u atIndex:7];
    [enc setBuffer:sb->aux_slab offset:sb->off_pstate atIndex:8];
    [enc setBuffer:sb->st_buf offset:0u atIndex:9];
    [enc setBytes:&pp length:sizeof pp atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(n_cb, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    for (uint32_t it = 0u; it < desc->n_iters; it++) {
        pp.iter = it;
        hpwl_encode_core(enc, c, &hsb, &hd, 0u, desc->n_nets, 0, 0, 1, np_buf,
                         np_off, pc_buf, pc_off, ox_buf, ox_off, oy_buf, oy_off,
                         nw_buf, nw_off, sb->ux, 0u, sb->uy, 0u, sb->gx, 0u,
                         sb->gy, 0u, nil, 0u, nil, 0u, sb->aux_slab,
                         sb->off_wltot, nil, 0u);
        place_encode_dens_slab(enc, c, sb, &dd, 0, 1, sb->ux, 0u, sb->uy, 0u,
                               cw_buf, cw_off, ch_buf, ch_off, fix_buf, fix_off);

        [enc setComputePipelineState:c->pso[K_PLACE_COMB]];
        [enc setBuffer:sb->gx offset:0u atIndex:0];
        [enc setBuffer:sb->gy offset:0u atIndex:1];
        [enc setBuffer:sb->fx offset:0u atIndex:2];
        [enc setBuffer:sb->fy offset:0u atIndex:3];
        [enc setBuffer:sb->ux offset:0u atIndex:4];
        [enc setBuffer:sb->uy offset:0u atIndex:5];
        [enc setBuffer:sb->pux offset:0u atIndex:6];
        [enc setBuffer:sb->puy offset:0u atIndex:7];
        [enc setBuffer:sb->pgx offset:0u atIndex:8];
        [enc setBuffer:sb->pgy offset:0u atIndex:9];
        [enc setBuffer:sb->aux_slab offset:sb->off_pstate atIndex:10];
        [enc setBuffer:sb->aux_slab offset:sb->off_nblk atIndex:11];
        [enc setBuffer:sb->st_buf offset:0u atIndex:12];
        [enc setBytes:&pp length:sizeof pp atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(n_cb, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_PLACE_PARAMS]];
        [enc setBuffer:sb->aux_slab offset:sb->off_nblk atIndex:0];
        [enc setBuffer:sb->aux_slab offset:sb->off_wltot atIndex:1];
        [enc setBuffer:sb->aux_slab offset:sb->off_pstate atIndex:2];
        [enc setBuffer:sb->st_buf offset:0u atIndex:3];
        [enc setBytes:&pp length:sizeof pp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_PLACE_UPDATE]];
        [enc setBuffer:xo_buf offset:xo_off atIndex:0];
        [enc setBuffer:yo_buf offset:yo_off atIndex:1];
        [enc setBuffer:sb->ux offset:0u atIndex:2];
        [enc setBuffer:sb->uy offset:0u atIndex:3];
        [enc setBuffer:sb->pux offset:0u atIndex:4];
        [enc setBuffer:sb->puy offset:0u atIndex:5];
        [enc setBuffer:sb->gx offset:0u atIndex:6];
        [enc setBuffer:sb->gy offset:0u atIndex:7];
        [enc setBuffer:sb->pgx offset:0u atIndex:8];
        [enc setBuffer:sb->pgy offset:0u atIndex:9];
        [enc setBuffer:cw_buf offset:cw_off atIndex:10];
        [enc setBuffer:ch_buf offset:ch_off atIndex:11];
        [enc setBuffer:sb->aux_slab offset:sb->off_pstate atIndex:12];
        [enc setBuffer:sb->st_buf offset:0u atIndex:13];
        [enc setBytes:&pp length:sizeof pp atIndex:14];
        [enc dispatchThreadgroups:MTLSizeMake(n_cb, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];
    }

    // Final exact metrics at projected cell_x_out, cell_y_out
    hpwl_encode_core(enc, c, &hsb, &hd, 0u, desc->n_nets, 0, 0, 1, np_buf,
                     np_off, pc_buf, pc_off, ox_buf, ox_off, oy_buf, oy_off,
                     nw_buf, nw_off, xo_buf, xo_off, yo_buf, yo_off, sb->gx, 0u,
                     sb->gy, 0u, nil, 0u, nil, 0u, sb->aux_slab, sb->off_wltot,
                     nil, 0u);
    place_encode_dens_slab(enc, c, sb, &dd, 0, 0, xo_buf, xo_off, yo_buf,
                           yo_off, cw_buf, cw_off, ch_buf, ch_off, fix_buf,
                           fix_off);

    [enc setComputePipelineState:c->pso[K_PLACE_METRICS]];
    [enc setBuffer:sb->aux_slab offset:sb->off_wltot atIndex:0];
    [enc setBuffer:sb->aux_slab offset:sb->off_dtot atIndex:1];
    [enc setBuffer:sb->aux_slab offset:sb->off_pstate atIndex:2];
    [enc setBuffer:met_buf offset:met_off atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    if (sum_buf != nil) {
        eda_sum_p sp = {desc->n_cells, 0u, 0u, 0u};
        enc_summary(enc, c, sb->dummy, xo_buf, xo_off, yo_buf, yo_off, nil, 0u,
                    nil, 0u, sb->st_buf, sum_buf, sum_off, sp);
    }
}

bm_status bm_gpu_eda_place_step_f32_encode(
    bm_gpu_eda *ctx, void *cb_ptr, const bm_eda_place_desc *desc, void *np_ptr,
    size_t np_off, void *pc_ptr, size_t pc_off, void *ox_ptr, size_t ox_off,
    void *oy_ptr, size_t oy_off, void *nw_ptr, size_t nw_off, void *xi_ptr,
    size_t xi_off, void *yi_ptr, size_t yi_off, void *cw_ptr, size_t cw_off,
    void *ch_ptr, size_t ch_off, void *fix_ptr, size_t fix_off, void *xo_ptr,
    size_t xo_off, void *yo_ptr, size_t yo_off, void *met_ptr, size_t met_off,
    void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || !np_ptr || !pc_ptr ||
        !xi_ptr || !yi_ptr || !cw_ptr || !ch_ptr || !xo_ptr || !yo_ptr ||
        !met_ptr) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_eda_place_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> np_buf = (__bridge id<MTLBuffer>)np_ptr;
        id<MTLBuffer> pc_buf = (__bridge id<MTLBuffer>)pc_ptr;
        id<MTLBuffer> ox_buf = (__bridge id<MTLBuffer>)ox_ptr;
        id<MTLBuffer> oy_buf = (__bridge id<MTLBuffer>)oy_ptr;
        id<MTLBuffer> nw_buf = (__bridge id<MTLBuffer>)nw_ptr;
        id<MTLBuffer> xi_buf = (__bridge id<MTLBuffer>)xi_ptr;
        id<MTLBuffer> yi_buf = (__bridge id<MTLBuffer>)yi_ptr;
        id<MTLBuffer> cw_buf = (__bridge id<MTLBuffer>)cw_ptr;
        id<MTLBuffer> ch_buf = (__bridge id<MTLBuffer>)ch_ptr;
        id<MTLBuffer> fix_buf = (__bridge id<MTLBuffer>)fix_ptr;
        id<MTLBuffer> xo_buf = (__bridge id<MTLBuffer>)xo_ptr;
        id<MTLBuffer> yo_buf = (__bridge id<MTLBuffer>)yo_ptr;
        id<MTLBuffer> met_buf = (__bridge id<MTLBuffer>)met_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t nc_b = (uint64_t)desc->n_cells * 4ull;
        const uint64_t nn_b = (uint64_t)desc->n_nets * 4ull;
        const uint64_t np_b = (uint64_t)desc->n_pins * 4ull;
        const uint64_t ptr_b = ((uint64_t)desc->n_nets + 1ull) * 4ull;
        const uint64_t nb_b = (uint64_t)desc->mx * desc->my * 4ull;
        if (!check_range(np_buf, ctx->dev, np_off, ptr_b) ||
            !check_range(pc_buf, ctx->dev, pc_off, np_b) ||
            (ox_buf && !check_range(ox_buf, ctx->dev, ox_off, np_b)) ||
            (oy_buf && !check_range(oy_buf, ctx->dev, oy_off, np_b)) ||
            (nw_buf && !check_range(nw_buf, ctx->dev, nw_off, nn_b)) ||
            !check_range(xi_buf, ctx->dev, xi_off, nc_b) ||
            !check_range(yi_buf, ctx->dev, yi_off, nc_b) ||
            !check_range(cw_buf, ctx->dev, cw_off, nc_b) ||
            !check_range(ch_buf, ctx->dev, ch_off, nc_b) ||
            (fix_buf && !check_range(fix_buf, ctx->dev, fix_off, nb_b)) ||
            !check_range(xo_buf, ctx->dev, xo_off, nc_b) ||
            !check_range(yo_buf, ctx->dev, yo_off, nc_b) ||
            !check_range(met_buf, ctx->dev, met_off, 16ull) ||
            (sum_buf && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const eda_mtl_range outs[4] = {
            {xo_buf, xo_off, nc_b},
            {yo_buf, yo_off, nc_b},
            {met_buf, met_off, 16ull},
            {sum_buf, sum_off, sum_buf ? 16ull : 0ull}};
        const eda_mtl_range ins[10] = {
            {np_buf, np_off, ptr_b},
            {pc_buf, pc_off, np_b},
            {ox_buf, ox_off, ox_buf ? np_b : 0ull},
            {oy_buf, oy_off, oy_buf ? np_b : 0ull},
            {nw_buf, nw_off, nw_buf ? nn_b : 0ull},
            {xi_buf, xi_off, nc_b},
            {yi_buf, yi_off, nc_b},
            {cw_buf, cw_off, nc_b},
            {ch_buf, ch_off, nc_b},
            {fix_buf, fix_off, fix_buf ? nb_b : 0ull}};
        if (check_mtl_overlaps(outs, 4u, ins, 10u)) return BM_ERR_ARG;

        BmEdaScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        place_sc_b sb;
        if (!place_prep_scratch(sc, ctx->dev, desc, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        place_encode_core(enc, lazy_cache_get(ctx), &sb, desc, np_buf, np_off, pc_buf,
                          pc_off, ox_buf, ox_off, oy_buf, oy_off, nw_buf,
                          nw_off, xi_buf, xi_off, yi_buf, yi_off, cw_buf,
                          cw_off, ch_buf, ch_off, fix_buf, fix_off, xo_buf,
                          xo_off, yo_buf, yo_off, met_buf, met_off, sum_buf,
                          sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_eda_place_step_f32(
    bm_gpu_eda *ctx, const bm_eda_place_desc *desc, void *np_ptr, void *pc_ptr,
    void *ox_ptr, void *oy_ptr, void *nw_ptr, void *xi_ptr, void *yi_ptr,
    void *cw_ptr, void *ch_ptr, void *fix_ptr, void *xo_ptr, void *yo_ptr,
    void *met_ptr, const bm_eda_params *params, bm_eda_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || !np_ptr || !pc_ptr || !xi_ptr ||
        !yi_ptr || !cw_ptr || !ch_ptr || !xo_ptr || !yo_ptr || !met_ptr) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_eda_params_check(params);
    if (st != BM_OK) return st;
    st = bm_eda_place_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> np_buf = (__bridge id<MTLBuffer>)np_ptr;
        id<MTLBuffer> pc_buf = (__bridge id<MTLBuffer>)pc_ptr;
        id<MTLBuffer> ox_buf = (__bridge id<MTLBuffer>)ox_ptr;
        id<MTLBuffer> oy_buf = (__bridge id<MTLBuffer>)oy_ptr;
        id<MTLBuffer> nw_buf = (__bridge id<MTLBuffer>)nw_ptr;
        id<MTLBuffer> xi_buf = (__bridge id<MTLBuffer>)xi_ptr;
        id<MTLBuffer> yi_buf = (__bridge id<MTLBuffer>)yi_ptr;
        id<MTLBuffer> cw_buf = (__bridge id<MTLBuffer>)cw_ptr;
        id<MTLBuffer> ch_buf = (__bridge id<MTLBuffer>)ch_ptr;
        id<MTLBuffer> fix_buf = (__bridge id<MTLBuffer>)fix_ptr;
        id<MTLBuffer> xo_buf = (__bridge id<MTLBuffer>)xo_ptr;
        id<MTLBuffer> yo_buf = (__bridge id<MTLBuffer>)yo_ptr;
        id<MTLBuffer> met_buf = (__bridge id<MTLBuffer>)met_ptr;

        const uint64_t nc_b = (uint64_t)desc->n_cells * 4ull;
        const uint64_t nn_b = (uint64_t)desc->n_nets * 4ull;
        const uint64_t np_b = (uint64_t)desc->n_pins * 4ull;
        const uint64_t ptr_b = ((uint64_t)desc->n_nets + 1ull) * 4ull;
        const uint64_t nb_b = (uint64_t)desc->mx * desc->my * 4ull;
        if (!check_range(np_buf, ctx->dev, 0u, ptr_b) ||
            !check_range(pc_buf, ctx->dev, 0u, np_b) ||
            (ox_buf && !check_range(ox_buf, ctx->dev, 0u, np_b)) ||
            (oy_buf && !check_range(oy_buf, ctx->dev, 0u, np_b)) ||
            (nw_buf && !check_range(nw_buf, ctx->dev, 0u, nn_b)) ||
            !check_range(xi_buf, ctx->dev, 0u, nc_b) ||
            !check_range(yi_buf, ctx->dev, 0u, nc_b) ||
            !check_range(cw_buf, ctx->dev, 0u, nc_b) ||
            !check_range(ch_buf, ctx->dev, 0u, nc_b) ||
            (fix_buf && !check_range(fix_buf, ctx->dev, 0u, nb_b)) ||
            !check_range(xo_buf, ctx->dev, 0u, nc_b) ||
            !check_range(yo_buf, ctx->dev, 0u, nc_b) ||
            !check_range(met_buf, ctx->dev, 0u, 16ull)) {
            return BM_ERR_ARG;
        }
        const eda_mtl_range outs[3] = {
            {xo_buf, 0u, nc_b}, {yo_buf, 0u, nc_b}, {met_buf, 0u, 16ull}};
        const eda_mtl_range ins[10] = {
            {np_buf, 0u, ptr_b},
            {pc_buf, 0u, np_b},
            {ox_buf, 0u, ox_buf ? np_b : 0ull},
            {oy_buf, 0u, oy_buf ? np_b : 0ull},
            {nw_buf, 0u, nw_buf ? nn_b : 0ull},
            {xi_buf, 0u, nc_b},
            {yi_buf, 0u, nc_b},
            {cw_buf, 0u, nc_b},
            {ch_buf, 0u, nc_b},
            {fix_buf, 0u, fix_buf ? nb_b : 0ull}};
        if (check_mtl_overlaps(outs, 3u, ins, 10u)) return BM_ERR_ARG;

        const int has_priv =
            is_private_buf(np_buf) || is_private_buf(pc_buf) ||
            is_private_buf(ox_buf) || is_private_buf(oy_buf) ||
            is_private_buf(nw_buf) || is_private_buf(xi_buf) ||
            is_private_buf(yi_buf) || is_private_buf(cw_buf) ||
            is_private_buf(ch_buf) || is_private_buf(fix_buf) ||
            is_private_buf(xo_buf) || is_private_buf(yo_buf) ||
            is_private_buf(met_buf);
        if (has_priv &&
            (ctx->mode == BM_EDA_CPU || ctx->mode == BM_EDA_HETERO)) {
            return BM_ERR_ARG;
        }

        bm_eda_mode eff = ctx->mode;
        if (eff == BM_EDA_AUTO) {
            eff = (!has_priv && desc->n_cells < 2048u &&
                   (uint64_t)desc->mx * desc->my <= 4096ull)
                      ? BM_EDA_CPU
                      : BM_EDA_GPU;
        } else if (eff == BM_EDA_HETERO) {
            eff = BM_EDA_GPU; // Single-CB coupled Nesterov trajectory
        }

        if (eff == BM_EDA_CPU) {
            return bm_cpu_eda_place_step_f32(
                desc, (const uint32_t *)np_buf.contents,
                (const uint32_t *)pc_buf.contents,
                ox_buf ? (const float *)ox_buf.contents : NULL,
                oy_buf ? (const float *)oy_buf.contents : NULL,
                nw_buf ? (const float *)nw_buf.contents : NULL,
                (const float *)xi_buf.contents, (const float *)yi_buf.contents,
                (const float *)cw_buf.contents, (const float *)ch_buf.contents,
                fix_buf ? (const float *)fix_buf.contents : NULL,
                (float *)xo_buf.contents, (float *)yo_buf.contents,
                (float *)met_buf.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        place_sc_b sb;
        if (!place_prep_scratch(ctx->sync_sc, ctx->dev, desc, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> sum_sc =
            info ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull) : nil;
        id<MTLCommandBuffer> cb =
            (!info || sum_sc) ? [ctx->queue commandBuffer] : nil;
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        place_encode_core(enc, lazy_cache_get(ctx), &sb, desc, np_buf, 0u, pc_buf, 0u,
                          ox_buf, 0u, oy_buf, 0u, nw_buf, 0u, xi_buf, 0u,
                          yi_buf, 0u, cw_buf, 0u, ch_buf, 0u, fix_buf, 0u,
                          xo_buf, 0u, yo_buf, 0u, met_buf, 0u, sum_sc, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        const uint32_t *stp = (const uint32_t *)sb.st_buf.contents;
        if (st == BM_OK) st = flags_status(stp[0]);
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            info->gpu_items = (uint64_t)desc->n_cells * desc->n_iters;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
            info->total_hpwl = (double)bits_to_f32(stp[4]);
            info->total_smooth_wl = (double)bits_to_f32(stp[5]);
            info->overflow_ratio = (double)bits_to_f32(stp[6]);
            info->elec_energy = (double)bits_to_f32(stp[7]);
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Pillar 4: Parallel Optimal Row Legalization (Abacus)
// ---------------------------------------------------------------------------

typedef struct leg_sc_b {
    id<MTLBuffer> st_buf, dummy, cl_buf, row_tot;
} leg_sc_b;

static int leg_prep_scratch(BmEdaScratch *sc, id<MTLDevice> dev, uint32_t n_rows,
                            uint32_t n_cells, float site_width, leg_sc_b *out)
{
    const uint64_t cl_b = (uint64_t)n_cells * (site_width > 0.0f ? 40ull : 24ull);
    const uint64_t rt_b = (uint64_t)n_rows * 16ull;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, cl_b) || !scratch_add(&tot, rt_b)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    out->cl_buf = ensure_priv(sc, dev, SC_P_0, cl_b);
    out->row_tot = ensure_priv(sc, dev, SC_P_1, rt_b);
    return out->st_buf && out->dummy && out->cl_buf && out->row_tot;
}

static void leg_encode_core(
    id<MTLComputeCommandEncoder> enc, eda_gpu_cache *c, const leg_sc_b *sb,
    const bm_eda_legalize_desc *desc, uint32_t row_lo, uint32_t row_hi,
    int do_val, id<MTLBuffer> rp_buf, size_t rp_off, id<MTLBuffer> rb_buf,
    size_t rb_off, id<MTLBuffer> xi_buf, size_t xi_off, id<MTLBuffer> cw_buf,
    size_t cw_off, id<MTLBuffer> cwt_buf, size_t cwt_off, id<MTLBuffer> xo_buf,
    size_t xo_off, id<MTLBuffer> tot_buf, size_t tot_off, id<MTLBuffer> sum_buf,
    size_t sum_off)
{
    const uint32_t nr = row_hi - row_lo;
    const uint32_t mask = (rb_buf ? 1u : 0u) | (cwt_buf ? 2u : 0u);
    const uint32_t val_chi = (do_val > 1) ? (uint32_t)do_val : 0u;
    eda_leg_p p = {desc->n_rows, desc->n_cells, row_lo,          row_hi,
                   desc->x_min,  desc->x_max,   desc->site_width, mask,
                   0u,           val_chi,       0u,              0u};

    enc_zero_u32(enc, c, sb->st_buf, 0u, 8u);
    if (do_val) {
        const uint32_t vc = (val_chi != 0u) ? val_chi : desc->n_cells;
        const uint32_t vn = vc > nr ? vc : nr;
        [enc setComputePipelineState:c->pso[K_VAL_LEG]];
        [enc setBuffer:rp_buf offset:rp_off atIndex:0];
        [enc setBuffer:(rb_buf ? rb_buf : sb->dummy) offset:(rb_buf ? rb_off : 0u) atIndex:1];
        [enc setBuffer:xi_buf offset:xi_off atIndex:2];
        [enc setBuffer:cw_buf offset:cw_off atIndex:3];
        [enc setBuffer:(cwt_buf ? cwt_buf : sb->dummy) offset:(cwt_buf ? cwt_off : 0u) atIndex:4];
        [enc setBuffer:sb->st_buf offset:0u atIndex:5];
        [enc setBytes:&p length:sizeof p atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(vn, EDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];
    }

    if (desc->site_width == 0.0f) {
        [enc setComputePipelineState:c->pso[K_LEG_PAVA]];
        [enc setBuffer:rp_buf offset:rp_off atIndex:0];
        [enc setBuffer:(rb_buf ? rb_buf : sb->dummy) offset:(rb_buf ? rb_off : 0u) atIndex:1];
        [enc setBuffer:xi_buf offset:xi_off atIndex:2];
        [enc setBuffer:cw_buf offset:cw_off atIndex:3];
        [enc setBuffer:(cwt_buf ? cwt_buf : sb->dummy) offset:(cwt_buf ? cwt_off : 0u) atIndex:4];
        [enc setBuffer:xo_buf offset:xo_off atIndex:5];
        [enc setBuffer:sb->cl_buf offset:0u atIndex:6];
        [enc setBuffer:sb->row_tot offset:0u atIndex:7];
        [enc setBuffer:sb->st_buf offset:0u atIndex:8];
        [enc setBytes:&p length:sizeof p atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(nr, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso[K_LEG_SITE]];
        [enc setBuffer:rp_buf offset:rp_off atIndex:0];
        [enc setBuffer:(rb_buf ? rb_buf : sb->dummy) offset:(rb_buf ? rb_off : 0u) atIndex:1];
        [enc setBuffer:xi_buf offset:xi_off atIndex:2];
        [enc setBuffer:cw_buf offset:cw_off atIndex:3];
        [enc setBuffer:(cwt_buf ? cwt_buf : sb->dummy) offset:(cwt_buf ? cwt_off : 0u) atIndex:4];
        [enc setBuffer:xo_buf offset:xo_off atIndex:5];
        [enc setBuffer:sb->cl_buf offset:0u atIndex:6];
        [enc setBuffer:sb->row_tot offset:0u atIndex:7];
        [enc setBuffer:sb->st_buf offset:0u atIndex:8];
        [enc setBytes:&p length:sizeof p atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(nr, 64u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    [enc setComputePipelineState:c->pso[K_LEG_REDUCE]];
    [enc setBuffer:sb->row_tot offset:0u atIndex:0];
    [enc setBuffer:(tot_buf ? tot_buf : sb->dummy) offset:(tot_buf ? tot_off : 0u) atIndex:1];
    [enc setBuffer:sb->st_buf offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    if (sum_buf != nil) {
        eda_sum_p sp = {desc->n_cells, 0u, 1u, 0u};
        enc_summary(enc, c, sb->dummy, xo_buf, xo_off, nil, 0u, nil, 0u, nil,
                    0u, sb->st_buf, sum_buf, sum_off, sp);
    }
}

bm_status bm_gpu_eda_legalize_rows_f32_encode(
    bm_gpu_eda *ctx, void *cb_ptr, const bm_eda_legalize_desc *desc,
    void *rp_ptr, size_t rp_off, void *rb_ptr, size_t rb_off, void *xi_ptr,
    size_t xi_off, void *cw_ptr, size_t cw_off, void *cwt_ptr, size_t cwt_off,
    void *xo_ptr, size_t xo_off, void *tot_ptr, size_t tot_off, void *sum_ptr,
    size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || !rp_ptr || !xi_ptr ||
        !cw_ptr || !xo_ptr || !tot_ptr) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_eda_legalize_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> rp_buf = (__bridge id<MTLBuffer>)rp_ptr;
        id<MTLBuffer> rb_buf = (__bridge id<MTLBuffer>)rb_ptr;
        id<MTLBuffer> xi_buf = (__bridge id<MTLBuffer>)xi_ptr;
        id<MTLBuffer> cw_buf = (__bridge id<MTLBuffer>)cw_ptr;
        id<MTLBuffer> cwt_buf = (__bridge id<MTLBuffer>)cwt_ptr;
        id<MTLBuffer> xo_buf = (__bridge id<MTLBuffer>)xo_ptr;
        id<MTLBuffer> tot_buf = (__bridge id<MTLBuffer>)tot_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t nc_b = (uint64_t)desc->n_cells * 4ull;
        const uint64_t rp_b = ((uint64_t)desc->n_rows + 1ull) * 4ull;
        const uint64_t rb_b = (uint64_t)desc->n_rows * 8ull;
        if (!check_range(rp_buf, ctx->dev, rp_off, rp_b) ||
            (rb_buf && !check_range(rb_buf, ctx->dev, rb_off, rb_b)) ||
            !check_range(xi_buf, ctx->dev, xi_off, nc_b) ||
            !check_range(cw_buf, ctx->dev, cw_off, nc_b) ||
            (cwt_buf && !check_range(cwt_buf, ctx->dev, cwt_off, nc_b)) ||
            !check_range(xo_buf, ctx->dev, xo_off, nc_b) ||
            !check_range(tot_buf, ctx->dev, tot_off, 12ull) ||
            (sum_buf && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const eda_mtl_range outs[3] = {
            {xo_buf, xo_off, nc_b},
            {tot_buf, tot_off, 12ull},
            {sum_buf, sum_off, sum_buf ? 16ull : 0ull}};
        const eda_mtl_range ins[5] = {
            {rp_buf, rp_off, rp_b},
            {rb_buf, rb_off, rb_buf ? rb_b : 0ull},
            {xi_buf, xi_off, nc_b},
            {cw_buf, cw_off, nc_b},
            {cwt_buf, cwt_off, cwt_buf ? nc_b : 0ull}};
        if (check_mtl_overlaps(outs, 3u, ins, 5u)) return BM_ERR_ARG;

        BmEdaScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        leg_sc_b sb;
        if (!leg_prep_scratch(sc, ctx->dev, desc->n_rows, desc->n_cells,
                              desc->site_width, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        leg_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_rows, 1, rp_buf,
                        rp_off, rb_buf, rb_off, xi_buf, xi_off, cw_buf, cw_off,
                        cwt_buf, cwt_off, xo_buf, xo_off, tot_buf, tot_off,
                        sum_buf, sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

// Finds row r in [1, n_rows - 1] closest to frac * n_cells whose cell_x_out
// boundary row_ptr[r] * 4 is strictly 128B aligned; returns 0 if none exists.
static uint32_t choose_legalize_row_split(const uint32_t *row_ptr,
                                          uint32_t n_rows, uint32_t n_cells,
                                          double frac)
{
    if (n_rows < 2u || frac <= 0.0 || frac >= 1.0) return 0u;
    const double target = frac * (double)n_cells;
    uint32_t best_r = 0u;
    double best_d = DBL_MAX;
    for (uint32_t r = 1u; r < n_rows; r++) {
        const uint32_t c = row_ptr[r];
        if (c == 0u || c >= n_cells) continue;
        if (((uint64_t)c * 4ull & 127ull) != 0ull) continue;
        const double d = fabs((double)c - target);
        if (d < best_d) {
            best_d = d;
            best_r = r;
        }
    }
    return best_r;
}

bm_status bm_gpu_eda_legalize_rows_f32(
    bm_gpu_eda *ctx, const bm_eda_legalize_desc *desc, void *rp_ptr,
    void *rb_ptr, void *xi_ptr, void *cw_ptr, void *cwt_ptr, void *xo_ptr,
    void *tot_ptr, const bm_eda_params *params, bm_eda_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || !rp_ptr || !xi_ptr || !cw_ptr ||
        !xo_ptr || !tot_ptr) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_eda_params_check(params);
    if (st != BM_OK) return st;
    st = bm_eda_legalize_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> rp_buf = (__bridge id<MTLBuffer>)rp_ptr;
        id<MTLBuffer> rb_buf = (__bridge id<MTLBuffer>)rb_ptr;
        id<MTLBuffer> xi_buf = (__bridge id<MTLBuffer>)xi_ptr;
        id<MTLBuffer> cw_buf = (__bridge id<MTLBuffer>)cw_ptr;
        id<MTLBuffer> cwt_buf = (__bridge id<MTLBuffer>)cwt_ptr;
        id<MTLBuffer> xo_buf = (__bridge id<MTLBuffer>)xo_ptr;
        id<MTLBuffer> tot_buf = (__bridge id<MTLBuffer>)tot_ptr;

        const uint64_t nc_b = (uint64_t)desc->n_cells * 4ull;
        const uint64_t rp_b = ((uint64_t)desc->n_rows + 1ull) * 4ull;
        const uint64_t rb_b = (uint64_t)desc->n_rows * 8ull;
        if (!check_range(rp_buf, ctx->dev, 0u, rp_b) ||
            (rb_buf && !check_range(rb_buf, ctx->dev, 0u, rb_b)) ||
            !check_range(xi_buf, ctx->dev, 0u, nc_b) ||
            !check_range(cw_buf, ctx->dev, 0u, nc_b) ||
            (cwt_buf && !check_range(cwt_buf, ctx->dev, 0u, nc_b)) ||
            !check_range(xo_buf, ctx->dev, 0u, nc_b) ||
            !check_range(tot_buf, ctx->dev, 0u, 12ull)) {
            return BM_ERR_ARG;
        }
        const eda_mtl_range outs[2] = {{xo_buf, 0u, nc_b},
                                       {tot_buf, 0u, 12ull}};
        const eda_mtl_range ins[5] = {
            {rp_buf, 0u, rp_b},
            {rb_buf, 0u, rb_buf ? rb_b : 0ull},
            {xi_buf, 0u, nc_b},
            {cw_buf, 0u, nc_b},
            {cwt_buf, 0u, cwt_buf ? nc_b : 0ull}};
        if (check_mtl_overlaps(outs, 2u, ins, 5u)) return BM_ERR_ARG;

        const int has_priv =
            is_private_buf(rp_buf) || is_private_buf(rb_buf) ||
            is_private_buf(xi_buf) || is_private_buf(cw_buf) ||
            is_private_buf(cwt_buf) || is_private_buf(xo_buf) ||
            is_private_buf(tot_buf);
        if (has_priv &&
            (ctx->mode == BM_EDA_CPU || ctx->mode == BM_EDA_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)desc->n_cells * 32ull;
        const uint32_t nt = resolve_threads(params, work);
        bm_eda_mode eff = ctx->mode;
        if (eff == BM_EDA_AUTO) {
            eff = (!has_priv && desc->n_cells < 16384u) ? BM_EDA_CPU : BM_EDA_GPU;
        }

        if (eff == BM_EDA_CPU) {
            return bm_cpu_eda_legalize_rows_f32(
                desc, (const uint32_t *)rp_buf.contents,
                rb_buf ? (const float *)rb_buf.contents : NULL,
                (const float *)xi_buf.contents, (const float *)cw_buf.contents,
                cwt_buf ? (const float *)cwt_buf.contents : NULL,
                (float *)xo_buf.contents, (float *)tot_buf.contents, params,
                info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_EDA_HETERO) {
            const uint32_t *rp_p = (const uint32_t *)rp_buf.contents;
            const float *rb_p = rb_buf ? (const float *)rb_buf.contents : NULL;
            const float *xi_p = (const float *)xi_buf.contents;
            const float *cw_p = (const float *)cw_buf.contents;
            const float *cwt_p = cwt_buf ? (const float *)cwt_buf.contents : NULL;
            const uint64_t key = mix_key(
                EDA_OP_LEG, ((uint64_t)desc->n_rows << 32) | desc->n_cells,
                desc->site_width > 0.0f ? 1ull : 0ull, (uint64_t)nt);
            const int cal_wait = hetero_want_cal_wait(ctx, EDA_OP_LEG, key);
            double frac = 0.0;
            const int path = hetero_select_path(ctx, EDA_OP_LEG, key, &frac);

            if (path == 1) {
                const uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_eda_legalize_rows_f32(
                    desc, rp_p, rb_p, xi_p, cw_p, cwt_p,
                    (float *)xo_buf.contents, (float *)tot_buf.contents, params,
                    info);
                const uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, EDA_OP_LEG, key, (double)work,
                                           t1 - t0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            // Quick O(n_rows) row_ptr CSR monotonicity check before split.
            if (path != 2) {
                int rp_bad = (rp_p[0] != 0u || rp_p[desc->n_rows] != desc->n_cells);
                for (uint32_t r = 0u; !rp_bad && r < desc->n_rows; r++) {
                    if (rp_p[r] > rp_p[r + 1u]) rp_bad = 1;
                }
                if (rp_bad) {
                    st = bm_eda_validate_legalize(desc, rp_p, rb_p, xi_p, cw_p,
                                                  cwt_p);
                    pthread_mutex_unlock(&ctx->lock);
                    return st != BM_OK ? st : BM_ERR_RANGE;
                }
            }

            const uint32_t split_r =
                (path == 2) ? 0u
                            : choose_legalize_row_split(rp_p, desc->n_rows,
                                                        desc->n_cells, frac);
            if (split_r == 0u) {
                // Clean GPU-only fallback when GPU-alone probe or no 128B row boundary
                leg_sc_b sb;
                if (!leg_prep_scratch(ctx->sync_sc, ctx->dev, desc->n_rows,
                                      desc->n_cells, desc->site_width, &sb)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                id<MTLBuffer> sum_sc =
                    info ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull)
                         : nil;
                id<MTLCommandBuffer> cb =
                    (!info || sum_sc) ? [ctx->queue commandBuffer] : nil;
                id<MTLComputeCommandEncoder> enc =
                    cb ? [cb computeCommandEncoder] : nil;
                if (enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                leg_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_rows, 1,
                                rp_buf, 0u, rb_buf, 0u, xi_buf, 0u, cw_buf, 0u,
                                cwt_buf, 0u, xo_buf, 0u, tot_buf, 0u, sum_sc,
                                0u);
                [enc endEncoding];
                const uint64_t tw0 = bm_cpu_now_ns();
                double gns = 0.0;
                st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
                const uint64_t tw1 = bm_cpu_now_ns();
                const uint32_t *stp = (const uint32_t *)sb.st_buf.contents;
                if (st == BM_OK) st = flags_status(stp[0]);
                if (st == BM_OK) {
                    hetero_record_gpu_only(ctx, EDA_OP_LEG, key, (double)work,
                                           tw1 - tw0);
                    if (info != NULL) {
                        const float *sm = (const float *)sum_sc.contents;
                        info->gpu_items = desc->n_rows;
                        info->gpu_ns = gns;
                        info->output_rms = (double)sm[0];
                        info->output_peak = (double)sm[1];
                        info->total_disp = (double)bits_to_f32(stp[4]) +
                                           (double)bits_to_f32(stp[5]);
                        info->max_disp = (double)bits_to_f32(stp[7]);
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            // Concurrent 128B-disjoint HETERO split: GPU validates & computes
            // [0, split_r), CPU validates & computes [split_r, n_rows).
            leg_sc_b sb;
            if (!leg_prep_scratch(ctx->sync_sc, ctx->dev, split_r,
                                  desc->n_cells, desc->site_width, &sb)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            const int g_val = rp_p[split_r] > 1u ? (int)rp_p[split_r] : 1;
            leg_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, split_r, g_val,
                            rp_buf, 0u, rb_buf, 0u, xi_buf, 0u, cw_buf, 0u,
                            cwt_buf, 0u, xo_buf, 0u, nil, 0u, nil, 0u);
            [enc endEncoding];

            const uint64_t tw0 = bm_cpu_now_ns();
            const int need_ts = cal_wait || (info != NULL);
            const uint64_t sig = need_ts ? 0ull : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];

            const uint64_t ct0 = bm_cpu_now_ns();
            double c_l1 = 0.0, c_qd = 0.0, c_md = 0.0;
            bm_status cst = bm_eda_cpu_legalize_range(
                desc, rp_p, rb_p, xi_p, cw_p, cwt_p, split_r, desc->n_rows, 1,
                (float *)xo_buf.contents, &c_l1, &c_qd, &c_md, nt);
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
            const uint32_t *stp = (const uint32_t *)sb.st_buf.contents;
            if (gst == BM_OK) gst = flags_status(stp[0]);
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            st = merge_err(gst, cst);
            if (st == BM_OK) {
                const double g_l1 = (double)bits_to_f32(stp[4]) +
                                    (double)bits_to_f32(stp[5]);
                const double g_qd = (double)bits_to_f32(stp[6]);
                const double g_md = (double)bits_to_f32(stp[7]);
                const double tl1 = g_l1 + c_l1;
                const double tqd = g_qd + c_qd;
                const double tmd = g_md > c_md ? g_md : c_md;
                float *tp = (float *)tot_buf.contents;
                tp[0] = (float)tl1;
                tp[1] = (float)tqd;
                tp[2] = (float)tmd;
                if (!isfinite(tp[0]) || !isfinite(tp[1]) || !isfinite(tp[2])) {
                    st = BM_ERR_NONFINITE;
                } else {
                    hetero_record_split(ctx, EDA_OP_LEG, key, (double)work,
                                        rp_p[split_r], desc->n_cells,
                                        (uint64_t)gns, cpu_ns, wall_ns, need_ts);
                    if (info != NULL) {
                        info->gpu_items = split_r;
                        info->cpu_items = desc->n_rows - split_r;
                        info->gpu_ns = gns;
                        info->total_disp = tl1;
                        info->max_disp = tmd;
                        host_vec_stats((const float *)xo_buf.contents,
                                       desc->n_cells, &info->output_rms,
                                       &info->output_peak);
                    }
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        // Pure GPU path
        leg_sc_b sb;
        if (!leg_prep_scratch(ctx->sync_sc, ctx->dev, desc->n_rows,
                              desc->n_cells, desc->site_width, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> sum_sc =
            info ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull) : nil;
        id<MTLCommandBuffer> cb =
            (!info || sum_sc) ? [ctx->queue commandBuffer] : nil;
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        leg_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_rows, 1, rp_buf,
                        0u, rb_buf, 0u, xi_buf, 0u, cw_buf, 0u, cwt_buf, 0u,
                        xo_buf, 0u, tot_buf, 0u, sum_sc, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        const uint32_t *stp = (const uint32_t *)sb.st_buf.contents;
        if (st == BM_OK) st = flags_status(stp[0]);
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            info->gpu_items = desc->n_rows;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
            info->total_disp =
                (double)bits_to_f32(stp[4]) + (double)bits_to_f32(stp[5]);
            info->max_disp = (double)bits_to_f32(stp[7]);
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Pillar 5: Multi-Corner Levelized Static Timing Analysis (STA)
// ---------------------------------------------------------------------------

typedef struct sta_sc_b {
    id<MTLBuffer> st_buf, dummy, aux_cm, pin_lvl, ind_buf;
    id<MTLBuffer> al_loc, ae_loc, rl_loc, re_loc;
} sta_sc_b;

static int sta_prep_scratch(BmEdaScratch *sc, id<MTLDevice> dev,
                            const bm_eda_sta_desc *desc, int need_al,
                            int need_ae, int need_rl, int need_re,
                            int need_aux_cm, sta_sc_b *out)
{
    const uint64_t nc_pad = ((uint64_t)desc->n_corners + 3ull) & ~3ull;
    const uint64_t ncp_b = nc_pad * desc->n_pins * 4ull;
    const uint64_t pl_b = (uint64_t)desc->n_pins * 4ull;
    const uint64_t ind_b = (uint64_t)desc->n_levels * 12ull;
    const uint64_t acm_b = (uint64_t)desc->n_corners * 16ull;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        (need_aux_cm && !scratch_add(&tot, acm_b)) ||
        !scratch_add(&tot, pl_b) || !scratch_add(&tot, ind_b) ||
        (need_al && !scratch_add(&tot, ncp_b)) ||
        (need_ae && !scratch_add(&tot, ncp_b)) ||
        (need_rl && !scratch_add(&tot, ncp_b)) ||
        (need_re && !scratch_add(&tot, ncp_b))) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    out->aux_cm = need_aux_cm ? ensure_sh(sc, dev, SC_S_AUX, acm_b) : nil;
    out->pin_lvl = ensure_priv(sc, dev, SC_P_0, pl_b);
    out->ind_buf = ensure_priv(sc, dev, SC_P_1, ind_b);
    out->al_loc = need_al ? ensure_priv(sc, dev, SC_P_2, ncp_b) : nil;
    out->ae_loc = need_ae ? ensure_priv(sc, dev, SC_P_3, ncp_b) : nil;
    out->rl_loc = need_rl ? ensure_priv(sc, dev, SC_P_4, ncp_b) : nil;
    out->re_loc = need_re ? ensure_priv(sc, dev, SC_P_5, ncp_b) : nil;
    return out->st_buf && out->dummy && (!need_aux_cm || out->aux_cm) &&
           out->pin_lvl && out->ind_buf && (!need_al || out->al_loc) &&
           (!need_ae || out->ae_loc) && (!need_rl || out->rl_loc) &&
           (!need_re || out->re_loc);
}

static void sta_encode_core(
    id<MTLComputeCommandEncoder> enc, eda_gpu_cache *c, const sta_sc_b *sb,
    const bm_eda_sta_desc *desc, uint32_t c_lo, uint32_t c_hi, int do_val,
    id<MTLBuffer> lp_buf, size_t lp_off, id<MTLBuffer> lpin_buf,
    size_t lpin_off, id<MTLBuffer> ip_buf, size_t ip_off, id<MTLBuffer> is_buf,
    size_t is_off, id<MTLBuffer> op_buf, size_t op_off, id<MTLBuffer> od_buf,
    size_t od_off, id<MTLBuffer> oe_buf, size_t oe_off, id<MTLBuffer> arcs_buf,
    size_t arcs_off, id<MTLBuffer> crn_buf, size_t crn_off,
    id<MTLBuffer> slew_buf, size_t slew_off, id<MTLBuffer> pil_buf,
    size_t pil_off, id<MTLBuffer> pie_buf, size_t pie_off,
    id<MTLBuffer> por_buf, size_t por_off, id<MTLBuffer> poh_buf,
    size_t poh_off, id<MTLBuffer> al_buf, size_t al_off, id<MTLBuffer> ae_buf,
    size_t ae_off, id<MTLBuffer> rl_buf, size_t rl_off, id<MTLBuffer> re_buf,
    size_t re_off, id<MTLBuffer> ss_buf, size_t ss_off, id<MTLBuffer> sh_buf,
    size_t sh_off, id<MTLBuffer> cm_buf, size_t cm_off, id<MTLBuffer> sum_buf,
    size_t sum_off)
{
    uint32_t mask = (slew_buf ? 1u : 0u) | (pil_buf ? 2u : 0u) |
                    (pie_buf ? 4u : 0u) | (por_buf ? 8u : 0u) |
                    (poh_buf ? 16u : 0u) |
                    ((al_buf == nil && ae_buf == nil) ? 32u : 0u) |
                    ((rl_buf == nil && re_buf == nil) ? 64u : 0u);
    eda_sta_p p = {desc->n_pins, desc->n_edges, desc->n_levels, desc->n_corners,
                   c_lo,         c_hi,          0u,             0u,
                   mask,         0u,            0u,             0u};

    id<MTLBuffer> al_u = al_buf ? al_buf : sb->al_loc;
    const size_t al_uo = al_buf ? al_off : 0u;
    id<MTLBuffer> ae_u = ae_buf ? ae_buf : sb->ae_loc;
    const size_t ae_uo = ae_buf ? ae_off : 0u;
    id<MTLBuffer> rl_u = rl_buf ? rl_buf : sb->rl_loc;
    const size_t rl_uo = rl_buf ? rl_off : 0u;
    id<MTLBuffer> re_u = re_buf ? re_buf : sb->re_loc;
    const size_t re_uo = re_buf ? re_off : 0u;

    enc_zero_u32(enc, c, sb->st_buf, 0u, 8u);
    if (do_val) {
        enc_fill_u32(enc, c, sb->pin_lvl, desc->n_pins, 0xFFFFFFFFu);
        uint32_t vn = desc->n_pins;
        if (desc->n_edges > vn) vn = desc->n_edges;
        if (desc->n_corners > vn) vn = desc->n_corners;
        if (desc->n_levels > vn) vn = desc->n_levels;
        [enc setComputePipelineState:c->pso[K_VAL_STA_DATA]];
        [enc setBuffer:lp_buf offset:lp_off atIndex:0];
        [enc setBuffer:lpin_buf offset:lpin_off atIndex:1];
        [enc setBuffer:ip_buf offset:ip_off atIndex:2];
        [enc setBuffer:op_buf offset:op_off atIndex:3];
        [enc setBuffer:(arcs_buf ? arcs_buf : sb->dummy) offset:(arcs_buf ? arcs_off : 0u) atIndex:4];
        [enc setBuffer:crn_buf offset:crn_off atIndex:5];
        [enc setBuffer:(slew_buf ? slew_buf : sb->dummy) offset:(slew_buf ? slew_off : 0u) atIndex:6];
        [enc setBuffer:(pil_buf ? pil_buf : sb->dummy) offset:(pil_buf ? pil_off : 0u) atIndex:7];
        [enc setBuffer:(pie_buf ? pie_buf : sb->dummy) offset:(pie_buf ? pie_off : 0u) atIndex:8];
        [enc setBuffer:(por_buf ? por_buf : sb->dummy) offset:(por_buf ? por_off : 0u) atIndex:9];
        [enc setBuffer:(poh_buf ? poh_buf : sb->dummy) offset:(poh_buf ? poh_off : 0u) atIndex:10];
        [enc setBuffer:sb->pin_lvl offset:0u atIndex:11];
        [enc setBuffer:sb->st_buf offset:0u atIndex:12];
        [enc setBytes:&p length:sizeof p atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(vn, EDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_VAL_STA_DAG]];
        [enc setBuffer:ip_buf offset:ip_off atIndex:0];
        [enc setBuffer:(is_buf ? is_buf : sb->dummy) offset:(is_buf ? is_off : 0u) atIndex:1];
        [enc setBuffer:op_buf offset:op_off atIndex:2];
        [enc setBuffer:(od_buf ? od_buf : sb->dummy) offset:(od_buf ? od_off : 0u) atIndex:3];
        [enc setBuffer:(oe_buf ? oe_buf : sb->dummy) offset:(oe_buf ? oe_off : 0u) atIndex:4];
        [enc setBuffer:sb->pin_lvl offset:0u atIndex:5];
        [enc setBuffer:sb->st_buf offset:0u atIndex:6];
        [enc setBytes:&p length:sizeof p atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(desc->n_pins, EDA_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];
    }

    [enc setComputePipelineState:c->pso[K_STA_PREP_IND]];
    [enc setBuffer:lp_buf offset:lp_off atIndex:0];
    [enc setBuffer:sb->ind_buf offset:0u atIndex:1];
    [enc setBuffer:sb->st_buf offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(desc->n_levels, EDA_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    // Forward levels 0 .. n_levels - 1
    [enc setComputePipelineState:c->pso[K_STA_FWD]];
    [enc setBuffer:lp_buf offset:lp_off atIndex:0];
    [enc setBuffer:lpin_buf offset:lpin_off atIndex:1];
    [enc setBuffer:ip_buf offset:ip_off atIndex:2];
    [enc setBuffer:(is_buf ? is_buf : sb->dummy) offset:(is_buf ? is_off : 0u) atIndex:3];
    [enc setBuffer:(arcs_buf ? arcs_buf : sb->dummy) offset:(arcs_buf ? arcs_off : 0u) atIndex:4];
    [enc setBuffer:crn_buf offset:crn_off atIndex:5];
    [enc setBuffer:(slew_buf ? slew_buf : sb->dummy) offset:(slew_buf ? slew_off : 0u) atIndex:6];
    [enc setBuffer:(pil_buf ? pil_buf : sb->dummy) offset:(pil_buf ? pil_off : 0u) atIndex:7];
    [enc setBuffer:(pie_buf ? pie_buf : sb->dummy) offset:(pie_buf ? pie_off : 0u) atIndex:8];
    [enc setBuffer:al_u offset:al_uo atIndex:9];
    [enc setBuffer:ae_u offset:ae_uo atIndex:10];
    [enc setBuffer:sb->st_buf offset:0u atIndex:11];
    for (uint32_t l = 0u; l < desc->n_levels; l++) {
        p.lvl_k0 = l;
        [enc setBytes:&p length:sizeof p atIndex:12];
        [enc dispatchThreadgroupsWithIndirectBuffer:sb->ind_buf
                               indirectBufferOffset:(size_t)l * 12u
                              threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];
    }

    // Backward levels n_levels - 1 .. 0
    [enc setComputePipelineState:c->pso[K_STA_BWD]];
    [enc setBuffer:lp_buf offset:lp_off atIndex:0];
    [enc setBuffer:lpin_buf offset:lpin_off atIndex:1];
    [enc setBuffer:op_buf offset:op_off atIndex:2];
    [enc setBuffer:(od_buf ? od_buf : sb->dummy) offset:(od_buf ? od_off : 0u) atIndex:3];
    [enc setBuffer:(oe_buf ? oe_buf : sb->dummy) offset:(oe_buf ? oe_off : 0u) atIndex:4];
    [enc setBuffer:(arcs_buf ? arcs_buf : sb->dummy) offset:(arcs_buf ? arcs_off : 0u) atIndex:5];
    [enc setBuffer:crn_buf offset:crn_off atIndex:6];
    [enc setBuffer:(slew_buf ? slew_buf : sb->dummy) offset:(slew_buf ? slew_off : 0u) atIndex:7];
    [enc setBuffer:(por_buf ? por_buf : sb->dummy) offset:(por_buf ? por_off : 0u) atIndex:8];
    [enc setBuffer:(poh_buf ? poh_buf : sb->dummy) offset:(poh_buf ? poh_off : 0u) atIndex:9];
    [enc setBuffer:al_u offset:al_uo atIndex:10];
    [enc setBuffer:ae_u offset:ae_uo atIndex:11];
    [enc setBuffer:rl_u offset:rl_uo atIndex:12];
    [enc setBuffer:re_u offset:re_uo atIndex:13];
    [enc setBuffer:ss_buf offset:ss_off atIndex:14];
    [enc setBuffer:sh_buf offset:sh_off atIndex:15];
    [enc setBuffer:sb->st_buf offset:0u atIndex:16];
    for (uint32_t l = desc->n_levels; l > 0u; l--) {
        p.lvl_k0 = l - 1u;
        [enc setBytes:&p length:sizeof p atIndex:17];
        [enc dispatchThreadgroupsWithIndirectBuffer:sb->ind_buf
                               indirectBufferOffset:(size_t)(l - 1u) * 12u
                              threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];
    }

    const uint32_t nc = c_hi - c_lo;
    [enc setComputePipelineState:c->pso[K_STA_METRICS]];
    [enc setBuffer:ss_buf offset:ss_off atIndex:0];
    [enc setBuffer:sh_buf offset:sh_off atIndex:1];
    [enc setBuffer:cm_buf offset:cm_off atIndex:2];
    [enc setBuffer:sb->st_buf offset:0u atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(nc, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_STA_MIRROR]];
    [enc setBuffer:cm_buf offset:cm_off atIndex:0];
    [enc setBuffer:sb->st_buf offset:0u atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    if (sum_buf != nil) {
        eda_sum_p sp = {nc * desc->n_pins, 0u, 0u, 0u};
        enc_summary(enc, c, sb->dummy, ss_buf, ss_off, sh_buf, sh_off, nil, 0u,
                    nil, 0u, sb->st_buf, sum_buf, sum_off, sp);
    }
}

bm_status bm_gpu_eda_sta_propagate_f32_encode(
    bm_gpu_eda *ctx, void *cb_ptr, const bm_eda_sta_desc *desc, void *lp_ptr,
    size_t lp_off, void *lpin_ptr, size_t lpin_off, void *ip_ptr, size_t ip_off,
    void *is_ptr, size_t is_off, void *op_ptr, size_t op_off, void *od_ptr,
    size_t od_off, void *oe_ptr, size_t oe_off, void *arcs_ptr, size_t arcs_off,
    void *crn_ptr, size_t crn_off, void *slew_ptr, size_t slew_off,
    void *pil_ptr, size_t pil_off, void *pie_ptr, size_t pie_off, void *por_ptr,
    size_t por_off, void *poh_ptr, size_t poh_off, void *al_ptr, size_t al_off,
    void *ae_ptr, size_t ae_off, void *rl_ptr, size_t rl_off, void *re_ptr,
    size_t re_off, void *ss_ptr, size_t ss_off, void *sh_ptr, size_t sh_off,
    void *cm_ptr, size_t cm_off, void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || !lp_ptr || !lpin_ptr ||
        !ip_ptr || !op_ptr || !crn_ptr || !ss_ptr || !sh_ptr || !cm_ptr) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_eda_sta_desc_check(desc);
    if (st != BM_OK) return st;
    if (desc->n_edges > 0u && (!is_ptr || !od_ptr || !oe_ptr || !arcs_ptr)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> lp_buf = (__bridge id<MTLBuffer>)lp_ptr;
        id<MTLBuffer> lpin_buf = (__bridge id<MTLBuffer>)lpin_ptr;
        id<MTLBuffer> ip_buf = (__bridge id<MTLBuffer>)ip_ptr;
        id<MTLBuffer> is_buf = (__bridge id<MTLBuffer>)is_ptr;
        id<MTLBuffer> op_buf = (__bridge id<MTLBuffer>)op_ptr;
        id<MTLBuffer> od_buf = (__bridge id<MTLBuffer>)od_ptr;
        id<MTLBuffer> oe_buf = (__bridge id<MTLBuffer>)oe_ptr;
        id<MTLBuffer> arcs_buf = (__bridge id<MTLBuffer>)arcs_ptr;
        id<MTLBuffer> crn_buf = (__bridge id<MTLBuffer>)crn_ptr;
        id<MTLBuffer> slew_buf = (__bridge id<MTLBuffer>)slew_ptr;
        id<MTLBuffer> pil_buf = (__bridge id<MTLBuffer>)pil_ptr;
        id<MTLBuffer> pie_buf = (__bridge id<MTLBuffer>)pie_ptr;
        id<MTLBuffer> por_buf = (__bridge id<MTLBuffer>)por_ptr;
        id<MTLBuffer> poh_buf = (__bridge id<MTLBuffer>)poh_ptr;
        id<MTLBuffer> al_buf = (__bridge id<MTLBuffer>)al_ptr;
        id<MTLBuffer> ae_buf = (__bridge id<MTLBuffer>)ae_ptr;
        id<MTLBuffer> rl_buf = (__bridge id<MTLBuffer>)rl_ptr;
        id<MTLBuffer> re_buf = (__bridge id<MTLBuffer>)re_ptr;
        id<MTLBuffer> ss_buf = (__bridge id<MTLBuffer>)ss_ptr;
        id<MTLBuffer> sh_buf = (__bridge id<MTLBuffer>)sh_ptr;
        id<MTLBuffer> cm_buf = (__bridge id<MTLBuffer>)cm_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t lp_b = ((uint64_t)desc->n_levels + 1ull) * 4ull;
        const uint64_t np_b = (uint64_t)desc->n_pins * 4ull;
        const uint64_t pp_b = ((uint64_t)desc->n_pins + 1ull) * 4ull;
        const uint64_t ne_b = (uint64_t)desc->n_edges * 4ull;
        const uint64_t arc_b = (uint64_t)desc->n_edges * sizeof(bm_eda_sta_arc);
        const uint64_t crn_b =
            (uint64_t)desc->n_corners * sizeof(bm_eda_sta_corner);
        const uint64_t ncp_b = (uint64_t)desc->n_corners * desc->n_pins * 4ull;
        const uint64_t cm_b = (uint64_t)desc->n_corners * 16ull;

        if (!check_range(lp_buf, ctx->dev, lp_off, lp_b) ||
            !check_range(lpin_buf, ctx->dev, lpin_off, np_b) ||
            !check_range(ip_buf, ctx->dev, ip_off, pp_b) ||
            (desc->n_edges > 0u &&
             (!check_range(is_buf, ctx->dev, is_off, ne_b) ||
              !check_range(od_buf, ctx->dev, od_off, ne_b) ||
              !check_range(oe_buf, ctx->dev, oe_off, ne_b) ||
              !check_range(arcs_buf, ctx->dev, arcs_off, arc_b))) ||
            !check_range(op_buf, ctx->dev, op_off, pp_b) ||
            !check_range(crn_buf, ctx->dev, crn_off, crn_b) ||
            (slew_buf && !check_range(slew_buf, ctx->dev, slew_off, np_b)) ||
            (pil_buf && !check_range(pil_buf, ctx->dev, pil_off, np_b)) ||
            (pie_buf && !check_range(pie_buf, ctx->dev, pie_off, np_b)) ||
            (por_buf && !check_range(por_buf, ctx->dev, por_off, np_b)) ||
            (poh_buf && !check_range(poh_buf, ctx->dev, poh_off, np_b)) ||
            (al_buf && !check_range(al_buf, ctx->dev, al_off, ncp_b)) ||
            (ae_buf && !check_range(ae_buf, ctx->dev, ae_off, ncp_b)) ||
            (rl_buf && !check_range(rl_buf, ctx->dev, rl_off, ncp_b)) ||
            (re_buf && !check_range(re_buf, ctx->dev, re_off, ncp_b)) ||
            !check_range(ss_buf, ctx->dev, ss_off, ncp_b) ||
            !check_range(sh_buf, ctx->dev, sh_off, ncp_b) ||
            !check_range(cm_buf, ctx->dev, cm_off, cm_b) ||
            (sum_buf && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const eda_mtl_range outs[8] = {
            {al_buf, al_off, al_buf ? ncp_b : 0ull},
            {ae_buf, ae_off, ae_buf ? ncp_b : 0ull},
            {rl_buf, rl_off, rl_buf ? ncp_b : 0ull},
            {re_buf, re_off, re_buf ? ncp_b : 0ull},
            {ss_buf, ss_off, ncp_b},
            {sh_buf, sh_off, ncp_b},
            {cm_buf, cm_off, cm_b},
            {sum_buf, sum_off, sum_buf ? 16ull : 0ull}};
        const eda_mtl_range ins[14] = {
            {lp_buf, lp_off, lp_b},
            {lpin_buf, lpin_off, np_b},
            {ip_buf, ip_off, pp_b},
            {is_buf, is_off, ne_b},
            {op_buf, op_off, pp_b},
            {od_buf, od_off, ne_b},
            {oe_buf, oe_off, ne_b},
            {arcs_buf, arcs_off, arc_b},
            {crn_buf, crn_off, crn_b},
            {slew_buf, slew_off, slew_buf ? np_b : 0ull},
            {pil_buf, pil_off, pil_buf ? np_b : 0ull},
            {pie_buf, pie_off, pie_buf ? np_b : 0ull},
            {por_buf, por_off, por_buf ? np_b : 0ull},
            {poh_buf, poh_off, poh_buf ? np_b : 0ull}};
        if (check_mtl_overlaps(outs, 8u, ins, 14u)) return BM_ERR_ARG;

        BmEdaScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        sta_sc_b sb;
        if (!sta_prep_scratch(sc, ctx->dev, desc, al_buf == nil, ae_buf == nil,
                              rl_buf == nil, re_buf == nil, 0, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        sta_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_corners, 1,
                        lp_buf, lp_off, lpin_buf, lpin_off, ip_buf, ip_off,
                        is_buf, is_off, op_buf, op_off, od_buf, od_off, oe_buf,
                        oe_off, arcs_buf, arcs_off, crn_buf, crn_off, slew_buf,
                        slew_off, pil_buf, pil_off, pie_buf, pie_off, por_buf,
                        por_off, poh_buf, poh_off, al_buf, al_off, ae_buf,
                        ae_off, rl_buf, rl_off, re_buf, re_off, ss_buf, ss_off,
                        sh_buf, sh_off, cm_buf, cm_off, sum_buf, sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_eda_sta_propagate_f32(
    bm_gpu_eda *ctx, const bm_eda_sta_desc *desc, void *lp_ptr, void *lpin_ptr,
    void *ip_ptr, void *is_ptr, void *op_ptr, void *od_ptr, void *oe_ptr,
    void *arcs_ptr, void *crn_ptr, void *slew_ptr, void *pil_ptr, void *pie_ptr,
    void *por_ptr, void *poh_ptr, void *al_ptr, void *ae_ptr, void *rl_ptr,
    void *re_ptr, void *ss_ptr, void *sh_ptr, void *cm_ptr,
    const bm_eda_params *params, bm_eda_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || !lp_ptr || !lpin_ptr || !ip_ptr ||
        !op_ptr || !crn_ptr || !ss_ptr || !sh_ptr || !cm_ptr) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_eda_params_check(params);
    if (st != BM_OK) return st;
    st = bm_eda_sta_desc_check(desc);
    if (st != BM_OK) return st;
    if (desc->n_edges > 0u && (!is_ptr || !od_ptr || !oe_ptr || !arcs_ptr)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> lp_buf = (__bridge id<MTLBuffer>)lp_ptr;
        id<MTLBuffer> lpin_buf = (__bridge id<MTLBuffer>)lpin_ptr;
        id<MTLBuffer> ip_buf = (__bridge id<MTLBuffer>)ip_ptr;
        id<MTLBuffer> is_buf = (__bridge id<MTLBuffer>)is_ptr;
        id<MTLBuffer> op_buf = (__bridge id<MTLBuffer>)op_ptr;
        id<MTLBuffer> od_buf = (__bridge id<MTLBuffer>)od_ptr;
        id<MTLBuffer> oe_buf = (__bridge id<MTLBuffer>)oe_ptr;
        id<MTLBuffer> arcs_buf = (__bridge id<MTLBuffer>)arcs_ptr;
        id<MTLBuffer> crn_buf = (__bridge id<MTLBuffer>)crn_ptr;
        id<MTLBuffer> slew_buf = (__bridge id<MTLBuffer>)slew_ptr;
        id<MTLBuffer> pil_buf = (__bridge id<MTLBuffer>)pil_ptr;
        id<MTLBuffer> pie_buf = (__bridge id<MTLBuffer>)pie_ptr;
        id<MTLBuffer> por_buf = (__bridge id<MTLBuffer>)por_ptr;
        id<MTLBuffer> poh_buf = (__bridge id<MTLBuffer>)poh_ptr;
        id<MTLBuffer> al_buf = (__bridge id<MTLBuffer>)al_ptr;
        id<MTLBuffer> ae_buf = (__bridge id<MTLBuffer>)ae_ptr;
        id<MTLBuffer> rl_buf = (__bridge id<MTLBuffer>)rl_ptr;
        id<MTLBuffer> re_buf = (__bridge id<MTLBuffer>)re_ptr;
        id<MTLBuffer> ss_buf = (__bridge id<MTLBuffer>)ss_ptr;
        id<MTLBuffer> sh_buf = (__bridge id<MTLBuffer>)sh_ptr;
        id<MTLBuffer> cm_buf = (__bridge id<MTLBuffer>)cm_ptr;

        const uint64_t lp_b = ((uint64_t)desc->n_levels + 1ull) * 4ull;
        const uint64_t np_b = (uint64_t)desc->n_pins * 4ull;
        const uint64_t pp_b = ((uint64_t)desc->n_pins + 1ull) * 4ull;
        const uint64_t ne_b = (uint64_t)desc->n_edges * 4ull;
        const uint64_t arc_b = (uint64_t)desc->n_edges * sizeof(bm_eda_sta_arc);
        const uint64_t crn_b =
            (uint64_t)desc->n_corners * sizeof(bm_eda_sta_corner);
        const uint64_t ncp_b = (uint64_t)desc->n_corners * desc->n_pins * 4ull;
        const uint64_t cm_b = (uint64_t)desc->n_corners * 16ull;

        if (!check_range(lp_buf, ctx->dev, 0u, lp_b) ||
            !check_range(lpin_buf, ctx->dev, 0u, np_b) ||
            !check_range(ip_buf, ctx->dev, 0u, pp_b) ||
            (desc->n_edges > 0u &&
             (!check_range(is_buf, ctx->dev, 0u, ne_b) ||
              !check_range(od_buf, ctx->dev, 0u, ne_b) ||
              !check_range(oe_buf, ctx->dev, 0u, ne_b) ||
              !check_range(arcs_buf, ctx->dev, 0u, arc_b))) ||
            !check_range(op_buf, ctx->dev, 0u, pp_b) ||
            !check_range(crn_buf, ctx->dev, 0u, crn_b) ||
            (slew_buf && !check_range(slew_buf, ctx->dev, 0u, np_b)) ||
            (pil_buf && !check_range(pil_buf, ctx->dev, 0u, np_b)) ||
            (pie_buf && !check_range(pie_buf, ctx->dev, 0u, np_b)) ||
            (por_buf && !check_range(por_buf, ctx->dev, 0u, np_b)) ||
            (poh_buf && !check_range(poh_buf, ctx->dev, 0u, np_b)) ||
            (al_buf && !check_range(al_buf, ctx->dev, 0u, ncp_b)) ||
            (ae_buf && !check_range(ae_buf, ctx->dev, 0u, ncp_b)) ||
            (rl_buf && !check_range(rl_buf, ctx->dev, 0u, ncp_b)) ||
            (re_buf && !check_range(re_buf, ctx->dev, 0u, ncp_b)) ||
            !check_range(ss_buf, ctx->dev, 0u, ncp_b) ||
            !check_range(sh_buf, ctx->dev, 0u, ncp_b) ||
            !check_range(cm_buf, ctx->dev, 0u, cm_b)) {
            return BM_ERR_ARG;
        }
        const eda_mtl_range outs[7] = {
            {al_buf, 0u, al_buf ? ncp_b : 0ull},
            {ae_buf, 0u, ae_buf ? ncp_b : 0ull},
            {rl_buf, 0u, rl_buf ? ncp_b : 0ull},
            {re_buf, 0u, re_buf ? ncp_b : 0ull},
            {ss_buf, 0u, ncp_b},
            {sh_buf, 0u, ncp_b},
            {cm_buf, 0u, cm_b}};
        const eda_mtl_range ins[14] = {
            {lp_buf, 0u, lp_b},
            {lpin_buf, 0u, np_b},
            {ip_buf, 0u, pp_b},
            {is_buf, 0u, ne_b},
            {op_buf, 0u, pp_b},
            {od_buf, 0u, ne_b},
            {oe_buf, 0u, ne_b},
            {arcs_buf, 0u, arc_b},
            {crn_buf, 0u, crn_b},
            {slew_buf, 0u, slew_buf ? np_b : 0ull},
            {pil_buf, 0u, pil_buf ? np_b : 0ull},
            {pie_buf, 0u, pie_buf ? np_b : 0ull},
            {por_buf, 0u, por_buf ? np_b : 0ull},
            {poh_buf, 0u, poh_buf ? np_b : 0ull}};
        if (check_mtl_overlaps(outs, 7u, ins, 14u)) return BM_ERR_ARG;

        const int has_priv =
            is_private_buf(lp_buf) || is_private_buf(lpin_buf) ||
            is_private_buf(ip_buf) || is_private_buf(is_buf) ||
            is_private_buf(op_buf) || is_private_buf(od_buf) ||
            is_private_buf(oe_buf) || is_private_buf(arcs_buf) ||
            is_private_buf(crn_buf) || is_private_buf(slew_buf) ||
            is_private_buf(pil_buf) || is_private_buf(pie_buf) ||
            is_private_buf(por_buf) || is_private_buf(poh_buf) ||
            is_private_buf(al_buf) || is_private_buf(ae_buf) ||
            is_private_buf(rl_buf) || is_private_buf(re_buf) ||
            is_private_buf(ss_buf) || is_private_buf(sh_buf) ||
            is_private_buf(cm_buf);
        if (has_priv &&
            (ctx->mode == BM_EDA_CPU || ctx->mode == BM_EDA_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t work =
            (uint64_t)desc->n_corners *
            ((uint64_t)desc->n_edges + (uint64_t)desc->n_pins) * 16ull;
        const uint32_t nt = resolve_threads(params, work);
        bm_eda_mode eff = ctx->mode;
        if (eff == BM_EDA_AUTO) {
            eff = (!has_priv && work < 400000ull) ? BM_EDA_CPU : BM_EDA_GPU;
        }
        const uint64_t c_step =
            32ull / gcd_u64((uint64_t)desc->n_pins, 32ull); // 128B aligned per corner slice

        if (eff == BM_EDA_CPU) {
            return bm_cpu_eda_sta_propagate_f32(
                desc, (const uint32_t *)lp_buf.contents,
                (const uint32_t *)lpin_buf.contents,
                (const uint32_t *)ip_buf.contents,
                is_buf ? (const uint32_t *)is_buf.contents : NULL,
                (const uint32_t *)op_buf.contents,
                od_buf ? (const uint32_t *)od_buf.contents : NULL,
                oe_buf ? (const uint32_t *)oe_buf.contents : NULL,
                arcs_buf ? (const bm_eda_sta_arc *)arcs_buf.contents : NULL,
                (const bm_eda_sta_corner *)crn_buf.contents,
                slew_buf ? (const float *)slew_buf.contents : NULL,
                pil_buf ? (const float *)pil_buf.contents : NULL,
                pie_buf ? (const float *)pie_buf.contents : NULL,
                por_buf ? (const float *)por_buf.contents : NULL,
                poh_buf ? (const float *)poh_buf.contents : NULL,
                al_buf ? (float *)al_buf.contents : NULL,
                ae_buf ? (float *)ae_buf.contents : NULL,
                rl_buf ? (float *)rl_buf.contents : NULL,
                re_buf ? (float *)re_buf.contents : NULL,
                (float *)ss_buf.contents, (float *)sh_buf.contents,
                (float *)cm_buf.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_EDA_HETERO) {
            const uint32_t *lp_p = (const uint32_t *)lp_buf.contents;
            const uint32_t *lpin_p = (const uint32_t *)lpin_buf.contents;
            const uint32_t *ip_p = (const uint32_t *)ip_buf.contents;
            const uint32_t *is_p = is_buf ? (const uint32_t *)is_buf.contents : NULL;
            const uint32_t *op_p = (const uint32_t *)op_buf.contents;
            const uint32_t *od_p = od_buf ? (const uint32_t *)od_buf.contents : NULL;
            const uint32_t *oe_p = oe_buf ? (const uint32_t *)oe_buf.contents : NULL;
            const bm_eda_sta_arc *arcs_p =
                arcs_buf ? (const bm_eda_sta_arc *)arcs_buf.contents : NULL;
            const bm_eda_sta_corner *crn_p =
                (const bm_eda_sta_corner *)crn_buf.contents;
            const float *slew_p = slew_buf ? (const float *)slew_buf.contents : NULL;
            const float *pil_p = pil_buf ? (const float *)pil_buf.contents : NULL;
            const float *pie_p = pie_buf ? (const float *)pie_buf.contents : NULL;
            const float *por_p = por_buf ? (const float *)por_buf.contents : NULL;
            const float *poh_p = poh_buf ? (const float *)poh_buf.contents : NULL;

            const uint64_t key =
                mix_key(EDA_OP_STA,
                        ((uint64_t)desc->n_pins << 32) | desc->n_edges,
                        ((uint64_t)desc->n_levels << 32) | desc->n_corners,
                        (uint64_t)nt);
            const int cal_wait = hetero_want_cal_wait(ctx, EDA_OP_STA, key);
            double frac = 0.0;
            const int path = hetero_select_path(ctx, EDA_OP_STA, key, &frac);

            if (path == 1) {
                const uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_eda_sta_propagate_f32(
                    desc, lp_p, lpin_p, ip_p, is_p, op_p, od_p, oe_p, arcs_p,
                    crn_p, slew_p, pil_p, pie_p, por_p, poh_p,
                    al_buf ? (float *)al_buf.contents : NULL,
                    ae_buf ? (float *)ae_buf.contents : NULL,
                    rl_buf ? (float *)rl_buf.contents : NULL,
                    re_buf ? (float *)re_buf.contents : NULL,
                    (float *)ss_buf.contents, (float *)sh_buf.contents,
                    (float *)cm_buf.contents, params, info);
                const uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, EDA_OP_STA, key, (double)work,
                                           t1 - t0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            const uint64_t split_c =
                (path == 2) ? 0ull
                            : choose_gpu_items(desc->n_corners, frac, c_step);
            if (split_c == 0ull || split_c >= desc->n_corners) {
                sta_sc_b sb;
                if (!sta_prep_scratch(ctx->sync_sc, ctx->dev, desc,
                                      al_buf == nil, ae_buf == nil,
                                      rl_buf == nil, re_buf == nil, 0, &sb)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                id<MTLBuffer> sum_sc =
                    info ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull)
                         : nil;
                id<MTLCommandBuffer> cb =
                    (!info || sum_sc) ? [ctx->queue commandBuffer] : nil;
                id<MTLComputeCommandEncoder> enc =
                    cb ? [cb computeCommandEncoder] : nil;
                if (enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                sta_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_corners,
                                1, lp_buf, 0u, lpin_buf, 0u, ip_buf, 0u, is_buf,
                                0u, op_buf, 0u, od_buf, 0u, oe_buf, 0u,
                                arcs_buf, 0u, crn_buf, 0u, slew_buf, 0u,
                                pil_buf, 0u, pie_buf, 0u, por_buf, 0u, poh_buf,
                                0u, al_buf, 0u, ae_buf, 0u, rl_buf, 0u, re_buf,
                                0u, ss_buf, 0u, sh_buf, 0u, cm_buf, 0u, sum_sc,
                                0u);
                [enc endEncoding];
                const uint64_t tw0 = bm_cpu_now_ns();
                double gns = 0.0;
                st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
                const uint64_t tw1 = bm_cpu_now_ns();
                const uint32_t *stp = (const uint32_t *)sb.st_buf.contents;
                if (st == BM_OK) st = flags_status(stp[0]);
                if (st == BM_OK) {
                    hetero_record_gpu_only(ctx, EDA_OP_STA, key, (double)work,
                                           tw1 - tw0);
                    if (info != NULL) {
                        const float *sm = (const float *)sum_sc.contents;
                        info->gpu_items =
                            (uint64_t)desc->n_corners * desc->n_pins;
                        info->gpu_ns = gns;
                        info->output_rms = (double)sm[0];
                        info->output_peak = (double)sm[1];
                        info->worst_setup_slack = (double)bits_to_f32(stp[4]);
                        info->total_setup_tns = (double)bits_to_f32(stp[5]);
                        info->worst_hold_slack = (double)bits_to_f32(stp[6]);
                        info->total_hold_tns = (double)bits_to_f32(stp[7]);
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            const uint64_t tw0 = bm_cpu_now_ns();
            st = bm_eda_validate_sta(desc, lp_p, lpin_p, ip_p, is_p, op_p, od_p,
                                     oe_p, arcs_p, crn_p, slew_p, pil_p, pie_p,
                                     por_p, poh_p);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            // Concurrent 128B-disjoint HETERO split: GPU corners [0, split_c),
            // CPU corners [split_c, n_corners). GPU writes corner metrics into
            // aux_cm and CPU writes into stack cpu_cm to keep corner_metrics_out
            // 100% cache-line-disjoint for every split_c.
            sta_sc_b sb;
            if (!sta_prep_scratch(ctx->sync_sc, ctx->dev, desc, al_buf == nil,
                                  ae_buf == nil, rl_buf == nil, re_buf == nil,
                                  1, &sb)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            sta_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, (uint32_t)split_c,
                            0, lp_buf, 0u, lpin_buf, 0u, ip_buf, 0u, is_buf, 0u,
                            op_buf, 0u, od_buf, 0u, oe_buf, 0u, arcs_buf, 0u,
                            crn_buf, 0u, slew_buf, 0u, pil_buf, 0u, pie_buf, 0u,
                            por_buf, 0u, poh_buf, 0u, al_buf, 0u, ae_buf, 0u,
                            rl_buf, 0u, re_buf, 0u, ss_buf, 0u, sh_buf, 0u,
                            sb.aux_cm, 0u, nil, 0u);
            [enc endEncoding];

            const int need_ts = cal_wait || (info != NULL);
            const uint64_t sig = need_ts ? 0ull : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];

            float cpu_cm[BM_EDA_MAX_STA_CORNERS * 4u];
            const uint64_t ct0 = bm_cpu_now_ns();
            bm_status cst = bm_eda_cpu_sta_range(
                desc, lp_p, lpin_p, ip_p, is_p, op_p, od_p, oe_p, arcs_p, crn_p,
                slew_p, pil_p, pie_p, por_p, poh_p, (uint32_t)split_c,
                desc->n_corners, al_buf ? (float *)al_buf.contents : NULL,
                ae_buf ? (float *)ae_buf.contents : NULL,
                rl_buf ? (float *)rl_buf.contents : NULL,
                re_buf ? (float *)re_buf.contents : NULL,
                (float *)ss_buf.contents, (float *)sh_buf.contents, cpu_cm, nt);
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
            const uint32_t *stp = (const uint32_t *)sb.st_buf.contents;
            if (gst == BM_OK) gst = flags_status(stp[0]);
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            st = merge_err(gst, cst);
            if (st == BM_OK) {
                float *cm_p = (float *)cm_buf.contents;
                memcpy(cm_p, sb.aux_cm.contents,
                       (size_t)split_c * 4u * sizeof(float));
                memcpy(cm_p + (size_t)split_c * 4u,
                       cpu_cm + (size_t)split_c * 4u,
                       (size_t)(desc->n_corners - split_c) * 4u * sizeof(float));
                hetero_record_split(ctx, EDA_OP_STA, key, (double)work, split_c,
                                    desc->n_corners, (uint64_t)gns, cpu_ns,
                                    wall_ns, need_ts);
                if (info != NULL) {
                    double ws = DBL_MAX, tns_s = 0.0, wh = DBL_MAX, tns_h = 0.0;
                    for (uint32_t s = 0u; s < desc->n_corners; s++) {
                        const float *m = cm_p + (size_t)s * 4u;
                        if ((double)m[0] < ws) ws = (double)m[0];
                        tns_s += (double)m[1];
                        if ((double)m[2] < wh) wh = (double)m[2];
                        tns_h += (double)m[3];
                    }
                    info->gpu_items = split_c * desc->n_pins;
                    info->cpu_items =
                        (desc->n_corners - split_c) * desc->n_pins;
                    info->gpu_ns = gns;
                    info->worst_setup_slack = ws;
                    info->total_setup_tns = tns_s;
                    info->worst_hold_slack = wh;
                    info->total_hold_tns = tns_h;
                    host_pair_stats((const float *)ss_buf.contents,
                                    (const float *)sh_buf.contents,
                                    (size_t)desc->n_corners * desc->n_pins,
                                    &info->output_rms, &info->output_peak);
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        // Pure GPU path
        sta_sc_b sb;
        if (!sta_prep_scratch(ctx->sync_sc, ctx->dev, desc, al_buf == nil,
                              ae_buf == nil, rl_buf == nil, re_buf == nil, 0,
                              &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> sum_sc =
            info ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull) : nil;
        id<MTLCommandBuffer> cb =
            (!info || sum_sc) ? [ctx->queue commandBuffer] : nil;
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        sta_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_corners, 1,
                        lp_buf, 0u, lpin_buf, 0u, ip_buf, 0u, is_buf, 0u,
                        op_buf, 0u, od_buf, 0u, oe_buf, 0u, arcs_buf, 0u,
                        crn_buf, 0u, slew_buf, 0u, pil_buf, 0u, pie_buf, 0u,
                        por_buf, 0u, poh_buf, 0u, al_buf, 0u, ae_buf, 0u,
                        rl_buf, 0u, re_buf, 0u, ss_buf, 0u, sh_buf, 0u, cm_buf,
                        0u, sum_sc, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        const uint32_t *stp = (const uint32_t *)sb.st_buf.contents;
        if (st == BM_OK) st = flags_status(stp[0]);
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            info->gpu_items = (uint64_t)desc->n_corners * desc->n_pins;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
            info->worst_setup_slack = (double)bits_to_f32(stp[4]);
            info->total_setup_tns = (double)bits_to_f32(stp[5]);
            info->worst_hold_slack = (double)bits_to_f32(stp[6]);
            info->total_hold_tns = (double)bits_to_f32(stp[7]);
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Pillar 6: Parallel Congestion-Aware Global Routing
// ---------------------------------------------------------------------------

typedef struct route_sc_b {
    id<MTLBuffer> st_buf, dummy, h_hist, v_hist, h_pref, v_pref, marked, ovf;
} route_sc_b;

static int route_prep_scratch(BmEdaScratch *sc, id<MTLDevice> dev,
                              const bm_eda_route_desc *desc, route_sc_b *out)
{
    const uint64_t nh_b = (uint64_t)desc->gy * (desc->gx - 1u) * 4ull;
    const uint64_t nv_b = (uint64_t)(desc->gy - 1u) * desc->gx * 4ull;
    const uint64_t ng_b = (uint64_t)desc->gx * desc->gy * 4ull;
    const uint64_t mk_b = (uint64_t)desc->n_nets;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, nh_b) || !scratch_add(&tot, nv_b) ||
        !scratch_add(&tot, ng_b) || !scratch_add(&tot, ng_b) ||
        !scratch_add(&tot, mk_b) || !scratch_add(&tot, 64ull)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    out->h_hist = ensure_priv(sc, dev, SC_P_0, nh_b);
    out->v_hist = ensure_priv(sc, dev, SC_P_1, nv_b);
    out->h_pref = ensure_priv(sc, dev, SC_P_2, ng_b);
    out->v_pref = ensure_priv(sc, dev, SC_P_3, ng_b);
    out->marked = ensure_priv(sc, dev, SC_P_4, mk_b);
    out->ovf = ensure_priv(sc, dev, SC_P_5, 64ull);
    return out->st_buf && out->dummy && out->h_hist && out->v_hist &&
           out->h_pref && out->v_pref && out->marked && out->ovf;
}

static void route_encode_core(
    id<MTLComputeCommandEncoder> enc, eda_gpu_cache *c, const route_sc_b *sb,
    const bm_eda_route_desc *desc, id<MTLBuffer> nets_buf, size_t nets_off,
    id<MTLBuffer> hc_buf, size_t hc_off, id<MTLBuffer> vc_buf, size_t vc_off,
    id<MTLBuffer> hu_buf, size_t hu_off, id<MTLBuffer> vu_buf, size_t vu_off,
    id<MTLBuffer> paths_buf, size_t paths_off, id<MTLBuffer> tot_buf,
    size_t tot_off, id<MTLBuffer> sum_buf, size_t sum_off)
{
    const uint32_t nh = desc->gy * (desc->gx - 1u);
    const uint32_t nv = (desc->gy - 1u) * desc->gx;
    const uint32_t ne_max = nh > nv ? nh : nv;
    const uint32_t pen = desc->penalty > 0u ? desc->penalty : 64u;
    const uint32_t hstep = desc->hist_step > 0u ? desc->hist_step : 32u;
    const uint32_t max_z = desc->max_z_samples > 0u ? desc->max_z_samples : 16u;
    eda_route_p p = {desc->gx, desc->gy, desc->n_layers, desc->n_nets,
                     desc->detour_radius, max_z, desc->via_cost, pen,
                     hstep, 0u, 0u, 0u};

    enc_zero_u32(enc, c, sb->st_buf, 0u, 8u);
    enc_zero_u32(enc, c, hu_buf, hu_off, nh);
    enc_zero_u32(enc, c, vu_buf, vu_off, nv);
    enc_zero_u32(enc, c, sb->h_hist, 0u, nh);
    enc_zero_u32(enc, c, sb->v_hist, 0u, nv);

    [enc setComputePipelineState:c->pso[K_VAL_ROUTE]];
    [enc setBuffer:nets_buf offset:nets_off atIndex:0];
    [enc setBuffer:sb->st_buf offset:0u atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(desc->n_nets, EDA_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    // Pass 0: initial zero-usage pattern route
    [enc setComputePipelineState:c->pso[K_ROUTE_PREF_H]];
    [enc setBuffer:hu_buf offset:hu_off atIndex:0];
    [enc setBuffer:hc_buf offset:hc_off atIndex:1];
    [enc setBuffer:sb->h_hist offset:0u atIndex:2];
    [enc setBuffer:sb->h_pref offset:0u atIndex:3];
    [enc setBuffer:sb->ovf offset:0u atIndex:4];
    [enc setBuffer:sb->st_buf offset:0u atIndex:5];
    [enc setBytes:&p length:sizeof p atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(desc->gy, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_ROUTE_PREF_V]];
    [enc setBuffer:vu_buf offset:vu_off atIndex:0];
    [enc setBuffer:vc_buf offset:vc_off atIndex:1];
    [enc setBuffer:sb->v_hist offset:0u atIndex:2];
    [enc setBuffer:sb->v_pref offset:0u atIndex:3];
    [enc setBuffer:sb->ovf offset:0u atIndex:4];
    [enc setBuffer:sb->st_buf offset:0u atIndex:5];
    [enc setBytes:&p length:sizeof p atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(desc->gx, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_ROUTE_INIT]];
    [enc setBuffer:nets_buf offset:nets_off atIndex:0];
    [enc setBuffer:sb->h_pref offset:0u atIndex:1];
    [enc setBuffer:sb->v_pref offset:0u atIndex:2];
    [enc setBuffer:paths_buf offset:paths_off atIndex:3];
    [enc setBuffer:hu_buf offset:hu_off atIndex:4];
    [enc setBuffer:vu_buf offset:vu_off atIndex:5];
    [enc setBuffer:sb->st_buf offset:0u atIndex:6];
    [enc setBytes:&p length:sizeof p atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(desc->n_nets, EDA_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    // Passes 1 .. n_iters - 1: deterministic 8-phase RRR inside the same encoder!
    p.use_soft = 1u;
    p.check_ovf = 1u;
    const uint32_t net_tg = div_up_u32(desc->n_nets, EDA_TG);
    const uint32_t edge_tg = div_up_u32(ne_max, EDA_TG);
    for (uint32_t it = 1u; it < desc->n_iters; it++) {
        enc_zero_u32(enc, c, sb->ovf, 0u, 1u);
        [enc setComputePipelineState:c->pso[K_ROUTE_HIST]];
        [enc setBuffer:hu_buf offset:hu_off atIndex:0];
        [enc setBuffer:hc_buf offset:hc_off atIndex:1];
        [enc setBuffer:sb->h_hist offset:0u atIndex:2];
        [enc setBuffer:vu_buf offset:vu_off atIndex:3];
        [enc setBuffer:vc_buf offset:vc_off atIndex:4];
        [enc setBuffer:sb->v_hist offset:0u atIndex:5];
        [enc setBuffer:sb->ovf offset:0u atIndex:6];
        [enc setBuffer:sb->st_buf offset:0u atIndex:7];
        [enc setBytes:&p length:sizeof p atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(edge_tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

        for (uint32_t ph = 0u; ph < EDA_ROUTE_PHASES; ph++) {
            p.phase = ph;
            [enc setComputePipelineState:c->pso[K_ROUTE_MARK]];
            [enc setBuffer:nets_buf offset:nets_off atIndex:0];
            [enc setBuffer:paths_buf offset:paths_off atIndex:1];
            [enc setBuffer:hu_buf offset:hu_off atIndex:2];
            [enc setBuffer:hc_buf offset:hc_off atIndex:3];
            [enc setBuffer:vu_buf offset:vu_off atIndex:4];
            [enc setBuffer:vc_buf offset:vc_off atIndex:5];
            [enc setBuffer:sb->marked offset:0u atIndex:6];
            [enc setBuffer:sb->ovf offset:0u atIndex:7];
            [enc setBuffer:sb->st_buf offset:0u atIndex:8];
            [enc setBytes:&p length:sizeof p atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(net_tg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_ROUTE_RIPUP]];
            [enc setBuffer:nets_buf offset:nets_off atIndex:0];
            [enc setBuffer:paths_buf offset:paths_off atIndex:1];
            [enc setBuffer:sb->marked offset:0u atIndex:2];
            [enc setBuffer:hu_buf offset:hu_off atIndex:3];
            [enc setBuffer:vu_buf offset:vu_off atIndex:4];
            [enc setBuffer:sb->ovf offset:0u atIndex:5];
            [enc setBuffer:sb->st_buf offset:0u atIndex:6];
            [enc setBytes:&p length:sizeof p atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(net_tg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_ROUTE_PREF_H]];
            [enc setBuffer:hu_buf offset:hu_off atIndex:0];
            [enc setBuffer:hc_buf offset:hc_off atIndex:1];
            [enc setBuffer:sb->h_hist offset:0u atIndex:2];
            [enc setBuffer:sb->h_pref offset:0u atIndex:3];
            [enc setBuffer:sb->ovf offset:0u atIndex:4];
            [enc setBuffer:sb->st_buf offset:0u atIndex:5];
            [enc setBytes:&p length:sizeof p atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(desc->gy, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_ROUTE_PREF_V]];
            [enc setBuffer:vu_buf offset:vu_off atIndex:0];
            [enc setBuffer:vc_buf offset:vc_off atIndex:1];
            [enc setBuffer:sb->v_hist offset:0u atIndex:2];
            [enc setBuffer:sb->v_pref offset:0u atIndex:3];
            [enc setBuffer:sb->ovf offset:0u atIndex:4];
            [enc setBuffer:sb->st_buf offset:0u atIndex:5];
            [enc setBytes:&p length:sizeof p atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(desc->gx, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_ROUTE_REROUTE]];
            [enc setBuffer:nets_buf offset:nets_off atIndex:0];
            [enc setBuffer:sb->marked offset:0u atIndex:1];
            [enc setBuffer:sb->h_pref offset:0u atIndex:2];
            [enc setBuffer:sb->v_pref offset:0u atIndex:3];
            [enc setBuffer:paths_buf offset:paths_off atIndex:4];
            [enc setBuffer:hu_buf offset:hu_off atIndex:5];
            [enc setBuffer:vu_buf offset:vu_off atIndex:6];
            [enc setBuffer:sb->ovf offset:0u atIndex:7];
            [enc setBuffer:sb->st_buf offset:0u atIndex:8];
            [enc setBytes:&p length:sizeof p atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(net_tg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];
        }
    }

    [enc setComputePipelineState:c->pso[K_ROUTE_TOTALS]];
    [enc setBuffer:hu_buf offset:hu_off atIndex:0];
    [enc setBuffer:hc_buf offset:hc_off atIndex:1];
    [enc setBuffer:vu_buf offset:vu_off atIndex:2];
    [enc setBuffer:vc_buf offset:vc_off atIndex:3];
    [enc setBuffer:tot_buf offset:tot_off atIndex:4];
    [enc setBuffer:sb->st_buf offset:0u atIndex:5];
    [enc setBytes:&p length:sizeof p atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(EDA_TG, 1u, 1u)];

    if (sum_buf != nil) {
        eda_sum_p sp = {nh, nv, 2u, 0u};
        enc_summary(enc, c, sb->dummy, nil, 0u, nil, 0u, hu_buf, hu_off, vu_buf,
                    vu_off, sb->st_buf, sum_buf, sum_off, sp);
    }
}

bm_status bm_gpu_eda_global_route_u32_encode(
    bm_gpu_eda *ctx, void *cb_ptr, const bm_eda_route_desc *desc,
    void *nets_ptr, size_t nets_off, void *hc_ptr, size_t hc_off, void *vc_ptr,
    size_t vc_off, void *hu_ptr, size_t hu_off, void *vu_ptr, size_t vu_off,
    void *paths_ptr, size_t paths_off, void *tot_ptr, size_t tot_off,
    void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || !nets_ptr || !hc_ptr ||
        !vc_ptr || !hu_ptr || !vu_ptr || !paths_ptr || !tot_ptr) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_eda_route_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> nets_buf = (__bridge id<MTLBuffer>)nets_ptr;
        id<MTLBuffer> hc_buf = (__bridge id<MTLBuffer>)hc_ptr;
        id<MTLBuffer> vc_buf = (__bridge id<MTLBuffer>)vc_ptr;
        id<MTLBuffer> hu_buf = (__bridge id<MTLBuffer>)hu_ptr;
        id<MTLBuffer> vu_buf = (__bridge id<MTLBuffer>)vu_ptr;
        id<MTLBuffer> paths_buf = (__bridge id<MTLBuffer>)paths_ptr;
        id<MTLBuffer> tot_buf = (__bridge id<MTLBuffer>)tot_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t nets_b =
            (uint64_t)desc->n_nets * sizeof(bm_eda_route_net);
        const uint64_t paths_b =
            (uint64_t)desc->n_nets * sizeof(bm_eda_route_path);
        const uint64_t nh_b = (uint64_t)desc->gy * (desc->gx - 1u) * 4ull;
        const uint64_t nv_b = (uint64_t)(desc->gy - 1u) * desc->gx * 4ull;
        if (!check_range(nets_buf, ctx->dev, nets_off, nets_b) ||
            !check_range(hc_buf, ctx->dev, hc_off, nh_b) ||
            !check_range(vc_buf, ctx->dev, vc_off, nv_b) ||
            !check_range(hu_buf, ctx->dev, hu_off, nh_b) ||
            !check_range(vu_buf, ctx->dev, vu_off, nv_b) ||
            !check_range(paths_buf, ctx->dev, paths_off, paths_b) ||
            !check_range(tot_buf, ctx->dev, tot_off, 16ull) ||
            (sum_buf && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const eda_mtl_range outs[5] = {
            {hu_buf, hu_off, nh_b},
            {vu_buf, vu_off, nv_b},
            {paths_buf, paths_off, paths_b},
            {tot_buf, tot_off, 16ull},
            {sum_buf, sum_off, sum_buf ? 16ull : 0ull}};
        const eda_mtl_range ins[3] = {{nets_buf, nets_off, nets_b},
                                      {hc_buf, hc_off, nh_b},
                                      {vc_buf, vc_off, nv_b}};
        if (check_mtl_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

        BmEdaScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        route_sc_b sb;
        if (!route_prep_scratch(sc, ctx->dev, desc, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        route_encode_core(enc, lazy_cache_get(ctx), &sb, desc, nets_buf, nets_off,
                          hc_buf, hc_off, vc_buf, vc_off, hu_buf, hu_off,
                          vu_buf, vu_off, paths_buf, paths_off, tot_buf,
                          tot_off, sum_buf, sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_eda_global_route_u32(
    bm_gpu_eda *ctx, const bm_eda_route_desc *desc, void *nets_ptr,
    void *hc_ptr, void *vc_ptr, void *hu_ptr, void *vu_ptr, void *paths_ptr,
    void *tot_ptr, const bm_eda_params *params, bm_eda_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || !nets_ptr || !hc_ptr || !vc_ptr ||
        !hu_ptr || !vu_ptr || !paths_ptr || !tot_ptr) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_eda_params_check(params);
    if (st != BM_OK) return st;
    st = bm_eda_route_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> nets_buf = (__bridge id<MTLBuffer>)nets_ptr;
        id<MTLBuffer> hc_buf = (__bridge id<MTLBuffer>)hc_ptr;
        id<MTLBuffer> vc_buf = (__bridge id<MTLBuffer>)vc_ptr;
        id<MTLBuffer> hu_buf = (__bridge id<MTLBuffer>)hu_ptr;
        id<MTLBuffer> vu_buf = (__bridge id<MTLBuffer>)vu_ptr;
        id<MTLBuffer> paths_buf = (__bridge id<MTLBuffer>)paths_ptr;
        id<MTLBuffer> tot_buf = (__bridge id<MTLBuffer>)tot_ptr;

        const uint64_t nets_b =
            (uint64_t)desc->n_nets * sizeof(bm_eda_route_net);
        const uint64_t paths_b =
            (uint64_t)desc->n_nets * sizeof(bm_eda_route_path);
        const uint64_t nh_b = (uint64_t)desc->gy * (desc->gx - 1u) * 4ull;
        const uint64_t nv_b = (uint64_t)(desc->gy - 1u) * desc->gx * 4ull;
        if (!check_range(nets_buf, ctx->dev, 0u, nets_b) ||
            !check_range(hc_buf, ctx->dev, 0u, nh_b) ||
            !check_range(vc_buf, ctx->dev, 0u, nv_b) ||
            !check_range(hu_buf, ctx->dev, 0u, nh_b) ||
            !check_range(vu_buf, ctx->dev, 0u, nv_b) ||
            !check_range(paths_buf, ctx->dev, 0u, paths_b) ||
            !check_range(tot_buf, ctx->dev, 0u, 16ull)) {
            return BM_ERR_ARG;
        }
        const eda_mtl_range outs[4] = {{hu_buf, 0u, nh_b},
                                       {vu_buf, 0u, nv_b},
                                       {paths_buf, 0u, paths_b},
                                       {tot_buf, 0u, 16ull}};
        const eda_mtl_range ins[3] = {
            {nets_buf, 0u, nets_b}, {hc_buf, 0u, nh_b}, {vc_buf, 0u, nv_b}};
        if (check_mtl_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

        const int has_priv =
            is_private_buf(nets_buf) || is_private_buf(hc_buf) ||
            is_private_buf(vc_buf) || is_private_buf(hu_buf) ||
            is_private_buf(vu_buf) || is_private_buf(paths_buf) ||
            is_private_buf(tot_buf);
        if (has_priv &&
            (ctx->mode == BM_EDA_CPU || ctx->mode == BM_EDA_HETERO)) {
            return BM_ERR_ARG;
        }

        bm_eda_mode eff = ctx->mode;
        if (eff == BM_EDA_AUTO) {
            eff = (!has_priv && desc->n_nets < 4096u) ? BM_EDA_CPU : BM_EDA_GPU;
        } else if (eff == BM_EDA_HETERO) {
            eff = BM_EDA_GPU; // Single-CB coupled congestion-feedback RRR
        }

        if (eff == BM_EDA_CPU) {
            return bm_cpu_eda_global_route_u32(
                desc, (const bm_eda_route_net *)nets_buf.contents,
                (const uint32_t *)hc_buf.contents,
                (const uint32_t *)vc_buf.contents, (uint32_t *)hu_buf.contents,
                (uint32_t *)vu_buf.contents,
                (bm_eda_route_path *)paths_buf.contents,
                (uint32_t *)tot_buf.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        route_sc_b sb;
        if (!route_prep_scratch(ctx->sync_sc, ctx->dev, desc, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> sum_sc =
            info ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull) : nil;
        id<MTLCommandBuffer> cb =
            (!info || sum_sc) ? [ctx->queue commandBuffer] : nil;
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        route_encode_core(enc, lazy_cache_get(ctx), &sb, desc, nets_buf, 0u, hc_buf, 0u,
                          vc_buf, 0u, hu_buf, 0u, vu_buf, 0u, paths_buf, 0u,
                          tot_buf, 0u, sum_sc, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        const uint32_t *stp = (const uint32_t *)sb.st_buf.contents;
        if (st == BM_OK) st = flags_status(stp[0]);
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            info->gpu_items = desc->n_nets;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
            info->route_wirelength =
                ((uint64_t)stp[5] << 32) | (uint64_t)stp[4];
            info->route_overflow = ((uint64_t)stp[7] << 32) | (uint64_t)stp[6];
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}
