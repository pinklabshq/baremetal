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
#include <baremetal/power.h>
#include <baremetal/timing.h>

#define HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU validators and range workers from src/cpu_power.c.
HIDDEN bm_status bm_power_assemble_ybus_cpu(
    uint32_t n_buses, uint32_t n_branches, uint32_t nnz,
    const bm_power_branch *branches, const float *bus_gs, const float *bus_bs,
    const uint32_t *row_ptr, const uint32_t *col_idx, float *yg, float *yb);
HIDDEN bm_status bm_power_validate_ybus_topo(
    const bm_power_ybus_desc *desc, const bm_power_branch *branches,
    const float *bus_gs, const float *bus_bs, const uint32_t *bus_type,
    const uint32_t *row_ptr, const uint32_t *col_idx);
HIDDEN bm_status bm_power_scan_ybus_nonfin(
    const bm_power_ybus_desc *desc, const float *v_mag, const float *v_ang,
    const float *p_spec, const float *q_spec, uint32_t threads);
HIDDEN bm_status bm_power_validate_ybus(
    const bm_power_ybus_desc *desc, const bm_power_branch *branches,
    const float *bus_gs, const float *bus_bs, const uint32_t *bus_type,
    const uint32_t *row_ptr, const uint32_t *col_idx, const float *v_mag,
    const float *v_ang, const float *p_spec, const float *q_spec);
HIDDEN bm_status bm_power_cpu_ybus_range(
    uint32_t n_buses, uint32_t s_lo, uint32_t s_hi, const uint32_t *bus_type,
    const uint32_t *row_ptr, const uint32_t *col_idx, const float *yg,
    const float *yb, const float *v_mag, const float *v_ang,
    const float *p_spec, const float *q_spec, float *p_calc, float *q_calc,
    float *dp, float *dq, float *max_mis, uint32_t threads);
HIDDEN bm_status bm_power_validate_acpf(
    const bm_power_acpf_desc *desc, const bm_power_branch *branches,
    const float *bus_gs, const float *bus_bs, const uint32_t *bus_type,
    const uint32_t *row_ptr, const uint32_t *col_idx, const float *v_mag_init,
    const float *v_ang_init, const float *p_spec, const float *q_spec,
    const float *q_min, const float *q_max);
HIDDEN bm_status bm_power_acpf_prep_host(
    const bm_power_acpf_desc *desc, const bm_power_branch *branches,
    const float *bus_gs, const float *bus_bs, const uint32_t *bus_type,
    const uint32_t *row_ptr, const uint32_t *col_idx, const float *v_mag_init,
    const float *v_ang_init, const float *p_spec, const float *q_spec,
    int do_val, float *yg_out, float *yb_out, uint32_t *p_map_out,
    uint32_t *q_map_out, uint32_t *meta_out, float *bp_inv_out,
    float *bpp_inv_out);
HIDDEN bm_status bm_power_cpu_acpf_range(
    const bm_power_acpf_desc *desc, const bm_power_branch *branches,
    const float *bus_bs, const uint32_t *bus_type, const uint32_t *row_ptr,
    const uint32_t *col_idx, const float *yg, const float *yb,
    const float *v_mag_init, const float *v_ang_init, const float *p_spec,
    const float *q_spec, const float *q_min, const float *q_max, uint32_t s_lo,
    uint32_t s_hi, float *v_mag_out, float *v_ang_out, float *p_calc_out,
    float *q_calc_out, float *max_mis_out, uint32_t *iters_out,
    uint32_t *converged_out, uint32_t *bus_type_out, uint32_t threads);
HIDDEN bm_status bm_power_validate_cont(
    const bm_power_cont_desc *desc, const uint32_t *br_from,
    const uint32_t *br_to, const float *br_b, const float *br_fmax,
    const float *x_bus, const uint32_t *outage_idx, const float *base_flow);
HIDDEN bm_status bm_power_cpu_cont_range(
    const bm_power_cont_desc *desc, const uint32_t *br_from,
    const uint32_t *br_to, const float *br_b, const float *br_fmax,
    const float *x_bus, const uint32_t *outage_idx, const float *base_flow,
    uint32_t o_lo, uint32_t o_hi, float *max_loading_out,
    uint32_t *worst_branch_out, uint32_t *overload_count_out,
    float *severity_out, uint32_t *is_island_out, float *lodf_out,
    float *post_flow_out, uint32_t threads);
HIDDEN bm_status bm_power_validate_dcopf(
    const bm_power_dcopf_desc *desc, const uint32_t *br_from,
    const uint32_t *br_to, const float *br_b, const float *br_fmax,
    const float *x_bus, const uint32_t *gen_bus, const float *gen_c2,
    const float *gen_c1, const float *p_min, const float *p_max,
    const float *p_load);
HIDDEN bm_status bm_power_dcopf_prep_host(
    const bm_power_dcopf_desc *desc, const uint32_t *br_from,
    const uint32_t *br_to, const float *br_b, const float *br_fmax,
    const float *x_bus, const uint32_t *gen_bus, const float *gen_c2,
    const float *gen_c1, const float *p_min, const float *p_max,
    const float *p_load, int do_val, float *meta_f_out, float *c1_s_out,
    float *q_inv_out, float *m_at_t_out, float *a_con_t_out);
HIDDEN bm_status bm_power_cpu_dcopf_range(
    const bm_power_dcopf_desc *desc, const uint32_t *br_from,
    const uint32_t *br_to, const float *br_b, const float *br_fmax,
    const float *x_bus, const uint32_t *gen_bus, const float *gen_c2,
    const float *gen_c1, const float *p_min, const float *p_max,
    const float *p_load, uint32_t s_lo, uint32_t s_hi, float *pg_out,
    float *theta_out, float *flow_out, float *lmp_out, uint32_t *congested_out,
    float *obj_out, float *primal_res_out, float *dual_res_out,
    uint32_t *converged_out, uint32_t threads);
HIDDEN bm_status bm_power_validate_swing(
    const bm_power_swing_desc *desc, const float *m_inertia,
    const float *d_damp, const float *e_mag, const uint32_t *gen_flags,
    const float *y_g_banks, const float *y_b_banks, const float *p_mech,
    const float *delta0, const float *omega0, const float *t_fault,
    const float *t_clear, const uint32_t *pre_bank, const uint32_t *fault_bank,
    const uint32_t *post_bank);
HIDDEN bm_status bm_power_cpu_swing_range(
    const bm_power_swing_desc *desc, const float *m_inertia,
    const float *d_damp, const float *e_mag, const uint32_t *gen_flags,
    const float *y_g_banks, const float *y_b_banks, const float *p_mech,
    const float *delta0, const float *omega0, const float *t_fault,
    const float *t_clear, const uint32_t *pre_bank, const uint32_t *fault_bank,
    const uint32_t *post_bank, uint32_t s_lo, uint32_t s_hi, float *delta_out,
    float *omega_out, float *delta_traj_out, float *max_spread_out,
    float *cct_margin_out, float *energy_out, uint32_t *stable_out,
    uint32_t threads);
HIDDEN bm_status bm_power_validate_sc_1d(
    const bm_power_sc_desc *desc, const float *z0_re, const float *z0_im,
    const float *z1_re, const float *z1_im, const float *z2_re,
    const float *z2_im, const float *v_pre_re, const float *v_pre_im,
    const float *zf_re, const float *zf_im);
HIDDEN bm_status bm_power_scan_sc_nonfin(
    const bm_power_sc_desc *desc, const float *z0_re, const float *z0_im,
    const float *z1_re, const float *z1_im, const float *z2_re,
    const float *z2_im, uint32_t threads);
HIDDEN bm_status bm_power_validate_sc(
    const bm_power_sc_desc *desc, const float *z0_re, const float *z0_im,
    const float *z1_re, const float *z1_im, const float *z2_re,
    const float *z2_im, const float *v_pre_re, const float *v_pre_im,
    const float *zf_re, const float *zf_im);
HIDDEN bm_status bm_power_cpu_sc_range(
    const bm_power_sc_desc *desc, const float *z0_re, const float *z0_im,
    const float *z1_re, const float *z1_im, const float *z2_re,
    const float *z2_im, const float *v_pre_re, const float *v_pre_im,
    const float *zf_re, const float *zf_im, uint32_t k_lo, uint32_t k_hi,
    float *if3_re_out, float *if3_im_out, float *if3_mag_out,
    float *if_slg_re_out, float *if_slg_im_out, float *if_slg_mag_out,
    float *v_min_3ph_out, uint32_t *v_sag_3ph_out, float *v_max_slg_out,
    uint32_t *v_sag_slg_out, float *v_post_3ph_re_out, float *v_post_3ph_im_out,
    uint32_t threads);

// ---------------------------------------------------------------------------
// Constants, Validation Helpers, and Parameter Structs
// ---------------------------------------------------------------------------

#define PWR_SPIN_TIMEOUT_NS 60000000000ull
#define PWR_TG 256u
#define PWR_ST_RANGE 1u
#define PWR_ST_NONFIN 2u
#define PWR_MAX_SCRATCH_TOTAL ((uint64_t)4u << 30)
#define PWR_NR_MAX_SLOTS 256u

#define PWR_HETERO_CAL_CALLS 8u
#define PWR_HETERO_RATE_WEIGHT 0.40
#define PWR_HETERO_SNAP_RATIO 1.35
#define PWR_HETERO_OH_CAP_NS 200000ull
#define PWR_HETERO_MIN_FRAC 0.08
#define PWR_HETERO_MAX_FRAC 0.992
#define PWR_HETERO_HYSTERESIS 0.015
#define PWR_HETERO_INIT_FRAC 0.78
#define PWR_HETERO_RECAL_CALLS 64u
#define PWR_HETERO_PROBE_SHIFT_MAX 6u
#define PWR_HETERO_WALL_CREEP 0.97

enum {
    PWR_OP_YBUS = 0,
    PWR_OP_ACPF = 1,
    PWR_OP_CONT = 2,
    PWR_OP_DCOPF = 3,
    PWR_OP_SWING = 4,
    PWR_OP_SC = 5,
    PWR_OP_COUNT = 6
};

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_power_mode m)
{
    return m >= BM_POWER_AUTO && m <= BM_POWER_HETERO;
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

typedef struct pwr_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    uint64_t len;
} pwr_mtl_range;

static inline int mtl_ranges_overlap(pwr_mtl_range a, pwr_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0ull || b.len == 0ull ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (uint64_t)(b.off - a.off) < a.len;
    return (uint64_t)(a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const pwr_mtl_range *outs, size_t n_outs,
                              const pwr_mtl_range *ins, size_t n_ins)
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

static uint32_t resolve_threads(const bm_power_params *params, uint64_t work)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    const size_t cap = work > (1ull << 30) ? (size_t)(1ull << 30) : (size_t)work;
    uint32_t nt = bm_linalg_parts_for(cap);
    if (nt == 0u) nt = 1u;
    if (nt > BM_POWER_MAX_THREADS) nt = BM_POWER_MAX_THREADS;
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
    if ((f & PWR_ST_NONFIN) != 0u) return BM_ERR_NONFINITE;
    if ((f & PWR_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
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

// ---------------------------------------------------------------------------
// Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct pwr_ybus_p {
    uint32_t n_buses;
    uint32_t n_branches;
    uint32_t nnz;
    uint32_t n_scenarios;
    uint32_t s_lo;
    uint32_t s_hi;
    uint32_t mask; // 1=gs, 2=bs, 4=require_slack
    uint32_t pad0;
} pwr_ybus_p;

typedef struct pwr_acpf_p {
    uint32_t n_buses;
    uint32_t n_branches;
    uint32_t nnz;
    uint32_t n_scenarios;
    uint32_t s_lo;
    uint32_t s_hi;
    uint32_t algo;
    uint32_t max_iters;
    float tol;
    float min_v;
    float max_v;
    uint32_t mask; // 1=gs, 2=bs, 4=qlim, 8=has_bt_out
    uint32_t cur_iter;
    uint32_t n_slots;
    uint32_t pad0;
    uint32_t pad1;
} pwr_acpf_p;

typedef struct pwr_cont_p {
    uint32_t n_buses;
    uint32_t n_branches;
    uint32_t n_outages;
    uint32_t n_scenarios;
    uint32_t o_lo;
    uint32_t o_hi;
    uint32_t mask; // 1=lodf_out, 2=post_flow_out
    float island_tol;
} pwr_cont_p;

typedef struct pwr_dcopf_p {
    uint32_t n_buses;
    uint32_t n_branches;
    uint32_t n_gens;
    uint32_t n_scenarios;
    uint32_t s_lo;
    uint32_t s_hi;
    uint32_t slack_bus;
    uint32_t max_iters;
    float tol;
    float rho;
    float alpha;
    uint32_t cur_iter;
    uint32_t check_conv;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} pwr_dcopf_p;

typedef struct pwr_swing_p {
    uint32_t n_gens;
    uint32_t n_scenarios;
    uint32_t n_steps;
    uint32_t n_y_banks;
    uint32_t s_lo;
    uint32_t s_hi;
    uint32_t integ;
    uint32_t mask; // 1=gen_flags, 2=delta_traj_out
    float dt;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} pwr_swing_p;

typedef struct pwr_sc_p {
    uint32_t n_buses;
    uint32_t fault_type;
    uint32_t k_lo;
    uint32_t k_hi;
    float v_sag_thresh;
    uint32_t mask; // 1=has_z2, 2=has_zf, 4=has_vpost
    uint32_t pad0;
    uint32_t pad1;
} pwr_sc_p;

typedef struct pwr_sum_p {
    uint32_t n0;
    uint32_t n1;
    uint32_t kind; // 0=pair f32, 1=single f32
    uint32_t pad0;
} pwr_sum_p;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal 3.1 Shaders (MTLMathModeSafe, Zero Apple Compute)
// ---------------------------------------------------------------------------

static NSString *pwr_msl_part1(void)
{
    return @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "#define PWR_TG 256u\n"
    "#define PWR_ST_RANGE 1u\n"
    "#define PWR_ST_NONFIN 2u\n"
    "#define PWR_PI 3.14159265358979323846f\n"
    "#define PWR_SQRT3_HALF 0.86602540378443864676f\n"
    "#define PWR_BUS_PQ 0u\n"
    "#define PWR_BUS_PV 1u\n"
    "#define PWR_BUS_SLACK 2u\n"
    "#define PWR_GEN_INF 1u\n"
    "\n"
    "struct PwrBranch {\n"
    "    uint from_bus, to_bus;\n"
    "    float r, x, b_sh, tap, shift, f_max;\n"
    "};\n"
    "struct YbusP {\n"
    "    uint n_buses, n_branches, nnz, n_scenarios, s_lo, s_hi, mask, pad0;\n"
    "};\n"
    "struct AcpfP {\n"
    "    uint n_buses, n_branches, nnz, n_scenarios, s_lo, s_hi, algo, max_iters;\n"
    "    float tol, min_v, max_v;\n"
    "    uint mask, cur_iter, n_slots, pad0, pad1;\n"
    "};\n"
    "struct ContP {\n"
    "    uint n_buses, n_branches, n_outages, n_scenarios, o_lo, o_hi, mask;\n"
    "    float island_tol;\n"
    "};\n"
    "struct DcopfP {\n"
    "    uint n_buses, n_branches, n_gens, n_scenarios, s_lo, s_hi, slack_bus, max_iters;\n"
    "    float tol, rho, alpha;\n"
    "    uint cur_iter, check_conv, pad0, pad1, pad2;\n"
    "};\n"
    "struct SwingP {\n"
    "    uint n_gens, n_scenarios, n_steps, n_y_banks, s_lo, s_hi, integ, mask;\n"
    "    float dt;\n"
    "    uint pad0, pad1, pad2;\n"
    "};\n"
    "struct ScP {\n"
    "    uint n_buses, fault_type, k_lo, k_hi;\n"
    "    float v_sag_thresh;\n"
    "    uint mask, pad0, pad1;\n"
    "};\n"
    "struct SumP { uint n0, n1, kind, pad0; };\n"
    "\n"
    "static inline void st_or(device atomic_uint *st, uint bit) {\n"
    "    atomic_fetch_or_explicit(st, bit, memory_order_relaxed);\n"
    "}\n"
    "static inline void atomic_add_f32(device atomic_uint *dst, float val) {\n"
    "    if (val == 0.0f) return;\n"
    "    uint old_b = atomic_load_explicit(dst, memory_order_relaxed);\n"
    "    for (;;) {\n"
    "        float cur = as_type<float>(old_b);\n"
    "        float nxt = cur + val;\n"
    "        uint new_b = as_type<uint>(nxt);\n"
    "        if (atomic_compare_exchange_weak_explicit(\n"
    "                dst, &old_b, new_b, memory_order_relaxed, memory_order_relaxed)) break;\n"
    "    }\n"
    "}\n"
    "static inline void atomic_max_pos_f32(device atomic_uint *dst, float val) {\n"
    "    if (val <= 0.0f || !isfinite(val)) return;\n"
    "    atomic_fetch_max_explicit(dst, as_type<uint>(val), memory_order_relaxed);\n"
    "}\n"
    "static inline float2 df_two_sum(float a, float b) {\n"
    "    float s = a + b; float bb = s - a;\n"
    "    return float2(s, (a - (s - bb)) + (b - bb));\n"
    "}\n"
    "static inline float2 df_qsum(float a, float b) {\n"
    "    float s = a + b; return float2(s, b - (s - a));\n"
    "}\n"
    "static inline float2 df_add(float2 a, float2 b) {\n"
    "    float2 s = df_two_sum(a.x, b.x);\n"
    "    float2 t = df_two_sum(a.y, b.y);\n"
    "    float2 u = df_qsum(s.x, s.y + t.x);\n"
    "    return df_qsum(u.x, u.y + t.y);\n"
    "}\n"
    "static inline float2 df_add_f(float2 a, float b) {\n"
    "    float2 s = df_two_sum(a.x, b);\n"
    "    return df_qsum(s.x, s.y + a.y);\n"
    "}\n"
    "// Scale-free complex magnitude & division (zero G16 FTZ, zero overflow).\n"
    "static inline float cabs_safe(float re, float im) {\n"
    "    if (!isfinite(re) || !isfinite(im)) return NAN;\n"
    "    float m = fmax(fabs(re), fabs(im));\n"
    "    if (m == 0.0f) return 0.0f;\n"
    "    float sr = re / m, si = im / m;\n"
    "    return m * sqrt(sr * sr + si * si);\n"
    "}\n"
    "static inline int cdiv_safe(float ar, float ai, float br, float bi,\n"
    "                            thread float &qr, thread float &qi) {\n"
    "    if (!isfinite(ar) || !isfinite(ai) || !isfinite(br) || !isfinite(bi)) {\n"
    "        qr = NAN; qi = NAN; return -1;\n"
    "    }\n"
    "    float mb = fmax(fabs(br), fabs(bi));\n"
    "    if (mb == 0.0f) { qr = 0.0f; qi = 0.0f; return 0; }\n"
    "    float sr = br / mb, si = bi / mb;\n"
    "    float den = sr * sr + si * si;\n"
    "    float am = fmax(fabs(ar), fabs(ai));\n"
    "    if (am == 0.0f) { qr = 0.0f; qi = 0.0f; return 1; }\n"
    "    float rn = (ar / mb) * sr + (ai / mb) * si;\n"
    "    float in_v = (ai / mb) * sr - (ar / mb) * si;\n"
    "    if (isfinite(rn) && isfinite(in_v)) {\n"
    "        qr = rn / den; qi = in_v / den;\n"
    "    } else {\n"
    "        float sa = ar / am, sb = ai / am;\n"
    "        float sc = am / mb;\n"
    "        qr = ((sa * sr + sb * si) / den) * sc;\n"
    "        qi = ((sb * sr - sa * si) / den) * sc;\n"
    "    }\n"
    "    return (isfinite(qr) && isfinite(qi)) ? 1 : -1;\n"
    "}\n"
    "static inline int csr_find(device const uint *col_idx, uint lo, uint hi, uint col) {\n"
    "    uint l = lo, r = hi;\n"
    "    while (l < r) {\n"
    "        uint mid = l + ((r - l) >> 1u);\n"
    "        uint c = col_idx[mid];\n"
    "        if (c == col) return (int)mid;\n"
    "        if (c < col) l = mid + 1u; else r = mid;\n"
    "    }\n"
    "    return -1;\n"
    "}\n"
    "\n"
    "kernel void k_zero_u32(device uint *buf [[buffer(0)]], constant uint &n [[buffer(1)]],\n"
    "                       uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < n) buf[gid] = 0u;\n"
    "}\n"
    "kernel void k_summary(device const float *a [[buffer(0)]],\n"
    "                      device const float *b [[buffer(1)]],\n"
    "                      device const float *pri [[buffer(2)]],\n"
    "                      device const uint *st_buf [[buffer(3)]],\n"
    "                      device float *out [[buffer(4)]],\n"
    "                      constant SumP &p [[buffer(5)]],\n"
    "                      uint tid [[thread_position_in_threadgroup]],\n"
    "                      uint s_id [[thread_index_in_simdgroup]],\n"
    "                      uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    threadgroup float s_pk[8], s_sq[8];\n"
    "    uint fl = st_buf[0];\n"
    "    float pk = 0.0f;\n"
    "    uint cnt = p.n0;\n"
    "    for (uint i = tid; i < cnt; i += PWR_TG) {\n"
    "        float v = a[i];\n"
    "        if (!isfinite(v)) { fl |= PWR_ST_NONFIN; } else { pk = fmax(pk, fabs(v)); }\n"
    "        if (p.kind == 0u) {\n"
    "            float vb = b[i];\n"
    "            if (!isfinite(vb)) { fl |= PWR_ST_NONFIN; } else { pk = fmax(pk, fabs(vb)); }\n"
    "        }\n"
    "    }\n"
    "    pk = simd_max(pk);\n"
    "    if (s_id == 0u) s_pk[sg] = pk;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float mp = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) mp = fmax(mp, s_pk[k]);\n"
    "        s_pk[0] = mp;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float gpk = s_pk[0];\n"
    "    float ssq = 0.0f;\n"
    "    if (gpk > 0.0f) {\n"
    "        for (uint i = tid; i < cnt; i += PWR_TG) {\n"
    "            float v = a[i];\n"
    "            if (isfinite(v)) { float q = v / gpk; ssq += q * q; }\n"
    "            if (p.kind == 0u) {\n"
    "                float vb = b[i];\n"
    "                if (isfinite(vb)) { float q = vb / gpk; ssq += q * q; }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    ssq = simd_sum(ssq);\n"
    "    if (s_id == 0u) s_sq[sg] = ssq;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float pmax = 0.0f;\n"
    "    for (uint i = tid; i < p.n1; i += PWR_TG) {\n"
    "        float v = pri[i];\n"
    "        if (isfinite(v)) pmax = fmax(pmax, fabs(v));\n"
    "    }\n"
    "    pmax = simd_max(pmax);\n"
    "    threadgroup float s_pm[8];\n"
    "    if (s_id == 0u) s_pm[sg] = pmax;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float tsq = 0.0f, tpm = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) { tsq += s_sq[k]; tpm = fmax(tpm, s_pm[k]); }\n"
    "        float denom = float(cnt) * (p.kind == 0u ? 2.0f : 1.0f);\n"
    "        float rms = (gpk > 0.0f && denom > 0.0f) ? (gpk * sqrt(tsq / denom)) : 0.0f;\n"
    "        float sc = 0.0f;\n"
    "        if ((fl & PWR_ST_NONFIN) != 0u) sc = 1.0f;\n"
    "        else if ((fl & PWR_ST_RANGE) != 0u) sc = 2.0f;\n"
    "        out[0] = rms;\n"
    "        out[1] = gpk;\n"
    "        out[2] = tpm;\n"
    "        out[3] = sc;\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------- Pillar 1: Sparse CSR Y_bus & Kirchhoff Mismatch ----------------\n"
    "kernel void k_val_csr_ybus(device const PwrBranch *br [[buffer(0)]],\n"
    "                           device const float *gs [[buffer(1)]],\n"
    "                           device const float *bs [[buffer(2)]],\n"
    "                           device const uint *btype [[buffer(3)]],\n"
    "                           device const uint *rptr [[buffer(4)]],\n"
    "                           device const uint *cidx [[buffer(5)]],\n"
    "                           device atomic_uint *st [[buffer(6)]],\n"
    "                           constant YbusP &p [[buffer(7)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid == 0u) {\n"
    "        if (rptr[0] != 0u || rptr[p.n_buses] != p.nnz) st_or(st, PWR_ST_RANGE);\n"
    "        if ((p.mask & 4u) != 0u) {\n"
    "            uint sl = 0u;\n"
    "            for (uint i = 0u; i < p.n_buses; i++) sl += (btype[i] == PWR_BUS_SLACK ? 1u : 0u);\n"
    "            if (sl == 0u) st_or(st, PWR_ST_RANGE);\n"
    "        }\n"
    "    }\n"
    "    if (gid < p.n_buses) {\n"
    "        if ((p.mask & 1u) != 0u && !isfinite(gs[gid])) st_or(st, PWR_ST_NONFIN);\n"
    "        if ((p.mask & 2u) != 0u && !isfinite(bs[gid])) st_or(st, PWR_ST_NONFIN);\n"
    "        if (btype[gid] > PWR_BUS_SLACK) st_or(st, PWR_ST_RANGE);\n"
    "        uint lo = rptr[gid], hi = rptr[gid + 1u];\n"
    "        if (hi <= lo || hi > p.nnz) {\n"
    "            st_or(st, PWR_ST_RANGE);\n"
    "        } else {\n"
    "            bool has_d = false;\n"
    "            for (uint k = lo; k < hi; k++) {\n"
    "                uint c = cidx[k];\n"
    "                if (c >= p.n_buses || (k > lo && c <= cidx[k - 1u])) { st_or(st, PWR_ST_RANGE); break; }\n"
    "                if (c == gid) has_d = true;\n"
    "            }\n"
    "            if (!has_d) st_or(st, PWR_ST_RANGE);\n"
    "        }\n"
    "    }\n"
    "    if (gid < p.n_branches) {\n"
    "        PwrBranch b = br[gid];\n"
    "        if (!isfinite(b.r) || !isfinite(b.x) || !isfinite(b.b_sh) ||\n"
    "            !isfinite(b.tap) || !isfinite(b.shift) || !isfinite(b.f_max)) {\n"
    "            st_or(st, PWR_ST_NONFIN);\n"
    "        } else if (b.from_bus >= p.n_buses || b.to_bus >= p.n_buses ||\n"
    "                   b.from_bus == b.to_bus || (b.r == 0.0f && b.x == 0.0f) ||\n"
    "                   b.tap <= 0.0f || b.f_max < 0.0f) {\n"
    "            st_or(st, PWR_ST_RANGE);\n"
    "        } else if (rptr[p.n_buses] == p.nnz) {\n"
    "            uint lf = rptr[b.from_bus], hf = rptr[b.from_bus + 1u];\n"
    "            uint lt = rptr[b.to_bus], ht = rptr[b.to_bus + 1u];\n"
    "            if (hf > p.nnz || ht > p.nnz || lf >= hf || lt >= ht ||\n"
    "                csr_find(cidx, lf, hf, b.to_bus) < 0 ||\n"
    "                csr_find(cidx, lt, ht, b.from_bus) < 0) {\n"
    "                st_or(st, PWR_ST_RANGE);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void k_val_ybus_sc(device const float *vm [[buffer(0)]],\n"
    "                          device const float *va [[buffer(1)]],\n"
    "                          device const float *ps [[buffer(2)]],\n"
    "                          device const float *qs [[buffer(3)]],\n"
    "                          device atomic_uint *st [[buffer(4)]],\n"
    "                          constant YbusP &p [[buffer(5)]],\n"
    "                          uint gid [[thread_position_in_grid]]) {\n"
    "    uint span = (p.s_hi - p.s_lo) * p.n_buses;\n"
    "    if (gid >= span) return;\n"
    "    uint idx = p.s_lo * p.n_buses + gid;\n"
    "    float m = vm[idx], a = va[idx], pv = ps[idx], qv = qs[idx];\n"
    "    if (!isfinite(m) || !isfinite(a) || !isfinite(pv) || !isfinite(qv)) {\n"
    "        st_or(st, PWR_ST_NONFIN);\n"
    "    } else if (m < 0.0f || ((p.mask & 4u) != 0u && m == 0.0f)) {\n"
    "        st_or(st, PWR_ST_RANGE);\n"
    "    }\n"
    "}\n"
    "kernel void k_ybus_zero(device uint *st [[buffer(0)]],\n"
    "                        device uint *yg [[buffer(1)]],\n"
    "                        device uint *yb [[buffer(2)]],\n"
    "                        constant uint &nnz [[buffer(3)]],\n"
    "                        uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < 8u) st[gid] = 0u;\n"
    "    if (gid < nnz) { yg[gid] = 0u; yb[gid] = 0u; }\n"
    "}\n"
    "kernel void k_asm_ybus_all(device const PwrBranch *br [[buffer(0)]],\n"
    "                           device const float *gs [[buffer(1)]],\n"
    "                           device const float *bs [[buffer(2)]],\n"
    "                           device const uint *rptr [[buffer(3)]],\n"
    "                           device const uint *cidx [[buffer(4)]],\n"
    "                           device atomic_uint *yg [[buffer(5)]],\n"
    "                           device atomic_uint *yb [[buffer(6)]],\n"
    "                           device atomic_uint *st [[buffer(7)]],\n"
    "                           constant YbusP &p [[buffer(8)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    if (gid < p.n_buses && (p.mask & 3u) != 0u) {\n"
    "        int dp = csr_find(cidx, rptr[gid], rptr[gid + 1u], gid);\n"
    "        if (dp >= 0) {\n"
    "            if ((p.mask & 1u) != 0u) atomic_add_f32(yg + dp, gs[gid]);\n"
    "            if ((p.mask & 2u) != 0u) atomic_add_f32(yb + dp, bs[gid]);\n"
    "        }\n"
    "    }\n"
    "    if (gid < p.n_branches) {\n"
    "        PwrBranch b = br[gid];\n"
    "        float g = 0.0f, bv = 0.0f;\n"
    "        int ok = cdiv_safe(1.0f, 0.0f, b.r, b.x, g, bv);\n"
    "        if (ok < 0) { st_or(st, PWR_ST_NONFIN); return; }\n"
    "        if (ok == 0) { st_or(st, PWR_ST_RANGE); return; }\n"
    "        float bh = 0.5f * b.b_sh;\n"
    "        float ytt_g = g, ytt_b = bv + bh;\n"
    "        float a = b.tap;\n"
    "        float yff_g = (ytt_g / a) / a, yff_b = (ytt_b / a) / a;\n"
    "        float cp; float sp = sincos(b.shift, cp);\n"
    "        float yft_g = -(g * cp - bv * sp) / a;\n"
    "        float yft_b = -(g * sp + bv * cp) / a;\n"
    "        float ytf_g = -(g * cp + bv * sp) / a;\n"
    "        float ytf_b = -(bv * cp - g * sp) / a;\n"
    "        if (!isfinite(yff_g) || !isfinite(yff_b) || !isfinite(ytt_g) || !isfinite(ytt_b) ||\n"
    "            !isfinite(yft_g) || !isfinite(yft_b) || !isfinite(ytf_g) || !isfinite(ytf_b)) {\n"
    "            st_or(st, PWR_ST_NONFIN); return;\n"
    "        }\n"
    "        uint f = b.from_bus, t = b.to_bus;\n"
    "        int pff = csr_find(cidx, rptr[f], rptr[f + 1u], f);\n"
    "        int pft = csr_find(cidx, rptr[f], rptr[f + 1u], t);\n"
    "        int ptf = csr_find(cidx, rptr[t], rptr[t + 1u], f);\n"
    "        int ptt = csr_find(cidx, rptr[t], rptr[t + 1u], t);\n"
    "        if (pff < 0 || pft < 0 || ptf < 0 || ptt < 0) { st_or(st, PWR_ST_RANGE); return; }\n"
    "        atomic_add_f32(yg + pff, yff_g); atomic_add_f32(yb + pff, yff_b);\n"
    "        atomic_add_f32(yg + pft, yft_g); atomic_add_f32(yb + pft, yft_b);\n"
    "        atomic_add_f32(yg + ptf, ytf_g); atomic_add_f32(yb + ptf, ytf_b);\n"
    "        atomic_add_f32(yg + ptt, ytt_g); atomic_add_f32(yb + ptt, ytt_b);\n"
    "    }\n"
    "}\n"
    "kernel void k_asm_ybus_shunt(device const float *gs [[buffer(0)]],\n"
    "                             device const float *bs [[buffer(1)]],\n"
    "                             device const uint *rptr [[buffer(2)]],\n"
    "                             device const uint *cidx [[buffer(3)]],\n"
    "                             device atomic_uint *yg [[buffer(4)]],\n"
    "                             device atomic_uint *yb [[buffer(5)]],\n"
    "                             device const uint *st [[buffer(6)]],\n"
    "                             constant YbusP &p [[buffer(7)]],\n"
    "                             uint gid [[thread_position_in_grid]]) {\n"
    "    if (st[0] != 0u || gid >= p.n_buses) return;\n"
    "    int dp = csr_find(cidx, rptr[gid], rptr[gid + 1u], gid);\n"
    "    if (dp < 0) return;\n"
    "    if ((p.mask & 1u) != 0u) atomic_add_f32(yg + dp, gs[gid]);\n"
    "    if ((p.mask & 2u) != 0u) atomic_add_f32(yb + dp, bs[gid]);\n"
    "}\n"
    "kernel void k_asm_ybus_br(device const PwrBranch *br [[buffer(0)]],\n"
    "                          device const uint *rptr [[buffer(1)]],\n"
    "                          device const uint *cidx [[buffer(2)]],\n"
    "                          device atomic_uint *yg [[buffer(3)]],\n"
    "                          device atomic_uint *yb [[buffer(4)]],\n"
    "                          device atomic_uint *st [[buffer(5)]],\n"
    "                          constant YbusP &p [[buffer(6)]],\n"
    "                          uint gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u || gid >= p.n_branches) return;\n"
    "    PwrBranch b = br[gid];\n"
    "    float g = 0.0f, bv = 0.0f;\n"
    "    int ok = cdiv_safe(1.0f, 0.0f, b.r, b.x, g, bv);\n"
    "    if (ok < 0) { st_or(st, PWR_ST_NONFIN); return; }\n"
    "    if (ok == 0) { st_or(st, PWR_ST_RANGE); return; }\n"
    "    float bh = 0.5f * b.b_sh;\n"
    "    float ytt_g = g, ytt_b = bv + bh;\n"
    "    float a = b.tap;\n"
    "    float yff_g = (ytt_g / a) / a, yff_b = (ytt_b / a) / a;\n"
    "    float cp = cos(b.shift), sp = sin(b.shift);\n"
    "    float yft_g = -(g * cp - bv * sp) / a;\n"
    "    float yft_b = -(g * sp + bv * cp) / a;\n"
    "    float ytf_g = -(g * cp + bv * sp) / a;\n"
    "    float ytf_b = -(bv * cp - g * sp) / a;\n"
    "    if (!isfinite(yff_g) || !isfinite(yff_b) || !isfinite(ytt_g) || !isfinite(ytt_b) ||\n"
    "        !isfinite(yft_g) || !isfinite(yft_b) || !isfinite(ytf_g) || !isfinite(ytf_b)) {\n"
    "        st_or(st, PWR_ST_NONFIN); return;\n"
    "    }\n"
    "    uint f = b.from_bus, t = b.to_bus;\n"
    "    int pff = csr_find(cidx, rptr[f], rptr[f + 1u], f);\n"
    "    int pft = csr_find(cidx, rptr[f], rptr[f + 1u], t);\n"
    "    int ptf = csr_find(cidx, rptr[t], rptr[t + 1u], f);\n"
    "    int ptt = csr_find(cidx, rptr[t], rptr[t + 1u], t);\n"
    "    if (pff < 0 || pft < 0 || ptf < 0 || ptt < 0) { st_or(st, PWR_ST_RANGE); return; }\n"
    "    atomic_add_f32(yg + pff, yff_g); atomic_add_f32(yb + pff, yff_b);\n"
    "    atomic_add_f32(yg + pft, yft_g); atomic_add_f32(yb + pft, yft_b);\n"
    "    atomic_add_f32(yg + ptf, ytf_g); atomic_add_f32(yb + ptf, ytf_b);\n"
    "    atomic_add_f32(yg + ptt, ytt_g); atomic_add_f32(yb + ptt, ytt_b);\n"
    "}\n"
    "kernel void k_ybus_mis_tg(device const uint *btype [[buffer(0)]],\n"
    "                          device const uint *rptr [[buffer(1)]],\n"
    "                          device const uint *cidx [[buffer(2)]],\n"
    "                          device const float *yg [[buffer(3)]],\n"
    "                          device const float *yb [[buffer(4)]],\n"
    "                          device const float *vm [[buffer(5)]],\n"
    "                          device const float *va [[buffer(6)]],\n"
    "                          device const float *ps [[buffer(7)]],\n"
    "                          device const float *qs [[buffer(8)]],\n"
    "                          device float *pc [[buffer(9)]],\n"
    "                          device float *qc [[buffer(10)]],\n"
    "                          device float *dp [[buffer(11)]],\n"
    "                          device float *dq [[buffer(12)]],\n"
    "                          device atomic_uint *max_mis [[buffer(13)]],\n"
    "                          device atomic_uint *st [[buffer(14)]],\n"
    "                          constant YbusP &p [[buffer(15)]],\n"
    "                          threadgroup float2 *vrect [[threadgroup(0)]],\n"
    "                          uint tgid [[threadgroup_position_in_grid]],\n"
    "                          uint tid [[thread_position_in_threadgroup]],\n"
    "                          uint s_id [[thread_index_in_simdgroup]],\n"
    "                          uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    uint st0 = atomic_load_explicit(st, memory_order_relaxed);\n"
    "    if ((st0 & PWR_ST_NONFIN) != 0u) return;\n"
    "    uint s = p.s_lo + tgid;\n"
    "    if (s >= p.s_hi) return;\n"
    "    uint n = p.n_buses;\n"
    "    uint base = s * n;\n"
    "    if (st0 != 0u) {\n"
    "        // CSR/topology reported RANGE: scan scenario inputs for NONFINITE priority only.\n"
    "        for (uint i = tid; i < n; i += PWR_TG) {\n"
    "            if (!isfinite(vm[base + i]) || !isfinite(va[base + i]) ||\n"
    "                !isfinite(ps[base + i]) || !isfinite(qs[base + i])) {\n"
    "                st_or(st, PWR_ST_NONFIN);\n"
    "            }\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    if (tid == 0u) atomic_store_explicit(max_mis + s, 0u, memory_order_relaxed);\n"
    "    uint lbad = 0u;\n"
    "    for (uint i = tid; i < n; i += PWR_TG) {\n"
    "        float m = vm[base + i], a = va[base + i];\n"
    "        float pv = ps[base + i], qv = qs[base + i];\n"
    "        if (!isfinite(m) || !isfinite(a) || !isfinite(pv) || !isfinite(qv)) {\n"
    "            st_or(st, PWR_ST_NONFIN);\n"
    "            lbad = 2u;\n"
    "        } else if (m < 0.0f) {\n"
    "            st_or(st, PWR_ST_RANGE);\n"
    "            lbad |= 1u;\n"
    "        } else {\n"
    "            float ca; float sa = sincos(a, ca);\n"
    "            vrect[i] = float2(m * ca, m * sa);\n"
    "        }\n"
    "    }\n"
    "    threadgroup uint s_bad[8];\n"
    "    lbad = simd_max(lbad);\n"
    "    if (s_id == 0u) s_bad[sg] = lbad;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint any_bad = 0u;\n"
    "    for (uint w = 0u; w < 8u; w++) any_bad |= s_bad[w];\n"
    "    if (any_bad != 0u) return;\n"
    "    float tmax = 0.0f;\n"
    "    for (uint i = tid; i < n; i += PWR_TG) {\n"
    "        uint p0 = rptr[i], p1 = rptr[i + 1u];\n"
    "        float ir = 0.0f, ii = 0.0f;\n"
    "        for (uint k = p0; k < p1; k++) {\n"
    "            uint j = cidx[k];\n"
    "            float g = yg[k], bv = yb[k];\n"
    "            float2 vj = vrect[j];\n"
    "            ir = fma(g, vj.x, fma(-bv, vj.y, ir));\n"
    "            ii = fma(g, vj.y, fma(bv, vj.x, ii));\n"
    "        }\n"
    "        float2 vi = vrect[i];\n"
    "        float pi = fma(vi.x, ir, vi.y * ii);\n"
    "        float qi = fma(vi.y, ir, -vi.x * ii);\n"
    "        pc[base + i] = pi;\n"
    "        qc[base + i] = qi;\n"
    "        uint bt = btype[i];\n"
    "        float dpv = (bt == PWR_BUS_SLACK) ? 0.0f : (ps[base + i] - pi);\n"
    "        float dqv = (bt == PWR_BUS_PQ) ? (qs[base + i] - qi) : 0.0f;\n"
    "        dp[base + i] = dpv;\n"
    "        dq[base + i] = dqv;\n"
    "        if (!isfinite(pi) || !isfinite(qi) || !isfinite(dpv) || !isfinite(dqv)) {\n"
    "            st_or(st, PWR_ST_NONFIN);\n"
    "        } else {\n"
    "            tmax = fmax(tmax, fmax(fabs(dpv), fabs(dqv)));\n"
    "        }\n"
    "    }\n"
    "    tmax = simd_max(tmax);\n"
    "    if (s_id == 0u) atomic_max_pos_f32(max_mis + s, tmax);\n"
    "}\n"
    "kernel void k_ybus_rect_large(device const float *vm [[buffer(0)]],\n"
    "                              device const float *va [[buffer(1)]],\n"
    "                              device float2 *vrect [[buffer(2)]],\n"
    "                              device atomic_uint *st [[buffer(3)]],\n"
    "                              constant YbusP &p [[buffer(4)]],\n"
    "                              uint gid [[thread_position_in_grid]]) {\n"
    "    uint st0 = atomic_load_explicit(st, memory_order_relaxed);\n"
    "    uint span = (p.s_hi - p.s_lo) * p.n_buses;\n"
    "    if ((st0 & PWR_ST_NONFIN) != 0u || gid >= span) return;\n"
    "    uint idx = p.s_lo * p.n_buses + gid;\n"
    "    float m = vm[idx], a = va[idx];\n"
    "    if (!isfinite(m) || !isfinite(a)) { st_or(st, PWR_ST_NONFIN); return; }\n"
    "    if (m < 0.0f) { st_or(st, PWR_ST_RANGE); return; }\n"
    "    if (st0 != 0u) return;\n"
    "    float ca; float sa = sincos(a, ca);\n"
    "    vrect[gid] = float2(m * ca, m * sa);\n"
    "}\n"
    "kernel void k_ybus_mis_large(device const uint *btype [[buffer(0)]],\n"
    "                             device const uint *rptr [[buffer(1)]],\n"
    "                             device const uint *cidx [[buffer(2)]],\n"
    "                             device const float *yg [[buffer(3)]],\n"
    "                             device const float *yb [[buffer(4)]],\n"
    "                             device const float2 *vrect [[buffer(5)]],\n"
    "                             device const float *ps [[buffer(6)]],\n"
    "                             device const float *qs [[buffer(7)]],\n"
    "                             device float *pc [[buffer(8)]],\n"
    "                             device float *qc [[buffer(9)]],\n"
    "                             device float *dp [[buffer(10)]],\n"
    "                             device float *dq [[buffer(11)]],\n"
    "                             device atomic_uint *max_mis [[buffer(12)]],\n"
    "                             device atomic_uint *st [[buffer(13)]],\n"
    "                             constant YbusP &p [[buffer(14)]],\n"
    "                             uint tgid [[threadgroup_position_in_grid]],\n"
    "                             uint tid [[thread_position_in_threadgroup]],\n"
    "                             uint s_id [[thread_index_in_simdgroup]]) {\n"
    "    uint st0 = atomic_load_explicit(st, memory_order_relaxed);\n"
    "    if ((st0 & PWR_ST_NONFIN) != 0u) return;\n"
    "    uint s = p.s_lo + tgid;\n"
    "    if (s >= p.s_hi) return;\n"
    "    uint n = p.n_buses;\n"
    "    uint base = s * n;\n"
    "    if (st0 != 0u) {\n"
    "        for (uint i = tid; i < n; i += PWR_TG) {\n"
    "            if (!isfinite(ps[base + i]) || !isfinite(qs[base + i])) {\n"
    "                st_or(st, PWR_ST_NONFIN);\n"
    "            }\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    uint rbase = tgid * n;\n"
    "    if (tid == 0u) atomic_store_explicit(max_mis + s, 0u, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float tmax = 0.0f;\n"
    "    for (uint i = tid; i < n; i += PWR_TG) {\n"
    "        float pv = ps[base + i], qv = qs[base + i];\n"
    "        if (!isfinite(pv) || !isfinite(qv)) { st_or(st, PWR_ST_NONFIN); continue; }\n"
    "        uint p0 = rptr[i], p1 = rptr[i + 1u];\n"
    "        float ir = 0.0f, ii = 0.0f;\n"
    "        for (uint k = p0; k < p1; k++) {\n"
    "            uint j = cidx[k];\n"
    "            float g = yg[k], bv = yb[k];\n"
    "            float2 vj = vrect[rbase + j];\n"
    "            ir = fma(g, vj.x, fma(-bv, vj.y, ir));\n"
    "            ii = fma(g, vj.y, fma(bv, vj.x, ii));\n"
    "        }\n"
    "        float2 vi = vrect[rbase + i];\n"
    "        float pi = fma(vi.x, ir, vi.y * ii);\n"
    "        float qi = fma(vi.y, ir, -vi.x * ii);\n"
    "        pc[base + i] = pi; qc[base + i] = qi;\n"
    "        uint bt = btype[i];\n"
    "        float dpv = (bt == PWR_BUS_SLACK) ? 0.0f : (pv - pi);\n"
    "        float dqv = (bt == PWR_BUS_PQ) ? (qv - qi) : 0.0f;\n"
    "        dp[base + i] = dpv; dq[base + i] = dqv;\n"
    "        if (!isfinite(pi) || !isfinite(qi) || !isfinite(dpv) || !isfinite(dqv)) {\n"
    "            st_or(st, PWR_ST_NONFIN);\n"
    "        } else {\n"
    "            tmax = fmax(tmax, fmax(fabs(dpv), fabs(dqv)));\n"
    "        }\n"
    "    }\n"
    "    tmax = simd_max(tmax);\n"
    "    if (s_id == 0u) atomic_max_pos_f32(max_mis + s, tmax);\n"
    "}\n";
}

static NSString *pwr_msl_part2(void)
{
    return @
    "// ---------------- Pillar 2: Polar NR & Stott-Alsac FDLF (XB/BX) ----------------\n"
    "kernel void k_val_acpf_qlim(device const float *qmin [[buffer(0)]],\n"
    "                            device const float *qmax [[buffer(1)]],\n"
    "                            device atomic_uint *st [[buffer(2)]],\n"
    "                            constant AcpfP &p [[buffer(3)]],\n"
    "                            uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= p.n_buses) return;\n"
    "    float lo = qmin[gid], hi = qmax[gid];\n"
    "    if (!isfinite(lo) || !isfinite(hi)) st_or(st, PWR_ST_NONFIN);\n"
    "    else if (lo > hi) st_or(st, PWR_ST_RANGE);\n"
    "}\n"
    "// 1 TG (256 threads): builds p_map, q_map, meta[0]=np, meta[1]=nq, Bp, Bpp.\n"
    "kernel void k_fdlf_build_mat(device const PwrBranch *br [[buffer(0)]],\n"
    "                             device const float *bs [[buffer(1)]],\n"
    "                             device const uint *btype [[buffer(2)]],\n"
    "                             device uint *p_map [[buffer(3)]],\n"
    "                             device uint *q_map [[buffer(4)]],\n"
    "                             device uint *meta [[buffer(5)]],\n"
    "                             device float *bp [[buffer(6)]],\n"
    "                             device float *bpp [[buffer(7)]],\n"
    "                             device atomic_uint *st [[buffer(8)]],\n"
    "                             constant AcpfP &p [[buffer(9)]],\n"
    "                             uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint n = p.n_buses;\n"
    "    if (tid == 0u) {\n"
    "        uint np = 0u, nq = 0u;\n"
    "        for (uint i = 0u; i < n; i++) {\n"
    "            p_map[i] = (btype[i] != PWR_BUS_SLACK) ? np++ : 0xFFFFFFFFu;\n"
    "            q_map[i] = (btype[i] == PWR_BUS_PQ) ? nq++ : 0xFFFFFFFFu;\n"
    "        }\n"
    "        meta[0] = np; meta[1] = nq;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    uint np = meta[0], nq = meta[1];\n"
    "    for (uint i = tid; i < np * np; i += PWR_TG) bp[i] = 0.0f;\n"
    "    for (uint i = tid; i < nq * nq; i += PWR_TG) bpp[i] = 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    if (tid == 0u) {\n"
    "        if ((p.mask & 2u) != 0u && nq > 0u) {\n"
    "            for (uint i = 0u; i < n; i++) {\n"
    "                uint qi = q_map[i];\n"
    "                if (qi != 0xFFFFFFFFu) bpp[qi * nq + qi] -= bs[i];\n"
    "            }\n"
    "        }\n"
    "        for (uint e = 0u; e < p.n_branches; e++) {\n"
    "            PwrBranch b = br[e];\n"
    "            float m = fmax(fabs(b.r), fabs(b.x));\n"
    "            float sr = b.r / m, sx = b.x / m;\n"
    "            float den = sr * sr + sx * sx;\n"
    "            float b_full = ((b.x / m) / den) / m;\n"
    "            float b_no_r = (fabs(b.x) > 1e-6f * m) ? (1.0f / b.x) : b_full;\n"
    "            float bp_e = (p.algo == 1u) ? b_no_r : b_full;\n"
    "            float bpp_e = (p.algo == 1u) ? b_full : b_no_r;\n"
    "            if (np > 0u) {\n"
    "                uint pf = p_map[b.from_bus], pt = p_map[b.to_bus];\n"
    "                if (pf != 0xFFFFFFFFu) bp[pf * np + pf] += bp_e;\n"
    "                if (pt != 0xFFFFFFFFu) bp[pt * np + pt] += bp_e;\n"
    "                if (pf != 0xFFFFFFFFu && pt != 0xFFFFFFFFu) {\n"
    "                    bp[pf * np + pt] -= bp_e;\n"
    "                    bp[pt * np + pf] -= bp_e;\n"
    "                }\n"
    "            }\n"
    "            if (nq > 0u) {\n"
    "                uint qf = q_map[b.from_bus], qt = q_map[b.to_bus];\n"
    "                float btt = bpp_e - 0.5f * b.b_sh;\n"
    "                float bff = (btt / b.tap) / b.tap;\n"
    "                float bft = bpp_e / b.tap;\n"
    "                if (qf != 0xFFFFFFFFu) bpp[qf * nq + qf] += bff;\n"
    "                if (qt != 0xFFFFFFFFu) bpp[qt * nq + qt] += btt;\n"
    "                if (qf != 0xFFFFFFFFu && qt != 0xFFFFFFFFu) {\n"
    "                    bpp[qf * nq + qt] -= bft;\n"
    "                    bpp[qt * nq + qf] -= bft;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// 1 TG (256 threads) inverts an n x n matrix in place (a -> inv) via\n"
    "// partial-pivoting Gauss-Jordan with TG-SRAM row/col cache and full n*n parallelism.\n"
    "kernel void k_dense_invert(device float *a [[buffer(0)]],\n"
    "                           device float *inv [[buffer(1)]],\n"
    "                           device const uint *dim_buf [[buffer(2)]],\n"
    "                           constant uint &dim_idx [[buffer(3)]],\n"
    "                           device atomic_uint *st [[buffer(4)]],\n"
    "                           uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint n = dim_buf[dim_idx];\n"
    "    if (n == 0u) return;\n"
    "    uint nn = n * n;\n"
    "    for (uint idx = tid; idx < nn; idx += PWR_TG) {\n"
    "        uint r = idx / n, c = idx - r * n;\n"
    "        inv[idx] = (r == c) ? 1.0f : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    threadgroup float s_ak[512], s_ik[512], s_col[512];\n"
    "    threadgroup uint s_pr;\n"
    "    threadgroup uint s_bad;\n"
    "    if (tid == 0u) s_bad = 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint k = 0u; k < n; k++) {\n"
    "        if (tid == 0u) {\n"
    "            uint pr = k;\n"
    "            float mx = fabs(a[k * n + k]);\n"
    "            if (!isfinite(mx)) { s_bad = PWR_ST_NONFIN; }\n"
    "            else {\n"
    "                for (uint i = k + 1u; i < n; i++) {\n"
    "                    float v = a[i * n + k];\n"
    "                    if (!isfinite(v)) { s_bad = PWR_ST_NONFIN; break; }\n"
    "                    if (fabs(v) > mx) { mx = fabs(v); pr = i; }\n"
    "                }\n"
    "                if (s_bad == 0u && mx == 0.0f) s_bad = PWR_ST_RANGE;\n"
    "            }\n"
    "            s_pr = pr;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint bad = s_bad;\n"
    "        uint pr = s_pr;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (bad != 0u) {\n"
    "            if (tid == 0u) st_or(st, bad);\n"
    "            return;\n"
    "        }\n"
    "        if (pr != k) {\n"
    "            for (uint j = tid; j < n; j += PWR_TG) {\n"
    "                float t = a[k * n + j]; a[k * n + j] = a[pr * n + j]; a[pr * n + j] = t;\n"
    "                t = inv[k * n + j]; inv[k * n + j] = inv[pr * n + j]; inv[pr * n + j] = t;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device);\n"
    "        }\n"
    "        float piv = a[k * n + k];\n"
    "        if (n <= 512u) {\n"
    "            for (uint j = tid; j < n; j += PWR_TG) {\n"
    "                float akj = (j >= k) ? (a[k * n + j] / piv) : 0.0f;\n"
    "                float ikj = inv[k * n + j] / piv;\n"
    "                if (j >= k) a[k * n + j] = akj;\n"
    "                inv[k * n + j] = ikj;\n"
    "                s_ak[j] = akj;\n"
    "                s_ik[j] = ikj;\n"
    "                s_col[j] = a[j * n + k];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            for (uint idx = tid; idx < nn; idx += PWR_TG) {\n"
    "                uint i = idx / n, j = idx - i * n;\n"
    "                if (i == k) continue;\n"
    "                float f = s_col[i];\n"
    "                if (f == 0.0f) continue;\n"
    "                if (j > k) a[idx] = fma(-f, s_ak[j], a[idx]);\n"
    "                inv[idx] = fma(-f, s_ik[j], inv[idx]);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device);\n"
    "        } else {\n"
    "            threadgroup_barrier(mem_flags::mem_device);\n"
    "            for (uint j = tid; j < n; j += PWR_TG) {\n"
    "                if (j >= k) a[k * n + j] = a[k * n + j] / piv;\n"
    "                inv[k * n + j] = inv[k * n + j] / piv;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device);\n"
    "            for (uint i = 0u; i < n; i++) {\n"
    "                if (i == k) continue;\n"
    "                float f = a[i * n + k];\n"
    "                if (f == 0.0f) continue;\n"
    "                for (uint j = tid; j < n; j += PWR_TG) {\n"
    "                    if (j > k) a[i * n + j] = fma(-f, a[k * n + j], a[i * n + j]);\n"
    "                    inv[i * n + j] = fma(-f, inv[k * n + j], inv[i * n + j]);\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device);\n"
    "        }\n"
    "    }\n"
    "    for (uint idx = tid; idx < nn; idx += PWR_TG) {\n"
    "        if (!isfinite(inv[idx])) st_or(st, PWR_ST_NONFIN);\n"
    "    }\n"
    "}\n"
    "kernel void k_fdlf_init(device const float *vm0 [[buffer(0)]],\n"
    "                        device const float *va0 [[buffer(1)]],\n"
    "                        device float *vm [[buffer(2)]],\n"
    "                        device float *va [[buffer(3)]],\n"
    "                        device uint *iters [[buffer(4)]],\n"
    "                        device uint *conv [[buffer(5)]],\n"
    "                        device const uint *btype [[buffer(6)]],\n"
    "                        device uint *bt_out [[buffer(7)]],\n"
    "                        device const uint *st [[buffer(8)]],\n"
    "                        constant AcpfP &p [[buffer(9)]],\n"
    "                        uint gid [[thread_position_in_grid]]) {\n"
    "    if (st[0] != 0u) return;\n"
    "    uint span = p.s_hi - p.s_lo;\n"
    "    uint tot = span * p.n_buses;\n"
    "    if (gid < tot) {\n"
    "        uint s = p.s_lo + gid / p.n_buses;\n"
    "        uint i = gid % p.n_buses;\n"
    "        uint idx = s * p.n_buses + i;\n"
    "        vm[idx] = vm0[idx];\n"
    "        va[idx] = va0[idx];\n"
    "        if ((p.mask & 8u) != 0u) bt_out[idx] = btype[i];\n"
    "    }\n"
    "    if (gid < span) {\n"
    "        uint s = p.s_lo + gid;\n"
    "        iters[s] = 0u;\n"
    "        conv[s] = 0u;\n"
    "    }\n"
    "}\n"
    "// Indirect dispatch helper: if active_cnt[0] == 0, set grid_x = 0.\n"
    "kernel void k_set_ind_grid(device const uint *act [[buffer(0)]],\n"
    "                           device const uint *st [[buffer(1)]],\n"
    "                           device uint *ind [[buffer(2)]],\n"
    "                           constant uint3 &grid_xyz [[buffer(3)]]) {\n"
    "    bool run = (st[0] == 0u && act[0] > 0u);\n"
    "    ind[0] = run ? grid_xyz.x : 0u;\n"
    "    ind[1] = run ? grid_xyz.y : 0u;\n"
    "    ind[2] = run ? grid_xyz.z : 0u;\n"
    "}\n"
    "// FDLF P-step: 1 TG per scenario (tg_x = 32/64/128/256), evaluates P,Q,\n"
    "// checks convergence, fills rhs_p[slot, np] = (p_spec - P) / |V|.\n"
    "kernel void k_fdlf_p_step(device const uint *btype [[buffer(0)]],\n"
    "                          device const uint *rptr [[buffer(1)]],\n"
    "                          device const uint *cidx [[buffer(2)]],\n"
    "                          device const float *yg [[buffer(3)]],\n"
    "                          device const float *yb [[buffer(4)]],\n"
    "                          device const uint *p_map [[buffer(5)]],\n"
    "                          device const uint *meta [[buffer(6)]],\n"
    "                          device const float *vm [[buffer(7)]],\n"
    "                          device const float *va [[buffer(8)]],\n"
    "                          device const float *ps [[buffer(9)]],\n"
    "                          device const float *qs [[buffer(10)]],\n"
    "                          device float *pc [[buffer(11)]],\n"
    "                          device float *qc [[buffer(12)]],\n"
    "                          device float *rhs_p [[buffer(13)]],\n"
    "                          device float *max_mis [[buffer(14)]],\n"
    "                          device uint *iters [[buffer(15)]],\n"
    "                          device uint *conv [[buffer(16)]],\n"
    "                          device atomic_uint *act_cnt [[buffer(17)]],\n"
    "                          device atomic_uint *st [[buffer(18)]],\n"
    "                          constant AcpfP &p [[buffer(19)]],\n"
    "                          uint tgid [[threadgroup_position_in_grid]],\n"
    "                          uint tid [[thread_position_in_threadgroup]],\n"
    "                          uint tgsz [[threads_per_threadgroup]],\n"
    "                          uint s_id [[thread_index_in_simdgroup]],\n"
    "                          uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    uint s = p.s_lo + tgid;\n"
    "    if (s >= p.s_hi) return;\n"
    "    if (conv[s] != 0u) return;\n"
    "    uint n = p.n_buses;\n"
    "    uint np = meta[0];\n"
    "    uint base = s * n;\n"
    "    threadgroup float2 vrect[512];\n"
    "    threadgroup float s_mm[8];\n"
    "    for (uint i = tid; i < n; i += tgsz) {\n"
    "        float m = vm[base + i], a = va[base + i];\n"
    "        vrect[i] = float2(m * cos(a), m * sin(a));\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float tmax = 0.0f;\n"
    "    for (uint i = tid; i < n; i += tgsz) {\n"
    "        uint p0 = rptr[i], p1 = rptr[i + 1u];\n"
    "        float ir = 0.0f, ii = 0.0f;\n"
    "        for (uint k = p0; k < p1; k++) {\n"
    "            uint j = cidx[k];\n"
    "            float2 vj = vrect[j];\n"
    "            ir = fma(yg[k], vj.x, fma(-yb[k], vj.y, ir));\n"
    "            ii = fma(yg[k], vj.y, fma(yb[k], vj.x, ii));\n"
    "        }\n"
    "        float2 vi = vrect[i];\n"
    "        float pi = fma(vi.x, ir, vi.y * ii);\n"
    "        float qi = fma(vi.y, ir, -vi.x * ii);\n"
    "        pc[base + i] = pi; qc[base + i] = qi;\n"
    "        uint bt = btype[i];\n"
    "        float dpv = (bt == PWR_BUS_SLACK) ? 0.0f : (ps[base + i] - pi);\n"
    "        float dqv = (bt == PWR_BUS_PQ) ? (qs[base + i] - qi) : 0.0f;\n"
    "        if (!isfinite(pi) || !isfinite(qi) || !isfinite(dpv) || !isfinite(dqv)) {\n"
    "            st_or(st, PWR_ST_NONFIN);\n"
    "        } else {\n"
    "            tmax = fmax(tmax, fmax(fabs(dpv), fabs(dqv)));\n"
    "        }\n"
    "        uint p_idx = p_map[i];\n"
    "        if (p_idx != 0xFFFFFFFFu) {\n"
    "            rhs_p[tgid * np + p_idx] = dpv / vm[base + i];\n"
    "        }\n"
    "    }\n"
    "    tmax = simd_max(tmax);\n"
    "    if (s_id == 0u) s_mm[sg] = tmax;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint nsg = (tgsz + 31u) >> 5u;\n"
    "        float mm = 0.0f;\n"
    "        for (uint k = 0u; k < nsg; k++) mm = fmax(mm, s_mm[k]);\n"
    "        max_mis[s] = mm;\n"
    "        if (mm <= p.tol) {\n"
    "            conv[s] = 1u;\n"
    "        } else if (p.cur_iter < p.max_iters) {\n"
    "            iters[s] = p.cur_iter + 1u;\n"
    "            atomic_fetch_add_explicit(act_cnt, 1u, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// 4-scenario-per-TG register-blocked persistent TG-SRAM FDLF solver for n <= 128:\n"
    "// 4x fewer L1/L2 reads of Bp_inv, Bpp_inv, and CSR Y_bus + 4-wide float4 FMA ILP!\n"
    "kernel void k_fdlf_tg4_solve(device const uint *btype [[buffer(0)]],\n"
    "                             device const uint *rptr [[buffer(1)]],\n"
    "                             device const uint *cidx [[buffer(2)]],\n"
    "                             device const float *yg [[buffer(3)]],\n"
    "                             device const float *yb [[buffer(4)]],\n"
    "                             device const uint *p_map [[buffer(5)]],\n"
    "                             device const uint *q_map [[buffer(6)]],\n"
    "                             device const uint *meta [[buffer(7)]],\n"
    "                             device const float *bp_inv [[buffer(8)]],\n"
    "                             device const float *bpp_inv [[buffer(9)]],\n"
    "                             device const float *vm0 [[buffer(10)]],\n"
    "                             device const float *va0 [[buffer(11)]],\n"
    "                             device const float *ps [[buffer(12)]],\n"
    "                             device const float *qs [[buffer(13)]],\n"
    "                             device float *vm_out [[buffer(14)]],\n"
    "                             device float *va_out [[buffer(15)]],\n"
    "                             device float *pc_out [[buffer(16)]],\n"
    "                             device float *qc_out [[buffer(17)]],\n"
    "                             device float *max_mis [[buffer(18)]],\n"
    "                             device uint *iters [[buffer(19)]],\n"
    "                             device uint *conv [[buffer(20)]],\n"
    "                             device uint *bt_out [[buffer(21)]],\n"
    "                             device atomic_uint *st [[buffer(22)]],\n"
    "                             constant AcpfP &p [[buffer(23)]],\n"
    "                             uint tgid [[threadgroup_position_in_grid]],\n"
    "                             uint tid [[thread_position_in_threadgroup]],\n"
    "                             uint tgsz [[threads_per_threadgroup]],\n"
    "                             uint s_id [[thread_index_in_simdgroup]],\n"
    "                             uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    uint st0 = atomic_load_explicit(st, memory_order_relaxed);\n"
    "    if ((st0 & PWR_ST_NONFIN) != 0u) return;\n"
    "    uint s0 = p.s_lo + tgid * 4u;\n"
    "    if (s0 >= p.s_hi) return;\n"
    "    uint nloc = min(4u, p.s_hi - s0);\n"
    "    uint n = p.n_buses;\n"
    "    uint np = meta[0], nq = meta[1];\n"
    "    uint nsg = (tgsz + 31u) >> 5u;\n"
    "    threadgroup float4 s_vr[128], s_vi[128], s_rhs[128], s_red[8];\n"
    "    threadgroup uint s_um[8];\n"
    "    bool live = (tid < n);\n"
    "    uint bt = live ? btype[tid] : 0u;\n"
    "    uint p0 = live ? rptr[tid] : 0u;\n"
    "    uint p1 = live ? rptr[tid + 1u] : 0u;\n"
    "    uint pidx = live ? p_map[tid] : 0xFFFFFFFFu;\n"
    "    uint qidx = live ? q_map[tid] : 0xFFFFFFFFu;\n"
    "    float4 psi = float4(0.0f), qsi = float4(0.0f);\n"
    "    float4 vm = float4(1.0f), va = float4(0.0f);\n"
    "    uint in_err = 0u;\n"
    "    if (live) {\n"
    "        for (uint q = 0u; q < nloc; q++) {\n"
    "            uint idx = (s0 + q) * n + tid;\n"
    "            float pv = ps[idx], qv = qs[idx];\n"
    "            float mv = vm0[idx], av = va0[idx];\n"
    "            if (!isfinite(pv) || !isfinite(qv) || !isfinite(mv) || !isfinite(av)) in_err |= 2u;\n"
    "            else if (mv <= 0.0f) in_err |= 1u;\n"
    "            psi[q] = pv; qsi[q] = qv;\n"
    "            vm[q] = mv; va[q] = av;\n"
    "        }\n"
    "    }\n"
    "    in_err = simd_or(in_err);\n"
    "    uint any_in = in_err;\n"
    "    if (nsg > 1u) {\n"
    "        if (s_id == 0u) s_um[sg] = in_err;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        any_in = 0u;\n"
    "        for (uint w = 0u; w < nsg; w++) any_in |= s_um[w];\n"
    "    }\n"
    "    if (any_in != 0u) {\n"
    "        if (tid == 0u) {\n"
    "            if ((any_in & 2u) != 0u) st_or(st, PWR_ST_NONFIN);\n"
    "            if ((any_in & 1u) != 0u) st_or(st, PWR_ST_RANGE);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    if (st0 != 0u) return;\n"
    "    float4 pi_sv = float4(0.0f), qi_sv = float4(0.0f);\n"
    "    float4 last_mm = float4(0.0f);\n"
    "    uint4 used_it = uint4(0u), cv_flag = uint4(0u);\n"
    "    uint act = (1u << nloc) - 1u;\n"
    "    uint nf_mask = 0u;\n"
    "    for (uint it = 0u; it <= p.max_iters && act != 0u; it++) {\n"
    "        if (live) {\n"
    "            float4 ca; float4 sa = sincos(va, ca);\n"
    "            s_vr[tid] = vm * ca; s_vi[tid] = vm * sa;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float4 ir = float4(0.0f), ii = float4(0.0f);\n"
    "        if (live) {\n"
    "            for (uint k = p0; k < p1; k++) {\n"
    "                uint j = cidx[k];\n"
    "                float g = yg[k], bv = yb[k];\n"
    "                float4 vrj = s_vr[j], vij = s_vi[j];\n"
    "                ir = fma(g, vrj, fma(-bv, vij, ir));\n"
    "                ii = fma(g, vij, fma(bv, vrj, ii));\n"
    "            }\n"
    "        }\n"
    "        float4 vri = live ? s_vr[tid] : float4(0.0f);\n"
    "        float4 vii = live ? s_vi[tid] : float4(0.0f);\n"
    "        float4 pi = fma(vri, ir, vii * ii);\n"
    "        float4 qi = fma(vii, ir, -vri * ii);\n"
    "        bool4 ab = bool4((act & 1u) != 0u, (act & 2u) != 0u, (act & 4u) != 0u, (act & 8u) != 0u);\n"
    "        pi_sv = select(pi_sv, pi, ab);\n"
    "        qi_sv = select(qi_sv, qi, ab);\n"
    "        float4 dpv = (live && bt != PWR_BUS_SLACK) ? (psi - pi) : float4(0.0f);\n"
    "        float4 dqv = (live && bt == PWR_BUS_PQ) ? (qsi - qi) : float4(0.0f);\n"
    "        float4 mm_t = float4(0.0f);\n"
    "        if (live) {\n"
    "            for (uint q = 0u; q < nloc; q++) {\n"
    "                if ((act & (1u << q)) == 0u) continue;\n"
    "                bool bad = !isfinite(pi[q]) || !isfinite(qi[q]) || !isfinite(dpv[q]) || !isfinite(dqv[q]);\n"
    "                mm_t[q] = bad ? INFINITY : fmax(fabs(dpv[q]), fabs(dqv[q]));\n"
    "            }\n"
    "        }\n"
    "        float4 mm = float4(simd_max(mm_t.x), simd_max(mm_t.y), simd_max(mm_t.z), simd_max(mm_t.w));\n"
    "        if (nsg > 1u) {\n"
    "            if (s_id == 0u) s_red[sg] = mm;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            mm = float4(0.0f);\n"
    "            for (uint w = 0u; w < nsg; w++) mm = fmax(mm, s_red[w]);\n"
    "        }\n"
    "        for (uint q = 0u; q < nloc; q++) {\n"
    "            if ((act & (1u << q)) == 0u) continue;\n"
    "            used_it[q] = it; last_mm[q] = mm[q];\n"
    "            if (!isfinite(mm[q])) { nf_mask |= (1u << q); act &= ~(1u << q); }\n"
    "            else if (mm[q] <= p.tol) { cv_flag[q] = 1u; act &= ~(1u << q); }\n"
    "            else if (it == p.max_iters) { act &= ~(1u << q); }\n"
    "        }\n"
    "        if (act == 0u) break;\n"
    "        ab = bool4((act & 1u) != 0u, (act & 2u) != 0u, (act & 4u) != 0u, (act & 8u) != 0u);\n"
    "        if (pidx != 0xFFFFFFFFu) s_rhs[pidx] = dpv / vm;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (pidx != 0xFFFFFFFFu) {\n"
    "            float4 dth = float4(0.0f);\n"
    "            uint j = 0u;\n"
    "            for (; j + 4u <= np; j += 4u) {\n"
    "                dth = fma(bp_inv[(j + 0u) * np + pidx], s_rhs[j + 0u], dth);\n"
    "                dth = fma(bp_inv[(j + 1u) * np + pidx], s_rhs[j + 1u], dth);\n"
    "                dth = fma(bp_inv[(j + 2u) * np + pidx], s_rhs[j + 2u], dth);\n"
    "                dth = fma(bp_inv[(j + 3u) * np + pidx], s_rhs[j + 3u], dth);\n"
    "            }\n"
    "            for (; j < np; j++) dth = fma(bp_inv[j * np + pidx], s_rhs[j], dth);\n"
    "            va = select(va, va + dth, ab);\n"
    "        }\n"
    "        if (nq > 0u) {\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (live) {\n"
    "                float4 ca; float4 sa = sincos(va, ca);\n"
    "                s_vr[tid] = vm * ca; s_vi[tid] = vm * sa;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint q_nf = 0u;\n"
    "            if (qidx != 0xFFFFFFFFu) {\n"
    "                float4 qir = float4(0.0f), qii = float4(0.0f);\n"
    "                for (uint k = p0; k < p1; k++) {\n"
    "                    uint j = cidx[k];\n"
    "                    float g = yg[k], bv = yb[k];\n"
    "                    float4 vrj = s_vr[j], vij = s_vi[j];\n"
    "                    qir = fma(g, vrj, fma(-bv, vij, qir));\n"
    "                    qii = fma(g, vij, fma(bv, vrj, qii));\n"
    "                }\n"
    "                float4 qv = fma(s_vi[tid], qir, -s_vr[tid] * qii);\n"
    "                float4 rq = (qsi - qv) / vm;\n"
    "                for (uint q = 0u; q < nloc; q++) {\n"
    "                    if ((act & (1u << q)) != 0u && !isfinite(rq[q])) q_nf |= (1u << q);\n"
    "                }\n"
    "                s_rhs[qidx] = rq;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (qidx != 0xFFFFFFFFu) {\n"
    "                float4 dv = float4(0.0f);\n"
    "                uint j = 0u;\n"
    "                for (; j + 4u <= nq; j += 4u) {\n"
    "                    dv = fma(bpp_inv[(j + 0u) * nq + qidx], s_rhs[j + 0u], dv);\n"
    "                    dv = fma(bpp_inv[(j + 1u) * nq + qidx], s_rhs[j + 1u], dv);\n"
    "                    dv = fma(bpp_inv[(j + 2u) * nq + qidx], s_rhs[j + 2u], dv);\n"
    "                    dv = fma(bpp_inv[(j + 3u) * nq + qidx], s_rhs[j + 3u], dv);\n"
    "                }\n"
    "                for (; j < nq; j++) dv = fma(bpp_inv[j * nq + qidx], s_rhs[j], dv);\n"
    "                float4 nv = vm + dv;\n"
    "                for (uint q = 0u; q < nloc; q++) {\n"
    "                    if ((act & (1u << q)) == 0u) continue;\n"
    "                    float v = nv[q];\n"
    "                    if (!isfinite(v)) q_nf |= (1u << q);\n"
    "                    else {\n"
    "                        if (v < p.min_v) v = p.min_v;\n"
    "                        if (v > p.max_v) v = p.max_v;\n"
    "                        vm[q] = v;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            q_nf = simd_or(q_nf);\n"
    "            uint any_qnf = q_nf;\n"
    "            if (nsg > 1u) {\n"
    "                if (s_id == 0u) s_um[sg] = q_nf;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                any_qnf = 0u;\n"
    "                for (uint w = 0u; w < nsg; w++) any_qnf |= s_um[w];\n"
    "            }\n"
    "            if (any_qnf != 0u) {\n"
    "                for (uint q = 0u; q < nloc; q++) {\n"
    "                    if ((any_qnf & (1u << q)) != 0u) used_it[q] = it + 1u;\n"
    "                }\n"
    "                nf_mask |= any_qnf;\n"
    "                act &= ~any_qnf;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (live) {\n"
    "        for (uint q = 0u; q < nloc; q++) {\n"
    "            uint idx = (s0 + q) * n + tid;\n"
    "            vm_out[idx] = vm[q]; va_out[idx] = va[q];\n"
    "            pc_out[idx] = pi_sv[q]; qc_out[idx] = qi_sv[q];\n"
    "            if ((p.mask & 8u) != 0u) bt_out[idx] = bt;\n"
    "        }\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        if (nf_mask != 0u) st_or(st, PWR_ST_NONFIN);\n"
    "        for (uint q = 0u; q < nloc; q++) {\n"
    "            uint s = s0 + q;\n"
    "            if ((nf_mask & (1u << q)) != 0u) {\n"
    "                max_mis[s] = NAN; iters[s] = used_it[q]; conv[s] = 0u;\n"
    "            } else {\n"
    "                max_mis[s] = last_mm[q]; iters[s] = used_it[q]; conv[s] = cv_flag[q];\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// Persistent single-dispatch TG-SRAM FDLF solver for n <= 256 (1 TG per scenario).\n"
    "kernel void k_fdlf_tg_solve(device const uint *btype [[buffer(0)]],\n"
    "                            device const uint *rptr [[buffer(1)]],\n"
    "                            device const uint *cidx [[buffer(2)]],\n"
    "                            device const float *yg [[buffer(3)]],\n"
    "                            device const float *yb [[buffer(4)]],\n"
    "                            device const uint *p_map [[buffer(5)]],\n"
    "                            device const uint *q_map [[buffer(6)]],\n"
    "                            device const uint *meta [[buffer(7)]],\n"
    "                            device const float *bp_inv [[buffer(8)]],\n"
    "                            device const float *bpp_inv [[buffer(9)]],\n"
    "                            device const float *vm0 [[buffer(10)]],\n"
    "                            device const float *va0 [[buffer(11)]],\n"
    "                            device const float *ps [[buffer(12)]],\n"
    "                            device const float *qs [[buffer(13)]],\n"
    "                            device float *vm_out [[buffer(14)]],\n"
    "                            device float *va_out [[buffer(15)]],\n"
    "                            device float *pc_out [[buffer(16)]],\n"
    "                            device float *qc_out [[buffer(17)]],\n"
    "                            device float *max_mis [[buffer(18)]],\n"
    "                            device uint *iters [[buffer(19)]],\n"
    "                            device uint *conv [[buffer(20)]],\n"
    "                            device uint *bt_out [[buffer(21)]],\n"
    "                            device atomic_uint *st [[buffer(22)]],\n"
    "                            constant AcpfP &p [[buffer(23)]],\n"
    "                            uint tgid [[threadgroup_position_in_grid]],\n"
    "                            uint tid [[thread_position_in_threadgroup]],\n"
    "                            uint tgsz [[threads_per_threadgroup]],\n"
    "                            uint s_id [[thread_index_in_simdgroup]],\n"
    "                            uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    uint st0 = atomic_load_explicit(st, memory_order_relaxed);\n"
    "    if ((st0 & PWR_ST_NONFIN) != 0u) return;\n"
    "    uint s = p.s_lo + tgid;\n"
    "    if (s >= p.s_hi) return;\n"
    "    uint n = p.n_buses;\n"
    "    uint np = meta[0], nq = meta[1];\n"
    "    uint base = s * n;\n"
    "    uint nsg = (tgsz + 31u) >> 5u;\n"
    "    threadgroup float s_vr[256], s_vi[256], s_rhs[256], s_red[8];\n"
    "    threadgroup uint s_um[8];\n"
    "    bool live = (tid < n);\n"
    "    uint bt = live ? btype[tid] : 0u;\n"
    "    uint p0 = live ? rptr[tid] : 0u;\n"
    "    uint p1 = live ? rptr[tid + 1u] : 0u;\n"
    "    uint pidx = live ? p_map[tid] : 0xFFFFFFFFu;\n"
    "    uint qidx = live ? q_map[tid] : 0xFFFFFFFFu;\n"
    "    float psi = live ? ps[base + tid] : 0.0f;\n"
    "    float qsi = live ? qs[base + tid] : 0.0f;\n"
    "    float vm = live ? vm0[base + tid] : 1.0f;\n"
    "    float va = live ? va0[base + tid] : 0.0f;\n"
    "    uint in_err = 0u;\n"
    "    if (live) {\n"
    "        if (!isfinite(psi) || !isfinite(qsi) || !isfinite(vm) || !isfinite(va)) in_err = 2u;\n"
    "        else if (vm <= 0.0f) in_err = 1u;\n"
    "    }\n"
    "    in_err = simd_or(in_err);\n"
    "    uint any_in = in_err;\n"
    "    if (nsg > 1u) {\n"
    "        if (s_id == 0u) s_um[sg] = in_err;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        any_in = 0u;\n"
    "        for (uint w = 0u; w < nsg; w++) any_in |= s_um[w];\n"
    "    }\n"
    "    if (any_in != 0u) {\n"
    "        if (tid == 0u) {\n"
    "            if ((any_in & 2u) != 0u) st_or(st, PWR_ST_NONFIN);\n"
    "            if ((any_in & 1u) != 0u) st_or(st, PWR_ST_RANGE);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    if (st0 != 0u) return;\n"
    "    float pi = 0.0f, qi = 0.0f;\n"
    "    uint used_it = 0u, cv_flag = 0u;\n"
    "    float last_mm = 0.0f;\n"
    "    bool nonfin = false;\n"
    "    for (uint it = 0u; it <= p.max_iters; it++) {\n"
    "        if (live) {\n"
    "            float ca; float sa = sincos(va, ca);\n"
    "            s_vr[tid] = vm * ca; s_vi[tid] = vm * sa;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float ir = 0.0f, ii = 0.0f;\n"
    "        if (live) {\n"
    "            for (uint k = p0; k < p1; k++) {\n"
    "                uint j = cidx[k];\n"
    "                float g = yg[k], bv = yb[k];\n"
    "                float vrj = s_vr[j], vij = s_vi[j];\n"
    "                ir = fma(g, vrj, fma(-bv, vij, ir));\n"
    "                ii = fma(g, vij, fma(bv, vrj, ii));\n"
    "            }\n"
    "            float vri = s_vr[tid], vii = s_vi[tid];\n"
    "            pi = fma(vri, ir, vii * ii);\n"
    "            qi = fma(vii, ir, -vri * ii);\n"
    "        }\n"
    "        float dpv = (live && bt != PWR_BUS_SLACK) ? (psi - pi) : 0.0f;\n"
    "        float dqv = (live && bt == PWR_BUS_PQ) ? (qsi - qi) : 0.0f;\n"
    "        bool nf = live && (!isfinite(pi) || !isfinite(qi) || !isfinite(dpv) || !isfinite(dqv));\n"
    "        float mm_t = nf ? INFINITY : fmax(fabs(dpv), fabs(dqv));\n"
    "        mm_t = simd_max(mm_t);\n"
    "        float mm = mm_t;\n"
    "        if (nsg > 1u) {\n"
    "            if (s_id == 0u) s_red[sg] = mm_t;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            mm = 0.0f;\n"
    "            for (uint w = 0u; w < nsg; w++) mm = fmax(mm, s_red[w]);\n"
    "        }\n"
    "        used_it = it;\n"
    "        last_mm = mm;\n"
    "        if (!isfinite(mm)) { nonfin = true; break; }\n"
    "        if (mm <= p.tol) { cv_flag = 1u; break; }\n"
    "        if (it == p.max_iters) break;\n"
    "        // Half-step 1: dtheta = Bp_inv^T * (dP / |V|) (Bp_inv is symmetric -> contiguous reads!)\n"
    "        if (pidx != 0xFFFFFFFFu) s_rhs[pidx] = dpv / vm;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (pidx != 0xFFFFFFFFu) {\n"
    "            float dth = 0.0f;\n"
    "            uint j = 0u;\n"
    "            for (; j + 4u <= np; j += 4u) {\n"
    "                dth = fma(bp_inv[(j + 0u) * np + pidx], s_rhs[j + 0u], dth);\n"
    "                dth = fma(bp_inv[(j + 1u) * np + pidx], s_rhs[j + 1u], dth);\n"
    "                dth = fma(bp_inv[(j + 2u) * np + pidx], s_rhs[j + 2u], dth);\n"
    "                dth = fma(bp_inv[(j + 3u) * np + pidx], s_rhs[j + 3u], dth);\n"
    "            }\n"
    "            for (; j < np; j++) dth = fma(bp_inv[j * np + pidx], s_rhs[j], dth);\n"
    "            va += dth;\n"
    "        }\n"
    "        // Half-step 2: re-eval Q and update V = clamp(V + Bpp_inv^T * (dQ / |V|))\n"
    "        if (nq > 0u) {\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (live) {\n"
    "                float ca; float sa = sincos(va, ca);\n"
    "                s_vr[tid] = vm * ca; s_vi[tid] = vm * sa;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float q_nf = 0.0f;\n"
    "            if (qidx != 0xFFFFFFFFu) {\n"
    "                float qir = 0.0f, qii = 0.0f;\n"
    "                for (uint k = p0; k < p1; k++) {\n"
    "                    uint j = cidx[k];\n"
    "                    float g = yg[k], bv = yb[k];\n"
    "                    float vrj = s_vr[j], vij = s_vi[j];\n"
    "                    qir = fma(g, vrj, fma(-bv, vij, qir));\n"
    "                    qii = fma(g, vij, fma(bv, vrj, qii));\n"
    "                }\n"
    "                float qv = fma(s_vi[tid], qir, -s_vr[tid] * qii);\n"
    "                float rq = (qsi - qv) / vm;\n"
    "                if (!isfinite(rq)) q_nf = 1.0f;\n"
    "                s_rhs[qidx] = rq;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (qidx != 0xFFFFFFFFu) {\n"
    "                float dv = 0.0f;\n"
    "                uint j = 0u;\n"
    "                for (; j + 4u <= nq; j += 4u) {\n"
    "                    dv = fma(bpp_inv[(j + 0u) * nq + qidx], s_rhs[j + 0u], dv);\n"
    "                    dv = fma(bpp_inv[(j + 1u) * nq + qidx], s_rhs[j + 1u], dv);\n"
    "                    dv = fma(bpp_inv[(j + 2u) * nq + qidx], s_rhs[j + 2u], dv);\n"
    "                    dv = fma(bpp_inv[(j + 3u) * nq + qidx], s_rhs[j + 3u], dv);\n"
    "                }\n"
    "                for (; j < nq; j++) dv = fma(bpp_inv[j * nq + qidx], s_rhs[j], dv);\n"
    "                float nv = vm + dv;\n"
    "                if (!isfinite(nv)) q_nf = 1.0f;\n"
    "                else {\n"
    "                    if (nv < p.min_v) nv = p.min_v;\n"
    "                    if (nv > p.max_v) nv = p.max_v;\n"
    "                    vm = nv;\n"
    "                }\n"
    "            }\n"
    "            q_nf = simd_max(q_nf);\n"
    "            float any_qnf = q_nf;\n"
    "            if (nsg > 1u) {\n"
    "                if (s_id == 0u) s_red[sg] = q_nf;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                any_qnf = 0.0f;\n"
    "                for (uint w = 0u; w < nsg; w++) any_qnf = fmax(any_qnf, s_red[w]);\n"
    "            }\n"
    "            if (any_qnf > 0.0f) { nonfin = true; used_it = it + 1u; break; }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (live) {\n"
    "        vm_out[base + tid] = vm; va_out[base + tid] = va;\n"
    "        pc_out[base + tid] = pi; qc_out[base + tid] = qi;\n"
    "        if ((p.mask & 8u) != 0u) bt_out[base + tid] = bt;\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        if (nonfin) {\n"
    "            st_or(st, PWR_ST_NONFIN);\n"
    "            max_mis[s] = NAN; iters[s] = used_it; conv[s] = 0u;\n"
    "        } else {\n"
    "            max_mis[s] = last_mm; iters[s] = used_it; conv[s] = cv_flag;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// FDLF Q-step: evaluates Q with updated theta, fills rhs_q[slot, nq].\n"
    "kernel void k_fdlf_q_step(device const uint *btype [[buffer(0)]],\n"
    "                          device const uint *rptr [[buffer(1)]],\n"
    "                          device const uint *cidx [[buffer(2)]],\n"
    "                          device const float *yg [[buffer(3)]],\n"
    "                          device const float *yb [[buffer(4)]],\n"
    "                          device const uint *q_map [[buffer(5)]],\n"
    "                          device const uint *meta [[buffer(6)]],\n"
    "                          device const float *vm [[buffer(7)]],\n"
    "                          device const float *va [[buffer(8)]],\n"
    "                          device const float *qs [[buffer(9)]],\n"
    "                          device float *rhs_q [[buffer(10)]],\n"
    "                          device const uint *conv [[buffer(11)]],\n"
    "                          device atomic_uint *st [[buffer(12)]],\n"
    "                          constant AcpfP &p [[buffer(13)]],\n"
    "                          uint tgid [[threadgroup_position_in_grid]],\n"
    "                          uint tid [[thread_position_in_threadgroup]],\n"
    "                          uint tgsz [[threads_per_threadgroup]]) {\n"
    "    uint s = p.s_lo + tgid;\n"
    "    if (s >= p.s_hi || conv[s] != 0u) return;\n"
    "    uint n = p.n_buses;\n"
    "    uint nq = meta[1];\n"
    "    if (nq == 0u) return;\n"
    "    uint base = s * n;\n"
    "    threadgroup float2 vrect[512];\n"
    "    for (uint i = tid; i < n; i += tgsz) {\n"
    "        float m = vm[base + i], a = va[base + i];\n"
    "        vrect[i] = float2(m * cos(a), m * sin(a));\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint i = tid; i < n; i += tgsz) {\n"
    "        uint q_idx = q_map[i];\n"
    "        if (q_idx == 0xFFFFFFFFu) continue;\n"
    "        uint p0 = rptr[i], p1 = rptr[i + 1u];\n"
    "        float ir = 0.0f, ii = 0.0f;\n"
    "        for (uint k = p0; k < p1; k++) {\n"
    "            uint j = cidx[k];\n"
    "            float2 vj = vrect[j];\n"
    "            ir = fma(yg[k], vj.x, fma(-yb[k], vj.y, ir));\n"
    "            ii = fma(yg[k], vj.y, fma(yb[k], vj.x, ii));\n"
    "        }\n"
    "        float2 vi = vrect[i];\n"
    "        float qi = fma(vi.y, ir, -vi.x * ii);\n"
    "        float dqv = qs[base + i] - qi;\n"
    "        if (!isfinite(dqv)) st_or(st, PWR_ST_NONFIN);\n"
    "        rhs_q[tgid * nq + q_idx] = dqv / vm[base + i];\n"
    "    }\n"
    "}\n"
    "// Fused batched MMA update: delta[span, dim] = rhs[span, dim] * M_inv[dim, dim]^T\n"
    "// and immediately updates va or vm (clamped) for active scenarios.\n"
    "// Uses 32x32 tile (4 simdgroups = 128 threads, 16x16 per simdgroup) with simdgroup_float8x8!\n"
    "kernel void k_fdlf_mma_upd(device const float *rhs [[buffer(0)]],\n"
    "                           device const float *minv [[buffer(1)]],\n"
    "                           device const uint *idx_map [[buffer(2)]],\n"
    "                           device const uint *meta [[buffer(3)]],\n"
    "                           device float *state [[buffer(4)]],\n"
    "                           device const uint *conv [[buffer(5)]],\n"
    "                           device atomic_uint *st [[buffer(6)]],\n"
    "                           constant AcpfP &p [[buffer(7)]],\n"
    "                           constant uint &is_v [[buffer(8)]],\n"
    "                           uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                           uint tid [[thread_index_in_threadgroup]],\n"
    "                           uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    uint dim = meta[is_v];\n"
    "    uint span = p.s_hi - p.s_lo;\n"
    "    uint r0 = tgid.y * 32u;\n"
    "    uint c0 = tgid.x * 32u;\n"
    "    if (dim == 0u || r0 >= span || c0 >= dim) return;\n"
    "    threadgroup float As[32][36];\n"
    "    threadgroup float Bs[32][36];\n"
    "    threadgroup float Cs[32][36];\n"
    "    uint sg_r = (sg >> 1u) * 16u;\n"
    "    uint sg_c = (sg & 1u) * 16u;\n"
    "    simdgroup_float8x8 acc00 = simdgroup_float8x8(0.0f);\n"
    "    simdgroup_float8x8 acc01 = simdgroup_float8x8(0.0f);\n"
    "    simdgroup_float8x8 acc10 = simdgroup_float8x8(0.0f);\n"
    "    simdgroup_float8x8 acc11 = simdgroup_float8x8(0.0f);\n"
    "    for (uint k0 = 0u; k0 < dim; k0 += 32u) {\n"
    "        for (uint e = tid; e < 1024u; e += 128u) {\n"
    "            uint lr = e >> 5u, lc = e & 31u;\n"
    "            uint gr = r0 + lr, gk = k0 + lc;\n"
    "            As[lr][lc] = (gr < span && gk < dim) ? rhs[gr * dim + gk] : 0.0f;\n"
    "            // minv is row-major [dim, dim]; we want (rhs * minv^T)[gr, c0+lc] = sum_k rhs[gr,k]*minv[c0+lc,k]\n"
    "            // Store Bs[k_local][c_local] = minv[c0 + lc, k0 + lr]\n"
    "            uint gc = c0 + lc, gkb = k0 + lr;\n"
    "            Bs[lr][lc] = (gc < dim && gkb < dim) ? minv[gc * dim + gkb] : 0.0f;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
    "            simdgroup_float8x8 a0, a1, b0, b1;\n"
    "            simdgroup_load(a0, &As[sg_r][kk], 36u);\n"
    "            simdgroup_load(a1, &As[sg_r + 8u][kk], 36u);\n"
    "            simdgroup_load(b0, &Bs[kk][sg_c], 36u);\n"
    "            simdgroup_load(b1, &Bs[kk][sg_c + 8u], 36u);\n"
    "            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);\n"
    "            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);\n"
    "            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);\n"
    "            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    simdgroup_store(acc00, &Cs[sg_r][sg_c], 36u);\n"
    "    simdgroup_store(acc01, &Cs[sg_r][sg_c + 8u], 36u);\n"
    "    simdgroup_store(acc10, &Cs[sg_r + 8u][sg_c], 36u);\n"
    "    simdgroup_store(acc11, &Cs[sg_r + 8u][sg_c + 8u], 36u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    // Build reverse map from compact [0..dim) -> bus_idx in TG memory.\n"
    "    threadgroup uint rev[32];\n"
    "    for (uint b = tid; b < p.n_buses; b += 128u) {\n"
    "        uint m = idx_map[b];\n"
    "        if (m >= c0 && m < c0 + 32u && m < dim) rev[m - c0] = b;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint e = tid; e < 1024u; e += 128u) {\n"
    "        uint lr = e >> 5u, lc = e & 31u;\n"
    "        uint gr = r0 + lr, gc = c0 + lc;\n"
    "        if (gr < span && gc < dim) {\n"
    "            uint s = p.s_lo + gr;\n"
    "            if (conv[s] == 0u) {\n"
    "                uint bus = rev[lc];\n"
    "                uint idx = s * p.n_buses + bus;\n"
    "                float nv = state[idx] + Cs[lr][lc];\n"
    "                if (!isfinite(nv)) {\n"
    "                    st_or(st, PWR_ST_NONFIN);\n"
    "                } else {\n"
    "                    if (is_v != 0u) {\n"
    "                        if (nv < p.min_v) nv = p.min_v;\n"
    "                        if (nv > p.max_v) nv = p.max_v;\n"
    "                    }\n"
    "                    state[idx] = nv;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// General single-CB solver for Polar Newton-Raphson (BM_POWER_ACPF_NR) and\n"
    "// PV-to-PQ Q-limit-enforced FDLF (1 TG of 256 threads per slot, up to 256 slots).\n"
    "kernel void k_acpf_nr_solve(device const PwrBranch *br [[buffer(0)]],\n"
    "                            device const float *bs [[buffer(1)]],\n"
    "                            device const uint *btype [[buffer(2)]],\n"
    "                            device const uint *rptr [[buffer(3)]],\n"
    "                            device const uint *cidx [[buffer(4)]],\n"
    "                            device const float *yg [[buffer(5)]],\n"
    "                            device const float *yb [[buffer(6)]],\n"
    "                            device const float *vm0 [[buffer(7)]],\n"
    "                            device const float *va0 [[buffer(8)]],\n"
    "                            device const float *ps [[buffer(9)]],\n"
    "                            device const float *qs [[buffer(10)]],\n"
    "                            device const float *qmin [[buffer(11)]],\n"
    "                            device const float *qmax [[buffer(12)]],\n"
    "                            device float *vm_out [[buffer(13)]],\n"
    "                            device float *va_out [[buffer(14)]],\n"
    "                            device float *pc_out [[buffer(15)]],\n"
    "                            device float *qc_out [[buffer(16)]],\n"
    "                            device float *max_mis [[buffer(17)]],\n"
    "                            device uint *iters [[buffer(18)]],\n"
    "                            device uint *conv [[buffer(19)]],\n"
    "                            device uint *bt_out [[buffer(20)]],\n"
    "                            device float *jac_pool [[buffer(21)]],\n"
    "                            device atomic_uint *st [[buffer(22)]],\n"
    "                            constant AcpfP &p [[buffer(23)]],\n"
    "                            uint tgid [[threadgroup_position_in_grid]],\n"
    "                            uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint n = p.n_buses;\n"
    "    uint max_ndof = (p.algo == 0u) ? (2u * n) : n;\n"
    "    device float *jac = jac_pool + (ulong)tgid * (ulong)max_ndof * (ulong)max_ndof;\n"
    "    threadgroup float t_vm[512], t_va[512], t_pc[512], t_qc[512];\n"
    "    threadgroup float t_vr[512], t_vi[512], t_qs[512], t_dg[512], t_db[512];\n"
    "    threadgroup float t_rhs[1024], t_vm2[512], t_va2[512];\n"
    "    threadgroup uchar t_bt[512];\n"
    "    threadgroup ushort t_pm[512], t_qm[512];\n"
    "    threadgroup uint s_ctrl[6]; // 0=np, 1=nq, 2=pr, 3=flag(stop/bad), 4=conv, 5=it_used\n"
    "    threadgroup float s_mm;\n"
    "    for (uint i = tid; i < n; i += PWR_TG) {\n"
    "        int dp = csr_find(cidx, rptr[i], rptr[i + 1u], i);\n"
    "        t_dg[i] = (dp >= 0) ? yg[dp] : 0.0f;\n"
    "        t_db[i] = (dp >= 0) ? yb[dp] : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = p.s_lo + tgid; s < p.s_hi; s += p.n_slots) {\n"
    "        uint base = s * n;\n"
    "        for (uint i = tid; i < n; i += PWR_TG) {\n"
    "            t_vm[i] = vm0[base + i];\n"
    "            t_va[i] = va0[base + i];\n"
    "            t_qs[i] = qs[base + i];\n"
    "            t_bt[i] = (uchar)btype[i];\n"
    "        }\n"
    "        if (tid == 0u) { s_ctrl[3] = 0u; s_ctrl[4] = 0u; s_ctrl[5] = 0u; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        // Initial P, Q eval.\n"
    "        for (uint i = tid; i < n; i += PWR_TG) {\n"
    "            t_vr[i] = t_vm[i] * cos(t_va[i]);\n"
    "            t_vi[i] = t_vm[i] * sin(t_va[i]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint i = tid; i < n; i += PWR_TG) {\n"
    "            uint p0 = rptr[i], p1 = rptr[i + 1u];\n"
    "            float ir = 0.0f, ii = 0.0f;\n"
    "            for (uint k = p0; k < p1; k++) {\n"
    "                uint j = cidx[k];\n"
    "                ir = fma(yg[k], t_vr[j], fma(-yb[k], t_vi[j], ir));\n"
    "                ii = fma(yg[k], t_vi[j], fma(yb[k], t_vr[j], ii));\n"
    "            }\n"
    "            t_pc[i] = fma(t_vr[i], ir, t_vi[i] * ii);\n"
    "            t_qc[i] = fma(t_vi[i], ir, -t_vr[i] * ii);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float mm = 0.0f;\n"
    "            for (uint i = 0u; i < n; i++) {\n"
    "                if (!isfinite(t_pc[i]) || !isfinite(t_qc[i])) { s_ctrl[3] = 2u; break; }\n"
    "                if (t_bt[i] != PWR_BUS_SLACK) mm = fmax(mm, fabs(ps[base + i] - t_pc[i]));\n"
    "                if (t_bt[i] == PWR_BUS_PQ) mm = fmax(mm, fabs(t_qs[i] - t_qc[i]));\n"
    "            }\n"
    "            s_mm = mm;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint it = 0u; it < p.max_iters; it++) {\n"
    "            if (tid == 0u && s_ctrl[3] == 0u) {\n"
    "                if ((p.mask & 4u) != 0u && (s_mm <= p.tol || (it >= 2u && s_mm <= 1e-2f))) {\n"
    "                    bool sw = false;\n"
    "                    for (uint i = 0u; i < n; i++) {\n"
    "                        if (t_bt[i] == PWR_BUS_PV) {\n"
    "                            if (t_qc[i] > qmax[i] + p.tol * 0.5f) { t_bt[i] = PWR_BUS_PQ; t_qs[i] = qmax[i]; sw = true; }\n"
    "                            else if (t_qc[i] < qmin[i] - p.tol * 0.5f) { t_bt[i] = PWR_BUS_PQ; t_qs[i] = qmin[i]; sw = true; }\n"
    "                        }\n"
    "                    }\n"
    "                    if (sw) {\n"
    "                        float mm = 0.0f;\n"
    "                        for (uint i = 0u; i < n; i++) {\n"
    "                            if (t_bt[i] != PWR_BUS_SLACK) mm = fmax(mm, fabs(ps[base + i] - t_pc[i]));\n"
    "                            if (t_bt[i] == PWR_BUS_PQ) mm = fmax(mm, fabs(t_qs[i] - t_qc[i]));\n"
    "                        }\n"
    "                        s_mm = mm;\n"
    "                    }\n"
    "                }\n"
    "                if (s_mm <= p.tol) { s_ctrl[4] = 1u; s_ctrl[3] = 1u; }\n"
    "                else {\n"
    "                    s_ctrl[5] = it + 1u;\n"
    "                    uint np = 0u, nq = 0u;\n"
    "                    for (uint i = 0u; i < n; i++) {\n"
    "                        t_pm[i] = (t_bt[i] != PWR_BUS_SLACK) ? (ushort)(np++) : (ushort)0xFFFFu;\n"
    "                        t_qm[i] = (t_bt[i] == PWR_BUS_PQ) ? (ushort)(nq++) : (ushort)0xFFFFu;\n"
    "                    }\n"
    "                    s_ctrl[0] = np; s_ctrl[1] = nq;\n"
    "                    if (np + nq == 0u) { s_ctrl[4] = 1u; s_ctrl[3] = 1u; }\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint stop_f = s_ctrl[3];\n"
    "            uint np = s_ctrl[0], nq = s_ctrl[1];\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (stop_f != 0u) break;\n"
    "            if (p.algo == 0u) {\n"
    "                // Exact Polar Newton-Raphson Jacobian assembly.\n"
    "                uint ndof = np + nq;\n"
    "                for (uint idx = tid; idx < ndof * ndof; idx += PWR_TG) jac[idx] = 0.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "                for (uint i = tid; i < n; i += PWR_TG) {\n"
    "                    uint pi_i = (t_pm[i] == 0xFFFFu) ? 0xFFFFFFFFu : (uint)t_pm[i];\n"
    "                    uint qi_i = (t_qm[i] == 0xFFFFu) ? 0xFFFFFFFFu : (uint)t_qm[i];\n"
    "                    if (pi_i == 0xFFFFFFFFu && qi_i == 0xFFFFFFFFu) continue;\n"
    "                    float vmi = t_vm[i], ci = cos(t_va[i]), si = sin(t_va[i]);\n"
    "                    float ai_s = 0.0f, ci_s = 0.0f;\n"
    "                    uint p0 = rptr[i], p1 = rptr[i + 1u];\n"
    "                    for (uint e = p0; e < p1; e++) {\n"
    "                        uint k = cidx[e];\n"
    "                        float ck = cos(t_va[k]), sk = sin(t_va[k]);\n"
    "                        float cd = ci * ck + si * sk;\n"
    "                        float sd = si * ck - ci * sk;\n"
    "                        float tc = yg[e] * cd + yb[e] * sd;\n"
    "                        float ts = yg[e] * sd - yb[e] * cd;\n"
    "                        ai_s += t_vm[k] * tc; ci_s += t_vm[k] * ts;\n"
    "                        if (k == i) continue;\n"
    "                        uint pk_i = (t_pm[k] == 0xFFFFu) ? 0xFFFFFFFFu : (uint)t_pm[k];\n"
    "                        uint qk_i = (t_qm[k] == 0xFFFFu) ? 0xFFFFFFFFu : (uint)t_qm[k];\n"
    "                        if (pi_i != 0xFFFFFFFFu) {\n"
    "                            if (pk_i != 0xFFFFFFFFu) jac[pi_i * ndof + pk_i] = vmi * t_vm[k] * ts;\n"
    "                            if (qk_i != 0xFFFFFFFFu) jac[pi_i * ndof + np + qk_i] = vmi * tc;\n"
    "                        }\n"
    "                        if (qi_i != 0xFFFFFFFFu) {\n"
    "                            if (pk_i != 0xFFFFFFFFu) jac[(np + qi_i) * ndof + pk_i] = -vmi * t_vm[k] * tc;\n"
    "                            if (qk_i != 0xFFFFFFFFu) jac[(np + qi_i) * ndof + np + qk_i] = vmi * ts;\n"
    "                        }\n"
    "                    }\n"
    "                    if (pi_i != 0xFFFFFFFFu) {\n"
    "                        t_rhs[pi_i] = ps[base + i] - t_pc[i];\n"
    "                        jac[pi_i * ndof + pi_i] = -t_qc[i] - t_db[i] * vmi * vmi;\n"
    "                        if (qi_i != 0xFFFFFFFFu) jac[pi_i * ndof + np + qi_i] = ai_s + t_dg[i] * vmi;\n"
    "                    }\n"
    "                    if (qi_i != 0xFFFFFFFFu) {\n"
    "                        t_rhs[np + qi_i] = t_qs[i] - t_qc[i];\n"
    "                        if (pi_i != 0xFFFFFFFFu) jac[(np + qi_i) * ndof + pi_i] = t_pc[i] - t_dg[i] * vmi * vmi;\n"
    "                        jac[(np + qi_i) * ndof + np + qi_i] = ci_s - t_db[i] * vmi;\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                // Parallel partial-pivoting direct-division LU solve.\n"
    "                for (uint k = 0u; k < ndof; k++) {\n"
    "                    if (tid == 0u) {\n"
    "                        uint pr = k;\n"
    "                        float mx = fabs(jac[k * ndof + k]);\n"
    "                        if (!isfinite(mx)) s_ctrl[3] = 2u;\n"
    "                        else {\n"
    "                            for (uint i = k + 1u; i < ndof; i++) {\n"
    "                                float v = jac[i * ndof + k];\n"
    "                                if (!isfinite(v)) { s_ctrl[3] = 2u; break; }\n"
    "                                if (fabs(v) > mx) { mx = fabs(v); pr = i; }\n"
    "                            }\n"
    "                            if (s_ctrl[3] == 0u && mx == 0.0f) s_ctrl[3] = 1u;\n"
    "                        }\n"
    "                        s_ctrl[2] = pr;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    uint bad = s_ctrl[3]; uint pr = s_ctrl[2];\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    if (bad != 0u) break;\n"
    "                    if (pr != k) {\n"
    "                        for (uint j = k + tid; j < ndof; j += PWR_TG) {\n"
    "                            float t = jac[k * ndof + j]; jac[k * ndof + j] = jac[pr * ndof + j]; jac[pr * ndof + j] = t;\n"
    "                        }\n"
    "                        if (tid == 0u) { float t = t_rhs[k]; t_rhs[k] = t_rhs[pr]; t_rhs[pr] = t; }\n"
    "                        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                    }\n"
    "                    float piv = jac[k * ndof + k];\n"
    "                    for (uint i = k + 1u + tid; i < ndof; i += PWR_TG) {\n"
    "                        float f = jac[i * ndof + k] / piv;\n"
    "                        if (!isfinite(f)) {\n"
    "                            atomic_fetch_or_explicit(st, PWR_ST_NONFIN, memory_order_relaxed);\n"
    "                            t_rhs[i] = NAN;\n"
    "                            if (k + 1u < ndof) jac[i * ndof + (k + 1u)] = NAN;\n"
    "                            continue;\n"
    "                        }\n"
    "                        jac[i * ndof + k] = 0.0f;\n"
    "                        if (f != 0.0f) {\n"
    "                            for (uint j = k + 1u; j < ndof; j++) jac[i * ndof + j] = fma(-f, jac[k * ndof + j], jac[i * ndof + j]);\n"
    "                            t_rhs[i] = fma(-f, t_rhs[k], t_rhs[i]);\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                }\n"
    "                if (tid == 0u && s_ctrl[3] == 0u) {\n"
    "                    for (uint k = ndof; k-- > 0u;) {\n"
    "                        float sum = t_rhs[k];\n"
    "                        for (uint j = k + 1u; j < ndof; j++) sum = fma(-jac[k * ndof + j], t_rhs[j], sum);\n"
    "                        float dg = jac[k * ndof + k];\n"
    "                        if (!isfinite(dg)) { s_ctrl[3] = 2u; break; }\n"
    "                        if (dg == 0.0f) { s_ctrl[3] = 1u; break; }\n"
    "                        t_rhs[k] = sum / dg;\n"
    "                        if (!isfinite(t_rhs[k])) { s_ctrl[3] = 2u; break; }\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                uint bad = s_ctrl[3];\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                if (bad != 0u) break;\n"
    "                // Apply Newton step (backtracking if residual jumps > 1.5x).\n"
    "                float step = 1.0f;\n"
    "                for (uint bt_i = 0u; bt_i < 5u; bt_i++) {\n"
    "                    for (uint i = tid; i < n; i += PWR_TG) {\n"
    "                        float nv = t_vm[i], na = t_va[i];\n"
    "                        if (t_pm[i] != 0xFFFFu) na += step * t_rhs[t_pm[i]];\n"
    "                        if (t_qm[i] != 0xFFFFu) {\n"
    "                            nv += step * t_rhs[np + t_qm[i]];\n"
    "                            if (isfinite(nv)) { if (nv < p.min_v) nv = p.min_v; if (nv > p.max_v) nv = p.max_v; }\n"
    "                        }\n"
    "                        t_vm2[i] = nv; t_va2[i] = na;\n"
    "                        t_vr[i] = nv * cos(na); t_vi[i] = nv * sin(na);\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    for (uint i = tid; i < n; i += PWR_TG) {\n"
    "                        uint p0 = rptr[i], p1 = rptr[i + 1u];\n"
    "                        float ir = 0.0f, ii = 0.0f;\n"
    "                        for (uint k = p0; k < p1; k++) {\n"
    "                            uint j = cidx[k];\n"
    "                            ir = fma(yg[k], t_vr[j], fma(-yb[k], t_vi[j], ir));\n"
    "                            ii = fma(yg[k], t_vi[j], fma(yb[k], t_vr[j], ii));\n"
    "                        }\n"
    "                        t_pc[i] = fma(t_vr[i], ir, t_vi[i] * ii);\n"
    "                        t_qc[i] = fma(t_vi[i], ir, -t_vr[i] * ii);\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    if (tid == 0u) {\n"
    "                        float mm = 0.0f;\n"
    "                        for (uint i = 0u; i < n; i++) {\n"
    "                            if (!isfinite(t_vm2[i]) || !isfinite(t_va2[i]) || !isfinite(t_pc[i]) || !isfinite(t_qc[i])) {\n"
    "                                s_ctrl[3] = 2u; break;\n"
    "                            }\n"
    "                            if (t_bt[i] != PWR_BUS_SLACK) mm = fmax(mm, fabs(ps[base + i] - t_pc[i]));\n"
    "                            if (t_bt[i] == PWR_BUS_PQ) mm = fmax(mm, fabs(t_qs[i] - t_qc[i]));\n"
    "                        }\n"
    "                        bool accept = (s_ctrl[3] == 0u) && ((bt_i == 0u && mm <= s_mm * 1.5f) || mm < s_mm || bt_i == 4u);\n"
    "                        s_ctrl[2] = accept ? 1u : 0u;\n"
    "                        if (accept) s_mm = mm;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    uint acc = s_ctrl[2]; uint bad2 = s_ctrl[3];\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    if (bad2 != 0u) break;\n"
    "                    if (acc != 0u) {\n"
    "                        for (uint i = tid; i < n; i += PWR_TG) { t_vm[i] = t_vm2[i]; t_va[i] = t_va2[i]; }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        break;\n"
    "                    }\n"
    "                    step *= 0.5f;\n"
    "                }\n"
    "            } else {\n"
    "                // Q-limit-enforced FDLF (XB/BX): rebuild B'/B'' on active PQ set & solve via LU.\n"
    "                // Half-step 1: B' * dtheta = dP / |V|\n"
    "                if (np > 0u) {\n"
    "                    for (uint idx = tid; idx < np * np; idx += PWR_TG) jac[idx] = 0.0f;\n"
    "                    threadgroup_barrier(mem_flags::mem_device);\n"
    "                    if (tid == 0u) {\n"
    "                        for (uint e = 0u; e < p.n_branches; e++) {\n"
    "                            PwrBranch b = br[e];\n"
    "                            float m = fmax(fabs(b.r), fabs(b.x));\n"
    "                            float sr = b.r / m, sx = b.x / m;\n"
    "                            float b_full = ((b.x / m) / (sr * sr + sx * sx)) / m;\n"
    "                            float b_no_r = (fabs(b.x) > 1e-6f * m) ? (1.0f / b.x) : b_full;\n"
    "                            float bp_e = (p.algo == 1u) ? b_no_r : b_full;\n"
    "                            uint pf = (t_pm[b.from_bus] == 0xFFFFu) ? 0xFFFFFFFFu : (uint)t_pm[b.from_bus];\n"
    "                            uint pt = (t_pm[b.to_bus] == 0xFFFFu) ? 0xFFFFFFFFu : (uint)t_pm[b.to_bus];\n"
    "                            if (pf != 0xFFFFFFFFu) jac[pf * np + pf] += bp_e;\n"
    "                            if (pt != 0xFFFFFFFFu) jac[pt * np + pt] += bp_e;\n"
    "                            if (pf != 0xFFFFFFFFu && pt != 0xFFFFFFFFu) { jac[pf * np + pt] -= bp_e; jac[pt * np + pf] -= bp_e; }\n"
    "                        }\n"
    "                        for (uint i = 0u; i < n; i++) if (t_pm[i] != 0xFFFFu) t_rhs[t_pm[i]] = (ps[base + i] - t_pc[i]) / t_vm[i];\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                    for (uint k = 0u; k < np; k++) {\n"
    "                        if (tid == 0u) {\n"
    "                            uint pr = k; float mx = fabs(jac[k * np + k]);\n"
    "                            if (!isfinite(mx)) s_ctrl[3] = 2u;\n"
    "                            else {\n"
    "                                for (uint i = k + 1u; i < np; i++) {\n"
    "                                    float v = jac[i * np + k];\n"
    "                                    if (!isfinite(v)) { s_ctrl[3] = 2u; break; }\n"
    "                                    if (fabs(v) > mx) { mx = fabs(v); pr = i; }\n"
    "                                }\n"
    "                                if (s_ctrl[3] == 0u && mx == 0.0f) s_ctrl[3] = 1u;\n"
    "                            }\n"
    "                            s_ctrl[2] = pr;\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        uint bad = s_ctrl[3]; uint pr = s_ctrl[2];\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        if (bad != 0u) break;\n"
    "                        if (pr != k) {\n"
    "                            for (uint j = k + tid; j < np; j += PWR_TG) { float t = jac[k * np + j]; jac[k * np + j] = jac[pr * np + j]; jac[pr * np + j] = t; }\n"
    "                            if (tid == 0u) { float t = t_rhs[k]; t_rhs[k] = t_rhs[pr]; t_rhs[pr] = t; }\n"
    "                            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                        }\n"
    "                        float piv = jac[k * np + k];\n"
    "                        for (uint i = k + 1u + tid; i < np; i += PWR_TG) {\n"
    "                            float f = jac[i * np + k] / piv; jac[i * np + k] = 0.0f;\n"
    "                            if (f != 0.0f) {\n"
    "                                for (uint j = k + 1u; j < np; j++) jac[i * np + j] = fma(-f, jac[k * np + j], jac[i * np + j]);\n"
    "                                t_rhs[i] = fma(-f, t_rhs[k], t_rhs[i]);\n"
    "                            }\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                    }\n"
    "                    if (tid == 0u && s_ctrl[3] == 0u) {\n"
    "                        for (uint k = np; k-- > 0u;) {\n"
    "                            float sum = t_rhs[k];\n"
    "                            for (uint j = k + 1u; j < np; j++) sum = fma(-jac[k * np + j], t_rhs[j], sum);\n"
    "                            t_rhs[k] = sum / jac[k * np + k];\n"
    "                            if (!isfinite(t_rhs[k])) { s_ctrl[3] = 2u; break; }\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    if (s_ctrl[3] != 0u) break;\n"
    "                    for (uint i = tid; i < n; i += PWR_TG) if (t_pm[i] != 0xFFFFu) t_va[i] += t_rhs[t_pm[i]];\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "                // Re-eval Q after theta update.\n"
    "                for (uint i = tid; i < n; i += PWR_TG) { t_vr[i] = t_vm[i] * cos(t_va[i]); t_vi[i] = t_vm[i] * sin(t_va[i]); }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint i = tid; i < n; i += PWR_TG) {\n"
    "                    uint p0 = rptr[i], p1 = rptr[i + 1u]; float ir = 0.0f, ii = 0.0f;\n"
    "                    for (uint k = p0; k < p1; k++) { uint j = cidx[k]; ir = fma(yg[k], t_vr[j], fma(-yb[k], t_vi[j], ir)); ii = fma(yg[k], t_vi[j], fma(yb[k], t_vr[j], ii)); }\n"
    "                    t_qc[i] = fma(t_vi[i], ir, -t_vr[i] * ii);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                // Half-step 2: B'' * dV = dQ / |V|\n"
    "                if (nq > 0u) {\n"
    "                    for (uint idx = tid; idx < nq * nq; idx += PWR_TG) jac[idx] = 0.0f;\n"
    "                    threadgroup_barrier(mem_flags::mem_device);\n"
    "                    if (tid == 0u) {\n"
    "                        if ((p.mask & 2u) != 0u) for (uint i = 0u; i < n; i++) if (t_qm[i] != 0xFFFFu) jac[(uint)t_qm[i] * nq + t_qm[i]] -= bs[i];\n"
    "                        for (uint e = 0u; e < p.n_branches; e++) {\n"
    "                            PwrBranch b = br[e];\n"
    "                            float m = fmax(fabs(b.r), fabs(b.x));\n"
    "                            float sr = b.r / m, sx = b.x / m;\n"
    "                            float b_full = ((b.x / m) / (sr * sr + sx * sx)) / m;\n"
    "                            float b_no_r = (fabs(b.x) > 1e-6f * m) ? (1.0f / b.x) : b_full;\n"
    "                            float bpp_e = (p.algo == 1u) ? b_full : b_no_r;\n"
    "                            float btt = bpp_e - 0.5f * b.b_sh;\n"
    "                            float bff = (btt / b.tap) / b.tap;\n"
    "                            float bft = bpp_e / b.tap;\n"
    "                            uint qf = (t_qm[b.from_bus] == 0xFFFFu) ? 0xFFFFFFFFu : (uint)t_qm[b.from_bus];\n"
    "                            uint qt = (t_qm[b.to_bus] == 0xFFFFu) ? 0xFFFFFFFFu : (uint)t_qm[b.to_bus];\n"
    "                            if (qf != 0xFFFFFFFFu) jac[qf * nq + qf] += bff;\n"
    "                            if (qt != 0xFFFFFFFFu) jac[qt * nq + qt] += btt;\n"
    "                            if (qf != 0xFFFFFFFFu && qt != 0xFFFFFFFFu) { jac[qf * nq + qt] -= bft; jac[qt * nq + qf] -= bft; }\n"
    "                        }\n"
    "                        for (uint i = 0u; i < n; i++) if (t_qm[i] != 0xFFFFu) t_rhs[t_qm[i]] = (t_qs[i] - t_qc[i]) / t_vm[i];\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                    for (uint k = 0u; k < nq; k++) {\n"
    "                        if (tid == 0u) {\n"
    "                            uint pr = k; float mx = fabs(jac[k * nq + k]);\n"
    "                            if (!isfinite(mx)) s_ctrl[3] = 2u;\n"
    "                            else {\n"
    "                                for (uint i = k + 1u; i < nq; i++) {\n"
    "                                    float v = jac[i * nq + k];\n"
    "                                    if (!isfinite(v)) { s_ctrl[3] = 2u; break; }\n"
    "                                    if (fabs(v) > mx) { mx = fabs(v); pr = i; }\n"
    "                                }\n"
    "                                if (s_ctrl[3] == 0u && mx == 0.0f) s_ctrl[3] = 1u;\n"
    "                            }\n"
    "                            s_ctrl[2] = pr;\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        uint bad = s_ctrl[3]; uint pr = s_ctrl[2];\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        if (bad != 0u) break;\n"
    "                        if (pr != k) {\n"
    "                            for (uint j = k + tid; j < nq; j += PWR_TG) { float t = jac[k * nq + j]; jac[k * nq + j] = jac[pr * nq + j]; jac[pr * nq + j] = t; }\n"
    "                            if (tid == 0u) { float t = t_rhs[k]; t_rhs[k] = t_rhs[pr]; t_rhs[pr] = t; }\n"
    "                            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                        }\n"
    "                        float piv = jac[k * nq + k];\n"
    "                        for (uint i = k + 1u + tid; i < nq; i += PWR_TG) {\n"
    "                            float f = jac[i * nq + k] / piv; jac[i * nq + k] = 0.0f;\n"
    "                            if (f != 0.0f) {\n"
    "                                for (uint j = k + 1u; j < nq; j++) jac[i * nq + j] = fma(-f, jac[k * nq + j], jac[i * nq + j]);\n"
    "                                t_rhs[i] = fma(-f, t_rhs[k], t_rhs[i]);\n"
    "                            }\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                    }\n"
    "                    if (tid == 0u && s_ctrl[3] == 0u) {\n"
    "                        for (uint k = nq; k-- > 0u;) {\n"
    "                            float sum = t_rhs[k];\n"
    "                            for (uint j = k + 1u; j < nq; j++) sum = fma(-jac[k * nq + j], t_rhs[j], sum);\n"
    "                            t_rhs[k] = sum / jac[k * nq + k];\n"
    "                            if (!isfinite(t_rhs[k])) { s_ctrl[3] = 2u; break; }\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    if (s_ctrl[3] != 0u) break;\n"
    "                    for (uint i = tid; i < n; i += PWR_TG) {\n"
    "                        if (t_qm[i] != 0xFFFFu) {\n"
    "                            float nv = t_vm[i] + t_rhs[t_qm[i]];\n"
    "                            if (!isfinite(nv)) s_ctrl[3] = 2u;\n"
    "                            else { if (nv < p.min_v) nv = p.min_v; if (nv > p.max_v) nv = p.max_v; t_vm[i] = nv; }\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "                // Re-eval P, Q & mismatch.\n"
    "                for (uint i = tid; i < n; i += PWR_TG) { t_vr[i] = t_vm[i] * cos(t_va[i]); t_vi[i] = t_vm[i] * sin(t_va[i]); }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint i = tid; i < n; i += PWR_TG) {\n"
    "                    uint p0 = rptr[i], p1 = rptr[i + 1u]; float ir = 0.0f, ii = 0.0f;\n"
    "                    for (uint k = p0; k < p1; k++) { uint j = cidx[k]; ir = fma(yg[k], t_vr[j], fma(-yb[k], t_vi[j], ir)); ii = fma(yg[k], t_vi[j], fma(yb[k], t_vr[j], ii)); }\n"
    "                    t_pc[i] = fma(t_vr[i], ir, t_vi[i] * ii); t_qc[i] = fma(t_vi[i], ir, -t_vr[i] * ii);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                if (tid == 0u && s_ctrl[3] == 0u) {\n"
    "                    float mm = 0.0f;\n"
    "                    for (uint i = 0u; i < n; i++) {\n"
    "                        if (!isfinite(t_pc[i]) || !isfinite(t_qc[i])) { s_ctrl[3] = 2u; break; }\n"
    "                        if (t_bt[i] != PWR_BUS_SLACK) mm = fmax(mm, fabs(ps[base + i] - t_pc[i]));\n"
    "                        if (t_bt[i] == PWR_BUS_PQ) mm = fmax(mm, fabs(t_qs[i] - t_qc[i]));\n"
    "                    }\n"
    "                    s_mm = mm;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        // Store final results for scenario s.\n"
    "        for (uint i = tid; i < n; i += PWR_TG) {\n"
    "            vm_out[base + i] = t_vm[i]; va_out[base + i] = t_va[i];\n"
    "            pc_out[base + i] = t_pc[i]; qc_out[base + i] = t_qc[i];\n"
    "            if ((p.mask & 8u) != 0u) bt_out[base + i] = (uint)t_bt[i];\n"
    "        }\n"
    "        if (tid == 0u) {\n"
    "            if (s_ctrl[3] == 2u) {\n"
    "                st_or(st, PWR_ST_NONFIN);\n"
    "                max_mis[s] = NAN; iters[s] = s_ctrl[5]; conv[s] = 0u;\n"
    "            } else {\n"
    "                uint cv = s_ctrl[4];\n"
    "                if (cv == 0u && s_mm <= p.tol) {\n"
    "                    bool ok = true;\n"
    "                    if ((p.mask & 4u) != 0u) {\n"
    "                        for (uint i = 0u; i < n; i++) {\n"
    "                            if (t_bt[i] == PWR_BUS_PV && (t_qc[i] > qmax[i] + p.tol || t_qc[i] < qmin[i] - p.tol)) { ok = false; break; }\n"
    "                        }\n"
    "                    }\n"
    "                    if (ok) cv = 1u;\n"
    "                }\n"
    "                max_mis[s] = s_mm; iters[s] = s_ctrl[5]; conv[s] = cv;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------- Pillar 3: Woodbury N-1 Contingency & LODF/PTDF ----------------\n"
    "kernel void k_val_cont(device const uint *bf [[buffer(0)]],\n"
    "                       device const uint *bt [[buffer(1)]],\n"
    "                       device const float *bb [[buffer(2)]],\n"
    "                       device const float *fm [[buffer(3)]],\n"
    "                       device const float *xb [[buffer(4)]],\n"
    "                       device const uint *oidx [[buffer(5)]],\n"
    "                       device const float *f0 [[buffer(6)]],\n"
    "                       device atomic_uint *st [[buffer(7)]],\n"
    "                       constant ContP &p [[buffer(8)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint grid_sz [[threads_per_grid]]) {\n"
    "    for (uint i = gid; i < p.n_branches; i += grid_sz) {\n"
    "        if (!isfinite(bb[i]) || !isfinite(fm[i])) st_or(st, PWR_ST_NONFIN);\n"
    "        else if (bb[i] == 0.0f || fm[i] <= 0.0f) st_or(st, PWR_ST_RANGE);\n"
    "        if (bf[i] >= p.n_buses || bt[i] >= p.n_buses || bf[i] == bt[i]) st_or(st, PWR_ST_RANGE);\n"
    "    }\n"
    "    for (uint i = gid; i < p.n_outages; i += grid_sz) {\n"
    "        if (oidx[i] >= p.n_branches) st_or(st, PWR_ST_RANGE);\n"
    "    }\n"
    "    ulong bm = (ulong)p.n_scenarios * (ulong)p.n_branches;\n"
    "    for (ulong i = (ulong)gid; i < bm; i += (ulong)grid_sz) {\n"
    "        if (!isfinite(f0[i])) st_or(st, PWR_ST_NONFIN);\n"
    "    }\n"
    "    ulong nn = (ulong)p.n_buses * (ulong)p.n_buses;\n"
    "    for (ulong i = (ulong)gid; i < nn; i += (ulong)grid_sz) {\n"
    "        if (!isfinite(xb[i])) st_or(st, PWR_ST_NONFIN);\n"
    "    }\n"
    "}\n"
    "kernel void k_cont_n1_tg(device const uint *bf [[buffer(0)]],\n"
    "                         device const uint *bt [[buffer(1)]],\n"
    "                         device const float *bb [[buffer(2)]],\n"
    "                         device const float *fm [[buffer(3)]],\n"
    "                         device const float *xb [[buffer(4)]],\n"
    "                         device const uint *oidx [[buffer(5)]],\n"
    "                         device const float *f0 [[buffer(6)]],\n"
    "                         device float *max_ld [[buffer(7)]],\n"
    "                         device uint *worst_br [[buffer(8)]],\n"
    "                         device uint *ovf_cnt [[buffer(9)]],\n"
    "                         device float *sev [[buffer(10)]],\n"
    "                         device uint *is_isl [[buffer(11)]],\n"
    "                         device float *lodf_out [[buffer(12)]],\n"
    "                         device float *pflow_out [[buffer(13)]],\n"
    "                         device atomic_uint *st [[buffer(14)]],\n"
    "                         constant ContP &p [[buffer(15)]],\n"
    "                         threadgroup float *zk [[threadgroup(0)]],\n"
    "                         uint tgid [[threadgroup_position_in_grid]],\n"
    "                         uint tid [[thread_position_in_threadgroup]],\n"
    "                         uint s_id [[thread_index_in_simdgroup]],\n"
    "                         uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint oi = p.o_lo + tgid;\n"
    "    if (oi >= p.o_hi) return;\n"
    "    uint n = p.n_buses, m = p.n_branches, k_cnt = p.n_outages;\n"
    "    uint k = oidx[oi];\n"
    "    uint fk = bf[k], tk = bt[k];\n"
    "    device const float *rf = xb + (ulong)fk * n;\n"
    "    device const float *rt = xb + (ulong)tk * n;\n"
    "    for (uint i = tid; i < n; i += PWR_TG) zk[i] = rf[i] - rt[i];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float ptdf_kk = bb[k] * (zk[fk] - zk[tk]);\n"
    "    float denom = 1.0f - ptdf_kk;\n"
    "    if (!isfinite(ptdf_kk) || !isfinite(denom)) {\n"
    "        if (tid == 0u) { st_or(st, PWR_ST_NONFIN); is_isl[oi] = 0u; }\n"
    "        return;\n"
    "    }\n"
    "    bool isl = fabs(denom) < p.island_tol;\n"
    "    if (tid == 0u) is_isl[oi] = isl ? 1u : 0u;\n"
    "    if (isl) {\n"
    "        if ((p.mask & 1u) != 0u) {\n"
    "            device float *lo_r = lodf_out + (ulong)oi * m;\n"
    "            for (uint l = tid; l < m; l += PWR_TG) lo_r[l] = (l == k) ? -1.0f : 0.0f;\n"
    "        }\n"
    "        for (uint s = 0u; s < p.n_scenarios; s++) {\n"
    "            uint so = s * k_cnt + oi;\n"
    "            if (tid == 0u) { max_ld[so] = 0.0f; worst_br[so] = k; ovf_cnt[so] = 0u; sev[so] = 0.0f; }\n"
    "            if ((p.mask & 2u) != 0u) {\n"
    "                device float *pf = pflow_out + (ulong)so * m;\n"
    "                device const float *bf_s = f0 + (ulong)s * m;\n"
    "                for (uint l = tid; l < m; l += PWR_TG) pf[l] = (l == k) ? 0.0f : bf_s[l];\n"
    "            }\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    threadgroup float sr_max[8];\n"
    "    threadgroup uint sr_idx[8], sr_ovf[8];\n"
    "    threadgroup float2 sr_pi[8];\n"
    "    for (uint s = 0u; s < p.n_scenarios; s++) {\n"
    "        uint so = s * k_cnt + oi;\n"
    "        device const float *bf_s = f0 + (ulong)s * m;\n"
    "        float f0_k = bf_s[k];\n"
    "        float br_val = -1.0f;\n"
    "        uint br_id = 0u, ovf = 0u;\n"
    "        float2 pi_df = float2(0.0f, 0.0f);\n"
    "        for (uint l = tid; l < m; l += PWR_TG) {\n"
    "            float lodf = (l == k) ? -1.0f : ((bb[l] * (zk[bf[l]] - zk[bt[l]])) / denom);\n"
    "            float fpost = (l == k) ? 0.0f : fma(lodf, f0_k, bf_s[l]);\n"
    "            if (s == 0u && (p.mask & 1u) != 0u) lodf_out[(ulong)oi * m + l] = lodf;\n"
    "            if ((p.mask & 2u) != 0u) pflow_out[(ulong)so * m + l] = fpost;\n"
    "            float ratio = fabs(fpost) / fm[l];\n"
    "            if (!isfinite(lodf) || !isfinite(fpost) || !isfinite(ratio)) {\n"
    "                st_or(st, PWR_ST_NONFIN);\n"
    "            } else {\n"
    "                if (ratio > br_val || (ratio == br_val && l < br_id)) { br_val = ratio; br_id = l; }\n"
    "                if (ratio > 1.0f) ovf++;\n"
    "                pi_df = df_add_f(pi_df, 0.5f * ratio * ratio);\n"
    "            }\n"
    "        }\n"
    "        // Simdgroup reduction with lowest-index tie break.\n"
    "        for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
    "            float ov = simd_shuffle_down(br_val, off);\n"
    "            uint oi2 = simd_shuffle_down(br_id, off);\n"
    "            if (ov > br_val || (ov == br_val && oi2 < br_id)) { br_val = ov; br_id = oi2; }\n"
    "            ovf += simd_shuffle_down(ovf, off);\n"
    "            float2 op = float2(simd_shuffle_down(pi_df.x, off), simd_shuffle_down(pi_df.y, off));\n"
    "            pi_df = df_add(pi_df, op);\n"
    "        }\n"
    "        if (s_id == 0u) { sr_max[sg] = br_val; sr_idx[sg] = br_id; sr_ovf[sg] = ovf; sr_pi[sg] = pi_df; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float gm = -1.0f; uint gi = 0u, gov = 0u; float2 gpi = float2(0.0f, 0.0f);\n"
    "            for (uint w = 0u; w < 8u; w++) {\n"
    "                if (sr_max[w] > gm || (sr_max[w] == gm && sr_idx[w] < gi)) { gm = sr_max[w]; gi = sr_idx[w]; }\n"
    "                gov += sr_ovf[w];\n"
    "                gpi = df_add(gpi, sr_pi[w]);\n"
    "            }\n"
    "            float sf = gpi.x + gpi.y;\n"
    "            if (!isfinite(sf)) st_or(st, PWR_ST_NONFIN);\n"
    "            max_ld[so] = gm < 0.0f ? 0.0f : gm;\n"
    "            worst_br[so] = gi;\n"
    "            ovf_cnt[so] = gov;\n"
    "            sev[so] = sf;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "// Device-memory fallback for n_buses > 7168.\n"
    "kernel void k_cont_n1_large(device const uint *bf [[buffer(0)]],\n"
    "                            device const uint *bt [[buffer(1)]],\n"
    "                            device const float *bb [[buffer(2)]],\n"
    "                            device const float *fm [[buffer(3)]],\n"
    "                            device const float *xb [[buffer(4)]],\n"
    "                            device const uint *oidx [[buffer(5)]],\n"
    "                            device const float *f0 [[buffer(6)]],\n"
    "                            device float *max_ld [[buffer(7)]],\n"
    "                            device uint *worst_br [[buffer(8)]],\n"
    "                            device uint *ovf_cnt [[buffer(9)]],\n"
    "                            device float *sev [[buffer(10)]],\n"
    "                            device uint *is_isl [[buffer(11)]],\n"
    "                            device float *lodf_out [[buffer(12)]],\n"
    "                            device float *pflow_out [[buffer(13)]],\n"
    "                            device atomic_uint *st [[buffer(14)]],\n"
    "                            constant ContP &p [[buffer(15)]],\n"
    "                            uint tgid [[threadgroup_position_in_grid]],\n"
    "                            uint tid [[thread_position_in_threadgroup]],\n"
    "                            uint s_id [[thread_index_in_simdgroup]],\n"
    "                            uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint oi = p.o_lo + tgid;\n"
    "    if (oi >= p.o_hi) return;\n"
    "    uint n = p.n_buses, m = p.n_branches, k_cnt = p.n_outages;\n"
    "    uint k = oidx[oi];\n"
    "    uint fk = bf[k], tk = bt[k];\n"
    "    device const float *rf = xb + (ulong)fk * n;\n"
    "    device const float *rt = xb + (ulong)tk * n;\n"
    "    float ptdf_kk = bb[k] * ((rf[fk] - rt[fk]) - (rf[tk] - rt[tk]));\n"
    "    float denom = 1.0f - ptdf_kk;\n"
    "    if (!isfinite(ptdf_kk) || !isfinite(denom)) {\n"
    "        if (tid == 0u) { st_or(st, PWR_ST_NONFIN); is_isl[oi] = 0u; }\n"
    "        return;\n"
    "    }\n"
    "    bool isl = fabs(denom) < p.island_tol;\n"
    "    if (tid == 0u) is_isl[oi] = isl ? 1u : 0u;\n"
    "    if (isl) {\n"
    "        if ((p.mask & 1u) != 0u) {\n"
    "            device float *lo_r = lodf_out + (ulong)oi * m;\n"
    "            for (uint l = tid; l < m; l += PWR_TG) lo_r[l] = (l == k) ? -1.0f : 0.0f;\n"
    "        }\n"
    "        for (uint s = 0u; s < p.n_scenarios; s++) {\n"
    "            uint so = s * k_cnt + oi;\n"
    "            if (tid == 0u) { max_ld[so] = 0.0f; worst_br[so] = k; ovf_cnt[so] = 0u; sev[so] = 0.0f; }\n"
    "            if ((p.mask & 2u) != 0u) {\n"
    "                device float *pf = pflow_out + (ulong)so * m;\n"
    "                device const float *bf_s = f0 + (ulong)s * m;\n"
    "                for (uint l = tid; l < m; l += PWR_TG) pf[l] = (l == k) ? 0.0f : bf_s[l];\n"
    "            }\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    threadgroup float sr_max[8]; threadgroup uint sr_idx[8], sr_ovf[8]; threadgroup float2 sr_pi[8];\n"
    "    for (uint s = 0u; s < p.n_scenarios; s++) {\n"
    "        uint so = s * k_cnt + oi;\n"
    "        device const float *bf_s = f0 + (ulong)s * m;\n"
    "        float f0_k = bf_s[k];\n"
    "        float br_val = -1.0f; uint br_id = 0u, ovf = 0u; float2 pi_df = float2(0.0f, 0.0f);\n"
    "        for (uint l = tid; l < m; l += PWR_TG) {\n"
    "            uint fl = bf[l], tl = bt[l];\n"
    "            float zk_diff = (rf[fl] - rt[fl]) - (rf[tl] - rt[tl]);\n"
    "            float lodf = (l == k) ? -1.0f : ((bb[l] * zk_diff) / denom);\n"
    "            float fpost = (l == k) ? 0.0f : fma(lodf, f0_k, bf_s[l]);\n"
    "            if (s == 0u && (p.mask & 1u) != 0u) lodf_out[(ulong)oi * m + l] = lodf;\n"
    "            if ((p.mask & 2u) != 0u) pflow_out[(ulong)so * m + l] = fpost;\n"
    "            float ratio = fabs(fpost) / fm[l];\n"
    "            if (!isfinite(lodf) || !isfinite(fpost) || !isfinite(ratio)) st_or(st, PWR_ST_NONFIN);\n"
    "            else {\n"
    "                if (ratio > br_val || (ratio == br_val && l < br_id)) { br_val = ratio; br_id = l; }\n"
    "                if (ratio > 1.0f) ovf++;\n"
    "                pi_df = df_add_f(pi_df, 0.5f * ratio * ratio);\n"
    "            }\n"
    "        }\n"
    "        for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
    "            float ov = simd_shuffle_down(br_val, off); uint oi2 = simd_shuffle_down(br_id, off);\n"
    "            if (ov > br_val || (ov == br_val && oi2 < br_id)) { br_val = ov; br_id = oi2; }\n"
    "            ovf += simd_shuffle_down(ovf, off);\n"
    "            pi_df = df_add(pi_df, float2(simd_shuffle_down(pi_df.x, off), simd_shuffle_down(pi_df.y, off)));\n"
    "        }\n"
    "        if (s_id == 0u) { sr_max[sg] = br_val; sr_idx[sg] = br_id; sr_ovf[sg] = ovf; sr_pi[sg] = pi_df; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float gm = -1.0f; uint gi = 0u, gov = 0u; float2 gpi = float2(0.0f, 0.0f);\n"
    "            for (uint w = 0u; w < 8u; w++) {\n"
    "                if (sr_max[w] > gm || (sr_max[w] == gm && sr_idx[w] < gi)) { gm = sr_max[w]; gi = sr_idx[w]; }\n"
    "                gov += sr_ovf[w]; gpi = df_add(gpi, sr_pi[w]);\n"
    "            }\n"
    "            float sf = gpi.x + gpi.y;\n"
    "            if (!isfinite(sf)) st_or(st, PWR_ST_NONFIN);\n"
    "            max_ld[so] = gm < 0.0f ? 0.0f : gm; worst_br[so] = gi; ovf_cnt[so] = gov; sev[so] = sf;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n";
}

static NSString *pwr_msl_part3(void)
{
    return @
    "// ---------------- Pillar 4: Batched DC-OPF & Exact LMPs (ADMM + MMA) ----------------\n"
    "kernel void k_val_dcopf(device const uint *bf [[buffer(0)]],\n"
    "                        device const uint *bt [[buffer(1)]],\n"
    "                        device const float *bb [[buffer(2)]],\n"
    "                        device const float *fm [[buffer(3)]],\n"
    "                        device const float *xb [[buffer(4)]],\n"
    "                        device const uint *gbus [[buffer(5)]],\n"
    "                        device const float *c2 [[buffer(6)]],\n"
    "                        device const float *c1 [[buffer(7)]],\n"
    "                        device const float *pmin [[buffer(8)]],\n"
    "                        device const float *pmax [[buffer(9)]],\n"
    "                        device const float *pld [[buffer(10)]],\n"
    "                        device atomic_uint *scales [[buffer(11)]],\n"
    "                        device atomic_uint *st [[buffer(12)]],\n"
    "                        constant DcopfP &p [[buffer(13)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint grid_sz [[threads_per_grid]]) {\n"
    "    for (uint i = gid; i < p.n_branches; i += grid_sz) {\n"
    "        if (!isfinite(bb[i]) || !isfinite(fm[i])) st_or(st, PWR_ST_NONFIN);\n"
    "        else {\n"
    "            if (bb[i] == 0.0f || fm[i] <= 0.0f) st_or(st, PWR_ST_RANGE);\n"
    "            atomic_max_pos_f32(scales + 2, fabs(fm[i]));\n"
    "        }\n"
    "        if (bf[i] >= p.n_buses || bt[i] >= p.n_buses || bf[i] == bt[i]) st_or(st, PWR_ST_RANGE);\n"
    "    }\n"
    "    for (uint i = gid; i < p.n_gens; i += grid_sz) {\n"
    "        if (!isfinite(c2[i]) || !isfinite(c1[i])) st_or(st, PWR_ST_NONFIN);\n"
    "        else {\n"
    "            if (c2[i] < 0.0f) st_or(st, PWR_ST_RANGE);\n"
    "            atomic_max_pos_f32(scales + 1, fabs(c1[i]));\n"
    "            atomic_max_pos_f32(scales + 3, fabs(c2[i]));\n"
    "        }\n"
    "        if (gbus[i] >= p.n_buses) st_or(st, PWR_ST_RANGE);\n"
    "    }\n"
    "    ulong nn = (ulong)p.n_buses * (ulong)p.n_buses;\n"
    "    for (ulong i = (ulong)gid; i < nn; i += (ulong)grid_sz) if (!isfinite(xb[i])) st_or(st, PWR_ST_NONFIN);\n"
    "    ulong bg = (ulong)p.n_scenarios * (ulong)p.n_gens;\n"
    "    for (ulong i = (ulong)gid; i < bg; i += (ulong)grid_sz) {\n"
    "        float lo = pmin[i], hi = pmax[i];\n"
    "        if (!isfinite(lo) || !isfinite(hi)) st_or(st, PWR_ST_NONFIN);\n"
    "        else {\n"
    "            if (lo > hi) st_or(st, PWR_ST_RANGE);\n"
    "            atomic_max_pos_f32(scales + 0, fmax(fabs(lo), fabs(hi)));\n"
    "        }\n"
    "    }\n"
    "    ulong bn = (ulong)p.n_scenarios * (ulong)p.n_buses;\n"
    "    for (ulong i = (ulong)gid; i < bn; i += (ulong)grid_sz) {\n"
    "        float v = pld[i];\n"
    "        if (!isfinite(v)) st_or(st, PWR_ST_NONFIN);\n"
    "        else atomic_max_pos_f32(scales + 0, fabs(v));\n"
    "    }\n"
    "}\n"
    "// 1 TG (256 threads): finalizes scales, builds c2_s, c1_s, A_con[nc, g], Q_admm[g, g].\n"
    "kernel void k_dcopf_build_mat(device const uint *bf [[buffer(0)]],\n"
    "                              device const uint *bt [[buffer(1)]],\n"
    "                              device const float *bb [[buffer(2)]],\n"
    "                              device const float *xb [[buffer(3)]],\n"
    "                              device const uint *gbus [[buffer(4)]],\n"
    "                              device const float *c2 [[buffer(5)]],\n"
    "                              device const float *c1 [[buffer(6)]],\n"
    "                              device const uint *scales_u [[buffer(7)]],\n"
    "                              device float *meta_f [[buffer(8)]],\n"
    "                              device uint *meta_u [[buffer(9)]],\n"
    "                              device float *c2_s [[buffer(10)]],\n"
    "                              device float *c1_s [[buffer(11)]],\n"
    "                              device float *a_con [[buffer(12)]],\n"
    "                              device float *q_admm [[buffer(13)]],\n"
    "                              device atomic_uint *st [[buffer(14)]],\n"
    "                              constant DcopfP &p [[buffer(15)]],\n"
    "                              uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint n = p.n_buses, m = p.n_branches, g = p.n_gens, nc = m + 1u;\n"
    "    if (tid == 0u) {\n"
    "        float ps = as_type<float>(scales_u[0]);\n"
    "        if (ps <= 0.0f) ps = as_type<float>(scales_u[2]);\n"
    "        if (ps <= 0.0f) ps = 1.0f;\n"
    "        float cs = as_type<float>(scales_u[1]);\n"
    "        float c2m = as_type<float>(scales_u[3]) * ps;\n"
    "        if (isfinite(c2m)) cs = fmax(cs, c2m);\n"
    "        if (cs <= 0.0f) cs = 1.0f;\n"
    "        float w_eq = 2.0f / sqrt(float(g));\n"
    "        float rho = (p.rho > 0.0f) ? p.rho : 2.0f;\n"
    "        float sigma = 0.05f;\n"
    "        float alpha = (p.alpha > 0.0f) ? p.alpha : 1.6f;\n"
    "        meta_f[0] = ps; meta_f[1] = cs; meta_f[2] = w_eq;\n"
    "        meta_f[3] = rho; meta_f[4] = sigma; meta_f[5] = alpha;\n"
    "        meta_u[0] = g;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    float ps = meta_f[0], cs = meta_f[1], w_eq = meta_f[2];\n"
    "    float rho = meta_f[3], sigma = meta_f[4];\n"
    "    for (uint k = tid; k < g; k += PWR_TG) {\n"
    "        c2_s[k] = (c2[k] / cs) * ps;\n"
    "        c1_s[k] = c1[k] / cs;\n"
    "        a_con[k] = w_eq;\n"
    "    }\n"
    "    for (uint idx = tid; idx < m * g; idx += PWR_TG) {\n"
    "        uint l = idx / g, k = idx - l * g;\n"
    "        uint fl = bf[l], tl = bt[l], bgk = gbus[k];\n"
    "        float h = bb[l] * (xb[fl * n + bgk] - xb[tl * n + bgk]);\n"
    "        if (!isfinite(h)) st_or(st, PWR_ST_NONFIN);\n"
    "        a_con[(l + 1u) * g + k] = h;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    for (uint idx = tid; idx < g * g; idx += PWR_TG) {\n"
    "        uint i = idx / g, j = idx - i * g;\n"
    "        float2 acc = float2((i == j) ? (c2_s[i] + sigma) : 0.0f, 0.0f);\n"
    "        for (uint r = 0u; r < nc; r++) {\n"
    "            float v = rho * a_con[r * g + i] * a_con[r * g + j];\n"
    "            acc = df_add_f(acc, v);\n"
    "        }\n"
    "        q_admm[idx] = acc.x + acc.y;\n"
    "    }\n"
    "}\n"
    "// Computes M_At[g, nc] = Q_inv * A_con^T (or transposed M_At_T[nc, g] & A_con_T[g, nc]\n"
    "// when p.check_conv != 0 for coalesced persistent TG-SRAM DC-OPF).\n"
    "kernel void k_dcopf_mat_at(device const float *q_inv [[buffer(0)]],\n"
    "                           device const float *a_con [[buffer(1)]],\n"
    "                           device float *m_at [[buffer(2)]],\n"
    "                           device float *a_con_t [[buffer(3)]],\n"
    "                           device atomic_uint *st [[buffer(4)]],\n"
    "                           constant DcopfP &p [[buffer(5)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint g = p.n_gens, nc = p.n_branches + 1u;\n"
    "    if (gid >= g * nc) return;\n"
    "    uint i = gid / nc, r = gid - i * nc;\n"
    "    float2 acc = float2(0.0f, 0.0f);\n"
    "    for (uint k = 0u; k < g; k++) acc = df_add_f(acc, q_inv[i * g + k] * a_con[r * g + k]);\n"
    "    float v = acc.x + acc.y;\n"
    "    if (!isfinite(v)) st_or(st, PWR_ST_NONFIN);\n"
    "    if (p.check_conv != 0u) {\n"
    "        m_at[r * g + i] = v;\n"
    "        a_con_t[i * nc + r] = a_con[r * g + i];\n"
    "    } else {\n"
    "        m_at[gid] = v;\n"
    "    }\n"
    "}\n"
    "// 4-scenario-per-TG register-blocked persistent TG-SRAM DC-OPF ADMM solver\n"
    "// (128 threads/TG, g <= 64, nc <= 256, n <= 256): state zc/yc/lo/hi/zp/yp live\n"
    "// 100% in thread-private registers, every Q_inv/M_At/A_con/X_bus load does 4-wide FMA!\n"
    "kernel void k_dcopf_tg4_solve(device const uint *bf [[buffer(0)]],\n"
    "                              device const uint *bt [[buffer(1)]],\n"
    "                              device const float *bb [[buffer(2)]],\n"
    "                              device const float *fm [[buffer(3)]],\n"
    "                              device const float *xb [[buffer(4)]],\n"
    "                              device const uint *gbus [[buffer(5)]],\n"
    "                              device const float *c2 [[buffer(6)]],\n"
    "                              device const float *c1 [[buffer(7)]],\n"
    "                              device const float *pmin [[buffer(8)]],\n"
    "                              device const float *pmax [[buffer(9)]],\n"
    "                              device const float *pld [[buffer(10)]],\n"
    "                              device const float *meta_f [[buffer(11)]],\n"
    "                              device const float *c1_s [[buffer(12)]],\n"
    "                              device const float *q_inv [[buffer(13)]],\n"
    "                              device const float *m_at_t [[buffer(14)]],\n"
    "                              device const float *a_con_t [[buffer(15)]],\n"
    "                              device float *pg_out [[buffer(16)]],\n"
    "                              device float *th_out [[buffer(17)]],\n"
    "                              device float *fl_out [[buffer(18)]],\n"
    "                              device float *lmp_out [[buffer(19)]],\n"
    "                              device uint *cong_out [[buffer(20)]],\n"
    "                              device float *obj_out [[buffer(21)]],\n"
    "                              device float *pres_out [[buffer(22)]],\n"
    "                              device float *dres_out [[buffer(23)]],\n"
    "                              device uint *conv_out [[buffer(24)]],\n"
    "                              device atomic_uint *st [[buffer(25)]],\n"
    "                              constant DcopfP &p [[buffer(26)]],\n"
    "                              threadgroup float4 *smem4 [[threadgroup(0)]],\n"
    "                              uint tgid [[threadgroup_position_in_grid]],\n"
    "                              uint tid [[thread_position_in_threadgroup]],\n"
    "                              uint s_id [[thread_index_in_simdgroup]],\n"
    "                              uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint s0 = p.s_lo + tgid * 4u;\n"
    "    if (s0 >= p.s_hi) return;\n"
    "    uint nloc = min(4u, p.s_hi - s0);\n"
    "    uint n = p.n_buses, m = p.n_branches, g = p.n_gens, nc = m + 1u;\n"
    "    float ps = meta_f[0], cs = meta_f[1], w_eq = meta_f[2];\n"
    "    float rho = meta_f[3], sigma = meta_f[4], alpha = meta_f[5], oma = 1.0f - alpha;\n"
    "    threadgroup float4 *t_rhsp = smem4;\n"
    "    threadgroup float4 *t_pt   = t_rhsp + g;\n"
    "    threadgroup float4 *t_rhsv = t_pt   + g;\n"
    "    threadgroup float4 *t_tmp  = t_rhsv + nc;\n"
    "    threadgroup float4 *t_busA = t_tmp  + 128u;\n"
    "    threadgroup float4 *t_busB = t_busA + n;\n"
    "    // 1. Init load & bounds for all 4 scenarios in one X_bus pass.\n"
    "    float4 psum = float4(0.0f);\n"
    "    for (uint i = tid; i < n; i += 128u) {\n"
    "        float4 v = float4(0.0f);\n"
    "        for (uint q = 0u; q < nloc; q++) v[q] = pld[(s0 + q) * n + i] / ps;\n"
    "        t_busA[i] = v;\n"
    "        psum += v;\n"
    "    }\n"
    "    psum = float4(simd_sum(psum.x), simd_sum(psum.y), simd_sum(psum.z), simd_sum(psum.w));\n"
    "    if (s_id == 0u) t_tmp[sg] = psum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float4 ptot = t_tmp[0] + t_tmp[1] + t_tmp[2] + t_tmp[3];\n"
    "    for (uint i = tid; i < n; i += 128u) {\n"
    "        float4 acc = float4(0.0f);\n"
    "        device const float *xr = xb + (ulong)i * n;\n"
    "        for (uint j = 0u; j < n; j++) acc = fma(xr[j], t_busA[j], acc);\n"
    "        t_busB[i] = acc;\n"
    "    }\n"
    "    float4 r_plo = float4(0.0f), r_phi = float4(0.0f);\n"
    "    float4 r_zp = float4(0.0f), r_yp = float4(0.0f);\n"
    "    float r_c1s = 0.0f;\n"
    "    if (tid < g) {\n"
    "        for (uint q = 0u; q < nloc; q++) {\n"
    "            r_plo[q] = pmin[(s0 + q) * g + tid] / ps;\n"
    "            r_phi[q] = pmax[(s0 + q) * g + tid] / ps;\n"
    "        }\n"
    "        r_zp = 0.5f * (r_plo + r_phi);\n"
    "        r_c1s = c1_s[tid];\n"
    "        t_pt[tid] = r_zp;\n"
    "        t_rhsp[tid] = sigma * r_zp - float4(r_c1s);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint r0 = tid, r1 = tid + 128u;\n"
    "    float4 r_lo0 = float4(0.0f), r_hi0 = float4(0.0f), r_zc0 = float4(0.0f), r_yc0 = float4(0.0f);\n"
    "    float4 r_lo1 = float4(0.0f), r_hi1 = float4(0.0f), r_zc1 = float4(0.0f), r_yc1 = float4(0.0f);\n"
    "    if (r0 < nc) {\n"
    "        if (r0 == 0u) { r_lo0 = w_eq * ptot; r_hi0 = r_lo0; }\n"
    "        else {\n"
    "            uint l = r0 - 1u;\n"
    "            float4 fl = bb[l] * (t_busB[bf[l]] - t_busB[bt[l]]);\n"
    "            float fms = fm[l] / ps;\n"
    "            r_lo0 = fl - float4(fms); r_hi0 = fl + float4(fms);\n"
    "        }\n"
    "        float4 v = float4(0.0f);\n"
    "        for (uint k = 0u; k < g; k++) v = fma(a_con_t[k * nc + r0], t_pt[k], v);\n"
    "        v = clamp(v, r_lo0, r_hi0);\n"
    "        r_zc0 = v; t_rhsv[r0] = rho * v;\n"
    "    }\n"
    "    if (r1 < nc) {\n"
    "        uint l = r1 - 1u;\n"
    "        float4 fl = bb[l] * (t_busB[bf[l]] - t_busB[bt[l]]);\n"
    "        float fms = fm[l] / ps;\n"
    "        r_lo1 = fl - float4(fms); r_hi1 = fl + float4(fms);\n"
    "        float4 v = float4(0.0f);\n"
    "        for (uint k = 0u; k < g; k++) v = fma(a_con_t[k * nc + r1], t_pt[k], v);\n"
    "        v = clamp(v, r_lo1, r_hi1);\n"
    "        r_zc1 = v; t_rhsv[r1] = rho * v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    // 2. Register-resident 4-wide ADMM loop with coalesced L1 reads.\n"
    "    uint g_stride = (g <= 32u) ? 32u : 64u;\n"
    "    uint copies = 128u / g_stride;\n"
    "    uint copy = tid / g_stride;\n"
    "    uint kg = tid - copy * g_stride;\n"
    "    uint rl_s = (nc * copy) / copies;\n"
    "    uint rh_s = (nc * (copy + 1u)) / copies;\n"
    "    float tol_stop = p.tol * 0.05f;\n"
    "    uint act = (1u << nloc) - 1u;\n"
    "    uint nf_mask = 0u;\n"
    "    uint local_nf = 0u;\n"
    "    for (uint it = 0u; it < p.max_iters && act != 0u; it++) {\n"
    "        bool chk = ((it & 15u) == 15u) || (it + 1u == p.max_iters);\n"
    "        bool4 ab = bool4((act & 1u) != 0u, (act & 2u) != 0u, (act & 4u) != 0u, (act & 8u) != 0u);\n"
    "        float4 acc = float4(0.0f);\n"
    "        if (kg < g) {\n"
    "            if (copy == 0u) {\n"
    "                uint j = 0u;\n"
    "                for (; j + 4u <= g; j += 4u) {\n"
    "                    acc = fma(q_inv[(j + 0u) * g + kg], t_rhsp[j + 0u], acc);\n"
    "                    acc = fma(q_inv[(j + 1u) * g + kg], t_rhsp[j + 1u], acc);\n"
    "                    acc = fma(q_inv[(j + 2u) * g + kg], t_rhsp[j + 2u], acc);\n"
    "                    acc = fma(q_inv[(j + 3u) * g + kg], t_rhsp[j + 3u], acc);\n"
    "                }\n"
    "                for (; j < g; j++) acc = fma(q_inv[j * g + kg], t_rhsp[j], acc);\n"
    "            }\n"
    "            uint r = rl_s;\n"
    "            for (; r + 4u <= rh_s; r += 4u) {\n"
    "                acc = fma(m_at_t[(r + 0u) * g + kg], t_rhsv[r + 0u], acc);\n"
    "                acc = fma(m_at_t[(r + 1u) * g + kg], t_rhsv[r + 1u], acc);\n"
    "                acc = fma(m_at_t[(r + 2u) * g + kg], t_rhsv[r + 2u], acc);\n"
    "                acc = fma(m_at_t[(r + 3u) * g + kg], t_rhsv[r + 3u], acc);\n"
    "            }\n"
    "            for (; r < rh_s; r++) acc = fma(m_at_t[r * g + kg], t_rhsv[r], acc);\n"
    "            t_tmp[copy * g_stride + kg] = acc;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float4 my_err = float4((local_nf & 1u) ? INFINITY : 0.0f,\n"
    "                               (local_nf & 2u) ? INFINITY : 0.0f,\n"
    "                               (local_nf & 4u) ? INFINITY : 0.0f,\n"
    "                               (local_nf & 8u) ? INFINITY : 0.0f);\n"
    "        if (tid < g) {\n"
    "            float4 ptv = t_tmp[tid];\n"
    "            for (uint cp = 1u; cp < copies; cp++) ptv += t_tmp[cp * g_stride + tid];\n"
    "            t_pt[tid] = ptv;\n"
    "            float4 ph = fma(float4(alpha), ptv, oma * r_zp);\n"
    "            float4 zn = ph + r_yp / sigma;\n"
    "            bool4 zbad = !isfinite(zn) & ab;\n"
    "            if (any(zbad)) {\n"
    "                for (uint q = 0u; q < nloc; q++) if (zbad[q]) { local_nf |= (1u << q); my_err[q] = INFINITY; }\n"
    "            }\n"
    "            bool4 upd = ab & !zbad;\n"
    "            float4 zc = clamp(zn, r_plo, r_phi);\n"
    "            float4 yn = fma(float4(sigma), ph - zc, r_yp);\n"
    "            if (chk) {\n"
    "                float4 er = fmax(fabs(ptv - zc), sigma * fabs(zc - r_zp));\n"
    "                my_err = select(my_err, fmax(my_err, er), upd);\n"
    "            }\n"
    "            r_zp = select(r_zp, zc, upd);\n"
    "            r_yp = select(r_yp, yn, upd);\n"
    "            t_rhsp[tid] = fma(float4(sigma), r_zp, -r_yp - float4(r_c1s));\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (r0 < nc) {\n"
    "            float4 vtv = float4(0.0f);\n"
    "            uint k = 0u;\n"
    "            for (; k + 4u <= g; k += 4u) {\n"
    "                vtv = fma(a_con_t[(k + 0u) * nc + r0], t_pt[k + 0u], vtv);\n"
    "                vtv = fma(a_con_t[(k + 1u) * nc + r0], t_pt[k + 1u], vtv);\n"
    "                vtv = fma(a_con_t[(k + 2u) * nc + r0], t_pt[k + 2u], vtv);\n"
    "                vtv = fma(a_con_t[(k + 3u) * nc + r0], t_pt[k + 3u], vtv);\n"
    "            }\n"
    "            for (; k < g; k++) vtv = fma(a_con_t[k * nc + r0], t_pt[k], vtv);\n"
    "            float4 vh = fma(float4(alpha), vtv, oma * r_zc0);\n"
    "            float4 zn = vh + r_yc0 / rho;\n"
    "            bool4 zbad = !isfinite(zn) & ab;\n"
    "            if (any(zbad)) {\n"
    "                for (uint q = 0u; q < nloc; q++) if (zbad[q]) { local_nf |= (1u << q); my_err[q] = INFINITY; }\n"
    "            }\n"
    "            bool4 upd = ab & !zbad;\n"
    "            float4 zc = clamp(zn, r_lo0, r_hi0);\n"
    "            float4 yn = fma(float4(rho), vh - zc, r_yc0);\n"
    "            if (chk) {\n"
    "                float4 er = fmax(fabs(vtv - zc), rho * fabs(zc - r_zc0));\n"
    "                my_err = select(my_err, fmax(my_err, er), upd);\n"
    "            }\n"
    "            r_zc0 = select(r_zc0, zc, upd);\n"
    "            r_yc0 = select(r_yc0, yn, upd);\n"
    "            t_rhsv[r0] = fma(float4(rho), r_zc0, -r_yc0);\n"
    "        }\n"
    "        if (r1 < nc) {\n"
    "            float4 vtv = float4(0.0f);\n"
    "            uint k = 0u;\n"
    "            for (; k + 4u <= g; k += 4u) {\n"
    "                vtv = fma(a_con_t[(k + 0u) * nc + r1], t_pt[k + 0u], vtv);\n"
    "                vtv = fma(a_con_t[(k + 1u) * nc + r1], t_pt[k + 1u], vtv);\n"
    "                vtv = fma(a_con_t[(k + 2u) * nc + r1], t_pt[k + 2u], vtv);\n"
    "                vtv = fma(a_con_t[(k + 3u) * nc + r1], t_pt[k + 3u], vtv);\n"
    "            }\n"
    "            for (; k < g; k++) vtv = fma(a_con_t[k * nc + r1], t_pt[k], vtv);\n"
    "            float4 vh = fma(float4(alpha), vtv, oma * r_zc1);\n"
    "            float4 zn = vh + r_yc1 / rho;\n"
    "            bool4 zbad = !isfinite(zn) & ab;\n"
    "            if (any(zbad)) {\n"
    "                for (uint q = 0u; q < nloc; q++) if (zbad[q]) { local_nf |= (1u << q); my_err[q] = INFINITY; }\n"
    "            }\n"
    "            bool4 upd = ab & !zbad;\n"
    "            float4 zc = clamp(zn, r_lo1, r_hi1);\n"
    "            float4 yn = fma(float4(rho), vh - zc, r_yc1);\n"
    "            if (chk) {\n"
    "                float4 er = fmax(fabs(vtv - zc), rho * fabs(zc - r_zc1));\n"
    "                my_err = select(my_err, fmax(my_err, er), upd);\n"
    "            }\n"
    "            r_zc1 = select(r_zc1, zc, upd);\n"
    "            r_yc1 = select(r_yc1, yn, upd);\n"
    "            t_rhsv[r1] = fma(float4(rho), r_zc1, -r_yc1);\n"
    "        }\n"
    "        if (chk) {\n"
    "            float4 em = float4(simd_max(my_err.x), simd_max(my_err.y), simd_max(my_err.z), simd_max(my_err.w));\n"
    "            if (s_id == 0u) t_tmp[sg] = em;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float4 gerr = fmax(fmax(t_tmp[0], t_tmp[1]), fmax(t_tmp[2], t_tmp[3]));\n"
    "            for (uint q = 0u; q < nloc; q++) {\n"
    "                if ((act & (1u << q)) == 0u) continue;\n"
    "                if (!isfinite(gerr[q])) { nf_mask |= (1u << q); act &= ~(1u << q); }\n"
    "                else if (gerr[q] <= tol_stop) { act &= ~(1u << q); }\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    // Spill converged zp, yp, yc to TG SRAM for 4-wide batched Post.\n"
    "    if (tid < g) { t_pt[tid] = r_zp; t_rhsp[tid] = r_yp; }\n"
    "    if (r0 < nc) t_rhsv[r0] = r_yc0;\n"
    "    if (r1 < nc) t_rhsv[r1] = r_yc1;\n"
    "    for (uint i = tid; i < n; i += 128u) {\n"
    "        float4 pl = float4(0.0f);\n"
    "        for (uint q = 0u; q < nloc; q++) pl[q] = -pld[(s0 + q) * n + i];\n"
    "        t_busA[i] = pl;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float4 pr_v = float4(0.0f), obj_v = float4(0.0f);\n"
    "        for (uint q = 0u; q < nloc; q++) {\n"
    "            uint s = s0 + q;\n"
    "            if ((nf_mask & (1u << q)) != 0u) continue;\n"
    "            float2 sum_pg = float2(0.0f, 0.0f), sum_pd = float2(0.0f, 0.0f), obj_df = float2(0.0f, 0.0f);\n"
    "            for (uint i = 0u; i < n; i++) sum_pd = df_add_f(sum_pd, pld[s * n + i]);\n"
    "            float pr = 0.0f;\n"
    "            for (uint k = 0u; k < g; k++) {\n"
    "                float pgk = t_pt[k][q] * ps;\n"
    "                pg_out[s * g + k] = pgk;\n"
    "                t_busA[gbus[k]][q] += pgk;\n"
    "                sum_pg = df_add_f(sum_pg, pgk);\n"
    "                obj_df = df_add_f(obj_df, 0.5f * c2[k] * pgk * pgk + c1[k] * pgk);\n"
    "                pr = fmax(pr, fmax((pmin[s * g + k] - pgk) / ps, (pgk - pmax[s * g + k]) / ps));\n"
    "            }\n"
    "            float bal = fabs((sum_pg.x - sum_pd.x) + (sum_pg.y - sum_pd.y)) / ps;\n"
    "            pr_v[q] = fmax(pr, bal);\n"
    "            obj_v[q] = obj_df.x + obj_df.y;\n"
    "        }\n"
    "        t_tmp[0] = pr_v; t_tmp[1] = obj_v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    // theta = X_bus * p_net for all 4 scenarios in 1 X_bus pass -> stored in t_busB.\n"
    "    for (uint i = tid; i < n; i += 128u) {\n"
    "        float4 acc = float4(0.0f);\n"
    "        device const float *xr = xb + (ulong)i * n;\n"
    "        for (uint j = 0u; j < n; j++) acc = fma(xr[j], t_busA[j], acc);\n"
    "        float4 tv = (i == p.slack_bus) ? float4(0.0f) : acc;\n"
    "        t_busB[i] = tv;\n"
    "        for (uint q = 0u; q < nloc; q++) {\n"
    "            if ((nf_mask & (1u << q)) == 0u) th_out[(s0 + q) * n + i] = tv[q];\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint i = tid; i < n; i += 128u) t_busA[i] = float4(0.0f);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float4 pr_v = t_tmp[0];\n"
    "        float tol_c = fmax(p.tol * 2.0f, 1e-4f);\n"
    "        for (uint l = 0u; l < m; l++) {\n"
    "            uint fl = bf[l], tl = bt[l];\n"
    "            float4 flow = bb[l] * (t_busB[fl] - t_busB[tl]);\n"
    "            float4 en = t_rhsv[l + 1u];\n"
    "            float4 be = bb[l] * (en * cs);\n"
    "            t_busA[fl] += be; t_busA[tl] -= be;\n"
    "            for (uint q = 0u; q < nloc; q++) {\n"
    "                if ((nf_mask & (1u << q)) != 0u) continue;\n"
    "                uint s = s0 + q;\n"
    "                fl_out[s * m + l] = flow[q];\n"
    "                float fd = (fabs(flow[q]) - fm[l]) / ps;\n"
    "                if (!isfinite(flow[q]) || !isfinite(fd)) nf_mask |= (1u << q);\n"
    "                else pr_v[q] = fmax(pr_v[q], fd);\n"
    "                uint cf = 0u;\n"
    "                if (en[q] > tol_c) cf = 1u;\n"
    "                else if (en[q] < -tol_c) cf = 2u;\n"
    "                cong_out[s * m + l] = cf;\n"
    "            }\n"
    "        }\n"
    "        t_tmp[0] = pr_v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    // lmp = lam_sys - X_bus * q_cong for all 4 scenarios in 1 X_bus pass -> t_busB.\n"
    "    float4 lam_sys = (-w_eq * t_rhsv[0]) * cs;\n"
    "    uint post_nf = 0u;\n"
    "    for (uint i = tid; i < n; i += 128u) {\n"
    "        float4 acc = float4(0.0f);\n"
    "        device const float *xr = xb + (ulong)i * n;\n"
    "        for (uint j = 0u; j < n; j++) acc = fma(xr[j], t_busA[j], acc);\n"
    "        float4 lv = lam_sys - acc;\n"
    "        float4 tv = t_busB[i];\n"
    "        t_busB[i] = lv;\n"
    "        for (uint q = 0u; q < nloc; q++) {\n"
    "            if ((nf_mask & (1u << q)) != 0u) continue;\n"
    "            lmp_out[(s0 + q) * n + i] = lv[q];\n"
    "            if (!isfinite(lv[q]) || !isfinite(tv[q])) post_nf |= (1u << q);\n"
    "        }\n"
    "    }\n"
    "    post_nf = simd_or(post_nf);\n"
    "    if (s_id == 0u) t_tmp[4u + sg] = float4(as_type<float>(post_nf));\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint pnf = as_type<uint>(t_tmp[4].x) | as_type<uint>(t_tmp[5].x) |\n"
    "                   as_type<uint>(t_tmp[6].x) | as_type<uint>(t_tmp[7].x);\n"
    "        nf_mask |= pnf;\n"
    "        if (nf_mask != 0u) st_or(st, PWR_ST_NONFIN);\n"
    "        float4 pr_v = t_tmp[0], obj_v = t_tmp[1];\n"
    "        for (uint q = 0u; q < nloc; q++) {\n"
    "            uint s = s0 + q;\n"
    "            if ((nf_mask & (1u << q)) != 0u) {\n"
    "                obj_out[s] = NAN; pres_out[s] = NAN; dres_out[s] = NAN; conv_out[s] = 0u;\n"
    "                continue;\n"
    "            }\n"
    "            float dr = 0.0f;\n"
    "            bool dr_nf = false;\n"
    "            for (uint k = 0u; k < g; k++) {\n"
    "                float pgk = t_pt[k][q] * ps;\n"
    "                float ypk = t_rhsp[k][q] * cs;\n"
    "                float mhi = ypk > 0.0f ? ypk : 0.0f;\n"
    "                float mlo = ypk < 0.0f ? -ypk : 0.0f;\n"
    "                float stat = fabs(c2[k] * pgk + c1[k] - t_busB[gbus[k]][q] - mlo + mhi) / cs;\n"
    "                float cl = fmin(mlo / cs, fabs(pgk - pmin[s * g + k]) / ps);\n"
    "                float ch = fmin(mhi / cs, fabs(pmax[s * g + k] - pgk) / ps);\n"
    "                if (!isfinite(pgk) || !isfinite(ypk) || !isfinite(stat) || !isfinite(cl) || !isfinite(ch)) {\n"
    "                    dr_nf = true;\n"
    "                } else {\n"
    "                    dr = fmax(dr, fmax(stat, fmax(cl, ch)));\n"
    "                }\n"
    "            }\n"
    "            float pr = pr_v[q], ov = obj_v[q];\n"
    "            if (dr_nf || !isfinite(ov) || !isfinite(pr) || !isfinite(dr)) {\n"
    "                st_or(st, PWR_ST_NONFIN);\n"
    "                obj_out[s] = NAN; pres_out[s] = NAN; dres_out[s] = NAN; conv_out[s] = 0u;\n"
    "            } else {\n"
    "                obj_out[s] = ov; pres_out[s] = pr; dres_out[s] = dr;\n"
    "                conv_out[s] = (pr <= p.tol && dr <= p.tol) ? 1u : 0u;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// Persistent single-dispatch TG-SRAM DC-OPF ADMM solver (128 threads/TG, 1 TG/scenario).\n"
    "// Fuses Init + all ADMM iterations (with per-scenario early exit) + Post for\n"
    "// g <= 64, nc <= 512, n <= 256 -> zero DRAM traffic during ADMM!\n"
    "kernel void k_dcopf_tg_solve(device const uint *bf [[buffer(0)]],\n"
    "                             device const uint *bt [[buffer(1)]],\n"
    "                             device const float *bb [[buffer(2)]],\n"
    "                             device const float *fm [[buffer(3)]],\n"
    "                             device const float *xb [[buffer(4)]],\n"
    "                             device const uint *gbus [[buffer(5)]],\n"
    "                             device const float *c2 [[buffer(6)]],\n"
    "                             device const float *c1 [[buffer(7)]],\n"
    "                             device const float *pmin [[buffer(8)]],\n"
    "                             device const float *pmax [[buffer(9)]],\n"
    "                             device const float *pld [[buffer(10)]],\n"
    "                             device const float *meta_f [[buffer(11)]],\n"
    "                             device const float *c1_s [[buffer(12)]],\n"
    "                             device const float *q_inv [[buffer(13)]],\n"
    "                             device const float *m_at_t [[buffer(14)]],\n"
    "                             device const float *a_con_t [[buffer(15)]],\n"
    "                             device float *pg_out [[buffer(16)]],\n"
    "                             device float *th_out [[buffer(17)]],\n"
    "                             device float *fl_out [[buffer(18)]],\n"
    "                             device float *lmp_out [[buffer(19)]],\n"
    "                             device uint *cong_out [[buffer(20)]],\n"
    "                             device float *obj_out [[buffer(21)]],\n"
    "                             device float *pres_out [[buffer(22)]],\n"
    "                             device float *dres_out [[buffer(23)]],\n"
    "                             device uint *conv_out [[buffer(24)]],\n"
    "                             device atomic_uint *st [[buffer(25)]],\n"
    "                             constant DcopfP &p [[buffer(26)]],\n"
    "                             threadgroup float *smem [[threadgroup(0)]],\n"
    "                             uint tgid [[threadgroup_position_in_grid]],\n"
    "                             uint tid [[thread_position_in_threadgroup]],\n"
    "                             uint s_id [[thread_index_in_simdgroup]],\n"
    "                             uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint s = p.s_lo + tgid;\n"
    "    if (s >= p.s_hi) return;\n"
    "    uint n = p.n_buses, m = p.n_branches, g = p.n_gens, nc = m + 1u;\n"
    "    float ps = meta_f[0], cs = meta_f[1], w_eq = meta_f[2];\n"
    "    float rho = meta_f[3], sigma = meta_f[4], alpha = meta_f[5], oma = 1.0f - alpha;\n"
    "    threadgroup float *t_plo  = smem;\n"
    "    threadgroup float *t_phi  = t_plo  + g;\n"
    "    threadgroup float *t_zp   = t_phi  + g;\n"
    "    threadgroup float *t_yp   = t_zp   + g;\n"
    "    threadgroup float *t_pt   = t_yp   + g;\n"
    "    threadgroup float *t_rhsp = t_pt   + g;\n"
    "    threadgroup float *t_c1s  = t_rhsp + g;\n"
    "    threadgroup float *t_lcon = t_c1s  + g;\n"
    "    threadgroup float *t_ucon = t_lcon + nc;\n"
    "    threadgroup float *t_zc   = t_ucon + nc;\n"
    "    threadgroup float *t_yc   = t_zc   + nc;\n"
    "    threadgroup float *t_rhsv = t_yc   + nc;\n"
    "    threadgroup float *t_busA = t_rhsv + nc;\n"
    "    threadgroup float *t_busB = t_busA + n;\n"
    "    threadgroup float *t_tmp  = t_busB + n;\n"
    "    // 1. Init load & bounds in TG SRAM.\n"
    "    float psum = 0.0f;\n"
    "    for (uint i = tid; i < n; i += 128u) {\n"
    "        float v = pld[s * n + i] / ps;\n"
    "        t_busA[i] = v;\n"
    "        psum += v;\n"
    "    }\n"
    "    psum = simd_sum(psum);\n"
    "    if (s_id == 0u) t_tmp[sg] = psum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float ptot = t_tmp[0] + t_tmp[1] + t_tmp[2] + t_tmp[3];\n"
    "    for (uint i = tid; i < n; i += 128u) {\n"
    "        float acc = 0.0f;\n"
    "        device const float *xr = xb + (ulong)i * n;\n"
    "        for (uint j = 0u; j < n; j++) acc = fma(xr[j], t_busA[j], acc);\n"
    "        t_busB[i] = acc;\n"
    "    }\n"
    "    if (tid < g) {\n"
    "        float lo = pmin[s * g + tid] / ps, hi = pmax[s * g + tid] / ps;\n"
    "        float mid = 0.5f * (lo + hi);\n"
    "        float c1v = c1_s[tid];\n"
    "        t_plo[tid] = lo; t_phi[tid] = hi;\n"
    "        t_zp[tid] = mid; t_yp[tid] = 0.0f;\n"
    "        t_c1s[tid] = c1v;\n"
    "        t_rhsp[tid] = sigma * mid - c1v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint r = tid; r < nc; r += 128u) {\n"
    "        float lo, hi;\n"
    "        if (r == 0u) { lo = w_eq * ptot; hi = lo; }\n"
    "        else {\n"
    "            uint l = r - 1u;\n"
    "            float fload = bb[l] * (t_busB[bf[l]] - t_busB[bt[l]]);\n"
    "            float fms = fm[l] / ps;\n"
    "            lo = fload - fms; hi = fload + fms;\n"
    "        }\n"
    "        t_lcon[r] = lo; t_ucon[r] = hi;\n"
    "        float v = 0.0f;\n"
    "        for (uint k = 0u; k < g; k++) v = fma(a_con_t[k * nc + r], t_zp[k], v);\n"
    "        if (v < lo) v = lo; if (v > hi) v = hi;\n"
    "        t_zc[r] = v; t_yc[r] = 0.0f;\n"
    "        t_rhsv[r] = rho * v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    // 2. Persistent ADMM loop entirely inside TG SRAM with coalesced L1 reads!\n"
    "    uint g_stride = (g <= 32u) ? 32u : 64u;\n"
    "    uint copies = 128u / g_stride;\n"
    "    uint copy = tid / g_stride;\n"
    "    uint kg = tid - copy * g_stride;\n"
    "    uint r_lo = (nc * copy) / copies;\n"
    "    uint r_hi = (nc * (copy + 1u)) / copies;\n"
    "    float tol_stop = p.tol * 0.05f;\n"
    "    bool nonfin = false;\n"
    "    bool local_nf = false;\n"
    "    for (uint it = 0u; it < p.max_iters; it++) {\n"
    "        bool chk = ((it & 15u) == 15u) || (it + 1u == p.max_iters);\n"
    "        float acc = 0.0f;\n"
    "        if (kg < g) {\n"
    "            if (copy == 0u) {\n"
    "                uint j = 0u;\n"
    "                for (; j + 4u <= g; j += 4u) {\n"
    "                    acc = fma(q_inv[(j + 0u) * g + kg], t_rhsp[j + 0u], acc);\n"
    "                    acc = fma(q_inv[(j + 1u) * g + kg], t_rhsp[j + 1u], acc);\n"
    "                    acc = fma(q_inv[(j + 2u) * g + kg], t_rhsp[j + 2u], acc);\n"
    "                    acc = fma(q_inv[(j + 3u) * g + kg], t_rhsp[j + 3u], acc);\n"
    "                }\n"
    "                for (; j < g; j++) acc = fma(q_inv[j * g + kg], t_rhsp[j], acc);\n"
    "            }\n"
    "            uint r = r_lo;\n"
    "            for (; r + 4u <= r_hi; r += 4u) {\n"
    "                acc = fma(m_at_t[(r + 0u) * g + kg], t_rhsv[r + 0u], acc);\n"
    "                acc = fma(m_at_t[(r + 1u) * g + kg], t_rhsv[r + 1u], acc);\n"
    "                acc = fma(m_at_t[(r + 2u) * g + kg], t_rhsv[r + 2u], acc);\n"
    "                acc = fma(m_at_t[(r + 3u) * g + kg], t_rhsv[r + 3u], acc);\n"
    "            }\n"
    "            for (; r < r_hi; r++) acc = fma(m_at_t[r * g + kg], t_rhsv[r], acc);\n"
    "            t_tmp[copy * g_stride + kg] = acc;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float my_err = local_nf ? INFINITY : 0.0f;\n"
    "        if (tid < g) {\n"
    "            float ptv = t_tmp[tid];\n"
    "            for (uint cp = 1u; cp < copies; cp++) ptv += t_tmp[cp * g_stride + tid];\n"
    "            t_pt[tid] = ptv;\n"
    "            float zold = t_zp[tid];\n"
    "            float yold = t_yp[tid];\n"
    "            float ph = fma(alpha, ptv, oma * zold);\n"
    "            float zn = ph + yold / sigma;\n"
    "            if (!isfinite(zn)) {\n"
    "                local_nf = true; my_err = INFINITY;\n"
    "            } else {\n"
    "                float lo = t_plo[tid], hi = t_phi[tid];\n"
    "                if (zn < lo) zn = lo; if (zn > hi) zn = hi;\n"
    "                float yn = fma(sigma, ph - zn, yold);\n"
    "                t_zp[tid] = zn; t_yp[tid] = yn;\n"
    "                t_rhsp[tid] = fma(sigma, zn, -yn - t_c1s[tid]);\n"
    "                if (chk) my_err = fmax(my_err, fmax(fabs(ptv - zn), sigma * fabs(zn - zold)));\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint r = tid; r < nc; r += 128u) {\n"
    "            float vtv = 0.0f;\n"
    "            uint k = 0u;\n"
    "            for (; k + 4u <= g; k += 4u) {\n"
    "                vtv = fma(a_con_t[(k + 0u) * nc + r], t_pt[k + 0u], vtv);\n"
    "                vtv = fma(a_con_t[(k + 1u) * nc + r], t_pt[k + 1u], vtv);\n"
    "                vtv = fma(a_con_t[(k + 2u) * nc + r], t_pt[k + 2u], vtv);\n"
    "                vtv = fma(a_con_t[(k + 3u) * nc + r], t_pt[k + 3u], vtv);\n"
    "            }\n"
    "            for (; k < g; k++) vtv = fma(a_con_t[k * nc + r], t_pt[k], vtv);\n"
    "            float zold = t_zc[r];\n"
    "            float yold = t_yc[r];\n"
    "            float vh = fma(alpha, vtv, oma * zold);\n"
    "            float zn = vh + yold / rho;\n"
    "            if (!isfinite(zn)) {\n"
    "                local_nf = true; my_err = INFINITY;\n"
    "            } else {\n"
    "                float lo = t_lcon[r], hi = t_ucon[r];\n"
    "                if (zn < lo) zn = lo; if (zn > hi) zn = hi;\n"
    "                float yn = fma(rho, vh - zn, yold);\n"
    "                t_zc[r] = zn; t_yc[r] = yn;\n"
    "                t_rhsv[r] = fma(rho, zn, -yn);\n"
    "                if (chk) my_err = fmax(my_err, fmax(fabs(vtv - zn), rho * fabs(zn - zold)));\n"
    "            }\n"
    "        }\n"
    "        if (chk) {\n"
    "            my_err = simd_max(my_err);\n"
    "            if (s_id == 0u) t_tmp[sg] = my_err;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float gerr = fmax(fmax(t_tmp[0], t_tmp[1]), fmax(t_tmp[2], t_tmp[3]));\n"
    "            if (!isfinite(gerr)) { nonfin = true; break; }\n"
    "            if (gerr <= tol_stop) break;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (nonfin) {\n"
    "        if (tid == 0u) {\n"
    "            st_or(st, PWR_ST_NONFIN);\n"
    "            obj_out[s] = NAN; pres_out[s] = NAN; dres_out[s] = NAN; conv_out[s] = 0u;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    // 3. Post-processing directly from TG SRAM (exact pg, theta, flow, lmp, KKT).\n"
    "    for (uint i = tid; i < n; i += 128u) {\n"
    "        t_busA[i] = -pld[s * n + i];\n"
    "        t_busB[i] = 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float2 sum_pg = float2(0.0f, 0.0f), sum_pd = float2(0.0f, 0.0f), obj_df = float2(0.0f, 0.0f);\n"
    "        for (uint i = 0u; i < n; i++) sum_pd = df_add_f(sum_pd, pld[s * n + i]);\n"
    "        float pr = 0.0f;\n"
    "        bool pr_nf = false;\n"
    "        for (uint k = 0u; k < g; k++) {\n"
    "            float pgk = t_zp[k] * ps;\n"
    "            pg_out[s * g + k] = pgk;\n"
    "            t_busA[gbus[k]] += pgk;\n"
    "            sum_pg = df_add_f(sum_pg, pgk);\n"
    "            obj_df = df_add_f(obj_df, 0.5f * c2[k] * pgk * pgk + c1[k] * pgk);\n"
    "            float vl = (pmin[s * g + k] - pgk) / ps;\n"
    "            float vh = (pgk - pmax[s * g + k]) / ps;\n"
    "            if (!isfinite(pgk) || !isfinite(vl) || !isfinite(vh)) pr_nf = true;\n"
    "            else pr = fmax(pr, fmax(vl, vh));\n"
    "        }\n"
    "        float bal = fabs((sum_pg.x - sum_pd.x) + (sum_pg.y - sum_pd.y)) / ps;\n"
    "        if (pr_nf || !isfinite(bal)) pr = NAN;\n"
    "        else pr = fmax(pr, bal);\n"
    "        t_tmp[0] = pr;\n"
    "        t_tmp[1] = obj_df.x + obj_df.y;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    // theta = X_bus * p_net -> staged in t_busB[0..n-1] (never overlaps t_yc!), then moved to t_busA.\n"
    "    for (uint i = tid; i < n; i += 128u) {\n"
    "        float acc = 0.0f;\n"
    "        device const float *xr = xb + (ulong)i * n;\n"
    "        for (uint j = 0u; j < n; j++) acc = fma(xr[j], t_busA[j], acc);\n"
    "        float tv = (i == p.slack_bus) ? 0.0f : acc;\n"
    "        t_busB[i] = tv;\n"
    "        th_out[s * n + i] = tv;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint i = tid; i < n; i += 128u) {\n"
    "        t_busA[i] = t_busB[i];\n"
    "        t_busB[i] = 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float pr = t_tmp[0];\n"
    "        bool pr_nf = !isfinite(pr);\n"
    "        float tol_c = fmax(p.tol * 2.0f, 1e-4f);\n"
    "        for (uint l = 0u; l < m; l++) {\n"
    "            uint fl = bf[l], tl = bt[l];\n"
    "            float flow = bb[l] * (t_busA[fl] - t_busA[tl]);\n"
    "            fl_out[s * m + l] = flow;\n"
    "            float fd = (fabs(flow) - fm[l]) / ps;\n"
    "            if (!isfinite(flow) || !isfinite(fd)) pr_nf = true;\n"
    "            else pr = fmax(pr, fd);\n"
    "            float en = t_yc[l + 1u];\n"
    "            uint cf = 0u;\n"
    "            if (en > tol_c) cf = 1u;\n"
    "            else if (en < -tol_c) cf = 2u;\n"
    "            cong_out[s * m + l] = cf;\n"
    "            float be = bb[l] * (en * cs);\n"
    "            t_busB[fl] += be; t_busB[tl] -= be;\n"
    "        }\n"
    "        t_tmp[0] = pr_nf ? NAN : pr;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float lam_sys = (-w_eq * t_yc[0]) * cs;\n"
    "    for (uint i = tid; i < n; i += 128u) {\n"
    "        float acc = 0.0f;\n"
    "        device const float *xr = xb + (ulong)i * n;\n"
    "        for (uint j = 0u; j < n; j++) acc = fma(xr[j], t_busB[j], acc);\n"
    "        float lv = lam_sys - acc;\n"
    "        float tv = t_busA[i];\n"
    "        t_busA[i] = lv;\n"
    "        lmp_out[s * n + i] = lv;\n"
    "        if (!isfinite(lv) || !isfinite(tv)) st_or(st, PWR_ST_NONFIN);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float dr = 0.0f;\n"
    "        bool dr_nf = false;\n"
    "        for (uint k = 0u; k < g; k++) {\n"
    "            float pgk = t_zp[k] * ps;\n"
    "            float ypk = t_yp[k] * cs;\n"
    "            float mhi = ypk > 0.0f ? ypk : 0.0f;\n"
    "            float mlo = ypk < 0.0f ? -ypk : 0.0f;\n"
    "            float stat = fabs(c2[k] * pgk + c1[k] - t_busA[gbus[k]] - mlo + mhi) / cs;\n"
    "            float cl = fmin(mlo / cs, fabs(pgk - pmin[s * g + k]) / ps);\n"
    "            float ch = fmin(mhi / cs, fabs(pmax[s * g + k] - pgk) / ps);\n"
    "            if (!isfinite(pgk) || !isfinite(ypk) || !isfinite(stat) || !isfinite(cl) || !isfinite(ch)) {\n"
    "                dr_nf = true;\n"
    "            } else {\n"
    "                dr = fmax(dr, fmax(stat, fmax(cl, ch)));\n"
    "            }\n"
    "        }\n"
    "        float pr = t_tmp[0], ov = t_tmp[1];\n"
    "        if (dr_nf || !isfinite(ov) || !isfinite(pr) || !isfinite(dr)) {\n"
    "            st_or(st, PWR_ST_NONFIN);\n"
    "            obj_out[s] = NAN; pres_out[s] = NAN; dres_out[s] = NAN; conv_out[s] = 0u;\n"
    "        } else {\n"
    "            obj_out[s] = ov; pres_out[s] = pr; dres_out[s] = dr;\n"
    "            conv_out[s] = (pr <= p.tol && dr <= p.tol) ? 1u : 0u;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// 1 TG per scenario: initializes bounds (l_con, u_con, p_lo, p_hi) and ADMM state.\n"
    "kernel void k_dcopf_init(device const uint *bf [[buffer(0)]],\n"
    "                         device const uint *bt [[buffer(1)]],\n"
    "                         device const float *bb [[buffer(2)]],\n"
    "                         device const float *fm [[buffer(3)]],\n"
    "                         device const float *xb [[buffer(4)]],\n"
    "                         device const float *pmin [[buffer(5)]],\n"
    "                         device const float *pmax [[buffer(6)]],\n"
    "                         device const float *pld [[buffer(7)]],\n"
    "                         device const float *a_con [[buffer(8)]],\n"
    "                         device const float *meta_f [[buffer(9)]],\n"
    "                         device float *p_lo [[buffer(10)]],\n"
    "                         device float *p_hi [[buffer(11)]],\n"
    "                         device float *l_con [[buffer(12)]],\n"
    "                         device float *u_con [[buffer(13)]],\n"
    "                         device float *zp [[buffer(14)]],\n"
    "                         device float *yp [[buffer(15)]],\n"
    "                         device float *zc [[buffer(16)]],\n"
    "                         device float *yc [[buffer(17)]],\n"
    "                         device uint *active [[buffer(18)]],\n"
    "                         device const uint *st [[buffer(19)]],\n"
    "                         constant DcopfP &p [[buffer(20)]],\n"
    "                         uint tgid [[threadgroup_position_in_grid]],\n"
    "                         uint tid [[thread_position_in_threadgroup]],\n"
    "                         uint s_id [[thread_index_in_simdgroup]],\n"
    "                         uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (st[0] != 0u) return;\n"
    "    uint s = p.s_lo + tgid;\n"
    "    if (s >= p.s_hi) return;\n"
    "    uint n = p.n_buses, m = p.n_branches, g = p.n_gens, nc = m + 1u;\n"
    "    float ps = meta_f[0], w_eq = meta_f[2];\n"
    "    threadgroup float t_pl[512], t_th[512], t_zp[512];\n"
    "    threadgroup float s_sum[8];\n"
    "    float psum = 0.0f;\n"
    "    for (uint i = tid; i < n; i += PWR_TG) {\n"
    "        float v = pld[s * n + i] / ps;\n"
    "        t_pl[i] = v;\n"
    "        psum += v;\n"
    "    }\n"
    "    psum = simd_sum(psum);\n"
    "    if (s_id == 0u) s_sum[sg] = psum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float tot = 0.0f;\n"
    "        for (uint w = 0u; w < 8u; w++) tot += s_sum[w];\n"
    "        s_sum[0] = tot;\n"
    "        active[tgid] = 1u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint i = tid; i < n; i += PWR_TG) {\n"
    "        float acc = 0.0f;\n"
    "        device const float *xr = xb + (ulong)i * n;\n"
    "        for (uint j = 0u; j < n; j++) acc = fma(xr[j], t_pl[j], acc);\n"
    "        t_th[i] = acc;\n"
    "    }\n"
    "    for (uint k = tid; k < g; k += PWR_TG) {\n"
    "        float lo = pmin[s * g + k] / ps, hi = pmax[s * g + k] / ps;\n"
    "        float mid = 0.5f * (lo + hi);\n"
    "        p_lo[tgid * g + k] = lo; p_hi[tgid * g + k] = hi;\n"
    "        zp[tgid * g + k] = mid; yp[tgid * g + k] = 0.0f;\n"
    "        t_zp[k] = mid;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint r = tid; r < nc; r += PWR_TG) {\n"
    "        float lo, hi;\n"
    "        if (r == 0u) {\n"
    "            lo = w_eq * s_sum[0]; hi = lo;\n"
    "        } else {\n"
    "            uint l = r - 1u;\n"
    "            float fload = bb[l] * (t_th[bf[l]] - t_th[bt[l]]);\n"
    "            float fms = fm[l] / ps;\n"
    "            lo = fload - fms; hi = fload + fms;\n"
    "        }\n"
    "        l_con[tgid * nc + r] = lo; u_con[tgid * nc + r] = hi;\n"
    "        float v = 0.0f;\n"
    "        for (uint k = 0u; k < g; k++) v = fma(a_con[r * g + k], t_zp[k], v);\n"
    "        if (v < lo) v = lo; if (v > hi) v = hi;\n"
    "        zc[tgid * nc + r] = v; yc[tgid * nc + r] = 0.0f;\n"
    "    }\n"
    "}\n"
    "// Fused DC-OPF p-step (32x32 simdgroup_float8x8 MMA over [span, g]):\n"
    "// pt = Q_inv * (sigma*zp - yp - c1_s) + M_At * (rho*zc - yc), then updates zp, yp.\n"
    "kernel void k_dcopf_p_step(device const float *q_inv [[buffer(0)]],\n"
    "                           device const float *m_at [[buffer(1)]],\n"
    "                           device const float *c1_s [[buffer(2)]],\n"
    "                           device const float *p_lo [[buffer(3)]],\n"
    "                           device const float *p_hi [[buffer(4)]],\n"
    "                           device const float *meta_f [[buffer(5)]],\n"
    "                           device float *zp [[buffer(6)]],\n"
    "                           device float *yp [[buffer(7)]],\n"
    "                           device const float *zc [[buffer(8)]],\n"
    "                           device const float *yc [[buffer(9)]],\n"
    "                           device float *pt [[buffer(10)]],\n"
    "                           device const uint *active [[buffer(11)]],\n"
    "                           device atomic_uint *err_buf [[buffer(12)]],\n"
    "                           device atomic_uint *st [[buffer(13)]],\n"
    "                           constant DcopfP &p [[buffer(14)]],\n"
    "                           uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                           uint tid [[thread_index_in_threadgroup]],\n"
    "                           uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    uint span = p.s_hi - p.s_lo, g = p.n_gens, nc = p.n_branches + 1u;\n"
    "    uint r0 = tgid.y * 32u, c0 = tgid.x * 32u;\n"
    "    if (r0 >= span || c0 >= g) return;\n"
    "    float rho = meta_f[3], sigma = meta_f[4], alpha = meta_f[5], oma = 1.0f - alpha;\n"
    "    threadgroup float As[32][36], Bs[32][36], Cs[32][36];\n"
    "    uint sg_r = (sg >> 1u) * 16u, sg_c = (sg & 1u) * 16u;\n"
    "    simdgroup_float8x8 acc00 = simdgroup_float8x8(0.0f);\n"
    "    simdgroup_float8x8 acc01 = simdgroup_float8x8(0.0f);\n"
    "    simdgroup_float8x8 acc10 = simdgroup_float8x8(0.0f);\n"
    "    simdgroup_float8x8 acc11 = simdgroup_float8x8(0.0f);\n"
    "    for (uint k0 = 0u; k0 < g; k0 += 32u) {\n"
    "        for (uint e = tid; e < 1024u; e += 128u) {\n"
    "            uint lr = e >> 5u, lc = e & 31u;\n"
    "            uint gr = r0 + lr, gk = k0 + lc;\n"
    "            As[lr][lc] = (gr < span && gk < g)\n"
    "                ? (sigma * zp[gr * g + gk] - yp[gr * g + gk] - c1_s[gk]) : 0.0f;\n"
    "            uint gc = c0 + lc, gkb = k0 + lr;\n"
    "            Bs[lr][lc] = (gc < g && gkb < g) ? q_inv[gc * g + gkb] : 0.0f;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
    "            simdgroup_float8x8 a0, a1, b0, b1;\n"
    "            simdgroup_load(a0, &As[sg_r][kk], 36u); simdgroup_load(a1, &As[sg_r + 8u][kk], 36u);\n"
    "            simdgroup_load(b0, &Bs[kk][sg_c], 36u); simdgroup_load(b1, &Bs[kk][sg_c + 8u], 36u);\n"
    "            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);\n"
    "            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);\n"
    "            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);\n"
    "            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint k0 = 0u; k0 < nc; k0 += 32u) {\n"
    "        for (uint e = tid; e < 1024u; e += 128u) {\n"
    "            uint lr = e >> 5u, lc = e & 31u;\n"
    "            uint gr = r0 + lr, gk = k0 + lc;\n"
    "            As[lr][lc] = (gr < span && gk < nc)\n"
    "                ? (rho * zc[gr * nc + gk] - yc[gr * nc + gk]) : 0.0f;\n"
    "            uint gc = c0 + lc, gkb = k0 + lr;\n"
    "            Bs[lr][lc] = (gc < g && gkb < nc) ? m_at[gc * nc + gkb] : 0.0f;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
    "            simdgroup_float8x8 a0, a1, b0, b1;\n"
    "            simdgroup_load(a0, &As[sg_r][kk], 36u); simdgroup_load(a1, &As[sg_r + 8u][kk], 36u);\n"
    "            simdgroup_load(b0, &Bs[kk][sg_c], 36u); simdgroup_load(b1, &Bs[kk][sg_c + 8u], 36u);\n"
    "            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);\n"
    "            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);\n"
    "            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);\n"
    "            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    simdgroup_store(acc00, &Cs[sg_r][sg_c], 36u);\n"
    "    simdgroup_store(acc01, &Cs[sg_r][sg_c + 8u], 36u);\n"
    "    simdgroup_store(acc10, &Cs[sg_r + 8u][sg_c], 36u);\n"
    "    simdgroup_store(acc11, &Cs[sg_r + 8u][sg_c + 8u], 36u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint e = tid; e < 1024u; e += 128u) {\n"
    "        uint lr = e >> 5u, lc = e & 31u;\n"
    "        uint gr = r0 + lr, gc = c0 + lc;\n"
    "        if (gr < span && gc < g && active[gr] != 0u) {\n"
    "            uint idx = gr * g + gc;\n"
    "            float ptv = Cs[lr][lc];\n"
    "            pt[idx] = ptv;\n"
    "            float zold = zp[idx];\n"
    "            float ph = fma(alpha, ptv, oma * zold);\n"
    "            float zn = ph + yp[idx] / sigma;\n"
    "            if (!isfinite(zn)) { st_or(st, PWR_ST_NONFIN); continue; }\n"
    "            float lo = p_lo[idx], hi = p_hi[idx];\n"
    "            if (zn < lo) zn = lo; if (zn > hi) zn = hi;\n"
    "            yp[idx] = fma(sigma, ph - zn, yp[idx]);\n"
    "            zp[idx] = zn;\n"
    "            if (p.check_conv != 0u) {\n"
    "                float er = fmax(fabs(ptv - zn), sigma * fabs(zn - zold));\n"
    "                atomic_max_pos_f32(err_buf + gr, er);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// Fused DC-OPF v-step (32x32 simdgroup_float8x8 MMA over [span, nc]):\n"
    "// vt = pt * A_con^T, then updates zc, yc.\n"
    "kernel void k_dcopf_v_step(device const float *pt [[buffer(0)]],\n"
    "                           device const float *a_con [[buffer(1)]],\n"
    "                           device const float *l_con [[buffer(2)]],\n"
    "                           device const float *u_con [[buffer(3)]],\n"
    "                           device const float *meta_f [[buffer(4)]],\n"
    "                           device float *zc [[buffer(5)]],\n"
    "                           device float *yc [[buffer(6)]],\n"
    "                           device const uint *active [[buffer(7)]],\n"
    "                           device atomic_uint *err_buf [[buffer(8)]],\n"
    "                           device atomic_uint *st [[buffer(9)]],\n"
    "                           constant DcopfP &p [[buffer(10)]],\n"
    "                           uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                           uint tid [[thread_index_in_threadgroup]],\n"
    "                           uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    uint span = p.s_hi - p.s_lo, g = p.n_gens, nc = p.n_branches + 1u;\n"
    "    uint r0 = tgid.y * 32u, c0 = tgid.x * 32u;\n"
    "    if (r0 >= span || c0 >= nc) return;\n"
    "    float rho = meta_f[3], alpha = meta_f[5], oma = 1.0f - alpha;\n"
    "    threadgroup float As[32][36], Bs[32][36], Cs[32][36];\n"
    "    uint sg_r = (sg >> 1u) * 16u, sg_c = (sg & 1u) * 16u;\n"
    "    simdgroup_float8x8 acc00 = simdgroup_float8x8(0.0f);\n"
    "    simdgroup_float8x8 acc01 = simdgroup_float8x8(0.0f);\n"
    "    simdgroup_float8x8 acc10 = simdgroup_float8x8(0.0f);\n"
    "    simdgroup_float8x8 acc11 = simdgroup_float8x8(0.0f);\n"
    "    for (uint k0 = 0u; k0 < g; k0 += 32u) {\n"
    "        for (uint e = tid; e < 1024u; e += 128u) {\n"
    "            uint lr = e >> 5u, lc = e & 31u;\n"
    "            uint gr = r0 + lr, gk = k0 + lc;\n"
    "            As[lr][lc] = (gr < span && gk < g) ? pt[gr * g + gk] : 0.0f;\n"
    "            uint gc = c0 + lc, gkb = k0 + lr;\n"
    "            Bs[lr][lc] = (gc < nc && gkb < g) ? a_con[gc * g + gkb] : 0.0f;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
    "            simdgroup_float8x8 a0, a1, b0, b1;\n"
    "            simdgroup_load(a0, &As[sg_r][kk], 36u); simdgroup_load(a1, &As[sg_r + 8u][kk], 36u);\n"
    "            simdgroup_load(b0, &Bs[kk][sg_c], 36u); simdgroup_load(b1, &Bs[kk][sg_c + 8u], 36u);\n"
    "            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);\n"
    "            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);\n"
    "            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);\n"
    "            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    simdgroup_store(acc00, &Cs[sg_r][sg_c], 36u);\n"
    "    simdgroup_store(acc01, &Cs[sg_r][sg_c + 8u], 36u);\n"
    "    simdgroup_store(acc10, &Cs[sg_r + 8u][sg_c], 36u);\n"
    "    simdgroup_store(acc11, &Cs[sg_r + 8u][sg_c + 8u], 36u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint e = tid; e < 1024u; e += 128u) {\n"
    "        uint lr = e >> 5u, lc = e & 31u;\n"
    "        uint gr = r0 + lr, gc = c0 + lc;\n"
    "        if (gr < span && gc < nc && active[gr] != 0u) {\n"
    "            uint idx = gr * nc + gc;\n"
    "            float vtv = Cs[lr][lc];\n"
    "            float zold = zc[idx];\n"
    "            float vh = fma(alpha, vtv, oma * zold);\n"
    "            float zn = vh + yc[idx] / rho;\n"
    "            if (!isfinite(zn)) { st_or(st, PWR_ST_NONFIN); continue; }\n"
    "            float lo = l_con[idx], hi = u_con[idx];\n"
    "            if (zn < lo) zn = lo; if (zn > hi) zn = hi;\n"
    "            yc[idx] = fma(rho, vh - zn, yc[idx]);\n"
    "            zc[idx] = zn;\n"
    "            if (p.check_conv != 0u) {\n"
    "                float er = fmax(fabs(vtv - zn), rho * fabs(zn - zold));\n"
    "                atomic_max_pos_f32(err_buf + gr, er);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void k_dcopf_check(device uint *active [[buffer(0)]],\n"
    "                          device uint *err_buf [[buffer(1)]],\n"
    "                          device atomic_uint *act_cnt [[buffer(2)]],\n"
    "                          constant DcopfP &p [[buffer(3)]],\n"
    "                          uint gid [[thread_position_in_grid]]) {\n"
    "    uint span = p.s_hi - p.s_lo;\n"
    "    if (gid >= span) return;\n"
    "    if (active[gid] != 0u) {\n"
    "        float er = as_type<float>(err_buf[gid]);\n"
    "        err_buf[gid] = 0u;\n"
    "        if (er <= p.tol * 0.05f) active[gid] = 0u;\n"
    "        else atomic_fetch_add_explicit(act_cnt, 1u, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "// 1 TG per scenario: computes exact pg, theta, flow, lmp, congested, obj, KKT.\n"
    "kernel void k_dcopf_post(device const uint *bf [[buffer(0)]],\n"
    "                         device const uint *bt [[buffer(1)]],\n"
    "                         device const float *bb [[buffer(2)]],\n"
    "                         device const float *fm [[buffer(3)]],\n"
    "                         device const float *xb [[buffer(4)]],\n"
    "                         device const uint *gbus [[buffer(5)]],\n"
    "                         device const float *c2 [[buffer(6)]],\n"
    "                         device const float *c1 [[buffer(7)]],\n"
    "                         device const float *pmin [[buffer(8)]],\n"
    "                         device const float *pmax [[buffer(9)]],\n"
    "                         device const float *pld [[buffer(10)]],\n"
    "                         device const float *meta_f [[buffer(11)]],\n"
    "                         device const float *zp [[buffer(12)]],\n"
    "                         device const float *yp [[buffer(13)]],\n"
    "                         device const float *yc [[buffer(14)]],\n"
    "                         device float *pg_out [[buffer(15)]],\n"
    "                         device float *th_out [[buffer(16)]],\n"
    "                         device float *fl_out [[buffer(17)]],\n"
    "                         device float *lmp_out [[buffer(18)]],\n"
    "                         device uint *cong_out [[buffer(19)]],\n"
    "                         device float *obj_out [[buffer(20)]],\n"
    "                         device float *pres_out [[buffer(21)]],\n"
    "                         device float *dres_out [[buffer(22)]],\n"
    "                         device uint *conv_out [[buffer(23)]],\n"
    "                         device atomic_uint *st [[buffer(24)]],\n"
    "                         constant DcopfP &p [[buffer(25)]],\n"
    "                         uint tgid [[threadgroup_position_in_grid]],\n"
    "                         uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint s = p.s_lo + tgid;\n"
    "    if (s >= p.s_hi) return;\n"
    "    uint n = p.n_buses, m = p.n_branches, g = p.n_gens, nc = m + 1u;\n"
    "    float ps = meta_f[0], cs = meta_f[1], w_eq = meta_f[2];\n"
    "    threadgroup float t_pnet[512], t_th[512], t_qc[512], t_lmp[512];\n"
    "    threadgroup float s_vals[4];\n"
    "    for (uint i = tid; i < n; i += PWR_TG) {\n"
    "        t_pnet[i] = -pld[s * n + i];\n"
    "        t_qc[i] = 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float2 sum_pg = float2(0.0f, 0.0f), sum_pd = float2(0.0f, 0.0f), obj_df = float2(0.0f, 0.0f);\n"
    "        for (uint i = 0u; i < n; i++) sum_pd = df_add_f(sum_pd, pld[s * n + i]);\n"
    "        float pr = 0.0f;\n"
    "        bool pr_nf = false;\n"
    "        for (uint k = 0u; k < g; k++) {\n"
    "            float pgk = zp[tgid * g + k] * ps;\n"
    "            pg_out[s * g + k] = pgk;\n"
    "            t_pnet[gbus[k]] += pgk;\n"
    "            sum_pg = df_add_f(sum_pg, pgk);\n"
    "            obj_df = df_add_f(obj_df, 0.5f * c2[k] * pgk * pgk + c1[k] * pgk);\n"
    "            float vl = (pmin[s * g + k] - pgk) / ps;\n"
    "            float vh = (pgk - pmax[s * g + k]) / ps;\n"
    "            if (!isfinite(pgk) || !isfinite(vl) || !isfinite(vh)) pr_nf = true;\n"
    "            else pr = fmax(pr, fmax(vl, vh));\n"
    "        }\n"
    "        float bal = fabs((sum_pg.x - sum_pd.x) + (sum_pg.y - sum_pd.y)) / ps;\n"
    "        if (pr_nf || !isfinite(bal)) pr = NAN;\n"
    "        else pr = fmax(pr, bal);\n"
    "        s_vals[0] = pr;\n"
    "        s_vals[1] = obj_df.x + obj_df.y;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint i = tid; i < n; i += PWR_TG) {\n"
    "        float acc = 0.0f;\n"
    "        device const float *xr = xb + (ulong)i * n;\n"
    "        for (uint j = 0u; j < n; j++) acc = fma(xr[j], t_pnet[j], acc);\n"
    "        float tv = (i == p.slack_bus) ? 0.0f : acc;\n"
    "        t_th[i] = tv;\n"
    "        th_out[s * n + i] = tv;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float pr = s_vals[0];\n"
    "        bool pr_nf = !isfinite(pr);\n"
    "        float tol_c = fmax(p.tol * 2.0f, 1e-4f);\n"
    "        for (uint l = 0u; l < m; l++) {\n"
    "            uint fl = bf[l], tl = bt[l];\n"
    "            float flow = bb[l] * (t_th[fl] - t_th[tl]);\n"
    "            fl_out[s * m + l] = flow;\n"
    "            float fd = (fabs(flow) - fm[l]) / ps;\n"
    "            if (!isfinite(flow) || !isfinite(fd)) pr_nf = true;\n"
    "            else pr = fmax(pr, fd);\n"
    "            float en = yc[tgid * nc + l + 1u];\n"
    "            uint cf = 0u;\n"
    "            if (en > tol_c) cf = 1u;\n"
    "            else if (en < -tol_c) cf = 2u;\n"
    "            cong_out[s * m + l] = cf;\n"
    "            float be = bb[l] * (en * cs);\n"
    "            t_qc[fl] += be; t_qc[tl] -= be;\n"
    "        }\n"
    "        s_vals[0] = pr_nf ? NAN : pr;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float lam_sys = (-w_eq * yc[tgid * nc + 0u]) * cs;\n"
    "    for (uint i = tid; i < n; i += PWR_TG) {\n"
    "        float acc = 0.0f;\n"
    "        device const float *xr = xb + (ulong)i * n;\n"
    "        for (uint j = 0u; j < n; j++) acc = fma(xr[j], t_qc[j], acc);\n"
    "        float lv = lam_sys - acc;\n"
    "        t_lmp[i] = lv;\n"
    "        lmp_out[s * n + i] = lv;\n"
    "        if (!isfinite(lv) || !isfinite(t_th[i])) st_or(st, PWR_ST_NONFIN);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float dr = 0.0f;\n"
    "        bool dr_nf = false;\n"
    "        for (uint k = 0u; k < g; k++) {\n"
    "            float pgk = pg_out[s * g + k];\n"
    "            float ypk = yp[tgid * g + k] * cs;\n"
    "            float mhi = ypk > 0.0f ? ypk : 0.0f;\n"
    "            float mlo = ypk < 0.0f ? -ypk : 0.0f;\n"
    "            float stat = fabs(c2[k] * pgk + c1[k] - t_lmp[gbus[k]] - mlo + mhi) / cs;\n"
    "            float cl = fmin(mlo / cs, fabs(pgk - pmin[s * g + k]) / ps);\n"
    "            float ch = fmin(mhi / cs, fabs(pmax[s * g + k] - pgk) / ps);\n"
    "            if (!isfinite(pgk) || !isfinite(ypk) || !isfinite(stat) || !isfinite(cl) || !isfinite(ch)) {\n"
    "                dr_nf = true;\n"
    "            } else {\n"
    "                dr = fmax(dr, fmax(stat, fmax(cl, ch)));\n"
    "            }\n"
    "        }\n"
    "        float pr = s_vals[0], ov = s_vals[1];\n"
    "        if (dr_nf || !isfinite(ov) || !isfinite(pr) || !isfinite(dr)) {\n"
    "            st_or(st, PWR_ST_NONFIN);\n"
    "            obj_out[s] = NAN; pres_out[s] = NAN; dres_out[s] = NAN; conv_out[s] = 0u;\n"
    "        } else {\n"
    "            obj_out[s] = ov; pres_out[s] = pr; dres_out[s] = dr;\n"
    "            conv_out[s] = (pr <= p.tol && dr <= p.tol) ? 1u : 0u;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------- Pillar 5: Multi-Machine Transient Stability ----------------\n"
    "kernel void k_val_swing(device const float *m_in [[buffer(0)]],\n"
    "                        device const float *d_in [[buffer(1)]],\n"
    "                        device const float *e_mag [[buffer(2)]],\n"
    "                        device const uint *gfl [[buffer(3)]],\n"
    "                        device const float *yg [[buffer(4)]],\n"
    "                        device const float *yb [[buffer(5)]],\n"
    "                        device const float *pm [[buffer(6)]],\n"
    "                        device const float *d0 [[buffer(7)]],\n"
    "                        device const float *w0 [[buffer(8)]],\n"
    "                        device const float *tf [[buffer(9)]],\n"
    "                        device const float *tc [[buffer(10)]],\n"
    "                        device const uint *preb [[buffer(11)]],\n"
    "                        device const uint *fltb [[buffer(12)]],\n"
    "                        device const uint *pstb [[buffer(13)]],\n"
    "                        device atomic_uint *st [[buffer(14)]],\n"
    "                        constant SwingP &p [[buffer(15)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint grid_sz [[threads_per_grid]]) {\n"
    "    uint g = p.n_gens, b = p.n_scenarios;\n"
    "    for (uint i = gid; i < g; i += grid_sz) {\n"
    "        uint fl = (p.mask & 1u) != 0u ? gfl[i] : 0u;\n"
    "        if ((fl & ~PWR_GEN_INF) != 0u) st_or(st, PWR_ST_RANGE);\n"
    "        float mv = m_in[i], dv = d_in[i], ev = e_mag[i];\n"
    "        if (!isfinite(mv) || !isfinite(dv) || !isfinite(ev)) st_or(st, PWR_ST_NONFIN);\n"
    "        else {\n"
    "            bool is_inf = (fl & PWR_GEN_INF) != 0u;\n"
    "            if ((!is_inf && mv <= 0.0f) || (is_inf && mv < 0.0f) || dv < 0.0f || ev <= 0.0f) {\n"
    "                st_or(st, PWR_ST_RANGE);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (uint i = gid; i < b; i += grid_sz) {\n"
    "        float f = tf[i], c = tc[i];\n"
    "        if (!isfinite(f) || !isfinite(c)) st_or(st, PWR_ST_NONFIN);\n"
    "        else if (f < 0.0f || c < f) st_or(st, PWR_ST_RANGE);\n"
    "        if (preb[i] >= p.n_y_banks || fltb[i] >= p.n_y_banks || pstb[i] >= p.n_y_banks) {\n"
    "            st_or(st, PWR_ST_RANGE);\n"
    "        }\n"
    "    }\n"
    "    ulong ytot = (ulong)p.n_y_banks * (ulong)g * (ulong)g;\n"
    "    for (ulong i = (ulong)gid; i < ytot; i += (ulong)grid_sz) {\n"
    "        if (!isfinite(yg[i]) || !isfinite(yb[i])) st_or(st, PWR_ST_NONFIN);\n"
    "    }\n"
    "    ulong bg = (ulong)b * (ulong)g;\n"
    "    for (ulong i = (ulong)gid; i < bg; i += (ulong)grid_sz) {\n"
    "        if (!isfinite(pm[i]) || !isfinite(d0[i]) || !isfinite(w0[i])) st_or(st, PWR_ST_NONFIN);\n"
    "    }\n"
    "}\n"
    "// Transposes Y_g and Y_b banks [n_y_banks, G, G] -> [n_y_banks, G, G] transposed\n"
    "// so every RK4/Verlet stage achieves 100% contiguous coalesced 128B cache-line reads!\n"
    "kernel void k_swing_transpose(device const float *yg [[buffer(0)]],\n"
    "                              device const float *yb [[buffer(1)]],\n"
    "                              device float *yg_t [[buffer(2)]],\n"
    "                              device float *yb_t [[buffer(3)]],\n"
    "                              device const uint *st [[buffer(4)]],\n"
    "                              constant SwingP &p [[buffer(5)]],\n"
    "                              uint gid [[thread_position_in_grid]]) {\n"
    "    if (st[0] != 0u) return;\n"
    "    uint g = p.n_gens;\n"
    "    uint gg = g * g;\n"
    "    uint tot = p.n_y_banks * gg;\n"
    "    if (gid >= tot) return;\n"
    "    uint bk = gid / gg;\n"
    "    uint rem = gid - bk * gg;\n"
    "    uint i = rem / g, j = rem - i * g;\n"
    "    ulong dst = (ulong)bk * gg + (ulong)j * g + i;\n"
    "    yg_t[dst] = yg[gid];\n"
    "    yb_t[dst] = yb[gid];\n"
    "}\n"
    "// Barrier-free lockstep simdgroup-32 swing integrator for G <= 32:\n"
    "// 4 scenarios per 128-thread TG (1 simdgroup/scenario), ZERO TG barriers in the entire loop!\n"
    "kernel void k_swing_sg32(device const float *m_in [[buffer(0)]],\n"
    "                         device const float *d_in [[buffer(1)]],\n"
    "                         device const float *e_mag [[buffer(2)]],\n"
    "                         device const uint *gfl [[buffer(3)]],\n"
    "                         device const float *yg_t [[buffer(4)]],\n"
    "                         device const float *yb_t [[buffer(5)]],\n"
    "                         device const float *pm_all [[buffer(6)]],\n"
    "                         device const float *d0_all [[buffer(7)]],\n"
    "                         device const float *w0_all [[buffer(8)]],\n"
    "                         device const float *tf_all [[buffer(9)]],\n"
    "                         device const float *tc_all [[buffer(10)]],\n"
    "                         device const uint *preb [[buffer(11)]],\n"
    "                         device const uint *fltb [[buffer(12)]],\n"
    "                         device const uint *pstb [[buffer(13)]],\n"
    "                         device float *del_out [[buffer(14)]],\n"
    "                         device float *omg_out [[buffer(15)]],\n"
    "                         device float *traj_out [[buffer(16)]],\n"
    "                         device float *msp_out [[buffer(17)]],\n"
    "                         device float *cct_out [[buffer(18)]],\n"
    "                         device float *eng_out [[buffer(19)]],\n"
    "                         device uint *stb_out [[buffer(20)]],\n"
    "                         device atomic_uint *st [[buffer(21)]],\n"
    "                         constant SwingP &p [[buffer(22)]],\n"
    "                         uint tgid [[threadgroup_position_in_grid]],\n"
    "                         uint s_id [[thread_index_in_simdgroup]],\n"
    "                         uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint s = p.s_lo + tgid * 4u + sg;\n"
    "    if (s >= p.s_hi) return;\n"
    "    uint g = p.n_gens;\n"
    "    uint base = s * g;\n"
    "    ulong gg = (ulong)g * g;\n"
    "    bool live = (s_id < g);\n"
    "    bool is_inf = live && ((p.mask & 1u) != 0u) && ((gfl[s_id] & PWR_GEN_INF) != 0u);\n"
    "    float mi = live ? m_in[s_id] : 1.0f;\n"
    "    float di = live ? d_in[s_id] : 0.0f;\n"
    "    float ei = live ? e_mag[s_id] : 0.0f;\n"
    "    float pmi = live ? pm_all[base + s_id] : 0.0f;\n"
    "    float del = live ? d0_all[base + s_id] : 0.0f;\n"
    "    float omg = (live && !is_inf) ? w0_all[base + s_id] : 0.0f;\n"
    "    int inf_idx = (int)simd_min(is_inf ? s_id : 64u);\n"
    "    if (inf_idx >= (int)g) inf_idx = -1;\n"
    "    float mmax = simd_max((live && !is_inf) ? mi : 0.0f);\n"
    "    if (mmax <= 0.0f) mmax = 1.0f;\n"
    "    float w = (live && !is_inf) ? (mi / mmax) : 0.0f;\n"
    "    float w_den = simd_sum(w);\n"
    "    float tf = tf_all[s], tc = tc_all[s];\n"
    "    uint bk_pre = preb[s], bk_flt = fltb[s], bk_pst = pstb[s];\n"
    "    float dcoi0 = (inf_idx >= 0) ? simd_shuffle(del, (ushort)inf_idx)\n"
    "                                 : ((w_den > 0.0f) ? (simd_sum(w * del) / w_den) : 0.0f);\n"
    "    float max_sp = simd_max((live && !is_inf) ? fabs(del - dcoi0) : 0.0f);\n"
    "    bool nonfin = false;\n"
    "    uint last_bk = bk_pre;\n"
    "    for (uint step = 0u; step < p.n_steps; step++) {\n"
    "        float t0 = float(step) * p.dt, t1 = float(step + 1u) * p.dt;\n"
    "        float ts[4]; uint nt = 0u;\n"
    "        ts[nt++] = t0;\n"
    "        if (tf > t0 && tf < t1) ts[nt++] = tf;\n"
    "        if (tc > t0 && tc < t1 && tc > ts[nt - 1u]) ts[nt++] = tc;\n"
    "        ts[nt++] = t1;\n"
    "        for (uint seg = 0u; seg + 1u < nt; seg++) {\n"
    "            float sa_t = ts[seg], sb_t = ts[seg + 1u];\n"
    "            float h = sb_t - sa_t;\n"
    "            if (h <= 0.0f) continue;\n"
    "            uint bk = (sb_t <= tf) ? bk_pre : ((sa_t >= tc || tf == tc) ? bk_pst : bk_flt);\n"
    "            last_bk = bk;\n"
    "            device const float *yg = yg_t + (ulong)bk * gg + (live ? s_id : 0u);\n"
    "            device const float *yb = yb_t + (ulong)bk * gg + (live ? s_id : 0u);\n"
    "            if (p.integ == 0u) {\n"
    "                float hh = 0.5f * h, h6 = h / 6.0f;\n"
    "                float ca, sa;\n"
    "                // Stage 1\n"
    "                sa = sincos(del, ca);\n"
    "                float ec0 = live ? (ei * ca) : 0.0f, es0 = live ? (ei * sa) : 0.0f;\n"
    "                float ir = 0.0f, ii = 0.0f;\n"
    "                uint j = 0u;\n"
    "                for (; j + 4u <= g; j += 4u) {\n"
    "                    float c0 = simd_shuffle(ec0, (ushort)(j+0u)), s0 = simd_shuffle(es0, (ushort)(j+0u));\n"
    "                    float c1 = simd_shuffle(ec0, (ushort)(j+1u)), s1 = simd_shuffle(es0, (ushort)(j+1u));\n"
    "                    float c2 = simd_shuffle(ec0, (ushort)(j+2u)), s2 = simd_shuffle(es0, (ushort)(j+2u));\n"
    "                    float c3 = simd_shuffle(ec0, (ushort)(j+3u)), s3 = simd_shuffle(es0, (ushort)(j+3u));\n"
    "                    float g0 = yg[(j+0u)*g], b0 = yb[(j+0u)*g];\n"
    "                    float g1 = yg[(j+1u)*g], b1 = yb[(j+1u)*g];\n"
    "                    float g2 = yg[(j+2u)*g], b2 = yb[(j+2u)*g];\n"
    "                    float g3 = yg[(j+3u)*g], b3 = yb[(j+3u)*g];\n"
    "                    ir = fma(g0, c0, fma(-b0, s0, ir)); ii = fma(g0, s0, fma(b0, c0, ii));\n"
    "                    ir = fma(g1, c1, fma(-b1, s1, ir)); ii = fma(g1, s1, fma(b1, c1, ii));\n"
    "                    ir = fma(g2, c2, fma(-b2, s2, ir)); ii = fma(g2, s2, fma(b2, c2, ii));\n"
    "                    ir = fma(g3, c3, fma(-b3, s3, ir)); ii = fma(g3, s3, fma(b3, c3, ii));\n"
    "                }\n"
    "                for (; j < g; j++) {\n"
    "                    float cj = simd_shuffle(ec0, (ushort)j), sj = simd_shuffle(es0, (ushort)j);\n"
    "                    float gv = yg[j * g], bv = yb[j * g];\n"
    "                    ir = fma(gv, cj, fma(-bv, sj, ir)); ii = fma(gv, sj, fma(bv, cj, ii));\n"
    "                }\n"
    "                float pe = fma(ec0, ir, es0 * ii);\n"
    "                float k1d = is_inf ? 0.0f : omg;\n"
    "                float k1w = is_inf ? 0.0f : ((pmi - pe - di * omg) / mi);\n"
    "                float td = fma(hh, k1d, del), tw = fma(hh, k1w, omg);\n"
    "                // Stage 2\n"
    "                sa = sincos(td, ca);\n"
    "                ec0 = live ? (ei * ca) : 0.0f; es0 = live ? (ei * sa) : 0.0f;\n"
    "                ir = 0.0f; ii = 0.0f; j = 0u;\n"
    "                for (; j + 4u <= g; j += 4u) {\n"
    "                    float c0 = simd_shuffle(ec0, (ushort)(j+0u)), s0 = simd_shuffle(es0, (ushort)(j+0u));\n"
    "                    float c1 = simd_shuffle(ec0, (ushort)(j+1u)), s1 = simd_shuffle(es0, (ushort)(j+1u));\n"
    "                    float c2 = simd_shuffle(ec0, (ushort)(j+2u)), s2 = simd_shuffle(es0, (ushort)(j+2u));\n"
    "                    float c3 = simd_shuffle(ec0, (ushort)(j+3u)), s3 = simd_shuffle(es0, (ushort)(j+3u));\n"
    "                    float g0 = yg[(j+0u)*g], b0 = yb[(j+0u)*g];\n"
    "                    float g1 = yg[(j+1u)*g], b1 = yb[(j+1u)*g];\n"
    "                    float g2 = yg[(j+2u)*g], b2 = yb[(j+2u)*g];\n"
    "                    float g3 = yg[(j+3u)*g], b3 = yb[(j+3u)*g];\n"
    "                    ir = fma(g0, c0, fma(-b0, s0, ir)); ii = fma(g0, s0, fma(b0, c0, ii));\n"
    "                    ir = fma(g1, c1, fma(-b1, s1, ir)); ii = fma(g1, s1, fma(b1, c1, ii));\n"
    "                    ir = fma(g2, c2, fma(-b2, s2, ir)); ii = fma(g2, s2, fma(b2, c2, ii));\n"
    "                    ir = fma(g3, c3, fma(-b3, s3, ir)); ii = fma(g3, s3, fma(b3, c3, ii));\n"
    "                }\n"
    "                for (; j < g; j++) {\n"
    "                    float cj = simd_shuffle(ec0, (ushort)j), sj = simd_shuffle(es0, (ushort)j);\n"
    "                    float gv = yg[j * g], bv = yb[j * g];\n"
    "                    ir = fma(gv, cj, fma(-bv, sj, ir)); ii = fma(gv, sj, fma(bv, cj, ii));\n"
    "                }\n"
    "                pe = fma(ec0, ir, es0 * ii);\n"
    "                float k2d = is_inf ? 0.0f : tw;\n"
    "                float k2w = is_inf ? 0.0f : ((pmi - pe - di * tw) / mi);\n"
    "                td = fma(hh, k2d, del); tw = fma(hh, k2w, omg);\n"
    "                // Stage 3\n"
    "                sa = sincos(td, ca);\n"
    "                ec0 = live ? (ei * ca) : 0.0f; es0 = live ? (ei * sa) : 0.0f;\n"
    "                ir = 0.0f; ii = 0.0f; j = 0u;\n"
    "                for (; j + 4u <= g; j += 4u) {\n"
    "                    float c0 = simd_shuffle(ec0, (ushort)(j+0u)), s0 = simd_shuffle(es0, (ushort)(j+0u));\n"
    "                    float c1 = simd_shuffle(ec0, (ushort)(j+1u)), s1 = simd_shuffle(es0, (ushort)(j+1u));\n"
    "                    float c2 = simd_shuffle(ec0, (ushort)(j+2u)), s2 = simd_shuffle(es0, (ushort)(j+2u));\n"
    "                    float c3 = simd_shuffle(ec0, (ushort)(j+3u)), s3 = simd_shuffle(es0, (ushort)(j+3u));\n"
    "                    float g0 = yg[(j+0u)*g], b0 = yb[(j+0u)*g];\n"
    "                    float g1 = yg[(j+1u)*g], b1 = yb[(j+1u)*g];\n"
    "                    float g2 = yg[(j+2u)*g], b2 = yb[(j+2u)*g];\n"
    "                    float g3 = yg[(j+3u)*g], b3 = yb[(j+3u)*g];\n"
    "                    ir = fma(g0, c0, fma(-b0, s0, ir)); ii = fma(g0, s0, fma(b0, c0, ii));\n"
    "                    ir = fma(g1, c1, fma(-b1, s1, ir)); ii = fma(g1, s1, fma(b1, c1, ii));\n"
    "                    ir = fma(g2, c2, fma(-b2, s2, ir)); ii = fma(g2, s2, fma(b2, c2, ii));\n"
    "                    ir = fma(g3, c3, fma(-b3, s3, ir)); ii = fma(g3, s3, fma(b3, c3, ii));\n"
    "                }\n"
    "                for (; j < g; j++) {\n"
    "                    float cj = simd_shuffle(ec0, (ushort)j), sj = simd_shuffle(es0, (ushort)j);\n"
    "                    float gv = yg[j * g], bv = yb[j * g];\n"
    "                    ir = fma(gv, cj, fma(-bv, sj, ir)); ii = fma(gv, sj, fma(bv, cj, ii));\n"
    "                }\n"
    "                pe = fma(ec0, ir, es0 * ii);\n"
    "                float k3d = is_inf ? 0.0f : tw;\n"
    "                float k3w = is_inf ? 0.0f : ((pmi - pe - di * tw) / mi);\n"
    "                td = fma(h, k3d, del); tw = fma(h, k3w, omg);\n"
    "                // Stage 4\n"
    "                sa = sincos(td, ca);\n"
    "                ec0 = live ? (ei * ca) : 0.0f; es0 = live ? (ei * sa) : 0.0f;\n"
    "                ir = 0.0f; ii = 0.0f; j = 0u;\n"
    "                for (; j + 4u <= g; j += 4u) {\n"
    "                    float c0 = simd_shuffle(ec0, (ushort)(j+0u)), s0 = simd_shuffle(es0, (ushort)(j+0u));\n"
    "                    float c1 = simd_shuffle(ec0, (ushort)(j+1u)), s1 = simd_shuffle(es0, (ushort)(j+1u));\n"
    "                    float c2 = simd_shuffle(ec0, (ushort)(j+2u)), s2 = simd_shuffle(es0, (ushort)(j+2u));\n"
    "                    float c3 = simd_shuffle(ec0, (ushort)(j+3u)), s3 = simd_shuffle(es0, (ushort)(j+3u));\n"
    "                    float g0 = yg[(j+0u)*g], b0 = yb[(j+0u)*g];\n"
    "                    float g1 = yg[(j+1u)*g], b1 = yb[(j+1u)*g];\n"
    "                    float g2 = yg[(j+2u)*g], b2 = yb[(j+2u)*g];\n"
    "                    float g3 = yg[(j+3u)*g], b3 = yb[(j+3u)*g];\n"
    "                    ir = fma(g0, c0, fma(-b0, s0, ir)); ii = fma(g0, s0, fma(b0, c0, ii));\n"
    "                    ir = fma(g1, c1, fma(-b1, s1, ir)); ii = fma(g1, s1, fma(b1, c1, ii));\n"
    "                    ir = fma(g2, c2, fma(-b2, s2, ir)); ii = fma(g2, s2, fma(b2, c2, ii));\n"
    "                    ir = fma(g3, c3, fma(-b3, s3, ir)); ii = fma(g3, s3, fma(b3, c3, ii));\n"
    "                }\n"
    "                for (; j < g; j++) {\n"
    "                    float cj = simd_shuffle(ec0, (ushort)j), sj = simd_shuffle(es0, (ushort)j);\n"
    "                    float gv = yg[j * g], bv = yb[j * g];\n"
    "                    ir = fma(gv, cj, fma(-bv, sj, ir)); ii = fma(gv, sj, fma(bv, cj, ii));\n"
    "                }\n"
    "                pe = fma(ec0, ir, es0 * ii);\n"
    "                if (live && !is_inf) {\n"
    "                    float k4d = tw;\n"
    "                    float k4w = (pmi - pe - di * tw) / mi;\n"
    "                    del = fma(h6, k1d + 2.0f * k2d + 2.0f * k3d + k4d, del);\n"
    "                    omg = fma(h6, k1w + 2.0f * k2w + 2.0f * k3w + k4w, omg);\n"
    "                }\n"
    "            } else {\n"
    "                float hh = 0.5f * h;\n"
    "                float ca, sa;\n"
    "                sa = sincos(del, ca);\n"
    "                float ec0 = live ? (ei * ca) : 0.0f, es0 = live ? (ei * sa) : 0.0f;\n"
    "                float ir = 0.0f, ii = 0.0f;\n"
    "                for (uint j = 0u; j < g; j++) {\n"
    "                    float cj = simd_shuffle(ec0, (ushort)j), sj = simd_shuffle(es0, (ushort)j);\n"
    "                    ir = fma(yg[j * g], cj, fma(-yb[j * g], sj, ir));\n"
    "                    ii = fma(yg[j * g], sj, fma(yb[j * g], cj, ii));\n"
    "                }\n"
    "                float pe = fma(ec0, ir, es0 * ii);\n"
    "                if (live && !is_inf) {\n"
    "                    float acc = (pmi - pe - di * omg) / mi;\n"
    "                    omg = fma(hh, acc, omg);\n"
    "                    del = fma(h, omg, del);\n"
    "                }\n"
    "                sa = sincos(del, ca);\n"
    "                ec0 = live ? (ei * ca) : 0.0f; es0 = live ? (ei * sa) : 0.0f;\n"
    "                ir = 0.0f; ii = 0.0f;\n"
    "                for (uint j = 0u; j < g; j++) {\n"
    "                    float cj = simd_shuffle(ec0, (ushort)j), sj = simd_shuffle(es0, (ushort)j);\n"
    "                    ir = fma(yg[j * g], cj, fma(-yb[j * g], sj, ir));\n"
    "                    ii = fma(yg[j * g], sj, fma(yb[j * g], cj, ii));\n"
    "                }\n"
    "                pe = fma(ec0, ir, es0 * ii);\n"
    "                if (live && !is_inf) {\n"
    "                    float cd = 1.0f + (hh * di) / mi;\n"
    "                    omg = (omg + (hh * (pmi - pe)) / mi) / cd;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (live && (!isfinite(del) || !isfinite(omg))) nonfin = true;\n"
    "        if (live && (p.mask & 2u) != 0u) traj_out[((ulong)s * p.n_steps + step) * g + s_id] = del;\n"
    "        float dcoi = (inf_idx >= 0) ? dcoi0 : ((w_den > 0.0f) ? (simd_sum(w * del) / w_den) : 0.0f);\n"
    "        float sp = (live && !is_inf) ? fabs(del - dcoi) : 0.0f;\n"
    "        max_sp = fmax(max_sp, sp);\n"
    "    }\n"
    "    max_sp = simd_max(max_sp);\n"
    "    if (live) { del_out[base + s_id] = del; omg_out[base + s_id] = omg; }\n"
    "    uint nf_any = simd_max(nonfin ? 1u : 0u);\n"
    "    float2 eng = float2(0.0f, 0.0f);\n"
    "    if (live && !is_inf) eng = df_add_f(eng, 0.5f * mi * omg * omg - pmi * del);\n"
    "    device const float *yb_f = yb_t + (ulong)last_bk * gg + (live ? s_id : 0u);\n"
    "    for (uint j = 0u; j < g; j++) {\n"
    "        float dj = simd_shuffle(del, (ushort)j);\n"
    "        float ej = simd_shuffle(ei, (ushort)j);\n"
    "        if (live && j > s_id) {\n"
    "            eng = df_add_f(eng, -(ei * ej * yb_f[j * g] * cos(del - dj)));\n"
    "        }\n"
    "    }\n"
    "    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
    "        eng = df_add(eng, float2(simd_shuffle_down(eng.x, off), simd_shuffle_down(eng.y, off)));\n"
    "    }\n"
    "    if (s_id == 0u) {\n"
    "        float ef = eng.x + eng.y;\n"
    "        if (nf_any != 0u || !isfinite(ef) || !isfinite(max_sp)) {\n"
    "            st_or(st, PWR_ST_NONFIN);\n"
    "            msp_out[s] = NAN; cct_out[s] = NAN; eng_out[s] = NAN; stb_out[s] = 0u;\n"
    "        } else {\n"
    "            msp_out[s] = max_sp; cct_out[s] = PWR_PI - max_sp;\n"
    "            eng_out[s] = ef; stb_out[s] = (max_sp < PWR_PI) ? 1u : 0u;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// Fast coalesced ping-pong swing integrator for 32 < G <= 256 (1 TG of 64/128/256 per scenario).\n"
    "kernel void k_swing_fast(device const float *m_in [[buffer(0)]],\n"
    "                         device const float *d_in [[buffer(1)]],\n"
    "                         device const float *e_mag [[buffer(2)]],\n"
    "                         device const uint *gfl [[buffer(3)]],\n"
    "                         device const float *yg_t [[buffer(4)]],\n"
    "                         device const float *yb_t [[buffer(5)]],\n"
    "                         device const float *pm_all [[buffer(6)]],\n"
    "                         device const float *d0_all [[buffer(7)]],\n"
    "                         device const float *w0_all [[buffer(8)]],\n"
    "                         device const float *tf_all [[buffer(9)]],\n"
    "                         device const float *tc_all [[buffer(10)]],\n"
    "                         device const uint *preb [[buffer(11)]],\n"
    "                         device const uint *fltb [[buffer(12)]],\n"
    "                         device const uint *pstb [[buffer(13)]],\n"
    "                         device float *del_out [[buffer(14)]],\n"
    "                         device float *omg_out [[buffer(15)]],\n"
    "                         device float *traj_out [[buffer(16)]],\n"
    "                         device float *msp_out [[buffer(17)]],\n"
    "                         device float *cct_out [[buffer(18)]],\n"
    "                         device float *eng_out [[buffer(19)]],\n"
    "                         device uint *stb_out [[buffer(20)]],\n"
    "                         device atomic_uint *st [[buffer(21)]],\n"
    "                         constant SwingP &p [[buffer(22)]],\n"
    "                         uint tgid [[threadgroup_position_in_grid]],\n"
    "                         uint tid [[thread_position_in_threadgroup]],\n"
    "                         uint tgsz [[threads_per_threadgroup]],\n"
    "                         uint s_id [[thread_index_in_simdgroup]],\n"
    "                         uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint s = p.s_lo + tgid;\n"
    "    if (s >= p.s_hi) return;\n"
    "    uint g = p.n_gens;\n"
    "    uint base = s * g;\n"
    "    ulong gg = (ulong)g * g;\n"
    "    threadgroup float s_ec0[256], s_es0[256], s_ec1[256], s_es1[256];\n"
    "    threadgroup float s_red[8], s_red2[8];\n"
    "    threadgroup float2 s_eng[8];\n"
    "    threadgroup int s_inf_idx;\n"
    "    threadgroup float s_mmax, s_wden, s_dinf;\n"
    "    bool live = (tid < g);\n"
    "    bool is_inf = live && ((p.mask & 1u) != 0u) && ((gfl[tid] & PWR_GEN_INF) != 0u);\n"
    "    float mi = live ? m_in[tid] : 1.0f;\n"
    "    float di = live ? d_in[tid] : 0.0f;\n"
    "    float ei = live ? e_mag[tid] : 0.0f;\n"
    "    float pmi = live ? pm_all[base + tid] : 0.0f;\n"
    "    float del = live ? d0_all[base + tid] : 0.0f;\n"
    "    float omg = (live && !is_inf) ? w0_all[base + tid] : 0.0f;\n"
    "    uint nsg = (tgsz + 31u) >> 5u;\n"
    "    if (tid == 0u) {\n"
    "        int inf_i = -1; float mm = 0.0f;\n"
    "        for (uint i = 0u; i < g; i++) {\n"
    "            bool fi = ((p.mask & 1u) != 0u) && ((gfl[i] & PWR_GEN_INF) != 0u);\n"
    "            if (fi) { if (inf_i < 0) inf_i = (int)i; }\n"
    "            else if (m_in[i] > mm) mm = m_in[i];\n"
    "        }\n"
    "        s_inf_idx = inf_i; s_mmax = (mm > 0.0f ? mm : 1.0f);\n"
    "        s_dinf = (inf_i >= 0) ? d0_all[base + (uint)inf_i] : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    int inf_idx = s_inf_idx; float mmax = s_mmax; float dinf = s_dinf;\n"
    "    float w = (live && !is_inf) ? (mi / mmax) : 0.0f;\n"
    "    float den_sg = simd_sum(w);\n"
    "    if (s_id == 0u) s_red[sg] = den_sg;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float td = 0.0f;\n"
    "        for (uint k = 0u; k < nsg; k++) td += s_red[k];\n"
    "        s_wden = td;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float w_den = s_wden;\n"
    "    float tf = tf_all[s], tc = tc_all[s];\n"
    "    uint bk_pre = preb[s], bk_flt = fltb[s], bk_pst = pstb[s];\n"
    "    float my_max_sp = 0.0f;\n"
    "    bool nonfin = false;\n"
    "    if (inf_idx >= 0) {\n"
    "        if (live && !is_inf) my_max_sp = fabs(del - dinf);\n"
    "    } else {\n"
    "        float num = simd_sum(w * del);\n"
    "        if (s_id == 0u) s_red[sg] = num;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float tn = 0.0f;\n"
    "        for (uint k = 0u; k < nsg; k++) tn += s_red[k];\n"
    "        float dcoi = (w_den > 0.0f) ? (tn / w_den) : 0.0f;\n"
    "        if (live && !is_inf) my_max_sp = fabs(del - dcoi);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    uint last_bk = bk_pre;\n"
    "    for (uint step = 0u; step < p.n_steps; step++) {\n"
    "        float t0 = float(step) * p.dt, t1 = float(step + 1u) * p.dt;\n"
    "        float ts[4]; uint nt = 0u;\n"
    "        ts[nt++] = t0;\n"
    "        if (tf > t0 && tf < t1) ts[nt++] = tf;\n"
    "        if (tc > t0 && tc < t1 && tc > ts[nt - 1u]) ts[nt++] = tc;\n"
    "        ts[nt++] = t1;\n"
    "        for (uint seg = 0u; seg + 1u < nt; seg++) {\n"
    "            float sa_t = ts[seg], sb_t = ts[seg + 1u];\n"
    "            float h = sb_t - sa_t;\n"
    "            if (h <= 0.0f) continue;\n"
    "            uint bk = (sb_t <= tf) ? bk_pre : ((sa_t >= tc || tf == tc) ? bk_pst : bk_flt);\n"
    "            last_bk = bk;\n"
    "            device const float *yg = yg_t + (ulong)bk * gg + (live ? tid : 0u);\n"
    "            device const float *yb = yb_t + (ulong)bk * gg + (live ? tid : 0u);\n"
    "            if (p.integ == 0u) {\n"
    "                float hh = 0.5f * h, h6 = h / 6.0f;\n"
    "                float ca, sa;\n"
    "                // Stage 1 -> ping-pong buf 0\n"
    "                sa = sincos(del, ca);\n"
    "                float ec = live ? (ei * ca) : 0.0f, es = live ? (ei * sa) : 0.0f;\n"
    "                if (live) { s_ec0[tid] = ec; s_es0[tid] = es; }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                float ir = 0.0f, ii = 0.0f;\n"
    "                if (live) {\n"
    "                    uint j = 0u;\n"
    "                    for (; j + 4u <= g; j += 4u) {\n"
    "                        float c0 = s_ec0[j+0u], s0 = s_es0[j+0u], c1 = s_ec0[j+1u], s1 = s_es0[j+1u];\n"
    "                        float c2 = s_ec0[j+2u], s2 = s_es0[j+2u], c3 = s_ec0[j+3u], s3 = s_es0[j+3u];\n"
    "                        float g0 = yg[(j+0u)*g], b0 = yb[(j+0u)*g], g1 = yg[(j+1u)*g], b1 = yb[(j+1u)*g];\n"
    "                        float g2 = yg[(j+2u)*g], b2 = yb[(j+2u)*g], g3 = yg[(j+3u)*g], b3 = yb[(j+3u)*g];\n"
    "                        ir = fma(g0, c0, fma(-b0, s0, ir)); ii = fma(g0, s0, fma(b0, c0, ii));\n"
    "                        ir = fma(g1, c1, fma(-b1, s1, ir)); ii = fma(g1, s1, fma(b1, c1, ii));\n"
    "                        ir = fma(g2, c2, fma(-b2, s2, ir)); ii = fma(g2, s2, fma(b2, c2, ii));\n"
    "                        ir = fma(g3, c3, fma(-b3, s3, ir)); ii = fma(g3, s3, fma(b3, c3, ii));\n"
    "                    }\n"
    "                    for (; j < g; j++) {\n"
    "                        float cj = s_ec0[j], sj = s_es0[j], gv = yg[j * g], bv = yb[j * g];\n"
    "                        ir = fma(gv, cj, fma(-bv, sj, ir)); ii = fma(gv, sj, fma(bv, cj, ii));\n"
    "                    }\n"
    "                }\n"
    "                float pe = fma(ec, ir, es * ii);\n"
    "                float k1d = is_inf ? 0.0f : omg;\n"
    "                float k1w = is_inf ? 0.0f : ((pmi - pe - di * omg) / mi);\n"
    "                float td = fma(hh, k1d, del), tw = fma(hh, k1w, omg);\n"
    "                // Stage 2 -> ping-pong buf 1\n"
    "                sa = sincos(td, ca);\n"
    "                ec = live ? (ei * ca) : 0.0f; es = live ? (ei * sa) : 0.0f;\n"
    "                if (live) { s_ec1[tid] = ec; s_es1[tid] = es; }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                ir = 0.0f; ii = 0.0f;\n"
    "                if (live) {\n"
    "                    uint j = 0u;\n"
    "                    for (; j + 4u <= g; j += 4u) {\n"
    "                        float c0 = s_ec1[j+0u], s0 = s_es1[j+0u], c1 = s_ec1[j+1u], s1 = s_es1[j+1u];\n"
    "                        float c2 = s_ec1[j+2u], s2 = s_es1[j+2u], c3 = s_ec1[j+3u], s3 = s_es1[j+3u];\n"
    "                        float g0 = yg[(j+0u)*g], b0 = yb[(j+0u)*g], g1 = yg[(j+1u)*g], b1 = yb[(j+1u)*g];\n"
    "                        float g2 = yg[(j+2u)*g], b2 = yb[(j+2u)*g], g3 = yg[(j+3u)*g], b3 = yb[(j+3u)*g];\n"
    "                        ir = fma(g0, c0, fma(-b0, s0, ir)); ii = fma(g0, s0, fma(b0, c0, ii));\n"
    "                        ir = fma(g1, c1, fma(-b1, s1, ir)); ii = fma(g1, s1, fma(b1, c1, ii));\n"
    "                        ir = fma(g2, c2, fma(-b2, s2, ir)); ii = fma(g2, s2, fma(b2, c2, ii));\n"
    "                        ir = fma(g3, c3, fma(-b3, s3, ir)); ii = fma(g3, s3, fma(b3, c3, ii));\n"
    "                    }\n"
    "                    for (; j < g; j++) {\n"
    "                        float cj = s_ec1[j], sj = s_es1[j], gv = yg[j * g], bv = yb[j * g];\n"
    "                        ir = fma(gv, cj, fma(-bv, sj, ir)); ii = fma(gv, sj, fma(bv, cj, ii));\n"
    "                    }\n"
    "                }\n"
    "                pe = fma(ec, ir, es * ii);\n"
    "                float k2d = is_inf ? 0.0f : tw;\n"
    "                float k2w = is_inf ? 0.0f : ((pmi - pe - di * tw) / mi);\n"
    "                td = fma(hh, k2d, del); tw = fma(hh, k2w, omg);\n"
    "                // Stage 3 -> ping-pong buf 0\n"
    "                sa = sincos(td, ca);\n"
    "                ec = live ? (ei * ca) : 0.0f; es = live ? (ei * sa) : 0.0f;\n"
    "                if (live) { s_ec0[tid] = ec; s_es0[tid] = es; }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                ir = 0.0f; ii = 0.0f;\n"
    "                if (live) {\n"
    "                    uint j = 0u;\n"
    "                    for (; j + 4u <= g; j += 4u) {\n"
    "                        float c0 = s_ec0[j+0u], s0 = s_es0[j+0u], c1 = s_ec0[j+1u], s1 = s_es0[j+1u];\n"
    "                        float c2 = s_ec0[j+2u], s2 = s_es0[j+2u], c3 = s_ec0[j+3u], s3 = s_es0[j+3u];\n"
    "                        float g0 = yg[(j+0u)*g], b0 = yb[(j+0u)*g], g1 = yg[(j+1u)*g], b1 = yb[(j+1u)*g];\n"
    "                        float g2 = yg[(j+2u)*g], b2 = yb[(j+2u)*g], g3 = yg[(j+3u)*g], b3 = yb[(j+3u)*g];\n"
    "                        ir = fma(g0, c0, fma(-b0, s0, ir)); ii = fma(g0, s0, fma(b0, c0, ii));\n"
    "                        ir = fma(g1, c1, fma(-b1, s1, ir)); ii = fma(g1, s1, fma(b1, c1, ii));\n"
    "                        ir = fma(g2, c2, fma(-b2, s2, ir)); ii = fma(g2, s2, fma(b2, c2, ii));\n"
    "                        ir = fma(g3, c3, fma(-b3, s3, ir)); ii = fma(g3, s3, fma(b3, c3, ii));\n"
    "                    }\n"
    "                    for (; j < g; j++) {\n"
    "                        float cj = s_ec0[j], sj = s_es0[j], gv = yg[j * g], bv = yb[j * g];\n"
    "                        ir = fma(gv, cj, fma(-bv, sj, ir)); ii = fma(gv, sj, fma(bv, cj, ii));\n"
    "                    }\n"
    "                }\n"
    "                pe = fma(ec, ir, es * ii);\n"
    "                float k3d = is_inf ? 0.0f : tw;\n"
    "                float k3w = is_inf ? 0.0f : ((pmi - pe - di * tw) / mi);\n"
    "                td = fma(h, k3d, del); tw = fma(h, k3w, omg);\n"
    "                // Stage 4 -> ping-pong buf 1\n"
    "                sa = sincos(td, ca);\n"
    "                ec = live ? (ei * ca) : 0.0f; es = live ? (ei * sa) : 0.0f;\n"
    "                if (live) { s_ec1[tid] = ec; s_es1[tid] = es; }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                ir = 0.0f; ii = 0.0f;\n"
    "                if (live) {\n"
    "                    uint j = 0u;\n"
    "                    for (; j + 4u <= g; j += 4u) {\n"
    "                        float c0 = s_ec1[j+0u], s0 = s_es1[j+0u], c1 = s_ec1[j+1u], s1 = s_es1[j+1u];\n"
    "                        float c2 = s_ec1[j+2u], s2 = s_es1[j+2u], c3 = s_ec1[j+3u], s3 = s_es1[j+3u];\n"
    "                        float g0 = yg[(j+0u)*g], b0 = yb[(j+0u)*g], g1 = yg[(j+1u)*g], b1 = yb[(j+1u)*g];\n"
    "                        float g2 = yg[(j+2u)*g], b2 = yb[(j+2u)*g], g3 = yg[(j+3u)*g], b3 = yb[(j+3u)*g];\n"
    "                        ir = fma(g0, c0, fma(-b0, s0, ir)); ii = fma(g0, s0, fma(b0, c0, ii));\n"
    "                        ir = fma(g1, c1, fma(-b1, s1, ir)); ii = fma(g1, s1, fma(b1, c1, ii));\n"
    "                        ir = fma(g2, c2, fma(-b2, s2, ir)); ii = fma(g2, s2, fma(b2, c2, ii));\n"
    "                        ir = fma(g3, c3, fma(-b3, s3, ir)); ii = fma(g3, s3, fma(b3, c3, ii));\n"
    "                    }\n"
    "                    for (; j < g; j++) {\n"
    "                        float cj = s_ec1[j], sj = s_es1[j], gv = yg[j * g], bv = yb[j * g];\n"
    "                        ir = fma(gv, cj, fma(-bv, sj, ir)); ii = fma(gv, sj, fma(bv, cj, ii));\n"
    "                    }\n"
    "                }\n"
    "                pe = fma(ec, ir, es * ii);\n"
    "                if (live && !is_inf) {\n"
    "                    float k4d = tw;\n"
    "                    float k4w = (pmi - pe - di * tw) / mi;\n"
    "                    del = fma(h6, k1d + 2.0f * k2d + 2.0f * k3d + k4d, del);\n"
    "                    omg = fma(h6, k1w + 2.0f * k2w + 2.0f * k3w + k4w, omg);\n"
    "                }\n"
    "            } else {\n"
    "                float hh = 0.5f * h;\n"
    "                float ca, sa;\n"
    "                sa = sincos(del, ca);\n"
    "                float ec = live ? (ei * ca) : 0.0f, es = live ? (ei * sa) : 0.0f;\n"
    "                if (live) { s_ec0[tid] = ec; s_es0[tid] = es; }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                float ir = 0.0f, ii = 0.0f;\n"
    "                if (live) {\n"
    "                    for (uint j = 0u; j < g; j++) {\n"
    "                        ir = fma(yg[j * g], s_ec0[j], fma(-yb[j * g], s_es0[j], ir));\n"
    "                        ii = fma(yg[j * g], s_es0[j], fma(yb[j * g], s_ec0[j], ii));\n"
    "                    }\n"
    "                }\n"
    "                float pe = fma(ec, ir, es * ii);\n"
    "                if (live && !is_inf) {\n"
    "                    float acc = (pmi - pe - di * omg) / mi;\n"
    "                    omg = fma(hh, acc, omg);\n"
    "                    del = fma(h, omg, del);\n"
    "                }\n"
    "                sa = sincos(del, ca);\n"
    "                ec = live ? (ei * ca) : 0.0f; es = live ? (ei * sa) : 0.0f;\n"
    "                if (live) { s_ec1[tid] = ec; s_es1[tid] = es; }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                ir = 0.0f; ii = 0.0f;\n"
    "                if (live) {\n"
    "                    for (uint j = 0u; j < g; j++) {\n"
    "                        ir = fma(yg[j * g], s_ec1[j], fma(-yb[j * g], s_es1[j], ir));\n"
    "                        ii = fma(yg[j * g], s_es1[j], fma(yb[j * g], s_ec1[j], ii));\n"
    "                    }\n"
    "                }\n"
    "                pe = fma(ec, ir, es * ii);\n"
    "                if (live && !is_inf) {\n"
    "                    float cd = 1.0f + (hh * di) / mi;\n"
    "                    omg = (omg + (hh * (pmi - pe)) / mi) / cd;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (live && (!isfinite(del) || !isfinite(omg))) nonfin = true;\n"
    "        if (live && (p.mask & 2u) != 0u) traj_out[((ulong)s * p.n_steps + step) * g + tid] = del;\n"
    "        if (inf_idx >= 0) {\n"
    "            if (live && !is_inf) my_max_sp = fmax(my_max_sp, fabs(del - dinf));\n"
    "        } else {\n"
    "            float num = simd_sum(w * del);\n"
    "            if (s_id == 0u) s_red[sg] = num;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float tn = 0.0f;\n"
    "            for (uint k = 0u; k < nsg; k++) tn += s_red[k];\n"
    "            float dcoi = (w_den > 0.0f) ? (tn / w_den) : 0.0f;\n"
    "            if (live && !is_inf) my_max_sp = fmax(my_max_sp, fabs(del - dcoi));\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    if (live) { del_out[base + tid] = del; omg_out[base + tid] = omg; s_ec0[tid] = del; }\n"
    "    float sp_sg = simd_max(my_max_sp);\n"
    "    uint nf_any = simd_max(nonfin ? 1u : 0u);\n"
    "    if (s_id == 0u) { s_red[sg] = sp_sg; s_red2[sg] = float(nf_any); }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float2 eng = float2(0.0f, 0.0f);\n"
    "    if (live) {\n"
    "        if (!is_inf) eng = df_add_f(eng, 0.5f * mi * omg * omg - pmi * del);\n"
    "        device const float *yb = yb_t + (ulong)last_bk * gg + tid;\n"
    "        for (uint j = tid + 1u; j < g; j++) {\n"
    "            eng = df_add_f(eng, -(ei * e_mag[j] * yb[j * g] * cos(del - s_ec0[j])));\n"
    "        }\n"
    "    }\n"
    "    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
    "        eng = df_add(eng, float2(simd_shuffle_down(eng.x, off), simd_shuffle_down(eng.y, off)));\n"
    "    }\n"
    "    if (s_id == 0u) s_eng[sg] = eng;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float max_sp = 0.0f, nf = 0.0f; float2 ge = float2(0.0f, 0.0f);\n"
    "        for (uint k = 0u; k < nsg; k++) {\n"
    "            max_sp = fmax(max_sp, s_red[k]);\n"
    "            nf = fmax(nf, s_red2[k]);\n"
    "            ge = df_add(ge, s_eng[k]);\n"
    "        }\n"
    "        float ef = ge.x + ge.y;\n"
    "        if (nf > 0.0f || !isfinite(ef) || !isfinite(max_sp)) {\n"
    "            st_or(st, PWR_ST_NONFIN);\n"
    "            msp_out[s] = NAN; cct_out[s] = NAN; eng_out[s] = NAN; stb_out[s] = 0u;\n"
    "        } else {\n"
    "            msp_out[s] = max_sp; cct_out[s] = PWR_PI - max_sp;\n"
    "            eng_out[s] = ef; stb_out[s] = (max_sp < PWR_PI) ? 1u : 0u;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "// General fallback for G > 256 (up to 2048).\n"
    "kernel void k_swing_large(device const float *m_in [[buffer(0)]],\n"
    "                          device const float *d_in [[buffer(1)]],\n"
    "                          device const float *e_mag [[buffer(2)]],\n"
    "                          device const uint *gfl [[buffer(3)]],\n"
    "                          device const float *yg_all [[buffer(4)]],\n"
    "                          device const float *yb_all [[buffer(5)]],\n"
    "                          device const float *pm_all [[buffer(6)]],\n"
    "                          device const float *d0_all [[buffer(7)]],\n"
    "                          device const float *w0_all [[buffer(8)]],\n"
    "                          device const float *tf_all [[buffer(9)]],\n"
    "                          device const float *tc_all [[buffer(10)]],\n"
    "                          device const uint *preb [[buffer(11)]],\n"
    "                          device const uint *fltb [[buffer(12)]],\n"
    "                          device const uint *pstb [[buffer(13)]],\n"
    "                          device float *del_out [[buffer(14)]],\n"
    "                          device float *omg_out [[buffer(15)]],\n"
    "                          device float *traj_out [[buffer(16)]],\n"
    "                          device float *msp_out [[buffer(17)]],\n"
    "                          device float *cct_out [[buffer(18)]],\n"
    "                          device float *eng_out [[buffer(19)]],\n"
    "                          device uint *stb_out [[buffer(20)]],\n"
    "                          device float *work [[buffer(21)]],\n"
    "                          device atomic_uint *st [[buffer(22)]],\n"
    "                          constant SwingP &p [[buffer(23)]],\n"
    "                          uint tgid [[threadgroup_position_in_grid]],\n"
    "                          uint tid [[thread_position_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(st, memory_order_relaxed) != 0u) return;\n"
    "    uint s = p.s_lo + tgid;\n"
    "    if (s >= p.s_hi) return;\n"
    "    uint g = p.n_gens; uint base = s * g; ulong gg = (ulong)g * g;\n"
    "    device float *wb = work + (ulong)tgid * (ulong)g * 10u;\n"
    "    device float *ec = wb, *es = wb + g, *k1d = wb + 2u * g, *k1w = wb + 3u * g;\n"
    "    device float *k2d = wb + 4u * g, *k2w = wb + 5u * g, *k3d = wb + 6u * g;\n"
    "    device float *k3w = wb + 7u * g, *td = wb + 8u * g, *tw = wb + 9u * g;\n"
    "    for (uint i = tid; i < g; i += PWR_TG) {\n"
    "        bool fi = ((p.mask & 1u) != 0u) && ((gfl[i] & PWR_GEN_INF) != 0u);\n"
    "        del_out[base + i] = d0_all[base + i];\n"
    "        omg_out[base + i] = fi ? 0.0f : w0_all[base + i];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    float tf = tf_all[s], tc = tc_all[s];\n"
    "    uint bk_pre = preb[s], bk_flt = fltb[s], bk_pst = pstb[s], last_bk = bk_pre;\n"
    "    float max_sp = 0.0f;\n"
    "    bool nf_seen = false;\n"
    "    if (tid == 0u) {\n"
    "        int inf_i = -1; float mm = 0.0f;\n"
    "        for (uint i = 0u; i < g; i++) {\n"
    "            bool fi = ((p.mask & 1u) != 0u) && ((gfl[i] & PWR_GEN_INF) != 0u);\n"
    "            if (fi) { if (inf_i < 0) inf_i = (int)i; } else if (m_in[i] > mm) mm = m_in[i];\n"
    "        }\n"
    "        float dcoi = 0.0f;\n"
    "        if (inf_i >= 0) dcoi = del_out[base + inf_i];\n"
    "        else {\n"
    "            float num = 0.0f, den = 0.0f; if (mm <= 0.0f) mm = 1.0f;\n"
    "            for (uint i = 0u; i < g; i++) { float w = m_in[i] / mm; num += w * del_out[base + i]; den += w; }\n"
    "            dcoi = den > 0.0f ? (num / den) : 0.0f;\n"
    "        }\n"
    "        for (uint i = 0u; i < g; i++) {\n"
    "            bool fi = ((p.mask & 1u) != 0u) && ((gfl[i] & PWR_GEN_INF) != 0u);\n"
    "            if (!fi) {\n"
    "                float sp = fabs(del_out[base + i] - dcoi);\n"
    "                if (!isfinite(sp)) nf_seen = true;\n"
    "                else max_sp = fmax(max_sp, sp);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    for (uint step = 0u; step < p.n_steps; step++) {\n"
    "        float t0 = float(step) * p.dt, t1 = float(step + 1u) * p.dt;\n"
    "        float ts[4]; uint nt = 0u; ts[nt++] = t0;\n"
    "        if (tf > t0 && tf < t1) ts[nt++] = tf;\n"
    "        if (tc > t0 && tc < t1 && tc > ts[nt - 1u]) ts[nt++] = tc;\n"
    "        ts[nt++] = t1;\n"
    "        for (uint seg = 0u; seg + 1u < nt; seg++) {\n"
    "            float h = ts[seg + 1u] - ts[seg]; if (h <= 0.0f) continue;\n"
    "            uint bk = (ts[seg + 1u] <= tf) ? bk_pre : ((ts[seg] >= tc || tf == tc) ? bk_pst : bk_flt);\n"
    "            last_bk = bk;\n"
    "            device const float *yg = yg_all + (ulong)bk * gg;\n"
    "            device const float *yb = yb_all + (ulong)bk * gg;\n"
    "            if (p.integ == 0u) {\n"
    "                float hh = 0.5f * h, h6 = h / 6.0f;\n"
    "                for (uint i = tid; i < g; i += PWR_TG) { ec[i] = e_mag[i] * cos(del_out[base + i]); es[i] = e_mag[i] * sin(del_out[base + i]); }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "                for (uint i = tid; i < g; i += PWR_TG) {\n"
    "                    bool fi = ((p.mask & 1u) != 0u) && ((gfl[i] & PWR_GEN_INF) != 0u);\n"
    "                    float ir = 0.0f, ii = 0.0f;\n"
    "                    for (uint j = 0u; j < g; j++) { ir = fma(yg[i * g + j], ec[j], fma(-yb[i * g + j], es[j], ir)); ii = fma(yg[i * g + j], es[j], fma(yb[i * g + j], ec[j], ii)); }\n"
    "                    float pe = ec[i] * ir + es[i] * ii;\n"
    "                    k1d[i] = fi ? 0.0f : omg_out[base + i];\n"
    "                    k1w[i] = fi ? 0.0f : ((pm_all[base + i] - pe - d_in[i] * omg_out[base + i]) / m_in[i]);\n"
    "                    td[i] = del_out[base + i] + hh * k1d[i]; tw[i] = omg_out[base + i] + hh * k1w[i];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "                for (uint i = tid; i < g; i += PWR_TG) { ec[i] = e_mag[i] * cos(td[i]); es[i] = e_mag[i] * sin(td[i]); }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "                for (uint i = tid; i < g; i += PWR_TG) {\n"
    "                    bool fi = ((p.mask & 1u) != 0u) && ((gfl[i] & PWR_GEN_INF) != 0u);\n"
    "                    float ir = 0.0f, ii = 0.0f;\n"
    "                    for (uint j = 0u; j < g; j++) { ir = fma(yg[i * g + j], ec[j], fma(-yb[i * g + j], es[j], ir)); ii = fma(yg[i * g + j], es[j], fma(yb[i * g + j], ec[j], ii)); }\n"
    "                    float pe = ec[i] * ir + es[i] * ii;\n"
    "                    k2d[i] = fi ? 0.0f : tw[i];\n"
    "                    k2w[i] = fi ? 0.0f : ((pm_all[base + i] - pe - d_in[i] * tw[i]) / m_in[i]);\n"
    "                    td[i] = del_out[base + i] + hh * k2d[i]; tw[i] = omg_out[base + i] + hh * k2w[i];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "                for (uint i = tid; i < g; i += PWR_TG) { ec[i] = e_mag[i] * cos(td[i]); es[i] = e_mag[i] * sin(td[i]); }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "                for (uint i = tid; i < g; i += PWR_TG) {\n"
    "                    bool fi = ((p.mask & 1u) != 0u) && ((gfl[i] & PWR_GEN_INF) != 0u);\n"
    "                    float ir = 0.0f, ii = 0.0f;\n"
    "                    for (uint j = 0u; j < g; j++) { ir = fma(yg[i * g + j], ec[j], fma(-yb[i * g + j], es[j], ir)); ii = fma(yg[i * g + j], es[j], fma(yb[i * g + j], ec[j], ii)); }\n"
    "                    float pe = ec[i] * ir + es[i] * ii;\n"
    "                    k3d[i] = fi ? 0.0f : tw[i];\n"
    "                    k3w[i] = fi ? 0.0f : ((pm_all[base + i] - pe - d_in[i] * tw[i]) / m_in[i]);\n"
    "                    td[i] = del_out[base + i] + h * k3d[i]; tw[i] = omg_out[base + i] + h * k3w[i];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "                for (uint i = tid; i < g; i += PWR_TG) { ec[i] = e_mag[i] * cos(td[i]); es[i] = e_mag[i] * sin(td[i]); }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "                for (uint i = tid; i < g; i += PWR_TG) {\n"
    "                    bool fi = ((p.mask & 1u) != 0u) && ((gfl[i] & PWR_GEN_INF) != 0u);\n"
    "                    if (fi) continue;\n"
    "                    float ir = 0.0f, ii = 0.0f;\n"
    "                    for (uint j = 0u; j < g; j++) { ir = fma(yg[i * g + j], ec[j], fma(-yb[i * g + j], es[j], ir)); ii = fma(yg[i * g + j], es[j], fma(yb[i * g + j], ec[j], ii)); }\n"
    "                    float pe = ec[i] * ir + es[i] * ii;\n"
    "                    float k4w = (pm_all[base + i] - pe - d_in[i] * tw[i]) / m_in[i];\n"
    "                    del_out[base + i] += h6 * (k1d[i] + 2.0f * k2d[i] + 2.0f * k3d[i] + tw[i]);\n"
    "                    omg_out[base + i] += h6 * (k1w[i] + 2.0f * k2w[i] + 2.0f * k3w[i] + k4w);\n"
    "                    if (!isfinite(del_out[base + i]) || !isfinite(omg_out[base + i])) st_or(st, PWR_ST_NONFIN);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "            } else {\n"
    "                float hh = 0.5f * h;\n"
    "                for (uint i = tid; i < g; i += PWR_TG) { ec[i] = e_mag[i] * cos(del_out[base + i]); es[i] = e_mag[i] * sin(del_out[base + i]); }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "                for (uint i = tid; i < g; i += PWR_TG) {\n"
    "                    bool fi = ((p.mask & 1u) != 0u) && ((gfl[i] & PWR_GEN_INF) != 0u);\n"
    "                    if (fi) continue;\n"
    "                    float ir = 0.0f, ii = 0.0f;\n"
    "                    for (uint j = 0u; j < g; j++) { ir = fma(yg[i * g + j], ec[j], fma(-yb[i * g + j], es[j], ir)); ii = fma(yg[i * g + j], es[j], fma(yb[i * g + j], ec[j], ii)); }\n"
    "                    float pe = ec[i] * ir + es[i] * ii;\n"
    "                    float wh = omg_out[base + i] + hh * ((pm_all[base + i] - pe - d_in[i] * omg_out[base + i]) / m_in[i]);\n"
    "                    omg_out[base + i] = wh; del_out[base + i] += h * wh;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "                for (uint i = tid; i < g; i += PWR_TG) { ec[i] = e_mag[i] * cos(del_out[base + i]); es[i] = e_mag[i] * sin(del_out[base + i]); }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "                for (uint i = tid; i < g; i += PWR_TG) {\n"
    "                    bool fi = ((p.mask & 1u) != 0u) && ((gfl[i] & PWR_GEN_INF) != 0u);\n"
    "                    if (fi) continue;\n"
    "                    float ir = 0.0f, ii = 0.0f;\n"
    "                    for (uint j = 0u; j < g; j++) { ir = fma(yg[i * g + j], ec[j], fma(-yb[i * g + j], es[j], ir)); ii = fma(yg[i * g + j], es[j], fma(yb[i * g + j], ec[j], ii)); }\n"
    "                    float pe = ec[i] * ir + es[i] * ii;\n"
    "                    float cd = 1.0f + (hh * d_in[i]) / m_in[i];\n"
    "                    omg_out[base + i] = (omg_out[base + i] + (hh * (pm_all[base + i] - pe)) / m_in[i]) / cd;\n"
    "                    if (!isfinite(del_out[base + i]) || !isfinite(omg_out[base + i])) st_or(st, PWR_ST_NONFIN);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "            }\n"
    "        }\n"
    "        if ((p.mask & 2u) != 0u) {\n"
    "            for (uint i = tid; i < g; i += PWR_TG) traj_out[((ulong)s * p.n_steps + step) * g + i] = del_out[base + i];\n"
    "        }\n"
    "        if (tid == 0u) {\n"
    "            int inf_i = -1; float mm = 0.0f;\n"
    "            for (uint i = 0u; i < g; i++) {\n"
    "                bool fi = ((p.mask & 1u) != 0u) && ((gfl[i] & PWR_GEN_INF) != 0u);\n"
    "                if (fi) { if (inf_i < 0) inf_i = (int)i; } else if (m_in[i] > mm) mm = m_in[i];\n"
    "            }\n"
    "            float dcoi = 0.0f;\n"
    "            if (inf_i >= 0) dcoi = del_out[base + inf_i];\n"
    "            else {\n"
    "                float num = 0.0f, den = 0.0f; if (mm <= 0.0f) mm = 1.0f;\n"
    "                for (uint i = 0u; i < g; i++) { float w = m_in[i] / mm; num += w * del_out[base + i]; den += w; }\n"
    "                dcoi = den > 0.0f ? (num / den) : 0.0f;\n"
    "            }\n"
    "            for (uint i = 0u; i < g; i++) {\n"
    "                bool fi = ((p.mask & 1u) != 0u) && ((gfl[i] & PWR_GEN_INF) != 0u);\n"
    "                if (!isfinite(del_out[base + i]) || !isfinite(omg_out[base + i])) nf_seen = true;\n"
    "                if (!fi) {\n"
    "                    float sp = fabs(del_out[base + i] - dcoi);\n"
    "                    if (!isfinite(sp)) nf_seen = true;\n"
    "                    else max_sp = fmax(max_sp, sp);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        device const float *yb = yb_all + (ulong)last_bk * gg;\n"
    "        float2 eng = float2(0.0f, 0.0f);\n"
    "        for (uint i = 0u; i < g; i++) {\n"
    "            bool fi = ((p.mask & 1u) != 0u) && ((gfl[i] & PWR_GEN_INF) != 0u);\n"
    "            if (!fi) eng = df_add_f(eng, 0.5f * m_in[i] * omg_out[base + i] * omg_out[base + i] - pm_all[base + i] * del_out[base + i]);\n"
    "            for (uint j = i + 1u; j < g; j++) eng = df_add_f(eng, -(e_mag[i] * e_mag[j] * yb[i * g + j] * cos(del_out[base + i] - del_out[base + j])));\n"
    "        }\n"
    "        float ef = eng.x + eng.y;\n"
    "        if (nf_seen || !isfinite(ef) || !isfinite(max_sp)) { st_or(st, PWR_ST_NONFIN); msp_out[s] = NAN; cct_out[s] = NAN; eng_out[s] = NAN; stb_out[s] = 0u; }\n"
    "        else { msp_out[s] = max_sp; cct_out[s] = PWR_PI - max_sp; eng_out[s] = ef; stb_out[s] = (max_sp < PWR_PI) ? 1u : 0u; }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------- Pillar 6: Symmetrical-Component Short-Circuit ----------------\n"
    "// O(N) 1D validation only (v_pre, z_f, diagonal Z_kk); off-diagonal Z finiteness\n"
    "// is fused into k_sc_solve in a single memory pass with strict NONFINITE > RANGE!\n"
    "kernel void k_val_sc_1d(device const float *z0r [[buffer(0)]],\n"
    "                        device const float *z0i [[buffer(1)]],\n"
    "                        device const float *z1r [[buffer(2)]],\n"
    "                        device const float *z1i [[buffer(3)]],\n"
    "                        device const float *z2r [[buffer(4)]],\n"
    "                        device const float *z2i [[buffer(5)]],\n"
    "                        device const float *vpr [[buffer(6)]],\n"
    "                        device const float *vpi [[buffer(7)]],\n"
    "                        device const float *zfr [[buffer(8)]],\n"
    "                        device const float *zfi [[buffer(9)]],\n"
    "                        device atomic_uint *st [[buffer(10)]],\n"
    "                        constant ScP &p [[buffer(11)]],\n"
    "                        uint gid [[thread_position_in_grid]]) {\n"
    "    uint n = p.n_buses;\n"
    "    if (gid >= n) return;\n"
    "    bool do_3ph = (p.fault_type != 1u);\n"
    "    bool do_slg = (p.fault_type != 0u);\n"
    "    if (!isfinite(vpr[gid]) || !isfinite(vpi[gid])) st_or(st, PWR_ST_NONFIN);\n"
    "    float fr = 0.0f, fi = 0.0f;\n"
    "    if ((p.mask & 2u) != 0u) {\n"
    "        fr = zfr[gid]; fi = zfi[gid];\n"
    "        if (!isfinite(fr) || !isfinite(fi)) st_or(st, PWR_ST_NONFIN);\n"
    "        else if (fr < 0.0f) st_or(st, PWR_ST_RANGE);\n"
    "    }\n"
    "    ulong d = (ulong)gid * n + gid;\n"
    "    if (!isfinite(z1r[d]) || !isfinite(z1i[d])) st_or(st, PWR_ST_NONFIN);\n"
    "    if (do_3ph) {\n"
    "        float dr = z1r[d] + fr, di = z1i[d] + fi;\n"
    "        if (!isfinite(dr) || !isfinite(di)) st_or(st, PWR_ST_NONFIN);\n"
    "        else if (dr == 0.0f && di == 0.0f) st_or(st, PWR_ST_RANGE);\n"
    "    }\n"
    "    if (do_slg) {\n"
    "        if (!isfinite(z0r[d]) || !isfinite(z0i[d])) st_or(st, PWR_ST_NONFIN);\n"
    "        float r2 = (p.mask & 1u) != 0u ? z2r[d] : z1r[d];\n"
    "        float i2 = (p.mask & 1u) != 0u ? z2i[d] : z1i[d];\n"
    "        if (!isfinite(r2) || !isfinite(i2)) st_or(st, PWR_ST_NONFIN);\n"
    "        float dr = z0r[d] + z1r[d] + r2 + 3.0f * fr;\n"
    "        float di = z0i[d] + z1i[d] + i2 + 3.0f * fi;\n"
    "        if (!isfinite(dr) || !isfinite(di)) st_or(st, PWR_ST_NONFIN);\n"
    "        else if (dr == 0.0f && di == 0.0f) st_or(st, PWR_ST_RANGE);\n"
    "    }\n"
    "}\n"
    "// Fused single-pass 3PH + SLG short-circuit solver with squared-magnitude fast path\n"
    "// (eliminates all 4*N^2 sqrts & divisions in the inner loop) + exact NONFINITE > RANGE.\n"
    "kernel void k_sc_solve(device const float *z0r [[buffer(0)]],\n"
    "                       device const float *z0i [[buffer(1)]],\n"
    "                       device const float *z1r [[buffer(2)]],\n"
    "                       device const float *z1i [[buffer(3)]],\n"
    "                       device const float *z2r [[buffer(4)]],\n"
    "                       device const float *z2i [[buffer(5)]],\n"
    "                       device const float *vpr [[buffer(6)]],\n"
    "                       device const float *vpi [[buffer(7)]],\n"
    "                       device const float *zfr [[buffer(8)]],\n"
    "                       device const float *zfi [[buffer(9)]],\n"
    "                       device float *if3r [[buffer(10)]],\n"
    "                       device float *if3i [[buffer(11)]],\n"
    "                       device float *if3m [[buffer(12)]],\n"
    "                       device float *ifsr [[buffer(13)]],\n"
    "                       device float *ifsi [[buffer(14)]],\n"
    "                       device float *ifsm [[buffer(15)]],\n"
    "                       device float *vmin3 [[buffer(16)]],\n"
    "                       device uint *vsag3 [[buffer(17)]],\n"
    "                       device float *vmaxs [[buffer(18)]],\n"
    "                       device uint *vsags [[buffer(19)]],\n"
    "                       device float *vp3r [[buffer(20)]],\n"
    "                       device float *vp3i [[buffer(21)]],\n"
    "                       device atomic_uint *st [[buffer(22)]],\n"
    "                       constant ScP &p [[buffer(23)]],\n"
    "                       uint tgid [[threadgroup_position_in_grid]],\n"
    "                       uint tid [[thread_position_in_threadgroup]],\n"
    "                       uint s_id [[thread_index_in_simdgroup]],\n"
    "                       uint sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    uint st0 = atomic_load_explicit(st, memory_order_relaxed);\n"
    "    if ((st0 & PWR_ST_NONFIN) != 0u) return;\n"
    "    uint k = p.k_lo + tgid;\n"
    "    if (k >= p.k_hi) return;\n"
    "    uint n = p.n_buses;\n"
    "    ulong row = (ulong)k * n;\n"
    "    bool do_3ph = (p.fault_type != 1u);\n"
    "    bool do_slg = (p.fault_type != 0u);\n"
    "    bool has_z2 = (p.mask & 1u) != 0u;\n"
    "    bool has_zf = (p.mask & 2u) != 0u;\n"
    "    bool has_vp = (p.mask & 4u) != 0u;\n"
    "    if (st0 != 0u) {\n"
    "        // 1D validation reported RANGE: scan row k of Z matrices for NONFINITE priority only.\n"
    "        for (uint i = tid; i < n; i += PWR_TG) {\n"
    "            if (!isfinite(z1r[row + i]) || !isfinite(z1i[row + i])) st_or(st, PWR_ST_NONFIN);\n"
    "            if (do_slg) {\n"
    "                if (!isfinite(z0r[row + i]) || !isfinite(z0i[row + i])) st_or(st, PWR_ST_NONFIN);\n"
    "                if (has_z2 && (!isfinite(z2r[row + i]) || !isfinite(z2i[row + i]))) st_or(st, PWR_ST_NONFIN);\n"
    "            }\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    float fr = has_zf ? zfr[k] : 0.0f;\n"
    "    float fi = has_zf ? zfi[k] : 0.0f;\n"
    "    threadgroup float s_if[4];\n"
    "    threadgroup float s_f[8], s_f2[8];\n"
    "    threadgroup uint s_u[8], s_u2[8];\n"
    "    if (tid == 0u) {\n"
    "        float vkr = vpr[k], vki = vpi[k];\n"
    "        if (do_3ph) {\n"
    "            float ifr = 0.0f, ifi = 0.0f;\n"
    "            int ok = cdiv_safe(vkr, vki, z1r[row + k] + fr, z1i[row + k] + fi, ifr, ifi);\n"
    "            if (ok < 0) st_or(st, PWR_ST_NONFIN);\n"
    "            if (ok == 0) st_or(st, PWR_ST_RANGE);\n"
    "            float im = cabs_safe(ifr, ifi);\n"
    "            if (!isfinite(im)) st_or(st, PWR_ST_NONFIN);\n"
    "            if3r[k] = ifr; if3i[k] = ifi; if3m[k] = im;\n"
    "            s_if[0] = ifr; s_if[1] = ifi;\n"
    "        }\n"
    "        if (do_slg) {\n"
    "            float r2 = has_z2 ? z2r[row + k] : z1r[row + k];\n"
    "            float i2 = has_z2 ? z2i[row + k] : z1i[row + k];\n"
    "            float ia1r = 0.0f, ia1i = 0.0f;\n"
    "            int ok = cdiv_safe(vkr, vki, z0r[row + k] + z1r[row + k] + r2 + 3.0f * fr,\n"
    "                               z0i[row + k] + z1i[row + k] + i2 + 3.0f * fi, ia1r, ia1i);\n"
    "            if (ok < 0) st_or(st, PWR_ST_NONFIN);\n"
    "            if (ok == 0) st_or(st, PWR_ST_RANGE);\n"
    "            float sr = 3.0f * ia1r, si = 3.0f * ia1i;\n"
    "            float sm = cabs_safe(sr, si);\n"
    "            if (!isfinite(sr) || !isfinite(si) || !isfinite(sm)) st_or(st, PWR_ST_NONFIN);\n"
    "            ifsr[k] = sr; ifsi[k] = si; ifsm[k] = sm;\n"
    "            s_if[2] = ia1r; s_if[3] = ia1i;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float ifr = do_3ph ? s_if[0] : 0.0f, ifi = do_3ph ? s_if[1] : 0.0f;\n"
    "    float ia1r = do_slg ? s_if[2] : 0.0f, ia1i = do_slg ? s_if[3] : 0.0f;\n"
    "    float sr = 3.0f * ia1r, si = 3.0f * ia1i;\n"
    "    float vsag = p.v_sag_thresh;\n"
    "    bool sq_ok = (vsag >= 0.0f && vsag <= 1e12f) && (vsag == 0.0f || vsag >= 1e-12f);\n"
    "    float vsag2 = vsag * vsag;\n"
    "    float vmin_sq = FLT_MAX, vmin_fb = FLT_MAX;\n"
    "    float vmax_sq = 0.0f, vmax_fb = 0.0f;\n"
    "    uint sag3 = 0u, sags = 0u;\n"
    "    for (uint i = tid; i < n; i += PWR_TG) {\n"
    "        float r1 = z1r[row + i], i1 = z1i[row + i];\n"
    "        float pr = vpr[i], pi = vpi[i];\n"
    "        if (!isfinite(r1) || !isfinite(i1)) st_or(st, PWR_ST_NONFIN);\n"
    "        if (do_3ph) {\n"
    "            float vr, vi;\n"
    "            if (i == k) {\n"
    "                vr = fma(fr, ifr, -fi * ifi); vi = fma(fr, ifi, fi * ifr);\n"
    "            } else {\n"
    "                vr = pr - fma(r1, ifr, -i1 * ifi);\n"
    "                vi = pi - fma(r1, ifi, i1 * ifr);\n"
    "            }\n"
    "            if (has_vp) { vp3r[row + i] = vr; vp3i[row + i] = vi; }\n"
    "            float m2 = fma(vr, vr, vi * vi);\n"
    "            if (sq_ok && m2 < 1e28f && (m2 >= 1e-24f || (vr == 0.0f && vi == 0.0f))) {\n"
    "                if (m2 < vsag2) sag3++;\n"
    "                if (i != k || n == 1u) vmin_sq = fmin(vmin_sq, m2);\n"
    "            } else {\n"
    "                float mag = cabs_safe(vr, vi);\n"
    "                if (!isfinite(mag)) st_or(st, PWR_ST_NONFIN);\n"
    "                else {\n"
    "                    if (mag < vsag) sag3++;\n"
    "                    if (i != k || n == 1u) vmin_fb = fmin(vmin_fb, mag);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (do_slg) {\n"
    "            float r0 = z0r[row + i], i0 = z0i[row + i];\n"
    "            float r2 = has_z2 ? z2r[row + i] : r1;\n"
    "            float i2 = has_z2 ? z2i[row + i] : i1;\n"
    "            if (!isfinite(r0) || !isfinite(i0) || (has_z2 && (!isfinite(r2) || !isfinite(i2)))) {\n"
    "                st_or(st, PWR_ST_NONFIN);\n"
    "            }\n"
    "            float v0r = -fma(r0, ia1r, -i0 * ia1i), v0i = -fma(r0, ia1i, i0 * ia1r);\n"
    "            float v1r = pr - fma(r1, ia1r, -i1 * ia1i), v1i = pi - fma(r1, ia1i, i1 * ia1r);\n"
    "            float v2r = -fma(r2, ia1r, -i2 * ia1i), v2i = -fma(r2, ia1i, i2 * ia1r);\n"
    "            float var, vai;\n"
    "            if (i == k) { var = fma(fr, sr, -fi * si); vai = fma(fr, si, fi * sr); }\n"
    "            else { var = v0r + v1r + v2r; vai = v0i + v1i + v2i; }\n"
    "            float s12r = -0.5f * (v1r + v2r), s12i = -0.5f * (v1i + v2i);\n"
    "            float d12r = PWR_SQRT3_HALF * (v1r - v2r), d12i = PWR_SQRT3_HALF * (v1i - v2i);\n"
    "            float vbr = v0r + s12r + d12i, vbi = v0i + s12i - d12r;\n"
    "            float vcr = v0r + s12r - d12i, vci = v0i + s12i + d12r;\n"
    "            float ma2 = fma(var, var, vai * vai);\n"
    "            float mb2 = fma(vbr, vbr, vbi * vbi);\n"
    "            float mc2 = fma(vcr, vcr, vci * vci);\n"
    "            bool ok_abc = sq_ok && ma2 < 1e28f && mb2 < 1e28f && mc2 < 1e28f &&\n"
    "                          (ma2 >= 1e-24f || (var == 0.0f && vai == 0.0f)) &&\n"
    "                          (mb2 >= 1e-24f || (vbr == 0.0f && vbi == 0.0f)) &&\n"
    "                          (mc2 >= 1e-24f || (vcr == 0.0f && vci == 0.0f));\n"
    "            if (ok_abc) {\n"
    "                vmax_sq = fmax(vmax_sq, fmax(ma2, fmax(mb2, mc2)));\n"
    "                if (fmin(ma2, fmin(mb2, mc2)) < vsag2) sags++;\n"
    "            } else {\n"
    "                float ma = cabs_safe(var, vai), mb = cabs_safe(vbr, vbi), mc = cabs_safe(vcr, vci);\n"
    "                if (!isfinite(ma) || !isfinite(mb) || !isfinite(mc)) st_or(st, PWR_ST_NONFIN);\n"
    "                else {\n"
    "                    vmax_fb = fmax(vmax_fb, fmax(ma, fmax(mb, mc)));\n"
    "                    if (fmin(ma, fmin(mb, mc)) < vsag) sags++;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (do_3ph) {\n"
    "        float vm = (vmin_sq < FLT_MAX) ? fmin(vmin_fb, sqrt(vmin_sq)) : vmin_fb;\n"
    "        vm = simd_min(vm); sag3 = simd_sum(sag3);\n"
    "        if (s_id == 0u) { s_f[sg] = vm; s_u[sg] = sag3; }\n"
    "    }\n"
    "    if (do_slg) {\n"
    "        float vx = (vmax_sq > 0.0f) ? fmax(vmax_fb, sqrt(vmax_sq)) : vmax_fb;\n"
    "        vx = simd_max(vx); sags = simd_sum(sags);\n"
    "        if (s_id == 0u) { s_f2[sg] = vx; s_u2[sg] = sags; }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        if (do_3ph) {\n"
    "            float gm = FLT_MAX; uint gs = 0u;\n"
    "            for (uint w = 0u; w < 8u; w++) { gm = fmin(gm, s_f[w]); gs += s_u[w]; }\n"
    "            vmin3[k] = (gm == FLT_MAX) ? 0.0f : gm;\n"
    "            vsag3[k] = gs;\n"
    "        }\n"
    "        if (do_slg) {\n"
    "            float gx = 0.0f; uint gs = 0u;\n"
    "            for (uint w = 0u; w < 8u; w++) { gx = fmax(gx, s_f2[w]); gs += s_u2[w]; }\n"
    "            vmaxs[k] = gx; vsags[k] = gs;\n"
    "        }\n"
    "    }\n"
    "}\n";
}

// ---------------------------------------------------------------------------
// Metal 3.1 Shader Cache & Per-Slot MTLSharedEvent Scratch Pool
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_SUMMARY,
    K_VAL_CSR_YBUS,
    K_VAL_YBUS_SC,
    K_YBUS_ZERO,
    K_ASM_YBUS_ALL,
    K_ASM_YBUS_SHUNT,
    K_ASM_YBUS_BR,
    K_YBUS_MIS_TG,
    K_YBUS_RECT_LARGE,
    K_YBUS_MIS_LARGE,
    K_VAL_ACPF_QLIM,
    K_FDLF_BUILD_MAT,
    K_DENSE_INVERT,
    K_FDLF_INIT,
    K_SET_IND_GRID,
    K_FDLF_P_STEP,
    K_FDLF_TG4_SOLVE,
    K_FDLF_TG_SOLVE,
    K_FDLF_Q_STEP,
    K_FDLF_MMA_UPD,
    K_ACPF_NR_SOLVE,
    K_VAL_CONT,
    K_CONT_N1_TG,
    K_CONT_N1_LARGE,
    K_VAL_DCOPF,
    K_DCOPF_BUILD_MAT,
    K_DCOPF_MAT_AT,
    K_DCOPF_TG4_SOLVE,
    K_DCOPF_TG_SOLVE,
    K_DCOPF_INIT,
    K_DCOPF_P_STEP,
    K_DCOPF_V_STEP,
    K_DCOPF_CHECK,
    K_DCOPF_POST,
    K_VAL_SWING,
    K_SWING_TRANSPOSE,
    K_SWING_SG32,
    K_SWING_FAST,
    K_SWING_LARGE,
    K_VAL_SC_1D,
    K_SC_SOLVE,
    K_COUNT
};

static const char *const k_pwr_names[K_COUNT] = {
    "k_zero_u32",       "k_summary",        "k_val_csr_ybus",  "k_val_ybus_sc",
    "k_ybus_zero",      "k_asm_ybus_all",
    "k_asm_ybus_shunt", "k_asm_ybus_br",    "k_ybus_mis_tg",   "k_ybus_rect_large",
    "k_ybus_mis_large", "k_val_acpf_qlim",  "k_fdlf_build_mat","k_dense_invert",
    "k_fdlf_init",      "k_set_ind_grid",   "k_fdlf_p_step",   "k_fdlf_tg4_solve",
    "k_fdlf_tg_solve",
    "k_fdlf_q_step",    "k_fdlf_mma_upd",   "k_acpf_nr_solve", "k_val_cont",
    "k_cont_n1_tg",     "k_cont_n1_large",  "k_val_dcopf",     "k_dcopf_build_mat",
    "k_dcopf_mat_at",   "k_dcopf_tg4_solve","k_dcopf_tg_solve","k_dcopf_init",
    "k_dcopf_p_step",
    "k_dcopf_v_step",   "k_dcopf_check",    "k_dcopf_post",    "k_val_swing",
    "k_swing_transpose","k_swing_sg32",     "k_swing_fast",    "k_swing_large",
    "k_val_sc_1d",      "k_sc_solve",
};

static const uint8_t k_pwr_need_simd32[K_COUNT] = {
    0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1,
    0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0,
    0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 1, 1, 0, 0, 1,
};

typedef struct pwr_gpu_cache {
    __strong id<MTLDevice> dev;
    __strong id<MTLLibrary> lib;
    __strong id<MTLComputePipelineState> pso[K_COUNT];
} pwr_gpu_cache;

static pthread_mutex_t g_pwr_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static pwr_gpu_cache *g_pwr_caches[8];
static uint32_t g_pwr_cache_count = 0u;

static void free_pwr_cache(pwr_gpu_cache *c)
{
    if (c == NULL) return;
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
    c->lib = nil;
    c->dev = nil;
    free(c);
}

static pwr_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                         size_t msz)
{
    pthread_mutex_lock(&g_pwr_cache_lock);
    for (uint32_t i = 0u; i < g_pwr_cache_count; i++) {
        if (g_pwr_caches[i]->dev == dev) {
            pwr_gpu_cache *hit = g_pwr_caches[i];
            pthread_mutex_unlock(&g_pwr_cache_lock);
            return hit;
        }
    }
    if (g_pwr_cache_count >= 8u) {
        set_msg(msg, msz, "too many Metal devices for power shader cache");
        pthread_mutex_unlock(&g_pwr_cache_lock);
        return NULL;
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSString *src = [NSString stringWithFormat:@"%@%@%@", pwr_msl_part1(),
                                               pwr_msl_part2(),
                                               pwr_msl_part3()];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        pthread_mutex_unlock(&g_pwr_cache_lock);
        return NULL;
    }
    pwr_gpu_cache *c = (pwr_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msz, "out of memory for power shader cache");
        pthread_mutex_unlock(&g_pwr_cache_lock);
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;
    for (int i = 0; i < K_COUNT; i++) {
        id<MTLFunction> fn = [lib newFunctionWithName:@(k_pwr_names[i])];
        id<MTLComputePipelineState> pso = nil;
        if (fn != nil) {
            pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        }
        if (pso == nil) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "pipeline %s unavailable (fn=%d): %s",
                         k_pwr_names[i], fn != nil ? 1 : 0,
                         err ? err.localizedDescription.UTF8String : "none");
            }
            free_pwr_cache(c);
            pthread_mutex_unlock(&g_pwr_cache_lock);
            return NULL;
        }
        if (k_pwr_need_simd32[i] && pso.threadExecutionWidth != 32u) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "pipeline %s requires 32-wide simdgroups",
                         k_pwr_names[i]);
            }
            free_pwr_cache(c);
            pthread_mutex_unlock(&g_pwr_cache_lock);
            return NULL;
        }
        const NSUInteger req_tg =
            (i == K_FDLF_MMA_UPD || i == K_DCOPF_P_STEP || i == K_DCOPF_V_STEP ||
             i == K_FDLF_TG4_SOLVE || i == K_DCOPF_TG4_SOLVE ||
             i == K_DCOPF_TG_SOLVE || i == K_SWING_SG32)
                ? 128u
                : PWR_TG;
        if (pso.maxTotalThreadsPerThreadgroup < req_tg) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "pipeline %s max TG too small",
                         k_pwr_names[i]);
            }
            free_pwr_cache(c);
            pthread_mutex_unlock(&g_pwr_cache_lock);
            return NULL;
        }
        c->pso[i] = pso;
    }
    g_pwr_caches[g_pwr_cache_count++] = c;
    pthread_mutex_unlock(&g_pwr_cache_lock);
    return c;
}

// Per-slot MTLSharedEvent scratch pool (zero addCompletedHandler).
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
    SC_P_18,
    SC_P_19,
    SC_P_20,
    SC_P_21,
    SC_P_CNT
};

enum {
    SC_S_STATUS = 0,
    SC_S_DUMMY,
    SC_S_0,
    SC_S_1,
    SC_S_2,
    SC_S_3,
    SC_S_4,
    SC_S_5,
    SC_S_6,
    SC_S_CNT
};

@interface BmPowerScratch : NSObject {
@public
    id<MTLBuffer> _priv[SC_P_CNT];
    id<MTLBuffer> _sh[SC_S_CNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmPowerScratch
@end

static inline int scratch_add(uint64_t *tot, uint64_t bytes)
{
    if (bytes < 64ull) bytes = 64ull;
    if (bytes > (uint64_t)UINT32_MAX || *tot > PWR_MAX_SCRATCH_TOTAL - bytes) {
        return 0;
    }
    *tot += bytes;
    return 1;
}

static id<MTLBuffer> ensure_priv(BmPowerScratch *sc, id<MTLDevice> dev, int idx,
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

static id<MTLBuffer> ensure_sh(BmPowerScratch *sc, id<MTLDevice> dev, int idx,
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

@interface BmPowerScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmPowerScratch *> *_slots;
}
- (BmPowerScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmPowerScratch *)sc;
@end

@implementation BmPowerScratchPool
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
- (BmPowerScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmPowerScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmPowerScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmPowerScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0ull;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmPowerScratch *)sc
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

typedef struct pwr_hetero_tr {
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
} pwr_hetero_tr;

struct bm_gpu_power {
    bm_power_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    pwr_gpu_cache *cache;
    BmPowerScratch *sync_sc;
    BmPowerScratchPool *enc_pool;
    float user_split_frac;
    pwr_hetero_tr hetero[PWR_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_power_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static pwr_gpu_cache *lazy_cache_build(bm_gpu_power *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    pwr_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_power_build_lock);
    if (c->cache == NULL) {
        pwr_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    pwr_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_power_build_lock);
    return out;
}

static pwr_gpu_cache *lazy_cache_get(const bm_gpu_power *ctx_in)
{
    return lazy_cache_build((bm_gpu_power *)ctx_in, NULL, 0u);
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

static void hetero_reset_if_key(pwr_hetero_tr *tr, uint64_t key)
{
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = PWR_HETERO_INIT_FRAC;
    }
}

static int hetero_want_cal_wait(bm_gpu_power *ctx, uint32_t op, uint64_t key)
{
    if (ctx->user_split_frac > 0.0f) return 0;
    pwr_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    // Call 6 measures exact GPU/CPU split timestamps; call 7 runs wait_event_spin
    // for an apples-to-apples wall comparison against GPU-alone / CPU-alone!
    if (tr->calls == 6u) return 1;
    if ((tr->cpu_only || tr->gpu_only) && tr->calls >= tr->next_probe_call) {
        return 1;
    }
    if (tr->calls >= PWR_HETERO_CAL_CALLS &&
        (tr->calls & (PWR_HETERO_RECAL_CALLS - 1u)) == 0u) {
        return 1;
    }
    return 0;
}

// Returns: 0 = run split, 1 = run CPU-alone, 2 = run GPU-alone
static int hetero_select_path(bm_gpu_power *ctx, uint32_t op, uint64_t key,
                              double *frac_out)
{
    if (ctx->user_split_frac > 0.0f) {
        *frac_out = (double)ctx->user_split_frac;
        return 0;
    }
    pwr_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    if (tr->calls <= 3u) {
        *frac_out = 1.0;
        return 2;
    }
    if (tr->calls <= 5u) {
        *frac_out = 0.0;
        return 1;
    }
    if (tr->cpu_only) {
        if (tr->calls >= tr->next_probe_call) {
            *frac_out = tr->gpu_frac > PWR_HETERO_MIN_FRAC
                            ? tr->gpu_frac
                            : PWR_HETERO_INIT_FRAC;
            return 0;
        }
        *frac_out = 0.0;
        return 1;
    }
    if (tr->gpu_only) {
        if (tr->calls >= tr->next_probe_call) {
            *frac_out = tr->gpu_frac > PWR_HETERO_MIN_FRAC
                            ? tr->gpu_frac
                            : PWR_HETERO_INIT_FRAC;
            return 0;
        }
        *frac_out = 1.0;
        return 2;
    }
    if (tr->calls >= PWR_HETERO_CAL_CALLS) {
        const uint32_t rem = tr->calls & (PWR_HETERO_RECAL_CALLS - 1u);
        if (rem == 32u) {
            if (((tr->calls / PWR_HETERO_RECAL_CALLS) & 1u) == 0u) {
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

static void hetero_record_cpu_only(bm_gpu_power *ctx, uint32_t op, uint64_t key,
                                   double work, uint64_t cpu_ns)
{
    if (ctx->user_split_frac > 0.0f) return;
    pwr_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    if (tr->calls == 4u) {
        tr->calls++;
        return;
    }
    const double t = (double)(cpu_ns > 0ull ? cpu_ns : 1ull);
    if (tr->calls < PWR_HETERO_CAL_CALLS) {
        tr->cpu_alone_ns =
            (tr->cpu_alone_ns <= 0.0 || t < tr->cpu_alone_ns) ? t : tr->cpu_alone_ns;
    } else {
        tr->cpu_alone_ns =
            tr->cpu_alone_ns <= 0.0 ? t : (0.5 * tr->cpu_alone_ns + 0.5 * t);
    }
    tr->cpu_rate = work / tr->cpu_alone_ns;
    if (tr->calls == 5u && tr->gpu_alone_ns > 0.0) {
        double nf = tr->cpu_alone_ns / (tr->cpu_alone_ns + tr->gpu_alone_ns);
        if (nf < PWR_HETERO_MIN_FRAC) nf = PWR_HETERO_MIN_FRAC;
        if (nf > PWR_HETERO_MAX_FRAC) nf = PWR_HETERO_MAX_FRAC;
        tr->gpu_frac = nf;
    }
    tr->calls++;
}

static void hetero_record_gpu_only(bm_gpu_power *ctx, uint32_t op, uint64_t key,
                                   double work, uint64_t wall_ns)
{
    if (ctx->user_split_frac > 0.0f) return;
    pwr_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    if (tr->calls <= 1u) {
        tr->calls++;
        return;
    }
    const double t = (double)(wall_ns > 0ull ? wall_ns : 1ull);
    if (tr->calls < PWR_HETERO_CAL_CALLS) {
        tr->gpu_alone_ns =
            (tr->gpu_alone_ns <= 0.0 || t < tr->gpu_alone_ns) ? t : tr->gpu_alone_ns;
    } else {
        tr->gpu_alone_ns =
            tr->gpu_alone_ns <= 0.0 ? t : (0.5 * tr->gpu_alone_ns + 0.5 * t);
    }
    tr->gpu_rate = work / tr->gpu_alone_ns;
    tr->calls++;
}

static void hetero_record_split(bm_gpu_power *ctx, uint32_t op, uint64_t key,
                                double work, uint64_t split, uint64_t items,
                                uint64_t gpu_ns, uint64_t cpu_ns,
                                uint64_t wall_ns, int has_gpu_ts)
{
    if (ctx->user_split_frac > 0.0f) return;
    pwr_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    if (tr->calls == 0u) {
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
            : ((cr_new > tr->cpu_rate * PWR_HETERO_SNAP_RATIO ||
                tr->cpu_rate > cr_new * PWR_HETERO_SNAP_RATIO)
                   ? cr_new
                   : (1.0 - PWR_HETERO_RATE_WEIGHT) * tr->cpu_rate +
                         PWR_HETERO_RATE_WEIGHT * cr_new);
    tr->split_wall_ns =
        tr->split_wall_ns <= 0.0 ? w_t : (0.5 * tr->split_wall_ns + 0.5 * w_t);

    if (has_gpu_ts && gpu_ns > 0ull) {
        const double gr_new = w_g / (double)gpu_ns;
        tr->gpu_rate =
            tr->gpu_rate <= 0.0
                ? gr_new
                : ((gr_new > tr->gpu_rate * PWR_HETERO_SNAP_RATIO ||
                    tr->gpu_rate > gr_new * PWR_HETERO_SNAP_RATIO)
                       ? gr_new
                       : (1.0 - PWR_HETERO_RATE_WEIGHT) * tr->gpu_rate +
                             PWR_HETERO_RATE_WEIGHT * gr_new);
        if (w_t > c_t + 5e4 && w_t > (double)gpu_ns) {
            double oh = w_t - (double)gpu_ns;
            if (oh > (double)PWR_HETERO_OH_CAP_NS) {
                oh = (double)PWR_HETERO_OH_CAP_NS;
            }
            tr->gpu_oh_ns =
                tr->gpu_oh_ns <= 0.0 ? oh : (0.5 * tr->gpu_oh_ns + 0.5 * oh);
        }
    }

    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        const double num = work / tr->cpu_rate - tr->gpu_oh_ns;
        const double den = work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double nf = den > 0.0 ? num / den : PWR_HETERO_INIT_FRAC;
        if (nf > PWR_HETERO_MAX_FRAC) nf = PWR_HETERO_MAX_FRAC;
        if (nf >= PWR_HETERO_MIN_FRAC &&
            fabs(nf - tr->gpu_frac) > PWR_HETERO_HYSTERESIS) {
            tr->gpu_frac = nf;
        }
        if (tr->calls >= 7u) {
            const int want_cpu =
                (nf < PWR_HETERO_MIN_FRAC) ||
                (tr->cpu_alone_ns > 0.0 &&
                 w_t >= tr->cpu_alone_ns * PWR_HETERO_WALL_CREEP &&
                 (tr->gpu_alone_ns <= 0.0 ||
                  tr->cpu_alone_ns <= tr->gpu_alone_ns));
            const int want_gpu =
                !want_cpu && tr->gpu_alone_ns > 0.0 &&
                w_t >= tr->gpu_alone_ns * PWR_HETERO_WALL_CREEP;
            if (want_cpu) {
                tr->cpu_only = 1;
                tr->gpu_only = 0;
                tr->next_probe_call =
                    tr->calls + (PWR_HETERO_RECAL_CALLS << tr->probe_shift);
                if (tr->probe_shift < PWR_HETERO_PROBE_SHIFT_MAX) {
                    tr->probe_shift++;
                }
            } else if (want_gpu) {
                tr->gpu_only = 1;
                tr->cpu_only = 0;
                tr->next_probe_call =
                    tr->calls + (PWR_HETERO_RECAL_CALLS << tr->probe_shift);
                if (tr->probe_shift < PWR_HETERO_PROBE_SHIFT_MAX) {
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

bm_status bm_gpu_power_create(void *device, void *queue, bm_power_mode mode,
                              bm_gpu_power **out, char *message,
                              size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_power_create");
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
        BmPowerScratch *sc = [[BmPowerScratch alloc] init];
        BmPowerScratchPool *pool = [[BmPowerScratchPool alloc] init];
        if (ev == nil || sc == nil || pool == nil) {
            set_msg(message, message_size, "failed to allocate Metal scratch");
            return BM_ERR_METAL;
        }
        sc.doneEvent = [dev newSharedEvent];
        if (sc.doneEvent == nil) {
            set_msg(message, message_size, "failed to allocate scratch event");
            return BM_ERR_METAL;
        }
        bm_gpu_power *ctx = (bm_gpu_power *)calloc(1u, sizeof *ctx);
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
    if (mode != BM_POWER_CPU && mode != BM_POWER_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_power_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_power_free(bm_gpu_power *ctx)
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

bm_status bm_gpu_power_set_split(bm_gpu_power *ctx, float gpu_frac)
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

static bm_status wait_event_spin(bm_gpu_power *ctx, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + PWR_SPIN_TIMEOUT_NS;
    while (ctx->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_power *ctx, id<MTLCommandBuffer> cb,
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

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc, pwr_gpu_cache *c,
                         id<MTLBuffer> buf, size_t off, uint32_t n)
{
    if (n == 0u) return;
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&n length:sizeof n atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(n, PWR_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];
}

static void enc_summary(id<MTLComputeCommandEncoder> enc, pwr_gpu_cache *c,
                        id<MTLBuffer> dummy, id<MTLBuffer> a, size_t a_off,
                        id<MTLBuffer> b, size_t b_off, id<MTLBuffer> pri,
                        size_t pri_off, id<MTLBuffer> st_buf,
                        id<MTLBuffer> sum_out, size_t sum_off, pwr_sum_p sp)
{
    [enc setComputePipelineState:c->pso[K_SUMMARY]];
    [enc setBuffer:(a ? a : dummy) offset:(a ? a_off : 0u) atIndex:0];
    [enc setBuffer:(b ? b : dummy) offset:(b ? b_off : 0u) atIndex:1];
    [enc setBuffer:(pri ? pri : dummy) offset:(pri ? pri_off : 0u) atIndex:2];
    [enc setBuffer:st_buf offset:0u atIndex:3];
    [enc setBuffer:sum_out offset:sum_off atIndex:4];
    [enc setBytes:&sp length:sizeof sp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// Pillar 1: Sparse CSR Y_bus Assembly & Batched Kirchhoff Mismatch
// ---------------------------------------------------------------------------

typedef struct ybus_sc_b {
    id<MTLBuffer> st_buf, dummy, yg_sc, yb_sc, vrect_sc;
} ybus_sc_b;

static int ybus_prep_scratch(BmPowerScratch *sc, id<MTLDevice> dev,
                             const bm_power_ybus_desc *desc, uint32_t span,
                             int need_yg, int need_yb, ybus_sc_b *out)
{
    uint64_t tot = 0ull;
    const uint64_t y_b = (uint64_t)desc->nnz * 4ull;
    const uint64_t vr_b =
        desc->n_buses > 4096u ? (uint64_t)span * desc->n_buses * 8ull : 64ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        (need_yg && !scratch_add(&tot, y_b)) ||
        (need_yb && !scratch_add(&tot, y_b)) || !scratch_add(&tot, vr_b)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    out->yg_sc = need_yg ? ensure_priv(sc, dev, SC_P_0, y_b) : nil;
    out->yb_sc = need_yb ? ensure_priv(sc, dev, SC_P_1, y_b) : nil;
    out->vrect_sc = ensure_priv(sc, dev, SC_P_2, vr_b);
    return out->st_buf != nil && out->dummy != nil &&
           (!need_yg || out->yg_sc != nil) &&
           (!need_yb || out->yb_sc != nil) && out->vrect_sc != nil;
}

static void ybus_encode_core(
    id<MTLComputeCommandEncoder> enc, pwr_gpu_cache *c, const ybus_sc_b *sb,
    const bm_power_ybus_desc *desc, uint32_t s_lo, uint32_t s_hi, int do_val,
    id<MTLBuffer> br_b, size_t br_o, id<MTLBuffer> gs_b, size_t gs_o,
    id<MTLBuffer> bs_b, size_t bs_o, id<MTLBuffer> bt_b, size_t bt_o,
    id<MTLBuffer> rp_b, size_t rp_o, id<MTLBuffer> ci_b, size_t ci_o,
    id<MTLBuffer> vm_b, size_t vm_o, id<MTLBuffer> va_b, size_t va_o,
    id<MTLBuffer> ps_b, size_t ps_o, id<MTLBuffer> qs_b, size_t qs_o,
    id<MTLBuffer> ygo_b, size_t ygo_o, id<MTLBuffer> ybo_b, size_t ybo_o,
    id<MTLBuffer> pc_b, size_t pc_o, id<MTLBuffer> qc_b, size_t qc_o,
    id<MTLBuffer> dp_b, size_t dp_o, id<MTLBuffer> dq_b, size_t dq_o,
    id<MTLBuffer> mm_b, size_t mm_o, id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t span = s_hi - s_lo;
    uint32_t mask = 0u;
    if (gs_b != nil) mask |= 1u;
    if (bs_b != nil) mask |= 2u;
    pwr_ybus_p p = {desc->n_buses, desc->n_branches, desc->nnz,
                    desc->n_scenarios, s_lo, s_hi, mask, 0u};

    id<MTLBuffer> yg_use = ygo_b ? ygo_b : sb->yg_sc;
    size_t yg_off = ygo_b ? ygo_o : 0u;
    id<MTLBuffer> yb_use = ybo_b ? ybo_b : sb->yb_sc;
    size_t yb_off = ybo_b ? ybo_o : 0u;

    const uint32_t z_cnt = desc->nnz > 8u ? desc->nnz : 8u;
    [enc setComputePipelineState:c->pso[K_YBUS_ZERO]];
    [enc setBuffer:sb->st_buf offset:0u atIndex:0];
    [enc setBuffer:yg_use offset:yg_off atIndex:1];
    [enc setBuffer:yb_use offset:yb_off atIndex:2];
    [enc setBytes:&desc->nnz length:sizeof desc->nnz atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(z_cnt, PWR_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

    if (do_val) {
        const uint32_t vn =
            desc->n_buses > desc->n_branches ? desc->n_buses : desc->n_branches;
        [enc setComputePipelineState:c->pso[K_VAL_CSR_YBUS]];
        [enc setBuffer:br_b offset:br_o atIndex:0];
        [enc setBuffer:(gs_b ? gs_b : sb->dummy) offset:(gs_b ? gs_o : 0u) atIndex:1];
        [enc setBuffer:(bs_b ? bs_b : sb->dummy) offset:(bs_b ? bs_o : 0u) atIndex:2];
        [enc setBuffer:bt_b offset:bt_o atIndex:3];
        [enc setBuffer:rp_b offset:rp_o atIndex:4];
        [enc setBuffer:ci_b offset:ci_o atIndex:5];
        [enc setBuffer:sb->st_buf offset:0u atIndex:6];
        [enc setBytes:&p length:sizeof p atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(vn, PWR_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];
    }

    const uint32_t an =
        desc->n_buses > desc->n_branches ? desc->n_buses : desc->n_branches;
    [enc setComputePipelineState:c->pso[K_ASM_YBUS_ALL]];
    [enc setBuffer:br_b offset:br_o atIndex:0];
    [enc setBuffer:(gs_b ? gs_b : sb->dummy) offset:(gs_b ? gs_o : 0u) atIndex:1];
    [enc setBuffer:(bs_b ? bs_b : sb->dummy) offset:(bs_b ? bs_o : 0u) atIndex:2];
    [enc setBuffer:rp_b offset:rp_o atIndex:3];
    [enc setBuffer:ci_b offset:ci_o atIndex:4];
    [enc setBuffer:yg_use offset:yg_off atIndex:5];
    [enc setBuffer:yb_use offset:yb_off atIndex:6];
    [enc setBuffer:sb->st_buf offset:0u atIndex:7];
    [enc setBytes:&p length:sizeof p atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(an, PWR_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

    if (desc->n_buses <= 4096u) {
        [enc setComputePipelineState:c->pso[K_YBUS_MIS_TG]];
        [enc setBuffer:bt_b offset:bt_o atIndex:0];
        [enc setBuffer:rp_b offset:rp_o atIndex:1];
        [enc setBuffer:ci_b offset:ci_o atIndex:2];
        [enc setBuffer:yg_use offset:yg_off atIndex:3];
        [enc setBuffer:yb_use offset:yb_off atIndex:4];
        [enc setBuffer:vm_b offset:vm_o atIndex:5];
        [enc setBuffer:va_b offset:va_o atIndex:6];
        [enc setBuffer:ps_b offset:ps_o atIndex:7];
        [enc setBuffer:qs_b offset:qs_o atIndex:8];
        [enc setBuffer:pc_b offset:pc_o atIndex:9];
        [enc setBuffer:qc_b offset:qc_o atIndex:10];
        [enc setBuffer:dp_b offset:dp_o atIndex:11];
        [enc setBuffer:dq_b offset:dq_o atIndex:12];
        [enc setBuffer:mm_b offset:mm_o atIndex:13];
        [enc setBuffer:sb->st_buf offset:0u atIndex:14];
        [enc setBytes:&p length:sizeof p atIndex:15];
        const NSUInteger tg_bytes =
            ((NSUInteger)desc->n_buses * 8u + 15u) & ~(NSUInteger)15u;
        [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];
    } else {
        const uint32_t sn = span * desc->n_buses;
        [enc setComputePipelineState:c->pso[K_YBUS_RECT_LARGE]];
        [enc setBuffer:vm_b offset:vm_o atIndex:0];
        [enc setBuffer:va_b offset:va_o atIndex:1];
        [enc setBuffer:sb->vrect_sc offset:0u atIndex:2];
        [enc setBuffer:sb->st_buf offset:0u atIndex:3];
        [enc setBytes:&p length:sizeof p atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(sn, PWR_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_YBUS_MIS_LARGE]];
        [enc setBuffer:bt_b offset:bt_o atIndex:0];
        [enc setBuffer:rp_b offset:rp_o atIndex:1];
        [enc setBuffer:ci_b offset:ci_o atIndex:2];
        [enc setBuffer:yg_use offset:yg_off atIndex:3];
        [enc setBuffer:yb_use offset:yb_off atIndex:4];
        [enc setBuffer:sb->vrect_sc offset:0u atIndex:5];
        [enc setBuffer:ps_b offset:ps_o atIndex:6];
        [enc setBuffer:qs_b offset:qs_o atIndex:7];
        [enc setBuffer:pc_b offset:pc_o atIndex:8];
        [enc setBuffer:qc_b offset:qc_o atIndex:9];
        [enc setBuffer:dp_b offset:dp_o atIndex:10];
        [enc setBuffer:dq_b offset:dq_o atIndex:11];
        [enc setBuffer:mm_b offset:mm_o atIndex:12];
        [enc setBuffer:sb->st_buf offset:0u atIndex:13];
        [enc setBytes:&p length:sizeof p atIndex:14];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];
    }

    if (sum_b != nil) {
        pwr_sum_p sp = {desc->n_scenarios * desc->n_buses, desc->n_scenarios,
                        0u, 0u};
        enc_summary(enc, c, sb->dummy, dp_b, dp_o, dq_b, dq_o, mm_b, mm_o,
                    sb->st_buf, sum_b, sum_o, sp);
    }
}

bm_status bm_gpu_power_ybus_mismatch_f32_encode(
    bm_gpu_power *ctx, void *cb_ptr, const bm_power_ybus_desc *desc,
    void *br_ptr, size_t br_off, void *gs_ptr, size_t gs_off, void *bs_ptr,
    size_t bs_off, void *bt_ptr, size_t bt_off, void *rp_ptr, size_t rp_off,
    void *ci_ptr, size_t ci_off, void *vm_ptr, size_t vm_off, void *va_ptr,
    size_t va_off, void *ps_ptr, size_t ps_off, void *qs_ptr, size_t qs_off,
    void *ygo_ptr, size_t ygo_off, void *ybo_ptr, size_t ybo_off, void *pc_ptr,
    size_t pc_off, void *qc_ptr, size_t qc_off, void *dp_ptr, size_t dp_off,
    void *dq_ptr, size_t dq_off, void *mm_ptr, size_t mm_off, void *sum_ptr,
    size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_power_ybus_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> br_b = (__bridge id<MTLBuffer>)br_ptr;
        id<MTLBuffer> gs_b = (__bridge id<MTLBuffer>)gs_ptr;
        id<MTLBuffer> bs_b = (__bridge id<MTLBuffer>)bs_ptr;
        id<MTLBuffer> bt_b = (__bridge id<MTLBuffer>)bt_ptr;
        id<MTLBuffer> rp_b = (__bridge id<MTLBuffer>)rp_ptr;
        id<MTLBuffer> ci_b = (__bridge id<MTLBuffer>)ci_ptr;
        id<MTLBuffer> vm_b = (__bridge id<MTLBuffer>)vm_ptr;
        id<MTLBuffer> va_b = (__bridge id<MTLBuffer>)va_ptr;
        id<MTLBuffer> ps_b = (__bridge id<MTLBuffer>)ps_ptr;
        id<MTLBuffer> qs_b = (__bridge id<MTLBuffer>)qs_ptr;
        id<MTLBuffer> ygo_b = (__bridge id<MTLBuffer>)ygo_ptr;
        id<MTLBuffer> ybo_b = (__bridge id<MTLBuffer>)ybo_ptr;
        id<MTLBuffer> pc_b = (__bridge id<MTLBuffer>)pc_ptr;
        id<MTLBuffer> qc_b = (__bridge id<MTLBuffer>)qc_ptr;
        id<MTLBuffer> dp_b = (__bridge id<MTLBuffer>)dp_ptr;
        id<MTLBuffer> dq_b = (__bridge id<MTLBuffer>)dq_ptr;
        id<MTLBuffer> mm_b = (__bridge id<MTLBuffer>)mm_ptr;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t nb = desc->n_buses;
        const uint64_t bn4 = (uint64_t)desc->n_scenarios * nb * 4ull;
        const uint64_t nnz4 = (uint64_t)desc->nnz * 4ull;
        const uint64_t br_sz =
            (uint64_t)desc->n_branches * sizeof(bm_power_branch);
        if (!check_range(br_b, ctx->dev, br_off, br_sz) ||
            (gs_b && !check_range(gs_b, ctx->dev, gs_off, nb * 4ull)) ||
            (bs_b && !check_range(bs_b, ctx->dev, bs_off, nb * 4ull)) ||
            !check_range(bt_b, ctx->dev, bt_off, nb * 4ull) ||
            !check_range(rp_b, ctx->dev, rp_off, (nb + 1ull) * 4ull) ||
            !check_range(ci_b, ctx->dev, ci_off, nnz4) ||
            !check_range(vm_b, ctx->dev, vm_off, bn4) ||
            !check_range(va_b, ctx->dev, va_off, bn4) ||
            !check_range(ps_b, ctx->dev, ps_off, bn4) ||
            !check_range(qs_b, ctx->dev, qs_off, bn4) ||
            (ygo_b && !check_range(ygo_b, ctx->dev, ygo_off, nnz4)) ||
            (ybo_b && !check_range(ybo_b, ctx->dev, ybo_off, nnz4)) ||
            !check_range(pc_b, ctx->dev, pc_off, bn4) ||
            !check_range(qc_b, ctx->dev, qc_off, bn4) ||
            !check_range(dp_b, ctx->dev, dp_off, bn4) ||
            !check_range(dq_b, ctx->dev, dq_off, bn4) ||
            !check_range(mm_b, ctx->dev, mm_off, (uint64_t)desc->n_scenarios * 4ull) ||
            (sum_b && !check_range(sum_b, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const pwr_mtl_range outs[] = {
            {ygo_b, ygo_off, ygo_b ? nnz4 : 0ull},
            {ybo_b, ybo_off, ybo_b ? nnz4 : 0ull},
            {pc_b, pc_off, bn4},
            {qc_b, qc_off, bn4},
            {dp_b, dp_off, bn4},
            {dq_b, dq_off, bn4},
            {mm_b, mm_off, (uint64_t)desc->n_scenarios * 4ull},
            {sum_b, sum_off, sum_b ? 16ull : 0ull},
        };
        const pwr_mtl_range ins[] = {
            {br_b, br_off, br_sz},
            {gs_b, gs_off, gs_b ? nb * 4ull : 0ull},
            {bs_b, bs_off, bs_b ? nb * 4ull : 0ull},
            {bt_b, bt_off, nb * 4ull},
            {rp_b, rp_off, (nb + 1ull) * 4ull},
            {ci_b, ci_off, nnz4},
            {vm_b, vm_off, bn4},
            {va_b, va_off, bn4},
            {ps_b, ps_off, bn4},
            {qs_b, qs_off, bn4},
        };
        if (check_mtl_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                               sizeof ins / sizeof ins[0])) {
            return BM_ERR_ARG;
        }
        // Pre-encoder scratch reservation atomicity.
        BmPowerScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        ybus_sc_b sb;
        if (!ybus_prep_scratch(sc, ctx->dev, desc, desc->n_scenarios,
                               ygo_b == nil, ybo_b == nil, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        ybus_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_scenarios, 1,
                         br_b, br_off, gs_b, gs_off, bs_b, bs_off, bt_b, bt_off,
                         rp_b, rp_off, ci_b, ci_off, vm_b, vm_off, va_b, va_off,
                         ps_b, ps_off, qs_b, qs_off, ygo_b, ygo_off, ybo_b,
                         ybo_off, pc_b, pc_off, qc_b, qc_off, dp_b, dp_off,
                         dq_b, dq_off, mm_b, mm_off, sum_b, sum_off);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_power_ybus_mismatch_f32(
    bm_gpu_power *ctx, const bm_power_ybus_desc *desc, void *br_ptr,
    void *gs_ptr, void *bs_ptr, void *bt_ptr, void *rp_ptr, void *ci_ptr,
    void *vm_ptr, void *va_ptr, void *ps_ptr, void *qs_ptr, void *ygo_ptr,
    void *ybo_ptr, void *pc_ptr, void *qc_ptr, void *dp_ptr, void *dq_ptr,
    void *mm_ptr, const bm_power_params *params, bm_power_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_power_ybus_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_power_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> br_b = (__bridge id<MTLBuffer>)br_ptr;
        id<MTLBuffer> gs_b = (__bridge id<MTLBuffer>)gs_ptr;
        id<MTLBuffer> bs_b = (__bridge id<MTLBuffer>)bs_ptr;
        id<MTLBuffer> bt_b = (__bridge id<MTLBuffer>)bt_ptr;
        id<MTLBuffer> rp_b = (__bridge id<MTLBuffer>)rp_ptr;
        id<MTLBuffer> ci_b = (__bridge id<MTLBuffer>)ci_ptr;
        id<MTLBuffer> vm_b = (__bridge id<MTLBuffer>)vm_ptr;
        id<MTLBuffer> va_b = (__bridge id<MTLBuffer>)va_ptr;
        id<MTLBuffer> ps_b = (__bridge id<MTLBuffer>)ps_ptr;
        id<MTLBuffer> qs_b = (__bridge id<MTLBuffer>)qs_ptr;
        id<MTLBuffer> ygo_b = (__bridge id<MTLBuffer>)ygo_ptr;
        id<MTLBuffer> ybo_b = (__bridge id<MTLBuffer>)ybo_ptr;
        id<MTLBuffer> pc_b = (__bridge id<MTLBuffer>)pc_ptr;
        id<MTLBuffer> qc_b = (__bridge id<MTLBuffer>)qc_ptr;
        id<MTLBuffer> dp_b = (__bridge id<MTLBuffer>)dp_ptr;
        id<MTLBuffer> dq_b = (__bridge id<MTLBuffer>)dq_ptr;
        id<MTLBuffer> mm_b = (__bridge id<MTLBuffer>)mm_ptr;

        const uint64_t nb = desc->n_buses;
        const uint64_t bn4 = (uint64_t)desc->n_scenarios * nb * 4ull;
        const uint64_t nnz4 = (uint64_t)desc->nnz * 4ull;
        const uint64_t br_sz =
            (uint64_t)desc->n_branches * sizeof(bm_power_branch);
        if (!check_range(br_b, ctx->dev, 0u, br_sz) ||
            (gs_b && !check_range(gs_b, ctx->dev, 0u, nb * 4ull)) ||
            (bs_b && !check_range(bs_b, ctx->dev, 0u, nb * 4ull)) ||
            !check_range(bt_b, ctx->dev, 0u, nb * 4ull) ||
            !check_range(rp_b, ctx->dev, 0u, (nb + 1ull) * 4ull) ||
            !check_range(ci_b, ctx->dev, 0u, nnz4) ||
            !check_range(vm_b, ctx->dev, 0u, bn4) ||
            !check_range(va_b, ctx->dev, 0u, bn4) ||
            !check_range(ps_b, ctx->dev, 0u, bn4) ||
            !check_range(qs_b, ctx->dev, 0u, bn4) ||
            (ygo_b && !check_range(ygo_b, ctx->dev, 0u, nnz4)) ||
            (ybo_b && !check_range(ybo_b, ctx->dev, 0u, nnz4)) ||
            !check_range(pc_b, ctx->dev, 0u, bn4) ||
            !check_range(qc_b, ctx->dev, 0u, bn4) ||
            !check_range(dp_b, ctx->dev, 0u, bn4) ||
            !check_range(dq_b, ctx->dev, 0u, bn4) ||
            !check_range(mm_b, ctx->dev, 0u, (uint64_t)desc->n_scenarios * 4ull)) {
            return BM_ERR_ARG;
        }
        const pwr_mtl_range outs[] = {
            {ygo_b, 0u, ygo_b ? nnz4 : 0ull},
            {ybo_b, 0u, ybo_b ? nnz4 : 0ull},
            {pc_b, 0u, bn4},  {qc_b, 0u, bn4}, {dp_b, 0u, bn4},
            {dq_b, 0u, bn4},  {mm_b, 0u, (uint64_t)desc->n_scenarios * 4ull},
        };
        const pwr_mtl_range ins[] = {
            {br_b, 0u, br_sz},
            {gs_b, 0u, gs_b ? nb * 4ull : 0ull},
            {bs_b, 0u, bs_b ? nb * 4ull : 0ull},
            {bt_b, 0u, nb * 4ull},
            {rp_b, 0u, (nb + 1ull) * 4ull},
            {ci_b, 0u, nnz4},
            {vm_b, 0u, bn4},  {va_b, 0u, bn4}, {ps_b, 0u, bn4},
            {qs_b, 0u, bn4},
        };
        if (check_mtl_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                               sizeof ins / sizeof ins[0])) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(br_b) || is_private_buf(gs_b) ||
            is_private_buf(bs_b) || is_private_buf(bt_b) ||
            is_private_buf(rp_b) || is_private_buf(ci_b) ||
            is_private_buf(vm_b) || is_private_buf(va_b) ||
            is_private_buf(ps_b) || is_private_buf(qs_b) ||
            is_private_buf(ygo_b) || is_private_buf(ybo_b) ||
            is_private_buf(pc_b) || is_private_buf(qc_b) ||
            is_private_buf(dp_b) || is_private_buf(dq_b) ||
            is_private_buf(mm_b);
        if ((ctx->mode == BM_POWER_CPU || ctx->mode == BM_POWER_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        if (ctx->mode == BM_POWER_CPU) {
            return bm_cpu_power_ybus_mismatch_f32(
                desc, (const bm_power_branch *)br_b.contents,
                gs_b ? (const float *)gs_b.contents : NULL,
                bs_b ? (const float *)bs_b.contents : NULL,
                (const uint32_t *)bt_b.contents, (const uint32_t *)rp_b.contents,
                (const uint32_t *)ci_b.contents, (const float *)vm_b.contents,
                (const float *)va_b.contents, (const float *)ps_b.contents,
                (const float *)qs_b.contents,
                ygo_b ? (float *)ygo_b.contents : NULL,
                ybo_b ? (float *)ybo_b.contents : NULL, (float *)pc_b.contents,
                (float *)qc_b.contents, (float *)dp_b.contents,
                (float *)dq_b.contents, (float *)mm_b.contents, params, info);
        }

        // Whole-machine HETERO or AUTO (on large shared batches).
        const int try_hetero =
            !any_priv &&
            (ctx->mode == BM_POWER_HETERO ||
             (ctx->mode == BM_POWER_AUTO && desc->n_scenarios >= 64u &&
              (uint64_t)desc->n_scenarios * nb >= 65536ull));
        if (try_hetero) {
            const uint64_t key =
                mix_key(desc->n_scenarios, desc->n_buses, desc->nnz,
                        params ? params->threads : 0u);
            const double work = (double)desc->n_scenarios * (double)desc->nnz;
            pthread_mutex_lock(&ctx->lock);
            double frac = 0.0;
            const int path =
                hetero_select_path(ctx, PWR_OP_YBUS, key, &frac);
            const int cal_wait =
                hetero_want_cal_wait(ctx, PWR_OP_YBUS, key);
            const uint64_t g_items =
                (path == 0) ? choose_gpu_items(desc->n_scenarios, frac, 32ull)
                            : 0ull;
            if (path == 1) {
                pthread_mutex_unlock(&ctx->lock);
                const uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_power_ybus_mismatch_f32(
                    desc, (const bm_power_branch *)br_b.contents,
                    gs_b ? (const float *)gs_b.contents : NULL,
                    bs_b ? (const float *)bs_b.contents : NULL,
                    (const uint32_t *)bt_b.contents,
                    (const uint32_t *)rp_b.contents,
                    (const uint32_t *)ci_b.contents,
                    (const float *)vm_b.contents, (const float *)va_b.contents,
                    (const float *)ps_b.contents, (const float *)qs_b.contents,
                    ygo_b ? (float *)ygo_b.contents : NULL,
                    ybo_b ? (float *)ybo_b.contents : NULL,
                    (float *)pc_b.contents, (float *)qc_b.contents,
                    (float *)dp_b.contents, (float *)dq_b.contents,
                    (float *)mm_b.contents, params, info);
                const uint64_t dt = bm_cpu_now_ns() - t0;
                if (st == BM_OK) {
                    pthread_mutex_lock(&ctx->lock);
                    hetero_record_cpu_only(ctx, PWR_OP_YBUS, key, work, dt);
                    pthread_mutex_unlock(&ctx->lock);
                }
                return st;
            }
            if (path == 0 && g_items > 0ull && g_items < desc->n_scenarios) {
                const uint64_t tw0 = bm_cpu_now_ns();
                const uint32_t split = (uint32_t)g_items;
                // O(N + M + nnz) topology pre-validation; per-scenario vm/va/ps/qs
                // validation is fused into GPU & CPU workers in a single pass!
                st = bm_power_validate_ybus_topo(
                    desc, (const bm_power_branch *)br_b.contents,
                    gs_b ? (const float *)gs_b.contents : NULL,
                    bs_b ? (const float *)bs_b.contents : NULL,
                    (const uint32_t *)bt_b.contents,
                    (const uint32_t *)rp_b.contents,
                    (const uint32_t *)ci_b.contents);
                if (st != BM_OK) {
                    if (st == BM_ERR_RANGE) {
                        const uint32_t nt = resolve_threads(
                            params, (uint64_t)desc->n_scenarios * nb * 8ull);
                        st = merge_err(
                            st, bm_power_scan_ybus_nonfin(
                                    desc, (const float *)vm_b.contents,
                                    (const float *)va_b.contents,
                                    (const float *)ps_b.contents,
                                    (const float *)qs_b.contents, nt));
                    }
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                ybus_sc_b sb;
                if (!ybus_prep_scratch(ctx->sync_sc, ctx->dev, desc, split,
                                       ygo_b == nil, ybo_b == nil, &sb)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                float *cpu_yg = (float *)malloc((size_t)desc->nnz * sizeof(float));
                float *cpu_yb = (float *)malloc((size_t)desc->nnz * sizeof(float));
                if (!cpu_yg || !cpu_yb) {
                    free(cpu_yg); free(cpu_yb);
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb ? [cb computeCommandEncoder] : nil;
                if (enc == nil) {
                    free(cpu_yg); free(cpu_yb);
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                ybus_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, split, 0, br_b,
                                 0u, gs_b, 0u, bs_b, 0u, bt_b, 0u, rp_b, 0u,
                                 ci_b, 0u, vm_b, 0u, va_b, 0u, ps_b, 0u, qs_b,
                                 0u, ygo_b, 0u, ybo_b, 0u, pc_b, 0u, qc_b, 0u,
                                 dp_b, 0u, dq_b, 0u, mm_b, 0u, nil, 0u);
                [enc endEncoding];
                const int need_ts = (info != NULL) || cal_wait;
                uint64_t sig = 0ull;
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];

                // Concurrent 10-core NEON CPU on scenarios [split, B).
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_power_assemble_ybus_cpu(
                    desc->n_buses, desc->n_branches, desc->nnz,
                    (const bm_power_branch *)br_b.contents,
                    gs_b ? (const float *)gs_b.contents : NULL,
                    bs_b ? (const float *)bs_b.contents : NULL,
                    (const uint32_t *)rp_b.contents,
                    (const uint32_t *)ci_b.contents, cpu_yg, cpu_yb);
                if (cst == BM_OK) {
                    const uint32_t nt = resolve_threads(
                        params, (uint64_t)(desc->n_scenarios - split) * nb * 32ull);
                    cst = bm_power_cpu_ybus_range(
                        desc->n_buses, split, desc->n_scenarios,
                        (const uint32_t *)bt_b.contents,
                        (const uint32_t *)rp_b.contents,
                        (const uint32_t *)ci_b.contents, cpu_yg, cpu_yb,
                        (const float *)vm_b.contents,
                        (const float *)va_b.contents,
                        (const float *)ps_b.contents,
                        (const float *)qs_b.contents, (float *)pc_b.contents,
                        (float *)qc_b.contents, (float *)dp_b.contents,
                        (float *)dq_b.contents, (float *)mm_b.contents, nt);
                }
                const uint64_t cpu_ns = bm_cpu_now_ns() - tc0;
                free(cpu_yg);
                free(cpu_yb);

                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        const CFTimeInterval gs = cb.GPUStartTime,
                                             ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst != BM_OK) [cb waitUntilCompleted];
                    else if (cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
                if (gst == BM_OK) {
                    gst = flags_status(*(const uint32_t *)sb.st_buf.contents);
                }
                st = merge_err(gst, cst);
                if (st == BM_OK) {
                    hetero_record_split(ctx, PWR_OP_YBUS, key, work, split,
                                        desc->n_scenarios, (uint64_t)gpu_ns,
                                        cpu_ns, wall_ns, need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (st != BM_OK) return st;
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = desc->n_scenarios - split;
                    info->gpu_ns = gpu_ns;
                    host_pair_stats((const float *)dp_b.contents,
                                    (const float *)dq_b.contents,
                                    (size_t)desc->n_scenarios * desc->n_buses,
                                    &info->output_rms, &info->output_peak);
                    double mm = 0.0;
                    const float *mmp = (const float *)mm_b.contents;
                    for (uint32_t s = 0u; s < desc->n_scenarios; s++) {
                        if ((double)mmp[s] > mm) mm = (double)mmp[s];
                    }
                    info->max_mismatch = mm;
                }
                return BM_OK;
            }
            // Fall through to GPU-alone (and record gpu_alone if path == 2).
            const uint64_t tw0 = bm_cpu_now_ns();
            ybus_sc_b sb;
            if (!ybus_prep_scratch(ctx->sync_sc, ctx->dev, desc,
                                   desc->n_scenarios, ygo_b == nil,
                                   ybo_b == nil, &sb)) {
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
            ybus_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_scenarios,
                             1, br_b, 0u, gs_b, 0u, bs_b, 0u, bt_b, 0u, rp_b,
                             0u, ci_b, 0u, vm_b, 0u, va_b, 0u, ps_b, 0u, qs_b,
                             0u, ygo_b, 0u, ybo_b, 0u, pc_b, 0u, qc_b, 0u, dp_b,
                             0u, dq_b, 0u, mm_b, 0u, nil, 0u);
            [enc endEncoding];
            double gpu_ns = 0.0;
            st = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            if (st == BM_OK) {
                st = flags_status(*(const uint32_t *)sb.st_buf.contents);
            }
            if (st == BM_OK && path == 2) {
                hetero_record_gpu_only(ctx, PWR_OP_YBUS, key, work, wall_ns);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st != BM_OK) return st;
            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = desc->n_scenarios;
                info->gpu_ns = gpu_ns;
                host_pair_stats((const float *)dp_b.contents,
                                (const float *)dq_b.contents,
                                (size_t)desc->n_scenarios * desc->n_buses,
                                &info->output_rms, &info->output_peak);
                double mm = 0.0;
                const float *mmp = (const float *)mm_b.contents;
                for (uint32_t s = 0u; s < desc->n_scenarios; s++) {
                    if ((double)mmp[s] > mm) mm = (double)mmp[s];
                }
                info->max_mismatch = mm;
            }
            return BM_OK;
        }

        // Pure GPU / AUTO (including Private buffers).
        pthread_mutex_lock(&ctx->lock);
        ybus_sc_b sb;
        if (!ybus_prep_scratch(ctx->sync_sc, ctx->dev, desc, desc->n_scenarios,
                               ygo_b == nil, ybo_b == nil, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        ybus_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_scenarios, 1,
                         br_b, 0u, gs_b, 0u, bs_b, 0u, bt_b, 0u, rp_b, 0u, ci_b,
                         0u, vm_b, 0u, va_b, 0u, ps_b, 0u, qs_b, 0u, ygo_b, 0u,
                         ybo_b, 0u, pc_b, 0u, qc_b, 0u, dp_b, 0u, dq_b, 0u,
                         mm_b, 0u, nil, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
        if (st == BM_OK) {
            st = flags_status(*(const uint32_t *)sb.st_buf.contents);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = desc->n_scenarios;
            info->gpu_ns = gpu_ns;
            if (!any_priv) {
                host_pair_stats((const float *)dp_b.contents,
                                (const float *)dq_b.contents,
                                (size_t)desc->n_scenarios * desc->n_buses,
                                &info->output_rms, &info->output_peak);
                double mm = 0.0;
                const float *mmp = (const float *)mm_b.contents;
                for (uint32_t s = 0u; s < desc->n_scenarios; s++) {
                    if ((double)mmp[s] > mm) mm = (double)mmp[s];
                }
                info->max_mismatch = mm;
            }
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 2: Polar Newton-Raphson & Stott-Alsac FDLF (XB/BX) AC Power Flow
// ---------------------------------------------------------------------------

typedef struct acpf_sc_b {
    id<MTLBuffer> st_buf, dummy, yg, yb;
    id<MTLBuffer> p_map, q_map, meta, bp, bpp, bp_inv, bpp_inv;
    id<MTLBuffer> rhs_p, rhs_q, act_cnt, ind_p, ind_m, jac_pool;
} acpf_sc_b;

static int acpf_use_fast_fdlf(const bm_power_acpf_desc *desc)
{
    return desc->algo != BM_POWER_ACPF_NR &&
           (desc->flags & BM_POWER_ACPF_ENFORCE_QLIM) == 0u;
}

static int acpf_prep_host_scratch(BmPowerScratch *sc, id<MTLDevice> dev,
                                  const bm_power_acpf_desc *desc, acpf_sc_b *out)
{
    *out = (acpf_sc_b){0};
    uint64_t tot = 0ull;
    const uint64_t y_b = (uint64_t)desc->nnz * 4ull;
    const uint64_t n = desc->n_buses;
    const uint64_t nn4 = n * n * 4ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, y_b) || !scratch_add(&tot, y_b) ||
        !scratch_add(&tot, n * 4ull) || !scratch_add(&tot, n * 4ull) ||
        !scratch_add(&tot, 64ull) || !scratch_add(&tot, nn4) ||
        !scratch_add(&tot, nn4)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    out->yg = ensure_sh(sc, dev, SC_S_0, y_b);
    out->yb = ensure_sh(sc, dev, SC_S_1, y_b);
    out->p_map = ensure_sh(sc, dev, SC_S_2, n * 4ull);
    out->q_map = ensure_sh(sc, dev, SC_S_3, n * 4ull);
    out->meta = ensure_sh(sc, dev, SC_S_4, 64ull);
    out->bp_inv = ensure_sh(sc, dev, SC_S_5, nn4);
    out->bpp_inv = ensure_sh(sc, dev, SC_S_6, nn4);
    return out->st_buf && out->dummy && out->yg && out->yb && out->p_map &&
           out->q_map && out->meta && out->bp_inv && out->bpp_inv;
}

static void acpf_encode_host_tg(
    id<MTLComputeCommandEncoder> enc, pwr_gpu_cache *c, const acpf_sc_b *sb,
    const bm_power_acpf_desc *desc, uint32_t s_lo, uint32_t s_hi,
    id<MTLBuffer> bt_b, id<MTLBuffer> rp_b, id<MTLBuffer> ci_b,
    id<MTLBuffer> vm0_b, id<MTLBuffer> va0_b, id<MTLBuffer> ps_b,
    id<MTLBuffer> qs_b, id<MTLBuffer> vmo_b, id<MTLBuffer> vao_b,
    id<MTLBuffer> pco_b, id<MTLBuffer> qco_b, id<MTLBuffer> mmo_b,
    id<MTLBuffer> ito_b, id<MTLBuffer> cvo_b, id<MTLBuffer> bto_b)
{
    const uint32_t span = s_hi - s_lo;
    uint32_t amask = bto_b != nil ? 8u : 0u;
    pwr_acpf_p ap = {desc->n_buses, desc->n_branches, desc->nnz,
                     desc->n_scenarios, s_lo, s_hi, (uint32_t)desc->algo,
                     desc->max_iters, desc->tol, desc->min_v, desc->max_v,
                     amask, 0u, 1u, 0u, 0u};
    *(uint32_t *)sb->st_buf.contents = 0u;
    const int use4 = (desc->n_buses <= 128u && span >= 4u);
    const uint32_t tg_bus =
        desc->n_buses <= 32u ? 32u
        : (desc->n_buses <= 64u ? 64u
           : (desc->n_buses <= 128u ? 128u : PWR_TG));
    [enc setComputePipelineState:c->pso[use4 ? K_FDLF_TG4_SOLVE : K_FDLF_TG_SOLVE]];
    [enc setBuffer:bt_b offset:0u atIndex:0];
    [enc setBuffer:rp_b offset:0u atIndex:1];
    [enc setBuffer:ci_b offset:0u atIndex:2];
    [enc setBuffer:sb->yg offset:0u atIndex:3];
    [enc setBuffer:sb->yb offset:0u atIndex:4];
    [enc setBuffer:sb->p_map offset:0u atIndex:5];
    [enc setBuffer:sb->q_map offset:0u atIndex:6];
    [enc setBuffer:sb->meta offset:0u atIndex:7];
    [enc setBuffer:sb->bp_inv offset:0u atIndex:8];
    [enc setBuffer:sb->bpp_inv offset:0u atIndex:9];
    [enc setBuffer:vm0_b offset:0u atIndex:10];
    [enc setBuffer:va0_b offset:0u atIndex:11];
    [enc setBuffer:ps_b offset:0u atIndex:12];
    [enc setBuffer:qs_b offset:0u atIndex:13];
    [enc setBuffer:vmo_b offset:0u atIndex:14];
    [enc setBuffer:vao_b offset:0u atIndex:15];
    [enc setBuffer:pco_b offset:0u atIndex:16];
    [enc setBuffer:qco_b offset:0u atIndex:17];
    [enc setBuffer:mmo_b offset:0u atIndex:18];
    [enc setBuffer:ito_b offset:0u atIndex:19];
    [enc setBuffer:cvo_b offset:0u atIndex:20];
    [enc setBuffer:(bto_b ? bto_b : sb->dummy) offset:0u atIndex:21];
    [enc setBuffer:sb->st_buf offset:0u atIndex:22];
    [enc setBytes:&ap length:sizeof ap atIndex:23];
    [enc dispatchThreadgroups:MTLSizeMake(use4 ? div_up_u32(span, 4u) : span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_bus, 1u, 1u)];
}

static int acpf_prep_scratch(BmPowerScratch *sc, id<MTLDevice> dev,
                             const bm_power_acpf_desc *desc, uint32_t span,
                             acpf_sc_b *out)
{
    *out = (acpf_sc_b){0};
    uint64_t tot = 0ull;
    const uint64_t y_b = (uint64_t)desc->nnz * 4ull;
    const uint64_t n = desc->n_buses;
    const int fast = acpf_use_fast_fdlf(desc);
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, y_b) || !scratch_add(&tot, y_b)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    out->yg = ensure_priv(sc, dev, SC_P_0, y_b);
    out->yb = ensure_priv(sc, dev, SC_P_1, y_b);
    if (!out->st_buf || !out->dummy || !out->yg || !out->yb) return 0;

    if (fast) {
        const uint64_t nn4 = n * n * 4ull;
        const int use_tg = (n <= 256u);
        if (use_tg) {
            if (!scratch_add(&tot, n * 4ull) || !scratch_add(&tot, n * 4ull) ||
                !scratch_add(&tot, 64ull) || !scratch_add(&tot, nn4) ||
                !scratch_add(&tot, nn4) || !scratch_add(&tot, nn4) ||
                !scratch_add(&tot, nn4)) {
                return 0;
            }
            out->p_map = ensure_priv(sc, dev, SC_P_2, n * 4ull);
            out->q_map = ensure_priv(sc, dev, SC_P_3, n * 4ull);
            out->meta = ensure_priv(sc, dev, SC_P_4, 64ull);
            out->bp = ensure_priv(sc, dev, SC_P_5, nn4);
            out->bpp = ensure_priv(sc, dev, SC_P_6, nn4);
            out->bp_inv = ensure_priv(sc, dev, SC_P_7, nn4);
            out->bpp_inv = ensure_priv(sc, dev, SC_P_8, nn4);
            return out->p_map && out->q_map && out->meta && out->bp &&
                   out->bpp && out->bp_inv && out->bpp_inv;
        }
        const uint64_t sn4 = (uint64_t)span * n * 4ull;
        if (!scratch_add(&tot, n * 4ull) || !scratch_add(&tot, n * 4ull) ||
            !scratch_add(&tot, 64ull) || !scratch_add(&tot, nn4) ||
            !scratch_add(&tot, nn4) || !scratch_add(&tot, nn4) ||
            !scratch_add(&tot, nn4) || !scratch_add(&tot, sn4) ||
            !scratch_add(&tot, sn4) || !scratch_add(&tot, 64ull) ||
            !scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull)) {
            return 0;
        }
        out->p_map = ensure_priv(sc, dev, SC_P_2, n * 4ull);
        out->q_map = ensure_priv(sc, dev, SC_P_3, n * 4ull);
        out->meta = ensure_priv(sc, dev, SC_P_4, 64ull);
        out->bp = ensure_priv(sc, dev, SC_P_5, nn4);
        out->bpp = ensure_priv(sc, dev, SC_P_6, nn4);
        out->bp_inv = ensure_priv(sc, dev, SC_P_7, nn4);
        out->bpp_inv = ensure_priv(sc, dev, SC_P_8, nn4);
        out->rhs_p = ensure_priv(sc, dev, SC_P_9, sn4);
        out->rhs_q = ensure_priv(sc, dev, SC_P_10, sn4);
        out->act_cnt = ensure_priv(sc, dev, SC_P_11, 64ull);
        out->ind_p = ensure_priv(sc, dev, SC_P_12, 64ull);
        out->ind_m = ensure_priv(sc, dev, SC_P_13, 64ull);
        return out->p_map && out->q_map && out->meta && out->bp && out->bpp &&
               out->bp_inv && out->bpp_inv && out->rhs_p && out->rhs_q &&
               out->act_cnt && out->ind_p && out->ind_m;
    } else {
        const uint32_t slots = span < PWR_NR_MAX_SLOTS ? span : PWR_NR_MAX_SLOTS;
        const uint64_t ndof = desc->algo == BM_POWER_ACPF_NR ? (2ull * n) : n;
        const uint64_t jac_b = (uint64_t)slots * ndof * ndof * 4ull;
        if (!scratch_add(&tot, jac_b)) return 0;
        out->jac_pool = ensure_priv(sc, dev, SC_P_2, jac_b);
        return out->jac_pool != nil;
    }
}

static void acpf_encode_core(
    id<MTLComputeCommandEncoder> enc, pwr_gpu_cache *c, const acpf_sc_b *sb,
    const bm_power_acpf_desc *desc, uint32_t s_lo, uint32_t s_hi, int do_val,
    id<MTLBuffer> br_b, size_t br_o, id<MTLBuffer> gs_b, size_t gs_o,
    id<MTLBuffer> bs_b, size_t bs_o, id<MTLBuffer> bt_b, size_t bt_o,
    id<MTLBuffer> rp_b, size_t rp_o, id<MTLBuffer> ci_b, size_t ci_o,
    id<MTLBuffer> vm0_b, size_t vm0_o, id<MTLBuffer> va0_b, size_t va0_o,
    id<MTLBuffer> ps_b, size_t ps_o, id<MTLBuffer> qs_b, size_t qs_o,
    id<MTLBuffer> qmn_b, size_t qmn_o, id<MTLBuffer> qmx_b, size_t qmx_o,
    id<MTLBuffer> vmo_b, size_t vmo_o, id<MTLBuffer> vao_b, size_t vao_o,
    id<MTLBuffer> pco_b, size_t pco_o, id<MTLBuffer> qco_b, size_t qco_o,
    id<MTLBuffer> mmo_b, size_t mmo_o, id<MTLBuffer> ito_b, size_t ito_o,
    id<MTLBuffer> cvo_b, size_t cvo_o, id<MTLBuffer> bto_b, size_t bto_o,
    id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t span = s_hi - s_lo;
    uint32_t ymask = 4u; // require_slack + vm > 0
    if (gs_b != nil) ymask |= 1u;
    if (bs_b != nil) ymask |= 2u;
    pwr_ybus_p yp = {desc->n_buses, desc->n_branches, desc->nnz,
                     desc->n_scenarios, s_lo, s_hi, ymask, 0u};

    uint32_t amask = 0u;
    if (gs_b != nil) amask |= 1u;
    if (bs_b != nil) amask |= 2u;
    if ((desc->flags & BM_POWER_ACPF_ENFORCE_QLIM) != 0u) amask |= 4u;
    if (bto_b != nil) amask |= 8u;
    const uint32_t slots = span < PWR_NR_MAX_SLOTS ? span : PWR_NR_MAX_SLOTS;
    pwr_acpf_p ap = {desc->n_buses, desc->n_branches, desc->nnz,
                     desc->n_scenarios, s_lo, s_hi, (uint32_t)desc->algo,
                     desc->max_iters, desc->tol, desc->min_v, desc->max_v,
                     amask, 0u, slots, 0u, 0u};

    const uint32_t az_cnt = desc->nnz > 8u ? desc->nnz : 8u;
    [enc setComputePipelineState:c->pso[K_YBUS_ZERO]];
    [enc setBuffer:sb->st_buf offset:0u atIndex:0];
    [enc setBuffer:sb->yg offset:0u atIndex:1];
    [enc setBuffer:sb->yb offset:0u atIndex:2];
    [enc setBytes:&desc->nnz length:sizeof desc->nnz atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(az_cnt, PWR_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

    if (do_val) {
        const uint32_t vn =
            desc->n_buses > desc->n_branches ? desc->n_buses : desc->n_branches;
        [enc setComputePipelineState:c->pso[K_VAL_CSR_YBUS]];
        [enc setBuffer:br_b offset:br_o atIndex:0];
        [enc setBuffer:(gs_b ? gs_b : sb->dummy) offset:(gs_b ? gs_o : 0u) atIndex:1];
        [enc setBuffer:(bs_b ? bs_b : sb->dummy) offset:(bs_b ? bs_o : 0u) atIndex:2];
        [enc setBuffer:bt_b offset:bt_o atIndex:3];
        [enc setBuffer:rp_b offset:rp_o atIndex:4];
        [enc setBuffer:ci_b offset:ci_o atIndex:5];
        [enc setBuffer:sb->st_buf offset:0u atIndex:6];
        [enc setBytes:&yp length:sizeof yp atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(vn, PWR_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

        const uint32_t sn = span * desc->n_buses;
        [enc setComputePipelineState:c->pso[K_VAL_YBUS_SC]];
        [enc setBuffer:vm0_b offset:vm0_o atIndex:0];
        [enc setBuffer:va0_b offset:va0_o atIndex:1];
        [enc setBuffer:ps_b offset:ps_o atIndex:2];
        [enc setBuffer:qs_b offset:qs_o atIndex:3];
        [enc setBuffer:sb->st_buf offset:0u atIndex:4];
        [enc setBytes:&yp length:sizeof yp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(sn, PWR_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

        if ((amask & 4u) != 0u) {
            [enc setComputePipelineState:c->pso[K_VAL_ACPF_QLIM]];
            [enc setBuffer:qmn_b offset:qmn_o atIndex:0];
            [enc setBuffer:qmx_b offset:qmx_o atIndex:1];
            [enc setBuffer:sb->st_buf offset:0u atIndex:2];
            [enc setBytes:&ap length:sizeof ap atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(desc->n_buses, PWR_TG), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];
        }
    }

    // Assemble Y_bus on GPU in 1 fused dispatch.
    const uint32_t aan =
        desc->n_buses > desc->n_branches ? desc->n_buses : desc->n_branches;
    [enc setComputePipelineState:c->pso[K_ASM_YBUS_ALL]];
    [enc setBuffer:br_b offset:br_o atIndex:0];
    [enc setBuffer:(gs_b ? gs_b : sb->dummy) offset:(gs_b ? gs_o : 0u) atIndex:1];
    [enc setBuffer:(bs_b ? bs_b : sb->dummy) offset:(bs_b ? bs_o : 0u) atIndex:2];
    [enc setBuffer:rp_b offset:rp_o atIndex:3];
    [enc setBuffer:ci_b offset:ci_o atIndex:4];
    [enc setBuffer:sb->yg offset:0u atIndex:5];
    [enc setBuffer:sb->yb offset:0u atIndex:6];
    [enc setBuffer:sb->st_buf offset:0u atIndex:7];
    [enc setBytes:&yp length:sizeof yp atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(aan, PWR_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

    if (acpf_use_fast_fdlf(desc)) {
        // Build & invert constant B' and B'' matrices once inside the CB.
        [enc setComputePipelineState:c->pso[K_FDLF_BUILD_MAT]];
        [enc setBuffer:br_b offset:br_o atIndex:0];
        [enc setBuffer:(bs_b ? bs_b : sb->dummy) offset:(bs_b ? bs_o : 0u) atIndex:1];
        [enc setBuffer:bt_b offset:bt_o atIndex:2];
        [enc setBuffer:sb->p_map offset:0u atIndex:3];
        [enc setBuffer:sb->q_map offset:0u atIndex:4];
        [enc setBuffer:sb->meta offset:0u atIndex:5];
        [enc setBuffer:sb->bp offset:0u atIndex:6];
        [enc setBuffer:sb->bpp offset:0u atIndex:7];
        [enc setBuffer:sb->st_buf offset:0u atIndex:8];
        [enc setBytes:&ap length:sizeof ap atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

        uint32_t d0 = 0u, d1 = 1u;
        [enc setComputePipelineState:c->pso[K_DENSE_INVERT]];
        [enc setBuffer:sb->bp offset:0u atIndex:0];
        [enc setBuffer:sb->bp_inv offset:0u atIndex:1];
        [enc setBuffer:sb->meta offset:0u atIndex:2];
        [enc setBytes:&d0 length:sizeof d0 atIndex:3];
        [enc setBuffer:sb->st_buf offset:0u atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

        [enc setBuffer:sb->bpp offset:0u atIndex:0];
        [enc setBuffer:sb->bpp_inv offset:0u atIndex:1];
        [enc setBytes:&d1 length:sizeof d1 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

        if (desc->n_buses <= 128u && span >= 4u) {
            // 4-scenario-per-TG register-blocked persistent TG-SRAM FDLF solver!
            const uint32_t tg_bus =
                desc->n_buses <= 32u ? 32u
                : (desc->n_buses <= 64u ? 64u : 128u);
            [enc setComputePipelineState:c->pso[K_FDLF_TG4_SOLVE]];
            [enc setBuffer:bt_b offset:bt_o atIndex:0];
            [enc setBuffer:rp_b offset:rp_o atIndex:1];
            [enc setBuffer:ci_b offset:ci_o atIndex:2];
            [enc setBuffer:sb->yg offset:0u atIndex:3];
            [enc setBuffer:sb->yb offset:0u atIndex:4];
            [enc setBuffer:sb->p_map offset:0u atIndex:5];
            [enc setBuffer:sb->q_map offset:0u atIndex:6];
            [enc setBuffer:sb->meta offset:0u atIndex:7];
            [enc setBuffer:sb->bp_inv offset:0u atIndex:8];
            [enc setBuffer:sb->bpp_inv offset:0u atIndex:9];
            [enc setBuffer:vm0_b offset:vm0_o atIndex:10];
            [enc setBuffer:va0_b offset:va0_o atIndex:11];
            [enc setBuffer:ps_b offset:ps_o atIndex:12];
            [enc setBuffer:qs_b offset:qs_o atIndex:13];
            [enc setBuffer:vmo_b offset:vmo_o atIndex:14];
            [enc setBuffer:vao_b offset:vao_o atIndex:15];
            [enc setBuffer:pco_b offset:pco_o atIndex:16];
            [enc setBuffer:qco_b offset:qco_o atIndex:17];
            [enc setBuffer:mmo_b offset:mmo_o atIndex:18];
            [enc setBuffer:ito_b offset:ito_o atIndex:19];
            [enc setBuffer:cvo_b offset:cvo_o atIndex:20];
            [enc setBuffer:(bto_b ? bto_b : sb->dummy) offset:(bto_b ? bto_o : 0u) atIndex:21];
            [enc setBuffer:sb->st_buf offset:0u atIndex:22];
            [enc setBytes:&ap length:sizeof ap atIndex:23];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(span, 4u), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg_bus, 1u, 1u)];
        } else if (desc->n_buses <= 256u) {
            // Single-dispatch persistent TG-SRAM FDLF solver!
            const uint32_t tg_bus =
                desc->n_buses <= 32u ? 32u
                : (desc->n_buses <= 64u ? 64u
                   : (desc->n_buses <= 128u ? 128u : PWR_TG));
            [enc setComputePipelineState:c->pso[K_FDLF_TG_SOLVE]];
            [enc setBuffer:bt_b offset:bt_o atIndex:0];
            [enc setBuffer:rp_b offset:rp_o atIndex:1];
            [enc setBuffer:ci_b offset:ci_o atIndex:2];
            [enc setBuffer:sb->yg offset:0u atIndex:3];
            [enc setBuffer:sb->yb offset:0u atIndex:4];
            [enc setBuffer:sb->p_map offset:0u atIndex:5];
            [enc setBuffer:sb->q_map offset:0u atIndex:6];
            [enc setBuffer:sb->meta offset:0u atIndex:7];
            [enc setBuffer:sb->bp_inv offset:0u atIndex:8];
            [enc setBuffer:sb->bpp_inv offset:0u atIndex:9];
            [enc setBuffer:vm0_b offset:vm0_o atIndex:10];
            [enc setBuffer:va0_b offset:va0_o atIndex:11];
            [enc setBuffer:ps_b offset:ps_o atIndex:12];
            [enc setBuffer:qs_b offset:qs_o atIndex:13];
            [enc setBuffer:vmo_b offset:vmo_o atIndex:14];
            [enc setBuffer:vao_b offset:vao_o atIndex:15];
            [enc setBuffer:pco_b offset:pco_o atIndex:16];
            [enc setBuffer:qco_b offset:qco_o atIndex:17];
            [enc setBuffer:mmo_b offset:mmo_o atIndex:18];
            [enc setBuffer:ito_b offset:ito_o atIndex:19];
            [enc setBuffer:cvo_b offset:cvo_o atIndex:20];
            [enc setBuffer:(bto_b ? bto_b : sb->dummy) offset:(bto_b ? bto_o : 0u) atIndex:21];
            [enc setBuffer:sb->st_buf offset:0u atIndex:22];
            [enc setBytes:&ap length:sizeof ap atIndex:23];
            [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg_bus, 1u, 1u)];
        } else {
        const uint32_t tot = span * desc->n_buses;
        [enc setComputePipelineState:c->pso[K_FDLF_INIT]];
        [enc setBuffer:vm0_b offset:vm0_o atIndex:0];
        [enc setBuffer:va0_b offset:va0_o atIndex:1];
        [enc setBuffer:vmo_b offset:vmo_o atIndex:2];
        [enc setBuffer:vao_b offset:vao_o atIndex:3];
        [enc setBuffer:ito_b offset:ito_o atIndex:4];
        [enc setBuffer:cvo_b offset:cvo_o atIndex:5];
        [enc setBuffer:bt_b offset:bt_o atIndex:6];
        [enc setBuffer:(bto_b ? bto_b : sb->dummy) offset:(bto_b ? bto_o : 0u) atIndex:7];
        [enc setBuffer:sb->st_buf offset:0u atIndex:8];
        [enc setBytes:&ap length:sizeof ap atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(tot, PWR_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

        const uint32_t tg_bus =
            desc->n_buses <= 32u ? 32u
            : (desc->n_buses <= 64u ? 64u
               : (desc->n_buses <= 128u ? 128u : PWR_TG));
        const uint32_t gx_m = div_up_u32(desc->n_buses, 32u);
        const uint32_t gy_m = div_up_u32(span, 32u);
        const uint32_t g_p[3] = {span, 1u, 1u};
        const uint32_t g_m[3] = {gx_m, gy_m, 1u};
        const uint32_t is_theta = 0u, is_v = 1u;

        // Seed act_cnt = 1 so iteration 0 runs unconditionally.
        enc_zero_u32(enc, c, sb->act_cnt, 0u, 1u);
        for (uint32_t it = 0u; it <= desc->max_iters; it++) {
            ap.cur_iter = it;
            if (it == 0u) {
                [enc setComputePipelineState:c->pso[K_FDLF_P_STEP]];
                [enc setBuffer:bt_b offset:bt_o atIndex:0];
                [enc setBuffer:rp_b offset:rp_o atIndex:1];
                [enc setBuffer:ci_b offset:ci_o atIndex:2];
                [enc setBuffer:sb->yg offset:0u atIndex:3];
                [enc setBuffer:sb->yb offset:0u atIndex:4];
                [enc setBuffer:sb->p_map offset:0u atIndex:5];
                [enc setBuffer:sb->meta offset:0u atIndex:6];
                [enc setBuffer:vmo_b offset:vmo_o atIndex:7];
                [enc setBuffer:vao_b offset:vao_o atIndex:8];
                [enc setBuffer:ps_b offset:ps_o atIndex:9];
                [enc setBuffer:qs_b offset:qs_o atIndex:10];
                [enc setBuffer:pco_b offset:pco_o atIndex:11];
                [enc setBuffer:qco_b offset:qco_o atIndex:12];
                [enc setBuffer:sb->rhs_p offset:0u atIndex:13];
                [enc setBuffer:mmo_b offset:mmo_o atIndex:14];
                [enc setBuffer:ito_b offset:ito_o atIndex:15];
                [enc setBuffer:cvo_b offset:cvo_o atIndex:16];
                [enc setBuffer:sb->act_cnt offset:0u atIndex:17];
                [enc setBuffer:sb->st_buf offset:0u atIndex:18];
                [enc setBytes:&ap length:sizeof ap atIndex:19];
                [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(tg_bus, 1u, 1u)];
            } else {
                // Zero act_cnt before re-evaluating active scenarios via indirect grid.
                enc_zero_u32(enc, c, sb->act_cnt, 0u, 1u);
                [enc setComputePipelineState:c->pso[K_FDLF_P_STEP]];
                [enc setBuffer:bt_b offset:bt_o atIndex:0];
                [enc setBuffer:rp_b offset:rp_o atIndex:1];
                [enc setBuffer:ci_b offset:ci_o atIndex:2];
                [enc setBuffer:sb->yg offset:0u atIndex:3];
                [enc setBuffer:sb->yb offset:0u atIndex:4];
                [enc setBuffer:sb->p_map offset:0u atIndex:5];
                [enc setBuffer:sb->meta offset:0u atIndex:6];
                [enc setBuffer:vmo_b offset:vmo_o atIndex:7];
                [enc setBuffer:vao_b offset:vao_o atIndex:8];
                [enc setBuffer:ps_b offset:ps_o atIndex:9];
                [enc setBuffer:qs_b offset:qs_o atIndex:10];
                [enc setBuffer:pco_b offset:pco_o atIndex:11];
                [enc setBuffer:qco_b offset:qco_o atIndex:12];
                [enc setBuffer:sb->rhs_p offset:0u atIndex:13];
                [enc setBuffer:mmo_b offset:mmo_o atIndex:14];
                [enc setBuffer:ito_b offset:ito_o atIndex:15];
                [enc setBuffer:cvo_b offset:cvo_o atIndex:16];
                [enc setBuffer:sb->act_cnt offset:0u atIndex:17];
                [enc setBuffer:sb->st_buf offset:0u atIndex:18];
                [enc setBytes:&ap length:sizeof ap atIndex:19];
                [enc dispatchThreadgroupsWithIndirectBuffer:sb->ind_p
                                       indirectBufferOffset:0u
                                      threadsPerThreadgroup:MTLSizeMake(tg_bus, 1u, 1u)];
            }
            if (it == desc->max_iters) break;

            [enc setComputePipelineState:c->pso[K_SET_IND_GRID]];
            [enc setBuffer:sb->act_cnt offset:0u atIndex:0];
            [enc setBuffer:sb->st_buf offset:0u atIndex:1];
            [enc setBuffer:sb->ind_p offset:0u atIndex:2];
            [enc setBytes:g_p length:sizeof g_p atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

            [enc setBuffer:sb->ind_m offset:0u atIndex:2];
            [enc setBytes:g_m length:sizeof g_m atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

            // dtheta = rhs_p * Bp_inv^T, update va.
            [enc setComputePipelineState:c->pso[K_FDLF_MMA_UPD]];
            [enc setBuffer:sb->rhs_p offset:0u atIndex:0];
            [enc setBuffer:sb->bp_inv offset:0u atIndex:1];
            [enc setBuffer:sb->p_map offset:0u atIndex:2];
            [enc setBuffer:sb->meta offset:0u atIndex:3];
            [enc setBuffer:vao_b offset:vao_o atIndex:4];
            [enc setBuffer:cvo_b offset:cvo_o atIndex:5];
            [enc setBuffer:sb->st_buf offset:0u atIndex:6];
            [enc setBytes:&ap length:sizeof ap atIndex:7];
            [enc setBytes:&is_theta length:sizeof is_theta atIndex:8];
            [enc dispatchThreadgroupsWithIndirectBuffer:sb->ind_m
                                   indirectBufferOffset:0u
                                  threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            // Re-evaluate Q and fill rhs_q.
            [enc setComputePipelineState:c->pso[K_FDLF_Q_STEP]];
            [enc setBuffer:bt_b offset:bt_o atIndex:0];
            [enc setBuffer:rp_b offset:rp_o atIndex:1];
            [enc setBuffer:ci_b offset:ci_o atIndex:2];
            [enc setBuffer:sb->yg offset:0u atIndex:3];
            [enc setBuffer:sb->yb offset:0u atIndex:4];
            [enc setBuffer:sb->q_map offset:0u atIndex:5];
            [enc setBuffer:sb->meta offset:0u atIndex:6];
            [enc setBuffer:vmo_b offset:vmo_o atIndex:7];
            [enc setBuffer:vao_b offset:vao_o atIndex:8];
            [enc setBuffer:qs_b offset:qs_o atIndex:9];
            [enc setBuffer:sb->rhs_q offset:0u atIndex:10];
            [enc setBuffer:cvo_b offset:cvo_o atIndex:11];
            [enc setBuffer:sb->st_buf offset:0u atIndex:12];
            [enc setBytes:&ap length:sizeof ap atIndex:13];
            [enc dispatchThreadgroupsWithIndirectBuffer:sb->ind_p
                                   indirectBufferOffset:0u
                                  threadsPerThreadgroup:MTLSizeMake(tg_bus, 1u, 1u)];

            // dV = rhs_q * Bpp_inv^T, update vm.
            [enc setComputePipelineState:c->pso[K_FDLF_MMA_UPD]];
            [enc setBuffer:sb->rhs_q offset:0u atIndex:0];
            [enc setBuffer:sb->bpp_inv offset:0u atIndex:1];
            [enc setBuffer:sb->q_map offset:0u atIndex:2];
            [enc setBuffer:sb->meta offset:0u atIndex:3];
            [enc setBuffer:vmo_b offset:vmo_o atIndex:4];
            [enc setBuffer:cvo_b offset:cvo_o atIndex:5];
            [enc setBuffer:sb->st_buf offset:0u atIndex:6];
            [enc setBytes:&ap length:sizeof ap atIndex:7];
            [enc setBytes:&is_v length:sizeof is_v atIndex:8];
            [enc dispatchThreadgroupsWithIndirectBuffer:sb->ind_m
                                   indirectBufferOffset:0u
                                  threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
        }
    } else {
        // Polar Newton-Raphson or PV-to-PQ Q-limit-enforced FDLF.
        [enc setComputePipelineState:c->pso[K_ACPF_NR_SOLVE]];
        [enc setBuffer:br_b offset:br_o atIndex:0];
        [enc setBuffer:(bs_b ? bs_b : sb->dummy) offset:(bs_b ? bs_o : 0u) atIndex:1];
        [enc setBuffer:bt_b offset:bt_o atIndex:2];
        [enc setBuffer:rp_b offset:rp_o atIndex:3];
        [enc setBuffer:ci_b offset:ci_o atIndex:4];
        [enc setBuffer:sb->yg offset:0u atIndex:5];
        [enc setBuffer:sb->yb offset:0u atIndex:6];
        [enc setBuffer:vm0_b offset:vm0_o atIndex:7];
        [enc setBuffer:va0_b offset:va0_o atIndex:8];
        [enc setBuffer:ps_b offset:ps_o atIndex:9];
        [enc setBuffer:qs_b offset:qs_o atIndex:10];
        const int qlim_on = (amask & 4u) != 0u;
        [enc setBuffer:(qlim_on && qmn_b ? qmn_b : sb->dummy)
                offset:(qlim_on && qmn_b ? qmn_o : 0u) atIndex:11];
        [enc setBuffer:(qlim_on && qmx_b ? qmx_b : sb->dummy)
                offset:(qlim_on && qmx_b ? qmx_o : 0u) atIndex:12];
        [enc setBuffer:vmo_b offset:vmo_o atIndex:13];
        [enc setBuffer:vao_b offset:vao_o atIndex:14];
        [enc setBuffer:pco_b offset:pco_o atIndex:15];
        [enc setBuffer:qco_b offset:qco_o atIndex:16];
        [enc setBuffer:mmo_b offset:mmo_o atIndex:17];
        [enc setBuffer:ito_b offset:ito_o atIndex:18];
        [enc setBuffer:cvo_b offset:cvo_o atIndex:19];
        [enc setBuffer:(bto_b ? bto_b : sb->dummy) offset:(bto_b ? bto_o : 0u) atIndex:20];
        [enc setBuffer:sb->jac_pool offset:0u atIndex:21];
        [enc setBuffer:sb->st_buf offset:0u atIndex:22];
        [enc setBytes:&ap length:sizeof ap atIndex:23];
        [enc dispatchThreadgroups:MTLSizeMake(slots, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];
    }

    if (sum_b != nil) {
        pwr_sum_p sp = {desc->n_scenarios * desc->n_buses, desc->n_scenarios,
                        0u, 0u};
        enc_summary(enc, c, sb->dummy, vmo_b, vmo_o, vao_b, vao_o, mmo_b, mmo_o,
                    sb->st_buf, sum_b, sum_o, sp);
    }
}

bm_status bm_gpu_power_acpf_f32_encode(
    bm_gpu_power *ctx, void *cb_ptr, const bm_power_acpf_desc *desc,
    void *br_ptr, size_t br_off, void *gs_ptr, size_t gs_off, void *bs_ptr,
    size_t bs_off, void *bt_ptr, size_t bt_off, void *rp_ptr, size_t rp_off,
    void *ci_ptr, size_t ci_off, void *vm0_ptr, size_t vm0_off, void *va0_ptr,
    size_t va0_off, void *ps_ptr, size_t ps_off, void *qs_ptr, size_t qs_off,
    void *qmn_ptr, size_t qmn_off, void *qmx_ptr, size_t qmx_off, void *vmo_ptr,
    size_t vmo_off, void *vao_ptr, size_t vao_off, void *pco_ptr, size_t pco_off,
    void *qco_ptr, size_t qco_off, void *mmo_ptr, size_t mmo_off, void *ito_ptr,
    size_t ito_off, void *cvo_ptr, size_t cvo_off, void *bto_ptr, size_t bto_off,
    void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_power_acpf_desc_check(desc);
    if (st != BM_OK) return st;
    const int qlim = (desc->flags & BM_POWER_ACPF_ENFORCE_QLIM) != 0u;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> br_b = (__bridge id<MTLBuffer>)br_ptr;
        id<MTLBuffer> gs_b = (__bridge id<MTLBuffer>)gs_ptr;
        id<MTLBuffer> bs_b = (__bridge id<MTLBuffer>)bs_ptr;
        id<MTLBuffer> bt_b = (__bridge id<MTLBuffer>)bt_ptr;
        id<MTLBuffer> rp_b = (__bridge id<MTLBuffer>)rp_ptr;
        id<MTLBuffer> ci_b = (__bridge id<MTLBuffer>)ci_ptr;
        id<MTLBuffer> vm0_b = (__bridge id<MTLBuffer>)vm0_ptr;
        id<MTLBuffer> va0_b = (__bridge id<MTLBuffer>)va0_ptr;
        id<MTLBuffer> ps_b = (__bridge id<MTLBuffer>)ps_ptr;
        id<MTLBuffer> qs_b = (__bridge id<MTLBuffer>)qs_ptr;
        id<MTLBuffer> qmn_b = (__bridge id<MTLBuffer>)qmn_ptr;
        id<MTLBuffer> qmx_b = (__bridge id<MTLBuffer>)qmx_ptr;
        id<MTLBuffer> vmo_b = (__bridge id<MTLBuffer>)vmo_ptr;
        id<MTLBuffer> vao_b = (__bridge id<MTLBuffer>)vao_ptr;
        id<MTLBuffer> pco_b = (__bridge id<MTLBuffer>)pco_ptr;
        id<MTLBuffer> qco_b = (__bridge id<MTLBuffer>)qco_ptr;
        id<MTLBuffer> mmo_b = (__bridge id<MTLBuffer>)mmo_ptr;
        id<MTLBuffer> ito_b = (__bridge id<MTLBuffer>)ito_ptr;
        id<MTLBuffer> cvo_b = (__bridge id<MTLBuffer>)cvo_ptr;
        id<MTLBuffer> bto_b = (__bridge id<MTLBuffer>)bto_ptr;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t nb = desc->n_buses;
        const uint64_t b4 = (uint64_t)desc->n_scenarios * 4ull;
        const uint64_t bn4 = b4 * nb;
        const uint64_t nnz4 = (uint64_t)desc->nnz * 4ull;
        const uint64_t br_sz =
            (uint64_t)desc->n_branches * sizeof(bm_power_branch);
        if (!check_range(br_b, ctx->dev, br_off, br_sz) ||
            (gs_b && !check_range(gs_b, ctx->dev, gs_off, nb * 4ull)) ||
            (bs_b && !check_range(bs_b, ctx->dev, bs_off, nb * 4ull)) ||
            !check_range(bt_b, ctx->dev, bt_off, nb * 4ull) ||
            !check_range(rp_b, ctx->dev, rp_off, (nb + 1ull) * 4ull) ||
            !check_range(ci_b, ctx->dev, ci_off, nnz4) ||
            !check_range(vm0_b, ctx->dev, vm0_off, bn4) ||
            !check_range(va0_b, ctx->dev, va0_off, bn4) ||
            !check_range(ps_b, ctx->dev, ps_off, bn4) ||
            !check_range(qs_b, ctx->dev, qs_off, bn4) ||
            (qlim && (!check_range(qmn_b, ctx->dev, qmn_off, nb * 4ull) ||
                      !check_range(qmx_b, ctx->dev, qmx_off, nb * 4ull))) ||
            !check_range(vmo_b, ctx->dev, vmo_off, bn4) ||
            !check_range(vao_b, ctx->dev, vao_off, bn4) ||
            !check_range(pco_b, ctx->dev, pco_off, bn4) ||
            !check_range(qco_b, ctx->dev, qco_off, bn4) ||
            !check_range(mmo_b, ctx->dev, mmo_off, b4) ||
            !check_range(ito_b, ctx->dev, ito_off, b4) ||
            !check_range(cvo_b, ctx->dev, cvo_off, b4) ||
            (bto_b && !check_range(bto_b, ctx->dev, bto_off, bn4)) ||
            (sum_b && !check_range(sum_b, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const pwr_mtl_range outs[] = {
            {vmo_b, vmo_off, bn4},  {vao_b, vao_off, bn4},
            {pco_b, pco_off, bn4},  {qco_b, qco_off, bn4},
            {mmo_b, mmo_off, b4},   {ito_b, ito_off, b4},
            {cvo_b, cvo_off, b4},   {bto_b, bto_off, bto_b ? bn4 : 0ull},
            {sum_b, sum_off, sum_b ? 16ull : 0ull},
        };
        const pwr_mtl_range ins[] = {
            {br_b, br_off, br_sz},
            {gs_b, gs_off, gs_b ? nb * 4ull : 0ull},
            {bs_b, bs_off, bs_b ? nb * 4ull : 0ull},
            {bt_b, bt_off, nb * 4ull},
            {rp_b, rp_off, (nb + 1ull) * 4ull},
            {ci_b, ci_off, nnz4},
            {vm0_b, vm0_off, bn4},  {va0_b, va0_off, bn4},
            {ps_b, ps_off, bn4},    {qs_b, qs_off, bn4},
            {qmn_b, qmn_off, (qlim && qmn_b) ? nb * 4ull : 0ull},
            {qmx_b, qmx_off, (qlim && qmx_b) ? nb * 4ull : 0ull},
        };
        if (check_mtl_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                               sizeof ins / sizeof ins[0])) {
            return BM_ERR_ARG;
        }
        BmPowerScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        acpf_sc_b sb;
        if (!acpf_prep_scratch(sc, ctx->dev, desc, desc->n_scenarios, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        acpf_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_scenarios, 1,
                         br_b, br_off, gs_b, gs_off, bs_b, bs_off, bt_b, bt_off,
                         rp_b, rp_off, ci_b, ci_off, vm0_b, vm0_off, va0_b,
                         va0_off, ps_b, ps_off, qs_b, qs_off, qmn_b, qmn_off,
                         qmx_b, qmx_off, vmo_b, vmo_off, vao_b, vao_off, pco_b,
                         pco_off, qco_b, qco_off, mmo_b, mmo_off, ito_b,
                         ito_off, cvo_b, cvo_off, bto_b, bto_off, sum_b,
                         sum_off);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

static void fill_acpf_info(bm_power_info *info, const bm_power_acpf_desc *desc,
                           uint64_t g_items, uint64_t c_items, double gpu_ns,
                           int any_priv, id<MTLBuffer> vmo_b,
                           id<MTLBuffer> vao_b, id<MTLBuffer> mmo_b,
                           id<MTLBuffer> ito_b, id<MTLBuffer> cvo_b)
{
    if (info == NULL) return;
    memset(info, 0, sizeof *info);
    info->gpu_items = g_items;
    info->cpu_items = c_items;
    info->gpu_ns = gpu_ns;
    if (!any_priv) {
        host_pair_stats((const float *)vmo_b.contents,
                        (const float *)vao_b.contents,
                        (size_t)desc->n_scenarios * desc->n_buses,
                        &info->output_rms, &info->output_peak);
        const float *mm = (const float *)mmo_b.contents;
        const uint32_t *it = (const uint32_t *)ito_b.contents;
        const uint32_t *cv = (const uint32_t *)cvo_b.contents;
        double mx = 0.0;
        uint32_t cc = 0u, mi = 0u;
        for (uint32_t s = 0u; s < desc->n_scenarios; s++) {
            if ((double)mm[s] > mx) mx = (double)mm[s];
            cc += cv[s] != 0u ? 1u : 0u;
            if (it[s] > mi) mi = it[s];
        }
        info->max_mismatch = mx;
        info->converged_count = cc;
        info->max_iters_used = mi;
    }
}

bm_status bm_gpu_power_acpf_f32(
    bm_gpu_power *ctx, const bm_power_acpf_desc *desc, void *br_ptr,
    void *gs_ptr, void *bs_ptr, void *bt_ptr, void *rp_ptr, void *ci_ptr,
    void *vm0_ptr, void *va0_ptr, void *ps_ptr, void *qs_ptr, void *qmn_ptr,
    void *qmx_ptr, void *vmo_ptr, void *vao_ptr, void *pco_ptr, void *qco_ptr,
    void *mmo_ptr, void *ito_ptr, void *cvo_ptr, void *bto_ptr,
    const bm_power_params *params, bm_power_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_power_acpf_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_power_params_check(params);
    if (st != BM_OK) return st;
    const int qlim = (desc->flags & BM_POWER_ACPF_ENFORCE_QLIM) != 0u;
    @autoreleasepool {
        id<MTLBuffer> br_b = (__bridge id<MTLBuffer>)br_ptr;
        id<MTLBuffer> gs_b = (__bridge id<MTLBuffer>)gs_ptr;
        id<MTLBuffer> bs_b = (__bridge id<MTLBuffer>)bs_ptr;
        id<MTLBuffer> bt_b = (__bridge id<MTLBuffer>)bt_ptr;
        id<MTLBuffer> rp_b = (__bridge id<MTLBuffer>)rp_ptr;
        id<MTLBuffer> ci_b = (__bridge id<MTLBuffer>)ci_ptr;
        id<MTLBuffer> vm0_b = (__bridge id<MTLBuffer>)vm0_ptr;
        id<MTLBuffer> va0_b = (__bridge id<MTLBuffer>)va0_ptr;
        id<MTLBuffer> ps_b = (__bridge id<MTLBuffer>)ps_ptr;
        id<MTLBuffer> qs_b = (__bridge id<MTLBuffer>)qs_ptr;
        id<MTLBuffer> qmn_b = (__bridge id<MTLBuffer>)qmn_ptr;
        id<MTLBuffer> qmx_b = (__bridge id<MTLBuffer>)qmx_ptr;
        id<MTLBuffer> vmo_b = (__bridge id<MTLBuffer>)vmo_ptr;
        id<MTLBuffer> vao_b = (__bridge id<MTLBuffer>)vao_ptr;
        id<MTLBuffer> pco_b = (__bridge id<MTLBuffer>)pco_ptr;
        id<MTLBuffer> qco_b = (__bridge id<MTLBuffer>)qco_ptr;
        id<MTLBuffer> mmo_b = (__bridge id<MTLBuffer>)mmo_ptr;
        id<MTLBuffer> ito_b = (__bridge id<MTLBuffer>)ito_ptr;
        id<MTLBuffer> cvo_b = (__bridge id<MTLBuffer>)cvo_ptr;
        id<MTLBuffer> bto_b = (__bridge id<MTLBuffer>)bto_ptr;

        const uint64_t nb = desc->n_buses;
        const uint64_t b4 = (uint64_t)desc->n_scenarios * 4ull;
        const uint64_t bn4 = b4 * nb;
        const uint64_t nnz4 = (uint64_t)desc->nnz * 4ull;
        const uint64_t br_sz =
            (uint64_t)desc->n_branches * sizeof(bm_power_branch);
        if (!check_range(br_b, ctx->dev, 0u, br_sz) ||
            (gs_b && !check_range(gs_b, ctx->dev, 0u, nb * 4ull)) ||
            (bs_b && !check_range(bs_b, ctx->dev, 0u, nb * 4ull)) ||
            !check_range(bt_b, ctx->dev, 0u, nb * 4ull) ||
            !check_range(rp_b, ctx->dev, 0u, (nb + 1ull) * 4ull) ||
            !check_range(ci_b, ctx->dev, 0u, nnz4) ||
            !check_range(vm0_b, ctx->dev, 0u, bn4) ||
            !check_range(va0_b, ctx->dev, 0u, bn4) ||
            !check_range(ps_b, ctx->dev, 0u, bn4) ||
            !check_range(qs_b, ctx->dev, 0u, bn4) ||
            (qlim && (!check_range(qmn_b, ctx->dev, 0u, nb * 4ull) ||
                      !check_range(qmx_b, ctx->dev, 0u, nb * 4ull))) ||
            !check_range(vmo_b, ctx->dev, 0u, bn4) ||
            !check_range(vao_b, ctx->dev, 0u, bn4) ||
            !check_range(pco_b, ctx->dev, 0u, bn4) ||
            !check_range(qco_b, ctx->dev, 0u, bn4) ||
            !check_range(mmo_b, ctx->dev, 0u, b4) ||
            !check_range(ito_b, ctx->dev, 0u, b4) ||
            !check_range(cvo_b, ctx->dev, 0u, b4) ||
            (bto_b && !check_range(bto_b, ctx->dev, 0u, bn4))) {
            return BM_ERR_ARG;
        }
        const pwr_mtl_range outs[] = {
            {vmo_b, 0u, bn4},  {vao_b, 0u, bn4}, {pco_b, 0u, bn4},
            {qco_b, 0u, bn4},  {mmo_b, 0u, b4},  {ito_b, 0u, b4},
            {cvo_b, 0u, b4},   {bto_b, 0u, bto_b ? bn4 : 0ull},
        };
        const pwr_mtl_range ins[] = {
            {br_b, 0u, br_sz},
            {gs_b, 0u, gs_b ? nb * 4ull : 0ull},
            {bs_b, 0u, bs_b ? nb * 4ull : 0ull},
            {bt_b, 0u, nb * 4ull},
            {rp_b, 0u, (nb + 1ull) * 4ull},
            {ci_b, 0u, nnz4},
            {vm0_b, 0u, bn4},  {va0_b, 0u, bn4}, {ps_b, 0u, bn4},
            {qs_b, 0u, bn4},
            {qmn_b, 0u, (qlim && qmn_b) ? nb * 4ull : 0ull},
            {qmx_b, 0u, (qlim && qmx_b) ? nb * 4ull : 0ull},
        };
        if (check_mtl_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                               sizeof ins / sizeof ins[0])) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(br_b) || is_private_buf(gs_b) ||
            is_private_buf(bs_b) || is_private_buf(bt_b) ||
            is_private_buf(rp_b) || is_private_buf(ci_b) ||
            is_private_buf(vm0_b) || is_private_buf(va0_b) ||
            is_private_buf(ps_b) || is_private_buf(qs_b) ||
            (qlim && (is_private_buf(qmn_b) || is_private_buf(qmx_b))) ||
            is_private_buf(vmo_b) || is_private_buf(vao_b) ||
            is_private_buf(pco_b) || is_private_buf(qco_b) ||
            is_private_buf(mmo_b) || is_private_buf(ito_b) ||
            is_private_buf(cvo_b) || is_private_buf(bto_b);
        if ((ctx->mode == BM_POWER_CPU || ctx->mode == BM_POWER_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        if (ctx->mode == BM_POWER_CPU) {
            return bm_cpu_power_acpf_f32(
                desc, (const bm_power_branch *)br_b.contents,
                gs_b ? (const float *)gs_b.contents : NULL,
                bs_b ? (const float *)bs_b.contents : NULL,
                (const uint32_t *)bt_b.contents, (const uint32_t *)rp_b.contents,
                (const uint32_t *)ci_b.contents, (const float *)vm0_b.contents,
                (const float *)va0_b.contents, (const float *)ps_b.contents,
                (const float *)qs_b.contents,
                qlim ? (const float *)qmn_b.contents : NULL,
                qlim ? (const float *)qmx_b.contents : NULL,
                (float *)vmo_b.contents, (float *)vao_b.contents,
                (float *)pco_b.contents, (float *)qco_b.contents,
                (float *)mmo_b.contents, (uint32_t *)ito_b.contents,
                (uint32_t *)cvo_b.contents,
                bto_b ? (uint32_t *)bto_b.contents : NULL, params, info);
        }

        const int try_hetero =
            !any_priv &&
            (ctx->mode == BM_POWER_HETERO ||
             (ctx->mode == BM_POWER_AUTO && desc->n_scenarios >= 64u));
        if (try_hetero) {
            const uint64_t key =
                mix_key(desc->n_scenarios, desc->n_buses,
                        ((uint64_t)desc->algo << 8) | desc->flags,
                        params ? params->threads : 0u);
            const double work = (double)desc->n_scenarios * (double)nb * nb;
            pthread_mutex_lock(&ctx->lock);
            double frac = 0.0;
            const int path = hetero_select_path(ctx, PWR_OP_ACPF, key, &frac);
            const int cal_wait = hetero_want_cal_wait(ctx, PWR_OP_ACPF, key);
            const uint64_t g_items =
                (path == 0) ? choose_gpu_items(desc->n_scenarios, frac, 32ull)
                            : 0ull;
            if (path == 1) {
                pthread_mutex_unlock(&ctx->lock);
                const uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_power_acpf_f32(
                    desc, (const bm_power_branch *)br_b.contents,
                    gs_b ? (const float *)gs_b.contents : NULL,
                    bs_b ? (const float *)bs_b.contents : NULL,
                    (const uint32_t *)bt_b.contents,
                    (const uint32_t *)rp_b.contents,
                    (const uint32_t *)ci_b.contents,
                    (const float *)vm0_b.contents, (const float *)va0_b.contents,
                    (const float *)ps_b.contents, (const float *)qs_b.contents,
                    qlim ? (const float *)qmn_b.contents : NULL,
                    qlim ? (const float *)qmx_b.contents : NULL,
                    (float *)vmo_b.contents, (float *)vao_b.contents,
                    (float *)pco_b.contents, (float *)qco_b.contents,
                    (float *)mmo_b.contents, (uint32_t *)ito_b.contents,
                    (uint32_t *)cvo_b.contents,
                    bto_b ? (uint32_t *)bto_b.contents : NULL, params, info);
                const uint64_t dt = bm_cpu_now_ns() - t0;
                if (st == BM_OK) {
                    pthread_mutex_lock(&ctx->lock);
                    hetero_record_cpu_only(ctx, PWR_OP_ACPF, key, work, dt);
                    pthread_mutex_unlock(&ctx->lock);
                }
                return st;
            }
            if (path == 0 && g_items > 0ull && g_items < desc->n_scenarios) {
                const uint32_t split = (uint32_t)g_items;
                const int use_host_tg =
                    acpf_use_fast_fdlf(desc) && desc->n_buses <= 256u;
                acpf_sc_b sb;
                const uint64_t tw0 = bm_cpu_now_ns();
                if (use_host_tg) {
                    if (!acpf_prep_host_scratch(ctx->sync_sc, ctx->dev, desc, &sb)) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_METAL;
                    }
                    st = bm_power_acpf_prep_host(
                        desc, (const bm_power_branch *)br_b.contents,
                        gs_b ? (const float *)gs_b.contents : NULL,
                        bs_b ? (const float *)bs_b.contents : NULL,
                        (const uint32_t *)bt_b.contents,
                        (const uint32_t *)rp_b.contents,
                        (const uint32_t *)ci_b.contents,
                        (const float *)vm0_b.contents, (const float *)va0_b.contents,
                        (const float *)ps_b.contents, (const float *)qs_b.contents,
                        1, (float *)sb.yg.contents, (float *)sb.yb.contents,
                        (uint32_t *)sb.p_map.contents,
                        (uint32_t *)sb.q_map.contents,
                        (uint32_t *)sb.meta.contents,
                        (float *)sb.bp_inv.contents, (float *)sb.bpp_inv.contents);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                } else {
                    st = bm_power_validate_acpf(
                        desc, (const bm_power_branch *)br_b.contents,
                        gs_b ? (const float *)gs_b.contents : NULL,
                        bs_b ? (const float *)bs_b.contents : NULL,
                        (const uint32_t *)bt_b.contents,
                        (const uint32_t *)rp_b.contents,
                        (const uint32_t *)ci_b.contents,
                        (const float *)vm0_b.contents, (const float *)va0_b.contents,
                        (const float *)ps_b.contents, (const float *)qs_b.contents,
                        qlim ? (const float *)qmn_b.contents : NULL,
                        qlim ? (const float *)qmx_b.contents : NULL);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                    if (!acpf_prep_scratch(ctx->sync_sc, ctx->dev, desc, split, &sb)) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_METAL;
                    }
                }
                float *cpu_yg = use_host_tg ? NULL : (float *)malloc((size_t)desc->nnz * sizeof(float));
                float *cpu_yb = use_host_tg ? NULL : (float *)malloc((size_t)desc->nnz * sizeof(float));
                if (!use_host_tg && (!cpu_yg || !cpu_yb)) {
                    free(cpu_yg); free(cpu_yb);
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb ? [cb computeCommandEncoder] : nil;
                if (enc == nil) {
                    free(cpu_yg); free(cpu_yb);
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                if (use_host_tg) {
                    acpf_encode_host_tg(enc, lazy_cache_get(ctx), &sb, desc, 0u, split,
                                        bt_b, rp_b, ci_b, vm0_b, va0_b, ps_b,
                                        qs_b, vmo_b, vao_b, pco_b, qco_b, mmo_b,
                                        ito_b, cvo_b, bto_b);
                } else {
                    acpf_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, split, 0,
                                     br_b, 0u, gs_b, 0u, bs_b, 0u, bt_b, 0u,
                                     rp_b, 0u, ci_b, 0u, vm0_b, 0u, va0_b, 0u,
                                     ps_b, 0u, qs_b, 0u, qmn_b, 0u, qmx_b, 0u,
                                     vmo_b, 0u, vao_b, 0u, pco_b, 0u, qco_b, 0u,
                                     mmo_b, 0u, ito_b, 0u, cvo_b, 0u, bto_b, 0u,
                                     nil, 0u);
                }
                [enc endEncoding];
                const int need_ts = (info != NULL) || cal_wait;
                uint64_t sig = 0ull;
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];

                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = BM_OK;
                const float *yg_cpu_use = use_host_tg ? (const float *)sb.yg.contents : cpu_yg;
                const float *yb_cpu_use = use_host_tg ? (const float *)sb.yb.contents : cpu_yb;
                if (!use_host_tg) {
                    cst = bm_power_assemble_ybus_cpu(
                        desc->n_buses, desc->n_branches, desc->nnz,
                        (const bm_power_branch *)br_b.contents,
                        gs_b ? (const float *)gs_b.contents : NULL,
                        bs_b ? (const float *)bs_b.contents : NULL,
                        (const uint32_t *)rp_b.contents,
                        (const uint32_t *)ci_b.contents, cpu_yg, cpu_yb);
                }
                if (cst == BM_OK) {
                    const uint32_t nt = resolve_threads(
                        params, (uint64_t)(desc->n_scenarios - split) * nb * nb * 8ull);
                    cst = bm_power_cpu_acpf_range(
                        desc, (const bm_power_branch *)br_b.contents,
                        bs_b ? (const float *)bs_b.contents : NULL,
                        (const uint32_t *)bt_b.contents,
                        (const uint32_t *)rp_b.contents,
                        (const uint32_t *)ci_b.contents, yg_cpu_use, yb_cpu_use,
                        (const float *)vm0_b.contents,
                        (const float *)va0_b.contents,
                        (const float *)ps_b.contents,
                        (const float *)qs_b.contents,
                        qlim ? (const float *)qmn_b.contents : NULL,
                        qlim ? (const float *)qmx_b.contents : NULL, split,
                        desc->n_scenarios, (float *)vmo_b.contents,
                        (float *)vao_b.contents, (float *)pco_b.contents,
                        (float *)qco_b.contents, (float *)mmo_b.contents,
                        (uint32_t *)ito_b.contents, (uint32_t *)cvo_b.contents,
                        bto_b ? (uint32_t *)bto_b.contents : NULL, nt);
                }
                const uint64_t cpu_ns = bm_cpu_now_ns() - tc0;
                free(cpu_yg); free(cpu_yb);

                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        const CFTimeInterval gs = cb.GPUStartTime,
                                             ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst != BM_OK) [cb waitUntilCompleted];
                    else if (cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
                if (gst == BM_OK) {
                    gst = flags_status(*(const uint32_t *)sb.st_buf.contents);
                }
                st = merge_err(gst, cst);
                if (st == BM_OK) {
                    hetero_record_split(ctx, PWR_OP_ACPF, key, work, split,
                                        desc->n_scenarios, (uint64_t)gpu_ns,
                                        cpu_ns, wall_ns, need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (st != BM_OK) return st;
                fill_acpf_info(info, desc, split, desc->n_scenarios - split,
                               gpu_ns, 0, vmo_b, vao_b, mmo_b, ito_b, cvo_b);
                return BM_OK;
            }
            // GPU-alone path under HETERO/AUTO.
            const int use_host_tg =
                acpf_use_fast_fdlf(desc) && desc->n_buses <= 256u;
            acpf_sc_b sb;
            const uint64_t tw0 = bm_cpu_now_ns();
            if (use_host_tg) {
                if (!acpf_prep_host_scratch(ctx->sync_sc, ctx->dev, desc, &sb)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = bm_power_acpf_prep_host(
                    desc, (const bm_power_branch *)br_b.contents,
                    gs_b ? (const float *)gs_b.contents : NULL,
                    bs_b ? (const float *)bs_b.contents : NULL,
                    (const uint32_t *)bt_b.contents,
                    (const uint32_t *)rp_b.contents,
                    (const uint32_t *)ci_b.contents,
                    (const float *)vm0_b.contents, (const float *)va0_b.contents,
                    (const float *)ps_b.contents, (const float *)qs_b.contents,
                    1, (float *)sb.yg.contents, (float *)sb.yb.contents,
                    (uint32_t *)sb.p_map.contents,
                    (uint32_t *)sb.q_map.contents,
                    (uint32_t *)sb.meta.contents,
                    (float *)sb.bp_inv.contents, (float *)sb.bpp_inv.contents);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
            } else {
                if (!acpf_prep_scratch(ctx->sync_sc, ctx->dev, desc,
                                       desc->n_scenarios, &sb)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            if (use_host_tg) {
                acpf_encode_host_tg(enc, lazy_cache_get(ctx), &sb, desc, 0u,
                                    desc->n_scenarios, bt_b, rp_b, ci_b, vm0_b,
                                    va0_b, ps_b, qs_b, vmo_b, vao_b, pco_b,
                                    qco_b, mmo_b, ito_b, cvo_b, bto_b);
            } else {
                acpf_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u,
                                 desc->n_scenarios, 1, br_b, 0u, gs_b, 0u, bs_b,
                                 0u, bt_b, 0u, rp_b, 0u, ci_b, 0u, vm0_b, 0u,
                                 va0_b, 0u, ps_b, 0u, qs_b, 0u, qmn_b, 0u,
                                 qmx_b, 0u, vmo_b, 0u, vao_b, 0u, pco_b, 0u,
                                 qco_b, 0u, mmo_b, 0u, ito_b, 0u, cvo_b, 0u,
                                 bto_b, 0u, nil, 0u);
            }
            [enc endEncoding];
            double gpu_ns = 0.0;
            st = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            if (st == BM_OK) {
                st = flags_status(*(const uint32_t *)sb.st_buf.contents);
            }
            if (st == BM_OK && path == 2) {
                hetero_record_gpu_only(ctx, PWR_OP_ACPF, key, work, wall_ns);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st != BM_OK) return st;
            fill_acpf_info(info, desc, desc->n_scenarios, 0ull, gpu_ns, 0,
                           vmo_b, vao_b, mmo_b, ito_b, cvo_b);
            return BM_OK;
        }

        // Pure GPU / AUTO (supports Private buffers; uses NEON host prep when Shared).
        pthread_mutex_lock(&ctx->lock);
        const int use_host_tg =
            !any_priv && acpf_use_fast_fdlf(desc) && desc->n_buses <= 256u;
        acpf_sc_b sb;
        if (use_host_tg) {
            if (!acpf_prep_host_scratch(ctx->sync_sc, ctx->dev, desc, &sb)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = bm_power_acpf_prep_host(
                desc, (const bm_power_branch *)br_b.contents,
                gs_b ? (const float *)gs_b.contents : NULL,
                bs_b ? (const float *)bs_b.contents : NULL,
                (const uint32_t *)bt_b.contents, (const uint32_t *)rp_b.contents,
                (const uint32_t *)ci_b.contents, (const float *)vm0_b.contents,
                (const float *)va0_b.contents, (const float *)ps_b.contents,
                (const float *)qs_b.contents, 1, (float *)sb.yg.contents,
                (float *)sb.yb.contents, (uint32_t *)sb.p_map.contents,
                (uint32_t *)sb.q_map.contents, (uint32_t *)sb.meta.contents,
                (float *)sb.bp_inv.contents, (float *)sb.bpp_inv.contents);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        } else {
            if (!acpf_prep_scratch(ctx->sync_sc, ctx->dev, desc,
                                   desc->n_scenarios, &sb)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        if (use_host_tg) {
            acpf_encode_host_tg(enc, lazy_cache_get(ctx), &sb, desc, 0u,
                                desc->n_scenarios, bt_b, rp_b, ci_b, vm0_b,
                                va0_b, ps_b, qs_b, vmo_b, vao_b, pco_b, qco_b,
                                mmo_b, ito_b, cvo_b, bto_b);
        } else {
            acpf_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_scenarios,
                             1, br_b, 0u, gs_b, 0u, bs_b, 0u, bt_b, 0u, rp_b,
                             0u, ci_b, 0u, vm0_b, 0u, va0_b, 0u, ps_b, 0u, qs_b,
                             0u, qmn_b, 0u, qmx_b, 0u, vmo_b, 0u, vao_b, 0u,
                             pco_b, 0u, qco_b, 0u, mmo_b, 0u, ito_b, 0u, cvo_b,
                             0u, bto_b, 0u, nil, 0u);
        }
        [enc endEncoding];
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
        if (st == BM_OK) {
            st = flags_status(*(const uint32_t *)sb.st_buf.contents);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        fill_acpf_info(info, desc, desc->n_scenarios, 0ull, gpu_ns, any_priv,
                       vmo_b, vao_b, mmo_b, ito_b, cvo_b);
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 3: Sherman-Morrison-Woodbury N-1 Contingency & LODF/PTDF Screening
// ---------------------------------------------------------------------------

typedef struct cont_sc_b {
    id<MTLBuffer> st_buf, dummy;
} cont_sc_b;

static int cont_prep_scratch(BmPowerScratch *sc, id<MTLDevice> dev,
                             cont_sc_b *out)
{
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull)) return 0;
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    return out->st_buf != nil && out->dummy != nil;
}

static void cont_encode_core(
    id<MTLComputeCommandEncoder> enc, pwr_gpu_cache *c, const cont_sc_b *sb,
    const bm_power_cont_desc *desc, uint32_t o_lo, uint32_t o_hi, int do_val,
    id<MTLBuffer> bf_b, size_t bf_o, id<MTLBuffer> bt_b, size_t bt_o,
    id<MTLBuffer> bb_b, size_t bb_o, id<MTLBuffer> fm_b, size_t fm_o,
    id<MTLBuffer> xb_b, size_t xb_o, id<MTLBuffer> oi_b, size_t oi_o,
    id<MTLBuffer> f0_b, size_t f0_o, id<MTLBuffer> ml_b, size_t ml_o,
    id<MTLBuffer> wb_b, size_t wb_o, id<MTLBuffer> ov_b, size_t ov_o,
    id<MTLBuffer> sv_b, size_t sv_o, id<MTLBuffer> is_b, size_t is_o,
    id<MTLBuffer> lo_b, size_t lo_o, id<MTLBuffer> pf_b, size_t pf_o,
    id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t span = o_hi - o_lo;
    uint32_t mask = 0u;
    if (lo_b != nil) mask |= 1u;
    if (pf_b != nil) mask |= 2u;
    pwr_cont_p p = {desc->n_buses, desc->n_branches, desc->n_outages,
                    desc->n_scenarios, o_lo, o_hi, mask, desc->island_tol};

    enc_zero_u32(enc, c, sb->st_buf, 0u, 8u);
    if (do_val) {
        uint64_t vn = desc->n_branches;
        if (desc->n_outages > vn) vn = desc->n_outages;
        const uint64_t bm = (uint64_t)desc->n_scenarios * desc->n_branches;
        const uint64_t nn = (uint64_t)desc->n_buses * desc->n_buses;
        if (bm > vn) vn = bm;
        if (nn > vn) vn = nn;
        if (vn > 65536ull) vn = 65536ull;
        [enc setComputePipelineState:c->pso[K_VAL_CONT]];
        [enc setBuffer:bf_b offset:bf_o atIndex:0];
        [enc setBuffer:bt_b offset:bt_o atIndex:1];
        [enc setBuffer:bb_b offset:bb_o atIndex:2];
        [enc setBuffer:fm_b offset:fm_o atIndex:3];
        [enc setBuffer:xb_b offset:xb_o atIndex:4];
        [enc setBuffer:oi_b offset:oi_o atIndex:5];
        [enc setBuffer:f0_b offset:f0_o atIndex:6];
        [enc setBuffer:sb->st_buf offset:0u atIndex:7];
        [enc setBytes:&p length:sizeof p atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32((uint32_t)vn, PWR_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];
    }

    const int use_tg = (desc->n_buses <= 7168u);
    [enc setComputePipelineState:c->pso[use_tg ? K_CONT_N1_TG : K_CONT_N1_LARGE]];
    [enc setBuffer:bf_b offset:bf_o atIndex:0];
    [enc setBuffer:bt_b offset:bt_o atIndex:1];
    [enc setBuffer:bb_b offset:bb_o atIndex:2];
    [enc setBuffer:fm_b offset:fm_o atIndex:3];
    [enc setBuffer:xb_b offset:xb_o atIndex:4];
    [enc setBuffer:oi_b offset:oi_o atIndex:5];
    [enc setBuffer:f0_b offset:f0_o atIndex:6];
    [enc setBuffer:ml_b offset:ml_o atIndex:7];
    [enc setBuffer:wb_b offset:wb_o atIndex:8];
    [enc setBuffer:ov_b offset:ov_o atIndex:9];
    [enc setBuffer:sv_b offset:sv_o atIndex:10];
    [enc setBuffer:is_b offset:is_o atIndex:11];
    [enc setBuffer:(lo_b ? lo_b : sb->dummy) offset:(lo_b ? lo_o : 0u) atIndex:12];
    [enc setBuffer:(pf_b ? pf_b : sb->dummy) offset:(pf_b ? pf_o : 0u) atIndex:13];
    [enc setBuffer:sb->st_buf offset:0u atIndex:14];
    [enc setBytes:&p length:sizeof p atIndex:15];
    if (use_tg) {
        const NSUInteger tg_b =
            ((NSUInteger)desc->n_buses * 4u + 15u) & ~(NSUInteger)15u;
        [enc setThreadgroupMemoryLength:tg_b atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

    if (sum_b != nil) {
        const uint32_t bk = desc->n_scenarios * desc->n_outages;
        pwr_sum_p sp = {bk, bk, 1u, 0u};
        enc_summary(enc, c, sb->dummy, ml_b, ml_o, nil, 0u, ml_b, ml_o,
                    sb->st_buf, sum_b, sum_o, sp);
    }
}

bm_status bm_gpu_power_contingency_n1_f32_encode(
    bm_gpu_power *ctx, void *cb_ptr, const bm_power_cont_desc *desc,
    void *bf_ptr, size_t bf_off, void *bt_ptr, size_t bt_off, void *bb_ptr,
    size_t bb_off, void *fm_ptr, size_t fm_off, void *xb_ptr, size_t xb_off,
    void *oi_ptr, size_t oi_off, void *f0_ptr, size_t f0_off, void *ml_ptr,
    size_t ml_off, void *wb_ptr, size_t wb_off, void *ov_ptr, size_t ov_off,
    void *sv_ptr, size_t sv_off, void *is_ptr, size_t is_off, void *lo_ptr,
    size_t lo_off, void *pf_ptr, size_t pf_off, void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_power_cont_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> bf_b = (__bridge id<MTLBuffer>)bf_ptr;
        id<MTLBuffer> bt_b = (__bridge id<MTLBuffer>)bt_ptr;
        id<MTLBuffer> bb_b = (__bridge id<MTLBuffer>)bb_ptr;
        id<MTLBuffer> fm_b = (__bridge id<MTLBuffer>)fm_ptr;
        id<MTLBuffer> xb_b = (__bridge id<MTLBuffer>)xb_ptr;
        id<MTLBuffer> oi_b = (__bridge id<MTLBuffer>)oi_ptr;
        id<MTLBuffer> f0_b = (__bridge id<MTLBuffer>)f0_ptr;
        id<MTLBuffer> ml_b = (__bridge id<MTLBuffer>)ml_ptr;
        id<MTLBuffer> wb_b = (__bridge id<MTLBuffer>)wb_ptr;
        id<MTLBuffer> ov_b = (__bridge id<MTLBuffer>)ov_ptr;
        id<MTLBuffer> sv_b = (__bridge id<MTLBuffer>)sv_ptr;
        id<MTLBuffer> is_b = (__bridge id<MTLBuffer>)is_ptr;
        id<MTLBuffer> lo_b = (__bridge id<MTLBuffer>)lo_ptr;
        id<MTLBuffer> pf_b = (__bridge id<MTLBuffer>)pf_ptr;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t n = desc->n_buses, m = desc->n_branches;
        const uint64_t k = desc->n_outages, b = desc->n_scenarios;
        const uint64_t m4 = m * 4ull, k4 = k * 4ull, bk4 = b * k * 4ull;
        const uint64_t nn4 = n * n * 4ull, bm4 = b * m * 4ull;
        const uint64_t km4 = k * m * 4ull, bkm4 = b * k * m * 4ull;
        if (!check_range(bf_b, ctx->dev, bf_off, m4) ||
            !check_range(bt_b, ctx->dev, bt_off, m4) ||
            !check_range(bb_b, ctx->dev, bb_off, m4) ||
            !check_range(fm_b, ctx->dev, fm_off, m4) ||
            !check_range(xb_b, ctx->dev, xb_off, nn4) ||
            !check_range(oi_b, ctx->dev, oi_off, k4) ||
            !check_range(f0_b, ctx->dev, f0_off, bm4) ||
            !check_range(ml_b, ctx->dev, ml_off, bk4) ||
            !check_range(wb_b, ctx->dev, wb_off, bk4) ||
            !check_range(ov_b, ctx->dev, ov_off, bk4) ||
            !check_range(sv_b, ctx->dev, sv_off, bk4) ||
            !check_range(is_b, ctx->dev, is_off, k4) ||
            (lo_b && !check_range(lo_b, ctx->dev, lo_off, km4)) ||
            (pf_b && !check_range(pf_b, ctx->dev, pf_off, bkm4)) ||
            (sum_b && !check_range(sum_b, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const pwr_mtl_range outs[] = {
            {ml_b, ml_off, bk4},   {wb_b, wb_off, bk4},  {ov_b, ov_off, bk4},
            {sv_b, sv_off, bk4},   {is_b, is_off, k4},
            {lo_b, lo_off, lo_b ? km4 : 0ull},
            {pf_b, pf_off, pf_b ? bkm4 : 0ull},
            {sum_b, sum_off, sum_b ? 16ull : 0ull},
        };
        const pwr_mtl_range ins[] = {
            {bf_b, bf_off, m4},  {bt_b, bt_off, m4}, {bb_b, bb_off, m4},
            {fm_b, fm_off, m4},  {xb_b, xb_off, nn4}, {oi_b, oi_off, k4},
            {f0_b, f0_off, bm4},
        };
        if (check_mtl_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                               sizeof ins / sizeof ins[0])) {
            return BM_ERR_ARG;
        }
        BmPowerScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        cont_sc_b sb;
        if (!cont_prep_scratch(sc, ctx->dev, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        cont_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_outages, 1,
                         bf_b, bf_off, bt_b, bt_off, bb_b, bb_off, fm_b, fm_off,
                         xb_b, xb_off, oi_b, oi_off, f0_b, f0_off, ml_b, ml_off,
                         wb_b, wb_off, ov_b, ov_off, sv_b, sv_off, is_b, is_off,
                         lo_b, lo_off, pf_b, pf_off, sum_b, sum_off);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

static void fill_cont_info(bm_power_info *info, const bm_power_cont_desc *desc,
                           uint64_t g_items, uint64_t c_items, double gpu_ns,
                           int any_priv, id<MTLBuffer> ml_b, id<MTLBuffer> ov_b,
                           id<MTLBuffer> is_b)
{
    if (info == NULL) return;
    memset(info, 0, sizeof *info);
    info->gpu_items = g_items;
    info->cpu_items = c_items;
    info->gpu_ns = gpu_ns;
    if (!any_priv) {
        const size_t bk = (size_t)desc->n_scenarios * desc->n_outages;
        host_vec_stats((const float *)ml_b.contents, bk, &info->output_rms,
                       &info->output_peak);
        const float *ml = (const float *)ml_b.contents;
        const uint32_t *ov = (const uint32_t *)ov_b.contents;
        const uint32_t *is = (const uint32_t *)is_b.contents;
        uint32_t isls = 0u, ovs = 0u;
        double mx = 0.0;
        for (uint32_t i = 0u; i < desc->n_outages; i++) {
            isls += is[i] != 0u ? 1u : 0u;
        }
        for (size_t i = 0u; i < bk; i++) {
            if ((double)ml[i] > mx) mx = (double)ml[i];
            if (ov[i] > 0u) ovs++;
        }
        info->island_count = isls;
        info->overloaded_scenarios = ovs;
        info->max_loading_ratio = mx;
    }
}

bm_status bm_gpu_power_contingency_n1_f32(
    bm_gpu_power *ctx, const bm_power_cont_desc *desc, void *bf_ptr,
    void *bt_ptr, void *bb_ptr, void *fm_ptr, void *xb_ptr, void *oi_ptr,
    void *f0_ptr, void *ml_ptr, void *wb_ptr, void *ov_ptr, void *sv_ptr,
    void *is_ptr, void *lo_ptr, void *pf_ptr, const bm_power_params *params,
    bm_power_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_power_cont_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_power_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> bf_b = (__bridge id<MTLBuffer>)bf_ptr;
        id<MTLBuffer> bt_b = (__bridge id<MTLBuffer>)bt_ptr;
        id<MTLBuffer> bb_b = (__bridge id<MTLBuffer>)bb_ptr;
        id<MTLBuffer> fm_b = (__bridge id<MTLBuffer>)fm_ptr;
        id<MTLBuffer> xb_b = (__bridge id<MTLBuffer>)xb_ptr;
        id<MTLBuffer> oi_b = (__bridge id<MTLBuffer>)oi_ptr;
        id<MTLBuffer> f0_b = (__bridge id<MTLBuffer>)f0_ptr;
        id<MTLBuffer> ml_b = (__bridge id<MTLBuffer>)ml_ptr;
        id<MTLBuffer> wb_b = (__bridge id<MTLBuffer>)wb_ptr;
        id<MTLBuffer> ov_b = (__bridge id<MTLBuffer>)ov_ptr;
        id<MTLBuffer> sv_b = (__bridge id<MTLBuffer>)sv_ptr;
        id<MTLBuffer> is_b = (__bridge id<MTLBuffer>)is_ptr;
        id<MTLBuffer> lo_b = (__bridge id<MTLBuffer>)lo_ptr;
        id<MTLBuffer> pf_b = (__bridge id<MTLBuffer>)pf_ptr;

        const uint64_t n = desc->n_buses, m = desc->n_branches;
        const uint64_t k = desc->n_outages, b = desc->n_scenarios;
        const uint64_t m4 = m * 4ull, k4 = k * 4ull, bk4 = b * k * 4ull;
        const uint64_t nn4 = n * n * 4ull, bm4 = b * m * 4ull;
        const uint64_t km4 = k * m * 4ull, bkm4 = b * k * m * 4ull;
        if (!check_range(bf_b, ctx->dev, 0u, m4) ||
            !check_range(bt_b, ctx->dev, 0u, m4) ||
            !check_range(bb_b, ctx->dev, 0u, m4) ||
            !check_range(fm_b, ctx->dev, 0u, m4) ||
            !check_range(xb_b, ctx->dev, 0u, nn4) ||
            !check_range(oi_b, ctx->dev, 0u, k4) ||
            !check_range(f0_b, ctx->dev, 0u, bm4) ||
            !check_range(ml_b, ctx->dev, 0u, bk4) ||
            !check_range(wb_b, ctx->dev, 0u, bk4) ||
            !check_range(ov_b, ctx->dev, 0u, bk4) ||
            !check_range(sv_b, ctx->dev, 0u, bk4) ||
            !check_range(is_b, ctx->dev, 0u, k4) ||
            (lo_b && !check_range(lo_b, ctx->dev, 0u, km4)) ||
            (pf_b && !check_range(pf_b, ctx->dev, 0u, bkm4))) {
            return BM_ERR_ARG;
        }
        const pwr_mtl_range outs[] = {
            {ml_b, 0u, bk4}, {wb_b, 0u, bk4}, {ov_b, 0u, bk4}, {sv_b, 0u, bk4},
            {is_b, 0u, k4},  {lo_b, 0u, lo_b ? km4 : 0ull},
            {pf_b, 0u, pf_b ? bkm4 : 0ull},
        };
        const pwr_mtl_range ins[] = {
            {bf_b, 0u, m4},  {bt_b, 0u, m4}, {bb_b, 0u, m4}, {fm_b, 0u, m4},
            {xb_b, 0u, nn4}, {oi_b, 0u, k4}, {f0_b, 0u, bm4},
        };
        if (check_mtl_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                               sizeof ins / sizeof ins[0])) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(bf_b) || is_private_buf(bt_b) ||
            is_private_buf(bb_b) || is_private_buf(fm_b) ||
            is_private_buf(xb_b) || is_private_buf(oi_b) ||
            is_private_buf(f0_b) || is_private_buf(ml_b) ||
            is_private_buf(wb_b) || is_private_buf(ov_b) ||
            is_private_buf(sv_b) || is_private_buf(is_b) ||
            is_private_buf(lo_b) || is_private_buf(pf_b);
        if ((ctx->mode == BM_POWER_CPU || ctx->mode == BM_POWER_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        if (ctx->mode == BM_POWER_CPU) {
            return bm_cpu_power_contingency_n1_f32(
                desc, (const uint32_t *)bf_b.contents,
                (const uint32_t *)bt_b.contents, (const float *)bb_b.contents,
                (const float *)fm_b.contents, (const float *)xb_b.contents,
                (const uint32_t *)oi_b.contents, (const float *)f0_b.contents,
                (float *)ml_b.contents, (uint32_t *)wb_b.contents,
                (uint32_t *)ov_b.contents, (float *)sv_b.contents,
                (uint32_t *)is_b.contents,
                lo_b ? (float *)lo_b.contents : NULL,
                pf_b ? (float *)pf_b.contents : NULL, params, info);
        }

        // Strict 128B cache-line-disjoint middle-axis plane guard for B > 1!
        const int can_split_plane =
            (desc->n_scenarios == 1u) ||
            (((desc->n_outages & 31u) == 0u) &&
             (pf_b == nil || (((uint64_t)desc->n_outages * desc->n_branches * 4ull) & 127ull) == 0ull));
        const int try_hetero =
            !any_priv && can_split_plane &&
            (ctx->mode == BM_POWER_HETERO ||
             (ctx->mode == BM_POWER_AUTO && desc->n_outages >= 64u &&
              (uint64_t)desc->n_outages * m >= 65536ull));
        if (try_hetero) {
            const uint64_t key =
                mix_key(desc->n_outages, desc->n_branches,
                        ((uint64_t)desc->n_buses << 16) | desc->n_scenarios,
                        params ? params->threads : 0u);
            const double work = (double)b * (double)k * (double)m;
            pthread_mutex_lock(&ctx->lock);
            double frac = 0.0;
            const int path = hetero_select_path(ctx, PWR_OP_CONT, key, &frac);
            const int cal_wait = hetero_want_cal_wait(ctx, PWR_OP_CONT, key);
            const uint64_t g_items =
                (path == 0) ? choose_gpu_items(desc->n_outages, frac, 32ull)
                            : 0ull;
            if (path == 1) {
                pthread_mutex_unlock(&ctx->lock);
                const uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_power_contingency_n1_f32(
                    desc, (const uint32_t *)bf_b.contents,
                    (const uint32_t *)bt_b.contents,
                    (const float *)bb_b.contents, (const float *)fm_b.contents,
                    (const float *)xb_b.contents,
                    (const uint32_t *)oi_b.contents,
                    (const float *)f0_b.contents, (float *)ml_b.contents,
                    (uint32_t *)wb_b.contents, (uint32_t *)ov_b.contents,
                    (float *)sv_b.contents, (uint32_t *)is_b.contents,
                    lo_b ? (float *)lo_b.contents : NULL,
                    pf_b ? (float *)pf_b.contents : NULL, params, info);
                const uint64_t dt = bm_cpu_now_ns() - t0;
                if (st == BM_OK) {
                    pthread_mutex_lock(&ctx->lock);
                    hetero_record_cpu_only(ctx, PWR_OP_CONT, key, work, dt);
                    pthread_mutex_unlock(&ctx->lock);
                }
                return st;
            }
            if (path == 0 && g_items > 0ull && g_items < desc->n_outages) {
                const uint64_t tw0 = bm_cpu_now_ns();
                const uint32_t split = (uint32_t)g_items;
                st = bm_power_validate_cont(
                    desc, (const uint32_t *)bf_b.contents,
                    (const uint32_t *)bt_b.contents,
                    (const float *)bb_b.contents, (const float *)fm_b.contents,
                    (const float *)xb_b.contents,
                    (const uint32_t *)oi_b.contents,
                    (const float *)f0_b.contents);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                cont_sc_b sb;
                if (!cont_prep_scratch(ctx->sync_sc, ctx->dev, &sb)) {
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
                cont_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, split, 0, bf_b,
                                 0u, bt_b, 0u, bb_b, 0u, fm_b, 0u, xb_b, 0u,
                                 oi_b, 0u, f0_b, 0u, ml_b, 0u, wb_b, 0u, ov_b,
                                 0u, sv_b, 0u, is_b, 0u, lo_b, 0u, pf_b, 0u,
                                 nil, 0u);
                [enc endEncoding];
                const int need_ts = (info != NULL) || cal_wait;
                uint64_t sig = 0ull;
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];

                const uint64_t tc0 = bm_cpu_now_ns();
                const uint32_t nt = resolve_threads(
                    params, (uint64_t)b * (desc->n_outages - split) * m * 8ull);
                bm_status cst = bm_power_cpu_cont_range(
                    desc, (const uint32_t *)bf_b.contents,
                    (const uint32_t *)bt_b.contents,
                    (const float *)bb_b.contents, (const float *)fm_b.contents,
                    (const float *)xb_b.contents,
                    (const uint32_t *)oi_b.contents,
                    (const float *)f0_b.contents, split, desc->n_outages,
                    (float *)ml_b.contents, (uint32_t *)wb_b.contents,
                    (uint32_t *)ov_b.contents, (float *)sv_b.contents,
                    (uint32_t *)is_b.contents,
                    lo_b ? (float *)lo_b.contents : NULL,
                    pf_b ? (float *)pf_b.contents : NULL, nt);
                const uint64_t cpu_ns = bm_cpu_now_ns() - tc0;

                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        const CFTimeInterval gs = cb.GPUStartTime,
                                             ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst != BM_OK) [cb waitUntilCompleted];
                    else if (cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
                if (gst == BM_OK) {
                    gst = flags_status(*(const uint32_t *)sb.st_buf.contents);
                }
                st = merge_err(gst, cst);
                if (st == BM_OK) {
                    hetero_record_split(ctx, PWR_OP_CONT, key, work, split,
                                        desc->n_outages, (uint64_t)gpu_ns,
                                        cpu_ns, wall_ns, need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (st != BM_OK) return st;
                fill_cont_info(info, desc, split, desc->n_outages - split,
                               gpu_ns, 0, ml_b, ov_b, is_b);
                return BM_OK;
            }
            const uint64_t tw0 = bm_cpu_now_ns();
            cont_sc_b sb;
            if (!cont_prep_scratch(ctx->sync_sc, ctx->dev, &sb)) {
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
            cont_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_outages, 1,
                             bf_b, 0u, bt_b, 0u, bb_b, 0u, fm_b, 0u, xb_b, 0u,
                             oi_b, 0u, f0_b, 0u, ml_b, 0u, wb_b, 0u, ov_b, 0u,
                             sv_b, 0u, is_b, 0u, lo_b, 0u, pf_b, 0u, nil, 0u);
            [enc endEncoding];
            double gpu_ns = 0.0;
            st = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            if (st == BM_OK) {
                st = flags_status(*(const uint32_t *)sb.st_buf.contents);
            }
            if (st == BM_OK && path == 2) {
                hetero_record_gpu_only(ctx, PWR_OP_CONT, key, work, wall_ns);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st != BM_OK) return st;
            fill_cont_info(info, desc, desc->n_outages, 0ull, gpu_ns, 0, ml_b,
                           ov_b, is_b);
            return BM_OK;
        }

        pthread_mutex_lock(&ctx->lock);
        cont_sc_b sb;
        if (!cont_prep_scratch(ctx->sync_sc, ctx->dev, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        cont_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_outages, 1,
                         bf_b, 0u, bt_b, 0u, bb_b, 0u, fm_b, 0u, xb_b, 0u, oi_b,
                         0u, f0_b, 0u, ml_b, 0u, wb_b, 0u, ov_b, 0u, sv_b, 0u,
                         is_b, 0u, lo_b, 0u, pf_b, 0u, nil, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
        if (st == BM_OK) {
            st = flags_status(*(const uint32_t *)sb.st_buf.contents);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        fill_cont_info(info, desc, desc->n_outages, 0ull, gpu_ns, any_priv,
                       ml_b, ov_b, is_b);
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched DC Optimal Power Flow (DC-OPF) & Exact LMPs
// ---------------------------------------------------------------------------

typedef struct dcopf_sc_b {
    id<MTLBuffer> st_buf, dummy;
    id<MTLBuffer> scales, meta_f, meta_u, c2_s, c1_s, a_con, q_admm, q_inv, m_at;
    id<MTLBuffer> a_con_t;
    id<MTLBuffer> p_lo, p_hi, l_con, u_con, zp, yp, pt, zc, yc;
    id<MTLBuffer> active, err_buf, act_cnt, ind;
} dcopf_sc_b;

static int dcopf_use_tg(const bm_power_dcopf_desc *desc)
{
    return desc->n_gens <= 64u && (desc->n_branches + 1u) <= 512u &&
           desc->n_buses <= 256u;
}

static int dcopf_prep_host_scratch(BmPowerScratch *sc, id<MTLDevice> dev,
                                   const bm_power_dcopf_desc *desc,
                                   dcopf_sc_b *out)
{
    *out = (dcopf_sc_b){0};
    uint64_t tot = 0ull;
    const uint64_t g = desc->n_gens, nc = desc->n_branches + 1ull;
    const uint64_t g4 = g * 4ull, gg4 = g * g * 4ull, ncg4 = nc * g * 4ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, 64ull) || !scratch_add(&tot, g4) ||
        !scratch_add(&tot, gg4) || !scratch_add(&tot, ncg4) ||
        !scratch_add(&tot, ncg4)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    out->meta_f = ensure_sh(sc, dev, SC_S_0, 64ull);
    out->c1_s = ensure_sh(sc, dev, SC_S_1, g4);
    out->q_inv = ensure_sh(sc, dev, SC_S_2, gg4);
    out->m_at = ensure_sh(sc, dev, SC_S_3, ncg4);
    out->a_con_t = ensure_sh(sc, dev, SC_S_4, ncg4);
    return out->st_buf && out->dummy && out->meta_f && out->c1_s &&
           out->q_inv && out->m_at && out->a_con_t;
}

static void dcopf_encode_host_tg(
    id<MTLComputeCommandEncoder> enc, pwr_gpu_cache *c, const dcopf_sc_b *sb,
    const bm_power_dcopf_desc *desc, uint32_t s_lo, uint32_t s_hi,
    id<MTLBuffer> bf_b, id<MTLBuffer> bt_b, id<MTLBuffer> bb_b,
    id<MTLBuffer> fm_b, id<MTLBuffer> xb_b, id<MTLBuffer> gb_b,
    id<MTLBuffer> c2_b, id<MTLBuffer> c1_b, id<MTLBuffer> pmn_b,
    id<MTLBuffer> pmx_b, id<MTLBuffer> pld_b, id<MTLBuffer> pgo_b,
    id<MTLBuffer> tho_b, id<MTLBuffer> flo_b, id<MTLBuffer> lmpo_b,
    id<MTLBuffer> cgo_b, id<MTLBuffer> obo_b, id<MTLBuffer> pro_b,
    id<MTLBuffer> dro_b, id<MTLBuffer> cvo_b)
{
    const uint32_t span = s_hi - s_lo;
    const uint32_t g = desc->n_gens, nc = desc->n_branches + 1u;
    pwr_dcopf_p p = {desc->n_buses, desc->n_branches, g, desc->n_scenarios,
                     s_lo, s_hi, desc->slack_bus, desc->max_iters, desc->tol,
                     desc->rho, desc->alpha, 0u, 0u, 0u, 0u, 0u};
    *(uint32_t *)sb->st_buf.contents = 0u;
    const int use4 = (nc <= 256u && span >= 200u);
    const NSUInteger tg_bytes =
        use4 ? (((NSUInteger)2u * g + nc + 128u + (NSUInteger)2u * desc->n_buses) * 16u)
             : (((((NSUInteger)7u * g + (NSUInteger)5u * nc +
                  (NSUInteger)2u * desc->n_buses + 128u) * 4u) + 15u) &
                ~(NSUInteger)15u);
    [enc setComputePipelineState:c->pso[use4 ? K_DCOPF_TG4_SOLVE : K_DCOPF_TG_SOLVE]];
    [enc setBuffer:bf_b offset:0u atIndex:0];
    [enc setBuffer:bt_b offset:0u atIndex:1];
    [enc setBuffer:bb_b offset:0u atIndex:2];
    [enc setBuffer:fm_b offset:0u atIndex:3];
    [enc setBuffer:xb_b offset:0u atIndex:4];
    [enc setBuffer:gb_b offset:0u atIndex:5];
    [enc setBuffer:c2_b offset:0u atIndex:6];
    [enc setBuffer:c1_b offset:0u atIndex:7];
    [enc setBuffer:pmn_b offset:0u atIndex:8];
    [enc setBuffer:pmx_b offset:0u atIndex:9];
    [enc setBuffer:pld_b offset:0u atIndex:10];
    [enc setBuffer:sb->meta_f offset:0u atIndex:11];
    [enc setBuffer:sb->c1_s offset:0u atIndex:12];
    [enc setBuffer:sb->q_inv offset:0u atIndex:13];
    [enc setBuffer:sb->m_at offset:0u atIndex:14];
    [enc setBuffer:sb->a_con_t offset:0u atIndex:15];
    [enc setBuffer:pgo_b offset:0u atIndex:16];
    [enc setBuffer:tho_b offset:0u atIndex:17];
    [enc setBuffer:flo_b offset:0u atIndex:18];
    [enc setBuffer:lmpo_b offset:0u atIndex:19];
    [enc setBuffer:cgo_b offset:0u atIndex:20];
    [enc setBuffer:obo_b offset:0u atIndex:21];
    [enc setBuffer:pro_b offset:0u atIndex:22];
    [enc setBuffer:dro_b offset:0u atIndex:23];
    [enc setBuffer:cvo_b offset:0u atIndex:24];
    [enc setBuffer:sb->st_buf offset:0u atIndex:25];
    [enc setBytes:&p length:sizeof p atIndex:26];
    [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(use4 ? div_up_u32(span, 4u) : span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

static int dcopf_prep_scratch(BmPowerScratch *sc, id<MTLDevice> dev,
                              const bm_power_dcopf_desc *desc, uint32_t span,
                              dcopf_sc_b *out)
{
    *out = (dcopf_sc_b){0};
    uint64_t tot = 0ull;
    const uint64_t g = desc->n_gens, nc = desc->n_branches + 1ull;
    const uint64_t g4 = g * 4ull, gg4 = g * g * 4ull, ncg4 = nc * g * 4ull;
    if (dcopf_use_tg(desc)) {
        if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
            !scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
            !scratch_add(&tot, 64ull) || !scratch_add(&tot, g4) ||
            !scratch_add(&tot, g4) || !scratch_add(&tot, ncg4) ||
            !scratch_add(&tot, gg4) || !scratch_add(&tot, gg4) ||
            !scratch_add(&tot, ncg4) || !scratch_add(&tot, ncg4)) {
            return 0;
        }
        out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
        out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
        out->scales = ensure_priv(sc, dev, SC_P_0, 64ull);
        out->meta_f = ensure_priv(sc, dev, SC_P_1, 64ull);
        out->meta_u = ensure_priv(sc, dev, SC_P_2, 64ull);
        out->c2_s = ensure_priv(sc, dev, SC_P_3, g4);
        out->c1_s = ensure_priv(sc, dev, SC_P_4, g4);
        out->a_con = ensure_priv(sc, dev, SC_P_5, ncg4);
        out->q_admm = ensure_priv(sc, dev, SC_P_6, gg4);
        out->q_inv = ensure_priv(sc, dev, SC_P_7, gg4);
        out->m_at = ensure_priv(sc, dev, SC_P_8, ncg4);
        out->a_con_t = ensure_priv(sc, dev, SC_P_9, ncg4);
        return out->st_buf && out->dummy && out->scales && out->meta_f &&
               out->meta_u && out->c2_s && out->c1_s && out->a_con &&
               out->q_admm && out->q_inv && out->m_at && out->a_con_t;
    }
    const uint64_t sg4 = (uint64_t)span * g * 4ull;
    const uint64_t snc4 = (uint64_t)span * nc * 4ull;
    const uint64_t s4 = (uint64_t)span * 4ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, 64ull) || !scratch_add(&tot, g4) ||
        !scratch_add(&tot, g4) || !scratch_add(&tot, ncg4) ||
        !scratch_add(&tot, gg4) || !scratch_add(&tot, gg4) ||
        !scratch_add(&tot, ncg4) || !scratch_add(&tot, sg4) ||
        !scratch_add(&tot, sg4) || !scratch_add(&tot, snc4) ||
        !scratch_add(&tot, snc4) || !scratch_add(&tot, sg4) ||
        !scratch_add(&tot, sg4) || !scratch_add(&tot, sg4) ||
        !scratch_add(&tot, snc4) || !scratch_add(&tot, snc4) ||
        !scratch_add(&tot, s4) || !scratch_add(&tot, s4) ||
        !scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull)) {
        return 0;
    }
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    out->scales = ensure_priv(sc, dev, SC_P_0, 64ull);
    out->meta_f = ensure_priv(sc, dev, SC_P_1, 64ull);
    out->meta_u = ensure_priv(sc, dev, SC_P_2, 64ull);
    out->c2_s = ensure_priv(sc, dev, SC_P_3, g4);
    out->c1_s = ensure_priv(sc, dev, SC_P_4, g4);
    out->a_con = ensure_priv(sc, dev, SC_P_5, ncg4);
    out->q_admm = ensure_priv(sc, dev, SC_P_6, gg4);
    out->q_inv = ensure_priv(sc, dev, SC_P_7, gg4);
    out->m_at = ensure_priv(sc, dev, SC_P_8, ncg4);
    out->p_lo = ensure_priv(sc, dev, SC_P_9, sg4);
    out->p_hi = ensure_priv(sc, dev, SC_P_10, sg4);
    out->l_con = ensure_priv(sc, dev, SC_P_11, snc4);
    out->u_con = ensure_priv(sc, dev, SC_P_12, snc4);
    out->zp = ensure_priv(sc, dev, SC_P_13, sg4);
    out->yp = ensure_priv(sc, dev, SC_P_14, sg4);
    out->pt = ensure_priv(sc, dev, SC_P_15, sg4);
    out->zc = ensure_priv(sc, dev, SC_P_16, snc4);
    out->yc = ensure_priv(sc, dev, SC_P_17, snc4);
    out->active = ensure_priv(sc, dev, SC_P_18, s4);
    out->err_buf = ensure_priv(sc, dev, SC_P_19, s4);
    out->act_cnt = ensure_priv(sc, dev, SC_P_20, 64ull);
    out->ind = ensure_priv(sc, dev, SC_P_21, 64ull);
    return out->st_buf && out->dummy && out->scales && out->meta_f &&
           out->meta_u && out->c2_s && out->c1_s && out->a_con && out->q_admm &&
           out->q_inv && out->m_at && out->p_lo && out->p_hi && out->l_con &&
           out->u_con && out->zp && out->yp && out->pt && out->zc && out->yc &&
           out->active && out->err_buf && out->act_cnt && out->ind;
}

static void dcopf_encode_core(
    id<MTLComputeCommandEncoder> enc, pwr_gpu_cache *c, const dcopf_sc_b *sb,
    const bm_power_dcopf_desc *desc, uint32_t s_lo, uint32_t s_hi,
    id<MTLBuffer> bf_b, size_t bf_o, id<MTLBuffer> bt_b, size_t bt_o,
    id<MTLBuffer> bb_b, size_t bb_o, id<MTLBuffer> fm_b, size_t fm_o,
    id<MTLBuffer> xb_b, size_t xb_o, id<MTLBuffer> gb_b, size_t gb_o,
    id<MTLBuffer> c2_b, size_t c2_o, id<MTLBuffer> c1_b, size_t c1_o,
    id<MTLBuffer> pmn_b, size_t pmn_o, id<MTLBuffer> pmx_b, size_t pmx_o,
    id<MTLBuffer> pld_b, size_t pld_o, id<MTLBuffer> pgo_b, size_t pgo_o,
    id<MTLBuffer> tho_b, size_t tho_o, id<MTLBuffer> flo_b, size_t flo_o,
    id<MTLBuffer> lmpo_b, size_t lmpo_o, id<MTLBuffer> cgo_b, size_t cgo_o,
    id<MTLBuffer> obo_b, size_t obo_o, id<MTLBuffer> pro_b, size_t pro_o,
    id<MTLBuffer> dro_b, size_t dro_o, id<MTLBuffer> cvo_b, size_t cvo_o,
    id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t span = s_hi - s_lo;
    const uint32_t g = desc->n_gens;
    const uint32_t nc = desc->n_branches + 1u;
    pwr_dcopf_p p = {desc->n_buses, desc->n_branches, g, desc->n_scenarios,
                     s_lo, s_hi, desc->slack_bus, desc->max_iters, desc->tol,
                     desc->rho, desc->alpha, 0u, 0u, 0u, 0u, 0u};

    const int use_tg = dcopf_use_tg(desc);
    enc_zero_u32(enc, c, sb->st_buf, 0u, 8u);
    enc_zero_u32(enc, c, sb->scales, 0u, 8u);
    if (!use_tg) enc_zero_u32(enc, c, sb->err_buf, 0u, span);

    // Validate all inputs & compute global p_scale / c_scale.
    uint64_t vn = desc->n_branches;
    if (g > vn) vn = g;
    const uint64_t nn = (uint64_t)desc->n_buses * desc->n_buses;
    const uint64_t bg = (uint64_t)desc->n_scenarios * g;
    const uint64_t bn = (uint64_t)desc->n_scenarios * desc->n_buses;
    if (nn > vn) vn = nn;
    if (bg > vn) vn = bg;
    if (bn > vn) vn = bn;
    if (vn > 65536ull) vn = 65536ull;
    [enc setComputePipelineState:c->pso[K_VAL_DCOPF]];
    [enc setBuffer:bf_b offset:bf_o atIndex:0];
    [enc setBuffer:bt_b offset:bt_o atIndex:1];
    [enc setBuffer:bb_b offset:bb_o atIndex:2];
    [enc setBuffer:fm_b offset:fm_o atIndex:3];
    [enc setBuffer:xb_b offset:xb_o atIndex:4];
    [enc setBuffer:gb_b offset:gb_o atIndex:5];
    [enc setBuffer:c2_b offset:c2_o atIndex:6];
    [enc setBuffer:c1_b offset:c1_o atIndex:7];
    [enc setBuffer:pmn_b offset:pmn_o atIndex:8];
    [enc setBuffer:pmx_b offset:pmx_o atIndex:9];
    [enc setBuffer:pld_b offset:pld_o atIndex:10];
    [enc setBuffer:sb->scales offset:0u atIndex:11];
    [enc setBuffer:sb->st_buf offset:0u atIndex:12];
    [enc setBytes:&p length:sizeof p atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32((uint32_t)vn, PWR_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

    // Build scaled A_con and Q_admm.
    [enc setComputePipelineState:c->pso[K_DCOPF_BUILD_MAT]];
    [enc setBuffer:bf_b offset:bf_o atIndex:0];
    [enc setBuffer:bt_b offset:bt_o atIndex:1];
    [enc setBuffer:bb_b offset:bb_o atIndex:2];
    [enc setBuffer:xb_b offset:xb_o atIndex:3];
    [enc setBuffer:gb_b offset:gb_o atIndex:4];
    [enc setBuffer:c2_b offset:c2_o atIndex:5];
    [enc setBuffer:c1_b offset:c1_o atIndex:6];
    [enc setBuffer:sb->scales offset:0u atIndex:7];
    [enc setBuffer:sb->meta_f offset:0u atIndex:8];
    [enc setBuffer:sb->meta_u offset:0u atIndex:9];
    [enc setBuffer:sb->c2_s offset:0u atIndex:10];
    [enc setBuffer:sb->c1_s offset:0u atIndex:11];
    [enc setBuffer:sb->a_con offset:0u atIndex:12];
    [enc setBuffer:sb->q_admm offset:0u atIndex:13];
    [enc setBuffer:sb->st_buf offset:0u atIndex:14];
    [enc setBytes:&p length:sizeof p atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

    // Invert Q_admm -> Q_inv.
    uint32_t dim0 = 0u;
    [enc setComputePipelineState:c->pso[K_DENSE_INVERT]];
    [enc setBuffer:sb->q_admm offset:0u atIndex:0];
    [enc setBuffer:sb->q_inv offset:0u atIndex:1];
    [enc setBuffer:sb->meta_u offset:0u atIndex:2];
    [enc setBytes:&dim0 length:sizeof dim0 atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

    // M_At = Q_inv * A_con^T (and transposed M_At_T + A_con_T when use_tg).
    p.check_conv = use_tg ? 1u : 0u;
    [enc setComputePipelineState:c->pso[K_DCOPF_MAT_AT]];
    [enc setBuffer:sb->q_inv offset:0u atIndex:0];
    [enc setBuffer:sb->a_con offset:0u atIndex:1];
    [enc setBuffer:sb->m_at offset:0u atIndex:2];
    [enc setBuffer:(use_tg ? sb->a_con_t : sb->dummy) offset:0u atIndex:3];
    [enc setBuffer:sb->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(g * nc, PWR_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

    if (use_tg && nc <= 256u && span >= 200u) {
        // 4-scenario-per-TG register-blocked persistent TG-SRAM Init + ADMM + Post!
        const NSUInteger tg_f4 =
            (NSUInteger)2u * g + (NSUInteger)nc + 128u +
            (NSUInteger)2u * desc->n_buses;
        const NSUInteger tg_bytes = tg_f4 * 16u;
        [enc setComputePipelineState:c->pso[K_DCOPF_TG4_SOLVE]];
        [enc setBuffer:bf_b offset:bf_o atIndex:0];
        [enc setBuffer:bt_b offset:bt_o atIndex:1];
        [enc setBuffer:bb_b offset:bb_o atIndex:2];
        [enc setBuffer:fm_b offset:fm_o atIndex:3];
        [enc setBuffer:xb_b offset:xb_o atIndex:4];
        [enc setBuffer:gb_b offset:gb_o atIndex:5];
        [enc setBuffer:c2_b offset:c2_o atIndex:6];
        [enc setBuffer:c1_b offset:c1_o atIndex:7];
        [enc setBuffer:pmn_b offset:pmn_o atIndex:8];
        [enc setBuffer:pmx_b offset:pmx_o atIndex:9];
        [enc setBuffer:pld_b offset:pld_o atIndex:10];
        [enc setBuffer:sb->meta_f offset:0u atIndex:11];
        [enc setBuffer:sb->c1_s offset:0u atIndex:12];
        [enc setBuffer:sb->q_inv offset:0u atIndex:13];
        [enc setBuffer:sb->m_at offset:0u atIndex:14];
        [enc setBuffer:sb->a_con_t offset:0u atIndex:15];
        [enc setBuffer:pgo_b offset:pgo_o atIndex:16];
        [enc setBuffer:tho_b offset:tho_o atIndex:17];
        [enc setBuffer:flo_b offset:flo_o atIndex:18];
        [enc setBuffer:lmpo_b offset:lmpo_o atIndex:19];
        [enc setBuffer:cgo_b offset:cgo_o atIndex:20];
        [enc setBuffer:obo_b offset:obo_o atIndex:21];
        [enc setBuffer:pro_b offset:pro_o atIndex:22];
        [enc setBuffer:dro_b offset:dro_o atIndex:23];
        [enc setBuffer:cvo_b offset:cvo_o atIndex:24];
        [enc setBuffer:sb->st_buf offset:0u atIndex:25];
        [enc setBytes:&p length:sizeof p atIndex:26];
        [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(span, 4u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else if (use_tg) {
        // Persistent single-dispatch TG-SRAM Init + ADMM + Post!
        const NSUInteger tg_floats =
            (NSUInteger)7u * g + (NSUInteger)5u * nc +
            (NSUInteger)2u * desc->n_buses + 128u;
        const NSUInteger tg_bytes = ((tg_floats * 4u) + 15u) & ~(NSUInteger)15u;
        [enc setComputePipelineState:c->pso[K_DCOPF_TG_SOLVE]];
        [enc setBuffer:bf_b offset:bf_o atIndex:0];
        [enc setBuffer:bt_b offset:bt_o atIndex:1];
        [enc setBuffer:bb_b offset:bb_o atIndex:2];
        [enc setBuffer:fm_b offset:fm_o atIndex:3];
        [enc setBuffer:xb_b offset:xb_o atIndex:4];
        [enc setBuffer:gb_b offset:gb_o atIndex:5];
        [enc setBuffer:c2_b offset:c2_o atIndex:6];
        [enc setBuffer:c1_b offset:c1_o atIndex:7];
        [enc setBuffer:pmn_b offset:pmn_o atIndex:8];
        [enc setBuffer:pmx_b offset:pmx_o atIndex:9];
        [enc setBuffer:pld_b offset:pld_o atIndex:10];
        [enc setBuffer:sb->meta_f offset:0u atIndex:11];
        [enc setBuffer:sb->c1_s offset:0u atIndex:12];
        [enc setBuffer:sb->q_inv offset:0u atIndex:13];
        [enc setBuffer:sb->m_at offset:0u atIndex:14];
        [enc setBuffer:sb->a_con_t offset:0u atIndex:15];
        [enc setBuffer:pgo_b offset:pgo_o atIndex:16];
        [enc setBuffer:tho_b offset:tho_o atIndex:17];
        [enc setBuffer:flo_b offset:flo_o atIndex:18];
        [enc setBuffer:lmpo_b offset:lmpo_o atIndex:19];
        [enc setBuffer:cgo_b offset:cgo_o atIndex:20];
        [enc setBuffer:obo_b offset:obo_o atIndex:21];
        [enc setBuffer:pro_b offset:pro_o atIndex:22];
        [enc setBuffer:dro_b offset:dro_o atIndex:23];
        [enc setBuffer:cvo_b offset:cvo_o atIndex:24];
        [enc setBuffer:sb->st_buf offset:0u atIndex:25];
        [enc setBytes:&p length:sizeof p atIndex:26];
        [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
    // Initialize per-scenario bounds & ADMM state.
    [enc setComputePipelineState:c->pso[K_DCOPF_INIT]];
    [enc setBuffer:bf_b offset:bf_o atIndex:0];
    [enc setBuffer:bt_b offset:bt_o atIndex:1];
    [enc setBuffer:bb_b offset:bb_o atIndex:2];
    [enc setBuffer:fm_b offset:fm_o atIndex:3];
    [enc setBuffer:xb_b offset:xb_o atIndex:4];
    [enc setBuffer:pmn_b offset:pmn_o atIndex:5];
    [enc setBuffer:pmx_b offset:pmx_o atIndex:6];
    [enc setBuffer:pld_b offset:pld_o atIndex:7];
    [enc setBuffer:sb->a_con offset:0u atIndex:8];
    [enc setBuffer:sb->meta_f offset:0u atIndex:9];
    [enc setBuffer:sb->p_lo offset:0u atIndex:10];
    [enc setBuffer:sb->p_hi offset:0u atIndex:11];
    [enc setBuffer:sb->l_con offset:0u atIndex:12];
    [enc setBuffer:sb->u_con offset:0u atIndex:13];
    [enc setBuffer:sb->zp offset:0u atIndex:14];
    [enc setBuffer:sb->yp offset:0u atIndex:15];
    [enc setBuffer:sb->zc offset:0u atIndex:16];
    [enc setBuffer:sb->yc offset:0u atIndex:17];
    [enc setBuffer:sb->active offset:0u atIndex:18];
    [enc setBuffer:sb->st_buf offset:0u atIndex:19];
    [enc setBytes:&p length:sizeof p atIndex:20];
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

    const uint32_t gy = div_up_u32(span, 32u);
    const uint32_t gxp = div_up_u32(g, 32u);
    const uint32_t gxv = div_up_u32(nc, 32u);
    const uint32_t grid_p[3] = {gxp, gy, 1u};
    const uint32_t grid_v[3] = {gxv, gy, 1u};

    // Seed indirect dispatch grids via act_cnt = active[0] (non-zero unless st != 0).
    [enc setComputePipelineState:c->pso[K_SET_IND_GRID]];
    [enc setBuffer:sb->active offset:0u atIndex:0];
    [enc setBuffer:sb->st_buf offset:0u atIndex:1];
    [enc setBuffer:sb->ind offset:0u atIndex:2];
    [enc setBytes:grid_p length:sizeof grid_p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    [enc setBuffer:sb->ind offset:16u atIndex:2];
    [enc setBytes:grid_v length:sizeof grid_v atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    // Batched ADMM loop inside ONE single compute encoder.
    for (uint32_t it = 0u; it < desc->max_iters; it++) {
        const uint32_t chk =
            (((it & 15u) == 15u) || (it + 1u == desc->max_iters)) ? 1u : 0u;
        p.cur_iter = it;
        p.check_conv = chk;

        [enc setComputePipelineState:c->pso[K_DCOPF_P_STEP]];
        [enc setBuffer:sb->q_inv offset:0u atIndex:0];
        [enc setBuffer:sb->m_at offset:0u atIndex:1];
        [enc setBuffer:sb->c1_s offset:0u atIndex:2];
        [enc setBuffer:sb->p_lo offset:0u atIndex:3];
        [enc setBuffer:sb->p_hi offset:0u atIndex:4];
        [enc setBuffer:sb->meta_f offset:0u atIndex:5];
        [enc setBuffer:sb->zp offset:0u atIndex:6];
        [enc setBuffer:sb->yp offset:0u atIndex:7];
        [enc setBuffer:sb->zc offset:0u atIndex:8];
        [enc setBuffer:sb->yc offset:0u atIndex:9];
        [enc setBuffer:sb->pt offset:0u atIndex:10];
        [enc setBuffer:sb->active offset:0u atIndex:11];
        [enc setBuffer:sb->err_buf offset:0u atIndex:12];
        [enc setBuffer:sb->st_buf offset:0u atIndex:13];
        [enc setBytes:&p length:sizeof p atIndex:14];
        [enc dispatchThreadgroupsWithIndirectBuffer:sb->ind
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_DCOPF_V_STEP]];
        [enc setBuffer:sb->pt offset:0u atIndex:0];
        [enc setBuffer:sb->a_con offset:0u atIndex:1];
        [enc setBuffer:sb->l_con offset:0u atIndex:2];
        [enc setBuffer:sb->u_con offset:0u atIndex:3];
        [enc setBuffer:sb->meta_f offset:0u atIndex:4];
        [enc setBuffer:sb->zc offset:0u atIndex:5];
        [enc setBuffer:sb->yc offset:0u atIndex:6];
        [enc setBuffer:sb->active offset:0u atIndex:7];
        [enc setBuffer:sb->err_buf offset:0u atIndex:8];
        [enc setBuffer:sb->st_buf offset:0u atIndex:9];
        [enc setBytes:&p length:sizeof p atIndex:10];
        [enc dispatchThreadgroupsWithIndirectBuffer:sb->ind
                               indirectBufferOffset:16u
                              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

        if (chk != 0u && it + 1u < desc->max_iters) {
            enc_zero_u32(enc, c, sb->act_cnt, 0u, 1u);
            [enc setComputePipelineState:c->pso[K_DCOPF_CHECK]];
            [enc setBuffer:sb->active offset:0u atIndex:0];
            [enc setBuffer:sb->err_buf offset:0u atIndex:1];
            [enc setBuffer:sb->act_cnt offset:0u atIndex:2];
            [enc setBytes:&p length:sizeof p atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(span, PWR_TG), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_SET_IND_GRID]];
            [enc setBuffer:sb->act_cnt offset:0u atIndex:0];
            [enc setBuffer:sb->st_buf offset:0u atIndex:1];
            [enc setBuffer:sb->ind offset:0u atIndex:2];
            [enc setBytes:grid_p length:sizeof grid_p atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
            [enc setBuffer:sb->ind offset:16u atIndex:2];
            [enc setBytes:grid_v length:sizeof grid_v atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
        }
    }

    // Recover exact dispatch, angles, flows, LMPs, and KKT residuals.
    [enc setComputePipelineState:c->pso[K_DCOPF_POST]];
    [enc setBuffer:bf_b offset:bf_o atIndex:0];
    [enc setBuffer:bt_b offset:bt_o atIndex:1];
    [enc setBuffer:bb_b offset:bb_o atIndex:2];
    [enc setBuffer:fm_b offset:fm_o atIndex:3];
    [enc setBuffer:xb_b offset:xb_o atIndex:4];
    [enc setBuffer:gb_b offset:gb_o atIndex:5];
    [enc setBuffer:c2_b offset:c2_o atIndex:6];
    [enc setBuffer:c1_b offset:c1_o atIndex:7];
    [enc setBuffer:pmn_b offset:pmn_o atIndex:8];
    [enc setBuffer:pmx_b offset:pmx_o atIndex:9];
    [enc setBuffer:pld_b offset:pld_o atIndex:10];
    [enc setBuffer:sb->meta_f offset:0u atIndex:11];
    [enc setBuffer:sb->zp offset:0u atIndex:12];
    [enc setBuffer:sb->yp offset:0u atIndex:13];
    [enc setBuffer:sb->yc offset:0u atIndex:14];
    [enc setBuffer:pgo_b offset:pgo_o atIndex:15];
    [enc setBuffer:tho_b offset:tho_o atIndex:16];
    [enc setBuffer:flo_b offset:flo_o atIndex:17];
    [enc setBuffer:lmpo_b offset:lmpo_o atIndex:18];
    [enc setBuffer:cgo_b offset:cgo_o atIndex:19];
    [enc setBuffer:obo_b offset:obo_o atIndex:20];
    [enc setBuffer:pro_b offset:pro_o atIndex:21];
    [enc setBuffer:dro_b offset:dro_o atIndex:22];
    [enc setBuffer:cvo_b offset:cvo_o atIndex:23];
    [enc setBuffer:sb->st_buf offset:0u atIndex:24];
    [enc setBytes:&p length:sizeof p atIndex:25];
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];
    }

    if (sum_b != nil) {
        pwr_sum_p sp = {desc->n_scenarios * g, desc->n_scenarios, 1u, 0u};
        enc_summary(enc, c, sb->dummy, pgo_b, pgo_o, nil, 0u, obo_b, obo_o,
                    sb->st_buf, sum_b, sum_o, sp);
    }
}

bm_status bm_gpu_power_dcopf_f32_encode(
    bm_gpu_power *ctx, void *cb_ptr, const bm_power_dcopf_desc *desc,
    void *bf_ptr, size_t bf_off, void *bt_ptr, size_t bt_off, void *bb_ptr,
    size_t bb_off, void *fm_ptr, size_t fm_off, void *xb_ptr, size_t xb_off,
    void *gb_ptr, size_t gb_off, void *c2_ptr, size_t c2_off, void *c1_ptr,
    size_t c1_off, void *pmn_ptr, size_t pmn_off, void *pmx_ptr, size_t pmx_off,
    void *pld_ptr, size_t pld_off, void *pgo_ptr, size_t pgo_off, void *tho_ptr,
    size_t tho_off, void *flo_ptr, size_t flo_off, void *lmpo_ptr,
    size_t lmpo_off, void *cgo_ptr, size_t cgo_off, void *obo_ptr,
    size_t obo_off, void *pro_ptr, size_t pro_off, void *dro_ptr,
    size_t dro_off, void *cvo_ptr, size_t cvo_off, void *sum_ptr,
    size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_power_dcopf_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> bf_b = (__bridge id<MTLBuffer>)bf_ptr;
        id<MTLBuffer> bt_b = (__bridge id<MTLBuffer>)bt_ptr;
        id<MTLBuffer> bb_b = (__bridge id<MTLBuffer>)bb_ptr;
        id<MTLBuffer> fm_b = (__bridge id<MTLBuffer>)fm_ptr;
        id<MTLBuffer> xb_b = (__bridge id<MTLBuffer>)xb_ptr;
        id<MTLBuffer> gb_b = (__bridge id<MTLBuffer>)gb_ptr;
        id<MTLBuffer> c2_b = (__bridge id<MTLBuffer>)c2_ptr;
        id<MTLBuffer> c1_b = (__bridge id<MTLBuffer>)c1_ptr;
        id<MTLBuffer> pmn_b = (__bridge id<MTLBuffer>)pmn_ptr;
        id<MTLBuffer> pmx_b = (__bridge id<MTLBuffer>)pmx_ptr;
        id<MTLBuffer> pld_b = (__bridge id<MTLBuffer>)pld_ptr;
        id<MTLBuffer> pgo_b = (__bridge id<MTLBuffer>)pgo_ptr;
        id<MTLBuffer> tho_b = (__bridge id<MTLBuffer>)tho_ptr;
        id<MTLBuffer> flo_b = (__bridge id<MTLBuffer>)flo_ptr;
        id<MTLBuffer> lmpo_b = (__bridge id<MTLBuffer>)lmpo_ptr;
        id<MTLBuffer> cgo_b = (__bridge id<MTLBuffer>)cgo_ptr;
        id<MTLBuffer> obo_b = (__bridge id<MTLBuffer>)obo_ptr;
        id<MTLBuffer> pro_b = (__bridge id<MTLBuffer>)pro_ptr;
        id<MTLBuffer> dro_b = (__bridge id<MTLBuffer>)dro_ptr;
        id<MTLBuffer> cvo_b = (__bridge id<MTLBuffer>)cvo_ptr;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t n = desc->n_buses, m = desc->n_branches;
        const uint64_t g = desc->n_gens, b = desc->n_scenarios;
        const uint64_t m4 = m * 4ull, g4 = g * 4ull, b4 = b * 4ull;
        const uint64_t nn4 = n * n * 4ull, bg4 = b * g * 4ull;
        const uint64_t bn4 = b * n * 4ull, bm4 = b * m * 4ull;
        if (!check_range(bf_b, ctx->dev, bf_off, m4) ||
            !check_range(bt_b, ctx->dev, bt_off, m4) ||
            !check_range(bb_b, ctx->dev, bb_off, m4) ||
            !check_range(fm_b, ctx->dev, fm_off, m4) ||
            !check_range(xb_b, ctx->dev, xb_off, nn4) ||
            !check_range(gb_b, ctx->dev, gb_off, g4) ||
            !check_range(c2_b, ctx->dev, c2_off, g4) ||
            !check_range(c1_b, ctx->dev, c1_off, g4) ||
            !check_range(pmn_b, ctx->dev, pmn_off, bg4) ||
            !check_range(pmx_b, ctx->dev, pmx_off, bg4) ||
            !check_range(pld_b, ctx->dev, pld_off, bn4) ||
            !check_range(pgo_b, ctx->dev, pgo_off, bg4) ||
            !check_range(tho_b, ctx->dev, tho_off, bn4) ||
            !check_range(flo_b, ctx->dev, flo_off, bm4) ||
            !check_range(lmpo_b, ctx->dev, lmpo_off, bn4) ||
            !check_range(cgo_b, ctx->dev, cgo_off, bm4) ||
            !check_range(obo_b, ctx->dev, obo_off, b4) ||
            !check_range(pro_b, ctx->dev, pro_off, b4) ||
            !check_range(dro_b, ctx->dev, dro_off, b4) ||
            !check_range(cvo_b, ctx->dev, cvo_off, b4) ||
            (sum_b && !check_range(sum_b, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const pwr_mtl_range outs[] = {
            {pgo_b, pgo_off, bg4},  {tho_b, tho_off, bn4}, {flo_b, flo_off, bm4},
            {lmpo_b, lmpo_off, bn4},{cgo_b, cgo_off, bm4}, {obo_b, obo_off, b4},
            {pro_b, pro_off, b4},   {dro_b, dro_off, b4},  {cvo_b, cvo_off, b4},
            {sum_b, sum_off, sum_b ? 16ull : 0ull},
        };
        const pwr_mtl_range ins[] = {
            {bf_b, bf_off, m4},    {bt_b, bt_off, m4},   {bb_b, bb_off, m4},
            {fm_b, fm_off, m4},    {xb_b, xb_off, nn4},  {gb_b, gb_off, g4},
            {c2_b, c2_off, g4},    {c1_b, c1_off, g4},   {pmn_b, pmn_off, bg4},
            {pmx_b, pmx_off, bg4}, {pld_b, pld_off, bn4},
        };
        if (check_mtl_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                               sizeof ins / sizeof ins[0])) {
            return BM_ERR_ARG;
        }
        BmPowerScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        dcopf_sc_b sb;
        if (!dcopf_prep_scratch(sc, ctx->dev, desc, desc->n_scenarios, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        dcopf_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_scenarios,
                          bf_b, bf_off, bt_b, bt_off, bb_b, bb_off, fm_b,
                          fm_off, xb_b, xb_off, gb_b, gb_off, c2_b, c2_off,
                          c1_b, c1_off, pmn_b, pmn_off, pmx_b, pmx_off, pld_b,
                          pld_off, pgo_b, pgo_off, tho_b, tho_off, flo_b,
                          flo_off, lmpo_b, lmpo_off, cgo_b, cgo_off, obo_b,
                          obo_off, pro_b, pro_off, dro_b, dro_off, cvo_b,
                          cvo_off, sum_b, sum_off);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

static void fill_dcopf_info(bm_power_info *info, const bm_power_dcopf_desc *desc,
                            uint64_t g_items, uint64_t c_items, double gpu_ns,
                            int any_priv, id<MTLBuffer> pgo_b,
                            id<MTLBuffer> obo_b, id<MTLBuffer> pro_b,
                            id<MTLBuffer> dro_b, id<MTLBuffer> cvo_b)
{
    if (info == NULL) return;
    memset(info, 0, sizeof *info);
    info->gpu_items = g_items;
    info->cpu_items = c_items;
    info->gpu_ns = gpu_ns;
    if (!any_priv) {
        host_vec_stats((const float *)pgo_b.contents,
                       (size_t)desc->n_scenarios * desc->n_gens,
                       &info->output_rms, &info->output_peak);
        const float *ob = (const float *)obo_b.contents;
        const float *pr = (const float *)pro_b.contents;
        const float *dr = (const float *)dro_b.contents;
        const uint32_t *cv = (const uint32_t *)cvo_b.contents;
        double cost = 0.0, mp = 0.0, md = 0.0;
        uint32_t cc = 0u;
        for (uint32_t s = 0u; s < desc->n_scenarios; s++) {
            cost += (double)ob[s];
            if ((double)pr[s] > mp) mp = (double)pr[s];
            if ((double)dr[s] > md) md = (double)dr[s];
            cc += cv[s] != 0u ? 1u : 0u;
        }
        info->total_dispatch_cost = cost;
        info->max_primal_res = mp;
        info->max_dual_res = md;
        info->converged_count = cc;
    }
}

bm_status bm_gpu_power_dcopf_f32(
    bm_gpu_power *ctx, const bm_power_dcopf_desc *desc, void *bf_ptr,
    void *bt_ptr, void *bb_ptr, void *fm_ptr, void *xb_ptr, void *gb_ptr,
    void *c2_ptr, void *c1_ptr, void *pmn_ptr, void *pmx_ptr, void *pld_ptr,
    void *pgo_ptr, void *tho_ptr, void *flo_ptr, void *lmpo_ptr, void *cgo_ptr,
    void *obo_ptr, void *pro_ptr, void *dro_ptr, void *cvo_ptr,
    const bm_power_params *params, bm_power_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_power_dcopf_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_power_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> bf_b = (__bridge id<MTLBuffer>)bf_ptr;
        id<MTLBuffer> bt_b = (__bridge id<MTLBuffer>)bt_ptr;
        id<MTLBuffer> bb_b = (__bridge id<MTLBuffer>)bb_ptr;
        id<MTLBuffer> fm_b = (__bridge id<MTLBuffer>)fm_ptr;
        id<MTLBuffer> xb_b = (__bridge id<MTLBuffer>)xb_ptr;
        id<MTLBuffer> gb_b = (__bridge id<MTLBuffer>)gb_ptr;
        id<MTLBuffer> c2_b = (__bridge id<MTLBuffer>)c2_ptr;
        id<MTLBuffer> c1_b = (__bridge id<MTLBuffer>)c1_ptr;
        id<MTLBuffer> pmn_b = (__bridge id<MTLBuffer>)pmn_ptr;
        id<MTLBuffer> pmx_b = (__bridge id<MTLBuffer>)pmx_ptr;
        id<MTLBuffer> pld_b = (__bridge id<MTLBuffer>)pld_ptr;
        id<MTLBuffer> pgo_b = (__bridge id<MTLBuffer>)pgo_ptr;
        id<MTLBuffer> tho_b = (__bridge id<MTLBuffer>)tho_ptr;
        id<MTLBuffer> flo_b = (__bridge id<MTLBuffer>)flo_ptr;
        id<MTLBuffer> lmpo_b = (__bridge id<MTLBuffer>)lmpo_ptr;
        id<MTLBuffer> cgo_b = (__bridge id<MTLBuffer>)cgo_ptr;
        id<MTLBuffer> obo_b = (__bridge id<MTLBuffer>)obo_ptr;
        id<MTLBuffer> pro_b = (__bridge id<MTLBuffer>)pro_ptr;
        id<MTLBuffer> dro_b = (__bridge id<MTLBuffer>)dro_ptr;
        id<MTLBuffer> cvo_b = (__bridge id<MTLBuffer>)cvo_ptr;

        const uint64_t n = desc->n_buses, m = desc->n_branches;
        const uint64_t g = desc->n_gens, b = desc->n_scenarios;
        const uint64_t m4 = m * 4ull, g4 = g * 4ull, b4 = b * 4ull;
        const uint64_t nn4 = n * n * 4ull, bg4 = b * g * 4ull;
        const uint64_t bn4 = b * n * 4ull, bm4 = b * m * 4ull;
        if (!check_range(bf_b, ctx->dev, 0u, m4) ||
            !check_range(bt_b, ctx->dev, 0u, m4) ||
            !check_range(bb_b, ctx->dev, 0u, m4) ||
            !check_range(fm_b, ctx->dev, 0u, m4) ||
            !check_range(xb_b, ctx->dev, 0u, nn4) ||
            !check_range(gb_b, ctx->dev, 0u, g4) ||
            !check_range(c2_b, ctx->dev, 0u, g4) ||
            !check_range(c1_b, ctx->dev, 0u, g4) ||
            !check_range(pmn_b, ctx->dev, 0u, bg4) ||
            !check_range(pmx_b, ctx->dev, 0u, bg4) ||
            !check_range(pld_b, ctx->dev, 0u, bn4) ||
            !check_range(pgo_b, ctx->dev, 0u, bg4) ||
            !check_range(tho_b, ctx->dev, 0u, bn4) ||
            !check_range(flo_b, ctx->dev, 0u, bm4) ||
            !check_range(lmpo_b, ctx->dev, 0u, bn4) ||
            !check_range(cgo_b, ctx->dev, 0u, bm4) ||
            !check_range(obo_b, ctx->dev, 0u, b4) ||
            !check_range(pro_b, ctx->dev, 0u, b4) ||
            !check_range(dro_b, ctx->dev, 0u, b4) ||
            !check_range(cvo_b, ctx->dev, 0u, b4)) {
            return BM_ERR_ARG;
        }
        const pwr_mtl_range outs[] = {
            {pgo_b, 0u, bg4},  {tho_b, 0u, bn4}, {flo_b, 0u, bm4},
            {lmpo_b, 0u, bn4}, {cgo_b, 0u, bm4}, {obo_b, 0u, b4},
            {pro_b, 0u, b4},   {dro_b, 0u, b4},  {cvo_b, 0u, b4},
        };
        const pwr_mtl_range ins[] = {
            {bf_b, 0u, m4},    {bt_b, 0u, m4},   {bb_b, 0u, m4},
            {fm_b, 0u, m4},    {xb_b, 0u, nn4},  {gb_b, 0u, g4},
            {c2_b, 0u, g4},    {c1_b, 0u, g4},   {pmn_b, 0u, bg4},
            {pmx_b, 0u, bg4},  {pld_b, 0u, bn4},
        };
        if (check_mtl_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                               sizeof ins / sizeof ins[0])) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(bf_b) || is_private_buf(bt_b) ||
            is_private_buf(bb_b) || is_private_buf(fm_b) ||
            is_private_buf(xb_b) || is_private_buf(gb_b) ||
            is_private_buf(c2_b) || is_private_buf(c1_b) ||
            is_private_buf(pmn_b) || is_private_buf(pmx_b) ||
            is_private_buf(pld_b) || is_private_buf(pgo_b) ||
            is_private_buf(tho_b) || is_private_buf(flo_b) ||
            is_private_buf(lmpo_b) || is_private_buf(cgo_b) ||
            is_private_buf(obo_b) || is_private_buf(pro_b) ||
            is_private_buf(dro_b) || is_private_buf(cvo_b);
        if ((ctx->mode == BM_POWER_CPU || ctx->mode == BM_POWER_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        if (ctx->mode == BM_POWER_CPU) {
            return bm_cpu_power_dcopf_f32(
                desc, (const uint32_t *)bf_b.contents,
                (const uint32_t *)bt_b.contents, (const float *)bb_b.contents,
                (const float *)fm_b.contents, (const float *)xb_b.contents,
                (const uint32_t *)gb_b.contents, (const float *)c2_b.contents,
                (const float *)c1_b.contents, (const float *)pmn_b.contents,
                (const float *)pmx_b.contents, (const float *)pld_b.contents,
                (float *)pgo_b.contents, (float *)tho_b.contents,
                (float *)flo_b.contents, (float *)lmpo_b.contents,
                (uint32_t *)cgo_b.contents, (float *)obo_b.contents,
                (float *)pro_b.contents, (float *)dro_b.contents,
                (uint32_t *)cvo_b.contents, params, info);
        }

        const int try_hetero =
            !any_priv &&
            (ctx->mode == BM_POWER_HETERO ||
             (ctx->mode == BM_POWER_AUTO && desc->n_scenarios >= 64u));
        if (try_hetero) {
            const uint64_t key =
                mix_key(desc->n_scenarios, desc->n_buses,
                        ((uint64_t)desc->n_gens << 16) | desc->n_branches,
                        params ? params->threads : 0u);
            const double work = (double)b * (double)g * (double)(m + 1u);
            pthread_mutex_lock(&ctx->lock);
            double frac = 0.0;
            const int path = hetero_select_path(ctx, PWR_OP_DCOPF, key, &frac);
            const int cal_wait = hetero_want_cal_wait(ctx, PWR_OP_DCOPF, key);
            const uint64_t g_items =
                (path == 0) ? choose_gpu_items(desc->n_scenarios, frac, 32ull)
                            : 0ull;
            if (path == 1) {
                pthread_mutex_unlock(&ctx->lock);
                const uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_power_dcopf_f32(
                    desc, (const uint32_t *)bf_b.contents,
                    (const uint32_t *)bt_b.contents,
                    (const float *)bb_b.contents, (const float *)fm_b.contents,
                    (const float *)xb_b.contents,
                    (const uint32_t *)gb_b.contents,
                    (const float *)c2_b.contents, (const float *)c1_b.contents,
                    (const float *)pmn_b.contents,
                    (const float *)pmx_b.contents,
                    (const float *)pld_b.contents, (float *)pgo_b.contents,
                    (float *)tho_b.contents, (float *)flo_b.contents,
                    (float *)lmpo_b.contents, (uint32_t *)cgo_b.contents,
                    (float *)obo_b.contents, (float *)pro_b.contents,
                    (float *)dro_b.contents, (uint32_t *)cvo_b.contents, params,
                    info);
                const uint64_t dt = bm_cpu_now_ns() - t0;
                if (st == BM_OK) {
                    pthread_mutex_lock(&ctx->lock);
                    hetero_record_cpu_only(ctx, PWR_OP_DCOPF, key, work, dt);
                    pthread_mutex_unlock(&ctx->lock);
                }
                return st;
            }
            if (path == 0 && g_items > 0ull && g_items < desc->n_scenarios) {
                const uint32_t split = (uint32_t)g_items;
                const int use_host_tg = dcopf_use_tg(desc);
                dcopf_sc_b sb;
                const uint64_t tw0 = bm_cpu_now_ns();
                if (use_host_tg) {
                    if (!dcopf_prep_host_scratch(ctx->sync_sc, ctx->dev, desc, &sb)) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_METAL;
                    }
                    st = bm_power_dcopf_prep_host(
                        desc, (const uint32_t *)bf_b.contents,
                        (const uint32_t *)bt_b.contents,
                        (const float *)bb_b.contents, (const float *)fm_b.contents,
                        (const float *)xb_b.contents,
                        (const uint32_t *)gb_b.contents,
                        (const float *)c2_b.contents, (const float *)c1_b.contents,
                        (const float *)pmn_b.contents,
                        (const float *)pmx_b.contents,
                        (const float *)pld_b.contents, 1,
                        (float *)sb.meta_f.contents, (float *)sb.c1_s.contents,
                        (float *)sb.q_inv.contents, (float *)sb.m_at.contents,
                        (float *)sb.a_con_t.contents);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                } else {
                    st = bm_power_validate_dcopf(
                        desc, (const uint32_t *)bf_b.contents,
                        (const uint32_t *)bt_b.contents,
                        (const float *)bb_b.contents, (const float *)fm_b.contents,
                        (const float *)xb_b.contents,
                        (const uint32_t *)gb_b.contents,
                        (const float *)c2_b.contents, (const float *)c1_b.contents,
                        (const float *)pmn_b.contents,
                        (const float *)pmx_b.contents,
                        (const float *)pld_b.contents);
                    if (st != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return st;
                    }
                    if (!dcopf_prep_scratch(ctx->sync_sc, ctx->dev, desc, split,
                                            &sb)) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_METAL;
                    }
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb ? [cb computeCommandEncoder] : nil;
                if (enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                if (use_host_tg) {
                    dcopf_encode_host_tg(enc, lazy_cache_get(ctx), &sb, desc, 0u, split,
                                         bf_b, bt_b, bb_b, fm_b, xb_b, gb_b,
                                         c2_b, c1_b, pmn_b, pmx_b, pld_b, pgo_b,
                                         tho_b, flo_b, lmpo_b, cgo_b, obo_b,
                                         pro_b, dro_b, cvo_b);
                } else {
                    dcopf_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, split,
                                      bf_b, 0u, bt_b, 0u, bb_b, 0u, fm_b, 0u,
                                      xb_b, 0u, gb_b, 0u, c2_b, 0u, c1_b, 0u,
                                      pmn_b, 0u, pmx_b, 0u, pld_b, 0u, pgo_b,
                                      0u, tho_b, 0u, flo_b, 0u, lmpo_b, 0u,
                                      cgo_b, 0u, obo_b, 0u, pro_b, 0u, dro_b,
                                      0u, cvo_b, 0u, nil, 0u);
                }
                [enc endEncoding];
                const int need_ts = (info != NULL) || cal_wait;
                uint64_t sig = 0ull;
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];

                const uint64_t tc0 = bm_cpu_now_ns();
                const uint32_t nt = resolve_threads(
                    params, (uint64_t)(desc->n_scenarios - split) * g * (m + 1u) * 32ull);
                bm_status cst = bm_power_cpu_dcopf_range(
                    desc, (const uint32_t *)bf_b.contents,
                    (const uint32_t *)bt_b.contents,
                    (const float *)bb_b.contents, (const float *)fm_b.contents,
                    (const float *)xb_b.contents,
                    (const uint32_t *)gb_b.contents,
                    (const float *)c2_b.contents, (const float *)c1_b.contents,
                    (const float *)pmn_b.contents,
                    (const float *)pmx_b.contents,
                    (const float *)pld_b.contents, split, desc->n_scenarios,
                    (float *)pgo_b.contents, (float *)tho_b.contents,
                    (float *)flo_b.contents, (float *)lmpo_b.contents,
                    (uint32_t *)cgo_b.contents, (float *)obo_b.contents,
                    (float *)pro_b.contents, (float *)dro_b.contents,
                    (uint32_t *)cvo_b.contents, nt);
                const uint64_t cpu_ns = bm_cpu_now_ns() - tc0;

                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        const CFTimeInterval gs = cb.GPUStartTime,
                                             ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst != BM_OK) [cb waitUntilCompleted];
                    else if (cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
                if (gst == BM_OK) {
                    gst = flags_status(*(const uint32_t *)sb.st_buf.contents);
                }
                st = merge_err(gst, cst);
                if (st == BM_OK) {
                    hetero_record_split(ctx, PWR_OP_DCOPF, key, work, split,
                                        desc->n_scenarios, (uint64_t)gpu_ns,
                                        cpu_ns, wall_ns, need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (st != BM_OK) return st;
                fill_dcopf_info(info, desc, split, desc->n_scenarios - split,
                                gpu_ns, 0, pgo_b, obo_b, pro_b, dro_b, cvo_b);
                return BM_OK;
            }
            const int use_host_tg = dcopf_use_tg(desc);
            dcopf_sc_b sb;
            const uint64_t tw0 = bm_cpu_now_ns();
            if (use_host_tg) {
                if (!dcopf_prep_host_scratch(ctx->sync_sc, ctx->dev, desc, &sb)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = bm_power_dcopf_prep_host(
                    desc, (const uint32_t *)bf_b.contents,
                    (const uint32_t *)bt_b.contents,
                    (const float *)bb_b.contents, (const float *)fm_b.contents,
                    (const float *)xb_b.contents,
                    (const uint32_t *)gb_b.contents,
                    (const float *)c2_b.contents, (const float *)c1_b.contents,
                    (const float *)pmn_b.contents,
                    (const float *)pmx_b.contents,
                    (const float *)pld_b.contents, 1,
                    (float *)sb.meta_f.contents, (float *)sb.c1_s.contents,
                    (float *)sb.q_inv.contents, (float *)sb.m_at.contents,
                    (float *)sb.a_con_t.contents);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
            } else {
                if (!dcopf_prep_scratch(ctx->sync_sc, ctx->dev, desc,
                                        desc->n_scenarios, &sb)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            if (use_host_tg) {
                dcopf_encode_host_tg(enc, lazy_cache_get(ctx), &sb, desc, 0u,
                                     desc->n_scenarios, bf_b, bt_b, bb_b, fm_b,
                                     xb_b, gb_b, c2_b, c1_b, pmn_b, pmx_b,
                                     pld_b, pgo_b, tho_b, flo_b, lmpo_b, cgo_b,
                                     obo_b, pro_b, dro_b, cvo_b);
            } else {
                dcopf_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u,
                                  desc->n_scenarios, bf_b, 0u, bt_b, 0u, bb_b,
                                  0u, fm_b, 0u, xb_b, 0u, gb_b, 0u, c2_b, 0u,
                                  c1_b, 0u, pmn_b, 0u, pmx_b, 0u, pld_b, 0u,
                                  pgo_b, 0u, tho_b, 0u, flo_b, 0u, lmpo_b, 0u,
                                  cgo_b, 0u, obo_b, 0u, pro_b, 0u, dro_b, 0u,
                                  cvo_b, 0u, nil, 0u);
            }
            [enc endEncoding];
            double gpu_ns = 0.0;
            st = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            if (st == BM_OK) {
                st = flags_status(*(const uint32_t *)sb.st_buf.contents);
            }
            if (st == BM_OK && path == 2) {
                hetero_record_gpu_only(ctx, PWR_OP_DCOPF, key, work, wall_ns);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st != BM_OK) return st;
            fill_dcopf_info(info, desc, desc->n_scenarios, 0ull, gpu_ns, 0,
                            pgo_b, obo_b, pro_b, dro_b, cvo_b);
            return BM_OK;
        }

        pthread_mutex_lock(&ctx->lock);
        const int use_host_tg = !any_priv && dcopf_use_tg(desc);
        dcopf_sc_b sb;
        if (use_host_tg) {
            if (!dcopf_prep_host_scratch(ctx->sync_sc, ctx->dev, desc, &sb)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = bm_power_dcopf_prep_host(
                desc, (const uint32_t *)bf_b.contents,
                (const uint32_t *)bt_b.contents, (const float *)bb_b.contents,
                (const float *)fm_b.contents, (const float *)xb_b.contents,
                (const uint32_t *)gb_b.contents, (const float *)c2_b.contents,
                (const float *)c1_b.contents, (const float *)pmn_b.contents,
                (const float *)pmx_b.contents, (const float *)pld_b.contents, 1,
                (float *)sb.meta_f.contents, (float *)sb.c1_s.contents,
                (float *)sb.q_inv.contents, (float *)sb.m_at.contents,
                (float *)sb.a_con_t.contents);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        } else {
            if (!dcopf_prep_scratch(ctx->sync_sc, ctx->dev, desc,
                                    desc->n_scenarios, &sb)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        if (use_host_tg) {
            dcopf_encode_host_tg(enc, lazy_cache_get(ctx), &sb, desc, 0u,
                                 desc->n_scenarios, bf_b, bt_b, bb_b, fm_b,
                                 xb_b, gb_b, c2_b, c1_b, pmn_b, pmx_b, pld_b,
                                 pgo_b, tho_b, flo_b, lmpo_b, cgo_b, obo_b,
                                 pro_b, dro_b, cvo_b);
        } else {
            dcopf_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_scenarios,
                              bf_b, 0u, bt_b, 0u, bb_b, 0u, fm_b, 0u, xb_b, 0u,
                              gb_b, 0u, c2_b, 0u, c1_b, 0u, pmn_b, 0u, pmx_b,
                              0u, pld_b, 0u, pgo_b, 0u, tho_b, 0u, flo_b, 0u,
                              lmpo_b, 0u, cgo_b, 0u, obo_b, 0u, pro_b, 0u,
                              dro_b, 0u, cvo_b, 0u, nil, 0u);
        }
        [enc endEncoding];
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
        if (st == BM_OK) {
            st = flags_status(*(const uint32_t *)sb.st_buf.contents);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        fill_dcopf_info(info, desc, desc->n_scenarios, 0ull, gpu_ns, any_priv,
                        pgo_b, obo_b, pro_b, dro_b, cvo_b);
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 5: Multi-Machine Electromechanical Swing-Equation Transient Stability
// ---------------------------------------------------------------------------

typedef struct swing_sc_b {
    id<MTLBuffer> st_buf, dummy, work, yg_t, yb_t;
} swing_sc_b;

static int swing_prep_scratch(BmPowerScratch *sc, id<MTLDevice> dev,
                              const bm_power_swing_desc *desc, uint32_t span,
                              swing_sc_b *out)
{
    *out = (swing_sc_b){0};
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull)) return 0;
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    if (!out->st_buf || !out->dummy) return 0;
    if (desc->n_gens <= 256u) {
        const uint64_t yb =
            (uint64_t)desc->n_y_banks * desc->n_gens * desc->n_gens * 4ull;
        if (!scratch_add(&tot, yb) || !scratch_add(&tot, yb)) return 0;
        out->yg_t = ensure_priv(sc, dev, SC_P_0, yb);
        out->yb_t = ensure_priv(sc, dev, SC_P_1, yb);
        return out->yg_t != nil && out->yb_t != nil;
    } else {
        const uint64_t wb = (uint64_t)span * desc->n_gens * 40ull;
        if (!scratch_add(&tot, wb)) return 0;
        out->work = ensure_priv(sc, dev, SC_P_0, wb);
        return out->work != nil;
    }
}

static void swing_encode_core(
    id<MTLComputeCommandEncoder> enc, pwr_gpu_cache *c, const swing_sc_b *sb,
    const bm_power_swing_desc *desc, uint32_t s_lo, uint32_t s_hi, int do_val,
    id<MTLBuffer> mi_b, size_t mi_o, id<MTLBuffer> di_b, size_t di_o,
    id<MTLBuffer> em_b, size_t em_o, id<MTLBuffer> gf_b, size_t gf_o,
    id<MTLBuffer> yg_b, size_t yg_o, id<MTLBuffer> yb_b, size_t yb_o,
    id<MTLBuffer> pm_b, size_t pm_o, id<MTLBuffer> d0_b, size_t d0_o,
    id<MTLBuffer> w0_b, size_t w0_o, id<MTLBuffer> tf_b, size_t tf_o,
    id<MTLBuffer> tc_b, size_t tc_o, id<MTLBuffer> pr_b, size_t pr_o,
    id<MTLBuffer> fl_b, size_t fl_o, id<MTLBuffer> ps_b, size_t ps_o,
    id<MTLBuffer> do_b, size_t do_o, id<MTLBuffer> wo_b, size_t wo_o,
    id<MTLBuffer> tr_b, size_t tr_o, id<MTLBuffer> ms_b, size_t ms_o,
    id<MTLBuffer> cc_b, size_t cc_o, id<MTLBuffer> en_b, size_t en_o,
    id<MTLBuffer> sb_b, size_t sb_o, id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t span = s_hi - s_lo;
    uint32_t mask = 0u;
    if (gf_b != nil) mask |= 1u;
    if (tr_b != nil) mask |= 2u;
    pwr_swing_p p = {desc->n_gens, desc->n_scenarios, desc->n_steps,
                     desc->n_y_banks, s_lo, s_hi, (uint32_t)desc->integ, mask,
                     desc->dt, 0u, 0u, 0u};

    enc_zero_u32(enc, c, sb->st_buf, 0u, 8u);
    if (do_val) {
        uint64_t vn = desc->n_gens;
        if (desc->n_scenarios > vn) vn = desc->n_scenarios;
        if ((uint64_t)desc->n_y_banks * desc->n_gens * desc->n_gens > vn) {
            vn = (uint64_t)desc->n_y_banks * desc->n_gens * desc->n_gens;
        }
        if ((uint64_t)desc->n_scenarios * desc->n_gens > vn) {
            vn = (uint64_t)desc->n_scenarios * desc->n_gens;
        }
        if (vn > 65536ull) vn = 65536ull;
        [enc setComputePipelineState:c->pso[K_VAL_SWING]];
        [enc setBuffer:mi_b offset:mi_o atIndex:0];
        [enc setBuffer:di_b offset:di_o atIndex:1];
        [enc setBuffer:em_b offset:em_o atIndex:2];
        [enc setBuffer:(gf_b ? gf_b : sb->dummy) offset:(gf_b ? gf_o : 0u) atIndex:3];
        [enc setBuffer:yg_b offset:yg_o atIndex:4];
        [enc setBuffer:yb_b offset:yb_o atIndex:5];
        [enc setBuffer:pm_b offset:pm_o atIndex:6];
        [enc setBuffer:d0_b offset:d0_o atIndex:7];
        [enc setBuffer:w0_b offset:w0_o atIndex:8];
        [enc setBuffer:tf_b offset:tf_o atIndex:9];
        [enc setBuffer:tc_b offset:tc_o atIndex:10];
        [enc setBuffer:pr_b offset:pr_o atIndex:11];
        [enc setBuffer:fl_b offset:fl_o atIndex:12];
        [enc setBuffer:ps_b offset:ps_o atIndex:13];
        [enc setBuffer:sb->st_buf offset:0u atIndex:14];
        [enc setBytes:&p length:sizeof p atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32((uint32_t)vn, PWR_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];
    }

    if (desc->n_gens <= 256u) {
        const uint32_t ytot = desc->n_y_banks * desc->n_gens * desc->n_gens;
        [enc setComputePipelineState:c->pso[K_SWING_TRANSPOSE]];
        [enc setBuffer:yg_b offset:yg_o atIndex:0];
        [enc setBuffer:yb_b offset:yb_o atIndex:1];
        [enc setBuffer:sb->yg_t offset:0u atIndex:2];
        [enc setBuffer:sb->yb_t offset:0u atIndex:3];
        [enc setBuffer:sb->st_buf offset:0u atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(ytot, PWR_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

        if (desc->n_gens <= 32u) {
            // 4 scenarios per 128-thread TG (1 lockstep simdgroup/scenario, 0 TG barriers!).
            [enc setComputePipelineState:c->pso[K_SWING_SG32]];
            [enc setBuffer:mi_b offset:mi_o atIndex:0];
            [enc setBuffer:di_b offset:di_o atIndex:1];
            [enc setBuffer:em_b offset:em_o atIndex:2];
            [enc setBuffer:(gf_b ? gf_b : sb->dummy) offset:(gf_b ? gf_o : 0u) atIndex:3];
            [enc setBuffer:sb->yg_t offset:0u atIndex:4];
            [enc setBuffer:sb->yb_t offset:0u atIndex:5];
            [enc setBuffer:pm_b offset:pm_o atIndex:6];
            [enc setBuffer:d0_b offset:d0_o atIndex:7];
            [enc setBuffer:w0_b offset:w0_o atIndex:8];
            [enc setBuffer:tf_b offset:tf_o atIndex:9];
            [enc setBuffer:tc_b offset:tc_o atIndex:10];
            [enc setBuffer:pr_b offset:pr_o atIndex:11];
            [enc setBuffer:fl_b offset:fl_o atIndex:12];
            [enc setBuffer:ps_b offset:ps_o atIndex:13];
            [enc setBuffer:do_b offset:do_o atIndex:14];
            [enc setBuffer:wo_b offset:wo_o atIndex:15];
            [enc setBuffer:(tr_b ? tr_b : sb->dummy) offset:(tr_b ? tr_o : 0u) atIndex:16];
            [enc setBuffer:ms_b offset:ms_o atIndex:17];
            [enc setBuffer:cc_b offset:cc_o atIndex:18];
            [enc setBuffer:en_b offset:en_o atIndex:19];
            [enc setBuffer:sb_b offset:sb_o atIndex:20];
            [enc setBuffer:sb->st_buf offset:0u atIndex:21];
            [enc setBytes:&p length:sizeof p atIndex:22];
            [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(span, 4u), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else {
            const uint32_t tg =
                desc->n_gens <= 64u ? 64u : (desc->n_gens <= 128u ? 128u : PWR_TG);
            [enc setComputePipelineState:c->pso[K_SWING_FAST]];
            [enc setBuffer:mi_b offset:mi_o atIndex:0];
            [enc setBuffer:di_b offset:di_o atIndex:1];
            [enc setBuffer:em_b offset:em_o atIndex:2];
            [enc setBuffer:(gf_b ? gf_b : sb->dummy) offset:(gf_b ? gf_o : 0u) atIndex:3];
            [enc setBuffer:sb->yg_t offset:0u atIndex:4];
            [enc setBuffer:sb->yb_t offset:0u atIndex:5];
            [enc setBuffer:pm_b offset:pm_o atIndex:6];
            [enc setBuffer:d0_b offset:d0_o atIndex:7];
            [enc setBuffer:w0_b offset:w0_o atIndex:8];
            [enc setBuffer:tf_b offset:tf_o atIndex:9];
            [enc setBuffer:tc_b offset:tc_o atIndex:10];
            [enc setBuffer:pr_b offset:pr_o atIndex:11];
            [enc setBuffer:fl_b offset:fl_o atIndex:12];
            [enc setBuffer:ps_b offset:ps_o atIndex:13];
            [enc setBuffer:do_b offset:do_o atIndex:14];
            [enc setBuffer:wo_b offset:wo_o atIndex:15];
            [enc setBuffer:(tr_b ? tr_b : sb->dummy) offset:(tr_b ? tr_o : 0u) atIndex:16];
            [enc setBuffer:ms_b offset:ms_o atIndex:17];
            [enc setBuffer:cc_b offset:cc_o atIndex:18];
            [enc setBuffer:en_b offset:en_o atIndex:19];
            [enc setBuffer:sb_b offset:sb_o atIndex:20];
            [enc setBuffer:sb->st_buf offset:0u atIndex:21];
            [enc setBytes:&p length:sizeof p atIndex:22];
            [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        }
    } else {
        [enc setComputePipelineState:c->pso[K_SWING_LARGE]];
        [enc setBuffer:mi_b offset:mi_o atIndex:0];
        [enc setBuffer:di_b offset:di_o atIndex:1];
        [enc setBuffer:em_b offset:em_o atIndex:2];
        [enc setBuffer:(gf_b ? gf_b : sb->dummy) offset:(gf_b ? gf_o : 0u) atIndex:3];
        [enc setBuffer:yg_b offset:yg_o atIndex:4];
        [enc setBuffer:yb_b offset:yb_o atIndex:5];
        [enc setBuffer:pm_b offset:pm_o atIndex:6];
        [enc setBuffer:d0_b offset:d0_o atIndex:7];
        [enc setBuffer:w0_b offset:w0_o atIndex:8];
        [enc setBuffer:tf_b offset:tf_o atIndex:9];
        [enc setBuffer:tc_b offset:tc_o atIndex:10];
        [enc setBuffer:pr_b offset:pr_o atIndex:11];
        [enc setBuffer:fl_b offset:fl_o atIndex:12];
        [enc setBuffer:ps_b offset:ps_o atIndex:13];
        [enc setBuffer:do_b offset:do_o atIndex:14];
        [enc setBuffer:wo_b offset:wo_o atIndex:15];
        [enc setBuffer:(tr_b ? tr_b : sb->dummy) offset:(tr_b ? tr_o : 0u) atIndex:16];
        [enc setBuffer:ms_b offset:ms_o atIndex:17];
        [enc setBuffer:cc_b offset:cc_o atIndex:18];
        [enc setBuffer:en_b offset:en_o atIndex:19];
        [enc setBuffer:sb_b offset:sb_o atIndex:20];
        [enc setBuffer:sb->work offset:0u atIndex:21];
        [enc setBuffer:sb->st_buf offset:0u atIndex:22];
        [enc setBytes:&p length:sizeof p atIndex:23];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];
    }

    if (sum_b != nil) {
        pwr_sum_p sp = {desc->n_scenarios * desc->n_gens, desc->n_scenarios,
                        0u, 0u};
        enc_summary(enc, c, sb->dummy, do_b, do_o, wo_b, wo_o, ms_b, ms_o,
                    sb->st_buf, sum_b, sum_o, sp);
    }
}

bm_status bm_gpu_power_transient_swing_f32_encode(
    bm_gpu_power *ctx, void *cb_ptr, const bm_power_swing_desc *desc,
    void *mi_ptr, size_t mi_off, void *di_ptr, size_t di_off, void *em_ptr,
    size_t em_off, void *gf_ptr, size_t gf_off, void *yg_ptr, size_t yg_off,
    void *yb_ptr, size_t yb_off, void *pm_ptr, size_t pm_off, void *d0_ptr,
    size_t d0_off, void *w0_ptr, size_t w0_off, void *tf_ptr, size_t tf_off,
    void *tc_ptr, size_t tc_off, void *pr_ptr, size_t pr_off, void *fl_ptr,
    size_t fl_off, void *ps_ptr, size_t ps_off, void *do_ptr, size_t do_off,
    void *wo_ptr, size_t wo_off, void *tr_ptr, size_t tr_off, void *ms_ptr,
    size_t ms_off, void *cc_ptr, size_t cc_off, void *en_ptr, size_t en_off,
    void *sb_ptr, size_t sb_off, void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_power_swing_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> mi_b = (__bridge id<MTLBuffer>)mi_ptr;
        id<MTLBuffer> di_b = (__bridge id<MTLBuffer>)di_ptr;
        id<MTLBuffer> em_b = (__bridge id<MTLBuffer>)em_ptr;
        id<MTLBuffer> gf_b = (__bridge id<MTLBuffer>)gf_ptr;
        id<MTLBuffer> yg_b = (__bridge id<MTLBuffer>)yg_ptr;
        id<MTLBuffer> yb_b = (__bridge id<MTLBuffer>)yb_ptr;
        id<MTLBuffer> pm_b = (__bridge id<MTLBuffer>)pm_ptr;
        id<MTLBuffer> d0_b = (__bridge id<MTLBuffer>)d0_ptr;
        id<MTLBuffer> w0_b = (__bridge id<MTLBuffer>)w0_ptr;
        id<MTLBuffer> tf_b = (__bridge id<MTLBuffer>)tf_ptr;
        id<MTLBuffer> tc_b = (__bridge id<MTLBuffer>)tc_ptr;
        id<MTLBuffer> pr_b = (__bridge id<MTLBuffer>)pr_ptr;
        id<MTLBuffer> fl_b = (__bridge id<MTLBuffer>)fl_ptr;
        id<MTLBuffer> ps_b = (__bridge id<MTLBuffer>)ps_ptr;
        id<MTLBuffer> do_b = (__bridge id<MTLBuffer>)do_ptr;
        id<MTLBuffer> wo_b = (__bridge id<MTLBuffer>)wo_ptr;
        id<MTLBuffer> tr_b = (__bridge id<MTLBuffer>)tr_ptr;
        id<MTLBuffer> ms_b = (__bridge id<MTLBuffer>)ms_ptr;
        id<MTLBuffer> cc_b = (__bridge id<MTLBuffer>)cc_ptr;
        id<MTLBuffer> en_b = (__bridge id<MTLBuffer>)en_ptr;
        id<MTLBuffer> sb_b = (__bridge id<MTLBuffer>)sb_ptr;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t g = desc->n_gens, b = desc->n_scenarios;
        const uint64_t g4 = g * 4ull, b4 = b * 4ull, bg4 = b * g * 4ull;
        const uint64_t y4 = (uint64_t)desc->n_y_banks * g * g * 4ull;
        const uint64_t tr4 = bg4 * desc->n_steps;
        if (!check_range(mi_b, ctx->dev, mi_off, g4) ||
            !check_range(di_b, ctx->dev, di_off, g4) ||
            !check_range(em_b, ctx->dev, em_off, g4) ||
            (gf_b && !check_range(gf_b, ctx->dev, gf_off, g4)) ||
            !check_range(yg_b, ctx->dev, yg_off, y4) ||
            !check_range(yb_b, ctx->dev, yb_off, y4) ||
            !check_range(pm_b, ctx->dev, pm_off, bg4) ||
            !check_range(d0_b, ctx->dev, d0_off, bg4) ||
            !check_range(w0_b, ctx->dev, w0_off, bg4) ||
            !check_range(tf_b, ctx->dev, tf_off, b4) ||
            !check_range(tc_b, ctx->dev, tc_off, b4) ||
            !check_range(pr_b, ctx->dev, pr_off, b4) ||
            !check_range(fl_b, ctx->dev, fl_off, b4) ||
            !check_range(ps_b, ctx->dev, ps_off, b4) ||
            !check_range(do_b, ctx->dev, do_off, bg4) ||
            !check_range(wo_b, ctx->dev, wo_off, bg4) ||
            (tr_b && !check_range(tr_b, ctx->dev, tr_off, tr4)) ||
            !check_range(ms_b, ctx->dev, ms_off, b4) ||
            !check_range(cc_b, ctx->dev, cc_off, b4) ||
            !check_range(en_b, ctx->dev, en_off, b4) ||
            !check_range(sb_b, ctx->dev, sb_off, b4) ||
            (sum_b && !check_range(sum_b, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const pwr_mtl_range outs[] = {
            {do_b, do_off, bg4},   {wo_b, wo_off, bg4},
            {tr_b, tr_off, tr_b ? tr4 : 0ull},
            {ms_b, ms_off, b4},    {cc_b, cc_off, b4},
            {en_b, en_off, b4},    {sb_b, sb_off, b4},
            {sum_b, sum_off, sum_b ? 16ull : 0ull},
        };
        const pwr_mtl_range ins[] = {
            {mi_b, mi_off, g4},  {di_b, di_off, g4}, {em_b, em_off, g4},
            {gf_b, gf_off, gf_b ? g4 : 0ull},
            {yg_b, yg_off, y4},  {yb_b, yb_off, y4}, {pm_b, pm_off, bg4},
            {d0_b, d0_off, bg4}, {w0_b, w0_off, bg4},{tf_b, tf_off, b4},
            {tc_b, tc_off, b4},  {pr_b, pr_off, b4}, {fl_b, fl_off, b4},
            {ps_b, ps_off, b4},
        };
        if (check_mtl_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                               sizeof ins / sizeof ins[0])) {
            return BM_ERR_ARG;
        }
        BmPowerScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        swing_sc_b sb;
        if (!swing_prep_scratch(sc, ctx->dev, desc, desc->n_scenarios, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        swing_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_scenarios, 1,
                          mi_b, mi_off, di_b, di_off, em_b, em_off, gf_b,
                          gf_off, yg_b, yg_off, yb_b, yb_off, pm_b, pm_off,
                          d0_b, d0_off, w0_b, w0_off, tf_b, tf_off, tc_b,
                          tc_off, pr_b, pr_off, fl_b, fl_off, ps_b, ps_off,
                          do_b, do_off, wo_b, wo_off, tr_b, tr_off, ms_b,
                          ms_off, cc_b, cc_off, en_b, en_off, sb_b, sb_off,
                          sum_b, sum_off);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

static void fill_swing_info(bm_power_info *info,
                            const bm_power_swing_desc *desc, uint64_t g_items,
                            uint64_t c_items, double gpu_ns, int any_priv,
                            id<MTLBuffer> do_b, id<MTLBuffer> wo_b,
                            id<MTLBuffer> ms_b, id<MTLBuffer> sb_b)
{
    if (info == NULL) return;
    memset(info, 0, sizeof *info);
    info->gpu_items = g_items;
    info->cpu_items = c_items;
    info->gpu_ns = gpu_ns;
    if (!any_priv) {
        host_pair_stats((const float *)do_b.contents,
                        (const float *)wo_b.contents,
                        (size_t)desc->n_scenarios * desc->n_gens,
                        &info->output_rms, &info->output_peak);
        const float *ms = (const float *)ms_b.contents;
        const uint32_t *st = (const uint32_t *)sb_b.contents;
        uint32_t sc = 0u;
        double mx = 0.0;
        for (uint32_t s = 0u; s < desc->n_scenarios; s++) {
            sc += st[s] != 0u ? 1u : 0u;
            if ((double)ms[s] > mx) mx = (double)ms[s];
        }
        info->stable_count = sc;
        info->max_angle_spread = mx;
    }
}

bm_status bm_gpu_power_transient_swing_f32(
    bm_gpu_power *ctx, const bm_power_swing_desc *desc, void *mi_ptr,
    void *di_ptr, void *em_ptr, void *gf_ptr, void *yg_ptr, void *yb_ptr,
    void *pm_ptr, void *d0_ptr, void *w0_ptr, void *tf_ptr, void *tc_ptr,
    void *pr_ptr, void *fl_ptr, void *ps_ptr, void *do_ptr, void *wo_ptr,
    void *tr_ptr, void *ms_ptr, void *cc_ptr, void *en_ptr, void *sb_ptr,
    const bm_power_params *params, bm_power_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_power_swing_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_power_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> mi_b = (__bridge id<MTLBuffer>)mi_ptr;
        id<MTLBuffer> di_b = (__bridge id<MTLBuffer>)di_ptr;
        id<MTLBuffer> em_b = (__bridge id<MTLBuffer>)em_ptr;
        id<MTLBuffer> gf_b = (__bridge id<MTLBuffer>)gf_ptr;
        id<MTLBuffer> yg_b = (__bridge id<MTLBuffer>)yg_ptr;
        id<MTLBuffer> yb_b = (__bridge id<MTLBuffer>)yb_ptr;
        id<MTLBuffer> pm_b = (__bridge id<MTLBuffer>)pm_ptr;
        id<MTLBuffer> d0_b = (__bridge id<MTLBuffer>)d0_ptr;
        id<MTLBuffer> w0_b = (__bridge id<MTLBuffer>)w0_ptr;
        id<MTLBuffer> tf_b = (__bridge id<MTLBuffer>)tf_ptr;
        id<MTLBuffer> tc_b = (__bridge id<MTLBuffer>)tc_ptr;
        id<MTLBuffer> pr_b = (__bridge id<MTLBuffer>)pr_ptr;
        id<MTLBuffer> fl_b = (__bridge id<MTLBuffer>)fl_ptr;
        id<MTLBuffer> ps_b = (__bridge id<MTLBuffer>)ps_ptr;
        id<MTLBuffer> do_b = (__bridge id<MTLBuffer>)do_ptr;
        id<MTLBuffer> wo_b = (__bridge id<MTLBuffer>)wo_ptr;
        id<MTLBuffer> tr_b = (__bridge id<MTLBuffer>)tr_ptr;
        id<MTLBuffer> ms_b = (__bridge id<MTLBuffer>)ms_ptr;
        id<MTLBuffer> cc_b = (__bridge id<MTLBuffer>)cc_ptr;
        id<MTLBuffer> en_b = (__bridge id<MTLBuffer>)en_ptr;
        id<MTLBuffer> sb_b = (__bridge id<MTLBuffer>)sb_ptr;

        const uint64_t g = desc->n_gens, b = desc->n_scenarios;
        const uint64_t g4 = g * 4ull, b4 = b * 4ull, bg4 = b * g * 4ull;
        const uint64_t y4 = (uint64_t)desc->n_y_banks * g * g * 4ull;
        const uint64_t tr4 = bg4 * desc->n_steps;
        if (!check_range(mi_b, ctx->dev, 0u, g4) ||
            !check_range(di_b, ctx->dev, 0u, g4) ||
            !check_range(em_b, ctx->dev, 0u, g4) ||
            (gf_b && !check_range(gf_b, ctx->dev, 0u, g4)) ||
            !check_range(yg_b, ctx->dev, 0u, y4) ||
            !check_range(yb_b, ctx->dev, 0u, y4) ||
            !check_range(pm_b, ctx->dev, 0u, bg4) ||
            !check_range(d0_b, ctx->dev, 0u, bg4) ||
            !check_range(w0_b, ctx->dev, 0u, bg4) ||
            !check_range(tf_b, ctx->dev, 0u, b4) ||
            !check_range(tc_b, ctx->dev, 0u, b4) ||
            !check_range(pr_b, ctx->dev, 0u, b4) ||
            !check_range(fl_b, ctx->dev, 0u, b4) ||
            !check_range(ps_b, ctx->dev, 0u, b4) ||
            !check_range(do_b, ctx->dev, 0u, bg4) ||
            !check_range(wo_b, ctx->dev, 0u, bg4) ||
            (tr_b && !check_range(tr_b, ctx->dev, 0u, tr4)) ||
            !check_range(ms_b, ctx->dev, 0u, b4) ||
            !check_range(cc_b, ctx->dev, 0u, b4) ||
            !check_range(en_b, ctx->dev, 0u, b4) ||
            !check_range(sb_b, ctx->dev, 0u, b4)) {
            return BM_ERR_ARG;
        }
        const pwr_mtl_range outs[] = {
            {do_b, 0u, bg4},  {wo_b, 0u, bg4},
            {tr_b, 0u, tr_b ? tr4 : 0ull},
            {ms_b, 0u, b4},   {cc_b, 0u, b4}, {en_b, 0u, b4}, {sb_b, 0u, b4},
        };
        const pwr_mtl_range ins[] = {
            {mi_b, 0u, g4},  {di_b, 0u, g4}, {em_b, 0u, g4},
            {gf_b, 0u, gf_b ? g4 : 0ull},
            {yg_b, 0u, y4},  {yb_b, 0u, y4}, {pm_b, 0u, bg4},
            {d0_b, 0u, bg4}, {w0_b, 0u, bg4},{tf_b, 0u, b4},
            {tc_b, 0u, b4},  {pr_b, 0u, b4}, {fl_b, 0u, b4}, {ps_b, 0u, b4},
        };
        if (check_mtl_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                               sizeof ins / sizeof ins[0])) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(mi_b) || is_private_buf(di_b) ||
            is_private_buf(em_b) || is_private_buf(gf_b) ||
            is_private_buf(yg_b) || is_private_buf(yb_b) ||
            is_private_buf(pm_b) || is_private_buf(d0_b) ||
            is_private_buf(w0_b) || is_private_buf(tf_b) ||
            is_private_buf(tc_b) || is_private_buf(pr_b) ||
            is_private_buf(fl_b) || is_private_buf(ps_b) ||
            is_private_buf(do_b) || is_private_buf(wo_b) ||
            is_private_buf(tr_b) || is_private_buf(ms_b) ||
            is_private_buf(cc_b) || is_private_buf(en_b) ||
            is_private_buf(sb_b);
        if ((ctx->mode == BM_POWER_CPU || ctx->mode == BM_POWER_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        if (ctx->mode == BM_POWER_CPU) {
            return bm_cpu_power_transient_swing_f32(
                desc, (const float *)mi_b.contents, (const float *)di_b.contents,
                (const float *)em_b.contents,
                gf_b ? (const uint32_t *)gf_b.contents : NULL,
                (const float *)yg_b.contents, (const float *)yb_b.contents,
                (const float *)pm_b.contents, (const float *)d0_b.contents,
                (const float *)w0_b.contents, (const float *)tf_b.contents,
                (const float *)tc_b.contents, (const uint32_t *)pr_b.contents,
                (const uint32_t *)fl_b.contents, (const uint32_t *)ps_b.contents,
                (float *)do_b.contents, (float *)wo_b.contents,
                tr_b ? (float *)tr_b.contents : NULL, (float *)ms_b.contents,
                (float *)cc_b.contents, (float *)en_b.contents,
                (uint32_t *)sb_b.contents, params, info);
        }

        const int try_hetero =
            !any_priv &&
            (ctx->mode == BM_POWER_HETERO ||
             (ctx->mode == BM_POWER_AUTO && desc->n_scenarios >= 64u));
        if (try_hetero) {
            const uint64_t key =
                mix_key(desc->n_scenarios, desc->n_gens,
                        ((uint64_t)desc->n_steps << 4) | desc->integ,
                        params ? params->threads : 0u);
            const double work = (double)b * (double)g * (double)g * desc->n_steps;
            pthread_mutex_lock(&ctx->lock);
            double frac = 0.0;
            const int path = hetero_select_path(ctx, PWR_OP_SWING, key, &frac);
            const int cal_wait = hetero_want_cal_wait(ctx, PWR_OP_SWING, key);
            const uint64_t g_items =
                (path == 0) ? choose_gpu_items(desc->n_scenarios, frac, 32ull)
                            : 0ull;
            if (path == 1) {
                pthread_mutex_unlock(&ctx->lock);
                const uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_power_transient_swing_f32(
                    desc, (const float *)mi_b.contents,
                    (const float *)di_b.contents, (const float *)em_b.contents,
                    gf_b ? (const uint32_t *)gf_b.contents : NULL,
                    (const float *)yg_b.contents, (const float *)yb_b.contents,
                    (const float *)pm_b.contents, (const float *)d0_b.contents,
                    (const float *)w0_b.contents, (const float *)tf_b.contents,
                    (const float *)tc_b.contents,
                    (const uint32_t *)pr_b.contents,
                    (const uint32_t *)fl_b.contents,
                    (const uint32_t *)ps_b.contents, (float *)do_b.contents,
                    (float *)wo_b.contents,
                    tr_b ? (float *)tr_b.contents : NULL,
                    (float *)ms_b.contents, (float *)cc_b.contents,
                    (float *)en_b.contents, (uint32_t *)sb_b.contents, params,
                    info);
                const uint64_t dt = bm_cpu_now_ns() - t0;
                if (st == BM_OK) {
                    pthread_mutex_lock(&ctx->lock);
                    hetero_record_cpu_only(ctx, PWR_OP_SWING, key, work, dt);
                    pthread_mutex_unlock(&ctx->lock);
                }
                return st;
            }
            if (path == 0 && g_items > 0ull && g_items < desc->n_scenarios) {
                const uint32_t split = (uint32_t)g_items;
                const uint64_t tw0 = bm_cpu_now_ns();
                st = bm_power_validate_swing(
                    desc, (const float *)mi_b.contents,
                    (const float *)di_b.contents, (const float *)em_b.contents,
                    gf_b ? (const uint32_t *)gf_b.contents : NULL,
                    (const float *)yg_b.contents, (const float *)yb_b.contents,
                    (const float *)pm_b.contents, (const float *)d0_b.contents,
                    (const float *)w0_b.contents, (const float *)tf_b.contents,
                    (const float *)tc_b.contents,
                    (const uint32_t *)pr_b.contents,
                    (const uint32_t *)fl_b.contents,
                    (const uint32_t *)ps_b.contents);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                swing_sc_b sb;
                if (!swing_prep_scratch(ctx->sync_sc, ctx->dev, desc, split,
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
                swing_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, split, 0,
                                  mi_b, 0u, di_b, 0u, em_b, 0u, gf_b, 0u, yg_b,
                                  0u, yb_b, 0u, pm_b, 0u, d0_b, 0u, w0_b, 0u,
                                  tf_b, 0u, tc_b, 0u, pr_b, 0u, fl_b, 0u, ps_b,
                                  0u, do_b, 0u, wo_b, 0u, tr_b, 0u, ms_b, 0u,
                                  cc_b, 0u, en_b, 0u, sb_b, 0u, nil, 0u);
                [enc endEncoding];
                const int need_ts = (info != NULL) || cal_wait;
                uint64_t sig = 0ull;
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];

                const uint64_t tc0 = bm_cpu_now_ns();
                const uint32_t nt = resolve_threads(
                    params, (uint64_t)(desc->n_scenarios - split) * g * g * desc->n_steps * 4ull);
                bm_status cst = bm_power_cpu_swing_range(
                    desc, (const float *)mi_b.contents,
                    (const float *)di_b.contents, (const float *)em_b.contents,
                    gf_b ? (const uint32_t *)gf_b.contents : NULL,
                    (const float *)yg_b.contents, (const float *)yb_b.contents,
                    (const float *)pm_b.contents, (const float *)d0_b.contents,
                    (const float *)w0_b.contents, (const float *)tf_b.contents,
                    (const float *)tc_b.contents,
                    (const uint32_t *)pr_b.contents,
                    (const uint32_t *)fl_b.contents,
                    (const uint32_t *)ps_b.contents, split, desc->n_scenarios,
                    (float *)do_b.contents, (float *)wo_b.contents,
                    tr_b ? (float *)tr_b.contents : NULL,
                    (float *)ms_b.contents, (float *)cc_b.contents,
                    (float *)en_b.contents, (uint32_t *)sb_b.contents, nt);
                const uint64_t cpu_ns = bm_cpu_now_ns() - tc0;

                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        const CFTimeInterval gs = cb.GPUStartTime,
                                             ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst != BM_OK) [cb waitUntilCompleted];
                    else if (cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
                if (gst == BM_OK) {
                    gst = flags_status(*(const uint32_t *)sb.st_buf.contents);
                }
                st = merge_err(gst, cst);
                if (st == BM_OK) {
                    hetero_record_split(ctx, PWR_OP_SWING, key, work, split,
                                        desc->n_scenarios, (uint64_t)gpu_ns,
                                        cpu_ns, wall_ns, need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (st != BM_OK) return st;
                fill_swing_info(info, desc, split, desc->n_scenarios - split,
                                gpu_ns, 0, do_b, wo_b, ms_b, sb_b);
                return BM_OK;
            }
            const uint64_t tw0 = bm_cpu_now_ns();
            swing_sc_b sb;
            if (!swing_prep_scratch(ctx->sync_sc, ctx->dev, desc,
                                    desc->n_scenarios, &sb)) {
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
            swing_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_scenarios,
                              1, mi_b, 0u, di_b, 0u, em_b, 0u, gf_b, 0u, yg_b,
                              0u, yb_b, 0u, pm_b, 0u, d0_b, 0u, w0_b, 0u, tf_b,
                              0u, tc_b, 0u, pr_b, 0u, fl_b, 0u, ps_b, 0u, do_b,
                              0u, wo_b, 0u, tr_b, 0u, ms_b, 0u, cc_b, 0u, en_b,
                              0u, sb_b, 0u, nil, 0u);
            [enc endEncoding];
            double gpu_ns = 0.0;
            st = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            if (st == BM_OK) {
                st = flags_status(*(const uint32_t *)sb.st_buf.contents);
            }
            if (st == BM_OK && path == 2) {
                hetero_record_gpu_only(ctx, PWR_OP_SWING, key, work, wall_ns);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st != BM_OK) return st;
            fill_swing_info(info, desc, desc->n_scenarios, 0ull, gpu_ns, 0,
                            do_b, wo_b, ms_b, sb_b);
            return BM_OK;
        }

        pthread_mutex_lock(&ctx->lock);
        swing_sc_b sb;
        if (!swing_prep_scratch(ctx->sync_sc, ctx->dev, desc, desc->n_scenarios,
                                &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        swing_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_scenarios, 1,
                          mi_b, 0u, di_b, 0u, em_b, 0u, gf_b, 0u, yg_b, 0u,
                          yb_b, 0u, pm_b, 0u, d0_b, 0u, w0_b, 0u, tf_b, 0u,
                          tc_b, 0u, pr_b, 0u, fl_b, 0u, ps_b, 0u, do_b, 0u,
                          wo_b, 0u, tr_b, 0u, ms_b, 0u, cc_b, 0u, en_b, 0u,
                          sb_b, 0u, nil, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
        if (st == BM_OK) {
            st = flags_status(*(const uint32_t *)sb.st_buf.contents);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        fill_swing_info(info, desc, desc->n_scenarios, 0ull, gpu_ns, any_priv,
                        do_b, wo_b, ms_b, sb_b);
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Pillar 6: Symmetrical-Component 3-Phase & SLG Short-Circuit Fault Analysis
// ---------------------------------------------------------------------------

typedef struct sc_sc_b {
    id<MTLBuffer> st_buf, dummy;
} sc_sc_b;

static int sc_prep_scratch(BmPowerScratch *sc, id<MTLDevice> dev, sc_sc_b *out)
{
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, 64ull) || !scratch_add(&tot, 64ull)) return 0;
    out->st_buf = ensure_sh(sc, dev, SC_S_STATUS, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    return out->st_buf != nil && out->dummy != nil;
}

static void sc_encode_core(
    id<MTLComputeCommandEncoder> enc, pwr_gpu_cache *c, const sc_sc_b *sb,
    const bm_power_sc_desc *desc, uint32_t k_lo, uint32_t k_hi, int do_val,
    id<MTLBuffer> z0r_b, size_t z0r_o, id<MTLBuffer> z0i_b, size_t z0i_o,
    id<MTLBuffer> z1r_b, size_t z1r_o, id<MTLBuffer> z1i_b, size_t z1i_o,
    id<MTLBuffer> z2r_b, size_t z2r_o, id<MTLBuffer> z2i_b, size_t z2i_o,
    id<MTLBuffer> vpr_b, size_t vpr_o, id<MTLBuffer> vpi_b, size_t vpi_o,
    id<MTLBuffer> zfr_b, size_t zfr_o, id<MTLBuffer> zfi_b, size_t zfi_o,
    id<MTLBuffer> i3r_b, size_t i3r_o, id<MTLBuffer> i3i_b, size_t i3i_o,
    id<MTLBuffer> i3m_b, size_t i3m_o, id<MTLBuffer> isr_b, size_t isr_o,
    id<MTLBuffer> isi_b, size_t isi_o, id<MTLBuffer> ism_b, size_t ism_o,
    id<MTLBuffer> vm3_b, size_t vm3_o, id<MTLBuffer> sg3_b, size_t sg3_o,
    id<MTLBuffer> vms_b, size_t vms_o, id<MTLBuffer> sgs_b, size_t sgs_o,
    id<MTLBuffer> vp3r_b, size_t vp3r_o, id<MTLBuffer> vp3i_b, size_t vp3i_o,
    id<MTLBuffer> sum_b, size_t sum_o)
{
    const uint32_t span = k_hi - k_lo;
    const int do_3ph = desc->fault_type != BM_POWER_FAULT_SLG;
    const int do_slg = desc->fault_type != BM_POWER_FAULT_3PH;
    uint32_t mask = 0u;
    if (do_slg && z2r_b != nil) mask |= 1u;
    if (zfr_b != nil) mask |= 2u;
    if (do_3ph && vp3r_b != nil) mask |= 4u;
    pwr_sc_p p = {desc->n_buses, (uint32_t)desc->fault_type, k_lo, k_hi,
                  desc->v_sag_thresh, mask, 0u, 0u};

    enc_zero_u32(enc, c, sb->st_buf, 0u, 8u);
    if (do_val) {
        // O(N) 1D validation only; off-diagonal Z finiteness is fused into k_sc_solve!
        [enc setComputePipelineState:c->pso[K_VAL_SC_1D]];
        [enc setBuffer:(do_slg && z0r_b ? z0r_b : sb->dummy)
                offset:(do_slg && z0r_b ? z0r_o : 0u) atIndex:0];
        [enc setBuffer:(do_slg && z0i_b ? z0i_b : sb->dummy)
                offset:(do_slg && z0i_b ? z0i_o : 0u) atIndex:1];
        [enc setBuffer:z1r_b offset:z1r_o atIndex:2];
        [enc setBuffer:z1i_b offset:z1i_o atIndex:3];
        [enc setBuffer:(do_slg && z2r_b ? z2r_b : sb->dummy)
                offset:(do_slg && z2r_b ? z2r_o : 0u) atIndex:4];
        [enc setBuffer:(do_slg && z2i_b ? z2i_b : sb->dummy)
                offset:(do_slg && z2i_b ? z2i_o : 0u) atIndex:5];
        [enc setBuffer:vpr_b offset:vpr_o atIndex:6];
        [enc setBuffer:vpi_b offset:vpi_o atIndex:7];
        [enc setBuffer:(zfr_b ? zfr_b : sb->dummy) offset:(zfr_b ? zfr_o : 0u) atIndex:8];
        [enc setBuffer:(zfi_b ? zfi_b : sb->dummy) offset:(zfi_b ? zfi_o : 0u) atIndex:9];
        [enc setBuffer:sb->st_buf offset:0u atIndex:10];
        [enc setBytes:&p length:sizeof p atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(desc->n_buses, PWR_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];
    }

    [enc setComputePipelineState:c->pso[K_SC_SOLVE]];
    [enc setBuffer:(do_slg && z0r_b ? z0r_b : sb->dummy)
            offset:(do_slg && z0r_b ? z0r_o : 0u) atIndex:0];
    [enc setBuffer:(do_slg && z0i_b ? z0i_b : sb->dummy)
            offset:(do_slg && z0i_b ? z0i_o : 0u) atIndex:1];
    [enc setBuffer:z1r_b offset:z1r_o atIndex:2];
    [enc setBuffer:z1i_b offset:z1i_o atIndex:3];
    [enc setBuffer:(do_slg && z2r_b ? z2r_b : sb->dummy)
            offset:(do_slg && z2r_b ? z2r_o : 0u) atIndex:4];
    [enc setBuffer:(do_slg && z2i_b ? z2i_b : sb->dummy)
            offset:(do_slg && z2i_b ? z2i_o : 0u) atIndex:5];
    [enc setBuffer:vpr_b offset:vpr_o atIndex:6];
    [enc setBuffer:vpi_b offset:vpi_o atIndex:7];
    [enc setBuffer:(zfr_b ? zfr_b : sb->dummy) offset:(zfr_b ? zfr_o : 0u) atIndex:8];
    [enc setBuffer:(zfi_b ? zfi_b : sb->dummy) offset:(zfi_b ? zfi_o : 0u) atIndex:9];
    [enc setBuffer:(do_3ph && i3r_b ? i3r_b : sb->dummy)
            offset:(do_3ph && i3r_b ? i3r_o : 0u) atIndex:10];
    [enc setBuffer:(do_3ph && i3i_b ? i3i_b : sb->dummy)
            offset:(do_3ph && i3i_b ? i3i_o : 0u) atIndex:11];
    [enc setBuffer:(do_3ph && i3m_b ? i3m_b : sb->dummy)
            offset:(do_3ph && i3m_b ? i3m_o : 0u) atIndex:12];
    [enc setBuffer:(do_slg && isr_b ? isr_b : sb->dummy)
            offset:(do_slg && isr_b ? isr_o : 0u) atIndex:13];
    [enc setBuffer:(do_slg && isi_b ? isi_b : sb->dummy)
            offset:(do_slg && isi_b ? isi_o : 0u) atIndex:14];
    [enc setBuffer:(do_slg && ism_b ? ism_b : sb->dummy)
            offset:(do_slg && ism_b ? ism_o : 0u) atIndex:15];
    [enc setBuffer:(do_3ph && vm3_b ? vm3_b : sb->dummy)
            offset:(do_3ph && vm3_b ? vm3_o : 0u) atIndex:16];
    [enc setBuffer:(do_3ph && sg3_b ? sg3_b : sb->dummy)
            offset:(do_3ph && sg3_b ? sg3_o : 0u) atIndex:17];
    [enc setBuffer:(do_slg && vms_b ? vms_b : sb->dummy)
            offset:(do_slg && vms_b ? vms_o : 0u) atIndex:18];
    [enc setBuffer:(do_slg && sgs_b ? sgs_b : sb->dummy)
            offset:(do_slg && sgs_b ? sgs_o : 0u) atIndex:19];
    [enc setBuffer:(do_3ph && vp3r_b ? vp3r_b : sb->dummy)
            offset:(do_3ph && vp3r_b ? vp3r_o : 0u) atIndex:20];
    [enc setBuffer:(do_3ph && vp3i_b ? vp3i_b : sb->dummy)
            offset:(do_3ph && vp3i_b ? vp3i_o : 0u) atIndex:21];
    [enc setBuffer:sb->st_buf offset:0u atIndex:22];
    [enc setBytes:&p length:sizeof p atIndex:23];
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PWR_TG, 1u, 1u)];

    if (sum_b != nil) {
        id<MTLBuffer> mb = (desc->fault_type != BM_POWER_FAULT_SLG) ? i3m_b : ism_b;
        const size_t mo = (desc->fault_type != BM_POWER_FAULT_SLG) ? i3m_o : ism_o;
        pwr_sum_p sp = {desc->n_buses, desc->n_buses, 1u, 0u};
        enc_summary(enc, c, sb->dummy, mb, mo, nil, 0u, mb, mo, sb->st_buf,
                    sum_b, sum_o, sp);
    }
}

bm_status bm_gpu_power_short_circuit_f32_encode(
    bm_gpu_power *ctx, void *cb_ptr, const bm_power_sc_desc *desc,
    void *z0r_ptr, size_t z0r_off, void *z0i_ptr, size_t z0i_off, void *z1r_ptr,
    size_t z1r_off, void *z1i_ptr, size_t z1i_off, void *z2r_ptr,
    size_t z2r_off, void *z2i_ptr, size_t z2i_off, void *vpr_ptr,
    size_t vpr_off, void *vpi_ptr, size_t vpi_off, void *zfr_ptr,
    size_t zfr_off, void *zfi_ptr, size_t zfi_off, void *i3r_ptr,
    size_t i3r_off, void *i3i_ptr, size_t i3i_off, void *i3m_ptr,
    size_t i3m_off, void *isr_ptr, size_t isr_off, void *isi_ptr,
    size_t isi_off, void *ism_ptr, size_t ism_off, void *vm3_ptr,
    size_t vm3_off, void *sg3_ptr, size_t sg3_off, void *vms_ptr,
    size_t vms_off, void *sgs_ptr, size_t sgs_off, void *vp3r_ptr,
    size_t vp3r_off, void *vp3i_ptr, size_t vp3i_off, void *sum_ptr,
    size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_power_sc_desc_check(desc);
    if (st != BM_OK) return st;
    const int do_3ph = desc->fault_type != BM_POWER_FAULT_SLG;
    const int do_slg = desc->fault_type != BM_POWER_FAULT_3PH;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> z0r_b = (__bridge id<MTLBuffer>)z0r_ptr;
        id<MTLBuffer> z0i_b = (__bridge id<MTLBuffer>)z0i_ptr;
        id<MTLBuffer> z1r_b = (__bridge id<MTLBuffer>)z1r_ptr;
        id<MTLBuffer> z1i_b = (__bridge id<MTLBuffer>)z1i_ptr;
        id<MTLBuffer> z2r_b = (__bridge id<MTLBuffer>)z2r_ptr;
        id<MTLBuffer> z2i_b = (__bridge id<MTLBuffer>)z2i_ptr;
        id<MTLBuffer> vpr_b = (__bridge id<MTLBuffer>)vpr_ptr;
        id<MTLBuffer> vpi_b = (__bridge id<MTLBuffer>)vpi_ptr;
        id<MTLBuffer> zfr_b = (__bridge id<MTLBuffer>)zfr_ptr;
        id<MTLBuffer> zfi_b = (__bridge id<MTLBuffer>)zfi_ptr;
        id<MTLBuffer> i3r_b = (__bridge id<MTLBuffer>)i3r_ptr;
        id<MTLBuffer> i3i_b = (__bridge id<MTLBuffer>)i3i_ptr;
        id<MTLBuffer> i3m_b = (__bridge id<MTLBuffer>)i3m_ptr;
        id<MTLBuffer> isr_b = (__bridge id<MTLBuffer>)isr_ptr;
        id<MTLBuffer> isi_b = (__bridge id<MTLBuffer>)isi_ptr;
        id<MTLBuffer> ism_b = (__bridge id<MTLBuffer>)ism_ptr;
        id<MTLBuffer> vm3_b = (__bridge id<MTLBuffer>)vm3_ptr;
        id<MTLBuffer> sg3_b = (__bridge id<MTLBuffer>)sg3_ptr;
        id<MTLBuffer> vms_b = (__bridge id<MTLBuffer>)vms_ptr;
        id<MTLBuffer> sgs_b = (__bridge id<MTLBuffer>)sgs_ptr;
        id<MTLBuffer> vp3r_b = (__bridge id<MTLBuffer>)vp3r_ptr;
        id<MTLBuffer> vp3i_b = (__bridge id<MTLBuffer>)vp3i_ptr;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t n = desc->n_buses, n4 = n * 4ull, nn4 = n * n * 4ull;
        if (((z2r_b == nil) != (z2i_b == nil)) ||
            ((zfr_b == nil) != (zfi_b == nil)) ||
            ((vp3r_b == nil) != (vp3i_b == nil))) {
            return BM_ERR_ARG;
        }
        if (!check_range(z1r_b, ctx->dev, z1r_off, nn4) ||
            !check_range(z1i_b, ctx->dev, z1i_off, nn4) ||
            !check_range(vpr_b, ctx->dev, vpr_off, n4) ||
            !check_range(vpi_b, ctx->dev, vpi_off, n4) ||
            (zfr_b && (!check_range(zfr_b, ctx->dev, zfr_off, n4) ||
                       !check_range(zfi_b, ctx->dev, zfi_off, n4))) ||
            (do_3ph && (!check_range(i3r_b, ctx->dev, i3r_off, n4) ||
                        !check_range(i3i_b, ctx->dev, i3i_off, n4) ||
                        !check_range(i3m_b, ctx->dev, i3m_off, n4) ||
                        !check_range(vm3_b, ctx->dev, vm3_off, n4) ||
                        !check_range(sg3_b, ctx->dev, sg3_off, n4))) ||
            (do_3ph && vp3r_b &&
             (!check_range(vp3r_b, ctx->dev, vp3r_off, nn4) ||
              !check_range(vp3i_b, ctx->dev, vp3i_off, nn4))) ||
            (do_slg && (!check_range(z0r_b, ctx->dev, z0r_off, nn4) ||
                        !check_range(z0i_b, ctx->dev, z0i_off, nn4) ||
                        (z2r_b && (!check_range(z2r_b, ctx->dev, z2r_off, nn4) ||
                                   !check_range(z2i_b, ctx->dev, z2i_off, nn4))) ||
                        !check_range(isr_b, ctx->dev, isr_off, n4) ||
                        !check_range(isi_b, ctx->dev, isi_off, n4) ||
                        !check_range(ism_b, ctx->dev, ism_off, n4) ||
                        !check_range(vms_b, ctx->dev, vms_off, n4) ||
                        !check_range(sgs_b, ctx->dev, sgs_off, n4))) ||
            (sum_b && !check_range(sum_b, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const pwr_mtl_range outs[] = {
            {i3r_b, i3r_off, do_3ph ? n4 : 0ull},
            {i3i_b, i3i_off, do_3ph ? n4 : 0ull},
            {i3m_b, i3m_off, do_3ph ? n4 : 0ull},
            {isr_b, isr_off, do_slg ? n4 : 0ull},
            {isi_b, isi_off, do_slg ? n4 : 0ull},
            {ism_b, ism_off, do_slg ? n4 : 0ull},
            {vm3_b, vm3_off, do_3ph ? n4 : 0ull},
            {sg3_b, sg3_off, do_3ph ? n4 : 0ull},
            {vms_b, vms_off, do_slg ? n4 : 0ull},
            {sgs_b, sgs_off, do_slg ? n4 : 0ull},
            {vp3r_b, vp3r_off, (do_3ph && vp3r_b) ? nn4 : 0ull},
            {vp3i_b, vp3i_off, (do_3ph && vp3i_b) ? nn4 : 0ull},
            {sum_b, sum_off, sum_b ? 16ull : 0ull},
        };
        const pwr_mtl_range ins[] = {
            {z0r_b, z0r_off, do_slg ? nn4 : 0ull},
            {z0i_b, z0i_off, do_slg ? nn4 : 0ull},
            {z1r_b, z1r_off, nn4},  {z1i_b, z1i_off, nn4},
            {z2r_b, z2r_off, (do_slg && z2r_b) ? nn4 : 0ull},
            {z2i_b, z2i_off, (do_slg && z2i_b) ? nn4 : 0ull},
            {vpr_b, vpr_off, n4},   {vpi_b, vpi_off, n4},
            {zfr_b, zfr_off, zfr_b ? n4 : 0ull},
            {zfi_b, zfi_off, zfi_b ? n4 : 0ull},
        };
        if (check_mtl_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                               sizeof ins / sizeof ins[0])) {
            return BM_ERR_ARG;
        }
        BmPowerScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        sc_sc_b sb;
        if (!sc_prep_scratch(sc, ctx->dev, &sb)) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        sc_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_buses, 1, z0r_b,
                       z0r_off, z0i_b, z0i_off, z1r_b, z1r_off, z1i_b, z1i_off,
                       z2r_b, z2r_off, z2i_b, z2i_off, vpr_b, vpr_off, vpi_b,
                       vpi_off, zfr_b, zfr_off, zfi_b, zfi_off, i3r_b, i3r_off,
                       i3i_b, i3i_off, i3m_b, i3m_off, isr_b, isr_off, isi_b,
                       isi_off, ism_b, ism_off, vm3_b, vm3_off, sg3_b, sg3_off,
                       vms_b, vms_off, sgs_b, sgs_off, vp3r_b, vp3r_off, vp3i_b,
                       vp3i_off, sum_b, sum_off);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

static void fill_sc_info(bm_power_info *info, const bm_power_sc_desc *desc,
                         uint64_t g_items, uint64_t c_items, double gpu_ns,
                         int any_priv, id<MTLBuffer> i3m_b, id<MTLBuffer> ism_b)
{
    if (info == NULL) return;
    memset(info, 0, sizeof *info);
    info->gpu_items = g_items;
    info->cpu_items = c_items;
    info->gpu_ns = gpu_ns;
    if (!any_priv) {
        const int do_3ph = desc->fault_type != BM_POWER_FAULT_SLG;
        const int do_slg = desc->fault_type != BM_POWER_FAULT_3PH;
        if (do_3ph) {
            const float *p = (const float *)i3m_b.contents;
            host_vec_stats(p, desc->n_buses, &info->output_rms,
                           &info->output_peak);
            double mx = 0.0;
            for (uint32_t k = 0u; k < desc->n_buses; k++) {
                if ((double)p[k] > mx) mx = (double)p[k];
            }
            info->max_fault_current_3ph = mx;
        }
        if (do_slg) {
            const float *p = (const float *)ism_b.contents;
            if (!do_3ph) {
                host_vec_stats(p, desc->n_buses, &info->output_rms,
                               &info->output_peak);
            }
            double mx = 0.0;
            for (uint32_t k = 0u; k < desc->n_buses; k++) {
                if ((double)p[k] > mx) mx = (double)p[k];
            }
            info->max_fault_current_slg = mx;
        }
    }
}

bm_status bm_gpu_power_short_circuit_f32(
    bm_gpu_power *ctx, const bm_power_sc_desc *desc, void *z0r_ptr,
    void *z0i_ptr, void *z1r_ptr, void *z1i_ptr, void *z2r_ptr, void *z2i_ptr,
    void *vpr_ptr, void *vpi_ptr, void *zfr_ptr, void *zfi_ptr, void *i3r_ptr,
    void *i3i_ptr, void *i3m_ptr, void *isr_ptr, void *isi_ptr, void *ism_ptr,
    void *vm3_ptr, void *sg3_ptr, void *vms_ptr, void *sgs_ptr, void *vp3r_ptr,
    void *vp3i_ptr, const bm_power_params *params, bm_power_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_power_sc_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_power_params_check(params);
    if (st != BM_OK) return st;
    const int do_3ph = desc->fault_type != BM_POWER_FAULT_SLG;
    const int do_slg = desc->fault_type != BM_POWER_FAULT_3PH;
    @autoreleasepool {
        id<MTLBuffer> z0r_b = (__bridge id<MTLBuffer>)z0r_ptr;
        id<MTLBuffer> z0i_b = (__bridge id<MTLBuffer>)z0i_ptr;
        id<MTLBuffer> z1r_b = (__bridge id<MTLBuffer>)z1r_ptr;
        id<MTLBuffer> z1i_b = (__bridge id<MTLBuffer>)z1i_ptr;
        id<MTLBuffer> z2r_b = (__bridge id<MTLBuffer>)z2r_ptr;
        id<MTLBuffer> z2i_b = (__bridge id<MTLBuffer>)z2i_ptr;
        id<MTLBuffer> vpr_b = (__bridge id<MTLBuffer>)vpr_ptr;
        id<MTLBuffer> vpi_b = (__bridge id<MTLBuffer>)vpi_ptr;
        id<MTLBuffer> zfr_b = (__bridge id<MTLBuffer>)zfr_ptr;
        id<MTLBuffer> zfi_b = (__bridge id<MTLBuffer>)zfi_ptr;
        id<MTLBuffer> i3r_b = (__bridge id<MTLBuffer>)i3r_ptr;
        id<MTLBuffer> i3i_b = (__bridge id<MTLBuffer>)i3i_ptr;
        id<MTLBuffer> i3m_b = (__bridge id<MTLBuffer>)i3m_ptr;
        id<MTLBuffer> isr_b = (__bridge id<MTLBuffer>)isr_ptr;
        id<MTLBuffer> isi_b = (__bridge id<MTLBuffer>)isi_ptr;
        id<MTLBuffer> ism_b = (__bridge id<MTLBuffer>)ism_ptr;
        id<MTLBuffer> vm3_b = (__bridge id<MTLBuffer>)vm3_ptr;
        id<MTLBuffer> sg3_b = (__bridge id<MTLBuffer>)sg3_ptr;
        id<MTLBuffer> vms_b = (__bridge id<MTLBuffer>)vms_ptr;
        id<MTLBuffer> sgs_b = (__bridge id<MTLBuffer>)sgs_ptr;
        id<MTLBuffer> vp3r_b = (__bridge id<MTLBuffer>)vp3r_ptr;
        id<MTLBuffer> vp3i_b = (__bridge id<MTLBuffer>)vp3i_ptr;

        const uint64_t n = desc->n_buses, n4 = n * 4ull, nn4 = n * n * 4ull;
        if (((z2r_b == nil) != (z2i_b == nil)) ||
            ((zfr_b == nil) != (zfi_b == nil)) ||
            ((vp3r_b == nil) != (vp3i_b == nil))) {
            return BM_ERR_ARG;
        }
        if (!check_range(z1r_b, ctx->dev, 0u, nn4) ||
            !check_range(z1i_b, ctx->dev, 0u, nn4) ||
            !check_range(vpr_b, ctx->dev, 0u, n4) ||
            !check_range(vpi_b, ctx->dev, 0u, n4) ||
            (zfr_b && (!check_range(zfr_b, ctx->dev, 0u, n4) ||
                       !check_range(zfi_b, ctx->dev, 0u, n4))) ||
            (do_3ph && (!check_range(i3r_b, ctx->dev, 0u, n4) ||
                        !check_range(i3i_b, ctx->dev, 0u, n4) ||
                        !check_range(i3m_b, ctx->dev, 0u, n4) ||
                        !check_range(vm3_b, ctx->dev, 0u, n4) ||
                        !check_range(sg3_b, ctx->dev, 0u, n4))) ||
            (do_3ph && vp3r_b &&
             (!check_range(vp3r_b, ctx->dev, 0u, nn4) ||
              !check_range(vp3i_b, ctx->dev, 0u, nn4))) ||
            (do_slg && (!check_range(z0r_b, ctx->dev, 0u, nn4) ||
                        !check_range(z0i_b, ctx->dev, 0u, nn4) ||
                        (z2r_b && (!check_range(z2r_b, ctx->dev, 0u, nn4) ||
                                   !check_range(z2i_b, ctx->dev, 0u, nn4))) ||
                        !check_range(isr_b, ctx->dev, 0u, n4) ||
                        !check_range(isi_b, ctx->dev, 0u, n4) ||
                        !check_range(ism_b, ctx->dev, 0u, n4) ||
                        !check_range(vms_b, ctx->dev, 0u, n4) ||
                        !check_range(sgs_b, ctx->dev, 0u, n4)))) {
            return BM_ERR_ARG;
        }
        const pwr_mtl_range outs[] = {
            {i3r_b, 0u, do_3ph ? n4 : 0ull}, {i3i_b, 0u, do_3ph ? n4 : 0ull},
            {i3m_b, 0u, do_3ph ? n4 : 0ull}, {isr_b, 0u, do_slg ? n4 : 0ull},
            {isi_b, 0u, do_slg ? n4 : 0ull}, {ism_b, 0u, do_slg ? n4 : 0ull},
            {vm3_b, 0u, do_3ph ? n4 : 0ull}, {sg3_b, 0u, do_3ph ? n4 : 0ull},
            {vms_b, 0u, do_slg ? n4 : 0ull}, {sgs_b, 0u, do_slg ? n4 : 0ull},
            {vp3r_b, 0u, (do_3ph && vp3r_b) ? nn4 : 0ull},
            {vp3i_b, 0u, (do_3ph && vp3i_b) ? nn4 : 0ull},
        };
        const pwr_mtl_range ins[] = {
            {z0r_b, 0u, do_slg ? nn4 : 0ull}, {z0i_b, 0u, do_slg ? nn4 : 0ull},
            {z1r_b, 0u, nn4},                 {z1i_b, 0u, nn4},
            {z2r_b, 0u, (do_slg && z2r_b) ? nn4 : 0ull},
            {z2i_b, 0u, (do_slg && z2i_b) ? nn4 : 0ull},
            {vpr_b, 0u, n4},                  {vpi_b, 0u, n4},
            {zfr_b, 0u, zfr_b ? n4 : 0ull},   {zfi_b, 0u, zfi_b ? n4 : 0ull},
        };
        if (check_mtl_overlaps(outs, sizeof outs / sizeof outs[0], ins,
                               sizeof ins / sizeof ins[0])) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(z1r_b) || is_private_buf(z1i_b) ||
            is_private_buf(vpr_b) || is_private_buf(vpi_b) ||
            is_private_buf(zfr_b) || is_private_buf(zfi_b) ||
            (do_3ph && (is_private_buf(i3r_b) || is_private_buf(i3i_b) ||
                        is_private_buf(i3m_b) || is_private_buf(vm3_b) ||
                        is_private_buf(sg3_b) || is_private_buf(vp3r_b) ||
                        is_private_buf(vp3i_b))) ||
            (do_slg && (is_private_buf(z0r_b) || is_private_buf(z0i_b) ||
                        is_private_buf(z2r_b) || is_private_buf(z2i_b) ||
                        is_private_buf(isr_b) || is_private_buf(isi_b) ||
                        is_private_buf(ism_b) || is_private_buf(vms_b) ||
                        is_private_buf(sgs_b)));
        if ((ctx->mode == BM_POWER_CPU || ctx->mode == BM_POWER_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        if (ctx->mode == BM_POWER_CPU) {
            return bm_cpu_power_short_circuit_f32(
                desc, do_slg ? (const float *)z0r_b.contents : NULL,
                do_slg ? (const float *)z0i_b.contents : NULL,
                (const float *)z1r_b.contents, (const float *)z1i_b.contents,
                (do_slg && z2r_b) ? (const float *)z2r_b.contents : NULL,
                (do_slg && z2i_b) ? (const float *)z2i_b.contents : NULL,
                (const float *)vpr_b.contents, (const float *)vpi_b.contents,
                zfr_b ? (const float *)zfr_b.contents : NULL,
                zfi_b ? (const float *)zfi_b.contents : NULL,
                do_3ph ? (float *)i3r_b.contents : NULL,
                do_3ph ? (float *)i3i_b.contents : NULL,
                do_3ph ? (float *)i3m_b.contents : NULL,
                do_slg ? (float *)isr_b.contents : NULL,
                do_slg ? (float *)isi_b.contents : NULL,
                do_slg ? (float *)ism_b.contents : NULL,
                do_3ph ? (float *)vm3_b.contents : NULL,
                do_3ph ? (uint32_t *)sg3_b.contents : NULL,
                do_slg ? (float *)vms_b.contents : NULL,
                do_slg ? (uint32_t *)sgs_b.contents : NULL,
                (do_3ph && vp3r_b) ? (float *)vp3r_b.contents : NULL,
                (do_3ph && vp3i_b) ? (float *)vp3i_b.contents : NULL, params,
                info);
        }

        const int try_hetero =
            !any_priv &&
            (ctx->mode == BM_POWER_HETERO ||
             (ctx->mode == BM_POWER_AUTO && desc->n_buses >= 256u));
        if (try_hetero) {
            const uint64_t key =
                mix_key(desc->n_buses, (uint64_t)desc->fault_type,
                        (z2r_b != nil ? 1ull : 0ull) | (vp3r_b != nil ? 2ull : 0ull),
                        params ? params->threads : 0u);
            const double work = (double)n * (double)n;
            pthread_mutex_lock(&ctx->lock);
            double frac = 0.0;
            const int path = hetero_select_path(ctx, PWR_OP_SC, key, &frac);
            const int cal_wait = hetero_want_cal_wait(ctx, PWR_OP_SC, key);
            const uint64_t g_items =
                (path == 0) ? choose_gpu_items(desc->n_buses, frac, 32ull)
                            : 0ull;
            if (path == 1) {
                pthread_mutex_unlock(&ctx->lock);
                const uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_power_short_circuit_f32(
                    desc, do_slg ? (const float *)z0r_b.contents : NULL,
                    do_slg ? (const float *)z0i_b.contents : NULL,
                    (const float *)z1r_b.contents, (const float *)z1i_b.contents,
                    (do_slg && z2r_b) ? (const float *)z2r_b.contents : NULL,
                    (do_slg && z2i_b) ? (const float *)z2i_b.contents : NULL,
                    (const float *)vpr_b.contents, (const float *)vpi_b.contents,
                    zfr_b ? (const float *)zfr_b.contents : NULL,
                    zfi_b ? (const float *)zfi_b.contents : NULL,
                    do_3ph ? (float *)i3r_b.contents : NULL,
                    do_3ph ? (float *)i3i_b.contents : NULL,
                    do_3ph ? (float *)i3m_b.contents : NULL,
                    do_slg ? (float *)isr_b.contents : NULL,
                    do_slg ? (float *)isi_b.contents : NULL,
                    do_slg ? (float *)ism_b.contents : NULL,
                    do_3ph ? (float *)vm3_b.contents : NULL,
                    do_3ph ? (uint32_t *)sg3_b.contents : NULL,
                    do_slg ? (float *)vms_b.contents : NULL,
                    do_slg ? (uint32_t *)sgs_b.contents : NULL,
                    (do_3ph && vp3r_b) ? (float *)vp3r_b.contents : NULL,
                    (do_3ph && vp3i_b) ? (float *)vp3i_b.contents : NULL, params,
                    info);
                const uint64_t dt = bm_cpu_now_ns() - t0;
                if (st == BM_OK) {
                    pthread_mutex_lock(&ctx->lock);
                    hetero_record_cpu_only(ctx, PWR_OP_SC, key, work, dt);
                    pthread_mutex_unlock(&ctx->lock);
                }
                return st;
            }
            if (path == 0 && g_items > 0ull && g_items < desc->n_buses) {
                const uint64_t tw0 = bm_cpu_now_ns();
                const uint32_t split = (uint32_t)g_items;
                // O(N) 1D validation only; off-diagonal Z finiteness is fused into
                // GPU k_sc_solve and CPU NEON sc_range_worker in a single pass!
                st = bm_power_validate_sc_1d(
                    desc, do_slg ? (const float *)z0r_b.contents : NULL,
                    do_slg ? (const float *)z0i_b.contents : NULL,
                    (const float *)z1r_b.contents, (const float *)z1i_b.contents,
                    (do_slg && z2r_b) ? (const float *)z2r_b.contents : NULL,
                    (do_slg && z2i_b) ? (const float *)z2i_b.contents : NULL,
                    (const float *)vpr_b.contents, (const float *)vpi_b.contents,
                    zfr_b ? (const float *)zfr_b.contents : NULL,
                    zfi_b ? (const float *)zfi_b.contents : NULL);
                if (st != BM_OK) {
                    if (st == BM_ERR_RANGE) {
                        const uint32_t nt = resolve_threads(
                            params, (uint64_t)n * n * 16ull);
                        st = merge_err(
                            st, bm_power_scan_sc_nonfin(
                                    desc,
                                    do_slg ? (const float *)z0r_b.contents : NULL,
                                    do_slg ? (const float *)z0i_b.contents : NULL,
                                    (const float *)z1r_b.contents,
                                    (const float *)z1i_b.contents,
                                    (do_slg && z2r_b) ? (const float *)z2r_b.contents
                                                      : NULL,
                                    (do_slg && z2i_b) ? (const float *)z2i_b.contents
                                                      : NULL,
                                    nt));
                    }
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                sc_sc_b sb;
                if (!sc_prep_scratch(ctx->sync_sc, ctx->dev, &sb)) {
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
                sc_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, split, 0, z0r_b,
                               0u, z0i_b, 0u, z1r_b, 0u, z1i_b, 0u, z2r_b, 0u,
                               z2i_b, 0u, vpr_b, 0u, vpi_b, 0u, zfr_b, 0u,
                               zfi_b, 0u, i3r_b, 0u, i3i_b, 0u, i3m_b, 0u,
                               isr_b, 0u, isi_b, 0u, ism_b, 0u, vm3_b, 0u,
                               sg3_b, 0u, vms_b, 0u, sgs_b, 0u, vp3r_b, 0u,
                               vp3i_b, 0u, nil, 0u);
                [enc endEncoding];
                const int need_ts = (info != NULL) || cal_wait;
                uint64_t sig = 0ull;
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];

                const uint64_t tc0 = bm_cpu_now_ns();
                const uint32_t nt = resolve_threads(
                    params, (uint64_t)(desc->n_buses - split) * n * 24ull);
                bm_status cst = bm_power_cpu_sc_range(
                    desc, do_slg ? (const float *)z0r_b.contents : NULL,
                    do_slg ? (const float *)z0i_b.contents : NULL,
                    (const float *)z1r_b.contents, (const float *)z1i_b.contents,
                    (do_slg && z2r_b) ? (const float *)z2r_b.contents : NULL,
                    (do_slg && z2i_b) ? (const float *)z2i_b.contents : NULL,
                    (const float *)vpr_b.contents, (const float *)vpi_b.contents,
                    zfr_b ? (const float *)zfr_b.contents : NULL,
                    zfi_b ? (const float *)zfi_b.contents : NULL, split,
                    desc->n_buses, do_3ph ? (float *)i3r_b.contents : NULL,
                    do_3ph ? (float *)i3i_b.contents : NULL,
                    do_3ph ? (float *)i3m_b.contents : NULL,
                    do_slg ? (float *)isr_b.contents : NULL,
                    do_slg ? (float *)isi_b.contents : NULL,
                    do_slg ? (float *)ism_b.contents : NULL,
                    do_3ph ? (float *)vm3_b.contents : NULL,
                    do_3ph ? (uint32_t *)sg3_b.contents : NULL,
                    do_slg ? (float *)vms_b.contents : NULL,
                    do_slg ? (uint32_t *)sgs_b.contents : NULL,
                    (do_3ph && vp3r_b) ? (float *)vp3r_b.contents : NULL,
                    (do_3ph && vp3i_b) ? (float *)vp3i_b.contents : NULL, nt);
                const uint64_t cpu_ns = bm_cpu_now_ns() - tc0;

                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else {
                        const CFTimeInterval gs = cb.GPUStartTime,
                                             ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst != BM_OK) [cb waitUntilCompleted];
                    else if (cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
                if (gst == BM_OK) {
                    gst = flags_status(*(const uint32_t *)sb.st_buf.contents);
                }
                st = merge_err(gst, cst);
                if (st == BM_OK) {
                    hetero_record_split(ctx, PWR_OP_SC, key, work, split,
                                        desc->n_buses, (uint64_t)gpu_ns, cpu_ns,
                                        wall_ns, need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (st != BM_OK) return st;
                fill_sc_info(info, desc, split, desc->n_buses - split, gpu_ns,
                             0, i3m_b, ism_b);
                return BM_OK;
            }
            const uint64_t tw0 = bm_cpu_now_ns();
            sc_sc_b sb;
            if (!sc_prep_scratch(ctx->sync_sc, ctx->dev, &sb)) {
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
            sc_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_buses, 1,
                           z0r_b, 0u, z0i_b, 0u, z1r_b, 0u, z1i_b, 0u, z2r_b,
                           0u, z2i_b, 0u, vpr_b, 0u, vpi_b, 0u, zfr_b, 0u,
                           zfi_b, 0u, i3r_b, 0u, i3i_b, 0u, i3m_b, 0u, isr_b,
                           0u, isi_b, 0u, ism_b, 0u, vm3_b, 0u, sg3_b, 0u,
                           vms_b, 0u, sgs_b, 0u, vp3r_b, 0u, vp3i_b, 0u, nil,
                           0u);
            [enc endEncoding];
            double gpu_ns = 0.0;
            st = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
            const uint64_t wall_ns = bm_cpu_now_ns() - tw0;
            if (st == BM_OK) {
                st = flags_status(*(const uint32_t *)sb.st_buf.contents);
            }
            if (st == BM_OK && path == 2) {
                hetero_record_gpu_only(ctx, PWR_OP_SC, key, work, wall_ns);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st != BM_OK) return st;
            fill_sc_info(info, desc, desc->n_buses, 0ull, gpu_ns, 0, i3m_b,
                         ism_b);
            return BM_OK;
        }

        pthread_mutex_lock(&ctx->lock);
        sc_sc_b sb;
        if (!sc_prep_scratch(ctx->sync_sc, ctx->dev, &sb)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        sc_encode_core(enc, lazy_cache_get(ctx), &sb, desc, 0u, desc->n_buses, 1, z0r_b,
                       0u, z0i_b, 0u, z1r_b, 0u, z1i_b, 0u, z2r_b, 0u, z2i_b,
                       0u, vpr_b, 0u, vpi_b, 0u, zfr_b, 0u, zfi_b, 0u, i3r_b,
                       0u, i3i_b, 0u, i3m_b, 0u, isr_b, 0u, isi_b, 0u, ism_b,
                       0u, vm3_b, 0u, sg3_b, 0u, vms_b, 0u, sgs_b, 0u, vp3r_b,
                       0u, vp3i_b, 0u, nil, 0u);
        [enc endEncoding];
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gpu_ns);
        if (st == BM_OK) {
            st = flags_status(*(const uint32_t *)sb.st_buf.contents);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st != BM_OK) return st;
        fill_sc_info(info, desc, desc->n_buses, 0ull, gpu_ns, any_priv, i3m_b,
                     ism_b);
        return BM_OK;
    }
}
