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

#include <baremetal/mech.h>
#include <baremetal/timing.h>

#define MECH_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU helpers from src/cpu_mech.c
MECH_HIDDEN uint32_t bm_mech_pcores(void);
MECH_HIDDEN void bm_mech_build_plate_mitc4(
    double hx, double hy, double E, double nu, double h, double kappa,
    const uint32_t bc_edges[4], float ke_out[144], float w_int_out[81],
    float minv_out[81]);
MECH_HIDDEN void bm_mech_build_q4_k0(double nu, float k0_out[64]);
MECH_HIDDEN void bm_mech_build_h8_k0(double nu, float k0_out[576]);

MECH_HIDDEN bm_status bm_mech_cpu_frame3d_range(
    const float *node_xyz_in, const uint32_t *elem_nodes_in,
    const float *elem_props_in, const uint32_t *bc_mask_in,
    const float *loads_in, float *disp_out, float *elem_forces_out,
    float *elem_stress_out, float *reactions_out,
    const bm_mech_frame3d_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *sc_out, double *ss_out, double *pk_out);

MECH_HIDDEN bm_status bm_mech_cpu_seismic_range(
    const float *story_props_in, const float *ag_in, const float *init_state_in,
    float *summary_out, float *final_disp_out, float *final_vel_out,
    float *peak_story_drift_out, float *energy_out,
    const bm_mech_seismic_params *params, uint32_t b0, uint32_t b1,
    uint32_t *iters_out, double *tot_out, double *sc_out, double *ss_out,
    double *pk_out);

MECH_HIDDEN bm_status bm_mech_cpu_buckling_range(
    const float *ke_in, const float *kg_in, float *lambda_out, float *modes_out,
    float *resid_out, const bm_mech_buckling_params *params, uint32_t b0,
    uint32_t b1, double *tot_out, double *sc_out, double *ss_out,
    double *pk_out);

MECH_HIDDEN bm_status bm_mech_cpu_resp_spec_range(
    const float *ag_in, const float *periods_in, const float *damping_in,
    const uint32_t *mode_idx_in, const float *mode_weights_in, float *sa_out,
    float *sv_out, float *sd_out, float *cqc_rho_out, float *modal_comb_out,
    const bm_mech_resp_spec_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *sc_out, double *ss_out, double *pk_out);

#define MECH_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define MECH_POOL_KEEP 8u
#define MECH_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define MECH_SUM_BYTES ((size_t)BM_MECH_SUMMARY_WORDS * sizeof(uint32_t))
#define MECH_ST_NONFINITE 1u
#define MECH_ST_RANGE 2u

#define MECH_HETERO_CAL_CALLS 3u
#define MECH_HETERO_WINDOW 64u
#define MECH_HETERO_ALONE_TICK 32u
#define MECH_HETERO_MIN_FRAC 0.05
#define MECH_HETERO_MAX_FRAC 0.97
#define MECH_HETERO_HYSTERESIS 0.02
#define MECH_HETERO_RATE_ALPHA 0.50
#define MECH_HETERO_SNAP_RATIO 1.25

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_mech_mode m)
{
    return m >= BM_MECH_AUTO && m <= BM_MECH_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

// Device match, 4-byte alignment, bounds, and 32-bit offset wraparound guard.
static inline int check_range(id<MTLDevice> dev, id<MTLBuffer> buf, size_t off,
                              size_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct mech_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} mech_mtl_range;

static inline int mtl_ranges_overlap(mech_mtl_range a, mech_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const mech_mtl_range *outs, size_t n_outs,
                              const mech_mtl_range *ins, size_t n_ins)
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
    if ((f & MECH_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & MECH_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline void merge_ssq_host(double sc0, double ss0, double sc1,
                                  double ss1, double *sc_out, double *ss_out)
{
    if (sc1 == 0.0) { *sc_out = sc0; *ss_out = ss0; return; }
    if (sc0 == 0.0) { *sc_out = sc1; *ss_out = ss1; return; }
    if (sc0 >= sc1) {
        double r = sc1 / sc0;
        *sc_out = sc0;
        *ss_out = ss0 + ss1 * r * r;
    } else {
        double r = sc0 / sc1;
        *sc_out = sc1;
        *ss_out = ss1 + ss0 * r * r;
    }
}

static void host_rms_peak_f32(const float *a, size_t n, size_t stride,
                              double *tot_out, double *sc_out, double *ss_out,
                              double *pk_out)
{
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double v = (double)a[i * stride];
        tot += v;
        double av = fabs(v);
        if (av > pk) pk = av;
        if (av == 0.0 || !isfinite(av)) continue;
        if (sc == 0.0) { sc = av; ss = 1.0; }
        else if (av > sc) { double r = sc / av; ss = ss * r * r + 1.0; sc = av; }
        else { double r = av / sc; ss += r * r; }
    }
    if (tot_out != NULL) *tot_out = tot;
    *sc_out = sc; *ss_out = ss; *pk_out = pk;
}

// ---------------------------------------------------------------------------
// Shared Host/Device Parameter & Status Structs
// ---------------------------------------------------------------------------

typedef struct MechStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t aux_count;
    uint32_t pad0;
    float total_val;
    float aux_val;
    float ssq_sc;
    float ssq_ss;
    float peak_val;
    uint32_t aux_bits;
    uint32_t pad1;
    uint32_t pad2;
} MechStatHost;

typedef struct MechCgStateHost {
    float rz_hi, rz_lo, pap_hi, pap_lo;
    float alpha, beta, rhs2_hi, rhs2_lo;
    float rr_hi, rr_lo, tol2, last_rel;
    uint32_t converged, iters_used, oc_stage, pad0;
    float oc_lo, oc_hi, oc_max_a, last_comp;
} MechCgStateHost;

typedef struct MechFrameP {
    uint32_t b_start, b_end, N, M;
    uint32_t D, mask, pad0, pad1;
    // mask: 1=shared_topo, 2=has_eforces, 4=has_estress, 8=has_reac
} MechFrameP;

typedef struct MechPlateP {
    uint32_t nx, ny, cnx, cny;
    uint32_t bc[4];
    uint32_t max_iters, mask, n_tgs, pad0;
    // mask: 1=fixed_iters, 2=has_moments, 4=has_shears, 8=use_mg
    float hx, hy, D, nu;
    float S, tol, omega, pad1;
    float ke[144];
    float w_int[81];
    float minv[81];
} MechPlateP;

typedef struct MechSeisP {
    uint32_t b_start, b_end, Ns, Nt;
    uint32_t max_nw, mask, pad0, pad1;
    // mask: 1=shared_ag, 2=fixed_nw, 4=has_init, 8=has_fdisp, 16=has_fvel,
    //       32=has_pdrift, 64=has_energy, 128=transposed_ag
    float dt, a0, a1, hht;
    float c0, c1, gam_n, bet_n;
    float nw_tol, pad2, pad3, pad4;
} MechSeisP;

typedef struct MechBuckP {
    uint32_t b_start, b_end, N, Nm;
    uint32_t mode, mask, pad0, pad1;
    // mask: 1=has_modes, 2=has_resid
} MechBuckP;

typedef struct MechTopP {
    uint32_t nx, ny, nz, dim;
    uint32_t nnx, nny, nnz, ne;
    uint32_t nn, nd, cg_max, mask;
    // mask: 1=fixed_cg, 2=no_upd, 4=has_rho_init, 8=has_sens, 16=has_comp_hist
    uint32_t iter_idx, n_tgs, rad, pad0;
    float e0, emin, de, penal;
    float volfrac, rho_min, r_min, move;
    float cg_tol, pad1, pad2, pad3;
} MechTopP;

typedef struct MechRespP {
    uint32_t b_start, b_end, Nt, Np;
    uint32_t Nm, mask, pad0, pad1;
    // mask: 1=shared_modes, 2=has_damp, 4=has_midx, 8=has_mweights,
    //       16=has_sv, 32=has_sd, 64=has_cqc_rho, 128=has_mcomb
    float dt, def_damp, pad2, pad3;
} MechRespP;

// ---------------------------------------------------------------------------
// MSL Part 1: Common df2, Summary, Pillar 1 (frame3d) & Pillar 2 (plate)
// ---------------------------------------------------------------------------

static const char *const k_mech_msl_part1 =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "constant uint ST_NONFIN = 1u;\n"
    "constant uint ST_RANGE  = 2u;\n"
    "\n"
    "struct MechStat {\n"
    "    atomic_uint status_flags;\n"
    "    atomic_uint max_iters;\n"
    "    atomic_uint aux_count;\n"
    "    uint pad0;\n"
    "    atomic_uint total_bits;\n"
    "    float aux_val;\n"
    "    float ssq_sc;\n"
    "    float ssq_ss;\n"
    "    float peak_val;\n"
    "    atomic_uint aux_bits;\n"
    "    uint pad1;\n"
    "    uint pad2;\n"
    "};\n"
    "\n"
    "struct MechCgState {\n"
    "    float rz_hi, rz_lo, pap_hi, pap_lo;\n"
    "    float alpha, beta, rhs2_hi, rhs2_lo;\n"
    "    float rr_hi, rr_lo, tol2, last_rel;\n"
    "    uint converged, iters_used, oc_stage, pad0;\n"
    "    float oc_lo, oc_hi, oc_max_a, last_comp;\n"
    "};\n"
    "\n"
    "struct MechFrameP {\n"
    "    uint b_start, b_end, N, M;\n"
    "    uint D, mask, pad0, pad1;\n"
    "};\n"
    "\n"
    "struct MechPlateP {\n"
    "    uint nx, ny, cnx, cny;\n"
    "    uint bc[4];\n"
    "    uint max_iters, mask, n_tgs, pad0;\n"
    "    float hx, hy, D, nu;\n"
    "    float S, tol, omega, pad1;\n"
    "    float ke[144];\n"
    "    float w_int[81];\n"
    "    float minv[81];\n"
    "};\n"
    "\n"
    "struct MechSeisP {\n"
    "    uint b_start, b_end, Ns, Nt;\n"
    "    uint max_nw, mask, pad0, pad1;\n"
    "    float dt, a0, a1, hht;\n"
    "    float c0, c1, gam_n, bet_n;\n"
    "    float nw_tol, pad2, pad3, pad4;\n"
    "};\n"
    "\n"
    "struct MechBuckP {\n"
    "    uint b_start, b_end, N, Nm;\n"
    "    uint mode, mask, pad0, pad1;\n"
    "};\n"
    "\n"
    "struct MechTopP {\n"
    "    uint nx, ny, nz, dim;\n"
    "    uint nnx, nny, nnz, ne;\n"
    "    uint nn, nd, cg_max, mask;\n"
    "    uint iter_idx, n_tgs, rad, pad0;\n"
    "    float e0, emin, de, penal;\n"
    "    float volfrac, rho_min, r_min, move;\n"
    "    float cg_tol, pad1, pad2, pad3;\n"
    "};\n"
    "\n"
    "struct MechRespP {\n"
    "    uint b_start, b_end, Nt, Np;\n"
    "    uint Nm, mask, pad0, pad1;\n"
    "    float dt, def_damp, pad2, pad3;\n"
    "};\n"
    "\n"
    "inline bool valid_pos(float x) {\n"
    "    return isfinite(x) && x > 0.0f && isfinite(1.0f / x);\n"
    "}\n"
    "inline void st_set(device MechStat *st, uint bits) {\n"
    "    atomic_fetch_or_explicit(&st->status_flags, bits, memory_order_relaxed);\n"
    "}\n"
    "inline void st_max_it(device MechStat *st, uint it) {\n"
    "    atomic_fetch_max_explicit(&st->max_iters, it, memory_order_relaxed);\n"
    "}\n"
    "inline void st_add_total_f(device MechStat *st, float v) {\n"
    "    if (!isfinite(v)) return;\n"
    "    uint cur = atomic_load_explicit(&st->total_bits, memory_order_relaxed);\n"
    "    while (true) {\n"
    "        uint nxt = as_type<uint>(as_type<float>(cur) + v);\n"
    "        if (atomic_compare_exchange_weak_explicit(&st->total_bits, &cur, nxt,\n"
    "                                                  memory_order_relaxed,\n"
    "                                                  memory_order_relaxed)) break;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Double-float (df2) exact Knuth/Dekker arithmetic\n"
    "struct df2 { float hi; float lo; };\n"
    "inline df2 df_make(float x) { return {x, 0.0f}; }\n"
    "inline df2 df_neg(df2 a) { return {-a.hi, -a.lo}; }\n"
    "inline df2 df_abs(df2 a) { return (a.hi < 0.0f || (a.hi == 0.0f && a.lo < 0.0f)) ? df_neg(a) : a; }\n"
    "inline df2 df_qts(float a, float b) { float s = a + b; return {s, b - (s - a)}; }\n"
    "inline df2 df_ts(float a, float b) {\n"
    "    float s = a + b; float v = s - a;\n"
    "    return {s, (a - (s - v)) + (b - v)};\n"
    "}\n"
    "inline df2 df_tp(float a, float b) { float p = a * b; return {p, fma(a, b, -p)}; }\n"
    "inline df2 df_add(df2 a, df2 b) {\n"
    "    df2 s = df_ts(a.hi, b.hi); df2 t = df_ts(a.lo, b.lo);\n"
    "    s.lo += t.hi; s = df_qts(s.hi, s.lo); s.lo += t.lo;\n"
    "    return df_qts(s.hi, s.lo);\n"
    "}\n"
    "inline df2 df_sub(df2 a, df2 b) { return df_add(a, df_neg(b)); }\n"
    "inline df2 df_mul(df2 a, df2 b) {\n"
    "    df2 p = df_tp(a.hi, b.hi);\n"
    "    p.lo += fma(a.hi, b.lo, a.lo * b.hi);\n"
    "    return df_qts(p.hi, p.lo);\n"
    "}\n"
    "inline df2 df_div(df2 a, df2 b) {\n"
    "    float q1 = a.hi / b.hi;\n"
    "    df2 r = df_sub(a, df_mul(b, df_make(q1)));\n"
    "    float q2 = r.hi / b.hi;\n"
    "    r = df_sub(r, df_mul(b, df_make(q2)));\n"
    "    float q3 = r.hi / b.hi;\n"
    "    return df_add(df_qts(q1, q2), df_make(q3));\n"
    "}\n"
    "inline df2 df_sqrt(df2 a) {\n"
    "    if (a.hi <= 0.0f) return {0.0f, 0.0f};\n"
    "    float x = sqrt(a.hi);\n"
    "    df2 diff = df_sub(a, df_tp(x, x));\n"
    "    return df_qts(x, diff.hi / (2.0f * x));\n"
    "}\n"
    "inline df2 df_hypot(df2 a, df2 b) {\n"
    "    df2 aa = df_abs(a), bb = df_abs(b);\n"
    "    df2 mx = (aa.hi > bb.hi || (aa.hi == bb.hi && aa.lo > bb.lo)) ? aa : bb;\n"
    "    if (mx.hi == 0.0f) return {0.0f, 0.0f};\n"
    "    df2 ra = df_div(aa, mx), rb = df_div(bb, mx);\n"
    "    return df_mul(mx, df_sqrt(df_add(df_mul(ra, ra), df_mul(rb, rb))));\n"
    "}\n"
    "inline df2 df_simd_sum(df2 v) {\n"
    "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
    "        df2 o = {simd_shuffle_xor(v.hi, off), simd_shuffle_xor(v.lo, off)};\n"
    "        v = df_add(v, o);\n"
    "    }\n"
    "    return v;\n"
    "}\n"
    "\n"
    "kernel void k_zero_u32(device uint *buf [[buffer(0)]],\n"
    "                       constant uint &cnt [[buffer(1)]],\n"
    "                       uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < cnt) buf[gid] = 0u;\n"
    "}\n"
    "\n"
    "kernel void k_summary_f32(device const float *arr [[buffer(0)]],\n"
    "                          device MechStat *st [[buffer(1)]],\n"
    "                          device uint *summary [[buffer(2)]],\n"
    "                          constant uint4 &cfg [[buffer(3)]],\n"
    "                          uint tid [[thread_position_in_threadgroup]]) {\n"
    "    uint n = cfg.x, stride = cfg.y, item_cnt = cfg.z, flags = cfg.w;\n"
    "    df2 sum = {0.0f, 0.0f};\n"
    "    float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
    "    uint bad = 0u;\n"
    "    for (uint i = tid; i < n; i += 256u) {\n"
    "        float v = arr[i * stride];\n"
    "        if (!isfinite(v)) { bad = 1u; continue; }\n"
    "        sum = df_add(sum, df_make(v));\n"
    "        float av = fabs(v);\n"
    "        if (av > pk) pk = av;\n"
    "        if (av > 0.0f) {\n"
    "            if (sc == 0.0f) { sc = av; ss = 1.0f; }\n"
    "            else if (av > sc) { float r = sc / av; ss = ss * r * r + 1.0f; sc = av; }\n"
    "            else { float r = av / sc; ss += r * r; }\n"
    "        }\n"
    "    }\n"
    "    threadgroup float s_hi[256], s_lo[256], s_sc[256], s_ss[256], s_pk[256];\n"
    "    threadgroup uint s_bad[256];\n"
    "    s_hi[tid] = sum.hi; s_lo[tid] = sum.lo;\n"
    "    s_sc[tid] = sc; s_ss[tid] = ss; s_pk[tid] = pk; s_bad[tid] = bad;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
    "        if (tid < off) {\n"
    "            df2 c = df_add({s_hi[tid], s_lo[tid]}, {s_hi[tid + off], s_lo[tid + off]});\n"
    "            s_hi[tid] = c.hi; s_lo[tid] = c.lo;\n"
    "            float sc0 = s_sc[tid], ss0 = s_ss[tid];\n"
    "            float sc1 = s_sc[tid + off], ss1 = s_ss[tid + off];\n"
    "            if (sc1 > 0.0f) {\n"
    "                if (sc0 == 0.0f) { sc0 = sc1; ss0 = ss1; }\n"
    "                else if (sc0 >= sc1) { float r = sc1 / sc0; ss0 += ss1 * r * r; }\n"
    "                else { float r = sc0 / sc1; ss0 = ss0 * r * r + ss1; sc0 = sc1; }\n"
    "            }\n"
    "            s_sc[tid] = sc0; s_ss[tid] = ss0;\n"
    "            if (s_pk[tid + off] > s_pk[tid]) s_pk[tid] = s_pk[tid + off];\n"
    "            s_bad[tid] |= s_bad[tid + off];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        if (s_bad[0] != 0u && sf == 0u) {\n"
    "            sf |= ST_RANGE;\n"
    "            atomic_store_explicit(&st->status_flags, sf, memory_order_relaxed);\n"
    "        }\n"
    "        float tot_v = (flags & 2u) != 0u ? (s_hi[0] + s_lo[0])\n"
    "            : as_type<float>(atomic_load_explicit(&st->total_bits, memory_order_relaxed));\n"
    "        float rms_v = (n > 0u && s_sc[0] > 0.0f) ? s_sc[0] * sqrt(s_ss[0] / float(n)) : 0.0f;\n"
    "        atomic_store_explicit(&st->total_bits, as_type<uint>(tot_v), memory_order_relaxed);\n"
    "        st->ssq_sc = s_sc[0]; st->ssq_ss = s_ss[0]; st->peak_val = s_pk[0];\n"
    "        if ((flags & 4u) != 0u) {\n"
    "            st->aux_val = as_type<float>(atomic_load_explicit(&st->aux_bits, memory_order_relaxed));\n"
    "        } else if ((flags & 8u) != 0u) {\n"
    "            st->aux_val = (n > 0u) ? ((s_hi[0] + s_lo[0]) / float(n)) : 0.0f;\n"
    "        }\n"
    "        if ((flags & 1u) != 0u) {\n"
    "            float code = (sf & ST_NONFIN) != 0u ? 1.0f : ((sf & ST_RANGE) != 0u ? 2.0f : 0.0f);\n"
    "            summary[0] = as_type<uint>(tot_v);\n"
    "            summary[1] = as_type<uint>(rms_v);\n"
    "            summary[2] = as_type<uint>(s_pk[0]);\n"
    "            summary[3] = as_type<uint>(code);\n"
    "            summary[4] = item_cnt;\n"
    "            summary[5] = sf;\n"
    "            summary[6] = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
    "            summary[7] = atomic_load_explicit(&st->aux_count, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Pillar 1: Batched 3D Timoshenko Space-Frame Solver\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void k_frame3d_val(device const float *xyz [[buffer(0)]],\n"
    "                          device const uint *enodes [[buffer(1)]],\n"
    "                          device const float *eprops [[buffer(2)]],\n"
    "                          device const uint *bcm [[buffer(3)]],\n"
    "                          device const float *loads [[buffer(4)]],\n"
    "                          device MechStat *st [[buffer(5)]],\n"
    "                          constant MechFrameP &p [[buffer(6)]],\n"
    "                          uint gid [[thread_position_in_grid]],\n"
    "                          uint gsz [[threads_per_grid]]) {\n"
    "    uint flags = 0u;\n"
    "    uint span = p.b_end - p.b_start, N = p.N, M = p.M, D = p.D;\n"
    "    bool sh = (p.mask & 1u) != 0u;\n"
    "    uint tB = sh ? 1u : span;\n"
    "    uint tb0 = sh ? 0u : p.b_start;\n"
    "    uint xyz_n = tB * N * 3u;\n"
    "    for (uint i = gid; i < xyz_n; i += gsz) {\n"
    "        if (!isfinite(xyz[tb0 * N * 3u + i])) flags |= ST_NONFIN;\n"
    "    }\n"
    "    uint ep_n = tB * M * 12u;\n"
    "    for (uint i = gid; i < ep_n; i += gsz) {\n"
    "        float v = eprops[tb0 * M * 12u + i];\n"
    "        if (!isfinite(v)) flags |= ST_NONFIN;\n"
    "        else {\n"
    "            uint f = i % 12u;\n"
    "            if (f < 6u) { if (!valid_pos(v)) flags |= ST_RANGE; }\n"
    "            else if (f != 10u) { if (v < 0.0f) flags |= ST_RANGE; }\n"
    "        }\n"
    "    }\n"
    "    uint ld_n = span * D;\n"
    "    for (uint i = gid; i < ld_n; i += gsz) {\n"
    "        if (!isfinite(loads[p.b_start * D + i])) flags |= ST_NONFIN;\n"
    "    }\n"
    "    uint bc_n = tB * D;\n"
    "    for (uint i = gid; i < bc_n; i += gsz) {\n"
    "        if (bcm[tb0 * D + i] > 1u) flags |= ST_RANGE;\n"
    "    }\n"
    "    uint en_n = tB * M;\n"
    "    for (uint i = gid; i < en_n; i += gsz) {\n"
    "        uint n0 = enodes[(tb0 * M + i) * 2u];\n"
    "        uint n1 = enodes[(tb0 * M + i) * 2u + 1u];\n"
    "        if (n0 >= N || n1 >= N || n0 == n1) flags |= ST_RANGE;\n"
    "    }\n"
    "    if (flags != 0u) st_set(st, flags);\n"
    "}\n"
    "\n"
    "struct ElemGeoG {\n"
    "    float R[9];\n"
    "    float L, ka, kt, cz, cy, py, pz;\n"
    "    uint n0, n1;\n"
    "};\n"
    "\n"
    "inline bool build_elem_geo(device const float *xyz, uint n0, uint n1,\n"
    "                           device const float *pr, thread ElemGeoG &g) {\n"
    "    float dx = xyz[n1 * 3u] - xyz[n0 * 3u];\n"
    "    float dy = xyz[n1 * 3u + 1u] - xyz[n0 * 3u + 1u];\n"
    "    float dz = xyz[n1 * 3u + 2u] - xyz[n0 * 3u + 2u];\n"
    "    float mx = fmax(fabs(dx), fmax(fabs(dy), fabs(dz)));\n"
    "    if (!(mx > 0.0f) || !isfinite(mx)) return false;\n"
    "    float sx = dx / mx, sy = dy / mx, sz = dz / mx;\n"
    "    float L = mx * sqrt(sx * sx + sy * sy + sz * sz);\n"
    "    if (!valid_pos(L)) return false;\n"
    "    float ex0 = dx / L, ex1 = dy / L, ex2 = dz / L;\n"
    "    float r0 = 0.0f, r1 = 0.0f, r2 = 1.0f;\n"
    "    if (fabs(ex2) >= 0.99f) { r1 = 1.0f; r2 = 0.0f; }\n"
    "    float ey0 = r1 * ex2 - r2 * ex1;\n"
    "    float ey1 = r2 * ex0 - r0 * ex2;\n"
    "    float ey2 = r0 * ex1 - r1 * ex0;\n"
    "    float eyn = sqrt(ey0 * ey0 + ey1 * ey1 + ey2 * ey2);\n"
    "    if (!(eyn > 0.0f) || !isfinite(eyn)) return false;\n"
    "    ey0 /= eyn; ey1 /= eyn; ey2 /= eyn;\n"
    "    float ez0 = ex1 * ey2 - ex2 * ey1;\n"
    "    float ez1 = ex2 * ey0 - ex0 * ey2;\n"
    "    float ez2 = ex0 * ey1 - ex1 * ey0;\n"
    "    float cr = cos(pr[10]), sr = sin(pr[10]);\n"
    "    g.R[0] = ex0; g.R[1] = ex1; g.R[2] = ex2;\n"
    "    g.R[3] = cr * ey0 + sr * ez0; g.R[4] = cr * ey1 + sr * ez1; g.R[5] = cr * ey2 + sr * ez2;\n"
    "    g.R[6] = -sr * ey0 + cr * ez0; g.R[7] = -sr * ey1 + cr * ez1; g.R[8] = -sr * ey2 + cr * ez2;\n"
    "    float E = pr[0], G = pr[1], A = pr[2], Iy = pr[3], Iz = pr[4], J = pr[5];\n"
    "    float ky = pr[6], kz = pr[7];\n"
    "    float L2 = L * L, L3 = L2 * L;\n"
    "    if (!valid_pos(L2)) return false;\n"
    "    float py = 0.0f, pz = 0.0f;\n"
    "    if (ky > 0.0f) {\n"
    "        py = ((12.0f * (E / G)) / ky) * ((Iz / A) / L2);\n"
    "        if (!isfinite(py) || py < 0.0f) return false;\n"
    "    }\n"
    "    if (kz > 0.0f) {\n"
    "        pz = ((12.0f * (E / G)) / kz) * ((Iy / A) / L2);\n"
    "        if (!isfinite(pz) || pz < 0.0f) return false;\n"
    "    }\n"
    "    float ka = (E * A) / L, kt = (G * J) / L;\n"
    "    float cz = (E * Iz) / ((1.0f + py) * L3);\n"
    "    float cy = (E * Iy) / ((1.0f + pz) * L3);\n"
    "    if (!valid_pos(ka) || !valid_pos(kt) || !valid_pos(cz) || !valid_pos(cy) ||\n"
    "        !isfinite(12.0f * cz) || !isfinite(12.0f * cy) ||\n"
    "        !isfinite((4.0f + py) * L2 * cz) || !isfinite((4.0f + pz) * L2 * cy)) return false;\n"
    "    g.L = L; g.ka = ka; g.kt = kt; g.cz = cz; g.cy = cy; g.py = py; g.pz = pz;\n"
    "    g.n0 = n0; g.n1 = n1;\n"
    "    return true;\n"
    "}\n"
    "\n"
    "// Computes local stiffness row r_loc (0..11) dotted with column c_loc (0..11).\n"
    "inline float kloc_entry(const thread ElemGeoG &g, uint r, uint c) {\n"
    "    if (r == 0u || r == 6u) {\n"
    "        if (c == r) return g.ka; if (c == (r == 0u ? 6u : 0u)) return -g.ka; return 0.0f;\n"
    "    }\n"
    "    if (r == 3u || r == 9u) {\n"
    "        if (c == r) return g.kt; if (c == (r == 3u ? 9u : 3u)) return -g.kt; return 0.0f;\n"
    "    }\n"
    "    float L = g.L, L2 = L * L;\n"
    "    if (r == 1u || r == 7u || r == 5u || r == 11u) {\n"
    "        float z12 = 12.0f * g.cz, z6 = 6.0f * L * g.cz;\n"
    "        float z4 = (4.0f + g.py) * L2 * g.cz, z2 = (2.0f - g.py) * L2 * g.cz;\n"
    "        if (r == 1u) return c == 1u ? z12 : (c == 7u ? -z12 : ((c == 5u || c == 11u) ? z6 : 0.0f));\n"
    "        if (r == 7u) return c == 7u ? z12 : (c == 1u ? -z12 : ((c == 5u || c == 11u) ? -z6 : 0.0f));\n"
    "        if (r == 5u) return c == 5u ? z4 : (c == 11u ? z2 : (c == 1u ? z6 : (c == 7u ? -z6 : 0.0f)));\n"
    "        return c == 11u ? z4 : (c == 5u ? z2 : (c == 1u ? z6 : (c == 7u ? -z6 : 0.0f)));\n"
    "    }\n"
    "    float y12 = 12.0f * g.cy, y6 = 6.0f * L * g.cy;\n"
    "    float y4 = (4.0f + g.pz) * L2 * g.cy, y2 = (2.0f - g.pz) * L2 * g.cy;\n"
    "    if (r == 2u) return c == 2u ? y12 : (c == 8u ? -y12 : ((c == 4u || c == 10u) ? -y6 : 0.0f));\n"
    "    if (r == 8u) return c == 8u ? y12 : (c == 2u ? -y12 : ((c == 4u || c == 10u) ? y6 : 0.0f));\n"
    "    if (r == 4u) return c == 4u ? y4 : (c == 10u ? y2 : (c == 2u ? -y6 : (c == 8u ? y6 : 0.0f)));\n"
    "    return c == 10u ? y4 : (c == 4u ? y2 : (c == 2u ? -y6 : (c == 8u ? y6 : 0.0f)));\n"
    "}\n"
    "\n"
    "// Computes global element stiffness row for local end `end_i` (0 or 1), global\n"
    "// dof `dof_i` (0..5), writing 12 entries for (n0: 0..5, n1: 6..11).\n"
    "inline void elem_glob_row(const thread ElemGeoG &g, uint end_i, uint dof_i,\n"
    "                          thread float out12[12]) {\n"
    "    uint sub_i = dof_i >= 3u ? 1u : 0u;\n"
    "    uint c_i = dof_i - sub_i * 3u;\n"
    "    uint lbase = end_i * 6u + sub_i * 3u;\n"
    "    float r0 = g.R[0u * 3u + c_i], r1 = g.R[1u * 3u + c_i], r2 = g.R[2u * 3u + c_i];\n"
    "    // tmp_l[k] = sum_{a=0..2} R[a, c_i] * Kloc[lbase + a, k]\n"
    "    float tl[12];\n"
    "    for (uint k = 0u; k < 12u; k++) {\n"
    "        tl[k] = r0 * kloc_entry(g, lbase, k) +\n"
    "                r1 * kloc_entry(g, lbase + 1u, k) +\n"
    "                r2 * kloc_entry(g, lbase + 2u, k);\n"
    "    }\n"
    "    // out12 = tl * T (right-multiply each 3-block by R)\n"
    "    for (uint blk = 0u; blk < 4u; blk++) {\n"
    "        uint o = blk * 3u;\n"
    "        float a0 = tl[o], a1 = tl[o + 1u], a2 = tl[o + 2u];\n"
    "        out12[o + 0u] = a0 * g.R[0] + a1 * g.R[3] + a2 * g.R[6];\n"
    "        out12[o + 1u] = a0 * g.R[1] + a1 * g.R[4] + a2 * g.R[7];\n"
    "        out12[o + 2u] = a0 * g.R[2] + a1 * g.R[5] + a2 * g.R[8];\n"
    "    }\n"
    "}\n"
    "\n"
    "// Fast TG-SRAM Frame3D solver (N <= 16 -> D <= 96, full lower triangle fits in 18.6 KiB SRAM;\n"
    "// or 17 <= N <= 64 when D * (bw + 1) <= 6400 -> 25.6 KiB SRAM; else falls back to device scratch).\n"
    "kernel void k_frame3d_solve(device const float *xyz_all [[buffer(0)]],\n"
    "                            device const uint *en_all [[buffer(1)]],\n"
    "                            device const float *ep_all [[buffer(2)]],\n"
    "                            device const uint *bc_all [[buffer(3)]],\n"
    "                            device const float *ld_all [[buffer(4)]],\n"
    "                            device float *disp_all [[buffer(5)]],\n"
    "                            device float *ef_all [[buffer(6)]],\n"
    "                            device float *es_all [[buffer(7)]],\n"
    "                            device float *reac_all [[buffer(8)]],\n"
    "                            device float *k_dev_all [[buffer(9)]],\n"
    "                            device MechStat *st [[buffer(10)]],\n"
    "                            constant MechFrameP &p [[buffer(11)]],\n"
    "                            threadgroup float *sm [[threadgroup(0)]],\n"
    "                            uint tg_id [[threadgroup_position_in_grid]],\n"
    "                            uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    uint b = p.b_start + tg_id;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint N = p.N, M = p.M, D = p.D;\n"
    "    bool sh = (p.mask & 1u) != 0u;\n"
    "    uint tb = sh ? 0u : b;\n"
    "    device const float *xyz = xyz_all + tb * N * 3u;\n"
    "    device const uint *en = en_all + tb * M * 2u;\n"
    "    device const float *ep = ep_all + tb * M * 12u;\n"
    "    device const uint *bc = bc_all + tb * D;\n"
    "    device const float *ld = ld_all + b * D;\n"
    "\n"
    "    threadgroup uint s_bw[1];\n"
    "    threadgroup atomic_uint tg_bad;\n"
    "    threadgroup float s_rhs[384], s_scl[384], s_u[384];\n"
    "    if (tid == 0u) {\n"
    "        s_bw[0] = 0u;\n"
    "        atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Compute max node bandwidth & validate element geometry in parallel\n"
    "    uint l_bw = 0u;\n"
    "    for (uint e = tid; e < M; e += 128u) {\n"
    "        uint n0 = en[e * 2u], n1 = en[e * 2u + 1u];\n"
    "        uint dn = n0 > n1 ? (n0 - n1) : (n1 - n0);\n"
    "        if (dn > l_bw) l_bw = dn;\n"
    "        ElemGeoG g;\n"
    "        if (!build_elem_geo(xyz, n0, n1, ep + e * 12u, g)) {\n"
    "            atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "    l_bw = simd_max(l_bw);\n"
    "    threadgroup uint sg_bw[4];\n"
    "    if ((tid & 31u) == 0u) sg_bw[tid >> 5] = l_bw;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint mb = max(max(sg_bw[0], sg_bw[1]), max(sg_bw[2], sg_bw[3]));\n"
    "        uint bw_d = 6u * (mb + 1u) - 1u;\n"
    "        s_bw[0] = bw_d < D ? bw_d : (D - 1u);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "        if (tid == 0u) st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "\n"
    "    uint bw = s_bw[0];\n"
    "    uint stride = bw + 1u;\n"
    "    bool in_sm = (D * stride <= 6400u);\n"
    "    device float *k_dev = k_dev_all + (in_sm ? 0u : (tg_id * D * D));\n"
    "\n"
    "    // Zero banded lower triangle\n"
    "    uint k_tot = D * stride;\n"
    "    if (in_sm) {\n"
    "        for (uint i = tid; i < k_tot; i += 128u) sm[i] = 0.0f;\n"
    "    } else {\n"
    "        for (uint i = tid; i < k_tot; i += 128u) k_dev[i] = 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Atomic-free row-parallel element stiffness assembly!\n"
    "    for (uint d = tid; d < D; d += 128u) {\n"
    "        uint node = d / 6u, dof = d - node * 6u;\n"
    "        bool fixed = (bc[d] != 0u);\n"
    "        s_rhs[d] = fixed ? 0.0f : ld[d];\n"
    "        if (fixed) {\n"
    "            if (in_sm) sm[d * stride] = 1.0f;\n"
    "            else k_dev[d * stride] = 1.0f;\n"
    "            continue;\n"
    "        }\n"
    "        for (uint e = 0u; e < M; e++) {\n"
    "            uint n0 = en[e * 2u], n1 = en[e * 2u + 1u];\n"
    "            if (n0 != node && n1 != node) continue;\n"
    "            ElemGeoG g;\n"
    "            build_elem_geo(xyz, n0, n1, ep + e * 12u, g);\n"
    "            float row12[12];\n"
    "            elem_glob_row(g, (n0 == node) ? 0u : 1u, dof, row12);\n"
    "            for (uint k = 0u; k < 6u; k++) {\n"
    "                uint gj0 = n0 * 6u + k;\n"
    "                if (gj0 <= d && bc[gj0] == 0u) {\n"
    "                    if (in_sm) sm[d * stride + (d - gj0)] += row12[k];\n"
    "                    else k_dev[d * stride + (d - gj0)] += row12[k];\n"
    "                }\n"
    "                uint gj1 = n1 * 6u + k;\n"
    "                if (gj1 <= d && bc[gj1] == 0u) {\n"
    "                    if (in_sm) sm[d * stride + (d - gj1)] += row12[6u + k];\n"
    "                    else k_dev[d * stride + (d - gj1)] += row12[6u + k];\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Diagonal equilibration S K S\n"
    "    for (uint d = tid; d < D; d += 128u) {\n"
    "        float di = in_sm ? sm[d * stride] : k_dev[d * stride];\n"
    "        if (!(di > 0.0f) || !isfinite(di)) {\n"
    "            atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "            s_scl[d] = 1.0f;\n"
    "        } else {\n"
    "            s_scl[d] = 1.0f / sqrt(di);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "        if (tid == 0u) st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "    for (uint d = tid; d < D; d += 128u) {\n"
    "        float sd = s_scl[d];\n"
    "        uint j_lo = d > bw ? (d - bw) : 0u;\n"
    "        if (in_sm) {\n"
    "            for (uint j = j_lo; j <= d; j++) sm[d * stride + (d - j)] *= sd * s_scl[j];\n"
    "        } else {\n"
    "            for (uint j = j_lo; j <= d; j++) k_dev[d * stride + (d - j)] *= sd * s_scl[j];\n"
    "        }\n"
    "        s_rhs[d] *= sd;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Parallel Banded Cholesky L L^T = S K S\n"
    "    threadgroup float s_lkk[1];\n"
    "    for (uint k = 0u; k < D; k++) {\n"
    "        if (tid == 0u) {\n"
    "            float dv = in_sm ? sm[k * stride] : k_dev[k * stride];\n"
    "            if (!(dv > 1e-12f) || !isfinite(dv)) {\n"
    "                atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "                s_lkk[0] = 1.0f;\n"
    "            } else {\n"
    "                float lkk = sqrt(dv);\n"
    "                if (in_sm) sm[k * stride] = lkk; else k_dev[k * stride] = lkk;\n"
    "                s_lkk[0] = lkk;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "            if (tid == 0u) st_set(st, ST_RANGE);\n"
    "            return;\n"
    "        }\n"
    "        float lkk = s_lkk[0];\n"
    "        uint m_rem = (k + bw < D) ? bw : (D - 1u - k);\n"
    "        for (uint off = tid + 1u; off <= m_rem; off += 128u) {\n"
    "            uint i = k + off;\n"
    "            if (in_sm) sm[i * stride + off] /= lkk;\n"
    "            else k_dev[i * stride + off] /= lkk;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        uint pairs = (m_rem * (m_rem + 1u)) >> 1;\n"
    "        for (uint idx = tid; idx < pairs; idx += 128u) {\n"
    "            // Map linear triangle index idx -> (a, c) with 0 <= c <= a < m_rem\n"
    "            float af = floor(0.5f * (sqrt(8.0f * float(idx) + 1.0f) - 1.0f));\n"
    "            uint a = uint(af);\n"
    "            while (((a + 1u) * (a + 2u)) >> 1 <= idx) a++;\n"
    "            while ((a * (a + 1u)) >> 1 > idx) a--;\n"
    "            uint c = idx - ((a * (a + 1u)) >> 1);\n"
    "            uint i = k + 1u + a, j = k + 1u + c;\n"
    "            if (in_sm) {\n"
    "                sm[i * stride + (i - j)] -= sm[i * stride + (i - k)] * sm[j * stride + (j - k)];\n"
    "            } else {\n"
    "                k_dev[i * stride + (i - j)] -= k_dev[i * stride + (i - k)] * k_dev[j * stride + (j - k)];\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    // Forward/back solve + 1 step of element-level df2 iterative refinement!\n"
    "    for (uint d = tid; d < D; d += 128u) s_u[d] = 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    for (uint ref_pass = 0u; ref_pass < 2u; ref_pass++) {\n"
    "        // Forward solve L y = s_rhs (in-place in s_rhs)\n"
    "        for (uint k = 0u; k < D; k++) {\n"
    "            if (tid == 0u) {\n"
    "                float lkk = in_sm ? sm[k * stride] : k_dev[k * stride];\n"
    "                s_rhs[k] /= lkk;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float yk = s_rhs[k];\n"
    "            uint m_rem = (k + bw < D) ? bw : (D - 1u - k);\n"
    "            for (uint off = tid + 1u; off <= m_rem; off += 128u) {\n"
    "                float lik = in_sm ? sm[(k + off) * stride + off] : k_dev[(k + off) * stride + off];\n"
    "                s_rhs[k + off] -= lik * yk;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        // Back solve L^T z = y (in-place in s_rhs)\n"
    "        for (uint ki = D; ki-- > 0u;) {\n"
    "            uint m_rem = (ki + bw < D) ? bw : (D - 1u - ki);\n"
    "            float psum = 0.0f;\n"
    "            for (uint off = tid + 1u; off <= m_rem; off += 128u) {\n"
    "                float ljk = in_sm ? sm[(ki + off) * stride + off] : k_dev[(ki + off) * stride + off];\n"
    "                psum += ljk * s_rhs[ki + off];\n"
    "            }\n"
    "            psum = simd_sum(psum);\n"
    "            threadgroup float sg_s[4];\n"
    "            if ((tid & 31u) == 0u) sg_s[tid >> 5] = psum;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid == 0u) {\n"
    "                float tot = sg_s[0] + sg_s[1] + sg_s[2] + sg_s[3];\n"
    "                float lkk = in_sm ? sm[ki * stride] : k_dev[ki * stride];\n"
    "                s_rhs[ki] = (s_rhs[ki] - tot) / lkk;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        // Accumulate s_u += S * s_rhs\n"
    "        for (uint d = tid; d < D; d += 128u) {\n"
    "            if (bc[d] == 0u) s_u[d] += s_rhs[d] * s_scl[d];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (ref_pass == 0u) {\n"
    "            // Compute exact df2 residual r = f - K * s_u per DOF\n"
    "            for (uint d = tid; d < D; d += 128u) {\n"
    "                if (bc[d] != 0u) { s_rhs[d] = 0.0f; continue; }\n"
    "                uint node = d / 6u, dof = d - node * 6u;\n"
    "                df2 ku = {0.0f, 0.0f};\n"
    "                for (uint e = 0u; e < M; e++) {\n"
    "                    uint n0 = en[e * 2u], n1 = en[e * 2u + 1u];\n"
    "                    if (n0 != node && n1 != node) continue;\n"
    "                    ElemGeoG g;\n"
    "                    build_elem_geo(xyz, n0, n1, ep + e * 12u, g);\n"
    "                    float row12[12];\n"
    "                    elem_glob_row(g, (n0 == node) ? 0u : 1u, dof, row12);\n"
    "                    for (uint k = 0u; k < 6u; k++) {\n"
    "                        ku = df_add(ku, df_tp(row12[k], s_u[n0 * 6u + k]));\n"
    "                        ku = df_add(ku, df_tp(row12[6u + k], s_u[n1 * 6u + k]));\n"
    "                    }\n"
    "                }\n"
    "                df2 res = df_sub(df_make(ld[d]), ku);\n"
    "                s_rhs[d] = (res.hi + res.lo) * s_scl[d];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Write displacements + optional reactions\n"
    "    bool has_reac = (p.mask & 8u) != 0u;\n"
    "    for (uint d = tid; d < D; d += 128u) {\n"
    "        float ud = s_u[d];\n"
    "        if (!isfinite(ud)) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "        disp_all[b * D + d] = ud;\n"
    "        if (has_reac) {\n"
    "            if (bc[d] == 0u) {\n"
    "                reac_all[b * D + d] = 0.0f;\n"
    "            } else {\n"
    "                uint node = d / 6u, dof = d - node * 6u;\n"
    "                df2 ku = {0.0f, 0.0f};\n"
    "                for (uint e = 0u; e < M; e++) {\n"
    "                    uint n0 = en[e * 2u], n1 = en[e * 2u + 1u];\n"
    "                    if (n0 != node && n1 != node) continue;\n"
    "                    ElemGeoG g;\n"
    "                    build_elem_geo(xyz, n0, n1, ep + e * 12u, g);\n"
    "                    float row12[12];\n"
    "                    elem_glob_row(g, (n0 == node) ? 0u : 1u, dof, row12);\n"
    "                    for (uint k = 0u; k < 6u; k++) {\n"
    "                        ku = df_add(ku, df_tp(row12[k], s_u[n0 * 6u + k]));\n"
    "                        ku = df_add(ku, df_tp(row12[6u + k], s_u[n1 * 6u + k]));\n"
    "                    }\n"
    "                }\n"
    "                df2 rv = df_sub(ku, df_make(ld[d]));\n"
    "                float rf = rv.hi + rv.lo;\n"
    "                if (!isfinite(rf)) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "                reac_all[b * D + d] = rf;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Optional element local end forces & combined von Mises stress\n"
    "    bool has_ef = (p.mask & 2u) != 0u, has_es = (p.mask & 4u) != 0u;\n"
    "    if (has_ef || has_es) {\n"
    "        for (uint e = tid; e < M; e += 128u) {\n"
    "            uint n0 = en[e * 2u], n1 = en[e * 2u + 1u];\n"
    "            device const float *pr = ep + e * 12u;\n"
    "            ElemGeoG g;\n"
    "            build_elem_geo(xyz, n0, n1, pr, g);\n"
    "            float ug[12], ul[12], fl[12];\n"
    "            for (uint k = 0u; k < 6u; k++) { ug[k] = s_u[n0 * 6u + k]; ug[6u + k] = s_u[n1 * 6u + k]; }\n"
    "            for (uint blk = 0u; blk < 4u; blk++) {\n"
    "                uint o = blk * 3u;\n"
    "                for (uint r = 0u; r < 3u; r++) {\n"
    "                    ul[o + r] = g.R[r * 3u] * ug[o] + g.R[r * 3u + 1u] * ug[o + 1u] + g.R[r * 3u + 2u] * ug[o + 2u];\n"
    "                }\n"
    "            }\n"
    "            for (uint r = 0u; r < 12u; r++) {\n"
    "                float s = 0.0f;\n"
    "                for (uint c = 0u; c < 12u; c++) s += kloc_entry(g, r, c) * ul[c];\n"
    "                fl[r] = s;\n"
    "                if (has_ef) {\n"
    "                    if (!isfinite(s)) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "                    ef_all[(b * M + e) * 12u + r] = s;\n"
    "                }\n"
    "            }\n"
    "            if (has_es) {\n"
    "                float n_m = fmax(fabs(fl[0]), fabs(fl[6]));\n"
    "                float vy_m = fmax(fabs(fl[1]), fabs(fl[7]));\n"
    "                float vz_m = fmax(fabs(fl[2]), fabs(fl[8]));\n"
    "                float tx_m = fmax(fabs(fl[3]), fabs(fl[9]));\n"
    "                float my_m = fmax(fabs(fl[4]), fabs(fl[10]));\n"
    "                float mz_m = fmax(fabs(fl[5]), fabs(fl[11]));\n"
    "                float s_ax = n_m / pr[2];\n"
    "                float s_b = (mz_m * pr[8]) / pr[4] + (my_m * pr[9]) / pr[3];\n"
    "                float tau = (vy_m + vz_m) / pr[2] + (tx_m * pr[11]) / pr[5];\n"
    "                float sn = s_ax + s_b, st3 = 1.7320508075688772f * tau;\n"
    "                float vm = length(float2(sn, st3));\n"
    "                if (!isfinite(vm)) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "                es_all[b * M + e] = vm;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u && atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "        st_set(st, ST_RANGE);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Branch-free global element stiffness row from cached SRAM geometry sg[16].\n"
    "inline void elem_glob_row_sg(const threadgroup float *sg, uint end_i, uint dof_i,\n"
    "                             thread float out12[12]) {\n"
    "    uint sub_i = dof_i >= 3u ? 1u : 0u;\n"
    "    uint c_i = dof_i - sub_i * 3u;\n"
    "    float R0 = sg[0], R1 = sg[1], R2 = sg[2];\n"
    "    float R3 = sg[3], R4 = sg[4], R5 = sg[5];\n"
    "    float R6 = sg[6], R7 = sg[7], R8 = sg[8];\n"
    "    float r0 = sg[c_i], r1 = sg[3u + c_i], r2 = sg[6u + c_i];\n"
    "    float L = sg[9], ka = sg[10], kt = sg[11], cz = sg[12], cy = sg[13];\n"
    "    float py = sg[14], pz = sg[15], L2 = L * L;\n"
    "    float z12 = 12.0f * cz, z6 = 6.0f * L * cz;\n"
    "    float y12 = 12.0f * cy, y6 = 6.0f * L * cy;\n"
    "    float s = (end_i == 0u) ? 1.0f : -1.0f;\n"
    "    float t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11;\n"
    "    if (sub_i == 0u) {\n"
    "        float a = s * r0 * ka, b = s * r1 * z12, c = s * r2 * y12;\n"
    "        float d = -s * r2 * y6, e = s * r1 * z6;\n"
    "        t0 = a;  t1 = b;  t2 = c;  t3 = 0.0f; t4 = d; t5 = e;\n"
    "        t6 = -a; t7 = -b; t8 = -c; t9 = 0.0f; t10 = d; t11 = e;\n"
    "    } else {\n"
    "        float z4 = (4.0f + py) * L2 * cz, z2 = (2.0f - py) * L2 * cz;\n"
    "        float y4 = (4.0f + pz) * L2 * cy, y2 = (2.0f - pz) * L2 * cy;\n"
    "        float a = s * r0 * kt, b = r2 * z6, c = -r1 * y6;\n"
    "        t0 = 0.0f; t1 = b;  t2 = c;  t3 = a;\n"
    "        t4 = r1 * (end_i == 0u ? y4 : y2);\n"
    "        t5 = r2 * (end_i == 0u ? z4 : z2);\n"
    "        t6 = 0.0f; t7 = -b; t8 = -c; t9 = -a;\n"
    "        t10 = r1 * (end_i == 0u ? y2 : y4);\n"
    "        t11 = r2 * (end_i == 0u ? z2 : z4);\n"
    "    }\n"
    "    out12[0] = fma(t0, R0, fma(t1, R3, t2 * R6));\n"
    "    out12[1] = fma(t0, R1, fma(t1, R4, t2 * R7));\n"
    "    out12[2] = fma(t0, R2, fma(t1, R5, t2 * R8));\n"
    "    out12[3] = fma(t3, R0, fma(t4, R3, t5 * R6));\n"
    "    out12[4] = fma(t3, R1, fma(t4, R4, t5 * R7));\n"
    "    out12[5] = fma(t3, R2, fma(t4, R5, t5 * R8));\n"
    "    out12[6] = fma(t6, R0, fma(t7, R3, t8 * R6));\n"
    "    out12[7] = fma(t6, R1, fma(t7, R4, t8 * R7));\n"
    "    out12[8] = fma(t6, R2, fma(t7, R5, t8 * R8));\n"
    "    out12[9] = fma(t9, R0, fma(t10, R3, t11 * R6));\n"
    "    out12[10] = fma(t9, R1, fma(t10, R4, t11 * R7));\n"
    "    out12[11] = fma(t9, R2, fma(t10, R5, t11 * R8));\n"
    "}\n"
    "\n"
    "// Ultra-fast 1-simdgroup (32T) Frame3D solver for N <= 32, M <= 64.\n"
    "// Caches element geometry + node incidence in SRAM, zero TG barriers,\n"
    "// row-parallel banded Cholesky with broadcast column buffer.\n"
    "kernel void k_frame3d_sg32(device const float *xyz_all [[buffer(0)]],\n"
    "                           device const uint *en_all [[buffer(1)]],\n"
    "                           device const float *ep_all [[buffer(2)]],\n"
    "                           device const uint *bc_all [[buffer(3)]],\n"
    "                           device const float *ld_all [[buffer(4)]],\n"
    "                           device float *disp_all [[buffer(5)]],\n"
    "                           device float *ef_all [[buffer(6)]],\n"
    "                           device float *es_all [[buffer(7)]],\n"
    "                           device float *reac_all [[buffer(8)]],\n"
    "                           device float *k_dev_all [[buffer(9)]],\n"
    "                           device MechStat *st [[buffer(10)]],\n"
    "                           constant MechFrameP &p [[buffer(11)]],\n"
    "                           threadgroup float *sm [[threadgroup(0)]],\n"
    "                           uint tg_id [[threadgroup_position_in_grid]],\n"
    "                           uint sid [[thread_index_in_simdgroup]]) {\n"
    "    uint skip = simd_broadcast(atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u ? 1u : 0u, 0);\n"
    "    if (skip != 0u) return;\n"
    "    uint b = p.b_start + tg_id;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint N = p.N, M = p.M, D = p.D;\n"
    "    bool sh = (p.mask & 1u) != 0u;\n"
    "    uint tb = sh ? 0u : b;\n"
    "    device const float *xyz = xyz_all + tb * N * 3u;\n"
    "    device const uint *en = en_all + tb * M * 2u;\n"
    "    device const float *ep = ep_all + tb * M * 12u;\n"
    "    device const uint *bc = bc_all + tb * D;\n"
    "    device const float *ld = ld_all + b * D;\n"
    "\n"
    "    // Static SRAM: 3040 bytes (s_geo[M*16] + banded K live in dynamic sm)\n"
    "    threadgroup float s_rhs[192], s_scl[192], s_u[192];\n"
    "    threadgroup uchar s_n0[64], s_n1[64], s_bc[192];\n"
    "    threadgroup uchar s_inc[32][12], s_inc_cnt[32];\n"
    "    threadgroup float *s_geo = sm;\n"
    "    threadgroup float *sm_k = sm + M * 16u;\n"
    "\n"
    "    uint l_bw = 0u, bad_geo = 0u;\n"
    "    for (uint e = sid; e < M; e += 32u) {\n"
    "        uint n0 = en[e * 2u], n1 = en[e * 2u + 1u];\n"
    "        s_n0[e] = uchar(n0); s_n1[e] = uchar(n1);\n"
    "        uint dn = n0 > n1 ? (n0 - n1) : (n1 - n0);\n"
    "        if (dn > l_bw) l_bw = dn;\n"
    "        ElemGeoG g;\n"
    "        if (!build_elem_geo(xyz, n0, n1, ep + e * 12u, g)) {\n"
    "            bad_geo = 1u;\n"
    "        } else {\n"
    "            threadgroup float *sg = s_geo + e * 16u;\n"
    "            for (uint i = 0u; i < 9u; i++) sg[i] = g.R[i];\n"
    "            sg[9] = g.L; sg[10] = g.ka; sg[11] = g.kt;\n"
    "            sg[12] = g.cz; sg[13] = g.cy; sg[14] = g.py; sg[15] = g.pz;\n"
    "        }\n"
    "    }\n"
    "    for (uint d = sid; d < D; d += 32u) s_bc[d] = uchar(bc[d] != 0u);\n"
    "    if (simd_max(bad_geo) != 0u) {\n"
    "        if (sid == 0u) st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "    uint mb = simd_max(l_bw);\n"
    "    uint bw_d = 6u * (mb + 1u) - 1u;\n"
    "    uint bw = bw_d < D ? bw_d : (D - 1u);\n"
    "    uint stride = bw + 1u;\n"
    "    uint sm_cap = (N <= 16u) ? 3840u : 5376u;\n"
    "    bool in_sm = (D * stride <= sm_cap);\n"
    "    device float *k_dev = k_dev_all + (in_sm ? 0u : (tg_id * D * D));\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Build per-node element incidence table (1 thread per node, zero atomics)\n"
    "    uint ovf = 0u;\n"
    "    if (sid < N) {\n"
    "        uint cnt = 0u;\n"
    "        for (uint e = 0u; e < M; e++) {\n"
    "            if (uint(s_n0[e]) == sid) {\n"
    "                if (cnt < 12u) s_inc[sid][cnt] = uchar(e); else ovf = 1u;\n"
    "                cnt++;\n"
    "            } else if (uint(s_n1[e]) == sid) {\n"
    "                if (cnt < 12u) s_inc[sid][cnt] = uchar(e | 128u); else ovf = 1u;\n"
    "                cnt++;\n"
    "            }\n"
    "        }\n"
    "        s_inc_cnt[sid] = uchar(cnt < 12u ? cnt : 12u);\n"
    "    }\n"
    "    bool inc_ok = (simd_max(ovf) == 0u);\n"
    "\n"
    "    uint k_tot = D * stride;\n"
    "    if (in_sm) {\n"
    "        for (uint i = sid; i < k_tot; i += 32u) sm_k[i] = 0.0f;\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    } else {\n"
    "        for (uint i = sid; i < k_tot; i += 32u) k_dev[i] = 0.0f;\n"
    "        simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    // Row-parallel element stiffness assembly using cached s_geo + s_inc\n"
    "    for (uint d = sid; d < D; d += 32u) {\n"
    "        uint node = d / 6u, dof = d - node * 6u;\n"
    "        bool fixed = (s_bc[d] != 0u);\n"
    "        s_rhs[d] = fixed ? 0.0f : ld[d];\n"
    "        if (fixed) {\n"
    "            if (in_sm) sm_k[d * stride] = 1.0f; else k_dev[d * stride] = 1.0f;\n"
    "            continue;\n"
    "        }\n"
    "        uint row_base = d * stride;\n"
    "        if (inc_ok) {\n"
    "            uint cnt = uint(s_inc_cnt[node]);\n"
    "            for (uint ii = 0u; ii < cnt; ii++) {\n"
    "                uint code = uint(s_inc[node][ii]);\n"
    "                uint e = code & 127u, end_i = code >> 7;\n"
    "                uint n0 = uint(s_n0[e]), n1 = uint(s_n1[e]);\n"
    "                float row12[12];\n"
    "                elem_glob_row_sg(s_geo + e * 16u, end_i, dof, row12);\n"
    "                for (uint k = 0u; k < 6u; k++) {\n"
    "                    uint gj0 = n0 * 6u + k;\n"
    "                    if (gj0 <= d && s_bc[gj0] == 0u) {\n"
    "                        if (in_sm) sm_k[row_base + (d - gj0)] += row12[k];\n"
    "                        else k_dev[row_base + (d - gj0)] += row12[k];\n"
    "                    }\n"
    "                    uint gj1 = n1 * 6u + k;\n"
    "                    if (gj1 <= d && s_bc[gj1] == 0u) {\n"
    "                        if (in_sm) sm_k[row_base + (d - gj1)] += row12[6u + k];\n"
    "                        else k_dev[row_base + (d - gj1)] += row12[6u + k];\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        } else {\n"
    "            for (uint e = 0u; e < M; e++) {\n"
    "                uint n0 = uint(s_n0[e]), n1 = uint(s_n1[e]);\n"
    "                if (n0 != node && n1 != node) continue;\n"
    "                float row12[12];\n"
    "                elem_glob_row_sg(s_geo + e * 16u, (n0 == node) ? 0u : 1u, dof, row12);\n"
    "                for (uint k = 0u; k < 6u; k++) {\n"
    "                    uint gj0 = n0 * 6u + k;\n"
    "                    if (gj0 <= d && s_bc[gj0] == 0u) {\n"
    "                        if (in_sm) sm_k[row_base + (d - gj0)] += row12[k];\n"
    "                        else k_dev[row_base + (d - gj0)] += row12[k];\n"
    "                    }\n"
    "                    uint gj1 = n1 * 6u + k;\n"
    "                    if (gj1 <= d && s_bc[gj1] == 0u) {\n"
    "                        if (in_sm) sm_k[row_base + (d - gj1)] += row12[6u + k];\n"
    "                        else k_dev[row_base + (d - gj1)] += row12[6u + k];\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (in_sm) simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    else simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Diagonal equilibration S K S\n"
    "    uint bad_d = 0u;\n"
    "    for (uint d = sid; d < D; d += 32u) {\n"
    "        float di = in_sm ? sm_k[d * stride] : k_dev[d * stride];\n"
    "        if (!(di > 0.0f) || !isfinite(di)) { bad_d = 1u; s_scl[d] = 1.0f; }\n"
    "        else s_scl[d] = 1.0f / sqrt(di);\n"
    "    }\n"
    "    if (simd_max(bad_d) != 0u) {\n"
    "        if (sid == 0u) st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint d = sid; d < D; d += 32u) {\n"
    "        float sd = s_scl[d];\n"
    "        uint j_lo = d > bw ? (d - bw) : 0u;\n"
    "        uint rb = d * stride;\n"
    "        if (in_sm) {\n"
    "            for (uint j = j_lo; j <= d; j++) sm_k[rb + (d - j)] *= sd * s_scl[j];\n"
    "        } else {\n"
    "            for (uint j = j_lo; j <= d; j++) k_dev[rb + (d - j)] *= sd * s_scl[j];\n"
    "        }\n"
    "        s_rhs[d] *= sd;\n"
    "    }\n"
    "    if (in_sm) simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    else simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Row-parallel Banded Cholesky L L^T = S K S (reusing s_u as column cache)\n"
    "    for (uint k = 0u; k < D; k++) {\n"
    "        float dv = in_sm ? sm_k[k * stride] : k_dev[k * stride];\n"
    "        uint bad_p = (!(dv > 1e-12f) || !isfinite(dv)) ? 1u : 0u;\n"
    "        if (simd_broadcast(bad_p, 0) != 0u) {\n"
    "            if (sid == 0u) st_set(st, ST_RANGE);\n"
    "            return;\n"
    "        }\n"
    "        float lkk = simd_broadcast(sqrt(dv), 0);\n"
    "        if (sid == 0u) {\n"
    "            if (in_sm) sm_k[k * stride] = lkk; else k_dev[k * stride] = lkk;\n"
    "        }\n"
    "        uint m_rem = (k + bw < D) ? bw : (D - 1u - k);\n"
    "        if (in_sm) {\n"
    "            for (uint off = sid + 1u; off <= m_rem; off += 32u) {\n"
    "                float v = sm_k[(k + off) * stride + off] / lkk;\n"
    "                sm_k[(k + off) * stride + off] = v;\n"
    "                s_u[off - 1u] = v;\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint a = sid + 1u; a <= m_rem; a += 32u) {\n"
    "                float lik = s_u[a - 1u];\n"
    "                uint rb = (k + a) * stride + a;\n"
    "                for (uint c = 1u; c <= a; c++) {\n"
    "                    sm_k[rb - c] = fma(-lik, s_u[c - 1u], sm_k[rb - c]);\n"
    "                }\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        } else {\n"
    "            for (uint off = sid + 1u; off <= m_rem; off += 32u) {\n"
    "                float v = k_dev[(k + off) * stride + off] / lkk;\n"
    "                k_dev[(k + off) * stride + off] = v;\n"
    "                s_u[off - 1u] = v;\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            for (uint a = sid + 1u; a <= m_rem; a += 32u) {\n"
    "                float lik = s_u[a - 1u];\n"
    "                uint rb = (k + a) * stride + a;\n"
    "                for (uint c = 1u; c <= a; c++) {\n"
    "                    k_dev[rb - c] = fma(-lik, s_u[c - 1u], k_dev[rb - c]);\n"
    "                }\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Forward solve L y = S f and Back solve L^T z = y (pure equilibrated Cholesky)\n"
    "    for (uint k = 0u; k < D; k++) {\n"
    "        float yk = 0.0f;\n"
    "        if (sid == 0u) {\n"
    "            float lkk = in_sm ? sm_k[k * stride] : k_dev[k * stride];\n"
    "            yk = s_rhs[k] / lkk;\n"
    "            s_rhs[k] = yk;\n"
    "        }\n"
    "        yk = simd_broadcast(yk, 0);\n"
    "        uint m_rem = (k + bw < D) ? bw : (D - 1u - k);\n"
    "        for (uint off = sid + 1u; off <= m_rem; off += 32u) {\n"
    "            float lik = in_sm ? sm_k[(k + off) * stride + off] : k_dev[(k + off) * stride + off];\n"
    "            s_rhs[k + off] = fma(-lik, yk, s_rhs[k + off]);\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint ki = D; ki-- > 0u;) {\n"
    "        uint m_rem = (ki + bw < D) ? bw : (D - 1u - ki);\n"
    "        float psum = 0.0f;\n"
    "        for (uint off = sid + 1u; off <= m_rem; off += 32u) {\n"
    "            float ljk = in_sm ? sm_k[(ki + off) * stride + off] : k_dev[(ki + off) * stride + off];\n"
    "            psum = fma(ljk, s_rhs[ki + off], psum);\n"
    "        }\n"
    "        float tot = simd_sum(psum);\n"
    "        if (sid == 0u) {\n"
    "            float lkk = in_sm ? sm_k[ki * stride] : k_dev[ki * stride];\n"
    "            s_rhs[ki] = (s_rhs[ki] - tot) / lkk;\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint d = sid; d < D; d += 32u) {\n"
    "        s_u[d] = (s_bc[d] == 0u) ? (s_rhs[d] * s_scl[d]) : 0.0f;\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    uint bad_out = 0u;\n"
    "    bool has_reac = (p.mask & 8u) != 0u;\n"
    "    for (uint d = sid; d < D; d += 32u) {\n"
    "        float ud = s_u[d];\n"
    "        if (!isfinite(ud)) bad_out = 1u;\n"
    "        disp_all[b * D + d] = ud;\n"
    "        if (has_reac) {\n"
    "            if (s_bc[d] == 0u) {\n"
    "                reac_all[b * D + d] = 0.0f;\n"
    "            } else {\n"
    "                uint node = d / 6u, dof = d - node * 6u;\n"
    "                float ku = 0.0f;\n"
    "                if (inc_ok) {\n"
    "                    uint cnt = uint(s_inc_cnt[node]);\n"
    "                    for (uint ii = 0u; ii < cnt; ii++) {\n"
    "                        uint code = uint(s_inc[node][ii]);\n"
    "                        uint e = code & 127u, end_i = code >> 7;\n"
    "                        uint n0 = uint(s_n0[e]), n1 = uint(s_n1[e]);\n"
    "                        float row12[12];\n"
    "                        elem_glob_row_sg(s_geo + e * 16u, end_i, dof, row12);\n"
    "                        for (uint k = 0u; k < 6u; k++) {\n"
    "                            ku = fma(row12[k], s_u[n0 * 6u + k], ku);\n"
    "                            ku = fma(row12[6u + k], s_u[n1 * 6u + k], ku);\n"
    "                        }\n"
    "                    }\n"
    "                } else {\n"
    "                    for (uint e = 0u; e < M; e++) {\n"
    "                        uint n0 = uint(s_n0[e]), n1 = uint(s_n1[e]);\n"
    "                        if (n0 != node && n1 != node) continue;\n"
    "                        float row12[12];\n"
    "                        elem_glob_row_sg(s_geo + e * 16u, (n0 == node) ? 0u : 1u, dof, row12);\n"
    "                        for (uint k = 0u; k < 6u; k++) {\n"
    "                            ku = fma(row12[k], s_u[n0 * 6u + k], ku);\n"
    "                            ku = fma(row12[6u + k], s_u[n1 * 6u + k], ku);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                float rf = ku - ld[d];\n"
    "                if (!isfinite(rf)) bad_out = 1u;\n"
    "                reac_all[b * D + d] = rf;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    bool has_ef = (p.mask & 2u) != 0u, has_es = (p.mask & 4u) != 0u;\n"
    "    if (has_ef || has_es) {\n"
    "        for (uint e = sid; e < M; e += 32u) {\n"
    "            uint n0 = uint(s_n0[e]), n1 = uint(s_n1[e]);\n"
    "            threadgroup float *sg = s_geo + e * 16u;\n"
    "            device const float *pr = ep + e * 12u;\n"
    "            float ug[12], ul[12];\n"
    "            for (uint k = 0u; k < 6u; k++) { ug[k] = s_u[n0 * 6u + k]; ug[6u + k] = s_u[n1 * 6u + k]; }\n"
    "            for (uint blk = 0u; blk < 4u; blk++) {\n"
    "                uint o = blk * 3u;\n"
    "                for (uint r = 0u; r < 3u; r++) {\n"
    "                    ul[o + r] = fma(sg[r * 3u], ug[o], fma(sg[r * 3u + 1u], ug[o + 1u], sg[r * 3u + 2u] * ug[o + 2u]));\n"
    "                }\n"
    "            }\n"
    "            float L = sg[9], ka = sg[10], kt = sg[11], cz = sg[12], cy = sg[13];\n"
    "            float py = sg[14], pz = sg[15], L2 = L * L;\n"
    "            float fl[12];\n"
    "            fl[0] = ka * (ul[0] - ul[6]); fl[6] = -fl[0];\n"
    "            fl[3] = kt * (ul[3] - ul[9]); fl[9] = -fl[3];\n"
    "            float z12 = 12.0f * cz, z6 = 6.0f * L * cz;\n"
    "            float z4 = (4.0f + py) * L2 * cz, z2 = (2.0f - py) * L2 * cz;\n"
    "            fl[1] = z12 * (ul[1] - ul[7]) + z6 * (ul[5] + ul[11]); fl[7] = -fl[1];\n"
    "            fl[5] = z6 * (ul[1] - ul[7]) + z4 * ul[5] + z2 * ul[11];\n"
    "            fl[11] = z6 * (ul[1] - ul[7]) + z2 * ul[5] + z4 * ul[11];\n"
    "            float y12 = 12.0f * cy, y6 = 6.0f * L * cy;\n"
    "            float y4 = (4.0f + pz) * L2 * cy, y2 = (2.0f - pz) * L2 * cy;\n"
    "            fl[2] = y12 * (ul[2] - ul[8]) - y6 * (ul[4] + ul[10]); fl[8] = -fl[2];\n"
    "            fl[4] = -y6 * (ul[2] - ul[8]) + y4 * ul[4] + y2 * ul[10];\n"
    "            fl[10] = -y6 * (ul[2] - ul[8]) + y2 * ul[4] + y4 * ul[10];\n"
    "            if (has_ef) {\n"
    "                for (uint r = 0u; r < 12u; r++) {\n"
    "                    if (!isfinite(fl[r])) bad_out = 1u;\n"
    "                    ef_all[(b * M + e) * 12u + r] = fl[r];\n"
    "                }\n"
    "            }\n"
    "            if (has_es) {\n"
    "                float n_m = fmax(fabs(fl[0]), fabs(fl[6]));\n"
    "                float vy_m = fmax(fabs(fl[1]), fabs(fl[7]));\n"
    "                float vz_m = fmax(fabs(fl[2]), fabs(fl[8]));\n"
    "                float tx_m = fmax(fabs(fl[3]), fabs(fl[9]));\n"
    "                float my_m = fmax(fabs(fl[4]), fabs(fl[10]));\n"
    "                float mz_m = fmax(fabs(fl[5]), fabs(fl[11]));\n"
    "                float s_ax = n_m / pr[2];\n"
    "                float s_b = (mz_m * pr[8]) / pr[4] + (my_m * pr[9]) / pr[3];\n"
    "                float tau = (vy_m + vz_m) / pr[2] + (tx_m * pr[11]) / pr[5];\n"
    "                float sn = s_ax + s_b, st3 = 1.7320508075688772f * tau;\n"
    "                float vm = length(float2(sn, st3));\n"
    "                if (!isfinite(vm)) bad_out = 1u;\n"
    "                es_all[b * M + e] = vm;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (simd_max(bad_out) != 0u && sid == 0u) st_set(st, ST_RANGE);\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Pillar 2: Single-CB Mindlin-Reissner MITC4 Plate Bending Solver\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "inline bool plate_fixed(uint ix, uint iy, uint nx, uint ny, constant uint bc[4], uint dof) {\n"
    "    if (ix == 0u) { if (bc[0] == 1u) return true; if (bc[0] == 0u && (dof == 0u || dof == 2u)) return true; }\n"
    "    if (ix == nx - 1u) { if (bc[1] == 1u) return true; if (bc[1] == 0u && (dof == 0u || dof == 2u)) return true; }\n"
    "    if (iy == 0u) { if (bc[2] == 1u) return true; if (bc[2] == 0u && (dof == 0u || dof == 1u)) return true; }\n"
    "    if (iy == ny - 1u) { if (bc[3] == 1u) return true; if (bc[3] == 0u && (dof == 0u || dof == 1u)) return true; }\n"
    "    return false;\n"
    "}\n"
    "\n"
    "inline uint plate_bcode(uint ix, uint iy, uint nx, uint ny) {\n"
    "    uint bx = ix == 0u ? 0u : (ix == nx - 1u ? 2u : 1u);\n"
    "    uint by = iy == 0u ? 0u : (iy == ny - 1u ? 2u : 1u);\n"
    "    return by * 3u + bx;\n"
    "}\n"
    "\n"
    "kernel void k_plate_init(device const float *press [[buffer(0)]],\n"
    "                         device float *disp [[buffer(1)]],\n"
    "                         device float *r_buf [[buffer(2)]],\n"
    "                         device float *p_buf [[buffer(3)]],\n"
    "                         device float4 *part [[buffer(4)]],\n"
    "                         device MechStat *st [[buffer(5)]],\n"
    "                         constant MechPlateP &p [[buffer(6)]],\n"
    "                         uint2 gid [[thread_position_in_grid]],\n"
    "                         uint2 tid2 [[thread_position_in_threadgroup]],\n"
    "                         uint2 tg2 [[threadgroup_position_in_grid]],\n"
    "                         uint2 ntg2 [[threadgroups_per_grid]]) {\n"
    "    uint nx = p.nx, ny = p.ny, nn = nx * ny;\n"
    "    uint ix = gid.x, iy = gid.y;\n"
    "    uint tid = tid2.y * 16u + tid2.x;\n"
    "    df2 rhs2 = {0.0f, 0.0f}, rz = {0.0f, 0.0f};\n"
    "    uint bad = 0u;\n"
    "    if (ix < nx && iy < ny) {\n"
    "        uint idx = iy * nx + ix;\n"
    "        float q = press[idx];\n"
    "        if (!isfinite(q)) { bad |= ST_NONFIN; q = 0.0f; }\n"
    "        float wx = (ix == 0u || ix == nx - 1u) ? 0.5f : 1.0f;\n"
    "        float wy = (iy == 0u || iy == ny - 1u) ? 0.5f : 1.0f;\n"
    "        float fw = plate_fixed(ix, iy, nx, ny, p.bc, 0u) ? 0.0f : (q * (p.hx * p.hy) * wx * wy);\n"
    "        if (!isfinite(fw)) { bad |= ST_RANGE; fw = 0.0f; }\n"
    "        disp[idx] = 0.0f; disp[nn + idx] = 0.0f; disp[2u * nn + idx] = 0.0f;\n"
    "        r_buf[idx] = fw; r_buf[nn + idx] = 0.0f; r_buf[2u * nn + idx] = 0.0f;\n"
    "        uint bc = plate_bcode(ix, iy, nx, ny) * 9u;\n"
    "        float z0 = p.minv[bc + 0u] * fw;\n"
    "        float z1 = p.minv[bc + 3u] * fw;\n"
    "        float z2 = p.minv[bc + 6u] * fw;\n"
    "        p_buf[idx] = z0; p_buf[nn + idx] = z1; p_buf[2u * nn + idx] = z2;\n"
    "        rhs2 = df_tp(fw, fw);\n"
    "        rz = df_tp(fw, z0);\n"
    "    }\n"
    "    if (bad != 0u) st_set(st, bad);\n"
    "    rhs2 = df_simd_sum(rhs2); rz = df_simd_sum(rz);\n"
    "    threadgroup float sr_hi[8], sr_lo[8], sz_hi[8], sz_lo[8];\n"
    "    if ((tid & 31u) == 0u) {\n"
    "        uint s = tid >> 5;\n"
    "        sr_hi[s] = rhs2.hi; sr_lo[s] = rhs2.lo; sz_hi[s] = rz.hi; sz_lo[s] = rz.lo;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        df2 tr = {0.0f, 0.0f}, tz = {0.0f, 0.0f};\n"
    "        for (uint s = 0u; s < 8u; s++) {\n"
    "            tr = df_add(tr, {sr_hi[s], sr_lo[s]});\n"
    "            tz = df_add(tz, {sz_hi[s], sz_lo[s]});\n"
    "        }\n"
    "        part[tg2.y * ntg2.x + tg2.x] = float4(tr.hi, tr.lo, tz.hi, tz.lo);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_plate_init_red(device const float4 *part [[buffer(0)]],\n"
    "                             device MechCgState *cg [[buffer(1)]],\n"
    "                             device MechStat *st [[buffer(2)]],\n"
    "                             constant MechPlateP &p [[buffer(3)]],\n"
    "                             uint tid [[thread_position_in_threadgroup]]) {\n"
    "    df2 tr = {0.0f, 0.0f}, tz = {0.0f, 0.0f};\n"
    "    for (uint i = tid; i < p.n_tgs; i += 256u) {\n"
    "        float4 v = part[i];\n"
    "        tr = df_add(tr, {v.x, v.y}); tz = df_add(tz, {v.z, v.w});\n"
    "    }\n"
    "    tr = df_simd_sum(tr); tz = df_simd_sum(tz);\n"
    "    threadgroup float sr_hi[8], sr_lo[8], sz_hi[8], sz_lo[8];\n"
    "    if ((tid & 31u) == 0u) {\n"
    "        uint s = tid >> 5;\n"
    "        sr_hi[s] = tr.hi; sr_lo[s] = tr.lo; sz_hi[s] = tz.hi; sz_lo[s] = tz.lo;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        df2 sr = {0.0f, 0.0f}, sz = {0.0f, 0.0f};\n"
    "        for (uint s = 0u; s < 8u; s++) {\n"
    "            sr = df_add(sr, {sr_hi[s], sr_lo[s]});\n"
    "            sz = df_add(sz, {sz_hi[s], sz_lo[s]});\n"
    "        }\n"
    "        cg->rhs2_hi = sr.hi; cg->rhs2_lo = sr.lo;\n"
    "        cg->rz_hi = sz.hi; cg->rz_lo = sz.lo;\n"
    "        cg->tol2 = p.tol * p.tol * (sr.hi + sr.lo);\n"
    "        cg->converged = ((sr.hi + sr.lo) <= 0.0f) ? 1u : 0u;\n"
    "        cg->iters_used = 0u;\n"
    "        cg->last_rel = 0.0f;\n"
    "        if (!isfinite(sr.hi) || !isfinite(sz.hi)) st_set(st, ST_RANGE);\n"
    "    }\n"
    "}\n"
    "\n"
    "// 2D 16x16 halo-tiled MITC4 stencil Ap = K * x, optionally accumulating x . Ap.\n"
    "kernel void k_plate_ap(device const float *x [[buffer(0)]],\n"
    "                       device float *y [[buffer(1)]],\n"
    "                       device float2 *part [[buffer(2)]],\n"
    "                       device MechCgState *cg [[buffer(3)]],\n"
    "                       device MechStat *st [[buffer(4)]],\n"
    "                       constant MechPlateP &p [[buffer(5)]],\n"
    "                       constant uint &mode_f [[buffer(6)]],\n"
    "                       uint2 gid [[thread_position_in_grid]],\n"
    "                       uint2 tid2 [[thread_position_in_threadgroup]],\n"
    "                       uint2 tg2 [[threadgroup_position_in_grid]],\n"
    "                       uint2 ntg2 [[threadgroups_per_grid]]) {\n"
    "    uint tid = tid2.y * 16u + tid2.x;\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || ((mode_f & 2u) != 0u && cg->converged != 0u)) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    uint nx = p.nx, ny = p.ny, nn = nx * ny;\n"
    "    threadgroup float sw[18][18], stx[18][18], sty[18][18];\n"
    "    int bx0 = int(tg2.x * 16u) - 1, by0 = int(tg2.y * 16u) - 1;\n"
    "    for (uint k = tid; k < 324u; k += 256u) {\n"
    "        uint ly = k / 18u, lx = k - ly * 18u;\n"
    "        int gx = bx0 + int(lx), gy = by0 + int(ly);\n"
    "        if (gx >= 0 && gx < int(nx) && gy >= 0 && gy < int(ny)) {\n"
    "            uint idx = uint(gy) * nx + uint(gx);\n"
    "            sw[ly][lx] = x[idx]; stx[ly][lx] = x[nn + idx]; sty[ly][lx] = x[2u * nn + idx];\n"
    "        } else {\n"
    "            sw[ly][lx] = 0.0f; stx[ly][lx] = 0.0f; sty[ly][lx] = 0.0f;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    uint ix = gid.x, iy = gid.y;\n"
    "    df2 dp = {0.0f, 0.0f};\n"
    "    if (ix < nx && iy < ny) {\n"
    "        uint lx = tid2.x + 1u, ly = tid2.y + 1u;\n"
    "        float ow = 0.0f, otx = 0.0f, oty = 0.0f;\n"
    "        if (ix > 0u && ix + 1u < nx && iy > 0u && iy + 1u < ny) {\n"
    "            for (uint dj = 0u; dj < 3u; dj++) {\n"
    "                for (uint di = 0u; di < 3u; di++) {\n"
    "                    float vw = sw[ly + dj - 1u][lx + di - 1u];\n"
    "                    float vtx = stx[ly + dj - 1u][lx + di - 1u];\n"
    "                    float vty = sty[ly + dj - 1u][lx + di - 1u];\n"
    "                    uint w0 = (dj * 3u + di) * 9u;\n"
    "                    ow  = fma(p.w_int[w0 + 0u], vw, fma(p.w_int[w0 + 1u], vtx, fma(p.w_int[w0 + 2u], vty, ow)));\n"
    "                    otx = fma(p.w_int[w0 + 3u], vw, fma(p.w_int[w0 + 4u], vtx, fma(p.w_int[w0 + 5u], vty, otx)));\n"
    "                    oty = fma(p.w_int[w0 + 6u], vw, fma(p.w_int[w0 + 7u], vtx, fma(p.w_int[w0 + 8u], vty, oty)));\n"
    "                }\n"
    "            }\n"
    "        } else {\n"
    "            const uint c_node[4] = {2u, 3u, 1u, 0u};\n"
    "            const int ex_off[4] = {-1, 0, -1, 0};\n"
    "            const int ey_off[4] = {-1, -1, 0, 0};\n"
    "            const int nx_l[4] = {0, 1, 1, 0};\n"
    "            const int ny_l[4] = {0, 0, 1, 1};\n"
    "            bool has_q[4] = {ix > 0u && iy > 0u, ix + 1u < nx && iy > 0u,\n"
    "                             ix > 0u && iy + 1u < ny, ix + 1u < nx && iy + 1u < ny};\n"
    "            bool f0 = plate_fixed(ix, iy, nx, ny, p.bc, 0u);\n"
    "            bool f1 = plate_fixed(ix, iy, nx, ny, p.bc, 1u);\n"
    "            bool f2 = plate_fixed(ix, iy, nx, ny, p.bc, 2u);\n"
    "            for (uint q = 0u; q < 4u; q++) {\n"
    "                if (!has_q[q]) continue;\n"
    "                uint cn = c_node[q];\n"
    "                for (uint b = 0u; b < 4u; b++) {\n"
    "                    uint nlx = uint(int(lx) + ex_off[q] + nx_l[b]);\n"
    "                    uint nly = uint(int(ly) + ey_off[q] + ny_l[b]);\n"
    "                    float vw = sw[nly][nlx], vtx = stx[nly][nlx], vty = sty[nly][nlx];\n"
    "                    if (!f0) {\n"
    "                        uint k0 = (3u * cn + 0u) * 12u + 3u * b;\n"
    "                        ow += p.ke[k0] * vw + p.ke[k0 + 1u] * vtx + p.ke[k0 + 2u] * vty;\n"
    "                    }\n"
    "                    if (!f1) {\n"
    "                        uint k1 = (3u * cn + 1u) * 12u + 3u * b;\n"
    "                        otx += p.ke[k1] * vw + p.ke[k1 + 1u] * vtx + p.ke[k1 + 2u] * vty;\n"
    "                    }\n"
    "                    if (!f2) {\n"
    "                        uint k2 = (3u * cn + 2u) * 12u + 3u * b;\n"
    "                        oty += p.ke[k2] * vw + p.ke[k2 + 1u] * vtx + p.ke[k2 + 2u] * vty;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        uint idx = iy * nx + ix;\n"
    "        y[idx] = ow; y[nn + idx] = otx; y[2u * nn + idx] = oty;\n"
    "        if ((mode_f & 1u) != 0u) {\n"
    "            dp = df_add(df_tp(sw[ly][lx], ow), df_add(df_tp(stx[ly][lx], otx), df_tp(sty[ly][lx], oty)));\n"
    "        }\n"
    "    }\n"
    "    if ((mode_f & 1u) != 0u) {\n"
    "        dp = df_simd_sum(dp);\n"
    "        threadgroup float s_hi[8], s_lo[8];\n"
    "        if ((tid & 31u) == 0u) { s_hi[tid >> 5] = dp.hi; s_lo[tid >> 5] = dp.lo; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            df2 tot = {0.0f, 0.0f};\n"
    "            for (uint s = 0u; s < 8u; s++) tot = df_add(tot, {s_hi[s], s_lo[s]});\n"
    "            part[tg2.y * ntg2.x + tg2.x] = float2(tot.hi, tot.lo);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_plate_red_alpha(device const float2 *part [[buffer(0)]],\n"
    "                              device MechCgState *cg [[buffer(1)]],\n"
    "                              device MechStat *st [[buffer(2)]],\n"
    "                              constant MechPlateP &p [[buffer(3)]],\n"
    "                              uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || cg->converged != 0u) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    df2 tot = {0.0f, 0.0f};\n"
    "    for (uint i = tid; i < p.n_tgs; i += 256u) {\n"
    "        float2 v = part[i];\n"
    "        tot = df_add(tot, {v.x, v.y});\n"
    "    }\n"
    "    tot = df_simd_sum(tot);\n"
    "    threadgroup float s_hi[8], s_lo[8];\n"
    "    if ((tid & 31u) == 0u) { s_hi[tid >> 5] = tot.hi; s_lo[tid >> 5] = tot.lo; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        df2 pap = {0.0f, 0.0f};\n"
    "        for (uint s = 0u; s < 8u; s++) pap = df_add(pap, {s_hi[s], s_lo[s]});\n"
    "        cg->pap_hi = pap.hi; cg->pap_lo = pap.lo;\n"
    "        float den = pap.hi + pap.lo;\n"
    "        if (!(den > 0.0f) || !isfinite(den)) {\n"
    "            cg->alpha = 0.0f; cg->converged = 1u;\n"
    "        } else {\n"
    "            df2 al = df_div({cg->rz_hi, cg->rz_lo}, pap);\n"
    "            float alf = al.hi + al.lo;\n"
    "            if (!isfinite(alf)) { st_set(st, ST_RANGE); cg->alpha = 0.0f; cg->converged = 1u; }\n"
    "            else { cg->alpha = alf; cg->iters_used++; st_max_it(st, cg->iters_used); }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_plate_upd_ur(device float *disp [[buffer(0)]],\n"
    "                           device float *r_buf [[buffer(1)]],\n"
    "                           device const float *p_buf [[buffer(2)]],\n"
    "                           device const float *ap_buf [[buffer(3)]],\n"
    "                           device float4 *part [[buffer(4)]],\n"
    "                           device MechCgState *cg [[buffer(5)]],\n"
    "                           device MechStat *st [[buffer(6)]],\n"
    "                           constant MechPlateP &p [[buffer(7)]],\n"
    "                           uint2 gid [[thread_position_in_grid]],\n"
    "                           uint2 tid2 [[thread_position_in_threadgroup]],\n"
    "                           uint2 tg2 [[threadgroup_position_in_grid]],\n"
    "                           uint2 ntg2 [[threadgroups_per_grid]]) {\n"
    "    uint tid = tid2.y * 16u + tid2.x;\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || cg->converged != 0u) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    uint nx = p.nx, ny = p.ny, nn = nx * ny;\n"
    "    float al = cg->alpha;\n"
    "    df2 rr = {0.0f, 0.0f}, rz = {0.0f, 0.0f};\n"
    "    if (gid.x < nx && gid.y < ny) {\n"
    "        uint idx = gid.y * nx + gid.x;\n"
    "        float u0 = disp[idx] + al * p_buf[idx];\n"
    "        float u1 = disp[nn + idx] + al * p_buf[nn + idx];\n"
    "        float u2 = disp[2u * nn + idx] + al * p_buf[2u * nn + idx];\n"
    "        float r0 = r_buf[idx] - al * ap_buf[idx];\n"
    "        float r1 = r_buf[nn + idx] - al * ap_buf[nn + idx];\n"
    "        float r2 = r_buf[2u * nn + idx] - al * ap_buf[2u * nn + idx];\n"
    "        disp[idx] = u0; disp[nn + idx] = u1; disp[2u * nn + idx] = u2;\n"
    "        r_buf[idx] = r0; r_buf[nn + idx] = r1; r_buf[2u * nn + idx] = r2;\n"
    "        rr = df_add(df_tp(r0, r0), df_add(df_tp(r1, r1), df_tp(r2, r2)));\n"
    "        if ((p.mask & 8u) == 0u) {\n"
    "            uint bc = plate_bcode(gid.x, gid.y, nx, ny) * 9u;\n"
    "            float z0 = p.minv[bc + 0u] * r0 + p.minv[bc + 1u] * r1 + p.minv[bc + 2u] * r2;\n"
    "            float z1 = p.minv[bc + 3u] * r0 + p.minv[bc + 4u] * r1 + p.minv[bc + 5u] * r2;\n"
    "            float z2 = p.minv[bc + 6u] * r0 + p.minv[bc + 7u] * r1 + p.minv[bc + 8u] * r2;\n"
    "            rz = df_add(df_tp(r0, z0), df_add(df_tp(r1, z1), df_tp(r2, z2)));\n"
    "        }\n"
    "    }\n"
    "    rr = df_simd_sum(rr); rz = df_simd_sum(rz);\n"
    "    threadgroup float sr_hi[8], sr_lo[8], sz_hi[8], sz_lo[8];\n"
    "    if ((tid & 31u) == 0u) {\n"
    "        uint s = tid >> 5;\n"
    "        sr_hi[s] = rr.hi; sr_lo[s] = rr.lo; sz_hi[s] = rz.hi; sz_lo[s] = rz.lo;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        df2 tr = {0.0f, 0.0f}, tz = {0.0f, 0.0f};\n"
    "        for (uint s = 0u; s < 8u; s++) {\n"
    "            tr = df_add(tr, {sr_hi[s], sr_lo[s]});\n"
    "            tz = df_add(tz, {sz_hi[s], sz_lo[s]});\n"
    "        }\n"
    "        part[tg2.y * ntg2.x + tg2.x] = float4(tr.hi, tr.lo, tz.hi, tz.lo);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_plate_dot_rz(device const float *r_buf [[buffer(0)]],\n"
    "                           device const float *z_buf [[buffer(1)]],\n"
    "                           device float4 *part [[buffer(2)]],\n"
    "                           device MechCgState *cg [[buffer(3)]],\n"
    "                           device MechStat *st [[buffer(4)]],\n"
    "                           constant MechPlateP &p [[buffer(5)]],\n"
    "                           uint2 gid [[thread_position_in_grid]],\n"
    "                           uint2 tid2 [[thread_position_in_threadgroup]],\n"
    "                           uint2 tg2 [[threadgroup_position_in_grid]],\n"
    "                           uint2 ntg2 [[threadgroups_per_grid]]) {\n"
    "    uint tid = tid2.y * 16u + tid2.x;\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || cg->converged != 0u) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nx = p.nx, ny = p.ny, nn = nx * ny;\n"
    "    df2 rr = {0.0f, 0.0f}, rz = {0.0f, 0.0f};\n"
    "    if (gid.x < nx && gid.y < ny) {\n"
    "        uint idx = gid.y * nx + gid.x;\n"
    "        float r0 = r_buf[idx], r1 = r_buf[nn + idx], r2 = r_buf[2u * nn + idx];\n"
    "        rr = df_add(df_tp(r0, r0), df_add(df_tp(r1, r1), df_tp(r2, r2)));\n"
    "        rz = df_add(df_tp(r0, z_buf[idx]), df_add(df_tp(r1, z_buf[nn + idx]), df_tp(r2, z_buf[2u * nn + idx])));\n"
    "    }\n"
    "    rr = df_simd_sum(rr); rz = df_simd_sum(rz);\n"
    "    threadgroup float sr_hi[8], sr_lo[8], sz_hi[8], sz_lo[8];\n"
    "    if ((tid & 31u) == 0u) {\n"
    "        uint s = tid >> 5;\n"
    "        sr_hi[s] = rr.hi; sr_lo[s] = rr.lo; sz_hi[s] = rz.hi; sz_lo[s] = rz.lo;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        df2 tr = {0.0f, 0.0f}, tz = {0.0f, 0.0f};\n"
    "        for (uint s = 0u; s < 8u; s++) {\n"
    "            tr = df_add(tr, {sr_hi[s], sr_lo[s]});\n"
    "            tz = df_add(tz, {sz_hi[s], sz_lo[s]});\n"
    "        }\n"
    "        part[tg2.y * ntg2.x + tg2.x] = float4(tr.hi, tr.lo, tz.hi, tz.lo);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_plate_red_beta(device const float4 *part [[buffer(0)]],\n"
    "                             device MechCgState *cg [[buffer(1)]],\n"
    "                             device MechStat *st [[buffer(2)]],\n"
    "                             constant MechPlateP &p [[buffer(3)]],\n"
    "                             constant uint &init_only [[buffer(4)]],\n"
    "                             uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || cg->converged != 0u) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    df2 tr = {0.0f, 0.0f}, tz = {0.0f, 0.0f};\n"
    "    for (uint i = tid; i < p.n_tgs; i += 256u) {\n"
    "        float4 v = part[i];\n"
    "        tr = df_add(tr, {v.x, v.y}); tz = df_add(tz, {v.z, v.w});\n"
    "    }\n"
    "    tr = df_simd_sum(tr); tz = df_simd_sum(tz);\n"
    "    threadgroup float sr_hi[8], sr_lo[8], sz_hi[8], sz_lo[8];\n"
    "    if ((tid & 31u) == 0u) {\n"
    "        uint s = tid >> 5;\n"
    "        sr_hi[s] = tr.hi; sr_lo[s] = tr.lo; sz_hi[s] = tz.hi; sz_lo[s] = tz.lo;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        df2 rr = {0.0f, 0.0f}, rz = {0.0f, 0.0f};\n"
    "        for (uint s = 0u; s < 8u; s++) {\n"
    "            rr = df_add(rr, {sr_hi[s], sr_lo[s]});\n"
    "            rz = df_add(rz, {sz_hi[s], sz_lo[s]});\n"
    "        }\n"
    "        if (init_only != 0u) {\n"
    "            cg->rz_hi = rz.hi; cg->rz_lo = rz.lo;\n"
    "            return;\n"
    "        }\n"
    "        float rrf = rr.hi + rr.lo;\n"
    "        float rhs2f = cg->rhs2_hi + cg->rhs2_lo;\n"
    "        cg->last_rel = (rhs2f > 0.0f) ? sqrt(fmax(rrf, 0.0f) / rhs2f) : 0.0f;\n"
    "        atomic_store_explicit(&st->aux_bits, as_type<uint>(cg->last_rel), memory_order_relaxed);\n"
    "        bool fixed_it = (p.mask & 1u) != 0u;\n"
    "        float rzf = rz.hi + rz.lo;\n"
    "        if ((!fixed_it && rrf <= cg->tol2) || !(rzf > 0.0f) || !isfinite(rzf)) {\n"
    "            cg->beta = 0.0f; cg->converged = 1u;\n"
    "        } else {\n"
    "            df2 bt = df_div(rz, {cg->rz_hi, cg->rz_lo});\n"
    "            cg->beta = bt.hi + bt.lo;\n"
    "            cg->rz_hi = rz.hi; cg->rz_lo = rz.lo;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_plate_upd_p(device float *p_buf [[buffer(0)]],\n"
    "                          device const float *r_buf [[buffer(1)]],\n"
    "                          device const float *z_buf [[buffer(2)]],\n"
    "                          device MechCgState *cg [[buffer(3)]],\n"
    "                          device MechStat *st [[buffer(4)]],\n"
    "                          constant MechPlateP &p [[buffer(5)]],\n"
    "                          uint2 gid [[thread_position_in_grid]],\n"
    "                          uint2 tid2 [[thread_position_in_threadgroup]]) {\n"
    "    uint tid = tid2.y * 16u + tid2.x;\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || cg->converged != 0u) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nx = p.nx, ny = p.ny, nn = nx * ny;\n"
    "    if (gid.x >= nx || gid.y >= ny) return;\n"
    "    uint idx = gid.y * nx + gid.x;\n"
    "    float bt = cg->beta;\n"
    "    if ((p.mask & 8u) != 0u) {\n"
    "        p_buf[idx] = z_buf[idx] + bt * p_buf[idx];\n"
    "        p_buf[nn + idx] = z_buf[nn + idx] + bt * p_buf[nn + idx];\n"
    "        p_buf[2u * nn + idx] = z_buf[2u * nn + idx] + bt * p_buf[2u * nn + idx];\n"
    "    } else {\n"
    "        float r0 = r_buf[idx], r1 = r_buf[nn + idx], r2 = r_buf[2u * nn + idx];\n"
    "        uint bc = plate_bcode(gid.x, gid.y, nx, ny) * 9u;\n"
    "        float z0 = p.minv[bc + 0u] * r0 + p.minv[bc + 1u] * r1 + p.minv[bc + 2u] * r2;\n"
    "        float z1 = p.minv[bc + 3u] * r0 + p.minv[bc + 4u] * r1 + p.minv[bc + 5u] * r2;\n"
    "        float z2 = p.minv[bc + 6u] * r0 + p.minv[bc + 7u] * r1 + p.minv[bc + 8u] * r2;\n"
    "        p_buf[idx] = z0 + bt * p_buf[idx];\n"
    "        p_buf[nn + idx] = z1 + bt * p_buf[nn + idx];\n"
    "        p_buf[2u * nn + idx] = z2 + bt * p_buf[2u * nn + idx];\n"
    "    }\n"
    "}\n"
    "\n"
    "// Geometric Multigrid helpers for Mindlin-Reissner plate\n"
    "kernel void k_plate_mg_smooth(device float *u [[buffer(0)]],\n"
    "                              device const float *f [[buffer(1)]],\n"
    "                              device const float *ku [[buffer(2)]],\n"
    "                              device MechCgState *cg [[buffer(3)]],\n"
    "                              device MechStat *st [[buffer(4)]],\n"
    "                              constant MechPlateP &p [[buffer(5)]],\n"
    "                              uint2 gid [[thread_position_in_grid]],\n"
    "                              uint2 tid2 [[thread_position_in_threadgroup]]) {\n"
    "    uint tid = tid2.y * 16u + tid2.x;\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || cg->converged != 0u) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nx = p.nx, ny = p.ny, nn = nx * ny;\n"
    "    if (gid.x >= nx || gid.y >= ny) return;\n"
    "    uint idx = gid.y * nx + gid.x;\n"
    "    float r0 = f[idx] - ku[idx];\n"
    "    float r1 = f[nn + idx] - ku[nn + idx];\n"
    "    float r2 = f[2u * nn + idx] - ku[2u * nn + idx];\n"
    "    uint bc = plate_bcode(gid.x, gid.y, nx, ny) * 9u;\n"
    "    float om = p.omega;\n"
    "    u[idx] += om * (p.minv[bc + 0u] * r0 + p.minv[bc + 1u] * r1 + p.minv[bc + 2u] * r2);\n"
    "    u[nn + idx] += om * (p.minv[bc + 3u] * r0 + p.minv[bc + 4u] * r1 + p.minv[bc + 5u] * r2);\n"
    "    u[2u * nn + idx] += om * (p.minv[bc + 6u] * r0 + p.minv[bc + 7u] * r1 + p.minv[bc + 8u] * r2);\n"
    "}\n"
    "\n"
    "kernel void k_plate_mg_restrict(device const float *f [[buffer(0)]],\n"
    "                                device const float *ku [[buffer(1)]],\n"
    "                                device float *fc [[buffer(2)]],\n"
    "                                device MechCgState *cg [[buffer(3)]],\n"
    "                                device MechStat *st [[buffer(4)]],\n"
    "                                constant MechPlateP &p [[buffer(5)]],\n"
    "                                uint2 gid [[thread_position_in_grid]],\n"
    "                                uint2 tid2 [[thread_position_in_threadgroup]]) {\n"
    "    uint tid = tid2.y * 16u + tid2.x;\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || cg->converged != 0u) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint cx = gid.x, cy = gid.y, cnx = p.cnx, cny = p.cny;\n"
    "    if (cx >= cnx || cy >= cny) return;\n"
    "    uint nx = p.nx, ny = p.ny, nn = nx * ny, cnn = cnx * cny;\n"
    "    uint fx = 2u * cx, fy = 2u * cy;\n"
    "    for (uint ch = 0u; ch < 3u; ch++) {\n"
    "        uint cidx = ch * cnn + cy * cnx + cx;\n"
    "        if (plate_fixed(cx, cy, cnx, cny, p.bc, ch)) { fc[cidx] = 0.0f; continue; }\n"
    "        uint base = ch * nn;\n"
    "        float acc = (f[base + fy * nx + fx] - ku[base + fy * nx + fx]);\n"
    "        if (fx > 0u) acc += 0.5f * (f[base + fy * nx + fx - 1u] - ku[base + fy * nx + fx - 1u]);\n"
    "        if (fx + 1u < nx) acc += 0.5f * (f[base + fy * nx + fx + 1u] - ku[base + fy * nx + fx + 1u]);\n"
    "        if (fy > 0u) {\n"
    "            uint r0 = base + (fy - 1u) * nx;\n"
    "            acc += 0.5f * (f[r0 + fx] - ku[r0 + fx]);\n"
    "            if (fx > 0u) acc += 0.25f * (f[r0 + fx - 1u] - ku[r0 + fx - 1u]);\n"
    "            if (fx + 1u < nx) acc += 0.25f * (f[r0 + fx + 1u] - ku[r0 + fx + 1u]);\n"
    "        }\n"
    "        if (fy + 1u < ny) {\n"
    "            uint r2 = base + (fy + 1u) * nx;\n"
    "            acc += 0.5f * (f[r2 + fx] - ku[r2 + fx]);\n"
    "            if (fx > 0u) acc += 0.25f * (f[r2 + fx - 1u] - ku[r2 + fx - 1u]);\n"
    "            if (fx + 1u < nx) acc += 0.25f * (f[r2 + fx + 1u] - ku[r2 + fx + 1u]);\n"
    "        }\n"
    "        fc[cidx] = acc;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_plate_mg_prolong(device float *uf [[buffer(0)]],\n"
    "                               device const float *uc [[buffer(1)]],\n"
    "                               device MechCgState *cg [[buffer(2)]],\n"
    "                               device MechStat *st [[buffer(3)]],\n"
    "                               constant MechPlateP &p [[buffer(4)]],\n"
    "                               uint2 gid [[thread_position_in_grid]],\n"
    "                               uint2 tid2 [[thread_position_in_threadgroup]]) {\n"
    "    uint tid = tid2.y * 16u + tid2.x;\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || cg->converged != 0u) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint ix = gid.x, iy = gid.y, nx = p.nx, ny = p.ny;\n"
    "    if (ix >= nx || iy >= ny) return;\n"
    "    uint cnx = p.cnx, cny = p.cny, nn = nx * ny, cnn = cnx * cny;\n"
    "    uint cx = ix >> 1, cy = iy >> 1;\n"
    "    bool ox = (ix & 1u) != 0u, oy = (iy & 1u) != 0u;\n"
    "    for (uint ch = 0u; ch < 3u; ch++) {\n"
    "        if (plate_fixed(ix, iy, nx, ny, p.bc, ch)) continue;\n"
    "        uint cb = ch * cnn;\n"
    "        float v;\n"
    "        if (!ox && !oy) v = uc[cb + cy * cnx + cx];\n"
    "        else if (ox && !oy) v = 0.5f * (uc[cb + cy * cnx + cx] + uc[cb + cy * cnx + cx + 1u]);\n"
    "        else if (!ox && oy) v = 0.5f * (uc[cb + cy * cnx + cx] + uc[cb + (cy + 1u) * cnx + cx]);\n"
    "        else v = 0.25f * (uc[cb + cy * cnx + cx] + uc[cb + cy * cnx + cx + 1u] +\n"
    "                          uc[cb + (cy + 1u) * cnx + cx] + uc[cb + (cy + 1u) * cnx + cx + 1u]);\n"
    "        uf[ch * nn + iy * nx + ix] += v;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_plate_recover(device const float *disp [[buffer(0)]],\n"
    "                            device float *mom [[buffer(1)]],\n"
    "                            device float *shr [[buffer(2)]],\n"
    "                            device MechStat *st [[buffer(3)]],\n"
    "                            constant MechPlateP &p [[buffer(4)]],\n"
    "                            uint2 gid [[thread_position_in_grid]],\n"
    "                            uint2 tid2 [[thread_position_in_threadgroup]]) {\n"
    "    uint tid = tid2.y * 16u + tid2.x;\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint ix = gid.x, iy = gid.y, nx = p.nx, ny = p.ny;\n"
    "    if (ix >= nx || iy >= ny) return;\n"
    "    uint nn = nx * ny, idx = iy * nx + ix;\n"
    "    float w0 = disp[idx], tx0 = disp[nn + idx], ty0 = disp[2u * nn + idx];\n"
    "    if (!isfinite(w0) || !isfinite(tx0) || !isfinite(ty0)) { st_set(st, ST_RANGE); return; }\n"
    "    uint xm = ix > 0u ? ix - 1u : 0u, xp = ix + 1u < nx ? ix + 1u : nx - 1u;\n"
    "    uint ym = iy > 0u ? iy - 1u : 0u, yp = iy + 1u < ny ? iy + 1u : ny - 1u;\n"
    "    float dx = float(xp - xm) * p.hx, dy = float(yp - ym) * p.hy;\n"
    "    uint ixm = iy * nx + xm, ixp = iy * nx + xp;\n"
    "    uint iym = ym * nx + ix, iyp = yp * nx + ix;\n"
    "    if ((p.mask & 2u) != 0u) {\n"
    "        float kxx = (disp[nn + ixp] - disp[nn + ixm]) / dx;\n"
    "        float kyy = (disp[2u * nn + iyp] - disp[2u * nn + iym]) / dy;\n"
    "        float kxy = (disp[nn + iyp] - disp[nn + iym]) / dy + (disp[2u * nn + ixp] - disp[2u * nn + ixm]) / dx;\n"
    "        float mxx = p.D * (kxx + p.nu * kyy);\n"
    "        float myy = p.D * (kyy + p.nu * kxx);\n"
    "        float mxy = p.D * 0.5f * (1.0f - p.nu) * kxy;\n"
    "        if (!isfinite(mxx) || !isfinite(myy) || !isfinite(mxy)) st_set(st, ST_RANGE);\n"
    "        mom[idx] = mxx; mom[nn + idx] = myy; mom[2u * nn + idx] = mxy;\n"
    "    }\n"
    "    if ((p.mask & 4u) != 0u) {\n"
    "        float qx = p.S * ((disp[ixp] - disp[ixm]) / dx - tx0);\n"
    "        float qy = p.S * ((disp[iyp] - disp[iym]) / dy - ty0);\n"
    "        if (!isfinite(qx) || !isfinite(qy)) st_set(st, ST_RANGE);\n"
    "        shr[idx] = qx; shr[nn + idx] = qy;\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 3 (seismic) & Pillar 4 (buckling)
// ---------------------------------------------------------------------------

static const char *const k_mech_msl_part2 =
    "// -----------------------------------------------------------------------\n"
    "// Pillar 3: Batched Nonlinear Seismic Dynamics (HHT-alpha + Bouc-Wen)\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void k_seis_val(device const float *props [[buffer(0)]],\n"
    "                       device const float *ag [[buffer(1)]],\n"
    "                       device const float *init_st [[buffer(2)]],\n"
    "                       device MechStat *st [[buffer(3)]],\n"
    "                       constant MechSeisP &p [[buffer(4)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint gsz [[threads_per_grid]]) {\n"
    "    uint flags = 0u;\n"
    "    uint span = p.b_end - p.b_start, Ns = p.Ns, Nt = p.Nt;\n"
    "    uint n_st = span * Ns;\n"
    "    for (uint i = gid; i < n_st; i += gsz) {\n"
    "        uint base = (p.b_start * Ns + i) * 8u;\n"
    "        float v0 = props[base], v1 = props[base + 1u], v2 = props[base + 2u], v3 = props[base + 3u];\n"
    "        float v4 = props[base + 4u], v5 = props[base + 5u], v6 = props[base + 6u], v7 = props[base + 7u];\n"
    "        if (!isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3) ||\n"
    "            !isfinite(v4) || !isfinite(v5) || !isfinite(v6) || !isfinite(v7)) {\n"
    "            flags |= ST_NONFIN;\n"
    "        } else {\n"
    "            float bg = v4 + v5;\n"
    "            if (!valid_pos(v0) || !valid_pos(v1) || !(v2 > 0.0f) || v2 > 1.0f ||\n"
    "                !valid_pos(v3) || !valid_pos(bg) || v6 < 1.0f || v6 > 10.0f || !valid_pos(v7)) {\n"
    "                flags |= ST_RANGE;\n"
    "            } else {\n"
    "                float zm = pow(v3 / bg, 1.0f / v6);\n"
    "                if (!valid_pos(zm)) flags |= ST_RANGE;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    bool sh = (p.mask & 1u) != 0u;\n"
    "    uint ag_n = sh ? Nt : (span * Nt);\n"
    "    uint ag_b = sh ? 0u : (p.b_start * Nt);\n"
    "    for (uint i = gid; i < ag_n; i += gsz) {\n"
    "        if (!isfinite(ag[ag_b + i])) flags |= ST_NONFIN;\n"
    "    }\n"
    "    if ((p.mask & 4u) != 0u) {\n"
    "        uint in_n = span * Ns * 2u;\n"
    "        uint in_b = p.b_start * Ns * 2u;\n"
    "        for (uint i = gid; i < in_n; i += gsz) {\n"
    "            if (!isfinite(init_st[in_b + i])) flags |= ST_NONFIN;\n"
    "        }\n"
    "    }\n"
    "    if (flags != 0u) st_set(st, flags);\n"
    "}\n"
    "\n"
    "// Coalesced 16x16 transpose ag[b_start + idx, t] -> ag_t[t * span + idx]\n"
    "kernel void k_seis_transpose_ag(device const float *ag [[buffer(0)]],\n"
    "                                device float *ag_t [[buffer(1)]],\n"
    "                                device MechStat *st [[buffer(2)]],\n"
    "                                constant MechSeisP &p [[buffer(3)]],\n"
    "                                uint2 gid [[thread_position_in_grid]],\n"
    "                                uint2 tid2 [[thread_position_in_threadgroup]],\n"
    "                                uint2 tg2 [[threadgroup_position_in_grid]]) {\n"
    "    uint tid = tid2.y * 16u + tid2.x;\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint span = p.b_end - p.b_start, Nt = p.Nt;\n"
    "    threadgroup float tile[16][17];\n"
    "    uint t_in = tg2.x * 16u + tid2.x;\n"
    "    uint b_in = tg2.y * 16u + tid2.y;\n"
    "    tile[tid2.y][tid2.x] = (t_in < Nt && b_in < span) ? ag[(p.b_start + b_in) * Nt + t_in] : 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint b_out = tg2.y * 16u + tid2.x;\n"
    "    uint t_out = tg2.x * 16u + tid2.y;\n"
    "    if (t_out < Nt && b_out < span) ag_t[t_out * span + b_out] = tile[tid2.x][tid2.y];\n"
    "}\n"
    "\n"
    "inline float bw_pow_nm1_f(float az, float n) {\n"
    "    if (n == 1.0f) return 1.0f;\n"
    "    if (n == 2.0f) return az;\n"
    "    if (n == 3.0f) return az * az;\n"
    "    return az > 0.0f ? exp((n - 1.0f) * log(az)) : 0.0f;\n"
    "}\n"
    "\n"
    "inline void bw_step_f(float z_prev, float dd, float A, float beta, float gamma,\n"
    "                      float n, float z_max, thread float &z_out, thread float &dz_out) {\n"
    "    if (fabs(dd) < 1e-30f) {\n"
    "        float az = fabs(z_prev);\n"
    "        float zn = az > 0.0f ? az * bw_pow_nm1_f(az, n) : 0.0f;\n"
    "        float phi = fmax(A - gamma * zn, 0.0f);\n"
    "        z_out = z_prev; dz_out = phi;\n"
    "        return;\n"
    "    }\n"
    "    float z = z_prev, ad = fabs(dd), sgn_d = dd > 0.0f ? 1.0f : -1.0f;\n"
    "    float lo = -z_max, hi = z_max;\n"
    "    float tol = 1e-6f * (z_max > 1.0f ? z_max : 1.0f);\n"
    "    for (uint it = 0u; it < 12u; it++) {\n"
    "        float az = fabs(z), sgn_z = z >= 0.0f ? 1.0f : -1.0f;\n"
    "        float znm1 = bw_pow_nm1_f(az, n), zn = az * znm1;\n"
    "        float phi = A - (beta * (sgn_d * sgn_z) + gamma) * zn;\n"
    "        float g = z - z_prev - dd * phi;\n"
    "        if (g < 0.0f && z > lo) lo = z;\n"
    "        if (g > 0.0f && z < hi) hi = z;\n"
    "        if (fabs(g) <= tol) break;\n"
    "        float dg = 1.0f + n * znm1 * (beta * ad + gamma * dd * sgn_z);\n"
    "        float znxt = (dg > 1e-6f) ? (z - g / dg) : (0.5f * (lo + hi));\n"
    "        if (!(znxt > lo && znxt < hi) || !isfinite(znxt)) znxt = 0.5f * (lo + hi);\n"
    "        z = znxt;\n"
    "    }\n"
    "    if (!isfinite(z)) z = 0.0f;\n"
    "    z = clamp(z, -z_max, z_max);\n"
    "    float az = fabs(z), sgn_z = z >= 0.0f ? 1.0f : -1.0f;\n"
    "    float znm1 = bw_pow_nm1_f(az, n), zn = az * znm1;\n"
    "    float phi = A - (beta * (sgn_d * sgn_z) + gamma) * zn;\n"
    "    float dg = 1.0f + n * znm1 * (beta * ad + gamma * dd * sgn_z);\n"
    "    z_out = z;\n"
    "    dz_out = dg > 1e-6f ? fmax(phi / dg, 0.0f) : 0.0f;\n"
    "}\n"
    "\n"
    "// Fast register-resident seismic solver for Ns <= 12 (TG = 128, 1 thread/building).\n"
    "kernel void k_seis_fast(device const float *props_all [[buffer(0)]],\n"
    "                        device const float *ag_all [[buffer(1)]],\n"
    "                        device const float *init_all [[buffer(2)]],\n"
    "                        device float *sum_all [[buffer(3)]],\n"
    "                        device float *fdisp_all [[buffer(4)]],\n"
    "                        device float *fvel_all [[buffer(5)]],\n"
    "                        device float *pdrift_all [[buffer(6)]],\n"
    "                        device float *eng_all [[buffer(7)]],\n"
    "                        device MechStat *st [[buffer(8)]],\n"
    "                        constant MechSeisP &p [[buffer(9)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    uint span = p.b_end - p.b_start;\n"
    "    bool active = (gid < span);\n"
    "    uint b = p.b_start + gid;\n"
    "    uint Ns = p.Ns, Nt = p.Nt;\n"
    "    bool sh = (p.mask & 1u) != 0u;\n"
    "    bool fixed_nw = (p.mask & 2u) != 0u;\n"
    "    bool has_init = (p.mask & 4u) != 0u;\n"
    "    bool tr_ag = (p.mask & 128u) != 0u;\n"
    "\n"
    "    float m[12], k[12], abw[12], Abw[12], bbw[12], gbw[12], nbw[12], uy[12], zmax[12];\n"
    "    float u[12], v[12], a[12], z[12], Rp[12], Cvp[12], Fp[12], pkd[12];\n"
    "    float op_a = 1.0f + p.hht;\n"
    "    df2 E_in = {0.0f, 0.0f}, E_d = {0.0f, 0.0f}, E_h = {0.0f, 0.0f};\n"
    "    float pk_bs = 0.0f;\n"
    "    uint it_max = 0u;\n"
    "    uint bad = 0u;\n"
    "\n"
    "    if (active) {\n"
    "        device const float *pr = props_all + b * Ns * 8u;\n"
    "        for (uint s = 0u; s < Ns; s++) {\n"
    "            m[s] = pr[s * 8u]; k[s] = pr[s * 8u + 1u]; abw[s] = pr[s * 8u + 2u];\n"
    "            Abw[s] = pr[s * 8u + 3u]; bbw[s] = pr[s * 8u + 4u]; gbw[s] = pr[s * 8u + 5u];\n"
    "            nbw[s] = pr[s * 8u + 6u]; uy[s] = pr[s * 8u + 7u];\n"
    "            zmax[s] = pow(Abw[s] / (bbw[s] + gbw[s]), 1.0f / nbw[s]);\n"
    "            if (abw[s] < 1.0f && !valid_pos(zmax[s])) bad = 1u;\n"
    "            u[s] = has_init ? init_all[(b * Ns + s) * 2u] : 0.0f;\n"
    "            v[s] = has_init ? init_all[(b * Ns + s) * 2u + 1u] : 0.0f;\n"
    "            pkd[s] = 0.0f;\n"
    "        }\n"
    "        float ag0 = sh ? ag_all[0] : (tr_ag ? ag_all[gid] : ag_all[b * Nt]);\n"
    "        float fs0[12];\n"
    "        for (uint s = 0u; s < Ns; s++) {\n"
    "            float d0 = s == 0u ? u[0] : (u[s] - u[s - 1u]);\n"
    "            float z0 = abw[s] < 1.0f ? clamp(d0, -zmax[s], zmax[s]) : d0;\n"
    "            z[s] = z0;\n"
    "            fs0[s] = abw[s] * k[s] * d0 + (1.0f - abw[s]) * k[s] * z0;\n"
    "            pkd[s] = fabs(d0);\n"
    "        }\n"
    "        pk_bs = fabs(fs0[0]);\n"
    "        for (uint s = 0u; s < Ns; s++) {\n"
    "            Rp[s] = fs0[s] - (s + 1u < Ns ? fs0[s + 1u] : 0.0f);\n"
    "            float dvs = s == 0u ? v[0] : (v[s] - v[s - 1u]);\n"
    "            float dvn = s + 1u < Ns ? (v[s + 1u] - v[s]) : 0.0f;\n"
    "            Cvp[s] = p.a0 * m[s] * v[s] + p.a1 * (k[s] * dvs - (s + 1u < Ns ? k[s + 1u] * dvn : 0.0f));\n"
    "            Fp[s] = -m[s] * ag0;\n"
    "            a[s] = (Fp[s] - Cvp[s] - Rp[s]) / m[s];\n"
    "            if (!isfinite(a[s]) || !isfinite(fs0[s])) bad = 1u;\n"
    "        }\n"
    "    }\n"
    "\n"
    "    threadgroup float s_ag[128];\n"
    "    for (uint t0 = 0u; t0 < Nt; t0 += 128u) {\n"
    "        uint t_end = min(t0 + 128u, Nt);\n"
    "        if (sh) {\n"
    "            if (t0 + tid < Nt) s_ag[tid] = ag_all[t0 + tid];\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (active && bad == 0u) {\n"
    "            for (uint step = t0; step < t_end; step++) {\n"
    "                float ag_n = sh ? s_ag[step - t0] : (tr_ag ? ag_all[step * span + gid] : ag_all[b * Nt + step]);\n"
    "                float up[12], vp[12], uc[12], vc[12], zc[12], fc[12], ktc[12], Rc[12], Cvc[12], Fc[12];\n"
    "                float dg[12], of[12], rs[12], du[12];\n"
    "                float dt2_f = (0.5f - p.bet_n) * p.dt * p.dt;\n"
    "                float dt_g = (1.0f - p.gam_n) * p.dt;\n"
    "                for (uint s = 0u; s < Ns; s++) {\n"
    "                    up[s] = u[s] + p.dt * v[s] + dt2_f * a[s];\n"
    "                    vp[s] = v[s] + dt_g * a[s];\n"
    "                    uc[s] = up[s];\n"
    "                    Fc[s] = -m[s] * ag_n;\n"
    "                }\n"
    "                for (uint nw = 0u; nw < p.max_nw; nw++) {\n"
    "                    if (nw + 1u > it_max) it_max = nw + 1u;\n"
    "                    for (uint s = 0u; s < Ns; s++) vc[s] = vp[s] + p.c1 * (uc[s] - up[s]);\n"
    "                    for (uint s = 0u; s < Ns; s++) {\n"
    "                        float dp = s == 0u ? u[0] : (u[s] - u[s - 1u]);\n"
    "                        float dn = s == 0u ? uc[0] : (uc[s] - uc[s - 1u]);\n"
    "                        if (abw[s] >= 1.0f) {\n"
    "                            zc[s] = dn; fc[s] = k[s] * dn; ktc[s] = k[s];\n"
    "                        } else {\n"
    "                            float zn, dzd;\n"
    "                            bw_step_f(z[s], dn - dp, Abw[s], bbw[s], gbw[s], nbw[s], zmax[s], zn, dzd);\n"
    "                            zc[s] = zn;\n"
    "                            fc[s] = abw[s] * k[s] * dn + (1.0f - abw[s]) * k[s] * zn;\n"
    "                            ktc[s] = abw[s] * k[s] + (1.0f - abw[s]) * k[s] * dzd;\n"
    "                        }\n"
    "                    }\n"
    "                    float res_inf = 0.0f, sc_inf = 1.0f;\n"
    "                    for (uint s = 0u; s < Ns; s++) {\n"
    "                        Rc[s] = fc[s] - (s + 1u < Ns ? fc[s + 1u] : 0.0f);\n"
    "                        float dvs = s == 0u ? vc[0] : (vc[s] - vc[s - 1u]);\n"
    "                        float dvn = s + 1u < Ns ? (vc[s + 1u] - vc[s]) : 0.0f;\n"
    "                        Cvc[s] = p.a0 * m[s] * vc[s] + p.a1 * (k[s] * dvs - (s + 1u < Ns ? k[s + 1u] * dvn : 0.0f));\n"
    "                        float ac = p.c0 * (uc[s] - up[s]);\n"
    "                        float rhs_s = op_a * Fc[s] - p.hht * Fp[s];\n"
    "                        float lhs_s = m[s] * ac + op_a * (Cvc[s] + Rc[s]) - p.hht * (Cvp[s] + Rp[s]);\n"
    "                        rs[s] = rhs_s - lhs_s;\n"
    "                        float ar = fabs(rs[s]);\n"
    "                        if (!isfinite(ar)) { bad = 1u; break; }\n"
    "                        if (ar > res_inf) res_inf = ar;\n"
    "                        float scs = fabs(rhs_s) + fabs(m[s] * ac) + fabs(Rc[s]);\n"
    "                        if (scs > sc_inf) sc_inf = scs;\n"
    "                        float kse = op_a * (p.c1 * p.a1 * k[s] + ktc[s]);\n"
    "                        float kne = (s + 1u < Ns) ? op_a * (p.c1 * p.a1 * k[s + 1u] + ktc[s + 1u]) : 0.0f;\n"
    "                        dg[s] = m[s] * (p.c0 + op_a * p.c1 * p.a0) + kse + kne;\n"
    "                        if (s + 1u < Ns) of[s] = -kne;\n"
    "                    }\n"
    "                    if (bad != 0u) break;\n"
    "                    if (!fixed_nw && res_inf <= p.nw_tol * sc_inf) break;\n"
    "                    for (uint s = 1u; s < Ns; s++) {\n"
    "                        if (!(dg[s - 1u] > 0.0f) || !isfinite(dg[s - 1u])) { bad = 1u; break; }\n"
    "                        float w = of[s - 1u] / dg[s - 1u];\n"
    "                        dg[s] -= w * of[s - 1u]; rs[s] -= w * rs[s - 1u];\n"
    "                    }\n"
    "                    if (bad != 0u || !(dg[Ns - 1u] > 0.0f) || !isfinite(dg[Ns - 1u])) { bad = 1u; break; }\n"
    "                    du[Ns - 1u] = rs[Ns - 1u] / dg[Ns - 1u];\n"
    "                    for (uint s = Ns - 1u; s-- > 0u;) du[s] = (rs[s] - of[s] * du[s + 1u]) / dg[s];\n"
    "                    float du_inf = 0.0f, u_inf = 1e-12f;\n"
    "                    for (uint s = 0u; s < Ns; s++) {\n"
    "                        uc[s] += du[s];\n"
    "                        if (!isfinite(uc[s])) { bad = 1u; break; }\n"
    "                        if (fabs(du[s]) > du_inf) du_inf = fabs(du[s]);\n"
    "                        if (fabs(uc[s]) > u_inf) u_inf = fabs(uc[s]);\n"
    "                    }\n"
    "                    if (bad != 0u) break;\n"
    "                    if ((!fixed_nw && du_inf <= p.nw_tol * u_inf && nw > 0u) || (nw + 1u == p.max_nw)) {\n"
    "                        for (uint s = 0u; s < Ns; s++) vc[s] = vp[s] + p.c1 * (uc[s] - up[s]);\n"
    "                        for (uint s = 0u; s < Ns; s++) {\n"
    "                            float dp = s == 0u ? u[0] : (u[s] - u[s - 1u]);\n"
    "                            float dn = s == 0u ? uc[0] : (uc[s] - uc[s - 1u]);\n"
    "                            if (abw[s] >= 1.0f) { zc[s] = dn; fc[s] = k[s] * dn; }\n"
    "                            else {\n"
    "                                float zn, dzd;\n"
    "                                bw_step_f(z[s], dn - dp, Abw[s], bbw[s], gbw[s], nbw[s], zmax[s], zn, dzd);\n"
    "                                zc[s] = zn; fc[s] = abw[s] * k[s] * dn + (1.0f - abw[s]) * k[s] * zn;\n"
    "                            }\n"
    "                        }\n"
    "                        for (uint s = 0u; s < Ns; s++) {\n"
    "                            Rc[s] = fc[s] - (s + 1u < Ns ? fc[s + 1u] : 0.0f);\n"
    "                            float dvs = s == 0u ? vc[0] : (vc[s] - vc[s - 1u]);\n"
    "                            float dvn = s + 1u < Ns ? (vc[s + 1u] - vc[s]) : 0.0f;\n"
    "                            Cvc[s] = p.a0 * m[s] * vc[s] + p.a1 * (k[s] * dvs - (s + 1u < Ns ? k[s + 1u] * dvn : 0.0f));\n"
    "                        }\n"
    "                        break;\n"
    "                    }\n"
    "                }\n"
    "                if (bad != 0u) break;\n"
    "                for (uint s = 0u; s < Ns; s++) {\n"
    "                    float dus = uc[s] - u[s];\n"
    "                    E_in = df_add(E_in, df_tp(dus, 0.5f * (Fp[s] + Fc[s])));\n"
    "                    E_d  = df_add(E_d,  df_tp(dus, 0.5f * (Cvp[s] + Cvc[s])));\n"
    "                    float dp = s == 0u ? u[0] : (u[s] - u[s - 1u]);\n"
    "                    float dn = s == 0u ? uc[0] : (uc[s] - uc[s - 1u]);\n"
    "                    if (abw[s] < 1.0f) {\n"
    "                        E_h = df_add(E_h, df_tp((1.0f - abw[s]) * k[s] * 0.5f * (z[s] + zc[s]), (dn - dp) - (zc[s] - z[s])));\n"
    "                    }\n"
    "                    float adn = fabs(dn);\n"
    "                    if (!isfinite(adn)) { bad = 1u; break; }\n"
    "                    if (adn > pkd[s]) pkd[s] = adn;\n"
    "                }\n"
    "                if (bad != 0u) break;\n"
    "                float abs_f0 = fabs(fc[0]);\n"
    "                if (!isfinite(abs_f0)) { bad = 1u; break; }\n"
    "                if (abs_f0 > pk_bs) pk_bs = abs_f0;\n"
    "                for (uint s = 0u; s < Ns; s++) {\n"
    "                    a[s] = p.c0 * (uc[s] - up[s]); v[s] = vc[s]; u[s] = uc[s]; z[s] = zc[s];\n"
    "                    Rp[s] = Rc[s]; Cvp[s] = Cvc[s]; Fp[s] = Fc[s];\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (sh) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    if (active) {\n"
    "        if (bad != 0u) { st_set(st, ST_RANGE); return; }\n"
    "        float Ek = 0.0f, Ee = 0.0f, pk_dr = 0.0f, pk_du = 0.0f;\n"
    "        for (uint s = 0u; s < Ns; s++) {\n"
    "            Ek += 0.5f * m[s] * v[s] * v[s];\n"
    "            float ds = s == 0u ? u[0] : (u[s] - u[s - 1u]);\n"
    "            Ee += 0.5f * abw[s] * k[s] * ds * ds + 0.5f * (1.0f - abw[s]) * k[s] * z[s] * z[s];\n"
    "            if (pkd[s] > pk_dr) pk_dr = pkd[s];\n"
    "            float du_s = pkd[s] / uy[s];\n"
    "            if (du_s > pk_du) pk_du = du_s;\n"
    "            if ((p.mask & 8u) != 0u) fdisp_all[b * Ns + s] = u[s];\n"
    "            if ((p.mask & 16u) != 0u) fvel_all[b * Ns + s] = v[s];\n"
    "            if ((p.mask & 32u) != 0u) pdrift_all[b * Ns + s] = pkd[s];\n"
    "        }\n"
    "        float ehf = E_h.hi + E_h.lo;\n"
    "        if (!isfinite(pk_dr) || !isfinite(pk_bs) || !isfinite(pk_du) || !isfinite(ehf)) {\n"
    "            st_set(st, ST_RANGE); return;\n"
    "        }\n"
    "        sum_all[b * 4u + 0u] = pk_dr; sum_all[b * 4u + 1u] = pk_bs;\n"
    "        sum_all[b * 4u + 2u] = pk_du; sum_all[b * 4u + 3u] = ehf;\n"
    "        if ((p.mask & 64u) != 0u) {\n"
    "            float eif = E_in.hi + E_in.lo, edf = E_d.hi + E_d.lo;\n"
    "            if (!isfinite(eif) || !isfinite(Ek) || !isfinite(Ee) || !isfinite(edf)) st_set(st, ST_RANGE);\n"
    "            eng_all[b * 5u + 0u] = eif; eng_all[b * 5u + 1u] = Ek;\n"
    "            eng_all[b * 5u + 2u] = Ee;  eng_all[b * 5u + 3u] = edf;\n"
    "            eng_all[b * 5u + 4u] = ehf;\n"
    "        }\n"
    "        st_max_it(st, it_max);\n"
    "    }\n"
    "}\n"
    "\n"
    "// General seismic solver for 13 <= Ns <= 32 (1 thread/building, private scratch).\n"
    "kernel void k_seis_gen(device const float *props_all [[buffer(0)]],\n"
    "                       device const float *ag_all [[buffer(1)]],\n"
    "                       device const float *init_all [[buffer(2)]],\n"
    "                       device float *sum_all [[buffer(3)]],\n"
    "                       device float *fdisp_all [[buffer(4)]],\n"
    "                       device float *fvel_all [[buffer(5)]],\n"
    "                       device float *pdrift_all [[buffer(6)]],\n"
    "                       device float *eng_all [[buffer(7)]],\n"
    "                       device float *scr_all [[buffer(8)]],\n"
    "                       device MechStat *st [[buffer(9)]],\n"
    "                       constant MechSeisP &p [[buffer(10)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint span = p.b_end - p.b_start;\n"
    "    if (gid >= span) return;\n"
    "    uint b = p.b_start + gid, Ns = p.Ns, Nt = p.Nt;\n"
    "    bool sh = (p.mask & 1u) != 0u, fixed_nw = (p.mask & 2u) != 0u;\n"
    "    bool has_init = (p.mask & 4u) != 0u, tr_ag = (p.mask & 128u) != 0u;\n"
    "    device const float *pr = props_all + b * Ns * 8u;\n"
    "    device float *ws = scr_all + gid * (14u * Ns);\n"
    "    device float *u = ws, *v = ws + Ns, *a = ws + 2u * Ns, *z = ws + 3u * Ns;\n"
    "    device float *Rp = ws + 4u * Ns, *Cvp = ws + 5u * Ns, *Fp = ws + 6u * Ns;\n"
    "    device float *pkd = ws + 7u * Ns, *zmax = ws + 8u * Ns;\n"
    "    device float *uc = ws + 9u * Ns, *vc = ws + 10u * Ns, *zc = ws + 11u * Ns;\n"
    "    device float *fc = ws + 12u * Ns, *dg = ws + 13u * Ns;\n"
    "\n"
    "    float op_a = 1.0f + p.hht;\n"
    "    float ag0 = sh ? ag_all[0] : (tr_ag ? ag_all[gid] : ag_all[b * Nt]);\n"
    "    for (uint s = 0u; s < Ns; s++) {\n"
    "        zmax[s] = pow(pr[s * 8u + 3u] / (pr[s * 8u + 4u] + pr[s * 8u + 5u]), 1.0f / pr[s * 8u + 6u]);\n"
    "        if (pr[s * 8u + 2u] < 1.0f && !valid_pos(zmax[s])) { st_set(st, ST_RANGE); return; }\n"
    "        u[s] = has_init ? init_all[(b * Ns + s) * 2u] : 0.0f;\n"
    "        v[s] = has_init ? init_all[(b * Ns + s) * 2u + 1u] : 0.0f;\n"
    "    }\n"
    "    for (uint s = 0u; s < Ns; s++) {\n"
    "        float d0 = s == 0u ? u[0] : (u[s] - u[s - 1u]);\n"
    "        float ab = pr[s * 8u + 2u], ks = pr[s * 8u + 1u];\n"
    "        float z0 = ab < 1.0f ? clamp(d0, -zmax[s], zmax[s]) : d0;\n"
    "        z[s] = z0; fc[s] = ab * ks * d0 + (1.0f - ab) * ks * z0; pkd[s] = fabs(d0);\n"
    "    }\n"
    "    float pk_bs = fabs(fc[0]);\n"
    "    for (uint s = 0u; s < Ns; s++) {\n"
    "        float ms = pr[s * 8u], ks = pr[s * 8u + 1u];\n"
    "        Rp[s] = fc[s] - (s + 1u < Ns ? fc[s + 1u] : 0.0f);\n"
    "        float dvs = s == 0u ? v[0] : (v[s] - v[s - 1u]);\n"
    "        float dvn = s + 1u < Ns ? (v[s + 1u] - v[s]) : 0.0f;\n"
    "        float kn = s + 1u < Ns ? pr[(s + 1u) * 8u + 1u] : 0.0f;\n"
    "        Cvp[s] = p.a0 * ms * v[s] + p.a1 * (ks * dvs - kn * dvn);\n"
    "        Fp[s] = -ms * ag0; a[s] = (Fp[s] - Cvp[s] - Rp[s]) / ms;\n"
    "        if (!isfinite(a[s]) || !isfinite(fc[s])) { st_set(st, ST_RANGE); return; }\n"
    "    }\n"
    "    df2 E_in = {0.0f, 0.0f}, E_d = {0.0f, 0.0f}, E_h = {0.0f, 0.0f};\n"
    "    uint it_max = 0u;\n"
    "    float dt2_f = (0.5f - p.bet_n) * p.dt * p.dt, dt_g = (1.0f - p.gam_n) * p.dt;\n"
    "    for (uint step = 0u; step < Nt; step++) {\n"
    "        float ag_n = sh ? ag_all[step] : (tr_ag ? ag_all[step * span + gid] : ag_all[b * Nt + step]);\n"
    "        float up[32], vp[32], of[32], rs[32], du[32], Rc[32], Cvc[32], ktc[32];\n"
    "        for (uint s = 0u; s < Ns; s++) {\n"
    "            up[s] = u[s] + p.dt * v[s] + dt2_f * a[s];\n"
    "            vp[s] = v[s] + dt_g * a[s];\n"
    "            uc[s] = up[s];\n"
    "        }\n"
    "        for (uint nw = 0u; nw < p.max_nw; nw++) {\n"
    "            if (nw + 1u > it_max) it_max = nw + 1u;\n"
    "            for (uint s = 0u; s < Ns; s++) vc[s] = vp[s] + p.c1 * (uc[s] - up[s]);\n"
    "            for (uint s = 0u; s < Ns; s++) {\n"
    "                float ks = pr[s * 8u + 1u], ab = pr[s * 8u + 2u];\n"
    "                float dp = s == 0u ? u[0] : (u[s] - u[s - 1u]);\n"
    "                float dn = s == 0u ? uc[0] : (uc[s] - uc[s - 1u]);\n"
    "                if (ab >= 1.0f) { zc[s] = dn; fc[s] = ks * dn; ktc[s] = ks; }\n"
    "                else {\n"
    "                    float zn, dzd;\n"
    "                    bw_step_f(z[s], dn - dp, pr[s * 8u + 3u], pr[s * 8u + 4u], pr[s * 8u + 5u], pr[s * 8u + 6u], zmax[s], zn, dzd);\n"
    "                    zc[s] = zn; fc[s] = ab * ks * dn + (1.0f - ab) * ks * zn;\n"
    "                    ktc[s] = ab * ks + (1.0f - ab) * ks * dzd;\n"
    "                }\n"
    "            }\n"
    "            float res_inf = 0.0f, sc_inf = 1.0f;\n"
    "            for (uint s = 0u; s < Ns; s++) {\n"
    "                float ms = pr[s * 8u], ks = pr[s * 8u + 1u];\n"
    "                float kn = s + 1u < Ns ? pr[(s + 1u) * 8u + 1u] : 0.0f;\n"
    "                Rc[s] = fc[s] - (s + 1u < Ns ? fc[s + 1u] : 0.0f);\n"
    "                float dvs = s == 0u ? vc[0] : (vc[s] - vc[s - 1u]);\n"
    "                float dvn = s + 1u < Ns ? (vc[s + 1u] - vc[s]) : 0.0f;\n"
    "                Cvc[s] = p.a0 * ms * vc[s] + p.a1 * (ks * dvs - kn * dvn);\n"
    "                float ac = p.c0 * (uc[s] - up[s]);\n"
    "                float Fc_s = -ms * ag_n;\n"
    "                float rhs_s = op_a * Fc_s - p.hht * Fp[s];\n"
    "                float lhs_s = ms * ac + op_a * (Cvc[s] + Rc[s]) - p.hht * (Cvp[s] + Rp[s]);\n"
    "                rs[s] = rhs_s - lhs_s;\n"
    "                if (!isfinite(rs[s])) { st_set(st, ST_RANGE); return; }\n"
    "                if (fabs(rs[s]) > res_inf) res_inf = fabs(rs[s]);\n"
    "                float scs = fabs(rhs_s) + fabs(ms * ac) + fabs(Rc[s]);\n"
    "                if (scs > sc_inf) sc_inf = scs;\n"
    "                float kse = op_a * (p.c1 * p.a1 * ks + ktc[s]);\n"
    "                float kne = (s + 1u < Ns) ? op_a * (p.c1 * p.a1 * kn + ktc[s + 1u]) : 0.0f;\n"
    "                dg[s] = ms * (p.c0 + op_a * p.c1 * p.a0) + kse + kne;\n"
    "                if (s + 1u < Ns) of[s] = -kne;\n"
    "            }\n"
    "            if (!fixed_nw && res_inf <= p.nw_tol * sc_inf) break;\n"
    "            for (uint s = 1u; s < Ns; s++) {\n"
    "                if (!(dg[s - 1u] > 0.0f) || !isfinite(dg[s - 1u])) { st_set(st, ST_RANGE); return; }\n"
    "                float w = of[s - 1u] / dg[s - 1u];\n"
    "                dg[s] -= w * of[s - 1u]; rs[s] -= w * rs[s - 1u];\n"
    "            }\n"
    "            if (!(dg[Ns - 1u] > 0.0f) || !isfinite(dg[Ns - 1u])) { st_set(st, ST_RANGE); return; }\n"
    "            du[Ns - 1u] = rs[Ns - 1u] / dg[Ns - 1u];\n"
    "            for (uint s = Ns - 1u; s-- > 0u;) du[s] = (rs[s] - of[s] * du[s + 1u]) / dg[s];\n"
    "            for (uint s = 0u; s < Ns; s++) { uc[s] += du[s]; if (!isfinite(uc[s])) { st_set(st, ST_RANGE); return; } }\n"
    "            if (nw + 1u == p.max_nw) {\n"
    "                for (uint s = 0u; s < Ns; s++) vc[s] = vp[s] + p.c1 * (uc[s] - up[s]);\n"
    "                for (uint s = 0u; s < Ns; s++) {\n"
    "                    float ks = pr[s * 8u + 1u], ab = pr[s * 8u + 2u];\n"
    "                    float dp = s == 0u ? u[0] : (u[s] - u[s - 1u]);\n"
    "                    float dn = s == 0u ? uc[0] : (uc[s] - uc[s - 1u]);\n"
    "                    if (ab >= 1.0f) { zc[s] = dn; fc[s] = ks * dn; }\n"
    "                    else {\n"
    "                        float zn, dzd;\n"
    "                        bw_step_f(z[s], dn - dp, pr[s * 8u + 3u], pr[s * 8u + 4u], pr[s * 8u + 5u], pr[s * 8u + 6u], zmax[s], zn, dzd);\n"
    "                        zc[s] = zn; fc[s] = ab * ks * dn + (1.0f - ab) * ks * zn;\n"
    "                    }\n"
    "                }\n"
    "                for (uint s = 0u; s < Ns; s++) {\n"
    "                    float ms = pr[s * 8u], ks = pr[s * 8u + 1u];\n"
    "                    float kn = s + 1u < Ns ? pr[(s + 1u) * 8u + 1u] : 0.0f;\n"
    "                    Rc[s] = fc[s] - (s + 1u < Ns ? fc[s + 1u] : 0.0f);\n"
    "                    float dvs = s == 0u ? vc[0] : (vc[s] - vc[s - 1u]);\n"
    "                    float dvn = s + 1u < Ns ? (vc[s + 1u] - vc[s]) : 0.0f;\n"
    "                    Cvc[s] = p.a0 * ms * vc[s] + p.a1 * (ks * dvs - kn * dvn);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        for (uint s = 0u; s < Ns; s++) {\n"
    "            float ms = pr[s * 8u], ks = pr[s * 8u + 1u], ab = pr[s * 8u + 2u];\n"
    "            float Fc_s = -ms * ag_n, dus = uc[s] - u[s];\n"
    "            E_in = df_add(E_in, df_tp(dus, 0.5f * (Fp[s] + Fc_s)));\n"
    "            E_d  = df_add(E_d,  df_tp(dus, 0.5f * (Cvp[s] + Cvc[s])));\n"
    "            float dp = s == 0u ? u[0] : (u[s] - u[s - 1u]);\n"
    "            float dn = s == 0u ? uc[0] : (uc[s] - uc[s - 1u]);\n"
    "            if (ab < 1.0f) E_h = df_add(E_h, df_tp((1.0f - ab) * ks * 0.5f * (z[s] + zc[s]), (dn - dp) - (zc[s] - z[s])));\n"
    "            float adn = fabs(dn);\n"
    "            if (!isfinite(adn)) { st_set(st, ST_RANGE); return; }\n"
    "            if (adn > pkd[s]) pkd[s] = adn;\n"
    "        }\n"
    "        float abs_f0 = fabs(fc[0]);\n"
    "        if (!isfinite(abs_f0)) { st_set(st, ST_RANGE); return; }\n"
    "        if (abs_f0 > pk_bs) pk_bs = abs_f0;\n"
    "        for (uint s = 0u; s < Ns; s++) {\n"
    "            float ms = pr[s * 8u];\n"
    "            a[s] = p.c0 * (uc[s] - up[s]); v[s] = vc[s]; u[s] = uc[s]; z[s] = zc[s];\n"
    "            Rp[s] = Rc[s]; Cvp[s] = Cvc[s]; Fp[s] = -ms * ag_n;\n"
    "        }\n"
    "    }\n"
    "    float Ek = 0.0f, Ee = 0.0f, pk_dr = 0.0f, pk_du = 0.0f;\n"
    "    for (uint s = 0u; s < Ns; s++) {\n"
    "        float ms = pr[s * 8u], ks = pr[s * 8u + 1u], ab = pr[s * 8u + 2u];\n"
    "        Ek += 0.5f * ms * v[s] * v[s];\n"
    "        float ds = s == 0u ? u[0] : (u[s] - u[s - 1u]);\n"
    "        Ee += 0.5f * ab * ks * ds * ds + 0.5f * (1.0f - ab) * ks * z[s] * z[s];\n"
    "        if (pkd[s] > pk_dr) pk_dr = pkd[s];\n"
    "        float du_s = pkd[s] / pr[s * 8u + 7u];\n"
    "        if (du_s > pk_du) pk_du = du_s;\n"
    "        if ((p.mask & 8u) != 0u) fdisp_all[b * Ns + s] = u[s];\n"
    "        if ((p.mask & 16u) != 0u) fvel_all[b * Ns + s] = v[s];\n"
    "        if ((p.mask & 32u) != 0u) pdrift_all[b * Ns + s] = pkd[s];\n"
    "    }\n"
    "    float ehf = E_h.hi + E_h.lo;\n"
    "    if (!isfinite(pk_dr) || !isfinite(pk_bs) || !isfinite(pk_du) || !isfinite(ehf)) { st_set(st, ST_RANGE); return; }\n"
    "    sum_all[b * 4u] = pk_dr; sum_all[b * 4u + 1u] = pk_bs;\n"
    "    sum_all[b * 4u + 2u] = pk_du; sum_all[b * 4u + 3u] = ehf;\n"
    "    if ((p.mask & 64u) != 0u) {\n"
    "        float eif = E_in.hi + E_in.lo, edf = E_d.hi + E_d.lo;\n"
    "        if (!isfinite(eif) || !isfinite(Ek) || !isfinite(Ee) || !isfinite(edf)) st_set(st, ST_RANGE);\n"
    "        eng_all[b * 5u] = eif; eng_all[b * 5u + 1u] = Ek;\n"
    "        eng_all[b * 5u + 2u] = Ee; eng_all[b * 5u + 3u] = edf;\n"
    "        eng_all[b * 5u + 4u] = ehf;\n"
    "    }\n"
    "    st_max_it(st, it_max);\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Pillar 4: Batched Structural Linear & Geometric Buckling Eigenanalysis\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void k_buck_val(device const float *ke [[buffer(0)]],\n"
    "                       device const float *kg [[buffer(1)]],\n"
    "                       device MechStat *st [[buffer(2)]],\n"
    "                       constant MechBuckP &p [[buffer(3)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint gsz [[threads_per_grid]]) {\n"
    "    uint flags = 0u;\n"
    "    uint span = p.b_end - p.b_start, N = p.N, n2 = N * N;\n"
    "    uint tot = span * n2;\n"
    "    uint base = p.b_start * n2;\n"
    "    for (uint i = gid; i < tot; i += gsz) {\n"
    "        float a = ke[base + i], b = kg[base + i];\n"
    "        if (!isfinite(a) || !isfinite(b)) flags |= ST_NONFIN;\n"
    "    }\n"
    "    // Symmetry check across upper triangle\n"
    "    uint tri = (N * (N - 1u)) >> 1;\n"
    "    uint tot_tri = span * tri;\n"
    "    for (uint idx = gid; idx < tot_tri; idx += gsz) {\n"
    "        uint bi = idx / tri, t = idx - bi * tri;\n"
    "        uint r = 0u, rem = t;\n"
    "        while (rem >= N - 1u - r) { rem -= (N - 1u - r); r++; }\n"
    "        uint c = r + 1u + rem;\n"
    "        uint bo = (p.b_start + bi) * n2;\n"
    "        float ke0 = ke[bo + r * N + c], ke1 = ke[bo + c * N + r];\n"
    "        if (isfinite(ke0) && isfinite(ke1)) {\n"
    "            float mx = fmax(fabs(ke0), fabs(ke1));\n"
    "            if (fabs(0.5f * ke0 - 0.5f * ke1) > 1e-3f * fmax(mx, 1e-30f)) flags |= ST_RANGE;\n"
    "        }\n"
    "        float kg0 = kg[bo + r * N + c], kg1 = kg[bo + c * N + r];\n"
    "        if (isfinite(kg0) && isfinite(kg1)) {\n"
    "            float mx = fmax(fabs(kg0), fabs(kg1));\n"
    "            if (fabs(0.5f * kg0 - 0.5f * kg1) > 1e-3f * fmax(mx, 1e-30f)) flags |= ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    if (flags != 0u) st_set(st, flags);\n"
    "}\n"
    "\n"
    "inline float safe_hypot_f32(float a, float b) {\n"
    "    float aa = fabs(a), bb = fabs(b);\n"
    "    float mx = fmax(aa, bb);\n"
    "    if (mx == 0.0f) return 0.0f;\n"
    "    float mn = fmin(aa, bb) / mx;\n"
    "    return mx * sqrt(fma(mn, mn, 1.0f));\n"
    "}\n"
    "\n"
    "// 1 32-thread simdgroup per TG per eigenproblem (N <= 32).\n"
    "// Zero local arrays (zero DRAM spill), dynamic bank-conflict-free SRAM\n"
    "// (7.6 KiB at N=24 -> 8 TGs/core!), pure hardware float32 FMA throughout!\n"
    "kernel void k_buck_sg32(device const float *ke_all [[buffer(0)]],\n"
    "                        device const float *kg_all [[buffer(1)]],\n"
    "                        device float *lam_all [[buffer(2)]],\n"
    "                        device float *modes_all [[buffer(3)]],\n"
    "                        device float *resid_all [[buffer(4)]],\n"
    "                        device MechStat *st [[buffer(5)]],\n"
    "                        constant MechBuckP &p [[buffer(6)]],\n"
    "                        threadgroup float *sm [[threadgroup(0)]],\n"
    "                        uint tg_id [[threadgroup_position_in_grid]],\n"
    "                        uint sid [[thread_index_in_simdgroup]]) {\n"
    "    uint skip = simd_broadcast(atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u ? 1u : 0u, 0);\n"
    "    if (skip != 0u) return;\n"
    "    uint b = p.b_start + tg_id;\n"
    "    if (b >= p.b_end) return;\n"
    "\n"
    "    uint N = p.N, Nm = p.Nm, n2 = N * N;\n"
    "    uint str = N + 1u, mat_sz = N * str;\n"
    "    bool is_geo = (p.mode == 0u);\n"
    "    device const float *S_in = (is_geo ? ke_all : kg_all) + b * n2;\n"
    "    device const float *R_in = (is_geo ? kg_all : ke_all) + b * n2;\n"
    "\n"
    "    threadgroup float *A = sm;\n"
    "    threadgroup float *Q = sm + mat_sz;\n"
    "    threadgroup float *L = sm + 2u * mat_sz;\n"
    "    threadgroup float d_arr[32], e_arr[32], mu_arr[32];\n"
    "    threadgroup uint s_ord[32];\n"
    "\n"
    "    float ss_l = 0.0f, rs_l = 0.0f;\n"
    "    for (uint i = sid; i < n2; i += 32u) {\n"
    "        ss_l = fmax(ss_l, fabs(S_in[i]));\n"
    "        rs_l = fmax(rs_l, fabs(R_in[i]));\n"
    "    }\n"
    "    float s_sc = simd_max(ss_l), r_sc = simd_max(rs_l);\n"
    "    if (!(s_sc > 0.0f) || !isfinite(s_sc)) {\n"
    "        if (sid == 0u) st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "    if (r_sc == 0.0f) r_sc = 1.0f;\n"
    "\n"
    "    // Load symmetrized S_in / s_sc into L for in-place Cholesky\n"
    "    if (sid < N) {\n"
    "        for (uint r = 0u; r < N; r++) {\n"
    "            L[r * str + sid] = 0.5f * (S_in[r * N + sid] / s_sc) + 0.5f * (S_in[sid * N + r] / s_sc);\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Parallel float32 FMA Cholesky L L^T = S / s_sc\n"
    "    for (uint k = 0u; k < N; k++) {\n"
    "        float piv = L[k * str + k];\n"
    "        uint bad_p = (!(piv > 1e-12f) || !isfinite(piv)) ? 1u : 0u;\n"
    "        if (simd_broadcast(bad_p, 0) != 0u) {\n"
    "            if (sid == 0u) st_set(st, ST_RANGE);\n"
    "            return;\n"
    "        }\n"
    "        float lkk = simd_broadcast(sqrt(piv), 0);\n"
    "        if (sid == 0u) L[k * str + k] = lkk;\n"
    "        if (sid > k && sid < N) L[sid * str + k] /= lkk;\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sid > k && sid < N) {\n"
    "            float lik = L[sid * str + k];\n"
    "            uint rb = sid * str;\n"
    "            for (uint j = k + 1u; j <= sid; j++) {\n"
    "                L[rb + j] = fma(-lik, L[j * str + k], L[rb + j]);\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    // Two-sided reduction: W = L^{-1} (R / r_sc) into Q (thread sid solves column sid)\n"
    "    if (sid < N) {\n"
    "        for (uint r = 0u; r < N; r++) {\n"
    "            float s = 0.5f * (R_in[r * N + sid] / r_sc) + 0.5f * (R_in[sid * N + r] / r_sc);\n"
    "            uint rb = r * str;\n"
    "            for (uint j = 0u; j < r; j++) {\n"
    "                s = fma(-L[rb + j], Q[j * str + sid], s);\n"
    "            }\n"
    "            Q[rb + sid] = s / L[rb + r];\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // A_std = W L^{-T} into A (thread sid solves row sid directly, zero local arrays)\n"
    "    if (sid < N) {\n"
    "        uint rb = sid * str;\n"
    "        for (uint c = 0u; c < N; c++) {\n"
    "            float s = Q[rb + c];\n"
    "            uint cb = c * str;\n"
    "            for (uint j = 0u; j < c; j++) {\n"
    "                s = fma(-A[rb + j], L[cb + j], s);\n"
    "            }\n"
    "            A[rb + c] = s / L[cb + c];\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Symmetrize lower triangle of A in-place (tred2 only reads lower triangle)\n"
    "    if (sid < N) {\n"
    "        uint rb = sid * str;\n"
    "        for (uint c = 0u; c < sid; c++) {\n"
    "            A[rb + c] = 0.5f * (A[rb + c] + A[c * str + sid]);\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Parallel Householder tridiagonalization (tred2) in float32 FMA\n"
    "    for (uint i = N - 1u; i >= 1u; i--) {\n"
    "        float sc_v = (sid < i) ? fabs(A[i * str + sid]) : 0.0f;\n"
    "        float scale = simd_sum(sc_v);\n"
    "        float h = 0.0f;\n"
    "        if (i > 1u && scale > 0.0f) {\n"
    "            float u_k = 0.0f;\n"
    "            if (sid < i) {\n"
    "                u_k = A[i * str + sid] / scale;\n"
    "                A[i * str + sid] = u_k;\n"
    "            }\n"
    "            h = simd_sum(u_k * u_k);\n"
    "            float f = simd_broadcast(u_k, i - 1u);\n"
    "            float g = (f >= 0.0f) ? -sqrt(h) : sqrt(h);\n"
    "            if (sid == 0u) e_arr[i] = scale * g;\n"
    "            h -= f * g;\n"
    "            if (sid == i - 1u) A[i * str + sid] = f - g;\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float ej = 0.0f, uj = 0.0f;\n"
    "            if (sid < i) {\n"
    "                uj = A[i * str + sid];\n"
    "                A[sid * str + i] = uj / h;\n"
    "                float gv = 0.0f;\n"
    "                uint ib = i * str;\n"
    "                for (uint k = 0u; k < i; k++) {\n"
    "                    uint r_m = sid >= k ? sid : k, c_m = sid >= k ? k : sid;\n"
    "                    gv = fma(A[r_m * str + c_m], A[ib + k], gv);\n"
    "                }\n"
    "                ej = gv / h;\n"
    "            }\n"
    "            float fv = simd_sum(ej * uj);\n"
    "            float hh = fv / (h + h);\n"
    "            if (sid < i) {\n"
    "                ej = fma(-hh, uj, ej);\n"
    "                e_arr[sid] = ej;\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (sid < i) {\n"
    "                uint rb = sid * str, ib = i * str;\n"
    "                for (uint k = 0u; k <= sid; k++) {\n"
    "                    A[rb + k] = fma(-uj, e_arr[k], fma(-ej, A[ib + k], A[rb + k]));\n"
    "                }\n"
    "            }\n"
    "        } else if (sid == 0u) {\n"
    "            e_arr[i] = A[i * str + (i - 1u)];\n"
    "        }\n"
    "        if (sid == 0u) d_arr[i] = h;\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (sid == 0u) { d_arr[0] = 0.0f; e_arr[0] = 0.0f; }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Accumulate orthogonal Q in float32 FMA\n"
    "    for (uint i = 0u; i < N; i++) {\n"
    "        float di = d_arr[i];\n"
    "        if (di != 0.0f) {\n"
    "            if (sid < i) {\n"
    "                float g = 0.0f;\n"
    "                uint ib = i * str;\n"
    "                for (uint k = 0u; k < i; k++) g = fma(A[ib + k], Q[k * str + sid], g);\n"
    "                for (uint k = 0u; k < i; k++) Q[k * str + sid] = fma(-g, A[k * str + i], Q[k * str + sid]);\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sid == 0u) { d_arr[i] = A[i * str + i]; Q[i * str + i] = 1.0f; }\n"
    "        if (sid < i) { Q[i * str + sid] = 0.0f; Q[sid * str + i] = 0.0f; }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    // Parallel Wilkinson-shift implicit symmetric tridiagonal QR in hardware float32!\n"
    "    float e_next = (sid + 1u < N) ? e_arr[sid + 1u] : 0.0f;\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sid < N) e_arr[sid] = e_next;\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    for (uint l = 0u; l < N; l++) {\n"
    "        uint iter = 0u;\n"
    "        while (true) {\n"
    "            uint m = l;\n"
    "            for (; m + 1u < N; m++) {\n"
    "                float dd = fabs(d_arr[m]) + fabs(d_arr[m + 1u]);\n"
    "                if (fabs(e_arr[m]) <= 1.2e-7f * dd) break;\n"
    "            }\n"
    "            if (m == l) break;\n"
    "            if (++iter > 60u) {\n"
    "                if (sid == 0u) st_set(st, ST_RANGE);\n"
    "                return;\n"
    "            }\n"
    "            float el = e_arr[l], dl = d_arr[l];\n"
    "            float g = (d_arr[l + 1u] - dl) / (2.0f * el);\n"
    "            float r = safe_hypot_f32(g, 1.0f);\n"
    "            g = d_arr[m] - dl + el / (g + (g >= 0.0f ? r : -r));\n"
    "            float sv = 1.0f, cv = 1.0f, pv = 0.0f;\n"
    "            for (uint i = m; i-- > l;) {\n"
    "                float ei = e_arr[i];\n"
    "                float f = sv * ei;\n"
    "                float bv = cv * ei;\n"
    "                r = safe_hypot_f32(f, g);\n"
    "                if (sid == 0u) e_arr[i + 1u] = r;\n"
    "                if (r == 0.0f) {\n"
    "                    if (sid == 0u) { d_arr[i + 1u] -= pv; e_arr[m] = 0.0f; }\n"
    "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    break;\n"
    "                }\n"
    "                sv = f / r; cv = g / r;\n"
    "                g = d_arr[i + 1u] - pv;\n"
    "                r = fma(d_arr[i] - g, sv, 2.0f * cv * bv);\n"
    "                pv = sv * r;\n"
    "                if (sid == 0u) d_arr[i + 1u] = g + pv;\n"
    "                g = fma(cv, r, -bv);\n"
    "                if (sid < N) {\n"
    "                    uint qb = sid * str + i;\n"
    "                    float q0 = Q[qb], q1 = Q[qb + 1u];\n"
    "                    Q[qb + 1u] = fma(sv, q0, cv * q1);\n"
    "                    Q[qb]      = fma(cv, q0, -sv * q1);\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            if (sid == 0u) { d_arr[l] -= pv; e_arr[l] = g; e_arr[m] = 0.0f; }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    float max_d = simd_max(sid < N ? fabs(d_arr[sid]) : 0.0f);\n"
    "    if (sid < N) {\n"
    "        float dv = d_arr[sid];\n"
    "        float plam, mup;\n"
    "        if (is_geo) {\n"
    "            if (r_sc >= s_sc) {\n"
    "                float sr = s_sc / r_sc;\n"
    "                mup = (sr > 0.0f) ? (dv / sr) : ((dv * r_sc) / s_sc);\n"
    "                plam = (fabs(dv) > 1e-11f * fmax(max_d, 1e-30f)) ? (sr / dv) : 0.0f;\n"
    "            } else {\n"
    "                float rs = r_sc / s_sc;\n"
    "                mup = dv * rs;\n"
    "                plam = (fabs(dv) > 1e-11f * fmax(max_d, 1e-30f))\n"
    "                           ? ((rs > 0.0f) ? ((1.0f / dv) / rs) : ((s_sc / dv) / r_sc))\n"
    "                           : 0.0f;\n"
    "            }\n"
    "        } else {\n"
    "            if (r_sc >= s_sc) {\n"
    "                float sr = s_sc / r_sc;\n"
    "                plam = (sr > 0.0f) ? (dv / sr) : ((dv * r_sc) / s_sc);\n"
    "            } else {\n"
    "                plam = dv * (r_sc / s_sc);\n"
    "            }\n"
    "            mup = 1.0f;\n"
    "        }\n"
    "        e_arr[sid] = plam; mu_arr[sid] = mup;\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    if (sid == 0u) {\n"
    "        for (uint i = 0u; i < N; i++) s_ord[i] = i;\n"
    "        for (uint i = 0u; i < N; i++) {\n"
    "            uint best = i;\n"
    "            for (uint j = i + 1u; j < N; j++) {\n"
    "                uint oi = s_ord[best], oj = s_ord[j];\n"
    "                float li = e_arr[oi], lj = e_arr[oj];\n"
    "                bool sw = false;\n"
    "                if (is_geo) {\n"
    "                    bool pi = li > 0.0f, pj = lj > 0.0f;\n"
    "                    if (pj && !pi) sw = true;\n"
    "                    else if (pi == pj && lj < li) sw = true;\n"
    "                } else if (lj < li) sw = true;\n"
    "                if (sw) best = j;\n"
    "            }\n"
    "            uint tmp = s_ord[i]; s_ord[i] = s_ord[best]; s_ord[best] = tmp;\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    bool has_modes = (p.mask & 1u) != 0u, has_res = (p.mask & 2u) != 0u;\n"
    "    float inv_sq_s = 1.0f / sqrt(s_sc);\n"
    "\n"
    "    // 32-thread parallel in-place back-solve L^T Phi = Q / sqrt(s_sc) (1 barrier!)\n"
    "    if ((has_modes || has_res) && sid < N) {\n"
    "        for (uint i = N; i-- > 0u;) {\n"
    "            float s = Q[i * str + sid] * inv_sq_s;\n"
    "            for (uint j = i + 1u; j < N; j++) {\n"
    "                s = fma(-L[j * str + i], Q[j * str + sid], s);\n"
    "            }\n"
    "            Q[i * str + sid] = s / L[i * str + i];\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    float ke_sc = is_geo ? s_sc : r_sc, kg_sc = is_geo ? r_sc : s_sc;\n"
    "    float ke_n = 0.0f, kg_n = 0.0f;\n"
    "    if (has_res) {\n"
    "        float k1 = 0.0f, k2 = 0.0f;\n"
    "        for (uint i = sid; i < n2; i += 32u) {\n"
    "            float a = ke_all[b * n2 + i] / ke_sc, g = kg_all[b * n2 + i] / kg_sc;\n"
    "            k1 = fma(a, a, k1); k2 = fma(g, g, k2);\n"
    "        }\n"
    "        ke_n = sqrt(simd_sum(k1)); kg_n = sqrt(simd_sum(k2));\n"
    "    }\n"
    "\n"
    "    uint bad_out = 0u;\n"
    "    for (uint m = 0u; m < Nm; m++) {\n"
    "        uint idx = s_ord[m];\n"
    "        float lf = e_arr[idx], mu_m = mu_arr[idx];\n"
    "        if (!isfinite(lf)) { if (sid == 0u) st_set(st, ST_RANGE); return; }\n"
    "        if (sid == 0u) lam_all[b * Nm + m] = lf;\n"
    "        if (has_modes || has_res) {\n"
    "            float ph = (sid < N) ? Q[sid * str + idx] : 0.0f;\n"
    "            if (is_geo && fabs(mu_m) > 0.0f) ph /= sqrt(fabs(mu_m));\n"
    "            float am = (sid < N) ? fabs(ph) : -1.0f;\n"
    "            float mx_a = simd_max(am);\n"
    "            uint cand = (sid < N && am == mx_a) ? sid : 64u;\n"
    "            uint imax = simd_min(cand);\n"
    "            float sgn_v = simd_broadcast(ph, imax) < 0.0f ? -1.0f : 1.0f;\n"
    "            ph *= sgn_v;\n"
    "            if (sid < N) {\n"
    "                if (!isfinite(ph)) bad_out = 1u;\n"
    "                d_arr[sid] = (mx_a > 0.0f && isfinite(mx_a)) ? (ph / mx_a) : 0.0f;\n"
    "                if (has_modes) modes_all[(b * Nm + m) * N + sid] = ph;\n"
    "            }\n"
    "            if (has_res) {\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                float r2_l = 0.0f, p2_l = 0.0f;\n"
    "                float c_b = lf * kg_sc;\n"
    "                float wa = 1.0f, wb = 0.0f;\n"
    "                if (isfinite(c_b)) {\n"
    "                    float mab = fmax(ke_sc, fabs(c_b));\n"
    "                    wa = ke_sc / mab; wb = c_b / mab;\n"
    "                } else {\n"
    "                    wa = (ke_sc / kg_sc) / fabs(lf); wb = lf >= 0.0f ? 1.0f : -1.0f;\n"
    "                }\n"
    "                if (sid < N) {\n"
    "                    float ai = 0.0f, bi = 0.0f;\n"
    "                    for (uint j = 0u; j < N; j++) {\n"
    "                        ai = fma(ke_all[b * n2 + sid * N + j] / ke_sc, d_arr[j], ai);\n"
    "                        bi = fma(kg_all[b * n2 + sid * N + j] / kg_sc, d_arr[j], bi);\n"
    "                    }\n"
    "                    float ri = wa * ai - wb * bi;\n"
    "                    r2_l = ri * ri; p2_l = d_arr[sid] * d_arr[sid];\n"
    "                }\n"
    "                float r2 = simd_sum(r2_l), p2 = simd_sum(p2_l);\n"
    "                if (sid == 0u) {\n"
    "                    float den = (fabs(wa) * ke_n + fabs(wb) * kg_n) * sqrt(fmax(p2, 1e-30f));\n"
    "                    resid_all[b * Nm + m] = (den > 0.0f && isfinite(r2)) ? (sqrt(r2) / den) : 0.0f;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (simd_max(bad_out) != 0u && sid == 0u) st_set(st, ST_RANGE);\n"
    "}\n"
    "\n"
    "// General buckling eigensolver for 33 <= N <= 64 (1 64-thread TG per case, device scratch).\n"
    "kernel void k_buck_tg64(device const float *ke_all [[buffer(0)]],\n"
    "                        device const float *kg_all [[buffer(1)]],\n"
    "                        device float *lam_all [[buffer(2)]],\n"
    "                        device float *modes_all [[buffer(3)]],\n"
    "                        device float *resid_all [[buffer(4)]],\n"
    "                        device float *scr_all [[buffer(5)]],\n"
    "                        device MechStat *st [[buffer(6)]],\n"
    "                        constant MechBuckP &p [[buffer(7)]],\n"
    "                        uint tg_id [[threadgroup_position_in_grid]],\n"
    "                        uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint b = p.b_start + tg_id;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint N = p.N, Nm = p.Nm, n2 = N * N;\n"
    "    bool is_geo = (p.mode == 0u);\n"
    "    device const float *S_in = (is_geo ? ke_all : kg_all) + b * n2;\n"
    "    device const float *R_in = (is_geo ? kg_all : ke_all) + b * n2;\n"
    "    // Per-TG scratch: Ahi[n2], Alo[n2], L[n2], Q[n2]\n"
    "    device float *Ahi = scr_all + tg_id * (4u * n2);\n"
    "    device float *Alo = Ahi + n2;\n"
    "    device float *L   = Alo + n2;\n"
    "    device float *Q   = L + n2;\n"
    "\n"
    "    threadgroup float dhi[64], dlo[64], ehi[64], elo[64], sg_r[4];\n"
    "    threadgroup uint s_bad[1], s_ord[64];\n"
    "    if (tid == 0u) s_bad[0] = 0u;\n"
    "    float ssl = 0.0f, rsl = 0.0f;\n"
    "    for (uint i = tid; i < n2; i += 64u) {\n"
    "        ssl = fmax(ssl, fabs(S_in[i])); rsl = fmax(rsl, fabs(R_in[i]));\n"
    "    }\n"
    "    ssl = simd_max(ssl); rsl = simd_max(rsl);\n"
    "    if ((tid & 31u) == 0u) { sg_r[tid >> 5] = ssl; sg_r[2u + (tid >> 5)] = rsl; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float s_sc = fmax(sg_r[0], sg_r[1]), r_sc = fmax(sg_r[2], sg_r[3]);\n"
    "    if (!(s_sc > 0.0f) || !isfinite(s_sc)) {\n"
    "        if (tid == 0u) st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "    if (r_sc == 0.0f) r_sc = 1.0f;\n"
    "    for (uint r = 0u; r < N; r++) {\n"
    "        if (tid < N) {\n"
    "            float v = 0.5f * (S_in[r * N + tid] / s_sc) + 0.5f * (S_in[tid * N + r] / s_sc);\n"
    "            Ahi[r * N + tid] = v; Alo[r * N + tid] = 0.0f;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Cholesky in df2\n"
    "    for (uint k = 0u; k < N; k++) {\n"
    "        if (tid == 0u) {\n"
    "            df2 piv = {Ahi[k * N + k], Alo[k * N + k]};\n"
    "            if (!(piv.hi > 1e-12f) || !isfinite(piv.hi)) s_bad[0] = 1u;\n"
    "            else { df2 lkk = df_sqrt(piv); Ahi[k * N + k] = lkk.hi; Alo[k * N + k] = lkk.lo; }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        if (s_bad[0] != 0u) { if (tid == 0u) st_set(st, ST_RANGE); return; }\n"
    "        df2 lkk = {Ahi[k * N + k], Alo[k * N + k]};\n"
    "        if (tid > k && tid < N) {\n"
    "            df2 lik = df_div({Ahi[tid * N + k], Alo[tid * N + k]}, lkk);\n"
    "            Ahi[tid * N + k] = lik.hi; Alo[tid * N + k] = lik.lo;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        if (tid > k && tid < N) {\n"
    "            df2 lik = {Ahi[tid * N + k], Alo[tid * N + k]};\n"
    "            for (uint j = k + 1u; j <= tid; j++) {\n"
    "                df2 c = df_sub({Ahi[tid * N + j], Alo[tid * N + j]}, df_mul(lik, {Ahi[j * N + k], Alo[j * N + k]}));\n"
    "                Ahi[tid * N + j] = c.hi; Alo[tid * N + j] = c.lo;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint i = tid; i < n2; i += 64u) L[i] = Ahi[i];\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Two-sided reduction\n"
    "    if (tid < N) {\n"
    "        for (uint r = 0u; r < N; r++) {\n"
    "            df2 s = df_make(0.5f * (R_in[r * N + tid] / r_sc) + 0.5f * (R_in[tid * N + r] / r_sc));\n"
    "            for (uint j = 0u; j < r; j++) s = df_sub(s, df_mul({Ahi[r * N + j], Alo[r * N + j]}, df_make(Q[j * N + tid])));\n"
    "            df2 w = df_div(s, {Ahi[r * N + r], Alo[r * N + r]});\n"
    "            Q[r * N + tid] = w.hi;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    if (tid < N) {\n"
    "        for (uint c = 0u; c < N; c++) {\n"
    "            df2 s = df_make(Q[tid * N + c]);\n"
    "            for (uint j = 0u; j < c; j++) s = df_sub(s, df_mul(df_make(Q[tid * N + j]), {Ahi[c * N + j], Alo[c * N + j]}));\n"
    "            df2 v = df_div(s, {Ahi[c * N + c], Alo[c * N + c]});\n"
    "            Q[tid * N + c] = v.hi;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    for (uint r = 0u; r < N; r++) {\n"
    "        if (tid < N) {\n"
    "            float v = 0.5f * (Q[r * N + tid] + Q[tid * N + r]);\n"
    "            Ahi[r * N + tid] = v; Alo[r * N + tid] = 0.0f;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Householder tred2 in df2\n"
    "    for (uint i = N - 1u; i >= 1u; i--) {\n"
    "        float sc_l = simd_sum(tid < i ? fabs(Ahi[i * N + tid]) : 0.0f);\n"
    "        if ((tid & 31u) == 0u) sg_r[tid >> 5] = sc_l;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float scale = sg_r[0] + sg_r[1];\n"
    "        df2 h = {0.0f, 0.0f};\n"
    "        if (i > 1u && scale > 0.0f) {\n"
    "            df2 uk = {0.0f, 0.0f};\n"
    "            if (tid < i) {\n"
    "                uk = df_div({Ahi[i * N + tid], Alo[i * N + tid]}, df_make(scale));\n"
    "                Ahi[i * N + tid] = uk.hi; Alo[i * N + tid] = uk.lo;\n"
    "            }\n"
    "            df2 hl = df_simd_sum(df_mul(uk, uk));\n"
    "            if ((tid & 31u) == 0u) { sg_r[tid >> 5] = hl.hi; sg_r[2u + (tid >> 5)] = hl.lo; }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            h = df_add({sg_r[0], sg_r[2]}, {sg_r[1], sg_r[3]});\n"
    "            df2 f = {Ahi[i * N + (i - 1u)], Alo[i * N + (i - 1u)]};\n"
    "            df2 g = df_sqrt(h); if (f.hi >= 0.0f) g = df_neg(g);\n"
    "            if (tid == 0u) { df2 ei = df_mul(df_make(scale), g); ehi[i] = ei.hi; elo[i] = ei.lo; }\n"
    "            h = df_sub(h, df_mul(f, g));\n"
    "            if (tid == i - 1u) { df2 fg = df_sub(f, g); Ahi[i * N + tid] = fg.hi; Alo[i * N + tid] = fg.lo; }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            df2 ej = {0.0f, 0.0f}, uj = {0.0f, 0.0f};\n"
    "            if (tid < i) {\n"
    "                uj = {Ahi[i * N + tid], Alo[i * N + tid]};\n"
    "                df2 uh = df_div(uj, h);\n"
    "                Ahi[tid * N + i] = uh.hi; Alo[tid * N + i] = uh.lo;\n"
    "                df2 gv = {0.0f, 0.0f};\n"
    "                for (uint k = 0u; k < i; k++) {\n"
    "                    uint rm = tid >= k ? tid : k, cm = tid >= k ? k : tid;\n"
    "                    gv = df_add(gv, df_mul({Ahi[rm * N + cm], Alo[rm * N + cm]}, {Ahi[i * N + k], Alo[i * N + k]}));\n"
    "                }\n"
    "                ej = df_div(gv, h);\n"
    "            }\n"
    "            df2 fl = df_simd_sum(df_mul(ej, uj));\n"
    "            if ((tid & 31u) == 0u) { sg_r[tid >> 5] = fl.hi; sg_r[2u + (tid >> 5)] = fl.lo; }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            df2 hh = df_div(df_add({sg_r[0], sg_r[2]}, {sg_r[1], sg_r[3]}), df_add(h, h));\n"
    "            if (tid < i) { ej = df_sub(ej, df_mul(hh, uj)); ehi[tid] = ej.hi; elo[tid] = ej.lo; }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            if (tid < i) {\n"
    "                for (uint k = 0u; k <= tid; k++) {\n"
    "                    df2 c = df_sub({Ahi[tid * N + k], Alo[tid * N + k]},\n"
    "                                   df_add(df_mul(uj, {ehi[k], elo[k]}), df_mul(ej, {Ahi[i * N + k], Alo[i * N + k]})));\n"
    "                    Ahi[tid * N + k] = c.hi; Alo[tid * N + k] = c.lo;\n"
    "                }\n"
    "            }\n"
    "        } else if (tid == 0u) {\n"
    "            ehi[i] = Ahi[i * N + (i - 1u)]; elo[i] = Alo[i * N + (i - 1u)];\n"
    "        }\n"
    "        if (tid == 0u) { dhi[i] = h.hi; dlo[i] = h.lo; }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) { dhi[0] = 0.0f; dlo[0] = 0.0f; ehi[0] = 0.0f; elo[0] = 0.0f; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    for (uint i = 0u; i < N; i++) {\n"
    "        if (dhi[i] != 0.0f && tid < i) {\n"
    "            df2 g = {0.0f, 0.0f};\n"
    "            for (uint k = 0u; k < i; k++) g = df_add(g, df_mul({Ahi[i * N + k], Alo[i * N + k]}, df_make(Q[k * N + tid])));\n"
    "            for (uint k = 0u; k < i; k++) Q[k * N + tid] = df_sub(df_make(Q[k * N + tid]), df_mul(g, {Ahi[k * N + i], Alo[k * N + i]})).hi;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) { dhi[i] = Ahi[i * N + i]; dlo[i] = Alo[i * N + i]; Q[i * N + i] = 1.0f; }\n"
    "        if (tid < i) { Q[i * N + tid] = 0.0f; Q[tid * N + i] = 0.0f; }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    float en_hi = (tid + 1u < N) ? ehi[tid + 1u] : 0.0f;\n"
    "    float en_lo = (tid + 1u < N) ? elo[tid + 1u] : 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid < N) { ehi[tid] = en_hi; elo[tid] = en_lo; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    for (uint l = 0u; l < N; l++) {\n"
    "        uint iter = 0u;\n"
    "        while (true) {\n"
    "            uint m = l;\n"
    "            for (; m + 1u < N; m++) {\n"
    "                if (fabs(ehi[m]) <= 1e-12f * (fabs(dhi[m]) + fabs(dhi[m + 1u]))) break;\n"
    "            }\n"
    "            if (m == l) break;\n"
    "            if (++iter > 60u) { if (tid == 0u) st_set(st, ST_RANGE); return; }\n"
    "            df2 g = df_div(df_sub({dhi[l + 1u], dlo[l + 1u]}, {dhi[l], dlo[l]}), df_mul(df_make(2.0f), {ehi[l], elo[l]}));\n"
    "            df2 r = df_hypot(g, df_make(1.0f));\n"
    "            g = df_add(df_sub({dhi[m], dlo[m]}, {dhi[l], dlo[l]}), df_div({ehi[l], elo[l]}, g.hi >= 0.0f ? df_add(g, r) : df_sub(g, r)));\n"
    "            df2 sv = {1.0f, 0.0f}, cv = {1.0f, 0.0f}, pv = {0.0f, 0.0f};\n"
    "            for (uint i = m; i-- > l;) {\n"
    "                df2 f = df_mul(sv, {ehi[i], elo[i]}), bv = df_mul(cv, {ehi[i], elo[i]});\n"
    "                r = df_hypot(f, g);\n"
    "                if (tid == 0u) { ehi[i + 1u] = r.hi; elo[i + 1u] = r.lo; }\n"
    "                if (r.hi == 0.0f) {\n"
    "                    if (tid == 0u) {\n"
    "                        df2 dp = df_sub({dhi[i + 1u], dlo[i + 1u]}, pv);\n"
    "                        dhi[i + 1u] = dp.hi; dlo[i + 1u] = dp.lo; ehi[m] = 0.0f; elo[m] = 0.0f;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    break;\n"
    "                }\n"
    "                sv = df_div(f, r); cv = df_div(g, r);\n"
    "                g = df_sub({dhi[i + 1u], dlo[i + 1u]}, pv);\n"
    "                r = df_add(df_mul(df_sub({dhi[i], dlo[i]}, g), sv), df_mul(df_mul(df_make(2.0f), cv), bv));\n"
    "                pv = df_mul(sv, r);\n"
    "                if (tid == 0u) { df2 gp = df_add(g, pv); dhi[i + 1u] = gp.hi; dlo[i + 1u] = gp.lo; }\n"
    "                g = df_sub(df_mul(cv, r), bv);\n"
    "                if (tid < N) {\n"
    "                    float q0 = Q[tid * N + i], q1 = Q[tid * N + i + 1u];\n"
    "                    Q[tid * N + i + 1u] = sv.hi * q0 + cv.hi * q1;\n"
    "                    Q[tid * N + i] = cv.hi * q0 - sv.hi * q1;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            if (tid == 0u) {\n"
    "                df2 dl = df_sub({dhi[l], dlo[l]}, pv);\n"
    "                dhi[l] = dl.hi; dlo[l] = dl.lo; ehi[l] = g.hi; elo[l] = g.lo;\n"
    "                ehi[m] = 0.0f; elo[m] = 0.0f;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    float md_l = simd_max(tid < N ? fabs(dhi[tid]) : 0.0f);\n"
    "    if ((tid & 31u) == 0u) sg_r[tid >> 5] = md_l;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float max_d = fmax(sg_r[0], sg_r[1]);\n"
    "    if (tid < N) {\n"
    "        float dv = dhi[tid] + dlo[tid];\n"
    "        if (is_geo) {\n"
    "            float mp, pl;\n"
    "            if (r_sc >= s_sc) {\n"
    "                float sr = s_sc / r_sc;\n"
    "                mp = (sr > 0.0f) ? (dv / sr) : ((dv * r_sc) / s_sc);\n"
    "                pl = (fabs(dv) > 1e-11f * fmax(max_d, 1e-30f)) ? (sr / dv) : 0.0f;\n"
    "            } else {\n"
    "                float rs = r_sc / s_sc;\n"
    "                mp = dv * rs;\n"
    "                pl = (fabs(dv) > 1e-11f * fmax(max_d, 1e-30f))\n"
    "                         ? ((rs > 0.0f) ? ((1.0f / dv) / rs) : ((s_sc / dv) / r_sc))\n"
    "                         : 0.0f;\n"
    "            }\n"
    "            ehi[tid] = pl; elo[tid] = mp;\n"
    "        } else {\n"
    "            if (r_sc >= s_sc) {\n"
    "                float sr = s_sc / r_sc;\n"
    "                ehi[tid] = (sr > 0.0f) ? (dv / sr) : ((dv * r_sc) / s_sc);\n"
    "            } else {\n"
    "                ehi[tid] = dv * (r_sc / s_sc);\n"
    "            }\n"
    "            elo[tid] = 1.0f;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        for (uint i = 0u; i < N; i++) s_ord[i] = i;\n"
    "        for (uint i = 0u; i < N; i++) {\n"
    "            uint best = i;\n"
    "            for (uint j = i + 1u; j < N; j++) {\n"
    "                uint oi = s_ord[best], oj = s_ord[j];\n"
    "                float li = ehi[oi], lj = ehi[oj];\n"
    "                bool sw = is_geo ? ((lj > 0.0f && !(li > 0.0f)) || ((lj > 0.0f) == (li > 0.0f) && lj < li)) : (lj < li);\n"
    "                if (sw) best = j;\n"
    "            }\n"
    "            uint t = s_ord[i]; s_ord[i] = s_ord[best]; s_ord[best] = t;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    bool has_modes = (p.mask & 1u) != 0u, has_res = (p.mask & 2u) != 0u;\n"
    "    float ke_sc = is_geo ? s_sc : r_sc, kg_sc = is_geo ? r_sc : s_sc;\n"
    "    float ke_n = 0.0f, kg_n = 0.0f;\n"
    "    if (has_res) {\n"
    "        float k1 = 0.0f, k2 = 0.0f;\n"
    "        for (uint i = tid; i < n2; i += 64u) {\n"
    "            float a = ke_all[b * n2 + i] / ke_sc, g = kg_all[b * n2 + i] / kg_sc;\n"
    "            k1 = fma(a, a, k1); k2 = fma(g, g, k2);\n"
    "        }\n"
    "        k1 = simd_sum(k1); k2 = simd_sum(k2);\n"
    "        if ((tid & 31u) == 0u) { sg_r[tid >> 5] = k1; sg_r[2u + (tid >> 5)] = k2; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        ke_n = sqrt(sg_r[0] + sg_r[1]); kg_n = sqrt(sg_r[2] + sg_r[3]);\n"
    "    }\n"
    "    float inv_sq_s = 1.0f / sqrt(s_sc);\n"
    "    for (uint m = 0u; m < Nm; m++) {\n"
    "        uint idx = s_ord[m];\n"
    "        float lf = ehi[idx], mu_m = elo[idx];\n"
    "        if (!isfinite(lf)) { if (tid == 0u) st_set(st, ST_RANGE); return; }\n"
    "        if (tid == 0u) lam_all[b * Nm + m] = lf;\n"
    "        if (has_modes || has_res) {\n"
    "            if (tid < N) dhi[tid] = Q[tid * N + idx] * inv_sq_s;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint i = N; i-- > 0u;) {\n"
    "                float acc = simd_sum((tid > i && tid < N) ? (L[tid * N + i] * dhi[tid]) : 0.0f);\n"
    "                if ((tid & 31u) == 0u) sg_r[tid >> 5] = acc;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                if (tid == 0u) dhi[i] = (dhi[i] - (sg_r[0] + sg_r[1])) / L[i * N + i];\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            if (tid == 0u) {\n"
    "                float sc_n = (is_geo && fabs(mu_m) > 0.0f) ? (1.0f / sqrt(fabs(mu_m))) : 1.0f;\n"
    "                uint imax = 0u;\n"
    "                for (uint i = 0u; i < N; i++) { dhi[i] *= sc_n; if (fabs(dhi[i]) > fabs(dhi[imax])) imax = i; }\n"
    "                if (dhi[imax] < 0.0f) for (uint i = 0u; i < N; i++) dhi[i] = -dhi[i];\n"
    "                float mx_p = fabs(dhi[imax]);\n"
    "                for (uint i = 0u; i < N; i++) dlo[i] = (mx_p > 0.0f && isfinite(mx_p)) ? (dhi[i] / mx_p) : 0.0f;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid < N) {\n"
    "                if (!isfinite(dhi[tid])) st_set(st, ST_RANGE);\n"
    "                if (has_modes) modes_all[(b * Nm + m) * N + tid] = dhi[tid];\n"
    "            }\n"
    "            if (has_res) {\n"
    "                float r2l = 0.0f, p2l = 0.0f;\n"
    "                float c_b = lf * kg_sc;\n"
    "                float wa = 1.0f, wb = 0.0f;\n"
    "                if (isfinite(c_b)) {\n"
    "                    float mab = fmax(ke_sc, fabs(c_b));\n"
    "                    wa = ke_sc / mab; wb = c_b / mab;\n"
    "                } else {\n"
    "                    wa = (ke_sc / kg_sc) / fabs(lf); wb = lf >= 0.0f ? 1.0f : -1.0f;\n"
    "                }\n"
    "                if (tid < N) {\n"
    "                    float ai = 0.0f, bi = 0.0f;\n"
    "                    for (uint j = 0u; j < N; j++) {\n"
    "                        ai = fma(ke_all[b * n2 + tid * N + j] / ke_sc, dlo[j], ai);\n"
    "                        bi = fma(kg_all[b * n2 + tid * N + j] / kg_sc, dlo[j], bi);\n"
    "                    }\n"
    "                    float ri = wa * ai - wb * bi; r2l = ri * ri; p2l = dlo[tid] * dlo[tid];\n"
    "                }\n"
    "                r2l = simd_sum(r2l); p2l = simd_sum(p2l);\n"
    "                if ((tid & 31u) == 0u) { sg_r[tid >> 5] = r2l; sg_r[2u + (tid >> 5)] = p2l; }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                if (tid == 0u) {\n"
    "                    float den = (fabs(wa) * ke_n + fabs(wb) * kg_n) * sqrt(fmax(sg_r[2] + sg_r[3], 1e-30f));\n"
    "                    float r2t = sg_r[0] + sg_r[1];\n"
    "                    resid_all[b * Nm + m] = (den > 0.0f && isfinite(r2t)) ? (sqrt(r2t) / den) : 0.0f;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// MSL Part 3: Pillar 5 (topopt) & Pillar 6 (resp_spec)
// ---------------------------------------------------------------------------

static const char *const k_mech_msl_part3 =
    "// -----------------------------------------------------------------------\n"
    "// Pillar 5: Single-CB 2D/3D SIMP Topology Optimization Engine\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void k_top_init(device const uint *bcm [[buffer(0)]],\n"
    "                       device const float *loads [[buffer(1)]],\n"
    "                       device const float *rho_in [[buffer(2)]],\n"
    "                       device float *rho_out [[buffer(3)]],\n"
    "                       device float *u_buf [[buffer(4)]],\n"
    "                       device float2 *part [[buffer(5)]],\n"
    "                       device MechStat *st [[buffer(6)]],\n"
    "                       constant MechTopP &p [[buffer(7)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint tid [[thread_position_in_threadgroup]],\n"
    "                       uint tg_id [[threadgroup_position_in_grid]],\n"
    "                       uint gsz [[threads_per_grid]]) {\n"
    "    uint flags = 0u;\n"
    "    df2 f2 = {0.0f, 0.0f};\n"
    "    for (uint i = gid; i < p.nd; i += gsz) {\n"
    "        float lv = loads[i];\n"
    "        uint bc = bcm[i];\n"
    "        if (!isfinite(lv)) flags |= ST_NONFIN;\n"
    "        if (bc > 1u) flags |= ST_RANGE;\n"
    "        u_buf[i] = 0.0f;\n"
    "        if (bc == 0u && isfinite(lv)) f2 = df_add(f2, df_tp(lv, lv));\n"
    "    }\n"
    "    bool has_ri = (p.mask & 4u) != 0u;\n"
    "    for (uint e = gid; e < p.ne; e += gsz) {\n"
    "        if (has_ri) {\n"
    "            float rv = rho_in[e];\n"
    "            if (!isfinite(rv)) flags |= ST_NONFIN;\n"
    "            else if (rv < p.rho_min || rv > 1.0f) flags |= ST_RANGE;\n"
    "            rho_out[e] = rv;\n"
    "        } else {\n"
    "            rho_out[e] = p.volfrac;\n"
    "        }\n"
    "    }\n"
    "    if (flags != 0u) st_set(st, flags);\n"
    "    f2 = df_simd_sum(f2);\n"
    "    threadgroup float sh[8], sl[8];\n"
    "    if ((tid & 31u) == 0u) { sh[tid >> 5] = f2.hi; sl[tid >> 5] = f2.lo; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        df2 tot = {0.0f, 0.0f};\n"
    "        for (uint s = 0u; s < 8u; s++) tot = df_add(tot, {sh[s], sl[s]});\n"
    "        part[tg_id] = float2(tot.hi, tot.lo);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_top_init_red(device const float2 *part [[buffer(0)]],\n"
    "                           device MechCgState *cg [[buffer(1)]],\n"
    "                           device MechStat *st [[buffer(2)]],\n"
    "                           constant MechTopP &p [[buffer(3)]],\n"
    "                           uint tid [[thread_position_in_threadgroup]]) {\n"
    "    df2 tot = {0.0f, 0.0f};\n"
    "    for (uint i = tid; i < p.n_tgs; i += 256u) {\n"
    "        float2 v = part[i]; tot = df_add(tot, {v.x, v.y});\n"
    "    }\n"
    "    tot = df_simd_sum(tot);\n"
    "    threadgroup float sh[8], sl[8];\n"
    "    if ((tid & 31u) == 0u) { sh[tid >> 5] = tot.hi; sl[tid >> 5] = tot.lo; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        df2 s = {0.0f, 0.0f};\n"
    "        for (uint k = 0u; k < 8u; k++) s = df_add(s, {sh[k], sl[k]});\n"
    "        cg->rhs2_hi = s.hi; cg->rhs2_lo = s.lo;\n"
    "        cg->tol2 = p.cg_tol * p.cg_tol * (s.hi + s.lo);\n"
    "        cg->iters_used = 0u; cg->last_comp = 0.0f;\n"
    "        if (!isfinite(s.hi)) st_set(st, ST_RANGE);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_top_emat(device const float *rho [[buffer(0)]],\n"
    "                       device float *e_mat [[buffer(1)]],\n"
    "                       device MechStat *st [[buffer(2)]],\n"
    "                       constant MechTopP &p [[buffer(3)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    if (gid >= p.ne) return;\n"
    "    float re = rho[gid];\n"
    "    float rp = (p.penal == 3.0f) ? (re * re * re) : pow(re, p.penal);\n"
    "    e_mat[gid] = p.emin + rp * p.de;\n"
    "}\n"
    "\n"
    "kernel void k_top_diag2d(device const uint *bcm [[buffer(0)]],\n"
    "                         device const float *e_mat [[buffer(1)]],\n"
    "                         device const float *k0 [[buffer(2)]],\n"
    "                         device float *diag [[buffer(3)]],\n"
    "                         device MechStat *st [[buffer(4)]],\n"
    "                         constant MechTopP &p [[buffer(5)]],\n"
    "                         uint2 gid [[thread_position_in_grid]],\n"
    "                         uint2 tid2 [[thread_position_in_threadgroup]]) {\n"
    "    uint tid = tid2.y * 16u + tid2.x;\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    if (gid.x >= p.nnx || gid.y >= p.nny) return;\n"
    "    const uint cn[4] = {2u, 3u, 1u, 0u};\n"
    "    const int exo[4] = {-1, 0, -1, 0}, eyo[4] = {-1, -1, 0, 0};\n"
    "    float d0 = 0.0f, d1 = 0.0f;\n"
    "    for (uint q = 0u; q < 4u; q++) {\n"
    "        int ex = int(gid.x) + exo[q], ey = int(gid.y) + eyo[q];\n"
    "        if (ex < 0 || ex >= int(p.nx) || ey < 0 || ey >= int(p.ny)) continue;\n"
    "        float ee = e_mat[uint(ey) * p.nx + uint(ex)];\n"
    "        uint r0 = 2u * cn[q], r1 = r0 + 1u;\n"
    "        d0 += ee * k0[r0 * 8u + r0];\n"
    "        d1 += ee * k0[r1 * 8u + r1];\n"
    "    }\n"
    "    uint nidx = gid.y * p.nnx + gid.x;\n"
    "    if (bcm[nidx] == 0u) {\n"
    "        if (!valid_pos(d0)) { st_set(st, ST_RANGE); diag[nidx] = 0.0f; }\n"
    "        else diag[nidx] = 1.0f / d0;\n"
    "    } else diag[nidx] = 0.0f;\n"
    "    if (bcm[p.nn + nidx] == 0u) {\n"
    "        if (!valid_pos(d1)) { st_set(st, ST_RANGE); diag[p.nn + nidx] = 0.0f; }\n"
    "        else diag[p.nn + nidx] = 1.0f / d1;\n"
    "    } else diag[p.nn + nidx] = 0.0f;\n"
    "}\n"
    "\n"
    "kernel void k_top_diag3d(device const uint *bcm [[buffer(0)]],\n"
    "                         device const float *e_mat [[buffer(1)]],\n"
    "                         device const float *k0 [[buffer(2)]],\n"
    "                         device float *diag [[buffer(3)]],\n"
    "                         device MechStat *st [[buffer(4)]],\n"
    "                         constant MechTopP &p [[buffer(5)]],\n"
    "                         uint gid [[thread_position_in_grid]],\n"
    "                         uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    if (gid >= p.nn) return;\n"
    "    uint ix = gid % p.nnx;\n"
    "    uint tmp = gid / p.nnx;\n"
    "    uint iy = tmp % p.nny, iz = tmp / p.nny;\n"
    "    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;\n"
    "    for (int dz = -1; dz <= 0; dz++) {\n"
    "        int ez = int(iz) + dz; if (ez < 0 || ez >= int(p.nz)) continue;\n"
    "        for (int dy = -1; dy <= 0; dy++) {\n"
    "            int ey = int(iy) + dy; if (ey < 0 || ey >= int(p.ny)) continue;\n"
    "            for (int dx = -1; dx <= 0; dx++) {\n"
    "                int ex = int(ix) + dx; if (ex < 0 || ex >= int(p.nx)) continue;\n"
    "                uint cn = uint((dz == -1 ? 4 : 0) + (dy == -1 ? 2 : 0) + (dx == -1 ? 1 : 0));\n"
    "                float ee = e_mat[(uint(ez) * p.ny + uint(ey)) * p.nx + uint(ex)];\n"
    "                uint r = 3u * cn;\n"
    "                d0 += ee * k0[r * 24u + r];\n"
    "                d1 += ee * k0[(r + 1u) * 24u + (r + 1u)];\n"
    "                d2 += ee * k0[(r + 2u) * 24u + (r + 2u)];\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (bcm[gid] == 0u) {\n"
    "        if (!valid_pos(d0)) { st_set(st, ST_RANGE); diag[gid] = 0.0f; }\n"
    "        else diag[gid] = 1.0f / d0;\n"
    "    } else diag[gid] = 0.0f;\n"
    "    if (bcm[p.nn + gid] == 0u) {\n"
    "        if (!valid_pos(d1)) { st_set(st, ST_RANGE); diag[p.nn + gid] = 0.0f; }\n"
    "        else diag[p.nn + gid] = 1.0f / d1;\n"
    "    } else diag[p.nn + gid] = 0.0f;\n"
    "    if (bcm[2u * p.nn + gid] == 0u) {\n"
    "        if (!valid_pos(d2)) { st_set(st, ST_RANGE); diag[2u * p.nn + gid] = 0.0f; }\n"
    "        else diag[2u * p.nn + gid] = 1.0f / d2;\n"
    "    } else diag[2u * p.nn + gid] = 0.0f;\n"
    "}\n"
    "\n"
    "// 2D 16x16 halo-tiled Q4 matrix-free Ap = K(rho) * x + optional x.Ap\n"
    "kernel void k_top_ap2d(device const uint *bcm [[buffer(0)]],\n"
    "                       device const float *e_mat [[buffer(1)]],\n"
    "                       device const float *k0 [[buffer(2)]],\n"
    "                       device const float *x [[buffer(3)]],\n"
    "                       device float *y [[buffer(4)]],\n"
    "                       device float2 *part [[buffer(5)]],\n"
    "                       device MechCgState *cg [[buffer(6)]],\n"
    "                       device MechStat *st [[buffer(7)]],\n"
    "                       constant MechTopP &p [[buffer(8)]],\n"
    "                       constant uint &mode_f [[buffer(9)]],\n"
    "                       uint2 gid [[thread_position_in_grid]],\n"
    "                       uint2 tid2 [[thread_position_in_threadgroup]],\n"
    "                       uint2 tg2 [[threadgroup_position_in_grid]],\n"
    "                       uint2 ntg2 [[threadgroups_per_grid]]) {\n"
    "    uint tid = tid2.y * 16u + tid2.x;\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || ((mode_f & 2u) != 0u && cg->converged != 0u)) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    threadgroup float su[18][18], sv[18][18], se[17][17], sk0[64];\n"
    "    if (tid < 64u) sk0[tid] = k0[tid];\n"
    "    int bx0 = int(tg2.x * 16u) - 1, by0 = int(tg2.y * 16u) - 1;\n"
    "    for (uint k = tid; k < 324u; k += 256u) {\n"
    "        uint ly = k / 18u, lx = k - ly * 18u;\n"
    "        int gx = bx0 + int(lx), gy = by0 + int(ly);\n"
    "        if (gx >= 0 && gx < int(p.nnx) && gy >= 0 && gy < int(p.nny)) {\n"
    "            uint idx = uint(gy) * p.nnx + uint(gx);\n"
    "            su[ly][lx] = x[idx]; sv[ly][lx] = x[p.nn + idx];\n"
    "        } else { su[ly][lx] = 0.0f; sv[ly][lx] = 0.0f; }\n"
    "    }\n"
    "    for (uint k = tid; k < 289u; k += 256u) {\n"
    "        uint ly = k / 17u, lx = k - ly * 17u;\n"
    "        int ex = bx0 + int(lx), ey = by0 + int(ly);\n"
    "        se[ly][lx] = (ex >= 0 && ex < int(p.nx) && ey >= 0 && ey < int(p.ny))\n"
    "                         ? e_mat[uint(ey) * p.nx + uint(ex)] : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    df2 dp = {0.0f, 0.0f};\n"
    "    if (gid.x < p.nnx && gid.y < p.nny) {\n"
    "        uint nidx = gid.y * p.nnx + gid.x;\n"
    "        uint f0 = bcm[nidx], f1 = bcm[p.nn + nidx];\n"
    "        float ou = 0.0f, ov = 0.0f;\n"
    "        uint lx = tid2.x + 1u, ly = tid2.y + 1u;\n"
    "        if (f0 == 0u || f1 == 0u) {\n"
    "            const uint c_node[4] = {2u, 3u, 1u, 0u};\n"
    "            const uint ex_l[4] = {lx - 1u, lx, lx - 1u, lx};\n"
    "            const uint ey_l[4] = {ly - 1u, ly - 1u, ly, ly};\n"
    "            const uint nx_l[4] = {0u, 1u, 1u, 0u}, ny_l[4] = {0u, 0u, 1u, 1u};\n"
    "            for (uint q = 0u; q < 4u; q++) {\n"
    "                float ee = se[ey_l[q]][ex_l[q]];\n"
    "                if (ee == 0.0f) continue;\n"
    "                uint r0 = 2u * c_node[q] * 8u, r1 = r0 + 8u;\n"
    "                float tu = 0.0f, tv = 0.0f;\n"
    "                for (uint b = 0u; b < 4u; b++) {\n"
    "                    float bu = su[ey_l[q] + ny_l[b]][ex_l[q] + nx_l[b]];\n"
    "                    float bv = sv[ey_l[q] + ny_l[b]][ex_l[q] + nx_l[b]];\n"
    "                    tu = fma(sk0[r0 + 2u * b], bu, fma(sk0[r0 + 2u * b + 1u], bv, tu));\n"
    "                    tv = fma(sk0[r1 + 2u * b], bu, fma(sk0[r1 + 2u * b + 1u], bv, tv));\n"
    "                }\n"
    "                ou = fma(ee, tu, ou); ov = fma(ee, tv, ov);\n"
    "            }\n"
    "        }\n"
    "        ou = f0 == 0u ? ou : 0.0f; ov = f1 == 0u ? ov : 0.0f;\n"
    "        y[nidx] = ou; y[p.nn + nidx] = ov;\n"
    "        if ((mode_f & 1u) != 0u) dp = df_add(df_tp(su[ly][lx], ou), df_tp(sv[ly][lx], ov));\n"
    "    }\n"
    "    if ((mode_f & 1u) != 0u) {\n"
    "        dp = df_simd_sum(dp);\n"
    "        threadgroup float sh[8], sl[8];\n"
    "        if ((tid & 31u) == 0u) { sh[tid >> 5] = dp.hi; sl[tid >> 5] = dp.lo; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            df2 tot = {0.0f, 0.0f};\n"
    "            for (uint s = 0u; s < 8u; s++) tot = df_add(tot, {sh[s], sl[s]});\n"
    "            part[tg2.y * ntg2.x + tg2.x] = float2(tot.hi, tot.lo);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// 3D H8 matrix-free Ap = K(rho) * x + optional x.Ap\n"
    "kernel void k_top_ap3d(device const uint *bcm [[buffer(0)]],\n"
    "                       device const float *e_mat [[buffer(1)]],\n"
    "                       device const float *k0 [[buffer(2)]],\n"
    "                       device const float *x [[buffer(3)]],\n"
    "                       device float *y [[buffer(4)]],\n"
    "                       device float2 *part [[buffer(5)]],\n"
    "                       device MechCgState *cg [[buffer(6)]],\n"
    "                       device MechStat *st [[buffer(7)]],\n"
    "                       constant MechTopP &p [[buffer(8)]],\n"
    "                       constant uint &mode_f [[buffer(9)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint tid [[thread_position_in_threadgroup]],\n"
    "                       uint tg_id [[threadgroup_position_in_grid]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || ((mode_f & 2u) != 0u && cg->converged != 0u)) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    threadgroup float sk0[576];\n"
    "    for (uint k = tid; k < 576u; k += 256u) sk0[k] = k0[k];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    df2 dp = {0.0f, 0.0f};\n"
    "    if (gid < p.nn) {\n"
    "        uint ix = gid % p.nnx, tmp = gid / p.nnx;\n"
    "        uint iy = tmp % p.nny, iz = tmp / p.nny;\n"
    "        uint f0 = bcm[gid], f1 = bcm[p.nn + gid], f2 = bcm[2u * p.nn + gid];\n"
    "        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;\n"
    "        if (f0 == 0u || f1 == 0u || f2 == 0u) {\n"
    "            for (int dz = -1; dz <= 0; dz++) {\n"
    "                int ez = int(iz) + dz; if (ez < 0 || ez >= int(p.nz)) continue;\n"
    "                for (int dy = -1; dy <= 0; dy++) {\n"
    "                    int ey = int(iy) + dy; if (ey < 0 || ey >= int(p.ny)) continue;\n"
    "                    for (int dx = -1; dx <= 0; dx++) {\n"
    "                        int ex = int(ix) + dx; if (ex < 0 || ex >= int(p.nx)) continue;\n"
    "                        float ee = e_mat[(uint(ez) * p.ny + uint(ey)) * p.nx + uint(ex)];\n"
    "                        uint cn = uint((dz == -1 ? 4 : 0) + (dy == -1 ? 2 : 0) + (dx == -1 ? 1 : 0));\n"
    "                        uint r0 = 3u * cn * 24u, r1 = r0 + 24u, r2 = r1 + 24u;\n"
    "                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;\n"
    "                        for (uint b = 0u; b < 8u; b++) {\n"
    "                            uint nb = ((uint(ez) + ((b >> 2) & 1u)) * p.nny + (uint(ey) + ((b >> 1) & 1u))) * p.nnx + (uint(ex) + (b & 1u));\n"
    "                            float u0 = x[nb], u1 = x[p.nn + nb], u2 = x[2u * p.nn + nb];\n"
    "                            t0 += sk0[r0 + 3u * b] * u0 + sk0[r0 + 3u * b + 1u] * u1 + sk0[r0 + 3u * b + 2u] * u2;\n"
    "                            t1 += sk0[r1 + 3u * b] * u0 + sk0[r1 + 3u * b + 1u] * u1 + sk0[r1 + 3u * b + 2u] * u2;\n"
    "                            t2 += sk0[r2 + 3u * b] * u0 + sk0[r2 + 3u * b + 1u] * u1 + sk0[r2 + 3u * b + 2u] * u2;\n"
    "                        }\n"
    "                        o0 += ee * t0; o1 += ee * t1; o2 += ee * t2;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        o0 = f0 == 0u ? o0 : 0.0f; o1 = f1 == 0u ? o1 : 0.0f; o2 = f2 == 0u ? o2 : 0.0f;\n"
    "        y[gid] = o0; y[p.nn + gid] = o1; y[2u * p.nn + gid] = o2;\n"
    "        if ((mode_f & 1u) != 0u) {\n"
    "            dp = df_add(df_tp(x[gid], o0), df_add(df_tp(x[p.nn + gid], o1), df_tp(x[2u * p.nn + gid], o2)));\n"
    "        }\n"
    "    }\n"
    "    if ((mode_f & 1u) != 0u) {\n"
    "        dp = df_simd_sum(dp);\n"
    "        threadgroup float sh[8], sl[8];\n"
    "        if ((tid & 31u) == 0u) { sh[tid >> 5] = dp.hi; sl[tid >> 5] = dp.lo; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            df2 tot = {0.0f, 0.0f};\n"
    "            for (uint s = 0u; s < 8u; s++) tot = df_add(tot, {sh[s], sl[s]});\n"
    "            part[tg_id] = float2(tot.hi, tot.lo);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_top_cg_start(device const uint *bcm [[buffer(0)]],\n"
    "                           device const float *loads [[buffer(1)]],\n"
    "                           device const float *ap [[buffer(2)]],\n"
    "                           device const float *diag [[buffer(3)]],\n"
    "                           device float *r [[buffer(4)]],\n"
    "                           device float *p_vec [[buffer(5)]],\n"
    "                           device float2 *part [[buffer(6)]],\n"
    "                           device MechStat *st [[buffer(7)]],\n"
    "                           constant MechTopP &p [[buffer(8)]],\n"
    "                           constant uint &use_ap [[buffer(9)]],\n"
    "                           uint gid [[thread_position_in_grid]],\n"
    "                           uint tid [[thread_position_in_threadgroup]],\n"
    "                           uint tg_id [[threadgroup_position_in_grid]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    df2 rz = {0.0f, 0.0f};\n"
    "    if (gid < p.nd) {\n"
    "        float rv = (bcm[gid] == 0u) ? (use_ap != 0u ? (loads[gid] - ap[gid]) : loads[gid]) : 0.0f;\n"
    "        float zv = diag[gid] * rv;\n"
    "        r[gid] = rv; p_vec[gid] = zv;\n"
    "        rz = df_tp(rv, zv);\n"
    "    }\n"
    "    rz = df_simd_sum(rz);\n"
    "    threadgroup float sh[8], sl[8];\n"
    "    if ((tid & 31u) == 0u) { sh[tid >> 5] = rz.hi; sl[tid >> 5] = rz.lo; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        df2 tot = {0.0f, 0.0f};\n"
    "        for (uint s = 0u; s < 8u; s++) tot = df_add(tot, {sh[s], sl[s]});\n"
    "        part[tg_id] = float2(tot.hi, tot.lo);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_top_cg_start_red(device const float2 *part [[buffer(0)]],\n"
    "                               device MechCgState *cg [[buffer(1)]],\n"
    "                               device MechStat *st [[buffer(2)]],\n"
    "                               constant uint &n_tgs [[buffer(3)]],\n"
    "                               uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    df2 tot = {0.0f, 0.0f};\n"
    "    for (uint i = tid; i < n_tgs; i += 256u) { float2 v = part[i]; tot = df_add(tot, {v.x, v.y}); }\n"
    "    tot = df_simd_sum(tot);\n"
    "    threadgroup float sh[8], sl[8];\n"
    "    if ((tid & 31u) == 0u) { sh[tid >> 5] = tot.hi; sl[tid >> 5] = tot.lo; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        df2 rz = {0.0f, 0.0f};\n"
    "        for (uint s = 0u; s < 8u; s++) rz = df_add(rz, {sh[s], sl[s]});\n"
    "        cg->rz_hi = rz.hi; cg->rz_lo = rz.lo;\n"
    "        float rhs2f = cg->rhs2_hi + cg->rhs2_lo;\n"
    "        cg->converged = (rhs2f <= 0.0f || (rz.hi + rz.lo) <= 0.0f) ? 1u : 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_top_red_alpha(device const float2 *part [[buffer(0)]],\n"
    "                            device MechCgState *cg [[buffer(1)]],\n"
    "                            device MechStat *st [[buffer(2)]],\n"
    "                            constant uint &n_tgs [[buffer(3)]],\n"
    "                            uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || cg->converged != 0u) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    df2 tot = {0.0f, 0.0f};\n"
    "    for (uint i = tid; i < n_tgs; i += 256u) { float2 v = part[i]; tot = df_add(tot, {v.x, v.y}); }\n"
    "    tot = df_simd_sum(tot);\n"
    "    threadgroup float sh[8], sl[8];\n"
    "    if ((tid & 31u) == 0u) { sh[tid >> 5] = tot.hi; sl[tid >> 5] = tot.lo; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        df2 pap = {0.0f, 0.0f};\n"
    "        for (uint s = 0u; s < 8u; s++) pap = df_add(pap, {sh[s], sl[s]});\n"
    "        float den = pap.hi + pap.lo;\n"
    "        if (!(den > 0.0f) || !isfinite(den)) { cg->alpha = 0.0f; cg->converged = 1u; }\n"
    "        else {\n"
    "            df2 al = df_div({cg->rz_hi, cg->rz_lo}, pap);\n"
    "            float alf = al.hi + al.lo;\n"
    "            if (!isfinite(alf)) { st_set(st, ST_RANGE); cg->alpha = 0.0f; cg->converged = 1u; }\n"
    "            else { cg->alpha = alf; cg->iters_used++; st_max_it(st, cg->iters_used); }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_top_upd_ur(device float *u [[buffer(0)]],\n"
    "                         device float *r [[buffer(1)]],\n"
    "                         device const float *p_vec [[buffer(2)]],\n"
    "                         device const float *ap [[buffer(3)]],\n"
    "                         device const float *diag [[buffer(4)]],\n"
    "                         device float4 *part [[buffer(5)]],\n"
    "                         device MechCgState *cg [[buffer(6)]],\n"
    "                         device MechStat *st [[buffer(7)]],\n"
    "                         constant MechTopP &p [[buffer(8)]],\n"
    "                         uint gid [[thread_position_in_grid]],\n"
    "                         uint tid [[thread_position_in_threadgroup]],\n"
    "                         uint tg_id [[threadgroup_position_in_grid]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || cg->converged != 0u) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    df2 rr = {0.0f, 0.0f}, rz = {0.0f, 0.0f};\n"
    "    if (gid < p.nd) {\n"
    "        float al = cg->alpha;\n"
    "        u[gid] += al * p_vec[gid];\n"
    "        float rn = r[gid] - al * ap[gid];\n"
    "        r[gid] = rn;\n"
    "        rr = df_tp(rn, rn);\n"
    "        rz = df_tp(rn, diag[gid] * rn);\n"
    "    }\n"
    "    rr = df_simd_sum(rr); rz = df_simd_sum(rz);\n"
    "    threadgroup float srh[8], srl[8], szh[8], szl[8];\n"
    "    if ((tid & 31u) == 0u) {\n"
    "        uint s = tid >> 5;\n"
    "        srh[s] = rr.hi; srl[s] = rr.lo; szh[s] = rz.hi; szl[s] = rz.lo;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        df2 tr = {0.0f, 0.0f}, tz = {0.0f, 0.0f};\n"
    "        for (uint s = 0u; s < 8u; s++) { tr = df_add(tr, {srh[s], srl[s]}); tz = df_add(tz, {szh[s], szl[s]}); }\n"
    "        part[tg_id] = float4(tr.hi, tr.lo, tz.hi, tz.lo);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_top_red_beta(device const float4 *part [[buffer(0)]],\n"
    "                           device MechCgState *cg [[buffer(1)]],\n"
    "                           device MechStat *st [[buffer(2)]],\n"
    "                           constant MechTopP &p [[buffer(3)]],\n"
    "                           constant uint &n_tgs [[buffer(4)]],\n"
    "                           uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || cg->converged != 0u) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    df2 tr = {0.0f, 0.0f}, tz = {0.0f, 0.0f};\n"
    "    for (uint i = tid; i < n_tgs; i += 256u) { float4 v = part[i]; tr = df_add(tr, {v.x, v.y}); tz = df_add(tz, {v.z, v.w}); }\n"
    "    tr = df_simd_sum(tr); tz = df_simd_sum(tz);\n"
    "    threadgroup float srh[8], srl[8], szh[8], szl[8];\n"
    "    if ((tid & 31u) == 0u) {\n"
    "        uint s = tid >> 5;\n"
    "        srh[s] = tr.hi; srl[s] = tr.lo; szh[s] = tz.hi; szl[s] = tz.lo;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        df2 rr = {0.0f, 0.0f}, rz = {0.0f, 0.0f};\n"
    "        for (uint s = 0u; s < 8u; s++) { rr = df_add(rr, {srh[s], srl[s]}); rz = df_add(rz, {szh[s], szl[s]}); }\n"
    "        float rrf = rr.hi + rr.lo, rzf = rz.hi + rz.lo;\n"
    "        bool fixed_cg = (p.mask & 1u) != 0u;\n"
    "        if ((!fixed_cg && rrf <= cg->tol2) || !(rzf > 0.0f) || !isfinite(rzf)) {\n"
    "            cg->beta = 0.0f; cg->converged = 1u;\n"
    "        } else {\n"
    "            df2 bt = df_div(rz, {cg->rz_hi, cg->rz_lo});\n"
    "            cg->beta = bt.hi + bt.lo;\n"
    "            cg->rz_hi = rz.hi; cg->rz_lo = rz.lo;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_top_upd_p(device float *p_vec [[buffer(0)]],\n"
    "                        device const float *r [[buffer(1)]],\n"
    "                        device const float *diag [[buffer(2)]],\n"
    "                        device MechCgState *cg [[buffer(3)]],\n"
    "                        device MechStat *st [[buffer(4)]],\n"
    "                        constant MechTopP &p [[buffer(5)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || cg->converged != 0u) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    if (gid < p.nd) p_vec[gid] = diag[gid] * r[gid] + cg->beta * p_vec[gid];\n"
    "}\n"
    "\n"
    "kernel void k_top_sens(device const float *u [[buffer(0)]],\n"
    "                       device const float *rho [[buffer(1)]],\n"
    "                       device const float *e_mat [[buffer(2)]],\n"
    "                       device const float *k0 [[buffer(3)]],\n"
    "                       device float *dc_raw [[buffer(4)]],\n"
    "                       device float2 *part [[buffer(5)]],\n"
    "                       device MechStat *st [[buffer(6)]],\n"
    "                       constant MechTopP &p [[buffer(7)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint tid [[thread_position_in_threadgroup]],\n"
    "                       uint tg_id [[threadgroup_position_in_grid]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    df2 c_l = {0.0f, 0.0f};\n"
    "    if (gid < p.ne) {\n"
    "        float ce = 0.0f;\n"
    "        if (p.dim == 2u) {\n"
    "            uint ey = gid / p.nx, ex = gid - ey * p.nx;\n"
    "            uint n0 = ey * p.nnx + ex, n1 = n0 + 1u, n3 = n0 + p.nnx, n2 = n3 + 1u;\n"
    "            float ue[8] = {u[n0], u[p.nn + n0], u[n1], u[p.nn + n1],\n"
    "                           u[n2], u[p.nn + n2], u[n3], u[p.nn + n3]};\n"
    "            for (uint a = 0u; a < 8u; a++) {\n"
    "                float s = 0.0f;\n"
    "                for (uint b = 0u; b < 8u; b++) s += k0[a * 8u + b] * ue[b];\n"
    "                ce += ue[a] * s;\n"
    "            }\n"
    "        } else {\n"
    "            uint ex = gid % p.nx, tmp = gid / p.nx;\n"
    "            uint ey = tmp % p.ny, ez = tmp / p.ny;\n"
    "            float ue[24];\n"
    "            for (uint b = 0u; b < 8u; b++) {\n"
    "                uint nb = ((ez + ((b >> 2) & 1u)) * p.nny + (ey + ((b >> 1) & 1u))) * p.nnx + (ex + (b & 1u));\n"
    "                ue[3u * b] = u[nb]; ue[3u * b + 1u] = u[p.nn + nb]; ue[3u * b + 2u] = u[2u * p.nn + nb];\n"
    "            }\n"
    "            for (uint a = 0u; a < 24u; a++) {\n"
    "                float s = 0.0f;\n"
    "                for (uint b = 0u; b < 24u; b++) s += k0[a * 24u + b] * ue[b];\n"
    "                ce += ue[a] * s;\n"
    "            }\n"
    "        }\n"
    "        if (!isfinite(ce)) { st_set(st, ST_RANGE); ce = 0.0f; }\n"
    "        ce = fmax(ce, 0.0f);\n"
    "        float re = rho[gid];\n"
    "        float rpm1 = (p.penal == 3.0f) ? (re * re) : pow(re, p.penal - 1.0f);\n"
    "        float dcv = -p.penal * rpm1 * p.de * ce;\n"
    "        if (!isfinite(dcv)) st_set(st, ST_RANGE);\n"
    "        dc_raw[gid] = dcv;\n"
    "        c_l = df_tp(e_mat[gid], ce);\n"
    "    }\n"
    "    c_l = df_simd_sum(c_l);\n"
    "    threadgroup float sh[8], sl[8];\n"
    "    if ((tid & 31u) == 0u) { sh[tid >> 5] = c_l.hi; sl[tid >> 5] = c_l.lo; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        df2 tot = {0.0f, 0.0f};\n"
    "        for (uint s = 0u; s < 8u; s++) tot = df_add(tot, {sh[s], sl[s]});\n"
    "        part[tg_id] = float2(tot.hi, tot.lo);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_top_comp_red(device const float2 *part [[buffer(0)]],\n"
    "                           device float *comp_hist [[buffer(1)]],\n"
    "                           device MechCgState *cg [[buffer(2)]],\n"
    "                           device MechStat *st [[buffer(3)]],\n"
    "                           constant MechTopP &p [[buffer(4)]],\n"
    "                           constant uint &n_tgs [[buffer(5)]],\n"
    "                           uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    df2 tot = {0.0f, 0.0f};\n"
    "    for (uint i = tid; i < n_tgs; i += 256u) { float2 v = part[i]; tot = df_add(tot, {v.x, v.y}); }\n"
    "    tot = df_simd_sum(tot);\n"
    "    threadgroup float sh[8], sl[8];\n"
    "    if ((tid & 31u) == 0u) { sh[tid >> 5] = tot.hi; sl[tid >> 5] = tot.lo; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        df2 c = {0.0f, 0.0f};\n"
    "        for (uint s = 0u; s < 8u; s++) c = df_add(c, {sh[s], sl[s]});\n"
    "        float cf = c.hi + c.lo;\n"
    "        if (!isfinite(cf)) st_set(st, ST_RANGE);\n"
    "        cg->last_comp = cf;\n"
    "        atomic_store_explicit(&st->total_bits, as_type<uint>(cf), memory_order_relaxed);\n"
    "        if ((p.mask & 16u) != 0u) comp_hist[p.iter_idx] = cf;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_top_filter(device const float *rho [[buffer(0)]],\n"
    "                         device const float *dc_in [[buffer(1)]],\n"
    "                         device float *dc_out [[buffer(2)]],\n"
    "                         device MechStat *st [[buffer(3)]],\n"
    "                         constant MechTopP &p [[buffer(4)]],\n"
    "                         uint gid [[thread_position_in_grid]],\n"
    "                         uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    if (gid >= p.ne) return;\n"
    "    int rad = int(p.rad);\n"
    "    float num = 0.0f, den = 0.0f;\n"
    "    if (p.dim == 2u) {\n"
    "        int ey = int(gid / p.nx), ex = int(gid % p.nx);\n"
    "        int y0 = max(0, ey - rad), y1 = min(int(p.ny) - 1, ey + rad);\n"
    "        int x0 = max(0, ex - rad), x1 = min(int(p.nx) - 1, ex + rad);\n"
    "        for (int jy = y0; jy <= y1; jy++) {\n"
    "            float dy = float(jy - ey);\n"
    "            for (int jx = x0; jx <= x1; jx++) {\n"
    "                float dx = float(jx - ex);\n"
    "                float w = p.r_min - sqrt(dx * dx + dy * dy);\n"
    "                if (w > 0.0f) {\n"
    "                    uint je = uint(jy) * p.nx + uint(jx);\n"
    "                    num += w * rho[je] * dc_in[je];\n"
    "                    den += w;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        int ex = int(gid % p.nx), tmp = int(gid / p.nx);\n"
    "        int ey = tmp % int(p.ny), ez = tmp / int(p.ny);\n"
    "        int z0 = max(0, ez - rad), z1 = min(int(p.nz) - 1, ez + rad);\n"
    "        int y0 = max(0, ey - rad), y1 = min(int(p.ny) - 1, ey + rad);\n"
    "        int x0 = max(0, ex - rad), x1 = min(int(p.nx) - 1, ex + rad);\n"
    "        for (int jz = z0; jz <= z1; jz++) {\n"
    "            float dz = float(jz - ez);\n"
    "            for (int jy = y0; jy <= y1; jy++) {\n"
    "                float dy = float(jy - ey);\n"
    "                for (int jx = x0; jx <= x1; jx++) {\n"
    "                    float dx = float(jx - ex);\n"
    "                    float w = p.r_min - sqrt(dx * dx + dy * dy + dz * dz);\n"
    "                    if (w > 0.0f) {\n"
    "                        uint je = (uint(jz) * p.ny + uint(jy)) * p.nx + uint(jx);\n"
    "                        num += w * rho[je] * dc_in[je];\n"
    "                        den += w;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    float re = fmax(rho[gid], 1e-6f);\n"
    "    dc_out[gid] = den > 0.0f ? (num / (re * den)) : dc_in[gid];\n"
    "}\n"
    "\n"
    "// 16-way parallel multi-section Optimality Criteria (OC) update\n"
    "kernel void k_top_oc_prep(device const float *rho [[buffer(0)]],\n"
    "                          device const float *dc [[buffer(1)]],\n"
    "                          device float *oc_a [[buffer(2)]],\n"
    "                          device float *part_mx [[buffer(3)]],\n"
    "                          device MechStat *st [[buffer(4)]],\n"
    "                          constant MechTopP &p [[buffer(5)]],\n"
    "                          uint gid [[thread_position_in_grid]],\n"
    "                          uint tid [[thread_position_in_threadgroup]],\n"
    "                          uint tg_id [[threadgroup_position_in_grid]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    float ae = 0.0f;\n"
    "    if (gid < p.ne) {\n"
    "        float ndc = -dc[gid];\n"
    "        if (!isfinite(ndc)) { st_set(st, ST_RANGE); ae = 0.0f; }\n"
    "        else ae = (ndc > 0.0f) ? (rho[gid] * sqrt(ndc)) : 0.0f;\n"
    "        oc_a[gid] = ae;\n"
    "    }\n"
    "    ae = simd_max(ae);\n"
    "    threadgroup float smx[8];\n"
    "    if ((tid & 31u) == 0u) smx[tid >> 5] = ae;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float m = 0.0f;\n"
    "        for (uint s = 0u; s < 8u; s++) m = fmax(m, smx[s]);\n"
    "        part_mx[tg_id] = m;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_top_oc_max_red(device const float *part_mx [[buffer(0)]],\n"
    "                             device MechCgState *cg [[buffer(1)]],\n"
    "                             device MechStat *st [[buffer(2)]],\n"
    "                             constant uint &n_tgs [[buffer(3)]],\n"
    "                             uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    float m = 0.0f;\n"
    "    for (uint i = tid; i < n_tgs; i += 256u) m = fmax(m, part_mx[i]);\n"
    "    m = simd_max(m);\n"
    "    threadgroup float smx[8];\n"
    "    if ((tid & 31u) == 0u) smx[tid >> 5] = m;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float mx = 0.0f;\n"
    "        for (uint s = 0u; s < 8u; s++) mx = fmax(mx, smx[s]);\n"
    "        cg->oc_max_a = mx;\n"
    "        cg->oc_lo = 0.0f;\n"
    "        cg->oc_hi = (mx > 0.0f) ? (0.0625f / mx) : 0.0f;\n"
    "        cg->oc_stage = 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Evaluates 16 candidate multipliers s_0..s_15 in ONE streaming pass!\n"
    "kernel void k_top_oc_eval16(device const float *rho [[buffer(0)]],\n"
    "                            device const float *oc_a [[buffer(1)]],\n"
    "                            device float *part16 [[buffer(2)]],\n"
    "                            device MechCgState *cg [[buffer(3)]],\n"
    "                            device MechStat *st [[buffer(4)]],\n"
    "                            constant MechTopP &p [[buffer(5)]],\n"
    "                            constant uint &is_log [[buffer(6)]],\n"
    "                            uint gid [[thread_position_in_grid]],\n"
    "                            uint tid [[thread_position_in_threadgroup]],\n"
    "                            uint tg_id [[threadgroup_position_in_grid]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || !(cg->oc_max_a > 0.0f)) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    float s_cand[16];\n"
    "    if (is_log != 0u) {\n"
    "        float base = cg->oc_hi;\n"
    "        float mult = 1.0f;\n"
    "        for (uint k = 0u; k < 16u; k++) {\n"
    "            float sv = base * mult;\n"
    "            s_cand[k] = (isfinite(sv) && sv <= 1e35f) ? sv : 1e35f;\n"
    "            mult *= 8.0f;\n"
    "        }\n"
    "    } else {\n"
    "        float lo = cg->oc_lo, hi = cg->oc_hi, step = (hi - lo) / 15.0f;\n"
    "        for (uint k = 0u; k < 16u; k++) s_cand[k] = lo + float(k) * step;\n"
    "    }\n"
    "    float v[16];\n"
    "    if (gid < p.ne) {\n"
    "        float re = rho[gid], ae = oc_a[gid];\n"
    "        float lo = fmax(p.rho_min, re - p.move), hi = fmin(1.0f, re + p.move);\n"
    "        for (uint k = 0u; k < 16u; k++) {\n"
    "            v[k] = (ae > 0.0f) ? clamp(ae * s_cand[k], lo, hi) : lo;\n"
    "        }\n"
    "    } else {\n"
    "        for (uint k = 0u; k < 16u; k++) v[k] = 0.0f;\n"
    "    }\n"
    "    threadgroup float s_red[8][16];\n"
    "    for (uint k = 0u; k < 16u; k++) {\n"
    "        float sk = simd_sum(v[k]);\n"
    "        if ((tid & 31u) == 0u) s_red[tid >> 5][k] = sk;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid < 16u) {\n"
    "        float tot = 0.0f;\n"
    "        for (uint s = 0u; s < 8u; s++) tot += s_red[s][tid];\n"
    "        part16[tg_id * 16u + tid] = tot;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_top_oc_step16(device const float *part16 [[buffer(0)]],\n"
    "                            device MechCgState *cg [[buffer(1)]],\n"
    "                            device MechStat *st [[buffer(2)]],\n"
    "                            constant MechTopP &p [[buffer(3)]],\n"
    "                            constant uint &n_tgs [[buffer(4)]],\n"
    "                            constant uint &is_log [[buffer(5)]],\n"
    "                            uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || !(cg->oc_max_a > 0.0f)) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    threadgroup float sums[16];\n"
    "    if (tid < 16u) {\n"
    "        df2 acc = {0.0f, 0.0f};\n"
    "        for (uint i = 0u; i < n_tgs; i++) acc = df_add(acc, df_make(part16[i * 16u + tid]));\n"
    "        sums[tid] = acc.hi + acc.lo;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float target = p.volfrac * float(p.ne);\n"
    "        float s_cand[16];\n"
    "        if (is_log != 0u) {\n"
    "            if (cg->oc_stage == 1u) return;\n"
    "            float base = cg->oc_hi, mult = 1.0f;\n"
    "            for (uint k = 0u; k < 16u; k++) {\n"
    "                float sv = base * mult;\n"
    "                s_cand[k] = (isfinite(sv) && sv <= 1e35f) ? sv : 1e35f;\n"
    "                mult *= 8.0f;\n"
    "            }\n"
    "            if (sums[15] < target) {\n"
    "                cg->oc_lo = s_cand[15]; cg->oc_hi = s_cand[15];\n"
    "                return;\n"
    "            }\n"
    "            if (sums[0] >= target) {\n"
    "                cg->oc_lo = 0.0f; cg->oc_hi = s_cand[0]; cg->oc_stage = 1u;\n"
    "                return;\n"
    "            }\n"
    "            for (uint k = 1u; k < 16u; k++) {\n"
    "                if (sums[k] >= target) {\n"
    "                    cg->oc_lo = s_cand[k - 1u]; cg->oc_hi = s_cand[k]; cg->oc_stage = 1u;\n"
    "                    return;\n"
    "                }\n"
    "            }\n"
    "        } else {\n"
    "            float lo = cg->oc_lo, hi = cg->oc_hi, step = (hi - lo) / 15.0f;\n"
    "            for (uint k = 0u; k < 16u; k++) s_cand[k] = lo + float(k) * step;\n"
    "            uint hi_idx = 15u;\n"
    "            for (uint k = 0u; k < 16u; k++) {\n"
    "                if (sums[k] >= target) { hi_idx = k; break; }\n"
    "            }\n"
    "            cg->oc_lo = hi_idx > 0u ? s_cand[hi_idx - 1u] : lo;\n"
    "            cg->oc_hi = s_cand[hi_idx];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_top_oc_apply(device float *rho [[buffer(0)]],\n"
    "                           device const float *oc_a [[buffer(1)]],\n"
    "                           device MechCgState *cg [[buffer(2)]],\n"
    "                           device MechStat *st [[buffer(3)]],\n"
    "                           constant MechTopP &p [[buffer(4)]],\n"
    "                           uint gid [[thread_position_in_grid]],\n"
    "                           uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        tg_skip[0] = (sf != 0u || !(cg->oc_max_a > 0.0f)) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    if (gid >= p.ne) return;\n"
    "    float s_star = 0.5f * (cg->oc_lo + cg->oc_hi);\n"
    "    float re = rho[gid], ae = oc_a[gid];\n"
    "    float lo = fmax(p.rho_min, re - p.move), hi = fmin(1.0f, re + p.move);\n"
    "    float val = (ae > 0.0f) ? (ae * s_star) : lo;\n"
    "    if (!isfinite(val)) { st_set(st, ST_RANGE); return; }\n"
    "    rho[gid] = clamp(val, lo, hi);\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Pillar 6: Batched Seismic Response-Spectrum & CQC/SRSS Modal Dynamics\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "struct NjCoeffG {\n"
    "    float a11, a12, a21, a22;\n"
    "    float b11, b12, b21, b22;\n"
    "    float w2, c_damp, pad0, pad1;\n"
    "};\n"
    "\n"
    "kernel void k_resp_val(device const float *ag [[buffer(0)]],\n"
    "                       device const float *periods [[buffer(1)]],\n"
    "                       device const float *damping [[buffer(2)]],\n"
    "                       device const uint *midx [[buffer(3)]],\n"
    "                       device const float *mw [[buffer(4)]],\n"
    "                       device MechStat *st [[buffer(5)]],\n"
    "                       constant MechRespP &p [[buffer(6)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint gsz [[threads_per_grid]]) {\n"
    "    uint flags = 0u;\n"
    "    uint span = p.b_end - p.b_start, Nt = p.Nt, Np = p.Np, Nm = p.Nm;\n"
    "    for (uint i = gid; i < Np; i += gsz) {\n"
    "        float T = periods[i];\n"
    "        if (!isfinite(T)) flags |= ST_NONFIN;\n"
    "        else if (!valid_pos(T)) flags |= ST_RANGE;\n"
    "        else {\n"
    "            float w = (2.0f * M_PI_F) / T;\n"
    "            if (!valid_pos(w) || !isfinite(w * w) || !isfinite(w * p.dt)) flags |= ST_RANGE;\n"
    "        }\n"
    "        if ((p.mask & 2u) != 0u) {\n"
    "            float z = damping[i];\n"
    "            if (!isfinite(z)) flags |= ST_NONFIN;\n"
    "            else if (z < 0.0f || z > 0.999f) flags |= ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    if (Nm > 0u && (p.mask & 4u) != 0u) {\n"
    "        for (uint i = gid; i < Nm; i += gsz) {\n"
    "            if (midx[i] >= Np) flags |= ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    if (Nm > 0u && (p.mask & 8u) != 0u) {\n"
    "        bool shm = (p.mask & 1u) != 0u;\n"
    "        uint wn = shm ? Nm : (span * Nm);\n"
    "        uint wb = shm ? 0u : (p.b_start * Nm);\n"
    "        for (uint i = gid; i < wn; i += gsz) {\n"
    "            if (!isfinite(mw[wb + i])) flags |= ST_NONFIN;\n"
    "        }\n"
    "    }\n"
    "    uint ag_n = span * Nt, ag_b = p.b_start * Nt;\n"
    "    for (uint i = gid; i < ag_n; i += gsz) {\n"
    "        if (!isfinite(ag[ag_b + i])) flags |= ST_NONFIN;\n"
    "    }\n"
    "    if (flags != 0u) st_set(st, flags);\n"
    "}\n"
    "\n"
    "kernel void k_resp_prep(device const float *periods [[buffer(0)]],\n"
    "                        device const float *damping [[buffer(1)]],\n"
    "                        device const uint *midx [[buffer(2)]],\n"
    "                        device NjCoeffG *nj [[buffer(3)]],\n"
    "                        device float *cqc_rho [[buffer(4)]],\n"
    "                        device MechStat *st [[buffer(5)]],\n"
    "                        constant MechRespP &p [[buffer(6)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    if (gid < p.Np) {\n"
    "        float T = periods[gid];\n"
    "        float zeta = (p.mask & 2u) != 0u ? damping[gid] : p.def_damp;\n"
    "        df2 two_pi = {6.2831854820251465f, -1.7484555314695172e-7f};\n"
    "        df2 w = df_div(two_pi, df_make(T));\n"
    "        df2 dt = df_make(p.dt);\n"
    "        df2 th = df_mul(w, dt);\n"
    "        df2 dz = df_make(zeta);\n"
    "        df2 sq = df_sqrt(df_sub(df_make(1.0f), df_mul(dz, dz)));\n"
    "        df2 th_d = df_mul(th, sq);\n"
    "        float ex_f = exp(-(dz.hi * th.hi + dz.hi * th.lo));\n"
    "        float thd_f = th_d.hi + th_d.lo;\n"
    "        float sn = sin(thd_f), cs = cos(thd_f);\n"
    "        float sinc_d = fabs(thd_f) < 1e-4f ? (1.0f - thd_f * thd_f / 6.0f) : (sn / thd_f);\n"
    "        float z_sq = zeta / (sq.hi + sq.lo);\n"
    "        df2 a11 = df_make(ex_f * (cs + z_sq * sn));\n"
    "        df2 a12 = df_make(p.dt * ex_f * sinc_d);\n"
    "        df2 w2 = df_mul(w, w);\n"
    "        df2 a21 = df_make(-(w2.hi + w2.lo) * p.dt * ex_f * sinc_d);\n"
    "        df2 a22 = df_make(ex_f * (cs - z_sq * sn));\n"
    "        float b11, b12, b21, b22;\n"
    "        if (th.hi <= 0.2f) {\n"
    "            df2 p0_2 = df_make(-0.5f), p1_2 = df_make(0.0f);\n"
    "            df2 z2th = df_mul(df_make(2.0f * zeta), th);\n"
    "            df2 p0_1 = df_div(df_add(df_make(1.0f), z2th), df_make(6.0f));\n"
    "            df2 p1_1 = df_div(df_make(-1.0f), df_make(6.0f));\n"
    "            df2 s10 = df_add(p0_2, p0_1), s11 = df_add(p1_2, p1_1);\n"
    "            df2 s20 = df_add(df_mul(df_make(2.0f), p0_2), df_mul(df_make(3.0f), p0_1));\n"
    "            df2 s21 = df_add(df_mul(df_make(2.0f), p1_2), df_mul(df_make(3.0f), p1_1));\n"
    "            df2 th2 = df_mul(th, th);\n"
    "            for (uint m = 4u; m <= 12u; m++) {\n"
    "                float dm = float(m);\n"
    "                df2 c1 = df_div(df_neg(z2th), df_make(dm));\n"
    "                df2 c2 = df_div(df_neg(th2), df_make(dm * (dm - 1.0f)));\n"
    "                df2 p0 = df_add(df_mul(c1, p0_1), df_mul(c2, p0_2));\n"
    "                df2 p1 = df_add(df_mul(c1, p1_1), df_mul(c2, p1_2));\n"
    "                s10 = df_add(s10, p0); s11 = df_add(s11, p1);\n"
    "                s20 = df_add(s20, df_mul(df_make(dm), p0));\n"
    "                s21 = df_add(s21, df_mul(df_make(dm), p1));\n"
    "                p0_2 = p0_1; p1_2 = p1_1; p0_1 = p0; p1_1 = p1;\n"
    "            }\n"
    "            df2 dt2 = df_mul(dt, dt);\n"
    "            df2 d_b11 = df_mul(dt2, s10), d_b12 = df_mul(dt2, s11);\n"
    "            df2 d_b21 = df_mul(dt, s20), d_b22 = df_mul(dt, s21);\n"
    "            b11 = d_b11.hi + d_b11.lo; b12 = d_b12.hi + d_b12.lo;\n"
    "            b21 = d_b21.hi + d_b21.lo; b22 = d_b22.hi + d_b22.lo;\n"
    "        } else {\n"
    "            df2 iw2 = df_div(df_make(1.0f), w2);\n"
    "            df2 iw2dt = df_div(iw2, dt);\n"
    "            df2 z2w3dt = df_div(df_div(df_mul(df_make(2.0f), dz), th), w2);\n"
    "            df2 db11 = df_sub(df_sub(df_mul(a11, df_add(iw2, z2w3dt)), df_mul(a12, iw2dt)), z2w3dt);\n"
    "            df2 db12 = df_add(df_sub(df_add(df_mul(df_neg(a11), z2w3dt), df_mul(a12, iw2dt)), iw2), z2w3dt);\n"
    "            df2 db21 = df_add(df_sub(df_mul(a21, df_add(iw2, z2w3dt)), df_mul(a22, iw2dt)), iw2dt);\n"
    "            df2 db22 = df_sub(df_add(df_mul(df_neg(a21), z2w3dt), df_mul(a22, iw2dt)), iw2dt);\n"
    "            b11 = db11.hi + db11.lo; b12 = db12.hi + db12.lo;\n"
    "            b21 = db21.hi + db21.lo; b22 = db22.hi + db22.lo;\n"
    "        }\n"
    "        NjCoeffG c;\n"
    "        c.a11 = a11.hi; c.a12 = a12.hi; c.a21 = a21.hi; c.a22 = a22.hi;\n"
    "        c.b11 = b11; c.b12 = b12; c.b21 = b21; c.b22 = b22;\n"
    "        c.w2 = w2.hi + w2.lo; c.c_damp = 2.0f * zeta * (w.hi + w.lo);\n"
    "        c.pad0 = 0.0f; c.pad1 = 0.0f;\n"
    "        if (!isfinite(c.a11) || !isfinite(c.a12) || !isfinite(c.a21) || !isfinite(c.a22) ||\n"
    "            !isfinite(c.b11) || !isfinite(c.b12) || !isfinite(c.b21) || !isfinite(c.b22) ||\n"
    "            !isfinite(c.w2) || !isfinite(c.c_damp)) st_set(st, ST_RANGE);\n"
    "        nj[gid] = c;\n"
    "    }\n"
    "    uint nm2 = p.Nm * p.Nm;\n"
    "    if (p.Nm > 0u && gid < nm2) {\n"
    "        uint i = gid / p.Nm, k = gid - i * p.Nm;\n"
    "        float rho = 1.0f;\n"
    "        if (i != k) {\n"
    "            uint pi = (p.mask & 4u) != 0u ? midx[i] : i;\n"
    "            uint pk = (p.mask & 4u) != 0u ? midx[k] : k;\n"
    "            float Ti = periods[pi], Tk = periods[pk];\n"
    "            float zi = (p.mask & 2u) != 0u ? damping[pi] : p.def_damp;\n"
    "            float zk = (p.mask & 2u) != 0u ? damping[pk] : p.def_damp;\n"
    "            if (Ti == Tk && zi == zk) rho = 1.0f;\n"
    "            else if (zi <= 0.0f || zk <= 0.0f) rho = 0.0f;\n"
    "            else {\n"
    "                float Ta = Ti, za = zi, Tb = Tk, zb = zk;\n"
    "                if (Ta > Tb) { Ta = Tk; za = zk; Tb = Ti; zb = zi; }\n"
    "                float r = Ta / Tb, r2 = r * r, omr2 = 1.0f - r2;\n"
    "                float num = 8.0f * sqrt(za * zb) * (za + r * zb) * r * sqrt(r);\n"
    "                float den = omr2 * omr2 + 4.0f * za * zb * r * (1.0f + r2) + 4.0f * (za * za + zb * zb) * r2;\n"
    "                rho = (den > 0.0f) ? clamp(num / den, 0.0f, 1.0f) : 0.0f;\n"
    "            }\n"
    "        }\n"
    "        cqc_rho[gid] = rho;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Ultra-fast SRAM-tiled Nigam-Jennings recurrence: 128 periods per TG share\n"
    "// 256-sample tiles of ag[b] staged in 1 KiB TG SRAM (1024 FLOPs/byte!).\n"
    "kernel void k_resp_solve(device const float *ag_all [[buffer(0)]],\n"
    "                         device const NjCoeffG *nj [[buffer(1)]],\n"
    "                         device float *sa_out [[buffer(2)]],\n"
    "                         device float *sv_out [[buffer(3)]],\n"
    "                         device float *sd_out [[buffer(4)]],\n"
    "                         device MechStat *st [[buffer(5)]],\n"
    "                         constant MechRespP &p [[buffer(6)]],\n"
    "                         uint2 tg2 [[threadgroup_position_in_grid]],\n"
    "                         uint tid [[thread_index_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    uint b = p.b_start + tg2.y;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint pid = tg2.x * 128u + tid;\n"
    "    bool active = (pid < p.Np);\n"
    "    NjCoeffG c;\n"
    "    if (active) c = nj[pid];\n"
    "    float x = 0.0f, v = 0.0f, sd = 0.0f, sv = 0.0f, sa = 0.0f;\n"
    "    uint bad = 0u;\n"
    "\n"
    "    device const float *ag = ag_all + b * p.Nt;\n"
    "    float ak = ag[0];\n"
    "    threadgroup float s_ag[256];\n"
    "    for (uint t0 = 1u; t0 < p.Nt; t0 += 256u) {\n"
    "        uint cnt = min(256u, p.Nt - t0);\n"
    "        if (tid < cnt) s_ag[tid] = ag[t0 + tid];\n"
    "        if (tid + 128u < cnt) s_ag[tid + 128u] = ag[t0 + tid + 128u];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (active && bad == 0u) {\n"
    "            uint k = 0u;\n"
    "            for (; k + 4u <= cnt; k += 4u) {\n"
    "                for (uint u = 0u; u < 4u; u++) {\n"
    "                    float ak1 = s_ag[k + u];\n"
    "                    float nx = fma(c.a11, x, fma(c.a12, v, fma(c.b11, ak, c.b12 * ak1)));\n"
    "                    float nv = fma(c.a21, x, fma(c.a22, v, fma(c.b21, ak, c.b22 * ak1)));\n"
    "                    x = nx; v = nv; ak = ak1;\n"
    "                    float ax = fabs(x), av = fabs(v), aa = fabs(fma(c.w2, x, c.c_damp * v));\n"
    "                    if (!isfinite(ax) || !isfinite(av) || !isfinite(aa)) { bad = 1u; break; }\n"
    "                    if (ax > sd) sd = ax;\n"
    "                    if (av > sv) sv = av;\n"
    "                    if (aa > sa) sa = aa;\n"
    "                }\n"
    "                if (bad != 0u) break;\n"
    "            }\n"
    "            for (; k < cnt && bad == 0u; k++) {\n"
    "                float ak1 = s_ag[k];\n"
    "                float nx = fma(c.a11, x, fma(c.a12, v, fma(c.b11, ak, c.b12 * ak1)));\n"
    "                float nv = fma(c.a21, x, fma(c.a22, v, fma(c.b21, ak, c.b22 * ak1)));\n"
    "                x = nx; v = nv; ak = ak1;\n"
    "                float ax = fabs(x), av = fabs(v), aa = fabs(fma(c.w2, x, c.c_damp * v));\n"
    "                if (!isfinite(ax) || !isfinite(av) || !isfinite(aa)) { bad = 1u; break; }\n"
    "                if (ax > sd) sd = ax;\n"
    "                if (av > sv) sv = av;\n"
    "                if (aa > sa) sa = aa;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (active) {\n"
    "        if (bad != 0u) { st_set(st, ST_RANGE); return; }\n"
    "        sa_out[b * p.Np + pid] = sa;\n"
    "        if ((p.mask & 16u) != 0u) sv_out[b * p.Np + pid] = sv;\n"
    "        if ((p.mask & 32u) != 0u) sd_out[b * p.Np + pid] = sd;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_resp_cqc(device const float *sa_out [[buffer(0)]],\n"
    "                       device const uint *midx [[buffer(1)]],\n"
    "                       device const float *mw [[buffer(2)]],\n"
    "                       device const float *cqc_rho [[buffer(3)]],\n"
    "                       device float *mcomb [[buffer(4)]],\n"
    "                       device MechStat *st [[buffer(5)]],\n"
    "                       constant MechRespP &p [[buffer(6)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint b = p.b_start + gid;\n"
    "    if (b >= p.b_end) return;\n"
    "    float R[64];\n"
    "    bool shm = (p.mask & 1u) != 0u, has_mi = (p.mask & 4u) != 0u, has_mw = (p.mask & 8u) != 0u;\n"
    "    float rmax = 0.0f;\n"
    "    for (uint i = 0u; i < p.Nm; i++) {\n"
    "        uint pi = has_mi ? midx[i] : i;\n"
    "        float wi = has_mw ? mw[(shm ? 0u : b * p.Nm) + i] : 1.0f;\n"
    "        float rv = wi * sa_out[b * p.Np + pi];\n"
    "        if (!isfinite(rv)) { st_set(st, ST_RANGE); return; }\n"
    "        R[i] = rv;\n"
    "        if (fabs(rv) > rmax) rmax = fabs(rv);\n"
    "    }\n"
    "    float cf = 0.0f, sf = 0.0f;\n"
    "    if (rmax > 0.0f) {\n"
    "        df2 srss2 = {0.0f, 0.0f};\n"
    "        for (uint i = 0u; i < p.Nm; i++) {\n"
    "            R[i] /= rmax;\n"
    "            srss2 = df_add(srss2, df_tp(R[i], R[i]));\n"
    "        }\n"
    "        df2 cqc2 = {0.0f, 0.0f};\n"
    "        for (uint i = 0u; i < p.Nm; i++) {\n"
    "            float ri = R[i];\n"
    "            for (uint k = 0u; k < p.Nm; k++) {\n"
    "                cqc2 = df_add(cqc2, df_tp(cqc_rho[i * p.Nm + k] * ri, R[k]));\n"
    "            }\n"
    "        }\n"
    "        cf = rmax * sqrt(fmax(cqc2.hi + cqc2.lo, 0.0f));\n"
    "        sf = rmax * sqrt(fmax(srss2.hi + srss2.lo, 0.0f));\n"
    "    }\n"
    "    if (!isfinite(cf) || !isfinite(sf)) st_set(st, ST_RANGE);\n"
    "    mcomb[b * 2u + 0u] = cf;\n"
    "    mcomb[b * 2u + 1u] = sf;\n"
    "}\n";

// ---------------------------------------------------------------------------
// Pipeline Cache (MTLMathModeSafe), Scratch Pool & HETERO Calibration
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_SUMMARY_F32,
    K_FRAME3D_VAL,
    K_FRAME3D_SG32,
    K_FRAME3D_SOLVE,
    K_PLATE_INIT,
    K_PLATE_INIT_RED,
    K_PLATE_AP,
    K_PLATE_RED_ALPHA,
    K_PLATE_UPD_UR,
    K_PLATE_DOT_RZ,
    K_PLATE_RED_BETA,
    K_PLATE_UPD_P,
    K_PLATE_MG_SMOOTH,
    K_PLATE_MG_RESTRICT,
    K_PLATE_MG_PROLONG,
    K_PLATE_RECOVER,
    K_SEIS_VAL,
    K_SEIS_TRANSPOSE_AG,
    K_SEIS_FAST,
    K_SEIS_GEN,
    K_BUCK_VAL,
    K_BUCK_SG32,
    K_BUCK_TG64,
    K_TOP_INIT,
    K_TOP_INIT_RED,
    K_TOP_EMAT,
    K_TOP_DIAG2D,
    K_TOP_DIAG3D,
    K_TOP_AP2D,
    K_TOP_AP3D,
    K_TOP_CG_START,
    K_TOP_CG_START_RED,
    K_TOP_RED_ALPHA,
    K_TOP_UPD_UR,
    K_TOP_RED_BETA,
    K_TOP_UPD_P,
    K_TOP_SENS,
    K_TOP_COMP_RED,
    K_TOP_FILTER,
    K_TOP_OC_PREP,
    K_TOP_OC_MAX_RED,
    K_TOP_OC_EVAL16,
    K_TOP_OC_STEP16,
    K_TOP_OC_APPLY,
    K_RESP_VAL,
    K_RESP_PREP,
    K_RESP_SOLVE,
    K_RESP_CQC,
    K_COUNT
};

static const char *const k_mech_fn_names[K_COUNT] = {
    "k_zero_u32",          "k_summary_f32",
    "k_frame3d_val",       "k_frame3d_sg32",      "k_frame3d_solve",
    "k_plate_init",        "k_plate_init_red",    "k_plate_ap",
    "k_plate_red_alpha",   "k_plate_upd_ur",      "k_plate_dot_rz",
    "k_plate_red_beta",    "k_plate_upd_p",       "k_plate_mg_smooth",
    "k_plate_mg_restrict", "k_plate_mg_prolong",  "k_plate_recover",
    "k_seis_val",          "k_seis_transpose_ag", "k_seis_fast",
    "k_seis_gen",
    "k_buck_val",          "k_buck_sg32",         "k_buck_tg64",
    "k_top_init",          "k_top_init_red",      "k_top_emat",
    "k_top_diag2d",        "k_top_diag3d",        "k_top_ap2d",
    "k_top_ap3d",          "k_top_cg_start",      "k_top_cg_start_red",
    "k_top_red_alpha",     "k_top_upd_ur",        "k_top_red_beta",
    "k_top_upd_p",         "k_top_sens",          "k_top_comp_red",
    "k_top_filter",        "k_top_oc_prep",       "k_top_oc_max_red",
    "k_top_oc_eval16",     "k_top_oc_step16",     "k_top_oc_apply",
    "k_resp_val",          "k_resp_prep",         "k_resp_solve",
    "k_resp_cqc",
};

typedef struct mech_gpu_cache {
    uint64_t registry_id;
    id<MTLComputePipelineState> pso[K_COUNT];
    struct mech_gpu_cache *next;
} mech_gpu_cache;

static pthread_mutex_t g_mech_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static mech_gpu_cache *g_mech_cache_head = NULL;

static mech_gpu_cache *get_mech_gpu_cache(id<MTLDevice> dev, char *msg,
                                          size_t msg_sz)
{
    uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_mech_cache_lock);
    for (mech_gpu_cache *c = g_mech_cache_head; c != NULL; c = c->next) {
        if (c->registry_id == rid) {
            pthread_mutex_unlock(&g_mech_cache_lock);
            return c;
        }
    }
    pthread_mutex_unlock(&g_mech_cache_lock);

    @autoreleasepool {
        NSMutableString *src = [NSMutableString stringWithCapacity:90000u];
        [src appendString:[NSString stringWithUTF8String:k_mech_msl_part1]];
        [src appendString:@"\n"];
        [src appendString:[NSString stringWithUTF8String:k_mech_msl_part2]];
        [src appendString:@"\n"];
        [src appendString:[NSString stringWithUTF8String:k_mech_msl_part3]];

        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                               options:opts
                                                 error:&err];
        if (lib == nil) {
            set_msg(msg, msg_sz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "Metal shader compile failed");
            return NULL;
        }
        mech_gpu_cache *nc =
            (mech_gpu_cache *)calloc(1u, sizeof(mech_gpu_cache));
        if (nc == NULL) {
            set_msg(msg, msg_sz, "out of memory");
            return NULL;
        }
        nc->registry_id = rid;
        for (int k = 0; k < K_COUNT; k++) {
            NSString *fn_name =
                [NSString stringWithUTF8String:k_mech_fn_names[k]];
            id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
            if (fn == nil) {
                set_msg(msg, msg_sz, "missing Metal kernel function");
                for (int j = 0; j < k; j++) nc->pso[j] = nil;
                free(nc);
                return NULL;
            }
            NSError *perr = nil;
            id<MTLComputePipelineState> pso =
                [dev newComputePipelineStateWithFunction:fn error:&perr];
            if (pso == nil) {
                set_msg(msg, msg_sz,
                        perr != nil ? perr.localizedDescription.UTF8String
                                    : "Metal PSO compile failed");
                for (int j = 0; j < k; j++) nc->pso[j] = nil;
                free(nc);
                return NULL;
            }
            nc->pso[k] = pso;
        }

        pthread_mutex_lock(&g_mech_cache_lock);
        for (mech_gpu_cache *c = g_mech_cache_head; c != NULL; c = c->next) {
            if (c->registry_id == rid) {
                pthread_mutex_unlock(&g_mech_cache_lock);
                for (int j = 0; j < K_COUNT; j++) nc->pso[j] = nil;
                free(nc);
                return c;
            }
        }
        nc->next = g_mech_cache_head;
        g_mech_cache_head = nc;
        pthread_mutex_unlock(&g_mech_cache_lock);
        return nc;
    }
}

static inline int pso_fits(const mech_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

static inline int pso_fits_sg32(const mech_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k].threadExecutionWidth == 32u &&
           c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

enum {
    SC_0 = 0,
    SC_1,
    SC_2,
    SC_3,
    SC_4,
    SC_5,
    SC_6,
    SC_7,
    SC_8,
    SC_9,
    SC_DUMMY,
    SC_PRIV_N
};
enum { SH_STAT = 0, SH_K0, SH_N };

@interface BmMechScratch : NSObject {
@public
    id<MTLBuffer> _priv[SC_PRIV_N];
    id<MTLBuffer> _sh[SH_N];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmMechScratch
@end

typedef struct mech_need {
    size_t priv[SC_PRIV_N];
    size_t sh[SH_N];
} mech_need;

static int sc_prepare(BmMechScratch *sc, id<MTLDevice> dev,
                      const mech_need *need)
{
    size_t tot = 0u;
    for (int i = 0; i < SC_PRIV_N; i++) {
        if (need->priv[i] > (size_t)UINT32_MAX) return 0;
        if (need->priv[i] > MECH_SCRATCH_MAX_TOTAL - tot) return 0;
        tot += need->priv[i];
    }
    for (int i = 0; i < SH_N; i++) {
        if (need->sh[i] > (size_t)UINT32_MAX) return 0;
        if (need->sh[i] > MECH_SCRATCH_MAX_TOTAL - tot) return 0;
        tot += need->sh[i];
    }
    for (int i = 0; i < SC_PRIV_N; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        if (sc->_priv[i] == nil || sc->_priv[i].length < req) {
            size_t len = req < 64u ? 64u : req;
            id<MTLBuffer> b =
                [dev newBufferWithLength:len
                                 options:MTLResourceStorageModePrivate];
            if (b == nil) return 0;
            sc->_priv[i] = b;
        }
    }
    for (int i = 0; i < SH_N; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        if (sc->_sh[i] == nil || sc->_sh[i].length < req) {
            size_t len = req < 64u ? 64u : req;
            id<MTLBuffer> b =
                [dev newBufferWithLength:len
                                 options:MTLResourceStorageModeShared];
            if (b == nil) return 0;
            sc->_sh[i] = b;
        }
    }
    return 1;
}

@interface BmMechScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmMechScratch *> *_slots;
}
- (BmMechScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmMechScratch *)slot;
@end

@implementation BmMechScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [NSMutableArray arrayWithCapacity:MECH_POOL_KEEP];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmMechScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = 0u; i < _slots.count; i++) {
        BmMechScratch *s = _slots[i];
        if (s.doneEvent.signaledValue >= s.doneSig) {
            [_slots removeObjectAtIndex:i];
            pthread_mutex_unlock(&_lock);
            return s;
        }
    }
    pthread_mutex_unlock(&_lock);
    BmMechScratch *ns = [[BmMechScratch alloc] init];
    if (ns == nil) return nil;
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (ev == nil) return nil;
    ns.doneEvent = ev;
    ns.doneSig = 0ull;
    return ns;
}
- (void)recycle:(BmMechScratch *)slot
{
    if (slot == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < MECH_POOL_KEEP) {
        [_slots addObject:slot];
    } else {
        for (NSUInteger i = 0u; i < _slots.count; i++) {
            BmMechScratch *s = _slots[i];
            if (s.doneEvent.signaledValue >= s.doneSig) {
                [_slots replaceObjectAtIndex:i withObject:slot];
                break;
            }
        }
    }
    pthread_mutex_unlock(&_lock);
}
@end

enum {
    MECHOP_FRAME3D = 0,
    MECHOP_SEISMIC = 1,
    MECHOP_BUCKLING = 2,
    MECHOP_RESPSPEC = 3,
    MECHOP_COUNT = 4
};

#define MECH_HETERO_SLOTS 8u

typedef struct mech_hetero_track {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double frac;
} mech_hetero_track;

struct bm_gpu_mech {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    mech_gpu_cache *cache;
    BmMechScratchPool *pool;
    bm_mech_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    mech_hetero_track tracks[MECHOP_COUNT][MECH_HETERO_SLOTS];
    uint32_t next_evict[MECHOP_COUNT];
};

static pthread_mutex_t g_mech_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static mech_gpu_cache *lazy_cache_build(bm_gpu_mech *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    mech_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_mech_build_lock);
    if (c->cache == NULL) {
        mech_gpu_cache *built = get_mech_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    mech_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_mech_build_lock);
    return out;
}

static mech_gpu_cache *lazy_cache_get(const bm_gpu_mech *ctx_in)
{
    return lazy_cache_build((bm_gpu_mech *)ctx_in, NULL, 0u);
}

static inline uint64_t mech_shape_key(uint32_t op, uint64_t a, uint64_t b,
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

static mech_hetero_track *hetero_find_locked(bm_gpu_mech *ctx, uint32_t op,
                                             uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < MECH_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % MECH_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    mech_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

static double hetero_choose_frac(bm_gpu_mech *ctx, uint32_t op, uint64_t key,
                                 double init_frac, int *is_probe_out,
                                 int *force_int_out)
{
    *is_probe_out = 0;
    *force_int_out = 0;
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f) {
        *force_int_out = 1;
        pthread_mutex_unlock(&ctx->cal_lock);
        return (double)ov;
    }
    mech_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    double f = tr->frac;
    if (tr->calls == 0u) {
        *is_probe_out = 1;
        *force_int_out = 1;
        f = init_frac;
    } else if (tr->calls == 1u && (f >= 0.20 || tr->gpu_alone_ns <= 0.0)) {
        *is_probe_out = 2;
        f = 1.0;
    } else if (tr->calls == 2u && tr->gpu_alone_ns > 0.0 &&
               tr->gpu_alone_ns < 1000000.0 &&
               tr->cpu_rate >= 0.35 * tr->gpu_rate && f < 0.70) {
        *is_probe_out = 2;
        f = 0.0;
    } else if (tr->calls == 3u && tr->gpu_alone_ns <= 0.0 && f >= 0.50) {
        *is_probe_out = 2;
        f = 1.0;
    } else if (tr->calls == 2u && f > 0.0 && f < 1.0) {
        *is_probe_out = 1;
    } else if (tr->recal != 0u) {
        *is_probe_out = 1;
        *force_int_out = 1;
        if (f <= 0.0) f = MECH_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = init_frac;
    } else if (tr->calls == MECH_HETERO_ALONE_TICK && f >= 0.50 && f < 1.0) {
        *is_probe_out = 2;
        f = 1.0;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_mech *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac,
                          int gpu_shadowed)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    mech_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    tr->calls++;
    tr->recal = ((tr->calls & (MECH_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;

    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            tr->gpu_rate = (tr->calls <= MECH_HETERO_CAL_CALLS ||
                            tr->gpu_rate <= 0.0)
                               ? r
                               : (1.0 - MECH_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     MECH_HETERO_RATE_ALPHA * r;
            if (tr->cpu_rate > 0.0 && tr->calls <= MECH_HETERO_CAL_CALLS) {
                double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
                if (nf < MECH_HETERO_MIN_FRAC) nf = 0.0;
                else if (nf > MECH_HETERO_MAX_FRAC) nf = 1.0;
                tr->frac = nf;
            }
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
            tr->cpu_rate = (tr->calls <= MECH_HETERO_CAL_CALLS ||
                            tr->cpu_rate <= 0.0)
                               ? r
                               : (1.0 - MECH_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     MECH_HETERO_RATE_ALPHA * r;
            if (tr->gpu_rate > 0.0 && tr->calls <= MECH_HETERO_CAL_CALLS) {
                double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
                if (nf < MECH_HETERO_MIN_FRAC) nf = 0.0;
                else if (nf > MECH_HETERO_MAX_FRAC) nf = 1.0;
                if (tr->gpu_alone_ns > 0.0 &&
                    tr->cpu_alone_ns < tr->gpu_alone_ns * 0.98 && nf < 0.30) {
                    nf = 0.0;
                }
                tr->frac = nf;
            }
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    if (g_items > 0u && c_items > 0u && g_ns > 0.0 && c_ns > 0.0) {
        double gr = (double)g_items / g_ns;
        double cr = (double)c_items / c_ns;
        if (!gpu_shadowed) {
            if (tr->gpu_rate <= 0.0 || tr->calls <= MECH_HETERO_CAL_CALLS ||
                gr > tr->gpu_rate * MECH_HETERO_SNAP_RATIO ||
                tr->gpu_rate > gr * MECH_HETERO_SNAP_RATIO) {
                tr->gpu_rate = gr;
            } else {
                tr->gpu_rate = (1.0 - MECH_HETERO_RATE_ALPHA) * tr->gpu_rate +
                               MECH_HETERO_RATE_ALPHA * gr;
            }
        }
        if (tr->cpu_rate <= 0.0 || tr->calls <= MECH_HETERO_CAL_CALLS ||
            cr > tr->cpu_rate * MECH_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * MECH_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - MECH_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           MECH_HETERO_RATE_ALPHA * cr;
        }
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (tr->gpu_alone_ns > 0.0 && wall_ns > tr->gpu_alone_ns * 1.03 &&
            tr->calls >= 3u) {
            nf = 1.0;
        } else if (tr->cpu_alone_ns > 0.0 &&
                   wall_ns > tr->cpu_alone_ns * 1.03 && tr->calls >= 3u) {
            nf = 0.0;
        } else {
            if (nf < MECH_HETERO_MIN_FRAC) nf = 0.0;
            else if (nf > MECH_HETERO_MAX_FRAC) nf = 1.0;
        }
        if (fabs(nf - tr->frac) >= MECH_HETERO_HYSTERESIS ||
            tr->calls <= MECH_HETERO_CAL_CALLS || nf == 0.0 || nf == 1.0) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static uint32_t hetero_align_cut(uint32_t total, double frac, uint64_t step,
                                 int force_interior)
{
    if (step == 0ull || step >= (uint64_t)total) {
        return frac >= 0.5 ? total : 0u;
    }
    if (!force_interior) {
        if (frac <= 0.0) return 0u;
        if (frac >= 1.0) return total;
    }
    uint64_t raw = (uint64_t)llround(frac * (double)total);
    uint64_t cut = ((raw + step / 2ull) / step) * step;
    if (cut == 0ull && (force_interior || frac > 0.0)) cut = step;
    if (cut >= (uint64_t)total && (force_interior || frac < 1.0)) {
        cut = (((uint64_t)total - 1ull) / step) * step;
    }
    return (uint32_t)cut;
}

// ---------------------------------------------------------------------------
// Lifecycle & Split Override
// ---------------------------------------------------------------------------

bm_status bm_gpu_mech_create(void *device, void *queue, bm_mech_mode mode,
                             bm_gpu_mech **out, char *message,
                             size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid mech create argument");
        return BM_ERR_ARG;
    }
    *out = NULL;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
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
            set_msg(message, message_size, "failed to create command queue");
            return BM_ERR_METAL;
        }
    } else if (q.device != dev) {
        set_msg(message, message_size, "command queue device mismatch");
        return BM_ERR_ARG;
    }
    BmMechScratchPool *pool = [[BmMechScratchPool alloc] init];
    if (pool == nil) {
        set_msg(message, message_size, "failed to allocate scratch pool");
        return BM_ERR_MEMORY;
    }
    bm_gpu_mech *ctx = (bm_gpu_mech *)calloc(1u, sizeof(bm_gpu_mech));
    if (ctx == NULL) {
        set_msg(message, message_size, "out of memory");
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
    if (mode != BM_MECH_CPU && mode != BM_MECH_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_mech_free(ctx);
        return BM_ERR_METAL;
    }
    *out = ctx;
    return BM_OK;
}

void bm_gpu_mech_free(bm_gpu_mech *ctx)
{
    if (ctx == NULL) return;
    pthread_mutex_destroy(&ctx->cal_lock);
    ctx->pool = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    free(ctx);
}

bm_status bm_gpu_mech_set_split(bm_gpu_mech *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1 Public GPU & HETERO API: frame3d
// ---------------------------------------------------------------------------

static bm_status frame3d_validate_bufs(
    id<MTLDevice> dev, bm_mech_buf node_xyz_in, bm_mech_buf elem_nodes_in,
    bm_mech_buf elem_props_in, bm_mech_buf bc_mask_in, bm_mech_buf loads_in,
    bm_mech_buf disp_out, bm_mech_buf elem_forces_out,
    bm_mech_buf elem_stress_out, bm_mech_buf reactions_out, bm_mech_buf summary,
    const bm_mech_frame3d_params *params, int *any_priv_out)
{
    uint32_t B = params->batch, N = params->n_nodes, M = params->n_elems;
    uint32_t D = 6u * N;
    int sh = (params->flags & BM_MECH_FRAME3D_FLAG_SHARED_TOPO) != 0u;
    size_t tB = sh ? 1u : (size_t)B;

    id<MTLBuffer> b_xyz = (__bridge id<MTLBuffer>)node_xyz_in.buf;
    id<MTLBuffer> b_en = (__bridge id<MTLBuffer>)elem_nodes_in.buf;
    id<MTLBuffer> b_ep = (__bridge id<MTLBuffer>)elem_props_in.buf;
    id<MTLBuffer> b_bc = (__bridge id<MTLBuffer>)bc_mask_in.buf;
    id<MTLBuffer> b_ld = (__bridge id<MTLBuffer>)loads_in.buf;
    id<MTLBuffer> b_dp = (__bridge id<MTLBuffer>)disp_out.buf;
    id<MTLBuffer> b_ef = (__bridge id<MTLBuffer>)elem_forces_out.buf;
    id<MTLBuffer> b_es = (__bridge id<MTLBuffer>)elem_stress_out.buf;
    id<MTLBuffer> b_rc = (__bridge id<MTLBuffer>)reactions_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_xyz, node_xyz_in.off, tB * N * 12u) ||
        !check_range(dev, b_en, elem_nodes_in.off, tB * M * 8u) ||
        !check_range(dev, b_ep, elem_props_in.off, tB * M * 48u) ||
        !check_range(dev, b_bc, bc_mask_in.off, tB * D * 4u) ||
        !check_range(dev, b_ld, loads_in.off, (size_t)B * D * 4u) ||
        !check_range(dev, b_dp, disp_out.off, (size_t)B * D * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_ef != nil &&
        !check_range(dev, b_ef, elem_forces_out.off, (size_t)B * M * 48u)) {
        return BM_ERR_ARG;
    }
    if (b_es != nil &&
        !check_range(dev, b_es, elem_stress_out.off, (size_t)B * M * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_rc != nil &&
        !check_range(dev, b_rc, reactions_out.off, (size_t)B * D * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, MECH_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const mech_mtl_range outs[] = {
        {b_dp, disp_out.off, (size_t)B * D * 4u},
        {b_ef, elem_forces_out.off, b_ef != nil ? (size_t)B * M * 48u : 0u},
        {b_es, elem_stress_out.off, b_es != nil ? (size_t)B * M * 4u : 0u},
        {b_rc, reactions_out.off, b_rc != nil ? (size_t)B * D * 4u : 0u},
        {b_sm, summary.off, b_sm != nil ? MECH_SUM_BYTES : 0u},
    };
    const mech_mtl_range ins[] = {
        {b_xyz, node_xyz_in.off, tB * N * 12u},
        {b_en, elem_nodes_in.off, tB * M * 8u},
        {b_ep, elem_props_in.off, tB * M * 48u},
        {b_bc, bc_mask_in.off, tB * D * 4u},
        {b_ld, loads_in.off, (size_t)B * D * 4u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_xyz) || is_private_buf(b_en) ||
                        is_private_buf(b_ep) || is_private_buf(b_bc) ||
                        is_private_buf(b_ld) || is_private_buf(b_dp) ||
                        is_private_buf(b_ef) || is_private_buf(b_es) ||
                        is_private_buf(b_rc) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status frame3d_encode_range(
    bm_gpu_mech *ctx, id<MTLCommandBuffer> cb, BmMechScratch *sc,
    bm_mech_buf node_xyz_in, bm_mech_buf elem_nodes_in,
    bm_mech_buf elem_props_in, bm_mech_buf bc_mask_in, bm_mech_buf loads_in,
    bm_mech_buf disp_out, bm_mech_buf elem_forces_out,
    bm_mech_buf elem_stress_out, bm_mech_buf reactions_out, bm_mech_buf summary,
    const bm_mech_frame3d_params *params, uint32_t b0, uint32_t b1,
    int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0, N = params->n_nodes, M = params->n_elems;
    uint32_t D = 6u * N;
    size_t d2 = (size_t)D * D;
    int use_sg32 = (N <= 32u && M <= 64u);
    size_t sm_cap = use_sg32 ? (N <= 16u ? 3840u : 5376u) : 6400u;

    mech_need need;
    memset(&need, 0, sizeof need);
    // Only allocate fallback device K scratch when full D^2 can exceed SRAM cap
    if (d2 > sm_cap) {
        if ((size_t)span > ((size_t)UINT32_MAX / 4u) / d2) return BM_ERR_MEMORY;
        need.priv[SC_0] = (size_t)span * d2 * 4u;
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(MechStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const mech_gpu_cache *c = lazy_cache_get(ctx);
    int k_solve = use_sg32 ? K_FRAME3D_SG32 : K_FRAME3D_SOLVE;
    uint32_t tg_sz = use_sg32 ? 32u : 128u;
    if (!pso_fits(c, K_FRAME3D_VAL, 256u) ||
        !pso_fits_sg32(c, k_solve, tg_sz) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(MechStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    MechFrameP fp;
    memset(&fp, 0, sizeof fp);
    fp.b_start = b0; fp.b_end = b1; fp.N = N; fp.M = M; fp.D = D;
    fp.mask =
        ((params->flags & BM_MECH_FRAME3D_FLAG_SHARED_TOPO) != 0u ? 1u : 0u) |
        (elem_forces_out.buf != NULL ? 2u : 0u) |
        (elem_stress_out.buf != NULL ? 4u : 0u) |
        (reactions_out.buf != NULL ? 8u : 0u);

    uint32_t val_tgs = div_up(span * M, 64u);
    if (val_tgs > 256u) val_tgs = 256u;
    [enc setComputePipelineState:c->pso[K_FRAME3D_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)node_xyz_in.buf offset:node_xyz_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)elem_nodes_in.buf offset:elem_nodes_in.off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)elem_props_in.buf offset:elem_props_in.off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)bc_mask_in.buf offset:bc_mask_in.off atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)loads_in.buf offset:loads_in.off atIndex:4];
    [enc setBuffer:stat_buf offset:0 atIndex:5];
    [enc setBytes:&fp length:sizeof fp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    size_t sm_floats = d2 < sm_cap ? d2 : sm_cap;
    size_t tg_floats = use_sg32 ? ((size_t)M * 16u + sm_floats) : sm_floats;
    size_t tg_bytes = ((tg_floats * 4u) + 15u) & ~15u;
    [enc setComputePipelineState:c->pso[k_solve]];
    [enc setBuffer:(__bridge id<MTLBuffer>)node_xyz_in.buf offset:node_xyz_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)elem_nodes_in.buf offset:elem_nodes_in.off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)elem_props_in.buf offset:elem_props_in.off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)bc_mask_in.buf offset:bc_mask_in.off atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)loads_in.buf offset:loads_in.off atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)disp_out.buf offset:disp_out.off atIndex:5];
    [enc setBuffer:(elem_forces_out.buf ? (__bridge id<MTLBuffer>)elem_forces_out.buf : dummy)
            offset:(elem_forces_out.buf ? elem_forces_out.off : 0u) atIndex:6];
    [enc setBuffer:(elem_stress_out.buf ? (__bridge id<MTLBuffer>)elem_stress_out.buf : dummy)
            offset:(elem_stress_out.buf ? elem_stress_out.off : 0u) atIndex:7];
    [enc setBuffer:(reactions_out.buf ? (__bridge id<MTLBuffer>)reactions_out.buf : dummy)
            offset:(reactions_out.buf ? reactions_out.off : 0u) atIndex:8];
    [enc setBuffer:(d2 > sm_cap ? sc->_priv[SC_0] : dummy) offset:0 atIndex:9];
    [enc setBuffer:stat_buf offset:0 atIndex:10];
    [enc setBytes:&fp length:sizeof fp atIndex:11];
    [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)((size_t)span * D), 1u, span,
                           (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)disp_out.buf
                offset:disp_out.off + (size_t)b0 * D * 4u atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_mech_frame3d_f32_encode(
    bm_gpu_mech *ctx, void *cb_ptr, bm_mech_buf node_xyz_in,
    bm_mech_buf elem_nodes_in, bm_mech_buf elem_props_in,
    bm_mech_buf bc_mask_in, bm_mech_buf loads_in, bm_mech_buf disp_out,
    bm_mech_buf elem_forces_out, bm_mech_buf elem_stress_out,
    bm_mech_buf reactions_out, bm_mech_buf summary,
    const bm_mech_frame3d_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_mech_frame3d_params_check(params);
    if (st != BM_OK) return st;
    st = frame3d_validate_bufs(ctx->dev, node_xyz_in, elem_nodes_in,
                               elem_props_in, bc_mask_in, loads_in, disp_out,
                               elem_forces_out, elem_stress_out, reactions_out,
                               summary, params, NULL);
    if (st != BM_OK) return st;

    BmMechScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = frame3d_encode_range(ctx, cb, sc, node_xyz_in, elem_nodes_in,
                              elem_props_in, bc_mask_in, loads_in, disp_out,
                              elem_forces_out, elem_stress_out, reactions_out,
                              summary, params, 0u, params->batch, 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_mech_frame3d_f32(
    bm_gpu_mech *ctx, bm_mech_buf node_xyz_in, bm_mech_buf elem_nodes_in,
    bm_mech_buf elem_props_in, bm_mech_buf bc_mask_in, bm_mech_buf loads_in,
    bm_mech_buf disp_out, bm_mech_buf elem_forces_out,
    bm_mech_buf elem_stress_out, bm_mech_buf reactions_out,
    const bm_mech_frame3d_params *params, bm_mech_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mech_frame3d_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_mech_buf null_b = {NULL, 0u};
    st = frame3d_validate_bufs(ctx->dev, node_xyz_in, elem_nodes_in,
                               elem_props_in, bc_mask_in, loads_in, disp_out,
                               elem_forces_out, elem_stress_out, reactions_out,
                               null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_mech_mode eff = ctx->mode;
    if ((eff == BM_MECH_CPU || eff == BM_MECH_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, N = params->n_nodes, M = params->n_elems;
    uint32_t D = 6u * N;
    if (eff == BM_MECH_AUTO) {
        if (any_priv) eff = BM_MECH_GPU;
        else if (B >= 64u) eff = BM_MECH_HETERO;
        else if (B >= 16u && N >= 8u) eff = BM_MECH_GPU;
        else eff = BM_MECH_CPU;
    }

    const float *p_xyz = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)node_xyz_in.buf).contents + node_xyz_in.off);
    const uint32_t *p_en = any_priv ? NULL : (const uint32_t *)((const uint8_t *)((__bridge id<MTLBuffer>)elem_nodes_in.buf).contents + elem_nodes_in.off);
    const float *p_ep = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)elem_props_in.buf).contents + elem_props_in.off);
    const uint32_t *p_bc = any_priv ? NULL : (const uint32_t *)((const uint8_t *)((__bridge id<MTLBuffer>)bc_mask_in.buf).contents + bc_mask_in.off);
    const float *p_ld = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)loads_in.buf).contents + loads_in.off);
    float *p_dp = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)disp_out.buf).contents + disp_out.off);
    float *p_ef = (!any_priv && elem_forces_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)elem_forces_out.buf).contents + elem_forces_out.off) : NULL;
    float *p_es = (!any_priv && elem_stress_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)elem_stress_out.buf).contents + elem_stress_out.off) : NULL;
    float *p_rc = (!any_priv && reactions_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)reactions_out.buf).contents + reactions_out.off) : NULL;

    if (eff == BM_MECH_CPU) {
        return bm_cpu_mech_frame3d_f32(p_xyz, p_en, p_ep, p_bc, p_ld, p_dp,
                                       p_ef, p_es, p_rc, params, info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.72;
    if (eff == BM_MECH_HETERO) {
        uint64_t step = cacheline_step_u64((uint64_t)D * 4ull);
        if (elem_forces_out.buf) step = lcm_u64(step, cacheline_step_u64((uint64_t)M * 48ull));
        if (elem_stress_out.buf) step = lcm_u64(step, cacheline_step_u64((uint64_t)M * 4ull));
        key = mech_shape_key(MECHOP_FRAME3D, B, N, M, params->flags);
        double frac = hetero_choose_frac(ctx, MECHOP_FRAME3D, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(B, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_mech_frame3d_f32(p_xyz, p_en, p_ep, p_bc, p_ld, p_dp,
                                         p_ef, p_es, p_rc, params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, MECHOP_FRAME3D, key, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmMechScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = frame3d_encode_range(ctx, cb, sc, node_xyz_in, elem_nodes_in,
                              elem_props_in, bc_mask_in, loads_in, disp_out,
                              elem_forces_out, elem_stress_out, reactions_out,
                              null_b, params, 0u, g_cnt,
                              (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0, cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_mech_cpu_frame3d_range(
            p_xyz, p_en, p_ep, p_bc, p_ld, p_dp, p_ef, p_es, p_rc, params,
            g_cnt, B, info ? &c_tot : NULL, info ? &c_sc : NULL,
            info ? &c_ss : NULL, info ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > MECH_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL || (eff == BM_MECH_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9 : (double)(wall1 - wall0);
    }
    MechStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_MECH_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, MECHOP_FRAME3D, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && gpu_ns <= 0.0);
    }
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        if (any_priv) {
            g_tot = (double)st_out.total_val; g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss; g_pk = (double)st_out.peak_val;
        } else {
            host_rms_peak_f32(p_dp, (size_t)g_cnt * D, 1u, &g_tot, &g_sc, &g_ss,
                              &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt; info->cpu_items = c_cnt;
        info->total_value = g_tot + c_tot;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * (double)D));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2 Public GPU API: plate (Single-CB Mindlin-Reissner MITC4)
// ---------------------------------------------------------------------------

static bm_status plate_validate_bufs(
    id<MTLDevice> dev, bm_mech_buf pressure_in, bm_mech_buf disp_out,
    bm_mech_buf moments_out, bm_mech_buf shears_out, bm_mech_buf summary,
    const bm_mech_plate_params *params, int *any_priv_out)
{
    size_t nn = (size_t)params->nx * params->ny, nd = 3u * nn;
    id<MTLBuffer> b_pr = (__bridge id<MTLBuffer>)pressure_in.buf;
    id<MTLBuffer> b_dp = (__bridge id<MTLBuffer>)disp_out.buf;
    id<MTLBuffer> b_mm = (__bridge id<MTLBuffer>)moments_out.buf;
    id<MTLBuffer> b_sh = (__bridge id<MTLBuffer>)shears_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_pr, pressure_in.off, nn * 4u) ||
        !check_range(dev, b_dp, disp_out.off, nd * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_mm != nil && !check_range(dev, b_mm, moments_out.off, nd * 4u))
        return BM_ERR_ARG;
    if (b_sh != nil && !check_range(dev, b_sh, shears_out.off, 2u * nn * 4u))
        return BM_ERR_ARG;
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, MECH_SUM_BYTES))
        return BM_ERR_ARG;

    const mech_mtl_range outs[] = {
        {b_dp, disp_out.off, nd * 4u},
        {b_mm, moments_out.off, b_mm != nil ? nd * 4u : 0u},
        {b_sh, shears_out.off, b_sh != nil ? 2u * nn * 4u : 0u},
        {b_sm, summary.off, b_sm != nil ? MECH_SUM_BYTES : 0u},
    };
    const mech_mtl_range ins[] = {{b_pr, pressure_in.off, nn * 4u}};
    if (check_mtl_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_pr) || is_private_buf(b_dp) ||
                        is_private_buf(b_mm) || is_private_buf(b_sh) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static void plate_encode_vcycle(
    id<MTLComputeCommandEncoder> enc, const mech_gpu_cache *c,
    const MechPlateP *lvs, int lvl, int n_lvs, id<MTLBuffer> u_buf,
    size_t u_off, id<MTLBuffer> f_buf, size_t f_off, id<MTLBuffer> ku_buf,
    size_t ku_off, id<MTLBuffer> mg_pool, const size_t *u_offs,
    const size_t *f_offs, const size_t *t_offs, id<MTLBuffer> part_buf,
    id<MTLBuffer> cg_buf, id<MTLBuffer> stat_buf)
{
    const MechPlateP *lv = &lvs[lvl];
    uint32_t nd = 3u * lv->nx * lv->ny;
    uint32_t gx = div_up(lv->nx, 16u), gy = div_up(lv->ny, 16u);
    MTLSize tg16 = MTLSizeMake(16u, 16u, 1u);
    MTLSize grid = MTLSizeMake(gx, gy, 1u);

    // Zero u at this level
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:u_buf offset:u_off atIndex:0];
    [enc setBytes:&nd length:sizeof nd atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nd, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    uint32_t mode_nosum = 2u; // check converged, no dot product
    if (lvl == n_lvs - 1) {
        for (int s = 0; s < 24; s++) {
            [enc setComputePipelineState:c->pso[K_PLATE_AP]];
            [enc setBuffer:u_buf offset:u_off atIndex:0];
            [enc setBuffer:ku_buf offset:ku_off atIndex:1];
            [enc setBuffer:part_buf offset:0 atIndex:2];
            [enc setBuffer:cg_buf offset:0 atIndex:3];
            [enc setBuffer:stat_buf offset:0 atIndex:4];
            [enc setBytes:lv length:sizeof(*lv) atIndex:5];
            [enc setBytes:&mode_nosum length:sizeof mode_nosum atIndex:6];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg16];

            [enc setComputePipelineState:c->pso[K_PLATE_MG_SMOOTH]];
            [enc setBuffer:u_buf offset:u_off atIndex:0];
            [enc setBuffer:f_buf offset:f_off atIndex:1];
            [enc setBuffer:ku_buf offset:ku_off atIndex:2];
            [enc setBuffer:cg_buf offset:0 atIndex:3];
            [enc setBuffer:stat_buf offset:0 atIndex:4];
            [enc setBytes:lv length:sizeof(*lv) atIndex:5];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg16];
        }
        return;
    }

    // 2 pre-smooth sweeps
    for (int s = 0; s < 2; s++) {
        [enc setComputePipelineState:c->pso[K_PLATE_AP]];
        [enc setBuffer:u_buf offset:u_off atIndex:0];
        [enc setBuffer:ku_buf offset:ku_off atIndex:1];
        [enc setBuffer:part_buf offset:0 atIndex:2];
        [enc setBuffer:cg_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:lv length:sizeof(*lv) atIndex:5];
        [enc setBytes:&mode_nosum length:sizeof mode_nosum atIndex:6];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg16];

        [enc setComputePipelineState:c->pso[K_PLATE_MG_SMOOTH]];
        [enc setBuffer:u_buf offset:u_off atIndex:0];
        [enc setBuffer:f_buf offset:f_off atIndex:1];
        [enc setBuffer:ku_buf offset:ku_off atIndex:2];
        [enc setBuffer:cg_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:lv length:sizeof(*lv) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg16];
    }

    // Residual ku = K * u, then restrict (f - ku) -> fc
    [enc setComputePipelineState:c->pso[K_PLATE_AP]];
    [enc setBuffer:u_buf offset:u_off atIndex:0];
    [enc setBuffer:ku_buf offset:ku_off atIndex:1];
    [enc setBuffer:part_buf offset:0 atIndex:2];
    [enc setBuffer:cg_buf offset:0 atIndex:3];
    [enc setBuffer:stat_buf offset:0 atIndex:4];
    [enc setBytes:lv length:sizeof(*lv) atIndex:5];
    [enc setBytes:&mode_nosum length:sizeof mode_nosum atIndex:6];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg16];

    MTLSize cgrid = MTLSizeMake(div_up(lv->cnx, 16u), div_up(lv->cny, 16u), 1u);
    [enc setComputePipelineState:c->pso[K_PLATE_MG_RESTRICT]];
    [enc setBuffer:f_buf offset:f_off atIndex:0];
    [enc setBuffer:ku_buf offset:ku_off atIndex:1];
    [enc setBuffer:mg_pool offset:f_offs[lvl + 1] atIndex:2];
    [enc setBuffer:cg_buf offset:0 atIndex:3];
    [enc setBuffer:stat_buf offset:0 atIndex:4];
    [enc setBytes:lv length:sizeof(*lv) atIndex:5];
    [enc dispatchThreadgroups:cgrid threadsPerThreadgroup:tg16];

    plate_encode_vcycle(enc, c, lvs, lvl + 1, n_lvs, mg_pool, u_offs[lvl + 1],
                        mg_pool, f_offs[lvl + 1], mg_pool, t_offs[lvl + 1],
                        mg_pool, u_offs, f_offs, t_offs, part_buf, cg_buf,
                        stat_buf);

    // Prolongate uc -> u += P uc
    [enc setComputePipelineState:c->pso[K_PLATE_MG_PROLONG]];
    [enc setBuffer:u_buf offset:u_off atIndex:0];
    [enc setBuffer:mg_pool offset:u_offs[lvl + 1] atIndex:1];
    [enc setBuffer:cg_buf offset:0 atIndex:2];
    [enc setBuffer:stat_buf offset:0 atIndex:3];
    [enc setBytes:lv length:sizeof(*lv) atIndex:4];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg16];

    // 2 post-smooth sweeps
    for (int s = 0; s < 2; s++) {
        [enc setComputePipelineState:c->pso[K_PLATE_AP]];
        [enc setBuffer:u_buf offset:u_off atIndex:0];
        [enc setBuffer:ku_buf offset:ku_off atIndex:1];
        [enc setBuffer:part_buf offset:0 atIndex:2];
        [enc setBuffer:cg_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:lv length:sizeof(*lv) atIndex:5];
        [enc setBytes:&mode_nosum length:sizeof mode_nosum atIndex:6];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg16];

        [enc setComputePipelineState:c->pso[K_PLATE_MG_SMOOTH]];
        [enc setBuffer:u_buf offset:u_off atIndex:0];
        [enc setBuffer:f_buf offset:f_off atIndex:1];
        [enc setBuffer:ku_buf offset:ku_off atIndex:2];
        [enc setBuffer:cg_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:lv length:sizeof(*lv) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg16];
    }
}

static bm_status plate_encode_core(
    bm_gpu_mech *ctx, id<MTLCommandBuffer> cb, BmMechScratch *sc,
    bm_mech_buf pressure_in, bm_mech_buf disp_out, bm_mech_buf moments_out,
    bm_mech_buf shears_out, bm_mech_buf summary,
    const bm_mech_plate_params *params, int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t nx = params->nx, ny = params->ny;
    size_t nn = (size_t)nx * ny, nd = 3u * nn;
    uint32_t gx = div_up(nx, 16u), gy = div_up(ny, 16u);
    uint32_t n_tgs = gx * gy;

    double kappa =
        params->shear_kappa == 0.0f ? (5.0 / 6.0) : (double)params->shear_kappa;
    double E = (double)params->young_e, nu = (double)params->poisson_nu;
    double h = (double)params->thickness;
    double D = E * h * h * h / (12.0 * (1.0 - nu * nu));
    double S = kappa * (E / (2.0 * (1.0 + nu))) * h;

    int use_mg = (params->flags & BM_MECH_PLATE_FLAG_MG) != 0u;
    MechPlateP lvs[12];
    int n_lvs = 1;
    memset(&lvs[0], 0, sizeof lvs[0]);
    lvs[0].nx = nx; lvs[0].ny = ny;
    memcpy(lvs[0].bc, params->bc_edges, sizeof lvs[0].bc);
    lvs[0].max_iters = params->max_iters;
    lvs[0].n_tgs = n_tgs;
    double hx = (double)params->lx / (double)(nx - 1u);
    double hy = (double)params->ly / (double)(ny - 1u);
    lvs[0].hx = (float)hx; lvs[0].hy = (float)hy;
    lvs[0].D = (float)D; lvs[0].nu = (float)nu; lvs[0].S = (float)S;
    lvs[0].tol = params->tol == 0.0f ? 1e-6f : params->tol;
    lvs[0].omega = 0.55f;
    bm_mech_build_plate_mitc4(hx, hy, E, nu, h, kappa, params->bc_edges,
                              lvs[0].ke, lvs[0].w_int, lvs[0].minv);
    if (use_mg) {
        while (n_lvs < 12) {
            uint32_t ex = lvs[n_lvs - 1].nx - 1u, ey = lvs[n_lvs - 1].ny - 1u;
            if ((ex & 1u) != 0u || (ey & 1u) != 0u || ex < 4u || ey < 4u) break;
            uint32_t cnx = ex / 2u + 1u, cny = ey / 2u + 1u;
            lvs[n_lvs - 1].cnx = cnx; lvs[n_lvs - 1].cny = cny;
            memset(&lvs[n_lvs], 0, sizeof lvs[n_lvs]);
            lvs[n_lvs].nx = cnx; lvs[n_lvs].ny = cny;
            memcpy(lvs[n_lvs].bc, params->bc_edges, sizeof lvs[n_lvs].bc);
            double chx = (double)params->lx / (double)(cnx - 1u);
            double chy = (double)params->ly / (double)(cny - 1u);
            lvs[n_lvs].hx = (float)chx; lvs[n_lvs].hy = (float)chy;
            lvs[n_lvs].D = (float)D; lvs[n_lvs].nu = (float)nu;
            lvs[n_lvs].S = (float)S; lvs[n_lvs].omega = 0.55f;
            bm_mech_build_plate_mitc4(chx, chy, E, nu, h, kappa,
                                      params->bc_edges, lvs[n_lvs].ke,
                                      lvs[n_lvs].w_int, lvs[n_lvs].minv);
            n_lvs++;
        }
        if (n_lvs == 1) use_mg = 0;
    }
    lvs[0].mask =
        ((params->flags & BM_MECH_PLATE_FLAG_FIXED_ITERS) != 0u ? 1u : 0u) |
        (moments_out.buf != NULL ? 2u : 0u) |
        (shears_out.buf != NULL ? 4u : 0u) | (use_mg ? 8u : 0u);

    size_t mg_u_offs[12] = {0}, mg_f_offs[12] = {0}, mg_t_offs[12] = {0};
    size_t mg_bytes = 0u;
    if (use_mg) {
        for (int l = 1; l < n_lvs; l++) {
            size_t b_l = ((3u * (size_t)lvs[l].nx * lvs[l].ny * 4u) + 15u) & ~15u;
            mg_u_offs[l] = mg_bytes; mg_bytes += b_l;
            mg_f_offs[l] = mg_bytes; mg_bytes += b_l;
            mg_t_offs[l] = mg_bytes; mg_bytes += b_l;
        }
    }

    mech_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = nd * 4u; // r_buf
    need.priv[SC_1] = nd * 4u; // p_buf
    need.priv[SC_2] = nd * 4u; // ap_buf
    need.priv[SC_3] = (size_t)n_tgs * 16u; // float4 part
    need.priv[SC_4] = sizeof(MechCgStateHost);
    if (use_mg) {
        need.priv[SC_5] = nd * 4u; // z_buf
        need.priv[SC_6] = mg_bytes;
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(MechStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const mech_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits_sg32(c, K_PLATE_INIT, 256u) ||
        !pso_fits_sg32(c, K_PLATE_AP, 256u) ||
        !pso_fits_sg32(c, K_PLATE_UPD_UR, 256u) ||
        !pso_fits_sg32(c, K_PLATE_RED_ALPHA, 256u) ||
        !pso_fits_sg32(c, K_PLATE_RED_BETA, 256u) ||
        !pso_fits(c, K_PLATE_UPD_P, 256u) ||
        !pso_fits(c, K_PLATE_RECOVER, 256u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> r_buf = sc->_priv[SC_0];
    id<MTLBuffer> p_buf = sc->_priv[SC_1];
    id<MTLBuffer> ap_buf = sc->_priv[SC_2];
    id<MTLBuffer> part_buf = sc->_priv[SC_3];
    id<MTLBuffer> cg_buf = sc->_priv[SC_4];
    id<MTLBuffer> z_buf = use_mg ? sc->_priv[SC_5] : dummy;
    id<MTLBuffer> mg_pool = use_mg ? sc->_priv[SC_6] : dummy;

    uint32_t zcnt = (uint32_t)(sizeof(MechStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    MTLSize tg16 = MTLSizeMake(16u, 16u, 1u);
    MTLSize grid = MTLSizeMake(gx, gy, 1u);

    [enc setComputePipelineState:c->pso[K_PLATE_INIT]];
    [enc setBuffer:(__bridge id<MTLBuffer>)pressure_in.buf offset:pressure_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)disp_out.buf offset:disp_out.off atIndex:1];
    [enc setBuffer:r_buf offset:0 atIndex:2];
    [enc setBuffer:p_buf offset:0 atIndex:3];
    [enc setBuffer:part_buf offset:0 atIndex:4];
    [enc setBuffer:stat_buf offset:0 atIndex:5];
    [enc setBytes:&lvs[0] length:sizeof lvs[0] atIndex:6];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg16];

    [enc setComputePipelineState:c->pso[K_PLATE_INIT_RED]];
    [enc setBuffer:part_buf offset:0 atIndex:0];
    [enc setBuffer:cg_buf offset:0 atIndex:1];
    [enc setBuffer:stat_buf offset:0 atIndex:2];
    [enc setBytes:&lvs[0] length:sizeof lvs[0] atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (use_mg) {
        // Initial p = V-cycle(r), rz = r . p
        plate_encode_vcycle(enc, c, lvs, 0, n_lvs, p_buf, 0u, r_buf, 0u, ap_buf,
                            0u, mg_pool, mg_u_offs, mg_f_offs, mg_t_offs,
                            part_buf, cg_buf, stat_buf);
        [enc setComputePipelineState:c->pso[K_PLATE_DOT_RZ]];
        [enc setBuffer:r_buf offset:0 atIndex:0];
        [enc setBuffer:p_buf offset:0 atIndex:1];
        [enc setBuffer:part_buf offset:0 atIndex:2];
        [enc setBuffer:cg_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&lvs[0] length:sizeof lvs[0] atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg16];

        uint32_t init_only = 1u;
        [enc setComputePipelineState:c->pso[K_PLATE_RED_BETA]];
        [enc setBuffer:part_buf offset:0 atIndex:0];
        [enc setBuffer:cg_buf offset:0 atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&lvs[0] length:sizeof lvs[0] atIndex:3];
        [enc setBytes:&init_only length:sizeof init_only atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    uint32_t mode_ap_dot = 3u; // compute dot + check converged
    uint32_t init_zero = 0u;
    for (uint32_t it = 0u; it < params->max_iters; it++) {
        [enc setComputePipelineState:c->pso[K_PLATE_AP]];
        [enc setBuffer:p_buf offset:0 atIndex:0];
        [enc setBuffer:ap_buf offset:0 atIndex:1];
        [enc setBuffer:part_buf offset:0 atIndex:2];
        [enc setBuffer:cg_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&lvs[0] length:sizeof lvs[0] atIndex:5];
        [enc setBytes:&mode_ap_dot length:sizeof mode_ap_dot atIndex:6];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg16];

        [enc setComputePipelineState:c->pso[K_PLATE_RED_ALPHA]];
        [enc setBuffer:part_buf offset:0 atIndex:0];
        [enc setBuffer:cg_buf offset:0 atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&lvs[0] length:sizeof lvs[0] atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_PLATE_UPD_UR]];
        [enc setBuffer:(__bridge id<MTLBuffer>)disp_out.buf offset:disp_out.off atIndex:0];
        [enc setBuffer:r_buf offset:0 atIndex:1];
        [enc setBuffer:p_buf offset:0 atIndex:2];
        [enc setBuffer:ap_buf offset:0 atIndex:3];
        [enc setBuffer:part_buf offset:0 atIndex:4];
        [enc setBuffer:cg_buf offset:0 atIndex:5];
        [enc setBuffer:stat_buf offset:0 atIndex:6];
        [enc setBytes:&lvs[0] length:sizeof lvs[0] atIndex:7];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg16];

        if (it + 1u == params->max_iters && !use_mg) {
            [enc setComputePipelineState:c->pso[K_PLATE_RED_BETA]];
            [enc setBuffer:part_buf offset:0 atIndex:0];
            [enc setBuffer:cg_buf offset:0 atIndex:1];
            [enc setBuffer:stat_buf offset:0 atIndex:2];
            [enc setBytes:&lvs[0] length:sizeof lvs[0] atIndex:3];
            [enc setBytes:&init_zero length:sizeof init_zero atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            break;
        }

        if (use_mg) {
            plate_encode_vcycle(enc, c, lvs, 0, n_lvs, z_buf, 0u, r_buf, 0u,
                                ap_buf, 0u, mg_pool, mg_u_offs, mg_f_offs,
                                mg_t_offs, part_buf, cg_buf, stat_buf);
            [enc setComputePipelineState:c->pso[K_PLATE_DOT_RZ]];
            [enc setBuffer:r_buf offset:0 atIndex:0];
            [enc setBuffer:z_buf offset:0 atIndex:1];
            [enc setBuffer:part_buf offset:0 atIndex:2];
            [enc setBuffer:cg_buf offset:0 atIndex:3];
            [enc setBuffer:stat_buf offset:0 atIndex:4];
            [enc setBytes:&lvs[0] length:sizeof lvs[0] atIndex:5];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg16];
        }

        [enc setComputePipelineState:c->pso[K_PLATE_RED_BETA]];
        [enc setBuffer:part_buf offset:0 atIndex:0];
        [enc setBuffer:cg_buf offset:0 atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&lvs[0] length:sizeof lvs[0] atIndex:3];
        [enc setBytes:&init_zero length:sizeof init_zero atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        if (it + 1u < params->max_iters) {
            [enc setComputePipelineState:c->pso[K_PLATE_UPD_P]];
            [enc setBuffer:p_buf offset:0 atIndex:0];
            [enc setBuffer:r_buf offset:0 atIndex:1];
            [enc setBuffer:z_buf offset:0 atIndex:2];
            [enc setBuffer:cg_buf offset:0 atIndex:3];
            [enc setBuffer:stat_buf offset:0 atIndex:4];
            [enc setBytes:&lvs[0] length:sizeof lvs[0] atIndex:5];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg16];
        }
    }

    [enc setComputePipelineState:c->pso[K_PLATE_RECOVER]];
    [enc setBuffer:(__bridge id<MTLBuffer>)disp_out.buf offset:disp_out.off atIndex:0];
    [enc setBuffer:(moments_out.buf ? (__bridge id<MTLBuffer>)moments_out.buf : dummy)
            offset:(moments_out.buf ? moments_out.off : 0u) atIndex:1];
    [enc setBuffer:(shears_out.buf ? (__bridge id<MTLBuffer>)shears_out.buf : dummy)
            offset:(shears_out.buf ? shears_out.off : 0u) atIndex:2];
    [enc setBuffer:stat_buf offset:0 atIndex:3];
    [enc setBytes:&lvs[0] length:sizeof lvs[0] atIndex:4];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg16];

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)nn, 1u, (uint32_t)nn,
                           (summary.buf != NULL ? 7u : 6u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)disp_out.buf offset:disp_out.off atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_mech_plate_f32_encode(
    bm_gpu_mech *ctx, void *cb_ptr, bm_mech_buf pressure_in,
    bm_mech_buf disp_out, bm_mech_buf moments_out, bm_mech_buf shears_out,
    bm_mech_buf summary, const bm_mech_plate_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_mech_plate_params_check(params);
    if (st != BM_OK) return st;
    st = plate_validate_bufs(ctx->dev, pressure_in, disp_out, moments_out,
                             shears_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmMechScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = plate_encode_core(ctx, cb, sc, pressure_in, disp_out, moments_out,
                           shears_out, summary, params, 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_mech_plate_f32(
    bm_gpu_mech *ctx, bm_mech_buf pressure_in, bm_mech_buf disp_out,
    bm_mech_buf moments_out, bm_mech_buf shears_out,
    const bm_mech_plate_params *params, bm_mech_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mech_plate_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_mech_buf null_b = {NULL, 0u};
    st = plate_validate_bufs(ctx->dev, pressure_in, disp_out, moments_out,
                             shears_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_mech_mode eff = ctx->mode;
    if ((eff == BM_MECH_CPU || eff == BM_MECH_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    size_t nn = (size_t)params->nx * params->ny;
    if (eff == BM_MECH_AUTO) {
        if (any_priv || nn >= 4096u) eff = BM_MECH_GPU;
        else eff = BM_MECH_CPU;
    } else if (eff == BM_MECH_HETERO) {
        eff = BM_MECH_GPU;
    }

    if (eff == BM_MECH_CPU) {
        const float *p_pr = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)pressure_in.buf).contents + pressure_in.off);
        float *p_dp = (float *)((uint8_t *)((__bridge id<MTLBuffer>)disp_out.buf).contents + disp_out.off);
        float *p_mm = moments_out.buf ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)moments_out.buf).contents + moments_out.off) : NULL;
        float *p_sh = shears_out.buf ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)shears_out.buf).contents + shears_out.off) : NULL;
        return bm_cpu_mech_plate_f32(p_pr, p_dp, p_mm, p_sh, params, info);
    }

    BmMechScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = plate_encode_core(ctx, cb, sc, pressure_in, disp_out, moments_out,
                           shears_out, null_b, params,
                           (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > MECH_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9 : (double)(wall1 - wall0);
    }
    MechStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;
    st = flags_to_status(st_out.status_flags);
    if (st != BM_OK) return st;

    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        if (any_priv) {
            g_tot = (double)st_out.total_val; g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss; g_pk = (double)st_out.peak_val;
        } else {
            const float *p_dp = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)disp_out.buf).contents + disp_out.off);
            host_rms_peak_f32(p_dp, nn, 1u, &g_tot, &g_sc, &g_ss, &g_pk);
        }
        float rel_f = 0.0f;
        memcpy(&rel_f, &st_out.aux_bits, sizeof rel_f);
        memset(info, 0, sizeof *info);
        info->gpu_items = (uint32_t)nn;
        info->iters_used = st_out.max_iters;
        info->total_value = g_tot;
        info->aux_value = (double)rel_f;
        info->output_rms = g_sc * sqrt(g_ss / (double)nn);
        info->output_peak = g_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3 Public GPU & HETERO API: seismic
// ---------------------------------------------------------------------------

static bm_status seismic_validate_bufs(
    id<MTLDevice> dev, bm_mech_buf story_props_in, bm_mech_buf ag_in,
    bm_mech_buf init_state_in, bm_mech_buf summary_out,
    bm_mech_buf final_disp_out, bm_mech_buf final_vel_out,
    bm_mech_buf peak_story_drift_out, bm_mech_buf energy_out,
    bm_mech_buf summary, const bm_mech_seismic_params *params,
    int *any_priv_out)
{
    uint32_t B = params->batch, Ns = params->n_stories, Nt = params->n_steps;
    int sh = (params->flags & BM_MECH_SEISMIC_FLAG_SHARED_AG) != 0u;
    size_t ag_bytes = (sh ? (size_t)Nt : (size_t)B * Nt) * 4u;

    id<MTLBuffer> b_pr = (__bridge id<MTLBuffer>)story_props_in.buf;
    id<MTLBuffer> b_ag = (__bridge id<MTLBuffer>)ag_in.buf;
    id<MTLBuffer> b_in = (__bridge id<MTLBuffer>)init_state_in.buf;
    id<MTLBuffer> b_so = (__bridge id<MTLBuffer>)summary_out.buf;
    id<MTLBuffer> b_fd = (__bridge id<MTLBuffer>)final_disp_out.buf;
    id<MTLBuffer> b_fv = (__bridge id<MTLBuffer>)final_vel_out.buf;
    id<MTLBuffer> b_pd = (__bridge id<MTLBuffer>)peak_story_drift_out.buf;
    id<MTLBuffer> b_en = (__bridge id<MTLBuffer>)energy_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_pr, story_props_in.off, (size_t)B * Ns * 32u) ||
        !check_range(dev, b_ag, ag_in.off, ag_bytes) ||
        !check_range(dev, b_so, summary_out.off, (size_t)B * 16u)) {
        return BM_ERR_ARG;
    }
    if (b_in != nil && !check_range(dev, b_in, init_state_in.off, (size_t)B * Ns * 8u)) return BM_ERR_ARG;
    if (b_fd != nil && !check_range(dev, b_fd, final_disp_out.off, (size_t)B * Ns * 4u)) return BM_ERR_ARG;
    if (b_fv != nil && !check_range(dev, b_fv, final_vel_out.off, (size_t)B * Ns * 4u)) return BM_ERR_ARG;
    if (b_pd != nil && !check_range(dev, b_pd, peak_story_drift_out.off, (size_t)B * Ns * 4u)) return BM_ERR_ARG;
    if (b_en != nil && !check_range(dev, b_en, energy_out.off, (size_t)B * 20u)) return BM_ERR_ARG;
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, MECH_SUM_BYTES)) return BM_ERR_ARG;

    const mech_mtl_range outs[] = {
        {b_so, summary_out.off, (size_t)B * 16u},
        {b_fd, final_disp_out.off, b_fd != nil ? (size_t)B * Ns * 4u : 0u},
        {b_fv, final_vel_out.off, b_fv != nil ? (size_t)B * Ns * 4u : 0u},
        {b_pd, peak_story_drift_out.off, b_pd != nil ? (size_t)B * Ns * 4u : 0u},
        {b_en, energy_out.off, b_en != nil ? (size_t)B * 20u : 0u},
        {b_sm, summary.off, b_sm != nil ? MECH_SUM_BYTES : 0u},
    };
    const mech_mtl_range ins[] = {
        {b_pr, story_props_in.off, (size_t)B * Ns * 32u},
        {b_ag, ag_in.off, ag_bytes},
        {b_in, init_state_in.off, b_in != nil ? (size_t)B * Ns * 8u : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 3u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_pr) || is_private_buf(b_ag) ||
                        is_private_buf(b_in) || is_private_buf(b_so) ||
                        is_private_buf(b_fd) || is_private_buf(b_fv) ||
                        is_private_buf(b_pd) || is_private_buf(b_en) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status seismic_encode_range(
    bm_gpu_mech *ctx, id<MTLCommandBuffer> cb, BmMechScratch *sc,
    bm_mech_buf story_props_in, bm_mech_buf ag_in, bm_mech_buf init_state_in,
    bm_mech_buf summary_out, bm_mech_buf final_disp_out,
    bm_mech_buf final_vel_out, bm_mech_buf peak_story_drift_out,
    bm_mech_buf energy_out, bm_mech_buf summary,
    const bm_mech_seismic_params *params, uint32_t b0, uint32_t b1,
    int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0, Ns = params->n_stories, Nt = params->n_steps;
    int sh = (params->flags & BM_MECH_SEISMIC_FLAG_SHARED_AG) != 0u;
    int use_fast = (Ns <= 12u);
    int do_tr = (!sh && span >= 64u);

    mech_need need;
    memset(&need, 0, sizeof need);
    if (do_tr) {
        if ((size_t)span > ((size_t)UINT32_MAX / 4u) / Nt) do_tr = 0;
        else need.priv[SC_0] = (size_t)span * Nt * 4u;
    }
    if (!use_fast) {
        size_t per_b = (size_t)14u * Ns;
        if ((size_t)span > ((size_t)UINT32_MAX / 4u) / per_b) return BM_ERR_MEMORY;
        need.priv[SC_1] = (size_t)span * per_b * 4u;
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(MechStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const mech_gpu_cache *c = lazy_cache_get(ctx);
    int k_solve = use_fast ? K_SEIS_FAST : K_SEIS_GEN;
    if (!pso_fits(c, K_SEIS_VAL, 256u) ||
        !pso_fits(c, K_SEIS_TRANSPOSE_AG, 256u) ||
        !pso_fits(c, k_solve, 128u) || !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(MechStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    double hht = (double)params->hht_alpha;
    double gam = 0.5 * (1.0 - 2.0 * hht);
    double bet = 0.25 * (1.0 - hht) * (1.0 - hht);
    double dt = (double)params->dt;

    MechSeisP sp;
    memset(&sp, 0, sizeof sp);
    sp.b_start = b0; sp.b_end = b1; sp.Ns = Ns; sp.Nt = Nt;
    sp.max_nw = params->max_newton == 0u ? 8u : params->max_newton;
    sp.mask = (sh ? 1u : 0u) |
              ((params->flags & BM_MECH_SEISMIC_FLAG_FIXED_NEWTON) != 0u ? 2u : 0u) |
              (init_state_in.buf ? 4u : 0u) | (final_disp_out.buf ? 8u : 0u) |
              (final_vel_out.buf ? 16u : 0u) | (peak_story_drift_out.buf ? 32u : 0u) |
              (energy_out.buf ? 64u : 0u) | (do_tr ? 128u : 0u);
    sp.dt = params->dt; sp.a0 = params->rayleigh_m; sp.a1 = params->rayleigh_k;
    sp.hht = params->hht_alpha;
    sp.c0 = (float)(1.0 / (bet * dt * dt));
    sp.c1 = (float)(gam / (bet * dt));
    sp.gam_n = (float)gam; sp.bet_n = (float)bet;
    sp.nw_tol = params->newton_tol == 0.0f ? 1e-6f : params->newton_tol;

    uint32_t val_tgs = div_up(span * Ns > Nt ? span * Ns : Nt, 256u);
    if (val_tgs > 256u) val_tgs = 256u;
    [enc setComputePipelineState:c->pso[K_SEIS_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)story_props_in.buf offset:story_props_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)ag_in.buf offset:ag_in.off atIndex:1];
    [enc setBuffer:(init_state_in.buf ? (__bridge id<MTLBuffer>)init_state_in.buf : dummy)
            offset:(init_state_in.buf ? init_state_in.off : 0u) atIndex:2];
    [enc setBuffer:stat_buf offset:0 atIndex:3];
    [enc setBytes:&sp length:sizeof sp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (do_tr) {
        [enc setComputePipelineState:c->pso[K_SEIS_TRANSPOSE_AG]];
        [enc setBuffer:(__bridge id<MTLBuffer>)ag_in.buf offset:ag_in.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof sp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(Nt, 16u), div_up(span, 16u), 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    }

    [enc setComputePipelineState:c->pso[k_solve]];
    [enc setBuffer:(__bridge id<MTLBuffer>)story_props_in.buf offset:story_props_in.off atIndex:0];
    [enc setBuffer:(do_tr ? sc->_priv[SC_0] : (__bridge id<MTLBuffer>)ag_in.buf)
            offset:(do_tr ? 0u : ag_in.off) atIndex:1];
    [enc setBuffer:(init_state_in.buf ? (__bridge id<MTLBuffer>)init_state_in.buf : dummy)
            offset:(init_state_in.buf ? init_state_in.off : 0u) atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)summary_out.buf offset:summary_out.off atIndex:3];
    [enc setBuffer:(final_disp_out.buf ? (__bridge id<MTLBuffer>)final_disp_out.buf : dummy)
            offset:(final_disp_out.buf ? final_disp_out.off : 0u) atIndex:4];
    [enc setBuffer:(final_vel_out.buf ? (__bridge id<MTLBuffer>)final_vel_out.buf : dummy)
            offset:(final_vel_out.buf ? final_vel_out.off : 0u) atIndex:5];
    [enc setBuffer:(peak_story_drift_out.buf ? (__bridge id<MTLBuffer>)peak_story_drift_out.buf : dummy)
            offset:(peak_story_drift_out.buf ? peak_story_drift_out.off : 0u) atIndex:6];
    [enc setBuffer:(energy_out.buf ? (__bridge id<MTLBuffer>)energy_out.buf : dummy)
            offset:(energy_out.buf ? energy_out.off : 0u) atIndex:7];
    if (use_fast) {
        [enc setBuffer:stat_buf offset:0 atIndex:8];
        [enc setBytes:&sp length:sizeof sp atIndex:9];
    } else {
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:8];
        [enc setBuffer:stat_buf offset:0 atIndex:9];
        [enc setBytes:&sp length:sizeof sp atIndex:10];
    }
    [enc dispatchThreadgroups:MTLSizeMake(div_up(span, 128u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)((size_t)span * 4u), 1u, span,
                           (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)summary_out.buf
                offset:summary_out.off + (size_t)b0 * 16u atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_mech_seismic_f32_encode(
    bm_gpu_mech *ctx, void *cb_ptr, bm_mech_buf story_props_in,
    bm_mech_buf ag_in, bm_mech_buf init_state_in, bm_mech_buf summary_out,
    bm_mech_buf final_disp_out, bm_mech_buf final_vel_out,
    bm_mech_buf peak_story_drift_out, bm_mech_buf energy_out,
    bm_mech_buf summary, const bm_mech_seismic_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_mech_seismic_params_check(params);
    if (st != BM_OK) return st;
    st = seismic_validate_bufs(ctx->dev, story_props_in, ag_in, init_state_in,
                               summary_out, final_disp_out, final_vel_out,
                               peak_story_drift_out, energy_out, summary,
                               params, NULL);
    if (st != BM_OK) return st;

    BmMechScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = seismic_encode_range(ctx, cb, sc, story_props_in, ag_in, init_state_in,
                              summary_out, final_disp_out, final_vel_out,
                              peak_story_drift_out, energy_out, summary, params,
                              0u, params->batch, 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_mech_seismic_f32(
    bm_gpu_mech *ctx, bm_mech_buf story_props_in, bm_mech_buf ag_in,
    bm_mech_buf init_state_in, bm_mech_buf summary_out,
    bm_mech_buf final_disp_out, bm_mech_buf final_vel_out,
    bm_mech_buf peak_story_drift_out, bm_mech_buf energy_out,
    const bm_mech_seismic_params *params, bm_mech_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mech_seismic_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_mech_buf null_b = {NULL, 0u};
    st = seismic_validate_bufs(ctx->dev, story_props_in, ag_in, init_state_in,
                               summary_out, final_disp_out, final_vel_out,
                               peak_story_drift_out, energy_out, null_b, params,
                               &any_priv);
    if (st != BM_OK) return st;

    bm_mech_mode eff = ctx->mode;
    if ((eff == BM_MECH_CPU || eff == BM_MECH_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, Ns = params->n_stories, Nt = params->n_steps;
    if (eff == BM_MECH_AUTO) {
        if (any_priv) eff = BM_MECH_GPU;
        else if (B >= 512u && Nt >= 128u) eff = BM_MECH_HETERO;
        else if (B >= 128u && Nt >= 64u) eff = BM_MECH_GPU;
        else eff = BM_MECH_CPU;
    }

    const float *p_pr = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)story_props_in.buf).contents + story_props_in.off);
    const float *p_ag = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)ag_in.buf).contents + ag_in.off);
    const float *p_in = (!any_priv && init_state_in.buf) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)init_state_in.buf).contents + init_state_in.off) : NULL;
    float *p_so = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)summary_out.buf).contents + summary_out.off);
    float *p_fd = (!any_priv && final_disp_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)final_disp_out.buf).contents + final_disp_out.off) : NULL;
    float *p_fv = (!any_priv && final_vel_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)final_vel_out.buf).contents + final_vel_out.off) : NULL;
    float *p_pd = (!any_priv && peak_story_drift_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)peak_story_drift_out.buf).contents + peak_story_drift_out.off) : NULL;
    float *p_en = (!any_priv && energy_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)energy_out.buf).contents + energy_out.off) : NULL;

    if (eff == BM_MECH_CPU) {
        return bm_cpu_mech_seismic_f32(p_pr, p_ag, p_in, p_so, p_fd, p_fv, p_pd,
                                       p_en, params, info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.78;
    if (eff == BM_MECH_HETERO) {
        uint64_t step = cacheline_step_u64(16ull);
        if (final_disp_out.buf || final_vel_out.buf || peak_story_drift_out.buf) {
            step = lcm_u64(step, cacheline_step_u64((uint64_t)Ns * 4ull));
        }
        if (energy_out.buf) step = lcm_u64(step, cacheline_step_u64(20ull));
        key = mech_shape_key(MECHOP_SEISMIC, B, Ns, Nt, params->flags);
        double frac = hetero_choose_frac(ctx, MECHOP_SEISMIC, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(B, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_mech_seismic_f32(p_pr, p_ag, p_in, p_so, p_fd, p_fv,
                                         p_pd, p_en, params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, MECHOP_SEISMIC, key, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmMechScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = seismic_encode_range(ctx, cb, sc, story_props_in, ag_in, init_state_in,
                              summary_out, final_disp_out, final_vel_out,
                              peak_story_drift_out, energy_out, null_b, params,
                              0u, g_cnt, (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    uint32_t c_it = 0u;
    double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0, cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_mech_cpu_seismic_range(
            p_pr, p_ag, p_in, p_so, p_fd, p_fv, p_pd, p_en, params, g_cnt, B,
            info ? &c_it : NULL, info ? &c_tot : NULL, info ? &c_sc : NULL,
            info ? &c_ss : NULL, info ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > MECH_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL || (eff == BM_MECH_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9 : (double)(wall1 - wall0);
    }
    MechStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_MECH_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, MECHOP_SEISMIC, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && gpu_ns <= 0.0);
    }
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        if (any_priv) {
            g_tot = (double)st_out.total_val; g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss; g_pk = (double)st_out.peak_val;
        } else {
            host_rms_peak_f32(p_so, (size_t)g_cnt * 4u, 1u, &g_tot, &g_sc, &g_ss,
                              &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt; info->cpu_items = c_cnt;
        info->iters_used = st_out.max_iters > c_it ? st_out.max_iters : c_it;
        info->total_value = g_tot + c_tot;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * 4.0));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4 Public GPU & HETERO API: buckling
// ---------------------------------------------------------------------------

static bm_status buckling_validate_bufs(
    id<MTLDevice> dev, bm_mech_buf ke_in, bm_mech_buf kg_in,
    bm_mech_buf lambda_out, bm_mech_buf modes_out, bm_mech_buf resid_out,
    bm_mech_buf summary, const bm_mech_buckling_params *params,
    int *any_priv_out)
{
    uint32_t B = params->batch, N = params->n_dofs;
    uint32_t Nm = params->n_modes == 0u ? N : params->n_modes;
    size_t bn2 = (size_t)B * N * N;

    id<MTLBuffer> b_ke = (__bridge id<MTLBuffer>)ke_in.buf;
    id<MTLBuffer> b_kg = (__bridge id<MTLBuffer>)kg_in.buf;
    id<MTLBuffer> b_lm = (__bridge id<MTLBuffer>)lambda_out.buf;
    id<MTLBuffer> b_md = (__bridge id<MTLBuffer>)modes_out.buf;
    id<MTLBuffer> b_rs = (__bridge id<MTLBuffer>)resid_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_ke, ke_in.off, bn2 * 4u) ||
        !check_range(dev, b_kg, kg_in.off, bn2 * 4u) ||
        !check_range(dev, b_lm, lambda_out.off, (size_t)B * Nm * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_md != nil &&
        !check_range(dev, b_md, modes_out.off, (size_t)B * Nm * N * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_rs != nil &&
        !check_range(dev, b_rs, resid_out.off, (size_t)B * Nm * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, MECH_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const mech_mtl_range outs[] = {
        {b_lm, lambda_out.off, (size_t)B * Nm * 4u},
        {b_md, modes_out.off, b_md != nil ? (size_t)B * Nm * N * 4u : 0u},
        {b_rs, resid_out.off, b_rs != nil ? (size_t)B * Nm * 4u : 0u},
        {b_sm, summary.off, b_sm != nil ? MECH_SUM_BYTES : 0u},
    };
    const mech_mtl_range ins[] = {
        {b_ke, ke_in.off, bn2 * 4u},
        {b_kg, kg_in.off, bn2 * 4u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_ke) || is_private_buf(b_kg) ||
                        is_private_buf(b_lm) || is_private_buf(b_md) ||
                        is_private_buf(b_rs) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status buckling_encode_range(
    bm_gpu_mech *ctx, id<MTLCommandBuffer> cb, BmMechScratch *sc,
    bm_mech_buf ke_in, bm_mech_buf kg_in, bm_mech_buf lambda_out,
    bm_mech_buf modes_out, bm_mech_buf resid_out, bm_mech_buf summary,
    const bm_mech_buckling_params *params, uint32_t b0, uint32_t b1,
    int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0, N = params->n_dofs;
    uint32_t Nm = params->n_modes == 0u ? N : params->n_modes;
    int use_sg32 = (N <= 32u);

    mech_need need;
    memset(&need, 0, sizeof need);
    if (!use_sg32) {
        size_t per_b = (size_t)4u * N * N;
        if ((size_t)span > ((size_t)UINT32_MAX / 4u) / per_b) return BM_ERR_MEMORY;
        need.priv[SC_0] = (size_t)span * per_b * 4u;
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(MechStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const mech_gpu_cache *c = lazy_cache_get(ctx);
    int k_solve = use_sg32 ? K_BUCK_SG32 : K_BUCK_TG64;
    if (!pso_fits(c, K_BUCK_VAL, 256u) ||
        !pso_fits_sg32(c, k_solve, use_sg32 ? 32u : 64u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(MechStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    MechBuckP bp;
    memset(&bp, 0, sizeof bp);
    bp.b_start = b0; bp.b_end = b1; bp.N = N; bp.Nm = Nm;
    bp.mode = (uint32_t)params->mode;
    bp.mask = (modes_out.buf ? 1u : 0u) | (resid_out.buf ? 2u : 0u);

    uint32_t val_tgs = div_up(span * N * N, 256u);
    if (val_tgs > 256u) val_tgs = 256u;
    [enc setComputePipelineState:c->pso[K_BUCK_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)ke_in.buf offset:ke_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)kg_in.buf offset:kg_in.off atIndex:1];
    [enc setBuffer:stat_buf offset:0 atIndex:2];
    [enc setBytes:&bp length:sizeof bp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[k_solve]];
    [enc setBuffer:(__bridge id<MTLBuffer>)ke_in.buf offset:ke_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)kg_in.buf offset:kg_in.off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)lambda_out.buf offset:lambda_out.off atIndex:2];
    [enc setBuffer:(modes_out.buf ? (__bridge id<MTLBuffer>)modes_out.buf : dummy)
            offset:(modes_out.buf ? modes_out.off : 0u) atIndex:3];
    [enc setBuffer:(resid_out.buf ? (__bridge id<MTLBuffer>)resid_out.buf : dummy)
            offset:(resid_out.buf ? resid_out.off : 0u) atIndex:4];
    if (use_sg32) {
        size_t tg_bytes = ((3u * (size_t)N * ((size_t)N + 1u) * 4u) + 15u) & ~15u;
        [enc setBuffer:stat_buf offset:0 atIndex:5];
        [enc setBytes:&bp length:sizeof bp atIndex:6];
        [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    } else {
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:5];
        [enc setBuffer:stat_buf offset:0 atIndex:6];
        [enc setBytes:&bp length:sizeof bp atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)((size_t)span * Nm), 1u, span,
                           (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)lambda_out.buf
                offset:lambda_out.off + (size_t)b0 * Nm * 4u atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_mech_buckling_f32_encode(
    bm_gpu_mech *ctx, void *cb_ptr, bm_mech_buf ke_in, bm_mech_buf kg_in,
    bm_mech_buf lambda_out, bm_mech_buf modes_out, bm_mech_buf resid_out,
    bm_mech_buf summary, const bm_mech_buckling_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_mech_buckling_params_check(params);
    if (st != BM_OK) return st;
    st = buckling_validate_bufs(ctx->dev, ke_in, kg_in, lambda_out, modes_out,
                                resid_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmMechScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = buckling_encode_range(ctx, cb, sc, ke_in, kg_in, lambda_out, modes_out,
                               resid_out, summary, params, 0u, params->batch, 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_mech_buckling_f32(
    bm_gpu_mech *ctx, bm_mech_buf ke_in, bm_mech_buf kg_in,
    bm_mech_buf lambda_out, bm_mech_buf modes_out, bm_mech_buf resid_out,
    const bm_mech_buckling_params *params, bm_mech_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mech_buckling_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_mech_buf null_b = {NULL, 0u};
    st = buckling_validate_bufs(ctx->dev, ke_in, kg_in, lambda_out, modes_out,
                                resid_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_mech_mode eff = ctx->mode;
    if ((eff == BM_MECH_CPU || eff == BM_MECH_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, N = params->n_dofs;
    uint32_t Nm = params->n_modes == 0u ? N : params->n_modes;
    if (eff == BM_MECH_AUTO) {
        if (any_priv) eff = BM_MECH_GPU;
        else if (B >= 128u && N >= 12u) eff = BM_MECH_HETERO;
        else if (B >= 32u && N >= 8u) eff = BM_MECH_GPU;
        else eff = BM_MECH_CPU;
    }

    const float *p_ke = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)ke_in.buf).contents + ke_in.off);
    const float *p_kg = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)kg_in.buf).contents + kg_in.off);
    float *p_lm = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)lambda_out.buf).contents + lambda_out.off);
    float *p_md = (!any_priv && modes_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)modes_out.buf).contents + modes_out.off) : NULL;
    float *p_rs = (!any_priv && resid_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)resid_out.buf).contents + resid_out.off) : NULL;

    if (eff == BM_MECH_CPU) {
        return bm_cpu_mech_buckling_f32(p_ke, p_kg, p_lm, p_md, p_rs, params,
                                        info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.72;
    if (eff == BM_MECH_HETERO) {
        uint64_t step = cacheline_step_u64((uint64_t)Nm * 4ull);
        if (modes_out.buf) step = lcm_u64(step, cacheline_step_u64((uint64_t)Nm * N * 4ull));
        key = mech_shape_key(MECHOP_BUCKLING, B, N, Nm, (uint64_t)params->mode);
        double frac = hetero_choose_frac(ctx, MECHOP_BUCKLING, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(B, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_mech_buckling_f32(p_ke, p_kg, p_lm, p_md, p_rs, params,
                                          info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, MECHOP_BUCKLING, key, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmMechScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = buckling_encode_range(ctx, cb, sc, ke_in, kg_in, lambda_out, modes_out,
                               resid_out, null_b, params, 0u, g_cnt,
                               (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0, cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_mech_cpu_buckling_range(
            p_ke, p_kg, p_lm, p_md, p_rs, params, g_cnt, B,
            info ? &c_tot : NULL, info ? &c_sc : NULL, info ? &c_ss : NULL,
            info ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > MECH_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL || (eff == BM_MECH_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9 : (double)(wall1 - wall0);
    }
    MechStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_MECH_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, MECHOP_BUCKLING, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && gpu_ns <= 0.0);
    }
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        if (any_priv) {
            g_tot = (double)st_out.total_val; g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss; g_pk = (double)st_out.peak_val;
        } else {
            host_rms_peak_f32(p_lm, (size_t)g_cnt * Nm, 1u, &g_tot, &g_sc, &g_ss,
                              &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt; info->cpu_items = c_cnt;
        info->total_value = g_tot + c_tot;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * (double)Nm));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5 Public GPU API: topopt (Single-CB 2D/3D SIMP Topology Optimization)
// ---------------------------------------------------------------------------

static bm_status topopt_validate_bufs(
    id<MTLDevice> dev, bm_mech_buf bc_mask_in, bm_mech_buf loads_in,
    bm_mech_buf rho_init_in, bm_mech_buf rho_out, bm_mech_buf disp_out,
    bm_mech_buf sens_out, bm_mech_buf comp_history_out, bm_mech_buf summary,
    const bm_mech_topopt_params *params, int *any_priv_out)
{
    uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    uint32_t dim = nz == 1u ? 2u : 3u;
    size_t ne = (size_t)nx * ny * nz;
    size_t nn = (size_t)(nx + 1u) * (ny + 1u) * (nz == 1u ? 1u : nz + 1u);
    size_t nd = (size_t)dim * nn;

    id<MTLBuffer> b_bc = (__bridge id<MTLBuffer>)bc_mask_in.buf;
    id<MTLBuffer> b_ld = (__bridge id<MTLBuffer>)loads_in.buf;
    id<MTLBuffer> b_ri = (__bridge id<MTLBuffer>)rho_init_in.buf;
    id<MTLBuffer> b_ro = (__bridge id<MTLBuffer>)rho_out.buf;
    id<MTLBuffer> b_dp = (__bridge id<MTLBuffer>)disp_out.buf;
    id<MTLBuffer> b_sn = (__bridge id<MTLBuffer>)sens_out.buf;
    id<MTLBuffer> b_ch = (__bridge id<MTLBuffer>)comp_history_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_bc, bc_mask_in.off, nd * 4u) ||
        !check_range(dev, b_ld, loads_in.off, nd * 4u) ||
        !check_range(dev, b_ro, rho_out.off, ne * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_ri != nil && !check_range(dev, b_ri, rho_init_in.off, ne * 4u)) return BM_ERR_ARG;
    if (b_dp != nil && !check_range(dev, b_dp, disp_out.off, nd * 4u)) return BM_ERR_ARG;
    if (b_sn != nil && !check_range(dev, b_sn, sens_out.off, ne * 4u)) return BM_ERR_ARG;
    if (b_ch != nil && !check_range(dev, b_ch, comp_history_out.off, (size_t)params->n_iters * 4u)) return BM_ERR_ARG;
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, MECH_SUM_BYTES)) return BM_ERR_ARG;

    const mech_mtl_range outs[] = {
        {b_ro, rho_out.off, ne * 4u},
        {b_dp, disp_out.off, b_dp != nil ? nd * 4u : 0u},
        {b_sn, sens_out.off, b_sn != nil ? ne * 4u : 0u},
        {b_ch, comp_history_out.off, b_ch != nil ? (size_t)params->n_iters * 4u : 0u},
        {b_sm, summary.off, b_sm != nil ? MECH_SUM_BYTES : 0u},
    };
    const mech_mtl_range ins[] = {
        {b_bc, bc_mask_in.off, nd * 4u},
        {b_ld, loads_in.off, nd * 4u},
        {b_ri, rho_init_in.off, b_ri != nil ? ne * 4u : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_bc) || is_private_buf(b_ld) ||
                        is_private_buf(b_ri) || is_private_buf(b_ro) ||
                        is_private_buf(b_dp) || is_private_buf(b_sn) ||
                        is_private_buf(b_ch) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status topopt_encode_core(
    bm_gpu_mech *ctx, id<MTLCommandBuffer> cb, BmMechScratch *sc,
    bm_mech_buf bc_mask_in, bm_mech_buf loads_in, bm_mech_buf rho_init_in,
    bm_mech_buf rho_out, bm_mech_buf disp_out, bm_mech_buf sens_out,
    bm_mech_buf comp_history_out, bm_mech_buf summary,
    const bm_mech_topopt_params *params, int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    uint32_t dim = nz == 1u ? 2u : 3u;
    uint32_t nnx = nx + 1u, nny = ny + 1u, nnz = nz == 1u ? 1u : nz + 1u;
    uint32_t ne = nx * ny * nz;
    uint32_t nn = nnx * nny * nnz;
    uint32_t nd = dim * nn;
    uint32_t tgs_nd = div_up(nd, 256u);
    uint32_t tgs_ne = div_up(ne, 256u);
    uint32_t gx2 = div_up(nnx, 16u), gy2 = div_up(nny, 16u);
    uint32_t tgs_ap = (dim == 2u) ? (gx2 * gy2) : div_up(nn, 256u);
    uint32_t max_part = tgs_nd;
    if (tgs_ne > max_part) max_part = tgs_ne;
    if (tgs_ap > max_part) max_part = tgs_ap;

    mech_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)nd * 4u; // r
    need.priv[SC_1] = (size_t)nd * 4u; // p_vec
    need.priv[SC_2] = (size_t)nd * 4u; // ap
    need.priv[SC_3] = (size_t)nd * 4u; // diag
    need.priv[SC_4] = (size_t)ne * 4u; // e_mat
    need.priv[SC_5] = (size_t)ne * 4u; // dc_raw
    need.priv[SC_6] = (size_t)ne * 4u; // dc_flt / oc_a
    need.priv[SC_7] = (size_t)max_part * 16u * 4u; // part16 / float4 part
    need.priv[SC_8] = sizeof(MechCgStateHost);
    if (disp_out.buf == NULL) need.priv[SC_9] = (size_t)nd * 4u; // temp u
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(MechStatHost);
    need.sh[SH_K0] = (dim == 2u ? 64u : 576u) * sizeof(float);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    if (dim == 2u) bm_mech_build_q4_k0((double)params->poisson_nu, (float *)sc->_sh[SH_K0].contents);
    else bm_mech_build_h8_k0((double)params->poisson_nu, (float *)sc->_sh[SH_K0].contents);

    const mech_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits_sg32(c, K_TOP_INIT, 256u) ||
        !pso_fits_sg32(c, dim == 2u ? K_TOP_AP2D : K_TOP_AP3D, 256u) ||
        !pso_fits_sg32(c, K_TOP_UPD_UR, 256u) ||
        !pso_fits_sg32(c, K_TOP_SENS, 256u) ||
        !pso_fits_sg32(c, K_TOP_OC_EVAL16, 256u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> k0_buf = sc->_sh[SH_K0];
    id<MTLBuffer> u_buf = disp_out.buf ? (__bridge id<MTLBuffer>)disp_out.buf : sc->_priv[SC_9];
    size_t u_off = disp_out.buf ? disp_out.off : 0u;
    id<MTLBuffer> r_buf = sc->_priv[SC_0];
    id<MTLBuffer> p_buf = sc->_priv[SC_1];
    id<MTLBuffer> ap_buf = sc->_priv[SC_2];
    id<MTLBuffer> diag_buf = sc->_priv[SC_3];
    id<MTLBuffer> emat_buf = sc->_priv[SC_4];
    id<MTLBuffer> dc_raw = sc->_priv[SC_5];
    id<MTLBuffer> dc_flt = sc->_priv[SC_6];
    id<MTLBuffer> part_buf = sc->_priv[SC_7];
    id<MTLBuffer> cg_buf = sc->_priv[SC_8];

    uint32_t zcnt = (uint32_t)(sizeof(MechStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    uint32_t cg_max = params->cg_iters == 0u ? 40u : params->cg_iters;
    int do_filter = params->r_min > 0.0f;
    int no_upd = (params->flags & BM_MECH_TOPOPT_FLAG_NO_UPDATE) != 0u;

    MechTopP tp;
    memset(&tp, 0, sizeof tp);
    tp.nx = nx; tp.ny = ny; tp.nz = nz; tp.dim = dim;
    tp.nnx = nnx; tp.nny = nny; tp.nnz = nnz; tp.ne = ne;
    tp.nn = nn; tp.nd = nd; tp.cg_max = cg_max;
    tp.mask = ((params->flags & BM_MECH_TOPOPT_FLAG_FIXED_CG) != 0u ? 1u : 0u) |
              (no_upd ? 2u : 0u) | (rho_init_in.buf ? 4u : 0u) |
              (sens_out.buf ? 8u : 0u) | (comp_history_out.buf ? 16u : 0u);
    tp.n_tgs = tgs_nd > 256u ? 256u : tgs_nd;
    tp.rad = do_filter ? (uint32_t)ceilf(params->r_min) : 0u;
    tp.e0 = params->young_e0; tp.emin = params->young_emin;
    tp.de = params->young_e0 - params->young_emin;
    tp.penal = params->penal; tp.volfrac = params->volfrac;
    tp.rho_min = params->rho_min == 0.0f ? 1e-3f : params->rho_min;
    tp.r_min = params->r_min;
    tp.move = params->move_limit == 0.0f ? 0.2f : params->move_limit;
    tp.cg_tol = params->cg_tol == 0.0f ? 1e-5f : params->cg_tol;

    [enc setComputePipelineState:c->pso[K_TOP_INIT]];
    [enc setBuffer:(__bridge id<MTLBuffer>)bc_mask_in.buf offset:bc_mask_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)loads_in.buf offset:loads_in.off atIndex:1];
    [enc setBuffer:(rho_init_in.buf ? (__bridge id<MTLBuffer>)rho_init_in.buf : dummy)
            offset:(rho_init_in.buf ? rho_init_in.off : 0u) atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)rho_out.buf offset:rho_out.off atIndex:3];
    [enc setBuffer:u_buf offset:u_off atIndex:4];
    [enc setBuffer:part_buf offset:0 atIndex:5];
    [enc setBuffer:stat_buf offset:0 atIndex:6];
    [enc setBytes:&tp length:sizeof tp atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(tp.n_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_TOP_INIT_RED]];
    [enc setBuffer:part_buf offset:0 atIndex:0];
    [enc setBuffer:cg_buf offset:0 atIndex:1];
    [enc setBuffer:stat_buf offset:0 atIndex:2];
    [enc setBytes:&tp length:sizeof tp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    MTLSize tg256 = MTLSizeMake(256u, 1u, 1u);
    MTLSize tg16 = MTLSizeMake(16u, 16u, 1u);
    MTLSize grid_ap = (dim == 2u) ? MTLSizeMake(gx2, gy2, 1u) : MTLSizeMake(tgs_ap, 1u, 1u);
    MTLSize tg_ap = (dim == 2u) ? tg16 : tg256;
    int k_ap = (dim == 2u) ? K_TOP_AP2D : K_TOP_AP3D;

    for (uint32_t iter = 0u; iter < params->n_iters; iter++) {
        tp.iter_idx = iter;
        [enc setComputePipelineState:c->pso[K_TOP_EMAT]];
        [enc setBuffer:(__bridge id<MTLBuffer>)rho_out.buf offset:rho_out.off atIndex:0];
        [enc setBuffer:emat_buf offset:0 atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&tp length:sizeof tp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(tgs_ne, 1u, 1u) threadsPerThreadgroup:tg256];

        if (dim == 2u) {
            [enc setComputePipelineState:c->pso[K_TOP_DIAG2D]];
            [enc setBuffer:(__bridge id<MTLBuffer>)bc_mask_in.buf offset:bc_mask_in.off atIndex:0];
            [enc setBuffer:emat_buf offset:0 atIndex:1];
            [enc setBuffer:k0_buf offset:0 atIndex:2];
            [enc setBuffer:diag_buf offset:0 atIndex:3];
            [enc setBuffer:stat_buf offset:0 atIndex:4];
            [enc setBytes:&tp length:sizeof tp atIndex:5];
            [enc dispatchThreadgroups:grid_ap threadsPerThreadgroup:tg16];
        } else {
            [enc setComputePipelineState:c->pso[K_TOP_DIAG3D]];
            [enc setBuffer:(__bridge id<MTLBuffer>)bc_mask_in.buf offset:bc_mask_in.off atIndex:0];
            [enc setBuffer:emat_buf offset:0 atIndex:1];
            [enc setBuffer:k0_buf offset:0 atIndex:2];
            [enc setBuffer:diag_buf offset:0 atIndex:3];
            [enc setBuffer:stat_buf offset:0 atIndex:4];
            [enc setBytes:&tp length:sizeof tp atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(tgs_ap, 1u, 1u) threadsPerThreadgroup:tg256];
        }

        uint32_t use_ap = (iter > 0u) ? 1u : 0u;
        if (use_ap) {
            uint32_t mode0 = 0u;
            [enc setComputePipelineState:c->pso[k_ap]];
            [enc setBuffer:(__bridge id<MTLBuffer>)bc_mask_in.buf offset:bc_mask_in.off atIndex:0];
            [enc setBuffer:emat_buf offset:0 atIndex:1];
            [enc setBuffer:k0_buf offset:0 atIndex:2];
            [enc setBuffer:u_buf offset:u_off atIndex:3];
            [enc setBuffer:ap_buf offset:0 atIndex:4];
            [enc setBuffer:part_buf offset:0 atIndex:5];
            [enc setBuffer:cg_buf offset:0 atIndex:6];
            [enc setBuffer:stat_buf offset:0 atIndex:7];
            [enc setBytes:&tp length:sizeof tp atIndex:8];
            [enc setBytes:&mode0 length:sizeof mode0 atIndex:9];
            [enc dispatchThreadgroups:grid_ap threadsPerThreadgroup:tg_ap];
        }

        [enc setComputePipelineState:c->pso[K_TOP_CG_START]];
        [enc setBuffer:(__bridge id<MTLBuffer>)bc_mask_in.buf offset:bc_mask_in.off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)loads_in.buf offset:loads_in.off atIndex:1];
        [enc setBuffer:ap_buf offset:0 atIndex:2];
        [enc setBuffer:diag_buf offset:0 atIndex:3];
        [enc setBuffer:r_buf offset:0 atIndex:4];
        [enc setBuffer:p_buf offset:0 atIndex:5];
        [enc setBuffer:part_buf offset:0 atIndex:6];
        [enc setBuffer:stat_buf offset:0 atIndex:7];
        [enc setBytes:&tp length:sizeof tp atIndex:8];
        [enc setBytes:&use_ap length:sizeof use_ap atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(tgs_nd, 1u, 1u) threadsPerThreadgroup:tg256];

        [enc setComputePipelineState:c->pso[K_TOP_CG_START_RED]];
        [enc setBuffer:part_buf offset:0 atIndex:0];
        [enc setBuffer:cg_buf offset:0 atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&tgs_nd length:sizeof tgs_nd atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:tg256];

        uint32_t mode_dot = 3u;
        for (uint32_t cg = 0u; cg < cg_max; cg++) {
            [enc setComputePipelineState:c->pso[k_ap]];
            [enc setBuffer:(__bridge id<MTLBuffer>)bc_mask_in.buf offset:bc_mask_in.off atIndex:0];
            [enc setBuffer:emat_buf offset:0 atIndex:1];
            [enc setBuffer:k0_buf offset:0 atIndex:2];
            [enc setBuffer:p_buf offset:0 atIndex:3];
            [enc setBuffer:ap_buf offset:0 atIndex:4];
            [enc setBuffer:part_buf offset:0 atIndex:5];
            [enc setBuffer:cg_buf offset:0 atIndex:6];
            [enc setBuffer:stat_buf offset:0 atIndex:7];
            [enc setBytes:&tp length:sizeof tp atIndex:8];
            [enc setBytes:&mode_dot length:sizeof mode_dot atIndex:9];
            [enc dispatchThreadgroups:grid_ap threadsPerThreadgroup:tg_ap];

            [enc setComputePipelineState:c->pso[K_TOP_RED_ALPHA]];
            [enc setBuffer:part_buf offset:0 atIndex:0];
            [enc setBuffer:cg_buf offset:0 atIndex:1];
            [enc setBuffer:stat_buf offset:0 atIndex:2];
            [enc setBytes:&tgs_ap length:sizeof tgs_ap atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:tg256];

            [enc setComputePipelineState:c->pso[K_TOP_UPD_UR]];
            [enc setBuffer:u_buf offset:u_off atIndex:0];
            [enc setBuffer:r_buf offset:0 atIndex:1];
            [enc setBuffer:p_buf offset:0 atIndex:2];
            [enc setBuffer:ap_buf offset:0 atIndex:3];
            [enc setBuffer:diag_buf offset:0 atIndex:4];
            [enc setBuffer:part_buf offset:0 atIndex:5];
            [enc setBuffer:cg_buf offset:0 atIndex:6];
            [enc setBuffer:stat_buf offset:0 atIndex:7];
            [enc setBytes:&tp length:sizeof tp atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(tgs_nd, 1u, 1u) threadsPerThreadgroup:tg256];

            if (cg + 1u == cg_max) break;

            [enc setComputePipelineState:c->pso[K_TOP_RED_BETA]];
            [enc setBuffer:part_buf offset:0 atIndex:0];
            [enc setBuffer:cg_buf offset:0 atIndex:1];
            [enc setBuffer:stat_buf offset:0 atIndex:2];
            [enc setBytes:&tp length:sizeof tp atIndex:3];
            [enc setBytes:&tgs_nd length:sizeof tgs_nd atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:tg256];

            [enc setComputePipelineState:c->pso[K_TOP_UPD_P]];
            [enc setBuffer:p_buf offset:0 atIndex:0];
            [enc setBuffer:r_buf offset:0 atIndex:1];
            [enc setBuffer:diag_buf offset:0 atIndex:2];
            [enc setBuffer:cg_buf offset:0 atIndex:3];
            [enc setBuffer:stat_buf offset:0 atIndex:4];
            [enc setBytes:&tp length:sizeof tp atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(tgs_nd, 1u, 1u) threadsPerThreadgroup:tg256];
        }

        // Exact element strain energy, compliance & raw sensitivity
        id<MTLBuffer> raw_dst =
            (!do_filter && sens_out.buf && iter + 1u == params->n_iters)
                ? (__bridge id<MTLBuffer>)sens_out.buf
                : dc_raw;
        size_t raw_off =
            (!do_filter && sens_out.buf && iter + 1u == params->n_iters)
                ? sens_out.off
                : 0u;
        [enc setComputePipelineState:c->pso[K_TOP_SENS]];
        [enc setBuffer:u_buf offset:u_off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)rho_out.buf offset:rho_out.off atIndex:1];
        [enc setBuffer:emat_buf offset:0 atIndex:2];
        [enc setBuffer:k0_buf offset:0 atIndex:3];
        [enc setBuffer:raw_dst offset:raw_off atIndex:4];
        [enc setBuffer:part_buf offset:0 atIndex:5];
        [enc setBuffer:stat_buf offset:0 atIndex:6];
        [enc setBytes:&tp length:sizeof tp atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(tgs_ne, 1u, 1u) threadsPerThreadgroup:tg256];

        [enc setComputePipelineState:c->pso[K_TOP_COMP_RED]];
        [enc setBuffer:part_buf offset:0 atIndex:0];
        [enc setBuffer:(comp_history_out.buf ? (__bridge id<MTLBuffer>)comp_history_out.buf : dummy)
                offset:(comp_history_out.buf ? comp_history_out.off : 0u) atIndex:1];
        [enc setBuffer:cg_buf offset:0 atIndex:2];
        [enc setBuffer:stat_buf offset:0 atIndex:3];
        [enc setBytes:&tp length:sizeof tp atIndex:4];
        [enc setBytes:&tgs_ne length:sizeof tgs_ne atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:tg256];

        id<MTLBuffer> dc_use = raw_dst;
        size_t dc_use_off = raw_off;
        if (do_filter) {
            id<MTLBuffer> flt_dst =
                (sens_out.buf && iter + 1u == params->n_iters)
                    ? (__bridge id<MTLBuffer>)sens_out.buf
                    : dc_flt;
            size_t flt_off =
                (sens_out.buf && iter + 1u == params->n_iters) ? sens_out.off : 0u;
            [enc setComputePipelineState:c->pso[K_TOP_FILTER]];
            [enc setBuffer:(__bridge id<MTLBuffer>)rho_out.buf offset:rho_out.off atIndex:0];
            [enc setBuffer:raw_dst offset:raw_off atIndex:1];
            [enc setBuffer:flt_dst offset:flt_off atIndex:2];
            [enc setBuffer:stat_buf offset:0 atIndex:3];
            [enc setBytes:&tp length:sizeof tp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgs_ne, 1u, 1u) threadsPerThreadgroup:tg256];
            dc_use = flt_dst;
            dc_use_off = flt_off;
        }

        if (!no_upd) {
            // oc_a stored in emat_buf (no longer needed until next iter!)
            [enc setComputePipelineState:c->pso[K_TOP_OC_PREP]];
            [enc setBuffer:(__bridge id<MTLBuffer>)rho_out.buf offset:rho_out.off atIndex:0];
            [enc setBuffer:dc_use offset:dc_use_off atIndex:1];
            [enc setBuffer:emat_buf offset:0 atIndex:2];
            [enc setBuffer:part_buf offset:0 atIndex:3];
            [enc setBuffer:stat_buf offset:0 atIndex:4];
            [enc setBytes:&tp length:sizeof tp atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(tgs_ne, 1u, 1u) threadsPerThreadgroup:tg256];

            [enc setComputePipelineState:c->pso[K_TOP_OC_MAX_RED]];
            [enc setBuffer:part_buf offset:0 atIndex:0];
            [enc setBuffer:cg_buf offset:0 atIndex:1];
            [enc setBuffer:stat_buf offset:0 atIndex:2];
            [enc setBytes:&tgs_ne length:sizeof tgs_ne atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:tg256];

            // 2 log-bracket stages + 5 linear 16-way stages -> exact Vf < 1e-6
            for (uint32_t stg = 0u; stg < 7u; stg++) {
                uint32_t is_log = stg < 2u ? 1u : 0u;
                [enc setComputePipelineState:c->pso[K_TOP_OC_EVAL16]];
                [enc setBuffer:(__bridge id<MTLBuffer>)rho_out.buf offset:rho_out.off atIndex:0];
                [enc setBuffer:emat_buf offset:0 atIndex:1];
                [enc setBuffer:part_buf offset:0 atIndex:2];
                [enc setBuffer:cg_buf offset:0 atIndex:3];
                [enc setBuffer:stat_buf offset:0 atIndex:4];
                [enc setBytes:&tp length:sizeof tp atIndex:5];
                [enc setBytes:&is_log length:sizeof is_log atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(tgs_ne, 1u, 1u) threadsPerThreadgroup:tg256];

                [enc setComputePipelineState:c->pso[K_TOP_OC_STEP16]];
                [enc setBuffer:part_buf offset:0 atIndex:0];
                [enc setBuffer:cg_buf offset:0 atIndex:1];
                [enc setBuffer:stat_buf offset:0 atIndex:2];
                [enc setBytes:&tp length:sizeof tp atIndex:3];
                [enc setBytes:&tgs_ne length:sizeof tgs_ne atIndex:4];
                [enc setBytes:&is_log length:sizeof is_log atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            }

            [enc setComputePipelineState:c->pso[K_TOP_OC_APPLY]];
            [enc setBuffer:(__bridge id<MTLBuffer>)rho_out.buf offset:rho_out.off atIndex:0];
            [enc setBuffer:emat_buf offset:0 atIndex:1];
            [enc setBuffer:cg_buf offset:0 atIndex:2];
            [enc setBuffer:stat_buf offset:0 atIndex:3];
            [enc setBytes:&tp length:sizeof tp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgs_ne, 1u, 1u) threadsPerThreadgroup:tg256];
        }
    }

    if (summary.buf != NULL || want_diag) {
        // Keep last_comp in st->total_bits (bit 1 = 0); store mean(rho) in st->aux_val (bit 3 = 1)
        uint32_t cfg[4] = {ne, 1u, ne, (summary.buf != NULL ? 9u : 8u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)rho_out.buf offset:rho_out.off atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:tg256];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_mech_topopt_f32_encode(
    bm_gpu_mech *ctx, void *cb_ptr, bm_mech_buf bc_mask_in,
    bm_mech_buf loads_in, bm_mech_buf rho_init_in, bm_mech_buf rho_out,
    bm_mech_buf disp_out, bm_mech_buf sens_out, bm_mech_buf comp_history_out,
    bm_mech_buf summary, const bm_mech_topopt_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_mech_topopt_params_check(params);
    if (st != BM_OK) return st;
    st = topopt_validate_bufs(ctx->dev, bc_mask_in, loads_in, rho_init_in,
                              rho_out, disp_out, sens_out, comp_history_out,
                              summary, params, NULL);
    if (st != BM_OK) return st;

    BmMechScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = topopt_encode_core(ctx, cb, sc, bc_mask_in, loads_in, rho_init_in,
                            rho_out, disp_out, sens_out, comp_history_out,
                            summary, params, 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_mech_topopt_f32(
    bm_gpu_mech *ctx, bm_mech_buf bc_mask_in, bm_mech_buf loads_in,
    bm_mech_buf rho_init_in, bm_mech_buf rho_out, bm_mech_buf disp_out,
    bm_mech_buf sens_out, bm_mech_buf comp_history_out,
    const bm_mech_topopt_params *params, bm_mech_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mech_topopt_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_mech_buf null_b = {NULL, 0u};
    st = topopt_validate_bufs(ctx->dev, bc_mask_in, loads_in, rho_init_in,
                              rho_out, disp_out, sens_out, comp_history_out,
                              null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_mech_mode eff = ctx->mode;
    if ((eff == BM_MECH_CPU || eff == BM_MECH_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    size_t ne = (size_t)params->nx * params->ny * params->nz;
    if (eff == BM_MECH_AUTO) {
        if (any_priv || ne >= 2048u) eff = BM_MECH_GPU;
        else eff = BM_MECH_CPU;
    } else if (eff == BM_MECH_HETERO) {
        eff = BM_MECH_GPU;
    }

    if (eff == BM_MECH_CPU) {
        const uint32_t *p_bc = (const uint32_t *)((const uint8_t *)((__bridge id<MTLBuffer>)bc_mask_in.buf).contents + bc_mask_in.off);
        const float *p_ld = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)loads_in.buf).contents + loads_in.off);
        const float *p_ri = rho_init_in.buf ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)rho_init_in.buf).contents + rho_init_in.off) : NULL;
        float *p_ro = (float *)((uint8_t *)((__bridge id<MTLBuffer>)rho_out.buf).contents + rho_out.off);
        float *p_dp = disp_out.buf ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)disp_out.buf).contents + disp_out.off) : NULL;
        float *p_sn = sens_out.buf ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)sens_out.buf).contents + sens_out.off) : NULL;
        float *p_ch = comp_history_out.buf ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)comp_history_out.buf).contents + comp_history_out.off) : NULL;
        return bm_cpu_mech_topopt_f32(p_bc, p_ld, p_ri, p_ro, p_dp, p_sn, p_ch,
                                      params, info);
    }

    BmMechScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = topopt_encode_core(ctx, cb, sc, bc_mask_in, loads_in, rho_init_in,
                            rho_out, disp_out, sens_out, comp_history_out,
                            null_b, params, (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > MECH_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9 : (double)(wall1 - wall0);
    }
    MechStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;
    st = flags_to_status(st_out.status_flags);
    if (st != BM_OK) return st;

    if (info != NULL) {
        double g_sc = 0.0, g_ss = 0.0, g_pk = 0.0, g_vf = (double)params->volfrac;
        if (any_priv) {
            g_sc = (double)st_out.ssq_sc; g_ss = (double)st_out.ssq_ss;
            g_pk = (double)st_out.peak_val;
            g_vf = (double)st_out.aux_val;
        } else {
            double rsum = 0.0;
            const float *p_ro = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)rho_out.buf).contents + rho_out.off);
            host_rms_peak_f32(p_ro, ne, 1u, &rsum, &g_sc, &g_ss, &g_pk);
            g_vf = rsum / (double)ne;
        }
        memset(info, 0, sizeof *info);
        info->gpu_items = (uint32_t)ne;
        info->iters_used = st_out.max_iters;
        info->total_value = (double)st_out.total_val;
        info->aux_value = g_vf;
        info->output_rms = g_sc * sqrt(g_ss / (double)ne);
        info->output_peak = g_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6 Public GPU & HETERO API: resp_spec
// ---------------------------------------------------------------------------

static bm_status resp_spec_validate_bufs(
    id<MTLDevice> dev, bm_mech_buf ag_in, bm_mech_buf periods_in,
    bm_mech_buf damping_in, bm_mech_buf mode_idx_in,
    bm_mech_buf mode_weights_in, bm_mech_buf sa_out, bm_mech_buf sv_out,
    bm_mech_buf sd_out, bm_mech_buf cqc_rho_out, bm_mech_buf modal_comb_out,
    bm_mech_buf summary, const bm_mech_resp_spec_params *params,
    int *any_priv_out)
{
    uint32_t B = params->batch, Nt = params->n_steps, Np = params->n_periods;
    uint32_t Nm = params->n_modes;
    int sh = (params->flags & BM_MECH_RESP_SPEC_FLAG_SHARED_MODES) != 0u;
    size_t bnp = (size_t)B * Np;

    id<MTLBuffer> b_ag = (__bridge id<MTLBuffer>)ag_in.buf;
    id<MTLBuffer> b_pr = (__bridge id<MTLBuffer>)periods_in.buf;
    id<MTLBuffer> b_dp = (__bridge id<MTLBuffer>)damping_in.buf;
    id<MTLBuffer> b_mi = (__bridge id<MTLBuffer>)mode_idx_in.buf;
    id<MTLBuffer> b_mw = (__bridge id<MTLBuffer>)mode_weights_in.buf;
    id<MTLBuffer> b_sa = (__bridge id<MTLBuffer>)sa_out.buf;
    id<MTLBuffer> b_sv = (__bridge id<MTLBuffer>)sv_out.buf;
    id<MTLBuffer> b_sd = (__bridge id<MTLBuffer>)sd_out.buf;
    id<MTLBuffer> b_cq = (__bridge id<MTLBuffer>)cqc_rho_out.buf;
    id<MTLBuffer> b_mc = (__bridge id<MTLBuffer>)modal_comb_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_ag, ag_in.off, (size_t)B * Nt * 4u) ||
        !check_range(dev, b_pr, periods_in.off, (size_t)Np * 4u) ||
        !check_range(dev, b_sa, sa_out.off, bnp * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_dp != nil && !check_range(dev, b_dp, damping_in.off, (size_t)Np * 4u)) return BM_ERR_ARG;
    if (Nm > 0u && b_mi != nil && !check_range(dev, b_mi, mode_idx_in.off, (size_t)Nm * 4u)) return BM_ERR_ARG;
    if (Nm > 0u && b_mw != nil && !check_range(dev, b_mw, mode_weights_in.off, (sh ? (size_t)Nm : (size_t)B * Nm) * 4u)) return BM_ERR_ARG;
    if (b_sv != nil && !check_range(dev, b_sv, sv_out.off, bnp * 4u)) return BM_ERR_ARG;
    if (b_sd != nil && !check_range(dev, b_sd, sd_out.off, bnp * 4u)) return BM_ERR_ARG;
    if (Nm > 0u && b_cq != nil && !check_range(dev, b_cq, cqc_rho_out.off, (size_t)Nm * Nm * 4u)) return BM_ERR_ARG;
    if (Nm > 0u && b_mc != nil && !check_range(dev, b_mc, modal_comb_out.off, (size_t)B * 8u)) return BM_ERR_ARG;
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, MECH_SUM_BYTES)) return BM_ERR_ARG;

    const mech_mtl_range outs[] = {
        {b_sa, sa_out.off, bnp * 4u},
        {b_sv, sv_out.off, b_sv != nil ? bnp * 4u : 0u},
        {b_sd, sd_out.off, b_sd != nil ? bnp * 4u : 0u},
        {b_cq, cqc_rho_out.off, (Nm > 0u && b_cq != nil) ? (size_t)Nm * Nm * 4u : 0u},
        {b_mc, modal_comb_out.off, (Nm > 0u && b_mc != nil) ? (size_t)B * 8u : 0u},
        {b_sm, summary.off, b_sm != nil ? MECH_SUM_BYTES : 0u},
    };
    const mech_mtl_range ins[] = {
        {b_ag, ag_in.off, (size_t)B * Nt * 4u},
        {b_pr, periods_in.off, (size_t)Np * 4u},
        {b_dp, damping_in.off, b_dp != nil ? (size_t)Np * 4u : 0u},
        {b_mi, mode_idx_in.off, (Nm > 0u && b_mi != nil) ? (size_t)Nm * 4u : 0u},
        {b_mw, mode_weights_in.off,
         (Nm > 0u && b_mw != nil) ? ((sh ? (size_t)Nm : (size_t)B * Nm) * 4u) : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 5u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_ag) || is_private_buf(b_pr) ||
                        is_private_buf(b_dp) ||
                        (Nm > 0u && (is_private_buf(b_mi) || is_private_buf(b_mw) ||
                                     is_private_buf(b_cq) || is_private_buf(b_mc))) ||
                        is_private_buf(b_sa) || is_private_buf(b_sv) ||
                        is_private_buf(b_sd) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status resp_spec_encode_range(
    bm_gpu_mech *ctx, id<MTLCommandBuffer> cb, BmMechScratch *sc,
    bm_mech_buf ag_in, bm_mech_buf periods_in, bm_mech_buf damping_in,
    bm_mech_buf mode_idx_in, bm_mech_buf mode_weights_in, bm_mech_buf sa_out,
    bm_mech_buf sv_out, bm_mech_buf sd_out, bm_mech_buf cqc_rho_out,
    bm_mech_buf modal_comb_out, bm_mech_buf summary,
    const bm_mech_resp_spec_params *params, uint32_t b0, uint32_t b1,
    int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0, Nt = params->n_steps, Np = params->n_periods;
    uint32_t Nm = params->n_modes;

    mech_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)Np * 48u; // NjCoeffG (12 floats = 48 B)
    if (Nm > 0u && cqc_rho_out.buf == NULL) {
        need.priv[SC_1] = (size_t)Nm * Nm * 4u;
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(MechStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const mech_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_RESP_VAL, 256u) || !pso_fits(c, K_RESP_PREP, 128u) ||
        !pso_fits(c, K_RESP_SOLVE, 128u) || !pso_fits(c, K_RESP_CQC, 128u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> nj_buf = sc->_priv[SC_0];
    id<MTLBuffer> rho_buf =
        (Nm > 0u && cqc_rho_out.buf)
            ? (__bridge id<MTLBuffer>)cqc_rho_out.buf
            : (Nm > 0u ? sc->_priv[SC_1] : dummy);
    size_t rho_off = (Nm > 0u && cqc_rho_out.buf) ? cqc_rho_out.off : 0u;

    uint32_t zcnt = (uint32_t)(sizeof(MechStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    MechRespP rp;
    memset(&rp, 0, sizeof rp);
    rp.b_start = b0; rp.b_end = b1; rp.Nt = Nt; rp.Np = Np; rp.Nm = Nm;
    rp.mask =
        ((params->flags & BM_MECH_RESP_SPEC_FLAG_SHARED_MODES) != 0u ? 1u : 0u) |
        (damping_in.buf ? 2u : 0u) |
        ((Nm > 0u && mode_idx_in.buf) ? 4u : 0u) |
        ((Nm > 0u && mode_weights_in.buf) ? 8u : 0u) |
        (sv_out.buf ? 16u : 0u) | (sd_out.buf ? 32u : 0u) |
        ((Nm > 0u && cqc_rho_out.buf) ? 64u : 0u) |
        ((Nm > 0u && modal_comb_out.buf) ? 128u : 0u);
    rp.dt = params->dt; rp.def_damp = params->default_damping;

    uint32_t val_tgs = div_up(span * Nt > Np ? span * Nt : Np, 256u);
    if (val_tgs > 256u) val_tgs = 256u;
    [enc setComputePipelineState:c->pso[K_RESP_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)ag_in.buf offset:ag_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)periods_in.buf offset:periods_in.off atIndex:1];
    [enc setBuffer:(damping_in.buf ? (__bridge id<MTLBuffer>)damping_in.buf : dummy)
            offset:(damping_in.buf ? damping_in.off : 0u) atIndex:2];
    [enc setBuffer:((Nm > 0u && mode_idx_in.buf) ? (__bridge id<MTLBuffer>)mode_idx_in.buf : dummy)
            offset:((Nm > 0u && mode_idx_in.buf) ? mode_idx_in.off : 0u) atIndex:3];
    [enc setBuffer:((Nm > 0u && mode_weights_in.buf) ? (__bridge id<MTLBuffer>)mode_weights_in.buf : dummy)
            offset:((Nm > 0u && mode_weights_in.buf) ? mode_weights_in.off : 0u) atIndex:4];
    [enc setBuffer:stat_buf offset:0 atIndex:5];
    [enc setBytes:&rp length:sizeof rp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    uint32_t prep_n = (Nm * Nm > Np) ? (Nm * Nm) : Np;
    [enc setComputePipelineState:c->pso[K_RESP_PREP]];
    [enc setBuffer:(__bridge id<MTLBuffer>)periods_in.buf offset:periods_in.off atIndex:0];
    [enc setBuffer:(damping_in.buf ? (__bridge id<MTLBuffer>)damping_in.buf : dummy)
            offset:(damping_in.buf ? damping_in.off : 0u) atIndex:1];
    [enc setBuffer:((Nm > 0u && mode_idx_in.buf) ? (__bridge id<MTLBuffer>)mode_idx_in.buf : dummy)
            offset:((Nm > 0u && mode_idx_in.buf) ? mode_idx_in.off : 0u) atIndex:2];
    [enc setBuffer:nj_buf offset:0 atIndex:3];
    [enc setBuffer:rho_buf offset:rho_off atIndex:4];
    [enc setBuffer:stat_buf offset:0 atIndex:5];
    [enc setBytes:&rp length:sizeof rp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(prep_n, 128u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_RESP_SOLVE]];
    [enc setBuffer:(__bridge id<MTLBuffer>)ag_in.buf offset:ag_in.off atIndex:0];
    [enc setBuffer:nj_buf offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)sa_out.buf offset:sa_out.off atIndex:2];
    [enc setBuffer:(sv_out.buf ? (__bridge id<MTLBuffer>)sv_out.buf : dummy)
            offset:(sv_out.buf ? sv_out.off : 0u) atIndex:3];
    [enc setBuffer:(sd_out.buf ? (__bridge id<MTLBuffer>)sd_out.buf : dummy)
            offset:(sd_out.buf ? sd_out.off : 0u) atIndex:4];
    [enc setBuffer:stat_buf offset:0 atIndex:5];
    [enc setBytes:&rp length:sizeof rp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(Np, 128u), span, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (Nm > 0u && modal_comb_out.buf != NULL) {
        [enc setComputePipelineState:c->pso[K_RESP_CQC]];
        [enc setBuffer:(__bridge id<MTLBuffer>)sa_out.buf offset:sa_out.off atIndex:0];
        [enc setBuffer:((Nm > 0u && mode_idx_in.buf) ? (__bridge id<MTLBuffer>)mode_idx_in.buf : dummy)
                offset:((Nm > 0u && mode_idx_in.buf) ? mode_idx_in.off : 0u) atIndex:1];
        [enc setBuffer:((Nm > 0u && mode_weights_in.buf) ? (__bridge id<MTLBuffer>)mode_weights_in.buf : dummy)
                offset:((Nm > 0u && mode_weights_in.buf) ? mode_weights_in.off : 0u) atIndex:2];
        [enc setBuffer:rho_buf offset:rho_off atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)modal_comb_out.buf offset:modal_comb_out.off atIndex:4];
        [enc setBuffer:stat_buf offset:0 atIndex:5];
        [enc setBytes:&rp length:sizeof rp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(span, 128u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)((size_t)span * Np), 1u, span,
                           (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)sa_out.buf
                offset:sa_out.off + (size_t)b0 * Np * 4u atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_mech_resp_spec_f32_encode(
    bm_gpu_mech *ctx, void *cb_ptr, bm_mech_buf ag_in, bm_mech_buf periods_in,
    bm_mech_buf damping_in, bm_mech_buf mode_idx_in,
    bm_mech_buf mode_weights_in, bm_mech_buf sa_out, bm_mech_buf sv_out,
    bm_mech_buf sd_out, bm_mech_buf cqc_rho_out, bm_mech_buf modal_comb_out,
    bm_mech_buf summary, const bm_mech_resp_spec_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_mech_resp_spec_params_check(params);
    if (st != BM_OK) return st;
    st = resp_spec_validate_bufs(ctx->dev, ag_in, periods_in, damping_in,
                                 mode_idx_in, mode_weights_in, sa_out, sv_out,
                                 sd_out, cqc_rho_out, modal_comb_out, summary,
                                 params, NULL);
    if (st != BM_OK) return st;

    BmMechScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = resp_spec_encode_range(ctx, cb, sc, ag_in, periods_in, damping_in,
                                mode_idx_in, mode_weights_in, sa_out, sv_out,
                                sd_out, cqc_rho_out, modal_comb_out, summary,
                                params, 0u, params->batch, 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_mech_resp_spec_f32(
    bm_gpu_mech *ctx, bm_mech_buf ag_in, bm_mech_buf periods_in,
    bm_mech_buf damping_in, bm_mech_buf mode_idx_in,
    bm_mech_buf mode_weights_in, bm_mech_buf sa_out, bm_mech_buf sv_out,
    bm_mech_buf sd_out, bm_mech_buf cqc_rho_out, bm_mech_buf modal_comb_out,
    const bm_mech_resp_spec_params *params, bm_mech_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mech_resp_spec_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_mech_buf null_b = {NULL, 0u};
    st = resp_spec_validate_bufs(ctx->dev, ag_in, periods_in, damping_in,
                                 mode_idx_in, mode_weights_in, sa_out, sv_out,
                                 sd_out, cqc_rho_out, modal_comb_out, null_b,
                                 params, &any_priv);
    if (st != BM_OK) return st;

    bm_mech_mode eff = ctx->mode;
    if ((eff == BM_MECH_CPU || eff == BM_MECH_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, Nt = params->n_steps, Np = params->n_periods;
    uint32_t Nm = params->n_modes;
    if (eff == BM_MECH_AUTO) {
        if (any_priv) eff = BM_MECH_GPU;
        else if (B >= 128u && Np >= 32u) eff = BM_MECH_HETERO;
        else if (B >= 32u && Np >= 16u) eff = BM_MECH_GPU;
        else eff = BM_MECH_CPU;
    }

    const float *p_ag = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)ag_in.buf).contents + ag_in.off);
    const float *p_pr = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)periods_in.buf).contents + periods_in.off);
    const float *p_dp = (!any_priv && damping_in.buf) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)damping_in.buf).contents + damping_in.off) : NULL;
    const uint32_t *p_mi = (!any_priv && Nm > 0u && mode_idx_in.buf) ? (const uint32_t *)((const uint8_t *)((__bridge id<MTLBuffer>)mode_idx_in.buf).contents + mode_idx_in.off) : NULL;
    const float *p_mw = (!any_priv && Nm > 0u && mode_weights_in.buf) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)mode_weights_in.buf).contents + mode_weights_in.off) : NULL;
    float *p_sa = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)sa_out.buf).contents + sa_out.off);
    float *p_sv = (!any_priv && sv_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)sv_out.buf).contents + sv_out.off) : NULL;
    float *p_sd = (!any_priv && sd_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)sd_out.buf).contents + sd_out.off) : NULL;
    float *p_cq = (!any_priv && Nm > 0u && cqc_rho_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)cqc_rho_out.buf).contents + cqc_rho_out.off) : NULL;
    float *p_mc = (!any_priv && Nm > 0u && modal_comb_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)modal_comb_out.buf).contents + modal_comb_out.off) : NULL;

    if (eff == BM_MECH_CPU) {
        return bm_cpu_mech_resp_spec_f32(p_ag, p_pr, p_dp, p_mi, p_mw, p_sa,
                                         p_sv, p_sd, p_cq, p_mc, params, info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.78;
    if (eff == BM_MECH_HETERO) {
        uint64_t step = cacheline_step_u64((uint64_t)Np * 4ull);
        if (Nm > 0u && modal_comb_out.buf) step = lcm_u64(step, cacheline_step_u64(8ull));
        key = mech_shape_key(MECHOP_RESPSPEC, B, Nt, Np, Nm);
        double frac = hetero_choose_frac(ctx, MECHOP_RESPSPEC, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(B, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_mech_resp_spec_f32(p_ag, p_pr, p_dp, p_mi, p_mw, p_sa,
                                           p_sv, p_sd, p_cq, p_mc, params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, MECHOP_RESPSPEC, key, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmMechScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = resp_spec_encode_range(ctx, cb, sc, ag_in, periods_in, damping_in,
                                mode_idx_in, mode_weights_in, sa_out, sv_out,
                                sd_out, cqc_rho_out, modal_comb_out, null_b,
                                params, 0u, g_cnt,
                                (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0, cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_mech_cpu_resp_spec_range(
            p_ag, p_pr, p_dp, p_mi, p_mw, p_sa, p_sv, p_sd, NULL, p_mc, params,
            g_cnt, B, info ? &c_tot : NULL, info ? &c_sc : NULL,
            info ? &c_ss : NULL, info ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > MECH_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL || (eff == BM_MECH_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9 : (double)(wall1 - wall0);
    }
    MechStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_MECH_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, MECHOP_RESPSPEC, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && gpu_ns <= 0.0);
    }
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        if (any_priv) {
            g_tot = (double)st_out.total_val; g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss; g_pk = (double)st_out.peak_val;
        } else {
            host_rms_peak_f32(p_sa, (size_t)g_cnt * Np, 1u, &g_tot, &g_sc, &g_ss,
                              &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt; info->cpu_items = c_cnt;
        info->total_value = g_tot + c_tot;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * (double)Np));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}
