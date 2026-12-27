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

#include <baremetal/fracture.h>
#include <baremetal/timing.h>

#define FRACTURE_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU helpers from src/cpu_fracture.c
FRACTURE_HIDDEN uint32_t bm_fracture_pcores(void);
FRACTURE_HIDDEN int bm_fracture_build_love_khat(
    uint32_t nx, uint32_t ny, float dx, float dy, float e_star,
    float *khat_out);

FRACTURE_HIDDEN bm_status bm_fracture_cpu_peridyn_bond_range(
    const float *x_ref_in, const float *u_io, const uint32_t *row_ptr_in,
    const uint32_t *col_idx_in, uint32_t *bond_alive_io, float *force_out,
    float *damage_out, const bm_fracture_peridyn_params *p, uint32_t b0,
    uint32_t b1, uint32_t *broken_out, double *tot_out, double *sc_out,
    double *ss_out, double *pk_out);

FRACTURE_HIDDEN bm_status bm_fracture_cpu_peridyn_osb_pass1_range(
    const float *x_ref_in, const float *u_io, const uint32_t *row_ptr_in,
    const uint32_t *col_idx_in, uint32_t *bond_alive_io, float *m_theta,
    float *damage_out, const bm_fracture_peridyn_params *p, uint32_t b0,
    uint32_t b1, uint32_t *broken_out);

FRACTURE_HIDDEN bm_status bm_fracture_cpu_peridyn_osb_pass2_range(
    const float *x_ref_in, const float *u_io, const uint32_t *row_ptr_in,
    const uint32_t *col_idx_in, const uint32_t *bond_alive_io,
    const float *m_theta, float *force_out, const bm_fracture_peridyn_params *p,
    uint32_t b0, uint32_t b1, double *tot_out, double *sc_out, double *ss_out,
    double *pk_out);

FRACTURE_HIDDEN bm_status bm_fracture_cpu_jintegral_range(
    const float *pts_in, const float *grad_u_in, const float *rings_in,
    float *sif_out, const bm_fracture_jintegral_params *p, uint32_t b0,
    uint32_t b1, double *tot_out, double *sc_out, double *ss_out,
    double *pk_out);

FRACTURE_HIDDEN bm_status bm_fracture_cpu_fatigue_range(
    const float *comp_in, const float *extra_in, const float *blocks_in,
    float *rul_out, const bm_fracture_fatigue_params *p, uint32_t b0,
    uint32_t b1, uint32_t *failed_out, double *tot_out, double *sc_out,
    double *ss_out, double *pk_out);

FRACTURE_HIDDEN bm_status bm_fracture_cpu_czm_range(
    const float *delta_in, const float *mat_in, float *hist_io,
    float *traction_out, float *tangent_out, const bm_fracture_czm_params *p,
    uint32_t b0, uint32_t b1, double *tot_out, double *sc_out, double *ss_out,
    double *pk_out);

#define FR_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define FR_POOL_KEEP 8u
#define FR_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define FR_SUM_BYTES ((size_t)BM_FRACTURE_SUMMARY_WORDS * sizeof(uint32_t))
#define FR_ST_NONFINITE 1u
#define FR_ST_RANGE 2u

#define FR_HETERO_CAL_CALLS 4u
#define FR_HETERO_WINDOW 64u
#define FR_HETERO_ALONE_TICK 32u
#define FR_HETERO_MIN_FRAC 0.05
#define FR_HETERO_MAX_FRAC 0.97
#define FR_HETERO_HYSTERESIS 0.02
#define FR_HETERO_RATE_ALPHA 0.50
#define FR_HETERO_SNAP_RATIO 1.25

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_fracture_mode m)
{
    return m >= BM_FRACTURE_AUTO && m <= BM_FRACTURE_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLDevice> dev, id<MTLBuffer> buf, size_t off,
                              size_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct fr_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} fr_mtl_range;

static inline int mtl_ranges_overlap(fr_mtl_range a, fr_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const fr_mtl_range *outs, size_t n_outs,
                              const fr_mtl_range *ins, size_t n_ins)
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
    if ((f & FR_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & FR_ST_RANGE) != 0u) return BM_ERR_RANGE;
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
// Shared Host / Device Structs
// ---------------------------------------------------------------------------

typedef struct FrStatHost {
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
} FrStatHost;

typedef struct FrPfP {
    uint32_t nx, ny, ex_n, ey_n;
    uint32_t n_tgs, mask, is_at1, fixed_it;
    // mask: 1=has_force, 2=has_stress, 4=want_diag
    float dx, dy, area, ryx;
    float rxy, lam, mu, k_res;
    float c_mass, c_lap, at1_thr, tol;
    float l0, pad0, pad1, pad2;
} FrPfP;

typedef struct FrPfStateHost {
    float rz_old, tol2, alpha, beta;
    float drz_prev, d_alpha, d_beta, pad0;
    uint32_t disp_done, dmg_done, act_changed, clipped;
    uint32_t iters_used, cur_it, pad1, pad2;
} FrPfStateHost;

typedef struct FrPdP {
    uint32_t b_start, b_end, n_particles, n_bonds;
    uint32_t dim, is_osb, can_break, mask;
    // mask: 1=has_v, 2=has_bforce, 4=want_diag
    float c_bond, k_mod, mu_mod, s0;
    float dt, half_dt_rho, damp_fac, pad0;
} FrPdP;

typedef struct FrJiP {
    uint32_t b_start, b_end, n_pts, n_rings;
    uint32_t mask, pad0, pad1, pad2;
    // mask: 1=shared_pts
    float lam, mu, ep, nup;
    float kap, pad3, pad4, pad5;
} FrJiP;

typedef struct FrFatP {
    uint32_t b_start, b_end, n_blocks, substeps;
    uint32_t law, geom, mask, pad0;
    // mask: 1=shared_spec, 2=wheeler, 4=ps_pz, 8=has_extra, 16=use_tg_spec
} FrFatP;

typedef struct FrCzmP {
    uint32_t b_start, b_end, is_bilin, mask;
    // mask: 1=shared_mat, 2=has_tangent
} FrCzmP;

typedef struct FrCntP {
    uint32_t nx, ny, mx, my;
    uint32_t hx, log2_mx, log2_my, n_tgs;
    uint32_t is_load, fixed_it, mask, pad0;
    // mask: 1=has_gap, 2=has_sub, 4=want_diag
    float dx, dy, cell_a, e_star;
    float nu, target_load, indentation, z_sub;
    float tol, pad1, pad2, pad3;
} FrCntP;

typedef struct FrCntStateHost {
    float g_old, delta_cur, theta, r_bar;
    float tau, p_scale, pad0, pad1;
    uint32_t done, need_recomp, clipped, n_pos;
    uint32_t n_ol, iters_used, cur_it, need_final_u;
} FrCntStateHost;

// ---------------------------------------------------------------------------
// MSL Part 1: Common df2, Summary, & Pillar 1 (2D Phase-Field Fracture)
// ---------------------------------------------------------------------------

static const char *const k_fr_msl_part1 =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "constant uint ST_NONFIN = 1u;\n"
    "constant uint ST_RANGE  = 2u;\n"
    "constant float PI_F     = 3.14159265358979323846f;\n"
    "\n"
    "struct FrStat {\n"
    "    atomic_uint status_flags;\n"
    "    atomic_uint max_iters;\n"
    "    atomic_uint aux_count;\n"
    "    uint pad0;\n"
    "    float total_val;\n"
    "    float aux_val;\n"
    "    float ssq_sc;\n"
    "    float ssq_ss;\n"
    "    float peak_val;\n"
    "    atomic_uint aux_bits;\n"
    "    uint pad1;\n"
    "    uint pad2;\n"
    "};\n"
    "\n"
    "struct FrPfP {\n"
    "    uint nx, ny, ex_n, ey_n;\n"
    "    uint n_tgs, mask, is_at1, fixed_it;\n"
    "    float dx, dy, area, ryx;\n"
    "    float rxy, lam, mu, k_res;\n"
    "    float c_mass, c_lap, at1_thr, tol;\n"
    "    float l0, pad0, pad1, pad2;\n"
    "};\n"
    "\n"
    "struct FrPfState {\n"
    "    float rz_old, tol2, alpha, beta;\n"
    "    float drz_prev, d_alpha, d_beta, pad0;\n"
    "    uint disp_done, dmg_done;\n"
    "    atomic_uint act_changed;\n"
    "    atomic_uint clipped;\n"
    "    uint iters_used, cur_it;\n"
    "    float d_tol2;\n"
    "    uint pad2;\n"
    "};\n"
    "\n"
    "inline bool valid_pos(float x) {\n"
    "    return isfinite(x) && x >= 1.17549435e-38f && isfinite(1.0f / x);\n"
    "}\n"
    "inline void st_set(device FrStat *st, uint bits) {\n"
    "    atomic_fetch_or_explicit(&st->status_flags, bits, memory_order_relaxed);\n"
    "}\n"
    "inline bool st_has_err(device FrStat *st) {\n"
    "    return atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u;\n"
    "}\n"
    "inline void st_add_float(device atomic_uint *slot, float delta) {\n"
    "    uint expected = atomic_load_explicit(slot, memory_order_relaxed);\n"
    "    while (true) {\n"
    "        float cur = as_type<float>(expected);\n"
    "        uint desired = as_type<uint>(cur + delta);\n"
    "        if (atomic_compare_exchange_weak_explicit(\n"
    "                slot, &expected, desired, memory_order_relaxed,\n"
    "                memory_order_relaxed)) break;\n"
    "    }\n"
    "}\n"
    "inline float safe_hypot2(float a, float b) {\n"
    "    float aa = fabs(a), bb = fabs(b);\n"
    "    float mx = aa > bb ? aa : bb;\n"
    "    if (mx == 0.0f) return 0.0f;\n"
    "    float ra = aa / mx, rb = bb / mx;\n"
    "    return mx * sqrt(ra * ra + rb * rb);\n"
    "}\n"
    "inline float safe_hypot3(float a, float b, float c) {\n"
    "    float aa = fabs(a), bb = fabs(b), cc = fabs(c);\n"
    "    float mx = aa > bb ? aa : bb;\n"
    "    if (cc > mx) mx = cc;\n"
    "    if (mx == 0.0f) return 0.0f;\n"
    "    float ra = aa / mx, rb = bb / mx, rc = cc / mx;\n"
    "    return mx * sqrt(ra * ra + rb * rb + rc * rc);\n"
    "}\n"
    "\n"
    "// Double-float (df2) exact Knuth/Dekker arithmetic\n"
    "struct df2 { float hi; float lo; };\n"
    "inline df2 df_make(float x) { return {x, 0.0f}; }\n"
    "inline df2 df_qts(float a, float b) { float s = a + b; return {s, b - (s - a)}; }\n"
    "inline df2 df_ts(float a, float b) {\n"
    "    float s = a + b; float v = s - a;\n"
    "    return {s, (a - (s - v)) + (b - v)};\n"
    "}\n"
    "inline df2 df_add(df2 a, df2 b) {\n"
    "    df2 s = df_ts(a.hi, b.hi); df2 t = df_ts(a.lo, b.lo);\n"
    "    s.lo += t.hi; s = df_qts(s.hi, s.lo); s.lo += t.lo;\n"
    "    return df_qts(s.hi, s.lo);\n"
    "}\n"
    "inline df2 df_add_f(df2 a, float b) {\n"
    "    df2 s = df_ts(a.hi, b);\n"
    "    s.lo += a.lo;\n"
    "    return df_qts(s.hi, s.lo);\n"
    "}\n"
    "\n"
    "kernel void k_zero_u32(device uint *buf [[buffer(0)]],\n"
    "                       constant uint &n [[buffer(1)]],\n"
    "                       uint tid [[thread_position_in_grid]]) {\n"
    "    for (uint i = tid; i < n; i += 32u) buf[i] = 0u;\n"
    "}\n"
    "\n"
    "// cfg = {count, stride, items, mode}: mode bit0=write_sum, bit1=write_stat\n"
    "kernel void k_summary_f32(device const float *a [[buffer(0)]],\n"
    "                          device FrStat *st [[buffer(1)]],\n"
    "                          device uint *summary [[buffer(2)]],\n"
    "                          constant uint4 &cfg [[buffer(3)]],\n"
    "                          uint tid [[thread_index_in_threadgroup]],\n"
    "                          uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                          uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    uint cnt = cfg.x, stride = cfg.y, items = cfg.z, mode = cfg.w;\n"
    "    float tot = 0.0f, pk = 0.0f;\n"
    "    uint nf = 0u;\n"
    "    for (uint i = tid; i < cnt; i += 256u) {\n"
    "        float v = a[i * stride];\n"
    "        if (!isfinite(v)) { nf = ST_NONFIN; continue; }\n"
    "        tot += v;\n"
    "        float av = fabs(v);\n"
    "        if (av > pk) pk = av;\n"
    "    }\n"
    "    float sg_tot = simd_sum(tot);\n"
    "    float sg_pk = simd_max(pk);\n"
    "    uint sg_nf = simd_or(nf);\n"
    "    threadgroup float tg_tot[8], tg_pk[8];\n"
    "    threadgroup uint tg_nf[8];\n"
    "    if (sg_l == 0u) { tg_tot[sg_id] = sg_tot; tg_pk[sg_id] = sg_pk; tg_nf[sg_id] = sg_nf; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float g_pk = 0.0f;\n"
    "    if (tid == 0u) {\n"
    "        float gt = 0.0f; uint gn = 0u;\n"
    "        for (uint s = 0u; s < 8u; s++) {\n"
    "            gt += tg_tot[s];\n"
    "            if (tg_pk[s] > g_pk) g_pk = tg_pk[s];\n"
    "            gn |= tg_nf[s];\n"
    "        }\n"
    "        if (gn != 0u) st_set(st, gn);\n"
    "        tg_tot[0] = gt; tg_pk[0] = g_pk;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    g_pk = tg_pk[0];\n"
    "    float ss = 0.0f;\n"
    "    if (g_pk > 0.0f && isfinite(g_pk)) {\n"
    "        for (uint i = tid; i < cnt; i += 256u) {\n"
    "            float v = a[i * stride];\n"
    "            if (!isfinite(v)) continue;\n"
    "            float r = fabs(v) / g_pk;\n"
    "            ss += r * r;\n"
    "        }\n"
    "    }\n"
    "    float sg_ss = simd_sum(ss);\n"
    "    if (sg_l == 0u) tg_pk[sg_id] = sg_ss;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float g_ss = 0.0f;\n"
    "        for (uint s = 0u; s < 8u; s++) g_ss += tg_pk[s];\n"
    "        float g_tot = tg_tot[0];\n"
    "        float rms = (cnt > 0u && g_pk > 0.0f) ? (g_pk * sqrt(g_ss / float(cnt))) : 0.0f;\n"
    "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "        float scode = (sf & ST_NONFIN) ? 1.0f : ((sf & ST_RANGE) ? 2.0f : 0.0f);\n"
    "        if ((mode & 2u) != 0u) {\n"
    "            st->total_val = g_tot; st->ssq_sc = g_pk; st->ssq_ss = g_ss; st->peak_val = g_pk;\n"
    "        }\n"
    "        if ((mode & 1u) != 0u) {\n"
    "            summary[0] = as_type<uint>(g_tot);\n"
    "            summary[1] = as_type<uint>(rms);\n"
    "            summary[2] = as_type<uint>(g_pk);\n"
    "            summary[3] = as_type<uint>(scode);\n"
    "            summary[4] = items;\n"
    "            summary[5] = sf;\n"
    "            summary[6] = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
    "            summary[7] = atomic_load_explicit(&st->aux_count, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Pillar 1: 2D Phase-Field Brittle Fracture (Single-CB Miehe Q4)\n"
    "// -------------------------------------------------------------------\n"
    "kernel void k_pf_val(device const uint *bc [[buffer(0)]],\n"
    "                     device const float *force [[buffer(1)]],\n"
    "                     device const float *u [[buffer(2)]],\n"
    "                     device const float *d [[buffer(3)]],\n"
    "                     device const float *h [[buffer(4)]],\n"
    "                     device FrStat *st [[buffer(5)]],\n"
    "                     constant FrPfP &p [[buffer(6)]],\n"
    "                     uint gid [[thread_position_in_grid]]) {\n"
    "    uint nn = p.nx * p.ny;\n"
    "    if (gid >= nn) return;\n"
    "    uint err = 0u;\n"
    "    float ux = u[2u * gid], uy = u[2u * gid + 1u];\n"
    "    float dv = d[gid], hv = h[gid];\n"
    "    if (!isfinite(ux) || !isfinite(uy) || !isfinite(dv) || !isfinite(hv)) err |= ST_NONFIN;\n"
    "    if ((p.mask & 1u) != 0u) {\n"
    "        if (!isfinite(force[2u * gid]) || !isfinite(force[2u * gid + 1u])) err |= ST_NONFIN;\n"
    "    }\n"
    "    if ((bc[gid] & ~7u) != 0u) err |= ST_RANGE;\n"
    "    if (isfinite(dv) && (dv < 0.0f || dv > 1.0f)) err |= ST_RANGE;\n"
    "    if (isfinite(hv) && hv < 0.0f) err |= ST_RANGE;\n"
    "    if (err != 0u) st_set(st, err);\n"
    "}\n"
    "\n"
    "// em_out[e * 8] = {c11, c22, c12, c13, c23, c33, psi_p, 0}\n"
    "kernel void k_pf_elem_mat(device const float *u [[buffer(0)]],\n"
    "                          device const float *d [[buffer(1)]],\n"
    "                          device float *em_out [[buffer(2)]],\n"
    "                          device FrStat *st [[buffer(3)]],\n"
    "                          constant FrPfP &p [[buffer(4)]],\n"
    "                          uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= p.ex_n || gid.y >= p.ey_n) return;\n"
    "    if (st_has_err(st)) return;\n"
    "    uint n00 = gid.y * p.nx + gid.x;\n"
    "    uint n10 = n00 + 1u, n01 = n00 + p.nx, n11 = n01 + 1u;\n"
    "    float ux00 = u[2u * n00], uy00 = u[2u * n00 + 1u];\n"
    "    float ux10 = u[2u * n10], uy10 = u[2u * n10 + 1u];\n"
    "    float ux01 = u[2u * n01], uy01 = u[2u * n01 + 1u];\n"
    "    float ux11 = u[2u * n11], uy11 = u[2u * n11 + 1u];\n"
    "    float exx = ((ux10 - ux00) + (ux11 - ux01)) / (2.0f * p.dx);\n"
    "    float eyy = ((uy01 - uy00) + (uy11 - uy10)) / (2.0f * p.dy);\n"
    "    float gxy = ((ux01 - ux00) + (ux11 - ux10)) / (2.0f * p.dy) +\n"
    "                ((uy10 - uy00) + (uy11 - uy01)) / (2.0f * p.dx);\n"
    "    float tr = exx + eyy;\n"
    "    float m = 0.5f * tr;\n"
    "    float hd = 0.5f * (exx - eyy);\n"
    "    float exy = 0.5f * gxy;\n"
    "    float rad = safe_hypot2(hd, exy);\n"
    "    float e1 = m + rad, e2 = m - rad;\n"
    "    float de = 0.25f * (d[n00] + d[n10] + d[n01] + d[n11]);\n"
    "    float om = 1.0f - de;\n"
    "    float g = om * om + p.k_res;\n"
    "    float tr_p = tr > 0.0f ? tr : 0.0f;\n"
    "    float e1_p = e1 > 0.0f ? e1 : 0.0f;\n"
    "    float e2_p = e2 > 0.0f ? e2 : 0.0f;\n"
    "    float psi_vol = (p.lam != 0.0f && tr_p > 0.0f) ? (0.5f * p.lam * tr_p * tr_p) : 0.0f;\n"
    "    float psi_p = psi_vol + p.mu * (e1_p * e1_p + e2_p * e2_p);\n"
    "    float c_th = 1.0f, s_th = 0.0f;\n"
    "    float mag_e = fabs(e1) + fabs(e2);\n"
    "    if (rad > 1e-12f * mag_e + 1e-30f) {\n"
    "        float c2 = hd / rad;\n"
    "        if (c2 > 1.0f) c2 = 1.0f;\n"
    "        if (c2 < -1.0f) c2 = -1.0f;\n"
    "        c_th = sqrt(0.5f * (1.0f + c2));\n"
    "        s_th = sqrt(0.5f * (1.0f - c2));\n"
    "        if (exy < 0.0f) s_th = -s_th;\n"
    "    }\n"
    "    float lam_e = (tr > 0.0f) ? (g * p.lam) : p.lam;\n"
    "    float mu1 = (e1 > 0.0f) ? (g * p.mu) : p.mu;\n"
    "    float mu2 = (e2 > 0.0f) ? (g * p.mu) : p.mu;\n"
    "    float ep1 = (e1 > 0.0f) ? (g * e1) : e1;\n"
    "    float ep2 = (e2 > 0.0f) ? (g * e2) : e2;\n"
    "    float mu12 = (rad > 1e-12f * mag_e + 1e-30f) ? (p.mu * ((ep1 - ep2) / (e1 - e2))) : mu1;\n"
    "    float c2 = c_th * c_th, s2 = s_th * s_th, cs = c_th * s_th;\n"
    "    float dcs = c2 - s2;\n"
    "    float k1 = 2.0f * mu1, k2 = 2.0f * mu2, k3 = 4.0f * mu12;\n"
    "    float v3_2 = 0.5f * dcs;\n"
    "    float c11 = lam_e + k1 * c2 * c2 + k2 * s2 * s2 + k3 * cs * cs;\n"
    "    float c22 = lam_e + k1 * s2 * s2 + k2 * c2 * c2 + k3 * cs * cs;\n"
    "    float c12 = lam_e + (k1 + k2 - k3) * c2 * s2;\n"
    "    float c13 = k1 * c2 * cs - k2 * s2 * cs - k3 * cs * v3_2;\n"
    "    float c23 = k1 * s2 * cs - k2 * c2 * cs + k3 * cs * v3_2;\n"
    "    float c33 = (k1 + k2) * cs * cs + k3 * v3_2 * v3_2;\n"
    "    if (!isfinite(psi_p) || !isfinite(c11) || !isfinite(c22) || !isfinite(c12) ||\n"
    "        !isfinite(c13) || !isfinite(c23) || !isfinite(c33)) {\n"
    "        st_set(st, ST_NONFIN);\n"
    "        return;\n"
    "    }\n"
    "    uint eid = gid.y * p.ex_n + gid.x;\n"
    "    uint base = eid * 8u;\n"
    "    em_out[base + 0u] = c11; em_out[base + 1u] = c22; em_out[base + 2u] = c12;\n"
    "    em_out[base + 3u] = c13; em_out[base + 4u] = c23; em_out[base + 5u] = c33;\n"
    "    em_out[base + 6u] = psi_p; em_out[base + 7u] = 0.0f;\n"
    "}\n"
    "\n"
    "inline void pf_corner_ku(device const float *em_e, device const float *x,\n"
    "                         uint nx, uint ex, uint ey, uint loc,\n"
    "                         float ryx, float rxy,\n"
    "                         thread float &fx, thread float &fy,\n"
    "                         thread float &dxx, thread float &dyy) {\n"
    "    float sxi = (loc & 1u) ? 1.0f : -1.0f;\n"
    "    float syi = (loc & 2u) ? 1.0f : -1.0f;\n"
    "    uint n0 = ey * nx + ex;\n"
    "    float c11 = em_e[0], c22 = em_e[1], c12 = em_e[2];\n"
    "    float c13 = em_e[3], c23 = em_e[4], c33 = em_e[5];\n"
    "    for (uint j = 0u; j < 4u; j++) {\n"
    "        uint nj = n0 + (j & 1u) + ((j & 2u) ? nx : 0u);\n"
    "        float sxj = (j & 1u) ? 1.0f : -1.0f;\n"
    "        float syj = (j & 2u) ? 1.0f : -1.0f;\n"
    "        float gxx = ryx * (1.0f / 6.0f) * (sxi * sxj) * (syi * syj > 0.0f ? 2.0f : 1.0f);\n"
    "        float gyy = rxy * (1.0f / 6.0f) * (syi * syj) * (sxi * sxj > 0.0f ? 2.0f : 1.0f);\n"
    "        float gxy = 0.25f * (sxi * syj), gyx = 0.25f * (syi * sxj);\n"
    "        float kxx = c11 * gxx + c33 * gyy + c13 * (gxy + gyx);\n"
    "        float kxy = c12 * gxy + c33 * gyx + c13 * gxx + c23 * gyy;\n"
    "        float kyx = c12 * gyx + c33 * gxy + c13 * gxx + c23 * gyy;\n"
    "        float kyy = c33 * gxx + c22 * gyy + c23 * (gxy + gyx);\n"
    "        float ux = x[2u * nj], uy = x[2u * nj + 1u];\n"
    "        fx += kxx * ux + kxy * uy;\n"
    "        fy += kyx * ux + kyy * uy;\n"
    "        if (j == loc) { dxx += kxx; dyy += kyy; }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_pf_disp_init(device const float *em [[buffer(0)]],\n"
    "                           device const uint *bc [[buffer(1)]],\n"
    "                           device const float *force [[buffer(2)]],\n"
    "                           device const float *u [[buffer(3)]],\n"
    "                           device float *r_v [[buffer(4)]],\n"
    "                           device float *z_v [[buffer(5)]],\n"
    "                           device float *p_v [[buffer(6)]],\n"
    "                           device float *diag_v [[buffer(7)]],\n"
    "                           device float2 *part [[buffer(8)]],\n"
    "                           device FrStat *st [[buffer(9)]],\n"
    "                           constant FrPfP &p [[buffer(10)]],\n"
    "                           uint2 gid [[thread_position_in_grid]],\n"
    "                           uint tid [[thread_index_in_threadgroup]],\n"
    "                           uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                           uint2 ntgs [[threadgroups_per_grid]],\n"
    "                           uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                           uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    float rz = 0.0f, bn = 0.0f;\n"
    "    if (gid.x < p.nx && gid.y < p.ny) {\n"
    "        uint ix = gid.x, iy = gid.y, nid = iy * p.nx + ix;\n"
    "        uint mask = bc[nid];\n"
    "        float fx = 0.0f, fy = 0.0f, dxx = 0.0f, dyy = 0.0f;\n"
    "        if (ix > 0u && iy > 0u)\n"
    "            pf_corner_ku(em + ((iy - 1u) * p.ex_n + (ix - 1u)) * 8u, u, p.nx, ix - 1u, iy - 1u, 3u, p.ryx, p.rxy, fx, fy, dxx, dyy);\n"
    "        if (ix < p.ex_n && iy > 0u)\n"
    "            pf_corner_ku(em + ((iy - 1u) * p.ex_n + ix) * 8u, u, p.nx, ix, iy - 1u, 2u, p.ryx, p.rxy, fx, fy, dxx, dyy);\n"
    "        if (ix > 0u && iy < p.ey_n)\n"
    "            pf_corner_ku(em + (iy * p.ex_n + (ix - 1u)) * 8u, u, p.nx, ix - 1u, iy, 1u, p.ryx, p.rxy, fx, fy, dxx, dyy);\n"
    "        if (ix < p.ex_n && iy < p.ey_n)\n"
    "            pf_corner_ku(em + (iy * p.ex_n + ix) * 8u, u, p.nx, ix, iy, 0u, p.ryx, p.rxy, fx, fy, dxx, dyy);\n"
    "        float bx = (p.mask & 1u) ? force[2u * nid] : 0.0f;\n"
    "        float by = (p.mask & 1u) ? force[2u * nid + 1u] : 0.0f;\n"
    "        float rx = (mask & 1u) ? 0.0f : (bx - fx);\n"
    "        float ry = (mask & 2u) ? 0.0f : (by - fy);\n"
    "        float dxv = ((mask & 1u) || dxx <= 0.0f) ? 1.0f : dxx;\n"
    "        float dyv = ((mask & 2u) || dyy <= 0.0f) ? 1.0f : dyy;\n"
    "        float zx = rx / dxv, zy = ry / dyv;\n"
    "        r_v[2u * nid] = rx; r_v[2u * nid + 1u] = ry;\n"
    "        z_v[2u * nid] = zx; z_v[2u * nid + 1u] = zy;\n"
    "        p_v[2u * nid] = zx; p_v[2u * nid + 1u] = zy;\n"
    "        diag_v[2u * nid] = dxv; diag_v[2u * nid + 1u] = dyv;\n"
    "        rz = rx * zx + ry * zy; bn = rx * rx + ry * ry;\n"
    "    }\n"
    "    float s_rz = simd_sum(rz), s_bn = simd_sum(bn);\n"
    "    threadgroup float tg_rz[8], tg_bn[8];\n"
    "    if (sg_l == 0u) { tg_rz[sg] = s_rz; tg_bn[sg] = s_bn; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float tr = 0.0f, tb = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) { tr += tg_rz[k]; tb += tg_bn[k]; }\n"
    "        part[tgid.y * ntgs.x + tgid.x] = float2(tr, tb);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_pf_disp_init_fin(device const float2 *part [[buffer(0)]],\n"
    "                               device FrPfState *ps [[buffer(1)]],\n"
    "                               device FrStat *st [[buffer(2)]],\n"
    "                               constant FrPfP &p [[buffer(3)]],\n"
    "                               uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    if (simd_broadcast(st_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
    "    float rz = 0.0f, bn = 0.0f;\n"
    "    for (uint i = sg_l; i < p.n_tgs; i += 32u) { rz += part[i].x; bn += part[i].y; }\n"
    "    rz = simd_sum(rz); bn = simd_sum(bn);\n"
    "    if (sg_l == 0u) {\n"
    "        if (!isfinite(rz) || !isfinite(bn)) { st_set(st, ST_NONFIN); return; }\n"
    "        ps->rz_old = rz;\n"
    "        ps->tol2 = p.tol * p.tol * (bn > 1e-30f ? bn : 1.0f);\n"
    "        ps->disp_done = (p.fixed_it == 0u && rz <= 1e-30f) ? 1u : 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_pf_disp_ku(device const float *em [[buffer(0)]],\n"
    "                         device const uint *bc [[buffer(1)]],\n"
    "                         device const float *p_v [[buffer(2)]],\n"
    "                         device float *ap_v [[buffer(3)]],\n"
    "                         device float *part [[buffer(4)]],\n"
    "                         device const FrPfState *ps [[buffer(5)]],\n"
    "                         device FrStat *st [[buffer(6)]],\n"
    "                         constant FrPfP &p [[buffer(7)]],\n"
    "                         uint2 gid [[thread_position_in_grid]],\n"
    "                         uint tid [[thread_index_in_threadgroup]],\n"
    "                         uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                         uint2 ntgs [[threadgroups_per_grid]],\n"
    "                         uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                         uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || ps->disp_done != 0u) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    float pap = 0.0f;\n"
    "    if (gid.x < p.nx && gid.y < p.ny) {\n"
    "        uint ix = gid.x, iy = gid.y, nid = iy * p.nx + ix;\n"
    "        uint mask = bc[nid];\n"
    "        float fx = 0.0f, fy = 0.0f, dxx = 0.0f, dyy = 0.0f;\n"
    "        if (ix > 0u && iy > 0u)\n"
    "            pf_corner_ku(em + ((iy - 1u) * p.ex_n + (ix - 1u)) * 8u, p_v, p.nx, ix - 1u, iy - 1u, 3u, p.ryx, p.rxy, fx, fy, dxx, dyy);\n"
    "        if (ix < p.ex_n && iy > 0u)\n"
    "            pf_corner_ku(em + ((iy - 1u) * p.ex_n + ix) * 8u, p_v, p.nx, ix, iy - 1u, 2u, p.ryx, p.rxy, fx, fy, dxx, dyy);\n"
    "        if (ix > 0u && iy < p.ey_n)\n"
    "            pf_corner_ku(em + (iy * p.ex_n + (ix - 1u)) * 8u, p_v, p.nx, ix - 1u, iy, 1u, p.ryx, p.rxy, fx, fy, dxx, dyy);\n"
    "        if (ix < p.ex_n && iy < p.ey_n)\n"
    "            pf_corner_ku(em + (iy * p.ex_n + ix) * 8u, p_v, p.nx, ix, iy, 0u, p.ryx, p.rxy, fx, fy, dxx, dyy);\n"
    "        if ((mask & 1u) != 0u) fx = 0.0f;\n"
    "        if ((mask & 2u) != 0u) fy = 0.0f;\n"
    "        ap_v[2u * nid] = fx; ap_v[2u * nid + 1u] = fy;\n"
    "        pap = p_v[2u * nid] * fx + p_v[2u * nid + 1u] * fy;\n"
    "    }\n"
    "    float s_p = simd_sum(pap);\n"
    "    threadgroup float tg_p[8];\n"
    "    if (sg_l == 0u) tg_p[sg] = s_p;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float tp = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) tp += tg_p[k];\n"
    "        part[tgid.y * ntgs.x + tgid.x] = tp;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_pf_disp_alpha(device const float *part [[buffer(0)]],\n"
    "                            device FrPfState *ps [[buffer(1)]],\n"
    "                            device FrStat *st [[buffer(2)]],\n"
    "                            constant FrPfP &p [[buffer(3)]],\n"
    "                            uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    if (simd_broadcast((st_has_err(st) || ps->disp_done != 0u) ? 1u : 0u, 0) != 0u) return;\n"
    "    float pap = 0.0f;\n"
    "    for (uint i = sg_l; i < p.n_tgs; i += 32u) pap += part[i];\n"
    "    pap = simd_sum(pap);\n"
    "    if (sg_l == 0u) {\n"
    "        ps->iters_used++;\n"
    "        if (!isfinite(pap)) { st_set(st, ST_NONFIN); return; }\n"
    "        if (pap <= 1e-30f || ps->rz_old <= 1e-30f) {\n"
    "            ps->alpha = 0.0f;\n"
    "            if (p.fixed_it == 0u) ps->disp_done = 1u;\n"
    "            return;\n"
    "        }\n"
    "        float al = ps->rz_old / pap;\n"
    "        if (!isfinite(al)) { st_set(st, ST_NONFIN); return; }\n"
    "        ps->alpha = al;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_pf_disp_upd(device float *u [[buffer(0)]],\n"
    "                          device float *r_v [[buffer(1)]],\n"
    "                          device float *z_v [[buffer(2)]],\n"
    "                          device const float *p_v [[buffer(3)]],\n"
    "                          device const float *ap_v [[buffer(4)]],\n"
    "                          device const float *diag_v [[buffer(5)]],\n"
    "                          device float2 *part [[buffer(6)]],\n"
    "                          device const FrPfState *ps [[buffer(7)]],\n"
    "                          device FrStat *st [[buffer(8)]],\n"
    "                          constant FrPfP &p [[buffer(9)]],\n"
    "                          uint gid [[thread_position_in_grid]],\n"
    "                          uint tid [[thread_index_in_threadgroup]],\n"
    "                          uint tgid [[threadgroup_position_in_grid]],\n"
    "                          uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                          uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || ps->disp_done != 0u) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nn2 = p.nx * p.ny * 2u;\n"
    "    float al = ps->alpha;\n"
    "    float rz = 0.0f, rn = 0.0f;\n"
    "    if (gid < nn2) {\n"
    "        float un = u[gid] + al * p_v[gid];\n"
    "        float rnv = r_v[gid] - al * ap_v[gid];\n"
    "        float zn = rnv / diag_v[gid];\n"
    "        u[gid] = un; r_v[gid] = rnv; z_v[gid] = zn;\n"
    "        rz = rnv * zn; rn = rnv * rnv;\n"
    "    }\n"
    "    float s_rz = simd_sum(rz), s_rn = simd_sum(rn);\n"
    "    threadgroup float tg_rz[8], tg_rn[8];\n"
    "    if (sg_l == 0u) { tg_rz[sg] = s_rz; tg_rn[sg] = s_rn; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float tr = 0.0f, tn = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) { tr += tg_rz[k]; tn += tg_rn[k]; }\n"
    "        part[tgid] = float2(tr, tn);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_pf_disp_beta(device const float2 *part [[buffer(0)]],\n"
    "                           device FrPfState *ps [[buffer(1)]],\n"
    "                           device FrStat *st [[buffer(2)]],\n"
    "                           constant uint &n_part [[buffer(3)]],\n"
    "                           constant FrPfP &p [[buffer(4)]],\n"
    "                           uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    if (simd_broadcast((st_has_err(st) || ps->disp_done != 0u) ? 1u : 0u, 0) != 0u) return;\n"
    "    float rz = 0.0f, rn = 0.0f;\n"
    "    for (uint i = sg_l; i < n_part; i += 32u) { rz += part[i].x; rn += part[i].y; }\n"
    "    rz = simd_sum(rz); rn = simd_sum(rn);\n"
    "    if (sg_l == 0u) {\n"
    "        if (!isfinite(rz) || !isfinite(rn)) { st_set(st, ST_NONFIN); return; }\n"
    "        if (p.fixed_it == 0u && rn <= ps->tol2) { ps->disp_done = 1u; ps->beta = 0.0f; return; }\n"
    "        float be = ps->rz_old > 1e-30f ? (rz / ps->rz_old) : 0.0f;\n"
    "        ps->beta = (isfinite(be) && be <= 100.0f) ? be : 0.0f;\n"
    "        ps->rz_old = rz;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_pf_disp_p(device float *p_v [[buffer(0)]],\n"
    "                        device const float *z_v [[buffer(1)]],\n"
    "                        device const FrPfState *ps [[buffer(2)]],\n"
    "                        device FrStat *st [[buffer(3)]],\n"
    "                        constant FrPfP &p [[buffer(4)]],\n"
    "                        uint gid [[thread_position_in_grid]]) {\n"
    "    uint nn2 = p.nx * p.ny * 2u;\n"
    "    if (gid >= nn2 || st_has_err(st) || ps->disp_done != 0u) return;\n"
    "    p_v[gid] = z_v[gid] + ps->beta * p_v[gid];\n"
    "}\n"
    "\n"
    "kernel void k_pf_hist_rhs(device const float *em [[buffer(0)]],\n"
    "                          device const uint *bc [[buffer(1)]],\n"
    "                          device const float *d_io [[buffer(2)]],\n"
    "                          device float *h_io [[buffer(3)]],\n"
    "                          device float *d_old [[buffer(4)]],\n"
    "                          device float *d_rhs [[buffer(5)]],\n"
    "                          device uint *act [[buffer(6)]],\n"
    "                          device float *p_v [[buffer(7)]],\n"
    "                          device FrPfState *ps [[buffer(8)]],\n"
    "                          device FrStat *st [[buffer(9)]],\n"
    "                          constant FrPfP &p [[buffer(10)]],\n"
    "                          uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= p.nx || gid.y >= p.ny) return;\n"
    "    if (st_has_err(st)) return;\n"
    "    uint ix = gid.x, iy = gid.y, nid = iy * p.nx + ix;\n"
    "    float sp = 0.0f; int cnt = 0;\n"
    "    if (ix > 0u && iy > 0u) { sp += em[((iy - 1u) * p.ex_n + (ix - 1u)) * 8u + 6u]; cnt++; }\n"
    "    if (ix < p.ex_n && iy > 0u) { sp += em[((iy - 1u) * p.ex_n + ix) * 8u + 6u]; cnt++; }\n"
    "    if (ix > 0u && iy < p.ey_n) { sp += em[(iy * p.ex_n + (ix - 1u)) * 8u + 6u]; cnt++; }\n"
    "    if (ix < p.ex_n && iy < p.ey_n) { sp += em[(iy * p.ex_n + ix) * 8u + 6u]; cnt++; }\n"
    "    float pn = sp / float(cnt);\n"
    "    if (!isfinite(pn)) { st_set(st, ST_NONFIN); return; }\n"
    "    float hn = h_io[nid];\n"
    "    if (pn > hn) { hn = pn; h_io[nid] = hn; }\n"
    "    d_old[nid] = d_io[nid];\n"
    "    float wx = (ix == 0u || ix == p.nx - 1u) ? 0.5f : 1.0f;\n"
    "    float wy = (iy == 0u || iy == p.ny - 1u) ? 0.5f : 1.0f;\n"
    "    d_rhs[nid] = (bc[nid] & 4u) ? 0.0f : (p.area * wx * wy) * (2.0f * hn - p.at1_thr);\n"
    "    act[nid] = 0u;\n"
    "    p_v[nid] = 0.0f;\n"
    "    if (nid == 0u) { ps->dmg_done = 0u; ps->drz_prev = 0.0f; ps->cur_it = 0u; }\n"
    "}\n"
    "\n"
    "kernel void k_pf_dmg_step1(device const float *h_io [[buffer(0)]],\n"
    "                           device const uint *bc [[buffer(1)]],\n"
    "                           device const float *d_io [[buffer(2)]],\n"
    "                           device const float *d_old [[buffer(3)]],\n"
    "                           device const float *d_rhs [[buffer(4)]],\n"
    "                           device uint *act [[buffer(5)]],\n"
    "                           device float *z_v [[buffer(6)]],\n"
    "                           device float *r_v [[buffer(7)]],\n"
    "                           device float4 *part [[buffer(8)]],\n"
    "                           device FrPfState *ps [[buffer(9)]],\n"
    "                           device FrStat *st [[buffer(10)]],\n"
    "                           constant FrPfP &p [[buffer(11)]],\n"
    "                           constant uint &is_first [[buffer(12)]],\n"
    "                           uint2 gid [[thread_position_in_grid]],\n"
    "                           uint tid [[thread_index_in_threadgroup]],\n"
    "                           uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                           uint2 ntgs [[threadgroups_per_grid]],\n"
    "                           uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                           uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || ps->dmg_done != 0u) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    float rz = 0.0f, rn = 0.0f, db = 0.0f;\n"
    "    if (gid.x < p.nx && gid.y < p.ny) {\n"
    "        uint ix = gid.x, iy = gid.y, nid = iy * p.nx + ix;\n"
    "        if ((bc[nid] & 4u) != 0u) {\n"
    "            z_v[nid] = 0.0f; r_v[nid] = 0.0f;\n"
    "        } else {\n"
    "            float wx = (ix == 0u || ix == p.nx - 1u) ? 0.5f : 1.0f;\n"
    "            float wy = (iy == 0u || iy == p.ny - 1u) ? 0.5f : 1.0f;\n"
    "            float m_i = p.area * wx * wy;\n"
    "            float wh = p.ryx * wy, wv = p.rxy * wx;\n"
    "            float ld = 0.0f, lo = 0.0f;\n"
    "            if (ix > 0u) { ld += wh; lo += wh * d_io[nid - 1u]; }\n"
    "            if (ix + 1u < p.nx) { ld += wh; lo += wh * d_io[nid + 1u]; }\n"
    "            if (iy > 0u) { ld += wv; lo += wv * d_io[nid - p.nx]; }\n"
    "            if (iy + 1u < p.ny) { ld += wv; lo += wv * d_io[nid + p.nx]; }\n"
    "            float a_ii = m_i * (p.c_mass + 2.0f * h_io[nid]) + p.c_lap * ld;\n"
    "            float dv = a_ii > 0.0f ? a_ii : 1.0f;\n"
    "            float rhs_v = d_rhs[nid];\n"
    "            if (is_first != 0u) db = rhs_v * rhs_v;\n"
    "            float ad = a_ii * d_io[nid] - p.c_lap * lo;\n"
    "            float ri = rhs_v - ad;\n"
    "            uint a_new = 0u;\n"
    "            if (d_io[nid] <= d_old[nid] + 1e-7f && ri <= 0.0f) a_new = 1u;\n"
    "            else if (d_io[nid] >= 1.0f - 1e-7f && ri >= 0.0f) a_new = 2u;\n"
    "            if (a_new != act[nid]) {\n"
    "                act[nid] = a_new;\n"
    "                atomic_store_explicit(&ps->act_changed, 1u, memory_order_relaxed);\n"
    "            }\n"
    "            float rf = (a_new == 0u) ? ri : 0.0f;\n"
    "            float zi = rf / dv;\n"
    "            z_v[nid] = zi;\n"
    "            r_v[nid] = rf;\n"
    "            rz = rf * zi; rn = rf * rf;\n"
    "        }\n"
    "    }\n"
    "    float s_rz = simd_sum(rz), s_rn = simd_sum(rn), s_db = simd_sum(db);\n"
    "    threadgroup float tg_rz[8], tg_rn[8], tg_db[8];\n"
    "    if (sg_l == 0u) { tg_rz[sg] = s_rz; tg_rn[sg] = s_rn; tg_db[sg] = s_db; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float tr = 0.0f, tn = 0.0f, tb = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) { tr += tg_rz[k]; tn += tg_rn[k]; tb += tg_db[k]; }\n"
    "        part[tgid.y * ntgs.x + tgid.x] = float4(tr, tn, tb, 0.0f);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_pf_dmg_beta(device const float4 *part [[buffer(0)]],\n"
    "                          device FrPfState *ps [[buffer(1)]],\n"
    "                          device FrStat *st [[buffer(2)]],\n"
    "                          constant FrPfP &p [[buffer(3)]],\n"
    "                          constant uint &is_first [[buffer(4)]],\n"
    "                          uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    if (simd_broadcast((st_has_err(st) || ps->dmg_done != 0u) ? 1u : 0u, 0) != 0u) return;\n"
    "    float rz = 0.0f, rn = 0.0f, db = 0.0f;\n"
    "    for (uint i = sg_l; i < p.n_tgs; i += 32u) { rz += part[i].x; rn += part[i].y; db += part[i].z; }\n"
    "    rz = simd_sum(rz); rn = simd_sum(rn); db = simd_sum(db);\n"
    "    if (sg_l == 0u) {\n"
    "        ps->iters_used++;\n"
    "        uint chg = atomic_exchange_explicit(&ps->act_changed, 0u, memory_order_relaxed);\n"
    "        if (!isfinite(rz) || !isfinite(rn) || !isfinite(db)) { st_set(st, ST_NONFIN); return; }\n"
    "        if (is_first != 0u) ps->d_tol2 = p.tol * p.tol * (db > 1e-30f ? db : 1.0f);\n"
    "        if (p.fixed_it == 0u && rn <= ps->d_tol2) { ps->dmg_done = 1u; return; }\n"
    "        float be = (is_first == 0u && chg == 0u && ps->drz_prev > 1e-30f) ? (rz / ps->drz_prev) : 0.0f;\n"
    "        ps->d_beta = (isfinite(be) && be <= 100.0f) ? be : 0.0f;\n"
    "        ps->pad0 = rz;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_pf_dmg_upd_p(device const uint *bc [[buffer(0)]],\n"
    "                           device const uint *act [[buffer(1)]],\n"
    "                           device const float *z_v [[buffer(2)]],\n"
    "                           device float *p_v [[buffer(3)]],\n"
    "                           device const FrPfState *ps [[buffer(4)]],\n"
    "                           device FrStat *st [[buffer(5)]],\n"
    "                           constant FrPfP &p [[buffer(6)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    uint nn = p.nx * p.ny;\n"
    "    if (gid >= nn || st_has_err(st) || ps->dmg_done != 0u) return;\n"
    "    p_v[gid] = (act[gid] == 0u && (bc[gid] & 4u) == 0u) ? (z_v[gid] + ps->d_beta * p_v[gid]) : 0.0f;\n"
    "}\n"
    "\n"
    "kernel void k_pf_dmg_ap(device const float *h_io [[buffer(0)]],\n"
    "                        device const uint *bc [[buffer(1)]],\n"
    "                        device const float *p_v [[buffer(2)]],\n"
    "                        device const float *r_v [[buffer(3)]],\n"
    "                        device float2 *part [[buffer(4)]],\n"
    "                        device const FrPfState *ps [[buffer(5)]],\n"
    "                        device FrStat *st [[buffer(6)]],\n"
    "                        constant FrPfP &p [[buffer(7)]],\n"
    "                        uint2 gid [[thread_position_in_grid]],\n"
    "                        uint tid [[thread_index_in_threadgroup]],\n"
    "                        uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                        uint2 ntgs [[threadgroups_per_grid]],\n"
    "                        uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                        uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || ps->dmg_done != 0u) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    float pap = 0.0f, rp = 0.0f;\n"
    "    if (gid.x < p.nx && gid.y < p.ny) {\n"
    "        uint ix = gid.x, iy = gid.y, nid = iy * p.nx + ix;\n"
    "        if ((bc[nid] & 4u) == 0u) {\n"
    "            float wx = (ix == 0u || ix == p.nx - 1u) ? 0.5f : 1.0f;\n"
    "            float wy = (iy == 0u || iy == p.ny - 1u) ? 0.5f : 1.0f;\n"
    "            float m_i = p.area * wx * wy;\n"
    "            float wh = p.ryx * wy, wv = p.rxy * wx;\n"
    "            float ld = 0.0f, lo = 0.0f;\n"
    "            if (ix > 0u) { ld += wh; lo += wh * p_v[nid - 1u]; }\n"
    "            if (ix + 1u < p.nx) { ld += wh; lo += wh * p_v[nid + 1u]; }\n"
    "            if (iy > 0u) { ld += wv; lo += wv * p_v[nid - p.nx]; }\n"
    "            if (iy + 1u < p.ny) { ld += wv; lo += wv * p_v[nid + p.nx]; }\n"
    "            float a_ii = m_i * (p.c_mass + 2.0f * h_io[nid]) + p.c_lap * ld;\n"
    "            float pv = p_v[nid];\n"
    "            float ap = a_ii * pv - p.c_lap * lo;\n"
    "            pap = pv * ap;\n"
    "            rp = r_v[nid] * pv;\n"
    "        }\n"
    "    }\n"
    "    float s_p = simd_sum(pap), s_r = simd_sum(rp);\n"
    "    threadgroup float tg_p[8], tg_r[8];\n"
    "    if (sg_l == 0u) { tg_p[sg] = s_p; tg_r[sg] = s_r; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float tp = 0.0f, tr = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) { tp += tg_p[k]; tr += tg_r[k]; }\n"
    "        part[tgid.y * ntgs.x + tgid.x] = float2(tp, tr);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_pf_dmg_alpha(device const float2 *part [[buffer(0)]],\n"
    "                           device FrPfState *ps [[buffer(1)]],\n"
    "                           device FrStat *st [[buffer(2)]],\n"
    "                           constant FrPfP &p [[buffer(3)]],\n"
    "                           uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    if (simd_broadcast((st_has_err(st) || ps->dmg_done != 0u) ? 1u : 0u, 0) != 0u) return;\n"
    "    float pap = 0.0f, rp = 0.0f;\n"
    "    for (uint i = sg_l; i < p.n_tgs; i += 32u) { pap += part[i].x; rp += part[i].y; }\n"
    "    pap = simd_sum(pap); rp = simd_sum(rp);\n"
    "    if (sg_l == 0u) {\n"
    "        atomic_store_explicit(&ps->clipped, 0u, memory_order_relaxed);\n"
    "        if (!isfinite(pap) || !isfinite(rp)) { st_set(st, ST_NONFIN); return; }\n"
    "        if (pap <= 1e-30f || rp <= 0.0f) {\n"
    "            ps->d_alpha = 0.0f; ps->drz_prev = 0.0f;\n"
    "            if (p.fixed_it == 0u && pap <= 1e-30f) ps->dmg_done = 1u;\n"
    "            return;\n"
    "        }\n"
    "        float al = rp / pap;\n"
    "        if (!isfinite(al)) { st_set(st, ST_NONFIN); return; }\n"
    "        ps->d_alpha = al;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_pf_dmg_upd_d(device const uint *bc [[buffer(0)]],\n"
    "                           device const float *d_old [[buffer(1)]],\n"
    "                           device const float *p_v [[buffer(2)]],\n"
    "                           device float *d_io [[buffer(3)]],\n"
    "                           device FrPfState *ps [[buffer(4)]],\n"
    "                           device FrStat *st [[buffer(5)]],\n"
    "                           constant FrPfP &p [[buffer(6)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    uint nn = p.nx * p.ny;\n"
    "    if (gid >= nn || st_has_err(st) || ps->dmg_done != 0u) return;\n"
    "    if ((bc[gid] & 4u) != 0u) return;\n"
    "    float dn = d_io[gid] + ps->d_alpha * p_v[gid];\n"
    "    if (!isfinite(dn)) { st_set(st, ST_NONFIN); return; }\n"
    "    float lo = d_old[gid];\n"
    "    if (dn < lo) { dn = lo; atomic_store_explicit(&ps->clipped, 1u, memory_order_relaxed); }\n"
    "    if (dn > 1.0f) { dn = 1.0f; atomic_store_explicit(&ps->clipped, 1u, memory_order_relaxed); }\n"
    "    d_io[gid] = dn;\n"
    "}\n"
    "\n"
    "kernel void k_pf_dmg_end(device FrPfState *ps [[buffer(0)]],\n"
    "                         device FrStat *st [[buffer(1)]],\n"
    "                         uint tid [[thread_position_in_grid]]) {\n"
    "    if (tid != 0u || st_has_err(st)) return;\n"
    "    uint cl = atomic_load_explicit(&ps->clipped, memory_order_relaxed);\n"
    "    ps->drz_prev = (cl != 0u || ps->d_alpha == 0.0f) ? 0.0f : ps->pad0;\n"
    "}\n"
    "\n"
    "kernel void k_pf_finalize(device const float *u [[buffer(0)]],\n"
    "                          device const float *d [[buffer(1)]],\n"
    "                          device const float *em [[buffer(2)]],\n"
    "                          device float *stress_out [[buffer(3)]],\n"
    "                          device const FrPfState *ps [[buffer(4)]],\n"
    "                          device FrStat *st [[buffer(5)]],\n"
    "                          constant FrPfP &p [[buffer(6)]],\n"
    "                          uint2 gid [[thread_position_in_grid]],\n"
    "                          uint tid [[thread_index_in_threadgroup]],\n"
    "                          uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                          uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    if (gid.x == 0u && gid.y == 0u) {\n"
    "        atomic_store_explicit(&st->max_iters, ps->iters_used, memory_order_relaxed);\n"
    "    }\n"
    "    float gam = 0.0f;\n"
    "    if (gid.x < p.ex_n && gid.y < p.ey_n && (p.mask & 4u) != 0u) {\n"
    "        uint n00 = gid.y * p.nx + gid.x;\n"
    "        float d00 = d[n00], d10 = d[n00 + 1u], d01 = d[n00 + p.nx], d11 = d[n00 + p.nx + 1u];\n"
    "        float de = 0.25f * (d00 + d10 + d01 + d11);\n"
    "        float gdx = 0.5f * ((d10 - d00) + (d11 - d01)) / p.dx;\n"
    "        float gdy = 0.5f * ((d01 - d00) + (d11 - d10)) / p.dy;\n"
    "        float g2 = gdx * gdx + gdy * gdy;\n"
    "        float dens = (p.is_at1 != 0u)\n"
    "                         ? (0.375f * (de / p.l0 + p.l0 * g2))\n"
    "                         : (0.5f * ((de * de) / p.l0 + p.l0 * g2));\n"
    "        gam = p.area * dens;\n"
    "    }\n"
    "    if ((p.mask & 4u) != 0u) {\n"
    "        float sg_g = simd_sum(gam);\n"
    "        threadgroup float tg_g[8];\n"
    "        if (sg_l == 0u) tg_g[sg] = sg_g;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float tot = 0.0f;\n"
    "            for (uint k = 0u; k < 8u; k++) tot += tg_g[k];\n"
    "            if (!isfinite(tot)) st_set(st, ST_NONFIN);\n"
    "            else if (tot != 0.0f) st_add_float(&st->aux_bits, tot);\n"
    "        }\n"
    "    }\n"
    "    if (gid.x < p.nx && gid.y < p.ny) {\n"
    "        uint ix = gid.x, iy = gid.y, nid = iy * p.nx + ix;\n"
    "        if (!isfinite(u[2u * nid]) || !isfinite(u[2u * nid + 1u]) || !isfinite(d[nid])) {\n"
    "            st_set(st, ST_NONFIN);\n"
    "            return;\n"
    "        }\n"
    "        if ((p.mask & 2u) != 0u) {\n"
    "            float sx = 0.0f, sy = 0.0f, sxy = 0.0f, ps_v = 0.0f;\n"
    "            int cnt = 0;\n"
    "            for (int dyi = -1; dyi <= 0; dyi++) {\n"
    "                int ey = int(iy) + dyi;\n"
    "                if (ey < 0 || uint(ey) >= p.ey_n) continue;\n"
    "                for (int dxi = -1; dxi <= 0; dxi++) {\n"
    "                    int ex = int(ix) + dxi;\n"
    "                    if (ex < 0 || uint(ex) >= p.ex_n) continue;\n"
    "                    uint e00 = uint(ey) * p.nx + uint(ex);\n"
    "                    uint e10 = e00 + 1u, e01 = e00 + p.nx, e11 = e01 + 1u;\n"
    "                    float exx = ((u[2u * e10] - u[2u * e00]) + (u[2u * e11] - u[2u * e01])) / (2.0f * p.dx);\n"
    "                    float eyy = ((u[2u * e01 + 1u] - u[2u * e00 + 1u]) + (u[2u * e11 + 1u] - u[2u * e10 + 1u])) / (2.0f * p.dy);\n"
    "                    float gxy = ((u[2u * e01] - u[2u * e00]) + (u[2u * e11] - u[2u * e10])) / (2.0f * p.dy) +\n"
    "                                ((u[2u * e10 + 1u] - u[2u * e00 + 1u]) + (u[2u * e11 + 1u] - u[2u * e01 + 1u])) / (2.0f * p.dx);\n"
    "                    uint eb = (uint(ey) * p.ex_n + uint(ex)) * 8u;\n"
    "                    sx += em[eb + 0u] * exx + em[eb + 2u] * eyy + em[eb + 3u] * gxy;\n"
    "                    sy += em[eb + 2u] * exx + em[eb + 1u] * eyy + em[eb + 4u] * gxy;\n"
    "                    sxy += em[eb + 3u] * exx + em[eb + 4u] * eyy + em[eb + 5u] * gxy;\n"
    "                    ps_v += em[eb + 6u];\n"
    "                    cnt++;\n"
    "                }\n"
    "            }\n"
    "            float inv = 1.0f / float(cnt);\n"
    "            float s0 = sx * inv, s1 = sy * inv, s2 = sxy * inv, s3 = ps_v * inv;\n"
    "            if (!isfinite(s0) || !isfinite(s1) || !isfinite(s2) || !isfinite(s3)) {\n"
    "                st_set(st, ST_NONFIN); return;\n"
    "            }\n"
    "            stress_out[4u * nid + 0u] = s0;\n"
    "            stress_out[4u * nid + 1u] = s1;\n"
    "            stress_out[4u * nid + 2u] = s2;\n"
    "            stress_out[4u * nid + 3u] = s3;\n"
    "        }\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 2 (Peridynamics) & Pillar 3 (LEFM J/M-Integrals)
// ---------------------------------------------------------------------------

static const char *const k_fr_msl_part2 =
    "struct FrPdP {\n"
    "    uint b_start, b_end, n_particles, n_bonds;\n"
    "    uint dim, is_osb, can_break, mask;\n"
    "    float c_bond, k_mod, mu_mod, s0;\n"
    "    float dt, half_dt_rho, damp_fac, pad0;\n"
    "};\n"
    "\n"
    "struct FrJiP {\n"
    "    uint b_start, b_end, n_pts, n_rings;\n"
    "    uint mask, pad0, pad1, pad2;\n"
    "    float lam, mu, ep, nup;\n"
    "    float kap, pad3, pad4, pad5;\n"
    "};\n"
    "\n"
    "kernel void k_pd_val(device const float *x_ref [[buffer(0)]],\n"
    "                     device const float *u_io [[buffer(1)]],\n"
    "                     device const float *v_io [[buffer(2)]],\n"
    "                     device const float *bf_in [[buffer(3)]],\n"
    "                     device const uint *row_ptr [[buffer(4)]],\n"
    "                     device const uint *col_idx [[buffer(5)]],\n"
    "                     device const uint *alive [[buffer(6)]],\n"
    "                     device FrStat *st [[buffer(7)]],\n"
    "                     constant FrPdP &p [[buffer(8)]],\n"
    "                     uint gid [[thread_position_in_grid]]) {\n"
    "    uint err = 0u;\n"
    "    if (gid < p.n_particles) {\n"
    "        float x0 = x_ref[4u * gid], x1 = x_ref[4u * gid + 1u];\n"
    "        float x2 = x_ref[4u * gid + 2u], x3 = x_ref[4u * gid + 3u];\n"
    "        float u0 = u_io[4u * gid], u1 = u_io[4u * gid + 1u];\n"
    "        float u2 = u_io[4u * gid + 2u], u3 = u_io[4u * gid + 3u];\n"
    "        if (!isfinite(x0) || !isfinite(x1) || !isfinite(x2) || !isfinite(x3) ||\n"
    "            !isfinite(u0) || !isfinite(u1) || !isfinite(u2) || !isfinite(u3)) err |= ST_NONFIN;\n"
    "        if (isfinite(x3) && !valid_pos(x3)) err |= ST_RANGE;\n"
    "        if ((p.mask & 1u) != 0u) {\n"
    "            if (!isfinite(v_io[4u * gid]) || !isfinite(v_io[4u * gid + 1u]) ||\n"
    "                !isfinite(v_io[4u * gid + 2u]) || !isfinite(v_io[4u * gid + 3u])) err |= ST_NONFIN;\n"
    "        }\n"
    "        if ((p.mask & 2u) != 0u) {\n"
    "            if (!isfinite(bf_in[4u * gid]) || !isfinite(bf_in[4u * gid + 1u]) ||\n"
    "                !isfinite(bf_in[4u * gid + 2u]) || !isfinite(bf_in[4u * gid + 3u])) err |= ST_NONFIN;\n"
    "        }\n"
    "        uint rs = row_ptr[gid], re = row_ptr[gid + 1u];\n"
    "        if (re < rs || re > p.n_bonds) err |= ST_RANGE;\n"
    "        if (gid == 0u && (rs != 0u || row_ptr[p.n_particles] != p.n_bonds)) err |= ST_RANGE;\n"
    "        if (gid >= p.b_start && gid < p.b_end && re >= rs && re <= p.n_bonds) {\n"
    "            for (uint k = rs; k < re; k++) {\n"
    "                uint j = col_idx[k];\n"
    "                if (j >= p.n_particles || j == gid || alive[k] > 1u) err |= ST_RANGE;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (err != 0u) st_set(st, err);\n"
    "}\n"
    "\n"
    "kernel void k_pd_bond_eval(device const float *x_ref [[buffer(0)]],\n"
    "                           device const float *u_io [[buffer(1)]],\n"
    "                           device const uint *row_ptr [[buffer(2)]],\n"
    "                           device const uint *col_idx [[buffer(3)]],\n"
    "                           device uint *alive [[buffer(4)]],\n"
    "                           device float *f_out [[buffer(5)]],\n"
    "                           device float *d_out [[buffer(6)]],\n"
    "                           device FrStat *st [[buffer(7)]],\n"
    "                           constant FrPdP &p [[buffer(8)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    uint i = p.b_start + gid;\n"
    "    if (i >= p.b_end || st_has_err(st)) return;\n"
    "    bool is3d = (p.dim == 3u);\n"
    "    float xi = x_ref[4u * i], yi = x_ref[4u * i + 1u];\n"
    "    float zi = is3d ? x_ref[4u * i + 2u] : 0.0f;\n"
    "    float uxi = u_io[4u * i], uyi = u_io[4u * i + 1u];\n"
    "    float uzi = is3d ? u_io[4u * i + 2u] : 0.0f;\n"
    "    uint rs = row_ptr[i], re = row_ptr[i + 1u];\n"
    "    df2 fx = df_make(0.0f), fy = df_make(0.0f), fz = df_make(0.0f), wi = df_make(0.0f);\n"
    "    float va = 0.0f, vt = 0.0f;\n"
    "    uint brk = 0u, loc_err = 0u;\n"
    "    for (uint k = rs; k < re; k++) {\n"
    "        uint j = col_idx[k];\n"
    "        float vj = x_ref[4u * j + 3u];\n"
    "        vt += vj;\n"
    "        if (alive[k] == 0u) continue;\n"
    "        float rx = x_ref[4u * j] - xi;\n"
    "        float ry = x_ref[4u * j + 1u] - yi;\n"
    "        float rz = is3d ? (x_ref[4u * j + 2u] - zi) : 0.0f;\n"
    "        float xi_l = safe_hypot3(rx, ry, rz);\n"
    "        if (!valid_pos(xi_l)) { loc_err |= ST_RANGE; continue; }\n"
    "        float yx = rx + (u_io[4u * j] - uxi);\n"
    "        float yy = ry + (u_io[4u * j + 1u] - uyi);\n"
    "        float yz = is3d ? (rz + (u_io[4u * j + 2u] - uzi)) : 0.0f;\n"
    "        float y_l = safe_hypot3(yx, yy, yz);\n"
    "        if (!isfinite(y_l)) { st_set(st, ST_NONFIN); return; }\n"
    "        float s = (y_l - xi_l) / xi_l;\n"
    "        if (!isfinite(s)) { st_set(st, ST_NONFIN); return; }\n"
    "        if (p.can_break != 0u && s > p.s0) {\n"
    "            alive[k] = 0u;\n"
    "            brk++;\n"
    "            continue;\n"
    "        }\n"
    "        va += vj;\n"
    "        if (y_l > 1.17549435e-38f) {\n"
    "            float fm = (p.c_bond * s) * vj;\n"
    "            fx = df_add_f(fx, fm * (yx / y_l));\n"
    "            fy = df_add_f(fy, fm * (yy / y_l));\n"
    "            if (is3d) fz = df_add_f(fz, fm * (yz / y_l));\n"
    "            wi = df_add_f(wi, 0.25f * p.c_bond * s * s * xi_l * vj);\n"
    "        }\n"
    "    }\n"
    "    if (loc_err != 0u) { st_set(st, loc_err); return; }\n"
    "    if (brk != 0u) atomic_fetch_add_explicit(&st->aux_count, brk, memory_order_relaxed);\n"
    "    float phi = vt > 0.0f ? (1.0f - va / vt) : 0.0f;\n"
    "    if (!isfinite(phi) || !isfinite(fx.hi) || !isfinite(fy.hi) || !isfinite(fz.hi) || !isfinite(wi.hi)) {\n"
    "        st_set(st, ST_NONFIN);\n"
    "        return;\n"
    "    }\n"
    "    phi = clamp(phi, 0.0f, 1.0f);\n"
    "    f_out[4u * i] = fx.hi; f_out[4u * i + 1u] = fy.hi;\n"
    "    f_out[4u * i + 2u] = is3d ? fz.hi : 0.0f; f_out[4u * i + 3u] = wi.hi;\n"
    "    d_out[i] = phi;\n"
    "}\n"
    "\n"
    "kernel void k_pd_osb_pass1(device const float *x_ref [[buffer(0)]],\n"
    "                           device const float *u_io [[buffer(1)]],\n"
    "                           device const uint *row_ptr [[buffer(2)]],\n"
    "                           device const uint *col_idx [[buffer(3)]],\n"
    "                           device uint *alive [[buffer(4)]],\n"
    "                           device float *m_theta [[buffer(5)]],\n"
    "                           device float *d_out [[buffer(6)]],\n"
    "                           device FrStat *st [[buffer(7)]],\n"
    "                           constant FrPdP &p [[buffer(8)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    uint i = p.b_start + gid;\n"
    "    if (i >= p.b_end || st_has_err(st)) return;\n"
    "    bool is3d = (p.dim == 3u);\n"
    "    float d_f = is3d ? 3.0f : 2.0f;\n"
    "    float xi = x_ref[4u * i], yi = x_ref[4u * i + 1u];\n"
    "    float zi = is3d ? x_ref[4u * i + 2u] : 0.0f;\n"
    "    float uxi = u_io[4u * i], uyi = u_io[4u * i + 1u];\n"
    "    float uzi = is3d ? u_io[4u * i + 2u] : 0.0f;\n"
    "    uint rs = row_ptr[i], re = row_ptr[i + 1u];\n"
    "    df2 mi = df_make(0.0f), nth = df_make(0.0f);\n"
    "    float va = 0.0f, vt = 0.0f;\n"
    "    uint brk = 0u, loc_err = 0u;\n"
    "    for (uint k = rs; k < re; k++) {\n"
    "        uint j = col_idx[k];\n"
    "        float vj = x_ref[4u * j + 3u];\n"
    "        vt += vj;\n"
    "        if (alive[k] == 0u) continue;\n"
    "        float rx = x_ref[4u * j] - xi;\n"
    "        float ry = x_ref[4u * j + 1u] - yi;\n"
    "        float rz = is3d ? (x_ref[4u * j + 2u] - zi) : 0.0f;\n"
    "        float xi_l = safe_hypot3(rx, ry, rz);\n"
    "        if (!valid_pos(xi_l)) { loc_err |= ST_RANGE; continue; }\n"
    "        float yx = rx + (u_io[4u * j] - uxi);\n"
    "        float yy = ry + (u_io[4u * j + 1u] - uyi);\n"
    "        float yz = is3d ? (rz + (u_io[4u * j + 2u] - uzi)) : 0.0f;\n"
    "        float y_l = safe_hypot3(yx, yy, yz);\n"
    "        if (!isfinite(y_l)) { st_set(st, ST_NONFIN); return; }\n"
    "        float ext = y_l - xi_l;\n"
    "        float s = ext / xi_l;\n"
    "        if (!isfinite(s)) { st_set(st, ST_NONFIN); return; }\n"
    "        if (p.can_break != 0u && s > p.s0) {\n"
    "            alive[k] = 0u;\n"
    "            brk++;\n"
    "            continue;\n"
    "        }\n"
    "        va += vj;\n"
    "        mi = df_add_f(mi, xi_l * xi_l * vj);\n"
    "        nth = df_add_f(nth, xi_l * ext * vj);\n"
    "    }\n"
    "    if (loc_err != 0u) { st_set(st, loc_err); return; }\n"
    "    if (brk != 0u) atomic_fetch_add_explicit(&st->aux_count, brk, memory_order_relaxed);\n"
    "    float m_f = mi.hi;\n"
    "    float th_f = (m_f > 1.17549435e-38f) ? (d_f * (nth.hi / m_f)) : 0.0f;\n"
    "    float phi = vt > 0.0f ? (1.0f - va / vt) : 0.0f;\n"
    "    if (!isfinite(m_f) || !isfinite(th_f) || !isfinite(phi)) {\n"
    "        st_set(st, ST_NONFIN); return;\n"
    "    }\n"
    "    m_theta[2u * i] = m_f; m_theta[2u * i + 1u] = th_f;\n"
    "    d_out[i] = clamp(phi, 0.0f, 1.0f);\n"
    "}\n"
    "\n"
    "kernel void k_pd_osb_pass2(device const float *x_ref [[buffer(0)]],\n"
    "                           device const float *u_io [[buffer(1)]],\n"
    "                           device const uint *row_ptr [[buffer(2)]],\n"
    "                           device const uint *col_idx [[buffer(3)]],\n"
    "                           device const uint *alive [[buffer(4)]],\n"
    "                           device const float *m_theta [[buffer(5)]],\n"
    "                           device float *f_out [[buffer(6)]],\n"
    "                           device FrStat *st [[buffer(7)]],\n"
    "                           constant FrPdP &p [[buffer(8)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    uint i = p.b_start + gid;\n"
    "    if (i >= p.b_end || st_has_err(st)) return;\n"
    "    bool is3d = (p.dim == 3u);\n"
    "    float d_f = is3d ? 3.0f : 2.0f;\n"
    "    float inv_d = 1.0f / d_f;\n"
    "    float c_vol = d_f * p.k_mod;\n"
    "    float c_dev = (is3d ? 15.0f : 8.0f) * p.mu_mod;\n"
    "    float xi = x_ref[4u * i], yi = x_ref[4u * i + 1u];\n"
    "    float zi = is3d ? x_ref[4u * i + 2u] : 0.0f;\n"
    "    float uxi = u_io[4u * i], uyi = u_io[4u * i + 1u];\n"
    "    float uzi = is3d ? u_io[4u * i + 2u] : 0.0f;\n"
    "    float mi = m_theta[2u * i], thi = m_theta[2u * i + 1u];\n"
    "    uint rs = row_ptr[i], re = row_ptr[i + 1u];\n"
    "    df2 fx = df_make(0.0f), fy = df_make(0.0f), fz = df_make(0.0f), w_dev = df_make(0.0f);\n"
    "    for (uint k = rs; k < re; k++) {\n"
    "        if (alive[k] == 0u) continue;\n"
    "        uint j = col_idx[k];\n"
    "        float vj = x_ref[4u * j + 3u];\n"
    "        float mj = m_theta[2u * j], thj = m_theta[2u * j + 1u];\n"
    "        float rx = x_ref[4u * j] - xi;\n"
    "        float ry = x_ref[4u * j + 1u] - yi;\n"
    "        float rz = is3d ? (x_ref[4u * j + 2u] - zi) : 0.0f;\n"
    "        float xi_l = safe_hypot3(rx, ry, rz);\n"
    "        float yx = rx + (u_io[4u * j] - uxi);\n"
    "        float yy = ry + (u_io[4u * j + 1u] - uyi);\n"
    "        float yz = is3d ? (rz + (u_io[4u * j + 2u] - uzi)) : 0.0f;\n"
    "        float y_l = safe_hypot3(yx, yy, yz);\n"
    "        float ext = y_l - xi_l;\n"
    "        float ed_i = ext - (thi * inv_d) * xi_l;\n"
    "        float ed_j = ext - (thj * inv_d) * xi_l;\n"
    "        float ti = (mi > 1.17549435e-38f) ? ((c_vol * thi * xi_l + c_dev * ed_i) / mi) : 0.0f;\n"
    "        float tj = (mj > 1.17549435e-38f) ? ((c_vol * thj * xi_l + c_dev * ed_j) / mj) : 0.0f;\n"
    "        if (y_l > 1.17549435e-38f) {\n"
    "            float fm = (ti + tj) * vj;\n"
    "            fx = df_add_f(fx, fm * (yx / y_l));\n"
    "            fy = df_add_f(fy, fm * (yy / y_l));\n"
    "            if (is3d) fz = df_add_f(fz, fm * (yz / y_l));\n"
    "        }\n"
    "        w_dev = df_add_f(w_dev, ed_i * ed_i * vj);\n"
    "    }\n"
    "    float wi = 0.5f * p.k_mod * thi * thi +\n"
    "               (mi > 1.17549435e-38f ? (0.5f * c_dev * (w_dev.hi / mi)) : 0.0f);\n"
    "    if (!isfinite(fx.hi) || !isfinite(fy.hi) || !isfinite(fz.hi) || !isfinite(wi)) {\n"
    "        st_set(st, ST_NONFIN); return;\n"
    "    }\n"
    "    f_out[4u * i] = fx.hi; f_out[4u * i + 1u] = fy.hi;\n"
    "    f_out[4u * i + 2u] = is3d ? fz.hi : 0.0f; f_out[4u * i + 3u] = wi;\n"
    "}\n"
    "\n"
    "kernel void k_pd_verlet_half1(device float *u_io [[buffer(0)]],\n"
    "                              device float *v_io [[buffer(1)]],\n"
    "                              device const float *f_in [[buffer(2)]],\n"
    "                              device const float *bf_in [[buffer(3)]],\n"
    "                              device FrStat *st [[buffer(4)]],\n"
    "                              constant FrPdP &p [[buffer(5)]],\n"
    "                              uint i [[thread_position_in_grid]]) {\n"
    "    if (i >= p.n_particles || st_has_err(st)) return;\n"
    "    if (u_io[4u * i + 3u] > 0.5f) {\n"
    "        v_io[4u * i] = 0.0f; v_io[4u * i + 1u] = 0.0f; v_io[4u * i + 2u] = 0.0f;\n"
    "        return;\n"
    "    }\n"
    "    bool is3d = (p.dim == 3u);\n"
    "    float bx = (p.mask & 2u) ? bf_in[4u * i] : 0.0f;\n"
    "    float by = (p.mask & 2u) ? bf_in[4u * i + 1u] : 0.0f;\n"
    "    float bz = (is3d && (p.mask & 2u)) ? bf_in[4u * i + 2u] : 0.0f;\n"
    "    float vx = (v_io[4u * i] + p.half_dt_rho * (f_in[4u * i] + bx)) * p.damp_fac;\n"
    "    float vy = (v_io[4u * i + 1u] + p.half_dt_rho * (f_in[4u * i + 1u] + by)) * p.damp_fac;\n"
    "    float vz = is3d ? ((v_io[4u * i + 2u] + p.half_dt_rho * (f_in[4u * i + 2u] + bz)) * p.damp_fac) : 0.0f;\n"
    "    float ux = u_io[4u * i] + p.dt * vx;\n"
    "    float uy = u_io[4u * i + 1u] + p.dt * vy;\n"
    "    float uz = is3d ? (u_io[4u * i + 2u] + p.dt * vz) : u_io[4u * i + 2u];\n"
    "    if (!isfinite(vx) || !isfinite(vy) || !isfinite(vz) ||\n"
    "        !isfinite(ux) || !isfinite(uy) || !isfinite(uz)) {\n"
    "        st_set(st, ST_NONFIN); return;\n"
    "    }\n"
    "    v_io[4u * i] = vx; v_io[4u * i + 1u] = vy; v_io[4u * i + 2u] = vz;\n"
    "    u_io[4u * i] = ux; u_io[4u * i + 1u] = uy; u_io[4u * i + 2u] = uz;\n"
    "}\n"
    "\n"
    "kernel void k_pd_verlet_half2(device const float *u_io [[buffer(0)]],\n"
    "                              device float *v_io [[buffer(1)]],\n"
    "                              device const float *f_in [[buffer(2)]],\n"
    "                              device const float *bf_in [[buffer(3)]],\n"
    "                              device FrStat *st [[buffer(4)]],\n"
    "                              constant FrPdP &p [[buffer(5)]],\n"
    "                              uint i [[thread_position_in_grid]]) {\n"
    "    if (i >= p.n_particles || st_has_err(st)) return;\n"
    "    if (u_io[4u * i + 3u] > 0.5f) return;\n"
    "    bool is3d = (p.dim == 3u);\n"
    "    float bx = (p.mask & 2u) ? bf_in[4u * i] : 0.0f;\n"
    "    float by = (p.mask & 2u) ? bf_in[4u * i + 1u] : 0.0f;\n"
    "    float bz = (is3d && (p.mask & 2u)) ? bf_in[4u * i + 2u] : 0.0f;\n"
    "    float vx = (v_io[4u * i] + p.half_dt_rho * (f_in[4u * i] + bx)) * p.damp_fac;\n"
    "    float vy = (v_io[4u * i + 1u] + p.half_dt_rho * (f_in[4u * i + 1u] + by)) * p.damp_fac;\n"
    "    float vz = is3d ? ((v_io[4u * i + 2u] + p.half_dt_rho * (f_in[4u * i + 2u] + bz)) * p.damp_fac) : 0.0f;\n"
    "    if (!isfinite(vx) || !isfinite(vy) || !isfinite(vz)) { st_set(st, ST_NONFIN); return; }\n"
    "    v_io[4u * i] = vx; v_io[4u * i + 1u] = vy;\n"
    "    if (is3d) v_io[4u * i + 2u] = vz;\n"
    "}\n"
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Pillar 3: Batched LEFM Domain J-Integral & M-Integral SIFs\n"
    "// -------------------------------------------------------------------\n"
    "kernel void k_ji_val_rings(device const float *rings [[buffer(0)]],\n"
    "                           device FrStat *st [[buffer(1)]],\n"
    "                           constant FrJiP &p [[buffer(2)]],\n"
    "                           uint tid [[thread_position_in_grid]]) {\n"
    "    if (tid >= p.n_rings) return;\n"
    "    float ri = rings[2u * tid], ro = rings[2u * tid + 1u];\n"
    "    if (!isfinite(ri) || !isfinite(ro)) { st_set(st, ST_NONFIN); return; }\n"
    "    if (!valid_pos(ri) || !valid_pos(ro) || ro <= ri || !valid_pos(ro - ri)) {\n"
    "        st_set(st, ST_RANGE);\n"
    "    }\n"
    "}\n"
    "\n"
    "// 1 threadgroup (128 threads = 4 simdgroups) per (front, ring) pair.\n"
    "kernel void k_ji_eval(device const float *pts [[buffer(0)]],\n"
    "                      device const float *grad_u [[buffer(1)]],\n"
    "                      device const float *rings [[buffer(2)]],\n"
    "                      device float *sif_out [[buffer(3)]],\n"
    "                      device FrStat *st [[buffer(4)]],\n"
    "                      constant FrJiP &p [[buffer(5)]],\n"
    "                      uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                      uint tid [[thread_index_in_threadgroup]],\n"
    "                      uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                      uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) & ST_NONFIN) != 0u ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    uint f = p.b_start + tgid.x;\n"
    "    uint r = tgid.y;\n"
    "    if (f >= p.b_end || r >= p.n_rings) return;\n"
    "    float ri = rings[2u * r], ro = rings[2u * r + 1u];\n"
    "    float dr = ro - ri;\n"
    "    uint pts_base = ((p.mask & 1u) != 0u ? 0u : f) * p.n_pts * 4u;\n"
    "    uint gu_base = f * p.n_pts * 8u;\n"
    "\n"
    "    float inv_2mu = 0.5f / p.mu;\n"
    "    float inv_pi = 1.0f / PI_F;\n"
    "    float inv_s2pi = 0.3989422804014327f;\n"
    "\n"
    "    df2 aj = df_make(0.0f), am1 = df_make(0.0f), am2 = df_make(0.0f);\n"
    "    df2 am3 = df_make(0.0f), amt = df_make(0.0f);\n"
    "    uint err = 0u;\n"
    "\n"
    "    for (uint i = tid; i < p.n_pts; i += 128u) {\n"
    "        uint pb = pts_base + 4u * i;\n"
    "        float x = pts[pb], y = pts[pb + 1u], w_a = pts[pb + 2u];\n"
    "        uint gb = gu_base + 8u * i;\n"
    "        float uxx = grad_u[gb], uxy = grad_u[gb + 1u];\n"
    "        float uyx = grad_u[gb + 2u], uyy = grad_u[gb + 3u];\n"
    "        float uzx = grad_u[gb + 4u], uzy = grad_u[gb + 5u];\n"
    "        if (!isfinite(x) || !isfinite(y) || !isfinite(w_a) ||\n"
    "            !isfinite(uxx) || !isfinite(uxy) || !isfinite(uyx) ||\n"
    "            !isfinite(uyy) || !isfinite(uzx) || !isfinite(uzy)) {\n"
    "            err |= ST_NONFIN; continue;\n"
    "        }\n"
    "        if (w_a < 0.0f) { err |= ST_RANGE; continue; }\n"
    "        if (w_a == 0.0f) continue;\n"
    "        float rad = safe_hypot2(x, y);\n"
    "        if (!isfinite(rad)) { err |= ST_NONFIN; continue; }\n"
    "        if (rad <= ri || rad >= ro || !valid_pos(rad)) continue;\n"
    "\n"
    "        float tr = uxx + uyy;\n"
    "        float lam_tr = (p.lam != 0.0f) ? (p.lam * tr) : 0.0f;\n"
    "        float sxx = lam_tr + 2.0f * p.mu * uxx;\n"
    "        float syy = lam_tr + 2.0f * p.mu * uyy;\n"
    "        float gxy = uxy + uyx;\n"
    "        float sxy = p.mu * gxy;\n"
    "        float sxz = p.mu * uzx, syz = p.mu * uzy;\n"
    "        float w_el = 0.5f * (sxx * uxx + syy * uyy + sxy * gxy + sxz * uzx + syz * uzy);\n"
    "\n"
    "        float cos_t = x / rad, sin_t = y / rad;\n"
    "        float th = atan2(y, x);\n"
    "        float ch, sh, c3h, s3h;\n"
    "        sh = sincos(0.5f * th, ch);\n"
    "        s3h = sincos(1.5f * th, c3h);\n"
    "        float fac = inv_s2pi / sqrt(rad);\n"
    "        float f_u1 = fac * inv_2mu;\n"
    "\n"
    "        float s1_xx = fac * ch * (1.0f - sh * s3h);\n"
    "        float s1_yy = fac * ch * (1.0f + sh * s3h);\n"
    "        float s1_xy = fac * ch * sh * c3h;\n"
    "        float ck1 = p.kap - cos_t;\n"
    "        float dur1 = 0.5f * f_u1 * ch * ck1;\n"
    "        float dut1 = f_u1 * (-0.5f * sh * ck1 + ch * sin_t);\n"
    "        float dvr1 = 0.5f * f_u1 * sh * ck1;\n"
    "        float dvt1 = f_u1 * (0.5f * ch * ck1 + sh * sin_t);\n"
    "        float u1_xx = cos_t * dur1 - sin_t * dut1;\n"
    "        float u1_yx = cos_t * dvr1 - sin_t * dvt1;\n"
    "        float w12_1 = s1_xx * uxx + s1_yy * uyy + s1_xy * gxy;\n"
    "\n"
    "        float s2_xx = -fac * sh * (2.0f + ch * c3h);\n"
    "        float s2_yy = fac * sh * ch * c3h;\n"
    "        float s2_xy = fac * ch * (1.0f - sh * s3h);\n"
    "        float ck2a = p.kap + 2.0f + cos_t;\n"
    "        float ck2b = p.kap - 2.0f + cos_t;\n"
    "        float dur2 = 0.5f * f_u1 * sh * ck2a;\n"
    "        float dut2 = f_u1 * (0.5f * ch * ck2a - sh * sin_t);\n"
    "        float dvr2 = -0.5f * f_u1 * ch * ck2b;\n"
    "        float dvt2 = -f_u1 * (-0.5f * sh * ck2b - ch * sin_t);\n"
    "        float u2_xx = cos_t * dur2 - sin_t * dut2;\n"
    "        float u2_yx = cos_t * dvr2 - sin_t * dvt2;\n"
    "        float w12_2 = s2_xx * uxx + s2_yy * uyy + s2_xy * gxy;\n"
    "\n"
    "        float s3_xz = -fac * sh, s3_yz = fac * ch;\n"
    "        float u3_zx = s3_xz / p.mu;\n"
    "        float w12_3 = s3_xz * uzx + s3_yz * uzy;\n"
    "\n"
    "        float ipr = inv_pi / rad, iper = (inv_pi / p.ep) / rad;\n"
    "        float c2 = cos_t * cos_t, s2 = sin_t * sin_t;\n"
    "        float st_xx = -ipr * c2 * cos_t;\n"
    "        float st_yy = -ipr * cos_t * s2;\n"
    "        float st_xy = -ipr * c2 * sin_t;\n"
    "        float ut_xx = -iper * cos_t * (c2 - p.nup * s2);\n"
    "        float ut_yx = iper * sin_t * ((1.0f + p.nup) * s2 - p.nup);\n"
    "        float w12_t = st_xx * uxx + st_yy * uyy + st_xy * gxy;\n"
    "\n"
    "        float jp = (sxx * uxx + sxy * uyx + sxz * uzx - w_el) * cos_t +\n"
    "                   (sxy * uxx + syy * uyx + syz * uzx) * sin_t;\n"
    "        float m1p = (sxx * u1_xx + sxy * u1_yx + s1_xx * uxx + s1_xy * uyx - w12_1) * cos_t +\n"
    "                    (sxy * u1_xx + syy * u1_yx + s1_xy * uxx + s1_yy * uyx) * sin_t;\n"
    "        float m2p = (sxx * u2_xx + sxy * u2_yx + s2_xx * uxx + s2_xy * uyx - w12_2) * cos_t +\n"
    "                    (sxy * u2_xx + syy * u2_yx + s2_xy * uxx + s2_yy * uyx) * sin_t;\n"
    "        float m3p = (sxz * u3_zx + s3_xz * uzx - w12_3) * cos_t +\n"
    "                    (syz * u3_zx + s3_yz * uzx) * sin_t;\n"
    "        float mtp = (sxx * ut_xx + sxy * ut_yx + st_xx * uxx + st_xy * uyx - w12_t) * cos_t +\n"
    "                    (sxy * ut_xx + syy * ut_yx + st_xy * uxx + st_yy * uyx) * sin_t;\n"
    "        if (!isfinite(jp) || !isfinite(m1p) || !isfinite(m2p) || !isfinite(m3p) || !isfinite(mtp)) {\n"
    "            err |= ST_NONFIN; continue;\n"
    "        }\n"
    "        float t = (rad - ri) / dr;\n"
    "        float omt = 1.0f - t;\n"
    "        float qw = ((-30.0f * (t * t) * (omt * omt)) / dr) * w_a;\n"
    "        aj = df_add_f(aj, jp * qw);\n"
    "        am1 = df_add_f(am1, m1p * qw);\n"
    "        am2 = df_add_f(am2, m2p * qw);\n"
    "        am3 = df_add_f(am3, m3p * qw);\n"
    "        amt = df_add_f(amt, mtp * qw);\n"
    "    }\n"
    "\n"
    "    uint sg_err = simd_or(err);\n"
    "    float sj_h = simd_sum(aj.hi), sj_l = simd_sum(aj.lo);\n"
    "    float s1_h = simd_sum(am1.hi), s1_l = simd_sum(am1.lo);\n"
    "    float s2_h = simd_sum(am2.hi), s2_l = simd_sum(am2.lo);\n"
    "    float s3_h = simd_sum(am3.hi), s3_l = simd_sum(am3.lo);\n"
    "    float st_h = simd_sum(amt.hi), st_l = simd_sum(amt.lo);\n"
    "    threadgroup float tg_v[4 * 10];\n"
    "    threadgroup uint tg_e[4];\n"
    "    if (sg_l == 0u) {\n"
    "        tg_e[sg] = sg_err;\n"
    "        uint b = sg * 10u;\n"
    "        tg_v[b + 0u] = sj_h; tg_v[b + 1u] = sj_l;\n"
    "        tg_v[b + 2u] = s1_h; tg_v[b + 3u] = s1_l;\n"
    "        tg_v[b + 4u] = s2_h; tg_v[b + 5u] = s2_l;\n"
    "        tg_v[b + 6u] = s3_h; tg_v[b + 7u] = s3_l;\n"
    "        tg_v[b + 8u] = st_h; tg_v[b + 9u] = st_l;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint ge = tg_e[0] | tg_e[1] | tg_e[2] | tg_e[3];\n"
    "        if (ge != 0u) { st_set(st, ge); return; }\n"
    "        if (st_has_err(st)) return;\n"
    "        df2 tj = df_make(0.0f), t1 = df_make(0.0f), t2 = df_make(0.0f);\n"
    "        df2 t3 = df_make(0.0f), tt = df_make(0.0f);\n"
    "        for (uint k = 0u; k < 4u; k++) {\n"
    "            uint b = k * 10u;\n"
    "            tj = df_add(tj, df2{tg_v[b + 0u], tg_v[b + 1u]});\n"
    "            t1 = df_add(t1, df2{tg_v[b + 2u], tg_v[b + 3u]});\n"
    "            t2 = df_add(t2, df2{tg_v[b + 4u], tg_v[b + 5u]});\n"
    "            t3 = df_add(t3, df2{tg_v[b + 6u], tg_v[b + 7u]});\n"
    "            tt = df_add(tt, df2{tg_v[b + 8u], tg_v[b + 9u]});\n"
    "        }\n"
    "        float jv = tj.hi;\n"
    "        float ki = 0.5f * p.ep * t1.hi;\n"
    "        float kii = 0.5f * p.ep * t2.hi;\n"
    "        float kiii = p.mu * t3.hi;\n"
    "        float gir = (ki * ki + kii * kii) / p.ep + (kiii * kiii) / (2.0f * p.mu);\n"
    "        float psi = (ki == 0.0f && kii == 0.0f) ? 0.0f : atan2(kii, ki);\n"
    "        float tstr = p.ep * tt.hi;\n"
    "        if (!isfinite(jv) || !isfinite(ki) || !isfinite(kii) || !isfinite(kiii) ||\n"
    "            !isfinite(gir) || !isfinite(psi) || !isfinite(tstr)) {\n"
    "            st_set(st, ST_NONFIN); return;\n"
    "        }\n"
    "        uint ob = (f * p.n_rings + r) * 8u;\n"
    "        sif_out[ob + 0u] = jv; sif_out[ob + 1u] = ki; sif_out[ob + 2u] = kii;\n"
    "        sif_out[ob + 3u] = kiii; sif_out[ob + 4u] = gir; sif_out[ob + 5u] = psi;\n"
    "        sif_out[ob + 6u] = tstr; sif_out[ob + 7u] = 0.0f;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Precompute shared Williams auxiliary fields & ring weights once per point.\n"
    "// Layout per point (32 floats = 128B):\n"
    "// [0]=cos_t, [1]=sin_t, [2..6]=s1_xx,s1_yy,s1_xy,u1_xx,u1_yx,\n"
    "// [7..11]=s2_xx,s2_yy,s2_xy,u2_xx,u2_yx, [12..14]=s3_xz,s3_yz,u3_zx,\n"
    "// [15..19]=st_xx,st_yy,st_xy,ut_xx,ut_yx, [20]=active_flag,\n"
    "// [21..23]=qw0,qw1,qw2.\n"
    "kernel void k_ji_aux(device const float *pts [[buffer(0)]],\n"
    "                     device const float *rings [[buffer(1)]],\n"
    "                     device float *aux [[buffer(2)]],\n"
    "                     device FrStat *st [[buffer(3)]],\n"
    "                     constant FrJiP &p [[buffer(4)]],\n"
    "                     uint i [[thread_position_in_grid]]) {\n"
    "    if (i >= p.n_pts) return;\n"
    "    uint ob = i * 24u;\n"
    "    aux[ob + 20u] = 0.0f;\n"
    "    uint rg_bad = 0u;\n"
    "    for (uint r = 0u; r < p.n_rings; r++) {\n"
    "        float ri = rings[2u * r], ro = rings[2u * r + 1u];\n"
    "        if (!isfinite(ri) || !isfinite(ro)) {\n"
    "            if (i == 0u) st_set(st, ST_NONFIN);\n"
    "            rg_bad |= ST_NONFIN;\n"
    "        } else if (!valid_pos(ri) || !valid_pos(ro) || ro <= ri ||\n"
    "                   !valid_pos(ro - ri)) {\n"
    "            if (i == 0u) st_set(st, ST_RANGE);\n"
    "            rg_bad |= ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    float x = pts[4u * i], y = pts[4u * i + 1u], w_a = pts[4u * i + 2u];\n"
    "    if (!isfinite(x) || !isfinite(y) || !isfinite(w_a)) { st_set(st, ST_NONFIN); return; }\n"
    "    if (w_a < 0.0f) { st_set(st, ST_RANGE); return; }\n"
    "    if (rg_bad != 0u || st_has_err(st)) return;\n"
    "    float rad = safe_hypot2(x, y);\n"
    "    if (!isfinite(rad)) { st_set(st, ST_NONFIN); return; }\n"
    "    float qw0 = 0.0f, qw1 = 0.0f, qw2 = 0.0f;\n"
    "    if (w_a > 0.0f && valid_pos(rad)) {\n"
    "        if (p.n_rings >= 1u) {\n"
    "            float ri = rings[0], ro = rings[1];\n"
    "            if (rad > ri && rad < ro) {\n"
    "                float dr = ro - ri, t = (rad - ri) / dr, omt = 1.0f - t;\n"
    "                qw0 = ((-30.0f * (t * t) * (omt * omt)) / dr) * w_a;\n"
    "            }\n"
    "        }\n"
    "        if (p.n_rings >= 2u) {\n"
    "            float ri = rings[2], ro = rings[3];\n"
    "            if (rad > ri && rad < ro) {\n"
    "                float dr = ro - ri, t = (rad - ri) / dr, omt = 1.0f - t;\n"
    "                qw1 = ((-30.0f * (t * t) * (omt * omt)) / dr) * w_a;\n"
    "            }\n"
    "        }\n"
    "        if (p.n_rings >= 3u) {\n"
    "            float ri = rings[4], ro = rings[5];\n"
    "            if (rad > ri && rad < ro) {\n"
    "                float dr = ro - ri, t = (rad - ri) / dr, omt = 1.0f - t;\n"
    "                qw2 = ((-30.0f * (t * t) * (omt * omt)) / dr) * w_a;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (qw0 == 0.0f && qw1 == 0.0f && qw2 == 0.0f) {\n"
    "        aux[ob + 20u] = 0.0f;\n"
    "        return;\n"
    "    }\n"
    "    float cos_t = x / rad, sin_t = y / rad;\n"
    "    float th = atan2(y, x);\n"
    "    float ch, sh, c3h, s3h;\n"
    "    sh = sincos(0.5f * th, ch);\n"
    "    s3h = sincos(1.5f * th, c3h);\n"
    "    float fac = 0.3989422804014327f / sqrt(rad);\n"
    "    float f_u1 = fac * (0.5f / p.mu);\n"
    "    float s1_xx = fac * ch * (1.0f - sh * s3h);\n"
    "    float s1_yy = fac * ch * (1.0f + sh * s3h);\n"
    "    float s1_xy = fac * ch * sh * c3h;\n"
    "    float ck1 = p.kap - cos_t;\n"
    "    float dur1 = 0.5f * f_u1 * ch * ck1, dut1 = f_u1 * (-0.5f * sh * ck1 + ch * sin_t);\n"
    "    float dvr1 = 0.5f * f_u1 * sh * ck1, dvt1 = f_u1 * (0.5f * ch * ck1 + sh * sin_t);\n"
    "    float u1_xx = cos_t * dur1 - sin_t * dut1, u1_yx = cos_t * dvr1 - sin_t * dvt1;\n"
    "    float s2_xx = -fac * sh * (2.0f + ch * c3h), s2_yy = fac * sh * ch * c3h, s2_xy = s1_xx;\n"
    "    float ck2a = p.kap + 2.0f + cos_t, ck2b = p.kap - 2.0f + cos_t;\n"
    "    float dur2 = 0.5f * f_u1 * sh * ck2a, dut2 = f_u1 * (0.5f * ch * ck2a - sh * sin_t);\n"
    "    float dvr2 = -0.5f * f_u1 * ch * ck2b, dvt2 = -f_u1 * (-0.5f * sh * ck2b - ch * sin_t);\n"
    "    float u2_xx = cos_t * dur2 - sin_t * dut2, u2_yx = cos_t * dvr2 - sin_t * dvt2;\n"
    "    float s3_xz = -fac * sh, s3_yz = fac * ch, u3_zx = s3_xz / p.mu;\n"
    "    float ipr = (1.0f / PI_F) / rad, iper = ((1.0f / PI_F) / p.ep) / rad;\n"
    "    float c2 = cos_t * cos_t, s2 = sin_t * sin_t;\n"
    "    float st_xx = -ipr * c2 * cos_t, st_yy = -ipr * cos_t * s2, st_xy = -ipr * c2 * sin_t;\n"
    "    float ut_xx = -iper * cos_t * (c2 - p.nup * s2);\n"
    "    float ut_yx = iper * sin_t * ((1.0f + p.nup) * s2 - p.nup);\n"
    "    aux[ob + 0u] = cos_t; aux[ob + 1u] = sin_t;\n"
    "    aux[ob + 2u] = s1_xx; aux[ob + 3u] = s1_yy; aux[ob + 4u] = s1_xy;\n"
    "    aux[ob + 5u] = u1_xx; aux[ob + 6u] = u1_yx;\n"
    "    aux[ob + 7u] = s2_xx; aux[ob + 8u] = s2_yy; aux[ob + 9u] = s2_xy;\n"
    "    aux[ob + 10u] = u2_xx; aux[ob + 11u] = u2_yx;\n"
    "    aux[ob + 12u] = s3_xz; aux[ob + 13u] = s3_yz; aux[ob + 14u] = u3_zx;\n"
    "    aux[ob + 15u] = st_xx; aux[ob + 16u] = st_yy; aux[ob + 17u] = st_xy;\n"
    "    aux[ob + 18u] = ut_xx; aux[ob + 19u] = ut_yx;\n"
    "    aux[ob + 20u] = 1.0f;\n"
    "    aux[ob + 21u] = qw0; aux[ob + 22u] = qw1; aux[ob + 23u] = qw2;\n"
    "}\n"
    "\n"
    "// 1 threadgroup (128 threads) per front for SHARED_PTS & n_rings <= 3.\n"
    "// Reads grad_u ONCE across all rings with zero transcendental ops.\n"
    "kernel void k_ji_eval_sh(device const float *aux [[buffer(0)]],\n"
    "                         device const float *grad_u [[buffer(1)]],\n"
    "                         device float *sif_out [[buffer(2)]],\n"
    "                         device FrStat *st [[buffer(3)]],\n"
    "                         constant FrJiP &p [[buffer(4)]],\n"
    "                         uint tgid [[threadgroup_position_in_grid]],\n"
    "                         uint tid [[thread_index_in_threadgroup]],\n"
    "                         uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                         uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (atomic_load_explicit(&st->status_flags, memory_order_relaxed) & ST_NONFIN) != 0u ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint f = p.b_start + tgid;\n"
    "    if (f >= p.b_end) return;\n"
    "    uint gu_base = f * p.n_pts * 8u;\n"
    "    float j0 = 0.0f, m10 = 0.0f, m20 = 0.0f, m30 = 0.0f, mt0 = 0.0f;\n"
    "    float j1 = 0.0f, m11 = 0.0f, m21 = 0.0f, m31 = 0.0f, mt1 = 0.0f;\n"
    "    float j2 = 0.0f, m12 = 0.0f, m22 = 0.0f, m32 = 0.0f, mt2 = 0.0f;\n"
    "    uint err = 0u;\n"
    "    for (uint i = tid; i < p.n_pts; i += 128u) {\n"
    "        uint gb = gu_base + 8u * i;\n"
    "        float uxx = grad_u[gb], uxy = grad_u[gb + 1u];\n"
    "        float uyx = grad_u[gb + 2u], uyy = grad_u[gb + 3u];\n"
    "        float uzx = grad_u[gb + 4u], uzy = grad_u[gb + 5u];\n"
    "        if (!isfinite(uxx) || !isfinite(uxy) || !isfinite(uyx) ||\n"
    "            !isfinite(uyy) || !isfinite(uzx) || !isfinite(uzy)) {\n"
    "            err |= ST_NONFIN; continue;\n"
    "        }\n"
    "        uint ab = i * 24u;\n"
    "        if (aux[ab + 20u] == 0.0f) continue;\n"
    "        float tr = uxx + uyy;\n"
    "        float lam_tr = (p.lam != 0.0f) ? (p.lam * tr) : 0.0f;\n"
    "        float sxx = lam_tr + 2.0f * p.mu * uxx;\n"
    "        float syy = lam_tr + 2.0f * p.mu * uyy;\n"
    "        float gxy = uxy + uyx, sxy = p.mu * gxy;\n"
    "        float sxz = p.mu * uzx, syz = p.mu * uzy;\n"
    "        float w_el = 0.5f * (sxx * uxx + syy * uyy + sxy * gxy + sxz * uzx + syz * uzy);\n"
    "        float ct = aux[ab + 0u], st_s = aux[ab + 1u];\n"
    "        float s1_xx = aux[ab + 2u], s1_yy = aux[ab + 3u], s1_xy = aux[ab + 4u];\n"
    "        float u1_xx = aux[ab + 5u], u1_yx = aux[ab + 6u];\n"
    "        float s2_xx = aux[ab + 7u], s2_yy = aux[ab + 8u], s2_xy = aux[ab + 9u];\n"
    "        float u2_xx = aux[ab + 10u], u2_yx = aux[ab + 11u];\n"
    "        float s3_xz = aux[ab + 12u], s3_yz = aux[ab + 13u], u3_zx = aux[ab + 14u];\n"
    "        float st_xx = aux[ab + 15u], st_yy = aux[ab + 16u], st_xy = aux[ab + 17u];\n"
    "        float ut_xx = aux[ab + 18u], ut_yx = aux[ab + 19u];\n"
    "        float w12_1 = s1_xx * uxx + s1_yy * uyy + s1_xy * gxy;\n"
    "        float w12_2 = s2_xx * uxx + s2_yy * uyy + s2_xy * gxy;\n"
    "        float w12_3 = s3_xz * uzx + s3_yz * uzy;\n"
    "        float w12_t = st_xx * uxx + st_yy * uyy + st_xy * gxy;\n"
    "        float jp = (sxx * uxx + sxy * uyx + sxz * uzx - w_el) * ct +\n"
    "                   (sxy * uxx + syy * uyx + syz * uzx) * st_s;\n"
    "        float m1p = (sxx * u1_xx + sxy * u1_yx + s1_xx * uxx + s1_xy * uyx - w12_1) * ct +\n"
    "                    (sxy * u1_xx + syy * u1_yx + s1_xy * uxx + s1_yy * uyx) * st_s;\n"
    "        float m2p = (sxx * u2_xx + sxy * u2_yx + s2_xx * uxx + s2_xy * uyx - w12_2) * ct +\n"
    "                    (sxy * u2_xx + syy * u2_yx + s2_xy * uxx + s2_yy * uyx) * st_s;\n"
    "        float m3p = (sxz * u3_zx + s3_xz * uzx - w12_3) * ct +\n"
    "                    (syz * u3_zx + s3_yz * uzx) * st_s;\n"
    "        float mtp = (sxx * ut_xx + sxy * ut_yx + st_xx * uxx + st_xy * uyx - w12_t) * ct +\n"
    "                    (sxy * ut_xx + syy * ut_yx + st_xy * uxx + st_yy * uyx) * st_s;\n"
    "        if (!isfinite(jp) || !isfinite(m1p) || !isfinite(m2p) || !isfinite(m3p) || !isfinite(mtp)) {\n"
    "            err |= ST_NONFIN; continue;\n"
    "        }\n"
    "        float q0 = aux[ab + 21u], q1 = aux[ab + 22u], q2 = aux[ab + 23u];\n"
    "        if (q0 != 0.0f) { j0 += jp * q0; m10 += m1p * q0; m20 += m2p * q0; m30 += m3p * q0; mt0 += mtp * q0; }\n"
    "        if (q1 != 0.0f) { j1 += jp * q1; m11 += m1p * q1; m21 += m2p * q1; m31 += m3p * q1; mt1 += mtp * q1; }\n"
    "        if (q2 != 0.0f) { j2 += jp * q2; m12 += m1p * q2; m22 += m2p * q2; m32 += m3p * q2; mt2 += mtp * q2; }\n"
    "    }\n"
    "    uint sg_err = simd_or(err);\n"
    "    threadgroup uint tg_e[4];\n"
    "    threadgroup float tg_v[4 * 15];\n"
    "    float r0_0 = simd_sum(j0), r0_1 = simd_sum(m10), r0_2 = simd_sum(m20), r0_3 = simd_sum(m30), r0_4 = simd_sum(mt0);\n"
    "    float r1_0 = simd_sum(j1), r1_1 = simd_sum(m11), r1_2 = simd_sum(m21), r1_3 = simd_sum(m31), r1_4 = simd_sum(mt1);\n"
    "    float r2_0 = simd_sum(j2), r2_1 = simd_sum(m12), r2_2 = simd_sum(m22), r2_3 = simd_sum(m32), r2_4 = simd_sum(mt2);\n"
    "    if (sg_l == 0u) {\n"
    "        tg_e[sg] = sg_err;\n"
    "        uint b = sg * 15u;\n"
    "        tg_v[b+0u] = r0_0; tg_v[b+1u] = r0_1; tg_v[b+2u] = r0_2; tg_v[b+3u] = r0_3; tg_v[b+4u] = r0_4;\n"
    "        tg_v[b+5u] = r1_0; tg_v[b+6u] = r1_1; tg_v[b+7u] = r1_2; tg_v[b+8u] = r1_3; tg_v[b+9u] = r1_4;\n"
    "        tg_v[b+10u] = r2_0; tg_v[b+11u] = r2_1; tg_v[b+12u] = r2_2; tg_v[b+13u] = r2_3; tg_v[b+14u] = r2_4;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid < p.n_rings) {\n"
    "        uint ge = tg_e[0] | tg_e[1] | tg_e[2] | tg_e[3];\n"
    "        if (ge != 0u) { if (tid == 0u) st_set(st, ge); return; }\n"
    "        if (st_has_err(st)) return;\n"
    "        uint roff = tid * 5u;\n"
    "        float tj = tg_v[roff+0u] + tg_v[15u+roff+0u] + tg_v[30u+roff+0u] + tg_v[45u+roff+0u];\n"
    "        float t1 = tg_v[roff+1u] + tg_v[15u+roff+1u] + tg_v[30u+roff+1u] + tg_v[45u+roff+1u];\n"
    "        float t2 = tg_v[roff+2u] + tg_v[15u+roff+2u] + tg_v[30u+roff+2u] + tg_v[45u+roff+2u];\n"
    "        float t3 = tg_v[roff+3u] + tg_v[15u+roff+3u] + tg_v[30u+roff+3u] + tg_v[45u+roff+3u];\n"
    "        float tt = tg_v[roff+4u] + tg_v[15u+roff+4u] + tg_v[30u+roff+4u] + tg_v[45u+roff+4u];\n"
    "        float ki = 0.5f * p.ep * t1, kii = 0.5f * p.ep * t2, kiii = p.mu * t3;\n"
    "        float gir = (ki * ki + kii * kii) / p.ep + (kiii * kiii) / (2.0f * p.mu);\n"
    "        float psi = (ki == 0.0f && kii == 0.0f) ? 0.0f : atan2(kii, ki);\n"
    "        float tstr = p.ep * tt;\n"
    "        if (!isfinite(tj) || !isfinite(ki) || !isfinite(kii) || !isfinite(kiii) ||\n"
    "            !isfinite(gir) || !isfinite(psi) || !isfinite(tstr)) { st_set(st, ST_NONFIN); return; }\n"
    "        uint ob = (f * p.n_rings + tid) * 8u;\n"
    "        sif_out[ob + 0u] = tj; sif_out[ob + 1u] = ki; sif_out[ob + 2u] = kii;\n"
    "        sif_out[ob + 3u] = kiii; sif_out[ob + 4u] = gir; sif_out[ob + 5u] = psi;\n"
    "        sif_out[ob + 6u] = tstr; sif_out[ob + 7u] = 0.0f;\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// MSL Part 3: Pillar 4 (Fatigue RUL) & Pillar 5 (Cohesive-Zone CZM)
// ---------------------------------------------------------------------------

static const char *const k_fr_msl_part3 =
    "struct FrFatP {\n"
    "    uint b_start, b_end, n_blocks, substeps;\n"
    "    uint law, geom, mask, pad0;\n"
    "};\n"
    "\n"
    "struct FrCzmP {\n"
    "    uint b_start, b_end, is_bilin, mask;\n"
    "};\n"
    "\n"
    "kernel void k_fat_val(device const float *comp [[buffer(0)]],\n"
    "                      device const float *extra [[buffer(1)]],\n"
    "                      device const float *blocks [[buffer(2)]],\n"
    "                      device FrStat *st [[buffer(3)]],\n"
    "                      constant FrFatP &p [[buffer(4)]],\n"
    "                      uint gid [[thread_position_in_grid]]) {\n"
    "    uint span = p.b_end - p.b_start;\n"
    "    uint err = 0u;\n"
    "    if (gid < span) {\n"
    "        uint i = p.b_start + gid;\n"
    "        uint cb = i * 8u;\n"
    "        float a0 = comp[cb], ac = comp[cb + 1u], C = comp[cb + 2u], m = comp[cb + 3u];\n"
    "        float Kic = comp[cb + 4u], dKth = comp[cb + 5u], Y0 = comp[cb + 6u], W = comp[cb + 7u];\n"
    "        if (!isfinite(a0) || !isfinite(ac) || !isfinite(C) || !isfinite(m) ||\n"
    "            !isfinite(Kic) || !isfinite(dKth) || !isfinite(Y0) || !isfinite(W)) {\n"
    "            err |= ST_NONFIN;\n"
    "        } else {\n"
    "            if (!valid_pos(a0) || !valid_pos(ac) || ac <= a0 || !valid_pos(C) ||\n"
    "                m <= 0.0f || m > 20.0f || !valid_pos(Kic) || dKth < 0.0f ||\n"
    "                !valid_pos(Y0) || (p.geom != 0u && (!valid_pos(W) || W <= ac))) err |= ST_RANGE;\n"
    "        }\n"
    "        if ((p.mask & 8u) != 0u) {\n"
    "            uint eb = i * 4u;\n"
    "            float pn = extra[eb], qn = extra[eb + 1u], gf = extra[eb + 2u], wg = extra[eb + 3u];\n"
    "            if (!isfinite(pn) || !isfinite(qn) || !isfinite(gf) || !isfinite(wg)) {\n"
    "                err |= ST_NONFIN;\n"
    "            } else if (pn < 0.0f || qn < 0.0f || gf < 0.0f || gf > 1.0f || wg < 0.0f) {\n"
    "                err |= ST_RANGE;\n"
    "            }\n"
    "        }\n"
    "        if ((p.mask & 1u) == 0u) {\n"
    "            uint bb = i * p.n_blocks * 4u;\n"
    "            for (uint b = 0u; b < p.n_blocks; b++) {\n"
    "                float ds = blocks[bb + 4u * b], R = blocks[bb + 4u * b + 1u];\n"
    "                float dN = blocks[bb + 4u * b + 2u], sy = blocks[bb + 4u * b + 3u];\n"
    "                if (!isfinite(ds) || !isfinite(R) || !isfinite(dN) || !isfinite(sy)) err |= ST_NONFIN;\n"
    "                else if (ds < 0.0f || R < 0.0f || R >= 0.99f || dN < 0.0f ||\n"
    "                         ((p.mask & 2u) != 0u && !valid_pos(sy))) err |= ST_RANGE;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if ((p.mask & 1u) != 0u && gid < p.n_blocks) {\n"
    "        float ds = blocks[4u * gid], R = blocks[4u * gid + 1u];\n"
    "        float dN = blocks[4u * gid + 2u], sy = blocks[4u * gid + 3u];\n"
    "        if (!isfinite(ds) || !isfinite(R) || !isfinite(dN) || !isfinite(sy)) err |= ST_NONFIN;\n"
    "        else if (ds < 0.0f || R < 0.0f || R >= 0.99f || dN < 0.0f ||\n"
    "                 ((p.mask & 2u) != 0u && !valid_pos(sy))) err |= ST_RANGE;\n"
    "    }\n"
    "    if (err != 0u) st_set(st, err);\n"
    "}\n"
    "\n"
    "inline float fat_y(float a, float y0, float w, uint geom) {\n"
    "    if (geom == 0u || w <= 0.0f) return y0;\n"
    "    float xi = clamp(a / w, 0.0f, 0.95f);\n"
    "    if (geom == 1u) {\n"
    "        float c = cos(0.5f * PI_F * xi);\n"
    "        if (c < 1e-6f) c = 1e-6f;\n"
    "        return y0 / sqrt(c);\n"
    "    }\n"
    "    float xi2 = xi * xi;\n"
    "    return y0 * (1.12f - 0.231f * xi + 10.55f * xi2 - 21.72f * xi2 * xi + 30.39f * xi2 * xi2);\n"
    "}\n"
    "\n"
    "inline float fat_rate(float a, float dsig, float R, float sy,\n"
    "                      float C, float m, float Kic, float dKth, float y0, float w,\n"
    "                      float pn, float qn, float gf, float wg, float a_ol,\n"
    "                      uint law, uint geom, bool use_wh, float pz_al,\n"
    "                      thread float &km_out, thread bool &rup_out) {\n"
    "    float y = fat_y(a, y0, w, geom);\n"
    "    float dK = dsig * y * sqrt(PI_F * a);\n"
    "    float omr = 1.0f - R;\n"
    "    float km = dK / omr;\n"
    "    km_out = km;\n"
    "    if (km >= Kic) { rup_out = true; return 0.0f; }\n"
    "    rup_out = false;\n"
    "    if (dK <= dKth || dsig <= 0.0f) return 0.0f;\n"
    "    float rate = 0.0f;\n"
    "    if (law == 0u) {\n"
    "        rate = exp(log(C) + m * log(dK));\n"
    "    } else if (law == 1u) {\n"
    "        rate = exp(log(C) + m * (log(dK) - (1.0f - gf) * log(omr)));\n"
    "    } else {\n"
    "        float f_op = clamp(gf + (1.0f - gf) * 0.6f * R, R, 0.95f);\n"
    "        float dKeff = ((1.0f - f_op) / omr) * dK;\n"
    "        float thr = 1.0f - dKth / dK;\n"
    "        float rup = 1.0f - km / Kic;\n"
    "        if (thr <= 0.0f || rup <= 0.0f) return 0.0f;\n"
    "        float lr = log(C) + m * log(dKeff) + (pn > 0.0f ? pn * log(thr) : 0.0f) -\n"
    "                   (qn > 0.0f ? qn * log(rup) : 0.0f);\n"
    "        rate = exp(lr);\n"
    "    }\n"
    "    if (use_wh && sy > 0.0f && a_ol > a) {\n"
    "        float km_sy = km / sy;\n"
    "        float rp = (km_sy * km_sy) / (pz_al * PI_F);\n"
    "        float rem = a_ol - a;\n"
    "        if (rp < rem) {\n"
    "            float cp = pow(rp / rem, wg);\n"
    "            if (cp > 1.0f) cp = 1.0f;\n"
    "            rate *= cp;\n"
    "        }\n"
    "    }\n"
    "    return rate;\n"
    "}\n"
    "\n"
    "kernel void k_fat_eval(device const float *comp [[buffer(0)]],\n"
    "                       device const float *extra [[buffer(1)]],\n"
    "                       device const float *blocks [[buffer(2)]],\n"
    "                       device float *rul_out [[buffer(3)]],\n"
    "                       device FrStat *st [[buffer(4)]],\n"
    "                       constant FrFatP &p [[buffer(5)]],\n"
    "                       threadgroup float4 *tg_blk [[threadgroup(0)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint tid [[thread_index_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    bool use_tg = ((p.mask & 16u) != 0u);\n"
    "    if (use_tg) {\n"
    "        for (uint b = tid; b < p.n_blocks; b += 256u) {\n"
    "            tg_blk[b] = float4(blocks[4u * b], blocks[4u * b + 1u],\n"
    "                               blocks[4u * b + 2u], blocks[4u * b + 3u]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    uint i = p.b_start + gid;\n"
    "    if (i >= p.b_end) return;\n"
    "\n"
    "    uint cb = i * 8u;\n"
    "    float a0 = comp[cb], ac = comp[cb + 1u], C = comp[cb + 2u], m = comp[cb + 3u];\n"
    "    float Kic = comp[cb + 4u], dKth = comp[cb + 5u], Y0 = comp[cb + 6u], W = comp[cb + 7u];\n"
    "    float pn = 0.5f, qn = 0.5f, gf = 0.5f, wg = 1.5f;\n"
    "    if ((p.mask & 8u) != 0u) {\n"
    "        uint eb = i * 4u;\n"
    "        pn = extra[eb]; qn = extra[eb + 1u]; gf = extra[eb + 2u]; wg = extra[eb + 3u];\n"
    "    }\n"
    "    bool sh = ((p.mask & 1u) != 0u);\n"
    "    bool use_wh = ((p.mask & 2u) != 0u);\n"
    "    float pz_al = ((p.mask & 4u) != 0u) ? 3.0f : 1.0f;\n"
    "    uint blk_base = sh ? 0u : (i * p.n_blocks * 4u);\n"
    "\n"
    "    df2 a_df = df_make(a0), N_df = df_make(0.0f);\n"
    "    float a_ol = 0.0f, km_last = 0.0f;\n"
    "    bool failed = false, grew = false;\n"
    "\n"
    "    for (uint b = 0u; b < p.n_blocks && !failed; b++) {\n"
    "        float4 bv = use_tg ? tg_blk[b]\n"
    "                           : float4(blocks[blk_base + 4u * b], blocks[blk_base + 4u * b + 1u],\n"
    "                                    blocks[blk_base + 4u * b + 2u], blocks[blk_base + 4u * b + 3u]);\n"
    "        float ds = bv.x, R = bv.y, dN_rem = bv.z, sy = bv.w;\n"
    "        if (dN_rem == 0.0f) continue;\n"
    "        float a = a_df.hi;\n"
    "        float km0 = 0.0f; bool rup0 = false;\n"
    "        float r0 = fat_rate(a, ds, R, sy, C, m, Kic, dKth, Y0, W, pn, qn, gf, wg,\n"
    "                            a_ol, p.law, p.geom, use_wh, pz_al, km0, rup0);\n"
    "        if (!isfinite(r0) || !isfinite(km0)) { st_set(st, ST_NONFIN); return; }\n"
    "        km_last = km0;\n"
    "        if (rup0 || a >= ac) { failed = true; break; }\n"
    "        if (use_wh && sy > 0.0f) {\n"
    "            float k0s = km0 / sy;\n"
    "            float rp0 = (k0s * k0s) / (pz_al * PI_F);\n"
    "            if (a + rp0 > a_ol) a_ol = a + rp0;\n"
    "        }\n"
    "        if (r0 <= 0.0f) continue;\n"
    "        float h_base = dN_rem / float(p.substeps);\n"
    "        for (uint g = 0u; g < 2048u && dN_rem > 1e-12f && !failed; g++) {\n"
    "            a = a_df.hi;\n"
    "            float h = h_base < dN_rem ? h_base : dN_rem;\n"
    "            float km = 0.0f; bool rup = false;\n"
    "            float k1 = fat_rate(a, ds, R, sy, C, m, Kic, dKth, Y0, W, pn, qn, gf, wg,\n"
    "                                a_ol, p.law, p.geom, use_wh, pz_al, km, rup);\n"
    "            if (!isfinite(k1) || !isfinite(km)) { st_set(st, ST_NONFIN); return; }\n"
    "            km_last = km;\n"
    "            if (rup || a >= ac) { failed = true; break; }\n"
    "            if (k1 <= 0.0f) break;\n"
    "            float max_da = 0.04f * a;\n"
    "            float rem_ac = ac - a;\n"
    "            if (0.4f * rem_ac < max_da && rem_ac > 1e-7f * ac) max_da = 0.4f * rem_ac;\n"
    "            if (k1 * h > max_da) h = max_da / k1;\n"
    "            if (h > dN_rem) h = dN_rem;\n"
    "\n"
    "            float dk_tmp = 0.0f; bool r2 = false, r3 = false, r4 = false, re = false;\n"
    "            float a2 = a + 0.5f * h * k1;\n"
    "            float k2 = (a2 < ac) ? fat_rate(a2, ds, R, sy, C, m, Kic, dKth, Y0, W, pn, qn, gf, wg, a_ol, p.law, p.geom, use_wh, pz_al, dk_tmp, r2) : 0.0f;\n"
    "            float a3 = a + 0.5f * h * k2;\n"
    "            float k3 = (!r2 && a2 < ac && a3 < ac) ? fat_rate(a3, ds, R, sy, C, m, Kic, dKth, Y0, W, pn, qn, gf, wg, a_ol, p.law, p.geom, use_wh, pz_al, dk_tmp, r3) : 0.0f;\n"
    "            float a4 = a + h * k3;\n"
    "            float k4 = (!r2 && !r3 && a2 < ac && a3 < ac && a4 < ac) ? fat_rate(a4, ds, R, sy, C, m, Kic, dKth, Y0, W, pn, qn, gf, wg, a_ol, p.law, p.geom, use_wh, pz_al, dk_tmp, r4) : 0.0f;\n"
    "            float da = (h / 6.0f) * (k1 + 2.0f * k2 + 2.0f * k3 + k4);\n"
    "            float a_nx = a + da;\n"
    "            if (!isfinite(k2) || !isfinite(k3) || !isfinite(k4) || !isfinite(da) || !isfinite(a_nx)) {\n"
    "                st_set(st, ST_NONFIN); return;\n"
    "            }\n"
    "            float km_e = 0.0f;\n"
    "            if (!r2 && !r3 && !r4 && a_nx < ac) {\n"
    "                (void)fat_rate(a_nx, ds, R, sy, C, m, Kic, dKth, Y0, W, pn, qn, gf, wg, a_ol, p.law, p.geom, use_wh, pz_al, km_e, re);\n"
    "            }\n"
    "            if (r2 || r3 || r4 || re || a_nx >= ac) {\n"
    "                float lo = 0.0f, hi = h;\n"
    "                for (uint bi = 0u; bi < 22u; bi++) {\n"
    "                    float mid = 0.5f * (lo + hi);\n"
    "                    bool br2 = false, br3 = false, br4 = false, bre = false;\n"
    "                    float ba2 = a + 0.5f * mid * k1;\n"
    "                    float bk2 = (ba2 < ac) ? fat_rate(ba2, ds, R, sy, C, m, Kic, dKth, Y0, W, pn, qn, gf, wg, a_ol, p.law, p.geom, use_wh, pz_al, dk_tmp, br2) : 0.0f;\n"
    "                    float ba3 = a + 0.5f * mid * bk2;\n"
    "                    float bk3 = (!br2 && ba2 < ac && ba3 < ac) ? fat_rate(ba3, ds, R, sy, C, m, Kic, dKth, Y0, W, pn, qn, gf, wg, a_ol, p.law, p.geom, use_wh, pz_al, dk_tmp, br3) : 0.0f;\n"
    "                    float ba4 = a + mid * bk3;\n"
    "                    float bk4 = (!br2 && !br3 && ba2 < ac && ba3 < ac && ba4 < ac) ? fat_rate(ba4, ds, R, sy, C, m, Kic, dKth, Y0, W, pn, qn, gf, wg, a_ol, p.law, p.geom, use_wh, pz_al, dk_tmp, br4) : 0.0f;\n"
    "                    float bn = a + (mid / 6.0f) * (k1 + 2.0f * bk2 + 2.0f * bk3 + bk4);\n"
    "                    if (!br2 && !br3 && !br4 && bn < ac) {\n"
    "                        (void)fat_rate(bn, ds, R, sy, C, m, Kic, dKth, Y0, W, pn, qn, gf, wg, a_ol, p.law, p.geom, use_wh, pz_al, km_e, bre);\n"
    "                    }\n"
    "                    if (br2 || br3 || br4 || bre || bn >= ac) hi = mid; else lo = mid;\n"
    "                }\n"
    "                float hm = 0.5f * (lo + hi);\n"
    "                N_df = df_add_f(N_df, hm);\n"
    "                float ar = a + hm * k1;\n"
    "                a_df = df_make(ar < ac ? ar : ac);\n"
    "                float yf = fat_y(a_df.hi, Y0, W, p.geom);\n"
    "                km_last = (ds * yf * sqrt(PI_F * a_df.hi)) / (1.0f - R);\n"
    "                if (km_last > Kic) km_last = Kic;\n"
    "                grew = true; failed = true; break;\n"
    "            }\n"
    "            a_df = df_add_f(a_df, da);\n"
    "            N_df = df_add_f(N_df, h);\n"
    "            dN_rem -= h;\n"
    "            grew = true; km_last = km_e;\n"
    "            if (use_wh && sy > 0.0f) {\n"
    "                float kes = km_e / sy;\n"
    "                float rp = (kes * kes) / (pz_al * PI_F);\n"
    "                if (a_df.hi + rp > a_ol) a_ol = a_df.hi + rp;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (failed) atomic_fetch_add_explicit(&st->aux_count, 1u, memory_order_relaxed);\n"
    "    float af = a_df.hi, nf = N_df.hi, kf = km_last;\n"
    "    if (!isfinite(af) || !isfinite(nf) || !isfinite(kf)) { st_set(st, ST_NONFIN); return; }\n"
    "    rul_out[4u * i] = af; rul_out[4u * i + 1u] = nf;\n"
    "    rul_out[4u * i + 2u] = failed ? 1.0f : (grew ? 0.0f : 2.0f);\n"
    "    rul_out[4u * i + 3u] = kf;\n"
    "}\n"
    "\n"
    "// -------------------------------------------------------------------\n"
    "// Pillar 5: Batched Cohesive-Zone Interface Traction-Separation (CZM)\n"
    "// -------------------------------------------------------------------\n"
    "struct D3 { float v, d0, d1, d2; };\n"
    "inline D3 d3_c(float c) { return {c, 0.0f, 0.0f, 0.0f}; }\n"
    "inline D3 d3_add(D3 a, D3 b) { return {a.v + b.v, a.d0 + b.d0, a.d1 + b.d1, a.d2 + b.d2}; }\n"
    "inline D3 d3_sub(D3 a, D3 b) { return {a.v - b.v, a.d0 - b.d0, a.d1 - b.d1, a.d2 - b.d2}; }\n"
    "inline D3 d3_mul(D3 a, D3 b) {\n"
    "    return {a.v * b.v, a.v * b.d0 + a.d0 * b.v, a.v * b.d1 + a.d1 * b.v, a.v * b.d2 + a.d2 * b.v};\n"
    "}\n"
    "inline D3 d3_div(D3 a, D3 b) {\n"
    "    float q = a.v / b.v;\n"
    "    return {q, (a.d0 - q * b.d0) / b.v, (a.d1 - q * b.d1) / b.v, (a.d2 - q * b.d2) / b.v};\n"
    "}\n"
    "inline D3 d3_sqrt(D3 a) {\n"
    "    float s = sqrt(a.v);\n"
    "    float f = s > 0.0f ? (0.5f / s) : 0.0f;\n"
    "    return {s, a.d0 * f, a.d1 * f, a.d2 * f};\n"
    "}\n"
    "inline D3 d3_powc(D3 a, float p) {\n"
    "    if (a.v <= 0.0f) return d3_c(0.0f);\n"
    "    float vp = pow(a.v, p);\n"
    "    float dp = p * vp / a.v;\n"
    "    return {vp, dp * a.d0, dp * a.d1, dp * a.d2};\n"
    "}\n"
    "\n"
    "inline uint czm_check_mat(float smax, float tmax, float g1, float g2,\n"
    "                          float kn, float kt, float eta, float kpen, bool is_bilin) {\n"
    "    if (!isfinite(smax) || !isfinite(tmax) || !isfinite(g1) || !isfinite(g2) ||\n"
    "        !isfinite(kn) || !isfinite(kt) || !isfinite(eta) || !isfinite(kpen)) return ST_NONFIN;\n"
    "    if (!valid_pos(smax) || !valid_pos(tmax) || !valid_pos(g1) || !valid_pos(g2) ||\n"
    "        !valid_pos(kn) || !valid_pos(kt) || eta < 0.0f || eta > 20.0f || !valid_pos(kpen)) return ST_RANGE;\n"
    "    if (is_bilin) {\n"
    "        float dn0 = smax / kn, dnf = (2.0f * g1) / smax;\n"
    "        float ds0 = tmax / kt, dsf = (2.0f * g2) / tmax;\n"
    "        if (!valid_pos(dn0) || !valid_pos(dnf) || !valid_pos(ds0) || !valid_pos(dsf) ||\n"
    "            dnf <= dn0 * (1.0f + 1e-5f) || dsf <= ds0 * (1.0f + 1e-5f)) return ST_RANGE;\n"
    "    } else {\n"
    "        float dnc = g1 / (2.718281828459045f * smax);\n"
    "        float dtc = (1.4142135623730951f * g2) / (1.6487212707001282f * tmax);\n"
    "        if (!valid_pos(dnc) || !valid_pos(dtc) ||\n"
    "            !valid_pos(g1 / (dnc * dnc)) || !valid_pos((2.0f * g2) / (dtc * dtc))) return ST_RANGE;\n"
    "    }\n"
    "    return 0u;\n"
    "}\n"
    "\n"
    "kernel void k_czm_val(device const float *delta [[buffer(0)]],\n"
    "                      device const float *mat [[buffer(1)]],\n"
    "                      device const float *hist [[buffer(2)]],\n"
    "                      device FrStat *st [[buffer(3)]],\n"
    "                      constant FrCzmP &p [[buffer(4)]],\n"
    "                      uint gid [[thread_position_in_grid]]) {\n"
    "    uint span = p.b_end - p.b_start;\n"
    "    if (gid >= span) return;\n"
    "    uint i = p.b_start + gid;\n"
    "    uint err = 0u;\n"
    "    float dn = delta[4u * i], dt1 = delta[4u * i + 1u], dt2 = delta[4u * i + 2u];\n"
    "    float ho = hist[2u * i], d_o = hist[2u * i + 1u];\n"
    "    if (!isfinite(dn) || !isfinite(dt1) || !isfinite(dt2) || !isfinite(ho) || !isfinite(d_o)) err |= ST_NONFIN;\n"
    "    else if (ho < 0.0f || d_o < 0.0f || d_o > 1.0f) err |= ST_RANGE;\n"
    "    if ((p.mask & 1u) == 0u || gid == 0u) {\n"
    "        uint mb = ((p.mask & 1u) != 0u ? 0u : i) * 8u;\n"
    "        err |= czm_check_mat(mat[mb], mat[mb+1u], mat[mb+2u], mat[mb+3u],\n"
    "                             mat[mb+4u], mat[mb+5u], mat[mb+6u], mat[mb+7u], p.is_bilin != 0u);\n"
    "    }\n"
    "    if (err != 0u) st_set(st, err);\n"
    "}\n"
    "\n"
    "kernel void k_czm_eval(device const float *delta [[buffer(0)]],\n"
    "                       device const float *mat [[buffer(1)]],\n"
    "                       device float *hist [[buffer(2)]],\n"
    "                       device float *trac [[buffer(3)]],\n"
    "                       device float *tang [[buffer(4)]],\n"
    "                       device FrStat *st [[buffer(5)]],\n"
    "                       constant FrCzmP &p [[buffer(6)]],\n"
    "                       uint gid [[thread_position_in_grid]]) {\n"
    "    uint i = p.b_start + gid;\n"
    "    if (i >= p.b_end) return;\n"
    "    float dn = delta[4u * i], dt1 = delta[4u * i + 1u], dt2 = delta[4u * i + 2u];\n"
    "    float h_new = hist[2u * i], D_new = hist[2u * i + 1u];\n"
    "    uint mb = ((p.mask & 1u) != 0u ? 0u : i) * 8u;\n"
    "    float smax = mat[mb], tmax = mat[mb + 1u], g1 = mat[mb + 2u], g2 = mat[mb + 3u];\n"
    "    float kn = mat[mb + 4u], kt = mat[mb + 5u], eta = mat[mb + 6u], kpen = mat[mb + 7u];\n"
    "    uint err = 0u;\n"
    "    if (!isfinite(dn) || !isfinite(dt1) || !isfinite(dt2) || !isfinite(h_new) || !isfinite(D_new)) err |= ST_NONFIN;\n"
    "    else if (h_new < 0.0f || D_new < 0.0f || D_new > 1.0f) err |= ST_RANGE;\n"
    "    err |= czm_check_mat(smax, tmax, g1, g2, kn, kt, eta, kpen, p.is_bilin != 0u);\n"
    "    if (err != 0u) { st_set(st, err); return; }\n"
    "    bool want_k = ((p.mask & 2u) != 0u);\n"
    "    float Tn = 0.0f, Tt1 = 0.0f, Tt2 = 0.0f, Wd = 0.0f;\n"
    "    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f, k4 = 0.0f;\n"
    "    float k5 = 0.0f, k6 = 0.0f, k7 = 0.0f, k8 = 0.0f;\n"
    "\n"
    "    if (p.is_bilin != 0u) {\n"
    "        float dn_p = dn > 0.0f ? dn : 0.0f;\n"
    "        float ds = safe_hypot2(dt1, dt2);\n"
    "        float dm = safe_hypot2(dn_p, ds);\n"
    "        if (dm <= 1e-30f) {\n"
    "            Tn = dn < 0.0f ? (kpen * dn) : 0.0f;\n"
    "            k0 = dn < 0.0f ? kpen : (1.0f - D_new) * kn;\n"
    "            k4 = (1.0f - D_new) * kt; k8 = k4;\n"
    "            Wd = 0.5f * D_new * smax * h_new;\n"
    "        } else {\n"
    "            float sn = dn_p / dm, ss = ds / dm;\n"
    "            float dn0 = smax / kn, ds0 = tmax / kt;\n"
    "            float d0 = 1.0f / safe_hypot2(sn / dn0, ss / ds0);\n"
    "            float keff = kn * sn * sn + kt * ss * ss;\n"
    "            float bg = (kt * ss * ss) / keff;\n"
    "            float gc = g1 + (g2 - g1) * pow(bg, eta);\n"
    "            float df = (2.0f * gc) / (keff * d0);\n"
    "            if (df <= d0 * (1.0f + 1e-6f)) df = d0 * (1.0f + 1e-6f);\n"
    "            float dmax = dm > h_new ? dm : h_new;\n"
    "            float Dc = 0.0f;\n"
    "            if (dmax >= df) Dc = 1.0f;\n"
    "            else if (dmax > d0) Dc = (1.0f - d0 / dmax) / (1.0f - d0 / df);\n"
    "            if (!isfinite(Dc)) { st_set(st, ST_NONFIN); return; }\n"
    "            Dc = clamp(Dc, 0.0f, 1.0f);\n"
    "            bool active_soft = (dm > h_new && Dc > D_new && Dc > 0.0f && Dc < 1.0f);\n"
    "            h_new = dmax;\n"
    "            if (Dc > D_new) D_new = Dc;\n"
    "            float omD = 1.0f - D_new;\n"
    "            Tn = dn < 0.0f ? (kpen * dn) : (omD * kn * dn);\n"
    "            Tt1 = omD * kt * dt1; Tt2 = omD * kt * dt2;\n"
    "            Wd = 0.5f * D_new * (keff * d0) * h_new;\n"
    "            if (want_k) {\n"
    "                k0 = dn < 0.0f ? kpen : (omD * kn);\n"
    "                k4 = omD * kt; k8 = k4;\n"
    "                if (active_soft) {\n"
    "                    // Dimensionless duals (derivatives scaled by dm) avoid FP32 overflow & G16 FTZ\n"
    "                    float u0 = dn > 0.0f ? ss : 0.0f;\n"
    "                    float u1 = (ds > 0.0f) ? (-sn * (dt1 / ds)) : 0.0f;\n"
    "                    float u2 = (ds > 0.0f) ? (-sn * (dt2 / ds)) : 0.0f;\n"
    "                    float f_sn2 = 2.0f * sn * ss;\n"
    "                    float rm_val = dm / d0;\n"
    "                    D3 v_dm_n = D3{rm_val, (dn > 0.0f ? sn : 0.0f) * rm_val,\n"
    "                                   (dt1 / dm) * rm_val, (dt2 / dm) * rm_val};\n"
    "                    D3 v_sn2 = D3{sn * sn, f_sn2 * u0, f_sn2 * u1, f_sn2 * u2};\n"
    "                    D3 v_ss2 = D3{ss * ss, -v_sn2.d0, -v_sn2.d1, -v_sn2.d2};\n"
    "                    float c_d0_n = 0.0f;\n"
    "                    if (dn > 0.0f && ds > 0.0f) {\n"
    "                        float tn = (sn / dn0) * d0, ts = (ss / ds0) * d0;\n"
    "                        c_d0_n = -(tn * ((ss / dn0) * d0) - ts * ((sn / ds0) * d0));\n"
    "                    }\n"
    "                    D3 v_d0_n = D3{1.0f, c_d0_n * u0, c_d0_n * u1, c_d0_n * u2};\n"
    "                    float k_ref = fmax(kn, kt);\n"
    "                    float kn_n = kn / k_ref, kt_n = kt / k_ref;\n"
    "                    D3 v_keff_n = d3_add(d3_mul(v_sn2, d3_c(kn_n)), d3_mul(v_ss2, d3_c(kt_n)));\n"
    "                    D3 v_bg = d3_div(d3_mul(v_ss2, d3_c(kt_n)), v_keff_n);\n"
    "                    float g_ref = fmax(g1, g2);\n"
    "                    D3 v_gc_n = d3_add(d3_c(g1 / g_ref),\n"
    "                                       d3_mul(d3_c((g2 - g1) / g_ref), d3_powc(v_bg, eta)));\n"
    "                    float rf_sc = (df / d0) * ((keff / k_ref) / (gc / g_ref));\n"
    "                    D3 r_f = d3_div(d3_mul(d3_c(rf_sc), v_gc_n),\n"
    "                                    d3_mul(v_keff_n, d3_mul(v_d0_n, v_d0_n)));\n"
    "                    D3 r_m = d3_div(v_dm_n, v_d0_n);\n"
    "                    D3 v_D = d3_div(d3_mul(r_f, d3_sub(r_m, d3_c(1.0f))),\n"
    "                                    d3_mul(r_m, d3_sub(r_f, d3_c(1.0f))));\n"
    "                    float t0n_s = dn > 0.0f ? (kn * sn) : 0.0f;\n"
    "                    float t01_s = kt * (dt1 / dm), t02_s = kt * (dt2 / dm);\n"
    "                    k0 -= t0n_s * v_D.d0; k1 -= t0n_s * v_D.d1; k2 -= t0n_s * v_D.d2;\n"
    "                    k3 -= t01_s * v_D.d0; k4 -= t01_s * v_D.d1; k5 -= t01_s * v_D.d2;\n"
    "                    k6 -= t02_s * v_D.d0; k7 -= t02_s * v_D.d1; k8 -= t02_s * v_D.d2;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        float dnc = g1 / (2.718281828459045f * smax);\n"
    "        float dtc = (1.4142135623730951f * g2) / (1.6487212707001282f * tmax);\n"
    "        float q = g2 / g1;\n"
    "        float cn = g1 / (dnc * dnc), ct = (2.0f * g2) / (dtc * dtc);\n"
    "        float dn_p = dn > 0.0f ? dn : 0.0f;\n"
    "        float u = dn_p / dnc;\n"
    "        float v = (dt1 * dt1 + dt2 * dt2) / (dtc * dtc);\n"
    "        float xi = u + v;\n"
    "        if (xi >= h_new) {\n"
    "            h_new = xi;\n"
    "            float eu = exp(-u), ev = exp(-v);\n"
    "            float gv = (1.0f - q) + q * ev;\n"
    "            float em = eu * ev;\n"
    "            float dc = 1.0f - (1.0f + h_new) * exp(-h_new);\n"
    "            if (!isfinite(dc)) { st_set(st, ST_NONFIN); return; }\n"
    "            dc = clamp(dc, 0.0f, 1.0f);\n"
    "            if (dc > D_new) D_new = dc;\n"
    "            Tn = dn < 0.0f ? (kpen * dn) : (cn * dn_p * eu * gv);\n"
    "            Tt1 = ct * dt1 * (1.0f + u) * em;\n"
    "            Tt2 = ct * dt2 * (1.0f + u) * em;\n"
    "            float phi_tot = g1 * (1.0f - (1.0f + u) * eu * gv);\n"
    "            float w_el = 0.5f * ((dn > 0.0f ? Tn * dn_p : 0.0f) + Tt1 * dt1 + Tt2 * dt2);\n"
    "            Wd = phi_tot > w_el ? (phi_tot - w_el) : 0.0f;\n"
    "            if (want_k) {\n"
    "                k0 = dn < 0.0f ? kpen : (cn * (1.0f - u) * eu * gv);\n"
    "                float idtc2 = 1.0f / (dtc * dtc);\n"
    "                if (dn > 0.0f) {\n"
    "                    float cnt = -(ct * (u / dnc)) * em;\n"
    "                    k1 = cnt * dt1; k2 = cnt * dt2; k3 = k1; k6 = k2;\n"
    "                }\n"
    "                float ft = ct * (1.0f + u) * em;\n"
    "                k4 = ft * (1.0f - 2.0f * dt1 * dt1 * idtc2);\n"
    "                k5 = ft * (-2.0f * dt1 * dt2 * idtc2);\n"
    "                k7 = k5;\n"
    "                k8 = ft * (1.0f - 2.0f * dt2 * dt2 * idtc2);\n"
    "            }\n"
    "        } else {\n"
    "            float es = exp(-h_new);\n"
    "            Tn = dn < 0.0f ? (kpen * dn) : (cn * dn_p * es);\n"
    "            Tt1 = ct * dt1 * es; Tt2 = ct * dt2 * es;\n"
    "            float dc = 1.0f - (1.0f + h_new) * es;\n"
    "            if (!isfinite(dc)) { st_set(st, ST_NONFIN); return; }\n"
    "            if (dc > D_new) D_new = clamp(dc, 0.0f, 1.0f);\n"
    "            Wd = g1 * D_new;\n"
    "            if (want_k) { k0 = dn < 0.0f ? kpen : (cn * es); k4 = ct * es; k8 = k4; }\n"
    "        }\n"
    "    }\n"
    "    if (!isfinite(Tn) || !isfinite(Tt1) || !isfinite(Tt2) || !isfinite(Wd) ||\n"
    "        !isfinite(h_new) || !isfinite(D_new)) { st_set(st, ST_NONFIN); return; }\n"
    "    hist[2u * i] = h_new; hist[2u * i + 1u] = D_new;\n"
    "    trac[4u * i] = Tn; trac[4u * i + 1u] = Tt1; trac[4u * i + 2u] = Tt2; trac[4u * i + 3u] = Wd;\n"
    "    if (want_k) {\n"
    "        if (!isfinite(k0) || !isfinite(k1) || !isfinite(k2) || !isfinite(k3) ||\n"
    "            !isfinite(k4) || !isfinite(k5) || !isfinite(k6) || !isfinite(k7) || !isfinite(k8)) {\n"
    "            st_set(st, ST_NONFIN); return;\n"
    "        }\n"
    "        uint kb = i * 9u;\n"
    "        tang[kb + 0u] = k0; tang[kb + 1u] = k1; tang[kb + 2u] = k2;\n"
    "        tang[kb + 3u] = k3; tang[kb + 4u] = k4; tang[kb + 5u] = k5;\n"
    "        tang[kb + 6u] = k6; tang[kb + 7u] = k7; tang[kb + 8u] = k8;\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// MSL Part 4: Pillar 6 (2D Half-Space FFT Boussinesq-Cerruti Elastic Contact)
// ---------------------------------------------------------------------------

static const char *const k_fr_msl_part4 =
    "struct FrCntP {\n"
    "    uint nx, ny, mx, my;\n"
    "    uint hx, log2_mx, log2_my, n_tgs;\n"
    "    uint is_load, fixed_it, mask, pad0;\n"
    "    float dx, dy, cell_a, e_star;\n"
    "    float nu, target_load, indentation, z_sub;\n"
    "    float tol, pad1, pad2, pad3;\n"
    "};\n"
    "\n"
    "struct FrCntState {\n"
    "    float g_old, delta_cur, theta, r_bar;\n"
    "    float tau, p_scale, pad0, pad1;\n"
    "    uint done, need_recomp;\n"
    "    atomic_uint clipped;\n"
    "    uint n_pos;\n"
    "    uint n_ol, iters_used, cur_it, need_final_u;\n"
    "};\n"
    "\n"
    "inline void tg_fft1d(threadgroup float2 *s, uint n, uint log2_n, bool inv,\n"
    "                     uint tid, uint nthreads) {\n"
    "    uint shift = 32u - log2_n;\n"
    "    for (uint i = tid; i < n; i += nthreads) {\n"
    "        uint j = reverse_bits(i) >> shift;\n"
    "        if (i < j) { float2 t = s[i]; s[i] = s[j]; s[j] = t; }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint n_q = n >> 2u;\n"
    "    uint stage = 0u;\n"
    "    // Fused dual radix-2 (radix-4) stages: half barriers & 4x fewer sincos.\n"
    "    for (; stage + 1u < log2_n; stage += 2u) {\n"
    "        uint q = 1u << stage;\n"
    "        uint step4 = q << 2u;\n"
    "        float ang_step = (inv ? 2.0f : -2.0f) * PI_F / float(step4);\n"
    "        for (uint b = tid; b < n_q; b += nthreads) {\n"
    "            uint grp = b >> stage;\n"
    "            uint k = b & (q - 1u);\n"
    "            uint u0 = grp * step4 + k;\n"
    "            uint u1 = u0 + q, u2 = u1 + q, u3 = u2 + q;\n"
    "            float2 x0 = s[u0], x1 = s[u1], x2 = s[u2], x3 = s[u3];\n"
    "            float2 a0, a1, a2, a3;\n"
    "            float2 w1;\n"
    "            if (k == 0u) {\n"
    "                w1 = float2(1.0f, 0.0f);\n"
    "                a0 = x0 + x1; a1 = x0 - x1;\n"
    "                a2 = x2 + x3; a3 = x2 - x3;\n"
    "            } else {\n"
    "                float c1, s1;\n"
    "                s1 = sincos(ang_step * float(k), c1);\n"
    "                w1 = float2(c1, s1);\n"
    "                float c2 = c1 * c1 - s1 * s1, s2 = 2.0f * c1 * s1;\n"
    "                float2 t1 = float2(x1.x * c2 - x1.y * s2, x1.x * s2 + x1.y * c2);\n"
    "                float2 t3 = float2(x3.x * c2 - x3.y * s2, x3.x * s2 + x3.y * c2);\n"
    "                a0 = x0 + t1; a1 = x0 - t1;\n"
    "                a2 = x2 + t3; a3 = x2 - t3;\n"
    "            }\n"
    "            float2 w2a = float2(a2.x * w1.x - a2.y * w1.y, a2.x * w1.y + a2.y * w1.x);\n"
    "            float2 wj = inv ? float2(-w1.y, w1.x) : float2(w1.y, -w1.x);\n"
    "            float2 w3a = float2(a3.x * wj.x - a3.y * wj.y, a3.x * wj.y + a3.y * wj.x);\n"
    "            s[u0] = a0 + w2a; s[u2] = a0 - w2a;\n"
    "            s[u1] = a1 + w3a; s[u3] = a1 - w3a;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (stage < log2_n) {\n"
    "        uint hlen = 1u << stage;\n"
    "        uint step = hlen << 1u;\n"
    "        uint n_bf = n >> 1u;\n"
    "        float ang_step = (inv ? 2.0f : -2.0f) * PI_F / float(step);\n"
    "        for (uint b = tid; b < n_bf; b += nthreads) {\n"
    "            uint grp = b >> stage;\n"
    "            uint k = b & (hlen - 1u);\n"
    "            uint u = grp * step + k, v = u + hlen;\n"
    "            float c, sn;\n"
    "            sn = sincos(ang_step * float(k), c);\n"
    "            float2 a = s[u], x = s[v];\n"
    "            float2 w = float2(x.x * c - x.y * sn, x.x * sn + x.y * c);\n"
    "            s[u] = a + w; s[v] = a - w;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (inv) {\n"
    "        float sc = 1.0f / float(n);\n"
    "        for (uint i = tid; i < n; i += nthreads) s[i] *= sc;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_val(device const float *gap0 [[buffer(0)]],\n"
    "                      device const float *p_io [[buffer(1)]],\n"
    "                      device float *t_v [[buffer(2)]],\n"
    "                      device float *part [[buffer(3)]],\n"
    "                      device FrStat *st [[buffer(4)]],\n"
    "                      constant FrCntP &p [[buffer(5)]],\n"
    "                      uint gid [[thread_position_in_grid]],\n"
    "                      uint tid [[thread_index_in_threadgroup]],\n"
    "                      uint tgid [[threadgroup_position_in_grid]],\n"
    "                      uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                      uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    uint nn = p.nx * p.ny;\n"
    "    uint err = 0u;\n"
    "    float f_loc = 0.0f;\n"
    "    if (gid < nn) {\n"
    "        float g = gap0[gid], pv = p_io[gid];\n"
    "        if (!isfinite(g) || !isfinite(pv)) err |= ST_NONFIN;\n"
    "        else if (pv < 0.0f) err |= ST_RANGE;\n"
    "        else f_loc = pv * p.cell_a;\n"
    "        t_v[gid] = 0.0f;\n"
    "    }\n"
    "    if (err != 0u) st_set(st, err);\n"
    "    float sf = simd_sum(f_loc);\n"
    "    threadgroup float tg_f[8];\n"
    "    if (sg_l == 0u) tg_f[sg] = sf;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float tot = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) tot += tg_f[k];\n"
    "        part[tgid] = tot;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_init_fin(device const float *part [[buffer(0)]],\n"
    "                           device FrCntState *cs [[buffer(1)]],\n"
    "                           device FrStat *st [[buffer(2)]],\n"
    "                           constant FrCntP &p [[buffer(3)]],\n"
    "                           uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    if (simd_broadcast(st_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
    "    float fs = 0.0f;\n"
    "    for (uint i = sg_l; i < p.n_tgs; i += 32u) fs += part[i];\n"
    "    fs = simd_sum(fs);\n"
    "    if (sg_l == 0u) {\n"
    "        if (!isfinite(fs)) { st_set(st, ST_NONFIN); return; }\n"
    "        cs->g_old = 1.0f; cs->delta_cur = p.is_load ? 0.0f : p.indentation;\n"
    "        cs->done = 0u; cs->need_recomp = 1u; cs->iters_used = 0u;\n"
    "        cs->need_final_u = 0u; cs->cur_it = 0u;\n"
    "        if (p.is_load != 0u) {\n"
    "            cs->p_scale = (fs > 1e-30f) ? (p.target_load / fs) : -1.0f;\n"
    "        } else {\n"
    "            cs->p_scale = 1.0f;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_init_p(device float *p_io [[buffer(0)]],\n"
    "                         device const FrCntState *cs [[buffer(1)]],\n"
    "                         device FrStat *st [[buffer(2)]],\n"
    "                         constant FrCntP &p [[buffer(3)]],\n"
    "                         uint gid [[thread_position_in_grid]]) {\n"
    "    uint nn = p.nx * p.ny;\n"
    "    if (gid >= nn || st_has_err(st) || p.is_load == 0u) return;\n"
    "    float sc = cs->p_scale;\n"
    "    if (sc < 0.0f) p_io[gid] = p.target_load / (float(nn) * p.cell_a);\n"
    "    else p_io[gid] *= sc;\n"
    "}\n"
    "\n"
    "// mode_flag: 0=unconditional, 1=skip if done, 2=skip if done || !need_recomp, 3=skip if !need_final_u\n"
    "inline bool cnt_should_skip(device FrStat *st, device const FrCntState *cs, uint mode_flag) {\n"
    "    if (st_has_err(st)) return true;\n"
    "    if (mode_flag == 1u && cs->done != 0u) return true;\n"
    "    if (mode_flag == 2u && (cs->done != 0u || cs->need_recomp == 0u)) return true;\n"
    "    if (mode_flag == 3u && cs->need_final_u == 0u) return true;\n"
    "    return false;\n"
    "}\n"
    "\n"
    "// 2-real-rows packed per complex X-FFT -> 2x fewer X-FFT threadgroups.\n"
    "kernel void k_cnt_fft_fwd_x(device const float *in_g [[buffer(0)]],\n"
    "                            device float2 *spec [[buffer(1)]],\n"
    "                            device const FrCntState *cs [[buffer(2)]],\n"
    "                            device FrStat *st [[buffer(3)]],\n"
    "                            constant FrCntP &p [[buffer(4)]],\n"
    "                            constant uint &mflag [[buffer(5)]],\n"
    "                            threadgroup float2 *s [[threadgroup(0)]],\n"
    "                            uint tgid [[threadgroup_position_in_grid]],\n"
    "                            uint tid [[thread_index_in_threadgroup]],\n"
    "                            uint nt [[threads_per_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = cnt_should_skip(st, cs, mflag) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint r0 = tgid * 2u, r1 = r0 + 1u;\n"
    "    if (tg_skip[0] != 0u || r1 >= p.ny) return;\n"
    "    uint row0 = r0 * p.nx, row1 = r1 * p.nx;\n"
    "    for (uint i = tid; i < p.nx; i += nt) s[i] = float2(in_g[row0 + i], in_g[row1 + i]);\n"
    "    for (uint i = p.nx + tid; i < p.mx; i += nt) s[i] = float2(0.0f, 0.0f);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft1d(s, p.mx, p.log2_mx, false, tid, nt);\n"
    "    uint d0 = r0 * p.hx, d1 = r1 * p.hx;\n"
    "    for (uint k = tid; k < p.hx; k += nt) {\n"
    "        uint km = (k == 0u) ? 0u : (p.mx - k);\n"
    "        float2 z = s[k], zm = s[km];\n"
    "        spec[d0 + k] = 0.5f * float2(z.x + zm.x, z.y - zm.y);\n"
    "        spec[d1 + k] = 0.5f * float2(z.y + zm.y, zm.x - z.x);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Coalesced 16x16 TG-SRAM transpose: src[rows, cols] -> dst[cols, rows].\n"
    "kernel void k_cnt_transpose_f2(device const float2 *src [[buffer(0)]],\n"
    "                               device float2 *dst [[buffer(1)]],\n"
    "                               device const FrCntState *cs [[buffer(2)]],\n"
    "                               device FrStat *st [[buffer(3)]],\n"
    "                               constant uint4 &dims [[buffer(4)]],\n"
    "                               uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                               uint2 ltid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (ltid.x == 0u && ltid.y == 0u) tg_skip[0] = cnt_should_skip(st, cs, dims.z) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint rows = dims.x, cols = dims.y;\n"
    "    threadgroup float2 tile[16][17];\n"
    "    uint x = tgid.x * 16u + ltid.x, y = tgid.y * 16u + ltid.y;\n"
    "    if (x < cols && y < rows) tile[ltid.y][ltid.x] = src[y * cols + x];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint tx = tgid.y * 16u + ltid.x, ty = tgid.x * 16u + ltid.y;\n"
    "    if (tx < rows && ty < cols) dst[ty * rows + tx] = tile[ltid.x][ltid.y];\n"
    "}\n"
    "\n"
    "// Coalesced column-major FFT + Love K_hat multiply on spec_T[hx, ny] & khat_T[hx, my].\n"
    "kernel void k_cnt_fft_col_mul(device float2 *spec_t [[buffer(0)]],\n"
    "                              device const float *khat_t [[buffer(1)]],\n"
    "                              device const FrCntState *cs [[buffer(2)]],\n"
    "                              device FrStat *st [[buffer(3)]],\n"
    "                              constant FrCntP &p [[buffer(4)]],\n"
    "                              constant uint &mflag [[buffer(5)]],\n"
    "                              threadgroup float2 *s [[threadgroup(0)]],\n"
    "                              uint tgid [[threadgroup_position_in_grid]],\n"
    "                              uint tid [[thread_index_in_threadgroup]],\n"
    "                              uint nt [[threads_per_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = cnt_should_skip(st, cs, mflag) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u || tgid >= p.hx) return;\n"
    "    uint sbase = tgid * p.ny, kbase = tgid * p.my;\n"
    "    for (uint y = tid; y < p.ny; y += nt) s[y] = spec_t[sbase + y];\n"
    "    for (uint y = p.ny + tid; y < p.my; y += nt) s[y] = float2(0.0f, 0.0f);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft1d(s, p.my, p.log2_my, false, tid, nt);\n"
    "    for (uint y = tid; y < p.my; y += nt) s[y] *= khat_t[kbase + y];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft1d(s, p.my, p.log2_my, true, tid, nt);\n"
    "    for (uint y = tid; y < p.ny; y += nt) spec_t[sbase + y] = s[y];\n"
    "}\n"
    "\n"
    "// 2-real-rows packed inverse X-FFT.\n"
    "kernel void k_cnt_fft_inv_x(device const float2 *spec [[buffer(0)]],\n"
    "                            device float *out_g [[buffer(1)]],\n"
    "                            device const FrCntState *cs [[buffer(2)]],\n"
    "                            device FrStat *st [[buffer(3)]],\n"
    "                            constant FrCntP &p [[buffer(4)]],\n"
    "                            constant uint &mflag [[buffer(5)]],\n"
    "                            threadgroup float2 *s [[threadgroup(0)]],\n"
    "                            uint tgid [[threadgroup_position_in_grid]],\n"
    "                            uint tid [[thread_index_in_threadgroup]],\n"
    "                            uint nt [[threads_per_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = cnt_should_skip(st, cs, mflag) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint r0 = tgid * 2u, r1 = r0 + 1u;\n"
    "    if (tg_skip[0] != 0u || r1 >= p.ny) return;\n"
    "    uint s0 = r0 * p.hx, s1 = r1 * p.hx;\n"
    "    for (uint k = tid; k < p.hx; k += nt) {\n"
    "        float2 x0 = spec[s0 + k], x1 = spec[s1 + k];\n"
    "        s[k] = float2(x0.x - x1.y, x0.y + x1.x);\n"
    "    }\n"
    "    for (uint k = 1u + tid; k < p.nx; k += nt) {\n"
    "        float2 x0 = spec[s0 + k], x1 = spec[s1 + k];\n"
    "        s[p.mx - k] = float2(x0.x + x1.y, x1.x - x0.y);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft1d(s, p.mx, p.log2_mx, true, tid, nt);\n"
    "    uint d0 = r0 * p.nx, d1 = r1 * p.nx;\n"
    "    for (uint i = tid; i < p.nx; i += nt) {\n"
    "        float2 v = s[i];\n"
    "        out_g[d0 + i] = v.x;\n"
    "        out_g[d1 + i] = v.y;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_gap_sum(device const float *u [[buffer(0)]],\n"
    "                          device const float *gap0 [[buffer(1)]],\n"
    "                          device const float *p_io [[buffer(2)]],\n"
    "                          device float *g_v [[buffer(3)]],\n"
    "                          device float4 *part [[buffer(4)]],\n"
    "                          device const FrCntState *cs [[buffer(5)]],\n"
    "                          device FrStat *st [[buffer(6)]],\n"
    "                          constant FrCntP &p [[buffer(7)]],\n"
    "                          uint gid [[thread_position_in_grid]],\n"
    "                          uint tid [[thread_index_in_threadgroup]],\n"
    "                          uint tgid [[threadgroup_position_in_grid]],\n"
    "                          uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                          uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || cs->done != 0u) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nn = p.nx * p.ny;\n"
    "    float gs = 0.0f, gmin = 3.402823466e+38f;\n"
    "    uint np = 0u;\n"
    "    if (gid < nn) {\n"
    "        float gi = u[gid] + gap0[gid];\n"
    "        g_v[gid] = gi;\n"
    "        if (!isfinite(gi)) { st_set(st, ST_NONFIN); }\n"
    "        else {\n"
    "            gmin = gi;\n"
    "            if (p_io[gid] > 0.0f) { gs = gi; np = 1u; }\n"
    "        }\n"
    "    }\n"
    "    float s_gs = simd_sum(gs), s_mn = simd_min(gmin);\n"
    "    uint s_np = simd_sum(np);\n"
    "    threadgroup float tg_gs[8], tg_mn[8];\n"
    "    threadgroup uint tg_np[8];\n"
    "    if (sg_l == 0u) { tg_gs[sg] = s_gs; tg_mn[sg] = s_mn; tg_np[sg] = s_np; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float ags = 0.0f, amn = 3.402823466e+38f; uint anp = 0u;\n"
    "        for (uint k = 0u; k < 8u; k++) {\n"
    "            ags += tg_gs[k]; anp += tg_np[k];\n"
    "            if (tg_mn[k] < amn) amn = tg_mn[k];\n"
    "        }\n"
    "        part[tgid] = float4(ags, float(anp), amn, 0.0f);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_delta(device const float4 *part [[buffer(0)]],\n"
    "                        device FrCntState *cs [[buffer(1)]],\n"
    "                        device FrStat *st [[buffer(2)]],\n"
    "                        constant FrCntP &p [[buffer(3)]],\n"
    "                        uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    if (simd_broadcast((st_has_err(st) || cs->done != 0u) ? 1u : 0u, 0) != 0u) return;\n"
    "    float gs = 0.0f, mn = 3.402823466e+38f; float np = 0.0f;\n"
    "    for (uint i = sg_l; i < p.n_tgs; i += 32u) {\n"
    "        float4 v = part[i];\n"
    "        gs += v.x; np += v.y;\n"
    "        if (v.z < mn) mn = v.z;\n"
    "    }\n"
    "    gs = simd_sum(gs); np = simd_sum(np); mn = simd_min(mn);\n"
    "    if (sg_l == 0u) {\n"
    "        cs->n_pos = uint(np + 0.5f);\n"
    "        if (p.is_load != 0u) {\n"
    "            cs->delta_cur = (cs->n_pos > 0u) ? (gs / float(cs->n_pos)) : mn;\n"
    "        } else {\n"
    "            cs->delta_cur = p.indentation;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_res_g(device float *g_v [[buffer(0)]],\n"
    "                        device const float *p_io [[buffer(1)]],\n"
    "                        device float4 *part [[buffer(2)]],\n"
    "                        device const FrCntState *cs [[buffer(3)]],\n"
    "                        device FrStat *st [[buffer(4)]],\n"
    "                        constant FrCntP &p [[buffer(5)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint tid [[thread_index_in_threadgroup]],\n"
    "                        uint tgid [[threadgroup_position_in_grid]],\n"
    "                        uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                        uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || cs->done != 0u) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nn = p.nx * p.ny;\n"
    "    float G = 0.0f, gmx = 0.0f; uint nol = 0u;\n"
    "    if (gid < nn) {\n"
    "        float gi = g_v[gid] - cs->delta_cur;\n"
    "        g_v[gid] = gi;\n"
    "        if (!isfinite(gi)) { st_set(st, ST_NONFIN); }\n"
    "        else {\n"
    "            gmx = fabs(gi);\n"
    "            if (p_io[gid] > 0.0f) G = gi * gi;\n"
    "            else if (gi < 0.0f) nol = 1u;\n"
    "        }\n"
    "    }\n"
    "    float sG = simd_sum(G), sMx = simd_max(gmx); uint sOl = simd_sum(nol);\n"
    "    threadgroup float tg_G[8], tg_Mx[8]; threadgroup uint tg_Ol[8];\n"
    "    if (sg_l == 0u) { tg_G[sg] = sG; tg_Mx[sg] = sMx; tg_Ol[sg] = sOl; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float aG = 0.0f, aMx = 0.0f; uint aOl = 0u;\n"
    "        for (uint k = 0u; k < 8u; k++) {\n"
    "            aG += tg_G[k]; aOl += tg_Ol[k];\n"
    "            if (tg_Mx[k] > aMx) aMx = tg_Mx[k];\n"
    "        }\n"
    "        part[tgid] = float4(aG, aMx, float(aOl), 0.0f);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_theta(device const float4 *part [[buffer(0)]],\n"
    "                        device FrCntState *cs [[buffer(1)]],\n"
    "                        device FrStat *st [[buffer(2)]],\n"
    "                        constant FrCntP &p [[buffer(3)]],\n"
    "                        constant uint &it_idx [[buffer(4)]],\n"
    "                        uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    if (simd_broadcast((st_has_err(st) || cs->done != 0u) ? 1u : 0u, 0) != 0u) return;\n"
    "    float G = 0.0f, mx = 0.0f, ol = 0.0f;\n"
    "    for (uint i = sg_l; i < p.n_tgs; i += 32u) {\n"
    "        float4 v = part[i];\n"
    "        G += v.x; ol += v.z;\n"
    "        if (v.y > mx) mx = v.y;\n"
    "    }\n"
    "    G = simd_sum(G); mx = simd_max(mx); ol = simd_sum(ol);\n"
    "    if (sg_l == 0u) {\n"
    "        cs->iters_used = it_idx + 1u;\n"
    "        if (!isfinite(G) || !isfinite(mx)) { st_set(st, ST_NONFIN); return; }\n"
    "        uint nol = uint(ol + 0.5f);\n"
    "        cs->n_ol = nol;\n"
    "        float nps = sqrt(float(cs->n_pos > 0u ? cs->n_pos : 1u));\n"
    "        if (p.fixed_it == 0u && nol == 0u && sqrt(G) <= p.tol * (mx * nps + 1e-30f)) {\n"
    "            cs->done = 1u; return;\n"
    "        }\n"
    "        float th = (it_idx == 0u || nol > 0u || cs->g_old <= 1e-30f) ? 0.0f : (G / cs->g_old);\n"
    "        if (th > 10.0f) th = 10.0f;\n"
    "        cs->theta = th;\n"
    "        cs->g_old = G;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_upd_t(device const float *g_v [[buffer(0)]],\n"
    "                        device const float *p_io [[buffer(1)]],\n"
    "                        device float *t_v [[buffer(2)]],\n"
    "                        device const FrCntState *cs [[buffer(3)]],\n"
    "                        device FrStat *st [[buffer(4)]],\n"
    "                        constant FrCntP &p [[buffer(5)]],\n"
    "                        uint gid [[thread_position_in_grid]]) {\n"
    "    uint nn = p.nx * p.ny;\n"
    "    if (gid >= nn || st_has_err(st) || cs->done != 0u) return;\n"
    "    if (p_io[gid] > 0.0f) t_v[gid] = g_v[gid] + cs->theta * t_v[gid];\n"
    "    else if (g_v[gid] < 0.0f) t_v[gid] = g_v[gid];\n"
    "    else t_v[gid] = 0.0f;\n"
    "}\n"
    "\n"
    "kernel void k_cnt_rbar_red(device const float *r_v [[buffer(0)]],\n"
    "                           device const float *p_io [[buffer(1)]],\n"
    "                           device float *part [[buffer(2)]],\n"
    "                           device const FrCntState *cs [[buffer(3)]],\n"
    "                           device FrStat *st [[buffer(4)]],\n"
    "                           constant FrCntP &p [[buffer(5)]],\n"
    "                           uint gid [[thread_position_in_grid]],\n"
    "                           uint tid [[thread_index_in_threadgroup]],\n"
    "                           uint tgid [[threadgroup_position_in_grid]],\n"
    "                           uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                           uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || cs->done != 0u) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nn = p.nx * p.ny;\n"
    "    float rv = (gid < nn && p.is_load != 0u && p_io[gid] > 0.0f) ? r_v[gid] : 0.0f;\n"
    "    float sr = simd_sum(rv);\n"
    "    threadgroup float tg_r[8];\n"
    "    if (sg_l == 0u) tg_r[sg] = sr;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float tot = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) tot += tg_r[k];\n"
    "        part[tgid] = tot;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_rbar_fin(device const float *part [[buffer(0)]],\n"
    "                           device FrCntState *cs [[buffer(1)]],\n"
    "                           device FrStat *st [[buffer(2)]],\n"
    "                           constant FrCntP &p [[buffer(3)]],\n"
    "                           uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    if (simd_broadcast((st_has_err(st) || cs->done != 0u) ? 1u : 0u, 0) != 0u) return;\n"
    "    float rs = 0.0f;\n"
    "    for (uint i = sg_l; i < p.n_tgs; i += 32u) rs += part[i];\n"
    "    rs = simd_sum(rs);\n"
    "    if (sg_l == 0u) {\n"
    "        cs->r_bar = (p.is_load != 0u && cs->n_pos > 0u) ? (rs / float(cs->n_pos)) : 0.0f;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_tau_red(device const float *g_v [[buffer(0)]],\n"
    "                          device const float *t_v [[buffer(1)]],\n"
    "                          device const float *r_v [[buffer(2)]],\n"
    "                          device float2 *part [[buffer(3)]],\n"
    "                          device const FrCntState *cs [[buffer(4)]],\n"
    "                          device FrStat *st [[buffer(5)]],\n"
    "                          constant FrCntP &p [[buffer(6)]],\n"
    "                          uint gid [[thread_position_in_grid]],\n"
    "                          uint tid [[thread_index_in_threadgroup]],\n"
    "                          uint tgid [[threadgroup_position_in_grid]],\n"
    "                          uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                          uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || cs->done != 0u) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nn = p.nx * p.ny;\n"
    "    float nm = 0.0f, dn = 0.0f;\n"
    "    if (gid < nn) {\n"
    "        float ti = t_v[gid];\n"
    "        if (ti != 0.0f) { nm = g_v[gid] * ti; dn = (r_v[gid] - cs->r_bar) * ti; }\n"
    "    }\n"
    "    float sn = simd_sum(nm), sd = simd_sum(dn);\n"
    "    threadgroup float tg_n[8], tg_d[8];\n"
    "    if (sg_l == 0u) { tg_n[sg] = sn; tg_d[sg] = sd; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float an = 0.0f, ad = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) { an += tg_n[k]; ad += tg_d[k]; }\n"
    "        part[tgid] = float2(an, ad);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_tau_fin(device const float2 *part [[buffer(0)]],\n"
    "                          device FrCntState *cs [[buffer(1)]],\n"
    "                          device FrStat *st [[buffer(2)]],\n"
    "                          constant FrCntP &p [[buffer(3)]],\n"
    "                          uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    if (simd_broadcast((st_has_err(st) || cs->done != 0u) ? 1u : 0u, 0) != 0u) return;\n"
    "    float nm = 0.0f, dn = 0.0f;\n"
    "    for (uint i = sg_l; i < p.n_tgs; i += 32u) { nm += part[i].x; dn += part[i].y; }\n"
    "    nm = simd_sum(nm); dn = simd_sum(dn);\n"
    "    if (sg_l == 0u) {\n"
    "        atomic_store_explicit(&cs->clipped, cs->n_ol > 0u ? 1u : 0u, memory_order_relaxed);\n"
    "        if (!isfinite(nm) || !isfinite(dn)) { st_set(st, ST_NONFIN); return; }\n"
    "        float tau = (dn > 1e-30f) ? (nm / dn) : 0.0f;\n"
    "        if (tau <= 0.0f) {\n"
    "            cs->tau = 0.0f; cs->g_old = 0.0f; cs->need_recomp = 0u;\n"
    "            if (p.fixed_it == 0u) cs->done = 1u;\n"
    "        } else {\n"
    "            cs->tau = tau;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_upd_p(device float *p_io [[buffer(0)]],\n"
    "                        device const float *t_v [[buffer(1)]],\n"
    "                        device float *part [[buffer(2)]],\n"
    "                        device FrCntState *cs [[buffer(3)]],\n"
    "                        device FrStat *st [[buffer(4)]],\n"
    "                        constant FrCntP &p [[buffer(5)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint tid [[thread_index_in_threadgroup]],\n"
    "                        uint tgid [[threadgroup_position_in_grid]],\n"
    "                        uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                        uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = (st_has_err(st) || cs->done != 0u || cs->tau <= 0.0f) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nn = p.nx * p.ny;\n"
    "    float fc = 0.0f;\n"
    "    if (gid < nn) {\n"
    "        float pn = p_io[gid] - cs->tau * t_v[gid];\n"
    "        if (!isfinite(pn)) { st_set(st, ST_NONFIN); }\n"
    "        else {\n"
    "            if (pn < 0.0f) {\n"
    "                pn = 0.0f;\n"
    "                atomic_store_explicit(&cs->clipped, 1u, memory_order_relaxed);\n"
    "            }\n"
    "            p_io[gid] = pn;\n"
    "            fc = pn * p.cell_a;\n"
    "        }\n"
    "    }\n"
    "    float sf = simd_sum(fc);\n"
    "    threadgroup float tg_f[8];\n"
    "    if (sg_l == 0u) tg_f[sg] = sf;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float tot = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) tot += tg_f[k];\n"
    "        part[tgid] = tot;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_pscale_fin(device const float *part [[buffer(0)]],\n"
    "                             device FrCntState *cs [[buffer(1)]],\n"
    "                             device FrStat *st [[buffer(2)]],\n"
    "                             constant FrCntP &p [[buffer(3)]],\n"
    "                             uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    if (simd_broadcast((st_has_err(st) || cs->done != 0u || cs->tau <= 0.0f) ? 1u : 0u, 0) != 0u) return;\n"
    "    float fs = 0.0f;\n"
    "    for (uint i = sg_l; i < p.n_tgs; i += 32u) fs += part[i];\n"
    "    fs = simd_sum(fs);\n"
    "    if (sg_l == 0u) {\n"
    "        if (!isfinite(fs)) { st_set(st, ST_NONFIN); return; }\n"
    "        uint cl = atomic_load_explicit(&cs->clipped, memory_order_relaxed);\n"
    "        float sc = 1.0f;\n"
    "        if (p.is_load != 0u) {\n"
    "            if (fs <= 1e-30f) { sc = -1.0f; cl = 1u; }\n"
    "            else {\n"
    "                sc = p.target_load / fs;\n"
    "                if (fabs(sc - 1.0f) > 1e-6f) cl = 1u;\n"
    "            }\n"
    "        }\n"
    "        cs->p_scale = sc;\n"
    "        cs->need_recomp = cl;\n"
    "        cs->need_final_u = (cl == 0u) ? 1u : 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_apply_pu(device float *p_io [[buffer(0)]],\n"
    "                           device float *u_out [[buffer(1)]],\n"
    "                           device const float *r_v [[buffer(2)]],\n"
    "                           device const FrCntState *cs [[buffer(3)]],\n"
    "                           device FrStat *st [[buffer(4)]],\n"
    "                           constant FrCntP &p [[buffer(5)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    uint nn = p.nx * p.ny;\n"
    "    if (gid >= nn || st_has_err(st) || cs->done != 0u || cs->tau <= 0.0f) return;\n"
    "    if (p.is_load != 0u) {\n"
    "        if (cs->p_scale < 0.0f) p_io[gid] = p.target_load / (float(nn) * p.cell_a);\n"
    "        else p_io[gid] *= cs->p_scale;\n"
    "    }\n"
    "    if (cs->need_recomp == 0u) {\n"
    "        u_out[gid] -= cs->tau * r_v[gid];\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_final_delta(device const float *u_out [[buffer(0)]],\n"
    "                              device const float *gap0 [[buffer(1)]],\n"
    "                              device const float *p_io [[buffer(2)]],\n"
    "                              device float2 *part [[buffer(3)]],\n"
    "                              device FrStat *st [[buffer(4)]],\n"
    "                              constant FrCntP &p [[buffer(5)]],\n"
    "                              uint gid [[thread_position_in_grid]],\n"
    "                              uint tid [[thread_index_in_threadgroup]],\n"
    "                              uint tgid [[threadgroup_position_in_grid]],\n"
    "                              uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                              uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint nn = p.nx * p.ny;\n"
    "    float gs = 0.0f; uint np = 0u;\n"
    "    if (gid < nn) {\n"
    "        float pv = p_io[gid], uv = u_out[gid];\n"
    "        if (!isfinite(pv) || !isfinite(uv)) { st_set(st, ST_NONFIN); }\n"
    "        else if (pv > 0.0f) { gs = uv + gap0[gid]; np = 1u; }\n"
    "    }\n"
    "    float sgs = simd_sum(gs); uint snp = simd_sum(np);\n"
    "    threadgroup float tg_g[8]; threadgroup uint tg_n[8];\n"
    "    if (sg_l == 0u) { tg_g[sg] = sgs; tg_n[sg] = snp; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float ag = 0.0f; uint an = 0u;\n"
    "        for (uint k = 0u; k < 8u; k++) { ag += tg_g[k]; an += tg_n[k]; }\n"
    "        part[tgid] = float2(ag, float(an));\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_final_delta_fin(device const float2 *part [[buffer(0)]],\n"
    "                                  device FrCntState *cs [[buffer(1)]],\n"
    "                                  device FrStat *st [[buffer(2)]],\n"
    "                                  constant FrCntP &p [[buffer(3)]],\n"
    "                                  uint sg_l [[thread_index_in_simdgroup]]) {\n"
    "    if (simd_broadcast(st_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
    "    float gs = 0.0f, np = 0.0f;\n"
    "    for (uint i = sg_l; i < p.n_tgs; i += 32u) { gs += part[i].x; np += part[i].y; }\n"
    "    gs = simd_sum(gs); np = simd_sum(np);\n"
    "    if (sg_l == 0u) {\n"
    "        if (!isfinite(gs)) { st_set(st, ST_NONFIN); return; }\n"
    "        uint an = uint(np + 0.5f);\n"
    "        if (p.is_load != 0u && an > 0u) cs->delta_cur = gs / float(an);\n"
    "        else if (p.is_load == 0u) cs->delta_cur = p.indentation;\n"
    "        atomic_store_explicit(&st->max_iters, cs->iters_used, memory_order_relaxed);\n"
    "        atomic_store_explicit(&st->aux_count, an, memory_order_relaxed);\n"
    "        st->aux_val = cs->delta_cur;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_cnt_final_gap(device const float *u_out [[buffer(0)]],\n"
    "                            device const float *gap0 [[buffer(1)]],\n"
    "                            device float *gap_out [[buffer(2)]],\n"
    "                            device const FrCntState *cs [[buffer(3)]],\n"
    "                            device FrStat *st [[buffer(4)]],\n"
    "                            constant FrCntP &p [[buffer(5)]],\n"
    "                            uint gid [[thread_position_in_grid]]) {\n"
    "    uint nn = p.nx * p.ny;\n"
    "    if (gid >= nn || st_has_err(st) || (p.mask & 1u) == 0u) return;\n"
    "    float gv = u_out[gid] + gap0[gid] - cs->delta_cur;\n"
    "    if (!isfinite(gv)) { st_set(st, ST_NONFIN); return; }\n"
    "    gap_out[gid] = gv;\n"
    "}\n"
    "\n"
    "// Subsurface stress kernels: forward Y FFT of p_hat, 6x Boussinesq transfer + inv Y FFT, VM & Tresca.\n"
    "kernel void k_cnt_sub_fwd_y(device float2 *pspec [[buffer(0)]],\n"
    "                            device FrStat *st [[buffer(1)]],\n"
    "                            constant FrCntP &p [[buffer(2)]],\n"
    "                            threadgroup float2 *s [[threadgroup(0)]],\n"
    "                            uint tgid [[threadgroup_position_in_grid]],\n"
    "                            uint tid [[thread_index_in_threadgroup]],\n"
    "                            uint nt [[threads_per_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u || tgid >= p.hx) return;\n"
    "    for (uint y = tid; y < p.ny; y += nt) s[y] = pspec[y * p.hx + tgid];\n"
    "    for (uint y = p.ny + tid; y < p.my; y += nt) s[y] = float2(0.0f, 0.0f);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft1d(s, p.my, p.log2_my, false, tid, nt);\n"
    "    for (uint y = tid; y < p.my; y += nt) pspec[y * p.hx + tgid] = s[y];\n"
    "}\n"
    "\n"
    "kernel void k_cnt_sub_col_inv(device const float2 *pspec [[buffer(0)]],\n"
    "                              device float2 *sspec [[buffer(1)]],\n"
    "                              device FrStat *st [[buffer(2)]],\n"
    "                              constant FrCntP &p [[buffer(3)]],\n"
    "                              constant uint &comp_id [[buffer(4)]],\n"
    "                              threadgroup float2 *s [[threadgroup(0)]],\n"
    "                              uint tgid [[threadgroup_position_in_grid]],\n"
    "                              uint tid [[thread_index_in_threadgroup]],\n"
    "                              uint nt [[threads_per_threadgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = st_has_err(st) ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u || tgid >= p.hx) return;\n"
    "    float dkx = (2.0f * PI_F) / (float(p.mx) * p.dx);\n"
    "    float dky = (2.0f * PI_F) / (float(p.my) * p.dy);\n"
    "    float kx = float(tgid) * dkx;\n"
    "    float z = p.z_sub;\n"
    "    for (uint y = tid; y < p.my; y += nt) {\n"
    "        int sy = (y <= p.ny) ? int(y) : (int(y) - int(p.my));\n"
    "        float ky = float(sy) * dky;\n"
    "        float k2 = kx * kx + ky * ky;\n"
    "        float k = sqrt(k2);\n"
    "        float ekz = exp(-k * z);\n"
    "        float hr = 0.0f, hi = 0.0f;\n"
    "        if (k2 == 0.0f) {\n"
    "            if (comp_id == 0u || comp_id == 1u) hr = -0.5f * (1.0f + 2.0f * p.nu);\n"
    "            else if (comp_id == 2u) hr = -1.0f;\n"
    "        } else {\n"
    "            float kz = k * z;\n"
    "            float kx2 = (kx * kx) / k2, ky2 = (ky * ky) / k2, kxy = (kx * ky) / k2;\n"
    "            if (comp_id == 0u) hr = -(kx2 * (1.0f - kz) + 2.0f * p.nu * ky2) * ekz;\n"
    "            else if (comp_id == 1u) hr = -(ky2 * (1.0f - kz) + 2.0f * p.nu * kx2) * ekz;\n"
    "            else if (comp_id == 2u) hr = -(1.0f + kz) * ekz;\n"
    "            else if (comp_id == 3u) hr = -kxy * (1.0f - 2.0f * p.nu - kz) * ekz;\n"
    "            else if (comp_id == 4u) hi = kx * z * ekz;\n"
    "            else hi = ky * z * ekz;\n"
    "        }\n"
    "        float2 ph = pspec[y * p.hx + tgid];\n"
    "        s[y] = float2(ph.x * hr - ph.y * hi, ph.x * hi + ph.y * hr);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    tg_fft1d(s, p.my, p.log2_my, true, tid, nt);\n"
    "    for (uint y = tid; y < p.ny; y += nt) sspec[y * p.hx + tgid] = s[y];\n"
    "}\n"
    "\n"
    "kernel void k_cnt_sub_vm_tau(device const float *s0 [[buffer(0)]],\n"
    "                             device const float *s1 [[buffer(1)]],\n"
    "                             device const float *s2 [[buffer(2)]],\n"
    "                             device const float *s3 [[buffer(3)]],\n"
    "                             device const float *s4 [[buffer(4)]],\n"
    "                             device const float *s5 [[buffer(5)]],\n"
    "                             device float *sub_out [[buffer(6)]],\n"
    "                             device FrStat *st [[buffer(7)]],\n"
    "                             constant FrCntP &p [[buffer(8)]],\n"
    "                             uint gid [[thread_position_in_grid]]) {\n"
    "    uint nn = p.nx * p.ny;\n"
    "    if (gid >= nn || st_has_err(st)) return;\n"
    "    float sxx = s0[gid], syy = s1[gid], szz = s2[gid];\n"
    "    float sxy = s3[gid], sxz = s4[gid], syz = s5[gid];\n"
    "    if (!isfinite(sxx) || !isfinite(syy) || !isfinite(szz) ||\n"
    "        !isfinite(sxy) || !isfinite(sxz) || !isfinite(syz)) { st_set(st, ST_NONFIN); return; }\n"
    "    float mx = max(max(fabs(sxx), fabs(syy)), max(fabs(szz), max(fabs(sxy), max(fabs(sxz), fabs(syz)))));\n"
    "    float vm = 0.0f, tau = 0.0f;\n"
    "    if (mx > 0.0f) {\n"
    "        float t00 = sxx / mx, t11 = syy / mx, t22 = szz / mx;\n"
    "        float t01 = sxy / mx, t02 = sxz / mx, t12 = syz / mx;\n"
    "        float dxy = t00 - t11, dyz = t11 - t22, dzx = t22 - t00;\n"
    "        float p1 = t01 * t01 + t02 * t02 + t12 * t12;\n"
    "        vm = mx * sqrt(0.5f * (dxy * dxy + dyz * dyz + dzx * dzx) + 3.0f * p1);\n"
    "        float q = (t00 + t11 + t22) * (1.0f / 3.0f);\n"
    "        float a00 = t00 - q, a11 = t11 - q, a22 = t22 - q;\n"
    "        float p2 = a00 * a00 + a11 * a11 + a22 * a22 + 2.0f * p1;\n"
    "        float pv = sqrt(p2 * (1.0f / 6.0f));\n"
    "        if (pv > 1e-30f) {\n"
    "            float b00 = a00 / pv, b11 = a11 / pv, b22 = a22 / pv;\n"
    "            float b01 = t01 / pv, b02 = t02 / pv, b12 = t12 / pv;\n"
    "            float det = b00 * (b11 * b22 - b12 * b12) -\n"
    "                        b01 * (b01 * b22 - b12 * b02) +\n"
    "                        b02 * (b01 * b12 - b11 * b02);\n"
    "            float r = clamp(0.5f * det, -1.0f, 1.0f);\n"
    "            float phi = acos(r) * (1.0f / 3.0f);\n"
    "            float e1 = q + 2.0f * pv * cos(phi);\n"
    "            float e3 = q + 2.0f * pv * cos(phi + 2.0943951023931953f);\n"
    "            float e2 = 3.0f * q - e1 - e3;\n"
    "            float emx = max(e1, max(e2, e3));\n"
    "            float emn = min(e1, min(e2, e3));\n"
    "            tau = mx * (0.5f * (emx - emn));\n"
    "        }\n"
    "    }\n"
    "    if (!isfinite(vm) || !isfinite(tau)) { st_set(st, ST_NONFIN); return; }\n"
    "    sub_out[2u * gid] = vm; sub_out[2u * gid + 1u] = tau;\n"
    "}\n";

// ---------------------------------------------------------------------------
// Metal Pipeline Cache, Scratch Pool, Love K_hat Cache & HETERO Calibration
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_SUMMARY_F32,
    K_PF_VAL,
    K_PF_ELEM_MAT,
    K_PF_DISP_INIT,
    K_PF_DISP_INIT_FIN,
    K_PF_DISP_KU,
    K_PF_DISP_ALPHA,
    K_PF_DISP_UPD,
    K_PF_DISP_BETA,
    K_PF_DISP_P,
    K_PF_HIST_RHS,
    K_PF_DMG_STEP1,
    K_PF_DMG_BETA,
    K_PF_DMG_UPD_P,
    K_PF_DMG_AP,
    K_PF_DMG_ALPHA,
    K_PF_DMG_UPD_D,
    K_PF_DMG_END,
    K_PF_FINALIZE,
    K_PD_VAL,
    K_PD_BOND_EVAL,
    K_PD_OSB_PASS1,
    K_PD_OSB_PASS2,
    K_PD_VERLET_H1,
    K_PD_VERLET_H2,
    K_JI_VAL_RINGS,
    K_JI_EVAL,
    K_JI_AUX,
    K_JI_EVAL_SH,
    K_FAT_VAL,
    K_FAT_EVAL,
    K_CZM_VAL,
    K_CZM_EVAL,
    K_CNT_VAL,
    K_CNT_INIT_FIN,
    K_CNT_INIT_P,
    K_CNT_FFT_FWD_X,
    K_CNT_TRANSPOSE_F2,
    K_CNT_FFT_COL_MUL,
    K_CNT_FFT_INV_X,
    K_CNT_GAP_SUM,
    K_CNT_DELTA,
    K_CNT_RES_G,
    K_CNT_THETA,
    K_CNT_UPD_T,
    K_CNT_RBAR_RED,
    K_CNT_RBAR_FIN,
    K_CNT_TAU_RED,
    K_CNT_TAU_FIN,
    K_CNT_UPD_P,
    K_CNT_PSCALE_FIN,
    K_CNT_APPLY_PU,
    K_CNT_FINAL_DELTA,
    K_CNT_FINAL_DELTA_FIN,
    K_CNT_FINAL_GAP,
    K_CNT_SUB_FWD_Y,
    K_CNT_SUB_COL_INV,
    K_CNT_SUB_VM_TAU,
    K_COUNT
};

static const char *const k_fr_fn_names[K_COUNT] = {
    "k_zero_u32",       "k_summary_f32",     "k_pf_val",
    "k_pf_elem_mat",    "k_pf_disp_init",    "k_pf_disp_init_fin",
    "k_pf_disp_ku",     "k_pf_disp_alpha",   "k_pf_disp_upd",
    "k_pf_disp_beta",   "k_pf_disp_p",       "k_pf_hist_rhs",
    "k_pf_dmg_step1",   "k_pf_dmg_beta",     "k_pf_dmg_upd_p",
    "k_pf_dmg_ap",      "k_pf_dmg_alpha",    "k_pf_dmg_upd_d",
    "k_pf_dmg_end",     "k_pf_finalize",     "k_pd_val",
    "k_pd_bond_eval",   "k_pd_osb_pass1",    "k_pd_osb_pass2",
    "k_pd_verlet_half1","k_pd_verlet_half2", "k_ji_val_rings",
    "k_ji_eval",        "k_ji_aux",          "k_ji_eval_sh",
    "k_fat_val",        "k_fat_eval",
    "k_czm_val",        "k_czm_eval",        "k_cnt_val",
    "k_cnt_init_fin",   "k_cnt_init_p",      "k_cnt_fft_fwd_x",
    "k_cnt_transpose_f2","k_cnt_fft_col_mul","k_cnt_fft_inv_x",   "k_cnt_gap_sum",
    "k_cnt_delta",      "k_cnt_res_g",       "k_cnt_theta",
    "k_cnt_upd_t",      "k_cnt_rbar_red",    "k_cnt_rbar_fin",
    "k_cnt_tau_red",    "k_cnt_tau_fin",     "k_cnt_upd_p",
    "k_cnt_pscale_fin", "k_cnt_apply_pu",    "k_cnt_final_delta",
    "k_cnt_final_delta_fin","k_cnt_final_gap","k_cnt_sub_fwd_y",
    "k_cnt_sub_col_inv","k_cnt_sub_vm_tau",
};

typedef struct fr_gpu_cache {
    uint64_t registry_id;
    id<MTLComputePipelineState> pso[K_COUNT];
    struct fr_gpu_cache *next;
} fr_gpu_cache;

static pthread_mutex_t g_fr_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static fr_gpu_cache *g_fr_cache_head = NULL;

static fr_gpu_cache *get_fr_gpu_cache(id<MTLDevice> dev, char *msg,
                                      size_t msg_sz)
{
    uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_fr_cache_lock);
    for (fr_gpu_cache *c = g_fr_cache_head; c != NULL; c = c->next) {
        if (c->registry_id == rid) {
            pthread_mutex_unlock(&g_fr_cache_lock);
            return c;
        }
    }
    pthread_mutex_unlock(&g_fr_cache_lock);

    @autoreleasepool {
        NSMutableString *src = [NSMutableString stringWithCapacity:96000u];
        [src appendString:[NSString stringWithUTF8String:k_fr_msl_part1]];
        [src appendString:@"\n"];
        [src appendString:[NSString stringWithUTF8String:k_fr_msl_part2]];
        [src appendString:@"\n"];
        [src appendString:[NSString stringWithUTF8String:k_fr_msl_part3]];
        [src appendString:@"\n"];
        [src appendString:[NSString stringWithUTF8String:k_fr_msl_part4]];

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
        fr_gpu_cache *nc = (fr_gpu_cache *)calloc(1u, sizeof(fr_gpu_cache));
        if (nc == NULL) {
            set_msg(msg, msg_sz, "out of memory");
            return NULL;
        }
        nc->registry_id = rid;
        for (int k = 0; k < K_COUNT; k++) {
            NSString *fn_name =
                [NSString stringWithUTF8String:k_fr_fn_names[k]];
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

        pthread_mutex_lock(&g_fr_cache_lock);
        for (fr_gpu_cache *c = g_fr_cache_head; c != NULL; c = c->next) {
            if (c->registry_id == rid) {
                pthread_mutex_unlock(&g_fr_cache_lock);
                for (int j = 0; j < K_COUNT; j++) nc->pso[j] = nil;
                free(nc);
                return c;
            }
        }
        nc->next = g_fr_cache_head;
        g_fr_cache_head = nc;
        pthread_mutex_unlock(&g_fr_cache_lock);
        return nc;
    }
}

static inline int pso_fits(const fr_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

static inline int pso_fits_sg32(const fr_gpu_cache *c, int k, uint32_t tg)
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
    SC_10,
    SC_11,
    SC_12,
    SC_13,
    SC_DUMMY,
    SC_PRIV_N
};
enum { SH_STAT = 0, SH_MTHETA, SH_N };

@interface BmFrScratch : NSObject {
@public
    id<MTLBuffer> _priv[SC_PRIV_N];
    id<MTLBuffer> _sh[SH_N];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmFrScratch
@end

typedef struct fr_need {
    size_t priv[SC_PRIV_N];
    size_t sh[SH_N];
} fr_need;

static int sc_prepare(BmFrScratch *sc, id<MTLDevice> dev, const fr_need *need)
{
    size_t tot = 0u;
    for (int i = 0; i < SC_PRIV_N; i++) {
        if (need->priv[i] > (size_t)UINT32_MAX) return 0;
        if (need->priv[i] > FR_SCRATCH_MAX_TOTAL - tot) return 0;
        tot += need->priv[i];
    }
    for (int i = 0; i < SH_N; i++) {
        if (need->sh[i] > (size_t)UINT32_MAX) return 0;
        if (need->sh[i] > FR_SCRATCH_MAX_TOTAL - tot) return 0;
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

@interface BmFrScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmFrScratch *> *_slots;
}
- (BmFrScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmFrScratch *)slot;
@end

@implementation BmFrScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [NSMutableArray arrayWithCapacity:FR_POOL_KEEP];
    }
    return self;
}
- (void)dealloc { pthread_mutex_destroy(&_lock); }
- (BmFrScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = 0u; i < _slots.count; i++) {
        BmFrScratch *s = _slots[i];
        if (s.doneEvent.signaledValue >= s.doneSig) {
            [_slots removeObjectAtIndex:i];
            pthread_mutex_unlock(&_lock);
            return s;
        }
    }
    pthread_mutex_unlock(&_lock);
    BmFrScratch *ns = [[BmFrScratch alloc] init];
    if (ns == nil) return nil;
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (ev == nil) return nil;
    ns.doneEvent = ev;
    ns.doneSig = 0ull;
    return ns;
}
- (void)recycle:(BmFrScratch *)slot
{
    if (slot == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < FR_POOL_KEEP) {
        [_slots addObject:slot];
    } else {
        for (NSUInteger i = 0u; i < _slots.count; i++) {
            BmFrScratch *s = _slots[i];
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
    FROP_PD = 0,
    FROP_JI = 1,
    FROP_FAT = 2,
    FROP_CZM = 3,
    FROP_COUNT = 4
};

#define FR_HETERO_SLOTS 8u
#define FR_KHAT_SLOTS 4u

typedef struct fr_hetero_track {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double frac;
} fr_hetero_track;

typedef struct fr_khat_entry {
    uint32_t nx, ny;
    uint32_t dx_bits, dy_bits, es_bits;
    id<MTLBuffer> buf;
} fr_khat_entry;

struct bm_gpu_fracture {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    fr_gpu_cache *cache;
    BmFrScratchPool *pool;
    bm_fracture_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    fr_hetero_track tracks[FROP_COUNT][FR_HETERO_SLOTS];
    uint32_t next_evict[FROP_COUNT];
    fr_khat_entry khat_cache[FR_KHAT_SLOTS];
    uint32_t khat_evict;
};

static pthread_mutex_t g_fracture_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static fr_gpu_cache *lazy_cache_build(bm_gpu_fracture *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    fr_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_fracture_build_lock);
    if (c->cache == NULL) {
        fr_gpu_cache *built = get_fr_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    fr_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_fracture_build_lock);
    return out;
}

static fr_gpu_cache *lazy_cache_get(const bm_gpu_fracture *ctx_in)
{
    return lazy_cache_build((bm_gpu_fracture *)ctx_in, NULL, 0u);
}

static inline uint32_t f32_bits(float x)
{
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof u);
    return u;
}

static id<MTLBuffer> get_or_build_khat(bm_gpu_fracture *ctx, uint32_t nx,
                                       uint32_t ny, float dx, float dy,
                                       float e_star)
{
    uint32_t dxb = f32_bits(dx), dyb = f32_bits(dy), esb = f32_bits(e_star);
    pthread_mutex_lock(&ctx->cal_lock);
    for (uint32_t i = 0u; i < FR_KHAT_SLOTS; i++) {
        fr_khat_entry *e = &ctx->khat_cache[i];
        if (e->buf != nil && e->nx == nx && e->ny == ny && e->dx_bits == dxb &&
            e->dy_bits == dyb && e->es_bits == esb) {
            id<MTLBuffer> found = e->buf;
            pthread_mutex_unlock(&ctx->cal_lock);
            return found;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);

    size_t my = (size_t)2u * ny, hx = (size_t)nx + 1u;
    size_t elems = my * hx;
    size_t bytes = elems * sizeof(float);
    float *tmp = (float *)malloc(bytes);
    if (tmp == NULL) return nil;
    if (!bm_fracture_build_love_khat(nx, ny, dx, dy, e_star, tmp)) {
        free(tmp);
        return nil;
    }
    id<MTLBuffer> nb = [ctx->dev newBufferWithLength:(bytes < 64u ? 64u : bytes)
                                            options:MTLResourceStorageModeShared];
    if (nb == nil) { free(tmp); return nil; }
    // Transpose [my, hx] -> [hx, my] for 100% coalesced GPU column multiply.
    float *dst = (float *)nb.contents;
    for (size_t y = 0u; y < my; y++) {
        for (size_t x = 0u; x < hx; x++) {
            dst[x * my + y] = tmp[y * hx + x];
        }
    }
    free(tmp);

    pthread_mutex_lock(&ctx->cal_lock);
    for (uint32_t i = 0u; i < FR_KHAT_SLOTS; i++) {
        fr_khat_entry *e = &ctx->khat_cache[i];
        if (e->buf != nil && e->nx == nx && e->ny == ny && e->dx_bits == dxb &&
            e->dy_bits == dyb && e->es_bits == esb) {
            id<MTLBuffer> found = e->buf;
            pthread_mutex_unlock(&ctx->cal_lock);
            return found;
        }
    }
    uint32_t slot = ctx->khat_evict % FR_KHAT_SLOTS;
    ctx->khat_evict = slot + 1u;
    ctx->khat_cache[slot].nx = nx;
    ctx->khat_cache[slot].ny = ny;
    ctx->khat_cache[slot].dx_bits = dxb;
    ctx->khat_cache[slot].dy_bits = dyb;
    ctx->khat_cache[slot].es_bits = esb;
    ctx->khat_cache[slot].buf = nb;
    pthread_mutex_unlock(&ctx->cal_lock);
    return nb;
}

static inline uint64_t fr_shape_key(uint32_t op, uint64_t a, uint64_t b,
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

static fr_hetero_track *hetero_find_locked(bm_gpu_fracture *ctx, uint32_t op,
                                           uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < FR_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % FR_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    fr_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

static double hetero_choose_frac(bm_gpu_fracture *ctx, uint32_t op,
                                 uint64_t key, double init_frac,
                                 int *is_probe_out, int *force_int_out)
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
    fr_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    double f = tr->frac;
    if (tr->calls == 0u) {
        *is_probe_out = 1;
        *force_int_out = 1;
        f = init_frac;
    } else if (tr->calls == 1u) {
        // Keep >= 65% on GPU while ramping Apple G16 DVFS + measuring warm CPU rate
        *is_probe_out = 1;
        *force_int_out = 1;
        f = init_frac >= 0.65 ? init_frac : 0.65;
    } else if (tr->calls == 2u && (f >= 0.25 || tr->gpu_alone_ns <= 0.0)) {
        *is_probe_out = 2;
        f = 1.0;
    } else if (tr->calls == 3u && f > 0.0 && f < 1.0) {
        *is_probe_out = 1;
    } else if (tr->calls == 4u && tr->gpu_alone_ns > 0.0 &&
               tr->gpu_alone_ns < 2000000.0 &&
               tr->cpu_rate >= 2.0 * tr->gpu_rate && f <= 0.35) {
        *is_probe_out = 2;
        f = 0.0;
    } else if (tr->recal != 0u) {
        *is_probe_out = 1;
        *force_int_out = 1;
        if (f <= 0.0) f = FR_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = init_frac;
    } else if (tr->calls == FR_HETERO_ALONE_TICK && f >= 0.65 && f < 1.0) {
        *is_probe_out = 2;
        f = 1.0;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_fracture *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac,
                          int gpu_shadowed)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    fr_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    tr->calls++;
    tr->recal = ((tr->calls & (FR_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;
    if (tr->calls == 1u) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }

    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            tr->gpu_rate = (tr->calls <= FR_HETERO_CAL_CALLS ||
                            tr->gpu_rate <= 0.0)
                               ? r
                               : (1.0 - FR_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     FR_HETERO_RATE_ALPHA * r;
            if (tr->cpu_rate > 0.0 && tr->calls <= FR_HETERO_CAL_CALLS) {
                double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
                if (nf < FR_HETERO_MIN_FRAC) nf = 0.0;
                else if (nf > FR_HETERO_MAX_FRAC) nf = 1.0;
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
            tr->cpu_rate = (tr->calls <= FR_HETERO_CAL_CALLS ||
                            tr->cpu_rate <= 0.0)
                               ? r
                               : (1.0 - FR_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     FR_HETERO_RATE_ALPHA * r;
            if (tr->gpu_alone_ns > 0.0 &&
                tr->cpu_alone_ns < tr->gpu_alone_ns * 0.90 &&
                tr->cpu_rate >= 2.0 * tr->gpu_rate) {
                tr->frac = 0.0;
            } else if (tr->gpu_rate > 0.0 && tr->calls <= FR_HETERO_CAL_CALLS) {
                double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
                if (nf < FR_HETERO_MIN_FRAC) nf = 0.0;
                else if (nf > FR_HETERO_MAX_FRAC) nf = 1.0;
                tr->frac = nf;
            }
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    if (g_items > 0u && c_items > 0u && g_ns > 0.0 && c_ns > 0.0) {
        double gr = (double)g_items / g_ns;
        double cr = (double)c_items / c_ns;
        int gpu_dvfs_up = 0;
        if (!gpu_shadowed) {
            if (tr->gpu_rate > 0.0 && gr > tr->gpu_rate * FR_HETERO_SNAP_RATIO) {
                gpu_dvfs_up = 1;
                tr->gpu_alone_ns = 0.0;
            }
            if (tr->gpu_rate <= 0.0 || tr->calls <= FR_HETERO_CAL_CALLS ||
                gr > tr->gpu_rate * FR_HETERO_SNAP_RATIO ||
                tr->gpu_rate > gr * FR_HETERO_SNAP_RATIO) {
                tr->gpu_rate = gr;
            } else {
                tr->gpu_rate = (1.0 - FR_HETERO_RATE_ALPHA) * tr->gpu_rate +
                               FR_HETERO_RATE_ALPHA * gr;
            }
        } else {
            double gr_lb = ((double)g_items / c_ns) * 1.25;
            if (gr_lb > tr->gpu_rate) tr->gpu_rate = gr_lb;
        }
        if (tr->cpu_rate <= 0.0 || tr->calls <= FR_HETERO_CAL_CALLS ||
            cr > tr->cpu_rate * FR_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * FR_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - FR_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           FR_HETERO_RATE_ALPHA * cr;
        }
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (tr->gpu_alone_ns > 0.0 && wall_ns > tr->gpu_alone_ns * 1.05 &&
            (tr->cpu_alone_ns <= 0.0 || tr->gpu_alone_ns <= tr->cpu_alone_ns) &&
            tr->calls >= 4u && nf >= 0.55) {
            nf = 1.0;
        } else if (tr->cpu_alone_ns > 0.0 &&
                   wall_ns > tr->cpu_alone_ns * 1.05 && tr->calls >= 4u &&
                   nf <= 0.35) {
            nf = 0.0;
        } else {
            if (nf < FR_HETERO_MIN_FRAC) nf = 0.0;
            else if (nf > FR_HETERO_MAX_FRAC) nf = 1.0;
        }
        if (gpu_dvfs_up || fabs(nf - tr->frac) >= FR_HETERO_HYSTERESIS ||
            tr->calls <= FR_HETERO_CAL_CALLS || nf == 0.0 || nf == 1.0) {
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

bm_status bm_gpu_fracture_create(void *device, void *queue,
                                 bm_fracture_mode mode, bm_gpu_fracture **out,
                                 char *message, size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid fracture create argument");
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
    BmFrScratchPool *pool = [[BmFrScratchPool alloc] init];
    if (pool == nil) {
        set_msg(message, message_size, "failed to allocate scratch pool");
        return BM_ERR_MEMORY;
    }
    bm_gpu_fracture *ctx =
        (bm_gpu_fracture *)calloc(1u, sizeof(bm_gpu_fracture));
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
    if (mode != BM_FRACTURE_CPU && mode != BM_FRACTURE_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_fracture_free(ctx);
        return BM_ERR_METAL;
    }
    *out = ctx;
    return BM_OK;
}

void bm_gpu_fracture_free(bm_gpu_fracture *ctx)
{
    if (ctx == NULL) return;
    pthread_mutex_destroy(&ctx->cal_lock);
    for (uint32_t i = 0u; i < FR_KHAT_SLOTS; i++) ctx->khat_cache[i].buf = nil;
    ctx->pool = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    free(ctx);
}

bm_status bm_gpu_fracture_set_split(bm_gpu_fracture *ctx, float gpu_frac)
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
// Pillar 1 Public GPU API: phasefield (Single-CB 2D Miehe Phase-Field)
// ---------------------------------------------------------------------------

static bm_status pf_validate_bufs(
    id<MTLDevice> dev, bm_fracture_buf bc_mask_in, bm_fracture_buf force_in,
    bm_fracture_buf u_io, bm_fracture_buf d_io, bm_fracture_buf h_io,
    bm_fracture_buf stress_out, bm_fracture_buf summary,
    const bm_fracture_phasefield_params *params, int *any_priv_out)
{
    size_t nn = (size_t)params->nx * params->ny;
    id<MTLBuffer> b_bc = (__bridge id<MTLBuffer>)bc_mask_in.buf;
    id<MTLBuffer> b_fo = (__bridge id<MTLBuffer>)force_in.buf;
    id<MTLBuffer> b_u  = (__bridge id<MTLBuffer>)u_io.buf;
    id<MTLBuffer> b_d  = (__bridge id<MTLBuffer>)d_io.buf;
    id<MTLBuffer> b_h  = (__bridge id<MTLBuffer>)h_io.buf;
    id<MTLBuffer> b_st = (__bridge id<MTLBuffer>)stress_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_bc, bc_mask_in.off, nn * 4u) ||
        !check_range(dev, b_u, u_io.off, nn * 8u) ||
        !check_range(dev, b_d, d_io.off, nn * 4u) ||
        !check_range(dev, b_h, h_io.off, nn * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_fo != nil && !check_range(dev, b_fo, force_in.off, nn * 8u)) {
        return BM_ERR_ARG;
    }
    if (b_st != nil && !check_range(dev, b_st, stress_out.off, nn * 16u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, FR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const fr_mtl_range outs[] = {
        {b_u, u_io.off, nn * 8u},
        {b_d, d_io.off, nn * 4u},
        {b_h, h_io.off, nn * 4u},
        {b_st, stress_out.off, b_st != nil ? nn * 16u : 0u},
        {b_sm, summary.off, b_sm != nil ? FR_SUM_BYTES : 0u},
    };
    const fr_mtl_range ins[] = {
        {b_bc, bc_mask_in.off, nn * 4u},
        {b_fo, force_in.off, b_fo != nil ? nn * 8u : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_bc) || is_private_buf(b_fo) ||
                        is_private_buf(b_u) || is_private_buf(b_d) ||
                        is_private_buf(b_h) || is_private_buf(b_st) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status pf_encode_core(
    bm_gpu_fracture *ctx, id<MTLCommandBuffer> cb, BmFrScratch *sc,
    bm_fracture_buf bc_mask_in, bm_fracture_buf force_in, bm_fracture_buf u_io,
    bm_fracture_buf d_io, bm_fracture_buf h_io, bm_fracture_buf stress_out,
    bm_fracture_buf summary, const bm_fracture_phasefield_params *params,
    int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t nx = params->nx, ny = params->ny;
    uint32_t ex_n = nx - 1u, ey_n = ny - 1u;
    size_t nn = (size_t)nx * ny;
    size_t ne = (size_t)ex_n * ey_n;
    uint32_t gx = div_up(nx, 16u), gy = div_up(ny, 16u);
    uint32_t n_tgs_2d = gx * gy;
    uint32_t n_tgs_1d2 = div_up((uint32_t)(nn * 2u), 256u);
    uint32_t max_part = n_tgs_2d > n_tgs_1d2 ? n_tgs_2d : n_tgs_1d2;

    fr_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = ne * 32u;        // em [ne * 8 floats]
    need.priv[SC_1] = nn * 8u;         // r_v
    need.priv[SC_2] = nn * 8u;         // z_v
    need.priv[SC_3] = nn * 8u;         // p_v
    need.priv[SC_4] = nn * 8u;         // ap_v
    need.priv[SC_5] = nn * 8u;         // diag_v
    need.priv[SC_6] = nn * 4u;         // d_old
    need.priv[SC_7] = nn * 4u;         // d_rhs
    need.priv[SC_8] = nn * 4u;         // act
    need.priv[SC_9] = (size_t)max_part * 16u; // partials (up to float4)
    need.priv[SC_10] = sizeof(FrPfStateHost);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(FrStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const fr_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, 32u) || !pso_fits(c, K_PF_VAL, 256u) ||
        !pso_fits(c, K_PF_ELEM_MAT, 256u) ||
        !pso_fits(c, K_PF_DISP_INIT, 256u) ||
        !pso_fits_sg32(c, K_PF_DISP_INIT_FIN, 32u) ||
        !pso_fits(c, K_PF_DISP_KU, 256u) ||
        !pso_fits_sg32(c, K_PF_DISP_ALPHA, 32u) ||
        !pso_fits(c, K_PF_DISP_UPD, 256u) ||
        !pso_fits_sg32(c, K_PF_DISP_BETA, 32u) ||
        !pso_fits(c, K_PF_DISP_P, 256u) ||
        !pso_fits(c, K_PF_HIST_RHS, 256u) ||
        !pso_fits(c, K_PF_DMG_STEP1, 256u) ||
        !pso_fits_sg32(c, K_PF_DMG_BETA, 32u) ||
        !pso_fits(c, K_PF_DMG_UPD_P, 256u) ||
        !pso_fits(c, K_PF_DMG_AP, 256u) ||
        !pso_fits_sg32(c, K_PF_DMG_ALPHA, 32u) ||
        !pso_fits(c, K_PF_DMG_UPD_D, 256u) ||
        !pso_fits(c, K_PF_DMG_END, 32u) ||
        !pso_fits(c, K_PF_FINALIZE, 256u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> em_buf = sc->_priv[SC_0];
    id<MTLBuffer> r_buf = sc->_priv[SC_1];
    id<MTLBuffer> z_buf = sc->_priv[SC_2];
    id<MTLBuffer> p_buf = sc->_priv[SC_3];
    id<MTLBuffer> ap_buf = sc->_priv[SC_4];
    id<MTLBuffer> diag_buf = sc->_priv[SC_5];
    id<MTLBuffer> dold_buf = sc->_priv[SC_6];
    id<MTLBuffer> drhs_buf = sc->_priv[SC_7];
    id<MTLBuffer> act_buf = sc->_priv[SC_8];
    id<MTLBuffer> part_buf = sc->_priv[SC_9];
    id<MTLBuffer> ps_buf = sc->_priv[SC_10];

    uint32_t zcnt = (uint32_t)(sizeof(FrStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    uint32_t pscnt = (uint32_t)(sizeof(FrPfStateHost) / sizeof(uint32_t));
    [enc setBuffer:ps_buf offset:0 atIndex:0];
    [enc setBytes:&pscnt length:sizeof pscnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    float nu = params->poisson;
    float mu = params->young_mod / (2.0f * (1.0f + nu));
    float lam = (params->flags & BM_FRACTURE_PF_FLAG_PLANE_STRESS)
                    ? (params->young_mod * nu) / (1.0f - nu * nu)
                    : (params->young_mod * nu) /
                          ((1.0f + nu) * (1.0f - 2.0f * nu));
    uint32_t is_at1 = (params->model == BM_FRACTURE_PF_AT1) ? 1u : 0u;
    FrPfP pp;
    memset(&pp, 0, sizeof pp);
    pp.nx = nx; pp.ny = ny; pp.ex_n = ex_n; pp.ey_n = ey_n;
    pp.n_tgs = n_tgs_2d;
    pp.mask = (force_in.buf != NULL ? 1u : 0u) |
              (stress_out.buf != NULL ? 2u : 0u) |
              (want_diag ? 4u : 0u);
    pp.is_at1 = is_at1;
    pp.fixed_it = (params->flags & BM_FRACTURE_PF_FLAG_FIXED_ITERS) ? 1u : 0u;
    pp.dx = params->dx; pp.dy = params->dy;
    pp.area = params->dx * params->dy;
    pp.ryx = params->dy / params->dx;
    pp.rxy = params->dx / params->dy;
    pp.lam = lam; pp.mu = mu; pp.k_res = params->k_res;
    pp.c_mass = is_at1 ? 0.0f : (params->gc / params->l0);
    pp.c_lap = is_at1 ? (0.75f * params->gc * params->l0)
                      : (params->gc * params->l0);
    pp.at1_thr = is_at1 ? (0.375f * params->gc / params->l0) : 0.0f;
    pp.tol = params->tol > 0.0f ? params->tol : 1e-5f;
    pp.l0 = params->l0;

    id<MTLBuffer> b_bc = (__bridge id<MTLBuffer>)bc_mask_in.buf;
    id<MTLBuffer> b_fo = force_in.buf ? (__bridge id<MTLBuffer>)force_in.buf : dummy;
    size_t off_fo = force_in.buf ? force_in.off : 0u;
    id<MTLBuffer> b_u  = (__bridge id<MTLBuffer>)u_io.buf;
    id<MTLBuffer> b_d  = (__bridge id<MTLBuffer>)d_io.buf;
    id<MTLBuffer> b_h  = (__bridge id<MTLBuffer>)h_io.buf;
    id<MTLBuffer> b_st = stress_out.buf ? (__bridge id<MTLBuffer>)stress_out.buf : dummy;
    size_t off_st = stress_out.buf ? stress_out.off : 0u;

    MTLSize tg1d = MTLSizeMake(256u, 1u, 1u);
    MTLSize tg2d = MTLSizeMake(16u, 16u, 1u);
    MTLSize tg32 = MTLSizeMake(32u, 1u, 1u);
    MTLSize g_nn = MTLSizeMake(div_up((uint32_t)nn, 256u), 1u, 1u);
    MTLSize g_nn2 = MTLSizeMake(n_tgs_1d2, 1u, 1u);
    MTLSize g_2d = MTLSizeMake(gx, gy, 1u);
    MTLSize g_el = MTLSizeMake(div_up(ex_n, 16u), div_up(ey_n, 16u), 1u);
    MTLSize g_one = MTLSizeMake(1u, 1u, 1u);

    [enc setComputePipelineState:c->pso[K_PF_VAL]];
    [enc setBuffer:b_bc offset:bc_mask_in.off atIndex:0];
    [enc setBuffer:b_fo offset:off_fo atIndex:1];
    [enc setBuffer:b_u offset:u_io.off atIndex:2];
    [enc setBuffer:b_d offset:d_io.off atIndex:3];
    [enc setBuffer:b_h offset:h_io.off atIndex:4];
    [enc setBuffer:stat_buf offset:0 atIndex:5];
    [enc setBytes:&pp length:sizeof pp atIndex:6];
    [enc dispatchThreadgroups:g_nn threadsPerThreadgroup:tg1d];

    for (uint32_t stag = 0u; stag < params->n_stagger; stag++) {
        // 1. Element Miehe split
        [enc setComputePipelineState:c->pso[K_PF_ELEM_MAT]];
        [enc setBuffer:b_u offset:u_io.off atIndex:0];
        [enc setBuffer:b_d offset:d_io.off atIndex:1];
        [enc setBuffer:em_buf offset:0 atIndex:2];
        [enc setBuffer:stat_buf offset:0 atIndex:3];
        [enc setBytes:&pp length:sizeof pp atIndex:4];
        [enc dispatchThreadgroups:g_el threadsPerThreadgroup:tg2d];

        // 2. Displacement PCG init
        [enc setComputePipelineState:c->pso[K_PF_DISP_INIT]];
        [enc setBuffer:em_buf offset:0 atIndex:0];
        [enc setBuffer:b_bc offset:bc_mask_in.off atIndex:1];
        [enc setBuffer:b_fo offset:off_fo atIndex:2];
        [enc setBuffer:b_u offset:u_io.off atIndex:3];
        [enc setBuffer:r_buf offset:0 atIndex:4];
        [enc setBuffer:z_buf offset:0 atIndex:5];
        [enc setBuffer:p_buf offset:0 atIndex:6];
        [enc setBuffer:diag_buf offset:0 atIndex:7];
        [enc setBuffer:part_buf offset:0 atIndex:8];
        [enc setBuffer:stat_buf offset:0 atIndex:9];
        [enc setBytes:&pp length:sizeof pp atIndex:10];
        [enc dispatchThreadgroups:g_2d threadsPerThreadgroup:tg2d];

        [enc setComputePipelineState:c->pso[K_PF_DISP_INIT_FIN]];
        [enc setBuffer:part_buf offset:0 atIndex:0];
        [enc setBuffer:ps_buf offset:0 atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&pp length:sizeof pp atIndex:3];
        [enc dispatchThreadgroups:g_one threadsPerThreadgroup:tg32];

        for (uint32_t it = 0u; it < params->disp_iters; it++) {
            [enc setComputePipelineState:c->pso[K_PF_DISP_KU]];
            [enc setBuffer:em_buf offset:0 atIndex:0];
            [enc setBuffer:b_bc offset:bc_mask_in.off atIndex:1];
            [enc setBuffer:p_buf offset:0 atIndex:2];
            [enc setBuffer:ap_buf offset:0 atIndex:3];
            [enc setBuffer:part_buf offset:0 atIndex:4];
            [enc setBuffer:ps_buf offset:0 atIndex:5];
            [enc setBuffer:stat_buf offset:0 atIndex:6];
            [enc setBytes:&pp length:sizeof pp atIndex:7];
            [enc dispatchThreadgroups:g_2d threadsPerThreadgroup:tg2d];

            [enc setComputePipelineState:c->pso[K_PF_DISP_ALPHA]];
            [enc setBuffer:part_buf offset:0 atIndex:0];
            [enc setBuffer:ps_buf offset:0 atIndex:1];
            [enc setBuffer:stat_buf offset:0 atIndex:2];
            [enc setBytes:&pp length:sizeof pp atIndex:3];
            [enc dispatchThreadgroups:g_one threadsPerThreadgroup:tg32];

            [enc setComputePipelineState:c->pso[K_PF_DISP_UPD]];
            [enc setBuffer:b_u offset:u_io.off atIndex:0];
            [enc setBuffer:r_buf offset:0 atIndex:1];
            [enc setBuffer:z_buf offset:0 atIndex:2];
            [enc setBuffer:p_buf offset:0 atIndex:3];
            [enc setBuffer:ap_buf offset:0 atIndex:4];
            [enc setBuffer:diag_buf offset:0 atIndex:5];
            [enc setBuffer:part_buf offset:0 atIndex:6];
            [enc setBuffer:ps_buf offset:0 atIndex:7];
            [enc setBuffer:stat_buf offset:0 atIndex:8];
            [enc setBytes:&pp length:sizeof pp atIndex:9];
            [enc dispatchThreadgroups:g_nn2 threadsPerThreadgroup:tg1d];

            [enc setComputePipelineState:c->pso[K_PF_DISP_BETA]];
            [enc setBuffer:part_buf offset:0 atIndex:0];
            [enc setBuffer:ps_buf offset:0 atIndex:1];
            [enc setBuffer:stat_buf offset:0 atIndex:2];
            [enc setBytes:&n_tgs_1d2 length:sizeof n_tgs_1d2 atIndex:3];
            [enc setBytes:&pp length:sizeof pp atIndex:4];
            [enc dispatchThreadgroups:g_one threadsPerThreadgroup:tg32];

            [enc setComputePipelineState:c->pso[K_PF_DISP_P]];
            [enc setBuffer:p_buf offset:0 atIndex:0];
            [enc setBuffer:z_buf offset:0 atIndex:1];
            [enc setBuffer:ps_buf offset:0 atIndex:2];
            [enc setBuffer:stat_buf offset:0 atIndex:3];
            [enc setBytes:&pp length:sizeof pp atIndex:4];
            [enc dispatchThreadgroups:g_nn2 threadsPerThreadgroup:tg1d];
        }

        // 3. Re-evaluate psi+ from updated u and update monotonic history H
        [enc setComputePipelineState:c->pso[K_PF_ELEM_MAT]];
        [enc setBuffer:b_u offset:u_io.off atIndex:0];
        [enc setBuffer:b_d offset:d_io.off atIndex:1];
        [enc setBuffer:em_buf offset:0 atIndex:2];
        [enc setBuffer:stat_buf offset:0 atIndex:3];
        [enc setBytes:&pp length:sizeof pp atIndex:4];
        [enc dispatchThreadgroups:g_el threadsPerThreadgroup:tg2d];

        [enc setComputePipelineState:c->pso[K_PF_HIST_RHS]];
        [enc setBuffer:em_buf offset:0 atIndex:0];
        [enc setBuffer:b_bc offset:bc_mask_in.off atIndex:1];
        [enc setBuffer:b_d offset:d_io.off atIndex:2];
        [enc setBuffer:b_h offset:h_io.off atIndex:3];
        [enc setBuffer:dold_buf offset:0 atIndex:4];
        [enc setBuffer:drhs_buf offset:0 atIndex:5];
        [enc setBuffer:act_buf offset:0 atIndex:6];
        [enc setBuffer:p_buf offset:0 atIndex:7];
        [enc setBuffer:ps_buf offset:0 atIndex:8];
        [enc setBuffer:stat_buf offset:0 atIndex:9];
        [enc setBytes:&pp length:sizeof pp atIndex:10];
        [enc dispatchThreadgroups:g_2d threadsPerThreadgroup:tg2d];

        // 4. Damage Helmholtz / AT1 box-projected PCG
        for (uint32_t it = 0u; it < params->dmg_iters; it++) {
            uint32_t is_first = (it == 0u) ? 1u : 0u;
            [enc setComputePipelineState:c->pso[K_PF_DMG_STEP1]];
            [enc setBuffer:b_h offset:h_io.off atIndex:0];
            [enc setBuffer:b_bc offset:bc_mask_in.off atIndex:1];
            [enc setBuffer:b_d offset:d_io.off atIndex:2];
            [enc setBuffer:dold_buf offset:0 atIndex:3];
            [enc setBuffer:drhs_buf offset:0 atIndex:4];
            [enc setBuffer:act_buf offset:0 atIndex:5];
            [enc setBuffer:z_buf offset:0 atIndex:6];
            [enc setBuffer:r_buf offset:0 atIndex:7];
            [enc setBuffer:part_buf offset:0 atIndex:8];
            [enc setBuffer:ps_buf offset:0 atIndex:9];
            [enc setBuffer:stat_buf offset:0 atIndex:10];
            [enc setBytes:&pp length:sizeof pp atIndex:11];
            [enc setBytes:&is_first length:sizeof is_first atIndex:12];
            [enc dispatchThreadgroups:g_2d threadsPerThreadgroup:tg2d];

            [enc setComputePipelineState:c->pso[K_PF_DMG_BETA]];
            [enc setBuffer:part_buf offset:0 atIndex:0];
            [enc setBuffer:ps_buf offset:0 atIndex:1];
            [enc setBuffer:stat_buf offset:0 atIndex:2];
            [enc setBytes:&pp length:sizeof pp atIndex:3];
            [enc setBytes:&is_first length:sizeof is_first atIndex:4];
            [enc dispatchThreadgroups:g_one threadsPerThreadgroup:tg32];

            [enc setComputePipelineState:c->pso[K_PF_DMG_UPD_P]];
            [enc setBuffer:b_bc offset:bc_mask_in.off atIndex:0];
            [enc setBuffer:act_buf offset:0 atIndex:1];
            [enc setBuffer:z_buf offset:0 atIndex:2];
            [enc setBuffer:p_buf offset:0 atIndex:3];
            [enc setBuffer:ps_buf offset:0 atIndex:4];
            [enc setBuffer:stat_buf offset:0 atIndex:5];
            [enc setBytes:&pp length:sizeof pp atIndex:6];
            [enc dispatchThreadgroups:g_nn threadsPerThreadgroup:tg1d];

            [enc setComputePipelineState:c->pso[K_PF_DMG_AP]];
            [enc setBuffer:b_h offset:h_io.off atIndex:0];
            [enc setBuffer:b_bc offset:bc_mask_in.off atIndex:1];
            [enc setBuffer:p_buf offset:0 atIndex:2];
            [enc setBuffer:r_buf offset:0 atIndex:3];
            [enc setBuffer:part_buf offset:0 atIndex:4];
            [enc setBuffer:ps_buf offset:0 atIndex:5];
            [enc setBuffer:stat_buf offset:0 atIndex:6];
            [enc setBytes:&pp length:sizeof pp atIndex:7];
            [enc dispatchThreadgroups:g_2d threadsPerThreadgroup:tg2d];

            [enc setComputePipelineState:c->pso[K_PF_DMG_ALPHA]];
            [enc setBuffer:part_buf offset:0 atIndex:0];
            [enc setBuffer:ps_buf offset:0 atIndex:1];
            [enc setBuffer:stat_buf offset:0 atIndex:2];
            [enc setBytes:&pp length:sizeof pp atIndex:3];
            [enc dispatchThreadgroups:g_one threadsPerThreadgroup:tg32];

            [enc setComputePipelineState:c->pso[K_PF_DMG_UPD_D]];
            [enc setBuffer:b_bc offset:bc_mask_in.off atIndex:0];
            [enc setBuffer:dold_buf offset:0 atIndex:1];
            [enc setBuffer:p_buf offset:0 atIndex:2];
            [enc setBuffer:b_d offset:d_io.off atIndex:3];
            [enc setBuffer:ps_buf offset:0 atIndex:4];
            [enc setBuffer:stat_buf offset:0 atIndex:5];
            [enc setBytes:&pp length:sizeof pp atIndex:6];
            [enc dispatchThreadgroups:g_nn threadsPerThreadgroup:tg1d];

            [enc setComputePipelineState:c->pso[K_PF_DMG_END]];
            [enc setBuffer:ps_buf offset:0 atIndex:0];
            [enc setBuffer:stat_buf offset:0 atIndex:1];
            [enc dispatchThreadgroups:g_one threadsPerThreadgroup:tg32];
        }
    }

    // Final consistent element matrix & stress / surface energy
    [enc setComputePipelineState:c->pso[K_PF_ELEM_MAT]];
    [enc setBuffer:b_u offset:u_io.off atIndex:0];
    [enc setBuffer:b_d offset:d_io.off atIndex:1];
    [enc setBuffer:em_buf offset:0 atIndex:2];
    [enc setBuffer:stat_buf offset:0 atIndex:3];
    [enc setBytes:&pp length:sizeof pp atIndex:4];
    [enc dispatchThreadgroups:g_el threadsPerThreadgroup:tg2d];

    [enc setComputePipelineState:c->pso[K_PF_FINALIZE]];
    [enc setBuffer:b_u offset:u_io.off atIndex:0];
    [enc setBuffer:b_d offset:d_io.off atIndex:1];
    [enc setBuffer:em_buf offset:0 atIndex:2];
    [enc setBuffer:b_st offset:off_st atIndex:3];
    [enc setBuffer:ps_buf offset:0 atIndex:4];
    [enc setBuffer:stat_buf offset:0 atIndex:5];
    [enc setBytes:&pp length:sizeof pp atIndex:6];
    [enc dispatchThreadgroups:g_2d threadsPerThreadgroup:tg2d];

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)nn, 1u, (uint32_t)nn,
                           (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:b_d offset:d_io.off atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:g_one threadsPerThreadgroup:tg1d];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_fracture_phasefield_f32_encode(
    bm_gpu_fracture *ctx, void *cb_ptr, bm_fracture_buf bc_mask_in,
    bm_fracture_buf force_in, bm_fracture_buf u_io, bm_fracture_buf d_io,
    bm_fracture_buf h_io, bm_fracture_buf stress_out, bm_fracture_buf summary,
    const bm_fracture_phasefield_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_fracture_phasefield_params_check(params);
    if (st != BM_OK) return st;
    st = pf_validate_bufs(ctx->dev, bc_mask_in, force_in, u_io, d_io, h_io,
                          stress_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmFrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = pf_encode_core(ctx, cb, sc, bc_mask_in, force_in, u_io, d_io, h_io,
                        stress_out, summary, params, 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_fracture_phasefield_f32(
    bm_gpu_fracture *ctx, bm_fracture_buf bc_mask_in, bm_fracture_buf force_in,
    bm_fracture_buf u_io, bm_fracture_buf d_io, bm_fracture_buf h_io,
    bm_fracture_buf stress_out, const bm_fracture_phasefield_params *params,
    bm_fracture_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_fracture_phasefield_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_fracture_buf null_b = {NULL, 0u};
    st = pf_validate_bufs(ctx->dev, bc_mask_in, force_in, u_io, d_io, h_io,
                          stress_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_fracture_mode eff = ctx->mode;
    if ((eff == BM_FRACTURE_CPU || eff == BM_FRACTURE_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    size_t nn = (size_t)params->nx * params->ny;
    if (eff == BM_FRACTURE_AUTO) {
        eff = (any_priv || nn >= 4096u) ? BM_FRACTURE_GPU : BM_FRACTURE_CPU;
    }
    if (eff == BM_FRACTURE_CPU) {
        const uint32_t *p_bc = (const uint32_t *)((const uint8_t *)((__bridge id<MTLBuffer>)bc_mask_in.buf).contents + bc_mask_in.off);
        const float *p_fo = force_in.buf ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)force_in.buf).contents + force_in.off) : NULL;
        float *p_u = (float *)((uint8_t *)((__bridge id<MTLBuffer>)u_io.buf).contents + u_io.off);
        float *p_d = (float *)((uint8_t *)((__bridge id<MTLBuffer>)d_io.buf).contents + d_io.off);
        float *p_h = (float *)((uint8_t *)((__bridge id<MTLBuffer>)h_io.buf).contents + h_io.off);
        float *p_st = stress_out.buf ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)stress_out.buf).contents + stress_out.off) : NULL;
        return bm_cpu_fracture_phasefield_f32(p_bc, p_fo, p_u, p_d, p_h, p_st,
                                              params, info);
    }

    BmFrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = pf_encode_core(ctx, cb, sc, bc_mask_in, force_in, u_io, d_io, h_io,
                        stress_out, null_b, params, info != NULL ? 1 : 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > FR_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9
                                       : (double)(wall1 - wall0);
    }
    FrStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = flags_to_status(st_out.status_flags);
    if (st != BM_OK) return st;

    if (info != NULL) {
        float aux_f = 0.0f;
        memcpy(&aux_f, &st_out.aux_bits, sizeof aux_f);
        double tot = 0.0, sc_m = 0.0, ss_m = 0.0, pk = 0.0;
        if (any_priv) {
            tot = (double)st_out.total_val; sc_m = (double)st_out.ssq_sc;
            ss_m = (double)st_out.ssq_ss; pk = (double)st_out.peak_val;
        } else {
            const float *p_d = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)d_io.buf).contents + d_io.off);
            host_rms_peak_f32(p_d, nn, 1u, &tot, &sc_m, &ss_m, &pk);
        }
        memset(info, 0, sizeof *info);
        info->gpu_items = (uint32_t)nn;
        info->iters_used = st_out.max_iters;
        info->total_value = tot;
        info->aux_value = (double)aux_f;
        info->output_rms = sc_m * sqrt(ss_m / (double)nn);
        info->output_peak = pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2 Public GPU & HETERO API: peridyn
// ---------------------------------------------------------------------------

static float pd_gpu_micromodulus(const bm_fracture_peridyn_params *p)
{
    double d2 = (double)p->horizon * (double)p->horizon;
    if (p->dim == 3u) {
        double k_mod =
            (double)p->young_mod / (3.0 * (1.0 - 2.0 * (double)p->poisson));
        return (float)((18.0 * k_mod) / (M_PI * d2 * d2));
    }
    double d3 = d2 * (double)p->horizon;
    if ((p->flags & BM_FRACTURE_PD_FLAG_PLANE_STRESS) != 0u) {
        return (float)((9.0 * (double)p->young_mod) /
                       (M_PI * (double)p->thickness * d3));
    }
    return (float)((48.0 * (double)p->young_mod) /
                   (5.0 * M_PI * (double)p->thickness * d3));
}

static void pd_fill_params(FrPdP *pp, const bm_fracture_peridyn_params *p,
                           uint32_t b0, uint32_t b1, int has_v, int has_bf)
{
    memset(pp, 0, sizeof *pp);
    pp->b_start = b0; pp->b_end = b1;
    pp->n_particles = p->n_particles; pp->n_bonds = p->n_bonds;
    pp->dim = p->dim;
    pp->is_osb = (p->model == BM_FRACTURE_PD_OSB) ? 1u : 0u;
    pp->can_break =
        (p->s0 > 0.0f && (p->flags & BM_FRACTURE_PD_FLAG_NO_BREAK) == 0u)
            ? 1u : 0u;
    pp->mask = (has_v ? 1u : 0u) | (has_bf ? 2u : 0u);
    pp->c_bond = (p->model == BM_FRACTURE_PD_BOND) ? pd_gpu_micromodulus(p) : 0.0f;
    pp->mu_mod = p->young_mod / (2.0f * (1.0f + p->poisson));
    pp->k_mod =
        p->dim == 3u
            ? p->young_mod / (3.0f * (1.0f - 2.0f * p->poisson))
            : ((p->flags & BM_FRACTURE_PD_FLAG_PLANE_STRESS) != 0u
                   ? p->young_mod / (2.0f * (1.0f - p->poisson))
                   : p->young_mod /
                         (2.0f * (1.0f + p->poisson) *
                          (1.0f - 2.0f * p->poisson)));
    pp->s0 = p->s0;
    pp->dt = p->dt;
    pp->half_dt_rho = p->n_steps > 0u ? (0.5f * (p->dt / p->density)) : 0.0f;
    pp->damp_fac = (p->n_steps > 0u && p->damping > 0.0f)
                       ? (1.0f / (1.0f + 0.5f * p->damping * p->dt))
                       : 1.0f;
}

static bm_status pd_validate_bufs(
    id<MTLDevice> dev, bm_fracture_buf x_ref_in, bm_fracture_buf u_io,
    bm_fracture_buf v_io, bm_fracture_buf b_force_in,
    bm_fracture_buf row_ptr_in, bm_fracture_buf col_idx_in,
    bm_fracture_buf bond_alive_io, bm_fracture_buf force_out,
    bm_fracture_buf damage_out, bm_fracture_buf summary,
    const bm_fracture_peridyn_params *params, int *any_priv_out)
{
    uint32_t n = params->n_particles, m = params->n_bonds;
    id<MTLBuffer> b_xr = (__bridge id<MTLBuffer>)x_ref_in.buf;
    id<MTLBuffer> b_u  = (__bridge id<MTLBuffer>)u_io.buf;
    id<MTLBuffer> b_v  = (__bridge id<MTLBuffer>)v_io.buf;
    id<MTLBuffer> b_bf = (__bridge id<MTLBuffer>)b_force_in.buf;
    id<MTLBuffer> b_rp = (__bridge id<MTLBuffer>)row_ptr_in.buf;
    id<MTLBuffer> b_ci = (__bridge id<MTLBuffer>)col_idx_in.buf;
    id<MTLBuffer> b_al = (__bridge id<MTLBuffer>)bond_alive_io.buf;
    id<MTLBuffer> b_fo = (__bridge id<MTLBuffer>)force_out.buf;
    id<MTLBuffer> b_do = (__bridge id<MTLBuffer>)damage_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_xr, x_ref_in.off, (size_t)n * 16u) ||
        !check_range(dev, b_u, u_io.off, (size_t)n * 16u) ||
        !check_range(dev, b_rp, row_ptr_in.off, ((size_t)n + 1u) * 4u) ||
        !check_range(dev, b_ci, col_idx_in.off, (size_t)m * 4u) ||
        !check_range(dev, b_al, bond_alive_io.off, (size_t)m * 4u) ||
        !check_range(dev, b_fo, force_out.off, (size_t)n * 16u) ||
        !check_range(dev, b_do, damage_out.off, (size_t)n * 4u)) {
        return BM_ERR_ARG;
    }
    if (params->n_steps > 0u && b_v == nil) return BM_ERR_ARG;
    if (b_v != nil && !check_range(dev, b_v, v_io.off, (size_t)n * 16u)) {
        return BM_ERR_ARG;
    }
    if (b_bf != nil &&
        !check_range(dev, b_bf, b_force_in.off, (size_t)n * 16u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, FR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const fr_mtl_range outs[] = {
        {b_u, u_io.off, (size_t)n * 16u},
        {b_v, v_io.off, b_v != nil ? (size_t)n * 16u : 0u},
        {b_al, bond_alive_io.off, (size_t)m * 4u},
        {b_fo, force_out.off, (size_t)n * 16u},
        {b_do, damage_out.off, (size_t)n * 4u},
        {b_sm, summary.off, b_sm != nil ? FR_SUM_BYTES : 0u},
    };
    const fr_mtl_range ins[] = {
        {b_xr, x_ref_in.off, (size_t)n * 16u},
        {b_bf, b_force_in.off, b_bf != nil ? (size_t)n * 16u : 0u},
        {b_rp, row_ptr_in.off, ((size_t)n + 1u) * 4u},
        {b_ci, col_idx_in.off, (size_t)m * 4u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 4u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_xr) || is_private_buf(b_u) ||
                        is_private_buf(b_v) || is_private_buf(b_bf) ||
                        is_private_buf(b_rp) || is_private_buf(b_ci) ||
                        is_private_buf(b_al) || is_private_buf(b_fo) ||
                        is_private_buf(b_do) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status pd_encode_full(
    bm_gpu_fracture *ctx, id<MTLCommandBuffer> cb, BmFrScratch *sc,
    bm_fracture_buf x_ref_in, bm_fracture_buf u_io, bm_fracture_buf v_io,
    bm_fracture_buf b_force_in, bm_fracture_buf row_ptr_in,
    bm_fracture_buf col_idx_in, bm_fracture_buf bond_alive_io,
    bm_fracture_buf force_out, bm_fracture_buf damage_out,
    bm_fracture_buf summary, const bm_fracture_peridyn_params *params,
    uint32_t b0, uint32_t b1, int do_val, int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t n = params->n_particles, span = b1 - b0;
    fr_need need;
    memset(&need, 0, sizeof need);
    if (params->model == BM_FRACTURE_PD_OSB) need.priv[SC_0] = (size_t)n * 8u;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(FrStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const fr_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, 32u) || !pso_fits(c, K_PD_VAL, 256u) ||
        !pso_fits(c, K_PD_BOND_EVAL, 256u) ||
        !pso_fits(c, K_PD_OSB_PASS1, 256u) ||
        !pso_fits(c, K_PD_OSB_PASS2, 256u) ||
        !pso_fits(c, K_PD_VERLET_H1, 256u) ||
        !pso_fits(c, K_PD_VERLET_H2, 256u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> mt_buf = params->model == BM_FRACTURE_PD_OSB ? sc->_priv[SC_0] : dummy;

    uint32_t zcnt = (uint32_t)(sizeof(FrStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    FrPdP pp;
    pd_fill_params(&pp, params, b0, b1, v_io.buf != NULL, b_force_in.buf != NULL);

    id<MTLBuffer> b_xr = (__bridge id<MTLBuffer>)x_ref_in.buf;
    id<MTLBuffer> b_u  = (__bridge id<MTLBuffer>)u_io.buf;
    id<MTLBuffer> b_v  = v_io.buf ? (__bridge id<MTLBuffer>)v_io.buf : dummy;
    size_t off_v = v_io.buf ? v_io.off : 0u;
    id<MTLBuffer> b_bf = b_force_in.buf ? (__bridge id<MTLBuffer>)b_force_in.buf : dummy;
    size_t off_bf = b_force_in.buf ? b_force_in.off : 0u;
    id<MTLBuffer> b_rp = (__bridge id<MTLBuffer>)row_ptr_in.buf;
    id<MTLBuffer> b_ci = (__bridge id<MTLBuffer>)col_idx_in.buf;
    id<MTLBuffer> b_al = (__bridge id<MTLBuffer>)bond_alive_io.buf;
    id<MTLBuffer> b_fo = (__bridge id<MTLBuffer>)force_out.buf;
    id<MTLBuffer> b_do = (__bridge id<MTLBuffer>)damage_out.buf;

    MTLSize tg1d = MTLSizeMake(256u, 1u, 1u);
    MTLSize g_n = MTLSizeMake(div_up(n, 256u), 1u, 1u);
    MTLSize g_sp = MTLSizeMake(div_up(span, 256u), 1u, 1u);

    if (do_val) {
        [enc setComputePipelineState:c->pso[K_PD_VAL]];
        [enc setBuffer:b_xr offset:x_ref_in.off atIndex:0];
        [enc setBuffer:b_u offset:u_io.off atIndex:1];
        [enc setBuffer:b_v offset:off_v atIndex:2];
        [enc setBuffer:b_bf offset:off_bf atIndex:3];
        [enc setBuffer:b_rp offset:row_ptr_in.off atIndex:4];
        [enc setBuffer:b_ci offset:col_idx_in.off atIndex:5];
        [enc setBuffer:b_al offset:bond_alive_io.off atIndex:6];
        [enc setBuffer:stat_buf offset:0 atIndex:7];
        [enc setBytes:&pp length:sizeof pp atIndex:8];
        [enc dispatchThreadgroups:g_n threadsPerThreadgroup:tg1d];
    }

    // Initial force & damage evaluation
    if (params->model == BM_FRACTURE_PD_BOND) {
        [enc setComputePipelineState:c->pso[K_PD_BOND_EVAL]];
        [enc setBuffer:b_xr offset:x_ref_in.off atIndex:0];
        [enc setBuffer:b_u offset:u_io.off atIndex:1];
        [enc setBuffer:b_rp offset:row_ptr_in.off atIndex:2];
        [enc setBuffer:b_ci offset:col_idx_in.off atIndex:3];
        [enc setBuffer:b_al offset:bond_alive_io.off atIndex:4];
        [enc setBuffer:b_fo offset:force_out.off atIndex:5];
        [enc setBuffer:b_do offset:damage_out.off atIndex:6];
        [enc setBuffer:stat_buf offset:0 atIndex:7];
        [enc setBytes:&pp length:sizeof pp atIndex:8];
        [enc dispatchThreadgroups:g_sp threadsPerThreadgroup:tg1d];
    } else {
        [enc setComputePipelineState:c->pso[K_PD_OSB_PASS1]];
        [enc setBuffer:b_xr offset:x_ref_in.off atIndex:0];
        [enc setBuffer:b_u offset:u_io.off atIndex:1];
        [enc setBuffer:b_rp offset:row_ptr_in.off atIndex:2];
        [enc setBuffer:b_ci offset:col_idx_in.off atIndex:3];
        [enc setBuffer:b_al offset:bond_alive_io.off atIndex:4];
        [enc setBuffer:mt_buf offset:0 atIndex:5];
        [enc setBuffer:b_do offset:damage_out.off atIndex:6];
        [enc setBuffer:stat_buf offset:0 atIndex:7];
        [enc setBytes:&pp length:sizeof pp atIndex:8];
        [enc dispatchThreadgroups:g_n threadsPerThreadgroup:tg1d];

        [enc setComputePipelineState:c->pso[K_PD_OSB_PASS2]];
        [enc setBuffer:b_xr offset:x_ref_in.off atIndex:0];
        [enc setBuffer:b_u offset:u_io.off atIndex:1];
        [enc setBuffer:b_rp offset:row_ptr_in.off atIndex:2];
        [enc setBuffer:b_ci offset:col_idx_in.off atIndex:3];
        [enc setBuffer:b_al offset:bond_alive_io.off atIndex:4];
        [enc setBuffer:mt_buf offset:0 atIndex:5];
        [enc setBuffer:b_fo offset:force_out.off atIndex:6];
        [enc setBuffer:stat_buf offset:0 atIndex:7];
        [enc setBytes:&pp length:sizeof pp atIndex:8];
        [enc dispatchThreadgroups:g_n threadsPerThreadgroup:tg1d];
    }

    // Multi-step Velocity-Verlet dynamics in the same single command buffer
    for (uint32_t s = 0u; s < params->n_steps; s++) {
        [enc setComputePipelineState:c->pso[K_PD_VERLET_H1]];
        [enc setBuffer:b_u offset:u_io.off atIndex:0];
        [enc setBuffer:b_v offset:off_v atIndex:1];
        [enc setBuffer:b_fo offset:force_out.off atIndex:2];
        [enc setBuffer:b_bf offset:off_bf atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&pp length:sizeof pp atIndex:5];
        [enc dispatchThreadgroups:g_n threadsPerThreadgroup:tg1d];

        if (params->model == BM_FRACTURE_PD_BOND) {
            [enc setComputePipelineState:c->pso[K_PD_BOND_EVAL]];
            [enc setBuffer:b_xr offset:x_ref_in.off atIndex:0];
            [enc setBuffer:b_u offset:u_io.off atIndex:1];
            [enc setBuffer:b_rp offset:row_ptr_in.off atIndex:2];
            [enc setBuffer:b_ci offset:col_idx_in.off atIndex:3];
            [enc setBuffer:b_al offset:bond_alive_io.off atIndex:4];
            [enc setBuffer:b_fo offset:force_out.off atIndex:5];
            [enc setBuffer:b_do offset:damage_out.off atIndex:6];
            [enc setBuffer:stat_buf offset:0 atIndex:7];
            [enc setBytes:&pp length:sizeof pp atIndex:8];
            [enc dispatchThreadgroups:g_n threadsPerThreadgroup:tg1d];
        } else {
            [enc setComputePipelineState:c->pso[K_PD_OSB_PASS1]];
            [enc setBuffer:b_xr offset:x_ref_in.off atIndex:0];
            [enc setBuffer:b_u offset:u_io.off atIndex:1];
            [enc setBuffer:b_rp offset:row_ptr_in.off atIndex:2];
            [enc setBuffer:b_ci offset:col_idx_in.off atIndex:3];
            [enc setBuffer:b_al offset:bond_alive_io.off atIndex:4];
            [enc setBuffer:mt_buf offset:0 atIndex:5];
            [enc setBuffer:b_do offset:damage_out.off atIndex:6];
            [enc setBuffer:stat_buf offset:0 atIndex:7];
            [enc setBytes:&pp length:sizeof pp atIndex:8];
            [enc dispatchThreadgroups:g_n threadsPerThreadgroup:tg1d];

            [enc setComputePipelineState:c->pso[K_PD_OSB_PASS2]];
            [enc setBuffer:b_xr offset:x_ref_in.off atIndex:0];
            [enc setBuffer:b_u offset:u_io.off atIndex:1];
            [enc setBuffer:b_rp offset:row_ptr_in.off atIndex:2];
            [enc setBuffer:b_ci offset:col_idx_in.off atIndex:3];
            [enc setBuffer:b_al offset:bond_alive_io.off atIndex:4];
            [enc setBuffer:mt_buf offset:0 atIndex:5];
            [enc setBuffer:b_fo offset:force_out.off atIndex:6];
            [enc setBuffer:stat_buf offset:0 atIndex:7];
            [enc setBytes:&pp length:sizeof pp atIndex:8];
            [enc dispatchThreadgroups:g_n threadsPerThreadgroup:tg1d];
        }

        [enc setComputePipelineState:c->pso[K_PD_VERLET_H2]];
        [enc setBuffer:b_u offset:u_io.off atIndex:0];
        [enc setBuffer:b_v offset:off_v atIndex:1];
        [enc setBuffer:b_fo offset:force_out.off atIndex:2];
        [enc setBuffer:b_bf offset:off_bf atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&pp length:sizeof pp atIndex:5];
        [enc dispatchThreadgroups:g_n threadsPerThreadgroup:tg1d];
    }

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {span * 4u, 1u, span, (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:b_fo offset:force_out.off + (size_t)b0 * 16u atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:tg1d];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_fracture_peridyn_f32_encode(
    bm_gpu_fracture *ctx, void *cb_ptr, bm_fracture_buf x_ref_in,
    bm_fracture_buf u_io, bm_fracture_buf v_io, bm_fracture_buf b_force_in,
    bm_fracture_buf row_ptr_in, bm_fracture_buf col_idx_in,
    bm_fracture_buf bond_alive_io, bm_fracture_buf force_out,
    bm_fracture_buf damage_out, bm_fracture_buf summary,
    const bm_fracture_peridyn_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_fracture_peridyn_params_check(params);
    if (st != BM_OK) return st;
    st = pd_validate_bufs(ctx->dev, x_ref_in, u_io, v_io, b_force_in,
                          row_ptr_in, col_idx_in, bond_alive_io, force_out,
                          damage_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmFrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = pd_encode_full(ctx, cb, sc, x_ref_in, u_io, v_io, b_force_in,
                        row_ptr_in, col_idx_in, bond_alive_io, force_out,
                        damage_out, summary, params, 0u, params->n_particles, 1,
                        0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

static uint32_t pd_align_cut(const uint32_t *row_ptr, uint32_t n, double frac,
                             int force_int, int mutates_alive)
{
    // force_out: 16B (step 8), damage_out: 4B (step 32), m_theta: 8B (step 16)
    uint32_t step = 32u;
    uint32_t cut = hetero_align_cut(n, frac, step, force_int);
    if (!mutates_alive || cut == 0u || cut == n) return cut;
    if ((row_ptr[cut] & 31u) == 0u) return cut;
    // Search outward for nearest 32-aligned particle with 128B-aligned bond offset
    uint32_t max_d = n;
    for (uint32_t d = step; d < max_d; d += step) {
        if (cut + d < n && (row_ptr[cut + d] & 31u) == 0u) return cut + d;
        if (cut > d && (row_ptr[cut - d] & 31u) == 0u) return cut - d;
    }
    return frac >= 0.5 ? n : 0u;
}

bm_status bm_gpu_fracture_peridyn_f32(
    bm_gpu_fracture *ctx, bm_fracture_buf x_ref_in, bm_fracture_buf u_io,
    bm_fracture_buf v_io, bm_fracture_buf b_force_in,
    bm_fracture_buf row_ptr_in, bm_fracture_buf col_idx_in,
    bm_fracture_buf bond_alive_io, bm_fracture_buf force_out,
    bm_fracture_buf damage_out, const bm_fracture_peridyn_params *params,
    bm_fracture_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_fracture_peridyn_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_fracture_buf null_b = {NULL, 0u};
    st = pd_validate_bufs(ctx->dev, x_ref_in, u_io, v_io, b_force_in,
                          row_ptr_in, col_idx_in, bond_alive_io, force_out,
                          damage_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_fracture_mode eff = ctx->mode;
    if ((eff == BM_FRACTURE_CPU || eff == BM_FRACTURE_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t n = params->n_particles;
    if (eff == BM_FRACTURE_AUTO) {
        if (any_priv || params->n_steps > 0u) eff = BM_FRACTURE_GPU;
        else if (n >= 8192u) eff = BM_FRACTURE_HETERO;
        else if (n >= 1024u) eff = BM_FRACTURE_GPU;
        else eff = BM_FRACTURE_CPU;
    }

    const float *p_xr = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)x_ref_in.buf).contents + x_ref_in.off);
    float *p_u = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)u_io.buf).contents + u_io.off);
    float *p_v = (!any_priv && v_io.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)v_io.buf).contents + v_io.off) : NULL;
    const float *p_bf = (!any_priv && b_force_in.buf) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)b_force_in.buf).contents + b_force_in.off) : NULL;
    const uint32_t *p_rp = any_priv ? NULL : (const uint32_t *)((const uint8_t *)((__bridge id<MTLBuffer>)row_ptr_in.buf).contents + row_ptr_in.off);
    const uint32_t *p_ci = any_priv ? NULL : (const uint32_t *)((const uint8_t *)((__bridge id<MTLBuffer>)col_idx_in.buf).contents + col_idx_in.off);
    uint32_t *p_al = any_priv ? NULL : (uint32_t *)((uint8_t *)((__bridge id<MTLBuffer>)bond_alive_io.buf).contents + bond_alive_io.off);
    float *p_fo = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)force_out.buf).contents + force_out.off);
    float *p_do = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)damage_out.buf).contents + damage_out.off);

    if (eff == BM_FRACTURE_CPU) {
        return bm_cpu_fracture_peridyn_f32(p_xr, p_u, p_v, p_bf, p_rp, p_ci,
                                           p_al, p_fo, p_do, params, info);
    }

    // Multi-step Verlet runs cleanly in one single CB on GPU even under HETERO.
    int can_hetero = (eff == BM_FRACTURE_HETERO && params->n_steps == 0u);
    uint32_t g_cnt = n;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.80;
    int mut_al =
        (params->s0 > 0.0f && (params->flags & BM_FRACTURE_PD_FLAG_NO_BREAK) == 0u);

    if (can_hetero) {
        int off_aligned = ((force_out.off & 127u) == 0u) &&
                          ((damage_out.off & 127u) == 0u) &&
                          (!mut_al || (bond_alive_io.off & 127u) == 0u);
        key = fr_shape_key(FROP_PD, n, params->n_bonds, params->model, params->dim);
        double frac = hetero_choose_frac(ctx, FROP_PD, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = off_aligned ? pd_align_cut(p_rp, n, frac, force_int, mut_al) : n;
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_fracture_peridyn_f32(p_xr, p_u, p_v, p_bf, p_rp, p_ci,
                                             p_al, p_fo, p_do, params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, FROP_PD, key, 0u, n, 0.0, (double)(t1 - t0),
                              (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = n - g_cnt;
    BmFrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;

    if (c_cnt == 0u) {
        // Pure single-CB GPU path (BOND, OSB, or multi-step Verlet)
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        st = pd_encode_full(ctx, cb, sc, x_ref_in, u_io, v_io, b_force_in,
                            row_ptr_in, col_idx_in, bond_alive_io, force_out,
                            damage_out, null_b, params, 0u, n, 1,
                            (info != NULL && any_priv) ? 1 : 0);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

        uint64_t wall0 = bm_cpu_now_ns();
        uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];
        while (sc.doneEvent.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - wall0 > FR_GPU_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted]; break;
            }
        }
        uint64_t wall1 = bm_cpu_now_ns();
        double gpu_ns = 0.0;
        if (info != NULL || can_hetero) {
            double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
            gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9
                                           : (double)(wall1 - wall0);
        }
        FrStatHost st_out;
        memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
        int cb_err = (cb.status == MTLCommandBufferStatusError);
        [ctx->pool recycle:sc];
        if (cb_err) return BM_ERR_GPU;
        st = flags_to_status(st_out.status_flags);
        if (st != BM_OK) return st;

        if (can_hetero) {
            hetero_record(ctx, FROP_PD, key, n, 0u, (double)(wall1 - wall0),
                          0.0, (double)(wall1 - wall0), init_frac, 0);
        }
        if (info != NULL) {
            double tot = 0.0, sc_m = 0.0, ss_m = 0.0, pk = 0.0, w_tot = 0.0;
            if (any_priv) {
                tot = (double)st_out.total_val; sc_m = (double)st_out.ssq_sc;
                ss_m = (double)st_out.ssq_ss; pk = (double)st_out.peak_val;
            } else {
                host_rms_peak_f32(p_fo, (size_t)n * 4u, 1u, &tot, &sc_m, &ss_m,
                                  &pk);
                for (uint32_t i = 0u; i < n; i++) {
                    w_tot += (double)p_fo[4u * i + 3u] * (double)p_xr[4u * i + 3u];
                }
            }
            memset(info, 0, sizeof *info);
            info->gpu_items = n;
            info->iters_used = params->n_steps;
            info->aux_count = st_out.aux_count;
            info->total_value = tot;
            info->aux_value = w_tot;
            info->output_rms = sc_m * sqrt(ss_m / ((double)n * 4.0));
            info->output_peak = pk;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }

    // Interior HETERO split (n_steps == 0, shared buffers)
    if (params->model == BM_FRACTURE_PD_BOND) {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        st = pd_encode_full(ctx, cb, sc, x_ref_in, u_io, v_io, b_force_in,
                            row_ptr_in, col_idx_in, bond_alive_io, force_out,
                            damage_out, null_b, params, 0u, g_cnt, 1, 0);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

        uint64_t wall0 = bm_cpu_now_ns();
        uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];

        uint32_t c_brk = 0u;
        double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t ct0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_fracture_cpu_peridyn_bond_range(
            p_xr, p_u, p_rp, p_ci, p_al, p_fo, p_do, params, g_cnt, n, &c_brk,
            info ? &c_tot : NULL, info ? &c_sc : NULL, info ? &c_ss : NULL,
            info ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        double cpu_ns = (double)(ct1 - ct0);
        int gpu_shadowed = (sc.doneEvent.signaledValue >= sig) ? 1 : 0;
        while (sc.doneEvent.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - wall0 > FR_GPU_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted]; break;
            }
        }
        uint64_t wall1 = bm_cpu_now_ns();
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        int have_hw_gpu_ns = (g1 > g0 && g0 > 0.0);
        double gpu_ns = have_hw_gpu_ns ? (g1 - g0) * 1e9 : (double)(wall1 - wall0);
        FrStatHost st_out;
        memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
        int cb_err = (cb.status == MTLCommandBufferStatusError);
        [ctx->pool recycle:sc];
        if (cb_err) return BM_ERR_GPU;
        st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
        if (st != BM_OK) return st;

        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, FROP_PD, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && !have_hw_gpu_ns);
        if (info != NULL) {
            double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
            host_rms_peak_f32(p_fo, (size_t)g_cnt * 4u, 1u, &g_tot, &g_sc, &g_ss,
                              &g_pk);
            double sc_m = g_sc, ss_m = g_ss;
            merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
            double w_tot = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                w_tot += (double)p_fo[4u * i + 3u] * (double)p_xr[4u * i + 3u];
            }
            memset(info, 0, sizeof *info);
            info->gpu_items = g_cnt; info->cpu_items = c_cnt;
            info->aux_count = st_out.aux_count + c_brk;
            info->total_value = g_tot + c_tot;
            info->aux_value = w_tot;
            info->output_rms = sc_m * sqrt(ss_m / ((double)n * 4.0));
            info->output_peak = g_pk > c_pk ? g_pk : c_pk;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }

    // Interior HETERO OSB: 2-phase race-free GPU+CPU split sharing SH_MTHETA
    fr_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(FrStatHost);
    need.sh[SH_MTHETA] = (size_t)n * 8u;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_MEMORY;
    }
    const fr_gpu_cache *c = lazy_cache_get(ctx);
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> mt_buf = sc->_sh[SH_MTHETA];
    float *p_mt = (float *)mt_buf.contents;
    id<MTLBuffer> b_xr = (__bridge id<MTLBuffer>)x_ref_in.buf;
    id<MTLBuffer> b_u  = (__bridge id<MTLBuffer>)u_io.buf;
    id<MTLBuffer> b_rp = (__bridge id<MTLBuffer>)row_ptr_in.buf;
    id<MTLBuffer> b_ci = (__bridge id<MTLBuffer>)col_idx_in.buf;
    id<MTLBuffer> b_al = (__bridge id<MTLBuffer>)bond_alive_io.buf;
    id<MTLBuffer> b_fo = (__bridge id<MTLBuffer>)force_out.buf;
    id<MTLBuffer> b_do = (__bridge id<MTLBuffer>)damage_out.buf;

    FrPdP pp;
    pd_fill_params(&pp, params, 0u, g_cnt, v_io.buf != NULL, b_force_in.buf != NULL);

    uint64_t wall0 = bm_cpu_now_ns();
    // Phase 1: val + OSB pass1 on [0, g_cnt) GPU and [g_cnt, n) CPU
    id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> e1 = cb1 ? [cb1 computeCommandEncoder] : nil;
    if (e1 == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
    uint32_t zcnt = (uint32_t)(sizeof(FrStatHost) / sizeof(uint32_t));
    [e1 setComputePipelineState:c->pso[K_ZERO_U32]];
    [e1 setBuffer:stat_buf offset:0 atIndex:0];
    [e1 setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [e1 dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    [e1 setComputePipelineState:c->pso[K_PD_VAL]];
    [e1 setBuffer:b_xr offset:x_ref_in.off atIndex:0];
    [e1 setBuffer:b_u offset:u_io.off atIndex:1];
    [e1 setBuffer:(v_io.buf ? (__bridge id<MTLBuffer>)v_io.buf : dummy)
           offset:(v_io.buf ? v_io.off : 0u) atIndex:2];
    [e1 setBuffer:(b_force_in.buf ? (__bridge id<MTLBuffer>)b_force_in.buf : dummy)
           offset:(b_force_in.buf ? b_force_in.off : 0u) atIndex:3];
    [e1 setBuffer:b_rp offset:row_ptr_in.off atIndex:4];
    [e1 setBuffer:b_ci offset:col_idx_in.off atIndex:5];
    [e1 setBuffer:b_al offset:bond_alive_io.off atIndex:6];
    [e1 setBuffer:stat_buf offset:0 atIndex:7];
    [e1 setBytes:&pp length:sizeof pp atIndex:8];
    [e1 dispatchThreadgroups:MTLSizeMake(div_up(n, 256u), 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [e1 setComputePipelineState:c->pso[K_PD_OSB_PASS1]];
    [e1 setBuffer:b_xr offset:x_ref_in.off atIndex:0];
    [e1 setBuffer:b_u offset:u_io.off atIndex:1];
    [e1 setBuffer:b_rp offset:row_ptr_in.off atIndex:2];
    [e1 setBuffer:b_ci offset:col_idx_in.off atIndex:3];
    [e1 setBuffer:b_al offset:bond_alive_io.off atIndex:4];
    [e1 setBuffer:mt_buf offset:0 atIndex:5];
    [e1 setBuffer:b_do offset:damage_out.off atIndex:6];
    [e1 setBuffer:stat_buf offset:0 atIndex:7];
    [e1 setBytes:&pp length:sizeof pp atIndex:8];
    [e1 dispatchThreadgroups:MTLSizeMake(div_up(g_cnt, 256u), 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [e1 endEncoding];
    uint64_t sig1 = ++sc.doneSig;
    [cb1 encodeSignalEvent:sc.doneEvent value:sig1];
    [cb1 commit];

    uint32_t c_brk = 0u;
    uint64_t ct1_0 = bm_cpu_now_ns();
    bm_status cpu_st1 = bm_fracture_cpu_peridyn_osb_pass1_range(
        p_xr, p_u, p_rp, p_ci, p_al, p_mt, p_do, params, g_cnt, n, &c_brk);
    uint64_t ct1_1 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig1) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > FR_GPU_SPIN_TIMEOUT_NS) {
            [cb1 waitUntilCompleted]; break;
        }
    }
    FrStatHost st1;
    memcpy(&st1, stat_buf.contents, sizeof st1);
    if (cb1.status == MTLCommandBufferStatusError) {
        [ctx->pool recycle:sc]; return BM_ERR_GPU;
    }
    st = merge_err(flags_to_status(st1.status_flags), cpu_st1);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    // Phase 2: OSB pass2 reading full p_mt[0..n)
    id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> e2 = cb2 ? [cb2 computeCommandEncoder] : nil;
    if (e2 == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
    [e2 setComputePipelineState:c->pso[K_PD_OSB_PASS2]];
    [e2 setBuffer:b_xr offset:x_ref_in.off atIndex:0];
    [e2 setBuffer:b_u offset:u_io.off atIndex:1];
    [e2 setBuffer:b_rp offset:row_ptr_in.off atIndex:2];
    [e2 setBuffer:b_ci offset:col_idx_in.off atIndex:3];
    [e2 setBuffer:b_al offset:bond_alive_io.off atIndex:4];
    [e2 setBuffer:mt_buf offset:0 atIndex:5];
    [e2 setBuffer:b_fo offset:force_out.off atIndex:6];
    [e2 setBuffer:stat_buf offset:0 atIndex:7];
    [e2 setBytes:&pp length:sizeof pp atIndex:8];
    [e2 dispatchThreadgroups:MTLSizeMake(div_up(g_cnt, 256u), 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [e2 endEncoding];
    uint64_t sig2 = ++sc.doneSig;
    [cb2 encodeSignalEvent:sc.doneEvent value:sig2];
    [cb2 commit];

    double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    uint64_t ct2_0 = bm_cpu_now_ns();
    bm_status cpu_st2 = bm_fracture_cpu_peridyn_osb_pass2_range(
        p_xr, p_u, p_rp, p_ci, p_al, p_mt, p_fo, params, g_cnt, n,
        info ? &c_tot : NULL, info ? &c_sc : NULL, info ? &c_ss : NULL,
        info ? &c_pk : NULL);
    uint64_t ct2_1 = bm_cpu_now_ns();
    int gpu_shadowed = (sc.doneEvent.signaledValue >= sig2) ? 1 : 0;
    while (sc.doneEvent.signaledValue < sig2) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > FR_GPU_SPIN_TIMEOUT_NS) {
            [cb2 waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double g0a = cb1.GPUStartTime, g1a = cb1.GPUEndTime;
    double g0b = cb2.GPUStartTime, g1b = cb2.GPUEndTime;
    int have_hw = (g1a > g0a && g0a > 0.0 && g1b > g0b && g0b > 0.0);
    double gpu_ns = have_hw ? ((g1a - g0a) + (g1b - g0b)) * 1e9
                            : (double)(wall1 - wall0);
    double cpu_ns = (double)((ct1_1 - ct1_0) + (ct2_1 - ct2_0));
    FrStatHost st2;
    memcpy(&st2, stat_buf.contents, sizeof st2);
    int cb2_err = (cb2.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb2_err) return BM_ERR_GPU;
    st = merge_err(flags_to_status(st2.status_flags), cpu_st2);
    if (st != BM_OK) return st;

    double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
    hetero_record(ctx, FROP_PD, key, g_cnt, c_cnt, g_meas, cpu_ns,
                  (double)(wall1 - wall0), init_frac, gpu_shadowed && !have_hw);
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        host_rms_peak_f32(p_fo, (size_t)g_cnt * 4u, 1u, &g_tot, &g_sc, &g_ss, &g_pk);
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        double w_tot = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            w_tot += (double)p_fo[4u * i + 3u] * (double)p_xr[4u * i + 3u];
        }
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt; info->cpu_items = c_cnt;
        info->aux_count = st2.aux_count + c_brk;
        info->total_value = g_tot + c_tot;
        info->aux_value = w_tot;
        info->output_rms = sc_m * sqrt(ss_m / ((double)n * 4.0));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3 Public GPU & HETERO API: jintegral
// ---------------------------------------------------------------------------

static bm_status ji_validate_bufs(
    id<MTLDevice> dev, bm_fracture_buf pts_in, bm_fracture_buf grad_u_in,
    bm_fracture_buf rings_in, bm_fracture_buf sif_out, bm_fracture_buf summary,
    const bm_fracture_jintegral_params *params, int *any_priv_out)
{
    int sh = (params->flags & BM_FRACTURE_JI_FLAG_SHARED_PTS) != 0u;
    size_t pts_n = (sh ? 1u : (size_t)params->n_fronts) * params->n_pts;
    size_t gu_n = (size_t)params->n_fronts * params->n_pts;
    size_t out_n = (size_t)params->n_fronts * params->n_rings;

    id<MTLBuffer> b_pt = (__bridge id<MTLBuffer>)pts_in.buf;
    id<MTLBuffer> b_gu = (__bridge id<MTLBuffer>)grad_u_in.buf;
    id<MTLBuffer> b_rg = (__bridge id<MTLBuffer>)rings_in.buf;
    id<MTLBuffer> b_sf = (__bridge id<MTLBuffer>)sif_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_pt, pts_in.off, pts_n * 16u) ||
        !check_range(dev, b_gu, grad_u_in.off, gu_n * 32u) ||
        !check_range(dev, b_rg, rings_in.off, (size_t)params->n_rings * 8u) ||
        !check_range(dev, b_sf, sif_out.off, out_n * 32u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, FR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const fr_mtl_range outs[] = {
        {b_sf, sif_out.off, out_n * 32u},
        {b_sm, summary.off, b_sm != nil ? FR_SUM_BYTES : 0u},
    };
    const fr_mtl_range ins[] = {
        {b_pt, pts_in.off, pts_n * 16u},
        {b_gu, grad_u_in.off, gu_n * 32u},
        {b_rg, rings_in.off, (size_t)params->n_rings * 8u},
    };
    if (check_mtl_overlaps(outs, 2u, ins, 3u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_pt) || is_private_buf(b_gu) ||
                        is_private_buf(b_rg) || is_private_buf(b_sf) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status ji_encode_range(
    bm_gpu_fracture *ctx, id<MTLCommandBuffer> cb, BmFrScratch *sc,
    bm_fracture_buf pts_in, bm_fracture_buf grad_u_in, bm_fracture_buf rings_in,
    bm_fracture_buf sif_out, bm_fracture_buf summary,
    const bm_fracture_jintegral_params *params, uint32_t b0, uint32_t b1,
    int want_diag, int is_sync)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0;
    int use_sh = ((params->flags & BM_FRACTURE_JI_FLAG_SHARED_PTS) != 0u &&
                  params->n_rings <= 3u);
    fr_need need;
    memset(&need, 0, sizeof need);
    if (use_sh) need.priv[SC_0] = (size_t)params->n_pts * 24u * 4u;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(FrStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const fr_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, 32u) || !pso_fits(c, K_JI_VAL_RINGS, 32u) ||
        !pso_fits_sg32(c, K_JI_EVAL, 128u) ||
        !pso_fits(c, K_JI_AUX, 128u) ||
        !pso_fits_sg32(c, K_JI_EVAL_SH, 128u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    if (is_sync) memset(stat_buf.contents, 0, sizeof(FrStatHost));

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    if (!is_sync) {
        uint32_t zcnt = (uint32_t)(sizeof(FrStatHost) / sizeof(uint32_t));
        [enc setComputePipelineState:c->pso[K_ZERO_U32]];
        [enc setBuffer:stat_buf offset:0 atIndex:0];
        [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    int ps = (params->flags & BM_FRACTURE_JI_FLAG_PLANE_STRESS) != 0u;
    float nu = params->poisson;
    FrJiP jp;
    memset(&jp, 0, sizeof jp);
    jp.b_start = b0; jp.b_end = b1;
    jp.n_pts = params->n_pts; jp.n_rings = params->n_rings;
    jp.mask = (params->flags & BM_FRACTURE_JI_FLAG_SHARED_PTS) ? 1u : 0u;
    jp.mu = params->young_mod / (2.0f * (1.0f + nu));
    jp.ep = ps ? params->young_mod : (params->young_mod / (1.0f - nu * nu));
    jp.nup = ps ? nu : (nu / (1.0f - nu));
    jp.kap = ps ? ((3.0f - nu) / (1.0f + nu)) : (3.0f - 4.0f * nu);
    jp.lam = ps ? (params->young_mod * nu) / (1.0f - nu * nu)
                : (params->young_mod * nu) / ((1.0f + nu) * (1.0f - 2.0f * nu));

    if (use_sh) {
        id<MTLBuffer> aux_buf = sc->_priv[SC_0];
        [enc setComputePipelineState:c->pso[K_JI_AUX]];
        [enc setBuffer:(__bridge id<MTLBuffer>)pts_in.buf offset:pts_in.off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)rings_in.buf offset:rings_in.off atIndex:1];
        [enc setBuffer:aux_buf offset:0 atIndex:2];
        [enc setBuffer:stat_buf offset:0 atIndex:3];
        [enc setBytes:&jp length:sizeof jp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(params->n_pts, 128u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_JI_EVAL_SH]];
        [enc setBuffer:aux_buf offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)grad_u_in.buf offset:grad_u_in.off atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)sif_out.buf offset:sif_out.off atIndex:2];
        [enc setBuffer:stat_buf offset:0 atIndex:3];
        [enc setBytes:&jp length:sizeof jp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso[K_JI_VAL_RINGS]];
        [enc setBuffer:(__bridge id<MTLBuffer>)rings_in.buf offset:rings_in.off atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBytes:&jp length:sizeof jp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_JI_EVAL]];
        [enc setBuffer:(__bridge id<MTLBuffer>)pts_in.buf offset:pts_in.off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)grad_u_in.buf offset:grad_u_in.off atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)rings_in.buf offset:rings_in.off atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)sif_out.buf offset:sif_out.off atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&jp length:sizeof jp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(span, params->n_rings, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    if (summary.buf != NULL || want_diag) {
        uint32_t cnt = span * params->n_rings * 8u;
        uint32_t cfg[4] = {cnt, 1u, span, (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)sif_out.buf
                offset:sif_out.off + (size_t)b0 * params->n_rings * 32u atIndex:0];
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

bm_status bm_gpu_fracture_jintegral_f32_encode(
    bm_gpu_fracture *ctx, void *cb_ptr, bm_fracture_buf pts_in,
    bm_fracture_buf grad_u_in, bm_fracture_buf rings_in,
    bm_fracture_buf sif_out, bm_fracture_buf summary,
    const bm_fracture_jintegral_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_fracture_jintegral_params_check(params);
    if (st != BM_OK) return st;
    st = ji_validate_bufs(ctx->dev, pts_in, grad_u_in, rings_in, sif_out,
                          summary, params, NULL);
    if (st != BM_OK) return st;

    BmFrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = ji_encode_range(ctx, cb, sc, pts_in, grad_u_in, rings_in, sif_out,
                         summary, params, 0u, params->n_fronts, 0, 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_fracture_jintegral_f32(
    bm_gpu_fracture *ctx, bm_fracture_buf pts_in, bm_fracture_buf grad_u_in,
    bm_fracture_buf rings_in, bm_fracture_buf sif_out,
    const bm_fracture_jintegral_params *params, bm_fracture_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_fracture_jintegral_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_fracture_buf null_b = {NULL, 0u};
    st = ji_validate_bufs(ctx->dev, pts_in, grad_u_in, rings_in, sif_out,
                          null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_fracture_mode eff = ctx->mode;
    if ((eff == BM_FRACTURE_CPU || eff == BM_FRACTURE_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->n_fronts;
    if (eff == BM_FRACTURE_AUTO) {
        if (any_priv) eff = BM_FRACTURE_GPU;
        else if (B >= 128u && params->n_pts >= 256u) eff = BM_FRACTURE_HETERO;
        else if (B >= 32u) eff = BM_FRACTURE_GPU;
        else eff = BM_FRACTURE_CPU;
    }

    const float *p_pt = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)pts_in.buf).contents + pts_in.off);
    const float *p_gu = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)grad_u_in.buf).contents + grad_u_in.off);
    const float *p_rg = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)rings_in.buf).contents + rings_in.off);
    float *p_sf = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)sif_out.buf).contents + sif_out.off);

    if (eff == BM_FRACTURE_CPU) {
        return bm_cpu_fracture_jintegral_f32(p_pt, p_gu, p_rg, p_sf, params,
                                             info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.80;
    if (eff == BM_FRACTURE_HETERO) {
        uint64_t step = cacheline_step_u64((uint64_t)params->n_rings * 32ull);
        key = fr_shape_key(FROP_JI, B, params->n_pts, params->n_rings,
                           params->flags);
        double frac = hetero_choose_frac(ctx, FROP_JI, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = ((sif_out.off & 127u) == 0u)
                    ? hetero_align_cut(B, frac, step, force_int)
                    : B;
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_fracture_jintegral_f32(p_pt, p_gu, p_rg, p_sf, params,
                                               info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, FROP_JI, key, 0u, B, 0.0, (double)(t1 - t0),
                              (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmFrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = ji_encode_range(ctx, cb, sc, pts_in, grad_u_in, rings_in, sif_out,
                         null_b, params, 0u, g_cnt,
                         (info != NULL && any_priv) ? 1 : 0, 1);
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
        // Validate rings on CPU before range work so invalid rings fail cleanly.
        int rg_ok = 1;
        for (uint32_t r = 0u; r < params->n_rings; r++) {
            float ri = p_rg[2u * r], ro = p_rg[2u * r + 1u];
            if (!isfinite(ri) || !isfinite(ro)) { cpu_st = BM_ERR_NONFINITE; rg_ok = 0; break; }
            if (!(ri >= 1.17549435e-38f && ro > ri && (ro - ri) >= 1.17549435e-38f)) {
                cpu_st = BM_ERR_RANGE; rg_ok = 0;
            }
        }
        if (rg_ok) {
            cpu_st = bm_fracture_cpu_jintegral_range(
                p_pt, p_gu, p_rg, p_sf, params, g_cnt, B, info ? &c_tot : NULL,
                info ? &c_sc : NULL, info ? &c_ss : NULL, info ? &c_pk : NULL);
        } else if (cpu_st == BM_ERR_RANGE) {
            int sh_p = (params->flags & BM_FRACTURE_JI_FLAG_SHARED_PTS) != 0u;
            for (uint32_t f = g_cnt; f < B && cpu_st != BM_ERR_NONFINITE; f++) {
                const float *fp = sh_p ? p_pt : (p_pt + (size_t)f * params->n_pts * 4u);
                const float *fg = p_gu + (size_t)f * params->n_pts * 8u;
                for (uint32_t k = 0u; k < params->n_pts; k++) {
                    if ((!sh_p && (!isfinite(fp[4u * k]) || !isfinite(fp[4u * k + 1u]) ||
                                   !isfinite(fp[4u * k + 2u]))) ||
                        !isfinite(fg[8u * k]) || !isfinite(fg[8u * k + 1u]) ||
                        !isfinite(fg[8u * k + 2u]) || !isfinite(fg[8u * k + 3u]) ||
                        !isfinite(fg[8u * k + 4u]) || !isfinite(fg[8u * k + 5u])) {
                        cpu_st = BM_ERR_NONFINITE;
                        break;
                    }
                }
            }
        }
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > FR_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    int have_hw_gpu_ns = 0;
    if (info != NULL || (eff == BM_FRACTURE_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        have_hw_gpu_ns = (g1 > g0 && g0 > 0.0);
        gpu_ns = have_hw_gpu_ns ? (g1 - g0) * 1e9 : (double)(wall1 - wall0);
    }
    FrStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_FRACTURE_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, FROP_JI, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && !have_hw_gpu_ns);
    }
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        if (any_priv) {
            g_tot = (double)st_out.total_val; g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss; g_pk = (double)st_out.peak_val;
        } else {
            host_rms_peak_f32(p_sf, (size_t)g_cnt * params->n_rings * 8u, 1u,
                              &g_tot, &g_sc, &g_ss, &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt; info->cpu_items = c_cnt;
        info->total_value = g_tot + c_tot;
        info->output_rms =
            sc_m * sqrt(ss_m / ((double)B * (double)params->n_rings * 8.0));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4 Public GPU & HETERO API: fatigue
// ---------------------------------------------------------------------------

static bm_status fat_validate_bufs(
    id<MTLDevice> dev, bm_fracture_buf comp_in, bm_fracture_buf extra_in,
    bm_fracture_buf blocks_in, bm_fracture_buf rul_out,
    bm_fracture_buf summary, const bm_fracture_fatigue_params *params,
    int *any_priv_out)
{
    uint32_t B = params->n_comps;
    int sh = (params->flags & BM_FRACTURE_FAT_FLAG_SHARED_SPECTRUM) != 0u;
    size_t blk_n = (sh ? 1u : (size_t)B) * params->n_blocks;

    id<MTLBuffer> b_cp = (__bridge id<MTLBuffer>)comp_in.buf;
    id<MTLBuffer> b_ex = (__bridge id<MTLBuffer>)extra_in.buf;
    id<MTLBuffer> b_bl = (__bridge id<MTLBuffer>)blocks_in.buf;
    id<MTLBuffer> b_rl = (__bridge id<MTLBuffer>)rul_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_cp, comp_in.off, (size_t)B * 32u) ||
        !check_range(dev, b_bl, blocks_in.off, blk_n * 16u) ||
        !check_range(dev, b_rl, rul_out.off, (size_t)B * 16u)) {
        return BM_ERR_ARG;
    }
    if (b_ex != nil && !check_range(dev, b_ex, extra_in.off, (size_t)B * 16u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, FR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const fr_mtl_range outs[] = {
        {b_rl, rul_out.off, (size_t)B * 16u},
        {b_sm, summary.off, b_sm != nil ? FR_SUM_BYTES : 0u},
    };
    const fr_mtl_range ins[] = {
        {b_cp, comp_in.off, (size_t)B * 32u},
        {b_ex, extra_in.off, b_ex != nil ? (size_t)B * 16u : 0u},
        {b_bl, blocks_in.off, blk_n * 16u},
    };
    if (check_mtl_overlaps(outs, 2u, ins, 3u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_cp) || is_private_buf(b_ex) ||
                        is_private_buf(b_bl) || is_private_buf(b_rl) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status fat_encode_range(
    bm_gpu_fracture *ctx, id<MTLCommandBuffer> cb, BmFrScratch *sc,
    bm_fracture_buf comp_in, bm_fracture_buf extra_in,
    bm_fracture_buf blocks_in, bm_fracture_buf rul_out,
    bm_fracture_buf summary, const bm_fracture_fatigue_params *params,
    uint32_t b0, uint32_t b1, int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0;
    fr_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(FrStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const fr_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, 32u) || !pso_fits(c, K_FAT_VAL, 256u) ||
        !pso_fits(c, K_FAT_EVAL, 256u) || !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(FrStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    int sh = (params->flags & BM_FRACTURE_FAT_FLAG_SHARED_SPECTRUM) != 0u;
    int use_tg = sh && params->n_blocks <= 1024u;
    FrFatP fp;
    memset(&fp, 0, sizeof fp);
    fp.b_start = b0; fp.b_end = b1;
    fp.n_blocks = params->n_blocks;
    fp.substeps = params->substeps == 0u ? 4u : params->substeps;
    fp.law = (uint32_t)params->law;
    fp.geom = (uint32_t)params->geom;
    fp.mask = (sh ? 1u : 0u) |
              ((params->flags & BM_FRACTURE_FAT_FLAG_WHEELER) ? 2u : 0u) |
              ((params->flags & BM_FRACTURE_FAT_FLAG_PLANE_STRAIN_PZ) ? 4u : 0u) |
              (extra_in.buf != NULL ? 8u : 0u) |
              (use_tg ? 16u : 0u);

    id<MTLBuffer> b_cp = (__bridge id<MTLBuffer>)comp_in.buf;
    id<MTLBuffer> b_ex = extra_in.buf ? (__bridge id<MTLBuffer>)extra_in.buf : dummy;
    size_t off_ex = extra_in.buf ? extra_in.off : 0u;
    id<MTLBuffer> b_bl = (__bridge id<MTLBuffer>)blocks_in.buf;
    id<MTLBuffer> b_rl = (__bridge id<MTLBuffer>)rul_out.buf;

    uint32_t val_n = span;
    if (sh && params->n_blocks > val_n) val_n = params->n_blocks;
    [enc setComputePipelineState:c->pso[K_FAT_VAL]];
    [enc setBuffer:b_cp offset:comp_in.off atIndex:0];
    [enc setBuffer:b_ex offset:off_ex atIndex:1];
    [enc setBuffer:b_bl offset:blocks_in.off atIndex:2];
    [enc setBuffer:stat_buf offset:0 atIndex:3];
    [enc setBytes:&fp length:sizeof fp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(val_n, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_FAT_EVAL]];
    [enc setBuffer:b_cp offset:comp_in.off atIndex:0];
    [enc setBuffer:b_ex offset:off_ex atIndex:1];
    [enc setBuffer:b_bl offset:blocks_in.off atIndex:2];
    [enc setBuffer:b_rl offset:rul_out.off atIndex:3];
    [enc setBuffer:stat_buf offset:0 atIndex:4];
    [enc setBytes:&fp length:sizeof fp atIndex:5];
    size_t tg_b = use_tg ? ((size_t)params->n_blocks * 16u) : 16u;
    [enc setThreadgroupMemoryLength:tg_b atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(span, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {span * 4u, 1u, span, (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:b_rl offset:rul_out.off + (size_t)b0 * 16u atIndex:0];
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

bm_status bm_gpu_fracture_fatigue_f32_encode(
    bm_gpu_fracture *ctx, void *cb_ptr, bm_fracture_buf comp_in,
    bm_fracture_buf extra_in, bm_fracture_buf blocks_in,
    bm_fracture_buf rul_out, bm_fracture_buf summary,
    const bm_fracture_fatigue_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_fracture_fatigue_params_check(params);
    if (st != BM_OK) return st;
    st = fat_validate_bufs(ctx->dev, comp_in, extra_in, blocks_in, rul_out,
                           summary, params, NULL);
    if (st != BM_OK) return st;

    BmFrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = fat_encode_range(ctx, cb, sc, comp_in, extra_in, blocks_in, rul_out,
                          summary, params, 0u, params->n_comps, 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_fracture_fatigue_f32(
    bm_gpu_fracture *ctx, bm_fracture_buf comp_in, bm_fracture_buf extra_in,
    bm_fracture_buf blocks_in, bm_fracture_buf rul_out,
    const bm_fracture_fatigue_params *params, bm_fracture_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_fracture_fatigue_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_fracture_buf null_b = {NULL, 0u};
    st = fat_validate_bufs(ctx->dev, comp_in, extra_in, blocks_in, rul_out,
                           null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_fracture_mode eff = ctx->mode;
    if ((eff == BM_FRACTURE_CPU || eff == BM_FRACTURE_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->n_comps;
    if (eff == BM_FRACTURE_AUTO) {
        if (any_priv) eff = BM_FRACTURE_GPU;
        else if (B >= 2048u) eff = BM_FRACTURE_HETERO;
        else if (B >= 256u) eff = BM_FRACTURE_GPU;
        else eff = BM_FRACTURE_CPU;
    }

    const float *p_cp = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)comp_in.buf).contents + comp_in.off);
    const float *p_ex = (!any_priv && extra_in.buf) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)extra_in.buf).contents + extra_in.off) : NULL;
    const float *p_bl = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)blocks_in.buf).contents + blocks_in.off);
    float *p_rl = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)rul_out.buf).contents + rul_out.off);

    if (eff == BM_FRACTURE_CPU) {
        return bm_cpu_fracture_fatigue_f32(p_cp, p_ex, p_bl, p_rl, params, info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.85;
    if (eff == BM_FRACTURE_HETERO) {
        uint64_t step = cacheline_step_u64(16ull);
        key = fr_shape_key(FROP_FAT, B, params->n_blocks, params->law,
                           params->flags);
        double frac = hetero_choose_frac(ctx, FROP_FAT, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = ((rul_out.off & 127u) == 0u)
                    ? hetero_align_cut(B, frac, step, force_int)
                    : B;
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_fracture_fatigue_f32(p_cp, p_ex, p_bl, p_rl, params,
                                             info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, FROP_FAT, key, 0u, B, 0.0, (double)(t1 - t0),
                              (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmFrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = fat_encode_range(ctx, cb, sc, comp_in, extra_in, blocks_in, rul_out,
                          null_b, params, 0u, g_cnt,
                          (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    uint32_t c_fail = 0u;
    double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0, cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_fracture_cpu_fatigue_range(
            p_cp, p_ex, p_bl, p_rl, params, g_cnt, B, &c_fail,
            info ? &c_tot : NULL, info ? &c_sc : NULL, info ? &c_ss : NULL,
            info ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > FR_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    int have_hw_gpu_ns = 0;
    if (info != NULL || (eff == BM_FRACTURE_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        have_hw_gpu_ns = (g1 > g0 && g0 > 0.0);
        gpu_ns = have_hw_gpu_ns ? (g1 - g0) * 1e9 : (double)(wall1 - wall0);
    }
    FrStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_FRACTURE_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, FROP_FAT, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && !have_hw_gpu_ns);
    }
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        if (any_priv) {
            g_tot = (double)st_out.total_val; g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss; g_pk = (double)st_out.peak_val;
        } else {
            host_rms_peak_f32(p_rl, (size_t)g_cnt * 4u, 1u, &g_tot, &g_sc, &g_ss,
                              &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        uint32_t tot_fail = st_out.aux_count + c_fail;
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt; info->cpu_items = c_cnt;
        info->aux_count = tot_fail;
        info->total_value = g_tot + c_tot;
        info->aux_value = (double)tot_fail / (double)B;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * 4.0));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5 Public GPU & HETERO API: czm
// ---------------------------------------------------------------------------

static bm_status czm_validate_bufs(
    id<MTLDevice> dev, bm_fracture_buf delta_in, bm_fracture_buf mat_in,
    bm_fracture_buf hist_io, bm_fracture_buf traction_out,
    bm_fracture_buf tangent_out, bm_fracture_buf summary,
    const bm_fracture_czm_params *params, int *any_priv_out)
{
    uint32_t N = params->n_points;
    int sh = (params->flags & BM_FRACTURE_CZM_FLAG_SHARED_MAT) != 0u;
    size_t mat_n = sh ? 1u : (size_t)N;

    id<MTLBuffer> b_dl = (__bridge id<MTLBuffer>)delta_in.buf;
    id<MTLBuffer> b_mt = (__bridge id<MTLBuffer>)mat_in.buf;
    id<MTLBuffer> b_hi = (__bridge id<MTLBuffer>)hist_io.buf;
    id<MTLBuffer> b_tr = (__bridge id<MTLBuffer>)traction_out.buf;
    id<MTLBuffer> b_kt = (__bridge id<MTLBuffer>)tangent_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_dl, delta_in.off, (size_t)N * 16u) ||
        !check_range(dev, b_mt, mat_in.off, mat_n * 32u) ||
        !check_range(dev, b_hi, hist_io.off, (size_t)N * 8u) ||
        !check_range(dev, b_tr, traction_out.off, (size_t)N * 16u)) {
        return BM_ERR_ARG;
    }
    if (b_kt != nil &&
        !check_range(dev, b_kt, tangent_out.off, (size_t)N * 36u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, FR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const fr_mtl_range outs[] = {
        {b_hi, hist_io.off, (size_t)N * 8u},
        {b_tr, traction_out.off, (size_t)N * 16u},
        {b_kt, tangent_out.off, b_kt != nil ? (size_t)N * 36u : 0u},
        {b_sm, summary.off, b_sm != nil ? FR_SUM_BYTES : 0u},
    };
    const fr_mtl_range ins[] = {
        {b_dl, delta_in.off, (size_t)N * 16u},
        {b_mt, mat_in.off, mat_n * 32u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_dl) || is_private_buf(b_mt) ||
                        is_private_buf(b_hi) || is_private_buf(b_tr) ||
                        is_private_buf(b_kt) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status czm_encode_range(
    bm_gpu_fracture *ctx, id<MTLCommandBuffer> cb, BmFrScratch *sc,
    bm_fracture_buf delta_in, bm_fracture_buf mat_in, bm_fracture_buf hist_io,
    bm_fracture_buf traction_out, bm_fracture_buf tangent_out,
    bm_fracture_buf summary, const bm_fracture_czm_params *params,
    uint32_t b0, uint32_t b1, int want_diag, int is_sync)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0;
    fr_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(FrStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const fr_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, 32u) || !pso_fits(c, K_CZM_VAL, 256u) ||
        !pso_fits(c, K_CZM_EVAL, 256u) || !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    if (is_sync) memset(stat_buf.contents, 0, sizeof(FrStatHost));

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    if (!is_sync) {
        uint32_t zcnt = (uint32_t)(sizeof(FrStatHost) / sizeof(uint32_t));
        [enc setComputePipelineState:c->pso[K_ZERO_U32]];
        [enc setBuffer:stat_buf offset:0 atIndex:0];
        [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    FrCzmP cp;
    memset(&cp, 0, sizeof cp);
    cp.b_start = b0; cp.b_end = b1;
    cp.is_bilin = (params->model == BM_FRACTURE_CZM_BILINEAR) ? 1u : 0u;
    cp.mask = ((params->flags & BM_FRACTURE_CZM_FLAG_SHARED_MAT) ? 1u : 0u) |
              (tangent_out.buf != NULL ? 2u : 0u);

    id<MTLBuffer> b_dl = (__bridge id<MTLBuffer>)delta_in.buf;
    id<MTLBuffer> b_mt = (__bridge id<MTLBuffer>)mat_in.buf;
    id<MTLBuffer> b_hi = (__bridge id<MTLBuffer>)hist_io.buf;
    id<MTLBuffer> b_tr = (__bridge id<MTLBuffer>)traction_out.buf;
    id<MTLBuffer> b_kt = tangent_out.buf ? (__bridge id<MTLBuffer>)tangent_out.buf : dummy;
    size_t off_kt = tangent_out.buf ? tangent_out.off : 0u;

    MTLSize g = MTLSizeMake(div_up(span, 256u), 1u, 1u);
    MTLSize tg = MTLSizeMake(256u, 1u, 1u);

    [enc setComputePipelineState:c->pso[K_CZM_EVAL]];
    [enc setBuffer:b_dl offset:delta_in.off atIndex:0];
    [enc setBuffer:b_mt offset:mat_in.off atIndex:1];
    [enc setBuffer:b_hi offset:hist_io.off atIndex:2];
    [enc setBuffer:b_tr offset:traction_out.off atIndex:3];
    [enc setBuffer:b_kt offset:off_kt atIndex:4];
    [enc setBuffer:stat_buf offset:0 atIndex:5];
    [enc setBytes:&cp length:sizeof cp atIndex:6];
    [enc dispatchThreadgroups:g threadsPerThreadgroup:tg];

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {span * 4u, 1u, span, (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:b_tr offset:traction_out.off + (size_t)b0 * 16u atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:tg];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_fracture_czm_f32_encode(
    bm_gpu_fracture *ctx, void *cb_ptr, bm_fracture_buf delta_in,
    bm_fracture_buf mat_in, bm_fracture_buf hist_io,
    bm_fracture_buf traction_out, bm_fracture_buf tangent_out,
    bm_fracture_buf summary, const bm_fracture_czm_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_fracture_czm_params_check(params);
    if (st != BM_OK) return st;
    st = czm_validate_bufs(ctx->dev, delta_in, mat_in, hist_io, traction_out,
                           tangent_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmFrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = czm_encode_range(ctx, cb, sc, delta_in, mat_in, hist_io, traction_out,
                          tangent_out, summary, params, 0u, params->n_points, 0,
                          0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_fracture_czm_f32(
    bm_gpu_fracture *ctx, bm_fracture_buf delta_in, bm_fracture_buf mat_in,
    bm_fracture_buf hist_io, bm_fracture_buf traction_out,
    bm_fracture_buf tangent_out, const bm_fracture_czm_params *params,
    bm_fracture_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_fracture_czm_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_fracture_buf null_b = {NULL, 0u};
    st = czm_validate_bufs(ctx->dev, delta_in, mat_in, hist_io, traction_out,
                           tangent_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_fracture_mode eff = ctx->mode;
    if ((eff == BM_FRACTURE_CPU || eff == BM_FRACTURE_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t N = params->n_points;
    if (eff == BM_FRACTURE_AUTO) {
        if (any_priv) eff = BM_FRACTURE_GPU;
        else if (N >= 65536u) eff = BM_FRACTURE_HETERO;
        else if (N >= 4096u) eff = BM_FRACTURE_GPU;
        else eff = BM_FRACTURE_CPU;
    }

    const float *p_dl = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)delta_in.buf).contents + delta_in.off);
    const float *p_mt = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)mat_in.buf).contents + mat_in.off);
    float *p_hi = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)hist_io.buf).contents + hist_io.off);
    float *p_tr = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)traction_out.buf).contents + traction_out.off);
    float *p_kt = (!any_priv && tangent_out.buf) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)tangent_out.buf).contents + tangent_out.off) : NULL;

    if (eff == BM_FRACTURE_CPU) {
        return bm_cpu_fracture_czm_f32(p_dl, p_mt, p_hi, p_tr, p_kt, params,
                                       info);
    }

    uint32_t g_cnt = N;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.80;
    if (eff == BM_FRACTURE_HETERO) {
        int off_aligned = ((hist_io.off & 127u) == 0u) &&
                          ((traction_out.off & 127u) == 0u) &&
                          (tangent_out.buf == NULL || (tangent_out.off & 127u) == 0u);
        uint64_t step = lcm_u64(cacheline_step_u64(8ull), cacheline_step_u64(16ull));
        if (tangent_out.buf != NULL) {
            step = lcm_u64(step, cacheline_step_u64(36ull));
        }
        key = fr_shape_key(FROP_CZM, N, params->model, params->flags,
                           tangent_out.buf ? 1ull : 0ull);
        double frac = hetero_choose_frac(ctx, FROP_CZM, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = off_aligned ? hetero_align_cut(N, frac, step, force_int) : N;
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_fracture_czm_f32(p_dl, p_mt, p_hi, p_tr, p_kt, params,
                                         info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, FROP_CZM, key, 0u, N, 0.0, (double)(t1 - t0),
                              (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = N - g_cnt;
    BmFrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = czm_encode_range(ctx, cb, sc, delta_in, mat_in, hist_io, traction_out,
                          tangent_out, null_b, params, 0u, g_cnt,
                          (info != NULL && any_priv) ? 1 : 0, 1);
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
        cpu_st = bm_fracture_cpu_czm_range(
            p_dl, p_mt, p_hi, p_tr, p_kt, params, g_cnt, N,
            info ? &c_tot : NULL, info ? &c_sc : NULL, info ? &c_ss : NULL,
            info ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > FR_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    int have_hw_gpu_ns = 0;
    if (info != NULL || (eff == BM_FRACTURE_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        have_hw_gpu_ns = (g1 > g0 && g0 > 0.0);
        gpu_ns = have_hw_gpu_ns ? (g1 - g0) * 1e9 : (double)(wall1 - wall0);
    }
    FrStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_FRACTURE_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, FROP_CZM, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && !have_hw_gpu_ns);
    }
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0, wd_tot = 0.0;
        if (any_priv) {
            g_tot = (double)st_out.total_val; g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss; g_pk = (double)st_out.peak_val;
        } else {
            host_rms_peak_f32(p_tr, (size_t)g_cnt * 4u, 1u, &g_tot, &g_sc, &g_ss,
                              &g_pk);
            for (uint32_t i = 0u; i < N; i++) wd_tot += (double)p_tr[4u * i + 3u];
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt; info->cpu_items = c_cnt;
        info->total_value = g_tot + c_tot;
        info->aux_value = wd_tot;
        info->output_rms = sc_m * sqrt(ss_m / ((double)N * 4.0));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6 Public GPU API: contact (Single-CB 2D FFT Boussinesq-Cerruti)
// ---------------------------------------------------------------------------

static uint32_t log2_pow2_u32(uint32_t v)
{
    uint32_t r = 0u;
    while (v > 1u) { v >>= 1; r++; }
    return r;
}

static bm_status cnt_validate_bufs(
    id<MTLDevice> dev, bm_fracture_buf gap0_in, bm_fracture_buf p_io,
    bm_fracture_buf u_out, bm_fracture_buf gap_out,
    bm_fracture_buf subsurface_out, bm_fracture_buf summary,
    const bm_fracture_contact_params *params, int *any_priv_out)
{
    size_t nn = (size_t)params->nx * params->ny;
    id<MTLBuffer> b_g0 = (__bridge id<MTLBuffer>)gap0_in.buf;
    id<MTLBuffer> b_p  = (__bridge id<MTLBuffer>)p_io.buf;
    id<MTLBuffer> b_u  = (__bridge id<MTLBuffer>)u_out.buf;
    id<MTLBuffer> b_go = (__bridge id<MTLBuffer>)gap_out.buf;
    id<MTLBuffer> b_sb = (__bridge id<MTLBuffer>)subsurface_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_g0, gap0_in.off, nn * 4u) ||
        !check_range(dev, b_p, p_io.off, nn * 4u) ||
        !check_range(dev, b_u, u_out.off, nn * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_go != nil && !check_range(dev, b_go, gap_out.off, nn * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sb != nil && !check_range(dev, b_sb, subsurface_out.off, nn * 8u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, FR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const fr_mtl_range outs[] = {
        {b_p, p_io.off, nn * 4u},
        {b_u, u_out.off, nn * 4u},
        {b_go, gap_out.off, b_go != nil ? nn * 4u : 0u},
        {b_sb, subsurface_out.off, b_sb != nil ? nn * 8u : 0u},
        {b_sm, summary.off, b_sm != nil ? FR_SUM_BYTES : 0u},
    };
    const fr_mtl_range ins[] = {{b_g0, gap0_in.off, nn * 4u}};
    if (check_mtl_overlaps(outs, 5u, ins, 1u)) return BM_ERR_ARG;

    if (b_sb != nil &&
        !(isfinite(params->z_sub) && params->z_sub >= 1.17549435e-38f &&
          isfinite(1.0f / params->z_sub))) {
        return BM_ERR_RANGE;
    }

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_g0) || is_private_buf(b_p) ||
                        is_private_buf(b_u) || is_private_buf(b_go) ||
                        is_private_buf(b_sb) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static void encode_cnt_fft_conv(
    id<MTLComputeCommandEncoder> enc, const fr_gpu_cache *c,
    id<MTLBuffer> in_buf, size_t in_off, id<MTLBuffer> spec_buf,
    id<MTLBuffer> spec_t_buf, id<MTLBuffer> khat_buf, id<MTLBuffer> out_buf,
    size_t out_off, id<MTLBuffer> cs_buf, id<MTLBuffer> stat_buf,
    const FrCntP *cp, uint32_t mflag)
{
    uint32_t tx = cp->mx / 2u < 256u ? cp->mx / 2u : 256u;
    uint32_t ty = cp->my / 2u < 256u ? cp->my / 2u : 256u;
    size_t sm_x = (size_t)cp->mx * 8u;
    size_t sm_y = (size_t)cp->my * 8u;
    uint32_t ny_half = cp->ny / 2u;

    [enc setComputePipelineState:c->pso[K_CNT_FFT_FWD_X]];
    [enc setBuffer:in_buf offset:in_off atIndex:0];
    [enc setBuffer:spec_buf offset:0 atIndex:1];
    [enc setBuffer:cs_buf offset:0 atIndex:2];
    [enc setBuffer:stat_buf offset:0 atIndex:3];
    [enc setBytes:cp length:sizeof *cp atIndex:4];
    [enc setBytes:&mflag length:sizeof mflag atIndex:5];
    [enc setThreadgroupMemoryLength:sm_x atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(ny_half, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];

    uint32_t d_fwd[4] = {cp->ny, cp->hx, mflag, 0u};
    [enc setComputePipelineState:c->pso[K_CNT_TRANSPOSE_F2]];
    [enc setBuffer:spec_buf offset:0 atIndex:0];
    [enc setBuffer:spec_t_buf offset:0 atIndex:1];
    [enc setBuffer:cs_buf offset:0 atIndex:2];
    [enc setBuffer:stat_buf offset:0 atIndex:3];
    [enc setBytes:d_fwd length:sizeof d_fwd atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(cp->hx, 16u), div_up(cp->ny, 16u), 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    [enc setComputePipelineState:c->pso[K_CNT_FFT_COL_MUL]];
    [enc setBuffer:spec_t_buf offset:0 atIndex:0];
    [enc setBuffer:khat_buf offset:0 atIndex:1];
    [enc setBuffer:cs_buf offset:0 atIndex:2];
    [enc setBuffer:stat_buf offset:0 atIndex:3];
    [enc setBytes:cp length:sizeof *cp atIndex:4];
    [enc setBytes:&mflag length:sizeof mflag atIndex:5];
    [enc setThreadgroupMemoryLength:sm_y atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(cp->hx, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];

    uint32_t d_inv[4] = {cp->hx, cp->ny, mflag, 0u};
    [enc setComputePipelineState:c->pso[K_CNT_TRANSPOSE_F2]];
    [enc setBuffer:spec_t_buf offset:0 atIndex:0];
    [enc setBuffer:spec_buf offset:0 atIndex:1];
    [enc setBuffer:cs_buf offset:0 atIndex:2];
    [enc setBuffer:stat_buf offset:0 atIndex:3];
    [enc setBytes:d_inv length:sizeof d_inv atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(cp->ny, 16u), div_up(cp->hx, 16u), 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    [enc setComputePipelineState:c->pso[K_CNT_FFT_INV_X]];
    [enc setBuffer:spec_buf offset:0 atIndex:0];
    [enc setBuffer:out_buf offset:out_off atIndex:1];
    [enc setBuffer:cs_buf offset:0 atIndex:2];
    [enc setBuffer:stat_buf offset:0 atIndex:3];
    [enc setBytes:cp length:sizeof *cp atIndex:4];
    [enc setBytes:&mflag length:sizeof mflag atIndex:5];
    [enc setThreadgroupMemoryLength:sm_x atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(ny_half, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];
}

static bm_status cnt_encode_core(
    bm_gpu_fracture *ctx, id<MTLCommandBuffer> cb, BmFrScratch *sc,
    bm_fracture_buf gap0_in, bm_fracture_buf p_io, bm_fracture_buf u_out,
    bm_fracture_buf gap_out, bm_fracture_buf subsurface_out,
    bm_fracture_buf summary, const bm_fracture_contact_params *params,
    int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t nx = params->nx, ny = params->ny;
    uint32_t mx = 2u * nx, my = 2u * ny, hx = nx + 1u;
    size_t nn = (size_t)nx * ny;
    uint32_t n_tgs = div_up((uint32_t)nn, 256u);

    id<MTLBuffer> khat_buf = get_or_build_khat(ctx, nx, ny, params->dx,
                                               params->dy, params->e_star);
    if (khat_buf == nil) return BM_ERR_MEMORY;

    int has_sub = (subsurface_out.buf != NULL);
    fr_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)my * hx * 8u; // spec [my * hx float2]
    need.priv[SC_13] = (size_t)ny * hx * 8u; // spec_T [hx * ny float2]
    need.priv[SC_1] = nn * 4u;              // g_v
    need.priv[SC_2] = nn * 4u;              // t_v
    need.priv[SC_3] = nn * 4u;              // r_v
    need.priv[SC_4] = (size_t)n_tgs * 16u;  // partials [float4]
    need.priv[SC_5] = sizeof(FrCntStateHost);
    if (has_sub) {
        need.priv[SC_6] = (size_t)my * hx * 8u; // sspec
        need.priv[SC_7] = nn * 4u;              // s0
        need.priv[SC_8] = nn * 4u;              // s1
        need.priv[SC_9] = nn * 4u;              // s2
        need.priv[SC_10] = nn * 4u;             // s3
        need.priv[SC_11] = nn * 4u;             // s4
        need.priv[SC_12] = nn * 4u;             // s5
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(FrStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const fr_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, 32u) || !pso_fits(c, K_CNT_VAL, 256u) ||
        !pso_fits_sg32(c, K_CNT_INIT_FIN, 32u) ||
        !pso_fits(c, K_CNT_INIT_P, 256u) ||
        !pso_fits(c, K_CNT_FFT_FWD_X, 256u) ||
        !pso_fits(c, K_CNT_TRANSPOSE_F2, 256u) ||
        !pso_fits(c, K_CNT_FFT_COL_MUL, 256u) ||
        !pso_fits(c, K_CNT_FFT_INV_X, 256u) ||
        !pso_fits(c, K_CNT_GAP_SUM, 256u) ||
        !pso_fits_sg32(c, K_CNT_DELTA, 32u) ||
        !pso_fits(c, K_CNT_RES_G, 256u) ||
        !pso_fits_sg32(c, K_CNT_THETA, 32u) ||
        !pso_fits(c, K_CNT_UPD_T, 256u) ||
        !pso_fits(c, K_CNT_RBAR_RED, 256u) ||
        !pso_fits_sg32(c, K_CNT_RBAR_FIN, 32u) ||
        !pso_fits(c, K_CNT_TAU_RED, 256u) ||
        !pso_fits_sg32(c, K_CNT_TAU_FIN, 32u) ||
        !pso_fits(c, K_CNT_UPD_P, 256u) ||
        !pso_fits_sg32(c, K_CNT_PSCALE_FIN, 32u) ||
        !pso_fits(c, K_CNT_APPLY_PU, 256u) ||
        !pso_fits(c, K_CNT_FINAL_DELTA, 256u) ||
        !pso_fits_sg32(c, K_CNT_FINAL_DELTA_FIN, 32u) ||
        !pso_fits(c, K_CNT_FINAL_GAP, 256u) ||
        !pso_fits(c, K_CNT_SUB_FWD_Y, 256u) ||
        !pso_fits(c, K_CNT_SUB_COL_INV, 256u) ||
        !pso_fits(c, K_CNT_SUB_VM_TAU, 256u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> spec_buf = sc->_priv[SC_0];
    id<MTLBuffer> spec_t_buf = sc->_priv[SC_13];
    id<MTLBuffer> g_buf = sc->_priv[SC_1];
    id<MTLBuffer> t_buf = sc->_priv[SC_2];
    id<MTLBuffer> r_buf = sc->_priv[SC_3];
    id<MTLBuffer> part_buf = sc->_priv[SC_4];
    id<MTLBuffer> cs_buf = sc->_priv[SC_5];

    uint32_t zcnt = (uint32_t)(sizeof(FrStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    uint32_t cscnt = (uint32_t)(sizeof(FrCntStateHost) / sizeof(uint32_t));
    [enc setBuffer:cs_buf offset:0 atIndex:0];
    [enc setBytes:&cscnt length:sizeof cscnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    FrCntP cp;
    memset(&cp, 0, sizeof cp);
    cp.nx = nx; cp.ny = ny; cp.mx = mx; cp.my = my; cp.hx = hx;
    cp.log2_mx = log2_pow2_u32(mx); cp.log2_my = log2_pow2_u32(my);
    cp.n_tgs = n_tgs;
    cp.is_load = (params->control == BM_FRACTURE_CONTACT_LOAD) ? 1u : 0u;
    cp.fixed_it = (params->flags & BM_FRACTURE_CNT_FLAG_FIXED_ITERS) ? 1u : 0u;
    cp.mask = (gap_out.buf != NULL ? 1u : 0u) | (has_sub ? 2u : 0u) |
              (want_diag ? 4u : 0u);
    cp.dx = params->dx; cp.dy = params->dy; cp.cell_a = params->dx * params->dy;
    cp.e_star = params->e_star; cp.nu = params->poisson;
    cp.target_load = params->target_load; cp.indentation = params->indentation;
    cp.z_sub = params->z_sub;
    cp.tol = params->tol > 0.0f ? params->tol : 1e-5f;

    id<MTLBuffer> b_g0 = (__bridge id<MTLBuffer>)gap0_in.buf;
    id<MTLBuffer> b_p  = (__bridge id<MTLBuffer>)p_io.buf;
    id<MTLBuffer> b_u  = (__bridge id<MTLBuffer>)u_out.buf;
    id<MTLBuffer> b_go = gap_out.buf ? (__bridge id<MTLBuffer>)gap_out.buf : dummy;
    size_t off_go = gap_out.buf ? gap_out.off : 0u;

    MTLSize tg1d = MTLSizeMake(256u, 1u, 1u);
    MTLSize tg32 = MTLSizeMake(32u, 1u, 1u);
    MTLSize g_nn = MTLSizeMake(n_tgs, 1u, 1u);
    MTLSize g_one = MTLSizeMake(1u, 1u, 1u);

    // Validate & initialize pressure
    [enc setComputePipelineState:c->pso[K_CNT_VAL]];
    [enc setBuffer:b_g0 offset:gap0_in.off atIndex:0];
    [enc setBuffer:b_p offset:p_io.off atIndex:1];
    [enc setBuffer:t_buf offset:0 atIndex:2];
    [enc setBuffer:part_buf offset:0 atIndex:3];
    [enc setBuffer:stat_buf offset:0 atIndex:4];
    [enc setBytes:&cp length:sizeof cp atIndex:5];
    [enc dispatchThreadgroups:g_nn threadsPerThreadgroup:tg1d];

    [enc setComputePipelineState:c->pso[K_CNT_INIT_FIN]];
    [enc setBuffer:part_buf offset:0 atIndex:0];
    [enc setBuffer:cs_buf offset:0 atIndex:1];
    [enc setBuffer:stat_buf offset:0 atIndex:2];
    [enc setBytes:&cp length:sizeof cp atIndex:3];
    [enc dispatchThreadgroups:g_one threadsPerThreadgroup:tg32];

    if (cp.is_load) {
        [enc setComputePipelineState:c->pso[K_CNT_INIT_P]];
        [enc setBuffer:b_p offset:p_io.off atIndex:0];
        [enc setBuffer:cs_buf offset:0 atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc dispatchThreadgroups:g_nn threadsPerThreadgroup:tg1d];
    }

    // Initial u = K * p
    encode_cnt_fft_conv(enc, c, b_p, p_io.off, spec_buf, spec_t_buf, khat_buf,
                        b_u, u_out.off, cs_buf, stat_buf, &cp, 0u);

    // Polonsky-Keer PCG loop inside the SAME single command buffer
    for (uint32_t it = 0u; it < params->max_iters; it++) {
        [enc setComputePipelineState:c->pso[K_CNT_GAP_SUM]];
        [enc setBuffer:b_u offset:u_out.off atIndex:0];
        [enc setBuffer:b_g0 offset:gap0_in.off atIndex:1];
        [enc setBuffer:b_p offset:p_io.off atIndex:2];
        [enc setBuffer:g_buf offset:0 atIndex:3];
        [enc setBuffer:part_buf offset:0 atIndex:4];
        [enc setBuffer:cs_buf offset:0 atIndex:5];
        [enc setBuffer:stat_buf offset:0 atIndex:6];
        [enc setBytes:&cp length:sizeof cp atIndex:7];
        [enc dispatchThreadgroups:g_nn threadsPerThreadgroup:tg1d];

        [enc setComputePipelineState:c->pso[K_CNT_DELTA]];
        [enc setBuffer:part_buf offset:0 atIndex:0];
        [enc setBuffer:cs_buf offset:0 atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc dispatchThreadgroups:g_one threadsPerThreadgroup:tg32];

        [enc setComputePipelineState:c->pso[K_CNT_RES_G]];
        [enc setBuffer:g_buf offset:0 atIndex:0];
        [enc setBuffer:b_p offset:p_io.off atIndex:1];
        [enc setBuffer:part_buf offset:0 atIndex:2];
        [enc setBuffer:cs_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&cp length:sizeof cp atIndex:5];
        [enc dispatchThreadgroups:g_nn threadsPerThreadgroup:tg1d];

        [enc setComputePipelineState:c->pso[K_CNT_THETA]];
        [enc setBuffer:part_buf offset:0 atIndex:0];
        [enc setBuffer:cs_buf offset:0 atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc setBytes:&it length:sizeof it atIndex:4];
        [enc dispatchThreadgroups:g_one threadsPerThreadgroup:tg32];

        [enc setComputePipelineState:c->pso[K_CNT_UPD_T]];
        [enc setBuffer:g_buf offset:0 atIndex:0];
        [enc setBuffer:b_p offset:p_io.off atIndex:1];
        [enc setBuffer:t_buf offset:0 atIndex:2];
        [enc setBuffer:cs_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&cp length:sizeof cp atIndex:5];
        [enc dispatchThreadgroups:g_nn threadsPerThreadgroup:tg1d];

        // r = K * t (skip if done)
        encode_cnt_fft_conv(enc, c, t_buf, 0u, spec_buf, spec_t_buf, khat_buf,
                            r_buf, 0u, cs_buf, stat_buf, &cp, 1u);

        if (cp.is_load) {
            [enc setComputePipelineState:c->pso[K_CNT_RBAR_RED]];
            [enc setBuffer:r_buf offset:0 atIndex:0];
            [enc setBuffer:b_p offset:p_io.off atIndex:1];
            [enc setBuffer:part_buf offset:0 atIndex:2];
            [enc setBuffer:cs_buf offset:0 atIndex:3];
            [enc setBuffer:stat_buf offset:0 atIndex:4];
            [enc setBytes:&cp length:sizeof cp atIndex:5];
            [enc dispatchThreadgroups:g_nn threadsPerThreadgroup:tg1d];

            [enc setComputePipelineState:c->pso[K_CNT_RBAR_FIN]];
            [enc setBuffer:part_buf offset:0 atIndex:0];
            [enc setBuffer:cs_buf offset:0 atIndex:1];
            [enc setBuffer:stat_buf offset:0 atIndex:2];
            [enc setBytes:&cp length:sizeof cp atIndex:3];
            [enc dispatchThreadgroups:g_one threadsPerThreadgroup:tg32];
        }

        [enc setComputePipelineState:c->pso[K_CNT_TAU_RED]];
        [enc setBuffer:g_buf offset:0 atIndex:0];
        [enc setBuffer:t_buf offset:0 atIndex:1];
        [enc setBuffer:r_buf offset:0 atIndex:2];
        [enc setBuffer:part_buf offset:0 atIndex:3];
        [enc setBuffer:cs_buf offset:0 atIndex:4];
        [enc setBuffer:stat_buf offset:0 atIndex:5];
        [enc setBytes:&cp length:sizeof cp atIndex:6];
        [enc dispatchThreadgroups:g_nn threadsPerThreadgroup:tg1d];

        [enc setComputePipelineState:c->pso[K_CNT_TAU_FIN]];
        [enc setBuffer:part_buf offset:0 atIndex:0];
        [enc setBuffer:cs_buf offset:0 atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc dispatchThreadgroups:g_one threadsPerThreadgroup:tg32];

        [enc setComputePipelineState:c->pso[K_CNT_UPD_P]];
        [enc setBuffer:b_p offset:p_io.off atIndex:0];
        [enc setBuffer:t_buf offset:0 atIndex:1];
        [enc setBuffer:part_buf offset:0 atIndex:2];
        [enc setBuffer:cs_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&cp length:sizeof cp atIndex:5];
        [enc dispatchThreadgroups:g_nn threadsPerThreadgroup:tg1d];

        [enc setComputePipelineState:c->pso[K_CNT_PSCALE_FIN]];
        [enc setBuffer:part_buf offset:0 atIndex:0];
        [enc setBuffer:cs_buf offset:0 atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&cp length:sizeof cp atIndex:3];
        [enc dispatchThreadgroups:g_one threadsPerThreadgroup:tg32];

        [enc setComputePipelineState:c->pso[K_CNT_APPLY_PU]];
        [enc setBuffer:b_p offset:p_io.off atIndex:0];
        [enc setBuffer:b_u offset:u_out.off atIndex:1];
        [enc setBuffer:r_buf offset:0 atIndex:2];
        [enc setBuffer:cs_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&cp length:sizeof cp atIndex:5];
        [enc dispatchThreadgroups:g_nn threadsPerThreadgroup:tg1d];

        // Recompute u = K * p only if active set changed / clipped
        encode_cnt_fft_conv(enc, c, b_p, p_io.off, spec_buf, spec_t_buf,
                            khat_buf, b_u, u_out.off, cs_buf, stat_buf, &cp,
                            2u);
    }

    // Final exact u = K * p if last iteration skipped recompute
    encode_cnt_fft_conv(enc, c, b_p, p_io.off, spec_buf, spec_t_buf, khat_buf,
                        b_u, u_out.off, cs_buf, stat_buf, &cp, 3u);

    // Final indentation delta, active count, output finiteness & optional gap_out
    [enc setComputePipelineState:c->pso[K_CNT_FINAL_DELTA]];
    [enc setBuffer:b_u offset:u_out.off atIndex:0];
    [enc setBuffer:b_g0 offset:gap0_in.off atIndex:1];
    [enc setBuffer:b_p offset:p_io.off atIndex:2];
    [enc setBuffer:part_buf offset:0 atIndex:3];
    [enc setBuffer:stat_buf offset:0 atIndex:4];
    [enc setBytes:&cp length:sizeof cp atIndex:5];
    [enc dispatchThreadgroups:g_nn threadsPerThreadgroup:tg1d];

    [enc setComputePipelineState:c->pso[K_CNT_FINAL_DELTA_FIN]];
    [enc setBuffer:part_buf offset:0 atIndex:0];
    [enc setBuffer:cs_buf offset:0 atIndex:1];
    [enc setBuffer:stat_buf offset:0 atIndex:2];
    [enc setBytes:&cp length:sizeof cp atIndex:3];
    [enc dispatchThreadgroups:g_one threadsPerThreadgroup:tg32];

    if (gap_out.buf != NULL) {
        [enc setComputePipelineState:c->pso[K_CNT_FINAL_GAP]];
        [enc setBuffer:b_u offset:u_out.off atIndex:0];
        [enc setBuffer:b_g0 offset:gap0_in.off atIndex:1];
        [enc setBuffer:b_go offset:off_go atIndex:2];
        [enc setBuffer:cs_buf offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&cp length:sizeof cp atIndex:5];
        [enc dispatchThreadgroups:g_nn threadsPerThreadgroup:tg1d];
    }

    if (has_sub) {
        uint32_t tx = mx / 2u < 256u ? mx / 2u : 256u;
        uint32_t ty = my / 2u < 256u ? my / 2u : 256u;
        size_t sm_x = (size_t)mx * 8u, sm_y = (size_t)my * 8u;
        uint32_t mf0 = 0u;
        id<MTLBuffer> sspec_buf = sc->_priv[SC_6];

        // Forward 2D R2C FFT of p_io into spec_buf (2 real rows per TG)
        [enc setComputePipelineState:c->pso[K_CNT_FFT_FWD_X]];
        [enc setBuffer:b_p offset:p_io.off atIndex:0];
        [enc setBuffer:spec_buf offset:0 atIndex:1];
        [enc setBuffer:cs_buf offset:0 atIndex:2];
        [enc setBuffer:stat_buf offset:0 atIndex:3];
        [enc setBytes:&cp length:sizeof cp atIndex:4];
        [enc setBytes:&mf0 length:sizeof mf0 atIndex:5];
        [enc setThreadgroupMemoryLength:sm_x atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(ny / 2u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_CNT_SUB_FWD_Y]];
        [enc setBuffer:spec_buf offset:0 atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBytes:&cp length:sizeof cp atIndex:2];
        [enc setThreadgroupMemoryLength:sm_y atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(hx, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];

        for (uint32_t cid = 0u; cid < 6u; cid++) {
            id<MTLBuffer> dst = sc->_priv[SC_7 + cid];
            [enc setComputePipelineState:c->pso[K_CNT_SUB_COL_INV]];
            [enc setBuffer:spec_buf offset:0 atIndex:0];
            [enc setBuffer:sspec_buf offset:0 atIndex:1];
            [enc setBuffer:stat_buf offset:0 atIndex:2];
            [enc setBytes:&cp length:sizeof cp atIndex:3];
            [enc setBytes:&cid length:sizeof cid atIndex:4];
            [enc setThreadgroupMemoryLength:sm_y atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(hx, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_CNT_FFT_INV_X]];
            [enc setBuffer:sspec_buf offset:0 atIndex:0];
            [enc setBuffer:dst offset:0 atIndex:1];
            [enc setBuffer:cs_buf offset:0 atIndex:2];
            [enc setBuffer:stat_buf offset:0 atIndex:3];
            [enc setBytes:&cp length:sizeof cp atIndex:4];
            [enc setBytes:&mf0 length:sizeof mf0 atIndex:5];
            [enc setThreadgroupMemoryLength:sm_x atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(ny / 2u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];
        }

        [enc setComputePipelineState:c->pso[K_CNT_SUB_VM_TAU]];
        for (uint32_t cid = 0u; cid < 6u; cid++) {
            [enc setBuffer:sc->_priv[SC_7 + cid] offset:0 atIndex:cid];
        }
        [enc setBuffer:(__bridge id<MTLBuffer>)subsurface_out.buf
                offset:subsurface_out.off atIndex:6];
        [enc setBuffer:stat_buf offset:0 atIndex:7];
        [enc setBytes:&cp length:sizeof cp atIndex:8];
        [enc dispatchThreadgroups:g_nn threadsPerThreadgroup:tg1d];
    }

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)nn, 1u, (uint32_t)nn,
                           (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:b_p offset:p_io.off atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:g_one threadsPerThreadgroup:tg1d];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_fracture_contact_f32_encode(
    bm_gpu_fracture *ctx, void *cb_ptr, bm_fracture_buf gap0_in,
    bm_fracture_buf p_io, bm_fracture_buf u_out, bm_fracture_buf gap_out,
    bm_fracture_buf subsurface_out, bm_fracture_buf summary,
    const bm_fracture_contact_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_fracture_contact_params_check(params);
    if (st != BM_OK) return st;
    st = cnt_validate_bufs(ctx->dev, gap0_in, p_io, u_out, gap_out,
                           subsurface_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmFrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = cnt_encode_core(ctx, cb, sc, gap0_in, p_io, u_out, gap_out,
                         subsurface_out, summary, params, 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_fracture_contact_f32(
    bm_gpu_fracture *ctx, bm_fracture_buf gap0_in, bm_fracture_buf p_io,
    bm_fracture_buf u_out, bm_fracture_buf gap_out,
    bm_fracture_buf subsurface_out, const bm_fracture_contact_params *params,
    bm_fracture_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_fracture_contact_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_fracture_buf null_b = {NULL, 0u};
    st = cnt_validate_bufs(ctx->dev, gap0_in, p_io, u_out, gap_out,
                           subsurface_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_fracture_mode eff = ctx->mode;
    if ((eff == BM_FRACTURE_CPU || eff == BM_FRACTURE_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    size_t nn = (size_t)params->nx * params->ny;
    if (eff == BM_FRACTURE_AUTO) {
        eff = (any_priv || nn >= 4096u) ? BM_FRACTURE_GPU : BM_FRACTURE_CPU;
    }
    if (eff == BM_FRACTURE_CPU) {
        const float *p_g0 = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)gap0_in.buf).contents + gap0_in.off);
        float *p_p = (float *)((uint8_t *)((__bridge id<MTLBuffer>)p_io.buf).contents + p_io.off);
        float *p_u = (float *)((uint8_t *)((__bridge id<MTLBuffer>)u_out.buf).contents + u_out.off);
        float *p_go = gap_out.buf ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)gap_out.buf).contents + gap_out.off) : NULL;
        float *p_sb = subsurface_out.buf ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)subsurface_out.buf).contents + subsurface_out.off) : NULL;
        return bm_cpu_fracture_contact_f32(p_g0, p_p, p_u, p_go, p_sb, params,
                                           info);
    }

    BmFrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    st = cnt_encode_core(ctx, cb, sc, gap0_in, p_io, u_out, gap_out,
                         subsurface_out, null_b, params, info != NULL ? 1 : 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > FR_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted]; break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9
                                       : (double)(wall1 - wall0);
    }
    FrStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = flags_to_status(st_out.status_flags);
    if (st != BM_OK) return st;

    if (info != NULL) {
        double tot = 0.0, sc_m = 0.0, ss_m = 0.0, pk = 0.0;
        if (any_priv) {
            tot = (double)st_out.total_val; sc_m = (double)st_out.ssq_sc;
            ss_m = (double)st_out.ssq_ss; pk = (double)st_out.peak_val;
        } else {
            const float *p_p = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)p_io.buf).contents + p_io.off);
            host_rms_peak_f32(p_p, nn, 1u, &tot, &sc_m, &ss_m, &pk);
        }
        memset(info, 0, sizeof *info);
        info->gpu_items = (uint32_t)nn;
        info->iters_used = st_out.max_iters;
        info->aux_count = st_out.aux_count;
        info->total_value = tot * (double)params->dx * (double)params->dy;
        info->aux_value = (double)st_out.aux_val;
        info->output_rms = sc_m * sqrt(ss_m / (double)nn);
        info->output_peak = pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}
