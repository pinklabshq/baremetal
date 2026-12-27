// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/combust.h>
#include <baremetal/timing.h>

#define CMB_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range helpers from src/cpu_combust.c for zero-copy concurrent HETERO
CMB_HIDDEN uint32_t bm_combust_pcores(void);
CMB_HIDDEN bm_status bm_combust_cpu_kinetics_range(
    const float *t_in, const float *p_in, const float *y_in,
    const float *nasa7_in, const float *rxn_cfg_in, const float *nu_fwd_in,
    const float *nu_rev_in, const float *tb_eff_in, float *omega_out,
    float *thermo_out, float *sp_thermo_out, float *jac_out,
    const bm_combust_kinetics_params *params, uint32_t c0, uint32_t c1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
CMB_HIDDEN bm_status bm_combust_cpu_ignite_range(
    const float *t_in, const float *p_in, const float *y_in,
    const float *nasa7_in, const float *rxn_cfg_in, const float *nu_fwd_in,
    const float *nu_rev_in, const float *tb_eff_in, float *y_out, float *t_out,
    float *p_out, float *diag_out, const bm_combust_ignite_params *params,
    uint32_t c0, uint32_t c1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);
CMB_HIDDEN bm_status bm_combust_cpu_equil_range(
    const float *t_in, const float *p_in, const float *n0_in,
    const float *nasa7_in, const float *elem_mat_in, float *x_eq_out,
    float *t_eq_out, float *n_eq_out, float *diag_out,
    const bm_combust_equil_params *params, uint32_t s0, uint32_t s1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *it_out);
CMB_HIDDEN bm_status bm_combust_cpu_flame1d_range(
    const float *yf_in, const float *yo_in, const float *yp_in,
    const float *t_in, const float *flame_cfg_in, const float *chi_in,
    float *yf_out, float *yo_out, float *yp_out, float *t_out,
    float *flame_stats_out, const bm_combust_flame1d_params *params,
    uint32_t f0, uint32_t f1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);
CMB_HIDDEN bm_status bm_combust_cpu_detonation_range(
    const float *rho_in, const float *u_in, const float *p_in,
    const float *lam_in, const float *tube_cfg_in, float *rho_out, float *u_out,
    float *p_out, float *lam_out, float *cj_znd_out,
    const bm_combust_detonation_params *params, uint32_t t0, uint32_t t1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
CMB_HIDDEN bm_status bm_combust_cpu_spray_range(
    const float *drop_in, const float *gas_in, const float *soot_in,
    float *drop_out, float *soot_out, const bm_combust_spray_params *params,
    uint32_t d0, uint32_t d1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);

#define CMB_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define CMB_POOL_KEEP 8u
#define CMB_SCRATCH_BUFS 10u
#define CMB_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define CMB_SUM_BYTES ((size_t)BM_COMBUST_SUMMARY_WORDS * sizeof(uint32_t))
#define CMB_ST_NONFINITE 1u
#define CMB_ST_RANGE 2u

#define CMB_HETERO_WINDOW 64u
#define CMB_HETERO_ALONE_TICK 32u
#define CMB_HETERO_MIN_FRAC 0.10
#define CMB_HETERO_MAX_FRAC 0.98
#define CMB_HETERO_HYSTERESIS 0.03
#define CMB_HETERO_RATE_ALPHA 0.50
#define CMB_HETERO_SNAP_RATIO 1.25

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_combust_mode m)
{
    return m >= BM_COMBUST_AUTO && m <= BM_COMBUST_HETERO;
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

typedef struct cmb_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} cmb_mtl_range;

static inline int mtl_ranges_overlap(cmb_mtl_range a, cmb_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const cmb_mtl_range *outs, size_t n_outs,
                              const cmb_mtl_range *ins, size_t n_ins)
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

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & CMB_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & CMB_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline double merge_ssq_rms(float g_sc, float g_ss, double c_sc,
                                   double c_ss, size_t total_n)
{
    if (total_n == 0u) return 0.0;
    double a_sc = (double)g_sc, a_ss = (double)g_ss;
    if (!isfinite(a_sc) || !isfinite(a_ss) || !isfinite(c_sc) ||
        !isfinite(c_ss)) {
        return 0.0;
    }
    if (a_sc == 0.0) {
        return c_sc > 0.0 ? c_sc * sqrt(c_ss / (double)total_n) : 0.0;
    }
    if (c_sc == 0.0) return a_sc * sqrt(a_ss / (double)total_n);
    if (a_sc >= c_sc) {
        double r = c_sc / a_sc;
        return a_sc * sqrt((a_ss + c_ss * (r * r)) / (double)total_n);
    }
    double r = a_sc / c_sc;
    return c_sc * sqrt((c_ss + a_ss * (r * r)) / (double)total_n);
}

typedef struct cmb_out_stride {
    bm_combust_buf buf;
    uint64_t item_bytes;
} cmb_out_stride;

static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const cmb_out_stride *outs,
                                           size_t n_outs)
{
    if (total <= 1u || frac <= 0.0 || frac >= 1.0) return 0u;
    uint32_t target = (uint32_t)(frac * (double)total + 0.5);
    if (target < 1u) target = 1u;
    if (target >= total) target = total - 1u;

    for (uint32_t dist = 0u; dist < total; dist++) {
        uint32_t cands[2];
        uint32_t nc = 0u;
        if (dist == 0u) {
            cands[nc++] = target;
        } else {
            if (target + dist < total) cands[nc++] = target + dist;
            if (target > dist) cands[nc++] = target - dist;
        }
        for (uint32_t ci = 0u; ci < nc; ci++) {
            uint32_t s = cands[ci];
            int ok = 1;
            for (size_t k = 0u; k < n_outs; k++) {
                if (outs[k].buf.buf == NULL || outs[k].item_bytes == 0ull) {
                    continue;
                }
                id<MTLBuffer> mb = (__bridge id<MTLBuffer>)outs[k].buf.buf;
                uintptr_t addr = (uintptr_t)mb.contents + outs[k].buf.off +
                                 (uintptr_t)((uint64_t)s * outs[k].item_bytes);
                if ((addr & 127u) != 0u) {
                    ok = 0;
                    break;
                }
            }
            if (ok) return s;
        }
    }
    return 0u;
}

static inline const float *shared_f32_ro(bm_combust_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline float *shared_f32_rw(bm_combust_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

// ---------------------------------------------------------------------------
// Host / Device Shared Parameter & Status Structs
// ---------------------------------------------------------------------------

typedef struct CombustStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t aux_count;
    uint32_t reserved0;
    float total_val;
    float aux_val;
    float ssq_sc;
    float ssq_ss;
    float peak_val;
    float pad[7];
} CombustStatHost;

_Static_assert(sizeof(CombustStatHost) == 64u, "CombustStatHost must be 64 B");

typedef struct RxnCompactDev {
    float a_inf, b_inf, ea_r_inf, a_0;
    float b_0, ea_r_0, alpha_t, t3;
    float t1, t2, dnu_sum;
    uint32_t meta; // bits: 0..1 type, 2 rev, 3..7 n_fwd, 8..12 n_rev, 13 sparse
    uint32_t fwd_idx[8];
    float fwd_nu[8];
    uint32_t rev_idx[8];
    float rev_nu[8];
} RxnCompactDev;

typedef struct KinP {
    uint32_t c0, c1, ns, nr;
    uint32_t mask, pad0, pad1, pad2;
    // mask bits: 1=has_tb, 2=has_thermo, 4=has_sp_thermo, 8=has_jac, 16=need_met
    float p_ref, ln_p_ref, pad3, pad4;
} KinP;

typedef struct IgnP {
    uint32_t c0, c1, ns, nr;
    uint32_t n_steps, max_substeps, mask, pad0;
    // mask bits: 1=is_uv, 2=adaptive, 4=e_proj, 8=has_tb, 16=has_diag, 32=need_met
    float dt, rtol, atol, p_ref;
    float ln_p_ref, pad1, pad2, pad3;
} IgnP;

typedef struct EqP {
    uint32_t s0, s1, ns, ne;
    uint32_t max_iters, mask, pad0, pad1;
    // mask bits: 1=is_hp, 2=fixed_it, 4=has_neq, 8=has_diag, 16=need_met
    float tol, p_ref, ln_p_ref, t_min;
    float t_max, pad2, pad3, pad4;
} EqP;

typedef struct FlameP {
    uint32_t f0, f1, nx, n_steps;
    uint32_t mask, pad0, pad1, pad2;
    // mask bits: 1=premixed, 2=unimol, 4=frozen, 8=const_chi, 16=const_rho,
    //            32=has_chi, 64=has_stats, 128=need_met
    float dx, dt, lef, leo;
    float lep, pad3, pad4, pad5;
} FlameP;

typedef struct DetP {
    uint32_t t0, t1, nx, n_steps;
    uint32_t bc_mode, mask, stage_mode, pad0;
    // mask bits: 1=first_ord, 2=van_leer, 4=ord2, 8=has_cj, 16=need_met
    float dx, dt, dtdx, dt_h;
} DetP;

typedef struct SprayP {
    uint32_t d0, d1, n_steps, mask;
    // mask bits: 1=stokes, 2=iso_t, 4=no_evap, 8=has_soot, 16=has_soot_out, 32=need_met
    float dt, rho_l, cp_l, lv_heat;
    float t_boil, p_ref, w_vap, w_gas;
    float cp_vap, cp_gas, k_gas, schmidt;
    float prandtl, beta_coag, k_nuc, m_nuc;
    float k_sg, k_ox, cc_coeff, sc_cbrt;
    float pr_cbrt, phi_base, pi_rho_6, pad0;
} SprayP;

// ---------------------------------------------------------------------------
// Runtime-Compiled Pure Compute MSL Source — Part 1:
// Common Helpers + Reduction + Pillar 1 (Chemical Kinetics & NASA-7 Thermo)
// ---------------------------------------------------------------------------

static NSString *combust_metal_source_part1(void)
{
    return
        @"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint ST_NONFINITE = 1u;\n"
        "constant uint ST_RANGE     = 2u;\n"
        "constant float RU_F        = 8.3144626f;\n"
        "constant float LOG10E_F    = 0.4342944819f;\n"
        "constant float LN10_F      = 2.3025850930f;\n"
        "constant float PI_F        = 3.1415926536f;\n"
        "constant float ROS2_GAMMA  = 1.7071067812f;\n"
        "\n"
        "struct CombustStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint aux_count;\n"
        "    uint reserved0;\n"
        "    float total_val;\n"
        "    float aux_val;\n"
        "    float ssq_sc;\n"
        "    float ssq_ss;\n"
        "    float peak_val;\n"
        "    float pad[7];\n"
        "};\n"
        "\n"
        "struct RxnCompactDev {\n"
        "    float a_inf, b_inf, ea_r_inf, a_0;\n"
        "    float b_0, ea_r_0, alpha_t, t3;\n"
        "    float t1, t2, dnu_sum;\n"
        "    uint meta;\n"
        "    uint fwd_idx[8];\n"
        "    float fwd_nu[8];\n"
        "    uint rev_idx[8];\n"
        "    float rev_nu[8];\n"
        "};\n"
        "\n"
        "struct KinP {\n"
        "    uint c0, c1, ns, nr;\n"
        "    uint mask, pad0, pad1, pad2;\n"
        "    float p_ref, ln_p_ref, pad3, pad4;\n"
        "};\n"
        "\n"
        "static inline void cmb_set_st(device CombustStat *st, uint bits) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bits, memory_order_relaxed);\n"
        "}\n"
        "static inline uint cmb_load_st(device CombustStat *st) {\n"
        "    return atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "}\n"
        "static inline bool cmb_pos_ok(float x) {\n"
        "    return isfinite(x) && (x >= 1.17549435e-38f) && isfinite(1.0f / x);\n"
        "}\n"
        "static inline void cmb_ssq_add(thread float &sc, thread float &ss, float v) {\n"
        "    float av = fabs(v);\n"
        "    if (av == 0.0f) return;\n"
        "    if (sc == 0.0f) { sc = av; ss = 1.0f; }\n"
        "    else if (av <= sc) { float r = av / sc; ss += r * r; }\n"
        "    else { float r = sc / av; ss = 1.0f + ss * (r * r); sc = av; }\n"
        "}\n"
        "static inline void cmb_ssq_merge(thread float &sc, thread float &ss, float bsc, float bss) {\n"
        "    if (bsc == 0.0f) return;\n"
        "    if (sc == 0.0f) { sc = bsc; ss = bss; }\n"
        "    else if (bsc <= sc) { float r = bsc / sc; ss += bss * (r * r); }\n"
        "    else { float r = sc / bsc; ss = bss + ss * (r * r); sc = bsc; }\n"
        "}\n"
        "static inline float cmb_pow_nu(float c, float nu) {\n"
        "    if (nu == 1.0f) return c;\n"
        "    if (nu == 2.0f) return c * c;\n"
        "    if (nu == 3.0f) return (c * c) * c;\n"
        "    if (c <= 0.0f) return 0.0f;\n"
        "    return pow(c, nu);\n"
        "}\n"
        "\n"
        "template <typename Ptr>\n"
        "static inline void nasa7_eval(Ptr nk, float T, float lnT,\n"
        "                              thread float &cp_r, thread float &h_rt,\n"
        "                              thread float &s_r, thread float &g_rt) {\n"
        "    uint base = (T < nk[0]) ? 2u : 9u;\n"
        "    float a0 = nk[base + 0u], a1 = nk[base + 1u], a2 = nk[base + 2u];\n"
        "    float a3 = nk[base + 3u], a4 = nk[base + 4u], a5 = nk[base + 5u], a6 = nk[base + 6u];\n"
        "    float T2 = T * T, T3 = T2 * T, T4 = T2 * T2;\n"
        "    cp_r = a0 + T * (a1 + T * (a2 + T * (a3 + T * a4)));\n"
        "    h_rt = a0 + 0.5f * a1 * T + (1.0f / 3.0f) * a2 * T2 +\n"
        "           0.25f * a3 * T3 + 0.2f * a4 * T4 + a5 / T;\n"
        "    s_r  = a0 * lnT + a1 * T + 0.5f * a2 * T2 +\n"
        "           (1.0f / 3.0f) * a3 * T3 + 0.25f * a4 * T4 + a6;\n"
        "    g_rt = h_rt - s_r;\n"
        "}\n"
        "\n"
        "static inline void eval_troe_dev(const device RxnCompactDev &rc, float T, float lnT,\n"
        "                                 float m_conc, bool need_dm, bool need_dt,\n"
        "                                 thread float &kf_out, thread float &dkf_dM,\n"
        "                                 thread float &dlnkf_dT) {\n"
        "    uint rtype = rc.meta & 3u;\n"
        "    float k_inf = rc.a_inf * exp(rc.b_inf * lnT - rc.ea_r_inf / T);\n"
        "    float dln_kinf = rc.b_inf / T + rc.ea_r_inf / (T * T);\n"
        "    if (rtype == 0u) {\n"
        "        kf_out = k_inf; dkf_dM = 0.0f; dlnkf_dT = dln_kinf; return;\n"
        "    }\n"
        "    if (rtype == 1u) {\n"
        "        kf_out = k_inf * m_conc; dkf_dM = k_inf; dlnkf_dT = dln_kinf; return;\n"
        "    }\n"
        "    float k_0 = rc.a_0 * exp(rc.b_0 * lnT - rc.ea_r_0 / T);\n"
        "    float dln_k0 = rc.b_0 / T + rc.ea_r_0 / (T * T);\n"
        "    if (m_conc <= 0.0f || k_0 <= 0.0f || k_inf <= 0.0f) {\n"
        "        kf_out = 0.0f; dkf_dM = k_0; dlnkf_dT = dln_k0; return;\n"
        "    }\n"
        "    float pr = (k_0 * m_conc) / k_inf;\n"
        "    if (!isfinite(pr)) {\n"
        "        if (isinf(pr) && pr > 0.0f && isfinite(k_inf) && isfinite(k_0) && isfinite(m_conc)) {\n"
        "            kf_out = k_inf; dkf_dM = 0.0f; dlnkf_dT = dln_kinf; return;\n"
        "        }\n"
        "        kf_out = NAN; dkf_dM = NAN; dlnkf_dT = NAN; return;\n"
        "    }\n"
        "    float op = 1.0f + pr;\n"
        "    float lind = pr / op;\n"
        "    float dln_lind_dPr = 1.0f / (pr * op);\n"
        "    float F = 1.0f, dlnF_dPr = 0.0f, dlnF_dT_dir = 0.0f;\n"
        "    if (rtype == 3u) {\n"
        "        float e3 = exp(-T / rc.t3);\n"
        "        float e1 = exp(-T / rc.t1);\n"
        "        float e2 = (rc.t2 > 0.0f) ? exp(-rc.t2 / T) : 0.0f;\n"
        "        float fcent = (1.0f - rc.alpha_t) * e3 + rc.alpha_t * e1 + e2;\n"
        "        float fc_cl = (isfinite(fcent) && fcent < 1.0e-30f) ? 1.0e-30f : fcent;\n"
        "        float log10_fc = log(fc_cl) * LOG10E_F;\n"
        "        float cc = -0.4f - 0.67f * log10_fc;\n"
        "        float nn = 0.75f - 1.27f * log10_fc;\n"
        "        float log10_pr = log(pr) * LOG10E_F;\n"
        "        float x = log10_pr + cc;\n"
        "        float den = nn - 0.14f * x;\n"
        "        float u = (fabs(den) > 1.0e-12f) ? (x / den) : 0.0f;\n"
        "        float df = 1.0f + u * u;\n"
        "        float log10_F = (fabs(den) > 1.0e-12f) ? (log10_fc / df) : 0.0f;\n"
        "        F = exp(log10_F * LN10_F);\n"
        "        if ((need_dm || need_dt) && fabs(den) > 1.0e-12f) {\n"
        "            float du_dx = nn / (den * den);\n"
        "            float dlog10F_dx = (-2.0f * log10_fc * u * du_dx) / (df * df);\n"
        "            dlnF_dPr = dlog10F_dx / pr;\n"
        "            if (need_dt && fcent > 1.0e-30f) {\n"
        "                float dfc = -((1.0f - rc.alpha_t) * e3) / rc.t3\n"
        "                            - (rc.alpha_t * e1) / rc.t1\n"
        "                            + ((rc.t2 > 0.0f) ? (e2 * rc.t2) / (T * T) : 0.0f);\n"
        "                float dlfc = (dfc / fcent) * LOG10E_F;\n"
        "                float dc = -0.67f * dlfc, dn = -1.27f * dlfc;\n"
        "                float du_dt = (dc * nn - x * dn) / (den * den);\n"
        "                float dlF_dt = (dlfc * df - 2.0f * log10_fc * u * du_dt) / (df * df);\n"
        "                dlnF_dT_dir = dlF_dt * LN10_F;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    kf_out = k_inf * lind * F;\n"
        "    dkf_dM = need_dm ? (kf_out * (dln_lind_dPr + dlnF_dPr) * (k_0 / k_inf)) : 0.0f;\n"
        "    dlnkf_dT = need_dt ? (dln_kinf + pr * (dln_lind_dPr + dlnF_dPr) * (dln_k0 - dln_kinf) + dlnF_dT_dir) : 0.0f;\n"
        "}\n"
        "\n"
        "kernel void k_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                       constant uint &n [[buffer(1)]],\n"
        "                       uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void k_write_summary(device CombustStat *st [[buffer(0)]],\n"
        "                            device uint *out [[buffer(1)]],\n"
        "                            constant uint2 &meta [[buffer(2)]],\n"
        "                            uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u) return;\n"
        "    uint sf = cmb_load_st(st);\n"
        "    float code = (sf & ST_NONFINITE) ? 1.0f : ((sf & ST_RANGE) ? 2.0f : 0.0f);\n"
        "    float rms = 0.0f;\n"
        "    if (sf == 0u && meta.y > 0u && st->ssq_sc > 0.0f && isfinite(st->ssq_sc) && isfinite(st->ssq_ss)) {\n"
        "        rms = st->ssq_sc * sqrt(st->ssq_ss / (float)meta.y);\n"
        "    }\n"
        "    out[0] = as_type<uint>(st->total_val);\n"
        "    out[1] = as_type<uint>(st->aux_val);\n"
        "    out[2] = as_type<uint>(st->peak_val);\n"
        "    out[3] = as_type<uint>(code);\n"
        "    out[4] = meta.x;\n"
        "    out[5] = atomic_load_explicit(&st->aux_count, memory_order_relaxed);\n"
        "    out[6] = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
        "    out[7] = 0u;\n"
        "    out[8] = as_type<uint>(st->ssq_sc);\n"
        "    out[9] = as_type<uint>(st->ssq_ss);\n"
        "    out[10] = as_type<uint>(rms);\n"
        "    out[11] = sf;\n"
        "}\n"
        "\n"
        "kernel void k_reduce_batch_met(const device float *part [[buffer(0)]],\n"
        "                               device CombustStat *st [[buffer(1)]],\n"
        "                               constant uint4 &meta [[buffer(2)]],\n"
        "                               uint sgt [[thread_index_in_simdgroup]]) {\n"
        "    if (simd_broadcast(cmb_load_st(st) != 0u ? 1u : 0u, 0)) return;\n"
        "    uint n = meta.x;\n"
        "    float tot = 0.0f, aux = -3.4e38f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    for (uint i = sgt; i < n; i += 32u) {\n"
        "        uint b = i * 5u;\n"
        "        tot += part[b + 0u];\n"
        "        float av = part[b + 1u];\n"
        "        if (av > aux) aux = av;\n"
        "        cmb_ssq_merge(sc, ss, part[b + 2u], part[b + 3u]);\n"
        "        float pv = part[b + 4u];\n"
        "        if (pv > pk) pk = pv;\n"
        "    }\n"
        "    tot = simd_sum(tot);\n"
        "    aux = simd_max(aux);\n"
        "    pk  = simd_max(pk);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float osc = simd_shuffle_down(sc, off);\n"
        "        float oss = simd_shuffle_down(ss, off);\n"
        "        cmb_ssq_merge(sc, ss, osc, oss);\n"
        "    }\n"
        "    if (sgt == 0u) {\n"
        "        st->total_val = tot;\n"
        "        st->aux_val = aux > -3.0e38f ? aux : 0.0f;\n"
        "        st->ssq_sc = sc;\n"
        "        st->ssq_ss = ss;\n"
        "        st->peak_val = pk;\n"
        "        if (meta.y > 0u) atomic_store_explicit(&st->max_iters, meta.y, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Pillar 1: Table Validator + Reaction Compactor ----\n"
        "kernel void k_kin_validate_tab(const device float *nasa7 [[buffer(0)]],\n"
        "                               const device float *rxn_cfg [[buffer(1)]],\n"
        "                               const device float *nu_fwd [[buffer(2)]],\n"
        "                               const device float *nu_rev [[buffer(3)]],\n"
        "                               const device float *tb_eff [[buffer(4)]],\n"
        "                               device RxnCompactDev *rxns [[buffer(5)]],\n"
        "                               device CombustStat *st [[buffer(6)]],\n"
        "                               constant uint4 &dims [[buffer(7)]],\n"
        "                               uint tid [[thread_position_in_grid]]) {\n"
        "    uint ns = dims.x, nr = dims.y, has_tb = dims.z;\n"
        "    if (tid < ns) {\n"
        "        const device float *nk = nasa7 + tid * 16u;\n"
        "        uint f = 0u;\n"
        "        for (uint j = 0u; j < 16u; j++) if (!isfinite(nk[j])) f |= ST_NONFINITE;\n"
        "        if ((f & ST_NONFINITE) == 0u) {\n"
        "            if (!cmb_pos_ok(nk[0]) || !cmb_pos_ok(nk[1])) f |= ST_RANGE;\n"
        "        }\n"
        "        if (f != 0u) cmb_set_st(st, f);\n"
        "    }\n"
        "    if (tid < nr) {\n"
        "        const device float *rc = rxn_cfg + tid * 16u;\n"
        "        const device float *nf = nu_fwd + tid * ns;\n"
        "        const device float *nrv = nu_rev + tid * ns;\n"
        "        const device float *tb = has_tb ? (tb_eff + tid * ns) : nullptr;\n"
        "        uint f = 0u;\n"
        "        for (uint j = 0u; j < 16u; j++) if (!isfinite(rc[j])) f |= ST_NONFINITE;\n"
        "        for (uint k = 0u; k < ns; k++) {\n"
        "            if (!isfinite(nf[k]) || !isfinite(nrv[k])) f |= ST_NONFINITE;\n"
        "            if (has_tb && !isfinite(tb[k])) f |= ST_NONFINITE;\n"
        "        }\n"
        "        if ((f & ST_NONFINITE) != 0u) { cmb_set_st(st, f); return; }\n"
        "        float rtf = rc[10], rvf = rc[11];\n"
        "        int rt = (int)rtf, rv = (int)rvf;\n"
        "        if ((float)rt != rtf || rt < 0 || rt > 3 || (float)rv != rvf || (rv != 0 && rv != 1)) {\n"
        "            cmb_set_st(st, ST_RANGE); return;\n"
        "        }\n"
        "        float a_inf = rc[0], b_inf = rc[1], ea_inf = rc[2];\n"
        "        float a_0 = rc[3], b_0 = rc[4], ea_0 = rc[5];\n"
        "        float al_t = rc[6], t3 = rc[7], t1 = rc[8], t2 = rc[9];\n"
        "        if (a_inf < 0.0f || !isfinite(ea_inf / RU_F)) f |= ST_RANGE;\n"
        "        if (rt == 2 || rt == 3) {\n"
        "            if (!cmb_pos_ok(a_inf) || a_0 < 0.0f || !isfinite(ea_0 / RU_F)) f |= ST_RANGE;\n"
        "        }\n"
        "        if (rt == 3) {\n"
        "            if (al_t < 0.0f || al_t > 1.0f || !cmb_pos_ok(t3) || !cmb_pos_ok(t1) || t2 < 0.0f) f |= ST_RANGE;\n"
        "        }\n"
        "        RxnCompactDev out;\n"
        "        out.a_inf = a_inf; out.b_inf = b_inf; out.ea_r_inf = ea_inf / RU_F;\n"
        "        out.a_0 = a_0; out.b_0 = b_0; out.ea_r_0 = ea_0 / RU_F;\n"
        "        out.alpha_t = al_t; out.t3 = t3; out.t1 = t1; out.t2 = t2;\n"
        "        uint cf = 0u, cr = 0u, sp_ok = 1u;\n"
        "        float dnu_s = 0.0f;\n"
        "        for (uint j = 0u; j < 8u; j++) { out.fwd_idx[j] = 0u; out.fwd_nu[j] = 0.0f; out.rev_idx[j] = 0u; out.rev_nu[j] = 0.0f; }\n"
        "        for (uint k = 0u; k < ns; k++) {\n"
        "            if (nf[k] < 0.0f || nrv[k] < 0.0f) f |= ST_RANGE;\n"
        "            if (has_tb && tb[k] < 0.0f) f |= ST_RANGE;\n"
        "            dnu_s += nrv[k] - nf[k];\n"
        "            if (nf[k] > 0.0f) {\n"
        "                if (cf < 8u) { out.fwd_idx[cf] = k; out.fwd_nu[cf] = nf[k]; cf++; }\n"
        "                else sp_ok = 0u;\n"
        "            }\n"
        "            if (nrv[k] > 0.0f) {\n"
        "                if (cr < 8u) { out.rev_idx[cr] = k; out.rev_nu[cr] = nrv[k]; cr++; }\n"
        "                else sp_ok = 0u;\n"
        "            }\n"
        "        }\n"
        "        out.dnu_sum = dnu_s;\n"
        "        out.meta = ((uint)rt & 3u) | (((uint)rv & 1u) << 2u) | ((cf & 31u) << 3u) |\n"
        "                   ((cr & 31u) << 8u) | ((sp_ok & 1u) << 13u);\n"
        "        rxns[tid] = out;\n"
        "        if (f != 0u) cmb_set_st(st, f);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Pillar 1 Fast Register-Resident Kernel (ns <= 16, no sp_thermo/jac) ----\n"
        "kernel void k_kin_eval16(const device float *t_in [[buffer(0)]],\n"
        "                         const device float *p_in [[buffer(1)]],\n"
        "                         const device float *y_in [[buffer(2)]],\n"
        "                         const device float *nasa7 [[buffer(3)]],\n"
        "                         const device RxnCompactDev *rxns [[buffer(4)]],\n"
        "                         const device float *nu_fwd [[buffer(5)]],\n"
        "                         const device float *nu_rev [[buffer(6)]],\n"
        "                         const device float *tb_eff [[buffer(7)]],\n"
        "                         device float *omega_out [[buffer(8)]],\n"
        "                         device float *thermo_out [[buffer(9)]],\n"
        "                         device float *met_part [[buffer(10)]],\n"
        "                         device CombustStat *st [[buffer(11)]],\n"
        "                         constant KinP &p [[buffer(12)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint lid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup float s_nasa[16u * 16u];\n"
        "    threadgroup uint tg_st;\n"
        "    if (lid == 0u) tg_st = cmb_load_st(st);\n"
        "    for (uint j = lid; j < p.ns * 16u; j += 128u) s_nasa[j] = nasa7[j];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if ((tg_st & ST_NONFINITE) != 0u) return;\n"
        "    uint count = p.c1 - p.c0;\n"
        "    if (gid >= count) return;\n"
        "    uint idx = p.c0 + gid;\n"
        "    uint ns = p.ns, nr = p.nr;\n"
        "    float T = t_in[idx], P = p_in[idx];\n"
        "    const device float *yk = y_in + (size_t)idx * ns;\n"
        "    uint bad = 0u;\n"
        "    if (!isfinite(T) || !isfinite(P)) bad |= ST_NONFINITE;\n"
        "    float y[16];\n"
        "    for (uint k = 0u; k < ns; k++) {\n"
        "        float v = yk[k]; y[k] = v;\n"
        "        if (!isfinite(v)) bad |= ST_NONFINITE;\n"
        "        else if (v < 0.0f) bad |= ST_RANGE;\n"
        "    }\n"
        "    if ((bad & ST_NONFINITE) != 0u) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "    if (tg_st != 0u) return;\n"
        "    if (!cmb_pos_ok(T) || !cmb_pos_ok(P) || !cmb_pos_ok(RU_F * T) || bad != 0u) {\n"
        "        cmb_set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    float lnT = log(T), rt = RU_F * T;\n"
        "    float inv_w = 0.0f;\n"
        "    float cp_k[16], h_k[16], g_rt[16], conc[16], om[16];\n"
        "    for (uint k = 0u; k < ns; k++) {\n"
        "        const threadgroup float *nk = s_nasa + k * 16u;\n"
        "        inv_w += y[k] / nk[1];\n"
        "        float cpr, hrt, sr, grt;\n"
        "        nasa7_eval(nk, T, lnT, cpr, hrt, sr, grt);\n"
        "        cp_k[k] = cpr * RU_F; h_k[k] = hrt * rt; g_rt[k] = grt; om[k] = 0.0f;\n"
        "    }\n"
        "    if (!isfinite(inv_w)) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "    if (!cmb_pos_ok(inv_w)) { cmb_set_st(st, ST_RANGE); return; }\n"
        "    float w_mean = 1.0f / inv_w;\n"
        "    float c_tot = P / rt, rho = c_tot * w_mean, cp_mix = 0.0f;\n"
        "    for (uint k = 0u; k < ns; k++) {\n"
        "        float wk = s_nasa[k * 16u + 1u];\n"
        "        conc[k] = (rho * y[k]) / wk;\n"
        "        cp_mix += y[k] * (cp_k[k] / wk);\n"
        "    }\n"
        "    float ln_c_std = p.ln_p_ref - log(rt);\n"
        "    bool has_tb = (p.mask & 1u) != 0u;\n"
        "    for (uint r = 0u; r < nr; r++) {\n"
        "        const device RxnCompactDev &rc = rxns[r];\n"
        "        uint rtype = rc.meta & 3u;\n"
        "        bool rev = ((rc.meta >> 2u) & 1u) != 0u;\n"
        "        uint nf_c = (rc.meta >> 3u) & 31u;\n"
        "        uint nr_c = (rc.meta >> 8u) & 31u;\n"
        "        bool sparse = ((rc.meta >> 13u) & 1u) != 0u;\n"
        "        float m_conc = c_tot;\n"
        "        if (rtype != 0u && has_tb) {\n"
        "            const device float *tb = tb_eff + r * ns;\n"
        "            m_conc = 0.0f;\n"
        "            for (uint k = 0u; k < ns; k++) m_conc += tb[k] * conc[k];\n"
        "        }\n"
        "        float kf, d1, d2;\n"
        "        eval_troe_dev(rc, T, lnT, m_conc, false, false, kf, d1, d2);\n"
        "        float prod_f = 1.0f, prod_r = 1.0f, dg = 0.0f;\n"
        "        if (sparse) {\n"
        "            for (uint j = 0u; j < nf_c; j++) {\n"
        "                uint sp = rc.fwd_idx[j]; float nu = rc.fwd_nu[j];\n"
        "                prod_f *= cmb_pow_nu(conc[sp], nu);\n"
        "                if (rev) dg -= nu * g_rt[sp];\n"
        "            }\n"
        "            if (rev) {\n"
        "                for (uint j = 0u; j < nr_c; j++) {\n"
        "                    uint sp = rc.rev_idx[j]; float nu = rc.rev_nu[j];\n"
        "                    prod_r *= cmb_pow_nu(conc[sp], nu);\n"
        "                    dg += nu * g_rt[sp];\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            const device float *nf = nu_fwd + r * ns;\n"
        "            const device float *nrv = nu_rev + r * ns;\n"
        "            for (uint k = 0u; k < ns; k++) {\n"
        "                if (nf[k] > 0.0f) prod_f *= cmb_pow_nu(conc[k], nf[k]);\n"
        "                if (rev) {\n"
        "                    if (nrv[k] > 0.0f) prod_r *= cmb_pow_nu(conc[k], nrv[k]);\n"
        "                    dg += (nrv[k] - nf[k]) * g_rt[k];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float qnet = kf * prod_f;\n"
        "        if (rev) {\n"
        "            float raw_nl = dg - rc.dnu_sum * ln_c_std;\n"
        "            float neg_lnkc = isfinite(raw_nl) ? clamp(raw_nl, -80.0f, 80.0f) : raw_nl;\n"
        "            qnet -= (kf * exp(neg_lnkc)) * prod_r;\n"
        "        }\n"
        "        if (sparse) {\n"
        "            for (uint j = 0u; j < nr_c; j++) om[rc.rev_idx[j]] += rc.rev_nu[j] * qnet;\n"
        "            for (uint j = 0u; j < nf_c; j++) om[rc.fwd_idx[j]] -= rc.fwd_nu[j] * qnet;\n"
        "        } else {\n"
        "            const device float *nf = nu_fwd + r * ns;\n"
        "            const device float *nrv = nu_rev + r * ns;\n"
        "            for (uint k = 0u; k < ns; k++) om[k] += (nrv[k] - nf[k]) * qnet;\n"
        "        }\n"
        "    }\n"
        "    float q_dot = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    device float *wo = omega_out + (size_t)idx * ns;\n"
        "    bool nonfin = false;\n"
        "    for (uint k = 0u; k < ns; k++) {\n"
        "        if (!isfinite(om[k])) nonfin = true;\n"
        "        wo[k] = om[k];\n"
        "        q_dot -= h_k[k] * om[k];\n"
        "        if ((p.mask & 16u) != 0u && isfinite(om[k])) {\n"
        "            cmb_ssq_add(sc, ss, om[k]);\n"
        "            float av = fabs(om[k]); if (av > pk) pk = av;\n"
        "        }\n"
        "    }\n"
        "    if (!isfinite(rho) || !isfinite(w_mean) || !isfinite(cp_mix) || !isfinite(q_dot)) nonfin = true;\n"
        "    if (nonfin) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "    if ((p.mask & 2u) != 0u) {\n"
        "        device float *to = thermo_out + (size_t)idx * 4u;\n"
        "        to[0] = rho; to[1] = w_mean; to[2] = cp_mix; to[3] = q_dot;\n"
        "    }\n"
        "    if ((p.mask & 16u) != 0u) {\n"
        "        device float *mp = met_part + (size_t)gid * 5u;\n"
        "        mp[0] = q_dot; mp[1] = T; mp[2] = sc; mp[3] = ss; mp[4] = pk;\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Pillar 1 General Kernel (ns <= 64, sp_thermo, analytical Jacobian) ----\n"
        "kernel void k_kin_eval_gen(const device float *t_in [[buffer(0)]],\n"
        "                           const device float *p_in [[buffer(1)]],\n"
        "                           const device float *y_in [[buffer(2)]],\n"
        "                           const device float *nasa7 [[buffer(3)]],\n"
        "                           const device RxnCompactDev *rxns [[buffer(4)]],\n"
        "                           const device float *nu_fwd [[buffer(5)]],\n"
        "                           const device float *nu_rev [[buffer(6)]],\n"
        "                           const device float *tb_eff [[buffer(7)]],\n"
        "                           device float *omega_out [[buffer(8)]],\n"
        "                           device float *thermo_out [[buffer(9)]],\n"
        "                           device float *sp_thermo_out [[buffer(10)]],\n"
        "                           device float *jac_out [[buffer(11)]],\n"
        "                           device float *met_part [[buffer(12)]],\n"
        "                           device CombustStat *st [[buffer(13)]],\n"
        "                           constant KinP &p [[buffer(14)]],\n"
        "                           uint gid [[thread_position_in_grid]],\n"
        "                           uint lid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup uint tg_st_arr[1];\n"
        "    if (lid == 0u) tg_st_arr[0] = cmb_load_st(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint tg_st = tg_st_arr[0];\n"
        "    if ((tg_st & ST_NONFINITE) != 0u) return;\n"
        "    uint count = p.c1 - p.c0;\n"
        "    if (gid >= count) return;\n"
        "    uint idx = p.c0 + gid;\n"
        "    uint ns = p.ns, nr = p.nr;\n"
        "    float T = t_in[idx], P = p_in[idx];\n"
        "    const device float *yk = y_in + (size_t)idx * ns;\n"
        "    uint bad = 0u;\n"
        "    if (!isfinite(T) || !isfinite(P)) bad |= ST_NONFINITE;\n"
        "    for (uint k = 0u; k < ns; k++) {\n"
        "        float v = yk[k];\n"
        "        if (!isfinite(v)) bad |= ST_NONFINITE;\n"
        "        else if (v < 0.0f) bad |= ST_RANGE;\n"
        "    }\n"
        "    if ((bad & ST_NONFINITE) != 0u) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "    if (tg_st != 0u) return;\n"
        "    if (!cmb_pos_ok(T) || !cmb_pos_ok(P) || !cmb_pos_ok(RU_F * T) || bad != 0u) {\n"
        "        cmb_set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    float lnT = log(T), rt = RU_F * T;\n"
        "    float inv_w = 0.0f;\n"
        "    float cp_k[64], h_k[64], g_rt[64], conc[64], om[64];\n"
        "    bool has_sp = (p.mask & 4u) != 0u;\n"
        "    bool has_jac = (p.mask & 8u) != 0u;\n"
        "    device float *spo = has_sp ? (sp_thermo_out + (size_t)idx * ns * 4u) : nullptr;\n"
        "    bool nonfin = false;\n"
        "    for (uint k = 0u; k < ns; k++) {\n"
        "        const device float *nk = nasa7 + k * 16u;\n"
        "        inv_w += yk[k] / nk[1];\n"
        "        float cpr, hrt, sr, grt;\n"
        "        nasa7_eval(nk, T, lnT, cpr, hrt, sr, grt);\n"
        "        cp_k[k] = cpr * RU_F; h_k[k] = hrt * rt; g_rt[k] = grt; om[k] = 0.0f;\n"
        "        if (has_sp) {\n"
        "            float sv = sr * RU_F, gv = grt * rt;\n"
        "            spo[k * 4u + 0u] = cp_k[k]; spo[k * 4u + 1u] = h_k[k];\n"
        "            spo[k * 4u + 2u] = sv; spo[k * 4u + 3u] = gv;\n"
        "            if (!isfinite(cp_k[k]) || !isfinite(h_k[k]) || !isfinite(sv) || !isfinite(gv)) nonfin = true;\n"
        "        }\n"
        "    }\n"
        "    if (!isfinite(inv_w)) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "    if (!cmb_pos_ok(inv_w)) { cmb_set_st(st, ST_RANGE); return; }\n"
        "    float w_mean = 1.0f / inv_w;\n"
        "    float c_tot = P / rt, rho = c_tot * w_mean, cp_mix = 0.0f;\n"
        "    for (uint k = 0u; k < ns; k++) {\n"
        "        float wk = nasa7[k * 16u + 1u];\n"
        "        conc[k] = (rho * yk[k]) / wk;\n"
        "        cp_mix += yk[k] * (cp_k[k] / wk);\n"
        "    }\n"
        "    device float *jac = has_jac ? (jac_out + (size_t)idx * ns * ns) : nullptr;\n"
        "    if (has_jac) { for (uint j = 0u; j < ns * ns; j++) jac[j] = 0.0f; }\n"
        "    float ln_c_std = p.ln_p_ref - log(rt);\n"
        "    bool has_tb = (p.mask & 1u) != 0u;\n"
        "    for (uint r = 0u; r < nr; r++) {\n"
        "        const device RxnCompactDev &rc = rxns[r];\n"
        "        const device float *nf = nu_fwd + r * ns;\n"
        "        const device float *nrv = nu_rev + r * ns;\n"
        "        const device float *tb = has_tb ? (tb_eff + r * ns) : nullptr;\n"
        "        uint rtype = rc.meta & 3u;\n"
        "        bool rev = ((rc.meta >> 2u) & 1u) != 0u;\n"
        "        float m_conc = c_tot;\n"
        "        if (rtype != 0u && has_tb) {\n"
        "            m_conc = 0.0f;\n"
        "            for (uint k = 0u; k < ns; k++) m_conc += tb[k] * conc[k];\n"
        "        }\n"
        "        float kf, dkf_dM, d2;\n"
        "        eval_troe_dev(rc, T, lnT, m_conc, has_jac, false, kf, dkf_dM, d2);\n"
        "        float prod_f = 1.0f, prod_r = 1.0f, dg = 0.0f;\n"
        "        for (uint k = 0u; k < ns; k++) {\n"
        "            if (nf[k] > 0.0f) prod_f *= cmb_pow_nu(conc[k], nf[k]);\n"
        "            if (rev) {\n"
        "                if (nrv[k] > 0.0f) prod_r *= cmb_pow_nu(conc[k], nrv[k]);\n"
        "                dg += (nrv[k] - nf[k]) * g_rt[k];\n"
        "            }\n"
        "        }\n"
        "        float raw_nl = dg - rc.dnu_sum * ln_c_std;\n"
        "        float neg_lnkc = isfinite(raw_nl) ? clamp(raw_nl, -80.0f, 80.0f) : raw_nl;\n"
        "        float inv_kc = rev ? exp(neg_lnkc) : 0.0f;\n"
        "        float kr = rev ? (kf * inv_kc) : 0.0f;\n"
        "        float qnet = kf * prod_f - (rev ? (kr * prod_r) : 0.0f);\n"
        "        for (uint k = 0u; k < ns; k++) {\n"
        "            float dnu = nrv[k] - nf[k];\n"
        "            if (dnu != 0.0f) om[k] += dnu * qnet;\n"
        "        }\n"
        "        if (has_jac) {\n"
        "            float dq_dC[64];\n"
        "            float m_term = dkf_dM * prod_f - (rev ? (dkf_dM * inv_kc * prod_r) : 0.0f);\n"
        "            for (uint j = 0u; j < ns; j++) {\n"
        "                float dqf = 0.0f, dqr = 0.0f;\n"
        "                if (nf[j] > 0.0f) {\n"
        "                    float pf = 1.0f;\n"
        "                    for (uint m = 0u; m < ns; m++) {\n"
        "                        if (m == j) {\n"
        "                            if (nf[j] > 1.0f) pf *= cmb_pow_nu(conc[j], nf[j] - 1.0f);\n"
        "                            else if (nf[j] < 1.0f) pf *= (conc[j] > 0.0f) ? pow(conc[j], nf[j] - 1.0f) : 0.0f;\n"
        "                        } else if (nf[m] > 0.0f) pf *= cmb_pow_nu(conc[m], nf[m]);\n"
        "                    }\n"
        "                    dqf = kf * nf[j] * pf;\n"
        "                }\n"
        "                if (rev && nrv[j] > 0.0f) {\n"
        "                    float pr = 1.0f;\n"
        "                    for (uint m = 0u; m < ns; m++) {\n"
        "                        if (m == j) {\n"
        "                            if (nrv[j] > 1.0f) pr *= cmb_pow_nu(conc[j], nrv[j] - 1.0f);\n"
        "                            else if (nrv[j] < 1.0f) pr *= (conc[j] > 0.0f) ? pow(conc[j], nrv[j] - 1.0f) : 0.0f;\n"
        "                        } else if (nrv[m] > 0.0f) pr *= cmb_pow_nu(conc[m], nrv[m]);\n"
        "                    }\n"
        "                    dqr = kr * nrv[j] * pr;\n"
        "                }\n"
        "                float ej = (rtype != 0u) ? (has_tb ? tb[j] : 1.0f) : 0.0f;\n"
        "                dq_dC[j] = (dqf - dqr) + m_term * ej;\n"
        "            }\n"
        "            for (uint i = 0u; i < ns; i++) {\n"
        "                float dnu_i = nrv[i] - nf[i];\n"
        "                if (dnu_i == 0.0f) continue;\n"
        "                for (uint j = 0u; j < ns; j++) jac[i * ns + j] += dnu_i * dq_dC[j];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float q_dot = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    device float *wo = omega_out + (size_t)idx * ns;\n"
        "    for (uint k = 0u; k < ns; k++) {\n"
        "        if (!isfinite(om[k])) nonfin = true;\n"
        "        wo[k] = om[k];\n"
        "        q_dot -= h_k[k] * om[k];\n"
        "        if ((p.mask & 16u) != 0u && isfinite(om[k])) {\n"
        "            cmb_ssq_add(sc, ss, om[k]);\n"
        "            float av = fabs(om[k]); if (av > pk) pk = av;\n"
        "        }\n"
        "    }\n"
        "    if (has_jac) { for (uint j = 0u; j < ns * ns; j++) if (!isfinite(jac[j])) nonfin = true; }\n"
        "    if (!isfinite(rho) || !isfinite(w_mean) || !isfinite(cp_mix) || !isfinite(q_dot)) nonfin = true;\n"
        "    if (nonfin) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "    if ((p.mask & 2u) != 0u) {\n"
        "        device float *to = thermo_out + (size_t)idx * 4u;\n"
        "        to[0] = rho; to[1] = w_mean; to[2] = cp_mix; to[3] = q_dot;\n"
        "    }\n"
        "    if ((p.mask & 16u) != 0u) {\n"
        "        device float *mp = met_part + (size_t)gid * 5u;\n"
        "        mp[0] = q_dot; mp[1] = T; mp[2] = sc; mp[3] = ss; mp[4] = pk;\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Runtime-Compiled Pure Compute MSL Source — Part 2:
// Pillar 2 (Stiff 0D Autoignition ROS2) + Pillar 3 (Gibbs Equilibrium CEA)
// ---------------------------------------------------------------------------

static NSString *combust_metal_source_part2(void)
{
    return
        @"struct IgnP {\n"
        "    uint c0, c1, ns, nr;\n"
        "    uint n_steps, max_substeps, mask, pad0;\n"
        "    float dt, rtol, atol, p_ref;\n"
        "    float ln_p_ref, pad1, pad2, pad3;\n"
        "};\n"
        "\n"
        "struct EqP {\n"
        "    uint s0, s1, ns, ne;\n"
        "    uint max_iters, mask, pad0, pad1;\n"
        "    float tol, p_ref, ln_p_ref, t_min;\n"
        "    float t_max, pad2, pad3, pad4;\n"
        "};\n"
        "\n"
        "template <uint W>\n"
        "static inline float sub_sum(float v) {\n"
        "    for (uint m = W >> 1u; m > 0u; m >>= 1u) v += simd_shuffle_xor(v, m);\n"
        "    return v;\n"
        "}\n"
        "template <uint W>\n"
        "static inline float sub_prod(float v) {\n"
        "    for (uint m = W >> 1u; m > 0u; m >>= 1u) v *= simd_shuffle_xor(v, m);\n"
        "    return v;\n"
        "}\n"
        "template <uint W>\n"
        "static inline uint sub_or(uint v) {\n"
        "    for (uint m = W >> 1u; m > 0u; m >>= 1u) v |= simd_shuffle_xor(v, m);\n"
        "    return v;\n"
        "}\n"
        "template <uint W>\n"
        "static inline float sub_max_fin(float v) {\n"
        "    for (uint m = W >> 1u; m > 0u; m >>= 1u) {\n"
        "        float o = simd_shuffle_xor(v, m);\n"
        "        v = (o > v) ? o : v;\n"
        "    }\n"
        "    return v;\n"
        "}\n"
        "\n"
        "template <uint W, uint MAXM>\n"
        "static inline float ign_mix_energy_coop(const threadgroup float *s_nasa, uint ns,\n"
        "                                        uint lid, float y_lid, float T, bool is_uv,\n"
        "                                        thread float &cx_out) {\n"
        "    float lnT = log(T), rt = RU_F * T;\n"
        "    float ei = 0.0f, cxi = 0.0f;\n"
        "    if (lid < ns) {\n"
        "        const threadgroup float *nk = s_nasa + lid * 16u;\n"
        "        float wk = nk[1];\n"
        "        float cpr, hrt, sr, grt;\n"
        "        nasa7_eval(nk, T, lnT, cpr, hrt, sr, grt);\n"
        "        float cpm = (cpr * RU_F) / wk;\n"
        "        float hm = (hrt * rt) / wk;\n"
        "        if (is_uv) {\n"
        "            float rk = RU_F / wk;\n"
        "            ei = y_lid * (hm - rk * T);\n"
        "            cxi = y_lid * (cpm - rk);\n"
        "        } else {\n"
        "            ei = y_lid * hm;\n"
        "            cxi = y_lid * cpm;\n"
        "        }\n"
        "    }\n"
        "    cx_out = sub_sum<W>(cxi);\n"
        "    return sub_sum<W>(ei);\n"
        "}\n"
        "\n"
        "template <uint W, uint MAXM>\n"
        "static inline bool ign_rhs_jac_coop(\n"
        "    const threadgroup float *s_nasa, const device RxnCompactDev *rxns,\n"
        "    const device float *nu_fwd, const device float *nu_rev,\n"
        "    const device float *tb_eff, uint ns, uint nr, bool has_tb,\n"
        "    float ln_p_ref, bool is_uv, float p0_or_rho0,\n"
        "    uint sub_base, uint lid,\n"
        "    float z_lid, bool need_jac, thread float &f_lid,\n"
        "    thread float *col, thread float &qdot_out) {\n"
        "    uint M = ns + 1u;\n"
        "    float T = simd_shuffle(z_lid, sub_base + ns);\n"
        "    uint bad = (!isfinite(T) || T < 50.0f || T > 30000.0f || (lid < ns && !isfinite(z_lid))) ? 1u : 0u;\n"
        "    if (sub_or<W>(bad) != 0u) return false;\n"
        "    float y_lid = (lid < ns && z_lid > 0.0f) ? z_lid : 0.0f;\n"
        "    float lnT = log(T), rt = RU_F * T;\n"
        "    float wk = 1.0f, h_mol = 0.0f, g_rt = 0.0f, cpk_m = 0.0f, ek_m = 0.0f;\n"
        "    if (lid < ns) {\n"
        "        const threadgroup float *nk = s_nasa + lid * 16u;\n"
        "        wk = nk[1];\n"
        "        float cpr, hrt, sr, grt;\n"
        "        nasa7_eval(nk, T, lnT, cpr, hrt, sr, grt);\n"
        "        h_mol = hrt * rt; g_rt = grt;\n"
        "        float cpm = (cpr * RU_F) / wk, hm = h_mol / wk;\n"
        "        if (is_uv) { float rk = RU_F / wk; cpk_m = cpm - rk; ek_m = hm - rk * T; }\n"
        "        else { cpk_m = cpm; ek_m = hm; }\n"
        "    }\n"
        "    float inv_w = sub_sum<W>((lid < ns) ? (y_lid / wk) : 0.0f);\n"
        "    if (!cmb_pos_ok(inv_w)) return false;\n"
        "    float w_mean = 1.0f / inv_w;\n"
        "    float rho = is_uv ? p0_or_rho0 : ((p0_or_rho0 * w_mean) / rt);\n"
        "    if (!cmb_pos_ok(rho)) return false;\n"
        "    float conc_lid = (lid < ns) ? ((rho * y_lid) / wk) : 0.0f;\n"
        "    float c_tot = sub_sum<W>(conc_lid);\n"
        "    float cx_mix = sub_sum<W>((lid < ns) ? (y_lid * cpk_m) : 0.0f);\n"
        "    if (!cmb_pos_ok(cx_mix)) return false;\n"
        "\n"
        "    float om_lid = 0.0f;\n"
        "    if (need_jac) { for (uint i = 0u; i < MAXM; i++) col[i] = 0.0f; }\n"
        "    float ln_c_std = ln_p_ref - log(rt);\n"
        "\n"
        "    for (uint r = 0u; r < nr; r++) {\n"
        "        const device RxnCompactDev &rc = rxns[r];\n"
        "        uint rtype = rc.meta & 3u;\n"
        "        bool rev = ((rc.meta >> 2u) & 1u) != 0u;\n"
        "        uint nf_c = (rc.meta >> 3u) & 31u;\n"
        "        uint nr_c = (rc.meta >> 8u) & 31u;\n"
        "        bool sparse = ((rc.meta >> 13u) & 1u) != 0u;\n"
        "        float nf_j = (lid < ns) ? nu_fwd[r * ns + lid] : 0.0f;\n"
        "        float nr_j = (lid < ns) ? nu_rev[r * ns + lid] : 0.0f;\n"
        "        float dnu_j = nr_j - nf_j;\n"
        "        float eff_j = (lid < ns && rtype != 0u) ? (has_tb ? tb_eff[r * ns + lid] : 1.0f) : 0.0f;\n"
        "        float m_conc = (rtype != 0u && has_tb) ? sub_sum<W>(eff_j * conc_lid) : c_tot;\n"
        "\n"
        "        float kf = 0.0f, dkf_dM = 0.0f, dlnkf_dT = 0.0f;\n"
        "        if (lid == 0u) eval_troe_dev(rc, T, lnT, m_conc, need_jac, need_jac, kf, dkf_dM, dlnkf_dT);\n"
        "        kf = simd_shuffle(kf, sub_base);\n"
        "        if (need_jac) {\n"
        "            dkf_dM = simd_shuffle(dkf_dM, sub_base);\n"
        "            dlnkf_dT = simd_shuffle(dlnkf_dT, sub_base);\n"
        "        }\n"
        "        float pf_k = (lid < ns && nf_j > 0.0f) ? cmb_pow_nu(conc_lid, nf_j) : 1.0f;\n"
        "        float pr_k = (rev && lid < ns && nr_j > 0.0f) ? cmb_pow_nu(conc_lid, nr_j) : 1.0f;\n"
        "        float prod_f = sub_prod<W>(pf_k);\n"
        "        float prod_r = rev ? sub_prod<W>(pr_k) : 1.0f;\n"
        "        float dg = rev ? sub_sum<W>(dnu_j * g_rt) : 0.0f;\n"
        "        float dh_r = (rev && need_jac) ? sub_sum<W>(dnu_j * h_mol) : 0.0f;\n"
        "        float raw_nl = dg - rc.dnu_sum * ln_c_std;\n"
        "        float neg_lnkc = isfinite(raw_nl) ? clamp(raw_nl, -80.0f, 80.0f) : raw_nl;\n"
        "        float inv_kc = rev ? exp(neg_lnkc) : 0.0f;\n"
        "        float kr = rev ? (kf * inv_kc) : 0.0f;\n"
        "        float qf = kf * prod_f;\n"
        "        float qr = rev ? (kr * prod_r) : 0.0f;\n"
        "        float qnet = qf - qr;\n"
        "        if (lid < ns && dnu_j != 0.0f) om_lid += dnu_j * qnet;\n"
        "\n"
        "        if (need_jac) {\n"
        "            float dq = 0.0f;\n"
        "            if (lid < ns) {\n"
        "                float dqf = 0.0f, dqr = 0.0f;\n"
        "                if (nf_j > 0.0f) {\n"
        "                    float p_other = 1.0f;\n"
        "                    if (sparse) {\n"
        "                        for (uint t = 0u; t < nf_c; t++) {\n"
        "                            uint sp = rc.fwd_idx[t]; float nu = rc.fwd_nu[t];\n"
        "                            float cs = simd_shuffle(conc_lid, sub_base + sp);\n"
        "                            if (sp == lid) {\n"
        "                                if (nu > 1.0f) p_other *= cmb_pow_nu(cs, nu - 1.0f);\n"
        "                                else if (nu < 1.0f) p_other *= (cs > 0.0f) ? pow(cs, nu - 1.0f) : 0.0f;\n"
        "                            } else p_other *= cmb_pow_nu(cs, nu);\n"
        "                        }\n"
        "                    } else {\n"
        "                        for (uint m = 0u; m < ns; m++) {\n"
        "                            float nfm = nu_fwd[r * ns + m];\n"
        "                            if (nfm > 0.0f) {\n"
        "                                float cs = simd_shuffle(conc_lid, sub_base + m);\n"
        "                                if (m == lid) {\n"
        "                                    if (nfm > 1.0f) p_other *= cmb_pow_nu(cs, nfm - 1.0f);\n"
        "                                    else if (nfm < 1.0f) p_other *= (cs > 0.0f) ? pow(cs, nfm - 1.0f) : 0.0f;\n"
        "                                } else p_other *= cmb_pow_nu(cs, nfm);\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    dqf = kf * nf_j * p_other;\n"
        "                }\n"
        "                if (rev && nr_j > 0.0f) {\n"
        "                    float p_other = 1.0f;\n"
        "                    if (sparse) {\n"
        "                        for (uint t = 0u; t < nr_c; t++) {\n"
        "                            uint sp = rc.rev_idx[t]; float nu = rc.rev_nu[t];\n"
        "                            float cs = simd_shuffle(conc_lid, sub_base + sp);\n"
        "                            if (sp == lid) {\n"
        "                                if (nu > 1.0f) p_other *= cmb_pow_nu(cs, nu - 1.0f);\n"
        "                                else if (nu < 1.0f) p_other *= (cs > 0.0f) ? pow(cs, nu - 1.0f) : 0.0f;\n"
        "                            } else p_other *= cmb_pow_nu(cs, nu);\n"
        "                        }\n"
        "                    } else {\n"
        "                        for (uint m = 0u; m < ns; m++) {\n"
        "                            float nrm = nu_rev[r * ns + m];\n"
        "                            if (nrm > 0.0f) {\n"
        "                                float cs = simd_shuffle(conc_lid, sub_base + m);\n"
        "                                if (m == lid) {\n"
        "                                    if (nrm > 1.0f) p_other *= cmb_pow_nu(cs, nrm - 1.0f);\n"
        "                                    else if (nrm < 1.0f) p_other *= (cs > 0.0f) ? pow(cs, nrm - 1.0f) : 0.0f;\n"
        "                                } else p_other *= cmb_pow_nu(cs, nrm);\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    dqr = kr * nr_j * p_other;\n"
        "                }\n"
        "                float m_term = dkf_dM * prod_f - (rev ? (dkf_dM * inv_kc * prod_r) : 0.0f);\n"
        "                dq = (dqf - dqr) + m_term * eff_j;\n"
        "            } else if (lid == ns) {\n"
        "                float dlnkr_dT = rev ? (dlnkf_dT - dh_r / (rt * T) + rc.dnu_sum / T) : 0.0f;\n"
        "                dq = qf * dlnkf_dT - qr * dlnkr_dT;\n"
        "            }\n"
        "            if (lid < M) {\n"
        "                if (sparse) {\n"
        "                    for (uint t = 0u; t < nr_c; t++) col[rc.rev_idx[t]] += rc.rev_nu[t] * dq;\n"
        "                    for (uint t = 0u; t < nf_c; t++) col[rc.fwd_idx[t]] -= rc.fwd_nu[t] * dq;\n"
        "                } else {\n"
        "                    for (uint i = 0u; i < ns; i++) {\n"
        "                        float dn = nu_rev[r * ns + i] - nu_fwd[r * ns + i];\n"
        "                        if (dn != 0.0f) col[i] += dn * dq;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    float fk_lid = (lid < ns) ? ((om_lid * wk) / rho) : 0.0f;\n"
        "    float q_dot_e = -sub_sum<W>((lid < ns) ? (ek_m * om_lid * wk) : 0.0f);\n"
        "    qdot_out = -sub_sum<W>((lid < ns) ? (h_mol * om_lid) : 0.0f);\n"
        "    float fT = q_dot_e / (rho * cx_mix);\n"
        "    f_lid = (lid < ns) ? fk_lid : ((lid == ns) ? fT : 0.0f);\n"
        "    if (sub_or<W>((lid < M && !isfinite(f_lid)) ? 1u : 0u) != 0u) return false;\n"
        "\n"
        "    if (need_jac) {\n"
        "        // Convert dw_dC (cols 0..ns-1) and dw_dT (col ns) -> df/dY and df/dT\n"
        "        if (!is_uv) {\n"
        "            float dlnr_j = (lid < ns) ? (-w_mean / wk) : 0.0f;\n"
        "            for (uint i = 0u; i < ns; i++) {\n"
        "                float wki = simd_shuffle(wk, sub_base + i);\n"
        "                float fi = simd_shuffle(fk_lid, sub_base + i);\n"
        "                float s_dwC = sub_sum<W>((lid < ns) ? (col[i] * conc_lid) : 0.0f);\n"
        "                float scale_i = wki / rho;\n"
        "                if (lid < ns) {\n"
        "                    float dwi_dYj = col[i] * (rho / wk);\n"
        "                    col[i] = scale_i * (dwi_dYj + s_dwC * dlnr_j) - fi * dlnr_j;\n"
        "                } else if (lid == ns) {\n"
        "                    col[i] = scale_i * (col[i] - s_dwC / T) + fi / T;\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            for (uint i = 0u; i < ns; i++) {\n"
        "                float wki = simd_shuffle(wk, sub_base + i);\n"
        "                float scale_i = wki / rho;\n"
        "                if (lid < ns) col[i] = scale_i * (col[i] * (rho / wk));\n"
        "                else if (lid == ns) col[i] = scale_i * col[i];\n"
        "            }\n"
        "        }\n"
        "        // Thermal row col[ns] (zero barriers, pure simd_shuffle)\n"
        "        float s_th = 0.0f;\n"
        "        for (uint i = 0u; i < ns; i++) {\n"
        "            float eki = simd_shuffle(ek_m, sub_base + i);\n"
        "            float cpi = simd_shuffle(cpk_m, sub_base + i);\n"
        "            float fi  = simd_shuffle(fk_lid, sub_base + i);\n"
        "            if (lid < ns) s_th += eki * col[i];\n"
        "            else if (lid == ns) s_th += eki * col[i] + cpi * fi;\n"
        "        }\n"
        "        if (lid < ns) col[ns] = (-s_th - fT * cpk_m) / cx_mix;\n"
        "        else if (lid == ns) col[ns] = -s_th / cx_mix;\n"
        "        uint jbad = 0u;\n"
        "        if (lid < M) {\n"
        "            for (uint i = 0u; i < M; i++) if (!isfinite(col[i])) jbad = 1u;\n"
        "        }\n"
        "        if (sub_or<W>(jbad) != 0u) return false;\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "template <uint W, uint MAXM>\n"
        "static inline bool coop_lu_factor(uint M, uint sub_base, uint lid,\n"
        "                                  thread float *col, thread uint *piv) {\n"
        "    for (uint k = 0u; k < M; k++) {\n"
        "        uint p = k;\n"
        "        uint bad = 0u;\n"
        "        if (lid == k) {\n"
        "            float mx = fabs(col[k]);\n"
        "            for (uint i = k + 1u; i < M; i++) {\n"
        "                float v = fabs(col[i]);\n"
        "                if (v > mx) { mx = v; p = i; }\n"
        "            }\n"
        "            if (!isfinite(mx)) bad = 1u;\n"
        "        }\n"
        "        if (simd_shuffle(bad, sub_base + k) != 0u) return false;\n"
        "        p = simd_shuffle(p, sub_base + k);\n"
        "        piv[k] = p;\n"
        "        if (p != k && lid < M) {\n"
        "            float t = col[k]; col[k] = col[p]; col[p] = t;\n"
        "        }\n"
        "        if (lid == k) {\n"
        "            float diag = col[k];\n"
        "            if (fabs(diag) < 1.0e-30f) { diag = diag < 0.0f ? -1.0e-30f : 1.0e-30f; col[k] = diag; }\n"
        "            for (uint i = k + 1u; i < M; i++) col[i] = col[i] / diag;\n"
        "        }\n"
        "        float ak = col[k];\n"
        "        for (uint i = k + 1u; i < M; i++) {\n"
        "            float fac = simd_shuffle(col[i], sub_base + k);\n"
        "            if (lid > k && lid < M) col[i] -= fac * ak;\n"
        "        }\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "template <uint W, uint MAXM>\n"
        "static inline float coop_lu_solve(uint M, uint sub_base, uint lid,\n"
        "                                  const thread float *col, const thread uint *piv,\n"
        "                                  float rhs_lid) {\n"
        "    float x_lid = (lid < M) ? rhs_lid : 0.0f;\n"
        "    for (uint k = 0u; k < M; k++) {\n"
        "        uint p = piv[k];\n"
        "        float xp = simd_shuffle(x_lid, sub_base + p);\n"
        "        float xk_old = simd_shuffle(x_lid, sub_base + k);\n"
        "        if (p != k) {\n"
        "            if (lid == k) x_lid = xp;\n"
        "            else if (lid == p) x_lid = xk_old;\n"
        "        }\n"
        "    }\n"
        "    for (uint k = 0u; k < M; k++) {\n"
        "        float xk = simd_shuffle(x_lid, sub_base + k);\n"
        "        for (uint i = k + 1u; i < M; i++) {\n"
        "            float lik = simd_shuffle(col[i], sub_base + k);\n"
        "            if (lid == i) x_lid -= lik * xk;\n"
        "        }\n"
        "    }\n"
        "    for (int k = (int)M - 1; k >= 0; k--) {\n"
        "        uint ku = (uint)k;\n"
        "        float term = (lid > ku && lid < M) ? (col[ku] * x_lid) : 0.0f;\n"
        "        float s = sub_sum<W>(term);\n"
        "        if (lid == ku) x_lid = (x_lid - s) / col[ku];\n"
        "    }\n"
        "    return x_lid;\n"
        "}\n"
        "\n"
        "template <uint W, uint MAXM>\n"
        "static inline void ign_run_cell(\n"
        "    const device float *t_in, const device float *p_in, const device float *y_in,\n"
        "    const threadgroup float *s_nasa, const device RxnCompactDev *rxns,\n"
        "    const device float *nu_fwd, const device float *nu_rev,\n"
        "    const device float *tb_eff, device float *y_out, device float *t_out,\n"
        "    device float *p_out, device float *diag_out, device float *met_part,\n"
        "    device CombustStat *st, constant IgnP &p, uint tg_st,\n"
        "    uint cell_g, uint sub_base, uint lid) {\n"
        "    uint count = p.c1 - p.c0;\n"
        "    if (cell_g >= count) return;\n"
        "    uint idx = p.c0 + cell_g;\n"
        "    uint ns = p.ns, nr = p.nr, M = ns + 1u;\n"
        "    bool is_uv = (p.mask & 1u) != 0u;\n"
        "    bool adaptive = (p.mask & 2u) != 0u;\n"
        "    bool e_proj = (p.mask & 4u) != 0u;\n"
        "    bool has_tb = (p.mask & 8u) != 0u;\n"
        "\n"
        "    float T0 = t_in[idx], P0 = p_in[idx];\n"
        "    float yi = (lid < ns) ? y_in[(size_t)idx * ns + lid] : 0.0f;\n"
        "    uint bad = 0u;\n"
        "    if (!isfinite(T0) || !isfinite(P0)) bad |= ST_NONFINITE;\n"
        "    if (lid < ns) {\n"
        "        if (!isfinite(yi)) bad |= ST_NONFINITE;\n"
        "        else if (yi < 0.0f) bad |= ST_RANGE;\n"
        "    }\n"
        "    bad = sub_or<W>(bad);\n"
        "    if ((bad & ST_NONFINITE) != 0u) { if (lid == 0u) cmb_set_st(st, ST_NONFINITE); return; }\n"
        "    if (tg_st != 0u) return;\n"
        "    if (!cmb_pos_ok(T0) || !cmb_pos_ok(P0) || T0 < 100.0f || T0 > 20000.0f || bad != 0u) {\n"
        "        if (lid == 0u) cmb_set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    float wk = (lid < ns) ? s_nasa[lid * 16u + 1u] : 1.0f;\n"
        "    float inv_w0 = sub_sum<W>((lid < ns) ? (yi / wk) : 0.0f);\n"
        "    if (!cmb_pos_ok(inv_w0)) { if (lid == 0u) cmb_set_st(st, ST_RANGE); return; }\n"
        "    float rho0 = (P0 * (1.0f / inv_w0)) / (RU_F * T0);\n"
        "    float p0_or_rho0 = is_uv ? rho0 : P0;\n"
        "    float z_lid = (lid < ns) ? yi : ((lid == ns) ? T0 : 0.0f);\n"
        "    float cx0 = 0.0f;\n"
        "    float e0 = ign_mix_energy_coop<W, MAXM>(s_nasa, ns, lid, yi, T0, is_uv, cx0);\n"
        "    if (!isfinite(e0) || !cmb_pos_ok(cx0) || !cmb_pos_ok(rho0)) {\n"
        "        if (lid == 0u) cmb_set_st(st, ST_NONFINITE); return;\n"
        "    }\n"
        "\n"
        "    float col[MAXM];\n"
        "    uint piv[MAXM];\n"
        "    float t_cur = 0.0f, tau_ign = 0.0f, dTdt_pk = -1.0e30f, qdot_pk = 0.0f;\n"
        "    bool cell_ok = true;\n"
        "\n"
        "    for (uint step = 0u; step < p.n_steps; step++) {\n"
        "        float t_target = (float)(step + 1u) * p.dt;\n"
        "        float h = p.dt / (float)(adaptive ? 1u : p.max_substeps);\n"
        "        uint sub = 0u, sub_lim = p.max_substeps;\n"
        "        while (sub < sub_lim) {\n"
        "            float rem = t_target - t_cur;\n"
        "            if (rem <= 1.0e-12f * p.dt) break;\n"
        "            if (!adaptive) h = (sub + 1u == sub_lim) ? rem : (p.dt / (float)sub_lim);\n"
        "            else if (h > rem) h = rem;\n"
        "\n"
        "            float f0_lid = 0.0f, qd = 0.0f;\n"
        "            if (!ign_rhs_jac_coop<W, MAXM>(s_nasa, rxns, nu_fwd, nu_rev, tb_eff,\n"
        "                                           ns, nr, has_tb, p.ln_p_ref, is_uv,\n"
        "                                           p0_or_rho0, sub_base, lid,\n"
        "                                           z_lid, true, f0_lid, col, qd)) {\n"
        "                cell_ok = false; break;\n"
        "            }\n"
        "            float f0_T = simd_shuffle(f0_lid, sub_base + ns);\n"
        "            if (f0_T > dTdt_pk) { dTdt_pk = f0_T; tau_ign = t_cur; }\n"
        "            if (fabs(qd) > qdot_pk) qdot_pk = fabs(qd);\n"
        "\n"
        "            float gh = ROS2_GAMMA * h;\n"
        "            if (lid < M) {\n"
        "                for (uint i = 0u; i < M; i++) col[i] = (i == lid ? 1.0f : 0.0f) - gh * col[i];\n"
        "            }\n"
        "            if (!coop_lu_factor<W, MAXM>(M, sub_base, lid, col, piv)) {\n"
        "                cell_ok = false; break;\n"
        "            }\n"
        "            float k1_lid = coop_lu_solve<W, MAXM>(M, sub_base, lid, col, piv, h * f0_lid);\n"
        "            float z1_lid = z_lid + k1_lid;\n"
        "            if (lid == ns) {\n"
        "                if (!isfinite(z1_lid)) { cell_ok = false; }\n"
        "                else if (z1_lid < 50.0f) z1_lid = 50.0f;\n"
        "                else if (z1_lid > 25000.0f) z1_lid = 25000.0f;\n"
        "            }\n"
        "            if (sub_or<W>(cell_ok ? 0u : 1u) != 0u) { cell_ok = false; break; }\n"
        "\n"
        "            float f1_lid = 0.0f, qd1 = 0.0f;\n"
        "            bool f1_ok = ign_rhs_jac_coop<W, MAXM>(s_nasa, rxns, nu_fwd, nu_rev, tb_eff,\n"
        "                                                   ns, nr, has_tb, p.ln_p_ref, is_uv,\n"
        "                                                   p0_or_rho0, sub_base, lid,\n"
        "                                                   z1_lid, false, f1_lid, col, qd1);\n"
        "            float k2_lid = 0.0f;\n"
        "            float zn_lid = z_lid;\n"
        "            uint ubad = f1_ok ? 0u : 1u;\n"
        "            if (f1_ok) {\n"
        "                k2_lid = coop_lu_solve<W, MAXM>(M, sub_base, lid, col, piv,\n"
        "                                                h * f1_lid - 2.0f * k1_lid);\n"
        "                zn_lid = z_lid + 1.5f * k1_lid + 0.5f * k2_lid;\n"
        "                if (lid < M && (!isfinite(zn_lid) || (lid < ns && zn_lid < -0.25f))) ubad = 1u;\n"
        "            }\n"
        "            float Tn = simd_shuffle(zn_lid, sub_base + ns);\n"
        "            if (sub_or<W>(ubad) != 0u || Tn < 50.0f || Tn > 25000.0f) {\n"
        "                if (adaptive && sub + 1u < sub_lim) { h *= 0.25f; sub++; continue; }\n"
        "                uint k1b = (lid < M && !isfinite(k1_lid)) ? 1u : 0u;\n"
        "                if (sub_or<W>(k1b) != 0u) { cell_ok = false; break; }\n"
        "                float inv_a = 1.0f;\n"
        "                if (lid < ns && k1_lid < 0.0f && z_lid + k1_lid < 0.0f) {\n"
        "                    float den = 0.9f * fmax(0.0f, z_lid);\n"
        "                    inv_a = den > 1.0e-12f ? ((-k1_lid) / den) : 1.0e6f;\n"
        "                } else if (lid == ns && fabs(k1_lid) > 0.25f * z_lid) {\n"
        "                    inv_a = fabs(k1_lid) / (0.25f * z_lid);\n"
        "                }\n"
        "                float alpha = 1.0f / fmax(1.0f, sub_max_fin<W>(inv_a));\n"
        "                zn_lid = z_lid + alpha * k1_lid;\n"
        "                uint znb = (lid < M && !isfinite(zn_lid)) ? 1u : 0u;\n"
        "                Tn = simd_shuffle(zn_lid, sub_base + ns);\n"
        "                if (sub_or<W>(znb) != 0u || Tn < 50.0f || Tn > 25000.0f) {\n"
        "                    cell_ok = false; break;\n"
        "                }\n"
        "            }\n"
        "            if (adaptive && sub + 1u < sub_lim) {\n"
        "                float ri = 0.0f;\n"
        "                if (lid < M) {\n"
        "                    float ei = 0.5f * fabs(k1_lid + k2_lid);\n"
        "                    float sc_i = p.atol + p.rtol * fmax(fabs(z_lid), fabs(zn_lid));\n"
        "                    ri = ei / sc_i;\n"
        "                }\n"
        "                float emax = sub_max_fin<W>(ri);\n"
        "                if (emax > 1.0f) {\n"
        "                    float fac = 0.85f / sqrt(emax);\n"
        "                    if (fac < 0.2f) fac = 0.2f; if (fac > 0.7f) fac = 0.7f;\n"
        "                    h *= fac; sub++; continue;\n"
        "                }\n"
        "                z_lid = zn_lid; t_cur += h;\n"
        "                float fac = emax > 1.0e-6f ? (0.9f / sqrt(emax)) : 2.5f;\n"
        "                if (fac > 2.5f) fac = 2.5f; if (fac < 0.5f) fac = 0.5f;\n"
        "                h *= fac;\n"
        "            } else {\n"
        "                z_lid = zn_lid; t_cur += h;\n"
        "            }\n"
        "            // Project species onto physical mass-fraction simplex\n"
        "            if (lid < ns && z_lid < 0.0f) z_lid = 0.0f;\n"
        "            float ysum = sub_sum<W>((lid < ns) ? z_lid : 0.0f);\n"
        "            if (ysum > 0.0f && lid < ns) z_lid = z_lid / ysum;\n"
        "            if (e_proj) {\n"
        "                float Tp = simd_shuffle(z_lid, sub_base + ns);\n"
        "                float yp = (lid < ns) ? z_lid : 0.0f;\n"
        "                for (uint it = 0u; it < 8u; it++) {\n"
        "                    float cxp = 0.0f;\n"
        "                    float ep = ign_mix_energy_coop<W, MAXM>(s_nasa, ns, lid, yp, Tp, is_uv, cxp);\n"
        "                    if (!isfinite(ep) || !cmb_pos_ok(cxp)) break;\n"
        "                    float dT = (e0 - ep) / cxp;\n"
        "                    if (fabs(dT) > 500.0f) dT = dT > 0.0f ? 500.0f : -500.0f;\n"
        "                    Tp += dT;\n"
        "                    if (Tp < 50.0f) Tp = 50.0f; if (Tp > 25000.0f) Tp = 25000.0f;\n"
        "                    if (fabs(dT) < 1.0e-5f * Tp) break;\n"
        "                }\n"
        "                if (lid == ns) z_lid = Tp;\n"
        "            }\n"
        "            sub++;\n"
        "        }\n"
        "        if (!cell_ok) break;\n"
        "        t_cur = t_target;\n"
        "    }\n"
        "\n"
        "    uint fbad = (!cell_ok || (lid < M && !isfinite(z_lid))) ? 1u : 0u;\n"
        "    if (sub_or<W>(fbad) != 0u) { if (lid == 0u) cmb_set_st(st, ST_NONFINITE); return; }\n"
        "\n"
        "    float inv_wf = sub_sum<W>((lid < ns && z_lid > 0.0f) ? (z_lid / wk) : 0.0f);\n"
        "    float Tf = simd_shuffle(z_lid, sub_base + ns);\n"
        "    float Pf = is_uv ? (rho0 * RU_F * Tf * inv_wf) : P0;\n"
        "    float cxf = 0.0f;\n"
        "    float yf_lid = (lid < ns) ? z_lid : 0.0f;\n"
        "    float ef = ign_mix_energy_coop<W, MAXM>(s_nasa, ns, lid, yf_lid, Tf, is_uv, cxf);\n"
        "    float e_rel = fabs(ef - e0) / (fabs(e0) + fabs(cx0 * T0) + 1.0f);\n"
        "    if (!isfinite(Tf) || !isfinite(Pf) || !isfinite(e_rel)) {\n"
        "        if (lid == 0u) cmb_set_st(st, ST_NONFINITE); return;\n"
        "    }\n"
        "    if (lid < ns) y_out[(size_t)idx * ns + lid] = z_lid;\n"
        "    if (lid == 0u) {\n"
        "        t_out[idx] = Tf;\n"
        "        p_out[idx] = Pf;\n"
        "        if ((p.mask & 16u) != 0u) {\n"
        "            device float *dg = diag_out + (size_t)idx * 4u;\n"
        "            dg[0] = tau_ign; dg[1] = dTdt_pk > -1.0e29f ? dTdt_pk : 0.0f;\n"
        "            dg[2] = qdot_pk; dg[3] = e_rel;\n"
        "        }\n"
        "        if ((p.mask & 32u) != 0u) {\n"
        "            device float *mp = met_part + (size_t)cell_g * 5u;\n"
        "            float sc = 0.0f, ss = 0.0f; cmb_ssq_add(sc, ss, Tf);\n"
        "            mp[0] = Tf; mp[1] = qdot_pk; mp[2] = sc; mp[3] = ss; mp[4] = Tf;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_ign_sg16(const device float *t_in [[buffer(0)]],\n"
        "                       const device float *p_in [[buffer(1)]],\n"
        "                       const device float *y_in [[buffer(2)]],\n"
        "                       const device float *nasa7 [[buffer(3)]],\n"
        "                       const device RxnCompactDev *rxns [[buffer(4)]],\n"
        "                       const device float *nu_fwd [[buffer(5)]],\n"
        "                       const device float *nu_rev [[buffer(6)]],\n"
        "                       const device float *tb_eff [[buffer(7)]],\n"
        "                       device float *y_out [[buffer(8)]],\n"
        "                       device float *t_out [[buffer(9)]],\n"
        "                       device float *p_out [[buffer(10)]],\n"
        "                       device float *diag_out [[buffer(11)]],\n"
        "                       device float *met_part [[buffer(12)]],\n"
        "                       device CombustStat *st [[buffer(13)]],\n"
        "                       constant IgnP &p [[buffer(14)]],\n"
        "                       uint tgid [[threadgroup_position_in_grid]],\n"
        "                       uint tid [[thread_position_in_threadgroup]],\n"
        "                       uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                       uint sgt [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float s_nasa[16u * 16u];\n"
        "    threadgroup uint tg_st;\n"
        "    if (tid == 0u) tg_st = cmb_load_st(st);\n"
        "    for (uint j = tid; j < p.ns * 16u; j += 128u) s_nasa[j] = nasa7[j];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if ((tg_st & ST_NONFINITE) != 0u) return;\n"
        "    uint half_id = (sgt >> 4u);\n"
        "    uint sub_base = half_id << 4u;\n"
        "    uint lid = sgt & 15u;\n"
        "    uint local_cell = sg * 2u + half_id;\n"
        "    uint cell_g = tgid * 8u + local_cell;\n"
        "    ign_run_cell<16u, 16u>(t_in, p_in, y_in, s_nasa, rxns, nu_fwd, nu_rev, tb_eff,\n"
        "                           y_out, t_out, p_out, diag_out, met_part, st, p, tg_st,\n"
        "                           cell_g, sub_base, lid);\n"
        "}\n"
        "\n"
        "kernel void k_ign_sg32(const device float *t_in [[buffer(0)]],\n"
        "                       const device float *p_in [[buffer(1)]],\n"
        "                       const device float *y_in [[buffer(2)]],\n"
        "                       const device float *nasa7 [[buffer(3)]],\n"
        "                       const device RxnCompactDev *rxns [[buffer(4)]],\n"
        "                       const device float *nu_fwd [[buffer(5)]],\n"
        "                       const device float *nu_rev [[buffer(6)]],\n"
        "                       const device float *tb_eff [[buffer(7)]],\n"
        "                       device float *y_out [[buffer(8)]],\n"
        "                       device float *t_out [[buffer(9)]],\n"
        "                       device float *p_out [[buffer(10)]],\n"
        "                       device float *diag_out [[buffer(11)]],\n"
        "                       device float *met_part [[buffer(12)]],\n"
        "                       device CombustStat *st [[buffer(13)]],\n"
        "                       constant IgnP &p [[buffer(14)]],\n"
        "                       uint tgid [[threadgroup_position_in_grid]],\n"
        "                       uint tid [[thread_position_in_threadgroup]],\n"
        "                       uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                       uint sgt [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float s_nasa[24u * 16u];\n"
        "    threadgroup uint tg_st;\n"
        "    if (tid == 0u) tg_st = cmb_load_st(st);\n"
        "    for (uint j = tid; j < p.ns * 16u; j += 128u) s_nasa[j] = nasa7[j];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if ((tg_st & ST_NONFINITE) != 0u) return;\n"
        "    uint cell_g = tgid * 4u + sg;\n"
        "    ign_run_cell<32u, 25u>(t_in, p_in, y_in, s_nasa, rxns, nu_fwd, nu_rev, tb_eff,\n"
        "                           y_out, t_out, p_out, diag_out, met_part, st, p, tg_st,\n"
        "                           cell_g, 0u, sgt);\n"
        "}\n"
        "\n"
        "// ---- Pillar 3: Gibbs Equilibrium Table Validator & CEA Newton Kernels ----\n"
        "kernel void k_eq_validate_tab(const device float *nasa7 [[buffer(0)]],\n"
        "                              const device float *elem_mat [[buffer(1)]],\n"
        "                              device CombustStat *st [[buffer(2)]],\n"
        "                              constant uint2 &dims [[buffer(3)]],\n"
        "                              uint tid [[thread_position_in_grid]]) {\n"
        "    uint ns = dims.x, ne = dims.y;\n"
        "    if (tid < ns) {\n"
        "        const device float *nk = nasa7 + tid * 16u;\n"
        "        uint f = 0u;\n"
        "        for (uint j = 0u; j < 16u; j++) if (!isfinite(nk[j])) f |= ST_NONFINITE;\n"
        "        if ((f & ST_NONFINITE) == 0u && (!cmb_pos_ok(nk[0]) || !cmb_pos_ok(nk[1]))) f |= ST_RANGE;\n"
        "        if (f != 0u) cmb_set_st(st, f);\n"
        "    }\n"
        "    if (tid < ne * ns) {\n"
        "        float ev = elem_mat[tid];\n"
        "        if (!isfinite(ev)) cmb_set_st(st, ST_NONFINITE);\n"
        "        else if (ev < 0.0f) cmb_set_st(st, ST_RANGE);\n"
        "    }\n"
        "}\n"
        "\n"
        "template <uint MAXS, uint MAXE, uint MAXM>\n"
        "static inline void eq_solve_state(\n"
        "    const device float *t_in, const device float *p_in, const device float *n0_in,\n"
        "    const threadgroup float *s_nasa, const threadgroup float *s_elem,\n"
        "    device float *x_eq_out, device float *t_eq_out, device float *n_eq_out,\n"
        "    device float *diag_out, device float *met_part, device CombustStat *st,\n"
        "    constant EqP &p, uint tg_st, uint gid) {\n"
        "    uint count = p.s1 - p.s0;\n"
        "    if (gid >= count) return;\n"
        "    uint idx = p.s0 + gid;\n"
        "    uint ns = p.ns, ne = p.ne;\n"
        "    bool is_hp = (p.mask & 1u) != 0u;\n"
        "    bool fixed_it = (p.mask & 2u) != 0u;\n"
        "    float T0 = t_in[idx], P = p_in[idx];\n"
        "    const device float *n0 = n0_in + (size_t)idx * ns;\n"
        "    uint bad = 0u;\n"
        "    if (!isfinite(T0) || !isfinite(P)) bad |= ST_NONFINITE;\n"
        "    float n0_v[MAXS];\n"
        "    float n0_sum = 0.0f;\n"
        "    for (uint k = 0u; k < ns; k++) {\n"
        "        float v = n0[k]; n0_v[k] = v;\n"
        "        if (!isfinite(v)) bad |= ST_NONFINITE;\n"
        "        else if (v < 0.0f) bad |= ST_RANGE;\n"
        "        else n0_sum += v;\n"
        "    }\n"
        "    if ((bad & ST_NONFINITE) != 0u) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "    if (tg_st != 0u) return;\n"
        "    if (!cmb_pos_ok(T0) || !cmb_pos_ok(P) || !cmb_pos_ok(n0_sum) ||\n"
        "        T0 < p.t_min || T0 > p.t_max || bad != 0u) {\n"
        "        cmb_set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    float b_vec[MAXE];\n"
        "    uint active_e[MAXE];\n"
        "    uint na_e = 0u;\n"
        "    bool b_nf = false;\n"
        "    for (uint e = 0u; e < ne; e++) {\n"
        "        float s = 0.0f;\n"
        "        for (uint k = 0u; k < ns; k++) s += s_elem[e * ns + k] * n0_v[k];\n"
        "        if (!isfinite(s)) b_nf = true;\n"
        "        b_vec[e] = s;\n"
        "        if (s > 0.0f) active_e[na_e++] = e;\n"
        "    }\n"
        "    if (b_nf) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "    if (na_e == 0u) { cmb_set_st(st, ST_RANGE); return; }\n"
        "    bool active_sp[MAXS];\n"
        "    uint n_act_sp = 0u;\n"
        "    for (uint k = 0u; k < ns; k++) {\n"
        "        bool ok = true;\n"
        "        for (uint e = 0u; e < ne; e++) {\n"
        "            if (b_vec[e] <= 0.0f && s_elem[e * ns + k] > 0.0f) { ok = false; break; }\n"
        "        }\n"
        "        active_sp[k] = ok;\n"
        "        if (ok) n_act_sp++;\n"
        "    }\n"
        "    if (n_act_sp == 0u) { cmb_set_st(st, ST_RANGE); return; }\n"
        "\n"
        "    float H0 = 0.0f;\n"
        "    if (is_hp) {\n"
        "        float lnT0 = log(T0), rt0 = RU_F * T0;\n"
        "        for (uint k = 0u; k < ns; k++) {\n"
        "            if (n0_v[k] > 0.0f) {\n"
        "                float cp_, h_, s_, g_;\n"
        "                nasa7_eval(s_nasa + k * 16u, T0, lnT0, cp_, h_, s_, g_);\n"
        "                H0 += n0_v[k] * (h_ * rt0);\n"
        "            }\n"
        "        }\n"
        "        if (!isfinite(H0)) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "    }\n"
        "\n"
        "    float nk[MAXS], ln_nk[MAXS], cpr[MAXS], hrt[MAXS], mu_rt[MAXS], dln_nk[MAXS];\n"
        "    float n_tot = 0.0f, seed_fl = (0.1f * n0_sum) / (float)n_act_sp;\n"
        "    for (uint k = 0u; k < ns; k++) {\n"
        "        if (active_sp[k]) {\n"
        "            float v = n0_v[k] > seed_fl ? n0_v[k] : seed_fl;\n"
        "            nk[k] = v; ln_nk[k] = log(v); n_tot += v;\n"
        "        } else { nk[k] = 0.0f; ln_nk[k] = -80.0f; }\n"
        "    }\n"
        "    float ln_n = log(n_tot), T = T0;\n"
        "    if (is_hp && T < 2000.0f) T = clamp(2000.0f, p.t_min, p.t_max);\n"
        "    float lnT = log(T);\n"
        "    float ln_p_rat = log(P) - p.ln_p_ref;\n"
        "    uint M = na_e + 1u + (is_hp ? 1u : 0u);\n"
        "    float A[MAXM * MAXM], rhs[MAXM], sol[MAXM];\n"
        "    uint piv[MAXM];\n"
        "    uint it_used = 0u;\n"
        "    bool ok_st = true;\n"
        "\n"
        "    for (uint it = 0u; it < p.max_iters; it++) {\n"
        "        it_used = it + 1u;\n"
        "        float rt = RU_F * T, sum_n = 0.0f;\n"
        "        for (uint k = 0u; k < ns; k++) {\n"
        "            if (!active_sp[k]) continue;\n"
        "            float s_, g_;\n"
        "            nasa7_eval(s_nasa + k * 16u, T, lnT, cpr[k], hrt[k], s_, g_);\n"
        "            mu_rt[k] = g_ + (ln_nk[k] - ln_n) + ln_p_rat;\n"
        "            sum_n += nk[k];\n"
        "        }\n"
        "        for (uint i = 0u; i < M * M; i++) A[i] = 0.0f;\n"
        "        for (uint i = 0u; i < M; i++) rhs[i] = 0.0f;\n"
        "        for (uint ii = 0u; ii < na_e; ii++) {\n"
        "            uint ei = active_e[ii];\n"
        "            float s_en = 0.0f, s_eng = 0.0f, s_enh = 0.0f;\n"
        "            for (uint jj = ii; jj < na_e; jj++) {\n"
        "                uint ej = active_e[jj];\n"
        "                float aij = 0.0f;\n"
        "                for (uint k = 0u; k < ns; k++) {\n"
        "                    if (active_sp[k]) aij += s_elem[ei * ns + k] * s_elem[ej * ns + k] * nk[k];\n"
        "                }\n"
        "                A[ii * M + jj] = aij; A[jj * M + ii] = aij;\n"
        "            }\n"
        "            for (uint k = 0u; k < ns; k++) {\n"
        "                if (!active_sp[k]) continue;\n"
        "                float en = s_elem[ei * ns + k] * nk[k];\n"
        "                s_en += en; s_eng += en * mu_rt[k];\n"
        "                if (is_hp) s_enh += en * hrt[k];\n"
        "            }\n"
        "            A[ii * M + na_e] = s_en; A[na_e * M + ii] = s_en;\n"
        "            rhs[ii] = (b_vec[ei] - s_en) + s_eng;\n"
        "            if (is_hp) { A[ii * M + na_e + 1u] = s_enh; A[(na_e + 1u) * M + ii] = s_enh; }\n"
        "        }\n"
        "        float s_ng = 0.0f, s_nh = 0.0f, s_nhg = 0.0f, s_ncp = 0.0f;\n"
        "        for (uint k = 0u; k < ns; k++) {\n"
        "            if (!active_sp[k]) continue;\n"
        "            s_ng += nk[k] * mu_rt[k];\n"
        "            if (is_hp) {\n"
        "                float nh = nk[k] * hrt[k];\n"
        "                s_nh += nh; s_nhg += nh * mu_rt[k];\n"
        "                s_ncp += nk[k] * (cpr[k] + hrt[k] * hrt[k]);\n"
        "            }\n"
        "        }\n"
        "        A[na_e * M + na_e] = sum_n - n_tot;\n"
        "        rhs[na_e] = (n_tot - sum_n) + s_ng;\n"
        "        if (is_hp) {\n"
        "            uint hi = na_e + 1u;\n"
        "            A[na_e * M + hi] = s_nh; A[hi * M + na_e] = s_nh;\n"
        "            A[hi * M + hi] = s_ncp;\n"
        "            rhs[hi] = (H0 / rt - s_nh) + s_nhg;\n"
        "        }\n"
        "        // Small dense partial-pivoting LU solve\n"
        "        for (uint k = 0u; k < M; k++) {\n"
        "            uint pv = k; float mx = fabs(A[k * M + k]);\n"
        "            for (uint i = k + 1u; i < M; i++) {\n"
        "                float v = fabs(A[i * M + k]);\n"
        "                if (v > mx) { mx = v; pv = i; }\n"
        "            }\n"
        "            if (!isfinite(mx)) { ok_st = false; break; }\n"
        "            piv[k] = pv;\n"
        "            if (pv != k) {\n"
        "                for (uint j = 0u; j < M; j++) {\n"
        "                    float t = A[k * M + j]; A[k * M + j] = A[pv * M + j]; A[pv * M + j] = t;\n"
        "                }\n"
        "            }\n"
        "            float dg = A[k * M + k];\n"
        "            if (fabs(dg) < 1.0e-30f) { dg = dg < 0.0f ? -1.0e-30f : 1.0e-30f; A[k * M + k] = dg; }\n"
        "            for (uint i = k + 1u; i < M; i++) {\n"
        "                float f = A[i * M + k] / dg; A[i * M + k] = f;\n"
        "                for (uint j = k + 1u; j < M; j++) A[i * M + j] -= f * A[k * M + j];\n"
        "            }\n"
        "        }\n"
        "        if (!ok_st) break;\n"
        "        for (uint i = 0u; i < M; i++) sol[i] = rhs[i];\n"
        "        for (uint k = 0u; k < M; k++) {\n"
        "            uint pv = piv[k];\n"
        "            if (pv != k) { float t = sol[k]; sol[k] = sol[pv]; sol[pv] = t; }\n"
        "        }\n"
        "        for (uint k = 0u; k < M; k++) {\n"
        "            for (uint i = k + 1u; i < M; i++) sol[i] -= A[i * M + k] * sol[k];\n"
        "        }\n"
        "        for (int i = (int)M - 1; i >= 0; i--) {\n"
        "            float sm = sol[i];\n"
        "            for (uint j = (uint)i + 1u; j < M; j++) sm -= A[(uint)i * M + j] * sol[j];\n"
        "            sol[i] = sm / A[(uint)i * M + (uint)i];\n"
        "        }\n"
        "        float dln_n = sol[na_e], dln_T = is_hp ? sol[na_e + 1u] : 0.0f;\n"
        "        if (!isfinite(dln_n) || !isfinite(dln_T)) { ok_st = false; break; }\n"
        "        float lam = 1.0f, max_step = 0.0f;\n"
        "        if (fabs(dln_T) > 0.4f) { float lt = 0.4f / fabs(dln_T); if (lt < lam) lam = lt; }\n"
        "        if (fabs(dln_n) > 2.0f) { float ln_l = 2.0f / fabs(dln_n); if (ln_l < lam) lam = ln_l; }\n"
        "        for (uint k = 0u; k < ns; k++) {\n"
        "            if (!active_sp[k]) { dln_nk[k] = 0.0f; continue; }\n"
        "            float pe = 0.0f;\n"
        "            for (uint ii = 0u; ii < na_e; ii++) pe += s_elem[active_e[ii] * ns + k] * sol[ii];\n"
        "            float dk = pe + dln_n + hrt[k] * dln_T - mu_rt[k];\n"
        "            if (!isfinite(dk)) { ok_st = false; break; }\n"
        "            dln_nk[k] = dk;\n"
        "            float xk = nk[k] / n_tot;\n"
        "            if (xk > 1.0e-8f) {\n"
        "                if (fabs(dk) > 2.0f) { float lk = 2.0f / fabs(dk); if (lk < lam) lam = lk; }\n"
        "                float wt = xk * fabs(dk); if (wt > max_step) max_step = wt;\n"
        "            } else if (dk > 0.0f) {\n"
        "                float gap = ln_n - ln_nk[k] - 9.21034f;\n"
        "                float lim = gap > 2.0f ? gap : 2.0f;\n"
        "                if (dk > lim) { float lk = lim / dk; if (lk < lam) lam = lk; }\n"
        "            }\n"
        "        }\n"
        "        if (!ok_st) break;\n"
        "        ln_n += lam * dln_n;\n"
        "        if (ln_n < -60.0f) ln_n = -60.0f; if (ln_n > 60.0f) ln_n = 60.0f;\n"
        "        n_tot = exp(ln_n);\n"
        "        if (is_hp) {\n"
        "            lnT += lam * dln_T;\n"
        "            float Tn = exp(lnT);\n"
        "            if (Tn < p.t_min) { Tn = p.t_min; lnT = log(Tn); }\n"
        "            else if (Tn > p.t_max) { Tn = p.t_max; lnT = log(Tn); }\n"
        "            T = Tn;\n"
        "        }\n"
        "        float min_ln = ln_n - 42.0f;\n"
        "        for (uint k = 0u; k < ns; k++) {\n"
        "            if (!active_sp[k]) continue;\n"
        "            float v = ln_nk[k] + lam * dln_nk[k];\n"
        "            if (v < min_ln) v = min_ln; if (v > ln_n + 2.0f) v = ln_n + 2.0f;\n"
        "            ln_nk[k] = v; nk[k] = exp(v);\n"
        "        }\n"
        "        if (!fixed_it) {\n"
        "            float e_err = 0.0f;\n"
        "            for (uint ii = 0u; ii < na_e; ii++) {\n"
        "                uint ei = active_e[ii]; float sm = 0.0f;\n"
        "                for (uint k = 0u; k < ns; k++) sm += s_elem[ei * ns + k] * nk[k];\n"
        "                float re = fabs(sm - b_vec[ei]) / (b_vec[ei] + 1.0e-12f);\n"
        "                if (re > e_err) e_err = re;\n"
        "            }\n"
        "            float sn = 0.0f; for (uint k = 0u; k < ns; k++) sn += nk[k];\n"
        "            float n_err = fabs(sn - n_tot) / (n_tot + 1.0e-12f);\n"
        "            if (e_err < p.tol && n_err < p.tol && max_step < p.tol &&\n"
        "                fabs(dln_T) < p.tol && fabs(dln_n) < p.tol) break;\n"
        "        }\n"
        "    }\n"
        "    if (!ok_st || !isfinite(T) || !isfinite(n_tot) || n_tot <= 0.0f) {\n"
        "        cmb_set_st(st, ST_NONFINITE); return;\n"
        "    }\n"
        "    float sum_f = 0.0f;\n"
        "    for (uint k = 0u; k < ns; k++) {\n"
        "        if (!isfinite(nk[k])) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "        sum_f += nk[k];\n"
        "    }\n"
        "    if (!cmb_pos_ok(sum_f)) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "    device float *xo = x_eq_out + (size_t)idx * ns;\n"
        "    device float *no = ((p.mask & 4u) != 0u) ? (n_eq_out + (size_t)idx * ns) : nullptr;\n"
        "    float g_fin = 0.0f, h_fin = 0.0f, rt_f = RU_F * T, lnTf = log(T);\n"
        "    float sc = 0.0f, ss = 0.0f;\n"
        "    for (uint k = 0u; k < ns; k++) {\n"
        "        float xk = nk[k] / sum_f;\n"
        "        xo[k] = xk;\n"
        "        if (no != nullptr) no[k] = nk[k];\n"
        "        if ((p.mask & 16u) != 0u) cmb_ssq_add(sc, ss, xk);\n"
        "        if ((p.mask & 8u) != 0u && nk[k] > 0.0f) {\n"
        "            float cp_, h_, s_, g_;\n"
        "            nasa7_eval(s_nasa + k * 16u, T, lnTf, cp_, h_, s_, g_);\n"
        "            h_fin += nk[k] * (h_ * rt_f);\n"
        "            g_fin += nk[k] * rt_f * (g_ + log(xk) + ln_p_rat);\n"
        "        }\n"
        "    }\n"
        "    t_eq_out[idx] = T;\n"
        "    float elem_err = 0.0f;\n"
        "    for (uint ii = 0u; ii < na_e; ii++) {\n"
        "        uint ei = active_e[ii]; float sm = 0.0f;\n"
        "        for (uint k = 0u; k < ns; k++) sm += s_elem[ei * ns + k] * nk[k];\n"
        "        float re = fabs(sm - b_vec[ei]) / (b_vec[ei] + 1.0e-12f);\n"
        "        if (re > elem_err) elem_err = re;\n"
        "    }\n"
        "    if ((p.mask & 8u) != 0u) {\n"
        "        if (!isfinite(g_fin) || !isfinite(h_fin) || !isfinite(elem_err)) {\n"
        "            cmb_set_st(st, ST_NONFINITE); return;\n"
        "        }\n"
        "        device float *dg = diag_out + (size_t)idx * 4u;\n"
        "        dg[0] = g_fin; dg[1] = h_fin; dg[2] = elem_err; dg[3] = (float)it_used;\n"
        "    }\n"
        "    atomic_fetch_max_explicit(&st->max_iters, it_used, memory_order_relaxed);\n"
        "    if ((p.mask & 16u) != 0u) {\n"
        "        device float *mp = met_part + (size_t)gid * 5u;\n"
        "        mp[0] = T; mp[1] = elem_err; mp[2] = sc; mp[3] = ss; mp[4] = T;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_eq_eval16(const device float *t_in [[buffer(0)]],\n"
        "                        const device float *p_in [[buffer(1)]],\n"
        "                        const device float *n0_in [[buffer(2)]],\n"
        "                        const device float *nasa7 [[buffer(3)]],\n"
        "                        const device float *elem_mat [[buffer(4)]],\n"
        "                        device float *x_eq_out [[buffer(5)]],\n"
        "                        device float *t_eq_out [[buffer(6)]],\n"
        "                        device float *n_eq_out [[buffer(7)]],\n"
        "                        device float *diag_out [[buffer(8)]],\n"
        "                        device float *met_part [[buffer(9)]],\n"
        "                        device CombustStat *st [[buffer(10)]],\n"
        "                        constant EqP &p [[buffer(11)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint lid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup float s_nasa[16u * 16u];\n"
        "    threadgroup float s_elem[5u * 16u];\n"
        "    threadgroup uint tg_st;\n"
        "    if (lid == 0u) tg_st = cmb_load_st(st);\n"
        "    for (uint j = lid; j < p.ns * 16u; j += 128u) s_nasa[j] = nasa7[j];\n"
        "    for (uint j = lid; j < p.ne * p.ns; j += 128u) s_elem[j] = elem_mat[j];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if ((tg_st & ST_NONFINITE) != 0u) return;\n"
        "    eq_solve_state<16u, 5u, 7u>(t_in, p_in, n0_in, s_nasa, s_elem,\n"
        "                                x_eq_out, t_eq_out, n_eq_out, diag_out,\n"
        "                                met_part, st, p, tg_st, gid);\n"
        "}\n"
        "\n"
        "kernel void k_eq_eval32(const device float *t_in [[buffer(0)]],\n"
        "                        const device float *p_in [[buffer(1)]],\n"
        "                        const device float *n0_in [[buffer(2)]],\n"
        "                        const device float *nasa7 [[buffer(3)]],\n"
        "                        const device float *elem_mat [[buffer(4)]],\n"
        "                        device float *x_eq_out [[buffer(5)]],\n"
        "                        device float *t_eq_out [[buffer(6)]],\n"
        "                        device float *n_eq_out [[buffer(7)]],\n"
        "                        device float *diag_out [[buffer(8)]],\n"
        "                        device float *met_part [[buffer(9)]],\n"
        "                        device CombustStat *st [[buffer(10)]],\n"
        "                        constant EqP &p [[buffer(11)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint lid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup float s_nasa[32u * 16u];\n"
        "    threadgroup float s_elem[8u * 32u];\n"
        "    threadgroup uint tg_st;\n"
        "    if (lid == 0u) tg_st = cmb_load_st(st);\n"
        "    for (uint j = lid; j < p.ns * 16u; j += 128u) s_nasa[j] = nasa7[j];\n"
        "    for (uint j = lid; j < p.ne * p.ns; j += 128u) s_elem[j] = elem_mat[j];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if ((tg_st & ST_NONFINITE) != 0u) return;\n"
        "    eq_solve_state<32u, 8u, 10u>(t_in, p_in, n0_in, s_nasa, s_elem,\n"
        "                                 x_eq_out, t_eq_out, n_eq_out, diag_out,\n"
        "                                 met_part, st, p, tg_st, gid);\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Runtime-Compiled Pure Compute MSL Source — Part 3:
// Pillar 4 (1D Flames/Flamelets) + Pillar 5 (Reactive Euler CJ/ZND) +
// Pillar 6 (Evaporating Fuel Spray & MOMIC Soot)
// ---------------------------------------------------------------------------

static NSString *combust_metal_source_part3(void)
{
    return
        @"struct FlameP {\n"
        "    uint f0, f1, nx, n_steps;\n"
        "    uint mask, pad0, pad1, pad2;\n"
        "    float dx, dt, lef, leo;\n"
        "    float lep, pad3, pad4, pad5;\n"
        "};\n"
        "\n"
        "struct DetP {\n"
        "    uint t0, t1, nx, n_steps;\n"
        "    uint bc_mode, mask, stage_mode, pad0;\n"
        "    float dx, dt, dtdx, dt_h;\n"
        "};\n"
        "\n"
        "struct SprayP {\n"
        "    uint d0, d1, n_steps, mask;\n"
        "    float dt, rho_l, cp_l, lv_heat;\n"
        "    float t_boil, p_ref, w_vap, w_gas;\n"
        "    float cp_vap, cp_gas, k_gas, schmidt;\n"
        "    float prandtl, beta_coag, k_nuc, m_nuc;\n"
        "    float k_sg, k_ox, cc_coeff, sc_cbrt;\n"
        "    float pr_cbrt, phi_base, pi_rho_6, pad0;\n"
        "};\n"
        "\n"
        "// ---- Pillar 4 Helpers & Kernels (1D Flames & Peters Flamelets) ----\n"
        "static inline float flame_chem_xi(float yf, float yo, float T, float dt_h,\n"
        "                                  float a_pre, float t_act, float stoich_s,\n"
        "                                  float q_over_cp, bool unimol) {\n"
        "    if (a_pre <= 0.0f || yf <= 0.0f) return 0.0f;\n"
        "    float xi_max = yf;\n"
        "    if (stoich_s > 0.0f) { float lim_o = yo / stoich_s; if (lim_o < xi_max) xi_max = lim_o; }\n"
        "    if (xi_max <= 0.0f) return 0.0f;\n"
        "    float lo = 0.0f, hi = xi_max;\n"
        "    float dtA = dt_h * a_pre;\n"
        "    float e0 = (t_act > 0.0f) ? exp(-t_act / T) : 1.0f;\n"
        "    float r0 = dtA * yf * (unimol ? 1.0f : yo) * e0;\n"
        "    float xi = r0 / (1.0f + dtA * (unimol ? 1.0f : (yo + stoich_s * yf)) * e0);\n"
        "    if (xi < lo) xi = lo; if (xi > hi) xi = hi;\n"
        "    for (int it = 0; it < 12; it++) {\n"
        "        float fy = yf - xi;\n"
        "        float oy = unimol ? 1.0f : (yo - stoich_s * xi);\n"
        "        float Ti = T + q_over_cp * xi;\n"
        "        float ex = (t_act > 0.0f) ? exp(-t_act / Ti) : 1.0f;\n"
        "        float rate = dtA * fy * oy * ex;\n"
        "        float g = xi - rate;\n"
        "        if (g < 0.0f) lo = xi; else hi = xi;\n"
        "        if (fabs(g) <= 1.0e-7f * (xi_max + 1.0e-12f) ||\n"
        "            (hi - lo) <= 1.0e-7f * (xi_max + 1.0e-12f)) break;\n"
        "        float doy = unimol ? 0.0f : -stoich_s;\n"
        "        float dln_ex = (t_act > 0.0f) ? ((t_act * q_over_cp) / (Ti * Ti)) : 0.0f;\n"
        "        float drate = dtA * ex * (-oy + fy * doy + fy * oy * dln_ex);\n"
        "        float dg = 1.0f - drate;\n"
        "        float nxt = 0.5f * (lo + hi);\n"
        "        if (fabs(dg) > 1.0e-12f && isfinite(dg)) {\n"
        "            float cand = xi - g / dg;\n"
        "            if (cand > lo && cand < hi) nxt = cand;\n"
        "        }\n"
        "        xi = nxt;\n"
        "    }\n"
        "    if (xi < 0.0f) xi = 0.0f; if (xi > xi_max) xi = xi_max;\n"
        "    return xi;\n"
        "}\n"
        "\n"
        "// Fast float4 Parallel Cyclic Reduction in TG-SRAM (N <= 256, <= 16 KiB SRAM)\n"
        "kernel void k_flame_pcr(const device float *yf_in [[buffer(0)]],\n"
        "                        const device float *yo_in [[buffer(1)]],\n"
        "                        const device float *yp_in [[buffer(2)]],\n"
        "                        const device float *t_in [[buffer(3)]],\n"
        "                        const device float *cfg_in [[buffer(4)]],\n"
        "                        const device float *chi_in [[buffer(5)]],\n"
        "                        device float *yf_out [[buffer(6)]],\n"
        "                        device float *yo_out [[buffer(7)]],\n"
        "                        device float *yp_out [[buffer(8)]],\n"
        "                        device float *t_out [[buffer(9)]],\n"
        "                        device float *stats_out [[buffer(10)]],\n"
        "                        device float *met_part [[buffer(11)]],\n"
        "                        device CombustStat *st [[buffer(12)]],\n"
        "                        constant FlameP &p [[buffer(13)]],\n"
        "                        threadgroup float4 *smem [[threadgroup(0)]],\n"
        "                        uint tgid [[threadgroup_position_in_grid]],\n"
        "                        uint tid [[thread_position_in_threadgroup]],\n"
        "                        uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    uint f = p.f0 + tgid;\n"
        "    if (f >= p.f1) return;\n"
        "    uint N = p.nx;\n"
        "    const device float *cf = cfg_in + (size_t)f * 16u;\n"
        "    size_t base = (size_t)f * N;\n"
        "    bool is_pre = (p.mask & 1u) != 0u;\n"
        "    bool unimol = (p.mask & 2u) != 0u;\n"
        "    bool frozen = (p.mask & 4u) != 0u;\n"
        "    bool const_chi = (p.mask & 8u) != 0u;\n"
        "    bool const_rho = (p.mask & 16u) != 0u;\n"
        "    bool has_chi = (p.mask & 32u) != 0u;\n"
        "    bool has_stats = (p.mask & 64u) != 0u;\n"
        "    bool need_met = (p.mask & 128u) != 0u;\n"
        "\n"
        "    threadgroup atomic_uint tg_bad;\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint lbad = 0u;\n"
        "    if (tid < 16u) { if (!isfinite(cf[tid])) lbad |= ST_NONFINITE; }\n"
        "    float4 u_i = float4(0.0f);\n"
        "    float chi_i = 0.0f;\n"
        "    if (tid < N) {\n"
        "        u_i = float4(yf_in[base + tid], yo_in[base + tid], yp_in[base + tid], t_in[base + tid]);\n"
        "        if (!isfinite(u_i.x) || !isfinite(u_i.y) || !isfinite(u_i.z) || !isfinite(u_i.w)) {\n"
        "            lbad |= ST_NONFINITE;\n"
        "        } else if (u_i.x < 0.0f || u_i.y < 0.0f || u_i.z < 0.0f || !cmb_pos_ok(u_i.w)) {\n"
        "            lbad |= ST_RANGE;\n"
        "        }\n"
        "        if (has_chi) {\n"
        "            chi_i = chi_in[base + tid];\n"
        "            if (!isfinite(chi_i)) lbad |= ST_NONFINITE;\n"
        "            else if (chi_i < 0.0f) lbad |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    if (lbad != 0u) atomic_fetch_or_explicit(&tg_bad, lbad, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint bad = atomic_load_explicit(&tg_bad, memory_order_relaxed);\n"
        "    if ((bad & ST_NONFINITE) != 0u) { if (tid == 0u) cmb_set_st(st, ST_NONFINITE); return; }\n"
        "\n"
        "    float p0 = cf[0], d_diff = cf[1], stoich_s = cf[2], heat_q = cf[3];\n"
        "    float cp_v = cf[4], a_pre = cf[5], t_act = cf[6], rho_ref = cf[7];\n"
        "    float4 bc0 = float4(cf[8], cf[9], cf[10], cf[11]);\n"
        "    float4 bc1 = float4(cf[12], cf[13], cf[14], cf[15]);\n"
        "    float inv_dx = 1.0f / p.dx, inv_dx2 = inv_dx * inv_dx;\n"
        "    if (tid == 0u) {\n"
        "        uint cbad = 0u;\n"
        "        if (!cmb_pos_ok(stoich_s) || heat_q < 0.0f || !cmb_pos_ok(cp_v) ||\n"
        "            a_pre < 0.0f || t_act < 0.0f || !cmb_pos_ok(rho_ref) ||\n"
        "            bc0.x < 0.0f || bc0.y < 0.0f || bc0.z < 0.0f || !cmb_pos_ok(bc0.w) ||\n"
        "            !isfinite(heat_q / cp_v)) cbad |= ST_RANGE;\n"
        "        if (!is_pre) {\n"
        "            if (p0 < 0.0f || bc1.x < 0.0f || bc1.y < 0.0f || bc1.z < 0.0f ||\n"
        "                !cmb_pos_ok(bc1.w) || !isfinite(p0 * p.dt * inv_dx2)) cbad |= ST_RANGE;\n"
        "        } else {\n"
        "            if (p0 < 0.0f || !cmb_pos_ok(d_diff) ||\n"
        "                !isfinite((d_diff / rho_ref) * p.dt * inv_dx2) ||\n"
        "                !isfinite((p0 / rho_ref) * p.dt * inv_dx)) cbad |= ST_RANGE;\n"
        "        }\n"
        "        if (cbad != 0u) atomic_fetch_or_explicit(&tg_bad, cbad, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
        "        if (tid == 0u) cmb_set_st(st, ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    if (!is_pre && !has_chi && tid < N) {\n"
        "        if (const_chi) chi_i = p0;\n"
        "        else { float z = (float)tid / (float)(N - 1u); float sz = sin(PI_F * z); chi_i = p0 * sz * sz; }\n"
        "    }\n"
        "    threadgroup float4 *aa = smem;\n"
        "    threadgroup float4 *bb = smem + N;\n"
        "    threadgroup float4 *cc = smem + 2u * N;\n"
        "    threadgroup float4 *dd = smem + 3u * N;\n"
        "\n"
        "    float4 inv_lew = float4(1.0f / p.lef, 1.0f / p.leo, 1.0f / p.lep, 1.0f);\n"
        "    float q_over_cp = heat_q / cp_v;\n"
        "    float dt_h = 0.5f * p.dt;\n"
        "    uint chem_end = is_pre ? N : (N - 1u);\n"
        "\n"
        "    for (uint step = 0u; step < p.n_steps; step++) {\n"
        "        // Half-step implicit chemistry\n"
        "        if (!frozen && a_pre > 0.0f && tid >= 1u && tid < chem_end) {\n"
        "            float xi = flame_chem_xi(u_i.x, u_i.y, u_i.w, dt_h, a_pre, t_act, stoich_s, q_over_cp, unimol);\n"
        "            u_i += float4(-xi, -stoich_s * xi, (1.0f + stoich_s) * xi, q_over_cp * xi);\n"
        "        }\n"
        "        if (tid < N) dd[tid] = u_i;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Build Crank-Nicolson float4 tridiagonal coefficients\n"
        "        float4 a_i = float4(0.0f), b_i = float4(1.0f), c_i = float4(0.0f), d_i = bc0;\n"
        "        if (tid < N) {\n"
        "            if (tid == 0u) {\n"
        "                d_i = bc0;\n"
        "            } else if (!is_pre && tid == N - 1u) {\n"
        "                d_i = bc1;\n"
        "            } else if (!is_pre) {\n"
        "                float4 r = (0.25f * p.dt * chi_i * inv_dx2) * inv_lew;\n"
        "                a_i = -r; b_i = float4(1.0f) + 2.0f * r; c_i = -r;\n"
        "                d_i = r * dd[tid - 1u] + (float4(1.0f) - 2.0f * r) * u_i + r * dd[tid + 1u];\n"
        "            } else {\n"
        "                float rho_i = const_rho ? rho_ref : (rho_ref * (bc0.w / u_i.w));\n"
        "                float4 rd = ((0.5f * p.dt * d_diff * inv_dx2) / rho_i) * inv_lew;\n"
        "                float4 ra = float4((0.5f * p.dt * p0 * inv_dx) / rho_i);\n"
        "                if (tid + 1u < N) {\n"
        "                    a_i = -(rd + ra); b_i = float4(1.0f) + 2.0f * rd + ra; c_i = -rd;\n"
        "                    d_i = (rd + ra) * dd[tid - 1u] + (float4(1.0f) - 2.0f * rd - ra) * u_i + rd * dd[tid + 1u];\n"
        "                } else {\n"
        "                    a_i = -(rd + ra); b_i = float4(1.0f) + rd + ra; c_i = float4(0.0f);\n"
        "                    d_i = (rd + ra) * dd[tid - 1u] + (float4(1.0f) - rd - ra) * u_i;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < N) { aa[tid] = a_i; bb[tid] = b_i; cc[tid] = c_i; dd[tid] = d_i; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Exact float4 Parallel Cyclic Reduction (all 4 fields at once)\n"
        "        for (uint s = 1u; s < N; s <<= 1u) {\n"
        "            float4 a_n = a_i, b_n = b_i, c_n = c_i, d_n = d_i;\n"
        "            if (tid < N) {\n"
        "                float4 k1 = (tid >= s) ? (a_i / bb[tid - s]) : float4(0.0f);\n"
        "                float4 k2 = (tid + s < N) ? (c_i / bb[tid + s]) : float4(0.0f);\n"
        "                a_n = (tid >= s) ? (-k1 * aa[tid - s]) : float4(0.0f);\n"
        "                c_n = (tid + s < N) ? (-k2 * cc[tid + s]) : float4(0.0f);\n"
        "                b_n = b_i - ((tid >= s) ? (k1 * cc[tid - s]) : float4(0.0f))\n"
        "                          - ((tid + s < N) ? (k2 * aa[tid + s]) : float4(0.0f));\n"
        "                d_n = d_i - ((tid >= s) ? (k1 * dd[tid - s]) : float4(0.0f))\n"
        "                          - ((tid + s < N) ? (k2 * dd[tid + s]) : float4(0.0f));\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid < N) {\n"
        "                a_i = a_n; b_i = b_n; c_i = c_n; d_i = d_n;\n"
        "                aa[tid] = a_i; bb[tid] = b_i; cc[tid] = c_i; dd[tid] = d_i;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid < N) u_i = d_i / b_i;\n"
        "\n"
        "        // Second half-step implicit chemistry\n"
        "        if (!frozen && a_pre > 0.0f && tid >= 1u && tid < chem_end) {\n"
        "            float xi = flame_chem_xi(u_i.x, u_i.y, u_i.w, dt_h, a_pre, t_act, stoich_s, q_over_cp, unimol);\n"
        "            u_i += float4(-xi, -stoich_s * xi, (1.0f + stoich_s) * xi, q_over_cp * xi);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Write outputs & check finiteness\n"
        "    if (tid < N) {\n"
        "        if (!isfinite(u_i.x) || !isfinite(u_i.y) || !isfinite(u_i.z) || !isfinite(u_i.w)) {\n"
        "            atomic_fetch_or_explicit(&tg_bad, ST_NONFINITE, memory_order_relaxed);\n"
        "        }\n"
        "        yf_out[base + tid] = u_i.x;\n"
        "        yo_out[base + tid] = u_i.y;\n"
        "        yp_out[base + tid] = u_i.z;\n"
        "        t_out[base + tid]  = u_i.w;\n"
        "        dd[tid] = u_i;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if ((atomic_load_explicit(&tg_bad, memory_order_relaxed) & ST_NONFINITE) != 0u) {\n"
        "        if (tid == 0u) cmb_set_st(st, ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    if (tid == 0u && (has_stats || need_met)) {\n"
        "        float t_max = 0.0f, pos_pk = 0.0f, sl_val = 0.0f, h_err = 0.0f, elem_err = 0.0f;\n"
        "        float h_ref = cp_v * bc0.w + heat_q * bc0.x;\n"
        "        float z_ref0 = bc0.x - bc0.y / stoich_s;\n"
        "        float z_ref1 = bc1.x - bc1.y / stoich_s;\n"
        "        float sc = 0.0f, ss = 0.0f;\n"
        "        for (uint i = 0u; i < N; i++) {\n"
        "            float4 ui = dd[i];\n"
        "            if (ui.w > t_max) { t_max = ui.w; pos_pk = is_pre ? ((float)i * p.dx) : ((float)i / (float)(N - 1u)); }\n"
        "            if (!frozen && a_pre > 0.0f && i >= 1u && i < chem_end) {\n"
        "                float rho_i = (is_pre && !const_rho) ? (rho_ref * (bc0.w / ui.w)) : rho_ref;\n"
        "                float ex = (t_act > 0.0f) ? exp(-t_act / ui.w) : 1.0f;\n"
        "                sl_val += rho_i * a_pre * fmax(0.0f, ui.x) * (unimol ? 1.0f : fmax(0.0f, ui.y)) * ex * p.dx;\n"
        "            }\n"
        "            if (is_pre) {\n"
        "                float he = fabs((cp_v * ui.w + heat_q * ui.x) - h_ref) / (fabs(h_ref) + 1.0f);\n"
        "                if (he > h_err) h_err = he;\n"
        "                float ee = fabs((ui.x - ui.y / stoich_s) - z_ref0) / (fabs(z_ref0) + 1.0f);\n"
        "                if (ee > elem_err) elem_err = ee;\n"
        "            } else {\n"
        "                float z = (float)i / (float)(N - 1u);\n"
        "                float hl = (1.0f - z) * (cp_v * bc0.w + heat_q * bc0.x) + z * (cp_v * bc1.w + heat_q * bc1.x);\n"
        "                float he = fabs((cp_v * ui.w + heat_q * ui.x) - hl) / (fabs(hl) + 1.0f);\n"
        "                if (he > h_err) h_err = he;\n"
        "                float zl = (1.0f - z) * z_ref0 + z * z_ref1;\n"
        "                float ee = fabs((ui.x - ui.y / stoich_s) - zl) / (fabs(z_ref1 - z_ref0) + 1.0f);\n"
        "                if (ee > elem_err) elem_err = ee;\n"
        "            }\n"
        "            if (need_met) cmb_ssq_add(sc, ss, ui.w);\n"
        "        }\n"
        "        if (is_pre && bc0.x > 0.0f) sl_val = sl_val / (rho_ref * bc0.x);\n"
        "        if (has_stats) {\n"
        "            if (!isfinite(t_max) || !isfinite(sl_val) || !isfinite(h_err) || !isfinite(elem_err)) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "            device float *so = stats_out + (size_t)f * 8u;\n"
        "            so[0] = t_max; so[1] = pos_pk; so[2] = sl_val; so[3] = h_err;\n"
        "            so[4] = elem_err; so[5] = dd[N / 2u].x; so[6] = dd[N / 2u].y; so[7] = 0.0f;\n"
        "        }\n"
        "        if (need_met) {\n"
        "            if (!isfinite(t_max) || !isfinite(sl_val)) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "            device float *mp = met_part + (size_t)tgid * 5u;\n"
        "            mp[0] = t_max; mp[1] = sl_val; mp[2] = sc; mp[3] = ss; mp[4] = t_max;\n"
        "        }\n"
        "    }\n"
        "    (void)tg_sz;\n"
        "}\n"
        "\n"
        "// General 1D flame kernel for 256 < N <= 1024 (parallel chemistry + 4-thread parallel Thomas)\n"
        "kernel void k_flame_gen(const device float *yf_in [[buffer(0)]],\n"
        "                        const device float *yo_in [[buffer(1)]],\n"
        "                        const device float *yp_in [[buffer(2)]],\n"
        "                        const device float *t_in [[buffer(3)]],\n"
        "                        const device float *cfg_in [[buffer(4)]],\n"
        "                        const device float *chi_in [[buffer(5)]],\n"
        "                        device float *yf_out [[buffer(6)]],\n"
        "                        device float *yo_out [[buffer(7)]],\n"
        "                        device float *yp_out [[buffer(8)]],\n"
        "                        device float *t_out [[buffer(9)]],\n"
        "                        device float *stats_out [[buffer(10)]],\n"
        "                        device float *ws [[buffer(11)]],\n"
        "                        device float *met_part [[buffer(12)]],\n"
        "                        device CombustStat *st [[buffer(13)]],\n"
        "                        constant FlameP &p [[buffer(14)]],\n"
        "                        uint tgid [[threadgroup_position_in_grid]],\n"
        "                        uint tid [[thread_position_in_threadgroup]]) {\n"
        "    uint f = p.f0 + tgid;\n"
        "    if (f >= p.f1) return;\n"
        "    uint N = p.nx;\n"
        "    const device float *cf = cfg_in + (size_t)f * 16u;\n"
        "    size_t base = (size_t)f * N;\n"
        "    bool is_pre = (p.mask & 1u) != 0u;\n"
        "    bool unimol = (p.mask & 2u) != 0u;\n"
        "    bool frozen = (p.mask & 4u) != 0u;\n"
        "    bool const_chi = (p.mask & 8u) != 0u;\n"
        "    bool const_rho = (p.mask & 16u) != 0u;\n"
        "    bool has_chi = (p.mask & 32u) != 0u;\n"
        "    bool has_stats = (p.mask & 64u) != 0u;\n"
        "    bool need_met = (p.mask & 128u) != 0u;\n"
        "\n"
        "    threadgroup atomic_uint tg_bad;\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint lbad = 0u;\n"
        "    if (tid < 16u && !isfinite(cf[tid])) lbad |= ST_NONFINITE;\n"
        "    device float *ubuf = ws + (size_t)tgid * (size_t)N * 13u;\n"
        "    device float *chi_b = ubuf + (size_t)N * 4u;\n"
        "    device float *cp_b  = ubuf + (size_t)N * 5u;\n"
        "    device float *dp_b  = ubuf + (size_t)N * 9u;\n"
        "    for (uint i = tid; i < N; i += 128u) {\n"
        "        float v0 = yf_in[base + i], v1 = yo_in[base + i], v2 = yp_in[base + i], v3 = t_in[base + i];\n"
        "        if (!isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3)) lbad |= ST_NONFINITE;\n"
        "        else if (v0 < 0.0f || v1 < 0.0f || v2 < 0.0f || !cmb_pos_ok(v3)) lbad |= ST_RANGE;\n"
        "        ubuf[0u * N + i] = v0; ubuf[1u * N + i] = v1; ubuf[2u * N + i] = v2; ubuf[3u * N + i] = v3;\n"
        "        if (has_chi) {\n"
        "            float cv = chi_in[base + i];\n"
        "            if (!isfinite(cv)) lbad |= ST_NONFINITE;\n"
        "            else if (cv < 0.0f) lbad |= ST_RANGE;\n"
        "            chi_b[i] = cv;\n"
        "        }\n"
        "    }\n"
        "    if (lbad != 0u) atomic_fetch_or_explicit(&tg_bad, lbad, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    uint bad = atomic_load_explicit(&tg_bad, memory_order_relaxed);\n"
        "    if ((bad & ST_NONFINITE) != 0u) { if (tid == 0u) cmb_set_st(st, ST_NONFINITE); return; }\n"
        "\n"
        "    float p0 = cf[0], d_diff = cf[1], stoich_s = cf[2], heat_q = cf[3];\n"
        "    float cp_v = cf[4], a_pre = cf[5], t_act = cf[6], rho_ref = cf[7];\n"
        "    float bc0[4] = {cf[8], cf[9], cf[10], cf[11]};\n"
        "    float bc1[4] = {cf[12], cf[13], cf[14], cf[15]};\n"
        "    float inv_dx = 1.0f / p.dx, inv_dx2 = inv_dx * inv_dx;\n"
        "    if (tid == 0u) {\n"
        "        uint cbad = 0u;\n"
        "        if (!cmb_pos_ok(stoich_s) || heat_q < 0.0f || !cmb_pos_ok(cp_v) ||\n"
        "            a_pre < 0.0f || t_act < 0.0f || !cmb_pos_ok(rho_ref) ||\n"
        "            bc0[0] < 0.0f || bc0[1] < 0.0f || bc0[2] < 0.0f || !cmb_pos_ok(bc0[3]) ||\n"
        "            !isfinite(heat_q / cp_v)) cbad |= ST_RANGE;\n"
        "        if (!is_pre) {\n"
        "            if (p0 < 0.0f || bc1[0] < 0.0f || bc1[1] < 0.0f || bc1[2] < 0.0f ||\n"
        "                !cmb_pos_ok(bc1[3]) || !isfinite(p0 * p.dt * inv_dx2)) cbad |= ST_RANGE;\n"
        "        } else {\n"
        "            if (p0 < 0.0f || !cmb_pos_ok(d_diff) ||\n"
        "                !isfinite((d_diff / rho_ref) * p.dt * inv_dx2) ||\n"
        "                !isfinite((p0 / rho_ref) * p.dt * inv_dx)) cbad |= ST_RANGE;\n"
        "        }\n"
        "        if (cbad != 0u) atomic_fetch_or_explicit(&tg_bad, cbad, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
        "        if (tid == 0u) cmb_set_st(st, ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    if (!is_pre && !has_chi) {\n"
        "        for (uint i = tid; i < N; i += 128u) {\n"
        "            if (const_chi) chi_b[i] = p0;\n"
        "            else { float z = (float)i / (float)(N - 1u); float sz = sin(PI_F * z); chi_b[i] = p0 * sz * sz; }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "    float lew[4] = {p.lef, p.leo, p.lep, 1.0f};\n"
        "    float q_over_cp = heat_q / cp_v, dt_h = 0.5f * p.dt;\n"
        "    uint chem_end = is_pre ? N : (N - 1u);\n"
        "\n"
        "    for (uint step = 0u; step < p.n_steps; step++) {\n"
        "        if (!frozen && a_pre > 0.0f) {\n"
        "            for (uint i = 1u + tid; i < chem_end; i += 128u) {\n"
        "                float yf = ubuf[0u * N + i], yo = ubuf[1u * N + i], yp = ubuf[2u * N + i], tv = ubuf[3u * N + i];\n"
        "                float xi = flame_chem_xi(yf, yo, tv, dt_h, a_pre, t_act, stoich_s, q_over_cp, unimol);\n"
        "                ubuf[0u * N + i] = yf - xi; ubuf[1u * N + i] = yo - stoich_s * xi;\n"
        "                ubuf[2u * N + i] = yp + (1.0f + stoich_s) * xi; ubuf[3u * N + i] = tv + q_over_cp * xi;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        // 4 threads (tid 0..3) solve the 4 Thomas systems concurrently.\n"
        "        // Forward elimination reads ubuf[3*N + i] (T) for variable-density\n"
        "        // premixed flames, so synchronize before back-substitution writes ubuf.\n"
        "        if (tid < 4u) {\n"
        "            uint m = tid;\n"
        "            device float *u = ubuf + m * N;\n"
        "            device float *cp = cp_b + m * N;\n"
        "            device float *dp = dp_b + m * N;\n"
        "            cp[0] = 0.0f; dp[0] = bc0[m];\n"
        "            float dm = d_diff / lew[m];\n"
        "            for (uint i = 1u; i < N; i++) {\n"
        "                float ai = 0.0f, bi = 1.0f, ci = 0.0f, di = bc1[m];\n"
        "                if (!is_pre) {\n"
        "                    if (i + 1u < N) {\n"
        "                        float r = (0.25f * p.dt * (chi_b[i] / lew[m])) * inv_dx2;\n"
        "                        ai = -r; bi = 1.0f + 2.0f * r; ci = -r;\n"
        "                        di = r * u[i - 1u] + (1.0f - 2.0f * r) * u[i] + r * u[i + 1u];\n"
        "                    }\n"
        "                } else {\n"
        "                    float rho_i = const_rho ? rho_ref : (rho_ref * (bc0[3] / ubuf[3u * N + i]));\n"
        "                    float rd = (0.5f * p.dt * dm / rho_i) * inv_dx2;\n"
        "                    float ra = (0.5f * p.dt * p0 / rho_i) * inv_dx;\n"
        "                    if (i + 1u < N) {\n"
        "                        ai = -(rd + ra); bi = 1.0f + 2.0f * rd + ra; ci = -rd;\n"
        "                        di = (rd + ra) * u[i - 1u] + (1.0f - 2.0f * rd - ra) * u[i] + rd * u[i + 1u];\n"
        "                    } else {\n"
        "                        ai = -(rd + ra); bi = 1.0f + rd + ra; ci = 0.0f;\n"
        "                        di = (rd + ra) * u[i - 1u] + (1.0f - rd - ra) * u[i];\n"
        "                    }\n"
        "                }\n"
        "                float denom = bi - ai * cp[i - 1u];\n"
        "                cp[i] = (i + 1u < N) ? (ci / denom) : 0.0f;\n"
        "                dp[i] = (di - ai * dp[i - 1u]) / denom;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (tid < 4u) {\n"
        "            uint m = tid;\n"
        "            device float *u = ubuf + m * N;\n"
        "            device float *cp = cp_b + m * N;\n"
        "            device float *dp = dp_b + m * N;\n"
        "            u[N - 1u] = dp[N - 1u];\n"
        "            for (int i = (int)N - 2; i >= 0; i--) u[i] = dp[i] - cp[i] * u[i + 1];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (!frozen && a_pre > 0.0f) {\n"
        "            for (uint i = 1u + tid; i < chem_end; i += 128u) {\n"
        "                float yf = ubuf[0u * N + i], yo = ubuf[1u * N + i], yp = ubuf[2u * N + i], tv = ubuf[3u * N + i];\n"
        "                float xi = flame_chem_xi(yf, yo, tv, dt_h, a_pre, t_act, stoich_s, q_over_cp, unimol);\n"
        "                ubuf[0u * N + i] = yf - xi; ubuf[1u * N + i] = yo - stoich_s * xi;\n"
        "                ubuf[2u * N + i] = yp + (1.0f + stoich_s) * xi; ubuf[3u * N + i] = tv + q_over_cp * xi;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    for (uint i = tid; i < N; i += 128u) {\n"
        "        float v0 = ubuf[0u * N + i], v1 = ubuf[1u * N + i], v2 = ubuf[2u * N + i], v3 = ubuf[3u * N + i];\n"
        "        if (!isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3)) {\n"
        "            atomic_fetch_or_explicit(&tg_bad, ST_NONFINITE, memory_order_relaxed);\n"
        "        }\n"
        "        yf_out[base + i] = v0; yo_out[base + i] = v1; yp_out[base + i] = v2; t_out[base + i] = v3;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if ((atomic_load_explicit(&tg_bad, memory_order_relaxed) & ST_NONFINITE) != 0u) {\n"
        "        if (tid == 0u) cmb_set_st(st, ST_NONFINITE); return;\n"
        "    }\n"
        "    if (tid == 0u && (has_stats || need_met)) {\n"
        "        float t_max = 0.0f, pos_pk = 0.0f, sl_val = 0.0f, h_err = 0.0f, elem_err = 0.0f;\n"
        "        float h_ref = cp_v * bc0[3] + heat_q * bc0[0];\n"
        "        float z_ref0 = bc0[0] - bc0[1] / stoich_s, z_ref1 = bc1[0] - bc1[1] / stoich_s;\n"
        "        float sc = 0.0f, ss = 0.0f;\n"
        "        for (uint i = 0u; i < N; i++) {\n"
        "            float yf = ubuf[0u * N + i], yo = ubuf[1u * N + i], tv = ubuf[3u * N + i];\n"
        "            if (tv > t_max) { t_max = tv; pos_pk = is_pre ? ((float)i * p.dx) : ((float)i / (float)(N - 1u)); }\n"
        "            if (!frozen && a_pre > 0.0f && i >= 1u && i < chem_end) {\n"
        "                float rho_i = (is_pre && !const_rho) ? (rho_ref * (bc0[3] / tv)) : rho_ref;\n"
        "                float ex = (t_act > 0.0f) ? exp(-t_act / tv) : 1.0f;\n"
        "                sl_val += rho_i * a_pre * fmax(0.0f, yf) * (unimol ? 1.0f : fmax(0.0f, yo)) * ex * p.dx;\n"
        "            }\n"
        "            if (is_pre) {\n"
        "                float he = fabs((cp_v * tv + heat_q * yf) - h_ref) / (fabs(h_ref) + 1.0f);\n"
        "                if (he > h_err) h_err = he;\n"
        "                float ee = fabs((yf - yo / stoich_s) - z_ref0) / (fabs(z_ref0) + 1.0f);\n"
        "                if (ee > elem_err) elem_err = ee;\n"
        "            } else {\n"
        "                float z = (float)i / (float)(N - 1u);\n"
        "                float hl = (1.0f - z) * (cp_v * bc0[3] + heat_q * bc0[0]) + z * (cp_v * bc1[3] + heat_q * bc1[0]);\n"
        "                float he = fabs((cp_v * tv + heat_q * yf) - hl) / (fabs(hl) + 1.0f);\n"
        "                if (he > h_err) h_err = he;\n"
        "                float zl = (1.0f - z) * z_ref0 + z * z_ref1;\n"
        "                float ee = fabs((yf - yo / stoich_s) - zl) / (fabs(z_ref1 - z_ref0) + 1.0f);\n"
        "                if (ee > elem_err) elem_err = ee;\n"
        "            }\n"
        "            if (need_met) cmb_ssq_add(sc, ss, tv);\n"
        "        }\n"
        "        if (is_pre && bc0[0] > 0.0f) sl_val = sl_val / (rho_ref * bc0[0]);\n"
        "        if (has_stats) {\n"
        "            if (!isfinite(t_max) || !isfinite(sl_val) || !isfinite(h_err) || !isfinite(elem_err)) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "            device float *so = stats_out + (size_t)f * 8u;\n"
        "            so[0] = t_max; so[1] = pos_pk; so[2] = sl_val; so[3] = h_err;\n"
        "            so[4] = elem_err; so[5] = ubuf[N / 2u]; so[6] = ubuf[N + N / 2u]; so[7] = 0.0f;\n"
        "        }\n"
        "        if (need_met) {\n"
        "            if (!isfinite(t_max) || !isfinite(sl_val)) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "            device float *mp = met_part + (size_t)tgid * 5u;\n"
        "            mp[0] = t_max; mp[1] = sl_val; mp[2] = sc; mp[3] = ss; mp[4] = t_max;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Pillar 5 Helpers & Kernels (1D Reactive Euler Detonation & CJ/ZND) ----\n"
        "static inline float4 det_slope4(float4 a, float4 b, bool van_leer) {\n"
        "    float4 res = float4(0.0f);\n"
        "    for (int m = 0; m < 4; m++) {\n"
        "        float am = a[m], bm = b[m];\n"
        "        if (am * bm > 0.0f) {\n"
        "            if (van_leer) {\n"
        "                float den = am + bm;\n"
        "                if (den != 0.0f) {\n"
        "                    float num = 2.0f * am * bm;\n"
        "                    if (!isfinite(num)) {\n"
        "                        float mn = fabs(am) < fabs(bm) ? am : bm;\n"
        "                        float mx = fabs(am) < fabs(bm) ? bm : am;\n"
        "                        res[m] = (2.0f * mn) / (1.0f + mn / mx);\n"
        "                    } else res[m] = num / den;\n"
        "                }\n"
        "            } else res[m] = fabs(am) < fabs(bm) ? am : bm;\n"
        "        }\n"
        "    }\n"
        "    return res;\n"
        "}\n"
        "\n"
        "static inline float4 det_cons_to_prim(float4 U, float gam, float q_heat) {\n"
        "    float r = fmax(1.0e-12f, U.x);\n"
        "    float u = U.y / r;\n"
        "    float l = U.w / r;\n"
        "    if (l < 0.0f) l = 0.0f; if (l > 1.0f) l = 1.0f;\n"
        "    float eth = U.z / r - 0.5f * u * u - q_heat * (1.0f - l);\n"
        "    float p = fmax(1.0e-10f, (gam - 1.0f) * r * eth);\n"
        "    return float4(r, u, p, l);\n"
        "}\n"
        "\n"
        "static inline float4 det_hllc4(float4 pL, float4 pR, float gam, float q_heat) {\n"
        "    float rL = fmax(1.0e-12f, pL.x), uL = pL.y, prL = fmax(1.0e-10f, pL.z), lL = clamp(pL.w, 0.0f, 1.0f);\n"
        "    float rR = fmax(1.0e-12f, pR.x), uR = pR.y, prR = fmax(1.0e-10f, pR.z), lR = clamp(pR.w, 0.0f, 1.0f);\n"
        "    float gm1 = gam - 1.0f;\n"
        "    float cL = sqrt(fmax(1.0e-12f, (gam * prL) / rL));\n"
        "    float cR = sqrt(fmax(1.0e-12f, (gam * prR) / rR));\n"
        "    float sL = fmin(uL - cL, uR - cR);\n"
        "    float sR = fmax(uL + cL, uR + cR);\n"
        "    float EL = prL / gm1 + 0.5f * rL * uL * uL + rL * q_heat * (1.0f - lL);\n"
        "    float ER = prR / gm1 + 0.5f * rR * uR * uR + rR * q_heat * (1.0f - lR);\n"
        "    float4 fL = float4(rL * uL, rL * uL * uL + prL, (EL + prL) * uL, rL * uL * lL);\n"
        "    if (sL >= 0.0f) return fL;\n"
        "    float4 fR = float4(rR * uR, rR * uR * uR + prR, (ER + prR) * uR, rR * uR * lR);\n"
        "    if (sR <= 0.0f) return fR;\n"
        "    float num_s = prR - prL + rL * uL * (sL - uL) - rR * uR * (sR - uR);\n"
        "    float den_s = rL * (sL - uL) - rR * (sR - uR);\n"
        "    float sM = (fabs(den_s) > 1.0e-20f) ? (num_s / den_s) : (0.5f * (uL + uR));\n"
        "    if (sM >= 0.0f) {\n"
        "        float dn = sL - sM;\n"
        "        float fac = (fabs(dn) > 1.0e-20f) ? (rL * (sL - uL) / dn) : rL;\n"
        "        float4 uS = float4(fac, fac * sM,\n"
        "                           fac * (EL / rL + (sM - uL) * (sM + prL / (rL * (sL - uL)))),\n"
        "                           fac * lL);\n"
        "        return fL + sL * (uS - float4(rL, rL * uL, EL, rL * lL));\n"
        "    } else {\n"
        "        float dn = sR - sM;\n"
        "        float fac = (fabs(dn) > 1.0e-20f) ? (rR * (sR - uR) / dn) : rR;\n"
        "        float4 uS = float4(fac, fac * sM,\n"
        "                           fac * (ER / rR + (sM - uR) * (sM + prR / (rR * (sR - uR)))),\n"
        "                           fac * lR);\n"
        "        return fR + sR * (uS - float4(rR, rR * uR, ER, rR * lR));\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float det_burn_dev(float lam0, float eth0, float gam, float q_heat,\n"
        "                                 float r_spec, float k_arrh, float t_act, float t_ign,\n"
        "                                 float dt_h, bool ord2) {\n"
        "    if (k_arrh <= 0.0f || lam0 >= 1.0f) return lam0 > 1.0f ? 1.0f : lam0;\n"
        "    float gm1_r = (gam - 1.0f) / r_spec;\n"
        "    float T0 = gm1_r * eth0;\n"
        "    if (T0 <= 1.0e-6f || (t_ign > 0.0f && T0 < t_ign)) return lam0;\n"
        "    float lo = lam0, hi = 1.0f, dtk = dt_h * k_arrh;\n"
        "    float ex0 = (t_act > 0.0f) ? exp(-t_act / T0) : 1.0f;\n"
        "    float rem0 = 1.0f - lam0;\n"
        "    float r0 = dtk * (ord2 ? (rem0 * rem0) : rem0) * ex0;\n"
        "    float lam = lam0 + r0 / (1.0f + dtk * (ord2 ? (2.0f * rem0) : 1.0f) * ex0);\n"
        "    if (lam > 1.0f) lam = 1.0f;\n"
        "    for (int it = 0; it < 10; it++) {\n"
        "        float rem = 1.0f - lam;\n"
        "        float Ti = gm1_r * (eth0 + q_heat * (lam - lam0));\n"
        "        float ex = (t_act > 0.0f && Ti > 1.0e-6f) ? exp(-t_act / Ti) : 1.0f;\n"
        "        float pr = ord2 ? (rem * rem) : rem;\n"
        "        float g = (lam - lam0) - dtk * pr * ex;\n"
        "        if (g < 0.0f) lo = lam; else hi = lam;\n"
        "        if (fabs(g) <= 1.0e-7f || (hi - lo) <= 1.0e-7f) break;\n"
        "        float dpr = ord2 ? (-2.0f * rem) : -1.0f;\n"
        "        float dln = (t_act > 0.0f && Ti > 1.0e-6f) ? ((t_act * gm1_r * q_heat) / (Ti * Ti)) : 0.0f;\n"
        "        float dg = 1.0f - dtk * ex * (dpr + pr * dln);\n"
        "        float nxt = 0.5f * (lo + hi);\n"
        "        if (fabs(dg) > 1.0e-12f && isfinite(dg)) {\n"
        "            float cand = lam - g / dg;\n"
        "            if (cand > lo && cand < hi) nxt = cand;\n"
        "        }\n"
        "        lam = nxt;\n"
        "    }\n"
        "    if (lam < lam0) lam = lam0; if (lam > 1.0f) lam = 1.0f;\n"
        "    return lam;\n"
        "}\n"
        "\n"
        "static inline void det_cj_znd_dev(float gam, float q_heat, float r_spec, float k_arrh,\n"
        "                                  float t_act, float rho0, float p0, bool ord2,\n"
        "                                  thread float *o) {\n"
        "    float c0 = sqrt((gam * p0) / rho0);\n"
        "    float hq = 0.5f * (gam * gam - 1.0f) * q_heat;\n"
        "    float d_cj = sqrt(c0 * c0 + hq) + sqrt(hq);\n"
        "    float m_cj = d_cj / c0, m2 = m_cj * m_cj;\n"
        "    float p_cj = p0 * ((1.0f + gam * m2) / (gam + 1.0f));\n"
        "    float rho_cj = rho0 * (((gam + 1.0f) * m2) / (1.0f + gam * m2));\n"
        "    float u_cj = d_cj * (1.0f - rho0 / rho_cj);\n"
        "    float t_cj = p_cj / (rho_cj * r_spec);\n"
        "    float ma_cj = (d_cj - u_cj) / sqrt((gam * p_cj) / rho_cj);\n"
        "    float p_vn = p0 * (1.0f + ((2.0f * gam) / (gam + 1.0f)) * (m2 - 1.0f));\n"
        "    float rho_vn = rho0 * (((gam + 1.0f) * m2) / ((gam - 1.0f) * m2 + 2.0f));\n"
        "    float u_vn = d_cj * (1.0f - rho0 / rho_vn);\n"
        "    float t_vn = p_vn / (rho_vn * r_spec);\n"
        "    float l_ind = 0.0f, l_half = 0.0f;\n"
        "    if (k_arrh > 0.0f && q_heat > 0.0f) {\n"
        "        const float dl = 0.99f / 64.0f;\n"
        "        float x_cur = 0.0f, max_dldx = -1.0f;\n"
        "        for (uint q = 0u; q < 64u; q++) {\n"
        "            float lam = ((float)q + 0.5f) * dl;\n"
        "            float delta = sqrt(fmax(0.0f, 1.0f - lam));\n"
        "            float pl = p0 * ((1.0f + gam * m2) / (gam + 1.0f) +\n"
        "                             ((gam * (m2 - 1.0f)) / (gam + 1.0f)) * delta);\n"
        "            float vr = (1.0f + gam * m2 - (m2 - 1.0f) * delta) / ((gam + 1.0f) * m2);\n"
        "            float rl = rho0 / vr, wl = d_cj * vr, tl = pl / (rl * r_spec);\n"
        "            float rem = 1.0f - lam;\n"
        "            float rdot = k_arrh * (ord2 ? (rem * rem) : rem) * ((t_act > 0.0f) ? exp(-t_act / tl) : 1.0f);\n"
        "            if (rdot > 1.0e-30f) {\n"
        "                float dldx = rdot / wl, dxs = (wl / rdot) * dl;\n"
        "                if (dldx > max_dldx) { max_dldx = dldx; l_ind = x_cur + 0.5f * dxs; }\n"
        "                if (lam < 0.5f) {\n"
        "                    float wf = (lam + 0.5f * dl <= 0.5f) ? 1.0f : ((0.5f - (lam - 0.5f * dl)) / dl);\n"
        "                    if (wf > 0.0f) l_half += dxs * wf;\n"
        "                }\n"
        "                x_cur += dxs;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    o[0] = d_cj; o[1] = m_cj; o[2] = p_cj; o[3] = rho_cj; o[4] = u_cj;\n"
        "    o[5] = t_cj; o[6] = ma_cj; o[7] = p_vn; o[8] = rho_vn; o[9] = u_vn;\n"
        "    o[10] = t_vn; o[11] = l_ind; o[12] = l_half;\n"
        "}\n"
        "\n"
        "// Persistent TG-SRAM Detonation Kernel (N <= 512, <= 16.016 KiB SRAM)\n"
        "kernel void k_det_tgsram(const device float *rho_in [[buffer(0)]],\n"
        "                         const device float *u_in [[buffer(1)]],\n"
        "                         const device float *p_in [[buffer(2)]],\n"
        "                         const device float *lam_in [[buffer(3)]],\n"
        "                         const device float *cfg_in [[buffer(4)]],\n"
        "                         device float *rho_out [[buffer(5)]],\n"
        "                         device float *u_out [[buffer(6)]],\n"
        "                         device float *p_out [[buffer(7)]],\n"
        "                         device float *lam_out [[buffer(8)]],\n"
        "                         device float *cj_out [[buffer(9)]],\n"
        "                         device float *met_part [[buffer(10)]],\n"
        "                         device CombustStat *st [[buffer(11)]],\n"
        "                         constant DetP &p [[buffer(12)]],\n"
        "                         threadgroup float4 *smem [[threadgroup(0)]],\n"
        "                         uint tgid [[threadgroup_position_in_grid]],\n"
        "                         uint tid [[thread_position_in_threadgroup]],\n"
        "                         uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    uint b = p.t0 + tgid;\n"
        "    if (b >= p.t1) return;\n"
        "    uint N = p.nx;\n"
        "    const device float *cf = cfg_in + (size_t)b * 16u;\n"
        "    size_t base = (size_t)b * N;\n"
        "    bool first_ord = (p.mask & 1u) != 0u;\n"
        "    bool van_leer  = (p.mask & 2u) != 0u;\n"
        "    bool ord2      = (p.mask & 4u) != 0u;\n"
        "    bool has_cj    = (p.mask & 8u) != 0u;\n"
        "    bool need_met  = (p.mask & 16u) != 0u;\n"
        "\n"
        "    threadgroup atomic_uint tg_bad;\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint lbad = 0u;\n"
        "    if (tid < 16u && !isfinite(cf[tid])) lbad |= ST_NONFINITE;\n"
        "    float4 Ua = float4(0.0f), Ub = float4(0.0f);\n"
        "    float gam = cf[0], q_heat = cf[1], r_spec = cf[2], k_arrh = cf[3];\n"
        "    float t_act = cf[4], t_ign = cf[5], rho0 = cf[6], p0 = cf[7];\n"
        "    for (uint slot = 0u; slot < 2u; slot++) {\n"
        "        uint i = tid + slot * tg_sz;\n"
        "        if (i < N) {\n"
        "            float r = rho_in[base + i], u = u_in[base + i], pr = p_in[base + i], l = lam_in[base + i];\n"
        "            if (!isfinite(r) || !isfinite(u) || !isfinite(pr) || !isfinite(l)) lbad |= ST_NONFINITE;\n"
        "            else if (!cmb_pos_ok(r) || !cmb_pos_ok(pr) || l < 0.0f || l > 1.0f) lbad |= ST_RANGE;\n"
        "            else if (gam > 1.0f) {\n"
        "                float E = pr / (gam - 1.0f) + 0.5f * r * u * u + r * q_heat * (1.0f - l);\n"
        "                float4 U = float4(r, r * u, E, r * l);\n"
        "                if (slot == 0u) Ua = U; else Ub = U;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (lbad != 0u) atomic_fetch_or_explicit(&tg_bad, lbad, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if ((atomic_load_explicit(&tg_bad, memory_order_relaxed) & ST_NONFINITE) != 0u) {\n"
        "        if (tid == 0u) cmb_set_st(st, ST_NONFINITE); return;\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (gam <= 1.0f || !cmb_pos_ok(gam - 1.0f) || q_heat < 0.0f || !cmb_pos_ok(r_spec) ||\n"
        "            k_arrh < 0.0f || t_act < 0.0f || t_ign < 0.0f || !cmb_pos_ok(rho0) || !cmb_pos_ok(p0) ||\n"
        "            !isfinite((gam * p0) / rho0) || !isfinite((gam * gam - 1.0f) * q_heat)) {\n"
        "            atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
        "        if (tid == 0u) cmb_set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "\n"
        "    threadgroup float4 *P = smem;\n"
        "    threadgroup float4 *F = smem + N;\n"
        "\n"
        "    // Save initial conservation totals in F[0..2] via thread 0\n"
        "    if (tid < N) P[tid] = Ua;\n"
        "    if (tid + tg_sz < N) P[tid + tg_sz] = Ub;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    threadgroup float init_tot[3];\n"
        "    if (tid == 0u) {\n"
        "        float mi = 0.0f, moi = 0.0f, ei = 0.0f;\n"
        "        for (uint i = 0u; i < N; i++) { mi += P[i].x; moi += P[i].y; ei += P[i].z; }\n"
        "        init_tot[0] = mi; init_tot[1] = moi; init_tot[2] = ei;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint step = 0u; step < p.n_steps; step++) {\n"
        "        // Strang Step 1: half-step implicit burn\n"
        "        if (k_arrh > 0.0f) {\n"
        "            if (tid < N) {\n"
        "                float r = fmax(1.0e-12f, Ua.x), u = Ua.y / r, l = clamp(Ua.w / r, 0.0f, 1.0f);\n"
        "                float eth = Ua.z / r - 0.5f * u * u - q_heat * (1.0f - l);\n"
        "                Ua.w = r * det_burn_dev(l, eth, gam, q_heat, r_spec, k_arrh, t_act, t_ign, p.dt_h, ord2);\n"
        "            }\n"
        "            if (tid + tg_sz < N) {\n"
        "                float r = fmax(1.0e-12f, Ub.x), u = Ub.y / r, l = clamp(Ub.w / r, 0.0f, 1.0f);\n"
        "                float eth = Ub.z / r - 0.5f * u * u - q_heat * (1.0f - l);\n"
        "                Ub.w = r * det_burn_dev(l, eth, gam, q_heat, r_spec, k_arrh, t_act, t_ign, p.dt_h, ord2);\n"
        "            }\n"
        "        }\n"
        "        float4 Ua0 = Ua, Ub0 = Ub;\n"
        "        for (uint rk = 0u; rk < 2u; rk++) {\n"
        "            if (tid < N) P[tid] = det_cons_to_prim(Ua, gam, q_heat);\n"
        "            if (tid + tg_sz < N) P[tid + tg_sz] = det_cons_to_prim(Ub, gam, q_heat);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            // Ghost states\n"
        "            float4 gL = (p.bc_mode == 2u) ? P[N - 1u] : float4(P[0].x, (p.bc_mode == 0u ? -P[0].y : P[0].y), P[0].z, P[0].w);\n"
        "            float4 gR = (p.bc_mode == 2u) ? P[0] : float4(P[N - 1u].x, (p.bc_mode == 0u ? -P[N - 1u].y : P[N - 1u].y), P[N - 1u].z, P[N - 1u].w);\n"
        "            // Single HLLC flux per interface j = 0..N\n"
        "            for (uint j = tid; j <= N; j += tg_sz) {\n"
        "                float4 pL, pR;\n"
        "                if (j == 0u) {\n"
        "                    float4 s0 = first_ord ? float4(0.0f) : det_slope4(P[0] - gL, P[1] - P[0], van_leer);\n"
        "                    if (p.bc_mode == 2u) {\n"
        "                        float4 sN = first_ord ? float4(0.0f) : det_slope4(P[N - 1u] - P[N - 2u], gR - P[N - 1u], van_leer);\n"
        "                        pL = P[N - 1u] + 0.5f * sN;\n"
        "                    } else {\n"
        "                        pL = gL;\n"
        "                    }\n"
        "                    pR = P[0] - 0.5f * s0;\n"
        "                } else if (j == N) {\n"
        "                    float4 sN = first_ord ? float4(0.0f) : det_slope4(P[N - 1u] - P[N - 2u], gR - P[N - 1u], van_leer);\n"
        "                    pL = P[N - 1u] + 0.5f * sN;\n"
        "                    if (p.bc_mode == 2u) {\n"
        "                        float4 s0 = first_ord ? float4(0.0f) : det_slope4(P[0] - gL, P[1] - P[0], van_leer);\n"
        "                        pR = P[0] - 0.5f * s0;\n"
        "                    } else {\n"
        "                        pR = gR;\n"
        "                    }\n"
        "                } else {\n"
        "                    uint iL = j - 1u, iR = j;\n"
        "                    float4 pLm = (iL == 0u) ? gL : P[iL - 1u];\n"
        "                    float4 pRp = (iR + 1u == N) ? gR : P[iR + 1u];\n"
        "                    float4 sL = first_ord ? float4(0.0f) : det_slope4(P[iL] - pLm, P[iR] - P[iL], van_leer);\n"
        "                    float4 sR = first_ord ? float4(0.0f) : det_slope4(P[iR] - P[iL], pRp - P[iR], van_leer);\n"
        "                    pL = P[iL] + 0.5f * sL;\n"
        "                    pR = P[iR] - 0.5f * sR;\n"
        "                }\n"
        "                F[j] = det_hllc4(pL, pR, gam, q_heat);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid < N) {\n"
        "                float4 df = p.dtdx * (F[tid + 1u] - F[tid]);\n"
        "                Ua = (rk == 0u) ? (Ua - df) : (0.5f * (Ua0 + (Ua - df)));\n"
        "            }\n"
        "            if (tid + tg_sz < N) {\n"
        "                uint j = tid + tg_sz;\n"
        "                float4 df = p.dtdx * (F[j + 1u] - F[j]);\n"
        "                Ub = (rk == 0u) ? (Ub - df) : (0.5f * (Ub0 + (Ub - df)));\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        // Strang Step 3: half-step implicit burn\n"
        "        if (k_arrh > 0.0f) {\n"
        "            if (tid < N) {\n"
        "                float r = fmax(1.0e-12f, Ua.x), u = Ua.y / r, l = clamp(Ua.w / r, 0.0f, 1.0f);\n"
        "                float eth = Ua.z / r - 0.5f * u * u - q_heat * (1.0f - l);\n"
        "                Ua.w = r * det_burn_dev(l, eth, gam, q_heat, r_spec, k_arrh, t_act, t_ign, p.dt_h, ord2);\n"
        "            }\n"
        "            if (tid + tg_sz < N) {\n"
        "                float r = fmax(1.0e-12f, Ub.x), u = Ub.y / r, l = clamp(Ub.w / r, 0.0f, 1.0f);\n"
        "                float eth = Ub.z / r - 0.5f * u * u - q_heat * (1.0f - l);\n"
        "                Ub.w = r * det_burn_dev(l, eth, gam, q_heat, r_spec, k_arrh, t_act, t_ign, p.dt_h, ord2);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Store final conserved in P[N] for conservation check, write primitives\n"
        "    for (uint slot = 0u; slot < 2u; slot++) {\n"
        "        uint i = tid + slot * tg_sz;\n"
        "        if (i < N) {\n"
        "            float4 U = (slot == 0u) ? Ua : Ub;\n"
        "            P[i] = U;\n"
        "            if (!isfinite(U.x) || !isfinite(U.y) || !isfinite(U.z) || !isfinite(U.w) || U.x <= 0.0f) {\n"
        "                atomic_fetch_or_explicit(&tg_bad, ST_NONFINITE, memory_order_relaxed);\n"
        "            } else {\n"
        "                float r = U.x, u = U.y / r, l = clamp(U.w / r, 0.0f, 1.0f);\n"
        "                float pr = (gam - 1.0f) * r * (U.z / r - 0.5f * u * u - q_heat * (1.0f - l));\n"
        "                if (!isfinite(pr)) atomic_fetch_or_explicit(&tg_bad, ST_NONFINITE, memory_order_relaxed);\n"
        "                else {\n"
        "                    if (pr < 1.0e-10f) pr = 1.0e-10f;\n"
        "                    rho_out[base + i] = r; u_out[base + i] = u; p_out[base + i] = pr; lam_out[base + i] = l;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if ((atomic_load_explicit(&tg_bad, memory_order_relaxed) & ST_NONFINITE) != 0u) {\n"
        "        if (tid == 0u) cmb_set_st(st, ST_NONFINITE); return;\n"
        "    }\n"
        "    if (tid == 0u && (has_cj || need_met)) {\n"
        "        float mf = 0.0f, mof = 0.0f, ef = 0.0f, p_max = 0.0f, sc = 0.0f, ss = 0.0f;\n"
        "        for (uint i = 0u; i < N; i++) {\n"
        "            float4 U = P[i];\n"
        "            mf += U.x; mof += U.y; ef += U.z;\n"
        "            float pv = p_out[base + i];\n"
        "            if (pv > p_max) p_max = pv;\n"
        "            if (need_met) cmb_ssq_add(sc, ss, pv);\n"
        "        }\n"
        "        float cj[16];\n"
        "        det_cj_znd_dev(gam, q_heat, r_spec, k_arrh, t_act, rho0, p0, ord2, cj);\n"
        "        cj[13] = fabs(mf - init_tot[0]) / (fabs(init_tot[0]) + 1.0e-12f);\n"
        "        cj[14] = fabs(mof - init_tot[1]) / (fabs(init_tot[1]) + fabs(init_tot[0]) * cj[0] + 1.0e-12f);\n"
        "        cj[15] = fabs(ef - init_tot[2]) / (fabs(init_tot[2]) + 1.0e-12f);\n"
        "        if (has_cj) {\n"
        "            device float *co = cj_out + (size_t)b * 16u;\n"
        "            for (uint j = 0u; j < 16u; j++) {\n"
        "                if (!isfinite(cj[j])) cmb_set_st(st, ST_NONFINITE);\n"
        "                co[j] = cj[j];\n"
        "            }\n"
        "        }\n"
        "        if (need_met) {\n"
        "            if (!isfinite(p_max) || !isfinite(cj[0])) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "            device float *mp = met_part + (size_t)tgid * 5u;\n"
        "            mp[0] = p_max; mp[1] = cj[0]; mp[2] = sc; mp[3] = ss; mp[4] = p_max;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// General Global-Memory Detonation Kernels (512 < N <= 4096, single CB)\n"
        "kernel void k_det_gen_init(const device float *rho_in [[buffer(0)]],\n"
        "                           const device float *u_in [[buffer(1)]],\n"
        "                           const device float *p_in [[buffer(2)]],\n"
        "                           const device float *lam_in [[buffer(3)]],\n"
        "                           const device float *cfg_in [[buffer(4)]],\n"
        "                           device float4 *u0_buf [[buffer(5)]],\n"
        "                           device float *init_tots [[buffer(6)]],\n"
        "                           device CombustStat *st [[buffer(7)]],\n"
        "                           constant DetP &p [[buffer(8)]],\n"
        "                           uint tgid [[threadgroup_position_in_grid]],\n"
        "                           uint tid [[thread_position_in_threadgroup]]) {\n"
        "    uint b = p.t0 + tgid;\n"
        "    if (b >= p.t1) return;\n"
        "    uint N = p.nx;\n"
        "    const device float *cf = cfg_in + (size_t)b * 16u;\n"
        "    size_t base = (size_t)b * N;\n"
        "    size_t lbase = (size_t)tgid * N;\n"
        "    uint lbad = 0u;\n"
        "    if (tid < 16u && !isfinite(cf[tid])) lbad |= ST_NONFINITE;\n"
        "    float gam = cf[0], q_heat = cf[1], r_spec = cf[2], k_arrh = cf[3];\n"
        "    float t_act = cf[4], t_ign = cf[5], rho0 = cf[6], p0 = cf[7];\n"
        "    for (uint i = tid; i < N; i += 256u) {\n"
        "        float r = rho_in[base + i], u = u_in[base + i], pr = p_in[base + i], l = lam_in[base + i];\n"
        "        if (!isfinite(r) || !isfinite(u) || !isfinite(pr) || !isfinite(l)) lbad |= ST_NONFINITE;\n"
        "        else if (!cmb_pos_ok(r) || !cmb_pos_ok(pr) || l < 0.0f || l > 1.0f) lbad |= ST_RANGE;\n"
        "        else if (gam > 1.0f) {\n"
        "            float E = pr / (gam - 1.0f) + 0.5f * r * u * u + r * q_heat * (1.0f - l);\n"
        "            u0_buf[lbase + i] = float4(r, r * u, E, r * l);\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u && (lbad & ST_NONFINITE) == 0u) {\n"
        "        if (gam <= 1.0f || !cmb_pos_ok(gam - 1.0f) || q_heat < 0.0f || !cmb_pos_ok(r_spec) ||\n"
        "            k_arrh < 0.0f || t_act < 0.0f || t_ign < 0.0f || !cmb_pos_ok(rho0) || !cmb_pos_ok(p0) ||\n"
        "            !isfinite((gam * p0) / rho0) || !isfinite((gam * gam - 1.0f) * q_heat)) lbad |= ST_RANGE;\n"
        "    }\n"
        "    if (lbad != 0u) cmb_set_st(st, lbad);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u && cmb_load_st(st) == 0u) {\n"
        "        float mi = 0.0f, moi = 0.0f, ei = 0.0f;\n"
        "        for (uint i = 0u; i < N; i++) { float4 U = u0_buf[lbase + i]; mi += U.x; moi += U.y; ei += U.z; }\n"
        "        init_tots[tgid * 3u + 0u] = mi; init_tots[tgid * 3u + 1u] = moi; init_tots[tgid * 3u + 2u] = ei;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_det_gen_burn(device float4 *u_buf [[buffer(0)]],\n"
        "                           const device float *cfg_in [[buffer(1)]],\n"
        "                           device CombustStat *st [[buffer(2)]],\n"
        "                           constant DetP &p [[buffer(3)]],\n"
        "                           uint2 gid [[thread_position_in_grid]],\n"
        "                           uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cmb_load_st(st) != 0u ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    uint i = gid.x, lb = gid.y;\n"
        "    uint b = p.t0 + lb;\n"
        "    if (i >= p.nx || b >= p.t1) return;\n"
        "    const device float *cf = cfg_in + (size_t)b * 16u;\n"
        "    float k_arrh = cf[3];\n"
        "    if (k_arrh <= 0.0f) return;\n"
        "    size_t idx = (size_t)lb * p.nx + i;\n"
        "    float4 U = u_buf[idx];\n"
        "    float gam = cf[0], q_heat = cf[1], r_spec = cf[2], t_act = cf[4], t_ign = cf[5];\n"
        "    float r = fmax(1.0e-12f, U.x), u = U.y / r, l = clamp(U.w / r, 0.0f, 1.0f);\n"
        "    float eth = U.z / r - 0.5f * u * u - q_heat * (1.0f - l);\n"
        "    U.w = r * det_burn_dev(l, eth, gam, q_heat, r_spec, k_arrh, t_act, t_ign, p.dt_h, (p.mask & 4u) != 0u);\n"
        "    u_buf[idx] = U;\n"
        "}\n"
        "\n"
        "kernel void k_det_gen_prim(const device float4 *u_in [[buffer(0)]],\n"
        "                           const device float *cfg_in [[buffer(1)]],\n"
        "                           device float4 *p_buf [[buffer(2)]],\n"
        "                           device CombustStat *st [[buffer(3)]],\n"
        "                           constant DetP &p [[buffer(4)]],\n"
        "                           uint2 gid [[thread_position_in_grid]],\n"
        "                           uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cmb_load_st(st) != 0u ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    uint i = gid.x, lb = gid.y;\n"
        "    uint b = p.t0 + lb;\n"
        "    if (i >= p.nx || b >= p.t1) return;\n"
        "    const device float *cf = cfg_in + (size_t)b * 16u;\n"
        "    size_t idx = (size_t)lb * p.nx + i;\n"
        "    p_buf[idx] = det_cons_to_prim(u_in[idx], cf[0], cf[1]);\n"
        "}\n"
        "\n"
        "kernel void k_det_gen_stage(const device float4 *u_in [[buffer(0)]],\n"
        "                            const device float4 *u_base [[buffer(1)]],\n"
        "                            const device float4 *p_buf [[buffer(2)]],\n"
        "                            const device float *cfg_in [[buffer(3)]],\n"
        "                            device float4 *u_out [[buffer(4)]],\n"
        "                            device CombustStat *st [[buffer(5)]],\n"
        "                            constant DetP &p [[buffer(6)]],\n"
        "                            uint2 gid [[thread_position_in_grid]],\n"
        "                            uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cmb_load_st(st) != 0u ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    uint i = gid.x, lb = gid.y;\n"
        "    uint b = p.t0 + lb, N = p.nx;\n"
        "    if (i >= N || b >= p.t1) return;\n"
        "    const device float *cf = cfg_in + (size_t)b * 16u;\n"
        "    float gam = cf[0], q_heat = cf[1];\n"
        "    const device float4 *P = p_buf + (size_t)lb * N;\n"
        "    bool fo = (p.mask & 1u) != 0u, vl = (p.mask & 2u) != 0u;\n"
        "    float4 gL = (p.bc_mode == 2u) ? P[N - 1u] : float4(P[0].x, (p.bc_mode == 0u ? -P[0].y : P[0].y), P[0].z, P[0].w);\n"
        "    float4 gR = (p.bc_mode == 2u) ? P[0] : float4(P[N - 1u].x, (p.bc_mode == 0u ? -P[N - 1u].y : P[N - 1u].y), P[N - 1u].z, P[N - 1u].w);\n"
        "    float4 pm2 = (i >= 2u) ? P[i - 2u] : ((p.bc_mode == 2u) ? P[(i == 0u) ? (N - 2u) : (N - 1u)] : gL);\n"
        "    float4 pm1 = (i < 1u) ? gL : P[i - 1u];\n"
        "    float4 p0v = P[i];\n"
        "    float4 pp1 = (i + 1u >= N) ? gR : P[i + 1u];\n"
        "    float4 pp2 = (i + 2u < N) ? P[i + 2u] : ((p.bc_mode == 2u) ? P[(i + 2u) - N] : gR);\n"
        "    bool per = (p.bc_mode == 2u);\n"
        "    float4 sL1 = ((i == 0u && !per) || fo) ? float4(0.0f) : det_slope4(pm1 - pm2, p0v - pm1, vl);\n"
        "    float4 sC  = fo ? float4(0.0f) : det_slope4(p0v - pm1, pp1 - p0v, vl);\n"
        "    float4 sR1 = ((i + 1u == N && !per) || fo) ? float4(0.0f) : det_slope4(pp1 - p0v, pp2 - pp1, vl);\n"
        "    float4 fL = det_hllc4((i == 0u && !per) ? gL : (pm1 + 0.5f * sL1), p0v - 0.5f * sC, gam, q_heat);\n"
        "    float4 fR = det_hllc4(p0v + 0.5f * sC, (i + 1u == N && !per) ? gR : (pp1 - 0.5f * sR1), gam, q_heat);\n"
        "    size_t idx = (size_t)lb * N + i;\n"
        "    float4 df = p.dtdx * (fR - fL);\n"
        "    u_out[idx] = (p.stage_mode == 0u) ? (u_in[idx] - df) : (0.5f * (u_base[idx] + (u_in[idx] - df)));\n"
        "}\n"
        "\n"
        "kernel void k_det_gen_fin(const device float4 *u_buf [[buffer(0)]],\n"
        "                          const device float *cfg_in [[buffer(1)]],\n"
        "                          const device float *init_tots [[buffer(2)]],\n"
        "                          device float *rho_out [[buffer(3)]],\n"
        "                          device float *u_out [[buffer(4)]],\n"
        "                          device float *p_out [[buffer(5)]],\n"
        "                          device float *lam_out [[buffer(6)]],\n"
        "                          device float *cj_out [[buffer(7)]],\n"
        "                          device float *met_part [[buffer(8)]],\n"
        "                          device CombustStat *st [[buffer(9)]],\n"
        "                          constant DetP &p [[buffer(10)]],\n"
        "                          uint tgid [[threadgroup_position_in_grid]],\n"
        "                          uint tid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip[1];\n"
        "    if (tid == 0u) tg_skip[0] = cmb_load_st(st) != 0u ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip[0] != 0u) return;\n"
        "    uint b = p.t0 + tgid, N = p.nx;\n"
        "    if (b >= p.t1) return;\n"
        "    const device float *cf = cfg_in + (size_t)b * 16u;\n"
        "    float gam = cf[0], q_heat = cf[1], r_spec = cf[2], k_arrh = cf[3];\n"
        "    float t_act = cf[4], rho0 = cf[6], p0 = cf[7];\n"
        "    size_t base = (size_t)b * N, lbase = (size_t)tgid * N;\n"
        "    for (uint i = tid; i < N; i += 256u) {\n"
        "        float4 U = u_buf[lbase + i];\n"
        "        if (!isfinite(U.x) || !isfinite(U.y) || !isfinite(U.z) || !isfinite(U.w) || U.x <= 0.0f) {\n"
        "            cmb_set_st(st, ST_NONFINITE);\n"
        "        } else {\n"
        "            float r = U.x, u = U.y / r, l = clamp(U.w / r, 0.0f, 1.0f);\n"
        "            float pr = (gam - 1.0f) * r * (U.z / r - 0.5f * u * u - q_heat * (1.0f - l));\n"
        "            if (!isfinite(pr)) cmb_set_st(st, ST_NONFINITE);\n"
        "            else {\n"
        "                if (pr < 1.0e-10f) pr = 1.0e-10f;\n"
        "                rho_out[base + i] = r; u_out[base + i] = u; p_out[base + i] = pr; lam_out[base + i] = l;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u && cmb_load_st(st) == 0u && ((p.mask & 24u) != 0u)) {\n"
        "        float mf = 0.0f, mof = 0.0f, ef = 0.0f, p_max = 0.0f, sc = 0.0f, ss = 0.0f;\n"
        "        for (uint i = 0u; i < N; i++) {\n"
        "            float4 U = u_buf[lbase + i];\n"
        "            mf += U.x; mof += U.y; ef += U.z;\n"
        "            float pv = p_out[base + i];\n"
        "            if (pv > p_max) p_max = pv;\n"
        "            if ((p.mask & 16u) != 0u) cmb_ssq_add(sc, ss, pv);\n"
        "        }\n"
        "        float cj[16];\n"
        "        det_cj_znd_dev(gam, q_heat, r_spec, k_arrh, t_act, rho0, p0, (p.mask & 4u) != 0u, cj);\n"
        "        cj[13] = fabs(mf - init_tots[tgid * 3u + 0u]) / (fabs(init_tots[tgid * 3u + 0u]) + 1.0e-12f);\n"
        "        cj[14] = fabs(mof - init_tots[tgid * 3u + 1u]) / (fabs(init_tots[tgid * 3u + 1u]) + fabs(init_tots[tgid * 3u + 0u]) * cj[0] + 1.0e-12f);\n"
        "        cj[15] = fabs(ef - init_tots[tgid * 3u + 2u]) / (fabs(init_tots[tgid * 3u + 2u]) + 1.0e-12f);\n"
        "        if ((p.mask & 8u) != 0u) {\n"
        "            device float *co = cj_out + (size_t)b * 16u;\n"
        "            for (uint j = 0u; j < 16u; j++) { if (!isfinite(cj[j])) cmb_set_st(st, ST_NONFINITE); co[j] = cj[j]; }\n"
        "        }\n"
        "        if ((p.mask & 16u) != 0u) {\n"
        "            if (!isfinite(p_max) || !isfinite(cj[0])) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "            device float *mp = met_part + (size_t)tgid * 5u;\n"
        "            mp[0] = p_max; mp[1] = cj[0]; mp[2] = sc; mp[3] = ss; mp[4] = p_max;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Pillar 6: Evaporating Fuel Spray Droplets & MOMIC Soot Moments ----\n"
        "static inline void soot_half_dev(thread float &m0, thread float &m1, thread float &m2,\n"
        "                                 float dt_h, float ssrc, float k_nuc, float m_nuc,\n"
        "                                 float k_sg, float k_ox) {\n"
        "    float rn = k_nuc * ssrc;\n"
        "    if (rn > 0.0f) {\n"
        "        float dm0 = rn * dt_h;\n"
        "        m0 += dm0; m1 += m_nuc * dm0; m2 += (m_nuc * m_nuc) * dm0;\n"
        "    }\n"
        "    float ks = (k_sg - k_ox) * ssrc;\n"
        "    if (ks != 0.0f && m0 > 1.0e-30f && m1 > 1.0e-38f && m2 > 1.0e-38f) {\n"
        "        float l0 = log(m0), l1 = log(m1), l2 = log(m2);\n"
        "        float m23 = exp((2.0f / 9.0f) * l0 + (8.0f / 9.0f) * l1 - (1.0f / 9.0f) * l2);\n"
        "        float m53 = exp((-1.0f / 9.0f) * l0 + (5.0f / 9.0f) * l1 + (5.0f / 9.0f) * l2);\n"
        "        float n1 = m1 + ks * m23 * dt_h;\n"
        "        float n2 = m2 + 2.0f * ks * m53 * dt_h;\n"
        "        if (n1 < 0.0f) n1 = 0.0f;\n"
        "        if (n2 < 0.0f) n2 = 0.0f;\n"
        "        m1 = n1;\n"
        "        m2 = n2;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_spray_eval(const device float *drop_in [[buffer(0)]],\n"
        "                         const device float *gas_in [[buffer(1)]],\n"
        "                         const device float *soot_in [[buffer(2)]],\n"
        "                         device float *drop_out [[buffer(3)]],\n"
        "                         device float *soot_out [[buffer(4)]],\n"
        "                         device float *met_part [[buffer(5)]],\n"
        "                         device CombustStat *st [[buffer(6)]],\n"
        "                         constant SprayP &p [[buffer(7)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    uint count = p.d1 - p.d0;\n"
        "    if (gid >= count) return;\n"
        "    uint d = p.d0 + gid;\n"
        "    const device float *di = drop_in + (size_t)d * 8u;\n"
        "    const device float *gi = gas_in  + (size_t)d * 8u;\n"
        "    bool has_soot = (p.mask & 8u) != 0u;\n"
        "    bool has_soot_out = (p.mask & 16u) != 0u;\n"
        "    const device float *si = has_soot ? (soot_in + (size_t)d * 4u) : nullptr;\n"
        "    uint bad = 0u;\n"
        "    float x = di[0], y = di[1], vx = di[2], vy = di[3];\n"
        "    float D = di[4], Td = di[5], mvap = di[6], qgas = di[7];\n"
        "    float vgx = gi[0], vgy = gi[1], Tg = gi[2], Pg = gi[3];\n"
        "    float rhog = gi[4], mug = gi[5], yv_inf = gi[6], ssrc = gi[7];\n"
        "    if (!isfinite(x) || !isfinite(y) || !isfinite(vx) || !isfinite(vy) ||\n"
        "        !isfinite(D) || !isfinite(Td) || !isfinite(mvap) || !isfinite(qgas) ||\n"
        "        !isfinite(vgx) || !isfinite(vgy) || !isfinite(Tg) || !isfinite(Pg) ||\n"
        "        !isfinite(rhog) || !isfinite(mug) || !isfinite(yv_inf) || !isfinite(ssrc)) bad |= ST_NONFINITE;\n"
        "    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f;\n"
        "    if (has_soot) {\n"
        "        m0 = si[0]; m1 = si[1]; m2 = si[2];\n"
        "        if (!isfinite(m0) || !isfinite(m1) || !isfinite(m2) || !isfinite(si[3])) bad |= ST_NONFINITE;\n"
        "    }\n"
        "    if ((bad & ST_NONFINITE) != 0u) { cmb_set_st(st, ST_NONFINITE); return; }\n"
        "    if (D < 0.0f || !cmb_pos_ok(Td) || mvap < 0.0f || !cmb_pos_ok(Tg) ||\n"
        "        !cmb_pos_ok(Pg) || !cmb_pos_ok(rhog) || !cmb_pos_ok(mug) ||\n"
        "        yv_inf < 0.0f || yv_inf >= 1.0f || ssrc < 0.0f ||\n"
        "        (has_soot && (m0 < 0.0f || m1 < 0.0f || m2 < 0.0f))) {\n"
        "        cmb_set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    bool stokes = (p.mask & 1u) != 0u;\n"
        "    bool iso_t  = (p.mask & 2u) != 0u;\n"
        "    bool no_evap = (p.mask & 4u) != 0u;\n"
        "    float dt = p.dt, dt_h = 0.5f * dt;\n"
        "    float inv_tb = 1.0f / p.t_boil;\n"
        "    float kevap_fac = (4.0f * mug) / (p.rho_l * p.schmidt);\n"
        "    float D2 = D * D;\n"
        "    for (uint step = 0u; step < p.n_steps; step++) {\n"
        "        if (D > 1.0e-9f) {\n"
        "            float rvx = vx - vgx, rvy = vy - vgy;\n"
        "            float vrel = sqrt(rvx * rvx + rvy * rvy);\n"
        "            float Re = (rhog * vrel * D) / mug;\n"
        "            float fD = 1.0f;\n"
        "            if (!stokes) {\n"
        "                if (Re <= 1000.0f) fD = 1.0f + 0.15f * (Re > 0.0f ? pow(Re, 0.687f) : 0.0f);\n"
        "                else fD = (0.44f * Re) / 24.0f;\n"
        "            }\n"
        "            float tau_p = (p.rho_l * D2) / (18.0f * mug);\n"
        "            float dec = (tau_p > 1.0e-20f) ? exp(-(fD * dt) / tau_p) : 0.0f;\n"
        "            float vxn = vgx + rvx * dec, vyn = vgy + rvy * dec;\n"
        "            x += 0.5f * (vx + vxn) * dt; y += 0.5f * (vy + vyn) * dt;\n"
        "            vx = vxn; vy = vyn;\n"
        "            if (!no_evap) {\n"
        "                float sqRe = sqrt(Re);\n"
        "                float Sh = 2.0f + 0.6f * sqRe * p.sc_cbrt;\n"
        "                float Nu = 2.0f + 0.6f * sqRe * p.pr_cbrt;\n"
        "                float cca = p.cc_coeff * (inv_tb - 1.0f / Td);\n"
        "                if (cca > 40.0f) cca = 40.0f; if (cca < -60.0f) cca = -60.0f;\n"
        "                float psat = p.p_ref * exp(cca);\n"
        "                float xvs = psat / Pg;\n"
        "                if (xvs > 0.999999f) xvs = 0.999999f;\n"
        "                float yvs = (xvs * p.w_vap) / (xvs * p.w_vap + (1.0f - xvs) * p.w_gas);\n"
        "                float bm = (yvs > yv_inf) ? ((yvs - yv_inf) / (1.0f - yvs)) : 0.0f;\n"
        "                float ln1bm = log(1.0f + bm);\n"
        "                float kevap = kevap_fac * Sh * ln1bm;\n"
        "                float D_old = D;\n"
        "                float D2_n = D2 - kevap * dt;\n"
        "                if (D2_n < 0.0f) D2_n = 0.0f;\n"
        "                float D_n = sqrt(D2_n);\n"
        "                float m_old = p.pi_rho_6 * (D_old * D2);\n"
        "                float m_n   = p.pi_rho_6 * (D_n * D2_n);\n"
        "                float dm = m_old - m_n;\n"
        "                if (dm < 0.0f) dm = 0.0f;\n"
        "                mvap += dm;\n"
        "                if (!iso_t && m_old > 1.0e-30f) {\n"
        "                    float phi = p.phi_base * (Sh / Nu);\n"
        "                    float ln1bt = phi * ln1bm;\n"
        "                    float bt = exp(ln1bt) - 1.0f;\n"
        "                    float fT = (bt > 1.0e-5f) ? (ln1bt / bt) : (1.0f - 0.5f * bt);\n"
        "                    float hc = PI_F * p.k_gas * (0.5f * (D_old + D_n)) * Nu * fT;\n"
        "                    float mcp = m_old * p.cp_l;\n"
        "                    float al = (hc * dt) / mcp;\n"
        "                    float ldT = (dm * p.lv_heat) / mcp;\n"
        "                    float Tdn = (Td + al * Tg - ldT) / (1.0f + al);\n"
        "                    if (Tdn < 100.0f) Tdn = 100.0f; if (Tdn > p.t_boil) Tdn = p.t_boil;\n"
        "                    qgas += hc * (Tg - Tdn) * dt;\n"
        "                    Td = Tdn;\n"
        "                }\n"
        "                D2 = D2_n; D = D_n;\n"
        "            }\n"
        "        } else {\n"
        "            x += vx * dt; y += vy * dt;\n"
        "        }\n"
        "        if (has_soot) {\n"
        "            soot_half_dev(m0, m1, m2, dt_h, ssrc, p.k_nuc, p.m_nuc, p.k_sg, p.k_ox);\n"
        "            if (p.beta_coag > 0.0f) {\n"
        "                float bdt = p.beta_coag * dt;\n"
        "                m0 = m0 / (1.0f + 0.5f * bdt * m0);\n"
        "                m2 = m2 + bdt * (m1 * m1);\n"
        "            }\n"
        "            soot_half_dev(m0, m1, m2, dt_h, ssrc, p.k_nuc, p.m_nuc, p.k_sg, p.k_ox);\n"
        "        }\n"
        "    }\n"
        "    if (!isfinite(x) || !isfinite(y) || !isfinite(vx) || !isfinite(vy) ||\n"
        "        !isfinite(D) || !isfinite(Td) || !isfinite(mvap) || !isfinite(qgas) ||\n"
        "        !isfinite(m0) || !isfinite(m1) || !isfinite(m2)) {\n"
        "        cmb_set_st(st, ST_NONFINITE); return;\n"
        "    }\n"
        "    device float *dout = drop_out + (size_t)d * 8u;\n"
        "    dout[0] = x; dout[1] = y; dout[2] = vx; dout[3] = vy;\n"
        "    dout[4] = D; dout[5] = Td; dout[6] = mvap; dout[7] = qgas;\n"
        "    if (has_soot_out) {\n"
        "        device float *sout = soot_out + (size_t)d * 4u;\n"
        "        sout[0] = m0; sout[1] = m1; sout[2] = m2; sout[3] = 0.0f;\n"
        "    }\n"
        "    if ((p.mask & 32u) != 0u) {\n"
        "        device float *mp = met_part + (size_t)gid * 5u;\n"
        "        float sc = 0.0f, ss = 0.0f; cmb_ssq_add(sc, ss, D);\n"
        "        mp[0] = mvap; mp[1] = Td; mp[2] = sc; mp[3] = ss; mp[4] = D;\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// PSO Cache (MTLMathModeSafe Runtime Compilation)
// ---------------------------------------------------------------------------

enum {
    PSO_ZERO_U32 = 0,
    PSO_WRITE_SUMMARY,
    PSO_REDUCE_BATCH_MET,
    PSO_KIN_VALIDATE_TAB,
    PSO_KIN_EVAL16,
    PSO_KIN_EVAL_GEN,
    PSO_IGN_SG16,
    PSO_IGN_SG32,
    PSO_EQ_VALIDATE_TAB,
    PSO_EQ_EVAL16,
    PSO_EQ_EVAL32,
    PSO_FLAME_PCR,
    PSO_FLAME_GEN,
    PSO_DET_TGSRAM,
    PSO_DET_GEN_INIT,
    PSO_DET_GEN_BURN,
    PSO_DET_GEN_PRIM,
    PSO_DET_GEN_STAGE,
    PSO_DET_GEN_FIN,
    PSO_SPRAY_EVAL,
    PSO_COUNT
};

static const char *const k_cmb_fn_names[PSO_COUNT] = {
    "k_zero_u32",       "k_write_summary", "k_reduce_batch_met",
    "k_kin_validate_tab", "k_kin_eval16",  "k_kin_eval_gen",
    "k_ign_sg16",       "k_ign_sg32",      "k_eq_validate_tab",
    "k_eq_eval16",      "k_eq_eval32",     "k_flame_pcr",
    "k_flame_gen",      "k_det_tgsram",    "k_det_gen_init",
    "k_det_gen_burn",   "k_det_gen_prim",  "k_det_gen_stage",
    "k_det_gen_fin",    "k_spray_eval",
};

@interface BmCmbPsoCache : NSObject {
  @public
    id<MTLDevice> dev;
    id<MTLComputePipelineState> pso[PSO_COUNT];
}
@end
@implementation BmCmbPsoCache
@end

static pthread_mutex_t g_cmb_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static NSMutableArray<BmCmbPsoCache *> *g_cmb_caches = nil;

static BmCmbPsoCache *cmb_get_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_cmb_cache_mu);
    if (g_cmb_caches == nil) g_cmb_caches = [NSMutableArray new];
    for (BmCmbPsoCache *c in g_cmb_caches) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_cmb_cache_mu);
            return c;
        }
    }
    pthread_mutex_unlock(&g_cmb_cache_mu);

    NSString *src = [NSString stringWithFormat:@"%@\n%@\n%@",
                                               combust_metal_source_part1(),
                                               combust_metal_source_part2(),
                                               combust_metal_source_part3()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err ? err.localizedDescription.UTF8String
                    : "Failed to compile combust Metal library");
        return nil;
    }

    BmCmbPsoCache *nc = [BmCmbPsoCache new];
    nc->dev = dev;
    for (int i = 0; i < PSO_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:k_cmb_fn_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            char buf[128];
            snprintf(buf, sizeof buf, "Missing Metal kernel %s",
                     k_cmb_fn_names[i]);
            set_msg(msg, msz, buf);
            return nil;
        }
        nc->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (nc->pso[i] == nil) {
            set_msg(msg, msz,
                    err ? err.localizedDescription.UTF8String
                        : "Failed to create combust PSO");
            return nil;
        }
    }

    pthread_mutex_lock(&g_cmb_cache_mu);
    for (BmCmbPsoCache *c in g_cmb_caches) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_cmb_cache_mu);
            return c;
        }
    }
    [g_cmb_caches addObject:nc];
    pthread_mutex_unlock(&g_cmb_cache_mu);
    return nc;
}

static inline int pso_fits_sg32(id<MTLComputePipelineState> ps, uint32_t tg)
{
    if (ps == nil) return 0;
    if (ps.threadExecutionWidth != 32u) return 0;
    return ps.maxTotalThreadsPerThreadgroup >= tg;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers)
// ---------------------------------------------------------------------------

@interface BmCmbScratchSlot : NSObject {
  @public
    id<MTLSharedEvent> ev;
    uint64_t ev_val;
    id<MTLBuffer> st_buf;
    id<MTLBuffer> bufs[CMB_SCRATCH_BUFS];
    size_t caps[CMB_SCRATCH_BUFS];
}
@end
@implementation BmCmbScratchSlot
@end

static inline int wait_shared_event(id<MTLSharedEvent> ev, uint64_t target)
{
    if (ev.signaledValue >= target) return 1;
    uint64_t t0 = bm_cpu_now_ns();
    uint32_t spins = 0u;
    while (ev.signaledValue < target) {
        if (++spins < 4096u) {
            __asm__ volatile("yield");
        } else {
            if (bm_cpu_now_ns() - t0 > CMB_GPU_SPIN_TIMEOUT_NS) return 0;
            struct timespec ts = {0, 10000};
            nanosleep(&ts, NULL);
        }
    }
    return 1;
}

static BmCmbScratchSlot *pool_acquire(id<MTLDevice> dev,
                                      NSMutableArray<BmCmbScratchSlot *> *pool,
                                      pthread_mutex_t *mu)
{
    pthread_mutex_lock(mu);
    for (NSUInteger i = 0; i < pool.count; i++) {
        BmCmbScratchSlot *s = pool[i];
        if (s->ev.signaledValue >= s->ev_val) {
            [pool removeObjectAtIndex:i];
            pthread_mutex_unlock(mu);
            return s;
        }
    }
    pthread_mutex_unlock(mu);

    BmCmbScratchSlot *ns = [BmCmbScratchSlot new];
    ns->ev = [dev newSharedEvent];
    if (ns->ev == nil) return nil;
    ns->ev_val = 0ull;
    ns->st_buf = [dev newBufferWithLength:sizeof(CombustStatHost)
                                  options:MTLResourceStorageModeShared];
    if (ns->st_buf == nil) return nil;
    return ns;
}

static void pool_release(BmCmbScratchSlot *slot,
                         NSMutableArray<BmCmbScratchSlot *> *pool,
                         pthread_mutex_t *mu)
{
    if (slot == nil) return;
    pthread_mutex_lock(mu);
    if (pool.count < CMB_POOL_KEEP) [pool addObject:slot];
    pthread_mutex_unlock(mu);
}

static bm_status sc_prepare(id<MTLDevice> dev, BmCmbScratchSlot *slot,
                            const size_t *needs, uint32_t count)
{
    if (count > CMB_SCRATCH_BUFS) return BM_ERR_ARG;
    size_t total = sizeof(CombustStatHost);
    for (uint32_t i = 0u; i < count; i++) {
        if (needs[i] > (size_t)UINT32_MAX) return BM_ERR_MEMORY;
        if (needs[i] > CMB_SCRATCH_MAX_TOTAL - total) return BM_ERR_MEMORY;
        total += needs[i];
    }
    for (uint32_t i = 0u; i < count; i++) {
        size_t req = needs[i];
        if (req == 0u) continue;
        if (slot->bufs[i] == nil || slot->caps[i] < req) {
            size_t alloc_sz = (req + 255u) & ~(size_t)255u;
            if (alloc_sz > (size_t)UINT32_MAX) alloc_sz = req;
            id<MTLBuffer> nb =
                [dev newBufferWithLength:alloc_sz
                                 options:MTLResourceStorageModePrivate];
            if (nb == nil) return BM_ERR_MEMORY;
            slot->bufs[i] = nb;
            slot->caps[i] = alloc_sz;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Shape-Keyed Adaptive HETERO Calibration (32-slot EMA + solo-vs-split)
// ---------------------------------------------------------------------------

#define CMB_HETERO_SLOTS 32u

typedef struct cmb_hetero_entry {
    uint64_t key;
    uint32_t used;
    uint32_t calls;
    uint32_t tick;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double split_ns;
    double gpu_solo_ns;
    double cpu_solo_ns;
    int alone_mode; // 0 = split, 1 = gpu_alone, 2 = cpu_alone
} cmb_hetero_entry;

struct bm_gpu_combust {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    BmCmbPsoCache *cache;
    bm_combust_mode mode;
    pthread_mutex_t pool_lock;
    pthread_mutex_t cal_lock;
    NSMutableArray<BmCmbScratchSlot *> *pool;
    float split_override; // guarded by cal_lock
    cmb_hetero_entry htab[CMB_HETERO_SLOTS];
    uint32_t hnext;
};

static pthread_mutex_t g_combust_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static BmCmbPsoCache *lazy_cache_build(bm_gpu_combust *c, char *msg, size_t msg_sz)
{
    if (c == nil) return nil;
    void *raw = __atomic_load_n((void **)(void *)&c->cache, __ATOMIC_ACQUIRE);
    BmCmbPsoCache *have = (__bridge BmCmbPsoCache *)raw;
    if (have != nil) return have;
    pthread_mutex_lock(&g_combust_build_lock);
    if (c->cache == nil) {
        BmCmbPsoCache *built = cmb_get_cache(c->dev, msg, msg_sz);
        if (built != nil) {
            __atomic_store_n((void **)(void *)&c->cache, (__bridge void *)built,
                             __ATOMIC_RELEASE);
        }
    }
    BmCmbPsoCache *out = (__bridge BmCmbPsoCache *)__atomic_load_n((void **)(void *)&c->cache,
                                                   __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_combust_build_lock);
    return out;
}

static BmCmbPsoCache *lazy_cache_get(const bm_gpu_combust *ctx_in)
{
    return lazy_cache_build((bm_gpu_combust *)ctx_in, nil, 0u);
}

static inline uint64_t cmb_hetero_key(uint32_t pillar, uint32_t a, uint32_t b,
                                      uint32_t c)
{
    uint64_t k = ((uint64_t)pillar << 56) ^ ((uint64_t)a << 32) ^
                 ((uint64_t)b << 12) ^ (uint64_t)c;
    return k == 0ull ? 1ull : k;
}

static cmb_hetero_entry *hetero_find_locked(bm_gpu_combust *ctx, uint64_t key)
{
    for (uint32_t i = 0u; i < CMB_HETERO_SLOTS; i++) {
        if (ctx->htab[i].used && ctx->htab[i].key == key) return &ctx->htab[i];
    }
    for (uint32_t i = 0u; i < CMB_HETERO_SLOTS; i++) {
        if (!ctx->htab[i].used) {
            memset(&ctx->htab[i], 0, sizeof ctx->htab[i]);
            ctx->htab[i].used = 1u;
            ctx->htab[i].key = key;
            ctx->htab[i].gpu_frac = 0.78;
            return &ctx->htab[i];
        }
    }
    uint32_t slot = ctx->hnext++ % CMB_HETERO_SLOTS;
    memset(&ctx->htab[slot], 0, sizeof ctx->htab[slot]);
    ctx->htab[slot].used = 1u;
    ctx->htab[slot].key = key;
    ctx->htab[slot].gpu_frac = 0.78;
    return &ctx->htab[slot];
}

static double hetero_choose_frac(bm_gpu_combust *ctx, uint64_t key,
                                 int *probe_kind_out)
{
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f && ov < 1.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        *probe_kind_out = 0;
        return (double)ov;
    }
    cmb_hetero_entry *e = hetero_find_locked(ctx, key);
    uint32_t call = e->calls++;
    double frac = e->gpu_frac;
    int probe = 0;
    if (call == 0u) {
        // Call 0 warms both the Metal pipeline and CPU pool simultaneously.
        frac = 0.75;
        probe = 0;
    } else if (call == 1u) {
        // Call 1 keeps >= 65% on GPU to drive Apple Silicon GPU DVFS upward
        // while measuring warm CPU throughput on the tail.
        frac = e->gpu_frac;
        if (frac < 0.65) frac = 0.65;
        if (frac > 0.92) frac = 0.92;
        probe = 0;
    } else if (call == 2u) {
        // Call 2 unconditionally probes warm GPU-alone immediately after
        // Call 1 to measure uncontended gpu_rate and gpu_solo_ns.
        frac = 1.0;
        probe = 1;
    } else if (call == 3u) {
        // Call 3 measures the warm calibrated HETERO split using Call 2's
        // warm gpu_rate and Call 1's warm cpu_rate.
        frac = e->gpu_frac;
        probe = 0;
    } else if (call == 4u && e->gpu_rate > 0.0 &&
               e->cpu_rate >= 3.0 * e->gpu_rate && e->gpu_frac <= 0.25) {
        // Rate-gated CPU solo probe only when CPU strongly dominates warm GPU.
        frac = 0.0;
        probe = 2;
    } else {
        uint32_t tk = ++e->tick;
        if (tk % CMB_HETERO_WINDOW == 0u) {
            // 64-call periodic recalibration (preserving recal even on solo fallback)
            frac = e->gpu_frac;
            if (frac < CMB_HETERO_MIN_FRAC) frac = CMB_HETERO_MIN_FRAC;
            if (frac > CMB_HETERO_MAX_FRAC) frac = CMB_HETERO_MAX_FRAC;
            probe = 0;
        } else if (tk % CMB_HETERO_WINDOW == CMB_HETERO_ALONE_TICK &&
                   (e->gpu_frac >= 0.85 || e->alone_mode == 1)) {
            frac = 1.0;
            probe = 1;
        } else if (e->alone_mode == 1) {
            frac = 1.0;
        } else if (e->alone_mode == 2) {
            frac = 0.0;
        } else {
            frac = e->gpu_frac;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    *probe_kind_out = probe;
    return frac;
}

static void hetero_record(bm_gpu_combust *ctx, uint64_t key, int probe_kind,
                          uint32_t g_items, uint64_t g_ns, uint32_t c_items,
                          uint64_t c_ns, int gpu_already_done)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f && ctx->split_override < 1.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    cmb_hetero_entry *e = hetero_find_locked(ctx, key);
    int snapped = 0;
    if (g_items > 0u && g_ns > 0ull) {
        double r = (double)g_items / (double)g_ns;
        if (gpu_already_done && c_items > 0u) {
            if (e->gpu_rate <= 0.0 || r * 1.50 > e->gpu_rate) {
                if (e->gpu_rate > 0.0 && r * 1.50 > e->gpu_rate * CMB_HETERO_SNAP_RATIO) {
                    snapped = 1;
                }
                e->gpu_rate = r * 1.50;
            }
        } else if (e->gpu_rate <= 0.0 || probe_kind == 1 || e->calls <= 2u ||
                   r > e->gpu_rate * CMB_HETERO_SNAP_RATIO ||
                   e->gpu_rate > r * CMB_HETERO_SNAP_RATIO) {
            if (e->gpu_rate > 0.0 && r > e->gpu_rate * CMB_HETERO_SNAP_RATIO) {
                snapped = 1;
            }
            e->gpu_rate = r;
        } else {
            e->gpu_rate = CMB_HETERO_RATE_ALPHA * r +
                          (1.0 - CMB_HETERO_RATE_ALPHA) * e->gpu_rate;
        }
    }
    if (c_items > 0u && c_ns > 0ull) {
        double r = (double)c_items / (double)c_ns;
        if (e->cpu_rate <= 0.0 || e->calls <= 4u ||
            r > e->cpu_rate * CMB_HETERO_SNAP_RATIO ||
            e->cpu_rate > r * CMB_HETERO_SNAP_RATIO) {
            e->cpu_rate = r;
        } else {
            e->cpu_rate = CMB_HETERO_RATE_ALPHA * r +
                          (1.0 - CMB_HETERO_RATE_ALPHA) * e->cpu_rate;
        }
    }
    if (g_items > 0u && c_items > 0u) {
        double w = (double)(g_ns > c_ns ? g_ns : c_ns);
        if (e->split_ns <= 0.0 || e->calls <= 4u || snapped ||
            w > e->split_ns * CMB_HETERO_SNAP_RATIO ||
            e->split_ns > w * CMB_HETERO_SNAP_RATIO) {
            e->split_ns = w;
        } else {
            e->split_ns = CMB_HETERO_RATE_ALPHA * w +
                          (1.0 - CMB_HETERO_RATE_ALPHA) * e->split_ns;
        }
        if (snapped) {
            // GPU DVFS ramped up during split execution; invalidate any stale
            // cold GPU-solo timing so steady-state split or fresh GPU-solo wins.
            e->gpu_solo_ns = 0.0;
        }
    } else if (g_items > 0u && c_items == 0u && g_ns > 0ull) {
        double w = (double)g_ns;
        e->gpu_solo_ns = (e->gpu_solo_ns <= 0.0 || probe_kind == 1)
                             ? w
                             : (CMB_HETERO_RATE_ALPHA * w +
                                (1.0 - CMB_HETERO_RATE_ALPHA) * e->gpu_solo_ns);
    } else if (c_items > 0u && g_items == 0u && c_ns > 0ull) {
        double w = (double)c_ns;
        e->cpu_solo_ns = (e->cpu_solo_ns <= 0.0 || probe_kind == 2)
                             ? w
                             : (CMB_HETERO_RATE_ALPHA * w +
                                (1.0 - CMB_HETERO_RATE_ALPHA) * e->cpu_solo_ns);
    }
    if (e->gpu_rate > 0.0 && e->cpu_rate > 0.0) {
        double opt = e->gpu_rate / (e->gpu_rate + e->cpu_rate);
        if (opt < CMB_HETERO_MIN_FRAC) opt = CMB_HETERO_MIN_FRAC;
        if (opt > CMB_HETERO_MAX_FRAC) opt = CMB_HETERO_MAX_FRAC;
        if (e->calls <= 4u || snapped ||
            fabs(opt - e->gpu_frac) > CMB_HETERO_HYSTERESIS) {
            e->gpu_frac = opt;
        }
        if (e->calls >= 4u) {
            int dec = 0;
            // Only lock GPU-alone when GPU strongly dominates CPU (>= 85% share)
            // and measured GPU solo beats split; never starve a balanced split!
            int gpu_wins = (e->gpu_frac >= 0.85 && e->gpu_solo_ns > 0.0 &&
                            e->split_ns > 0.0 &&
                            e->gpu_solo_ns <= e->split_ns * 0.96);
            // Only lock CPU-alone when CPU strongly dominates warm GPU (<= 25%
            // GPU share) and beats both split and GPU solo; avoids DVFS traps.
            int cpu_wins = (e->gpu_frac <= 0.25 && e->cpu_solo_ns > 0.0 &&
                            e->split_ns > 0.0 &&
                            e->cpu_solo_ns <= e->split_ns * 0.95 &&
                            (e->gpu_solo_ns <= 0.0 ||
                             e->cpu_solo_ns <= e->gpu_solo_ns * 0.95));
            if (gpu_wins) {
                dec = 1;
            } else if (cpu_wins) {
                dec = 2;
            } else {
                uint32_t tot = g_items + c_items;
                double t_gpu = (double)tot / e->gpu_rate;
                double t_cpu = (double)tot / e->cpu_rate;
                double t_spl = (double)tot / (e->gpu_rate + e->cpu_rate);
                if (t_gpu <= t_spl * 1.015 && e->gpu_frac > 0.93) dec = 1;
                else if (t_cpu <= t_spl * 1.015 && e->gpu_frac < 0.12) dec = 2;
            }
            e->alone_mode = dec;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

// ---------------------------------------------------------------------------
// Context Lifecycle
// ---------------------------------------------------------------------------

bm_status bm_gpu_combust_create(void *device, void *queue, bm_combust_mode mode,
                                bm_gpu_combust **out, char *message,
                                size_t message_size)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "Invalid bm_combust_mode");
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLDevice> dev =
            device ? (__bridge id<MTLDevice>)device : MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "No Metal device available");
            return BM_ERR_METAL;
        }
        id<MTLCommandQueue> q = queue ? (__bridge id<MTLCommandQueue>)queue
                                      : [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "Failed to create Metal command queue");
            return BM_ERR_METAL;
        }
        if (q.device != dev) {
            set_msg(message, message_size, "Metal queue device mismatch");
            return BM_ERR_ARG;
        }

        bm_gpu_combust *ctx = (bm_gpu_combust *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "Out of memory");
            return BM_ERR_MEMORY;
        }
        ctx->dev = dev;
        ctx->queue = q;
        ctx->mode = mode;
        pthread_mutex_init(&ctx->pool_lock, NULL);
        pthread_mutex_init(&ctx->cal_lock, NULL);
        ctx->pool = [NSMutableArray new];
        ctx->split_override = 0.0f;
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_COMBUST_CPU && mode != BM_COMBUST_AUTO &&
        lazy_cache_build(ctx, message, message_size) == nil) {
        bm_gpu_combust_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        set_msg(message, message_size, "ok");
        return BM_OK;
    }
}

void bm_gpu_combust_free(bm_gpu_combust *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_lock(&ctx->pool_lock);
        for (BmCmbScratchSlot *s in ctx->pool) {
            wait_shared_event(s->ev, s->ev_val);
        }
        [ctx->pool removeAllObjects];
        ctx->pool = nil;
        pthread_mutex_unlock(&ctx->pool_lock);
        pthread_mutex_destroy(&ctx->pool_lock);
        pthread_mutex_destroy(&ctx->cal_lock);
        // The cache is owned by the device-keyed table, not by this
        // context, so clearing the field must not release it.
        __atomic_store_n((void **)(void *)&ctx->cache, NULL, __ATOMIC_RELEASE);
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_combust_set_split(bm_gpu_combust *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

static void enc_zero_buf(id<MTLComputeCommandEncoder> enc, BmCmbPsoCache *cache,
                         id<MTLBuffer> buf, size_t off, uint32_t n_u32)
{
    [enc setComputePipelineState:cache->pso[PSO_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&n_u32 length:sizeof n_u32 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_u32, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void enc_write_summary_if_any(id<MTLComputeCommandEncoder> enc,
                                     BmCmbPsoCache *cache,
                                     id<MTLBuffer> st_buf,
                                     bm_combust_buf summary, uint32_t items,
                                     uint32_t rms_denom)
{
    if (summary.buf == NULL) return;
    uint32_t meta[2] = {items, rms_denom};
    [enc setComputePipelineState:cache->pso[PSO_WRITE_SUMMARY]];
    [enc setBuffer:st_buf offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)summary.buf
            offset:summary.off
           atIndex:1];
    [enc setBytes:meta length:sizeof meta atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

// ===========================================================================
// PILLAR 1: Detailed Chemical Kinetics (GPU / CPU / HETERO / AUTO)
// ===========================================================================

static bm_status validate_kinetics_bufs(
    id<MTLDevice> dev, bm_combust_buf t_in, bm_combust_buf p_in,
    bm_combust_buf y_in, bm_combust_buf nasa7_in, bm_combust_buf rxn_cfg_in,
    bm_combust_buf nu_fwd_in, bm_combust_buf nu_rev_in,
    bm_combust_buf tb_eff_in, bm_combust_buf omega_out,
    bm_combust_buf thermo_out, bm_combust_buf sp_thermo_out,
    bm_combust_buf jac_out, bm_combust_buf summary,
    const bm_combust_kinetics_params *params, int *any_priv_out)
{
    bm_status st = bm_combust_kinetics_params_check(params);
    if (st != BM_OK) return st;
    const size_t nc = params->n_cells, ns = params->n_species, nr = params->n_rxns;
    id<MTLBuffer> b_t = (__bridge id<MTLBuffer>)t_in.buf;
    id<MTLBuffer> b_p = (__bridge id<MTLBuffer>)p_in.buf;
    id<MTLBuffer> b_y = (__bridge id<MTLBuffer>)y_in.buf;
    id<MTLBuffer> b_n7 = (__bridge id<MTLBuffer>)nasa7_in.buf;
    id<MTLBuffer> b_rc = (__bridge id<MTLBuffer>)rxn_cfg_in.buf;
    id<MTLBuffer> b_nf = (__bridge id<MTLBuffer>)nu_fwd_in.buf;
    id<MTLBuffer> b_nr = (__bridge id<MTLBuffer>)nu_rev_in.buf;
    id<MTLBuffer> b_tb = (__bridge id<MTLBuffer>)tb_eff_in.buf;
    id<MTLBuffer> b_om = (__bridge id<MTLBuffer>)omega_out.buf;
    id<MTLBuffer> b_th = (__bridge id<MTLBuffer>)thermo_out.buf;
    id<MTLBuffer> b_sp = (__bridge id<MTLBuffer>)sp_thermo_out.buf;
    id<MTLBuffer> b_jc = (__bridge id<MTLBuffer>)jac_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_t, t_in.off, nc * 4u) ||
        !check_range(dev, b_p, p_in.off, nc * 4u) ||
        !check_range(dev, b_y, y_in.off, nc * ns * 4u) ||
        !check_range(dev, b_n7, nasa7_in.off, ns * BM_COMBUST_NASA7_STRIDE * 4u) ||
        !check_range(dev, b_rc, rxn_cfg_in.off, nr * BM_COMBUST_RXN_STRIDE * 4u) ||
        !check_range(dev, b_nf, nu_fwd_in.off, nr * ns * 4u) ||
        !check_range(dev, b_nr, nu_rev_in.off, nr * ns * 4u) ||
        !check_range(dev, b_om, omega_out.off, nc * ns * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_tb != nil && !check_range(dev, b_tb, tb_eff_in.off, nr * ns * 4u)) return BM_ERR_ARG;
    if (b_th != nil && !check_range(dev, b_th, thermo_out.off, nc * 4u * 4u)) return BM_ERR_ARG;
    if (b_sp != nil && !check_range(dev, b_sp, sp_thermo_out.off, nc * ns * 4u * 4u)) return BM_ERR_ARG;
    if (b_jc != nil && !check_range(dev, b_jc, jac_out.off, nc * ns * ns * 4u)) return BM_ERR_ARG;
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, CMB_SUM_BYTES)) return BM_ERR_ARG;

    cmb_mtl_range ins[8] = {
        {b_t, t_in.off, nc * 4u},
        {b_p, p_in.off, nc * 4u},
        {b_y, y_in.off, nc * ns * 4u},
        {b_n7, nasa7_in.off, ns * BM_COMBUST_NASA7_STRIDE * 4u},
        {b_rc, rxn_cfg_in.off, nr * BM_COMBUST_RXN_STRIDE * 4u},
        {b_nf, nu_fwd_in.off, nr * ns * 4u},
        {b_nr, nu_rev_in.off, nr * ns * 4u},
        {b_tb, tb_eff_in.off, b_tb ? nr * ns * 4u : 0u},
    };
    cmb_mtl_range outs[5] = {
        {b_om, omega_out.off, nc * ns * 4u},
        {b_th, thermo_out.off, b_th ? nc * 4u * 4u : 0u},
        {b_sp, sp_thermo_out.off, b_sp ? nc * ns * 4u * 4u : 0u},
        {b_jc, jac_out.off, b_jc ? nc * ns * ns * 4u : 0u},
        {b_sm, summary.off, b_sm ? CMB_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 8u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf(b_t) || is_private_buf(b_p) || is_private_buf(b_y) ||
            is_private_buf(b_n7) || is_private_buf(b_rc) || is_private_buf(b_nf) ||
            is_private_buf(b_nr) || is_private_buf(b_tb) || is_private_buf(b_om) ||
            is_private_buf(b_th) || is_private_buf(b_sp) || is_private_buf(b_jc) ||
            is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status kinetics_encode_core(
    bm_gpu_combust *ctx, id<MTLCommandBuffer> cb, BmCmbScratchSlot *slot,
    bm_combust_buf t_in, bm_combust_buf p_in, bm_combust_buf y_in,
    bm_combust_buf nasa7_in, bm_combust_buf rxn_cfg_in,
    bm_combust_buf nu_fwd_in, bm_combust_buf nu_rev_in,
    bm_combust_buf tb_eff_in, bm_combust_buf omega_out,
    bm_combust_buf thermo_out, bm_combust_buf sp_thermo_out,
    bm_combust_buf jac_out, bm_combust_buf summary,
    const bm_combust_kinetics_params *params, uint32_t c0, uint32_t c1,
    int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmCmbPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_KIN_VALIDATE_TAB], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_KIN_EVAL16], 128u) ||
        !pso_fits_sg32(cache->pso[PSO_KIN_EVAL_GEN], 128u) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t cnt = c1 - c0, ns = params->n_species, nr = params->n_rxns;
    size_t needs[2] = {
        need_met ? (size_t)cnt * 5u * 4u : 64u,
        (size_t)nr * sizeof(RxnCompactDev),
    };
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 2u);
    if (sc_st != BM_OK) return sc_st;

    KinP kp;
    memset(&kp, 0, sizeof kp);
    kp.c0 = c0; kp.c1 = c1; kp.ns = ns; kp.nr = nr;
    kp.mask = (tb_eff_in.buf ? 1u : 0u) | (thermo_out.buf ? 2u : 0u) |
              (sp_thermo_out.buf ? 4u : 0u) | (jac_out.buf ? 8u : 0u) |
              (need_met ? 16u : 0u);
    kp.p_ref = params->p_ref == 0.0f ? 101325.0f : params->p_ref;
    kp.ln_p_ref = logf(kp.p_ref);

    id<MTLBuffer> b_t = (__bridge id<MTLBuffer>)t_in.buf;
    id<MTLBuffer> b_p = (__bridge id<MTLBuffer>)p_in.buf;
    id<MTLBuffer> b_y = (__bridge id<MTLBuffer>)y_in.buf;
    id<MTLBuffer> b_n7 = (__bridge id<MTLBuffer>)nasa7_in.buf;
    id<MTLBuffer> b_rc = (__bridge id<MTLBuffer>)rxn_cfg_in.buf;
    id<MTLBuffer> b_nf = (__bridge id<MTLBuffer>)nu_fwd_in.buf;
    id<MTLBuffer> b_nr = (__bridge id<MTLBuffer>)nu_rev_in.buf;
    id<MTLBuffer> b_tb = tb_eff_in.buf ? (__bridge id<MTLBuffer>)tb_eff_in.buf : b_nf;
    size_t tb_o = tb_eff_in.buf ? tb_eff_in.off : nu_fwd_in.off;
    id<MTLBuffer> b_om = (__bridge id<MTLBuffer>)omega_out.buf;
    id<MTLBuffer> b_th = thermo_out.buf ? (__bridge id<MTLBuffer>)thermo_out.buf : b_om;
    size_t th_o = thermo_out.buf ? thermo_out.off : omega_out.off;
    id<MTLBuffer> b_sp = sp_thermo_out.buf ? (__bridge id<MTLBuffer>)sp_thermo_out.buf : b_om;
    size_t sp_o = sp_thermo_out.buf ? sp_thermo_out.off : omega_out.off;
    id<MTLBuffer> b_jc = jac_out.buf ? (__bridge id<MTLBuffer>)jac_out.buf : b_om;
    size_t jc_o = jac_out.buf ? jac_out.off : omega_out.off;
    id<MTLBuffer> st_buf = slot->st_buf;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(CombustStatHost) / 4u));

    uint32_t dims[4] = {ns, nr, tb_eff_in.buf ? 1u : 0u, 0u};
    uint32_t tcnt = ns > nr ? ns : nr;
    [enc setComputePipelineState:cache->pso[PSO_KIN_VALIDATE_TAB]];
    [enc setBuffer:b_n7 offset:nasa7_in.off atIndex:0];
    [enc setBuffer:b_rc offset:rxn_cfg_in.off atIndex:1];
    [enc setBuffer:b_nf offset:nu_fwd_in.off atIndex:2];
    [enc setBuffer:b_nr offset:nu_rev_in.off atIndex:3];
    [enc setBuffer:b_tb offset:tb_o atIndex:4];
    [enc setBuffer:slot->bufs[1] offset:0 atIndex:5];
    [enc setBuffer:st_buf offset:0 atIndex:6];
    [enc setBytes:dims length:sizeof dims atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(tcnt, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (ns <= 16u && sp_thermo_out.buf == NULL && jac_out.buf == NULL) {
        [enc setComputePipelineState:cache->pso[PSO_KIN_EVAL16]];
        [enc setBuffer:b_t offset:t_in.off atIndex:0];
        [enc setBuffer:b_p offset:p_in.off atIndex:1];
        [enc setBuffer:b_y offset:y_in.off atIndex:2];
        [enc setBuffer:b_n7 offset:nasa7_in.off atIndex:3];
        [enc setBuffer:slot->bufs[1] offset:0 atIndex:4];
        [enc setBuffer:b_nf offset:nu_fwd_in.off atIndex:5];
        [enc setBuffer:b_nr offset:nu_rev_in.off atIndex:6];
        [enc setBuffer:b_tb offset:tb_o atIndex:7];
        [enc setBuffer:b_om offset:omega_out.off atIndex:8];
        [enc setBuffer:b_th offset:th_o atIndex:9];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:10];
        [enc setBuffer:st_buf offset:0 atIndex:11];
        [enc setBytes:&kp length:sizeof kp atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt, 128u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:cache->pso[PSO_KIN_EVAL_GEN]];
        [enc setBuffer:b_t offset:t_in.off atIndex:0];
        [enc setBuffer:b_p offset:p_in.off atIndex:1];
        [enc setBuffer:b_y offset:y_in.off atIndex:2];
        [enc setBuffer:b_n7 offset:nasa7_in.off atIndex:3];
        [enc setBuffer:slot->bufs[1] offset:0 atIndex:4];
        [enc setBuffer:b_nf offset:nu_fwd_in.off atIndex:5];
        [enc setBuffer:b_nr offset:nu_rev_in.off atIndex:6];
        [enc setBuffer:b_tb offset:tb_o atIndex:7];
        [enc setBuffer:b_om offset:omega_out.off atIndex:8];
        [enc setBuffer:b_th offset:th_o atIndex:9];
        [enc setBuffer:b_sp offset:sp_o atIndex:10];
        [enc setBuffer:b_jc offset:jc_o atIndex:11];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:12];
        [enc setBuffer:st_buf offset:0 atIndex:13];
        [enc setBytes:&kp length:sizeof kp atIndex:14];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt, 128u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    if (need_met) {
        uint32_t rmeta[4] = {cnt, 1u, 0u, 0u};
        [enc setComputePipelineState:cache->pso[PSO_REDUCE_BATCH_MET]];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:0];
        [enc setBuffer:st_buf offset:0 atIndex:1];
        [enc setBytes:rmeta length:sizeof rmeta atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }
    enc_write_summary_if_any(enc, cache, st_buf, summary, cnt, cnt * ns);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_combust_kinetics_f32_encode(
    bm_gpu_combust *ctx, void *cb_ptr, bm_combust_buf t_in, bm_combust_buf p_in,
    bm_combust_buf y_in, bm_combust_buf nasa7_in, bm_combust_buf rxn_cfg_in,
    bm_combust_buf nu_fwd_in, bm_combust_buf nu_rev_in,
    bm_combust_buf tb_eff_in, bm_combust_buf omega_out,
    bm_combust_buf thermo_out, bm_combust_buf sp_thermo_out,
    bm_combust_buf jac_out, bm_combust_buf summary,
    const bm_combust_kinetics_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_kinetics_bufs(
            ctx->dev, t_in, p_in, y_in, nasa7_in, rxn_cfg_in, nu_fwd_in,
            nu_rev_in, tb_eff_in, omega_out, thermo_out, sp_thermo_out, jac_out,
            summary, params, NULL);
        if (st != BM_OK) return st;
        BmCmbScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = kinetics_encode_core(ctx, cb, slot, t_in, p_in, y_in, nasa7_in,
                                  rxn_cfg_in, nu_fwd_in, nu_rev_in, tb_eff_in,
                                  omega_out, thermo_out, sp_thermo_out, jac_out,
                                  summary, params, 0u, params->n_cells,
                                  summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_combust_kinetics_f32(
    bm_gpu_combust *ctx, bm_combust_buf t_in, bm_combust_buf p_in,
    bm_combust_buf y_in, bm_combust_buf nasa7_in, bm_combust_buf rxn_cfg_in,
    bm_combust_buf nu_fwd_in, bm_combust_buf nu_rev_in,
    bm_combust_buf tb_eff_in, bm_combust_buf omega_out,
    bm_combust_buf thermo_out, bm_combust_buf sp_thermo_out,
    bm_combust_buf jac_out, const bm_combust_kinetics_params *params,
    bm_combust_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_combust_buf no_sum = {NULL, 0u};
        bm_status st = validate_kinetics_bufs(
            ctx->dev, t_in, p_in, y_in, nasa7_in, rxn_cfg_in, nu_fwd_in,
            nu_rev_in, tb_eff_in, omega_out, thermo_out, sp_thermo_out, jac_out,
            no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_COMBUST_CPU || ctx->mode == BM_COMBUST_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t nc = params->n_cells, ns = params->n_species, nr = params->n_rxns;
        bm_combust_mode eff = ctx->mode;
        if (eff == BM_COMBUST_AUTO) {
            if (any_priv) eff = BM_COMBUST_GPU;
            else if ((uint64_t)nc * nr < 65536ull) eff = BM_COMBUST_CPU;
            else eff = BM_COMBUST_HETERO;
        }
        if (eff == BM_COMBUST_CPU) {
            return bm_cpu_combust_kinetics_f32(
                shared_f32_ro(t_in), shared_f32_ro(p_in), shared_f32_ro(y_in),
                shared_f32_ro(nasa7_in), shared_f32_ro(rxn_cfg_in),
                shared_f32_ro(nu_fwd_in), shared_f32_ro(nu_rev_in),
                shared_f32_ro(tb_eff_in), shared_f32_rw(omega_out),
                shared_f32_rw(thermo_out), shared_f32_rw(sp_thermo_out),
                shared_f32_rw(jac_out), params, info);
        }

        uint32_t split = nc;
        int probe = 0;
        uint64_t hkey = cmb_hetero_key(1u, nc, ns, nr | (jac_out.buf ? 0x10000u : 0u));
        if (eff == BM_COMBUST_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_combust_kinetics_f32(
                    shared_f32_ro(t_in), shared_f32_ro(p_in), shared_f32_ro(y_in),
                    shared_f32_ro(nasa7_in), shared_f32_ro(rxn_cfg_in),
                    shared_f32_ro(nu_fwd_in), shared_f32_ro(nu_rev_in),
                    shared_f32_ro(tb_eff_in), shared_f32_rw(omega_out),
                    shared_f32_rw(thermo_out), shared_f32_rw(sp_thermo_out),
                    shared_f32_rw(jac_out), params, info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) hetero_record(ctx, hkey, probe, 0u, 0ull, nc, c1 - c0, 0);
                return st;
            } else if (frac < 1.0) {
                cmb_out_stride ostrs[4] = {
                    {omega_out, (uint64_t)ns * 4u},
                    {thermo_out, thermo_out.buf ? 16ull : 0ull},
                    {sp_thermo_out, sp_thermo_out.buf ? (uint64_t)ns * 16ull : 0ull},
                    {jac_out, jac_out.buf ? (uint64_t)ns * ns * 4ull : 0ull},
                };
                uint32_t s = choose_aligned_split_multi(nc, frac, ostrs, 4u);
                if (s > 0u && s < nc) split = s;
            }
        }

        BmCmbScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->pool_lock); return BM_ERR_METAL; }
        st = kinetics_encode_core(ctx, cb, slot, t_in, p_in, y_in, nasa7_in,
                                  rxn_cfg_in, nu_fwd_in, nu_rev_in, tb_eff_in,
                                  omega_out, thermo_out, sp_thermo_out, jac_out,
                                  no_sum, params, 0u, split, info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->pool_lock); return st; }

        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t c_ns = 0ull;
        if (split < nc) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_combust_cpu_kinetics_range(
                shared_f32_ro(t_in), shared_f32_ro(p_in), shared_f32_ro(y_in),
                shared_f32_ro(nasa7_in), shared_f32_ro(rxn_cfg_in),
                shared_f32_ro(nu_fwd_in), shared_f32_ro(nu_rev_in),
                shared_f32_ro(tb_eff_in), shared_f32_rw(omega_out),
                shared_f32_rw(thermo_out), shared_f32_rw(sp_thermo_out),
                shared_f32_rw(jac_out), params, split, nc,
                info ? &c_tot : NULL, info ? &c_aux : NULL,
                info ? &c_sc : NULL, info ? &c_ss : NULL, info ? &c_pk : NULL);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_done = (split < nc && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0;
        bm_status gst =
            (!waited || cb.status == MTLCommandBufferStatusError)
                ? BM_ERR_METAL
                : flags_to_status(((CombustStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_COMBUST_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, nc - split, c_ns, gpu_done);
            }
            if (info != NULL) {
                CombustStatHost *hs = (CombustStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = nc - split;
                info->iters_used = 1u;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value = (double)hs->aux_val > c_aux ? (double)hs->aux_val : c_aux;
                info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc, c_ss, (size_t)nc * ns);
                info->output_peak = (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return final_st;
    }
}

// ===========================================================================
// PILLAR 2: Stiff 0D Autoignition ODE Integrator (GPU / CPU / HETERO / AUTO)
// ===========================================================================

static bm_status validate_ignite_bufs(
    id<MTLDevice> dev, bm_combust_buf t_in, bm_combust_buf p_in,
    bm_combust_buf y_in, bm_combust_buf nasa7_in, bm_combust_buf rxn_cfg_in,
    bm_combust_buf nu_fwd_in, bm_combust_buf nu_rev_in,
    bm_combust_buf tb_eff_in, bm_combust_buf y_out, bm_combust_buf t_out,
    bm_combust_buf p_out, bm_combust_buf diag_out, bm_combust_buf summary,
    const bm_combust_ignite_params *params, int *any_priv_out)
{
    bm_status st = bm_combust_ignite_params_check(params);
    if (st != BM_OK) return st;
    const size_t nc = params->n_cells, ns = params->n_species, nr = params->n_rxns;
    id<MTLBuffer> b_t = (__bridge id<MTLBuffer>)t_in.buf;
    id<MTLBuffer> b_p = (__bridge id<MTLBuffer>)p_in.buf;
    id<MTLBuffer> b_y = (__bridge id<MTLBuffer>)y_in.buf;
    id<MTLBuffer> b_n7 = (__bridge id<MTLBuffer>)nasa7_in.buf;
    id<MTLBuffer> b_rc = (__bridge id<MTLBuffer>)rxn_cfg_in.buf;
    id<MTLBuffer> b_nf = (__bridge id<MTLBuffer>)nu_fwd_in.buf;
    id<MTLBuffer> b_nr = (__bridge id<MTLBuffer>)nu_rev_in.buf;
    id<MTLBuffer> b_tb = (__bridge id<MTLBuffer>)tb_eff_in.buf;
    id<MTLBuffer> b_yo = (__bridge id<MTLBuffer>)y_out.buf;
    id<MTLBuffer> b_to = (__bridge id<MTLBuffer>)t_out.buf;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)p_out.buf;
    id<MTLBuffer> b_dg = (__bridge id<MTLBuffer>)diag_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_t, t_in.off, nc * 4u) ||
        !check_range(dev, b_p, p_in.off, nc * 4u) ||
        !check_range(dev, b_y, y_in.off, nc * ns * 4u) ||
        !check_range(dev, b_n7, nasa7_in.off, ns * BM_COMBUST_NASA7_STRIDE * 4u) ||
        !check_range(dev, b_rc, rxn_cfg_in.off, nr * BM_COMBUST_RXN_STRIDE * 4u) ||
        !check_range(dev, b_nf, nu_fwd_in.off, nr * ns * 4u) ||
        !check_range(dev, b_nr, nu_rev_in.off, nr * ns * 4u) ||
        !check_range(dev, b_yo, y_out.off, nc * ns * 4u) ||
        !check_range(dev, b_to, t_out.off, nc * 4u) ||
        !check_range(dev, b_po, p_out.off, nc * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_tb != nil && !check_range(dev, b_tb, tb_eff_in.off, nr * ns * 4u)) return BM_ERR_ARG;
    if (b_dg != nil && !check_range(dev, b_dg, diag_out.off, nc * 4u * 4u)) return BM_ERR_ARG;
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, CMB_SUM_BYTES)) return BM_ERR_ARG;

    cmb_mtl_range ins[8] = {
        {b_t, t_in.off, nc * 4u},
        {b_p, p_in.off, nc * 4u},
        {b_y, y_in.off, nc * ns * 4u},
        {b_n7, nasa7_in.off, ns * BM_COMBUST_NASA7_STRIDE * 4u},
        {b_rc, rxn_cfg_in.off, nr * BM_COMBUST_RXN_STRIDE * 4u},
        {b_nf, nu_fwd_in.off, nr * ns * 4u},
        {b_nr, nu_rev_in.off, nr * ns * 4u},
        {b_tb, tb_eff_in.off, b_tb ? nr * ns * 4u : 0u},
    };
    cmb_mtl_range outs[5] = {
        {b_yo, y_out.off, nc * ns * 4u},
        {b_to, t_out.off, nc * 4u},
        {b_po, p_out.off, nc * 4u},
        {b_dg, diag_out.off, b_dg ? nc * 4u * 4u : 0u},
        {b_sm, summary.off, b_sm ? CMB_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 8u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf(b_t) || is_private_buf(b_p) || is_private_buf(b_y) ||
            is_private_buf(b_n7) || is_private_buf(b_rc) || is_private_buf(b_nf) ||
            is_private_buf(b_nr) || is_private_buf(b_tb) || is_private_buf(b_yo) ||
            is_private_buf(b_to) || is_private_buf(b_po) || is_private_buf(b_dg) ||
            is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status ignite_encode_core(
    bm_gpu_combust *ctx, id<MTLCommandBuffer> cb, BmCmbScratchSlot *slot,
    bm_combust_buf t_in, bm_combust_buf p_in, bm_combust_buf y_in,
    bm_combust_buf nasa7_in, bm_combust_buf rxn_cfg_in,
    bm_combust_buf nu_fwd_in, bm_combust_buf nu_rev_in,
    bm_combust_buf tb_eff_in, bm_combust_buf y_out, bm_combust_buf t_out,
    bm_combust_buf p_out, bm_combust_buf diag_out, bm_combust_buf summary,
    const bm_combust_ignite_params *params, uint32_t c0, uint32_t c1,
    int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmCmbPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_KIN_VALIDATE_TAB], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_IGN_SG16], 128u) ||
        !pso_fits_sg32(cache->pso[PSO_IGN_SG32], 128u) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t cnt = c1 - c0, ns = params->n_species, nr = params->n_rxns;
    size_t needs[2] = {
        need_met ? (size_t)cnt * 5u * 4u : 64u,
        (size_t)nr * sizeof(RxnCompactDev),
    };
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 2u);
    if (sc_st != BM_OK) return sc_st;

    IgnP ip;
    memset(&ip, 0, sizeof ip);
    ip.c0 = c0; ip.c1 = c1; ip.ns = ns; ip.nr = nr;
    ip.n_steps = params->n_steps;
    ip.max_substeps =
        params->max_substeps == 0u
            ? ((params->flags & BM_COMBUST_IGN_FLAG_ADAPTIVE) ? 16u : 1u)
            : params->max_substeps;
    ip.mask = (params->reactor_mode == BM_COMBUST_IGNITE_UV ? 1u : 0u) |
              ((params->flags & BM_COMBUST_IGN_FLAG_ADAPTIVE) ? 2u : 0u) |
              ((params->flags & BM_COMBUST_IGN_FLAG_ENERGY_PROJ) ? 4u : 0u) |
              (tb_eff_in.buf ? 8u : 0u) | (diag_out.buf ? 16u : 0u) |
              (need_met ? 32u : 0u);
    ip.dt = params->dt;
    ip.rtol = params->rtol == 0.0f ? 1.0e-4f : params->rtol;
    ip.atol = params->atol == 0.0f ? 1.0e-8f : params->atol;
    ip.p_ref = params->p_ref == 0.0f ? 101325.0f : params->p_ref;
    ip.ln_p_ref = logf(ip.p_ref);

    id<MTLBuffer> b_t = (__bridge id<MTLBuffer>)t_in.buf;
    id<MTLBuffer> b_p = (__bridge id<MTLBuffer>)p_in.buf;
    id<MTLBuffer> b_y = (__bridge id<MTLBuffer>)y_in.buf;
    id<MTLBuffer> b_n7 = (__bridge id<MTLBuffer>)nasa7_in.buf;
    id<MTLBuffer> b_rc = (__bridge id<MTLBuffer>)rxn_cfg_in.buf;
    id<MTLBuffer> b_nf = (__bridge id<MTLBuffer>)nu_fwd_in.buf;
    id<MTLBuffer> b_nr = (__bridge id<MTLBuffer>)nu_rev_in.buf;
    id<MTLBuffer> b_tb = tb_eff_in.buf ? (__bridge id<MTLBuffer>)tb_eff_in.buf : b_nf;
    size_t tb_o = tb_eff_in.buf ? tb_eff_in.off : nu_fwd_in.off;
    id<MTLBuffer> b_yo = (__bridge id<MTLBuffer>)y_out.buf;
    id<MTLBuffer> b_to = (__bridge id<MTLBuffer>)t_out.buf;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)p_out.buf;
    id<MTLBuffer> b_dg = diag_out.buf ? (__bridge id<MTLBuffer>)diag_out.buf : b_to;
    size_t dg_o = diag_out.buf ? diag_out.off : t_out.off;
    id<MTLBuffer> st_buf = slot->st_buf;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(CombustStatHost) / 4u));

    uint32_t dims[4] = {ns, nr, tb_eff_in.buf ? 1u : 0u, 0u};
    uint32_t tcnt = ns > nr ? ns : nr;
    [enc setComputePipelineState:cache->pso[PSO_KIN_VALIDATE_TAB]];
    [enc setBuffer:b_n7 offset:nasa7_in.off atIndex:0];
    [enc setBuffer:b_rc offset:rxn_cfg_in.off atIndex:1];
    [enc setBuffer:b_nf offset:nu_fwd_in.off atIndex:2];
    [enc setBuffer:b_nr offset:nu_rev_in.off atIndex:3];
    [enc setBuffer:b_tb offset:tb_o atIndex:4];
    [enc setBuffer:slot->bufs[1] offset:0 atIndex:5];
    [enc setBuffer:st_buf offset:0 atIndex:6];
    [enc setBytes:dims length:sizeof dims atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(tcnt, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    int use16 = (ns <= 15u);
    [enc setComputePipelineState:cache->pso[use16 ? PSO_IGN_SG16 : PSO_IGN_SG32]];
    [enc setBuffer:b_t offset:t_in.off atIndex:0];
    [enc setBuffer:b_p offset:p_in.off atIndex:1];
    [enc setBuffer:b_y offset:y_in.off atIndex:2];
    [enc setBuffer:b_n7 offset:nasa7_in.off atIndex:3];
    [enc setBuffer:slot->bufs[1] offset:0 atIndex:4];
    [enc setBuffer:b_nf offset:nu_fwd_in.off atIndex:5];
    [enc setBuffer:b_nr offset:nu_rev_in.off atIndex:6];
    [enc setBuffer:b_tb offset:tb_o atIndex:7];
    [enc setBuffer:b_yo offset:y_out.off atIndex:8];
    [enc setBuffer:b_to offset:t_out.off atIndex:9];
    [enc setBuffer:b_po offset:p_out.off atIndex:10];
    [enc setBuffer:b_dg offset:dg_o atIndex:11];
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:12];
    [enc setBuffer:st_buf offset:0 atIndex:13];
    [enc setBytes:&ip length:sizeof ip atIndex:14];
    uint32_t cells_per_tg = use16 ? 8u : 4u;
    [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt, cells_per_tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (need_met) {
        uint32_t rmeta[4] = {cnt, params->n_steps, 0u, 0u};
        [enc setComputePipelineState:cache->pso[PSO_REDUCE_BATCH_MET]];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:0];
        [enc setBuffer:st_buf offset:0 atIndex:1];
        [enc setBytes:rmeta length:sizeof rmeta atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }
    enc_write_summary_if_any(enc, cache, st_buf, summary, cnt, cnt);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_combust_ignite_f32_encode(
    bm_gpu_combust *ctx, void *cb_ptr, bm_combust_buf t_in, bm_combust_buf p_in,
    bm_combust_buf y_in, bm_combust_buf nasa7_in, bm_combust_buf rxn_cfg_in,
    bm_combust_buf nu_fwd_in, bm_combust_buf nu_rev_in,
    bm_combust_buf tb_eff_in, bm_combust_buf y_out, bm_combust_buf t_out,
    bm_combust_buf p_out, bm_combust_buf diag_out, bm_combust_buf summary,
    const bm_combust_ignite_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_ignite_bufs(
            ctx->dev, t_in, p_in, y_in, nasa7_in, rxn_cfg_in, nu_fwd_in,
            nu_rev_in, tb_eff_in, y_out, t_out, p_out, diag_out, summary,
            params, NULL);
        if (st != BM_OK) return st;
        BmCmbScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = ignite_encode_core(ctx, cb, slot, t_in, p_in, y_in, nasa7_in,
                                rxn_cfg_in, nu_fwd_in, nu_rev_in, tb_eff_in,
                                y_out, t_out, p_out, diag_out, summary, params,
                                0u, params->n_cells, summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_combust_ignite_f32(
    bm_gpu_combust *ctx, bm_combust_buf t_in, bm_combust_buf p_in,
    bm_combust_buf y_in, bm_combust_buf nasa7_in, bm_combust_buf rxn_cfg_in,
    bm_combust_buf nu_fwd_in, bm_combust_buf nu_rev_in,
    bm_combust_buf tb_eff_in, bm_combust_buf y_out, bm_combust_buf t_out,
    bm_combust_buf p_out, bm_combust_buf diag_out,
    const bm_combust_ignite_params *params, bm_combust_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_combust_buf no_sum = {NULL, 0u};
        bm_status st = validate_ignite_bufs(
            ctx->dev, t_in, p_in, y_in, nasa7_in, rxn_cfg_in, nu_fwd_in,
            nu_rev_in, tb_eff_in, y_out, t_out, p_out, diag_out, no_sum, params,
            &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_COMBUST_CPU || ctx->mode == BM_COMBUST_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t nc = params->n_cells, ns = params->n_species;
        bm_combust_mode eff = ctx->mode;
        if (eff == BM_COMBUST_AUTO) {
            if (any_priv) eff = BM_COMBUST_GPU;
            else if ((uint64_t)nc * params->n_steps < 4096ull) eff = BM_COMBUST_CPU;
            else eff = BM_COMBUST_HETERO;
        }
        if (eff == BM_COMBUST_CPU) {
            return bm_cpu_combust_ignite_f32(
                shared_f32_ro(t_in), shared_f32_ro(p_in), shared_f32_ro(y_in),
                shared_f32_ro(nasa7_in), shared_f32_ro(rxn_cfg_in),
                shared_f32_ro(nu_fwd_in), shared_f32_ro(nu_rev_in),
                shared_f32_ro(tb_eff_in), shared_f32_rw(y_out),
                shared_f32_rw(t_out), shared_f32_rw(p_out),
                shared_f32_rw(diag_out), params, info);
        }

        uint32_t split = nc;
        int probe = 0;
        uint64_t hkey = cmb_hetero_key(2u, nc, ns, params->n_steps ^ (params->n_rxns << 16));
        if (eff == BM_COMBUST_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_combust_ignite_f32(
                    shared_f32_ro(t_in), shared_f32_ro(p_in), shared_f32_ro(y_in),
                    shared_f32_ro(nasa7_in), shared_f32_ro(rxn_cfg_in),
                    shared_f32_ro(nu_fwd_in), shared_f32_ro(nu_rev_in),
                    shared_f32_ro(tb_eff_in), shared_f32_rw(y_out),
                    shared_f32_rw(t_out), shared_f32_rw(p_out),
                    shared_f32_rw(diag_out), params, info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) hetero_record(ctx, hkey, probe, 0u, 0ull, nc, c1 - c0, 0);
                return st;
            } else if (frac < 1.0) {
                cmb_out_stride ostrs[4] = {
                    {y_out, (uint64_t)ns * 4u},
                    {t_out, 4ull},
                    {p_out, 4ull},
                    {diag_out, diag_out.buf ? 16ull : 0ull},
                };
                uint32_t s = choose_aligned_split_multi(nc, frac, ostrs, 4u);
                if (s > 0u && s < nc) split = s;
            }
        }

        BmCmbScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->pool_lock); return BM_ERR_METAL; }
        st = ignite_encode_core(ctx, cb, slot, t_in, p_in, y_in, nasa7_in,
                                rxn_cfg_in, nu_fwd_in, nu_rev_in, tb_eff_in,
                                y_out, t_out, p_out, diag_out, no_sum, params,
                                0u, split, info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->pool_lock); return st; }

        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t c_ns = 0ull;
        if (split < nc) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_combust_cpu_ignite_range(
                shared_f32_ro(t_in), shared_f32_ro(p_in), shared_f32_ro(y_in),
                shared_f32_ro(nasa7_in), shared_f32_ro(rxn_cfg_in),
                shared_f32_ro(nu_fwd_in), shared_f32_ro(nu_rev_in),
                shared_f32_ro(tb_eff_in), shared_f32_rw(y_out),
                shared_f32_rw(t_out), shared_f32_rw(p_out),
                shared_f32_rw(diag_out), params, split, nc,
                info ? &c_tot : NULL, info ? &c_aux : NULL,
                info ? &c_sc : NULL, info ? &c_ss : NULL, info ? &c_pk : NULL);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_done = (split < nc && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0;
        bm_status gst =
            (!waited || cb.status == MTLCommandBufferStatusError)
                ? BM_ERR_METAL
                : flags_to_status(((CombustStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_COMBUST_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, nc - split, c_ns, gpu_done);
            }
            if (info != NULL) {
                CombustStatHost *hs = (CombustStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = nc - split;
                info->iters_used = params->n_steps;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value = (double)hs->aux_val > c_aux ? (double)hs->aux_val : c_aux;
                info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc, c_ss, nc);
                info->output_peak = (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return final_st;
    }
}

// ===========================================================================
// PILLAR 3: Gibbs Free-Energy Equilibrium (GPU / CPU / HETERO / AUTO)
// ===========================================================================

static bm_status validate_equil_bufs(
    id<MTLDevice> dev, bm_combust_buf t_in, bm_combust_buf p_in,
    bm_combust_buf n0_in, bm_combust_buf nasa7_in, bm_combust_buf elem_mat_in,
    bm_combust_buf x_eq_out, bm_combust_buf t_eq_out, bm_combust_buf n_eq_out,
    bm_combust_buf diag_out, bm_combust_buf summary,
    const bm_combust_equil_params *params, int *any_priv_out)
{
    bm_status st = bm_combust_equil_params_check(params);
    if (st != BM_OK) return st;
    const size_t nst = params->n_states, ns = params->n_species, ne = params->n_elems;
    id<MTLBuffer> b_t = (__bridge id<MTLBuffer>)t_in.buf;
    id<MTLBuffer> b_p = (__bridge id<MTLBuffer>)p_in.buf;
    id<MTLBuffer> b_n0 = (__bridge id<MTLBuffer>)n0_in.buf;
    id<MTLBuffer> b_n7 = (__bridge id<MTLBuffer>)nasa7_in.buf;
    id<MTLBuffer> b_em = (__bridge id<MTLBuffer>)elem_mat_in.buf;
    id<MTLBuffer> b_xo = (__bridge id<MTLBuffer>)x_eq_out.buf;
    id<MTLBuffer> b_to = (__bridge id<MTLBuffer>)t_eq_out.buf;
    id<MTLBuffer> b_no = (__bridge id<MTLBuffer>)n_eq_out.buf;
    id<MTLBuffer> b_dg = (__bridge id<MTLBuffer>)diag_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_t, t_in.off, nst * 4u) ||
        !check_range(dev, b_p, p_in.off, nst * 4u) ||
        !check_range(dev, b_n0, n0_in.off, nst * ns * 4u) ||
        !check_range(dev, b_n7, nasa7_in.off, ns * BM_COMBUST_NASA7_STRIDE * 4u) ||
        !check_range(dev, b_em, elem_mat_in.off, ne * ns * 4u) ||
        !check_range(dev, b_xo, x_eq_out.off, nst * ns * 4u) ||
        !check_range(dev, b_to, t_eq_out.off, nst * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_no != nil && !check_range(dev, b_no, n_eq_out.off, nst * ns * 4u)) return BM_ERR_ARG;
    if (b_dg != nil && !check_range(dev, b_dg, diag_out.off, nst * 4u * 4u)) return BM_ERR_ARG;
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, CMB_SUM_BYTES)) return BM_ERR_ARG;

    cmb_mtl_range ins[5] = {
        {b_t, t_in.off, nst * 4u},
        {b_p, p_in.off, nst * 4u},
        {b_n0, n0_in.off, nst * ns * 4u},
        {b_n7, nasa7_in.off, ns * BM_COMBUST_NASA7_STRIDE * 4u},
        {b_em, elem_mat_in.off, ne * ns * 4u},
    };
    cmb_mtl_range outs[5] = {
        {b_xo, x_eq_out.off, nst * ns * 4u},
        {b_to, t_eq_out.off, nst * 4u},
        {b_no, n_eq_out.off, b_no ? nst * ns * 4u : 0u},
        {b_dg, diag_out.off, b_dg ? nst * 4u * 4u : 0u},
        {b_sm, summary.off, b_sm ? CMB_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf(b_t) || is_private_buf(b_p) || is_private_buf(b_n0) ||
            is_private_buf(b_n7) || is_private_buf(b_em) || is_private_buf(b_xo) ||
            is_private_buf(b_to) || is_private_buf(b_no) || is_private_buf(b_dg) ||
            is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status equil_encode_core(
    bm_gpu_combust *ctx, id<MTLCommandBuffer> cb, BmCmbScratchSlot *slot,
    bm_combust_buf t_in, bm_combust_buf p_in, bm_combust_buf n0_in,
    bm_combust_buf nasa7_in, bm_combust_buf elem_mat_in,
    bm_combust_buf x_eq_out, bm_combust_buf t_eq_out, bm_combust_buf n_eq_out,
    bm_combust_buf diag_out, bm_combust_buf summary,
    const bm_combust_equil_params *params, uint32_t s0, uint32_t s1,
    int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmCmbPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_EQ_VALIDATE_TAB], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_EQ_EVAL16], 128u) ||
        !pso_fits_sg32(cache->pso[PSO_EQ_EVAL32], 128u) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t cnt = s1 - s0, ns = params->n_species, ne = params->n_elems;
    size_t needs[1] = {need_met ? (size_t)cnt * 5u * 4u : 64u};
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 1u);
    if (sc_st != BM_OK) return sc_st;

    EqP ep;
    memset(&ep, 0, sizeof ep);
    ep.s0 = s0; ep.s1 = s1; ep.ns = ns; ep.ne = ne;
    ep.max_iters = params->max_iters == 0u ? 40u : params->max_iters;
    ep.mask = (params->equil_mode == BM_COMBUST_EQUIL_HP ? 1u : 0u) |
              ((params->flags & BM_COMBUST_EQ_FLAG_FIXED_ITERS) ? 2u : 0u) |
              (n_eq_out.buf ? 4u : 0u) | (diag_out.buf ? 8u : 0u) |
              (need_met ? 16u : 0u);
    ep.tol = params->tol == 0.0f ? 1.0e-6f : params->tol;
    ep.p_ref = params->p_ref == 0.0f ? 101325.0f : params->p_ref;
    ep.ln_p_ref = logf(ep.p_ref);
    ep.t_min = params->t_min == 0.0f ? 150.0f : params->t_min;
    ep.t_max = params->t_max == 0.0f ? 10000.0f : params->t_max;

    id<MTLBuffer> b_t = (__bridge id<MTLBuffer>)t_in.buf;
    id<MTLBuffer> b_p = (__bridge id<MTLBuffer>)p_in.buf;
    id<MTLBuffer> b_n0 = (__bridge id<MTLBuffer>)n0_in.buf;
    id<MTLBuffer> b_n7 = (__bridge id<MTLBuffer>)nasa7_in.buf;
    id<MTLBuffer> b_em = (__bridge id<MTLBuffer>)elem_mat_in.buf;
    id<MTLBuffer> b_xo = (__bridge id<MTLBuffer>)x_eq_out.buf;
    id<MTLBuffer> b_to = (__bridge id<MTLBuffer>)t_eq_out.buf;
    id<MTLBuffer> b_no = n_eq_out.buf ? (__bridge id<MTLBuffer>)n_eq_out.buf : b_xo;
    size_t no_o = n_eq_out.buf ? n_eq_out.off : x_eq_out.off;
    id<MTLBuffer> b_dg = diag_out.buf ? (__bridge id<MTLBuffer>)diag_out.buf : b_to;
    size_t dg_o = diag_out.buf ? diag_out.off : t_eq_out.off;
    id<MTLBuffer> st_buf = slot->st_buf;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(CombustStatHost) / 4u));

    uint32_t dims[2] = {ns, ne};
    [enc setComputePipelineState:cache->pso[PSO_EQ_VALIDATE_TAB]];
    [enc setBuffer:b_n7 offset:nasa7_in.off atIndex:0];
    [enc setBuffer:b_em offset:elem_mat_in.off atIndex:1];
    [enc setBuffer:st_buf offset:0 atIndex:2];
    [enc setBytes:dims length:sizeof dims atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(ne * ns, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    int use16 = (ns <= 16u && ne <= 5u);
    [enc setComputePipelineState:cache->pso[use16 ? PSO_EQ_EVAL16 : PSO_EQ_EVAL32]];
    [enc setBuffer:b_t offset:t_in.off atIndex:0];
    [enc setBuffer:b_p offset:p_in.off atIndex:1];
    [enc setBuffer:b_n0 offset:n0_in.off atIndex:2];
    [enc setBuffer:b_n7 offset:nasa7_in.off atIndex:3];
    [enc setBuffer:b_em offset:elem_mat_in.off atIndex:4];
    [enc setBuffer:b_xo offset:x_eq_out.off atIndex:5];
    [enc setBuffer:b_to offset:t_eq_out.off atIndex:6];
    [enc setBuffer:b_no offset:no_o atIndex:7];
    [enc setBuffer:b_dg offset:dg_o atIndex:8];
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:9];
    [enc setBuffer:st_buf offset:0 atIndex:10];
    [enc setBytes:&ep length:sizeof ep atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt, 128u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (need_met) {
        uint32_t rmeta[4] = {cnt, 0u, 0u, 0u};
        [enc setComputePipelineState:cache->pso[PSO_REDUCE_BATCH_MET]];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:0];
        [enc setBuffer:st_buf offset:0 atIndex:1];
        [enc setBytes:rmeta length:sizeof rmeta atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }
    enc_write_summary_if_any(enc, cache, st_buf, summary, cnt, cnt * ns);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_combust_equil_f32_encode(
    bm_gpu_combust *ctx, void *cb_ptr, bm_combust_buf t_in, bm_combust_buf p_in,
    bm_combust_buf n0_in, bm_combust_buf nasa7_in, bm_combust_buf elem_mat_in,
    bm_combust_buf x_eq_out, bm_combust_buf t_eq_out, bm_combust_buf n_eq_out,
    bm_combust_buf diag_out, bm_combust_buf summary,
    const bm_combust_equil_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_equil_bufs(
            ctx->dev, t_in, p_in, n0_in, nasa7_in, elem_mat_in, x_eq_out,
            t_eq_out, n_eq_out, diag_out, summary, params, NULL);
        if (st != BM_OK) return st;
        BmCmbScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = equil_encode_core(ctx, cb, slot, t_in, p_in, n0_in, nasa7_in,
                               elem_mat_in, x_eq_out, t_eq_out, n_eq_out,
                               diag_out, summary, params, 0u, params->n_states,
                               summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_combust_equil_f32(bm_gpu_combust *ctx, bm_combust_buf t_in,
                                   bm_combust_buf p_in, bm_combust_buf n0_in,
                                   bm_combust_buf nasa7_in,
                                   bm_combust_buf elem_mat_in,
                                   bm_combust_buf x_eq_out,
                                   bm_combust_buf t_eq_out,
                                   bm_combust_buf n_eq_out,
                                   bm_combust_buf diag_out,
                                   const bm_combust_equil_params *params,
                                   bm_combust_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_combust_buf no_sum = {NULL, 0u};
        bm_status st = validate_equil_bufs(
            ctx->dev, t_in, p_in, n0_in, nasa7_in, elem_mat_in, x_eq_out,
            t_eq_out, n_eq_out, diag_out, no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_COMBUST_CPU || ctx->mode == BM_COMBUST_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t nst = params->n_states, ns = params->n_species;
        bm_combust_mode eff = ctx->mode;
        if (eff == BM_COMBUST_AUTO) {
            if (any_priv) eff = BM_COMBUST_GPU;
            else if (nst < 512u) eff = BM_COMBUST_CPU;
            else eff = BM_COMBUST_HETERO;
        }
        if (eff == BM_COMBUST_CPU) {
            return bm_cpu_combust_equil_f32(
                shared_f32_ro(t_in), shared_f32_ro(p_in), shared_f32_ro(n0_in),
                shared_f32_ro(nasa7_in), shared_f32_ro(elem_mat_in),
                shared_f32_rw(x_eq_out), shared_f32_rw(t_eq_out),
                shared_f32_rw(n_eq_out), shared_f32_rw(diag_out), params, info);
        }

        uint32_t split = nst;
        int probe = 0;
        uint64_t hkey = cmb_hetero_key(3u, nst, ns, params->n_elems | (params->equil_mode << 8));
        if (eff == BM_COMBUST_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_combust_equil_f32(
                    shared_f32_ro(t_in), shared_f32_ro(p_in), shared_f32_ro(n0_in),
                    shared_f32_ro(nasa7_in), shared_f32_ro(elem_mat_in),
                    shared_f32_rw(x_eq_out), shared_f32_rw(t_eq_out),
                    shared_f32_rw(n_eq_out), shared_f32_rw(diag_out), params, info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) hetero_record(ctx, hkey, probe, 0u, 0ull, nst, c1 - c0, 0);
                return st;
            } else if (frac < 1.0) {
                cmb_out_stride ostrs[4] = {
                    {x_eq_out, (uint64_t)ns * 4u},
                    {t_eq_out, 4ull},
                    {n_eq_out, n_eq_out.buf ? (uint64_t)ns * 4u : 0ull},
                    {diag_out, diag_out.buf ? 16ull : 0ull},
                };
                uint32_t s = choose_aligned_split_multi(nst, frac, ostrs, 4u);
                if (s > 0u && s < nst) split = s;
            }
        }

        BmCmbScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->pool_lock); return BM_ERR_METAL; }
        st = equil_encode_core(ctx, cb, slot, t_in, p_in, n0_in, nasa7_in,
                               elem_mat_in, x_eq_out, t_eq_out, n_eq_out,
                               diag_out, no_sum, params, 0u, split, info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->pool_lock); return st; }

        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_it = 0u;
        uint64_t c_ns = 0ull;
        if (split < nst) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_combust_cpu_equil_range(
                shared_f32_ro(t_in), shared_f32_ro(p_in), shared_f32_ro(n0_in),
                shared_f32_ro(nasa7_in), shared_f32_ro(elem_mat_in),
                shared_f32_rw(x_eq_out), shared_f32_rw(t_eq_out),
                shared_f32_rw(n_eq_out), shared_f32_rw(diag_out), params, split,
                nst, info ? &c_tot : NULL, info ? &c_aux : NULL,
                info ? &c_sc : NULL, info ? &c_ss : NULL, info ? &c_pk : NULL,
                info ? &c_it : NULL);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_done = (split < nst && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0;
        bm_status gst =
            (!waited || cb.status == MTLCommandBufferStatusError)
                ? BM_ERR_METAL
                : flags_to_status(((CombustStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_COMBUST_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, nst - split, c_ns, gpu_done);
            }
            if (info != NULL) {
                CombustStatHost *hs = (CombustStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = nst - split;
                info->iters_used = hs->max_iters > c_it ? hs->max_iters : c_it;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value = (double)hs->aux_val > c_aux ? (double)hs->aux_val : c_aux;
                info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc, c_ss, (size_t)nst * ns);
                info->output_peak = (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return final_st;
    }
}

// ===========================================================================
// PILLAR 4: 1D Laminar Premixed Flames & Peters Flamelets (GPU/CPU/HETERO/AUTO)
// ===========================================================================

static bm_status validate_flame1d_bufs(
    id<MTLDevice> dev, bm_combust_buf yf_in, bm_combust_buf yo_in,
    bm_combust_buf yp_in, bm_combust_buf t_in, bm_combust_buf flame_cfg_in,
    bm_combust_buf chi_in, bm_combust_buf yf_out, bm_combust_buf yo_out,
    bm_combust_buf yp_out, bm_combust_buf t_out,
    bm_combust_buf flame_stats_out, bm_combust_buf summary,
    const bm_combust_flame1d_params *params, int *any_priv_out)
{
    bm_status st = bm_combust_flame1d_params_check(params);
    if (st != BM_OK) return st;
    const size_t nf = params->n_flames, nx = params->n_cells;
    const size_t nb = nf * nx * 4u;
    id<MTLBuffer> b_fi = (__bridge id<MTLBuffer>)yf_in.buf;
    id<MTLBuffer> b_oi = (__bridge id<MTLBuffer>)yo_in.buf;
    id<MTLBuffer> b_pi = (__bridge id<MTLBuffer>)yp_in.buf;
    id<MTLBuffer> b_ti = (__bridge id<MTLBuffer>)t_in.buf;
    id<MTLBuffer> b_cf = (__bridge id<MTLBuffer>)flame_cfg_in.buf;
    id<MTLBuffer> b_ch = (__bridge id<MTLBuffer>)chi_in.buf;
    id<MTLBuffer> b_fo = (__bridge id<MTLBuffer>)yf_out.buf;
    id<MTLBuffer> b_oo = (__bridge id<MTLBuffer>)yo_out.buf;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)yp_out.buf;
    id<MTLBuffer> b_to = (__bridge id<MTLBuffer>)t_out.buf;
    id<MTLBuffer> b_st = (__bridge id<MTLBuffer>)flame_stats_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_fi, yf_in.off, nb) ||
        !check_range(dev, b_oi, yo_in.off, nb) ||
        !check_range(dev, b_pi, yp_in.off, nb) ||
        !check_range(dev, b_ti, t_in.off, nb) ||
        !check_range(dev, b_cf, flame_cfg_in.off, nf * BM_COMBUST_FLAME_CFG_STRIDE * 4u) ||
        !check_range(dev, b_fo, yf_out.off, nb) ||
        !check_range(dev, b_oo, yo_out.off, nb) ||
        !check_range(dev, b_po, yp_out.off, nb) ||
        !check_range(dev, b_to, t_out.off, nb)) {
        return BM_ERR_ARG;
    }
    if (b_ch != nil && !check_range(dev, b_ch, chi_in.off, nb)) return BM_ERR_ARG;
    if (b_st != nil && !check_range(dev, b_st, flame_stats_out.off,
                                    nf * BM_COMBUST_FLAME_STATS_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, CMB_SUM_BYTES)) return BM_ERR_ARG;

    cmb_mtl_range ins[6] = {
        {b_fi, yf_in.off, nb},
        {b_oi, yo_in.off, nb},
        {b_pi, yp_in.off, nb},
        {b_ti, t_in.off, nb},
        {b_cf, flame_cfg_in.off, nf * BM_COMBUST_FLAME_CFG_STRIDE * 4u},
        {b_ch, chi_in.off, b_ch ? nb : 0u},
    };
    cmb_mtl_range outs[6] = {
        {b_fo, yf_out.off, nb},
        {b_oo, yo_out.off, nb},
        {b_po, yp_out.off, nb},
        {b_to, t_out.off, nb},
        {b_st, flame_stats_out.off, b_st ? nf * BM_COMBUST_FLAME_STATS_STRIDE * 4u : 0u},
        {b_sm, summary.off, b_sm ? CMB_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 6u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf(b_fi) || is_private_buf(b_oi) || is_private_buf(b_pi) ||
            is_private_buf(b_ti) || is_private_buf(b_cf) || is_private_buf(b_ch) ||
            is_private_buf(b_fo) || is_private_buf(b_oo) || is_private_buf(b_po) ||
            is_private_buf(b_to) || is_private_buf(b_st) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status flame1d_encode_core(
    bm_gpu_combust *ctx, id<MTLCommandBuffer> cb, BmCmbScratchSlot *slot,
    bm_combust_buf yf_in, bm_combust_buf yo_in, bm_combust_buf yp_in,
    bm_combust_buf t_in, bm_combust_buf flame_cfg_in, bm_combust_buf chi_in,
    bm_combust_buf yf_out, bm_combust_buf yo_out, bm_combust_buf yp_out,
    bm_combust_buf t_out, bm_combust_buf flame_stats_out,
    bm_combust_buf summary, const bm_combust_flame1d_params *params,
    uint32_t f0, uint32_t f1, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmCmbPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_FLAME_PCR], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_FLAME_GEN], 128u) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t nf = f1 - f0, N = params->n_cells;
    const int use_pcr = (N <= 256u);
    size_t needs[2] = {
        need_met ? (size_t)nf * 5u * 4u : 64u,
        use_pcr ? 64u : (size_t)nf * (size_t)N * 13u * 4u,
    };
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 2u);
    if (sc_st != BM_OK) return sc_st;

    FlameP fp;
    memset(&fp, 0, sizeof fp);
    fp.f0 = f0; fp.f1 = f1; fp.nx = N; fp.n_steps = params->n_steps;
    fp.mask = (params->flame_mode == BM_COMBUST_FLAME1D_PREMIXED ? 1u : 0u) |
              ((params->flags & BM_COMBUST_FLAME_FLAG_UNIMOL) ? 2u : 0u) |
              ((params->flags & BM_COMBUST_FLAME_FLAG_FROZEN) ? 4u : 0u) |
              ((params->flags & BM_COMBUST_FLAME_FLAG_CONST_CHI) ? 8u : 0u) |
              ((params->flags & BM_COMBUST_FLAME_FLAG_CONST_RHO) ? 16u : 0u) |
              (chi_in.buf ? 32u : 0u) | (flame_stats_out.buf ? 64u : 0u) |
              (need_met ? 128u : 0u);
    fp.dx = (params->flame_mode == BM_COMBUST_FLAME1D_FLAMELET && params->dx == 0.0f)
                ? (1.0f / (float)(N - 1u))
                : params->dx;
    fp.dt = params->dt;
    fp.lef = params->lewis_f == 0.0f ? 1.0f : params->lewis_f;
    fp.leo = params->lewis_o == 0.0f ? 1.0f : params->lewis_o;
    fp.lep = params->lewis_p == 0.0f ? 1.0f : params->lewis_p;

    id<MTLBuffer> b_fi = (__bridge id<MTLBuffer>)yf_in.buf;
    id<MTLBuffer> b_oi = (__bridge id<MTLBuffer>)yo_in.buf;
    id<MTLBuffer> b_pi = (__bridge id<MTLBuffer>)yp_in.buf;
    id<MTLBuffer> b_ti = (__bridge id<MTLBuffer>)t_in.buf;
    id<MTLBuffer> b_cf = (__bridge id<MTLBuffer>)flame_cfg_in.buf;
    id<MTLBuffer> b_ch = chi_in.buf ? (__bridge id<MTLBuffer>)chi_in.buf : b_fi;
    size_t ch_o = chi_in.buf ? chi_in.off : yf_in.off;
    id<MTLBuffer> b_fo = (__bridge id<MTLBuffer>)yf_out.buf;
    id<MTLBuffer> b_oo = (__bridge id<MTLBuffer>)yo_out.buf;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)yp_out.buf;
    id<MTLBuffer> b_to = (__bridge id<MTLBuffer>)t_out.buf;
    id<MTLBuffer> b_st = flame_stats_out.buf ? (__bridge id<MTLBuffer>)flame_stats_out.buf : b_fo;
    size_t st_o = flame_stats_out.buf ? flame_stats_out.off : yf_out.off;
    id<MTLBuffer> st_buf = slot->st_buf;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(CombustStatHost) / 4u));

    if (use_pcr) {
        uint32_t tg = ((N + 31u) & ~31u);
        if (tg < 32u) tg = 32u;
        [enc setComputePipelineState:cache->pso[PSO_FLAME_PCR]];
        [enc setBuffer:b_fi offset:yf_in.off atIndex:0];
        [enc setBuffer:b_oi offset:yo_in.off atIndex:1];
        [enc setBuffer:b_pi offset:yp_in.off atIndex:2];
        [enc setBuffer:b_ti offset:t_in.off atIndex:3];
        [enc setBuffer:b_cf offset:flame_cfg_in.off atIndex:4];
        [enc setBuffer:b_ch offset:ch_o atIndex:5];
        [enc setBuffer:b_fo offset:yf_out.off atIndex:6];
        [enc setBuffer:b_oo offset:yo_out.off atIndex:7];
        [enc setBuffer:b_po offset:yp_out.off atIndex:8];
        [enc setBuffer:b_to offset:t_out.off atIndex:9];
        [enc setBuffer:b_st offset:st_o atIndex:10];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:11];
        [enc setBuffer:st_buf offset:0 atIndex:12];
        [enc setBytes:&fp length:sizeof fp atIndex:13];
        [enc setThreadgroupMemoryLength:(size_t)N * 4u * 16u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(nf, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    } else {
        [enc setComputePipelineState:cache->pso[PSO_FLAME_GEN]];
        [enc setBuffer:b_fi offset:yf_in.off atIndex:0];
        [enc setBuffer:b_oi offset:yo_in.off atIndex:1];
        [enc setBuffer:b_pi offset:yp_in.off atIndex:2];
        [enc setBuffer:b_ti offset:t_in.off atIndex:3];
        [enc setBuffer:b_cf offset:flame_cfg_in.off atIndex:4];
        [enc setBuffer:b_ch offset:ch_o atIndex:5];
        [enc setBuffer:b_fo offset:yf_out.off atIndex:6];
        [enc setBuffer:b_oo offset:yo_out.off atIndex:7];
        [enc setBuffer:b_po offset:yp_out.off atIndex:8];
        [enc setBuffer:b_to offset:t_out.off atIndex:9];
        [enc setBuffer:b_st offset:st_o atIndex:10];
        [enc setBuffer:slot->bufs[1] offset:0 atIndex:11];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:12];
        [enc setBuffer:st_buf offset:0 atIndex:13];
        [enc setBytes:&fp length:sizeof fp atIndex:14];
        [enc dispatchThreadgroups:MTLSizeMake(nf, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    if (need_met) {
        uint32_t rmeta[4] = {nf, params->n_steps, 0u, 0u};
        [enc setComputePipelineState:cache->pso[PSO_REDUCE_BATCH_MET]];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:0];
        [enc setBuffer:st_buf offset:0 atIndex:1];
        [enc setBytes:rmeta length:sizeof rmeta atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }
    enc_write_summary_if_any(enc, cache, st_buf, summary, nf, nf * N);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_combust_flame1d_f32_encode(
    bm_gpu_combust *ctx, void *cb_ptr, bm_combust_buf yf_in,
    bm_combust_buf yo_in, bm_combust_buf yp_in, bm_combust_buf t_in,
    bm_combust_buf flame_cfg_in, bm_combust_buf chi_in, bm_combust_buf yf_out,
    bm_combust_buf yo_out, bm_combust_buf yp_out, bm_combust_buf t_out,
    bm_combust_buf flame_stats_out, bm_combust_buf summary,
    const bm_combust_flame1d_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_flame1d_bufs(
            ctx->dev, yf_in, yo_in, yp_in, t_in, flame_cfg_in, chi_in, yf_out,
            yo_out, yp_out, t_out, flame_stats_out, summary, params, NULL);
        if (st != BM_OK) return st;
        BmCmbScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = flame1d_encode_core(ctx, cb, slot, yf_in, yo_in, yp_in, t_in,
                                 flame_cfg_in, chi_in, yf_out, yo_out, yp_out,
                                 t_out, flame_stats_out, summary, params, 0u,
                                 params->n_flames, summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_combust_flame1d_f32(
    bm_gpu_combust *ctx, bm_combust_buf yf_in, bm_combust_buf yo_in,
    bm_combust_buf yp_in, bm_combust_buf t_in, bm_combust_buf flame_cfg_in,
    bm_combust_buf chi_in, bm_combust_buf yf_out, bm_combust_buf yo_out,
    bm_combust_buf yp_out, bm_combust_buf t_out, bm_combust_buf flame_stats_out,
    const bm_combust_flame1d_params *params, bm_combust_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_combust_buf no_sum = {NULL, 0u};
        bm_status st = validate_flame1d_bufs(
            ctx->dev, yf_in, yo_in, yp_in, t_in, flame_cfg_in, chi_in, yf_out,
            yo_out, yp_out, t_out, flame_stats_out, no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_COMBUST_CPU || ctx->mode == BM_COMBUST_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t nf = params->n_flames, nx = params->n_cells;
        bm_combust_mode eff = ctx->mode;
        if (eff == BM_COMBUST_AUTO) {
            if (any_priv) eff = BM_COMBUST_GPU;
            else if ((uint64_t)nf * nx * params->n_steps < 65536ull) eff = BM_COMBUST_CPU;
            else eff = BM_COMBUST_GPU;
        }
        if (eff == BM_COMBUST_CPU) {
            return bm_cpu_combust_flame1d_f32(
                shared_f32_ro(yf_in), shared_f32_ro(yo_in),
                shared_f32_ro(yp_in), shared_f32_ro(t_in),
                shared_f32_ro(flame_cfg_in), shared_f32_ro(chi_in),
                shared_f32_rw(yf_out), shared_f32_rw(yo_out),
                shared_f32_rw(yp_out), shared_f32_rw(t_out),
                shared_f32_rw(flame_stats_out), params, info);
        }

        uint32_t split = nf;
        int probe = 0;
        uint64_t hkey = cmb_hetero_key(4u, nf, nx, params->n_steps ^ (params->flame_mode << 16));
        if (eff == BM_COMBUST_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_combust_flame1d_f32(
                    shared_f32_ro(yf_in), shared_f32_ro(yo_in),
                    shared_f32_ro(yp_in), shared_f32_ro(t_in),
                    shared_f32_ro(flame_cfg_in), shared_f32_ro(chi_in),
                    shared_f32_rw(yf_out), shared_f32_rw(yo_out),
                    shared_f32_rw(yp_out), shared_f32_rw(t_out),
                    shared_f32_rw(flame_stats_out), params, info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) hetero_record(ctx, hkey, probe, 0u, 0ull, nf, c1 - c0, 0);
                return st;
            } else if (frac < 1.0) {
                cmb_out_stride ostrs[5] = {
                    {yf_out, (uint64_t)nx * 4u},
                    {yo_out, (uint64_t)nx * 4u},
                    {yp_out, (uint64_t)nx * 4u},
                    {t_out, (uint64_t)nx * 4u},
                    {flame_stats_out, flame_stats_out.buf ? 32ull : 0ull},
                };
                uint32_t s = choose_aligned_split_multi(nf, frac, ostrs, 5u);
                if (s > 0u && s < nf) split = s;
            }
        }

        BmCmbScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->pool_lock); return BM_ERR_METAL; }
        st = flame1d_encode_core(ctx, cb, slot, yf_in, yo_in, yp_in, t_in,
                                 flame_cfg_in, chi_in, yf_out, yo_out, yp_out,
                                 t_out, flame_stats_out, no_sum, params, 0u,
                                 split, info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->pool_lock); return st; }

        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t c_ns = 0ull;
        if (split < nf) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_combust_cpu_flame1d_range(
                shared_f32_ro(yf_in), shared_f32_ro(yo_in),
                shared_f32_ro(yp_in), shared_f32_ro(t_in),
                shared_f32_ro(flame_cfg_in), shared_f32_ro(chi_in),
                shared_f32_rw(yf_out), shared_f32_rw(yo_out),
                shared_f32_rw(yp_out), shared_f32_rw(t_out),
                shared_f32_rw(flame_stats_out), params, split, nf,
                info ? &c_tot : NULL, info ? &c_aux : NULL,
                info ? &c_sc : NULL, info ? &c_ss : NULL, info ? &c_pk : NULL);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_done = (split < nf && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0;
        bm_status gst =
            (!waited || cb.status == MTLCommandBufferStatusError)
                ? BM_ERR_METAL
                : flags_to_status(((CombustStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_COMBUST_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, nf - split, c_ns, gpu_done);
            }
            if (info != NULL) {
                CombustStatHost *hs = (CombustStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = nf - split;
                info->iters_used = params->n_steps;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value = (double)hs->aux_val > c_aux ? (double)hs->aux_val : c_aux;
                info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc, c_ss, (size_t)nf * nx);
                info->output_peak = (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return final_st;
    }
}

// ===========================================================================
// PILLAR 5: 1D Reactive Euler Detonation & CJ/ZND (GPU / CPU / HETERO / AUTO)
// ===========================================================================

static bm_status validate_detonation_bufs(
    id<MTLDevice> dev, bm_combust_buf rho_in, bm_combust_buf u_in,
    bm_combust_buf p_in, bm_combust_buf lam_in, bm_combust_buf tube_cfg_in,
    bm_combust_buf rho_out, bm_combust_buf u_out, bm_combust_buf p_out,
    bm_combust_buf lam_out, bm_combust_buf cj_znd_out, bm_combust_buf summary,
    const bm_combust_detonation_params *params, int *any_priv_out)
{
    bm_status st = bm_combust_detonation_params_check(params);
    if (st != BM_OK) return st;
    const size_t nt = params->n_tubes, nx = params->n_cells;
    const size_t nb = nt * nx * 4u;
    id<MTLBuffer> b_ri = (__bridge id<MTLBuffer>)rho_in.buf;
    id<MTLBuffer> b_ui = (__bridge id<MTLBuffer>)u_in.buf;
    id<MTLBuffer> b_pi = (__bridge id<MTLBuffer>)p_in.buf;
    id<MTLBuffer> b_li = (__bridge id<MTLBuffer>)lam_in.buf;
    id<MTLBuffer> b_cf = (__bridge id<MTLBuffer>)tube_cfg_in.buf;
    id<MTLBuffer> b_ro = (__bridge id<MTLBuffer>)rho_out.buf;
    id<MTLBuffer> b_uo = (__bridge id<MTLBuffer>)u_out.buf;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)p_out.buf;
    id<MTLBuffer> b_lo = (__bridge id<MTLBuffer>)lam_out.buf;
    id<MTLBuffer> b_cj = (__bridge id<MTLBuffer>)cj_znd_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_ri, rho_in.off, nb) ||
        !check_range(dev, b_ui, u_in.off, nb) ||
        !check_range(dev, b_pi, p_in.off, nb) ||
        !check_range(dev, b_li, lam_in.off, nb) ||
        !check_range(dev, b_cf, tube_cfg_in.off, nt * BM_COMBUST_DET_CFG_STRIDE * 4u) ||
        !check_range(dev, b_ro, rho_out.off, nb) ||
        !check_range(dev, b_uo, u_out.off, nb) ||
        !check_range(dev, b_po, p_out.off, nb) ||
        !check_range(dev, b_lo, lam_out.off, nb)) {
        return BM_ERR_ARG;
    }
    if (b_cj != nil && !check_range(dev, b_cj, cj_znd_out.off,
                                    nt * BM_COMBUST_DET_CJ_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, CMB_SUM_BYTES)) return BM_ERR_ARG;

    cmb_mtl_range ins[5] = {
        {b_ri, rho_in.off, nb},
        {b_ui, u_in.off, nb},
        {b_pi, p_in.off, nb},
        {b_li, lam_in.off, nb},
        {b_cf, tube_cfg_in.off, nt * BM_COMBUST_DET_CFG_STRIDE * 4u},
    };
    cmb_mtl_range outs[6] = {
        {b_ro, rho_out.off, nb},
        {b_uo, u_out.off, nb},
        {b_po, p_out.off, nb},
        {b_lo, lam_out.off, nb},
        {b_cj, cj_znd_out.off, b_cj ? nt * BM_COMBUST_DET_CJ_STRIDE * 4u : 0u},
        {b_sm, summary.off, b_sm ? CMB_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 5u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf(b_ri) || is_private_buf(b_ui) || is_private_buf(b_pi) ||
            is_private_buf(b_li) || is_private_buf(b_cf) || is_private_buf(b_ro) ||
            is_private_buf(b_uo) || is_private_buf(b_po) || is_private_buf(b_lo) ||
            is_private_buf(b_cj) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status detonation_encode_core(
    bm_gpu_combust *ctx, id<MTLCommandBuffer> cb, BmCmbScratchSlot *slot,
    bm_combust_buf rho_in, bm_combust_buf u_in, bm_combust_buf p_in,
    bm_combust_buf lam_in, bm_combust_buf tube_cfg_in, bm_combust_buf rho_out,
    bm_combust_buf u_out, bm_combust_buf p_out, bm_combust_buf lam_out,
    bm_combust_buf cj_znd_out, bm_combust_buf summary,
    const bm_combust_detonation_params *params, uint32_t t0, uint32_t t1,
    int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmCmbPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_DET_TGSRAM], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_DET_GEN_INIT], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_DET_GEN_BURN], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_DET_GEN_PRIM], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_DET_GEN_STAGE], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_DET_GEN_FIN], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t nt = t1 - t0, N = params->n_cells;
    const int use_sram = (N <= 512u);
    const size_t f4_arr = use_sram ? 64u : (size_t)nt * N * 16u;
    size_t needs[5] = {
        need_met ? (size_t)nt * 5u * 4u : 64u,
        f4_arr,                                  // 1: u0
        f4_arr,                                  // 2: u1
        f4_arr,                                  // 3: p_buf
        use_sram ? 64u : (size_t)nt * 3u * 4u,   // 4: init_tots
    };
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 5u);
    if (sc_st != BM_OK) return sc_st;

    DetP dp;
    memset(&dp, 0, sizeof dp);
    dp.t0 = t0; dp.t1 = t1; dp.nx = N; dp.n_steps = params->n_steps;
    dp.bc_mode = params->bc_mode;
    dp.mask = ((params->flags & BM_COMBUST_DET_FLAG_FIRST_ORDER) ? 1u : 0u) |
              ((params->flags & BM_COMBUST_DET_FLAG_VAN_LEER) ? 2u : 0u) |
              ((params->flags & BM_COMBUST_DET_FLAG_ORDER2_RXN) ? 4u : 0u) |
              (cj_znd_out.buf ? 8u : 0u) | (need_met ? 16u : 0u);
    dp.dx = params->dx;
    dp.dt = params->dt;
    dp.dtdx = params->dt / params->dx;
    dp.dt_h = 0.5f * params->dt;

    id<MTLBuffer> b_ri = (__bridge id<MTLBuffer>)rho_in.buf;
    id<MTLBuffer> b_ui = (__bridge id<MTLBuffer>)u_in.buf;
    id<MTLBuffer> b_pi = (__bridge id<MTLBuffer>)p_in.buf;
    id<MTLBuffer> b_li = (__bridge id<MTLBuffer>)lam_in.buf;
    id<MTLBuffer> b_cf = (__bridge id<MTLBuffer>)tube_cfg_in.buf;
    id<MTLBuffer> b_ro = (__bridge id<MTLBuffer>)rho_out.buf;
    id<MTLBuffer> b_uo = (__bridge id<MTLBuffer>)u_out.buf;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)p_out.buf;
    id<MTLBuffer> b_lo = (__bridge id<MTLBuffer>)lam_out.buf;
    id<MTLBuffer> b_cj = cj_znd_out.buf ? (__bridge id<MTLBuffer>)cj_znd_out.buf : b_ro;
    size_t cj_o = cj_znd_out.buf ? cj_znd_out.off : rho_out.off;
    id<MTLBuffer> st_buf = slot->st_buf;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(CombustStatHost) / 4u));

    if (use_sram) {
        uint32_t tg = ((N + 31u) & ~31u);
        if (tg > 256u) tg = 256u;
        if (tg < 32u) tg = 32u;
        [enc setComputePipelineState:cache->pso[PSO_DET_TGSRAM]];
        [enc setBuffer:b_ri offset:rho_in.off atIndex:0];
        [enc setBuffer:b_ui offset:u_in.off atIndex:1];
        [enc setBuffer:b_pi offset:p_in.off atIndex:2];
        [enc setBuffer:b_li offset:lam_in.off atIndex:3];
        [enc setBuffer:b_cf offset:tube_cfg_in.off atIndex:4];
        [enc setBuffer:b_ro offset:rho_out.off atIndex:5];
        [enc setBuffer:b_uo offset:u_out.off atIndex:6];
        [enc setBuffer:b_po offset:p_out.off atIndex:7];
        [enc setBuffer:b_lo offset:lam_out.off atIndex:8];
        [enc setBuffer:b_cj offset:cj_o atIndex:9];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:10];
        [enc setBuffer:st_buf offset:0 atIndex:11];
        [enc setBytes:&dp length:sizeof dp atIndex:12];
        [enc setThreadgroupMemoryLength:(size_t)(2u * N + 1u) * 16u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    } else {
        [enc setComputePipelineState:cache->pso[PSO_DET_GEN_INIT]];
        [enc setBuffer:b_ri offset:rho_in.off atIndex:0];
        [enc setBuffer:b_ui offset:u_in.off atIndex:1];
        [enc setBuffer:b_pi offset:p_in.off atIndex:2];
        [enc setBuffer:b_li offset:lam_in.off atIndex:3];
        [enc setBuffer:b_cf offset:tube_cfg_in.off atIndex:4];
        [enc setBuffer:slot->bufs[1] offset:0 atIndex:5];
        [enc setBuffer:slot->bufs[4] offset:0 atIndex:6];
        [enc setBuffer:st_buf offset:0 atIndex:7];
        [enc setBytes:&dp length:sizeof dp atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        MTLSize g2 = MTLSizeMake(div_up(N, 256u), nt, 1u);
        MTLSize tg2 = MTLSizeMake(256u, 1u, 1u);
        id<MTLBuffer> u0 = slot->bufs[1], u1 = slot->bufs[2], pb = slot->bufs[3];
        for (uint32_t step = 0u; step < params->n_steps; step++) {
            [enc setComputePipelineState:cache->pso[PSO_DET_GEN_BURN]];
            [enc setBuffer:u0 offset:0 atIndex:0];
            [enc setBuffer:b_cf offset:tube_cfg_in.off atIndex:1];
            [enc setBuffer:st_buf offset:0 atIndex:2];
            [enc setBytes:&dp length:sizeof dp atIndex:3];
            [enc dispatchThreadgroups:g2 threadsPerThreadgroup:tg2];

            // RK2 Stage 1
            [enc setComputePipelineState:cache->pso[PSO_DET_GEN_PRIM]];
            [enc setBuffer:u0 offset:0 atIndex:0];
            [enc setBuffer:b_cf offset:tube_cfg_in.off atIndex:1];
            [enc setBuffer:pb offset:0 atIndex:2];
            [enc setBuffer:st_buf offset:0 atIndex:3];
            [enc setBytes:&dp length:sizeof dp atIndex:4];
            [enc dispatchThreadgroups:g2 threadsPerThreadgroup:tg2];

            dp.stage_mode = 0u;
            [enc setComputePipelineState:cache->pso[PSO_DET_GEN_STAGE]];
            [enc setBuffer:u0 offset:0 atIndex:0];
            [enc setBuffer:u0 offset:0 atIndex:1];
            [enc setBuffer:pb offset:0 atIndex:2];
            [enc setBuffer:b_cf offset:tube_cfg_in.off atIndex:3];
            [enc setBuffer:u1 offset:0 atIndex:4];
            [enc setBuffer:st_buf offset:0 atIndex:5];
            [enc setBytes:&dp length:sizeof dp atIndex:6];
            [enc dispatchThreadgroups:g2 threadsPerThreadgroup:tg2];

            // RK2 Stage 2
            [enc setComputePipelineState:cache->pso[PSO_DET_GEN_PRIM]];
            [enc setBuffer:u1 offset:0 atIndex:0];
            [enc setBuffer:b_cf offset:tube_cfg_in.off atIndex:1];
            [enc setBuffer:pb offset:0 atIndex:2];
            [enc setBuffer:st_buf offset:0 atIndex:3];
            [enc setBytes:&dp length:sizeof dp atIndex:4];
            [enc dispatchThreadgroups:g2 threadsPerThreadgroup:tg2];

            dp.stage_mode = 1u;
            [enc setComputePipelineState:cache->pso[PSO_DET_GEN_STAGE]];
            [enc setBuffer:u1 offset:0 atIndex:0];
            [enc setBuffer:u0 offset:0 atIndex:1];
            [enc setBuffer:pb offset:0 atIndex:2];
            [enc setBuffer:b_cf offset:tube_cfg_in.off atIndex:3];
            [enc setBuffer:u0 offset:0 atIndex:4];
            [enc setBuffer:st_buf offset:0 atIndex:5];
            [enc setBytes:&dp length:sizeof dp atIndex:6];
            [enc dispatchThreadgroups:g2 threadsPerThreadgroup:tg2];

            [enc setComputePipelineState:cache->pso[PSO_DET_GEN_BURN]];
            [enc setBuffer:u0 offset:0 atIndex:0];
            [enc setBuffer:b_cf offset:tube_cfg_in.off atIndex:1];
            [enc setBuffer:st_buf offset:0 atIndex:2];
            [enc setBytes:&dp length:sizeof dp atIndex:3];
            [enc dispatchThreadgroups:g2 threadsPerThreadgroup:tg2];
        }

        [enc setComputePipelineState:cache->pso[PSO_DET_GEN_FIN]];
        [enc setBuffer:u0 offset:0 atIndex:0];
        [enc setBuffer:b_cf offset:tube_cfg_in.off atIndex:1];
        [enc setBuffer:slot->bufs[4] offset:0 atIndex:2];
        [enc setBuffer:b_ro offset:rho_out.off atIndex:3];
        [enc setBuffer:b_uo offset:u_out.off atIndex:4];
        [enc setBuffer:b_po offset:p_out.off atIndex:5];
        [enc setBuffer:b_lo offset:lam_out.off atIndex:6];
        [enc setBuffer:b_cj offset:cj_o atIndex:7];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:8];
        [enc setBuffer:st_buf offset:0 atIndex:9];
        [enc setBytes:&dp length:sizeof dp atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (need_met) {
        uint32_t rmeta[4] = {nt, params->n_steps, 0u, 0u};
        [enc setComputePipelineState:cache->pso[PSO_REDUCE_BATCH_MET]];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:0];
        [enc setBuffer:st_buf offset:0 atIndex:1];
        [enc setBytes:rmeta length:sizeof rmeta atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }
    enc_write_summary_if_any(enc, cache, st_buf, summary, nt, nt * N);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_combust_detonation_f32_encode(
    bm_gpu_combust *ctx, void *cb_ptr, bm_combust_buf rho_in,
    bm_combust_buf u_in, bm_combust_buf p_in, bm_combust_buf lam_in,
    bm_combust_buf tube_cfg_in, bm_combust_buf rho_out, bm_combust_buf u_out,
    bm_combust_buf p_out, bm_combust_buf lam_out, bm_combust_buf cj_znd_out,
    bm_combust_buf summary, const bm_combust_detonation_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_detonation_bufs(
            ctx->dev, rho_in, u_in, p_in, lam_in, tube_cfg_in, rho_out, u_out,
            p_out, lam_out, cj_znd_out, summary, params, NULL);
        if (st != BM_OK) return st;
        BmCmbScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = detonation_encode_core(ctx, cb, slot, rho_in, u_in, p_in, lam_in,
                                    tube_cfg_in, rho_out, u_out, p_out, lam_out,
                                    cj_znd_out, summary, params, 0u,
                                    params->n_tubes, summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_combust_detonation_f32(
    bm_gpu_combust *ctx, bm_combust_buf rho_in, bm_combust_buf u_in,
    bm_combust_buf p_in, bm_combust_buf lam_in, bm_combust_buf tube_cfg_in,
    bm_combust_buf rho_out, bm_combust_buf u_out, bm_combust_buf p_out,
    bm_combust_buf lam_out, bm_combust_buf cj_znd_out,
    const bm_combust_detonation_params *params, bm_combust_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_combust_buf no_sum = {NULL, 0u};
        bm_status st = validate_detonation_bufs(
            ctx->dev, rho_in, u_in, p_in, lam_in, tube_cfg_in, rho_out, u_out,
            p_out, lam_out, cj_znd_out, no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_COMBUST_CPU || ctx->mode == BM_COMBUST_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t nt = params->n_tubes, nx = params->n_cells;
        bm_combust_mode eff = ctx->mode;
        if (eff == BM_COMBUST_AUTO) {
            if (any_priv) eff = BM_COMBUST_GPU;
            else if ((uint64_t)nt * nx * params->n_steps < 131072ull) eff = BM_COMBUST_CPU;
            else eff = BM_COMBUST_GPU;
        }
        if (eff == BM_COMBUST_CPU) {
            return bm_cpu_combust_detonation_f32(
                shared_f32_ro(rho_in), shared_f32_ro(u_in), shared_f32_ro(p_in),
                shared_f32_ro(lam_in), shared_f32_ro(tube_cfg_in),
                shared_f32_rw(rho_out), shared_f32_rw(u_out),
                shared_f32_rw(p_out), shared_f32_rw(lam_out),
                shared_f32_rw(cj_znd_out), params, info);
        }

        uint32_t split = nt;
        int probe = 0;
        uint64_t hkey = cmb_hetero_key(5u, nt, nx, params->n_steps ^ (params->flags << 16));
        if (eff == BM_COMBUST_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_combust_detonation_f32(
                    shared_f32_ro(rho_in), shared_f32_ro(u_in),
                    shared_f32_ro(p_in), shared_f32_ro(lam_in),
                    shared_f32_ro(tube_cfg_in), shared_f32_rw(rho_out),
                    shared_f32_rw(u_out), shared_f32_rw(p_out),
                    shared_f32_rw(lam_out), shared_f32_rw(cj_znd_out), params,
                    info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) hetero_record(ctx, hkey, probe, 0u, 0ull, nt, c1 - c0, 0);
                return st;
            } else if (frac < 1.0) {
                cmb_out_stride ostrs[5] = {
                    {rho_out, (uint64_t)nx * 4u},
                    {u_out, (uint64_t)nx * 4u},
                    {p_out, (uint64_t)nx * 4u},
                    {lam_out, (uint64_t)nx * 4u},
                    {cj_znd_out, cj_znd_out.buf ? 64ull : 0ull},
                };
                uint32_t s = choose_aligned_split_multi(nt, frac, ostrs, 5u);
                if (s > 0u && s < nt) split = s;
            }
        }

        BmCmbScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->pool_lock); return BM_ERR_METAL; }
        st = detonation_encode_core(ctx, cb, slot, rho_in, u_in, p_in, lam_in,
                                    tube_cfg_in, rho_out, u_out, p_out, lam_out,
                                    cj_znd_out, no_sum, params, 0u, split,
                                    info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->pool_lock); return st; }

        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t c_ns = 0ull;
        if (split < nt) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_combust_cpu_detonation_range(
                shared_f32_ro(rho_in), shared_f32_ro(u_in), shared_f32_ro(p_in),
                shared_f32_ro(lam_in), shared_f32_ro(tube_cfg_in),
                shared_f32_rw(rho_out), shared_f32_rw(u_out),
                shared_f32_rw(p_out), shared_f32_rw(lam_out),
                shared_f32_rw(cj_znd_out), params, split, nt,
                info ? &c_tot : NULL, info ? &c_aux : NULL,
                info ? &c_sc : NULL, info ? &c_ss : NULL, info ? &c_pk : NULL);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_done = (split < nt && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0;
        bm_status gst =
            (!waited || cb.status == MTLCommandBufferStatusError)
                ? BM_ERR_METAL
                : flags_to_status(((CombustStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_COMBUST_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, nt - split, c_ns, gpu_done);
            }
            if (info != NULL) {
                CombustStatHost *hs = (CombustStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = nt - split;
                info->iters_used = params->n_steps;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value = (double)hs->aux_val > c_aux ? (double)hs->aux_val : c_aux;
                info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc, c_ss, (size_t)nt * nx);
                info->output_peak = (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return final_st;
    }
}

// ===========================================================================
// PILLAR 6: Evaporating Fuel Spray & MOMIC Soot (GPU / CPU / HETERO / AUTO)
// ===========================================================================

static bm_status validate_spray_bufs(
    id<MTLDevice> dev, bm_combust_buf drop_in, bm_combust_buf gas_in,
    bm_combust_buf soot_in, bm_combust_buf drop_out, bm_combust_buf soot_out,
    bm_combust_buf summary, const bm_combust_spray_params *params,
    int *any_priv_out)
{
    bm_status st = bm_combust_spray_params_check(params);
    if (st != BM_OK) return st;
    if (soot_out.buf != NULL && soot_in.buf == NULL) return BM_ERR_ARG;
    const size_t nd = params->n_drops;
    id<MTLBuffer> b_di = (__bridge id<MTLBuffer>)drop_in.buf;
    id<MTLBuffer> b_gi = (__bridge id<MTLBuffer>)gas_in.buf;
    id<MTLBuffer> b_si = (__bridge id<MTLBuffer>)soot_in.buf;
    id<MTLBuffer> b_do = (__bridge id<MTLBuffer>)drop_out.buf;
    id<MTLBuffer> b_so = (__bridge id<MTLBuffer>)soot_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_di, drop_in.off, nd * 8u * 4u) ||
        !check_range(dev, b_gi, gas_in.off, nd * 8u * 4u) ||
        !check_range(dev, b_do, drop_out.off, nd * 8u * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_si != nil && !check_range(dev, b_si, soot_in.off, nd * 4u * 4u)) return BM_ERR_ARG;
    if (b_so != nil && !check_range(dev, b_so, soot_out.off, nd * 4u * 4u)) return BM_ERR_ARG;
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, CMB_SUM_BYTES)) return BM_ERR_ARG;

    cmb_mtl_range ins[3] = {
        {b_di, drop_in.off, nd * 8u * 4u},
        {b_gi, gas_in.off, nd * 8u * 4u},
        {b_si, soot_in.off, b_si ? nd * 4u * 4u : 0u},
    };
    cmb_mtl_range outs[3] = {
        {b_do, drop_out.off, nd * 8u * 4u},
        {b_so, soot_out.off, b_so ? nd * 4u * 4u : 0u},
        {b_sm, summary.off, b_sm ? CMB_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf(b_di) || is_private_buf(b_gi) || is_private_buf(b_si) ||
            is_private_buf(b_do) || is_private_buf(b_so) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status spray_encode_core(
    bm_gpu_combust *ctx, id<MTLCommandBuffer> cb, BmCmbScratchSlot *slot,
    bm_combust_buf drop_in, bm_combust_buf gas_in, bm_combust_buf soot_in,
    bm_combust_buf drop_out, bm_combust_buf soot_out, bm_combust_buf summary,
    const bm_combust_spray_params *params, uint32_t d0, uint32_t d1,
    int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmCmbPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_SPRAY_EVAL], 128u) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t cnt = d1 - d0;
    size_t needs[1] = {need_met ? (size_t)cnt * 5u * 4u : 64u};
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 1u);
    if (sc_st != BM_OK) return sc_st;

    SprayP sp;
    memset(&sp, 0, sizeof sp);
    sp.d0 = d0; sp.d1 = d1; sp.n_steps = params->n_steps;
    sp.mask = ((params->flags & BM_COMBUST_SPRAY_FLAG_STOKES) ? 1u : 0u) |
              ((params->flags & BM_COMBUST_SPRAY_FLAG_ISOTHERMAL) ? 2u : 0u) |
              ((params->flags & BM_COMBUST_SPRAY_FLAG_NO_EVAP) ? 4u : 0u) |
              (soot_in.buf ? 8u : 0u) | (soot_out.buf ? 16u : 0u) |
              (need_met ? 32u : 0u);
    sp.dt = params->dt;
    sp.rho_l = params->rho_l;
    sp.cp_l = params->cp_l;
    sp.lv_heat = params->lv_heat;
    sp.t_boil = params->t_boil;
    sp.p_ref = params->p_ref == 0.0f ? 101325.0f : params->p_ref;
    sp.w_vap = params->w_vap;
    sp.w_gas = params->w_gas;
    sp.cp_vap = params->cp_vap;
    sp.cp_gas = params->cp_gas;
    sp.k_gas = params->k_gas;
    sp.schmidt = params->schmidt;
    sp.prandtl = params->prandtl;
    sp.beta_coag = params->beta_coag;
    sp.k_nuc = params->k_nuc;
    sp.m_nuc = params->m_nuc;
    sp.k_sg = params->k_sg;
    sp.k_ox = params->k_ox;
    sp.cc_coeff = (params->lv_heat * params->w_vap) / 8.3144626f;
    sp.sc_cbrt = cbrtf(params->schmidt);
    sp.pr_cbrt = cbrtf(params->prandtl);
    sp.phi_base = (params->cp_vap / params->cp_gas) * (params->prandtl / params->schmidt);
    sp.pi_rho_6 = (3.1415926536f / 6.0f) * params->rho_l;

    id<MTLBuffer> b_di = (__bridge id<MTLBuffer>)drop_in.buf;
    id<MTLBuffer> b_gi = (__bridge id<MTLBuffer>)gas_in.buf;
    id<MTLBuffer> b_si = soot_in.buf ? (__bridge id<MTLBuffer>)soot_in.buf : b_di;
    size_t si_o = soot_in.buf ? soot_in.off : drop_in.off;
    id<MTLBuffer> b_do = (__bridge id<MTLBuffer>)drop_out.buf;
    id<MTLBuffer> b_so = soot_out.buf ? (__bridge id<MTLBuffer>)soot_out.buf : b_do;
    size_t so_o = soot_out.buf ? soot_out.off : drop_out.off;
    id<MTLBuffer> st_buf = slot->st_buf;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(CombustStatHost) / 4u));

    [enc setComputePipelineState:cache->pso[PSO_SPRAY_EVAL]];
    [enc setBuffer:b_di offset:drop_in.off atIndex:0];
    [enc setBuffer:b_gi offset:gas_in.off atIndex:1];
    [enc setBuffer:b_si offset:si_o atIndex:2];
    [enc setBuffer:b_do offset:drop_out.off atIndex:3];
    [enc setBuffer:b_so offset:so_o atIndex:4];
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:5];
    [enc setBuffer:st_buf offset:0 atIndex:6];
    [enc setBytes:&sp length:sizeof sp atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt, 128u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (need_met) {
        uint32_t rmeta[4] = {cnt, params->n_steps, 0u, 0u};
        [enc setComputePipelineState:cache->pso[PSO_REDUCE_BATCH_MET]];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:0];
        [enc setBuffer:st_buf offset:0 atIndex:1];
        [enc setBytes:rmeta length:sizeof rmeta atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }
    enc_write_summary_if_any(enc, cache, st_buf, summary, cnt, cnt);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_combust_spray_f32_encode(
    bm_gpu_combust *ctx, void *cb_ptr, bm_combust_buf drop_in,
    bm_combust_buf gas_in, bm_combust_buf soot_in, bm_combust_buf drop_out,
    bm_combust_buf soot_out, bm_combust_buf summary,
    const bm_combust_spray_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_spray_bufs(ctx->dev, drop_in, gas_in, soot_in,
                                           drop_out, soot_out, summary, params,
                                           NULL);
        if (st != BM_OK) return st;
        BmCmbScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = spray_encode_core(ctx, cb, slot, drop_in, gas_in, soot_in,
                               drop_out, soot_out, summary, params, 0u,
                               params->n_drops, summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_combust_spray_f32(bm_gpu_combust *ctx, bm_combust_buf drop_in,
                                   bm_combust_buf gas_in,
                                   bm_combust_buf soot_in,
                                   bm_combust_buf drop_out,
                                   bm_combust_buf soot_out,
                                   const bm_combust_spray_params *params,
                                   bm_combust_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_combust_buf no_sum = {NULL, 0u};
        bm_status st = validate_spray_bufs(ctx->dev, drop_in, gas_in, soot_in,
                                           drop_out, soot_out, no_sum, params,
                                           &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_COMBUST_CPU || ctx->mode == BM_COMBUST_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t nd = params->n_drops;
        bm_combust_mode eff = ctx->mode;
        if (eff == BM_COMBUST_AUTO) {
            if (any_priv) eff = BM_COMBUST_GPU;
            else if ((uint64_t)nd * params->n_steps < 131072ull) eff = BM_COMBUST_CPU;
            else eff = BM_COMBUST_HETERO;
        }
        if (eff == BM_COMBUST_CPU) {
            return bm_cpu_combust_spray_f32(
                shared_f32_ro(drop_in), shared_f32_ro(gas_in),
                shared_f32_ro(soot_in), shared_f32_rw(drop_out),
                shared_f32_rw(soot_out), params, info);
        }

        uint32_t split = nd;
        int probe = 0;
        uint64_t hkey = cmb_hetero_key(6u, nd, params->n_steps,
                                       params->flags | (soot_in.buf ? 0x100u : 0u));
        if (eff == BM_COMBUST_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_combust_spray_f32(
                    shared_f32_ro(drop_in), shared_f32_ro(gas_in),
                    shared_f32_ro(soot_in), shared_f32_rw(drop_out),
                    shared_f32_rw(soot_out), params, info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) hetero_record(ctx, hkey, probe, 0u, 0ull, nd, c1 - c0, 0);
                return st;
            } else if (frac < 1.0) {
                cmb_out_stride ostrs[2] = {
                    {drop_out, 32ull},
                    {soot_out, soot_out.buf ? 16ull : 0ull},
                };
                uint32_t s = choose_aligned_split_multi(nd, frac, ostrs, 2u);
                if (s > 0u && s < nd) split = s;
            }
        }

        BmCmbScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->pool_lock); return BM_ERR_METAL; }
        st = spray_encode_core(ctx, cb, slot, drop_in, gas_in, soot_in,
                               drop_out, soot_out, no_sum, params, 0u, split,
                               info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->pool_lock); return st; }

        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t c_ns = 0ull;
        if (split < nd) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_combust_cpu_spray_range(
                shared_f32_ro(drop_in), shared_f32_ro(gas_in),
                shared_f32_ro(soot_in), shared_f32_rw(drop_out),
                shared_f32_rw(soot_out), params, split, nd,
                info ? &c_tot : NULL, info ? &c_aux : NULL,
                info ? &c_sc : NULL, info ? &c_ss : NULL, info ? &c_pk : NULL);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_done = (split < nd && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0;
        bm_status gst =
            (!waited || cb.status == MTLCommandBufferStatusError)
                ? BM_ERR_METAL
                : flags_to_status(((CombustStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_COMBUST_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, nd - split, c_ns, gpu_done);
            }
            if (info != NULL) {
                CombustStatHost *hs = (CombustStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = nd - split;
                info->iters_used = params->n_steps;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value = (double)hs->aux_val > c_aux ? (double)hs->aux_val : c_aux;
                info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc, c_ss, nd);
                info->output_peak = (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return final_st;
    }
}
