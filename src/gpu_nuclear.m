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

#include <baremetal/nuclear.h>
#include <baremetal/timing.h>

#define NUC_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU helpers from src/cpu_nuclear.c
NUC_HIDDEN uint32_t bm_nuclear_pcores(void);
NUC_HIDDEN bm_status bm_nuclear_cpu_deplete_range(
    const float *n0_in, const float *a_in, const float *a_xs_in,
    const float *flux_in, float *n_out, float *total_atoms_out,
    const bm_nuclear_deplete_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *ssq_sc_out, double *ssq_ss_out, double *peak_out);
NUC_HIDDEN bm_status bm_nuclear_cpu_kinetics_range(
    const float *y0_in, const float *beta_in, const float *lambda_in,
    const float *rho_in, const float *rho_tab_in, float *y_out,
    float *peak_n_out, float *energy_out, float *trace_n_out,
    const bm_nuclear_kinetics_params *params, uint32_t b0, uint32_t b1,
    double *n_sum_out, double *e_sum_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out);
NUC_HIDDEN bm_status bm_nuclear_cpu_subchannel_range(
    const float *q_lin_in, const float *chan_in, float *h_out, float *p_out,
    float *void_out, float *t_fuel_out, float *dnbr_out, float *feedback_out,
    float *chan_summary_out, const bm_nuclear_subchannel_params *params,
    uint32_t b0, uint32_t b1, double *h_exit_sum_out, double *min_dnbr_out,
    double *ssq_sc_out, double *ssq_ss_out, double *peak_out);
NUC_HIDDEN bm_status bm_nuclear_cpu_pert_range(
    const float *d_in, const float *chi_in, const float *phi_adj,
    const float *phi_fwd, const float *d_sr, const float *d_nsf,
    const float *d_diff, const float *d_scat, float *drho_out,
    const bm_nuclear_adjoint_params *params, double k0, double denom,
    uint32_t p_beg, uint32_t p_end);

#define NUC_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define NUC_POOL_KEEP 8u
#define NUC_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define NUC_SUM_BYTES ((size_t)BM_NUCLEAR_SUMMARY_WORDS * sizeof(uint32_t))
#define NUC_ST_NONFINITE 1u
#define NUC_ST_RANGE 2u

#define NUC_HETERO_CAL_CALLS 3u
#define NUC_HETERO_WINDOW 64u
#define NUC_HETERO_ALONE_TICK 32u
#define NUC_HETERO_MIN_FRAC 0.05
#define NUC_HETERO_MAX_FRAC 0.97
#define NUC_HETERO_HYSTERESIS 0.02
#define NUC_HETERO_RATE_ALPHA 0.50
#define NUC_HETERO_SNAP_RATIO 1.25
#define NUC_HETERO_OH_CAP_NS 80000ull

#define NUC_PI 3.14159265358979323846264338327950288
#define NUC_TWO_PI 6.28318530717958647692528676655900577
#define NUC_FOUR_PI 12.5663706143591729538505735331180115

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_nuclear_mode m)
{
    return m >= BM_NUCLEAR_AUTO && m <= BM_NUCLEAR_HETERO;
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

typedef struct nuc_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} nuc_mtl_range;

static inline int mtl_ranges_overlap(nuc_mtl_range a, nuc_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const nuc_mtl_range *outs, size_t n_outs,
                              const nuc_mtl_range *ins, size_t n_ins)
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
    if ((f & NUC_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & NUC_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline void merge_ssq_host(double sc0, double ss0, double sc1,
                                  double ss1, double *sc_out, double *ss_out)
{
    if (sc1 == 0.0) {
        *sc_out = sc0;
        *ss_out = ss0;
        return;
    }
    if (sc0 == 0.0) {
        *sc_out = sc1;
        *ss_out = ss1;
        return;
    }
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

static void host_rms_peak_f32(const float *a, size_t n, double *sc_out,
                              double *ss_out, double *pk_out)
{
    double sc = 0.0, ss = 0.0, pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double v = (double)a[i];
        double av = fabs(v);
        if (av > pk) pk = av;
        if (av == 0.0 || !isfinite(av)) continue;
        if (sc == 0.0) {
            sc = av;
            ss = 1.0;
        } else if (av > sc) {
            double r = sc / av;
            ss = ss * r * r + 1.0;
            sc = av;
        } else {
            double r = av / sc;
            ss += r * r;
        }
    }
    *sc_out = sc;
    *ss_out = ss;
    *pk_out = pk;
}

static void host_rms_peak_stride5_f32(const float *a, size_t n, double *sc_out,
                                      double *ss_out, double *pk_out)
{
    double sc = 0.0, ss = 0.0, pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double v = (double)a[i * 5u];
        double av = fabs(v);
        if (av > pk) pk = av;
        if (av == 0.0 || !isfinite(av)) continue;
        if (sc == 0.0) {
            sc = av;
            ss = 1.0;
        } else if (av > sc) {
            double r = sc / av;
            ss = ss * r * r + 1.0;
            sc = av;
        } else {
            double r = av / sc;
            ss += r * r;
        }
    }
    *sc_out = sc;
    *ss_out = ss;
    *pk_out = pk;
}

// ---------------------------------------------------------------------------
// Shared Host/Device Parameter & Status Structs
// ---------------------------------------------------------------------------

typedef struct NucStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t aux_count;
    uint32_t converged;
    float total_val;
    float aux_val;
    float ssq_sc;
    float ssq_ss;
    float peak_val;
    float keff;
    float sf_sum;
    float inv_denom;
    float inv_k0;
    float pad0;
    float pad1;
    float pad2;
} NucStatHost;

typedef struct NucDiffP {
    uint32_t nx, ny, nz, G;
    uint32_t mask, is_adj, fixed_iters, max_outer;
    // mask bits: 1=has_ss, 2=has_phi_init, 4=has_power_out, 8=has_res_out,
    //            16=has_chi_d, 32=has_inv_v, 64=has_phi_fwd, 128=want_diag
    uint32_t bc[6];
    uint32_t c_nx, c_ny;
    uint32_t c_nz, c_shift;
    float dx, dy, dz, omega;
    float albedo[6];
    float wielandt, tol, keff_fwd, beta_phys;
} NucDiffP;

typedef struct NucMgStepP {
    uint32_t nx, ny, nz, g;
    uint32_t c_nx, c_ny, c_nz, color;
    uint32_t sweeps, G, is_adj, op_off;
    float omega, pad0, pad1, pad2;
} NucMgStepP;

typedef struct NucDepP {
    uint32_t b_start, b_end, M, mode;
    uint32_t mask, n_tgs, pad0, pad1;
    // mask bits: 1=clamp_nonneg, 2=has_tot_out, 4=want_diag
    float dt, pad2, pad3, pad4;
} NucDepP;

typedef struct NucKinP {
    uint32_t b_start, b_end, n_steps, mask;
    // mask bits: 1=init_equil, 2=has_rho_tab, 4=has_peak, 8=has_energy,
    //            16=has_trace, 32=want_diag
    float dt, inv_lam, aD, kap;
    float kap_m, hc_m, t_ref, sq_t0;
    float gam, hs0, w1, w0;
    float h2, pad0, pad1, pad2;
} NucKinP;

typedef struct NucNemP {
    uint32_t nx, ny, nz, mask;
    // mask bits: 1=has_s21, 2=has_adf, 4=has_jx, 8=has_jy, 16=has_jz,
    //            32=has_power, 64=fixed_iters, 128=want_diag
    uint32_t bc[6];
    uint32_t g, color;
    uint32_t axis, cyc_idx;
    float hx, hy, hz, omega;
    float albedo[6];
    float chi1, chi2, tol, od_scale;
} NucNemP;

typedef struct NucSubP {
    uint32_t b_start, b_end, nz, mask;
    // mask bits: 1=has_dnbr, 2=has_fb, 4=has_sum, 8=want_diag
    float dz, a_flow, d_hyd, r_fuel;
    float t_gap, t_clad, h_f, h_fg;
    float inv_h_fg, t_sat, inv_cp, rho_f;
    float rho_g, inv_rhof, inv_rhog, rho_rat_m1;
    float mu_f, mu_rat_m1, beta_l, c0_drift;
    float v_gj, rough_term, grav, kf_t;
    float tf_ref, sq_tf_ref, rho_ref, aD;
    float aM, inv_2pi_rco, clad_res, gap_res;
    float inv_4pi_kf0, kl_dh, pr04, f4_w3;
    float dz_over_dh, pad0, pad1, pad2;
} NucSubP;

typedef struct NucPertP {
    uint32_t nx, ny, nz, G;
    uint32_t p_start, p_end, n_blks, mask;
    // mask bits: 1=has_dsr, 2=has_dnsf, 4=has_ddiff, 8=has_dscat
    uint32_t bc[6];
    uint32_t pad0, pad1;
    float dx, dy, dz, pad2;
    float albedo[6];
    float pad3, pad4;
} NucPertP;

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 1:
// Common df2, Atomics, Status, Summary & Pillars 1 & 6 (3D Diffusion / Adjoint)
// ---------------------------------------------------------------------------

static NSString *nuclear_metal_source_part1(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint ST_NONFINITE = 1u;\n"
        "constant uint ST_RANGE     = 2u;\n"
        "\n"
        "struct NuclearStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint aux_count;\n"
        "    uint converged;\n"
        "    float total_val;\n"
        "    float aux_val;\n"
        "    float ssq_sc;\n"
        "    float ssq_ss;\n"
        "    float peak_val;\n"
        "    float keff;\n"
        "    float sf_sum;\n"
        "    float inv_denom;\n"
        "    float inv_k0;\n"
        "    float pad0;\n"
        "    float pad1;\n"
        "    float pad2;\n"
        "};\n"
        "\n"
        "struct NucDiffP {\n"
        "    uint nx, ny, nz, G;\n"
        "    uint mask, is_adj, fixed_iters, max_outer;\n"
        "    uint bc[6];\n"
        "    uint c_nx, c_ny;\n"
        "    uint c_nz, c_shift;\n"
        "    float dx, dy, dz, omega;\n"
        "    float albedo[6];\n"
        "    float wielandt, tol, keff_fwd, beta_phys;\n"
        "};\n"
        "\n"
        "struct NucMgStepP {\n"
        "    uint nx, ny, nz, g;\n"
        "    uint c_nx, c_ny, c_nz, color;\n"
        "    uint sweeps, G, is_adj, op_off;\n"
        "    float omega, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "struct NucDepP {\n"
        "    uint b_start, b_end, M, mode;\n"
        "    uint mask, n_tgs, pad0, pad1;\n"
        "    float dt, pad2, pad3, pad4;\n"
        "};\n"
        "\n"
        "struct NucKinP {\n"
        "    uint b_start, b_end, n_steps, mask;\n"
        "    float dt, inv_lam, aD, kap;\n"
        "    float kap_m, hc_m, t_ref, sq_t0;\n"
        "    float gam, hs0, w1, w0;\n"
        "    float h2, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "struct NucNemP {\n"
        "    uint nx, ny, nz, mask;\n"
        "    uint bc[6];\n"
        "    uint g, color;\n"
        "    uint axis, cyc_idx;\n"
        "    float hx, hy, hz, omega;\n"
        "    float albedo[6];\n"
        "    float chi1, chi2, tol, od_scale;\n"
        "};\n"
        "\n"
        "struct NucSubP {\n"
        "    uint b_start, b_end, nz, mask;\n"
        "    float dz, a_flow, d_hyd, r_fuel;\n"
        "    float t_gap, t_clad, h_f, h_fg;\n"
        "    float inv_h_fg, t_sat, inv_cp, rho_f;\n"
        "    float rho_g, inv_rhof, inv_rhog, rho_rat_m1;\n"
        "    float mu_f, mu_rat_m1, beta_l, c0_drift;\n"
        "    float v_gj, rough_term, grav, kf_t;\n"
        "    float tf_ref, sq_tf_ref, rho_ref, aD;\n"
        "    float aM, inv_2pi_rco, clad_res, gap_res;\n"
        "    float inv_4pi_kf0, kl_dh, pr04, f4_w3;\n"
        "    float dz_over_dh, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "struct NucPertP {\n"
        "    uint nx, ny, nz, G;\n"
        "    uint p_start, p_end, n_blks, mask;\n"
        "    uint bc[6];\n"
        "    uint pad0, pad1;\n"
        "    float dx, dy, dz, pad2;\n"
        "    float albedo[6];\n"
        "    float pad3, pad4;\n"
        "};\n"
        "\n"
        "inline void set_st(device NuclearStat *st, uint bits) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bits, memory_order_relaxed);\n"
        "}\n"
        "inline bool st_failed(device NuclearStat *st) {\n"
        "    return (atomic_load_explicit(&st->status_flags, memory_order_relaxed) &\n"
        "            (ST_NONFINITE | ST_RANGE)) != 0u;\n"
        "}\n"
        "inline void max_it(device NuclearStat *st, uint v) {\n"
        "    atomic_fetch_max_explicit(&st->max_iters, v, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// Double-float (48-bit significand) arithmetic under MTLMathModeSafe.\n"
        "struct df2 { float hi; float lo; };\n"
        "inline df2 df_make(float a) { return df2{a, 0.0f}; }\n"
        "inline df2 df_make2(float h, float l) { return df2{h, l}; }\n"
        "inline df2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float bb = s - a;\n"
        "    float e = (a - (s - bb)) + (b - bb);\n"
        "    return df2{s, e};\n"
        "}\n"
        "inline df2 df_quick_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float e = b - (s - a);\n"
        "    return df2{s, e};\n"
        "}\n"
        "inline df2 df_two_prod(float a, float b) {\n"
        "    float p = a * b;\n"
        "    float e = fma(a, b, -p);\n"
        "    return df2{p, e};\n"
        "}\n"
        "inline df2 df_add(df2 a, df2 b) {\n"
        "    df2 s = df_two_sum(a.hi, b.hi);\n"
        "    df2 t = df_two_sum(a.lo, b.lo);\n"
        "    s.lo += t.hi;\n"
        "    s = df_quick_two_sum(s.hi, s.lo);\n"
        "    s.lo += t.lo;\n"
        "    return df_quick_two_sum(s.hi, s.lo);\n"
        "}\n"
        "inline df2 df_sub(df2 a, df2 b) { return df_add(a, df2{-b.hi, -b.lo}); }\n"
        "inline df2 df_mul(df2 a, df2 b) {\n"
        "    df2 p = df_two_prod(a.hi, b.hi);\n"
        "    p.lo = fma(a.hi, b.lo, fma(a.lo, b.hi, p.lo));\n"
        "    return df_quick_two_sum(p.hi, p.lo);\n"
        "}\n"
        "inline df2 df_mulf(df2 a, float b) {\n"
        "    df2 p = df_two_prod(a.hi, b);\n"
        "    p.lo = fma(a.lo, b, p.lo);\n"
        "    return df_quick_two_sum(p.hi, p.lo);\n"
        "}\n"
        "inline float df_val(df2 a) { return a.hi + a.lo; }\n"
        "\n"
        "inline float harm_mean(float a, float b) {\n"
        "    if (a <= b) { float r = a / b; return a / (0.5f + 0.5f * r); }\n"
        "    float r = b / a; return b / (0.5f + 0.5f * r);\n"
        "}\n"
        "inline float bc_gamma(uint bc, float alb) {\n"
        "    if (bc == 1u) return 0.0f;\n"
        "    if (bc == 2u) return 0.5f;\n"
        "    if (bc == 3u) return 0.5f * (1.0f - alb) / (1.0f + alb);\n"
        "    return -1.0f;\n"
        "}\n"
        "inline float bc_leak_coeff(float dv, float h, uint bc, float alb) {\n"
        "    if (bc == 1u) return 0.0f;\n"
        "    if (bc == 0u) return (2.0f * dv) / (h * h);\n"
        "    float g = bc_gamma(bc, alb);\n"
        "    if (g <= 0.0f) return 0.0f;\n"
        "    float term = (1.0f / g) + (0.5f * h) / dv;\n"
        "    return (1.0f / h) / term;\n"
        "}\n"
        "inline float cmfd_base_bdry(float dv, float h, uint bc, float alb) {\n"
        "    if (bc == 1u) return 0.0f;\n"
        "    if (bc == 0u) return (2.0f * dv) / h;\n"
        "    float g = bc_gamma(bc, alb);\n"
        "    if (g <= 0.0f) return 0.0f;\n"
        "    return 1.0f / (1.0f / g + (0.5f * h) / dv);\n"
        "}\n"
        "inline float cmfd_dtilde(float dL, float dR, float fL, float fR, float h) {\n"
        "    float dm = dL > dR ? dL : dR;\n"
        "    float rL = dL / dm, rR = dR / dm;\n"
        "    return (2.0f * rL * dR) / (h * (rL * fR + rR * fL));\n"
        "}\n"
        "inline float bc_dleak_dD(float dv, float h, uint bc, float alb) {\n"
        "    if (bc == 1u) return 0.0f;\n"
        "    if (bc == 0u) return 2.0f / (h * h);\n"
        "    float g = bc_gamma(bc, alb);\n"
        "    if (g <= 0.0f) return 0.0f;\n"
        "    float b = 0.5f * h * g;\n"
        "    float m = max(dv, b);\n"
        "    float u = (g / m) / ((dv / m) + (b / m));\n"
        "    return 0.5f * u * u;\n"
        "}\n"
        "\n"
        "kernel void nuc_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                         constant uint &count [[buffer(1)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < count) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void nuc_summary_f32(\n"
        "    device const float *arr [[buffer(0)]],\n"
        "    device NuclearStat *st [[buffer(1)]],\n"
        "    device uint *summary [[buffer(2)]],\n"
        "    constant uint4 &cfg [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    // cfg = (count, stride, item_count, write_summary)\n"
        "    uint n = cfg.x, stride = cfg.y;\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float pk = 0.0f;\n"
        "    float sc = 0.0f, ss = 0.0f, mn = 1e30f;\n"
        "    uint lbad = 0u;\n"
        "    df2 tot = df_make(0.0f);\n"
        "    if ((fl & (ST_NONFINITE | ST_RANGE)) == 0u && n > 0u) {\n"
        "        for (uint i = tid; i < n; i += 256u) {\n"
        "            float v = arr[ulong(i) * stride];\n"
        "            if (!isfinite(v)) { lbad = ST_RANGE; set_st(st, ST_RANGE); break; }\n"
        "            tot = df_add(tot, df_make(v));\n"
        "            if (v < mn) mn = v;\n"
        "            float av = fabs(v);\n"
        "            if (av > pk) pk = av;\n"
        "            if (av > 0.0f) {\n"
        "                if (sc == 0.0f) { sc = av; ss = 1.0f; }\n"
        "                else if (av > sc) { float r = sc / av; ss = ss * r * r + 1.0f; sc = av; }\n"
        "                else { float r = av / sc; ss += r * r; }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float sm_sc[256], sm_ss[256], sm_pk[256], sm_mn[256];\n"
        "    threadgroup df2 sm_tot[256];\n"
        "    threadgroup uint sm_bad[256];\n"
        "    sm_sc[tid] = sc; sm_ss[tid] = ss; sm_pk[tid] = pk; sm_mn[tid] = mn; sm_tot[tid] = tot; sm_bad[tid] = lbad;\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            float s0 = sm_sc[tid], q0 = sm_ss[tid];\n"
        "            float s1 = sm_sc[tid + off], q1 = sm_ss[tid + off];\n"
        "            if (s1 > 0.0f) {\n"
        "                if (s0 == 0.0f) { s0 = s1; q0 = q1; }\n"
        "                else if (s0 >= s1) { float r = s1 / s0; q0 += q1 * r * r; }\n"
        "                else { float r = s0 / s1; q0 = q1 + q0 * r * r; s0 = s1; }\n"
        "            }\n"
        "            sm_sc[tid] = s0; sm_ss[tid] = q0;\n"
        "            float p1 = sm_pk[tid + off];\n"
        "            if (p1 > sm_pk[tid]) sm_pk[tid] = p1;\n"
        "            float m1 = sm_mn[tid + off];\n"
        "            if (m1 < sm_mn[tid]) sm_mn[tid] = m1;\n"
        "            sm_tot[tid] = df_add(sm_tot[tid], sm_tot[tid + off]);\n"
        "            sm_bad[tid] |= sm_bad[tid + off];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (sm_bad[0] != 0u) set_st(st, sm_bad[0]);\n"
        "        fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed) | sm_bad[0];\n"
        "        if ((cfg.w & 16u) == 0u) {\n"
        "            st->ssq_sc = sm_sc[0];\n"
        "            st->ssq_ss = sm_ss[0];\n"
        "            st->peak_val = sm_pk[0];\n"
        "        }\n"
        "        if ((cfg.w & 2u) != 0u) st->total_val = df_val(sm_tot[0]);\n"
        "        if ((cfg.w & 4u) != 0u) st->aux_val = df_val(sm_tot[0]);\n"
        "        if ((cfg.w & 8u) != 0u) st->aux_val = sm_mn[0];\n"
        "        if ((cfg.w & 1u) != 0u) {\n"
        "            float rms = (n > 0u && sm_sc[0] > 0.0f) ? (sm_sc[0] * sqrt(sm_ss[0] / float(n))) : 0.0f;\n"
        "            float code = (fl & ST_NONFINITE) != 0u ? 1.0f : ((fl & ST_RANGE) != 0u ? 2.0f : 0.0f);\n"
        "            summary[0] = as_type<uint>(st->total_val);\n"
        "            summary[1] = as_type<uint>(rms);\n"
        "            summary[2] = as_type<uint>(sm_pk[0]);\n"
        "            summary[3] = as_type<uint>(code);\n"
        "            summary[4] = cfg.z;\n"
        "            summary[5] = fl;\n"
        "            summary[6] = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
        "            summary[7] = atomic_load_explicit(&st->aux_count, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 1 & 6: 3D Multi-Group Diffusion & Adjoint Eigenvalue Kernels\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "kernel void nuc_diff_val_globals(\n"
        "    device const float *chi_in [[buffer(0)]],\n"
        "    device const float *chi_d_in [[buffer(1)]],\n"
        "    device const float *inv_v_in [[buffer(2)]],\n"
        "    device const float *nsf_in [[buffer(3)]],\n"
        "    device const float *ss_in [[buffer(4)]],\n"
        "    device const float *phi_init [[buffer(5)]],\n"
        "    device const float *phi_fwd [[buffer(6)]],\n"
        "    device NuclearStat *st [[buffer(7)]],\n"
        "    constant NucDiffP &P [[buffer(8)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint G = P.G, nc = P.nx * P.ny * P.nz, gnc = G * nc;\n"
        "    uint fl = 0u;\n"
        "    if (tid == 0u) {\n"
        "        float csum = 0.0f;\n"
        "        for (uint g = 0u; g < G; g++) {\n"
        "            float cv = chi_in[g];\n"
        "            if (!isfinite(cv)) fl |= ST_NONFINITE;\n"
        "            else if (cv < 0.0f) fl |= ST_RANGE;\n"
        "            else csum += cv;\n"
        "        }\n"
        "        if ((fl & ST_NONFINITE) == 0u && (!(csum > 0.0f) || !isfinite(csum))) fl |= ST_RANGE;\n"
        "        if ((P.mask & 16u) != 0u) {\n"
        "            for (uint g = 0u; g < G; g++) {\n"
        "                float v = chi_d_in[g];\n"
        "                if (!isfinite(v)) fl |= ST_NONFINITE;\n"
        "                else if (v < 0.0f) fl |= ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "        if ((P.mask & 32u) != 0u) {\n"
        "            for (uint g = 0u; g < G; g++) {\n"
        "                float v = inv_v_in[g];\n"
        "                if (!isfinite(v)) fl |= ST_NONFINITE;\n"
        "                else if (!(v > 0.0f)) fl |= ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    df2 nsf_s = df_make(0.0f);\n"
        "    float p_sc = 0.0f, p_ss = 0.0f;\n"
        "    for (uint i = tid; i < gnc; i += 256u) {\n"
        "        float nf = nsf_in[i];\n"
        "        if (!isfinite(nf)) fl |= ST_NONFINITE;\n"
        "        else if (nf < 0.0f) fl |= ST_RANGE;\n"
        "        else nsf_s = df_add(nsf_s, df_make(nf));\n"
        "        if ((P.mask & 2u) != 0u) {\n"
        "            float pv = phi_init[i];\n"
        "            if (!isfinite(pv)) fl |= ST_NONFINITE;\n"
        "            else if (pv < 0.0f) fl |= ST_RANGE;\n"
        "            else if (pv > 0.0f) {\n"
        "                if (p_sc == 0.0f) { p_sc = pv; p_ss = 1.0f; }\n"
        "                else if (pv > p_sc) { float r = p_sc / pv; p_ss = p_ss * r * r + 1.0f; p_sc = pv; }\n"
        "                else { float r = pv / p_sc; p_ss += r * r; }\n"
        "            }\n"
        "        }\n"
        "        if ((P.mask & 64u) != 0u) {\n"
        "            float pf = phi_fwd[i];\n"
        "            if (!isfinite(pf)) fl |= ST_NONFINITE;\n"
        "        }\n"
        "    }\n"
        "    if ((P.mask & 1u) != 0u) {\n"
        "        uint g2nc = G * gnc;\n"
        "        for (uint i = tid; i < g2nc; i += 256u) {\n"
        "            float sv = ss_in[i];\n"
        "            if (!isfinite(sv)) fl |= ST_NONFINITE;\n"
        "            else if (sv < 0.0f) fl |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    threadgroup df2 sm_n[256];\n"
        "    threadgroup float sm_psc[256], sm_pss[256];\n"
        "    threadgroup uint sm_f[256];\n"
        "    sm_n[tid] = nsf_s; sm_psc[tid] = p_sc; sm_pss[tid] = p_ss; sm_f[tid] = fl;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            sm_n[tid] = df_add(sm_n[tid], sm_n[tid + off]);\n"
        "            float s0 = sm_psc[tid], q0 = sm_pss[tid];\n"
        "            float s1 = sm_psc[tid + off], q1 = sm_pss[tid + off];\n"
        "            if (s1 > 0.0f) {\n"
        "                if (s0 == 0.0f) { s0 = s1; q0 = q1; }\n"
        "                else if (s0 >= s1) { float r = s1 / s0; q0 += q1 * r * r; }\n"
        "                else { float r = s0 / s1; q0 = q1 + q0 * r * r; s0 = s1; }\n"
        "            }\n"
        "            sm_psc[tid] = s0; sm_pss[tid] = q0;\n"
        "            sm_f[tid] |= sm_f[tid + off];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        uint f = sm_f[0];\n"
        "        if ((f & ST_NONFINITE) == 0u) {\n"
        "            float ns = df_val(sm_n[0]);\n"
        "            if (!(ns > 0.0f) || !isfinite(ns)) f |= ST_RANGE;\n"
        "            if ((P.mask & 2u) != 0u) {\n"
        "                float rms = sm_psc[0] * sqrt(sm_pss[0] / float(gnc));\n"
        "                float inv_r = (rms > 0.0f && isfinite(rms)) ? (1.0f / rms) : 0.0f;\n"
        "                if (!(inv_r > 0.0f) || !isfinite(inv_r)) f |= ST_RANGE;\n"
        "                else st->pad0 = inv_r;\n"
        "            }\n"
        "        }\n"
        "        if (f != 0u) set_st(st, f);\n"
        "        st->keff = 1.0f;\n"
        "        st->converged = 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void nuc_diff_build_op0(\n"
        "    device const float *d_in [[buffer(0)]],\n"
        "    device const float *sr_in [[buffer(1)]],\n"
        "    device float4 *op0 [[buffer(2)]],\n"
        "    device float *rs0 [[buffer(3)]],\n"
        "    device NuclearStat *st [[buffer(4)]],\n"
        "    constant NucDiffP &P [[buffer(5)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint nx = P.nx, ny = P.ny, nz = P.nz;\n"
        "    if (gid.x >= nx || gid.y >= ny || gid.z >= nz * P.G) return;\n"
        "    uint g = gid.z / nz, iz = gid.z - g * nz;\n"
        "    uint xy = nx * ny, nc = xy * nz;\n"
        "    uint id = iz * xy + gid.y * nx + gid.x;\n"
        "    uint base = g * nc;\n"
        "    device const float *dg = d_in + base;\n"
        "    device const float *srg = sr_in + base;\n"
        "    float dc = dg[id], sr = srg[id];\n"
        "    uint fl = 0u;\n"
        "    if (!isfinite(dc) || !isfinite(sr)) fl |= ST_NONFINITE;\n"
        "    else if (!(dc > 0.0f) || sr < 0.0f) fl |= ST_RANGE;\n"
        "    if (fl != 0u) { set_st(st, fl); return; }\n"
        "    float inv_dx2 = 1.0f / (P.dx * P.dx);\n"
        "    float inv_dy2 = 1.0f / (P.dy * P.dy);\n"
        "    float inv_dz2 = 1.0f / (P.dz * P.dz);\n"
        "    float d_xm = gid.x > 0u ? dg[id - 1u] : dc;\n"
        "    float d_xp = gid.x + 1u < nx ? dg[id + 1u] : dc;\n"
        "    float d_ym = gid.y > 0u ? dg[id - nx] : dc;\n"
        "    float d_yp = gid.y + 1u < ny ? dg[id + nx] : dc;\n"
        "    float d_zm = iz > 0u ? dg[id - xy] : dc;\n"
        "    float d_zp = iz + 1u < nz ? dg[id + xy] : dc;\n"
        "    if (!isfinite(d_xm) || !isfinite(d_xp) || !isfinite(d_ym) ||\n"
        "        !isfinite(d_yp) || !isfinite(d_zm) || !isfinite(d_zp)) {\n"
        "        set_st(st, ST_NONFINITE); return;\n"
        "    }\n"
        "    if (!(d_xm > 0.0f) || !(d_xp > 0.0f) || !(d_ym > 0.0f) ||\n"
        "        !(d_yp > 0.0f) || !(d_zm > 0.0f) || !(d_zp > 0.0f)) {\n"
        "        set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    float cxm = gid.x > 0u ? harm_mean(dc, d_xm) * inv_dx2 : 0.0f;\n"
        "    float cxp = gid.x + 1u < nx ? harm_mean(dc, d_xp) * inv_dx2 : 0.0f;\n"
        "    float cym = gid.y > 0u ? harm_mean(dc, d_ym) * inv_dy2 : 0.0f;\n"
        "    float cyp = gid.y + 1u < ny ? harm_mean(dc, d_yp) * inv_dy2 : 0.0f;\n"
        "    float czm = iz > 0u ? harm_mean(dc, d_zm) * inv_dz2 : 0.0f;\n"
        "    float czp = iz + 1u < nz ? harm_mean(dc, d_zp) * inv_dz2 : 0.0f;\n"
        "    float rs = sr;\n"
        "    if (gid.x == 0u) rs += bc_leak_coeff(dc, P.dx, P.bc[0], P.albedo[0]);\n"
        "    if (gid.x + 1u == nx) rs += bc_leak_coeff(dc, P.dx, P.bc[1], P.albedo[1]);\n"
        "    if (gid.y == 0u) rs += bc_leak_coeff(dc, P.dy, P.bc[2], P.albedo[2]);\n"
        "    if (gid.y + 1u == ny) rs += bc_leak_coeff(dc, P.dy, P.bc[3], P.albedo[3]);\n"
        "    if (iz == 0u) rs += bc_leak_coeff(dc, P.dz, P.bc[4], P.albedo[4]);\n"
        "    if (iz + 1u == nz) rs += bc_leak_coeff(dc, P.dz, P.bc[5], P.albedo[5]);\n"
        "    float diag = rs + cxm + cxp + cym + cyp + czm + czp;\n"
        "    if (!(diag > 0.0f) || !isfinite(diag) || !isfinite(rs) ||\n"
        "        !isfinite(cxp) || !isfinite(cyp) || !isfinite(czp)) {\n"
        "        set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    op0[base + id] = float4(cxp, cyp, czp, diag);\n"
        "    rs0[base + id] = rs;\n"
        "}\n"
        "\n"
        "kernel void nuc_diff_coarsen_op(\n"
        "    device const float4 *op_f [[buffer(0)]],\n"
        "    device const float *rs_f [[buffer(1)]],\n"
        "    device float4 *op_c [[buffer(2)]],\n"
        "    device float *rs_c [[buffer(3)]],\n"
        "    device NuclearStat *st [[buffer(4)]],\n"
        "    constant NucMgStepP &P [[buffer(5)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (simd_any(st_failed(st))) return;\n"
        "    uint nxc = P.c_nx, nyc = P.c_ny, nzc = P.c_nz;\n"
        "    if (gid.x >= nxc || gid.y >= nyc || gid.z >= nzc * P.G) return;\n"
        "    uint g = gid.z / nzc, cz = gid.z - g * nzc;\n"
        "    uint nxf = P.nx, nyf = P.ny, nzf = P.nz;\n"
        "    uint xyf = nxf * nyf, ncf = xyf * nzf;\n"
        "    uint xyc = nxc * nyc, ncc = xyc * nzc;\n"
        "    device const float4 *opf = op_f + g * ncf;\n"
        "    device const float *rsf = rs_f + g * ncf;\n"
        "    uint fx0 = gid.x * 2u, fx1 = min(fx0 + 2u, nxf);\n"
        "    uint fy0 = gid.y * 2u, fy1 = min(fy0 + 2u, nyf);\n"
        "    uint fz0 = cz * 2u, fz1 = min(fz0 + 2u, nzf);\n"
        "    float cxp = 0.0f, cyp = 0.0f, czp = 0.0f, rs = 0.0f;\n"
        "    for (uint fz = fz0; fz < fz1; fz++) {\n"
        "        uint zb = fz * xyf;\n"
        "        for (uint fy = fy0; fy < fy1; fy++) {\n"
        "            uint rb = zb + fy * nxf;\n"
        "            for (uint fx = fx0; fx < fx1; fx++) rs += rsf[rb + fx];\n"
        "            if (gid.x + 1u < nxc) cxp += opf[rb + (fx1 - 1u)].x;\n"
        "        }\n"
        "        if (gid.y + 1u < nyc) {\n"
        "            uint rb = zb + (fy1 - 1u) * nxf;\n"
        "            for (uint fx = fx0; fx < fx1; fx++) cyp += opf[rb + fx].y;\n"
        "        }\n"
        "    }\n"
        "    if (cz + 1u < nzc) {\n"
        "        uint zb = (fz1 - 1u) * xyf;\n"
        "        for (uint fy = fy0; fy < fy1; fy++) {\n"
        "            uint rb = zb + fy * nxf;\n"
        "            for (uint fx = fx0; fx < fx1; fx++) czp += opf[rb + fx].z;\n"
        "        }\n"
        "    }\n"
        "    uint cid = cz * xyc + gid.y * nxc + gid.x;\n"
        "    op_c[g * ncc + cid] = float4(cxp, cyp, czp, 0.0f);\n"
        "    rs_c[g * ncc + cid] = rs;\n"
        "}\n"
        "\n"
        "kernel void nuc_diff_coarsen_diag(\n"
        "    device float4 *op_c [[buffer(0)]],\n"
        "    device const float *rs_c [[buffer(1)]],\n"
        "    device NuclearStat *st [[buffer(2)]],\n"
        "    constant NucMgStepP &P [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (simd_any(st_failed(st))) return;\n"
        "    uint nxc = P.c_nx, nyc = P.c_ny, nzc = P.c_nz;\n"
        "    if (gid.x >= nxc || gid.y >= nyc || gid.z >= nzc * P.G) return;\n"
        "    uint g = gid.z / nzc, cz = gid.z - g * nzc;\n"
        "    uint xyc = nxc * nyc, ncc = xyc * nzc;\n"
        "    uint cid = cz * xyc + gid.y * nxc + gid.x;\n"
        "    device float4 *opc = op_c + g * ncc;\n"
        "    float4 c = opc[cid];\n"
        "    float cxm = gid.x > 0u ? opc[cid - 1u].x : 0.0f;\n"
        "    float cym = gid.y > 0u ? opc[cid - nxc].y : 0.0f;\n"
        "    float czm = cz > 0u ? opc[cid - xyc].z : 0.0f;\n"
        "    float diag = rs_c[g * ncc + cid] + cxm + c.x + cym + c.y + czm + c.z;\n"
        "    if (!(diag > 0.0f) || !isfinite(diag)) { set_st(st, ST_RANGE); return; }\n"
        "    c.w = diag;\n"
        "    opc[cid] = c;\n"
        "}\n"
        "\n"
        "kernel void nuc_diff_fmg_coarse(\n"
        "    device const float4 *op_c [[buffer(0)]],\n"
        "    device const float *nsf_in [[buffer(1)]],\n"
        "    device const float *ss_in [[buffer(2)]],\n"
        "    device const float *chi_in [[buffer(3)]],\n"
        "    device float *cphi [[buffer(4)]],\n"
        "    device NuclearStat *st [[buffer(5)]],\n"
        "    constant NucDiffP &P [[buffer(6)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    // Single TG (256 threads) aggregates nsf/ss to coarsest (<= 8^3=512)\n"
        "    // and solves 28 coarse power iterations inside device/L1 scratch.\n"
        "    if (simd_any(st_failed(st))) return;\n"
        "    uint nxc = P.c_nx, nyc = P.c_ny, nzc = P.c_nz, G = P.G;\n"
        "    uint xyc = nxc * nyc, ncc = xyc * nzc;\n"
        "    uint nx = P.nx, ny = P.ny, nz = P.nz, xy = nx * ny, nc = xy * nz;\n"
        "    uint sh = P.c_shift;\n"
        "    // Use cphi scratch layout: [0..G*ncc): phi, [G*ncc..2*G*ncc): nsf_c,\n"
        "    // [2*G*ncc..(2*G+1)*ncc): sf, [(2*G+1)*ncc..(2*G+2)*ncc): rhs,\n"
        "    // [(2*G+2)*ncc..(2*G+2+G*G)*ncc): ss_c\n"
        "    device float *nsf_c = cphi + G * ncc;\n"
        "    device float *sf_c = nsf_c + G * ncc;\n"
        "    device float *rhs_c = sf_c + ncc;\n"
        "    device float *ss_c = rhs_c + ncc;\n"
        "    // Aggregate fine nsf and ss into coarse cells (each thread owns coarse cell)\n"
        "    for (uint cid = tid; cid < ncc; cid += 256u) {\n"
        "        uint cz = cid / xyc, rem = cid - cz * xyc;\n"
        "        uint cy = rem / nxc, cx = rem - cy * nxc;\n"
        "        uint fx0 = cx << sh, fx1 = min((cx + 1u) << sh, nx);\n"
        "        uint fy0 = cy << sh, fy1 = min((cy + 1u) << sh, ny);\n"
        "        uint fz0 = cz << sh, fz1 = min((cz + 1u) << sh, nz);\n"
        "        for (uint g = 0u; g < G; g++) {\n"
        "            float sn = 0.0f;\n"
        "            for (uint fz = fz0; fz < fz1; fz++) {\n"
        "                for (uint fy = fy0; fy < fy1; fy++) {\n"
        "                    uint base = g * nc + fz * xy + fy * nx;\n"
        "                    for (uint fx = fx0; fx < fx1; fx++) sn += nsf_in[base + fx];\n"
        "                }\n"
        "            }\n"
        "            nsf_c[g * ncc + cid] = sn;\n"
        "            cphi[g * ncc + cid] = 1.0f;\n"
        "        }\n"
        "        if ((P.mask & 1u) != 0u) {\n"
        "            for (uint gf = 0u; gf < G; gf++) {\n"
        "                for (uint gt = 0u; gt < G; gt++) {\n"
        "                    if (gf == gt) continue;\n"
        "                    float ss = 0.0f;\n"
        "                    uint m = gf * G + gt;\n"
        "                    for (uint fz = fz0; fz < fz1; fz++) {\n"
        "                        for (uint fy = fy0; fy < fy1; fy++) {\n"
        "                            uint base = m * nc + fz * xy + fy * nx;\n"
        "                            for (uint fx = fx0; fx < fx1; fx++) ss += ss_in[base + fx];\n"
        "                        }\n"
        "                    }\n"
        "                    ss_c[m * ncc + cid] = ss;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    threadgroup float sm_a[256], sm_b[256];\n"
        "    float keff = 1.0f;\n"
        "    float om = P.omega, omm1 = 1.0f - om;\n"
        "    for (uint it = 0u; it < 28u; it++) {\n"
        "        float s_old = 0.0f;\n"
        "        for (uint cid = tid; cid < ncc; cid += 256u) {\n"
        "            float s = 0.0f;\n"
        "            for (uint g = 0u; g < G; g++) {\n"
        "                float w = (P.is_adj != 0u) ? chi_in[g] : nsf_c[g * ncc + cid];\n"
        "                s += w * cphi[g * ncc + cid];\n"
        "            }\n"
        "            sf_c[cid] = s;\n"
        "            s_old += s;\n"
        "        }\n"
        "        sm_a[tid] = s_old;\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "            if (tid < off) sm_a[tid] += sm_a[tid + off];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float tot_old = sm_a[0];\n"
        "        if (!(tot_old > 0.0f)) break;\n"
        "        float inv_k = 1.0f / keff;\n"
        "        for (uint gg = 0u; gg < G; gg++) {\n"
        "            uint g = (P.is_adj != 0u) ? (G - 1u - gg) : gg;\n"
        "            for (uint cid = tid; cid < ncc; cid += 256u) {\n"
        "                float w = (P.is_adj != 0u) ? nsf_c[g * ncc + cid] : chi_in[g];\n"
        "                float q = (w * inv_k) * sf_c[cid];\n"
        "                if ((P.mask & 1u) != 0u) {\n"
        "                    for (uint gp = 0u; gp < G; gp++) {\n"
        "                        if (gp == g) continue;\n"
        "                        uint m = (P.is_adj != 0u) ? (g * G + gp) : (gp * G + g);\n"
        "                        q += ss_c[m * ncc + cid] * cphi[gp * ncc + cid];\n"
        "                    }\n"
        "                }\n"
        "                rhs_c[cid] = q;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            device const float4 *opg = op_c + g * ncc;\n"
        "            device float *pg = cphi + g * ncc;\n"
        "            for (uint sw = 0u; sw < 6u; sw++) {\n"
        "                for (uint col = 0u; col < 2u; col++) {\n"
        "                    for (uint cid = tid; cid < ncc; cid += 256u) {\n"
        "                        uint cz = cid / xyc, rem = cid - cz * xyc;\n"
        "                        uint cy = rem / nxc, cx = rem - cy * nxc;\n"
        "                        if (((cx + cy + cz) & 1u) != col) continue;\n"
        "                        float4 cell = opg[cid];\n"
        "                        float nb = 0.0f;\n"
        "                        if (cx > 0u) nb += opg[cid - 1u].x * pg[cid - 1u];\n"
        "                        if (cx + 1u < nxc) nb += cell.x * pg[cid + 1u];\n"
        "                        if (cy > 0u) nb += opg[cid - nxc].y * pg[cid - nxc];\n"
        "                        if (cy + 1u < nyc) nb += cell.y * pg[cid + nxc];\n"
        "                        if (cz > 0u) nb += opg[cid - xyc].z * pg[cid - xyc];\n"
        "                        if (cz + 1u < nzc) nb += cell.z * pg[cid + xyc];\n"
        "                        pg[cid] = omm1 * pg[cid] + om * ((rhs_c[cid] + nb) / cell.w);\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float s_new = 0.0f, p2 = 0.0f;\n"
        "        for (uint cid = tid; cid < ncc; cid += 256u) {\n"
        "            float s = 0.0f;\n"
        "            for (uint g = 0u; g < G; g++) {\n"
        "                float v = cphi[g * ncc + cid];\n"
        "                float w = (P.is_adj != 0u) ? chi_in[g] : nsf_c[g * ncc + cid];\n"
        "                s += w * v;\n"
        "                p2 += v * v;\n"
        "            }\n"
        "            s_new += s;\n"
        "        }\n"
        "        sm_a[tid] = s_new; sm_b[tid] = p2;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "            if (tid < off) { sm_a[tid] += sm_a[tid + off]; sm_b[tid] += sm_b[tid + off]; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (!(sm_a[0] > 0.0f) || !(sm_b[0] > 0.0f)) break;\n"
        "        keff *= sm_a[0] / tot_old;\n"
        "        float inv_rms = 1.0f / sqrt(sm_b[0] / float(G * ncc));\n"
        "        for (uint i = tid; i < G * ncc; i += 256u) cphi[i] *= inv_rms;\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u && keff > 0.0f && isfinite(keff)) st->keff = keff;\n"
        "}\n"
        "\n"
        "kernel void nuc_diff_init_fine(\n"
        "    device const float *cphi [[buffer(0)]],\n"
        "    device const float *phi_init [[buffer(1)]],\n"
        "    device const float *nsf_in [[buffer(2)]],\n"
        "    device const float *chi_in [[buffer(3)]],\n"
        "    device float *phi_out [[buffer(4)]],\n"
        "    device float *sf_cur [[buffer(5)]],\n"
        "    device NuclearStat *st [[buffer(6)]],\n"
        "    constant NucDiffP &P [[buffer(7)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (simd_any(st_failed(st))) return;\n"
        "    uint nx = P.nx, ny = P.ny, nz = P.nz, G = P.G;\n"
        "    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) return;\n"
        "    uint xy = nx * ny, nc = xy * nz;\n"
        "    uint id = gid.z * xy + gid.y * nx + gid.x;\n"
        "    uint sh = P.c_shift;\n"
        "    uint xyc = P.c_nx * P.c_ny, ncc = xyc * P.c_nz;\n"
        "    uint cx = min(gid.x >> sh, P.c_nx - 1u);\n"
        "    uint cy = min(gid.y >> sh, P.c_ny - 1u);\n"
        "    uint cz = min(gid.z >> sh, P.c_nz - 1u);\n"
        "    uint cid = cz * xyc + cy * P.c_nx + cx;\n"
        "    float sf = 0.0f;\n"
        "    for (uint g = 0u; g < G; g++) {\n"
        "        float pv;\n"
        "        if ((P.mask & 2u) != 0u) pv = phi_init[g * nc + id] * st->pad0;\n"
        "        else if (sh > 0u) pv = cphi[g * ncc + cid];\n"
        "        else pv = 1.0f;\n"
        "        phi_out[g * nc + id] = pv;\n"
        "        float w = (P.is_adj != 0u) ? chi_in[g] : nsf_in[g * nc + id];\n"
        "        sf += w * pv;\n"
        "    }\n"
        "    sf_cur[id] = sf;\n"
        "}\n"
        "\n"
        "kernel void nuc_diff_sum_sf(\n"
        "    device const float *sf_cur [[buffer(0)]],\n"
        "    device NuclearStat *st [[buffer(1)]],\n"
        "    constant uint &nc [[buffer(2)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_any(st_failed(st))) return;\n"
        "    df2 acc = df_make(0.0f);\n"
        "    for (uint i = tid; i < nc; i += 256u) acc = df_add(acc, df_make(sf_cur[i]));\n"
        "    threadgroup df2 sm[256];\n"
        "    sm[tid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) sm[tid] = df_add(sm[tid], sm[tid + off]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float s = df_val(sm[0]);\n"
        "        if (!(s > 0.0f) || !isfinite(s)) set_st(st, ST_RANGE);\n"
        "        else st->sf_sum = s;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void nuc_diff_build_rhs(\n"
        "    device const float *sf_cur [[buffer(0)]],\n"
        "    device const float *phi [[buffer(1)]],\n"
        "    device const float *nsf_in [[buffer(2)]],\n"
        "    device const float *ss_in [[buffer(3)]],\n"
        "    device const float *chi_in [[buffer(4)]],\n"
        "    device float *rhs_g [[buffer(5)]],\n"
        "    device NuclearStat *st [[buffer(6)]],\n"
        "    constant NucDiffP &P [[buffer(7)]],\n"
        "    constant uint2 &g_it [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (st_failed(st) || st->converged != 0u) return;\n"
        "    uint nc = P.nx * P.ny * P.nz;\n"
        "    if (gid >= nc) return;\n"
        "    uint g = g_it.x, it = g_it.y, G = P.G;\n"
        "    float inv_k = 1.0f / st->keff;\n"
        "    float ws = (P.is_adj == 0u && P.wielandt > 0.0f && it >= 1u) ? (P.wielandt * inv_k) : 0.0f;\n"
        "    float q;\n"
        "    if (P.is_adj != 0u) {\n"
        "        q = (nsf_in[g * nc + gid] * inv_k) * sf_cur[gid];\n"
        "    } else {\n"
        "        float cg = chi_in[g];\n"
        "        q = (cg * (inv_k - ws)) * sf_cur[gid];\n"
        "        if (ws > 0.0f && cg > 0.0f) {\n"
        "            float scur = 0.0f;\n"
        "            for (uint gp = 0u; gp < G; gp++) scur += nsf_in[gp * nc + gid] * phi[gp * nc + gid];\n"
        "            q += (cg * ws) * scur;\n"
        "        }\n"
        "    }\n"
        "    if ((P.mask & 1u) != 0u) {\n"
        "        for (uint gp = 0u; gp < G; gp++) {\n"
        "            if (gp == g) continue;\n"
        "            uint m = (P.is_adj != 0u) ? (g * G + gp) : (gp * G + g);\n"
        "            q += ss_in[m * nc + gid] * phi[gp * nc + gid];\n"
        "        }\n"
        "    }\n"
        "    rhs_g[gid] = q;\n"
        "}\n"
        "\n"
        "kernel void nuc_diff_rbsor(\n"
        "    device const float4 *op [[buffer(0)]],\n"
        "    device const float *rhs [[buffer(1)]],\n"
        "    device float *u [[buffer(2)]],\n"
        "    device NuclearStat *st [[buffer(3)]],\n"
        "    constant NucMgStepP &P [[buffer(4)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (st_failed(st) || st->converged != 0u) return;\n"
        "    uint nx = P.nx, ny = P.ny, nz = P.nz;\n"
        "    uint ix = gid.x * 2u + ((P.color ^ gid.y ^ gid.z) & 1u);\n"
        "    if (ix >= nx || gid.y >= ny || gid.z >= nz) return;\n"
        "    uint xy = nx * ny;\n"
        "    uint id = gid.z * xy + gid.y * nx + ix;\n"
        "    device const float4 *opg = op + P.op_off;\n"
        "    float4 cell = opg[id];\n"
        "    float nb = 0.0f;\n"
        "    if (ix > 0u) nb += opg[id - 1u].x * u[id - 1u];\n"
        "    if (ix + 1u < nx) nb += cell.x * u[id + 1u];\n"
        "    if (gid.y > 0u) nb += opg[id - nx].y * u[id - nx];\n"
        "    if (gid.y + 1u < ny) nb += cell.y * u[id + nx];\n"
        "    if (gid.z > 0u) nb += opg[id - xy].z * u[id - xy];\n"
        "    if (gid.z + 1u < nz) nb += cell.z * u[id + xy];\n"
        "    float unew = (rhs[id] + nb) / cell.w;\n"
        "    u[id] = fma(P.omega, unew - u[id], u[id]);\n"
        "}\n"
        "\n"
        "kernel void nuc_diff_mg_restrict(\n"
        "    device const float4 *op_f [[buffer(0)]],\n"
        "    device const float *u_f [[buffer(1)]],\n"
        "    device const float *rhs_f [[buffer(2)]],\n"
        "    device float *u_c [[buffer(3)]],\n"
        "    device float *rhs_c [[buffer(4)]],\n"
        "    device NuclearStat *st [[buffer(5)]],\n"
        "    constant NucMgStepP &P [[buffer(6)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (st_failed(st) || st->converged != 0u) return;\n"
        "    uint nxc = P.c_nx, nyc = P.c_ny, nzc = P.c_nz;\n"
        "    if (gid.x >= nxc || gid.y >= nyc || gid.z >= nzc) return;\n"
        "    uint nxf = P.nx, nyf = P.ny, nzf = P.nz;\n"
        "    uint xyf = nxf * nyf;\n"
        "    device const float4 *opf = op_f + P.op_off;\n"
        "    uint fx0 = gid.x * 2u, fx1 = min(fx0 + 2u, nxf);\n"
        "    uint fy0 = gid.y * 2u, fy1 = min(fy0 + 2u, nyf);\n"
        "    uint fz0 = gid.z * 2u, fz1 = min(fz0 + 2u, nzf);\n"
        "    float sum = 0.0f;\n"
        "    for (uint fz = fz0; fz < fz1; fz++) {\n"
        "        uint zb = fz * xyf;\n"
        "        for (uint fy = fy0; fy < fy1; fy++) {\n"
        "            uint rb = zb + fy * nxf;\n"
        "            for (uint fx = fx0; fx < fx1; fx++) {\n"
        "                uint id = rb + fx;\n"
        "                float4 cell = opf[id];\n"
        "                float nb = 0.0f;\n"
        "                if (fx > 0u) nb += opf[id - 1u].x * u_f[id - 1u];\n"
        "                if (fx + 1u < nxf) nb += cell.x * u_f[id + 1u];\n"
        "                if (fy > 0u) nb += opf[id - nxf].y * u_f[id - nxf];\n"
        "                if (fy + 1u < nyf) nb += cell.y * u_f[id + nxf];\n"
        "                if (fz > 0u) nb += opf[id - xyf].z * u_f[id - xyf];\n"
        "                if (fz + 1u < nzf) nb += cell.z * u_f[id + xyf];\n"
        "                sum += rhs_f[id] - (cell.w * u_f[id] - nb);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint cid = gid.z * (nxc * nyc) + gid.y * nxc + gid.x;\n"
        "    rhs_c[cid] = sum;\n"
        "    u_c[cid] = 0.0f;\n"
        "}\n"
        "\n"
        "kernel void nuc_diff_mg_coarsest_solve(\n"
        "    device const float4 *op_c [[buffer(0)]],\n"
        "    device const float *rhs_c [[buffer(1)]],\n"
        "    device float *u_c [[buffer(2)]],\n"
        "    device NuclearStat *st [[buffer(3)]],\n"
        "    constant NucMgStepP &P [[buffer(4)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st_failed(st) || st->converged != 0u) return;\n"
        "    uint nxc = P.nx, nyc = P.ny, nzc = P.nz;\n"
        "    uint xyc = nxc * nyc, ncc = xyc * nzc;\n"
        "    device const float4 *opc = op_c + P.op_off;\n"
        "    float om = P.omega;\n"
        "    for (uint sw = 0u; sw < P.sweeps; sw++) {\n"
        "        for (uint col = 0u; col < 2u; col++) {\n"
        "            for (uint cid = tid; cid < ncc; cid += 256u) {\n"
        "                uint cz = cid / xyc, rem = cid - cz * xyc;\n"
        "                uint cy = rem / nxc, cx = rem - cy * nxc;\n"
        "                if (((cx + cy + cz) & 1u) != col) continue;\n"
        "                float4 cell = opc[cid];\n"
        "                float nb = 0.0f;\n"
        "                if (cx > 0u) nb += opc[cid - 1u].x * u_c[cid - 1u];\n"
        "                if (cx + 1u < nxc) nb += cell.x * u_c[cid + 1u];\n"
        "                if (cy > 0u) nb += opc[cid - nxc].y * u_c[cid - nxc];\n"
        "                if (cy + 1u < nyc) nb += cell.y * u_c[cid + nxc];\n"
        "                if (cz > 0u) nb += opc[cid - xyc].z * u_c[cid - xyc];\n"
        "                if (cz + 1u < nzc) nb += cell.z * u_c[cid + xyc];\n"
        "                float unew = (rhs_c[cid] + nb) / cell.w;\n"
        "                u_c[cid] = fma(om, unew - u_c[cid], u_c[cid]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void nuc_diff_mg_prolong(\n"
        "    device float *u_f [[buffer(0)]],\n"
        "    device const float *u_c [[buffer(1)]],\n"
        "    device NuclearStat *st [[buffer(2)]],\n"
        "    constant NucMgStepP &P [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (st_failed(st) || st->converged != 0u) return;\n"
        "    if (gid.x >= P.nx || gid.y >= P.ny || gid.z >= P.nz) return;\n"
        "    uint cid = (gid.z >> 1) * (P.c_nx * P.c_ny) + (gid.y >> 1) * P.c_nx + (gid.x >> 1);\n"
        "    uint fid = gid.z * (P.nx * P.ny) + gid.y * P.nx + gid.x;\n"
        "    u_f[fid] += u_c[cid];\n"
        "}\n"
        "\n"
        "kernel void nuc_diff_outer_p1(\n"
        "    device const float *phi [[buffer(0)]],\n"
        "    device const float *nsf_in [[buffer(1)]],\n"
        "    device const float *chi_in [[buffer(2)]],\n"
        "    device float *sf_new [[buffer(3)]],\n"
        "    device float4 *partials [[buffer(4)]],\n"
        "    device NuclearStat *st [[buffer(5)]],\n"
        "    constant NucDiffP &P [[buffer(6)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint ntg [[threadgroups_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (st_failed(st) || st->converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint nc = P.nx * P.ny * P.nz, G = P.G;\n"
        "    uint stride = ntg * 256u;\n"
        "    df2 s_sum = df_make(0.0f), p2_sum = df_make(0.0f);\n"
        "    bool bad = false;\n"
        "    for (uint c = tgid * 256u + tid; c < nc; c += stride) {\n"
        "        float s = 0.0f;\n"
        "        for (uint g = 0u; g < G; g++) {\n"
        "            float v = phi[g * nc + c];\n"
        "            if (!isfinite(v)) { bad = true; break; }\n"
        "            float w = (P.is_adj != 0u) ? chi_in[g] : nsf_in[g * nc + c];\n"
        "            s = fma(w, v, s);\n"
        "            p2_sum = df_add(p2_sum, df_two_prod(v, v));\n"
        "        }\n"
        "        sf_new[c] = s;\n"
        "        s_sum = df_add(s_sum, df_make(s));\n"
        "    }\n"
        "    if (bad) set_st(st, ST_RANGE);\n"
        "    threadgroup df2 sm_s[256], sm_p[256];\n"
        "    sm_s[tid] = s_sum; sm_p[tid] = p2_sum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            sm_s[tid] = df_add(sm_s[tid], sm_s[tid + off]);\n"
        "            sm_p[tid] = df_add(sm_p[tid], sm_p[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        partials[tgid] = float4(sm_s[0].hi, sm_s[0].lo, sm_p[0].hi, sm_p[0].lo);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void nuc_diff_outer_p2(\n"
        "    device const float4 *partials [[buffer(0)]],\n"
        "    device NuclearStat *st [[buffer(1)]],\n"
        "    constant NucDiffP &P [[buffer(2)]],\n"
        "    constant uint2 &nblks_it [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st_failed(st) || st->converged != 0u) return;\n"
        "    uint nblks = nblks_it.x, it = nblks_it.y;\n"
        "    df2 s_sum = df_make(0.0f), p2_sum = df_make(0.0f);\n"
        "    for (uint i = tid; i < nblks; i += 256u) {\n"
        "        float4 v = partials[i];\n"
        "        s_sum = df_add(s_sum, df_make2(v.x, v.y));\n"
        "        p2_sum = df_add(p2_sum, df_make2(v.z, v.w));\n"
        "    }\n"
        "    threadgroup df2 sm_s[256], sm_p[256];\n"
        "    sm_s[tid] = s_sum; sm_p[tid] = p2_sum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            sm_s[tid] = df_add(sm_s[tid], sm_s[tid + off]);\n"
        "            sm_p[tid] = df_add(sm_p[tid], sm_p[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float sn = df_val(sm_s[0]), p2 = df_val(sm_p[0]);\n"
        "        float gnc = float(P.G * P.nx * P.ny * P.nz);\n"
        "        if (!(sn > 0.0f) || !(p2 > 0.0f) || !isfinite(sn) || !isfinite(p2)) {\n"
        "            set_st(st, ST_RANGE); return;\n"
        "        }\n"
        "        float k_old = st->keff;\n"
        "        float k_new = k_old * (sn / st->sf_sum);\n"
        "        float inv_rms = 1.0f / sqrt(p2 / gnc);\n"
        "        if (!(k_new > 0.0f) || !isfinite(k_new) || !isfinite(inv_rms)) {\n"
        "            set_st(st, ST_RANGE); return;\n"
        "        }\n"
        "        st->pad0 = inv_rms;\n"
        "        st->pad1 = st->sf_sum / sn; // scale for sf_diff\n"
        "        st->pad2 = fabs(k_new - k_old) / fabs(k_new);\n"
        "        st->keff = k_new;\n"
        "        st->sf_sum = sn * inv_rms;\n"
        "        max_it(st, it + 1u);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void nuc_diff_outer_norm(\n"
        "    device float *phi [[buffer(0)]],\n"
        "    device float *sf_cur [[buffer(1)]],\n"
        "    device const float *sf_new [[buffer(2)]],\n"
        "    device float4 *partials [[buffer(3)]],\n"
        "    device NuclearStat *st [[buffer(4)]],\n"
        "    constant NucDiffP &P [[buffer(5)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint ntg [[threadgroups_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (st_failed(st) || st->converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint nc = P.nx * P.ny * P.nz, G = P.G;\n"
        "    uint stride = ntg * 256u;\n"
        "    float inv_rms = st->pad0, scale_sf = st->pad1;\n"
        "    df2 d2 = df_make(0.0f), n2 = df_make(0.0f);\n"
        "    for (uint c = tgid * 256u + tid; c < nc; c += stride) {\n"
        "        for (uint g = 0u; g < G; g++) phi[g * nc + c] *= inv_rms;\n"
        "        float sc = sf_cur[c], sn = sf_new[c];\n"
        "        float d = sn * scale_sf - sc;\n"
        "        d2 = df_add(d2, df_two_prod(d, d));\n"
        "        n2 = df_add(n2, df_two_prod(sc, sc));\n"
        "        sf_cur[c] = sn * inv_rms;\n"
        "    }\n"
        "    threadgroup df2 sm_d[256], sm_n[256];\n"
        "    sm_d[tid] = d2; sm_n[tid] = n2;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            sm_d[tid] = df_add(sm_d[tid], sm_d[tid + off]);\n"
        "            sm_n[tid] = df_add(sm_n[tid], sm_n[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        partials[tgid] = float4(sm_d[0].hi, sm_d[0].lo, sm_n[0].hi, sm_n[0].lo);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void nuc_diff_check_conv(\n"
        "    device const float4 *partials [[buffer(0)]],\n"
        "    device NuclearStat *st [[buffer(1)]],\n"
        "    constant NucDiffP &P [[buffer(2)]],\n"
        "    constant uint2 &nblks_it [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st_failed(st) || st->converged != 0u || P.fixed_iters != 0u || nblks_it.y < 2u) return;\n"
        "    df2 d2 = df_make(0.0f), n2 = df_make(0.0f);\n"
        "    for (uint i = tid; i < nblks_it.x; i += 256u) {\n"
        "        float4 v = partials[i];\n"
        "        d2 = df_add(d2, df_make2(v.x, v.y));\n"
        "        n2 = df_add(n2, df_make2(v.z, v.w));\n"
        "    }\n"
        "    threadgroup df2 sm_d[256], sm_n[256];\n"
        "    sm_d[tid] = d2; sm_n[tid] = n2;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            sm_d[tid] = df_add(sm_d[tid], sm_d[tid + off]);\n"
        "            sm_n[tid] = df_add(sm_n[tid], sm_n[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float dn = df_val(sm_d[0]), nn = df_val(sm_n[0]);\n"
        "        float s_rel = nn > 0.0f ? sqrt(dn / nn) : 0.0f;\n"
        "        float r = max(s_rel, st->pad2);\n"
        "        if (r <= P.tol * 0.25f) st->converged = 1u;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void nuc_diff_final_res(\n"
        "    device const float4 *op0 [[buffer(0)]],\n"
        "    device const float *phi [[buffer(1)]],\n"
        "    device const float *nsf_in [[buffer(2)]],\n"
        "    device const float *ss_in [[buffer(3)]],\n"
        "    device const float *chi_in [[buffer(4)]],\n"
        "    device const float *sf_cur [[buffer(5)]],\n"
        "    device float *power_out [[buffer(6)]],\n"
        "    device float *keff_out [[buffer(7)]],\n"
        "    device float *res_out [[buffer(8)]],\n"
        "    device NuclearStat *st [[buffer(9)]],\n"
        "    constant NucDiffP &P [[buffer(10)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_any(st_failed(st))) return;\n"
        "    uint nx = P.nx, ny = P.ny, nz = P.nz, G = P.G;\n"
        "    uint xy = nx * ny, nc = xy * nz;\n"
        "    float inv_k = 1.0f / st->keff;\n"
        "    df2 num = df_make(0.0f), den = df_make(0.0f);\n"
        "    for (uint id = tid; id < nc; id += 256u) {\n"
        "        uint iz = id / xy, rem = id - iz * xy;\n"
        "        uint iy = rem / nx, ix = rem - iy * nx;\n"
        "        if (P.is_adj == 0u && (P.mask & 4u) != 0u) power_out[id] = sf_cur[id];\n"
        "        float sf = 0.0f;\n"
        "        for (uint gp = 0u; gp < G; gp++) {\n"
        "            float w = (P.is_adj != 0u) ? chi_in[gp] : nsf_in[gp * nc + id];\n"
        "            sf = fma(w, phi[gp * nc + id], sf);\n"
        "        }\n"
        "        for (uint g = 0u; g < G; g++) {\n"
        "            device const float4 *opg = op0 + g * nc;\n"
        "            device const float *pg = phi + g * nc;\n"
        "            float4 cell = opg[id];\n"
        "            float nb = 0.0f;\n"
        "            if (ix > 0u) nb += opg[id - 1u].x * pg[id - 1u];\n"
        "            if (ix + 1u < nx) nb += cell.x * pg[id + 1u];\n"
        "            if (iy > 0u) nb += opg[id - nx].y * pg[id - nx];\n"
        "            if (iy + 1u < ny) nb += cell.y * pg[id + nx];\n"
        "            if (iz > 0u) nb += opg[id - xy].z * pg[id - xy];\n"
        "            if (iz + 1u < nz) nb += cell.z * pg[id + xy];\n"
        "            float lp = cell.w * pg[id] - nb;\n"
        "            if ((P.mask & 1u) != 0u) {\n"
        "                for (uint gp = 0u; gp < G; gp++) {\n"
        "                    if (gp == g) continue;\n"
        "                    uint m = (P.is_adj != 0u) ? (g * G + gp) : (gp * G + g);\n"
        "                    lp -= ss_in[m * nc + id] * phi[gp * nc + id];\n"
        "                }\n"
        "            }\n"
        "            float w = (P.is_adj != 0u) ? nsf_in[g * nc + id] : chi_in[g];\n"
        "            float fp = (inv_k * w) * sf;\n"
        "            float r = lp - fp;\n"
        "            num = df_add(num, df_two_prod(r, r));\n"
        "            den = df_add(den, df_two_prod(fp, fp));\n"
        "        }\n"
        "    }\n"
        "    threadgroup df2 sm_n[256], sm_d[256];\n"
        "    sm_n[tid] = num; sm_d[tid] = den;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            sm_n[tid] = df_add(sm_n[tid], sm_n[tid + off]);\n"
        "            sm_d[tid] = df_add(sm_d[tid], sm_d[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float dn = df_val(sm_d[0]), nm = df_val(sm_n[0]);\n"
        "        float res = dn > 0.0f ? sqrt(nm / dn) : sqrt(nm);\n"
        "        if (!(st->keff > 0.0f) || !isfinite(st->keff) || !isfinite(res)) {\n"
        "            set_st(st, ST_RANGE); return;\n"
        "        }\n"
        "        st->total_val = st->keff;\n"
        "        st->aux_val = res;\n"
        "        if (P.is_adj == 0u) {\n"
        "            keff_out[0] = st->keff;\n"
        "            if ((P.mask & 8u) != 0u) res_out[0] = res;\n"
        "        } else {\n"
        "            keff_out[0] = st->keff;\n"
        "            keff_out[3] = res;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void nuc_adj_kinetics_denom(\n"
        "    device const float *phi_adj [[buffer(0)]],\n"
        "    device const float *phi_fwd [[buffer(1)]],\n"
        "    device const float *nsf_in [[buffer(2)]],\n"
        "    device const float *chi_in [[buffer(3)]],\n"
        "    device const float *chi_d_in [[buffer(4)]],\n"
        "    device const float *inv_v_in [[buffer(5)]],\n"
        "    device float *kinetics_out [[buffer(6)]],\n"
        "    device NuclearStat *st [[buffer(7)]],\n"
        "    constant NucDiffP &P [[buffer(8)]],\n"
        "    constant uint &n_perturbs [[buffer(9)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_any(st_failed(st))) return;\n"
        "    uint nc = P.nx * P.ny * P.nz, G = P.G;\n"
        "    bool has_fwd = (P.mask & 64u) != 0u;\n"
        "    bool has_cd = (P.mask & 16u) != 0u;\n"
        "    bool has_iv = (P.mask & 32u) != 0u;\n"
        "    df2 f_den = df_make(0.0f), n_beta = df_make(0.0f), n_lam = df_make(0.0f);\n"
        "    for (uint c = tid; c < nc; c += 256u) {\n"
        "        float sf = 0.0f, sa = 0.0f, sad = 0.0f;\n"
        "        for (uint g = 0u; g < G; g++) {\n"
        "            uint off = g * nc + c;\n"
        "            float pa = phi_adj[off];\n"
        "            float pf = has_fwd ? phi_fwd[off] : pa;\n"
        "            float iv = has_iv ? inv_v_in[g] : 1.0f;\n"
        "            float cd = has_cd ? chi_d_in[g] : chi_in[g];\n"
        "            sf = fma(nsf_in[off], pf, sf);\n"
        "            sa = fma(chi_in[g], pa, sa);\n"
        "            sad = fma(cd, pa, sad);\n"
        "            n_lam = df_add(n_lam, df_mulf(df_two_prod(pa, pf), iv));\n"
        "        }\n"
        "        f_den = df_add(f_den, df_two_prod(sa, sf));\n"
        "        n_beta = df_add(n_beta, df_two_prod(sad, sf));\n"
        "    }\n"
        "    threadgroup df2 sm_f[256], sm_b[256], sm_l[256];\n"
        "    sm_f[tid] = f_den; sm_b[tid] = n_beta; sm_l[tid] = n_lam;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            sm_f[tid] = df_add(sm_f[tid], sm_f[tid + off]);\n"
        "            sm_b[tid] = df_add(sm_b[tid], sm_b[tid + off]);\n"
        "            sm_l[tid] = df_add(sm_l[tid], sm_l[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float fd = df_val(sm_f[0]);\n"
        "        float beff = 0.0f, leff = 0.0f;\n"
        "        if (fd > 0.0f && isfinite(fd)) {\n"
        "            beff = P.beta_phys * (df_val(sm_b[0]) / fd);\n"
        "            leff = df_val(sm_l[0]) / fd;\n"
        "            st->inv_denom = 1.0f / fd;\n"
        "            float k0 = P.keff_fwd > 0.0f ? P.keff_fwd : st->keff;\n"
        "            st->inv_k0 = 1.0f / k0;\n"
        "        } else if (n_perturbs > 0u) {\n"
        "            set_st(st, ST_RANGE); return;\n"
        "        }\n"
        "        kinetics_out[1] = beff;\n"
        "        kinetics_out[2] = leff;\n"
        "        st->aux_val = beff;\n"
        "        atomic_store_explicit(&st->aux_count, n_perturbs, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void nuc_adj_pert_p1(\n"
        "    device const float *d_in [[buffer(0)]],\n"
        "    device const float *chi_in [[buffer(1)]],\n"
        "    device const float *phi_adj [[buffer(2)]],\n"
        "    device const float *phi_fwd [[buffer(3)]],\n"
        "    device const float *d_sr [[buffer(4)]],\n"
        "    device const float *d_nsf [[buffer(5)]],\n"
        "    device const float *d_diff [[buffer(6)]],\n"
        "    device const float *d_scat [[buffer(7)]],\n"
        "    device float4 *partials [[buffer(8)]],\n"
        "    device NuclearStat *st [[buffer(9)]],\n"
        "    constant NucPertP &P [[buffer(10)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]]) {\n"
        "    uint pid = P.p_start + tgid.y;\n"
        "    if (pid >= P.p_end) return;\n"
        "    uint nx = P.nx, ny = P.ny, nz = P.nz, G = P.G;\n"
        "    uint xy = nx * ny, nc = xy * nz, gnc = G * nc, g2nc = G * gnc;\n"
        "    uint n_blks = P.n_blks, stride = n_blks * 256u;\n"
        "    float inv_dx2 = 1.0f / (P.dx * P.dx);\n"
        "    float inv_dy2 = 1.0f / (P.dy * P.dy);\n"
        "    float inv_dz2 = 1.0f / (P.dz * P.dz);\n"
        "    df2 dF = df_make(0.0f), dL = df_make(0.0f);\n"
        "    bool bad_nf = false;\n"
        "    ulong p_off_g = ulong(pid) * gnc;\n"
        "    ulong p_off_g2 = ulong(pid) * g2nc;\n"
        "    for (uint id = tgid.x * 256u + tid; id < nc; id += stride) {\n"
        "        uint iz = id / xy, rem = id - iz * xy;\n"
        "        uint iy = rem / nx, ix = rem - iy * nx;\n"
        "        float sa = 0.0f, dsf = 0.0f;\n"
        "        for (uint g = 0u; g < G; g++) {\n"
        "            uint off = g * nc + id;\n"
        "            float pa = phi_adj[off], pf = phi_fwd[off];\n"
        "            if ((P.mask & 1u) != 0u) {\n"
        "                float v = d_sr[p_off_g + off];\n"
        "                if (!isfinite(v)) bad_nf = true;\n"
        "                else dL = df_add(dL, df_mulf(df_two_prod(pa, pf), v));\n"
        "            }\n"
        "            if ((P.mask & 2u) != 0u) {\n"
        "                float v = d_nsf[p_off_g + off];\n"
        "                if (!isfinite(v)) bad_nf = true;\n"
        "                else { sa = fma(chi_in[g], pa, sa); dsf = fma(v, pf, dsf); }\n"
        "            }\n"
        "            if ((P.mask & 4u) != 0u) {\n"
        "                float ddi = d_diff[p_off_g + off];\n"
        "                if (!isfinite(ddi)) { bad_nf = true; }\n"
        "                else if (!st_failed(st)) {\n"
        "                    float di = d_in[off];\n"
        "                    if (ix + 1u < nx) {\n"
        "                        float dj = d_in[off + 1u], ddj = d_diff[p_off_g + off + 1u];\n"
        "                        if (!isfinite(ddj)) bad_nf = true;\n"
        "                        else {\n"
        "                            float dm = max(di, dj);\n"
        "                            float ri = di / dm, rj = dj / dm, sr = ri + rj;\n"
        "                            float dDij = (2.0f * fma(rj * rj, ddi, (ri * ri) * ddj)) / (sr * sr);\n"
        "                            dL = df_add(dL, df_make((dDij * inv_dx2) * (pa - phi_adj[off + 1u]) * (pf - phi_fwd[off + 1u])));\n"
        "                        }\n"
        "                    }\n"
        "                    if (iy + 1u < ny) {\n"
        "                        float dj = d_in[off + nx], ddj = d_diff[p_off_g + off + nx];\n"
        "                        if (!isfinite(ddj)) bad_nf = true;\n"
        "                        else {\n"
        "                            float dm = max(di, dj);\n"
        "                            float ri = di / dm, rj = dj / dm, sr = ri + rj;\n"
        "                            float dDij = (2.0f * fma(rj * rj, ddi, (ri * ri) * ddj)) / (sr * sr);\n"
        "                            dL = df_add(dL, df_make((dDij * inv_dy2) * (pa - phi_adj[off + nx]) * (pf - phi_fwd[off + nx])));\n"
        "                        }\n"
        "                    }\n"
        "                    if (iz + 1u < nz) {\n"
        "                        float dj = d_in[off + xy], ddj = d_diff[p_off_g + off + xy];\n"
        "                        if (!isfinite(ddj)) bad_nf = true;\n"
        "                        else {\n"
        "                            float dm = max(di, dj);\n"
        "                            float ri = di / dm, rj = dj / dm, sr = ri + rj;\n"
        "                            float dDij = (2.0f * fma(rj * rj, ddi, (ri * ri) * ddj)) / (sr * sr);\n"
        "                            dL = df_add(dL, df_make((dDij * inv_dz2) * (pa - phi_adj[off + xy]) * (pf - phi_fwd[off + xy])));\n"
        "                        }\n"
        "                    }\n"
        "                    float bc_s = 0.0f;\n"
        "                    if (ix == 0u) bc_s += bc_dleak_dD(di, P.dx, P.bc[0], P.albedo[0]);\n"
        "                    if (ix + 1u == nx) bc_s += bc_dleak_dD(di, P.dx, P.bc[1], P.albedo[1]);\n"
        "                    if (iy == 0u) bc_s += bc_dleak_dD(di, P.dy, P.bc[2], P.albedo[2]);\n"
        "                    if (iy + 1u == ny) bc_s += bc_dleak_dD(di, P.dy, P.bc[3], P.albedo[3]);\n"
        "                    if (iz == 0u) bc_s += bc_dleak_dD(di, P.dz, P.bc[4], P.albedo[4]);\n"
        "                    if (iz + 1u == nz) bc_s += bc_dleak_dD(di, P.dz, P.bc[5], P.albedo[5]);\n"
        "                    if (bc_s != 0.0f) dL = df_add(dL, df_make(bc_s * ddi * pa * pf));\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if ((P.mask & 2u) != 0u) dF = df_add(dF, df_two_prod(sa, dsf));\n"
        "        if ((P.mask & 8u) != 0u) {\n"
        "            for (uint gf = 0u; gf < G; gf++) {\n"
        "                float pff = phi_fwd[gf * nc + id];\n"
        "                for (uint gt = 0u; gt < G; gt++) {\n"
        "                    float ds = d_scat[p_off_g2 + (gf * G + gt) * nc + id];\n"
        "                    if (!isfinite(ds)) bad_nf = true;\n"
        "                    else if (gf != gt) {\n"
        "                        float pat = phi_adj[gt * nc + id];\n"
        "                        dL = df_sub(dL, df_mulf(df_two_prod(pat, pff), ds));\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (bad_nf) set_st(st, ST_NONFINITE);\n"
        "    threadgroup df2 sm_f[256], sm_l[256];\n"
        "    sm_f[tid] = dF; sm_l[tid] = dL;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            sm_f[tid] = df_add(sm_f[tid], sm_f[tid + off]);\n"
        "            sm_l[tid] = df_add(sm_l[tid], sm_l[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        partials[tgid.y * n_blks + tgid.x] = float4(sm_f[0].hi, sm_f[0].lo, sm_l[0].hi, sm_l[0].lo);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void nuc_adj_pert_p2(\n"
        "    device const float4 *partials [[buffer(0)]],\n"
        "    device float *drho_out [[buffer(1)]],\n"
        "    device NuclearStat *st [[buffer(2)]],\n"
        "    constant NucPertP &P [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = st_failed(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint pid = P.p_start + tgid;\n"
        "    if (pid >= P.p_end) return;\n"
        "    uint n_blks = P.n_blks;\n"
        "    df2 dF = df_make(0.0f), dL = df_make(0.0f);\n"
        "    for (uint i = tid; i < n_blks; i += 256u) {\n"
        "        float4 v = partials[tgid * n_blks + i];\n"
        "        dF = df_add(dF, df_make2(v.x, v.y));\n"
        "        dL = df_add(dL, df_make2(v.z, v.w));\n"
        "    }\n"
        "    threadgroup df2 sm_f[256], sm_l[256];\n"
        "    sm_f[tid] = dF; sm_l[tid] = dL;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            sm_f[tid] = df_add(sm_f[tid], sm_f[tid + off]);\n"
        "            sm_l[tid] = df_add(sm_l[tid], sm_l[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        df2 num = df_sub(df_mulf(sm_f[0], st->inv_k0), sm_l[0]);\n"
        "        float drho = df_val(num) * st->inv_denom;\n"
        "        if (!isfinite(drho)) { set_st(st, ST_RANGE); return; }\n"
        "        drho_out[pid] = drho;\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 2:
// Pillar 2 (CRAM-16 Bateman Depletion) & Pillar 3 (Stiff 6-Group Kinetics)
// ---------------------------------------------------------------------------

static NSString *nuclear_metal_source_part2(void)
{
    static const char src[] =
        "// Exact Pusa (2011) CRAM-16 poles & residues split into (hi, lo) df2 pairs\n"
        "constant float k_cram_a0 = 2.1248537104952237e-16f;\n"
        "constant float k_th_re_hi[8] = {\n"
        "    -10.843917f, -5.2649713f,  5.9481521f,  3.5091035f,\n"
        "      6.4161777f,  1.4193759f,  4.9931746f, -1.4139285f\n"
        "};\n"
        "constant float k_th_re_lo[8] = {\n"
        "    -1.9114209e-07f, -8.3536249e-08f,  2.0209692e-07f,  7.1859560e-08f,\n"
        "    -5.0434003e-08f, -3.5754837e-09f,  1.9647281e-07f,  4.6870210e-08f\n"
        "};\n"
        "constant float k_th_im_hi[8] = {\n"
        "    19.277447f, 16.220221f,  3.5874574f,  8.4361992f,\n"
        "     1.1941224f, 10.925364f,  5.9968815f, 13.497725f\n"
        "};\n"
        "constant float k_th_im_lo[8] = {\n"
        "    -5.7367236e-07f,  9.2102215e-07f, -5.6626142e-08f, -2.0239535e-07f,\n"
        "    -3.9522022e-08f, -5.1904444e-08f,  2.3094801e-07f,  2.1260926e-07f\n"
        "};\n"
        "constant float k_al_re_hi[8] = {\n"
        "    -5.0901521e-07f,  2.1151741e-04f,  113.39775f,  15.059586f,\n"
        "    -64.500877f, -1.4793007f, -62.518391f,  4.1023135e-02f\n"
        "};\n"
        "constant float k_al_re_lo[8] = {\n"
        "    -1.0879045e-14f,  7.5030428e-12f,  9.2392522e-07f, -3.0005161e-07f,\n"
        "    -6.4337717e-07f,  2.5594851e-08f, -1.8087645e-06f,  1.6184426e-09f\n"
        "};\n"
        "constant float k_al_im_hi[8] = {\n"
        "    -2.4220018e-05f,  4.3892972e-03f,  101.94722f, -5.7514052f,\n"
        "   -224.59441f,  1.7686589f, -11.190391f, -1.5743466e-01f\n"
        "};\n"
        "constant float k_al_im_lo[8] = {\n"
        "     4.4832049e-13f, -2.5964112e-10f, -2.8424508e-06f, -3.8065785e-08f,\n"
        "     1.4307200e-06f, -4.3917929e-08f, -5.4480736e-07f, -1.1636446e-09f\n"
        "};\n"
        "\n"
        "inline float2 cmul(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "// Overflow/FTZ-safe complex reciprocal 1 / (a + ib)\n"
        "inline float2 safe_cinv(float2 a) {\n"
        "    float ax = fabs(a.x), ay = fabs(a.y);\n"
        "    float m = ax > ay ? ax : ay;\n"
        "    if (!(m > 0.0f) || !isfinite(m)) return float2(NAN, NAN);\n"
        "    float rx = a.x / m, ry = a.y / m;\n"
        "    float d = fma(rx, rx, ry * ry);\n"
        "    return float2((rx / d) / m, (-ry / d) / m);\n"
        "}\n"
        "\n"
        "kernel void nuc_dep_val_shared(\n"
        "    device const float *a_in [[buffer(0)]],\n"
        "    device const float *a_xs [[buffer(1)]],\n"
        "    device NuclearStat *st [[buffer(2)]],\n"
        "    constant NucDepP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint m2 = P.M * P.M;\n"
        "    if (gid >= m2) return;\n"
        "    if (!isfinite(a_in[gid]) || !isfinite(a_xs[gid])) set_st(st, ST_NONFINITE);\n"
        "}\n"
        "\n"
        "// Fast CRAM-16 kernel for M <= 32: 1 simdgroup (32 threads) per zone,\n"
        "// 2 simdgroups (64 threads) per TG -> 24 KiB TG SRAM.\n"
        "kernel void nuc_dep_cram16_sg32(\n"
        "    device const float *n0_in [[buffer(0)]],\n"
        "    device const float *a_in [[buffer(1)]],\n"
        "    device const float *a_xs [[buffer(2)]],\n"
        "    device const float *flux_in [[buffer(3)]],\n"
        "    device float *n_out [[buffer(4)]],\n"
        "    device float *tot_out [[buffer(5)]],\n"
        "    device NuclearStat *st [[buffer(6)]],\n"
        "    constant NucDepP &P [[buffer(7)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    uint sg = tid >> 5, lid = tid & 31u;\n"
        "    uint b = P.b_start + tgid * 2u + sg;\n"
        "    if (b >= P.b_end) return;\n"
        "    uint M = P.M, m2 = M * M;\n"
        "    bool flux_mode = (P.mode == 1u);\n"
        "\n"
        "    threadgroup float  sm_a[2][1024];  // 8 KiB: raw A_b\n"
        "    threadgroup float2 sm_lu[2][1024]; // 16 KiB: complex LU\n"
        "    threadgroup float  sm_n0[2][32];\n"
        "    threadgroup float2 sm_b[2][32];\n"
        "    threadgroup float2 sm_y0[2][32];\n"
        "    threadgroup uint   sm_piv[2][32];\n"
        "\n"
        "    uint loc_fl = 0u;\n"
        "    float flx = 0.0f;\n"
        "    if (flux_mode) {\n"
        "        flx = flux_in[b];\n"
        "        if (!isfinite(flx)) loc_fl |= ST_NONFINITE;\n"
        "        else if (flx < 0.0f) loc_fl |= ST_RANGE;\n"
        "    }\n"
        "    if (lid < M) {\n"
        "        float nv = n0_in[ulong(b) * M + lid];\n"
        "        if (!isfinite(nv)) loc_fl |= ST_NONFINITE;\n"
        "        else if (nv < 0.0f) loc_fl |= ST_RANGE;\n"
        "        sm_n0[sg][lid] = nv;\n"
        "    }\n"
        "    device const float *az = flux_mode ? a_in : (a_in + ulong(b) * m2);\n"
        "    for (uint e = lid; e < m2; e += 32u) {\n"
        "        float av = az[e];\n"
        "        if (!isfinite(av)) { loc_fl |= ST_NONFINITE; sm_a[sg][e] = 0.0f; continue; }\n"
        "        float val = av;\n"
        "        if (flux_mode) {\n"
        "            float xv = a_xs[e];\n"
        "            if (!isfinite(xv)) { loc_fl |= ST_NONFINITE; sm_a[sg][e] = 0.0f; continue; }\n"
        "            val = fma(flx, xv, av);\n"
        "        }\n"
        "        float prod = val * P.dt;\n"
        "        if (!isfinite(val) || !isfinite(prod)) loc_fl |= ST_RANGE;\n"
        "        sm_a[sg][e] = val;\n"
        "    }\n"
        "    loc_fl = simd_or(loc_fl);\n"
        "    if (loc_fl != 0u) {\n"
        "        if (lid == 0u) set_st(st, loc_fl);\n"
        "        return;\n"
        "    }\n"
        "    if (simd_any(st_failed(st))) return;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    df2 acc = (lid < M) ? df_two_prod(k_cram_a0, sm_n0[sg][lid]) : df_make(0.0f);\n"
        "    bool zone_bad = false;\n"
        "\n"
        "    for (uint pole = 0u; pole < 8u; pole++) {\n"
        "        float thr = k_th_re_hi[pole], thi = k_th_im_hi[pole];\n"
        "        for (uint e = lid; e < m2; e += 32u) {\n"
        "            uint r = e / M, c = e - r * M;\n"
        "            float v = sm_a[sg][e] * P.dt;\n"
        "            sm_lu[sg][e] = (r == c) ? float2(v - thr, -thi) : float2(v, 0.0f);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Partial-pivoting complex LU inside simdgroup\n"
        "        for (uint k = 0u; k < M; k++) {\n"
        "            float a2 = -1.0f;\n"
        "            uint idx_i = lid;\n"
        "            if (lid >= k && lid < M) {\n"
        "                float2 v = sm_lu[sg][lid * M + k];\n"
        "                a2 = 0.5f * fabs(v.x) + 0.5f * fabs(v.y);\n"
        "                if (!isfinite(a2)) a2 = -1.0f;\n"
        "            }\n"
        "            float best_a = a2;\n"
        "            uint best_r = idx_i;\n"
        "            for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "                float oa = simd_shuffle_xor(best_a, off);\n"
        "                uint  orow = simd_shuffle_xor(best_r, off);\n"
        "                if (oa > best_a || (oa == best_a && orow < best_r)) {\n"
        "                    best_a = oa; best_r = orow;\n"
        "                }\n"
        "            }\n"
        "            if (!(best_a > 0.0f) || !isfinite(best_a)) { zone_bad = true; break; }\n"
        "            if (lid == 0u) sm_piv[sg][k] = best_r;\n"
        "            if (best_r != k && lid < M) {\n"
        "                float2 tmp = sm_lu[sg][k * M + lid];\n"
        "                sm_lu[sg][k * M + lid] = sm_lu[sg][best_r * M + lid];\n"
        "                sm_lu[sg][best_r * M + lid] = tmp;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float2 inv_p = safe_cinv(sm_lu[sg][k * M + k]);\n"
        "            if (!isfinite(inv_p.x) || !isfinite(inv_p.y)) { zone_bad = true; break; }\n"
        "            if (lid > k && lid < M) {\n"
        "                sm_lu[sg][lid * M + k] = cmul(sm_lu[sg][lid * M + k], inv_p);\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid > k && lid < M) {\n"
        "                float2 ukj = sm_lu[sg][k * M + lid];\n"
        "                for (uint i = k + 1u; i < M; i++) {\n"
        "                    float2 lik = sm_lu[sg][i * M + k];\n"
        "                    float2 cur = sm_lu[sg][i * M + lid];\n"
        "                    sm_lu[sg][i * M + lid] = cur - cmul(lik, ukj);\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (zone_bad) break;\n"
        "\n"
        "        // Solve 1: LU * y0 = P * n0\n"
        "        if (lid < M) sm_b[sg][lid] = float2(sm_n0[sg][lid], 0.0f);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 0u) {\n"
        "            for (uint k = 0u; k < M; k++) {\n"
        "                uint pr = sm_piv[sg][k];\n"
        "                if (pr != k) { float2 t = sm_b[sg][k]; sm_b[sg][k] = sm_b[sg][pr]; sm_b[sg][pr] = t; }\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint j = 0u; j < M; j++) {\n"
        "            float2 bj = sm_b[sg][j];\n"
        "            if (lid > j && lid < M) sm_b[sg][lid] -= cmul(sm_lu[sg][lid * M + j], bj);\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint jj = M; jj > 0u; jj--) {\n"
        "            uint j = jj - 1u;\n"
        "            if (lid == j) {\n"
        "                sm_b[sg][j] = cmul(sm_b[sg][j], safe_cinv(sm_lu[sg][j * M + j]));\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float2 bj = sm_b[sg][j];\n"
        "            if (lid < j) sm_b[sg][lid] -= cmul(sm_lu[sg][lid * M + j], bj);\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (lid < M) sm_y0[sg][lid] = sm_b[sg][lid];\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // 1-step df2 iterative refinement: r = n0 - (A*dt - theta*I)*y0\n"
        "        if (lid < M) {\n"
        "            df2 rr = df_make(sm_n0[sg][lid]), ri = df_make(0.0f);\n"
        "            df2 th_r = df_make2(k_th_re_hi[pole], k_th_re_lo[pole]);\n"
        "            df2 th_i = df_make2(k_th_im_hi[pole], k_th_im_lo[pole]);\n"
        "            for (uint j = 0u; j < M; j++) {\n"
        "                float2 yj = sm_y0[sg][j];\n"
        "                df2 mij = df_two_prod(sm_a[sg][lid * M + j], P.dt);\n"
        "                if (j == lid) {\n"
        "                    df2 dr = df_sub(mij, th_r);\n"
        "                    // (dr - i*th_i) * (yj.x + i*yj.y)\n"
        "                    df2 tr = df_add(df_mulf(dr, yj.x), df_mulf(th_i, yj.y));\n"
        "                    df2 ti = df_sub(df_mulf(dr, yj.y), df_mulf(th_i, yj.x));\n"
        "                    rr = df_sub(rr, tr);\n"
        "                    ri = df_sub(ri, ti);\n"
        "                } else {\n"
        "                    rr = df_sub(rr, df_mulf(mij, yj.x));\n"
        "                    ri = df_sub(ri, df_mulf(mij, yj.y));\n"
        "                }\n"
        "            }\n"
        "            sm_b[sg][lid] = float2(df_val(rr), df_val(ri));\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // Solve 2: LU * dy = P * r\n"
        "        if (lid == 0u) {\n"
        "            for (uint k = 0u; k < M; k++) {\n"
        "                uint pr = sm_piv[sg][k];\n"
        "                if (pr != k) { float2 t = sm_b[sg][k]; sm_b[sg][k] = sm_b[sg][pr]; sm_b[sg][pr] = t; }\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint j = 0u; j < M; j++) {\n"
        "            float2 bj = sm_b[sg][j];\n"
        "            if (lid > j && lid < M) sm_b[sg][lid] -= cmul(sm_lu[sg][lid * M + j], bj);\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint jj = M; jj > 0u; jj--) {\n"
        "            uint j = jj - 1u;\n"
        "            if (lid == j) {\n"
        "                sm_b[sg][j] = cmul(sm_b[sg][j], safe_cinv(sm_lu[sg][j * M + j]));\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float2 bj = sm_b[sg][j];\n"
        "            if (lid < j) sm_b[sg][lid] -= cmul(sm_lu[sg][lid * M + j], bj);\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (lid < M) {\n"
        "            float2 y0 = sm_y0[sg][lid], dy = sm_b[sg][lid];\n"
        "            if (!isfinite(y0.x) || !isfinite(y0.y) || !isfinite(dy.x) || !isfinite(dy.y)) {\n"
        "                zone_bad = true;\n"
        "            } else {\n"
        "                df2 yr = df_two_sum(y0.x, dy.x), yi = df_two_sum(y0.y, dy.y);\n"
        "                df2 ar = df_make2(k_al_re_hi[pole], k_al_re_lo[pole]);\n"
        "                df2 ai = df_make2(k_al_im_hi[pole], k_al_im_lo[pole]);\n"
        "                df2 term = df_sub(df_mul(ar, yr), df_mul(ai, yi));\n"
        "                acc = df_add(acc, df_mulf(term, 2.0f));\n"
        "            }\n"
        "        }\n"
        "        zone_bad = simd_any(zone_bad);\n"
        "        if (zone_bad) break;\n"
        "    }\n"
        "    if (zone_bad) {\n"
        "        if (lid == 0u) set_st(st, ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    float val = 0.0f;\n"
        "    if (lid < M) {\n"
        "        val = df_val(acc);\n"
        "        if (!isfinite(val)) zone_bad = true;\n"
        "        else if ((P.mask & 1u) != 0u && val < 0.0f) val = 0.0f;\n"
        "    }\n"
        "    zone_bad = simd_any(zone_bad);\n"
        "    if (zone_bad) {\n"
        "        if (lid == 0u) set_st(st, ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    if (lid < M) n_out[ulong(b) * M + lid] = val;\n"
        "    float zsum = simd_sum(lid < M ? val : 0.0f);\n"
        "    if (lid == 0u && (P.mask & 2u) != 0u) {\n"
        "        if (!isfinite(zsum)) set_st(st, ST_RANGE);\n"
        "        else tot_out[b] = zsum;\n"
        "    }\n"
        "    if (lid == 0u) max_it(st, 8u);\n"
        "}\n"
        "\n"
        "// General CRAM-16 kernel for 32 < M <= 64: TG = 64 (2 simdgroups) per TG\n"
        "// using persistent grid-stride loop and per-TG device LU workspace.\n"
        "kernel void nuc_dep_cram16_tg64(\n"
        "    device const float *n0_in [[buffer(0)]],\n"
        "    device const float *a_in [[buffer(1)]],\n"
        "    device const float *a_xs [[buffer(2)]],\n"
        "    device const float *flux_in [[buffer(3)]],\n"
        "    device float *n_out [[buffer(4)]],\n"
        "    device float *tot_out [[buffer(5)]],\n"
        "    device float2 *lu_ws [[buffer(6)]],\n"
        "    device NuclearStat *st [[buffer(7)]],\n"
        "    constant NucDepP &P [[buffer(8)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    uint M = P.M, m2 = M * M;\n"
        "    bool flux_mode = (P.mode == 1u);\n"
        "    device float2 *lu = lu_ws + ulong(tgid) * 4096ul;\n"
        "    threadgroup float  sm_a[4096]; // 16 KiB raw A_b\n"
        "    threadgroup float  sm_n0[64];\n"
        "    threadgroup float2 sm_b[64], sm_y0[64];\n"
        "    threadgroup uint   sm_piv[64];\n"
        "    threadgroup float  sm_pmax[64];\n"
        "    threadgroup uint   sm_prow[64];\n"
        "    threadgroup uint   sm_fl[64];\n"
        "\n"
        "    for (uint b = P.b_start + tgid; b < P.b_end; b += P.n_tgs) {\n"
        "        uint fl = 0u;\n"
        "        float flx = 0.0f;\n"
        "        if (flux_mode) {\n"
        "            flx = flux_in[b];\n"
        "            if (!isfinite(flx)) fl |= ST_NONFINITE;\n"
        "            else if (flx < 0.0f) fl |= ST_RANGE;\n"
        "        }\n"
        "        if (tid < M) {\n"
        "            float nv = n0_in[ulong(b) * M + tid];\n"
        "            if (!isfinite(nv)) fl |= ST_NONFINITE;\n"
        "            else if (nv < 0.0f) fl |= ST_RANGE;\n"
        "            sm_n0[tid] = nv;\n"
        "        }\n"
        "        device const float *az = flux_mode ? a_in : (a_in + ulong(b) * m2);\n"
        "        for (uint e = tid; e < m2; e += 64u) {\n"
        "            float av = az[e];\n"
        "            if (!isfinite(av)) { fl |= ST_NONFINITE; sm_a[e] = 0.0f; continue; }\n"
        "            float val = av;\n"
        "            if (flux_mode) {\n"
        "                float xv = a_xs[e];\n"
        "                if (!isfinite(xv)) { fl |= ST_NONFINITE; sm_a[e] = 0.0f; continue; }\n"
        "                val = fma(flx, xv, av);\n"
        "            }\n"
        "            float prod = val * P.dt;\n"
        "            if (!isfinite(val) || !isfinite(prod)) fl |= ST_RANGE;\n"
        "            sm_a[e] = val;\n"
        "        }\n"
        "        sm_fl[tid] = fl;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint off = 32u; off > 0u; off >>= 1u) {\n"
        "            if (tid < off) sm_fl[tid] |= sm_fl[tid + off];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (sm_fl[0] != 0u) {\n"
        "            if (tid == 0u) set_st(st, sm_fl[0]);\n"
        "            continue;\n"
        "        }\n"
        "        if (tid == 0u) sm_fl[0] = st_failed(st) ? 1u : 0u;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sm_fl[0] != 0u) continue;\n"
        "\n"
        "        df2 acc = (tid < M) ? df_two_prod(k_cram_a0, sm_n0[tid]) : df_make(0.0f);\n"
        "        uint zbad = 0u;\n"
        "        for (uint pole = 0u; pole < 8u; pole++) {\n"
        "            float thr = k_th_re_hi[pole], thi = k_th_im_hi[pole];\n"
        "            for (uint e = tid; e < m2; e += 64u) {\n"
        "                uint r = e / M, c = e - r * M;\n"
        "                float v = sm_a[e] * P.dt;\n"
        "                lu[e] = (r == c) ? float2(v - thr, -thi) : float2(v, 0.0f);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "            for (uint k = 0u; k < M; k++) {\n"
        "                float a2 = -1.0f;\n"
        "                if (tid >= k && tid < M) {\n"
        "                    float2 v = lu[tid * M + k];\n"
        "                    a2 = 0.5f * fabs(v.x) + 0.5f * fabs(v.y);\n"
        "                    if (!isfinite(a2)) a2 = -1.0f;\n"
        "                }\n"
        "                sm_pmax[tid] = a2; sm_prow[tid] = tid;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint off = 32u; off > 0u; off >>= 1u) {\n"
        "                    if (tid < off) {\n"
        "                        float oa = sm_pmax[tid + off]; uint orow = sm_prow[tid + off];\n"
        "                        if (oa > sm_pmax[tid] || (oa == sm_pmax[tid] && orow < sm_prow[tid])) {\n"
        "                            sm_pmax[tid] = oa; sm_prow[tid] = orow;\n"
        "                        }\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "                if (!(sm_pmax[0] > 0.0f) || !isfinite(sm_pmax[0])) { zbad = 1u; break; }\n"
        "                uint pr = sm_prow[0];\n"
        "                if (tid == 0u) sm_piv[k] = pr;\n"
        "                if (pr != k && tid < M) {\n"
        "                    float2 tmp = lu[k * M + tid];\n"
        "                    lu[k * M + tid] = lu[pr * M + tid];\n"
        "                    lu[pr * M + tid] = tmp;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                float2 inv_p = safe_cinv(lu[k * M + k]);\n"
        "                if (!isfinite(inv_p.x) || !isfinite(inv_p.y)) { zbad = 1u; break; }\n"
        "                if (tid > k && tid < M) lu[tid * M + k] = cmul(lu[tid * M + k], inv_p);\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                if (tid > k && tid < M) {\n"
        "                    float2 ukj = lu[k * M + tid];\n"
        "                    for (uint i = k + 1u; i < M; i++) {\n"
        "                        lu[i * M + tid] -= cmul(lu[i * M + k], ukj);\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (zbad != 0u) break;\n"
        "\n"
        "            if (tid < M) sm_b[tid] = float2(sm_n0[tid], 0.0f);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) {\n"
        "                for (uint k = 0u; k < M; k++) {\n"
        "                    uint pr = sm_piv[k];\n"
        "                    if (pr != k) { float2 t = sm_b[k]; sm_b[k] = sm_b[pr]; sm_b[pr] = t; }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint j = 0u; j < M; j++) {\n"
        "                float2 bj = sm_b[j];\n"
        "                if (tid > j && tid < M) sm_b[tid] -= cmul(lu[tid * M + j], bj);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            for (uint jj = M; jj > 0u; jj--) {\n"
        "                uint j = jj - 1u;\n"
        "                if (tid == j) sm_b[j] = cmul(sm_b[j], safe_cinv(lu[j * M + j]));\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float2 bj = sm_b[j];\n"
        "                if (tid < j) sm_b[tid] -= cmul(lu[tid * M + j], bj);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (tid < M) sm_y0[tid] = sm_b[tid];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "            if (tid < M) {\n"
        "                df2 rr = df_make(sm_n0[tid]), ri = df_make(0.0f);\n"
        "                df2 th_r = df_make2(k_th_re_hi[pole], k_th_re_lo[pole]);\n"
        "                df2 th_i = df_make2(k_th_im_hi[pole], k_th_im_lo[pole]);\n"
        "                for (uint j = 0u; j < M; j++) {\n"
        "                    float2 yj = sm_y0[j];\n"
        "                    df2 mij = df_two_prod(sm_a[tid * M + j], P.dt);\n"
        "                    if (j == tid) {\n"
        "                        df2 dr = df_sub(mij, th_r);\n"
        "                        rr = df_sub(rr, df_add(df_mulf(dr, yj.x), df_mulf(th_i, yj.y)));\n"
        "                        ri = df_sub(ri, df_sub(df_mulf(dr, yj.y), df_mulf(th_i, yj.x)));\n"
        "                    } else {\n"
        "                        rr = df_sub(rr, df_mulf(mij, yj.x));\n"
        "                        ri = df_sub(ri, df_mulf(mij, yj.y));\n"
        "                    }\n"
        "                }\n"
        "                sm_b[tid] = float2(df_val(rr), df_val(ri));\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) {\n"
        "                for (uint k = 0u; k < M; k++) {\n"
        "                    uint pr = sm_piv[k];\n"
        "                    if (pr != k) { float2 t = sm_b[k]; sm_b[k] = sm_b[pr]; sm_b[pr] = t; }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint j = 0u; j < M; j++) {\n"
        "                float2 bj = sm_b[j];\n"
        "                if (tid > j && tid < M) sm_b[tid] -= cmul(lu[tid * M + j], bj);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            for (uint jj = M; jj > 0u; jj--) {\n"
        "                uint j = jj - 1u;\n"
        "                if (tid == j) sm_b[j] = cmul(sm_b[j], safe_cinv(lu[j * M + j]));\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float2 bj = sm_b[j];\n"
        "                if (tid < j) sm_b[tid] -= cmul(lu[tid * M + j], bj);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            uint lb = 0u;\n"
        "            if (tid < M) {\n"
        "                float2 y0 = sm_y0[tid], dy = sm_b[tid];\n"
        "                if (!isfinite(y0.x) || !isfinite(y0.y) || !isfinite(dy.x) || !isfinite(dy.y)) {\n"
        "                    lb = 1u;\n"
        "                } else {\n"
        "                    df2 yr = df_two_sum(y0.x, dy.x), yi = df_two_sum(y0.y, dy.y);\n"
        "                    df2 ar = df_make2(k_al_re_hi[pole], k_al_re_lo[pole]);\n"
        "                    df2 ai = df_make2(k_al_im_hi[pole], k_al_im_lo[pole]);\n"
        "                    acc = df_add(acc, df_mulf(df_sub(df_mul(ar, yr), df_mul(ai, yi)), 2.0f));\n"
        "                }\n"
        "            }\n"
        "            sm_fl[tid] = lb;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint off = 32u; off > 0u; off >>= 1u) {\n"
        "                if (tid < off) sm_fl[tid] |= sm_fl[tid + off];\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (sm_fl[0] != 0u) { zbad = 1u; break; }\n"
        "        }\n"
        "        float val = 0.0f;\n"
        "        uint obad = zbad;\n"
        "        if (zbad == 0u && tid < M) {\n"
        "            val = df_val(acc);\n"
        "            if (!isfinite(val)) obad = 1u;\n"
        "            else if ((P.mask & 1u) != 0u && val < 0.0f) val = 0.0f;\n"
        "        }\n"
        "        sm_fl[tid] = obad;\n"
        "        sm_pmax[tid] = (tid < M && obad == 0u) ? val : 0.0f;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint off = 32u; off > 0u; off >>= 1u) {\n"
        "            if (tid < off) { sm_fl[tid] |= sm_fl[tid + off]; sm_pmax[tid] += sm_pmax[tid + off]; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (sm_fl[0] != 0u) {\n"
        "            if (tid == 0u) set_st(st, ST_RANGE);\n"
        "            continue;\n"
        "        }\n"
        "        if (tid < M) n_out[ulong(b) * M + tid] = val;\n"
        "        if (tid == 0u && (P.mask & 2u) != 0u) {\n"
        "            if (!isfinite(sm_pmax[0])) set_st(st, ST_RANGE);\n"
        "            else tot_out[b] = sm_pmax[0];\n"
        "        }\n"
        "        if (tid == 0u) max_it(st, 8u);\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 3: Stiff 6-Group Reactor Kinetics (TR-BDF2 + BDF2-Newton)\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "kernel void nuc_kin_val_global(\n"
        "    device const float *beta_in [[buffer(0)]],\n"
        "    device const float *lambda_in [[buffer(1)]],\n"
        "    device NuclearStat *st [[buffer(2)]],\n"
        "    uint tid [[thread_position_in_grid]]) {\n"
        "    if (tid != 0u) return;\n"
        "    uint fl = 0u;\n"
        "    for (uint i = 0u; i < 6u; i++) {\n"
        "        float b = beta_in[i], l = lambda_in[i];\n"
        "        if (!isfinite(b) || !isfinite(l)) fl |= ST_NONFINITE;\n"
        "        else {\n"
        "            if (b < 0.0f || l < 0.0f) fl |= ST_RANGE;\n"
        "            if (b > 0.0f && !(l > 0.0f)) fl |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) set_st(st, fl);\n"
        "}\n"
        "\n"
        "inline bool kin_newton_gpu(\n"
        "    df2 bn, thread const df2 bC[6], df2 bT, float hs, float rho_e, float src,\n"
        "    constant NucKinP &P, thread const float beta[6], thread const float lam[6],\n"
        "    float beta_tot, thread df2 &n_io, thread df2 C_io[6], thread df2 &dT_io) {\n"
        "    float di[6], sum_bd = 0.0f;\n"
        "    for (uint i = 0u; i < 6u; i++) {\n"
        "        di[i] = 1.0f / fma(hs, lam[i], 1.0f);\n"
        "        sum_bd = fma(beta[i], di[i], sum_bd);\n"
        "    }\n"
        "    float dTf = 1.0f / fma(hs, P.hc_m, 1.0f);\n"
        "    df2 n = n_io, dT = dT_io;\n"
        "    df2 C[6];\n"
        "    for (uint i = 0u; i < 6u; i++) C[i] = C_io[i];\n"
        "    for (uint it = 0u; it < 8u; it++) {\n"
        "        float nf = df_val(n), dTf_v = df_val(dT);\n"
        "        if (!isfinite(nf) || !isfinite(dTf_v)) return false;\n"
        "        float T = P.t_ref + dTf_v;\n"
        "        if (!(T > 0.0f) || !isfinite(T)) T = 1e-30f;\n"
        "        float sqT = sqrt(T);\n"
        "        float dsqT = dTf_v / (sqT + P.sq_t0);\n"
        "        float rho = fma(P.aD, dsqT, rho_e);\n"
        "        df2 sum_lC = df_make(0.0f);\n"
        "        for (uint i = 0u; i < 6u; i++) sum_lC = df_add(sum_lC, df_mulf(C[i], lam[i]));\n"
        "        df2 fn = df_add(df_mulf(n, (rho - beta_tot) * P.inv_lam), df_add(sum_lC, df_make(src)));\n"
        "        df2 fT = df_sub(df_mulf(n, P.kap_m), df_mulf(dT, P.hc_m));\n"
        "        float rn = df_val(df_sub(bn, df_sub(n, df_mulf(fn, hs))));\n"
        "        float rT = df_val(df_sub(bT, df_sub(dT, df_mulf(fT, hs))));\n"
        "        float sum_ldr = 0.0f, rC[6];\n"
        "        for (uint i = 0u; i < 6u; i++) {\n"
        "            df2 fCi = df_sub(df_mulf(n, beta[i] * P.inv_lam), df_mulf(C[i], lam[i]));\n"
        "            rC[i] = df_val(df_sub(bC[i], df_sub(C[i], df_mulf(fCi, hs))));\n"
        "            sum_ldr = fma(lam[i] * di[i], rC[i], sum_ldr);\n"
        "        }\n"
        "        float gT = (0.5f * P.aD * nf * P.inv_lam) / sqT;\n"
        "        float Dsch = 1.0f - hs * rho * P.inv_lam + hs * P.inv_lam * sum_bd -\n"
        "                     (hs * hs) * gT * P.kap_m * dTf;\n"
        "        if (fabs(Dsch) < 1e-30f || !isfinite(Dsch)) return false;\n"
        "        float Rsch = rn + hs * sum_ldr + hs * gT * dTf * rT;\n"
        "        float dn = Rsch / Dsch;\n"
        "        float ddT = dTf * fma(hs * P.kap_m, dn, rT);\n"
        "        if (!isfinite(dn) || !isfinite(ddT)) return false;\n"
        "        if (P.t_ref + dTf_v + ddT <= 0.0f) {\n"
        "            float sc = 0.5f * (P.t_ref + dTf_v) / (-ddT);\n"
        "            if (sc < 0.0f) sc = 0.0f;\n"
        "            if (sc > 1.0f) sc = 1.0f;\n"
        "            dn *= sc; ddT *= sc;\n"
        "        }\n"
        "        n = df_add(n, df_make(dn));\n"
        "        dT = df_add(dT, df_make(ddT));\n"
        "        for (uint i = 0u; i < 6u; i++) {\n"
        "            float dci = di[i] * fma(hs * P.inv_lam * beta[i], dn, rC[i]);\n"
        "            C[i] = df_add(C[i], df_make(dci));\n"
        "        }\n"
        "        float an = fabs(df_val(n)); an = an > 1.0f ? an : 1.0f;\n"
        "        float aT = P.t_ref + fabs(df_val(dT)); aT = aT > 1.0f ? aT : 1.0f;\n"
        "        if (fabs(dn) <= 1e-7f * an && fabs(ddT) <= 1e-7f * aT) break;\n"
        "    }\n"
        "    if (!isfinite(df_val(n)) || !isfinite(df_val(dT)) || !(P.t_ref + df_val(dT) > 0.0f)) return false;\n"
        "    for (uint i = 0u; i < 6u; i++) { if (!isfinite(df_val(C[i]))) return false; }\n"
        "    n_io = n; dT_io = dT;\n"
        "    for (uint i = 0u; i < 6u; i++) C_io[i] = C[i];\n"
        "    return true;\n"
        "}\n"
        "\n"
        "kernel void nuc_kin_solve(\n"
        "    device const float *y0_in [[buffer(0)]],\n"
        "    device const float *beta_in [[buffer(1)]],\n"
        "    device const float *lambda_in [[buffer(2)]],\n"
        "    device const float *rho_in [[buffer(3)]],\n"
        "    device const float *rho_tab_in [[buffer(4)]],\n"
        "    device float *y_out [[buffer(5)]],\n"
        "    device float *peak_out [[buffer(6)]],\n"
        "    device float *energy_out [[buffer(7)]],\n"
        "    device float *trace_out [[buffer(8)]],\n"
        "    device NuclearStat *st [[buffer(9)]],\n"
        "    constant NucKinP &P [[buffer(10)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint b = P.b_start + gid;\n"
        "    if (b >= P.b_end) return;\n"
        "    uint nt = P.n_steps;\n"
        "    bool has_tab = (P.mask & 2u) != 0u;\n"
        "    device const float *y0 = y0_in + ulong(b) * 8ul;\n"
        "    device const float *rp = rho_in + ulong(b) * 4ul;\n"
        "    device const float *rtab = has_tab ? (rho_tab_in + ulong(b) * (nt + 1u)) : nullptr;\n"
        "    uint fl = 0u;\n"
        "    float yv[8], rpv[4];\n"
        "    for (uint i = 0u; i < 8u; i++) { yv[i] = y0[i]; if (!isfinite(yv[i])) fl |= ST_NONFINITE; }\n"
        "    for (uint i = 0u; i < 4u; i++) { rpv[i] = rp[i]; if (!isfinite(rpv[i])) fl |= ST_NONFINITE; }\n"
        "    if (has_tab) {\n"
        "        for (uint k = 0u; k <= nt; k++) { if (!isfinite(rtab[k])) { fl |= ST_NONFINITE; break; } }\n"
        "    }\n"
        "    if ((fl & ST_NONFINITE) != 0u) { set_st(st, ST_NONFINITE); return; }\n"
        "    if (yv[0] < 0.0f || !(yv[7] > 0.0f) || rpv[2] < 0.0f || rpv[3] < 0.0f) fl |= ST_RANGE;\n"
        "    for (uint i = 1u; i <= 6u; i++) { if (yv[i] < 0.0f) fl |= ST_RANGE; }\n"
        "    if (fl != 0u) { set_st(st, fl); return; }\n"
        "    if (st_failed(st)) return;\n"
        "\n"
        "    float beta[6], lam[6], btot = 0.0f;\n"
        "    for (uint i = 0u; i < 6u; i++) { beta[i] = beta_in[i]; lam[i] = lambda_in[i]; btot += beta[i]; }\n"
        "    df2 n = df_make(yv[0]), dT = df_sub(df_make(yv[7]), df_make(P.t_ref)), E = df_make(0.0f);\n"
        "    df2 C[6];\n"
        "    bool init_eq = (P.mask & 1u) != 0u;\n"
        "    for (uint i = 0u; i < 6u; i++) {\n"
        "        if (init_eq) C[i] = (beta[i] > 0.0f && lam[i] > 0.0f) ? df_make((beta[i] * P.inv_lam / lam[i]) * yv[0]) : df_make(0.0f);\n"
        "        else C[i] = df_make(yv[1u + i]);\n"
        "    }\n"
        "    float r0 = rpv[0], ramp = rpv[1], tramp = rpv[2], src = rpv[3];\n"
        "    float peak_n = yv[0];\n"
        "\n"
        "    // Step 0: TR-BDF2\n"
        "    float rho0 = has_tab ? rtab[0] : r0;\n"
        "    float rho1 = has_tab ? rtab[1] : fma(ramp, min(P.dt, tramp), r0);\n"
        "    float rhog = has_tab ? fma(P.gam, rho1 - rho0, rho0) : fma(ramp, min(P.gam * P.dt, tramp), r0);\n"
        "    float sqT0 = sqrt(yv[7]);\n"
        "    float rho_i = fma(P.aD, df_val(dT) / (sqT0 + P.sq_t0), rho0);\n"
        "    df2 sum_lC0 = df_make(0.0f);\n"
        "    for (uint i = 0u; i < 6u; i++) sum_lC0 = df_add(sum_lC0, df_mulf(C[i], lam[i]));\n"
        "    df2 fn0 = df_add(df_mulf(n, (rho_i - btot) * P.inv_lam), df_add(sum_lC0, df_make(src)));\n"
        "    df2 fT0 = df_sub(df_mulf(n, P.kap_m), df_mulf(dT, P.hc_m));\n"
        "    df2 bn = df_add(n, df_mulf(fn0, P.hs0));\n"
        "    df2 bT = df_add(dT, df_mulf(fT0, P.hs0));\n"
        "    df2 bC[6];\n"
        "    for (uint i = 0u; i < 6u; i++) {\n"
        "        df2 fCi0 = df_sub(df_mulf(n, beta[i] * P.inv_lam), df_mulf(C[i], lam[i]));\n"
        "        bC[i] = df_add(C[i], df_mulf(fCi0, P.hs0));\n"
        "    }\n"
        "    df2 ng = n, dTg = dT, Cg[6];\n"
        "    for (uint i = 0u; i < 6u; i++) Cg[i] = C[i];\n"
        "    if (!kin_newton_gpu(bn, bC, bT, P.hs0, rhog, src, P, beta, lam, btot, ng, Cg, dTg)) {\n"
        "        set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    df2 Eg = df_add(E, df_mulf(df_add(n, ng), P.hs0 * P.kap));\n"
        "    bn = df_sub(df_mulf(ng, P.w1), df_mulf(n, P.w0));\n"
        "    bT = df_sub(df_mulf(dTg, P.w1), df_mulf(dT, P.w0));\n"
        "    for (uint i = 0u; i < 6u; i++) bC[i] = df_sub(df_mulf(Cg[i], P.w1), df_mulf(C[i], P.w0));\n"
        "    df2 n1 = ng, dT1 = dTg, C1[6];\n"
        "    for (uint i = 0u; i < 6u; i++) C1[i] = Cg[i];\n"
        "    if (!kin_newton_gpu(bn, bC, bT, P.hs0, rho1, src, P, beta, lam, btot, n1, C1, dT1)) {\n"
        "        set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    df2 E1 = df_add(df_sub(df_mulf(Eg, P.w1), df_mulf(E, P.w0)), df_mulf(n1, P.hs0 * P.kap));\n"
        "    df2 n_prev = n, dT_prev = dT, E_prev = E, C_prev[6];\n"
        "    for (uint i = 0u; i < 6u; i++) C_prev[i] = C[i];\n"
        "    n = n1; dT = dT1; E = E1;\n"
        "    for (uint i = 0u; i < 6u; i++) C[i] = C1[i];\n"
        "    float nf1 = df_val(n);\n"
        "    if (nf1 > peak_n) peak_n = nf1;\n"
        "    if ((P.mask & 16u) != 0u) trace_out[ulong(b) * nt] = nf1;\n"
        "\n"
        "    // Steps 1 .. nt-1: L-stable BDF2-Newton\n"
        "    const float c43 = 4.0f / 3.0f, c13 = 1.0f / 3.0f;\n"
        "    for (uint k = 1u; k < nt; k++) {\n"
        "        float tk = float(k + 1u) * P.dt;\n"
        "        float rhok = has_tab ? rtab[k + 1u] : fma(ramp, min(tk, tramp), r0);\n"
        "        bn = df_sub(df_mulf(n, c43), df_mulf(n_prev, c13));\n"
        "        bT = df_sub(df_mulf(dT, c43), df_mulf(dT_prev, c13));\n"
        "        for (uint i = 0u; i < 6u; i++) bC[i] = df_sub(df_mulf(C[i], c43), df_mulf(C_prev[i], c13));\n"
        "        df2 nn = n, dTn = dT, Cn[6];\n"
        "        for (uint i = 0u; i < 6u; i++) Cn[i] = C[i];\n"
        "        if (!kin_newton_gpu(bn, bC, bT, P.h2, rhok, src, P, beta, lam, btot, nn, Cn, dTn)) {\n"
        "            set_st(st, ST_RANGE); return;\n"
        "        }\n"
        "        df2 En = df_add(df_sub(df_mulf(E, c43), df_mulf(E_prev, c13)), df_mulf(nn, P.h2 * P.kap));\n"
        "        n_prev = n; dT_prev = dT; E_prev = E;\n"
        "        for (uint i = 0u; i < 6u; i++) C_prev[i] = C[i];\n"
        "        n = nn; dT = dTn; E = En;\n"
        "        for (uint i = 0u; i < 6u; i++) C[i] = Cn[i];\n"
        "        float nfk = df_val(n);\n"
        "        if (nfk > peak_n) peak_n = nfk;\n"
        "        if ((P.mask & 16u) != 0u) trace_out[ulong(b) * nt + k] = nfk;\n"
        "    }\n"
        "    float out8[8];\n"
        "    out8[0] = df_val(n);\n"
        "    for (uint i = 0u; i < 6u; i++) out8[1u + i] = df_val(C[i]);\n"
        "    out8[7] = df_val(df_add(df_make(P.t_ref), dT));\n"
        "    float ef = df_val(E);\n"
        "    for (uint i = 0u; i < 8u; i++) { if (!isfinite(out8[i])) { set_st(st, ST_RANGE); return; } }\n"
        "    if (!isfinite(peak_n) || !isfinite(ef)) { set_st(st, ST_RANGE); return; }\n"
        "    device float *yo = y_out + ulong(b) * 8ul;\n"
        "    for (uint i = 0u; i < 8u; i++) yo[i] = out8[i];\n"
        "    if ((P.mask & 4u) != 0u) peak_out[b] = peak_n;\n"
        "    if ((P.mask & 8u) != 0u) energy_out[b] = ef;\n"
        "    if (gid == 0u) max_it(st, nt);\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 3:
// Pillar 4 (3D Two-Group NEM) & Pillar 5 (Coupled Thermal-Hydraulic Subchannel)
// ---------------------------------------------------------------------------

static NSString *nuclear_metal_source_part3(void)
{
    static const char src[] =
        "// -------------------------------------------------------------------\n"
        "// Pillar 4: 3D Two-Group 4th-Order Nodal Expansion Method (NEM-CMFD)\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "inline float nem_adf(device const float *adf_in, bool has_adf, uint g,\n"
        "                     uint face, uint id, uint nn) {\n"
        "    if (!has_adf) return 1.0f;\n"
        "    return adf_in[(g * 6u + face) * nn + id];\n"
        "}\n"
        "inline float nem_ghost_lp(float lc, float dv, float h, uint bc, float alb) {\n"
        "    if (bc == 1u) return lc;\n"
        "    if (bc == 0u) return -lc;\n"
        "    float gam = bc_gamma(bc, alb);\n"
        "    float den = 2.0f * dv + h * gam;\n"
        "    return den > 0.0f ? lc * ((2.0f * dv - h * gam) / den) : 0.0f;\n"
        "}\n"
        "\n"
        "kernel void nuc_nem_val_init(\n"
        "    device const float *d_in [[buffer(0)]],\n"
        "    device const float *sr_in [[buffer(1)]],\n"
        "    device const float *nsf_in [[buffer(2)]],\n"
        "    device const float *s12_in [[buffer(3)]],\n"
        "    device const float *s21_in [[buffer(4)]],\n"
        "    device const float *adf_in [[buffer(5)]],\n"
        "    device float *phi_out [[buffer(6)]],\n"
        "    device NuclearStat *st [[buffer(7)]],\n"
        "    constant NucNemP &P [[buffer(8)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint nn = P.nx * P.ny * P.nz, gnn = 2u * nn;\n"
        "    uint fl = 0u;\n"
        "    df2 nsf_s = df_make(0.0f);\n"
        "    for (uint i = tid; i < gnn; i += 256u) {\n"
        "        float dv = d_in[i], sv = sr_in[i], nv = nsf_in[i];\n"
        "        if (!isfinite(dv) || !isfinite(sv) || !isfinite(nv)) fl |= ST_NONFINITE;\n"
        "        else if (!(dv > 0.0f) || sv < 0.0f || nv < 0.0f) fl |= ST_RANGE;\n"
        "        else nsf_s = df_add(nsf_s, df_make(nv));\n"
        "        phi_out[i] = 1.0f;\n"
        "    }\n"
        "    for (uint i = tid; i < nn; i += 256u) {\n"
        "        float v = s12_in[i];\n"
        "        if (!isfinite(v)) fl |= ST_NONFINITE;\n"
        "        else if (v < 0.0f) fl |= ST_RANGE;\n"
        "        if ((P.mask & 1u) != 0u) {\n"
        "            float v2 = s21_in[i];\n"
        "            if (!isfinite(v2)) fl |= ST_NONFINITE;\n"
        "            else if (v2 < 0.0f) fl |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    if ((P.mask & 2u) != 0u) {\n"
        "        uint tot = 12u * nn;\n"
        "        for (uint i = tid; i < tot; i += 256u) {\n"
        "            float a = adf_in[i];\n"
        "            if (!isfinite(a)) fl |= ST_NONFINITE;\n"
        "            else if (!(a > 0.0f)) fl |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    threadgroup df2 sm_n[256];\n"
        "    threadgroup uint sm_f[256];\n"
        "    sm_n[tid] = nsf_s; sm_f[tid] = fl;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            sm_n[tid] = df_add(sm_n[tid], sm_n[tid + off]);\n"
        "            sm_f[tid] |= sm_f[tid + off];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        uint f = sm_f[0];\n"
        "        if ((f & ST_NONFINITE) == 0u) {\n"
        "            float ns = df_val(sm_n[0]);\n"
        "            if (!(ns > 0.0f) || !isfinite(ns)) f |= ST_RANGE;\n"
        "        }\n"
        "        if (f != 0u) set_st(st, f);\n"
        "        st->keff = 1.0f;\n"
        "        st->converged = 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void nuc_nem_cmfd_sf_rhs(\n"
        "    device const float *phi [[buffer(0)]],\n"
        "    device const float *nsf_in [[buffer(1)]],\n"
        "    device const float *s12_in [[buffer(2)]],\n"
        "    device const float *s21_in [[buffer(3)]],\n"
        "    device float *sf_cur [[buffer(4)]],\n"
        "    device float *rhs_g [[buffer(5)]],\n"
        "    device NuclearStat *st [[buffer(6)]],\n"
        "    constant NucNemP &P [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (st_failed(st) || st->converged != 0u) return;\n"
        "    uint nn = P.nx * P.ny * P.nz;\n"
        "    if (gid >= nn) return;\n"
        "    float sf;\n"
        "    if (P.g == 0u) {\n"
        "        sf = fma(nsf_in[gid], phi[gid], nsf_in[nn + gid] * phi[nn + gid]);\n"
        "        sf_cur[gid] = sf;\n"
        "    } else {\n"
        "        sf = sf_cur[gid];\n"
        "    }\n"
        "    float cg = (P.g == 0u ? P.chi1 : P.chi2) / st->keff;\n"
        "    float q = cg * sf;\n"
        "    if (P.g == 0u && (P.mask & 1u) != 0u) q = fma(s21_in[gid], phi[nn + gid], q);\n"
        "    else if (P.g == 1u) q = fma(s12_in[gid], phi[gid], q);\n"
        "    rhs_g[gid] = q;\n"
        "}\n"
        "\n"
        "kernel void nuc_nem_cmfd_rbsor(\n"
        "    device const float *d_in [[buffer(0)]],\n"
        "    device const float *sr_in [[buffer(1)]],\n"
        "    device const float *adf_in [[buffer(2)]],\n"
        "    device const float *dx_hat [[buffer(3)]],\n"
        "    device const float *dy_hat [[buffer(4)]],\n"
        "    device const float *dz_hat [[buffer(5)]],\n"
        "    device const float *rhs_g [[buffer(6)]],\n"
        "    device float *phi [[buffer(7)]],\n"
        "    device NuclearStat *st [[buffer(8)]],\n"
        "    constant NucNemP &P [[buffer(9)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (st_failed(st) || st->converged != 0u) return;\n"
        "    uint nx = P.nx, ny = P.ny, nz = P.nz, g = P.g;\n"
        "    uint ix = gid.x * 2u + ((P.color ^ gid.y ^ gid.z) & 1u);\n"
        "    if (ix >= nx || gid.y >= ny || gid.z >= nz) return;\n"
        "    uint xy = nx * ny, nn = xy * nz;\n"
        "    uint id = gid.z * xy + gid.y * nx + ix;\n"
        "    bool has_adf = (P.mask & 2u) != 0u;\n"
        "    device const float *dg = d_in + g * nn;\n"
        "    device const float *srg = sr_in + g * nn;\n"
        "    device float *pg = phi + g * nn;\n"
        "    uint nfx = (nx + 1u) * ny * nz, nfy = nx * (ny + 1u) * nz, nfz = nx * ny * (nz + 1u);\n"
        "    device const float *dhx = dx_hat + g * nfx;\n"
        "    device const float *dhy = dy_hat + g * nfy;\n"
        "    device const float *dhz = dz_hat + g * nfz;\n"
        "    float inv_hx = 1.0f / P.hx, inv_hy = 1.0f / P.hy, inv_hz = 1.0f / P.hz;\n"
        "    float od = P.od_scale;\n"
        "    float dc = dg[id], diag = srg[id], nb = 0.0f;\n"
        "    uint fxm = (gid.z * ny + gid.y) * (nx + 1u) + ix;\n"
        "    if (ix > 0u) {\n"
        "        float fL = nem_adf(adf_in, has_adf, g, 1u, id - 1u, nn);\n"
        "        float fR = nem_adf(adf_in, has_adf, g, 0u, id, nn);\n"
        "        float dt = od * cmfd_dtilde(dg[id - 1u], dc, fL, fR, P.hx);\n"
        "        float dh = dhx[fxm];\n"
        "        diag += ((dt - dh) * fR) * inv_hx;\n"
        "        nb = fma(((dt + dh) * fL) * inv_hx, pg[id - 1u], nb);\n"
        "    } else diag += (od * cmfd_base_bdry(dc, P.hx, P.bc[0], P.albedo[0]) + dhx[fxm]) * inv_hx;\n"
        "    uint fxp = fxm + 1u;\n"
        "    if (ix + 1u < nx) {\n"
        "        float fL = nem_adf(adf_in, has_adf, g, 1u, id, nn);\n"
        "        float fR = nem_adf(adf_in, has_adf, g, 0u, id + 1u, nn);\n"
        "        float dt = od * cmfd_dtilde(dc, dg[id + 1u], fL, fR, P.hx);\n"
        "        float dh = dhx[fxp];\n"
        "        diag += ((dt + dh) * fL) * inv_hx;\n"
        "        nb = fma(((dt - dh) * fR) * inv_hx, pg[id + 1u], nb);\n"
        "    } else diag += (od * cmfd_base_bdry(dc, P.hx, P.bc[1], P.albedo[1]) + dhx[fxp]) * inv_hx;\n"
        "    uint fym = (gid.z * (ny + 1u) + gid.y) * nx + ix;\n"
        "    if (gid.y > 0u) {\n"
        "        float fL = nem_adf(adf_in, has_adf, g, 3u, id - nx, nn);\n"
        "        float fR = nem_adf(adf_in, has_adf, g, 2u, id, nn);\n"
        "        float dt = od * cmfd_dtilde(dg[id - nx], dc, fL, fR, P.hy);\n"
        "        float dh = dhy[fym];\n"
        "        diag += ((dt - dh) * fR) * inv_hy;\n"
        "        nb = fma(((dt + dh) * fL) * inv_hy, pg[id - nx], nb);\n"
        "    } else diag += (od * cmfd_base_bdry(dc, P.hy, P.bc[2], P.albedo[2]) + dhy[fym]) * inv_hy;\n"
        "    uint fyp = fym + nx;\n"
        "    if (gid.y + 1u < ny) {\n"
        "        float fL = nem_adf(adf_in, has_adf, g, 3u, id, nn);\n"
        "        float fR = nem_adf(adf_in, has_adf, g, 2u, id + nx, nn);\n"
        "        float dt = od * cmfd_dtilde(dc, dg[id + nx], fL, fR, P.hy);\n"
        "        float dh = dhy[fyp];\n"
        "        diag += ((dt + dh) * fL) * inv_hy;\n"
        "        nb = fma(((dt - dh) * fR) * inv_hy, pg[id + nx], nb);\n"
        "    } else diag += (od * cmfd_base_bdry(dc, P.hy, P.bc[3], P.albedo[3]) + dhy[fyp]) * inv_hy;\n"
        "    uint fzm = id;\n"
        "    if (gid.z > 0u) {\n"
        "        float fL = nem_adf(adf_in, has_adf, g, 5u, id - xy, nn);\n"
        "        float fR = nem_adf(adf_in, has_adf, g, 4u, id, nn);\n"
        "        float dt = od * cmfd_dtilde(dg[id - xy], dc, fL, fR, P.hz);\n"
        "        float dh = dhz[fzm];\n"
        "        diag += ((dt - dh) * fR) * inv_hz;\n"
        "        nb = fma(((dt + dh) * fL) * inv_hz, pg[id - xy], nb);\n"
        "    } else diag += (od * cmfd_base_bdry(dc, P.hz, P.bc[4], P.albedo[4]) + dhz[fzm]) * inv_hz;\n"
        "    uint fzp = fzm + xy;\n"
        "    if (gid.z + 1u < nz) {\n"
        "        float fL = nem_adf(adf_in, has_adf, g, 5u, id, nn);\n"
        "        float fR = nem_adf(adf_in, has_adf, g, 4u, id + xy, nn);\n"
        "        float dt = od * cmfd_dtilde(dc, dg[id + xy], fL, fR, P.hz);\n"
        "        float dh = dhz[fzp];\n"
        "        diag += ((dt + dh) * fL) * inv_hz;\n"
        "        nb = fma(((dt - dh) * fR) * inv_hz, pg[id + xy], nb);\n"
        "    } else diag += (od * cmfd_base_bdry(dc, P.hz, P.bc[5], P.albedo[5]) + dhz[fzp]) * inv_hz;\n"
        "    if (!(diag > 0.0f) || !isfinite(diag)) { set_st(st, ST_RANGE); return; }\n"
        "    float unew = (rhs_g[id] + nb) / diag;\n"
        "    pg[id] = fma(P.omega, unew - pg[id], pg[id]);\n"
        "}\n"
        "\n"
        "kernel void nuc_nem_cmfd_update_k(\n"
        "    device float *phi [[buffer(0)]],\n"
        "    device const float *nsf_in [[buffer(1)]],\n"
        "    device const float *sf_cur [[buffer(2)]],\n"
        "    device NuclearStat *st [[buffer(3)]],\n"
        "    constant NucNemP &P [[buffer(4)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (st_failed(st) || st->converged != 0u) return;\n"
        "    uint nn = P.nx * P.ny * P.nz;\n"
        "    df2 so = df_make(0.0f), sn = df_make(0.0f), p2 = df_make(0.0f);\n"
        "    bool bad = false;\n"
        "    for (uint c = tid; c < nn; c += 256u) {\n"
        "        float p0 = phi[c], p1 = phi[nn + c];\n"
        "        if (!isfinite(p0) || !isfinite(p1)) { bad = true; break; }\n"
        "        so = df_add(so, df_make(sf_cur[c]));\n"
        "        sn = df_add(sn, df_make(fma(nsf_in[c], p0, nsf_in[nn + c] * p1)));\n"
        "        p2 = df_add(p2, df_add(df_two_prod(p0, p0), df_two_prod(p1, p1)));\n"
        "    }\n"
        "    if (bad) set_st(st, ST_RANGE);\n"
        "    threadgroup df2 sm_o[256], sm_n[256], sm_p[256];\n"
        "    sm_o[tid] = so; sm_n[tid] = sn; sm_p[tid] = p2;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            sm_o[tid] = df_add(sm_o[tid], sm_o[tid + off]);\n"
        "            sm_n[tid] = df_add(sm_n[tid], sm_n[tid + off]);\n"
        "            sm_p[tid] = df_add(sm_p[tid], sm_p[tid + off]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    threadgroup float sm_inv_rms;\n"
        "    if (tid == 0u) {\n"
        "        float s0 = df_val(sm_o[0]), s1 = df_val(sm_n[0]), pp = df_val(sm_p[0]);\n"
        "        if (!(s0 > 0.0f) || !(s1 > 0.0f) || !(pp > 0.0f) || !isfinite(s1) || !isfinite(pp)) {\n"
        "            set_st(st, ST_RANGE); sm_inv_rms = 0.0f;\n"
        "        } else {\n"
        "            float kn = st->keff * (s1 / s0);\n"
        "            if (!(kn > 0.0f) || !isfinite(kn)) { set_st(st, ST_RANGE); sm_inv_rms = 0.0f; }\n"
        "            else { st->keff = kn; sm_inv_rms = 1.0f / sqrt(pp / float(2u * nn)); }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float ir = sm_inv_rms;\n"
        "    if (ir > 0.0f) {\n"
        "        uint gnn = 2u * nn;\n"
        "        for (uint i = tid; i < gnn; i += 256u) phi[i] *= ir;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void nuc_nem_compute_j(\n"
        "    device const float *d_in [[buffer(0)]],\n"
        "    device const float *adf_in [[buffer(1)]],\n"
        "    device const float *phi [[buffer(2)]],\n"
        "    device const float *dx_hat [[buffer(3)]],\n"
        "    device const float *dy_hat [[buffer(4)]],\n"
        "    device const float *dz_hat [[buffer(5)]],\n"
        "    device float *jx [[buffer(6)]],\n"
        "    device float *jy [[buffer(7)]],\n"
        "    device float *jz [[buffer(8)]],\n"
        "    device NuclearStat *st [[buffer(9)]],\n"
        "    constant NucNemP &P [[buffer(10)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (st_failed(st) || st->converged != 0u) return;\n"
        "    uint nx = P.nx, ny = P.ny, nz = P.nz;\n"
        "    if (gid.x >= nx || gid.y >= ny || gid.z >= nz * 2u) return;\n"
        "    uint g = gid.z / nz, iz = gid.z - g * nz;\n"
        "    uint xy = nx * ny, nn = xy * nz;\n"
        "    uint id = iz * xy + gid.y * nx + gid.x;\n"
        "    bool has_adf = (P.mask & 2u) != 0u;\n"
        "    device const float *dg = d_in + g * nn;\n"
        "    device const float *pg = phi + g * nn;\n"
        "    uint nfx = (nx + 1u) * ny * nz, nfy = nx * (ny + 1u) * nz, nfz = nx * ny * (nz + 1u);\n"
        "    device const float *dhx = dx_hat + g * nfx;\n"
        "    device const float *dhy = dy_hat + g * nfy;\n"
        "    device const float *dhz = dz_hat + g * nfz;\n"
        "    device float *jxg = jx + g * nfx;\n"
        "    device float *jyg = jy + g * nfy;\n"
        "    device float *jzg = jz + g * nfz;\n"
        "    float od = P.od_scale;\n"
        "    // X faces\n"
        "    uint fx0 = (iz * ny + gid.y) * (nx + 1u) + gid.x;\n"
        "    if (gid.x == 0u) jxg[fx0] = -(od * cmfd_base_bdry(dg[id], P.hx, P.bc[0], P.albedo[0]) + dhx[fx0]) * pg[id];\n"
        "    if (gid.x + 1u < nx) {\n"
        "        float fL = nem_adf(adf_in, has_adf, g, 1u, id, nn);\n"
        "        float fR = nem_adf(adf_in, has_adf, g, 0u, id + 1u, nn);\n"
        "        float dt = od * cmfd_dtilde(dg[id], dg[id + 1u], fL, fR, P.hx);\n"
        "        float pL = fL * pg[id], pR = fR * pg[id + 1u];\n"
        "        jxg[fx0 + 1u] = -dt * (pR - pL) + dhx[fx0 + 1u] * (pR + pL);\n"
        "    } else jxg[fx0 + 1u] = (od * cmfd_base_bdry(dg[id], P.hx, P.bc[1], P.albedo[1]) + dhx[fx0 + 1u]) * pg[id];\n"
        "    // Y faces\n"
        "    uint fy0 = (iz * (ny + 1u) + gid.y) * nx + gid.x;\n"
        "    if (gid.y == 0u) jyg[fy0] = -(od * cmfd_base_bdry(dg[id], P.hy, P.bc[2], P.albedo[2]) + dhy[fy0]) * pg[id];\n"
        "    if (gid.y + 1u < ny) {\n"
        "        float fL = nem_adf(adf_in, has_adf, g, 3u, id, nn);\n"
        "        float fR = nem_adf(adf_in, has_adf, g, 2u, id + nx, nn);\n"
        "        float dt = od * cmfd_dtilde(dg[id], dg[id + nx], fL, fR, P.hy);\n"
        "        float pL = fL * pg[id], pR = fR * pg[id + nx];\n"
        "        jyg[fy0 + nx] = -dt * (pR - pL) + dhy[fy0 + nx] * (pR + pL);\n"
        "    } else jyg[fy0 + nx] = (od * cmfd_base_bdry(dg[id], P.hy, P.bc[3], P.albedo[3]) + dhy[fy0 + nx]) * pg[id];\n"
        "    // Z faces\n"
        "    uint fz0 = id;\n"
        "    if (iz == 0u) jzg[fz0] = -(od * cmfd_base_bdry(dg[id], P.hz, P.bc[4], P.albedo[4]) + dhz[fz0]) * pg[id];\n"
        "    if (iz + 1u < nz) {\n"
        "        float fL = nem_adf(adf_in, has_adf, g, 5u, id, nn);\n"
        "        float fR = nem_adf(adf_in, has_adf, g, 4u, id + xy, nn);\n"
        "        float dt = od * cmfd_dtilde(dg[id], dg[id + xy], fL, fR, P.hz);\n"
        "        float pL = fL * pg[id], pR = fR * pg[id + xy];\n"
        "        jzg[fz0 + xy] = -dt * (pR - pL) + dhz[fz0 + xy] * (pR + pL);\n"
        "    } else jzg[fz0 + xy] = (od * cmfd_base_bdry(dg[id], P.hz, P.bc[5], P.albedo[5]) + dhz[fz0 + xy]) * pg[id];\n"
        "}\n"
        "\n"
        "kernel void nuc_nem_axis_init_ps(\n"
        "    device const float *d_in [[buffer(0)]],\n"
        "    device const float *adf_in [[buffer(1)]],\n"
        "    device const float *phi [[buffer(2)]],\n"
        "    device const float *jx [[buffer(3)]],\n"
        "    device const float *jy [[buffer(4)]],\n"
        "    device const float *jz [[buffer(5)]],\n"
        "    device float *lperp [[buffer(6)]],\n"
        "    device float *ps_m [[buffer(7)]],\n"
        "    device float *ps_p [[buffer(8)]],\n"
        "    device NuclearStat *st [[buffer(9)]],\n"
        "    constant NucNemP &P [[buffer(10)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (st_failed(st) || st->converged != 0u) return;\n"
        "    uint nx = P.nx, ny = P.ny, nz = P.nz;\n"
        "    if (gid.x >= nx || gid.y >= ny || gid.z >= nz * 2u) return;\n"
        "    uint g = gid.z / nz, iz = gid.z - g * nz;\n"
        "    uint xy = nx * ny, nn = xy * nz;\n"
        "    uint id = iz * xy + gid.y * nx + gid.x;\n"
        "    bool has_adf = (P.mask & 2u) != 0u;\n"
        "    uint nfx = (nx + 1u) * ny * nz, nfy = nx * (ny + 1u) * nz, nfz = nx * ny * (nz + 1u);\n"
        "    uint fx0 = g * nfx + (iz * ny + gid.y) * (nx + 1u) + gid.x;\n"
        "    uint fy0 = g * nfy + (iz * (ny + 1u) + gid.y) * nx + gid.x;\n"
        "    uint fz0 = g * nfz + id;\n"
        "    float lx = (jx[fx0 + 1u] - jx[fx0]) / P.hx;\n"
        "    float ly = (jy[fy0 + nx] - jy[fy0]) / P.hy;\n"
        "    float lz = (jz[fz0 + xy] - jz[fz0]) / P.hz;\n"
        "    uint ax = P.axis;\n"
        "    lperp[g * nn + id] = (ax == 0u) ? (ly + lz) : ((ax == 1u) ? (lx + lz) : (lx + ly));\n"
        "    uint stride = (ax == 0u) ? 1u : ((ax == 1u) ? nx : xy);\n"
        "    uint ia = (ax == 0u) ? gid.x : ((ax == 1u) ? gid.y : iz);\n"
        "    uint n_ax = (ax == 0u) ? nx : ((ax == 1u) ? ny : nz);\n"
        "    float h_ax = (ax == 0u) ? P.hx : ((ax == 1u) ? P.hy : P.hz);\n"
        "    uint f_lo = ax * 2u, f_hi = ax * 2u + 1u;\n"
        "    uint bc_lo = P.bc[f_lo], bc_hi = P.bc[f_hi];\n"
        "    float alb_lo = P.albedo[f_lo], alb_hi = P.albedo[f_hi];\n"
        "    device const float *dg = d_in + g * nn;\n"
        "    device const float *pg = phi + g * nn;\n"
        "    float pm, pp;\n"
        "    if (ia > 0u) {\n"
        "        uint iL = id - stride;\n"
        "        float fL = nem_adf(adf_in, has_adf, g, f_hi, iL, nn);\n"
        "        float fR = nem_adf(adf_in, has_adf, g, f_lo, id, nn);\n"
        "        float dL = dg[iL], dR = dg[id];\n"
        "        pm = ((dL * pg[iL] + dR * pg[id]) / (dL / fL + dR / fR)) / fR;\n"
        "    } else if (bc_lo == 0u) pm = 0.0f;\n"
        "    else if (bc_lo == 1u) pm = pg[id];\n"
        "    else pm = pg[id] / (1.0f + (0.5f * h_ax * bc_gamma(bc_lo, alb_lo)) / dg[id]);\n"
        "    if (ia + 1u < n_ax) {\n"
        "        uint iR = id + stride;\n"
        "        float fL = nem_adf(adf_in, has_adf, g, f_hi, id, nn);\n"
        "        float fR = nem_adf(adf_in, has_adf, g, f_lo, iR, nn);\n"
        "        float dL = dg[id], dR = dg[iR];\n"
        "        pp = ((dL * pg[id] + dR * pg[iR]) / (dL / fL + dR / fR)) / fL;\n"
        "    } else if (bc_hi == 0u) pp = 0.0f;\n"
        "    else if (bc_hi == 1u) pp = pg[id];\n"
        "    else pp = pg[id] / (1.0f + (0.5f * h_ax * bc_gamma(bc_hi, alb_hi)) / dg[id]);\n"
        "    ps_m[g * nn + id] = pm;\n"
        "    ps_p[g * nn + id] = pp;\n"
        "}\n"
        "\n"
        "kernel void nuc_nem_axis_a3a4(\n"
        "    device const float *d_in [[buffer(0)]],\n"
        "    device const float *sr_in [[buffer(1)]],\n"
        "    device const float *nsf_in [[buffer(2)]],\n"
        "    device const float *s12_in [[buffer(3)]],\n"
        "    device const float *s21_in [[buffer(4)]],\n"
        "    device const float *phi [[buffer(5)]],\n"
        "    device const float *lperp [[buffer(6)]],\n"
        "    device const float *ps_m [[buffer(7)]],\n"
        "    device const float *ps_p [[buffer(8)]],\n"
        "    device float *a3_buf [[buffer(9)]],\n"
        "    device float *a4_buf [[buffer(10)]],\n"
        "    device NuclearStat *st [[buffer(11)]],\n"
        "    constant NucNemP &P [[buffer(12)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (st_failed(st) || st->converged != 0u) return;\n"
        "    uint nx = P.nx, ny = P.ny, nz = P.nz;\n"
        "    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) return;\n"
        "    uint xy = nx * ny, nn = xy * nz;\n"
        "    uint id = gid.z * xy + gid.y * nx + gid.x;\n"
        "    uint ax = P.axis;\n"
        "    uint stride = (ax == 0u) ? 1u : ((ax == 1u) ? nx : xy);\n"
        "    uint ia = (ax == 0u) ? gid.x : ((ax == 1u) ? gid.y : gid.z);\n"
        "    uint n_ax = (ax == 0u) ? nx : ((ax == 1u) ? ny : nz);\n"
        "    float h_ax = (ax == 0u) ? P.hx : ((ax == 1u) ? P.hy : P.hz);\n"
        "    float inv_h2 = 1.0f / (h_ax * h_ax);\n"
        "    float inv_k = 1.0f / st->keff;\n"
        "    uint f_lo = ax * 2u, f_hi = ax * 2u + 1u;\n"
        "    uint bc_lo = P.bc[f_lo], bc_hi = P.bc[f_hi];\n"
        "    float alb_lo = P.albedo[f_lo], alb_hi = P.albedo[f_hi];\n"
        "    float d0 = d_in[id], d1 = d_in[nn + id];\n"
        "    float sr0 = sr_in[id], sr1 = sr_in[nn + id];\n"
        "    float nsf0 = nsf_in[id], nsf1 = nsf_in[nn + id];\n"
        "    float s12 = s12_in[id];\n"
        "    float s21 = (P.mask & 1u) != 0u ? s21_in[id] : 0.0f;\n"
        "    float l1[2], l2[2];\n"
        "    for (uint g = 0u; g < 2u; g++) {\n"
        "        device const float *lg = lperp + g * nn;\n"
        "        float dc = g == 0u ? d0 : d1;\n"
        "        float lc = lg[id];\n"
        "        float lm = ia > 0u ? lg[id - stride] : nem_ghost_lp(lc, dc, h_ax, bc_lo, alb_lo);\n"
        "        float lp = ia + 1u < n_ax ? lg[id + stride] : nem_ghost_lp(lc, dc, h_ax, bc_hi, alb_hi);\n"
        "        l1[g] = 0.5f * (lp - lm);\n"
        "        l2[g] = (lp - 2.0f * lc + lm) * (1.0f / 6.0f);\n"
        "    }\n"
        "    float m00 = P.chi1 * nsf0 * inv_k, m01 = P.chi1 * nsf1 * inv_k + s21;\n"
        "    float m10 = P.chi2 * nsf0 * inv_k + s12, m11 = P.chi2 * nsf1 * inv_k;\n"
        "    float a10 = ps_p[id] - ps_m[id], a11 = ps_p[nn + id] - ps_m[nn + id];\n"
        "    float a20 = ps_p[id] + ps_m[id] - 2.0f * phi[id];\n"
        "    float a21 = ps_p[nn + id] + ps_m[nn + id] - 2.0f * phi[nn + id];\n"
        "    float c00 = -6.0f * d0 * inv_h2 - 0.1f * (sr0 - m00), c01 = 0.1f * m01;\n"
        "    float c10 = 0.1f * m10, c11 = -6.0f * d1 * inv_h2 - 0.1f * (sr1 - m11);\n"
        "    float r0 = (m00 - sr0) * a10 + m01 * a11 - l1[0];\n"
        "    float r1 = m10 * a10 + (m11 - sr1) * a11 - l1[1];\n"
        "    float det1 = fma(c00, c11, -c01 * c10);\n"
        "    if (fabs(det1) > 1e-30f) {\n"
        "        a3_buf[id] = fma(r0, c11, -r1 * c01) / det1;\n"
        "        a3_buf[nn + id] = fma(c00, r1, -c10 * r0) / det1;\n"
        "    } else { a3_buf[id] = 0.0f; a3_buf[nn + id] = 0.0f; }\n"
        "    const float inv35 = 1.0f / 35.0f;\n"
        "    float e00 = -4.0f * d0 * inv_h2 - inv35 * (sr0 - m00), e01 = inv35 * m01;\n"
        "    float e10 = inv35 * m10, e11 = -4.0f * d1 * inv_h2 - inv35 * (sr1 - m11);\n"
        "    float q0 = (m00 - sr0) * a20 + m01 * a21 - l2[0];\n"
        "    float q1 = m10 * a20 + (m11 - sr1) * a21 - l2[1];\n"
        "    float det2 = fma(e00, e11, -e01 * e10);\n"
        "    if (fabs(det2) > 1e-30f) {\n"
        "        a4_buf[id] = fma(q0, e11, -q1 * e01) / det2;\n"
        "        a4_buf[nn + id] = fma(e00, q1, -e10 * q0) / det2;\n"
        "    } else { a4_buf[id] = 0.0f; a4_buf[nn + id] = 0.0f; }\n"
        "}\n"
        "\n"
        "kernel void nuc_nem_axis_jacobi(\n"
        "    device const float *d_in [[buffer(0)]],\n"
        "    device const float *adf_in [[buffer(1)]],\n"
        "    device const float *phi [[buffer(2)]],\n"
        "    device const float *a3_buf [[buffer(3)]],\n"
        "    device const float *a4_buf [[buffer(4)]],\n"
        "    device const float *pm_in [[buffer(5)]],\n"
        "    device const float *pp_in [[buffer(6)]],\n"
        "    device float *pm_out [[buffer(7)]],\n"
        "    device float *pp_out [[buffer(8)]],\n"
        "    device NuclearStat *st [[buffer(9)]],\n"
        "    constant NucNemP &P [[buffer(10)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (st_failed(st) || st->converged != 0u) return;\n"
        "    uint nx = P.nx, ny = P.ny, nz = P.nz;\n"
        "    if (gid.x >= nx || gid.y >= ny || gid.z >= nz * 2u) return;\n"
        "    uint g = gid.z / nz, iz = gid.z - g * nz;\n"
        "    uint xy = nx * ny, nn = xy * nz;\n"
        "    uint id = iz * xy + gid.y * nx + gid.x;\n"
        "    bool has_adf = (P.mask & 2u) != 0u;\n"
        "    uint ax = P.axis;\n"
        "    uint stride = (ax == 0u) ? 1u : ((ax == 1u) ? nx : xy);\n"
        "    uint ia = (ax == 0u) ? gid.x : ((ax == 1u) ? gid.y : iz);\n"
        "    uint n_ax = (ax == 0u) ? nx : ((ax == 1u) ? ny : nz);\n"
        "    float inv_h = 1.0f / ((ax == 0u) ? P.hx : ((ax == 1u) ? P.hy : P.hz));\n"
        "    uint f_lo = ax * 2u, f_hi = ax * 2u + 1u;\n"
        "    uint bc_lo = P.bc[f_lo], bc_hi = P.bc[f_hi];\n"
        "    float alb_lo = P.albedo[f_lo], alb_hi = P.albedo[f_hi];\n"
        "    device const float *dg = d_in + g * nn;\n"
        "    device const float *pg = phi + g * nn;\n"
        "    device const float *a3 = a3_buf + g * nn;\n"
        "    device const float *a4 = a4_buf + g * nn;\n"
        "    device const float *pm = pm_in + g * nn;\n"
        "    device const float *pp = pp_in + g * nn;\n"
        "    float om, op;\n"
        "    if (ia > 0u) {\n"
        "        uint iL = id - stride;\n"
        "        float fL = nem_adf(adf_in, has_adf, g, f_hi, iL, nn);\n"
        "        float fR = nem_adf(adf_in, has_adf, g, f_lo, id, nn);\n"
        "        float dL = dg[iL], dR = dg[id];\n"
        "        float rhs = dL * (6.0f * pg[iL] - 2.0f * pm[iL] - 0.5f * a3[iL] - 0.2f * a4[iL]) +\n"
        "                    dR * (6.0f * pg[id] - 2.0f * pp[id] + 0.5f * a3[id] - 0.2f * a4[id]);\n"
        "        om = (rhs / (4.0f * (dL / fL + dR / fR))) / fR;\n"
        "    } else if (bc_lo == 0u) om = 0.0f;\n"
        "    else {\n"
        "        float gam = bc_gamma(bc_lo, alb_lo), d0h = dg[id] * inv_h;\n"
        "        om = (d0h * (6.0f * pg[id] - 2.0f * pp[id] + 0.5f * a3[id] - 0.2f * a4[id])) / (4.0f * d0h + gam);\n"
        "    }\n"
        "    if (ia + 1u < n_ax) {\n"
        "        uint iR = id + stride;\n"
        "        float fL = nem_adf(adf_in, has_adf, g, f_hi, id, nn);\n"
        "        float fR = nem_adf(adf_in, has_adf, g, f_lo, iR, nn);\n"
        "        float dL = dg[id], dR = dg[iR];\n"
        "        float rhs = dL * (6.0f * pg[id] - 2.0f * pm[id] - 0.5f * a3[id] - 0.2f * a4[id]) +\n"
        "                    dR * (6.0f * pg[iR] - 2.0f * pp[iR] + 0.5f * a3[iR] - 0.2f * a4[iR]);\n"
        "        op = (rhs / (4.0f * (dL / fL + dR / fR))) / fL;\n"
        "    } else if (bc_hi == 0u) op = 0.0f;\n"
        "    else {\n"
        "        float gam = bc_gamma(bc_hi, alb_hi), d1h = dg[id] * inv_h;\n"
        "        op = (d1h * (6.0f * pg[id] - 2.0f * pm[id] - 0.5f * a3[id] - 0.2f * a4[id])) / (4.0f * d1h + gam);\n"
        "    }\n"
        "    pm_out[g * nn + id] = om;\n"
        "    pp_out[g * nn + id] = op;\n"
        "}\n"
        "\n"
        "kernel void nuc_nem_axis_j_dhat(\n"
        "    device const float *d_in [[buffer(0)]],\n"
        "    device const float *adf_in [[buffer(1)]],\n"
        "    device const float *phi [[buffer(2)]],\n"
        "    device const float *ps_m [[buffer(3)]],\n"
        "    device const float *ps_p [[buffer(4)]],\n"
        "    device const float *a3_buf [[buffer(5)]],\n"
        "    device const float *a4_buf [[buffer(6)]],\n"
        "    device float *j_ax [[buffer(7)]],\n"
        "    device float *dhat_ax [[buffer(8)]],\n"
        "    device NuclearStat *st [[buffer(9)]],\n"
        "    constant NucNemP &P [[buffer(10)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (st_failed(st) || st->converged != 0u) return;\n"
        "    uint nx = P.nx, ny = P.ny, nz = P.nz;\n"
        "    if (gid.x >= nx || gid.y >= ny || gid.z >= nz * 2u) return;\n"
        "    uint g = gid.z / nz, iz = gid.z - g * nz;\n"
        "    uint xy = nx * ny, nn = xy * nz;\n"
        "    uint id = iz * xy + gid.y * nx + gid.x;\n"
        "    bool has_adf = (P.mask & 2u) != 0u;\n"
        "    uint ax = P.axis;\n"
        "    uint stride = (ax == 0u) ? 1u : ((ax == 1u) ? nx : xy);\n"
        "    uint ia = (ax == 0u) ? gid.x : ((ax == 1u) ? gid.y : iz);\n"
        "    uint n_ax = (ax == 0u) ? nx : ((ax == 1u) ? ny : nz);\n"
        "    float h_ax = (ax == 0u) ? P.hx : ((ax == 1u) ? P.hy : P.hz);\n"
        "    float inv_h = 1.0f / h_ax;\n"
        "    uint f_lo = ax * 2u, f_hi = ax * 2u + 1u;\n"
        "    uint bc_lo = P.bc[f_lo], bc_hi = P.bc[f_hi];\n"
        "    float alb_lo = P.albedo[f_lo], alb_hi = P.albedo[f_hi];\n"
        "    uint nf_ax = (ax == 0u) ? ((nx + 1u) * ny * nz) : ((ax == 1u) ? (nx * (ny + 1u) * nz) : (nx * ny * (nz + 1u)));\n"
        "    device const float *dg = d_in + g * nn;\n"
        "    device const float *pg = phi + g * nn;\n"
        "    device const float *pm = ps_m + g * nn;\n"
        "    device const float *pp = ps_p + g * nn;\n"
        "    device const float *a3 = a3_buf + g * nn;\n"
        "    device const float *a4 = a4_buf + g * nn;\n"
        "    device float *jg = j_ax + g * nf_ax;\n"
        "    device float *dhg = dhat_ax + g * nf_ax;\n"
        "    uint f_id_lo, f_id_hi;\n"
        "    if (ax == 0u) { f_id_lo = (iz * ny + gid.y) * (nx + 1u) + gid.x; f_id_hi = f_id_lo + 1u; }\n"
        "    else if (ax == 1u) { f_id_lo = (iz * (ny + 1u) + gid.y) * nx + gid.x; f_id_hi = f_id_lo + nx; }\n"
        "    else { f_id_lo = id; f_id_hi = id + xy; }\n"
        "    if (ia == 0u) {\n"
        "        float jm = -(dg[id] * inv_h) * (-2.0f * pp[id] - 4.0f * pm[id] + 6.0f * pg[id] + 0.5f * a3[id] - 0.2f * a4[id]);\n"
        "        if (bc_lo == 1u) jm = 0.0f;\n"
        "        jg[f_id_lo] = jm;\n"
        "        float cb = 2.5f * cmfd_base_bdry(dg[id], h_ax, bc_lo, alb_lo);\n"
        "        float dh = (bc_lo == 1u || !(pg[id] > 0.0f)) ? 0.0f : ((-jm - cb * pg[id]) / pg[id]);\n"
        "        if (cb + dh < 0.0f) dh = -cb;\n"
        "        dhg[f_id_lo] = dh;\n"
        "    }\n"
        "    float jp = -(dg[id] * inv_h) * (4.0f * pp[id] + 2.0f * pm[id] - 6.0f * pg[id] + 0.5f * a3[id] + 0.2f * a4[id]);\n"
        "    if (ia + 1u < n_ax) {\n"
        "        uint iR = id + stride;\n"
        "        float jmR = -(dg[iR] * inv_h) * (-2.0f * pp[iR] - 4.0f * pm[iR] + 6.0f * pg[iR] + 0.5f * a3[iR] - 0.2f * a4[iR]);\n"
        "        float jf = 0.5f * (jp + jmR);\n"
        "        jg[f_id_hi] = jf;\n"
        "        float fL = nem_adf(adf_in, has_adf, g, f_hi, id, nn);\n"
        "        float fR = nem_adf(adf_in, has_adf, g, f_lo, iR, nn);\n"
        "        float dt = 2.5f * cmfd_dtilde(dg[id], dg[iR], fL, fR, h_ax);\n"
        "        float pL = fL * pg[id], pR = fR * pg[iR], ps = pL + pR;\n"
        "        float dh = ps > 0.0f ? ((jf + dt * (pR - pL)) / ps) : 0.0f;\n"
        "        float lim = 0.95f * dt;\n"
        "        if (dh > lim) dh = lim;\n"
        "        if (dh < -lim) dh = -lim;\n"
        "        dhg[f_id_hi] = dh;\n"
        "    } else {\n"
        "        if (bc_hi == 1u) jp = 0.0f;\n"
        "        jg[f_id_hi] = jp;\n"
        "        float cb = 2.5f * cmfd_base_bdry(dg[id], h_ax, bc_hi, alb_hi);\n"
        "        float dh = (bc_hi == 1u || !(pg[id] > 0.0f)) ? 0.0f : ((jp - cb * pg[id]) / pg[id]);\n"
        "        if (cb + dh < 0.0f) dh = -cb;\n"
        "        dhg[f_id_hi] = dh;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void nuc_nem_check_final(\n"
        "    device const float *sr_in [[buffer(0)]],\n"
        "    device const float *nsf_in [[buffer(1)]],\n"
        "    device const float *s12_in [[buffer(2)]],\n"
        "    device const float *s21_in [[buffer(3)]],\n"
        "    device const float *phi [[buffer(4)]],\n"
        "    device const float *jx [[buffer(5)]],\n"
        "    device const float *jy [[buffer(6)]],\n"
        "    device const float *jz [[buffer(7)]],\n"
        "    device float *power_out [[buffer(8)]],\n"
        "    device float *keff_fq_out [[buffer(9)]],\n"
        "    device NuclearStat *st [[buffer(10)]],\n"
        "    constant NucNemP &P [[buffer(11)]],\n"
        "    constant uint &is_final [[buffer(12)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_any(st_failed(st))) return;\n"
        "    if (is_final == 0u && st->converged != 0u) return;\n"
        "    uint nx = P.nx, ny = P.ny, nz = P.nz;\n"
        "    uint xy = nx * ny, nn = xy * nz;\n"
        "    uint nfx = (nx + 1u) * ny * nz, nfy = nx * (ny + 1u) * nz, nfz = nx * ny * (nz + 1u);\n"
        "    float inv_hx = 1.0f / P.hx, inv_hy = 1.0f / P.hy, inv_hz = 1.0f / P.hz;\n"
        "    float inv_k = 1.0f / st->keff;\n"
        "    float mb = 0.0f, mr = 0.0f, pmax = 0.0f;\n"
        "    df2 psum = df_make(0.0f);\n"
        "    uint act = 0u, lbad = 0u;\n"
        "    for (uint id = tid; id < nn; id += 256u) {\n"
        "        uint iz = id / xy, rem = id - iz * xy;\n"
        "        uint iy = rem / nx, ix = rem - iy * nx;\n"
        "        float p0 = phi[id], p1 = phi[nn + id];\n"
        "        float n0 = nsf_in[id], n1 = nsf_in[nn + id];\n"
        "        float sf = fma(n0, p0, n1 * p1);\n"
        "        if (!isfinite(p0) || !isfinite(p1) || !isfinite(sf)) lbad = 1u;\n"
        "        if (is_final != 0u && (P.mask & 32u) != 0u) power_out[id] = sf;\n"
        "        if (n0 > 0.0f || n1 > 0.0f) {\n"
        "            psum = df_add(psum, df_make(sf));\n"
        "            if (sf > pmax) pmax = sf;\n"
        "            act++;\n"
        "        }\n"
        "        uint fx_b = (iz * ny + iy) * (nx + 1u) + ix;\n"
        "        uint fy_b = (iz * (ny + 1u) + iy) * nx + ix;\n"
        "        for (uint g = 0u; g < 2u; g++) {\n"
        "            uint ox = g * nfx + fx_b, oy = g * nfy + fy_b, oz = g * nfz + id;\n"
        "            float leak = (jx[ox + 1u] - jx[ox]) * inv_hx +\n"
        "                         (jy[oy + nx] - jy[oy]) * inv_hy +\n"
        "                         (jz[oz + xy] - jz[oz]) * inv_hz;\n"
        "            float rem_g = sr_in[g * nn + id] * phi[g * nn + id];\n"
        "            float src_g = (g == 0u ? P.chi1 : P.chi2) * inv_k * sf;\n"
        "            if (g == 0u && (P.mask & 1u) != 0u) src_g = fma(s21_in[id], p1, src_g);\n"
        "            else if (g == 1u) src_g = fma(s12_in[id], p0, src_g);\n"
        "            float e = fabs(leak + rem_g - src_g);\n"
        "            float rf = fabs(rem_g) + fabs(src_g);\n"
        "            if (!isfinite(e) || !isfinite(rf)) lbad = 1u;\n"
        "            if (e > mb) mb = e;\n"
        "            if (rf > mr) mr = rf;\n"
        "        }\n"
        "    }\n"
        "    threadgroup float sm_b[256], sm_r[256], sm_pm[256];\n"
        "    threadgroup df2 sm_ps[256];\n"
        "    threadgroup uint sm_ac[256], sm_bd[256];\n"
        "    sm_b[tid] = mb; sm_r[tid] = mr; sm_pm[tid] = pmax; sm_ps[tid] = psum; sm_ac[tid] = act; sm_bd[tid] = lbad;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            if (sm_b[tid + off] > sm_b[tid]) sm_b[tid] = sm_b[tid + off];\n"
        "            if (sm_r[tid + off] > sm_r[tid]) sm_r[tid] = sm_r[tid + off];\n"
        "            if (sm_pm[tid + off] > sm_pm[tid]) sm_pm[tid] = sm_pm[tid + off];\n"
        "            sm_ps[tid] = df_add(sm_ps[tid], sm_ps[tid + off]);\n"
        "            sm_ac[tid] += sm_ac[tid + off];\n"
        "            sm_bd[tid] |= sm_bd[tid + off];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (sm_bd[0] != 0u || !(st->keff > 0.0f) || !isfinite(st->keff)) {\n"
        "            set_st(st, ST_RANGE); return;\n"
        "        }\n"
        "        float bal = sm_r[0] > 0.0f ? (sm_b[0] / sm_r[0]) : sm_b[0];\n"
        "        if (!isfinite(bal)) { set_st(st, ST_RANGE); return; }\n"
        "        if (is_final == 0u) {\n"
        "            max_it(st, P.cyc_idx + 1u);\n"
        "            float kprev = st->pad0;\n"
        "            float krel = (P.cyc_idx > 0u && kprev > 0.0f) ? (fabs(st->keff - kprev) / fabs(st->keff)) : 1.0f;\n"
        "            st->pad0 = st->keff;\n"
        "            if ((P.mask & 64u) == 0u && P.cyc_idx >= 1u && bal <= P.tol && krel <= P.tol) {\n"
        "                st->converged = 1u;\n"
        "            }\n"
        "        } else {\n"
        "            float ps = df_val(sm_ps[0]);\n"
        "            float fq = (sm_ac[0] > 0u && ps > 0.0f) ? (sm_pm[0] / (ps / float(sm_ac[0]))) : 1.0f;\n"
        "            if (!isfinite(fq)) { set_st(st, ST_RANGE); return; }\n"
        "            uint iters = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
        "            keff_fq_out[0] = st->keff;\n"
        "            keff_fq_out[1] = fq;\n"
        "            keff_fq_out[2] = bal;\n"
        "            keff_fq_out[3] = float(iters);\n"
        "            st->total_val = st->keff;\n"
        "            st->aux_val = fq;\n"
        "            atomic_store_explicit(&st->aux_count, sm_ac[0], memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void nuc_copy_f32(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    device NuclearStat *st [[buffer(2)]],\n"
        "    constant uint &count [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (st_failed(st) || gid >= count) return;\n"
        "    dst[gid] = src[gid];\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 5: Batched Thermal-Hydraulic Subchannel & 5-Ring Fuel Pin\n"
        "// Coalesced 32x8 TG SRAM transpose-tiled axial march (4 simdgroups/TG)\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "inline float gpu_expm1(float x) {\n"
        "    if (fabs(x) < 1e-4f) {\n"
        "        return x * (1.0f + x * (0.5f + x * (1.0f / 6.0f + x * (1.0f / 24.0f))));\n"
        "    }\n"
        "    return exp(x) - 1.0f;\n"
        "}\n"
        "\n"
        "constant float k_ring_dr2_g[5] = {\n"
        "    1.0f / 25.0f, 3.0f / 25.0f, 5.0f / 25.0f, 7.0f / 25.0f, 9.0f / 25.0f\n"
        "};\n"
        "\n"
        "kernel void nuc_sub_solve(\n"
        "    device const float *q_lin_in [[buffer(0)]],\n"
        "    device const float *chan_in [[buffer(1)]],\n"
        "    device float *h_out [[buffer(2)]],\n"
        "    device float *p_out [[buffer(3)]],\n"
        "    device float *void_out [[buffer(4)]],\n"
        "    device float *t_fuel_out [[buffer(5)]],\n"
        "    device float *dnbr_out [[buffer(6)]],\n"
        "    device float *fb_out [[buffer(7)]],\n"
        "    device float *sum_out [[buffer(8)]],\n"
        "    device NuclearStat *st [[buffer(9)]],\n"
        "    constant NucSubP &P [[buffer(10)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    uint sg = tid >> 5, lid = tid & 31u;\n"
        "    uint b_base = P.b_start + (tgid * 4u + sg) * 32u;\n"
        "    uint b = b_base + lid;\n"
        "    uint nz = P.nz;\n"
        "    bool active = (b < P.b_end);\n"
        "    uint b_cnt = (b_base < P.b_end) ? min(32u, P.b_end - b_base) : 0u;\n"
        "    if (b_cnt == 0u) return;\n"
        "\n"
        "    // 4 simdgroups * 32 channels * 9 floats * 3 tiles = 13.8 KiB TG SRAM\n"
        "    threadgroup float sm_q[4][32][9];\n"
        "    threadgroup float sm_h[4][32][9];\n"
        "    threadgroup float sm_p[4][32][9];\n"
        "    threadgroup float sm_v[4][32][9];\n"
        "\n"
        "    uint ch_fl = 0u;\n"
        "    float mdot = 1.0f, h_in = 1.0f, p_in = 1.0f, q_mult = 0.0f;\n"
        "    float G = 1.0f, h_conv = 1.0f, dp_fric_base = 0.0f, G_M = 1.0f, f5_w3 = 1.0f;\n"
        "    if (active) {\n"
        "        device const float *ch = chan_in + ulong(b) * 4ul;\n"
        "        mdot = ch[0]; h_in = ch[1]; p_in = ch[2]; q_mult = ch[3];\n"
        "        if (!isfinite(mdot) || !isfinite(h_in) || !isfinite(p_in) || !isfinite(q_mult)) {\n"
        "            ch_fl |= ST_NONFINITE;\n"
        "        } else if (!(mdot > 0.0f) || !(h_in > 0.0f) || !(p_in > 0.0f) || q_mult < 0.0f) {\n"
        "            ch_fl |= ST_RANGE;\n"
        "        } else {\n"
        "            G = mdot / P.a_flow;\n"
        "            float Re = (G * P.d_hyd) / P.mu_f;\n"
        "            if (!isfinite(G) || !isfinite(Re) || !(G > 0.0f)) {\n"
        "                ch_fl |= ST_RANGE;\n"
        "            } else {\n"
        "                float fD;\n"
        "                if (Re < 2300.0f) fD = 64.0f / (Re > 1.0f ? Re : 1.0f);\n"
        "                else {\n"
        "                    float lg = -1.8f * log10(P.rough_term + 6.9f / Re);\n"
        "                    fD = 1.0f / (lg * lg);\n"
        "                }\n"
        "                h_conv = 0.023f * pow(Re > 1.0f ? Re : 1.0f, 0.8f) * P.pr04 * P.kl_dh;\n"
        "                dp_fric_base = fD * P.dz_over_dh * (0.5f * G * G * P.inv_rhof);\n"
        "                if (!(h_conv > 0.0f) || !isfinite(h_conv) || !isfinite(dp_fric_base)) {\n"
        "                    ch_fl |= ST_RANGE;\n"
        "                }\n"
        "                G_M = clamp(G / 1356.23f, 1.0f, 5.0f);\n"
        "                float dh_sub = clamp((P.h_f - h_in) / 2326.0f, -100.0f, 600.0f);\n"
        "                f5_w3 = fma(0.000794f, dh_sub, 0.8258f);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    df2 h_cur = df_make(h_in);\n"
        "    df2 p_cur = df_make(p_in);\n"
        "    float min_dnbr = 1e6f, max_tcl = 0.0f;\n"
        "    bool has_dnbr = (P.mask & 1u) != 0u;\n"
        "    bool has_fb = (P.mask & 2u) != 0u;\n"
        "\n"
        "    // Stream axial chunks of 8 nodes with coalesced 32x8 transpose tiles\n"
        "    for (uint k0 = 0u; k0 < nz; k0 += 8u) {\n"
        "        uint K = min(8u, nz - k0);\n"
        "        // Coalesced load: 32 threads read 4 channels x 8 axial at a time\n"
        "        for (uint c0 = 0u; c0 < b_cnt; c0 += 4u) {\n"
        "            uint cl = c0 + (lid >> 3);\n"
        "            uint kk = lid & 7u;\n"
        "            if (cl < b_cnt && kk < K) {\n"
        "                sm_q[sg][cl][kk] = q_lin_in[ulong(b_base + cl) * nz + (k0 + kk)];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float dn_reg[8], fb_reg[8];\n"
        "        if (active) {\n"
        "            for (uint kk = 0u; kk < K; kk++) {\n"
        "                float qraw = sm_q[sg][lid][kk];\n"
        "                if (!isfinite(qraw)) { ch_fl |= ST_NONFINITE; continue; }\n"
        "                if (qraw < 0.0f) { ch_fl |= ST_RANGE; continue; }\n"
        "                if (ch_fl != 0u) continue;\n"
        "                float qk = qraw * q_mult;\n"
        "                df2 dhk = df_make((qk * P.dz) / mdot);\n"
        "                df2 h_nxt = df_add(h_cur, dhk);\n"
        "                float h_mid = df_val(df_add(h_cur, df_mulf(dhk, 0.5f)));\n"
        "                h_cur = h_nxt;\n"
        "                float xe = (h_mid - P.h_f) * P.inv_h_fg;\n"
        "                float x = xe < 0.0f ? 0.0f : (xe > 1.0f ? 1.0f : xe);\n"
        "                float t_bulk;\n"
        "                if (h_mid < P.h_f) {\n"
        "                    t_bulk = P.t_sat + (h_mid - P.h_f) * P.inv_cp;\n"
        "                    if (t_bulk < 1.0f) t_bulk = 1.0f;\n"
        "                } else if (h_mid <= P.h_f + P.h_fg) {\n"
        "                    t_bulk = P.t_sat;\n"
        "                } else {\n"
        "                    t_bulk = P.t_sat + (h_mid - (P.h_f + P.h_fg)) * P.inv_cp;\n"
        "                }\n"
        "                float alpha, rho_m;\n"
        "                if (x <= 0.0f) {\n"
        "                    alpha = 0.0f;\n"
        "                    float de = clamp(P.beta_l * (t_bulk - P.t_sat), -0.5f, 5.0f);\n"
        "                    rho_m = P.rho_f / (1.0f + de);\n"
        "                } else if (x >= 1.0f) {\n"
        "                    alpha = 1.0f; rho_m = P.rho_g;\n"
        "                } else {\n"
        "                    float jg = G * x * P.inv_rhog;\n"
        "                    float jf = G * (1.0f - x) * P.inv_rhof;\n"
        "                    alpha = clamp(jg / fma(P.c0_drift, jg + jf, P.v_gj), 0.0f, 1.0f);\n"
        "                    rho_m = fma(alpha, P.rho_g - P.rho_f, P.rho_f);\n"
        "                }\n"
        "                float phi2_lo = fma(x, P.rho_rat_m1, 1.0f) * pow(fma(x, P.mu_rat_m1, 1.0f), -0.25f);\n"
        "                float dp_k = fma(phi2_lo, dp_fric_base, rho_m * P.grav * P.dz);\n"
        "                float p_mid = df_val(df_sub(p_cur, df_make(0.5f * dp_k)));\n"
        "                p_cur = df_sub(p_cur, df_make(dp_k));\n"
        "                float p_cval = df_val(p_cur);\n"
        "                float q_flux = qk * P.inv_2pi_rco;\n"
        "                float t_co = t_bulk + q_flux / h_conv;\n"
        "                float t_ci = fma(qk, P.clad_res, t_co);\n"
        "                float t_outer = fma(qk, P.gap_res, t_ci);\n"
        "                float t_ring[5], t_f_vol = 0.0f;\n"
        "                for (int m = 4; m >= 0; m--) {\n"
        "                    float dth = (qk * P.inv_4pi_kf0) * k_ring_dr2_g[m];\n"
        "                    float t_in;\n"
        "                    if (P.kf_t == 0.0f) {\n"
        "                        t_in = t_outer + dth;\n"
        "                    } else {\n"
        "                        float base = fma(P.kf_t, t_outer - P.tf_ref, 1.0f);\n"
        "                        if (base < 0.1f) base = 0.1f;\n"
        "                        float arg = P.kf_t * dth;\n"
        "                        if (arg > 40.0f) arg = 40.0f;\n"
        "                        t_in = t_outer + (base / P.kf_t) * gpu_expm1(arg);\n"
        "                    }\n"
        "                    t_ring[m] = t_in;\n"
        "                    t_f_vol = fma(k_ring_dr2_g[m] * 0.5f, t_in + t_outer, t_f_vol);\n"
        "                    t_outer = t_in;\n"
        "                }\n"
        "                if (t_ring[0] > max_tcl) max_tcl = t_ring[0];\n"
        "                float p_psi = clamp((p_mid > 0.0f ? p_mid : p_in) / 6894.757f, 1000.0f, 2300.0f);\n"
        "                float xe_c = clamp(xe, -0.25f, 0.25f);\n"
        "                float f1 = (2.022f - 0.0004302f * p_psi) +\n"
        "                           (0.1722f - 0.0000984f * p_psi) * exp((18.177f - 0.004129f * p_psi) * xe_c);\n"
        "                float f2 = fma(fma(0.1729f * fabs(xe_c) - 1.596f, xe_c, 0.1484f), G_M, 1.037f);\n"
        "                float f3 = fma(-0.869f, xe_c, 1.157f);\n"
        "                float pw3 = f1 * f2 * f3 * P.f4_w3 * f5_w3;\n"
        "                if (pw3 < 0.05f) pw3 = 0.05f;\n"
        "                float q_chf = 3.15459e6f * pw3;\n"
        "                float dnbr_k = q_flux > 1e-12f ? (q_chf / q_flux) : 1e6f;\n"
        "                if (dnbr_k > 1e6f) dnbr_k = 1e6f;\n"
        "                if (dnbr_k < min_dnbr) min_dnbr = dnbr_k;\n"
        "                float tfp = t_f_vol > 1.0f ? t_f_vol : 1.0f;\n"
        "                float fb_k = fma(P.aD, sqrt(tfp) - P.sq_tf_ref, P.aM * (rho_m - P.rho_ref));\n"
        "                if (!isfinite(h_mid) || !isfinite(p_cval) || !isfinite(alpha) ||\n"
        "                    !isfinite(t_ring[0]) || !isfinite(t_ring[1]) ||\n"
        "                    !isfinite(t_ring[2]) || !isfinite(t_ring[3]) ||\n"
        "                    !isfinite(t_ring[4]) || !isfinite(dnbr_k) ||\n"
        "                    !isfinite(fb_k)) {\n"
        "                    ch_fl |= ST_RANGE; continue;\n"
        "                }\n"
        "                sm_h[sg][lid][kk] = h_mid;\n"
        "                sm_p[sg][lid][kk] = p_cval;\n"
        "                sm_v[sg][lid][kk] = alpha;\n"
        "                dn_reg[kk] = dnbr_k;\n"
        "                fb_reg[kk] = fb_k;\n"
        "                device float *to = t_fuel_out + (ulong(b) * nz + (k0 + kk)) * 5ul;\n"
        "                to[0] = t_ring[0]; to[1] = t_ring[1]; to[2] = t_ring[2];\n"
        "                to[3] = t_ring[3]; to[4] = t_ring[4];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // Coalesced store of h, p, void\n"
        "        uint sg_err = simd_or(ch_fl);\n"
        "        if (sg_err == 0u) {\n"
        "            for (uint c0 = 0u; c0 < b_cnt; c0 += 4u) {\n"
        "                uint cl = c0 + (lid >> 3);\n"
        "                uint kk = lid & 7u;\n"
        "                if (cl < b_cnt && kk < K) {\n"
        "                    ulong off = ulong(b_base + cl) * nz + (k0 + kk);\n"
        "                    h_out[off] = sm_h[sg][cl][kk];\n"
        "                    p_out[off] = sm_p[sg][cl][kk];\n"
        "                    void_out[off] = sm_v[sg][cl][kk];\n"
        "                }\n"
        "            }\n"
        "            if (has_dnbr && active) {\n"
        "                ulong boff = ulong(b) * nz + k0;\n"
        "                for (uint kk = 0u; kk < K; kk++) dnbr_out[boff + kk] = dn_reg[kk];\n"
        "            }\n"
        "            if (has_fb && active) {\n"
        "                ulong boff = ulong(b) * nz + k0;\n"
        "                for (uint kk = 0u; kk < K; kk++) fb_out[boff + kk] = fb_reg[kk];\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (active && ch_fl == 0u) {\n"
        "        float hex = df_val(h_cur);\n"
        "        float tdp = df_val(df_sub(df_make(p_in), p_cur));\n"
        "        if (!isfinite(hex) || !isfinite(tdp)) ch_fl |= ST_RANGE;\n"
        "        else if ((P.mask & 4u) != 0u) {\n"
        "            device float *cs = sum_out + ulong(b) * 4ul;\n"
        "            cs[0] = hex; cs[1] = tdp; cs[2] = min_dnbr; cs[3] = max_tcl;\n"
        "        }\n"
        "    }\n"
        "    if (ch_fl != 0u) set_st(st, ch_fl);\n"
        "    if (tgid == 0u && tid == 0u) max_it(st, nz);\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-Device Pipeline Cache, Scratch Pool & HETERO Calibration
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_SUMMARY_F32,
    K_COPY_F32,
    K_DIFF_VAL_GLOBALS,
    K_DIFF_BUILD_OP0,
    K_DIFF_COARSEN_OP,
    K_DIFF_COARSEN_DIAG,
    K_DIFF_FMG_COARSE,
    K_DIFF_INIT_FINE,
    K_DIFF_SUM_SF,
    K_DIFF_BUILD_RHS,
    K_DIFF_RBSOR,
    K_DIFF_MG_RESTRICT,
    K_DIFF_MG_COARSEST,
    K_DIFF_MG_PROLONG,
    K_DIFF_OUTER_P1,
    K_DIFF_OUTER_P2,
    K_DIFF_OUTER_NORM,
    K_DIFF_CHECK_CONV,
    K_DIFF_FINAL_RES,
    K_ADJ_KINETICS_DENOM,
    K_ADJ_PERT_P1,
    K_ADJ_PERT_P2,
    K_DEP_VAL_SHARED,
    K_DEP_CRAM16_SG32,
    K_DEP_CRAM16_TG64,
    K_KIN_VAL_GLOBAL,
    K_KIN_SOLVE,
    K_NEM_VAL_INIT,
    K_NEM_CMFD_SF_RHS,
    K_NEM_CMFD_RBSOR,
    K_NEM_CMFD_UPDATE_K,
    K_NEM_COMPUTE_J,
    K_NEM_AXIS_INIT_PS,
    K_NEM_AXIS_A3A4,
    K_NEM_AXIS_JACOBI,
    K_NEM_AXIS_J_DHAT,
    K_NEM_CHECK_FINAL,
    K_SUB_SOLVE,
    K_COUNT
};

static const char *const k_nuc_names[K_COUNT] = {
    "nuc_zero_u32",             "nuc_summary_f32",
    "nuc_copy_f32",             "nuc_diff_val_globals",
    "nuc_diff_build_op0",       "nuc_diff_coarsen_op",
    "nuc_diff_coarsen_diag",    "nuc_diff_fmg_coarse",
    "nuc_diff_init_fine",       "nuc_diff_sum_sf",
    "nuc_diff_build_rhs",       "nuc_diff_rbsor",
    "nuc_diff_mg_restrict",     "nuc_diff_mg_coarsest_solve",
    "nuc_diff_mg_prolong",      "nuc_diff_outer_p1",
    "nuc_diff_outer_p2",        "nuc_diff_outer_norm",
    "nuc_diff_check_conv",      "nuc_diff_final_res",
    "nuc_adj_kinetics_denom",   "nuc_adj_pert_p1",
    "nuc_adj_pert_p2",          "nuc_dep_val_shared",
    "nuc_dep_cram16_sg32",      "nuc_dep_cram16_tg64",
    "nuc_kin_val_global",       "nuc_kin_solve",
    "nuc_nem_val_init",         "nuc_nem_cmfd_sf_rhs",
    "nuc_nem_cmfd_rbsor",       "nuc_nem_cmfd_update_k",
    "nuc_nem_compute_j",        "nuc_nem_axis_init_ps",
    "nuc_nem_axis_a3a4",        "nuc_nem_axis_jacobi",
    "nuc_nem_axis_j_dhat",      "nuc_nem_check_final",
    "nuc_sub_solve",
};

typedef struct nuc_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
    struct nuc_gpu_cache *next;
} nuc_gpu_cache;

static pthread_mutex_t g_nuc_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static nuc_gpu_cache *g_nuc_cache_head = NULL;

static void clear_nuc_cache(nuc_gpu_cache *c)
{
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
    c->lib = nil;
    c->dev = nil;
}

static nuc_gpu_cache *get_nuc_gpu_cache(id<MTLDevice> dev, char *msg,
                                        size_t msz)
{
    pthread_mutex_lock(&g_nuc_cache_lock);
    for (nuc_gpu_cache *c = g_nuc_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_nuc_cache_lock);
            return c;
        }
    }
    NSString *src = [NSString stringWithFormat:@"%@%@%@",
                                               nuclear_metal_source_part1(),
                                               nuclear_metal_source_part2(),
                                               nuclear_metal_source_part3()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile nuclear Metal library");
        pthread_mutex_unlock(&g_nuc_cache_lock);
        return NULL;
    }
    nuc_gpu_cache *node = (nuc_gpu_cache *)calloc(1u, sizeof(nuc_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msz, "out of memory allocating nuclear GPU cache");
        pthread_mutex_unlock(&g_nuc_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;
    int ok = 1;
    for (int i = 0; i < K_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:k_nuc_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            set_msg(msg, msz, "missing nuclear Metal kernel function");
            ok = 0;
            break;
        }
        node->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (node->pso[i] == nil) {
            set_msg(msg, msz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "failed to build nuclear compute pipeline");
            ok = 0;
            break;
        }
    }
    if (!ok) {
        clear_nuc_cache(node);
        free(node);
        pthread_mutex_unlock(&g_nuc_cache_lock);
        return NULL;
    }
    node->next = g_nuc_cache_head;
    g_nuc_cache_head = node;
    pthread_mutex_unlock(&g_nuc_cache_lock);
    return node;
}

static inline int pso_fits(const nuc_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k] != nil && c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

static inline int pso_fits_sg32(const nuc_gpu_cache *c, int k, uint32_t tg)
{
    return pso_fits(c, k, tg) && c->pso[k].threadExecutionWidth == 32u;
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
    SC_14,
    SC_DUMMY,
    SC_PRIV_COUNT
};
enum { SH_STAT = 0, SH_AUX = 1, SH_COUNT };

typedef struct nuc_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} nuc_need;

@interface BmNuclearScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmNuclearScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

@interface BmNuclearScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmNuclearScratch *> *_free;
}
- (BmNuclearScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmNuclearScratch *)sc;
@end

@implementation BmNuclearScratchPool
- (instancetype)init
{
    if ((self = [super init]) != nil) {
        pthread_mutex_init(&_lock, NULL);
        _free = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmNuclearScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmNuclearScratch *picked = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmNuclearScratch *cand = _free[i];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            picked = cand;
            [_free removeObjectAtIndex:i];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (picked != nil) return picked;
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (ev == nil) return nil;
    BmNuclearScratch *sc = [[BmNuclearScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = ev;
    sc.doneSig = 0ull;
    return sc;
}
- (void)recycle:(BmNuclearScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < NUC_POOL_KEEP) {
        [_free addObject:sc];
    } else {
        for (NSUInteger i = 0u; i < _free.count; i++) {
            if (_free[i].doneEvent.signaledValue >= _free[i].doneSig) {
                _free[i] = sc;
                break;
            }
        }
    }
    pthread_mutex_unlock(&_lock);
}
@end

static int sc_prepare(BmNuclearScratch *sc, id<MTLDevice> dev,
                      const nuc_need *need)
{
    size_t total = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > NUC_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > NUC_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        size_t sz = req > 64u ? req : 64u;
        if (sc->_priv[i] == nil || sc->_priv[i].length < sz) {
            sc->_priv[i] =
                [dev newBufferWithLength:sz
                                 options:MTLResourceStorageModePrivate];
            if (sc->_priv[i] == nil) return 0;
        }
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        size_t sz = req > 64u ? req : 64u;
        if (sc->_sh[i] == nil || sc->_sh[i].length < sz) {
            sc->_sh[i] =
                [dev newBufferWithLength:sz
                                 options:MTLResourceStorageModeShared];
            if (sc->_sh[i] == nil) return 0;
        }
    }
    return 1;
}

enum {
    NUCOP_DEP = 0,
    NUCOP_KIN = 1,
    NUCOP_SUB = 2,
    NUCOP_PERT = 3,
    NUCOP_COUNT = 4
};

#define NUC_HETERO_SLOTS 8u

typedef struct nuc_hetero_track {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double frac;
} nuc_hetero_track;

struct bm_gpu_nuclear {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    nuc_gpu_cache *cache;
    BmNuclearScratchPool *pool;
    bm_nuclear_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    nuc_hetero_track tracks[NUCOP_COUNT][NUC_HETERO_SLOTS];
    uint32_t next_evict[NUCOP_COUNT];
};

static pthread_mutex_t g_nuclear_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static nuc_gpu_cache *lazy_cache_build(bm_gpu_nuclear *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    nuc_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_nuclear_build_lock);
    if (c->cache == NULL) {
        nuc_gpu_cache *built = get_nuc_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    nuc_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_nuclear_build_lock);
    return out;
}

static nuc_gpu_cache *lazy_cache_get(const bm_gpu_nuclear *ctx_in)
{
    return lazy_cache_build((bm_gpu_nuclear *)ctx_in, NULL, 0u);
}

static inline uint64_t nuc_shape_key(uint32_t op, uint64_t a, uint64_t b,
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

static nuc_hetero_track *hetero_find_locked(bm_gpu_nuclear *ctx, uint32_t op,
                                            uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < NUC_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % NUC_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    nuc_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

// Mutex-locked split_override read + call-3 GPU-alone probe lowered to
// tr->frac >= 0.50 for coarse 128B-aligned batches + rate-gated CPU solo probe.
static double hetero_choose_frac(bm_gpu_nuclear *ctx, uint32_t op, uint64_t key,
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
    nuc_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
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
        if (f <= 0.0) f = NUC_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = init_frac;
    } else if (tr->calls == NUC_HETERO_ALONE_TICK && f >= 0.50 && f < 1.0) {
        *is_probe_out = 2;
        f = 1.0;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_nuclear *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac,
                          int gpu_shadowed)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    nuc_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    tr->calls++;
    tr->recal = ((tr->calls & (NUC_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;

    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            tr->gpu_rate = (tr->calls <= NUC_HETERO_CAL_CALLS ||
                            tr->gpu_rate <= 0.0)
                               ? r
                               : (1.0 - NUC_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     NUC_HETERO_RATE_ALPHA * r;
            if (tr->cpu_rate > 0.0 && tr->calls <= NUC_HETERO_CAL_CALLS) {
                double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
                if (nf < NUC_HETERO_MIN_FRAC) nf = 0.0;
                else if (nf > NUC_HETERO_MAX_FRAC) nf = 1.0;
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
            tr->cpu_rate = (tr->calls <= NUC_HETERO_CAL_CALLS ||
                            tr->cpu_rate <= 0.0)
                               ? r
                               : (1.0 - NUC_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     NUC_HETERO_RATE_ALPHA * r;
            if (tr->gpu_rate > 0.0 && tr->calls <= NUC_HETERO_CAL_CALLS) {
                double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
                if (nf < NUC_HETERO_MIN_FRAC) nf = 0.0;
                else if (nf > NUC_HETERO_MAX_FRAC) nf = 1.0;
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
            if (tr->gpu_rate <= 0.0 || tr->calls <= NUC_HETERO_CAL_CALLS ||
                gr > tr->gpu_rate * NUC_HETERO_SNAP_RATIO ||
                tr->gpu_rate > gr * NUC_HETERO_SNAP_RATIO) {
                tr->gpu_rate = gr;
            } else {
                tr->gpu_rate = (1.0 - NUC_HETERO_RATE_ALPHA) * tr->gpu_rate +
                               NUC_HETERO_RATE_ALPHA * gr;
            }
        }
        if (tr->cpu_rate <= 0.0 || tr->calls <= NUC_HETERO_CAL_CALLS ||
            cr > tr->cpu_rate * NUC_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * NUC_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - NUC_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           NUC_HETERO_RATE_ALPHA * cr;
        }
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (tr->gpu_alone_ns > 0.0 && wall_ns > tr->gpu_alone_ns * 1.03 &&
            tr->calls >= 3u) {
            nf = 1.0;
        } else if (tr->cpu_alone_ns > 0.0 &&
                   wall_ns > tr->cpu_alone_ns * 1.03 && tr->calls >= 3u) {
            nf = 0.0;
        } else {
            if (nf < NUC_HETERO_MIN_FRAC) nf = 0.0;
            else if (nf > NUC_HETERO_MAX_FRAC) nf = 1.0;
        }
        if (fabs(nf - tr->frac) >= NUC_HETERO_HYSTERESIS ||
            tr->calls <= NUC_HETERO_CAL_CALLS || nf == 0.0 || nf == 1.0) {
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

static bm_status wait_sc_cb(id<MTLCommandBuffer> cb, BmNuclearScratch *sc,
                            double *gpu_ns_out)
{
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];
    uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - t0 > NUC_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    if (cb.status == MTLCommandBufferStatusError) return BM_ERR_GPU;
    if (gpu_ns_out != NULL) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        *gpu_ns_out = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9 : 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Lifecycle & Split Override
// ---------------------------------------------------------------------------

bm_status bm_gpu_nuclear_create(void *device, void *queue,
                                bm_nuclear_mode mode, bm_gpu_nuclear **out,
                                char *message, size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid nuclear create argument");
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
    BmNuclearScratchPool *pool = [[BmNuclearScratchPool alloc] init];
    if (pool == nil) {
        set_msg(message, message_size, "failed to allocate scratch pool");
        return BM_ERR_MEMORY;
    }
    bm_gpu_nuclear *ctx = (bm_gpu_nuclear *)calloc(1u, sizeof(bm_gpu_nuclear));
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
    if (mode != BM_NUCLEAR_CPU && mode != BM_NUCLEAR_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_nuclear_free(ctx);
        return BM_ERR_METAL;
    }
    *out = ctx;
    return BM_OK;
}

void bm_gpu_nuclear_free(bm_gpu_nuclear *ctx)
{
    if (ctx == NULL) return;
    pthread_mutex_destroy(&ctx->cal_lock);
    ctx->pool = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    free(ctx);
}

bm_status bm_gpu_nuclear_set_split(bm_gpu_nuclear *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

static inline float ctx_read_split(bm_gpu_nuclear *ctx)
{
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    pthread_mutex_unlock(&ctx->cal_lock);
    return ov;
}

// ---------------------------------------------------------------------------
// Internal Shared 3D Multi-Group MG-Diffusion Encoder (Pillars 1 & 6)
// ---------------------------------------------------------------------------

#define NUC_GPU_MG_MAX_LV 5u

typedef struct nuc_gpu_mg_dim {
    uint32_t nx, ny, nz;
    size_t nc;
    size_t op_off;  // float4 elements in SC_0
    size_t rs_off;  // float elements in SC_1
    size_t u_off;   // float elements in SC_2 (levels >= 1)
    size_t rhs_off; // float elements in SC_3 (levels >= 1)
} nuc_gpu_mg_dim;

static uint32_t plan_mg_dims(uint32_t nx, uint32_t ny, uint32_t nz, uint32_t G,
                             int use_mg, nuc_gpu_mg_dim dims[NUC_GPU_MG_MAX_LV],
                             size_t *op_tot_f4, size_t *rs_tot_f,
                             size_t *u_tot_f, size_t *rhs_tot_f)
{
    uint32_t n_lv = 1u;
    dims[0].nx = nx;
    dims[0].ny = ny;
    dims[0].nz = nz;
    dims[0].nc = (size_t)nx * ny * nz;
    if (use_mg) {
        while (n_lv < NUC_GPU_MG_MAX_LV) {
            uint32_t px = dims[n_lv - 1u].nx, py = dims[n_lv - 1u].ny,
                     pz = dims[n_lv - 1u].nz;
            if (px <= 8u && py <= 8u && pz <= 8u) break;
            uint32_t cx = (px + 1u) >> 1, cy = (py + 1u) >> 1,
                     cz = (pz + 1u) >> 1;
            if (cx < 2u || cy < 2u || cz < 2u) break;
            dims[n_lv].nx = cx;
            dims[n_lv].ny = cy;
            dims[n_lv].nz = cz;
            dims[n_lv].nc = (size_t)cx * cy * cz;
            n_lv++;
        }
    }
    size_t op_o = 0u, rs_o = 0u, u_o = 0u, r_o = 0u;
    for (uint32_t lv = 0u; lv < n_lv; lv++) {
        dims[lv].op_off = op_o;
        dims[lv].rs_off = rs_o;
        op_o += (size_t)G * dims[lv].nc;
        rs_o += (size_t)G * dims[lv].nc;
        if (lv > 0u) {
            dims[lv].u_off = u_o;
            dims[lv].rhs_off = r_o;
            u_o += dims[lv].nc;
            r_o += dims[lv].nc;
        } else {
            dims[lv].u_off = 0u;
            dims[lv].rhs_off = 0u;
        }
    }
    *op_tot_f4 = op_o;
    *rs_tot_f = rs_o;
    *u_tot_f = u_o > 0u ? u_o : 16u;
    *rhs_tot_f = r_o > 0u ? r_o : 16u;
    return n_lv;
}

static void encode_rbsor_3d(id<MTLComputeCommandEncoder> enc,
                            const nuc_gpu_cache *cache, id<MTLBuffer> op_buf,
                            size_t op_byte_off, id<MTLBuffer> rhs_buf,
                            size_t rhs_byte_off, id<MTLBuffer> u_buf,
                            size_t u_byte_off, id<MTLBuffer> stat_buf,
                            uint32_t nx, uint32_t ny, uint32_t nz,
                            uint32_t op_off_f4, float omega, uint32_t sweeps)
{
    uint32_t hx = (nx + 1u) >> 1;
    MTLSize tg = MTLSizeMake(8u, 8u, 4u);
    MTLSize gr = MTLSizeMake(div_up(hx, 8u), div_up(ny, 8u), div_up(nz, 4u));
    [enc setComputePipelineState:cache->pso[K_DIFF_RBSOR]];
    [enc setBuffer:op_buf offset:op_byte_off atIndex:0];
    [enc setBuffer:rhs_buf offset:rhs_byte_off atIndex:1];
    [enc setBuffer:u_buf offset:u_byte_off atIndex:2];
    [enc setBuffer:stat_buf offset:0 atIndex:3];
    for (uint32_t s = 0u; s < sweeps; s++) {
        for (uint32_t col = 0u; col < 2u; col++) {
            NucMgStepP mp;
            memset(&mp, 0, sizeof mp);
            mp.nx = nx;
            mp.ny = ny;
            mp.nz = nz;
            mp.color = col;
            mp.op_off = op_off_f4;
            mp.omega = omega;
            [enc setBytes:&mp length:sizeof mp atIndex:4];
            [enc dispatchThreadgroups:gr threadsPerThreadgroup:tg];
        }
    }
}

static bm_status diff_adj_encode_core(
    bm_gpu_nuclear *ctx, id<MTLCommandBuffer> cb, BmNuclearScratch *sc,
    id<MTLBuffer> b_d, size_t o_d, id<MTLBuffer> b_sr, size_t o_sr,
    id<MTLBuffer> b_nsf, size_t o_nsf, id<MTLBuffer> b_ss, size_t o_ss,
    id<MTLBuffer> b_chi, size_t o_chi, id<MTLBuffer> b_phi_init,
    size_t o_phi_init, id<MTLBuffer> b_chi_d, size_t o_chi_d,
    id<MTLBuffer> b_inv_v, size_t o_inv_v, id<MTLBuffer> b_phi_fwd,
    size_t o_phi_fwd, id<MTLBuffer> b_phi_out, size_t o_phi_out,
    id<MTLBuffer> b_power, size_t o_power, id<MTLBuffer> b_keff, size_t o_keff,
    id<MTLBuffer> b_res, size_t o_res, id<MTLBuffer> b_sum, size_t o_sum,
    const NucDiffP *dp_in, uint32_t n_inner, int use_mg, uint32_t n_perturbs,
    int want_diag, int do_kinetics)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t nx = dp_in->nx, ny = dp_in->ny, nz = dp_in->nz, G = dp_in->G;
    size_t nc = (size_t)nx * ny * nz;
    size_t gnc = (size_t)G * nc;
    nuc_gpu_mg_dim dims[NUC_GPU_MG_MAX_LV];
    size_t op_f4 = 0u, rs_f = 0u, u_f = 0u, rhs_f = 0u;
    uint32_t n_lv = plan_mg_dims(nx, ny, nz, G, use_mg, dims, &op_f4, &rs_f,
                                 &u_f, &rhs_f);
    uint32_t clv = n_lv - 1u;
    size_t ncc = dims[clv].nc;
    size_t cphi_f = (2u * (size_t)G + 2u + (size_t)G * G) * ncc;
    uint32_t n_red_blks = div_up((uint32_t)nc, 256u);
    if (n_red_blks > 256u) n_red_blks = 256u;

    nuc_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = op_f4 * 4u * sizeof(float);  // op levels
    need.priv[SC_1] = rs_f * sizeof(float);        // rowsum levels
    need.priv[SC_2] = u_f * sizeof(float);         // mg u levels
    need.priv[SC_3] = rhs_f * sizeof(float);       // mg rhs levels
    need.priv[SC_4] = nc * sizeof(float);          // sf_cur
    need.priv[SC_5] = nc * sizeof(float);          // sf_new
    need.priv[SC_6] = nc * sizeof(float);          // rhs_g
    need.priv[SC_7] = cphi_f * sizeof(float);      // FMG coarse workspace
    need.priv[SC_8] = (size_t)n_red_blks * 4u * sizeof(float); // partials
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(NucStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const nuc_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_DIFF_VAL_GLOBALS, 256u) ||
        !pso_fits(c, K_DIFF_BUILD_OP0, 256u) ||
        !pso_fits(c, K_DIFF_FMG_COARSE, 256u) ||
        !pso_fits(c, K_DIFF_RBSOR, 256u) ||
        !pso_fits(c, K_DIFF_OUTER_P1, 256u) ||
        !pso_fits(c, K_DIFF_FINAL_RES, 256u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    NucDiffP dp = *dp_in;
    dp.c_nx = dims[clv].nx;
    dp.c_ny = dims[clv].ny;
    dp.c_nz = dims[clv].nz;
    dp.c_shift = (n_lv > 1u && b_phi_init == nil) ? clv : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(NucStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    // 1. Validate globals + build level-0 operator
    [enc setComputePipelineState:c->pso[K_DIFF_VAL_GLOBALS]];
    [enc setBuffer:b_chi offset:o_chi atIndex:0];
    [enc setBuffer:(b_chi_d != nil ? b_chi_d : dummy)
            offset:(b_chi_d != nil ? o_chi_d : 0u)
           atIndex:1];
    [enc setBuffer:(b_inv_v != nil ? b_inv_v : dummy)
            offset:(b_inv_v != nil ? o_inv_v : 0u)
           atIndex:2];
    [enc setBuffer:b_nsf offset:o_nsf atIndex:3];
    [enc setBuffer:(b_ss != nil ? b_ss : dummy)
            offset:(b_ss != nil ? o_ss : 0u)
           atIndex:4];
    [enc setBuffer:(b_phi_init != nil ? b_phi_init : dummy)
            offset:(b_phi_init != nil ? o_phi_init : 0u)
           atIndex:5];
    [enc setBuffer:(b_phi_fwd != nil ? b_phi_fwd : dummy)
            offset:(b_phi_fwd != nil ? o_phi_fwd : 0u)
           atIndex:6];
    [enc setBuffer:stat_buf offset:0 atIndex:7];
    [enc setBytes:&dp length:sizeof dp atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_DIFF_BUILD_OP0]];
    [enc setBuffer:b_d offset:o_d atIndex:0];
    [enc setBuffer:b_sr offset:o_sr atIndex:1];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:3];
    [enc setBuffer:stat_buf offset:0 atIndex:4];
    [enc setBytes:&dp length:sizeof dp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nx, 8u), div_up(ny, 8u),
                                          div_up(nz * G, 4u))
        threadsPerThreadgroup:MTLSizeMake(8u, 8u, 4u)];

    // 2. Build Galerkin coarse levels
    for (uint32_t lv = 1u; lv < n_lv; lv++) {
        NucMgStepP mp;
        memset(&mp, 0, sizeof mp);
        mp.nx = dims[lv - 1u].nx;
        mp.ny = dims[lv - 1u].ny;
        mp.nz = dims[lv - 1u].nz;
        mp.c_nx = dims[lv].nx;
        mp.c_ny = dims[lv].ny;
        mp.c_nz = dims[lv].nz;
        mp.G = G;
        MTLSize gr = MTLSizeMake(div_up(mp.c_nx, 8u), div_up(mp.c_ny, 8u),
                                 div_up(mp.c_nz * G, 4u));
        MTLSize tg = MTLSizeMake(8u, 8u, 4u);
        [enc setComputePipelineState:c->pso[K_DIFF_COARSEN_OP]];
        [enc setBuffer:sc->_priv[SC_0]
                offset:dims[lv - 1u].op_off * 16u
               atIndex:0];
        [enc setBuffer:sc->_priv[SC_1]
                offset:dims[lv - 1u].rs_off * 4u
               atIndex:1];
        [enc setBuffer:sc->_priv[SC_0]
                offset:dims[lv].op_off * 16u
               atIndex:2];
        [enc setBuffer:sc->_priv[SC_1]
                offset:dims[lv].rs_off * 4u
               atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&mp length:sizeof mp atIndex:5];
        [enc dispatchThreadgroups:gr threadsPerThreadgroup:tg];

        [enc setComputePipelineState:c->pso[K_DIFF_COARSEN_DIAG]];
        [enc setBuffer:sc->_priv[SC_0]
                offset:dims[lv].op_off * 16u
               atIndex:0];
        [enc setBuffer:sc->_priv[SC_1]
                offset:dims[lv].rs_off * 4u
               atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&mp length:sizeof mp atIndex:3];
        [enc dispatchThreadgroups:gr threadsPerThreadgroup:tg];
    }

    // 3. Optional FMG coarsest eigenvalue warm-start
    if (dp.c_shift > 0u) {
        [enc setComputePipelineState:c->pso[K_DIFF_FMG_COARSE]];
        [enc setBuffer:sc->_priv[SC_0]
                offset:dims[clv].op_off * 16u
               atIndex:0];
        [enc setBuffer:b_nsf offset:o_nsf atIndex:1];
        [enc setBuffer:(b_ss != nil ? b_ss : dummy)
                offset:(b_ss != nil ? o_ss : 0u)
               atIndex:2];
        [enc setBuffer:b_chi offset:o_chi atIndex:3];
        [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:4];
        [enc setBuffer:stat_buf offset:0 atIndex:5];
        [enc setBytes:&dp length:sizeof dp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    // 4. Initialize fine phi_out and sf_cur
    [enc setComputePipelineState:c->pso[K_DIFF_INIT_FINE]];
    [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:0];
    [enc setBuffer:(b_phi_init != nil ? b_phi_init : dummy)
            offset:(b_phi_init != nil ? o_phi_init : 0u)
           atIndex:1];
    [enc setBuffer:b_nsf offset:o_nsf atIndex:2];
    [enc setBuffer:b_chi offset:o_chi atIndex:3];
    [enc setBuffer:b_phi_out offset:o_phi_out atIndex:4];
    [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:5];
    [enc setBuffer:stat_buf offset:0 atIndex:6];
    [enc setBytes:&dp length:sizeof dp atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nx, 8u), div_up(ny, 8u),
                                          div_up(nz, 4u))
        threadsPerThreadgroup:MTLSizeMake(8u, 8u, 4u)];

    uint32_t nc32 = (uint32_t)nc;
    [enc setComputePipelineState:c->pso[K_DIFF_SUM_SF]];
    [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:0];
    [enc setBuffer:stat_buf offset:0 atIndex:1];
    [enc setBytes:&nc32 length:sizeof nc32 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // 5. Outer power iterations with inner Galerkin MG V-cycle + RB-SOR
    uint32_t n_pre = (n_inner + 1u) / 2u;
    uint32_t n_post = n_inner - n_pre;
    if (n_lv > 1u && n_post == 0u) n_post = 1u;
    uint32_t gr_nc = div_up(nc32, 256u);

    for (uint32_t it = 0u; it < dp.max_outer; it++) {
        for (uint32_t gg = 0u; gg < G; gg++) {
            uint32_t g = dp.is_adj != 0u ? (G - 1u - gg) : gg;
            uint32_t g_it[2] = {g, it};
            [enc setComputePipelineState:c->pso[K_DIFF_BUILD_RHS]];
            [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:0];
            [enc setBuffer:b_phi_out offset:o_phi_out atIndex:1];
            [enc setBuffer:b_nsf offset:o_nsf atIndex:2];
            [enc setBuffer:(b_ss != nil ? b_ss : dummy)
                    offset:(b_ss != nil ? o_ss : 0u)
                   atIndex:3];
            [enc setBuffer:b_chi offset:o_chi atIndex:4];
            [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:5];
            [enc setBuffer:stat_buf offset:0 atIndex:6];
            [enc setBytes:&dp length:sizeof dp atIndex:7];
            [enc setBytes:g_it length:sizeof g_it atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(gr_nc, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            // Pre-smooth fine level 0
            encode_rbsor_3d(enc, c, sc->_priv[SC_0], 0u, sc->_priv[SC_6], 0u,
                            b_phi_out, o_phi_out + (size_t)g * nc * 4u,
                            stat_buf, nx, ny, nz, (uint32_t)((size_t)g * nc),
                            dp.omega, n_pre);

            if (n_lv > 1u) {
                // Restrict down
                for (uint32_t lv = 0u; lv + 1u < n_lv; lv++) {
                    NucMgStepP mp;
                    memset(&mp, 0, sizeof mp);
                    mp.nx = dims[lv].nx;
                    mp.ny = dims[lv].ny;
                    mp.nz = dims[lv].nz;
                    mp.c_nx = dims[lv + 1u].nx;
                    mp.c_ny = dims[lv + 1u].ny;
                    mp.c_nz = dims[lv + 1u].nz;
                    mp.op_off = (uint32_t)((size_t)g * dims[lv].nc);
                    [enc setComputePipelineState:c->pso[K_DIFF_MG_RESTRICT]];
                    [enc setBuffer:sc->_priv[SC_0]
                            offset:dims[lv].op_off * 16u
                           atIndex:0];
                    [enc setBuffer:(lv == 0u ? b_phi_out : sc->_priv[SC_2])
                            offset:(lv == 0u
                                        ? (o_phi_out + (size_t)g * nc * 4u)
                                        : (dims[lv].u_off * 4u))
                           atIndex:1];
                    [enc setBuffer:(lv == 0u ? sc->_priv[SC_6] : sc->_priv[SC_3])
                            offset:(lv == 0u ? 0u : (dims[lv].rhs_off * 4u))
                           atIndex:2];
                    [enc setBuffer:sc->_priv[SC_2]
                            offset:dims[lv + 1u].u_off * 4u
                           atIndex:3];
                    [enc setBuffer:sc->_priv[SC_3]
                            offset:dims[lv + 1u].rhs_off * 4u
                           atIndex:4];
                    [enc setBuffer:stat_buf offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof mp atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(div_up(mp.c_nx, 8u),
                                                          div_up(mp.c_ny, 8u),
                                                          div_up(mp.c_nz, 4u))
                        threadsPerThreadgroup:MTLSizeMake(8u, 8u, 4u)];
                    if (lv + 2u < n_lv) {
                        encode_rbsor_3d(
                            enc, c, sc->_priv[SC_0],
                            dims[lv + 1u].op_off * 16u, sc->_priv[SC_3],
                            dims[lv + 1u].rhs_off * 4u, sc->_priv[SC_2],
                            dims[lv + 1u].u_off * 4u, stat_buf,
                            dims[lv + 1u].nx, dims[lv + 1u].ny,
                            dims[lv + 1u].nz,
                            (uint32_t)((size_t)g * dims[lv + 1u].nc), dp.omega,
                            2u);
                    }
                }
                // Coarsest single-TG solve
                NucMgStepP cmp;
                memset(&cmp, 0, sizeof cmp);
                cmp.nx = dims[clv].nx;
                cmp.ny = dims[clv].ny;
                cmp.nz = dims[clv].nz;
                cmp.sweeps = 12u;
                cmp.op_off = (uint32_t)((size_t)g * dims[clv].nc);
                cmp.omega = dp.omega;
                [enc setComputePipelineState:c->pso[K_DIFF_MG_COARSEST]];
                [enc setBuffer:sc->_priv[SC_0]
                        offset:dims[clv].op_off * 16u
                       atIndex:0];
                [enc setBuffer:sc->_priv[SC_3]
                        offset:dims[clv].rhs_off * 4u
                       atIndex:1];
                [enc setBuffer:sc->_priv[SC_2]
                        offset:dims[clv].u_off * 4u
                       atIndex:2];
                [enc setBuffer:stat_buf offset:0 atIndex:3];
                [enc setBytes:&cmp length:sizeof cmp atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                // Prolongate up
                for (uint32_t lv = n_lv - 1u; lv > 0u; lv--) {
                    NucMgStepP pmp;
                    memset(&pmp, 0, sizeof pmp);
                    pmp.nx = dims[lv - 1u].nx;
                    pmp.ny = dims[lv - 1u].ny;
                    pmp.nz = dims[lv - 1u].nz;
                    pmp.c_nx = dims[lv].nx;
                    pmp.c_ny = dims[lv].ny;
                    pmp.c_nz = dims[lv].nz;
                    [enc setComputePipelineState:c->pso[K_DIFF_MG_PROLONG]];
                    [enc setBuffer:(lv == 1u ? b_phi_out : sc->_priv[SC_2])
                            offset:(lv == 1u
                                        ? (o_phi_out + (size_t)g * nc * 4u)
                                        : (dims[lv - 1u].u_off * 4u))
                           atIndex:0];
                    [enc setBuffer:sc->_priv[SC_2]
                            offset:dims[lv].u_off * 4u
                           atIndex:1];
                    [enc setBuffer:stat_buf offset:0 atIndex:2];
                    [enc setBytes:&pmp length:sizeof pmp atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(div_up(pmp.nx, 8u),
                                                          div_up(pmp.ny, 8u),
                                                          div_up(pmp.nz, 4u))
                        threadsPerThreadgroup:MTLSizeMake(8u, 8u, 4u)];
                    uint32_t sw = (lv == 1u) ? n_post : 2u;
                    if (sw > 0u) {
                        encode_rbsor_3d(
                            enc, c, sc->_priv[SC_0],
                            dims[lv - 1u].op_off * 16u,
                            (lv == 1u ? sc->_priv[SC_6] : sc->_priv[SC_3]),
                            (lv == 1u ? 0u : dims[lv - 1u].rhs_off * 4u),
                            (lv == 1u ? b_phi_out : sc->_priv[SC_2]),
                            (lv == 1u ? (o_phi_out + (size_t)g * nc * 4u)
                                      : dims[lv - 1u].u_off * 4u),
                            stat_buf, dims[lv - 1u].nx, dims[lv - 1u].ny,
                            dims[lv - 1u].nz,
                            (uint32_t)((size_t)g * dims[lv - 1u].nc), dp.omega,
                            sw);
                    }
                }
            } else if (n_post > 0u) {
                encode_rbsor_3d(enc, c, sc->_priv[SC_0], 0u, sc->_priv[SC_6],
                                0u, b_phi_out, o_phi_out + (size_t)g * nc * 4u,
                                stat_buf, nx, ny, nz,
                                (uint32_t)((size_t)g * nc), dp.omega, n_post);
            }
        }

        // Outer Rayleigh k_eff + normalization + convergence check
        uint32_t nb_it[2] = {n_red_blks, it};
        [enc setComputePipelineState:c->pso[K_DIFF_OUTER_P1]];
        [enc setBuffer:b_phi_out offset:o_phi_out atIndex:0];
        [enc setBuffer:b_nsf offset:o_nsf atIndex:1];
        [enc setBuffer:b_chi offset:o_chi atIndex:2];
        [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:4];
        [enc setBuffer:stat_buf offset:0 atIndex:5];
        [enc setBytes:&dp length:sizeof dp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_red_blks, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_DIFF_OUTER_P2]];
        [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBytes:&dp length:sizeof dp atIndex:2];
        [enc setBytes:nb_it length:sizeof nb_it atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_DIFF_OUTER_NORM]];
        [enc setBuffer:b_phi_out offset:o_phi_out atIndex:0];
        [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:3];
        [enc setBuffer:stat_buf offset:0 atIndex:4];
        [enc setBytes:&dp length:sizeof dp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_red_blks, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        if (dp.fixed_iters == 0u && it >= 2u) {
            [enc setComputePipelineState:c->pso[K_DIFF_CHECK_CONV]];
            [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:0];
            [enc setBuffer:stat_buf offset:0 atIndex:1];
            [enc setBytes:&dp length:sizeof dp atIndex:2];
            [enc setBytes:nb_it length:sizeof nb_it atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
    }

    // 6. Final exact eigenvalue residual + outputs
    [enc setComputePipelineState:c->pso[K_DIFF_FINAL_RES]];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
    [enc setBuffer:b_phi_out offset:o_phi_out atIndex:1];
    [enc setBuffer:b_nsf offset:o_nsf atIndex:2];
    [enc setBuffer:(b_ss != nil ? b_ss : dummy)
            offset:(b_ss != nil ? o_ss : 0u)
           atIndex:3];
    [enc setBuffer:b_chi offset:o_chi atIndex:4];
    [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:5];
    [enc setBuffer:(b_power != nil ? b_power : dummy)
            offset:(b_power != nil ? o_power : 0u)
           atIndex:6];
    [enc setBuffer:b_keff offset:o_keff atIndex:7];
    [enc setBuffer:(b_res != nil ? b_res : dummy)
            offset:(b_res != nil ? o_res : 0u)
           atIndex:8];
    [enc setBuffer:stat_buf offset:0 atIndex:9];
    [enc setBytes:&dp length:sizeof dp atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (do_kinetics) {
        [enc setComputePipelineState:c->pso[K_ADJ_KINETICS_DENOM]];
        [enc setBuffer:b_phi_out offset:o_phi_out atIndex:0];
        [enc setBuffer:(b_phi_fwd != nil ? b_phi_fwd : dummy)
                offset:(b_phi_fwd != nil ? o_phi_fwd : 0u)
               atIndex:1];
        [enc setBuffer:b_nsf offset:o_nsf atIndex:2];
        [enc setBuffer:b_chi offset:o_chi atIndex:3];
        [enc setBuffer:(b_chi_d != nil ? b_chi_d : dummy)
                offset:(b_chi_d != nil ? o_chi_d : 0u)
               atIndex:4];
        [enc setBuffer:(b_inv_v != nil ? b_inv_v : dummy)
                offset:(b_inv_v != nil ? o_inv_v : 0u)
               atIndex:5];
        [enc setBuffer:b_keff offset:o_keff atIndex:6];
        [enc setBuffer:stat_buf offset:0 atIndex:7];
        [enc setBytes:&dp length:sizeof dp atIndex:8];
        [enc setBytes:&n_perturbs length:sizeof n_perturbs atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (b_sum != nil || want_diag) {
        uint32_t cfg[4] = {(uint32_t)gnc, 1u,
                           (n_perturbs > 0u ? n_perturbs : (uint32_t)nc),
                           (b_sum != nil ? 1u : 0u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:b_phi_out offset:o_phi_out atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(b_sum != nil ? b_sum : dummy)
                offset:(b_sum != nil ? o_sum : 0u)
               atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1 Public GPU API: diff3d (_encode + synchronous)
// ---------------------------------------------------------------------------

static bm_status diff3d_validate_bufs(
    id<MTLDevice> dev, bm_nuclear_buf d_in, bm_nuclear_buf sigma_r_in,
    bm_nuclear_buf nu_sigma_f_in, bm_nuclear_buf sigma_s_in,
    bm_nuclear_buf chi_in, bm_nuclear_buf phi_init, bm_nuclear_buf phi_out,
    bm_nuclear_buf power_out, bm_nuclear_buf keff_out, bm_nuclear_buf res_out,
    bm_nuclear_buf summary, const bm_nuclear_diff3d_params *params,
    int *any_priv_out)
{
    size_t nc = (size_t)params->nx * params->ny * params->nz;
    size_t gnc = (size_t)params->n_groups * nc;
    size_t g2nc = (size_t)params->n_groups * gnc;
    id<MTLBuffer> b_d = (__bridge id<MTLBuffer>)d_in.buf;
    id<MTLBuffer> b_sr = (__bridge id<MTLBuffer>)sigma_r_in.buf;
    id<MTLBuffer> b_nsf = (__bridge id<MTLBuffer>)nu_sigma_f_in.buf;
    id<MTLBuffer> b_ss = (__bridge id<MTLBuffer>)sigma_s_in.buf;
    id<MTLBuffer> b_chi = (__bridge id<MTLBuffer>)chi_in.buf;
    id<MTLBuffer> b_pi = (__bridge id<MTLBuffer>)phi_init.buf;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)phi_out.buf;
    id<MTLBuffer> b_pw = (__bridge id<MTLBuffer>)power_out.buf;
    id<MTLBuffer> b_k = (__bridge id<MTLBuffer>)keff_out.buf;
    id<MTLBuffer> b_r = (__bridge id<MTLBuffer>)res_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_d, d_in.off, gnc * 4u) ||
        !check_range(dev, b_sr, sigma_r_in.off, gnc * 4u) ||
        !check_range(dev, b_nsf, nu_sigma_f_in.off, gnc * 4u) ||
        !check_range(dev, b_chi, chi_in.off, (size_t)params->n_groups * 4u) ||
        !check_range(dev, b_po, phi_out.off, gnc * 4u) ||
        !check_range(dev, b_k, keff_out.off, 4u)) {
        return BM_ERR_ARG;
    }
    if (b_ss != nil && !check_range(dev, b_ss, sigma_s_in.off, g2nc * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_pi != nil && !check_range(dev, b_pi, phi_init.off, gnc * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_pw != nil && !check_range(dev, b_pw, power_out.off, nc * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_r != nil && !check_range(dev, b_r, res_out.off, 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, NUC_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    const nuc_mtl_range outs[] = {
        {b_po, phi_out.off, gnc * 4u},
        {b_pw, power_out.off, b_pw != nil ? nc * 4u : 0u},
        {b_k, keff_out.off, 4u},
        {b_r, res_out.off, b_r != nil ? 4u : 0u},
        {b_sm, summary.off, b_sm != nil ? NUC_SUM_BYTES : 0u},
    };
    const nuc_mtl_range ins[] = {
        {b_d, d_in.off, gnc * 4u},
        {b_sr, sigma_r_in.off, gnc * 4u},
        {b_nsf, nu_sigma_f_in.off, gnc * 4u},
        {b_ss, sigma_s_in.off, b_ss != nil ? g2nc * 4u : 0u},
        {b_chi, chi_in.off, (size_t)params->n_groups * 4u},
        {b_pi, phi_init.off, b_pi != nil ? gnc * 4u : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 6u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_d) || is_private_buf(b_sr) ||
                        is_private_buf(b_nsf) || is_private_buf(b_ss) ||
                        is_private_buf(b_chi) || is_private_buf(b_pi) ||
                        is_private_buf(b_po) || is_private_buf(b_pw) ||
                        is_private_buf(b_k) || is_private_buf(b_r) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

bm_status bm_gpu_nuclear_diff3d_f32_encode(
    bm_gpu_nuclear *ctx, void *cb_ptr, bm_nuclear_buf d_in,
    bm_nuclear_buf sigma_r_in, bm_nuclear_buf nu_sigma_f_in,
    bm_nuclear_buf sigma_s_in, bm_nuclear_buf chi_in, bm_nuclear_buf phi_init,
    bm_nuclear_buf phi_out, bm_nuclear_buf power_out, bm_nuclear_buf keff_out,
    bm_nuclear_buf res_out, bm_nuclear_buf summary,
    const bm_nuclear_diff3d_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_nuclear_diff3d_params_check(params);
    if (st != BM_OK) return st;
    st = diff3d_validate_bufs(ctx->dev, d_in, sigma_r_in, nu_sigma_f_in,
                              sigma_s_in, chi_in, phi_init, phi_out, power_out,
                              keff_out, res_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmNuclearScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;

    NucDiffP dp;
    memset(&dp, 0, sizeof dp);
    dp.nx = params->nx;
    dp.ny = params->ny;
    dp.nz = params->nz;
    dp.G = params->n_groups;
    dp.mask = (sigma_s_in.buf != NULL ? 1u : 0u) |
              (phi_init.buf != NULL ? 2u : 0u) |
              (power_out.buf != NULL ? 4u : 0u) |
              (res_out.buf != NULL ? 8u : 0u);
    dp.is_adj = 0u;
    dp.fixed_iters = (params->flags & BM_NUCLEAR_DIFF_FLAG_FIXED_ITERS) != 0u ? 1u : 0u;
    dp.max_outer = params->max_outer;
    for (int f = 0; f < 6; f++) {
        dp.bc[f] = params->bc_type[f];
        dp.albedo[f] = params->albedo[f];
    }
    dp.dx = params->dx;
    dp.dy = params->dy;
    dp.dz = params->dz;
    dp.omega = params->omega == 0.0f ? 1.35f : params->omega;
    dp.wielandt = params->wielandt_shift;
    dp.tol = params->tol == 0.0f ? 1e-6f : params->tol;
    uint32_t n_inner = params->n_inner == 0u ? 4u : params->n_inner;
    int use_mg = (params->flags & BM_NUCLEAR_DIFF_FLAG_NO_MG) == 0u;

    st = diff_adj_encode_core(
        ctx, cb, sc, (__bridge id<MTLBuffer>)d_in.buf, d_in.off,
        (__bridge id<MTLBuffer>)sigma_r_in.buf, sigma_r_in.off,
        (__bridge id<MTLBuffer>)nu_sigma_f_in.buf, nu_sigma_f_in.off,
        (__bridge id<MTLBuffer>)sigma_s_in.buf, sigma_s_in.off,
        (__bridge id<MTLBuffer>)chi_in.buf, chi_in.off,
        (__bridge id<MTLBuffer>)phi_init.buf, phi_init.off, nil, 0u, nil, 0u,
        nil, 0u, (__bridge id<MTLBuffer>)phi_out.buf, phi_out.off,
        (__bridge id<MTLBuffer>)power_out.buf, power_out.off,
        (__bridge id<MTLBuffer>)keff_out.buf, keff_out.off,
        (__bridge id<MTLBuffer>)res_out.buf, res_out.off,
        (__bridge id<MTLBuffer>)summary.buf, summary.off, &dp, n_inner, use_mg,
        0u, 0, 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_nuclear_diff3d_f32(
    bm_gpu_nuclear *ctx, bm_nuclear_buf d_in, bm_nuclear_buf sigma_r_in,
    bm_nuclear_buf nu_sigma_f_in, bm_nuclear_buf sigma_s_in,
    bm_nuclear_buf chi_in, bm_nuclear_buf phi_init, bm_nuclear_buf phi_out,
    bm_nuclear_buf power_out, bm_nuclear_buf keff_out, bm_nuclear_buf res_out,
    const bm_nuclear_diff3d_params *params, bm_nuclear_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_nuclear_diff3d_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_nuclear_buf null_b = {NULL, 0u};
    st = diff3d_validate_bufs(ctx->dev, d_in, sigma_r_in, nu_sigma_f_in,
                              sigma_s_in, chi_in, phi_init, phi_out, power_out,
                              keff_out, res_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_nuclear_mode eff = ctx->mode;
    if ((eff == BM_NUCLEAR_CPU || eff == BM_NUCLEAR_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    size_t nc = (size_t)params->nx * params->ny * params->nz;
    if (eff == BM_NUCLEAR_AUTO) {
        eff = (any_priv || nc >= 4096u) ? BM_NUCLEAR_GPU : BM_NUCLEAR_CPU;
    }
    if (eff == BM_NUCLEAR_CPU) {
        const float *p_d = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)d_in.buf).contents + d_in.off);
        const float *p_sr = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)sigma_r_in.buf).contents + sigma_r_in.off);
        const float *p_nsf = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)nu_sigma_f_in.buf).contents + nu_sigma_f_in.off);
        const float *p_ss = sigma_s_in.buf != NULL ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)sigma_s_in.buf).contents + sigma_s_in.off) : NULL;
        const float *p_chi = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)chi_in.buf).contents + chi_in.off);
        const float *p_pi = phi_init.buf != NULL ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)phi_init.buf).contents + phi_init.off) : NULL;
        float *p_po = (float *)((uint8_t *)((__bridge id<MTLBuffer>)phi_out.buf).contents + phi_out.off);
        float *p_pw = power_out.buf != NULL ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)power_out.buf).contents + power_out.off) : NULL;
        float *p_k = (float *)((uint8_t *)((__bridge id<MTLBuffer>)keff_out.buf).contents + keff_out.off);
        float *p_r = res_out.buf != NULL ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)res_out.buf).contents + res_out.off) : NULL;
        return bm_cpu_nuclear_diff3d_f32(p_d, p_sr, p_nsf, p_ss, p_chi, p_pi,
                                         p_po, p_pw, p_k, p_r, params, info);
    }

    BmNuclearScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    NucDiffP dp;
    memset(&dp, 0, sizeof dp);
    dp.nx = params->nx;
    dp.ny = params->ny;
    dp.nz = params->nz;
    dp.G = params->n_groups;
    dp.mask = (sigma_s_in.buf != NULL ? 1u : 0u) |
              (phi_init.buf != NULL ? 2u : 0u) |
              (power_out.buf != NULL ? 4u : 0u) |
              (res_out.buf != NULL ? 8u : 0u);
    dp.is_adj = 0u;
    dp.fixed_iters = (params->flags & BM_NUCLEAR_DIFF_FLAG_FIXED_ITERS) != 0u ? 1u : 0u;
    dp.max_outer = params->max_outer;
    for (int f = 0; f < 6; f++) {
        dp.bc[f] = params->bc_type[f];
        dp.albedo[f] = params->albedo[f];
    }
    dp.dx = params->dx;
    dp.dy = params->dy;
    dp.dz = params->dz;
    dp.omega = params->omega == 0.0f ? 1.35f : params->omega;
    dp.wielandt = params->wielandt_shift;
    dp.tol = params->tol == 0.0f ? 1e-6f : params->tol;
    uint32_t n_inner = params->n_inner == 0u ? 4u : params->n_inner;
    int use_mg = (params->flags & BM_NUCLEAR_DIFF_FLAG_NO_MG) == 0u;

    st = diff_adj_encode_core(
        ctx, cb, sc, (__bridge id<MTLBuffer>)d_in.buf, d_in.off,
        (__bridge id<MTLBuffer>)sigma_r_in.buf, sigma_r_in.off,
        (__bridge id<MTLBuffer>)nu_sigma_f_in.buf, nu_sigma_f_in.off,
        (__bridge id<MTLBuffer>)sigma_s_in.buf, sigma_s_in.off,
        (__bridge id<MTLBuffer>)chi_in.buf, chi_in.off,
        (__bridge id<MTLBuffer>)phi_init.buf, phi_init.off, nil, 0u, nil, 0u,
        nil, 0u, (__bridge id<MTLBuffer>)phi_out.buf, phi_out.off,
        (__bridge id<MTLBuffer>)power_out.buf, power_out.off,
        (__bridge id<MTLBuffer>)keff_out.buf, keff_out.off,
        (__bridge id<MTLBuffer>)res_out.buf, res_out.off, nil, 0u, &dp, n_inner,
        use_mg, 0u, info != NULL ? 1 : 0, 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    double gpu_ns = 0.0;
    st = wait_sc_cb(cb, sc, info != NULL ? &gpu_ns : NULL);
    NucStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    [ctx->pool recycle:sc];
    if (st != BM_OK) return st;
    st = flags_to_status(st_out.status_flags);
    if (st != BM_OK) return st;

    if (info != NULL) {
        size_t gnc = (size_t)params->n_groups * nc;
        memset(info, 0, sizeof *info);
        info->gpu_items = (uint32_t)nc;
        info->iters_used = st_out.max_iters;
        info->total_value = (double)st_out.total_val;
        info->aux_value = (double)st_out.aux_val;
        info->output_rms =
            (double)st_out.ssq_sc * sqrt((double)st_out.ssq_ss / (double)gnc);
        info->output_peak = (double)st_out.peak_val;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2 Public GPU & HETERO API: deplete (CRAM-16 Bateman Depletion)
// ---------------------------------------------------------------------------

static bm_status deplete_validate_bufs(
    id<MTLDevice> dev, bm_nuclear_buf n0_in, bm_nuclear_buf a_in,
    bm_nuclear_buf a_xs_in, bm_nuclear_buf flux_in, bm_nuclear_buf n_out,
    bm_nuclear_buf total_atoms_out, bm_nuclear_buf summary,
    const bm_nuclear_deplete_params *params, int *any_priv_out)
{
    uint32_t B = params->batch, M = params->n_nuclides;
    int flux_mode = (params->mode == BM_NUCLEAR_DEPLETE_FLUX_LIB);
    size_t bm = (size_t)B * M;
    size_t m2 = (size_t)M * M;
    size_t a_len = flux_mode ? m2 : (size_t)B * m2;
    id<MTLBuffer> b_n0 = (__bridge id<MTLBuffer>)n0_in.buf;
    id<MTLBuffer> b_a = (__bridge id<MTLBuffer>)a_in.buf;
    id<MTLBuffer> b_xs = (__bridge id<MTLBuffer>)a_xs_in.buf;
    id<MTLBuffer> b_flx = (__bridge id<MTLBuffer>)flux_in.buf;
    id<MTLBuffer> b_no = (__bridge id<MTLBuffer>)n_out.buf;
    id<MTLBuffer> b_tot = (__bridge id<MTLBuffer>)total_atoms_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_n0, n0_in.off, bm * 4u) ||
        !check_range(dev, b_a, a_in.off, a_len * 4u) ||
        !check_range(dev, b_no, n_out.off, bm * 4u)) {
        return BM_ERR_ARG;
    }
    if (flux_mode) {
        if (!check_range(dev, b_xs, a_xs_in.off, m2 * 4u) ||
            !check_range(dev, b_flx, flux_in.off, (size_t)B * 4u)) {
            return BM_ERR_ARG;
        }
    }
    if (b_tot != nil &&
        !check_range(dev, b_tot, total_atoms_out.off, (size_t)B * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, NUC_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    const nuc_mtl_range outs[] = {
        {b_no, n_out.off, bm * 4u},
        {b_tot, total_atoms_out.off, b_tot != nil ? (size_t)B * 4u : 0u},
        {b_sm, summary.off, b_sm != nil ? NUC_SUM_BYTES : 0u},
    };
    const nuc_mtl_range ins[] = {
        {b_n0, n0_in.off, bm * 4u},
        {b_a, a_in.off, a_len * 4u},
        {b_xs, a_xs_in.off, flux_mode ? m2 * 4u : 0u},
        {b_flx, flux_in.off, flux_mode ? (size_t)B * 4u : 0u},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_n0) || is_private_buf(b_a) ||
                        (flux_mode && (is_private_buf(b_xs) ||
                                       is_private_buf(b_flx))) ||
                        is_private_buf(b_no) || is_private_buf(b_tot) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status deplete_encode_range(
    bm_gpu_nuclear *ctx, id<MTLCommandBuffer> cb, BmNuclearScratch *sc,
    bm_nuclear_buf n0_in, bm_nuclear_buf a_in, bm_nuclear_buf a_xs_in,
    bm_nuclear_buf flux_in, bm_nuclear_buf n_out,
    bm_nuclear_buf total_atoms_out, bm_nuclear_buf summary,
    const bm_nuclear_deplete_params *params, uint32_t b0, uint32_t b1,
    int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t M = params->n_nuclides;
    uint32_t span = b1 - b0;
    int flux_mode = (params->mode == BM_NUCLEAR_DEPLETE_FLUX_LIB);
    uint32_t n_tgs = M <= 32u ? div_up(span, 2u) : (span < 256u ? span : 256u);

    nuc_need need;
    memset(&need, 0, sizeof need);
    if (M > 32u) need.priv[SC_0] = (size_t)n_tgs * 4096u * 8u;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(NucStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const nuc_gpu_cache *c = lazy_cache_get(ctx);
    if (M <= 32u) {
        if (!pso_fits_sg32(c, K_DEP_CRAM16_SG32, 64u)) {
            return BM_ERR_UNSUPPORTED;
        }
    } else {
        if (!pso_fits(c, K_DEP_CRAM16_TG64, 64u)) return BM_ERR_UNSUPPORTED;
    }
    if (!pso_fits(c, K_SUMMARY_F32, 256u)) return BM_ERR_UNSUPPORTED;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(NucStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    NucDepP dp;
    memset(&dp, 0, sizeof dp);
    dp.b_start = b0;
    dp.b_end = b1;
    dp.M = M;
    dp.mode = (uint32_t)params->mode;
    dp.mask = ((params->flags & BM_NUCLEAR_DEPLETE_FLAG_CLAMP_NONNEG) != 0u
                   ? 1u
                   : 0u) |
              (total_atoms_out.buf != NULL ? 2u : 0u);
    dp.n_tgs = n_tgs;
    dp.dt = params->dt;

    if (flux_mode) {
        uint32_t m2 = M * M;
        [enc setComputePipelineState:c->pso[K_DEP_VAL_SHARED]];
        [enc setBuffer:(__bridge id<MTLBuffer>)a_in.buf
                offset:a_in.off
               atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)a_xs_in.buf
                offset:a_xs_in.off
               atIndex:1];
        [enc setBuffer:stat_buf offset:0 atIndex:2];
        [enc setBytes:&dp length:sizeof dp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(m2, 64u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    if (M <= 32u) {
        [enc setComputePipelineState:c->pso[K_DEP_CRAM16_SG32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)n0_in.buf
                offset:n0_in.off
               atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)a_in.buf
                offset:a_in.off
               atIndex:1];
        [enc setBuffer:(flux_mode ? (__bridge id<MTLBuffer>)a_xs_in.buf : dummy)
                offset:(flux_mode ? a_xs_in.off : 0u)
               atIndex:2];
        [enc setBuffer:(flux_mode ? (__bridge id<MTLBuffer>)flux_in.buf : dummy)
                offset:(flux_mode ? flux_in.off : 0u)
               atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)n_out.buf
                offset:n_out.off
               atIndex:4];
        [enc setBuffer:(total_atoms_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)total_atoms_out.buf
                            : dummy)
                offset:(total_atoms_out.buf != NULL ? total_atoms_out.off : 0u)
               atIndex:5];
        [enc setBuffer:stat_buf offset:0 atIndex:6];
        [enc setBytes:&dp length:sizeof dp atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso[K_DEP_CRAM16_TG64]];
        [enc setBuffer:(__bridge id<MTLBuffer>)n0_in.buf
                offset:n0_in.off
               atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)a_in.buf
                offset:a_in.off
               atIndex:1];
        [enc setBuffer:(flux_mode ? (__bridge id<MTLBuffer>)a_xs_in.buf : dummy)
                offset:(flux_mode ? a_xs_in.off : 0u)
               atIndex:2];
        [enc setBuffer:(flux_mode ? (__bridge id<MTLBuffer>)flux_in.buf : dummy)
                offset:(flux_mode ? flux_in.off : 0u)
               atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)n_out.buf
                offset:n_out.off
               atIndex:4];
        [enc setBuffer:(total_atoms_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)total_atoms_out.buf
                            : dummy)
                offset:(total_atoms_out.buf != NULL ? total_atoms_out.off : 0u)
               atIndex:5];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:6];
        [enc setBuffer:stat_buf offset:0 atIndex:7];
        [enc setBytes:&dp length:sizeof dp atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {span * M, 1u, span,
                           (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)n_out.buf
                offset:n_out.off + (size_t)b0 * M * 4u
               atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf != NULL
                            ? (__bridge id<MTLBuffer>)summary.buf
                            : dummy)
                offset:(summary.buf != NULL ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_nuclear_deplete_f32_encode(
    bm_gpu_nuclear *ctx, void *cb_ptr, bm_nuclear_buf n0_in,
    bm_nuclear_buf a_in, bm_nuclear_buf a_xs_in, bm_nuclear_buf flux_in,
    bm_nuclear_buf n_out, bm_nuclear_buf total_atoms_out,
    bm_nuclear_buf summary, const bm_nuclear_deplete_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_nuclear_deplete_params_check(params);
    if (st != BM_OK) return st;
    st = deplete_validate_bufs(ctx->dev, n0_in, a_in, a_xs_in, flux_in, n_out,
                               total_atoms_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmNuclearScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = deplete_encode_range(ctx, cb, sc, n0_in, a_in, a_xs_in, flux_in, n_out,
                              total_atoms_out, summary, params, 0u,
                              params->batch, 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_nuclear_deplete_f32(
    bm_gpu_nuclear *ctx, bm_nuclear_buf n0_in, bm_nuclear_buf a_in,
    bm_nuclear_buf a_xs_in, bm_nuclear_buf flux_in, bm_nuclear_buf n_out,
    bm_nuclear_buf total_atoms_out, const bm_nuclear_deplete_params *params,
    bm_nuclear_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_nuclear_deplete_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_nuclear_buf null_b = {NULL, 0u};
    st = deplete_validate_bufs(ctx->dev, n0_in, a_in, a_xs_in, flux_in, n_out,
                               total_atoms_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_nuclear_mode eff = ctx->mode;
    if ((eff == BM_NUCLEAR_CPU || eff == BM_NUCLEAR_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, M = params->n_nuclides;
    int flux_mode = (params->mode == BM_NUCLEAR_DEPLETE_FLUX_LIB);
    if (eff == BM_NUCLEAR_AUTO) {
        if (any_priv) eff = BM_NUCLEAR_GPU;
        else if ((uint64_t)B * M * M >= 524288ull) eff = BM_NUCLEAR_HETERO;
        else if (B >= 128u) eff = BM_NUCLEAR_GPU;
        else eff = BM_NUCLEAR_CPU;
    }

    const float *p_n0 = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)n0_in.buf).contents + n0_in.off);
    const float *p_a = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)a_in.buf).contents + a_in.off);
    const float *p_xs = (!any_priv && flux_mode) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)a_xs_in.buf).contents + a_xs_in.off) : NULL;
    const float *p_flx = (!any_priv && flux_mode) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)flux_in.buf).contents + flux_in.off) : NULL;
    float *p_no = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)n_out.buf).contents + n_out.off);
    float *p_tot = (!any_priv && total_atoms_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)total_atoms_out.buf).contents + total_atoms_out.off) : NULL;

    if (eff == BM_NUCLEAR_CPU) {
        return bm_cpu_nuclear_deplete_f32(p_n0, p_a, p_xs, p_flx, p_no, p_tot,
                                          params, info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.72;
    if (eff == BM_NUCLEAR_HETERO) {
        uint64_t step = cacheline_step_u64((uint64_t)M * 4ull);
        if (total_atoms_out.buf != NULL) {
            step = lcm_u64(step, cacheline_step_u64(4ull));
        }
        key = nuc_shape_key(NUCOP_DEP, B, M, (uint64_t)params->mode,
                            total_atoms_out.buf != NULL ? 1ull : 0ull);
        double frac = hetero_choose_frac(ctx, NUCOP_DEP, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(B, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_nuclear_deplete_f32(p_n0, p_a, p_xs, p_flx, p_no, p_tot,
                                            params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, NUCOP_DEP, key, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac,
                              0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmNuclearScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    st = deplete_encode_range(ctx, cb, sc, n0_in, a_in, a_xs_in, flux_in, n_out,
                              total_atoms_out, null_b, params, 0u, g_cnt,
                              (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    double cpu_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    double cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_nuclear_cpu_deplete_range(
            p_n0, p_a, p_xs, p_flx, p_no, p_tot, params, g_cnt, B, &cpu_tot,
            info != NULL ? &c_sc : NULL, info != NULL ? &c_ss : NULL,
            info != NULL ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > NUC_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL || (eff == BM_NUCLEAR_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9
                                       : (double)(wall1 - wall0);
    }
    NucStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    bm_status gpu_st = flags_to_status(st_out.status_flags);
    st = merge_err(gpu_st, cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_NUCLEAR_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, NUCOP_DEP, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && gpu_ns <= 0.0);
    }

    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        if (any_priv) {
            g_tot = (double)st_out.total_val;
            g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss;
            g_pk = (double)st_out.peak_val;
        } else {
            size_t gn = (size_t)g_cnt * M;
            for (size_t i = 0u; i < gn; i++) g_tot += (double)p_no[i];
            host_rms_peak_f32(p_no, gn, &g_sc, &g_ss, &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt;
        info->cpu_items = c_cnt;
        info->iters_used = 8u;
        info->total_value = g_tot + cpu_tot;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * (double)M));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3 Public GPU & HETERO API: kinetics (Stiff 6-Group Reactor Kinetics)
// ---------------------------------------------------------------------------

static bm_status kinetics_validate_bufs(
    id<MTLDevice> dev, bm_nuclear_buf y0_in, bm_nuclear_buf beta_in,
    bm_nuclear_buf lambda_in, bm_nuclear_buf rho_in, bm_nuclear_buf rho_tab_in,
    bm_nuclear_buf y_out, bm_nuclear_buf peak_n_out, bm_nuclear_buf energy_out,
    bm_nuclear_buf trace_n_out, bm_nuclear_buf summary,
    const bm_nuclear_kinetics_params *params, int *any_priv_out)
{
    uint32_t B = params->batch, nt = params->n_steps;
    id<MTLBuffer> b_y0 = (__bridge id<MTLBuffer>)y0_in.buf;
    id<MTLBuffer> b_be = (__bridge id<MTLBuffer>)beta_in.buf;
    id<MTLBuffer> b_la = (__bridge id<MTLBuffer>)lambda_in.buf;
    id<MTLBuffer> b_rh = (__bridge id<MTLBuffer>)rho_in.buf;
    id<MTLBuffer> b_rt = (__bridge id<MTLBuffer>)rho_tab_in.buf;
    id<MTLBuffer> b_yo = (__bridge id<MTLBuffer>)y_out.buf;
    id<MTLBuffer> b_pk = (__bridge id<MTLBuffer>)peak_n_out.buf;
    id<MTLBuffer> b_en = (__bridge id<MTLBuffer>)energy_out.buf;
    id<MTLBuffer> b_tr = (__bridge id<MTLBuffer>)trace_n_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_y0, y0_in.off, (size_t)B * 8u * 4u) ||
        !check_range(dev, b_be, beta_in.off, 6u * 4u) ||
        !check_range(dev, b_la, lambda_in.off, 6u * 4u) ||
        !check_range(dev, b_rh, rho_in.off, (size_t)B * 4u * 4u) ||
        !check_range(dev, b_yo, y_out.off, (size_t)B * 8u * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_rt != nil && !check_range(dev, b_rt, rho_tab_in.off,
                                    (size_t)B * ((size_t)nt + 1u) * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_pk != nil &&
        !check_range(dev, b_pk, peak_n_out.off, (size_t)B * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_en != nil &&
        !check_range(dev, b_en, energy_out.off, (size_t)B * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_tr != nil && !check_range(dev, b_tr, trace_n_out.off,
                                    (size_t)B * (size_t)nt * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, NUC_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    const nuc_mtl_range outs[] = {
        {b_yo, y_out.off, (size_t)B * 8u * 4u},
        {b_pk, peak_n_out.off, b_pk != nil ? (size_t)B * 4u : 0u},
        {b_en, energy_out.off, b_en != nil ? (size_t)B * 4u : 0u},
        {b_tr, trace_n_out.off,
         b_tr != nil ? (size_t)B * (size_t)nt * 4u : 0u},
        {b_sm, summary.off, b_sm != nil ? NUC_SUM_BYTES : 0u},
    };
    const nuc_mtl_range ins[] = {
        {b_y0, y0_in.off, (size_t)B * 8u * 4u},
        {b_be, beta_in.off, 6u * 4u},
        {b_la, lambda_in.off, 6u * 4u},
        {b_rh, rho_in.off, (size_t)B * 4u * 4u},
        {b_rt, rho_tab_in.off,
         b_rt != nil ? (size_t)B * ((size_t)nt + 1u) * 4u : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_y0) || is_private_buf(b_be) ||
                        is_private_buf(b_la) || is_private_buf(b_rh) ||
                        is_private_buf(b_rt) || is_private_buf(b_yo) ||
                        is_private_buf(b_pk) || is_private_buf(b_en) ||
                        is_private_buf(b_tr) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status kinetics_encode_range(
    bm_gpu_nuclear *ctx, id<MTLCommandBuffer> cb, BmNuclearScratch *sc,
    bm_nuclear_buf y0_in, bm_nuclear_buf beta_in, bm_nuclear_buf lambda_in,
    bm_nuclear_buf rho_in, bm_nuclear_buf rho_tab_in, bm_nuclear_buf y_out,
    bm_nuclear_buf peak_n_out, bm_nuclear_buf energy_out,
    bm_nuclear_buf trace_n_out, bm_nuclear_buf summary,
    const bm_nuclear_kinetics_params *params, uint32_t b0, uint32_t b1,
    int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0;
    int need_e_aux = ((want_diag || summary.buf != NULL) && energy_out.buf == NULL);

    nuc_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(NucStatHost);
    if (need_e_aux) need.sh[SH_AUX] = (size_t)params->batch * sizeof(float);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const nuc_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_KIN_SOLVE, 128u) || !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(NucStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_KIN_VAL_GLOBAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)beta_in.buf
            offset:beta_in.off
           atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)lambda_in.buf
            offset:lambda_in.off
           atIndex:1];
    [enc setBuffer:stat_buf offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    double gam = 2.0 - sqrt(2.0);
    NucKinP kp;
    memset(&kp, 0, sizeof kp);
    kp.b_start = b0;
    kp.b_end = b1;
    kp.n_steps = params->n_steps;
    kp.mask = ((params->flags & BM_NUCLEAR_KIN_FLAG_INIT_EQUIL) != 0u ? 1u : 0u) |
              (rho_tab_in.buf != NULL ? 2u : 0u) |
              (peak_n_out.buf != NULL ? 4u : 0u) |
              ((energy_out.buf != NULL || need_e_aux) ? 8u : 0u) |
              (trace_n_out.buf != NULL ? 16u : 0u);
    kp.dt = params->dt;
    kp.inv_lam = 1.0f / params->lambda_gen;
    kp.aD = params->alpha_doppler;
    kp.kap = params->kappa_power;
    kp.kap_m = params->kappa_power / params->heat_cap;
    kp.hc_m = params->h_cool / params->heat_cap;
    kp.t_ref = params->t_ref;
    kp.sq_t0 = sqrtf(params->t_ref);
    kp.gam = (float)gam;
    kp.hs0 = (float)(0.5 * gam * (double)params->dt);
    kp.w1 = (float)(1.0 / (gam * (2.0 - gam)));
    kp.w0 = (float)(((1.0 - gam) * (1.0 - gam)) / (gam * (2.0 - gam)));
    kp.h2 = (float)((2.0 / 3.0) * (double)params->dt);

    id<MTLBuffer> e_buf =
        energy_out.buf != NULL ? (__bridge id<MTLBuffer>)energy_out.buf
                               : (need_e_aux ? sc->_sh[SH_AUX] : dummy);
    size_t e_off = energy_out.buf != NULL ? energy_out.off : 0u;

    [enc setComputePipelineState:c->pso[K_KIN_SOLVE]];
    [enc setBuffer:(__bridge id<MTLBuffer>)y0_in.buf offset:y0_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)beta_in.buf
            offset:beta_in.off
           atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)lambda_in.buf
            offset:lambda_in.off
           atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)rho_in.buf
            offset:rho_in.off
           atIndex:3];
    [enc setBuffer:(rho_tab_in.buf != NULL
                        ? (__bridge id<MTLBuffer>)rho_tab_in.buf
                        : dummy)
            offset:(rho_tab_in.buf != NULL ? rho_tab_in.off : 0u)
           atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)y_out.buf offset:y_out.off atIndex:5];
    [enc setBuffer:(peak_n_out.buf != NULL
                        ? (__bridge id<MTLBuffer>)peak_n_out.buf
                        : dummy)
            offset:(peak_n_out.buf != NULL ? peak_n_out.off : 0u)
           atIndex:6];
    [enc setBuffer:e_buf offset:e_off atIndex:7];
    [enc setBuffer:(trace_n_out.buf != NULL
                        ? (__bridge id<MTLBuffer>)trace_n_out.buf
                        : dummy)
            offset:(trace_n_out.buf != NULL ? trace_n_out.off : 0u)
           atIndex:8];
    [enc setBuffer:stat_buf offset:0 atIndex:9];
    [enc setBytes:&kp length:sizeof kp atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(span, 128u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (summary.buf != NULL || want_diag) {
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        // 1. Sum neutron density n (stride 8) -> st->total_val
        uint32_t cfg_n[4] = {span, 8u, span, 18u}; // 2 | 16 (keep ssq untouched)
        [enc setBuffer:(__bridge id<MTLBuffer>)y_out.buf
                offset:y_out.off + (size_t)b0 * 8u * 4u
               atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:dummy offset:0 atIndex:2];
        [enc setBytes:cfg_n length:sizeof cfg_n atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        // 2. Sum pulse energy -> st->aux_val (handles both shared & private energy_out)
        if (energy_out.buf != NULL || need_e_aux) {
            uint32_t cfg_e[4] = {span, 1u, span, 20u}; // 4 | 16
            [enc setBuffer:e_buf offset:e_off + (size_t)b0 * 4u atIndex:0];
            [enc setBuffer:stat_buf offset:0 atIndex:1];
            [enc setBuffer:dummy offset:0 atIndex:2];
            [enc setBytes:cfg_e length:sizeof cfg_e atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        // 3. Full 8-component RMS/peak + optional summary write
        uint32_t cfg[4] = {span * 8u, 1u, span,
                           (summary.buf != NULL ? 1u : 0u)};
        [enc setBuffer:(__bridge id<MTLBuffer>)y_out.buf
                offset:y_out.off + (size_t)b0 * 8u * 4u
               atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf != NULL
                            ? (__bridge id<MTLBuffer>)summary.buf
                            : dummy)
                offset:(summary.buf != NULL ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_nuclear_kinetics_f32_encode(
    bm_gpu_nuclear *ctx, void *cb_ptr, bm_nuclear_buf y0_in,
    bm_nuclear_buf beta_in, bm_nuclear_buf lambda_in, bm_nuclear_buf rho_in,
    bm_nuclear_buf rho_tab_in, bm_nuclear_buf y_out, bm_nuclear_buf peak_n_out,
    bm_nuclear_buf energy_out, bm_nuclear_buf trace_n_out,
    bm_nuclear_buf summary, const bm_nuclear_kinetics_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_nuclear_kinetics_params_check(params);
    if (st != BM_OK) return st;
    st = kinetics_validate_bufs(ctx->dev, y0_in, beta_in, lambda_in, rho_in,
                                rho_tab_in, y_out, peak_n_out, energy_out,
                                trace_n_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmNuclearScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = kinetics_encode_range(ctx, cb, sc, y0_in, beta_in, lambda_in, rho_in,
                               rho_tab_in, y_out, peak_n_out, energy_out,
                               trace_n_out, summary, params, 0u, params->batch,
                               0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_nuclear_kinetics_f32(
    bm_gpu_nuclear *ctx, bm_nuclear_buf y0_in, bm_nuclear_buf beta_in,
    bm_nuclear_buf lambda_in, bm_nuclear_buf rho_in, bm_nuclear_buf rho_tab_in,
    bm_nuclear_buf y_out, bm_nuclear_buf peak_n_out, bm_nuclear_buf energy_out,
    bm_nuclear_buf trace_n_out, const bm_nuclear_kinetics_params *params,
    bm_nuclear_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_nuclear_kinetics_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_nuclear_buf null_b = {NULL, 0u};
    st = kinetics_validate_bufs(ctx->dev, y0_in, beta_in, lambda_in, rho_in,
                                rho_tab_in, y_out, peak_n_out, energy_out,
                                trace_n_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_nuclear_mode eff = ctx->mode;
    if ((eff == BM_NUCLEAR_CPU || eff == BM_NUCLEAR_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, nt = params->n_steps;
    if (eff == BM_NUCLEAR_AUTO) {
        if (any_priv) eff = BM_NUCLEAR_GPU;
        else if ((uint64_t)B * nt >= 262144ull) eff = BM_NUCLEAR_HETERO;
        else if (B >= 512u) eff = BM_NUCLEAR_GPU;
        else eff = BM_NUCLEAR_CPU;
    }

    const float *p_y0 = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)y0_in.buf).contents + y0_in.off);
    const float *p_be = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)beta_in.buf).contents + beta_in.off);
    const float *p_la = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)lambda_in.buf).contents + lambda_in.off);
    const float *p_rh = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)rho_in.buf).contents + rho_in.off);
    const float *p_rt = (!any_priv && rho_tab_in.buf != NULL) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)rho_tab_in.buf).contents + rho_tab_in.off) : NULL;
    float *p_yo = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)y_out.buf).contents + y_out.off);
    float *p_pk = (!any_priv && peak_n_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)peak_n_out.buf).contents + peak_n_out.off) : NULL;
    float *p_en = (!any_priv && energy_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)energy_out.buf).contents + energy_out.off) : NULL;
    float *p_tr = (!any_priv && trace_n_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)trace_n_out.buf).contents + trace_n_out.off) : NULL;

    if (eff == BM_NUCLEAR_CPU) {
        return bm_cpu_nuclear_kinetics_f32(p_y0, p_be, p_la, p_rh, p_rt, p_yo,
                                           p_pk, p_en, p_tr, params, info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.72;
    if (eff == BM_NUCLEAR_HETERO) {
        uint64_t step = cacheline_step_u64(8ull * 4ull); // y_out: 32 B -> 4
        if (peak_n_out.buf != NULL || energy_out.buf != NULL) {
            step = lcm_u64(step, cacheline_step_u64(4ull));
        }
        if (trace_n_out.buf != NULL) {
            step = lcm_u64(step, cacheline_step_u64((uint64_t)nt * 4ull));
        }
        key = nuc_shape_key(NUCOP_KIN, B, nt,
                            rho_tab_in.buf != NULL ? 1ull : 0ull,
                            trace_n_out.buf != NULL ? 1ull : 0ull);
        double frac = hetero_choose_frac(ctx, NUCOP_KIN, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(B, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_nuclear_kinetics_f32(p_y0, p_be, p_la, p_rh, p_rt, p_yo,
                                             p_pk, p_en, p_tr, params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, NUCOP_KIN, key, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac,
                              0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmNuclearScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    st = kinetics_encode_range(ctx, cb, sc, y0_in, beta_in, lambda_in, rho_in,
                               rho_tab_in, y_out, peak_n_out, energy_out,
                               trace_n_out, null_b, params, 0u, g_cnt,
                               info != NULL ? 1 : 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    double cpu_nsum = 0.0, cpu_esum = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    double cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_nuclear_cpu_kinetics_range(
            p_y0, p_be, p_la, p_rh, p_rt, p_yo, p_pk, p_en, p_tr, params, g_cnt,
            B, &cpu_nsum, &cpu_esum, info != NULL ? &c_sc : NULL,
            info != NULL ? &c_ss : NULL, info != NULL ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > NUC_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL || (eff == BM_NUCLEAR_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9
                                       : (double)(wall1 - wall0);
    }
    NucStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    double g_esum = 0.0;
    if (info != NULL && st_out.status_flags == 0u) {
        if (any_priv) {
            g_esum = (double)st_out.aux_val;
        } else {
            const float *ge = energy_out.buf != NULL
                                  ? p_en
                                  : (const float *)sc->_sh[SH_AUX].contents;
            if (ge != NULL) {
                for (uint32_t i = 0u; i < g_cnt; i++) g_esum += (double)ge[i];
            }
        }
    }
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    bm_status gpu_st = flags_to_status(st_out.status_flags);
    st = merge_err(gpu_st, cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_NUCLEAR_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, NUCOP_KIN, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && gpu_ns <= 0.0);
    }

    if (info != NULL) {
        double g_nsum = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        if (any_priv) {
            g_nsum = (double)st_out.total_val;
            g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss;
            g_pk = (double)st_out.peak_val;
        } else {
            for (uint32_t i = 0u; i < g_cnt; i++) g_nsum += (double)p_yo[(size_t)i * 8u];
            host_rms_peak_f32(p_yo, (size_t)g_cnt * 8u, &g_sc, &g_ss, &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt;
        info->cpu_items = c_cnt;
        info->iters_used = nt;
        info->total_value = g_nsum + cpu_nsum;
        info->aux_value = g_esum + cpu_esum;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * 8.0));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4 Public GPU API: nem3d (3D Two-Group Nodal Expansion Method)
// ---------------------------------------------------------------------------

static bm_status nem3d_validate_bufs(
    id<MTLDevice> dev, bm_nuclear_buf d_in, bm_nuclear_buf sigma_r_in,
    bm_nuclear_buf nu_sigma_f_in, bm_nuclear_buf sigma_s12_in,
    bm_nuclear_buf sigma_s21_in, bm_nuclear_buf adf_in, bm_nuclear_buf phi_out,
    bm_nuclear_buf jx_out, bm_nuclear_buf jy_out, bm_nuclear_buf jz_out,
    bm_nuclear_buf power_out, bm_nuclear_buf keff_fq_out,
    bm_nuclear_buf summary, const bm_nuclear_nem3d_params *params,
    int *any_priv_out)
{
    uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    size_t nn = (size_t)nx * ny * nz;
    size_t gnn = 2u * nn;
    size_t nfx = (size_t)(nx + 1u) * ny * nz;
    size_t nfy = (size_t)nx * (ny + 1u) * nz;
    size_t nfz = (size_t)nx * ny * (nz + 1u);

    id<MTLBuffer> b_d = (__bridge id<MTLBuffer>)d_in.buf;
    id<MTLBuffer> b_sr = (__bridge id<MTLBuffer>)sigma_r_in.buf;
    id<MTLBuffer> b_nsf = (__bridge id<MTLBuffer>)nu_sigma_f_in.buf;
    id<MTLBuffer> b_s12 = (__bridge id<MTLBuffer>)sigma_s12_in.buf;
    id<MTLBuffer> b_s21 = (__bridge id<MTLBuffer>)sigma_s21_in.buf;
    id<MTLBuffer> b_adf = (__bridge id<MTLBuffer>)adf_in.buf;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)phi_out.buf;
    id<MTLBuffer> b_jx = (__bridge id<MTLBuffer>)jx_out.buf;
    id<MTLBuffer> b_jy = (__bridge id<MTLBuffer>)jy_out.buf;
    id<MTLBuffer> b_jz = (__bridge id<MTLBuffer>)jz_out.buf;
    id<MTLBuffer> b_pw = (__bridge id<MTLBuffer>)power_out.buf;
    id<MTLBuffer> b_kf = (__bridge id<MTLBuffer>)keff_fq_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_d, d_in.off, gnn * 4u) ||
        !check_range(dev, b_sr, sigma_r_in.off, gnn * 4u) ||
        !check_range(dev, b_nsf, nu_sigma_f_in.off, gnn * 4u) ||
        !check_range(dev, b_s12, sigma_s12_in.off, nn * 4u) ||
        !check_range(dev, b_po, phi_out.off, gnn * 4u) ||
        !check_range(dev, b_kf, keff_fq_out.off, 4u * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_s21 != nil && !check_range(dev, b_s21, sigma_s21_in.off, nn * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_adf != nil && !check_range(dev, b_adf, adf_in.off, 12u * nn * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_jx != nil && !check_range(dev, b_jx, jx_out.off, 2u * nfx * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_jy != nil && !check_range(dev, b_jy, jy_out.off, 2u * nfy * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_jz != nil && !check_range(dev, b_jz, jz_out.off, 2u * nfz * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_pw != nil && !check_range(dev, b_pw, power_out.off, nn * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, NUC_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const nuc_mtl_range outs[] = {
        {b_po, phi_out.off, gnn * 4u},
        {b_jx, jx_out.off, b_jx != nil ? 2u * nfx * 4u : 0u},
        {b_jy, jy_out.off, b_jy != nil ? 2u * nfy * 4u : 0u},
        {b_jz, jz_out.off, b_jz != nil ? 2u * nfz * 4u : 0u},
        {b_pw, power_out.off, b_pw != nil ? nn * 4u : 0u},
        {b_kf, keff_fq_out.off, 16u},
        {b_sm, summary.off, b_sm != nil ? NUC_SUM_BYTES : 0u},
    };
    const nuc_mtl_range ins[] = {
        {b_d, d_in.off, gnn * 4u},
        {b_sr, sigma_r_in.off, gnn * 4u},
        {b_nsf, nu_sigma_f_in.off, gnn * 4u},
        {b_s12, sigma_s12_in.off, nn * 4u},
        {b_s21, sigma_s21_in.off, b_s21 != nil ? nn * 4u : 0u},
        {b_adf, adf_in.off, b_adf != nil ? 12u * nn * 4u : 0u},
    };
    if (check_mtl_overlaps(outs, 7u, ins, 6u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_d) || is_private_buf(b_sr) ||
                        is_private_buf(b_nsf) || is_private_buf(b_s12) ||
                        is_private_buf(b_s21) || is_private_buf(b_adf) ||
                        is_private_buf(b_po) || is_private_buf(b_jx) ||
                        is_private_buf(b_jy) || is_private_buf(b_jz) ||
                        is_private_buf(b_pw) || is_private_buf(b_kf) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status nem3d_encode_core(
    bm_gpu_nuclear *ctx, id<MTLCommandBuffer> cb, BmNuclearScratch *sc,
    bm_nuclear_buf d_in, bm_nuclear_buf sigma_r_in,
    bm_nuclear_buf nu_sigma_f_in, bm_nuclear_buf sigma_s12_in,
    bm_nuclear_buf sigma_s21_in, bm_nuclear_buf adf_in, bm_nuclear_buf phi_out,
    bm_nuclear_buf jx_out, bm_nuclear_buf jy_out, bm_nuclear_buf jz_out,
    bm_nuclear_buf power_out, bm_nuclear_buf keff_fq_out,
    bm_nuclear_buf summary, const bm_nuclear_nem3d_params *params,
    int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    size_t nn = (size_t)nx * ny * nz;
    size_t gnn = 2u * nn;
    size_t nfx = (size_t)(nx + 1u) * ny * nz;
    size_t nfy = (size_t)nx * (ny + 1u) * nz;
    size_t nfz = (size_t)nx * ny * (nz + 1u);

    nuc_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = 2u * nfx * 4u;  // dx_hat
    need.priv[SC_1] = 2u * nfy * 4u;  // dy_hat
    need.priv[SC_2] = 2u * nfz * 4u;  // dz_hat
    need.priv[SC_3] = 2u * nfx * 4u;  // jx
    need.priv[SC_4] = 2u * nfy * 4u;  // jy
    need.priv[SC_5] = 2u * nfz * 4u;  // jz
    need.priv[SC_6] = gnn * 4u;       // lperp
    need.priv[SC_7] = gnn * 4u;       // ps_m
    need.priv[SC_8] = gnn * 4u;       // ps_p
    need.priv[SC_9] = gnn * 4u;       // ps_m2
    need.priv[SC_10] = gnn * 4u;      // ps_p2
    need.priv[SC_11] = gnn * 4u;      // a3
    need.priv[SC_12] = gnn * 4u;      // a4
    need.priv[SC_13] = nn * 4u;       // sf_cur
    need.priv[SC_14] = nn * 4u;       // rhs_g
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(NucStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const nuc_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_NEM_VAL_INIT, 256u) ||
        !pso_fits(c, K_NEM_CMFD_RBSOR, 256u) ||
        !pso_fits(c, K_NEM_CMFD_UPDATE_K, 256u) ||
        !pso_fits(c, K_NEM_AXIS_A3A4, 256u) ||
        !pso_fits(c, K_NEM_AXIS_JACOBI, 256u) ||
        !pso_fits(c, K_NEM_CHECK_FINAL, 256u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> b_d = (__bridge id<MTLBuffer>)d_in.buf;
    id<MTLBuffer> b_sr = (__bridge id<MTLBuffer>)sigma_r_in.buf;
    id<MTLBuffer> b_nsf = (__bridge id<MTLBuffer>)nu_sigma_f_in.buf;
    id<MTLBuffer> b_s12 = (__bridge id<MTLBuffer>)sigma_s12_in.buf;
    id<MTLBuffer> b_s21 = sigma_s21_in.buf != NULL ? (__bridge id<MTLBuffer>)sigma_s21_in.buf : dummy;
    size_t o_s21 = sigma_s21_in.buf != NULL ? sigma_s21_in.off : 0u;
    id<MTLBuffer> b_adf = adf_in.buf != NULL ? (__bridge id<MTLBuffer>)adf_in.buf : dummy;
    size_t o_adf = adf_in.buf != NULL ? adf_in.off : 0u;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)phi_out.buf;
    id<MTLBuffer> b_pw = power_out.buf != NULL ? (__bridge id<MTLBuffer>)power_out.buf : dummy;
    size_t o_pw = power_out.buf != NULL ? power_out.off : 0u;
    id<MTLBuffer> b_kf = (__bridge id<MTLBuffer>)keff_fq_out.buf;

    // Zero stat and Dhat buffers
    uint32_t zcnt = (uint32_t)(sizeof(NucStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    uint32_t z_lens[3] = {(uint32_t)(2u * nfx), (uint32_t)(2u * nfy),
                          (uint32_t)(2u * nfz)};
    for (int ax = 0; ax < 3; ax++) {
        [enc setBuffer:sc->_priv[SC_0 + ax] offset:0 atIndex:0];
        [enc setBytes:&z_lens[ax] length:sizeof(uint32_t) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(z_lens[ax], 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    float chi1 = params->chi1, chi2 = params->chi2;
    if (chi1 == 0.0f && chi2 == 0.0f) chi1 = 1.0f;
    NucNemP np;
    memset(&np, 0, sizeof np);
    np.nx = nx;
    np.ny = ny;
    np.nz = nz;
    np.mask = (sigma_s21_in.buf != NULL ? 1u : 0u) |
              (adf_in.buf != NULL ? 2u : 0u) |
              (jx_out.buf != NULL ? 4u : 0u) |
              (jy_out.buf != NULL ? 8u : 0u) |
              (jz_out.buf != NULL ? 16u : 0u) |
              (power_out.buf != NULL ? 32u : 0u) |
              ((params->flags & BM_NUCLEAR_NEM_FLAG_FIXED_ITERS) != 0u ? 64u : 0u);
    for (int f = 0; f < 6; f++) {
        np.bc[f] = params->bc_type[f];
        np.albedo[f] = params->albedo[f];
    }
    np.hx = params->hx;
    np.hy = params->hy;
    np.hz = params->hz;
    np.omega = params->omega == 0.0f ? 1.30f : params->omega;
    np.chi1 = chi1;
    np.chi2 = chi2;
    np.tol = params->tol == 0.0f ? 1e-6f : params->tol;
    np.od_scale = 1.0f;

    [enc setComputePipelineState:c->pso[K_NEM_VAL_INIT]];
    [enc setBuffer:b_d offset:d_in.off atIndex:0];
    [enc setBuffer:b_sr offset:sigma_r_in.off atIndex:1];
    [enc setBuffer:b_nsf offset:nu_sigma_f_in.off atIndex:2];
    [enc setBuffer:b_s12 offset:sigma_s12_in.off atIndex:3];
    [enc setBuffer:b_s21 offset:o_s21 atIndex:4];
    [enc setBuffer:b_adf offset:o_adf atIndex:5];
    [enc setBuffer:b_po offset:phi_out.off atIndex:6];
    [enc setBuffer:stat_buf offset:0 atIndex:7];
    [enc setBytes:&np length:sizeof np atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    uint32_t n_outer = params->n_cmfd_outer == 0u ? 6u : params->n_cmfd_outer;
    uint32_t n_inner = params->n_cmfd_inner == 0u ? 4u : params->n_cmfd_inner;
    uint32_t init_outer = n_outer * 3u;
    if (init_outer < 16u) init_outer = 16u;

    MTLSize tg3 = MTLSizeMake(8u, 8u, 4u);
    MTLSize gr_rb = MTLSizeMake(div_up((nx + 1u) >> 1, 8u), div_up(ny, 8u),
                                div_up(nz, 4u));
    MTLSize gr_3d = MTLSizeMake(div_up(nx, 8u), div_up(ny, 8u), div_up(nz, 4u));
    MTLSize gr_3d2 =
        MTLSizeMake(div_up(nx, 8u), div_up(ny, 8u), div_up(nz * 2u, 4u));
    MTLSize gr_nn = MTLSizeMake(div_up((uint32_t)nn, 256u), 1u, 1u);

    // Helper block via macro-free inline loop for CMFD outer sweeps
    for (uint32_t phase = 0u; phase <= params->n_cycles; phase++) {
        np.od_scale = (phase == 0u) ? 1.0f : 2.5f;
        if (phase > 0u) {
            uint32_t cyc = phase - 1u;
            // NEM X, Y, Z axis updates
            for (uint32_t ax = 0u; ax < 3u; ax++) {
                np.axis = ax;
                [enc setComputePipelineState:c->pso[K_NEM_AXIS_INIT_PS]];
                [enc setBuffer:b_d offset:d_in.off atIndex:0];
                [enc setBuffer:b_adf offset:o_adf atIndex:1];
                [enc setBuffer:b_po offset:phi_out.off atIndex:2];
                [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:3];
                [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:4];
                [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:5];
                [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:6];
                [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:7];
                [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:8];
                [enc setBuffer:stat_buf offset:0 atIndex:9];
                [enc setBytes:&np length:sizeof np atIndex:10];
                [enc dispatchThreadgroups:gr_3d2 threadsPerThreadgroup:tg3];

                for (int out_m = 0; out_m < 3; out_m++) {
                    [enc setComputePipelineState:c->pso[K_NEM_AXIS_A3A4]];
                    [enc setBuffer:b_d offset:d_in.off atIndex:0];
                    [enc setBuffer:b_sr offset:sigma_r_in.off atIndex:1];
                    [enc setBuffer:b_nsf offset:nu_sigma_f_in.off atIndex:2];
                    [enc setBuffer:b_s12 offset:sigma_s12_in.off atIndex:3];
                    [enc setBuffer:b_s21 offset:o_s21 atIndex:4];
                    [enc setBuffer:b_po offset:phi_out.off atIndex:5];
                    [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:6];
                    [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:7];
                    [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:8];
                    [enc setBuffer:sc->_priv[SC_11] offset:0 atIndex:9];
                    [enc setBuffer:sc->_priv[SC_12] offset:0 atIndex:10];
                    [enc setBuffer:stat_buf offset:0 atIndex:11];
                    [enc setBytes:&np length:sizeof np atIndex:12];
                    [enc dispatchThreadgroups:gr_3d threadsPerThreadgroup:tg3];

                    [enc setComputePipelineState:c->pso[K_NEM_AXIS_JACOBI]];
                    [enc setBuffer:b_d offset:d_in.off atIndex:0];
                    [enc setBuffer:b_adf offset:o_adf atIndex:1];
                    [enc setBuffer:b_po offset:phi_out.off atIndex:2];
                    [enc setBuffer:sc->_priv[SC_11] offset:0 atIndex:3];
                    [enc setBuffer:sc->_priv[SC_12] offset:0 atIndex:4];
                    [enc setBuffer:stat_buf offset:0 atIndex:9];
                    [enc setBytes:&np length:sizeof np atIndex:10];
                    for (int sw = 0; sw < 10; sw++) {
                        int even = (sw & 1) == 0;
                        [enc setBuffer:sc->_priv[even ? SC_7 : SC_9]
                                offset:0
                               atIndex:5];
                        [enc setBuffer:sc->_priv[even ? SC_8 : SC_10]
                                offset:0
                               atIndex:6];
                        [enc setBuffer:sc->_priv[even ? SC_9 : SC_7]
                                offset:0
                               atIndex:7];
                        [enc setBuffer:sc->_priv[even ? SC_10 : SC_8]
                                offset:0
                               atIndex:8];
                        [enc dispatchThreadgroups:gr_3d2
                            threadsPerThreadgroup:tg3];
                    }
                }

                [enc setComputePipelineState:c->pso[K_NEM_AXIS_J_DHAT]];
                [enc setBuffer:b_d offset:d_in.off atIndex:0];
                [enc setBuffer:b_adf offset:o_adf atIndex:1];
                [enc setBuffer:b_po offset:phi_out.off atIndex:2];
                [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:3];
                [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:4];
                [enc setBuffer:sc->_priv[SC_11] offset:0 atIndex:5];
                [enc setBuffer:sc->_priv[SC_12] offset:0 atIndex:6];
                [enc setBuffer:sc->_priv[SC_3 + ax] offset:0 atIndex:7];
                [enc setBuffer:sc->_priv[SC_0 + ax] offset:0 atIndex:8];
                [enc setBuffer:stat_buf offset:0 atIndex:9];
                [enc setBytes:&np length:sizeof np atIndex:10];
                [enc dispatchThreadgroups:gr_3d2 threadsPerThreadgroup:tg3];
            }
            np.cyc_idx = cyc;
        }

        // CMFD eigenvalue iterations (phase==0: initial warm-up, phase>0: cycle)
        uint32_t iters = (phase == 0u) ? init_outer : n_outer;
        for (uint32_t it = 0u; it < iters; it++) {
            for (uint32_t g = 0u; g < 2u; g++) {
                np.g = g;
                [enc setComputePipelineState:c->pso[K_NEM_CMFD_SF_RHS]];
                [enc setBuffer:b_po offset:phi_out.off atIndex:0];
                [enc setBuffer:b_nsf offset:nu_sigma_f_in.off atIndex:1];
                [enc setBuffer:b_s12 offset:sigma_s12_in.off atIndex:2];
                [enc setBuffer:b_s21 offset:o_s21 atIndex:3];
                [enc setBuffer:sc->_priv[SC_13] offset:0 atIndex:4];
                [enc setBuffer:sc->_priv[SC_14] offset:0 atIndex:5];
                [enc setBuffer:stat_buf offset:0 atIndex:6];
                [enc setBytes:&np length:sizeof np atIndex:7];
                [enc dispatchThreadgroups:gr_nn
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                [enc setComputePipelineState:c->pso[K_NEM_CMFD_RBSOR]];
                [enc setBuffer:b_d offset:d_in.off atIndex:0];
                [enc setBuffer:b_sr offset:sigma_r_in.off atIndex:1];
                [enc setBuffer:b_adf offset:o_adf atIndex:2];
                [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:3];
                [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:4];
                [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:5];
                [enc setBuffer:sc->_priv[SC_14] offset:0 atIndex:6];
                [enc setBuffer:b_po offset:phi_out.off atIndex:7];
                [enc setBuffer:stat_buf offset:0 atIndex:8];
                for (uint32_t s = 0u; s < n_inner; s++) {
                    for (uint32_t c_idx = 0u; c_idx < 2u; c_idx++) {
                        np.color = (s & 1u) ? (1u - c_idx) : c_idx;
                        [enc setBytes:&np length:sizeof np atIndex:9];
                        [enc dispatchThreadgroups:gr_rb
                            threadsPerThreadgroup:tg3];
                    }
                }
            }
            [enc setComputePipelineState:c->pso[K_NEM_CMFD_UPDATE_K]];
            [enc setBuffer:b_po offset:phi_out.off atIndex:0];
            [enc setBuffer:b_nsf offset:nu_sigma_f_in.off atIndex:1];
            [enc setBuffer:sc->_priv[SC_13] offset:0 atIndex:2];
            [enc setBuffer:stat_buf offset:0 atIndex:3];
            [enc setBytes:&np length:sizeof np atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        // Refresh CMFD currents after CMFD update
        [enc setComputePipelineState:c->pso[K_NEM_COMPUTE_J]];
        [enc setBuffer:b_d offset:d_in.off atIndex:0];
        [enc setBuffer:b_adf offset:o_adf atIndex:1];
        [enc setBuffer:b_po offset:phi_out.off atIndex:2];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:6];
        [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:7];
        [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:8];
        [enc setBuffer:stat_buf offset:0 atIndex:9];
        [enc setBytes:&np length:sizeof np atIndex:10];
        [enc dispatchThreadgroups:gr_3d2 threadsPerThreadgroup:tg3];

        if (phase > 0u) {
            uint32_t is_fin = 0u;
            [enc setComputePipelineState:c->pso[K_NEM_CHECK_FINAL]];
            [enc setBuffer:b_sr offset:sigma_r_in.off atIndex:0];
            [enc setBuffer:b_nsf offset:nu_sigma_f_in.off atIndex:1];
            [enc setBuffer:b_s12 offset:sigma_s12_in.off atIndex:2];
            [enc setBuffer:b_s21 offset:o_s21 atIndex:3];
            [enc setBuffer:b_po offset:phi_out.off atIndex:4];
            [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:5];
            [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:6];
            [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:7];
            [enc setBuffer:b_pw offset:o_pw atIndex:8];
            [enc setBuffer:b_kf offset:keff_fq_out.off atIndex:9];
            [enc setBuffer:stat_buf offset:0 atIndex:10];
            [enc setBytes:&np length:sizeof np atIndex:11];
            [enc setBytes:&is_fin length:sizeof is_fin atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
    }

    // Final write of keff_fq_out, power_out, and optional face currents
    uint32_t is_fin = 1u;
    [enc setComputePipelineState:c->pso[K_NEM_CHECK_FINAL]];
    [enc setBuffer:b_sr offset:sigma_r_in.off atIndex:0];
    [enc setBuffer:b_nsf offset:nu_sigma_f_in.off atIndex:1];
    [enc setBuffer:b_s12 offset:sigma_s12_in.off atIndex:2];
    [enc setBuffer:b_s21 offset:o_s21 atIndex:3];
    [enc setBuffer:b_po offset:phi_out.off atIndex:4];
    [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:5];
    [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:6];
    [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:7];
    [enc setBuffer:b_pw offset:o_pw atIndex:8];
    [enc setBuffer:b_kf offset:keff_fq_out.off atIndex:9];
    [enc setBuffer:stat_buf offset:0 atIndex:10];
    [enc setBytes:&np length:sizeof np atIndex:11];
    [enc setBytes:&is_fin length:sizeof is_fin atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (jx_out.buf != NULL || jy_out.buf != NULL || jz_out.buf != NULL) {
        [enc setComputePipelineState:c->pso[K_COPY_F32]];
        if (jx_out.buf != NULL) {
            uint32_t cnt = (uint32_t)(2u * nfx);
            [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)jx_out.buf
                    offset:jx_out.off
                   atIndex:1];
            [enc setBuffer:stat_buf offset:0 atIndex:2];
            [enc setBytes:&cnt length:sizeof cnt atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt, 256u), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        if (jy_out.buf != NULL) {
            uint32_t cnt = (uint32_t)(2u * nfy);
            [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)jy_out.buf
                    offset:jy_out.off
                   atIndex:1];
            [enc setBuffer:stat_buf offset:0 atIndex:2];
            [enc setBytes:&cnt length:sizeof cnt atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt, 256u), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        if (jz_out.buf != NULL) {
            uint32_t cnt = (uint32_t)(2u * nfz);
            [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)jz_out.buf
                    offset:jz_out.off
                   atIndex:1];
            [enc setBuffer:stat_buf offset:0 atIndex:2];
            [enc setBytes:&cnt length:sizeof cnt atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt, 256u), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
    }

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)gnn, 1u, (uint32_t)nn,
                           (summary.buf != NULL ? 1u : 0u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:b_po offset:phi_out.off atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf != NULL
                            ? (__bridge id<MTLBuffer>)summary.buf
                            : dummy)
                offset:(summary.buf != NULL ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_nuclear_nem3d_f32_encode(
    bm_gpu_nuclear *ctx, void *cb_ptr, bm_nuclear_buf d_in,
    bm_nuclear_buf sigma_r_in, bm_nuclear_buf nu_sigma_f_in,
    bm_nuclear_buf sigma_s12_in, bm_nuclear_buf sigma_s21_in,
    bm_nuclear_buf adf_in, bm_nuclear_buf phi_out, bm_nuclear_buf jx_out,
    bm_nuclear_buf jy_out, bm_nuclear_buf jz_out, bm_nuclear_buf power_out,
    bm_nuclear_buf keff_fq_out, bm_nuclear_buf summary,
    const bm_nuclear_nem3d_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_nuclear_nem3d_params_check(params);
    if (st != BM_OK) return st;
    st = nem3d_validate_bufs(ctx->dev, d_in, sigma_r_in, nu_sigma_f_in,
                             sigma_s12_in, sigma_s21_in, adf_in, phi_out,
                             jx_out, jy_out, jz_out, power_out, keff_fq_out,
                             summary, params, NULL);
    if (st != BM_OK) return st;

    BmNuclearScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = nem3d_encode_core(ctx, cb, sc, d_in, sigma_r_in, nu_sigma_f_in,
                           sigma_s12_in, sigma_s21_in, adf_in, phi_out, jx_out,
                           jy_out, jz_out, power_out, keff_fq_out, summary,
                           params, 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_nuclear_nem3d_f32(
    bm_gpu_nuclear *ctx, bm_nuclear_buf d_in, bm_nuclear_buf sigma_r_in,
    bm_nuclear_buf nu_sigma_f_in, bm_nuclear_buf sigma_s12_in,
    bm_nuclear_buf sigma_s21_in, bm_nuclear_buf adf_in, bm_nuclear_buf phi_out,
    bm_nuclear_buf jx_out, bm_nuclear_buf jy_out, bm_nuclear_buf jz_out,
    bm_nuclear_buf power_out, bm_nuclear_buf keff_fq_out,
    const bm_nuclear_nem3d_params *params, bm_nuclear_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_nuclear_nem3d_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_nuclear_buf null_b = {NULL, 0u};
    st = nem3d_validate_bufs(ctx->dev, d_in, sigma_r_in, nu_sigma_f_in,
                             sigma_s12_in, sigma_s21_in, adf_in, phi_out,
                             jx_out, jy_out, jz_out, power_out, keff_fq_out,
                             null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_nuclear_mode eff = ctx->mode;
    if ((eff == BM_NUCLEAR_CPU || eff == BM_NUCLEAR_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    size_t nn = (size_t)params->nx * params->ny * params->nz;
    if (eff == BM_NUCLEAR_AUTO) {
        eff = (any_priv || nn >= 2048u) ? BM_NUCLEAR_GPU : BM_NUCLEAR_CPU;
    }
    if (eff == BM_NUCLEAR_CPU) {
        const float *p_d = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)d_in.buf).contents + d_in.off);
        const float *p_sr = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)sigma_r_in.buf).contents + sigma_r_in.off);
        const float *p_nsf = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)nu_sigma_f_in.buf).contents + nu_sigma_f_in.off);
        const float *p_s12 = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)sigma_s12_in.buf).contents + sigma_s12_in.off);
        const float *p_s21 = sigma_s21_in.buf != NULL ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)sigma_s21_in.buf).contents + sigma_s21_in.off) : NULL;
        const float *p_adf = adf_in.buf != NULL ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)adf_in.buf).contents + adf_in.off) : NULL;
        float *p_po = (float *)((uint8_t *)((__bridge id<MTLBuffer>)phi_out.buf).contents + phi_out.off);
        float *p_jx = jx_out.buf != NULL ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)jx_out.buf).contents + jx_out.off) : NULL;
        float *p_jy = jy_out.buf != NULL ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)jy_out.buf).contents + jy_out.off) : NULL;
        float *p_jz = jz_out.buf != NULL ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)jz_out.buf).contents + jz_out.off) : NULL;
        float *p_pw = power_out.buf != NULL ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)power_out.buf).contents + power_out.off) : NULL;
        float *p_kf = (float *)((uint8_t *)((__bridge id<MTLBuffer>)keff_fq_out.buf).contents + keff_fq_out.off);
        return bm_cpu_nuclear_nem3d_f32(p_d, p_sr, p_nsf, p_s12, p_s21, p_adf,
                                        p_po, p_jx, p_jy, p_jz, p_pw, p_kf,
                                        params, info);
    }

    BmNuclearScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    st = nem3d_encode_core(ctx, cb, sc, d_in, sigma_r_in, nu_sigma_f_in,
                           sigma_s12_in, sigma_s21_in, adf_in, phi_out, jx_out,
                           jy_out, jz_out, power_out, keff_fq_out, null_b,
                           params, info != NULL ? 1 : 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    double gpu_ns = 0.0;
    st = wait_sc_cb(cb, sc, info != NULL ? &gpu_ns : NULL);
    NucStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    [ctx->pool recycle:sc];
    if (st != BM_OK) return st;
    st = flags_to_status(st_out.status_flags);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = (uint32_t)nn;
        info->iters_used = st_out.max_iters;
        info->aux_count = st_out.aux_count;
        info->total_value = (double)st_out.total_val;
        info->aux_value = (double)st_out.aux_val;
        info->output_rms = (double)st_out.ssq_sc *
                           sqrt((double)st_out.ssq_ss / (2.0 * (double)nn));
        info->output_peak = (double)st_out.peak_val;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5 Public GPU & HETERO API: subchannel (Thermal-Hydraulic + 5-Ring Pin)
// ---------------------------------------------------------------------------

static bm_status subchannel_validate_bufs(
    id<MTLDevice> dev, bm_nuclear_buf q_lin_in, bm_nuclear_buf chan_in,
    bm_nuclear_buf h_out, bm_nuclear_buf p_out, bm_nuclear_buf void_out,
    bm_nuclear_buf t_fuel_out, bm_nuclear_buf dnbr_out,
    bm_nuclear_buf feedback_out, bm_nuclear_buf chan_summary_out,
    bm_nuclear_buf summary, const bm_nuclear_subchannel_params *params,
    int *any_priv_out)
{
    uint32_t B = params->batch, nz = params->nz;
    size_t bnz = (size_t)B * nz;
    id<MTLBuffer> b_q = (__bridge id<MTLBuffer>)q_lin_in.buf;
    id<MTLBuffer> b_c = (__bridge id<MTLBuffer>)chan_in.buf;
    id<MTLBuffer> b_h = (__bridge id<MTLBuffer>)h_out.buf;
    id<MTLBuffer> b_p = (__bridge id<MTLBuffer>)p_out.buf;
    id<MTLBuffer> b_v = (__bridge id<MTLBuffer>)void_out.buf;
    id<MTLBuffer> b_t = (__bridge id<MTLBuffer>)t_fuel_out.buf;
    id<MTLBuffer> b_dn = (__bridge id<MTLBuffer>)dnbr_out.buf;
    id<MTLBuffer> b_fb = (__bridge id<MTLBuffer>)feedback_out.buf;
    id<MTLBuffer> b_cs = (__bridge id<MTLBuffer>)chan_summary_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_q, q_lin_in.off, bnz * 4u) ||
        !check_range(dev, b_c, chan_in.off, (size_t)B * 4u * 4u) ||
        !check_range(dev, b_h, h_out.off, bnz * 4u) ||
        !check_range(dev, b_p, p_out.off, bnz * 4u) ||
        !check_range(dev, b_v, void_out.off, bnz * 4u) ||
        !check_range(dev, b_t, t_fuel_out.off, bnz * 5u * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_dn != nil && !check_range(dev, b_dn, dnbr_out.off, bnz * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_fb != nil && !check_range(dev, b_fb, feedback_out.off, bnz * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_cs != nil &&
        !check_range(dev, b_cs, chan_summary_out.off, (size_t)B * 4u * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, NUC_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    const nuc_mtl_range outs[] = {
        {b_h, h_out.off, bnz * 4u},
        {b_p, p_out.off, bnz * 4u},
        {b_v, void_out.off, bnz * 4u},
        {b_t, t_fuel_out.off, bnz * 5u * 4u},
        {b_dn, dnbr_out.off, b_dn != nil ? bnz * 4u : 0u},
        {b_fb, feedback_out.off, b_fb != nil ? bnz * 4u : 0u},
        {b_cs, chan_summary_out.off, b_cs != nil ? (size_t)B * 16u : 0u},
        {b_sm, summary.off, b_sm != nil ? NUC_SUM_BYTES : 0u},
    };
    const nuc_mtl_range ins[] = {
        {b_q, q_lin_in.off, bnz * 4u},
        {b_c, chan_in.off, (size_t)B * 16u},
    };
    if (check_mtl_overlaps(outs, 8u, ins, 2u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_q) || is_private_buf(b_c) ||
                        is_private_buf(b_h) || is_private_buf(b_p) ||
                        is_private_buf(b_v) || is_private_buf(b_t) ||
                        is_private_buf(b_dn) || is_private_buf(b_fb) ||
                        is_private_buf(b_cs) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static void fill_sub_gpu_params(const bm_nuclear_subchannel_params *p,
                                uint32_t b0, uint32_t b1, uint32_t mask,
                                NucSubP *sp)
{
    memset(sp, 0, sizeof *sp);
    sp->b_start = b0;
    sp->b_end = b1;
    sp->nz = p->nz;
    sp->mask = mask;
    sp->dz = p->dz;
    sp->a_flow = p->a_flow;
    sp->d_hyd = p->d_hyd;
    sp->r_fuel = p->r_fuel;
    sp->t_gap = p->t_gap;
    sp->t_clad = p->t_clad;
    sp->h_f = p->h_f > 0.0f ? p->h_f : 1.630e6f;
    sp->h_fg = p->h_fg > 0.0f ? p->h_fg : 9.660e5f;
    sp->inv_h_fg = 1.0f / sp->h_fg;
    sp->t_sat = p->t_sat > 0.0f ? p->t_sat : 617.95f;
    float cp_l = p->cp_l > 0.0f ? p->cp_l : 8850.0f;
    sp->inv_cp = 1.0f / cp_l;
    sp->rho_f = p->rho_f > 0.0f ? p->rho_f : 594.4f;
    sp->rho_g = p->rho_g > 0.0f ? p->rho_g : 101.9f;
    sp->inv_rhof = 1.0f / sp->rho_f;
    sp->inv_rhog = 1.0f / sp->rho_g;
    sp->rho_rat_m1 = sp->rho_f / sp->rho_g - 1.0f;
    sp->mu_f = p->mu_f > 0.0f ? p->mu_f : 6.80e-5f;
    float mu_g = p->mu_g > 0.0f ? p->mu_g : 2.31e-5f;
    sp->mu_rat_m1 = sp->mu_f / mu_g - 1.0f;
    sp->beta_l = p->beta_l;
    sp->c0_drift = p->c0_drift > 0.0f ? p->c0_drift : 1.13f;
    sp->v_gj = p->v_gj;
    sp->rough_term = powf(p->f_rough / 3.7f, 1.11f);
    sp->grav = p->gravity;
    float kf0 = p->k_fuel0 > 0.0f ? p->k_fuel0 : 3.0f;
    sp->kf_t = p->k_fuel_t;
    float h_gap = p->h_gap > 0.0f ? p->h_gap : 5000.0f;
    float k_clad = p->k_clad > 0.0f ? p->k_clad : 17.0f;
    sp->tf_ref = p->t_fuel_ref > 0.0f ? p->t_fuel_ref : 900.0f;
    sp->sq_tf_ref = sqrtf(sp->tf_ref);
    sp->rho_ref = p->rho_mod_ref > 0.0f ? p->rho_mod_ref : 700.0f;
    sp->aD = p->alpha_doppler;
    sp->aM = p->alpha_mod;
    float r_ci = sp->r_fuel + sp->t_gap;
    float r_co = r_ci + sp->t_clad;
    sp->inv_2pi_rco = (float)(1.0 / (NUC_TWO_PI * (double)r_co));
    sp->clad_res = (float)(log((double)r_co / (double)r_ci) /
                           (NUC_TWO_PI * (double)k_clad));
    sp->gap_res = (float)(1.0 / (NUC_TWO_PI * (double)sp->r_fuel * (double)h_gap));
    sp->inv_4pi_kf0 = (float)(1.0 / (NUC_FOUR_PI * (double)kf0));
    float k_l = p->k_l > 0.0f ? p->k_l : 0.459f;
    float pr_l = p->pr_l > 0.0f ? p->pr_l : 1.31f;
    sp->kl_dh = k_l / sp->d_hyd;
    sp->pr04 = powf(pr_l, 0.4f);
    float d_in = sp->d_hyd / 0.0254f;
    sp->f4_w3 = 0.2664f + 0.8357f * expf(-3.151f * (d_in > 10.0f ? 10.0f : d_in));
    sp->dz_over_dh = sp->dz / sp->d_hyd;
}

static bm_status subchannel_encode_range(
    bm_gpu_nuclear *ctx, id<MTLCommandBuffer> cb, BmNuclearScratch *sc,
    bm_nuclear_buf q_lin_in, bm_nuclear_buf chan_in, bm_nuclear_buf h_out,
    bm_nuclear_buf p_out, bm_nuclear_buf void_out, bm_nuclear_buf t_fuel_out,
    bm_nuclear_buf dnbr_out, bm_nuclear_buf feedback_out,
    bm_nuclear_buf chan_summary_out, bm_nuclear_buf summary,
    const bm_nuclear_subchannel_params *params, uint32_t b0, uint32_t b1,
    int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0;
    int need_cs_aux = ((want_diag || summary.buf != NULL) && chan_summary_out.buf == NULL);

    nuc_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(NucStatHost);
    if (need_cs_aux) {
        need.sh[SH_AUX] = (size_t)params->batch * 4u * sizeof(float);
    }
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const nuc_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits_sg32(c, K_SUB_SOLVE, 128u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(NucStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    uint32_t mask = (dnbr_out.buf != NULL ? 1u : 0u) |
                    (feedback_out.buf != NULL ? 2u : 0u) |
                    ((chan_summary_out.buf != NULL || need_cs_aux) ? 4u : 0u);
    NucSubP sp;
    fill_sub_gpu_params(params, b0, b1, mask, &sp);

    id<MTLBuffer> cs_buf =
        chan_summary_out.buf != NULL
            ? (__bridge id<MTLBuffer>)chan_summary_out.buf
            : (need_cs_aux ? sc->_sh[SH_AUX] : dummy);
    size_t cs_off = chan_summary_out.buf != NULL ? chan_summary_out.off : 0u;

    [enc setComputePipelineState:c->pso[K_SUB_SOLVE]];
    [enc setBuffer:(__bridge id<MTLBuffer>)q_lin_in.buf
            offset:q_lin_in.off
           atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)chan_in.buf
            offset:chan_in.off
           atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)h_out.buf offset:h_out.off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)p_out.buf offset:p_out.off atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)void_out.buf
            offset:void_out.off
           atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)t_fuel_out.buf
            offset:t_fuel_out.off
           atIndex:5];
    [enc setBuffer:(dnbr_out.buf != NULL ? (__bridge id<MTLBuffer>)dnbr_out.buf
                                         : dummy)
            offset:(dnbr_out.buf != NULL ? dnbr_out.off : 0u)
           atIndex:6];
    [enc setBuffer:(feedback_out.buf != NULL
                        ? (__bridge id<MTLBuffer>)feedback_out.buf
                        : dummy)
            offset:(feedback_out.buf != NULL ? feedback_out.off : 0u)
           atIndex:7];
    [enc setBuffer:cs_buf offset:cs_off atIndex:8];
    [enc setBuffer:stat_buf offset:0 atIndex:9];
    [enc setBytes:&sp length:sizeof sp atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(span, 128u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (summary.buf != NULL || want_diag) {
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        // 1. Sum h_exit (cs_buf[b*4 + 0]) -> st->total_val
        if (chan_summary_out.buf != NULL || need_cs_aux) {
            uint32_t cfg_h[4] = {span, 4u, span, 18u}; // 2 | 16
            [enc setBuffer:cs_buf offset:cs_off + (size_t)b0 * 16u atIndex:0];
            [enc setBuffer:stat_buf offset:0 atIndex:1];
            [enc setBuffer:dummy offset:0 atIndex:2];
            [enc setBytes:cfg_h length:sizeof cfg_h atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            // 2. Min DNBR (cs_buf[b*4 + 2]) -> st->aux_val
            uint32_t cfg_d[4] = {span, 4u, span, 24u}; // 8 | 16
            [enc setBuffer:cs_buf offset:cs_off + (size_t)b0 * 16u + 8u atIndex:0];
            [enc setBuffer:stat_buf offset:0 atIndex:1];
            [enc setBuffer:dummy offset:0 atIndex:2];
            [enc setBytes:cfg_d length:sizeof cfg_d atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        // 3. Centerline T RMS/peak + optional summary write
        uint32_t cfg[4] = {span * params->nz, 5u, span,
                           (summary.buf != NULL ? 1u : 0u)};
        [enc setBuffer:(__bridge id<MTLBuffer>)t_fuel_out.buf
                offset:t_fuel_out.off + (size_t)b0 * params->nz * 5u * 4u
               atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf != NULL
                            ? (__bridge id<MTLBuffer>)summary.buf
                            : dummy)
                offset:(summary.buf != NULL ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_nuclear_subchannel_f32_encode(
    bm_gpu_nuclear *ctx, void *cb_ptr, bm_nuclear_buf q_lin_in,
    bm_nuclear_buf chan_in, bm_nuclear_buf h_out, bm_nuclear_buf p_out,
    bm_nuclear_buf void_out, bm_nuclear_buf t_fuel_out, bm_nuclear_buf dnbr_out,
    bm_nuclear_buf feedback_out, bm_nuclear_buf chan_summary_out,
    bm_nuclear_buf summary, const bm_nuclear_subchannel_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_nuclear_subchannel_params_check(params);
    if (st != BM_OK) return st;
    st = subchannel_validate_bufs(ctx->dev, q_lin_in, chan_in, h_out, p_out,
                                  void_out, t_fuel_out, dnbr_out, feedback_out,
                                  chan_summary_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmNuclearScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = subchannel_encode_range(ctx, cb, sc, q_lin_in, chan_in, h_out, p_out,
                                 void_out, t_fuel_out, dnbr_out, feedback_out,
                                 chan_summary_out, summary, params, 0u,
                                 params->batch, 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_nuclear_subchannel_f32(
    bm_gpu_nuclear *ctx, bm_nuclear_buf q_lin_in, bm_nuclear_buf chan_in,
    bm_nuclear_buf h_out, bm_nuclear_buf p_out, bm_nuclear_buf void_out,
    bm_nuclear_buf t_fuel_out, bm_nuclear_buf dnbr_out,
    bm_nuclear_buf feedback_out, bm_nuclear_buf chan_summary_out,
    const bm_nuclear_subchannel_params *params, bm_nuclear_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_nuclear_subchannel_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_nuclear_buf null_b = {NULL, 0u};
    st = subchannel_validate_bufs(ctx->dev, q_lin_in, chan_in, h_out, p_out,
                                  void_out, t_fuel_out, dnbr_out, feedback_out,
                                  chan_summary_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_nuclear_mode eff = ctx->mode;
    if ((eff == BM_NUCLEAR_CPU || eff == BM_NUCLEAR_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, nz = params->nz;
    if (eff == BM_NUCLEAR_AUTO) {
        if (any_priv) eff = BM_NUCLEAR_GPU;
        else if ((uint64_t)B * nz >= 262144ull) eff = BM_NUCLEAR_HETERO;
        else if (B >= 1024u) eff = BM_NUCLEAR_GPU;
        else eff = BM_NUCLEAR_CPU;
    }

    const float *p_q = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)q_lin_in.buf).contents + q_lin_in.off);
    const float *p_c = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)chan_in.buf).contents + chan_in.off);
    float *p_h = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)h_out.buf).contents + h_out.off);
    float *p_p = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)p_out.buf).contents + p_out.off);
    float *p_v = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)void_out.buf).contents + void_out.off);
    float *p_t = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)t_fuel_out.buf).contents + t_fuel_out.off);
    float *p_dn = (!any_priv && dnbr_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)dnbr_out.buf).contents + dnbr_out.off) : NULL;
    float *p_fb = (!any_priv && feedback_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)feedback_out.buf).contents + feedback_out.off) : NULL;
    float *p_cs = (!any_priv && chan_summary_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)chan_summary_out.buf).contents + chan_summary_out.off) : NULL;

    if (eff == BM_NUCLEAR_CPU) {
        return bm_cpu_nuclear_subchannel_f32(p_q, p_c, p_h, p_p, p_v, p_t, p_dn,
                                             p_fb, p_cs, params, info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.72;
    if (eff == BM_NUCLEAR_HETERO) {
        uint64_t step = cacheline_step_u64((uint64_t)nz * 4ull);
        step = lcm_u64(step, cacheline_step_u64((uint64_t)nz * 5ull * 4ull));
        if (chan_summary_out.buf != NULL) {
            step = lcm_u64(step, cacheline_step_u64(16ull));
        }
        key = nuc_shape_key(NUCOP_SUB, B, nz,
                            dnbr_out.buf != NULL ? 1ull : 0ull,
                            feedback_out.buf != NULL ? 1ull : 0ull);
        double frac = hetero_choose_frac(ctx, NUCOP_SUB, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(B, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_nuclear_subchannel_f32(p_q, p_c, p_h, p_p, p_v, p_t,
                                               p_dn, p_fb, p_cs, params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, NUCOP_SUB, key, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac,
                              0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmNuclearScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    st = subchannel_encode_range(ctx, cb, sc, q_lin_in, chan_in, h_out, p_out,
                                 void_out, t_fuel_out, dnbr_out, feedback_out,
                                 chan_summary_out, null_b, params, 0u, g_cnt,
                                 info != NULL ? 1 : 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    double cpu_he = 0.0, cpu_md = 1e30, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    double cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_nuclear_cpu_subchannel_range(
            p_q, p_c, p_h, p_p, p_v, p_t, p_dn, p_fb, p_cs, params, g_cnt, B,
            &cpu_he, &cpu_md, info != NULL ? &c_sc : NULL,
            info != NULL ? &c_ss : NULL, info != NULL ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > NUC_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL || (eff == BM_NUCLEAR_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9
                                       : (double)(wall1 - wall0);
    }
    NucStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    double g_he = 0.0, g_md = 1e30;
    if (info != NULL && st_out.status_flags == 0u) {
        if (any_priv) {
            g_he = (double)st_out.total_val;
            g_md = (double)st_out.aux_val;
        } else {
            const float *cs_ptr =
                chan_summary_out.buf != NULL
                    ? p_cs
                    : (const float *)sc->_sh[SH_AUX].contents;
            if (cs_ptr != NULL) {
                for (uint32_t i = 0u; i < g_cnt; i++) {
                    g_he += (double)cs_ptr[(size_t)i * 4u + 0u];
                    double d = (double)cs_ptr[(size_t)i * 4u + 2u];
                    if (d < g_md) g_md = d;
                }
            }
        }
    }
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    bm_status gpu_st = flags_to_status(st_out.status_flags);
    st = merge_err(gpu_st, cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_NUCLEAR_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, NUCOP_SUB, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && gpu_ns <= 0.0);
    }

    if (info != NULL) {
        double g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        if (any_priv) {
            g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss;
            g_pk = (double)st_out.peak_val;
        } else {
            host_rms_peak_stride5_f32(p_t, (size_t)g_cnt * nz, &g_sc, &g_ss,
                                      &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        double md = g_md < cpu_md ? g_md : cpu_md;
        if (md > 1e6) md = 1e6;
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt;
        info->cpu_items = c_cnt;
        info->iters_used = nz;
        info->total_value = g_he + cpu_he;
        info->aux_value = md;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * (double)nz));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6 Public GPU & HETERO API: adjoint (Adjoint Importance + Perturbations)
// ---------------------------------------------------------------------------

static bm_status adjoint_validate_bufs(
    id<MTLDevice> dev, bm_nuclear_buf d_in, bm_nuclear_buf sigma_r_in,
    bm_nuclear_buf nu_sigma_f_in, bm_nuclear_buf sigma_s_in,
    bm_nuclear_buf chi_in, bm_nuclear_buf chi_d_in, bm_nuclear_buf inv_v_in,
    bm_nuclear_buf phi_fwd_in, bm_nuclear_buf d_sr_in, bm_nuclear_buf d_nsf_in,
    bm_nuclear_buf d_diff_in, bm_nuclear_buf d_scat_in,
    bm_nuclear_buf phi_adj_out, bm_nuclear_buf drho_out,
    bm_nuclear_buf kinetics_out, bm_nuclear_buf summary,
    const bm_nuclear_adjoint_params *params, int *any_priv_out)
{
    uint32_t G = params->n_groups, P = params->n_perturbs;
    size_t nc = (size_t)params->nx * params->ny * params->nz;
    size_t gnc = (size_t)G * nc;
    size_t g2nc = (size_t)G * gnc;

    id<MTLBuffer> b_d = (__bridge id<MTLBuffer>)d_in.buf;
    id<MTLBuffer> b_sr = (__bridge id<MTLBuffer>)sigma_r_in.buf;
    id<MTLBuffer> b_nsf = (__bridge id<MTLBuffer>)nu_sigma_f_in.buf;
    id<MTLBuffer> b_ss = (__bridge id<MTLBuffer>)sigma_s_in.buf;
    id<MTLBuffer> b_chi = (__bridge id<MTLBuffer>)chi_in.buf;
    id<MTLBuffer> b_cd = (__bridge id<MTLBuffer>)chi_d_in.buf;
    id<MTLBuffer> b_iv = (__bridge id<MTLBuffer>)inv_v_in.buf;
    id<MTLBuffer> b_pf = (__bridge id<MTLBuffer>)phi_fwd_in.buf;
    id<MTLBuffer> b_dsr = (__bridge id<MTLBuffer>)d_sr_in.buf;
    id<MTLBuffer> b_dnsf = (__bridge id<MTLBuffer>)d_nsf_in.buf;
    id<MTLBuffer> b_dd = (__bridge id<MTLBuffer>)d_diff_in.buf;
    id<MTLBuffer> b_dsc = (__bridge id<MTLBuffer>)d_scat_in.buf;
    id<MTLBuffer> b_pa = (__bridge id<MTLBuffer>)phi_adj_out.buf;
    id<MTLBuffer> b_dr = (__bridge id<MTLBuffer>)drho_out.buf;
    id<MTLBuffer> b_ko = (__bridge id<MTLBuffer>)kinetics_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_d, d_in.off, gnc * 4u) ||
        !check_range(dev, b_sr, sigma_r_in.off, gnc * 4u) ||
        !check_range(dev, b_nsf, nu_sigma_f_in.off, gnc * 4u) ||
        !check_range(dev, b_chi, chi_in.off, (size_t)G * 4u) ||
        !check_range(dev, b_pa, phi_adj_out.off, gnc * 4u) ||
        !check_range(dev, b_ko, kinetics_out.off, 4u * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_ss != nil && !check_range(dev, b_ss, sigma_s_in.off, g2nc * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_cd != nil && !check_range(dev, b_cd, chi_d_in.off, (size_t)G * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_iv != nil && !check_range(dev, b_iv, inv_v_in.off, (size_t)G * 4u)) {
        return BM_ERR_ARG;
    }
    if (P > 0u) {
        if (!check_range(dev, b_pf, phi_fwd_in.off, gnc * 4u) ||
            !check_range(dev, b_dr, drho_out.off, (size_t)P * 4u)) {
            return BM_ERR_ARG;
        }
        if (b_dsr != nil &&
            !check_range(dev, b_dsr, d_sr_in.off, (size_t)P * gnc * 4u)) {
            return BM_ERR_ARG;
        }
        if (b_dnsf != nil &&
            !check_range(dev, b_dnsf, d_nsf_in.off, (size_t)P * gnc * 4u)) {
            return BM_ERR_ARG;
        }
        if (b_dd != nil &&
            !check_range(dev, b_dd, d_diff_in.off, (size_t)P * gnc * 4u)) {
            return BM_ERR_ARG;
        }
        if (b_dsc != nil &&
            !check_range(dev, b_dsc, d_scat_in.off, (size_t)P * g2nc * 4u)) {
            return BM_ERR_ARG;
        }
    } else if (b_pf != nil && !check_range(dev, b_pf, phi_fwd_in.off, gnc * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, NUC_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const nuc_mtl_range outs[] = {
        {b_pa, phi_adj_out.off, gnc * 4u},
        {b_dr, drho_out.off, P > 0u ? (size_t)P * 4u : 0u},
        {b_ko, kinetics_out.off, 16u},
        {b_sm, summary.off, b_sm != nil ? NUC_SUM_BYTES : 0u},
    };
    const nuc_mtl_range ins[] = {
        {b_d, d_in.off, gnc * 4u},
        {b_sr, sigma_r_in.off, gnc * 4u},
        {b_nsf, nu_sigma_f_in.off, gnc * 4u},
        {b_ss, sigma_s_in.off, b_ss != nil ? g2nc * 4u : 0u},
        {b_chi, chi_in.off, (size_t)G * 4u},
        {b_cd, chi_d_in.off, b_cd != nil ? (size_t)G * 4u : 0u},
        {b_iv, inv_v_in.off, b_iv != nil ? (size_t)G * 4u : 0u},
        {b_pf, phi_fwd_in.off, b_pf != nil ? gnc * 4u : 0u},
        {b_dsr, d_sr_in.off,
         (P > 0u && b_dsr != nil) ? (size_t)P * gnc * 4u : 0u},
        {b_dnsf, d_nsf_in.off,
         (P > 0u && b_dnsf != nil) ? (size_t)P * gnc * 4u : 0u},
        {b_dd, d_diff_in.off,
         (P > 0u && b_dd != nil) ? (size_t)P * gnc * 4u : 0u},
        {b_dsc, d_scat_in.off,
         (P > 0u && b_dsc != nil) ? (size_t)P * g2nc * 4u : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 12u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_d) || is_private_buf(b_sr) ||
                        is_private_buf(b_nsf) || is_private_buf(b_ss) ||
                        is_private_buf(b_chi) || is_private_buf(b_cd) ||
                        is_private_buf(b_iv) || is_private_buf(b_pf) ||
                        (P > 0u && (is_private_buf(b_dsr) ||
                                    is_private_buf(b_dnsf) ||
                                    is_private_buf(b_dd) ||
                                    is_private_buf(b_dsc) ||
                                    is_private_buf(b_dr))) ||
                        is_private_buf(b_pa) || is_private_buf(b_ko) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status encode_adj_perts(
    bm_gpu_nuclear *ctx, id<MTLCommandBuffer> cb, BmNuclearScratch *sc,
    bm_nuclear_buf d_in, bm_nuclear_buf chi_in, bm_nuclear_buf phi_adj_out,
    bm_nuclear_buf phi_fwd_in, bm_nuclear_buf d_sr_in, bm_nuclear_buf d_nsf_in,
    bm_nuclear_buf d_diff_in, bm_nuclear_buf d_scat_in, bm_nuclear_buf drho_out,
    const bm_nuclear_adjoint_params *params, uint32_t p0, uint32_t p1)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (p0 >= p1) return BM_OK;
    uint32_t span = p1 - p0;
    size_t nc = (size_t)params->nx * params->ny * params->nz;
    uint32_t n_blks = div_up((uint32_t)nc, 4096u);
    if (n_blks < 1u) n_blks = 1u;
    if (n_blks > 64u) n_blks = 64u;

    nuc_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_9] = (size_t)span * n_blks * 4u * sizeof(float);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(NucStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const nuc_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ADJ_PERT_P1, 256u) ||
        !pso_fits(c, K_ADJ_PERT_P2, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    NucPertP pp;
    memset(&pp, 0, sizeof pp);
    pp.nx = params->nx;
    pp.ny = params->ny;
    pp.nz = params->nz;
    pp.G = params->n_groups;
    pp.p_start = p0;
    pp.p_end = p1;
    pp.n_blks = n_blks;
    pp.mask = (d_sr_in.buf != NULL ? 1u : 0u) |
              (d_nsf_in.buf != NULL ? 2u : 0u) |
              (d_diff_in.buf != NULL ? 4u : 0u) |
              (d_scat_in.buf != NULL ? 8u : 0u);
    for (int f = 0; f < 6; f++) {
        pp.bc[f] = params->bc_type[f];
        pp.albedo[f] = params->albedo[f];
    }
    pp.dx = params->dx;
    pp.dy = params->dy;
    pp.dz = params->dz;

    [enc setComputePipelineState:c->pso[K_ADJ_PERT_P1]];
    [enc setBuffer:(__bridge id<MTLBuffer>)d_in.buf offset:d_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)chi_in.buf
            offset:chi_in.off
           atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)phi_adj_out.buf
            offset:phi_adj_out.off
           atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)phi_fwd_in.buf
            offset:phi_fwd_in.off
           atIndex:3];
    [enc setBuffer:(d_sr_in.buf != NULL ? (__bridge id<MTLBuffer>)d_sr_in.buf
                                        : dummy)
            offset:(d_sr_in.buf != NULL ? d_sr_in.off : 0u)
           atIndex:4];
    [enc setBuffer:(d_nsf_in.buf != NULL ? (__bridge id<MTLBuffer>)d_nsf_in.buf
                                         : dummy)
            offset:(d_nsf_in.buf != NULL ? d_nsf_in.off : 0u)
           atIndex:5];
    [enc setBuffer:(d_diff_in.buf != NULL ? (__bridge id<MTLBuffer>)d_diff_in.buf
                                          : dummy)
            offset:(d_diff_in.buf != NULL ? d_diff_in.off : 0u)
           atIndex:6];
    [enc setBuffer:(d_scat_in.buf != NULL ? (__bridge id<MTLBuffer>)d_scat_in.buf
                                          : dummy)
            offset:(d_scat_in.buf != NULL ? d_scat_in.off : 0u)
           atIndex:7];
    [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:8];
    [enc setBuffer:stat_buf offset:0 atIndex:9];
    [enc setBytes:&pp length:sizeof pp atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(n_blks, span, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_ADJ_PERT_P2]];
    [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)drho_out.buf
            offset:drho_out.off
           atIndex:1];
    [enc setBuffer:stat_buf offset:0 atIndex:2];
    [enc setBytes:&pp length:sizeof pp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_nuclear_adjoint_f32_encode(
    bm_gpu_nuclear *ctx, void *cb_ptr, bm_nuclear_buf d_in,
    bm_nuclear_buf sigma_r_in, bm_nuclear_buf nu_sigma_f_in,
    bm_nuclear_buf sigma_s_in, bm_nuclear_buf chi_in, bm_nuclear_buf chi_d_in,
    bm_nuclear_buf inv_v_in, bm_nuclear_buf phi_fwd_in, bm_nuclear_buf d_sr_in,
    bm_nuclear_buf d_nsf_in, bm_nuclear_buf d_diff_in, bm_nuclear_buf d_scat_in,
    bm_nuclear_buf phi_adj_out, bm_nuclear_buf drho_out,
    bm_nuclear_buf kinetics_out, bm_nuclear_buf summary,
    const bm_nuclear_adjoint_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_nuclear_adjoint_params_check(params);
    if (st != BM_OK) return st;
    st = adjoint_validate_bufs(ctx->dev, d_in, sigma_r_in, nu_sigma_f_in,
                               sigma_s_in, chi_in, chi_d_in, inv_v_in,
                               phi_fwd_in, d_sr_in, d_nsf_in, d_diff_in,
                               d_scat_in, phi_adj_out, drho_out, kinetics_out,
                               summary, params, NULL);
    if (st != BM_OK) return st;

    BmNuclearScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;

    // Pre-allocate perturbation scratch BEFORE opening any encoder on cb!
    if (params->n_perturbs > 0u) {
        size_t nc = (size_t)params->nx * params->ny * params->nz;
        uint32_t n_blks = div_up((uint32_t)nc, 4096u);
        if (n_blks < 1u) n_blks = 1u;
        if (n_blks > 64u) n_blks = 64u;
        nuc_need pneed;
        memset(&pneed, 0, sizeof pneed);
        pneed.priv[SC_9] = (size_t)params->n_perturbs * n_blks * 4u * 4u;
        if (!sc_prepare(sc, ctx->dev, &pneed)) {
            [ctx->pool recycle:sc];
            return BM_ERR_MEMORY;
        }
    }

    NucDiffP dp;
    memset(&dp, 0, sizeof dp);
    dp.nx = params->nx;
    dp.ny = params->ny;
    dp.nz = params->nz;
    dp.G = params->n_groups;
    dp.mask = (sigma_s_in.buf != NULL ? 1u : 0u) |
              (chi_d_in.buf != NULL ? 16u : 0u) |
              (inv_v_in.buf != NULL ? 32u : 0u) |
              (phi_fwd_in.buf != NULL ? 64u : 0u);
    dp.is_adj = 1u;
    dp.fixed_iters = (params->flags & BM_NUCLEAR_DIFF_FLAG_FIXED_ITERS) != 0u ? 1u : 0u;
    dp.max_outer = params->max_outer;
    for (int f = 0; f < 6; f++) {
        dp.bc[f] = params->bc_type[f];
        dp.albedo[f] = params->albedo[f];
    }
    dp.dx = params->dx;
    dp.dy = params->dy;
    dp.dz = params->dz;
    dp.omega = params->omega == 0.0f ? 1.35f : params->omega;
    dp.tol = params->tol == 0.0f ? 1e-6f : params->tol;
    dp.keff_fwd = params->keff_fwd;
    dp.beta_phys = params->beta_phys;
    uint32_t n_inner = params->n_inner == 0u ? 4u : params->n_inner;
    int use_mg = (params->flags & BM_NUCLEAR_DIFF_FLAG_NO_MG) == 0u;

    // Encode adjoint solve (summary written AFTER perturbations below if P > 0)
    st = diff_adj_encode_core(
        ctx, cb, sc, (__bridge id<MTLBuffer>)d_in.buf, d_in.off,
        (__bridge id<MTLBuffer>)sigma_r_in.buf, sigma_r_in.off,
        (__bridge id<MTLBuffer>)nu_sigma_f_in.buf, nu_sigma_f_in.off,
        (__bridge id<MTLBuffer>)sigma_s_in.buf, sigma_s_in.off,
        (__bridge id<MTLBuffer>)chi_in.buf, chi_in.off, nil, 0u,
        (__bridge id<MTLBuffer>)chi_d_in.buf, chi_d_in.off,
        (__bridge id<MTLBuffer>)inv_v_in.buf, inv_v_in.off,
        (__bridge id<MTLBuffer>)phi_fwd_in.buf, phi_fwd_in.off,
        (__bridge id<MTLBuffer>)phi_adj_out.buf, phi_adj_out.off, nil, 0u,
        (__bridge id<MTLBuffer>)kinetics_out.buf, kinetics_out.off, nil, 0u,
        (params->n_perturbs == 0u ? (__bridge id<MTLBuffer>)summary.buf : nil),
        (params->n_perturbs == 0u ? summary.off : 0u), &dp, n_inner, use_mg,
        params->n_perturbs, 0, 1);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    if (params->n_perturbs > 0u) {
        st = encode_adj_perts(ctx, cb, sc, d_in, chi_in, phi_adj_out,
                              phi_fwd_in, d_sr_in, d_nsf_in, d_diff_in,
                              d_scat_in, drho_out, params, 0u,
                              params->n_perturbs);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        if (summary.buf != NULL) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                [ctx->pool recycle:sc];
                return BM_ERR_METAL;
            }
            size_t gnc =
                (size_t)params->n_groups * params->nx * params->ny * params->nz;
            uint32_t cfg[4] = {(uint32_t)gnc, 1u, params->n_perturbs, 1u};
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_SUMMARY_F32]];
            [enc setBuffer:(__bridge id<MTLBuffer>)phi_adj_out.buf
                    offset:phi_adj_out.off
                   atIndex:0];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)summary.buf
                    offset:summary.off
                   atIndex:2];
            [enc setBytes:cfg length:sizeof cfg atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            [enc endEncoding];
        }
    }

    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_nuclear_adjoint_f32(
    bm_gpu_nuclear *ctx, bm_nuclear_buf d_in, bm_nuclear_buf sigma_r_in,
    bm_nuclear_buf nu_sigma_f_in, bm_nuclear_buf sigma_s_in,
    bm_nuclear_buf chi_in, bm_nuclear_buf chi_d_in, bm_nuclear_buf inv_v_in,
    bm_nuclear_buf phi_fwd_in, bm_nuclear_buf d_sr_in, bm_nuclear_buf d_nsf_in,
    bm_nuclear_buf d_diff_in, bm_nuclear_buf d_scat_in,
    bm_nuclear_buf phi_adj_out, bm_nuclear_buf drho_out,
    bm_nuclear_buf kinetics_out, const bm_nuclear_adjoint_params *params,
    bm_nuclear_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_nuclear_adjoint_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_nuclear_buf null_b = {NULL, 0u};
    st = adjoint_validate_bufs(ctx->dev, d_in, sigma_r_in, nu_sigma_f_in,
                               sigma_s_in, chi_in, chi_d_in, inv_v_in,
                               phi_fwd_in, d_sr_in, d_nsf_in, d_diff_in,
                               d_scat_in, phi_adj_out, drho_out, kinetics_out,
                               null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_nuclear_mode eff = ctx->mode;
    if ((eff == BM_NUCLEAR_CPU || eff == BM_NUCLEAR_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    size_t nc = (size_t)params->nx * params->ny * params->nz;
    uint32_t P = params->n_perturbs;
    if (eff == BM_NUCLEAR_AUTO) {
        eff = (any_priv || nc >= 4096u) ? BM_NUCLEAR_GPU : BM_NUCLEAR_CPU;
    }
    if (eff == BM_NUCLEAR_CPU) {
        const float *p_d = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)d_in.buf).contents + d_in.off);
        const float *p_sr = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)sigma_r_in.buf).contents + sigma_r_in.off);
        const float *p_nsf = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)nu_sigma_f_in.buf).contents + nu_sigma_f_in.off);
        const float *p_ss = sigma_s_in.buf != NULL ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)sigma_s_in.buf).contents + sigma_s_in.off) : NULL;
        const float *p_chi = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)chi_in.buf).contents + chi_in.off);
        const float *p_cd = chi_d_in.buf != NULL ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)chi_d_in.buf).contents + chi_d_in.off) : NULL;
        const float *p_iv = inv_v_in.buf != NULL ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)inv_v_in.buf).contents + inv_v_in.off) : NULL;
        const float *p_pf = phi_fwd_in.buf != NULL ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)phi_fwd_in.buf).contents + phi_fwd_in.off) : NULL;
        const float *p_dsr = (P > 0u && d_sr_in.buf != NULL) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)d_sr_in.buf).contents + d_sr_in.off) : NULL;
        const float *p_dnsf = (P > 0u && d_nsf_in.buf != NULL) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)d_nsf_in.buf).contents + d_nsf_in.off) : NULL;
        const float *p_dd = (P > 0u && d_diff_in.buf != NULL) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)d_diff_in.buf).contents + d_diff_in.off) : NULL;
        const float *p_dsc = (P > 0u && d_scat_in.buf != NULL) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)d_scat_in.buf).contents + d_scat_in.off) : NULL;
        float *p_pa = (float *)((uint8_t *)((__bridge id<MTLBuffer>)phi_adj_out.buf).contents + phi_adj_out.off);
        float *p_dr = P > 0u ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)drho_out.buf).contents + drho_out.off) : NULL;
        float *p_ko = (float *)((uint8_t *)((__bridge id<MTLBuffer>)kinetics_out.buf).contents + kinetics_out.off);
        return bm_cpu_nuclear_adjoint_f32(
            p_d, p_sr, p_nsf, p_ss, p_chi, p_cd, p_iv, p_pf, p_dsr, p_dnsf,
            p_dd, p_dsc, p_pa, p_dr, p_ko, params, info);
    }

    // Decide whether HETERO splits P perturbations on 128B-disjoint boundaries
    // (drho_out is 4 B/pert -> step = 32 perturbations).
    uint32_t g_pert = P;
    int do_hetero_pert = 0;
    if (eff == BM_NUCLEAR_HETERO && !any_priv && P >= 64u) {
        float ov = ctx_read_split(ctx);
        double frac = ov > 0.0f ? (double)ov : 0.70;
        uint32_t cut = hetero_align_cut(P, frac, 32ull, ov > 0.0f ? 1 : 0);
        if (cut > 0u && cut < P) {
            g_pert = cut;
            do_hetero_pert = 1;
        }
    }

    BmNuclearScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    NucDiffP dp;
    memset(&dp, 0, sizeof dp);
    dp.nx = params->nx;
    dp.ny = params->ny;
    dp.nz = params->nz;
    dp.G = params->n_groups;
    dp.mask = (sigma_s_in.buf != NULL ? 1u : 0u) |
              (chi_d_in.buf != NULL ? 16u : 0u) |
              (inv_v_in.buf != NULL ? 32u : 0u) |
              (phi_fwd_in.buf != NULL ? 64u : 0u);
    dp.is_adj = 1u;
    dp.fixed_iters = (params->flags & BM_NUCLEAR_DIFF_FLAG_FIXED_ITERS) != 0u ? 1u : 0u;
    dp.max_outer = params->max_outer;
    for (int f = 0; f < 6; f++) {
        dp.bc[f] = params->bc_type[f];
        dp.albedo[f] = params->albedo[f];
    }
    dp.dx = params->dx;
    dp.dy = params->dy;
    dp.dz = params->dz;
    dp.omega = params->omega == 0.0f ? 1.35f : params->omega;
    dp.tol = params->tol == 0.0f ? 1e-6f : params->tol;
    dp.keff_fwd = params->keff_fwd;
    dp.beta_phys = params->beta_phys;
    uint32_t n_inner = params->n_inner == 0u ? 4u : params->n_inner;
    int use_mg = (params->flags & BM_NUCLEAR_DIFF_FLAG_NO_MG) == 0u;

    if (!do_hetero_pert) {
        // Single-CB solve + all P perturbations on GPU
        st = diff_adj_encode_core(
            ctx, cb, sc, (__bridge id<MTLBuffer>)d_in.buf, d_in.off,
            (__bridge id<MTLBuffer>)sigma_r_in.buf, sigma_r_in.off,
            (__bridge id<MTLBuffer>)nu_sigma_f_in.buf, nu_sigma_f_in.off,
            (__bridge id<MTLBuffer>)sigma_s_in.buf, sigma_s_in.off,
            (__bridge id<MTLBuffer>)chi_in.buf, chi_in.off, nil, 0u,
            (__bridge id<MTLBuffer>)chi_d_in.buf, chi_d_in.off,
            (__bridge id<MTLBuffer>)inv_v_in.buf, inv_v_in.off,
            (__bridge id<MTLBuffer>)phi_fwd_in.buf, phi_fwd_in.off,
            (__bridge id<MTLBuffer>)phi_adj_out.buf, phi_adj_out.off, nil, 0u,
            (__bridge id<MTLBuffer>)kinetics_out.buf, kinetics_out.off, nil, 0u,
            nil, 0u, &dp, n_inner, use_mg, P, info != NULL ? 1 : 0, 1);
        if (st == BM_OK && P > 0u) {
            st = encode_adj_perts(ctx, cb, sc, d_in, chi_in, phi_adj_out,
                                  phi_fwd_in, d_sr_in, d_nsf_in, d_diff_in,
                                  d_scat_in, drho_out, params, 0u, P);
        }
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        double gpu_ns = 0.0;
        st = wait_sc_cb(cb, sc, info != NULL ? &gpu_ns : NULL);
        NucStatHost st_out;
        memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
        [ctx->pool recycle:sc];
        if (st != BM_OK) return st;
        st = flags_to_status(st_out.status_flags);
        if (st != BM_OK) return st;

        if (info != NULL) {
            size_t gnc = (size_t)params->n_groups * nc;
            memset(info, 0, sizeof *info);
            info->gpu_items = P > 0u ? P : (uint32_t)nc;
            info->iters_used = st_out.max_iters;
            info->aux_count = P;
            info->total_value = (double)st_out.total_val;
            info->aux_value = (double)st_out.aux_val;
            info->output_rms =
                (double)st_out.ssq_sc * sqrt((double)st_out.ssq_ss / (double)gnc);
            info->output_peak = (double)st_out.peak_val;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }

    // HETERO perturbation split: first solve adjoint on GPU, then split [0, g_pert) GPU + [g_pert, P) CPU
    st = diff_adj_encode_core(
        ctx, cb, sc, (__bridge id<MTLBuffer>)d_in.buf, d_in.off,
        (__bridge id<MTLBuffer>)sigma_r_in.buf, sigma_r_in.off,
        (__bridge id<MTLBuffer>)nu_sigma_f_in.buf, nu_sigma_f_in.off,
        (__bridge id<MTLBuffer>)sigma_s_in.buf, sigma_s_in.off,
        (__bridge id<MTLBuffer>)chi_in.buf, chi_in.off, nil, 0u,
        (__bridge id<MTLBuffer>)chi_d_in.buf, chi_d_in.off,
        (__bridge id<MTLBuffer>)inv_v_in.buf, inv_v_in.off,
        (__bridge id<MTLBuffer>)phi_fwd_in.buf, phi_fwd_in.off,
        (__bridge id<MTLBuffer>)phi_adj_out.buf, phi_adj_out.off, nil, 0u,
        (__bridge id<MTLBuffer>)kinetics_out.buf, kinetics_out.off, nil, 0u, nil,
        0u, &dp, n_inner, use_mg, P, info != NULL ? 1 : 0, 1);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    double gpu_ns1 = 0.0;
    st = wait_sc_cb(cb, sc, info != NULL ? &gpu_ns1 : NULL);
    NucStatHost st1;
    memcpy(&st1, sc->_sh[SH_STAT].contents, sizeof st1);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    st = flags_to_status(st1.status_flags);
    if (st != BM_OK) {
        if (st != BM_ERR_NONFINITE) {
            size_t gnc_p = (size_t)params->n_groups * nc;
            size_t g2nc_p = (size_t)params->n_groups * gnc_p;
            const bm_nuclear_buf pbufs[4] = {d_sr_in, d_nsf_in, d_diff_in,
                                             d_scat_in};
            const size_t plens[4] = {(size_t)P * gnc_p, (size_t)P * gnc_p,
                                     (size_t)P * gnc_p, (size_t)P * g2nc_p};
            for (int k = 0; k < 4 && st != BM_ERR_NONFINITE; k++) {
                if (pbufs[k].buf == NULL) continue;
                const float *pf = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)pbufs[k].buf).contents + pbufs[k].off);
                for (size_t i = 0u; i < plens[k]; i++) {
                    if (!isfinite(pf[i])) {
                        st = BM_ERR_NONFINITE;
                        break;
                    }
                }
            }
        }
        [ctx->pool recycle:sc];
        return st;
    }

    id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
    if (cb2 == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    st = encode_adj_perts(ctx, cb2, sc, d_in, chi_in, phi_adj_out, phi_fwd_in,
                          d_sr_in, d_nsf_in, d_diff_in, d_scat_in, drho_out,
                          params, 0u, g_pert);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig2 = ++sc.doneSig;
    [cb2 encodeSignalEvent:sc.doneEvent value:sig2];
    [cb2 commit];

    const float *p_d = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)d_in.buf).contents + d_in.off);
    const float *p_chi = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)chi_in.buf).contents + chi_in.off);
    const float *p_pa = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)phi_adj_out.buf).contents + phi_adj_out.off);
    const float *p_pf = (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)phi_fwd_in.buf).contents + phi_fwd_in.off);
    const float *p_dsr = d_sr_in.buf != NULL ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)d_sr_in.buf).contents + d_sr_in.off) : NULL;
    const float *p_dnsf = d_nsf_in.buf != NULL ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)d_nsf_in.buf).contents + d_nsf_in.off) : NULL;
    const float *p_dd = d_diff_in.buf != NULL ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)d_diff_in.buf).contents + d_diff_in.off) : NULL;
    const float *p_dsc = d_scat_in.buf != NULL ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)d_scat_in.buf).contents + d_scat_in.off) : NULL;
    float *p_dr = (float *)((uint8_t *)((__bridge id<MTLBuffer>)drho_out.buf).contents + drho_out.off);
    double k0 = st1.inv_k0 > 0.0f ? (1.0 / (double)st1.inv_k0) : (double)st1.keff;
    double denom = st1.inv_denom > 0.0f ? (1.0 / (double)st1.inv_denom) : 0.0;
    bm_status cpu_st = bm_nuclear_cpu_pert_range(
        p_d, p_chi, p_pa, p_pf, p_dsr, p_dnsf, p_dd, p_dsc, p_dr, params, k0,
        denom, g_pert, P);

    while (sc.doneEvent.signaledValue < sig2) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > NUC_GPU_SPIN_TIMEOUT_NS) {
            [cb2 waitUntilCompleted];
            break;
        }
    }
    double gpu_ns2 = 0.0;
    if (info != NULL) {
        double g0 = cb2.GPUStartTime, g1 = cb2.GPUEndTime;
        gpu_ns2 = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9 : 0.0;
    }
    NucStatHost st2;
    memcpy(&st2, sc->_sh[SH_STAT].contents, sizeof st2);
    int cb2_err = (cb2.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb2_err) return BM_ERR_GPU;
    st = merge_err(flags_to_status(st2.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (info != NULL) {
        size_t gnc = (size_t)params->n_groups * nc;
        memset(info, 0, sizeof *info);
        info->gpu_items = g_pert;
        info->cpu_items = P - g_pert;
        info->iters_used = st1.max_iters;
        info->aux_count = P;
        info->total_value = (double)st1.total_val;
        info->aux_value = (double)st1.aux_val;
        info->output_rms =
            (double)st1.ssq_sc * sqrt((double)st1.ssq_ss / (double)gnc);
        info->output_peak = (double)st1.peak_val;
        info->gpu_ns = gpu_ns1 + gpu_ns2;
    }
    return BM_OK;
}
