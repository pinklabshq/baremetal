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

#include <baremetal/thermo.h>
#include <baremetal/timing.h>

#define TH_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range helpers from src/cpu_thermo.c
TH_HIDDEN uint32_t bm_thermo_pcores(void);
TH_HIDDEN bm_status bm_thermo_cpu_vle_range(
    const float *tc, const float *pc, const float *omega, const float *kij,
    const float *temp, const float *pres, const float *z_feed, float *beta_out,
    float *x_out, float *y_out, float *z_l_out, float *z_v_out,
    float *fug_err_out, const bm_thermo_vle_params *params, uint32_t b0,
    uint32_t b1, double *beta_sum_out, uint32_t *iters_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out);
TH_HIDDEN bm_status bm_thermo_cpu_chem_range(
    const float *nasa7, const float *mw, const float *nu_fwd,
    const float *nu_rev, const float *arrh, const uint32_t *rxn_type,
    const float *tb_eff, const float *arrh_low, const float *troe,
    const float *temp, const float *pres, const float *y_mass, float *wdot_out,
    float *cp_out, float *h_out, float *s_out, float *g_out, float *qdot_out,
    const bm_thermo_chem_params *params, uint32_t b0, uint32_t b1,
    double *sum_abs_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out);
TH_HIDDEN bm_status bm_thermo_cpu_reactor_range(
    const float *nasa7, const float *mw, const float *nu_fwd,
    const float *nu_rev, const float *arrh, const uint32_t *rxn_type,
    const float *tb_eff, const float *arrh_low, const float *troe,
    const float *temp_in, const float *pres_in, const float *y_in,
    float *temp_out, float *pres_out, float *y_out, float *h_err_out,
    const bm_thermo_reactor_params *params, uint32_t b0, uint32_t b1,
    double *tsum_out, uint32_t *steps_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out);
TH_HIDDEN bm_status bm_thermo_cpu_transport_range(
    const float *mw, const float *sigma, const float *eps_kb,
    const float *cp_over_r, const float *temp, const float *pres,
    const float *x_mole, const float *grad_x, float *mu_out, float *lambda_out,
    float *dkm_out, float *dij_out, float *flux_out,
    const bm_thermo_transport_params *params, uint32_t b0, uint32_t b1,
    double *mu_sum_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out);
TH_HIDDEN bm_status bm_thermo_cpu_gibbs_range(
    const float *nasa7, const float *elem_mat, const float *temp_in,
    const float *pres, const float *b_elem, const float *h_target, float *n_out,
    float *temp_out, float *gibbs_out, float *pi_out, uint32_t *iters_out,
    const bm_thermo_gibbs_params *params, uint32_t b0, uint32_t b1,
    double *gsum_out, uint32_t *iters_max_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out);
TH_HIDDEN bm_status bm_thermo_cpu_rad_range(
    const float *view_factors, const float *area, const float *emissivity,
    const uint32_t *bc_type, const float *bc_val, const float *h_conv,
    const float *t_inf, float *j_out, float *q_out, float *t_out, float *g_out,
    const bm_thermo_rad_params *params, uint32_t b0, uint32_t b1,
    double *qsum_out, uint32_t *iters_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out);

#define TH_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define TH_POOL_KEEP 8u
#define TH_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define TH_TG 128u
#define TH_SUM_BYTES ((size_t)BM_THERMO_SUMMARY_WORDS * sizeof(uint32_t))
#define TH_ST_NONFINITE 1u
#define TH_ST_RANGE 2u

#define TH_HETERO_CAL_CALLS 3u
#define TH_HETERO_WINDOW 64u
#define TH_HETERO_ALONE_TICK 32u
#define TH_HETERO_MIN_FRAC 0.05
#define TH_HETERO_MAX_FRAC 0.97
#define TH_HETERO_HYSTERESIS 0.02
#define TH_HETERO_RATE_ALPHA 0.50
#define TH_HETERO_SNAP_RATIO 1.25
#define TH_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_thermo_mode m)
{
    return m >= BM_THERMO_AUTO && m <= BM_THERMO_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

// Device match, 4-byte alignment, buffer bounds, and 32-bit offset wrap guard.
static inline int check_range(id<MTLDevice> dev, id<MTLBuffer> buf, size_t off,
                              size_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct th_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} th_mtl_range;

static inline int mtl_ranges_overlap(th_mtl_range a, th_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const th_mtl_range *outs, size_t n_outs,
                              const th_mtl_range *ins, size_t n_ins)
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
    if ((f & TH_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & TH_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

// Shared host/device structs (layout-verified via _Static_assert)
typedef struct ThSsq {
    float sc;
    float ss;
} ThSsq;

typedef struct ThStatHost {
    uint32_t status_flags;
    uint32_t iters_max;
    float total;
    float aux;
    ThSsq ssq;
    float peak;
    uint32_t count;
} ThStatHost;

typedef struct ThGpuRxnHost {
    uint32_t rtype, fwd_mask, rev_mask, net_mask;
    uint32_t n_fwd, n_rev, n_net, has_troe;
    float lnA, b, Ta, sum_net_nu;
    float lnA0, b0, Ta0, a_troe;
    float T3, T1, T2, pad0;
    uint8_t fwd_sp[4];
    uint8_t rev_sp[4];
    float fwd_nu[4];
    float rev_nu[4];
    uint32_t pad1[2];
} ThGpuRxnHost;

_Static_assert(sizeof(ThSsq) == 8u, "ThSsq layout");
_Static_assert(sizeof(ThStatHost) == 32u, "ThStatHost layout");
_Static_assert(sizeof(ThGpuRxnHost) == 128u, "ThGpuRxnHost layout");

typedef struct ThVleP {
    uint32_t b_start, b_end, C, is_pr;
    uint32_t max_iters, has_kij, has_zl, has_zv;
    uint32_t has_ferr, has_sum, pad0, pad1;
    float tol, pad2, pad3, pad4;
} ThVleP;

typedef struct ThChemP {
    uint32_t b_start, b_end, K, R;
    uint32_t has_rt, has_tb, has_alow, has_troe;
    uint32_t has_cp, has_h, has_s, has_g;
    uint32_t has_q, has_sum, pad0, pad1;
    float p_ref, pad2, pad3, pad4;
} ThChemP;

typedef struct ThReactP {
    uint32_t b_start, b_end, K, R;
    uint32_t n_sub, const_v, adaptive, has_rt;
    uint32_t has_tb, has_alow, has_troe, has_pout;
    uint32_t has_herr, has_sum, pad0, pad1;
    float dt, p_ref, pad2, pad3;
} ThReactP;

typedef struct ThTransP {
    uint32_t b_start, b_end, K, wassiljewa;
    uint32_t has_cpr, has_gx, has_dij, has_flux;
    uint32_t has_sum, pad0, pad1, pad2;
} ThTransP;

typedef struct ThGibbsP {
    uint32_t b_start, b_end, K, E;
    uint32_t hp_mode, max_iters, has_tout, has_gout;
    uint32_t has_pi, has_it, has_sum, pad0;
    float tol, p_ref, pad1, pad2;
} ThGibbsP;

typedef struct ThRadP {
    uint32_t b_start, b_end, N, ld;
    uint32_t max_iters, shared_vf, has_bct, has_hc;
    uint32_t has_tinf, has_gout, has_sum, pad0;
    float tol, pad1, pad2, pad3;
} ThRadP;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal Shading Language Source (MTLMathModeSafe)
// Part 1: Double-Float Helpers, Common Math, Summary, and Pillar 1 (VLE Flash)
// ---------------------------------------------------------------------------

static NSString *th_metal_source_part1(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint ST_NONFINITE = 1u;\n"
        "constant uint ST_RANGE = 2u;\n"
        "constant float RU_F = 8.314462618f;\n"
        "constant float SIGMA_F = 5.670374419e-8f;\n"
        "constant float PI_F = 3.14159265358979323846f;\n"
        "constant float INV_LN10_F = 0.4342944819032518f;\n"
        "constant float LN10_F = 2.3025850929940457f;\n"
        "constant float C_MU_F = 8.441072680e-5f;\n"
        "constant float C_D_F = 8.422813537e-4f;\n"
        "constant float PR_OMA = 0.457235529f;\n"
        "constant float PR_OMB = 0.077796074f;\n"
        "constant float PR_D1 = 2.414213562f;\n"
        "constant float PR_D2 = -0.414213562f;\n"
        "constant float SRK_OMA = 0.427480234f;\n"
        "constant float SRK_OMB = 0.086640350f;\n"
        "constant float ROS2_GAM = 0.292893219f;\n"
        "\n"
        "struct ThSsq { float sc; float ss; };\n"
        "struct ThStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint iters_max;\n"
        "    float total;\n"
        "    float aux;\n"
        "    ThSsq ssq;\n"
        "    float peak;\n"
        "    uint count;\n"
        "};\n"
        "struct ThGpuRxn {\n"
        "    uint rtype, fwd_mask, rev_mask, net_mask;\n"
        "    uint n_fwd, n_rev, n_net, has_troe;\n"
        "    float lnA, b, Ta, sum_net_nu;\n"
        "    float lnA0, b0, Ta0, a_troe;\n"
        "    float T3, T1, T2, pad0;\n"
        "    uchar4 fwd_sp;\n"
        "    uchar4 rev_sp;\n"
        "    float4 fwd_nu;\n"
        "    float4 rev_nu;\n"
        "    uint pad1[2];\n"
        "};\n"
        "struct ThVleP {\n"
        "    uint b_start, b_end, C, is_pr;\n"
        "    uint max_iters, has_kij, has_zl, has_zv;\n"
        "    uint has_ferr, has_sum, pad0, pad1;\n"
        "    float tol, pad2, pad3, pad4;\n"
        "};\n"
        "struct ThChemP {\n"
        "    uint b_start, b_end, K, R;\n"
        "    uint has_rt, has_tb, has_alow, has_troe;\n"
        "    uint has_cp, has_h, has_s, has_g;\n"
        "    uint has_q, has_sum, pad0, pad1;\n"
        "    float p_ref, pad2, pad3, pad4;\n"
        "};\n"
        "struct ThReactP {\n"
        "    uint b_start, b_end, K, R;\n"
        "    uint n_sub, const_v, adaptive, has_rt;\n"
        "    uint has_tb, has_alow, has_troe, has_pout;\n"
        "    uint has_herr, has_sum, pad0, pad1;\n"
        "    float dt, p_ref, pad2, pad3;\n"
        "};\n"
        "struct ThTransP {\n"
        "    uint b_start, b_end, K, wassiljewa;\n"
        "    uint has_cpr, has_gx, has_dij, has_flux;\n"
        "    uint has_sum, pad0, pad1, pad2;\n"
        "};\n"
        "struct ThGibbsP {\n"
        "    uint b_start, b_end, K, E;\n"
        "    uint hp_mode, max_iters, has_tout, has_gout;\n"
        "    uint has_pi, has_it, has_sum, pad0;\n"
        "    float tol, p_ref, pad1, pad2;\n"
        "};\n"
        "struct ThRadP {\n"
        "    uint b_start, b_end, N, ld;\n"
        "    uint max_iters, shared_vf, has_bct, has_hc;\n"
        "    uint has_tinf, has_gout, has_sum, pad0;\n"
        "    float tol, pad1, pad2, pad3;\n"
        "};\n"
        "\n"
        "static inline void set_st(device ThStat *st, uint bits) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bits, memory_order_relaxed);\n"
        "}\n"
        "static inline void max_it(device ThStat *st, uint v) {\n"
        "    atomic_fetch_max_explicit(&st->iters_max, v, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// Double-float (hi + lo) arithmetic for accurate cubic & CEA solves.\n"
        "struct df2 { float hi; float lo; };\n"
        "static inline df2 df_make(float a) { return df2{a, 0.0f}; }\n"
        "static inline df2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float bb = s - a;\n"
        "    return df2{s, (a - (s - bb)) + (b - bb)};\n"
        "}\n"
        "static inline df2 df_quick_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    return df2{s, b - (s - a)};\n"
        "}\n"
        "static inline df2 df_two_prod(float a, float b) {\n"
        "    float p = a * b;\n"
        "    return df2{p, fma(a, b, -p)};\n"
        "}\n"
        "static inline df2 df_add(df2 a, df2 b) {\n"
        "    df2 s = df_two_sum(a.hi, b.hi);\n"
        "    df2 t = df_two_sum(a.lo, b.lo);\n"
        "    s.lo += t.hi;\n"
        "    s = df_quick_sum(s.hi, s.lo);\n"
        "    return df_quick_sum(s.hi, s.lo + t.lo);\n"
        "}\n"
        "static inline df2 df_sub(df2 a, df2 b) {\n"
        "    return df_add(a, df2{-b.hi, -b.lo});\n"
        "}\n"
        "static inline df2 df_mul(df2 a, df2 b) {\n"
        "    df2 p = df_two_prod(a.hi, b.hi);\n"
        "    p.lo += fma(a.hi, b.lo, a.lo * b.hi);\n"
        "    return df_quick_sum(p.hi, p.lo);\n"
        "}\n"
        "static inline df2 df_div(df2 a, df2 b) {\n"
        "    float q1 = a.hi / b.hi;\n"
        "    df2 r = df_sub(a, df_mul(b, df_make(q1)));\n"
        "    float q2 = r.hi / b.hi;\n"
        "    return df_quick_sum(q1, q2);\n"
        "}\n"
        "\n"
        "// Cancellation-free log1p and expm1 in float32.\n"
        "static inline float gpu_log1p(float x) {\n"
        "    if (fabs(x) < 1e-3f) {\n"
        "        return x * (1.0f + x * (-0.5f + x * (0.33333334f - 0.25f * x)));\n"
        "    }\n"
        "    float u = 1.0f + x;\n"
        "    if (u <= 0.0f) return -80.0f;\n"
        "    float d = u - 1.0f;\n"
        "    return (d == 0.0f) ? x : (log(u) * (x / d));\n"
        "}\n"
        "static inline float gpu_expm1(float x) {\n"
        "    if (fabs(x) < 1e-3f) {\n"
        "        return x * (1.0f + x * (0.5f + x * (0.16666667f + 0.041666668f * x)));\n"
        "    }\n"
        "    return exp(x) - 1.0f;\n"
        "}\n"
        "static inline float gpu_cbrt(float x) {\n"
        "    if (x == 0.0f) return 0.0f;\n"
        "    float ax = fabs(x);\n"
        "    float r = exp(log(ax) * 0.3333333432674408f);\n"
        "    r = r - (r * r * r - ax) / (3.0f * r * r);\n"
        "    r = r - (r * r * r - ax) / (3.0f * r * r);\n"
        "    return x < 0.0f ? -r : r;\n"
        "}\n"
        "\n"
        "static inline ThSsq ssq_add(ThSsq a, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (!isfinite(ax) || ax == 0.0f) return a;\n"
        "    if (a.sc == 0.0f) { a.sc = ax; a.ss = 1.0f; return a; }\n"
        "    if (ax > a.sc) {\n"
        "        float r = a.sc / ax;\n"
        "        a.ss = fma(a.ss, r * r, 1.0f);\n"
        "        a.sc = ax;\n"
        "    } else {\n"
        "        float r = ax / a.sc;\n"
        "        a.ss = fma(r, r, a.ss);\n"
        "    }\n"
        "    return a;\n"
        "}\n"
        "static inline ThSsq ssq_merge(ThSsq a, ThSsq b) {\n"
        "    if (b.sc == 0.0f || !isfinite(b.sc)) return a;\n"
        "    if (a.sc == 0.0f || !isfinite(a.sc)) return b;\n"
        "    if (b.sc > a.sc) {\n"
        "        float r = a.sc / b.sc;\n"
        "        return ThSsq{b.sc, fma(a.ss, r * r, b.ss)};\n"
        "    }\n"
        "    float r = b.sc / a.sc;\n"
        "    return ThSsq{a.sc, fma(b.ss, r * r, a.ss)};\n"
        "}\n"
        "static inline void write_summary_words(device uint *sum_out, uint sf,\n"
        "    uint cnt, float total, float rms, float peak) {\n"
        "    float scode = ((sf & ST_NONFINITE) != 0u) ? 1.0f\n"
        "                : (((sf & ST_RANGE) != 0u) ? 2.0f : 0.0f);\n"
        "    sum_out[0] = as_type<uint>(sf == 0u ? total : 0.0f);\n"
        "    sum_out[1] = as_type<uint>(sf == 0u ? rms : 0.0f);\n"
        "    sum_out[2] = as_type<uint>(sf == 0u ? peak : 0.0f);\n"
        "    sum_out[3] = as_type<uint>(scode);\n"
        "    sum_out[4] = cnt;\n"
        "    sum_out[5] = sf;\n"
        "    sum_out[6] = 0u;\n"
        "    sum_out[7] = 0u;\n"
        "}\n"
        "\n"
        "kernel void th_zero_u32(device uint *dst [[buffer(0)]],\n"
        "                        constant uint &count [[buffer(1)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    uint idx = gid * 4u;\n"
        "    if (idx + 3u < count) {\n"
        "        dst[idx] = 0u; dst[idx + 1u] = 0u;\n"
        "        dst[idx + 2u] = 0u; dst[idx + 3u] = 0u;\n"
        "    } else {\n"
        "        for (uint i = idx; i < count; i++) dst[i] = 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------- Pillar 1: PR76 / SRK72 Cubic EOS VLE Flash ----------------\n"
        "kernel void th_vle_prep(\n"
        "    device const float *tc [[buffer(0)]],\n"
        "    device const float *pc [[buffer(1)]],\n"
        "    device const float *omega [[buffer(2)]],\n"
        "    device const float *kij [[buffer(3)]],\n"
        "    device float *kappa_out [[buffer(4)]],\n"
        "    device float *mkij_out [[buffer(5)]],\n"
        "    device ThStat *st [[buffer(6)]],\n"
        "    constant ThVleP &p [[buffer(7)]],\n"
        "    uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    uint lf = 0u;\n"
        "    for (uint i = tid; i < p.C; i += tgs) {\n"
        "        float tci = tc[i], pci = pc[i], wi = omega[i];\n"
        "        if (!isfinite(tci) || !isfinite(pci) || !isfinite(wi)) lf |= ST_NONFINITE;\n"
        "        else if (!(tci > 0.0f) || !(pci > 0.0f)) lf |= ST_RANGE;\n"
        "        else {\n"
        "            kappa_out[i] = (p.is_pr != 0u)\n"
        "                ? fma(wi, fma(-0.26992f, wi, 1.54226f), 0.37464f)\n"
        "                : fma(wi, fma(-0.176f, wi, 1.574f), 0.480f);\n"
        "        }\n"
        "    }\n"
        "    uint cc = p.C * p.C;\n"
        "    for (uint idx = tid; idx < cc; idx += tgs) {\n"
        "        float kv = (p.has_kij != 0u) ? kij[idx] : 0.0f;\n"
        "        if (!isfinite(kv)) lf |= ST_NONFINITE;\n"
        "        else mkij_out[idx] = 1.0f - kv;\n"
        "    }\n"
        "    if (lf != 0u) set_st(st, lf);\n"
        "}\n"
        "\n"
        "static inline float eos_gibbs_g(float Z, float A, float B, uint is_pr) {\n"
        "    float zm = Z - B;\n"
        "    if (!(zm > 1e-12f)) return 1e30f;\n"
        "    float term;\n"
        "    if (is_pr != 0u) {\n"
        "        float den = Z + PR_D2 * B;\n"
        "        if (!(den > 1e-12f)) return 1e30f;\n"
        "        float ratio = (PR_D1 - PR_D2) * B / den;\n"
        "        term = (B > 1e-12f) ? (A / ((PR_D1 - PR_D2) * B)) * gpu_log1p(ratio)\n"
        "                            : (A / (Z + B));\n"
        "    } else {\n"
        "        term = (B > 1e-12f) ? (A / B) * gpu_log1p(B / Z) : (A / Z);\n"
        "    }\n"
        "    return (Z - 1.0f) - log(zm) - term;\n"
        "}\n"
        "static inline float polish_cubic_g(float z0, df2 c2, df2 c1, df2 c0, float B) {\n"
        "    float zf = (z0 > B + 1e-7f) ? z0 : (B + 1e-6f);\n"
        "    df2 z = df_make(zf);\n"
        "    for (int it = 0; it < 4; it++) {\n"
        "        df2 f = df_add(df_mul(df_add(df_mul(df_add(z, c2), z), c1), z), c0);\n"
        "        df2 df = df_add(df_mul(df_add(df_mul(df_make(3.0f), z), df_mul(df_make(2.0f), c2)), z), c1);\n"
        "        if (fabs(df.hi) < 1e-18f) break;\n"
        "        df2 dz = df_div(f, df);\n"
        "        df2 zn = df_sub(z, dz);\n"
        "        if (zn.hi <= B + 1e-7f) zn = df_make(0.5f * (z.hi + B + 1e-7f));\n"
        "        z = zn;\n"
        "        if (fabs(dz.hi) <= 1e-7f * (1.0f + fabs(z.hi))) break;\n"
        "    }\n"
        "    return z.hi;\n"
        "}\n"
        "static inline float solve_cubic_g(float A, float B, uint is_pr, uint pref_v) {\n"
        "    df2 dA = df_make(A), dB = df_make(B);\n"
        "    df2 dB2 = df_mul(dB, dB), dB3 = df_mul(dB2, dB);\n"
        "    df2 c2, c1, c0;\n"
        "    if (is_pr != 0u) {\n"
        "        c2 = df_sub(dB, df_make(1.0f));\n"
        "        c1 = df_sub(df_sub(dA, df_mul(df_make(3.0f), dB2)), df_mul(df_make(2.0f), dB));\n"
        "        c0 = df_sub(df_add(dB2, dB3), df_mul(dA, dB));\n"
        "    } else {\n"
        "        c2 = df_make(-1.0f);\n"
        "        c1 = df_sub(df_sub(dA, dB), dB2);\n"
        "        c0 = df_mul(df_make(-A), dB);\n"
        "    }\n"
        "    float c2f = c2.hi, c1f = c1.hi, c0f = c0.hi;\n"
        "    float p = c1f - (c2f * c2f) * 0.333333343f;\n"
        "    float q = (2.0f * c2f * c2f * c2f) / 27.0f - (c2f * c1f) * 0.333333343f + c0f;\n"
        "    float hq = 0.5f * q;\n"
        "    float p3 = p * 0.333333343f;\n"
        "    float disc = hq * hq + p3 * p3 * p3;\n"
        "    float shift = c2f * 0.333333343f;\n"
        "    if (disc > 0.0f) {\n"
        "        float sd = sqrt(disc);\n"
        "        float t = gpu_cbrt(-hq + sd) + gpu_cbrt(-hq - sd);\n"
        "        return polish_cubic_g(t - shift, c2, c1, c0, B);\n"
        "    }\n"
        "    float r = 2.0f * sqrt(p < 0.0f ? (-p * 0.333333343f) : 0.0f);\n"
        "    float arg = (r > 1e-12f && fabs(p) > 1e-12f) ? ((3.0f * q) / (p * r)) : 0.0f;\n"
        "    if (!isfinite(arg)) arg = 0.0f;\n"
        "    arg = clamp(arg, -1.0f, 1.0f);\n"
        "    float theta = acos(arg) * 0.333333343f;\n"
        "    float roots[3] = {\n"
        "        r * cos(theta) - shift,\n"
        "        r * cos(theta - 2.094395102f) - shift,\n"
        "        r * cos(theta - 4.188790205f) - shift\n"
        "    };\n"
        "    float best_z = B + 1e-5f, best_g = 1e30f;\n"
        "    bool have = false;\n"
        "    for (int k = 0; k < 3; k++) {\n"
        "        if (roots[k] <= B + 1e-7f) continue;\n"
        "        float zk = polish_cubic_g(roots[k], c2, c1, c0, B);\n"
        "        if (zk <= B + 1e-7f) continue;\n"
        "        float gk = eos_gibbs_g(zk, A, B, is_pr);\n"
        "        if (!have || gk < best_g - 1e-6f ||\n"
        "            (fabs(gk - best_g) <= 1e-6f && (pref_v != 0u ? (zk > best_z) : (zk < best_z)))) {\n"
        "            best_g = gk; best_z = zk; have = true;\n"
        "        }\n"
        "    }\n"
        "    if (!have) {\n"
        "        float zm = fmax(roots[0], fmax(roots[1], roots[2]));\n"
        "        best_z = polish_cubic_g(zm > B + 1e-5f ? zm : B + 1e-3f, c2, c1, c0, B);\n"
        "    }\n"
        "    return best_z;\n"
        "}\n"
        "\n"
        "template<uint CMAX>\n"
        "static inline void eos_fug_t(uint C, thread const float *comp,\n"
        "    thread const float *sqrtA, thread const float *Bi,\n"
        "    threadgroup const float *mkij, uint is_pr, uint pref_v,\n"
        "    thread float &z_out, thread float *ln_phi) {\n"
        "    float u[CMAX], sv[CMAX];\n"
        "    float B = 0.0f;\n"
        "    for (uint i = 0u; i < C; i++) {\n"
        "        u[i] = comp[i] * sqrtA[i];\n"
        "        B = fma(comp[i], Bi[i], B);\n"
        "    }\n"
        "    float A = 0.0f;\n"
        "    for (uint i = 0u; i < C; i++) {\n"
        "        float sum = 0.0f;\n"
        "        uint row = i * C;\n"
        "        for (uint j = 0u; j < C; j++) sum = fma(mkij[row + j], u[j], sum);\n"
        "        sv[i] = sqrtA[i] * sum;\n"
        "        A = fma(comp[i], sv[i], A);\n"
        "    }\n"
        "    float Z = solve_cubic_g(A, B, is_pr, pref_v);\n"
        "    z_out = Z;\n"
        "    float zm = Z - B;\n"
        "    if (!(zm > 1e-12f)) zm = 1e-12f;\n"
        "    float log_zm = log(zm);\n"
        "    float log_fac;\n"
        "    if (is_pr != 0u) {\n"
        "        float den = Z + PR_D2 * B;\n"
        "        if (!(den > 1e-12f)) den = 1e-12f;\n"
        "        log_fac = (B > 1e-12f)\n"
        "            ? (gpu_log1p((PR_D1 - PR_D2) * B / den) / ((PR_D1 - PR_D2) * B))\n"
        "            : (1.0f / (Z + B));\n"
        "    } else {\n"
        "        log_fac = (B > 1e-12f) ? (gpu_log1p(B / Z) / B) : (1.0f / Z);\n"
        "    }\n"
        "    for (uint i = 0u; i < C; i++) {\n"
        "        float bob = (B > 1e-30f) ? (Bi[i] / B) : 0.0f;\n"
        "        ln_phi[i] = bob * (Z - 1.0f) - log_zm - (2.0f * sv[i] - A * bob) * log_fac;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float rr_solve_g(uint C, thread const float *z, thread const float *K) {\n"
        "    float g0 = 0.0f, g1 = 0.0f;\n"
        "    for (uint i = 0u; i < C; i++) {\n"
        "        if (z[i] <= 0.0f) continue;\n"
        "        g0 = fma(z[i], K[i] - 1.0f, g0);\n"
        "        g1 = fma(z[i], 1.0f - 1.0f / K[i], g1);\n"
        "    }\n"
        "    if (g0 <= 0.0f) return 0.0f;\n"
        "    if (g1 >= 0.0f) return 1.0f;\n"
        "    float lo = 0.0f, hi = 1.0f, beta = 0.5f;\n"
        "    for (int it = 0; it < 28; it++) {\n"
        "        float f = 0.0f, df = 0.0f;\n"
        "        for (uint i = 0u; i < C; i++) {\n"
        "            if (z[i] <= 0.0f) continue;\n"
        "            float km1 = K[i] - 1.0f;\n"
        "            float d = fma(beta, km1, 1.0f);\n"
        "            if (d < 1e-12f) d = 1e-12f;\n"
        "            float q = km1 / d;\n"
        "            f = fma(z[i], q, f);\n"
        "            df = fma(-z[i], q * q, df);\n"
        "        }\n"
        "        if (f > 0.0f) lo = beta; else hi = beta;\n"
        "        if (fabs(f) < 1e-7f || (hi - lo) < 1e-7f) break;\n"
        "        float bn = (fabs(df) > 1e-24f) ? (beta - f / df) : (0.5f * (lo + hi));\n"
        "        if (!(bn > lo && bn < hi)) bn = 0.5f * (lo + hi);\n"
        "        beta = bn;\n"
        "    }\n"
        "    return beta;\n"
        "}\n"
        "\n"
        "template<uint CMAX>\n"
        "static inline bool tpd_trial_t(uint C, thread const float *z,\n"
        "    thread const float *ln_fz, thread const float *sqrtA,\n"
        "    thread const float *Bi, threadgroup const float *mkij, uint is_pr,\n"
        "    thread const float *K0, uint vap, thread float *K_out) {\n"
        "    float W[CMAX], w[CMAX], lp[CMAX];\n"
        "    float sumW = 0.0f;\n"
        "    for (uint i = 0u; i < C; i++) {\n"
        "        W[i] = (vap != 0u) ? (z[i] * K0[i]) : (z[i] / K0[i]);\n"
        "        sumW += W[i];\n"
        "    }\n"
        "    if (!(sumW > 1e-25f)) return false;\n"
        "    for (int it = 0; it < 28; it++) {\n"
        "        for (uint i = 0u; i < C; i++) w[i] = W[i] / sumW;\n"
        "        float zw = 1.0f;\n"
        "        eos_fug_t<CMAX>(C, w, sqrtA, Bi, mkij, is_pr, vap, zw, lp);\n"
        "        float newS = 0.0f, triv = 0.0f, res = 0.0f, lnS = log(sumW);\n"
        "        for (uint i = 0u; i < C; i++) {\n"
        "            if (z[i] <= 0.0f) { W[i] = 0.0f; continue; }\n"
        "            float lnw = clamp(ln_fz[i] - lp[i], -35.0f, 35.0f);\n"
        "            float r = fabs(log(w[i] > 1e-25f ? w[i] : 1e-25f) + lp[i] - ln_fz[i] + lnS);\n"
        "            if (r > res) res = r;\n"
        "            float d = log((W[i] > 1e-25f ? W[i] : 1e-25f) / z[i]);\n"
        "            triv = fma(d, d, triv);\n"
        "            W[i] = exp(lnw);\n"
        "            newS += W[i];\n"
        "        }\n"
        "        sumW = newS;\n"
        "        if (!(sumW > 1e-25f)) return false;\n"
        "        if (triv < 1e-6f && it >= 3) return false;\n"
        "        if (sumW > 1.0f + 1e-5f && (res < 1e-4f || it >= 6)) {\n"
        "            for (uint i = 0u; i < C; i++) {\n"
        "                float wi = W[i] / sumW;\n"
        "                float kv = (z[i] > 1e-25f && wi > 1e-25f)\n"
        "                    ? ((vap != 0u) ? (wi / z[i]) : (z[i] / wi)) : K0[i];\n"
        "                K_out[i] = clamp(kv, 1e-12f, 1e12f);\n"
        "            }\n"
        "            return true;\n"
        "        }\n"
        "        if (res < 1e-5f) break;\n"
        "    }\n"
        "    if (sumW > 1.0f + 1e-5f) {\n"
        "        for (uint i = 0u; i < C; i++) {\n"
        "            float wi = W[i] / sumW;\n"
        "            float kv = (z[i] > 1e-25f && wi > 1e-25f)\n"
        "                ? ((vap != 0u) ? (wi / z[i]) : (z[i] / wi)) : K0[i];\n"
        "            K_out[i] = clamp(kv, 1e-12f, 1e12f);\n"
        "        }\n"
        "        return true;\n"
        "    }\n"
        "    return false;\n"
        "}\n"
        "\n"
        "template<uint CMAX>\n"
        "static inline void vle_solve_body(\n"
        "    device const float *tc, device const float *pc, device const float *omega,\n"
        "    device const float *kappa_g, device const float *mkij_g,\n"
        "    device const float *temp, device const float *pres, device const float *z_feed,\n"
        "    device float *beta_out, device float *x_out, device float *y_out,\n"
        "    device float *z_l_out, device float *z_v_out, device float *fug_err_out,\n"
        "    device ThStat *st, constant ThVleP &p,\n"
        "    threadgroup float *s_tc, threadgroup float *s_pc,\n"
        "    threadgroup float *s_om, threadgroup float *s_kap,\n"
        "    threadgroup float *s_mkij, uint gid, uint tid, uint tgs) {\n"
        "    const uint C = p.C;\n"
        "    for (uint i = tid; i < C; i += tgs) {\n"
        "        s_tc[i] = tc[i]; s_pc[i] = pc[i];\n"
        "        s_om[i] = omega[i]; s_kap[i] = kappa_g[i];\n"
        "    }\n"
        "    uint cc = C * C;\n"
        "    for (uint i = tid; i < cc; i += tgs) s_mkij[i] = mkij_g[i];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint b = p.b_start + gid;\n"
        "    if (b >= p.b_end) return;\n"
        "    float T = temp[b], P = pres[b];\n"
        "    uint rf = 0u;\n"
        "    if (!isfinite(T) || !isfinite(P)) rf |= ST_NONFINITE;\n"
        "    else if (!(T > 0.0f) || !(P > 0.0f)) rf |= ST_RANGE;\n"
        "    float z[CMAX];\n"
        "    float zsum = 0.0f;\n"
        "    uint base = b * C;\n"
        "    for (uint i = 0u; i < C; i++) {\n"
        "        float zi = z_feed[base + i];\n"
        "        if (!isfinite(zi)) rf |= ST_NONFINITE;\n"
        "        else if (zi < 0.0f) rf |= ST_RANGE;\n"
        "        else { z[i] = zi; zsum += zi; }\n"
        "    }\n"
        "    if (rf != 0u) { set_st(st, rf); return; }\n"
        "    if (!(zsum > 0.0f) || !isfinite(zsum)) { set_st(st, ST_RANGE); return; }\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint act = 0u;\n"
        "    for (uint i = 0u; i < C; i++) { z[i] = z[i] / zsum; if (z[i] > 0.0f) act++; }\n"
        "    float oma = (p.is_pr != 0u) ? PR_OMA : SRK_OMA;\n"
        "    float omb = (p.is_pr != 0u) ? PR_OMB : SRK_OMB;\n"
        "    float sqrtA[CMAX], Bi[CMAX], K[CMAX];\n"
        "    for (uint i = 0u; i < C; i++) {\n"
        "        float tci = s_tc[i], pci = s_pc[i];\n"
        "        float Tr = T / tci, Pr = P / pci;\n"
        "        float rt = 1.0f + s_kap[i] * (1.0f - sqrt(Tr));\n"
        "        float ai = oma * (Pr / (Tr * Tr)) * (rt * rt);\n"
        "        sqrtA[i] = sqrt(ai > 0.0f ? ai : 0.0f);\n"
        "        Bi[i] = omb * (Pr / Tr);\n"
        "        if (!isfinite(sqrtA[i]) || !isfinite(Bi[i])) { set_st(st, ST_RANGE); return; }\n"
        "        float lk = clamp(log(pci / P) + 5.373f * (1.0f + s_om[i]) * (1.0f - tci / T), -30.0f, 30.0f);\n"
        "        K[i] = exp(lk);\n"
        "    }\n"
        "    float x[CMAX], y[CMAX], lpl[CMAX], lpv[CMAX], dup[CMAX];\n"
        "    float Zz = 1.0f;\n"
        "    eos_fug_t<CMAX>(C, z, sqrtA, Bi, s_mkij, p.is_pr, 0u, Zz, y);\n"
        "    if (act <= 1u) {\n"
        "        float Zl = 1.0f, Zv = 1.0f;\n"
        "        eos_fug_t<CMAX>(C, z, sqrtA, Bi, s_mkij, p.is_pr, 0u, Zl, lpl);\n"
        "        eos_fug_t<CMAX>(C, z, sqrtA, Bi, s_mkij, p.is_pr, 1u, Zv, lpv);\n"
        "        float g0 = 0.0f;\n"
        "        for (uint i = 0u; i < C; i++) g0 = fma(z[i], K[i] - 1.0f, g0);\n"
        "        float beta = (fabs(Zv - Zl) > 1e-5f) ? 0.5f : ((g0 > 0.0f) ? 1.0f : 0.0f);\n"
        "        if (!isfinite(beta) || !isfinite(Zl) || !isfinite(Zv)) set_st(st, ST_RANGE);\n"
        "        beta_out[b] = beta;\n"
        "        for (uint i = 0u; i < C; i++) { x_out[base + i] = z[i]; y_out[base + i] = z[i]; }\n"
        "        if (p.has_zl != 0u) z_l_out[b] = Zl;\n"
        "        if (p.has_zv != 0u) z_v_out[b] = Zv;\n"
        "        if (p.has_ferr != 0u) fug_err_out[b] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    float g0_w = 0.0f, g1_w = 0.0f;\n"
        "    for (uint i = 0u; i < C; i++) {\n"
        "        x[i] = (z[i] > 0.0f) ? (log(z[i]) + y[i]) : -1e20f;\n"
        "        if (z[i] > 0.0f) {\n"
        "            g0_w = fma(z[i], K[i] - 1.0f, g0_w);\n"
        "            g1_w = fma(z[i], 1.0f - 1.0f / K[i], g1_w);\n"
        "        }\n"
        "    }\n"
        "    bool unstable = false;\n"
        "    if (tpd_trial_t<CMAX>(C, z, x, sqrtA, Bi, s_mkij, p.is_pr, K, 1u, lpl)) {\n"
        "        unstable = true;\n"
        "        for (uint i = 0u; i < C; i++) K[i] = lpl[i];\n"
        "    } else if (tpd_trial_t<CMAX>(C, z, x, sqrtA, Bi, s_mkij, p.is_pr, K, 0u, lpl)) {\n"
        "        unstable = true;\n"
        "        for (uint i = 0u; i < C; i++) K[i] = lpl[i];\n"
        "    } else if (g0_w > 0.0f && g1_w < 0.0f) {\n"
        "        unstable = true;\n"
        "    }\n"
        "    if (!unstable) {\n"
        "        float beta = (g0_w <= 0.0f) ? 0.0f : 1.0f;\n"
        "        if (!isfinite(beta) || !isfinite(Zz)) set_st(st, ST_RANGE);\n"
        "        beta_out[b] = beta;\n"
        "        for (uint i = 0u; i < C; i++) { x_out[base + i] = z[i]; y_out[base + i] = z[i]; }\n"
        "        if (p.has_zl != 0u) z_l_out[b] = Zz;\n"
        "        if (p.has_zv != 0u) z_v_out[b] = Zz;\n"
        "        if (p.has_ferr != 0u) fug_err_out[b] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    for (uint i = 0u; i < C; i++) dup[i] = 0.0f;\n"
        "    float beta = 0.5f, Zl = Zz, Zv = Zz, ferr = 0.0f;\n"
        "    bool sp_flag = false;\n"
        "    uint it_used = 0u;\n"
        "    for (uint it = 0u; it < p.max_iters; it++) {\n"
        "        it_used = it + 1u;\n"
        "        beta = rr_solve_g(C, z, K);\n"
        "        if (beta <= 0.0f) {\n"
        "            float sy = 0.0f;\n"
        "            for (uint i = 0u; i < C; i++) { x[i] = z[i]; y[i] = z[i] * K[i]; sy += y[i]; }\n"
        "            if (sy > 1e-25f) { for (uint i = 0u; i < C; i++) y[i] /= sy; }\n"
        "            else { for (uint i = 0u; i < C; i++) y[i] = z[i]; }\n"
        "        } else if (beta >= 1.0f) {\n"
        "            float sx = 0.0f;\n"
        "            for (uint i = 0u; i < C; i++) { y[i] = z[i]; x[i] = z[i] / K[i]; sx += x[i]; }\n"
        "            if (sx > 1e-25f) { for (uint i = 0u; i < C; i++) x[i] /= sx; }\n"
        "            else { for (uint i = 0u; i < C; i++) x[i] = z[i]; }\n"
        "        } else {\n"
        "            for (uint i = 0u; i < C; i++) {\n"
        "                float d = fma(beta, K[i] - 1.0f, 1.0f);\n"
        "                if (d < 1e-12f) d = 1e-12f;\n"
        "                x[i] = z[i] / d; y[i] = K[i] * x[i];\n"
        "            }\n"
        "        }\n"
        "        eos_fug_t<CMAX>(C, x, sqrtA, Bi, s_mkij, p.is_pr, 0u, Zl, lpl);\n"
        "        eos_fug_t<CMAX>(C, y, sqrtA, Bi, s_mkij, p.is_pr, 1u, Zv, lpv);\n"
        "        float max_r = 0.0f, max_lk = 0.0f, ddot = 0.0f, dnorm2 = 0.0f;\n"
        "        for (uint i = 0u; i < C; i++) {\n"
        "            float lk = log(K[i]);\n"
        "            float r = lpl[i] - lpv[i] - lk;\n"
        "            lpl[i] = r;\n"
        "            if (z[i] > 1e-12f) {\n"
        "                float ar = fabs(r); if (ar > max_r) max_r = ar;\n"
        "                float ak = fabs(lk); if (ak > max_lk) max_lk = ak;\n"
        "                ddot = fma(r, dup[i], ddot);\n"
        "                dnorm2 = fma(dup[i], dup[i], dnorm2);\n"
        "            }\n"
        "        }\n"
        "        ferr = max_r;\n"
        "        if (max_lk < 1e-5f && it >= 5u) { sp_flag = true; break; }\n"
        "        if (max_r < p.tol && beta > 0.0f && beta < 1.0f) break;\n"
        "        if ((beta <= 0.0f || beta >= 1.0f) && max_r < p.tol && it >= 3u) {\n"
        "            sp_flag = true; break;\n"
        "        }\n"
        "        float gdem = 0.0f;\n"
        "        if (it >= 5u && (it % 5u) == 0u && dnorm2 > 1e-20f && ddot > 0.0f) {\n"
        "            float lam = ddot / dnorm2;\n"
        "            if (lam > 0.0f && lam < 0.90f) gdem = lam / (1.0f - lam);\n"
        "        }\n"
        "        for (uint i = 0u; i < C; i++) {\n"
        "            float du_i = lpl[i];\n"
        "            float step = clamp(du_i * (1.0f + gdem), -4.0f, 4.0f);\n"
        "            float nlk = clamp(log(K[i]) + step, -30.0f, 30.0f);\n"
        "            K[i] = exp(nlk);\n"
        "            dup[i] = du_i;\n"
        "        }\n"
        "    }\n"
        "    max_it(st, it_used);\n"
        "    if (sp_flag || beta <= 1e-7f || beta >= 1.0f - 1e-7f) {\n"
        "        beta = (beta >= 0.5f) ? 1.0f : 0.0f;\n"
        "        Zl = Zz; Zv = Zz; ferr = 0.0f;\n"
        "        for (uint i = 0u; i < C; i++) { x[i] = z[i]; y[i] = z[i]; }\n"
        "    } else {\n"
        "        beta = rr_solve_g(C, z, K);\n"
        "        if (beta <= 1e-7f || beta >= 1.0f - 1e-7f) {\n"
        "            beta = (beta >= 0.5f) ? 1.0f : 0.0f;\n"
        "            Zl = Zz; Zv = Zz; ferr = 0.0f;\n"
        "            for (uint i = 0u; i < C; i++) { x[i] = z[i]; y[i] = z[i]; }\n"
        "        } else {\n"
        "            for (uint i = 0u; i < C; i++) {\n"
        "                float d = fma(beta, K[i] - 1.0f, 1.0f);\n"
        "                x[i] = z[i] / d; y[i] = K[i] * x[i];\n"
        "            }\n"
        "            eos_fug_t<CMAX>(C, x, sqrtA, Bi, s_mkij, p.is_pr, 0u, Zl, lpl);\n"
        "            eos_fug_t<CMAX>(C, y, sqrtA, Bi, s_mkij, p.is_pr, 1u, Zv, lpv);\n"
        "            ferr = 0.0f;\n"
        "            for (uint i = 0u; i < C; i++) {\n"
        "                if (z[i] > 1e-12f && x[i] > 1e-25f && y[i] > 1e-25f) {\n"
        "                    float r = fabs((log(x[i]) + lpl[i]) - (log(y[i]) + lpv[i]));\n"
        "                    if (r > ferr) ferr = r;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint out_rf = (!isfinite(beta) || !isfinite(Zl) || !isfinite(Zv) || !isfinite(ferr)) ? ST_RANGE : 0u;\n"
        "    beta_out[b] = beta;\n"
        "    for (uint i = 0u; i < C; i++) {\n"
        "        if (!isfinite(x[i]) || !isfinite(y[i])) out_rf |= ST_RANGE;\n"
        "        x_out[base + i] = x[i]; y_out[base + i] = y[i];\n"
        "    }\n"
        "    if (out_rf != 0u) set_st(st, out_rf);\n"
        "    if (p.has_zl != 0u) z_l_out[b] = Zl;\n"
        "    if (p.has_zv != 0u) z_v_out[b] = Zv;\n"
        "    if (p.has_ferr != 0u) fug_err_out[b] = ferr;\n"
        "}\n"
        "\n"
        "kernel void th_vle_solve_c16(\n"
        "    device const float *tc [[buffer(0)]], device const float *pc [[buffer(1)]],\n"
        "    device const float *omega [[buffer(2)]], device const float *kap [[buffer(3)]],\n"
        "    device const float *mkij [[buffer(4)]], device const float *temp [[buffer(5)]],\n"
        "    device const float *pres [[buffer(6)]], device const float *z_feed [[buffer(7)]],\n"
        "    device float *beta_out [[buffer(8)]], device float *x_out [[buffer(9)]],\n"
        "    device float *y_out [[buffer(10)]], device float *z_l_out [[buffer(11)]],\n"
        "    device float *z_v_out [[buffer(12)]], device float *ferr_out [[buffer(13)]],\n"
        "    device ThStat *st [[buffer(14)]], constant ThVleP &p [[buffer(15)]],\n"
        "    uint gid [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    threadgroup float s_tc[16], s_pc[16], s_om[16], s_kap[16], s_mkij[256];\n"
        "    vle_solve_body<16u>(tc, pc, omega, kap, mkij, temp, pres, z_feed,\n"
        "        beta_out, x_out, y_out, z_l_out, z_v_out, ferr_out, st, p,\n"
        "        s_tc, s_pc, s_om, s_kap, s_mkij, gid, tid, tgs);\n"
        "}\n"
        "\n"
        "kernel void th_vle_solve_c32(\n"
        "    device const float *tc [[buffer(0)]], device const float *pc [[buffer(1)]],\n"
        "    device const float *omega [[buffer(2)]], device const float *kap [[buffer(3)]],\n"
        "    device const float *mkij [[buffer(4)]], device const float *temp [[buffer(5)]],\n"
        "    device const float *pres [[buffer(6)]], device const float *z_feed [[buffer(7)]],\n"
        "    device float *beta_out [[buffer(8)]], device float *x_out [[buffer(9)]],\n"
        "    device float *y_out [[buffer(10)]], device float *z_l_out [[buffer(11)]],\n"
        "    device float *z_v_out [[buffer(12)]], device float *ferr_out [[buffer(13)]],\n"
        "    device ThStat *st [[buffer(14)]], constant ThVleP &p [[buffer(15)]],\n"
        "    uint gid [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    threadgroup float s_tc[32], s_pc[32], s_om[32], s_kap[32], s_mkij[1024];\n"
        "    vle_solve_body<32u>(tc, pc, omega, kap, mkij, temp, pres, z_feed,\n"
        "        beta_out, x_out, y_out, z_l_out, z_v_out, ferr_out, st, p,\n"
        "        s_tc, s_pc, s_om, s_kap, s_mkij, gid, tid, tgs);\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 2 (NASA-7 / Arrhenius / Troe) & Pillar 3 (Stiff ROS2)
// ---------------------------------------------------------------------------

static NSString *th_metal_source_part2(void)
{
    static const char src[] =
        "\n"
        "// ---------------- Shared NASA-7 & Compact Kinetics ----------------\n"
        "static inline void eval_nasa7_g(device const float *n7, float T,\n"
        "    thread float &cp_r, thread float &h_rt, thread float &s_r,\n"
        "    thread float &g_rt, thread float &dcp_dt_r) {\n"
        "    uint off = (T <= n7[0]) ? 1u : 8u;\n"
        "    float a0 = n7[off + 0u], a1 = n7[off + 1u], a2 = n7[off + 2u];\n"
        "    float a3 = n7[off + 3u], a4 = n7[off + 4u], a5 = n7[off + 5u];\n"
        "    float a6 = n7[off + 6u];\n"
        "    cp_r = fma(fma(fma(fma(a4, T, a3), T, a2), T, a1), T, a0);\n"
        "    h_rt = fma(fma(fma(fma(a4 * 0.2f, T, a3 * 0.25f), T, a2 * 0.333333343f), T, a1 * 0.5f), T, a0) + a5 / T;\n"
        "    s_r = fma(fma(fma(fma(a4 * 0.25f, T, a3 * 0.333333343f), T, a2 * 0.5f), T, a1), T, fma(a0, log(T), a6));\n"
        "    g_rt = h_rt - s_r;\n"
        "    dcp_dt_r = fma(fma(fma(4.0f * a4, T, 3.0f * a3), T, 2.0f * a2), T, a1);\n"
        "}\n"
        "static inline void eval_nasa7_tg(threadgroup const float *n7, float T,\n"
        "    thread float &cp_r, thread float &h_rt, thread float &s_r,\n"
        "    thread float &g_rt, thread float &dcp_dt_r) {\n"
        "    uint off = (T <= n7[0]) ? 1u : 8u;\n"
        "    float a0 = n7[off + 0u], a1 = n7[off + 1u], a2 = n7[off + 2u];\n"
        "    float a3 = n7[off + 3u], a4 = n7[off + 4u], a5 = n7[off + 5u];\n"
        "    float a6 = n7[off + 6u];\n"
        "    cp_r = fma(fma(fma(fma(a4, T, a3), T, a2), T, a1), T, a0);\n"
        "    h_rt = fma(fma(fma(fma(a4 * 0.2f, T, a3 * 0.25f), T, a2 * 0.333333343f), T, a1 * 0.5f), T, a0) + a5 / T;\n"
        "    s_r = fma(fma(fma(fma(a4 * 0.25f, T, a3 * 0.333333343f), T, a2 * 0.5f), T, a1), T, fma(a0, log(T), a6));\n"
        "    g_rt = h_rt - s_r;\n"
        "    dcp_dt_r = fma(fma(fma(4.0f * a4, T, 3.0f * a3), T, 2.0f * a2), T, a1);\n"
        "}\n"
        "static inline float pow_stoich_g(float c, float nu) {\n"
        "    if (nu == 1.0f) return c;\n"
        "    if (nu == 2.0f) return c * c;\n"
        "    if (nu == 3.0f) return c * c * c;\n"
        "    if (c <= 0.0f) return 0.0f;\n"
        "    return exp(nu * log(c));\n"
        "}\n"
        "static inline float eval_rxn_kf_g(ThGpuRxn rc, float T, float lnT,\n"
        "    float M_tb, thread float &dln_kf_dT) {\n"
        "    float ln_kinf = clamp(fma(rc.b, lnT, rc.lnA - rc.Ta / T), -85.0f, 85.0f);\n"
        "    float kinf = exp(ln_kinf);\n"
        "    float dk_inf = rc.b / T + rc.Ta / (T * T);\n"
        "    if (rc.rtype == 0u) { dln_kf_dT = dk_inf; return kinf; }\n"
        "    if (rc.rtype == 1u) { dln_kf_dT = dk_inf; return kinf * M_tb; }\n"
        "    float ln_k0 = clamp(fma(rc.b0, lnT, rc.lnA0 - rc.Ta0 / T), -85.0f, 85.0f);\n"
        "    float k0 = exp(ln_k0);\n"
        "    float dk_0 = rc.b0 / T + rc.Ta0 / (T * T);\n"
        "    float Pr = (kinf > 0.0f) ? ((k0 * M_tb) / kinf) : 0.0f;\n"
        "    float lind = Pr / (1.0f + Pr);\n"
        "    float F = 1.0f;\n"
        "    if (rc.has_troe != 0u && Pr > 0.0f) {\n"
        "        float Fc = (1.0f - rc.a_troe) * exp(-T / rc.T3)\n"
        "                 + rc.a_troe * exp(-T / rc.T1)\n"
        "                 + (rc.T2 > 0.0f ? exp(-rc.T2 / T) : 0.0f);\n"
        "        if (Fc < 1e-30f) Fc = 1e-30f;\n"
        "        float logFc = log(Fc) * INV_LN10_F;\n"
        "        float c = -0.4f - 0.67f * logFc;\n"
        "        float n = 0.75f - 1.27f * logFc;\n"
        "        float logPr = log(Pr > 1e-30f ? Pr : 1e-30f) * INV_LN10_F;\n"
        "        float x = logPr + c;\n"
        "        float den = n - 0.14f * x;\n"
        "        float ratio = (fabs(den) > 1e-6f) ? (x / den) : 0.0f;\n"
        "        F = exp((logFc / (1.0f + ratio * ratio)) * LN10_F);\n"
        "    }\n"
        "    dln_kf_dT = (dk_0 + Pr * dk_inf) / (1.0f + Pr);\n"
        "    return kinf * lind * F;\n"
        "}\n"
        "\n"
        "kernel void th_chem_prep_rxns(\n"
        "    device const float *nasa7 [[buffer(0)]],\n"
        "    device const float *mw [[buffer(1)]],\n"
        "    device const float *nu_fwd [[buffer(2)]],\n"
        "    device const float *nu_rev [[buffer(3)]],\n"
        "    device const float *arrh [[buffer(4)]],\n"
        "    device const uint *rxn_type [[buffer(5)]],\n"
        "    device const float *tb_eff [[buffer(6)]],\n"
        "    device const float *arrh_low [[buffer(7)]],\n"
        "    device const float *troe [[buffer(8)]],\n"
        "    device ThGpuRxn *rxns_out [[buffer(9)]],\n"
        "    device ThStat *st [[buffer(10)]],\n"
        "    constant uint4 &dims [[buffer(11)]],\n"
        "    constant uint4 &flags [[buffer(12)]],\n"
        "    uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    // dims = {K, R, 0, 0}; flags = {has_rt, has_tb, has_alow, has_troe}\n"
        "    const uint K = dims.x, R = dims.y;\n"
        "    uint lf = 0u;\n"
        "    for (uint i = tid; i < K * 15u; i += tgs) {\n"
        "        float v = nasa7[i];\n"
        "        if (!isfinite(v)) lf |= ST_NONFINITE;\n"
        "        else if ((i % 15u) == 0u && !(v > 0.0f)) lf |= ST_RANGE;\n"
        "    }\n"
        "    for (uint k = tid; k < K; k += tgs) {\n"
        "        float w = mw[k];\n"
        "        if (!isfinite(w)) lf |= ST_NONFINITE;\n"
        "        else if (!(w > 0.0f)) lf |= ST_RANGE;\n"
        "    }\n"
        "    for (uint r = tid; r < R; r += tgs) {\n"
        "        uint rt = (flags.x != 0u) ? rxn_type[r] : 0u;\n"
        "        if (rt > 2u) lf |= ST_RANGE;\n"
        "        float A = arrh[r * 3u + 0u], b = arrh[r * 3u + 1u], Ta = arrh[r * 3u + 2u];\n"
        "        if (!isfinite(A) || !isfinite(b) || !isfinite(Ta)) lf |= ST_NONFINITE;\n"
        "        else if (!(A > 0.0f)) lf |= ST_RANGE;\n"
        "        ThGpuRxn rc;\n"
        "        rc.rtype = rt <= 2u ? rt : 0u;\n"
        "        rc.fwd_mask = 0u; rc.rev_mask = 0u; rc.net_mask = 0u;\n"
        "        rc.n_fwd = 0u; rc.n_rev = 0u; rc.n_net = 0u; rc.has_troe = 0u;\n"
        "        rc.lnA = (A > 0.0f && isfinite(A)) ? log(A) : 0.0f;\n"
        "        rc.b = b; rc.Ta = Ta; rc.sum_net_nu = 0.0f;\n"
        "        rc.lnA0 = 0.0f; rc.b0 = 0.0f; rc.Ta0 = 0.0f;\n"
        "        rc.a_troe = 0.0f; rc.T3 = 0.0f; rc.T1 = 0.0f; rc.T2 = 0.0f; rc.pad0 = 0.0f;\n"
        "        rc.fwd_sp = uchar4(0u); rc.rev_sp = uchar4(0u);\n"
        "        rc.fwd_nu = float4(0.0f); rc.rev_nu = float4(0.0f);\n"
        "        rc.pad1[0] = 0u; rc.pad1[1] = 0u;\n"
        "        if (flags.z != 0u) {\n"
        "            float A0 = arrh_low[r * 3u + 0u], b0 = arrh_low[r * 3u + 1u], Ta0 = arrh_low[r * 3u + 2u];\n"
        "            if (!isfinite(A0) || !isfinite(b0) || !isfinite(Ta0)) lf |= ST_NONFINITE;\n"
        "            else if (rt == 2u && !(A0 > 0.0f)) lf |= ST_RANGE;\n"
        "            if (A0 > 0.0f && isfinite(A0)) rc.lnA0 = log(A0);\n"
        "            rc.b0 = b0; rc.Ta0 = Ta0;\n"
        "        } else if (rt == 2u) {\n"
        "            lf |= ST_RANGE;\n"
        "        }\n"
        "        if (flags.w != 0u) {\n"
        "            float at = troe[r * 4u + 0u], t3 = troe[r * 4u + 1u];\n"
        "            float t1 = troe[r * 4u + 2u], t2 = troe[r * 4u + 3u];\n"
        "            if (!isfinite(at) || !isfinite(t3) || !isfinite(t1) || !isfinite(t2)) lf |= ST_NONFINITE;\n"
        "            else if (rt == 2u && (t3 < 0.0f || t1 < 0.0f || t2 < 0.0f)) lf |= ST_RANGE;\n"
        "            if (rt == 2u && t3 > 0.0f && t1 > 0.0f) {\n"
        "                rc.has_troe = 1u; rc.a_troe = at; rc.T3 = t3; rc.T1 = t1; rc.T2 = t2;\n"
        "            }\n"
        "        }\n"
        "        float snet = 0.0f;\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            float nf = nu_fwd[r * K + k], nr = nu_rev[r * K + k];\n"
        "            if (!isfinite(nf) || !isfinite(nr)) lf |= ST_NONFINITE;\n"
        "            else if (nf < 0.0f || nr < 0.0f) lf |= ST_RANGE;\n"
        "            if (flags.y != 0u) {\n"
        "                float te = tb_eff[r * K + k];\n"
        "                if (!isfinite(te)) lf |= ST_NONFINITE;\n"
        "                else if (te < 0.0f) lf |= ST_RANGE;\n"
        "            }\n"
        "            if (nf > 0.0f && isfinite(nf)) {\n"
        "                rc.fwd_mask |= (1u << k);\n"
        "                if (rc.n_fwd < 4u) { rc.fwd_sp[rc.n_fwd] = (uchar)k; rc.fwd_nu[rc.n_fwd] = nf; }\n"
        "                rc.n_fwd++;\n"
        "            }\n"
        "            if (nr > 0.0f && isfinite(nr)) {\n"
        "                rc.rev_mask |= (1u << k);\n"
        "                if (rc.n_rev < 4u) { rc.rev_sp[rc.n_rev] = (uchar)k; rc.rev_nu[rc.n_rev] = nr; }\n"
        "                rc.n_rev++;\n"
        "            }\n"
        "            float dn = nr - nf;\n"
        "            if (dn != 0.0f && isfinite(dn)) {\n"
        "                rc.net_mask |= (1u << k);\n"
        "                rc.n_net++;\n"
        "                snet += dn;\n"
        "            }\n"
        "        }\n"
        "        rc.sum_net_nu = snet;\n"
        "        rxns_out[r] = rc;\n"
        "    }\n"
        "    if (lf != 0u) set_st(st, lf);\n"
        "}\n"
        "\n"
        "// ---------------- Pillar 2: Batched Chemical Production Rates ----------------\n"
        "kernel void th_chem_solve(\n"
        "    device const float *nasa7 [[buffer(0)]],\n"
        "    device const float *mw [[buffer(1)]],\n"
        "    device const float *nu_fwd [[buffer(2)]],\n"
        "    device const float *nu_rev [[buffer(3)]],\n"
        "    device const float *tb_eff [[buffer(4)]],\n"
        "    device const ThGpuRxn *rxns [[buffer(5)]],\n"
        "    device const float *temp [[buffer(6)]],\n"
        "    device const float *pres [[buffer(7)]],\n"
        "    device const float *y_mass [[buffer(8)]],\n"
        "    device float *wdot_out [[buffer(9)]],\n"
        "    device float *cp_out [[buffer(10)]],\n"
        "    device float *h_out [[buffer(11)]],\n"
        "    device float *s_out [[buffer(12)]],\n"
        "    device float *g_out [[buffer(13)]],\n"
        "    device float *qdot_out [[buffer(14)]],\n"
        "    device ThStat *st [[buffer(15)]],\n"
        "    constant ThChemP &p [[buffer(16)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    const uint K = p.K, R = p.R;\n"
        "    threadgroup float s_nasa[32u * 15u];\n"
        "    threadgroup float s_mw[32u];\n"
        "    for (uint i = tid; i < K * 15u; i += tgs) s_nasa[i] = nasa7[i];\n"
        "    for (uint k = tid; k < K; k += tgs) s_mw[k] = mw[k];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint b = p.b_start + gid;\n"
        "    if (b >= p.b_end) return;\n"
        "    float T = temp[b], P = pres[b];\n"
        "    uint rf = 0u;\n"
        "    if (!isfinite(T) || !isfinite(P)) rf |= ST_NONFINITE;\n"
        "    else if (!(T > 0.0f) || !(P > 0.0f)) rf |= ST_RANGE;\n"
        "    float C_mol[32], g_rt[32], wdot[32];\n"
        "    float sum_yw = 0.0f;\n"
        "    uint bk = b * K;\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        float yk = y_mass[bk + k];\n"
        "        if (!isfinite(yk)) rf |= ST_NONFINITE;\n"
        "        else if (yk < 0.0f) rf |= ST_RANGE;\n"
        "        else sum_yw += yk / s_mw[k];\n"
        "    }\n"
        "    if (rf != 0u) { set_st(st, rf); return; }\n"
        "    if (!(sum_yw > 0.0f) || !isfinite(sum_yw)) { set_st(st, ST_RANGE); return; }\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    float lnT = log(T);\n"
        "    float c_tot = P / (RU_F * T);\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        C_mol[k] = c_tot * ((y_mass[bk + k] / s_mw[k]) / sum_yw);\n"
        "        float cp, h, s, g, dcp;\n"
        "        eval_nasa7_tg(s_nasa + k * 15u, T, cp, h, s, g, dcp);\n"
        "        g_rt[k] = g;\n"
        "        if (p.has_cp != 0u) { if (!isfinite(cp)) set_st(st, ST_RANGE); cp_out[bk + k] = cp; }\n"
        "        if (p.has_h != 0u) { if (!isfinite(h)) set_st(st, ST_RANGE); h_out[bk + k] = h; }\n"
        "        if (p.has_s != 0u) { if (!isfinite(s)) set_st(st, ST_RANGE); s_out[bk + k] = s; }\n"
        "        if (p.has_g != 0u) { if (!isfinite(g)) set_st(st, ST_RANGE); g_out[bk + k] = g; }\n"
        "        wdot[k] = 0.0f;\n"
        "    }\n"
        "    float ln_cref = log(p.p_ref / (RU_F * T));\n"
        "    uint br = b * R;\n"
        "    for (uint r = 0u; r < R; r++) {\n"
        "        ThGpuRxn rc = rxns[r];\n"
        "        float M_tb = 1.0f;\n"
        "        if (rc.rtype != 0u) {\n"
        "            M_tb = 0.0f;\n"
        "            if (p.has_tb != 0u) {\n"
        "                for (uint k = 0u; k < K; k++) M_tb = fma(tb_eff[r * K + k], C_mol[k], M_tb);\n"
        "            } else {\n"
        "                for (uint k = 0u; k < K; k++) M_tb += C_mol[k];\n"
        "            }\n"
        "        }\n"
        "        float dummy_dk = 0.0f;\n"
        "        float kf = eval_rxn_kf_g(rc, T, lnT, M_tb, dummy_dk);\n"
        "        float pf = 1.0f, dg = 0.0f;\n"
        "        if (rc.n_fwd <= 4u) {\n"
        "            for (uint i = 0u; i < rc.n_fwd; i++) {\n"
        "                uint sp = rc.fwd_sp[i];\n"
        "                float nu = rc.fwd_nu[i];\n"
        "                pf *= pow_stoich_g(C_mol[sp], nu);\n"
        "                dg = fma(-nu, g_rt[sp], dg);\n"
        "            }\n"
        "        } else {\n"
        "            uint m = rc.fwd_mask;\n"
        "            while (m != 0u) {\n"
        "                uint sp = ctz(m); m &= (m - 1u);\n"
        "                float nu = nu_fwd[r * K + sp];\n"
        "                pf *= pow_stoich_g(C_mol[sp], nu);\n"
        "                dg = fma(-nu, g_rt[sp], dg);\n"
        "            }\n"
        "        }\n"
        "        float pr = 1.0f;\n"
        "        if (rc.n_rev <= 4u) {\n"
        "            for (uint i = 0u; i < rc.n_rev; i++) {\n"
        "                uint sp = rc.rev_sp[i];\n"
        "                float nu = rc.rev_nu[i];\n"
        "                pr *= pow_stoich_g(C_mol[sp], nu);\n"
        "                dg = fma(nu, g_rt[sp], dg);\n"
        "            }\n"
        "        } else {\n"
        "            uint m = rc.rev_mask;\n"
        "            while (m != 0u) {\n"
        "                uint sp = ctz(m); m &= (m - 1u);\n"
        "                float nu = nu_rev[r * K + sp];\n"
        "                pr *= pow_stoich_g(C_mol[sp], nu);\n"
        "                dg = fma(nu, g_rt[sp], dg);\n"
        "            }\n"
        "        }\n"
        "        float ln_ikc = clamp(dg - rc.sum_net_nu * ln_cref, -85.0f, 85.0f);\n"
        "        float qf = kf * pf;\n"
        "        float qb = (kf * exp(ln_ikc)) * pr;\n"
        "        float qr;\n"
        "        if (qf > 0.0f && qb > 0.0f) {\n"
        "            float lr = log(qb / qf);\n"
        "            qr = (fabs(lr) < 1e-2f) ? (-qf * gpu_expm1(lr)) : (qf - qb);\n"
        "        } else {\n"
        "            qr = qf - qb;\n"
        "        }\n"
        "        if (!isfinite(qr)) { set_st(st, ST_RANGE); qr = 0.0f; }\n"
        "        if (p.has_q != 0u) qdot_out[br + r] = qr;\n"
        "        if (rc.n_fwd <= 4u && rc.n_rev <= 4u) {\n"
        "            for (uint i = 0u; i < rc.n_fwd; i++) wdot[rc.fwd_sp[i]] = fma(-rc.fwd_nu[i], qr, wdot[rc.fwd_sp[i]]);\n"
        "            for (uint i = 0u; i < rc.n_rev; i++) wdot[rc.rev_sp[i]] = fma(rc.rev_nu[i], qr, wdot[rc.rev_sp[i]]);\n"
        "        } else {\n"
        "            uint m = rc.net_mask;\n"
        "            while (m != 0u) {\n"
        "                uint sp = ctz(m); m &= (m - 1u);\n"
        "                float dn = nu_rev[r * K + sp] - nu_fwd[r * K + sp];\n"
        "                wdot[sp] = fma(dn, qr, wdot[sp]);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        if (!isfinite(wdot[k])) set_st(st, ST_RANGE);\n"
        "        wdot_out[bk + k] = wdot[k];\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------- Pillar 3: Stiff 0D Implicit Rosenbrock-2 Reactor ----------------\n"
        "// Simdgroup-32 parallel reactor solver: 1 simdgroup (32 threads) per reactor.\n"
        "template<uint KMAX, uint NSG>\n"
        "static inline void reactor_sg_body(\n"
        "    device const float *nasa7, device const float *mw,\n"
        "    device const float *nu_fwd, device const float *nu_rev,\n"
        "    device const float *tb_eff, device const ThGpuRxn *rxns,\n"
        "    device const float *temp_in, device const float *pres_in,\n"
        "    device const float *y_in, device float *temp_out,\n"
        "    device float *pres_out, device float *y_out, device float *h_err_out,\n"
        "    device ThStat *st, constant ThReactP &p,\n"
        "    threadgroup float *s_nasa, threadgroup float *s_mw,\n"
        "    threadgroup float *W_sg, threadgroup float *V_sg,\n"
        "    threadgroup uint *piv_sg, uint tg_id, uint sg_id, uint sgl,\n"
        "    uint tid, uint tgs) {\n"
        "    const uint K = p.K, R = p.R, M = K + 1u;\n"
        "    const uint MSTR = KMAX + 2u;\n"
        "    for (uint i = tid; i < K * 15u; i += tgs) s_nasa[i] = nasa7[i];\n"
        "    for (uint k = tid; k < K; k += tgs) s_mw[k] = mw[k];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint b = p.b_start + tg_id * NSG + sg_id;\n"
        "    if (b >= p.b_end) return;\n"
        "\n"
        "    // Layout inside V_sg (total 16 * MSTR floats per simdgroup):\n"
        "    // [0]: y_st, [1]: y_tmp, [2]: f0, [3]: f1, [4]: k1, [5]: k2\n"
        "    // [6]: C_mol, [7]: g_rt, [8]: h_rt, [9]: cp_s, [10]: dcp_s, [11]: e_s\n"
        "    // [12]: wdot, [13]: dw_dT, [14..15]: chunk rxn staging\n"
        "    threadgroup float *y_st  = V_sg + 0u * MSTR;\n"
        "    threadgroup float *y_tmp = V_sg + 1u * MSTR;\n"
        "    threadgroup float *f0    = V_sg + 2u * MSTR;\n"
        "    threadgroup float *f1    = V_sg + 3u * MSTR;\n"
        "    threadgroup float *k1    = V_sg + 4u * MSTR;\n"
        "    threadgroup float *k2    = V_sg + 5u * MSTR;\n"
        "    threadgroup float *C_mol = V_sg + 6u * MSTR;\n"
        "    threadgroup float *g_rt  = V_sg + 7u * MSTR;\n"
        "    threadgroup float *h_rt  = V_sg + 8u * MSTR;\n"
        "    threadgroup float *cp_s  = V_sg + 9u * MSTR;\n"
        "    threadgroup float *dcp_s = V_sg + 10u * MSTR;\n"
        "    threadgroup float *e_s   = V_sg + 11u * MSTR;\n"
        "    threadgroup float *wdot  = V_sg + 12u * MSTR;\n"
        "    threadgroup float *dw_dT = V_sg + 13u * MSTR;\n"
        "    // 4 * 32 = 128 floats for 32-reaction chunk (qf, qb, dT_f, dT_b)\n"
        "    threadgroup float *rq_qf = V_sg + 14u * MSTR;\n"
        "    threadgroup float *rq_qb = rq_qf + 32u;\n"
        "    threadgroup float *rq_df = rq_qb + 32u;\n"
        "    threadgroup float *rq_db = rq_df + 32u;\n"
        "    threadgroup float *rq_mt = rq_db + 32u;\n"
        "\n"
        "    // Validate inputs across simdgroup\n"
        "    float Tf = temp_in[b], Pf = pres_in[b];\n"
        "    uint rf = 0u;\n"
        "    if (!isfinite(Tf) || !isfinite(Pf)) rf |= ST_NONFINITE;\n"
        "    else if (!(Tf > 0.0f) || !(Pf > 0.0f)) rf |= ST_RANGE;\n"
        "    float ysum_loc = 0.0f;\n"
        "    uint bk = b * K;\n"
        "    for (uint k = sgl; k < K; k += 32u) {\n"
        "        float yk = y_in[bk + k];\n"
        "        if (!isfinite(yk)) rf |= ST_NONFINITE;\n"
        "        else if (yk < 0.0f) rf |= ST_RANGE;\n"
        "        else { y_st[k] = yk; ysum_loc += yk; }\n"
        "    }\n"
        "    rf = simd_or(rf);\n"
        "    float ysum = simd_sum(ysum_loc);\n"
        "    if (rf != 0u) { if (sgl == 0u) set_st(st, rf); return; }\n"
        "    if (!(ysum > 0.0f) || !isfinite(ysum)) { if (sgl == 0u) set_st(st, ST_RANGE); return; }\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "\n"
        "    float sw0_loc = 0.0f, E0_loc = 0.0f;\n"
        "    for (uint k = sgl; k < K; k += 32u) {\n"
        "        float yk = y_st[k] / ysum;\n"
        "        y_st[k] = yk;\n"
        "        sw0_loc += yk / s_mw[k];\n"
        "        float cp, h, s, g, dcp;\n"
        "        eval_nasa7_tg(s_nasa + k * 15u, Tf, cp, h, s, g, dcp);\n"
        "        float RuW = RU_F / s_mw[k];\n"
        "        E0_loc += yk * ((p.const_v != 0u ? (h - 1.0f) : h) * RuW * Tf);\n"
        "    }\n"
        "    if (sgl == 0u) y_st[K] = Tf;\n"
        "    float sw0 = simd_sum(sw0_loc);\n"
        "    float E0 = simd_sum(E0_loc);\n"
        "    float rho0 = Pf / (RU_F * Tf * sw0);\n"
        "    float P_or_rho = (p.const_v != 0u) ? rho0 : Pf;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float h_base = p.dt / (float)p.n_sub;\n"
        "    float h_step = h_base, t_cur = 0.0f;\n"
        "    uint steps_done = 0u;\n"
        "    const uint max_steps = (p.adaptive != 0u) ? (p.n_sub * 16u) : p.n_sub;\n"
        "\n"
        "    while (steps_done < max_steps) {\n"
        "        if (p.adaptive != 0u) {\n"
        "            float rem = p.dt - t_cur;\n"
        "            if (rem <= 1e-7f * p.dt) break;\n"
        "            if (h_step > rem) h_step = rem;\n"
        "        } else {\n"
        "            h_step = h_base;\n"
        "        }\n"
        "\n"
        "        // ---- Stage 1: RHS + Analytical Jacobian at y_st ----\n"
        "        float T = (y_st[K] > 50.0f) ? y_st[K] : 50.0f;\n"
        "        float lnT = log(T);\n"
        "        float sw_loc = 0.0f;\n"
        "        for (uint k = sgl; k < K; k += 32u) {\n"
        "            float yp = y_st[k] > 0.0f ? y_st[k] : 0.0f;\n"
        "            sw_loc += yp / s_mw[k];\n"
        "        }\n"
        "        float sw = simd_sum(sw_loc);\n"
        "        if (!(sw > 1e-30f)) sw = 1e-30f;\n"
        "        float Wbar = 1.0f / sw;\n"
        "        float rho = (p.const_v != 0u) ? P_or_rho : (P_or_rho / (RU_F * T * sw));\n"
        "        float cp_loc = 0.0f, dcp_loc = 0.0f;\n"
        "        for (uint k = sgl; k < K; k += 32u) {\n"
        "            float yp = y_st[k] > 0.0f ? y_st[k] : 0.0f;\n"
        "            C_mol[k] = rho * yp / s_mw[k];\n"
        "            float cp, h, s, g, dcp;\n"
        "            eval_nasa7_tg(s_nasa + k * 15u, T, cp, h, s, g, dcp);\n"
        "            g_rt[k] = g; h_rt[k] = h;\n"
        "            float RuW = RU_F / s_mw[k];\n"
        "            float cps = (p.const_v != 0u ? (cp - 1.0f) : cp) * RuW;\n"
        "            float es  = (p.const_v != 0u ? (h - 1.0f) : h) * RuW * T;\n"
        "            cp_s[k] = cps; e_s[k] = es; dcp_s[k] = dcp * RuW;\n"
        "            cp_loc += yp * cps; dcp_loc += yp * (dcp * RuW);\n"
        "            wdot[k] = 0.0f; dw_dT[k] = 0.0f;\n"
        "            for (uint j = 0u; j < M; j++) W_sg[k * MSTR + j] = 0.0f;\n"
        "        }\n"
        "        float cp_mix = simd_sum(cp_loc);\n"
        "        float dcp_mix = simd_sum(dcp_loc);\n"
        "        if (!(cp_mix > 1.0f)) cp_mix = 1.0f;\n"
        "        float ln_cref = log(p.p_ref / (RU_F * T));\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Evaluate reactions in parallel chunks of 32\n"
        "        for (uint r0 = 0u; r0 < R; r0 += 32u) {\n"
        "            uint r = r0 + sgl;\n"
        "            uint rcnt = (r0 + 32u <= R) ? 32u : (R - r0);\n"
        "            if (r < R) {\n"
        "                ThGpuRxn rc = rxns[r];\n"
        "                float M_tb = 1.0f;\n"
        "                if (rc.rtype != 0u) {\n"
        "                    M_tb = 0.0f;\n"
        "                    if (p.has_tb != 0u) {\n"
        "                        for (uint k = 0u; k < K; k++) M_tb = fma(tb_eff[r * K + k], C_mol[k], M_tb);\n"
        "                    } else {\n"
        "                        for (uint k = 0u; k < K; k++) M_tb += C_mol[k];\n"
        "                    }\n"
        "                }\n"
        "                float dk = 0.0f;\n"
        "                float kf = eval_rxn_kf_g(rc, T, lnT, M_tb, dk);\n"
        "                float pf = 1.0f, pr = 1.0f, dg = 0.0f, dh = 0.0f;\n"
        "                if (rc.n_fwd <= 4u) {\n"
        "                    for (uint i = 0u; i < rc.n_fwd; i++) {\n"
        "                        uint sp = rc.fwd_sp[i]; float nu = rc.fwd_nu[i];\n"
        "                        pf *= pow_stoich_g(C_mol[sp], nu);\n"
        "                        dg = fma(-nu, g_rt[sp], dg); dh = fma(-nu, h_rt[sp], dh);\n"
        "                    }\n"
        "                } else {\n"
        "                    uint m = rc.fwd_mask;\n"
        "                    while (m != 0u) {\n"
        "                        uint sp = ctz(m); m &= (m - 1u);\n"
        "                        float nu = nu_fwd[r * K + sp];\n"
        "                        pf *= pow_stoich_g(C_mol[sp], nu);\n"
        "                        dg = fma(-nu, g_rt[sp], dg); dh = fma(-nu, h_rt[sp], dh);\n"
        "                    }\n"
        "                }\n"
        "                if (rc.n_rev <= 4u) {\n"
        "                    for (uint i = 0u; i < rc.n_rev; i++) {\n"
        "                        uint sp = rc.rev_sp[i]; float nu = rc.rev_nu[i];\n"
        "                        pr *= pow_stoich_g(C_mol[sp], nu);\n"
        "                        dg = fma(nu, g_rt[sp], dg); dh = fma(nu, h_rt[sp], dh);\n"
        "                    }\n"
        "                } else {\n"
        "                    uint m = rc.rev_mask;\n"
        "                    while (m != 0u) {\n"
        "                        uint sp = ctz(m); m &= (m - 1u);\n"
        "                        float nu = nu_rev[r * K + sp];\n"
        "                        pr *= pow_stoich_g(C_mol[sp], nu);\n"
        "                        dg = fma(nu, g_rt[sp], dg); dh = fma(nu, h_rt[sp], dh);\n"
        "                    }\n"
        "                }\n"
        "                float ikc = exp(clamp(dg - rc.sum_net_nu * ln_cref, -85.0f, 85.0f));\n"
        "                float qf = kf * pf, qb = (kf * ikc) * pr;\n"
        "                rq_qf[sgl] = qf; rq_qb[sgl] = qb;\n"
        "                rq_df[sgl] = qf * dk;\n"
        "                rq_db[sgl] = qb * (dk + (-dh + rc.sum_net_nu) / T);\n"
        "                rq_mt[sgl] = M_tb;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            // Each thread k accumulates species k row of wdot, dw_dT, dw_dC (in W_sg)\n"
        "            for (uint k = sgl; k < K; k += 32u) {\n"
        "                uint kbit = 1u << k;\n"
        "                float wk_acc = wdot[k], dt_acc = dw_dT[k];\n"
        "                for (uint ri = 0u; ri < rcnt; ri++) {\n"
        "                    uint rr = r0 + ri;\n"
        "                    ThGpuRxn rc = rxns[rr];\n"
        "                    if ((rc.net_mask & kbit) == 0u) continue;\n"
        "                    float dn = nu_rev[rr * K + k] - nu_fwd[rr * K + k];\n"
        "                    float qf = rq_qf[ri], qb = rq_qb[ri];\n"
        "                    float qr = qf - qb;\n"
        "                    wk_acc = fma(dn, qr, wk_acc);\n"
        "                    dt_acc = fma(dn, rq_df[ri] - rq_db[ri], dt_acc);\n"
        "                    // dw_dC[k][j]\n"
        "                    uint mf = rc.fwd_mask;\n"
        "                    while (mf != 0u) {\n"
        "                        uint spj = ctz(mf); mf &= (mf - 1u);\n"
        "                        float nuj = nu_fwd[rr * K + spj];\n"
        "                        float dqf;\n"
        "                        if (C_mol[spj] > 1e-20f) {\n"
        "                            dqf = qf * (nuj / C_mol[spj]);\n"
        "                        } else {\n"
        "                            float kf_d = 0.0f;\n"
        "                            float kfv = eval_rxn_kf_g(rc, T, lnT, rq_mt[ri], kf_d);\n"
        "                            float prod = kfv * nuj * (nuj > 1.0f ? pow_stoich_g(C_mol[spj], nuj - 1.0f) : 1.0f);\n"
        "                            uint mf2 = rc.fwd_mask & ~(1u << spj);\n"
        "                            while (mf2 != 0u) {\n"
        "                                uint s2 = ctz(mf2); mf2 &= (mf2 - 1u);\n"
        "                                prod *= pow_stoich_g(C_mol[s2], nu_fwd[rr * K + s2]);\n"
        "                            }\n"
        "                            dqf = prod;\n"
        "                        }\n"
        "                        W_sg[k * MSTR + spj] = fma(dn, dqf, W_sg[k * MSTR + spj]);\n"
        "                    }\n"
        "                    uint mr = rc.rev_mask;\n"
        "                    while (mr != 0u) {\n"
        "                        uint spj = ctz(mr); mr &= (mr - 1u);\n"
        "                        float nuj = nu_rev[rr * K + spj];\n"
        "                        float dqb;\n"
        "                        if (C_mol[spj] > 1e-20f) {\n"
        "                            dqb = qb * (nuj / C_mol[spj]);\n"
        "                        } else {\n"
        "                            float kf_d = 0.0f;\n"
        "                            float kfv = eval_rxn_kf_g(rc, T, lnT, rq_mt[ri], kf_d);\n"
        "                            float dg2 = 0.0f;\n"
        "                            uint mn = rc.net_mask;\n"
        "                            while (mn != 0u) {\n"
        "                                uint sn = ctz(mn); mn &= (mn - 1u);\n"
        "                                dg2 = fma(nu_rev[rr * K + sn] - nu_fwd[rr * K + sn], g_rt[sn], dg2);\n"
        "                            }\n"
        "                            float ikc2 = exp(clamp(dg2 - rc.sum_net_nu * ln_cref, -85.0f, 85.0f));\n"
        "                            float prod = (kfv * ikc2) * nuj * (nuj > 1.0f ? pow_stoich_g(C_mol[spj], nuj - 1.0f) : 1.0f);\n"
        "                            uint mr2 = rc.rev_mask & ~(1u << spj);\n"
        "                            while (mr2 != 0u) {\n"
        "                                uint s2 = ctz(mr2); mr2 &= (mr2 - 1u);\n"
        "                                prod *= pow_stoich_g(C_mol[s2], nu_rev[rr * K + s2]);\n"
        "                            }\n"
        "                            dqb = prod;\n"
        "                        }\n"
        "                        W_sg[k * MSTR + spj] = fma(-dn, dqb, W_sg[k * MSTR + spj]);\n"
        "                    }\n"
        "                    if (rc.rtype == 1u && rq_mt[ri] > 1e-20f) {\n"
        "                        float fac = dn * (qr / rq_mt[ri]);\n"
        "                        for (uint j = 0u; j < K; j++) {\n"
        "                            float te = (p.has_tb != 0u) ? tb_eff[rr * K + j] : 1.0f;\n"
        "                            W_sg[k * MSTR + j] = fma(fac, te, W_sg[k * MSTR + j]);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                wdot[k] = wk_acc;\n"
        "                dw_dT[k] = dt_acc;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "\n"
        "        // Assemble f0 and J -> convert in place to W = I - gamma*h*J\n"
        "        float qh_loc = 0.0f;\n"
        "        for (uint k = sgl; k < K; k += 32u) {\n"
        "            float fk = (s_mw[k] * wdot[k]) / rho;\n"
        "            f0[k] = fk;\n"
        "            qh_loc += e_s[k] * fk;\n"
        "        }\n"
        "        float qh = simd_sum(qh_loc);\n"
        "        float f0_T = -qh / cp_mix;\n"
        "        if (sgl == 0u) f0[K] = f0_T;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Convert species rows of W_sg from dw_dC into J_k, then into W_k\n"
        "        float gh = ROS2_GAM * h_step;\n"
        "        for (uint k = sgl; k < K; k += 32u) {\n"
        "            float wk_rho = s_mw[k] / rho;\n"
        "            float fk = f0[k];\n"
        "            float sum_dwC = 0.0f;\n"
        "            if (p.const_v == 0u) {\n"
        "                for (uint m = 0u; m < K; m++) sum_dwC = fma(W_sg[k * MSTR + m], C_mol[m], sum_dwC);\n"
        "            }\n"
        "            for (uint j = 0u; j < K; j++) {\n"
        "                float dwy = W_sg[k * MSTR + j] * (rho / s_mw[j]);\n"
        "                float jkj;\n"
        "                if (p.const_v == 0u) {\n"
        "                    float ww = Wbar / s_mw[j];\n"
        "                    jkj = wk_rho * (dwy - sum_dwC * ww) + fk * ww;\n"
        "                } else {\n"
        "                    jkj = wk_rho * dwy;\n"
        "                }\n"
        "                W_sg[k * MSTR + j] = jkj;\n"
        "            }\n"
        "            float dwt = dw_dT[k];\n"
        "            if (p.const_v == 0u) W_sg[k * MSTR + K] = wk_rho * (dwt - sum_dwC / T) + fk / T;\n"
        "            else W_sg[k * MSTR + K] = wk_rho * dwt;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // Row K of J (computed in parallel across columns j = sgl)\n"
        "        for (uint j = sgl; j < M; j += 32u) {\n"
        "            float sum = 0.0f;\n"
        "            for (uint k = 0u; k < K; k++) sum = fma(e_s[k], W_sg[k * MSTR + j], sum);\n"
        "            float jKj;\n"
        "            if (j < K) {\n"
        "                jKj = (-sum - f0_T * cp_s[j]) / cp_mix;\n"
        "            } else {\n"
        "                float sc = 0.0f;\n"
        "                for (uint k = 0u; k < K; k++) sc = fma(cp_s[k], f0[k], sc);\n"
        "                jKj = (-(sum + sc) - f0_T * dcp_mix) / cp_mix;\n"
        "            }\n"
        "            W_sg[K * MSTR + j] = (j == K ? 1.0f : 0.0f) - gh * jKj;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = sgl; k < K; k += 32u) {\n"
        "            for (uint j = 0u; j < M; j++) {\n"
        "                W_sg[k * MSTR + j] = (k == j ? 1.0f : 0.0f) - gh * W_sg[k * MSTR + j];\n"
        "            }\n"
        "        }\n"
        "        for (uint i = sgl; i < M; i += 32u) piv_sg[i] = i;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Parallel simdgroup partial-pivoted LU of M x M W_sg\n"
        "        bool lu_ok = true;\n"
        "        for (uint col = 0u; col < M; col++) {\n"
        "            float loc_mx = -1.0f;\n"
        "            uint loc_p = col;\n"
        "            for (uint i = col + sgl; i < M; i += 32u) {\n"
        "                float v = fabs(W_sg[i * MSTR + col]);\n"
        "                if (v > loc_mx) { loc_mx = v; loc_p = i; }\n"
        "            }\n"
        "            float g_mx = simd_max(loc_mx);\n"
        "            if (!(g_mx > 1e-30f) || !isfinite(g_mx)) { lu_ok = false; break; }\n"
        "            uint cand = (loc_mx == g_mx) ? loc_p : M;\n"
        "            uint p_row = simd_min(cand);\n"
        "            if (p_row != col) {\n"
        "                if (sgl == 0u) { uint tp = piv_sg[col]; piv_sg[col] = piv_sg[p_row]; piv_sg[p_row] = tp; }\n"
        "                for (uint j = sgl; j < M; j += 32u) {\n"
        "                    float tmp = W_sg[col * MSTR + j];\n"
        "                    W_sg[col * MSTR + j] = W_sg[p_row * MSTR + j];\n"
        "                    W_sg[p_row * MSTR + j] = tmp;\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float akk = W_sg[col * MSTR + col];\n"
        "            for (uint i = col + 1u + sgl; i < M; i += 32u) {\n"
        "                float fac = W_sg[i * MSTR + col] / akk;\n"
        "                W_sg[i * MSTR + col] = fac;\n"
        "                for (uint j = col + 1u; j < M; j++) {\n"
        "                    W_sg[i * MSTR + j] = fma(-fac, W_sg[col * MSTR + j], W_sg[i * MSTR + j]);\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (!lu_ok) { if (sgl == 0u) set_st(st, ST_RANGE); break; }\n"
        "\n"
        "        // Solve W * k1 = f0 (parallel row-update forward/back substitution)\n"
        "        for (uint i = sgl; i < M; i += 32u) k1[i] = f0[piv_sg[i]];\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint col = 0u; col < M; col++) {\n"
        "            float xcol = k1[col];\n"
        "            for (uint i = col + 1u + sgl; i < M; i += 32u) {\n"
        "                k1[i] = fma(-W_sg[i * MSTR + col], xcol, k1[i]);\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint ii = M; ii > 0u; ii--) {\n"
        "            uint col = ii - 1u;\n"
        "            if (sgl == 0u) k1[col] = k1[col] / W_sg[col * MSTR + col];\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float xcol = k1[col];\n"
        "            for (uint i = sgl; i < col; i += 32u) {\n"
        "                k1[i] = fma(-W_sg[i * MSTR + col], xcol, k1[i]);\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "\n"
        "        // ---- Stage 2: RHS at y_tmp = y_st + h * k1 ----\n"
        "        for (uint i = sgl; i < M; i += 32u) y_tmp[i] = fma(h_step, k1[i], y_st[i]);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float T1 = y_tmp[K];\n"
        "        if (!(T1 > 50.0f) || !isfinite(T1)) T1 = 50.0f;\n"
        "        if (T1 > 6000.0f) T1 = 6000.0f;\n"
        "        float lnT1 = log(T1);\n"
        "        float yt_loc = 0.0f;\n"
        "        for (uint k = sgl; k < K; k += 32u) {\n"
        "            float yp = (y_tmp[k] > 0.0f && isfinite(y_tmp[k])) ? y_tmp[k] : 0.0f;\n"
        "            y_tmp[k] = yp; yt_loc += yp;\n"
        "        }\n"
        "        float yt_sum = simd_sum(yt_loc);\n"
        "        float sw1_loc = 0.0f;\n"
        "        for (uint k = sgl; k < K; k += 32u) {\n"
        "            float yp = (yt_sum > 1e-12f) ? (y_tmp[k] / yt_sum) : y_st[k];\n"
        "            y_tmp[k] = yp;\n"
        "            sw1_loc += yp / s_mw[k];\n"
        "        }\n"
        "        float sw1 = simd_sum(sw1_loc);\n"
        "        if (!(sw1 > 1e-30f)) sw1 = 1e-30f;\n"
        "        float rho1 = (p.const_v != 0u) ? P_or_rho : (P_or_rho / (RU_F * T1 * sw1));\n"
        "        float cp1_loc = 0.0f;\n"
        "        for (uint k = sgl; k < K; k += 32u) {\n"
        "            float yp = y_tmp[k];\n"
        "            C_mol[k] = rho1 * yp / s_mw[k];\n"
        "            float cp, h, s, g, dcp;\n"
        "            eval_nasa7_tg(s_nasa + k * 15u, T1, cp, h, s, g, dcp);\n"
        "            g_rt[k] = g;\n"
        "            float RuW = RU_F / s_mw[k];\n"
        "            cp_s[k] = (p.const_v != 0u ? (cp - 1.0f) : cp) * RuW;\n"
        "            e_s[k] = (p.const_v != 0u ? (h - 1.0f) : h) * RuW * T1;\n"
        "            cp1_loc += yp * cp_s[k];\n"
        "            wdot[k] = 0.0f;\n"
        "        }\n"
        "        float cp1_mix = simd_sum(cp1_loc);\n"
        "        if (!(cp1_mix > 1.0f)) cp1_mix = 1.0f;\n"
        "        float ln_cref1 = log(p.p_ref / (RU_F * T1));\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        for (uint r0 = 0u; r0 < R; r0 += 32u) {\n"
        "            uint r = r0 + sgl;\n"
        "            uint rcnt = (r0 + 32u <= R) ? 32u : (R - r0);\n"
        "            if (r < R) {\n"
        "                ThGpuRxn rc = rxns[r];\n"
        "                float M_tb = 1.0f;\n"
        "                if (rc.rtype != 0u) {\n"
        "                    M_tb = 0.0f;\n"
        "                    if (p.has_tb != 0u) {\n"
        "                        for (uint k = 0u; k < K; k++) M_tb = fma(tb_eff[r * K + k], C_mol[k], M_tb);\n"
        "                    } else {\n"
        "                        for (uint k = 0u; k < K; k++) M_tb += C_mol[k];\n"
        "                    }\n"
        "                }\n"
        "                float dk = 0.0f;\n"
        "                float kf = eval_rxn_kf_g(rc, T1, lnT1, M_tb, dk);\n"
        "                float pf = 1.0f, pr = 1.0f, dg = 0.0f;\n"
        "                if (rc.n_fwd <= 4u) {\n"
        "                    for (uint i = 0u; i < rc.n_fwd; i++) {\n"
        "                        uint sp = rc.fwd_sp[i]; float nu = rc.fwd_nu[i];\n"
        "                        pf *= pow_stoich_g(C_mol[sp], nu); dg = fma(-nu, g_rt[sp], dg);\n"
        "                    }\n"
        "                } else {\n"
        "                    uint m = rc.fwd_mask;\n"
        "                    while (m != 0u) {\n"
        "                        uint sp = ctz(m); m &= (m - 1u);\n"
        "                        float nu = nu_fwd[r * K + sp];\n"
        "                        pf *= pow_stoich_g(C_mol[sp], nu); dg = fma(-nu, g_rt[sp], dg);\n"
        "                    }\n"
        "                }\n"
        "                if (rc.n_rev <= 4u) {\n"
        "                    for (uint i = 0u; i < rc.n_rev; i++) {\n"
        "                        uint sp = rc.rev_sp[i]; float nu = rc.rev_nu[i];\n"
        "                        pr *= pow_stoich_g(C_mol[sp], nu); dg = fma(nu, g_rt[sp], dg);\n"
        "                    }\n"
        "                } else {\n"
        "                    uint m = rc.rev_mask;\n"
        "                    while (m != 0u) {\n"
        "                        uint sp = ctz(m); m &= (m - 1u);\n"
        "                        float nu = nu_rev[r * K + sp];\n"
        "                        pr *= pow_stoich_g(C_mol[sp], nu); dg = fma(nu, g_rt[sp], dg);\n"
        "                    }\n"
        "                }\n"
        "                float ikc = exp(clamp(dg - rc.sum_net_nu * ln_cref1, -85.0f, 85.0f));\n"
        "                rq_qf[sgl] = kf * pf - (kf * ikc) * pr;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint k = sgl; k < K; k += 32u) {\n"
        "                uint kbit = 1u << k;\n"
        "                float acc = wdot[k];\n"
        "                for (uint ri = 0u; ri < rcnt; ri++) {\n"
        "                    uint rr = r0 + ri;\n"
        "                    if ((rxns[rr].net_mask & kbit) == 0u) continue;\n"
        "                    float dn = nu_rev[rr * K + k] - nu_fwd[rr * K + k];\n"
        "                    acc = fma(dn, rq_qf[ri], acc);\n"
        "                }\n"
        "                wdot[k] = acc;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "\n"
        "        float qh1_loc = 0.0f;\n"
        "        for (uint k = sgl; k < K; k += 32u) {\n"
        "            float fk = (s_mw[k] * wdot[k]) / rho1;\n"
        "            f1[k] = fk - 2.0f * k1[k];\n"
        "            qh1_loc += e_s[k] * fk;\n"
        "        }\n"
        "        float qh1 = simd_sum(qh1_loc);\n"
        "        if (sgl == 0u) f1[K] = (-qh1 / cp1_mix) - 2.0f * k1[K];\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Solve W * k2 = f1 - 2 * k1\n"
        "        for (uint i = sgl; i < M; i += 32u) k2[i] = f1[piv_sg[i]];\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint col = 0u; col < M; col++) {\n"
        "            float xcol = k2[col];\n"
        "            for (uint i = col + 1u + sgl; i < M; i += 32u) {\n"
        "                k2[i] = fma(-W_sg[i * MSTR + col], xcol, k2[i]);\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint ii = M; ii > 0u; ii--) {\n"
        "            uint col = ii - 1u;\n"
        "            if (sgl == 0u) k2[col] = k2[col] / W_sg[col * MSTR + col];\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float xcol = k2[col];\n"
        "            for (uint i = sgl; i < col; i += 32u) {\n"
        "                k2[i] = fma(-W_sg[i * MSTR + col], xcol, k2[i]);\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "\n"
        "        float dT_step = h_step * (1.5f * k1[K] + 0.5f * k2[K]);\n"
        "        float min_y_loc = 1.0f;\n"
        "        for (uint k = sgl; k < K; k += 32u) {\n"
        "            float yn = y_st[k] + h_step * (1.5f * k1[k] + 0.5f * k2[k]);\n"
        "            if (yn < min_y_loc) min_y_loc = yn;\n"
        "        }\n"
        "        float min_y = simd_min(min_y_loc);\n"
        "        if (p.adaptive != 0u && steps_done + 1u < max_steps &&\n"
        "            (fabs(dT_step) > 80.0f || min_y < -1e-6f || y_st[K] + dT_step < 100.0f) &&\n"
        "            h_step > 1e-6f * h_base) {\n"
        "            h_step *= 0.5f;\n"
        "            continue;\n"
        "        }\n"
        "\n"
        "        float yns_loc = 0.0f;\n"
        "        for (uint k = sgl; k < K; k += 32u) {\n"
        "            float yn = y_st[k] + h_step * (1.5f * k1[k] + 0.5f * k2[k]);\n"
        "            if (yn < 0.0f) yn = 0.0f;\n"
        "            y_st[k] = yn;\n"
        "            yns_loc += yn;\n"
        "        }\n"
        "        float yns = simd_sum(yns_loc);\n"
        "        if (yns > 1e-30f) {\n"
        "            for (uint k = sgl; k < K; k += 32u) y_st[k] = y_st[k] / yns;\n"
        "        }\n"
        "        float T_new = y_st[K] + dT_step;\n"
        "        if (!(T_new > 50.0f) || !isfinite(T_new)) T_new = 50.0f;\n"
        "        if (T_new > 6000.0f) T_new = 6000.0f;\n"
        "        if (sgl == 0u) y_st[K] = T_new;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // 3-iter First-Law enthalpy / internal-energy Newton polish on T\n"
        "        for (int it = 0; it < 3; it++) {\n"
        "            float Tc = y_st[K];\n"
        "            float Ec_loc = 0.0f, cpc_loc = 0.0f;\n"
        "            for (uint k = sgl; k < K; k += 32u) {\n"
        "                float cp, h, s, g, dcp;\n"
        "                eval_nasa7_tg(s_nasa + k * 15u, Tc, cp, h, s, g, dcp);\n"
        "                float RuW = RU_F / s_mw[k];\n"
        "                Ec_loc  += y_st[k] * ((p.const_v != 0u ? (h - 1.0f) : h) * RuW * Tc);\n"
        "                cpc_loc += y_st[k] * ((p.const_v != 0u ? (cp - 1.0f) : cp) * RuW);\n"
        "            }\n"
        "            float Ec = simd_sum(Ec_loc), cpc = simd_sum(cpc_loc);\n"
        "            if (!(cpc > 1.0f)) break;\n"
        "            float dT = clamp((E0 - Ec) / cpc, -400.0f, 400.0f);\n"
        "            float Tn = Tc + dT;\n"
        "            if (Tn < 50.0f) Tn = 50.0f;\n"
        "            if (sgl == 0u) y_st[K] = Tn;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (fabs(dT) < 1e-6f * Tn) break;\n"
        "        }\n"
        "\n"
        "        t_cur += h_step;\n"
        "        steps_done++;\n"
        "        if (p.adaptive != 0u && fabs(dT_step) < 30.0f && h_step < h_base) {\n"
        "            h_step = fmin(h_step * 1.5f, h_base);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Final energy check and outputs\n"
        "    float Tf_fin = y_st[K];\n"
        "    float Ef_loc = 0.0f, swf_loc = 0.0f;\n"
        "    uint out_rf = 0u;\n"
        "    for (uint k = sgl; k < K; k += 32u) {\n"
        "        float yk = y_st[k];\n"
        "        if (!isfinite(yk)) out_rf |= ST_RANGE;\n"
        "        y_out[bk + k] = yk;\n"
        "        swf_loc += yk / s_mw[k];\n"
        "        float cp, h, s, g, dcp;\n"
        "        eval_nasa7_tg(s_nasa + k * 15u, Tf_fin, cp, h, s, g, dcp);\n"
        "        float RuW = RU_F / s_mw[k];\n"
        "        Ef_loc += yk * ((p.const_v != 0u ? (h - 1.0f) : h) * RuW * Tf_fin);\n"
        "    }\n"
        "    float Ef = simd_sum(Ef_loc), swf = simd_sum(swf_loc);\n"
        "    out_rf = simd_or(out_rf);\n"
        "    if (sgl == 0u) {\n"
        "        float P_fin = (p.const_v != 0u) ? (rho0 * RU_F * Tf_fin * swf) : Pf;\n"
        "        float herr = fabs(Ef - E0) / (fabs(E0) + 1e3f);\n"
        "        if (!isfinite(Tf_fin) || !isfinite(P_fin) || (p.has_herr != 0u && !isfinite(herr))) out_rf |= ST_RANGE;\n"
        "        if (out_rf != 0u) set_st(st, out_rf);\n"
        "        max_it(st, steps_done);\n"
        "        temp_out[b] = Tf_fin;\n"
        "        if (p.has_pout != 0u) pres_out[b] = P_fin;\n"
        "        if (p.has_herr != 0u) h_err_out[b] = herr;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void th_reactor_sg16(\n"
        "    device const float *nasa7 [[buffer(0)]], device const float *mw [[buffer(1)]],\n"
        "    device const float *nu_fwd [[buffer(2)]], device const float *nu_rev [[buffer(3)]],\n"
        "    device const float *tb_eff [[buffer(4)]], device const ThGpuRxn *rxns [[buffer(5)]],\n"
        "    device const float *temp_in [[buffer(6)]], device const float *pres_in [[buffer(7)]],\n"
        "    device const float *y_in [[buffer(8)]], device float *temp_out [[buffer(9)]],\n"
        "    device float *pres_out [[buffer(10)]], device float *y_out [[buffer(11)]],\n"
        "    device float *h_err_out [[buffer(12)]], device ThStat *st [[buffer(13)]],\n"
        "    constant ThReactP &p [[buffer(14)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    threadgroup float s_nasa[16u * 15u], s_mw[16u];\n"
        "    threadgroup float W_all[4u * 17u * 18u];\n"
        "    threadgroup float V_all[4u * (14u * 18u + 160u)];\n"
        "    threadgroup uint piv_all[4u * 18u];\n"
        "    reactor_sg_body<16u, 4u>(nasa7, mw, nu_fwd, nu_rev, tb_eff, rxns,\n"
        "        temp_in, pres_in, y_in, temp_out, pres_out, y_out, h_err_out, st, p,\n"
        "        s_nasa, s_mw, W_all + sg_id * (17u * 18u),\n"
        "        V_all + sg_id * (14u * 18u + 160u), piv_all + sg_id * 18u,\n"
        "        tg_id, sg_id, sgl, tid, tgs);\n"
        "}\n"
        "\n"
        "kernel void th_reactor_sg32(\n"
        "    device const float *nasa7 [[buffer(0)]], device const float *mw [[buffer(1)]],\n"
        "    device const float *nu_fwd [[buffer(2)]], device const float *nu_rev [[buffer(3)]],\n"
        "    device const float *tb_eff [[buffer(4)]], device const ThGpuRxn *rxns [[buffer(5)]],\n"
        "    device const float *temp_in [[buffer(6)]], device const float *pres_in [[buffer(7)]],\n"
        "    device const float *y_in [[buffer(8)]], device float *temp_out [[buffer(9)]],\n"
        "    device float *pres_out [[buffer(10)]], device float *y_out [[buffer(11)]],\n"
        "    device float *h_err_out [[buffer(12)]], device ThStat *st [[buffer(13)]],\n"
        "    constant ThReactP &p [[buffer(14)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    threadgroup float s_nasa[32u * 15u], s_mw[32u];\n"
        "    threadgroup float W_all[33u * 34u];\n"
        "    threadgroup float V_all[14u * 34u + 160u];\n"
        "    threadgroup uint piv_all[34u];\n"
        "    reactor_sg_body<32u, 1u>(nasa7, mw, nu_fwd, nu_rev, tb_eff, rxns,\n"
        "        temp_in, pres_in, y_in, temp_out, pres_out, y_out, h_err_out, st, p,\n"
        "        s_nasa, s_mw, W_all, V_all, piv_all, tg_id, sg_id, sgl, tid, tgs);\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// MSL Part 3: Pillar 4 (Transport), Pillar 5 (Gibbs CEA), Pillar 6 (Radiosity)
//             and Status-First Summary Reduction
// ---------------------------------------------------------------------------

static NSString *th_metal_source_part3(void)
{
    static const char src[] =
        "\n"
        "// ---------------- Pillar 4: Chapman-Enskog Gas Transport ----------------\n"
        "static inline float omega22_g(float Ts) {\n"
        "    if (Ts < 1e-6f) Ts = 1e-6f;\n"
        "    float p = exp(-0.14874f * log(Ts));\n"
        "    float e1 = (Ts < 100.0f) ? exp(-0.77320f * Ts) : 0.0f;\n"
        "    float e2 = (Ts < 35.0f)  ? exp(-2.43787f * Ts) : 0.0f;\n"
        "    return fma(1.16145f, p, fma(0.52487f, e1, 2.16178f * e2));\n"
        "}\n"
        "static inline float omega11_g(float Ts) {\n"
        "    if (Ts < 1e-6f) Ts = 1e-6f;\n"
        "    float p = exp(-0.15610f * log(Ts));\n"
        "    float e1 = (Ts < 160.0f) ? exp(-0.47635f * Ts) : 0.0f;\n"
        "    float e2 = (Ts < 55.0f)  ? exp(-1.52996f * Ts) : 0.0f;\n"
        "    float e3 = (Ts < 22.0f)  ? exp(-3.89411f * Ts) : 0.0f;\n"
        "    return fma(1.06036f, p, fma(0.19300f, e1, fma(1.03587f, e2, 1.76474f * e3)));\n"
        "}\n"
        "\n"
        "kernel void th_trans_prep(\n"
        "    device const float *mw [[buffer(0)]],\n"
        "    device const float *sigma [[buffer(1)]],\n"
        "    device const float *eps_kb [[buffer(2)]],\n"
        "    device const float *cp_over_r [[buffer(3)]],\n"
        "    device float *sp_tbl [[buffer(4)]],\n"
        "    device float *pr_tbl [[buffer(5)]],\n"
        "    device ThStat *st [[buffer(6)]],\n"
        "    constant ThTransP &p [[buffer(7)]],\n"
        "    uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    // sp_tbl: [3*K] = {inv_eps, mu_pref, lam_fac}\n"
        "    // pr_tbl: [4*K*K] = {inv_eps_pair, d_pref_pair, w_phi_fac, w_ratio_q}\n"
        "    const uint K = p.K, KK = K * K;\n"
        "    uint lf = 0u;\n"
        "    for (uint j = tid; j < K; j += tgs) {\n"
        "        float wj = mw[j], sj = sigma[j], ej = eps_kb[j];\n"
        "        float cpr = (p.has_cpr != 0u) ? cp_over_r[j] : 2.5f;\n"
        "        if (!isfinite(wj) || !isfinite(sj) || !isfinite(ej) || !isfinite(cpr)) {\n"
        "            lf |= ST_NONFINITE;\n"
        "        } else if (!(wj > 0.0f) || !(sj > 0.0f) || !(ej > 0.0f) || cpr < 1.5f) {\n"
        "            lf |= ST_RANGE;\n"
        "        } else {\n"
        "            sp_tbl[0u * K + j] = 1.0f / ej;\n"
        "            sp_tbl[1u * K + j] = (C_MU_F * sqrt(wj)) / (sj * sj);\n"
        "            sp_tbl[2u * K + j] = (RU_F / wj) * fma(1.32f, cpr, 0.45f);\n"
        "        }\n"
        "    }\n"
        "    for (uint idx = tid; idx < KK; idx += tgs) {\n"
        "        uint j = idx / K, k = idx % K;\n"
        "        float wj = mw[j], sj = sigma[j], ej = eps_kb[j];\n"
        "        float wk = mw[k], sk = sigma[k], ek = eps_kb[k];\n"
        "        if (isfinite(wj) && isfinite(wk) && isfinite(sj) && isfinite(sk) &&\n"
        "            isfinite(ej) && isfinite(ek) && wj > 0.0f && wk > 0.0f &&\n"
        "            sj > 0.0f && sk > 0.0f && ej > 0.0f && ek > 0.0f) {\n"
        "            float sjk = 0.5f * (sj + sk);\n"
        "            float ejk = sqrt(ej) * sqrt(ek);\n"
        "            float wjk = (2.0f * wj * wk) / (wj + wk);\n"
        "            pr_tbl[0u * KK + idx] = 1.0f / ejk;\n"
        "            pr_tbl[1u * KK + idx] = C_D_F / (sjk * sjk * sqrt(wjk));\n"
        "            pr_tbl[2u * KK + idx] = 0.35355339f / sqrt(1.0f + wj / wk);\n"
        "            pr_tbl[3u * KK + idx] = sqrt(sqrt(wk / wj));\n"
        "        }\n"
        "    }\n"
        "    if (lf != 0u) set_st(st, lf);\n"
        "}\n"
        "\n"
        "template<uint KMAX>\n"
        "static inline void trans_solve_body(\n"
        "    device const float *mw, device const float *sp_tbl, device const float *pr_tbl,\n"
        "    device const float *temp, device const float *pres, device const float *x_mole,\n"
        "    device const float *grad_x, device float *mu_out, device float *lam_out,\n"
        "    device float *dkm_out, device float *dij_out, device float *flux_out,\n"
        "    device ThStat *st, constant ThTransP &p,\n"
        "    threadgroup float *s_mw, threadgroup float *s_sp, threadgroup float *s_pr,\n"
        "    uint gid, uint tid, uint tgs) {\n"
        "    const uint K = p.K, KK = K * K;\n"
        "    for (uint i = tid; i < K; i += tgs) s_mw[i] = mw[i];\n"
        "    for (uint i = tid; i < 3u * K; i += tgs) s_sp[i] = sp_tbl[i];\n"
        "    for (uint i = tid; i < 4u * KK; i += tgs) s_pr[i] = pr_tbl[i];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint b = p.b_start + gid;\n"
        "    if (b >= p.b_end) return;\n"
        "    float T = temp[b], P = pres[b];\n"
        "    uint rf = 0u;\n"
        "    if (!isfinite(T) || !isfinite(P)) rf |= ST_NONFINITE;\n"
        "    else if (!(T > 0.0f) || !(P > 0.0f)) rf |= ST_RANGE;\n"
        "    float X[KMAX], Y[KMAX], gx[KMAX];\n"
        "    float xsum = 0.0f;\n"
        "    uint bk = b * K;\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        float xk = x_mole[bk + k];\n"
        "        if (!isfinite(xk)) rf |= ST_NONFINITE;\n"
        "        else if (xk < 0.0f) rf |= ST_RANGE;\n"
        "        else { X[k] = xk; xsum += xk; }\n"
        "        if (p.has_gx != 0u) {\n"
        "            float gk = grad_x[bk + k];\n"
        "            if (!isfinite(gk)) rf |= ST_NONFINITE;\n"
        "            gx[k] = gk;\n"
        "        }\n"
        "    }\n"
        "    if (rf != 0u) { set_st(st, rf); return; }\n"
        "    if (!(xsum > 0.0f) || !isfinite(xsum)) { set_st(st, ST_RANGE); return; }\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    float Wbar = 0.0f;\n"
        "    for (uint k = 0u; k < K; k++) { X[k] = X[k] / xsum; Wbar = fma(X[k], s_mw[k], Wbar); }\n"
        "    for (uint k = 0u; k < K; k++) Y[k] = (X[k] * s_mw[k]) / Wbar;\n"
        "    float sqrtT = sqrt(T);\n"
        "    float T32_P = (T * sqrtT) / P;\n"
        "    float mu_k[KMAX], smu[KMAX], lam_k[KMAX];\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        float om22 = omega22_g(T * s_sp[0u * K + k]);\n"
        "        float mk = (s_sp[1u * K + k] * sqrtT) / om22;\n"
        "        mu_k[k] = mk; smu[k] = sqrt(mk);\n"
        "        lam_k[k] = mk * s_sp[2u * K + k];\n"
        "    }\n"
        "    float mu_mix = 0.0f, lam_mix = 0.0f, s_lin = 0.0f, s_inv = 0.0f;\n"
        "    for (uint j = 0u; j < K; j++) {\n"
        "        float denom = 0.0f;\n"
        "        uint r0 = j * K;\n"
        "        float smj = smu[j];\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            float t = 1.0f + (smj / smu[k]) * s_pr[3u * KK + r0 + k];\n"
        "            denom = fma(X[k], s_pr[2u * KK + r0 + k] * t * t, denom);\n"
        "        }\n"
        "        if (X[j] > 0.0f && denom > 0.0f) {\n"
        "            float wj = X[j] / denom;\n"
        "            mu_mix = fma(wj, mu_k[j], mu_mix);\n"
        "            if (p.wassiljewa != 0u) lam_mix = fma(wj, lam_k[j], lam_mix);\n"
        "        }\n"
        "        if (p.wassiljewa == 0u) {\n"
        "            s_lin = fma(X[j], lam_k[j], s_lin);\n"
        "            s_inv += X[j] / lam_k[j];\n"
        "        }\n"
        "    }\n"
        "    if (p.wassiljewa == 0u) lam_mix = 0.5f * (s_lin + 1.0f / s_inv);\n"
        "    // Upper-triangle symmetric binary diffusion D_jk = D_kj\n"
        "    float d_diag[KMAX], den_km[KMAX], num_km[KMAX];\n"
        "    for (uint k = 0u; k < K; k++) { den_km[k] = 0.0f; num_km[k] = 0.0f; d_diag[k] = 1.0f; }\n"
        "    uint bkk = b * KK;\n"
        "    uint out_rf = 0u;\n"
        "    for (uint j = 0u; j < K; j++) {\n"
        "        for (uint k = j; k < K; k++) {\n"
        "            uint idx = j * K + k;\n"
        "            float om11 = omega11_g(T * s_pr[0u * KK + idx]);\n"
        "            float djk = (s_pr[1u * KK + idx] * T32_P) / om11;\n"
        "            if (!isfinite(djk) || !(djk > 0.0f)) out_rf |= ST_RANGE;\n"
        "            if (p.has_dij != 0u) {\n"
        "                dij_out[bkk + idx] = djk;\n"
        "                dij_out[bkk + k * K + j] = djk;\n"
        "            }\n"
        "            if (j == k) {\n"
        "                d_diag[j] = djk;\n"
        "            } else {\n"
        "                num_km[j] = fma(X[k], s_mw[k], num_km[j]);\n"
        "                den_km[j] += X[k] / djk;\n"
        "                num_km[k] = fma(X[j], s_mw[j], num_km[k]);\n"
        "                den_km[k] += X[j] / djk;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float dkm[KMAX];\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        float v = (den_km[k] > 0.0f && num_km[k] > 0.0f) ? (num_km[k] / (Wbar * den_km[k])) : d_diag[k];\n"
        "        if (!isfinite(v) || !(v > 0.0f)) out_rf |= ST_RANGE;\n"
        "        dkm[k] = v; dkm_out[bk + k] = v;\n"
        "    }\n"
        "    if (p.has_flux != 0u && p.has_gx != 0u) {\n"
        "        float rho = (P * Wbar) / (RU_F * T);\n"
        "        float jraw[KMAX], jsum = 0.0f;\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            jraw[k] = -rho * (s_mw[k] / Wbar) * dkm[k] * gx[k];\n"
        "            jsum += jraw[k];\n"
        "        }\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            float fk = fma(-Y[k], jsum, jraw[k]);\n"
        "            if (!isfinite(fk)) out_rf |= ST_RANGE;\n"
        "            flux_out[bk + k] = fk;\n"
        "        }\n"
        "    }\n"
        "    if (!isfinite(mu_mix) || !isfinite(lam_mix) || !(mu_mix > 0.0f) || !(lam_mix > 0.0f)) {\n"
        "        out_rf |= ST_RANGE;\n"
        "    }\n"
        "    if (out_rf != 0u) set_st(st, out_rf);\n"
        "    mu_out[b] = mu_mix;\n"
        "    lam_out[b] = lam_mix;\n"
        "}\n"
        "\n"
        "kernel void th_trans_solve_k16(\n"
        "    device const float *mw [[buffer(0)]], device const float *sp_tbl [[buffer(1)]],\n"
        "    device const float *pr_tbl [[buffer(2)]], device const float *temp [[buffer(3)]],\n"
        "    device const float *pres [[buffer(4)]], device const float *x_mole [[buffer(5)]],\n"
        "    device const float *grad_x [[buffer(6)]], device float *mu_out [[buffer(7)]],\n"
        "    device float *lam_out [[buffer(8)]], device float *dkm_out [[buffer(9)]],\n"
        "    device float *dij_out [[buffer(10)]], device float *flux_out [[buffer(11)]],\n"
        "    device ThStat *st [[buffer(12)]], constant ThTransP &p [[buffer(13)]],\n"
        "    uint gid [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    threadgroup float s_mw[16], s_sp[48], s_pr[4u * 256u];\n"
        "    trans_solve_body<16u>(mw, sp_tbl, pr_tbl, temp, pres, x_mole, grad_x,\n"
        "        mu_out, lam_out, dkm_out, dij_out, flux_out, st, p,\n"
        "        s_mw, s_sp, s_pr, gid, tid, tgs);\n"
        "}\n"
        "kernel void th_trans_solve_k32(\n"
        "    device const float *mw [[buffer(0)]], device const float *sp_tbl [[buffer(1)]],\n"
        "    device const float *pr_tbl [[buffer(2)]], device const float *temp [[buffer(3)]],\n"
        "    device const float *pres [[buffer(4)]], device const float *x_mole [[buffer(5)]],\n"
        "    device const float *grad_x [[buffer(6)]], device float *mu_out [[buffer(7)]],\n"
        "    device float *lam_out [[buffer(8)]], device float *dkm_out [[buffer(9)]],\n"
        "    device float *dij_out [[buffer(10)]], device float *flux_out [[buffer(11)]],\n"
        "    device ThStat *st [[buffer(12)]], constant ThTransP &p [[buffer(13)]],\n"
        "    uint gid [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    threadgroup float s_mw[32], s_sp[96], s_pr[4u * 1024u];\n"
        "    trans_solve_body<32u>(mw, sp_tbl, pr_tbl, temp, pres, x_mole, grad_x,\n"
        "        mu_out, lam_out, dkm_out, dij_out, flux_out, st, p,\n"
        "        s_mw, s_sp, s_pr, gid, tid, tgs);\n"
        "}\n"
        "\n"
        "// ---------------- Pillar 5: NASA CEA Element-Potential Gibbs Equilibrium ----------------\n"
        "kernel void th_gibbs_prep(\n"
        "    device const float *nasa7 [[buffer(0)]],\n"
        "    device const float *elem_mat [[buffer(1)]],\n"
        "    device ThStat *st [[buffer(2)]],\n"
        "    constant ThGibbsP &p [[buffer(3)]],\n"
        "    uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    uint lf = 0u;\n"
        "    for (uint i = tid; i < p.K * 15u; i += tgs) {\n"
        "        float v = nasa7[i];\n"
        "        if (!isfinite(v)) lf |= ST_NONFINITE;\n"
        "        else if ((i % 15u) == 0u && !(v > 0.0f)) lf |= ST_RANGE;\n"
        "    }\n"
        "    for (uint i = tid; i < p.E * p.K; i += tgs) {\n"
        "        float a = elem_mat[i];\n"
        "        if (!isfinite(a)) lf |= ST_NONFINITE;\n"
        "        else if (a < 0.0f) lf |= ST_RANGE;\n"
        "    }\n"
        "    if (lf != 0u) set_st(st, lf);\n"
        "}\n"
        "\n"
        "template<uint MMAX>\n"
        "static inline bool lu_solve_df2(uint M, thread df2 *A, thread df2 *rhs, thread df2 *sol) {\n"
        "    uint piv[MMAX];\n"
        "    for (uint i = 0u; i < M; i++) piv[i] = i;\n"
        "    for (uint k = 0u; k < M; k++) {\n"
        "        uint p = k;\n"
        "        float mx = fabs(A[k * M + k].hi);\n"
        "        for (uint i = k + 1u; i < M; i++) {\n"
        "            float v = fabs(A[i * M + k].hi);\n"
        "            if (v > mx) { mx = v; p = i; }\n"
        "        }\n"
        "        if (!(mx > 1e-30f) || !isfinite(mx)) return false;\n"
        "        if (p != k) {\n"
        "            uint tp = piv[k]; piv[k] = piv[p]; piv[p] = tp;\n"
        "            for (uint j = 0u; j < M; j++) {\n"
        "                df2 tmp = A[k * M + j]; A[k * M + j] = A[p * M + j]; A[p * M + j] = tmp;\n"
        "            }\n"
        "        }\n"
        "        df2 akk = A[k * M + k];\n"
        "        for (uint i = k + 1u; i < M; i++) {\n"
        "            df2 fac = df_div(A[i * M + k], akk);\n"
        "            A[i * M + k] = fac;\n"
        "            for (uint j = k + 1u; j < M; j++) {\n"
        "                A[i * M + j] = df_sub(A[i * M + j], df_mul(fac, A[k * M + j]));\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint i = 0u; i < M; i++) {\n"
        "        df2 sum = rhs[piv[i]];\n"
        "        for (uint j = 0u; j < i; j++) sum = df_sub(sum, df_mul(A[i * M + j], sol[j]));\n"
        "        sol[i] = sum;\n"
        "    }\n"
        "    for (uint ii = M; ii > 0u; ii--) {\n"
        "        uint i = ii - 1u;\n"
        "        df2 sum = sol[i];\n"
        "        for (uint j = i + 1u; j < M; j++) sum = df_sub(sum, df_mul(A[i * M + j], sol[j]));\n"
        "        sol[i] = df_div(sum, A[i * M + i]);\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "template<uint KMAX, uint EMAX>\n"
        "static inline void gibbs_solve_body(\n"
        "    device const float *nasa7, device const float *elem_mat,\n"
        "    device const float *temp_in, device const float *pres,\n"
        "    device const float *b_elem, device const float *h_target,\n"
        "    device float *n_out, device float *temp_out, device float *gibbs_out,\n"
        "    device float *pi_out, device uint *iters_out, device float *g_tmp,\n"
        "    device ThStat *st, constant ThGibbsP &p,\n"
        "    threadgroup float *s_nasa, threadgroup float *s_elem,\n"
        "    uint gid, uint tid, uint tgs) {\n"
        "    const uint K = p.K, E = p.E, hp = p.hp_mode;\n"
        "    const uint M = E + (hp != 0u ? 2u : 1u);\n"
        "    for (uint i = tid; i < K * 15u; i += tgs) s_nasa[i] = nasa7[i];\n"
        "    for (uint i = tid; i < E * K; i += tgs) s_elem[i] = elem_mat[i];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint b = p.b_start + gid;\n"
        "    if (b >= p.b_end) return;\n"
        "    float Tf = temp_in[b], Pf = pres[b];\n"
        "    uint rf = 0u;\n"
        "    if (!isfinite(Tf) || !isfinite(Pf)) rf |= ST_NONFINITE;\n"
        "    else if (!(Tf > 0.0f) || !(Pf > 0.0f)) rf |= ST_RANGE;\n"
        "    float H_tgt = 0.0f;\n"
        "    if (hp != 0u) {\n"
        "        H_tgt = h_target[b];\n"
        "        if (!isfinite(H_tgt)) rf |= ST_NONFINITE;\n"
        "    }\n"
        "    float b_val[EMAX], b_sum = 0.0f, b_max = 0.0f;\n"
        "    uint be_off = b * E;\n"
        "    for (uint e = 0u; e < E; e++) {\n"
        "        float be = b_elem[be_off + e];\n"
        "        if (!isfinite(be)) rf |= ST_NONFINITE;\n"
        "        else if (be < 0.0f) rf |= ST_RANGE;\n"
        "        else { b_val[e] = be; b_sum += be; if (be > b_max) b_max = be; }\n"
        "    }\n"
        "    if (rf != 0u) { set_st(st, rf); return; }\n"
        "    if (!(b_sum > 0.0f) || !isfinite(b_sum)) { set_st(st, ST_RANGE); return; }\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "\n"
        "    uint act_mask = 0u, n_act = 0u;\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        bool ok = true;\n"
        "        for (uint e = 0u; e < E; e++) {\n"
        "            if (b_val[e] == 0.0f && s_elem[e * K + k] > 0.0f) { ok = false; break; }\n"
        "        }\n"
        "        if (ok) { act_mask |= (1u << k); n_act++; }\n"
        "    }\n"
        "    if (n_act == 0u) { set_st(st, ST_RANGE); return; }\n"
        "\n"
        "    float T = Tf;\n"
        "    float ln_p_rat = log(Pf / p.p_ref);\n"
        "    float n_tot = 0.5f * b_sum, ln_ntot = log(n_tot);\n"
        "    float ln_n[KMAX], n_sp[KMAX], g0[KMAX];\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        if ((act_mask & (1u << k)) != 0u) {\n"
        "            n_sp[k] = n_tot / (float)n_act;\n"
        "            ln_n[k] = log(n_sp[k]);\n"
        "        } else {\n"
        "            n_sp[k] = 0.0f; ln_n[k] = -80.0f;\n"
        "        }\n"
        "    }\n"
        "    float pi_last[EMAX];\n"
        "    for (uint e = 0u; e < E; e++) pi_last[e] = 0.0f;\n"
        "    uint it_used = 0u;\n"
        "    if (hp == 0u) {\n"
        "        // Exact df2 Newton-Raphson for TP mode (general E > 6 fallback)\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            float cp_d, h_d, s_d, dcp_d;\n"
        "            eval_nasa7_tg(s_nasa + k * 15u, T, cp_d, h_d, s_d, g0[k], dcp_d);\n"
        "        }\n"
        "        constexpr uint MMAX_TP = EMAX + 1u;\n"
        "        df2 mat[MMAX_TP * MMAX_TP], rhs[MMAX_TP], sol[MMAX_TP];\n"
        "        for (uint it = 0u; it < p.max_iters; it++) {\n"
        "            it_used = it + 1u;\n"
        "            df2 sum_n = df_make(0.0f), sum_n_mu = df_make(0.0f);\n"
        "            for (uint k = 0u; k < K; k++) {\n"
        "                if ((act_mask & (1u << k)) == 0u) continue;\n"
        "                float mk = g0[k] + (ln_n[k] - ln_ntot) + ln_p_rat;\n"
        "                sum_n = df_add(sum_n, df_make(n_sp[k]));\n"
        "                sum_n_mu = df_add(sum_n_mu, df_two_prod(n_sp[k], mk));\n"
        "            }\n"
        "            float diag_tr = 0.0f;\n"
        "            for (uint e = 0u; e < E; e++) {\n"
        "                if (b_val[e] == 0.0f) {\n"
        "                    for (uint f = 0u; f < M; f++) mat[e * M + f] = df_make(e == f ? 1.0f : 0.0f);\n"
        "                    rhs[e] = df_make(0.0f);\n"
        "                    continue;\n"
        "                }\n"
        "                df2 re = df_make(0.0f), r_mu = df_make(0.0f);\n"
        "                for (uint k = 0u; k < K; k++) {\n"
        "                    if ((act_mask & (1u << k)) == 0u) continue;\n"
        "                    float aek = s_elem[e * K + k];\n"
        "                    if (aek == 0.0f) continue;\n"
        "                    df2 an = df_two_prod(aek, n_sp[k]);\n"
        "                    float mk = g0[k] + (ln_n[k] - ln_ntot) + ln_p_rat;\n"
        "                    re = df_add(re, an);\n"
        "                    r_mu = df_add(r_mu, df_mul(an, df_make(mk)));\n"
        "                }\n"
        "                for (uint f = e; f < E; f++) {\n"
        "                    if (b_val[f] == 0.0f) { mat[e * M + f] = df_make(0.0f); mat[f * M + e] = df_make(0.0f); continue; }\n"
        "                    float sef = 0.0f;\n"
        "                    for (uint k = 0u; k < K; k++) {\n"
        "                        if ((act_mask & (1u << k)) == 0u) continue;\n"
        "                        float pef = s_elem[e * K + k] * s_elem[f * K + k];\n"
        "                        if (pef != 0.0f) sef = fma(pef, n_sp[k], sef);\n"
        "                    }\n"
        "                    mat[e * M + f] = df_make(sef); mat[f * M + e] = df_make(sef);\n"
        "                }\n"
        "                diag_tr += mat[e * M + e].hi;\n"
        "                mat[e * M + E] = re; mat[E * M + e] = re;\n"
        "                rhs[e] = df_add(df_sub(df_make(b_val[e]), re), r_mu);\n"
        "            }\n"
        "            mat[E * M + E] = df_sub(sum_n, df_make(n_tot));\n"
        "            rhs[E] = df_add(df_sub(df_make(n_tot), sum_n), sum_n_mu);\n"
        "            if (!lu_solve_df2<MMAX_TP>(M, mat, rhs, sol)) {\n"
        "                float reg = 1e-12f * (diag_tr / (float)E + 1.0f);\n"
        "                for (uint i = 0u; i < M; i++) mat[i * M + i] = df_add(mat[i * M + i], df_make(reg));\n"
        "                if (!lu_solve_df2<MMAX_TP>(M, mat, rhs, sol)) { set_st(st, ST_RANGE); break; }\n"
        "            }\n"
        "            float dln_ntot = sol[E].hi;\n"
        "            for (uint e = 0u; e < E; e++) pi_last[e] = sol[e].hi;\n"
        "            float max_maj = fabs(dln_ntot), lam2 = 1.0f, max_kkt = 0.0f;\n"
        "            for (uint k = 0u; k < K; k++) {\n"
        "                if ((act_mask & (1u << k)) == 0u) continue;\n"
        "                float pid = 0.0f;\n"
        "                for (uint e = 0u; e < E; e++) pid = fma(s_elem[e * K + k], pi_last[e], pid);\n"
        "                float mk = g0[k] + (ln_n[k] - ln_ntot) + ln_p_rat;\n"
        "                float dk = pid + dln_ntot - mk;\n"
        "                float xk = n_sp[k] / n_tot;\n"
        "                if (xk > 1e-8f) {\n"
        "                    if (fabs(dk) > max_maj) max_maj = fabs(dk);\n"
        "                } else if (dk > 0.0f) {\n"
        "                    float den = dk - dln_ntot;\n"
        "                    if (den > 1e-10f) {\n"
        "                        float c2 = fabs((-log(xk > 1e-25f ? xk : 1e-25f) - 9.21034f) / den);\n"
        "                        if (c2 < lam2) lam2 = c2;\n"
        "                    }\n"
        "                }\n"
        "                if (xk > 1e-10f) {\n"
        "                    float ak = fabs(mk - pid);\n"
        "                    if (ak > max_kkt) max_kkt = ak;\n"
        "                }\n"
        "            }\n"
        "            float max_eb = 0.0f;\n"
        "            for (uint e = 0u; e < E; e++) {\n"
        "                if (b_val[e] == 0.0f) continue;\n"
        "                float re = 0.0f;\n"
        "                for (uint k = 0u; k < K; k++) {\n"
        "                    if ((act_mask & (1u << k)) != 0u) re = fma(s_elem[e * K + k], n_sp[k], re);\n"
        "                }\n"
        "                float err = fabs(re - b_val[e]) / (b_max + 1e-12f);\n"
        "                if (err > max_eb) max_eb = err;\n"
        "            }\n"
        "            float mole_err = fabs(sum_n.hi - n_tot) / (n_tot + 1e-25f);\n"
        "            if (max_eb < p.tol && mole_err < p.tol && max_kkt < p.tol && fabs(dln_ntot) < p.tol) {\n"
        "                break;\n"
        "            }\n"
        "            float lam1 = (max_maj > 2.0f) ? (2.0f / max_maj) : 1.0f;\n"
        "            float lam = clamp(fmin(lam1, lam2), 1e-4f, 1.0f);\n"
        "            float old_lnt = ln_ntot;\n"
        "            ln_ntot = clamp(ln_ntot + lam * dln_ntot, -45.0f, 45.0f);\n"
        "            n_tot = exp(ln_ntot);\n"
        "            float min_ln = ln_ntot - 42.0f;\n"
        "            for (uint k = 0u; k < K; k++) {\n"
        "                if ((act_mask & (1u << k)) == 0u) continue;\n"
        "                float pid = 0.0f;\n"
        "                for (uint e = 0u; e < E; e++) pid = fma(s_elem[e * K + k], pi_last[e], pid);\n"
        "                float mk = g0[k] + (ln_n[k] - old_lnt) + ln_p_rat;\n"
        "                float dk = pid + dln_ntot - mk;\n"
        "                float lnk = clamp(ln_n[k] + lam * dk, min_ln, ln_ntot + 2.0f);\n"
        "                ln_n[k] = lnk; n_sp[k] = exp(lnk);\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        float h0[KMAX], cp0[KMAX], mu_h[KMAX], dln[KMAX];\n"
        "        constexpr uint MMAX = EMAX + 2u;\n"
        "        df2 mat[MMAX * MMAX], rhs[MMAX], sol[MMAX];\n"
        "        for (uint it = 0u; it < p.max_iters; it++) {\n"
        "            it_used = it + 1u;\n"
        "            for (uint k = 0u; k < K; k++) {\n"
        "                float s_d, dcp_d;\n"
        "                eval_nasa7_tg(s_nasa + k * 15u, T, cp0[k], h0[k], s_d, g0[k], dcp_d);\n"
        "            }\n"
        "            df2 sum_n = df_make(0.0f), sum_n_mu = df_make(0.0f);\n"
        "            df2 sum_n_h = df_make(0.0f), sum_n_h_mu = df_make(0.0f), sum_n_cph2 = df_make(0.0f);\n"
        "            for (uint k = 0u; k < K; k++) {\n"
        "                if ((act_mask & (1u << k)) == 0u) { mu_h[k] = 0.0f; continue; }\n"
        "                float mk = g0[k] + (ln_n[k] - ln_ntot) + ln_p_rat;\n"
        "                mu_h[k] = mk;\n"
        "                df2 nk = df_make(n_sp[k]), dmk = df_make(mk);\n"
        "                sum_n = df_add(sum_n, nk);\n"
        "                sum_n_mu = df_add(sum_n_mu, df_mul(nk, dmk));\n"
        "                df2 hk = df_make(h0[k]);\n"
        "                df2 nh = df_mul(nk, hk);\n"
        "                sum_n_h = df_add(sum_n_h, nh);\n"
        "                sum_n_h_mu = df_add(sum_n_h_mu, df_mul(nh, dmk));\n"
        "                sum_n_cph2 = df_add(sum_n_cph2, df_mul(nk, df_add(df_make(cp0[k]), df_mul(hk, hk))));\n"
        "            }\n"
        "            for (uint i = 0u; i < M * M; i++) mat[i] = df_make(0.0f);\n"
        "            float diag_tr = 0.0f;\n"
        "            for (uint e = 0u; e < E; e++) {\n"
        "                if (b_val[e] == 0.0f) { mat[e * M + e] = df_make(1.0f); rhs[e] = df_make(0.0f); continue; }\n"
        "                df2 re = df_make(0.0f), r_mu = df_make(0.0f), r_h = df_make(0.0f);\n"
        "                for (uint k = 0u; k < K; k++) {\n"
        "                    if ((act_mask & (1u << k)) == 0u) continue;\n"
        "                    float aek = s_elem[e * K + k];\n"
        "                    if (aek == 0.0f) continue;\n"
        "                    df2 an = df_mul(df_make(aek), df_make(n_sp[k]));\n"
        "                    re = df_add(re, an);\n"
        "                    r_mu = df_add(r_mu, df_mul(an, df_make(mu_h[k])));\n"
        "                    r_h = df_add(r_h, df_mul(an, df_make(h0[k])));\n"
        "                }\n"
        "                for (uint f = e; f < E; f++) {\n"
        "                    if (b_val[f] == 0.0f) continue;\n"
        "                    df2 sef = df_make(0.0f);\n"
        "                    for (uint k = 0u; k < K; k++) {\n"
        "                        if ((act_mask & (1u << k)) == 0u) continue;\n"
        "                        float pef = s_elem[e * K + k] * s_elem[f * K + k];\n"
        "                        if (pef != 0.0f) sef = df_add(sef, df_mul(df_make(pef), df_make(n_sp[k])));\n"
        "                    }\n"
        "                    mat[e * M + f] = sef; mat[f * M + e] = sef;\n"
        "                }\n"
        "                diag_tr += mat[e * M + e].hi;\n"
        "                mat[e * M + E] = re; mat[E * M + e] = re;\n"
        "                rhs[e] = df_add(df_sub(df_make(b_val[e]), re), r_mu);\n"
        "                mat[e * M + (E + 1u)] = r_h; mat[(E + 1u) * M + e] = r_h;\n"
        "            }\n"
        "            mat[E * M + E] = df_sub(sum_n, df_make(n_tot));\n"
        "            rhs[E] = df_add(df_sub(df_make(n_tot), sum_n), sum_n_mu);\n"
        "            mat[E * M + (E + 1u)] = sum_n_h;\n"
        "            mat[(E + 1u) * M + E] = sum_n_h;\n"
        "            mat[(E + 1u) * M + (E + 1u)] = sum_n_cph2;\n"
        "            rhs[E + 1u] = df_add(df_sub(df_div(df_make(H_tgt), df_make(T)), sum_n_h), sum_n_h_mu);\n"
        "            if (!lu_solve_df2<MMAX>(M, mat, rhs, sol)) {\n"
        "                float reg = 1e-12f * (diag_tr / (float)E + 1.0f);\n"
        "                for (uint i = 0u; i < M; i++) mat[i * M + i] = df_add(mat[i * M + i], df_make(reg));\n"
        "                if (!lu_solve_df2<MMAX>(M, mat, rhs, sol)) { set_st(st, ST_RANGE); break; }\n"
        "            }\n"
        "            float dln_ntot = sol[E].hi;\n"
        "            float dln_T = sol[E + 1u].hi;\n"
        "            for (uint e = 0u; e < E; e++) pi_last[e] = sol[e].hi;\n"
        "            float max_maj = fmax(fabs(dln_ntot), 5.0f * fabs(dln_T));\n"
        "            float lam2 = 1.0f, max_kkt = 0.0f;\n"
        "            for (uint k = 0u; k < K; k++) {\n"
        "                if ((act_mask & (1u << k)) == 0u) { dln[k] = 0.0f; continue; }\n"
        "                float pid = 0.0f;\n"
        "                for (uint e = 0u; e < E; e++) pid = fma(s_elem[e * K + k], pi_last[e], pid);\n"
        "                float dk = pid + dln_ntot + h0[k] * dln_T - mu_h[k];\n"
        "                dln[k] = dk;\n"
        "                float xk = n_sp[k] / n_tot;\n"
        "                if (xk > 1e-8f) {\n"
        "                    if (fabs(dk) > max_maj) max_maj = fabs(dk);\n"
        "                } else if (dk > 0.0f) {\n"
        "                    float den = dk - dln_ntot;\n"
        "                    if (den > 1e-10f) {\n"
        "                        float c2 = fabs((-log(xk > 1e-25f ? xk : 1e-25f) - 9.21034f) / den);\n"
        "                        if (c2 < lam2) lam2 = c2;\n"
        "                    }\n"
        "                }\n"
        "                if (xk > 1e-10f) {\n"
        "                    float ak = fabs(mu_h[k] - pid);\n"
        "                    if (ak > max_kkt) max_kkt = ak;\n"
        "                }\n"
        "            }\n"
        "            float max_eb = 0.0f;\n"
        "            for (uint e = 0u; e < E; e++) {\n"
        "                if (b_val[e] == 0.0f) continue;\n"
        "                float re = 0.0f;\n"
        "                for (uint k = 0u; k < K; k++) {\n"
        "                    if ((act_mask & (1u << k)) != 0u) re = fma(s_elem[e * K + k], n_sp[k], re);\n"
        "                }\n"
        "                float err = fabs(re - b_val[e]) / (b_max + 1e-12f);\n"
        "                if (err > max_eb) max_eb = err;\n"
        "            }\n"
        "            float mole_err = fabs(sum_n.hi - n_tot) / (n_tot + 1e-25f);\n"
        "            float h_err = fabs(sum_n_h.hi * T - H_tgt) / (fabs(H_tgt) + n_tot * T + 1.0f);\n"
        "            if (max_eb < p.tol && mole_err < p.tol && max_kkt < p.tol &&\n"
        "                h_err < p.tol && fabs(dln_T) < p.tol && fabs(dln_ntot) < p.tol) {\n"
        "                break;\n"
        "            }\n"
        "            float lam1 = (max_maj > 2.0f) ? (2.0f / max_maj) : 1.0f;\n"
        "            float lam = clamp(fmin(lam1, lam2), 1e-4f, 1.0f);\n"
        "            ln_ntot = clamp(ln_ntot + lam * dln_ntot, -45.0f, 45.0f);\n"
        "            n_tot = exp(ln_ntot);\n"
        "            float lT = clamp(log(T) + lam * dln_T, log(100.0f), log(20000.0f));\n"
        "            T = exp(lT);\n"
        "            float min_ln = ln_ntot - 42.0f;\n"
        "            for (uint k = 0u; k < K; k++) {\n"
        "                if ((act_mask & (1u << k)) == 0u) continue;\n"
        "                float lnk = clamp(ln_n[k] + lam * dln[k], min_ln, ln_ntot + 2.0f);\n"
        "                ln_n[k] = lnk; n_sp[k] = exp(lnk);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    max_it(st, it_used);\n"
        "    if (hp != 0u) {\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            float cp_d, h_d, s_d, dcp_d;\n"
        "            eval_nasa7_tg(s_nasa + k * 15u, T, cp_d, h_d, s_d, g0[k], dcp_d);\n"
        "        }\n"
        "    }\n"
        "    float n_ft = 0.0f;\n"
        "    for (uint k = 0u; k < K; k++) n_ft += n_sp[k];\n"
        "    float G_tot = 0.0f;\n"
        "    uint bk = b * K;\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        float nk = n_sp[k];\n"
        "        if (!isfinite(nk)) set_st(st, ST_RANGE);\n"
        "        n_out[bk + k] = nk;\n"
        "        if ((act_mask & (1u << k)) != 0u && nk > 1e-25f && n_ft > 1e-25f) {\n"
        "            G_tot = fma(nk, g0[k] + log(nk / n_ft) + ln_p_rat, G_tot);\n"
        "        }\n"
        "    }\n"
        "    g_tmp[b - p.b_start] = G_tot;\n"
        "    if (!isfinite(T) || !isfinite(G_tot)) set_st(st, ST_RANGE);\n"
        "    if (p.has_tout != 0u) temp_out[b] = T;\n"
        "    if (p.has_gout != 0u) gibbs_out[b] = G_tot;\n"
        "    if (p.has_pi != 0u) { for (uint e = 0u; e < E; e++) { if (!isfinite(pi_last[e])) set_st(st, ST_RANGE); pi_out[be_off + e] = pi_last[e]; } }\n"
        "    if (p.has_it != 0u) iters_out[b] = it_used;\n"
        "}\n"
        "\n"
        "// In-place register-resident exact df2 Cholesky + Schur complement Gibbs TP solver (E <= 6)\n"
        "static inline df2 df_sqrt(df2 a) {\n"
        "    if (!(a.hi > 0.0f)) return df_make(0.0f);\n"
        "    float x = sqrt(a.hi);\n"
        "    df2 x2 = df_two_prod(x, x);\n"
        "    float dx = df_sub(a, x2).hi / (2.0f * x);\n"
        "    return df_quick_sum(x, dx);\n"
        "}\n"
        "static inline bool gibbs_chol_schur_df2(\n"
        "    uint E, thread df2 *L, thread const df2 *r_vec,\n"
        "    df2 s_val, thread df2 *y1, df2 d_val,\n"
        "    thread float *pi_out, thread float &dln_n_out) {\n"
        "    for (uint i = 0u; i < E; i++) {\n"
        "        uint row = (i * (i + 1u)) >> 1u;\n"
        "        for (uint j = 0u; j <= i; j++) {\n"
        "            uint jrow = (j * (j + 1u)) >> 1u;\n"
        "            df2 sum = L[row + j];\n"
        "            for (uint k = 0u; k < j; k++) sum = df_sub(sum, df_mul(L[row + k], L[jrow + k]));\n"
        "            if (i == j) {\n"
        "                if (!(sum.hi > 1e-26f) || !isfinite(sum.hi)) return false;\n"
        "                L[row + j] = df_sqrt(sum);\n"
        "            } else {\n"
        "                L[row + j] = df_div(sum, L[jrow + j]);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    df2 y2[6];\n"
        "    for (uint i = 0u; i < E; i++) {\n"
        "        uint row = (i * (i + 1u)) >> 1u;\n"
        "        df2 s1 = y1[i], s2 = r_vec[i];\n"
        "        for (uint k = 0u; k < i; k++) {\n"
        "            s1 = df_sub(s1, df_mul(L[row + k], y1[k]));\n"
        "            s2 = df_sub(s2, df_mul(L[row + k], y2[k]));\n"
        "        }\n"
        "        y1[i] = df_div(s1, L[row + i]);\n"
        "        y2[i] = df_div(s2, L[row + i]);\n"
        "    }\n"
        "    for (uint ii = E; ii > 0u; ii--) {\n"
        "        uint i = ii - 1u;\n"
        "        df2 s1 = y1[i], s2 = y2[i];\n"
        "        for (uint k = i + 1u; k < E; k++) {\n"
        "            uint krow = (k * (k + 1u)) >> 1u;\n"
        "            s1 = df_sub(s1, df_mul(L[krow + i], y1[k]));\n"
        "            s2 = df_sub(s2, df_mul(L[krow + i], y2[k]));\n"
        "        }\n"
        "        uint irow = (i * (i + 1u)) >> 1u;\n"
        "        y1[i] = df_div(s1, L[irow + i]);\n"
        "        y2[i] = df_div(s2, L[irow + i]);\n"
        "    }\n"
        "    df2 rty1 = df_make(0.0f), rty2 = df_make(0.0f);\n"
        "    for (uint i = 0u; i < E; i++) {\n"
        "        rty1 = df_add(rty1, df_mul(r_vec[i], y1[i]));\n"
        "        rty2 = df_add(rty2, df_mul(r_vec[i], y2[i]));\n"
        "    }\n"
        "    df2 schur = df_sub(s_val, rty2);\n"
        "    if (!(fabs(schur.hi) > 1e-26f) || !isfinite(schur.hi)) return false;\n"
        "    df2 u = df_div(df_sub(d_val, rty1), schur);\n"
        "    if (!isfinite(u.hi)) return false;\n"
        "    dln_n_out = u.hi;\n"
        "    for (uint i = 0u; i < E; i++) pi_out[i] = df_sub(y1[i], df_mul(u, y2[i])).hi;\n"
        "    return true;\n"
        "}\n"
        "\n"
        "template<uint KMAX>\n"
        "static inline void gibbs_tp_chol_body(\n"
        "    device const float *nasa7, device const float *elem_mat,\n"
        "    device const float *temp_in, device const float *pres,\n"
        "    device const float *b_elem, device float *n_out, device float *temp_out,\n"
        "    device float *gibbs_out, device float *pi_out, device uint *iters_out,\n"
        "    device float *g_tmp, device ThStat *st, constant ThGibbsP &p,\n"
        "    threadgroup float *s_nasa, threadgroup uchar *s_ne,\n"
        "    threadgroup uchar *s_ei, threadgroup float *s_ev,\n"
        "    uint gid, uint tid, uint tgs) {\n"
        "    const uint K = p.K, E = p.E;\n"
        "    for (uint i = tid; i < K * 15u; i += tgs) s_nasa[i] = nasa7[i];\n"
        "    if (tid < K) {\n"
        "        uchar ne = 0u;\n"
        "        for (uint e = 0u; e < E; e++) {\n"
        "            float aek = elem_mat[e * K + tid];\n"
        "            if (aek > 0.0f) {\n"
        "                s_ei[tid * 6u + ne] = (uchar)e;\n"
        "                s_ev[tid * 6u + ne] = aek;\n"
        "                ne++;\n"
        "            }\n"
        "        }\n"
        "        s_ne[tid] = ne;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint b = p.b_start + gid;\n"
        "    if (b >= p.b_end) return;\n"
        "    float T = temp_in[b], Pf = pres[b];\n"
        "    uint rf = 0u;\n"
        "    if (!isfinite(T) || !isfinite(Pf)) rf |= ST_NONFINITE;\n"
        "    else if (!(T > 0.0f) || !(Pf > 0.0f)) rf |= ST_RANGE;\n"
        "    float b_val[6], b_sum = 0.0f, b_max = 0.0f;\n"
        "    uint be_off = b * E;\n"
        "    for (uint e = 0u; e < E; e++) {\n"
        "        float be = b_elem[be_off + e];\n"
        "        if (!isfinite(be)) rf |= ST_NONFINITE;\n"
        "        else if (be < 0.0f) rf |= ST_RANGE;\n"
        "        else { b_val[e] = be; b_sum += be; if (be > b_max) b_max = be; }\n"
        "    }\n"
        "    if (rf != 0u) { set_st(st, rf); return; }\n"
        "    if (!(b_sum > 0.0f) || !isfinite(b_sum)) { set_st(st, ST_RANGE); return; }\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint act_mask = 0u, n_act = 0u;\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        bool ok = true;\n"
        "        uchar ne = s_ne[k];\n"
        "        for (uchar i = 0u; i < ne; i++) {\n"
        "            if (b_val[s_ei[k * 6u + i]] == 0.0f) { ok = false; break; }\n"
        "        }\n"
        "        if (ok) { act_mask |= (1u << k); n_act++; }\n"
        "    }\n"
        "    if (n_act == 0u) { set_st(st, ST_RANGE); return; }\n"
        "    float ln_p_rat = log(Pf / p.p_ref);\n"
        "    float n_tot = 0.5f * b_sum, ln_ntot = log(n_tot);\n"
        "    float ln_n[KMAX], n_sp[KMAX], g0p[KMAX];\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        float cp_d, h_d, s_d, g_d, dcp_d;\n"
        "        eval_nasa7_tg(s_nasa + k * 15u, T, cp_d, h_d, s_d, g_d, dcp_d);\n"
        "        g0p[k] = g_d + ln_p_rat;\n"
        "        if ((act_mask & (1u << k)) != 0u) {\n"
        "            n_sp[k] = n_tot / (float)n_act;\n"
        "            ln_n[k] = log(n_sp[k]);\n"
        "        } else { n_sp[k] = 0.0f; ln_n[k] = -80.0f; }\n"
        "    }\n"
        "    float pi_last[6];\n"
        "    for (uint e = 0u; e < E; e++) pi_last[e] = 0.0f;\n"
        "    uint it_used = 0u;\n"
        "    const uint tri_n = (E * (E + 1u)) >> 1u;\n"
        "    for (uint it = 0u; it < p.max_iters; it++) {\n"
        "        it_used = it + 1u;\n"
        "        df2 sum_n = df_make(0.0f), sum_n_mu = df_make(0.0f);\n"
        "        df2 A_tri[21], r_vec[6], c_vec[6];\n"
        "        for (uint i = 0u; i < tri_n; i++) A_tri[i] = df_make(0.0f);\n"
        "        for (uint e = 0u; e < E; e++) { r_vec[e] = df_make(0.0f); c_vec[e] = df_make(0.0f); }\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            if ((act_mask & (1u << k)) == 0u) continue;\n"
        "            float nk = n_sp[k];\n"
        "            float mk = g0p[k] + (ln_n[k] - ln_ntot);\n"
        "            sum_n = df_add(sum_n, df_make(nk));\n"
        "            sum_n_mu = df_add(sum_n_mu, df_two_prod(nk, mk));\n"
        "            uchar ne = s_ne[k];\n"
        "            uint base = k * 6u;\n"
        "            for (uchar i = 0u; i < ne; i++) {\n"
        "                uint ei = s_ei[base + i];\n"
        "                float ai = s_ev[base + i];\n"
        "                df2 an = df_two_prod(ai, nk);\n"
        "                r_vec[ei] = df_add(r_vec[ei], an);\n"
        "                c_vec[ei] = df_add(c_vec[ei], df_mul(an, df_make(mk)));\n"
        "                uint erow = (ei * (ei + 1u)) >> 1u;\n"
        "                A_tri[erow + ei] = df_add(A_tri[erow + ei], df_two_prod(ai * ai, nk));\n"
        "                for (uchar j = 0u; j < i; j++) {\n"
        "                    uint ej = s_ei[base + j];\n"
        "                    float aj = s_ev[base + j];\n"
        "                    A_tri[erow + ej] = df_add(A_tri[erow + ej], df_two_prod(ai * aj, nk));\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float diag_tr = 0.0f;\n"
        "        for (uint e = 0u; e < E; e++) {\n"
        "            uint diag = ((e * (e + 1u)) >> 1u) + e;\n"
        "            if (b_val[e] == 0.0f) {\n"
        "                A_tri[diag] = df_make(1.0f);\n"
        "                r_vec[e] = df_make(0.0f);\n"
        "                c_vec[e] = df_make(0.0f);\n"
        "            } else {\n"
        "                diag_tr += A_tri[diag].hi;\n"
        "                c_vec[e] = df_add(df_sub(df_make(b_val[e]), r_vec[e]), c_vec[e]);\n"
        "            }\n"
        "        }\n"
        "        df2 s_val = df_sub(sum_n, df_make(n_tot));\n"
        "        df2 d_val = df_add(df_sub(df_make(n_tot), sum_n), sum_n_mu);\n"
        "        float dln_ntot = 0.0f;\n"
        "        if (!gibbs_chol_schur_df2(E, A_tri, r_vec, s_val, c_vec, d_val, pi_last, dln_ntot)) {\n"
        "            float reg = 1e-11f * (diag_tr / (float)E + 1.0f);\n"
        "            for (uint i = 0u; i < tri_n; i++) A_tri[i] = df_make(0.0f);\n"
        "            for (uint e = 0u; e < E; e++) c_vec[e] = df_make(0.0f);\n"
        "            for (uint k = 0u; k < K; k++) {\n"
        "                if ((act_mask & (1u << k)) == 0u) continue;\n"
        "                float nk = n_sp[k], mk = g0p[k] + (ln_n[k] - ln_ntot);\n"
        "                uchar ne = s_ne[k];\n"
        "                uint base = k * 6u;\n"
        "                for (uchar i = 0u; i < ne; i++) {\n"
        "                    uint ei = s_ei[base + i];\n"
        "                    float ai = s_ev[base + i];\n"
        "                    df2 an = df_two_prod(ai, nk);\n"
        "                    c_vec[ei] = df_add(c_vec[ei], df_mul(an, df_make(mk)));\n"
        "                    uint erow = (ei * (ei + 1u)) >> 1u;\n"
        "                    A_tri[erow + ei] = df_add(A_tri[erow + ei], df_two_prod(ai * ai, nk));\n"
        "                    for (uchar j = 0u; j < i; j++) {\n"
        "                        uint ej = s_ei[base + j];\n"
        "                        float aj = s_ev[base + j];\n"
        "                        A_tri[erow + ej] = df_add(A_tri[erow + ej], df_two_prod(ai * aj, nk));\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            for (uint e = 0u; e < E; e++) {\n"
        "                uint idx = ((e * (e + 1u)) >> 1u) + e;\n"
        "                if (b_val[e] == 0.0f) { A_tri[idx] = df_make(1.0f); c_vec[e] = df_make(0.0f); }\n"
        "                else {\n"
        "                    A_tri[idx] = df_add(A_tri[idx], df_make(reg));\n"
        "                    c_vec[e] = df_add(df_sub(df_make(b_val[e]), r_vec[e]), c_vec[e]);\n"
        "                }\n"
        "            }\n"
        "            s_val = df_sub(s_val, df_make(reg));\n"
        "            if (!gibbs_chol_schur_df2(E, A_tri, r_vec, s_val, c_vec, d_val, pi_last, dln_ntot)) {\n"
        "                set_st(st, ST_RANGE); break;\n"
        "            }\n"
        "        }\n"
        "        float max_maj = fabs(dln_ntot), lam2 = 1.0f, max_kkt = 0.0f;\n"
        "        float dln_v[KMAX];\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            if ((act_mask & (1u << k)) == 0u) { dln_v[k] = 0.0f; continue; }\n"
        "            float pid = 0.0f;\n"
        "            uchar ne = s_ne[k];\n"
        "            uint base = k * 6u;\n"
        "            for (uchar i = 0u; i < ne; i++) pid = fma(s_ev[base + i], pi_last[s_ei[base + i]], pid);\n"
        "            float mk = g0p[k] + (ln_n[k] - ln_ntot);\n"
        "            float dk = pid + dln_ntot - mk;\n"
        "            dln_v[k] = dk;\n"
        "            float xk = n_sp[k] / n_tot;\n"
        "            if (xk > 1e-8f) {\n"
        "                if (fabs(dk) > max_maj) max_maj = fabs(dk);\n"
        "            } else if (dk > 0.0f) {\n"
        "                float den = dk - dln_ntot;\n"
        "                if (den > 1e-10f) {\n"
        "                    float c2 = fabs((-log(xk > 1e-25f ? xk : 1e-25f) - 9.21034f) / den);\n"
        "                    if (c2 < lam2) lam2 = c2;\n"
        "                }\n"
        "            }\n"
        "            if (xk > 1e-10f) {\n"
        "                float ak = fabs(mk - pid);\n"
        "                if (ak > max_kkt) max_kkt = ak;\n"
        "            }\n"
        "        }\n"
        "        float max_eb = 0.0f;\n"
        "        for (uint e = 0u; e < E; e++) {\n"
        "            if (b_val[e] == 0.0f) continue;\n"
        "            float err = fabs(r_vec[e].hi - b_val[e]) / (b_max + 1e-12f);\n"
        "            if (err > max_eb) max_eb = err;\n"
        "        }\n"
        "        float mole_err = fabs(sum_n.hi - n_tot) / (n_tot + 1e-25f);\n"
        "        if (max_eb < p.tol && mole_err < p.tol && max_kkt < p.tol && fabs(dln_ntot) < p.tol) {\n"
        "            break;\n"
        "        }\n"
        "        float lam1 = (max_maj > 2.0f) ? (2.0f / max_maj) : 1.0f;\n"
        "        float lam = clamp(fmin(lam1, lam2), 1e-4f, 1.0f);\n"
        "        ln_ntot = clamp(ln_ntot + lam * dln_ntot, -45.0f, 45.0f);\n"
        "        n_tot = exp(ln_ntot);\n"
        "        float min_ln = ln_ntot - 42.0f;\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            if ((act_mask & (1u << k)) == 0u) continue;\n"
        "            float lnk = clamp(ln_n[k] + lam * dln_v[k], min_ln, ln_ntot + 2.0f);\n"
        "            ln_n[k] = lnk; n_sp[k] = exp(lnk);\n"
        "        }\n"
        "    }\n"
        "    max_it(st, it_used);\n"
        "    float n_ft = 0.0f;\n"
        "    for (uint k = 0u; k < K; k++) n_ft += n_sp[k];\n"
        "    float G_tot = 0.0f;\n"
        "    uint bk = b * K;\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        float nk = ((act_mask & (1u << k)) != 0u) ? n_sp[k] : 0.0f;\n"
        "        if (!isfinite(nk) || nk < 0.0f) { set_st(st, ST_RANGE); nk = 0.0f; }\n"
        "        n_out[bk + k] = nk;\n"
        "        if (nk > 1e-25f && n_ft > 1e-25f) {\n"
        "            G_tot += nk * (g0p[k] + log(nk / n_ft));\n"
        "        }\n"
        "    }\n"
        "    g_tmp[b - p.b_start] = G_tot;\n"
        "    if (!isfinite(T) || !isfinite(G_tot)) set_st(st, ST_RANGE);\n"
        "    if (p.has_tout != 0u) temp_out[b] = T;\n"
        "    if (p.has_gout != 0u) gibbs_out[b] = G_tot;\n"
        "    if (p.has_pi != 0u) { for (uint e = 0u; e < E; e++) { if (!isfinite(pi_last[e])) set_st(st, ST_RANGE); pi_out[be_off + e] = pi_last[e]; } }\n"
        "    if (p.has_it != 0u) iters_out[b] = it_used;\n"
        "}\n"
        "\n"
        "kernel void th_gibbs_solve_tp_k16(\n"
        "    device const float *nasa7 [[buffer(0)]], device const float *elem_mat [[buffer(1)]],\n"
        "    device const float *temp_in [[buffer(2)]], device const float *pres [[buffer(3)]],\n"
        "    device const float *b_elem [[buffer(4)]], device const float *h_target [[buffer(5)]],\n"
        "    device float *n_out [[buffer(6)]], device float *temp_out [[buffer(7)]],\n"
        "    device float *gibbs_out [[buffer(8)]], device float *pi_out [[buffer(9)]],\n"
        "    device uint *iters_out [[buffer(10)]], device float *g_tmp [[buffer(11)]],\n"
        "    device ThStat *st [[buffer(12)]], constant ThGibbsP &p [[buffer(13)]],\n"
        "    uint gid [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    (void)h_target;\n"
        "    threadgroup float s_nasa[16u * 15u], s_ev[16u * 6u];\n"
        "    threadgroup uchar s_ne[16u], s_ei[16u * 6u];\n"
        "    gibbs_tp_chol_body<16u>(nasa7, elem_mat, temp_in, pres, b_elem,\n"
        "        n_out, temp_out, gibbs_out, pi_out, iters_out, g_tmp, st, p,\n"
        "        s_nasa, s_ne, s_ei, s_ev, gid, tid, tgs);\n"
        "}\n"
        "\n"
        "kernel void th_gibbs_solve_tp_k32(\n"
        "    device const float *nasa7 [[buffer(0)]], device const float *elem_mat [[buffer(1)]],\n"
        "    device const float *temp_in [[buffer(2)]], device const float *pres [[buffer(3)]],\n"
        "    device const float *b_elem [[buffer(4)]], device const float *h_target [[buffer(5)]],\n"
        "    device float *n_out [[buffer(6)]], device float *temp_out [[buffer(7)]],\n"
        "    device float *gibbs_out [[buffer(8)]], device float *pi_out [[buffer(9)]],\n"
        "    device uint *iters_out [[buffer(10)]], device float *g_tmp [[buffer(11)]],\n"
        "    device ThStat *st [[buffer(12)]], constant ThGibbsP &p [[buffer(13)]],\n"
        "    uint gid [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    (void)h_target;\n"
        "    threadgroup float s_nasa[32u * 15u], s_ev[32u * 6u];\n"
        "    threadgroup uchar s_ne[32u], s_ei[32u * 6u];\n"
        "    gibbs_tp_chol_body<32u>(nasa7, elem_mat, temp_in, pres, b_elem,\n"
        "        n_out, temp_out, gibbs_out, pi_out, iters_out, g_tmp, st, p,\n"
        "        s_nasa, s_ne, s_ei, s_ev, gid, tid, tgs);\n"
        "}\n"
        "\n"
        "kernel void th_gibbs_solve_small(\n"
        "    device const float *nasa7 [[buffer(0)]], device const float *elem_mat [[buffer(1)]],\n"
        "    device const float *temp_in [[buffer(2)]], device const float *pres [[buffer(3)]],\n"
        "    device const float *b_elem [[buffer(4)]], device const float *h_target [[buffer(5)]],\n"
        "    device float *n_out [[buffer(6)]], device float *temp_out [[buffer(7)]],\n"
        "    device float *gibbs_out [[buffer(8)]], device float *pi_out [[buffer(9)]],\n"
        "    device uint *iters_out [[buffer(10)]], device float *g_tmp [[buffer(11)]],\n"
        "    device ThStat *st [[buffer(12)]], constant ThGibbsP &p [[buffer(13)]],\n"
        "    uint gid [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    threadgroup float s_nasa[24u * 15u], s_elem[8u * 24u];\n"
        "    gibbs_solve_body<24u, 8u>(nasa7, elem_mat, temp_in, pres, b_elem, h_target,\n"
        "        n_out, temp_out, gibbs_out, pi_out, iters_out, g_tmp, st, p,\n"
        "        s_nasa, s_elem, gid, tid, tgs);\n"
        "}\n"
        "kernel void th_gibbs_solve_gen(\n"
        "    device const float *nasa7 [[buffer(0)]], device const float *elem_mat [[buffer(1)]],\n"
        "    device const float *temp_in [[buffer(2)]], device const float *pres [[buffer(3)]],\n"
        "    device const float *b_elem [[buffer(4)]], device const float *h_target [[buffer(5)]],\n"
        "    device float *n_out [[buffer(6)]], device float *temp_out [[buffer(7)]],\n"
        "    device float *gibbs_out [[buffer(8)]], device float *pi_out [[buffer(9)]],\n"
        "    device uint *iters_out [[buffer(10)]], device float *g_tmp [[buffer(11)]],\n"
        "    device ThStat *st [[buffer(12)]], constant ThGibbsP &p [[buffer(13)]],\n"
        "    uint gid [[thread_position_in_grid]], uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    threadgroup float s_nasa[32u * 15u], s_elem[12u * 32u];\n"
        "    gibbs_solve_body<32u, 12u>(nasa7, elem_mat, temp_in, pres, b_elem, h_target,\n"
        "        n_out, temp_out, gibbs_out, pi_out, iters_out, g_tmp, st, p,\n"
        "        s_nasa, s_elem, gid, tid, tgs);\n"
        "}\n"
        "\n"
        "// ---------------- Pillar 6: Gray Diffuse Enclosure Radiosity ----------------\n"
        "static inline float solve_conv_quartic_g(float eps, float ht, float rhst, float t0) {\n"
        "    float tau = (t0 > 1e-5f) ? t0 : 1.0f;\n"
        "    for (int it = 0; it < 14; it++) {\n"
        "        float t2 = tau * tau, t3 = t2 * tau;\n"
        "        float f = eps * t3 * tau + ht * tau - rhst;\n"
        "        float df = 4.0f * eps * t3 + ht;\n"
        "        if (!(df > 1e-30f)) break;\n"
        "        float dt = f / df;\n"
        "        float tn = tau - dt;\n"
        "        if (tn <= 1e-6f) tn = 0.5f * tau;\n"
        "        tau = tn;\n"
        "        if (fabs(dt) <= 1e-6f * (1.0f + tau)) break;\n"
        "    }\n"
        "    return tau;\n"
        "}\n"
        "\n"
        "kernel void th_rad_check_shared_vf(\n"
        "    device const float *vf [[buffer(0)]],\n"
        "    device ThStat *st [[buffer(1)]],\n"
        "    constant ThRadP &p [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    uint nn = p.N * p.N;\n"
        "    uint lf = 0u;\n"
        "    for (uint i = gid; i < nn; i += gsz) {\n"
        "        float v = vf[i];\n"
        "        if (!isfinite(v)) lf |= ST_NONFINITE;\n"
        "        else if (v < 0.0f) lf |= ST_RANGE;\n"
        "    }\n"
        "    if (lf != 0u) set_st(st, lf);\n"
        "}\n"
        "\n"
        "// Fast TG-SRAM radiosity solver for N <= 64 (128 threads/TG, 1 TG/enclosure)\n"
        "kernel void th_rad_solve_sram(\n"
        "    device const float *vf [[buffer(0)]], device const float *area [[buffer(1)]],\n"
        "    device const float *eps_g [[buffer(2)]], device const uint *bct_g [[buffer(3)]],\n"
        "    device const float *bcv_g [[buffer(4)]], device const float *hc_g [[buffer(5)]],\n"
        "    device const float *ti_g [[buffer(6)]], device float *j_out [[buffer(7)]],\n"
        "    device float *q_out [[buffer(8)]], device float *t_out [[buffer(9)]],\n"
        "    device float *g_out [[buffer(10)]], device ThStat *st [[buffer(11)]],\n"
        "    constant ThRadP &p [[buffer(12)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    const uint b = p.b_start + tg_id;\n"
        "    if (b >= p.b_end) return;\n"
        "    const uint N = p.N, NN = N * N;\n"
        "    device const float *Fb = vf + (p.shared_vf != 0u ? 0u : b * NN);\n"
        "    const uint bn = b * N;\n"
        "\n"
        "    threadgroup float M_s[64u * 64u];\n"
        "    threadgroup float J_s[64u], G_s[64u], rhs_s[64u], dJ_s[64u], tau_s[64u], rho_s[64u];\n"
        "    threadgroup uint piv_s[64u];\n"
        "    threadgroup float red_f[128u];\n"
        "    threadgroup uint red_u[128u];\n"
        "    threadgroup uint tg_flags;\n"
        "    threadgroup uint tg_has_conv;\n"
        "    threadgroup float tg_tref;\n"
        "    threadgroup float tg_scale;\n"
        "\n"
        "    // Validate inputs across TG\n"
        "    uint lf = 0u, lconv = 0u, lcnt = 0u;\n"
        "    float ltsum = 0.0f;\n"
        "    if (p.shared_vf == 0u) {\n"
        "        for (uint i = tid; i < NN; i += tgs) {\n"
        "            float v = Fb[i];\n"
        "            if (!isfinite(v)) lf |= ST_NONFINITE;\n"
        "            else if (v < 0.0f) lf |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    for (uint i = tid; i < N; i += tgs) {\n"
        "        float a = area[bn + i], e = eps_g[bn + i], bv = bcv_g[bn + i];\n"
        "        if (!isfinite(a) || !isfinite(e) || !isfinite(bv)) lf |= ST_NONFINITE;\n"
        "        else if (!(a > 0.0f) || !(e > 0.0f) || e > 1.0f) lf |= ST_RANGE;\n"
        "        if (p.has_hc != 0u && !isfinite(hc_g[bn + i])) lf |= ST_NONFINITE;\n"
        "        if (p.has_tinf != 0u && !isfinite(ti_g[bn + i])) lf |= ST_NONFINITE;\n"
        "        uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "        if (bt > 2u) lf |= ST_RANGE;\n"
        "        else if (bt == 0u) {\n"
        "            if (isfinite(bv)) { if (!(bv > 0.0f)) lf |= ST_RANGE; else { ltsum += bv; lcnt++; } }\n"
        "        } else if (bt == 2u) {\n"
        "            lconv = 1u;\n"
        "            if (p.has_hc == 0u || p.has_tinf == 0u) lf |= ST_RANGE;\n"
        "            else {\n"
        "                float h = hc_g[bn + i], ti = ti_g[bn + i];\n"
        "                if (!isfinite(h) || !isfinite(ti)) lf |= ST_NONFINITE;\n"
        "                else if (h < 0.0f || !(ti > 0.0f)) lf |= ST_RANGE;\n"
        "                else { ltsum += ti; lcnt++; }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    red_u[tid] = lf | (lconv << 8u) | (lcnt << 16u);\n"
        "    red_f[tid] = ltsum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        uint af = 0u, ac = 0u, cnt = 0u;\n"
        "        float ts = 0.0f;\n"
        "        for (uint t = 0u; t < tgs; t++) {\n"
        "            uint w = red_u[t];\n"
        "            af |= (w & 0xFFu); ac |= ((w >> 8u) & 1u); cnt += (w >> 16u);\n"
        "            ts += red_f[t];\n"
        "        }\n"
        "        tg_flags = af; tg_has_conv = ac;\n"
        "        float tr = (cnt > 0u) ? (ts / (float)cnt) : 300.0f;\n"
        "        tg_tref = (tr > 1e-6f && isfinite(tr)) ? tr : 300.0f;\n"
        "        if (af != 0u) set_st(st, af);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_flags != 0u) return;\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "\n"
        "    const float T_ref = tg_tref;\n"
        "    const float E_ref = SIGMA_F * (T_ref * T_ref) * (T_ref * T_ref);\n"
        "    if (!isfinite(E_ref) || !(E_ref > 0.0f)) { if (tid == 0u) set_st(st, ST_RANGE); return; }\n"
        "    const bool has_conv = (tg_has_conv != 0u);\n"
        "\n"
        "    if (!has_conv) {\n"
        "        for (uint idx = tid; idx < NN; idx += tgs) {\n"
        "            uint i = idx / N, j = idx % N;\n"
        "            uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "            float ri = (bt == 0u) ? (1.0f - eps_g[bn + i]) : 1.0f;\n"
        "            M_s[idx] = (i == j ? 1.0f : 0.0f) - ri * Fb[idx];\n"
        "        }\n"
        "        for (uint i = tid; i < N; i += tgs) {\n"
        "            uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "            if (bt == 0u) {\n"
        "                float ti = bcv_g[bn + i] / T_ref;\n"
        "                float t2 = ti * ti;\n"
        "                rhs_s[i] = eps_g[bn + i] * (t2 * t2);\n"
        "            } else {\n"
        "                rhs_s[i] = bcv_g[bn + i] / E_ref;\n"
        "            }\n"
        "            piv_s[i] = i;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // Parallel LU in TG SRAM\n"
        "        for (uint k = 0u; k < N; k++) {\n"
        "            float lmx = -1.0f; uint lp = k;\n"
        "            for (uint i = k + tid; i < N; i += tgs) {\n"
        "                float v = fabs(M_s[i * N + k]);\n"
        "                if (v > lmx) { lmx = v; lp = i; }\n"
        "            }\n"
        "            red_f[tid] = lmx; red_u[tid] = lp;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) {\n"
        "                float bmx = -1.0f; uint bp = k;\n"
        "                for (uint t = 0u; t < tgs; t++) {\n"
        "                    if (red_f[t] > bmx || (red_f[t] == bmx && red_u[t] < bp)) { bmx = red_f[t]; bp = red_u[t]; }\n"
        "                }\n"
        "                red_f[0] = bmx; red_u[0] = bp;\n"
        "                if (bp != k && bmx > 1e-24f && isfinite(bmx)) {\n"
        "                    uint tp = piv_s[k]; piv_s[k] = piv_s[bp]; piv_s[bp] = tp;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float gmx = red_f[0]; uint pr = red_u[0];\n"
        "            if (!(gmx > 1e-24f) || !isfinite(gmx)) {\n"
        "                if (tid == 0u) set_st(st, ST_RANGE);\n"
        "                return;\n"
        "            }\n"
        "            if (pr != k) {\n"
        "                for (uint j = tid; j < N; j += tgs) {\n"
        "                    float tmp = M_s[k * N + j]; M_s[k * N + j] = M_s[pr * N + j]; M_s[pr * N + j] = tmp;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float akk = M_s[k * N + k];\n"
        "            for (uint i = k + 1u + tid; i < N; i += tgs) {\n"
        "                M_s[i * N + k] = M_s[i * N + k] / akk;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint rem = N - k - 1u;\n"
        "            for (uint idx = tid; idx < rem * rem; idx += tgs) {\n"
        "                uint i = k + 1u + idx / rem, j = k + 1u + idx % rem;\n"
        "                M_s[i * N + j] = fma(-M_s[i * N + k], M_s[k * N + j], M_s[i * N + j]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint i = tid; i < N; i += tgs) J_s[i] = rhs_s[piv_s[i]];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = 0u; k < N; k++) {\n"
        "            float xk = J_s[k];\n"
        "            for (uint i = k + 1u + tid; i < N; i += tgs) J_s[i] = fma(-M_s[i * N + k], xk, J_s[i]);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint ii = N; ii > 0u; ii--) {\n"
        "            uint k = ii - 1u;\n"
        "            if (tid == 0u) J_s[k] = J_s[k] / M_s[k * N + k];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float xk = J_s[k];\n"
        "            for (uint i = tid; i < k; i += tgs) J_s[i] = fma(-M_s[i * N + k], xk, J_s[i]);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid == 0u) max_it(st, 1u);\n"
        "    } else {\n"
        "        // Coupled nonlinear Newton loop in TG SRAM\n"
        "        for (uint i = tid; i < N; i += tgs) {\n"
        "            uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "            float ti = (bt == 0u) ? (bcv_g[bn + i] / T_ref)\n"
        "                     : ((bt == 2u) ? (ti_g[bn + i] / T_ref) : 1.0f);\n"
        "            tau_s[i] = ti; float t2 = ti * ti; J_s[i] = t2 * t2;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint it_used = 0u;\n"
        "        for (uint it = 0u; it < p.max_iters; it++) {\n"
        "            it_used = it + 1u;\n"
        "            for (uint i = tid; i < N; i += tgs) {\n"
        "                float g = 0.0f;\n"
        "                for (uint j = 0u; j < N; j++) g = fma(Fb[i * N + j], J_s[j], g);\n"
        "                G_s[i] = g;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float lres = 0.0f, lsc = 1.0f;\n"
        "            for (uint i = tid; i < N; i += tgs) {\n"
        "                float aj = fabs(J_s[i]); if (aj > lsc) lsc = aj;\n"
        "                uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "                float ei = eps_g[bn + i];\n"
        "                float r;\n"
        "                if (bt == 0u) {\n"
        "                    float ti = bcv_g[bn + i] / T_ref; float t2 = ti * ti;\n"
        "                    r = J_s[i] - (ei * (t2 * t2) + (1.0f - ei) * G_s[i]);\n"
        "                    rho_s[i] = 1.0f - ei;\n"
        "                } else if (bt == 1u) {\n"
        "                    r = J_s[i] - G_s[i] - (bcv_g[bn + i] / E_ref);\n"
        "                    rho_s[i] = 1.0f;\n"
        "                } else {\n"
        "                    float ht = (hc_g[bn + i] * T_ref) / E_ref;\n"
        "                    float tin = ti_g[bn + i] / T_ref;\n"
        "                    float qgt = bcv_g[bn + i] / E_ref;\n"
        "                    float rq = ei * G_s[i] + ht * tin + qgt;\n"
        "                    if (!(rq > 0.0f)) { set_st(st, ST_RANGE); rq = 1e-12f; }\n"
        "                    float ti = solve_conv_quartic_g(ei, ht, rq, tau_s[i]);\n"
        "                    tau_s[i] = ti; float t2 = ti * ti, t3 = t2 * ti;\n"
        "                    r = J_s[i] - (ei * (t2 * t2) + (1.0f - ei) * G_s[i]);\n"
        "                    float th = (4.0f * ei * t3) / (4.0f * ei * t3 + ht);\n"
        "                    rho_s[i] = 1.0f - ei * (1.0f - th);\n"
        "                }\n"
        "                rhs_s[i] = -r;\n"
        "                if (fabs(r) > lres) lres = fabs(r);\n"
        "            }\n"
        "            red_f[tid] = lres; red_u[tid] = as_type<uint>(lsc);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) {\n"
        "                float mr = 0.0f, ms = 1.0f;\n"
        "                for (uint t = 0u; t < tgs; t++) {\n"
        "                    if (red_f[t] > mr) mr = red_f[t];\n"
        "                    float s = as_type<float>(red_u[t]); if (s > ms) ms = s;\n"
        "                }\n"
        "                red_f[0] = mr; tg_scale = ms;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (red_f[0] < p.tol * tg_scale) break;\n"
        "            for (uint idx = tid; idx < NN; idx += tgs) {\n"
        "                uint i = idx / N, j = idx % N;\n"
        "                M_s[idx] = (i == j ? 1.0f : 0.0f) - rho_s[i] * Fb[idx];\n"
        "            }\n"
        "            for (uint i = tid; i < N; i += tgs) piv_s[i] = i;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint k = 0u; k < N; k++) {\n"
        "                float lmx = -1.0f; uint lp = k;\n"
        "                for (uint i = k + tid; i < N; i += tgs) {\n"
        "                    float v = fabs(M_s[i * N + k]);\n"
        "                    if (v > lmx) { lmx = v; lp = i; }\n"
        "                }\n"
        "                red_f[tid] = lmx; red_u[tid] = lp;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (tid == 0u) {\n"
        "                    float bmx = -1.0f; uint bp = k;\n"
        "                    for (uint t = 0u; t < tgs; t++) {\n"
        "                        if (red_f[t] > bmx || (red_f[t] == bmx && red_u[t] < bp)) { bmx = red_f[t]; bp = red_u[t]; }\n"
        "                    }\n"
        "                    red_f[0] = bmx; red_u[0] = bp;\n"
        "                    if (bp != k && bmx > 1e-24f && isfinite(bmx)) {\n"
        "                        uint tp = piv_s[k]; piv_s[k] = piv_s[bp]; piv_s[bp] = tp;\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float gmx = red_f[0]; uint pr = red_u[0];\n"
        "                if (!(gmx > 1e-24f) || !isfinite(gmx)) { if (tid == 0u) set_st(st, ST_RANGE); return; }\n"
        "                if (pr != k) {\n"
        "                    for (uint j = tid; j < N; j += tgs) {\n"
        "                        float tmp = M_s[k * N + j]; M_s[k * N + j] = M_s[pr * N + j]; M_s[pr * N + j] = tmp;\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float akk = M_s[k * N + k];\n"
        "                for (uint i = k + 1u + tid; i < N; i += tgs) M_s[i * N + k] /= akk;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                uint rem = N - k - 1u;\n"
        "                for (uint idx = tid; idx < rem * rem; idx += tgs) {\n"
        "                    uint i = k + 1u + idx / rem, j = k + 1u + idx % rem;\n"
        "                    M_s[i * N + j] = fma(-M_s[i * N + k], M_s[k * N + j], M_s[i * N + j]);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            for (uint i = tid; i < N; i += tgs) dJ_s[i] = rhs_s[piv_s[i]];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint k = 0u; k < N; k++) {\n"
        "                float xk = dJ_s[k];\n"
        "                for (uint i = k + 1u + tid; i < N; i += tgs) dJ_s[i] = fma(-M_s[i * N + k], xk, dJ_s[i]);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            for (uint ii = N; ii > 0u; ii--) {\n"
        "                uint k = ii - 1u;\n"
        "                if (tid == 0u) dJ_s[k] = dJ_s[k] / M_s[k * N + k];\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float xk = dJ_s[k];\n"
        "                for (uint i = tid; i < k; i += tgs) dJ_s[i] = fma(-M_s[i * N + k], xk, dJ_s[i]);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            float ldj = 0.0f;\n"
        "            for (uint i = tid; i < N; i += tgs) {\n"
        "                J_s[i] += dJ_s[i];\n"
        "                if (fabs(dJ_s[i]) > ldj) ldj = fabs(dJ_s[i]);\n"
        "            }\n"
        "            red_f[tid] = ldj;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) {\n"
        "                float md = 0.0f;\n"
        "                for (uint t = 0u; t < tgs; t++) if (red_f[t] > md) md = red_f[t];\n"
        "                red_f[0] = md;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (red_f[0] < p.tol * tg_scale) break;\n"
        "        }\n"
        "        if (tid == 0u) max_it(st, it_used);\n"
        "    }\n"
        "\n"
        "    // Final G, q, T, J outputs\n"
        "    for (uint i = tid; i < N; i += tgs) {\n"
        "        df2 gt2 = df_make(0.0f);\n"
        "        for (uint j = 0u; j < N; j++) gt2 = df_add(gt2, df_two_prod(Fb[i * N + j], J_s[j]));\n"
        "        float gt = gt2.hi;\n"
        "        float jp = J_s[i] * E_ref, gp = gt * E_ref;\n"
        "        float qp = df_sub(df_make(J_s[i]), gt2).hi * E_ref;\n"
        "        uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "        float tp;\n"
        "        if (bt == 0u) {\n"
        "            tp = bcv_g[bn + i];\n"
        "        } else if (bt == 1u) {\n"
        "            float ei = eps_g[bn + i];\n"
        "            float ebt = J_s[i] + ((1.0f - ei) / ei) * (bcv_g[bn + i] / E_ref);\n"
        "            if (!(ebt > 0.0f)) { set_st(st, ST_RANGE); tp = 0.0f; }\n"
        "            else tp = T_ref * sqrt(sqrt(ebt));\n"
        "        } else {\n"
        "            float ei = eps_g[bn + i];\n"
        "            float ht = (hc_g[bn + i] * T_ref) / E_ref;\n"
        "            float tin = ti_g[bn + i] / T_ref;\n"
        "            float qgt = bcv_g[bn + i] / E_ref;\n"
        "            float rq = ei * gt + ht * tin + qgt;\n"
        "            if (!(rq > 0.0f)) { set_st(st, ST_RANGE); tp = 0.0f; }\n"
        "            else tp = T_ref * solve_conv_quartic_g(ei, ht, rq, tau_s[i]);\n"
        "        }\n"
        "        if (!isfinite(jp) || !isfinite(qp) || !isfinite(tp) || (p.has_gout != 0u && !isfinite(gp))) set_st(st, ST_RANGE);\n"
        "        j_out[bn + i] = jp; q_out[bn + i] = qp; t_out[bn + i] = tp;\n"
        "        if (p.has_gout != 0u) g_out[bn + i] = gp;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Blocked simdgroup_float8x8 LU radiosity solver for N in [2, 512]\n"
        "// (128 threads = 4 simdgroups / TG, 1 TG / enclosure, stride ld = align16(N))\n"
        "static inline bool rad_blocked_lu_sg(\n"
        "    uint N, uint ld, device float *M, threadgroup uint *piv_s,\n"
        "    threadgroup float *red_f, threadgroup uint *red_u,\n"
        "    threadgroup float *s_negL, threadgroup float *s_L11,\n"
        "    uint tid, uint tgs, uint sg_id, uint sgl) {\n"
        "    const uint BP = 16u;\n"
        "    const uint n_sg = tgs >> 5u;\n"
        "    for (uint i = tid; i < N; i += tgs) piv_s[i] = i;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint k0 = 0u; k0 < N; k0 += BP) {\n"
        "        uint k1 = (k0 + BP <= N) ? (k0 + BP) : N;\n"
        "        // Panel factorization [k0, k1) with hardware simd_max pivot reduction\n"
        "        for (uint k = k0; k < k1; k++) {\n"
        "            float lmx = -1.0f; uint lp = k;\n"
        "            for (uint i = k + tid; i < N; i += tgs) {\n"
        "                float v = fabs(M[i * ld + k]);\n"
        "                if (v > lmx) { lmx = v; lp = i; }\n"
        "            }\n"
        "            float smx = simd_max(lmx);\n"
        "            uint sp = simd_min((lmx == smx) ? lp : N);\n"
        "            if (sgl == 0u) { red_f[sg_id] = smx; red_u[sg_id] = sp; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) {\n"
        "                float bmx = -1.0f; uint bp = k;\n"
        "                for (uint s = 0u; s < n_sg; s++) {\n"
        "                    if (red_f[s] > bmx || (red_f[s] == bmx && red_u[s] < bp)) { bmx = red_f[s]; bp = red_u[s]; }\n"
        "                }\n"
        "                red_f[0] = bmx; red_u[0] = bp;\n"
        "                if (bp != k && bmx > 1e-24f && isfinite(bmx)) {\n"
        "                    uint tp = piv_s[k]; piv_s[k] = piv_s[bp]; piv_s[bp] = tp;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float gmx = red_f[0]; uint pr = red_u[0];\n"
        "            if (!(gmx > 1e-24f) || !isfinite(gmx)) return false;\n"
        "            if (pr != k) {\n"
        "                for (uint j = tid; j < N; j += tgs) {\n"
        "                    float tmp = M[k * ld + j]; M[k * ld + j] = M[pr * ld + j]; M[pr * ld + j] = tmp;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            float akk = M[k * ld + k];\n"
        "            for (uint i = k + 1u + tid; i < N; i += tgs) {\n"
        "                float fac = M[i * ld + k] / akk;\n"
        "                M[i * ld + k] = fac;\n"
        "                for (uint j = k + 1u; j < k1; j++) {\n"
        "                    M[i * ld + j] = fma(-fac, M[k * ld + j], M[i * ld + j]);\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (k1 >= N) break;\n"
        "        // Stage L11 into TG SRAM and solve L11 * U12 = A12 column-parallel (0 inner barriers!)\n"
        "        uint bp = k1 - k0;\n"
        "        for (uint q = tid; q < bp * bp; q += tgs) {\n"
        "            uint rr = q / bp, cc = q % bp;\n"
        "            s_L11[rr * 16u + cc] = (cc < rr) ? M[(k0 + rr) * ld + (k0 + cc)] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        for (uint j = k1 + tid; j < N; j += tgs) {\n"
        "            float col_u[16];\n"
        "            for (uint r = 0u; r < bp; r++) {\n"
        "                float v = M[(k0 + r) * ld + j];\n"
        "                for (uint kk = 0u; kk < r; kk++) v = fma(-s_L11[r * 16u + kk], col_u[kk], v);\n"
        "                col_u[r] = v;\n"
        "                M[(k0 + r) * ld + j] = v;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        // Trailing GEMM A22 -= L21 * U12 via hardware simdgroup_float8x8\n"
        "        uint rem_blks = (ld - k1) >> 4u;\n"
        "        uint n_tiles = rem_blks * rem_blks;\n"
        "        threadgroup float *nl = s_negL + sg_id * 256u;\n"
        "        for (uint tile = sg_id; tile < n_tiles; tile += n_sg) {\n"
        "            uint bi = tile / rem_blks, bj = tile % rem_blks;\n"
        "            uint r0 = k1 + (bi << 4u), c0 = k1 + (bj << 4u);\n"
        "            for (uint q = sgl; q < 256u; q += 32u) {\n"
        "                uint rr = q >> 4u, cc = q & 15u;\n"
        "                nl[q] = (r0 + rr < N) ? (-M[(r0 + rr) * ld + (k0 + cc)]) : 0.0f;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            simdgroup_float8x8 a00, a01, a10, a11;\n"
        "            simdgroup_float8x8 l00, l01, l10, l11;\n"
        "            simdgroup_float8x8 u00, u01, u10, u11;\n"
        "            simdgroup_load(a00, M + (r0 + 0u) * ld + (c0 + 0u), ld);\n"
        "            simdgroup_load(a01, M + (r0 + 0u) * ld + (c0 + 8u), ld);\n"
        "            simdgroup_load(a10, M + (r0 + 8u) * ld + (c0 + 0u), ld);\n"
        "            simdgroup_load(a11, M + (r0 + 8u) * ld + (c0 + 8u), ld);\n"
        "            simdgroup_load(l00, nl + 0u * 16u + 0u, 16u);\n"
        "            simdgroup_load(l01, nl + 0u * 16u + 8u, 16u);\n"
        "            simdgroup_load(l10, nl + 8u * 16u + 0u, 16u);\n"
        "            simdgroup_load(l11, nl + 8u * 16u + 8u, 16u);\n"
        "            simdgroup_load(u00, M + (k0 + 0u) * ld + (c0 + 0u), ld);\n"
        "            simdgroup_load(u01, M + (k0 + 0u) * ld + (c0 + 8u), ld);\n"
        "            simdgroup_load(u10, M + (k0 + 8u) * ld + (c0 + 0u), ld);\n"
        "            simdgroup_load(u11, M + (k0 + 8u) * ld + (c0 + 8u), ld);\n"
        "            simdgroup_multiply_accumulate(a00, l00, u00, a00);\n"
        "            simdgroup_multiply_accumulate(a00, l01, u10, a00);\n"
        "            simdgroup_multiply_accumulate(a01, l00, u01, a01);\n"
        "            simdgroup_multiply_accumulate(a01, l01, u11, a01);\n"
        "            simdgroup_multiply_accumulate(a10, l10, u00, a10);\n"
        "            simdgroup_multiply_accumulate(a10, l11, u10, a10);\n"
        "            simdgroup_multiply_accumulate(a11, l10, u01, a11);\n"
        "            simdgroup_multiply_accumulate(a11, l11, u11, a11);\n"
        "            simdgroup_store(a00, M + (r0 + 0u) * ld + (c0 + 0u), ld);\n"
        "            simdgroup_store(a01, M + (r0 + 0u) * ld + (c0 + 8u), ld);\n"
        "            simdgroup_store(a10, M + (r0 + 8u) * ld + (c0 + 0u), ld);\n"
        "            simdgroup_store(a11, M + (r0 + 8u) * ld + (c0 + 8u), ld);\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "// 1-simdgroup row-major coalesced triangular solve (0 inner TG barriers!)\n"
        "static inline void rad_lu_solve_tg(\n"
        "    uint N, uint ld, device const float *LU, threadgroup const uint *piv_s,\n"
        "    threadgroup const float *rhs_s, threadgroup float *x_s,\n"
        "    uint sg_id, uint sgl) {\n"
        "    if (sg_id == 0u) {\n"
        "        for (uint i = 0u; i < N; i++) {\n"
        "            float loc = 0.0f;\n"
        "            device const float *row = LU + i * ld;\n"
        "            for (uint j = sgl; j < i; j += 32u) loc = fma(row[j], x_s[j], loc);\n"
        "            float sum = simd_sum(loc);\n"
        "            if (sgl == 0u) x_s[i] = rhs_s[piv_s[i]] - sum;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint ii = N; ii > 0u; ii--) {\n"
        "            uint i = ii - 1u;\n"
        "            float loc = 0.0f;\n"
        "            device const float *row = LU + i * ld;\n"
        "            for (uint j = i + 1u + sgl; j < N; j += 32u) loc = fma(row[j], x_s[j], loc);\n"
        "            float sum = simd_sum(loc);\n"
        "            if (sgl == 0u) x_s[i] = (x_s[i] - sum) / row[i];\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "kernel void th_rad_solve_blocked(\n"
        "    device const float *vf [[buffer(0)]], device const float *area [[buffer(1)]],\n"
        "    device const float *eps_g [[buffer(2)]], device const uint *bct_g [[buffer(3)]],\n"
        "    device const float *bcv_g [[buffer(4)]], device const float *hc_g [[buffer(5)]],\n"
        "    device const float *ti_g [[buffer(6)]], device float *j_out [[buffer(7)]],\n"
        "    device float *q_out [[buffer(8)]], device float *t_out [[buffer(9)]],\n"
        "    device float *g_out [[buffer(10)]], device float *M_all [[buffer(11)]],\n"
        "    device ThStat *st [[buffer(12)]], constant ThRadP &p [[buffer(13)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    const uint b = p.b_start + tg_id;\n"
        "    if (b >= p.b_end) return;\n"
        "    const uint N = p.N, NN = N * N, ld = p.ld;\n"
        "    device const float *Fb = vf + (p.shared_vf != 0u ? 0u : b * NN);\n"
        "    device float *M = M_all + (size_t)tg_id * (size_t)ld * (size_t)ld;\n"
        "    const uint bn = b * N;\n"
        "\n"
        "    alignas(16) threadgroup float s_negL[4u * 256u];\n"
        "    threadgroup float s_L11[256u];\n"
        "    threadgroup float J_s[512u], G_s[512u], rhs_s[512u], dJ_s[512u], tau_s[512u], rho_s[512u];\n"
        "    threadgroup uint piv_s[512u];\n"
        "    threadgroup float red_f[128u];\n"
        "    threadgroup uint red_u[128u];\n"
        "    threadgroup uint tg_flags, tg_has_conv;\n"
        "    threadgroup float tg_tref, tg_scale;\n"
        "\n"
        "    uint lf = 0u, lconv = 0u, lcnt = 0u;\n"
        "    float ltsum = 0.0f;\n"
        "    if (p.shared_vf == 0u) {\n"
        "        for (uint i = tid; i < NN; i += tgs) {\n"
        "            float v = Fb[i];\n"
        "            if (!isfinite(v)) lf |= ST_NONFINITE;\n"
        "            else if (v < 0.0f) lf |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    for (uint i = tid; i < N; i += tgs) {\n"
        "        float a = area[bn + i], e = eps_g[bn + i], bv = bcv_g[bn + i];\n"
        "        if (!isfinite(a) || !isfinite(e) || !isfinite(bv)) lf |= ST_NONFINITE;\n"
        "        else if (!(a > 0.0f) || !(e > 0.0f) || e > 1.0f) lf |= ST_RANGE;\n"
        "        if (p.has_hc != 0u && !isfinite(hc_g[bn + i])) lf |= ST_NONFINITE;\n"
        "        if (p.has_tinf != 0u && !isfinite(ti_g[bn + i])) lf |= ST_NONFINITE;\n"
        "        uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "        if (bt > 2u) lf |= ST_RANGE;\n"
        "        else if (bt == 0u) {\n"
        "            if (isfinite(bv)) { if (!(bv > 0.0f)) lf |= ST_RANGE; else { ltsum += bv; lcnt++; } }\n"
        "        } else if (bt == 2u) {\n"
        "            lconv = 1u;\n"
        "            if (p.has_hc == 0u || p.has_tinf == 0u) lf |= ST_RANGE;\n"
        "            else {\n"
        "                float h = hc_g[bn + i], ti = ti_g[bn + i];\n"
        "                if (!isfinite(h) || !isfinite(ti)) lf |= ST_NONFINITE;\n"
        "                else if (h < 0.0f || !(ti > 0.0f)) lf |= ST_RANGE;\n"
        "                else { ltsum += ti; lcnt++; }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    red_u[tid] = lf | (lconv << 8u) | (lcnt << 16u);\n"
        "    red_f[tid] = ltsum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        uint af = 0u, ac = 0u, cnt = 0u;\n"
        "        float ts = 0.0f;\n"
        "        for (uint t = 0u; t < tgs; t++) {\n"
        "            uint w = red_u[t];\n"
        "            af |= (w & 0xFFu); ac |= ((w >> 8u) & 1u); cnt += (w >> 16u);\n"
        "            ts += red_f[t];\n"
        "        }\n"
        "        tg_flags = af; tg_has_conv = ac;\n"
        "        float tr = (cnt > 0u) ? (ts / (float)cnt) : 300.0f;\n"
        "        tg_tref = (tr > 1e-6f && isfinite(tr)) ? tr : 300.0f;\n"
        "        if (af != 0u) set_st(st, af);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_flags != 0u) return;\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "\n"
        "    const float T_ref = tg_tref;\n"
        "    const float E_ref = SIGMA_F * (T_ref * T_ref) * (T_ref * T_ref);\n"
        "    if (!isfinite(E_ref) || !(E_ref > 0.0f)) { if (tid == 0u) set_st(st, ST_RANGE); return; }\n"
        "    const bool has_conv = (tg_has_conv != 0u);\n"
        "    const uint ld2 = ld * ld;\n"
        "\n"
        "    if (!has_conv) {\n"
        "        for (uint idx = tid; idx < ld2; idx += tgs) {\n"
        "            uint i = idx / ld, j = idx % ld;\n"
        "            if (i < N && j < N) {\n"
        "                uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "                float ri = (bt == 0u) ? (1.0f - eps_g[bn + i]) : 1.0f;\n"
        "                M[idx] = (i == j ? 1.0f : 0.0f) - ri * Fb[i * N + j];\n"
        "            } else {\n"
        "                M[idx] = (i == j) ? 1.0f : 0.0f;\n"
        "            }\n"
        "        }\n"
        "        for (uint i = tid; i < N; i += tgs) {\n"
        "            uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "            if (bt == 0u) {\n"
        "                float ti = bcv_g[bn + i] / T_ref; float t2 = ti * ti;\n"
        "                rhs_s[i] = eps_g[bn + i] * (t2 * t2);\n"
        "            } else {\n"
        "                rhs_s[i] = bcv_g[bn + i] / E_ref;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (!rad_blocked_lu_sg(N, ld, M, piv_s, red_f, red_u, s_negL, s_L11, tid, tgs, sg_id, sgl)) {\n"
        "            if (tid == 0u) set_st(st, ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        rad_lu_solve_tg(N, ld, M, piv_s, rhs_s, J_s, sg_id, sgl);\n"
        "        if (tid == 0u) max_it(st, 1u);\n"
        "    } else {\n"
        "        for (uint i = tid; i < N; i += tgs) {\n"
        "            uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "            float ti = (bt == 0u) ? (bcv_g[bn + i] / T_ref)\n"
        "                     : ((bt == 2u) ? (ti_g[bn + i] / T_ref) : 1.0f);\n"
        "            tau_s[i] = ti; float t2 = ti * ti; J_s[i] = t2 * t2;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint it_used = 0u;\n"
        "        for (uint it = 0u; it < p.max_iters; it++) {\n"
        "            it_used = it + 1u;\n"
        "            for (uint i = tid; i < N; i += tgs) {\n"
        "                float g = 0.0f;\n"
        "                for (uint j = 0u; j < N; j++) g = fma(Fb[i * N + j], J_s[j], g);\n"
        "                G_s[i] = g;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float lres = 0.0f, lsc = 1.0f;\n"
        "            for (uint i = tid; i < N; i += tgs) {\n"
        "                float aj = fabs(J_s[i]); if (aj > lsc) lsc = aj;\n"
        "                uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "                float ei = eps_g[bn + i], r;\n"
        "                if (bt == 0u) {\n"
        "                    float ti = bcv_g[bn + i] / T_ref; float t2 = ti * ti;\n"
        "                    r = J_s[i] - (ei * (t2 * t2) + (1.0f - ei) * G_s[i]);\n"
        "                    rho_s[i] = 1.0f - ei;\n"
        "                } else if (bt == 1u) {\n"
        "                    r = J_s[i] - G_s[i] - (bcv_g[bn + i] / E_ref);\n"
        "                    rho_s[i] = 1.0f;\n"
        "                } else {\n"
        "                    float ht = (hc_g[bn + i] * T_ref) / E_ref;\n"
        "                    float tin = ti_g[bn + i] / T_ref;\n"
        "                    float qgt = bcv_g[bn + i] / E_ref;\n"
        "                    float rq = ei * G_s[i] + ht * tin + qgt;\n"
        "                    if (!(rq > 0.0f)) { set_st(st, ST_RANGE); rq = 1e-12f; }\n"
        "                    float ti = solve_conv_quartic_g(ei, ht, rq, tau_s[i]);\n"
        "                    tau_s[i] = ti; float t2 = ti * ti, t3 = t2 * ti;\n"
        "                    r = J_s[i] - (ei * (t2 * t2) + (1.0f - ei) * G_s[i]);\n"
        "                    float th = (4.0f * ei * t3) / (4.0f * ei * t3 + ht);\n"
        "                    rho_s[i] = 1.0f - ei * (1.0f - th);\n"
        "                }\n"
        "                rhs_s[i] = -r;\n"
        "                if (fabs(r) > lres) lres = fabs(r);\n"
        "            }\n"
        "            red_f[tid] = lres; red_u[tid] = as_type<uint>(lsc);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) {\n"
        "                float mr = 0.0f, ms = 1.0f;\n"
        "                for (uint t = 0u; t < tgs; t++) {\n"
        "                    if (red_f[t] > mr) mr = red_f[t];\n"
        "                    float s = as_type<float>(red_u[t]); if (s > ms) ms = s;\n"
        "                }\n"
        "                red_f[0] = mr; tg_scale = ms;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (red_f[0] < p.tol * tg_scale) break;\n"
        "            for (uint idx = tid; idx < ld2; idx += tgs) {\n"
        "                uint i = idx / ld, j = idx % ld;\n"
        "                if (i < N && j < N) M[idx] = (i == j ? 1.0f : 0.0f) - rho_s[i] * Fb[i * N + j];\n"
        "                else M[idx] = (i == j) ? 1.0f : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            if (!rad_blocked_lu_sg(N, ld, M, piv_s, red_f, red_u, s_negL, s_L11, tid, tgs, sg_id, sgl)) {\n"
        "                if (tid == 0u) set_st(st, ST_RANGE);\n"
        "                return;\n"
        "            }\n"
        "            rad_lu_solve_tg(N, ld, M, piv_s, rhs_s, dJ_s, sg_id, sgl);\n"
        "            float ldj = 0.0f;\n"
        "            for (uint i = tid; i < N; i += tgs) {\n"
        "                J_s[i] += dJ_s[i];\n"
        "                if (fabs(dJ_s[i]) > ldj) ldj = fabs(dJ_s[i]);\n"
        "            }\n"
        "            red_f[tid] = ldj;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) {\n"
        "                float md = 0.0f;\n"
        "                for (uint t = 0u; t < tgs; t++) if (red_f[t] > md) md = red_f[t];\n"
        "                red_f[0] = md;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (red_f[0] < p.tol * tg_scale) break;\n"
        "        }\n"
        "        if (tid == 0u) max_it(st, it_used);\n"
        "    }\n"
        "\n"
        "    for (uint i = tid; i < N; i += tgs) {\n"
        "        df2 gt2 = df_make(0.0f);\n"
        "        for (uint j = 0u; j < N; j++) gt2 = df_add(gt2, df_two_prod(Fb[i * N + j], J_s[j]));\n"
        "        float gt = gt2.hi;\n"
        "        float jp = J_s[i] * E_ref, gp = gt * E_ref;\n"
        "        float qp = df_sub(df_make(J_s[i]), gt2).hi * E_ref;\n"
        "        uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "        float tp;\n"
        "        if (bt == 0u) {\n"
        "            tp = bcv_g[bn + i];\n"
        "        } else if (bt == 1u) {\n"
        "            float ei = eps_g[bn + i];\n"
        "            float ebt = J_s[i] + ((1.0f - ei) / ei) * (bcv_g[bn + i] / E_ref);\n"
        "            if (!(ebt > 0.0f)) { set_st(st, ST_RANGE); tp = 0.0f; }\n"
        "            else tp = T_ref * sqrt(sqrt(ebt));\n"
        "        } else {\n"
        "            float ei = eps_g[bn + i];\n"
        "            float ht = (hc_g[bn + i] * T_ref) / E_ref;\n"
        "            float tin = ti_g[bn + i] / T_ref;\n"
        "            float qgt = bcv_g[bn + i] / E_ref;\n"
        "            float rq = ei * gt + ht * tin + qgt;\n"
        "            if (!(rq > 0.0f)) { set_st(st, ST_RANGE); tp = 0.0f; }\n"
        "            else tp = T_ref * solve_conv_quartic_g(ei, ht, rq, tau_s[i]);\n"
        "        }\n"
        "        if (!isfinite(jp) || !isfinite(qp) || !isfinite(tp) || (p.has_gout != 0u && !isfinite(gp))) set_st(st, ST_RANGE);\n"
        "        j_out[bn + i] = jp; q_out[bn + i] = qp; t_out[bn + i] = tp;\n"
        "        if (p.has_gout != 0u) g_out[bn + i] = gp;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 8-simdgroup (256-thread) TG-SRAM-panel + 8-way simdgroup_float8x8 radiosity solver (N <= 256)\n"
        "static inline bool rad_lu_sg256(\n"
        "    uint N, uint ld, device float *M, threadgroup float *s_P,\n"
        "    threadgroup uint *piv_s, threadgroup float *red_f, threadgroup uint *red_u,\n"
        "    uint tid, uint tgs, uint sg_id, uint sgl) {\n"
        "    const uint BP = 16u;\n"
        "    const uint n_sg = tgs >> 5u;\n"
        "    for (uint i = tid; i < N; i += tgs) piv_s[i] = i;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint k0 = 0u; k0 < N; k0 += BP) {\n"
        "        uint k1 = (k0 + BP <= N) ? (k0 + BP) : N;\n"
        "        uint bp = k1 - k0;\n"
        "        uint rows = N - k0;\n"
        "        for (uint q = tid; q < rows * 16u; q += tgs) {\n"
        "            uint r = q >> 4u, c = q & 15u;\n"
        "            s_P[(k0 + r) * 16u + c] = (c < bp) ? M[(k0 + r) * ld + (k0 + c)] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint rswaps[16];\n"
        "        // Panel factorization in TG SRAM by simdgroup 0 (0 TG barriers inside panel!)\n"
        "        if (sg_id == 0u) {\n"
        "            bool ok_p = true;\n"
        "            for (uint c = 0u; c < bp; c++) {\n"
        "                uint k = k0 + c;\n"
        "                float lmx = -1.0f; uint lp = k;\n"
        "                for (uint i = k + sgl; i < N; i += 32u) {\n"
        "                    float v = fabs(s_P[i * 16u + c]);\n"
        "                    if (v > lmx) { lmx = v; lp = i; }\n"
        "                }\n"
        "                float gmx = simd_max(lmx);\n"
        "                if (!(gmx > 1e-24f) || !isfinite(gmx)) { ok_p = false; break; }\n"
        "                uint pr = simd_min((lmx == gmx) ? lp : N);\n"
        "                if (sgl == 0u) { red_u[c] = pr; if (pr != k) { uint tp = piv_s[k]; piv_s[k] = piv_s[pr]; piv_s[pr] = tp; } }\n"
        "                if (pr != k && sgl < 16u) {\n"
        "                    float t = s_P[k * 16u + sgl];\n"
        "                    s_P[k * 16u + sgl] = s_P[pr * 16u + sgl];\n"
        "                    s_P[pr * 16u + sgl] = t;\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float akk = s_P[k * 16u + c];\n"
        "                for (uint i = k + 1u + sgl; i < N; i += 32u) {\n"
        "                    float fac = s_P[i * 16u + c] / akk;\n"
        "                    s_P[i * 16u + c] = fac;\n"
        "                    for (uint j = c + 1u; j < bp; j++) {\n"
        "                        s_P[i * 16u + j] = fma(-fac, s_P[k * 16u + j], s_P[i * 16u + j]);\n"
        "                    }\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (sgl == 0u) red_f[0] = ok_p ? 1.0f : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (red_f[0] == 0.0f) return false;\n"
        "        for (uint c = 0u; c < bp; c++) rswaps[c] = red_u[c];\n"
        "        // All 256 threads apply deferred row swaps to columns outside [k0, k1)\n"
        "        for (uint c = 0u; c < bp; c++) {\n"
        "            uint k = k0 + c, pr = rswaps[c];\n"
        "            if (pr != k) {\n"
        "                for (uint j = tid; j < k0; j += tgs) {\n"
        "                    float t = M[k * ld + j]; M[k * ld + j] = M[pr * ld + j]; M[pr * ld + j] = t;\n"
        "                }\n"
        "                for (uint j = k1 + tid; j < N; j += tgs) {\n"
        "                    float t = M[k * ld + j]; M[k * ld + j] = M[pr * ld + j]; M[pr * ld + j] = t;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device);\n"
        "            }\n"
        "        }\n"
        "        // Store factored panel back to M\n"
        "        for (uint q = tid; q < rows * 16u; q += tgs) {\n"
        "            uint r = q >> 4u, c = q & 15u;\n"
        "            if (c < bp) M[(k0 + r) * ld + (k0 + c)] = s_P[(k0 + r) * 16u + c];\n"
        "        }\n"
        "        if (k1 >= N) { threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); break; }\n"
        "        // All threads solve L11 * U12 = A12 in registers in 1 wave (0 inner barriers!)\n"
        "        for (uint j = k1 + tid; j < N; j += tgs) {\n"
        "            float col_u[16];\n"
        "            for (uint r = 0u; r < bp; r++) {\n"
        "                float v = M[(k0 + r) * ld + j];\n"
        "                for (uint kk = 0u; kk < r; kk++) v = fma(-s_P[(k0 + r) * 16u + kk], col_u[kk], v);\n"
        "                col_u[r] = v;\n"
        "                M[(k0 + r) * ld + j] = v;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // Negate L21 in place in s_P[k1..ld-1]\n"
        "        for (uint q = tid; q < (ld - k1) * 16u; q += tgs) {\n"
        "            uint r = k1 + (q >> 4u), c = q & 15u;\n"
        "            s_P[r * 16u + c] = (r < N) ? (-s_P[r * 16u + c]) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        // Register-resident U12 + TG-SRAM L21 hardware simdgroup_float8x8 trailing GEMM!\n"
        "        uint rem_blks = (ld - k1) >> 4u;\n"
        "        uint sgs_per_col = (rem_blks < n_sg) ? (n_sg / rem_blks) : 1u;\n"
        "        uint col_groups = n_sg / sgs_per_col;\n"
        "        uint my_col_grp = sg_id / sgs_per_col;\n"
        "        uint my_row_sub = sg_id % sgs_per_col;\n"
        "        if (my_col_grp < col_groups) {\n"
        "            for (uint bj = my_col_grp; bj < rem_blks; bj += col_groups) {\n"
        "                uint c0 = k1 + (bj << 4u);\n"
        "                simdgroup_float8x8 u00, u01, u10, u11;\n"
        "                simdgroup_load(u00, M + (k0 + 0u) * ld + (c0 + 0u), ld);\n"
        "                simdgroup_load(u01, M + (k0 + 0u) * ld + (c0 + 8u), ld);\n"
        "                simdgroup_load(u10, M + (k0 + 8u) * ld + (c0 + 0u), ld);\n"
        "                simdgroup_load(u11, M + (k0 + 8u) * ld + (c0 + 8u), ld);\n"
        "                for (uint bi = my_row_sub; bi < rem_blks; bi += sgs_per_col) {\n"
        "                    uint r0 = k1 + (bi << 4u);\n"
        "                    simdgroup_float8x8 a00, a01, a10, a11, l00, l01, l10, l11;\n"
        "                    simdgroup_load(a00, M + (r0 + 0u) * ld + (c0 + 0u), ld);\n"
        "                    simdgroup_load(a01, M + (r0 + 0u) * ld + (c0 + 8u), ld);\n"
        "                    simdgroup_load(a10, M + (r0 + 8u) * ld + (c0 + 0u), ld);\n"
        "                    simdgroup_load(a11, M + (r0 + 8u) * ld + (c0 + 8u), ld);\n"
        "                    simdgroup_load(l00, s_P + (r0 + 0u) * 16u + 0u, 16u);\n"
        "                    simdgroup_load(l01, s_P + (r0 + 0u) * 16u + 8u, 16u);\n"
        "                    simdgroup_load(l10, s_P + (r0 + 8u) * 16u + 0u, 16u);\n"
        "                    simdgroup_load(l11, s_P + (r0 + 8u) * 16u + 8u, 16u);\n"
        "                    simdgroup_multiply_accumulate(a00, l00, u00, a00);\n"
        "                    simdgroup_multiply_accumulate(a00, l01, u10, a00);\n"
        "                    simdgroup_multiply_accumulate(a01, l00, u01, a01);\n"
        "                    simdgroup_multiply_accumulate(a01, l01, u11, a01);\n"
        "                    simdgroup_multiply_accumulate(a10, l10, u00, a10);\n"
        "                    simdgroup_multiply_accumulate(a10, l11, u10, a10);\n"
        "                    simdgroup_multiply_accumulate(a11, l10, u01, a11);\n"
        "                    simdgroup_multiply_accumulate(a11, l11, u11, a11);\n"
        "                    simdgroup_store(a00, M + (r0 + 0u) * ld + (c0 + 0u), ld);\n"
        "                    simdgroup_store(a01, M + (r0 + 0u) * ld + (c0 + 8u), ld);\n"
        "                    simdgroup_store(a10, M + (r0 + 8u) * ld + (c0 + 0u), ld);\n"
        "                    simdgroup_store(a11, M + (r0 + 8u) * ld + (c0 + 8u), ld);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "template<uint NMAX>\n"
        "static inline void rad_solve_sg_body(\n"
        "    device const float *vf, device const float *area,\n"
        "    device const float *eps_g, device const uint *bct_g,\n"
        "    device const float *bcv_g, device const float *hc_g,\n"
        "    device const float *ti_g, device float *j_out,\n"
        "    device float *q_out, device float *t_out, device float *g_out,\n"
        "    device float *M_all, device ThStat *st, constant ThRadP &p,\n"
        "    threadgroup float *s_P, threadgroup float *J_s, threadgroup float *G_s,\n"
        "    threadgroup float *rhs_s, threadgroup float *dJ_s, threadgroup float *tau_s,\n"
        "    threadgroup float *rho_s, threadgroup uint *piv_s,\n"
        "    threadgroup float *red_f, threadgroup uint *red_u,\n"
        "    uint tg_id, uint sg_id, uint sgl, uint tid, uint tgs) {\n"
        "    const uint b = p.b_start + tg_id;\n"
        "    if (b >= p.b_end) return;\n"
        "    const uint N = p.N, NN = N * N, ld = p.ld, n_sg = tgs >> 5u;\n"
        "    device const float *Fb = vf + (p.shared_vf != 0u ? 0u : b * NN);\n"
        "    device float *M = M_all + (size_t)tg_id * (size_t)ld * (size_t)ld;\n"
        "    const uint bn = b * N;\n"
        "    uint lf = 0u, lconv = 0u, lcnt = 0u;\n"
        "    float ltsum = 0.0f;\n"
        "    if (p.shared_vf == 0u) {\n"
        "        for (uint i = tid; i < NN; i += tgs) {\n"
        "            float v = Fb[i];\n"
        "            if (!isfinite(v)) lf |= ST_NONFINITE;\n"
        "            else if (v < 0.0f) lf |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    for (uint i = tid; i < N; i += tgs) {\n"
        "        float a = area[bn + i], e = eps_g[bn + i], bv = bcv_g[bn + i];\n"
        "        if (!isfinite(a) || !isfinite(e) || !isfinite(bv)) lf |= ST_NONFINITE;\n"
        "        else if (!(a > 0.0f) || !(e > 0.0f) || e > 1.0f) lf |= ST_RANGE;\n"
        "        if (p.has_hc != 0u && !isfinite(hc_g[bn + i])) lf |= ST_NONFINITE;\n"
        "        if (p.has_tinf != 0u && !isfinite(ti_g[bn + i])) lf |= ST_NONFINITE;\n"
        "        uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "        if (bt > 2u) lf |= ST_RANGE;\n"
        "        else if (bt == 0u) {\n"
        "            if (isfinite(bv)) { if (!(bv > 0.0f)) lf |= ST_RANGE; else { ltsum += bv; lcnt++; } }\n"
        "        } else if (bt == 2u) {\n"
        "            lconv = 1u;\n"
        "            if (p.has_hc == 0u || p.has_tinf == 0u) lf |= ST_RANGE;\n"
        "            else {\n"
        "                float h = hc_g[bn + i], ti = ti_g[bn + i];\n"
        "                if (!isfinite(h) || !isfinite(ti)) lf |= ST_NONFINITE;\n"
        "                else if (h < 0.0f || !(ti > 0.0f)) lf |= ST_RANGE;\n"
        "                else { ltsum += ti; lcnt++; }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint sf = simd_or(lf), scv = simd_or(lconv), scn = simd_sum(lcnt);\n"
        "    float sts = simd_sum(ltsum);\n"
        "    if (sgl == 0u) { red_u[sg_id] = sf | (scv << 8u) | (scn << 16u); red_f[sg_id] = sts; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        uint af = 0u, ac = 0u, cnt = 0u; float ts = 0.0f;\n"
        "        for (uint s = 0u; s < n_sg; s++) {\n"
        "            uint w = red_u[s]; af |= (w & 0xFFu); ac |= ((w >> 8u) & 1u); cnt += (w >> 16u); ts += red_f[s];\n"
        "        }\n"
        "        red_u[0] = af; red_u[1] = ac;\n"
        "        float tr = (cnt > 0u) ? (ts / (float)cnt) : 300.0f;\n"
        "        red_f[0] = (tr > 1e-6f && isfinite(tr)) ? tr : 300.0f;\n"
        "        if (af != 0u) set_st(st, af);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (red_u[0] != 0u) return;\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint ac = red_u[1];\n"
        "    const float T_ref = red_f[0];\n"
        "    const float E_ref = SIGMA_F * (T_ref * T_ref) * (T_ref * T_ref);\n"
        "    if (!isfinite(E_ref) || !(E_ref > 0.0f)) { if (tid == 0u) set_st(st, ST_RANGE); return; }\n"
        "    const uint ld2 = ld * ld;\n"
        "    if (ac == 0u) {\n"
        "        for (uint i = tid; i < N; i += tgs) {\n"
        "            uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "            rho_s[i] = (bt == 0u) ? (1.0f - eps_g[bn + i]) : 1.0f;\n"
        "            if (bt == 0u) {\n"
        "                float ti = bcv_g[bn + i] / T_ref; float t2 = ti * ti;\n"
        "                rhs_s[i] = eps_g[bn + i] * (t2 * t2);\n"
        "            } else { rhs_s[i] = bcv_g[bn + i] / E_ref; }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < ld2; idx += tgs) {\n"
        "            uint i = idx / ld, j = idx % ld;\n"
        "            if (i < N && j < N) M[idx] = (i == j ? 1.0f : 0.0f) - rho_s[i] * Fb[i * N + j];\n"
        "            else M[idx] = (i == j) ? 1.0f : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (!rad_lu_sg256(N, ld, M, s_P, piv_s, red_f, red_u, tid, tgs, sg_id, sgl)) {\n"
        "            if (tid == 0u) set_st(st, ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        rad_lu_solve_tg(N, ld, M, piv_s, rhs_s, J_s, sg_id, sgl);\n"
        "        if (tid == 0u) max_it(st, 1u);\n"
        "    } else {\n"
        "        for (uint i = tid; i < N; i += tgs) {\n"
        "            uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "            float ti = (bt == 0u) ? (bcv_g[bn + i] / T_ref) : ((bt == 2u) ? (ti_g[bn + i] / T_ref) : 1.0f);\n"
        "            tau_s[i] = ti; float t2 = ti * ti; J_s[i] = t2 * t2;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint it_used = 0u;\n"
        "        for (uint it = 0u; it < p.max_iters; it++) {\n"
        "            it_used = it + 1u;\n"
        "            for (uint i = tid; i < N; i += tgs) {\n"
        "                float g = 0.0f;\n"
        "                for (uint j = 0u; j < N; j++) g = fma(Fb[i * N + j], J_s[j], g);\n"
        "                G_s[i] = g;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float lres = 0.0f, lsc = 1.0f;\n"
        "            for (uint i = tid; i < N; i += tgs) {\n"
        "                float aj = fabs(J_s[i]); if (aj > lsc) lsc = aj;\n"
        "                uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "                float ei = eps_g[bn + i], r;\n"
        "                if (bt == 0u) {\n"
        "                    float ti = bcv_g[bn + i] / T_ref; float t2 = ti * ti;\n"
        "                    r = J_s[i] - (ei * (t2 * t2) + (1.0f - ei) * G_s[i]);\n"
        "                    rho_s[i] = 1.0f - ei;\n"
        "                } else if (bt == 1u) {\n"
        "                    r = J_s[i] - G_s[i] - (bcv_g[bn + i] / E_ref);\n"
        "                    rho_s[i] = 1.0f;\n"
        "                } else {\n"
        "                    float ht = (hc_g[bn + i] * T_ref) / E_ref;\n"
        "                    float tin = ti_g[bn + i] / T_ref;\n"
        "                    float qgt = bcv_g[bn + i] / E_ref;\n"
        "                    float rq = ei * G_s[i] + ht * tin + qgt;\n"
        "                    if (!(rq > 0.0f)) { set_st(st, ST_RANGE); rq = 1e-12f; }\n"
        "                    float ti = solve_conv_quartic_g(ei, ht, rq, tau_s[i]);\n"
        "                    tau_s[i] = ti; float t2 = ti * ti, t3 = t2 * ti;\n"
        "                    r = J_s[i] - (ei * (t2 * t2) + (1.0f - ei) * G_s[i]);\n"
        "                    float th = (4.0f * ei * t3) / (4.0f * ei * t3 + ht);\n"
        "                    rho_s[i] = 1.0f - ei * (1.0f - th);\n"
        "                }\n"
        "                rhs_s[i] = -r;\n"
        "                if (fabs(r) > lres) lres = fabs(r);\n"
        "            }\n"
        "            float sr = simd_max(lres), ss = simd_max(lsc);\n"
        "            if (sgl == 0u) { red_f[sg_id] = sr; red_f[8u + sg_id] = ss; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) {\n"
        "                float mr = 0.0f, ms = 1.0f;\n"
        "                for (uint s = 0u; s < n_sg; s++) { if (red_f[s] > mr) mr = red_f[s]; if (red_f[8u + s] > ms) ms = red_f[8u + s]; }\n"
        "                red_f[0] = mr; red_f[1] = ms;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float msc = red_f[1];\n"
        "            if (red_f[0] < p.tol * msc) break;\n"
        "            for (uint idx = tid; idx < ld2; idx += tgs) {\n"
        "                uint i = idx / ld, j = idx % ld;\n"
        "                if (i < N && j < N) M[idx] = (i == j ? 1.0f : 0.0f) - rho_s[i] * Fb[i * N + j];\n"
        "                else M[idx] = (i == j) ? 1.0f : 0.0f;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            if (!rad_lu_sg256(N, ld, M, s_P, piv_s, red_f, red_u, tid, tgs, sg_id, sgl)) {\n"
        "                if (tid == 0u) set_st(st, ST_RANGE);\n"
        "                return;\n"
        "            }\n"
        "            rad_lu_solve_tg(N, ld, M, piv_s, rhs_s, dJ_s, sg_id, sgl);\n"
        "            float ldj = 0.0f;\n"
        "            for (uint i = tid; i < N; i += tgs) {\n"
        "                J_s[i] += dJ_s[i];\n"
        "                if (fabs(dJ_s[i]) > ldj) ldj = fabs(dJ_s[i]);\n"
        "            }\n"
        "            float sd = simd_max(ldj);\n"
        "            if (sgl == 0u) red_f[sg_id] = sd;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u) {\n"
        "                float md = 0.0f; for (uint s = 0u; s < n_sg; s++) if (red_f[s] > md) md = red_f[s];\n"
        "                red_f[0] = md;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (red_f[0] < p.tol * msc) break;\n"
        "        }\n"
        "        if (tid == 0u) max_it(st, it_used);\n"
        "    }\n"
        "    for (uint i = tid; i < N; i += tgs) {\n"
        "        df2 gt2 = df_make(0.0f);\n"
        "        for (uint j = 0u; j < N; j++) gt2 = df_add(gt2, df_two_prod(Fb[i * N + j], J_s[j]));\n"
        "        float gt = gt2.hi;\n"
        "        float jp = J_s[i] * E_ref, gp = gt * E_ref;\n"
        "        float qp = df_sub(df_make(J_s[i]), gt2).hi * E_ref;\n"
        "        uint bt = (p.has_bct != 0u) ? bct_g[bn + i] : 0u;\n"
        "        float tp;\n"
        "        if (bt == 0u) {\n"
        "            tp = bcv_g[bn + i];\n"
        "        } else if (bt == 1u) {\n"
        "            float ei = eps_g[bn + i];\n"
        "            float ebt = J_s[i] + ((1.0f - ei) / ei) * (bcv_g[bn + i] / E_ref);\n"
        "            if (!(ebt > 0.0f)) { set_st(st, ST_RANGE); tp = 0.0f; }\n"
        "            else tp = T_ref * sqrt(sqrt(ebt));\n"
        "        } else {\n"
        "            float ei = eps_g[bn + i];\n"
        "            float ht = (hc_g[bn + i] * T_ref) / E_ref;\n"
        "            float tin = ti_g[bn + i] / T_ref;\n"
        "            float qgt = bcv_g[bn + i] / E_ref;\n"
        "            float rq = ei * gt + ht * tin + qgt;\n"
        "            if (!(rq > 0.0f)) { set_st(st, ST_RANGE); tp = 0.0f; }\n"
        "            else tp = T_ref * solve_conv_quartic_g(ei, ht, rq, tau_s[i]);\n"
        "        }\n"
        "        if (!isfinite(jp) || !isfinite(qp) || !isfinite(tp) || (p.has_gout != 0u && !isfinite(gp))) set_st(st, ST_RANGE);\n"
        "        j_out[bn + i] = jp; q_out[bn + i] = qp; t_out[bn + i] = tp;\n"
        "        if (p.has_gout != 0u) g_out[bn + i] = gp;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void th_rad_solve_sg128(\n"
        "    device const float *vf [[buffer(0)]], device const float *area [[buffer(1)]],\n"
        "    device const float *eps_g [[buffer(2)]], device const uint *bct_g [[buffer(3)]],\n"
        "    device const float *bcv_g [[buffer(4)]], device const float *hc_g [[buffer(5)]],\n"
        "    device const float *ti_g [[buffer(6)]], device float *j_out [[buffer(7)]],\n"
        "    device float *q_out [[buffer(8)]], device float *t_out [[buffer(9)]],\n"
        "    device float *g_out [[buffer(10)]], device float *M_all [[buffer(11)]],\n"
        "    device ThStat *st [[buffer(12)]], constant ThRadP &p [[buffer(13)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]], uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]], uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    // Disjoint-lifetime TG SRAM: G_s=s_P[0..127], rho_s=s_P[128..255], dJ_s=s_P[0..127] (10.1 KiB -> 3 TGs/core!)\n"
        "    alignas(16) threadgroup float s_P[128u * 16u];\n"
        "    threadgroup float J_s[128u], rhs_s[128u], tau_s[128u];\n"
        "    threadgroup uint piv_s[128u], red_u[16u];\n"
        "    threadgroup float red_f[16u];\n"
        "    rad_solve_sg_body<128u>(vf, area, eps_g, bct_g, bcv_g, hc_g, ti_g, j_out, q_out, t_out, g_out,\n"
        "        M_all, st, p, s_P, J_s, s_P, rhs_s, s_P, tau_s, s_P + 128u, piv_s, red_f, red_u, tg_id, sg_id, sgl, tid, tgs);\n"
        "}\n"
        "\n"
        "kernel void th_rad_solve_sg256(\n"
        "    device const float *vf [[buffer(0)]], device const float *area [[buffer(1)]],\n"
        "    device const float *eps_g [[buffer(2)]], device const uint *bct_g [[buffer(3)]],\n"
        "    device const float *bcv_g [[buffer(4)]], device const float *hc_g [[buffer(5)]],\n"
        "    device const float *ti_g [[buffer(6)]], device float *j_out [[buffer(7)]],\n"
        "    device float *q_out [[buffer(8)]], device float *t_out [[buffer(9)]],\n"
        "    device float *g_out [[buffer(10)]], device float *M_all [[buffer(11)]],\n"
        "    device ThStat *st [[buffer(12)]], constant ThRadP &p [[buffer(13)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]], uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]], uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    alignas(16) threadgroup float s_P[256u * 16u];\n"
        "    threadgroup float J_s[256u], rhs_s[256u], tau_s[256u];\n"
        "    threadgroup uint piv_s[256u], red_u[16u];\n"
        "    threadgroup float red_f[16u];\n"
        "    rad_solve_sg_body<256u>(vf, area, eps_g, bct_g, bcv_g, hc_g, ti_g, j_out, q_out, t_out, g_out,\n"
        "        M_all, st, p, s_P, J_s, s_P, rhs_s, s_P, tau_s, s_P + 256u, piv_s, red_f, red_u, tg_id, sg_id, sgl, tid, tgs);\n"
        "}\n"
        "\n"
        "// ---------------- Status-First Universal Summary Reduction ----------------\n"
        "kernel void th_summary_f32(\n"
        "    device const float *val_buf [[buffer(0)]],\n"
        "    device const float *tot_buf [[buffer(1)]],\n"
        "    device const float *w_buf [[buffer(2)]],\n"
        "    device ThStat *st [[buffer(3)]],\n"
        "    device uint *sum_out [[buffer(4)]],\n"
        "    constant uint4 &cfg0 [[buffer(5)]],\n"
        "    constant uint4 &cfg1 [[buffer(6)]],\n"
        "    uint tid [[thread_position_in_threadgroup]],\n"
        "    uint tgs [[threads_per_threadgroup]]) {\n"
        "    // cfg0 = {val_start, val_cnt, tot_start, tot_cnt}\n"
        "    // cfg1 = {abs_tot, has_w, has_sum, item_cnt}\n"
        "    uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    if (sf != 0u) {\n"
        "        if (tid == 0u) {\n"
        "            st->total = 0.0f; st->ssq = ThSsq{0.0f, 0.0f}; st->peak = 0.0f; st->count = 0u;\n"
        "            if (cfg1.z != 0u) write_summary_words(sum_out, sf, 0u, 0.0f, 0.0f, 0.0f);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    ThSsq lsq = ThSsq{0.0f, 0.0f};\n"
        "    float lpk = 0.0f, ltot = 0.0f;\n"
        "    for (uint i = tid; i < cfg0.y; i += tgs) {\n"
        "        float v = val_buf[cfg0.x + i];\n"
        "        if (isfinite(v)) {\n"
        "            float av = fabs(v);\n"
        "            if (av > lpk) lpk = av;\n"
        "            lsq = ssq_add(lsq, v);\n"
        "        }\n"
        "    }\n"
        "    for (uint i = tid; i < cfg0.w; i += tgs) {\n"
        "        float v = tot_buf[cfg0.z + i];\n"
        "        if (isfinite(v)) {\n"
        "            float tv = (cfg1.x != 0u) ? fabs(v) : v;\n"
        "            if (cfg1.y != 0u) tv *= w_buf[cfg0.z + i];\n"
        "            ltot += tv;\n"
        "        }\n"
        "    }\n"
        "    threadgroup ThSsq s_sq[256u];\n"
        "    threadgroup float s_pk[256u], s_tot[256u];\n"
        "    s_sq[tid] = lsq; s_pk[tid] = lpk; s_tot[tid] = ltot;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        ThSsq msq = ThSsq{0.0f, 0.0f};\n"
        "        float mpk = 0.0f, mtot = 0.0f;\n"
        "        for (uint t = 0u; t < tgs; t++) {\n"
        "            msq = ssq_merge(msq, s_sq[t]);\n"
        "            if (s_pk[t] > mpk) mpk = s_pk[t];\n"
        "            mtot += s_tot[t];\n"
        "        }\n"
        "        st->total = mtot; st->ssq = msq; st->peak = mpk; st->count = cfg1.w;\n"
        "        float rms = (cfg0.y > 0u && msq.sc > 0.0f) ? (msq.sc * sqrt(msq.ss / (float)cfg0.y)) : 0.0f;\n"
        "        if (cfg1.z != 0u) write_summary_words(sum_out, 0u, cfg1.w, mtot, rms, mpk);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Pipeline Cache, MTLSharedEvent Scratch Pool & HETERO Calibration
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_VLE_PREP,
    K_VLE_SOLVE_C16,
    K_VLE_SOLVE_C32,
    K_CHEM_PREP_RXNS,
    K_CHEM_SOLVE,
    K_REACTOR_SG16,
    K_REACTOR_SG32,
    K_TRANS_PREP,
    K_TRANS_SOLVE_K16,
    K_TRANS_SOLVE_K32,
    K_GIBBS_PREP,
    K_GIBBS_SOLVE_TP_K16,
    K_GIBBS_SOLVE_TP_K32,
    K_GIBBS_SOLVE_SMALL,
    K_GIBBS_SOLVE_GEN,
    K_RAD_CHECK_VF,
    K_RAD_SOLVE_SRAM,
    K_RAD_SOLVE_SG128,
    K_RAD_SOLVE_SG256,
    K_RAD_SOLVE_BLOCKED,
    K_SUMMARY_F32,
    K_COUNT
};

static const char *const k_th_names[K_COUNT] = {
    "th_zero_u32",       "th_vle_prep",         "th_vle_solve_c16",
    "th_vle_solve_c32",  "th_chem_prep_rxns",   "th_chem_solve",
    "th_reactor_sg16",   "th_reactor_sg32",     "th_trans_prep",
    "th_trans_solve_k16","th_trans_solve_k32",  "th_gibbs_prep",
    "th_gibbs_solve_tp_k16", "th_gibbs_solve_tp_k32", "th_gibbs_solve_small",
    "th_gibbs_solve_gen", "th_rad_check_shared_vf", "th_rad_solve_sram",
    "th_rad_solve_sg128", "th_rad_solve_sg256", "th_rad_solve_blocked",
    "th_summary_f32",
};

typedef struct th_gpu_cache {
    __strong id<MTLDevice> dev;
    __strong id<MTLLibrary> lib;
    __strong id<MTLComputePipelineState> pso[K_COUNT];
    struct th_gpu_cache *next;
} th_gpu_cache;

static pthread_mutex_t g_th_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static th_gpu_cache *g_th_cache_head = NULL;

static void clear_th_cache(th_gpu_cache *c)
{
    if (c == NULL) return;
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
    c->lib = nil;
    c->dev = nil;
}

static th_gpu_cache *get_th_gpu_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_th_cache_lock);
    for (th_gpu_cache *p = g_th_cache_head; p != NULL; p = p->next) {
        if (p->dev == dev) {
            pthread_mutex_unlock(&g_th_cache_lock);
            return p;
        }
    }
    NSString *src = [[th_metal_source_part1()
        stringByAppendingString:th_metal_source_part2()]
        stringByAppendingString:th_metal_source_part3()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_1;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile thermo Metal library");
        pthread_mutex_unlock(&g_th_cache_lock);
        return NULL;
    }
    th_gpu_cache *node = (th_gpu_cache *)calloc(1u, sizeof(th_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msz, "out of memory allocating thermo GPU cache");
        pthread_mutex_unlock(&g_th_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;
    int ok = 1;
    for (int i = 0; i < K_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:k_th_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            set_msg(msg, msz, "missing thermo Metal kernel function");
            ok = 0;
            break;
        }
        node->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (node->pso[i] == nil) {
            set_msg(msg, msz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "failed to build thermo compute pipeline");
            ok = 0;
            break;
        }
    }
    if (!ok) {
        clear_th_cache(node);
        free(node);
        pthread_mutex_unlock(&g_th_cache_lock);
        return NULL;
    }
    node->next = g_th_cache_head;
    g_th_cache_head = node;
    pthread_mutex_unlock(&g_th_cache_lock);
    return node;
}

static inline int pso_fits(const th_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k] != nil && c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

static inline int pso_fits_sg32(const th_gpu_cache *c, int k, uint32_t tg)
{
    return pso_fits(c, k, tg) && c->pso[k].threadExecutionWidth == 32u;
}

enum { SC_0 = 0, SC_1, SC_2, SC_DUMMY, SC_PRIV_COUNT };
enum { SH_STAT = 0, SH_COUNT };

typedef struct th_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} th_need;

@interface BmThermoScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmThermoScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

@interface BmThermoScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmThermoScratch *> *_free;
}
- (BmThermoScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmThermoScratch *)sc;
@end

@implementation BmThermoScratchPool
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
- (BmThermoScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmThermoScratch *picked = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmThermoScratch *cand = _free[i];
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
    BmThermoScratch *sc = [[BmThermoScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = ev;
    sc.doneSig = 0ull;
    return sc;
}
- (void)recycle:(BmThermoScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < TH_POOL_KEEP) {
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

static int sc_prepare(BmThermoScratch *sc, id<MTLDevice> dev,
                      const th_need *need)
{
    size_t total = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > TH_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > TH_SCRATCH_MAX_TOTAL - total) return 0;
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
    THOP_VLE = 0,
    THOP_CHEM = 1,
    THOP_REACTOR = 2,
    THOP_TRANS = 3,
    THOP_GIBBS = 4,
    THOP_RAD = 5,
    THOP_COUNT = 6
};

#define TH_HETERO_SLOTS 8u

typedef struct th_hetero_track {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double frac;
} th_hetero_track;

struct bm_gpu_thermo {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    th_gpu_cache *cache;
    BmThermoScratchPool *pool;
    bm_thermo_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    th_hetero_track tracks[THOP_COUNT][TH_HETERO_SLOTS];
    uint32_t next_evict[THOP_COUNT];
};

static pthread_mutex_t g_thermo_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static th_gpu_cache *lazy_cache_build(bm_gpu_thermo *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    th_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_thermo_build_lock);
    if (c->cache == NULL) {
        th_gpu_cache *built = get_th_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    th_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_thermo_build_lock);
    return out;
}

static th_gpu_cache *lazy_cache_get(const bm_gpu_thermo *ctx_in)
{
    return lazy_cache_build((bm_gpu_thermo *)ctx_in, NULL, 0u);
}

static inline uint64_t th_shape_key(uint32_t op, uint64_t a, uint64_t b,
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

static th_hetero_track *hetero_find_locked(bm_gpu_thermo *ctx, uint32_t op,
                                           uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < TH_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % TH_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    th_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

static double hetero_choose_frac(bm_gpu_thermo *ctx, uint32_t op, uint64_t key,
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
    th_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    double f = tr->frac;
    if (tr->calls == 0u) {
        *is_probe_out = 1;
        *force_int_out = 1;
        f = init_frac;
    } else if (tr->calls == 1u) {
        *is_probe_out = 2;
        f = 1.0;
    } else if (tr->calls == 2u && tr->gpu_alone_ns > 0.0 &&
               tr->gpu_alone_ns < 1000000.0 &&
               tr->cpu_rate >= 0.35 * tr->gpu_rate) {
        *is_probe_out = 2;
        f = 0.0;
    } else if (tr->calls < TH_HETERO_CAL_CALLS + 1u) {
        *is_probe_out = 1;
        *force_int_out = 1;
        if (f <= 0.0 || f >= 1.0) f = init_frac;
    } else if (tr->recal != 0u) {
        *is_probe_out = 1;
        *force_int_out = 1;
        if (f <= 0.0) f = TH_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = init_frac;
    } else if (tr->calls == TH_HETERO_ALONE_TICK) {
        *is_probe_out = 2;
        f = 1.0;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_thermo *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    th_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    tr->calls++;
    tr->recal = ((tr->calls & (TH_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;

    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            tr->gpu_rate = tr->gpu_rate <= 0.0
                               ? r
                               : (1.0 - TH_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     TH_HETERO_RATE_ALPHA * r;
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
            tr->cpu_rate = tr->cpu_rate <= 0.0
                               ? r
                               : (1.0 - TH_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     TH_HETERO_RATE_ALPHA * r;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    if (!(g_ns > 0.0 && c_ns > 0.0)) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    double oh = (double)TH_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns > oh ? (g_ns - 0.5 * oh) : g_ns;
        double gr = (double)g_items / eff_g;
        if (tr->calls <= TH_HETERO_CAL_CALLS || tr->gpu_rate <= 0.0 ||
            gr > tr->gpu_rate * TH_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * TH_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - TH_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           TH_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->calls <= TH_HETERO_CAL_CALLS || tr->cpu_rate <= 0.0 ||
            cr > tr->cpu_rate * TH_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * TH_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - TH_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           TH_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < TH_HETERO_MIN_FRAC) nf = 0.0;
        else if (nf > TH_HETERO_MAX_FRAC) nf = 1.0;
        if (tr->gpu_alone_ns > 0.0 && nf >= 0.70 &&
            wall_ns > tr->gpu_alone_ns * 1.02 &&
            (tr->cpu_alone_ns <= 0.0 || tr->gpu_alone_ns < tr->cpu_alone_ns)) {
            nf = 1.0;
        }
        if (tr->cpu_alone_ns > 0.0 && wall_ns > tr->cpu_alone_ns * 1.02 &&
            (tr->gpu_alone_ns <= 0.0 || tr->cpu_alone_ns <= tr->gpu_alone_ns)) {
            nf = 0.0;
        }
        if (tr->calls <= TH_HETERO_CAL_CALLS ||
            fabs(nf - tr->frac) >= TH_HETERO_HYSTERESIS || tr->frac <= 0.0 ||
            tr->frac >= 1.0) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static uint32_t choose_aligned_split(uint32_t total, double frac, uint64_t step,
                                     int force_interior)
{
    if (total <= 1u || step == 0ull || step >= (uint64_t)total) return total;
    if (frac <= 0.0) return 0u;
    if (frac >= 1.0) return total;
    uint64_t max_k = ((uint64_t)total - 1ull) / step;
    if (max_k == 0ull) return total;
    if (force_interior) {
        double raw = (frac * (double)total) / (double)step;
        uint64_t k = (uint64_t)(raw + 0.5);
        if (k < 1ull) k = 1ull;
        if (k > max_k) k = max_k;
        return (uint32_t)(k * step);
    }
    const double inv_g = 1.0 / frac;
    const double inv_c = 1.0 / (1.0 - frac);
    uint32_t best_g = total;
    double best_t = (double)total * inv_g;
    double t_cpu = (double)total * inv_c;
    if (t_cpu < best_t) {
        best_t = t_cpu;
        best_g = 0u;
    }
    uint64_t k_est = (uint64_t)((frac * (double)total) / (double)step);
    uint64_t k_lo = (k_est > 1ull) ? (k_est - 1ull) : 1ull;
    uint64_t k_hi = (k_est + 2ull < max_k) ? (k_est + 2ull) : max_k;
    for (uint64_t k = k_lo; k <= k_hi; k++) {
        uint32_t g = (uint32_t)(k * step);
        double tg = (double)g * inv_g;
        double tc = (double)(total - g) * inv_c;
        double tm = tg > tc ? tg : tc;
        if (tm < best_t) {
            best_t = tm;
            best_g = g;
        }
    }
    return best_g;
}

bm_status bm_gpu_thermo_create(void *device, void *queue, bm_thermo_mode mode,
                               bm_gpu_thermo **out, char *message,
                               size_t message_size)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_thermo_mode");
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev == nil && q != nil) dev = q.device;
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                set_msg(message, message_size, "no Metal device available");
                return BM_ERR_METAL;
            }
        }
        if (q != nil && q.device != dev) {
            set_msg(message, message_size, "queue device mismatch");
            return BM_ERR_ARG;
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size, "failed to create command queue");
                return BM_ERR_METAL;
            }
        }
        BmThermoScratchPool *pool = [[BmThermoScratchPool alloc] init];
        if (pool == nil) {
            set_msg(message, message_size, "failed to create scratch pool");
            return BM_ERR_MEMORY;
        }
        bm_gpu_thermo *ctx = (bm_gpu_thermo *)calloc(1u, sizeof(bm_gpu_thermo));
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory allocating context");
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
    if (mode != BM_THERMO_CPU && mode != BM_THERMO_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_thermo_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_thermo_free(bm_gpu_thermo *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->cal_lock);
        ctx->pool = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_thermo_set_split(bm_gpu_thermo *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

static inline int any_private_bufs(const bm_thermo_buf *bufs, size_t count)
{
    for (size_t i = 0u; i < count; i++) {
        if (bufs[i].buf != NULL &&
            is_private_buf((__bridge id<MTLBuffer>)bufs[i].buf)) {
            return 1;
        }
    }
    return 0;
}

static inline bm_status validate_sync_mode_bufs(bm_gpu_thermo *ctx,
                                                const bm_thermo_buf *all,
                                                size_t count, int *has_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    int hp = any_private_bufs(all, count);
    if (hp && (ctx->mode == BM_THERMO_CPU || ctx->mode == BM_THERMO_HETERO)) {
        return BM_ERR_ARG;
    }
    if (has_priv_out != NULL) *has_priv_out = hp;
    return BM_OK;
}

static inline void *shared_ptr(bm_thermo_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (uint8_t *)mb.contents + b.off;
}

static bm_status wait_cb_sc(id<MTLCommandBuffer> cb, BmThermoScratch *sc,
                            int want_gpu_ts, double *gpu_ns_out)
{
    const uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sc.doneSig) {
        if (bm_cpu_now_ns() - t0 > TH_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    if (want_gpu_ts) {
        [cb waitUntilCompleted];
        if (gpu_ns_out != NULL) {
            CFTimeInterval s = cb.GPUStartTime, e = cb.GPUEndTime;
            *gpu_ns_out = (e > s) ? (e - s) * 1e9 : 0.0;
        }
    } else if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc,
                         const th_gpu_cache *c, id<MTLBuffer> buf, size_t off,
                         uint32_t count)
{
    if (count == 0u) return;
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&count length:sizeof(count) atIndex:1];
    uint32_t n4 = div_up(count, 4u);
    uint32_t tg = n4 < 256u ? n4 : 256u;
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n4, tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void enc_summary_f32(id<MTLComputeCommandEncoder> enc,
                            const th_gpu_cache *c, id<MTLBuffer> val_b,
                            size_t val_off, id<MTLBuffer> tot_b, size_t tot_off,
                            id<MTLBuffer> w_b, size_t w_off,
                            id<MTLBuffer> st_b, id<MTLBuffer> sum_b,
                            size_t sum_off, id<MTLBuffer> dum,
                            uint32_t val_start, uint32_t val_cnt,
                            uint32_t tot_start, uint32_t tot_cnt,
                            uint32_t abs_tot, uint32_t has_w,
                            uint32_t item_cnt)
{
    uint32_t cfg0[4] = {val_start, val_cnt, tot_start, tot_cnt};
    uint32_t cfg1[4] = {abs_tot, has_w, sum_b != nil ? 1u : 0u, item_cnt};
    [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
    [enc setBuffer:val_b offset:val_off atIndex:0];
    [enc setBuffer:tot_b offset:tot_off atIndex:1];
    [enc setBuffer:w_b != nil ? w_b : dum offset:w_b != nil ? w_off : 0u atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBuffer:sum_b != nil ? sum_b : dum offset:sum_b != nil ? sum_off : 0u atIndex:4];
    [enc setBytes:cfg0 length:sizeof(cfg0) atIndex:5];
    [enc setBytes:cfg1 length:sizeof(cfg1) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static inline void merge_ssq_host(double sc0, double ss0, double sc1,
                                  double ss1, double *sc_out, double *ss_out)
{
    if (sc1 == 0.0) { *sc_out = sc0; *ss_out = ss0; return; }
    if (sc0 == 0.0) { *sc_out = sc1; *ss_out = ss1; return; }
    if (sc1 > sc0) {
        double r = sc0 / sc1;
        *sc_out = sc1;
        *ss_out = ss1 + ss0 * (r * r);
    } else {
        double r = sc1 / sc0;
        *sc_out = sc0;
        *ss_out = ss0 + ss1 * (r * r);
    }
}

// ---------------------------------------------------------------------------
// Composable Single-Command-Buffer Metal _encode Implementations (Pillars 1-6)
// ---------------------------------------------------------------------------

// 1. VLE Flash _encode
static bm_status encode_vle_internal(
    bm_gpu_thermo *ctx, id<MTLCommandBuffer> cb, bm_thermo_buf tc,
    bm_thermo_buf pc, bm_thermo_buf omega, bm_thermo_buf kij,
    bm_thermo_buf temp, bm_thermo_buf pres, bm_thermo_buf z_feed,
    bm_thermo_buf beta_out, bm_thermo_buf x_out, bm_thermo_buf y_out,
    bm_thermo_buf z_l_out, bm_thermo_buf z_v_out, bm_thermo_buf fug_err_out,
    bm_thermo_buf summary, const bm_thermo_vle_params *params, uint32_t b_start,
    uint32_t b_end, int want_summary, BmThermoScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_thermo_vle_params_check(params);
    if (st != BM_OK) return st;

    const uint32_t B = params->batch, C = params->n_comp;
    const size_t b4 = (size_t)B * 4u, bc4 = (size_t)B * C * 4u;
    const size_t c4 = (size_t)C * 4u, cc4 = (size_t)C * C * 4u;

    id<MTLBuffer> tc_b = (__bridge id<MTLBuffer>)tc.buf;
    id<MTLBuffer> pc_b = (__bridge id<MTLBuffer>)pc.buf;
    id<MTLBuffer> om_b = (__bridge id<MTLBuffer>)omega.buf;
    id<MTLBuffer> kj_b = (__bridge id<MTLBuffer>)kij.buf;
    id<MTLBuffer> tp_b = (__bridge id<MTLBuffer>)temp.buf;
    id<MTLBuffer> pr_b = (__bridge id<MTLBuffer>)pres.buf;
    id<MTLBuffer> zf_b = (__bridge id<MTLBuffer>)z_feed.buf;
    id<MTLBuffer> bo_b = (__bridge id<MTLBuffer>)beta_out.buf;
    id<MTLBuffer> xo_b = (__bridge id<MTLBuffer>)x_out.buf;
    id<MTLBuffer> yo_b = (__bridge id<MTLBuffer>)y_out.buf;
    id<MTLBuffer> zl_b = (__bridge id<MTLBuffer>)z_l_out.buf;
    id<MTLBuffer> zv_b = (__bridge id<MTLBuffer>)z_v_out.buf;
    id<MTLBuffer> fe_b = (__bridge id<MTLBuffer>)fug_err_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, tc_b, tc.off, c4) ||
        !check_range(ctx->dev, pc_b, pc.off, c4) ||
        !check_range(ctx->dev, om_b, omega.off, c4) ||
        !check_range(ctx->dev, tp_b, temp.off, b4) ||
        !check_range(ctx->dev, pr_b, pres.off, b4) ||
        !check_range(ctx->dev, zf_b, z_feed.off, bc4) ||
        !check_range(ctx->dev, bo_b, beta_out.off, b4) ||
        !check_range(ctx->dev, xo_b, x_out.off, bc4) ||
        !check_range(ctx->dev, yo_b, y_out.off, bc4)) {
        return BM_ERR_ARG;
    }
    if (kj_b != nil && !check_range(ctx->dev, kj_b, kij.off, cc4)) return BM_ERR_ARG;
    if (zl_b != nil && !check_range(ctx->dev, zl_b, z_l_out.off, b4)) return BM_ERR_ARG;
    if (zv_b != nil && !check_range(ctx->dev, zv_b, z_v_out.off, b4)) return BM_ERR_ARG;
    if (fe_b != nil && !check_range(ctx->dev, fe_b, fug_err_out.off, b4)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, TH_SUM_BYTES)) return BM_ERR_ARG;

    th_mtl_range outs[7] = {
        {bo_b, beta_out.off, b4},
        {xo_b, x_out.off, bc4},
        {yo_b, y_out.off, bc4},
        {zl_b, z_l_out.off, zl_b != nil ? b4 : 0u},
        {zv_b, z_v_out.off, zv_b != nil ? b4 : 0u},
        {fe_b, fug_err_out.off, fe_b != nil ? b4 : 0u},
        {sm_b, summary.off, sm_b != nil ? TH_SUM_BYTES : 0u},
    };
    th_mtl_range ins[7] = {
        {tc_b, tc.off, c4}, {pc_b, pc.off, c4}, {om_b, omega.off, c4},
        {kj_b, kij.off, kj_b != nil ? cc4 : 0u},
        {tp_b, temp.off, b4}, {pr_b, pres.off, b4}, {zf_b, z_feed.off, bc4},
    };
    if (check_mtl_overlaps(outs, 7u, ins, 7u)) return BM_ERR_ARG;

    const th_gpu_cache *c = lazy_cache_get(ctx);
    int k_solve = (C <= 16u) ? K_VLE_SOLVE_C16 : K_VLE_SOLVE_C32;
    if (!pso_fits(c, K_ZERO_U32, 256u) || !pso_fits(c, K_VLE_PREP, 128u) ||
        !pso_fits(c, k_solve, TH_TG) || !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_METAL;
    }

    const uint32_t span = b_end - b_start;
    th_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(ThStatHost);
    need.priv[SC_0] = c4;
    need.priv[SC_1] = cc4;
    need.priv[SC_DUMMY] = 64u;

    BmThermoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(ThStatHost) / 4u));

    ThVleP vp = {
        b_start, b_end, C, (params->eos == BM_THERMO_EOS_PR) ? 1u : 0u,
        params->max_iters > 0u ? params->max_iters : 100u,
        kj_b != nil ? 1u : 0u, zl_b != nil ? 1u : 0u, zv_b != nil ? 1u : 0u,
        fe_b != nil ? 1u : 0u, sm_b != nil ? 1u : 0u, 0u, 0u,
        params->tol > 0.0f ? params->tol : 1e-5f, 0.0f, 0.0f, 0.0f
    };

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    [enc setComputePipelineState:c->pso[K_VLE_PREP]];
    [enc setBuffer:tc_b offset:tc.off atIndex:0];
    [enc setBuffer:pc_b offset:pc.off atIndex:1];
    [enc setBuffer:om_b offset:omega.off atIndex:2];
    [enc setBuffer:kj_b != nil ? kj_b : dum offset:kj_b != nil ? kij.off : 0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:5];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:6];
    [enc setBytes:&vp length:sizeof(vp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[k_solve]];
    [enc setBuffer:tc_b offset:tc.off atIndex:0];
    [enc setBuffer:pc_b offset:pc.off atIndex:1];
    [enc setBuffer:om_b offset:omega.off atIndex:2];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:4];
    [enc setBuffer:tp_b offset:temp.off atIndex:5];
    [enc setBuffer:pr_b offset:pres.off atIndex:6];
    [enc setBuffer:zf_b offset:z_feed.off atIndex:7];
    [enc setBuffer:bo_b offset:beta_out.off atIndex:8];
    [enc setBuffer:xo_b offset:x_out.off atIndex:9];
    [enc setBuffer:yo_b offset:y_out.off atIndex:10];
    [enc setBuffer:zl_b != nil ? zl_b : dum offset:zl_b != nil ? z_l_out.off : 0u atIndex:11];
    [enc setBuffer:zv_b != nil ? zv_b : dum offset:zv_b != nil ? z_v_out.off : 0u atIndex:12];
    [enc setBuffer:fe_b != nil ? fe_b : dum offset:fe_b != nil ? fug_err_out.off : 0u atIndex:13];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:14];
    [enc setBytes:&vp length:sizeof(vp) atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(span, TH_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TH_TG, 1u, 1u)];

    if (want_summary || sm_b != nil) {
        enc_summary_f32(enc, c, bo_b, beta_out.off, bo_b, beta_out.off,
                        nil, 0u, sc->_sh[SH_STAT], sm_b, summary.off, dum,
                        b_start, span, b_start, span, 0u, 0u, span);
    }

    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_thermo_vle_flash_f32_encode(
    bm_gpu_thermo *ctx, void *cb, bm_thermo_buf tc, bm_thermo_buf pc,
    bm_thermo_buf omega, bm_thermo_buf kij, bm_thermo_buf temp,
    bm_thermo_buf pres, bm_thermo_buf z_feed, bm_thermo_buf beta_out,
    bm_thermo_buf x_out, bm_thermo_buf y_out, bm_thermo_buf z_l_out,
    bm_thermo_buf z_v_out, bm_thermo_buf fug_err_out, bm_thermo_buf summary,
    const bm_thermo_vle_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_vle_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, tc, pc, omega, kij, temp,
            pres, z_feed, beta_out, x_out, y_out, z_l_out, z_v_out, fug_err_out,
            summary, params, 0u, params->batch, summary.buf != NULL ? 1 : 0,
            NULL);
    }
}

// 2. Chemical Rates _encode
static bm_status encode_chem_internal(
    bm_gpu_thermo *ctx, id<MTLCommandBuffer> cb, bm_thermo_buf nasa7,
    bm_thermo_buf mw, bm_thermo_buf nu_fwd, bm_thermo_buf nu_rev,
    bm_thermo_buf arrh, bm_thermo_buf rxn_type, bm_thermo_buf tb_eff,
    bm_thermo_buf arrh_low, bm_thermo_buf troe, bm_thermo_buf temp,
    bm_thermo_buf pres, bm_thermo_buf y_mass, bm_thermo_buf wdot_out,
    bm_thermo_buf cp_out, bm_thermo_buf h_out, bm_thermo_buf s_out,
    bm_thermo_buf g_out, bm_thermo_buf qdot_out, bm_thermo_buf summary,
    const bm_thermo_chem_params *params, uint32_t b_start, uint32_t b_end,
    int want_summary, BmThermoScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_thermo_chem_params_check(params);
    if (st != BM_OK) return st;

    const uint32_t B = params->batch, K = params->n_species, R = params->n_rxns;
    const size_t n7_len = (size_t)K * BM_THERMO_NASA7_STRIDE * 4u;
    const size_t k4 = (size_t)K * 4u, rk4 = (size_t)R * K * 4u;
    const size_t r3 = (size_t)R * 3u * 4u, r4 = (size_t)R * 4u * 4u;
    const size_t r1 = (size_t)R * 4u, b4 = (size_t)B * 4u;
    const size_t bk4 = (size_t)B * K * 4u, br4 = (size_t)B * R * 4u;

    id<MTLBuffer> n7_b = (__bridge id<MTLBuffer>)nasa7.buf;
    id<MTLBuffer> mw_b = (__bridge id<MTLBuffer>)mw.buf;
    id<MTLBuffer> nf_b = (__bridge id<MTLBuffer>)nu_fwd.buf;
    id<MTLBuffer> nr_b = (__bridge id<MTLBuffer>)nu_rev.buf;
    id<MTLBuffer> ar_b = (__bridge id<MTLBuffer>)arrh.buf;
    id<MTLBuffer> rt_b = (__bridge id<MTLBuffer>)rxn_type.buf;
    id<MTLBuffer> tb_b = (__bridge id<MTLBuffer>)tb_eff.buf;
    id<MTLBuffer> al_b = (__bridge id<MTLBuffer>)arrh_low.buf;
    id<MTLBuffer> tr_b = (__bridge id<MTLBuffer>)troe.buf;
    id<MTLBuffer> tp_b = (__bridge id<MTLBuffer>)temp.buf;
    id<MTLBuffer> pr_b = (__bridge id<MTLBuffer>)pres.buf;
    id<MTLBuffer> ym_b = (__bridge id<MTLBuffer>)y_mass.buf;
    id<MTLBuffer> wd_b = (__bridge id<MTLBuffer>)wdot_out.buf;
    id<MTLBuffer> cp_b = (__bridge id<MTLBuffer>)cp_out.buf;
    id<MTLBuffer> ho_b = (__bridge id<MTLBuffer>)h_out.buf;
    id<MTLBuffer> so_b = (__bridge id<MTLBuffer>)s_out.buf;
    id<MTLBuffer> go_b = (__bridge id<MTLBuffer>)g_out.buf;
    id<MTLBuffer> qo_b = (__bridge id<MTLBuffer>)qdot_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, n7_b, nasa7.off, n7_len) ||
        !check_range(ctx->dev, mw_b, mw.off, k4) ||
        !check_range(ctx->dev, nf_b, nu_fwd.off, rk4) ||
        !check_range(ctx->dev, nr_b, nu_rev.off, rk4) ||
        !check_range(ctx->dev, ar_b, arrh.off, r3) ||
        !check_range(ctx->dev, tp_b, temp.off, b4) ||
        !check_range(ctx->dev, pr_b, pres.off, b4) ||
        !check_range(ctx->dev, ym_b, y_mass.off, bk4) ||
        !check_range(ctx->dev, wd_b, wdot_out.off, bk4)) {
        return BM_ERR_ARG;
    }
    if (rt_b != nil && !check_range(ctx->dev, rt_b, rxn_type.off, r1)) return BM_ERR_ARG;
    if (tb_b != nil && !check_range(ctx->dev, tb_b, tb_eff.off, rk4)) return BM_ERR_ARG;
    if (al_b != nil && !check_range(ctx->dev, al_b, arrh_low.off, r3)) return BM_ERR_ARG;
    if (tr_b != nil && !check_range(ctx->dev, tr_b, troe.off, r4)) return BM_ERR_ARG;
    if (cp_b != nil && !check_range(ctx->dev, cp_b, cp_out.off, bk4)) return BM_ERR_ARG;
    if (ho_b != nil && !check_range(ctx->dev, ho_b, h_out.off, bk4)) return BM_ERR_ARG;
    if (so_b != nil && !check_range(ctx->dev, so_b, s_out.off, bk4)) return BM_ERR_ARG;
    if (go_b != nil && !check_range(ctx->dev, go_b, g_out.off, bk4)) return BM_ERR_ARG;
    if (qo_b != nil && !check_range(ctx->dev, qo_b, qdot_out.off, br4)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, TH_SUM_BYTES)) return BM_ERR_ARG;

    th_mtl_range outs[7] = {
        {wd_b, wdot_out.off, bk4},
        {cp_b, cp_out.off, cp_b != nil ? bk4 : 0u},
        {ho_b, h_out.off, ho_b != nil ? bk4 : 0u},
        {so_b, s_out.off, so_b != nil ? bk4 : 0u},
        {go_b, g_out.off, go_b != nil ? bk4 : 0u},
        {qo_b, qdot_out.off, qo_b != nil ? br4 : 0u},
        {sm_b, summary.off, sm_b != nil ? TH_SUM_BYTES : 0u},
    };
    th_mtl_range ins[12] = {
        {n7_b, nasa7.off, n7_len}, {mw_b, mw.off, k4}, {nf_b, nu_fwd.off, rk4},
        {nr_b, nu_rev.off, rk4}, {ar_b, arrh.off, r3},
        {rt_b, rxn_type.off, rt_b != nil ? r1 : 0u},
        {tb_b, tb_eff.off, tb_b != nil ? rk4 : 0u},
        {al_b, arrh_low.off, al_b != nil ? r3 : 0u},
        {tr_b, troe.off, tr_b != nil ? r4 : 0u},
        {tp_b, temp.off, b4}, {pr_b, pres.off, b4}, {ym_b, y_mass.off, bk4},
    };
    if (check_mtl_overlaps(outs, 7u, ins, 12u)) return BM_ERR_ARG;

    const th_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, 256u) || !pso_fits(c, K_CHEM_PREP_RXNS, 256u) ||
        !pso_fits(c, K_CHEM_SOLVE, TH_TG) || !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_METAL;
    }

    const uint32_t span = b_end - b_start;
    th_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(ThStatHost);
    need.priv[SC_0] = (size_t)R * sizeof(ThGpuRxnHost);
    need.priv[SC_DUMMY] = 64u;

    BmThermoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(ThStatHost) / 4u));

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    uint32_t dims4[4] = {K, R, 0u, 0u};
    uint32_t flg4[4] = {rt_b != nil ? 1u : 0u, tb_b != nil ? 1u : 0u,
                        al_b != nil ? 1u : 0u, tr_b != nil ? 1u : 0u};
    [enc setComputePipelineState:c->pso[K_CHEM_PREP_RXNS]];
    [enc setBuffer:n7_b offset:nasa7.off atIndex:0];
    [enc setBuffer:mw_b offset:mw.off atIndex:1];
    [enc setBuffer:nf_b offset:nu_fwd.off atIndex:2];
    [enc setBuffer:nr_b offset:nu_rev.off atIndex:3];
    [enc setBuffer:ar_b offset:arrh.off atIndex:4];
    [enc setBuffer:rt_b != nil ? rt_b : dum offset:rt_b != nil ? rxn_type.off : 0u atIndex:5];
    [enc setBuffer:tb_b != nil ? tb_b : dum offset:tb_b != nil ? tb_eff.off : 0u atIndex:6];
    [enc setBuffer:al_b != nil ? al_b : dum offset:al_b != nil ? arrh_low.off : 0u atIndex:7];
    [enc setBuffer:tr_b != nil ? tr_b : dum offset:tr_b != nil ? troe.off : 0u atIndex:8];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:9];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:10];
    [enc setBytes:dims4 length:sizeof(dims4) atIndex:11];
    [enc setBytes:flg4 length:sizeof(flg4) atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    ThChemP cp = {
        b_start, b_end, K, R,
        rt_b != nil ? 1u : 0u, tb_b != nil ? 1u : 0u,
        al_b != nil ? 1u : 0u, tr_b != nil ? 1u : 0u,
        cp_b != nil ? 1u : 0u, ho_b != nil ? 1u : 0u,
        so_b != nil ? 1u : 0u, go_b != nil ? 1u : 0u,
        qo_b != nil ? 1u : 0u, sm_b != nil ? 1u : 0u, 0u, 0u,
        params->p_ref > 0.0f ? params->p_ref : 101325.0f, 0.0f, 0.0f, 0.0f
    };

    [enc setComputePipelineState:c->pso[K_CHEM_SOLVE]];
    [enc setBuffer:n7_b offset:nasa7.off atIndex:0];
    [enc setBuffer:mw_b offset:mw.off atIndex:1];
    [enc setBuffer:nf_b offset:nu_fwd.off atIndex:2];
    [enc setBuffer:nr_b offset:nu_rev.off atIndex:3];
    [enc setBuffer:tb_b != nil ? tb_b : dum offset:tb_b != nil ? tb_eff.off : 0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:5];
    [enc setBuffer:tp_b offset:temp.off atIndex:6];
    [enc setBuffer:pr_b offset:pres.off atIndex:7];
    [enc setBuffer:ym_b offset:y_mass.off atIndex:8];
    [enc setBuffer:wd_b offset:wdot_out.off atIndex:9];
    [enc setBuffer:cp_b != nil ? cp_b : dum offset:cp_b != nil ? cp_out.off : 0u atIndex:10];
    [enc setBuffer:ho_b != nil ? ho_b : dum offset:ho_b != nil ? h_out.off : 0u atIndex:11];
    [enc setBuffer:so_b != nil ? so_b : dum offset:so_b != nil ? s_out.off : 0u atIndex:12];
    [enc setBuffer:go_b != nil ? go_b : dum offset:go_b != nil ? g_out.off : 0u atIndex:13];
    [enc setBuffer:qo_b != nil ? qo_b : dum offset:qo_b != nil ? qdot_out.off : 0u atIndex:14];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:15];
    [enc setBytes:&cp length:sizeof(cp) atIndex:16];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(span, TH_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TH_TG, 1u, 1u)];

    if (want_summary || sm_b != nil) {
        enc_summary_f32(enc, c, wd_b, wdot_out.off, wd_b, wdot_out.off,
                        nil, 0u, sc->_sh[SH_STAT], sm_b, summary.off, dum,
                        b_start * K, span * K, b_start * K, span * K, 1u, 0u,
                        span);
    }

    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_thermo_chem_rates_f32_encode(
    bm_gpu_thermo *ctx, void *cb, bm_thermo_buf nasa7, bm_thermo_buf mw,
    bm_thermo_buf nu_fwd, bm_thermo_buf nu_rev, bm_thermo_buf arrh,
    bm_thermo_buf rxn_type, bm_thermo_buf tb_eff, bm_thermo_buf arrh_low,
    bm_thermo_buf troe, bm_thermo_buf temp, bm_thermo_buf pres,
    bm_thermo_buf y_mass, bm_thermo_buf wdot_out, bm_thermo_buf cp_out,
    bm_thermo_buf h_out, bm_thermo_buf s_out, bm_thermo_buf g_out,
    bm_thermo_buf qdot_out, bm_thermo_buf summary,
    const bm_thermo_chem_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_chem_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, nasa7, mw, nu_fwd, nu_rev,
            arrh, rxn_type, tb_eff, arrh_low, troe, temp, pres, y_mass,
            wdot_out, cp_out, h_out, s_out, g_out, qdot_out, summary, params,
            0u, params->batch, summary.buf != NULL ? 1 : 0, NULL);
    }
}

// 3. Stiff 0D Implicit Rosenbrock-2 Reactor _encode
static bm_status encode_reactor_internal(
    bm_gpu_thermo *ctx, id<MTLCommandBuffer> cb, bm_thermo_buf nasa7,
    bm_thermo_buf mw, bm_thermo_buf nu_fwd, bm_thermo_buf nu_rev,
    bm_thermo_buf arrh, bm_thermo_buf rxn_type, bm_thermo_buf tb_eff,
    bm_thermo_buf arrh_low, bm_thermo_buf troe, bm_thermo_buf temp_in,
    bm_thermo_buf pres_in, bm_thermo_buf y_in, bm_thermo_buf temp_out,
    bm_thermo_buf pres_out, bm_thermo_buf y_out, bm_thermo_buf h_err_out,
    bm_thermo_buf summary, const bm_thermo_reactor_params *params,
    uint32_t b_start, uint32_t b_end, int want_summary,
    BmThermoScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_thermo_reactor_params_check(params);
    if (st != BM_OK) return st;

    const uint32_t B = params->batch, K = params->n_species, R = params->n_rxns;
    const size_t n7_len = (size_t)K * BM_THERMO_NASA7_STRIDE * 4u;
    const size_t k4 = (size_t)K * 4u, rk4 = (size_t)R * K * 4u;
    const size_t r3 = (size_t)R * 3u * 4u, r4 = (size_t)R * 4u * 4u;
    const size_t r1 = (size_t)R * 4u, b4 = (size_t)B * 4u;
    const size_t bk4 = (size_t)B * K * 4u;

    id<MTLBuffer> n7_b = (__bridge id<MTLBuffer>)nasa7.buf;
    id<MTLBuffer> mw_b = (__bridge id<MTLBuffer>)mw.buf;
    id<MTLBuffer> nf_b = (__bridge id<MTLBuffer>)nu_fwd.buf;
    id<MTLBuffer> nr_b = (__bridge id<MTLBuffer>)nu_rev.buf;
    id<MTLBuffer> ar_b = (__bridge id<MTLBuffer>)arrh.buf;
    id<MTLBuffer> rt_b = (__bridge id<MTLBuffer>)rxn_type.buf;
    id<MTLBuffer> tb_b = (__bridge id<MTLBuffer>)tb_eff.buf;
    id<MTLBuffer> al_b = (__bridge id<MTLBuffer>)arrh_low.buf;
    id<MTLBuffer> tr_b = (__bridge id<MTLBuffer>)troe.buf;
    id<MTLBuffer> ti_b = (__bridge id<MTLBuffer>)temp_in.buf;
    id<MTLBuffer> pi_b = (__bridge id<MTLBuffer>)pres_in.buf;
    id<MTLBuffer> yi_b = (__bridge id<MTLBuffer>)y_in.buf;
    id<MTLBuffer> to_b = (__bridge id<MTLBuffer>)temp_out.buf;
    id<MTLBuffer> po_b = (__bridge id<MTLBuffer>)pres_out.buf;
    id<MTLBuffer> yo_b = (__bridge id<MTLBuffer>)y_out.buf;
    id<MTLBuffer> he_b = (__bridge id<MTLBuffer>)h_err_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, n7_b, nasa7.off, n7_len) ||
        !check_range(ctx->dev, mw_b, mw.off, k4) ||
        !check_range(ctx->dev, nf_b, nu_fwd.off, rk4) ||
        !check_range(ctx->dev, nr_b, nu_rev.off, rk4) ||
        !check_range(ctx->dev, ar_b, arrh.off, r3) ||
        !check_range(ctx->dev, ti_b, temp_in.off, b4) ||
        !check_range(ctx->dev, pi_b, pres_in.off, b4) ||
        !check_range(ctx->dev, yi_b, y_in.off, bk4) ||
        !check_range(ctx->dev, to_b, temp_out.off, b4) ||
        !check_range(ctx->dev, yo_b, y_out.off, bk4)) {
        return BM_ERR_ARG;
    }
    if (rt_b != nil && !check_range(ctx->dev, rt_b, rxn_type.off, r1)) return BM_ERR_ARG;
    if (tb_b != nil && !check_range(ctx->dev, tb_b, tb_eff.off, rk4)) return BM_ERR_ARG;
    if (al_b != nil && !check_range(ctx->dev, al_b, arrh_low.off, r3)) return BM_ERR_ARG;
    if (tr_b != nil && !check_range(ctx->dev, tr_b, troe.off, r4)) return BM_ERR_ARG;
    if (po_b != nil && !check_range(ctx->dev, po_b, pres_out.off, b4)) return BM_ERR_ARG;
    if (he_b != nil && !check_range(ctx->dev, he_b, h_err_out.off, b4)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, TH_SUM_BYTES)) return BM_ERR_ARG;

    th_mtl_range outs[5] = {
        {to_b, temp_out.off, b4},
        {po_b, pres_out.off, po_b != nil ? b4 : 0u},
        {yo_b, y_out.off, bk4},
        {he_b, h_err_out.off, he_b != nil ? b4 : 0u},
        {sm_b, summary.off, sm_b != nil ? TH_SUM_BYTES : 0u},
    };
    th_mtl_range ins[12] = {
        {n7_b, nasa7.off, n7_len}, {mw_b, mw.off, k4}, {nf_b, nu_fwd.off, rk4},
        {nr_b, nu_rev.off, rk4}, {ar_b, arrh.off, r3},
        {rt_b, rxn_type.off, rt_b != nil ? r1 : 0u},
        {tb_b, tb_eff.off, tb_b != nil ? rk4 : 0u},
        {al_b, arrh_low.off, al_b != nil ? r3 : 0u},
        {tr_b, troe.off, tr_b != nil ? r4 : 0u},
        {ti_b, temp_in.off, b4}, {pi_b, pres_in.off, b4}, {yi_b, y_in.off, bk4},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 12u)) return BM_ERR_ARG;

    const th_gpu_cache *c = lazy_cache_get(ctx);
    int use16 = (K <= 16u);
    int k_sol = use16 ? K_REACTOR_SG16 : K_REACTOR_SG32;
    uint32_t tg_sz = use16 ? 128u : 32u;
    uint32_t nsg = use16 ? 4u : 1u;
    if (!pso_fits(c, K_ZERO_U32, 256u) || !pso_fits(c, K_CHEM_PREP_RXNS, 256u) ||
        !pso_fits_sg32(c, k_sol, tg_sz) || !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_METAL;
    }

    const uint32_t span = b_end - b_start;
    th_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(ThStatHost);
    need.priv[SC_0] = (size_t)R * sizeof(ThGpuRxnHost);
    need.priv[SC_DUMMY] = 64u;

    BmThermoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(ThStatHost) / 4u));

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    uint32_t dims4[4] = {K, R, 0u, 0u};
    uint32_t flg4[4] = {rt_b != nil ? 1u : 0u, tb_b != nil ? 1u : 0u,
                        al_b != nil ? 1u : 0u, tr_b != nil ? 1u : 0u};
    [enc setComputePipelineState:c->pso[K_CHEM_PREP_RXNS]];
    [enc setBuffer:n7_b offset:nasa7.off atIndex:0];
    [enc setBuffer:mw_b offset:mw.off atIndex:1];
    [enc setBuffer:nf_b offset:nu_fwd.off atIndex:2];
    [enc setBuffer:nr_b offset:nu_rev.off atIndex:3];
    [enc setBuffer:ar_b offset:arrh.off atIndex:4];
    [enc setBuffer:rt_b != nil ? rt_b : dum offset:rt_b != nil ? rxn_type.off : 0u atIndex:5];
    [enc setBuffer:tb_b != nil ? tb_b : dum offset:tb_b != nil ? tb_eff.off : 0u atIndex:6];
    [enc setBuffer:al_b != nil ? al_b : dum offset:al_b != nil ? arrh_low.off : 0u atIndex:7];
    [enc setBuffer:tr_b != nil ? tr_b : dum offset:tr_b != nil ? troe.off : 0u atIndex:8];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:9];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:10];
    [enc setBytes:dims4 length:sizeof(dims4) atIndex:11];
    [enc setBytes:flg4 length:sizeof(flg4) atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    ThReactP rp = {
        b_start, b_end, K, R, params->n_sub,
        (params->mode == BM_THERMO_REACTOR_CONST_V) ? 1u : 0u,
        (params->flags & BM_THERMO_REACTOR_FLAG_ADAPTIVE) ? 1u : 0u,
        rt_b != nil ? 1u : 0u, tb_b != nil ? 1u : 0u, al_b != nil ? 1u : 0u,
        tr_b != nil ? 1u : 0u, po_b != nil ? 1u : 0u, he_b != nil ? 1u : 0u,
        sm_b != nil ? 1u : 0u, 0u, 0u,
        params->dt, params->p_ref > 0.0f ? params->p_ref : 101325.0f, 0.0f, 0.0f
    };

    [enc setComputePipelineState:c->pso[k_sol]];
    [enc setBuffer:n7_b offset:nasa7.off atIndex:0];
    [enc setBuffer:mw_b offset:mw.off atIndex:1];
    [enc setBuffer:nf_b offset:nu_fwd.off atIndex:2];
    [enc setBuffer:nr_b offset:nu_rev.off atIndex:3];
    [enc setBuffer:tb_b != nil ? tb_b : dum offset:tb_b != nil ? tb_eff.off : 0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:5];
    [enc setBuffer:ti_b offset:temp_in.off atIndex:6];
    [enc setBuffer:pi_b offset:pres_in.off atIndex:7];
    [enc setBuffer:yi_b offset:y_in.off atIndex:8];
    [enc setBuffer:to_b offset:temp_out.off atIndex:9];
    [enc setBuffer:po_b != nil ? po_b : dum offset:po_b != nil ? pres_out.off : 0u atIndex:10];
    [enc setBuffer:yo_b offset:y_out.off atIndex:11];
    [enc setBuffer:he_b != nil ? he_b : dum offset:he_b != nil ? h_err_out.off : 0u atIndex:12];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:13];
    [enc setBytes:&rp length:sizeof(rp) atIndex:14];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(span, nsg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];

    if (want_summary || sm_b != nil) {
        enc_summary_f32(enc, c, to_b, temp_out.off, to_b, temp_out.off,
                        nil, 0u, sc->_sh[SH_STAT], sm_b, summary.off, dum,
                        b_start, span, b_start, span, 0u, 0u, span);
    }

    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_thermo_reactor_f32_encode(
    bm_gpu_thermo *ctx, void *cb, bm_thermo_buf nasa7, bm_thermo_buf mw,
    bm_thermo_buf nu_fwd, bm_thermo_buf nu_rev, bm_thermo_buf arrh,
    bm_thermo_buf rxn_type, bm_thermo_buf tb_eff, bm_thermo_buf arrh_low,
    bm_thermo_buf troe, bm_thermo_buf temp_in, bm_thermo_buf pres_in,
    bm_thermo_buf y_in, bm_thermo_buf temp_out, bm_thermo_buf pres_out,
    bm_thermo_buf y_out, bm_thermo_buf h_err_out, bm_thermo_buf summary,
    const bm_thermo_reactor_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_reactor_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, nasa7, mw, nu_fwd, nu_rev,
            arrh, rxn_type, tb_eff, arrh_low, troe, temp_in, pres_in, y_in,
            temp_out, pres_out, y_out, h_err_out, summary, params, 0u,
            params->batch, summary.buf != NULL ? 1 : 0, NULL);
    }
}

// 4. Transport _encode
static bm_status encode_transport_internal(
    bm_gpu_thermo *ctx, id<MTLCommandBuffer> cb, bm_thermo_buf mw,
    bm_thermo_buf sigma, bm_thermo_buf eps_kb, bm_thermo_buf cp_over_r,
    bm_thermo_buf temp, bm_thermo_buf pres, bm_thermo_buf x_mole,
    bm_thermo_buf grad_x, bm_thermo_buf mu_out, bm_thermo_buf lambda_out,
    bm_thermo_buf dkm_out, bm_thermo_buf dij_out, bm_thermo_buf flux_out,
    bm_thermo_buf summary, const bm_thermo_transport_params *params,
    uint32_t b_start, uint32_t b_end, int want_summary,
    BmThermoScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_thermo_transport_params_check(params);
    if (st != BM_OK) return st;
    if (flux_out.buf != NULL && grad_x.buf == NULL) return BM_ERR_ARG;

    const uint32_t B = params->batch, K = params->n_species;
    const size_t k4 = (size_t)K * 4u, b4 = (size_t)B * 4u;
    const size_t bk4 = (size_t)B * K * 4u, bkk4 = (size_t)B * K * K * 4u;

    id<MTLBuffer> mw_b = (__bridge id<MTLBuffer>)mw.buf;
    id<MTLBuffer> sg_b = (__bridge id<MTLBuffer>)sigma.buf;
    id<MTLBuffer> ep_b = (__bridge id<MTLBuffer>)eps_kb.buf;
    id<MTLBuffer> cp_b = (__bridge id<MTLBuffer>)cp_over_r.buf;
    id<MTLBuffer> tp_b = (__bridge id<MTLBuffer>)temp.buf;
    id<MTLBuffer> pr_b = (__bridge id<MTLBuffer>)pres.buf;
    id<MTLBuffer> xm_b = (__bridge id<MTLBuffer>)x_mole.buf;
    id<MTLBuffer> gx_b = (__bridge id<MTLBuffer>)grad_x.buf;
    id<MTLBuffer> mu_b = (__bridge id<MTLBuffer>)mu_out.buf;
    id<MTLBuffer> lm_b = (__bridge id<MTLBuffer>)lambda_out.buf;
    id<MTLBuffer> dk_b = (__bridge id<MTLBuffer>)dkm_out.buf;
    id<MTLBuffer> dj_b = (__bridge id<MTLBuffer>)dij_out.buf;
    id<MTLBuffer> fx_b = (__bridge id<MTLBuffer>)flux_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, mw_b, mw.off, k4) ||
        !check_range(ctx->dev, sg_b, sigma.off, k4) ||
        !check_range(ctx->dev, ep_b, eps_kb.off, k4) ||
        !check_range(ctx->dev, tp_b, temp.off, b4) ||
        !check_range(ctx->dev, pr_b, pres.off, b4) ||
        !check_range(ctx->dev, xm_b, x_mole.off, bk4) ||
        !check_range(ctx->dev, mu_b, mu_out.off, b4) ||
        !check_range(ctx->dev, lm_b, lambda_out.off, b4) ||
        !check_range(ctx->dev, dk_b, dkm_out.off, bk4)) {
        return BM_ERR_ARG;
    }
    if (cp_b != nil && !check_range(ctx->dev, cp_b, cp_over_r.off, k4)) return BM_ERR_ARG;
    if (gx_b != nil && !check_range(ctx->dev, gx_b, grad_x.off, bk4)) return BM_ERR_ARG;
    if (dj_b != nil && !check_range(ctx->dev, dj_b, dij_out.off, bkk4)) return BM_ERR_ARG;
    if (fx_b != nil && !check_range(ctx->dev, fx_b, flux_out.off, bk4)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, TH_SUM_BYTES)) return BM_ERR_ARG;

    th_mtl_range outs[6] = {
        {mu_b, mu_out.off, b4}, {lm_b, lambda_out.off, b4}, {dk_b, dkm_out.off, bk4},
        {dj_b, dij_out.off, dj_b != nil ? bkk4 : 0u},
        {fx_b, flux_out.off, fx_b != nil ? bk4 : 0u},
        {sm_b, summary.off, sm_b != nil ? TH_SUM_BYTES : 0u},
    };
    th_mtl_range ins[8] = {
        {mw_b, mw.off, k4}, {sg_b, sigma.off, k4}, {ep_b, eps_kb.off, k4},
        {cp_b, cp_over_r.off, cp_b != nil ? k4 : 0u},
        {tp_b, temp.off, b4}, {pr_b, pres.off, b4}, {xm_b, x_mole.off, bk4},
        {gx_b, grad_x.off, gx_b != nil ? bk4 : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 8u)) return BM_ERR_ARG;

    const th_gpu_cache *c = lazy_cache_get(ctx);
    int k_sol = (K <= 16u) ? K_TRANS_SOLVE_K16 : K_TRANS_SOLVE_K32;
    if (!pso_fits(c, K_ZERO_U32, 256u) || !pso_fits(c, K_TRANS_PREP, 128u) ||
        !pso_fits(c, k_sol, TH_TG) || !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_METAL;
    }

    const uint32_t span = b_end - b_start;
    th_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(ThStatHost);
    need.priv[SC_0] = 3u * k4;
    need.priv[SC_1] = 4u * (size_t)K * K * 4u;
    need.priv[SC_DUMMY] = 64u;

    BmThermoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(ThStatHost) / 4u));

    ThTransP tp = {
        b_start, b_end, K,
        (params->cond_rule == BM_THERMO_COND_WASSILJEWA) ? 1u : 0u,
        cp_b != nil ? 1u : 0u, gx_b != nil ? 1u : 0u,
        dj_b != nil ? 1u : 0u, fx_b != nil ? 1u : 0u,
        sm_b != nil ? 1u : 0u, 0u, 0u, 0u
    };

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    [enc setComputePipelineState:c->pso[K_TRANS_PREP]];
    [enc setBuffer:mw_b offset:mw.off atIndex:0];
    [enc setBuffer:sg_b offset:sigma.off atIndex:1];
    [enc setBuffer:ep_b offset:eps_kb.off atIndex:2];
    [enc setBuffer:cp_b != nil ? cp_b : dum offset:cp_b != nil ? cp_over_r.off : 0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:5];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:6];
    [enc setBytes:&tp length:sizeof(tp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[k_sol]];
    [enc setBuffer:mw_b offset:mw.off atIndex:0];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:2];
    [enc setBuffer:tp_b offset:temp.off atIndex:3];
    [enc setBuffer:pr_b offset:pres.off atIndex:4];
    [enc setBuffer:xm_b offset:x_mole.off atIndex:5];
    [enc setBuffer:gx_b != nil ? gx_b : dum offset:gx_b != nil ? grad_x.off : 0u atIndex:6];
    [enc setBuffer:mu_b offset:mu_out.off atIndex:7];
    [enc setBuffer:lm_b offset:lambda_out.off atIndex:8];
    [enc setBuffer:dk_b offset:dkm_out.off atIndex:9];
    [enc setBuffer:dj_b != nil ? dj_b : dum offset:dj_b != nil ? dij_out.off : 0u atIndex:10];
    [enc setBuffer:fx_b != nil ? fx_b : dum offset:fx_b != nil ? flux_out.off : 0u atIndex:11];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:12];
    [enc setBytes:&tp length:sizeof(tp) atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(span, TH_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TH_TG, 1u, 1u)];

    if (want_summary || sm_b != nil) {
        enc_summary_f32(enc, c, mu_b, mu_out.off, mu_b, mu_out.off,
                        nil, 0u, sc->_sh[SH_STAT], sm_b, summary.off, dum,
                        b_start, span, b_start, span, 0u, 0u, span);
    }

    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_thermo_transport_f32_encode(
    bm_gpu_thermo *ctx, void *cb, bm_thermo_buf mw, bm_thermo_buf sigma,
    bm_thermo_buf eps_kb, bm_thermo_buf cp_over_r, bm_thermo_buf temp,
    bm_thermo_buf pres, bm_thermo_buf x_mole, bm_thermo_buf grad_x,
    bm_thermo_buf mu_out, bm_thermo_buf lambda_out, bm_thermo_buf dkm_out,
    bm_thermo_buf dij_out, bm_thermo_buf flux_out, bm_thermo_buf summary,
    const bm_thermo_transport_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_transport_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, mw, sigma, eps_kb,
            cp_over_r, temp, pres, x_mole, grad_x, mu_out, lambda_out, dkm_out,
            dij_out, flux_out, summary, params, 0u, params->batch,
            summary.buf != NULL ? 1 : 0, NULL);
    }
}

// 5. Gibbs Equilibrium _encode
static bm_status encode_gibbs_internal(
    bm_gpu_thermo *ctx, id<MTLCommandBuffer> cb, bm_thermo_buf nasa7,
    bm_thermo_buf elem_mat, bm_thermo_buf temp_in, bm_thermo_buf pres,
    bm_thermo_buf b_elem, bm_thermo_buf h_target, bm_thermo_buf n_out,
    bm_thermo_buf temp_out, bm_thermo_buf gibbs_out, bm_thermo_buf pi_out,
    bm_thermo_buf iters_out, bm_thermo_buf summary,
    const bm_thermo_gibbs_params *params, uint32_t b_start, uint32_t b_end,
    int want_summary, BmThermoScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_thermo_gibbs_params_check(params);
    if (st != BM_OK) return st;
    const int hp = (params->mode == BM_THERMO_GIBBS_HP);
    if (hp && h_target.buf == NULL) return BM_ERR_ARG;

    const uint32_t B = params->batch, K = params->n_species, E = params->n_elems;
    const size_t n7_len = (size_t)K * BM_THERMO_NASA7_STRIDE * 4u;
    const size_t ek4 = (size_t)E * K * 4u, b4 = (size_t)B * 4u;
    const size_t bk4 = (size_t)B * K * 4u, be4 = (size_t)B * E * 4u;

    id<MTLBuffer> n7_b = (__bridge id<MTLBuffer>)nasa7.buf;
    id<MTLBuffer> em_b = (__bridge id<MTLBuffer>)elem_mat.buf;
    id<MTLBuffer> ti_b = (__bridge id<MTLBuffer>)temp_in.buf;
    id<MTLBuffer> pr_b = (__bridge id<MTLBuffer>)pres.buf;
    id<MTLBuffer> be_b = (__bridge id<MTLBuffer>)b_elem.buf;
    id<MTLBuffer> ht_b = (__bridge id<MTLBuffer>)h_target.buf;
    id<MTLBuffer> no_b = (__bridge id<MTLBuffer>)n_out.buf;
    id<MTLBuffer> to_b = (__bridge id<MTLBuffer>)temp_out.buf;
    id<MTLBuffer> go_b = (__bridge id<MTLBuffer>)gibbs_out.buf;
    id<MTLBuffer> po_b = (__bridge id<MTLBuffer>)pi_out.buf;
    id<MTLBuffer> io_b = (__bridge id<MTLBuffer>)iters_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, n7_b, nasa7.off, n7_len) ||
        !check_range(ctx->dev, em_b, elem_mat.off, ek4) ||
        !check_range(ctx->dev, ti_b, temp_in.off, b4) ||
        !check_range(ctx->dev, pr_b, pres.off, b4) ||
        !check_range(ctx->dev, be_b, b_elem.off, be4) ||
        !check_range(ctx->dev, no_b, n_out.off, bk4)) {
        return BM_ERR_ARG;
    }
    if (hp && !check_range(ctx->dev, ht_b, h_target.off, b4)) return BM_ERR_ARG;
    if (to_b != nil && !check_range(ctx->dev, to_b, temp_out.off, b4)) return BM_ERR_ARG;
    if (go_b != nil && !check_range(ctx->dev, go_b, gibbs_out.off, b4)) return BM_ERR_ARG;
    if (po_b != nil && !check_range(ctx->dev, po_b, pi_out.off, be4)) return BM_ERR_ARG;
    if (io_b != nil && !check_range(ctx->dev, io_b, iters_out.off, b4)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, TH_SUM_BYTES)) return BM_ERR_ARG;

    th_mtl_range outs[6] = {
        {no_b, n_out.off, bk4},
        {to_b, temp_out.off, to_b != nil ? b4 : 0u},
        {go_b, gibbs_out.off, go_b != nil ? b4 : 0u},
        {po_b, pi_out.off, po_b != nil ? be4 : 0u},
        {io_b, iters_out.off, io_b != nil ? b4 : 0u},
        {sm_b, summary.off, sm_b != nil ? TH_SUM_BYTES : 0u},
    };
    th_mtl_range ins[6] = {
        {n7_b, nasa7.off, n7_len}, {em_b, elem_mat.off, ek4},
        {ti_b, temp_in.off, b4}, {pr_b, pres.off, b4}, {be_b, b_elem.off, be4},
        {ht_b, (hp && ht_b != nil) ? h_target.off : 0u, (hp && ht_b != nil) ? b4 : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 6u)) return BM_ERR_ARG;

    const th_gpu_cache *c = lazy_cache_get(ctx);
    int use_tp_k16 = (!hp && K <= 16u && E <= 6u);
    int use_tp_k32 = (!hp && !use_tp_k16 && K <= 32u && E <= 6u);
    int k_sol = use_tp_k16
                    ? K_GIBBS_SOLVE_TP_K16
                    : (use_tp_k32 ? K_GIBBS_SOLVE_TP_K32
                                  : ((K <= 24u && E <= 8u) ? K_GIBBS_SOLVE_SMALL
                                                           : K_GIBBS_SOLVE_GEN));
    uint32_t tg_g = (use_tp_k16 || use_tp_k32) ? 128u : 64u;
    if (!pso_fits(c, K_ZERO_U32, 256u) || !pso_fits(c, K_GIBBS_PREP, 128u) ||
        !pso_fits(c, k_sol, tg_g) || !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_METAL;
    }

    const uint32_t span = b_end - b_start;
    th_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(ThStatHost);
    need.priv[SC_0] = (size_t)span * 4u;
    need.priv[SC_DUMMY] = 64u;

    BmThermoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(ThStatHost) / 4u));

    ThGibbsP gp = {
        b_start, b_end, K, E, (uint32_t)hp,
        params->max_iters > 0u ? params->max_iters : 80u,
        to_b != nil ? 1u : 0u, go_b != nil ? 1u : 0u,
        po_b != nil ? 1u : 0u, io_b != nil ? 1u : 0u,
        sm_b != nil ? 1u : 0u, 0u,
        params->tol > 0.0f ? params->tol : 1e-5f,
        params->p_ref > 0.0f ? params->p_ref : 101325.0f, 0.0f, 0.0f
    };

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    [enc setComputePipelineState:c->pso[K_GIBBS_PREP]];
    [enc setBuffer:n7_b offset:nasa7.off atIndex:0];
    [enc setBuffer:em_b offset:elem_mat.off atIndex:1];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[k_sol]];
    [enc setBuffer:n7_b offset:nasa7.off atIndex:0];
    [enc setBuffer:em_b offset:elem_mat.off atIndex:1];
    [enc setBuffer:ti_b offset:temp_in.off atIndex:2];
    [enc setBuffer:pr_b offset:pres.off atIndex:3];
    [enc setBuffer:be_b offset:b_elem.off atIndex:4];
    [enc setBuffer:(hp && ht_b != nil) ? ht_b : dum offset:(hp && ht_b != nil) ? h_target.off : 0u atIndex:5];
    [enc setBuffer:no_b offset:n_out.off atIndex:6];
    [enc setBuffer:to_b != nil ? to_b : dum offset:to_b != nil ? temp_out.off : 0u atIndex:7];
    [enc setBuffer:go_b != nil ? go_b : dum offset:go_b != nil ? gibbs_out.off : 0u atIndex:8];
    [enc setBuffer:po_b != nil ? po_b : dum offset:po_b != nil ? pi_out.off : 0u atIndex:9];
    [enc setBuffer:io_b != nil ? io_b : dum offset:io_b != nil ? iters_out.off : 0u atIndex:10];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:11];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:12];
    [enc setBytes:&gp length:sizeof(gp) atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(span, tg_g), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_g, 1u, 1u)];

    if (want_summary || sm_b != nil) {
        enc_summary_f32(enc, c, no_b, n_out.off, sc->_priv[SC_0], 0u,
                        nil, 0u, sc->_sh[SH_STAT], sm_b, summary.off, dum,
                        b_start * K, span * K, 0u, span, 0u, 0u, span);
    }

    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_thermo_gibbs_eq_f32_encode(
    bm_gpu_thermo *ctx, void *cb, bm_thermo_buf nasa7, bm_thermo_buf elem_mat,
    bm_thermo_buf temp_in, bm_thermo_buf pres, bm_thermo_buf b_elem,
    bm_thermo_buf h_target, bm_thermo_buf n_out, bm_thermo_buf temp_out,
    bm_thermo_buf gibbs_out, bm_thermo_buf pi_out, bm_thermo_buf iters_out,
    bm_thermo_buf summary, const bm_thermo_gibbs_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_gibbs_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, nasa7, elem_mat, temp_in,
            pres, b_elem, h_target, n_out, temp_out, gibbs_out, pi_out,
            iters_out, summary, params, 0u, params->batch,
            summary.buf != NULL ? 1 : 0, NULL);
    }
}

// 6. Gray Diffuse Radiosity _encode
static bm_status encode_rad_internal(
    bm_gpu_thermo *ctx, id<MTLCommandBuffer> cb, bm_thermo_buf view_factors,
    bm_thermo_buf area, bm_thermo_buf emissivity, bm_thermo_buf bc_type,
    bm_thermo_buf bc_val, bm_thermo_buf h_conv, bm_thermo_buf t_inf,
    bm_thermo_buf j_out, bm_thermo_buf q_out, bm_thermo_buf t_out,
    bm_thermo_buf g_out, bm_thermo_buf summary,
    const bm_thermo_rad_params *params, uint32_t b_start, uint32_t b_end,
    int want_summary, BmThermoScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_thermo_rad_params_check(params);
    if (st != BM_OK) return st;

    const uint32_t B = params->batch, N = params->n_surf;
    const int shared_vf = (params->flags & BM_THERMO_RAD_FLAG_SHARED_VF) != 0u;
    const size_t vf4 = (size_t)(shared_vf ? 1u : B) * N * N * 4u;
    const size_t bn4 = (size_t)B * N * 4u;

    id<MTLBuffer> vf_b = (__bridge id<MTLBuffer>)view_factors.buf;
    id<MTLBuffer> ar_b = (__bridge id<MTLBuffer>)area.buf;
    id<MTLBuffer> ep_b = (__bridge id<MTLBuffer>)emissivity.buf;
    id<MTLBuffer> bt_b = (__bridge id<MTLBuffer>)bc_type.buf;
    id<MTLBuffer> bv_b = (__bridge id<MTLBuffer>)bc_val.buf;
    id<MTLBuffer> hc_b = (__bridge id<MTLBuffer>)h_conv.buf;
    id<MTLBuffer> ti_b = (__bridge id<MTLBuffer>)t_inf.buf;
    id<MTLBuffer> jo_b = (__bridge id<MTLBuffer>)j_out.buf;
    id<MTLBuffer> qo_b = (__bridge id<MTLBuffer>)q_out.buf;
    id<MTLBuffer> to_b = (__bridge id<MTLBuffer>)t_out.buf;
    id<MTLBuffer> go_b = (__bridge id<MTLBuffer>)g_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(ctx->dev, vf_b, view_factors.off, vf4) ||
        !check_range(ctx->dev, ar_b, area.off, bn4) ||
        !check_range(ctx->dev, ep_b, emissivity.off, bn4) ||
        !check_range(ctx->dev, bv_b, bc_val.off, bn4) ||
        !check_range(ctx->dev, jo_b, j_out.off, bn4) ||
        !check_range(ctx->dev, qo_b, q_out.off, bn4) ||
        !check_range(ctx->dev, to_b, t_out.off, bn4)) {
        return BM_ERR_ARG;
    }
    if (bt_b != nil && !check_range(ctx->dev, bt_b, bc_type.off, bn4)) return BM_ERR_ARG;
    if (hc_b != nil && !check_range(ctx->dev, hc_b, h_conv.off, bn4)) return BM_ERR_ARG;
    if (ti_b != nil && !check_range(ctx->dev, ti_b, t_inf.off, bn4)) return BM_ERR_ARG;
    if (go_b != nil && !check_range(ctx->dev, go_b, g_out.off, bn4)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, TH_SUM_BYTES)) return BM_ERR_ARG;

    th_mtl_range outs[5] = {
        {jo_b, j_out.off, bn4}, {qo_b, q_out.off, bn4}, {to_b, t_out.off, bn4},
        {go_b, g_out.off, go_b != nil ? bn4 : 0u},
        {sm_b, summary.off, sm_b != nil ? TH_SUM_BYTES : 0u},
    };
    th_mtl_range ins[7] = {
        {vf_b, view_factors.off, vf4}, {ar_b, area.off, bn4},
        {ep_b, emissivity.off, bn4},
        {bt_b, bc_type.off, bt_b != nil ? bn4 : 0u},
        {bv_b, bc_val.off, bn4},
        {hc_b, h_conv.off, hc_b != nil ? bn4 : 0u},
        {ti_b, t_inf.off, ti_b != nil ? bn4 : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 7u)) return BM_ERR_ARG;

    const th_gpu_cache *c = lazy_cache_get(ctx);
    const int use_sram = (N <= 64u);
    const int use_sg128 = (!use_sram && N <= 128u);
    const int use_sg256 = (!use_sram && !use_sg128 && N <= 256u);
    if (!pso_fits(c, K_ZERO_U32, 256u) || !pso_fits(c, K_RAD_CHECK_VF, 256u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_METAL;
    }
    if (use_sram) {
        if (!pso_fits(c, K_RAD_SOLVE_SRAM, 128u)) return BM_ERR_METAL;
    } else if (use_sg128) {
        if (!pso_fits_sg32(c, K_RAD_SOLVE_SG128, 128u)) return BM_ERR_METAL;
    } else if (use_sg256) {
        if (!pso_fits_sg32(c, K_RAD_SOLVE_SG256, 256u)) return BM_ERR_METAL;
    } else {
        if (!pso_fits_sg32(c, K_RAD_SOLVE_BLOCKED, 128u)) return BM_ERR_METAL;
    }

    const uint32_t span = b_end - b_start;
    const uint32_t ld = (N + 15u) & ~15u;
    th_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(ThStatHost);
    if (!use_sram) {
        uint64_t mbytes = (uint64_t)span * (uint64_t)ld * (uint64_t)ld * 4ull;
        if (mbytes > (uint64_t)UINT32_MAX) return BM_ERR_MEMORY;
        need.priv[SC_0] = (size_t)mbytes;
    }
    need.priv[SC_DUMMY] = 64u;

    BmThermoScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(ThStatHost) / 4u));

    ThRadP rp = {
        b_start, b_end, N, ld,
        params->max_iters > 0u ? params->max_iters : 40u,
        (uint32_t)shared_vf, bt_b != nil ? 1u : 0u, hc_b != nil ? 1u : 0u,
        ti_b != nil ? 1u : 0u, go_b != nil ? 1u : 0u, sm_b != nil ? 1u : 0u, 0u,
        params->tol > 0.0f ? params->tol : 1e-5f, 0.0f, 0.0f, 0.0f
    };

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    if (shared_vf) {
        uint32_t nn = N * N;
        uint32_t grid = div_up(nn, 256u);
        if (grid > 256u) grid = 256u;
        [enc setComputePipelineState:c->pso[K_RAD_CHECK_VF]];
        [enc setBuffer:vf_b offset:view_factors.off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:1];
        [enc setBytes:&rp length:sizeof(rp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(grid, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (use_sram) {
        [enc setComputePipelineState:c->pso[K_RAD_SOLVE_SRAM]];
        [enc setBuffer:vf_b offset:view_factors.off atIndex:0];
        [enc setBuffer:ar_b offset:area.off atIndex:1];
        [enc setBuffer:ep_b offset:emissivity.off atIndex:2];
        [enc setBuffer:bt_b != nil ? bt_b : dum offset:bt_b != nil ? bc_type.off : 0u atIndex:3];
        [enc setBuffer:bv_b offset:bc_val.off atIndex:4];
        [enc setBuffer:hc_b != nil ? hc_b : dum offset:hc_b != nil ? h_conv.off : 0u atIndex:5];
        [enc setBuffer:ti_b != nil ? ti_b : dum offset:ti_b != nil ? t_inf.off : 0u atIndex:6];
        [enc setBuffer:jo_b offset:j_out.off atIndex:7];
        [enc setBuffer:qo_b offset:q_out.off atIndex:8];
        [enc setBuffer:to_b offset:t_out.off atIndex:9];
        [enc setBuffer:go_b != nil ? go_b : dum offset:go_b != nil ? g_out.off : 0u atIndex:10];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:11];
        [enc setBytes:&rp length:sizeof(rp) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else if (use_sg128 || use_sg256) {
        [enc setComputePipelineState:c->pso[use_sg128 ? K_RAD_SOLVE_SG128 : K_RAD_SOLVE_SG256]];
        [enc setBuffer:vf_b offset:view_factors.off atIndex:0];
        [enc setBuffer:ar_b offset:area.off atIndex:1];
        [enc setBuffer:ep_b offset:emissivity.off atIndex:2];
        [enc setBuffer:bt_b != nil ? bt_b : dum offset:bt_b != nil ? bc_type.off : 0u atIndex:3];
        [enc setBuffer:bv_b offset:bc_val.off atIndex:4];
        [enc setBuffer:hc_b != nil ? hc_b : dum offset:hc_b != nil ? h_conv.off : 0u atIndex:5];
        [enc setBuffer:ti_b != nil ? ti_b : dum offset:ti_b != nil ? t_inf.off : 0u atIndex:6];
        [enc setBuffer:jo_b offset:j_out.off atIndex:7];
        [enc setBuffer:qo_b offset:q_out.off atIndex:8];
        [enc setBuffer:to_b offset:t_out.off atIndex:9];
        [enc setBuffer:go_b != nil ? go_b : dum offset:go_b != nil ? g_out.off : 0u atIndex:10];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:11];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:12];
        [enc setBytes:&rp length:sizeof(rp) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(use_sg128 ? 128u : 256u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso[K_RAD_SOLVE_BLOCKED]];
        [enc setBuffer:vf_b offset:view_factors.off atIndex:0];
        [enc setBuffer:ar_b offset:area.off atIndex:1];
        [enc setBuffer:ep_b offset:emissivity.off atIndex:2];
        [enc setBuffer:bt_b != nil ? bt_b : dum offset:bt_b != nil ? bc_type.off : 0u atIndex:3];
        [enc setBuffer:bv_b offset:bc_val.off atIndex:4];
        [enc setBuffer:hc_b != nil ? hc_b : dum offset:hc_b != nil ? h_conv.off : 0u atIndex:5];
        [enc setBuffer:ti_b != nil ? ti_b : dum offset:ti_b != nil ? t_inf.off : 0u atIndex:6];
        [enc setBuffer:jo_b offset:j_out.off atIndex:7];
        [enc setBuffer:qo_b offset:q_out.off atIndex:8];
        [enc setBuffer:to_b offset:t_out.off atIndex:9];
        [enc setBuffer:go_b != nil ? go_b : dum offset:go_b != nil ? g_out.off : 0u atIndex:10];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:11];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:12];
        [enc setBytes:&rp length:sizeof(rp) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    if (want_summary || sm_b != nil) {
        enc_summary_f32(enc, c, qo_b, q_out.off, qo_b, q_out.off,
                        ar_b, area.off, sc->_sh[SH_STAT], sm_b, summary.off, dum,
                        b_start * N, span * N, b_start * N, span * N, 1u, 1u,
                        span);
    }

    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_thermo_radiosity_f32_encode(
    bm_gpu_thermo *ctx, void *cb, bm_thermo_buf view_factors,
    bm_thermo_buf area, bm_thermo_buf emissivity, bm_thermo_buf bc_type,
    bm_thermo_buf bc_val, bm_thermo_buf h_conv, bm_thermo_buf t_inf,
    bm_thermo_buf j_out, bm_thermo_buf q_out, bm_thermo_buf t_out,
    bm_thermo_buf g_out, bm_thermo_buf summary,
    const bm_thermo_rad_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_rad_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, view_factors, area,
            emissivity, bc_type, bc_val, h_conv, t_inf, j_out, q_out, t_out,
            g_out, summary, params, 0u, params->batch,
            summary.buf != NULL ? 1 : 0, NULL);
    }
}

// ---------------------------------------------------------------------------
// Synchronous Whole-Machine Operations (AUTO / GPU / CPU / HETERO)
// ---------------------------------------------------------------------------

// 1. Synchronous VLE Flash
bm_status bm_gpu_thermo_vle_flash_f32(
    bm_gpu_thermo *ctx, bm_thermo_buf tc, bm_thermo_buf pc,
    bm_thermo_buf omega, bm_thermo_buf kij, bm_thermo_buf temp,
    bm_thermo_buf pres, bm_thermo_buf z_feed, bm_thermo_buf beta_out,
    bm_thermo_buf x_out, bm_thermo_buf y_out, bm_thermo_buf z_l_out,
    bm_thermo_buf z_v_out, bm_thermo_buf fug_err_out,
    const bm_thermo_vle_params *params, bm_thermo_info *info)
{
    @autoreleasepool {
        bm_status st = bm_thermo_vle_params_check(params);
        if (st != BM_OK) return st;
        bm_thermo_buf all[13] = {tc, pc, omega, kij, temp, pres, z_feed,
                                 beta_out, x_out, y_out, z_l_out, z_v_out,
                                 fug_err_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 13u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t B = params->batch, C = params->n_comp;
        const size_t b4 = (size_t)B * 4u, bc4 = (size_t)B * C * 4u;
        const size_t c4 = (size_t)C * 4u, cc4 = (size_t)C * C * 4u;
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)tc.buf, tc.off, c4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)pc.buf, pc.off, c4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)omega.buf, omega.off, c4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)temp.buf, temp.off, b4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)pres.buf, pres.off, b4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)z_feed.buf, z_feed.off, bc4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)beta_out.buf, beta_out.off, b4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)x_out.buf, x_out.off, bc4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)y_out.buf, y_out.off, bc4)) {
            return BM_ERR_ARG;
        }
        if (kij.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)kij.buf, kij.off, cc4)) return BM_ERR_ARG;
        if (z_l_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)z_l_out.buf, z_l_out.off, b4)) return BM_ERR_ARG;
        if (z_v_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)z_v_out.buf, z_v_out.off, b4)) return BM_ERR_ARG;
        if (fug_err_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)fug_err_out.buf, fug_err_out.off, b4)) return BM_ERR_ARG;

        th_mtl_range outs[6] = {
            {(__bridge id<MTLBuffer>)beta_out.buf, beta_out.off, b4},
            {(__bridge id<MTLBuffer>)x_out.buf, x_out.off, bc4},
            {(__bridge id<MTLBuffer>)y_out.buf, y_out.off, bc4},
            {(__bridge id<MTLBuffer>)z_l_out.buf, z_l_out.off, z_l_out.buf != NULL ? b4 : 0u},
            {(__bridge id<MTLBuffer>)z_v_out.buf, z_v_out.off, z_v_out.buf != NULL ? b4 : 0u},
            {(__bridge id<MTLBuffer>)fug_err_out.buf, fug_err_out.off, fug_err_out.buf != NULL ? b4 : 0u},
        };
        th_mtl_range ins[7] = {
            {(__bridge id<MTLBuffer>)tc.buf, tc.off, c4},
            {(__bridge id<MTLBuffer>)pc.buf, pc.off, c4},
            {(__bridge id<MTLBuffer>)omega.buf, omega.off, c4},
            {(__bridge id<MTLBuffer>)kij.buf, kij.off, kij.buf != NULL ? cc4 : 0u},
            {(__bridge id<MTLBuffer>)temp.buf, temp.off, b4},
            {(__bridge id<MTLBuffer>)pres.buf, pres.off, b4},
            {(__bridge id<MTLBuffer>)z_feed.buf, z_feed.off, bc4},
        };
        if (check_mtl_overlaps(outs, 6u, ins, 7u)) return BM_ERR_ARG;

        bm_thermo_mode eff = ctx->mode;
        if (eff == BM_THERMO_AUTO) {
            if (has_priv) eff = BM_THERMO_GPU;
            else eff = ((uint64_t)B * C >= 1024ull) ? BM_THERMO_GPU : BM_THERMO_CPU;
        }
        if (eff == BM_THERMO_CPU) {
            return bm_cpu_thermo_vle_flash_f32(
                (const float *)shared_ptr(tc), (const float *)shared_ptr(pc),
                (const float *)shared_ptr(omega), (const float *)shared_ptr(kij),
                (const float *)shared_ptr(temp), (const float *)shared_ptr(pres),
                (const float *)shared_ptr(z_feed), (float *)shared_ptr(beta_out),
                (float *)shared_ptr(x_out), (float *)shared_ptr(y_out),
                (float *)shared_ptr(z_l_out), (float *)shared_ptr(z_v_out),
                (float *)shared_ptr(fug_err_out), params, info);
        }

        const uint64_t key = th_shape_key(THOP_VLE, B, C, (uint64_t)params->eos, params->max_iters);
        uint32_t split = B;
        int is_probe = 0;
        if (eff == BM_THERMO_HETERO) {
            int force_int = 0;
            double frac = hetero_choose_frac(ctx, THOP_VLE, key, 0.85, &is_probe, &force_int);
            uint64_t step = lcm_u64(cacheline_step_u64(4ull),
                                    cacheline_step_u64((uint64_t)C * 4ull));
            split = choose_aligned_split(B, frac, step, force_int);
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_thermo_vle_flash_f32(
                (const float *)shared_ptr(tc), (const float *)shared_ptr(pc),
                (const float *)shared_ptr(omega), (const float *)shared_ptr(kij),
                (const float *)shared_ptr(temp), (const float *)shared_ptr(pres),
                (const float *)shared_ptr(z_feed), (float *)shared_ptr(beta_out),
                (float *)shared_ptr(x_out), (float *)shared_ptr(y_out),
                (float *)shared_ptr(z_l_out), (float *)shared_ptr(z_v_out),
                (float *)shared_ptr(fug_err_out), params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_THERMO_HETERO) {
                hetero_record(ctx, THOP_VLE, key, 0u, B, 0.0, (double)dt, (double)dt, 0.85);
            }
            return st;
        }

        const int gpu_only = (split == B);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmThermoScratch *sc = nil;
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_vle_internal(ctx, cb, tc, pc, omega, kij, temp, pres, z_feed,
                                 beta_out, x_out, y_out, z_l_out, z_v_out,
                                 fug_err_out, (bm_thermo_buf){NULL, 0u}, params,
                                 0u, split, info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_bsum = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_it = 0u;
        uint64_t cpu_ns = 0ull;
        if (!gpu_only) {
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_thermo_cpu_vle_range(
                (const float *)shared_ptr(tc), (const float *)shared_ptr(pc),
                (const float *)shared_ptr(omega), (const float *)shared_ptr(kij),
                (const float *)shared_ptr(temp), (const float *)shared_ptr(pres),
                (const float *)shared_ptr(z_feed), (float *)shared_ptr(beta_out),
                (float *)shared_ptr(x_out), (float *)shared_ptr(y_out),
                (float *)shared_ptr(z_l_out), (float *)shared_ptr(z_v_out),
                (float *)shared_ptr(fug_err_out), params, split, B, &c_bsum,
                &c_it, &c_sc, &c_ss, &c_pk);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, (info != NULL || is_probe != 0), &gpu_ns);
        ThStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) return wst;
        bm_status fin = merge_err(flags_to_status(hs.status_flags), cst);
        if (fin != BM_OK) return fin;

        uint64_t wall_ns = bm_cpu_now_ns() - wall0;
        if (eff == BM_THERMO_HETERO) {
            hetero_record(ctx, THOP_VLE, key, split, B - split, gpu_ns,
                          (double)cpu_ns, (double)wall_ns, 0.85);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->iters_used = hs.iters_max > c_it ? hs.iters_max : c_it;
            info->total_value = (double)hs.total + c_bsum;
            info->gpu_ns = gpu_ns;
            double m_sc = 0.0, m_ss = 0.0;
            merge_ssq_host((double)hs.ssq.sc, (double)hs.ssq.ss, c_sc, c_ss, &m_sc, &m_ss);
            info->output_rms = (B > 0u && m_sc > 0.0) ? (m_sc * sqrt(m_ss / (double)B)) : 0.0;
            info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        }
        return BM_OK;
    }
}

// 2. Synchronous Chemical Rates
bm_status bm_gpu_thermo_chem_rates_f32(
    bm_gpu_thermo *ctx, bm_thermo_buf nasa7, bm_thermo_buf mw,
    bm_thermo_buf nu_fwd, bm_thermo_buf nu_rev, bm_thermo_buf arrh,
    bm_thermo_buf rxn_type, bm_thermo_buf tb_eff, bm_thermo_buf arrh_low,
    bm_thermo_buf troe, bm_thermo_buf temp, bm_thermo_buf pres,
    bm_thermo_buf y_mass, bm_thermo_buf wdot_out, bm_thermo_buf cp_out,
    bm_thermo_buf h_out, bm_thermo_buf s_out, bm_thermo_buf g_out,
    bm_thermo_buf qdot_out, const bm_thermo_chem_params *params,
    bm_thermo_info *info)
{
    @autoreleasepool {
        bm_status st = bm_thermo_chem_params_check(params);
        if (st != BM_OK) return st;
        bm_thermo_buf all[18] = {nasa7, mw, nu_fwd, nu_rev, arrh, rxn_type,
                                 tb_eff, arrh_low, troe, temp, pres, y_mass,
                                 wdot_out, cp_out, h_out, s_out, g_out, qdot_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 18u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t B = params->batch, K = params->n_species, R = params->n_rxns;
        const size_t n7_len = (size_t)K * BM_THERMO_NASA7_STRIDE * 4u;
        const size_t k4 = (size_t)K * 4u, rk4 = (size_t)R * K * 4u;
        const size_t r3 = (size_t)R * 3u * 4u, r4 = (size_t)R * 4u * 4u;
        const size_t r1 = (size_t)R * 4u, b4 = (size_t)B * 4u;
        const size_t bk4 = (size_t)B * K * 4u, br4 = (size_t)B * R * 4u;

        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)nasa7.buf, nasa7.off, n7_len) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)mw.buf, mw.off, k4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)nu_fwd.buf, nu_fwd.off, rk4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)nu_rev.buf, nu_rev.off, rk4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)arrh.buf, arrh.off, r3) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)temp.buf, temp.off, b4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)pres.buf, pres.off, b4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)y_mass.buf, y_mass.off, bk4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)wdot_out.buf, wdot_out.off, bk4)) {
            return BM_ERR_ARG;
        }
        if (rxn_type.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)rxn_type.buf, rxn_type.off, r1)) return BM_ERR_ARG;
        if (tb_eff.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)tb_eff.buf, tb_eff.off, rk4)) return BM_ERR_ARG;
        if (arrh_low.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)arrh_low.buf, arrh_low.off, r3)) return BM_ERR_ARG;
        if (troe.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)troe.buf, troe.off, r4)) return BM_ERR_ARG;
        if (cp_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)cp_out.buf, cp_out.off, bk4)) return BM_ERR_ARG;
        if (h_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)h_out.buf, h_out.off, bk4)) return BM_ERR_ARG;
        if (s_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)s_out.buf, s_out.off, bk4)) return BM_ERR_ARG;
        if (g_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)g_out.buf, g_out.off, bk4)) return BM_ERR_ARG;
        if (qdot_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)qdot_out.buf, qdot_out.off, br4)) return BM_ERR_ARG;

        th_mtl_range outs[6] = {
            {(__bridge id<MTLBuffer>)wdot_out.buf, wdot_out.off, bk4},
            {(__bridge id<MTLBuffer>)cp_out.buf, cp_out.off, cp_out.buf != NULL ? bk4 : 0u},
            {(__bridge id<MTLBuffer>)h_out.buf, h_out.off, h_out.buf != NULL ? bk4 : 0u},
            {(__bridge id<MTLBuffer>)s_out.buf, s_out.off, s_out.buf != NULL ? bk4 : 0u},
            {(__bridge id<MTLBuffer>)g_out.buf, g_out.off, g_out.buf != NULL ? bk4 : 0u},
            {(__bridge id<MTLBuffer>)qdot_out.buf, qdot_out.off, qdot_out.buf != NULL ? br4 : 0u},
        };
        th_mtl_range ins[12] = {
            {(__bridge id<MTLBuffer>)nasa7.buf, nasa7.off, n7_len},
            {(__bridge id<MTLBuffer>)mw.buf, mw.off, k4},
            {(__bridge id<MTLBuffer>)nu_fwd.buf, nu_fwd.off, rk4},
            {(__bridge id<MTLBuffer>)nu_rev.buf, nu_rev.off, rk4},
            {(__bridge id<MTLBuffer>)arrh.buf, arrh.off, r3},
            {(__bridge id<MTLBuffer>)rxn_type.buf, rxn_type.off, rxn_type.buf != NULL ? r1 : 0u},
            {(__bridge id<MTLBuffer>)tb_eff.buf, tb_eff.off, tb_eff.buf != NULL ? rk4 : 0u},
            {(__bridge id<MTLBuffer>)arrh_low.buf, arrh_low.off, arrh_low.buf != NULL ? r3 : 0u},
            {(__bridge id<MTLBuffer>)troe.buf, troe.off, troe.buf != NULL ? r4 : 0u},
            {(__bridge id<MTLBuffer>)temp.buf, temp.off, b4},
            {(__bridge id<MTLBuffer>)pres.buf, pres.off, b4},
            {(__bridge id<MTLBuffer>)y_mass.buf, y_mass.off, bk4},
        };
        if (check_mtl_overlaps(outs, 6u, ins, 12u)) return BM_ERR_ARG;

        bm_thermo_mode eff = ctx->mode;
        if (eff == BM_THERMO_AUTO) {
            if (has_priv) eff = BM_THERMO_GPU;
            else eff = ((uint64_t)B * R >= 8192ull) ? BM_THERMO_GPU : BM_THERMO_CPU;
        }
        if (eff == BM_THERMO_CPU) {
            return bm_cpu_thermo_chem_rates_f32(
                (const float *)shared_ptr(nasa7), (const float *)shared_ptr(mw),
                (const float *)shared_ptr(nu_fwd), (const float *)shared_ptr(nu_rev),
                (const float *)shared_ptr(arrh), (const uint32_t *)shared_ptr(rxn_type),
                (const float *)shared_ptr(tb_eff), (const float *)shared_ptr(arrh_low),
                (const float *)shared_ptr(troe), (const float *)shared_ptr(temp),
                (const float *)shared_ptr(pres), (const float *)shared_ptr(y_mass),
                (float *)shared_ptr(wdot_out), (float *)shared_ptr(cp_out),
                (float *)shared_ptr(h_out), (float *)shared_ptr(s_out),
                (float *)shared_ptr(g_out), (float *)shared_ptr(qdot_out),
                params, info);
        }

        const uint64_t key = th_shape_key(THOP_CHEM, B, K, R, qdot_out.buf != NULL ? 1ull : 0ull);
        uint32_t split = B;
        int is_probe = 0;
        if (eff == BM_THERMO_HETERO) {
            int force_int = 0;
            double frac = hetero_choose_frac(ctx, THOP_CHEM, key, 0.85, &is_probe, &force_int);
            uint64_t step = cacheline_step_u64((uint64_t)K * 4ull);
            if (qdot_out.buf != NULL) step = lcm_u64(step, cacheline_step_u64((uint64_t)R * 4ull));
            split = choose_aligned_split(B, frac, step, force_int);
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_thermo_chem_rates_f32(
                (const float *)shared_ptr(nasa7), (const float *)shared_ptr(mw),
                (const float *)shared_ptr(nu_fwd), (const float *)shared_ptr(nu_rev),
                (const float *)shared_ptr(arrh), (const uint32_t *)shared_ptr(rxn_type),
                (const float *)shared_ptr(tb_eff), (const float *)shared_ptr(arrh_low),
                (const float *)shared_ptr(troe), (const float *)shared_ptr(temp),
                (const float *)shared_ptr(pres), (const float *)shared_ptr(y_mass),
                (float *)shared_ptr(wdot_out), (float *)shared_ptr(cp_out),
                (float *)shared_ptr(h_out), (float *)shared_ptr(s_out),
                (float *)shared_ptr(g_out), (float *)shared_ptr(qdot_out),
                params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_THERMO_HETERO) {
                hetero_record(ctx, THOP_CHEM, key, 0u, B, 0.0, (double)dt, (double)dt, 0.85);
            }
            return st;
        }

        const int gpu_only = (split == B);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmThermoScratch *sc = nil;
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_chem_internal(ctx, cb, nasa7, mw, nu_fwd, nu_rev, arrh,
                                  rxn_type, tb_eff, arrh_low, troe, temp, pres,
                                  y_mass, wdot_out, cp_out, h_out, s_out, g_out,
                                  qdot_out, (bm_thermo_buf){NULL, 0u}, params,
                                  0u, split, info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t cpu_ns = 0ull;
        if (!gpu_only) {
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_thermo_cpu_chem_range(
                (const float *)shared_ptr(nasa7), (const float *)shared_ptr(mw),
                (const float *)shared_ptr(nu_fwd), (const float *)shared_ptr(nu_rev),
                (const float *)shared_ptr(arrh), (const uint32_t *)shared_ptr(rxn_type),
                (const float *)shared_ptr(tb_eff), (const float *)shared_ptr(arrh_low),
                (const float *)shared_ptr(troe), (const float *)shared_ptr(temp),
                (const float *)shared_ptr(pres), (const float *)shared_ptr(y_mass),
                (float *)shared_ptr(wdot_out), (float *)shared_ptr(cp_out),
                (float *)shared_ptr(h_out), (float *)shared_ptr(s_out),
                (float *)shared_ptr(g_out), (float *)shared_ptr(qdot_out),
                params, split, B, &c_tot, &c_sc, &c_ss, &c_pk);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, (info != NULL || is_probe != 0), &gpu_ns);
        ThStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) return wst;
        bm_status fin = merge_err(flags_to_status(hs.status_flags), cst);
        if (fin != BM_OK) return fin;

        uint64_t wall_ns = bm_cpu_now_ns() - wall0;
        if (eff == BM_THERMO_HETERO) {
            hetero_record(ctx, THOP_CHEM, key, split, B - split, gpu_ns,
                          (double)cpu_ns, (double)wall_ns, 0.85);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->total_value = (double)hs.total + c_tot;
            info->gpu_ns = gpu_ns;
            double m_sc = 0.0, m_ss = 0.0;
            merge_ssq_host((double)hs.ssq.sc, (double)hs.ssq.ss, c_sc, c_ss, &m_sc, &m_ss);
            uint64_t cnt = (uint64_t)B * K;
            info->output_rms = (cnt > 0ull && m_sc > 0.0) ? (m_sc * sqrt(m_ss / (double)cnt)) : 0.0;
            info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        }
        return BM_OK;
    }
}

// 3. Synchronous Stiff 0D Autoignition Reactor
bm_status bm_gpu_thermo_reactor_f32(
    bm_gpu_thermo *ctx, bm_thermo_buf nasa7, bm_thermo_buf mw,
    bm_thermo_buf nu_fwd, bm_thermo_buf nu_rev, bm_thermo_buf arrh,
    bm_thermo_buf rxn_type, bm_thermo_buf tb_eff, bm_thermo_buf arrh_low,
    bm_thermo_buf troe, bm_thermo_buf temp_in, bm_thermo_buf pres_in,
    bm_thermo_buf y_in, bm_thermo_buf temp_out, bm_thermo_buf pres_out,
    bm_thermo_buf y_out, bm_thermo_buf h_err_out,
    const bm_thermo_reactor_params *params, bm_thermo_info *info)
{
    @autoreleasepool {
        bm_status st = bm_thermo_reactor_params_check(params);
        if (st != BM_OK) return st;
        bm_thermo_buf all[16] = {nasa7, mw, nu_fwd, nu_rev, arrh, rxn_type,
                                 tb_eff, arrh_low, troe, temp_in, pres_in, y_in,
                                 temp_out, pres_out, y_out, h_err_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 16u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t B = params->batch, K = params->n_species, R = params->n_rxns;
        const size_t n7_len = (size_t)K * BM_THERMO_NASA7_STRIDE * 4u;
        const size_t k4 = (size_t)K * 4u, rk4 = (size_t)R * K * 4u;
        const size_t r3 = (size_t)R * 3u * 4u, r4 = (size_t)R * 4u * 4u;
        const size_t r1 = (size_t)R * 4u, b4 = (size_t)B * 4u;
        const size_t bk4 = (size_t)B * K * 4u;

        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)nasa7.buf, nasa7.off, n7_len) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)mw.buf, mw.off, k4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)nu_fwd.buf, nu_fwd.off, rk4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)nu_rev.buf, nu_rev.off, rk4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)arrh.buf, arrh.off, r3) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)temp_in.buf, temp_in.off, b4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)pres_in.buf, pres_in.off, b4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)y_in.buf, y_in.off, bk4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)temp_out.buf, temp_out.off, b4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)y_out.buf, y_out.off, bk4)) {
            return BM_ERR_ARG;
        }
        if (rxn_type.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)rxn_type.buf, rxn_type.off, r1)) return BM_ERR_ARG;
        if (tb_eff.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)tb_eff.buf, tb_eff.off, rk4)) return BM_ERR_ARG;
        if (arrh_low.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)arrh_low.buf, arrh_low.off, r3)) return BM_ERR_ARG;
        if (troe.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)troe.buf, troe.off, r4)) return BM_ERR_ARG;
        if (pres_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)pres_out.buf, pres_out.off, b4)) return BM_ERR_ARG;
        if (h_err_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)h_err_out.buf, h_err_out.off, b4)) return BM_ERR_ARG;

        th_mtl_range outs[4] = {
            {(__bridge id<MTLBuffer>)temp_out.buf, temp_out.off, b4},
            {(__bridge id<MTLBuffer>)pres_out.buf, pres_out.off, pres_out.buf != NULL ? b4 : 0u},
            {(__bridge id<MTLBuffer>)y_out.buf, y_out.off, bk4},
            {(__bridge id<MTLBuffer>)h_err_out.buf, h_err_out.off, h_err_out.buf != NULL ? b4 : 0u},
        };
        th_mtl_range ins[12] = {
            {(__bridge id<MTLBuffer>)nasa7.buf, nasa7.off, n7_len},
            {(__bridge id<MTLBuffer>)mw.buf, mw.off, k4},
            {(__bridge id<MTLBuffer>)nu_fwd.buf, nu_fwd.off, rk4},
            {(__bridge id<MTLBuffer>)nu_rev.buf, nu_rev.off, rk4},
            {(__bridge id<MTLBuffer>)arrh.buf, arrh.off, r3},
            {(__bridge id<MTLBuffer>)rxn_type.buf, rxn_type.off, rxn_type.buf != NULL ? r1 : 0u},
            {(__bridge id<MTLBuffer>)tb_eff.buf, tb_eff.off, tb_eff.buf != NULL ? rk4 : 0u},
            {(__bridge id<MTLBuffer>)arrh_low.buf, arrh_low.off, arrh_low.buf != NULL ? r3 : 0u},
            {(__bridge id<MTLBuffer>)troe.buf, troe.off, troe.buf != NULL ? r4 : 0u},
            {(__bridge id<MTLBuffer>)temp_in.buf, temp_in.off, b4},
            {(__bridge id<MTLBuffer>)pres_in.buf, pres_in.off, b4},
            {(__bridge id<MTLBuffer>)y_in.buf, y_in.off, bk4},
        };
        if (check_mtl_overlaps(outs, 4u, ins, 12u)) return BM_ERR_ARG;

        bm_thermo_mode eff = ctx->mode;
        if (eff == BM_THERMO_AUTO) {
            if (has_priv) eff = BM_THERMO_GPU;
            else eff = ((uint64_t)B * params->n_sub >= 512ull) ? BM_THERMO_GPU : BM_THERMO_CPU;
        }
        if (eff == BM_THERMO_CPU) {
            return bm_cpu_thermo_reactor_f32(
                (const float *)shared_ptr(nasa7), (const float *)shared_ptr(mw),
                (const float *)shared_ptr(nu_fwd), (const float *)shared_ptr(nu_rev),
                (const float *)shared_ptr(arrh), (const uint32_t *)shared_ptr(rxn_type),
                (const float *)shared_ptr(tb_eff), (const float *)shared_ptr(arrh_low),
                (const float *)shared_ptr(troe), (const float *)shared_ptr(temp_in),
                (const float *)shared_ptr(pres_in), (const float *)shared_ptr(y_in),
                (float *)shared_ptr(temp_out), (float *)shared_ptr(pres_out),
                (float *)shared_ptr(y_out), (float *)shared_ptr(h_err_out),
                params, info);
        }

        const uint64_t key = th_shape_key(THOP_REACTOR, B, K, R,
                                          ((uint64_t)params->n_sub << 2) | (uint64_t)params->mode);
        uint32_t split = B;
        int is_probe = 0;
        if (eff == BM_THERMO_HETERO) {
            int force_int = 0;
            double frac = hetero_choose_frac(ctx, THOP_REACTOR, key, 0.85, &is_probe, &force_int);
            uint64_t step = lcm_u64(cacheline_step_u64(4ull),
                                    cacheline_step_u64((uint64_t)K * 4ull));
            split = choose_aligned_split(B, frac, step, force_int);
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_thermo_reactor_f32(
                (const float *)shared_ptr(nasa7), (const float *)shared_ptr(mw),
                (const float *)shared_ptr(nu_fwd), (const float *)shared_ptr(nu_rev),
                (const float *)shared_ptr(arrh), (const uint32_t *)shared_ptr(rxn_type),
                (const float *)shared_ptr(tb_eff), (const float *)shared_ptr(arrh_low),
                (const float *)shared_ptr(troe), (const float *)shared_ptr(temp_in),
                (const float *)shared_ptr(pres_in), (const float *)shared_ptr(y_in),
                (float *)shared_ptr(temp_out), (float *)shared_ptr(pres_out),
                (float *)shared_ptr(y_out), (float *)shared_ptr(h_err_out),
                params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_THERMO_HETERO) {
                hetero_record(ctx, THOP_REACTOR, key, 0u, B, 0.0, (double)dt, (double)dt, 0.85);
            }
            return st;
        }

        const int gpu_only = (split == B);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmThermoScratch *sc = nil;
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_reactor_internal(ctx, cb, nasa7, mw, nu_fwd, nu_rev, arrh,
                                     rxn_type, tb_eff, arrh_low, troe, temp_in,
                                     pres_in, y_in, temp_out, pres_out, y_out,
                                     h_err_out, (bm_thermo_buf){NULL, 0u},
                                     params, 0u, split, info != NULL ? 1 : 0,
                                     &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_tsum = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_st = 0u;
        uint64_t cpu_ns = 0ull;
        if (!gpu_only) {
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_thermo_cpu_reactor_range(
                (const float *)shared_ptr(nasa7), (const float *)shared_ptr(mw),
                (const float *)shared_ptr(nu_fwd), (const float *)shared_ptr(nu_rev),
                (const float *)shared_ptr(arrh), (const uint32_t *)shared_ptr(rxn_type),
                (const float *)shared_ptr(tb_eff), (const float *)shared_ptr(arrh_low),
                (const float *)shared_ptr(troe), (const float *)shared_ptr(temp_in),
                (const float *)shared_ptr(pres_in), (const float *)shared_ptr(y_in),
                (float *)shared_ptr(temp_out), (float *)shared_ptr(pres_out),
                (float *)shared_ptr(y_out), (float *)shared_ptr(h_err_out),
                params, split, B, &c_tsum, &c_st, &c_sc, &c_ss, &c_pk);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, (info != NULL || is_probe != 0), &gpu_ns);
        ThStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) return wst;
        bm_status fin = merge_err(flags_to_status(hs.status_flags), cst);
        if (fin != BM_OK) return fin;

        uint64_t wall_ns = bm_cpu_now_ns() - wall0;
        if (eff == BM_THERMO_HETERO) {
            hetero_record(ctx, THOP_REACTOR, key, split, B - split, gpu_ns,
                          (double)cpu_ns, (double)wall_ns, 0.85);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->iters_used = hs.iters_max > c_st ? hs.iters_max : c_st;
            info->total_value = (double)hs.total + c_tsum;
            info->gpu_ns = gpu_ns;
            double m_sc = 0.0, m_ss = 0.0;
            merge_ssq_host((double)hs.ssq.sc, (double)hs.ssq.ss, c_sc, c_ss, &m_sc, &m_ss);
            info->output_rms = (B > 0u && m_sc > 0.0) ? (m_sc * sqrt(m_ss / (double)B)) : 0.0;
            info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        }
        return BM_OK;
    }
}

// 4. Synchronous Chapman-Enskog Transport
bm_status bm_gpu_thermo_transport_f32(
    bm_gpu_thermo *ctx, bm_thermo_buf mw, bm_thermo_buf sigma,
    bm_thermo_buf eps_kb, bm_thermo_buf cp_over_r, bm_thermo_buf temp,
    bm_thermo_buf pres, bm_thermo_buf x_mole, bm_thermo_buf grad_x,
    bm_thermo_buf mu_out, bm_thermo_buf lambda_out, bm_thermo_buf dkm_out,
    bm_thermo_buf dij_out, bm_thermo_buf flux_out,
    const bm_thermo_transport_params *params, bm_thermo_info *info)
{
    @autoreleasepool {
        bm_status st = bm_thermo_transport_params_check(params);
        if (st != BM_OK) return st;
        if (flux_out.buf != NULL && grad_x.buf == NULL) return BM_ERR_ARG;
        bm_thermo_buf all[13] = {mw, sigma, eps_kb, cp_over_r, temp, pres,
                                 x_mole, grad_x, mu_out, lambda_out, dkm_out,
                                 dij_out, flux_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 13u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t B = params->batch, K = params->n_species;
        const size_t k4 = (size_t)K * 4u, b4 = (size_t)B * 4u;
        const size_t bk4 = (size_t)B * K * 4u, bkk4 = (size_t)B * K * K * 4u;
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)mw.buf, mw.off, k4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)sigma.buf, sigma.off, k4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)eps_kb.buf, eps_kb.off, k4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)temp.buf, temp.off, b4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)pres.buf, pres.off, b4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)x_mole.buf, x_mole.off, bk4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)mu_out.buf, mu_out.off, b4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)lambda_out.buf, lambda_out.off, b4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)dkm_out.buf, dkm_out.off, bk4)) {
            return BM_ERR_ARG;
        }
        if (cp_over_r.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)cp_over_r.buf, cp_over_r.off, k4)) return BM_ERR_ARG;
        if (grad_x.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)grad_x.buf, grad_x.off, bk4)) return BM_ERR_ARG;
        if (dij_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)dij_out.buf, dij_out.off, bkk4)) return BM_ERR_ARG;
        if (flux_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)flux_out.buf, flux_out.off, bk4)) return BM_ERR_ARG;

        th_mtl_range outs[5] = {
            {(__bridge id<MTLBuffer>)mu_out.buf, mu_out.off, b4},
            {(__bridge id<MTLBuffer>)lambda_out.buf, lambda_out.off, b4},
            {(__bridge id<MTLBuffer>)dkm_out.buf, dkm_out.off, bk4},
            {(__bridge id<MTLBuffer>)dij_out.buf, dij_out.off, dij_out.buf != NULL ? bkk4 : 0u},
            {(__bridge id<MTLBuffer>)flux_out.buf, flux_out.off, flux_out.buf != NULL ? bk4 : 0u},
        };
        th_mtl_range ins[8] = {
            {(__bridge id<MTLBuffer>)mw.buf, mw.off, k4},
            {(__bridge id<MTLBuffer>)sigma.buf, sigma.off, k4},
            {(__bridge id<MTLBuffer>)eps_kb.buf, eps_kb.off, k4},
            {(__bridge id<MTLBuffer>)cp_over_r.buf, cp_over_r.off, cp_over_r.buf != NULL ? k4 : 0u},
            {(__bridge id<MTLBuffer>)temp.buf, temp.off, b4},
            {(__bridge id<MTLBuffer>)pres.buf, pres.off, b4},
            {(__bridge id<MTLBuffer>)x_mole.buf, x_mole.off, bk4},
            {(__bridge id<MTLBuffer>)grad_x.buf, grad_x.off, grad_x.buf != NULL ? bk4 : 0u},
        };
        if (check_mtl_overlaps(outs, 5u, ins, 8u)) return BM_ERR_ARG;

        bm_thermo_mode eff = ctx->mode;
        if (eff == BM_THERMO_AUTO) {
            if (has_priv) eff = BM_THERMO_GPU;
            else eff = ((uint64_t)B * K * K >= 16384ull) ? BM_THERMO_GPU : BM_THERMO_CPU;
        }
        if (eff == BM_THERMO_CPU) {
            return bm_cpu_thermo_transport_f32(
                (const float *)shared_ptr(mw), (const float *)shared_ptr(sigma),
                (const float *)shared_ptr(eps_kb), (const float *)shared_ptr(cp_over_r),
                (const float *)shared_ptr(temp), (const float *)shared_ptr(pres),
                (const float *)shared_ptr(x_mole), (const float *)shared_ptr(grad_x),
                (float *)shared_ptr(mu_out), (float *)shared_ptr(lambda_out),
                (float *)shared_ptr(dkm_out), (float *)shared_ptr(dij_out),
                (float *)shared_ptr(flux_out), params, info);
        }

        const uint64_t key = th_shape_key(THOP_TRANS, B, K, (uint64_t)params->cond_rule,
                                          (dij_out.buf != NULL ? 1ull : 0ull) | (flux_out.buf != NULL ? 2ull : 0ull));
        uint32_t split = B;
        int is_probe = 0;
        if (eff == BM_THERMO_HETERO) {
            int force_int = 0;
            double frac = hetero_choose_frac(ctx, THOP_TRANS, key, 0.85, &is_probe, &force_int);
            uint64_t step = lcm_u64(cacheline_step_u64(4ull),
                                    cacheline_step_u64((uint64_t)K * 4ull));
            if (dij_out.buf != NULL) step = lcm_u64(step, cacheline_step_u64((uint64_t)K * K * 4ull));
            split = choose_aligned_split(B, frac, step, force_int);
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_thermo_transport_f32(
                (const float *)shared_ptr(mw), (const float *)shared_ptr(sigma),
                (const float *)shared_ptr(eps_kb), (const float *)shared_ptr(cp_over_r),
                (const float *)shared_ptr(temp), (const float *)shared_ptr(pres),
                (const float *)shared_ptr(x_mole), (const float *)shared_ptr(grad_x),
                (float *)shared_ptr(mu_out), (float *)shared_ptr(lambda_out),
                (float *)shared_ptr(dkm_out), (float *)shared_ptr(dij_out),
                (float *)shared_ptr(flux_out), params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_THERMO_HETERO) {
                hetero_record(ctx, THOP_TRANS, key, 0u, B, 0.0, (double)dt, (double)dt, 0.85);
            }
            return st;
        }

        const int gpu_only = (split == B);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmThermoScratch *sc = nil;
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_transport_internal(ctx, cb, mw, sigma, eps_kb, cp_over_r,
                                       temp, pres, x_mole, grad_x, mu_out,
                                       lambda_out, dkm_out, dij_out, flux_out,
                                       (bm_thermo_buf){NULL, 0u}, params, 0u,
                                       split, info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_msum = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t cpu_ns = 0ull;
        if (!gpu_only) {
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_thermo_cpu_transport_range(
                (const float *)shared_ptr(mw), (const float *)shared_ptr(sigma),
                (const float *)shared_ptr(eps_kb), (const float *)shared_ptr(cp_over_r),
                (const float *)shared_ptr(temp), (const float *)shared_ptr(pres),
                (const float *)shared_ptr(x_mole), (const float *)shared_ptr(grad_x),
                (float *)shared_ptr(mu_out), (float *)shared_ptr(lambda_out),
                (float *)shared_ptr(dkm_out), (float *)shared_ptr(dij_out),
                (float *)shared_ptr(flux_out), params, split, B, &c_msum,
                &c_sc, &c_ss, &c_pk);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, (info != NULL || is_probe != 0), &gpu_ns);
        ThStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) return wst;
        bm_status fin = merge_err(flags_to_status(hs.status_flags), cst);
        if (fin != BM_OK) return fin;

        uint64_t wall_ns = bm_cpu_now_ns() - wall0;
        if (eff == BM_THERMO_HETERO) {
            hetero_record(ctx, THOP_TRANS, key, split, B - split, gpu_ns,
                          (double)cpu_ns, (double)wall_ns, 0.85);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->total_value = (double)hs.total + c_msum;
            info->gpu_ns = gpu_ns;
            double m_sc = 0.0, m_ss = 0.0;
            merge_ssq_host((double)hs.ssq.sc, (double)hs.ssq.ss, c_sc, c_ss, &m_sc, &m_ss);
            info->output_rms = (B > 0u && m_sc > 0.0) ? (m_sc * sqrt(m_ss / (double)B)) : 0.0;
            info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        }
        return BM_OK;
    }
}

// 5. Synchronous Gibbs Equilibrium
bm_status bm_gpu_thermo_gibbs_eq_f32(
    bm_gpu_thermo *ctx, bm_thermo_buf nasa7, bm_thermo_buf elem_mat,
    bm_thermo_buf temp_in, bm_thermo_buf pres, bm_thermo_buf b_elem,
    bm_thermo_buf h_target, bm_thermo_buf n_out, bm_thermo_buf temp_out,
    bm_thermo_buf gibbs_out, bm_thermo_buf pi_out, bm_thermo_buf iters_out,
    const bm_thermo_gibbs_params *params, bm_thermo_info *info)
{
    @autoreleasepool {
        bm_status st = bm_thermo_gibbs_params_check(params);
        if (st != BM_OK) return st;
        const int hp = (params->mode == BM_THERMO_GIBBS_HP);
        if (hp && h_target.buf == NULL) return BM_ERR_ARG;
        bm_thermo_buf all[11] = {nasa7, elem_mat, temp_in, pres, b_elem,
                                 hp ? h_target : (bm_thermo_buf){NULL, 0u},
                                 n_out, temp_out, gibbs_out, pi_out, iters_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 11u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t B = params->batch, K = params->n_species, E = params->n_elems;
        const size_t n7_len = (size_t)K * BM_THERMO_NASA7_STRIDE * 4u;
        const size_t ek4 = (size_t)E * K * 4u, b4 = (size_t)B * 4u;
        const size_t bk4 = (size_t)B * K * 4u, be4 = (size_t)B * E * 4u;
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)nasa7.buf, nasa7.off, n7_len) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)elem_mat.buf, elem_mat.off, ek4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)temp_in.buf, temp_in.off, b4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)pres.buf, pres.off, b4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)b_elem.buf, b_elem.off, be4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)n_out.buf, n_out.off, bk4)) {
            return BM_ERR_ARG;
        }
        if (hp && !check_range(ctx->dev, (__bridge id<MTLBuffer>)h_target.buf, h_target.off, b4)) return BM_ERR_ARG;
        if (temp_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)temp_out.buf, temp_out.off, b4)) return BM_ERR_ARG;
        if (gibbs_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)gibbs_out.buf, gibbs_out.off, b4)) return BM_ERR_ARG;
        if (pi_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)pi_out.buf, pi_out.off, be4)) return BM_ERR_ARG;
        if (iters_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)iters_out.buf, iters_out.off, b4)) return BM_ERR_ARG;

        th_mtl_range outs[5] = {
            {(__bridge id<MTLBuffer>)n_out.buf, n_out.off, bk4},
            {(__bridge id<MTLBuffer>)temp_out.buf, temp_out.off, temp_out.buf != NULL ? b4 : 0u},
            {(__bridge id<MTLBuffer>)gibbs_out.buf, gibbs_out.off, gibbs_out.buf != NULL ? b4 : 0u},
            {(__bridge id<MTLBuffer>)pi_out.buf, pi_out.off, pi_out.buf != NULL ? be4 : 0u},
            {(__bridge id<MTLBuffer>)iters_out.buf, iters_out.off, iters_out.buf != NULL ? b4 : 0u},
        };
        th_mtl_range ins[6] = {
            {(__bridge id<MTLBuffer>)nasa7.buf, nasa7.off, n7_len},
            {(__bridge id<MTLBuffer>)elem_mat.buf, elem_mat.off, ek4},
            {(__bridge id<MTLBuffer>)temp_in.buf, temp_in.off, b4},
            {(__bridge id<MTLBuffer>)pres.buf, pres.off, b4},
            {(__bridge id<MTLBuffer>)b_elem.buf, b_elem.off, be4},
            {(__bridge id<MTLBuffer>)h_target.buf, hp ? h_target.off : 0u, hp ? b4 : 0u},
        };
        if (check_mtl_overlaps(outs, 5u, ins, 6u)) return BM_ERR_ARG;

        bm_thermo_mode eff = ctx->mode;
        if (eff == BM_THERMO_AUTO) {
            if (has_priv) eff = BM_THERMO_GPU;
            else eff = ((uint64_t)B * K >= 1024ull) ? BM_THERMO_GPU : BM_THERMO_CPU;
        }
        if (eff == BM_THERMO_CPU) {
            return bm_cpu_thermo_gibbs_eq_f32(
                (const float *)shared_ptr(nasa7), (const float *)shared_ptr(elem_mat),
                (const float *)shared_ptr(temp_in), (const float *)shared_ptr(pres),
                (const float *)shared_ptr(b_elem),
                hp ? (const float *)shared_ptr(h_target) : NULL,
                (float *)shared_ptr(n_out), (float *)shared_ptr(temp_out),
                (float *)shared_ptr(gibbs_out), (float *)shared_ptr(pi_out),
                (uint32_t *)shared_ptr(iters_out), params, info);
        }

        const uint64_t key = th_shape_key(THOP_GIBBS, B, K, E, (uint64_t)params->mode);
        uint32_t split = B;
        int is_probe = 0;
        if (eff == BM_THERMO_HETERO) {
            int force_int = 0;
            double frac = hetero_choose_frac(ctx, THOP_GIBBS, key, 0.50, &is_probe, &force_int);
            uint64_t step = cacheline_step_u64((uint64_t)K * 4ull);
            if (temp_out.buf != NULL || gibbs_out.buf != NULL || iters_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64(4ull));
            }
            if (pi_out.buf != NULL) step = lcm_u64(step, cacheline_step_u64((uint64_t)E * 4ull));
            split = choose_aligned_split(B, frac, step, force_int);
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_thermo_gibbs_eq_f32(
                (const float *)shared_ptr(nasa7), (const float *)shared_ptr(elem_mat),
                (const float *)shared_ptr(temp_in), (const float *)shared_ptr(pres),
                (const float *)shared_ptr(b_elem),
                hp ? (const float *)shared_ptr(h_target) : NULL,
                (float *)shared_ptr(n_out), (float *)shared_ptr(temp_out),
                (float *)shared_ptr(gibbs_out), (float *)shared_ptr(pi_out),
                (uint32_t *)shared_ptr(iters_out), params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_THERMO_HETERO) {
                hetero_record(ctx, THOP_GIBBS, key, 0u, B, 0.0, (double)dt, (double)dt, 0.50);
            }
            return st;
        }

        const int gpu_only = (split == B);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmThermoScratch *sc = nil;
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_gibbs_internal(ctx, cb, nasa7, elem_mat, temp_in, pres,
                                   b_elem, h_target, n_out, temp_out, gibbs_out,
                                   pi_out, iters_out, (bm_thermo_buf){NULL, 0u},
                                   params, 0u, split, info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_gsum = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_it = 0u;
        uint64_t cpu_ns = 0ull;
        if (!gpu_only) {
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_thermo_cpu_gibbs_range(
                (const float *)shared_ptr(nasa7), (const float *)shared_ptr(elem_mat),
                (const float *)shared_ptr(temp_in), (const float *)shared_ptr(pres),
                (const float *)shared_ptr(b_elem),
                hp ? (const float *)shared_ptr(h_target) : NULL,
                (float *)shared_ptr(n_out), (float *)shared_ptr(temp_out),
                (float *)shared_ptr(gibbs_out), (float *)shared_ptr(pi_out),
                (uint32_t *)shared_ptr(iters_out), params, split, B, &c_gsum,
                &c_it, &c_sc, &c_ss, &c_pk);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, (info != NULL || is_probe != 0), &gpu_ns);
        ThStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) return wst;
        bm_status fin = merge_err(flags_to_status(hs.status_flags), cst);
        if (fin != BM_OK) return fin;

        uint64_t wall_ns = bm_cpu_now_ns() - wall0;
        if (eff == BM_THERMO_HETERO) {
            hetero_record(ctx, THOP_GIBBS, key, split, B - split, gpu_ns,
                          (double)cpu_ns, (double)wall_ns, 0.50);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->iters_used = hs.iters_max > c_it ? hs.iters_max : c_it;
            info->total_value = (double)hs.total + c_gsum;
            info->gpu_ns = gpu_ns;
            double m_sc = 0.0, m_ss = 0.0;
            merge_ssq_host((double)hs.ssq.sc, (double)hs.ssq.ss, c_sc, c_ss, &m_sc, &m_ss);
            uint64_t cnt = (uint64_t)B * K;
            info->output_rms = (cnt > 0ull && m_sc > 0.0) ? (m_sc * sqrt(m_ss / (double)cnt)) : 0.0;
            info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        }
        return BM_OK;
    }
}

// 6. Synchronous Gray Diffuse Enclosure Radiosity
bm_status bm_gpu_thermo_radiosity_f32(
    bm_gpu_thermo *ctx, bm_thermo_buf view_factors, bm_thermo_buf area,
    bm_thermo_buf emissivity, bm_thermo_buf bc_type, bm_thermo_buf bc_val,
    bm_thermo_buf h_conv, bm_thermo_buf t_inf, bm_thermo_buf j_out,
    bm_thermo_buf q_out, bm_thermo_buf t_out, bm_thermo_buf g_out,
    const bm_thermo_rad_params *params, bm_thermo_info *info)
{
    @autoreleasepool {
        bm_status st = bm_thermo_rad_params_check(params);
        if (st != BM_OK) return st;
        bm_thermo_buf all[11] = {view_factors, area, emissivity, bc_type,
                                 bc_val, h_conv, t_inf, j_out, q_out, t_out,
                                 g_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 11u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t B = params->batch, N = params->n_surf;
        const int shared_vf = (params->flags & BM_THERMO_RAD_FLAG_SHARED_VF) != 0u;
        const size_t vf4 = (size_t)(shared_vf ? 1u : B) * N * N * 4u;
        const size_t bn4 = (size_t)B * N * 4u;
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)view_factors.buf, view_factors.off, vf4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)area.buf, area.off, bn4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)emissivity.buf, emissivity.off, bn4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)bc_val.buf, bc_val.off, bn4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)j_out.buf, j_out.off, bn4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)q_out.buf, q_out.off, bn4) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)t_out.buf, t_out.off, bn4)) {
            return BM_ERR_ARG;
        }
        if (bc_type.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)bc_type.buf, bc_type.off, bn4)) return BM_ERR_ARG;
        if (h_conv.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)h_conv.buf, h_conv.off, bn4)) return BM_ERR_ARG;
        if (t_inf.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)t_inf.buf, t_inf.off, bn4)) return BM_ERR_ARG;
        if (g_out.buf != NULL && !check_range(ctx->dev, (__bridge id<MTLBuffer>)g_out.buf, g_out.off, bn4)) return BM_ERR_ARG;

        th_mtl_range outs[4] = {
            {(__bridge id<MTLBuffer>)j_out.buf, j_out.off, bn4},
            {(__bridge id<MTLBuffer>)q_out.buf, q_out.off, bn4},
            {(__bridge id<MTLBuffer>)t_out.buf, t_out.off, bn4},
            {(__bridge id<MTLBuffer>)g_out.buf, g_out.off, g_out.buf != NULL ? bn4 : 0u},
        };
        th_mtl_range ins[7] = {
            {(__bridge id<MTLBuffer>)view_factors.buf, view_factors.off, vf4},
            {(__bridge id<MTLBuffer>)area.buf, area.off, bn4},
            {(__bridge id<MTLBuffer>)emissivity.buf, emissivity.off, bn4},
            {(__bridge id<MTLBuffer>)bc_type.buf, bc_type.off, bc_type.buf != NULL ? bn4 : 0u},
            {(__bridge id<MTLBuffer>)bc_val.buf, bc_val.off, bn4},
            {(__bridge id<MTLBuffer>)h_conv.buf, h_conv.off, h_conv.buf != NULL ? bn4 : 0u},
            {(__bridge id<MTLBuffer>)t_inf.buf, t_inf.off, t_inf.buf != NULL ? bn4 : 0u},
        };
        if (check_mtl_overlaps(outs, 4u, ins, 7u)) return BM_ERR_ARG;

        bm_thermo_mode eff = ctx->mode;
        if (eff == BM_THERMO_AUTO) {
            if (has_priv) eff = BM_THERMO_GPU;
            else eff = ((uint64_t)B * N * N * N >= 1048576ull) ? BM_THERMO_GPU : BM_THERMO_CPU;
        }
        if (eff == BM_THERMO_CPU) {
            return bm_cpu_thermo_radiosity_f32(
                (const float *)shared_ptr(view_factors),
                (const float *)shared_ptr(area),
                (const float *)shared_ptr(emissivity),
                (const uint32_t *)shared_ptr(bc_type),
                (const float *)shared_ptr(bc_val),
                (const float *)shared_ptr(h_conv),
                (const float *)shared_ptr(t_inf),
                (float *)shared_ptr(j_out), (float *)shared_ptr(q_out),
                (float *)shared_ptr(t_out), (float *)shared_ptr(g_out),
                params, info);
        }

        const uint64_t key = th_shape_key(THOP_RAD, B, N, (uint64_t)shared_vf,
                                          (h_conv.buf != NULL ? 1ull : 0ull));
        uint32_t split = B;
        int is_probe = 0;
        if (eff == BM_THERMO_HETERO) {
            int force_int = 0;
            double frac = hetero_choose_frac(ctx, THOP_RAD, key, 0.35, &is_probe, &force_int);
            uint64_t step = cacheline_step_u64((uint64_t)N * 4ull);
            split = choose_aligned_split(B, frac, step, force_int);
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_thermo_radiosity_f32(
                (const float *)shared_ptr(view_factors),
                (const float *)shared_ptr(area),
                (const float *)shared_ptr(emissivity),
                (const uint32_t *)shared_ptr(bc_type),
                (const float *)shared_ptr(bc_val),
                (const float *)shared_ptr(h_conv),
                (const float *)shared_ptr(t_inf),
                (float *)shared_ptr(j_out), (float *)shared_ptr(q_out),
                (float *)shared_ptr(t_out), (float *)shared_ptr(g_out),
                params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_THERMO_HETERO) {
                hetero_record(ctx, THOP_RAD, key, 0u, B, 0.0, (double)dt, (double)dt, 0.35);
            }
            return st;
        }

        const int gpu_only = (split == B);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmThermoScratch *sc = nil;
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_rad_internal(ctx, cb, view_factors, area, emissivity,
                                 bc_type, bc_val, h_conv, t_inf, j_out, q_out,
                                 t_out, g_out, (bm_thermo_buf){NULL, 0u},
                                 params, 0u, split, info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_qsum = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_it = 0u;
        uint64_t cpu_ns = 0ull;
        if (!gpu_only) {
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_thermo_cpu_rad_range(
                (const float *)shared_ptr(view_factors),
                (const float *)shared_ptr(area),
                (const float *)shared_ptr(emissivity),
                (const uint32_t *)shared_ptr(bc_type),
                (const float *)shared_ptr(bc_val),
                (const float *)shared_ptr(h_conv),
                (const float *)shared_ptr(t_inf),
                (float *)shared_ptr(j_out), (float *)shared_ptr(q_out),
                (float *)shared_ptr(t_out), (float *)shared_ptr(g_out),
                params, split, B, &c_qsum, &c_it, &c_sc, &c_ss, &c_pk);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, (info != NULL || is_probe != 0), &gpu_ns);
        ThStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) return wst;
        bm_status fin = merge_err(flags_to_status(hs.status_flags), cst);
        if (fin != BM_OK) return fin;

        uint64_t wall_ns = bm_cpu_now_ns() - wall0;
        if (eff == BM_THERMO_HETERO) {
            hetero_record(ctx, THOP_RAD, key, split, B - split, gpu_ns,
                          (double)cpu_ns, (double)wall_ns, 0.35);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->iters_used = hs.iters_max > c_it ? hs.iters_max : c_it;
            info->total_value = (double)hs.total + c_qsum;
            info->gpu_ns = gpu_ns;
            double m_sc = 0.0, m_ss = 0.0;
            merge_ssq_host((double)hs.ssq.sc, (double)hs.ssq.ss, c_sc, c_ss, &m_sc, &m_ss);
            uint64_t cnt = (uint64_t)B * N;
            info->output_rms = (cnt > 0ull && m_sc > 0.0) ? (m_sc * sqrt(m_ss / (double)cnt)) : 0.0;
            info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        }
        return BM_OK;
    }
}
