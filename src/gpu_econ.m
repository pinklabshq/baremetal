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

#include <baremetal/econ.h>
#include <baremetal/timing.h>

#define ECON_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range helpers from src/cpu_econ.c
ECON_HIDDEN uint32_t bm_econ_pcores(void);
ECON_HIDDEN bm_status bm_econ_cpu_vfi_range(
    const float *k_grid_in, const float *z_grid_in, const float *pi_in,
    const float *econ_params_in, const float *v_init_in, float *v_out,
    float *policy_k_out, uint32_t *policy_idx_out, float *policy_c_out,
    float *resid_out, const bm_econ_vfi_params *params, uint32_t b0,
    uint32_t b1, uint32_t *iters_out, double *tot_out, double *aux_out,
    double *sc_out, double *ss_out, double *pk_out);
ECON_HIDDEN bm_status bm_econ_cpu_egm_range(
    const float *a_grid_in, const float *z_grid_in, const float *pi_in,
    const float *econ_params_in, const float *c_init_in, float *c_out,
    float *a_prime_out, float *euler_err_out, const bm_econ_egm_params *params,
    uint32_t b0, uint32_t b1, uint32_t *iters_out, double *tot_out,
    double *aux_out, double *sc_out, double *ss_out, double *pk_out);
ECON_HIDDEN bm_status bm_econ_cpu_aiyagari_range(
    const float *a_grid_in, const float *z_grid_in, const float *pi_in,
    const float *econ_params_in, const float *a_prime_in, float *g_out,
    float *c_out, float *a_prime_out, float *eq_out, float *resid_out,
    const bm_econ_aiyagari_params *params, uint32_t b0, uint32_t b1,
    uint32_t *iters_out, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);
ECON_HIDDEN bm_status bm_econ_cpu_dsge_qz_range(
    const float *a_in, const float *b_in, const float *c_in, float *p_out,
    float *q_out, uint32_t *bk_status_out, float *irf_out, float *cov_out,
    float *resid_out, const bm_econ_dsge_qz_params *params, uint32_t b0,
    uint32_t b1, uint32_t *det_out, double *tot_out, double *sc_out,
    double *ss_out, double *pk_out);
ECON_HIDDEN bm_status bm_econ_cpu_mfg_hjb_range(
    const float *a_grid_in, const float *z_grid_in, const float *lambda_in,
    const float *econ_params_in, const float *v_init_in, float *v_out,
    float *c_out, float *g_out, float *s_out, float *resid_out,
    const bm_econ_mfg_hjb_params *params, uint32_t b0, uint32_t b1,
    uint32_t *iters_out, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);
ECON_HIDDEN bm_status bm_econ_cpu_walras_range(
    const float *alpha_in, const float *endow_in, const float *sigma_in,
    const float *p_init_in, float *p_out, float *z_out, float *stats_out,
    const bm_econ_walras_params *params, uint32_t b0, uint32_t b1,
    uint32_t *iters_out, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);

#define ECON_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define ECON_POOL_KEEP 8u
#define ECON_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define ECON_SUM_BYTES ((size_t)BM_ECON_SUMMARY_WORDS * sizeof(uint32_t))
#define ECON_ST_NONFINITE 1u
#define ECON_ST_RANGE 2u

#define ECON_HETERO_CAL_CALLS 3u
#define ECON_HETERO_WINDOW 64u
#define ECON_HETERO_ALONE_TICK 32u
#define ECON_HETERO_MIN_FRAC 0.05
#define ECON_HETERO_MAX_FRAC 0.97
#define ECON_HETERO_HYSTERESIS 0.02
#define ECON_HETERO_RATE_ALPHA 0.50
#define ECON_HETERO_SNAP_RATIO 1.25

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_econ_mode m)
{
    return m >= BM_ECON_AUTO && m <= BM_ECON_HETERO;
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

typedef struct econ_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} econ_mtl_range;

static inline int mtl_ranges_overlap(econ_mtl_range a, econ_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const econ_mtl_range *outs, size_t n_outs,
                              const econ_mtl_range *ins, size_t n_ins)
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
    if ((f & ECON_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & ECON_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

static void host_rms_peak_f32(const float *a, size_t n, double *tot_out,
                              double *sc_out, double *ss_out, double *pk_out)
{
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double v = (double)a[i];
        tot += v;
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
    if (tot_out != NULL) *tot_out = tot;
    *sc_out = sc;
    *ss_out = ss;
    *pk_out = pk;
}

// ---------------------------------------------------------------------------
// Shared Host/Device Parameter & Status Structs
// ---------------------------------------------------------------------------

typedef struct EconStatHost {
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
} EconStatHost;

typedef struct EconVfiP {
    uint32_t b_start, b_end, nk, nz;
    uint32_t max_iters, howard_steps, mask, pad0;
    // mask: 1=shared_mk, 2=fixed_it, 4=has_v_init, 8=has_pol_idx,
    //       16=has_pol_c, 32=has_resid
    float tol;
    float pad1, pad2, pad3;
} EconVfiP;

typedef struct EconEgmP {
    uint32_t b_start, b_end, na, nz;
    uint32_t max_iters, mask, pad0, pad1;
    // mask: 1=shared_mk, 2=fixed_it, 4=has_c_init, 8=has_euler_out
    float tol;
    float pad2, pad3, pad4;
} EconEgmP;

typedef struct EconAiyP {
    uint32_t b_start, b_end, na, nz;
    uint32_t mode, max_ge, max_egm, max_dist;
    uint32_t mask, pad0, pad1, pad2;
    // mask: 1=shared_mk, 2=fixed_it, 4=has_c_out, 8=has_ap_out, 16=has_resid
    float r_lo, r_hi, tol_ge, tol_egm;
    float tol_dist, pad3, pad4, pad5;
} EconAiyP;

typedef struct EconDsgeP {
    uint32_t b_start, b_end, N, n1;
    uint32_t ns, irf_h, mask, pad0;
    // mask: 1=has_irf, 2=has_cov, 4=has_resid
    float cutoff;
    float pad1, pad2, pad3;
} EconDsgeP;

typedef struct EconMfgP {
    uint32_t b_start, b_end, na, nz;
    uint32_t max_hjb, max_kfe, mask, pad0;
    // mask: 1=shared_mk, 2=fixed_it, 4=has_v_init, 8=has_s_out, 16=has_resid
    float dt_hjb, dt_kfe, tol_hjb, tol_kfe;
} EconMfgP;

typedef struct EconWalP {
    uint32_t b_start, b_end, N, H;
    uint32_t max_iters, mask, pad0, pad1;
    // mask: 1=fixed_it, 2=has_p_init, 4=has_stats_out
    float tol;
    float pad2, pad3, pad4;
} EconWalP;

// ---------------------------------------------------------------------------
// Metal Shading Language Source (MTLMathModeSafe, split into clean chunks)
// ---------------------------------------------------------------------------

static const char *const k_econ_msl_part1 =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "constant uint ST_NONFIN = 1u;\n"
    "constant uint ST_RANGE  = 2u;\n"
    "\n"
    "struct EconStat {\n"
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
    "struct EconVfiP {\n"
    "    uint b_start, b_end, nk, nz;\n"
    "    uint max_iters, howard_steps, mask, pad0;\n"
    "    float tol, pad1, pad2, pad3;\n"
    "};\n"
    "\n"
    "struct EconEgmP {\n"
    "    uint b_start, b_end, na, nz;\n"
    "    uint max_iters, mask, pad0, pad1;\n"
    "    float tol, pad2, pad3, pad4;\n"
    "};\n"
    "\n"
    "struct EconAiyP {\n"
    "    uint b_start, b_end, na, nz;\n"
    "    uint mode, max_ge, max_egm, max_dist;\n"
    "    uint mask, pad0, pad1, pad2;\n"
    "    float r_lo, r_hi, tol_ge, tol_egm;\n"
    "    float tol_dist, pad3, pad4, pad5;\n"
    "};\n"
    "\n"
    "struct EconDsgeP {\n"
    "    uint b_start, b_end, N, n1;\n"
    "    uint ns, irf_h, mask, pad0;\n"
    "    float cutoff, pad1, pad2, pad3;\n"
    "};\n"
    "\n"
    "struct EconMfgP {\n"
    "    uint b_start, b_end, na, nz;\n"
    "    uint max_hjb, max_kfe, mask, pad0;\n"
    "    float dt_hjb, dt_kfe, tol_hjb, tol_kfe;\n"
    "};\n"
    "\n"
    "struct EconWalP {\n"
    "    uint b_start, b_end, N, H;\n"
    "    uint max_iters, mask, pad0, pad1;\n"
    "    float tol, pad2, pad3, pad4;\n"
    "};\n"
    "\n"
    "inline void st_set(device EconStat *st, uint bits) {\n"
    "    atomic_fetch_or_explicit(&st->status_flags, bits, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "inline void st_max_it(device EconStat *st, uint it) {\n"
    "    atomic_fetch_max_explicit(&st->max_iters, it, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "inline void st_max_aux_f(device EconStat *st, float v) {\n"
    "    if (isfinite(v) && v >= 0.0f) {\n"
    "        atomic_fetch_max_explicit(&st->aux_bits, as_type<uint>(v), memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "inline void st_add_total_f(device EconStat *st, float v) {\n"
    "    if (!isfinite(v)) return;\n"
    "    uint cur = atomic_load_explicit(&st->total_bits, memory_order_relaxed);\n"
    "    while (true) {\n"
    "        uint nxt = as_type<uint>(as_type<float>(cur) + v);\n"
    "        if (atomic_compare_exchange_weak_explicit(&st->total_bits, &cur, nxt,\n"
    "                                                  memory_order_relaxed,\n"
    "                                                  memory_order_relaxed)) {\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Double-float (df2) exact Knuth/Dekker arithmetic for QZ & reductions\n"
    "struct df2 { float hi; float lo; };\n"
    "inline df2 df_make(float x) { return {x, 0.0f}; }\n"
    "inline df2 df_neg(df2 a) { return {-a.hi, -a.lo}; }\n"
    "inline df2 df_abs(df2 a) { return (a.hi < 0.0f || (a.hi == 0.0f && a.lo < 0.0f)) ? df_neg(a) : a; }\n"
    "inline df2 df_quick_two_sum(float a, float b) {\n"
    "    float s = a + b;\n"
    "    float e = b - (s - a);\n"
    "    return {s, e};\n"
    "}\n"
    "inline df2 df_two_sum(float a, float b) {\n"
    "    float s = a + b;\n"
    "    float v = s - a;\n"
    "    float e = (a - (s - v)) + (b - v);\n"
    "    return {s, e};\n"
    "}\n"
    "inline df2 df_two_prod(float a, float b) {\n"
    "    float p = a * b;\n"
    "    float e = fma(a, b, -p);\n"
    "    return {p, e};\n"
    "}\n"
    "inline df2 df_add(df2 a, df2 b) {\n"
    "    df2 s = df_two_sum(a.hi, b.hi);\n"
    "    df2 t = df_two_sum(a.lo, b.lo);\n"
    "    s.lo += t.hi;\n"
    "    s = df_quick_two_sum(s.hi, s.lo);\n"
    "    s.lo += t.lo;\n"
    "    return df_quick_two_sum(s.hi, s.lo);\n"
    "}\n"
    "inline df2 df_sub(df2 a, df2 b) { return df_add(a, df_neg(b)); }\n"
    "inline df2 df_mul(df2 a, df2 b) {\n"
    "    df2 p = df_two_prod(a.hi, b.hi);\n"
    "    p.lo += fma(a.hi, b.lo, a.lo * b.hi);\n"
    "    return df_quick_two_sum(p.hi, p.lo);\n"
    "}\n"
    "inline df2 df_div(df2 a, df2 b) {\n"
    "    float q1 = a.hi / b.hi;\n"
    "    df2 r = df_sub(a, df_mul(b, df_make(q1)));\n"
    "    float q2 = r.hi / b.hi;\n"
    "    r = df_sub(r, df_mul(b, df_make(q2)));\n"
    "    float q3 = r.hi / b.hi;\n"
    "    df2 s = df_quick_two_sum(q1, q2);\n"
    "    return df_add(s, df_make(q3));\n"
    "}\n"
    "inline df2 df_add_fast(df2 a, df2 b) {\n"
    "    df2 s = df_two_sum(a.hi, b.hi);\n"
    "    s.lo += a.lo + b.lo;\n"
    "    return df_quick_two_sum(s.hi, s.lo);\n"
    "}\n"
    "inline df2 df_sub_fast(df2 a, df2 b) { return df_add_fast(a, df_neg(b)); }\n"
    "inline df2 df_recip(df2 b) {\n"
    "    float q1 = 1.0f / b.hi;\n"
    "    df2 r = df_sub_fast(df_make(1.0f), df_mul(b, df_make(q1)));\n"
    "    return df_quick_two_sum(q1, r.hi * q1);\n"
    "}\n"
    "inline df2 df_div_fast(df2 a, df2 b) {\n"
    "    float q1 = a.hi / b.hi;\n"
    "    df2 r = df_sub(a, df_mul(b, df_make(q1)));\n"
    "    float q2 = r.hi / b.hi;\n"
    "    return df_quick_two_sum(q1, q2);\n"
    "}\n"
    "inline df2 df_sqrt(df2 a) {\n"
    "    if (a.hi <= 0.0f) return {0.0f, 0.0f};\n"
    "    float x = sqrt(a.hi);\n"
    "    df2 x2 = df_two_prod(x, x);\n"
    "    df2 diff = df_sub(a, x2);\n"
    "    return df_quick_two_sum(x, diff.hi / (2.0f * x));\n"
    "}\n"
    "inline df2 df_hypot(df2 a, df2 b) {\n"
    "    df2 aa = df_abs(a), bb = df_abs(b);\n"
    "    df2 mx = (aa.hi > bb.hi || (aa.hi == bb.hi && aa.lo > bb.lo)) ? aa : bb;\n"
    "    if (mx.hi == 0.0f) return {0.0f, 0.0f};\n"
    "    df2 ra = df_div(aa, mx), rb = df_div(bb, mx);\n"
    "    return df_mul(mx, df_sqrt(df_add(df_mul(ra, ra), df_mul(rb, rb))));\n"
    "}\n"
    "\n"
    "inline float crra_util(float c, float gamma) {\n"
    "    float om = 1.0f - gamma;\n"
    "    if (fabs(om) < 1e-6f) return log(c);\n"
    "    if (fabs(om) < 1e-3f) {\n"
    "        float x = om * log(c);\n"
    "        float ex = (fabs(x) < 1e-3f)\n"
    "            ? x * (1.0f + x * (0.5f + x * (1.0f / 6.0f + x * (1.0f / 24.0f))))\n"
    "            : (exp(x) - 1.0f);\n"
    "        return ex / om;\n"
    "    }\n"
    "    if (fabs(gamma - 2.0f) < 1e-6f) return 1.0f - 1.0f / c;\n"
    "    return (exp(om * log(c)) - 1.0f) / om;\n"
    "}\n"
    "\n"
    "inline float crra_mu(float c, float gamma) {\n"
    "    if (fabs(gamma - 1.0f) < 1e-6f) return 1.0f / c;\n"
    "    if (fabs(gamma - 2.0f) < 1e-6f) return 1.0f / (c * c);\n"
    "    return exp(-gamma * log(c));\n"
    "}\n"
    "\n"
    "inline float crra_inv_mu(float mu, float gamma, float inv_gamma) {\n"
    "    if (fabs(gamma - 1.0f) < 1e-6f) return 1.0f / mu;\n"
    "    if (fabs(gamma - 2.0f) < 1e-6f) return 1.0f / sqrt(mu);\n"
    "    return exp(-inv_gamma * log(mu));\n"
    "}\n"
    "\n"
    "inline uint crra_mode(float gamma) {\n"
    "    if (fabs(gamma - 2.0f) < 1e-6f) return 1u;\n"
    "    if (fabs(gamma - 1.0f) < 1e-6f) return 0u;\n"
    "    return 2u;\n"
    "}\n"
    "\n"
    "inline float crra_util_m(float c, float gamma, float om, uint gm) {\n"
    "    if (gm == 1u) return 1.0f - 1.0f / c;\n"
    "    if (gm == 0u) return log(c);\n"
    "    if (fabs(om) < 1e-3f) return crra_util(c, gamma);\n"
    "    return (exp(om * log(c)) - 1.0f) / om;\n"
    "}\n"
    "\n"
    "inline float crra_mu_m(float c, float gamma, uint gm) {\n"
    "    if (gm == 1u) return 1.0f / (c * c);\n"
    "    if (gm == 0u) return 1.0f / c;\n"
    "    return exp(-gamma * log(c));\n"
    "}\n"
    "\n"
    "inline float crra_inv_mu_m(float mu, float inv_g, uint gm) {\n"
    "    if (gm == 1u) return 1.0f / sqrt(mu);\n"
    "    if (gm == 0u) return 1.0f / mu;\n"
    "    return exp(-inv_g * log(mu));\n"
    "}\n"
    "\n"
    "kernel void k_zero_u32(device uint *buf [[buffer(0)]],\n"
    "                       constant uint &cnt [[buffer(1)]],\n"
    "                       uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < cnt) buf[gid] = 0u;\n"
    "}\n"
    "\n"
    "// Summary reduction kernel (cfg: [n_elems, stride, item_cnt, flags])\n"
    "// flags bit 0: write summary buffer; bit 1: overwrite total_val from array;\n"
    "// bit 2: use aux_bits -> aux_val.\n"
    "kernel void k_summary_f32(device const float *arr [[buffer(0)]],\n"
    "                          device EconStat *st [[buffer(1)]],\n"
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
    "    threadgroup float s_tot_hi[256], s_tot_lo[256], s_sc[256], s_ss[256], s_pk[256];\n"
    "    threadgroup uint s_bad[256];\n"
    "    s_tot_hi[tid] = sum.hi; s_tot_lo[tid] = sum.lo;\n"
    "    s_sc[tid] = sc; s_ss[tid] = ss; s_pk[tid] = pk; s_bad[tid] = bad;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
    "        if (tid < off) {\n"
    "            df2 a = {s_tot_hi[tid], s_tot_lo[tid]};\n"
    "            df2 b = {s_tot_hi[tid + off], s_tot_lo[tid + off]};\n"
    "            df2 c = df_add(a, b);\n"
    "            s_tot_hi[tid] = c.hi; s_tot_lo[tid] = c.lo;\n"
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
    "        float tot_v = (flags & 2u) != 0u\n"
    "                          ? (s_tot_hi[0] + s_tot_lo[0])\n"
    "                          : as_type<float>(atomic_load_explicit(&st->total_bits, memory_order_relaxed));\n"
    "        float rms_v = (n > 0u && s_sc[0] > 0.0f) ? s_sc[0] * sqrt(s_ss[0] / float(n)) : 0.0f;\n"
    "        atomic_store_explicit(&st->total_bits, as_type<uint>(tot_v), memory_order_relaxed);\n"
    "        st->ssq_sc = s_sc[0];\n"
    "        st->ssq_ss = s_ss[0];\n"
    "        st->peak_val = s_pk[0];\n"
    "        if ((flags & 4u) != 0u) {\n"
    "            st->aux_val = as_type<float>(atomic_load_explicit(&st->aux_bits, memory_order_relaxed));\n"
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
    "// Pillar 1: Stochastic Dynamic Programming VFI + Howard Policy Iteration\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void k_vfi_val(device const float *k_grid [[buffer(0)]],\n"
    "                      device const float *z_grid [[buffer(1)]],\n"
    "                      device const float *pi [[buffer(2)]],\n"
    "                      device const float *ep [[buffer(3)]],\n"
    "                      device const float *v_init [[buffer(4)]],\n"
    "                      device EconStat *st [[buffer(5)]],\n"
    "                      constant EconVfiP &p [[buffer(6)]],\n"
    "                      uint gid [[thread_position_in_grid]],\n"
    "                      uint gsz [[threads_per_grid]]) {\n"
    "    uint flags = 0u;\n"
    "    uint nk = p.nk, nz = p.nz;\n"
    "    uint span = p.b_end - p.b_start;\n"
    "    // Validate k_grid\n"
    "    for (uint i = gid; i < nk; i += gsz) {\n"
    "        float v = k_grid[i];\n"
    "        if (!isfinite(v)) flags |= ST_NONFIN;\n"
    "        else {\n"
    "            if (i == 0u && !(v > 0.0f)) flags |= ST_RANGE;\n"
    "            if (i > 0u) {\n"
    "                float vp = k_grid[i - 1u];\n"
    "                if (isfinite(vp) && !(v > vp)) flags |= ST_RANGE;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    bool shared_mk = (p.mask & 1u) != 0u;\n"
    "    uint z_cnt = shared_mk ? nz : span * nz;\n"
    "    uint z_base = shared_mk ? 0u : p.b_start * nz;\n"
    "    for (uint i = gid; i < z_cnt; i += gsz) {\n"
    "        float v = z_grid[z_base + i];\n"
    "        if (!isfinite(v)) flags |= ST_NONFIN;\n"
    "        else if (!(v > 0.0f)) flags |= ST_RANGE;\n"
    "    }\n"
    "    uint pi_rows = shared_mk ? nz : span * nz;\n"
    "    uint pi_row_base = shared_mk ? 0u : p.b_start * nz;\n"
    "    for (uint r = gid; r < pi_rows; r += gsz) {\n"
    "        float s = 0.0f;\n"
    "        uint rbad = 0u;\n"
    "        for (uint c = 0u; c < nz; c++) {\n"
    "            float v = pi[(pi_row_base + r) * nz + c];\n"
    "            if (!isfinite(v)) { flags |= ST_NONFIN; rbad = 1u; }\n"
    "            else { if (v < 0.0f) flags |= ST_RANGE; s += v; }\n"
    "        }\n"
    "        if (rbad == 0u && fabs(s - 1.0f) > 1e-3f) flags |= ST_RANGE;\n"
    "    }\n"
    "    for (uint idx = gid; idx < span; idx += gsz) {\n"
    "        uint b = p.b_start + idx;\n"
    "        float beta = ep[b * 4u], gamma = ep[b * 4u + 1u];\n"
    "        float alpha = ep[b * 4u + 2u], delta = ep[b * 4u + 3u];\n"
    "        if (!isfinite(beta) || !isfinite(gamma) || !isfinite(alpha) || !isfinite(delta)) {\n"
    "            flags |= ST_NONFIN;\n"
    "        } else if (!(beta > 0.0f && beta < 1.0f) || !(gamma > 0.0f) ||\n"
    "                   !(alpha > 0.0f && alpha < 1.0f) || !(delta >= 0.0f && delta <= 1.0f)) {\n"
    "            flags |= ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    if ((p.mask & 4u) != 0u) {\n"
    "        uint nzk = nz * nk;\n"
    "        uint tot = span * nzk;\n"
    "        uint base = p.b_start * nzk;\n"
    "        for (uint i = gid; i < tot; i += gsz) {\n"
    "            if (!isfinite(v_init[base + i])) flags |= ST_NONFIN;\n"
    "        }\n"
    "    }\n"
    "    if (flags != 0u) st_set(st, flags);\n"
    "}\n"
    "\n"
    "// Fast persistent SRAM VFI + Howard kernel (nk <= 512, nz <= 8, TG = 256).\n"
    "// Dynamic SRAM = (nz + 3) * nk * 4 B (10 KiB at 256x7, 20 KiB at 512x7).\n"
    "kernel void k_vfi_sram(device const float *k_grid [[buffer(0)]],\n"
    "                       device const float *z_grid [[buffer(1)]],\n"
    "                       device const float *pi [[buffer(2)]],\n"
    "                       device const float *ep [[buffer(3)]],\n"
    "                       device const float *v_init [[buffer(4)]],\n"
    "                       device float *v_out [[buffer(5)]],\n"
    "                       device float *pol_k_out [[buffer(6)]],\n"
    "                       device uint *pol_idx_out [[buffer(7)]],\n"
    "                       device float *pol_c_out [[buffer(8)]],\n"
    "                       device float *resid_out [[buffer(9)]],\n"
    "                       device EconStat *st [[buffer(10)]],\n"
    "                       constant EconVfiP &p [[buffer(11)]],\n"
    "                       threadgroup float *sm [[threadgroup(0)]],\n"
    "                       uint tg_id [[threadgroup_position_in_grid]],\n"
    "                       uint tid [[thread_position_in_threadgroup]],\n"
    "                       uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                       uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) {\n"
    "        tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    uint b = p.b_start + tg_id;\n"
    "    if (b >= p.b_end) return;\n"
    "\n"
    "    uint nk = p.nk, nz = p.nz, nzk = nz * nk;\n"
    "    bool shared_mk = (p.mask & 1u) != 0u;\n"
    "    bool fixed_it  = (p.mask & 2u) != 0u;\n"
    "    bool has_init  = (p.mask & 4u) != 0u;\n"
    "    float beta  = ep[b * 4u];\n"
    "    float gamma = ep[b * 4u + 1u];\n"
    "    float alpha = ep[b * 4u + 2u];\n"
    "    float delta = ep[b * 4u + 3u];\n"
    "    float omd = 1.0f - delta, omg = 1.0f - gamma;\n"
    "    uint gm = crra_mode(gamma);\n"
    "\n"
    "    threadgroup float *s_k    = sm;\n"
    "    threadgroup float *s_kpow = s_k + nk;\n"
    "    threadgroup float *s_ev   = s_kpow + nk;\n"
    "    threadgroup float *s_v    = s_ev + nk;\n"
    "    threadgroup ushort s_coarse[34];\n"
    "    threadgroup float s_pi[64];\n"
    "    threadgroup float s_z[8];\n"
    "    threadgroup float s_red[8];\n"
    "    threadgroup atomic_uint tg_bad;\n"
    "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
    "\n"
    "    uint local_bad = 0u;\n"
    "    for (uint i = tid; i < nk; i += 256u) {\n"
    "        float ki = k_grid[i];\n"
    "        s_k[i] = ki;\n"
    "        float kp = pow(ki, alpha);\n"
    "        if (!isfinite(kp)) local_bad = 1u;\n"
    "        s_kpow[i] = kp;\n"
    "    }\n"
    "    if (tid < nz) s_z[tid] = z_grid[(shared_mk ? 0u : b * nz) + tid];\n"
    "    if (tid < nz * nz) s_pi[tid] = pi[(shared_mk ? 0u : b * nz * nz) + tid];\n"
    "    if (has_init) {\n"
    "        for (uint idx = tid; idx < nzk; idx += 256u) s_v[idx] = v_init[b * nzk + idx];\n"
    "    } else {\n"
    "        for (uint idx = tid; idx < nzk; idx += 256u) s_v[idx] = 0.0f;\n"
    "    }\n"
    "    if (local_bad != 0u) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "        if (tid == 0u) st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "\n"
    "    float k_r[2], kp_r[2];\n"
    "    for (uint slot = 0u; slot < 2u; slot++) {\n"
    "        uint i = tid + slot * 256u;\n"
    "        k_r[slot]  = (i < nk) ? s_k[i]    : 0.0f;\n"
    "        kp_r[slot] = (i < nk) ? s_kpow[i] : 0.0f;\n"
    "    }\n"
    "\n"
    "    float u_reg[8][2];\n"
    "    float vn_reg[8][2];\n"
    "    ushort pol_reg[8][2];\n"
    "    uint n_coarse = (nk + 15u) >> 4;\n"
    "    float last_res = 0.0f;\n"
    "    uint it_used = 0u;\n"
    "\n"
    "    for (uint it = 0u; it < p.max_iters; it++) {\n"
    "        it_used = it + 1u;\n"
    "        float max_diff = 0.0f;\n"
    "        uint step_bad = 0u;\n"
    "        for (uint iz = 0u; iz < nz; iz++) {\n"
    "            float zv = s_z[iz];\n"
    "            // 1. Compute beta * EV[j]\n"
    "            for (uint j = tid; j < nk; j += 256u) {\n"
    "                float acc = 0.0f;\n"
    "                for (uint zp = 0u; zp < nz; zp++) {\n"
    "                    acc += s_pi[iz * nz + zp] * s_v[zp * nk + j];\n"
    "                }\n"
    "                s_ev[j] = beta * acc;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "            // 2. Coarse Topkis bracket at stride 16 (8 threads per coarse point!)\n"
    "            uint c_idx = tid >> 3;\n"
    "            uint sub = tid & 7u;\n"
    "            if (c_idx <= n_coarse) {\n"
    "                uint ic = (c_idx < n_coarse) ? (c_idx << 4) : (nk - 1u);\n"
    "                if (ic >= nk) ic = nk - 1u;\n"
    "                float wm = zv * s_kpow[ic] + omd * s_k[ic];\n"
    "                float c_min = 1e-12f * (wm > 1.0f ? wm : 1.0f);\n"
    "                float bv = -INFINITY;\n"
    "                uint bj = 0u;\n"
    "                bool fnd = false;\n"
    "                for (uint j = sub; j < nk; j += 8u) {\n"
    "                    float c = wm - s_k[j];\n"
    "                    if (c <= c_min) break;\n"
    "                    float cand = crra_util_m(c, gamma, omg, gm) + s_ev[j];\n"
    "                    if (!fnd || cand > bv || (cand == bv && j < bj)) {\n"
    "                        bv = cand; bj = j; fnd = true;\n"
    "                    }\n"
    "                }\n"
    "                for (uint dlt = 1u; dlt <= 4u; dlt <<= 1u) {\n"
    "                    float bvo = simd_shuffle_xor(bv, dlt);\n"
    "                    uint bjo = simd_shuffle_xor(bj, dlt);\n"
    "                    bool fo = simd_shuffle_xor(uint(fnd), dlt) != 0u;\n"
    "                    if (fo && (!fnd || bvo > bv || (bvo == bv && bjo < bj))) {\n"
    "                        bv = bvo; bj = bjo; fnd = true;\n"
    "                    }\n"
    "                }\n"
    "                if (sub == 0u) s_coarse[c_idx] = ushort(fnd ? bj : 0u);\n"
    "            }\n"
    "            if (n_coarse == 32u && sg_id == 0u) {\n"
    "                uint ic = nk - 1u;\n"
    "                float wm = zv * s_kpow[ic] + omd * s_k[ic];\n"
    "                float c_min = 1e-12f * (wm > 1.0f ? wm : 1.0f);\n"
    "                float bv = -INFINITY; uint bj = 0u; bool fnd = false;\n"
    "                for (uint j = sid; j < nk; j += 32u) {\n"
    "                    float c = wm - s_k[j];\n"
    "                    if (c <= c_min) break;\n"
    "                    float cand = crra_util_m(c, gamma, omg, gm) + s_ev[j];\n"
    "                    if (!fnd || cand > bv || (cand == bv && j < bj)) { bv = cand; bj = j; fnd = true; }\n"
    "                }\n"
    "                for (uint dlt = 1u; dlt <= 16u; dlt <<= 1u) {\n"
    "                    float bvo = simd_shuffle_xor(bv, dlt);\n"
    "                    uint bjo = simd_shuffle_xor(bj, dlt);\n"
    "                    bool fo = simd_shuffle_xor(uint(fnd), dlt) != 0u;\n"
    "                    if (fo && (!fnd || bvo > bv || (bvo == bv && bjo < bj))) { bv = bvo; bj = bjo; fnd = true; }\n"
    "                }\n"
    "                if (sid == 0u) s_coarse[32] = ushort(fnd ? bj : 0u);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "            // 3. Exact fine Topkis search inside [s_coarse[blk], s_coarse[blk+1]]\n"
    "            for (uint slot = 0u; slot < 2u; slot++) {\n"
    "                uint i = tid + slot * 256u;\n"
    "                if (i >= nk) break;\n"
    "                float wm = zv * kp_r[slot] + omd * k_r[slot];\n"
    "                if (!isfinite(wm)) { step_bad = 1u; break; }\n"
    "                float c_min = 1e-12f * (wm > 1.0f ? wm : 1.0f);\n"
    "                uint blk = i >> 4;\n"
    "                uint j_lo = uint(s_coarse[blk]);\n"
    "                uint j_hi = uint(s_coarse[blk + 1u]);\n"
    "                if (j_hi < j_lo) j_hi = j_lo;\n"
    "                if (j_hi >= nk) j_hi = nk - 1u;\n"
    "                float bv = -INFINITY, bu = 0.0f;\n"
    "                uint bj = j_lo; bool fnd = false;\n"
    "                for (uint j = j_lo; j <= j_hi; j++) {\n"
    "                    float c = wm - s_k[j];\n"
    "                    if (c <= c_min) break;\n"
    "                    float u = crra_util_m(c, gamma, omg, gm);\n"
    "                    float cand = u + s_ev[j];\n"
    "                    if (!fnd || cand > bv) { bv = cand; bu = u; bj = j; fnd = true; }\n"
    "                }\n"
    "                if (!fnd) {\n"
    "                    bu = crra_util_m(c_min, gamma, omg, gm);\n"
    "                    bj = j_lo; bv = bu + s_ev[bj];\n"
    "                }\n"
    "                if (!isfinite(bv)) { step_bad = 1u; break; }\n"
    "                float d = fabs(bv - s_v[iz * nk + i]);\n"
    "                if (!isfinite(d)) { step_bad = 1u; break; }\n"
    "                if (d > max_diff) max_diff = d;\n"
    "                vn_reg[iz][slot] = bv;\n"
    "                u_reg[iz][slot] = bu;\n"
    "                pol_reg[iz][slot] = ushort(bj);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (step_bad != 0u) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "        float sg_mx = simd_max(max_diff);\n"
    "        if (sid == 0u) s_red[sg_id] = sg_mx;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "            if (tid == 0u) st_set(st, ST_RANGE);\n"
    "            return;\n"
    "        }\n"
    "        float diff_all = fmax(fmax(fmax(s_red[0], s_red[1]), fmax(s_red[2], s_red[3])),\n"
    "                              fmax(fmax(s_red[4], s_red[5]), fmax(s_red[6], s_red[7])));\n"
    "        for (uint iz = 0u; iz < nz; iz++) {\n"
    "            for (uint slot = 0u; slot < 2u; slot++) {\n"
    "                uint i = tid + slot * 256u;\n"
    "                if (i < nk) s_v[iz * nk + i] = vn_reg[iz][slot];\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        last_res = diff_all;\n"
    "        if (!fixed_it && diff_all <= p.tol) break;\n"
    "\n"
    "        if (p.howard_steps > 0u && it + 1u < p.max_iters) {\n"
    "            for (uint hs = 0u; hs < p.howard_steps; hs++) {\n"
    "                for (uint iz = 0u; iz < nz; iz++) {\n"
    "                    for (uint j = tid; j < nk; j += 256u) {\n"
    "                        float acc = 0.0f;\n"
    "                        for (uint zp = 0u; zp < nz; zp++) {\n"
    "                            acc += s_pi[iz * nz + zp] * s_v[zp * nk + j];\n"
    "                        }\n"
    "                        s_ev[j] = beta * acc;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    for (uint slot = 0u; slot < 2u; slot++) {\n"
    "                        uint i = tid + slot * 256u;\n"
    "                        if (i < nk) {\n"
    "                            float hv = u_reg[iz][slot] + s_ev[uint(pol_reg[iz][slot])];\n"
    "                            if (!isfinite(hv)) step_bad = 1u;\n"
    "                            vn_reg[iz][slot] = hv;\n"
    "                        }\n"
    "                    }\n"
    "                    if (step_bad != 0u) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "                        if (tid == 0u) st_set(st, ST_RANGE);\n"
    "                        return;\n"
    "                    }\n"
    "                }\n"
    "                for (uint iz = 0u; iz < nz; iz++) {\n"
    "                    for (uint slot = 0u; slot < 2u; slot++) {\n"
    "                        uint i = tid + slot * 256u;\n"
    "                        if (i < nk) s_v[iz * nk + i] = vn_reg[iz][slot];\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    for (uint iz = 0u; iz < nz; iz++) {\n"
    "        float zv = s_z[iz];\n"
    "        for (uint slot = 0u; slot < 2u; slot++) {\n"
    "            uint i = tid + slot * 256u;\n"
    "            if (i >= nk) break;\n"
    "            uint idx = iz * nk + i;\n"
    "            uint j = uint(pol_reg[iz][slot]);\n"
    "            float kp = s_k[j];\n"
    "            v_out[b * nzk + idx] = s_v[idx];\n"
    "            pol_k_out[b * nzk + idx] = kp;\n"
    "            if ((p.mask & 8u) != 0u) pol_idx_out[b * nzk + idx] = j;\n"
    "            if ((p.mask & 16u) != 0u) {\n"
    "                float wm = zv * kp_r[slot] + omd * k_r[slot];\n"
    "                float c_min = 1e-12f * (wm > 1.0f ? wm : 1.0f);\n"
    "                float c = wm - kp;\n"
    "                pol_c_out[b * nzk + idx] = c > c_min ? c : c_min;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        if ((p.mask & 32u) != 0u) resid_out[b] = last_res;\n"
    "        st_max_it(st, it_used);\n"
    "        st_max_aux_f(st, last_res);\n"
    "    }\n"
    "}\n"
    "\n"
    "// General device-scratch VFI kernel (any nk <= 4096, nz <= 32, TG = 128)\n"
    "kernel void k_vfi_gen(device const float *k_grid [[buffer(0)]],\n"
    "                      device const float *z_grid [[buffer(1)]],\n"
    "                      device const float *pi [[buffer(2)]],\n"
    "                      device const float *ep [[buffer(3)]],\n"
    "                      device const float *v_init [[buffer(4)]],\n"
    "                      device float *v_out [[buffer(5)]],\n"
    "                      device float *pol_k_out [[buffer(6)]],\n"
    "                      device uint *pol_idx_out [[buffer(7)]],\n"
    "                      device float *pol_c_out [[buffer(8)]],\n"
    "                      device float *resid_out [[buffer(9)]],\n"
    "                      device float *scratch [[buffer(10)]],\n"
    "                      device EconStat *st [[buffer(11)]],\n"
    "                      constant EconVfiP &p [[buffer(12)]],\n"
    "                      uint tg_id [[threadgroup_position_in_grid]],\n"
    "                      uint tid [[thread_position_in_threadgroup]],\n"
    "                      uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                      uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint b = p.b_start + tg_id;\n"
    "    if (b >= p.b_end) return;\n"
    "\n"
    "    uint nk = p.nk, nz = p.nz, nzk = nz * nk;\n"
    "    bool shared_mk = (p.mask & 1u) != 0u;\n"
    "    bool fixed_it  = (p.mask & 2u) != 0u;\n"
    "    bool has_init  = (p.mask & 4u) != 0u;\n"
    "    float beta = ep[b * 4u], gamma = ep[b * 4u + 1u];\n"
    "    float alpha = ep[b * 4u + 2u], delta = ep[b * 4u + 3u];\n"
    "    float omd = 1.0f - delta;\n"
    "    uint z_base = shared_mk ? 0u : b * nz;\n"
    "    uint pi_base = shared_mk ? 0u : b * nz * nz;\n"
    "    // Per-economy scratch layout: [v_cur(nzk), v_nxt(nzk), u_pol(nzk), pol_u(nzk), ev(nk), kpow(nk)]\n"
    "    size_t econ_floats = (size_t)4u * nzk + (size_t)2u * nk;\n"
    "    device float *v_cur = scratch + (size_t)tg_id * econ_floats;\n"
    "    device float *v_nxt = v_cur + nzk;\n"
    "    device float *u_pol = v_nxt + nzk;\n"
    "    device uint  *pol_u = (device uint *)(u_pol + nzk);\n"
    "    device float *ev    = (device float *)(pol_u + nzk);\n"
    "    device float *kpow  = ev + nk;\n"
    "\n"
    "    threadgroup float s_red[4];\n"
    "    threadgroup atomic_uint tg_bad;\n"
    "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
    "    for (uint i = tid; i < nk; i += 128u) {\n"
    "        float kp = pow(k_grid[i], alpha);\n"
    "        if (!isfinite(kp)) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "        kpow[i] = kp;\n"
    "    }\n"
    "    for (uint idx = tid; idx < nzk; idx += 128u) {\n"
    "        v_cur[idx] = has_init ? v_init[b * nzk + idx] : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "        if (tid == 0u) st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "\n"
    "    float last_res = 0.0f;\n"
    "    uint it_used = 0u;\n"
    "    for (uint it = 0u; it < p.max_iters; it++) {\n"
    "        it_used = it + 1u;\n"
    "        float max_diff = 0.0f;\n"
    "        for (uint iz = 0u; iz < nz; iz++) {\n"
    "            float zv = z_grid[z_base + iz];\n"
    "            for (uint j = tid; j < nk; j += 128u) {\n"
    "                float acc = 0.0f;\n"
    "                for (uint zp = 0u; zp < nz; zp++) {\n"
    "                    acc += pi[pi_base + iz * nz + zp] * v_cur[zp * nk + j];\n"
    "                }\n"
    "                ev[j] = beta * acc;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            for (uint i = tid; i < nk; i += 128u) {\n"
    "                float wm = zv * kpow[i] + omd * k_grid[i];\n"
    "                if (!isfinite(wm)) { atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed); break; }\n"
    "                float c_min = 1e-12f * (wm > 1.0f ? wm : 1.0f);\n"
    "                float bv = -INFINITY, bu = 0.0f; uint bj = 0u; bool fnd = false;\n"
    "                for (uint j = 0u; j < nk; j++) {\n"
    "                    float c = wm - k_grid[j];\n"
    "                    if (c <= c_min) break;\n"
    "                    float u = crra_util(c, gamma);\n"
    "                    float cand = u + ev[j];\n"
    "                    if (!fnd || cand > bv) { bv = cand; bu = u; bj = j; fnd = true; }\n"
    "                }\n"
    "                if (!fnd) { bu = crra_util(c_min, gamma); bj = 0u; bv = bu + ev[0]; }\n"
    "                if (!isfinite(bv)) { atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed); break; }\n"
    "                float d = fabs(bv - v_cur[iz * nk + i]);\n"
    "                if (!isfinite(d)) { atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed); break; }\n"
    "                if (d > max_diff) max_diff = d;\n"
    "                v_nxt[iz * nk + i] = bv;\n"
    "                u_pol[iz * nk + i] = bu;\n"
    "                pol_u[iz * nk + i] = bj;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        float sg_mx = simd_max(max_diff);\n"
    "        if (sid == 0u) s_red[sg_id] = sg_mx;\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "            if (tid == 0u) st_set(st, ST_RANGE);\n"
    "            return;\n"
    "        }\n"
    "        float diff_all = fmax(fmax(s_red[0], s_red[1]), fmax(s_red[2], s_red[3]));\n"
    "        for (uint idx = tid; idx < nzk; idx += 128u) v_cur[idx] = v_nxt[idx];\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        last_res = diff_all;\n"
    "        if (!fixed_it && diff_all <= p.tol) break;\n"
    "        if (p.howard_steps > 0u && it + 1u < p.max_iters) {\n"
    "            for (uint hs = 0u; hs < p.howard_steps; hs++) {\n"
    "                for (uint iz = 0u; iz < nz; iz++) {\n"
    "                    for (uint j = tid; j < nk; j += 128u) {\n"
    "                        float acc = 0.0f;\n"
    "                        for (uint zp = 0u; zp < nz; zp++) acc += pi[pi_base + iz * nz + zp] * v_cur[zp * nk + j];\n"
    "                        ev[j] = beta * acc;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                    for (uint i = tid; i < nk; i += 128u) {\n"
    "                        uint idx = iz * nk + i;\n"
    "                        float hv = u_pol[idx] + ev[pol_u[idx]];\n"
    "                        if (!isfinite(hv)) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "                        v_nxt[idx] = hv;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "                        if (tid == 0u) st_set(st, ST_RANGE);\n"
    "                        return;\n"
    "                    }\n"
    "                }\n"
    "                for (uint idx = tid; idx < nzk; idx += 128u) v_cur[idx] = v_nxt[idx];\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (uint idx = tid; idx < nzk; idx += 128u) {\n"
    "        uint iz = idx / nk, i = idx - iz * nk;\n"
    "        uint j = pol_u[idx];\n"
    "        float kp = k_grid[j];\n"
    "        v_out[b * nzk + idx] = v_cur[idx];\n"
    "        pol_k_out[b * nzk + idx] = kp;\n"
    "        if ((p.mask & 8u) != 0u) pol_idx_out[b * nzk + idx] = j;\n"
    "        if ((p.mask & 16u) != 0u) {\n"
    "            float wm = z_grid[z_base + iz] * kpow[i] + omd * k_grid[i];\n"
    "            float c_min = 1e-12f * (wm > 1.0f ? wm : 1.0f);\n"
    "            float c = wm - kp;\n"
    "            pol_c_out[b * nzk + idx] = c > c_min ? c : c_min;\n"
    "        }\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        if ((p.mask & 32u) != 0u) resid_out[b] = last_res;\n"
    "        st_max_it(st, it_used);\n"
    "        st_max_aux_f(st, last_res);\n"
    "    }\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Pillar 2: Carroll Endogenous Grid Method (EGM) Income-Fluctuation Solver\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void k_egm_val(device const float *a_grid [[buffer(0)]],\n"
    "                      device const float *z_grid [[buffer(1)]],\n"
    "                      device const float *pi [[buffer(2)]],\n"
    "                      device const float *ep [[buffer(3)]],\n"
    "                      device const float *c_init [[buffer(4)]],\n"
    "                      device EconStat *st [[buffer(5)]],\n"
    "                      constant EconEgmP &p [[buffer(6)]],\n"
    "                      uint gid [[thread_position_in_grid]],\n"
    "                      uint gsz [[threads_per_grid]]) {\n"
    "    uint flags = 0u;\n"
    "    uint na = p.na, nz = p.nz;\n"
    "    uint span = p.b_end - p.b_start;\n"
    "    for (uint i = gid; i < na; i += gsz) {\n"
    "        float v = a_grid[i];\n"
    "        if (!isfinite(v)) flags |= ST_NONFIN;\n"
    "        else if (i > 0u) {\n"
    "            float vp = a_grid[i - 1u];\n"
    "            if (isfinite(vp) && !(v > vp)) flags |= ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    bool shared_mk = (p.mask & 1u) != 0u;\n"
    "    uint z_cnt = shared_mk ? nz : span * nz;\n"
    "    uint z_base = shared_mk ? 0u : p.b_start * nz;\n"
    "    for (uint i = gid; i < z_cnt; i += gsz) {\n"
    "        float v = z_grid[z_base + i];\n"
    "        if (!isfinite(v)) flags |= ST_NONFIN;\n"
    "        else if (!(v > 0.0f)) flags |= ST_RANGE;\n"
    "    }\n"
    "    uint pi_rows = shared_mk ? nz : span * nz;\n"
    "    uint pi_row_base = shared_mk ? 0u : p.b_start * nz;\n"
    "    for (uint r = gid; r < pi_rows; r += gsz) {\n"
    "        float s = 0.0f; uint rbad = 0u;\n"
    "        for (uint c = 0u; c < nz; c++) {\n"
    "            float v = pi[(pi_row_base + r) * nz + c];\n"
    "            if (!isfinite(v)) { flags |= ST_NONFIN; rbad = 1u; }\n"
    "            else { if (v < 0.0f) flags |= ST_RANGE; s += v; }\n"
    "        }\n"
    "        if (rbad == 0u && fabs(s - 1.0f) > 1e-3f) flags |= ST_RANGE;\n"
    "    }\n"
    "    float a0 = a_grid[0], a1 = a_grid[na - 1u];\n"
    "    for (uint idx = gid; idx < span; idx += gsz) {\n"
    "        uint b = p.b_start + idx;\n"
    "        float beta = ep[b * 4u], gamma = ep[b * 4u + 1u];\n"
    "        float r = ep[b * 4u + 2u], w = ep[b * 4u + 3u];\n"
    "        if (!isfinite(beta) || !isfinite(gamma) || !isfinite(r) || !isfinite(w)) {\n"
    "            flags |= ST_NONFIN;\n"
    "        } else if (!(beta > 0.0f && beta < 1.0f) || !(gamma > 0.0f) ||\n"
    "                   !(1.0f + r > 0.0f) || !(w > 0.0f)) {\n"
    "            flags |= ST_RANGE;\n"
    "        } else {\n"
    "            float R = 1.0f + r, bR = beta * R, inv_g = 1.0f / gamma;\n"
    "            if (!isfinite(R) || !isfinite(bR) || !(bR > 0.0f) || !isfinite(inv_g) || !(inv_g > 0.0f)) {\n"
    "                flags |= ST_RANGE;\n"
    "            } else if (isfinite(a0) && isfinite(a1)) {\n"
    "                uint zb = shared_mk ? 0u : b * nz;\n"
    "                for (uint iz = 0u; iz < nz; iz++) {\n"
    "                    float zv = z_grid[zb + iz];\n"
    "                    if (isfinite(zv) && zv > 0.0f) {\n"
    "                        float y = w * zv;\n"
    "                        float m0 = r * a0 + y;\n"
    "                        float m1 = R * a1 + y - a0;\n"
    "                        if (!isfinite(y) || !isfinite(m0) || !(m0 > 0.0f) || !isfinite(m1)) flags |= ST_RANGE;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if ((p.mask & 4u) != 0u) {\n"
    "        uint nza = nz * na;\n"
    "        uint tot = span * nza;\n"
    "        uint base = p.b_start * nza;\n"
    "        for (uint i = gid; i < tot; i += gsz) {\n"
    "            float v = c_init[base + i];\n"
    "            if (!isfinite(v)) flags |= ST_NONFIN;\n"
    "            else if (!(v > 0.0f)) flags |= ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    if (flags != 0u) st_set(st, flags);\n"
    "}\n"
    "\n"
    "// Persistent SRAM Carroll EGM kernel (na <= 512, nz <= 8, TG = 256).\n"
    "// Dynamic SRAM = (nz + 3) * na * 4 B (10 KiB at 256x7, 20 KiB at 512x7).\n"
    "kernel void k_egm_sram(device const float *a_grid [[buffer(0)]],\n"
    "                       device const float *z_grid [[buffer(1)]],\n"
    "                       device const float *pi [[buffer(2)]],\n"
    "                       device const float *ep [[buffer(3)]],\n"
    "                       device const float *c_init [[buffer(4)]],\n"
    "                       device float *c_out [[buffer(5)]],\n"
    "                       device float *ap_out [[buffer(6)]],\n"
    "                       device float *eul_out [[buffer(7)]],\n"
    "                       device EconStat *st [[buffer(8)]],\n"
    "                       constant EconEgmP &p [[buffer(9)]],\n"
    "                       threadgroup float *sm [[threadgroup(0)]],\n"
    "                       uint tg_id [[threadgroup_position_in_grid]],\n"
    "                       uint tid [[thread_position_in_threadgroup]],\n"
    "                       uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                       uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    uint b = p.b_start + tg_id;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint na = p.na, nz = p.nz, nza = nz * na;\n"
    "    bool shared_mk = (p.mask & 1u) != 0u;\n"
    "    bool fixed_it  = (p.mask & 2u) != 0u;\n"
    "    bool has_init  = (p.mask & 4u) != 0u;\n"
    "    bool write_eul = (p.mask & 8u) != 0u;\n"
    "    bool need_eul  = (p.mask & 24u) != 0u;\n"
    "    float beta = ep[b * 4u], gamma = ep[b * 4u + 1u];\n"
    "    float r = ep[b * 4u + 2u], w = ep[b * 4u + 3u];\n"
    "    float R = 1.0f + r, bR = beta * R, inv_g = 1.0f / gamma;\n"
    "    uint gm = crra_mode(gamma);\n"
    "\n"
    "    threadgroup float *s_a    = sm;\n"
    "    threadgroup float *s_aend = s_a + na;\n"
    "    threadgroup float *s_cend = s_aend + na;\n"
    "    threadgroup float *s_mu   = s_cend + na;\n"
    "    threadgroup float s_pi[64];\n"
    "    threadgroup float s_z[8];\n"
    "    threadgroup float s_red[8];\n"
    "    threadgroup atomic_uint tg_bad;\n"
    "    threadgroup atomic_uint tg_kink;\n"
    "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
    "\n"
    "    for (uint i = tid; i < na; i += 256u) s_a[i] = a_grid[i];\n"
    "    if (tid < nz) s_z[tid] = z_grid[(shared_mk ? 0u : b * nz) + tid];\n"
    "    if (tid < nz * nz) s_pi[tid] = pi[(shared_mk ? 0u : b * nz * nz) + tid];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    float a_min = s_a[0], a_max = s_a[na - 1u];\n"
    "    float a_r[2];\n"
    "    for (uint slot = 0u; slot < 2u; slot++) {\n"
    "        uint i = tid + slot * 256u;\n"
    "        a_r[slot] = (i < na) ? s_a[i] : a_min;\n"
    "    }\n"
    "    float c_reg[8][2];\n"
    "    for (uint iz = 0u; iz < nz; iz++) {\n"
    "        float y = w * s_z[iz];\n"
    "        for (uint slot = 0u; slot < 2u; slot++) {\n"
    "            uint i = tid + slot * 256u;\n"
    "            if (i < na) {\n"
    "                if (has_init) {\n"
    "                    c_reg[iz][slot] = c_init[b * nza + iz * na + i];\n"
    "                } else {\n"
    "                    float avail = R * a_r[slot] + y - a_min;\n"
    "                    float c0 = 0.05f * R * (a_r[slot] - a_min) + 0.5f * (r * a_min + y);\n"
    "                    if (c0 > avail) c0 = avail;\n"
    "                    if (c0 < 1e-6f) c0 = 1e-6f;\n"
    "                    c_reg[iz][slot] = c0;\n"
    "                }\n"
    "            } else c_reg[iz][slot] = 1.0f;\n"
    "        }\n"
    "    }\n"
    "\n"
    "    uint it_used = 0u;\n"
    "    for (uint it = 0u; it < p.max_iters; it++) {\n"
    "        it_used = it + 1u;\n"
    "        uint step_bad = 0u;\n"
    "        for (uint iz = 0u; iz < nz; iz++) {\n"
    "            for (uint slot = 0u; slot < 2u; slot++) {\n"
    "                uint i = tid + slot * 256u;\n"
    "                if (i < na) {\n"
    "                    float mu = crra_mu_m(c_reg[iz][slot], gamma, gm);\n"
    "                    if (!isfinite(mu) || !(mu > 0.0f)) step_bad = 1u;\n"
    "                    s_mu[iz * na + i] = mu;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (step_bad != 0u) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "            if (tid == 0u) st_set(st, ST_RANGE);\n"
    "            return;\n"
    "        }\n"
    "\n"
    "        float max_rel = 0.0f;\n"
    "        for (uint iz = 0u; iz < nz; iz++) {\n"
    "            float y = w * s_z[iz];\n"
    "            if (tid == 0u) atomic_store_explicit(&tg_kink, 0u, memory_order_relaxed);\n"
    "            for (uint j = tid; j < na; j += 256u) {\n"
    "                float acc = 0.0f;\n"
    "                for (uint zp = 0u; zp < nz; zp++) {\n"
    "                    acc += s_pi[iz * nz + zp] * s_mu[zp * na + j];\n"
    "                }\n"
    "                float ce = crra_inv_mu_m(bR * acc, inv_g, gm);\n"
    "                float ae = (ce + s_a[j] - y) / R;\n"
    "                if (!isfinite(ce) || !(ce > 0.0f) || !isfinite(ae)) step_bad = 1u;\n"
    "                s_cend[j] = ce;\n"
    "                s_aend[j] = ae;\n"
    "            }\n"
    "            if (step_bad != 0u) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "                if (tid == 0u) st_set(st, ST_RANGE);\n"
    "                return;\n"
    "            }\n"
    "            for (uint j = tid + 1u; j < na; j += 256u) {\n"
    "                if (s_aend[j] <= s_aend[j - 1u]) {\n"
    "                    atomic_store_explicit(&tg_kink, 1u, memory_order_relaxed);\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (atomic_load_explicit(&tg_kink, memory_order_relaxed) != 0u) {\n"
    "                if (tid == 0u) {\n"
    "                    for (uint j = 1u; j < na; j++) {\n"
    "                        if (s_aend[j] <= s_aend[j - 1u]) {\n"
    "                            s_aend[j] = s_aend[j - 1u] + 1e-7f * (fabs(s_aend[j - 1u]) + 1.0f);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            float a0e = s_aend[0], a1e = s_aend[na - 1u];\n"
    "            for (uint slot = 0u; slot < 2u; slot++) {\n"
    "                uint i = tid + slot * 256u;\n"
    "                if (i >= na) break;\n"
    "                float ai = a_r[slot];\n"
    "                float ci;\n"
    "                if (ai <= a0e) {\n"
    "                    ci = R * ai + y - a_min;\n"
    "                } else if (ai >= a1e) {\n"
    "                    ci = R * ai + y - a_max;\n"
    "                } else {\n"
    "                    uint lo = 0u, hi = na - 2u;\n"
    "                    while (lo < hi) {\n"
    "                        uint md = (lo + hi + 1u) >> 1;\n"
    "                        if (s_aend[md] <= ai) lo = md;\n"
    "                        else hi = md - 1u;\n"
    "                    }\n"
    "                    float den = s_aend[lo + 1u] - s_aend[lo];\n"
    "                    float t = den > 0.0f ? (ai - s_aend[lo]) / den : 0.0f;\n"
    "                    if (t < 0.0f) t = 0.0f;\n"
    "                    if (t > 1.0f) t = 1.0f;\n"
    "                    ci = fma(t, s_cend[lo + 1u] - s_cend[lo], s_cend[lo]);\n"
    "                }\n"
    "                float c_hi = R * ai + y - a_min;\n"
    "                float c_lo = R * ai + y - a_max;\n"
    "                if (c_lo < 1e-12f) c_lo = 1e-12f;\n"
    "                if (ci > c_hi) ci = c_hi;\n"
    "                if (ci < c_lo) ci = c_lo;\n"
    "                if (!isfinite(ci) || !(ci > 0.0f)) step_bad = 1u;\n"
    "                float co = c_reg[iz][slot];\n"
    "                float rel = fabs(ci - co) / (1.0f + fabs(co));\n"
    "                if (rel > max_rel) max_rel = rel;\n"
    "                c_reg[iz][slot] = ci;\n"
    "            }\n"
    "            if (step_bad != 0u) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "                if (tid == 0u) st_set(st, ST_RANGE);\n"
    "                return;\n"
    "            }\n"
    "        }\n"
    "        float sg_mx = simd_max(max_rel);\n"
    "        if (sid == 0u) s_red[sg_id] = sg_mx;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float rel_all = fmax(fmax(fmax(s_red[0], s_red[1]), fmax(s_red[2], s_red[3])),\n"
    "                             fmax(fmax(s_red[4], s_red[5]), fmax(s_red[6], s_red[7])));\n"
    "        if (!fixed_it && rel_all <= p.tol) break;\n"
    "    }\n"
    "\n"
    "    uint out_bad = 0u;\n"
    "    for (uint iz = 0u; iz < nz; iz++) {\n"
    "        float y = w * s_z[iz];\n"
    "        for (uint slot = 0u; slot < 2u; slot++) {\n"
    "            uint i = tid + slot * 256u;\n"
    "            if (i >= na) break;\n"
    "            float ci = c_reg[iz][slot];\n"
    "            float ap = R * a_r[slot] + y - ci;\n"
    "            if (!isfinite(ci) || !(ci > 0.0f) || !isfinite(ap)) out_bad = 1u;\n"
    "            if (ap < a_min) ap = a_min;\n"
    "            if (ap > a_max) ap = a_max;\n"
    "            c_out[b * nza + iz * na + i] = ci;\n"
    "            ap_out[b * nza + iz * na + i] = ap;\n"
    "            if (need_eul) s_mu[iz * na + i] = ci;\n"
    "        }\n"
    "    }\n"
    "    if (out_bad != 0u) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "        if (tid == 0u) st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "    if (need_eul) {\n"
    "        float margin = 1e-4f * (a_max - a_min);\n"
    "        float max_eul = 0.0f;\n"
    "        for (uint iz = 0u; iz < nz; iz++) {\n"
    "            float y = w * s_z[iz];\n"
    "            for (uint slot = 0u; slot < 2u; slot++) {\n"
    "                uint i = tid + slot * 256u;\n"
    "                if (i >= na) break;\n"
    "                float ci = c_reg[iz][slot];\n"
    "                float ap = R * a_r[slot] + y - ci;\n"
    "                if (ap <= a_min + margin || ap >= a_max - margin) continue;\n"
    "                uint lo = 0u, hi = na - 2u;\n"
    "                while (lo < hi) {\n"
    "                    uint md = (lo + hi + 1u) >> 1;\n"
    "                    if (s_a[md] <= ap) lo = md;\n"
    "                    else hi = md - 1u;\n"
    "                }\n"
    "                float t = (ap - s_a[lo]) / (s_a[lo + 1u] - s_a[lo]);\n"
    "                if (t < 0.0f) t = 0.0f;\n"
    "                if (t > 1.0f) t = 1.0f;\n"
    "                float emu = 0.0f;\n"
    "                for (uint zp = 0u; zp < nz; zp++) {\n"
    "                    float cn = fma(t, s_mu[zp * na + lo + 1u] - s_mu[zp * na + lo], s_mu[zp * na + lo]);\n"
    "                    emu += s_pi[iz * nz + zp] * crra_mu_m(cn, gamma, gm);\n"
    "                }\n"
    "                float ce = crra_inv_mu_m(bR * emu, inv_g, gm);\n"
    "                float err = fabs(1.0f - ce / ci);\n"
    "                if (isfinite(err) && err > max_eul) max_eul = err;\n"
    "            }\n"
    "        }\n"
    "        float sg_mx = simd_max(max_eul);\n"
    "        if (sid == 0u) s_red[sg_id] = sg_mx;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float ea = fmax(fmax(fmax(s_red[0], s_red[1]), fmax(s_red[2], s_red[3])),\n"
    "                            fmax(fmax(s_red[4], s_red[5]), fmax(s_red[6], s_red[7])));\n"
    "            if (write_eul) eul_out[b] = ea;\n"
    "            st_max_aux_f(st, ea);\n"
    "        }\n"
    "    }\n"
    "    if (tid == 0u) st_max_it(st, it_used);\n"
    "}\n"
    "\n"
    "// General device-scratch Carroll EGM kernel (any na <= 4096, nz <= 32, TG = 128).\n"
    "kernel void k_egm_gen(device const float *a_grid [[buffer(0)]],\n"
    "                      device const float *z_grid [[buffer(1)]],\n"
    "                      device const float *pi [[buffer(2)]],\n"
    "                      device const float *ep [[buffer(3)]],\n"
    "                      device const float *c_init [[buffer(4)]],\n"
    "                      device float *c_out [[buffer(5)]],\n"
    "                      device float *ap_out [[buffer(6)]],\n"
    "                      device float *eul_out [[buffer(7)]],\n"
    "                      device float *scratch [[buffer(8)]],\n"
    "                      device EconStat *st [[buffer(9)]],\n"
    "                      constant EconEgmP &p [[buffer(10)]],\n"
    "                      uint tg_id [[threadgroup_position_in_grid]],\n"
    "                      uint tid [[thread_position_in_threadgroup]],\n"
    "                      uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                      uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint b = p.b_start + tg_id;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint na = p.na, nz = p.nz, nza = nz * na;\n"
    "    bool shared_mk = (p.mask & 1u) != 0u;\n"
    "    bool fixed_it  = (p.mask & 2u) != 0u;\n"
    "    bool has_init  = (p.mask & 4u) != 0u;\n"
    "    bool write_eul = (p.mask & 8u) != 0u;\n"
    "    bool need_eul  = (p.mask & 24u) != 0u;\n"
    "    float beta = ep[b * 4u], gamma = ep[b * 4u + 1u];\n"
    "    float r = ep[b * 4u + 2u], w = ep[b * 4u + 3u];\n"
    "    float R = 1.0f + r, bR = beta * R, inv_g = 1.0f / gamma;\n"
    "    uint z_base = shared_mk ? 0u : b * nz;\n"
    "    uint pi_base = shared_mk ? 0u : b * nz * nz;\n"
    "    float a_min = a_grid[0], a_max = a_grid[na - 1u];\n"
    "    size_t econ_floats = (size_t)3u * nza + (size_t)2u * na;\n"
    "    device float *c_cur = scratch + (size_t)tg_id * econ_floats;\n"
    "    device float *c_nxt = c_cur + nza;\n"
    "    device float *mu_b  = c_nxt + nza;\n"
    "    device float *aend  = mu_b + nza;\n"
    "    device float *cend  = aend + na;\n"
    "    threadgroup float s_red[4];\n"
    "    threadgroup atomic_uint tg_bad;\n"
    "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
    "    for (uint idx = tid; idx < nza; idx += 128u) {\n"
    "        uint iz = idx / na, i = idx - iz * na;\n"
    "        if (has_init) c_cur[idx] = c_init[b * nza + idx];\n"
    "        else {\n"
    "            float y = w * z_grid[z_base + iz];\n"
    "            float avail = R * a_grid[i] + y - a_min;\n"
    "            float c0 = 0.05f * R * (a_grid[i] - a_min) + 0.5f * (r * a_min + y);\n"
    "            if (c0 > avail) c0 = avail;\n"
    "            if (c0 < 1e-6f) c0 = 1e-6f;\n"
    "            c_cur[idx] = c0;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    uint it_used = 0u;\n"
    "    for (uint it = 0u; it < p.max_iters; it++) {\n"
    "        it_used = it + 1u;\n"
    "        for (uint idx = tid; idx < nza; idx += 128u) {\n"
    "            float mu = crra_mu(c_cur[idx], gamma);\n"
    "            if (!isfinite(mu) || !(mu > 0.0f)) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "            mu_b[idx] = mu;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "            if (tid == 0u) st_set(st, ST_RANGE);\n"
    "            return;\n"
    "        }\n"
    "        float max_rel = 0.0f;\n"
    "        for (uint iz = 0u; iz < nz; iz++) {\n"
    "            float y = w * z_grid[z_base + iz];\n"
    "            for (uint j = tid; j < na; j += 128u) {\n"
    "                float acc = 0.0f;\n"
    "                for (uint zp = 0u; zp < nz; zp++) acc += pi[pi_base + iz * nz + zp] * mu_b[zp * na + j];\n"
    "                float ce = crra_inv_mu(bR * acc, gamma, inv_g);\n"
    "                float ae = (ce + a_grid[j] - y) / R;\n"
    "                if (!isfinite(ce) || !(ce > 0.0f) || !isfinite(ae)) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "                cend[j] = ce; aend[j] = ae;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "                if (tid == 0u) st_set(st, ST_RANGE);\n"
    "                return;\n"
    "            }\n"
    "            if (tid == 0u) {\n"
    "                for (uint j = 1u; j < na; j++) {\n"
    "                    if (aend[j] <= aend[j - 1u]) aend[j] = aend[j - 1u] + 1e-7f * (fabs(aend[j - 1u]) + 1.0f);\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            float a0e = aend[0], a1e = aend[na - 1u];\n"
    "            for (uint i = tid; i < na; i += 128u) {\n"
    "                float ai = a_grid[i];\n"
    "                float ci;\n"
    "                if (ai <= a0e) ci = R * ai + y - a_min;\n"
    "                else if (ai >= a1e) ci = R * ai + y - a_max;\n"
    "                else {\n"
    "                    uint lo = 0u, hi = na - 2u;\n"
    "                    while (lo < hi) {\n"
    "                        uint md = (lo + hi + 1u) >> 1;\n"
    "                        if (aend[md] <= ai) lo = md; else hi = md - 1u;\n"
    "                    }\n"
    "                    float den = aend[lo + 1u] - aend[lo];\n"
    "                    float t = den > 0.0f ? (ai - aend[lo]) / den : 0.0f;\n"
    "                    if (t < 0.0f) t = 0.0f; if (t > 1.0f) t = 1.0f;\n"
    "                    ci = (1.0f - t) * cend[lo] + t * cend[lo + 1u];\n"
    "                }\n"
    "                float c_hi = R * ai + y - a_min, c_lo = R * ai + y - a_max;\n"
    "                if (c_lo < 1e-12f) c_lo = 1e-12f;\n"
    "                if (ci > c_hi) ci = c_hi; if (ci < c_lo) ci = c_lo;\n"
    "                if (!isfinite(ci) || !(ci > 0.0f)) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "                float co = c_cur[iz * na + i];\n"
    "                float rel = fabs(ci - co) / (1.0f + fabs(co));\n"
    "                if (rel > max_rel) max_rel = rel;\n"
    "                c_nxt[iz * na + i] = ci;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "                if (tid == 0u) st_set(st, ST_RANGE);\n"
    "                return;\n"
    "            }\n"
    "        }\n"
    "        for (uint idx = tid; idx < nza; idx += 128u) c_cur[idx] = c_nxt[idx];\n"
    "        float sg_mx = simd_max(max_rel);\n"
    "        if (sid == 0u) s_red[sg_id] = sg_mx;\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        float rel_all = fmax(fmax(s_red[0], s_red[1]), fmax(s_red[2], s_red[3]));\n"
    "        if (!fixed_it && rel_all <= p.tol) break;\n"
    "    }\n"
    "    for (uint idx = tid; idx < nza; idx += 128u) {\n"
    "        uint iz = idx / na, i = idx - iz * na;\n"
    "        float ci = c_cur[idx];\n"
    "        float ap = R * a_grid[i] + w * z_grid[z_base + iz] - ci;\n"
    "        if (!isfinite(ci) || !(ci > 0.0f) || !isfinite(ap)) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "        if (ap < a_min) ap = a_min; if (ap > a_max) ap = a_max;\n"
    "        c_out[b * nza + idx] = ci;\n"
    "        ap_out[b * nza + idx] = ap;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "        if (tid == 0u) st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "    if (need_eul) {\n"
    "        float margin = 1e-4f * (a_max - a_min), max_eul = 0.0f;\n"
    "        for (uint idx = tid; idx < nza; idx += 128u) {\n"
    "            uint iz = idx / na, i = idx - iz * na;\n"
    "            float ci = c_cur[idx];\n"
    "            float ap = R * a_grid[i] + w * z_grid[z_base + iz] - ci;\n"
    "            if (ap <= a_min + margin || ap >= a_max - margin) continue;\n"
    "            uint lo = 0u, hi = na - 2u;\n"
    "            while (lo < hi) { uint md = (lo + hi + 1u) >> 1; if (a_grid[md] <= ap) lo = md; else hi = md - 1u; }\n"
    "            float t = (ap - a_grid[lo]) / (a_grid[lo + 1u] - a_grid[lo]);\n"
    "            if (t < 0.0f) t = 0.0f; if (t > 1.0f) t = 1.0f;\n"
    "            float emu = 0.0f;\n"
    "            for (uint zp = 0u; zp < nz; zp++) {\n"
    "                float cn = (1.0f - t) * c_cur[zp * na + lo] + t * c_cur[zp * na + lo + 1u];\n"
    "                emu += pi[pi_base + iz * nz + zp] * crra_mu(cn, gamma);\n"
    "            }\n"
    "            float ce = crra_inv_mu(bR * emu, gamma, inv_g);\n"
    "            float err = fabs(1.0f - ce / ci);\n"
    "            if (isfinite(err) && err > max_eul) max_eul = err;\n"
    "        }\n"
    "        float sg_mx = simd_max(max_eul);\n"
    "        if (sid == 0u) s_red[sg_id] = sg_mx;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float ea = fmax(fmax(s_red[0], s_red[1]), fmax(s_red[2], s_red[3]));\n"
    "            if (write_eul) eul_out[b] = ea;\n"
    "            st_max_aux_f(st, ea);\n"
    "        }\n"
    "    }\n"
    "    if (tid == 0u) st_max_it(st, it_used);\n"
    "}\n";

static const char *const k_econ_msl_part2 =
    "// -----------------------------------------------------------------------\n"
    "// Pillar 3: Stationary Wealth Distribution (Young) & Aiyagari GE\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "inline void tg_atomic_add_f32(threadgroup atomic_uint *addr, float v) {\n"
    "    uint old = atomic_load_explicit(addr, memory_order_relaxed);\n"
    "    while (true) {\n"
    "        float nv = as_type<float>(old) + v;\n"
    "        uint desired = as_type<uint>(nv);\n"
    "        if (atomic_compare_exchange_weak_explicit(addr, &old, desired,\n"
    "                memory_order_relaxed, memory_order_relaxed)) break;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void k_aiy_val(device const float *a_grid [[buffer(0)]],\n"
    "                      device const float *z_grid [[buffer(1)]],\n"
    "                      device const float *pi [[buffer(2)]],\n"
    "                      device const float *ep [[buffer(3)]],\n"
    "                      device const float *ap_in [[buffer(4)]],\n"
    "                      device EconStat *st [[buffer(5)]],\n"
    "                      constant EconAiyP &p [[buffer(6)]],\n"
    "                      uint gid [[thread_position_in_grid]],\n"
    "                      uint gsz [[threads_per_grid]]) {\n"
    "    uint flags = 0u;\n"
    "    uint na = p.na, nz = p.nz, span = p.b_end - p.b_start;\n"
    "    bool eq_mode = (p.mode == 0u);\n"
    "    bool shared_mk = (p.mask & 1u) != 0u;\n"
    "    for (uint i = gid; i < na; i += gsz) {\n"
    "        float v = a_grid[i];\n"
    "        if (!isfinite(v)) flags |= ST_NONFIN;\n"
    "        else if (i > 0u) {\n"
    "            float vp = a_grid[i - 1u];\n"
    "            if (isfinite(vp) && !(v > vp)) flags |= ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    if (eq_mode) {\n"
    "        uint z_cnt = shared_mk ? nz : span * nz;\n"
    "        uint z_base = shared_mk ? 0u : p.b_start * nz;\n"
    "        for (uint i = gid; i < z_cnt; i += gsz) {\n"
    "            float v = z_grid[z_base + i];\n"
    "            if (!isfinite(v)) flags |= ST_NONFIN;\n"
    "            else if (!(v > 0.0f)) flags |= ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    uint pi_rows = shared_mk ? nz : span * nz;\n"
    "    uint pi_row_base = shared_mk ? 0u : p.b_start * nz;\n"
    "    for (uint r = gid; r < pi_rows; r += gsz) {\n"
    "        float s = 0.0f; uint rbad = 0u;\n"
    "        for (uint c = 0u; c < nz; c++) {\n"
    "            float v = pi[(pi_row_base + r) * nz + c];\n"
    "            if (!isfinite(v)) { flags |= ST_NONFIN; rbad = 1u; }\n"
    "            else { if (v < 0.0f) flags |= ST_RANGE; s += v; }\n"
    "        }\n"
    "        if (rbad == 0u && fabs(s - 1.0f) > 1e-3f) flags |= ST_RANGE;\n"
    "    }\n"
    "    if (eq_mode) {\n"
    "        for (uint idx = gid; idx < span; idx += gsz) {\n"
    "            uint b = p.b_start + idx;\n"
    "            float beta = ep[b * 5u], gamma = ep[b * 5u + 1u];\n"
    "            float alpha = ep[b * 5u + 2u], delta = ep[b * 5u + 3u], tfp = ep[b * 5u + 4u];\n"
    "            if (!isfinite(beta) || !isfinite(gamma) || !isfinite(alpha) ||\n"
    "                !isfinite(delta) || !isfinite(tfp)) {\n"
    "                flags |= ST_NONFIN;\n"
    "            } else if (!(beta > 0.0f && beta < 1.0f) || !(gamma > 0.0f) ||\n"
    "                       !(alpha > 0.0f && alpha < 1.0f) ||\n"
    "                       !(delta > 0.0f && delta <= 1.0f) || !(tfp > 0.0f)) {\n"
    "                flags |= ST_RANGE;\n"
    "            } else if (p.r_lo != 0.0f || p.r_hi != 0.0f) {\n"
    "                float r_max_nat = (1.0f / beta) - 1.0f;\n"
    "                if (p.r_lo <= -delta || p.r_hi >= r_max_nat + 1e-4f) flags |= ST_RANGE;\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        float a_min = a_grid[0], a_max = a_grid[na - 1u];\n"
    "        uint nza = nz * na;\n"
    "        uint tot = span * nza;\n"
    "        uint base = p.b_start * nza;\n"
    "        for (uint i = gid; i < tot; i += gsz) {\n"
    "            float v = ap_in[base + i];\n"
    "            if (!isfinite(v)) flags |= ST_NONFIN;\n"
    "            else if (isfinite(a_min) && isfinite(a_max) &&\n"
    "                     (v < a_min - 1e-5f || v > a_max + 1e-5f)) {\n"
    "                flags |= ST_RANGE;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (flags != 0u) st_set(st, flags);\n"
    "}\n"
    "\n"
    "// Persistent SRAM Aiyagari GE + Young Stationary Distribution kernel\n"
    "// (na <= 512, nz <= 8, TG = 256). Packs (jlo<<23)|whi_23 into dynamic SRAM\n"
    "// for zero DRAM reads across all 600 Young iterations when na + 2*nza <= 7800!\n"
    "kernel void k_aiy_sram(device const float *a_grid [[buffer(0)]],\n"
    "                       device const float *z_grid [[buffer(1)]],\n"
    "                       device const float *pi [[buffer(2)]],\n"
    "                       device const float *ep [[buffer(3)]],\n"
    "                       device const float *ap_in [[buffer(4)]],\n"
    "                       device float *g_out [[buffer(5)]],\n"
    "                       device float *c_out [[buffer(6)]],\n"
    "                       device float *ap_out [[buffer(7)]],\n"
    "                       device float *eq_out [[buffer(8)]],\n"
    "                       device float *resid_out [[buffer(9)]],\n"
    "                       device float *scratch [[buffer(10)]],\n"
    "                       device EconStat *st [[buffer(11)]],\n"
    "                       constant EconAiyP &p [[buffer(12)]],\n"
    "                       threadgroup float *sm [[threadgroup(0)]],\n"
    "                       uint tg_id [[threadgroup_position_in_grid]],\n"
    "                       uint tid [[thread_position_in_threadgroup]],\n"
    "                       uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                       uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    uint b = p.b_start + tg_id;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint na = p.na, nz = p.nz, nza = nz * na;\n"
    "    bool eq_mode   = (p.mode == 0u);\n"
    "    bool shared_mk = (p.mask & 1u) != 0u;\n"
    "    bool fixed_it  = (p.mask & 2u) != 0u;\n"
    "    bool sram_jw_ok = (na + 2u * nza <= 7800u);\n"
    "\n"
    "    threadgroup float *s_a    = sm;\n"
    "    threadgroup float *s_buf0 = s_a + na;\n"
    "    threadgroup float *s_tmp0 = s_buf0 + nza;\n"
    "    threadgroup float *s_tmp1 = s_tmp0 + na;\n"
    "    threadgroup uint  *s_jw   = (threadgroup uint *)s_tmp0;\n"
    "    threadgroup float  s_pi[64];\n"
    "    threadgroup float  s_z[8];\n"
    "    threadgroup float  s_statz[8];\n"
    "    threadgroup float  s_red[16];\n"
    "    threadgroup float  s_ge[8];\n"
    "    threadgroup uint   s_ctrl[4];\n"
    "    threadgroup atomic_uint tg_bad;\n"
    "    threadgroup atomic_uint tg_nonmono;\n"
    "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
    "\n"
    "    for (uint i = tid; i < na; i += 256u) s_a[i] = a_grid[i];\n"
    "    if (tid < nz * nz) s_pi[tid] = pi[(shared_mk ? 0u : b * nz * nz) + tid];\n"
    "    if (eq_mode && tid < nz) s_z[tid] = z_grid[(shared_mk ? 0u : b * nz) + tid];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    if (tid == 0u) {\n"
    "        float stz[8], tmp[8];\n"
    "        for (uint z = 0u; z < nz; z++) stz[z] = 1.0f / float(nz);\n"
    "        for (uint it = 0u; it < 300u; it++) {\n"
    "            float sm_z = 0.0f, df = 0.0f;\n"
    "            for (uint zp = 0u; zp < nz; zp++) {\n"
    "                float acc = 0.0f;\n"
    "                for (uint z = 0u; z < nz; z++) acc += stz[z] * s_pi[z * nz + zp];\n"
    "                if (acc < 0.0f) acc = 0.0f;\n"
    "                tmp[zp] = acc; sm_z += acc;\n"
    "            }\n"
    "            float inv_s = sm_z > 0.0f ? 1.0f / sm_z : (1.0f / float(nz));\n"
    "            for (uint z = 0u; z < nz; z++) {\n"
    "                float nv = tmp[z] * inv_s;\n"
    "                df += fabs(nv - stz[z]);\n"
    "                stz[z] = nv;\n"
    "            }\n"
    "            if (df < 1e-7f) break;\n"
    "        }\n"
    "        float agg_L = 0.0f;\n"
    "        for (uint z = 0u; z < nz; z++) {\n"
    "            s_statz[z] = stz[z];\n"
    "            if (eq_mode) agg_L += stz[z] * s_z[z];\n"
    "        }\n"
    "        s_ge[0] = agg_L;\n"
    "        if (eq_mode && (!isfinite(agg_L) || !(agg_L > 0.0f))) {\n"
    "            atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "        if (tid == 0u) st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "\n"
    "    float a_min = s_a[0], a_max = s_a[na - 1u];\n"
    "    float a_r[2];\n"
    "    for (uint slot = 0u; slot < 2u; slot++) {\n"
    "        uint i = tid + slot * 256u;\n"
    "        a_r[slot] = (i < na) ? s_a[i] : a_min;\n"
    "    }\n"
    "    // Per-economy device scratch: d_jw[nza] (u32), g_warm[nza], c_warm[nza], ap_cur[nza]\n"
    "    size_t sc_stride = (size_t)4u * nza;\n"
    "    device uint  *d_jw = (device uint *)(scratch + (size_t)tg_id * sc_stride);\n"
    "    device float *d_gw = (device float *)(d_jw + nza);\n"
    "    device float *d_cw = d_gw + nza;\n"
    "    device float *d_ap = d_cw + nza;\n"
    "\n"
    "    float beta = 0.96f, gamma = 2.0f, alpha = 0.36f, delta = 0.08f, tfp = 1.0f;\n"
    "    if (eq_mode) {\n"
    "        beta = ep[b * 5u]; gamma = ep[b * 5u + 1u];\n"
    "        alpha = ep[b * 5u + 2u]; delta = ep[b * 5u + 3u]; tfp = ep[b * 5u + 4u];\n"
    "    }\n"
    "    float inv_g = 1.0f / gamma;\n"
    "    if (eq_mode && (!isfinite(inv_g) || !(inv_g > 0.0f))) {\n"
    "        if (tid == 0u) st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "    uint gm = crra_mode(gamma);\n"
    "\n"
    "    float r_lo = 0.0f, r_hi = 0.0f, fa = 0.0f, fb = 0.0f;\n"
    "    float r_cur = 0.0f, r_prev = 0.0f, f_prev = 0.0f;\n"
    "    bool has_a = false, has_b = false, have_prev = false;\n"
    "    float r_max_nat = (1.0f / beta) - 1.0f;\n"
    "    float r_min_nat = -delta + 1e-4f;\n"
    "    if (eq_mode && tid == 0u) {\n"
    "        if (p.r_lo != 0.0f || p.r_hi != 0.0f) {\n"
    "            r_lo = p.r_lo; r_hi = p.r_hi;\n"
    "        } else {\n"
    "            r_hi = r_max_nat - 1e-4f;\n"
    "            r_lo = -0.04f;\n"
    "            if (r_lo < r_min_nat + 2e-3f) r_lo = r_min_nat + 2e-3f;\n"
    "            if (r_lo >= r_hi) r_lo = r_min_nat + 0.25f * (r_hi - r_min_nat);\n"
    "        }\n"
    "        r_cur = 0.5f * (r_lo + r_hi);\n"
    "        s_ge[1] = r_cur;\n"
    "    }\n"
    "    uint n_outer = eq_mode ? p.max_ge : 1u;\n"
    "    bool warm_egm = false, warm_g = false;\n"
    "    uint it_used_out = 0u;\n"
    "    float final_r = 0.0f, final_w = 0.0f, final_k = 0.0f, final_gini = 0.0f;\n"
    "    float final_ge = 0.0f, final_l1 = 0.0f;\n"
    "    const float k_inv_w = 1.0f / 8388607.0f;\n"
    "\n"
    "    for (uint git = 0u; git < n_outer; git++) {\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float r_eval = 0.0f, wage = 0.0f, kd = 0.0f;\n"
    "        if (eq_mode) {\n"
    "            r_eval = s_ge[1];\n"
    "            if (r_eval <= r_min_nat) r_eval = r_min_nat;\n"
    "            if (r_eval >= r_max_nat - 1e-6f) r_eval = r_max_nat - 1e-6f;\n"
    "            float kl = pow((alpha * tfp) / (r_eval + delta), 1.0f / (1.0f - alpha));\n"
    "            kd = s_ge[0] * kl;\n"
    "            wage = (1.0f - alpha) * tfp * pow(kl, alpha);\n"
    "            if (!isfinite(kd) || !isfinite(wage) || !(wage > 0.0f)) {\n"
    "                if (tid == 0u) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "            }\n"
    "            float R = 1.0f + r_eval, bR = beta * R;\n"
    "            if (!isfinite(R) || !(R > 0.0f) || !isfinite(bR) || !(bR > 0.0f)) {\n"
    "                if (tid == 0u) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "            }\n"
    "            if (tid < nz) {\n"
    "                float yz = wage * s_z[tid];\n"
    "                float m0 = r_eval * a_min + yz;\n"
    "                float m1 = R * a_max + yz - a_min;\n"
    "                if (!isfinite(yz) || !isfinite(m0) || !(m0 > 0.0f) || !isfinite(m1)) {\n"
    "                    atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "                if (tid == 0u) st_set(st, ST_RANGE);\n"
    "                return;\n"
    "            }\n"
    "\n"
    "            // --- Phase A: Inner Carroll EGM in threadgroup SRAM ---\n"
    "            float c_reg[8][2];\n"
    "            for (uint iz = 0u; iz < nz; iz++) {\n"
    "                float y = wage * s_z[iz];\n"
    "                for (uint slot = 0u; slot < 2u; slot++) {\n"
    "                    uint i = tid + slot * 256u;\n"
    "                    if (i < na) {\n"
    "                        if (warm_egm) c_reg[iz][slot] = d_cw[iz * na + i];\n"
    "                        else {\n"
    "                            float avail = R * a_r[slot] + y - a_min;\n"
    "                            float c0 = 0.05f * R * (a_r[slot] - a_min) + 0.5f * (r_eval * a_min + y);\n"
    "                            if (c0 > avail) c0 = avail;\n"
    "                            if (c0 < 1e-6f) c0 = 1e-6f;\n"
    "                            c_reg[iz][slot] = c0;\n"
    "                        }\n"
    "                    } else c_reg[iz][slot] = 1.0f;\n"
    "                }\n"
    "            }\n"
    "            for (uint eit = 0u; eit < p.max_egm; eit++) {\n"
    "                uint sbad = 0u;\n"
    "                for (uint iz = 0u; iz < nz; iz++) {\n"
    "                    for (uint slot = 0u; slot < 2u; slot++) {\n"
    "                        uint i = tid + slot * 256u;\n"
    "                        if (i < na) {\n"
    "                            float mu = crra_mu_m(c_reg[iz][slot], gamma, gm);\n"
    "                            if (!isfinite(mu) || !(mu > 0.0f)) sbad = 1u;\n"
    "                            s_buf0[iz * na + i] = mu;\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                if (sbad != 0u) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "                    if (tid == 0u) st_set(st, ST_RANGE);\n"
    "                    return;\n"
    "                }\n"
    "                float max_rel = 0.0f;\n"
    "                for (uint iz = 0u; iz < nz; iz++) {\n"
    "                    float y = wage * s_z[iz];\n"
    "                    for (uint j = tid; j < na; j += 256u) {\n"
    "                        float acc = 0.0f;\n"
    "                        for (uint zp = 0u; zp < nz; zp++) acc += s_pi[iz * nz + zp] * s_buf0[zp * na + j];\n"
    "                        float ce = crra_inv_mu_m(bR * acc, inv_g, gm);\n"
    "                        float ae = (ce + s_a[j] - y) / R;\n"
    "                        if (!isfinite(ce) || !(ce > 0.0f) || !isfinite(ae)) sbad = 1u;\n"
    "                        s_tmp1[j] = ce; s_tmp0[j] = ae;\n"
    "                    }\n"
    "                    if (sbad != 0u) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "                        if (tid == 0u) st_set(st, ST_RANGE);\n"
    "                        return;\n"
    "                    }\n"
    "                    float a0e = s_tmp0[0], a1e = s_tmp0[na - 1u];\n"
    "                    for (uint slot = 0u; slot < 2u; slot++) {\n"
    "                        uint i = tid + slot * 256u;\n"
    "                        if (i >= na) break;\n"
    "                        float ai = a_r[slot], ci;\n"
    "                        if (ai <= a0e) ci = R * ai + y - a_min;\n"
    "                        else if (ai >= a1e) ci = R * ai + y - a_max;\n"
    "                        else {\n"
    "                            uint lo = 0u, hi = na - 2u;\n"
    "                            while (lo < hi) {\n"
    "                                uint md = (lo + hi + 1u) >> 1;\n"
    "                                if (s_tmp0[md] <= ai) lo = md; else hi = md - 1u;\n"
    "                            }\n"
    "                            float den = s_tmp0[lo + 1u] - s_tmp0[lo];\n"
    "                            float t = den > 0.0f ? (ai - s_tmp0[lo]) / den : 0.0f;\n"
    "                            if (t < 0.0f) t = 0.0f; if (t > 1.0f) t = 1.0f;\n"
    "                            ci = fma(t, s_tmp1[lo + 1u] - s_tmp1[lo], s_tmp1[lo]);\n"
    "                        }\n"
    "                        float c_hi = R * ai + y - a_min, c_lo = R * ai + y - a_max;\n"
    "                        if (c_lo < 1e-12f) c_lo = 1e-12f;\n"
    "                        if (ci > c_hi) ci = c_hi; if (ci < c_lo) ci = c_lo;\n"
    "                        if (!isfinite(ci) || !(ci > 0.0f)) sbad = 1u;\n"
    "                        float co = c_reg[iz][slot];\n"
    "                        float rel = fabs(ci - co) / (1.0f + fabs(co));\n"
    "                        if (rel > max_rel) max_rel = rel;\n"
    "                        c_reg[iz][slot] = ci;\n"
    "                    }\n"
    "                    if (sbad != 0u) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
    "                        if (tid == 0u) st_set(st, ST_RANGE);\n"
    "                        return;\n"
    "                    }\n"
    "                }\n"
    "                float sg_mx = simd_max(max_rel);\n"
    "                if (sid == 0u) s_red[sg_id] = sg_mx;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                float rel_all = fmax(fmax(fmax(s_red[0], s_red[1]), fmax(s_red[2], s_red[3])),\n"
    "                                     fmax(fmax(s_red[4], s_red[5]), fmax(s_red[6], s_red[7])));\n"
    "                if (rel_all <= p.tol_egm) break;\n"
    "            }\n"
    "            // Store warm-start c_reg and build packed lottery d_jw\n"
    "            for (uint iz = 0u; iz < nz; iz++) {\n"
    "                float y = wage * s_z[iz];\n"
    "                for (uint slot = 0u; slot < 2u; slot++) {\n"
    "                    uint i = tid + slot * 256u;\n"
    "                    if (i >= na) break;\n"
    "                    float ci = c_reg[iz][slot];\n"
    "                    d_cw[iz * na + i] = ci;\n"
    "                    float ap = R * a_r[slot] + y - ci;\n"
    "                    if (ap < a_min) ap = a_min; if (ap > a_max) ap = a_max;\n"
    "                    d_ap[iz * na + i] = ap;\n"
    "                    uint lo = 0u; float wh = 0.0f;\n"
    "                    if (ap <= a_min) { lo = 0u; wh = 0.0f; }\n"
    "                    else if (ap >= a_max) { lo = na - 2u; wh = 1.0f; }\n"
    "                    else {\n"
    "                        uint hi = na - 2u;\n"
    "                        while (lo < hi) {\n"
    "                            uint md = (lo + hi + 1u) >> 1;\n"
    "                            if (s_a[md] <= ap) lo = md; else hi = md - 1u;\n"
    "                        }\n"
    "                        float den = s_a[lo + 1u] - s_a[lo];\n"
    "                        wh = den > 0.0f ? (ap - s_a[lo]) / den : 0.0f;\n"
    "                        if (wh < 0.0f) wh = 0.0f; if (wh > 1.0f) wh = 1.0f;\n"
    "                    }\n"
    "                    uint wf = uint(wh * 8388607.0f + 0.5f);\n"
    "                    if (wf > 8388607u) wf = 8388607u;\n"
    "                    d_jw[iz * na + i] = (lo << 23u) | wf;\n"
    "                }\n"
    "            }\n"
    "            warm_egm = true;\n"
    "        } else {\n"
    "            for (uint idx = tid; idx < nza; idx += 256u) {\n"
    "                float ap = ap_in[b * nza + idx];\n"
    "                uint lo = 0u; float wh = 0.0f;\n"
    "                if (ap <= a_min) { lo = 0u; wh = 0.0f; }\n"
    "                else if (ap >= a_max) { lo = na - 2u; wh = 1.0f; }\n"
    "                else {\n"
    "                    uint hi = na - 2u;\n"
    "                    while (lo < hi) {\n"
    "                        uint md = (lo + hi + 1u) >> 1;\n"
    "                        if (s_a[md] <= ap) lo = md; else hi = md - 1u;\n"
    "                    }\n"
    "                    float den = s_a[lo + 1u] - s_a[lo];\n"
    "                    wh = den > 0.0f ? (ap - s_a[lo]) / den : 0.0f;\n"
    "                    if (wh < 0.0f) wh = 0.0f; if (wh > 1.0f) wh = 1.0f;\n"
    "                }\n"
    "                uint wf = uint(wh * 8388607.0f + 0.5f);\n"
    "                if (wf > 8388607u) wf = 8388607u;\n"
    "                d_jw[idx] = (lo << 23u) | wf;\n"
    "            }\n"
    "        }\n"
    "        if (tid == 0u) atomic_store_explicit(&tg_nonmono, 0u, memory_order_relaxed);\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "\n"
    "        for (uint iz = 0u; iz < nz; iz++) {\n"
    "            for (uint i = tid + 1u; i < na; i += 256u) {\n"
    "                if ((d_jw[iz * na + i] >> 23u) < (d_jw[iz * na + i - 1u] >> 23u)) {\n"
    "                    atomic_store_explicit(&tg_nonmono, 1u, memory_order_relaxed);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        for (uint idx = tid; idx < nza; idx += 256u) {\n"
    "            uint iz = idx / na;\n"
    "            s_buf0[idx] = warm_g ? d_gw[idx] : (s_statz[iz] / float(na));\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        bool is_mono = (atomic_load_explicit(&tg_nonmono, memory_order_relaxed) == 0u);\n"
    "        bool use_sjw = is_mono && sram_jw_ok;\n"
    "        if (use_sjw) {\n"
    "            for (uint idx = tid; idx < nza; idx += 256u) s_jw[idx] = d_jw[idx];\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "\n"
    "        // --- Phase B: Young Stationary Distribution 100% in SRAM ---\n"
    "        ushort r_lp[8][2], r_lc[8][2], r_ln[8][2];\n"
    "        if (is_mono) {\n"
    "            for (uint iz = 0u; iz < nz; iz++) {\n"
    "                uint base = iz * na;\n"
    "                for (uint slot = 0u; slot < 2u; slot++) {\n"
    "                    uint j = tid + slot * 256u;\n"
    "                    if (j >= na) { r_lp[iz][slot] = 0u; r_lc[iz][slot] = 0u; r_ln[iz][slot] = 0u; continue; }\n"
    "                    uint lp = 0u;\n"
    "                    if (j > 0u) {\n"
    "                        uint lo = 0u, hi = na;\n"
    "                        while (lo < hi) {\n"
    "                            uint md = (lo + hi) >> 1;\n"
    "                            uint jv = use_sjw ? (s_jw[base + md] >> 23u) : (d_jw[base + md] >> 23u);\n"
    "                            if (jv < j - 1u) lo = md + 1u; else hi = md;\n"
    "                        }\n"
    "                        lp = lo;\n"
    "                    }\n"
    "                    uint lc;\n"
    "                    {\n"
    "                        uint lo = lp, hi = na;\n"
    "                        while (lo < hi) {\n"
    "                            uint md = (lo + hi) >> 1;\n"
    "                            uint jv = use_sjw ? (s_jw[base + md] >> 23u) : (d_jw[base + md] >> 23u);\n"
    "                            if (jv < j) lo = md + 1u; else hi = md;\n"
    "                        }\n"
    "                        lc = lo;\n"
    "                    }\n"
    "                    uint ln;\n"
    "                    {\n"
    "                        uint lo = lc, hi = na;\n"
    "                        while (lo < hi) {\n"
    "                            uint md = (lo + hi) >> 1;\n"
    "                            uint jv = use_sjw ? (s_jw[base + md] >> 23u) : (d_jw[base + md] >> 23u);\n"
    "                            if (jv < j + 1u) lo = md + 1u; else hi = md;\n"
    "                        }\n"
    "                        ln = lo;\n"
    "                    }\n"
    "                    r_lp[iz][slot] = ushort(lp);\n"
    "                    r_lc[iz][slot] = ushort(lc);\n"
    "                    r_ln[iz][slot] = ushort(ln);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "\n"
    "        uint dit_used = 0u;\n"
    "        float last_l1 = 0.0f;\n"
    "        for (uint dit = 0u; dit < p.max_dist; dit++) {\n"
    "            dit_used = dit + 1u;\n"
    "            float h_reg[8][2];\n"
    "            if (use_sjw) {\n"
    "                // Zero-DRAM, zero-atomic deterministic SRAM pull!\n"
    "                for (uint iz = 0u; iz < nz; iz++) {\n"
    "                    uint base = iz * na;\n"
    "                    for (uint slot = 0u; slot < 2u; slot++) {\n"
    "                        uint j = tid + slot * 256u;\n"
    "                        if (j >= na) { h_reg[iz][slot] = 0.0f; continue; }\n"
    "                        float acc = 0.0f;\n"
    "                        if (j > 0u) {\n"
    "                            uint lp0 = uint(r_lp[iz][slot]), lp1 = uint(r_lc[iz][slot]);\n"
    "                            for (uint i = lp0; i < lp1; i++) {\n"
    "                                float wh = float(s_jw[base + i] & 0x7FFFFFu) * k_inv_w;\n"
    "                                acc = fma(s_buf0[base + i], wh, acc);\n"
    "                            }\n"
    "                        }\n"
    "                        uint c0 = uint(r_lc[iz][slot]), c1 = uint(r_ln[iz][slot]);\n"
    "                        for (uint i = c0; i < c1; i++) {\n"
    "                            float wh = float(s_jw[base + i] & 0x7FFFFFu) * k_inv_w;\n"
    "                            acc = fma(s_buf0[base + i], 1.0f - wh, acc);\n"
    "                        }\n"
    "                        h_reg[iz][slot] = acc;\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            } else if (is_mono) {\n"
    "                for (uint iz = 0u; iz < nz; iz++) {\n"
    "                    uint base = iz * na;\n"
    "                    for (uint slot = 0u; slot < 2u; slot++) {\n"
    "                        uint j = tid + slot * 256u;\n"
    "                        if (j >= na) { h_reg[iz][slot] = 0.0f; continue; }\n"
    "                        float acc = 0.0f;\n"
    "                        if (j > 0u) {\n"
    "                            uint lp0 = uint(r_lp[iz][slot]), lp1 = uint(r_lc[iz][slot]);\n"
    "                            for (uint i = lp0; i < lp1; i++) {\n"
    "                                float wh = float(d_jw[base + i] & 0x7FFFFFu) * k_inv_w;\n"
    "                                acc = fma(s_buf0[base + i], wh, acc);\n"
    "                            }\n"
    "                        }\n"
    "                        uint c0 = uint(r_lc[iz][slot]), c1 = uint(r_ln[iz][slot]);\n"
    "                        for (uint i = c0; i < c1; i++) {\n"
    "                            float wh = float(d_jw[base + i] & 0x7FFFFFu) * k_inv_w;\n"
    "                            acc = fma(s_buf0[base + i], 1.0f - wh, acc);\n"
    "                        }\n"
    "                        h_reg[iz][slot] = acc;\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            } else {\n"
    "                threadgroup atomic_uint *s_acc = (threadgroup atomic_uint *)s_tmp0;\n"
    "                for (uint iz = 0u; iz < nz; iz++) {\n"
    "                    for (uint j = tid; j < na; j += 256u) {\n"
    "                        atomic_store_explicit(&s_acc[j], 0u, memory_order_relaxed);\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    uint base = iz * na;\n"
    "                    for (uint i = tid; i < na; i += 256u) {\n"
    "                        float mass = s_buf0[base + i];\n"
    "                        if (mass != 0.0f) {\n"
    "                            uint pk = d_jw[base + i];\n"
    "                            uint j = pk >> 23u;\n"
    "                            float wh = float(pk & 0x7FFFFFu) * k_inv_w;\n"
    "                            tg_atomic_add_f32(&s_acc[j], mass * (1.0f - wh));\n"
    "                            tg_atomic_add_f32(&s_acc[j + 1u], mass * wh);\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    for (uint slot = 0u; slot < 2u; slot++) {\n"
    "                        uint j = tid + slot * 256u;\n"
    "                        h_reg[iz][slot] = (j < na) ? as_type<float>(atomic_load_explicit(&s_acc[j], memory_order_relaxed)) : 0.0f;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "\n"
    "            // Markov transition + L1 & sum reduction\n"
    "            float l1_loc = 0.0f, sum_loc = 0.0f;\n"
    "            for (uint zp = 0u; zp < nz; zp++) {\n"
    "                for (uint slot = 0u; slot < 2u; slot++) {\n"
    "                    uint j = tid + slot * 256u;\n"
    "                    if (j >= na) break;\n"
    "                    float acc = 0.0f;\n"
    "                    for (uint iz = 0u; iz < nz; iz++) acc = fma(h_reg[iz][slot], s_pi[iz * nz + zp], acc);\n"
    "                    if (acc < 0.0f) acc = 0.0f;\n"
    "                    uint idx = zp * na + j;\n"
    "                    l1_loc += fabs(acc - s_buf0[idx]);\n"
    "                    s_buf0[idx] = acc;\n"
    "                    sum_loc += acc;\n"
    "                }\n"
    "            }\n"
    "            float sg_l1 = simd_sum(l1_loc), sg_sm = simd_sum(sum_loc);\n"
    "            if (sid == 0u) { s_red[sg_id] = sg_l1; s_red[8u + sg_id] = sg_sm; }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float l1_all = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]) +\n"
    "                           (s_red[4] + s_red[5]) + (s_red[6] + s_red[7]);\n"
    "            float sm_all = (s_red[8] + s_red[9]) + (s_red[10] + s_red[11]) +\n"
    "                           (s_red[12] + s_red[13]) + (s_red[14] + s_red[15]);\n"
    "            if (sm_all > 0.0f) {\n"
    "                float inv_s = 1.0f / sm_all;\n"
    "                for (uint idx = tid; idx < nza; idx += 256u) s_buf0[idx] *= inv_s;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            last_l1 = l1_all;\n"
    "            if (!(fixed_it && !eq_mode) && l1_all <= p.tol_dist) break;\n"
    "        }\n"
    "        for (uint idx = tid; idx < nza; idx += 256u) d_gw[idx] = s_buf0[idx];\n"
    "        warm_g = true;\n"
    "\n"
    "        // Compute K^s = sum_{i,z} a_i * g(i, z)\n"
    "        df2 ks_loc = {0.0f, 0.0f};\n"
    "        for (uint i = tid; i < na; i += 256u) {\n"
    "            float pi_m = 0.0f;\n"
    "            for (uint iz = 0u; iz < nz; iz++) pi_m += s_buf0[iz * na + i];\n"
    "            s_tmp0[i] = pi_m;\n"
    "            ks_loc = df_add(ks_loc, df_two_prod(pi_m, s_a[i]));\n"
    "        }\n"
    "        float ks_sg = simd_sum(ks_loc.hi) + simd_sum(ks_loc.lo);\n"
    "        if (sid == 0u) s_red[sg_id] = ks_sg;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float k_sup = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]) +\n"
    "                      (s_red[4] + s_red[5]) + (s_red[6] + s_red[7]);\n"
    "\n"
    "        if (!eq_mode) {\n"
    "            it_used_out = dit_used;\n"
    "            final_k = k_sup; final_l1 = last_l1;\n"
    "            break;\n"
    "        }\n"
    "\n"
    "        if (tid == 0u) {\n"
    "            float fval = k_sup - kd;\n"
    "            float ge_rel = fabs(fval) / (1.0f + fabs(kd));\n"
    "            s_ge[2] = r_eval; s_ge[3] = wage; s_ge[4] = k_sup; s_ge[5] = ge_rel;\n"
    "            s_ctrl[0] = git + 1u;\n"
    "            uint done = (!fixed_it && ge_rel <= p.tol_ge) ? 1u : 0u;\n"
    "            if (done == 0u) {\n"
    "                if (fval < 0.0f) { r_lo = r_eval; fa = fval; has_a = true; }\n"
    "                else { r_hi = r_eval; fb = fval; has_b = true; }\n"
    "                float r_next;\n"
    "                if (has_a && !has_b) {\n"
    "                    r_next = 0.5f * (r_eval + r_hi);\n"
    "                    if (r_hi - r_eval < 1e-5f && r_hi < r_max_nat - 2e-6f) {\n"
    "                        r_hi = r_max_nat - 1e-6f;\n"
    "                        r_next = 0.5f * (r_eval + r_hi);\n"
    "                    }\n"
    "                } else if (!has_a && has_b) {\n"
    "                    r_next = 0.5f * (r_lo + r_eval);\n"
    "                    if (r_eval - r_lo < 1e-5f && r_lo > r_min_nat + 2e-4f) {\n"
    "                        r_lo = r_min_nat + 1e-4f;\n"
    "                        r_next = 0.5f * (r_lo + r_eval);\n"
    "                    }\n"
    "                } else {\n"
    "                    float mid = 0.5f * (r_lo + r_hi);\n"
    "                    r_next = mid;\n"
    "                    if (have_prev && fabs(fval - f_prev) > 1e-10f) {\n"
    "                        float sec = r_eval - fval * (r_eval - r_prev) / (fval - f_prev);\n"
    "                        float mgn = 0.05f * (r_hi - r_lo);\n"
    "                        if (sec > r_lo + mgn && sec < r_hi - mgn) r_next = sec;\n"
    "                    } else if (fabs(fb - fa) > 1e-10f) {\n"
    "                        float rf = (r_lo * fb - r_hi * fa) / (fb - fa);\n"
    "                        float mgn = 0.05f * (r_hi - r_lo);\n"
    "                        if (rf > r_lo + mgn && rf < r_hi - mgn) r_next = rf;\n"
    "                    }\n"
    "                }\n"
    "                r_prev = r_eval; f_prev = fval; have_prev = true;\n"
    "                r_cur = r_next;\n"
    "                s_ge[1] = r_cur;\n"
    "                if (!fixed_it && fabs(r_hi - r_lo) <= 1e-7f) done = 1u;\n"
    "            }\n"
    "            s_ctrl[1] = done;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        final_r = s_ge[2]; final_w = s_ge[3]; final_k = s_ge[4];\n"
    "        final_ge = s_ge[5]; final_l1 = last_l1; it_used_out = s_ctrl[0];\n"
    "        if (s_ctrl[1] != 0u) break;\n"
    "    }\n"
    "\n"
    "    if (!isfinite(final_k) || !isfinite(final_r) || !isfinite(final_w) ||\n"
    "        !isfinite(final_ge) || !isfinite(final_l1)) {\n"
    "        if (tid == 0u) st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        float shift = a_min < 0.0f ? -a_min : 0.0f;\n"
    "        df2 cum_s = {0.0f, 0.0f}, num_g = {0.0f, 0.0f};\n"
    "        for (uint i = 0u; i < na; i++) {\n"
    "            float p_i = s_tmp0[i];\n"
    "            float xi = s_a[i] + shift;\n"
    "            df2 next_s = df_add(cum_s, df_two_prod(p_i, xi));\n"
    "            num_g = df_add(num_g, df_mul(df_make(p_i), df_add(cum_s, next_s)));\n"
    "            cum_s = next_s;\n"
    "        }\n"
    "        float cs = cum_s.hi + cum_s.lo;\n"
    "        float gini = cs > 1e-18f ? 1.0f - (num_g.hi + num_g.lo) / cs : 0.0f;\n"
    "        if (gini < 0.0f) gini = 0.0f; if (gini > 1.0f) gini = 1.0f;\n"
    "        final_gini = gini;\n"
    "        eq_out[b * 4u]      = final_r;\n"
    "        eq_out[b * 4u + 1u] = final_w;\n"
    "        eq_out[b * 4u + 2u] = final_k;\n"
    "        eq_out[b * 4u + 3u] = final_gini;\n"
    "        if ((p.mask & 16u) != 0u) {\n"
    "            resid_out[b * 2u]      = final_ge;\n"
    "            resid_out[b * 2u + 1u] = final_l1;\n"
    "        }\n"
    "        st_max_it(st, it_used_out);\n"
    "        st_max_aux_f(st, final_gini);\n"
    "        st_add_total_f(st, final_k);\n"
    "    }\n"
    "    for (uint idx = tid; idx < nza; idx += 256u) {\n"
    "        g_out[b * nza + idx] = s_buf0[idx];\n"
    "        if (eq_mode && (p.mask & 4u) != 0u) c_out[b * nza + idx] = d_cw[idx];\n"
    "        if (eq_mode && (p.mask & 8u) != 0u) ap_out[b * nza + idx] = d_ap[idx];\n"
    "    }\n"
    "}\n"
    "\n"
    "// General device-scratch Aiyagari kernel (na > 512 || nz > 8, TG = 128).\n"
    "kernel void k_aiy_gen(device const float *a_grid [[buffer(0)]],\n"
    "                      device const float *z_grid [[buffer(1)]],\n"
    "                      device const float *pi [[buffer(2)]],\n"
    "                      device const float *ep [[buffer(3)]],\n"
    "                      device const float *ap_in [[buffer(4)]],\n"
    "                      device float *g_out [[buffer(5)]],\n"
    "                      device float *c_out [[buffer(6)]],\n"
    "                      device float *ap_out [[buffer(7)]],\n"
    "                      device float *eq_out [[buffer(8)]],\n"
    "                      device float *resid_out [[buffer(9)]],\n"
    "                      device float *scratch [[buffer(10)]],\n"
    "                      device EconStat *st [[buffer(11)]],\n"
    "                      constant EconAiyP &p [[buffer(12)]],\n"
    "                      uint tg_id [[threadgroup_position_in_grid]],\n"
    "                      uint tid [[thread_position_in_threadgroup]],\n"
    "                      uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                      uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint b = p.b_start + tg_id;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint na = p.na, nz = p.nz, nza = nz * na;\n"
    "    bool eq_mode = (p.mode == 0u);\n"
    "    bool shared_mk = (p.mask & 1u) != 0u;\n"
    "    bool fixed_it = (p.mask & 2u) != 0u;\n"
    "    uint z_base = shared_mk ? 0u : b * nz;\n"
    "    uint pi_base = shared_mk ? 0u : b * nz * nz;\n"
    "    float a_min = a_grid[0], a_max = a_grid[na - 1u];\n"
    "    // Scratch per econ: [g_cur, h_buf, c_cur, c_nxt, mu_b, ap_cur, whi, jlo(u32), aend(na), cend(na)]\n"
    "    size_t sc_stride = (size_t)8u * nza + (size_t)2u * na;\n"
    "    device float *g_cur = scratch + (size_t)tg_id * sc_stride;\n"
    "    device float *h_buf = g_cur + nza;\n"
    "    device float *c_cur = h_buf + nza;\n"
    "    device float *c_nxt = c_cur + nza;\n"
    "    device float *mu_b  = c_nxt + nza;\n"
    "    device float *ap_c  = mu_b + nza;\n"
    "    device float *whi   = ap_c + nza;\n"
    "    device uint  *jlo   = (device uint *)(whi + nza);\n"
    "    device float *aend  = (device float *)(jlo + nza);\n"
    "    device float *cend  = aend + na;\n"
    "    threadgroup float s_statz[32], s_red[8], s_ge[8];\n"
    "    threadgroup uint s_ctrl[4];\n"
    "    threadgroup atomic_uint tg_bad;\n"
    "    if (tid == 0u) {\n"
    "        atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
    "        float stz[32], tmp[32];\n"
    "        for (uint z = 0u; z < nz; z++) stz[z] = 1.0f / float(nz);\n"
    "        for (uint it = 0u; it < 300u; it++) {\n"
    "            float sm = 0.0f, df = 0.0f;\n"
    "            for (uint zp = 0u; zp < nz; zp++) {\n"
    "                float acc = 0.0f;\n"
    "                for (uint z = 0u; z < nz; z++) acc += stz[z] * pi[pi_base + z * nz + zp];\n"
    "                if (acc < 0.0f) acc = 0.0f; tmp[zp] = acc; sm += acc;\n"
    "            }\n"
    "            float inv_s = sm > 0.0f ? 1.0f / sm : (1.0f / float(nz));\n"
    "            for (uint z = 0u; z < nz; z++) { float nv = tmp[z] * inv_s; df += fabs(nv - stz[z]); stz[z] = nv; }\n"
    "            if (df < 1e-7f) break;\n"
    "        }\n"
    "        float agg_L = 0.0f;\n"
    "        for (uint z = 0u; z < nz; z++) { s_statz[z] = stz[z]; if (eq_mode) agg_L += stz[z] * z_grid[z_base + z]; }\n"
    "        s_ge[0] = agg_L;\n"
    "        if (eq_mode && (!isfinite(agg_L) || !(agg_L > 0.0f))) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) { if (tid == 0u) st_set(st, ST_RANGE); return; }\n"
    "    float beta = eq_mode ? ep[b * 5u] : 0.96f, gamma = eq_mode ? ep[b * 5u + 1u] : 2.0f;\n"
    "    float alpha = eq_mode ? ep[b * 5u + 2u] : 0.36f, delta = eq_mode ? ep[b * 5u + 3u] : 0.08f;\n"
    "    float tfp = eq_mode ? ep[b * 5u + 4u] : 1.0f, inv_g = 1.0f / gamma;\n"
    "    if (eq_mode && (!isfinite(inv_g) || !(inv_g > 0.0f))) {\n"
    "        if (tid == 0u) st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "    float r_lo = 0.0f, r_hi = 0.0f, fa = 0.0f, fb = 0.0f, r_cur = 0.0f, r_prev = 0.0f, f_prev = 0.0f;\n"
    "    bool has_a = false, has_b = false, have_prev = false;\n"
    "    float r_max_nat = (1.0f / beta) - 1.0f, r_min_nat = -delta + 1e-4f;\n"
    "    if (eq_mode && tid == 0u) {\n"
    "        if (p.r_lo != 0.0f || p.r_hi != 0.0f) { r_lo = p.r_lo; r_hi = p.r_hi; }\n"
    "        else { r_hi = r_max_nat - 1e-4f; r_lo = -0.04f; if (r_lo < r_min_nat + 2e-3f) r_lo = r_min_nat + 2e-3f; if (r_lo >= r_hi) r_lo = r_min_nat + 0.25f * (r_hi - r_min_nat); }\n"
    "        r_cur = 0.5f * (r_lo + r_hi); s_ge[1] = r_cur;\n"
    "    }\n"
    "    uint n_outer = eq_mode ? p.max_ge : 1u;\n"
    "    bool warm_egm = false, warm_g = false;\n"
    "    uint it_used_out = 0u;\n"
    "    float final_r = 0.0f, final_w = 0.0f, final_k = 0.0f, final_ge = 0.0f, final_l1 = 0.0f;\n"
    "    for (uint git = 0u; git < n_outer; git++) {\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        float r_eval = 0.0f, wage = 0.0f, kd = 0.0f;\n"
    "        if (eq_mode) {\n"
    "            r_eval = s_ge[1];\n"
    "            if (r_eval <= r_min_nat) r_eval = r_min_nat;\n"
    "            if (r_eval >= r_max_nat - 1e-6f) r_eval = r_max_nat - 1e-6f;\n"
    "            float kl = pow((alpha * tfp) / (r_eval + delta), 1.0f / (1.0f - alpha));\n"
    "            kd = s_ge[0] * kl; wage = (1.0f - alpha) * tfp * pow(kl, alpha);\n"
    "            float R = 1.0f + r_eval, bR = beta * R;\n"
    "            if (!isfinite(kd) || !isfinite(wage) || !(wage > 0.0f) ||\n"
    "                !isfinite(R) || !(R > 0.0f) || !isfinite(bR) || !(bR > 0.0f)) {\n"
    "                if (tid == 0u) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "            }\n"
    "            if (tid < nz) {\n"
    "                float yz = wage * z_grid[z_base + tid];\n"
    "                float m0 = r_eval * a_min + yz;\n"
    "                float m1 = R * a_max + yz - a_min;\n"
    "                if (!isfinite(yz) || !isfinite(m0) || !(m0 > 0.0f) || !isfinite(m1)) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) { if (tid == 0u) st_set(st, ST_RANGE); return; }\n"
    "            if (!warm_egm) {\n"
    "                for (uint idx = tid; idx < nza; idx += 128u) {\n"
    "                    uint iz = idx / na, i = idx - iz * na; float y = wage * z_grid[z_base + iz];\n"
    "                    float avail = R * a_grid[i] + y - a_min;\n"
    "                    float c0 = 0.05f * R * (a_grid[i] - a_min) + 0.5f * (r_eval * a_min + y);\n"
    "                    if (c0 > avail) c0 = avail; if (c0 < 1e-6f) c0 = 1e-6f; c_cur[idx] = c0;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            for (uint eit = 0u; eit < p.max_egm; eit++) {\n"
    "                for (uint idx = tid; idx < nza; idx += 128u) {\n"
    "                    float mu = crra_mu(c_cur[idx], gamma);\n"
    "                    if (!isfinite(mu) || !(mu > 0.0f)) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "                    mu_b[idx] = mu;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) { if (tid == 0u) st_set(st, ST_RANGE); return; }\n"
    "                float max_rel = 0.0f;\n"
    "                for (uint iz = 0u; iz < nz; iz++) {\n"
    "                    float y = wage * z_grid[z_base + iz];\n"
    "                    for (uint j = tid; j < na; j += 128u) {\n"
    "                        float acc = 0.0f;\n"
    "                        for (uint zp = 0u; zp < nz; zp++) acc += pi[pi_base + iz * nz + zp] * mu_b[zp * na + j];\n"
    "                        float ce = crra_inv_mu(bR * acc, gamma, inv_g);\n"
    "                        float ae = (ce + a_grid[j] - y) / R;\n"
    "                        if (!isfinite(ce) || !(ce > 0.0f) || !isfinite(ae)) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "                        cend[j] = ce; aend[j] = ae;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) { if (tid == 0u) st_set(st, ST_RANGE); return; }\n"
    "                    if (tid == 0u) {\n"
    "                        for (uint j = 1u; j < na; j++) {\n"
    "                            if (aend[j] <= aend[j - 1u]) aend[j] = aend[j - 1u] + 1e-7f * (fabs(aend[j - 1u]) + 1.0f);\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                    float a0e = aend[0], a1e = aend[na - 1u];\n"
    "                    for (uint i = tid; i < na; i += 128u) {\n"
    "                        float ai = a_grid[i], ci;\n"
    "                        if (ai <= a0e) ci = R * ai + y - a_min;\n"
    "                        else if (ai >= a1e) ci = R * ai + y - a_max;\n"
    "                        else {\n"
    "                            uint lo = 0u, hi = na - 2u;\n"
    "                            while (lo < hi) { uint md = (lo + hi + 1u) >> 1; if (aend[md] <= ai) lo = md; else hi = md - 1u; }\n"
    "                            float den = aend[lo + 1u] - aend[lo]; float t = den > 0.0f ? (ai - aend[lo]) / den : 0.0f;\n"
    "                            if (t < 0.0f) t = 0.0f; if (t > 1.0f) t = 1.0f; ci = (1.0f - t) * cend[lo] + t * cend[lo + 1u];\n"
    "                        }\n"
    "                        float c_hi = R * ai + y - a_min, c_lo = R * ai + y - a_max;\n"
    "                        if (c_lo < 1e-12f) c_lo = 1e-12f; if (ci > c_hi) ci = c_hi; if (ci < c_lo) ci = c_lo;\n"
    "                        if (!isfinite(ci) || !(ci > 0.0f)) atomic_fetch_or_explicit(&tg_bad, ST_RANGE, memory_order_relaxed);\n"
    "                        float co = c_cur[iz * na + i]; float rel = fabs(ci - co) / (1.0f + fabs(co));\n"
    "                        if (rel > max_rel) max_rel = rel; c_nxt[iz * na + i] = ci;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) { if (tid == 0u) st_set(st, ST_RANGE); return; }\n"
    "                }\n"
    "                for (uint idx = tid; idx < nza; idx += 128u) c_cur[idx] = c_nxt[idx];\n"
    "                float sg_mx = simd_max(max_rel); if (sid == 0u) s_red[sg_id] = sg_mx;\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                if (fmax(fmax(s_red[0], s_red[1]), fmax(s_red[2], s_red[3])) <= p.tol_egm) break;\n"
    "            }\n"
    "            warm_egm = true;\n"
    "            for (uint idx = tid; idx < nza; idx += 128u) {\n"
    "                uint iz = idx / na, i = idx - iz * na;\n"
    "                float ap = R * a_grid[i] + wage * z_grid[z_base + iz] - c_cur[idx];\n"
    "                if (ap < a_min) ap = a_min; if (ap > a_max) ap = a_max; ap_c[idx] = ap;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        for (uint idx = tid; idx < nza; idx += 128u) {\n"
    "            float ap = eq_mode ? ap_c[idx] : ap_in[b * nza + idx];\n"
    "            uint lo = 0u; float wh = 0.0f;\n"
    "            if (ap <= a_min) { lo = 0u; wh = 0.0f; }\n"
    "            else if (ap >= a_max) { lo = na - 2u; wh = 1.0f; }\n"
    "            else {\n"
    "                uint hi = na - 2u;\n"
    "                while (lo < hi) { uint md = (lo + hi + 1u) >> 1; if (a_grid[md] <= ap) lo = md; else hi = md - 1u; }\n"
    "                float den = a_grid[lo + 1u] - a_grid[lo]; wh = den > 0.0f ? (ap - a_grid[lo]) / den : 0.0f;\n"
    "                if (wh < 0.0f) wh = 0.0f; if (wh > 1.0f) wh = 1.0f;\n"
    "            }\n"
    "            jlo[idx] = lo; whi[idx] = wh;\n"
    "            if (!warm_g) g_cur[idx] = s_statz[idx / na] / float(na);\n"
    "        }\n"
    "        warm_g = true;\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        uint dit_used = 0u; float last_l1 = 0.0f;\n"
    "        for (uint dit = 0u; dit < p.max_dist; dit++) {\n"
    "            dit_used = dit + 1u;\n"
    "            for (uint idx = tid; idx < nza; idx += 128u) h_buf[idx] = 0.0f;\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            // One thread per shock pushes deterministically without atomics\n"
    "            if (tid < nz) {\n"
    "                uint base = tid * na;\n"
    "                for (uint i = 0u; i < na; i++) {\n"
    "                    float m = g_cur[base + i];\n"
    "                    if (m != 0.0f) {\n"
    "                        uint j = jlo[base + i]; float wh = whi[base + i];\n"
    "                        h_buf[base + j] += m * (1.0f - wh);\n"
    "                        h_buf[base + j + 1u] += m * wh;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            float l1_loc = 0.0f, sm_loc = 0.0f;\n"
    "            for (uint idx = tid; idx < nza; idx += 128u) {\n"
    "                uint zp = idx / na, j = idx - zp * na;\n"
    "                float acc = 0.0f;\n"
    "                for (uint iz = 0u; iz < nz; iz++) acc += h_buf[iz * na + j] * pi[pi_base + iz * nz + zp];\n"
    "                if (acc < 0.0f) acc = 0.0f;\n"
    "                l1_loc += fabs(acc - g_cur[idx]); g_cur[idx] = acc; sm_loc += acc;\n"
    "            }\n"
    "            float sg_l1 = simd_sum(l1_loc), sg_sm = simd_sum(sm_loc);\n"
    "            if (sid == 0u) { s_red[sg_id] = sg_l1; s_red[4u + sg_id] = sg_sm; }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            float l1_all = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n"
    "            float sm_all = s_red[4] + s_red[5] + s_red[6] + s_red[7];\n"
    "            if (sm_all > 0.0f) { float inv_s = 1.0f / sm_all; for (uint idx = tid; idx < nza; idx += 128u) g_cur[idx] *= inv_s; }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            last_l1 = l1_all;\n"
    "            if (!(fixed_it && !eq_mode) && l1_all <= p.tol_dist) break;\n"
    "        }\n"
    "        df2 ks_loc = {0.0f, 0.0f};\n"
    "        for (uint i = tid; i < na; i += 128u) {\n"
    "            float pi_m = 0.0f; for (uint iz = 0u; iz < nz; iz++) pi_m += g_cur[iz * na + i];\n"
    "            aend[i] = pi_m; ks_loc = df_add(ks_loc, df_two_prod(pi_m, a_grid[i]));\n"
    "        }\n"
    "        float ks_sg = simd_sum(ks_loc.hi) + simd_sum(ks_loc.lo);\n"
    "        if (sid == 0u) s_red[sg_id] = ks_sg;\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        float k_sup = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n"
    "        if (!eq_mode) { it_used_out = dit_used; final_k = k_sup; final_l1 = last_l1; break; }\n"
    "        if (tid == 0u) {\n"
    "            float fval = k_sup - kd, ge_rel = fabs(fval) / (1.0f + fabs(kd));\n"
    "            s_ge[2] = r_eval; s_ge[3] = wage; s_ge[4] = k_sup; s_ge[5] = ge_rel;\n"
    "            s_ctrl[0] = git + 1u;\n"
    "            uint done = (!fixed_it && ge_rel <= p.tol_ge) ? 1u : 0u;\n"
    "            if (done == 0u) {\n"
    "                if (fval < 0.0f) { r_lo = r_eval; fa = fval; has_a = true; }\n"
    "                else { r_hi = r_eval; fb = fval; has_b = true; }\n"
    "                float r_next = 0.5f * (r_lo + r_hi);\n"
    "                if (has_a && !has_b) { r_next = 0.5f * (r_eval + r_hi); if (r_hi - r_eval < 1e-5f && r_hi < r_max_nat - 2e-6f) { r_hi = r_max_nat - 1e-6f; r_next = 0.5f * (r_eval + r_hi); } }\n"
    "                else if (!has_a && has_b) { r_next = 0.5f * (r_lo + r_eval); if (r_eval - r_lo < 1e-5f && r_lo > r_min_nat + 2e-4f) { r_lo = r_min_nat + 1e-4f; r_next = 0.5f * (r_lo + r_eval); } }\n"
    "                else if (have_prev && fabs(fval - f_prev) > 1e-10f) { float sec = r_eval - fval * (r_eval - r_prev) / (fval - f_prev); float mgn = 0.05f * (r_hi - r_lo); if (sec > r_lo + mgn && sec < r_hi - mgn) r_next = sec; }\n"
    "                else if (fabs(fb - fa) > 1e-10f) { float rf = (r_lo * fb - r_hi * fa) / (fb - fa); float mgn = 0.05f * (r_hi - r_lo); if (rf > r_lo + mgn && rf < r_hi - mgn) r_next = rf; }\n"
    "                r_prev = r_eval; f_prev = fval; have_prev = true; r_cur = r_next; s_ge[1] = r_cur;\n"
    "                if (!fixed_it && fabs(r_hi - r_lo) <= 1e-7f) done = 1u;\n"
    "            }\n"
    "            s_ctrl[1] = done;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        final_r = s_ge[2]; final_w = s_ge[3]; final_k = s_ge[4]; final_ge = s_ge[5]; final_l1 = last_l1; it_used_out = s_ctrl[0];\n"
    "        if (s_ctrl[1] != 0u) break;\n"
    "    }\n"
    "    if (!isfinite(final_k) || !isfinite(final_r) || !isfinite(final_w) ||\n"
    "        !isfinite(final_ge) || !isfinite(final_l1)) {\n"
    "        if (tid == 0u) st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        float shift = a_min < 0.0f ? -a_min : 0.0f;\n"
    "        df2 cum_s = {0.0f, 0.0f}, num_g = {0.0f, 0.0f};\n"
    "        for (uint i = 0u; i < na; i++) {\n"
    "            float p_i = aend[i], xi = a_grid[i] + shift;\n"
    "            df2 next_s = df_add(cum_s, df_two_prod(p_i, xi));\n"
    "            num_g = df_add(num_g, df_mul(df_make(p_i), df_add(cum_s, next_s)));\n"
    "            cum_s = next_s;\n"
    "        }\n"
    "        float cs = cum_s.hi + cum_s.lo;\n"
    "        float gini = cs > 1e-18f ? 1.0f - (num_g.hi + num_g.lo) / cs : 0.0f;\n"
    "        if (gini < 0.0f) gini = 0.0f; if (gini > 1.0f) gini = 1.0f;\n"
    "        eq_out[b * 4u] = final_r; eq_out[b * 4u + 1u] = final_w; eq_out[b * 4u + 2u] = final_k; eq_out[b * 4u + 3u] = gini;\n"
    "        if ((p.mask & 16u) != 0u) { resid_out[b * 2u] = final_ge; resid_out[b * 2u + 1u] = final_l1; }\n"
    "        st_max_it(st, it_used_out); st_max_aux_f(st, gini); st_add_total_f(st, final_k);\n"
    "    }\n"
    "    for (uint idx = tid; idx < nza; idx += 128u) {\n"
    "        g_out[b * nza + idx] = g_cur[idx];\n"
    "        if (eq_mode && (p.mask & 4u) != 0u) c_out[b * nza + idx] = c_cur[idx];\n"
    "        if (eq_mode && (p.mask & 8u) != 0u) ap_out[b * nza + idx] = ap_c[idx];\n"
    "    }\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Pillar 4: Linear Rational-Expectations DSGE Klein QZ Generalized Schur\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void k_dsge_val(device const float *a_in [[buffer(0)]],\n"
    "                       device const float *b_in [[buffer(1)]],\n"
    "                       device const float *c_in [[buffer(2)]],\n"
    "                       device EconStat *st [[buffer(3)]],\n"
    "                       constant EconDsgeP &p [[buffer(4)]],\n"
    "                       uint gid [[thread_position_in_grid]],\n"
    "                       uint gsz [[threads_per_grid]]) {\n"
    "    uint flags = 0u;\n"
    "    uint span = p.b_end - p.b_start;\n"
    "    uint n2 = p.N * p.N, nns = p.N * p.ns;\n"
    "    uint tot_ab = span * n2, base_ab = p.b_start * n2;\n"
    "    for (uint i = gid; i < tot_ab; i += gsz) {\n"
    "        if (!isfinite(a_in[base_ab + i]) || !isfinite(b_in[base_ab + i])) {\n"
    "            flags |= ST_NONFIN;\n"
    "        }\n"
    "    }\n"
    "    uint tot_c = span * nns, base_c = p.b_start * nns;\n"
    "    for (uint i = gid; i < tot_c; i += gsz) {\n"
    "        if (!isfinite(c_in[base_c + i])) flags |= ST_NONFIN;\n"
    "    }\n"
    "    if (flags != 0u) st_set(st, flags);\n"
    "}\n"
    "\n"
    "inline float f_hypot(float a, float b) {\n"
    "    float aa = fabs(a), bb = fabs(b), m = fmax(aa, bb);\n"
    "    if (m == 0.0f) return 0.0f;\n"
    "    float ra = aa / m, rb = bb / m;\n"
    "    return m * sqrt(ra * ra + rb * rb);\n"
    "}\n"
    "\n"
    "inline df2 df_bcast0(df2 v) {\n"
    "    return {simd_broadcast(v.hi, 0u), simd_broadcast(v.lo, 0u)};\n"
    "}\n"
    "\n"
    "inline void givens_df2(df2 a, df2 b, thread df2 &c_out, thread df2 &s_out) {\n"
    "    if (b.hi == 0.0f && b.lo == 0.0f) { c_out = {1.0f, 0.0f}; s_out = {0.0f, 0.0f}; return; }\n"
    "    df2 r = df_hypot(a, b);\n"
    "    c_out = df_div(a, r);\n"
    "    s_out = df_div(b, r);\n"
    "}\n"
    "\n"
    "inline void rot_rows_sg_tg(threadgroup df2 *M, uint ld, uint r1, uint r2,\n"
    "                           uint cbeg, uint ncols, df2 c, df2 s, uint sid) {\n"
    "    if (sid >= cbeg && sid < ncols) {\n"
    "        df2 v1 = M[r1 * ld + sid], v2 = M[r2 * ld + sid];\n"
    "        M[r1 * ld + sid] = df_add(df_mul(c, v1), df_mul(s, v2));\n"
    "        M[r2 * ld + sid] = df_sub(df_mul(c, v2), df_mul(s, v1));\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "inline void rot_cols_sg_tg(threadgroup df2 *M, uint ld, uint c1, uint c2,\n"
    "                           uint nrows, df2 c, df2 s, uint sid) {\n"
    "    if (sid < nrows) {\n"
    "        df2 v1 = M[sid * ld + c1], v2 = M[sid * ld + c2];\n"
    "        M[sid * ld + c1] = df_add(df_mul(c, v1), df_mul(s, v2));\n"
    "        M[sid * ld + c2] = df_sub(df_mul(c, v2), df_mul(s, v1));\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "inline void rot_rows_sg_dev(device df2 *M, uint ld, uint r1, uint r2,\n"
    "                            uint cbeg, uint ncols, df2 c, df2 s, uint sid) {\n"
    "    if (sid >= cbeg && sid < ncols) {\n"
    "        df2 v1 = M[r1 * ld + sid], v2 = M[r2 * ld + sid];\n"
    "        M[r1 * ld + sid] = df_add(df_mul(c, v1), df_mul(s, v2));\n"
    "        M[r2 * ld + sid] = df_sub(df_mul(c, v2), df_mul(s, v1));\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_device);\n"
    "}\n"
    "\n"
    "inline bool solve_small_df2(thread df2 *M, thread df2 *rhs, uint dim) {\n"
    "    uint cp[8];\n"
    "    for (uint i = 0u; i < dim; i++) cp[i] = i;\n"
    "    for (uint k = 0u; k < dim; k++) {\n"
    "        uint pr = k, pc = k; float mx = 0.0f;\n"
    "        for (uint r = k; r < dim; r++) {\n"
    "            for (uint c = k; c < dim; c++) {\n"
    "                float av = fabs(M[r * dim + c].hi);\n"
    "                if (av > mx) { mx = av; pr = r; pc = c; }\n"
    "            }\n"
    "        }\n"
    "        if (mx < 1e-13f) return false;\n"
    "        if (pr != k) {\n"
    "            for (uint c = k; c < dim; c++) { df2 t = M[k * dim + c]; M[k * dim + c] = M[pr * dim + c]; M[pr * dim + c] = t; }\n"
    "            df2 tr = rhs[k]; rhs[k] = rhs[pr]; rhs[pr] = tr;\n"
    "        }\n"
    "        if (pc != k) {\n"
    "            for (uint r = 0u; r < dim; r++) { df2 t = M[r * dim + k]; M[r * dim + k] = M[r * dim + pc]; M[r * dim + pc] = t; }\n"
    "            uint tp = cp[k]; cp[k] = cp[pc]; cp[pc] = tp;\n"
    "        }\n"
    "        df2 piv = M[k * dim + k];\n"
    "        for (uint r = k + 1u; r < dim; r++) {\n"
    "            df2 f = df_div(M[r * dim + k], piv);\n"
    "            M[r * dim + k] = {0.0f, 0.0f};\n"
    "            for (uint c = k + 1u; c < dim; c++) M[r * dim + c] = df_sub(M[r * dim + c], df_mul(f, M[k * dim + c]));\n"
    "            rhs[r] = df_sub(rhs[r], df_mul(f, rhs[k]));\n"
    "        }\n"
    "    }\n"
    "    df2 sol[8];\n"
    "    for (int k = int(dim) - 1; k >= 0; k--) {\n"
    "        df2 s = rhs[k];\n"
    "        for (uint c = uint(k) + 1u; c < dim; c++) s = df_sub(s, df_mul(M[uint(k) * dim + c], sol[c]));\n"
    "        sol[k] = df_div(s, M[uint(k) * dim + uint(k)]);\n"
    "    }\n"
    "    for (uint i = 0u; i < dim; i++) rhs[cp[i]] = sol[i];\n"
    "    return true;\n"
    "}\n"
    "\n"
    "inline bool qz_try_split_2x2_sg(threadgroup df2 *S, threadgroup df2 *T,\n"
    "                                threadgroup df2 *Z, device df2 *Cr,\n"
    "                                uint N, uint ns, uint k, float eps_s, uint sid) {\n"
    "    df2 cr = {1.0f, 0.0f}, sr = {0.0f, 0.0f};\n"
    "    uint do_split = 0u;\n"
    "    if (sid == 0u) {\n"
    "        df2 s11 = S[k * N + k], s12 = S[k * N + k + 1u], s22 = S[(k + 1u) * N + k + 1u];\n"
    "        df2 t11 = T[k * N + k], t12 = T[k * N + k + 1u], t21 = T[(k + 1u) * N + k], t22 = T[(k + 1u) * N + k + 1u];\n"
    "        if (fabs(s11.hi) > eps_s && fabs(s22.hi) > eps_s) {\n"
    "            df2 qa = df_mul(s11, s22);\n"
    "            df2 qb = df_neg(df_sub(df_add(df_mul(t11, s22), df_mul(t22, s11)), df_mul(t21, s12)));\n"
    "            df2 qc = df_sub(df_mul(t11, t22), df_mul(t12, t21));\n"
    "            df2 disc = df_sub(df_mul(qb, qb), df_mul(df_make(4.0f), df_mul(qa, qc)));\n"
    "            if (disc.hi >= 0.0f) {\n"
    "                df2 sq = df_sqrt(disc);\n"
    "                df2 num = (qb.hi >= 0.0f) ? df_sub(df_neg(qb), sq) : df_add(df_neg(qb), sq);\n"
    "                df2 lam = df_div(num, df_mul(df_make(2.0f), qa));\n"
    "                df2 m11 = df_sub(t11, df_mul(lam, s11)), m12 = df_sub(t12, df_mul(lam, s12));\n"
    "                df2 m21 = t21, m22 = df_sub(t22, df_mul(lam, s22));\n"
    "                float r1n = f_hypot(m11.hi, m12.hi), r2n = f_hypot(m21.hi, m22.hi);\n"
    "                df2 vx = (r1n >= r2n) ? df_neg(m12) : df_neg(m22);\n"
    "                df2 vy = (r1n >= r2n) ? m11 : m21;\n"
    "                if (vx.hi == 0.0f && vy.hi == 0.0f) { vx = {1.0f, 0.0f}; vy = {0.0f, 0.0f}; }\n"
    "                givens_df2(vx, vy, cr, sr);\n"
    "                do_split = 1u;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    do_split = simd_broadcast(do_split, 0u);\n"
    "    if (do_split == 0u) return false;\n"
    "    cr = df_bcast0(cr); sr = df_bcast0(sr);\n"
    "    rot_cols_sg_tg(S, N, k, k + 1u, k + 2u, cr, sr, sid);\n"
    "    rot_cols_sg_tg(T, N, k, k + 1u, k + 2u, cr, sr, sid);\n"
    "    rot_cols_sg_tg(Z, N, k, k + 1u, N, cr, sr, sid);\n"
    "    df2 cl = {1.0f, 0.0f}, sl = {0.0f, 0.0f};\n"
    "    if (sid == 0u) {\n"
    "        float sn = f_hypot(S[k * N + k].hi, S[(k + 1u) * N + k].hi);\n"
    "        float tn = f_hypot(T[k * N + k].hi, T[(k + 1u) * N + k].hi);\n"
    "        if (sn >= tn) givens_df2(S[k * N + k], S[(k + 1u) * N + k], cl, sl);\n"
    "        else givens_df2(T[k * N + k], T[(k + 1u) * N + k], cl, sl);\n"
    "    }\n"
    "    cl = df_bcast0(cl); sl = df_bcast0(sl);\n"
    "    rot_rows_sg_tg(S, N, k, k + 1u, k, N, cl, sl, sid);\n"
    "    rot_rows_sg_tg(T, N, k, k + 1u, k, N, cl, sl, sid);\n"
    "    rot_rows_sg_dev(Cr, ns, k, k + 1u, 0u, ns, cl, sl, sid);\n"
    "    if (sid == 0u) { S[(k + 1u) * N + k] = {0.0f, 0.0f}; T[(k + 1u) * N + k] = {0.0f, 0.0f}; }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return true;\n"
    "}\n"
    "\n"
    "inline void retri_s_2x2_sg(threadgroup df2 *S, threadgroup df2 *T,\n"
    "                           threadgroup df2 *Z, uint N, uint k, uint sid) {\n"
    "    df2 c = {1.0f, 0.0f}, s = {0.0f, 0.0f};\n"
    "    uint do_rot = 0u;\n"
    "    if (sid == 0u) {\n"
    "        df2 a = S[(k + 1u) * N + k], b = S[(k + 1u) * N + k + 1u];\n"
    "        if (a.hi != 0.0f || a.lo != 0.0f) { givens_df2(b, a, c, s); s = df_neg(s); do_rot = 1u; }\n"
    "    }\n"
    "    do_rot = simd_broadcast(do_rot, 0u);\n"
    "    if (do_rot == 0u) return;\n"
    "    c = df_bcast0(c); s = df_bcast0(s);\n"
    "    rot_cols_sg_tg(S, N, k, k + 1u, k + 2u, c, s, sid);\n"
    "    rot_cols_sg_tg(T, N, k, k + 1u, k + 2u, c, s, sid);\n"
    "    rot_cols_sg_tg(Z, N, k, k + 1u, N, c, s, sid);\n"
    "    if (sid == 0u) S[(k + 1u) * N + k] = {0.0f, 0.0f};\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "inline void qz_swap_blocks_sg(threadgroup df2 *S, threadgroup df2 *T,\n"
    "                              threadgroup df2 *Z, device df2 *Cr,\n"
    "                              threadgroup df2 *Qm, threadgroup df2 *Zm,\n"
    "                              uint N, uint ns, uint k, uint p1, uint p2, uint sid) {\n"
    "    if (p1 == 1u && p2 == 1u) {\n"
    "        df2 cr = {1.0f, 0.0f}, sr = {0.0f, 0.0f};\n"
    "        if (sid == 0u) {\n"
    "            df2 s11 = S[k * N + k], s12 = S[k * N + k + 1u], s22 = S[(k + 1u) * N + k + 1u];\n"
    "            df2 t11 = T[k * N + k], t12 = T[k * N + k + 1u], t22 = T[(k + 1u) * N + k + 1u];\n"
    "            df2 vx = df_neg(df_sub(df_mul(s22, t12), df_mul(t22, s12)));\n"
    "            df2 vy = df_sub(df_mul(s22, t11), df_mul(t22, s11));\n"
    "            if (vx.hi == 0.0f && vy.hi == 0.0f) { vx = {1.0f, 0.0f}; vy = {0.0f, 0.0f}; }\n"
    "            givens_df2(vx, vy, cr, sr);\n"
    "        }\n"
    "        cr = df_bcast0(cr); sr = df_bcast0(sr);\n"
    "        rot_cols_sg_tg(S, N, k, k + 1u, k + 2u, cr, sr, sid);\n"
    "        rot_cols_sg_tg(T, N, k, k + 1u, k + 2u, cr, sr, sid);\n"
    "        rot_cols_sg_tg(Z, N, k, k + 1u, N, cr, sr, sid);\n"
    "        df2 cl = {1.0f, 0.0f}, sl = {0.0f, 0.0f};\n"
    "        if (sid == 0u) {\n"
    "            float sn = f_hypot(S[k * N + k].hi, S[(k + 1u) * N + k].hi);\n"
    "            float tn = f_hypot(T[k * N + k].hi, T[(k + 1u) * N + k].hi);\n"
    "            if (sn >= tn) givens_df2(S[k * N + k], S[(k + 1u) * N + k], cl, sl);\n"
    "            else givens_df2(T[k * N + k], T[(k + 1u) * N + k], cl, sl);\n"
    "        }\n"
    "        cl = df_bcast0(cl); sl = df_bcast0(sl);\n"
    "        rot_rows_sg_tg(S, N, k, k + 1u, k, N, cl, sl, sid);\n"
    "        rot_rows_sg_tg(T, N, k, k + 1u, k, N, cl, sl, sid);\n"
    "        rot_rows_sg_dev(Cr, ns, k, k + 1u, 0u, ns, cl, sl, sid);\n"
    "        if (sid == 0u) { S[(k + 1u) * N + k] = {0.0f, 0.0f}; T[(k + 1u) * N + k] = {0.0f, 0.0f}; }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        return;\n"
    "    }\n"
    "    uint m = p1 + p2;\n"
    "    uint ok_u = 0u;\n"
    "    if (sid == 0u) {\n"
    "        uint nb = p1 * p2, dim = 2u * nb;\n"
    "        df2 sys[64], rhs[8];\n"
    "        for (uint i = 0u; i < dim * dim; i++) sys[i] = {0.0f, 0.0f};\n"
    "        for (uint i = 0u; i < dim; i++) rhs[i] = {0.0f, 0.0f};\n"
    "        for (uint i = 0u; i < p1; i++) {\n"
    "            for (uint j = 0u; j < p2; j++) {\n"
    "                uint eq1 = i * p2 + j, eq2 = nb + eq1;\n"
    "                rhs[eq1] = S[(k + i) * N + (k + p1 + j)];\n"
    "                rhs[eq2] = T[(k + i) * N + (k + p1 + j)];\n"
    "                for (uint r = 0u; r < p1; r++) {\n"
    "                    uint vr = r * p2 + j;\n"
    "                    sys[eq1 * dim + vr] = df_add(sys[eq1 * dim + vr], S[(k + i) * N + (k + r)]);\n"
    "                    sys[eq2 * dim + vr] = df_add(sys[eq2 * dim + vr], T[(k + i) * N + (k + r)]);\n"
    "                }\n"
    "                for (uint c = 0u; c < p2; c++) {\n"
    "                    uint vl = nb + i * p2 + c;\n"
    "                    sys[eq1 * dim + vl] = df_sub(sys[eq1 * dim + vl], S[(k + p1 + c) * N + (k + p1 + j)]);\n"
    "                    sys[eq2 * dim + vl] = df_sub(sys[eq2 * dim + vl], T[(k + p1 + c) * N + (k + p1 + j)]);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (solve_small_df2(sys, rhs, dim)) {\n"
    "            df2 Bz[16], Bq[16];\n"
    "            for (uint i = 0u; i < m * p2; i++) { Bz[i] = {0.0f, 0.0f}; Bq[i] = {0.0f, 0.0f}; }\n"
    "            for (uint i = 0u; i < m; i++) {\n"
    "                for (uint j = 0u; j < m; j++) {\n"
    "                    Zm[i * m + j] = (i == j) ? df2{1.0f, 0.0f} : df2{0.0f, 0.0f};\n"
    "                    Qm[i * m + j] = (i == j) ? df2{1.0f, 0.0f} : df2{0.0f, 0.0f};\n"
    "                }\n"
    "            }\n"
    "            for (uint i = 0u; i < p1; i++) {\n"
    "                for (uint j = 0u; j < p2; j++) {\n"
    "                    Bz[i * p2 + j] = df_neg(rhs[i * p2 + j]);\n"
    "                    Bq[i * p2 + j] = df_neg(rhs[nb + i * p2 + j]);\n"
    "                }\n"
    "            }\n"
    "            for (uint j = 0u; j < p2; j++) { Bz[(p1 + j) * p2 + j] = {1.0f, 0.0f}; Bq[(p1 + j) * p2 + j] = {1.0f, 0.0f}; }\n"
    "            for (uint col = 0u; col < p2; col++) {\n"
    "                for (uint row = m - 1u; row > col; row--) {\n"
    "                    df2 c, s;\n"
    "                    givens_df2(Bz[(row - 1u) * p2 + col], Bz[row * p2 + col], c, s);\n"
    "                    for (uint jj = col; jj < p2; jj++) {\n"
    "                        df2 v1 = Bz[(row - 1u) * p2 + jj], v2 = Bz[row * p2 + jj];\n"
    "                        Bz[(row - 1u) * p2 + jj] = df_add(df_mul(c, v1), df_mul(s, v2));\n"
    "                        Bz[row * p2 + jj] = df_sub(df_mul(c, v2), df_mul(s, v1));\n"
    "                    }\n"
    "                    for (uint ii = 0u; ii < m; ii++) {\n"
    "                        df2 v1 = Zm[ii * m + row - 1u], v2 = Zm[ii * m + row];\n"
    "                        Zm[ii * m + row - 1u] = df_add(df_mul(c, v1), df_mul(s, v2));\n"
    "                        Zm[ii * m + row] = df_sub(df_mul(c, v2), df_mul(s, v1));\n"
    "                    }\n"
    "                    givens_df2(Bq[(row - 1u) * p2 + col], Bq[row * p2 + col], c, s);\n"
    "                    for (uint jj = col; jj < p2; jj++) {\n"
    "                        df2 v1 = Bq[(row - 1u) * p2 + jj], v2 = Bq[row * p2 + jj];\n"
    "                        Bq[(row - 1u) * p2 + jj] = df_add(df_mul(c, v1), df_mul(s, v2));\n"
    "                        Bq[row * p2 + jj] = df_sub(df_mul(c, v2), df_mul(s, v1));\n"
    "                    }\n"
    "                    for (uint ii = 0u; ii < m; ii++) {\n"
    "                        df2 v1 = Qm[ii * m + row - 1u], v2 = Qm[ii * m + row];\n"
    "                        Qm[ii * m + row - 1u] = df_add(df_mul(c, v1), df_mul(s, v2));\n"
    "                        Qm[ii * m + row] = df_sub(df_mul(c, v2), df_mul(s, v1));\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            ok_u = 1u;\n"
    "        }\n"
    "    }\n"
    "    ok_u = simd_broadcast(ok_u, 0u);\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (ok_u == 0u) return;\n"
    "    // Apply Qm^T on left in parallel across sid\n"
    "    if (sid >= k && sid < N) {\n"
    "        df2 ns_v[4], nt_v[4];\n"
    "        for (uint i = 0u; i < m; i++) {\n"
    "            df2 sa = {0.0f, 0.0f}, ta = {0.0f, 0.0f};\n"
    "            for (uint r = 0u; r < m; r++) {\n"
    "                df2 qv = Qm[r * m + i];\n"
    "                sa = df_add(sa, df_mul(qv, S[(k + r) * N + sid]));\n"
    "                ta = df_add(ta, df_mul(qv, T[(k + r) * N + sid]));\n"
    "            }\n"
    "            ns_v[i] = sa; nt_v[i] = ta;\n"
    "        }\n"
    "        for (uint i = 0u; i < m; i++) { S[(k + i) * N + sid] = ns_v[i]; T[(k + i) * N + sid] = nt_v[i]; }\n"
    "    }\n"
    "    if (sid < ns) {\n"
    "        df2 nc_v[4];\n"
    "        for (uint i = 0u; i < m; i++) {\n"
    "            df2 ca = {0.0f, 0.0f};\n"
    "            for (uint r = 0u; r < m; r++) ca = df_add(ca, df_mul(Qm[r * m + i], Cr[(k + r) * ns + sid]));\n"
    "            nc_v[i] = ca;\n"
    "        }\n"
    "        for (uint i = 0u; i < m; i++) Cr[(k + i) * ns + sid] = nc_v[i];\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    // Apply Zm on right in parallel across sid\n"
    "    if (sid < k + m) {\n"
    "        df2 ns_v[4], nt_v[4];\n"
    "        for (uint j = 0u; j < m; j++) {\n"
    "            df2 sa = {0.0f, 0.0f}, ta = {0.0f, 0.0f};\n"
    "            for (uint r = 0u; r < m; r++) {\n"
    "                df2 zv = Zm[r * m + j];\n"
    "                sa = df_add(sa, df_mul(S[sid * N + (k + r)], zv));\n"
    "                ta = df_add(ta, df_mul(T[sid * N + (k + r)], zv));\n"
    "            }\n"
    "            ns_v[j] = sa; nt_v[j] = ta;\n"
    "        }\n"
    "        for (uint j = 0u; j < m; j++) { S[sid * N + (k + j)] = ns_v[j]; T[sid * N + (k + j)] = nt_v[j]; }\n"
    "    }\n"
    "    if (sid < N) {\n"
    "        df2 nz_v[4];\n"
    "        for (uint j = 0u; j < m; j++) {\n"
    "            df2 za = {0.0f, 0.0f};\n"
    "            for (uint r = 0u; r < m; r++) za = df_add(za, df_mul(Z[sid * N + (k + r)], Zm[r * m + j]));\n"
    "            nz_v[j] = za;\n"
    "        }\n"
    "        for (uint j = 0u; j < m; j++) Z[sid * N + (k + j)] = nz_v[j];\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sid == 0u) {\n"
    "        for (uint i = p2; i < m; i++) {\n"
    "            for (uint j = 0u; j < p2; j++) {\n"
    "                S[(k + i) * N + (k + j)] = {0.0f, 0.0f};\n"
    "                T[(k + i) * N + (k + j)] = {0.0f, 0.0f};\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (p2 == 2u) retri_s_2x2_sg(S, T, Z, N, k, sid);\n"
    "    if (p1 == 2u) retri_s_2x2_sg(S, T, Z, N, k + p2, sid);\n"
    "}\n"
    "\n"
    "// Core simdgroup-parallel df2 QZ + Klein Policy + IRF + Lyapunov solver.\n"
    "// S, T, Z live in threadgroup SRAM (3 * N^2 * 8 B); Cr & small work live in\n"
    "// device scratch (per-economy stride = 5 * N^2 df2).\n"
    "inline void dsge_qz_sg_core(\n"
    "    device const float *a_in, device const float *b_in, device const float *c_in,\n"
    "    device float *p_out, device float *q_out, device uint *bk_out,\n"
    "    device float *irf_out, device float *cov_out, device float *resid_out,\n"
    "    threadgroup df2 *S, threadgroup df2 *T, threadgroup df2 *Z,\n"
    "    threadgroup df2 *Qm, threadgroup df2 *Zm, device df2 *w_dev,\n"
    "    device EconStat *st, EconDsgeP p, uint b, uint sid) {\n"
    "    uint N = p.N, n1 = p.n1, ns = p.ns, n2 = N * N, nns = N * ns;\n"
    "    device df2 *Cr = w_dev;\n"
    "    device df2 *W0 = w_dev + n2;\n"
    "    device df2 *W1 = W0 + n2;\n"
    "    device df2 *W2 = W1 + n2;\n"
    "    device df2 *W3 = W2 + n2;\n"
    "\n"
    "    // Scale A, B, C by max(||A||_inf, ||B||_inf)\n"
    "    float loc_mx = 0.0f;\n"
    "    for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "        float av = fabs(a_in[b * n2 + idx]), bv = fabs(b_in[b * n2 + idx]);\n"
    "        if (av > loc_mx) loc_mx = av;\n"
    "        if (bv > loc_mx) loc_mx = bv;\n"
    "    }\n"
    "    float scale = simd_max(loc_mx);\n"
    "    df2 inv_sc = (scale > 0.0f) ? df_div(df_make(1.0f), df_make(scale)) : df2{1.0f, 0.0f};\n"
    "    for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "        uint r = idx / N, c = idx - r * N;\n"
    "        S[idx] = df_mul(df_make(a_in[b * n2 + idx]), inv_sc);\n"
    "        T[idx] = df_mul(df_make(b_in[b * n2 + idx]), inv_sc);\n"
    "        Z[idx] = (r == c) ? df2{1.0f, 0.0f} : df2{0.0f, 0.0f};\n"
    "    }\n"
    "    for (uint idx = sid; idx < nns; idx += 32u) {\n"
    "        Cr[idx] = df_mul(df_make(c_in[b * nns + idx]), inv_sc);\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Stage 1a: QR of S via Givens\n"
    "    for (uint j = 0u; j < N; j++) {\n"
    "        for (uint i = N - 1u; i > j; i--) {\n"
    "            df2 c = {1.0f, 0.0f}, s = {0.0f, 0.0f};\n"
    "            if (sid == 0u) givens_df2(S[(i - 1u) * N + j], S[i * N + j], c, s);\n"
    "            c = df_bcast0(c); s = df_bcast0(s);\n"
    "            rot_rows_sg_tg(S, N, i - 1u, i, j, N, c, s, sid);\n"
    "            if (sid == 0u) S[i * N + j] = {0.0f, 0.0f};\n"
    "            rot_rows_sg_tg(T, N, i - 1u, i, 0u, N, c, s, sid);\n"
    "            rot_rows_sg_dev(Cr, ns, i - 1u, i, 0u, ns, c, s, sid);\n"
    "        }\n"
    "    }\n"
    "    // Stage 1b: Hessenberg-Triangular reduction\n"
    "    for (uint j = 0u; j + 2u < N; j++) {\n"
    "        for (uint i = N - 1u; i >= j + 2u; i--) {\n"
    "            df2 c = {1.0f, 0.0f}, s = {0.0f, 0.0f};\n"
    "            if (sid == 0u) givens_df2(T[(i - 1u) * N + j], T[i * N + j], c, s);\n"
    "            c = df_bcast0(c); s = df_bcast0(s);\n"
    "            rot_rows_sg_tg(T, N, i - 1u, i, j, N, c, s, sid);\n"
    "            if (sid == 0u) T[i * N + j] = {0.0f, 0.0f};\n"
    "            rot_rows_sg_tg(S, N, i - 1u, i, i - 1u, N, c, s, sid);\n"
    "            rot_rows_sg_dev(Cr, ns, i - 1u, i, 0u, ns, c, s, sid);\n"
    "            if (sid == 0u) { givens_df2(S[i * N + i], S[i * N + i - 1u], c, s); s = df_neg(s); }\n"
    "            c = df_bcast0(c); s = df_bcast0(s);\n"
    "            rot_cols_sg_tg(S, N, i - 1u, i, i + 1u, c, s, sid);\n"
    "            if (sid == 0u) S[i * N + i - 1u] = {0.0f, 0.0f};\n"
    "            rot_cols_sg_tg(T, N, i - 1u, i, N, c, s, sid);\n"
    "            rot_cols_sg_tg(Z, N, i - 1u, i, N, c, s, sid);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Stage 2: Moler-Stewart implicit double-shift QZ\n"
    "    float s_nm = 0.0f, t_nm = 0.0f;\n"
    "    for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "        s_nm = fmax(s_nm, fabs(S[idx].hi));\n"
    "        t_nm = fmax(t_nm, fabs(T[idx].hi));\n"
    "    }\n"
    "    s_nm = simd_max(s_nm); t_nm = simd_max(t_nm);\n"
    "    float eps_s = 1e-11f * (s_nm > 1.0f ? s_nm : 1.0f);\n"
    "    float eps_t = 1e-11f * (t_nm > 1.0f ? t_nm : 1.0f);\n"
    "\n"
    "    int ih = int(N) - 1;\n"
    "    uint iter_sd = 0u, tot_it = 0u, max_it = 80u * N;\n"
    "    while (ih >= 0 && tot_it < max_it) {\n"
    "        tot_it++;\n"
    "        int il = ih;\n"
    "        if (sid == 0u) {\n"
    "            while (il > 0) {\n"
    "                float off = fabs(T[il * int(N) + il - 1].hi);\n"
    "                float dg = fabs(T[(il - 1) * int(N) + il - 1].hi) + fabs(T[il * int(N) + il].hi);\n"
    "                if (off <= 1e-11f * dg || off <= eps_t) { T[il * int(N) + il - 1] = {0.0f, 0.0f}; break; }\n"
    "                il--;\n"
    "            }\n"
    "        }\n"
    "        il = simd_broadcast(il, 0u);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (il == ih) { ih--; iter_sd = 0u; continue; }\n"
    "        if (il + 1 == ih) {\n"
    "            qz_try_split_2x2_sg(S, T, Z, Cr, N, ns, uint(il), eps_s, sid);\n"
    "            ih -= 2; iter_sd = 0u; continue;\n"
    "        }\n"
    "        int zero_s = -1;\n"
    "        if (sid == 0u) {\n"
    "            for (int k = ih; k >= il; k--) {\n"
    "                if (fabs(S[k * int(N) + k].hi) <= eps_s) { S[k * int(N) + k] = {0.0f, 0.0f}; zero_s = k; break; }\n"
    "            }\n"
    "        }\n"
    "        zero_s = simd_broadcast(zero_s, 0u);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (zero_s >= 0) {\n"
    "            for (int k = zero_s; k < ih; k++) {\n"
    "                df2 c = {1.0f, 0.0f}, s = {0.0f, 0.0f};\n"
    "                if (sid == 0u) givens_df2(S[k * int(N) + k + 1], S[(k + 1) * int(N) + k + 1], c, s);\n"
    "                c = df_bcast0(c); s = df_bcast0(s);\n"
    "                rot_rows_sg_tg(S, N, uint(k), uint(k + 1), uint(k + 1), N, c, s, sid);\n"
    "                if (sid == 0u) S[(k + 1) * int(N) + k + 1] = {0.0f, 0.0f};\n"
    "                rot_rows_sg_tg(T, N, uint(k), uint(k + 1), uint(k > il ? k - 1 : il), N, c, s, sid);\n"
    "                rot_rows_sg_dev(Cr, ns, uint(k), uint(k + 1), 0u, ns, c, s, sid);\n"
    "                if (k > il) {\n"
    "                    if (sid == 0u) { givens_df2(T[(k + 1) * int(N) + k], T[(k + 1) * int(N) + k - 1], c, s); s = df_neg(s); }\n"
    "                    c = df_bcast0(c); s = df_bcast0(s);\n"
    "                    rot_cols_sg_tg(T, N, uint(k - 1), uint(k), uint(k + 2), c, s, sid);\n"
    "                    if (sid == 0u) T[(k + 1) * int(N) + k - 1] = {0.0f, 0.0f};\n"
    "                    rot_cols_sg_tg(S, N, uint(k - 1), uint(k), uint(k + 1), c, s, sid);\n"
    "                    rot_cols_sg_tg(Z, N, uint(k - 1), uint(k), N, c, s, sid);\n"
    "                }\n"
    "            }\n"
    "            df2 c = {1.0f, 0.0f}, s = {0.0f, 0.0f};\n"
    "            if (sid == 0u) { givens_df2(T[ih * int(N) + ih], T[ih * int(N) + ih - 1], c, s); s = df_neg(s); }\n"
    "            c = df_bcast0(c); s = df_bcast0(s);\n"
    "            rot_cols_sg_tg(T, N, uint(ih - 1), uint(ih), uint(ih + 1), c, s, sid);\n"
    "            if (sid == 0u) T[ih * int(N) + ih - 1] = {0.0f, 0.0f};\n"
    "            rot_cols_sg_tg(S, N, uint(ih - 1), uint(ih), uint(ih), c, s, sid);\n"
    "            rot_cols_sg_tg(Z, N, uint(ih - 1), uint(ih), N, c, s, sid);\n"
    "            ih--; iter_sd = 0u; continue;\n"
    "        }\n"
    "        iter_sd++;\n"
    "        df2 v0 = {0.0f, 0.0f}, v1 = {0.0f, 0.0f}, v2 = {0.0f, 0.0f};\n"
    "        if (sid == 0u) {\n"
    "            if ((iter_sd % 10u) == 0u) {\n"
    "                float s_ad = 0.75f * fabs(T[ih * int(N) + ih - 1].hi) + 0.25f * fabs(T[(ih - 1) * int(N) + ih - 2].hi);\n"
    "                df2 sc0 = S[il * int(N) + il];\n"
    "                v0 = df_sub(df_div(T[il * int(N) + il], sc0), df_make(s_ad));\n"
    "                v1 = df_div(T[(il + 1) * int(N) + il], sc0);\n"
    "                v2 = {0.0f, 0.0f};\n"
    "            } else {\n"
    "                df2 s11 = S[(ih - 1) * int(N) + ih - 1], s12 = S[(ih - 1) * int(N) + ih], s22 = S[ih * int(N) + ih];\n"
    "                df2 t11 = T[(ih - 1) * int(N) + ih - 1], t12 = T[(ih - 1) * int(N) + ih], t21 = T[ih * int(N) + ih - 1], t22 = T[ih * int(N) + ih];\n"
    "                df2 m11 = df_div(t11, s11), m12 = df_div(df_sub(t12, df_mul(m11, s12)), s22);\n"
    "                df2 m21 = df_div(t21, s11), m22 = df_div(df_sub(t22, df_mul(m21, s12)), s22);\n"
    "                df2 tr = df_add(m11, m22), det = df_sub(df_mul(m11, m22), df_mul(m12, m21));\n"
    "                df2 sa0 = S[il * int(N) + il], sa1 = S[(il + 1) * int(N) + il + 1], s01 = S[il * int(N) + il + 1];\n"
    "                df2 a11 = df_div(T[il * int(N) + il], sa0), a21 = df_div(T[(il + 1) * int(N) + il], sa0);\n"
    "                df2 a12 = df_div(df_sub(T[il * int(N) + il + 1], df_mul(a11, s01)), sa1);\n"
    "                df2 a22 = df_div(df_sub(T[(il + 1) * int(N) + il + 1], df_mul(a21, s01)), sa1);\n"
    "                df2 a32 = df_div(T[(il + 2) * int(N) + il + 1], sa1);\n"
    "                v0 = df_add(df_add(df_mul(df_sub(a11, tr), a11), df_mul(a12, a21)), det);\n"
    "                v1 = df_mul(a21, df_sub(df_add(a11, a22), tr));\n"
    "                v2 = df_mul(a21, a32);\n"
    "            }\n"
    "        }\n"
    "        for (int k = il; k <= ih - 1; k++) {\n"
    "            int nr = (k + 2 <= ih) ? 3 : 2;\n"
    "            df2 c1 = {1.0f, 0.0f}, s1 = {0.0f, 0.0f}, c2 = {1.0f, 0.0f}, s2 = {0.0f, 0.0f};\n"
    "            if (nr == 3) {\n"
    "                if (sid == 0u) {\n"
    "                    givens_df2(v1, v2, c2, s2);\n"
    "                    df2 v1n = df_add(df_mul(c2, v1), df_mul(s2, v2));\n"
    "                    givens_df2(v0, v1n, c1, s1);\n"
    "                }\n"
    "                c2 = df_bcast0(c2); s2 = df_bcast0(s2); c1 = df_bcast0(c1); s1 = df_bcast0(s1);\n"
    "                uint cbeg = uint(k > il ? k - 1 : il);\n"
    "                rot_rows_sg_tg(T, N, uint(k + 1), uint(k + 2), cbeg, N, c2, s2, sid);\n"
    "                rot_rows_sg_tg(S, N, uint(k + 1), uint(k + 2), uint(k), N, c2, s2, sid);\n"
    "                rot_rows_sg_dev(Cr, ns, uint(k + 1), uint(k + 2), 0u, ns, c2, s2, sid);\n"
    "                rot_rows_sg_tg(T, N, uint(k), uint(k + 1), cbeg, N, c1, s1, sid);\n"
    "                rot_rows_sg_tg(S, N, uint(k), uint(k + 1), uint(k), N, c1, s1, sid);\n"
    "                rot_rows_sg_dev(Cr, ns, uint(k), uint(k + 1), 0u, ns, c1, s1, sid);\n"
    "                if (sid == 0u && k > il) { T[(k + 1) * int(N) + k - 1] = {0.0f, 0.0f}; T[(k + 2) * int(N) + k - 1] = {0.0f, 0.0f}; }\n"
    "                uint rlim = uint(k + 3 < int(N) ? k + 4 : int(N));\n"
    "                if (sid == 0u) { givens_df2(S[(k + 2) * int(N) + k + 1], S[(k + 2) * int(N) + k], c1, s1); s1 = df_neg(s1); }\n"
    "                c1 = df_bcast0(c1); s1 = df_bcast0(s1);\n"
    "                rot_cols_sg_tg(S, N, uint(k), uint(k + 1), uint(k + 3), c1, s1, sid);\n"
    "                if (sid == 0u) S[(k + 2) * int(N) + k] = {0.0f, 0.0f};\n"
    "                rot_cols_sg_tg(T, N, uint(k), uint(k + 1), rlim, c1, s1, sid);\n"
    "                rot_cols_sg_tg(Z, N, uint(k), uint(k + 1), N, c1, s1, sid);\n"
    "                if (sid == 0u) { givens_df2(S[(k + 2) * int(N) + k + 2], S[(k + 2) * int(N) + k + 1], c2, s2); s2 = df_neg(s2); }\n"
    "                c2 = df_bcast0(c2); s2 = df_bcast0(s2);\n"
    "                rot_cols_sg_tg(S, N, uint(k + 1), uint(k + 2), uint(k + 3), c2, s2, sid);\n"
    "                if (sid == 0u) S[(k + 2) * int(N) + k + 1] = {0.0f, 0.0f};\n"
    "                rot_cols_sg_tg(T, N, uint(k + 1), uint(k + 2), rlim, c2, s2, sid);\n"
    "                rot_cols_sg_tg(Z, N, uint(k + 1), uint(k + 2), N, c2, s2, sid);\n"
    "                if (sid == 0u) { givens_df2(S[(k + 1) * int(N) + k + 1], S[(k + 1) * int(N) + k], c1, s1); s1 = df_neg(s1); }\n"
    "                c1 = df_bcast0(c1); s1 = df_bcast0(s1);\n"
    "                rot_cols_sg_tg(S, N, uint(k), uint(k + 1), uint(k + 2), c1, s1, sid);\n"
    "                if (sid == 0u) S[(k + 1) * int(N) + k] = {0.0f, 0.0f};\n"
    "                rot_cols_sg_tg(T, N, uint(k), uint(k + 1), rlim, c1, s1, sid);\n"
    "                rot_cols_sg_tg(Z, N, uint(k), uint(k + 1), N, c1, s1, sid);\n"
    "                if (sid == 0u) {\n"
    "                    v0 = T[(k + 1) * int(N) + k];\n"
    "                    v1 = T[(k + 2) * int(N) + k];\n"
    "                    v2 = (k + 3 <= ih) ? T[(k + 3) * int(N) + k] : df2{0.0f, 0.0f};\n"
    "                }\n"
    "            } else {\n"
    "                if (sid == 0u) givens_df2(v0, v1, c1, s1);\n"
    "                c1 = df_bcast0(c1); s1 = df_bcast0(s1);\n"
    "                uint cbeg = uint(k > il ? k - 1 : il);\n"
    "                rot_rows_sg_tg(T, N, uint(k), uint(k + 1), cbeg, N, c1, s1, sid);\n"
    "                rot_rows_sg_tg(S, N, uint(k), uint(k + 1), uint(k), N, c1, s1, sid);\n"
    "                rot_rows_sg_dev(Cr, ns, uint(k), uint(k + 1), 0u, ns, c1, s1, sid);\n"
    "                if (sid == 0u && k > il) T[(k + 1) * int(N) + k - 1] = {0.0f, 0.0f};\n"
    "                if (sid == 0u) { givens_df2(S[(k + 1) * int(N) + k + 1], S[(k + 1) * int(N) + k], c2, s2); s2 = df_neg(s2); }\n"
    "                c2 = df_bcast0(c2); s2 = df_bcast0(s2);\n"
    "                rot_cols_sg_tg(S, N, uint(k), uint(k + 1), uint(k + 2), c2, s2, sid);\n"
    "                if (sid == 0u) S[(k + 1) * int(N) + k] = {0.0f, 0.0f};\n"
    "                rot_cols_sg_tg(T, N, uint(k), uint(k + 1), uint(k + 2), c2, s2, sid);\n"
    "                rot_cols_sg_tg(Z, N, uint(k), uint(k + 1), N, c2, s2, sid);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    // Split any remaining real 2x2 blocks\n"
    "    for (uint i = 0u; i + 1u < N; i++) {\n"
    "        uint big = 0u;\n"
    "        if (sid == 0u) big = (fabs(T[(i + 1u) * N + i].hi) > eps_t) ? 1u : 0u;\n"
    "        big = simd_broadcast(big, 0u);\n"
    "        if (big != 0u) {\n"
    "            if (!qz_try_split_2x2_sg(S, T, Z, Cr, N, ns, i, eps_s, sid)) i++;\n"
    "        } else {\n"
    "            if (sid == 0u) T[(i + 1u) * N + i] = {0.0f, 0.0f};\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Stage 3: Identify diagonal blocks & bubble-sort stable blocks to top-left\n"
    "    uint b_pos[32], b_sz[32], b_stab[32];\n"
    "    uint n_blk = 0u, n_stable = 0u;\n"
    "    for (uint i = 0u; i < N;) {\n"
    "        uint is2 = 0u, is_st = 0u;\n"
    "        if (sid == 0u) {\n"
    "            if (i + 1u < N && fabs(T[(i + 1u) * N + i].hi) > eps_t) {\n"
    "                is2 = 1u;\n"
    "                df2 det_t = df_sub(df_mul(T[i * N + i], T[(i + 1u) * N + i + 1u]), df_mul(T[i * N + i + 1u], T[(i + 1u) * N + i]));\n"
    "                df2 det_s = df_mul(S[i * N + i], S[(i + 1u) * N + i + 1u]);\n"
    "                is_st = (fabs(det_s.hi) > eps_s * eps_s && fabs(det_t.hi) < p.cutoff * p.cutoff * fabs(det_s.hi)) ? 1u : 0u;\n"
    "            } else {\n"
    "                float sv = fabs(S[i * N + i].hi), tv = fabs(T[i * N + i].hi);\n"
    "                is_st = (sv > eps_s && tv < p.cutoff * sv) ? 1u : 0u;\n"
    "            }\n"
    "        }\n"
    "        is2 = simd_broadcast(is2, 0u); is_st = simd_broadcast(is_st, 0u);\n"
    "        b_pos[n_blk] = i;\n"
    "        b_sz[n_blk] = is2 != 0u ? 2u : 1u;\n"
    "        b_stab[n_blk] = is_st;\n"
    "        if (is_st != 0u) n_stable += b_sz[n_blk];\n"
    "        i += b_sz[n_blk];\n"
    "        n_blk++;\n"
    "    }\n"
    "    for (uint pass = 0u; pass < n_blk; pass++) {\n"
    "        uint sw = 0u;\n"
    "        for (uint bl = 0u; bl + 1u < n_blk; bl++) {\n"
    "            if (b_stab[bl] == 0u && b_stab[bl + 1u] != 0u) {\n"
    "                uint k = b_pos[bl], p1 = b_sz[bl], p2 = b_sz[bl + 1u];\n"
    "                qz_swap_blocks_sg(S, T, Z, Cr, Qm, Zm, N, ns, k, p1, p2, sid);\n"
    "                b_sz[bl] = p2; b_sz[bl + 1u] = p1;\n"
    "                b_pos[bl + 1u] = k + p2;\n"
    "                b_stab[bl] = 1u; b_stab[bl + 1u] = 0u;\n"
    "                sw = 1u;\n"
    "            }\n"
    "        }\n"
    "        if (sw == 0u) break;\n"
    "    }\n"
    "\n"
    "    // Zero outputs first\n"
    "    for (uint idx = sid; idx < n2; idx += 32u) p_out[b * n2 + idx] = 0.0f;\n"
    "    for (uint idx = sid; idx < nns; idx += 32u) q_out[b * nns + idx] = 0.0f;\n"
    "    if ((p.mask & 1u) != 0u && p.irf_h > 0u) {\n"
    "        uint tot_irf = p.irf_h * nns;\n"
    "        for (uint idx = sid; idx < tot_irf; idx += 32u) irf_out[b * tot_irf + idx] = 0.0f;\n"
    "    }\n"
    "    if ((p.mask & 2u) != 0u) {\n"
    "        for (uint idx = sid; idx < n2; idx += 32u) cov_out[b * n2 + idx] = 0.0f;\n"
    "    }\n"
    "    if ((p.mask & 4u) != 0u && sid == 0u) { resid_out[b * 2u] = 0.0f; resid_out[b * 2u + 1u] = 0.0f; }\n"
    "\n"
    "    if (n_stable != n1) {\n"
    "        if (sid == 0u) bk_out[b] = (n_stable > n1) ? 1u : 2u;\n"
    "        return;\n"
    "    }\n"
    "\n"
    "    // Stage 4: Invert Z_11 (W0 = Z_11, W1 = Z_11_inv), solve S_11^{-1} T_11 (W2),\n"
    "    // S_11^{-1} Cr1 (W3) in parallel across sid\n"
    "    for (uint idx = sid; idx < n1 * n1; idx += 32u) {\n"
    "        uint r = idx / n1, c = idx - r * n1;\n"
    "        W0[idx] = Z[r * N + c];\n"
    "        W1[idx] = (r == c) ? df2{1.0f, 0.0f} : df2{0.0f, 0.0f};\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_device);\n"
    "    uint z_ok = 1u;\n"
    "    for (uint k = 0u; k < n1; k++) {\n"
    "        uint piv = k;\n"
    "        if (sid == 0u) {\n"
    "            float mx = fabs(W0[k * n1 + k].hi);\n"
    "            for (uint r = k + 1u; r < n1; r++) {\n"
    "                float av = fabs(W0[r * n1 + k].hi);\n"
    "                if (av > mx) { mx = av; piv = r; }\n"
    "            }\n"
    "            if (mx < 1e-11f) z_ok = 0u;\n"
    "        }\n"
    "        z_ok = simd_broadcast(z_ok, 0u); piv = simd_broadcast(piv, 0u);\n"
    "        if (z_ok == 0u) break;\n"
    "        if (piv != k && sid < n1) {\n"
    "            df2 t = W0[k * n1 + sid]; W0[k * n1 + sid] = W0[piv * n1 + sid]; W0[piv * n1 + sid] = t;\n"
    "            t = W1[k * n1 + sid]; W1[k * n1 + sid] = W1[piv * n1 + sid]; W1[piv * n1 + sid] = t;\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_device);\n"
    "        df2 d = W0[k * n1 + k];\n"
    "        if (sid < n1) {\n"
    "            W0[k * n1 + sid] = df_div(W0[k * n1 + sid], d);\n"
    "            W1[k * n1 + sid] = df_div(W1[k * n1 + sid], d);\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_device);\n"
    "        if (sid < n1) {\n"
    "            df2 wk = W0[k * n1 + sid], w1k = W1[k * n1 + sid];\n"
    "            for (uint r = 0u; r < n1; r++) {\n"
    "                if (r == k) continue;\n"
    "                df2 f = W0[r * n1 + k];\n"
    "                if (f.hi == 0.0f && f.lo == 0.0f) continue;\n"
    "                W0[r * n1 + sid] = df_sub(W0[r * n1 + sid], df_mul(f, wk));\n"
    "                W1[r * n1 + sid] = df_sub(W1[r * n1 + sid], df_mul(f, w1k));\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_device);\n"
    "    }\n"
    "    if (z_ok == 0u) { if (sid == 0u) bk_out[b] = 2u; return; }\n"
    "\n"
    "    // Solve S_11^{-1} T_11 -> W2 (n1 x n1) and S_11^{-1} Cr1 -> W3 (n1 x ns)\n"
    "    uint s_ok = 1u;\n"
    "    if (sid < n1) {\n"
    "        for (int r = int(n1) - 1; r >= 0; r--) {\n"
    "            df2 acc = T[uint(r) * N + sid];\n"
    "            for (uint c = uint(r) + 1u; c < n1; c++) acc = df_sub(acc, df_mul(S[uint(r) * N + c], W2[c * n1 + sid]));\n"
    "            df2 dg = S[uint(r) * N + uint(r)];\n"
    "            if (fabs(dg.hi) <= eps_s) { s_ok = 0u; break; }\n"
    "            W2[uint(r) * n1 + sid] = df_div(acc, dg);\n"
    "        }\n"
    "    }\n"
    "    s_ok = simd_min(s_ok);\n"
    "    if (s_ok == 0u) { if (sid == 0u) bk_out[b] = 2u; return; }\n"
    "    if (sid < ns) {\n"
    "        for (int r = int(n1) - 1; r >= 0; r--) {\n"
    "            df2 acc = Cr[uint(r) * ns + sid];\n"
    "            for (uint c = uint(r) + 1u; c < n1; c++) acc = df_sub(acc, df_mul(S[uint(r) * N + c], W3[c * ns + sid]));\n"
    "            W3[uint(r) * ns + sid] = df_div(acc, S[uint(r) * N + uint(r)]);\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_device);\n"
    "\n"
    "    // W0 = [Z11; Z21] * W2 (N x n1); Q -> Cr (N x ns); P -> S (N x N)\n"
    "    uint out_bad = 0u;\n"
    "    for (uint idx = sid; idx < N * n1; idx += 32u) {\n"
    "        uint i = idx / n1, j = idx - i * n1;\n"
    "        df2 acc = {0.0f, 0.0f};\n"
    "        for (uint k = 0u; k < n1; k++) acc = df_add(acc, df_mul(Z[i * N + k], W2[k * n1 + j]));\n"
    "        W0[idx] = acc;\n"
    "    }\n"
    "    for (uint idx = sid; idx < nns; idx += 32u) {\n"
    "        uint i = idx / ns, j = idx - i * ns;\n"
    "        df2 acc = {0.0f, 0.0f};\n"
    "        for (uint k = 0u; k < n1; k++) acc = df_add(acc, df_mul(Z[i * N + k], W3[k * ns + j]));\n"
    "        Cr[idx] = acc;\n"
    "        float qv = acc.hi + acc.lo;\n"
    "        if (!isfinite(qv)) out_bad = 1u;\n"
    "        q_out[b * nns + idx] = qv;\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_device);\n"
    "    for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "        uint i = idx / N, j = idx - i * N;\n"
    "        df2 acc = {0.0f, 0.0f};\n"
    "        if (j < n1) {\n"
    "            for (uint k = 0u; k < n1; k++) acc = df_add(acc, df_mul(W0[i * n1 + k], W1[k * n1 + j]));\n"
    "        }\n"
    "        S[idx] = acc;\n"
    "        float pv = acc.hi + acc.lo;\n"
    "        if (!isfinite(pv)) out_bad = 1u;\n"
    "        p_out[b * n2 + idx] = pv;\n"
    "    }\n"
    "    if (sid == 0u) {\n"
    "        bk_out[b] = 0u;\n"
    "        atomic_fetch_add_explicit(&st->aux_count, 1u, memory_order_relaxed);\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Optional IRF: R_0 = Q (in Cr), R_h = P * R_{h-1} (ping-pong W2 / W3)\n"
    "    if ((p.mask & 1u) != 0u && p.irf_h > 0u) {\n"
    "        uint tot_irf = p.irf_h * nns;\n"
    "        for (uint idx = sid; idx < nns; idx += 32u) W2[idx] = Cr[idx];\n"
    "        simdgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint h = 0u; h < p.irf_h; h++) {\n"
    "            device df2 *cur = ((h & 1u) == 0u) ? W2 : W3;\n"
    "            device df2 *nxt = ((h & 1u) == 0u) ? W3 : W2;\n"
    "            for (uint idx = sid; idx < nns; idx += 32u) {\n"
    "                float rv = cur[idx].hi + cur[idx].lo;\n"
    "                if (!isfinite(rv)) out_bad = 1u;\n"
    "                irf_out[b * tot_irf + h * nns + idx] = rv;\n"
    "            }\n"
    "            if (h + 1u < p.irf_h) {\n"
    "                for (uint idx = sid; idx < nns; idx += 32u) {\n"
    "                    uint i = idx / ns, j = idx - i * ns;\n"
    "                    df2 acc = {0.0f, 0.0f};\n"
    "                    for (uint k = 0u; k < n1; k++) acc = df_add(acc, df_mul(S[i * N + k], cur[k * ns + j]));\n"
    "                    nxt[idx] = acc;\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_device);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Optional Unconditional Covariance Sigma via reduced n1 x n1 Smith doubling\n"
    "    float lyap_res = 0.0f;\n"
    "    if ((p.mask & 2u) != 0u || (p.mask & 4u) != 0u) {\n"
    "        // W0 = X (n1 x n1), W2 = Ak (n1 x n1)\n"
    "        for (uint idx = sid; idx < n1 * n1; idx += 32u) {\n"
    "            uint i = idx / n1, j = idx - i * n1;\n"
    "            W2[idx] = S[i * N + j];\n"
    "            df2 qqt = {0.0f, 0.0f};\n"
    "            for (uint s = 0u; s < ns; s++) qqt = df_add(qqt, df_mul(Cr[i * ns + s], Cr[j * ns + s]));\n"
    "            W0[idx] = qqt;\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint it = 0u; it < 28u; it++) {\n"
    "            // W3 = Ak * X\n"
    "            for (uint idx = sid; idx < n1 * n1; idx += 32u) {\n"
    "                uint i = idx / n1, j = idx - i * n1;\n"
    "                df2 acc = {0.0f, 0.0f};\n"
    "                for (uint k = 0u; k < n1; k++) acc = df_add(acc, df_mul(W2[i * n1 + k], W0[k * n1 + j]));\n"
    "                W3[idx] = acc;\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_device);\n"
    "            // X += W3 * Ak^T, and T = Ak * Ak\n"
    "            float anm = 0.0f;\n"
    "            for (uint idx = sid; idx < n1 * n1; idx += 32u) {\n"
    "                uint i = idx / n1, j = idx - i * n1;\n"
    "                df2 inc = {0.0f, 0.0f}, a2 = {0.0f, 0.0f};\n"
    "                for (uint k = 0u; k < n1; k++) {\n"
    "                    inc = df_add(inc, df_mul(W3[i * n1 + k], W2[j * n1 + k]));\n"
    "                    a2 = df_add(a2, df_mul(W2[i * n1 + k], W2[k * n1 + j]));\n"
    "                }\n"
    "                W0[idx] = df_add(W0[idx], inc);\n"
    "                T[idx] = a2;\n"
    "                anm = fmax(anm, fabs(a2.hi));\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            for (uint idx = sid; idx < n1 * n1; idx += 32u) W2[idx] = T[idx];\n"
    "            simdgroup_barrier(mem_flags::mem_device);\n"
    "            if (simd_max(anm) < 1e-11f) break;\n"
    "        }\n"
    "        // H = [I_n1; Z21 * Z11^{-1}] -> W2 (N x n1), HX -> W3 (N x n1), Sigma -> T (N x N)\n"
    "        for (uint idx = sid; idx < N * n1; idx += 32u) {\n"
    "            uint i = idx / n1, j = idx - i * n1;\n"
    "            if (i < n1) W2[idx] = (i == j) ? df2{1.0f, 0.0f} : df2{0.0f, 0.0f};\n"
    "            else {\n"
    "                df2 acc = {0.0f, 0.0f};\n"
    "                for (uint k = 0u; k < n1; k++) acc = df_add(acc, df_mul(Z[i * N + k], W1[k * n1 + j]));\n"
    "                W2[idx] = acc;\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint idx = sid; idx < N * n1; idx += 32u) {\n"
    "            uint i = idx / n1, j = idx - i * n1;\n"
    "            df2 acc = {0.0f, 0.0f};\n"
    "            for (uint k = 0u; k < n1; k++) acc = df_add(acc, df_mul(W2[i * n1 + k], W0[k * n1 + j]));\n"
    "            W3[idx] = acc;\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "            uint i = idx / N, j = idx - i * N;\n"
    "            df2 acc = {0.0f, 0.0f};\n"
    "            for (uint k = 0u; k < n1; k++) acc = df_add(acc, df_mul(W3[i * n1 + k], W2[j * n1 + k]));\n"
    "            T[idx] = acc;\n"
    "            if ((p.mask & 2u) != 0u) {\n"
    "                float cv = acc.hi + acc.lo;\n"
    "                if (!isfinite(cv)) out_bad = 1u;\n"
    "                cov_out[b * n2 + idx] = cv;\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if ((p.mask & 4u) != 0u) {\n"
    "            // W0 = P * Sigma\n"
    "            for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "                uint i = idx / N, j = idx - i * N;\n"
    "                df2 acc = {0.0f, 0.0f};\n"
    "                for (uint k = 0u; k < n1; k++) acc = df_add(acc, df_mul(S[i * N + k], T[k * N + j]));\n"
    "                W0[idx] = acc;\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_device);\n"
    "            float lmx = 0.0f;\n"
    "            for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "                uint i = idx / N, j = idx - i * N;\n"
    "                df2 pspt = {0.0f, 0.0f}, qqt = {0.0f, 0.0f};\n"
    "                for (uint k = 0u; k < n1; k++) pspt = df_add(pspt, df_mul(W0[i * N + k], S[j * N + k]));\n"
    "                for (uint s = 0u; s < ns; s++) qqt = df_add(qqt, df_mul(Cr[i * ns + s], Cr[j * ns + s]));\n"
    "                df2 diff = df_sub(df_sub(T[idx], pspt), qqt);\n"
    "                lmx = fmax(lmx, fabs(diff.hi + diff.lo));\n"
    "            }\n"
    "            lyap_res = simd_max(lmx);\n"
    "        }\n"
    "    }\n"
    "    if ((p.mask & 4u) != 0u) {\n"
    "        // W0 = P^2, then ||A * P^2 - B * P||_inf\n"
    "        for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "            uint i = idx / N, j = idx - i * N;\n"
    "            df2 acc = {0.0f, 0.0f};\n"
    "            for (uint k = 0u; k < n1; k++) acc = df_add(acc, df_mul(S[i * N + k], S[k * N + j]));\n"
    "            W0[idx] = acc;\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_device);\n"
    "        float rmx = 0.0f;\n"
    "        for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "            uint i = idx / N, j = idx - i * N;\n"
    "            df2 ap2 = {0.0f, 0.0f}, bp = {0.0f, 0.0f};\n"
    "            for (uint k = 0u; k < N; k++) {\n"
    "                ap2 = df_add(ap2, df_mul(df_make(a_in[b * n2 + i * N + k]), W0[k * N + j]));\n"
    "                bp  = df_add(bp,  df_mul(df_make(b_in[b * n2 + i * N + k]), S[k * N + j]));\n"
    "            }\n"
    "            df2 d = df_sub(ap2, bp);\n"
    "            rmx = fmax(rmx, fabs(d.hi + d.lo));\n"
    "        }\n"
    "        float re_res = simd_max(rmx);\n"
    "        if (!isfinite(re_res) || !isfinite(lyap_res)) out_bad = 1u;\n"
    "        if (sid == 0u) { resid_out[b * 2u] = re_res; resid_out[b * 2u + 1u] = lyap_res; }\n"
    "    }\n"
    "    if (simd_max(out_bad) != 0u) { if (sid == 0u) st_set(st, ST_RANGE); }\n"
    "}\n"
    "\n"
    "// Fast float32 + fma SRAM core for N <= 20 (Stages 1-3 in pure SRAM, 4 econ/TG;\n"
    "// Stage 4 Klein + IRF + Lyapunov in df2 for full precision).\n"
    "inline void givens_f32(float a, float b, thread float &c_out, thread float &s_out) {\n"
    "    if (b == 0.0f) { c_out = 1.0f; s_out = 0.0f; return; }\n"
    "    float r = f_hypot(a, b);\n"
    "    c_out = a / r;\n"
    "    s_out = b / r;\n"
    "}\n"
    "\n"
    "inline void rot_rows_f32_STC(threadgroup float *S, threadgroup float *T,\n"
    "                             threadgroup float *Cr, uint N, uint ns,\n"
    "                             uint r1, uint r2, uint sc, uint tc,\n"
    "                             float c, float s, uint sid) {\n"
    "    if (sid >= sc && sid < N) {\n"
    "        float v1 = S[r1 * N + sid], v2 = S[r2 * N + sid];\n"
    "        S[r1 * N + sid] = fma(c, v1, s * v2);\n"
    "        S[r2 * N + sid] = fma(c, v2, -s * v1);\n"
    "    }\n"
    "    if (sid >= tc && sid < N) {\n"
    "        float v1 = T[r1 * N + sid], v2 = T[r2 * N + sid];\n"
    "        T[r1 * N + sid] = fma(c, v1, s * v2);\n"
    "        T[r2 * N + sid] = fma(c, v2, -s * v1);\n"
    "    }\n"
    "    if (sid < ns) {\n"
    "        float v1 = Cr[r1 * ns + sid], v2 = Cr[r2 * ns + sid];\n"
    "        Cr[r1 * ns + sid] = fma(c, v1, s * v2);\n"
    "        Cr[r2 * ns + sid] = fma(c, v2, -s * v1);\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "inline void rot_cols_f32_STZ(threadgroup float *S, threadgroup float *T,\n"
    "                             threadgroup float *Z, uint N,\n"
    "                             uint c1, uint c2, uint sr, uint tr,\n"
    "                             float c, float s, uint sid) {\n"
    "    if (sid < sr) {\n"
    "        float v1 = S[sid * N + c1], v2 = S[sid * N + c2];\n"
    "        S[sid * N + c1] = fma(c, v1, s * v2);\n"
    "        S[sid * N + c2] = fma(c, v2, -s * v1);\n"
    "    }\n"
    "    if (sid < tr) {\n"
    "        float v1 = T[sid * N + c1], v2 = T[sid * N + c2];\n"
    "        T[sid * N + c1] = fma(c, v1, s * v2);\n"
    "        T[sid * N + c2] = fma(c, v2, -s * v1);\n"
    "    }\n"
    "    if (sid < N) {\n"
    "        float v1 = Z[sid * N + c1], v2 = Z[sid * N + c2];\n"
    "        Z[sid * N + c1] = fma(c, v1, s * v2);\n"
    "        Z[sid * N + c2] = fma(c, v2, -s * v1);\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "inline bool qz_try_split_2x2_f32(threadgroup float *S, threadgroup float *T,\n"
    "                                 threadgroup float *Z, threadgroup float *Cr,\n"
    "                                 uint N, uint ns, uint k, float eps_s, uint sid) {\n"
    "    float cr = 1.0f, sr = 0.0f;\n"
    "    uint do_split = 0u;\n"
    "    if (sid == 0u) {\n"
    "        df2 s11 = df_make(S[k * N + k]), s12 = df_make(S[k * N + k + 1u]), s22 = df_make(S[(k + 1u) * N + k + 1u]);\n"
    "        df2 t11 = df_make(T[k * N + k]), t12 = df_make(T[k * N + k + 1u]), t21 = df_make(T[(k + 1u) * N + k]), t22 = df_make(T[(k + 1u) * N + k + 1u]);\n"
    "        if (fabs(s11.hi) > eps_s && fabs(s22.hi) > eps_s) {\n"
    "            df2 qa = df_mul(s11, s22);\n"
    "            df2 qb = df_neg(df_sub(df_add(df_mul(t11, s22), df_mul(t22, s11)), df_mul(t21, s12)));\n"
    "            df2 qc = df_sub(df_mul(t11, t22), df_mul(t12, t21));\n"
    "            df2 disc = df_sub(df_mul(qb, qb), df_mul(df_make(4.0f), df_mul(qa, qc)));\n"
    "            if (disc.hi >= 0.0f) {\n"
    "                df2 sq = df_sqrt(disc);\n"
    "                df2 num = (qb.hi >= 0.0f) ? df_sub(df_neg(qb), sq) : df_add(df_neg(qb), sq);\n"
    "                df2 lam = df_div(num, df_mul(df_make(2.0f), qa));\n"
    "                df2 m11 = df_sub(t11, df_mul(lam, s11)), m12 = df_sub(t12, df_mul(lam, s12));\n"
    "                df2 m21 = t21, m22 = df_sub(t22, df_mul(lam, s22));\n"
    "                float r1n = f_hypot(m11.hi, m12.hi), r2n = f_hypot(m21.hi, m22.hi);\n"
    "                float vx = (r1n >= r2n) ? -(m12.hi + m12.lo) : -(m22.hi + m22.lo);\n"
    "                float vy = (r1n >= r2n) ? (m11.hi + m11.lo) : (m21.hi + m21.lo);\n"
    "                if (vx == 0.0f && vy == 0.0f) { vx = 1.0f; vy = 0.0f; }\n"
    "                givens_f32(vx, vy, cr, sr);\n"
    "                do_split = 1u;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    do_split = simd_broadcast(do_split, 0u);\n"
    "    if (do_split == 0u) return false;\n"
    "    cr = simd_broadcast(cr, 0u); sr = simd_broadcast(sr, 0u);\n"
    "    rot_cols_f32_STZ(S, T, Z, N, k, k + 1u, k + 2u, k + 2u, cr, sr, sid);\n"
    "    float cl = 1.0f, sl = 0.0f;\n"
    "    if (sid == 0u) {\n"
    "        float sn = f_hypot(S[k * N + k], S[(k + 1u) * N + k]);\n"
    "        float tn = f_hypot(T[k * N + k], T[(k + 1u) * N + k]);\n"
    "        if (sn >= tn) givens_f32(S[k * N + k], S[(k + 1u) * N + k], cl, sl);\n"
    "        else givens_f32(T[k * N + k], T[(k + 1u) * N + k], cl, sl);\n"
    "    }\n"
    "    cl = simd_broadcast(cl, 0u); sl = simd_broadcast(sl, 0u);\n"
    "    rot_rows_f32_STC(S, T, Cr, N, ns, k, k + 1u, k, k, cl, sl, sid);\n"
    "    if (sid == 0u) { S[(k + 1u) * N + k] = 0.0f; T[(k + 1u) * N + k] = 0.0f; }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return true;\n"
    "}\n"
    "\n"
    "inline void retri_s_2x2_f32(threadgroup float *S, threadgroup float *T,\n"
    "                            threadgroup float *Z, uint N, uint k, uint sid) {\n"
    "    float c = 1.0f, s = 0.0f;\n"
    "    uint do_rot = 0u;\n"
    "    if (sid == 0u) {\n"
    "        float a = S[(k + 1u) * N + k], b = S[(k + 1u) * N + k + 1u];\n"
    "        if (a != 0.0f) { givens_f32(b, a, c, s); s = -s; do_rot = 1u; }\n"
    "    }\n"
    "    do_rot = simd_broadcast(do_rot, 0u);\n"
    "    if (do_rot == 0u) return;\n"
    "    c = simd_broadcast(c, 0u); s = simd_broadcast(s, 0u);\n"
    "    rot_cols_f32_STZ(S, T, Z, N, k, k + 1u, k + 2u, k + 2u, c, s, sid);\n"
    "    if (sid == 0u) S[(k + 1u) * N + k] = 0.0f;\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "inline void qz_swap_blocks_f32(threadgroup float *S, threadgroup float *T,\n"
    "                               threadgroup float *Z, threadgroup float *Cr,\n"
    "                               threadgroup float *Qm, threadgroup float *Zm,\n"
    "                               uint N, uint ns, uint k, uint p1, uint p2, uint sid) {\n"
    "    if (p1 == 1u && p2 == 1u) {\n"
    "        float cr = 1.0f, sr = 0.0f;\n"
    "        if (sid == 0u) {\n"
    "            df2 s11 = df_make(S[k * N + k]), s12 = df_make(S[k * N + k + 1u]), s22 = df_make(S[(k + 1u) * N + k + 1u]);\n"
    "            df2 t11 = df_make(T[k * N + k]), t12 = df_make(T[k * N + k + 1u]), t22 = df_make(T[(k + 1u) * N + k + 1u]);\n"
    "            df2 vxd = df_neg(df_sub(df_mul(s22, t12), df_mul(t22, s12)));\n"
    "            df2 vyd = df_sub(df_mul(s22, t11), df_mul(t22, s11));\n"
    "            float vx = vxd.hi + vxd.lo, vy = vyd.hi + vyd.lo;\n"
    "            if (vx == 0.0f && vy == 0.0f) { vx = 1.0f; vy = 0.0f; }\n"
    "            givens_f32(vx, vy, cr, sr);\n"
    "        }\n"
    "        cr = simd_broadcast(cr, 0u); sr = simd_broadcast(sr, 0u);\n"
    "        rot_cols_f32_STZ(S, T, Z, N, k, k + 1u, k + 2u, k + 2u, cr, sr, sid);\n"
    "        float cl = 1.0f, sl = 0.0f;\n"
    "        if (sid == 0u) {\n"
    "            float sn = f_hypot(S[k * N + k], S[(k + 1u) * N + k]);\n"
    "            float tn = f_hypot(T[k * N + k], T[(k + 1u) * N + k]);\n"
    "            if (sn >= tn) givens_f32(S[k * N + k], S[(k + 1u) * N + k], cl, sl);\n"
    "            else givens_f32(T[k * N + k], T[(k + 1u) * N + k], cl, sl);\n"
    "        }\n"
    "        cl = simd_broadcast(cl, 0u); sl = simd_broadcast(sl, 0u);\n"
    "        rot_rows_f32_STC(S, T, Cr, N, ns, k, k + 1u, k, k, cl, sl, sid);\n"
    "        if (sid == 0u) { S[(k + 1u) * N + k] = 0.0f; T[(k + 1u) * N + k] = 0.0f; }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        return;\n"
    "    }\n"
    "    uint m = p1 + p2, ok_u = 0u;\n"
    "    if (sid == 0u) {\n"
    "        uint nb = p1 * p2, dim = 2u * nb;\n"
    "        df2 sys[64], rhs[8];\n"
    "        for (uint i = 0u; i < dim * dim; i++) sys[i] = {0.0f, 0.0f};\n"
    "        for (uint i = 0u; i < dim; i++) rhs[i] = {0.0f, 0.0f};\n"
    "        for (uint i = 0u; i < p1; i++) {\n"
    "            for (uint j = 0u; j < p2; j++) {\n"
    "                uint eq1 = i * p2 + j, eq2 = nb + eq1;\n"
    "                rhs[eq1] = df_make(S[(k + i) * N + (k + p1 + j)]);\n"
    "                rhs[eq2] = df_make(T[(k + i) * N + (k + p1 + j)]);\n"
    "                for (uint r = 0u; r < p1; r++) {\n"
    "                    uint vr = r * p2 + j;\n"
    "                    sys[eq1 * dim + vr] = df_add(sys[eq1 * dim + vr], df_make(S[(k + i) * N + (k + r)]));\n"
    "                    sys[eq2 * dim + vr] = df_add(sys[eq2 * dim + vr], df_make(T[(k + i) * N + (k + r)]));\n"
    "                }\n"
    "                for (uint c = 0u; c < p2; c++) {\n"
    "                    uint vl = nb + i * p2 + c;\n"
    "                    sys[eq1 * dim + vl] = df_sub(sys[eq1 * dim + vl], df_make(S[(k + p1 + c) * N + (k + p1 + j)]));\n"
    "                    sys[eq2 * dim + vl] = df_sub(sys[eq2 * dim + vl], df_make(T[(k + p1 + c) * N + (k + p1 + j)]));\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (solve_small_df2(sys, rhs, dim)) {\n"
    "            df2 Bz[16], Bq[16], Zl[16], Ql[16];\n"
    "            for (uint i = 0u; i < m * p2; i++) { Bz[i] = {0.0f, 0.0f}; Bq[i] = {0.0f, 0.0f}; }\n"
    "            for (uint i = 0u; i < m; i++) for (uint j = 0u; j < m; j++) {\n"
    "                Zl[i * m + j] = (i == j) ? df2{1.0f, 0.0f} : df2{0.0f, 0.0f};\n"
    "                Ql[i * m + j] = (i == j) ? df2{1.0f, 0.0f} : df2{0.0f, 0.0f};\n"
    "            }\n"
    "            for (uint i = 0u; i < p1; i++) for (uint j = 0u; j < p2; j++) {\n"
    "                Bz[i * p2 + j] = df_neg(rhs[i * p2 + j]);\n"
    "                Bq[i * p2 + j] = df_neg(rhs[nb + i * p2 + j]);\n"
    "            }\n"
    "            for (uint j = 0u; j < p2; j++) { Bz[(p1 + j) * p2 + j] = {1.0f, 0.0f}; Bq[(p1 + j) * p2 + j] = {1.0f, 0.0f}; }\n"
    "            for (uint col = 0u; col < p2; col++) {\n"
    "                for (uint row = m - 1u; row > col; row--) {\n"
    "                    df2 c, s;\n"
    "                    givens_df2(Bz[(row - 1u) * p2 + col], Bz[row * p2 + col], c, s);\n"
    "                    for (uint jj = col; jj < p2; jj++) {\n"
    "                        df2 v1 = Bz[(row - 1u) * p2 + jj], v2 = Bz[row * p2 + jj];\n"
    "                        Bz[(row - 1u) * p2 + jj] = df_add(df_mul(c, v1), df_mul(s, v2));\n"
    "                        Bz[row * p2 + jj] = df_sub(df_mul(c, v2), df_mul(s, v1));\n"
    "                    }\n"
    "                    for (uint ii = 0u; ii < m; ii++) {\n"
    "                        df2 v1 = Zl[ii * m + row - 1u], v2 = Zl[ii * m + row];\n"
    "                        Zl[ii * m + row - 1u] = df_add(df_mul(c, v1), df_mul(s, v2));\n"
    "                        Zl[ii * m + row] = df_sub(df_mul(c, v2), df_mul(s, v1));\n"
    "                    }\n"
    "                    givens_df2(Bq[(row - 1u) * p2 + col], Bq[row * p2 + col], c, s);\n"
    "                    for (uint jj = col; jj < p2; jj++) {\n"
    "                        df2 v1 = Bq[(row - 1u) * p2 + jj], v2 = Bq[row * p2 + jj];\n"
    "                        Bq[(row - 1u) * p2 + jj] = df_add(df_mul(c, v1), df_mul(s, v2));\n"
    "                        Bq[row * p2 + jj] = df_sub(df_mul(c, v2), df_mul(s, v1));\n"
    "                    }\n"
    "                    for (uint ii = 0u; ii < m; ii++) {\n"
    "                        df2 v1 = Ql[ii * m + row - 1u], v2 = Ql[ii * m + row];\n"
    "                        Ql[ii * m + row - 1u] = df_add(df_mul(c, v1), df_mul(s, v2));\n"
    "                        Ql[ii * m + row] = df_sub(df_mul(c, v2), df_mul(s, v1));\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            for (uint i = 0u; i < m * m; i++) { Zm[i] = Zl[i].hi + Zl[i].lo; Qm[i] = Ql[i].hi + Ql[i].lo; }\n"
    "            ok_u = 1u;\n"
    "        }\n"
    "    }\n"
    "    ok_u = simd_broadcast(ok_u, 0u);\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (ok_u == 0u) return;\n"
    "    if (sid >= k && sid < N) {\n"
    "        float ns_v[4], nt_v[4];\n"
    "        for (uint i = 0u; i < m; i++) {\n"
    "            float sa = 0.0f, ta = 0.0f;\n"
    "            for (uint r = 0u; r < m; r++) {\n"
    "                float qv = Qm[r * m + i];\n"
    "                sa = fma(qv, S[(k + r) * N + sid], sa);\n"
    "                ta = fma(qv, T[(k + r) * N + sid], ta);\n"
    "            }\n"
    "            ns_v[i] = sa; nt_v[i] = ta;\n"
    "        }\n"
    "        for (uint i = 0u; i < m; i++) { S[(k + i) * N + sid] = ns_v[i]; T[(k + i) * N + sid] = nt_v[i]; }\n"
    "    }\n"
    "    if (sid < ns) {\n"
    "        float nc_v[4];\n"
    "        for (uint i = 0u; i < m; i++) {\n"
    "            float ca = 0.0f;\n"
    "            for (uint r = 0u; r < m; r++) ca = fma(Qm[r * m + i], Cr[(k + r) * ns + sid], ca);\n"
    "            nc_v[i] = ca;\n"
    "        }\n"
    "        for (uint i = 0u; i < m; i++) Cr[(k + i) * ns + sid] = nc_v[i];\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sid < k + m) {\n"
    "        float ns_v[4], nt_v[4];\n"
    "        for (uint j = 0u; j < m; j++) {\n"
    "            float sa = 0.0f, ta = 0.0f;\n"
    "            for (uint r = 0u; r < m; r++) {\n"
    "                float zv = Zm[r * m + j];\n"
    "                sa = fma(S[sid * N + (k + r)], zv, sa);\n"
    "                ta = fma(T[sid * N + (k + r)], zv, ta);\n"
    "            }\n"
    "            ns_v[j] = sa; nt_v[j] = ta;\n"
    "        }\n"
    "        for (uint j = 0u; j < m; j++) { S[sid * N + (k + j)] = ns_v[j]; T[sid * N + (k + j)] = nt_v[j]; }\n"
    "    }\n"
    "    if (sid < N) {\n"
    "        float nz_v[4];\n"
    "        for (uint j = 0u; j < m; j++) {\n"
    "            float za = 0.0f;\n"
    "            for (uint r = 0u; r < m; r++) za = fma(Z[sid * N + (k + r)], Zm[r * m + j], za);\n"
    "            nz_v[j] = za;\n"
    "        }\n"
    "        for (uint j = 0u; j < m; j++) Z[sid * N + (k + j)] = nz_v[j];\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sid == 0u) {\n"
    "        for (uint i = p2; i < m; i++) for (uint j = 0u; j < p2; j++) {\n"
    "            S[(k + i) * N + (k + j)] = 0.0f;\n"
    "            T[(k + i) * N + (k + j)] = 0.0f;\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (p2 == 2u) retri_s_2x2_f32(S, T, Z, N, k, sid);\n"
    "    if (p1 == 2u) retri_s_2x2_f32(S, T, Z, N, k + p2, sid);\n"
    "}\n"
    "\n"
    "// Fast 4-economy-per-TG DSGE QZ kernel for N <= 20 (TG = 128, dynamic SRAM).\n"
    "kernel void k_dsge_qz_sg20(\n"
    "    device const float *a_in [[buffer(0)]], device const float *b_in [[buffer(1)]],\n"
    "    device const float *c_in [[buffer(2)]], device float *p_out [[buffer(3)]],\n"
    "    device float *q_out [[buffer(4)]], device uint *bk_out [[buffer(5)]],\n"
    "    device float *irf_out [[buffer(6)]], device float *cov_out [[buffer(7)]],\n"
    "    device float *resid_out [[buffer(8)]], device df2 *scratch [[buffer(9)]],\n"
    "    device EconStat *st [[buffer(10)]], constant EconDsgeP &p [[buffer(11)]],\n"
    "    threadgroup float *sm [[threadgroup(0)]],\n"
    "    uint tg_id [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_position_in_threadgroup]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint econ_idx = tg_id * 4u + sg_id;\n"
    "    uint b = p.b_start + econ_idx;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint N = p.N, n1 = p.n1, ns = p.ns, n2 = N * N, nns = N * ns;\n"
    "    uint slot_fl = 4u * n2 + nns + 32u;\n"
    "    threadgroup float *S  = sm + sg_id * slot_fl;\n"
    "    threadgroup float *T  = S + n2;\n"
    "    threadgroup float *Z  = T + n2;\n"
    "    threadgroup float *W  = Z + n2;\n"
    "    threadgroup float *Cr = W + n2;\n"
    "    threadgroup float *Qm = Cr + nns;\n"
    "    threadgroup float *Zm = Qm + 16u;\n"
    "\n"
    "    float loc_mx = 0.0f;\n"
    "    for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "        float av = fabs(a_in[b * n2 + idx]), bv = fabs(b_in[b * n2 + idx]);\n"
    "        if (av > loc_mx) loc_mx = av;\n"
    "        if (bv > loc_mx) loc_mx = bv;\n"
    "    }\n"
    "    float scale = simd_max(loc_mx);\n"
    "    float inv_sc = (scale > 0.0f) ? (1.0f / scale) : 1.0f;\n"
    "    for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "        uint r = idx / N, c = idx - r * N;\n"
    "        S[idx] = a_in[b * n2 + idx] * inv_sc;\n"
    "        T[idx] = b_in[b * n2 + idx] * inv_sc;\n"
    "        Z[idx] = (r == c) ? 1.0f : 0.0f;\n"
    "    }\n"
    "    for (uint idx = sid; idx < nns; idx += 32u) Cr[idx] = c_in[b * nns + idx] * inv_sc;\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Stage 1a: QR of S\n"
    "    for (uint j = 0u; j < N; j++) {\n"
    "        for (uint i = N - 1u; i > j; i--) {\n"
    "            float c = 1.0f, s = 0.0f;\n"
    "            if (sid == 0u) givens_f32(S[(i - 1u) * N + j], S[i * N + j], c, s);\n"
    "            c = simd_broadcast(c, 0u); s = simd_broadcast(s, 0u);\n"
    "            rot_rows_f32_STC(S, T, Cr, N, ns, i - 1u, i, j, 0u, c, s, sid);\n"
    "            if (sid == 0u) S[i * N + j] = 0.0f;\n"
    "        }\n"
    "    }\n"
    "    // Stage 1b: Hessenberg-Triangular reduction\n"
    "    for (uint j = 0u; j + 2u < N; j++) {\n"
    "        for (uint i = N - 1u; i >= j + 2u; i--) {\n"
    "            float c = 1.0f, s = 0.0f;\n"
    "            if (sid == 0u) givens_f32(T[(i - 1u) * N + j], T[i * N + j], c, s);\n"
    "            c = simd_broadcast(c, 0u); s = simd_broadcast(s, 0u);\n"
    "            rot_rows_f32_STC(S, T, Cr, N, ns, i - 1u, i, i - 1u, j, c, s, sid);\n"
    "            if (sid == 0u) T[i * N + j] = 0.0f;\n"
    "            if (sid == 0u) { givens_f32(S[i * N + i], S[i * N + i - 1u], c, s); s = -s; }\n"
    "            c = simd_broadcast(c, 0u); s = simd_broadcast(s, 0u);\n"
    "            rot_cols_f32_STZ(S, T, Z, N, i - 1u, i, i + 1u, N, c, s, sid);\n"
    "            if (sid == 0u) S[i * N + i - 1u] = 0.0f;\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Stage 2: Moler-Stewart implicit double-shift QZ (pure SRAM float32+fma)\n"
    "    float s_nm = 0.0f, t_nm = 0.0f;\n"
    "    for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "        s_nm = fmax(s_nm, fabs(S[idx]));\n"
    "        t_nm = fmax(t_nm, fabs(T[idx]));\n"
    "    }\n"
    "    s_nm = simd_max(s_nm); t_nm = simd_max(t_nm);\n"
    "    float eps_s = 1.2e-7f * (s_nm > 1.0f ? s_nm : 1.0f);\n"
    "    float eps_t = 1.2e-7f * (t_nm > 1.0f ? t_nm : 1.0f);\n"
    "\n"
    "    int ih = int(N) - 1;\n"
    "    uint iter_sd = 0u, tot_it = 0u, max_it = 50u * N;\n"
    "    while (ih >= 0 && tot_it < max_it) {\n"
    "        tot_it++;\n"
    "        int il = ih;\n"
    "        if (sid == 0u) {\n"
    "            while (il > 0) {\n"
    "                float off = fabs(T[il * int(N) + il - 1]);\n"
    "                float dg = fabs(T[(il - 1) * int(N) + il - 1]) + fabs(T[il * int(N) + il]);\n"
    "                if (off <= 1.2e-7f * dg || off <= eps_t) { T[il * int(N) + il - 1] = 0.0f; break; }\n"
    "                il--;\n"
    "            }\n"
    "        }\n"
    "        il = simd_broadcast(il, 0u);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (il == ih) { ih--; iter_sd = 0u; continue; }\n"
    "        if (il + 1 == ih) {\n"
    "            qz_try_split_2x2_f32(S, T, Z, Cr, N, ns, uint(il), eps_s, sid);\n"
    "            ih -= 2; iter_sd = 0u; continue;\n"
    "        }\n"
    "        int zero_s = -1;\n"
    "        if (sid == 0u) {\n"
    "            for (int k = ih; k >= il; k--) {\n"
    "                if (fabs(S[k * int(N) + k]) <= eps_s) { S[k * int(N) + k] = 0.0f; zero_s = k; break; }\n"
    "            }\n"
    "        }\n"
    "        zero_s = simd_broadcast(zero_s, 0u);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (zero_s >= 0) {\n"
    "            for (int k = zero_s; k < ih; k++) {\n"
    "                float c = 1.0f, s = 0.0f;\n"
    "                if (sid == 0u) givens_f32(S[k * int(N) + k + 1], S[(k + 1) * int(N) + k + 1], c, s);\n"
    "                c = simd_broadcast(c, 0u); s = simd_broadcast(s, 0u);\n"
    "                rot_rows_f32_STC(S, T, Cr, N, ns, uint(k), uint(k + 1), uint(k + 1), uint(k > il ? k - 1 : il), c, s, sid);\n"
    "                if (sid == 0u) S[(k + 1) * int(N) + k + 1] = 0.0f;\n"
    "                if (k > il) {\n"
    "                    if (sid == 0u) { givens_f32(T[(k + 1) * int(N) + k], T[(k + 1) * int(N) + k - 1], c, s); s = -s; }\n"
    "                    c = simd_broadcast(c, 0u); s = simd_broadcast(s, 0u);\n"
    "                    rot_cols_f32_STZ(S, T, Z, N, uint(k - 1), uint(k), uint(k + 1), uint(k + 2), c, s, sid);\n"
    "                    if (sid == 0u) T[(k + 1) * int(N) + k - 1] = 0.0f;\n"
    "                }\n"
    "            }\n"
    "            float c = 1.0f, s = 0.0f;\n"
    "            if (sid == 0u) { givens_f32(T[ih * int(N) + ih], T[ih * int(N) + ih - 1], c, s); s = -s; }\n"
    "            c = simd_broadcast(c, 0u); s = simd_broadcast(s, 0u);\n"
    "            rot_cols_f32_STZ(S, T, Z, N, uint(ih - 1), uint(ih), uint(ih), uint(ih + 1), c, s, sid);\n"
    "            if (sid == 0u) T[ih * int(N) + ih - 1] = 0.0f;\n"
    "            ih--; iter_sd = 0u; continue;\n"
    "        }\n"
    "        iter_sd++;\n"
    "        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;\n"
    "        if (sid == 0u) {\n"
    "            if ((iter_sd % 10u) == 0u) {\n"
    "                float s_ad = 0.75f * fabs(T[ih * int(N) + ih - 1]) + 0.25f * fabs(T[(ih - 1) * int(N) + ih - 2]);\n"
    "                float sc0 = S[il * int(N) + il];\n"
    "                v0 = T[il * int(N) + il] / sc0 - s_ad;\n"
    "                v1 = T[(il + 1) * int(N) + il] / sc0;\n"
    "                v2 = 0.0f;\n"
    "            } else {\n"
    "                df2 s11 = df_make(S[(ih - 1) * int(N) + ih - 1]), s12 = df_make(S[(ih - 1) * int(N) + ih]), s22 = df_make(S[ih * int(N) + ih]);\n"
    "                df2 t11 = df_make(T[(ih - 1) * int(N) + ih - 1]), t12 = df_make(T[(ih - 1) * int(N) + ih]), t21 = df_make(T[ih * int(N) + ih - 1]), t22 = df_make(T[ih * int(N) + ih]);\n"
    "                df2 m11 = df_div(t11, s11), m12 = df_div(df_sub(t12, df_mul(m11, s12)), s22);\n"
    "                df2 m21 = df_div(t21, s11), m22 = df_div(df_sub(t22, df_mul(m21, s12)), s22);\n"
    "                df2 tr = df_add(m11, m22), det = df_sub(df_mul(m11, m22), df_mul(m12, m21));\n"
    "                df2 sa0 = df_make(S[il * int(N) + il]), sa1 = df_make(S[(il + 1) * int(N) + il + 1]), s01 = df_make(S[il * int(N) + il + 1]);\n"
    "                df2 a11 = df_div(df_make(T[il * int(N) + il]), sa0), a21 = df_div(df_make(T[(il + 1) * int(N) + il]), sa0);\n"
    "                df2 a12 = df_div(df_sub(df_make(T[il * int(N) + il + 1]), df_mul(a11, s01)), sa1);\n"
    "                df2 a22 = df_div(df_sub(df_make(T[(il + 1) * int(N) + il + 1]), df_mul(a21, s01)), sa1);\n"
    "                df2 a32 = df_div(df_make(T[(il + 2) * int(N) + il + 1]), sa1);\n"
    "                df2 d0 = df_add(df_add(df_mul(df_sub(a11, tr), a11), df_mul(a12, a21)), det);\n"
    "                df2 d1 = df_mul(a21, df_sub(df_add(a11, a22), tr));\n"
    "                df2 d2 = df_mul(a21, a32);\n"
    "                v0 = d0.hi + d0.lo; v1 = d1.hi + d1.lo; v2 = d2.hi + d2.lo;\n"
    "            }\n"
    "        }\n"
    "        for (int k = il; k <= ih - 1; k++) {\n"
    "            int nr = (k + 2 <= ih) ? 3 : 2;\n"
    "            float c1 = 1.0f, s1 = 0.0f, c2 = 1.0f, s2 = 0.0f;\n"
    "            if (nr == 3) {\n"
    "                if (sid == 0u) {\n"
    "                    givens_f32(v1, v2, c2, s2);\n"
    "                    float v1n = fma(c2, v1, s2 * v2);\n"
    "                    givens_f32(v0, v1n, c1, s1);\n"
    "                }\n"
    "                c2 = simd_broadcast(c2, 0u); s2 = simd_broadcast(s2, 0u);\n"
    "                c1 = simd_broadcast(c1, 0u); s1 = simd_broadcast(s1, 0u);\n"
    "                uint cbeg = uint(k > il ? k - 1 : il);\n"
    "                rot_rows_f32_STC(S, T, Cr, N, ns, uint(k + 1), uint(k + 2), uint(k), cbeg, c2, s2, sid);\n"
    "                rot_rows_f32_STC(S, T, Cr, N, ns, uint(k), uint(k + 1), uint(k), cbeg, c1, s1, sid);\n"
    "                if (sid == 0u && k > il) { T[(k + 1) * int(N) + k - 1] = 0.0f; T[(k + 2) * int(N) + k - 1] = 0.0f; }\n"
    "                uint rlim = uint(k + 3 < int(N) ? k + 4 : int(N));\n"
    "                if (sid == 0u) { givens_f32(S[(k + 2) * int(N) + k + 1], S[(k + 2) * int(N) + k], c1, s1); s1 = -s1; }\n"
    "                c1 = simd_broadcast(c1, 0u); s1 = simd_broadcast(s1, 0u);\n"
    "                rot_cols_f32_STZ(S, T, Z, N, uint(k), uint(k + 1), uint(k + 3), rlim, c1, s1, sid);\n"
    "                if (sid == 0u) S[(k + 2) * int(N) + k] = 0.0f;\n"
    "                if (sid == 0u) { givens_f32(S[(k + 2) * int(N) + k + 2], S[(k + 2) * int(N) + k + 1], c2, s2); s2 = -s2; }\n"
    "                c2 = simd_broadcast(c2, 0u); s2 = simd_broadcast(s2, 0u);\n"
    "                rot_cols_f32_STZ(S, T, Z, N, uint(k + 1), uint(k + 2), uint(k + 3), rlim, c2, s2, sid);\n"
    "                if (sid == 0u) S[(k + 2) * int(N) + k + 1] = 0.0f;\n"
    "                if (sid == 0u) { givens_f32(S[(k + 1) * int(N) + k + 1], S[(k + 1) * int(N) + k], c1, s1); s1 = -s1; }\n"
    "                c1 = simd_broadcast(c1, 0u); s1 = simd_broadcast(s1, 0u);\n"
    "                rot_cols_f32_STZ(S, T, Z, N, uint(k), uint(k + 1), uint(k + 2), rlim, c1, s1, sid);\n"
    "                if (sid == 0u) S[(k + 1) * int(N) + k] = 0.0f;\n"
    "                if (sid == 0u) {\n"
    "                    v0 = T[(k + 1) * int(N) + k];\n"
    "                    v1 = T[(k + 2) * int(N) + k];\n"
    "                    v2 = (k + 3 <= ih) ? T[(k + 3) * int(N) + k] : 0.0f;\n"
    "                }\n"
    "            } else {\n"
    "                if (sid == 0u) givens_f32(v0, v1, c1, s1);\n"
    "                c1 = simd_broadcast(c1, 0u); s1 = simd_broadcast(s1, 0u);\n"
    "                uint cbeg = uint(k > il ? k - 1 : il);\n"
    "                rot_rows_f32_STC(S, T, Cr, N, ns, uint(k), uint(k + 1), uint(k), cbeg, c1, s1, sid);\n"
    "                if (sid == 0u && k > il) T[(k + 1) * int(N) + k - 1] = 0.0f;\n"
    "                if (sid == 0u) { givens_f32(S[(k + 1) * int(N) + k + 1], S[(k + 1) * int(N) + k], c2, s2); s2 = -s2; }\n"
    "                c2 = simd_broadcast(c2, 0u); s2 = simd_broadcast(s2, 0u);\n"
    "                rot_cols_f32_STZ(S, T, Z, N, uint(k), uint(k + 1), uint(k + 2), uint(k + 2), c2, s2, sid);\n"
    "                if (sid == 0u) S[(k + 1) * int(N) + k] = 0.0f;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (uint i = 0u; i + 1u < N; i++) {\n"
    "        uint big = 0u;\n"
    "        if (sid == 0u) big = (fabs(T[(i + 1u) * N + i]) > eps_t) ? 1u : 0u;\n"
    "        big = simd_broadcast(big, 0u);\n"
    "        if (big != 0u) {\n"
    "            if (!qz_try_split_2x2_f32(S, T, Z, Cr, N, ns, i, eps_s, sid)) i++;\n"
    "        } else {\n"
    "            if (sid == 0u) T[(i + 1u) * N + i] = 0.0f;\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Stage 3: Bubble-sort stable blocks to top-left\n"
    "    uint b_pos[20], b_sz[20], b_stab[20];\n"
    "    uint n_blk = 0u, n_stable = 0u;\n"
    "    for (uint i = 0u; i < N;) {\n"
    "        uint is2 = 0u, is_st = 0u;\n"
    "        if (sid == 0u) {\n"
    "            if (i + 1u < N && fabs(T[(i + 1u) * N + i]) > eps_t) {\n"
    "                is2 = 1u;\n"
    "                float det_t = T[i * N + i] * T[(i + 1u) * N + i + 1u] - T[i * N + i + 1u] * T[(i + 1u) * N + i];\n"
    "                float det_s = S[i * N + i] * S[(i + 1u) * N + i + 1u];\n"
    "                is_st = (fabs(det_s) > eps_s * eps_s && fabs(det_t) < p.cutoff * p.cutoff * fabs(det_s)) ? 1u : 0u;\n"
    "            } else {\n"
    "                float sv = fabs(S[i * N + i]), tv = fabs(T[i * N + i]);\n"
    "                is_st = (sv > eps_s && tv < p.cutoff * sv) ? 1u : 0u;\n"
    "            }\n"
    "        }\n"
    "        is2 = simd_broadcast(is2, 0u); is_st = simd_broadcast(is_st, 0u);\n"
    "        b_pos[n_blk] = i; b_sz[n_blk] = is2 != 0u ? 2u : 1u; b_stab[n_blk] = is_st;\n"
    "        if (is_st != 0u) n_stable += b_sz[n_blk];\n"
    "        i += b_sz[n_blk]; n_blk++;\n"
    "    }\n"
    "    for (uint pass = 0u; pass < n_blk; pass++) {\n"
    "        uint sw = 0u;\n"
    "        for (uint bl = 0u; bl + 1u < n_blk; bl++) {\n"
    "            if (b_stab[bl] == 0u && b_stab[bl + 1u] != 0u) {\n"
    "                uint k = b_pos[bl], p1 = b_sz[bl], p2 = b_sz[bl + 1u];\n"
    "                qz_swap_blocks_f32(S, T, Z, Cr, Qm, Zm, N, ns, k, p1, p2, sid);\n"
    "                b_sz[bl] = p2; b_sz[bl + 1u] = p1; b_pos[bl + 1u] = k + p2;\n"
    "                b_stab[bl] = 1u; b_stab[bl + 1u] = 0u; sw = 1u;\n"
    "            }\n"
    "        }\n"
    "        if (sw == 0u) break;\n"
    "    }\n"
    "\n"
    "    for (uint idx = sid; idx < n2; idx += 32u) p_out[b * n2 + idx] = 0.0f;\n"
    "    for (uint idx = sid; idx < nns; idx += 32u) q_out[b * nns + idx] = 0.0f;\n"
    "    if ((p.mask & 1u) != 0u && p.irf_h > 0u) {\n"
    "        uint tot_irf = p.irf_h * nns;\n"
    "        for (uint idx = sid; idx < tot_irf; idx += 32u) irf_out[b * tot_irf + idx] = 0.0f;\n"
    "    }\n"
    "    if ((p.mask & 2u) != 0u) for (uint idx = sid; idx < n2; idx += 32u) cov_out[b * n2 + idx] = 0.0f;\n"
    "    if ((p.mask & 4u) != 0u && sid == 0u) { resid_out[b * 2u] = 0.0f; resid_out[b * 2u + 1u] = 0.0f; }\n"
    "    if (n_stable != n1) {\n"
    "        if (sid == 0u) bk_out[b] = (n_stable > n1) ? 1u : 2u;\n"
    "        return;\n"
    "    }\n"
    "\n"
    "    // Stage 4: 100% SRAM Klein inversion, IRF, and Smith-doubling Lyapunov!\n"
    "    // 4a. Solve S_11^{-1} T_11 in-place in T[0..n1*N], S_11^{-1} Cr1 in-place in Cr[0..n1*ns]\n"
    "    uint s_ok = 1u;\n"
    "    if (sid < n1) {\n"
    "        for (int r = int(n1) - 1; r >= 0; r--) {\n"
    "            float acc = T[uint(r) * N + sid];\n"
    "            for (uint c = uint(r) + 1u; c < n1; c++) acc = fma(-S[uint(r) * N + c], T[c * N + sid], acc);\n"
    "            float dg = S[uint(r) * N + uint(r)];\n"
    "            if (fabs(dg) <= eps_s) { s_ok = 0u; break; }\n"
    "            T[uint(r) * N + sid] = acc / dg;\n"
    "        }\n"
    "    }\n"
    "    s_ok = simd_min(s_ok);\n"
    "    if (s_ok == 0u) { if (sid == 0u) bk_out[b] = 2u; return; }\n"
    "    if (sid < ns) {\n"
    "        for (int r = int(n1) - 1; r >= 0; r--) {\n"
    "            float acc = Cr[uint(r) * ns + sid];\n"
    "            for (uint c = uint(r) + 1u; c < n1; c++) acc = fma(-S[uint(r) * N + c], Cr[c * ns + sid], acc);\n"
    "            Cr[uint(r) * ns + sid] = acc / S[uint(r) * N + uint(r)];\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // 4b. Invert Z_11 in SRAM: S = Z_11 (n1 x n1), W = Z_11^{-1} (n1 x n1)\n"
    "    for (uint idx = sid; idx < n1 * n1; idx += 32u) {\n"
    "        uint r = idx / n1, c = idx - r * n1;\n"
    "        S[idx] = Z[r * N + c];\n"
    "        W[idx] = (r == c) ? 1.0f : 0.0f;\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint z_ok = 1u;\n"
    "    for (uint k = 0u; k < n1; k++) {\n"
    "        uint piv = k;\n"
    "        if (sid == 0u) {\n"
    "            float mx = fabs(S[k * n1 + k]);\n"
    "            for (uint r = k + 1u; r < n1; r++) { float av = fabs(S[r * n1 + k]); if (av > mx) { mx = av; piv = r; } }\n"
    "            if (mx < 1e-11f) z_ok = 0u;\n"
    "        }\n"
    "        z_ok = simd_broadcast(z_ok, 0u); piv = simd_broadcast(piv, 0u);\n"
    "        if (z_ok == 0u) break;\n"
    "        if (piv != k && sid < n1) {\n"
    "            float t = S[k * n1 + sid]; S[k * n1 + sid] = S[piv * n1 + sid]; S[piv * n1 + sid] = t;\n"
    "            t = W[k * n1 + sid]; W[k * n1 + sid] = W[piv * n1 + sid]; W[piv * n1 + sid] = t;\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float d = S[k * n1 + k];\n"
    "        if (sid < n1) { S[k * n1 + sid] /= d; W[k * n1 + sid] /= d; }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sid < n1) {\n"
    "            float wk = S[k * n1 + sid], w1k = W[k * n1 + sid];\n"
    "            for (uint r = 0u; r < n1; r++) {\n"
    "                if (r == k) continue;\n"
    "                float f = S[r * n1 + k];\n"
    "                if (f == 0.0f) continue;\n"
    "                S[r * n1 + sid] = fma(-f, wk, S[r * n1 + sid]);\n"
    "                W[r * n1 + sid] = fma(-f, w1k, W[r * n1 + sid]);\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (z_ok == 0u) { if (sid == 0u) bk_out[b] = 2u; return; }\n"
    "\n"
    "    // 4c. Q = Z[:,0:n1] * Cr[0:n1,:] -> S[0..nns-1] -> copy to Cr & q_out\n"
    "    uint out_bad = 0u;\n"
    "    for (uint idx = sid; idx < nns; idx += 32u) {\n"
    "        uint i = idx / ns, j = idx - i * ns;\n"
    "        float acc = 0.0f;\n"
    "        for (uint k = 0u; k < n1; k++) acc = fma(Z[i * N + k], Cr[k * ns + j], acc);\n"
    "        S[idx] = acc;\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint idx = sid; idx < nns; idx += 32u) {\n"
    "        float qv = S[idx];\n"
    "        if (!isfinite(qv)) out_bad = 1u;\n"
    "        Cr[idx] = qv; q_out[b * nns + idx] = qv;\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // 4d. ZW = Z[:,0:n1] * T[0:n1,0:n1] -> S[0..N*n1-1]; P = ZW * W -> T[0..n2-1] & p_out\n"
    "    for (uint idx = sid; idx < N * n1; idx += 32u) {\n"
    "        uint i = idx / n1, j = idx - i * n1;\n"
    "        float acc = 0.0f;\n"
    "        for (uint k = 0u; k < n1; k++) acc = fma(Z[i * N + k], T[k * N + j], acc);\n"
    "        S[idx] = acc;\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "        uint i = idx / N, j = idx - i * N;\n"
    "        float acc = 0.0f;\n"
    "        if (j < n1) for (uint k = 0u; k < n1; k++) acc = fma(S[i * n1 + k], W[k * n1 + j], acc);\n"
    "        if (!isfinite(acc)) out_bad = 1u;\n"
    "        T[idx] = acc;\n"
    "        p_out[b * n2 + idx] = acc;\n"
    "    }\n"
    "    if (sid == 0u) {\n"
    "        bk_out[b] = 0u;\n"
    "        atomic_fetch_add_explicit(&st->aux_count, 1u, memory_order_relaxed);\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // 4e. Optional IRF purely in SRAM (ping-pong Cr / S; T holds P)\n"
    "    if ((p.mask & 1u) != 0u && p.irf_h > 0u) {\n"
    "        uint tot_irf = p.irf_h * nns;\n"
    "        // Save Q in S[nns..] or restore from q_out after? Better: keep Q in Cr, copy to S[0..nns-1] for h=0!\n"
    "        for (uint idx = sid; idx < nns; idx += 32u) irf_out[b * tot_irf + idx] = Cr[idx];\n"
    "        if (p.irf_h > 1u) {\n"
    "            for (uint idx = sid; idx < nns; idx += 32u) {\n"
    "                uint i = idx / ns, j = idx - i * ns;\n"
    "                float acc = 0.0f;\n"
    "                for (uint k = 0u; k < n1; k++) acc = fma(T[i * N + k], Cr[k * ns + j], acc);\n"
    "                S[idx] = acc;\n"
    "                if (!isfinite(acc)) out_bad = 1u;\n"
    "                irf_out[b * tot_irf + nns + idx] = acc;\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            // For h >= 2, use S[0..nns-1] and S[nns..2*nns-1] if 2*nns <= n2, else overwrite Z[:, n1..]?\n"
    "            // Actually Cr is only needed for Q; we can reload Q from q_out if cov/resid needed!\n"
    "            for (uint h = 2u; h < p.irf_h; h++) {\n"
    "                threadgroup float *cur = ((h & 1u) == 0u) ? S : Cr;\n"
    "                threadgroup float *nxt = ((h & 1u) == 0u) ? Cr : S;\n"
    "                for (uint idx = sid; idx < nns; idx += 32u) {\n"
    "                    uint i = idx / ns, j = idx - i * ns;\n"
    "                    float acc = 0.0f;\n"
    "                    for (uint k = 0u; k < n1; k++) acc = fma(T[i * N + k], cur[k * ns + j], acc);\n"
    "                    nxt[idx] = acc;\n"
    "                    if (!isfinite(acc)) out_bad = 1u;\n"
    "                    irf_out[b * tot_irf + h * nns + idx] = acc;\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            if ((p.mask & 6u) != 0u) {\n"
    "                for (uint idx = sid; idx < nns; idx += 32u) Cr[idx] = q_out[b * nns + idx];\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // 4f. Optional Lyapunov Sigma purely in SRAM!\n"
    "    // First build H = [I_n1; Z_21 * Z_11^{-1}] in-place in Z[0..N*n1-1] (then W is free!)\n"
    "    float lyap_res = 0.0f;\n"
    "    if ((p.mask & 2u) != 0u || (p.mask & 4u) != 0u) {\n"
    "        if (sid < N) {\n"
    "            float h_row[20];\n"
    "            if (sid < n1) {\n"
    "                for (uint j = 0u; j < n1; j++) h_row[j] = (sid == j) ? 1.0f : 0.0f;\n"
    "            } else {\n"
    "                for (uint j = 0u; j < n1; j++) {\n"
    "                    float acc = 0.0f;\n"
    "                    for (uint k = 0u; k < n1; k++) acc = fma(Z[sid * N + k], W[k * n1 + j], acc);\n"
    "                    h_row[j] = acc;\n"
    "                }\n"
    "            }\n"
    "            for (uint j = 0u; j < n1; j++) Z[sid * n1 + j] = h_row[j];\n"
    "        }\n"
    "        // S = X (n1 x n1), W = Ak (n1 x n1); T still holds P!\n"
    "        for (uint idx = sid; idx < n1 * n1; idx += 32u) {\n"
    "            uint i = idx / n1, j = idx - i * n1;\n"
    "            W[idx] = T[i * N + j];\n"
    "            float qqt = 0.0f;\n"
    "            for (uint s = 0u; s < ns; s++) qqt = fma(Cr[i * ns + s], Cr[j * ns + s], qqt);\n"
    "            S[idx] = qqt;\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        // Now T is free (P is safely in p_out if resid needed!). Use T for Ak*X and T+n1*n1 or register for Ak^2!\n"
    "        for (uint it = 0u; it < 28u; it++) {\n"
    "            for (uint idx = sid; idx < n1 * n1; idx += 32u) {\n"
    "                uint i = idx / n1, j = idx - i * n1;\n"
    "                float acc = 0.0f;\n"
    "                for (uint k = 0u; k < n1; k++) acc = fma(W[i * n1 + k], S[k * n1 + j], acc);\n"
    "                T[idx] = acc;\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float anm = 0.0f;\n"
    "            // Compute X += T * Ak^T into S, and a2 = Ak * Ak into local row or T[n1*n1..]\n"
    "            // Note: sid < n1 computes full row of Ak^2 in registers -> zero extra SRAM needed!\n"
    "            for (uint idx = sid; idx < n1 * n1; idx += 32u) {\n"
    "                uint i = idx / n1, j = idx - i * n1;\n"
    "                float inc = 0.0f;\n"
    "                for (uint k = 0u; k < n1; k++) inc = fma(T[i * n1 + k], W[j * n1 + k], inc);\n"
    "                S[idx] += inc;\n"
    "            }\n"
    "            float a2_row[20];\n"
    "            if (sid < n1) {\n"
    "                for (uint j = 0u; j < n1; j++) {\n"
    "                    float a2 = 0.0f;\n"
    "                    for (uint k = 0u; k < n1; k++) a2 = fma(W[sid * n1 + k], W[k * n1 + j], a2);\n"
    "                    a2_row[j] = a2;\n"
    "                    anm = fmax(anm, fabs(a2));\n"
    "                }\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (sid < n1) for (uint j = 0u; j < n1; j++) W[sid * n1 + j] = a2_row[j];\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (simd_max(anm) < 1e-10f) break;\n"
    "        }\n"
    "        // W = H * X (N x n1), T = W * H^T = Sigma (N x N)\n"
    "        for (uint idx = sid; idx < N * n1; idx += 32u) {\n"
    "            uint i = idx / n1, j = idx - i * n1;\n"
    "            float acc = 0.0f;\n"
    "            for (uint k = 0u; k < n1; k++) acc = fma(Z[i * n1 + k], S[k * n1 + j], acc);\n"
    "            W[idx] = acc;\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "            uint i = idx / N, j = idx - i * N;\n"
    "            float acc = 0.0f;\n"
    "            for (uint k = 0u; k < n1; k++) acc = fma(W[i * n1 + k], Z[j * n1 + k], acc);\n"
    "            T[idx] = acc;\n"
    "            if ((p.mask & 2u) != 0u) {\n"
    "                if (!isfinite(acc)) out_bad = 1u;\n"
    "                cov_out[b * n2 + idx] = acc;\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if ((p.mask & 4u) != 0u) {\n"
    "            // Reload P into S, compute W = P * Sigma (in S * T), then resid\n"
    "            for (uint idx = sid; idx < n2; idx += 32u) S[idx] = p_out[b * n2 + idx];\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "                uint i = idx / N, j = idx - i * N;\n"
    "                float acc = 0.0f;\n"
    "                for (uint k = 0u; k < n1; k++) acc = fma(S[i * N + k], T[k * N + j], acc);\n"
    "                W[idx] = acc;\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float lmx = 0.0f;\n"
    "            for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "                uint i = idx / N, j = idx - i * N;\n"
    "                float pspt = 0.0f, qqt = 0.0f;\n"
    "                for (uint k = 0u; k < n1; k++) pspt = fma(W[i * N + k], S[j * N + k], pspt);\n"
    "                for (uint s = 0u; s < ns; s++) qqt = fma(Cr[i * ns + s], Cr[j * ns + s], qqt);\n"
    "                lmx = fmax(lmx, fabs(T[idx] - pspt - qqt));\n"
    "            }\n"
    "            lyap_res = simd_max(lmx);\n"
    "        }\n"
    "    }\n"
    "    if ((p.mask & 4u) != 0u) {\n"
    "        for (uint idx = sid; idx < n2; idx += 32u) S[idx] = p_out[b * n2 + idx];\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "            uint i = idx / N, j = idx - i * N;\n"
    "            float acc = 0.0f;\n"
    "            for (uint k = 0u; k < n1; k++) acc = fma(S[i * N + k], S[k * N + j], acc);\n"
    "            W[idx] = acc;\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float rmx = 0.0f;\n"
    "        for (uint idx = sid; idx < n2; idx += 32u) {\n"
    "            uint i = idx / N, j = idx - i * N;\n"
    "            float ap2 = 0.0f, bp = 0.0f;\n"
    "            for (uint k = 0u; k < N; k++) {\n"
    "                ap2 = fma(a_in[b * n2 + i * N + k], W[k * N + j], ap2);\n"
    "                bp  = fma(b_in[b * n2 + i * N + k], S[k * N + j], bp);\n"
    "            }\n"
    "            rmx = fmax(rmx, fabs(ap2 - bp));\n"
    "        }\n"
    "        float re_res = simd_max(rmx);\n"
    "        if (!isfinite(re_res) || !isfinite(lyap_res)) out_bad = 1u;\n"
    "        if (sid == 0u) { resid_out[b * 2u] = re_res; resid_out[b * 2u + 1u] = lyap_res; }\n"
    "    }\n"
    "    if (simd_max(out_bad) != 0u) { if (sid == 0u) st_set(st, ST_RANGE); }\n"
    "    (void)scratch;\n"
    "}\n"
    "\n"
    "// 1-economy-per-TG DSGE QZ kernel for 21 <= N <= 32 (TG = 32, 25 KiB SRAM).\n"
    "kernel void k_dsge_qz_sg32(\n"
    "    device const float *a_in [[buffer(0)]], device const float *b_in [[buffer(1)]],\n"
    "    device const float *c_in [[buffer(2)]], device float *p_out [[buffer(3)]],\n"
    "    device float *q_out [[buffer(4)]], device uint *bk_out [[buffer(5)]],\n"
    "    device float *irf_out [[buffer(6)]], device float *cov_out [[buffer(7)]],\n"
    "    device float *resid_out [[buffer(8)]], device df2 *scratch [[buffer(9)]],\n"
    "    device EconStat *st [[buffer(10)]], constant EconDsgeP &p [[buffer(11)]],\n"
    "    uint tg_id [[threadgroup_position_in_grid]],\n"
    "    uint sid [[thread_index_in_simdgroup]]) {\n"
    "    uint skip = 0u;\n"
    "    if (sid == 0u) skip = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    skip = simd_broadcast(skip, 0u);\n"
    "    if (skip != 0u) return;\n"
    "    uint b = p.b_start + tg_id;\n"
    "    if (b >= p.b_end) return;\n"
    "    threadgroup df2 s_S[1024], s_T[1024], s_Z[1024];\n"
    "    threadgroup df2 s_Qm[16], s_Zm[16];\n"
    "    device df2 *w_dev = scratch + (size_t)tg_id * (size_t)(5u * p.N * p.N);\n"
    "    dsge_qz_sg_core(a_in, b_in, c_in, p_out, q_out, bk_out, irf_out, cov_out,\n"
    "                    resid_out, s_S, s_T, s_Z, s_Qm, s_Zm, w_dev, st, p, b, sid);\n"
    "}\n";

static const char *const k_econ_msl_part3 =
    "// -----------------------------------------------------------------------\n"
    "// Pillar 5: Continuous-Time Achdou-Moll Mean-Field Game (HJB + KFE)\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void k_mfg_val(device const float *a_grid [[buffer(0)]],\n"
    "                      device const float *z_grid [[buffer(1)]],\n"
    "                      device const float *lam [[buffer(2)]],\n"
    "                      device const float *ep [[buffer(3)]],\n"
    "                      device const float *v_init [[buffer(4)]],\n"
    "                      device EconStat *st [[buffer(5)]],\n"
    "                      constant EconMfgP &p [[buffer(6)]],\n"
    "                      uint gid [[thread_position_in_grid]],\n"
    "                      uint gsz [[threads_per_grid]]) {\n"
    "    uint flags = 0u;\n"
    "    uint na = p.na, nz = p.nz, span = p.b_end - p.b_start;\n"
    "    bool shared_mk = (p.mask & 1u) != 0u;\n"
    "    for (uint i = gid; i < na; i += gsz) {\n"
    "        float v = a_grid[i];\n"
    "        if (!isfinite(v)) flags |= ST_NONFIN;\n"
    "        else if (i > 0u) {\n"
    "            float vp = a_grid[i - 1u];\n"
    "            if (isfinite(vp) && !(v > vp)) flags |= ST_RANGE;\n"
    "        }\n"
    "    }\n"
    "    uint z_cnt = shared_mk ? nz : span * nz;\n"
    "    uint z_base = shared_mk ? 0u : p.b_start * nz;\n"
    "    for (uint i = gid; i < z_cnt; i += gsz) {\n"
    "        float v = z_grid[z_base + i];\n"
    "        if (!isfinite(v)) flags |= ST_NONFIN;\n"
    "        else if (!(v > 0.0f)) flags |= ST_RANGE;\n"
    "    }\n"
    "    uint lm_rows = shared_mk ? nz : span * nz;\n"
    "    uint lm_row_base = shared_mk ? 0u : p.b_start * nz;\n"
    "    for (uint r = gid; r < lm_rows; r += gsz) {\n"
    "        uint loc_r = r % nz;\n"
    "        float s = 0.0f, dg = 0.0f; uint rbad = 0u;\n"
    "        for (uint c = 0u; c < nz; c++) {\n"
    "            float v = lam[(lm_row_base + r) * nz + c];\n"
    "            if (!isfinite(v)) { flags |= ST_NONFIN; rbad = 1u; }\n"
    "            else {\n"
    "                if (c != loc_r && v < 0.0f) flags |= ST_RANGE;\n"
    "                if (c == loc_r) { if (v > 1e-6f) flags |= ST_RANGE; dg = fabs(v); }\n"
    "                s += v;\n"
    "            }\n"
    "        }\n"
    "        float sc = dg > 1.0f ? dg : 1.0f;\n"
    "        if (rbad == 0u && fabs(s) > 1e-3f * sc) flags |= ST_RANGE;\n"
    "    }\n"
    "    float a0 = a_grid[0];\n"
    "    for (uint idx = gid; idx < span; idx += gsz) {\n"
    "        uint b = p.b_start + idx;\n"
    "        float rho = ep[b * 4u], gamma = ep[b * 4u + 1u];\n"
    "        float r = ep[b * 4u + 2u], w = ep[b * 4u + 3u];\n"
    "        if (!isfinite(rho) || !isfinite(gamma) || !isfinite(r) || !isfinite(w)) {\n"
    "            flags |= ST_NONFIN;\n"
    "        } else if (!(rho > 0.0f) || !(gamma > 0.0f) || !(w > 0.0f)) {\n"
    "            flags |= ST_RANGE;\n"
    "        } else if (isfinite(a0)) {\n"
    "            uint zb = shared_mk ? 0u : b * nz;\n"
    "            for (uint iz = 0u; iz < nz; iz++) {\n"
    "                float zv = z_grid[zb + iz];\n"
    "                if (isfinite(zv) && zv > 0.0f) {\n"
    "                    float inc0 = r * a0 + w * zv;\n"
    "                    if (!isfinite(inc0) || !(inc0 > 0.0f)) flags |= ST_RANGE;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if ((p.mask & 4u) != 0u) {\n"
    "        uint nza = nz * na;\n"
    "        uint tot = span * nza, base = p.b_start * nza;\n"
    "        for (uint i = gid; i < tot; i += gsz) {\n"
    "            if (!isfinite(v_init[base + i])) flags |= ST_NONFIN;\n"
    "        }\n"
    "    }\n"
    "    if (flags != 0u) st_set(st, flags);\n"
    "}\n"
    "\n"
    "// 8-subdomain Block-SPIKE exact df2 Block-Thomas Mean-Field Game kernels\n"
    "// (na <= 512, nz <= 4, TG = 32 = 1 simdgroup = 1 economy = 8 quads x 4 shocks!)\n"
    "// 8x shorter serial chain (m <= 64), 8x more concurrent simdgroups (12.8-51.2/core),\n"
    "// 100% scalar-register unrolled (ZERO thread arrays), 100% 128B coalesced scratch,\n"
    "// ZERO barriers inside HJB/KFE solves (all 8 quads communicate via simd_shuffle!).\n"
    "inline df2 df_shuf(df2 v, uint idx) {\n"
    "    return {simd_shuffle(v.hi, idx), simd_shuffle(v.lo, idx)};\n"
    "}\n"
    "inline void mfg_inv4_df2_unrolled(df2 D0, df2 D1, df2 D2, df2 D3,\n"
    "                                  thread df2 &I0, thread df2 &I1,\n"
    "                                  thread df2 &I2, thread df2 &I3,\n"
    "                                  uint iz, uint sg_base, thread uint &bad) {\n"
    "    I0 = (iz == 0u) ? df2{1.0f, 0.0f} : df2{0.0f, 0.0f};\n"
    "    I1 = (iz == 1u) ? df2{1.0f, 0.0f} : df2{0.0f, 0.0f};\n"
    "    I2 = (iz == 2u) ? df2{1.0f, 0.0f} : df2{0.0f, 0.0f};\n"
    "    I3 = (iz == 3u) ? df2{1.0f, 0.0f} : df2{0.0f, 0.0f};\n"
    "    // Pivot k = 0\n"
    "    {\n"
    "        uint lk = sg_base;\n"
    "        df2 piv = df_shuf(D0, lk);\n"
    "        if (!(piv.hi > 1e-30f) || !isfinite(piv.hi)) { bad = 1u; return; }\n"
    "        df2 ip = df_recip(piv);\n"
    "        if (iz == 0u) { D1 = df_mul(D1, ip); D2 = df_mul(D2, ip); D3 = df_mul(D3, ip); I0 = df_mul(I0, ip); }\n"
    "        df2 d1 = df_shuf(D1, lk), d2 = df_shuf(D2, lk), d3 = df_shuf(D3, lk), i0 = df_shuf(I0, lk);\n"
    "        if (iz != 0u) {\n"
    "            df2 f = D0;\n"
    "            D1 = df_sub_fast(D1, df_mul(f, d1)); D2 = df_sub_fast(D2, df_mul(f, d2));\n"
    "            D3 = df_sub_fast(D3, df_mul(f, d3)); I0 = df_sub_fast(I0, df_mul(f, i0));\n"
    "        }\n"
    "    }\n"
    "    // Pivot k = 1\n"
    "    {\n"
    "        uint lk = sg_base + 1u;\n"
    "        df2 piv = df_shuf(D1, lk);\n"
    "        if (!(piv.hi > 1e-30f) || !isfinite(piv.hi)) { bad = 1u; return; }\n"
    "        df2 ip = df_recip(piv);\n"
    "        if (iz == 1u) { D2 = df_mul(D2, ip); D3 = df_mul(D3, ip); I0 = df_mul(I0, ip); I1 = df_mul(I1, ip); }\n"
    "        df2 d2 = df_shuf(D2, lk), d3 = df_shuf(D3, lk), i0 = df_shuf(I0, lk), i1 = df_shuf(I1, lk);\n"
    "        if (iz != 1u) {\n"
    "            df2 f = D1;\n"
    "            D2 = df_sub_fast(D2, df_mul(f, d2)); D3 = df_sub_fast(D3, df_mul(f, d3));\n"
    "            I0 = df_sub_fast(I0, df_mul(f, i0)); I1 = df_sub_fast(I1, df_mul(f, i1));\n"
    "        }\n"
    "    }\n"
    "    // Pivot k = 2\n"
    "    {\n"
    "        uint lk = sg_base + 2u;\n"
    "        df2 piv = df_shuf(D2, lk);\n"
    "        if (!(piv.hi > 1e-30f) || !isfinite(piv.hi)) { bad = 1u; return; }\n"
    "        df2 ip = df_recip(piv);\n"
    "        if (iz == 2u) { D3 = df_mul(D3, ip); I0 = df_mul(I0, ip); I1 = df_mul(I1, ip); I2 = df_mul(I2, ip); }\n"
    "        df2 d3 = df_shuf(D3, lk), i0 = df_shuf(I0, lk), i1 = df_shuf(I1, lk), i2 = df_shuf(I2, lk);\n"
    "        if (iz != 2u) {\n"
    "            df2 f = D2;\n"
    "            D3 = df_sub_fast(D3, df_mul(f, d3));\n"
    "            I0 = df_sub_fast(I0, df_mul(f, i0)); I1 = df_sub_fast(I1, df_mul(f, i1)); I2 = df_sub_fast(I2, df_mul(f, i2));\n"
    "        }\n"
    "    }\n"
    "    // Pivot k = 3\n"
    "    {\n"
    "        uint lk = sg_base + 3u;\n"
    "        df2 piv = df_shuf(D3, lk);\n"
    "        if (!(piv.hi > 1e-30f) || !isfinite(piv.hi)) { bad = 1u; return; }\n"
    "        df2 ip = df_recip(piv);\n"
    "        if (iz == 3u) { I0 = df_mul(I0, ip); I1 = df_mul(I1, ip); I2 = df_mul(I2, ip); I3 = df_mul(I3, ip); }\n"
    "        df2 i0 = df_shuf(I0, lk), i1 = df_shuf(I1, lk), i2 = df_shuf(I2, lk), i3 = df_shuf(I3, lk);\n"
    "        if (iz != 3u) {\n"
    "            df2 f = D3;\n"
    "            I0 = df_sub_fast(I0, df_mul(f, i0)); I1 = df_sub_fast(I1, df_mul(f, i1));\n"
    "            I2 = df_sub_fast(I2, df_mul(f, i2)); I3 = df_sub_fast(I3, df_mul(f, i3));\n"
    "        }\n"
    "    }\n"
    "}\n"
    "inline void mfg_inv4_f32_unrolled(float D0, float D1, float D2, float D3,\n"
    "                                  thread float &I0, thread float &I1,\n"
    "                                  thread float &I2, thread float &I3,\n"
    "                                  uint iz, uint sg_base, thread uint &bad) {\n"
    "    I0 = (iz == 0u) ? 1.0f : 0.0f; I1 = (iz == 1u) ? 1.0f : 0.0f;\n"
    "    I2 = (iz == 2u) ? 1.0f : 0.0f; I3 = (iz == 3u) ? 1.0f : 0.0f;\n"
    "    { uint lk = sg_base; float pv = simd_shuffle(D0, lk);\n"
    "      if (!(pv > 1e-30f) || !isfinite(pv)) { bad = 1u; return; }\n"
    "      if (iz == 0u) { D1 /= pv; D2 /= pv; D3 /= pv; I0 /= pv; }\n"
    "      float d1 = simd_shuffle(D1, lk), d2 = simd_shuffle(D2, lk), d3 = simd_shuffle(D3, lk), i0 = simd_shuffle(I0, lk);\n"
    "      if (iz != 0u) { float f = D0; D1 -= f*d1; D2 -= f*d2; D3 -= f*d3; I0 -= f*i0; } }\n"
    "    { uint lk = sg_base + 1u; float pv = simd_shuffle(D1, lk);\n"
    "      if (!(pv > 1e-30f) || !isfinite(pv)) { bad = 1u; return; }\n"
    "      if (iz == 1u) { D2 /= pv; D3 /= pv; I0 /= pv; I1 /= pv; }\n"
    "      float d2 = simd_shuffle(D2, lk), d3 = simd_shuffle(D3, lk), i0 = simd_shuffle(I0, lk), i1 = simd_shuffle(I1, lk);\n"
    "      if (iz != 1u) { float f = D1; D2 -= f*d2; D3 -= f*d3; I0 -= f*i0; I1 -= f*i1; } }\n"
    "    { uint lk = sg_base + 2u; float pv = simd_shuffle(D2, lk);\n"
    "      if (!(pv > 1e-30f) || !isfinite(pv)) { bad = 1u; return; }\n"
    "      if (iz == 2u) { D3 /= pv; I0 /= pv; I1 /= pv; I2 /= pv; }\n"
    "      float d3 = simd_shuffle(D3, lk), i0 = simd_shuffle(I0, lk), i1 = simd_shuffle(I1, lk), i2 = simd_shuffle(I2, lk);\n"
    "      if (iz != 2u) { float f = D2; D3 -= f*d3; I0 -= f*i0; I1 -= f*i1; I2 -= f*i2; } }\n"
    "    { uint lk = sg_base + 3u; float pv = simd_shuffle(D3, lk);\n"
    "      if (!(pv > 1e-30f) || !isfinite(pv)) { bad = 1u; return; }\n"
    "      if (iz == 3u) { I0 /= pv; I1 /= pv; I2 /= pv; I3 /= pv; }\n"
    "      float i0 = simd_shuffle(I0, lk), i1 = simd_shuffle(I1, lk), i2 = simd_shuffle(I2, lk), i3 = simd_shuffle(I3, lk);\n"
    "      if (iz != 3u) { float f = D3; I0 -= f*i0; I1 -= f*i1; I2 -= f*i2; I3 -= f*i3; } }\n"
    "}\n"
    "inline df2 df_mv4(df2 a0, df2 a1, df2 a2, df2 a3, df2 v, uint base) {\n"
    "    return df_add_fast(\n"
    "        df_add_fast(df_mul(a0, df_shuf(v, base)),      df_mul(a1, df_shuf(v, base + 1u))),\n"
    "        df_add_fast(df_mul(a2, df_shuf(v, base + 2u)), df_mul(a3, df_shuf(v, base + 3u))));\n"
    "}\n"
    "inline void df_mm4(df2 a0, df2 a1, df2 a2, df2 a3,\n"
    "                   df2 b0, df2 b1, df2 b2, df2 b3, uint base,\n"
    "                   thread df2 &c0, thread df2 &c1, thread df2 &c2, thread df2 &c3) {\n"
    "    c0 = df_mv4(a0, a1, a2, a3, b0, base);\n"
    "    c1 = df_mv4(a0, a1, a2, a3, b1, base);\n"
    "    c2 = df_mv4(a0, a1, a2, a3, b2, base);\n"
    "    c3 = df_mv4(a0, a1, a2, a3, b3, base);\n"
    "}\n"
    "inline float f_mv4(float a0, float a1, float a2, float a3, float v, uint base) {\n"
    "    return fma(a0, simd_shuffle(v, base),\n"
    "           fma(a1, simd_shuffle(v, base + 1u),\n"
    "           fma(a2, simd_shuffle(v, base + 2u),\n"
    "               a3 * simd_shuffle(v, base + 3u))));\n"
    "}\n"
    "inline void f_mm4(float a0, float a1, float a2, float a3,\n"
    "                  float b0, float b1, float b2, float b3, uint base,\n"
    "                  thread float &c0, thread float &c1, thread float &c2, thread float &c3) {\n"
    "    c0 = f_mv4(a0, a1, a2, a3, b0, base);\n"
    "    c1 = f_mv4(a0, a1, a2, a3, b1, base);\n"
    "    c2 = f_mv4(a0, a1, a2, a3, b2, base);\n"
    "    c3 = f_mv4(a0, a1, a2, a3, b3, base);\n"
    "}\n"
    "\n"
    "kernel void k_mfg_hjb_sram(device const float *a_grid [[buffer(0)]],\n"
    "                           device const float *z_grid [[buffer(1)]],\n"
    "                           device const float *lam [[buffer(2)]],\n"
    "                           device const float *ep [[buffer(3)]],\n"
    "                           device const float *v_init [[buffer(4)]],\n"
    "                           device float *v_out [[buffer(5)]],\n"
    "                           device float *c_out [[buffer(6)]],\n"
    "                           device float *s_out [[buffer(7)]],\n"
    "                           device float *resid_out [[buffer(8)]],\n"
    "                           device float *scratch [[buffer(9)]],\n"
    "                           device EconStat *st [[buffer(10)]],\n"
    "                           constant EconMfgP &p [[buffer(11)]],\n"
    "                           uint tg_id [[threadgroup_position_in_grid]],\n"
    "                           uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (sid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup float s_a[512];\n"
    "    uint na = p.na, nz = p.nz, nza = nz * na;\n"
    "    for (uint i = sid; i < na; i += 32u) s_a[i] = a_grid[i];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    uint b = p.b_start + tg_id;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint p_id = sid >> 2;\n"
    "    uint iz = sid & 3u;\n"
    "    uint sg_base = sid & ~3u;\n"
    "    uint i0 = (p_id * na) >> 3;\n"
    "    uint i1 = ((p_id + 1u) * na) >> 3;\n"
    "    uint len = i1 - i0;\n"
    "    uint max_m = (na + 7u) >> 3;\n"
    "    bool active = (iz < nz);\n"
    "    bool shared_mk = (p.mask & 1u) != 0u;\n"
    "    bool fixed_it  = (p.mask & 2u) != 0u;\n"
    "    bool has_init  = (p.mask & 4u) != 0u;\n"
    "\n"
    "    float rho = ep[b * 4u], gamma = ep[b * 4u + 1u];\n"
    "    float r = ep[b * 4u + 2u], w = ep[b * 4u + 3u];\n"
    "    float inv_g = 1.0f / gamma, inv_dt = 1.0f / p.dt_hjb, omg = 1.0f - gamma;\n"
    "    if (!isfinite(inv_g) || !(inv_g > 0.0f) || !isfinite(inv_dt) || !(inv_dt > 0.0f)) {\n"
    "        if (sid == 0u) st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "    uint gm = crra_mode(gamma);\n"
    "    float z_val = active ? z_grid[(shared_mk ? 0u : b * nz) + iz] : 1.0f;\n"
    "\n"
    "    float Lr0 = 0.0f, Lr1 = 0.0f, Lr2 = 0.0f, Lr3 = 0.0f;\n"
    "    float Lc0 = 0.0f, Lc1 = 0.0f, Lc2 = 0.0f, Lc3 = 0.0f;\n"
    "    if (active) {\n"
    "        uint lb = shared_mk ? 0u : b * nz * nz;\n"
    "        float v0 = (0u < nz && iz != 0u) ? lam[lb + iz * nz + 0u] : 0.0f;\n"
    "        float v1 = (1u < nz && iz != 1u) ? lam[lb + iz * nz + 1u] : 0.0f;\n"
    "        float v2 = (2u < nz && iz != 2u) ? lam[lb + iz * nz + 2u] : 0.0f;\n"
    "        float v3 = (3u < nz && iz != 3u) ? lam[lb + iz * nz + 3u] : 0.0f;\n"
    "        float diag = -(v0 + v1 + v2 + v3);\n"
    "        Lr0 = (iz == 0u) ? diag : v0; Lr1 = (iz == 1u) ? diag : v1;\n"
    "        Lr2 = (iz == 2u) ? diag : v2; Lr3 = (iz == 3u) ? diag : v3;\n"
    "        Lc0 = (iz == 0u) ? diag : ((0u < nz) ? lam[lb + 0u * nz + iz] : 0.0f);\n"
    "        Lc1 = (iz == 1u) ? diag : ((1u < nz) ? lam[lb + 1u * nz + iz] : 0.0f);\n"
    "        Lc2 = (iz == 2u) ? diag : ((2u < nz) ? lam[lb + 2u * nz + iz] : 0.0f);\n"
    "        Lc3 = (iz == 3u) ? diag : ((3u < nz) ? lam[lb + 3u * nz + iz] : 0.0f);\n"
    "    }\n"
    "\n"
    "    // Coalesced per-economy scratch (30 * max_m * 32 floats):\n"
    "    // v_hi, v_lo, y_hi, y_lo, la_b, ua_b (each s_m), W_hi/lo, SL_hi/lo, SR_hi/lo (each 4*s_m)\n"
    "    uint s_m = max_m * 32u;\n"
    "    device float *sc_e  = scratch + (size_t)tg_id * (size_t)(30u * s_m);\n"
    "    device float *v_hi  = sc_e;\n"
    "    device float *v_lo  = v_hi  + s_m;\n"
    "    device float *y_hi  = v_lo  + s_m;\n"
    "    device float *y_lo  = y_hi  + s_m;\n"
    "    device float *la_b  = y_lo  + s_m;\n"
    "    device float *ua_b  = la_b  + s_m;\n"
    "    device float *W_hi  = ua_b  + s_m;\n"
    "    device float *W_lo  = W_hi  + 4u * s_m;\n"
    "    device float *SL_hi = W_lo  + 4u * s_m;\n"
    "    device float *SL_lo = SL_hi + 4u * s_m;\n"
    "    device float *SR_hi = SL_lo + 4u * s_m;\n"
    "    device float *SR_lo = SR_hi + 4u * s_m;\n"
    "\n"
    "    uint bad = 0u;\n"
    "    if (active) {\n"
    "        for (uint k = 0u; k < len; k++) {\n"
    "            uint i = i0 + k;\n"
    "            float v0;\n"
    "            if (has_init) v0 = v_init[b * nza + iz * na + i];\n"
    "            else {\n"
    "                float inc = r * s_a[i] + w * z_val;\n"
    "                if (inc < 1e-12f) inc = 1e-12f;\n"
    "                v0 = crra_util_m(inc, gamma, omg, gm) / rho;\n"
    "            }\n"
    "            if (!isfinite(v0)) bad = 1u;\n"
    "            v_hi[k * 32u + sid] = v0;\n"
    "            v_lo[k * 32u + sid] = 0.0f;\n"
    "        }\n"
    "    }\n"
    "    if (simd_max(bad) != 0u) { if (sid == 0u) st_set(st, ST_RANGE); return; }\n"
    "\n"
    "    // --- Phase A: Implicit Upwind HJB via 8-subdomain df2 Block-SPIKE ---\n"
    "    uint it_used = 0u;\n"
    "    df2 rho_idt = df_two_sum(rho, inv_dt);\n"
    "    for (uint it = 0u; it < p.max_hjb; it++) {\n"
    "        it_used = it + 1u;\n"
    "        // Exchange ghost boundary V values across the 8 quads via simd_shuffle\n"
    "        df2 v_first = active ? df2{v_hi[sid], v_lo[sid]} : df2{0.0f, 0.0f};\n"
    "        df2 v_last  = active ? df2{v_hi[(len - 1u) * 32u + sid], v_lo[(len - 1u) * 32u + sid]} : df2{0.0f, 0.0f};\n"
    "        df2 v_prev  = (p_id > 0u) ? df_shuf(v_last,  (p_id - 1u) * 4u + iz) : df2{0.0f, 0.0f};\n"
    "        df2 v_rgh   = (p_id < 7u) ? df_shuf(v_first, (p_id + 1u) * 4u + iz) : df2{0.0f, 0.0f};\n"
    "        df2 v_cur   = v_first;\n"
    "\n"
    "        // A1. Local forward Block-Thomas + Z^L spike propagation (all 8 quads in parallel)\n"
    "        df2 y_prev = {0.0f, 0.0f};\n"
    "        df2 W0 = {0.0f, 0.0f}, W1 = {0.0f, 0.0f}, W2 = {0.0f, 0.0f}, W3 = {0.0f, 0.0f};\n"
    "        df2 ZL0 = {0.0f, 0.0f}, ZL1 = {0.0f, 0.0f}, ZL2 = {0.0f, 0.0f}, ZL3 = {0.0f, 0.0f};\n"
    "        df2 SR0 = {0.0f, 0.0f}, SR1 = {0.0f, 0.0f}, SR2 = {0.0f, 0.0f}, SR3 = {0.0f, 0.0f};\n"
    "        for (uint k = 0u; k < max_m; k++) {\n"
    "            bool in_k = (k < len);\n"
    "            bool act_k = active && in_k;\n"
    "            uint i = in_k ? (i0 + k) : 0u;\n"
    "            df2 v_nxt = (act_k) ? ((k + 1u < len) ? df2{v_hi[(k + 1u) * 32u + sid], v_lo[(k + 1u) * 32u + sid]} : v_rgh) : df2{0.0f, 0.0f};\n"
    "            float lp = 0.0f, up = 0.0f;\n"
    "            df2 rhs_r = {0.0f, 0.0f};\n"
    "            if (act_k) {\n"
    "                float ai = s_a[i];\n"
    "                float daf = (i + 1u < na) ? (s_a[i + 1u] - ai) : 1.0f;\n"
    "                float dab = (i > 0u) ? (ai - s_a[i - 1u]) : 1.0f;\n"
    "                float inc = r * ai + w * z_val;\n"
    "                float c0 = inc > 1e-12f ? inc : 1e-12f;\n"
    "                float mu0 = crra_mu_m(c0, gamma, gm);\n"
    "                df2 df_f = df_sub_fast(v_nxt, v_cur);\n"
    "                df2 df_b = df_sub_fast(v_cur, v_prev);\n"
    "                float dvf = (i + 1u < na) ? ((df_f.hi + df_f.lo) / daf) : mu0;\n"
    "                float dvb = (i > 0u) ? ((df_b.hi + df_b.lo) / dab) : mu0;\n"
    "                float cf = crra_inv_mu_m(dvf > 1e-12f ? dvf : 1e-12f, inv_g, gm);\n"
    "                float cb = crra_inv_mu_m(dvb > 1e-12f ? dvb : 1e-12f, inv_g, gm);\n"
    "                float sf = (i + 1u < na) ? (inc - cf) : 0.0f;\n"
    "                float sb = (i > 0u) ? (inc - cb) : 0.0f;\n"
    "                bool uf = (sf > 0.0f), ub = (sb < 0.0f);\n"
    "                if (uf && ub) {\n"
    "                    float hf = crra_util_m(cf, gamma, omg, gm) + dvf * sf;\n"
    "                    float hb = crra_util_m(cb, gamma, omg, gm) + dvb * sb;\n"
    "                    if (hf >= hb) ub = false; else uf = false;\n"
    "                }\n"
    "                float cs = uf ? cf : (ub ? cb : c0);\n"
    "                lp = ub ? (-sb) / dab : 0.0f;\n"
    "                up = uf ? sf / daf : 0.0f;\n"
    "                rhs_r = df_add_fast(df_make(crra_util_m(cs, gamma, omg, gm)), df_mul(df_make(inv_dt), v_cur));\n"
    "                if (k > 0u) rhs_r = df_add_fast(rhs_r, df_mul(df_make(lp), y_prev));\n"
    "            }\n"
    "            df2 diag_add = act_k ? df_add_fast(rho_idt, df_two_sum(lp, up)) : df2{1.0f, 0.0f};\n"
    "            df2 D0 = act_k ? df_make(-Lr0) : df2{0.0f, 0.0f};\n"
    "            df2 D1 = act_k ? df_make(-Lr1) : df2{0.0f, 0.0f};\n"
    "            df2 D2 = act_k ? df_make(-Lr2) : df2{0.0f, 0.0f};\n"
    "            df2 D3 = act_k ? df_make(-Lr3) : df2{0.0f, 0.0f};\n"
    "            if (iz == 0u) D0 = df_add_fast(D0, diag_add);\n"
    "            if (iz == 1u) D1 = df_add_fast(D1, diag_add);\n"
    "            if (iz == 2u) D2 = df_add_fast(D2, diag_add);\n"
    "            if (iz == 3u) D3 = df_add_fast(D3, diag_add);\n"
    "            if (k > 0u && act_k) {\n"
    "                df2 dlp = df_make(lp);\n"
    "                D0 = df_add_fast(D0, df_mul(dlp, W0)); D1 = df_add_fast(D1, df_mul(dlp, W1));\n"
    "                D2 = df_add_fast(D2, df_mul(dlp, W2)); D3 = df_add_fast(D3, df_mul(dlp, W3));\n"
    "            }\n"
    "            df2 I0, I1, I2, I3;\n"
    "            mfg_inv4_df2_unrolled(D0, D1, D2, D3, I0, I1, I2, I3, iz, sg_base, bad);\n"
    "            df2 yi = df_mv4(I0, I1, I2, I3, rhs_r, sg_base);\n"
    "            if (act_k) {\n"
    "                y_hi[k * 32u + sid] = yi.hi;\n"
    "                y_lo[k * 32u + sid] = yi.lo;\n"
    "            }\n"
    "            y_prev = yi;\n"
    "            if (p_id > 0u && in_k) {\n"
    "                if (k == 0u) {\n"
    "                    float l0 = simd_shuffle(lp, sg_base), l1 = simd_shuffle(lp, sg_base + 1u);\n"
    "                    float l2 = simd_shuffle(lp, sg_base + 2u), l3 = simd_shuffle(lp, sg_base + 3u);\n"
    "                    ZL0 = df_neg(df_mul(I0, df_make(l0))); ZL1 = df_neg(df_mul(I1, df_make(l1)));\n"
    "                    ZL2 = df_neg(df_mul(I2, df_make(l2))); ZL3 = df_neg(df_mul(I3, df_make(l3)));\n"
    "                } else {\n"
    "                    df2 dlp = df_make(lp);\n"
    "                    df2 t0 = df_mul(dlp, ZL0), t1 = df_mul(dlp, ZL1), t2 = df_mul(dlp, ZL2), t3 = df_mul(dlp, ZL3);\n"
    "                    df_mm4(I0, I1, I2, I3, t0, t1, t2, t3, sg_base, ZL0, ZL1, ZL2, ZL3);\n"
    "                }\n"
    "                if (act_k) {\n"
    "                    uint wi0 = k * 128u + sid;\n"
    "                    SL_hi[wi0]       = ZL0.hi; SL_lo[wi0]       = ZL0.lo;\n"
    "                    SL_hi[wi0 + 32u] = ZL1.hi; SL_lo[wi0 + 32u] = ZL1.lo;\n"
    "                    SL_hi[wi0 + 64u] = ZL2.hi; SL_lo[wi0 + 64u] = ZL2.lo;\n"
    "                    SL_hi[wi0 + 96u] = ZL3.hi; SL_lo[wi0 + 96u] = ZL3.lo;\n"
    "                }\n"
    "            }\n"
    "            if (in_k) {\n"
    "                float u0 = simd_shuffle(up, sg_base), u1 = simd_shuffle(up, sg_base + 1u);\n"
    "                float u2 = simd_shuffle(up, sg_base + 2u), u3 = simd_shuffle(up, sg_base + 3u);\n"
    "                W0 = df_neg(df_mul(I0, df_make(u0))); W1 = df_neg(df_mul(I1, df_make(u1)));\n"
    "                W2 = df_neg(df_mul(I2, df_make(u2))); W3 = df_neg(df_mul(I3, df_make(u3)));\n"
    "                if (k + 1u < len) {\n"
    "                    if (act_k) {\n"
    "                        uint wi0 = k * 128u + sid;\n"
    "                        W_hi[wi0]       = W0.hi; W_lo[wi0]       = W0.lo;\n"
    "                        W_hi[wi0 + 32u] = W1.hi; W_lo[wi0 + 32u] = W1.lo;\n"
    "                        W_hi[wi0 + 64u] = W2.hi; W_lo[wi0 + 64u] = W2.lo;\n"
    "                        W_hi[wi0 + 96u] = W3.hi; W_lo[wi0 + 96u] = W3.lo;\n"
    "                    }\n"
    "                } else if (p_id < 7u) {\n"
    "                    SR0 = W0; SR1 = W1; SR2 = W2; SR3 = W3;\n"
    "                }\n"
    "            }\n"
    "            v_prev = v_cur; v_cur = v_nxt;\n"
    "        }\n"
    "        if (simd_max(bad) != 0u) { if (sid == 0u) st_set(st, ST_RANGE); return; }\n"
    "\n"
    "        // A2. Local backward sub for x0, SL, SR (all 8 quads in parallel)\n"
    "        df2 x_nxt = {0.0f, 0.0f};\n"
    "        df2 SL_bot0 = {0.0f, 0.0f}, SL_bot1 = {0.0f, 0.0f}, SL_bot2 = {0.0f, 0.0f}, SL_bot3 = {0.0f, 0.0f};\n"
    "        df2 SR_bot0 = {0.0f, 0.0f}, SR_bot1 = {0.0f, 0.0f}, SR_bot2 = {0.0f, 0.0f}, SR_bot3 = {0.0f, 0.0f};\n"
    "        df2 SL_top0 = {0.0f, 0.0f}, SL_top1 = {0.0f, 0.0f}, SL_top2 = {0.0f, 0.0f}, SL_top3 = {0.0f, 0.0f};\n"
    "        df2 SR_top0 = {0.0f, 0.0f}, SR_top1 = {0.0f, 0.0f}, SR_top2 = {0.0f, 0.0f}, SR_top3 = {0.0f, 0.0f};\n"
    "        df2 u0_v = {0.0f, 0.0f}, v0_v = {0.0f, 0.0f};\n"
    "        df2 SLc0 = {0.0f, 0.0f}, SLc1 = {0.0f, 0.0f}, SLc2 = {0.0f, 0.0f}, SLc3 = {0.0f, 0.0f};\n"
    "        df2 SRc0 = SR0, SRc1 = SR1, SRc2 = SR2, SRc3 = SR3;\n"
    "        for (int kk = int(max_m) - 1; kk >= 0; kk--) {\n"
    "            uint k = uint(kk);\n"
    "            bool in_k = (k < len);\n"
    "            bool act_k = active && in_k;\n"
    "            uint idx_k = k * 32u + sid;\n"
    "            uint wi0 = k * 128u + sid;\n"
    "            df2 xi = act_k ? df2{y_hi[idx_k], y_lo[idx_k]} : df2{0.0f, 0.0f};\n"
    "            if (in_k && k + 1u == len) {\n"
    "                if (p_id > 0u && act_k) {\n"
    "                    SLc0 = {SL_hi[wi0], SL_lo[wi0]}; SLc1 = {SL_hi[wi0+32u], SL_lo[wi0+32u]};\n"
    "                    SLc2 = {SL_hi[wi0+64u], SL_lo[wi0+64u]}; SLc3 = {SL_hi[wi0+96u], SL_lo[wi0+96u]};\n"
    "                }\n"
    "                if (p_id < 7u && act_k) {\n"
    "                    SR_hi[wi0] = SRc0.hi; SR_lo[wi0] = SRc0.lo;\n"
    "                    SR_hi[wi0+32u] = SRc1.hi; SR_lo[wi0+32u] = SRc1.lo;\n"
    "                    SR_hi[wi0+64u] = SRc2.hi; SR_lo[wi0+64u] = SRc2.lo;\n"
    "                    SR_hi[wi0+96u] = SRc3.hi; SR_lo[wi0+96u] = SRc3.lo;\n"
    "                }\n"
    "                v0_v = xi;\n"
    "                SL_bot0 = SLc0; SL_bot1 = SLc1; SL_bot2 = SLc2; SL_bot3 = SLc3;\n"
    "                SR_bot0 = SRc0; SR_bot1 = SRc1; SR_bot2 = SRc2; SR_bot3 = SRc3;\n"
    "            } else if (in_k) {\n"
    "                df2 w0 = act_k ? df2{W_hi[wi0], W_lo[wi0]} : df2{0.0f, 0.0f};\n"
    "                df2 w1 = act_k ? df2{W_hi[wi0+32u], W_lo[wi0+32u]} : df2{0.0f, 0.0f};\n"
    "                df2 w2 = act_k ? df2{W_hi[wi0+64u], W_lo[wi0+64u]} : df2{0.0f, 0.0f};\n"
    "                df2 w3 = act_k ? df2{W_hi[wi0+96u], W_lo[wi0+96u]} : df2{0.0f, 0.0f};\n"
    "                xi = df_sub_fast(xi, df_mv4(w0, w1, w2, w3, x_nxt, sg_base));\n"
    "                if (act_k) { y_hi[idx_k] = xi.hi; y_lo[idx_k] = xi.lo; }\n"
    "                if (p_id > 0u) {\n"
    "                    df2 z0 = act_k ? df2{SL_hi[wi0], SL_lo[wi0]} : df2{0.0f, 0.0f};\n"
    "                    df2 z1 = act_k ? df2{SL_hi[wi0+32u], SL_lo[wi0+32u]} : df2{0.0f, 0.0f};\n"
    "                    df2 z2 = act_k ? df2{SL_hi[wi0+64u], SL_lo[wi0+64u]} : df2{0.0f, 0.0f};\n"
    "                    df2 z3 = act_k ? df2{SL_hi[wi0+96u], SL_lo[wi0+96u]} : df2{0.0f, 0.0f};\n"
    "                    df2 p0, p1, p2, p3;\n"
    "                    df_mm4(w0, w1, w2, w3, SLc0, SLc1, SLc2, SLc3, sg_base, p0, p1, p2, p3);\n"
    "                    SLc0 = df_sub_fast(z0, p0); SLc1 = df_sub_fast(z1, p1);\n"
    "                    SLc2 = df_sub_fast(z2, p2); SLc3 = df_sub_fast(z3, p3);\n"
    "                    if (act_k) {\n"
    "                        SL_hi[wi0] = SLc0.hi; SL_lo[wi0] = SLc0.lo;\n"
    "                        SL_hi[wi0+32u] = SLc1.hi; SL_lo[wi0+32u] = SLc1.lo;\n"
    "                        SL_hi[wi0+64u] = SLc2.hi; SL_lo[wi0+64u] = SLc2.lo;\n"
    "                        SL_hi[wi0+96u] = SLc3.hi; SL_lo[wi0+96u] = SLc3.lo;\n"
    "                    }\n"
    "                }\n"
    "                if (p_id < 7u) {\n"
    "                    df2 p0, p1, p2, p3;\n"
    "                    df_mm4(w0, w1, w2, w3, SRc0, SRc1, SRc2, SRc3, sg_base, p0, p1, p2, p3);\n"
    "                    SRc0 = df_neg(p0); SRc1 = df_neg(p1); SRc2 = df_neg(p2); SRc3 = df_neg(p3);\n"
    "                    if (act_k) {\n"
    "                        SR_hi[wi0] = SRc0.hi; SR_lo[wi0] = SRc0.lo;\n"
    "                        SR_hi[wi0+32u] = SRc1.hi; SR_lo[wi0+32u] = SRc1.lo;\n"
    "                        SR_hi[wi0+64u] = SRc2.hi; SR_lo[wi0+64u] = SRc2.lo;\n"
    "                        SR_hi[wi0+96u] = SRc3.hi; SR_lo[wi0+96u] = SRc3.lo;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            if (in_k && k == 0u) {\n"
    "                u0_v = xi;\n"
    "                SL_top0 = SLc0; SL_top1 = SLc1; SL_top2 = SLc2; SL_top3 = SLc3;\n"
    "                SR_top0 = SRc0; SR_top1 = SRc1; SR_top2 = SRc2; SR_top3 = SRc3;\n"
    "            }\n"
    "            x_nxt = xi;\n"
    "        }\n"
    "\n"
    "        // A3. Exact 7-interface register-only solve across the 8 quads\n"
    "        df2 alpha = (p_id == 0u) ? v0_v : df2{0.0f, 0.0f};\n"
    "        df2 b0 = (p_id == 0u) ? SR_bot0 : df2{0.0f, 0.0f};\n"
    "        df2 b1 = (p_id == 0u) ? SR_bot1 : df2{0.0f, 0.0f};\n"
    "        df2 b2 = (p_id == 0u) ? SR_bot2 : df2{0.0f, 0.0f};\n"
    "        df2 b3 = (p_id == 0u) ? SR_bot3 : df2{0.0f, 0.0f};\n"
    "        df2 uhat = {0.0f, 0.0f};\n"
    "        df2 g0 = {0.0f, 0.0f}, g1 = {0.0f, 0.0f}, g2 = {0.0f, 0.0f}, g3 = {0.0f, 0.0f};\n"
    "        for (uint step = 1u; step < 8u; step++) {\n"
    "            uint prev_b = (step - 1u) * 4u;\n"
    "            df2 ap = df_shuf(alpha, prev_b + iz);\n"
    "            df2 bp0 = df_shuf(b0, prev_b + iz), bp1 = df_shuf(b1, prev_b + iz);\n"
    "            df2 bp2 = df_shuf(b2, prev_b + iz), bp3 = df_shuf(b3, prev_b + iz);\n"
    "            if (p_id == step) {\n"
    "                df2 p0, p1, p2, p3;\n"
    "                df_mm4(SL_top0, SL_top1, SL_top2, SL_top3, bp0, bp1, bp2, bp3, sg_base, p0, p1, p2, p3);\n"
    "                df2 M0 = df_neg(p0), M1 = df_neg(p1), M2 = df_neg(p2), M3 = df_neg(p3);\n"
    "                if (iz == 0u) M0 = df_add_fast(df2{1.0f, 0.0f}, M0);\n"
    "                if (iz == 1u) M1 = df_add_fast(df2{1.0f, 0.0f}, M1);\n"
    "                if (iz == 2u) M2 = df_add_fast(df2{1.0f, 0.0f}, M2);\n"
    "                if (iz == 3u) M3 = df_add_fast(df2{1.0f, 0.0f}, M3);\n"
    "                df2 Mi0, Mi1, Mi2, Mi3;\n"
    "                mfg_inv4_df2_unrolled(M0, M1, M2, M3, Mi0, Mi1, Mi2, Mi3, iz, sg_base, bad);\n"
    "                df2 ru = df_sub_fast(u0_v, df_mv4(SL_top0, SL_top1, SL_top2, SL_top3, ap, sg_base));\n"
    "                uhat = df_mv4(Mi0, Mi1, Mi2, Mi3, ru, sg_base);\n"
    "                if (step < 7u) {\n"
    "                    df_mm4(Mi0, Mi1, Mi2, Mi3, SR_top0, SR_top1, SR_top2, SR_top3, sg_base, g0, g1, g2, g3);\n"
    "                    df2 tv = df_sub_fast(ap, df_mv4(bp0, bp1, bp2, bp3, uhat, sg_base));\n"
    "                    alpha = df_sub_fast(v0_v, df_mv4(SL_bot0, SL_bot1, SL_bot2, SL_bot3, tv, sg_base));\n"
    "                    df2 bg0, bg1, bg2, bg3, sbg0, sbg1, sbg2, sbg3;\n"
    "                    df_mm4(bp0, bp1, bp2, bp3, g0, g1, g2, g3, sg_base, bg0, bg1, bg2, bg3);\n"
    "                    df_mm4(SL_bot0, SL_bot1, SL_bot2, SL_bot3, bg0, bg1, bg2, bg3, sg_base, sbg0, sbg1, sbg2, sbg3);\n"
    "                    b0 = df_add_fast(SR_bot0, sbg0); b1 = df_add_fast(SR_bot1, sbg1);\n"
    "                    b2 = df_add_fast(SR_bot2, sbg2); b3 = df_add_fast(SR_bot3, sbg3);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (simd_max(bad) != 0u) { if (sid == 0u) st_set(st, ST_RANGE); return; }\n"
    "        df2 u_sol = (p_id == 7u) ? uhat : df2{0.0f, 0.0f};\n"
    "        df2 v_sol = {0.0f, 0.0f};\n"
    "        for (int step = 6; step >= 0; step--) {\n"
    "            uint stp = uint(step);\n"
    "            df2 un = df_shuf(u_sol, (stp + 1u) * 4u + iz);\n"
    "            if (p_id == stp) {\n"
    "                v_sol = df_sub_fast(alpha, df_mv4(b0, b1, b2, b3, un, sg_base));\n"
    "                if (stp > 0u) u_sol = df_sub_fast(uhat, df_mv4(g0, g1, g2, g3, un, sg_base));\n"
    "            }\n"
    "        }\n"
    "        df2 v_left  = (p_id > 0u) ? df_shuf(v_sol, (p_id - 1u) * 4u + iz) : df2{0.0f, 0.0f};\n"
    "        df2 u_right = (p_id < 7u) ? df_shuf(u_sol, (p_id + 1u) * 4u + iz) : df2{0.0f, 0.0f};\n"
    "\n"
    "        // A4. Parallel local update x_k = x0_k - SL_k * v_left - SR_k * u_right\n"
    "        float dv_loc = 0.0f;\n"
    "        for (uint k = 0u; k < max_m; k++) {\n"
    "            bool in_k = (k < len);\n"
    "            bool act_k = active && in_k;\n"
    "            uint idx_k = k * 32u + sid;\n"
    "            uint wi0 = k * 128u + sid;\n"
    "            df2 xi = act_k ? df2{y_hi[idx_k], y_lo[idx_k]} : df2{0.0f, 0.0f};\n"
    "            if (p_id > 0u && in_k) {\n"
    "                df2 s0 = act_k ? df2{SL_hi[wi0], SL_lo[wi0]} : df2{0.0f, 0.0f};\n"
    "                df2 s1 = act_k ? df2{SL_hi[wi0+32u], SL_lo[wi0+32u]} : df2{0.0f, 0.0f};\n"
    "                df2 s2 = act_k ? df2{SL_hi[wi0+64u], SL_lo[wi0+64u]} : df2{0.0f, 0.0f};\n"
    "                df2 s3 = act_k ? df2{SL_hi[wi0+96u], SL_lo[wi0+96u]} : df2{0.0f, 0.0f};\n"
    "                xi = df_sub_fast(xi, df_mv4(s0, s1, s2, s3, v_left, sg_base));\n"
    "            }\n"
    "            if (p_id < 7u && in_k) {\n"
    "                df2 s0 = act_k ? df2{SR_hi[wi0], SR_lo[wi0]} : df2{0.0f, 0.0f};\n"
    "                df2 s1 = act_k ? df2{SR_hi[wi0+32u], SR_lo[wi0+32u]} : df2{0.0f, 0.0f};\n"
    "                df2 s2 = act_k ? df2{SR_hi[wi0+64u], SR_lo[wi0+64u]} : df2{0.0f, 0.0f};\n"
    "                df2 s3 = act_k ? df2{SR_hi[wi0+96u], SR_lo[wi0+96u]} : df2{0.0f, 0.0f};\n"
    "                xi = df_sub_fast(xi, df_mv4(s0, s1, s2, s3, u_right, sg_base));\n"
    "            }\n"
    "            if (act_k) {\n"
    "                if (!isfinite(xi.hi)) bad = 1u;\n"
    "                if (!fixed_it) {\n"
    "                    float voh = v_hi[idx_k], vol = v_lo[idx_k];\n"
    "                    float dv = fabs((xi.hi - voh) + (xi.lo - vol)) / (1.0f + fabs(voh));\n"
    "                    if (isfinite(dv) && dv > dv_loc) dv_loc = dv;\n"
    "                }\n"
    "                v_hi[idx_k] = xi.hi;\n"
    "                v_lo[idx_k] = xi.lo;\n"
    "            }\n"
    "        }\n"
    "        if (simd_max(bad) != 0u) { if (sid == 0u) st_set(st, ST_RANGE); return; }\n"
    "        if (!fixed_it && simd_max(dv_loc) <= p.tol_hjb) break;\n"
    "    }\n"
    "\n"
    "    // Rebuild final upwind generator (la_b, ua_b), compute HJB resid, write v/c/s\n"
    "    float hjb_loc = 0.0f;\n"
    "    {\n"
    "        df2 v_first = active ? df2{v_hi[sid], v_lo[sid]} : df2{0.0f, 0.0f};\n"
    "        df2 v_last  = active ? df2{v_hi[(len - 1u) * 32u + sid], v_lo[(len - 1u) * 32u + sid]} : df2{0.0f, 0.0f};\n"
    "        df2 v_prev  = (p_id > 0u) ? df_shuf(v_last,  (p_id - 1u) * 4u + iz) : df2{0.0f, 0.0f};\n"
    "        df2 v_rgh   = (p_id < 7u) ? df_shuf(v_first, (p_id + 1u) * 4u + iz) : df2{0.0f, 0.0f};\n"
    "        df2 v_cur   = v_first;\n"
    "        for (uint k = 0u; k < max_m; k++) {\n"
    "            bool in_k = (k < len);\n"
    "            bool act_k = active && in_k;\n"
    "            uint i = in_k ? (i0 + k) : 0u;\n"
    "            df2 v_nxt = act_k ? ((k + 1u < len) ? df2{v_hi[(k + 1u) * 32u + sid], v_lo[(k + 1u) * 32u + sid]} : v_rgh) : df2{0.0f, 0.0f};\n"
    "            float vi = act_k ? (v_cur.hi + v_cur.lo) : 0.0f;\n"
    "            float lp = 0.0f, up = 0.0f, uc = 0.0f;\n"
    "            if (act_k) {\n"
    "                float ai = s_a[i];\n"
    "                float daf = (i + 1u < na) ? (s_a[i + 1u] - ai) : 1.0f;\n"
    "                float dab = (i > 0u) ? (ai - s_a[i - 1u]) : 1.0f;\n"
    "                float inc = r * ai + w * z_val;\n"
    "                float c0 = inc > 1e-12f ? inc : 1e-12f;\n"
    "                float mu0 = crra_mu_m(c0, gamma, gm);\n"
    "                df2 df_f = df_sub_fast(v_nxt, v_cur);\n"
    "                df2 df_b = df_sub_fast(v_cur, v_prev);\n"
    "                float dvf = (i + 1u < na) ? ((df_f.hi + df_f.lo) / daf) : mu0;\n"
    "                float dvb = (i > 0u) ? ((df_b.hi + df_b.lo) / dab) : mu0;\n"
    "                float cf = crra_inv_mu_m(dvf > 1e-12f ? dvf : 1e-12f, inv_g, gm);\n"
    "                float cb = crra_inv_mu_m(dvb > 1e-12f ? dvb : 1e-12f, inv_g, gm);\n"
    "                float sf = (i + 1u < na) ? (inc - cf) : 0.0f;\n"
    "                float sb = (i > 0u) ? (inc - cb) : 0.0f;\n"
    "                bool uf = (sf > 0.0f), ub = (sb < 0.0f);\n"
    "                if (uf && ub) {\n"
    "                    float hf = crra_util_m(cf, gamma, omg, gm) + dvf * sf;\n"
    "                    float hb = crra_util_m(cb, gamma, omg, gm) + dvb * sb;\n"
    "                    if (hf >= hb) ub = false; else uf = false;\n"
    "                }\n"
    "                float cs = uf ? cf : (ub ? cb : c0);\n"
    "                float ss = uf ? sf : (ub ? sb : 0.0f);\n"
    "                lp = ub ? (-sb) / dab : 0.0f;\n"
    "                up = uf ? sf / daf : 0.0f;\n"
    "                la_b[k * 32u + sid] = lp;\n"
    "                ua_b[k * 32u + sid] = up;\n"
    "                uc = crra_util_m(cs, gamma, omg, gm);\n"
    "                if (!isfinite(vi) || !isfinite(cs) || ((p.mask & 8u) != 0u && !isfinite(ss))) bad = 1u;\n"
    "                v_out[b * nza + iz * na + i] = vi;\n"
    "                c_out[b * nza + iz * na + i] = cs;\n"
    "                if ((p.mask & 8u) != 0u) s_out[b * nza + iz * na + i] = ss;\n"
    "            }\n"
    "            if ((p.mask & 16u) != 0u) {\n"
    "                float av = -(lp + up) * vi;\n"
    "                if (i > 0u) av += lp * (v_prev.hi + v_prev.lo);\n"
    "                if (i + 1u < na) av += up * (v_nxt.hi + v_nxt.lo);\n"
    "                av += Lr0 * simd_shuffle(vi, sg_base) + Lr1 * simd_shuffle(vi, sg_base + 1u)\n"
    "                    + Lr2 * simd_shuffle(vi, sg_base + 2u) + Lr3 * simd_shuffle(vi, sg_base + 3u);\n"
    "                if (act_k) {\n"
    "                    float hr = fabs(rho * vi - uc - av) / (1.0f + fabs(uc));\n"
    "                    if (!isfinite(hr)) bad = 1u;\n"
    "                    else if (hr > hjb_loc) hjb_loc = hr;\n"
    "                }\n"
    "            }\n"
    "            v_prev = v_cur; v_cur = v_nxt;\n"
    "        }\n"
    "    }\n"
    "    if (simd_max(bad) != 0u) { if (sid == 0u) st_set(st, ST_RANGE); return; }\n"
    "    if ((p.mask & 16u) != 0u) {\n"
    "        float hm = simd_max(hjb_loc);\n"
    "        if (sid == 0u) resid_out[b * 3u] = hm;\n"
    "    }\n"
    "    if (sid == 0u) st_max_it(st, it_used);\n"
    "\n"
    "    // --- Pre-factor Adjoint KFE (I - dt_kfe * A^T) ONCE via 8-subdomain df2 Block-SPIKE ---\n"
    "    // Outputs stored in float: invD_b in W_hi, SL_f in W_lo, SR_f in SL_hi!\n"
    "    float dtk = p.dt_kfe;\n"
    "    float ua_last = active ? ua_b[(len - 1u) * 32u + sid] : 0.0f;\n"
    "    float la_first = active ? la_b[sid] : 0.0f;\n"
    "    float ua_lgh = (p_id > 0u) ? simd_shuffle(ua_last,  (p_id - 1u) * 4u + iz) : 0.0f;\n"
    "    float la_rgh = (p_id < 7u) ? simd_shuffle(la_first, (p_id + 1u) * 4u + iz) : 0.0f;\n"
    "    device float *invD_f = W_hi;\n"
    "    device float *SL_f   = W_lo;\n"
    "    device float *SR_f   = SL_hi;\n"
    "    // Reuse SL_lo and SR_hi/lo temporarily for df2 Wk and ZLk during KFE pre-factor\n"
    "    device float *Wk_hi  = SR_hi;\n"
    "    device float *Wk_lo  = SR_lo;\n"
    "    device float *ZL_tmp = SL_lo;\n"
    "    df2 Wk0 = {0.0f, 0.0f}, Wk1 = {0.0f, 0.0f}, Wk2 = {0.0f, 0.0f}, Wk3 = {0.0f, 0.0f};\n"
    "    df2 ZL0 = {0.0f, 0.0f}, ZL1 = {0.0f, 0.0f}, ZL2 = {0.0f, 0.0f}, ZL3 = {0.0f, 0.0f};\n"
    "    df2 SRk0 = {0.0f, 0.0f}, SRk1 = {0.0f, 0.0f}, SRk2 = {0.0f, 0.0f}, SRk3 = {0.0f, 0.0f};\n"
    "    float ua_prev = ua_lgh;\n"
    "    for (uint k = 0u; k < max_m; k++) {\n"
    "        bool in_k = (k < len);\n"
    "        bool act_k = active && in_k;\n"
    "        float lp = act_k ? la_b[k * 32u + sid] : 0.0f;\n"
    "        float up = act_k ? ua_b[k * 32u + sid] : 0.0f;\n"
    "        float l_nxt = act_k ? ((k + 1u < len) ? la_b[(k + 1u) * 32u + sid] : la_rgh) : 0.0f;\n"
    "        df2 diag_add = act_k ? df_add_fast(df_make(1.0f), df_mul(df_make(dtk), df_two_sum(lp, up))) : df2{1.0f, 0.0f};\n"
    "        df2 D0 = act_k ? df_two_prod(-dtk, Lc0) : df2{0.0f, 0.0f};\n"
    "        df2 D1 = act_k ? df_two_prod(-dtk, Lc1) : df2{0.0f, 0.0f};\n"
    "        df2 D2 = act_k ? df_two_prod(-dtk, Lc2) : df2{0.0f, 0.0f};\n"
    "        df2 D3 = act_k ? df_two_prod(-dtk, Lc3) : df2{0.0f, 0.0f};\n"
    "        if (iz == 0u) D0 = df_add_fast(D0, diag_add);\n"
    "        if (iz == 1u) D1 = df_add_fast(D1, diag_add);\n"
    "        if (iz == 2u) D2 = df_add_fast(D2, diag_add);\n"
    "        if (iz == 3u) D3 = df_add_fast(D3, diag_add);\n"
    "        if (k > 0u && act_k) {\n"
    "            df2 du = df_two_prod(dtk, ua_prev);\n"
    "            D0 = df_add_fast(D0, df_mul(du, Wk0)); D1 = df_add_fast(D1, df_mul(du, Wk1));\n"
    "            D2 = df_add_fast(D2, df_mul(du, Wk2)); D3 = df_add_fast(D3, df_mul(du, Wk3));\n"
    "        }\n"
    "        df2 I0, I1, I2, I3;\n"
    "        mfg_inv4_df2_unrolled(D0, D1, D2, D3, I0, I1, I2, I3, iz, sg_base, bad);\n"
    "        uint wi0 = k * 128u + sid;\n"
    "        if (act_k) {\n"
    "            invD_f[wi0]       = (0u < nz) ? (I0.hi + I0.lo) : 0.0f;\n"
    "            invD_f[wi0 + 32u] = (1u < nz) ? (I1.hi + I1.lo) : 0.0f;\n"
    "            invD_f[wi0 + 64u] = (2u < nz) ? (I2.hi + I2.lo) : 0.0f;\n"
    "            invD_f[wi0 + 96u] = (3u < nz) ? (I3.hi + I3.lo) : 0.0f;\n"
    "        }\n"
    "        if (p_id > 0u && in_k) {\n"
    "            if (k == 0u) {\n"
    "                float u0 = simd_shuffle(ua_lgh, sg_base), u1 = simd_shuffle(ua_lgh, sg_base + 1u);\n"
    "                float u2 = simd_shuffle(ua_lgh, sg_base + 2u), u3 = simd_shuffle(ua_lgh, sg_base + 3u);\n"
    "                ZL0 = df_neg(df_mul(I0, df_two_prod(dtk, u0))); ZL1 = df_neg(df_mul(I1, df_two_prod(dtk, u1)));\n"
    "                ZL2 = df_neg(df_mul(I2, df_two_prod(dtk, u2))); ZL3 = df_neg(df_mul(I3, df_two_prod(dtk, u3)));\n"
    "            } else {\n"
    "                df2 du = df_two_prod(dtk, ua_prev);\n"
    "                df2 t0 = df_mul(du, ZL0), t1 = df_mul(du, ZL1), t2 = df_mul(du, ZL2), t3 = df_mul(du, ZL3);\n"
    "                df_mm4(I0, I1, I2, I3, t0, t1, t2, t3, sg_base, ZL0, ZL1, ZL2, ZL3);\n"
    "            }\n"
    "            if (act_k) {\n"
    "                ZL_tmp[wi0]       = ZL0.hi + ZL0.lo;\n"
    "                ZL_tmp[wi0 + 32u] = ZL1.hi + ZL1.lo;\n"
    "                ZL_tmp[wi0 + 64u] = ZL2.hi + ZL2.lo;\n"
    "                ZL_tmp[wi0 + 96u] = ZL3.hi + ZL3.lo;\n"
    "            }\n"
    "        }\n"
    "        if (in_k) {\n"
    "            float l0 = simd_shuffle(l_nxt, sg_base), l1 = simd_shuffle(l_nxt, sg_base + 1u);\n"
    "            float l2 = simd_shuffle(l_nxt, sg_base + 2u), l3 = simd_shuffle(l_nxt, sg_base + 3u);\n"
    "            Wk0 = df_neg(df_mul(I0, df_two_prod(dtk, l0))); Wk1 = df_neg(df_mul(I1, df_two_prod(dtk, l1)));\n"
    "            Wk2 = df_neg(df_mul(I2, df_two_prod(dtk, l2))); Wk3 = df_neg(df_mul(I3, df_two_prod(dtk, l3)));\n"
    "            if (k + 1u < len) {\n"
    "                if (act_k) {\n"
    "                    Wk_hi[wi0] = Wk0.hi; Wk_lo[wi0] = Wk0.lo;\n"
    "                    Wk_hi[wi0+32u] = Wk1.hi; Wk_lo[wi0+32u] = Wk1.lo;\n"
    "                    Wk_hi[wi0+64u] = Wk2.hi; Wk_lo[wi0+64u] = Wk2.lo;\n"
    "                    Wk_hi[wi0+96u] = Wk3.hi; Wk_lo[wi0+96u] = Wk3.lo;\n"
    "                }\n"
    "            } else if (p_id < 7u) {\n"
    "                SRk0 = Wk0; SRk1 = Wk1; SRk2 = Wk2; SRk3 = Wk3;\n"
    "            }\n"
    "        }\n"
    "        ua_prev = up;\n"
    "    }\n"
    "    if (simd_max(bad) != 0u) { if (sid == 0u) st_set(st, ST_RANGE); return; }\n"
    "    // Backward pass for KFE SL_f and SR_f (store NEGATED >= 0 values: -SL_f, -SR_f!)\n"
    "    float slc0 = 0.0f, slc1 = 0.0f, slc2 = 0.0f, slc3 = 0.0f;\n"
    "    float src0 = -(SRk0.hi + SRk0.lo), src1 = -(SRk1.hi + SRk1.lo);\n"
    "    float src2 = -(SRk2.hi + SRk2.lo), src3 = -(SRk3.hi + SRk3.lo);\n"
    "    for (int kk = int(max_m) - 1; kk >= 0; kk--) {\n"
    "        uint k = uint(kk);\n"
    "        bool in_k = (k < len);\n"
    "        bool act_k = active && in_k;\n"
    "        uint wi0 = k * 128u + sid;\n"
    "        if (in_k && k + 1u == len) {\n"
    "            if (p_id > 0u && act_k) {\n"
    "                slc0 = -ZL_tmp[wi0]; slc1 = -ZL_tmp[wi0+32u]; slc2 = -ZL_tmp[wi0+64u]; slc3 = -ZL_tmp[wi0+96u];\n"
    "                SL_f[wi0] = slc0; SL_f[wi0+32u] = slc1; SL_f[wi0+64u] = slc2; SL_f[wi0+96u] = slc3;\n"
    "            }\n"
    "            if (p_id < 7u && act_k) {\n"
    "                SR_f[wi0] = src0; SR_f[wi0+32u] = src1; SR_f[wi0+64u] = src2; SR_f[wi0+96u] = src3;\n"
    "            }\n"
    "        } else if (in_k) {\n"
    "            // -W_k >= 0\n"
    "            float nw0 = act_k ? -(Wk_hi[wi0] + Wk_lo[wi0]) : 0.0f;\n"
    "            float nw1 = act_k ? -(Wk_hi[wi0+32u] + Wk_lo[wi0+32u]) : 0.0f;\n"
    "            float nw2 = act_k ? -(Wk_hi[wi0+64u] + Wk_lo[wi0+64u]) : 0.0f;\n"
    "            float nw3 = act_k ? -(Wk_hi[wi0+96u] + Wk_lo[wi0+96u]) : 0.0f;\n"
    "            if (p_id > 0u) {\n"
    "                float nz0 = act_k ? -ZL_tmp[wi0] : 0.0f, nz1 = act_k ? -ZL_tmp[wi0+32u] : 0.0f;\n"
    "                float nz2 = act_k ? -ZL_tmp[wi0+64u] : 0.0f, nz3 = act_k ? -ZL_tmp[wi0+96u] : 0.0f;\n"
    "                float p0, p1, p2, p3;\n"
    "                f_mm4(nw0, nw1, nw2, nw3, slc0, slc1, slc2, slc3, sg_base, p0, p1, p2, p3);\n"
    "                slc0 = nz0 + p0; slc1 = nz1 + p1; slc2 = nz2 + p2; slc3 = nz3 + p3;\n"
    "                if (act_k) { SL_f[wi0] = slc0; SL_f[wi0+32u] = slc1; SL_f[wi0+64u] = slc2; SL_f[wi0+96u] = slc3; }\n"
    "            }\n"
    "            if (p_id < 7u) {\n"
    "                float p0, p1, p2, p3;\n"
    "                f_mm4(nw0, nw1, nw2, nw3, src0, src1, src2, src3, sg_base, p0, p1, p2, p3);\n"
    "                src0 = p0; src1 = p1; src2 = p2; src3 = p3;\n"
    "                if (act_k) { SR_f[wi0] = src0; SR_f[wi0+32u] = src1; SR_f[wi0+64u] = src2; SR_f[wi0+96u] = src3; }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Kernel 2: Pure float32 8-subdomain Block-SPIKE KFE sweeps (all non-negative FMA!)\n"
    "kernel void k_mfg_kfe_sram(device const float *a_grid [[buffer(0)]],\n"
    "                           device const float *lam [[buffer(1)]],\n"
    "                           device float *g_out [[buffer(2)]],\n"
    "                           device float *resid_out [[buffer(3)]],\n"
    "                           device float *scratch [[buffer(4)]],\n"
    "                           device EconStat *st [[buffer(5)]],\n"
    "                           constant EconMfgP &p [[buffer(6)]],\n"
    "                           uint tg_id [[threadgroup_position_in_grid]],\n"
    "                           uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (sid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup float s_a[512];\n"
    "    uint na = p.na, nz = p.nz, nza = nz * na;\n"
    "    for (uint i = sid; i < na; i += 32u) s_a[i] = a_grid[i];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    uint b = p.b_start + tg_id;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint p_id = sid >> 2;\n"
    "    uint iz = sid & 3u;\n"
    "    uint sg_base = sid & ~3u;\n"
    "    uint i0 = (p_id * na) >> 3;\n"
    "    uint i1 = ((p_id + 1u) * na) >> 3;\n"
    "    uint len = i1 - i0;\n"
    "    uint max_m = (na + 7u) >> 3;\n"
    "    bool active = (iz < nz);\n"
    "    bool shared_mk = (p.mask & 1u) != 0u;\n"
    "    bool fixed_it  = (p.mask & 2u) != 0u;\n"
    "\n"
    "    uint s_m = max_m * 32u;\n"
    "    device float *sc_e   = scratch + (size_t)tg_id * (size_t)(30u * s_m);\n"
    "    device float *g0_b   = sc_e;\n"
    "    device float *g1_b   = g0_b + s_m;\n"
    "    device float *yf_b   = g1_b + s_m;\n"
    "    device float *la_b   = yf_b + 2u * s_m;\n"
    "    device float *ua_b   = la_b + s_m;\n"
    "    device float *invD_f = ua_b + s_m;\n"
    "    device float *SL_f   = invD_f + 4u * s_m; // stores -SL >= 0\n"
    "    device float *SR_f   = SL_f   + 4u * s_m; // stores -SR >= 0\n"
    "\n"
    "    // Pre-factor the 7 tiny 4x4 interface matrices ONCE into per-quad registers!\n"
    "    // Recall SL_f = -SL >= 0, SR_f = -SR >= 0, so:\n"
    "    //   x_i = x0_i + SL_f_i * v_{p-1} + SR_f_i * u_{p+1}\n"
    "    //   v_{p-1} = alpha_{p-1} + beta_{p-1} * u_p  (beta >= 0!)\n"
    "    //   (I - SL_top * beta_{p-1}) u_p = (u0 + SL_top * alpha_{p-1}) + SR_top * u_{p+1}\n"
    "    //   u_p = uhat_p + gamma_p * u_{p+1}          (gamma >= 0!)\n"
    "    //   alpha_p = v0 + SL_bot * (alpha_{p-1} + beta_{p-1} * uhat_p)\n"
    "    //   beta_p  = SR_bot + SL_bot * (beta_{p-1} * gamma_p)  (ALL >= 0!)\n"
    "    uint w_bot = (len - 1u) * 128u + sid;\n"
    "    float slt0 = (p_id > 0u && active) ? SL_f[sid] : 0.0f;\n"
    "    float slt1 = (p_id > 0u && active) ? SL_f[32u + sid] : 0.0f;\n"
    "    float slt2 = (p_id > 0u && active) ? SL_f[64u + sid] : 0.0f;\n"
    "    float slt3 = (p_id > 0u && active) ? SL_f[96u + sid] : 0.0f;\n"
    "    float slb0 = (p_id > 0u && active) ? SL_f[w_bot] : 0.0f;\n"
    "    float slb1 = (p_id > 0u && active) ? SL_f[w_bot + 32u] : 0.0f;\n"
    "    float slb2 = (p_id > 0u && active) ? SL_f[w_bot + 64u] : 0.0f;\n"
    "    float slb3 = (p_id > 0u && active) ? SL_f[w_bot + 96u] : 0.0f;\n"
    "    float srt0 = (p_id < 7u && active) ? SR_f[sid] : 0.0f;\n"
    "    float srt1 = (p_id < 7u && active) ? SR_f[32u + sid] : 0.0f;\n"
    "    float srt2 = (p_id < 7u && active) ? SR_f[64u + sid] : 0.0f;\n"
    "    float srt3 = (p_id < 7u && active) ? SR_f[96u + sid] : 0.0f;\n"
    "    float srb0 = (p_id < 7u && active) ? SR_f[w_bot] : 0.0f;\n"
    "    float srb1 = (p_id < 7u && active) ? SR_f[w_bot + 32u] : 0.0f;\n"
    "    float srb2 = (p_id < 7u && active) ? SR_f[w_bot + 64u] : 0.0f;\n"
    "    float srb3 = (p_id < 7u && active) ? SR_f[w_bot + 96u] : 0.0f;\n"
    "\n"
    "    uint bad = 0u;\n"
    "    float Mi0 = 0.0f, Mi1 = 0.0f, Mi2 = 0.0f, Mi3 = 0.0f;\n"
    "    float gm0 = 0.0f, gm1 = 0.0f, gm2 = 0.0f, gm3 = 0.0f;\n"
    "    float bt0 = (p_id == 0u) ? srb0 : 0.0f, bt1 = (p_id == 0u) ? srb1 : 0.0f;\n"
    "    float bt2 = (p_id == 0u) ? srb2 : 0.0f, bt3 = (p_id == 0u) ? srb3 : 0.0f;\n"
    "    float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f; // SL_bot * beta_{p-1}\n"
    "    for (uint step = 1u; step < 8u; step++) {\n"
    "        uint pb = (step - 1u) * 4u;\n"
    "        float bp0 = simd_shuffle(bt0, pb + iz), bp1 = simd_shuffle(bt1, pb + iz);\n"
    "        float bp2 = simd_shuffle(bt2, pb + iz), bp3 = simd_shuffle(bt3, pb + iz);\n"
    "        if (p_id == step) {\n"
    "            float p0, p1, p2, p3;\n"
    "            f_mm4(slt0, slt1, slt2, slt3, bp0, bp1, bp2, bp3, sg_base, p0, p1, p2, p3);\n"
    "            float M0 = (iz == 0u ? 1.0f : 0.0f) - p0;\n"
    "            float M1 = (iz == 1u ? 1.0f : 0.0f) - p1;\n"
    "            float M2 = (iz == 2u ? 1.0f : 0.0f) - p2;\n"
    "            float M3 = (iz == 3u ? 1.0f : 0.0f) - p3;\n"
    "            mfg_inv4_f32_unrolled(M0, M1, M2, M3, Mi0, Mi1, Mi2, Mi3, iz, sg_base, bad);\n"
    "            if (step < 7u) {\n"
    "                f_mm4(Mi0, Mi1, Mi2, Mi3, srt0, srt1, srt2, srt3, sg_base, gm0, gm1, gm2, gm3);\n"
    "                f_mm4(slb0, slb1, slb2, slb3, bp0, bp1, bp2, bp3, sg_base, sb0, sb1, sb2, sb3);\n"
    "                float q0, q1, q2, q3;\n"
    "                f_mm4(sb0, sb1, sb2, sb3, gm0, gm1, gm2, gm3, sg_base, q0, q1, q2, q3);\n"
    "                bt0 = srb0 + q0; bt1 = srb1 + q1; bt2 = srb2 + q2; bt3 = srb3 + q3;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (simd_max(bad) != 0u) { if (sid == 0u) st_set(st, ST_RANGE); return; }\n"
    "\n"
    "    float dtk = p.dt_kfe;\n"
    "    float g_init = 1.0f / float(nza);\n"
    "    float inv_s = 1.0f;\n"
    "    device float *g_cur = g0_b;\n"
    "    device float *g_nxt = fixed_it ? g0_b : g1_b;\n"
    "    if (!fixed_it && active) {\n"
    "        for (uint k = 0u; k < len; k++) g0_b[k * 32u + sid] = g_init;\n"
    "    }\n"
    "\n"
    "    for (uint kit = 0u; kit < p.max_kfe; kit++) {\n"
    "        // Step A1: Local forward sub (all 8 quads in parallel, m <= 64 steps!)\n"
    "        float y_p = 0.0f, u_p = 0.0f;\n"
    "        for (uint k = 0u; k < max_m; k++) {\n"
    "            bool in_k = (k < len), act_k = active && in_k;\n"
    "            uint idx = k * 32u + sid;\n"
    "            float rv = act_k ? ((fixed_it && kit == 0u) ? g_init : (g_cur[idx] * inv_s)) : 0.0f;\n"
    "            if (k > 0u) rv = fma(dtk * u_p, y_p, rv);\n"
    "            float yi = 0.0f;\n"
    "            if (in_k) {\n"
    "                uint wi0 = k * 128u + sid;\n"
    "                float a0 = act_k ? invD_f[wi0] : 0.0f, a1 = act_k ? invD_f[wi0 + 32u] : 0.0f;\n"
    "                float a2 = act_k ? invD_f[wi0 + 64u] : 0.0f, a3 = act_k ? invD_f[wi0 + 96u] : 0.0f;\n"
    "                yi = f_mv4(a0, a1, a2, a3, rv, sg_base);\n"
    "                if (act_k) yf_b[idx] = yi;\n"
    "            }\n"
    "            y_p = yi;\n"
    "            u_p = act_k ? ua_b[idx] : 0.0f;\n"
    "        }\n"
    "        // Step A2: Local backward sub -> x0_k stored in yf_b (all 8 quads in parallel!)\n"
    "        float x_n = 0.0f, u0_v = 0.0f, v0_v = 0.0f;\n"
    "        for (int kk = int(max_m) - 1; kk >= 0; kk--) {\n"
    "            uint k = uint(kk);\n"
    "            bool in_k = (k < len), act_k = active && in_k;\n"
    "            uint idx = k * 32u + sid;\n"
    "            float gi = act_k ? yf_b[idx] : 0.0f;\n"
    "            if (in_k && k + 1u < len) {\n"
    "                float lx = act_k ? (dtk * la_b[(k + 1u) * 32u + sid] * x_n) : 0.0f;\n"
    "                uint wi0 = k * 128u + sid;\n"
    "                float a0 = act_k ? invD_f[wi0] : 0.0f, a1 = act_k ? invD_f[wi0 + 32u] : 0.0f;\n"
    "                float a2 = act_k ? invD_f[wi0 + 64u] : 0.0f, a3 = act_k ? invD_f[wi0 + 96u] : 0.0f;\n"
    "                gi += f_mv4(a0, a1, a2, a3, lx, sg_base);\n"
    "                if (act_k) yf_b[idx] = gi;\n"
    "            }\n"
    "            if (in_k && k + 1u == len) v0_v = gi;\n"
    "            if (in_k && k == 0u) u0_v = gi;\n"
    "            x_n = gi;\n"
    "        }\n"
    "        // Step B: Tiny register-only 7-interface vector solve (ZERO memory accesses!)\n"
    "        float alpha = (p_id == 0u) ? v0_v : 0.0f;\n"
    "        float uhat = 0.0f;\n"
    "        for (uint step = 1u; step < 8u; step++) {\n"
    "            float ap = simd_shuffle(alpha, (step - 1u) * 4u + iz);\n"
    "            if (p_id == step) {\n"
    "                float ru = u0_v + f_mv4(slt0, slt1, slt2, slt3, ap, sg_base);\n"
    "                uhat = f_mv4(Mi0, Mi1, Mi2, Mi3, ru, sg_base);\n"
    "                if (step < 7u) {\n"
    "                    alpha = v0_v + f_mv4(slb0, slb1, slb2, slb3, ap, sg_base)\n"
    "                          + f_mv4(sb0, sb1, sb2, sb3, uhat, sg_base);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        float u_sol = (p_id == 7u) ? uhat : 0.0f;\n"
    "        float v_sol = 0.0f;\n"
    "        for (int step = 6; step >= 0; step--) {\n"
    "            uint stp = uint(step);\n"
    "            float un = simd_shuffle(u_sol, (stp + 1u) * 4u + iz);\n"
    "            if (p_id == stp) {\n"
    "                v_sol = alpha + f_mv4(bt0, bt1, bt2, bt3, un, sg_base);\n"
    "                if (stp > 0u) u_sol = uhat + f_mv4(gm0, gm1, gm2, gm3, un, sg_base);\n"
    "            }\n"
    "        }\n"
    "        float v_left  = (p_id > 0u) ? simd_shuffle(v_sol, (p_id - 1u) * 4u + iz) : 0.0f;\n"
    "        float u_right = (p_id < 7u) ? simd_shuffle(u_sol, (p_id + 1u) * 4u + iz) : 0.0f;\n"
    "\n"
    "        // Step C: Parallel local spike update g_k = x0_k + SL_f_k * v_left + SR_f_k * u_right\n"
    "        float sm_loc = 0.0f;\n"
    "        for (uint k = 0u; k < max_m; k++) {\n"
    "            bool in_k = (k < len), act_k = active && in_k;\n"
    "            uint idx = k * 32u + sid;\n"
    "            uint wi0 = k * 128u + sid;\n"
    "            float gi = act_k ? yf_b[idx] : 0.0f;\n"
    "            if (p_id > 0u && in_k) {\n"
    "                float a0 = act_k ? SL_f[wi0] : 0.0f, a1 = act_k ? SL_f[wi0 + 32u] : 0.0f;\n"
    "                float a2 = act_k ? SL_f[wi0 + 64u] : 0.0f, a3 = act_k ? SL_f[wi0 + 96u] : 0.0f;\n"
    "                gi += f_mv4(a0, a1, a2, a3, v_left, sg_base);\n"
    "            }\n"
    "            if (p_id < 7u && in_k) {\n"
    "                float a0 = act_k ? SR_f[wi0] : 0.0f, a1 = act_k ? SR_f[wi0 + 32u] : 0.0f;\n"
    "                float a2 = act_k ? SR_f[wi0 + 64u] : 0.0f, a3 = act_k ? SR_f[wi0 + 96u] : 0.0f;\n"
    "                gi += f_mv4(a0, a1, a2, a3, u_right, sg_base);\n"
    "            }\n"
    "            if (act_k) {\n"
    "                if (!isfinite(gi)) bad = 1u;\n"
    "                if (gi < 0.0f) gi = 0.0f;\n"
    "                g_nxt[idx] = gi;\n"
    "                sm_loc += gi;\n"
    "            }\n"
    "        }\n"
    "        if (simd_max(bad) != 0u) { if (sid == 0u) st_set(st, ST_RANGE); return; }\n"
    "        float sm_all = simd_sum(sm_loc);\n"
    "        inv_s = sm_all > 0.0f ? (1.0f / sm_all) : g_init;\n"
    "        if (!fixed_it) {\n"
    "            float l1_loc = 0.0f;\n"
    "            if (active) {\n"
    "                for (uint k = 0u; k < len; k++) {\n"
    "                    uint idx = k * 32u + sid;\n"
    "                    float gv = g_nxt[idx] * inv_s;\n"
    "                    l1_loc += fabs(gv - g_cur[idx]);\n"
    "                    g_nxt[idx] = gv;\n"
    "                }\n"
    "            }\n"
    "            device float *gt = g_cur; g_cur = g_nxt; g_nxt = gt;\n"
    "            inv_s = 1.0f;\n"
    "            if (simd_sum(l1_loc) <= p.tol_kfe * 0.25f) break;\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Write g_out & compute exact ||A^T g||_1 and K_agg\n"
    "    float Lc0 = 0.0f, Lc1 = 0.0f, Lc2 = 0.0f, Lc3 = 0.0f;\n"
    "    if (active) {\n"
    "        uint lb = shared_mk ? 0u : b * nz * nz;\n"
    "        float v0 = (0u < nz && iz != 0u) ? lam[lb + iz * nz + 0u] : 0.0f;\n"
    "        float v1 = (1u < nz && iz != 1u) ? lam[lb + iz * nz + 1u] : 0.0f;\n"
    "        float v2 = (2u < nz && iz != 2u) ? lam[lb + iz * nz + 2u] : 0.0f;\n"
    "        float v3 = (3u < nz && iz != 3u) ? lam[lb + iz * nz + 3u] : 0.0f;\n"
    "        float diag = -(v0 + v1 + v2 + v3);\n"
    "        Lc0 = (iz == 0u) ? diag : ((0u < nz) ? lam[lb + 0u * nz + iz] : 0.0f);\n"
    "        Lc1 = (iz == 1u) ? diag : ((1u < nz) ? lam[lb + 1u * nz + iz] : 0.0f);\n"
    "        Lc2 = (iz == 2u) ? diag : ((2u < nz) ? lam[lb + 2u * nz + iz] : 0.0f);\n"
    "        Lc3 = (iz == 3u) ? diag : ((3u < nz) ? lam[lb + 3u * nz + iz] : 0.0f);\n"
    "    }\n"
    "    float g_first = active ? (g_cur[sid] * inv_s) : 0.0f;\n"
    "    float g_last  = active ? (g_cur[(len - 1u) * 32u + sid] * inv_s) : 0.0f;\n"
    "    float ua_last = active ? ua_b[(len - 1u) * 32u + sid] : 0.0f;\n"
    "    float la_first = active ? la_b[sid] : 0.0f;\n"
    "    float g_p = (p_id > 0u) ? simd_shuffle(g_last,  (p_id - 1u) * 4u + iz) : 0.0f;\n"
    "    float g_r = (p_id < 7u) ? simd_shuffle(g_first, (p_id + 1u) * 4u + iz) : 0.0f;\n"
    "    float u_p = (p_id > 0u) ? simd_shuffle(ua_last, (p_id - 1u) * 4u + iz) : 0.0f;\n"
    "    float l_r = (p_id < 7u) ? simd_shuffle(la_first,(p_id + 1u) * 4u + iz) : 0.0f;\n"
    "    float g_c = g_first;\n"
    "    float kfe_loc = 0.0f, kagg_loc = 0.0f;\n"
    "    for (uint k = 0u; k < max_m; k++) {\n"
    "        bool in_k = (k < len), act_k = active && in_k;\n"
    "        uint i = in_k ? (i0 + k) : 0u;\n"
    "        uint idx = k * 32u + sid;\n"
    "        float g_n = act_k ? ((k + 1u < len) ? (g_cur[(k + 1u) * 32u + sid] * inv_s) : g_r) : 0.0f;\n"
    "        float lp = act_k ? la_b[idx] : 0.0f;\n"
    "        float up = act_k ? ua_b[idx] : 0.0f;\n"
    "        float ln = act_k ? ((k + 1u < len) ? la_b[(k + 1u) * 32u + sid] : l_r) : 0.0f;\n"
    "        float atg = -(lp + up) * g_c;\n"
    "        if (i > 0u) atg += u_p * g_p;\n"
    "        if (i + 1u < na) atg += ln * g_n;\n"
    "        atg += f_mv4(Lc0, Lc1, Lc2, Lc3, act_k ? g_c : 0.0f, sg_base);\n"
    "        if (act_k) {\n"
    "            g_out[b * nza + iz * na + i] = g_c;\n"
    "            kfe_loc += fabs(atg);\n"
    "            kagg_loc += s_a[i] * g_c;\n"
    "        }\n"
    "        g_p = g_c; g_c = g_n; u_p = up;\n"
    "    }\n"
    "    float kfe_all = simd_sum(kfe_loc);\n"
    "    float kagg_all = simd_sum(kagg_loc);\n"
    "    if (sid == 0u) {\n"
    "        if (!isfinite(kfe_all) || !isfinite(kagg_all)) st_set(st, ST_RANGE);\n"
    "        if ((p.mask & 16u) != 0u) {\n"
    "            resid_out[b * 3u + 1u] = kfe_all;\n"
    "            resid_out[b * 3u + 2u] = kagg_all;\n"
    "        }\n"
    "        st_max_aux_f(st, kfe_all);\n"
    "    }\n"
    "}\n"
    "\n"
    "// General device-scratch MFG kernel (na > 512 || nz > 4, 1 thread/econ block-Thomas)\n"
    "inline bool mfg_inv_nz(thread float *A, thread float *Ai, uint nz) {\n"
    "    for (uint i = 0u; i < nz; i++) for (uint j = 0u; j < nz; j++) Ai[i * nz + j] = (i == j) ? 1.0f : 0.0f;\n"
    "    for (uint k = 0u; k < nz; k++) {\n"
    "        uint piv = k; float mx = fabs(A[k * nz + k]);\n"
    "        for (uint r = k + 1u; r < nz; r++) { float av = fabs(A[r * nz + k]); if (av > mx) { mx = av; piv = r; } }\n"
    "        if (!(mx > 1e-25f) || !isfinite(mx)) return false;\n"
    "        if (piv != k) {\n"
    "            for (uint c = 0u; c < nz; c++) {\n"
    "                float t = A[k * nz + c]; A[k * nz + c] = A[piv * nz + c]; A[piv * nz + c] = t;\n"
    "                t = Ai[k * nz + c]; Ai[k * nz + c] = Ai[piv * nz + c]; Ai[piv * nz + c] = t;\n"
    "            }\n"
    "        }\n"
    "        float d = A[k * nz + k];\n"
    "        for (uint c = 0u; c < nz; c++) { A[k * nz + c] /= d; Ai[k * nz + c] /= d; }\n"
    "        for (uint r = 0u; r < nz; r++) {\n"
    "            if (r == k) continue;\n"
    "            float f = A[r * nz + k]; if (f == 0.0f) continue;\n"
    "            for (uint c = 0u; c < nz; c++) { A[r * nz + c] -= f * A[k * nz + c]; Ai[r * nz + c] -= f * Ai[k * nz + c]; }\n"
    "        }\n"
    "    }\n"
    "    return true;\n"
    "}\n"
    "\n"
    "kernel void k_mfg_gen(device const float *a_grid [[buffer(0)]],\n"
    "                      device const float *z_grid [[buffer(1)]],\n"
    "                      device const float *lam [[buffer(2)]],\n"
    "                      device const float *ep [[buffer(3)]],\n"
    "                      device const float *v_init [[buffer(4)]],\n"
    "                      device float *v_out [[buffer(5)]],\n"
    "                      device float *c_out [[buffer(6)]],\n"
    "                      device float *g_out [[buffer(7)]],\n"
    "                      device float *s_out [[buffer(8)]],\n"
    "                      device float *resid_out [[buffer(9)]],\n"
    "                      device float *scratch [[buffer(10)]],\n"
    "                      device EconStat *st [[buffer(11)]],\n"
    "                      constant EconMfgP &p [[buffer(12)]],\n"
    "                      uint gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
    "    uint b = p.b_start + gid;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint na = p.na, nz = p.nz, nza = na * nz, nz2 = nz * nz;\n"
    "    bool shared_mk = (p.mask & 1u) != 0u, fixed_it = (p.mask & 2u) != 0u, has_init = (p.mask & 4u) != 0u;\n"
    "    float rho = ep[b * 4u], gamma = ep[b * 4u + 1u], r = ep[b * 4u + 2u], w = ep[b * 4u + 3u];\n"
    "    float inv_g = 1.0f / gamma, inv_dt = 1.0f / p.dt_hjb;\n"
    "    if (!isfinite(inv_g) || !(inv_g > 0.0f) || !isfinite(inv_dt) || !(inv_dt > 0.0f)) {\n"
    "        st_set(st, ST_RANGE);\n"
    "        return;\n"
    "    }\n"
    "    uint zb = shared_mk ? 0u : b * nz, lb = shared_mk ? 0u : b * nz2;\n"
    "    // Scratch per econ: v(nza), la(nza), ua(nza), rhs(nza), y(nza), g(nza), W(na*nz2)\n"
    "    size_t sc_stride = (size_t)6u * nza + (size_t)na * nz2;\n"
    "    device float *vv = scratch + (size_t)gid * sc_stride;\n"
    "    device float *la = vv + nza;\n"
    "    device float *ua = la + nza;\n"
    "    device float *rh = ua + nza;\n"
    "    device float *yv = rh + nza;\n"
    "    device float *gg = yv + nza;\n"
    "    device float *Wb = gg + nza;\n"
    "\n"
    "    float L_ex[256], C_m[256], Dp[256], Di[256], rm[16];\n"
    "    for (uint iz = 0u; iz < nz; iz++) {\n"
    "        float os = 0.0f;\n"
    "        for (uint zp = 0u; zp < nz; zp++) {\n"
    "            if (zp == iz) continue;\n"
    "            float val = lam[lb + iz * nz + zp]; L_ex[iz * nz + zp] = val; os += val;\n"
    "        }\n"
    "        L_ex[iz * nz + iz] = -os;\n"
    "    }\n"
    "    for (uint i = 0u; i < nz2; i++) C_m[i] = -L_ex[i];\n"
    "    for (uint i = 0u; i < na; i++) {\n"
    "        for (uint iz = 0u; iz < nz; iz++) {\n"
    "            float v0;\n"
    "            if (has_init) v0 = v_init[b * nza + iz * na + i];\n"
    "            else { float inc = r * a_grid[i] + w * z_grid[zb + iz]; if (inc < 1e-12f) inc = 1e-12f; v0 = crra_util(inc, gamma) / rho; }\n"
    "            if (!isfinite(v0)) { st_set(st, ST_RANGE); return; }\n"
    "            vv[i * nz + iz] = v0;\n"
    "        }\n"
    "    }\n"
    "    uint it_used = 0u;\n"
    "    for (uint it = 0u; it < p.max_hjb; it++) {\n"
    "        it_used = it + 1u;\n"
    "        for (uint i = 0u; i < na; i++) {\n"
    "            float ai = a_grid[i], daf = (i + 1u < na) ? (a_grid[i + 1u] - ai) : 1.0f, dab = (i > 0u) ? (ai - a_grid[i - 1u]) : 1.0f;\n"
    "            for (uint iz = 0u; iz < nz; iz++) {\n"
    "                uint idx = i * nz + iz;\n"
    "                float inc = r * ai + w * z_grid[zb + iz], c0 = inc > 1e-12f ? inc : 1e-12f, mu0 = crra_mu(c0, gamma);\n"
    "                float dvf = (i + 1u < na) ? (vv[(i + 1u) * nz + iz] - vv[idx]) / daf : mu0;\n"
    "                float dvb = (i > 0u) ? (vv[idx] - vv[(i - 1u) * nz + iz]) / dab : mu0;\n"
    "                float cf = crra_inv_mu(dvf > 1e-12f ? dvf : 1e-12f, gamma, inv_g);\n"
    "                float cb = crra_inv_mu(dvb > 1e-12f ? dvb : 1e-12f, gamma, inv_g);\n"
    "                float sf = (i + 1u < na) ? (inc - cf) : 0.0f, sb = (i > 0u) ? (inc - cb) : 0.0f;\n"
    "                bool uf = (sf > 0.0f), ub = (sb < 0.0f);\n"
    "                if (uf && ub) { if (crra_util(cf, gamma) + dvf * sf >= crra_util(cb, gamma) + dvb * sb) ub = false; else uf = false; }\n"
    "                float cs = uf ? cf : (ub ? cb : c0);\n"
    "                la[idx] = ub ? (-sb) / dab : 0.0f; ua[idx] = uf ? sf / daf : 0.0f;\n"
    "                rh[idx] = crra_util(cs, gamma) + inv_dt * vv[idx];\n"
    "            }\n"
    "        }\n"
    "        for (uint i = 0u; i < na; i++) {\n"
    "            for (uint rr = 0u; rr < nz; rr++) {\n"
    "                float lv = (i > 0u) ? -la[i * nz + rr] : 0.0f;\n"
    "                for (uint cc = 0u; cc < nz; cc++) {\n"
    "                    float val = C_m[rr * nz + cc] + (rr == cc ? (rho + inv_dt + la[i * nz + rr] + ua[i * nz + rr]) : 0.0f);\n"
    "                    if (i > 0u) val -= lv * Wb[(i - 1u) * nz2 + rr * nz + cc];\n"
    "                    Dp[rr * nz + cc] = val;\n"
    "                }\n"
    "                rm[rr] = rh[i * nz + rr] - (i > 0u ? lv * yv[(i - 1u) * nz + rr] : 0.0f);\n"
    "            }\n"
    "            if (!mfg_inv_nz(Dp, Di, nz)) { st_set(st, ST_RANGE); return; }\n"
    "            for (uint rr = 0u; rr < nz; rr++) {\n"
    "                float s = 0.0f; for (uint cc = 0u; cc < nz; cc++) s += Di[rr * nz + cc] * rm[cc];\n"
    "                yv[i * nz + rr] = s;\n"
    "                if (i + 1u < na) for (uint cc = 0u; cc < nz; cc++) Wb[i * nz2 + rr * nz + cc] = Di[rr * nz + cc] * (-ua[i * nz + cc]);\n"
    "            }\n"
    "        }\n"
    "        float max_dv = 0.0f;\n"
    "        for (int i = int(na) - 1; i >= 0; i--) {\n"
    "            for (uint rr = 0u; rr < nz; rr++) {\n"
    "                float s = yv[uint(i) * nz + rr];\n"
    "                if (i + 1 < int(na)) for (uint cc = 0u; cc < nz; cc++) s -= Wb[uint(i) * nz2 + rr * nz + cc] * gg[uint(i + 1) * nz + cc];\n"
    "                if (!isfinite(s)) { st_set(st, ST_RANGE); return; }\n"
    "                float dv = fabs(s - vv[uint(i) * nz + rr]) / (1.0f + fabs(vv[uint(i) * nz + rr]));\n"
    "                if (dv > max_dv) max_dv = dv;\n"
    "                gg[uint(i) * nz + rr] = s;\n"
    "            }\n"
    "        }\n"
    "        for (uint idx = 0u; idx < nza; idx++) vv[idx] = gg[idx];\n"
    "        if (!fixed_it && max_dv <= p.tol_hjb) break;\n"
    "    }\n"
    "    float hjb_res = 0.0f;\n"
    "    for (uint i = 0u; i < na; i++) {\n"
    "        float ai = a_grid[i], daf = (i + 1u < na) ? (a_grid[i + 1u] - ai) : 1.0f, dab = (i > 0u) ? (ai - a_grid[i - 1u]) : 1.0f;\n"
    "        for (uint iz = 0u; iz < nz; iz++) {\n"
    "            uint idx = i * nz + iz;\n"
    "            float inc = r * ai + w * z_grid[zb + iz], c0 = inc > 1e-12f ? inc : 1e-12f, mu0 = crra_mu(c0, gamma);\n"
    "            float dvf = (i + 1u < na) ? (vv[(i + 1u) * nz + iz] - vv[idx]) / daf : mu0;\n"
    "            float dvb = (i > 0u) ? (vv[idx] - vv[(i - 1u) * nz + iz]) / dab : mu0;\n"
    "            float cf = crra_inv_mu(dvf > 1e-12f ? dvf : 1e-12f, gamma, inv_g);\n"
    "            float cb = crra_inv_mu(dvb > 1e-12f ? dvb : 1e-12f, gamma, inv_g);\n"
    "            float sf = (i + 1u < na) ? (inc - cf) : 0.0f, sb = (i > 0u) ? (inc - cb) : 0.0f;\n"
    "            bool uf = (sf > 0.0f), ub = (sb < 0.0f);\n"
    "            if (uf && ub) { if (crra_util(cf, gamma) + dvf * sf >= crra_util(cb, gamma) + dvb * sb) ub = false; else uf = false; }\n"
    "            float cs = uf ? cf : (ub ? cb : c0), ss = uf ? sf : (ub ? sb : 0.0f);\n"
    "            la[idx] = ub ? (-sb) / dab : 0.0f; ua[idx] = uf ? sf / daf : 0.0f;\n"
    "            if (!isfinite(vv[idx]) || !isfinite(cs) || ((p.mask & 8u) != 0u && !isfinite(ss))) { st_set(st, ST_RANGE); return; }\n"
    "            v_out[b * nza + iz * na + i] = vv[idx];\n"
    "            c_out[b * nza + iz * na + i] = cs;\n"
    "            if ((p.mask & 8u) != 0u) s_out[b * nza + iz * na + i] = ss;\n"
    "            float av = -(la[idx] + ua[idx]) * vv[idx];\n"
    "            if (i > 0u) av += la[idx] * vv[(i - 1u) * nz + iz];\n"
    "            if (i + 1u < na) av += ua[idx] * vv[(i + 1u) * nz + iz];\n"
    "            for (uint zp = 0u; zp < nz; zp++) av += L_ex[iz * nz + zp] * vv[i * nz + zp];\n"
    "            float uc = crra_util(cs, gamma);\n"
    "            float hr = fabs(rho * vv[idx] - uc - av) / (1.0f + fabs(uc));\n"
    "            if (hr > hjb_res) hjb_res = hr;\n"
    "            gg[idx] = 1.0f / float(nza);\n"
    "        }\n"
    "    }\n"
    "    for (uint iz = 0u; iz < nz; iz++) for (uint zp = 0u; zp < nz; zp++) C_m[iz * nz + zp] = -p.dt_kfe * L_ex[zp * nz + iz];\n"
    "    for (uint kit = 0u; kit < p.max_kfe; kit++) {\n"
    "        for (uint i = 0u; i < na; i++) {\n"
    "            for (uint rr = 0u; rr < nz; rr++) {\n"
    "                float lv = (i > 0u) ? -p.dt_kfe * ua[(i - 1u) * nz + rr] : 0.0f;\n"
    "                for (uint cc = 0u; cc < nz; cc++) {\n"
    "                    float val = C_m[rr * nz + cc] + (rr == cc ? (1.0f + p.dt_kfe * (la[i * nz + rr] + ua[i * nz + rr])) : 0.0f);\n"
    "                    if (i > 0u) val -= lv * Wb[(i - 1u) * nz2 + rr * nz + cc];\n"
    "                    Dp[rr * nz + cc] = val;\n"
    "                }\n"
    "                rm[rr] = gg[i * nz + rr] - (i > 0u ? lv * yv[(i - 1u) * nz + rr] : 0.0f);\n"
    "            }\n"
    "            if (!mfg_inv_nz(Dp, Di, nz)) { st_set(st, ST_RANGE); return; }\n"
    "            for (uint rr = 0u; rr < nz; rr++) {\n"
    "                float s = 0.0f; for (uint cc = 0u; cc < nz; cc++) s += Di[rr * nz + cc] * rm[cc];\n"
    "                yv[i * nz + rr] = s;\n"
    "                if (i + 1u < na) for (uint cc = 0u; cc < nz; cc++) Wb[i * nz2 + rr * nz + cc] = Di[rr * nz + cc] * (-p.dt_kfe * la[(i + 1u) * nz + cc]);\n"
    "            }\n"
    "        }\n"
    "        float sm = 0.0f;\n"
    "        for (int i = int(na) - 1; i >= 0; i--) {\n"
    "            for (uint rr = 0u; rr < nz; rr++) {\n"
    "                float s = yv[uint(i) * nz + rr];\n"
    "                if (i + 1 < int(na)) for (uint cc = 0u; cc < nz; cc++) s -= Wb[uint(i) * nz2 + rr * nz + cc] * rh[uint(i + 1) * nz + cc];\n"
    "                if (s < 0.0f) s = 0.0f; rh[uint(i) * nz + rr] = s; sm += s;\n"
    "            }\n"
    "        }\n"
    "        float inv_s = sm > 0.0f ? 1.0f / sm : (1.0f / float(nza));\n"
    "        float l1s = 0.0f;\n"
    "        for (uint idx = 0u; idx < nza; idx++) { float gv = rh[idx] * inv_s; l1s += fabs(gv - gg[idx]); gg[idx] = gv; }\n"
    "        if (!fixed_it && l1s <= p.tol_kfe * 0.25f) break;\n"
    "    }\n"
    "    float kfe_l1 = 0.0f, k_agg = 0.0f;\n"
    "    for (uint i = 0u; i < na; i++) {\n"
    "        for (uint iz = 0u; iz < nz; iz++) {\n"
    "            uint idx = i * nz + iz;\n"
    "            g_out[b * nza + iz * na + i] = gg[idx];\n"
    "            float atg = -(la[idx] + ua[idx]) * gg[idx];\n"
    "            if (i > 0u) atg += ua[(i - 1u) * nz + iz] * gg[(i - 1u) * nz + iz];\n"
    "            if (i + 1u < na) atg += la[(i + 1u) * nz + iz] * gg[(i + 1u) * nz + iz];\n"
    "            for (uint zp = 0u; zp < nz; zp++) atg += L_ex[zp * nz + iz] * gg[i * nz + zp];\n"
    "            kfe_l1 += fabs(atg); k_agg += a_grid[i] * gg[idx];\n"
    "        }\n"
    "    }\n"
    "    if (!isfinite(hjb_res) || !isfinite(kfe_l1) || !isfinite(k_agg)) { st_set(st, ST_RANGE); return; }\n"
    "    if ((p.mask & 16u) != 0u) { resid_out[b * 3u] = hjb_res; resid_out[b * 3u + 1u] = kfe_l1; resid_out[b * 3u + 2u] = k_agg; }\n"
    "    st_max_it(st, it_used); st_max_aux_f(st, kfe_l1);\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Pillar 6: Walrasian Arrow-Debreu Pure-Exchange Homotopy-Newton Solver\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void k_wal_val(device const float *alpha_in [[buffer(0)]],\n"
    "                      device const float *endow_in [[buffer(1)]],\n"
    "                      device const float *sigma_in [[buffer(2)]],\n"
    "                      device const float *p_init_in [[buffer(3)]],\n"
    "                      device EconStat *st [[buffer(4)]],\n"
    "                      constant EconWalP &p [[buffer(5)]],\n"
    "                      uint gid [[thread_position_in_grid]],\n"
    "                      uint gsz [[threads_per_grid]]) {\n"
    "    uint flags = 0u;\n"
    "    uint N = p.N, H = p.H, hn = H * N, span = p.b_end - p.b_start;\n"
    "    for (uint idx = gid; idx < span; idx += gsz) {\n"
    "        uint b = p.b_start + idx;\n"
    "        uint base = b * hn;\n"
    "        uint sb = b * H;\n"
    "        uint bad_nf = 0u;\n"
    "        for (uint h = 0u; h < H; h++) {\n"
    "            float sv = sigma_in[sb + h];\n"
    "            if (!isfinite(sv)) { flags |= ST_NONFIN; bad_nf = 1u; }\n"
    "            else if (!(sv > 0.0f)) flags |= ST_RANGE;\n"
    "            float ra = 0.0f, re = 0.0f;\n"
    "            for (uint j = 0u; j < N; j++) {\n"
    "                float av = alpha_in[base + h * N + j];\n"
    "                float ev = endow_in[base + h * N + j];\n"
    "                if (!isfinite(av) || !isfinite(ev)) { flags |= ST_NONFIN; bad_nf = 1u; }\n"
    "                else {\n"
    "                    if (av < 0.0f || ev < 0.0f) flags |= ST_RANGE;\n"
    "                    ra += av; re += ev;\n"
    "                }\n"
    "            }\n"
    "            if (bad_nf == 0u && (!(ra > 0.0f) || !(re > 0.0f))) flags |= ST_RANGE;\n"
    "        }\n"
    "        if ((p.mask & 2u) != 0u) {\n"
    "            for (uint j = 0u; j < N; j++) {\n"
    "                float pv = p_init_in[b * N + j];\n"
    "                if (!isfinite(pv)) { flags |= ST_NONFIN; bad_nf = 1u; }\n"
    "                else if (!(pv > 0.0f)) flags |= ST_RANGE;\n"
    "            }\n"
    "        }\n"
    "        if (bad_nf == 0u) {\n"
    "            for (uint j = 0u; j < N; j++) {\n"
    "                float ej = 0.0f;\n"
    "                for (uint h = 0u; h < H; h++) ej += endow_in[base + h * N + j];\n"
    "                if (!isfinite(ej) || !(ej > 0.0f)) flags |= ST_RANGE;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (flags != 0u) st_set(st, flags);\n"
    "}\n"
    "\n"
    "// Fast register-resident 1-simdgroup-per-economy Walrasian Newton solver\n"
    "// (N <= 32, TG = 128 = 4 economies/TG, < 1 KiB SRAM!).\n"
    "kernel void k_wal_sg32(device const float *alpha_in [[buffer(0)]],\n"
    "                       device const float *endow_in [[buffer(1)]],\n"
    "                       device const float *sigma_in [[buffer(2)]],\n"
    "                       device const float *p_init_in [[buffer(3)]],\n"
    "                       device float *p_out [[buffer(4)]],\n"
    "                       device float *z_out [[buffer(5)]],\n"
    "                       device float *stats_out [[buffer(6)]],\n"
    "                       device EconStat *st [[buffer(7)]],\n"
    "                       constant EconWalP &p [[buffer(8)]],\n"
    "                       uint tg_id [[threadgroup_position_in_grid]],\n"
    "                       uint tid [[thread_position_in_threadgroup]],\n"
    "                       uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                       uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "\n"
    "    uint econ_idx = tg_id * 4u + sg_id;\n"
    "    uint b = p.b_start + econ_idx;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint N = p.N, H = p.H, m = N - 1u, hn = H * N;\n"
    "    bool fixed_it = (p.mask & 1u) != 0u;\n"
    "    bool has_init = (p.mask & 2u) != 0u;\n"
    "    uint base = b * hn, sb = b * H;\n"
    "    bool act = (sid < N);\n"
    "\n"
    "    // Aggregate endowment E_j for good j = sid in df2\n"
    "    df2 E_df = {0.0f, 0.0f};\n"
    "    if (act) {\n"
    "        for (uint h = 0u; h < H; h++) E_df = df_add(E_df, df_make(endow_in[base + h * N + sid]));\n"
    "    }\n"
    "    float Ej = E_df.hi + E_df.lo;\n"
    "\n"
    "    // Initial log-prices q_j (q_{N-1} = 0)\n"
    "    float qj = 0.0f;\n"
    "    if (has_init) {\n"
    "        float pj0 = act ? p_init_in[b * N + sid] : 1.0f;\n"
    "        float pref = simd_broadcast(pj0, N - 1u);\n"
    "        qj = act ? (log(pj0) - log(pref)) : 0.0f;\n"
    "        if (sid == N - 1u) qj = 0.0f;\n"
    "    }\n"
    "\n"
    "    // Register-resident Jacobian row (zero threadgroup spill)\n"
    "    float J_row[32];\n"
    "    uint it_used = 0u;\n"
    "\n"
    "    for (uint it = 0u; it < p.max_iters; it++) {\n"
    "        it_used = it + 1u;\n"
    "        // Simplex prices p_j = exp(q_j - qmax) / sum\n"
    "        float qm = simd_max(act ? qj : -INFINITY);\n"
    "        float ep_j = act ? exp(qj - qm) : 0.0f;\n"
    "        float psum = simd_sum(ep_j);\n"
    "        float pj = act ? (ep_j / psum) : 0.0f;\n"
    "\n"
    "        // Assemble G_j (in df2) and analytical Jacobian row J_row[0..m-1]\n"
    "        df2 G_df = act ? df_neg(df_two_prod(pj, Ej)) : df2{0.0f, 0.0f};\n"
    "        for (uint k = 0u; k < m; k++) J_row[k] = 0.0f;\n"
    "        if (sid < m) J_row[sid] = -pj * Ej;\n"
    "\n"
    "        for (uint h = 0u; h < H; h++) {\n"
    "            float ah = act ? alpha_in[base + h * N + sid] : 0.0f;\n"
    "            float eh = act ? endow_in[base + h * N + sid] : 0.0f;\n"
    "            float sig = sigma_in[sb + h];\n"
    "            float oms = 1.0f - sig;\n"
    "            float pe_j = pj * eh;\n"
    "            float mh = simd_sum(pe_j);\n"
    "            float sj = 0.0f;\n"
    "            if (fabs(oms) < 1e-5f) {\n"
    "                float asum = simd_sum(ah);\n"
    "                sj = act ? (ah / asum) : 0.0f;\n"
    "            } else {\n"
    "                float sc_m = fmax(1.0f, fabs(oms));\n"
    "                float lt = (act && ah > 0.0f) ? (log(ah) / sc_m + (oms / sc_m) * qj) : -INFINITY;\n"
    "                float lmx = simd_max(lt);\n"
    "                float wt = (act && isfinite(lt)) ? exp((lt - lmx) * sc_m) : 0.0f;\n"
    "                float ws = simd_sum(wt);\n"
    "                sj = act ? (wt / ws) : 0.0f;\n"
    "            }\n"
    "            if (act) G_df = df_add(G_df, df_two_prod(sj, mh));\n"
    "            float com = oms * mh;\n"
    "            float sj_com = com * sj;\n"
    "            if (sid < m) J_row[sid] += sj_com;\n"
    "            for (uint k = 0u; k < m; k++) {\n"
    "                float pek = simd_shuffle(pe_j, k);\n"
    "                float sk  = simd_shuffle(sj, k);\n"
    "                if (sid < m) J_row[k] += sj * pek - sj_com * sk;\n"
    "            }\n"
    "        }\n"
    "        float Gj = G_df.hi + G_df.lo;\n"
    "        float Zj = act ? (Gj / pj) : 0.0f;\n"
    "        float z_inf = simd_max(act ? fabs(Zj) : 0.0f);\n"
    "        if (!fixed_it && z_inf <= p.tol) break;\n"
    "        float g2 = simd_sum(act ? Gj * Gj : 0.0f);\n"
    "\n"
    "        // Simdgroup-parallel partial-pivoting Gaussian elimination on J_row * dq = -G\n"
    "        // Each thread sid < m owns row sid in registers (pure simd_shuffle).\n"
    "        float rhs_r = (sid < m) ? -Gj : 0.0f;\n"
    "        uint lu_ok = 1u;\n"
    "        for (uint k = 0u; k < m; k++) {\n"
    "            float col_v = (sid >= k && sid < m) ? fabs(J_row[k]) : -1.0f;\n"
    "            float mx = simd_max(col_v);\n"
    "            if (!(mx > 1e-13f) || !isfinite(mx)) { lu_ok = 0u; break; }\n"
    "            uint cand_id = (col_v == mx && sid >= k && sid < m) ? sid : 64u;\n"
    "            uint piv = simd_min(cand_id);\n"
    "            if (piv != k) {\n"
    "                for (uint c = k; c < m; c++) {\n"
    "                    float vk = simd_shuffle(J_row[c], k);\n"
    "                    float vp = simd_shuffle(J_row[c], piv);\n"
    "                    if (sid == k) J_row[c] = vp;\n"
    "                    else if (sid == piv) J_row[c] = vk;\n"
    "                }\n"
    "                float rk = simd_shuffle(rhs_r, k);\n"
    "                float rp = simd_shuffle(rhs_r, piv);\n"
    "                if (sid == k) rhs_r = rp;\n"
    "                else if (sid == piv) rhs_r = rk;\n"
    "            }\n"
    "            float piv_k = simd_shuffle(J_row[k], k);\n"
    "            float f = (sid > k && sid < m) ? (J_row[k] / piv_k) : 0.0f;\n"
    "            if (sid > k && sid < m) J_row[k] = 0.0f;\n"
    "            for (uint c = k + 1u; c < m; c++) {\n"
    "                float pkc = simd_shuffle(J_row[c], k);\n"
    "                if (sid > k && sid < m) J_row[c] -= f * pkc;\n"
    "            }\n"
    "            float rhsk = simd_shuffle(rhs_r, k);\n"
    "            if (sid > k && sid < m) rhs_r -= f * rhsk;\n"
    "        }\n"
    "        float dqj = 0.0f;\n"
    "        if (lu_ok != 0u) {\n"
    "            // Register-only back-substitution via simd_shuffle\n"
    "            for (int k = int(m) - 1; k >= 0; k--) {\n"
    "                float val = (sid == uint(k)) ? (rhs_r / J_row[uint(k)]) : 0.0f;\n"
    "                float xk = simd_shuffle(val, uint(k));\n"
    "                if (sid == uint(k)) dqj = xk;\n"
    "                else if (sid < uint(k)) rhs_r -= J_row[uint(k)] * xk;\n"
    "            }\n"
    "            float dmax = simd_max(sid < m ? fabs(dqj) : 0.0f);\n"
    "            uint any_nf = simd_max((sid < m && !isfinite(dqj)) ? 1u : 0u);\n"
    "            if (any_nf != 0u) lu_ok = 0u;\n"
    "            else if (dmax > 2.5f) dqj *= (2.5f / dmax);\n"
    "        }\n"
    "\n"
    "        // Armijo backtracking line search\n"
    "        bool accepted = false;\n"
    "        if (lu_ok != 0u) {\n"
    "            float step = 1.0f;\n"
    "            for (uint ls = 0u; ls < 12u; ls++) {\n"
    "                float qt = (sid < m) ? (qj + step * dqj) : 0.0f;\n"
    "                float qtm = simd_max(act ? qt : -INFINITY);\n"
    "                float ept = act ? exp(qt - qtm) : 0.0f;\n"
    "                float pst = simd_sum(ept);\n"
    "                float pjt = act ? (ept / pst) : 0.0f;\n"
    "                df2 Gt = act ? df_neg(df_two_prod(pjt, Ej)) : df2{0.0f, 0.0f};\n"
    "                for (uint h = 0u; h < H; h++) {\n"
    "                    float ah = act ? alpha_in[base + h * N + sid] : 0.0f;\n"
    "                    float eh = act ? endow_in[base + h * N + sid] : 0.0f;\n"
    "                    float sig = sigma_in[sb + h], oms = 1.0f - sig;\n"
    "                    float mh = simd_sum(pjt * eh);\n"
    "                    float sj = 0.0f;\n"
    "                    if (fabs(oms) < 1e-5f) {\n"
    "                        float asum = simd_sum(ah);\n"
    "                        sj = act ? (ah / asum) : 0.0f;\n"
    "                    } else {\n"
    "                        float sc_m = fmax(1.0f, fabs(oms));\n"
    "                        float lt = (act && ah > 0.0f) ? (log(ah) / sc_m + (oms / sc_m) * qt) : -INFINITY;\n"
    "                        float lmx = simd_max(lt);\n"
    "                        float wt = (act && isfinite(lt)) ? exp((lt - lmx) * sc_m) : 0.0f;\n"
    "                        float ws = simd_sum(wt);\n"
    "                        sj = act ? (wt / ws) : 0.0f;\n"
    "                    }\n"
    "                    if (act) Gt = df_add(Gt, df_two_prod(sj, mh));\n"
    "                }\n"
    "                float Gtf = Gt.hi + Gt.lo;\n"
    "                float g2t = simd_sum(act ? Gtf * Gtf : 0.0f);\n"
    "                if (isfinite(g2t) && g2t < g2 * (1.0f - 1e-4f * step)) {\n"
    "                    qj = qt;\n"
    "                    accepted = true;\n"
    "                    break;\n"
    "                }\n"
    "                step *= 0.5f;\n"
    "            }\n"
    "        }\n"
    "        if (!accepted) {\n"
    "            float z_over_e = act ? (Zj / Ej) : 0.0f;\n"
    "            float zref = simd_broadcast(z_over_e, N - 1u);\n"
    "            if (sid < m) {\n"
    "                float dz = z_over_e - zref;\n"
    "                if (dz > 1.0f) dz = 1.0f;\n"
    "                if (dz < -1.0f) dz = -1.0f;\n"
    "                qj += 0.25f * dz;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Final exact evaluation at converged qj\n"
    "    float qm = simd_max(act ? qj : -INFINITY);\n"
    "    float ep_j = act ? exp(qj - qm) : 0.0f;\n"
    "    float psum = simd_sum(ep_j);\n"
    "    float pj = act ? (ep_j / psum) : 0.0f;\n"
    "    df2 G_df = act ? df_neg(df_two_prod(pj, Ej)) : df2{0.0f, 0.0f};\n"
    "    for (uint h = 0u; h < H; h++) {\n"
    "        float ah = act ? alpha_in[base + h * N + sid] : 0.0f;\n"
    "        float eh = act ? endow_in[base + h * N + sid] : 0.0f;\n"
    "        float sig = sigma_in[sb + h], oms = 1.0f - sig;\n"
    "        float mh = simd_sum(pj * eh);\n"
    "        float sj = 0.0f;\n"
    "        if (fabs(oms) < 1e-5f) {\n"
    "            float asum = simd_sum(ah);\n"
    "            sj = act ? (ah / asum) : 0.0f;\n"
    "        } else {\n"
    "            float sc_m = fmax(1.0f, fabs(oms));\n"
    "            float lt = (act && ah > 0.0f) ? (log(ah) / sc_m + (oms / sc_m) * qj) : -INFINITY;\n"
    "            float lmx = simd_max(lt);\n"
    "            float wt = (act && isfinite(lt)) ? exp((lt - lmx) * sc_m) : 0.0f;\n"
    "            float ws = simd_sum(wt);\n"
    "            sj = act ? (wt / ws) : 0.0f;\n"
    "        }\n"
    "        if (act) G_df = df_add(G_df, df_two_prod(sj, mh));\n"
    "    }\n"
    "    float Gj = G_df.hi + G_df.lo;\n"
    "    float Zj = (act && pj > 0.0f) ? (Gj / pj) : (act ? NAN : 0.0f);\n"
    "    uint bad_out = (act && (!isfinite(pj) || !(pj > 0.0f) || !isfinite(Zj))) ? 1u : 0u;\n"
    "    if (act) {\n"
    "        p_out[b * N + sid] = pj;\n"
    "        z_out[b * N + sid] = Zj;\n"
    "    }\n"
    "    float z_inf = simd_max(act ? fabs(Zj) : 0.0f);\n"
    "    float wlaw = fabs(simd_sum(act ? (pj * Zj) : 0.0f));\n"
    "    if (!isfinite(z_inf) || !isfinite(wlaw)) bad_out = 1u;\n"
    "    uint any_bad = simd_max(bad_out);\n"
    "    if (sid == 0u) {\n"
    "        if (any_bad != 0u) st_set(st, ST_RANGE);\n"
    "        if ((p.mask & 4u) != 0u) {\n"
    "            stats_out[b * 3u]      = z_inf;\n"
    "            stats_out[b * 3u + 1u] = wlaw;\n"
    "            stats_out[b * 3u + 2u] = float(it_used);\n"
    "        }\n"
    "        st_max_it(st, it_used);\n"
    "        st_max_aux_f(st, z_inf);\n"
    "    }\n"
    "}\n"
    "\n"
    "// General Walrasian solver for 32 < N <= 128 (1 TG = 128 threads per econ)\n"
    "kernel void k_wal_gen(device const float *alpha_in [[buffer(0)]],\n"
    "                      device const float *endow_in [[buffer(1)]],\n"
    "                      device const float *sigma_in [[buffer(2)]],\n"
    "                      device const float *p_init_in [[buffer(3)]],\n"
    "                      device float *p_out [[buffer(4)]],\n"
    "                      device float *z_out [[buffer(5)]],\n"
    "                      device float *stats_out [[buffer(6)]],\n"
    "                      device float *scratch [[buffer(7)]],\n"
    "                      device EconStat *st [[buffer(8)]],\n"
    "                      constant EconWalP &p [[buffer(9)]],\n"
    "                      uint tg_id [[threadgroup_position_in_grid]],\n"
    "                      uint tid [[thread_position_in_threadgroup]],\n"
    "                      uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                      uint sid [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup uint tg_skip[1];\n"
    "    if (tid == 0u) tg_skip[0] = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_skip[0] != 0u) return;\n"
    "    uint b = p.b_start + tg_id;\n"
    "    if (b >= p.b_end) return;\n"
    "    uint N = p.N, H = p.H, m = N - 1u, hn = H * N;\n"
    "    bool fixed_it = (p.mask & 1u) != 0u, has_init = (p.mask & 2u) != 0u;\n"
    "    uint base = b * hn, sb = b * H;\n"
    "    device float *J = scratch + (size_t)tg_id * (size_t)(m * m);\n"
    "    threadgroup float s_q[128], s_p[128], s_E[128], s_G[128], s_Z[128], s_sh[128], s_pe[128], s_dq[128], s_red[8];\n"
    "    threadgroup uint s_piv_id[1];\n"
    "    if (tid < N) {\n"
    "        df2 ed = {0.0f, 0.0f};\n"
    "        for (uint h = 0u; h < H; h++) ed = df_add(ed, df_make(endow_in[base + h * N + tid]));\n"
    "        s_E[tid] = ed.hi + ed.lo;\n"
    "        s_q[tid] = has_init ? (log(p_init_in[b * N + tid]) - log(p_init_in[b * N + N - 1u])) : 0.0f;\n"
    "        if (tid == N - 1u) s_q[tid] = 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint it_used = 0u;\n"
    "    for (uint it = 0u; it < p.max_iters; it++) {\n"
    "        it_used = it + 1u;\n"
    "        float qv = tid < N ? s_q[tid] : -INFINITY;\n"
    "        float sg_m = simd_max(qv); if (sid == 0u) s_red[sg_id] = sg_m;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float qm = fmax(fmax(s_red[0], s_red[1]), fmax(s_red[2], s_red[3]));\n"
    "        float ev = tid < N ? exp(qv - qm) : 0.0f;\n"
    "        float sg_s = simd_sum(ev); if (sid == 0u) s_red[sg_id] = sg_s;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float ps = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n"
    "        if (tid < N) { s_p[tid] = ev / ps; s_G[tid] = -s_p[tid] * s_E[tid]; }\n"
    "        for (uint idx = tid; idx < m * m; idx += 128u) J[idx] = 0.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        if (tid < m) J[tid * m + tid] = -s_p[tid] * s_E[tid];\n"
    "        for (uint h = 0u; h < H; h++) {\n"
    "            float ah = tid < N ? alpha_in[base + h * N + tid] : 0.0f;\n"
    "            float eh = tid < N ? endow_in[base + h * N + tid] : 0.0f;\n"
    "            float sig = sigma_in[sb + h], oms = 1.0f - sig;\n"
    "            float pe = tid < N ? s_p[tid] * eh : 0.0f;\n"
    "            if (tid < N) s_pe[tid] = pe;\n"
    "            float sg_mh = simd_sum(pe); if (sid == 0u) s_red[sg_id] = sg_mh;\n"
    "            float sc_m = fmax(1.0f, fabs(oms));\n"
    "            float lt = (tid < N && ah > 0.0f) ? (log(ah) / sc_m + (oms / sc_m) * s_q[tid]) : -INFINITY;\n"
    "            float sg_lm = simd_max(lt); if (sid == 0u) s_red[4u + sg_id] = sg_lm;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float mh = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n"
    "            float lmx = fmax(fmax(s_red[4], s_red[5]), fmax(s_red[6], s_red[7]));\n"
    "            float wt = (fabs(oms) < 1e-5f) ? ah : ((tid < N && isfinite(lt)) ? exp((lt - lmx) * sc_m) : 0.0f);\n"
    "            float sg_w = simd_sum(wt); if (sid == 0u) s_red[sg_id] = sg_w;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float ws = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n"
    "            if (tid < N) { float sj = wt / ws; s_sh[tid] = sj; s_G[tid] += sj * mh; }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid < m) {\n"
    "                float sj = s_sh[tid], sj_com = oms * mh * sj;\n"
    "                J[tid * m + tid] += sj_com;\n"
    "                for (uint k = 0u; k < m; k++) J[tid * m + k] += sj * s_pe[k] - sj_com * s_sh[k];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (tid < N) s_Z[tid] = s_G[tid] / s_p[tid];\n"
    "        float sg_zi = simd_max(tid < N ? fabs(s_Z[tid]) : 0.0f);\n"
    "        float sg_g2 = simd_sum(tid < N ? s_G[tid] * s_G[tid] : 0.0f);\n"
    "        if (sid == 0u) { s_red[sg_id] = sg_zi; s_red[4u + sg_id] = sg_g2; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float z_inf = fmax(fmax(s_red[0], s_red[1]), fmax(s_red[2], s_red[3]));\n"
    "        float g2 = s_red[4] + s_red[5] + s_red[6] + s_red[7];\n"
    "        if (!fixed_it && z_inf <= p.tol) break;\n"
    "        if (tid < m) s_dq[tid] = -s_G[tid];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint lu_ok = 1u;\n"
    "        for (uint k = 0u; k < m; k++) {\n"
    "            if (tid == 0u) {\n"
    "                uint piv = k; float mx = fabs(J[k * m + k]);\n"
    "                for (uint r = k + 1u; r < m; r++) { float av = fabs(J[r * m + k]); if (av > mx) { mx = av; piv = r; } }\n"
    "                s_piv_id[0] = (mx > 1e-13f && isfinite(mx)) ? piv : 999u;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            uint piv = s_piv_id[0];\n"
    "            if (piv == 999u) { lu_ok = 0u; break; }\n"
    "            if (piv != k) {\n"
    "                for (uint c = k + tid; c < m; c += 128u) { float t = J[k * m + c]; J[k * m + c] = J[piv * m + c]; J[piv * m + c] = t; }\n"
    "                if (tid == 0u) { float t = s_dq[k]; s_dq[k] = s_dq[piv]; s_dq[piv] = t; }\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            if (tid > k && tid < m) {\n"
    "                float f = J[tid * m + k] / J[k * m + k];\n"
    "                J[tid * m + k] = 0.0f;\n"
    "                for (uint c = k + 1u; c < m; c++) J[tid * m + c] -= f * J[k * m + c];\n"
    "                s_dq[tid] -= f * s_dq[k];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (lu_ok != 0u && tid == 0u) {\n"
    "            float dmax = 0.0f;\n"
    "            for (int k = int(m) - 1; k >= 0; k--) {\n"
    "                float s = s_dq[uint(k)];\n"
    "                for (uint c = uint(k) + 1u; c < m; c++) s -= J[uint(k) * m + c] * s_dq[c];\n"
    "                float val = s / J[uint(k) * m + uint(k)];\n"
    "                if (!isfinite(val)) { s_piv_id[0] = 999u; break; }\n"
    "                s_dq[uint(k)] = val;\n"
    "                if (fabs(val) > dmax) dmax = fabs(val);\n"
    "            }\n"
    "            if (s_piv_id[0] != 999u && dmax > 2.5f) {\n"
    "                float sc = 2.5f / dmax;\n"
    "                for (uint k = 0u; k < m; k++) s_dq[k] *= sc;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (s_piv_id[0] == 999u) lu_ok = 0u;\n"
    "        bool accepted = false;\n"
    "        if (lu_ok != 0u) {\n"
    "            float step = 1.0f;\n"
    "            for (uint ls = 0u; ls < 12u; ls++) {\n"
    "                float qt = tid < m ? (s_q[tid] + step * s_dq[tid]) : 0.0f;\n"
    "                float sg_mt = simd_max(tid < N ? qt : -INFINITY); if (sid == 0u) s_red[sg_id] = sg_mt;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                float qmt = fmax(fmax(s_red[0], s_red[1]), fmax(s_red[2], s_red[3]));\n"
    "                float evt = tid < N ? exp(qt - qmt) : 0.0f;\n"
    "                float sg_st = simd_sum(evt); if (sid == 0u) s_red[sg_id] = sg_st;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                float pst = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n"
    "                float pjt = tid < N ? (evt / pst) : 0.0f;\n"
    "                float Gtj = tid < N ? (-pjt * s_E[tid]) : 0.0f;\n"
    "                for (uint h = 0u; h < H; h++) {\n"
    "                    float ah = tid < N ? alpha_in[base + h * N + tid] : 0.0f;\n"
    "                    float eh = tid < N ? endow_in[base + h * N + tid] : 0.0f;\n"
    "                    float sig = sigma_in[sb + h], oms = 1.0f - sig;\n"
    "                    float sg_mh = simd_sum(tid < N ? pjt * eh : 0.0f); if (sid == 0u) s_red[sg_id] = sg_mh;\n"
    "                    float sc_m = fmax(1.0f, fabs(oms));\n"
    "                    float lt = (tid < N && ah > 0.0f) ? (log(ah) / sc_m + (oms / sc_m) * qt) : -INFINITY;\n"
    "                    float sg_lm = simd_max(lt); if (sid == 0u) s_red[4u + sg_id] = sg_lm;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    float mh = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n"
    "                    float lmx = fmax(fmax(s_red[4], s_red[5]), fmax(s_red[6], s_red[7]));\n"
    "                    float wt = (fabs(oms) < 1e-5f) ? ah : ((tid < N && isfinite(lt)) ? exp((lt - lmx) * sc_m) : 0.0f);\n"
    "                    float sg_w = simd_sum(wt); if (sid == 0u) s_red[sg_id] = sg_w;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    float ws = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n"
    "                    if (tid < N) Gtj += (wt / ws) * mh;\n"
    "                }\n"
    "                float sg_gt = simd_sum(tid < N ? Gtj * Gtj : 0.0f); if (sid == 0u) s_red[sg_id] = sg_gt;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                float g2t = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n"
    "                if (isfinite(g2t) && g2t < g2 * (1.0f - 1e-4f * step)) {\n"
    "                    if (tid < m) s_q[tid] = qt;\n"
    "                    accepted = true;\n"
    "                    break;\n"
    "                }\n"
    "                step *= 0.5f;\n"
    "            }\n"
    "        }\n"
    "        if (!accepted && tid < m) {\n"
    "            float dz = s_Z[tid] / s_E[tid] - s_Z[N - 1u] / s_E[N - 1u];\n"
    "            if (dz > 1.0f) dz = 1.0f; if (dz < -1.0f) dz = -1.0f;\n"
    "            s_q[tid] += 0.25f * dz;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    // Final evaluation\n"
    "    float qv = tid < N ? s_q[tid] : -INFINITY;\n"
    "    float sg_m = simd_max(qv); if (sid == 0u) s_red[sg_id] = sg_m;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float qm = fmax(fmax(s_red[0], s_red[1]), fmax(s_red[2], s_red[3]));\n"
    "    float ev = tid < N ? exp(qv - qm) : 0.0f;\n"
    "    float sg_s = simd_sum(ev); if (sid == 0u) s_red[sg_id] = sg_s;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float ps = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n"
    "    float pj = tid < N ? (ev / ps) : 0.0f;\n"
    "    float Gj = tid < N ? (-pj * s_E[tid]) : 0.0f;\n"
    "    for (uint h = 0u; h < H; h++) {\n"
    "        float ah = tid < N ? alpha_in[base + h * N + tid] : 0.0f;\n"
    "        float eh = tid < N ? endow_in[base + h * N + tid] : 0.0f;\n"
    "        float sig = sigma_in[sb + h], oms = 1.0f - sig;\n"
    "        float sg_mh = simd_sum(tid < N ? pj * eh : 0.0f); if (sid == 0u) s_red[sg_id] = sg_mh;\n"
    "        float sc_m = fmax(1.0f, fabs(oms));\n"
    "        float lt = (tid < N && ah > 0.0f) ? (log(ah) / sc_m + (oms / sc_m) * s_q[tid]) : -INFINITY;\n"
    "        float sg_lm = simd_max(lt); if (sid == 0u) s_red[4u + sg_id] = sg_lm;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float mh = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n"
    "        float lmx = fmax(fmax(s_red[4], s_red[5]), fmax(s_red[6], s_red[7]));\n"
    "        float wt = (fabs(oms) < 1e-5f) ? ah : ((tid < N && isfinite(lt)) ? exp((lt - lmx) * sc_m) : 0.0f);\n"
    "        float sg_w = simd_sum(wt); if (sid == 0u) s_red[sg_id] = sg_w;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float ws = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n"
    "        if (tid < N) Gj += (wt / ws) * mh;\n"
    "    }\n"
    "    float Zj = (tid < N && pj > 0.0f) ? (Gj / pj) : (tid < N ? NAN : 0.0f);\n"
    "    uint bad_out = (tid < N && (!isfinite(pj) || !(pj > 0.0f) || !isfinite(Zj))) ? 1u : 0u;\n"
    "    if (tid < N) { p_out[b * N + tid] = pj; z_out[b * N + tid] = Zj; }\n"
    "    float sg_zi = simd_max(tid < N ? fabs(Zj) : 0.0f);\n"
    "    float sg_wl = simd_sum(tid < N ? (pj * Zj) : 0.0f);\n"
    "    uint sg_bd = simd_max(bad_out);\n"
    "    if (sid == 0u) { s_red[sg_id] = sg_zi; s_red[4u + sg_id] = sg_wl; if (sg_bd != 0u) st_set(st, ST_RANGE); }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float z_inf = fmax(fmax(s_red[0], s_red[1]), fmax(s_red[2], s_red[3]));\n"
    "        float wlaw = fabs(s_red[4] + s_red[5] + s_red[6] + s_red[7]);\n"
    "        if (!isfinite(z_inf) || !isfinite(wlaw)) st_set(st, ST_RANGE);\n"
    "        if ((p.mask & 4u) != 0u) { stats_out[b * 3u] = z_inf; stats_out[b * 3u + 1u] = wlaw; stats_out[b * 3u + 2u] = float(it_used); }\n"
    "        st_max_it(st, it_used); st_max_aux_f(st, z_inf);\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Pipeline Cache, Scratch Pool, HETERO Calibration & Lifecycle
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_SUMMARY_F32,
    K_VFI_VAL,
    K_VFI_SRAM,
    K_VFI_GEN,
    K_EGM_VAL,
    K_EGM_SRAM,
    K_EGM_GEN,
    K_AIY_VAL,
    K_AIY_SRAM,
    K_AIY_GEN,
    K_DSGE_VAL,
    K_DSGE_QZ_SG20,
    K_DSGE_QZ_SG32,
    K_MFG_VAL,
    K_MFG_HJB_SRAM,
    K_MFG_KFE_SRAM,
    K_MFG_GEN,
    K_WAL_VAL,
    K_WAL_SG32,
    K_WAL_GEN,
    K_COUNT
};

static const char *const k_econ_fn_names[K_COUNT] = {
    "k_zero_u32",     "k_summary_f32",
    "k_vfi_val",      "k_vfi_sram",      "k_vfi_gen",
    "k_egm_val",      "k_egm_sram",      "k_egm_gen",
    "k_aiy_val",      "k_aiy_sram",      "k_aiy_gen",
    "k_dsge_val",     "k_dsge_qz_sg20",  "k_dsge_qz_sg32",
    "k_mfg_val",      "k_mfg_hjb_sram",  "k_mfg_kfe_sram", "k_mfg_gen",
    "k_wal_val",      "k_wal_sg32",      "k_wal_gen",
};

typedef struct econ_gpu_cache {
    uint64_t registry_id;
    id<MTLComputePipelineState> pso[K_COUNT];
    struct econ_gpu_cache *next;
} econ_gpu_cache;

static pthread_mutex_t g_econ_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static econ_gpu_cache *g_econ_cache_head = NULL;

static econ_gpu_cache *get_econ_gpu_cache(id<MTLDevice> dev, char *msg,
                                          size_t msg_sz)
{
    uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_econ_cache_lock);
    for (econ_gpu_cache *c = g_econ_cache_head; c != NULL; c = c->next) {
        if (c->registry_id == rid) {
            pthread_mutex_unlock(&g_econ_cache_lock);
            return c;
        }
    }
    pthread_mutex_unlock(&g_econ_cache_lock);

    @autoreleasepool {
        NSMutableString *src = [NSMutableString stringWithCapacity:70000u];
        [src appendString:[NSString stringWithUTF8String:k_econ_msl_part1]];
        [src appendString:@"\n"];
        [src appendString:[NSString stringWithUTF8String:k_econ_msl_part2]];
        [src appendString:@"\n"];
        [src appendString:[NSString stringWithUTF8String:k_econ_msl_part3]];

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

        econ_gpu_cache *nc =
            (econ_gpu_cache *)calloc(1u, sizeof(econ_gpu_cache));
        if (nc == NULL) {
            set_msg(msg, msg_sz, "out of memory");
            return NULL;
        }
        nc->registry_id = rid;
        for (int k = 0; k < K_COUNT; k++) {
            NSString *fn_name = [NSString stringWithUTF8String:k_econ_fn_names[k]];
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

        pthread_mutex_lock(&g_econ_cache_lock);
        for (econ_gpu_cache *c = g_econ_cache_head; c != NULL; c = c->next) {
            if (c->registry_id == rid) {
                pthread_mutex_unlock(&g_econ_cache_lock);
                for (int j = 0; j < K_COUNT; j++) nc->pso[j] = nil;
                free(nc);
                return c;
            }
        }
        nc->next = g_econ_cache_head;
        g_econ_cache_head = nc;
        pthread_mutex_unlock(&g_econ_cache_lock);
        return nc;
    }
}

static inline int pso_fits(const econ_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

static inline int pso_fits_sg32(const econ_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k].threadExecutionWidth == 32u &&
           c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

enum { SC_0 = 0, SC_DUMMY, SC_PRIV_N };
enum { SH_STAT = 0, SH_N };

@interface BmEconScratch : NSObject {
@public
    id<MTLBuffer> _priv[SC_PRIV_N];
    id<MTLBuffer> _sh[SH_N];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmEconScratch
@end

typedef struct econ_need {
    size_t priv[SC_PRIV_N];
    size_t sh[SH_N];
} econ_need;

static int sc_prepare(BmEconScratch *sc, id<MTLDevice> dev,
                      const econ_need *need)
{
    size_t tot = 0u;
    for (int i = 0; i < SC_PRIV_N; i++) {
        if (need->priv[i] > (size_t)UINT32_MAX) return 0;
        if (need->priv[i] > ECON_SCRATCH_MAX_TOTAL - tot) return 0;
        tot += need->priv[i];
    }
    for (int i = 0; i < SH_N; i++) {
        if (need->sh[i] > (size_t)UINT32_MAX) return 0;
        if (need->sh[i] > ECON_SCRATCH_MAX_TOTAL - tot) return 0;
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

@interface BmEconScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmEconScratch *> *_slots;
}
- (BmEconScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmEconScratch *)slot;
@end

@implementation BmEconScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [NSMutableArray arrayWithCapacity:ECON_POOL_KEEP];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmEconScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = 0u; i < _slots.count; i++) {
        BmEconScratch *s = _slots[i];
        if (s.doneEvent.signaledValue >= s.doneSig) {
            [_slots removeObjectAtIndex:i];
            pthread_mutex_unlock(&_lock);
            return s;
        }
    }
    pthread_mutex_unlock(&_lock);
    BmEconScratch *ns = [[BmEconScratch alloc] init];
    if (ns == nil) return nil;
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (ev == nil) return nil;
    ns.doneEvent = ev;
    ns.doneSig = 0ull;
    return ns;
}
- (void)recycle:(BmEconScratch *)slot
{
    if (slot == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < ECON_POOL_KEEP) {
        [_slots addObject:slot];
    } else {
        for (NSUInteger i = 0u; i < _slots.count; i++) {
            BmEconScratch *s = _slots[i];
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
    ECONOP_VFI = 0,
    ECONOP_EGM = 1,
    ECONOP_AIY = 2,
    ECONOP_DSGE = 3,
    ECONOP_MFG = 4,
    ECONOP_WAL = 5,
    ECONOP_COUNT = 6
};

#define ECON_HETERO_SLOTS 8u

typedef struct econ_hetero_track {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double frac;
} econ_hetero_track;

struct bm_gpu_econ {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    econ_gpu_cache *cache;
    BmEconScratchPool *pool;
    bm_econ_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    econ_hetero_track tracks[ECONOP_COUNT][ECON_HETERO_SLOTS];
    uint32_t next_evict[ECONOP_COUNT];
};

static pthread_mutex_t g_econ_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static econ_gpu_cache *lazy_cache_build(bm_gpu_econ *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    econ_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_econ_build_lock);
    if (c->cache == NULL) {
        econ_gpu_cache *built = get_econ_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    econ_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_econ_build_lock);
    return out;
}

static econ_gpu_cache *lazy_cache_get(const bm_gpu_econ *ctx_in)
{
    return lazy_cache_build((bm_gpu_econ *)ctx_in, NULL, 0u);
}

static inline uint64_t econ_shape_key(uint32_t op, uint64_t a, uint64_t b,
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

static econ_hetero_track *hetero_find_locked(bm_gpu_econ *ctx, uint32_t op,
                                             uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < ECON_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % ECON_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    econ_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

static double hetero_choose_frac(bm_gpu_econ *ctx, uint32_t op, uint64_t key,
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
    econ_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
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
        if (f <= 0.0) f = ECON_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = init_frac;
    } else if (tr->calls == ECON_HETERO_ALONE_TICK && f >= 0.50 && f < 1.0) {
        *is_probe_out = 2;
        f = 1.0;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_econ *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac,
                          int gpu_shadowed)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    econ_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    tr->calls++;
    tr->recal = ((tr->calls & (ECON_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;

    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            tr->gpu_rate = (tr->calls <= ECON_HETERO_CAL_CALLS ||
                            tr->gpu_rate <= 0.0)
                               ? r
                               : (1.0 - ECON_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     ECON_HETERO_RATE_ALPHA * r;
            if (tr->cpu_rate > 0.0 && tr->calls <= ECON_HETERO_CAL_CALLS) {
                double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
                if (nf < ECON_HETERO_MIN_FRAC) nf = 0.0;
                else if (nf > ECON_HETERO_MAX_FRAC) nf = 1.0;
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
            tr->cpu_rate = (tr->calls <= ECON_HETERO_CAL_CALLS ||
                            tr->cpu_rate <= 0.0)
                               ? r
                               : (1.0 - ECON_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     ECON_HETERO_RATE_ALPHA * r;
            if (tr->gpu_rate > 0.0 && tr->calls <= ECON_HETERO_CAL_CALLS) {
                double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
                if (nf < ECON_HETERO_MIN_FRAC) nf = 0.0;
                else if (nf > ECON_HETERO_MAX_FRAC) nf = 1.0;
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
            if (tr->gpu_rate <= 0.0 || tr->calls <= ECON_HETERO_CAL_CALLS ||
                gr > tr->gpu_rate * ECON_HETERO_SNAP_RATIO ||
                tr->gpu_rate > gr * ECON_HETERO_SNAP_RATIO) {
                tr->gpu_rate = gr;
            } else {
                tr->gpu_rate = (1.0 - ECON_HETERO_RATE_ALPHA) * tr->gpu_rate +
                               ECON_HETERO_RATE_ALPHA * gr;
            }
        }
        if (tr->cpu_rate <= 0.0 || tr->calls <= ECON_HETERO_CAL_CALLS ||
            cr > tr->cpu_rate * ECON_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * ECON_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - ECON_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           ECON_HETERO_RATE_ALPHA * cr;
        }
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (tr->gpu_alone_ns > 0.0 && wall_ns > tr->gpu_alone_ns * 1.03 &&
            tr->calls >= 3u) {
            nf = 1.0;
        } else if (tr->cpu_alone_ns > 0.0 &&
                   wall_ns > tr->cpu_alone_ns * 1.03 && tr->calls >= 3u) {
            nf = 0.0;
        } else {
            if (nf < ECON_HETERO_MIN_FRAC) nf = 0.0;
            else if (nf > ECON_HETERO_MAX_FRAC) nf = 1.0;
        }
        if (fabs(nf - tr->frac) >= ECON_HETERO_HYSTERESIS ||
            tr->calls <= ECON_HETERO_CAL_CALLS || nf == 0.0 || nf == 1.0) {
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

bm_status bm_gpu_econ_create(void *device, void *queue, bm_econ_mode mode,
                             bm_gpu_econ **out, char *message,
                             size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid econ create argument");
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
    BmEconScratchPool *pool = [[BmEconScratchPool alloc] init];
    if (pool == nil) {
        set_msg(message, message_size, "failed to allocate scratch pool");
        return BM_ERR_MEMORY;
    }
    bm_gpu_econ *ctx = (bm_gpu_econ *)calloc(1u, sizeof(bm_gpu_econ));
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
    if (mode != BM_ECON_CPU && mode != BM_ECON_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_econ_free(ctx);
        return BM_ERR_METAL;
    }
    *out = ctx;
    return BM_OK;
}

void bm_gpu_econ_free(bm_gpu_econ *ctx)
{
    if (ctx == NULL) return;
    pthread_mutex_destroy(&ctx->cal_lock);
    ctx->pool = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    free(ctx);
}

bm_status bm_gpu_econ_set_split(bm_gpu_econ *ctx, float gpu_frac)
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
// Pillar 1 Public GPU & HETERO API: vfi
// ---------------------------------------------------------------------------

static bm_status vfi_validate_bufs(
    id<MTLDevice> dev, bm_econ_buf k_grid_in, bm_econ_buf z_grid_in,
    bm_econ_buf pi_in, bm_econ_buf econ_params_in, bm_econ_buf v_init_in,
    bm_econ_buf v_out, bm_econ_buf policy_k_out, bm_econ_buf policy_idx_out,
    bm_econ_buf policy_c_out, bm_econ_buf resid_out, bm_econ_buf summary,
    const bm_econ_vfi_params *params, int *any_priv_out)
{
    uint32_t B = params->batch, nk = params->n_k, nz = params->n_z;
    int shared_mk = (params->flags & BM_ECON_VFI_FLAG_SHARED_MARKOV) != 0u;
    size_t bzk = (size_t)B * nz * nk;
    size_t z_len = shared_mk ? (size_t)nz : (size_t)B * nz;
    size_t pi_len = shared_mk ? (size_t)nz * nz : (size_t)B * nz * nz;

    id<MTLBuffer> b_k = (__bridge id<MTLBuffer>)k_grid_in.buf;
    id<MTLBuffer> b_z = (__bridge id<MTLBuffer>)z_grid_in.buf;
    id<MTLBuffer> b_pi = (__bridge id<MTLBuffer>)pi_in.buf;
    id<MTLBuffer> b_ep = (__bridge id<MTLBuffer>)econ_params_in.buf;
    id<MTLBuffer> b_vi = (__bridge id<MTLBuffer>)v_init_in.buf;
    id<MTLBuffer> b_vo = (__bridge id<MTLBuffer>)v_out.buf;
    id<MTLBuffer> b_pk = (__bridge id<MTLBuffer>)policy_k_out.buf;
    id<MTLBuffer> b_px = (__bridge id<MTLBuffer>)policy_idx_out.buf;
    id<MTLBuffer> b_pc = (__bridge id<MTLBuffer>)policy_c_out.buf;
    id<MTLBuffer> b_rs = (__bridge id<MTLBuffer>)resid_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_k, k_grid_in.off, (size_t)nk * 4u) ||
        !check_range(dev, b_z, z_grid_in.off, z_len * 4u) ||
        !check_range(dev, b_pi, pi_in.off, pi_len * 4u) ||
        !check_range(dev, b_ep, econ_params_in.off, (size_t)B * 16u) ||
        !check_range(dev, b_vo, v_out.off, bzk * 4u) ||
        !check_range(dev, b_pk, policy_k_out.off, bzk * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_vi != nil && !check_range(dev, b_vi, v_init_in.off, bzk * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_px != nil && !check_range(dev, b_px, policy_idx_out.off, bzk * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_pc != nil && !check_range(dev, b_pc, policy_c_out.off, bzk * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_rs != nil &&
        !check_range(dev, b_rs, resid_out.off, (size_t)B * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, ECON_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    const econ_mtl_range outs[] = {
        {b_vo, v_out.off, bzk * 4u},
        {b_pk, policy_k_out.off, bzk * 4u},
        {b_px, policy_idx_out.off, b_px != nil ? bzk * 4u : 0u},
        {b_pc, policy_c_out.off, b_pc != nil ? bzk * 4u : 0u},
        {b_rs, resid_out.off, b_rs != nil ? (size_t)B * 4u : 0u},
        {b_sm, summary.off, b_sm != nil ? ECON_SUM_BYTES : 0u},
    };
    const econ_mtl_range ins[] = {
        {b_k, k_grid_in.off, (size_t)nk * 4u},
        {b_z, z_grid_in.off, z_len * 4u},
        {b_pi, pi_in.off, pi_len * 4u},
        {b_ep, econ_params_in.off, (size_t)B * 16u},
        {b_vi, v_init_in.off, b_vi != nil ? bzk * 4u : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 5u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_k) || is_private_buf(b_z) ||
                        is_private_buf(b_pi) || is_private_buf(b_ep) ||
                        is_private_buf(b_vi) || is_private_buf(b_vo) ||
                        is_private_buf(b_pk) || is_private_buf(b_px) ||
                        is_private_buf(b_pc) || is_private_buf(b_rs) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status vfi_encode_range(
    bm_gpu_econ *ctx, id<MTLCommandBuffer> cb, BmEconScratch *sc,
    bm_econ_buf k_grid_in, bm_econ_buf z_grid_in, bm_econ_buf pi_in,
    bm_econ_buf econ_params_in, bm_econ_buf v_init_in, bm_econ_buf v_out,
    bm_econ_buf policy_k_out, bm_econ_buf policy_idx_out,
    bm_econ_buf policy_c_out, bm_econ_buf resid_out, bm_econ_buf summary,
    const bm_econ_vfi_params *params, uint32_t b0, uint32_t b1, int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0, nk = params->n_k, nz = params->n_z;
    size_t nzk = (size_t)nz * nk;
    int use_sram = (nk <= 512u && nz <= 8u);

    econ_need need;
    memset(&need, 0, sizeof need);
    if (!use_sram) {
        size_t econ_f = 4u * nzk + 2u * (size_t)nk;
        if (econ_f > (size_t)UINT32_MAX / 4u ||
            (size_t)span > ((size_t)UINT32_MAX / 4u) / econ_f) {
            return BM_ERR_MEMORY;
        }
        need.priv[SC_0] = (size_t)span * econ_f * 4u;
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(EconStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const econ_gpu_cache *c = lazy_cache_get(ctx);
    int k_solve = use_sram ? K_VFI_SRAM : K_VFI_GEN;
    uint32_t solve_tg = use_sram ? 256u : 128u;
    if (!pso_fits(c, K_VFI_VAL, 256u) || !pso_fits_sg32(c, k_solve, solve_tg) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(EconStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    EconVfiP vp;
    memset(&vp, 0, sizeof vp);
    vp.b_start = b0;
    vp.b_end = b1;
    vp.nk = nk;
    vp.nz = nz;
    vp.max_iters = params->max_iters;
    vp.howard_steps = params->howard_steps;
    vp.mask = ((params->flags & BM_ECON_VFI_FLAG_SHARED_MARKOV) != 0u ? 1u : 0u) |
              ((params->flags & BM_ECON_VFI_FLAG_FIXED_ITERS) != 0u ? 2u : 0u) |
              (v_init_in.buf != NULL ? 4u : 0u) |
              (policy_idx_out.buf != NULL ? 8u : 0u) |
              (policy_c_out.buf != NULL ? 16u : 0u) |
              (resid_out.buf != NULL ? 32u : 0u);
    vp.tol = params->tol == 0.0f ? 1e-6f : params->tol;

    uint32_t val_tgs = div_up(span * nz > nk ? span * nz : nk, 256u);
    if (val_tgs > 256u) val_tgs = 256u;
    [enc setComputePipelineState:c->pso[K_VFI_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)k_grid_in.buf offset:k_grid_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)z_grid_in.buf offset:z_grid_in.off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)pi_in.buf offset:pi_in.off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)econ_params_in.buf offset:econ_params_in.off atIndex:3];
    [enc setBuffer:(v_init_in.buf != NULL ? (__bridge id<MTLBuffer>)v_init_in.buf : dummy)
            offset:(v_init_in.buf != NULL ? v_init_in.off : 0u) atIndex:4];
    [enc setBuffer:stat_buf offset:0 atIndex:5];
    [enc setBytes:&vp length:sizeof vp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[k_solve]];
    [enc setBuffer:(__bridge id<MTLBuffer>)k_grid_in.buf offset:k_grid_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)z_grid_in.buf offset:z_grid_in.off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)pi_in.buf offset:pi_in.off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)econ_params_in.buf offset:econ_params_in.off atIndex:3];
    [enc setBuffer:(v_init_in.buf != NULL ? (__bridge id<MTLBuffer>)v_init_in.buf : dummy)
            offset:(v_init_in.buf != NULL ? v_init_in.off : 0u) atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)v_out.buf offset:v_out.off atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)policy_k_out.buf offset:policy_k_out.off atIndex:6];
    [enc setBuffer:(policy_idx_out.buf != NULL ? (__bridge id<MTLBuffer>)policy_idx_out.buf : dummy)
            offset:(policy_idx_out.buf != NULL ? policy_idx_out.off : 0u) atIndex:7];
    [enc setBuffer:(policy_c_out.buf != NULL ? (__bridge id<MTLBuffer>)policy_c_out.buf : dummy)
            offset:(policy_c_out.buf != NULL ? policy_c_out.off : 0u) atIndex:8];
    [enc setBuffer:(resid_out.buf != NULL ? (__bridge id<MTLBuffer>)resid_out.buf : dummy)
            offset:(resid_out.buf != NULL ? resid_out.off : 0u) atIndex:9];
    if (use_sram) {
        size_t tg_bytes = (((size_t)(nz + 3u) * (size_t)nk * 4u) + 15u) & ~15u;
        [enc setBuffer:stat_buf offset:0 atIndex:10];
        [enc setBytes:&vp length:sizeof vp atIndex:11];
        [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
    } else {
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:10];
        [enc setBuffer:stat_buf offset:0 atIndex:11];
        [enc setBytes:&vp length:sizeof vp atIndex:12];
    }
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(solve_tg, 1u, 1u)];

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)(span * nzk), 1u, span,
                           (summary.buf != NULL ? 7u : 6u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)v_out.buf
                offset:v_out.off + (size_t)b0 * nzk * 4u atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf != NULL ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf != NULL ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_econ_vfi_f32_encode(
    bm_gpu_econ *ctx, void *cb_ptr, bm_econ_buf k_grid_in,
    bm_econ_buf z_grid_in, bm_econ_buf pi_in, bm_econ_buf econ_params_in,
    bm_econ_buf v_init_in, bm_econ_buf v_out, bm_econ_buf policy_k_out,
    bm_econ_buf policy_idx_out, bm_econ_buf policy_c_out,
    bm_econ_buf resid_out, bm_econ_buf summary,
    const bm_econ_vfi_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_econ_vfi_params_check(params);
    if (st != BM_OK) return st;
    st = vfi_validate_bufs(ctx->dev, k_grid_in, z_grid_in, pi_in,
                           econ_params_in, v_init_in, v_out, policy_k_out,
                           policy_idx_out, policy_c_out, resid_out, summary,
                           params, NULL);
    if (st != BM_OK) return st;

    BmEconScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = vfi_encode_range(ctx, cb, sc, k_grid_in, z_grid_in, pi_in,
                          econ_params_in, v_init_in, v_out, policy_k_out,
                          policy_idx_out, policy_c_out, resid_out, summary,
                          params, 0u, params->batch, 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_econ_vfi_f32(
    bm_gpu_econ *ctx, bm_econ_buf k_grid_in, bm_econ_buf z_grid_in,
    bm_econ_buf pi_in, bm_econ_buf econ_params_in, bm_econ_buf v_init_in,
    bm_econ_buf v_out, bm_econ_buf policy_k_out, bm_econ_buf policy_idx_out,
    bm_econ_buf policy_c_out, bm_econ_buf resid_out,
    const bm_econ_vfi_params *params, bm_econ_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_econ_vfi_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_econ_buf null_b = {NULL, 0u};
    st = vfi_validate_bufs(ctx->dev, k_grid_in, z_grid_in, pi_in,
                           econ_params_in, v_init_in, v_out, policy_k_out,
                           policy_idx_out, policy_c_out, resid_out, null_b,
                           params, &any_priv);
    if (st != BM_OK) return st;

    bm_econ_mode eff = ctx->mode;
    if ((eff == BM_ECON_CPU || eff == BM_ECON_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, nk = params->n_k, nz = params->n_z;
    size_t nzk = (size_t)nz * nk;
    if (eff == BM_ECON_AUTO) {
        if (any_priv) eff = BM_ECON_GPU;
        else if (B >= 32u && nzk >= 1024u) eff = BM_ECON_HETERO;
        else if (B >= 16u && nzk >= 512u) eff = BM_ECON_GPU;
        else eff = BM_ECON_CPU;
    }

    const float *p_k = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)k_grid_in.buf).contents + k_grid_in.off);
    const float *p_z = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)z_grid_in.buf).contents + z_grid_in.off);
    const float *p_pi = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)pi_in.buf).contents + pi_in.off);
    const float *p_ep = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)econ_params_in.buf).contents + econ_params_in.off);
    const float *p_vi = (!any_priv && v_init_in.buf != NULL) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)v_init_in.buf).contents + v_init_in.off) : NULL;
    float *p_vo = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)v_out.buf).contents + v_out.off);
    float *p_pk = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)policy_k_out.buf).contents + policy_k_out.off);
    uint32_t *p_px = (!any_priv && policy_idx_out.buf != NULL) ? (uint32_t *)((uint8_t *)((__bridge id<MTLBuffer>)policy_idx_out.buf).contents + policy_idx_out.off) : NULL;
    float *p_pc = (!any_priv && policy_c_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)policy_c_out.buf).contents + policy_c_out.off) : NULL;
    float *p_rs = (!any_priv && resid_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)resid_out.buf).contents + resid_out.off) : NULL;

    if (eff == BM_ECON_CPU) {
        return bm_cpu_econ_vfi_f32(p_k, p_z, p_pi, p_ep, p_vi, p_vo, p_pk,
                                   p_px, p_pc, p_rs, params, info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.72;
    if (eff == BM_ECON_HETERO) {
        uint64_t step = cacheline_step_u64((uint64_t)nzk * 4ull);
        if (resid_out.buf != NULL) step = lcm_u64(step, cacheline_step_u64(4ull));
        key = econ_shape_key(ECONOP_VFI, B, nk, nz,
                             (uint64_t)params->howard_steps |
                                 ((uint64_t)(resid_out.buf != NULL) << 16));
        double frac = hetero_choose_frac(ctx, ECONOP_VFI, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(B, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_econ_vfi_f32(p_k, p_z, p_pi, p_ep, p_vi, p_vo, p_pk,
                                     p_px, p_pc, p_rs, params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, ECONOP_VFI, key, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmEconScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    st = vfi_encode_range(ctx, cb, sc, k_grid_in, z_grid_in, pi_in,
                          econ_params_in, v_init_in, v_out, policy_k_out,
                          policy_idx_out, policy_c_out, resid_out, null_b,
                          params, 0u, g_cnt, (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    uint32_t c_it = 0u;
    double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    double cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_econ_cpu_vfi_range(
            p_k, p_z, p_pi, p_ep, p_vi, p_vo, p_pk, p_px, p_pc, p_rs, params,
            g_cnt, B, info != NULL ? &c_it : NULL, info != NULL ? &c_tot : NULL,
            info != NULL ? &c_aux : NULL, info != NULL ? &c_sc : NULL,
            info != NULL ? &c_ss : NULL, info != NULL ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > ECON_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL || (eff == BM_ECON_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9
                                       : (double)(wall1 - wall0);
    }
    EconStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_ECON_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, ECONOP_VFI, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && gpu_ns <= 0.0);
    }
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        float g_aux_f = 0.0f;
        memcpy(&g_aux_f, &st_out.aux_bits, sizeof g_aux_f);
        double g_aux = (double)g_aux_f;
        if (any_priv) {
            g_tot = (double)st_out.total_val;
            g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss;
            g_pk = (double)st_out.peak_val;
        } else {
            host_rms_peak_f32(p_vo, (size_t)g_cnt * nzk, &g_tot, &g_sc, &g_ss,
                              &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt;
        info->cpu_items = c_cnt;
        info->iters_used =
            st_out.max_iters > c_it ? st_out.max_iters : c_it;
        info->total_value = g_tot + c_tot;
        info->aux_value = g_aux > c_aux ? g_aux : c_aux;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * (double)nzk));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2 Public GPU & HETERO API: egm
// ---------------------------------------------------------------------------

static bm_status egm_validate_bufs(
    id<MTLDevice> dev, bm_econ_buf a_grid_in, bm_econ_buf z_grid_in,
    bm_econ_buf pi_in, bm_econ_buf econ_params_in, bm_econ_buf c_init_in,
    bm_econ_buf c_out, bm_econ_buf a_prime_out, bm_econ_buf euler_err_out,
    bm_econ_buf summary, const bm_econ_egm_params *params, int *any_priv_out)
{
    uint32_t B = params->batch, na = params->n_a, nz = params->n_z;
    int shared_mk = (params->flags & BM_ECON_EGM_FLAG_SHARED_MARKOV) != 0u;
    size_t bza = (size_t)B * nz * na;
    size_t z_len = shared_mk ? (size_t)nz : (size_t)B * nz;
    size_t pi_len = shared_mk ? (size_t)nz * nz : (size_t)B * nz * nz;

    id<MTLBuffer> b_a = (__bridge id<MTLBuffer>)a_grid_in.buf;
    id<MTLBuffer> b_z = (__bridge id<MTLBuffer>)z_grid_in.buf;
    id<MTLBuffer> b_pi = (__bridge id<MTLBuffer>)pi_in.buf;
    id<MTLBuffer> b_ep = (__bridge id<MTLBuffer>)econ_params_in.buf;
    id<MTLBuffer> b_ci = (__bridge id<MTLBuffer>)c_init_in.buf;
    id<MTLBuffer> b_co = (__bridge id<MTLBuffer>)c_out.buf;
    id<MTLBuffer> b_ap = (__bridge id<MTLBuffer>)a_prime_out.buf;
    id<MTLBuffer> b_eu = (__bridge id<MTLBuffer>)euler_err_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_a, a_grid_in.off, (size_t)na * 4u) ||
        !check_range(dev, b_z, z_grid_in.off, z_len * 4u) ||
        !check_range(dev, b_pi, pi_in.off, pi_len * 4u) ||
        !check_range(dev, b_ep, econ_params_in.off, (size_t)B * 16u) ||
        !check_range(dev, b_co, c_out.off, bza * 4u) ||
        !check_range(dev, b_ap, a_prime_out.off, bza * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_ci != nil && !check_range(dev, b_ci, c_init_in.off, bza * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_eu != nil &&
        !check_range(dev, b_eu, euler_err_out.off, (size_t)B * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, ECON_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    const econ_mtl_range outs[] = {
        {b_co, c_out.off, bza * 4u},
        {b_ap, a_prime_out.off, bza * 4u},
        {b_eu, euler_err_out.off, b_eu != nil ? (size_t)B * 4u : 0u},
        {b_sm, summary.off, b_sm != nil ? ECON_SUM_BYTES : 0u},
    };
    const econ_mtl_range ins[] = {
        {b_a, a_grid_in.off, (size_t)na * 4u},
        {b_z, z_grid_in.off, z_len * 4u},
        {b_pi, pi_in.off, pi_len * 4u},
        {b_ep, econ_params_in.off, (size_t)B * 16u},
        {b_ci, c_init_in.off, b_ci != nil ? bza * 4u : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 5u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_a) || is_private_buf(b_z) ||
                        is_private_buf(b_pi) || is_private_buf(b_ep) ||
                        is_private_buf(b_ci) || is_private_buf(b_co) ||
                        is_private_buf(b_ap) || is_private_buf(b_eu) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status egm_encode_range(
    bm_gpu_econ *ctx, id<MTLCommandBuffer> cb, BmEconScratch *sc,
    bm_econ_buf a_grid_in, bm_econ_buf z_grid_in, bm_econ_buf pi_in,
    bm_econ_buf econ_params_in, bm_econ_buf c_init_in, bm_econ_buf c_out,
    bm_econ_buf a_prime_out, bm_econ_buf euler_err_out, bm_econ_buf summary,
    const bm_econ_egm_params *params, uint32_t b0, uint32_t b1, int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0, na = params->n_a, nz = params->n_z;
    size_t nza = (size_t)nz * na;
    int use_sram = (na <= 512u && nz <= 8u);

    econ_need need;
    memset(&need, 0, sizeof need);
    if (!use_sram) {
        size_t econ_f = 3u * nza + 2u * (size_t)na;
        if (econ_f > (size_t)UINT32_MAX / 4u ||
            (size_t)span > ((size_t)UINT32_MAX / 4u) / econ_f) {
            return BM_ERR_MEMORY;
        }
        need.priv[SC_0] = (size_t)span * econ_f * 4u;
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(EconStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const econ_gpu_cache *c = lazy_cache_get(ctx);
    int k_solve = use_sram ? K_EGM_SRAM : K_EGM_GEN;
    uint32_t solve_tg = use_sram ? 256u : 128u;
    if (!pso_fits(c, K_EGM_VAL, 256u) || !pso_fits_sg32(c, k_solve, solve_tg) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(EconStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    EconEgmP ep_s;
    memset(&ep_s, 0, sizeof ep_s);
    ep_s.b_start = b0;
    ep_s.b_end = b1;
    ep_s.na = na;
    ep_s.nz = nz;
    ep_s.max_iters = params->max_iters;
    ep_s.mask = ((params->flags & BM_ECON_EGM_FLAG_SHARED_MARKOV) != 0u ? 1u : 0u) |
                ((params->flags & BM_ECON_EGM_FLAG_FIXED_ITERS) != 0u ? 2u : 0u) |
                (c_init_in.buf != NULL ? 4u : 0u) |
                (euler_err_out.buf != NULL ? 8u : 0u) |
                (((want_diag & 2) != 0 || summary.buf != NULL) ? 16u : 0u);
    ep_s.tol = params->tol == 0.0f ? 1e-6f : params->tol;

    uint32_t val_tgs = div_up(span * nz > na ? span * nz : na, 256u);
    if (val_tgs > 256u) val_tgs = 256u;
    [enc setComputePipelineState:c->pso[K_EGM_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)a_grid_in.buf offset:a_grid_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)z_grid_in.buf offset:z_grid_in.off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)pi_in.buf offset:pi_in.off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)econ_params_in.buf offset:econ_params_in.off atIndex:3];
    [enc setBuffer:(c_init_in.buf != NULL ? (__bridge id<MTLBuffer>)c_init_in.buf : dummy)
            offset:(c_init_in.buf != NULL ? c_init_in.off : 0u) atIndex:4];
    [enc setBuffer:stat_buf offset:0 atIndex:5];
    [enc setBytes:&ep_s length:sizeof ep_s atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[k_solve]];
    [enc setBuffer:(__bridge id<MTLBuffer>)a_grid_in.buf offset:a_grid_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)z_grid_in.buf offset:z_grid_in.off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)pi_in.buf offset:pi_in.off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)econ_params_in.buf offset:econ_params_in.off atIndex:3];
    [enc setBuffer:(c_init_in.buf != NULL ? (__bridge id<MTLBuffer>)c_init_in.buf : dummy)
            offset:(c_init_in.buf != NULL ? c_init_in.off : 0u) atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)c_out.buf offset:c_out.off atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)a_prime_out.buf offset:a_prime_out.off atIndex:6];
    [enc setBuffer:(euler_err_out.buf != NULL ? (__bridge id<MTLBuffer>)euler_err_out.buf : dummy)
            offset:(euler_err_out.buf != NULL ? euler_err_out.off : 0u) atIndex:7];
    if (use_sram) {
        size_t tg_bytes = (((size_t)(nz + 3u) * (size_t)na * 4u) + 15u) & ~15u;
        [enc setBuffer:stat_buf offset:0 atIndex:8];
        [enc setBytes:&ep_s length:sizeof ep_s atIndex:9];
        [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
    } else {
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:8];
        [enc setBuffer:stat_buf offset:0 atIndex:9];
        [enc setBytes:&ep_s length:sizeof ep_s atIndex:10];
    }
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(solve_tg, 1u, 1u)];

    if (summary.buf != NULL || (want_diag & 1) != 0) {
        uint32_t cfg[4] = {(uint32_t)(span * nza), 1u, span,
                           (summary.buf != NULL ? 7u : 6u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)c_out.buf
                offset:c_out.off + (size_t)b0 * nza * 4u atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf != NULL ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf != NULL ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_econ_egm_f32_encode(
    bm_gpu_econ *ctx, void *cb_ptr, bm_econ_buf a_grid_in,
    bm_econ_buf z_grid_in, bm_econ_buf pi_in, bm_econ_buf econ_params_in,
    bm_econ_buf c_init_in, bm_econ_buf c_out, bm_econ_buf a_prime_out,
    bm_econ_buf euler_err_out, bm_econ_buf summary,
    const bm_econ_egm_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_econ_egm_params_check(params);
    if (st != BM_OK) return st;
    st = egm_validate_bufs(ctx->dev, a_grid_in, z_grid_in, pi_in,
                           econ_params_in, c_init_in, c_out, a_prime_out,
                           euler_err_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmEconScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = egm_encode_range(ctx, cb, sc, a_grid_in, z_grid_in, pi_in,
                          econ_params_in, c_init_in, c_out, a_prime_out,
                          euler_err_out, summary, params, 0u, params->batch, 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_econ_egm_f32(
    bm_gpu_econ *ctx, bm_econ_buf a_grid_in, bm_econ_buf z_grid_in,
    bm_econ_buf pi_in, bm_econ_buf econ_params_in, bm_econ_buf c_init_in,
    bm_econ_buf c_out, bm_econ_buf a_prime_out, bm_econ_buf euler_err_out,
    const bm_econ_egm_params *params, bm_econ_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_econ_egm_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_econ_buf null_b = {NULL, 0u};
    st = egm_validate_bufs(ctx->dev, a_grid_in, z_grid_in, pi_in,
                           econ_params_in, c_init_in, c_out, a_prime_out,
                           euler_err_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_econ_mode eff = ctx->mode;
    if ((eff == BM_ECON_CPU || eff == BM_ECON_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, na = params->n_a, nz = params->n_z;
    size_t nza = (size_t)nz * na;
    if (eff == BM_ECON_AUTO) {
        if (any_priv) eff = BM_ECON_GPU;
        else if (B >= 128u && nza >= 512u) eff = BM_ECON_HETERO;
        else if (B >= 32u && nza >= 256u) eff = BM_ECON_GPU;
        else eff = BM_ECON_CPU;
    }

    const float *p_a = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)a_grid_in.buf).contents + a_grid_in.off);
    const float *p_z = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)z_grid_in.buf).contents + z_grid_in.off);
    const float *p_pi = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)pi_in.buf).contents + pi_in.off);
    const float *p_ep = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)econ_params_in.buf).contents + econ_params_in.off);
    const float *p_ci = (!any_priv && c_init_in.buf != NULL) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)c_init_in.buf).contents + c_init_in.off) : NULL;
    float *p_co = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)c_out.buf).contents + c_out.off);
    float *p_ap = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)a_prime_out.buf).contents + a_prime_out.off);
    float *p_eu = (!any_priv && euler_err_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)euler_err_out.buf).contents + euler_err_out.off) : NULL;

    if (eff == BM_ECON_CPU) {
        return bm_cpu_econ_egm_f32(p_a, p_z, p_pi, p_ep, p_ci, p_co, p_ap,
                                   p_eu, params, info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.72;
    if (eff == BM_ECON_HETERO) {
        uint64_t step = cacheline_step_u64((uint64_t)nza * 4ull);
        if (euler_err_out.buf != NULL) step = lcm_u64(step, cacheline_step_u64(4ull));
        key = econ_shape_key(ECONOP_EGM, B, na, nz,
                             euler_err_out.buf != NULL ? 1ull : 0ull);
        double frac = hetero_choose_frac(ctx, ECONOP_EGM, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(B, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_econ_egm_f32(p_a, p_z, p_pi, p_ep, p_ci, p_co, p_ap,
                                     p_eu, params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, ECONOP_EGM, key, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmEconScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    st = egm_encode_range(ctx, cb, sc, a_grid_in, z_grid_in, pi_in,
                          econ_params_in, c_init_in, c_out, a_prime_out,
                          euler_err_out, null_b, params, 0u, g_cnt,
                          ((info != NULL && any_priv) ? 1 : 0) |
                              (info != NULL ? 2 : 0));
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    uint32_t c_it = 0u;
    double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    double cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_econ_cpu_egm_range(
            p_a, p_z, p_pi, p_ep, p_ci, p_co, p_ap, p_eu, params, g_cnt, B,
            info != NULL ? &c_it : NULL, info != NULL ? &c_tot : NULL,
            info != NULL ? &c_aux : NULL, info != NULL ? &c_sc : NULL,
            info != NULL ? &c_ss : NULL, info != NULL ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > ECON_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL || (eff == BM_ECON_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9
                                       : (double)(wall1 - wall0);
    }
    EconStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_ECON_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, ECONOP_EGM, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && gpu_ns <= 0.0);
    }
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        float g_aux_f = 0.0f;
        memcpy(&g_aux_f, &st_out.aux_bits, sizeof g_aux_f);
        double g_aux = (double)g_aux_f;
        if (any_priv) {
            g_tot = (double)st_out.total_val;
            g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss;
            g_pk = (double)st_out.peak_val;
        } else {
            host_rms_peak_f32(p_co, (size_t)g_cnt * nza, &g_tot, &g_sc, &g_ss,
                              &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt;
        info->cpu_items = c_cnt;
        info->iters_used =
            st_out.max_iters > c_it ? st_out.max_iters : c_it;
        info->total_value = g_tot + c_tot;
        info->aux_value = g_aux > c_aux ? g_aux : c_aux;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * (double)nza));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3 Public GPU & HETERO API: aiyagari
// ---------------------------------------------------------------------------

static bm_status aiyagari_validate_bufs(
    id<MTLDevice> dev, bm_econ_buf a_grid_in, bm_econ_buf z_grid_in,
    bm_econ_buf pi_in, bm_econ_buf econ_params_in, bm_econ_buf a_prime_in,
    bm_econ_buf g_out, bm_econ_buf c_out, bm_econ_buf a_prime_out,
    bm_econ_buf eq_out, bm_econ_buf resid_out, bm_econ_buf summary,
    const bm_econ_aiyagari_params *params, int *any_priv_out)
{
    uint32_t B = params->batch, na = params->n_a, nz = params->n_z;
    int eq_mode = (params->mode == BM_ECON_AIYAGARI_EQUILIBRIUM);
    int shared_mk = (params->flags & BM_ECON_AIYAGARI_FLAG_SHARED_MARKOV) != 0u;
    size_t bza = (size_t)B * nz * na;
    size_t z_len = shared_mk ? (size_t)nz : (size_t)B * nz;
    size_t pi_len = shared_mk ? (size_t)nz * nz : (size_t)B * nz * nz;

    id<MTLBuffer> b_a = (__bridge id<MTLBuffer>)a_grid_in.buf;
    id<MTLBuffer> b_z = (__bridge id<MTLBuffer>)z_grid_in.buf;
    id<MTLBuffer> b_pi = (__bridge id<MTLBuffer>)pi_in.buf;
    id<MTLBuffer> b_ep = (__bridge id<MTLBuffer>)econ_params_in.buf;
    id<MTLBuffer> b_api = (__bridge id<MTLBuffer>)a_prime_in.buf;
    id<MTLBuffer> b_g = (__bridge id<MTLBuffer>)g_out.buf;
    id<MTLBuffer> b_c = (__bridge id<MTLBuffer>)c_out.buf;
    id<MTLBuffer> b_apo = (__bridge id<MTLBuffer>)a_prime_out.buf;
    id<MTLBuffer> b_eq = (__bridge id<MTLBuffer>)eq_out.buf;
    id<MTLBuffer> b_rs = (__bridge id<MTLBuffer>)resid_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_a, a_grid_in.off, (size_t)na * 4u) ||
        !check_range(dev, b_pi, pi_in.off, pi_len * 4u) ||
        !check_range(dev, b_g, g_out.off, bza * 4u) ||
        !check_range(dev, b_eq, eq_out.off, (size_t)B * 16u)) {
        return BM_ERR_ARG;
    }
    if (eq_mode) {
        if (!check_range(dev, b_z, z_grid_in.off, z_len * 4u) ||
            !check_range(dev, b_ep, econ_params_in.off, (size_t)B * 20u)) {
            return BM_ERR_ARG;
        }
        if (b_c != nil && !check_range(dev, b_c, c_out.off, bza * 4u)) {
            return BM_ERR_ARG;
        }
        if (b_apo != nil &&
            !check_range(dev, b_apo, a_prime_out.off, bza * 4u)) {
            return BM_ERR_ARG;
        }
    } else {
        if (!check_range(dev, b_api, a_prime_in.off, bza * 4u)) {
            return BM_ERR_ARG;
        }
    }
    if (b_rs != nil &&
        !check_range(dev, b_rs, resid_out.off, (size_t)B * 8u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, ECON_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    const econ_mtl_range outs[] = {
        {b_g, g_out.off, bza * 4u},
        {b_c, c_out.off, (eq_mode && b_c != nil) ? bza * 4u : 0u},
        {b_apo, a_prime_out.off, (eq_mode && b_apo != nil) ? bza * 4u : 0u},
        {b_eq, eq_out.off, (size_t)B * 16u},
        {b_rs, resid_out.off, b_rs != nil ? (size_t)B * 8u : 0u},
        {b_sm, summary.off, b_sm != nil ? ECON_SUM_BYTES : 0u},
    };
    const econ_mtl_range ins[] = {
        {b_a, a_grid_in.off, (size_t)na * 4u},
        {b_z, z_grid_in.off, eq_mode ? z_len * 4u : 0u},
        {b_pi, pi_in.off, pi_len * 4u},
        {b_ep, econ_params_in.off, eq_mode ? (size_t)B * 20u : 0u},
        {b_api, a_prime_in.off, !eq_mode ? bza * 4u : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 5u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_a) || is_private_buf(b_pi) ||
                        (eq_mode && (is_private_buf(b_z) ||
                                     is_private_buf(b_ep) ||
                                     is_private_buf(b_c) ||
                                     is_private_buf(b_apo))) ||
                        (!eq_mode && is_private_buf(b_api)) ||
                        is_private_buf(b_g) || is_private_buf(b_eq) ||
                        is_private_buf(b_rs) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status aiyagari_encode_range(
    bm_gpu_econ *ctx, id<MTLCommandBuffer> cb, BmEconScratch *sc,
    bm_econ_buf a_grid_in, bm_econ_buf z_grid_in, bm_econ_buf pi_in,
    bm_econ_buf econ_params_in, bm_econ_buf a_prime_in, bm_econ_buf g_out,
    bm_econ_buf c_out, bm_econ_buf a_prime_out, bm_econ_buf eq_out,
    bm_econ_buf resid_out, bm_econ_buf summary,
    const bm_econ_aiyagari_params *params, uint32_t b0, uint32_t b1,
    int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0, na = params->n_a, nz = params->n_z;
    size_t nza = (size_t)nz * na;
    int eq_mode = (params->mode == BM_ECON_AIYAGARI_EQUILIBRIUM);
    int use_sram = (na <= 512u && nz <= 8u);

    econ_need need;
    memset(&need, 0, sizeof need);
    size_t econ_f = use_sram ? (4u * nza) : (8u * nza + 2u * (size_t)na);
    if (econ_f > (size_t)UINT32_MAX / 4u ||
        (size_t)span > ((size_t)UINT32_MAX / 4u) / econ_f) {
        return BM_ERR_MEMORY;
    }
    need.priv[SC_0] = (size_t)span * econ_f * 4u;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(EconStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const econ_gpu_cache *c = lazy_cache_get(ctx);
    int k_solve = use_sram ? K_AIY_SRAM : K_AIY_GEN;
    uint32_t solve_tg = use_sram ? 256u : 128u;
    if (!pso_fits(c, K_AIY_VAL, 256u) || !pso_fits_sg32(c, k_solve, solve_tg) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(EconStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    EconAiyP ap_s;
    memset(&ap_s, 0, sizeof ap_s);
    ap_s.b_start = b0;
    ap_s.b_end = b1;
    ap_s.na = na;
    ap_s.nz = nz;
    ap_s.mode = (uint32_t)params->mode;
    ap_s.max_ge = params->max_ge_iters == 0u ? 32u : params->max_ge_iters;
    ap_s.max_egm = params->max_egm_iters == 0u ? 400u : params->max_egm_iters;
    ap_s.max_dist = params->max_dist_iters == 0u ? 2000u : params->max_dist_iters;
    ap_s.mask =
        ((params->flags & BM_ECON_AIYAGARI_FLAG_SHARED_MARKOV) != 0u ? 1u : 0u) |
        ((params->flags & BM_ECON_AIYAGARI_FLAG_FIXED_ITERS) != 0u ? 2u : 0u) |
        ((eq_mode && c_out.buf != NULL) ? 4u : 0u) |
        ((eq_mode && a_prime_out.buf != NULL) ? 8u : 0u) |
        (resid_out.buf != NULL ? 16u : 0u);
    ap_s.r_lo = params->r_lo;
    ap_s.r_hi = params->r_hi;
    ap_s.tol_ge = params->tol_ge == 0.0f ? 1e-5f : params->tol_ge;
    ap_s.tol_egm = params->tol_egm == 0.0f ? 1e-6f : params->tol_egm;
    ap_s.tol_dist = params->tol_dist == 0.0f ? 1e-6f : params->tol_dist;

    uint32_t val_tgs = div_up(span * nz > na ? span * nz : na, 256u);
    if (val_tgs > 256u) val_tgs = 256u;
    [enc setComputePipelineState:c->pso[K_AIY_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)a_grid_in.buf offset:a_grid_in.off atIndex:0];
    [enc setBuffer:(eq_mode ? (__bridge id<MTLBuffer>)z_grid_in.buf : dummy)
            offset:(eq_mode ? z_grid_in.off : 0u) atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)pi_in.buf offset:pi_in.off atIndex:2];
    [enc setBuffer:(eq_mode ? (__bridge id<MTLBuffer>)econ_params_in.buf : dummy)
            offset:(eq_mode ? econ_params_in.off : 0u) atIndex:3];
    [enc setBuffer:(!eq_mode ? (__bridge id<MTLBuffer>)a_prime_in.buf : dummy)
            offset:(!eq_mode ? a_prime_in.off : 0u) atIndex:4];
    [enc setBuffer:stat_buf offset:0 atIndex:5];
    [enc setBytes:&ap_s length:sizeof ap_s atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[k_solve]];
    [enc setBuffer:(__bridge id<MTLBuffer>)a_grid_in.buf offset:a_grid_in.off atIndex:0];
    [enc setBuffer:(eq_mode ? (__bridge id<MTLBuffer>)z_grid_in.buf : dummy)
            offset:(eq_mode ? z_grid_in.off : 0u) atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)pi_in.buf offset:pi_in.off atIndex:2];
    [enc setBuffer:(eq_mode ? (__bridge id<MTLBuffer>)econ_params_in.buf : dummy)
            offset:(eq_mode ? econ_params_in.off : 0u) atIndex:3];
    [enc setBuffer:(!eq_mode ? (__bridge id<MTLBuffer>)a_prime_in.buf : dummy)
            offset:(!eq_mode ? a_prime_in.off : 0u) atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)g_out.buf offset:g_out.off atIndex:5];
    [enc setBuffer:((eq_mode && c_out.buf != NULL) ? (__bridge id<MTLBuffer>)c_out.buf : dummy)
            offset:((eq_mode && c_out.buf != NULL) ? c_out.off : 0u) atIndex:6];
    [enc setBuffer:((eq_mode && a_prime_out.buf != NULL) ? (__bridge id<MTLBuffer>)a_prime_out.buf : dummy)
            offset:((eq_mode && a_prime_out.buf != NULL) ? a_prime_out.off : 0u) atIndex:7];
    [enc setBuffer:(__bridge id<MTLBuffer>)eq_out.buf offset:eq_out.off atIndex:8];
    [enc setBuffer:(resid_out.buf != NULL ? (__bridge id<MTLBuffer>)resid_out.buf : dummy)
            offset:(resid_out.buf != NULL ? resid_out.off : 0u) atIndex:9];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:10];
    [enc setBuffer:stat_buf offset:0 atIndex:11];
    [enc setBytes:&ap_s length:sizeof ap_s atIndex:12];
    if (use_sram) {
        size_t fl_egm = 3u * (size_t)na + nza;
        size_t fl_sjw = (na + 2u * nza <= 7800u) ? ((size_t)na + 2u * nza) : fl_egm;
        size_t fl_max = fl_sjw > fl_egm ? fl_sjw : fl_egm;
        size_t tg_bytes = ((fl_max * 4u) + 15u) & ~15u;
        [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(solve_tg, 1u, 1u)];

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)(span * nza), 1u, span,
                           (summary.buf != NULL ? 5u : 4u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)g_out.buf
                offset:g_out.off + (size_t)b0 * nza * 4u atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf != NULL ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf != NULL ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_econ_aiyagari_f32_encode(
    bm_gpu_econ *ctx, void *cb_ptr, bm_econ_buf a_grid_in,
    bm_econ_buf z_grid_in, bm_econ_buf pi_in, bm_econ_buf econ_params_in,
    bm_econ_buf a_prime_in, bm_econ_buf g_out, bm_econ_buf c_out,
    bm_econ_buf a_prime_out, bm_econ_buf eq_out, bm_econ_buf resid_out,
    bm_econ_buf summary, const bm_econ_aiyagari_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_econ_aiyagari_params_check(params);
    if (st != BM_OK) return st;
    st = aiyagari_validate_bufs(ctx->dev, a_grid_in, z_grid_in, pi_in,
                                econ_params_in, a_prime_in, g_out, c_out,
                                a_prime_out, eq_out, resid_out, summary, params,
                                NULL);
    if (st != BM_OK) return st;

    BmEconScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = aiyagari_encode_range(ctx, cb, sc, a_grid_in, z_grid_in, pi_in,
                               econ_params_in, a_prime_in, g_out, c_out,
                               a_prime_out, eq_out, resid_out, summary, params,
                               0u, params->batch, 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_econ_aiyagari_f32(
    bm_gpu_econ *ctx, bm_econ_buf a_grid_in, bm_econ_buf z_grid_in,
    bm_econ_buf pi_in, bm_econ_buf econ_params_in, bm_econ_buf a_prime_in,
    bm_econ_buf g_out, bm_econ_buf c_out, bm_econ_buf a_prime_out,
    bm_econ_buf eq_out, bm_econ_buf resid_out,
    const bm_econ_aiyagari_params *params, bm_econ_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_econ_aiyagari_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_econ_buf null_b = {NULL, 0u};
    st = aiyagari_validate_bufs(ctx->dev, a_grid_in, z_grid_in, pi_in,
                                econ_params_in, a_prime_in, g_out, c_out,
                                a_prime_out, eq_out, resid_out, null_b, params,
                                &any_priv);
    if (st != BM_OK) return st;

    bm_econ_mode eff = ctx->mode;
    if ((eff == BM_ECON_CPU || eff == BM_ECON_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, na = params->n_a, nz = params->n_z;
    size_t nza = (size_t)nz * na;
    int eq_mode = (params->mode == BM_ECON_AIYAGARI_EQUILIBRIUM);
    if (eff == BM_ECON_AUTO) {
        if (any_priv) eff = BM_ECON_GPU;
        else if (B >= 32u && nza >= 512u) eff = BM_ECON_HETERO;
        else if (B >= 16u && nza >= 256u) eff = BM_ECON_GPU;
        else eff = BM_ECON_CPU;
    }

    const float *p_a = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)a_grid_in.buf).contents + a_grid_in.off);
    const float *p_z = (!any_priv && eq_mode) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)z_grid_in.buf).contents + z_grid_in.off) : NULL;
    const float *p_pi = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)pi_in.buf).contents + pi_in.off);
    const float *p_ep = (!any_priv && eq_mode) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)econ_params_in.buf).contents + econ_params_in.off) : NULL;
    const float *p_api = (!any_priv && !eq_mode) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)a_prime_in.buf).contents + a_prime_in.off) : NULL;
    float *p_g = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)g_out.buf).contents + g_out.off);
    float *p_c = (!any_priv && eq_mode && c_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)c_out.buf).contents + c_out.off) : NULL;
    float *p_apo = (!any_priv && eq_mode && a_prime_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)a_prime_out.buf).contents + a_prime_out.off) : NULL;
    float *p_eq = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)eq_out.buf).contents + eq_out.off);
    float *p_rs = (!any_priv && resid_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)resid_out.buf).contents + resid_out.off) : NULL;

    if (eff == BM_ECON_CPU) {
        return bm_cpu_econ_aiyagari_f32(p_a, p_z, p_pi, p_ep, p_api, p_g, p_c,
                                        p_apo, p_eq, p_rs, params, info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.72;
    if (eff == BM_ECON_HETERO) {
        uint64_t step = lcm_u64(cacheline_step_u64((uint64_t)nza * 4ull),
                                cacheline_step_u64(16ull));
        if (resid_out.buf != NULL) step = lcm_u64(step, cacheline_step_u64(8ull));
        key = econ_shape_key(ECONOP_AIY, B, na, nz,
                             (uint64_t)params->mode |
                                 ((uint64_t)(resid_out.buf != NULL) << 8));
        double frac = hetero_choose_frac(ctx, ECONOP_AIY, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(B, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_econ_aiyagari_f32(p_a, p_z, p_pi, p_ep, p_api, p_g, p_c,
                                          p_apo, p_eq, p_rs, params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, ECONOP_AIY, key, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmEconScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    st = aiyagari_encode_range(ctx, cb, sc, a_grid_in, z_grid_in, pi_in,
                               econ_params_in, a_prime_in, g_out, c_out,
                               a_prime_out, eq_out, resid_out, null_b, params,
                               0u, g_cnt, (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    uint32_t c_it = 0u;
    double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    double cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_econ_cpu_aiyagari_range(
            p_a, p_z, p_pi, p_ep, p_api, p_g, p_c, p_apo, p_eq, p_rs, params,
            g_cnt, B, info != NULL ? &c_it : NULL, info != NULL ? &c_tot : NULL,
            info != NULL ? &c_aux : NULL, info != NULL ? &c_sc : NULL,
            info != NULL ? &c_ss : NULL, info != NULL ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > ECON_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL || (eff == BM_ECON_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9
                                       : (double)(wall1 - wall0);
    }
    EconStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_ECON_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, ECONOP_AIY, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && gpu_ns <= 0.0);
    }
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        float g_aux_f = 0.0f;
        memcpy(&g_aux_f, &st_out.aux_bits, sizeof g_aux_f);
        double g_aux = (double)g_aux_f;
        if (any_priv) {
            g_tot = (double)st_out.total_val;
            g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss;
            g_pk = (double)st_out.peak_val;
        } else {
            for (uint32_t b = 0u; b < g_cnt; b++) g_tot += (double)p_eq[b * 4u + 2u];
            host_rms_peak_f32(p_g, (size_t)g_cnt * nza, NULL, &g_sc, &g_ss,
                              &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt;
        info->cpu_items = c_cnt;
        info->iters_used =
            st_out.max_iters > c_it ? st_out.max_iters : c_it;
        info->total_value = g_tot + c_tot;
        info->aux_value = g_aux > c_aux ? g_aux : c_aux;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * (double)nza));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4 Public GPU & HETERO API: dsge_qz
// ---------------------------------------------------------------------------

static bm_status dsge_validate_bufs(
    id<MTLDevice> dev, bm_econ_buf a_in, bm_econ_buf b_in, bm_econ_buf c_in,
    bm_econ_buf p_out, bm_econ_buf q_out, bm_econ_buf bk_status_out,
    bm_econ_buf irf_out, bm_econ_buf cov_out, bm_econ_buf resid_out,
    bm_econ_buf summary, const bm_econ_dsge_qz_params *params,
    int *any_priv_out)
{
    uint32_t B = params->batch, N = params->n_vars, ns = params->n_shocks;
    uint32_t H = params->irf_horizon;
    size_t bn2 = (size_t)B * N * N;
    size_t bnns = (size_t)B * N * ns;

    id<MTLBuffer> b_a = (__bridge id<MTLBuffer>)a_in.buf;
    id<MTLBuffer> b_b = (__bridge id<MTLBuffer>)b_in.buf;
    id<MTLBuffer> b_c = (__bridge id<MTLBuffer>)c_in.buf;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)p_out.buf;
    id<MTLBuffer> b_qo = (__bridge id<MTLBuffer>)q_out.buf;
    id<MTLBuffer> b_bk = (__bridge id<MTLBuffer>)bk_status_out.buf;
    id<MTLBuffer> b_irf = (__bridge id<MTLBuffer>)irf_out.buf;
    id<MTLBuffer> b_cov = (__bridge id<MTLBuffer>)cov_out.buf;
    id<MTLBuffer> b_rs = (__bridge id<MTLBuffer>)resid_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_a, a_in.off, bn2 * 4u) ||
        !check_range(dev, b_b, b_in.off, bn2 * 4u) ||
        !check_range(dev, b_c, c_in.off, bnns * 4u) ||
        !check_range(dev, b_po, p_out.off, bn2 * 4u) ||
        !check_range(dev, b_qo, q_out.off, bnns * 4u) ||
        !check_range(dev, b_bk, bk_status_out.off, (size_t)B * 4u)) {
        return BM_ERR_ARG;
    }
    int irf_act = (H > 0u && b_irf != nil);
    if (irf_act) {
        if (bnns > (size_t)UINT32_MAX / 4u / (size_t)H ||
            !check_range(dev, b_irf, irf_out.off, bnns * (size_t)H * 4u)) {
            return BM_ERR_ARG;
        }
    }
    if (b_cov != nil && !check_range(dev, b_cov, cov_out.off, bn2 * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_rs != nil &&
        !check_range(dev, b_rs, resid_out.off, (size_t)B * 8u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, ECON_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    const econ_mtl_range outs[] = {
        {b_po, p_out.off, bn2 * 4u},
        {b_qo, q_out.off, bnns * 4u},
        {b_bk, bk_status_out.off, (size_t)B * 4u},
        {b_irf, irf_out.off, irf_act ? bnns * (size_t)H * 4u : 0u},
        {b_cov, cov_out.off, b_cov != nil ? bn2 * 4u : 0u},
        {b_rs, resid_out.off, b_rs != nil ? (size_t)B * 8u : 0u},
        {b_sm, summary.off, b_sm != nil ? ECON_SUM_BYTES : 0u},
    };
    const econ_mtl_range ins[] = {
        {b_a, a_in.off, bn2 * 4u},
        {b_b, b_in.off, bn2 * 4u},
        {b_c, c_in.off, bnns * 4u},
    };
    if (check_mtl_overlaps(outs, 7u, ins, 3u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_a) || is_private_buf(b_b) ||
                        is_private_buf(b_c) || is_private_buf(b_po) ||
                        is_private_buf(b_qo) || is_private_buf(b_bk) ||
                        (irf_act && is_private_buf(b_irf)) ||
                        is_private_buf(b_cov) || is_private_buf(b_rs) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status dsge_encode_range(
    bm_gpu_econ *ctx, id<MTLCommandBuffer> cb, BmEconScratch *sc,
    bm_econ_buf a_in, bm_econ_buf b_in, bm_econ_buf c_in, bm_econ_buf p_out,
    bm_econ_buf q_out, bm_econ_buf bk_status_out, bm_econ_buf irf_out,
    bm_econ_buf cov_out, bm_econ_buf resid_out, bm_econ_buf summary,
    const bm_econ_dsge_qz_params *params, uint32_t b0, uint32_t b1,
    int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0, N = params->n_vars;
    size_t n2 = (size_t)N * N;
    size_t sg20_slot = 4u * n2 + (size_t)N * (size_t)params->n_shocks + 32u;
    int use_sg20 = (N <= 20u && (4u * sg20_slot * 4u) <= 31744u);

    econ_need need;
    memset(&need, 0, sizeof need);
    if (!use_sg20) {
        size_t per_econ_bytes = 5u * n2 * 8u;
        if ((size_t)span > (size_t)UINT32_MAX / per_econ_bytes) return BM_ERR_MEMORY;
        need.priv[SC_0] = (size_t)span * per_econ_bytes;
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(EconStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const econ_gpu_cache *c = lazy_cache_get(ctx);
    int k_solve = use_sg20 ? K_DSGE_QZ_SG20 : K_DSGE_QZ_SG32;
    uint32_t tg_sz = use_sg20 ? 128u : 32u;
    if (!pso_fits(c, K_DSGE_VAL, 256u) || !pso_fits_sg32(c, k_solve, tg_sz) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(EconStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    EconDsgeP dp;
    memset(&dp, 0, sizeof dp);
    dp.b_start = b0;
    dp.b_end = b1;
    dp.N = N;
    dp.n1 = params->n_predet;
    dp.ns = params->n_shocks;
    dp.irf_h = params->irf_horizon;
    dp.mask = ((params->irf_horizon > 0u && irf_out.buf != NULL) ? 1u : 0u) |
              (cov_out.buf != NULL ? 2u : 0u) |
              (resid_out.buf != NULL ? 4u : 0u);
    dp.cutoff = params->qz_cutoff == 0.0f ? 1.0f : params->qz_cutoff;

    uint32_t val_tgs = div_up((uint32_t)(span * n2), 256u);
    if (val_tgs > 256u) val_tgs = 256u;
    [enc setComputePipelineState:c->pso[K_DSGE_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)a_in.buf offset:a_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)b_in.buf offset:b_in.off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)c_in.buf offset:c_in.off atIndex:2];
    [enc setBuffer:stat_buf offset:0 atIndex:3];
    [enc setBytes:&dp length:sizeof dp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    uint32_t n_tgs = use_sg20 ? div_up(span, 4u) : span;
    [enc setComputePipelineState:c->pso[k_solve]];
    [enc setBuffer:(__bridge id<MTLBuffer>)a_in.buf offset:a_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)b_in.buf offset:b_in.off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)c_in.buf offset:c_in.off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)p_out.buf offset:p_out.off atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)q_out.buf offset:q_out.off atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)bk_status_out.buf offset:bk_status_out.off atIndex:5];
    [enc setBuffer:((dp.mask & 1u) != 0u ? (__bridge id<MTLBuffer>)irf_out.buf : dummy)
            offset:((dp.mask & 1u) != 0u ? irf_out.off : 0u) atIndex:6];
    [enc setBuffer:(cov_out.buf != NULL ? (__bridge id<MTLBuffer>)cov_out.buf : dummy)
            offset:(cov_out.buf != NULL ? cov_out.off : 0u) atIndex:7];
    [enc setBuffer:(resid_out.buf != NULL ? (__bridge id<MTLBuffer>)resid_out.buf : dummy)
            offset:(resid_out.buf != NULL ? resid_out.off : 0u) atIndex:8];
    [enc setBuffer:(use_sg20 ? dummy : sc->_priv[SC_0]) offset:0 atIndex:9];
    [enc setBuffer:stat_buf offset:0 atIndex:10];
    [enc setBytes:&dp length:sizeof dp atIndex:11];
    if (use_sg20) {
        size_t tg_bytes = ((4u * sg20_slot * 4u) + 15u) & ~15u;
        [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)(span * n2), 1u, span,
                           (summary.buf != NULL ? 3u : 2u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)p_out.buf
                offset:p_out.off + (size_t)b0 * n2 * 4u atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf != NULL ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf != NULL ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_econ_dsge_qz_f32_encode(
    bm_gpu_econ *ctx, void *cb_ptr, bm_econ_buf a_in, bm_econ_buf b_in,
    bm_econ_buf c_in, bm_econ_buf p_out, bm_econ_buf q_out,
    bm_econ_buf bk_status_out, bm_econ_buf irf_out, bm_econ_buf cov_out,
    bm_econ_buf resid_out, bm_econ_buf summary,
    const bm_econ_dsge_qz_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_econ_dsge_qz_params_check(params);
    if (st != BM_OK) return st;
    st = dsge_validate_bufs(ctx->dev, a_in, b_in, c_in, p_out, q_out,
                            bk_status_out, irf_out, cov_out, resid_out, summary,
                            params, NULL);
    if (st != BM_OK) return st;

    BmEconScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = dsge_encode_range(ctx, cb, sc, a_in, b_in, c_in, p_out, q_out,
                           bk_status_out, irf_out, cov_out, resid_out, summary,
                           params, 0u, params->batch, 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_econ_dsge_qz_f32(
    bm_gpu_econ *ctx, bm_econ_buf a_in, bm_econ_buf b_in, bm_econ_buf c_in,
    bm_econ_buf p_out, bm_econ_buf q_out, bm_econ_buf bk_status_out,
    bm_econ_buf irf_out, bm_econ_buf cov_out, bm_econ_buf resid_out,
    const bm_econ_dsge_qz_params *params, bm_econ_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_econ_dsge_qz_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_econ_buf null_b = {NULL, 0u};
    st = dsge_validate_bufs(ctx->dev, a_in, b_in, c_in, p_out, q_out,
                            bk_status_out, irf_out, cov_out, resid_out, null_b,
                            params, &any_priv);
    if (st != BM_OK) return st;

    bm_econ_mode eff = ctx->mode;
    if ((eff == BM_ECON_CPU || eff == BM_ECON_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, N = params->n_vars, ns = params->n_shocks;
    uint32_t H = params->irf_horizon;
    size_t n2 = (size_t)N * N;
    if (eff == BM_ECON_AUTO) {
        if (any_priv) eff = BM_ECON_GPU;
        else if (B >= 128u && N >= 6u) eff = BM_ECON_HETERO;
        else if (B >= 64u && N >= 6u) eff = BM_ECON_GPU;
        else eff = BM_ECON_CPU;
    }

    const float *p_a = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)a_in.buf).contents + a_in.off);
    const float *p_b = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)b_in.buf).contents + b_in.off);
    const float *p_c = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)c_in.buf).contents + c_in.off);
    float *p_po = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)p_out.buf).contents + p_out.off);
    float *p_qo = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)q_out.buf).contents + q_out.off);
    uint32_t *p_bk = any_priv ? NULL : (uint32_t *)((uint8_t *)((__bridge id<MTLBuffer>)bk_status_out.buf).contents + bk_status_out.off);
    float *p_irf = (!any_priv && H > 0u && irf_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)irf_out.buf).contents + irf_out.off) : NULL;
    float *p_cov = (!any_priv && cov_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)cov_out.buf).contents + cov_out.off) : NULL;
    float *p_rs = (!any_priv && resid_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)resid_out.buf).contents + resid_out.off) : NULL;

    if (eff == BM_ECON_CPU) {
        return bm_cpu_econ_dsge_qz_f32(p_a, p_b, p_c, p_po, p_qo, p_bk, p_irf,
                                       p_cov, p_rs, params, info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.65;
    if (eff == BM_ECON_HETERO) {
        uint64_t step = lcm_u64(cacheline_step_u64((uint64_t)n2 * 4ull),
                                lcm_u64(cacheline_step_u64((uint64_t)N * ns * 4ull),
                                        cacheline_step_u64(4ull)));
        if (H > 0u && irf_out.buf != NULL) {
            step = lcm_u64(step, cacheline_step_u64((uint64_t)H * N * ns * 4ull));
        }
        if (resid_out.buf != NULL) step = lcm_u64(step, cacheline_step_u64(8ull));
        key = econ_shape_key(ECONOP_DSGE, B, N, params->n_predet,
                             ((uint64_t)ns << 16) | (uint64_t)H);
        double frac = hetero_choose_frac(ctx, ECONOP_DSGE, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(B, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_econ_dsge_qz_f32(p_a, p_b, p_c, p_po, p_qo, p_bk, p_irf,
                                         p_cov, p_rs, params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, ECONOP_DSGE, key, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmEconScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    st = dsge_encode_range(ctx, cb, sc, a_in, b_in, c_in, p_out, q_out,
                           bk_status_out, irf_out, cov_out, resid_out, null_b,
                           params, 0u, g_cnt, (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    uint32_t c_det = 0u;
    double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    double cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_econ_cpu_dsge_qz_range(
            p_a, p_b, p_c, p_po, p_qo, p_bk, p_irf, p_cov, p_rs, params, g_cnt,
            B, info != NULL ? &c_det : NULL, info != NULL ? &c_tot : NULL,
            info != NULL ? &c_sc : NULL, info != NULL ? &c_ss : NULL,
            info != NULL ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > ECON_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL || (eff == BM_ECON_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9
                                       : (double)(wall1 - wall0);
    }
    EconStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_ECON_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, ECONOP_DSGE, key, g_cnt, c_cnt, g_meas, cpu_ns,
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
            host_rms_peak_f32(p_po, (size_t)g_cnt * n2, &g_tot, &g_sc, &g_ss,
                              &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt;
        info->cpu_items = c_cnt;
        info->aux_count = st_out.aux_count + c_det;
        info->total_value = g_tot + c_tot;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * (double)n2));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5 Public GPU & HETERO API: mfg_hjb
// ---------------------------------------------------------------------------

static bm_status mfg_validate_bufs(
    id<MTLDevice> dev, bm_econ_buf a_grid_in, bm_econ_buf z_grid_in,
    bm_econ_buf lambda_in, bm_econ_buf econ_params_in, bm_econ_buf v_init_in,
    bm_econ_buf v_out, bm_econ_buf c_out, bm_econ_buf g_out, bm_econ_buf s_out,
    bm_econ_buf resid_out, bm_econ_buf summary,
    const bm_econ_mfg_hjb_params *params, int *any_priv_out)
{
    uint32_t B = params->batch, na = params->n_a, nz = params->n_z;
    int shared_mk = (params->flags & BM_ECON_MFG_FLAG_SHARED_MARKOV) != 0u;
    size_t bza = (size_t)B * nz * na;
    size_t z_len = shared_mk ? (size_t)nz : (size_t)B * nz;
    size_t lm_len = shared_mk ? (size_t)nz * nz : (size_t)B * nz * nz;

    id<MTLBuffer> b_a = (__bridge id<MTLBuffer>)a_grid_in.buf;
    id<MTLBuffer> b_z = (__bridge id<MTLBuffer>)z_grid_in.buf;
    id<MTLBuffer> b_lm = (__bridge id<MTLBuffer>)lambda_in.buf;
    id<MTLBuffer> b_ep = (__bridge id<MTLBuffer>)econ_params_in.buf;
    id<MTLBuffer> b_vi = (__bridge id<MTLBuffer>)v_init_in.buf;
    id<MTLBuffer> b_vo = (__bridge id<MTLBuffer>)v_out.buf;
    id<MTLBuffer> b_co = (__bridge id<MTLBuffer>)c_out.buf;
    id<MTLBuffer> b_go = (__bridge id<MTLBuffer>)g_out.buf;
    id<MTLBuffer> b_so = (__bridge id<MTLBuffer>)s_out.buf;
    id<MTLBuffer> b_rs = (__bridge id<MTLBuffer>)resid_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_a, a_grid_in.off, (size_t)na * 4u) ||
        !check_range(dev, b_z, z_grid_in.off, z_len * 4u) ||
        !check_range(dev, b_lm, lambda_in.off, lm_len * 4u) ||
        !check_range(dev, b_ep, econ_params_in.off, (size_t)B * 16u) ||
        !check_range(dev, b_vo, v_out.off, bza * 4u) ||
        !check_range(dev, b_co, c_out.off, bza * 4u) ||
        !check_range(dev, b_go, g_out.off, bza * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_vi != nil && !check_range(dev, b_vi, v_init_in.off, bza * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_so != nil && !check_range(dev, b_so, s_out.off, bza * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_rs != nil &&
        !check_range(dev, b_rs, resid_out.off, (size_t)B * 12u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, ECON_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    const econ_mtl_range outs[] = {
        {b_vo, v_out.off, bza * 4u},
        {b_co, c_out.off, bza * 4u},
        {b_go, g_out.off, bza * 4u},
        {b_so, s_out.off, b_so != nil ? bza * 4u : 0u},
        {b_rs, resid_out.off, b_rs != nil ? (size_t)B * 12u : 0u},
        {b_sm, summary.off, b_sm != nil ? ECON_SUM_BYTES : 0u},
    };
    const econ_mtl_range ins[] = {
        {b_a, a_grid_in.off, (size_t)na * 4u},
        {b_z, z_grid_in.off, z_len * 4u},
        {b_lm, lambda_in.off, lm_len * 4u},
        {b_ep, econ_params_in.off, (size_t)B * 16u},
        {b_vi, v_init_in.off, b_vi != nil ? bza * 4u : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 5u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_a) || is_private_buf(b_z) ||
                        is_private_buf(b_lm) || is_private_buf(b_ep) ||
                        is_private_buf(b_vi) || is_private_buf(b_vo) ||
                        is_private_buf(b_co) || is_private_buf(b_go) ||
                        is_private_buf(b_so) || is_private_buf(b_rs) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status mfg_encode_range(
    bm_gpu_econ *ctx, id<MTLCommandBuffer> cb, BmEconScratch *sc,
    bm_econ_buf a_grid_in, bm_econ_buf z_grid_in, bm_econ_buf lambda_in,
    bm_econ_buf econ_params_in, bm_econ_buf v_init_in, bm_econ_buf v_out,
    bm_econ_buf c_out, bm_econ_buf g_out, bm_econ_buf s_out,
    bm_econ_buf resid_out, bm_econ_buf summary,
    const bm_econ_mfg_hjb_params *params, uint32_t b0, uint32_t b1,
    int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0, na = params->n_a, nz = params->n_z;
    size_t nza = (size_t)nz * na;
    int use_sram = (na <= 512u && nz <= 4u);

    econ_need need;
    memset(&need, 0, sizeof need);
    uint32_t sram_tgs = span;
    size_t sc_f = 0u;
    if (use_sram) {
        size_t max_m = (size_t)((na + 7u) >> 3);
        size_t tg_f = 960u * max_m;
        if (tg_f > (size_t)UINT32_MAX / 4u ||
            (size_t)sram_tgs > ((size_t)UINT32_MAX / 4u) / tg_f) {
            return BM_ERR_MEMORY;
        }
        sc_f = (size_t)sram_tgs * tg_f;
    } else {
        size_t econ_f = 6u * nza + (size_t)na * nz * nz;
        if (econ_f > (size_t)UINT32_MAX / 4u ||
            (size_t)span > ((size_t)UINT32_MAX / 4u) / econ_f) {
            return BM_ERR_MEMORY;
        }
        sc_f = (size_t)span * econ_f;
    }
    need.priv[SC_0] = sc_f * 4u;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(EconStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const econ_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_MFG_VAL, 256u) || !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (use_sram) {
        if (!pso_fits_sg32(c, K_MFG_HJB_SRAM, 32u) ||
            !pso_fits_sg32(c, K_MFG_KFE_SRAM, 32u)) {
            return BM_ERR_UNSUPPORTED;
        }
    } else {
        if (!pso_fits(c, K_MFG_GEN, 64u)) return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(EconStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    EconMfgP mp;
    memset(&mp, 0, sizeof mp);
    mp.b_start = b0;
    mp.b_end = b1;
    mp.na = na;
    mp.nz = nz;
    mp.max_hjb = params->max_hjb_iters;
    mp.max_kfe = params->max_kfe_iters == 0u ? 200u : params->max_kfe_iters;
    mp.mask = ((params->flags & BM_ECON_MFG_FLAG_SHARED_MARKOV) != 0u ? 1u : 0u) |
              ((params->flags & BM_ECON_MFG_FLAG_FIXED_ITERS) != 0u ? 2u : 0u) |
              (v_init_in.buf != NULL ? 4u : 0u) |
              (s_out.buf != NULL ? 8u : 0u) |
              (resid_out.buf != NULL ? 16u : 0u);
    mp.dt_hjb = params->dt_hjb == 0.0f ? 100.0f : params->dt_hjb;
    mp.dt_kfe = params->dt_kfe == 0.0f ? 50.0f : params->dt_kfe;
    mp.tol_hjb = params->tol_hjb == 0.0f ? 1e-6f : params->tol_hjb;
    mp.tol_kfe = params->tol_kfe == 0.0f ? 1e-6f : params->tol_kfe;

    uint32_t val_tgs = div_up(span * nz > na ? span * nz : na, 256u);
    if (val_tgs > 256u) val_tgs = 256u;
    [enc setComputePipelineState:c->pso[K_MFG_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)a_grid_in.buf offset:a_grid_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)z_grid_in.buf offset:z_grid_in.off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)lambda_in.buf offset:lambda_in.off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)econ_params_in.buf offset:econ_params_in.off atIndex:3];
    [enc setBuffer:(v_init_in.buf != NULL ? (__bridge id<MTLBuffer>)v_init_in.buf : dummy)
            offset:(v_init_in.buf != NULL ? v_init_in.off : 0u) atIndex:4];
    [enc setBuffer:stat_buf offset:0 atIndex:5];
    [enc setBytes:&mp length:sizeof mp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (use_sram) {
        [enc setComputePipelineState:c->pso[K_MFG_HJB_SRAM]];
        [enc setBuffer:(__bridge id<MTLBuffer>)a_grid_in.buf offset:a_grid_in.off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)z_grid_in.buf offset:z_grid_in.off atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)lambda_in.buf offset:lambda_in.off atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)econ_params_in.buf offset:econ_params_in.off atIndex:3];
        [enc setBuffer:(v_init_in.buf != NULL ? (__bridge id<MTLBuffer>)v_init_in.buf : dummy)
                offset:(v_init_in.buf != NULL ? v_init_in.off : 0u) atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)v_out.buf offset:v_out.off atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)c_out.buf offset:c_out.off atIndex:6];
        [enc setBuffer:(s_out.buf != NULL ? (__bridge id<MTLBuffer>)s_out.buf : dummy)
                offset:(s_out.buf != NULL ? s_out.off : 0u) atIndex:7];
        [enc setBuffer:(resid_out.buf != NULL ? (__bridge id<MTLBuffer>)resid_out.buf : dummy)
                offset:(resid_out.buf != NULL ? resid_out.off : 0u) atIndex:8];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:9];
        [enc setBuffer:stat_buf offset:0 atIndex:10];
        [enc setBytes:&mp length:sizeof mp atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(sram_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_MFG_KFE_SRAM]];
        [enc setBuffer:(__bridge id<MTLBuffer>)a_grid_in.buf offset:a_grid_in.off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)lambda_in.buf offset:lambda_in.off atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)g_out.buf offset:g_out.off atIndex:2];
        [enc setBuffer:(resid_out.buf != NULL ? (__bridge id<MTLBuffer>)resid_out.buf : dummy)
                offset:(resid_out.buf != NULL ? resid_out.off : 0u) atIndex:3];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:4];
        [enc setBuffer:stat_buf offset:0 atIndex:5];
        [enc setBytes:&mp length:sizeof mp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(sram_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso[K_MFG_GEN]];
        [enc setBuffer:(__bridge id<MTLBuffer>)a_grid_in.buf offset:a_grid_in.off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)z_grid_in.buf offset:z_grid_in.off atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)lambda_in.buf offset:lambda_in.off atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)econ_params_in.buf offset:econ_params_in.off atIndex:3];
        [enc setBuffer:(v_init_in.buf != NULL ? (__bridge id<MTLBuffer>)v_init_in.buf : dummy)
                offset:(v_init_in.buf != NULL ? v_init_in.off : 0u) atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)v_out.buf offset:v_out.off atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)c_out.buf offset:c_out.off atIndex:6];
        [enc setBuffer:(__bridge id<MTLBuffer>)g_out.buf offset:g_out.off atIndex:7];
        [enc setBuffer:(s_out.buf != NULL ? (__bridge id<MTLBuffer>)s_out.buf : dummy)
                offset:(s_out.buf != NULL ? s_out.off : 0u) atIndex:8];
        [enc setBuffer:(resid_out.buf != NULL ? (__bridge id<MTLBuffer>)resid_out.buf : dummy)
                offset:(resid_out.buf != NULL ? resid_out.off : 0u) atIndex:9];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:10];
        [enc setBuffer:stat_buf offset:0 atIndex:11];
        [enc setBytes:&mp length:sizeof mp atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(span, 64u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)(span * nza), 1u, span,
                           (summary.buf != NULL ? 7u : 6u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)v_out.buf
                offset:v_out.off + (size_t)b0 * nza * 4u atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf != NULL ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf != NULL ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_econ_mfg_hjb_f32_encode(
    bm_gpu_econ *ctx, void *cb_ptr, bm_econ_buf a_grid_in,
    bm_econ_buf z_grid_in, bm_econ_buf lambda_in, bm_econ_buf econ_params_in,
    bm_econ_buf v_init_in, bm_econ_buf v_out, bm_econ_buf c_out,
    bm_econ_buf g_out, bm_econ_buf s_out, bm_econ_buf resid_out,
    bm_econ_buf summary, const bm_econ_mfg_hjb_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_econ_mfg_hjb_params_check(params);
    if (st != BM_OK) return st;
    st = mfg_validate_bufs(ctx->dev, a_grid_in, z_grid_in, lambda_in,
                           econ_params_in, v_init_in, v_out, c_out, g_out,
                           s_out, resid_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmEconScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = mfg_encode_range(ctx, cb, sc, a_grid_in, z_grid_in, lambda_in,
                          econ_params_in, v_init_in, v_out, c_out, g_out, s_out,
                          resid_out, summary, params, 0u, params->batch, 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_econ_mfg_hjb_f32(
    bm_gpu_econ *ctx, bm_econ_buf a_grid_in, bm_econ_buf z_grid_in,
    bm_econ_buf lambda_in, bm_econ_buf econ_params_in, bm_econ_buf v_init_in,
    bm_econ_buf v_out, bm_econ_buf c_out, bm_econ_buf g_out, bm_econ_buf s_out,
    bm_econ_buf resid_out, const bm_econ_mfg_hjb_params *params,
    bm_econ_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_econ_mfg_hjb_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_econ_buf null_b = {NULL, 0u};
    st = mfg_validate_bufs(ctx->dev, a_grid_in, z_grid_in, lambda_in,
                           econ_params_in, v_init_in, v_out, c_out, g_out,
                           s_out, resid_out, null_b, params, &any_priv);
    if (st != BM_OK) return st;

    bm_econ_mode eff = ctx->mode;
    if ((eff == BM_ECON_CPU || eff == BM_ECON_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, na = params->n_a, nz = params->n_z;
    size_t nza = (size_t)nz * na;
    if (eff == BM_ECON_AUTO) {
        if (any_priv) eff = BM_ECON_GPU;
        else if (B >= 64u && na >= 64u && nz <= 4u) eff = BM_ECON_GPU;
        else if (B >= 32u && nza >= 512u) eff = BM_ECON_HETERO;
        else eff = BM_ECON_CPU;
    }

    const float *p_a = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)a_grid_in.buf).contents + a_grid_in.off);
    const float *p_z = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)z_grid_in.buf).contents + z_grid_in.off);
    const float *p_lm = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)lambda_in.buf).contents + lambda_in.off);
    const float *p_ep = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)econ_params_in.buf).contents + econ_params_in.off);
    const float *p_vi = (!any_priv && v_init_in.buf != NULL) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)v_init_in.buf).contents + v_init_in.off) : NULL;
    float *p_vo = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)v_out.buf).contents + v_out.off);
    float *p_co = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)c_out.buf).contents + c_out.off);
    float *p_go = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)g_out.buf).contents + g_out.off);
    float *p_so = (!any_priv && s_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)s_out.buf).contents + s_out.off) : NULL;
    float *p_rs = (!any_priv && resid_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)resid_out.buf).contents + resid_out.off) : NULL;

    if (eff == BM_ECON_CPU) {
        return bm_cpu_econ_mfg_hjb_f32(p_a, p_z, p_lm, p_ep, p_vi, p_vo, p_co,
                                       p_go, p_so, p_rs, params, info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.72;
    if (eff == BM_ECON_HETERO) {
        uint64_t step = cacheline_step_u64((uint64_t)nza * 4ull);
        if (resid_out.buf != NULL) step = lcm_u64(step, cacheline_step_u64(12ull));
        key = econ_shape_key(ECONOP_MFG, B, na, nz,
                             resid_out.buf != NULL ? 1ull : 0ull);
        double frac = hetero_choose_frac(ctx, ECONOP_MFG, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(B, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_econ_mfg_hjb_f32(p_a, p_z, p_lm, p_ep, p_vi, p_vo, p_co,
                                         p_go, p_so, p_rs, params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, ECONOP_MFG, key, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmEconScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    st = mfg_encode_range(ctx, cb, sc, a_grid_in, z_grid_in, lambda_in,
                          econ_params_in, v_init_in, v_out, c_out, g_out, s_out,
                          resid_out, null_b, params, 0u, g_cnt,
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
    uint32_t c_it = 0u;
    double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    double cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_econ_cpu_mfg_hjb_range(
            p_a, p_z, p_lm, p_ep, p_vi, p_vo, p_co, p_go, p_so, p_rs, params,
            g_cnt, B, info != NULL ? &c_it : NULL, info != NULL ? &c_tot : NULL,
            info != NULL ? &c_aux : NULL, info != NULL ? &c_sc : NULL,
            info != NULL ? &c_ss : NULL, info != NULL ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > ECON_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL || (eff == BM_ECON_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9
                                       : (double)(wall1 - wall0);
    }
    EconStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_ECON_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, ECONOP_MFG, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && gpu_ns <= 0.0);
    }
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        float g_aux_f = 0.0f;
        memcpy(&g_aux_f, &st_out.aux_bits, sizeof g_aux_f);
        double g_aux = (double)g_aux_f;
        if (any_priv) {
            g_tot = (double)st_out.total_val;
            g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss;
            g_pk = (double)st_out.peak_val;
        } else {
            host_rms_peak_f32(p_vo, (size_t)g_cnt * nza, &g_tot, &g_sc, &g_ss,
                              &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt;
        info->cpu_items = c_cnt;
        info->iters_used =
            st_out.max_iters > c_it ? st_out.max_iters : c_it;
        info->total_value = g_tot + c_tot;
        info->aux_value = g_aux > c_aux ? g_aux : c_aux;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * (double)nza));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6 Public GPU & HETERO API: walras
// ---------------------------------------------------------------------------

static bm_status walras_validate_bufs(
    id<MTLDevice> dev, bm_econ_buf alpha_in, bm_econ_buf endow_in,
    bm_econ_buf sigma_in, bm_econ_buf p_init_in, bm_econ_buf p_out,
    bm_econ_buf z_out, bm_econ_buf stats_out, bm_econ_buf summary,
    const bm_econ_walras_params *params, int *any_priv_out)
{
    uint32_t B = params->batch, N = params->n_goods, H = params->n_households;
    size_t bhn = (size_t)B * H * N;
    size_t bn = (size_t)B * N;

    id<MTLBuffer> b_a = (__bridge id<MTLBuffer>)alpha_in.buf;
    id<MTLBuffer> b_e = (__bridge id<MTLBuffer>)endow_in.buf;
    id<MTLBuffer> b_s = (__bridge id<MTLBuffer>)sigma_in.buf;
    id<MTLBuffer> b_pi = (__bridge id<MTLBuffer>)p_init_in.buf;
    id<MTLBuffer> b_po = (__bridge id<MTLBuffer>)p_out.buf;
    id<MTLBuffer> b_zo = (__bridge id<MTLBuffer>)z_out.buf;
    id<MTLBuffer> b_st = (__bridge id<MTLBuffer>)stats_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_a, alpha_in.off, bhn * 4u) ||
        !check_range(dev, b_e, endow_in.off, bhn * 4u) ||
        !check_range(dev, b_s, sigma_in.off, (size_t)B * H * 4u) ||
        !check_range(dev, b_po, p_out.off, bn * 4u) ||
        !check_range(dev, b_zo, z_out.off, bn * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_pi != nil && !check_range(dev, b_pi, p_init_in.off, bn * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_st != nil &&
        !check_range(dev, b_st, stats_out.off, (size_t)B * 12u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, ECON_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    const econ_mtl_range outs[] = {
        {b_po, p_out.off, bn * 4u},
        {b_zo, z_out.off, bn * 4u},
        {b_st, stats_out.off, b_st != nil ? (size_t)B * 12u : 0u},
        {b_sm, summary.off, b_sm != nil ? ECON_SUM_BYTES : 0u},
    };
    const econ_mtl_range ins[] = {
        {b_a, alpha_in.off, bhn * 4u},
        {b_e, endow_in.off, bhn * 4u},
        {b_s, sigma_in.off, (size_t)B * H * 4u},
        {b_pi, p_init_in.off, b_pi != nil ? bn * 4u : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_a) || is_private_buf(b_e) ||
                        is_private_buf(b_s) || is_private_buf(b_pi) ||
                        is_private_buf(b_po) || is_private_buf(b_zo) ||
                        is_private_buf(b_st) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status walras_encode_range(
    bm_gpu_econ *ctx, id<MTLCommandBuffer> cb, BmEconScratch *sc,
    bm_econ_buf alpha_in, bm_econ_buf endow_in, bm_econ_buf sigma_in,
    bm_econ_buf p_init_in, bm_econ_buf p_out, bm_econ_buf z_out,
    bm_econ_buf stats_out, bm_econ_buf summary,
    const bm_econ_walras_params *params, uint32_t b0, uint32_t b1,
    int want_diag)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    uint32_t span = b1 - b0, N = params->n_goods, H = params->n_households;
    int use_sg32 = (N <= 32u);

    econ_need need;
    memset(&need, 0, sizeof need);
    if (!use_sg32) {
        size_t m2 = (size_t)(N - 1u) * (N - 1u);
        if ((size_t)span > ((size_t)UINT32_MAX / 4u) / m2) return BM_ERR_MEMORY;
        need.priv[SC_0] = (size_t)span * m2 * 4u;
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(EconStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const econ_gpu_cache *c = lazy_cache_get(ctx);
    int k_solve = use_sg32 ? K_WAL_SG32 : K_WAL_GEN;
    if (!pso_fits(c, K_WAL_VAL, 256u) || !pso_fits_sg32(c, k_solve, 128u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> stat_buf = sc->_sh[SH_STAT];
    uint32_t zcnt = (uint32_t)(sizeof(EconStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:stat_buf offset:0 atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    EconWalP wp;
    memset(&wp, 0, sizeof wp);
    wp.b_start = b0;
    wp.b_end = b1;
    wp.N = N;
    wp.H = H;
    wp.max_iters = params->max_iters;
    wp.mask = ((params->flags & BM_ECON_WALRAS_FLAG_FIXED_ITERS) != 0u ? 1u : 0u) |
              (p_init_in.buf != NULL ? 2u : 0u) |
              (stats_out.buf != NULL ? 4u : 0u);
    wp.tol = params->tol == 0.0f ? 1e-6f : params->tol;

    uint32_t val_tgs = div_up(span, 256u);
    if (val_tgs > 256u) val_tgs = 256u;
    [enc setComputePipelineState:c->pso[K_WAL_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)alpha_in.buf offset:alpha_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)endow_in.buf offset:endow_in.off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)sigma_in.buf offset:sigma_in.off atIndex:2];
    [enc setBuffer:(p_init_in.buf != NULL ? (__bridge id<MTLBuffer>)p_init_in.buf : dummy)
            offset:(p_init_in.buf != NULL ? p_init_in.off : 0u) atIndex:3];
    [enc setBuffer:stat_buf offset:0 atIndex:4];
    [enc setBytes:&wp length:sizeof wp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[k_solve]];
    [enc setBuffer:(__bridge id<MTLBuffer>)alpha_in.buf offset:alpha_in.off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)endow_in.buf offset:endow_in.off atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)sigma_in.buf offset:sigma_in.off atIndex:2];
    [enc setBuffer:(p_init_in.buf != NULL ? (__bridge id<MTLBuffer>)p_init_in.buf : dummy)
            offset:(p_init_in.buf != NULL ? p_init_in.off : 0u) atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)p_out.buf offset:p_out.off atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)z_out.buf offset:z_out.off atIndex:5];
    [enc setBuffer:(stats_out.buf != NULL ? (__bridge id<MTLBuffer>)stats_out.buf : dummy)
            offset:(stats_out.buf != NULL ? stats_out.off : 0u) atIndex:6];
    if (use_sg32) {
        [enc setBuffer:stat_buf offset:0 atIndex:7];
        [enc setBytes:&wp length:sizeof wp atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(span, 4u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:7];
        [enc setBuffer:stat_buf offset:0 atIndex:8];
        [enc setBytes:&wp length:sizeof wp atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    if (summary.buf != NULL || want_diag) {
        uint32_t cfg[4] = {(uint32_t)((size_t)span * N), 1u, span,
                           (summary.buf != NULL ? 7u : 6u)};
        [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
        [enc setBuffer:(__bridge id<MTLBuffer>)p_out.buf
                offset:p_out.off + (size_t)b0 * N * 4u atIndex:0];
        [enc setBuffer:stat_buf offset:0 atIndex:1];
        [enc setBuffer:(summary.buf != NULL ? (__bridge id<MTLBuffer>)summary.buf : dummy)
                offset:(summary.buf != NULL ? summary.off : 0u) atIndex:2];
        [enc setBytes:cfg length:sizeof cfg atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_econ_walras_f32_encode(
    bm_gpu_econ *ctx, void *cb_ptr, bm_econ_buf alpha_in, bm_econ_buf endow_in,
    bm_econ_buf sigma_in, bm_econ_buf p_init_in, bm_econ_buf p_out,
    bm_econ_buf z_out, bm_econ_buf stats_out, bm_econ_buf summary,
    const bm_econ_walras_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_econ_walras_params_check(params);
    if (st != BM_OK) return st;
    st = walras_validate_bufs(ctx->dev, alpha_in, endow_in, sigma_in, p_init_in,
                              p_out, z_out, stats_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmEconScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = walras_encode_range(ctx, cb, sc, alpha_in, endow_in, sigma_in,
                             p_init_in, p_out, z_out, stats_out, summary,
                             params, 0u, params->batch, 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_econ_walras_f32(
    bm_gpu_econ *ctx, bm_econ_buf alpha_in, bm_econ_buf endow_in,
    bm_econ_buf sigma_in, bm_econ_buf p_init_in, bm_econ_buf p_out,
    bm_econ_buf z_out, bm_econ_buf stats_out,
    const bm_econ_walras_params *params, bm_econ_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_econ_walras_params_check(params);
    if (st != BM_OK) return st;
    int any_priv = 0;
    bm_econ_buf null_b = {NULL, 0u};
    st = walras_validate_bufs(ctx->dev, alpha_in, endow_in, sigma_in, p_init_in,
                              p_out, z_out, stats_out, null_b, params,
                              &any_priv);
    if (st != BM_OK) return st;

    bm_econ_mode eff = ctx->mode;
    if ((eff == BM_ECON_CPU || eff == BM_ECON_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, N = params->n_goods, H = params->n_households;
    if (eff == BM_ECON_AUTO) {
        if (any_priv) eff = BM_ECON_GPU;
        else if (B >= 128u && N * H >= 128u) eff = BM_ECON_HETERO;
        else if (B >= 64u && N * H >= 64u) eff = BM_ECON_GPU;
        else eff = BM_ECON_CPU;
    }

    const float *p_a = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)alpha_in.buf).contents + alpha_in.off);
    const float *p_e = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)endow_in.buf).contents + endow_in.off);
    const float *p_s = any_priv ? NULL : (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)sigma_in.buf).contents + sigma_in.off);
    const float *p_pi = (!any_priv && p_init_in.buf != NULL) ? (const float *)((const uint8_t *)((__bridge id<MTLBuffer>)p_init_in.buf).contents + p_init_in.off) : NULL;
    float *p_po = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)p_out.buf).contents + p_out.off);
    float *p_zo = any_priv ? NULL : (float *)((uint8_t *)((__bridge id<MTLBuffer>)z_out.buf).contents + z_out.off);
    float *p_st = (!any_priv && stats_out.buf != NULL) ? (float *)((uint8_t *)((__bridge id<MTLBuffer>)stats_out.buf).contents + stats_out.off) : NULL;

    if (eff == BM_ECON_CPU) {
        return bm_cpu_econ_walras_f32(p_a, p_e, p_s, p_pi, p_po, p_zo, p_st,
                                      params, info);
    }

    uint32_t g_cnt = B;
    uint64_t key = 0ull;
    int is_probe = 0, force_int = 0;
    double init_frac = 0.72;
    if (eff == BM_ECON_HETERO) {
        uint64_t step = cacheline_step_u64((uint64_t)N * 4ull);
        if (stats_out.buf != NULL) step = lcm_u64(step, cacheline_step_u64(12ull));
        key = econ_shape_key(ECONOP_WAL, B, N, H,
                             stats_out.buf != NULL ? 1ull : 0ull);
        double frac = hetero_choose_frac(ctx, ECONOP_WAL, key, init_frac,
                                         &is_probe, &force_int);
        g_cnt = hetero_align_cut(B, frac, step, force_int);
        if (g_cnt == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_econ_walras_f32(p_a, p_e, p_s, p_pi, p_po, p_zo, p_st,
                                        params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK) {
                hetero_record(ctx, ECONOP_WAL, key, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), init_frac, 0);
            }
            return st;
        }
    }

    uint32_t c_cnt = B - g_cnt;
    BmEconScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    st = walras_encode_range(ctx, cb, sc, alpha_in, endow_in, sigma_in,
                             p_init_in, p_out, z_out, stats_out, null_b, params,
                             0u, g_cnt, (info != NULL && any_priv) ? 1 : 0);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    uint64_t wall0 = bm_cpu_now_ns();
    uint64_t sig = ++sc.doneSig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cpu_st = BM_OK;
    uint32_t c_it = 0u;
    double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    double cpu_ns = 0.0;
    int gpu_shadowed = 0;
    if (c_cnt > 0u) {
        uint64_t ct0 = bm_cpu_now_ns();
        cpu_st = bm_econ_cpu_walras_range(
            p_a, p_e, p_s, p_pi, p_po, p_zo, p_st, params, g_cnt, B,
            info != NULL ? &c_it : NULL, info != NULL ? &c_tot : NULL,
            info != NULL ? &c_aux : NULL, info != NULL ? &c_sc : NULL,
            info != NULL ? &c_ss : NULL, info != NULL ? &c_pk : NULL);
        uint64_t ct1 = bm_cpu_now_ns();
        cpu_ns = (double)(ct1 - ct0);
        if (sc.doneEvent.signaledValue >= sig) gpu_shadowed = 1;
    }
    while (sc.doneEvent.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - wall0 > ECON_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    uint64_t wall1 = bm_cpu_now_ns();
    double gpu_ns = 0.0;
    if (info != NULL || (eff == BM_ECON_HETERO && c_cnt > 0u)) {
        double g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
        gpu_ns = (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9
                                       : (double)(wall1 - wall0);
    }
    EconStatHost st_out;
    memcpy(&st_out, sc->_sh[SH_STAT].contents, sizeof st_out);
    int cb_err = (cb.status == MTLCommandBufferStatusError);
    [ctx->pool recycle:sc];
    if (cb_err) return BM_ERR_GPU;

    st = merge_err(flags_to_status(st_out.status_flags), cpu_st);
    if (st != BM_OK) return st;

    if (eff == BM_ECON_HETERO) {
        double g_meas = gpu_shadowed ? gpu_ns : (double)(wall1 - wall0);
        hetero_record(ctx, ECONOP_WAL, key, g_cnt, c_cnt, g_meas, cpu_ns,
                      (double)(wall1 - wall0), init_frac,
                      gpu_shadowed && gpu_ns <= 0.0);
    }
    if (info != NULL) {
        double g_tot = 0.0, g_sc = 0.0, g_ss = 0.0, g_pk = 0.0;
        float g_aux_f = 0.0f;
        memcpy(&g_aux_f, &st_out.aux_bits, sizeof g_aux_f);
        double g_aux = (double)g_aux_f;
        if (any_priv) {
            g_tot = (double)st_out.total_val;
            g_sc = (double)st_out.ssq_sc;
            g_ss = (double)st_out.ssq_ss;
            g_pk = (double)st_out.peak_val;
        } else {
            host_rms_peak_f32(p_po, (size_t)g_cnt * N, &g_tot, &g_sc, &g_ss,
                              &g_pk);
        }
        double sc_m = g_sc, ss_m = g_ss;
        merge_ssq_host(g_sc, g_ss, c_sc, c_ss, &sc_m, &ss_m);
        memset(info, 0, sizeof *info);
        info->gpu_items = g_cnt;
        info->cpu_items = c_cnt;
        info->iters_used =
            st_out.max_iters > c_it ? st_out.max_iters : c_it;
        info->total_value = g_tot + c_tot;
        info->aux_value = g_aux > c_aux ? g_aux : c_aux;
        info->output_rms = sc_m * sqrt(ss_m / ((double)B * (double)N));
        info->output_peak = g_pk > c_pk ? g_pk : c_pk;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}
