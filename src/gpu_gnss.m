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

#include <baremetal/gnss.h>
#include <baremetal/timing.h>

#define GN_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range helpers from src/cpu_gnss.c
GN_HIDDEN uint32_t bm_gnss_pcores(void);
GN_HIDDEN bm_status bm_gnss_cpu_acquire_range(
    const float *iq_in, const uint32_t *prn_ids, float *corr_grid_out,
    float *peak_code_out, float *peak_doppler_out, float *peak_snr_out,
    float *peak_power_out, const bm_gnss_acquire_params *params, uint32_t s0,
    uint32_t s1, double *tot_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out);
GN_HIDDEN bm_status bm_gnss_cpu_track_range(
    const float *iq_in, const uint32_t *prn_ids, const float *init_state,
    float *corr_out, float *disc_out, float *final_state_out,
    const bm_gnss_track_params *params, uint32_t c0, uint32_t c1,
    double *tot_out, double *ssq_sc_out, double *ssq_ss_out, double *peak_out);
GN_HIDDEN bm_status bm_gnss_cpu_ephem_range(
    const float *ephem, const float *t_tx, const float *rx_ecef,
    const float *klob_alpha, const float *klob_beta, const float *meteo,
    float *sat_ecef_out, float *sat_clk_out, float *atmos_out, float *el_az_out,
    const bm_gnss_ephem_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *ssq_sc_out, double *ssq_ss_out, double *peak_out);
GN_HIDDEN bm_status bm_gnss_cpu_pvt_range(
    const float *sat_ecef, const float *pseudorange, const float *pr_lo,
    const float *weights, const float *sat_vel, const float *range_rate,
    const float *init_ecef, float *pos_out, float *delta_out,
    float *geodetic_out, float *dop_out, float *vel_out, float *residual_out,
    const bm_gnss_pvt_params *params, uint32_t b0, uint32_t b1, double *tot_out,
    uint32_t *iters_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out);
GN_HIDDEN bm_status bm_gnss_cpu_lambda_range(
    const float *a_float, const float *q_a, int32_t *a_best_out,
    int32_t *a_second_out, float *dist_out, float *ratio_out,
    int32_t *z_mat_out, float *cond_out, const bm_gnss_lambda_params *params,
    uint32_t b0, uint32_t b1, double *tot_out, uint32_t *nodes_out,
    double *ssq_sc_out, double *ssq_ss_out, double *peak_out);
GN_HIDDEN bm_status bm_gnss_cpu_rtk_range(
    const float *los_ecef, const float *dd_code, const float *dd_phase,
    const float *sat_var, const float *base_ecef, const int32_t *a_fixed_in,
    float *b_float_out, float *b_fixed_out, float *a_float_out,
    int32_t *a_fixed_out, float *q_a_out, float *raim_out,
    uint32_t *fault_idx_out, float *w_test_out,
    const bm_gnss_rtk_params *params, uint32_t b0, uint32_t b1, double *tot_out,
    uint32_t *faults_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out);

#define GN_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define GN_POOL_KEEP 8u
#define GN_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define GN_TG 128u
#define GN_SUM_BYTES ((size_t)BM_GNSS_SUMMARY_WORDS * sizeof(uint32_t))
#define GN_ST_NONFINITE 1u
#define GN_ST_RANGE 2u

#define GN_HETERO_CAL_CALLS 3u
#define GN_HETERO_WINDOW 64u
#define GN_HETERO_ALONE_TICK 32u
#define GN_HETERO_MIN_FRAC 0.05
#define GN_HETERO_MAX_FRAC 0.97
#define GN_HETERO_HYSTERESIS 0.02
#define GN_HETERO_RATE_ALPHA 0.50
#define GN_HETERO_SNAP_RATIO 1.25
#define GN_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_gnss_mode m)
{
    return m >= BM_GNSS_AUTO && m <= BM_GNSS_HETERO;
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

typedef struct gn_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} gn_mtl_range;

static inline int mtl_ranges_overlap(gn_mtl_range a, gn_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const gn_mtl_range *outs, size_t n_outs,
                              const gn_mtl_range *ins, size_t n_ins)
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

static inline uint32_t next_pow2_u32(uint32_t x)
{
    uint32_t p = 1u;
    while (p < x) p <<= 1u;
    return p;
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
    if ((f & GN_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & GN_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static double raim_default_chi2_thresh(uint32_t dof)
{
    const double d = (double)(dof > 0u ? dof : 1u);
    const double z = 4.264890793922825;
    double t = 1.0 - 2.0 / (9.0 * d) + z * sqrt(2.0 / (9.0 * d));
    return d * t * t * t;
}

// Shared host/device structs (layout-verified via _Static_assert)
typedef struct GnSsq {
    float sc;
    float ss;
} GnSsq;

typedef struct GnStatHost {
    uint32_t status_flags;
    uint32_t iters_max;
    uint32_t aux_count;
    float total;
    GnSsq ssq;
    float peak;
    uint32_t count;
} GnStatHost;

_Static_assert(sizeof(GnSsq) == 8u, "GnSsq layout");
_Static_assert(sizeof(GnStatHost) == 32u, "GnStatHost layout");

typedef struct GnAcqP {
    uint32_t s_start, s_end, D, N;
    uint32_t K, M, excl, log2_n;
    uint32_t has_grid, has_pwr, is_pow2, m1;
    float fs_hz, f_start, f_step, code_rate;
} GnAcqP;

typedef struct GnTrackP {
    uint32_t c_start, c_end, T, N;
    uint32_t per_chan_iq, has_disc, has_final, pad0;
    float fs_hz, spacing, k1_dll, k2_dll;
    float k1_pll, k2_pll, pad1, pad2;
} GnTrackP;

typedef struct GnEphemP {
    uint32_t b_start, b_end, S, shared_ep;
    uint32_t has_ka, has_kb, has_meteo, has_elaz;
    float alpha[4];
    float beta[4];
} GnEphemP;

typedef struct GnPvtP {
    uint32_t b_start, b_end, S, max_iters;
    uint32_t loss, has_prlo, has_w, has_init;
    uint32_t has_delta, has_geo, has_dop, has_vel;
    uint32_t has_res, pad0, pad1, pad2;
    float huber_k, tol, pad3, pad4;
} GnPvtP;

typedef struct GnLamP {
    uint32_t b_start, b_end, n, max_nodes;
    uint32_t has_sec, has_rat, has_z, has_cond;
    uint32_t skip_val, pad0, pad1, pad2;
} GnLamP;

typedef struct GnRtkP {
    uint32_t b_start, b_end, S, E;
    uint32_t static_los, has_svar, has_base, has_afix_in;
    uint32_t has_aflt_out, has_afix_out, has_qa_out, has_fidx;
    uint32_t has_wtest, pad0, pad1, pad2;
    float lam, inv_var_p, inv_var_phi, chi2_th;
    float pbias, pad3, pad4, pad5;
} GnRtkP;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal Shading Language Source (MTLMathModeSafe)
// Part 1: Double-Float, Safe Math, Summary, Gold Codes, Geodetic & Pillar 1
// ---------------------------------------------------------------------------

static NSString *gn_metal_source_part1(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint ST_NONFINITE = 1u;\n"
        "constant uint ST_RANGE = 2u;\n"
        "constant uint CA_LEN = 1023u;\n"
        "constant uint NO_FAULT = 0xFFFFFFFFu;\n"
        "constant float PI_F = 3.14159265358979323846f;\n"
        "constant float TWO_PI_F = 6.28318530717958647692f;\n"
        "constant float PI_HI = 3.14159274101257324219f;\n"
        "constant float PI_LO = -8.74227765734758577309e-8f;\n"
        "constant float TWO_PI_HI = 6.28318548202514648438f;\n"
        "constant float TWO_PI_LO = -1.74845553146951715462e-7f;\n"
        "constant float C_LIGHT_HI = 299792448.0f;\n"
        "constant float C_LIGHT_LO = 10.0f;\n"
        "constant float MU_HI = 3.98600496373760e14f;\n"
        "constant float MU_LO = 3.62624000000000e6f;\n"
        "constant float OMEGA_E_HI = 7.2921151467e-5f;\n"
        "constant float OMEGA_E_LO = -1.694890e-12f;\n"
        "constant float F_REL_F = -4.442807633e-10f;\n"
        "constant float WGS84_A_F = 6378137.0f;\n"
        "constant float WGS84_B_HI = 6356752.5f;\n"
        "constant float WGS84_B_LO = -0.185759656f;\n"
        "constant float WGS84_E2_HI = 6.69437991455197e-3f;\n"
        "constant float WGS84_E2_LO = 7.558934e-11f;\n"
        "constant float WGS84_EP2_HI = 6.73949678242207e-3f;\n"
        "constant float WGS84_EP2_LO = -3.997717e-11f;\n"
        "\n"
        "constant uchar2 CA_TAPS[32] = {\n"
        "    {2,6},  {3,7},  {4,8},  {5,9},  {1,9},  {2,10}, {1,8},  {2,9},\n"
        "    {3,10}, {2,3},  {3,4},  {5,6},  {6,7},  {7,8},  {8,9},  {9,10},\n"
        "    {1,4},  {2,5},  {3,6},  {4,7},  {5,8},  {6,9},  {1,3},  {4,6},\n"
        "    {5,7},  {6,8},  {7,9},  {8,10}, {1,6},  {2,7},  {3,8},  {4,9}\n"
        "};\n"
        "\n"
        "struct GnSsq { float sc; float ss; };\n"
        "struct GnStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint iters_max;\n"
        "    atomic_uint aux_count;\n"
        "    float total;\n"
        "    GnSsq ssq;\n"
        "    float peak;\n"
        "    uint count;\n"
        "};\n"
        "struct GnAcqP {\n"
        "    uint s_start, s_end, D, N;\n"
        "    uint K, M, excl, log2_n;\n"
        "    uint has_grid, has_pwr, is_pow2, m1;\n"
        "    float fs_hz, f_start, f_step, code_rate;\n"
        "};\n"
        "struct GnTrackP {\n"
        "    uint c_start, c_end, T, N;\n"
        "    uint per_chan_iq, has_disc, has_final, pad0;\n"
        "    float fs_hz, spacing, k1_dll, k2_dll;\n"
        "    float k1_pll, k2_pll, pad1, pad2;\n"
        "};\n"
        "struct GnEphemP {\n"
        "    uint b_start, b_end, S, shared_ep;\n"
        "    uint has_ka, has_kb, has_meteo, has_elaz;\n"
        "    float alpha[4];\n"
        "    float beta[4];\n"
        "};\n"
        "struct GnPvtP {\n"
        "    uint b_start, b_end, S, max_iters;\n"
        "    uint loss, has_prlo, has_w, has_init;\n"
        "    uint has_delta, has_geo, has_dop, has_vel;\n"
        "    uint has_res, pad0, pad1, pad2;\n"
        "    float huber_k, tol, pad3, pad4;\n"
        "};\n"
        "struct GnLamP {\n"
        "    uint b_start, b_end, n, max_nodes;\n"
        "    uint has_sec, has_rat, has_z, has_cond;\n"
        "    uint skip_val, pad0, pad1, pad2;\n"
        "};\n"
        "struct GnRtkP {\n"
        "    uint b_start, b_end, S, E;\n"
        "    uint static_los, has_svar, has_base, has_afix_in;\n"
        "    uint has_aflt_out, has_afix_out, has_qa_out, has_fidx;\n"
        "    uint has_wtest, pad0, pad1, pad2;\n"
        "    float lam, inv_var_p, inv_var_phi, chi2_th;\n"
        "    float pbias, pad3, pad4, pad5;\n"
        "};\n"
        "\n"
        "static inline void set_st(device GnStat *st, uint bits) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bits, memory_order_relaxed);\n"
        "}\n"
        "static inline void max_it(device GnStat *st, uint v) {\n"
        "    atomic_fetch_max_explicit(&st->iters_max, v, memory_order_relaxed);\n"
        "}\n"
        "static inline void add_aux(device GnStat *st, uint v) {\n"
        "    atomic_fetch_add_explicit(&st->aux_count, v, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// Double-float (hi + lo, ~48-bit mantissa) arithmetic under MTLMathModeSafe.\n"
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
        "static inline df2 df_mul_f(df2 a, float b) {\n"
        "    df2 p = df_two_prod(a.hi, b);\n"
        "    p.lo += a.lo * b;\n"
        "    return df_quick_sum(p.hi, p.lo);\n"
        "}\n"
        "static inline df2 df_div(df2 a, df2 b) {\n"
        "    float q1 = a.hi / b.hi;\n"
        "    df2 r = df_sub(a, df_mul_f(b, q1));\n"
        "    float q2 = r.hi / b.hi;\n"
        "    r = df_sub(r, df_mul_f(b, q2));\n"
        "    float q3 = r.hi / b.hi;\n"
        "    df2 s = df_quick_sum(q1, q2);\n"
        "    return df_add(s, df_make(q3));\n"
        "}\n"
        "static inline df2 df_sqrt(df2 a) {\n"
        "    if (a.hi <= 0.0f) return df2{0.0f, 0.0f};\n"
        "    float x = sqrt(a.hi);\n"
        "    df2 x2 = df_two_prod(x, x);\n"
        "    df2 diff = df_sub(a, x2);\n"
        "    float dx = diff.hi / (2.0f * x);\n"
        "    return df_quick_sum(x, dx);\n"
        "}\n"
        "static inline df2 df_rem_2pi(df2 a) {\n"
        "    float q = rint(a.hi / TWO_PI_F);\n"
        "    df2 r = df_sub(a, df_mul_f(df2{TWO_PI_HI, TWO_PI_LO}, q));\n"
        "    if (r.hi > PI_F) r = df_sub(r, df2{TWO_PI_HI, TWO_PI_LO});\n"
        "    if (r.hi < -PI_F) r = df_add(r, df2{TWO_PI_HI, TWO_PI_LO});\n"
        "    return r;\n"
        "}\n"
        "static inline void df_sincos(df2 a, thread float &s, thread float &c) {\n"
        "    df2 r = df_rem_2pi(a);\n"
        "    float s0 = sin(r.hi), c0 = cos(r.hi);\n"
        "    s = fma(r.lo, c0, s0);\n"
        "    c = fma(-r.lo, s0, c0);\n"
        "}\n"
        "\n"
        "// G16 FTZ-safe & overflow-safe norms (direct / m, never 1/m).\n"
        "static inline float hypot2_safe(float a, float b) {\n"
        "    float ma = fabs(a), mb = fabs(b);\n"
        "    float m = (ma > mb) ? ma : mb;\n"
        "    if (m == 0.0f) return 0.0f;\n"
        "    float ra = a / m, rb = b / m;\n"
        "    return m * sqrt(ra * ra + rb * rb);\n"
        "}\n"
        "static inline float norm3_safe(float x, float y, float z) {\n"
        "    float mx = fabs(x), my = fabs(y), mz = fabs(z);\n"
        "    float m = (mx > my) ? mx : my;\n"
        "    m = (mz > m) ? mz : m;\n"
        "    if (m == 0.0f) return 0.0f;\n"
        "    float rx = x / m, ry = y / m, rz = z / m;\n"
        "    return m * sqrt(rx * rx + ry * ry + rz * rz);\n"
        "}\n"
        "\n"
        "// Scaled sum-of-squares (direct / sc, overflow-free & FTZ-free).\n"
        "static inline GnSsq ssq_add(GnSsq s, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (!isfinite(ax) || ax == 0.0f) return s;\n"
        "    if (s.sc < ax) {\n"
        "        float r = s.sc / ax;\n"
        "        return GnSsq{ax, fma(s.ss, r * r, 1.0f)};\n"
        "    }\n"
        "    float r = ax / s.sc;\n"
        "    return GnSsq{s.sc, fma(r, r, s.ss)};\n"
        "}\n"
        "static inline GnSsq ssq_merge(GnSsq a, GnSsq b) {\n"
        "    if (b.sc == 0.0f) return a;\n"
        "    if (a.sc == 0.0f) return b;\n"
        "    if (a.sc >= b.sc) {\n"
        "        float r = b.sc / a.sc;\n"
        "        return GnSsq{a.sc, fma(b.ss, r * r, a.ss)};\n"
        "    }\n"
        "    float r = a.sc / b.sc;\n"
        "    return GnSsq{b.sc, fma(a.ss, r * r, b.ss)};\n"
        "}\n"
        "\n"
        "// Generate packed 1023-bit IS-GPS-200N C/A Gold code into 32 uint words.\n"
        "static inline void gn_gen_ca_bits(uint prn, threadgroup uint *bits) {\n"
        "    uchar2 tp = CA_TAPS[prn - 1u];\n"
        "    uint s1 = uint(tp.x) - 1u, s2 = uint(tp.y) - 1u;\n"
        "    uint g1 = 0x3FFu, g2 = 0x3FFu;\n"
        "    for (uint w = 0u; w < 32u; w++) bits[w] = 0u;\n"
        "    for (uint k = 0u; k < CA_LEN; k++) {\n"
        "        uint b1 = (g1 >> 9u) & 1u;\n"
        "        uint b2 = ((g2 >> s1) ^ (g2 >> s2)) & 1u;\n"
        "        uint chip = b1 ^ b2;\n"
        "        if (chip != 0u) bits[k >> 5u] |= (1u << (k & 31u));\n"
        "        uint fb1 = ((g1 >> 2u) ^ (g1 >> 9u)) & 1u;\n"
        "        g1 = ((g1 << 1u) | fb1) & 0x3FFu;\n"
        "        uint fb2 = ((g2 >> 1u) ^ (g2 >> 2u) ^ (g2 >> 5u) ^ (g2 >> 7u) ^\n"
        "                    (g2 >> 8u) ^ (g2 >> 9u)) & 1u;\n"
        "        g2 = ((g2 << 1u) | fb2) & 0x3FFu;\n"
        "    }\n"
        "}\n"
        "static inline float gn_ca_bpsk(const threadgroup uint *bits, uint idx) {\n"
        "    return ((bits[idx >> 5u] >> (idx & 31u)) & 1u) != 0u ? -1.0f : 1.0f;\n"
        "}\n"
        "\n"
        "// Exact WGS84 ECEF -> geodetic (lat, lon, h) in df2 with pole-safe height.\n"
        "static inline void ecef_to_geodetic_df2(df2 x, df2 y, df2 z,\n"
        "                                        thread float &lat_o,\n"
        "                                        thread float &lon_o,\n"
        "                                        thread float &h_o) {\n"
        "    float mx = max(fabs(x.hi), fabs(y.hi));\n"
        "    float p_hi = hypot2_safe(x.hi, y.hi);\n"
        "    float lon = (p_hi > 0.0f) ? atan2(y.hi, x.hi) : 0.0f;\n"
        "    if (p_hi == 0.0f || p_hi < 1e-10f * fabs(z.hi)) {\n"
        "        lat_o = (z.hi >= 0.0f) ? (0.5f * PI_F) : (-0.5f * PI_F);\n"
        "        lon_o = lon;\n"
        "        df2 az = (z.hi >= 0.0f) ? z : df2{-z.hi, -z.lo};\n"
        "        h_o = df_sub(az, df2{WGS84_B_HI, WGS84_B_LO}).hi;\n"
        "        return;\n"
        "    }\n"
        "    df2 sx = (mx > 0.0f) ? df_div(x, df_make(mx)) : df_make(0.0f);\n"
        "    df2 sy = (mx > 0.0f) ? df_div(y, df_make(mx)) : df_make(0.0f);\n"
        "    df2 p = df_mul_f(df_sqrt(df_add(df_mul(sx, sx), df_mul(sy, sy))), mx);\n"
        "    float th = atan2(z.hi, (WGS84_B_HI / WGS84_A_F) * p.hi);\n"
        "    float sth = sin(th), cth = cos(th);\n"
        "    float lat = atan2(z.hi + WGS84_EP2_HI * WGS84_B_HI * sth * sth * sth,\n"
        "                      p.hi - WGS84_E2_HI * WGS84_A_F * cth * cth * cth);\n"
        "    for (int it = 0; it < 3; it++) {\n"
        "        float sl = sin(lat);\n"
        "        float w = sqrt(max(1e-12f, 1.0f - WGS84_E2_HI * sl * sl));\n"
        "        float N = WGS84_A_F / w;\n"
        "        lat = atan2(z.hi + N * WGS84_E2_HI * sl, p.hi);\n"
        "    }\n"
        "    float sl = sin(lat), cl = cos(lat);\n"
        "    df2 e2 = df2{WGS84_E2_HI, WGS84_E2_LO};\n"
        "    df2 sl2 = df_two_prod(sl, sl);\n"
        "    df2 w = df_sqrt(df_sub(df_make(1.0f), df_mul(e2, sl2)));\n"
        "    df2 h = df_sub(df_add(df_mul_f(p, cl), df_mul_f(z, sl)),\n"
        "                   df_mul_f(w, WGS84_A_F));\n"
        "    lat_o = lat;\n"
        "    lon_o = lon;\n"
        "    h_o = h.hi;\n"
        "}\n"
        "static inline void enu_rot_f(float lat, float lon, thread float R[9]) {\n"
        "    float sl = sin(lat), cl = cos(lat);\n"
        "    float so = sin(lon), co = cos(lon);\n"
        "    R[0] = -so;      R[1] = co;       R[2] = 0.0f;\n"
        "    R[3] = -sl * co; R[4] = -sl * so; R[5] = cl;\n"
        "    R[6] = cl * co;  R[7] = cl * so;  R[8] = sl;\n"
        "}\n"
        "\n"
        "// Common grid-stride u32 zeroing kernel (works at off=4).\n"
        "kernel void gn_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                        constant uint &count [[buffer(1)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint gsz [[threads_per_grid]]) {\n"
        "    for (uint i = gid; i < count; i += gsz) buf[i] = 0u;\n"
        "}\n"
        "\n"
        "// Common 1-TG summary kernel (checks status BEFORE reading values).\n"
        "kernel void gn_summary_f32(device const float *vals [[buffer(0)]],\n"
        "                           device GnStat *st [[buffer(1)]],\n"
        "                           device uint *sum_out [[buffer(2)]],\n"
        "                           constant uint4 &cfg [[buffer(3)]],\n"
        "                           uint tid [[thread_position_in_threadgroup]]) {\n"
        "    uint start = cfg.x, cnt = cfg.y, stride = cfg.z, has_sum = cfg.w;\n"
        "    uint flags = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float tot = 0.0f, pk = 0.0f;\n"
        "    GnSsq sq = GnSsq{0.0f, 0.0f};\n"
        "    if (flags == 0u) {\n"
        "        for (uint i = tid; i < cnt; i += 256u) {\n"
        "            float v = 0.0f;\n"
        "            if (stride == 1u) {\n"
        "                v = vals[start + i];\n"
        "            } else if (stride == 2u) {\n"
        "                float a = vals[(start + i) * 2u];\n"
        "                float b = vals[(start + i) * 2u + 1u];\n"
        "                v = a + b;\n"
        "            } else if (stride == 3u) {\n"
        "                float a = vals[(start + i) * 3u];\n"
        "                float b = vals[(start + i) * 3u + 1u];\n"
        "                float c = vals[(start + i) * 3u + 2u];\n"
        "                v = norm3_safe(a, b, c);\n"
        "            } else if (stride == 4u) {\n"
        "                float a = vals[(start + i) * 4u];\n"
        "                float b = vals[(start + i) * 4u + 1u];\n"
        "                float c = vals[(start + i) * 4u + 2u];\n"
        "                v = norm3_safe(a, b, c);\n"
        "            } else if (stride == 5u) {\n"
        "                v = vals[(start + i) * 2u];\n"
        "            } else if (stride == 6u) {\n"
        "                float ip = vals[(start + i) * 6u + 2u];\n"
        "                float qp = vals[(start + i) * 6u + 3u];\n"
        "                v = hypot2_safe(ip, qp);\n"
        "            }\n"
        "            if (isfinite(v)) {\n"
        "                tot += v;\n"
        "                sq = ssq_add(sq, v);\n"
        "                float av = fabs(v);\n"
        "                if (av > pk) pk = av;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float s_tot[256], s_pk[256], s_sc[256], s_ss[256];\n"
        "    s_tot[tid] = tot; s_pk[tid] = pk; s_sc[tid] = sq.sc; s_ss[tid] = sq.ss;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            s_tot[tid] += s_tot[tid + off];\n"
        "            if (s_pk[tid + off] > s_pk[tid]) s_pk[tid] = s_pk[tid + off];\n"
        "            GnSsq m = ssq_merge(GnSsq{s_sc[tid], s_ss[tid]},\n"
        "                                GnSsq{s_sc[tid + off], s_ss[tid + off]});\n"
        "            s_sc[tid] = m.sc; s_ss[tid] = m.ss;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float rms = (cnt > 0u && s_sc[0] > 0.0f)\n"
        "                        ? (s_sc[0] * sqrt(s_ss[0] / float(cnt)))\n"
        "                        : 0.0f;\n"
        "        st->total = s_tot[0];\n"
        "        st->ssq = GnSsq{s_sc[0], s_ss[0]};\n"
        "        st->peak = s_pk[0];\n"
        "        st->count = cnt;\n"
        "        if (has_sum != 0u) {\n"
        "            float st_code = (flags & ST_NONFINITE) != 0u ? 1.0f\n"
        "                          : ((flags & ST_RANGE) != 0u ? 2.0f : 0.0f);\n"
        "            sum_out[0] = as_type<uint>(s_tot[0]);\n"
        "            sum_out[1] = as_type<uint>(rms);\n"
        "            sum_out[2] = as_type<uint>(s_pk[0]);\n"
        "            sum_out[3] = as_type<uint>(st_code);\n"
        "            sum_out[4] = cnt;\n"
        "            sum_out[5] = flags;\n"
        "            sum_out[6] = atomic_load_explicit(&st->iters_max, memory_order_relaxed);\n"
        "            sum_out[7] = atomic_load_explicit(&st->aux_count, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 1: Exact Gold-Code PRN & 2D PCPS FFT Acquisition\n"
        "// -------------------------------------------------------------------\n"
        "kernel void gn_acq_val(device const float *iq [[buffer(0)]],\n"
        "                       device const uint *prns [[buffer(1)]],\n"
        "                       device GnStat *st [[buffer(2)]],\n"
        "                       constant GnAcqP &p [[buffer(3)]],\n"
        "                       uint gid [[thread_position_in_grid]],\n"
        "                       uint gsz [[threads_per_grid]]) {\n"
        "    uint iq_n = p.K * p.N * 2u;\n"
        "    uint loc = 0u;\n"
        "    for (uint i = gid; i < iq_n; i += gsz) {\n"
        "        if (!isfinite(iq[i])) { loc |= ST_NONFINITE; break; }\n"
        "    }\n"
        "    for (uint s = p.s_start + gid; s < p.s_end; s += gsz) {\n"
        "        uint id = prns[s];\n"
        "        if (id < 1u || id > 32u) loc |= ST_RANGE;\n"
        "    }\n"
        "    if (loc != 0u) set_st(st, loc);\n"
        "}\n"
        "\n"
        "// In-SRAM power-of-2 complex FFT helpers (Radix-2 general + Stockham Radix-8/16).\n"
        "static inline float2 cmul_f2(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "static inline void dft4_f2(thread float2 &a0, thread float2 &a1,\n"
        "                           thread float2 &a2, thread float2 &a3, float sgn) {\n"
        "    float2 t0 = a0 + a2, t1 = a0 - a2;\n"
        "    float2 t2 = a1 + a3, t3 = a1 - a3;\n"
        "    float2 jt3 = float2(-sgn * t3.y, sgn * t3.x);\n"
        "    a0 = t0 + t2; a2 = t0 - t2;\n"
        "    a1 = t1 + jt3; a3 = t1 - jt3;\n"
        "}\n"
        "static inline void dft8_f2(thread float2 x[8], float sgn) {\n"
        "    float2 e0 = x[0], e1 = x[2], e2 = x[4], e3 = x[6];\n"
        "    float2 o0 = x[1], o1 = x[3], o2 = x[5], o3 = x[7];\n"
        "    dft4_f2(e0, e1, e2, e3, sgn);\n"
        "    dft4_f2(o0, o1, o2, o3, sgn);\n"
        "    const float c = 0.7071067811865475f;\n"
        "    o1 = float2(c * (o1.x - sgn * o1.y), c * (sgn * o1.x + o1.y));\n"
        "    o2 = float2(-sgn * o2.y, sgn * o2.x);\n"
        "    o3 = float2(c * (-o3.x - sgn * o3.y), c * (sgn * o3.x - o3.y));\n"
        "    x[0] = e0 + o0; x[4] = e0 - o0;\n"
        "    x[1] = e1 + o1; x[5] = e1 - o1;\n"
        "    x[2] = e2 + o2; x[6] = e2 - o2;\n"
        "    x[3] = e3 + o3; x[7] = e3 - o3;\n"
        "}\n"
        "static inline void dft16_f2(thread float2 x[16], float sgn) {\n"
        "    float2 e[8] = {x[0], x[2], x[4], x[6], x[8], x[10], x[12], x[14]};\n"
        "    float2 o[8] = {x[1], x[3], x[5], x[7], x[9], x[11], x[13], x[15]};\n"
        "    dft8_f2(e, sgn);\n"
        "    dft8_f2(o, sgn);\n"
        "    const float c1 = 0.9238795325112867f, s1 = 0.3826834323650898f;\n"
        "    const float c2 = 0.7071067811865475f;\n"
        "    o[1] = cmul_f2(o[1], float2(c1, sgn * s1));\n"
        "    o[2] = cmul_f2(o[2], float2(c2, sgn * c2));\n"
        "    o[3] = cmul_f2(o[3], float2(s1, sgn * c1));\n"
        "    o[4] = float2(-sgn * o[4].y, sgn * o[4].x);\n"
        "    o[5] = cmul_f2(o[5], float2(-s1, sgn * c1));\n"
        "    o[6] = cmul_f2(o[6], float2(-c2, sgn * c2));\n"
        "    o[7] = cmul_f2(o[7], float2(-c1, sgn * s1));\n"
        "    for (uint k = 0u; k < 8u; k++) {\n"
        "        x[k] = e[k] + o[k];\n"
        "        x[k + 8u] = e[k] - o[k];\n"
        "    }\n"
        "}\n"
        "static inline void apply_tw8(thread float2 x[8], float ang1) {\n"
        "    float co; float si = sincos(ang1, co);\n"
        "    float2 w1 = float2(co, si);\n"
        "    float2 w2 = cmul_f2(w1, w1);\n"
        "    float2 w3 = cmul_f2(w2, w1);\n"
        "    float2 w4 = cmul_f2(w2, w2);\n"
        "    float2 w5 = cmul_f2(w4, w1);\n"
        "    float2 w6 = cmul_f2(w4, w2);\n"
        "    float2 w7 = cmul_f2(w4, w3);\n"
        "    x[1] = cmul_f2(x[1], w1); x[2] = cmul_f2(x[2], w2);\n"
        "    x[3] = cmul_f2(x[3], w3); x[4] = cmul_f2(x[4], w4);\n"
        "    x[5] = cmul_f2(x[5], w5); x[6] = cmul_f2(x[6], w6);\n"
        "    x[7] = cmul_f2(x[7], w7);\n"
        "}\n"
        "static inline void sram_fft_c32(threadgroup float2 *sm, uint N,\n"
        "                                uint log2_n, float dir_sgn,\n"
        "                                uint tid, uint tg_sz) {\n"
        "    uint half_n = N >> 1u;\n"
        "    for (uint s = 0u; s < log2_n; s++) {\n"
        "        uint half_len = 1u << s;\n"
        "        uint step = half_len << 1u;\n"
        "        float inv_step = 1.0f / float(step);\n"
        "        for (uint bf = tid; bf < half_n; bf += tg_sz) {\n"
        "            uint grp = bf >> s;\n"
        "            uint k = bf & (half_len - 1u);\n"
        "            uint i0 = grp * step + k;\n"
        "            uint i1 = i0 + half_len;\n"
        "            float ang = dir_sgn * TWO_PI_F * float(k) * inv_step;\n"
        "            float wr; float wi = sincos(ang, wr);\n"
        "            float2 a = sm[i0], b = sm[i1];\n"
        "            float2 t = float2(fma(b.x, wr, -b.y * wi), fma(b.x, wi, b.y * wr));\n"
        "            sm[i0] = a + t; sm[i1] = a - t;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "// Stockham Radix-8/8/8/4 in-SRAM FFT for N == 2048 (TG = 256, 8 elems/thread).\n"
        "// Entry: v[p] holds x[p * 256 + tid]. Exit: v[g*4 + r] holds X[r * 512 + tid + g * 256].\n"
        "static inline void stockham_2k(thread float2 v[8], threadgroup float2 *sm,\n"
        "                               float sgn, uint tid) {\n"
        "    // Pass 0: R=8, m=1, no twiddles\n"
        "    dft8_f2(v, sgn);\n"
        "    for (uint r = 0u; r < 8u; r++) sm[tid * 8u + r] = v[r];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Pass 1: R=8, m=8\n"
        "    { uint j = tid & 7u, k = tid >> 3u;\n"
        "      for (uint p = 0u; p < 8u; p++) v[p] = sm[p * 256u + tid];\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "      if (j != 0u) apply_tw8(v, sgn * (TWO_PI_F / 64.0f) * float(j));\n"
        "      dft8_f2(v, sgn);\n"
        "      for (uint r = 0u; r < 8u; r++) sm[k * 64u + r * 8u + j] = v[r];\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
        "    // Pass 2: R=8, m=64\n"
        "    { uint j = tid & 63u, k = tid >> 6u;\n"
        "      for (uint p = 0u; p < 8u; p++) v[p] = sm[p * 256u + tid];\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "      if (j != 0u) apply_tw8(v, sgn * (TWO_PI_F / 512.0f) * float(j));\n"
        "      dft8_f2(v, sgn);\n"
        "      for (uint r = 0u; r < 8u; r++) sm[k * 512u + r * 64u + j] = v[r];\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
        "    // Pass 3: R=4, m=512 (2 groups t = tid, tid + 256)\n"
        "    for (uint g = 0u; g < 2u; g++) {\n"
        "        uint t = tid + g * 256u;\n"
        "        float2 a0 = sm[t], a1 = sm[512u + t], a2 = sm[1024u + t], a3 = sm[1536u + t];\n"
        "        float co; float si = sincos(sgn * (TWO_PI_F / 2048.0f) * float(t), co);\n"
        "        float2 w1 = float2(co, si), w2 = cmul_f2(w1, w1), w3 = cmul_f2(w2, w1);\n"
        "        a1 = cmul_f2(a1, w1); a2 = cmul_f2(a2, w2); a3 = cmul_f2(a3, w3);\n"
        "        dft4_f2(a0, a1, a2, a3, sgn);\n"
        "        v[g * 4u + 0u] = a0; v[g * 4u + 1u] = a1;\n"
        "        v[g * 4u + 2u] = a2; v[g * 4u + 3u] = a3;\n"
        "    }\n"
        "}\n"
        "// Stockham Radix-8^4 in-SRAM FFT for N == 4096 (TG = 512, 8 elems/thread).\n"
        "// Entry: v[p] holds x[p * 512 + tid]. Exit: v[r] holds X[r * 512 + tid].\n"
        "static inline void stockham_4k(thread float2 v[8], threadgroup float2 *sm,\n"
        "                               float sgn, uint tid) {\n"
        "    dft8_f2(v, sgn);\n"
        "    for (uint r = 0u; r < 8u; r++) sm[tid * 8u + r] = v[r];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    { uint j = tid & 7u, k = tid >> 3u;\n"
        "      for (uint p = 0u; p < 8u; p++) v[p] = sm[p * 512u + tid];\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "      if (j != 0u) apply_tw8(v, sgn * (TWO_PI_F / 64.0f) * float(j));\n"
        "      dft8_f2(v, sgn);\n"
        "      for (uint r = 0u; r < 8u; r++) sm[k * 64u + r * 8u + j] = v[r];\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
        "    { uint j = tid & 63u, k = tid >> 6u;\n"
        "      for (uint p = 0u; p < 8u; p++) v[p] = sm[p * 512u + tid];\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "      if (j != 0u) apply_tw8(v, sgn * (TWO_PI_F / 512.0f) * float(j));\n"
        "      dft8_f2(v, sgn);\n"
        "      for (uint r = 0u; r < 8u; r++) sm[k * 512u + r * 64u + j] = v[r];\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
        "    { for (uint p = 0u; p < 8u; p++) v[p] = sm[p * 512u + tid];\n"
        "      if (tid != 0u) apply_tw8(v, sgn * (TWO_PI_F / 4096.0f) * float(tid));\n"
        "      dft8_f2(v, sgn); }\n"
        "}\n"
        "// Stockham Radix-16/8/8/8 split-SRAM FFT for N == 8192 (TG = 512, 32 KiB float sm[8192]).\n"
        "// Entry: v[p] holds x[p * 512 + tid]. Exit: v[g*8 + r] holds X[r * 1024 + tid + g * 512].\n"
        "static inline void stockham_8k(thread float2 v[16], threadgroup float *sm,\n"
        "                               float sgn, uint tid) {\n"
        "    // Pass 0: R=16, m=1, no twiddles\n"
        "    dft16_f2(v, sgn);\n"
        "    // Exchange Pass 0 -> Pass 1 (R=8, m=16, 2 groups t = tid, tid+512)\n"
        "    for (uint r = 0u; r < 16u; r++) sm[tid * 16u + r] = v[r].x;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float rx0[8], rx1[8];\n"
        "    for (uint p = 0u; p < 8u; p++) { rx0[p] = sm[p * 1024u + tid]; rx1[p] = sm[p * 1024u + tid + 512u]; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint r = 0u; r < 16u; r++) sm[tid * 16u + r] = v[r].y;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 g0[8], g1[8];\n"
        "    for (uint p = 0u; p < 8u; p++) {\n"
        "        g0[p] = float2(rx0[p], sm[p * 1024u + tid]);\n"
        "        g1[p] = float2(rx1[p], sm[p * 1024u + tid + 512u]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Pass 1: R=8, m=16\n"
        "    { uint j0 = tid & 15u, k0 = tid >> 4u;\n"
        "      uint t1 = tid + 512u, j1 = t1 & 15u, k1 = t1 >> 4u;\n"
        "      if (j0 != 0u) apply_tw8(g0, sgn * (TWO_PI_F / 128.0f) * float(j0));\n"
        "      if (j1 != 0u) apply_tw8(g1, sgn * (TWO_PI_F / 128.0f) * float(j1));\n"
        "      dft8_f2(g0, sgn); dft8_f2(g1, sgn);\n"
        "      for (uint r = 0u; r < 8u; r++) { sm[k0 * 128u + r * 16u + j0] = g0[r].x; sm[k1 * 128u + r * 16u + j1] = g1[r].x; }\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "      for (uint p = 0u; p < 8u; p++) { rx0[p] = sm[p * 1024u + tid]; rx1[p] = sm[p * 1024u + tid + 512u]; }\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "      for (uint r = 0u; r < 8u; r++) { sm[k0 * 128u + r * 16u + j0] = g0[r].y; sm[k1 * 128u + r * 16u + j1] = g1[r].y; }\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "      for (uint p = 0u; p < 8u; p++) {\n"
        "          g0[p] = float2(rx0[p], sm[p * 1024u + tid]);\n"
        "          g1[p] = float2(rx1[p], sm[p * 1024u + tid + 512u]);\n"
        "      }\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
        "    // Pass 2: R=8, m=128\n"
        "    { uint j0 = tid & 127u, k0 = tid >> 7u;\n"
        "      uint t1 = tid + 512u, j1 = t1 & 127u, k1 = t1 >> 7u;\n"
        "      if (j0 != 0u) apply_tw8(g0, sgn * (TWO_PI_F / 1024.0f) * float(j0));\n"
        "      if (j1 != 0u) apply_tw8(g1, sgn * (TWO_PI_F / 1024.0f) * float(j1));\n"
        "      dft8_f2(g0, sgn); dft8_f2(g1, sgn);\n"
        "      for (uint r = 0u; r < 8u; r++) { sm[k0 * 1024u + r * 128u + j0] = g0[r].x; sm[k1 * 1024u + r * 128u + j1] = g1[r].x; }\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "      for (uint p = 0u; p < 8u; p++) { rx0[p] = sm[p * 1024u + tid]; rx1[p] = sm[p * 1024u + tid + 512u]; }\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "      for (uint r = 0u; r < 8u; r++) { sm[k0 * 1024u + r * 128u + j0] = g0[r].y; sm[k1 * 1024u + r * 128u + j1] = g1[r].y; }\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "      for (uint p = 0u; p < 8u; p++) {\n"
        "          g0[p] = float2(rx0[p], sm[p * 1024u + tid]);\n"
        "          g1[p] = float2(rx1[p], sm[p * 1024u + tid + 512u]);\n"
        "      }\n"
        "      threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
        "    // Pass 3: R=8, m=1024\n"
        "    if (tid != 0u) apply_tw8(g0, sgn * (TWO_PI_F / 8192.0f) * float(tid));\n"
        "    apply_tw8(g1, sgn * (TWO_PI_F / 8192.0f) * float(tid + 512u));\n"
        "    dft8_f2(g0, sgn); dft8_f2(g1, sgn);\n"
        "    for (uint r = 0u; r < 8u; r++) { v[r] = g0[r]; v[8u + r] = g1[r]; }\n"
        "}\n"
        "\n"
        "static inline uint bitrev_u32(uint x, uint bits) {\n"
        "    return reverse_bits(x) >> (32u - bits);\n"
        "}\n"
        "\n"
        "// N <= 2048 (16 KiB SRAM): PRN FFT, IQ FFT, and Corr IFFT.\n"
        "kernel void gn_acq_prn_2k(device const uint *prns [[buffer(0)]],\n"
        "                          device float2 *r_conj [[buffer(1)]],\n"
        "                          device GnStat *st [[buffer(2)]],\n"
        "                          constant GnAcqP &p [[buffer(3)]],\n"
        "                          uint tgid [[threadgroup_position_in_grid]],\n"
        "                          uint tid [[thread_position_in_threadgroup]],\n"
        "                          uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint s = p.s_start + tgid;\n"
        "    if (s >= p.s_end) return;\n"
        "    threadgroup uint ca_bits[32];\n"
        "    threadgroup float2 sm[2048];\n"
        "    if (tid == 0u) gn_gen_ca_bits(prns[s], ca_bits);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    df2 cstep = df_div(df_make(p.code_rate), df_make(p.fs_hz));\n"
        "    if (!isfinite(cstep.hi)) { if (tid == 0u) set_st(st, ST_RANGE); return; }\n"
        "    device float2 *dst = r_conj + ulong(tgid) * p.N;\n"
        "    if (p.N == 2048u && tg_sz == 256u) {\n"
        "        float2 v[8];\n"
        "        for (uint q = 0u; q < 8u; q++) {\n"
        "            uint n = q * 256u + tid;\n"
        "            df2 ph = df_mul_f(cstep, float(n));\n"
        "            float fm = fmod(floor(ph.hi + ph.lo), float(CA_LEN));\n"
        "            uint cidx = (isfinite(fm) && fm >= 0.0f && fm < float(CA_LEN)) ? uint(fm) : 0u;\n"
        "            v[q] = float2(gn_ca_bpsk(ca_bits, cidx), 0.0f);\n"
        "        }\n"
        "        stockham_2k(v, sm, -1.0f, tid);\n"
        "        for (uint g = 0u; g < 2u; g++) {\n"
        "            uint t = tid + g * 256u;\n"
        "            for (uint r = 0u; r < 4u; r++) {\n"
        "                float2 w = v[g * 4u + r];\n"
        "                dst[r * 512u + t] = float2(w.x, -w.y);\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    for (uint n = tid; n < p.N; n += tg_sz) {\n"
        "        df2 ph = df_mul_f(cstep, float(n));\n"
        "        float fm = fmod(floor(ph.hi + ph.lo), float(CA_LEN));\n"
        "        uint cidx = (isfinite(fm) && fm >= 0.0f && fm < float(CA_LEN)) ? uint(fm) : 0u;\n"
        "        sm[bitrev_u32(n, p.log2_n)] = float2(gn_ca_bpsk(ca_bits, cidx), 0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    sram_fft_c32(sm, p.N, p.log2_n, -1.0f, tid, tg_sz);\n"
        "    for (uint k = tid; k < p.N; k += tg_sz) {\n"
        "        float2 v = sm[k];\n"
        "        dst[k] = float2(v.x, -v.y);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gn_acq_iq_2k(device const float *iq [[buffer(0)]],\n"
        "                         device float2 *x_fft [[buffer(1)]],\n"
        "                         device GnStat *st [[buffer(2)]],\n"
        "                         constant GnAcqP &p [[buffer(3)]],\n"
        "                         uint tgid [[threadgroup_position_in_grid]],\n"
        "                         uint tid [[thread_position_in_threadgroup]],\n"
        "                         uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint d = tgid / p.K, ep = tgid % p.K;\n"
        "    if (d >= p.D) return;\n"
        "    threadgroup float2 sm[2048];\n"
        "    df2 fd = df_add(df_make(p.f_start), df_two_prod(float(d), p.f_step));\n"
        "    df2 wstep = df_div(df_mul(df2{-TWO_PI_HI, -TWO_PI_LO}, fd), df_make(p.fs_hz));\n"
        "    device const float *src = iq + ulong(ep) * p.N * 2u;\n"
        "    device float2 *dst = x_fft + ulong(tgid) * p.N;\n"
        "    if (p.N == 2048u && tg_sz == 256u) {\n"
        "        float2 v[8];\n"
        "        for (uint q = 0u; q < 8u; q++) {\n"
        "            uint n = q * 256u + tid;\n"
        "            float ir = src[2u * n], ii = src[2u * n + 1u];\n"
        "            float si, co;\n"
        "            df_sincos(df_mul_f(wstep, float(n)), si, co);\n"
        "            v[q] = float2(ir * co - ii * si, ir * si + ii * co);\n"
        "        }\n"
        "        stockham_2k(v, sm, -1.0f, tid);\n"
        "        for (uint g = 0u; g < 2u; g++) {\n"
        "            uint t = tid + g * 256u;\n"
        "            for (uint r = 0u; r < 4u; r++) dst[r * 512u + t] = v[g * 4u + r];\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    for (uint n = tid; n < p.N; n += tg_sz) {\n"
        "        float ir = src[2u * n], ii = src[2u * n + 1u];\n"
        "        float si, co;\n"
        "        df_sincos(df_mul_f(wstep, float(n)), si, co);\n"
        "        sm[bitrev_u32(n, p.log2_n)] = float2(ir * co - ii * si, ir * si + ii * co);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    sram_fft_c32(sm, p.N, p.log2_n, -1.0f, tid, tg_sz);\n"
        "    for (uint k = tid; k < p.N; k += tg_sz) dst[k] = sm[k];\n"
        "}\n"
        "\n"
        "kernel void gn_acq_corr_2k(device const float2 *x_fft [[buffer(0)]],\n"
        "                           device const float2 *r_conj [[buffer(1)]],\n"
        "                           device float *grid [[buffer(2)]],\n"
        "                           device float *bin_peaks [[buffer(3)]],\n"
        "                           device GnStat *st [[buffer(4)]],\n"
        "                           constant GnAcqP &p [[buffer(5)]],\n"
        "                           uint tgid [[threadgroup_position_in_grid]],\n"
        "                           uint tid [[thread_position_in_threadgroup]],\n"
        "                           uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint s_cnt = p.s_end - p.s_start;\n"
        "    uint d = tgid / s_cnt, s_loc = tgid % s_cnt;\n"
        "    uint s = p.s_start + s_loc;\n"
        "    if (d >= p.D || s >= p.s_end) return;\n"
        "    threadgroup float2 sm[2048];\n"
        "    threadgroup float r_val[256];\n"
        "    threadgroup uint r_idx[256];\n"
        "    device const float2 *rc = r_conj + ulong(s_loc) * p.N;\n"
        "    device float *row = grid + (ulong(p.has_grid != 0u ? s : s_loc) * p.D + d) * p.N;\n"
        "    float inv_n2 = (1.0f / float(p.N)) / float(p.N), inv_k = 1.0f / float(p.K);\n"
        "    uint bad = 0u;\n"
        "    if (p.N == 2048u && tg_sz == 256u) {\n"
        "        float p_acc[8] = {0,0,0,0,0,0,0,0};\n"
        "        for (uint ep = 0u; ep < p.K; ep++) {\n"
        "            device const float2 *xf = x_fft + (ulong(d) * p.K + ep) * 2048u;\n"
        "            float2 v[8];\n"
        "            for (uint q = 0u; q < 8u; q++) {\n"
        "                uint k = q * 256u + tid;\n"
        "                v[q] = cmul_f2(xf[k], rc[k]);\n"
        "            }\n"
        "            stockham_2k(v, sm, 1.0f, tid);\n"
        "            for (uint q = 0u; q < 8u; q++) {\n"
        "                float2 y = v[q] * inv_n2;\n"
        "                p_acc[q] += (y.x * y.x + y.y * y.y) * inv_k;\n"
        "                if (!isfinite(p_acc[q])) bad |= ST_RANGE;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (bad != 0u) set_st(st, bad);\n"
        "        float mp = -1.0f; uint mt = 0u;\n"
        "        for (uint g = 0u; g < 2u; g++) {\n"
        "            uint t = tid + g * 256u;\n"
        "            for (uint r = 0u; r < 4u; r++) {\n"
        "                uint tau = r * 512u + t;\n"
        "                float val = p_acc[g * 4u + r];\n"
        "                row[tau] = val;\n"
        "                sm[tau].x = val;\n"
        "                if (isfinite(val) && (val > mp || (val == mp && tau < mt))) { mp = val; mt = tau; }\n"
        "            }\n"
        "        }\n"
        "        r_val[tid] = mp; r_idx[tid] = mt;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "            if (tid < off) {\n"
        "                float bv = r_val[tid + off]; uint bi = r_idx[tid + off];\n"
        "                if (bv > r_val[tid] || (bv == r_val[tid] && bi < r_idx[tid])) {\n"
        "                    r_val[tid] = bv; r_idx[tid] = bi;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        uint best_t = r_idx[0];\n"
        "        float sp = 0.0f;\n"
        "        for (uint g = 0u; g < 2u; g++) {\n"
        "            uint t = tid + g * 256u;\n"
        "            for (uint r = 0u; r < 4u; r++) {\n"
        "                uint tau = r * 512u + t;\n"
        "                uint diff = tau >= best_t ? (tau - best_t) : (best_t - tau);\n"
        "                uint cd = (2048u - diff < diff) ? (2048u - diff) : diff;\n"
        "                float val = p_acc[g * 4u + r];\n"
        "                if (cd > p.excl && isfinite(val) && val > sp) sp = val;\n"
        "            }\n"
        "        }\n"
        "        r_val[tid] = sp;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "            if (tid < off && r_val[tid + off] > r_val[tid]) r_val[tid] = r_val[tid + off];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid == 0u) {\n"
        "            uint tm = (best_t == 0u) ? 2047u : (best_t - 1u);\n"
        "            uint tp = (best_t + 1u == 2048u) ? 0u : (best_t + 1u);\n"
        "            device float *bp = bin_peaks + ulong(s_loc * p.D + d) * 5u;\n"
        "            bp[0] = r_val[0];\n"
        "            bp[1] = sm[best_t].x;\n"
        "            bp[2] = as_type<float>(best_t);\n"
        "            bp[3] = sm[tm].x;\n"
        "            bp[4] = sm[tp].x;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    for (uint ep = 0u; ep < p.K; ep++) {\n"
        "        device const float2 *xf = x_fft + (ulong(d) * p.K + ep) * p.N;\n"
        "        for (uint k = tid; k < p.N; k += tg_sz) {\n"
        "            sm[bitrev_u32(k, p.log2_n)] = cmul_f2(xf[k], rc[k]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sram_fft_c32(sm, p.N, p.log2_n, 1.0f, tid, tg_sz);\n"
        "        for (uint tau = tid; tau < p.N; tau += tg_sz) {\n"
        "            float2 y = sm[tau] * inv_n2;\n"
        "            float pw = (y.x * y.x + y.y * y.y) * inv_k;\n"
        "            float acc = (ep == 0u) ? pw : (row[tau] + pw);\n"
        "            if (!isfinite(acc)) bad |= ST_RANGE;\n"
        "            row[tau] = acc;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (bad != 0u) set_st(st, bad);\n"
        "    float mp = -1.0f; uint mt = 0u;\n"
        "    for (uint tau = tid; tau < p.N; tau += tg_sz) {\n"
        "        float v = row[tau];\n"
        "        sm[tau].x = v;\n"
        "        if (isfinite(v) && (v > mp || (v == mp && tau < mt))) { mp = v; mt = tau; }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    r_val[tid] = mp; r_idx[tid] = mt;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = tg_sz >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            float bv = r_val[tid + off]; uint bi = r_idx[tid + off];\n"
        "            if (bv > r_val[tid] || (bv == r_val[tid] && bi < r_idx[tid])) {\n"
        "                r_val[tid] = bv; r_idx[tid] = bi;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint best_t = r_idx[0];\n"
        "    float sp = 0.0f;\n"
        "    for (uint tau = tid; tau < p.N; tau += tg_sz) {\n"
        "        uint diff = tau >= best_t ? (tau - best_t) : (best_t - tau);\n"
        "        uint cd = (p.N - diff < diff) ? (p.N - diff) : diff;\n"
        "        if (cd > p.excl) {\n"
        "            float v = sm[tau].x;\n"
        "            if (isfinite(v) && v > sp) sp = v;\n"
        "        }\n"
        "    }\n"
        "    r_val[tid] = sp;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = tg_sz >> 1u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off && r_val[tid + off] > r_val[tid]) r_val[tid] = r_val[tid + off];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        uint tm = (best_t == 0u) ? (p.N - 1u) : (best_t - 1u);\n"
        "        uint tp = (best_t + 1u == p.N) ? 0u : (best_t + 1u);\n"
        "        device float *bp = bin_peaks + ulong(s_loc * p.D + d) * 5u;\n"
        "        bp[0] = r_val[0];\n"
        "        bp[1] = sm[best_t].x;\n"
        "        bp[2] = as_type<float>(best_t);\n"
        "        bp[3] = sm[tm].x;\n"
        "        bp[4] = sm[tp].x;\n"
        "    }\n"
        "}\n"
        "\n"
        "// N == 4096 (32 KiB float2 SRAM, TG = 512, Stockham Radix-8^4).\n"
        "kernel void gn_acq_prn_4k(device const uint *prns [[buffer(0)]],\n"
        "                          device float2 *r_conj [[buffer(1)]],\n"
        "                          device GnStat *st [[buffer(2)]],\n"
        "                          constant GnAcqP &p [[buffer(3)]],\n"
        "                          uint tgid [[threadgroup_position_in_grid]],\n"
        "                          uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint s = p.s_start + tgid;\n"
        "    if (s >= p.s_end) return;\n"
        "    threadgroup float2 sm[4096];\n"
        "    if (tid == 0u) {\n"
        "        uchar2 tp = CA_TAPS[prns[s] - 1u];\n"
        "        uint s1 = uint(tp.x) - 1u, s2 = uint(tp.y) - 1u;\n"
        "        uint g1 = 0x3FFu, g2 = 0x3FFu;\n"
        "        for (uint k = 0u; k < CA_LEN; k++) {\n"
        "            uint chip = ((g1 >> 9u) & 1u) ^ (((g2 >> s1) ^ (g2 >> s2)) & 1u);\n"
        "            sm[k].x = chip != 0u ? -1.0f : 1.0f;\n"
        "            uint fb1 = ((g1 >> 2u) ^ (g1 >> 9u)) & 1u;\n"
        "            g1 = ((g1 << 1u) | fb1) & 0x3FFu;\n"
        "            uint fb2 = ((g2 >> 1u) ^ (g2 >> 2u) ^ (g2 >> 5u) ^ (g2 >> 7u) ^\n"
        "                        (g2 >> 8u) ^ (g2 >> 9u)) & 1u;\n"
        "            g2 = ((g2 << 1u) | fb2) & 0x3FFu;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    df2 cstep = df_div(df_make(p.code_rate), df_make(p.fs_hz));\n"
        "    if (!isfinite(cstep.hi)) { if (tid == 0u) set_st(st, ST_RANGE); return; }\n"
        "    float2 v[8];\n"
        "    for (uint q = 0u; q < 8u; q++) {\n"
        "        uint n = q * 512u + tid;\n"
        "        df2 ph = df_mul_f(cstep, float(n));\n"
        "        float fm = fmod(floor(ph.hi + ph.lo), float(CA_LEN));\n"
        "        uint cidx = (isfinite(fm) && fm >= 0.0f && fm < float(CA_LEN)) ? uint(fm) : 0u;\n"
        "        v[q] = float2(sm[cidx].x, 0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    stockham_4k(v, sm, -1.0f, tid);\n"
        "    device float2 *dst = r_conj + ulong(tgid) * 4096u;\n"
        "    for (uint r = 0u; r < 8u; r++) {\n"
        "        float2 w = v[r];\n"
        "        dst[r * 512u + tid] = float2(w.x, -w.y);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gn_acq_iq_4k(device const float *iq [[buffer(0)]],\n"
        "                         device float2 *x_fft [[buffer(1)]],\n"
        "                         device GnStat *st [[buffer(2)]],\n"
        "                         constant GnAcqP &p [[buffer(3)]],\n"
        "                         uint tgid [[threadgroup_position_in_grid]],\n"
        "                         uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint d = tgid / p.K, ep = tgid % p.K;\n"
        "    if (d >= p.D) return;\n"
        "    threadgroup float2 sm[4096];\n"
        "    df2 fd = df_add(df_make(p.f_start), df_two_prod(float(d), p.f_step));\n"
        "    df2 wstep = df_div(df_mul(df2{-TWO_PI_HI, -TWO_PI_LO}, fd), df_make(p.fs_hz));\n"
        "    device const float *src = iq + ulong(ep) * 8192u;\n"
        "    float2 v[8];\n"
        "    for (uint q = 0u; q < 8u; q++) {\n"
        "        uint n = q * 512u + tid;\n"
        "        float ir = src[2u * n], ii = src[2u * n + 1u];\n"
        "        float si, co;\n"
        "        df_sincos(df_mul_f(wstep, float(n)), si, co);\n"
        "        v[q] = float2(ir * co - ii * si, ir * si + ii * co);\n"
        "    }\n"
        "    stockham_4k(v, sm, -1.0f, tid);\n"
        "    device float2 *dst = x_fft + ulong(tgid) * 4096u;\n"
        "    for (uint r = 0u; r < 8u; r++) dst[r * 512u + tid] = v[r];\n"
        "}\n"
        "\n"
        "kernel void gn_acq_corr_4k(device const float2 *x_fft [[buffer(0)]],\n"
        "                           device const float2 *r_conj [[buffer(1)]],\n"
        "                           device float *grid [[buffer(2)]],\n"
        "                           device float *bin_peaks [[buffer(3)]],\n"
        "                           device GnStat *st [[buffer(4)]],\n"
        "                           constant GnAcqP &p [[buffer(5)]],\n"
        "                           uint tgid [[threadgroup_position_in_grid]],\n"
        "                           uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint s_cnt = p.s_end - p.s_start;\n"
        "    uint d = tgid / s_cnt, s_loc = tgid % s_cnt;\n"
        "    uint s = p.s_start + s_loc;\n"
        "    if (d >= p.D || s >= p.s_end) return;\n"
        "    threadgroup float2 sm[4096];\n"
        "    device const float2 *rc = r_conj + ulong(s_loc) * 4096u;\n"
        "    device float *row = grid + (ulong(p.has_grid != 0u ? s : s_loc) * p.D + d) * 4096u;\n"
        "    float inv_n2 = (1.0f / 4096.0f) / 4096.0f, inv_k = 1.0f / float(p.K);\n"
        "    float p_acc[8] = {0,0,0,0,0,0,0,0};\n"
        "    uint bad = 0u;\n"
        "    for (uint ep = 0u; ep < p.K; ep++) {\n"
        "        device const float2 *xf = x_fft + (ulong(d) * p.K + ep) * 4096u;\n"
        "        float2 v[8];\n"
        "        for (uint q = 0u; q < 8u; q++) {\n"
        "            uint k = q * 512u + tid;\n"
        "            v[q] = cmul_f2(xf[k], rc[k]);\n"
        "        }\n"
        "        stockham_4k(v, sm, 1.0f, tid);\n"
        "        for (uint r = 0u; r < 8u; r++) {\n"
        "            float2 y = v[r] * inv_n2;\n"
        "            p_acc[r] += (y.x * y.x + y.y * y.y) * inv_k;\n"
        "            if (!isfinite(p_acc[r])) bad |= ST_RANGE;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (bad != 0u) set_st(st, bad);\n"
        "    float mp = -1.0f; uint mt = 0u;\n"
        "    for (uint r = 0u; r < 8u; r++) {\n"
        "        uint tau = r * 512u + tid;\n"
        "        float val = p_acc[r];\n"
        "        row[tau] = val;\n"
        "        sm[tau].x = val;\n"
        "        if (isfinite(val) && (val > mp || (val == mp && tau < mt))) { mp = val; mt = tau; }\n"
        "    }\n"
        "    sm[tid].y = mp;\n"
        "    sm[tid + 512u].y = as_type<float>(mt);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 256u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            float bv = sm[tid + off].y;\n"
        "            uint bi = as_type<uint>(sm[tid + off + 512u].y);\n"
        "            float av = sm[tid].y;\n"
        "            uint ai = as_type<uint>(sm[tid + 512u].y);\n"
        "            if (bv > av || (bv == av && bi < ai)) {\n"
        "                sm[tid].y = bv;\n"
        "                sm[tid + 512u].y = as_type<float>(bi);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint best_t = as_type<uint>(sm[512u].y);\n"
        "    float sp = 0.0f;\n"
        "    for (uint r = 0u; r < 8u; r++) {\n"
        "        uint tau = r * 512u + tid;\n"
        "        uint diff = tau >= best_t ? (tau - best_t) : (best_t - tau);\n"
        "        uint cd = (4096u - diff < diff) ? (4096u - diff) : diff;\n"
        "        if (cd > p.excl && isfinite(p_acc[r]) && p_acc[r] > sp) sp = p_acc[r];\n"
        "    }\n"
        "    sm[tid + 1024u].y = sp;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 256u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off && sm[tid + off + 1024u].y > sm[tid + 1024u].y) {\n"
        "            sm[tid + 1024u].y = sm[tid + off + 1024u].y;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        uint tm = (best_t == 0u) ? 4095u : (best_t - 1u);\n"
        "        uint tp = (best_t + 1u == 4096u) ? 0u : (best_t + 1u);\n"
        "        device float *bp = bin_peaks + ulong(s_loc * p.D + d) * 5u;\n"
        "        bp[0] = sm[1024u].y;\n"
        "        bp[1] = sm[best_t].x;\n"
        "        bp[2] = as_type<float>(best_t);\n"
        "        bp[3] = sm[tm].x;\n"
        "        bp[4] = sm[tp].x;\n"
        "    }\n"
        "}\n"
        "\n"
        "// N == 8192 (32 KiB split float sm[8192], TG = 512, Stockham Radix-16/8/8/8).\n"
        "kernel void gn_acq_prn_8k(device const uint *prns [[buffer(0)]],\n"
        "                          device float2 *r_conj [[buffer(1)]],\n"
        "                          device GnStat *st [[buffer(2)]],\n"
        "                          constant GnAcqP &p [[buffer(3)]],\n"
        "                          uint tgid [[threadgroup_position_in_grid]],\n"
        "                          uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint s = p.s_start + tgid;\n"
        "    if (s >= p.s_end) return;\n"
        "    threadgroup float sm[8192];\n"
        "    if (tid == 0u) {\n"
        "        uchar2 tp = CA_TAPS[prns[s] - 1u];\n"
        "        uint s1 = uint(tp.x) - 1u, s2 = uint(tp.y) - 1u;\n"
        "        uint g1 = 0x3FFu, g2 = 0x3FFu;\n"
        "        for (uint k = 0u; k < CA_LEN; k++) {\n"
        "            uint chip = ((g1 >> 9u) & 1u) ^ (((g2 >> s1) ^ (g2 >> s2)) & 1u);\n"
        "            sm[k] = chip != 0u ? -1.0f : 1.0f;\n"
        "            uint fb1 = ((g1 >> 2u) ^ (g1 >> 9u)) & 1u;\n"
        "            g1 = ((g1 << 1u) | fb1) & 0x3FFu;\n"
        "            uint fb2 = ((g2 >> 1u) ^ (g2 >> 2u) ^ (g2 >> 5u) ^ (g2 >> 7u) ^\n"
        "                        (g2 >> 8u) ^ (g2 >> 9u)) & 1u;\n"
        "            g2 = ((g2 << 1u) | fb2) & 0x3FFu;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    df2 cstep = df_div(df_make(p.code_rate), df_make(p.fs_hz));\n"
        "    if (!isfinite(cstep.hi)) { if (tid == 0u) set_st(st, ST_RANGE); return; }\n"
        "    float2 v[16];\n"
        "    for (uint q = 0u; q < 16u; q++) {\n"
        "        uint n = q * 512u + tid;\n"
        "        df2 ph = df_mul_f(cstep, float(n));\n"
        "        float fm = fmod(floor(ph.hi + ph.lo), float(CA_LEN));\n"
        "        uint cidx = (isfinite(fm) && fm >= 0.0f && fm < float(CA_LEN)) ? uint(fm) : 0u;\n"
        "        v[q] = float2(sm[cidx], 0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    stockham_8k(v, sm, -1.0f, tid);\n"
        "    device float2 *dst = r_conj + ulong(tgid) * 8192u;\n"
        "    for (uint r = 0u; r < 8u; r++) {\n"
        "        dst[r * 1024u + tid] = float2(v[r].x, -v[r].y);\n"
        "        dst[r * 1024u + tid + 512u] = float2(v[8u + r].x, -v[8u + r].y);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gn_acq_iq_8k(device const float *iq [[buffer(0)]],\n"
        "                         device float2 *x_fft [[buffer(1)]],\n"
        "                         device GnStat *st [[buffer(2)]],\n"
        "                         constant GnAcqP &p [[buffer(3)]],\n"
        "                         uint tgid [[threadgroup_position_in_grid]],\n"
        "                         uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint d = tgid / p.K, ep = tgid % p.K;\n"
        "    if (d >= p.D) return;\n"
        "    threadgroup float sm[8192];\n"
        "    df2 fd = df_add(df_make(p.f_start), df_two_prod(float(d), p.f_step));\n"
        "    df2 wstep = df_div(df_mul(df2{-TWO_PI_HI, -TWO_PI_LO}, fd), df_make(p.fs_hz));\n"
        "    device const float *src = iq + ulong(ep) * 16384u;\n"
        "    float2 v[16];\n"
        "    for (uint q = 0u; q < 16u; q++) {\n"
        "        uint n = q * 512u + tid;\n"
        "        float ir = src[2u * n], ii = src[2u * n + 1u];\n"
        "        float si, co;\n"
        "        df_sincos(df_mul_f(wstep, float(n)), si, co);\n"
        "        v[q] = float2(ir * co - ii * si, ir * si + ii * co);\n"
        "    }\n"
        "    stockham_8k(v, sm, -1.0f, tid);\n"
        "    device float2 *dst = x_fft + ulong(tgid) * 8192u;\n"
        "    for (uint r = 0u; r < 8u; r++) {\n"
        "        dst[r * 1024u + tid] = v[r];\n"
        "        dst[r * 1024u + tid + 512u] = v[8u + r];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gn_acq_corr_8k(device const float2 *x_fft [[buffer(0)]],\n"
        "                           device const float2 *r_conj [[buffer(1)]],\n"
        "                           device float *grid [[buffer(2)]],\n"
        "                           device float *bin_peaks [[buffer(3)]],\n"
        "                           device GnStat *st [[buffer(4)]],\n"
        "                           constant GnAcqP &p [[buffer(5)]],\n"
        "                           uint tgid [[threadgroup_position_in_grid]],\n"
        "                           uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint s_cnt = p.s_end - p.s_start;\n"
        "    uint d = tgid / s_cnt, s_loc = tgid % s_cnt;\n"
        "    uint s = p.s_start + s_loc;\n"
        "    if (d >= p.D || s >= p.s_end) return;\n"
        "    threadgroup float sm[8192];\n"
        "    device const float2 *rc = r_conj + ulong(s_loc) * 8192u;\n"
        "    device float *row = grid + (ulong(p.has_grid != 0u ? s : s_loc) * p.D + d) * 8192u;\n"
        "    float inv_n2 = (1.0f / 8192.0f) / 8192.0f, inv_k = 1.0f / float(p.K);\n"
        "    float p0[8] = {0,0,0,0,0,0,0,0}, p1[8] = {0,0,0,0,0,0,0,0};\n"
        "    uint bad = 0u;\n"
        "    for (uint ep = 0u; ep < p.K; ep++) {\n"
        "        device const float2 *xf = x_fft + (ulong(d) * p.K + ep) * 8192u;\n"
        "        float2 v[16];\n"
        "        for (uint q = 0u; q < 16u; q++) {\n"
        "            uint k = q * 512u + tid;\n"
        "            v[q] = cmul_f2(xf[k], rc[k]);\n"
        "        }\n"
        "        stockham_8k(v, sm, 1.0f, tid);\n"
        "        for (uint r = 0u; r < 8u; r++) {\n"
        "            float2 y0 = v[r] * inv_n2;\n"
        "            float2 y1 = v[8u + r] * inv_n2;\n"
        "            p0[r] += (y0.x * y0.x + y0.y * y0.y) * inv_k;\n"
        "            p1[r] += (y1.x * y1.x + y1.y * y1.y) * inv_k;\n"
        "            if (!isfinite(p0[r]) || !isfinite(p1[r])) bad |= ST_RANGE;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (bad != 0u) set_st(st, bad);\n"
        "    float mp = -1.0f; uint mt = 0u;\n"
        "    for (uint r = 0u; r < 8u; r++) {\n"
        "        uint t0 = r * 1024u + tid, t1 = t0 + 512u;\n"
        "        row[t0] = p0[r]; row[t1] = p1[r];\n"
        "        if (isfinite(p0[r]) && (p0[r] > mp || (p0[r] == mp && t0 < mt))) { mp = p0[r]; mt = t0; }\n"
        "        if (isfinite(p1[r]) && (p1[r] > mp || (p1[r] == mp && t1 < mt))) { mp = p1[r]; mt = t1; }\n"
        "    }\n"
        "    sm[tid] = mp;\n"
        "    sm[tid + 512u] = as_type<float>(mt);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 256u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            float bv = sm[tid + off];\n"
        "            uint bi = as_type<uint>(sm[tid + off + 512u]);\n"
        "            float av = sm[tid];\n"
        "            uint ai = as_type<uint>(sm[tid + 512u]);\n"
        "            if (bv > av || (bv == av && bi < ai)) {\n"
        "                sm[tid] = bv; sm[tid + 512u] = as_type<float>(bi);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint best_t = as_type<uint>(sm[512u]);\n"
        "    float best_v = sm[0];\n"
        "    float sp = 0.0f;\n"
        "    for (uint r = 0u; r < 8u; r++) {\n"
        "        uint t0 = r * 1024u + tid, t1 = t0 + 512u;\n"
        "        uint d0 = t0 >= best_t ? (t0 - best_t) : (best_t - t0);\n"
        "        uint c0 = (8192u - d0 < d0) ? (8192u - d0) : d0;\n"
        "        if (c0 > p.excl && isfinite(p0[r]) && p0[r] > sp) sp = p0[r];\n"
        "        uint d1 = t1 >= best_t ? (t1 - best_t) : (best_t - t1);\n"
        "        uint c1 = (8192u - d1 < d1) ? (8192u - d1) : d1;\n"
        "        if (c1 > p.excl && isfinite(p1[r]) && p1[r] > sp) sp = p1[r];\n"
        "    }\n"
        "    sm[tid + 1024u] = sp;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "    for (uint off = 256u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off && sm[tid + off + 1024u] > sm[tid + 1024u]) {\n"
        "            sm[tid + 1024u] = sm[tid + off + 1024u];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        uint tm = (best_t == 0u) ? 8191u : (best_t - 1u);\n"
        "        uint tp = (best_t + 1u == 8192u) ? 0u : (best_t + 1u);\n"
        "        device float *bp = bin_peaks + ulong(s_loc * p.D + d) * 5u;\n"
        "        bp[0] = sm[1024u];\n"
        "        bp[1] = best_v;\n"
        "        bp[2] = as_type<float>(best_t);\n"
        "        bp[3] = row[tm];\n"
        "        bp[4] = row[tp];\n"
        "    }\n"
        "}\n"
        "\n"
        "// General 4-step Cooley-Tukey FFT kernels (supports N=16384 & Bluestein M<=32768).\n"
        "// Batched 1D FFT of length M = M1 * M2 (M1, M2 <= 256) in two passes.\n"
        "kernel void gn_fft_4step_p1(device const float2 *in_buf [[buffer(0)]],\n"
        "                            device float2 *tmp_buf [[buffer(1)]],\n"
        "                            constant uint4 &cfg [[buffer(2)]],\n"
        "                            uint tgid [[threadgroup_position_in_grid]],\n"
        "                            uint tid [[thread_position_in_threadgroup]],\n"
        "                            uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    // cfg = {batch, M1, M2, log2_m1 | (inv << 16)}\n"
        "    uint B = cfg.x, M1 = cfg.y, M2 = cfg.z;\n"
        "    uint log2_m1 = cfg.w & 0xFFFFu;\n"
        "    float dir_sgn = ((cfg.w >> 16u) != 0u) ? 1.0f : -1.0f;\n"
        "    uint b = tgid / M2, c = tgid % M2;\n"
        "    if (b >= B) return;\n"
        "    uint M = M1 * M2;\n"
        "    threadgroup float2 sm[256];\n"
        "    device const float2 *src = in_buf + ulong(b) * M;\n"
        "    for (uint r = tid; r < M1; r += tg_sz) {\n"
        "        sm[bitrev_u32(r, log2_m1)] = src[r * M2 + c];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    sram_fft_c32(sm, M1, log2_m1, dir_sgn, tid, tg_sz);\n"
        "    device float2 *dst = tmp_buf + ulong(b) * M;\n"
        "    float inv_m = 1.0f / float(M);\n"
        "    for (uint k1 = tid; k1 < M1; k1 += tg_sz) {\n"
        "        float ang = dir_sgn * TWO_PI_F * float(k1 * c) * inv_m;\n"
        "        float wi = sin(ang), wr = cos(ang);\n"
        "        float2 v = sm[k1];\n"
        "        dst[k1 * M2 + c] = float2(v.x * wr - v.y * wi, v.x * wi + v.y * wr);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gn_fft_4step_p2(device const float2 *tmp_buf [[buffer(0)]],\n"
        "                            device float2 *out_buf [[buffer(1)]],\n"
        "                            constant uint4 &cfg [[buffer(2)]],\n"
        "                            uint tgid [[threadgroup_position_in_grid]],\n"
        "                            uint tid [[thread_position_in_threadgroup]],\n"
        "                            uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    // cfg = {batch, M1, M2, log2_m2 | (inv << 16)}\n"
        "    uint B = cfg.x, M1 = cfg.y, M2 = cfg.z;\n"
        "    uint log2_m2 = cfg.w & 0xFFFFu;\n"
        "    float dir_sgn = ((cfg.w >> 16u) != 0u) ? 1.0f : -1.0f;\n"
        "    uint b = tgid / M1, k1 = tgid % M1;\n"
        "    if (b >= B) return;\n"
        "    uint M = M1 * M2;\n"
        "    threadgroup float2 sm[256];\n"
        "    device const float2 *src = tmp_buf + ulong(b) * M + k1 * M2;\n"
        "    for (uint c = tid; c < M2; c += tg_sz) {\n"
        "        sm[bitrev_u32(c, log2_m2)] = src[c];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    sram_fft_c32(sm, M2, log2_m2, dir_sgn, tid, tg_sz);\n"
        "    device float2 *dst = out_buf + ulong(b) * M;\n"
        "    for (uint k2 = tid; k2 < M2; k2 += tg_sz) {\n"
        "        dst[k2 * M1 + k1] = sm[k2];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Bluestein chirp & b-sequence generator (for non-pow2 N).\n"
        "kernel void gn_acq_blue_prep(device float2 *chirp [[buffer(0)]],\n"
        "                             device float2 *b_in [[buffer(1)]],\n"
        "                             constant GnAcqP &p [[buffer(2)]],\n"
        "                             uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= p.M) return;\n"
        "    if (gid < p.N) {\n"
        "        ulong n2 = (ulong(gid) * ulong(gid)) % (2ul * ulong(p.N));\n"
        "        float ang = PI_F * float(n2) / float(p.N);\n"
        "        float s = sin(ang), c = cos(ang);\n"
        "        chirp[gid] = float2(c, -s);\n"
        "        b_in[gid] = float2(c, s);\n"
        "    } else if (p.M - gid < p.N) {\n"
        "        ulong m = ulong(p.M - gid);\n"
        "        ulong n2 = (m * m) % (2ul * ulong(p.N));\n"
        "        float ang = PI_F * float(n2) / float(p.N);\n"
        "        b_in[gid] = float2(cos(ang), sin(ang));\n"
        "    } else {\n"
        "        b_in[gid] = float2(0.0f, 0.0f);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Prepare PRN & IQ padded arrays for 4-step / Bluestein path.\n"
        "kernel void gn_acq_prep_prn_gmem(device const uint *prns [[buffer(0)]],\n"
        "                                 device const float2 *chirp [[buffer(1)]],\n"
        "                                 device float2 *dst [[buffer(2)]],\n"
        "                                 device GnStat *st [[buffer(3)]],\n"
        "                                 constant GnAcqP &p [[buffer(4)]],\n"
        "                                 uint tgid [[threadgroup_position_in_grid]],\n"
        "                                 uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint s = p.s_start + tgid;\n"
        "    if (s >= p.s_end) return;\n"
        "    threadgroup uint ca_bits[32];\n"
        "    if (tid == 0u) gn_gen_ca_bits(prns[s], ca_bits);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    df2 cstep = df_div(df_make(p.code_rate), df_make(p.fs_hz));\n"
        "    if (!isfinite(cstep.hi)) { if (tid == 0u) set_st(st, ST_RANGE); return; }\n"
        "    device float2 *out = dst + ulong(tgid) * p.M;\n"
        "    for (uint n = tid; n < p.M; n += 256u) {\n"
        "        if (n < p.N) {\n"
        "            df2 ph = df_mul_f(cstep, float(n));\n"
        "            float fm = fmod(floor(ph.hi + ph.lo), float(CA_LEN));\n"
        "            uint cidx = (isfinite(fm) && fm >= 0.0f && fm < float(CA_LEN)) ? uint(fm) : 0u;\n"
        "            float cval = gn_ca_bpsk(ca_bits, cidx);\n"
        "            if (p.is_pow2 != 0u) out[n] = float2(cval, 0.0f);\n"
        "            else out[n] = chirp[n] * cval;\n"
        "        } else {\n"
        "            out[n] = float2(0.0f, 0.0f);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gn_acq_prep_iq_gmem(device const float *iq [[buffer(0)]],\n"
        "                                device const float2 *chirp [[buffer(1)]],\n"
        "                                device float2 *dst [[buffer(2)]],\n"
        "                                device GnStat *st [[buffer(3)]],\n"
        "                                constant GnAcqP &p [[buffer(4)]],\n"
        "                                uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint n = gid.x, dk = gid.y;\n"
        "    if (n >= p.M || dk >= p.D * p.K) return;\n"
        "    device float2 *out = dst + ulong(dk) * p.M;\n"
        "    if (n >= p.N) { out[n] = float2(0.0f, 0.0f); return; }\n"
        "    uint d = dk / p.K, ep = dk % p.K;\n"
        "    df2 fd = df_add(df_make(p.f_start), df_two_prod(float(d), p.f_step));\n"
        "    df2 wstep = df_div(df_mul(df2{-TWO_PI_HI, -TWO_PI_LO}, fd), df_make(p.fs_hz));\n"
        "    device const float *src = iq + ulong(ep) * p.N * 2u;\n"
        "    float ir = src[2u * n], ii = src[2u * n + 1u];\n"
        "    float si, co;\n"
        "    df_sincos(df_mul_f(wstep, float(n)), si, co);\n"
        "    float2 z = float2(ir * co - ii * si, ir * si + ii * co);\n"
        "    if (p.is_pow2 != 0u) out[n] = z;\n"
        "    else {\n"
        "        float2 w = chirp[n];\n"
        "        out[n] = float2(z.x * w.x - z.y * w.y, z.x * w.y + z.y * w.x);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gn_acq_blue_cmul(device float2 *buf [[buffer(0)]],\n"
        "                             device const float2 *b_fft [[buffer(1)]],\n"
        "                             constant uint4 &cfg [[buffer(2)]],\n"
        "                             uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint k = gid.x, row = gid.y, M = cfg.x, B = cfg.y;\n"
        "    if (k >= M || row >= B) return;\n"
        "    float inv_m = 1.0f / float(M);\n"
        "    float2 a = buf[ulong(row) * M + k];\n"
        "    float2 b = b_fft[k];\n"
        "    buf[ulong(row) * M + k] = float2((a.x * b.x - a.y * b.y) * inv_m,\n"
        "                                     (a.x * b.y + a.y * b.x) * inv_m);\n"
        "}\n"
        "\n"
        "kernel void gn_acq_blue_finish(device const float2 *in_buf [[buffer(0)]],\n"
        "                               device const float2 *chirp [[buffer(1)]],\n"
        "                               device float2 *out_buf [[buffer(2)]],\n"
        "                               constant uint4 &cfg [[buffer(3)]],\n"
        "                               uint2 gid [[thread_position_in_grid]]) {\n"
        "    // cfg = {N, M, B, conj_out}\n"
        "    uint k = gid.x, row = gid.y, N = cfg.x, M = cfg.y, B = cfg.z, cj = cfg.w;\n"
        "    if (k >= N || row >= B) return;\n"
        "    float2 a = in_buf[ulong(row) * M + k];\n"
        "    float2 w = chirp[k];\n"
        "    float2 y = float2(a.x * w.x - a.y * w.y, a.x * w.y + a.y * w.x);\n"
        "    if (cj != 0u) y.y = -y.y;\n"
        "    out_buf[ulong(row) * N + k] = y;\n"
        "}\n"
        "\n"
        "kernel void gn_acq_conj_inplace(device float2 *buf [[buffer(0)]],\n"
        "                                constant uint &cnt [[buffer(1)]],\n"
        "                                uint gid [[thread_position_in_grid]],\n"
        "                                uint gsz [[threads_per_grid]]) {\n"
        "    for (uint i = gid; i < cnt; i += gsz) buf[i].y = -buf[i].y;\n"
        "}\n"
        "\n"
        "kernel void gn_acq_gmem_mul_prep(device const float2 *x_fft [[buffer(0)]],\n"
        "                                 device const float2 *r_conj [[buffer(1)]],\n"
        "                                 device const float2 *chirp [[buffer(2)]],\n"
        "                                 device float2 *dst [[buffer(3)]],\n"
        "                                 constant GnAcqP &p [[buffer(4)]],\n"
        "                                 constant uint &ep [[buffer(5)]],\n"
        "                                 uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint k = gid.x, sd = gid.y;\n"
        "    uint n_sat = p.s_end - p.s_start;\n"
        "    if (k >= p.M || sd >= n_sat * p.D) return;\n"
        "    device float2 *out = dst + ulong(sd) * p.M;\n"
        "    if (k >= p.N) { out[k] = float2(0.0f, 0.0f); return; }\n"
        "    uint s_loc = sd / p.D, d = sd % p.D;\n"
        "    float2 xv = x_fft[(ulong(d) * p.K + ep) * p.N + k];\n"
        "    float2 rv = r_conj[ulong(s_loc) * p.N + k];\n"
        "    float2 pr = float2(xv.x * rv.x - xv.y * rv.y, xv.x * rv.y + xv.y * rv.x);\n"
        "    if (p.is_pow2 != 0u) {\n"
        "        out[k] = pr;\n"
        "    } else {\n"
        "        // Inverse Bluestein conjugates input then multiplies by chirp\n"
        "        pr.y = -pr.y;\n"
        "        float2 w = chirp[k];\n"
        "        out[k] = float2(pr.x * w.x - pr.y * w.y, pr.x * w.y + pr.y * w.x);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gn_acq_gmem_accum(device const float2 *ifft_out [[buffer(0)]],\n"
        "                              device const float2 *chirp [[buffer(1)]],\n"
        "                              device float *grid [[buffer(2)]],\n"
        "                              device GnStat *st [[buffer(3)]],\n"
        "                              constant GnAcqP &p [[buffer(4)]],\n"
        "                              constant uint &ep [[buffer(5)]],\n"
        "                              uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint tau = gid.x, sd = gid.y;\n"
        "    uint n_sat = p.s_end - p.s_start;\n"
        "    if (tau >= p.N || sd >= n_sat * p.D) return;\n"
        "    uint s_loc = sd / p.D, d = sd % p.D;\n"
        "    uint s = p.s_start + s_loc;\n"
        "    float2 y = ifft_out[ulong(sd) * p.M + tau];\n"
        "    if (p.is_pow2 == 0u) {\n"
        "        float2 w = chirp[tau];\n"
        "        y = float2(y.x * w.x - y.y * w.y, -(y.x * w.y + y.y * w.x));\n"
        "    }\n"
        "    y = (y / float(p.N)) / float(p.N);\n"
        "    float pw = (y.x * y.x + y.y * y.y) / float(p.K);\n"
        "    device float *row = grid + (ulong(p.has_grid != 0u ? s : s_loc) * p.D + d) * p.N;\n"
        "    float acc = (ep == 0u) ? pw : (row[tau] + pw);\n"
        "    if (!isfinite(acc)) set_st(st, ST_RANGE);\n"
        "    row[tau] = acc;\n"
        "}\n"
        "\n"
        "kernel void gn_acq_gmem_bin_peaks(device const float *grid [[buffer(0)]],\n"
        "                                  device float *bin_peaks [[buffer(1)]],\n"
        "                                  device GnStat *st [[buffer(2)]],\n"
        "                                  constant GnAcqP &p [[buffer(3)]],\n"
        "                                  uint tgid [[threadgroup_position_in_grid]],\n"
        "                                  uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint s_loc = tgid / p.D, d = tgid % p.D;\n"
        "    uint s = p.s_start + s_loc;\n"
        "    if (s >= p.s_end) return;\n"
        "    device const float *row = grid + (ulong(p.has_grid != 0u ? s : s_loc) * p.D + d) * p.N;\n"
        "    float mp = -1.0f; uint mt = 0u;\n"
        "    for (uint tau = tid; tau < p.N; tau += 256u) {\n"
        "        float v = row[tau];\n"
        "        if (isfinite(v) && (v > mp || (v == mp && tau < mt))) { mp = v; mt = tau; }\n"
        "    }\n"
        "    threadgroup float rv[256];\n"
        "    threadgroup uint ri[256];\n"
        "    rv[tid] = mp; ri[tid] = mt;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off) {\n"
        "            float bv = rv[tid + off]; uint bi = ri[tid + off];\n"
        "            if (bv > rv[tid] || (bv == rv[tid] && bi < ri[tid])) {\n"
        "                rv[tid] = bv; ri[tid] = bi;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint best_t = ri[0]; float best_v = rv[0];\n"
        "    float sp = 0.0f;\n"
        "    for (uint tau = tid; tau < p.N; tau += 256u) {\n"
        "        uint diff = tau >= best_t ? (tau - best_t) : (best_t - tau);\n"
        "        uint cd = (p.N - diff < diff) ? (p.N - diff) : diff;\n"
        "        if (cd > p.excl) {\n"
        "            float v = row[tau];\n"
        "            if (isfinite(v) && v > sp) sp = v;\n"
        "        }\n"
        "    }\n"
        "    rv[tid] = sp;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
        "        if (tid < off && rv[tid + off] > rv[tid]) rv[tid] = rv[tid + off];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        uint tm = (best_t == 0u) ? (p.N - 1u) : (best_t - 1u);\n"
        "        uint tp = (best_t + 1u == p.N) ? 0u : (best_t + 1u);\n"
        "        device float *bp = bin_peaks + ulong(tgid) * 5u;\n"
        "        bp[0] = rv[0]; bp[1] = best_v; bp[2] = as_type<float>(best_t);\n"
        "        bp[3] = row[tm]; bp[4] = row[tp];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Final per-satellite peak selection + parabolic code & Doppler refinement.\n"
        "kernel void gn_acq_peak_reduce(device const float *bin_peaks [[buffer(0)]],\n"
        "                               device const float *grid [[buffer(1)]],\n"
        "                               device float *peak_code [[buffer(2)]],\n"
        "                               device float *peak_dop [[buffer(3)]],\n"
        "                               device float *peak_snr [[buffer(4)]],\n"
        "                               device float *peak_pwr [[buffer(5)]],\n"
        "                               device GnStat *st [[buffer(6)]],\n"
        "                               constant GnAcqP &p [[buffer(7)]],\n"
        "                               uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint s = p.s_start + gid;\n"
        "    if (s >= p.s_end) return;\n"
        "    device const float *bp_s = bin_peaks + ulong(gid) * p.D * 5u;\n"
        "    float best_p = -1.0f; uint best_d = 0u;\n"
        "    for (uint d = 0u; d < p.D; d++) {\n"
        "        float pv = bp_s[d * 5u + 1u];\n"
        "        if (isfinite(pv) && pv > best_p) { best_p = pv; best_d = d; }\n"
        "    }\n"
        "    float sec_p = bp_s[best_d * 5u + 0u];\n"
        "    uint best_t = as_type<uint>(bp_s[best_d * 5u + 2u]);\n"
        "    float p_tm = bp_s[best_d * 5u + 3u];\n"
        "    float p_tp = bp_s[best_d * 5u + 4u];\n"
        "    float mm = sqrt(p_tm > 0.0f ? p_tm : 0.0f);\n"
        "    float m0 = sqrt(best_p > 0.0f ? best_p : 0.0f);\n"
        "    float mp = sqrt(p_tp > 0.0f ? p_tp : 0.0f);\n"
        "    float den = mm - 2.0f * m0 + mp;\n"
        "    float dtau = 0.0f;\n"
        "    if (den < -1e-6f * m0 && m0 > 0.0f) {\n"
        "        dtau = 0.5f * (mm - mp) / den;\n"
        "        if (dtau < -0.5f) dtau = -0.5f;\n"
        "        if (dtau > 0.5f) dtau = 0.5f;\n"
        "    }\n"
        "    df2 cstep = df_div(df_make(p.code_rate), df_make(p.fs_hz));\n"
        "    df2 t_ref = df_add(df_make(float(best_t)), df_make(dtau));\n"
        "    df2 cph = df_mul(t_ref, cstep);\n"
        "    float code_chips = fmod(cph.hi + cph.lo, float(CA_LEN));\n"
        "    if (code_chips < 0.0f) code_chips += float(CA_LEN);\n"
        "    if (code_chips >= float(CA_LEN)) code_chips = 0.0f;\n"
        "    float ddop = 0.0f;\n"
        "    if (p.D >= 3u && best_d > 0u && best_d + 1u < p.D) {\n"
        "        uint g_s = p.has_grid != 0u ? s : gid;\n"
        "        float pdm = grid[(ulong(g_s) * p.D + (best_d - 1u)) * p.N + best_t];\n"
        "        float pdp = grid[(ulong(g_s) * p.D + (best_d + 1u)) * p.N + best_t];\n"
        "        float dm = sqrt(pdm > 0.0f ? pdm : 0.0f);\n"
        "        float dp = sqrt(pdp > 0.0f ? pdp : 0.0f);\n"
        "        float dden = dm - 2.0f * m0 + dp;\n"
        "        if (dden < -1e-6f * m0 && m0 > 0.0f) {\n"
        "            ddop = 0.5f * (dm - dp) / dden;\n"
        "            if (ddop < -0.5f) ddop = -0.5f;\n"
        "            if (ddop > 0.5f) ddop = 0.5f;\n"
        "        }\n"
        "    }\n"
        "    float snr = (sec_p > 0.0f) ? (best_p / sec_p)\n"
        "                               : (best_p > 0.0f ? 1.0e30f : 0.0f);\n"
        "    if (!isfinite(snr)) snr = 1.0e30f;\n"
        "    float pdop = p.f_start + (float(best_d) + ddop) * p.f_step;\n"
        "    if (!isfinite(code_chips) || !isfinite(pdop)) set_st(st, ST_RANGE);\n"
        "    peak_code[s] = code_chips;\n"
        "    peak_dop[s] = pdop;\n"
        "    peak_snr[s] = snr;\n"
        "    if (p.has_pwr != 0u) peak_pwr[s] = best_p;\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 2 (Tracking), Pillar 3 (Ephemeris/Atmos), Pillar 4 (PVT)
// ---------------------------------------------------------------------------

static NSString *gn_metal_source_part2(void)
{
    static const char src[] =
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 2: Multi-Channel EPL Code/Carrier Tracking Correlators\n"
        "// -------------------------------------------------------------------\n"
        "kernel void gn_track_val(device const float *iq [[buffer(0)]],\n"
        "                         device const uint *prns [[buffer(1)]],\n"
        "                         device const float *init_st [[buffer(2)]],\n"
        "                         device GnStat *st [[buffer(3)]],\n"
        "                         constant GnTrackP &p [[buffer(4)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint gsz [[threads_per_grid]]) {\n"
        "    uint loc = 0u;\n"
        "    uint ep_iq = p.T * p.N * 2u;\n"
        "    if (p.per_chan_iq == 0u) {\n"
        "        for (uint i = gid; i < ep_iq; i += gsz) {\n"
        "            if (!isfinite(iq[i])) { loc |= ST_NONFINITE; break; }\n"
        "        }\n"
        "    } else {\n"
        "        ulong total_iq = ulong(p.c_end - p.c_start) * ulong(ep_iq);\n"
        "        ulong base_iq = ulong(p.c_start) * ulong(ep_iq);\n"
        "        for (ulong i = gid; i < total_iq; i += gsz) {\n"
        "            if (!isfinite(iq[base_iq + i])) { loc |= ST_NONFINITE; break; }\n"
        "        }\n"
        "    }\n"
        "    for (uint c = p.c_start + gid; c < p.c_end; c += gsz) {\n"
        "        uint id = prns[c];\n"
        "        if (id < 1u || id > 32u) loc |= ST_RANGE;\n"
        "        device const float *s = init_st + ulong(c) * 6u;\n"
        "        for (uint k = 0u; k < 6u; k++) {\n"
        "            if (!isfinite(s[k])) loc |= ST_NONFINITE;\n"
        "        }\n"
        "        if (isfinite(s[1]) && s[1] <= 0.0f) loc |= ST_RANGE;\n"
        "    }\n"
        "    if (loc != 0u) set_st(st, loc);\n"
        "}\n"
        "\n"
        "static inline float df_floor_val(df2 x) {\n"
        "    float f = floor(x.hi);\n"
        "    if (f == x.hi && x.lo < 0.0f) f -= 1.0f;\n"
        "    return f;\n"
        "}\n"
        "\n"
        "static inline uint wrap_chip_df(df2 ph) {\n"
        "    float fl = df_floor_val(ph);\n"
        "    int m = int(fmod(fl, 1023.0f));\n"
        "    if (m < 0) m += 1023;\n"
        "    if (m >= 1023) m -= 1023;\n"
        "    return uint(m);\n"
        "}\n"
        "\n"
        "kernel void gn_track_solve(device const float *iq_in [[buffer(0)]],\n"
        "                           device const uint *prns [[buffer(1)]],\n"
        "                           device const float *init_st [[buffer(2)]],\n"
        "                           device float *corr_out [[buffer(3)]],\n"
        "                           device float *disc_out [[buffer(4)]],\n"
        "                           device float *final_st [[buffer(5)]],\n"
        "                           device GnStat *st [[buffer(6)]],\n"
        "                           constant GnTrackP &p [[buffer(7)]],\n"
        "                           uint tgid [[threadgroup_position_in_grid]],\n"
        "                           uint tid [[thread_position_in_threadgroup]],\n"
        "                           uint sg_i [[thread_index_in_simdgroup]],\n"
        "                           uint sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint c = p.c_start + tgid;\n"
        "    if (c >= p.c_end) return;\n"
        "    threadgroup uint ca_bits[32];\n"
        "    threadgroup float red[48]; // 6 channels * 8 simdgroups\n"
        "    threadgroup float ch_s[10]; // code_ph(2), code_rate(2), carr_ph(2), carr_freq(2), prev_dll, prev_pll\n"
        "    if (tid == 0u) {\n"
        "        gn_gen_ca_bits(prns[c], ca_bits);\n"
        "        device const float *s0 = init_st + ulong(c) * 6u;\n"
        "        float cph = fmod(s0[0], 1023.0f);\n"
        "        if (cph < 0.0f) cph += 1023.0f;\n"
        "        if (cph >= 1023.0f) cph = 0.0f;\n"
        "        df2 cp = df_rem_2pi(df_make(s0[2]));\n"
        "        ch_s[0] = cph; ch_s[1] = 0.0f;\n"
        "        ch_s[2] = s0[1]; ch_s[3] = 0.0f;\n"
        "        ch_s[4] = cp.hi; ch_s[5] = cp.lo;\n"
        "        ch_s[6] = s0[3]; ch_s[7] = 0.0f;\n"
        "        ch_s[8] = s0[4];\n"
        "        ch_s[9] = s0[5];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float half_d = 0.5f * p.spacing;\n"
        "    float dll_scale = 1.0f - half_d;\n"
        "    df2 t_coh = df_div(df_make(float(p.N)), df_make(p.fs_hz));\n"
        "    uint chunk = (p.N + 255u) / 256u;\n"
        "    uint n0 = tid * chunk;\n"
        "    uint n1 = min(n0 + chunk, p.N);\n"
        "    ulong iq_chan_off = (p.per_chan_iq != 0u) ? (ulong(c) * ulong(p.T) * ulong(p.N) * 2u) : 0ul;\n"
        "\n"
        "    for (uint ep = 0u; ep < p.T; ep++) {\n"
        "        df2 code_ph = df2{ch_s[0], ch_s[1]};\n"
        "        df2 code_rate = df2{ch_s[2], ch_s[3]};\n"
        "        df2 carr_ph = df2{ch_s[4], ch_s[5]};\n"
        "        df2 carr_freq = df2{ch_s[6], ch_s[7]};\n"
        "\n"
        "        df2 w_step = df_div(df_mul(df2{-TWO_PI_HI, -TWO_PI_LO}, carr_freq),\n"
        "                            df_make(p.fs_hz));\n"
        "        df2 c_step = df_div(code_rate, df_make(p.fs_hz));\n"
        "        if (!isfinite(w_step.hi) || !isfinite(c_step.hi)) {\n"
        "            if (tid == 0u) set_st(st, ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        float dci, dcr;\n"
        "        df_sincos(w_step, dci, dcr);\n"
        "\n"
        "        float ie = 0.0f, qe = 0.0f, ip = 0.0f, qp = 0.0f, il = 0.0f, ql = 0.0f;\n"
        "        device const float *iq = iq_in + iq_chan_off + ulong(ep) * ulong(p.N) * 2u;\n"
        "        for (uint b0 = n0; b0 < n1; b0 += 16u) {\n"
        "            uint b1 = min(b0 + 16u, n1);\n"
        "            df2 ang0 = df_add(df2{-carr_ph.hi, -carr_ph.lo},\n"
        "                              df_mul_f(w_step, float(b0)));\n"
        "            float ci, cr;\n"
        "            df_sincos(ang0, ci, cr);\n"
        "            df2 ph = df_add(code_ph, df_mul_f(c_step, float(b0)));\n"
        "            for (uint n = b0; n < b1; n++) {\n"
        "                float ir = iq[2u * n], ii = iq[2u * n + 1u];\n"
        "                float zr = ir * cr - ii * ci;\n"
        "                float zi = ir * ci + ii * cr;\n"
        "                float ce = gn_ca_bpsk(ca_bits, wrap_chip_df(df_add(ph, df_make(half_d))));\n"
        "                float cp = gn_ca_bpsk(ca_bits, wrap_chip_df(ph));\n"
        "                float cl = gn_ca_bpsk(ca_bits, wrap_chip_df(df_sub(ph, df_make(half_d))));\n"
        "                ie += zr * ce; qe += zi * ce;\n"
        "                ip += zr * cp; qp += zi * cp;\n"
        "                il += zr * cl; ql += zi * cl;\n"
        "                float ncr = cr * dcr - ci * dci;\n"
        "                float nci = cr * dci + ci * dcr;\n"
        "                cr = ncr; ci = nci;\n"
        "                ph = df_add(ph, c_step);\n"
        "            }\n"
        "        }\n"
        "        ie = simd_sum(ie); qe = simd_sum(qe);\n"
        "        ip = simd_sum(ip); qp = simd_sum(qp);\n"
        "        il = simd_sum(il); ql = simd_sum(ql);\n"
        "        if (sg_i == 0u) {\n"
        "            red[sg * 6u + 0u] = ie; red[sg * 6u + 1u] = qe;\n"
        "            red[sg * 6u + 2u] = ip; red[sg * 6u + 3u] = qp;\n"
        "            red[sg * 6u + 4u] = il; red[sg * 6u + 5u] = ql;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;\n"
        "            for (uint w = 0u; w < 8u; w++) {\n"
        "                s0 += red[w * 6u + 0u]; s1 += red[w * 6u + 1u];\n"
        "                s2 += red[w * 6u + 2u]; s3 += red[w * 6u + 3u];\n"
        "                s4 += red[w * 6u + 4u]; s5 += red[w * 6u + 5u];\n"
        "            }\n"
        "            float nf = float(p.N);\n"
        "            s0 /= nf; s1 /= nf; s2 /= nf; s3 /= nf; s4 /= nf; s5 /= nf;\n"
        "            if (!isfinite(s0) || !isfinite(s1) || !isfinite(s2) ||\n"
        "                !isfinite(s3) || !isfinite(s4) || !isfinite(s5)) {\n"
        "                set_st(st, ST_RANGE);\n"
        "            }\n"
        "            device float *co = corr_out + (ulong(c) * p.T + ep) * 6u;\n"
        "            co[0] = s0; co[1] = s1; co[2] = s2; co[3] = s3; co[4] = s4; co[5] = s5;\n"
        "            float me = hypot2_safe(s0, s1);\n"
        "            float ml = hypot2_safe(s4, s5);\n"
        "            float esum = me + ml;\n"
        "            float e_dll = (esum > 0.0f) ? (dll_scale * (me - ml) / esum) : 0.0f;\n"
        "            float e_pll = 0.0f;\n"
        "            if (s2 != 0.0f || s3 != 0.0f) {\n"
        "                e_pll = (s2 == 0.0f) ? (s3 > 0.0f ? 0.25f : -0.25f)\n"
        "                                     : (atan(s3 / s2) / TWO_PI_F);\n"
        "            }\n"
        "            if (p.has_disc != 0u) {\n"
        "                if (!isfinite(e_dll) || !isfinite(e_pll)) set_st(st, ST_RANGE);\n"
        "                device float *dout = disc_out + (ulong(c) * p.T + ep) * 2u;\n"
        "                dout[0] = e_dll; dout[1] = e_pll;\n"
        "            }\n"
        "            // Advance phases in df2\n"
        "            df2 n_cph = df_add(code_ph, df_mul(t_coh, code_rate));\n"
        "            float q_ca = df_floor_val(df_div(n_cph, df_make(1023.0f)));\n"
        "            n_cph = df_sub(n_cph, df_two_prod(q_ca, 1023.0f));\n"
        "            if (n_cph.hi < 0.0f) n_cph = df_add(n_cph, df_make(1023.0f));\n"
        "            if (n_cph.hi >= 1023.0f) n_cph = df_sub(n_cph, df_make(1023.0f));\n"
        "            df2 cyc = df_mul(t_coh, carr_freq);\n"
        "            float cyc_int = rint(cyc.hi + cyc.lo);\n"
        "            df2 cyc_frac = df_sub(cyc, df_make(cyc_int));\n"
        "            df2 n_car = df_rem_2pi(df_add(carr_ph, df_mul(cyc_frac, df2{TWO_PI_HI, TWO_PI_LO})));\n"
        "            float prev_dll = ch_s[8], prev_pll = ch_s[9];\n"
        "            if (p.k1_dll > 0.0f || p.k2_dll > 0.0f) {\n"
        "                df2 dcr_u = df_add(df_two_prod(p.k1_dll, e_dll),\n"
        "                                   df_two_prod(p.k2_dll, e_dll - prev_dll));\n"
        "                code_rate = df_add(code_rate, dcr_u);\n"
        "                if (code_rate.hi < 1.0f) code_rate = df_make(1.0f);\n"
        "                prev_dll = e_dll;\n"
        "            }\n"
        "            if (p.k1_pll > 0.0f || p.k2_pll > 0.0f) {\n"
        "                df2 dcf_u = df_add(df_two_prod(p.k1_pll, e_pll),\n"
        "                                   df_two_prod(p.k2_pll, e_pll - prev_pll));\n"
        "                carr_freq = df_add(carr_freq, dcf_u);\n"
        "                prev_pll = e_pll;\n"
        "            }\n"
        "            ch_s[0] = n_cph.hi; ch_s[1] = n_cph.lo;\n"
        "            ch_s[2] = code_rate.hi; ch_s[3] = code_rate.lo;\n"
        "            ch_s[4] = n_car.hi; ch_s[5] = n_car.lo;\n"
        "            ch_s[6] = carr_freq.hi; ch_s[7] = carr_freq.lo;\n"
        "            ch_s[8] = prev_dll; ch_s[9] = prev_pll;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u && p.has_final != 0u) {\n"
        "        float f0 = ch_s[0] + ch_s[1], f1 = ch_s[2] + ch_s[3];\n"
        "        float f2 = ch_s[4] + ch_s[5], f3 = ch_s[6] + ch_s[7];\n"
        "        float f4 = ch_s[8], f5 = ch_s[9];\n"
        "        if (!isfinite(f0) || !isfinite(f1) || !isfinite(f2) ||\n"
        "            !isfinite(f3) || !isfinite(f4) || !isfinite(f5)) {\n"
        "            set_st(st, ST_RANGE);\n"
        "        }\n"
        "        device float *fo = final_st + ulong(c) * 6u;\n"
        "        fo[0] = f0; fo[1] = f1; fo[2] = f2; fo[3] = f3; fo[4] = f4; fo[5] = f5;\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 3: Broadcast Ephemeris Keplerian Orbit, Sagnac & Atmosphere\n"
        "// -------------------------------------------------------------------\n"
        "kernel void gn_ephem_val(device const float *ephem [[buffer(0)]],\n"
        "                         device const float *t_tx [[buffer(1)]],\n"
        "                         device const float *rx_ecef [[buffer(2)]],\n"
        "                         device const float *ka [[buffer(3)]],\n"
        "                         device const float *kb [[buffer(4)]],\n"
        "                         device const float *meteo [[buffer(5)]],\n"
        "                         device GnStat *st [[buffer(6)]],\n"
        "                         constant GnEphemP &p [[buffer(7)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint gsz [[threads_per_grid]]) {\n"
        "    uint loc = 0u;\n"
        "    if (gid == 0u) {\n"
        "        if (p.has_ka != 0u) {\n"
        "            for (uint k = 0u; k < 4u; k++) if (!isfinite(ka[k])) loc |= ST_NONFINITE;\n"
        "        }\n"
        "        if (p.has_kb != 0u) {\n"
        "            for (uint k = 0u; k < 4u; k++) if (!isfinite(kb[k])) loc |= ST_NONFINITE;\n"
        "        }\n"
        "    }\n"
        "    uint ep0 = (p.shared_ep != 0u) ? 0u : (p.b_start * p.S);\n"
        "    uint ep1 = (p.shared_ep != 0u) ? p.S : (p.b_end * p.S);\n"
        "    for (uint r = ep0 + gid; r < ep1; r += gsz) {\n"
        "        device const float *ep = ephem + ulong(r) * 24u;\n"
        "        for (uint k = 0u; k < 24u; k++) if (!isfinite(ep[k])) loc |= ST_NONFINITE;\n"
        "        if (isfinite(ep[1]) && ep[1] <= 0.0f) loc |= ST_RANGE;\n"
        "        if (isfinite(ep[2]) && (ep[2] < 0.0f || ep[2] >= 0.99f)) loc |= ST_RANGE;\n"
        "    }\n"
        "    for (uint b = p.b_start + gid; b < p.b_end; b += gsz) {\n"
        "        device const float *rx = rx_ecef + ulong(b) * 3u;\n"
        "        bool fin = isfinite(rx[0]) && isfinite(rx[1]) && isfinite(rx[2]);\n"
        "        if (!fin) loc |= ST_NONFINITE;\n"
        "        else if (rx[0] == 0.0f && rx[1] == 0.0f && rx[2] == 0.0f) loc |= ST_RANGE;\n"
        "        for (uint s = 0u; s < p.S; s++) {\n"
        "            if (!isfinite(t_tx[ulong(b) * p.S + s])) loc |= ST_NONFINITE;\n"
        "        }\n"
        "        if (p.has_meteo != 0u) {\n"
        "            device const float *m = meteo + ulong(b) * 3u;\n"
        "            if (!isfinite(m[0]) || !isfinite(m[1]) || !isfinite(m[2])) loc |= ST_NONFINITE;\n"
        "            else if (m[0] <= 0.0f || m[1] <= 100.0f || m[2] < 0.0f || m[2] > 1.0f) loc |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    if (loc != 0u) set_st(st, loc);\n"
        "}\n"
        "\n"
        "kernel void gn_ephem_rx_prep(device const float *rx_ecef [[buffer(0)]],\n"
        "                             device const float *meteo [[buffer(1)]],\n"
        "                             device float4 *rx_prep [[buffer(2)]],\n"
        "                             device GnStat *st [[buffer(3)]],\n"
        "                             constant GnEphemP &p [[buffer(4)]],\n"
        "                             uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b = p.b_start + gid;\n"
        "    if (b >= p.b_end) return;\n"
        "    device const float *rx = rx_ecef + ulong(b) * 3u;\n"
        "    float lat, lon, h;\n"
        "    ecef_to_geodetic_df2(df_make(rx[0]), df_make(rx[1]), df_make(rx[2]), lat, lon, h);\n"
        "    float P_hPa, T_K, rh;\n"
        "    if (p.has_meteo != 0u) {\n"
        "        P_hPa = meteo[ulong(b) * 3u + 0u];\n"
        "        T_K = meteo[ulong(b) * 3u + 1u];\n"
        "        rh = meteo[ulong(b) * 3u + 2u];\n"
        "    } else {\n"
        "        float hc = (h < 0.0f) ? 0.0f : ((h > 40000.0f) ? 40000.0f : h);\n"
        "        float tf = 1.0f - 2.2557e-5f * hc;\n"
        "        if (tf < 0.05f) tf = 0.05f;\n"
        "        P_hPa = 1013.25f * pow(tf, 5.2568f);\n"
        "        T_K = 288.15f - 0.0065f * hc;\n"
        "        if (T_K < 180.0f) T_K = 180.0f;\n"
        "        rh = 0.5f;\n"
        "    }\n"
        "    float ew = 6.108f * rh * exp((17.15f - 4684.0f / T_K) / (1.0f - 38.45f / T_K));\n"
        "    float h_pos = h > 0.0f ? h : 0.0f;\n"
        "    float z_den = 1.0f - 0.00266f * cos(2.0f * lat) - 2.8e-7f * h_pos;\n"
        "    if (z_den < 0.1f) z_den = 0.1f;\n"
        "    float z_trop = (0.0022768f * P_hPa) / z_den +\n"
        "                   0.002277f * (1255.0f / T_K + 0.05f) * ew;\n"
        "    rx_prep[gid] = float4(lat, lon, h, z_trop);\n"
        "}\n"
        "\n"
        "kernel void gn_ephem_solve(device const float *ephem [[buffer(0)]],\n"
        "                           device const float *t_tx_buf [[buffer(1)]],\n"
        "                           device const float *rx_ecef [[buffer(2)]],\n"
        "                           device const float *ka_buf [[buffer(3)]],\n"
        "                           device const float *kb_buf [[buffer(4)]],\n"
        "                           device const float4 *rx_prep [[buffer(5)]],\n"
        "                           device float *sat_ecef [[buffer(6)]],\n"
        "                           device float *sat_clk [[buffer(7)]],\n"
        "                           device float *atmos_out [[buffer(8)]],\n"
        "                           device float *el_az_out [[buffer(9)]],\n"
        "                           device GnStat *st [[buffer(10)]],\n"
        "                           constant GnEphemP &p [[buffer(11)]],\n"
        "                           uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint n_b = p.b_end - p.b_start;\n"
        "    if (gid >= n_b * p.S) return;\n"
        "    uint b_loc = gid / p.S, s = gid % p.S;\n"
        "    uint b = p.b_start + b_loc;\n"
        "    ulong bs = ulong(b) * p.S + s;\n"
        "    device const float *ep = ephem + (p.shared_ep != 0u ? ulong(s) : bs) * 24u;\n"
        "    float4 rp = rx_prep[b_loc];\n"
        "    float lat = rp.x, lon = rp.y, z_trop = rp.w;\n"
        "    float R_enu[9];\n"
        "    enu_rot_f(lat, lon, R_enu);\n"
        "    device const float *rx = rx_ecef + ulong(b) * 3u;\n"
        "    float rx_x = rx[0], rx_y = rx[1], rx_z = rx[2];\n"
        "\n"
        "    df2 t_tx = df_make(t_tx_buf[bs]);\n"
        "    df2 t_oe = df_make(ep[0]);\n"
        "    df2 tk = df_sub(t_tx, t_oe);\n"
        "    if (tk.hi > 302400.0f) tk = df_sub(tk, df_make(604800.0f));\n"
        "    if (tk.hi < -302400.0f) tk = df_add(tk, df_make(604800.0f));\n"
        "\n"
        "    float sq_a = ep[1], ecc = ep[2];\n"
        "    df2 A = df_two_prod(sq_a, sq_a);\n"
        "    // n0 = sqrt(mu) / (sq_a^3) avoids A^3 overflow in float32\n"
        "    df2 sq_mu = df_sqrt(df2{MU_HI, MU_LO});\n"
        "    df2 a32 = df_mul_f(A, sq_a);\n"
        "    df2 n0 = df_div(sq_mu, a32);\n"
        "    df2 n_mean = df_add(n0, df_make(ep[4]));\n"
        "    df2 Mk = df_rem_2pi(df_add(df_make(ep[3]), df_mul(n_mean, tk)));\n"
        "\n"
        "    // Damped Newton-Raphson for Kepler's equation E - e*sin(E) = Mk\n"
        "    float mk_f = Mk.hi + Mk.lo;\n"
        "    float Ek = mk_f + ecc * sin(mk_f);\n"
        "    for (int it = 0; it < 10; it++) {\n"
        "        float f = Ek - ecc * sin(Ek) - mk_f;\n"
        "        float df = 1.0f - ecc * cos(Ek);\n"
        "        float dE = f / df;\n"
        "        Ek -= dE;\n"
        "        if (fabs(dE) < 1e-7f) break;\n"
        "    }\n"
        "    float sE = sin(Ek), cE = cos(Ek);\n"
        "    float nu = atan2(sqrt(max(0.0f, 1.0f - ecc * ecc)) * sE, cE - ecc);\n"
        "    float phi_k = nu + ep[5];\n"
        "    float s2p = sin(2.0f * phi_k), c2p = cos(2.0f * phi_k);\n"
        "    float uk = phi_k + ep[11] * s2p + ep[10] * c2p;\n"
        "    df2 rk = df_add(df_mul_f(A, 1.0f - ecc * cE),\n"
        "                    df_make(ep[13] * s2p + ep[12] * c2p));\n"
        "    float ik = ep[8] + ep[15] * s2p + ep[14] * c2p + ep[9] * (tk.hi + tk.lo);\n"
        "\n"
        "    float cuk = cos(uk), suk = sin(uk);\n"
        "    df2 xp = df_mul_f(rk, cuk), yp = df_mul_f(rk, suk);\n"
        "    df2 om_e = df2{OMEGA_E_HI, OMEGA_E_LO};\n"
        "    df2 omk = df_sub(df_add(df_make(ep[6]),\n"
        "                            df_mul(df_sub(df_make(ep[7]), om_e), tk)),\n"
        "                     df_mul(om_e, t_oe));\n"
        "    float som, com;\n"
        "    df_sincos(omk, som, com);\n"
        "    float si = sin(ik), ci = cos(ik);\n"
        "    df2 yp_ci = df_mul_f(yp, ci);\n"
        "    df2 x0 = df_sub(df_mul_f(xp, com), df_mul_f(yp_ci, som));\n"
        "    df2 y0 = df_add(df_mul_f(xp, som), df_mul_f(yp_ci, com));\n"
        "    df2 z0 = df_mul_f(yp, si);\n"
        "\n"
        "    // Relativistic + polynomial clock correction\n"
        "    df2 dtc = df_sub(t_tx, df_make(ep[16]));\n"
        "    if (dtc.hi > 302400.0f) dtc = df_sub(dtc, df_make(604800.0f));\n"
        "    if (dtc.hi < -302400.0f) dtc = df_add(dtc, df_make(604800.0f));\n"
        "    float dtc_f = dtc.hi + dtc.lo;\n"
        "    float dtr = F_REL_F * ecc * sq_a * sE;\n"
        "    float clk = ep[17] + ep[18] * dtc_f + ep[19] * dtc_f * dtc_f + dtr - ep[20];\n"
        "\n"
        "    // Earth-rotation Sagnac rotation\n"
        "    float dx0 = x0.hi - rx_x, dy0 = y0.hi - rx_y, dz0 = z0.hi - rx_z;\n"
        "    float rng = norm3_safe(dx0, dy0, dz0);\n"
        "    float th_e = OMEGA_E_HI * (rng / C_LIGHT_HI);\n"
        "    float ce = cos(th_e), se = sin(th_e);\n"
        "    float sx = df_add(df_mul_f(x0, ce), df_mul_f(y0, se)).hi;\n"
        "    float sy = df_add(df_mul_f(x0, -se), df_mul_f(y0, ce)).hi;\n"
        "    float sz = z0.hi;\n"
        "\n"
        "    // Local ENU elevation & azimuth\n"
        "    float dx = sx - rx_x, dy = sy - rx_y, dz = sz - rx_z;\n"
        "    float ee = R_enu[0] * dx + R_enu[1] * dy + R_enu[2] * dz;\n"
        "    float en = R_enu[3] * dx + R_enu[4] * dy + R_enu[5] * dz;\n"
        "    float eu = R_enu[6] * dx + R_enu[7] * dy + R_enu[8] * dz;\n"
        "    float el = atan2(eu, hypot2_safe(ee, en));\n"
        "    float az = atan2(ee, en);\n"
        "    if (az < 0.0f) az += TWO_PI_F;\n"
        "\n"
        "    // Klobuchar ionospheric delay\n"
        "    float al0 = p.has_ka != 0u ? ka_buf[0] : p.alpha[0];\n"
        "    float al1 = p.has_ka != 0u ? ka_buf[1] : p.alpha[1];\n"
        "    float al2 = p.has_ka != 0u ? ka_buf[2] : p.alpha[2];\n"
        "    float al3 = p.has_ka != 0u ? ka_buf[3] : p.alpha[3];\n"
        "    float be0 = p.has_kb != 0u ? kb_buf[0] : p.beta[0];\n"
        "    float be1 = p.has_kb != 0u ? kb_buf[1] : p.beta[1];\n"
        "    float be2 = p.has_kb != 0u ? kb_buf[2] : p.beta[2];\n"
        "    float be3 = p.has_kb != 0u ? kb_buf[3] : p.beta[3];\n"
        "    float e_sc = (el > 0.0f ? el : 0.0f) / PI_F;\n"
        "    float psi = 0.0137f / (e_sc + 0.11f) - 0.022f;\n"
        "    float phi_i = lat / PI_F + psi * cos(az);\n"
        "    if (phi_i > 0.416f) phi_i = 0.416f;\n"
        "    if (phi_i < -0.416f) phi_i = -0.416f;\n"
        "    float lam_i = lon / PI_F + (psi * sin(az)) / cos(PI_F * phi_i);\n"
        "    float phi_m = phi_i + 0.064f * cos(PI_F * (lam_i - 1.617f));\n"
        "    float t_loc = fmod(43200.0f * lam_i + t_tx_buf[bs], 86400.0f);\n"
        "    if (t_loc < 0.0f) t_loc += 86400.0f;\n"
        "    float dm = 0.53f - e_sc;\n"
        "    float f_iono = 1.0f + 16.0f * dm * dm * dm;\n"
        "    float per = be0 + phi_m * (be1 + phi_m * (be2 + phi_m * be3));\n"
        "    if (per < 72000.0f) per = 72000.0f;\n"
        "    float amp = al0 + phi_m * (al1 + phi_m * (al2 + phi_m * al3));\n"
        "    if (amp < 0.0f) amp = 0.0f;\n"
        "    float x_ph = TWO_PI_F * (t_loc - 50400.0f) / per;\n"
        "    float t_iono = 5.0e-9f;\n"
        "    if (fabs(x_ph) < 1.57f) {\n"
        "        float x2 = x_ph * x_ph;\n"
        "        t_iono += amp * (1.0f - 0.5f * x2 + (x2 * x2) / 24.0f);\n"
        "    }\n"
        "    float iono_m = C_LIGHT_HI * f_iono * t_iono;\n"
        "\n"
        "    // Saastamoinen + Black-Eisner monotonic slant mapping\n"
        "    float el_min = 5.0f * (PI_F / 180.0f);\n"
        "    float el_c = el > el_min ? el : el_min;\n"
        "    float sel = sin(el_c);\n"
        "    float trop_m = (1.001f / sqrt(0.002001f + sel * sel)) * z_trop;\n"
        "\n"
        "    if (!isfinite(per) || !isfinite(amp) || !isfinite(sx) || !isfinite(sy) ||\n"
        "        !isfinite(sz) || !isfinite(clk) || !isfinite(iono_m) ||\n"
        "        !isfinite(trop_m) || !isfinite(el) || !isfinite(az)) {\n"
        "        set_st(st, ST_RANGE);\n"
        "    }\n"
        "    sat_ecef[bs * 3u + 0u] = sx;\n"
        "    sat_ecef[bs * 3u + 1u] = sy;\n"
        "    sat_ecef[bs * 3u + 2u] = sz;\n"
        "    sat_clk[bs] = clk;\n"
        "    atmos_out[bs * 2u + 0u] = iono_m;\n"
        "    atmos_out[bs * 2u + 1u] = trop_m;\n"
        "    if (p.has_elaz != 0u) {\n"
        "        el_az_out[bs * 2u + 0u] = el;\n"
        "        el_az_out[bs * 2u + 1u] = az;\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 4: Weighted Gauss-Newton / IRLS ECEF Positioning & Exact DOP\n"
        "// -------------------------------------------------------------------\n"
        "kernel void gn_pvt_val(device const float *sat [[buffer(0)]],\n"
        "                       device const float *pr [[buffer(1)]],\n"
        "                       device const float *pr_lo [[buffer(2)]],\n"
        "                       device const float *weights [[buffer(3)]],\n"
        "                       device const float *sat_vel [[buffer(4)]],\n"
        "                       device const float *rr [[buffer(5)]],\n"
        "                       device const float *init_e [[buffer(6)]],\n"
        "                       device GnStat *st [[buffer(7)]],\n"
        "                       constant GnPvtP &p [[buffer(8)]],\n"
        "                       uint gid [[thread_position_in_grid]],\n"
        "                       uint gsz [[threads_per_grid]]) {\n"
        "    uint loc = 0u;\n"
        "    for (uint b = p.b_start + gid; b < p.b_end; b += gsz) {\n"
        "        ulong bs0 = ulong(b) * p.S;\n"
        "        for (uint s = 0u; s < p.S; s++) {\n"
        "            ulong k = bs0 + s;\n"
        "            if (!isfinite(sat[k * 3u]) || !isfinite(sat[k * 3u + 1u]) ||\n"
        "                !isfinite(sat[k * 3u + 2u]) || !isfinite(pr[k])) {\n"
        "                loc |= ST_NONFINITE;\n"
        "            }\n"
        "            if (p.has_prlo != 0u && !isfinite(pr_lo[k])) loc |= ST_NONFINITE;\n"
        "            if (p.has_w != 0u) {\n"
        "                float w = weights[k];\n"
        "                if (!isfinite(w)) loc |= ST_NONFINITE;\n"
        "                else if (w <= 0.0f) loc |= ST_RANGE;\n"
        "            }\n"
        "            if (p.has_vel != 0u) {\n"
        "                if (!isfinite(sat_vel[k * 3u]) || !isfinite(sat_vel[k * 3u + 1u]) ||\n"
        "                    !isfinite(sat_vel[k * 3u + 2u]) || !isfinite(rr[k])) {\n"
        "                    loc |= ST_NONFINITE;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (p.has_init != 0u) {\n"
        "            for (uint c = 0u; c < 4u; c++) {\n"
        "                if (!isfinite(init_e[ulong(b) * 4u + c])) loc |= ST_NONFINITE;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (loc != 0u) set_st(st, loc);\n"
        "}\n"
        "\n"
        "// 4x4 symmetric packed-lower FP32 Cholesky (10 entries: 00,10,11,20,21,22,30,31,32,33).\n"
        "// Used inside mixed-precision iterative refinement with exact df2 residuals.\n"
        "static inline bool chol4_f32(const thread float A[10], thread float L[10]) {\n"
        "    const int off[4] = {0, 1, 3, 6};\n"
        "    for (int i = 0; i < 4; i++) {\n"
        "        for (int j = 0; j <= i; j++) {\n"
        "            float s = A[off[i] + j];\n"
        "            for (int k = 0; k < j; k++) s = fma(-L[off[i] + k], L[off[j] + k], s);\n"
        "            if (i == j) {\n"
        "                if (!(s > 1e-18f) || !isfinite(s)) return false;\n"
        "                L[off[i] + i] = sqrt(s);\n"
        "            } else {\n"
        "                L[off[i] + j] = s / L[off[j] + j];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "static inline void chol4_solve_f32(const thread float L[10],\n"
        "                                   const thread float b[4],\n"
        "                                   thread float x[4]) {\n"
        "    const int off[4] = {0, 1, 3, 6};\n"
        "    float y[4];\n"
        "    for (int i = 0; i < 4; i++) {\n"
        "        float s = b[i];\n"
        "        for (int k = 0; k < i; k++) s = fma(-L[off[i] + k], y[k], s);\n"
        "        y[i] = s / L[off[i] + i];\n"
        "    }\n"
        "    for (int i = 3; i >= 0; i--) {\n"
        "        float s = y[i];\n"
        "        for (int k = i + 1; k < 4; k++) s = fma(-L[off[k] + i], x[k], s);\n"
        "        x[i] = s / L[off[i] + i];\n"
        "    }\n"
        "}\n"
        "static inline df2 df_norm3_exact(df2 vx, df2 vy, df2 vz,\n"
        "                                 thread float &u0, thread float &u1,\n"
        "                                 thread float &u2) {\n"
        "    float sc_max = max(fabs(vx.hi), max(fabs(vy.hi), fabs(vz.hi)));\n"
        "    float sc, inv_sc;\n"
        "    if (sc_max >= 1.0f && sc_max <= 1.0e12f) {\n"
        "        sc = 5.9604644775390625e-8f;\n"
        "        inv_sc = 16777216.0f;\n"
        "    } else {\n"
        "        int ex = 0;\n"
        "        frexp(sc_max, ex);\n"
        "        ex = clamp(ex, -120, 120);\n"
        "        sc = ldexp(1.0f, -ex);\n"
        "        inv_sc = ldexp(1.0f, ex);\n"
        "    }\n"
        "    df2 sx = df2{vx.hi * sc, vx.lo * sc};\n"
        "    df2 sy = df2{vy.hi * sc, vy.lo * sc};\n"
        "    df2 sz = df2{vz.hi * sc, vz.lo * sc};\n"
        "    df2 sx2 = df_two_prod(sx.hi, sx.hi); sx2.lo += 2.0f * sx.hi * sx.lo;\n"
        "    df2 sy2 = df_two_prod(sy.hi, sy.hi); sy2.lo += 2.0f * sy.hi * sy.lo;\n"
        "    df2 sz2 = df_two_prod(sz.hi, sz.hi); sz2.lo += 2.0f * sz.hi * sz.lo;\n"
        "    df2 s2 = df_add(df_add(sx2, sy2), sz2);\n"
        "    df2 sn = df_sqrt(s2);\n"
        "    float inv_sn = 1.0f / sn.hi;\n"
        "    u0 = -sx.hi * inv_sn;\n"
        "    u1 = -sy.hi * inv_sn;\n"
        "    u2 = -sz.hi * inv_sn;\n"
        "    return df2{sn.hi * inv_sc, sn.lo * inv_sc};\n"
        "}\n"
        "\n"
        "kernel void gn_pvt_solve(device const float *sat_all [[buffer(0)]],\n"
        "                         device const float *pr_all [[buffer(1)]],\n"
        "                         device const float *prlo_all [[buffer(2)]],\n"
        "                         device const float *w_all [[buffer(3)]],\n"
        "                         device const float *sv_all [[buffer(4)]],\n"
        "                         device const float *rr_all [[buffer(5)]],\n"
        "                         device const float *init_all [[buffer(6)]],\n"
        "                         device float *pos_out [[buffer(7)]],\n"
        "                         device float *delta_out [[buffer(8)]],\n"
        "                         device float *geo_out [[buffer(9)]],\n"
        "                         device float *dop_out [[buffer(10)]],\n"
        "                         device float *vel_out [[buffer(11)]],\n"
        "                         device float *res_out [[buffer(12)]],\n"
        "                         device GnStat *st [[buffer(13)]],\n"
        "                         constant GnPvtP &p [[buffer(14)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b = p.b_start + gid;\n"
        "    if (b >= p.b_end) return;\n"
        "    ulong bs0 = ulong(b) * p.S;\n"
        "    device const float *sat = sat_all + bs0 * 3u;\n"
        "    device const float *pr = pr_all + bs0;\n"
        "\n"
        "    df2 x0 = df_make(0.0f), y0 = df_make(0.0f), z0 = df_make(0.0f), b0v = df_make(0.0f);\n"
        "    if (p.has_init != 0u) {\n"
        "        x0 = df_make(init_all[ulong(b) * 4u + 0u]);\n"
        "        y0 = df_make(init_all[ulong(b) * 4u + 1u]);\n"
        "        z0 = df_make(init_all[ulong(b) * 4u + 2u]);\n"
        "        b0v = df_make(init_all[ulong(b) * 4u + 3u]);\n"
        "    }\n"
        "    df2 dx = df_make(0.0f), dy = df_make(0.0f), dz = df_make(0.0f), db = df_make(0.0f);\n"
        "    uint warmup = (p.has_init == 0u) ? 2u : 0u;\n"
        "    uint it_used = 0u;\n"
        "    float L[10];\n"
        "    bool chol_ok = false;\n"
        "\n"
        "    for (uint it = 0u; it < p.max_iters; it++) {\n"
        "        it_used = it + 1u;\n"
        "        df2 rx = df_add(x0, dx), ry = df_add(y0, dy);\n"
        "        df2 rz = df_add(z0, dz), rb = df_add(b0v, db);\n"
        "        bool use_tukey = (p.loss == 2u && it >= warmup + 3u);\n"
        "        bool use_huber = (p.loss == 1u && it >= warmup) ||\n"
        "                         (p.loss == 2u && it >= warmup && it < warmup + 3u);\n"
        "        float N[10], g[4];\n"
        "        for (int pass = 0; pass < 2; pass++) {\n"
        "            for (int k = 0; k < 10; k++) N[k] = 0.0f;\n"
        "            for (int k = 0; k < 4; k++) g[k] = 0.0f;\n"
        "            uint inliers = 0u;\n"
        "            bool rng_bad = false;\n"
        "            for (uint s = 0u; s < p.S; s++) {\n"
        "                df2 vx = df_sub(df_make(sat[s * 3u + 0u]), rx);\n"
        "                df2 vy = df_sub(df_make(sat[s * 3u + 1u]), ry);\n"
        "                df2 vz = df_sub(df_make(sat[s * 3u + 2u]), rz);\n"
        "                float sc_max = max(fabs(vx.hi), max(fabs(vy.hi), fabs(vz.hi)));\n"
        "                if (!(sc_max > 1e-6f) || !isfinite(sc_max)) { rng_bad = true; break; }\n"
        "                float u0, u1, u2;\n"
        "                df2 rng = df_norm3_exact(vx, vy, vz, u0, u1, u2);\n"
        "                if (!isfinite(rng.hi) || !isfinite(u0) || !isfinite(u1) || !isfinite(u2)) { rng_bad = true; break; }\n"
        "                df2 pv = (p.has_prlo != 0u) ? df_add(df_make(pr[s]), df_make(prlo_all[bs0 + s]))\n"
        "                                            : df_make(pr[s]);\n"
        "                df2 r_df = df_sub(pv, df_add(rng, rb));\n"
        "                float rf = r_df.hi + r_df.lo;\n"
        "                float wp = (p.has_w != 0u) ? w_all[bs0 + s] : 1.0f;\n"
        "                float wr = 1.0f;\n"
        "                float ar = fabs(rf);\n"
        "                if (use_tukey && pass == 0) {\n"
        "                    if (ar < p.huber_k) {\n"
        "                        float q = ar / p.huber_k;\n"
        "                        float t = 1.0f - q * q;\n"
        "                        wr = t * t;\n"
        "                        inliers++;\n"
        "                    } else { wr = 0.0f; }\n"
        "                } else if (use_huber || (use_tukey && pass == 1)) {\n"
        "                    if (ar > p.huber_k) wr = p.huber_k / ar;\n"
        "                }\n"
        "                float w = wp * wr;\n"
        "                if (w == 0.0f) continue;\n"
        "                float wu0 = u0 * w, wu1 = u1 * w, wu2 = u2 * w;\n"
        "                N[0] = fma(wu0, u0, N[0]);\n"
        "                N[1] = fma(wu1, u0, N[1]);\n"
        "                N[2] = fma(wu1, u1, N[2]);\n"
        "                N[3] = fma(wu2, u0, N[3]);\n"
        "                N[4] = fma(wu2, u1, N[4]);\n"
        "                N[5] = fma(wu2, u2, N[5]);\n"
        "                N[6] += wu0; N[7] += wu1; N[8] += wu2; N[9] += w;\n"
        "                g[0] = fma(wu0, rf, g[0]);\n"
        "                g[1] = fma(wu1, rf, g[1]);\n"
        "                g[2] = fma(wu2, rf, g[2]);\n"
        "                g[3] = fma(w, rf, g[3]);\n"
        "            }\n"
        "            if (rng_bad) { set_st(st, ST_RANGE); return; }\n"
        "            if (!(use_tukey && pass == 0 && inliers < 4u)) break;\n"
        "        }\n"
        "        chol_ok = chol4_f32(N, L);\n"
        "        if (!chol_ok) { set_st(st, ST_RANGE); return; }\n"
        "        float step[4];\n"
        "        chol4_solve_f32(L, g, step);\n"
        "        dx = df_add(dx, df_make(step[0])); dy = df_add(dy, df_make(step[1]));\n"
        "        dz = df_add(dz, df_make(step[2])); db = df_add(db, df_make(step[3]));\n"
        "        float sn = sqrt(step[0] * step[0] + step[1] * step[1] +\n"
        "                        step[2] * step[2] + step[3] * step[3]);\n"
        "        uint min_it = (p.loss == 2u) ? (warmup + 4u)\n"
        "                    : ((p.loss == 1u) ? (warmup + 1u) : 1u);\n"
        "        if (sn <= p.tol && it + 1u >= min_it) break;\n"
        "    }\n"
        "    if (!chol_ok) { set_st(st, ST_RANGE); return; }\n"
        "\n"
        "    // Final normal factor, velocity RHS, & residuals at converged point\n"
        "    df2 fx = df_add(x0, dx), fy = df_add(y0, dy);\n"
        "    df2 fz = df_add(z0, dz), fb = df_add(b0v, db);\n"
        "    if (!isfinite(fx.hi) || !isfinite(fy.hi) || !isfinite(fz.hi) || !isfinite(fb.hi)) {\n"
        "        set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    float Nf[10], gv[4];\n"
        "    for (int pass = 0; pass < 2; pass++) {\n"
        "        for (int k = 0; k < 10; k++) Nf[k] = 0.0f;\n"
        "        for (int k = 0; k < 4; k++) gv[k] = 0.0f;\n"
        "        uint inliers = 0u;\n"
        "        for (uint s = 0u; s < p.S; s++) {\n"
        "            df2 vx = df_sub(df_make(sat[s * 3u + 0u]), fx);\n"
        "            df2 vy = df_sub(df_make(sat[s * 3u + 1u]), fy);\n"
        "            df2 vz = df_sub(df_make(sat[s * 3u + 2u]), fz);\n"
        "            float sc_max = max(fabs(vx.hi), max(fabs(vy.hi), fabs(vz.hi)));\n"
        "            if (!(sc_max > 1e-6f) || !isfinite(sc_max)) { set_st(st, ST_RANGE); return; }\n"
        "            float u0, u1, u2;\n"
        "            df2 rng = df_norm3_exact(vx, vy, vz, u0, u1, u2);\n"
        "            if (!isfinite(rng.hi) || !isfinite(u0) || !isfinite(u1) || !isfinite(u2)) { set_st(st, ST_RANGE); return; }\n"
        "            df2 pv = (p.has_prlo != 0u) ? df_add(df_make(pr[s]), df_make(prlo_all[bs0 + s]))\n"
        "                                        : df_make(pr[s]);\n"
        "            df2 r_df = df_sub(pv, df_add(rng, fb));\n"
        "            float rf = r_df.hi + r_df.lo;\n"
        "            if (p.has_res != 0u && pass == 0) {\n"
        "                if (!isfinite(rf)) set_st(st, ST_RANGE);\n"
        "                res_out[bs0 + s] = rf;\n"
        "            }\n"
        "            float wp = (p.has_w != 0u) ? w_all[bs0 + s] : 1.0f;\n"
        "            float wr = 1.0f;\n"
        "            float ar = fabs(rf);\n"
        "            if (p.loss == 2u && pass == 0) {\n"
        "                if (ar < p.huber_k) {\n"
        "                    float q = ar / p.huber_k;\n"
        "                    float t = 1.0f - q * q;\n"
        "                    wr = t * t;\n"
        "                    inliers++;\n"
        "                } else { wr = 0.0f; }\n"
        "            } else if (p.loss == 1u || (p.loss == 2u && pass == 1)) {\n"
        "                if (ar > p.huber_k) wr = p.huber_k / ar;\n"
        "            }\n"
        "            float w = wp * wr;\n"
        "            if (w == 0.0f) continue;\n"
        "            float wu0 = u0 * w, wu1 = u1 * w, wu2 = u2 * w;\n"
        "            Nf[0] = fma(wu0, u0, Nf[0]);\n"
        "            Nf[1] = fma(wu1, u0, Nf[1]);\n"
        "            Nf[2] = fma(wu1, u1, Nf[2]);\n"
        "            Nf[3] = fma(wu2, u0, Nf[3]);\n"
        "            Nf[4] = fma(wu2, u1, Nf[4]);\n"
        "            Nf[5] = fma(wu2, u2, Nf[5]);\n"
        "            Nf[6] += wu0; Nf[7] += wu1; Nf[8] += wu2; Nf[9] += w;\n"
        "            if (p.has_vel != 0u) {\n"
        "                device const float *sv = sv_all + (bs0 + s) * 3u;\n"
        "                float yv = rr_all[bs0 + s] + fma(u0, sv[0], fma(u1, sv[1], u2 * sv[2]));\n"
        "                gv[0] = fma(wu0, yv, gv[0]);\n"
        "                gv[1] = fma(wu1, yv, gv[1]);\n"
        "                gv[2] = fma(wu2, yv, gv[2]);\n"
        "                gv[3] = fma(w, yv, gv[3]);\n"
        "            }\n"
        "        }\n"
        "        if (!(p.loss == 2u && pass == 0 && inliers < 4u)) break;\n"
        "    }\n"
        "    if (!chol4_f32(Nf, L)) { set_st(st, ST_RANGE); return; }\n"
        "    max_it(st, it_used);\n"
        "\n"
        "    pos_out[ulong(b) * 4u + 0u] = fx.hi + fx.lo;\n"
        "    pos_out[ulong(b) * 4u + 1u] = fy.hi + fy.lo;\n"
        "    pos_out[ulong(b) * 4u + 2u] = fz.hi + fz.lo;\n"
        "    pos_out[ulong(b) * 4u + 3u] = fb.hi + fb.lo;\n"
        "    if (p.has_delta != 0u) {\n"
        "        float d0 = dx.hi + dx.lo, d1 = dy.hi + dy.lo;\n"
        "        float d2 = dz.hi + dz.lo, d3 = db.hi + db.lo;\n"
        "        if (!isfinite(d0) || !isfinite(d1) || !isfinite(d2) || !isfinite(d3)) {\n"
        "            set_st(st, ST_RANGE);\n"
        "        }\n"
        "        delta_out[ulong(b) * 4u + 0u] = d0;\n"
        "        delta_out[ulong(b) * 4u + 1u] = d1;\n"
        "        delta_out[ulong(b) * 4u + 2u] = d2;\n"
        "        delta_out[ulong(b) * 4u + 3u] = d3;\n"
        "    }\n"
        "    float lat = 0.0f, lon = 0.0f, h = 0.0f;\n"
        "    if (p.has_geo != 0u || p.has_dop != 0u) {\n"
        "        ecef_to_geodetic_df2(fx, fy, fz, lat, lon, h);\n"
        "    }\n"
        "    if (p.has_geo != 0u) {\n"
        "        if (!isfinite(lat) || !isfinite(lon) || !isfinite(h)) set_st(st, ST_RANGE);\n"
        "        geo_out[ulong(b) * 3u + 0u] = lat;\n"
        "        geo_out[ulong(b) * 3u + 1u] = lon;\n"
        "        geo_out[ulong(b) * 3u + 2u] = h;\n"
        "    }\n"
        "    if (p.has_dop != 0u) {\n"
        "        float Q[16];\n"
        "        for (int col = 0; col < 4; col++) {\n"
        "            float ec[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
        "            ec[col] = 1.0f;\n"
        "            float xc[4];\n"
        "            chol4_solve_f32(L, ec, xc);\n"
        "            for (int r = 0; r < 4; r++) Q[r * 4 + col] = xc[r];\n"
        "        }\n"
        "        float pd2 = max(0.0f, Q[0] + Q[5] + Q[10]);\n"
        "        float td2 = max(0.0f, Q[15]);\n"
        "        float R[9]; enu_rot_f(lat, lon, R);\n"
        "        float qe[3] = {0.0f, 0.0f, 0.0f};\n"
        "        for (int r = 0; r < 3; r++) {\n"
        "            float acc = 0.0f;\n"
        "            for (int c1 = 0; c1 < 3; c1++) {\n"
        "                float t = 0.0f;\n"
        "                for (int c2 = 0; c2 < 3; c2++) t += Q[c1 * 4 + c2] * R[r * 3 + c2];\n"
        "                acc += R[r * 3 + c1] * t;\n"
        "            }\n"
        "            qe[r] = acc > 0.0f ? acc : 0.0f;\n"
        "        }\n"
        "        float dp0 = sqrt(pd2 + td2), dp1 = sqrt(pd2);\n"
        "        float dp2 = sqrt(qe[0] + qe[1]), dp3 = sqrt(qe[2]), dp4 = sqrt(td2);\n"
        "        if (!isfinite(dp0) || !isfinite(dp1) || !isfinite(dp2) ||\n"
        "            !isfinite(dp3) || !isfinite(dp4)) {\n"
        "            set_st(st, ST_RANGE);\n"
        "        }\n"
        "        device float *dp = dop_out + ulong(b) * 5u;\n"
        "        dp[0] = dp0; dp[1] = dp1; dp[2] = dp2; dp[3] = dp3; dp[4] = dp4;\n"
        "    }\n"
        "    if (p.has_vel != 0u) {\n"
        "        float vsol[4];\n"
        "        chol4_solve_f32(L, gv, vsol);\n"
        "        if (!isfinite(vsol[0]) || !isfinite(vsol[1]) ||\n"
        "            !isfinite(vsol[2]) || !isfinite(vsol[3])) {\n"
        "            set_st(st, ST_RANGE);\n"
        "        }\n"
        "        device float *vo = vel_out + ulong(b) * 4u;\n"
        "        vo[0] = vsol[0]; vo[1] = vsol[1]; vo[2] = vsol[2]; vo[3] = vsol[3];\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// MSL Part 3: Pillar 5 (Exact LAMBDA) & Pillar 6 (Double-Difference RTK/RAIM)
// ---------------------------------------------------------------------------

static NSString *gn_metal_source_part3(void)
{
    static const char src[] =
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 5: Exact LAMBDA Integer Ambiguity Resolution\n"
        "// -------------------------------------------------------------------\n"
        "kernel void gn_lam_val(device const float *a_flt [[buffer(0)]],\n"
        "                       device const float *q_a [[buffer(1)]],\n"
        "                       device GnStat *st [[buffer(2)]],\n"
        "                       constant GnLamP &p [[buffer(3)]],\n"
        "                       uint gid [[thread_position_in_grid]],\n"
        "                       uint gsz [[threads_per_grid]]) {\n"
        "    if (p.skip_val != 0u) return;\n"
        "    uint loc = 0u;\n"
        "    uint n = p.n, nn = n * n;\n"
        "    for (uint b = p.b_start + gid; b < p.b_end; b += gsz) {\n"
        "        device const float *af = a_flt + ulong(b) * n;\n"
        "        device const float *qf = q_a + ulong(b) * nn;\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            if (!isfinite(af[i])) loc |= ST_NONFINITE;\n"
        "        }\n"
        "        float qmax = 1.0f;\n"
        "        bool qfin = true;\n"
        "        for (uint k = 0u; k < nn; k++) {\n"
        "            float v = qf[k];\n"
        "            if (!isfinite(v)) { loc |= ST_NONFINITE; qfin = false; }\n"
        "            else { float av = fabs(v); if (av > qmax) qmax = av; }\n"
        "        }\n"
        "        if (qfin) {\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                if (qf[i * n + i] <= 0.0f) loc |= ST_RANGE;\n"
        "                for (uint c = i + 1u; c < n; c++) {\n"
        "                    float d = fabs(0.5f * qf[i * n + c] - 0.5f * qf[c * n + i]);\n"
        "                    if (d > 0.5e-3f * qmax) loc |= ST_RANGE;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (loc != 0u) set_st(st, loc);\n"
        "}\n"
        "\n"
        "static inline df2 simd_sum_df2(df2 v) {\n"
        "    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "        df2 o = df2{simd_shuffle_down(v.hi, off), simd_shuffle_down(v.lo, off)};\n"
        "        v = df_add(v, o);\n"
        "    }\n"
        "    return df2{simd_broadcast_first(v.hi), simd_broadcast_first(v.lo)};\n"
        "}\n"
        "\n"        "// Fused 1-simdgroup (TG=32) per batch exact df2 LDL^T + column-major\n"
        "// bank-conflict-free Z-decorr + parallel simdgroup Schnorr-Euchner.\n"
        "template <uint NMAX>\n"
        "struct GnLamSgTg {\n"
        "    union {\n"
        "        df2 A[NMAX * NMAX];\n"
        "        struct {\n"
        "            int Z[NMAX * NMAX];\n"
        "            int U[NMAX * NMAX];\n"
        "        } zu;\n"
        "    } u;\n"
        "    float L[NMAX * NMAX];\n"
        "    float D[NMAX];\n"
        "    uint ok_flag;\n"
        "};\n"
        "\n"
        "template <uint NMAX>\n"
        "static inline float simd_sum_lam(float v) {\n"
        "    if (NMAX > 16u) v += simd_shuffle_down(v, 16u);\n"
        "    v += simd_shuffle_down(v, 8u);\n"
        "    v += simd_shuffle_down(v, 4u);\n"
        "    v += simd_shuffle_down(v, 2u);\n"
        "    v += simd_shuffle_down(v, 1u);\n"
        "    return simd_broadcast_first(v);\n"
        "}\n"
        "\n"
        "template <uint NMAX>\n"
        "static inline void gn_lam_sg_impl(device const float *a_flt,\n"
        "                                  device const float *q_a,\n"
        "                                  device int *a_best,\n"
        "                                  device int *a_sec,\n"
        "                                  device float *dist_out,\n"
        "                                  device float *rat_out,\n"
        "                                  device int *z_out,\n"
        "                                  device float *cond_out,\n"
        "                                  device GnStat *st,\n"
        "                                  constant GnLamP &p,\n"
        "                                  threadgroup GnLamSgTg<NMAX> &tg,\n"
        "                                  uint tgid, uint sg_i) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b = p.b_start + tgid;\n"
        "    if (b >= p.b_end) return;\n"
        "    uint n = p.n, nn = n * n;\n"
        "    threadgroup df2 *A = tg.u.A;\n"
        "    threadgroup float *L = tg.L; // column-major: L(r, c) = L[c * n + r]\n"
        "    threadgroup float *D = tg.D;\n"
        "    threadgroup uint &ok_flag = tg.ok_flag;\n"
        "\n"
        "    device const float *qf = q_a + ulong(b) * nn;\n"
        "    for (uint idx = sg_i; idx < nn; idx += 32u) {\n"
        "        uint r = idx / n, c = idx % n;\n"
        "        float v = (r == c) ? qf[idx] : (0.5f * qf[idx] + 0.5f * qf[c * n + r]);\n"
        "        A[idx] = df_make(v);\n"
        "        L[idx] = (r == c) ? 1.0f : 0.0f;\n"
        "    }\n"
        "    if (sg_i == 0u) ok_flag = 1u;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // 1. Reverse-order Q = L^T D L factorization in df2 (k = n-1 down to 0)\n"
        "    for (int k = int(n) - 1; k >= 0; k--) {\n"
        "        uint uk = uint(k);\n"
        "        df2 dk = A[uk * n + uk];\n"
        "        bool piv_bad = (!(dk.hi > 1e-18f) || !isfinite(dk.hi));\n"
        "        if (piv_bad) {\n"
        "            if (sg_i == 0u) set_st(st, ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        if (sg_i == 0u) D[uk] = dk.hi + dk.lo;\n"
        "        if (sg_i < uk) {\n"
        "            df2 lkj = df_div(A[uk * n + sg_i], dk);\n"
        "            A[sg_i * n + uk] = lkj;\n"
        "            L[sg_i * n + uk] = lkj.hi + lkj.lo;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint kk = uk * uk;\n"
        "        for (uint idx = sg_i; idx < kk; idx += 32u) {\n"
        "            uint i = idx / uk, j = idx % uk;\n"
        "            if (j <= i) {\n"
        "                A[i * n + j] = df_sub(A[i * n + j],\n"
        "                                      df_mul(A[uk * n + i], A[j * n + uk]));\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    float cond_before = 1.0f;\n"
        "    if (sg_i == 0u && p.has_cond != 0u) {\n"
        "        float dmin0 = D[0], dmax0 = D[0];\n"
        "        for (uint i = 1u; i < n; i++) {\n"
        "            if (D[i] < dmin0) dmin0 = D[i];\n"
        "            if (D[i] > dmax0) dmax0 = D[i];\n"
        "        }\n"
        "        cond_before = dmax0 / dmin0;\n"
        "    }\n"
        "\n"
        "    // 2. Column-major Z, U = I_n (reusing A SRAM): Z(r, c) = Z[c * n + r]\n"
        "    threadgroup int *Z = tg.u.zu.Z;\n"
        "    threadgroup int *U = tg.u.zu.U;\n"
        "    for (uint idx = sg_i; idx < nn; idx += 32u) {\n"
        "        uint c = idx / n, r = idx % n;\n"
        "        int iv = (r == c) ? 1 : 0;\n"
        "        Z[idx] = iv;\n"
        "        U[idx] = iv;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    int k = int(n) - 2, k1 = int(n) - 2;\n"
        "    uint swap_guard = 0u, max_swaps = 200u * nn;\n"
        "    while (k >= 0 && swap_guard < max_swaps) {\n"
        "        uint uk = uint(k);\n"
        "        if (k <= k1) {\n"
        "            for (int i = k + 1; i < int(n); i++) {\n"
        "                uint ui = uint(i);\n"
        "                float mu_f = rint(L[uk * n + ui]);\n"
        "                if (mu_f != 0.0f) {\n"
        "                    bool bad = (fabs(mu_f) > 1e8f);\n"
        "                    if (!bad) {\n"
        "                        if (sg_i >= ui && sg_i < n) {\n"
        "                            L[uk * n + sg_i] = fma(-mu_f, L[ui * n + sg_i], L[uk * n + sg_i]);\n"
        "                        }\n"
        "                        if (sg_i < n) {\n"
        "                            int zk = Z[uk * n + sg_i], zi = Z[ui * n + sg_i];\n"
        "                            int ui_v = U[ui * n + sg_i], uk_v = U[uk * n + sg_i];\n"
        "                            float amu = fabs(mu_f);\n"
        "                            float zbnd = fabs(float(zk)) + amu * fabs(float(zi));\n"
        "                            float ubnd = fabs(float(ui_v)) + amu * fabs(float(uk_v));\n"
        "                            if (zbnd < 1.5e9f && ubnd < 1.5e9f) {\n"
        "                                int mu32 = int(mu_f);\n"
        "                                Z[uk * n + sg_i] = zk - mu32 * zi;\n"
        "                                U[ui * n + sg_i] = ui_v + mu32 * uk_v;\n"
        "                            } else {\n"
        "                                long mu64 = long(mu_f);\n"
        "                                long zn = long(zk) - mu64 * long(zi);\n"
        "                                long un = long(ui_v) + mu64 * long(uk_v);\n"
        "                                if (abs(zn) > 2000000000L || abs(un) > 2000000000L) bad = true;\n"
        "                                else { Z[uk * n + sg_i] = int(zn); U[ui * n + sg_i] = int(un); }\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    if (simd_any(bad)) {\n"
        "                        if (sg_i == 0u) set_st(st, ST_RANGE);\n"
        "                        return;\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float eta = L[uk * n + (uk + 1u)];\n"
        "        float dk = D[uk], dk1 = D[uk + 1u];\n"
        "        float delta = fma(eta * eta, dk1, dk);\n"
        "        if (delta < 0.999999f * dk1) {\n"
        "            swap_guard++;\n"
        "            float lam = dk1 / delta;\n"
        "            float eta_new = eta * lam;\n"
        "            if (sg_i == 0u) {\n"
        "                D[uk] = dk * lam;\n"
        "                D[uk + 1u] = delta;\n"
        "                L[uk * n + (uk + 1u)] = eta_new;\n"
        "            }\n"
        "            if (sg_i < uk) {\n"
        "                float lk = L[sg_i * n + uk];\n"
        "                float lk1 = L[sg_i * n + (uk + 1u)];\n"
        "                float nlk = fma(-eta, lk, lk1);\n"
        "                L[sg_i * n + uk] = nlk;\n"
        "                L[sg_i * n + (uk + 1u)] = fma(eta_new, nlk, lk);\n"
        "            }\n"
        "            if (sg_i >= uk + 2u && sg_i < n) {\n"
        "                float tmp = L[uk * n + sg_i];\n"
        "                L[uk * n + sg_i] = L[(uk + 1u) * n + sg_i];\n"
        "                L[(uk + 1u) * n + sg_i] = tmp;\n"
        "            }\n"
        "            if (sg_i < n) {\n"
        "                int tz = Z[uk * n + sg_i];\n"
        "                Z[uk * n + sg_i] = Z[(uk + 1u) * n + sg_i];\n"
        "                Z[(uk + 1u) * n + sg_i] = tz;\n"
        "                int tu = U[uk * n + sg_i];\n"
        "                U[uk * n + sg_i] = U[(uk + 1u) * n + sg_i];\n"
        "                U[(uk + 1u) * n + sg_i] = tu;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            k1 = k;\n"
        "            if (k < int(n) - 2) k++;\n"
        "        } else {\n"
        "            k--;\n"
        "        }\n"
        "    }\n"
        "    for (int col = int(n) - 2; col >= 0; col--) {\n"
        "        uint uc = uint(col);\n"
        "        for (int row = col + 1; row < int(n); row++) {\n"
        "            uint ur = uint(row);\n"
        "            float mu_f = rint(L[uc * n + ur]);\n"
        "            if (mu_f != 0.0f) {\n"
        "                bool bad = (fabs(mu_f) > 1e8f);\n"
        "                if (!bad) {\n"
        "                    if (sg_i >= ur && sg_i < n) {\n"
        "                        L[uc * n + sg_i] = fma(-mu_f, L[ur * n + sg_i], L[uc * n + sg_i]);\n"
        "                    }\n"
        "                    if (sg_i < n) {\n"
        "                        int zc_v = Z[uc * n + sg_i], zr_v = Z[ur * n + sg_i];\n"
        "                        int ur_v = U[ur * n + sg_i], uc_v = U[uc * n + sg_i];\n"
        "                        float amu = fabs(mu_f);\n"
        "                        float zbnd = fabs(float(zc_v)) + amu * fabs(float(zr_v));\n"
        "                        float ubnd = fabs(float(ur_v)) + amu * fabs(float(uc_v));\n"
        "                        if (zbnd < 1.5e9f && ubnd < 1.5e9f) {\n"
        "                            int mu32 = int(mu_f);\n"
        "                            Z[uc * n + sg_i] = zc_v - mu32 * zr_v;\n"
        "                            U[ur * n + sg_i] = ur_v + mu32 * uc_v;\n"
        "                        } else {\n"
        "                            long mu64 = long(mu_f);\n"
        "                            long zn = long(zc_v) - mu64 * long(zr_v);\n"
        "                            long un = long(ur_v) + mu64 * long(uc_v);\n"
        "                            if (abs(zn) > 2000000000L || abs(un) > 2000000000L) bad = true;\n"
        "                            else { Z[uc * n + sg_i] = int(zn); U[ur * n + sg_i] = int(un); }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                if (simd_any(bad)) {\n"
        "                    if (sg_i == 0u) set_st(st, ST_RANGE);\n"
        "                    return;\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    if (p.has_z != 0u) {\n"
        "        for (uint idx = sg_i; idx < nn; idx += 32u) {\n"
        "            uint r = idx / n, c = idx % n;\n"
        "            z_out[ulong(b) * nn + idx] = Z[c * n + r];\n"
        "        }\n"
        "    }\n"
        "    if (sg_i == 0u && p.has_cond != 0u) {\n"
        "        float dmin1 = D[0], dmax1 = D[0];\n"
        "        for (uint i = 1u; i < n; i++) {\n"
        "            if (D[i] < dmin1) dmin1 = D[i];\n"
        "            if (D[i] > dmax1) dmax1 = D[i];\n"
        "        }\n"
        "        float cond_after = dmax1 / dmin1;\n"
        "        if (!isfinite(cond_before) || !isfinite(cond_after)) set_st(st, ST_RANGE);\n"
        "        cond_out[ulong(b) * 2u + 0u] = cond_before;\n"
        "        cond_out[ulong(b) * 2u + 1u] = cond_after;\n"
        "    }\n"
        "\n"
        "    // 3. Bank-conflict-free z_hat = Z^T * a_flt in df2 via simd_sum_df2\n"
        "    float af_r = (sg_i < n) ? a_flt[ulong(b) * n + sg_i] : 0.0f;\n"
        "    float D_j = (sg_i < n) ? D[sg_i] : 1.0f;\n"
        "    float d_max_s = simd_max((sg_i < n) ? D_j : 0.0f);\n"
        "    int d_ex = 0;\n"
        "    if (d_max_s > 1.0e20f || d_max_s < 1.0e-20f) {\n"
        "        frexp(d_max_s, d_ex);\n"
        "        d_ex = clamp(d_ex, -120, 120);\n"
        "    }\n"
        "    float d_unscale = ldexp(1.0f, -d_ex);\n"
        "    float Dinv_j = (sg_i < n) ? (1.0f / (D_j * d_unscale)) : 0.0f;\n"
        "    float zf_j = 0.0f;\n"
        "    long z0_j = 0L;\n"
        "    bool z_bad = false;\n"
        "    for (uint c = 0u; c < n; c++) {\n"
        "        df2 term = (sg_i < n) ? df_two_prod(float(Z[c * n + sg_i]), af_r) : df_make(0.0f);\n"
        "        df2 s = simd_sum_df2(term);\n"
        "        if (sg_i == c) {\n"
        "            if (!isfinite(s.hi) || fabs(s.hi) > 1e14f) z_bad = true;\n"
        "            float r_hi = rint(s.hi);\n"
        "            df2 rem = df_sub(s, df_make(r_hi));\n"
        "            float r_lo = rint(rem.hi + rem.lo);\n"
        "            z0_j = long(r_hi) + long(r_lo);\n"
        "            zf_j = df_sub(rem, df_make(r_lo)).hi;\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(z_bad)) {\n"
        "        if (sg_i == 0u) set_st(st, ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 4. Parallel bank-conflict-free simdgroup Schnorr-Euchner sphere decoder\n"
        "    float dist_j = 0.0f, zb_j = zf_j, y_j = 0.0f;\n"
        "    int zc_j = 0, step_j = 0, bz0_j = 0, bz1_j = 0;\n"
        "    int lev = int(n) - 1;\n"
        "    if (sg_i == uint(lev)) {\n"
        "        float r0 = rint(zb_j);\n"
        "        zc_j = int(r0);\n"
        "        y_j = float(zc_j) - zb_j;\n"
        "        step_j = (zb_j >= r0) ? 1 : -1;\n"
        "    }\n"
        "    float best_d0 = INFINITY, best_d1 = INFINITY;\n"
        "    uint nodes = 0u, found = 0u;\n"
        "    while (nodes < p.max_nodes) {\n"
        "        nodes++;\n"
        "        float y = simd_shuffle(y_j, ushort(lev));\n"
        "        float dist_l = simd_shuffle(dist_j, ushort(lev));\n"
        "        float nd = fma(y * y, simd_shuffle(Dinv_j, ushort(lev)), dist_l);\n"
        "        if (nd < best_d1) {\n"
        "            if (lev != 0) {\n"
        "                lev--;\n"
        "                float term = (sg_i > uint(lev) && sg_i < n)\n"
        "                                 ? (L[uint(lev) * n + sg_i] * y_j)\n"
        "                                 : 0.0f;\n"
        "                float s_add = simd_sum_lam<NMAX>(term);\n"
        "                bool s_bad = false;\n"
        "                if (sg_i == uint(lev)) {\n"
        "                    dist_j = nd;\n"
        "                    float s = zf_j + s_add;\n"
        "                    if (!isfinite(s) || fabs(s) > 1.0e9f) {\n"
        "                        s_bad = true;\n"
        "                    } else {\n"
        "                        zb_j = s;\n"
        "                        float rs = rint(s);\n"
        "                        zc_j = int(rs);\n"
        "                        y_j = float(zc_j) - s;\n"
        "                        step_j = (s >= rs) ? 1 : -1;\n"
        "                    }\n"
        "                }\n"
        "                if (simd_any(s_bad)) { found = 0u; break; }\n"
        "            } else {\n"
        "                if (nd < best_d0) {\n"
        "                    best_d1 = best_d0;\n"
        "                    bz1_j = bz0_j;\n"
        "                    best_d0 = nd;\n"
        "                    bz0_j = zc_j;\n"
        "                } else {\n"
        "                    best_d1 = nd;\n"
        "                    bz1_j = zc_j;\n"
        "                }\n"
        "                if (found < 2u) found++;\n"
        "                if (sg_i == 0u) {\n"
        "                    zc_j = clamp(zc_j + step_j, -1000000000, 1000000000);\n"
        "                    y_j = float(zc_j) - zb_j;\n"
        "                    step_j = -step_j - (step_j > 0 ? 1 : -1);\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            if (lev == int(n) - 1) break;\n"
        "            lev++;\n"
        "            if (sg_i == uint(lev)) {\n"
        "                zc_j = clamp(zc_j + step_j, -1000000000, 1000000000);\n"
        "                y_j = float(zc_j) - zb_j;\n"
        "                step_j = -step_j - (step_j > 0 ? 1 : -1);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (sg_i == 0u) max_it(st, nodes);\n"
        "    if (found < 2u || !isfinite(best_d0) || !isfinite(best_d1)) {\n"
        "        if (sg_i == 0u) set_st(st, ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 5. Parallel bank-conflict-free back-transform a = U * (z0 + bz)\n"
        "    long z1_j = z0_j + long(bz0_j);\n"
        "    long z2_j = z0_j + long(bz1_j);\n"
        "    uint z1_lo = uint(ulong(z1_j) & 0xFFFFFFFFul);\n"
        "    int z1_hi = int(z1_j >> 32);\n"
        "    uint z2_lo = uint(ulong(z2_j) & 0xFFFFFFFFul);\n"
        "    int z2_hi = int(z2_j >> 32);\n"
        "    long a1 = 0L, a2 = 0L;\n"
        "    for (uint j = 0u; j < n; j++) {\n"
        "        long v1 = (long(simd_shuffle(z1_hi, ushort(j))) << 32) |\n"
        "                  long(ulong(simd_shuffle(z1_lo, ushort(j))));\n"
        "        long v2 = (long(simd_shuffle(z2_hi, ushort(j))) << 32) |\n"
        "                  long(ulong(simd_shuffle(z2_lo, ushort(j))));\n"
        "        if (sg_i < n) {\n"
        "            long uij = long(U[j * n + sg_i]);\n"
        "            a1 += uij * v1;\n"
        "            a2 += uij * v2;\n"
        "        }\n"
        "    }\n"
        "    bool a_bad = false;\n"
        "    if (sg_i < n) {\n"
        "        if (a1 < -2147483648L || a1 > 2147483647L ||\n"
        "            a2 < -2147483648L || a2 > 2147483647L) {\n"
        "            a_bad = true;\n"
        "        } else {\n"
        "            a_best[ulong(b) * n + sg_i] = int(a1);\n"
        "            if (p.has_sec != 0u) a_sec[ulong(b) * n + sg_i] = int(a2);\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(a_bad)) {\n"
        "        if (sg_i == 0u) set_st(st, ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    if (sg_i == 0u) {\n"
        "        float d0_out = best_d0 * d_unscale;\n"
        "        float d1_out = best_d1 * d_unscale;\n"
        "        if (!isfinite(d0_out) || !isfinite(d1_out)) set_st(st, ST_RANGE);\n"
        "        dist_out[ulong(b) * 2u + 0u] = d0_out;\n"
        "        dist_out[ulong(b) * 2u + 1u] = d1_out;\n"
        "        if (p.has_rat != 0u) {\n"
        "            float rat = (best_d0 > 0.0f) ? (best_d1 / best_d0)\n"
        "                                         : (best_d1 > 0.0f ? 1.0e30f : 1.0f);\n"
        "            if (!isfinite(rat) || rat > 1.0e30f) rat = 1.0e30f;\n"
        "            rat_out[b] = rat;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gn_lam_sg12(device const float *a_flt [[buffer(0)]],\n"
        "                        device const float *q_a [[buffer(1)]],\n"
        "                        device int *a_best [[buffer(2)]],\n"
        "                        device int *a_sec [[buffer(3)]],\n"
        "                        device float *dist_out [[buffer(4)]],\n"
        "                        device float *rat_out [[buffer(5)]],\n"
        "                        device int *z_out [[buffer(6)]],\n"
        "                        device float *cond_out [[buffer(7)]],\n"
        "                        device GnStat *st [[buffer(8)]],\n"
        "                        constant GnLamP &p [[buffer(9)]],\n"
        "                        uint tgid [[threadgroup_position_in_grid]],\n"
        "                        uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup GnLamSgTg<12u> tg;\n"
        "    gn_lam_sg_impl<12u>(a_flt, q_a, a_best, a_sec, dist_out, rat_out,\n"
        "                        z_out, cond_out, st, p, tg, tgid, sg_i);\n"
        "}\n"
        "\n"
        "kernel void gn_lam_sg16(device const float *a_flt [[buffer(0)]],\n"
        "                        device const float *q_a [[buffer(1)]],\n"
        "                        device int *a_best [[buffer(2)]],\n"
        "                        device int *a_sec [[buffer(3)]],\n"
        "                        device float *dist_out [[buffer(4)]],\n"
        "                        device float *rat_out [[buffer(5)]],\n"
        "                        device int *z_out [[buffer(6)]],\n"
        "                        device float *cond_out [[buffer(7)]],\n"
        "                        device GnStat *st [[buffer(8)]],\n"
        "                        constant GnLamP &p [[buffer(9)]],\n"
        "                        uint tgid [[threadgroup_position_in_grid]],\n"
        "                        uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup GnLamSgTg<16u> tg;\n"
        "    gn_lam_sg_impl<16u>(a_flt, q_a, a_best, a_sec, dist_out, rat_out,\n"
        "                        z_out, cond_out, st, p, tg, tgid, sg_i);\n"
        "}\n"
        "\n"
        "template<uint NMAX>\n"
        "struct GnLamSgDfTg {\n"
        "    union {\n"
        "        df2 A[NMAX * NMAX];\n"
        "        struct {\n"
        "            int Z[NMAX * NMAX];\n"
        "            int U[NMAX * NMAX];\n"
        "        } zu;\n"
        "    } u;\n"
        "    df2 L[NMAX * NMAX];\n"
        "    df2 D[NMAX];\n"
        "};\n"
        "\n"
        "template<uint NMAX>\n"
        "static inline void gn_lam_sg_df_impl(device const float *a_flt,\n"
        "                                     device const float *q_a,\n"
        "                                     device int *a_best,\n"
        "                                     device int *a_sec,\n"
        "                                     device float *dist_out,\n"
        "                                     device float *rat_out,\n"
        "                                     device int *z_out,\n"
        "                                     device float *cond_out,\n"
        "                                     device GnStat *st,\n"
        "                                     constant GnLamP &p,\n"
        "                                     threadgroup GnLamSgDfTg<NMAX> &tg,\n"
        "                                     uint tgid,\n"
        "                                     uint sg_i) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b = p.b_start + tgid;\n"
        "    if (b >= p.b_end) return;\n"
        "    uint n = p.n, nn = n * n;\n"
        "    threadgroup df2 *A = tg.u.A;\n"
        "    threadgroup df2 *L = tg.L;\n"
        "    threadgroup df2 *D = tg.D;\n"
        "\n"
        "    device const float *qf = q_a + ulong(b) * nn;\n"
        "    for (uint idx = sg_i; idx < nn; idx += 32u) {\n"
        "        uint r = idx / n, c = idx % n;\n"
        "        float v = (r == c) ? qf[idx] : (0.5f * qf[idx] + 0.5f * qf[c * n + r]);\n"
        "        A[idx] = df_make(v);\n"
        "        L[idx] = df_make((r == c) ? 1.0f : 0.0f);\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (int k = int(n) - 1; k >= 0; k--) {\n"
        "        uint uk = uint(k);\n"
        "        df2 dk = A[uk * n + uk];\n"
        "        if (!(dk.hi > 1e-18f) || !isfinite(dk.hi)) {\n"
        "            if (sg_i == 0u) set_st(st, ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        if (sg_i == 0u) D[uk] = dk;\n"
        "        if (sg_i < uk) {\n"
        "            df2 lkj = df_div(A[uk * n + sg_i], dk);\n"
        "            A[sg_i * n + uk] = lkj;\n"
        "            L[sg_i * n + uk] = lkj;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint kk = uk * uk;\n"
        "        for (uint idx = sg_i; idx < kk; idx += 32u) {\n"
        "            uint i = idx / uk, j = idx % uk;\n"
        "            if (j <= i) {\n"
        "                A[i * n + j] = df_sub(A[i * n + j],\n"
        "                                      df_mul(A[uk * n + i], A[j * n + uk]));\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float cond_before = 1.0f;\n"
        "    if (sg_i == 0u && p.has_cond != 0u) {\n"
        "        float dmin0 = D[0].hi, dmax0 = D[0].hi;\n"
        "        for (uint i = 1u; i < n; i++) {\n"
        "            if (D[i].hi < dmin0) dmin0 = D[i].hi;\n"
        "            if (D[i].hi > dmax0) dmax0 = D[i].hi;\n"
        "        }\n"
        "        cond_before = dmax0 / dmin0;\n"
        "    }\n"
        "    threadgroup int *Z = tg.u.zu.Z;\n"
        "    threadgroup int *U = tg.u.zu.U;\n"
        "    for (uint idx = sg_i; idx < nn; idx += 32u) {\n"
        "        uint c = idx / n, r = idx % n;\n"
        "        int iv = (r == c) ? 1 : 0;\n"
        "        Z[idx] = iv;\n"
        "        U[idx] = iv;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    int k = int(n) - 2, k1 = int(n) - 2;\n"
        "    uint swap_guard = 0u, max_swaps = 200u * nn;\n"
        "    while (k >= 0 && swap_guard < max_swaps) {\n"
        "        uint uk = uint(k);\n"
        "        if (k <= k1) {\n"
        "            for (int i = k + 1; i < int(n); i++) {\n"
        "                uint ui = uint(i);\n"
        "                df2 lik = L[uk * n + ui];\n"
        "                float mu_f = rint(lik.hi + lik.lo);\n"
        "                if (mu_f != 0.0f) {\n"
        "                    bool bad = (fabs(mu_f) > 1e8f);\n"
        "                    if (!bad) {\n"
        "                        if (sg_i >= ui && sg_i < n) {\n"
        "                            L[uk * n + sg_i] = df_sub(L[uk * n + sg_i], df_mul_f(L[ui * n + sg_i], mu_f));\n"
        "                        }\n"
        "                        if (sg_i < n) {\n"
        "                            long mu64 = long(mu_f);\n"
        "                            long zn = long(Z[uk * n + sg_i]) - mu64 * long(Z[ui * n + sg_i]);\n"
        "                            long un = long(U[ui * n + sg_i]) + mu64 * long(U[uk * n + sg_i]);\n"
        "                            if (abs(zn) > 2000000000L || abs(un) > 2000000000L) bad = true;\n"
        "                            else { Z[uk * n + sg_i] = int(zn); U[ui * n + sg_i] = int(un); }\n"
        "                        }\n"
        "                    }\n"
        "                    if (simd_any(bad)) {\n"
        "                        if (sg_i == 0u) set_st(st, ST_RANGE);\n"
        "                        return;\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        df2 eta = L[uk * n + (uk + 1u)];\n"
        "        df2 dk = D[uk], dk1 = D[uk + 1u];\n"
        "        df2 delta = df_add(dk, df_mul(df_mul(eta, eta), dk1));\n"
        "        if (delta.hi < 0.999999f * dk1.hi) {\n"
        "            swap_guard++;\n"
        "            df2 lam = df_div(dk1, delta);\n"
        "            df2 eta_new = df_mul(eta, lam);\n"
        "            if (sg_i == 0u) {\n"
        "                D[uk] = df_mul(dk, lam);\n"
        "                D[uk + 1u] = delta;\n"
        "                L[uk * n + (uk + 1u)] = eta_new;\n"
        "            }\n"
        "            if (sg_i < uk) {\n"
        "                df2 lk = L[sg_i * n + uk];\n"
        "                df2 lk1 = L[sg_i * n + (uk + 1u)];\n"
        "                df2 nlk = df_sub(lk1, df_mul(eta, lk));\n"
        "                L[sg_i * n + uk] = nlk;\n"
        "                L[sg_i * n + (uk + 1u)] = df_add(lk, df_mul(eta_new, nlk));\n"
        "            }\n"
        "            if (sg_i >= uk + 2u && sg_i < n) {\n"
        "                df2 tmp = L[uk * n + sg_i];\n"
        "                L[uk * n + sg_i] = L[(uk + 1u) * n + sg_i];\n"
        "                L[(uk + 1u) * n + sg_i] = tmp;\n"
        "            }\n"
        "            if (sg_i < n) {\n"
        "                int tz = Z[uk * n + sg_i];\n"
        "                Z[uk * n + sg_i] = Z[(uk + 1u) * n + sg_i];\n"
        "                Z[(uk + 1u) * n + sg_i] = tz;\n"
        "                int tu = U[uk * n + sg_i];\n"
        "                U[uk * n + sg_i] = U[(uk + 1u) * n + sg_i];\n"
        "                U[(uk + 1u) * n + sg_i] = tu;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            k1 = k;\n"
        "            if (k < int(n) - 2) k++;\n"
        "        } else {\n"
        "            k--;\n"
        "        }\n"
        "    }\n"
        "    for (int col = int(n) - 2; col >= 0; col--) {\n"
        "        uint uc = uint(col);\n"
        "        for (int row = col + 1; row < int(n); row++) {\n"
        "            uint ur = uint(row);\n"
        "            df2 lrc = L[uc * n + ur];\n"
        "            float mu_f = rint(lrc.hi + lrc.lo);\n"
        "            if (mu_f != 0.0f) {\n"
        "                bool bad = (fabs(mu_f) > 1e8f);\n"
        "                if (!bad) {\n"
        "                    if (sg_i >= ur && sg_i < n) {\n"
        "                        L[uc * n + sg_i] = df_sub(L[uc * n + sg_i], df_mul_f(L[ur * n + sg_i], mu_f));\n"
        "                    }\n"
        "                    if (sg_i < n) {\n"
        "                        long mu64 = long(mu_f);\n"
        "                        long zn = long(Z[uc * n + sg_i]) - mu64 * long(Z[ur * n + sg_i]);\n"
        "                        long un = long(U[ur * n + sg_i]) + mu64 * long(U[uc * n + sg_i]);\n"
        "                        if (abs(zn) > 2000000000L || abs(un) > 2000000000L) bad = true;\n"
        "                        else { Z[uc * n + sg_i] = int(zn); U[ur * n + sg_i] = int(un); }\n"
        "                    }\n"
        "                }\n"
        "                if (simd_any(bad)) {\n"
        "                    if (sg_i == 0u) set_st(st, ST_RANGE);\n"
        "                    return;\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (p.has_z != 0u) {\n"
        "        for (uint idx = sg_i; idx < nn; idx += 32u) {\n"
        "            uint r = idx / n, c = idx % n;\n"
        "            z_out[ulong(b) * nn + idx] = Z[c * n + r];\n"
        "        }\n"
        "    }\n"
        "    if (sg_i == 0u && p.has_cond != 0u) {\n"
        "        float dmin1 = D[0].hi, dmax1 = D[0].hi;\n"
        "        for (uint i = 1u; i < n; i++) {\n"
        "            if (D[i].hi < dmin1) dmin1 = D[i].hi;\n"
        "            if (D[i].hi > dmax1) dmax1 = D[i].hi;\n"
        "        }\n"
        "        float cond_after = dmax1 / dmin1;\n"
        "        if (!isfinite(cond_before) || !isfinite(cond_after)) set_st(st, ST_RANGE);\n"
        "        cond_out[ulong(b) * 2u + 0u] = cond_before;\n"
        "        cond_out[ulong(b) * 2u + 1u] = cond_after;\n"
        "    }\n"
        "    float af_r = (sg_i < n) ? a_flt[ulong(b) * n + sg_i] : 0.0f;\n"
        "    float D_f = (sg_i < n) ? (D[sg_i].hi + D[sg_i].lo) : 1.0f;\n"
        "    float d_max_s = simd_max((sg_i < n) ? D_f : 0.0f);\n"
        "    int d_ex = 0;\n"
        "    if (d_max_s > 1.0e20f || d_max_s < 1.0e-20f) {\n"
        "        frexp(d_max_s, d_ex);\n"
        "        d_ex = clamp(d_ex, -120, 120);\n"
        "    }\n"
        "    float d_unscale = ldexp(1.0f, -d_ex);\n"
        "    df2 D_sc = (sg_i < n) ? df2{D[sg_i].hi * d_unscale, D[sg_i].lo * d_unscale} : df_make(1.0f);\n"
        "    df2 Dinv_j = (sg_i < n) ? df_div(df_make(1.0f), D_sc) : df_make(0.0f);\n"
        "    df2 zf_j = df_make(0.0f);\n"
        "    long z0_j = 0L;\n"
        "    bool z_bad = false;\n"
        "    for (uint c = 0u; c < n; c++) {\n"
        "        df2 term = (sg_i < n) ? df_two_prod(float(Z[c * n + sg_i]), af_r) : df_make(0.0f);\n"
        "        df2 s = simd_sum_df2(term);\n"
        "        if (sg_i == c) {\n"
        "            if (!isfinite(s.hi) || fabs(s.hi) > 1e14f) z_bad = true;\n"
        "            float r_hi = rint(s.hi);\n"
        "            df2 rem = df_sub(s, df_make(r_hi));\n"
        "            float r_lo = rint(rem.hi + rem.lo);\n"
        "            z0_j = long(r_hi) + long(r_lo);\n"
        "            zf_j = df_sub(rem, df_make(r_lo));\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(z_bad)) {\n"
        "        if (sg_i == 0u) set_st(st, ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    float Dinv_f = Dinv_j.hi + Dinv_j.lo;\n"
        "    float zf_f = zf_j.hi + zf_j.lo;\n"
        "    float dist_j = 0.0f, zb_j = zf_f, y_j = 0.0f;\n"
        "    int zc_j = 0, step_j = 0, bz0_j = 0, bz1_j = 0;\n"
        "    int lev = int(n) - 1;\n"
        "    if (sg_i == uint(lev)) {\n"
        "        float r0 = rint(zb_j);\n"
        "        zc_j = int(r0);\n"
        "        y_j = float(zc_j) - zb_j;\n"
        "        step_j = (zb_j >= r0) ? 1 : -1;\n"
        "    }\n"
        "    float best_d0 = INFINITY, best_d1 = INFINITY;\n"
        "    uint nodes = 0u, found = 0u;\n"
        "    while (nodes < p.max_nodes) {\n"
        "        nodes++;\n"
        "        float y = simd_shuffle(y_j, ushort(lev));\n"
        "        float dist_l = simd_shuffle(dist_j, ushort(lev));\n"
        "        float nd = fma(y * y, simd_shuffle(Dinv_f, ushort(lev)), dist_l);\n"
        "        if (nd < best_d1) {\n"
        "            if (lev != 0) {\n"
        "                lev--;\n"
        "                float term = (sg_i > uint(lev) && sg_i < n)\n"
        "                                 ? (L[uint(lev) * n + sg_i].hi * y_j)\n"
        "                                 : 0.0f;\n"
        "                float s_add = simd_sum(term);\n"
        "                bool s_bad = false;\n"
        "                if (sg_i == uint(lev)) {\n"
        "                    dist_j = nd;\n"
        "                    float s = zf_f + s_add;\n"
        "                    if (!isfinite(s) || fabs(s) > 1.0e9f) {\n"
        "                        s_bad = true;\n"
        "                    } else {\n"
        "                        zb_j = s;\n"
        "                        float rs = rint(s);\n"
        "                        zc_j = int(rs);\n"
        "                        y_j = float(zc_j) - s;\n"
        "                        step_j = (s >= rs) ? 1 : -1;\n"
        "                    }\n"
        "                }\n"
        "                if (simd_any(s_bad)) { found = 0u; break; }\n"
        "            } else {\n"
        "                if (nd < best_d0) {\n"
        "                    best_d1 = best_d0;\n"
        "                    bz1_j = bz0_j;\n"
        "                    best_d0 = nd;\n"
        "                    bz0_j = zc_j;\n"
        "                } else {\n"
        "                    best_d1 = nd;\n"
        "                    bz1_j = zc_j;\n"
        "                }\n"
        "                if (found < 2u) found++;\n"
        "                if (sg_i == 0u) {\n"
        "                    zc_j = clamp(zc_j + step_j, -1000000000, 1000000000);\n"
        "                    y_j = float(zc_j) - zb_j;\n"
        "                    step_j = -step_j - (step_j > 0 ? 1 : -1);\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            if (lev == int(n) - 1) break;\n"
        "            lev++;\n"
        "            if (sg_i == uint(lev)) {\n"
        "                zc_j = clamp(zc_j + step_j, -1000000000, 1000000000);\n"
        "                y_j = float(zc_j) - zb_j;\n"
        "                step_j = -step_j - (step_j > 0 ? 1 : -1);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (sg_i == 0u) max_it(st, nodes);\n"
        "    if (found < 2u || !isfinite(best_d0) || !isfinite(best_d1)) {\n"
        "        if (sg_i == 0u) set_st(st, ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    long z1_j = z0_j + long(bz0_j);\n"
        "    long z2_j = z0_j + long(bz1_j);\n"
        "    uint z1_lo = uint(ulong(z1_j) & 0xFFFFFFFFul);\n"
        "    int z1_hi = int(z1_j >> 32);\n"
        "    uint z2_lo = uint(ulong(z2_j) & 0xFFFFFFFFul);\n"
        "    int z2_hi = int(z2_j >> 32);\n"
        "    long a1 = 0L, a2 = 0L;\n"
        "    for (uint j = 0u; j < n; j++) {\n"
        "        long v1 = (long(simd_shuffle(z1_hi, ushort(j))) << 32) |\n"
        "                  long(ulong(simd_shuffle(z1_lo, ushort(j))));\n"
        "        long v2 = (long(simd_shuffle(z2_hi, ushort(j))) << 32) |\n"
        "                  long(ulong(simd_shuffle(z2_lo, ushort(j))));\n"
        "        if (sg_i < n) {\n"
        "            long uij = long(U[j * n + sg_i]);\n"
        "            a1 += uij * v1;\n"
        "            a2 += uij * v2;\n"
        "        }\n"
        "    }\n"
        "    bool a_bad = false;\n"
        "    if (sg_i < n) {\n"
        "        if (a1 < -2147483648L || a1 > 2147483647L ||\n"
        "            a2 < -2147483648L || a2 > 2147483647L) {\n"
        "            a_bad = true;\n"
        "        } else {\n"
        "            a_best[ulong(b) * n + sg_i] = int(a1);\n"
        "            if (p.has_sec != 0u) a_sec[ulong(b) * n + sg_i] = int(a2);\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(a_bad)) {\n"
        "        if (sg_i == 0u) set_st(st, ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    if (sg_i == 0u) {\n"
        "        float d0_out = best_d0 * d_unscale;\n"
        "        float d1_out = best_d1 * d_unscale;\n"
        "        if (!isfinite(d0_out) || !isfinite(d1_out)) set_st(st, ST_RANGE);\n"
        "        dist_out[ulong(b) * 2u + 0u] = d0_out;\n"
        "        dist_out[ulong(b) * 2u + 1u] = d1_out;\n"
        "        if (p.has_rat != 0u) {\n"
        "            float rat = (best_d0 > 0.0f) ? (best_d1 / best_d0) : (best_d1 > 0.0f ? 1.0e30f : 1.0f);\n"
        "            if (!isfinite(rat) || rat > 1.0e30f) rat = 1.0e30f;\n"
        "            rat_out[b] = rat;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gn_lam_sg24(device const float *a_flt [[buffer(0)]],\n"
        "                        device const float *q_a [[buffer(1)]],\n"
        "                        device int *a_best [[buffer(2)]],\n"
        "                        device int *a_sec [[buffer(3)]],\n"
        "                        device float *dist_out [[buffer(4)]],\n"
        "                        device float *rat_out [[buffer(5)]],\n"
        "                        device int *z_out [[buffer(6)]],\n"
        "                        device float *cond_out [[buffer(7)]],\n"
        "                        device GnStat *st [[buffer(8)]],\n"
        "                        constant GnLamP &p [[buffer(9)]],\n"
        "                        uint tgid [[threadgroup_position_in_grid]],\n"
        "                        uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup GnLamSgDfTg<24u> tg;\n"
        "    gn_lam_sg_df_impl<24u>(a_flt, q_a, a_best, a_sec, dist_out, rat_out,\n"
        "                           z_out, cond_out, st, p, tg, tgid, sg_i);\n"
        "}\n"
        "\n"
        "kernel void gn_lam_sg32(device const float *a_flt [[buffer(0)]],\n"
        "                        device const float *q_a [[buffer(1)]],\n"
        "                        device int *a_best [[buffer(2)]],\n"
        "                        device int *a_sec [[buffer(3)]],\n"
        "                        device float *dist_out [[buffer(4)]],\n"
        "                        device float *rat_out [[buffer(5)]],\n"
        "                        device int *z_out [[buffer(6)]],\n"
        "                        device float *cond_out [[buffer(7)]],\n"
        "                        device GnStat *st [[buffer(8)]],\n"
        "                        constant GnLamP &p [[buffer(9)]],\n"
        "                        uint tgid [[threadgroup_position_in_grid]],\n"
        "                        uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup GnLamSgDfTg<32u> tg;\n"
        "    gn_lam_sg_df_impl<32u>(a_flt, q_a, a_best, a_sec, dist_out, rat_out,\n"
        "                           z_out, cond_out, st, p, tg, tgid, sg_i);\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Pillar 6: Multi-Epoch Double-Difference RTK Baseline & RAIM\n"
        "// -------------------------------------------------------------------\n"
        "kernel void gn_rtk_val(device const float *los_all [[buffer(0)]],\n"
        "                       device const float *dd_code [[buffer(1)]],\n"
        "                       device const float *dd_phase [[buffer(2)]],\n"
        "                       device const float *sat_var [[buffer(3)]],\n"
        "                       device const float *base_e [[buffer(4)]],\n"
        "                       device GnStat *st [[buffer(5)]],\n"
        "                       constant GnRtkP &p [[buffer(6)]],\n"
        "                       uint gid [[thread_position_in_grid]],\n"
        "                       uint gsz [[threads_per_grid]]) {\n"
        "    uint loc = 0u;\n"
        "    uint S = p.S, m = S - 1u, E = p.E;\n"
        "    uint le_cnt = (p.static_los != 0u) ? 1u : E;\n"
        "    for (uint b = p.b_start + gid; b < p.b_end; b += gsz) {\n"
        "        for (uint ep = 0u; ep < le_cnt; ep++) {\n"
        "            device const float *los = (p.static_los != 0u)\n"
        "                ? (los_all + ulong(b) * S * 3u)\n"
        "                : (los_all + (ulong(b) * E + ep) * S * 3u);\n"
        "            for (uint s = 0u; s < S; s++) {\n"
        "                float x = los[s * 3u], y = los[s * 3u + 1u], z = los[s * 3u + 2u];\n"
        "                if (!isfinite(x) || !isfinite(y) || !isfinite(z)) loc |= ST_NONFINITE;\n"
        "                else if (x == 0.0f && y == 0.0f && z == 0.0f) loc |= ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "        for (uint ep = 0u; ep < E; ep++) {\n"
        "            ulong off = (ulong(b) * E + ep) * m;\n"
        "            for (uint k = 0u; k < m; k++) {\n"
        "                if (!isfinite(dd_code[off + k]) || !isfinite(dd_phase[off + k])) {\n"
        "                    loc |= ST_NONFINITE;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (p.has_svar != 0u) {\n"
        "            device const float *sv = sat_var + ulong(b) * S;\n"
        "            for (uint s = 0u; s < S; s++) {\n"
        "                if (!isfinite(sv[s])) loc |= ST_NONFINITE;\n"
        "                else if (sv[s] <= 0.0f) loc |= ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "        if (p.has_base != 0u) {\n"
        "            device const float *be = base_e + ulong(b) * 3u;\n"
        "            if (!isfinite(be[0]) || !isfinite(be[1]) || !isfinite(be[2])) loc |= ST_NONFINITE;\n"
        "            else if (be[0] == 0.0f && be[1] == 0.0f && be[2] == 0.0f) loc |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    if (loc != 0u) set_st(st, loc);\n"
        "}\n"
        "\n"

        "static inline bool chol3_inv_df2(const thread df2 A[9], thread df2 Ainv[9]) {\n"
        "    df2 L[9];\n"
        "    for (int i = 0; i < 9; i++) L[i] = df_make(0.0f);\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        for (int j = 0; j <= i; j++) {\n"
        "            df2 s = A[i * 3 + j];\n"
        "            for (int k = 0; k < j; k++) s = df_sub(s, df_mul(L[i * 3 + k], L[j * 3 + k]));\n"
        "            if (i == j) {\n"
        "                if (!(s.hi > 1e-18f) || !isfinite(s.hi)) return false;\n"
        "                L[i * 3 + i] = df_sqrt(s);\n"
        "            } else {\n"
        "                L[i * 3 + j] = df_div(s, L[j * 3 + j]);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (int col = 0; col < 3; col++) {\n"
        "        df2 y[3], x[3];\n"
        "        for (int i = 0; i < 3; i++) {\n"
        "            df2 s = (i == col) ? df_make(1.0f) : df_make(0.0f);\n"
        "            for (int k = 0; k < i; k++) s = df_sub(s, df_mul(L[i * 3 + k], y[k]));\n"
        "            y[i] = df_div(s, L[i * 3 + i]);\n"
        "        }\n"
        "        for (int i = 2; i >= 0; i--) {\n"
        "            df2 s = y[i];\n"
        "            for (int k = i + 1; k < 3; k++) s = df_sub(s, df_mul(L[k * 3 + i], x[k]));\n"
        "            x[i] = df_div(s, L[i * 3 + i]);\n"
        "        }\n"
        "        for (int i = 0; i < 3; i++) Ainv[i * 3 + col] = x[i];\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "// 1-simdgroup (TG=32) per batch RTK float/fixed Schur solver + RAIM.\n"
        "// Exploits O(m) rank-1 Sherman-Morrison W_dd*x via simd_sum!\n"
        "template <uint MMAX>\n"
        "struct GnRtkTg {\n"
        "    df2 Saa[MMAX * MMAX];\n"
        "    df2 Nba[3u * MMAX];\n"
        "    df2 Mba[3u * MMAX];\n"
        "    df2 H0[3u * MMAX];\n"
        "    df2 WH0[3u * MMAX];\n"
        "    df2 wi[MMAX + 1u];\n"
        "    df2 ga[MMAX], rhs_a[MMAX], a_hat[MMAX], yp0[MMAX], vres[MMAX];\n"
        "    df2 Nbb[9], Nbb_inv[9], Nbb_c[9], P_code[9], gb[3], gb_c[3], b0_v[3];\n"
        "    uint ok_flag;\n"
        "};\n"
        "\n"
        "template <uint MMAX>\n"
        "static inline void gn_rtk_sg_impl(device const float *los_all,\n"
        "                                  device const float *dd_code,\n"
        "                                  device const float *dd_phase,\n"
        "                                  device const float *sat_var,\n"
        "                                  device const float *base_e,\n"
        "                                  device const int *a_fix_in,\n"
        "                                  device float *b_flt_out,\n"
        "                                  device float *b_fix_out,\n"
        "                                  device float *a_flt_out,\n"
        "                                  device int *a_fix_out,\n"
        "                                  device float *q_a_out,\n"
        "                                  device float *raim_out,\n"
        "                                  device uint *fidx_out,\n"
        "                                  device float *wtest_out,\n"
        "                                  device float *tmp_af,\n"
        "                                  device float *tmp_qa,\n"
        "                                  device float *tmp_mba,\n"
        "                                  device GnStat *st,\n"
        "                                  constant GnRtkP &p,\n"
        "                                  threadgroup GnRtkTg<MMAX> &tg,\n"
        "                                  uint tgid, uint sg_i) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b = p.b_start + tgid;\n"
        "    if (b >= p.b_end) return;\n"
        "    uint S = p.S, m = S - 1u, E = p.E;\n"
        "    df2 lam = df_make(p.lam);\n"
        "    df2 wp_s = df_make(p.inv_var_p);\n"
        "    df2 wph_s = df_make(p.inv_var_phi);\n"
        "    df2 w_both = df_add(wp_s, wph_s);\n"
        "    df2 lam_wph = df_mul(lam, wph_s);\n"
        "\n"
        "    threadgroup df2 *Saa = tg.Saa;\n"
        "    threadgroup df2 *Nba = tg.Nba;\n"
        "    threadgroup df2 *Mba = tg.Mba;\n"
        "    threadgroup df2 *H0 = tg.H0;\n"
        "    threadgroup df2 *WH0 = tg.WH0;\n"
        "    threadgroup df2 *wi = tg.wi;\n"
        "    threadgroup df2 *ga = tg.ga, *rhs_a = tg.rhs_a, *a_hat = tg.a_hat;\n"
        "    threadgroup df2 *yp0 = tg.yp0, *vres = tg.vres;\n"
        "    threadgroup df2 *Nbb = tg.Nbb, *Nbb_inv = tg.Nbb_inv;\n"
        "    threadgroup df2 *Nbb_c = tg.Nbb_c, *P_code = tg.P_code;\n"
        "    threadgroup df2 *gb = tg.gb, *gb_c = tg.gb_c, *b0_v = tg.b0_v;\n"
        "    threadgroup uint &ok_flag = tg.ok_flag;\n"
        "\n"
        "    // Rank-1 Sherman-Morrison weights wi[0..S-1] and wsum\n"
        "    if (sg_i < S) {\n"
        "        float v = (p.has_svar != 0u) ? sat_var[ulong(b) * S + sg_i] : 1.0f;\n"
        "        wi[sg_i] = df_div(df_make(1.0f), df_make(v));\n"
        "    }\n"
        "    if (sg_i < m) {\n"
        "        Nba[sg_i] = df_make(0.0f);\n"
        "        Nba[m + sg_i] = df_make(0.0f);\n"
        "        Nba[2u * m + sg_i] = df_make(0.0f);\n"
        "        ga[sg_i] = df_make(0.0f);\n"
        "    }\n"
        "    if (sg_i < 9u) {\n"
        "        Nbb[sg_i] = df_make(0.0f);\n"
        "        Nbb_c[sg_i] = df_make(0.0f);\n"
        "    }\n"
        "    if (sg_i < 3u) { gb[sg_i] = df_make(0.0f); gb_c[sg_i] = df_make(0.0f); }\n"
        "    if (sg_i == 0u) ok_flag = 1u;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Exact df2 wsum across S weights (computed identically on all lanes)\n"
        "    df2 wsum = df_make(0.0f);\n"
        "    for (uint s = 0u; s < S; s++) wsum = df_add(wsum, wi[s]);\n"
        "    df2 inv_wsum = df_div(df_make(1.0f), wsum);\n"
        "\n"
        "    // Accumulate multi-epoch normal equations using O(m) rank-1 Wdd*x & parallel simdgroup sums\n"
        "    df2 l_n00 = df_make(0.0f), l_n01 = df_make(0.0f), l_n02 = df_make(0.0f);\n"
        "    df2 l_n11 = df_make(0.0f), l_n12 = df_make(0.0f), l_n22 = df_make(0.0f);\n"
        "    df2 l_gb0 = df_make(0.0f), l_gb1 = df_make(0.0f), l_gb2 = df_make(0.0f);\n"
        "    df2 l_c00 = df_make(0.0f), l_c01 = df_make(0.0f), l_c02 = df_make(0.0f);\n"
        "    df2 l_c11 = df_make(0.0f), l_c12 = df_make(0.0f), l_c22 = df_make(0.0f);\n"
        "    df2 l_gc0 = df_make(0.0f), l_gc1 = df_make(0.0f), l_gc2 = df_make(0.0f);\n"
        "    for (uint ep = 0u; ep < E; ep++) {\n"
        "        device const float *los = (p.static_los != 0u)\n"
        "            ? (los_all + ulong(b) * S * 3u)\n"
        "            : (los_all + (ulong(b) * E + ep) * S * 3u);\n"
        "        float e0x = los[0], e0y = los[1], e0z = los[2];\n"
        "        float n0 = norm3_safe(e0x, e0y, e0z);\n"
        "        df2 u0x = df_div(df_make(e0x), df_make(n0));\n"
        "        df2 u0y = df_div(df_make(e0y), df_make(n0));\n"
        "        df2 u0z = df_div(df_make(e0z), df_make(n0));\n"
        "\n"
        "        df2 h0 = df_make(0.0f), h1 = df_make(0.0f), h2 = df_make(0.0f);\n"
        "        df2 yp = df_make(0.0f), yph = df_make(0.0f), wk = df_make(0.0f);\n"
        "        if (sg_i < m) {\n"
        "            float ex = los[(sg_i + 1u) * 3u + 0u];\n"
        "            float ey = los[(sg_i + 1u) * 3u + 1u];\n"
        "            float ez = los[(sg_i + 1u) * 3u + 2u];\n"
        "            float nk = norm3_safe(ex, ey, ez);\n"
        "            h0 = df_sub(u0x, df_div(df_make(ex), df_make(nk)));\n"
        "            h1 = df_sub(u0y, df_div(df_make(ey), df_make(nk)));\n"
        "            h2 = df_sub(u0z, df_div(df_make(ez), df_make(nk)));\n"
        "            ulong off = (ulong(b) * E + ep) * m + sg_i;\n"
        "            yp = df_make(dd_code[off]);\n"
        "            yph = df_make(dd_phase[off]);\n"
        "            wk = wi[sg_i + 1u];\n"
        "            if (ep == 0u) {\n"
        "                H0[sg_i] = h0; H0[m + sg_i] = h1; H0[2u * m + sg_i] = h2;\n"
        "                yp0[sg_i] = yp;\n"
        "            }\n"
        "        }\n"
        "        df2 sh0 = df_mul(simd_sum_df2(df_mul(wk, h0)), inv_wsum);\n"
        "        df2 sh1 = df_mul(simd_sum_df2(df_mul(wk, h1)), inv_wsum);\n"
        "        df2 sh2 = df_mul(simd_sum_df2(df_mul(wk, h2)), inv_wsum);\n"
        "        df2 syp = df_mul(simd_sum_df2(df_mul(wk, yp)), inv_wsum);\n"
        "        df2 syph = df_mul(simd_sum_df2(df_mul(wk, yph)), inv_wsum);\n"
        "\n"
        "        if (sg_i < m) {\n"
        "            df2 wh0 = df_mul(wk, df_sub(h0, sh0));\n"
        "            df2 wh1 = df_mul(wk, df_sub(h1, sh1));\n"
        "            df2 wh2 = df_mul(wk, df_sub(h2, sh2));\n"
        "            df2 wyp = df_mul(wk, df_sub(yp, syp));\n"
        "            df2 wyph = df_mul(wk, df_sub(yph, syph));\n"
        "            Nba[sg_i] = df_add(Nba[sg_i], df_mul(lam_wph, wh0));\n"
        "            Nba[m + sg_i] = df_add(Nba[m + sg_i], df_mul(lam_wph, wh1));\n"
        "            Nba[2u * m + sg_i] = df_add(Nba[2u * m + sg_i], df_mul(lam_wph, wh2));\n"
        "            ga[sg_i] = df_add(ga[sg_i], df_mul(lam_wph, wyph));\n"
        "            df2 t00 = df_mul(h0, wh0), t01 = df_mul(h0, wh1), t02 = df_mul(h0, wh2);\n"
        "            df2 t11 = df_mul(h1, wh1), t12 = df_mul(h1, wh2), t22 = df_mul(h2, wh2);\n"
        "            l_n00 = df_add(l_n00, df_mul(w_both, t00));\n"
        "            l_n01 = df_add(l_n01, df_mul(w_both, t01));\n"
        "            l_n02 = df_add(l_n02, df_mul(w_both, t02));\n"
        "            l_n11 = df_add(l_n11, df_mul(w_both, t11));\n"
        "            l_n12 = df_add(l_n12, df_mul(w_both, t12));\n"
        "            l_n22 = df_add(l_n22, df_mul(w_both, t22));\n"
        "            df2 rb = df_add(df_mul(wp_s, wyp), df_mul(wph_s, wyph));\n"
        "            l_gb0 = df_add(l_gb0, df_mul(h0, rb));\n"
        "            l_gb1 = df_add(l_gb1, df_mul(h1, rb));\n"
        "            l_gb2 = df_add(l_gb2, df_mul(h2, rb));\n"
        "            if (ep == 0u) {\n"
        "                l_c00 = df_mul(wp_s, t00); l_c01 = df_mul(wp_s, t01); l_c02 = df_mul(wp_s, t02);\n"
        "                l_c11 = df_mul(wp_s, t11); l_c12 = df_mul(wp_s, t12); l_c22 = df_mul(wp_s, t22);\n"
        "                df2 rbc = df_mul(wp_s, wyp);\n"
        "                l_gc0 = df_mul(h0, rbc); l_gc1 = df_mul(h1, rbc); l_gc2 = df_mul(h2, rbc);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    df2 s_n00 = simd_sum_df2(l_n00), s_n01 = simd_sum_df2(l_n01), s_n02 = simd_sum_df2(l_n02);\n"
        "    df2 s_n11 = simd_sum_df2(l_n11), s_n12 = simd_sum_df2(l_n12), s_n22 = simd_sum_df2(l_n22);\n"
        "    df2 s_gb0 = simd_sum_df2(l_gb0), s_gb1 = simd_sum_df2(l_gb1), s_gb2 = simd_sum_df2(l_gb2);\n"
        "    df2 s_c00 = simd_sum_df2(l_c00), s_c01 = simd_sum_df2(l_c01), s_c02 = simd_sum_df2(l_c02);\n"
        "    df2 s_c11 = simd_sum_df2(l_c11), s_c12 = simd_sum_df2(l_c12), s_c22 = simd_sum_df2(l_c22);\n"
        "    df2 s_gc0 = simd_sum_df2(l_gc0), s_gc1 = simd_sum_df2(l_gc1), s_gc2 = simd_sum_df2(l_gc2);\n"
        "    if (sg_i == 0u) {\n"
        "        Nbb[0] = s_n00; Nbb[1] = s_n01; Nbb[2] = s_n02;\n"
        "        Nbb[4] = s_n11; Nbb[5] = s_n12; Nbb[8] = s_n22;\n"
        "        gb[0] = s_gb0; gb[1] = s_gb1; gb[2] = s_gb2;\n"
        "        Nbb_c[0] = s_c00; Nbb_c[1] = s_c01; Nbb_c[2] = s_c02;\n"
        "        Nbb_c[4] = s_c11; Nbb_c[5] = s_c12; Nbb_c[8] = s_c22;\n"
        "        gb_c[0] = s_gc0; gb_c[1] = s_gc1; gb_c[2] = s_gc2;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Invert 3x3 Nbb and Nbb_c on sg_i 0\n"
        "    if (sg_i == 0u) {\n"
        "        Nbb[3] = Nbb[1]; Nbb[6] = Nbb[2]; Nbb[7] = Nbb[5];\n"
        "        Nbb_c[3] = Nbb_c[1]; Nbb_c[6] = Nbb_c[2]; Nbb_c[7] = Nbb_c[5];\n"
        "        df2 n1[9], i1[9], n2[9], i2[9];\n"
        "        for (int k = 0; k < 9; k++) { n1[k] = Nbb[k]; n2[k] = Nbb_c[k]; }\n"
        "        if (!chol3_inv_df2(n1, i1) || !chol3_inv_df2(n2, i2)) {\n"
        "            ok_flag = 0u;\n"
        "        } else {\n"
        "            for (int k = 0; k < 9; k++) { Nbb_inv[k] = i1[k]; P_code[k] = i2[k]; }\n"
        "            for (int r = 0; r < 3; r++) {\n"
        "                b0_v[r] = df_add(df_add(df_mul(i1[r * 3 + 0], gb[0]),\n"
        "                                        df_mul(i1[r * 3 + 1], gb[1])),\n"
        "                                 df_mul(i1[r * 3 + 2], gb[2]));\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (ok_flag == 0u) {\n"
        "        if (sg_i == 0u) set_st(st, ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // Mba = Nbb_inv * Nba (3 x m) and rhs_a = ga - Nba^T * b0_v\n"
        "    if (sg_i < m) {\n"
        "        df2 n0 = Nba[sg_i], n1 = Nba[m + sg_i], n2 = Nba[2u * m + sg_i];\n"
        "        for (uint r = 0u; r < 3u; r++) {\n"
        "            Mba[r * m + sg_i] = df_add(df_add(df_mul(Nbb_inv[r * 3u + 0u], n0),\n"
        "                                              df_mul(Nbb_inv[r * 3u + 1u], n1)),\n"
        "                                       df_mul(Nbb_inv[r * 3u + 2u], n2));\n"
        "        }\n"
        "        df2 bt = df_add(df_add(df_mul(n0, b0_v[0]), df_mul(n1, b0_v[1])),\n"
        "                        df_mul(n2, b0_v[2]));\n"
        "        rhs_a[sg_i] = df_sub(ga[sg_i], bt);\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Assemble Schur complement Saa = c_aa * Wdd - Nba^T * Mba (m x m)\n"
        "    df2 c_aa = df_mul(df_mul_f(df_mul(lam, lam), float(E)), wph_s);\n"
        "    uint mm = m * m;\n"
        "    for (uint idx = sg_i; idx < mm; idx += 32u) {\n"
        "        uint r = idx / m, c = idx % m;\n"
        "        df2 wrc = df_mul(df_mul(wi[r + 1u], wi[c + 1u]), df2{-inv_wsum.hi, -inv_wsum.lo});\n"
        "        if (r == c) wrc = df_add(wrc, wi[r + 1u]);\n"
        "        df2 t = df_add(df_add(df_mul(Nba[r], Mba[c]),\n"
        "                              df_mul(Nba[m + r], Mba[m + c])),\n"
        "                       df_mul(Nba[2u * m + r], Mba[2u * m + c]));\n"
        "        Saa[idx] = df_sub(df_mul(c_aa, wrc), t);\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // In-place m x m df2 Cholesky of Saa (lower triangle stored in Saa)\n"
        "    for (uint j = 0u; j < m; j++) {\n"
        "        if (sg_i == 0u) {\n"
        "            df2 s = Saa[j * m + j];\n"
        "            for (uint k = 0u; k < j; k++) {\n"
        "                df2 ljk = Saa[j * m + k];\n"
        "                s = df_sub(s, df_mul(ljk, ljk));\n"
        "            }\n"
        "            if (!(s.hi > 1e-18f) || !isfinite(s.hi)) ok_flag = 0u;\n"
        "            else Saa[j * m + j] = df_sqrt(s);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (ok_flag == 0u) {\n"
        "            if (sg_i == 0u) set_st(st, ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        df2 ljj = Saa[j * m + j];\n"
        "        if (sg_i > j && sg_i < m) {\n"
        "            df2 s = Saa[sg_i * m + j];\n"
        "            for (uint k = 0u; k < j; k++) {\n"
        "                s = df_sub(s, df_mul(Saa[sg_i * m + k], Saa[j * m + k]));\n"
        "            }\n"
        "            Saa[sg_i * m + j] = df_div(s, ljj);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // Forward/back solve L * L^T * a_hat = rhs_a on sg_i 0\n"
        "    if (sg_i == 0u) {\n"
        "        for (uint i = 0u; i < m; i++) {\n"
        "            df2 s = rhs_a[i];\n"
        "            for (uint k = 0u; k < i; k++) s = df_sub(s, df_mul(Saa[i * m + k], a_hat[k]));\n"
        "            a_hat[i] = df_div(s, Saa[i * m + i]);\n"
        "        }\n"
        "        for (int i = int(m) - 1; i >= 0; i--) {\n"
        "            df2 s = a_hat[i];\n"
        "            for (uint k = uint(i) + 1u; k < m; k++) {\n"
        "                s = df_sub(s, df_mul(Saa[k * m + uint(i)], a_hat[k]));\n"
        "            }\n"
        "            a_hat[i] = df_div(s, Saa[uint(i) * m + uint(i)]);\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Compute Q_a = Saa^{-1} in hardware FP32 across lanes (Saa already factored in df2)\n"
        "    if (p.has_qa_out != 0u || p.has_afix_in == 0u) {\n"
        "        if (sg_i < m) {\n"
        "            float col[MMAX];\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float s = (i == sg_i) ? 1.0f : 0.0f;\n"
        "                for (uint k = 0u; k < i; k++) s = fma(-Saa[i * m + k].hi, col[k], s);\n"
        "                col[i] = s / Saa[i * m + i].hi;\n"
        "            }\n"
        "            for (int i = int(m) - 1; i >= 0; i--) {\n"
        "                float s = col[i];\n"
        "                for (uint k = uint(i) + 1u; k < m; k++) {\n"
        "                    s = fma(-Saa[k * m + uint(i)].hi, col[k], s);\n"
        "                }\n"
        "                col[i] = s / Saa[uint(i) * m + uint(i)].hi;\n"
        "            }\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                if (p.has_qa_out != 0u) q_a_out[ulong(b) * mm + i * m + sg_i] = col[i];\n"
        "                if (p.has_afix_in == 0u) tmp_qa[ulong(tgid) * mm + i * m + sg_i] = col[i];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Float baseline b_hat = b0_v - Mba * a_hat, and fixed baseline if a_fix_in != NULL\n"
        "    if (sg_i < 3u) {\n"
        "        df2 bh = b0_v[sg_i];\n"
        "        for (uint c = 0u; c < m; c++) bh = df_sub(bh, df_mul(Mba[sg_i * m + c], a_hat[c]));\n"
        "        float bhf = bh.hi + bh.lo;\n"
        "        if (!isfinite(bhf)) set_st(st, ST_RANGE);\n"
        "        b_flt_out[ulong(b) * 3u + sg_i] = bhf;\n"
        "        if (p.has_afix_in != 0u) {\n"
        "            df2 bf = bh;\n"
        "            for (uint c = 0u; c < m; c++) {\n"
        "                df2 af_c = df_make(float(a_fix_in[ulong(b) * m + c]));\n"
        "                bf = df_add(bf, df_mul(Mba[sg_i * m + c], df_sub(a_hat[c], af_c)));\n"
        "            }\n"
        "            float bff = bf.hi + bf.lo;\n"
        "            if (!isfinite(bff)) set_st(st, ST_RANGE);\n"
        "            b_fix_out[ulong(b) * 3u + sg_i] = bff;\n"
        "        }\n"
        "    }\n"
        "    if (sg_i < m) {\n"
        "        float ahf = a_hat[sg_i].hi + a_hat[sg_i].lo;\n"
        "        if (!isfinite(ahf)) set_st(st, ST_RANGE);\n"
        "        if (p.has_aflt_out != 0u) a_flt_out[ulong(b) * m + sg_i] = ahf;\n"
        "        if (p.has_afix_in != 0u) {\n"
        "            if (p.has_afix_out != 0u) {\n"
        "                a_fix_out[ulong(b) * m + sg_i] = a_fix_in[ulong(b) * m + sg_i];\n"
        "            }\n"
        "        } else {\n"
        "            tmp_af[ulong(tgid) * m + sg_i] = ahf;\n"
        "            for (uint r = 0u; r < 3u; r++) {\n"
        "                tmp_mba[ulong(tgid) * 3u * m + r * m + sg_i] =\n"
        "                    Mba[r * m + sg_i].hi + Mba[r * m + sg_i].lo;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Parallel simdgroup RAIM on epoch-0 double-difference code observations\n"
        "    {\n"
        "        float pc[9], gbc[3];\n"
        "        for (int k = 0; k < 9; k++) pc[k] = P_code[k].hi + P_code[k].lo;\n"
        "        for (int r = 0; r < 3; r++) gbc[r] = gb_c[r].hi + gb_c[r].lo;\n"
        "        float bp0 = pc[0] * gbc[0] + pc[1] * gbc[1] + pc[2] * gbc[2];\n"
        "        float bp1 = pc[3] * gbc[0] + pc[4] * gbc[1] + pc[5] * gbc[2];\n"
        "        float bp2 = pc[6] * gbc[0] + pc[7] * gbc[1] + pc[8] * gbc[2];\n"
        "        float h0k = 0.0f, h1k = 0.0f, h2k = 0.0f, vk = 0.0f, wkf = 0.0f;\n"
        "        if (sg_i < m) {\n"
        "            h0k = H0[sg_i].hi; h1k = H0[m + sg_i].hi; h2k = H0[2u * m + sg_i].hi;\n"
        "            vk = yp0[sg_i].hi - (h0k * bp0 + h1k * bp1 + h2k * bp2);\n"
        "            wkf = wi[sg_i + 1u].hi;\n"
        "        }\n"
        "        float inv_wsf = inv_wsum.hi;\n"
        "        float sv = simd_sum(wkf * vk) * inv_wsf;\n"
        "        float sh0 = simd_sum(wkf * h0k) * inv_wsf;\n"
        "        float sh1 = simd_sum(wkf * h1k) * inv_wsf;\n"
        "        float sh2 = simd_sum(wkf * h2k) * inv_wsf;\n"
        "\n"
        "        float R_enu[9] = {1,0,0, 0,1,0, 0,0,1};\n"
        "        if (p.has_base != 0u) {\n"
        "            device const float *be = base_e + ulong(b) * 3u;\n"
        "            float lat, lon, h;\n"
        "            ecef_to_geodetic_df2(df_make(be[0]), df_make(be[1]), df_make(be[2]), lat, lon, h);\n"
        "            enu_rot_f(lat, lon, R_enu);\n"
        "        }\n"
        "        float wp_f = p.inv_var_p;\n"
        "        float c2_k = 0.0f, wk_stat = 0.0f, hs = 0.0f, vs = 0.0f;\n"
        "        if (sg_i < m) {\n"
        "            float wvk = wp_f * wkf * (vk - sv);\n"
        "            c2_k = vk * wvk;\n"
        "            float a0 = wp_f * wkf * (h0k - sh0);\n"
        "            float a1 = wp_f * wkf * (h1k - sh1);\n"
        "            float a2 = wp_f * wkf * (h2k - sh2);\n"
        "            float k0 = pc[0] * a0 + pc[1] * a1 + pc[2] * a2;\n"
        "            float k1 = pc[3] * a0 + pc[4] * a1 + pc[5] * a2;\n"
        "            float k2 = pc[6] * a0 + pc[7] * a1 + pc[8] * a2;\n"
        "            float quad = a0 * k0 + a1 * k1 + a2 * k2;\n"
        "            float wp_kk = wp_f * (wkf - wkf * wkf * inv_wsf);\n"
        "            float mkk = wp_kk - quad;\n"
        "            if (mkk > 1e-12f * wp_kk) {\n"
        "                float smkk = sqrt(mkk);\n"
        "                wk_stat = fabs(wvk) / smkk;\n"
        "                float ke = R_enu[0] * k0 + R_enu[1] * k1 + R_enu[2] * k2;\n"
        "                float kn = R_enu[3] * k0 + R_enu[4] * k1 + R_enu[5] * k2;\n"
        "                float ku = R_enu[6] * k0 + R_enu[7] * k1 + R_enu[8] * k2;\n"
        "                hs = hypot2_safe(ke, kn) / smkk;\n"
        "                vs = fabs(ku) / smkk;\n"
        "            }\n"
        "            if (p.has_wtest != 0u) {\n"
        "                if (!isfinite(wk_stat)) set_st(st, ST_RANGE);\n"
        "                wtest_out[ulong(b) * m + sg_i] = wk_stat;\n"
        "            }\n"
        "        }\n"
        "        float c2_sum = simd_sum(c2_k);\n"
        "        float c2f = (isfinite(c2_sum) && c2_sum > 0.0f) ? c2_sum : (isfinite(c2_sum) ? 0.0f : INFINITY);\n"
        "        float max_hs = simd_max(hs);\n"
        "        float max_vs = simd_max(vs);\n"
        "        float mw = (sg_i < m) ? wk_stat : -1.0f;\n"
        "        uint mwi = sg_i;\n"
        "        for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "            float ow = simd_shuffle_down(mw, off);\n"
        "            uint oi = simd_shuffle_down(mwi, off);\n"
        "            if (ow > mw || (ow == mw && oi < mwi)) { mw = ow; mwi = oi; }\n"
        "        }\n"
        "        if (sg_i == 0u) {\n"
        "            float max_w = mw > 0.0f ? mw : 0.0f;\n"
        "            float hpl = max_hs * p.pbias, vpl = max_vs * p.pbias;\n"
        "            if (!isfinite(c2f) || !isfinite(max_w) || !isfinite(hpl) || !isfinite(vpl)) {\n"
        "                set_st(st, ST_RANGE);\n"
        "            }\n"
        "            uint fid = (c2f > p.chi2_th) ? mwi : NO_FAULT;\n"
        "            if (fid != NO_FAULT) add_aux(st, 1u);\n"
        "            device float *ro = raim_out + ulong(b) * 4u;\n"
        "            ro[0] = c2f; ro[1] = max_w; ro[2] = hpl; ro[3] = vpl;\n"
        "            if (p.has_fidx != 0u) fidx_out[b] = fid;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gn_rtk_sg12(device const float *los_all [[buffer(0)]],\n"
        "                        device const float *dd_code [[buffer(1)]],\n"
        "                        device const float *dd_phase [[buffer(2)]],\n"
        "                        device const float *sat_var [[buffer(3)]],\n"
        "                        device const float *base_e [[buffer(4)]],\n"
        "                        device const int *a_fix_in [[buffer(5)]],\n"
        "                        device float *b_flt_out [[buffer(6)]],\n"
        "                        device float *b_fix_out [[buffer(7)]],\n"
        "                        device float *a_flt_out [[buffer(8)]],\n"
        "                        device int *a_fix_out [[buffer(9)]],\n"
        "                        device float *q_a_out [[buffer(10)]],\n"
        "                        device float *raim_out [[buffer(11)]],\n"
        "                        device uint *fidx_out [[buffer(12)]],\n"
        "                        device float *wtest_out [[buffer(13)]],\n"
        "                        device float *tmp_af [[buffer(14)]],\n"
        "                        device float *tmp_qa [[buffer(15)]],\n"
        "                        device float *tmp_mba [[buffer(16)]],\n"
        "                        device GnStat *st [[buffer(17)]],\n"
        "                        constant GnRtkP &p [[buffer(18)]],\n"
        "                        uint tgid [[threadgroup_position_in_grid]],\n"
        "                        uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup GnRtkTg<12u> tg;\n"
        "    gn_rtk_sg_impl<12u>(los_all, dd_code, dd_phase, sat_var, base_e, a_fix_in,\n"
        "                        b_flt_out, b_fix_out, a_flt_out, a_fix_out, q_a_out,\n"
        "                        raim_out, fidx_out, wtest_out, tmp_af, tmp_qa, tmp_mba,\n"
        "                        st, p, tg, tgid, sg_i);\n"
        "}\n"
        "\n"
        "kernel void gn_rtk_sg16(device const float *los_all [[buffer(0)]],\n"
        "                        device const float *dd_code [[buffer(1)]],\n"
        "                        device const float *dd_phase [[buffer(2)]],\n"
        "                        device const float *sat_var [[buffer(3)]],\n"
        "                        device const float *base_e [[buffer(4)]],\n"
        "                        device const int *a_fix_in [[buffer(5)]],\n"
        "                        device float *b_flt_out [[buffer(6)]],\n"
        "                        device float *b_fix_out [[buffer(7)]],\n"
        "                        device float *a_flt_out [[buffer(8)]],\n"
        "                        device int *a_fix_out [[buffer(9)]],\n"
        "                        device float *q_a_out [[buffer(10)]],\n"
        "                        device float *raim_out [[buffer(11)]],\n"
        "                        device uint *fidx_out [[buffer(12)]],\n"
        "                        device float *wtest_out [[buffer(13)]],\n"
        "                        device float *tmp_af [[buffer(14)]],\n"
        "                        device float *tmp_qa [[buffer(15)]],\n"
        "                        device float *tmp_mba [[buffer(16)]],\n"
        "                        device GnStat *st [[buffer(17)]],\n"
        "                        constant GnRtkP &p [[buffer(18)]],\n"
        "                        uint tgid [[threadgroup_position_in_grid]],\n"
        "                        uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup GnRtkTg<16u> tg;\n"
        "    gn_rtk_sg_impl<16u>(los_all, dd_code, dd_phase, sat_var, base_e, a_fix_in,\n"
        "                        b_flt_out, b_fix_out, a_flt_out, a_fix_out, q_a_out,\n"
        "                        raim_out, fidx_out, wtest_out, tmp_af, tmp_qa, tmp_mba,\n"
        "                        st, p, tg, tgid, sg_i);\n"
        "}\n"
        "\n"
        "kernel void gn_rtk_sg32(device const float *los_all [[buffer(0)]],\n"
        "                        device const float *dd_code [[buffer(1)]],\n"
        "                        device const float *dd_phase [[buffer(2)]],\n"
        "                        device const float *sat_var [[buffer(3)]],\n"
        "                        device const float *base_e [[buffer(4)]],\n"
        "                        device const int *a_fix_in [[buffer(5)]],\n"
        "                        device float *b_flt_out [[buffer(6)]],\n"
        "                        device float *b_fix_out [[buffer(7)]],\n"
        "                        device float *a_flt_out [[buffer(8)]],\n"
        "                        device int *a_fix_out [[buffer(9)]],\n"
        "                        device float *q_a_out [[buffer(10)]],\n"
        "                        device float *raim_out [[buffer(11)]],\n"
        "                        device uint *fidx_out [[buffer(12)]],\n"
        "                        device float *wtest_out [[buffer(13)]],\n"
        "                        device float *tmp_af [[buffer(14)]],\n"
        "                        device float *tmp_qa [[buffer(15)]],\n"
        "                        device float *tmp_mba [[buffer(16)]],\n"
        "                        device GnStat *st [[buffer(17)]],\n"
        "                        constant GnRtkP &p [[buffer(18)]],\n"
        "                        uint tgid [[threadgroup_position_in_grid]],\n"
        "                        uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup GnRtkTg<32u> tg;\n"
        "    gn_rtk_sg_impl<32u>(los_all, dd_code, dd_phase, sat_var, base_e, a_fix_in,\n"
        "                        b_flt_out, b_fix_out, a_flt_out, a_fix_out, q_a_out,\n"
        "                        raim_out, fidx_out, wtest_out, tmp_af, tmp_qa, tmp_mba,\n"
        "                        st, p, tg, tgid, sg_i);\n"
        "}\n"
        "\n"
        "// Finalize b_fix = b_hat + Mba * (a_hat - a_fix) after internal LAMBDA.\n"
        "kernel void gn_rtk_fix_update(device const float *b_flt [[buffer(0)]],\n"
        "                              device const float *tmp_af [[buffer(1)]],\n"
        "                              device const float *tmp_mba [[buffer(2)]],\n"
        "                              device const int *tmp_afix [[buffer(3)]],\n"
        "                              device float *b_fix_out [[buffer(4)]],\n"
        "                              device int *a_fix_out [[buffer(5)]],\n"
        "                              device GnStat *st [[buffer(6)]],\n"
        "                              constant GnRtkP &p [[buffer(7)]],\n"
        "                              uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b = p.b_start + gid;\n"
        "    if (b >= p.b_end) return;\n"
        "    uint m = p.S - 1u;\n"
        "    device const float *af = tmp_af + ulong(gid) * m;\n"
        "    device const float *mba = tmp_mba + ulong(gid) * 3u * m;\n"
        "    device const int *afix = tmp_afix + ulong(gid) * m;\n"
        "    for (uint r = 0u; r < 3u; r++) {\n"
        "        float s = b_flt[ulong(b) * 3u + r];\n"
        "        for (uint c = 0u; c < m; c++) {\n"
        "            s += mba[r * m + c] * (af[c] - float(afix[c]));\n"
        "        }\n"
        "        if (!isfinite(s)) set_st(st, ST_RANGE);\n"
        "        b_fix_out[ulong(b) * 3u + r] = s;\n"
        "    }\n"
        "    if (p.has_afix_out != 0u) {\n"
        "        for (uint c = 0u; c < m; c++) {\n"
        "            a_fix_out[ulong(b) * m + c] = afix[c];\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-Device Pipeline Cache, Scratch Pool, Context & HETERO Calibration
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_SUMMARY_F32,
    K_ACQ_VAL,
    K_ACQ_PRN_2K,
    K_ACQ_IQ_2K,
    K_ACQ_CORR_2K,
    K_ACQ_PRN_4K,
    K_ACQ_IQ_4K,
    K_ACQ_CORR_4K,
    K_ACQ_PRN_8K,
    K_ACQ_IQ_8K,
    K_ACQ_CORR_8K,
    K_FFT_4STEP_P1,
    K_FFT_4STEP_P2,
    K_ACQ_BLUE_PREP,
    K_ACQ_PREP_PRN_G,
    K_ACQ_PREP_IQ_G,
    K_ACQ_BLUE_CMUL,
    K_ACQ_BLUE_FINISH,
    K_ACQ_CONJ,
    K_ACQ_GMEM_MUL,
    K_ACQ_GMEM_ACCUM,
    K_ACQ_GMEM_PEAKS,
    K_ACQ_PEAK_RED,
    K_TRACK_VAL,
    K_TRACK_SOLVE,
    K_EPHEM_VAL,
    K_EPHEM_RX_PREP,
    K_EPHEM_SOLVE,
    K_PVT_VAL,
    K_PVT_SOLVE,
    K_LAM_VAL,
    K_LAM_SG12,
    K_LAM_SG16,
    K_LAM_SG24,
    K_LAM_SG32,
    K_RTK_VAL,
    K_RTK_SG12,
    K_RTK_SG16,
    K_RTK_SG32,
    K_RTK_FIX_UPD,
    K_COUNT
};

static const char *const k_gn_names[K_COUNT] = {
    "gn_zero_u32",       "gn_summary_f32",      "gn_acq_val",
    "gn_acq_prn_2k",     "gn_acq_iq_2k",        "gn_acq_corr_2k",
    "gn_acq_prn_4k",     "gn_acq_iq_4k",        "gn_acq_corr_4k",
    "gn_acq_prn_8k",     "gn_acq_iq_8k",        "gn_acq_corr_8k",
    "gn_fft_4step_p1",   "gn_fft_4step_p2",     "gn_acq_blue_prep",
    "gn_acq_prep_prn_gmem", "gn_acq_prep_iq_gmem", "gn_acq_blue_cmul",
    "gn_acq_blue_finish", "gn_acq_conj_inplace", "gn_acq_gmem_mul_prep",
    "gn_acq_gmem_accum", "gn_acq_gmem_bin_peaks", "gn_acq_peak_reduce",
    "gn_track_val",      "gn_track_solve",      "gn_ephem_val",
    "gn_ephem_rx_prep",  "gn_ephem_solve",      "gn_pvt_val",
    "gn_pvt_solve",      "gn_lam_val",          "gn_lam_sg12",
    "gn_lam_sg16",       "gn_lam_sg24",         "gn_lam_sg32",
    "gn_rtk_val",
    "gn_rtk_sg12",       "gn_rtk_sg16",         "gn_rtk_sg32",
    "gn_rtk_fix_update",
};

typedef struct gn_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
    struct gn_gpu_cache *next;
} gn_gpu_cache;

static pthread_mutex_t g_gn_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static gn_gpu_cache *g_gn_cache_head = NULL;

static void clear_gn_cache(gn_gpu_cache *c)
{
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
    c->lib = nil;
    c->dev = nil;
}

static gn_gpu_cache *get_gn_gpu_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_gn_cache_lock);
    for (gn_gpu_cache *c = g_gn_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_gn_cache_lock);
            return c;
        }
    }
    NSString *src = [NSString stringWithFormat:@"%@%@%@",
                                               gn_metal_source_part1(),
                                               gn_metal_source_part2(),
                                               gn_metal_source_part3()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile gnss Metal library");
        pthread_mutex_unlock(&g_gn_cache_lock);
        return NULL;
    }
    gn_gpu_cache *node = (gn_gpu_cache *)calloc(1u, sizeof(gn_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msz, "out of memory allocating gnss GPU cache");
        pthread_mutex_unlock(&g_gn_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;
    int ok = 1;
    for (int i = 0; i < K_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:k_gn_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            set_msg(msg, msz, "missing gnss Metal kernel function");
            ok = 0;
            break;
        }
        node->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (node->pso[i] == nil) {
            set_msg(msg, msz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "failed to build gnss compute pipeline");
            ok = 0;
            break;
        }
    }
    if (!ok) {
        clear_gn_cache(node);
        free(node);
        pthread_mutex_unlock(&g_gn_cache_lock);
        return NULL;
    }
    node->next = g_gn_cache_head;
    g_gn_cache_head = node;
    pthread_mutex_unlock(&g_gn_cache_lock);
    return node;
}

static inline int pso_fits(const gn_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k] != nil && c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

static inline int pso_fits_sg32(const gn_gpu_cache *c, int k, uint32_t tg)
{
    return pso_fits(c, k, tg) && c->pso[k].threadExecutionWidth == 32u;
}

enum { SC_0 = 0, SC_1, SC_2, SC_3, SC_4, SC_5, SC_6, SC_DUMMY, SC_PRIV_COUNT };
enum { SH_STAT = 0, SH_COUNT };

typedef struct gn_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} gn_need;

@interface BmGnssScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmGnssScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

@interface BmGnssScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmGnssScratch *> *_free;
}
- (BmGnssScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmGnssScratch *)sc;
@end

@implementation BmGnssScratchPool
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
- (BmGnssScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmGnssScratch *picked = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmGnssScratch *cand = _free[i];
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
    BmGnssScratch *sc = [[BmGnssScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = ev;
    sc.doneSig = 0ull;
    return sc;
}
- (void)recycle:(BmGnssScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < GN_POOL_KEEP) {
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

static int sc_prepare(BmGnssScratch *sc, id<MTLDevice> dev, const gn_need *need)
{
    size_t total = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > GN_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > GN_SCRATCH_MAX_TOTAL - total) return 0;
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
    GNOP_ACQ = 0,
    GNOP_TRACK = 1,
    GNOP_EPHEM = 2,
    GNOP_PVT = 3,
    GNOP_LAM = 4,
    GNOP_RTK = 5,
    GNOP_COUNT = 6
};

#define GN_HETERO_SLOTS 8u

typedef struct gn_hetero_track {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double frac;
} gn_hetero_track;

struct bm_gpu_gnss {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    gn_gpu_cache *cache;
    BmGnssScratchPool *pool;
    bm_gnss_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    gn_hetero_track tracks[GNOP_COUNT][GN_HETERO_SLOTS];
    uint32_t next_evict[GNOP_COUNT];
};

static pthread_mutex_t g_gnss_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static gn_gpu_cache *lazy_cache_build(bm_gpu_gnss *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    gn_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_gnss_build_lock);
    if (c->cache == NULL) {
        gn_gpu_cache *built = get_gn_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    gn_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_gnss_build_lock);
    return out;
}

static gn_gpu_cache *lazy_cache_get(const bm_gpu_gnss *ctx_in)
{
    return lazy_cache_build((bm_gpu_gnss *)ctx_in, NULL, 0u);
}

static inline uint64_t gn_shape_key(uint32_t op, uint64_t a, uint64_t b,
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

static gn_hetero_track *hetero_find_locked(bm_gpu_gnss *ctx, uint32_t op,
                                           uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < GN_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % GN_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    gn_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

// Locked read of split_override and rate-gated calibration probes.
static double hetero_choose_frac(bm_gpu_gnss *ctx, uint32_t op, uint64_t key,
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
    gn_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    double f = tr->frac;
    if (tr->calls == 0u) {
        *is_probe_out = 1;
        *force_int_out = 1;
        f = init_frac;
    } else if (tr->calls == 1u && f >= 0.35) {
        *is_probe_out = 2;
        f = 1.0;
    } else if (tr->calls == 2u && tr->gpu_alone_ns > 0.0 &&
               tr->gpu_alone_ns < 1000000.0 &&
               tr->cpu_rate >= 0.35 * tr->gpu_rate && f < 0.70) {
        *is_probe_out = 2;
        f = 0.0;
    } else if (tr->calls == 2u && f > 0.0 && f < 1.0) {
        *is_probe_out = 1;
    } else if (tr->recal != 0u) {
        *is_probe_out = 1;
        *force_int_out = 1;
        if (f <= 0.0) f = GN_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = init_frac;
    } else if (tr->calls == GN_HETERO_ALONE_TICK && f >= 0.30 && f < 1.0) {
        *is_probe_out = 2;
        f = 1.0;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_gnss *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac,
                          int gpu_shadowed)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    gn_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    tr->calls++;
    tr->recal = ((tr->calls & (GN_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;

    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            tr->gpu_rate = (tr->calls <= GN_HETERO_CAL_CALLS ||
                            tr->gpu_rate <= 0.0)
                               ? r
                               : (1.0 - GN_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     GN_HETERO_RATE_ALPHA * r;
            if (tr->cpu_rate > 0.0 && tr->calls <= GN_HETERO_CAL_CALLS) {
                double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
                if (nf < GN_HETERO_MIN_FRAC) nf = 0.0;
                else if (nf > GN_HETERO_MAX_FRAC) nf = 1.0;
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
            tr->cpu_rate = (tr->calls <= GN_HETERO_CAL_CALLS ||
                            tr->cpu_rate <= 0.0)
                               ? r
                               : (1.0 - GN_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     GN_HETERO_RATE_ALPHA * r;
            if (tr->gpu_rate > 0.0 && tr->calls <= GN_HETERO_CAL_CALLS) {
                double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
                if (nf < GN_HETERO_MIN_FRAC) nf = 0.0;
                else if (nf > GN_HETERO_MAX_FRAC) nf = 1.0;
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
    if (!(g_ns > 0.0 && c_ns > 0.0)) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    double oh = (double)GN_HETERO_OH_CAP_NS;
    int shadowed = gpu_shadowed || (g_items > 0u && c_items > 0u && g_ns <= c_ns * 1.15);
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns > oh ? (g_ns - 0.5 * oh) : g_ns;
        double gr = (double)g_items / eff_g;
        if (shadowed && tr->gpu_rate > 0.0) {
            if (gr > tr->gpu_rate) tr->gpu_rate = gr;
        } else if (tr->calls <= GN_HETERO_CAL_CALLS || tr->gpu_rate <= 0.0 ||
                   gr > tr->gpu_rate * GN_HETERO_SNAP_RATIO ||
                   tr->gpu_rate > gr * GN_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - GN_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           GN_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->calls <= GN_HETERO_CAL_CALLS || tr->cpu_rate <= 0.0 ||
            cr > tr->cpu_rate * GN_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * GN_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - GN_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           GN_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < GN_HETERO_MIN_FRAC) nf = 0.0;
        else if (nf > GN_HETERO_MAX_FRAC) nf = 1.0;
        if (tr->gpu_alone_ns > 0.0 &&
            wall_ns > tr->gpu_alone_ns * 1.02 &&
            (tr->cpu_alone_ns <= 0.0 || tr->gpu_alone_ns < tr->cpu_alone_ns)) {
            nf = 1.0;
        }
        if (tr->cpu_alone_ns > 0.0 && wall_ns > tr->cpu_alone_ns * 1.02 &&
            (tr->gpu_alone_ns <= 0.0 || tr->cpu_alone_ns <= tr->gpu_alone_ns)) {
            nf = 0.0;
        }
        if (tr->calls <= GN_HETERO_CAL_CALLS ||
            fabs(nf - tr->frac) >= GN_HETERO_HYSTERESIS || tr->frac <= 0.0 ||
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

bm_status bm_gpu_gnss_create(void *device, void *queue, bm_gnss_mode mode,
                             bm_gpu_gnss **out, char *message,
                             size_t message_size)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gnss_mode");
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
        BmGnssScratchPool *pool = [[BmGnssScratchPool alloc] init];
        if (pool == nil) {
            set_msg(message, message_size, "failed to create scratch pool");
            return BM_ERR_MEMORY;
        }
        bm_gpu_gnss *ctx = (bm_gpu_gnss *)calloc(1u, sizeof(bm_gpu_gnss));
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
    if (mode != BM_GNSS_CPU && mode != BM_GNSS_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_gnss_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_gnss_free(bm_gpu_gnss *ctx)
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

bm_status bm_gpu_gnss_set_split(bm_gpu_gnss *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

static inline int any_unaligned128_out(const bm_gnss_buf *outs, size_t count)
{
    for (size_t i = 0u; i < count; i++) {
        if (outs[i].buf != NULL && (outs[i].off & 127u) != 0u) return 1;
    }
    return 0;
}

static inline int any_private_bufs(const bm_gnss_buf *bufs, size_t count)
{
    for (size_t i = 0u; i < count; i++) {
        if (bufs[i].buf != NULL &&
            is_private_buf((__bridge id<MTLBuffer>)bufs[i].buf)) {
            return 1;
        }
    }
    return 0;
}

static inline bm_status validate_sync_mode_bufs(bm_gpu_gnss *ctx,
                                                const bm_gnss_buf *all,
                                                size_t count, int *has_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    int hp = any_private_bufs(all, count);
    if (hp && (ctx->mode == BM_GNSS_CPU || ctx->mode == BM_GNSS_HETERO)) {
        return BM_ERR_ARG;
    }
    if (has_priv_out != NULL) *has_priv_out = hp;
    return BM_OK;
}

static inline void *shared_ptr(bm_gnss_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (uint8_t *)mb.contents + b.off;
}

static bm_status wait_cb_sc(id<MTLCommandBuffer> cb, BmGnssScratch *sc,
                            int want_gpu_ts, double *gpu_ns_out,
                            int *gpu_early_out)
{
    int early = (sc.doneEvent.signaledValue >= sc.doneSig);
    if (gpu_early_out != NULL) *gpu_early_out = early;
    const uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sc.doneSig) {
        if (bm_cpu_now_ns() - t0 > GN_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    if (want_gpu_ts || (early && gpu_ns_out != NULL)) {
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

static inline void enc_zero_stat(id<MTLComputeCommandEncoder> enc,
                                 const gn_gpu_cache *c, id<MTLBuffer> st_b)
{
    uint32_t words = (uint32_t)(sizeof(GnStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:st_b offset:0u atIndex:0];
    [enc setBytes:&words length:sizeof(words) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

static inline void enc_summary(id<MTLComputeCommandEncoder> enc,
                               const gn_gpu_cache *c, id<MTLBuffer> vals,
                               size_t vals_off, id<MTLBuffer> st_b,
                               id<MTLBuffer> sum_b, size_t sum_off,
                               id<MTLBuffer> dum, uint32_t start, uint32_t cnt,
                               uint32_t stride)
{
    uint32_t cfg[4] = {start, cnt, stride, sum_b != nil ? 1u : 0u};
    [enc setComputePipelineState:c->pso[K_SUMMARY_F32]];
    [enc setBuffer:vals offset:vals_off atIndex:0];
    [enc setBuffer:st_b offset:0u atIndex:1];
    [enc setBuffer:sum_b != nil ? sum_b : dum
            offset:sum_b != nil ? sum_off : 0u
           atIndex:2];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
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

static inline uint32_t log2_exact_u32(uint32_t x)
{
    uint32_t r = 0u;
    while ((x >> r) > 1u) r++;
    return r;
}

static inline void choose_4step_dims(uint32_t M, uint32_t *m1_out,
                                     uint32_t *m2_out)
{
    uint32_t m1 = 16u;
    while (m1 * 2u <= 256u && (M / (m1 * 2u)) >= (m1 * 2u)) m1 <<= 1u;
    if (M / m1 > 256u) m1 = M / 256u;
    if (m1 < 2u) m1 = 2u;
    *m1_out = m1;
    *m2_out = M / m1;
}

static void enc_4step_fft(id<MTLComputeCommandEncoder> enc,
                          const gn_gpu_cache *c, id<MTLBuffer> in_b,
                          id<MTLBuffer> tmp_b, id<MTLBuffer> out_b, uint32_t B,
                          uint32_t M, int inv)
{
    uint32_t m1 = 0u, m2 = 0u;
    choose_4step_dims(M, &m1, &m2);
    uint32_t l1 = log2_exact_u32(m1), l2 = log2_exact_u32(m2);
    uint32_t tg1 = m1 > 256u ? 256u : m1;
    if (tg1 < 32u) tg1 = 32u;
    uint32_t tg2 = m2 > 256u ? 256u : m2;
    if (tg2 < 32u) tg2 = 32u;
    uint32_t cfg1[4] = {B, m1, m2, l1 | (inv ? (1u << 16u) : 0u)};
    [enc setComputePipelineState:c->pso[K_FFT_4STEP_P1]];
    [enc setBuffer:in_b offset:0u atIndex:0];
    [enc setBuffer:tmp_b offset:0u atIndex:1];
    [enc setBytes:cfg1 length:sizeof(cfg1) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(B * m2, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg1, 1u, 1u)];

    uint32_t cfg2[4] = {B, m1, m2, l2 | (inv ? (1u << 16u) : 0u)};
    [enc setComputePipelineState:c->pso[K_FFT_4STEP_P2]];
    [enc setBuffer:tmp_b offset:0u atIndex:0];
    [enc setBuffer:out_b offset:0u atIndex:1];
    [enc setBytes:cfg2 length:sizeof(cfg2) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(B * m1, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg2, 1u, 1u)];
}

// ===========================================================================
// Pillar 1: Acquire Encode & Sync
// ===========================================================================

static bm_status acq_check_bufs(
    bm_gpu_gnss *ctx, bm_gnss_buf iq_in, bm_gnss_buf prn_ids,
    bm_gnss_buf corr_grid_out, bm_gnss_buf peak_code_out,
    bm_gnss_buf peak_doppler_out, bm_gnss_buf peak_snr_out,
    bm_gnss_buf peak_power_out, bm_gnss_buf summary,
    const bm_gnss_acquire_params *params)
{
    id<MTLDevice> dev = ctx->dev;
    const size_t iq_bytes =
        (size_t)params->n_epochs * params->n_samples * 2u * sizeof(float);
    const size_t prn_bytes = (size_t)params->n_prn * sizeof(uint32_t);
    const size_t grid_bytes = (size_t)params->n_prn * params->n_doppler *
                              params->n_samples * sizeof(float);
    const size_t s_bytes = (size_t)params->n_prn * sizeof(float);

    id<MTLBuffer> biq = (__bridge id<MTLBuffer>)iq_in.buf;
    id<MTLBuffer> bprn = (__bridge id<MTLBuffer>)prn_ids.buf;
    id<MTLBuffer> bgrid = (__bridge id<MTLBuffer>)corr_grid_out.buf;
    id<MTLBuffer> bpc = (__bridge id<MTLBuffer>)peak_code_out.buf;
    id<MTLBuffer> bpd = (__bridge id<MTLBuffer>)peak_doppler_out.buf;
    id<MTLBuffer> bps = (__bridge id<MTLBuffer>)peak_snr_out.buf;
    id<MTLBuffer> bpp = (__bridge id<MTLBuffer>)peak_power_out.buf;
    id<MTLBuffer> bsum = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, biq, iq_in.off, iq_bytes) ||
        !check_range(dev, bprn, prn_ids.off, prn_bytes) ||
        !check_range(dev, bpc, peak_code_out.off, s_bytes) ||
        !check_range(dev, bpd, peak_doppler_out.off, s_bytes) ||
        !check_range(dev, bps, peak_snr_out.off, s_bytes)) {
        return BM_ERR_ARG;
    }
    if (bgrid != nil && !check_range(dev, bgrid, corr_grid_out.off, grid_bytes)) {
        return BM_ERR_ARG;
    }
    if (bpp != nil && !check_range(dev, bpp, peak_power_out.off, s_bytes)) {
        return BM_ERR_ARG;
    }
    if (bsum != nil && !check_range(dev, bsum, summary.off, GN_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    gn_mtl_range outs[6] = {
        {bgrid, corr_grid_out.off, bgrid != nil ? grid_bytes : 0u},
        {bpc, peak_code_out.off, s_bytes},
        {bpd, peak_doppler_out.off, s_bytes},
        {bps, peak_snr_out.off, s_bytes},
        {bpp, peak_power_out.off, bpp != nil ? s_bytes : 0u},
        {bsum, summary.off, bsum != nil ? GN_SUM_BYTES : 0u},
    };
    gn_mtl_range ins[2] = {
        {biq, iq_in.off, iq_bytes},
        {bprn, prn_ids.off, prn_bytes},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 2u)) return BM_ERR_ARG;
    return BM_OK;
}

static bm_status acq_encode_range(
    bm_gpu_gnss *ctx, id<MTLCommandBuffer> cb, BmGnssScratch *sc,
    bm_gnss_buf iq_in, bm_gnss_buf prn_ids, bm_gnss_buf corr_grid_out,
    bm_gnss_buf peak_code_out, bm_gnss_buf peak_doppler_out,
    bm_gnss_buf peak_snr_out, bm_gnss_buf peak_power_out, bm_gnss_buf summary,
    const bm_gnss_acquire_params *params, uint32_t s0, uint32_t s1,
    int want_summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t n_sat = s1 - s0;
    const uint32_t D = params->n_doppler, N = params->n_samples,
                   K = params->n_epochs;
    const int is_pow2 = (N & (N - 1u)) == 0u;
    const int fast_sram = is_pow2 && (N <= 8192u);
    const uint32_t M = is_pow2 ? N : next_pow2_u32(2u * N - 1u);
    const float code_rate =
        params->code_rate_hz == 0.0f ? 1.023e6f : params->code_rate_hz;
    const double fd_end = (double)params->doppler_start_hz +
                          (double)(D - 1u) * (double)params->doppler_step_hz;
    if (!isfinite((float)((double)code_rate / (double)params->fs_hz)) ||
        !isfinite((float)fd_end) ||
        !isfinite((float)((double)params->doppler_start_hz /
                          (double)params->fs_hz)) ||
        !isfinite((float)(fd_end / (double)params->fs_hz))) {
        return BM_ERR_RANGE;
    }
    uint32_t excl = params->excl_samples;
    if (excl == 0u) {
        double spc = ceil((double)params->fs_hz / (double)code_rate);
        if (!isfinite(spc) || spc >= (double)(N / 2u)) excl = N / 2u - 1u;
        else if (spc < 1.0) excl = 1u;
        else excl = (uint32_t)spc;
    }

    // Validate PSO limits BEFORE opening encoder
    const gn_gpu_cache *c = lazy_cache_get(ctx);
    uint32_t fast_tg = 256u;
    int k_prn = K_ACQ_PRN_2K, k_iq = K_ACQ_IQ_2K, k_corr = K_ACQ_CORR_2K;
    if (fast_sram) {
        if (N <= 2048u) {
            fast_tg = (N / 2u < 256u) ? (N / 2u) : 256u;
            k_prn = K_ACQ_PRN_2K;
            k_iq = K_ACQ_IQ_2K;
            k_corr = K_ACQ_CORR_2K;
        } else if (N == 4096u) {
            fast_tg = 512u;
            k_prn = K_ACQ_PRN_4K;
            k_iq = K_ACQ_IQ_4K;
            k_corr = K_ACQ_CORR_4K;
        } else {
            fast_tg = 512u;
            k_prn = K_ACQ_PRN_8K;
            k_iq = K_ACQ_IQ_8K;
            k_corr = K_ACQ_CORR_8K;
        }
        if (!pso_fits(c, k_prn, fast_tg) || !pso_fits(c, k_iq, fast_tg) ||
            !pso_fits(c, k_corr, fast_tg) || !pso_fits(c, K_ACQ_PEAK_RED, 32u) ||
            !pso_fits(c, K_SUMMARY_F32, 256u)) {
            return BM_ERR_UNSUPPORTED;
        }
    } else {
        if (!pso_fits(c, K_FFT_4STEP_P1, 256u) ||
            !pso_fits(c, K_FFT_4STEP_P2, 256u) ||
            !pso_fits(c, K_ACQ_GMEM_PEAKS, 256u) ||
            !pso_fits(c, K_SUMMARY_F32, 256u)) {
            return BM_ERR_UNSUPPORTED;
        }
    }

    // Pre-allocate ALL scratch BEFORE opening encoder
    gn_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(GnStatHost);
    need.priv[SC_DUMMY] = 64u;
    need.priv[SC_0] = (size_t)n_sat * N * 2u * sizeof(float); // r_conj
    need.priv[SC_1] = (size_t)D * K * N * 2u * sizeof(float); // x_fft
    need.priv[SC_2] = (size_t)n_sat * D * 5u * sizeof(float); // bin_peaks
    if (corr_grid_out.buf == NULL) {
        need.priv[SC_3] = (size_t)n_sat * D * N * sizeof(float); // temp grid
    }
    if (!fast_sram) {
        size_t max_b = n_sat * D;
        if (D * K > max_b) max_b = D * K;
        if (n_sat > max_b) max_b = n_sat;
        need.priv[SC_4] = max_b * M * 2u * sizeof(float); // fft buf A
        need.priv[SC_5] = max_b * M * 2u * sizeof(float); // fft buf B
        if (!is_pow2) {
            need.priv[SC_6] = ((size_t)N + (size_t)M) * 2u * sizeof(float);
        }
    }
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    GnAcqP gp;
    memset(&gp, 0, sizeof gp);
    gp.s_start = s0;
    gp.s_end = s1;
    gp.D = D;
    gp.N = N;
    gp.K = K;
    gp.M = M;
    gp.excl = excl;
    gp.log2_n = is_pow2 ? log2_exact_u32(N) : 0u;
    gp.has_grid = corr_grid_out.buf != NULL ? 1u : 0u;
    gp.has_pwr = peak_power_out.buf != NULL ? 1u : 0u;
    gp.is_pow2 = is_pow2 ? 1u : 0u;
    gp.fs_hz = params->fs_hz;
    gp.f_start = params->doppler_start_hz;
    gp.f_step = params->doppler_step_hz;
    gp.code_rate = code_rate;

    id<MTLBuffer> biq = (__bridge id<MTLBuffer>)iq_in.buf;
    id<MTLBuffer> bprn = (__bridge id<MTLBuffer>)prn_ids.buf;
    id<MTLBuffer> bgrid =
        corr_grid_out.buf != NULL ? (__bridge id<MTLBuffer>)corr_grid_out.buf
                                  : sc->_priv[SC_3];
    size_t grid_off = corr_grid_out.buf != NULL ? corr_grid_out.off : 0u;
    id<MTLBuffer> bpc = (__bridge id<MTLBuffer>)peak_code_out.buf;
    id<MTLBuffer> bpd = (__bridge id<MTLBuffer>)peak_doppler_out.buf;
    id<MTLBuffer> bps = (__bridge id<MTLBuffer>)peak_snr_out.buf;
    id<MTLBuffer> bpp = peak_power_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)peak_power_out.buf
                            : sc->_priv[SC_DUMMY];
    size_t pwr_off = peak_power_out.buf != NULL ? peak_power_out.off : 0u;
    id<MTLBuffer> bsum =
        summary.buf != NULL ? (__bridge id<MTLBuffer>)summary.buf : nil;
    id<MTLBuffer> st_b = sc->_sh[SH_STAT];
    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_stat(enc, c, st_b);
    // Validation
    uint32_t vcnt = K * N * 2u;
    if (n_sat > vcnt) vcnt = n_sat;
    uint32_t vtg = div_up(vcnt, 256u);
    if (vtg > 256u) vtg = 256u;
    [enc setComputePipelineState:c->pso[K_ACQ_VAL]];
    [enc setBuffer:biq offset:iq_in.off atIndex:0];
    [enc setBuffer:bprn offset:prn_ids.off atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(vtg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (fast_sram) {
        [enc setComputePipelineState:c->pso[k_prn]];
        [enc setBuffer:bprn offset:prn_ids.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_sat, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(fast_tg, 1u, 1u)];

        [enc setComputePipelineState:c->pso[k_iq]];
        [enc setBuffer:biq offset:iq_in.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(D * K, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(fast_tg, 1u, 1u)];

        [enc setComputePipelineState:c->pso[k_corr]];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
        [enc setBuffer:bgrid offset:grid_off atIndex:2];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:3];
        [enc setBuffer:st_b offset:0u atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_sat * D, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(fast_tg, 1u, 1u)];
    } else {
        id<MTLBuffer> chirp_b = is_pow2 ? dum : sc->_priv[SC_6];
        size_t b_off = (size_t)N * 2u * sizeof(float);
        if (!is_pow2) {
            [enc setComputePipelineState:c->pso[K_ACQ_BLUE_PREP]];
            [enc setBuffer:chirp_b offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:1];
            [enc setBytes:&gp length:sizeof(gp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(M, 256u), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            // FFT(b_in) -> chirp_b + b_off (via SC_4 -> SC_5 -> chirp_b+b_off)
            enc_4step_fft(enc, c, sc->_priv[SC_4], sc->_priv[SC_5],
                          sc->_priv[SC_4], 1u, M, 0);
            // Copy b_fft to chirp_b + b_off using blue_finish? Simpler: bind SC_6[N..] directly!
            // Re-run p2 directly into chirp_b + b_off:
            uint32_t m1 = 0u, m2 = 0u;
            choose_4step_dims(M, &m1, &m2);
            uint32_t l2 = log2_exact_u32(m2);
            uint32_t tg2 = m2 > 256u ? 256u : (m2 < 32u ? 32u : m2);
            uint32_t cfg2[4] = {1u, m1, m2, l2};
            [enc setComputePipelineState:c->pso[K_FFT_4STEP_P2]];
            [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:0];
            [enc setBuffer:chirp_b offset:b_off atIndex:1];
            [enc setBytes:cfg2 length:sizeof(cfg2) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(m1, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg2, 1u, 1u)];
        }
        // PRN forward DFT -> r_conj (SC_0)
        [enc setComputePipelineState:c->pso[K_ACQ_PREP_PRN_G]];
        [enc setBuffer:bprn offset:prn_ids.off atIndex:0];
        [enc setBuffer:chirp_b offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:2];
        [enc setBuffer:st_b offset:0u atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_sat, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        if (is_pow2) {
            enc_4step_fft(enc, c, sc->_priv[SC_4], sc->_priv[SC_5],
                          sc->_priv[SC_0], n_sat, M, 0);
            uint32_t cnt_c = n_sat * N;
            [enc setComputePipelineState:c->pso[K_ACQ_CONJ]];
            [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
            [enc setBytes:&cnt_c length:sizeof(cnt_c) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(
                                          div_up(cnt_c, 256u) > 512u
                                              ? 512u
                                              : div_up(cnt_c, 256u),
                                          1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else {
            enc_4step_fft(enc, c, sc->_priv[SC_4], sc->_priv[SC_5],
                          sc->_priv[SC_4], n_sat, M, 0);
            uint32_t cm[4] = {M, n_sat, 0u, 0u};
            [enc setComputePipelineState:c->pso[K_ACQ_BLUE_CMUL]];
            [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:0];
            [enc setBuffer:chirp_b offset:b_off atIndex:1];
            [enc setBytes:cm length:sizeof(cm) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(M, 256u), n_sat, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            enc_4step_fft(enc, c, sc->_priv[SC_4], sc->_priv[SC_5],
                          sc->_priv[SC_4], n_sat, M, 1);
            uint32_t fin[4] = {N, M, n_sat, 1u};
            [enc setComputePipelineState:c->pso[K_ACQ_BLUE_FINISH]];
            [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:0];
            [enc setBuffer:chirp_b offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:2];
            [enc setBytes:fin length:sizeof(fin) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), n_sat, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        // IQ forward DFT -> x_fft (SC_1)
        [enc setComputePipelineState:c->pso[K_ACQ_PREP_IQ_G]];
        [enc setBuffer:biq offset:iq_in.off atIndex:0];
        [enc setBuffer:chirp_b offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:2];
        [enc setBuffer:st_b offset:0u atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(M, 256u), D * K, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        if (is_pow2) {
            enc_4step_fft(enc, c, sc->_priv[SC_4], sc->_priv[SC_5],
                          sc->_priv[SC_1], D * K, M, 0);
        } else {
            enc_4step_fft(enc, c, sc->_priv[SC_4], sc->_priv[SC_5],
                          sc->_priv[SC_4], D * K, M, 0);
            uint32_t cm[4] = {M, D * K, 0u, 0u};
            [enc setComputePipelineState:c->pso[K_ACQ_BLUE_CMUL]];
            [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:0];
            [enc setBuffer:chirp_b offset:b_off atIndex:1];
            [enc setBytes:cm length:sizeof(cm) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(M, 256u), D * K, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            enc_4step_fft(enc, c, sc->_priv[SC_4], sc->_priv[SC_5],
                          sc->_priv[SC_4], D * K, M, 1);
            uint32_t fin[4] = {N, M, D * K, 0u};
            [enc setComputePipelineState:c->pso[K_ACQ_BLUE_FINISH]];
            [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:0];
            [enc setBuffer:chirp_b offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:2];
            [enc setBytes:fin length:sizeof(fin) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), D * K, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        // Per-epoch inverse DFT + power accumulation
        for (uint32_t ep = 0u; ep < K; ep++) {
            [enc setComputePipelineState:c->pso[K_ACQ_GMEM_MUL]];
            [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
            [enc setBuffer:chirp_b offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(M, 256u), n_sat * D, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            if (is_pow2) {
                enc_4step_fft(enc, c, sc->_priv[SC_4], sc->_priv[SC_5],
                              sc->_priv[SC_4], n_sat * D, M, 1);
            } else {
                enc_4step_fft(enc, c, sc->_priv[SC_4], sc->_priv[SC_5],
                              sc->_priv[SC_4], n_sat * D, M, 0);
                uint32_t cm[4] = {M, n_sat * D, 0u, 0u};
                [enc setComputePipelineState:c->pso[K_ACQ_BLUE_CMUL]];
                [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:0];
                [enc setBuffer:chirp_b offset:b_off atIndex:1];
                [enc setBytes:cm length:sizeof(cm) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(div_up(M, 256u),
                                                      n_sat * D, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                enc_4step_fft(enc, c, sc->_priv[SC_4], sc->_priv[SC_5],
                              sc->_priv[SC_4], n_sat * D, M, 1);
            }
            [enc setComputePipelineState:c->pso[K_ACQ_GMEM_ACCUM]];
            [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:0];
            [enc setBuffer:chirp_b offset:0u atIndex:1];
            [enc setBuffer:bgrid offset:grid_off atIndex:2];
            [enc setBuffer:st_b offset:0u atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 256u), n_sat * D, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        [enc setComputePipelineState:c->pso[K_ACQ_GMEM_PEAKS]];
        [enc setBuffer:bgrid offset:grid_off atIndex:0];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_sat * D, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    // Final per-satellite peak selection + parabolic refinement
    [enc setComputePipelineState:c->pso[K_ACQ_PEAK_RED]];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:0];
    [enc setBuffer:bgrid offset:grid_off atIndex:1];
    [enc setBuffer:bpc offset:peak_code_out.off atIndex:2];
    [enc setBuffer:bpd offset:peak_doppler_out.off atIndex:3];
    [enc setBuffer:bps offset:peak_snr_out.off atIndex:4];
    [enc setBuffer:bpp offset:pwr_off atIndex:5];
    [enc setBuffer:st_b offset:0u atIndex:6];
    [enc setBytes:&gp length:sizeof(gp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_sat, 32u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    if (want_summary || bsum != nil) {
        enc_summary(enc, c, bps, peak_snr_out.off, st_b, bsum, summary.off, dum,
                    s0, n_sat, 1u);
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_gnss_acquire_f32_encode(
    bm_gpu_gnss *ctx, void *cb_ptr, bm_gnss_buf iq_in, bm_gnss_buf prn_ids,
    bm_gnss_buf corr_grid_out, bm_gnss_buf peak_code_out,
    bm_gnss_buf peak_doppler_out, bm_gnss_buf peak_snr_out,
    bm_gnss_buf peak_power_out, bm_gnss_buf summary,
    const bm_gnss_acquire_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnss_acquire_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
        st = acq_check_bufs(ctx, iq_in, prn_ids, corr_grid_out, peak_code_out,
                            peak_doppler_out, peak_snr_out, peak_power_out,
                            summary, params);
        if (st != BM_OK) return st;
        BmGnssScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = acq_encode_range(ctx, cb, sc, iq_in, prn_ids, corr_grid_out,
                              peak_code_out, peak_doppler_out, peak_snr_out,
                              peak_power_out, summary, params, 0u,
                              params->n_prn, summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_gnss_acquire_f32(
    bm_gpu_gnss *ctx, bm_gnss_buf iq_in, bm_gnss_buf prn_ids,
    bm_gnss_buf corr_grid_out, bm_gnss_buf peak_code_out,
    bm_gnss_buf peak_doppler_out, bm_gnss_buf peak_snr_out,
    bm_gnss_buf peak_power_out, const bm_gnss_acquire_params *params,
    bm_gnss_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnss_acquire_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const bm_gnss_buf all[7] = {iq_in,          prn_ids,
                                    corr_grid_out,  peak_code_out,
                                    peak_doppler_out, peak_snr_out,
                                    peak_power_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 7u, &has_priv);
        if (st != BM_OK) return st;
        bm_gnss_buf no_sum = {NULL, 0u};
        st = acq_check_bufs(ctx, iq_in, prn_ids, corr_grid_out, peak_code_out,
                            peak_doppler_out, peak_snr_out, peak_power_out,
                            no_sum, params);
        if (st != BM_OK) return st;

        bm_gnss_mode eff = ctx->mode;
        if (eff == BM_GNSS_AUTO) {
            uint64_t work = (uint64_t)params->n_prn * params->n_doppler *
                            params->n_samples * params->n_epochs;
            eff = (has_priv || work >= 65536ull) ? BM_GNSS_GPU : BM_GNSS_CPU;
        }
        if (eff == BM_GNSS_CPU) {
            return bm_cpu_gnss_acquire_f32(
                (const float *)shared_ptr(iq_in),
                (const uint32_t *)shared_ptr(prn_ids),
                (float *)shared_ptr(corr_grid_out),
                (float *)shared_ptr(peak_code_out),
                (float *)shared_ptr(peak_doppler_out),
                (float *)shared_ptr(peak_snr_out),
                (float *)shared_ptr(peak_power_out), params, info);
        }

        uint32_t g_n = params->n_prn;
        uint64_t key = 0ull;
        double init_f = 0.85;
        int is_probe = 0, force_int = 0;
        if (eff == BM_GNSS_HETERO) {
            const bm_gnss_buf houts[5] = {corr_grid_out, peak_code_out,
                                          peak_doppler_out, peak_snr_out,
                                          peak_power_out};
            key = gn_shape_key(GNOP_ACQ, params->n_prn, params->n_doppler,
                               params->n_samples, params->n_epochs);
            if (!any_unaligned128_out(houts, 5u)) {
                uint64_t step = cacheline_step_u64(sizeof(float));
                if (corr_grid_out.buf != NULL) {
                    step = lcm_u64(
                        step,
                        cacheline_step_u64((uint64_t)params->n_doppler *
                                           params->n_samples * sizeof(float)));
                }
                double frac = hetero_choose_frac(ctx, GNOP_ACQ, key, init_f,
                                                 &is_probe, &force_int);
                g_n = choose_aligned_split(params->n_prn, frac, step, force_int);
            }
        }

        uint64_t wall0 = bm_cpu_now_ns();
        double g_ns = 0.0, c_ns = 0.0, gpu_ts_ns = 0.0;
        bm_status gst = BM_OK, cst = BM_OK;
        GnStatHost gstat;
        memset(&gstat, 0, sizeof gstat);
        double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;

        BmGnssScratch *sc = nil;
        id<MTLCommandBuffer> cb = nil;
        uint64_t g0 = 0ull;
        if (g_n > 0u) {
            sc = [ctx->pool borrowForDevice:ctx->dev];
            if (sc == nil) return BM_ERR_MEMORY;
            cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                [ctx->pool recycle:sc];
                return BM_ERR_METAL;
            }
            gst = acq_encode_range(ctx, cb, sc, iq_in, prn_ids, corr_grid_out,
                                   peak_code_out, peak_doppler_out,
                                   peak_snr_out, peak_power_out, no_sum, params,
                                   0u, g_n, info != NULL);
            if (gst != BM_OK) {
                [ctx->pool recycle:sc];
                return gst;
            }
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
            g0 = bm_cpu_now_ns();
            [cb commit];
        }
        if (g_n < params->n_prn) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_gnss_cpu_acquire_range(
                (const float *)shared_ptr(iq_in),
                (const uint32_t *)shared_ptr(prn_ids),
                (float *)shared_ptr(corr_grid_out),
                (float *)shared_ptr(peak_code_out),
                (float *)shared_ptr(peak_doppler_out),
                (float *)shared_ptr(peak_snr_out),
                (float *)shared_ptr(peak_power_out), params, g_n,
                params->n_prn, &c_tot, &c_sc, &c_ss, &c_pk);
            c_ns = (double)(bm_cpu_now_ns() - c0);
        }
        int gpu_early = 0;
        if (g_n > 0u) {
            bm_status wst = wait_cb_sc(cb, sc, info != NULL || is_probe == 1,
                                       &gpu_ts_ns, &gpu_early);
            g_ns = (double)(bm_cpu_now_ns() - g0);
            memcpy(&gstat, sc->_sh[SH_STAT].contents, sizeof gstat);
            [ctx->pool recycle:sc];
            gst = wst != BM_OK ? wst : flags_to_status(gstat.status_flags);
        }
        bm_status final_st = merge_err(gst, cst);
        if (final_st != BM_OK) return final_st;

        if (eff == BM_GNSS_HETERO) {
            double wall_ns = (double)(bm_cpu_now_ns() - wall0);
            double g_eff = gpu_ts_ns > 0.0 ? (gpu_ts_ns + 40000.0) : g_ns;
            int g_shad = (gpu_ts_ns <= 0.0) && gpu_early;
            hetero_record(ctx, GNOP_ACQ, key, g_n, params->n_prn - g_n, g_eff,
                          c_ns, wall_ns, init_f, g_shad);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_n;
            info->cpu_items = params->n_prn - g_n;
            info->total_value = (double)gstat.total + c_tot;
            double msc = 0.0, mss = 0.0;
            merge_ssq_host((double)gstat.ssq.sc, (double)gstat.ssq.ss, c_sc,
                           c_ss, &msc, &mss);
            info->output_rms =
                msc > 0.0 ? msc * sqrt(mss / (double)params->n_prn) : 0.0;
            info->output_peak =
                (double)gstat.peak > c_pk ? (double)gstat.peak : c_pk;
            info->gpu_ns = gpu_ts_ns;
        }
        return BM_OK;
    }
}

// ===========================================================================
// Pillar 2: Track Encode & Sync
// ===========================================================================

static bm_status track_check_bufs(bm_gpu_gnss *ctx, bm_gnss_buf iq_in,
                                  bm_gnss_buf prn_ids, bm_gnss_buf init_state,
                                  bm_gnss_buf corr_out, bm_gnss_buf disc_out,
                                  bm_gnss_buf final_state_out,
                                  bm_gnss_buf summary,
                                  const bm_gnss_track_params *params)
{
    id<MTLDevice> dev = ctx->dev;
    const size_t iq_ch =
        (params->flags & BM_GNSS_TRACK_FLAG_PER_CHAN_IQ) ? params->n_chan : 1u;
    const size_t iq_bytes =
        iq_ch * params->n_epochs * params->n_samples * 2u * sizeof(float);
    const size_t prn_bytes = (size_t)params->n_chan * sizeof(uint32_t);
    const size_t st_bytes =
        (size_t)params->n_chan * BM_GNSS_TRACK_STATE_STRIDE * sizeof(float);
    const size_t co_bytes =
        (size_t)params->n_chan * params->n_epochs * 6u * sizeof(float);
    const size_t di_bytes =
        (size_t)params->n_chan * params->n_epochs * 2u * sizeof(float);

    id<MTLBuffer> biq = (__bridge id<MTLBuffer>)iq_in.buf;
    id<MTLBuffer> bprn = (__bridge id<MTLBuffer>)prn_ids.buf;
    id<MTLBuffer> bini = (__bridge id<MTLBuffer>)init_state.buf;
    id<MTLBuffer> bco = (__bridge id<MTLBuffer>)corr_out.buf;
    id<MTLBuffer> bdi = (__bridge id<MTLBuffer>)disc_out.buf;
    id<MTLBuffer> bfin = (__bridge id<MTLBuffer>)final_state_out.buf;
    id<MTLBuffer> bsum = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, biq, iq_in.off, iq_bytes) ||
        !check_range(dev, bprn, prn_ids.off, prn_bytes) ||
        !check_range(dev, bini, init_state.off, st_bytes) ||
        !check_range(dev, bco, corr_out.off, co_bytes)) {
        return BM_ERR_ARG;
    }
    if (bdi != nil && !check_range(dev, bdi, disc_out.off, di_bytes)) {
        return BM_ERR_ARG;
    }
    if (bfin != nil && !check_range(dev, bfin, final_state_out.off, st_bytes)) {
        return BM_ERR_ARG;
    }
    if (bsum != nil && !check_range(dev, bsum, summary.off, GN_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    gn_mtl_range outs[4] = {
        {bco, corr_out.off, co_bytes},
        {bdi, disc_out.off, bdi != nil ? di_bytes : 0u},
        {bfin, final_state_out.off, bfin != nil ? st_bytes : 0u},
        {bsum, summary.off, bsum != nil ? GN_SUM_BYTES : 0u},
    };
    gn_mtl_range ins[3] = {
        {biq, iq_in.off, iq_bytes},
        {bprn, prn_ids.off, prn_bytes},
        {bini, init_state.off, st_bytes},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;
    return BM_OK;
}

static bm_status track_encode_range(
    bm_gpu_gnss *ctx, id<MTLCommandBuffer> cb, BmGnssScratch *sc,
    bm_gnss_buf iq_in, bm_gnss_buf prn_ids, bm_gnss_buf init_state,
    bm_gnss_buf corr_out, bm_gnss_buf disc_out, bm_gnss_buf final_state_out,
    bm_gnss_buf summary, const bm_gnss_track_params *params, uint32_t c0,
    uint32_t c1, int want_summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const gn_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_TRACK_VAL, 256u) ||
        !pso_fits_sg32(c, K_TRACK_SOLVE, 256u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    gn_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(GnStatHost);
    need.priv[SC_DUMMY] = 64u;
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const double spacing =
        params->spacing_chips == 0.0f ? 0.5 : (double)params->spacing_chips;
    const double zeta =
        params->damping == 0.0f ? 0.7071067811865475 : (double)params->damping;
    const double t_coh = (double)params->n_samples / (double)params->fs_hz;
    const double wn_f = (8.0 * zeta) / (4.0 * zeta * zeta + 1.0);
    const double wn_d = wn_f * (double)params->dll_bw_hz;
    const double wn_p = wn_f * (double)params->pll_bw_hz;

    GnTrackP gp;
    memset(&gp, 0, sizeof gp);
    gp.c_start = c0;
    gp.c_end = c1;
    gp.T = params->n_epochs;
    gp.N = params->n_samples;
    gp.per_chan_iq = (params->flags & BM_GNSS_TRACK_FLAG_PER_CHAN_IQ) ? 1u : 0u;
    gp.has_disc = disc_out.buf != NULL ? 1u : 0u;
    gp.has_final = final_state_out.buf != NULL ? 1u : 0u;
    gp.fs_hz = params->fs_hz;
    gp.spacing = (float)spacing;
    gp.k1_dll = (float)(wn_d * wn_d * t_coh);
    gp.k2_dll = (float)(2.0 * zeta * wn_d);
    gp.k1_pll = (float)(wn_p * wn_p * t_coh);
    gp.k2_pll = (float)(2.0 * zeta * wn_p);
    if (!isfinite(gp.k1_dll) || !isfinite(gp.k2_dll) || !isfinite(gp.k1_pll) ||
        !isfinite(gp.k2_pll)) {
        return BM_ERR_RANGE;
    }

    id<MTLBuffer> biq = (__bridge id<MTLBuffer>)iq_in.buf;
    id<MTLBuffer> bprn = (__bridge id<MTLBuffer>)prn_ids.buf;
    id<MTLBuffer> bini = (__bridge id<MTLBuffer>)init_state.buf;
    id<MTLBuffer> bco = (__bridge id<MTLBuffer>)corr_out.buf;
    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    id<MTLBuffer> bdi =
        disc_out.buf != NULL ? (__bridge id<MTLBuffer>)disc_out.buf : dum;
    id<MTLBuffer> bfin = final_state_out.buf != NULL
                             ? (__bridge id<MTLBuffer>)final_state_out.buf
                             : dum;
    id<MTLBuffer> bsum =
        summary.buf != NULL ? (__bridge id<MTLBuffer>)summary.buf : nil;
    id<MTLBuffer> st_b = sc->_sh[SH_STAT];

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_stat(enc, c, st_b);
    [enc setComputePipelineState:c->pso[K_TRACK_VAL]];
    [enc setBuffer:biq offset:iq_in.off atIndex:0];
    [enc setBuffer:bprn offset:prn_ids.off atIndex:1];
    [enc setBuffer:bini offset:init_state.off atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(256u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_TRACK_SOLVE]];
    [enc setBuffer:biq offset:iq_in.off atIndex:0];
    [enc setBuffer:bprn offset:prn_ids.off atIndex:1];
    [enc setBuffer:bini offset:init_state.off atIndex:2];
    [enc setBuffer:bco offset:corr_out.off atIndex:3];
    [enc setBuffer:bdi offset:disc_out.buf != NULL ? disc_out.off : 0u atIndex:4];
    [enc setBuffer:bfin
            offset:final_state_out.buf != NULL ? final_state_out.off : 0u
           atIndex:5];
    [enc setBuffer:st_b offset:0u atIndex:6];
    [enc setBytes:&gp length:sizeof(gp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(c1 - c0, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (want_summary || bsum != nil) {
        enc_summary(enc, c, bco, corr_out.off, st_b, bsum, summary.off, dum,
                    c0 * params->n_epochs, (c1 - c0) * params->n_epochs, 6u);
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_gnss_track_f32_encode(
    bm_gpu_gnss *ctx, void *cb_ptr, bm_gnss_buf iq_in, bm_gnss_buf prn_ids,
    bm_gnss_buf init_state, bm_gnss_buf corr_out, bm_gnss_buf disc_out,
    bm_gnss_buf final_state_out, bm_gnss_buf summary,
    const bm_gnss_track_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnss_track_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
        st = track_check_bufs(ctx, iq_in, prn_ids, init_state, corr_out,
                              disc_out, final_state_out, summary, params);
        if (st != BM_OK) return st;
        BmGnssScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = track_encode_range(ctx, cb, sc, iq_in, prn_ids, init_state,
                                corr_out, disc_out, final_state_out, summary,
                                params, 0u, params->n_chan,
                                summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_gnss_track_f32(
    bm_gpu_gnss *ctx, bm_gnss_buf iq_in, bm_gnss_buf prn_ids,
    bm_gnss_buf init_state, bm_gnss_buf corr_out, bm_gnss_buf disc_out,
    bm_gnss_buf final_state_out, const bm_gnss_track_params *params,
    bm_gnss_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnss_track_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const bm_gnss_buf all[6] = {iq_in,    prn_ids,  init_state,
                                    corr_out, disc_out, final_state_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 6u, &has_priv);
        if (st != BM_OK) return st;
        bm_gnss_buf no_sum = {NULL, 0u};
        st = track_check_bufs(ctx, iq_in, prn_ids, init_state, corr_out,
                              disc_out, final_state_out, no_sum, params);
        if (st != BM_OK) return st;

        bm_gnss_mode eff = ctx->mode;
        if (eff == BM_GNSS_AUTO) {
            uint64_t work = (uint64_t)params->n_chan * params->n_epochs *
                            params->n_samples;
            eff = (has_priv || work >= 65536ull) ? BM_GNSS_GPU : BM_GNSS_CPU;
        }
        if (eff == BM_GNSS_CPU) {
            return bm_cpu_gnss_track_f32(
                (const float *)shared_ptr(iq_in),
                (const uint32_t *)shared_ptr(prn_ids),
                (const float *)shared_ptr(init_state),
                (float *)shared_ptr(corr_out), (float *)shared_ptr(disc_out),
                (float *)shared_ptr(final_state_out), params, info);
        }

        uint32_t g_n = params->n_chan;
        uint64_t key = 0ull;
        double init_f = 0.90;
        int is_probe = 0, force_int = 0;
        if (eff == BM_GNSS_HETERO) {
            const bm_gnss_buf houts[3] = {corr_out, disc_out, final_state_out};
            key = gn_shape_key(GNOP_TRACK, params->n_chan, params->n_epochs,
                               params->n_samples, params->flags);
            if (!any_unaligned128_out(houts, 3u)) {
                uint64_t step = cacheline_step_u64((uint64_t)params->n_epochs *
                                                   6u * sizeof(float));
                if (disc_out.buf != NULL) {
                    step = lcm_u64(
                        step, cacheline_step_u64((uint64_t)params->n_epochs *
                                                 2u * sizeof(float)));
                }
                if (final_state_out.buf != NULL) {
                    step = lcm_u64(
                        step, cacheline_step_u64(BM_GNSS_TRACK_STATE_STRIDE *
                                                 sizeof(float)));
                }
                double frac = hetero_choose_frac(ctx, GNOP_TRACK, key, init_f,
                                                 &is_probe, &force_int);
                g_n = choose_aligned_split(params->n_chan, frac, step,
                                           force_int);
            }
        }

        uint64_t wall0 = bm_cpu_now_ns();
        double g_ns = 0.0, c_ns = 0.0, gpu_ts_ns = 0.0;
        bm_status gst = BM_OK, cst = BM_OK;
        GnStatHost gstat;
        memset(&gstat, 0, sizeof gstat);
        double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;

        BmGnssScratch *sc = nil;
        id<MTLCommandBuffer> cb = nil;
        uint64_t g0 = 0ull;
        if (g_n > 0u) {
            sc = [ctx->pool borrowForDevice:ctx->dev];
            if (sc == nil) return BM_ERR_MEMORY;
            cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                [ctx->pool recycle:sc];
                return BM_ERR_METAL;
            }
            gst = track_encode_range(ctx, cb, sc, iq_in, prn_ids, init_state,
                                     corr_out, disc_out, final_state_out,
                                     no_sum, params, 0u, g_n, info != NULL);
            if (gst != BM_OK) {
                [ctx->pool recycle:sc];
                return gst;
            }
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
            g0 = bm_cpu_now_ns();
            [cb commit];
        }
        if (g_n < params->n_chan) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_gnss_cpu_track_range(
                (const float *)shared_ptr(iq_in),
                (const uint32_t *)shared_ptr(prn_ids),
                (const float *)shared_ptr(init_state),
                (float *)shared_ptr(corr_out), (float *)shared_ptr(disc_out),
                (float *)shared_ptr(final_state_out), params, g_n,
                params->n_chan, &c_tot, &c_sc, &c_ss, &c_pk);
            c_ns = (double)(bm_cpu_now_ns() - c0);
        }
        int gpu_early = 0;
        if (g_n > 0u) {
            bm_status wst = wait_cb_sc(cb, sc, info != NULL || is_probe == 1,
                                       &gpu_ts_ns, &gpu_early);
            g_ns = (double)(bm_cpu_now_ns() - g0);
            memcpy(&gstat, sc->_sh[SH_STAT].contents, sizeof gstat);
            [ctx->pool recycle:sc];
            gst = wst != BM_OK ? wst : flags_to_status(gstat.status_flags);
        }
        bm_status final_st = merge_err(gst, cst);
        if (final_st != BM_OK) return final_st;

        if (eff == BM_GNSS_HETERO) {
            double wall_ns = (double)(bm_cpu_now_ns() - wall0);
            double g_eff = gpu_ts_ns > 0.0 ? (gpu_ts_ns + 40000.0) : g_ns;
            int g_shad = (gpu_ts_ns <= 0.0) && gpu_early;
            hetero_record(ctx, GNOP_TRACK, key, g_n, params->n_chan - g_n,
                          g_eff, c_ns, wall_ns, init_f, g_shad);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_n;
            info->cpu_items = params->n_chan - g_n;
            info->total_value = (double)gstat.total + c_tot;
            double msc = 0.0, mss = 0.0;
            merge_ssq_host((double)gstat.ssq.sc, (double)gstat.ssq.ss, c_sc,
                           c_ss, &msc, &mss);
            size_t tot_ep = (size_t)params->n_chan * params->n_epochs;
            info->output_rms =
                msc > 0.0 ? msc * sqrt(mss / (double)tot_ep) : 0.0;
            info->output_peak =
                (double)gstat.peak > c_pk ? (double)gstat.peak : c_pk;
            info->gpu_ns = gpu_ts_ns;
        }
        return BM_OK;
    }
}

// ===========================================================================
// Pillar 3: Ephemeris & Atmosphere Encode & Sync
// ===========================================================================

static bm_status ephem_check_bufs(
    bm_gpu_gnss *ctx, bm_gnss_buf ephem, bm_gnss_buf t_tx, bm_gnss_buf rx_ecef,
    bm_gnss_buf klob_alpha, bm_gnss_buf klob_beta, bm_gnss_buf meteo,
    bm_gnss_buf sat_ecef_out, bm_gnss_buf sat_clk_out, bm_gnss_buf atmos_out,
    bm_gnss_buf el_az_out, bm_gnss_buf summary,
    const bm_gnss_ephem_params *params)
{
    id<MTLDevice> dev = ctx->dev;
    const size_t bs = (size_t)params->batch * params->n_sat;
    const size_t ep_rows = (params->flags & BM_GNSS_EPHEM_FLAG_SHARED_EPHEM)
                               ? (size_t)params->n_sat
                               : bs;
    const size_t ep_bytes = ep_rows * BM_GNSS_EPHEM_STRIDE * sizeof(float);
    const size_t tt_bytes = bs * sizeof(float);
    const size_t rx_bytes = (size_t)params->batch * 3u * sizeof(float);
    const size_t k_bytes = 4u * sizeof(float);
    const size_t se_bytes = bs * 3u * sizeof(float);
    const size_t sc_bytes = bs * sizeof(float);
    const size_t at_bytes = bs * 2u * sizeof(float);

    id<MTLBuffer> bep = (__bridge id<MTLBuffer>)ephem.buf;
    id<MTLBuffer> btt = (__bridge id<MTLBuffer>)t_tx.buf;
    id<MTLBuffer> brx = (__bridge id<MTLBuffer>)rx_ecef.buf;
    id<MTLBuffer> bka = (__bridge id<MTLBuffer>)klob_alpha.buf;
    id<MTLBuffer> bkb = (__bridge id<MTLBuffer>)klob_beta.buf;
    id<MTLBuffer> bmet = (__bridge id<MTLBuffer>)meteo.buf;
    id<MTLBuffer> bse = (__bridge id<MTLBuffer>)sat_ecef_out.buf;
    id<MTLBuffer> bsc = (__bridge id<MTLBuffer>)sat_clk_out.buf;
    id<MTLBuffer> bat = (__bridge id<MTLBuffer>)atmos_out.buf;
    id<MTLBuffer> bea = (__bridge id<MTLBuffer>)el_az_out.buf;
    id<MTLBuffer> bsum = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, bep, ephem.off, ep_bytes) ||
        !check_range(dev, btt, t_tx.off, tt_bytes) ||
        !check_range(dev, brx, rx_ecef.off, rx_bytes) ||
        !check_range(dev, bse, sat_ecef_out.off, se_bytes) ||
        !check_range(dev, bsc, sat_clk_out.off, sc_bytes) ||
        !check_range(dev, bat, atmos_out.off, at_bytes)) {
        return BM_ERR_ARG;
    }
    if (bka != nil && !check_range(dev, bka, klob_alpha.off, k_bytes)) {
        return BM_ERR_ARG;
    }
    if (bkb != nil && !check_range(dev, bkb, klob_beta.off, k_bytes)) {
        return BM_ERR_ARG;
    }
    if (bmet != nil && !check_range(dev, bmet, meteo.off, rx_bytes)) {
        return BM_ERR_ARG;
    }
    if (bea != nil && !check_range(dev, bea, el_az_out.off, at_bytes)) {
        return BM_ERR_ARG;
    }
    if (bsum != nil && !check_range(dev, bsum, summary.off, GN_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    gn_mtl_range outs[5] = {
        {bse, sat_ecef_out.off, se_bytes},
        {bsc, sat_clk_out.off, sc_bytes},
        {bat, atmos_out.off, at_bytes},
        {bea, el_az_out.off, bea != nil ? at_bytes : 0u},
        {bsum, summary.off, bsum != nil ? GN_SUM_BYTES : 0u},
    };
    gn_mtl_range ins[6] = {
        {bep, ephem.off, ep_bytes},
        {btt, t_tx.off, tt_bytes},
        {brx, rx_ecef.off, rx_bytes},
        {bka, klob_alpha.off, bka != nil ? k_bytes : 0u},
        {bkb, klob_beta.off, bkb != nil ? k_bytes : 0u},
        {bmet, meteo.off, bmet != nil ? rx_bytes : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 6u)) return BM_ERR_ARG;
    return BM_OK;
}

static bm_status ephem_encode_range(
    bm_gpu_gnss *ctx, id<MTLCommandBuffer> cb, BmGnssScratch *sc,
    bm_gnss_buf ephem, bm_gnss_buf t_tx, bm_gnss_buf rx_ecef,
    bm_gnss_buf klob_alpha, bm_gnss_buf klob_beta, bm_gnss_buf meteo,
    bm_gnss_buf sat_ecef_out, bm_gnss_buf sat_clk_out, bm_gnss_buf atmos_out,
    bm_gnss_buf el_az_out, bm_gnss_buf summary,
    const bm_gnss_ephem_params *params, uint32_t b0, uint32_t b1,
    int want_summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const gn_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_EPHEM_VAL, 256u) ||
        !pso_fits(c, K_EPHEM_RX_PREP, 128u) ||
        !pso_fits(c, K_EPHEM_SOLVE, 128u) || !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint32_t n_b = b1 - b0;
    gn_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(GnStatHost);
    need.priv[SC_DUMMY] = 64u;
    need.priv[SC_0] = (size_t)n_b * 4u * sizeof(float); // rx_prep float4
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    GnEphemP gp;
    memset(&gp, 0, sizeof gp);
    gp.b_start = b0;
    gp.b_end = b1;
    gp.S = params->n_sat;
    gp.shared_ep = (params->flags & BM_GNSS_EPHEM_FLAG_SHARED_EPHEM) ? 1u : 0u;
    gp.has_ka = klob_alpha.buf != NULL ? 1u : 0u;
    gp.has_kb = klob_beta.buf != NULL ? 1u : 0u;
    gp.has_meteo = meteo.buf != NULL ? 1u : 0u;
    gp.has_elaz = el_az_out.buf != NULL ? 1u : 0u;
    gp.alpha[0] = 1.1176e-8f;
    gp.alpha[1] = 2.2352e-8f;
    gp.alpha[2] = -5.9605e-8f;
    gp.alpha[3] = -1.1921e-7f;
    gp.beta[0] = 1.1674e5f;
    gp.beta[1] = 3.2768e4f;
    gp.beta[2] = -1.9661e5f;
    gp.beta[3] = -1.9661e5f;

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    id<MTLBuffer> st_b = sc->_sh[SH_STAT];
    id<MTLBuffer> bep = (__bridge id<MTLBuffer>)ephem.buf;
    id<MTLBuffer> btt = (__bridge id<MTLBuffer>)t_tx.buf;
    id<MTLBuffer> brx = (__bridge id<MTLBuffer>)rx_ecef.buf;
    id<MTLBuffer> bka =
        klob_alpha.buf != NULL ? (__bridge id<MTLBuffer>)klob_alpha.buf : dum;
    id<MTLBuffer> bkb =
        klob_beta.buf != NULL ? (__bridge id<MTLBuffer>)klob_beta.buf : dum;
    id<MTLBuffer> bmet =
        meteo.buf != NULL ? (__bridge id<MTLBuffer>)meteo.buf : dum;
    id<MTLBuffer> bse = (__bridge id<MTLBuffer>)sat_ecef_out.buf;
    id<MTLBuffer> bsc = (__bridge id<MTLBuffer>)sat_clk_out.buf;
    id<MTLBuffer> bat = (__bridge id<MTLBuffer>)atmos_out.buf;
    id<MTLBuffer> bea =
        el_az_out.buf != NULL ? (__bridge id<MTLBuffer>)el_az_out.buf : dum;
    id<MTLBuffer> bsum =
        summary.buf != NULL ? (__bridge id<MTLBuffer>)summary.buf : nil;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_stat(enc, c, st_b);
    [enc setComputePipelineState:c->pso[K_EPHEM_VAL]];
    [enc setBuffer:bep offset:ephem.off atIndex:0];
    [enc setBuffer:btt offset:t_tx.off atIndex:1];
    [enc setBuffer:brx offset:rx_ecef.off atIndex:2];
    [enc setBuffer:bka offset:klob_alpha.buf != NULL ? klob_alpha.off : 0u atIndex:3];
    [enc setBuffer:bkb offset:klob_beta.buf != NULL ? klob_beta.off : 0u atIndex:4];
    [enc setBuffer:bmet offset:meteo.buf != NULL ? meteo.off : 0u atIndex:5];
    [enc setBuffer:st_b offset:0u atIndex:6];
    [enc setBytes:&gp length:sizeof(gp) atIndex:7];
    uint32_t vtg = div_up(n_b * params->n_sat, 256u);
    if (vtg > 256u) vtg = 256u;
    [enc dispatchThreadgroups:MTLSizeMake(vtg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_EPHEM_RX_PREP]];
    [enc setBuffer:brx offset:rx_ecef.off atIndex:0];
    [enc setBuffer:bmet offset:meteo.buf != NULL ? meteo.off : 0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_b, 128u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_EPHEM_SOLVE]];
    [enc setBuffer:bep offset:ephem.off atIndex:0];
    [enc setBuffer:btt offset:t_tx.off atIndex:1];
    [enc setBuffer:brx offset:rx_ecef.off atIndex:2];
    [enc setBuffer:bka offset:klob_alpha.buf != NULL ? klob_alpha.off : 0u atIndex:3];
    [enc setBuffer:bkb offset:klob_beta.buf != NULL ? klob_beta.off : 0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:5];
    [enc setBuffer:bse offset:sat_ecef_out.off atIndex:6];
    [enc setBuffer:bsc offset:sat_clk_out.off atIndex:7];
    [enc setBuffer:bat offset:atmos_out.off atIndex:8];
    [enc setBuffer:bea offset:el_az_out.buf != NULL ? el_az_out.off : 0u atIndex:9];
    [enc setBuffer:st_b offset:0u atIndex:10];
    [enc setBytes:&gp length:sizeof(gp) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_b * params->n_sat, 128u), 1u,
                                          1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (want_summary || bsum != nil) {
        enc_summary(enc, c, bat, atmos_out.off, st_b, bsum, summary.off, dum,
                    b0 * params->n_sat, n_b * params->n_sat, 2u);
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_gnss_ephem_atmos_f32_encode(
    bm_gpu_gnss *ctx, void *cb_ptr, bm_gnss_buf ephem, bm_gnss_buf t_tx,
    bm_gnss_buf rx_ecef, bm_gnss_buf klob_alpha, bm_gnss_buf klob_beta,
    bm_gnss_buf meteo, bm_gnss_buf sat_ecef_out, bm_gnss_buf sat_clk_out,
    bm_gnss_buf atmos_out, bm_gnss_buf el_az_out, bm_gnss_buf summary,
    const bm_gnss_ephem_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnss_ephem_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
        st = ephem_check_bufs(ctx, ephem, t_tx, rx_ecef, klob_alpha, klob_beta,
                              meteo, sat_ecef_out, sat_clk_out, atmos_out,
                              el_az_out, summary, params);
        if (st != BM_OK) return st;
        BmGnssScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = ephem_encode_range(ctx, cb, sc, ephem, t_tx, rx_ecef, klob_alpha,
                                klob_beta, meteo, sat_ecef_out, sat_clk_out,
                                atmos_out, el_az_out, summary, params, 0u,
                                params->batch, summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_gnss_ephem_atmos_f32(
    bm_gpu_gnss *ctx, bm_gnss_buf ephem, bm_gnss_buf t_tx, bm_gnss_buf rx_ecef,
    bm_gnss_buf klob_alpha, bm_gnss_buf klob_beta, bm_gnss_buf meteo,
    bm_gnss_buf sat_ecef_out, bm_gnss_buf sat_clk_out, bm_gnss_buf atmos_out,
    bm_gnss_buf el_az_out, const bm_gnss_ephem_params *params,
    bm_gnss_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnss_ephem_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const bm_gnss_buf all[10] = {
            ephem,       t_tx,         rx_ecef,     klob_alpha, klob_beta,
            meteo,       sat_ecef_out, sat_clk_out, atmos_out,  el_az_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 10u, &has_priv);
        if (st != BM_OK) return st;
        bm_gnss_buf no_sum = {NULL, 0u};
        st = ephem_check_bufs(ctx, ephem, t_tx, rx_ecef, klob_alpha, klob_beta,
                              meteo, sat_ecef_out, sat_clk_out, atmos_out,
                              el_az_out, no_sum, params);
        if (st != BM_OK) return st;

        bm_gnss_mode eff = ctx->mode;
        if (eff == BM_GNSS_AUTO) {
            uint64_t work = (uint64_t)params->batch * params->n_sat;
            eff = (has_priv || work >= 4096ull) ? BM_GNSS_GPU : BM_GNSS_CPU;
        }
        if (eff == BM_GNSS_CPU) {
            return bm_cpu_gnss_ephem_atmos_f32(
                (const float *)shared_ptr(ephem),
                (const float *)shared_ptr(t_tx),
                (const float *)shared_ptr(rx_ecef),
                (const float *)shared_ptr(klob_alpha),
                (const float *)shared_ptr(klob_beta),
                (const float *)shared_ptr(meteo),
                (float *)shared_ptr(sat_ecef_out),
                (float *)shared_ptr(sat_clk_out),
                (float *)shared_ptr(atmos_out), (float *)shared_ptr(el_az_out),
                params, info);
        }

        uint32_t g_n = params->batch;
        uint64_t key = 0ull;
        double init_f = 0.90;
        int is_probe = 0, force_int = 0;
        if (eff == BM_GNSS_HETERO) {
            const bm_gnss_buf houts[4] = {sat_ecef_out, sat_clk_out, atmos_out,
                                          el_az_out};
            key = gn_shape_key(GNOP_EPHEM, params->batch, params->n_sat,
                               params->flags, 0ull);
            if (!any_unaligned128_out(houts, 4u)) {
                uint64_t step = cacheline_step_u64((uint64_t)params->n_sat *
                                                   3u * sizeof(float));
                step = lcm_u64(step, cacheline_step_u64((uint64_t)params->n_sat *
                                                        sizeof(float)));
                step = lcm_u64(step, cacheline_step_u64((uint64_t)params->n_sat *
                                                        2u * sizeof(float)));
                double frac = hetero_choose_frac(ctx, GNOP_EPHEM, key, init_f,
                                                 &is_probe, &force_int);
                g_n = choose_aligned_split(params->batch, frac, step, force_int);
            }
        }

        uint64_t wall0 = bm_cpu_now_ns();
        double g_ns = 0.0, c_ns = 0.0, gpu_ts_ns = 0.0;
        bm_status gst = BM_OK, cst = BM_OK;
        GnStatHost gstat;
        memset(&gstat, 0, sizeof gstat);
        double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;

        BmGnssScratch *sc = nil;
        id<MTLCommandBuffer> cb = nil;
        uint64_t g0 = 0ull;
        if (g_n > 0u) {
            sc = [ctx->pool borrowForDevice:ctx->dev];
            if (sc == nil) return BM_ERR_MEMORY;
            cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                [ctx->pool recycle:sc];
                return BM_ERR_METAL;
            }
            gst = ephem_encode_range(ctx, cb, sc, ephem, t_tx, rx_ecef,
                                     klob_alpha, klob_beta, meteo, sat_ecef_out,
                                     sat_clk_out, atmos_out, el_az_out, no_sum,
                                     params, 0u, g_n, info != NULL);
            if (gst != BM_OK) {
                [ctx->pool recycle:sc];
                return gst;
            }
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
            g0 = bm_cpu_now_ns();
            [cb commit];
        }
        if (g_n < params->batch) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_gnss_cpu_ephem_range(
                (const float *)shared_ptr(ephem),
                (const float *)shared_ptr(t_tx),
                (const float *)shared_ptr(rx_ecef),
                (const float *)shared_ptr(klob_alpha),
                (const float *)shared_ptr(klob_beta),
                (const float *)shared_ptr(meteo),
                (float *)shared_ptr(sat_ecef_out),
                (float *)shared_ptr(sat_clk_out),
                (float *)shared_ptr(atmos_out), (float *)shared_ptr(el_az_out),
                params, g_n, params->batch, &c_tot, &c_sc, &c_ss, &c_pk);
            c_ns = (double)(bm_cpu_now_ns() - c0);
        }
        int gpu_early = 0;
        if (g_n > 0u) {
            bm_status wst = wait_cb_sc(cb, sc, info != NULL || is_probe == 1,
                                       &gpu_ts_ns, &gpu_early);
            g_ns = (double)(bm_cpu_now_ns() - g0);
            memcpy(&gstat, sc->_sh[SH_STAT].contents, sizeof gstat);
            [ctx->pool recycle:sc];
            gst = wst != BM_OK ? wst : flags_to_status(gstat.status_flags);
        }
        bm_status final_st = merge_err(gst, cst);
        if (final_st != BM_OK) return final_st;

        if (eff == BM_GNSS_HETERO) {
            double wall_ns = (double)(bm_cpu_now_ns() - wall0);
            double g_eff = gpu_ts_ns > 0.0 ? (gpu_ts_ns + 40000.0) : g_ns;
            int g_shad = (gpu_ts_ns <= 0.0) && gpu_early;
            hetero_record(ctx, GNOP_EPHEM, key, g_n, params->batch - g_n, g_eff,
                          c_ns, wall_ns, init_f, g_shad);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_n;
            info->cpu_items = params->batch - g_n;
            info->total_value = (double)gstat.total + c_tot;
            double msc = 0.0, mss = 0.0;
            merge_ssq_host((double)gstat.ssq.sc, (double)gstat.ssq.ss, c_sc,
                           c_ss, &msc, &mss);
            size_t tot_s = (size_t)params->batch * params->n_sat;
            info->output_rms =
                msc > 0.0 ? msc * sqrt(mss / (double)tot_s) : 0.0;
            info->output_peak =
                (double)gstat.peak > c_pk ? (double)gstat.peak : c_pk;
            info->gpu_ns = gpu_ts_ns;
        }
        return BM_OK;
    }
}

// ===========================================================================
// Pillar 4: PVT Encode & Sync
// ===========================================================================

static bm_status pvt_check_bufs(
    bm_gpu_gnss *ctx, bm_gnss_buf sat_ecef, bm_gnss_buf pseudorange,
    bm_gnss_buf pr_lo, bm_gnss_buf weights, bm_gnss_buf sat_vel,
    bm_gnss_buf range_rate, bm_gnss_buf init_ecef, bm_gnss_buf pos_out,
    bm_gnss_buf delta_out, bm_gnss_buf geodetic_out, bm_gnss_buf dop_out,
    bm_gnss_buf vel_out, bm_gnss_buf residual_out, bm_gnss_buf summary,
    const bm_gnss_pvt_params *params)
{
    id<MTLDevice> dev = ctx->dev;
    if (vel_out.buf != NULL && (sat_vel.buf == NULL || range_rate.buf == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t B = params->batch, S = params->n_sat;
    const size_t sat_bytes = B * S * 3u * sizeof(float);
    const size_t pr_bytes = B * S * sizeof(float);
    const size_t p4_bytes = B * 4u * sizeof(float);
    const size_t p3_bytes = B * 3u * sizeof(float);
    const size_t dop_bytes = B * 5u * sizeof(float);

    id<MTLBuffer> bsat = (__bridge id<MTLBuffer>)sat_ecef.buf;
    id<MTLBuffer> bpr = (__bridge id<MTLBuffer>)pseudorange.buf;
    id<MTLBuffer> bplo = (__bridge id<MTLBuffer>)pr_lo.buf;
    id<MTLBuffer> bw = (__bridge id<MTLBuffer>)weights.buf;
    id<MTLBuffer> bsv = (__bridge id<MTLBuffer>)sat_vel.buf;
    id<MTLBuffer> brr = (__bridge id<MTLBuffer>)range_rate.buf;
    id<MTLBuffer> bini = (__bridge id<MTLBuffer>)init_ecef.buf;
    id<MTLBuffer> bpos = (__bridge id<MTLBuffer>)pos_out.buf;
    id<MTLBuffer> bdel = (__bridge id<MTLBuffer>)delta_out.buf;
    id<MTLBuffer> bgeo = (__bridge id<MTLBuffer>)geodetic_out.buf;
    id<MTLBuffer> bdop = (__bridge id<MTLBuffer>)dop_out.buf;
    id<MTLBuffer> bvel = (__bridge id<MTLBuffer>)vel_out.buf;
    id<MTLBuffer> bres = (__bridge id<MTLBuffer>)residual_out.buf;
    id<MTLBuffer> bsum = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, bsat, sat_ecef.off, sat_bytes) ||
        !check_range(dev, bpr, pseudorange.off, pr_bytes) ||
        !check_range(dev, bpos, pos_out.off, p4_bytes)) {
        return BM_ERR_ARG;
    }
    if (bplo != nil && !check_range(dev, bplo, pr_lo.off, pr_bytes)) {
        return BM_ERR_ARG;
    }
    if (bw != nil && !check_range(dev, bw, weights.off, pr_bytes)) {
        return BM_ERR_ARG;
    }
    if (bvel != nil) {
        if (!check_range(dev, bvel, vel_out.off, p4_bytes) ||
            !check_range(dev, bsv, sat_vel.off, sat_bytes) ||
            !check_range(dev, brr, range_rate.off, pr_bytes)) {
            return BM_ERR_ARG;
        }
    }
    if (bini != nil && !check_range(dev, bini, init_ecef.off, p4_bytes)) {
        return BM_ERR_ARG;
    }
    if (bdel != nil && !check_range(dev, bdel, delta_out.off, p4_bytes)) {
        return BM_ERR_ARG;
    }
    if (bgeo != nil && !check_range(dev, bgeo, geodetic_out.off, p3_bytes)) {
        return BM_ERR_ARG;
    }
    if (bdop != nil && !check_range(dev, bdop, dop_out.off, dop_bytes)) {
        return BM_ERR_ARG;
    }
    if (bres != nil && !check_range(dev, bres, residual_out.off, pr_bytes)) {
        return BM_ERR_ARG;
    }
    if (bsum != nil && !check_range(dev, bsum, summary.off, GN_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    gn_mtl_range outs[7] = {
        {bpos, pos_out.off, p4_bytes},
        {bdel, delta_out.off, bdel != nil ? p4_bytes : 0u},
        {bgeo, geodetic_out.off, bgeo != nil ? p3_bytes : 0u},
        {bdop, dop_out.off, bdop != nil ? dop_bytes : 0u},
        {bvel, vel_out.off, bvel != nil ? p4_bytes : 0u},
        {bres, residual_out.off, bres != nil ? pr_bytes : 0u},
        {bsum, summary.off, bsum != nil ? GN_SUM_BYTES : 0u},
    };
    gn_mtl_range ins[7] = {
        {bsat, sat_ecef.off, sat_bytes},
        {bpr, pseudorange.off, pr_bytes},
        {bplo, pr_lo.off, bplo != nil ? pr_bytes : 0u},
        {bw, weights.off, bw != nil ? pr_bytes : 0u},
        {bsv, (bvel != nil && bsv != nil) ? sat_vel.off : 0u,
         (bvel != nil && bsv != nil) ? sat_bytes : 0u},
        {brr, (bvel != nil && brr != nil) ? range_rate.off : 0u,
         (bvel != nil && brr != nil) ? pr_bytes : 0u},
        {bini, init_ecef.off, bini != nil ? p4_bytes : 0u},
    };
    if (check_mtl_overlaps(outs, 7u, ins, 7u)) return BM_ERR_ARG;
    return BM_OK;
}

static bm_status pvt_encode_range(
    bm_gpu_gnss *ctx, id<MTLCommandBuffer> cb, BmGnssScratch *sc,
    bm_gnss_buf sat_ecef, bm_gnss_buf pseudorange, bm_gnss_buf pr_lo,
    bm_gnss_buf weights, bm_gnss_buf sat_vel, bm_gnss_buf range_rate,
    bm_gnss_buf init_ecef, bm_gnss_buf pos_out, bm_gnss_buf delta_out,
    bm_gnss_buf geodetic_out, bm_gnss_buf dop_out, bm_gnss_buf vel_out,
    bm_gnss_buf residual_out, bm_gnss_buf summary,
    const bm_gnss_pvt_params *params, uint32_t b0, uint32_t b1,
    int want_summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const gn_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_PVT_VAL, 256u) || !pso_fits(c, K_PVT_SOLVE, 128u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    gn_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(GnStatHost);
    need.priv[SC_DUMMY] = 64u;
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    GnPvtP gp;
    memset(&gp, 0, sizeof gp);
    gp.b_start = b0;
    gp.b_end = b1;
    gp.S = params->n_sat;
    gp.max_iters = params->max_iters == 0u ? 20u : params->max_iters;
    gp.loss = (uint32_t)params->loss;
    gp.has_prlo = pr_lo.buf != NULL ? 1u : 0u;
    gp.has_w = weights.buf != NULL ? 1u : 0u;
    gp.has_init = init_ecef.buf != NULL ? 1u : 0u;
    gp.has_delta = delta_out.buf != NULL ? 1u : 0u;
    gp.has_geo = geodetic_out.buf != NULL ? 1u : 0u;
    gp.has_dop = dop_out.buf != NULL ? 1u : 0u;
    gp.has_vel = vel_out.buf != NULL ? 1u : 0u;
    gp.has_res = residual_out.buf != NULL ? 1u : 0u;
    gp.huber_k = params->huber_k == 0.0f ? 10.0f : params->huber_k;
    gp.tol = params->tol == 0.0f ? 1e-5f : params->tol;

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    id<MTLBuffer> st_b = sc->_sh[SH_STAT];
    id<MTLBuffer> bsat = (__bridge id<MTLBuffer>)sat_ecef.buf;
    id<MTLBuffer> bpr = (__bridge id<MTLBuffer>)pseudorange.buf;
    id<MTLBuffer> bplo =
        pr_lo.buf != NULL ? (__bridge id<MTLBuffer>)pr_lo.buf : dum;
    id<MTLBuffer> bw =
        weights.buf != NULL ? (__bridge id<MTLBuffer>)weights.buf : dum;
    id<MTLBuffer> bsv = (vel_out.buf != NULL && sat_vel.buf != NULL)
                            ? (__bridge id<MTLBuffer>)sat_vel.buf
                            : dum;
    id<MTLBuffer> brr = (vel_out.buf != NULL && range_rate.buf != NULL)
                            ? (__bridge id<MTLBuffer>)range_rate.buf
                            : dum;
    id<MTLBuffer> bini =
        init_ecef.buf != NULL ? (__bridge id<MTLBuffer>)init_ecef.buf : dum;
    id<MTLBuffer> bpos = (__bridge id<MTLBuffer>)pos_out.buf;
    id<MTLBuffer> bdel =
        delta_out.buf != NULL ? (__bridge id<MTLBuffer>)delta_out.buf : dum;
    id<MTLBuffer> bgeo = geodetic_out.buf != NULL
                             ? (__bridge id<MTLBuffer>)geodetic_out.buf
                             : dum;
    id<MTLBuffer> bdop =
        dop_out.buf != NULL ? (__bridge id<MTLBuffer>)dop_out.buf : dum;
    id<MTLBuffer> bvel =
        vel_out.buf != NULL ? (__bridge id<MTLBuffer>)vel_out.buf : dum;
    id<MTLBuffer> bres = residual_out.buf != NULL
                             ? (__bridge id<MTLBuffer>)residual_out.buf
                             : dum;
    id<MTLBuffer> bsum =
        summary.buf != NULL ? (__bridge id<MTLBuffer>)summary.buf : nil;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    const uint32_t n_b = b1 - b0;
    enc_zero_stat(enc, c, st_b);
    uint32_t vtg = div_up(n_b, 256u);
    if (vtg > 256u) vtg = 256u;
    [enc setComputePipelineState:c->pso[K_PVT_VAL]];
    [enc setBuffer:bsat offset:sat_ecef.off atIndex:0];
    [enc setBuffer:bpr offset:pseudorange.off atIndex:1];
    [enc setBuffer:bplo offset:pr_lo.buf != NULL ? pr_lo.off : 0u atIndex:2];
    [enc setBuffer:bw offset:weights.buf != NULL ? weights.off : 0u atIndex:3];
    [enc setBuffer:bsv
            offset:(vel_out.buf != NULL && sat_vel.buf != NULL) ? sat_vel.off
                                                                : 0u
           atIndex:4];
    [enc setBuffer:brr
            offset:(vel_out.buf != NULL && range_rate.buf != NULL)
                       ? range_rate.off
                       : 0u
           atIndex:5];
    [enc setBuffer:bini
            offset:init_ecef.buf != NULL ? init_ecef.off : 0u
           atIndex:6];
    [enc setBuffer:st_b offset:0u atIndex:7];
    [enc setBytes:&gp length:sizeof(gp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(vtg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_PVT_SOLVE]];
    [enc setBuffer:bsat offset:sat_ecef.off atIndex:0];
    [enc setBuffer:bpr offset:pseudorange.off atIndex:1];
    [enc setBuffer:bplo offset:pr_lo.buf != NULL ? pr_lo.off : 0u atIndex:2];
    [enc setBuffer:bw offset:weights.buf != NULL ? weights.off : 0u atIndex:3];
    [enc setBuffer:bsv
            offset:(vel_out.buf != NULL && sat_vel.buf != NULL) ? sat_vel.off
                                                                : 0u
           atIndex:4];
    [enc setBuffer:brr
            offset:(vel_out.buf != NULL && range_rate.buf != NULL)
                       ? range_rate.off
                       : 0u
           atIndex:5];
    [enc setBuffer:bini
            offset:init_ecef.buf != NULL ? init_ecef.off : 0u
           atIndex:6];
    [enc setBuffer:bpos offset:pos_out.off atIndex:7];
    [enc setBuffer:bdel
            offset:delta_out.buf != NULL ? delta_out.off : 0u
           atIndex:8];
    [enc setBuffer:bgeo
            offset:geodetic_out.buf != NULL ? geodetic_out.off : 0u
           atIndex:9];
    [enc setBuffer:bdop offset:dop_out.buf != NULL ? dop_out.off : 0u atIndex:10];
    [enc setBuffer:bvel offset:vel_out.buf != NULL ? vel_out.off : 0u atIndex:11];
    [enc setBuffer:bres
            offset:residual_out.buf != NULL ? residual_out.off : 0u
           atIndex:12];
    [enc setBuffer:st_b offset:0u atIndex:13];
    [enc setBytes:&gp length:sizeof(gp) atIndex:14];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_b, 128u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (want_summary || bsum != nil) {
        enc_summary(enc, c, bpos, pos_out.off, st_b, bsum, summary.off, dum, b0,
                    n_b, 4u);
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_gnss_pvt_f32_encode(
    bm_gpu_gnss *ctx, void *cb_ptr, bm_gnss_buf sat_ecef,
    bm_gnss_buf pseudorange, bm_gnss_buf pr_lo, bm_gnss_buf weights,
    bm_gnss_buf sat_vel, bm_gnss_buf range_rate, bm_gnss_buf init_ecef,
    bm_gnss_buf pos_out, bm_gnss_buf delta_out, bm_gnss_buf geodetic_out,
    bm_gnss_buf dop_out, bm_gnss_buf vel_out, bm_gnss_buf residual_out,
    bm_gnss_buf summary, const bm_gnss_pvt_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnss_pvt_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
        st = pvt_check_bufs(ctx, sat_ecef, pseudorange, pr_lo, weights, sat_vel,
                            range_rate, init_ecef, pos_out, delta_out,
                            geodetic_out, dop_out, vel_out, residual_out,
                            summary, params);
        if (st != BM_OK) return st;
        BmGnssScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = pvt_encode_range(ctx, cb, sc, sat_ecef, pseudorange, pr_lo,
                              weights, sat_vel, range_rate, init_ecef, pos_out,
                              delta_out, geodetic_out, dop_out, vel_out,
                              residual_out, summary, params, 0u, params->batch,
                              summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_gnss_pvt_f32(
    bm_gpu_gnss *ctx, bm_gnss_buf sat_ecef, bm_gnss_buf pseudorange,
    bm_gnss_buf pr_lo, bm_gnss_buf weights, bm_gnss_buf sat_vel,
    bm_gnss_buf range_rate, bm_gnss_buf init_ecef, bm_gnss_buf pos_out,
    bm_gnss_buf delta_out, bm_gnss_buf geodetic_out, bm_gnss_buf dop_out,
    bm_gnss_buf vel_out, bm_gnss_buf residual_out,
    const bm_gnss_pvt_params *params, bm_gnss_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnss_pvt_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const bm_gnss_buf all[13] = {
            sat_ecef,     pseudorange, pr_lo,      weights,   sat_vel,
            range_rate,   init_ecef,   pos_out,    delta_out, geodetic_out,
            dop_out,      vel_out,     residual_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 13u, &has_priv);
        if (st != BM_OK) return st;
        bm_gnss_buf no_sum = {NULL, 0u};
        st = pvt_check_bufs(ctx, sat_ecef, pseudorange, pr_lo, weights, sat_vel,
                            range_rate, init_ecef, pos_out, delta_out,
                            geodetic_out, dop_out, vel_out, residual_out,
                            no_sum, params);
        if (st != BM_OK) return st;

        bm_gnss_mode eff = ctx->mode;
        if (eff == BM_GNSS_AUTO) {
            eff = (has_priv || params->batch >= 512u) ? BM_GNSS_GPU
                                                      : BM_GNSS_CPU;
        }
        if (eff == BM_GNSS_CPU) {
            return bm_cpu_gnss_pvt_f32(
                (const float *)shared_ptr(sat_ecef),
                (const float *)shared_ptr(pseudorange),
                (const float *)shared_ptr(pr_lo),
                (const float *)shared_ptr(weights),
                (const float *)shared_ptr(sat_vel),
                (const float *)shared_ptr(range_rate),
                (const float *)shared_ptr(init_ecef),
                (float *)shared_ptr(pos_out), (float *)shared_ptr(delta_out),
                (float *)shared_ptr(geodetic_out),
                (float *)shared_ptr(dop_out), (float *)shared_ptr(vel_out),
                (float *)shared_ptr(residual_out), params, info);
        }

        uint32_t g_n = params->batch;
        uint64_t key = 0ull;
        double init_f = 0.80;
        int is_probe = 0, force_int = 0;
        if (eff == BM_GNSS_HETERO) {
            const bm_gnss_buf houts[6] = {pos_out, delta_out, geodetic_out,
                                          dop_out, vel_out,   residual_out};
            key = gn_shape_key(GNOP_PVT, params->batch, params->n_sat,
                               (uint64_t)params->loss,
                               vel_out.buf != NULL ? 1ull : 0ull);
            if (!any_unaligned128_out(houts, 6u)) {
                uint64_t step = cacheline_step_u64(4u * sizeof(float));
                if (geodetic_out.buf != NULL) {
                    step = lcm_u64(step, cacheline_step_u64(3u * sizeof(float)));
                }
                if (dop_out.buf != NULL) {
                    step = lcm_u64(step, cacheline_step_u64(5u * sizeof(float)));
                }
                if (residual_out.buf != NULL) {
                    step = lcm_u64(
                        step, cacheline_step_u64((uint64_t)params->n_sat *
                                                 sizeof(float)));
                }
                double frac = hetero_choose_frac(ctx, GNOP_PVT, key, init_f,
                                                 &is_probe, &force_int);
                g_n = choose_aligned_split(params->batch, frac, step, force_int);
            }
        }

        uint64_t wall0 = bm_cpu_now_ns();
        double g_ns = 0.0, c_ns = 0.0, gpu_ts_ns = 0.0;
        bm_status gst = BM_OK, cst = BM_OK;
        GnStatHost gstat;
        memset(&gstat, 0, sizeof gstat);
        double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_it = 0u;

        BmGnssScratch *sc = nil;
        id<MTLCommandBuffer> cb = nil;
        uint64_t g0 = 0ull;
        if (g_n > 0u) {
            sc = [ctx->pool borrowForDevice:ctx->dev];
            if (sc == nil) return BM_ERR_MEMORY;
            cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                [ctx->pool recycle:sc];
                return BM_ERR_METAL;
            }
            gst = pvt_encode_range(ctx, cb, sc, sat_ecef, pseudorange, pr_lo,
                                   weights, sat_vel, range_rate, init_ecef,
                                   pos_out, delta_out, geodetic_out, dop_out,
                                   vel_out, residual_out, no_sum, params, 0u,
                                   g_n, info != NULL);
            if (gst != BM_OK) {
                [ctx->pool recycle:sc];
                return gst;
            }
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
            g0 = bm_cpu_now_ns();
            [cb commit];
        }
        if (g_n < params->batch) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_gnss_cpu_pvt_range(
                (const float *)shared_ptr(sat_ecef),
                (const float *)shared_ptr(pseudorange),
                (const float *)shared_ptr(pr_lo),
                (const float *)shared_ptr(weights),
                (const float *)shared_ptr(sat_vel),
                (const float *)shared_ptr(range_rate),
                (const float *)shared_ptr(init_ecef),
                (float *)shared_ptr(pos_out), (float *)shared_ptr(delta_out),
                (float *)shared_ptr(geodetic_out),
                (float *)shared_ptr(dop_out), (float *)shared_ptr(vel_out),
                (float *)shared_ptr(residual_out), params, g_n, params->batch,
                &c_tot, &c_it, &c_sc, &c_ss, &c_pk);
            c_ns = (double)(bm_cpu_now_ns() - c0);
        }
        int gpu_early = 0;
        if (g_n > 0u) {
            bm_status wst = wait_cb_sc(cb, sc, info != NULL || is_probe == 1,
                                       &gpu_ts_ns, &gpu_early);
            g_ns = (double)(bm_cpu_now_ns() - g0);
            memcpy(&gstat, sc->_sh[SH_STAT].contents, sizeof gstat);
            [ctx->pool recycle:sc];
            gst = wst != BM_OK ? wst : flags_to_status(gstat.status_flags);
        }
        bm_status final_st = merge_err(gst, cst);
        if (final_st != BM_OK) return final_st;

        if (eff == BM_GNSS_HETERO) {
            double wall_ns = (double)(bm_cpu_now_ns() - wall0);
            double g_eff = gpu_ts_ns > 0.0 ? (gpu_ts_ns + 40000.0) : g_ns;
            int g_shad = (gpu_ts_ns <= 0.0) && gpu_early;
            hetero_record(ctx, GNOP_PVT, key, g_n, params->batch - g_n, g_eff,
                          c_ns, wall_ns, init_f, g_shad);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_n;
            info->cpu_items = params->batch - g_n;
            info->iters_used =
                gstat.iters_max > c_it ? gstat.iters_max : c_it;
            info->total_value = (double)gstat.total + c_tot;
            double msc = 0.0, mss = 0.0;
            merge_ssq_host((double)gstat.ssq.sc, (double)gstat.ssq.ss, c_sc,
                           c_ss, &msc, &mss);
            info->output_rms =
                msc > 0.0 ? msc * sqrt(mss / (double)params->batch) : 0.0;
            info->output_peak =
                (double)gstat.peak > c_pk ? (double)gstat.peak : c_pk;
            info->gpu_ns = gpu_ts_ns;
        }
        return BM_OK;
    }
}

// ===========================================================================
// Pillar 5: LAMBDA Encode & Sync
// ===========================================================================

static bm_status lam_check_bufs(
    bm_gpu_gnss *ctx, bm_gnss_buf a_float, bm_gnss_buf q_a,
    bm_gnss_buf a_best_out, bm_gnss_buf a_second_out, bm_gnss_buf dist_out,
    bm_gnss_buf ratio_out, bm_gnss_buf z_mat_out, bm_gnss_buf cond_out,
    bm_gnss_buf summary, const bm_gnss_lambda_params *params)
{
    id<MTLDevice> dev = ctx->dev;
    const size_t B = params->batch, n = params->n_amb;
    const size_t af_bytes = B * n * sizeof(float);
    const size_t qa_bytes = B * n * n * sizeof(float);
    const size_t ai_bytes = B * n * sizeof(int32_t);
    const size_t d2_bytes = B * 2u * sizeof(float);
    const size_t b_bytes = B * sizeof(float);
    const size_t zm_bytes = B * n * n * sizeof(int32_t);

    id<MTLBuffer> baf = (__bridge id<MTLBuffer>)a_float.buf;
    id<MTLBuffer> bqa = (__bridge id<MTLBuffer>)q_a.buf;
    id<MTLBuffer> bab = (__bridge id<MTLBuffer>)a_best_out.buf;
    id<MTLBuffer> bas = (__bridge id<MTLBuffer>)a_second_out.buf;
    id<MTLBuffer> bd = (__bridge id<MTLBuffer>)dist_out.buf;
    id<MTLBuffer> br = (__bridge id<MTLBuffer>)ratio_out.buf;
    id<MTLBuffer> bz = (__bridge id<MTLBuffer>)z_mat_out.buf;
    id<MTLBuffer> bc = (__bridge id<MTLBuffer>)cond_out.buf;
    id<MTLBuffer> bsum = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, baf, a_float.off, af_bytes) ||
        !check_range(dev, bqa, q_a.off, qa_bytes) ||
        !check_range(dev, bab, a_best_out.off, ai_bytes) ||
        !check_range(dev, bd, dist_out.off, d2_bytes)) {
        return BM_ERR_ARG;
    }
    if (bas != nil && !check_range(dev, bas, a_second_out.off, ai_bytes)) {
        return BM_ERR_ARG;
    }
    if (br != nil && !check_range(dev, br, ratio_out.off, b_bytes)) {
        return BM_ERR_ARG;
    }
    if (bz != nil && !check_range(dev, bz, z_mat_out.off, zm_bytes)) {
        return BM_ERR_ARG;
    }
    if (bc != nil && !check_range(dev, bc, cond_out.off, d2_bytes)) {
        return BM_ERR_ARG;
    }
    if (bsum != nil && !check_range(dev, bsum, summary.off, GN_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    gn_mtl_range outs[7] = {
        {bab, a_best_out.off, ai_bytes},
        {bas, a_second_out.off, bas != nil ? ai_bytes : 0u},
        {bd, dist_out.off, d2_bytes},
        {br, ratio_out.off, br != nil ? b_bytes : 0u},
        {bz, z_mat_out.off, bz != nil ? zm_bytes : 0u},
        {bc, cond_out.off, bc != nil ? d2_bytes : 0u},
        {bsum, summary.off, bsum != nil ? GN_SUM_BYTES : 0u},
    };
    gn_mtl_range ins[2] = {
        {baf, a_float.off, af_bytes},
        {bqa, q_a.off, qa_bytes},
    };
    if (check_mtl_overlaps(outs, 7u, ins, 2u)) return BM_ERR_ARG;
    return BM_OK;
}

static bm_status lam_encode_range(
    bm_gpu_gnss *ctx, id<MTLCommandBuffer> cb, BmGnssScratch *sc,
    bm_gnss_buf a_float, bm_gnss_buf q_a, bm_gnss_buf a_best_out,
    bm_gnss_buf a_second_out, bm_gnss_buf dist_out, bm_gnss_buf ratio_out,
    bm_gnss_buf z_mat_out, bm_gnss_buf cond_out, bm_gnss_buf summary,
    const bm_gnss_lambda_params *params, uint32_t b0, uint32_t b1,
    int want_summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const gn_gpu_cache *c = lazy_cache_get(ctx);
    const uint32_t n = params->n_amb, n_b = b1 - b0;
    const int k_lam = (n <= 12u) ? K_LAM_SG12
                    : ((n <= 16u) ? K_LAM_SG16
                                  : ((n <= 24u) ? K_LAM_SG24 : K_LAM_SG32));
    if (!pso_fits(c, K_LAM_VAL, 256u) || !pso_fits_sg32(c, k_lam, 32u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    gn_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(GnStatHost);
    need.priv[SC_DUMMY] = 64u;
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    GnLamP gp;
    memset(&gp, 0, sizeof gp);
    gp.b_start = b0;
    gp.b_end = b1;
    gp.n = n;
    gp.max_nodes = params->max_nodes == 0u ? 200000u : params->max_nodes;
    gp.has_sec = a_second_out.buf != NULL ? 1u : 0u;
    gp.has_rat = ratio_out.buf != NULL ? 1u : 0u;
    gp.has_z = z_mat_out.buf != NULL ? 1u : 0u;
    gp.has_cond = cond_out.buf != NULL ? 1u : 0u;

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    id<MTLBuffer> st_b = sc->_sh[SH_STAT];
    id<MTLBuffer> baf = (__bridge id<MTLBuffer>)a_float.buf;
    id<MTLBuffer> bqa = (__bridge id<MTLBuffer>)q_a.buf;
    id<MTLBuffer> bab = (__bridge id<MTLBuffer>)a_best_out.buf;
    id<MTLBuffer> bas = a_second_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)a_second_out.buf
                            : dum;
    id<MTLBuffer> bd = (__bridge id<MTLBuffer>)dist_out.buf;
    id<MTLBuffer> br =
        ratio_out.buf != NULL ? (__bridge id<MTLBuffer>)ratio_out.buf : dum;
    id<MTLBuffer> bz =
        z_mat_out.buf != NULL ? (__bridge id<MTLBuffer>)z_mat_out.buf : dum;
    id<MTLBuffer> bc =
        cond_out.buf != NULL ? (__bridge id<MTLBuffer>)cond_out.buf : dum;
    id<MTLBuffer> bsum =
        summary.buf != NULL ? (__bridge id<MTLBuffer>)summary.buf : nil;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_stat(enc, c, st_b);
    uint32_t vtg = div_up(n_b, 256u);
    if (vtg > 256u) vtg = 256u;
    [enc setComputePipelineState:c->pso[K_LAM_VAL]];
    [enc setBuffer:baf offset:a_float.off atIndex:0];
    [enc setBuffer:bqa offset:q_a.off atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(vtg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[k_lam]];
    [enc setBuffer:baf offset:a_float.off atIndex:0];
    [enc setBuffer:bqa offset:q_a.off atIndex:1];
    [enc setBuffer:bab offset:a_best_out.off atIndex:2];
    [enc setBuffer:bas
            offset:a_second_out.buf != NULL ? a_second_out.off : 0u
           atIndex:3];
    [enc setBuffer:bd offset:dist_out.off atIndex:4];
    [enc setBuffer:br
            offset:ratio_out.buf != NULL ? ratio_out.off : 0u
           atIndex:5];
    [enc setBuffer:bz
            offset:z_mat_out.buf != NULL ? z_mat_out.off : 0u
           atIndex:6];
    [enc setBuffer:bc
            offset:cond_out.buf != NULL ? cond_out.off : 0u
           atIndex:7];
    [enc setBuffer:st_b offset:0u atIndex:8];
    [enc setBytes:&gp length:sizeof(gp) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(n_b, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    if (want_summary || bsum != nil) {
        enc_summary(enc, c, bd, dist_out.off, st_b, bsum, summary.off, dum, b0,
                    n_b, 5u);
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_gnss_lambda_f32_encode(
    bm_gpu_gnss *ctx, void *cb_ptr, bm_gnss_buf a_float, bm_gnss_buf q_a,
    bm_gnss_buf a_best_out, bm_gnss_buf a_second_out, bm_gnss_buf dist_out,
    bm_gnss_buf ratio_out, bm_gnss_buf z_mat_out, bm_gnss_buf cond_out,
    bm_gnss_buf summary, const bm_gnss_lambda_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnss_lambda_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
        st = lam_check_bufs(ctx, a_float, q_a, a_best_out, a_second_out,
                            dist_out, ratio_out, z_mat_out, cond_out, summary,
                            params);
        if (st != BM_OK) return st;
        BmGnssScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = lam_encode_range(ctx, cb, sc, a_float, q_a, a_best_out,
                              a_second_out, dist_out, ratio_out, z_mat_out,
                              cond_out, summary, params, 0u, params->batch,
                              summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_gnss_lambda_f32(
    bm_gpu_gnss *ctx, bm_gnss_buf a_float, bm_gnss_buf q_a,
    bm_gnss_buf a_best_out, bm_gnss_buf a_second_out, bm_gnss_buf dist_out,
    bm_gnss_buf ratio_out, bm_gnss_buf z_mat_out, bm_gnss_buf cond_out,
    const bm_gnss_lambda_params *params, bm_gnss_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnss_lambda_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const bm_gnss_buf all[8] = {a_float,   q_a,       a_best_out,
                                    a_second_out, dist_out, ratio_out,
                                    z_mat_out, cond_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 8u, &has_priv);
        if (st != BM_OK) return st;
        bm_gnss_buf no_sum = {NULL, 0u};
        st = lam_check_bufs(ctx, a_float, q_a, a_best_out, a_second_out,
                            dist_out, ratio_out, z_mat_out, cond_out, no_sum,
                            params);
        if (st != BM_OK) return st;

        bm_gnss_mode eff = ctx->mode;
        if (eff == BM_GNSS_AUTO) {
            eff = (has_priv || params->batch >= 256u) ? BM_GNSS_GPU
                                                      : BM_GNSS_CPU;
        }
        if (eff == BM_GNSS_CPU) {
            return bm_cpu_gnss_lambda_f32(
                (const float *)shared_ptr(a_float),
                (const float *)shared_ptr(q_a),
                (int32_t *)shared_ptr(a_best_out),
                (int32_t *)shared_ptr(a_second_out),
                (float *)shared_ptr(dist_out), (float *)shared_ptr(ratio_out),
                (int32_t *)shared_ptr(z_mat_out), (float *)shared_ptr(cond_out),
                params, info);
        }

        uint32_t g_n = params->batch;
        uint64_t key = 0ull;
        double init_f = (params->n_amb <= 16u) ? 0.80 : 0.45;
        int is_probe = 0, force_int = 0;
        if (eff == BM_GNSS_HETERO) {
            const bm_gnss_buf houts[6] = {a_best_out, a_second_out, dist_out,
                                          ratio_out,  z_mat_out,    cond_out};
            key = gn_shape_key(GNOP_LAM, params->batch, params->n_amb,
                               params->max_nodes, 0ull);
            if (!any_unaligned128_out(houts, 6u)) {
                uint64_t n = params->n_amb;
                uint64_t step = cacheline_step_u64(n * sizeof(int32_t));
                step = lcm_u64(step, cacheline_step_u64(2u * sizeof(float)));
                if (ratio_out.buf != NULL) {
                    step = lcm_u64(step, cacheline_step_u64(sizeof(float)));
                }
                if (z_mat_out.buf != NULL) {
                    step = lcm_u64(
                        step, cacheline_step_u64(n * n * sizeof(int32_t)));
                }
                double frac = hetero_choose_frac(ctx, GNOP_LAM, key, init_f,
                                                 &is_probe, &force_int);
                g_n = choose_aligned_split(params->batch, frac, step, force_int);
            }
        }

        uint64_t wall0 = bm_cpu_now_ns();
        double g_ns = 0.0, c_ns = 0.0, gpu_ts_ns = 0.0;
        bm_status gst = BM_OK, cst = BM_OK;
        GnStatHost gstat;
        memset(&gstat, 0, sizeof gstat);
        double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_nd = 0u;

        BmGnssScratch *sc = nil;
        id<MTLCommandBuffer> cb = nil;
        uint64_t g0 = 0ull;
        if (g_n > 0u) {
            sc = [ctx->pool borrowForDevice:ctx->dev];
            if (sc == nil) return BM_ERR_MEMORY;
            cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                [ctx->pool recycle:sc];
                return BM_ERR_METAL;
            }
            gst = lam_encode_range(ctx, cb, sc, a_float, q_a, a_best_out,
                                   a_second_out, dist_out, ratio_out, z_mat_out,
                                   cond_out, no_sum, params, 0u, g_n,
                                   info != NULL);
            if (gst != BM_OK) {
                [ctx->pool recycle:sc];
                return gst;
            }
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
            g0 = bm_cpu_now_ns();
            [cb commit];
        }
        if (g_n < params->batch) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_gnss_cpu_lambda_range(
                (const float *)shared_ptr(a_float),
                (const float *)shared_ptr(q_a),
                (int32_t *)shared_ptr(a_best_out),
                (int32_t *)shared_ptr(a_second_out),
                (float *)shared_ptr(dist_out), (float *)shared_ptr(ratio_out),
                (int32_t *)shared_ptr(z_mat_out), (float *)shared_ptr(cond_out),
                params, g_n, params->batch, &c_tot, &c_nd, &c_sc, &c_ss, &c_pk);
            c_ns = (double)(bm_cpu_now_ns() - c0);
        }
        int gpu_early = 0;
        if (g_n > 0u) {
            bm_status wst = wait_cb_sc(cb, sc, info != NULL || is_probe == 1,
                                       &gpu_ts_ns, &gpu_early);
            g_ns = (double)(bm_cpu_now_ns() - g0);
            memcpy(&gstat, sc->_sh[SH_STAT].contents, sizeof gstat);
            [ctx->pool recycle:sc];
            gst = wst != BM_OK ? wst : flags_to_status(gstat.status_flags);
        }
        bm_status final_st = merge_err(gst, cst);
        if (final_st != BM_OK) return final_st;

        if (eff == BM_GNSS_HETERO) {
            double wall_ns = (double)(bm_cpu_now_ns() - wall0);
            double g_eff = gpu_ts_ns > 0.0 ? (gpu_ts_ns + 40000.0) : g_ns;
            int g_shad = (gpu_ts_ns <= 0.0) && gpu_early;
            hetero_record(ctx, GNOP_LAM, key, g_n, params->batch - g_n, g_eff,
                          c_ns, wall_ns, init_f, g_shad);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_n;
            info->cpu_items = params->batch - g_n;
            info->iters_used = gstat.iters_max > c_nd ? gstat.iters_max : c_nd;
            info->total_value = (double)gstat.total + c_tot;
            double msc = 0.0, mss = 0.0;
            merge_ssq_host((double)gstat.ssq.sc, (double)gstat.ssq.ss, c_sc,
                           c_ss, &msc, &mss);
            info->output_rms =
                msc > 0.0 ? msc * sqrt(mss / (double)params->batch) : 0.0;
            info->output_peak =
                (double)gstat.peak > c_pk ? (double)gstat.peak : c_pk;
            info->gpu_ns = gpu_ts_ns;
        }
        return BM_OK;
    }
}

// ===========================================================================
// Pillar 6: Double-Difference RTK Baseline & RAIM Encode & Sync
// ===========================================================================

static bm_status rtk_check_bufs(
    bm_gpu_gnss *ctx, bm_gnss_buf los_ecef, bm_gnss_buf dd_code,
    bm_gnss_buf dd_phase, bm_gnss_buf sat_var, bm_gnss_buf base_ecef,
    bm_gnss_buf a_fixed_in, bm_gnss_buf b_float_out, bm_gnss_buf b_fixed_out,
    bm_gnss_buf a_float_out, bm_gnss_buf a_fixed_out, bm_gnss_buf q_a_out,
    bm_gnss_buf raim_out, bm_gnss_buf fault_idx_out, bm_gnss_buf w_test_out,
    bm_gnss_buf summary, const bm_gnss_rtk_params *params)
{
    id<MTLDevice> dev = ctx->dev;
    const size_t B = params->batch, S = params->n_sat, m = S - 1u,
                 E = params->n_epochs;
    const size_t los_ep =
        (params->flags & BM_GNSS_RTK_FLAG_STATIC_LOS) ? 1u : E;
    const size_t los_bytes = B * los_ep * S * 3u * sizeof(float);
    const size_t dd_bytes = B * E * m * sizeof(float);
    const size_t sv_bytes = B * S * sizeof(float);
    const size_t b3_bytes = B * 3u * sizeof(float);
    const size_t am_bytes = B * m * sizeof(float);
    const size_t ai_bytes = B * m * sizeof(int32_t);
    const size_t qa_bytes = B * m * m * sizeof(float);
    const size_t rm_bytes = B * 4u * sizeof(float);
    const size_t fi_bytes = B * sizeof(uint32_t);

    id<MTLBuffer> blos = (__bridge id<MTLBuffer>)los_ecef.buf;
    id<MTLBuffer> bcp = (__bridge id<MTLBuffer>)dd_code.buf;
    id<MTLBuffer> bcph = (__bridge id<MTLBuffer>)dd_phase.buf;
    id<MTLBuffer> bsv = (__bridge id<MTLBuffer>)sat_var.buf;
    id<MTLBuffer> bbe = (__bridge id<MTLBuffer>)base_ecef.buf;
    id<MTLBuffer> bafi = (__bridge id<MTLBuffer>)a_fixed_in.buf;
    id<MTLBuffer> bbf = (__bridge id<MTLBuffer>)b_float_out.buf;
    id<MTLBuffer> bbx = (__bridge id<MTLBuffer>)b_fixed_out.buf;
    id<MTLBuffer> baf = (__bridge id<MTLBuffer>)a_float_out.buf;
    id<MTLBuffer> bafo = (__bridge id<MTLBuffer>)a_fixed_out.buf;
    id<MTLBuffer> bqa = (__bridge id<MTLBuffer>)q_a_out.buf;
    id<MTLBuffer> brm = (__bridge id<MTLBuffer>)raim_out.buf;
    id<MTLBuffer> bfi = (__bridge id<MTLBuffer>)fault_idx_out.buf;
    id<MTLBuffer> bwt = (__bridge id<MTLBuffer>)w_test_out.buf;
    id<MTLBuffer> bsum = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, blos, los_ecef.off, los_bytes) ||
        !check_range(dev, bcp, dd_code.off, dd_bytes) ||
        !check_range(dev, bcph, dd_phase.off, dd_bytes) ||
        !check_range(dev, bbf, b_float_out.off, b3_bytes) ||
        !check_range(dev, bbx, b_fixed_out.off, b3_bytes) ||
        !check_range(dev, brm, raim_out.off, rm_bytes)) {
        return BM_ERR_ARG;
    }
    if (bsv != nil && !check_range(dev, bsv, sat_var.off, sv_bytes)) {
        return BM_ERR_ARG;
    }
    if (bbe != nil && !check_range(dev, bbe, base_ecef.off, b3_bytes)) {
        return BM_ERR_ARG;
    }
    if (bafi != nil && !check_range(dev, bafi, a_fixed_in.off, ai_bytes)) {
        return BM_ERR_ARG;
    }
    if (baf != nil && !check_range(dev, baf, a_float_out.off, am_bytes)) {
        return BM_ERR_ARG;
    }
    if (bafo != nil && !check_range(dev, bafo, a_fixed_out.off, ai_bytes)) {
        return BM_ERR_ARG;
    }
    if (bqa != nil && !check_range(dev, bqa, q_a_out.off, qa_bytes)) {
        return BM_ERR_ARG;
    }
    if (bfi != nil && !check_range(dev, bfi, fault_idx_out.off, fi_bytes)) {
        return BM_ERR_ARG;
    }
    if (bwt != nil && !check_range(dev, bwt, w_test_out.off, am_bytes)) {
        return BM_ERR_ARG;
    }
    if (bsum != nil && !check_range(dev, bsum, summary.off, GN_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    gn_mtl_range outs[9] = {
        {bbf, b_float_out.off, b3_bytes},
        {bbx, b_fixed_out.off, b3_bytes},
        {baf, a_float_out.off, baf != nil ? am_bytes : 0u},
        {bafo, a_fixed_out.off, bafo != nil ? ai_bytes : 0u},
        {bqa, q_a_out.off, bqa != nil ? qa_bytes : 0u},
        {brm, raim_out.off, rm_bytes},
        {bfi, fault_idx_out.off, bfi != nil ? fi_bytes : 0u},
        {bwt, w_test_out.off, bwt != nil ? am_bytes : 0u},
        {bsum, summary.off, bsum != nil ? GN_SUM_BYTES : 0u},
    };
    gn_mtl_range ins[6] = {
        {blos, los_ecef.off, los_bytes},
        {bcp, dd_code.off, dd_bytes},
        {bcph, dd_phase.off, dd_bytes},
        {bsv, sat_var.off, bsv != nil ? sv_bytes : 0u},
        {bbe, base_ecef.off, bbe != nil ? b3_bytes : 0u},
        {bafi, a_fixed_in.off, bafi != nil ? ai_bytes : 0u},
    };
    if (check_mtl_overlaps(outs, 9u, ins, 6u)) return BM_ERR_ARG;
    return BM_OK;
}

static bm_status rtk_encode_range(
    bm_gpu_gnss *ctx, id<MTLCommandBuffer> cb, BmGnssScratch *sc,
    bm_gnss_buf los_ecef, bm_gnss_buf dd_code, bm_gnss_buf dd_phase,
    bm_gnss_buf sat_var, bm_gnss_buf base_ecef, bm_gnss_buf a_fixed_in,
    bm_gnss_buf b_float_out, bm_gnss_buf b_fixed_out, bm_gnss_buf a_float_out,
    bm_gnss_buf a_fixed_out, bm_gnss_buf q_a_out, bm_gnss_buf raim_out,
    bm_gnss_buf fault_idx_out, bm_gnss_buf w_test_out, bm_gnss_buf summary,
    const bm_gnss_rtk_params *params, uint32_t b0, uint32_t b1,
    int want_summary)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const gn_gpu_cache *c = lazy_cache_get(ctx);
    const uint32_t S = params->n_sat, m = S - 1u, n_b = b1 - b0;
    const int k_rtk = (m <= 12u) ? K_RTK_SG12
                    : ((m <= 16u) ? K_RTK_SG16 : K_RTK_SG32);
    const int k_lam = (m <= 12u) ? K_LAM_SG12
                    : ((m <= 16u) ? K_LAM_SG16
                                  : ((m <= 24u) ? K_LAM_SG24 : K_LAM_SG32));
    const int need_lam = (a_fixed_in.buf == NULL);

    if (!pso_fits(c, K_RTK_VAL, 256u) || !pso_fits_sg32(c, k_rtk, 32u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (need_lam && (!pso_fits_sg32(c, k_lam, 32u) ||
                     !pso_fits(c, K_RTK_FIX_UPD, 128u))) {
        return BM_ERR_UNSUPPORTED;
    }

    gn_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(GnStatHost);
    need.priv[SC_DUMMY] = 64u;
    if (need_lam) {
        need.priv[SC_0] = (size_t)n_b * m * sizeof(float);       // tmp_af
        need.priv[SC_1] = (size_t)n_b * m * m * sizeof(float);   // tmp_qa
        need.priv[SC_2] = (size_t)n_b * 3u * m * sizeof(float);  // tmp_mba
        need.priv[SC_3] = (size_t)n_b * m * sizeof(int32_t);     // tmp_afix
        need.priv[SC_5] = (size_t)n_b * 2u * sizeof(float);      // tmp_dist
    }
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    const double lam = (params->wavelength_m == 0.0f)
                           ? (299792458.0 / 1575.42e6)
                           : (double)params->wavelength_m;
    const double sp =
        params->sigma_code == 0.0f ? 0.30 : (double)params->sigma_code;
    const double sph =
        params->sigma_phase == 0.0f ? 0.003 : (double)params->sigma_phase;
    const double c2th = params->chi2_thresh == 0.0f
                            ? raim_default_chi2_thresh(m - 3u)
                            : (double)params->chi2_thresh;
    const double pb = params->pbias == 0.0f ? 5.33 : (double)params->pbias;

    GnRtkP gp;
    memset(&gp, 0, sizeof gp);
    gp.b_start = b0;
    gp.b_end = b1;
    gp.S = S;
    gp.E = params->n_epochs;
    gp.static_los = (params->flags & BM_GNSS_RTK_FLAG_STATIC_LOS) ? 1u : 0u;
    gp.has_svar = sat_var.buf != NULL ? 1u : 0u;
    gp.has_base = base_ecef.buf != NULL ? 1u : 0u;
    gp.has_afix_in = a_fixed_in.buf != NULL ? 1u : 0u;
    gp.has_aflt_out = a_float_out.buf != NULL ? 1u : 0u;
    gp.has_afix_out = a_fixed_out.buf != NULL ? 1u : 0u;
    gp.has_qa_out = q_a_out.buf != NULL ? 1u : 0u;
    gp.has_fidx = fault_idx_out.buf != NULL ? 1u : 0u;
    gp.has_wtest = w_test_out.buf != NULL ? 1u : 0u;
    gp.lam = (float)lam;
    gp.inv_var_p = (float)(1.0 / (sp * sp));
    gp.inv_var_phi = (float)(1.0 / (sph * sph));
    if (!isfinite(gp.inv_var_p) || !isfinite(gp.inv_var_phi) ||
        gp.inv_var_p <= 0.0f || gp.inv_var_phi <= 0.0f) {
        return BM_ERR_RANGE;
    }
    gp.chi2_th = (float)c2th;
    gp.pbias = (float)pb;

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    id<MTLBuffer> st_b = sc->_sh[SH_STAT];
    id<MTLBuffer> blos = (__bridge id<MTLBuffer>)los_ecef.buf;
    id<MTLBuffer> bcp = (__bridge id<MTLBuffer>)dd_code.buf;
    id<MTLBuffer> bcph = (__bridge id<MTLBuffer>)dd_phase.buf;
    id<MTLBuffer> bsv =
        sat_var.buf != NULL ? (__bridge id<MTLBuffer>)sat_var.buf : dum;
    id<MTLBuffer> bbe =
        base_ecef.buf != NULL ? (__bridge id<MTLBuffer>)base_ecef.buf : dum;
    id<MTLBuffer> bafi =
        a_fixed_in.buf != NULL ? (__bridge id<MTLBuffer>)a_fixed_in.buf : dum;
    id<MTLBuffer> bbf = (__bridge id<MTLBuffer>)b_float_out.buf;
    id<MTLBuffer> bbx = (__bridge id<MTLBuffer>)b_fixed_out.buf;
    id<MTLBuffer> baf =
        a_float_out.buf != NULL ? (__bridge id<MTLBuffer>)a_float_out.buf : dum;
    id<MTLBuffer> bafo =
        a_fixed_out.buf != NULL ? (__bridge id<MTLBuffer>)a_fixed_out.buf : dum;
    id<MTLBuffer> bqa =
        q_a_out.buf != NULL ? (__bridge id<MTLBuffer>)q_a_out.buf : dum;
    id<MTLBuffer> brm = (__bridge id<MTLBuffer>)raim_out.buf;
    id<MTLBuffer> bfi = fault_idx_out.buf != NULL
                            ? (__bridge id<MTLBuffer>)fault_idx_out.buf
                            : dum;
    id<MTLBuffer> bwt =
        w_test_out.buf != NULL ? (__bridge id<MTLBuffer>)w_test_out.buf : dum;
    id<MTLBuffer> bsum =
        summary.buf != NULL ? (__bridge id<MTLBuffer>)summary.buf : nil;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_stat(enc, c, st_b);
    uint32_t vtg = div_up(n_b, 256u);
    if (vtg > 256u) vtg = 256u;
    [enc setComputePipelineState:c->pso[K_RTK_VAL]];
    [enc setBuffer:blos offset:los_ecef.off atIndex:0];
    [enc setBuffer:bcp offset:dd_code.off atIndex:1];
    [enc setBuffer:bcph offset:dd_phase.off atIndex:2];
    [enc setBuffer:bsv offset:sat_var.buf != NULL ? sat_var.off : 0u atIndex:3];
    [enc setBuffer:bbe
            offset:base_ecef.buf != NULL ? base_ecef.off : 0u
           atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc setBytes:&gp length:sizeof(gp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(vtg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[k_rtk]];
    [enc setBuffer:blos offset:los_ecef.off atIndex:0];
    [enc setBuffer:bcp offset:dd_code.off atIndex:1];
    [enc setBuffer:bcph offset:dd_phase.off atIndex:2];
    [enc setBuffer:bsv offset:sat_var.buf != NULL ? sat_var.off : 0u atIndex:3];
    [enc setBuffer:bbe
            offset:base_ecef.buf != NULL ? base_ecef.off : 0u
           atIndex:4];
    [enc setBuffer:bafi
            offset:a_fixed_in.buf != NULL ? a_fixed_in.off : 0u
           atIndex:5];
    [enc setBuffer:bbf offset:b_float_out.off atIndex:6];
    [enc setBuffer:bbx offset:b_fixed_out.off atIndex:7];
    [enc setBuffer:baf
            offset:a_float_out.buf != NULL ? a_float_out.off : 0u
           atIndex:8];
    [enc setBuffer:bafo
            offset:a_fixed_out.buf != NULL ? a_fixed_out.off : 0u
           atIndex:9];
    [enc setBuffer:bqa offset:q_a_out.buf != NULL ? q_a_out.off : 0u atIndex:10];
    [enc setBuffer:brm offset:raim_out.off atIndex:11];
    [enc setBuffer:bfi
            offset:fault_idx_out.buf != NULL ? fault_idx_out.off : 0u
           atIndex:12];
    [enc setBuffer:bwt
            offset:w_test_out.buf != NULL ? w_test_out.off : 0u
           atIndex:13];
    [enc setBuffer:need_lam ? sc->_priv[SC_0] : dum offset:0u atIndex:14];
    [enc setBuffer:need_lam ? sc->_priv[SC_1] : dum offset:0u atIndex:15];
    [enc setBuffer:need_lam ? sc->_priv[SC_2] : dum offset:0u atIndex:16];
    [enc setBuffer:st_b offset:0u atIndex:17];
    [enc setBytes:&gp length:sizeof(gp) atIndex:18];
    [enc dispatchThreadgroups:MTLSizeMake(n_b, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    if (need_lam) {
        GnLamP lp;
        memset(&lp, 0, sizeof lp);
        lp.b_start = 0u;
        lp.b_end = n_b;
        lp.n = m;
        lp.max_nodes = 200000u;
        lp.skip_val = 1u;

        [enc setComputePipelineState:c->pso[k_lam]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:2];
        [enc setBuffer:dum offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:4];
        [enc setBuffer:dum offset:0u atIndex:5];
        [enc setBuffer:dum offset:0u atIndex:6];
        [enc setBuffer:dum offset:0u atIndex:7];
        [enc setBuffer:st_b offset:0u atIndex:8];
        [enc setBytes:&lp length:sizeof(lp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(n_b, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_RTK_FIX_UPD]];
        [enc setBuffer:bbf offset:b_float_out.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:3];
        [enc setBuffer:bbx offset:b_fixed_out.off atIndex:4];
        [enc setBuffer:bafo
                offset:a_fixed_out.buf != NULL ? a_fixed_out.off : 0u
               atIndex:5];
        [enc setBuffer:st_b offset:0u atIndex:6];
        [enc setBytes:&gp length:sizeof(gp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n_b, 128u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    if (want_summary || bsum != nil) {
        enc_summary(enc, c, bbx, b_fixed_out.off, st_b, bsum, summary.off, dum,
                    b0, n_b, 3u);
    }
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_gnss_rtk_raim_f32_encode(
    bm_gpu_gnss *ctx, void *cb_ptr, bm_gnss_buf los_ecef, bm_gnss_buf dd_code,
    bm_gnss_buf dd_phase, bm_gnss_buf sat_var, bm_gnss_buf base_ecef,
    bm_gnss_buf a_fixed_in, bm_gnss_buf b_float_out, bm_gnss_buf b_fixed_out,
    bm_gnss_buf a_float_out, bm_gnss_buf a_fixed_out, bm_gnss_buf q_a_out,
    bm_gnss_buf raim_out, bm_gnss_buf fault_idx_out, bm_gnss_buf w_test_out,
    bm_gnss_buf summary, const bm_gnss_rtk_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnss_rtk_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
        st = rtk_check_bufs(ctx, los_ecef, dd_code, dd_phase, sat_var,
                            base_ecef, a_fixed_in, b_float_out, b_fixed_out,
                            a_float_out, a_fixed_out, q_a_out, raim_out,
                            fault_idx_out, w_test_out, summary, params);
        if (st != BM_OK) return st;
        BmGnssScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = rtk_encode_range(ctx, cb, sc, los_ecef, dd_code, dd_phase, sat_var,
                              base_ecef, a_fixed_in, b_float_out, b_fixed_out,
                              a_float_out, a_fixed_out, q_a_out, raim_out,
                              fault_idx_out, w_test_out, summary, params, 0u,
                              params->batch, summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_gnss_rtk_raim_f32(
    bm_gpu_gnss *ctx, bm_gnss_buf los_ecef, bm_gnss_buf dd_code,
    bm_gnss_buf dd_phase, bm_gnss_buf sat_var, bm_gnss_buf base_ecef,
    bm_gnss_buf a_fixed_in, bm_gnss_buf b_float_out, bm_gnss_buf b_fixed_out,
    bm_gnss_buf a_float_out, bm_gnss_buf a_fixed_out, bm_gnss_buf q_a_out,
    bm_gnss_buf raim_out, bm_gnss_buf fault_idx_out, bm_gnss_buf w_test_out,
    const bm_gnss_rtk_params *params, bm_gnss_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_gnss_rtk_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const bm_gnss_buf all[14] = {
            los_ecef,      dd_code,     dd_phase,    sat_var,     base_ecef,
            a_fixed_in,    b_float_out, b_fixed_out, a_float_out, a_fixed_out,
            q_a_out,       raim_out,    fault_idx_out, w_test_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 14u, &has_priv);
        if (st != BM_OK) return st;
        bm_gnss_buf no_sum = {NULL, 0u};
        st = rtk_check_bufs(ctx, los_ecef, dd_code, dd_phase, sat_var,
                            base_ecef, a_fixed_in, b_float_out, b_fixed_out,
                            a_float_out, a_fixed_out, q_a_out, raim_out,
                            fault_idx_out, w_test_out, no_sum, params);
        if (st != BM_OK) return st;

        bm_gnss_mode eff = ctx->mode;
        if (eff == BM_GNSS_AUTO) {
            eff = (has_priv || params->batch >= 256u) ? BM_GNSS_GPU
                                                      : BM_GNSS_CPU;
        }
        if (eff == BM_GNSS_CPU) {
            return bm_cpu_gnss_rtk_raim_f32(
                (const float *)shared_ptr(los_ecef),
                (const float *)shared_ptr(dd_code),
                (const float *)shared_ptr(dd_phase),
                (const float *)shared_ptr(sat_var),
                (const float *)shared_ptr(base_ecef),
                (const int32_t *)shared_ptr(a_fixed_in),
                (float *)shared_ptr(b_float_out),
                (float *)shared_ptr(b_fixed_out),
                (float *)shared_ptr(a_float_out),
                (int32_t *)shared_ptr(a_fixed_out),
                (float *)shared_ptr(q_a_out), (float *)shared_ptr(raim_out),
                (uint32_t *)shared_ptr(fault_idx_out),
                (float *)shared_ptr(w_test_out), params, info);
        }

        uint32_t g_n = params->batch;
        uint64_t key = 0ull;
        double init_f = (params->n_sat <= 17u) ? 0.80 : 0.45;
        int is_probe = 0, force_int = 0;
        if (eff == BM_GNSS_HETERO) {
            const bm_gnss_buf houts[8] = {
                b_float_out, b_fixed_out, a_float_out,   a_fixed_out,
                q_a_out,     raim_out,    fault_idx_out, w_test_out};
            key = gn_shape_key(GNOP_RTK, params->batch, params->n_sat,
                               params->n_epochs,
                               a_fixed_in.buf != NULL ? 1ull : 0ull);
            if (!any_unaligned128_out(houts, 8u)) {
                uint64_t m = params->n_sat - 1u;
                uint64_t step = cacheline_step_u64(3u * sizeof(float));
                step = lcm_u64(step, cacheline_step_u64(4u * sizeof(float)));
                if (a_float_out.buf != NULL || a_fixed_out.buf != NULL ||
                    w_test_out.buf != NULL) {
                    step = lcm_u64(step, cacheline_step_u64(m * sizeof(float)));
                }
                if (q_a_out.buf != NULL) {
                    step =
                        lcm_u64(step, cacheline_step_u64(m * m * sizeof(float)));
                }
                if (fault_idx_out.buf != NULL) {
                    step = lcm_u64(step, cacheline_step_u64(sizeof(uint32_t)));
                }
                double frac = hetero_choose_frac(ctx, GNOP_RTK, key, init_f,
                                                 &is_probe, &force_int);
                g_n = choose_aligned_split(params->batch, frac, step, force_int);
            }
        }

        uint64_t wall0 = bm_cpu_now_ns();
        double g_ns = 0.0, c_ns = 0.0, gpu_ts_ns = 0.0;
        bm_status gst = BM_OK, cst = BM_OK;
        GnStatHost gstat;
        memset(&gstat, 0, sizeof gstat);
        double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_faults = 0u;

        BmGnssScratch *sc = nil;
        id<MTLCommandBuffer> cb = nil;
        uint64_t g0 = 0ull;
        if (g_n > 0u) {
            sc = [ctx->pool borrowForDevice:ctx->dev];
            if (sc == nil) return BM_ERR_MEMORY;
            cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                [ctx->pool recycle:sc];
                return BM_ERR_METAL;
            }
            gst = rtk_encode_range(ctx, cb, sc, los_ecef, dd_code, dd_phase,
                                   sat_var, base_ecef, a_fixed_in, b_float_out,
                                   b_fixed_out, a_float_out, a_fixed_out,
                                   q_a_out, raim_out, fault_idx_out, w_test_out,
                                   no_sum, params, 0u, g_n, info != NULL);
            if (gst != BM_OK) {
                [ctx->pool recycle:sc];
                return gst;
            }
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
            g0 = bm_cpu_now_ns();
            [cb commit];
        }
        if (g_n < params->batch) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_gnss_cpu_rtk_range(
                (const float *)shared_ptr(los_ecef),
                (const float *)shared_ptr(dd_code),
                (const float *)shared_ptr(dd_phase),
                (const float *)shared_ptr(sat_var),
                (const float *)shared_ptr(base_ecef),
                (const int32_t *)shared_ptr(a_fixed_in),
                (float *)shared_ptr(b_float_out),
                (float *)shared_ptr(b_fixed_out),
                (float *)shared_ptr(a_float_out),
                (int32_t *)shared_ptr(a_fixed_out),
                (float *)shared_ptr(q_a_out), (float *)shared_ptr(raim_out),
                (uint32_t *)shared_ptr(fault_idx_out),
                (float *)shared_ptr(w_test_out), params, g_n, params->batch,
                &c_tot, &c_faults, &c_sc, &c_ss, &c_pk);
            c_ns = (double)(bm_cpu_now_ns() - c0);
        }
        int gpu_early = 0;
        if (g_n > 0u) {
            bm_status wst = wait_cb_sc(cb, sc, info != NULL || is_probe == 1,
                                       &gpu_ts_ns, &gpu_early);
            g_ns = (double)(bm_cpu_now_ns() - g0);
            memcpy(&gstat, sc->_sh[SH_STAT].contents, sizeof gstat);
            [ctx->pool recycle:sc];
            gst = wst != BM_OK ? wst : flags_to_status(gstat.status_flags);
        }
        bm_status final_st = merge_err(gst, cst);
        if (final_st != BM_OK) return final_st;

        if (eff == BM_GNSS_HETERO) {
            double wall_ns = (double)(bm_cpu_now_ns() - wall0);
            double g_eff = gpu_ts_ns > 0.0 ? (gpu_ts_ns + 40000.0) : g_ns;
            int g_shad = (gpu_ts_ns <= 0.0) && gpu_early;
            hetero_record(ctx, GNOP_RTK, key, g_n, params->batch - g_n, g_eff,
                          c_ns, wall_ns, init_f, g_shad);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_n;
            info->cpu_items = params->batch - g_n;
            info->aux_count = gstat.aux_count + c_faults;
            info->total_value = (double)gstat.total + c_tot;
            double msc = 0.0, mss = 0.0;
            merge_ssq_host((double)gstat.ssq.sc, (double)gstat.ssq.ss, c_sc,
                           c_ss, &msc, &mss);
            info->output_rms =
                msc > 0.0 ? msc * sqrt(mss / (double)params->batch) : 0.0;
            info->output_peak =
                (double)gstat.peak > c_pk ? (double)gstat.peak : c_pk;
            info->gpu_ns = gpu_ts_ns;
        }
        return BM_OK;
    }
}
