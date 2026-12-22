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
        "    float th = atan2(WGS84_A_F * z.hi, WGS84_B_HI * p.hi);\n"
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
        "// In-SRAM power-of-2 complex FFT helper (N <= MAX_N).\n"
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
        "            float wi = sin(ang), wr = cos(ang);\n"
        "            float2 a = sm[i0];\n"
        "            float2 b = sm[i1];\n"
        "            float2 t = float2(b.x * wr - b.y * wi, b.x * wi + b.y * wr);\n"
        "            sm[i0] = a + t;\n"
        "            sm[i1] = a - t;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline uint bitrev_u32(uint x, uint bits) {\n"
        "    return reverse_bits(x) >> (32u - bits);\n"
        "}\n"
        "\n"
        "// N <= 2048 (16 KiB SRAM, 2 TGs/core): PRN FFT, IQ FFT, and Corr IFFT.\n"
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
        "    for (uint n = tid; n < p.N; n += tg_sz) {\n"
        "        df2 ph = df_mul_f(cstep, float(n));\n"
        "        uint cidx = uint(floor(ph.hi + ph.lo)) % CA_LEN;\n"
        "        uint br = bitrev_u32(n, p.log2_n);\n"
        "        sm[br] = float2(gn_ca_bpsk(ca_bits, cidx), 0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    sram_fft_c32(sm, p.N, p.log2_n, -1.0f, tid, tg_sz);\n"
        "    device float2 *dst = r_conj + ulong(tgid) * p.N;\n"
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
        "    for (uint n = tid; n < p.N; n += tg_sz) {\n"
        "        float ir = src[2u * n], ii = src[2u * n + 1u];\n"
        "        float si, co;\n"
        "        df_sincos(df_mul_f(wstep, float(n)), si, co);\n"
        "        uint br = bitrev_u32(n, p.log2_n);\n"
        "        sm[br] = float2(ir * co - ii * si, ir * si + ii * co);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    sram_fft_c32(sm, p.N, p.log2_n, -1.0f, tid, tg_sz);\n"
        "    device float2 *dst = x_fft + ulong(tgid) * p.N;\n"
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
        "    uint s_loc = tgid / p.D, d = tgid % p.D;\n"
        "    uint s = p.s_start + s_loc;\n"
        "    if (s >= p.s_end) return;\n"
        "    threadgroup float2 sm[2048];\n"
        "    device const float2 *rc = r_conj + ulong(s_loc) * p.N;\n"
        "    device float *row = grid + (ulong(p.has_grid != 0u ? s : s_loc) * p.D + d) * p.N;\n"
        "    float inv_n2 = (1.0f / float(p.N)) / float(p.N), inv_k = 1.0f / float(p.K);\n"
        "    uint bad = 0u;\n"
        "    for (uint ep = 0u; ep < p.K; ep++) {\n"
        "        device const float2 *xf = x_fft + (ulong(d) * p.K + ep) * p.N;\n"
        "        for (uint k = tid; k < p.N; k += tg_sz) {\n"
        "            float2 xv = xf[k], rv = rc[k];\n"
        "            uint br = bitrev_u32(k, p.log2_n);\n"
        "            sm[br] = float2(xv.x * rv.x - xv.y * rv.y,\n"
        "                            xv.x * rv.y + xv.y * rv.x);\n"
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
        "    // Reuse sm for peak & second-peak reduction (row fits in sm[0..N-1].x)\n"
        "    float mp = -1.0f; uint mt = 0u;\n"
        "    for (uint tau = tid; tau < p.N; tau += tg_sz) {\n"
        "        float v = row[tau];\n"
        "        sm[tau].x = v;\n"
        "        if (isfinite(v) && (v > mp || (v == mp && tau < mt))) { mp = v; mt = tau; }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    threadgroup float r_val[256];\n"
        "    threadgroup uint r_idx[256];\n"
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
        "        device float *bp = bin_peaks + ulong(tgid) * 5u;\n"
        "        bp[0] = r_val[0];\n"
        "        bp[1] = sm[best_t].x;\n"
        "        bp[2] = as_type<float>(best_t);\n"
        "        bp[3] = sm[tm].x;\n"
        "        bp[4] = sm[tp].x;\n"
        "    }\n"
        "}\n"
        "\n"
        "// N == 4096 (32 KiB float2 SRAM, TG = 512).\n"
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
        "    // Generate Gold code bits directly into sm[0..15] first, then overwrite.\n"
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
        "    float vals[8];\n"
        "    for (uint q = 0u; q < 8u; q++) {\n"
        "        uint n = tid + q * 512u;\n"
        "        df2 ph = df_mul_f(cstep, float(n));\n"
        "        uint cidx = uint(floor(ph.hi + ph.lo)) % CA_LEN;\n"
        "        vals[q] = sm[cidx].x;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint q = 0u; q < 8u; q++) {\n"
        "        uint n = tid + q * 512u;\n"
        "        sm[bitrev_u32(n, 12u)] = float2(vals[q], 0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    sram_fft_c32(sm, 4096u, 12u, -1.0f, tid, 512u);\n"
        "    device float2 *dst = r_conj + ulong(tgid) * 4096u;\n"
        "    for (uint q = 0u; q < 8u; q++) {\n"
        "        uint k = tid + q * 512u;\n"
        "        float2 v = sm[k];\n"
        "        dst[k] = float2(v.x, -v.y);\n"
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
        "    for (uint q = 0u; q < 8u; q++) {\n"
        "        uint n = tid + q * 512u;\n"
        "        float ir = src[2u * n], ii = src[2u * n + 1u];\n"
        "        float si, co;\n"
        "        df_sincos(df_mul_f(wstep, float(n)), si, co);\n"
        "        sm[bitrev_u32(n, 12u)] = float2(ir * co - ii * si, ir * si + ii * co);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    sram_fft_c32(sm, 4096u, 12u, -1.0f, tid, 512u);\n"
        "    device float2 *dst = x_fft + ulong(tgid) * 4096u;\n"
        "    for (uint q = 0u; q < 8u; q++) {\n"
        "        uint k = tid + q * 512u;\n"
        "        dst[k] = sm[k];\n"
        "    }\n"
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
        "    uint s_loc = tgid / p.D, d = tgid % p.D;\n"
        "    uint s = p.s_start + s_loc;\n"
        "    if (s >= p.s_end) return;\n"
        "    threadgroup float2 sm[4096];\n"
        "    device const float2 *rc = r_conj + ulong(s_loc) * 4096u;\n"
        "    device float *row = grid + (ulong(p.has_grid != 0u ? s : s_loc) * p.D + d) * 4096u;\n"
        "    float inv_n2 = (1.0f / 4096.0f) / 4096.0f, inv_k = 1.0f / float(p.K);\n"
        "    float p_acc[8];\n"
        "    for (uint q = 0u; q < 8u; q++) p_acc[q] = 0.0f;\n"
        "    uint bad = 0u;\n"
        "    for (uint ep = 0u; ep < p.K; ep++) {\n"
        "        device const float2 *xf = x_fft + (ulong(d) * p.K + ep) * 4096u;\n"
        "        for (uint q = 0u; q < 8u; q++) {\n"
        "            uint k = tid + q * 512u;\n"
        "            float2 xv = xf[k], rv = rc[k];\n"
        "            sm[bitrev_u32(k, 12u)] = float2(xv.x * rv.x - xv.y * rv.y,\n"
        "                                            xv.x * rv.y + xv.y * rv.x);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sram_fft_c32(sm, 4096u, 12u, 1.0f, tid, 512u);\n"
        "        for (uint q = 0u; q < 8u; q++) {\n"
        "            uint tau = tid + q * 512u;\n"
        "            float2 y = sm[tau] * inv_n2;\n"
        "            p_acc[q] += (y.x * y.x + y.y * y.y) * inv_k;\n"
        "            if (!isfinite(p_acc[q])) bad |= ST_RANGE;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (bad != 0u) set_st(st, bad);\n"
        "    float mp = -1.0f; uint mt = 0u;\n"
        "    for (uint q = 0u; q < 8u; q++) {\n"
        "        uint tau = tid + q * 512u;\n"
        "        float v = p_acc[q];\n"
        "        row[tau] = v;\n"
        "        sm[tau].x = v;\n"
        "        if (isfinite(v) && (v > mp || (v == mp && tau < mt))) { mp = v; mt = tau; }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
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
        "    for (uint q = 0u; q < 8u; q++) {\n"
        "        uint tau = tid + q * 512u;\n"
        "        uint diff = tau >= best_t ? (tau - best_t) : (best_t - tau);\n"
        "        uint cd = (4096u - diff < diff) ? (4096u - diff) : diff;\n"
        "        if (cd > p.excl && isfinite(p_acc[q]) && p_acc[q] > sp) sp = p_acc[q];\n"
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
        "        device float *bp = bin_peaks + ulong(tgid) * 5u;\n"
        "        bp[0] = sm[1024u].y;\n"
        "        bp[1] = sm[best_t].x;\n"
        "        bp[2] = as_type<float>(best_t);\n"
        "        bp[3] = sm[tm].x;\n"
        "        bp[4] = sm[tp].x;\n"
        "    }\n"
        "}\n"
        "\n"
        "// N == 8192 in-SRAM split-component FFT helper (32 KiB float sm[8192], TG=512).\n"
        "// Entry: v[0..15] holds bit-reversed elements at tid*16 + 0..15.\n"
        "// Exit:  v[2*q] is output[tid*8 + q], v[2*q+1] is output[tid*8 + q + 4096].\n"
        "static inline void sram_fft_8k(thread float2 v[16],\n"
        "                               threadgroup float *sm,\n"
        "                               float dir_sgn, uint tid) {\n"
        "    // Stages 0..3 (spans 1,2,4,8) purely in registers, zero barriers!\n"
        "    for (uint s = 0u; s < 4u; s++) {\n"
        "        uint h = 1u << s, step = h << 1u;\n"
        "        float inv_step = 1.0f / float(step);\n"
        "        for (uint q = 0u; q < 8u; q++) {\n"
        "            uint grp = q >> s, k = q & (h - 1u);\n"
        "            uint i0 = grp * step + k, i1 = i0 + h;\n"
        "            float ang = dir_sgn * TWO_PI_F * float(k) * inv_step;\n"
        "            float wi = sin(ang), wr = cos(ang);\n"
        "            float2 a = v[i0], b = v[i1];\n"
        "            float2 t = float2(b.x * wr - b.y * wi, b.x * wi + b.y * wr);\n"
        "            v[i0] = a + t; v[i1] = a - t;\n"
        "        }\n"
        "    }\n"
        "    // Stages 4..12 via 32 KiB split real/imag exchange through sm[8192].\n"
        "    for (uint s = 4u; s < 13u; s++) {\n"
        "        uint h = 1u << s, step = h << 1u;\n"
        "        float inv_step = 1.0f / float(step);\n"
        "        if (s == 4u) {\n"
        "            uint base = tid * 16u;\n"
        "            for (uint r = 0u; r < 16u; r++) sm[base + r] = v[r].x;\n"
        "        } else {\n"
        "            uint ph = 1u << (s - 1u), pstep = ph << 1u;\n"
        "            for (uint q = 0u; q < 8u; q++) {\n"
        "                uint pbf = tid * 8u + q;\n"
        "                uint pi0 = (pbf >> (s - 1u)) * pstep + (pbf & (ph - 1u));\n"
        "                sm[pi0] = v[2u * q].x;\n"
        "                sm[pi0 + ph] = v[2u * q + 1u].x;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float ax[8], bx[8];\n"
        "        for (uint q = 0u; q < 8u; q++) {\n"
        "            uint bf = tid * 8u + q;\n"
        "            uint i0 = (bf >> s) * step + (bf & (h - 1u));\n"
        "            ax[q] = sm[i0]; bx[q] = sm[i0 + h];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (s == 4u) {\n"
        "            uint base = tid * 16u;\n"
        "            for (uint r = 0u; r < 16u; r++) sm[base + r] = v[r].y;\n"
        "        } else {\n"
        "            uint ph = 1u << (s - 1u), pstep = ph << 1u;\n"
        "            for (uint q = 0u; q < 8u; q++) {\n"
        "                uint pbf = tid * 8u + q;\n"
        "                uint pi0 = (pbf >> (s - 1u)) * pstep + (pbf & (ph - 1u));\n"
        "                sm[pi0] = v[2u * q].y;\n"
        "                sm[pi0 + ph] = v[2u * q + 1u].y;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint q = 0u; q < 8u; q++) {\n"
        "            uint bf = tid * 8u + q;\n"
        "            uint k = bf & (h - 1u);\n"
        "            uint i0 = (bf >> s) * step + k;\n"
        "            float ay = sm[i0], by = sm[i0 + h];\n"
        "            float ang = dir_sgn * TWO_PI_F * float(k) * inv_step;\n"
        "            float wi = sin(ang), wr = cos(ang);\n"
        "            float tr = bx[q] * wr - by * wi;\n"
        "            float ti = bx[q] * wi + by * wr;\n"
        "            v[2u * q] = float2(ax[q] + tr, ay + ti);\n"
        "            v[2u * q + 1u] = float2(ax[q] - tr, ay - ti);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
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
        "    float2 v[16];\n"
        "    uint base = tid * 16u;\n"
        "    for (uint r = 0u; r < 16u; r++) {\n"
        "        uint n = bitrev_u32(base + r, 13u);\n"
        "        df2 ph = df_mul_f(cstep, float(n));\n"
        "        uint cidx = uint(floor(ph.hi + ph.lo)) % CA_LEN;\n"
        "        v[r] = float2(sm[cidx], 0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    sram_fft_8k(v, sm, -1.0f, tid);\n"
        "    device float2 *dst = r_conj + ulong(tgid) * 8192u;\n"
        "    for (uint q = 0u; q < 8u; q++) {\n"
        "        uint k = tid * 8u + q;\n"
        "        dst[k] = float2(v[2u * q].x, -v[2u * q].y);\n"
        "        dst[k + 4096u] = float2(v[2u * q + 1u].x, -v[2u * q + 1u].y);\n"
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
        "    uint base = tid * 16u;\n"
        "    for (uint r = 0u; r < 16u; r++) {\n"
        "        uint n = bitrev_u32(base + r, 13u);\n"
        "        float ir = src[2u * n], ii = src[2u * n + 1u];\n"
        "        float si, co;\n"
        "        df_sincos(df_mul_f(wstep, float(n)), si, co);\n"
        "        v[r] = float2(ir * co - ii * si, ir * si + ii * co);\n"
        "    }\n"
        "    sram_fft_8k(v, sm, -1.0f, tid);\n"
        "    device float2 *dst = x_fft + ulong(tgid) * 8192u;\n"
        "    for (uint q = 0u; q < 8u; q++) {\n"
        "        uint k = tid * 8u + q;\n"
        "        dst[k] = v[2u * q];\n"
        "        dst[k + 4096u] = v[2u * q + 1u];\n"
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
        "    uint s_loc = tgid / p.D, d = tgid % p.D;\n"
        "    uint s = p.s_start + s_loc;\n"
        "    if (s >= p.s_end) return;\n"
        "    threadgroup float sm[8192];\n"
        "    device const float2 *rc = r_conj + ulong(s_loc) * 8192u;\n"
        "    device float *row = grid + (ulong(p.has_grid != 0u ? s : s_loc) * p.D + d) * 8192u;\n"
        "    float inv_n2 = (1.0f / 8192.0f) / 8192.0f, inv_k = 1.0f / float(p.K);\n"
        "    float p0[8], p1[8];\n"
        "    for (uint q = 0u; q < 8u; q++) { p0[q] = 0.0f; p1[q] = 0.0f; }\n"
        "    uint bad = 0u;\n"
        "    uint base = tid * 16u;\n"
        "    for (uint ep = 0u; ep < p.K; ep++) {\n"
        "        device const float2 *xf = x_fft + (ulong(d) * p.K + ep) * 8192u;\n"
        "        float2 v[16];\n"
        "        for (uint r = 0u; r < 16u; r++) {\n"
        "            uint k = bitrev_u32(base + r, 13u);\n"
        "            float2 xv = xf[k], rv = rc[k];\n"
        "            v[r] = float2(xv.x * rv.x - xv.y * rv.y,\n"
        "                          xv.x * rv.y + xv.y * rv.x);\n"
        "        }\n"
        "        sram_fft_8k(v, sm, 1.0f, tid);\n"
        "        for (uint q = 0u; q < 8u; q++) {\n"
        "            float2 y0 = v[2u * q] * inv_n2;\n"
        "            float2 y1 = v[2u * q + 1u] * inv_n2;\n"
        "            p0[q] += (y0.x * y0.x + y0.y * y0.y) * inv_k;\n"
        "            p1[q] += (y1.x * y1.x + y1.y * y1.y) * inv_k;\n"
        "            if (!isfinite(p0[q]) || !isfinite(p1[q])) bad |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    if (bad != 0u) set_st(st, bad);\n"
        "    float mp = -1.0f; uint mt = 0u;\n"
        "    for (uint q = 0u; q < 8u; q++) {\n"
        "        uint t0 = tid * 8u + q, t1 = t0 + 4096u;\n"
        "        row[t0] = p0[q]; row[t1] = p1[q];\n"
        "        if (isfinite(p0[q]) && (p0[q] > mp || (p0[q] == mp && t0 < mt))) { mp = p0[q]; mt = t0; }\n"
        "        if (isfinite(p1[q]) && (p1[q] > mp || (p1[q] == mp && t1 < mt))) { mp = p1[q]; mt = t1; }\n"
        "    }\n"
        "    // Reduce peak in sm[0..1023], then read neighbors from row[]\n"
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
        "    for (uint q = 0u; q < 8u; q++) {\n"
        "        uint t0 = tid * 8u + q, t1 = t0 + 4096u;\n"
        "        uint d0 = t0 >= best_t ? (t0 - best_t) : (best_t - t0);\n"
        "        uint c0 = (8192u - d0 < d0) ? (8192u - d0) : d0;\n"
        "        if (c0 > p.excl && isfinite(p0[q]) && p0[q] > sp) sp = p0[q];\n"
        "        uint d1 = t1 >= best_t ? (t1 - best_t) : (best_t - t1);\n"
        "        uint c1 = (8192u - d1 < d1) ? (8192u - d1) : d1;\n"
        "        if (c1 > p.excl && isfinite(p1[q]) && p1[q] > sp) sp = p1[q];\n"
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
        "        device float *bp = bin_peaks + ulong(tgid) * 5u;\n"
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
        "    device float2 *out = dst + ulong(tgid) * p.M;\n"
        "    for (uint n = tid; n < p.M; n += 256u) {\n"
        "        if (n < p.N) {\n"
        "            df2 ph = df_mul_f(cstep, float(n));\n"
        "            uint cidx = uint(floor(ph.hi + ph.lo)) % CA_LEN;\n"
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
        "    peak_code[s] = code_chips;\n"
        "    peak_dop[s] = p.f_start + (float(best_d) + ddop) * p.f_step;\n"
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
        "                           uint lane [[thread_index_in_simdgroup]],\n"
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
        "        if (lane == 0u) {\n"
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
        "        device float *fo = final_st + ulong(c) * 6u;\n"
        "        fo[0] = ch_s[0] + ch_s[1];\n"
        "        fo[1] = ch_s[2] + ch_s[3];\n"
        "        fo[2] = ch_s[4] + ch_s[5];\n"
        "        fo[3] = ch_s[6] + ch_s[7];\n"
        "        fo[4] = ch_s[8];\n"
        "        fo[5] = ch_s[9];\n"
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
        "    float ew = 6.108f * rh * exp((17.15f * T_K - 4684.0f) / (T_K - 38.45f));\n"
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
        "    if (!isfinite(sx) || !isfinite(sy) || !isfinite(sz) ||\n"
        "        !isfinite(clk) || !isfinite(iono_m) || !isfinite(trop_m)) {\n"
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
        "// 4x4 symmetric packed-lower df2 Cholesky (10 entries: 00,10,11,20,21,22,30,31,32,33).\n"
        "static inline bool chol4_df2(const thread df2 A[10], thread df2 L[10]) {\n"
        "    const int off[4] = {0, 1, 3, 6};\n"
        "    for (int i = 0; i < 4; i++) {\n"
        "        for (int j = 0; j <= i; j++) {\n"
        "            df2 s = A[off[i] + j];\n"
        "            for (int k = 0; k < j; k++) {\n"
        "                s = df_sub(s, df_mul(L[off[i] + k], L[off[j] + k]));\n"
        "            }\n"
        "            if (i == j) {\n"
        "                if (!(s.hi > 1e-18f) || !isfinite(s.hi)) return false;\n"
        "                L[off[i] + i] = df_sqrt(s);\n"
        "            } else {\n"
        "                L[off[i] + j] = df_div(s, L[off[j] + j]);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "static inline void chol4_solve_df2(const thread df2 L[10],\n"
        "                                   const thread df2 b[4],\n"
        "                                   thread df2 x[4]) {\n"
        "    const int off[4] = {0, 1, 3, 6};\n"
        "    df2 y[4];\n"
        "    for (int i = 0; i < 4; i++) {\n"
        "        df2 s = b[i];\n"
        "        for (int k = 0; k < i; k++) s = df_sub(s, df_mul(L[off[i] + k], y[k]));\n"
        "        y[i] = df_div(s, L[off[i] + i]);\n"
        "    }\n"
        "    for (int i = 3; i >= 0; i--) {\n"
        "        df2 s = y[i];\n"
        "        for (int k = i + 1; k < 4; k++) s = df_sub(s, df_mul(L[off[k] + i], x[k]));\n"
        "        x[i] = df_div(s, L[off[i] + i]);\n"
        "    }\n"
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
        "    df2 L[10];\n"
        "    bool chol_ok = false;\n"
        "\n"
        "    for (uint it = 0u; it < p.max_iters; it++) {\n"
        "        it_used = it + 1u;\n"
        "        df2 rx = df_add(x0, dx), ry = df_add(y0, dy);\n"
        "        df2 rz = df_add(z0, dz), rb = df_add(b0v, db);\n"
        "        bool use_tukey = (p.loss == 2u && it >= warmup + 3u);\n"
        "        bool use_huber = (p.loss == 1u && it >= warmup) ||\n"
        "                         (p.loss == 2u && it >= warmup && it < warmup + 3u);\n"
        "        df2 N[10], g[4];\n"
        "        for (int pass = 0; pass < 2; pass++) {\n"
        "            for (int k = 0; k < 10; k++) N[k] = df_make(0.0f);\n"
        "            for (int k = 0; k < 4; k++) g[k] = df_make(0.0f);\n"
        "            uint inliers = 0u;\n"
        "            bool rng_bad = false;\n"
        "            for (uint s = 0u; s < p.S; s++) {\n"
        "                df2 vx = df_sub(df_make(sat[s * 3u + 0u]), rx);\n"
        "                df2 vy = df_sub(df_make(sat[s * 3u + 1u]), ry);\n"
        "                df2 vz = df_sub(df_make(sat[s * 3u + 2u]), rz);\n"
        "                float sc = max(fabs(vx.hi), max(fabs(vy.hi), fabs(vz.hi)));\n"
        "                if (!(sc > 1e-6f) || !isfinite(sc)) { rng_bad = true; break; }\n"
        "                df2 sx = df_div(vx, df_make(sc));\n"
        "                df2 sy = df_div(vy, df_make(sc));\n"
        "                df2 sz = df_div(vz, df_make(sc));\n"
        "                df2 rng = df_mul_f(df_sqrt(df_add(df_add(df_mul(sx, sx), df_mul(sy, sy)), df_mul(sz, sz))), sc);\n"
        "                df2 u0 = df_div(df2{-vx.hi, -vx.lo}, rng);\n"
        "                df2 u1 = df_div(df2{-vy.hi, -vy.lo}, rng);\n"
        "                df2 u2 = df_div(df2{-vz.hi, -vz.lo}, rng);\n"
        "                df2 pv = (p.has_prlo != 0u) ? df_add(df_make(pr[s]), df_make(prlo_all[bs0 + s]))\n"
        "                                            : df_make(pr[s]);\n"
        "                df2 r = df_sub(pv, df_add(rng, rb));\n"
        "                float wp = (p.has_w != 0u) ? w_all[bs0 + s] : 1.0f;\n"
        "                float wr = 1.0f;\n"
        "                float ar = fabs(r.hi + r.lo);\n"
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
        "                df2 wu0 = df_mul_f(u0, w), wu1 = df_mul_f(u1, w), wu2 = df_mul_f(u2, w);\n"
        "                N[0] = df_add(N[0], df_mul(wu0, u0));\n"
        "                N[1] = df_add(N[1], df_mul(wu1, u0));\n"
        "                N[2] = df_add(N[2], df_mul(wu1, u1));\n"
        "                N[3] = df_add(N[3], df_mul(wu2, u0));\n"
        "                N[4] = df_add(N[4], df_mul(wu2, u1));\n"
        "                N[5] = df_add(N[5], df_mul(wu2, u2));\n"
        "                N[6] = df_add(N[6], wu0);\n"
        "                N[7] = df_add(N[7], wu1);\n"
        "                N[8] = df_add(N[8], wu2);\n"
        "                N[9] = df_add(N[9], df_make(w));\n"
        "                g[0] = df_add(g[0], df_mul(wu0, r));\n"
        "                g[1] = df_add(g[1], df_mul(wu1, r));\n"
        "                g[2] = df_add(g[2], df_mul(wu2, r));\n"
        "                g[3] = df_add(g[3], df_mul_f(r, w));\n"
        "            }\n"
        "            if (rng_bad) { set_st(st, ST_RANGE); return; }\n"
        "            if (!(use_tukey && pass == 0 && inliers < 4u)) break;\n"
        "        }\n"
        "        chol_ok = chol4_df2(N, L);\n"
        "        if (!chol_ok) { set_st(st, ST_RANGE); return; }\n"
        "        df2 step[4];\n"
        "        chol4_solve_df2(L, g, step);\n"
        "        dx = df_add(dx, step[0]); dy = df_add(dy, step[1]);\n"
        "        dz = df_add(dz, step[2]); db = df_add(db, step[3]);\n"
        "        float sn = sqrt(step[0].hi * step[0].hi + step[1].hi * step[1].hi +\n"
        "                        step[2].hi * step[2].hi + step[3].hi * step[3].hi);\n"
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
        "    df2 Nf[10], gv[4];\n"
        "    for (int pass = 0; pass < 2; pass++) {\n"
        "        for (int k = 0; k < 10; k++) Nf[k] = df_make(0.0f);\n"
        "        for (int k = 0; k < 4; k++) gv[k] = df_make(0.0f);\n"
        "        uint inliers = 0u;\n"
        "        for (uint s = 0u; s < p.S; s++) {\n"
        "            df2 vx = df_sub(df_make(sat[s * 3u + 0u]), fx);\n"
        "            df2 vy = df_sub(df_make(sat[s * 3u + 1u]), fy);\n"
        "            df2 vz = df_sub(df_make(sat[s * 3u + 2u]), fz);\n"
        "            float sc = max(fabs(vx.hi), max(fabs(vy.hi), fabs(vz.hi)));\n"
        "            if (!(sc > 1e-6f) || !isfinite(sc)) { set_st(st, ST_RANGE); return; }\n"
        "            df2 sx = df_div(vx, df_make(sc));\n"
        "            df2 sy = df_div(vy, df_make(sc));\n"
        "            df2 sz = df_div(vz, df_make(sc));\n"
        "            df2 rng = df_mul_f(df_sqrt(df_add(df_add(df_mul(sx, sx), df_mul(sy, sy)), df_mul(sz, sz))), sc);\n"
        "            df2 u0 = df_div(df2{-vx.hi, -vx.lo}, rng);\n"
        "            df2 u1 = df_div(df2{-vy.hi, -vy.lo}, rng);\n"
        "            df2 u2 = df_div(df2{-vz.hi, -vz.lo}, rng);\n"
        "            df2 pv = (p.has_prlo != 0u) ? df_add(df_make(pr[s]), df_make(prlo_all[bs0 + s]))\n"
        "                                        : df_make(pr[s]);\n"
        "            df2 r = df_sub(pv, df_add(rng, fb));\n"
        "            if (p.has_res != 0u && pass == 0) res_out[bs0 + s] = r.hi + r.lo;\n"
        "            float wp = (p.has_w != 0u) ? w_all[bs0 + s] : 1.0f;\n"
        "            float wr = 1.0f;\n"
        "            float ar = fabs(r.hi + r.lo);\n"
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
        "            df2 wu0 = df_mul_f(u0, w), wu1 = df_mul_f(u1, w), wu2 = df_mul_f(u2, w);\n"
        "            Nf[0] = df_add(Nf[0], df_mul(wu0, u0));\n"
        "            Nf[1] = df_add(Nf[1], df_mul(wu1, u0));\n"
        "            Nf[2] = df_add(Nf[2], df_mul(wu1, u1));\n"
        "            Nf[3] = df_add(Nf[3], df_mul(wu2, u0));\n"
        "            Nf[4] = df_add(Nf[4], df_mul(wu2, u1));\n"
        "            Nf[5] = df_add(Nf[5], df_mul(wu2, u2));\n"
        "            Nf[6] = df_add(Nf[6], wu0);\n"
        "            Nf[7] = df_add(Nf[7], wu1);\n"
        "            Nf[8] = df_add(Nf[8], wu2);\n"
        "            Nf[9] = df_add(Nf[9], df_make(w));\n"
        "            if (p.has_vel != 0u) {\n"
        "                device const float *sv = sv_all + (bs0 + s) * 3u;\n"
        "                df2 yv = df_add(df_make(rr_all[bs0 + s]),\n"
        "                                df_add(df_add(df_mul_f(u0, sv[0]), df_mul_f(u1, sv[1])),\n"
        "                                       df_mul_f(u2, sv[2])));\n"
        "                gv[0] = df_add(gv[0], df_mul(wu0, yv));\n"
        "                gv[1] = df_add(gv[1], df_mul(wu1, yv));\n"
        "                gv[2] = df_add(gv[2], df_mul(wu2, yv));\n"
        "                gv[3] = df_add(gv[3], df_mul_f(yv, w));\n"
        "            }\n"
        "        }\n"
        "        if (!(p.loss == 2u && pass == 0 && inliers < 4u)) break;\n"
        "    }\n"
        "    if (!chol4_df2(Nf, L)) { set_st(st, ST_RANGE); return; }\n"
        "    max_it(st, it_used);\n"
        "\n"
        "    pos_out[ulong(b) * 4u + 0u] = fx.hi + fx.lo;\n"
        "    pos_out[ulong(b) * 4u + 1u] = fy.hi + fy.lo;\n"
        "    pos_out[ulong(b) * 4u + 2u] = fz.hi + fz.lo;\n"
        "    pos_out[ulong(b) * 4u + 3u] = fb.hi + fb.lo;\n"
        "    if (p.has_delta != 0u) {\n"
        "        delta_out[ulong(b) * 4u + 0u] = dx.hi + dx.lo;\n"
        "        delta_out[ulong(b) * 4u + 1u] = dy.hi + dy.lo;\n"
        "        delta_out[ulong(b) * 4u + 2u] = dz.hi + dz.lo;\n"
        "        delta_out[ulong(b) * 4u + 3u] = db.hi + db.lo;\n"
        "    }\n"
        "    float lat = 0.0f, lon = 0.0f, h = 0.0f;\n"
        "    if (p.has_geo != 0u || p.has_dop != 0u) {\n"
        "        ecef_to_geodetic_df2(fx, fy, fz, lat, lon, h);\n"
        "    }\n"
        "    if (p.has_geo != 0u) {\n"
        "        geo_out[ulong(b) * 3u + 0u] = lat;\n"
        "        geo_out[ulong(b) * 3u + 1u] = lon;\n"
        "        geo_out[ulong(b) * 3u + 2u] = h;\n"
        "    }\n"
        "    if (p.has_dop != 0u) {\n"
        "        float Q[16];\n"
        "        for (int col = 0; col < 4; col++) {\n"
        "            df2 ec[4] = {df_make(0.0f), df_make(0.0f), df_make(0.0f), df_make(0.0f)};\n"
        "            ec[col] = df_make(1.0f);\n"
        "            df2 xc[4];\n"
        "            chol4_solve_df2(L, ec, xc);\n"
        "            for (int r = 0; r < 4; r++) Q[r * 4 + col] = xc[r].hi + xc[r].lo;\n"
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
        "        device float *dp = dop_out + ulong(b) * 5u;\n"
        "        dp[0] = sqrt(pd2 + td2);\n"
        "        dp[1] = sqrt(pd2);\n"
        "        dp[2] = sqrt(qe[0] + qe[1]);\n"
        "        dp[3] = sqrt(qe[2]);\n"
        "        dp[4] = sqrt(td2);\n"
        "    }\n"
        "    if (p.has_vel != 0u) {\n"
        "        df2 vsol[4];\n"
        "        chol4_solve_df2(L, gv, vsol);\n"
        "        device float *vo = vel_out + ulong(b) * 4u;\n"
        "        vo[0] = vsol[0].hi + vsol[0].lo;\n"
        "        vo[1] = vsol[1].hi + vsol[1].lo;\n"
        "        vo[2] = vsol[2].hi + vsol[2].lo;\n"
        "        vo[3] = vsol[3].hi + vsol[3].lo;\n"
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
        "// Templated 1-simdgroup (TG=32) per batch exact df2 LDL^T + Z-decorrelation.\n"
        "// Every thread in the simdgroup belongs to the same batch (zero barrier deadlock).\n"
        "template <uint NMAX>\n"
        "struct GnLamTg {\n"
        "    df2 A[NMAX * NMAX];\n"
        "    df2 L[NMAX * NMAX];\n"
        "    df2 D[NMAX];\n"
        "    int Z[NMAX * NMAX];\n"
        "    int U[NMAX * NMAX];\n"
        "    uint ok_flag;\n"
        "};\n"
        "\n"
        "template <uint NMAX>\n"
        "static inline void gn_lam_decorr_impl(device const float *a_flt,\n"
        "                                      device const float *q_a,\n"
        "                                      device uint *work_buf,\n"
        "                                      device int *z_out,\n"
        "                                      device float *cond_out,\n"
        "                                      device GnStat *st,\n"
        "                                      constant GnLamP &p,\n"
        "                                      threadgroup GnLamTg<NMAX> &tg,\n"
        "                                      uint tgid, uint lane) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b = p.b_start + tgid;\n"
        "    if (b >= p.b_end) return;\n"
        "    uint n = p.n, nn = n * n;\n"
        "    threadgroup df2 *A = tg.A;\n"
        "    threadgroup df2 *L = tg.L;\n"
        "    threadgroup df2 *D = tg.D;\n"
        "    threadgroup int *Z = tg.Z;\n"
        "    threadgroup int *U = tg.U;\n"
        "    threadgroup uint &ok_flag = tg.ok_flag;\n"
        "\n"
        "    device const float *qf = q_a + ulong(b) * nn;\n"
        "    for (uint idx = lane; idx < nn; idx += 32u) {\n"
        "        uint r = idx / n, c = idx % n;\n"
        "        float v = 0.5f * qf[r * n + c] + 0.5f * qf[c * n + r];\n"
        "        A[idx] = df_make(v);\n"
        "        L[idx] = (r == c) ? df_make(1.0f) : df_make(0.0f);\n"
        "        Z[idx] = (r == c) ? 1 : 0;\n"
        "        U[idx] = (r == c) ? 1 : 0;\n"
        "    }\n"
        "    if (lane == 0u) ok_flag = 1u;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // 1. Reverse-order Q = L^T D L factorization (k = n-1 down to 0)\n"
        "    for (int k = int(n) - 1; k >= 0; k--) {\n"
        "        df2 dk = A[uint(k) * n + uint(k)];\n"
        "        if (lane == 0u) {\n"
        "            if (!(dk.hi > 1e-18f) || !isfinite(dk.hi)) ok_flag = 0u;\n"
        "            else D[k] = dk;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (ok_flag == 0u) {\n"
        "            if (lane == 0u) set_st(st, ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        if (lane < uint(k)) {\n"
        "            L[uint(k) * n + lane] = df_div(A[uint(k) * n + lane], dk);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // Schur update for i < k, j <= i in parallel\n"
        "        for (uint i = 0u; i < uint(k); i++) {\n"
        "            df2 aki = A[uint(k) * n + i];\n"
        "            if (lane <= i) {\n"
        "                A[i * n + lane] = df_sub(A[i * n + lane],\n"
        "                                         df_mul(aki, L[uint(k) * n + lane]));\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    float cond_before = 1.0f;\n"
        "    if (lane == 0u) {\n"
        "        float dmin0 = D[0].hi, dmax0 = D[0].hi;\n"
        "        for (uint i = 1u; i < n; i++) {\n"
        "            if (D[i].hi < dmin0) dmin0 = D[i].hi;\n"
        "            if (D[i].hi > dmax0) dmax0 = D[i].hi;\n"
        "        }\n"
        "        cond_before = dmax0 / dmin0;\n"
        "    }\n"
        "\n"
        "    // 2. LAMBDA integer Gauss reduction + adjacent symmetric permutation\n"
        "    int k = int(n) - 2;\n"
        "    int k1 = int(n) - 2;\n"
        "    uint swap_guard = 0u;\n"
        "    uint max_swaps = 200u * nn;\n"
        "    while (k >= 0 && swap_guard < max_swaps) {\n"
        "        if (k <= k1) {\n"
        "            for (int i = k + 1; i < int(n); i++) {\n"
        "                df2 lij = L[uint(i) * n + uint(k)];\n"
        "                float mu_f = rint(lij.hi + lij.lo);\n"
        "                if (mu_f != 0.0f) {\n"
        "                    if (fabs(mu_f) > 1e8f) {\n"
        "                        if (lane == 0u) ok_flag = 0u;\n"
        "                    } else {\n"
        "                        long mu = long(mu_f);\n"
        "                        if (lane >= uint(i) && lane < n) {\n"
        "                            L[lane * n + uint(k)] =\n"
        "                                df_sub(L[lane * n + uint(k)],\n"
        "                                       df_mul_f(L[lane * n + uint(i)], mu_f));\n"
        "                        }\n"
        "                        if (lane < n) {\n"
        "                            long zn = long(Z[lane * n + uint(k)]) -\n"
        "                                      mu * long(Z[lane * n + uint(i)]);\n"
        "                            long un = long(U[lane * n + uint(i)]) +\n"
        "                                      mu * long(U[lane * n + uint(k)]);\n"
        "                            if (abs(zn) > 2000000000L || abs(un) > 2000000000L) {\n"
        "                                ok_flag = 0u;\n"
        "                            } else {\n"
        "                                Z[lane * n + uint(k)] = int(zn);\n"
        "                                U[lane * n + uint(i)] = int(un);\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if (ok_flag == 0u) {\n"
        "                        if (lane == 0u) set_st(st, ST_RANGE);\n"
        "                        return;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        df2 eta = L[uint(k + 1) * n + uint(k)];\n"
        "        df2 dk = D[k], dk1 = D[k + 1];\n"
        "        df2 delta = df_add(dk, df_mul(df_mul(eta, eta), dk1));\n"
        "        if (delta.hi < 0.999999f * dk1.hi) {\n"
        "            swap_guard++;\n"
        "            df2 lam = df_div(dk1, delta);\n"
        "            df2 eta_new = df_mul(eta, lam);\n"
        "            if (lane == 0u) {\n"
        "                D[k] = df_mul(dk, lam);\n"
        "                D[k + 1] = delta;\n"
        "                L[uint(k + 1) * n + uint(k)] = eta_new;\n"
        "            }\n"
        "            if (lane < uint(k)) {\n"
        "                df2 lk = L[uint(k) * n + lane];\n"
        "                df2 lk1 = L[uint(k + 1) * n + lane];\n"
        "                df2 nlk = df_sub(lk1, df_mul(eta, lk));\n"
        "                L[uint(k) * n + lane] = nlk;\n"
        "                L[uint(k + 1) * n + lane] = df_add(lk, df_mul(eta_new, nlk));\n"
        "            }\n"
        "            if (lane >= uint(k + 2) && lane < n) {\n"
        "                df2 tmp = L[lane * n + uint(k)];\n"
        "                L[lane * n + uint(k)] = L[lane * n + uint(k + 1)];\n"
        "                L[lane * n + uint(k + 1)] = tmp;\n"
        "            }\n"
        "            if (lane < n) {\n"
        "                int tz = Z[lane * n + uint(k)];\n"
        "                Z[lane * n + uint(k)] = Z[lane * n + uint(k + 1)];\n"
        "                Z[lane * n + uint(k + 1)] = tz;\n"
        "                int tu = U[lane * n + uint(k)];\n"
        "                U[lane * n + uint(k)] = U[lane * n + uint(k + 1)];\n"
        "                U[lane * n + uint(k + 1)] = tu;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            k1 = k;\n"
        "            if (k < int(n) - 2) k++;\n"
        "        } else {\n"
        "            k--;\n"
        "        }\n"
        "    }\n"
        "    // Final full size-reduction sweep ensuring |L_ij| <= 0.5\n"
        "    for (int col = int(n) - 2; col >= 0; col--) {\n"
        "        for (int row = col + 1; row < int(n); row++) {\n"
        "            df2 lij = L[uint(row) * n + uint(col)];\n"
        "            float mu_f = rint(lij.hi + lij.lo);\n"
        "            if (mu_f != 0.0f) {\n"
        "                if (fabs(mu_f) > 1e8f) {\n"
        "                    if (lane == 0u) ok_flag = 0u;\n"
        "                } else {\n"
        "                    long mu = long(mu_f);\n"
        "                    if (lane >= uint(row) && lane < n) {\n"
        "                        L[lane * n + uint(col)] =\n"
        "                            df_sub(L[lane * n + uint(col)],\n"
        "                                   df_mul_f(L[lane * n + uint(row)], mu_f));\n"
        "                    }\n"
        "                    if (lane < n) {\n"
        "                        long zn = long(Z[lane * n + uint(col)]) -\n"
        "                                  mu * long(Z[lane * n + uint(row)]);\n"
        "                        long un = long(U[lane * n + uint(row)]) +\n"
        "                                  mu * long(U[lane * n + uint(col)]);\n"
        "                        if (abs(zn) > 2000000000L || abs(un) > 2000000000L) {\n"
        "                            ok_flag = 0u;\n"
        "                        } else {\n"
        "                            Z[lane * n + uint(col)] = int(zn);\n"
        "                            U[lane * n + uint(row)] = int(un);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (ok_flag == 0u) {\n"
        "                    if (lane == 0u) set_st(st, ST_RANGE);\n"
        "                    return;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // 3. Transform z_hat = Z^T * a_hat and pack into work_buf\n"
        "    uint rec_words = 3u * nn + 4u * n;\n"
        "    device uint *rec = work_buf + ulong(tgid) * rec_words;\n"
        "    device float *w_Lhi = (device float *)(rec);\n"
        "    device float *w_Llo = (device float *)(rec + nn);\n"
        "    device float *w_Dhi = (device float *)(rec + 2u * nn);\n"
        "    device float *w_Dlo = (device float *)(rec + 2u * nn + n);\n"
        "    device float *w_zhi = (device float *)(rec + 2u * nn + 2u * n);\n"
        "    device float *w_zlo = (device float *)(rec + 2u * nn + 3u * n);\n"
        "    device int *w_U = (device int *)(rec + 2u * nn + 4u * n);\n"
        "\n"
        "    for (uint idx = lane; idx < nn; idx += 32u) {\n"
        "        w_Lhi[idx] = L[idx].hi;\n"
        "        w_Llo[idx] = L[idx].lo;\n"
        "        w_U[idx] = U[idx];\n"
        "        if (p.has_z != 0u) z_out[ulong(b) * nn + idx] = Z[idx];\n"
        "    }\n"
        "    if (lane < n) {\n"
        "        w_Dhi[lane] = D[lane].hi;\n"
        "        w_Dlo[lane] = D[lane].lo;\n"
        "        device const float *af = a_flt + ulong(b) * n;\n"
        "        df2 s = df_make(0.0f);\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            s = df_add(s, df_two_prod(float(Z[i * n + lane]), af[i]));\n"
        "        }\n"
        "        if (!isfinite(s.hi) || fabs(s.hi) > 1e14f) set_st(st, ST_RANGE);\n"
        "        w_zhi[lane] = s.hi;\n"
        "        w_zlo[lane] = s.lo;\n"
        "    }\n"
        "    if (lane == 0u && p.has_cond != 0u) {\n"
        "        float dmin1 = D[0].hi, dmax1 = D[0].hi;\n"
        "        for (uint i = 1u; i < n; i++) {\n"
        "            if (D[i].hi < dmin1) dmin1 = D[i].hi;\n"
        "            if (D[i].hi > dmax1) dmax1 = D[i].hi;\n"
        "        }\n"
        "        cond_out[ulong(b) * 2u + 0u] = cond_before;\n"
        "        cond_out[ulong(b) * 2u + 1u] = dmax1 / dmin1;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gn_lam_decorr_16(device const float *a_flt [[buffer(0)]],\n"
        "                             device const float *q_a [[buffer(1)]],\n"
        "                             device uint *work_buf [[buffer(2)]],\n"
        "                             device int *z_out [[buffer(3)]],\n"
        "                             device float *cond_out [[buffer(4)]],\n"
        "                             device GnStat *st [[buffer(5)]],\n"
        "                             constant GnLamP &p [[buffer(6)]],\n"
        "                             uint tgid [[threadgroup_position_in_grid]],\n"
        "                             uint lane [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup GnLamTg<16u> tg;\n"
        "    gn_lam_decorr_impl<16u>(a_flt, q_a, work_buf, z_out, cond_out, st, p, tg, tgid, lane);\n"
        "}\n"
        "\n"
        "kernel void gn_lam_decorr_32(device const float *a_flt [[buffer(0)]],\n"
        "                             device const float *q_a [[buffer(1)]],\n"
        "                             device uint *work_buf [[buffer(2)]],\n"
        "                             device int *z_out [[buffer(3)]],\n"
        "                             device float *cond_out [[buffer(4)]],\n"
        "                             device GnStat *st [[buffer(5)]],\n"
        "                             constant GnLamP &p [[buffer(6)]],\n"
        "                             uint tgid [[threadgroup_position_in_grid]],\n"
        "                             uint lane [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup GnLamTg<32u> tg;\n"
        "    gn_lam_decorr_impl<32u>(a_flt, q_a, work_buf, z_out, cond_out, st, p, tg, tgid, lane);\n"
        "}\n"
        "\n"
        "// Stage 2: 1 thread per batch exact df2 Schnorr-Euchner sphere decoder.\n"
        "template <uint NMAX>\n"
        "static inline void gn_lam_search_impl(device const uint *work_buf,\n"
        "                                      device int *a_best,\n"
        "                                      device int *a_sec,\n"
        "                                      device float *dist_out,\n"
        "                                      device float *rat_out,\n"
        "                                      device GnStat *st,\n"
        "                                      constant GnLamP &p,\n"
        "                                      uint gid) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b = p.b_start + gid;\n"
        "    if (b >= p.b_end) return;\n"
        "    uint n = p.n, nn = n * n;\n"
        "    uint rec_words = 3u * nn + 4u * n;\n"
        "    device const uint *rec = work_buf + ulong(gid) * rec_words;\n"
        "    device const float *w_Lhi = (device const float *)(rec);\n"
        "    device const float *w_Llo = (device const float *)(rec + nn);\n"
        "    device const float *w_Dhi = (device const float *)(rec + 2u * nn);\n"
        "    device const float *w_Dlo = (device const float *)(rec + 2u * nn + n);\n"
        "    device const float *w_zhi = (device const float *)(rec + 2u * nn + 2u * n);\n"
        "    device const float *w_zlo = (device const float *)(rec + 2u * nn + 3u * n);\n"
        "    device const int *w_U = (device const int *)(rec + 2u * nn + 4u * n);\n"
        "\n"
        "    df2 D[NMAX], z_hat[NMAX], dist[NMAX], zb[NMAX];\n"
        "    float zc[NMAX], step[NMAX];\n"
        "    float best_z0[NMAX], best_z1[NMAX];\n"
        "    for (uint i = 0u; i < n; i++) {\n"
        "        D[i] = df2{w_Dhi[i], w_Dlo[i]};\n"
        "        z_hat[i] = df2{w_zhi[i], w_zlo[i]};\n"
        "        best_z0[i] = 0.0f; best_z1[i] = 0.0f;\n"
        "    }\n"
        "    df2 best_d0 = df_make(INFINITY), best_d1 = df_make(INFINITY);\n"
        "    int lev = int(n) - 1;\n"
        "    dist[lev] = df_make(0.0f);\n"
        "    zb[lev] = z_hat[lev];\n"
        "    zc[lev] = rint(zb[lev].hi + zb[lev].lo);\n"
        "    step[lev] = ((zb[lev].hi + zb[lev].lo) >= zc[lev]) ? 1.0f : -1.0f;\n"
        "\n"
        "    uint nodes = 0u;\n"
        "    uint found = 0u;\n"
        "    while (nodes < p.max_nodes) {\n"
        "        nodes++;\n"
        "        df2 y = df_sub(df_make(zc[lev]), zb[lev]);\n"
        "        df2 nd = df_add(dist[lev], df_div(df_mul(y, y), D[lev]));\n"
        "        bool lt_d1 = (nd.hi < best_d1.hi) || (nd.hi == best_d1.hi && nd.lo < best_d1.lo);\n"
        "        if (lt_d1) {\n"
        "            if (lev != 0) {\n"
        "                lev--;\n"
        "                dist[lev] = nd;\n"
        "                df2 s = z_hat[lev];\n"
        "                for (int j = lev + 1; j < int(n); j++) {\n"
        "                    df2 ljk = df2{w_Lhi[uint(j) * n + uint(lev)],\n"
        "                                  w_Llo[uint(j) * n + uint(lev)]};\n"
        "                    df2 yj = df_sub(df_make(zc[j]), zb[j]);\n"
        "                    s = df_add(s, df_mul(ljk, yj));\n"
        "                }\n"
        "                zb[lev] = s;\n"
        "                zc[lev] = rint(s.hi + s.lo);\n"
        "                step[lev] = ((s.hi + s.lo) >= zc[lev]) ? 1.0f : -1.0f;\n"
        "            } else {\n"
        "                bool lt_d0 = (nd.hi < best_d0.hi) || (nd.hi == best_d0.hi && nd.lo < best_d0.lo);\n"
        "                if (lt_d0) {\n"
        "                    best_d1 = best_d0;\n"
        "                    for (uint i = 0u; i < n; i++) best_z1[i] = best_z0[i];\n"
        "                    best_d0 = nd;\n"
        "                    for (uint i = 0u; i < n; i++) best_z0[i] = zc[i];\n"
        "                } else {\n"
        "                    best_d1 = nd;\n"
        "                    for (uint i = 0u; i < n; i++) best_z1[i] = zc[i];\n"
        "                }\n"
        "                if (found < 2u) found++;\n"
        "                zc[0] += step[0];\n"
        "                step[0] = -step[0] - (step[0] > 0.0f ? 1.0f : -1.0f);\n"
        "            }\n"
        "        } else {\n"
        "            if (lev == int(n) - 1) break;\n"
        "            lev++;\n"
        "            zc[lev] += step[lev];\n"
        "            step[lev] = -step[lev] - (step[lev] > 0.0f ? 1.0f : -1.0f);\n"
        "        }\n"
        "    }\n"
        "    max_it(st, nodes);\n"
        "    float d1 = best_d0.hi + best_d0.lo;\n"
        "    float d2 = best_d1.hi + best_d1.lo;\n"
        "    if (found < 2u || !isfinite(d1) || !isfinite(d2)) {\n"
        "        set_st(st, ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    for (uint i = 0u; i < n; i++) {\n"
        "        long a1 = 0L, a2 = 0L;\n"
        "        for (uint j = 0u; j < n; j++) {\n"
        "            long uij = long(w_U[i * n + j]);\n"
        "            a1 += uij * long(rint(best_z0[j]));\n"
        "            a2 += uij * long(rint(best_z1[j]));\n"
        "        }\n"
        "        if (a1 < -2147483648L || a1 > 2147483647L ||\n"
        "            a2 < -2147483648L || a2 > 2147483647L) {\n"
        "            set_st(st, ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        a_best[ulong(b) * n + i] = int(a1);\n"
        "        if (p.has_sec != 0u) a_sec[ulong(b) * n + i] = int(a2);\n"
        "    }\n"
        "    dist_out[ulong(b) * 2u + 0u] = d1;\n"
        "    dist_out[ulong(b) * 2u + 1u] = d2;\n"
        "    if (p.has_rat != 0u) {\n"
        "        float rat = (d1 > 0.0f) ? (d2 / d1) : (d2 > 0.0f ? 1.0e30f : 1.0f);\n"
        "        if (!isfinite(rat) || rat > 1.0e30f) rat = 1.0e30f;\n"
        "        rat_out[b] = rat;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gn_lam_search_16(device const uint *work_buf [[buffer(0)]],\n"
        "                             device int *a_best [[buffer(1)]],\n"
        "                             device int *a_sec [[buffer(2)]],\n"
        "                             device float *dist_out [[buffer(3)]],\n"
        "                             device float *rat_out [[buffer(4)]],\n"
        "                             device GnStat *st [[buffer(5)]],\n"
        "                             constant GnLamP &p [[buffer(6)]],\n"
        "                             uint gid [[thread_position_in_grid]]) {\n"
        "    gn_lam_search_impl<16u>(work_buf, a_best, a_sec, dist_out, rat_out, st, p, gid);\n"
        "}\n"
        "\n"
        "kernel void gn_lam_search_32(device const uint *work_buf [[buffer(0)]],\n"
        "                             device int *a_best [[buffer(1)]],\n"
        "                             device int *a_sec [[buffer(2)]],\n"
        "                             device float *dist_out [[buffer(3)]],\n"
        "                             device float *rat_out [[buffer(4)]],\n"
        "                             device GnStat *st [[buffer(5)]],\n"
        "                             constant GnLamP &p [[buffer(6)]],\n"
        "                             uint gid [[thread_position_in_grid]]) {\n"
        "    gn_lam_search_impl<32u>(work_buf, a_best, a_sec, dist_out, rat_out, st, p, gid);\n"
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
        "                                  uint tgid, uint lane) {\n"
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
        "    if (lane < S) {\n"
        "        float v = (p.has_svar != 0u) ? sat_var[ulong(b) * S + lane] : 1.0f;\n"
        "        wi[lane] = df_div(df_make(1.0f), df_make(v));\n"
        "    }\n"
        "    if (lane < m) {\n"
        "        Nba[lane] = df_make(0.0f);\n"
        "        Nba[m + lane] = df_make(0.0f);\n"
        "        Nba[2u * m + lane] = df_make(0.0f);\n"
        "        ga[lane] = df_make(0.0f);\n"
        "    }\n"
        "    if (lane < 9u) {\n"
        "        Nbb[lane] = df_make(0.0f);\n"
        "        Nbb_c[lane] = df_make(0.0f);\n"
        "    }\n"
        "    if (lane < 3u) { gb[lane] = df_make(0.0f); gb_c[lane] = df_make(0.0f); }\n"
        "    if (lane == 0u) ok_flag = 1u;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Exact df2 wsum across S weights (computed identically on all lanes)\n"
        "    df2 wsum = df_make(0.0f);\n"
        "    for (uint s = 0u; s < S; s++) wsum = df_add(wsum, wi[s]);\n"
        "    df2 inv_wsum = df_div(df_make(1.0f), wsum);\n"
        "\n"
        "    // Accumulate multi-epoch normal equations using O(m) rank-1 Wdd*x\n"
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
        "        df2 yp = df_make(0.0f), yph = df_make(0.0f);\n"
        "        df2 wk = df_make(0.0f);\n"
        "        if (lane < m) {\n"
        "            float ex = los[(lane + 1u) * 3u + 0u];\n"
        "            float ey = los[(lane + 1u) * 3u + 1u];\n"
        "            float ez = los[(lane + 1u) * 3u + 2u];\n"
        "            float nk = norm3_safe(ex, ey, ez);\n"
        "            h0 = df_sub(u0x, df_div(df_make(ex), df_make(nk)));\n"
        "            h1 = df_sub(u0y, df_div(df_make(ey), df_make(nk)));\n"
        "            h2 = df_sub(u0z, df_div(df_make(ez), df_make(nk)));\n"
        "            ulong off = (ulong(b) * E + ep) * m + lane;\n"
        "            yp = df_make(dd_code[off]);\n"
        "            yph = df_make(dd_phase[off]);\n"
        "            wk = wi[lane + 1u];\n"
        "            if (ep == 0u) {\n"
        "                H0[lane] = h0; H0[m + lane] = h1; H0[2u * m + lane] = h2;\n"
        "                yp0[lane] = yp;\n"
        "            }\n"
        "        }\n"
        "        // Store weighted projections in rhs_a/a_hat temporarily for exact df2 sum\n"
        "        if (lane < m) {\n"
        "            WH0[lane] = df_mul(wk, h0);\n"
        "            WH0[m + lane] = df_mul(wk, h1);\n"
        "            WH0[2u * m + lane] = df_mul(wk, h2);\n"
        "            rhs_a[lane] = df_mul(wk, yp);\n"
        "            a_hat[lane] = df_mul(wk, yph);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        df2 sh0 = df_make(0.0f), sh1 = df_make(0.0f), sh2 = df_make(0.0f);\n"
        "        df2 syp = df_make(0.0f), syph = df_make(0.0f);\n"
        "        for (uint c = 0u; c < m; c++) {\n"
        "            sh0 = df_add(sh0, WH0[c]);\n"
        "            sh1 = df_add(sh1, WH0[m + c]);\n"
        "            sh2 = df_add(sh2, WH0[2u * m + c]);\n"
        "            syp = df_add(syp, rhs_a[c]);\n"
        "            syph = df_add(syph, a_hat[c]);\n"
        "        }\n"
        "        sh0 = df_mul(sh0, inv_wsum); sh1 = df_mul(sh1, inv_wsum); sh2 = df_mul(sh2, inv_wsum);\n"
        "        syp = df_mul(syp, inv_wsum); syph = df_mul(syph, inv_wsum);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Exact (Wdd * x)_k = wk * (x_k - sum(w*x)/wsum)\n"
        "        if (lane < m) {\n"
        "            df2 wh0 = df_mul(wk, df_sub(h0, sh0));\n"
        "            df2 wh1 = df_mul(wk, df_sub(h1, sh1));\n"
        "            df2 wh2 = df_mul(wk, df_sub(h2, sh2));\n"
        "            df2 wyp = df_mul(wk, df_sub(yp, syp));\n"
        "            df2 wyph = df_mul(wk, df_sub(yph, syph));\n"
        "            Nba[lane] = df_add(Nba[lane], df_mul(lam_wph, wh0));\n"
        "            Nba[m + lane] = df_add(Nba[m + lane], df_mul(lam_wph, wh1));\n"
        "            Nba[2u * m + lane] = df_add(Nba[2u * m + lane], df_mul(lam_wph, wh2));\n"
        "            ga[lane] = df_add(ga[lane], df_mul(lam_wph, wyph));\n"
        "            // Save per-lane terms for 3x3 Nbb & gb reduction on lane 0\n"
        "            WH0[lane] = wh0; WH0[m + lane] = wh1; WH0[2u * m + lane] = wh2;\n"
        "            rhs_a[lane] = wyp; a_hat[lane] = wyph;\n"
        "            vres[lane] = h0;\n"
        "            Saa[lane] = h1; Saa[m + lane] = h2;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lane == 0u) {\n"
        "            for (uint r = 0u; r < m; r++) {\n"
        "                df2 rh0 = vres[r], rh1 = Saa[r], rh2 = Saa[m + r];\n"
        "                df2 rwh0 = WH0[r], rwh1 = WH0[m + r], rwh2 = WH0[2u * m + r];\n"
        "                df2 t00 = df_mul(rh0, rwh0), t01 = df_mul(rh0, rwh1), t02 = df_mul(rh0, rwh2);\n"
        "                df2 t11 = df_mul(rh1, rwh1), t12 = df_mul(rh1, rwh2), t22 = df_mul(rh2, rwh2);\n"
        "                Nbb[0] = df_add(Nbb[0], df_mul(w_both, t00));\n"
        "                Nbb[1] = df_add(Nbb[1], df_mul(w_both, t01));\n"
        "                Nbb[2] = df_add(Nbb[2], df_mul(w_both, t02));\n"
        "                Nbb[4] = df_add(Nbb[4], df_mul(w_both, t11));\n"
        "                Nbb[5] = df_add(Nbb[5], df_mul(w_both, t12));\n"
        "                Nbb[8] = df_add(Nbb[8], df_mul(w_both, t22));\n"
        "                df2 rb = df_add(df_mul(wp_s, rhs_a[r]), df_mul(wph_s, a_hat[r]));\n"
        "                gb[0] = df_add(gb[0], df_mul(rh0, rb));\n"
        "                gb[1] = df_add(gb[1], df_mul(rh1, rb));\n"
        "                gb[2] = df_add(gb[2], df_mul(rh2, rb));\n"
        "                if (ep == 0u) {\n"
        "                    Nbb_c[0] = df_add(Nbb_c[0], df_mul(wp_s, t00));\n"
        "                    Nbb_c[1] = df_add(Nbb_c[1], df_mul(wp_s, t01));\n"
        "                    Nbb_c[2] = df_add(Nbb_c[2], df_mul(wp_s, t02));\n"
        "                    Nbb_c[4] = df_add(Nbb_c[4], df_mul(wp_s, t11));\n"
        "                    Nbb_c[5] = df_add(Nbb_c[5], df_mul(wp_s, t12));\n"
        "                    Nbb_c[8] = df_add(Nbb_c[8], df_mul(wp_s, t22));\n"
        "                    df2 rbc = df_mul(wp_s, rhs_a[r]);\n"
        "                    gb_c[0] = df_add(gb_c[0], df_mul(rh0, rbc));\n"
        "                    gb_c[1] = df_add(gb_c[1], df_mul(rh1, rbc));\n"
        "                    gb_c[2] = df_add(gb_c[2], df_mul(rh2, rbc));\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // Invert 3x3 Nbb and Nbb_c on lane 0\n"
        "    if (lane == 0u) {\n"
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
        "        if (lane == 0u) set_st(st, ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // Mba = Nbb_inv * Nba (3 x m) and rhs_a = ga - Nba^T * b0_v\n"
        "    if (lane < m) {\n"
        "        df2 n0 = Nba[lane], n1 = Nba[m + lane], n2 = Nba[2u * m + lane];\n"
        "        for (uint r = 0u; r < 3u; r++) {\n"
        "            Mba[r * m + lane] = df_add(df_add(df_mul(Nbb_inv[r * 3u + 0u], n0),\n"
        "                                              df_mul(Nbb_inv[r * 3u + 1u], n1)),\n"
        "                                       df_mul(Nbb_inv[r * 3u + 2u], n2));\n"
        "        }\n"
        "        df2 bt = df_add(df_add(df_mul(n0, b0_v[0]), df_mul(n1, b0_v[1])),\n"
        "                        df_mul(n2, b0_v[2]));\n"
        "        rhs_a[lane] = df_sub(ga[lane], bt);\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Assemble Schur complement Saa = c_aa * Wdd - Nba^T * Mba (m x m)\n"
        "    df2 c_aa = df_mul(df_mul_f(df_mul(lam, lam), float(E)), wph_s);\n"
        "    uint mm = m * m;\n"
        "    for (uint idx = lane; idx < mm; idx += 32u) {\n"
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
        "        if (lane == 0u) {\n"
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
        "            if (lane == 0u) set_st(st, ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        df2 ljj = Saa[j * m + j];\n"
        "        if (lane > j && lane < m) {\n"
        "            df2 s = Saa[lane * m + j];\n"
        "            for (uint k = 0u; k < j; k++) {\n"
        "                s = df_sub(s, df_mul(Saa[lane * m + k], Saa[j * m + k]));\n"
        "            }\n"
        "            Saa[lane * m + j] = df_div(s, ljj);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // Forward/back solve L * L^T * a_hat = rhs_a on lane 0\n"
        "    if (lane == 0u) {\n"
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
        "    // Compute Q_a = Saa^{-1} in parallel across lanes if requested or internal LAMBDA\n"
        "    if (p.has_qa_out != 0u || p.has_afix_in == 0u) {\n"
        "        if (lane < m) {\n"
        "            df2 col[MMAX];\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                df2 s = (i == lane) ? df_make(1.0f) : df_make(0.0f);\n"
        "                for (uint k = 0u; k < i; k++) s = df_sub(s, df_mul(Saa[i * m + k], col[k]));\n"
        "                col[i] = df_div(s, Saa[i * m + i]);\n"
        "            }\n"
        "            for (int i = int(m) - 1; i >= 0; i--) {\n"
        "                df2 s = col[i];\n"
        "                for (uint k = uint(i) + 1u; k < m; k++) {\n"
        "                    s = df_sub(s, df_mul(Saa[k * m + uint(i)], col[k]));\n"
        "                }\n"
        "                col[i] = df_div(s, Saa[uint(i) * m + uint(i)]);\n"
        "            }\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float qv = col[i].hi + col[i].lo;\n"
        "                if (p.has_qa_out != 0u) q_a_out[ulong(b) * mm + i * m + lane] = qv;\n"
        "                if (p.has_afix_in == 0u) tmp_qa[ulong(tgid) * mm + i * m + lane] = qv;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Float baseline b_hat = b0_v - Mba * a_hat, and fixed baseline if a_fix_in != NULL\n"
        "    if (lane < 3u) {\n"
        "        df2 bh = b0_v[lane];\n"
        "        for (uint c = 0u; c < m; c++) bh = df_sub(bh, df_mul(Mba[lane * m + c], a_hat[c]));\n"
        "        b_flt_out[ulong(b) * 3u + lane] = bh.hi + bh.lo;\n"
        "        if (p.has_afix_in != 0u) {\n"
        "            df2 bf = bh;\n"
        "            for (uint c = 0u; c < m; c++) {\n"
        "                df2 af_c = df_make(float(a_fix_in[ulong(b) * m + c]));\n"
        "                bf = df_add(bf, df_mul(Mba[lane * m + c], df_sub(a_hat[c], af_c)));\n"
        "            }\n"
        "            b_fix_out[ulong(b) * 3u + lane] = bf.hi + bf.lo;\n"
        "        }\n"
        "    }\n"
        "    if (lane < m) {\n"
        "        float ahf = a_hat[lane].hi + a_hat[lane].lo;\n"
        "        if (p.has_aflt_out != 0u) a_flt_out[ulong(b) * m + lane] = ahf;\n"
        "        if (p.has_afix_in != 0u) {\n"
        "            if (p.has_afix_out != 0u) {\n"
        "                a_fix_out[ulong(b) * m + lane] = a_fix_in[ulong(b) * m + lane];\n"
        "            }\n"
        "        } else {\n"
        "            tmp_af[ulong(tgid) * m + lane] = ahf;\n"
        "            for (uint r = 0u; r < 3u; r++) {\n"
        "                tmp_mba[ulong(tgid) * 3u * m + r * m + lane] =\n"
        "                    Mba[r * m + lane].hi + Mba[r * m + lane].lo;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // RAIM on epoch-0 double-difference code observations\n"
        "    if (lane == 0u) {\n"
        "        df2 bp[3];\n"
        "        for (int r = 0; r < 3; r++) {\n"
        "            bp[r] = df_add(df_add(df_mul(P_code[r * 3 + 0], gb_c[0]),\n"
        "                                  df_mul(P_code[r * 3 + 1], gb_c[1])),\n"
        "                           df_mul(P_code[r * 3 + 2], gb_c[2]));\n"
        "        }\n"
        "        for (uint k = 0u; k < m; k++) {\n"
        "            df2 pred = df_add(df_add(df_mul(H0[k], bp[0]),\n"
        "                                     df_mul(H0[m + k], bp[1])),\n"
        "                              df_mul(H0[2u * m + k], bp[2]));\n"
        "            vres[k] = df_sub(yp0[k], pred);\n"
        "        }\n"
        "        // Exact rank-1 Wv = wp_s * Wdd * vres, and WH0 = wp_s * Wdd * H0\n"
        "        df2 sv = df_make(0.0f), sh0 = df_make(0.0f), sh1 = df_make(0.0f), sh2 = df_make(0.0f);\n"
        "        for (uint c = 0u; c < m; c++) {\n"
        "            df2 wc = wi[c + 1u];\n"
        "            sv = df_add(sv, df_mul(wc, vres[c]));\n"
        "            sh0 = df_add(sh0, df_mul(wc, H0[c]));\n"
        "            sh1 = df_add(sh1, df_mul(wc, H0[m + c]));\n"
        "            sh2 = df_add(sh2, df_mul(wc, H0[2u * m + c]));\n"
        "        }\n"
        "        sv = df_mul(sv, inv_wsum); sh0 = df_mul(sh0, inv_wsum);\n"
        "        sh1 = df_mul(sh1, inv_wsum); sh2 = df_mul(sh2, inv_wsum);\n"
        "\n"
        "        float R_enu[9] = {1,0,0, 0,1,0, 0,0,1};\n"
        "        if (p.has_base != 0u) {\n"
        "            device const float *be = base_e + ulong(b) * 3u;\n"
        "            float lat, lon, h;\n"
        "            ecef_to_geodetic_df2(df_make(be[0]), df_make(be[1]), df_make(be[2]), lat, lon, h);\n"
        "            enu_rot_f(lat, lon, R_enu);\n"
        "        }\n"
        "        df2 chi2 = df_make(0.0f);\n"
        "        float max_w = 0.0f; uint max_wi = 0u;\n"
        "        float max_hs = 0.0f, max_vs = 0.0f;\n"
        "        for (uint k = 0u; k < m; k++) {\n"
        "            df2 wk = wi[k + 1u];\n"
        "            df2 wvk = df_mul(wp_s, df_mul(wk, df_sub(vres[k], sv)));\n"
        "            chi2 = df_add(chi2, df_mul(vres[k], wvk));\n"
        "            df2 a0 = df_mul(wp_s, df_mul(wk, df_sub(H0[k], sh0)));\n"
        "            df2 a1 = df_mul(wp_s, df_mul(wk, df_sub(H0[m + k], sh1)));\n"
        "            df2 a2 = df_mul(wp_s, df_mul(wk, df_sub(H0[2u * m + k], sh2)));\n"
        "            df2 Kk[3];\n"
        "            for (int r = 0; r < 3; r++) {\n"
        "                Kk[r] = df_add(df_add(df_mul(P_code[r * 3 + 0], a0),\n"
        "                                      df_mul(P_code[r * 3 + 1], a1)),\n"
        "                               df_mul(P_code[r * 3 + 2], a2));\n"
        "            }\n"
        "            df2 quad = df_add(df_add(df_mul(a0, Kk[0]), df_mul(a1, Kk[1])),\n"
        "                              df_mul(a2, Kk[2]));\n"
        "            df2 wdd_kk = df_sub(wk, df_mul(df_mul(wk, wk), inv_wsum));\n"
        "            df2 wp_kk = df_mul(wp_s, wdd_kk);\n"
        "            df2 mkk = df_sub(wp_kk, quad);\n"
        "            float wk_stat = 0.0f;\n"
        "            if (mkk.hi > 1e-12f * wp_kk.hi) {\n"
        "                float smkk = sqrt(mkk.hi + mkk.lo);\n"
        "                wk_stat = fabs(wvk.hi + wvk.lo) / smkk;\n"
        "                float k0 = Kk[0].hi + Kk[0].lo, k1 = Kk[1].hi + Kk[1].lo, k2 = Kk[2].hi + Kk[2].lo;\n"
        "                float ke = R_enu[0] * k0 + R_enu[1] * k1 + R_enu[2] * k2;\n"
        "                float kn = R_enu[3] * k0 + R_enu[4] * k1 + R_enu[5] * k2;\n"
        "                float ku = R_enu[6] * k0 + R_enu[7] * k1 + R_enu[8] * k2;\n"
        "                float hs = hypot2_safe(ke, kn) / smkk;\n"
        "                float vs = fabs(ku) / smkk;\n"
        "                if (hs > max_hs) max_hs = hs;\n"
        "                if (vs > max_vs) max_vs = vs;\n"
        "            }\n"
        "            if (p.has_wtest != 0u) wtest_out[ulong(b) * m + k] = wk_stat;\n"
        "            if (wk_stat > max_w) { max_w = wk_stat; max_wi = k; }\n"
        "        }\n"
        "        float c2f = chi2.hi + chi2.lo;\n"
        "        if (c2f < 0.0f) c2f = 0.0f;\n"
        "        uint fid = (c2f > p.chi2_th) ? max_wi : NO_FAULT;\n"
        "        if (fid != NO_FAULT) add_aux(st, 1u);\n"
        "        device float *ro = raim_out + ulong(b) * 4u;\n"
        "        ro[0] = c2f; ro[1] = max_w; ro[2] = max_hs * p.pbias; ro[3] = max_vs * p.pbias;\n"
        "        if (p.has_fidx != 0u) fidx_out[b] = fid;\n"
        "    }\n"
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
        "                        uint lane [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup GnRtkTg<16u> tg;\n"
        "    gn_rtk_sg_impl<16u>(los_all, dd_code, dd_phase, sat_var, base_e, a_fix_in,\n"
        "                        b_flt_out, b_fix_out, a_flt_out, a_fix_out, q_a_out,\n"
        "                        raim_out, fidx_out, wtest_out, tmp_af, tmp_qa, tmp_mba,\n"
        "                        st, p, tg, tgid, lane);\n"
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
        "                        uint lane [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup GnRtkTg<32u> tg;\n"
        "    gn_rtk_sg_impl<32u>(los_all, dd_code, dd_phase, sat_var, base_e, a_fix_in,\n"
        "                        b_flt_out, b_fix_out, a_flt_out, a_fix_out, q_a_out,\n"
        "                        raim_out, fidx_out, wtest_out, tmp_af, tmp_qa, tmp_mba,\n"
        "                        st, p, tg, tgid, lane);\n"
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
    K_LAM_DECORR_16,
    K_LAM_DECORR_32,
    K_LAM_SEARCH_16,
    K_LAM_SEARCH_32,
    K_RTK_VAL,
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
    "gn_pvt_solve",      "gn_lam_val",          "gn_lam_decorr_16",
    "gn_lam_decorr_32",  "gn_lam_search_16",    "gn_lam_search_32",
    "gn_rtk_val",        "gn_rtk_sg16",         "gn_rtk_sg32",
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
    } else if (tr->calls == 1u) {
        *is_probe_out = 2;
        f = 1.0;
    } else if (tr->calls == 2u && tr->gpu_alone_ns > 0.0 &&
               tr->gpu_alone_ns < 1000000.0 &&
               tr->cpu_rate >= 0.35 * tr->gpu_rate && f < 0.70) {
        *is_probe_out = 2;
        f = 0.0;
    } else if (tr->calls < GN_HETERO_CAL_CALLS + 1u) {
        *is_probe_out = 1;
        *force_int_out = 1;
        if (f <= 0.0 || f >= 1.0) f = init_frac;
    } else if (tr->recal != 0u) {
        *is_probe_out = 1;
        *force_int_out = 1;
        if (f <= 0.0) f = GN_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = init_frac;
    } else if (tr->calls == GN_HETERO_ALONE_TICK && f >= 0.30) {
        *is_probe_out = 2;
        f = 1.0;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_gnss *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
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
            tr->gpu_rate = tr->gpu_rate <= 0.0
                               ? r
                               : (1.0 - GN_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     GN_HETERO_RATE_ALPHA * r;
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
                               : (1.0 - GN_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     GN_HETERO_RATE_ALPHA * r;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    if (!(g_ns > 0.0 && c_ns > 0.0)) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    double oh = (double)GN_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns > oh ? (g_ns - 0.5 * oh) : g_ns;
        double gr = (double)g_items / eff_g;
        if (tr->calls <= GN_HETERO_CAL_CALLS || tr->gpu_rate <= 0.0 ||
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
        if (tr->gpu_alone_ns > 0.0 && nf >= 0.70 &&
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
        gn_gpu_cache *cache = get_gn_gpu_cache(dev, message, message_size);
        if (cache == NULL) return BM_ERR_METAL;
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
        ctx->cache = cache;
        ctx->pool = pool;
        ctx->mode = mode;
        ctx->split_override = 0.0f;
        pthread_mutex_init(&ctx->cal_lock, NULL);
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
                            int want_gpu_ts, double *gpu_ns_out)
{
    const uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sc.doneSig) {
        if (bm_cpu_now_ns() - t0 > GN_GPU_SPIN_TIMEOUT_NS) {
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
    const uint32_t n_sat = s1 - s0;
    const uint32_t D = params->n_doppler, N = params->n_samples,
                   K = params->n_epochs;
    const int is_pow2 = (N & (N - 1u)) == 0u;
    const int fast_sram = is_pow2 && (N <= 8192u);
    const uint32_t M = is_pow2 ? N : next_pow2_u32(2u * N - 1u);
    const float code_rate =
        params->code_rate_hz == 0.0f ? 1.023e6f : params->code_rate_hz;
    uint32_t excl = params->excl_samples;
    if (excl == 0u) {
        double spc = ceil((double)params->fs_hz / (double)code_rate);
        excl = (spc < 1.0) ? 1u : (uint32_t)spc;
        if (excl >= N / 2u) excl = N / 2u - 1u;
    }

    // Validate PSO limits BEFORE opening encoder
    const gn_gpu_cache *c = ctx->cache;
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
            key = gn_shape_key(GNOP_ACQ, params->n_prn, params->n_doppler,
                               params->n_samples, params->n_epochs);
            uint64_t step = cacheline_step_u64(sizeof(float));
            if (corr_grid_out.buf != NULL) {
                step = lcm_u64(step,
                               cacheline_step_u64((uint64_t)params->n_doppler *
                                                  params->n_samples *
                                                  sizeof(float)));
            }
            double frac = hetero_choose_frac(ctx, GNOP_ACQ, key, init_f,
                                             &is_probe, &force_int);
            g_n = choose_aligned_split(params->n_prn, frac, step, force_int);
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
        if (g_n > 0u) {
            bm_status wst = wait_cb_sc(cb, sc, info != NULL, &gpu_ts_ns);
            g_ns = (double)(bm_cpu_now_ns() - g0);
            memcpy(&gstat, sc->_sh[SH_STAT].contents, sizeof gstat);
            [ctx->pool recycle:sc];
            gst = wst != BM_OK ? wst : flags_to_status(gstat.status_flags);
        }
        bm_status final_st = merge_err(gst, cst);
        if (final_st != BM_OK) return final_st;

        if (eff == BM_GNSS_HETERO) {
            double wall_ns = (double)(bm_cpu_now_ns() - wall0);
            hetero_record(ctx, GNOP_ACQ, key, g_n, params->n_prn - g_n, g_ns,
                          c_ns, wall_ns, init_f);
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
    const gn_gpu_cache *c = ctx->cache;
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
        double init_f = 0.85;
        int is_probe = 0, force_int = 0;
        if (eff == BM_GNSS_HETERO) {
            key = gn_shape_key(GNOP_TRACK, params->n_chan, params->n_epochs,
                               params->n_samples, params->flags);
            uint64_t step = cacheline_step_u64((uint64_t)params->n_epochs * 6u *
                                               sizeof(float));
            if (disc_out.buf != NULL) {
                step = lcm_u64(step,
                               cacheline_step_u64((uint64_t)params->n_epochs *
                                                  2u * sizeof(float)));
            }
            if (final_state_out.buf != NULL) {
                step = lcm_u64(step,
                               cacheline_step_u64(BM_GNSS_TRACK_STATE_STRIDE *
                                                  sizeof(float)));
            }
            double frac = hetero_choose_frac(ctx, GNOP_TRACK, key, init_f,
                                             &is_probe, &force_int);
            g_n = choose_aligned_split(params->n_chan, frac, step, force_int);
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
        if (g_n > 0u) {
            bm_status wst = wait_cb_sc(cb, sc, info != NULL, &gpu_ts_ns);
            g_ns = (double)(bm_cpu_now_ns() - g0);
            memcpy(&gstat, sc->_sh[SH_STAT].contents, sizeof gstat);
            [ctx->pool recycle:sc];
            gst = wst != BM_OK ? wst : flags_to_status(gstat.status_flags);
        }
        bm_status final_st = merge_err(gst, cst);
        if (final_st != BM_OK) return final_st;

        if (eff == BM_GNSS_HETERO) {
            double wall_ns = (double)(bm_cpu_now_ns() - wall0);
            hetero_record(ctx, GNOP_TRACK, key, g_n, params->n_chan - g_n, g_ns,
                          c_ns, wall_ns, init_f);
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
    const gn_gpu_cache *c = ctx->cache;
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
        double init_f = 0.80;
        int is_probe = 0, force_int = 0;
        if (eff == BM_GNSS_HETERO) {
            key = gn_shape_key(GNOP_EPHEM, params->batch, params->n_sat,
                               params->flags, 0ull);
            uint64_t step = cacheline_step_u64((uint64_t)params->n_sat * 3u *
                                               sizeof(float));
            step = lcm_u64(step, cacheline_step_u64((uint64_t)params->n_sat *
                                                    sizeof(float)));
            step = lcm_u64(step, cacheline_step_u64((uint64_t)params->n_sat *
                                                    2u * sizeof(float)));
            double frac = hetero_choose_frac(ctx, GNOP_EPHEM, key, init_f,
                                             &is_probe, &force_int);
            g_n = choose_aligned_split(params->batch, frac, step, force_int);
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
        if (g_n > 0u) {
            bm_status wst = wait_cb_sc(cb, sc, info != NULL, &gpu_ts_ns);
            g_ns = (double)(bm_cpu_now_ns() - g0);
            memcpy(&gstat, sc->_sh[SH_STAT].contents, sizeof gstat);
            [ctx->pool recycle:sc];
            gst = wst != BM_OK ? wst : flags_to_status(gstat.status_flags);
        }
        bm_status final_st = merge_err(gst, cst);
        if (final_st != BM_OK) return final_st;

        if (eff == BM_GNSS_HETERO) {
            double wall_ns = (double)(bm_cpu_now_ns() - wall0);
            hetero_record(ctx, GNOP_EPHEM, key, g_n, params->batch - g_n, g_ns,
                          c_ns, wall_ns, init_f);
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
    const gn_gpu_cache *c = ctx->cache;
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
            key = gn_shape_key(GNOP_PVT, params->batch, params->n_sat,
                               (uint64_t)params->loss,
                               vel_out.buf != NULL ? 1ull : 0ull);
            uint64_t step = cacheline_step_u64(4u * sizeof(float));
            if (geodetic_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64(3u * sizeof(float)));
            }
            if (dop_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64(5u * sizeof(float)));
            }
            if (residual_out.buf != NULL) {
                step = lcm_u64(
                    step,
                    cacheline_step_u64((uint64_t)params->n_sat * sizeof(float)));
            }
            double frac = hetero_choose_frac(ctx, GNOP_PVT, key, init_f,
                                             &is_probe, &force_int);
            g_n = choose_aligned_split(params->batch, frac, step, force_int);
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
        if (g_n > 0u) {
            bm_status wst = wait_cb_sc(cb, sc, info != NULL, &gpu_ts_ns);
            g_ns = (double)(bm_cpu_now_ns() - g0);
            memcpy(&gstat, sc->_sh[SH_STAT].contents, sizeof gstat);
            [ctx->pool recycle:sc];
            gst = wst != BM_OK ? wst : flags_to_status(gstat.status_flags);
        }
        bm_status final_st = merge_err(gst, cst);
        if (final_st != BM_OK) return final_st;

        if (eff == BM_GNSS_HETERO) {
            double wall_ns = (double)(bm_cpu_now_ns() - wall0);
            hetero_record(ctx, GNOP_PVT, key, g_n, params->batch - g_n, g_ns,
                          c_ns, wall_ns, init_f);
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
    const gn_gpu_cache *c = ctx->cache;
    const uint32_t n = params->n_amb, n_b = b1 - b0;
    const int k_dec = (n <= 16u) ? K_LAM_DECORR_16 : K_LAM_DECORR_32;
    const int k_sea = (n <= 16u) ? K_LAM_SEARCH_16 : K_LAM_SEARCH_32;
    if (!pso_fits(c, K_LAM_VAL, 256u) || !pso_fits_sg32(c, k_dec, 32u) ||
        !pso_fits(c, k_sea, 128u) || !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    const size_t rec_words = 3u * (size_t)n * n + 4u * (size_t)n;
    gn_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(GnStatHost);
    need.priv[SC_DUMMY] = 64u;
    need.priv[SC_0] = (size_t)n_b * rec_words * sizeof(uint32_t);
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

    [enc setComputePipelineState:c->pso[k_dec]];
    [enc setBuffer:baf offset:a_float.off atIndex:0];
    [enc setBuffer:bqa offset:q_a.off atIndex:1];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:2];
    [enc setBuffer:bz
            offset:z_mat_out.buf != NULL ? z_mat_out.off : 0u
           atIndex:3];
    [enc setBuffer:bc
            offset:cond_out.buf != NULL ? cond_out.off : 0u
           atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc setBytes:&gp length:sizeof(gp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(n_b, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[k_sea]];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
    [enc setBuffer:bab offset:a_best_out.off atIndex:1];
    [enc setBuffer:bas
            offset:a_second_out.buf != NULL ? a_second_out.off : 0u
           atIndex:2];
    [enc setBuffer:bd offset:dist_out.off atIndex:3];
    [enc setBuffer:br
            offset:ratio_out.buf != NULL ? ratio_out.off : 0u
           atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc setBytes:&gp length:sizeof(gp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_b, 128u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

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
        double init_f = 0.80;
        int is_probe = 0, force_int = 0;
        if (eff == BM_GNSS_HETERO) {
            key = gn_shape_key(GNOP_LAM, params->batch, params->n_amb,
                               params->max_nodes, 0ull);
            uint64_t n = params->n_amb;
            uint64_t step = cacheline_step_u64(n * sizeof(int32_t));
            step = lcm_u64(step, cacheline_step_u64(2u * sizeof(float)));
            if (ratio_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64(sizeof(float)));
            }
            if (z_mat_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64(n * n * sizeof(int32_t)));
            }
            double frac = hetero_choose_frac(ctx, GNOP_LAM, key, init_f,
                                             &is_probe, &force_int);
            g_n = choose_aligned_split(params->batch, frac, step, force_int);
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
        if (g_n > 0u) {
            bm_status wst = wait_cb_sc(cb, sc, info != NULL, &gpu_ts_ns);
            g_ns = (double)(bm_cpu_now_ns() - g0);
            memcpy(&gstat, sc->_sh[SH_STAT].contents, sizeof gstat);
            [ctx->pool recycle:sc];
            gst = wst != BM_OK ? wst : flags_to_status(gstat.status_flags);
        }
        bm_status final_st = merge_err(gst, cst);
        if (final_st != BM_OK) return final_st;

        if (eff == BM_GNSS_HETERO) {
            double wall_ns = (double)(bm_cpu_now_ns() - wall0);
            hetero_record(ctx, GNOP_LAM, key, g_n, params->batch - g_n, g_ns,
                          c_ns, wall_ns, init_f);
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
    const gn_gpu_cache *c = ctx->cache;
    const uint32_t S = params->n_sat, m = S - 1u, n_b = b1 - b0;
    const int k_rtk = (m <= 16u) ? K_RTK_SG16 : K_RTK_SG32;
    const int k_dec = (m <= 16u) ? K_LAM_DECORR_16 : K_LAM_DECORR_32;
    const int k_sea = (m <= 16u) ? K_LAM_SEARCH_16 : K_LAM_SEARCH_32;
    const int need_lam = (a_fixed_in.buf == NULL);

    if (!pso_fits(c, K_RTK_VAL, 256u) || !pso_fits_sg32(c, k_rtk, 32u) ||
        !pso_fits(c, K_SUMMARY_F32, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (need_lam && (!pso_fits_sg32(c, k_dec, 32u) ||
                     !pso_fits(c, k_sea, 128u) ||
                     !pso_fits(c, K_RTK_FIX_UPD, 128u))) {
        return BM_ERR_UNSUPPORTED;
    }

    gn_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(GnStatHost);
    need.priv[SC_DUMMY] = 64u;
    if (need_lam) {
        const size_t rec_w = 3u * (size_t)m * m + 4u * (size_t)m;
        need.priv[SC_0] = (size_t)n_b * m * sizeof(float);       // tmp_af
        need.priv[SC_1] = (size_t)n_b * m * m * sizeof(float);   // tmp_qa
        need.priv[SC_2] = (size_t)n_b * 3u * m * sizeof(float);  // tmp_mba
        need.priv[SC_3] = (size_t)n_b * m * sizeof(int32_t);     // tmp_afix
        need.priv[SC_4] = (size_t)n_b * rec_w * sizeof(uint32_t); // lam work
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

        [enc setComputePipelineState:c->pso[k_dec]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:2];
        [enc setBuffer:dum offset:0u atIndex:3];
        [enc setBuffer:dum offset:0u atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&lp length:sizeof(lp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_b, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

        [enc setComputePipelineState:c->pso[k_sea]];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:1];
        [enc setBuffer:dum offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:3];
        [enc setBuffer:dum offset:0u atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&lp length:sizeof(lp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n_b, 128u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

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
        double init_f = 0.80;
        int is_probe = 0, force_int = 0;
        if (eff == BM_GNSS_HETERO) {
            key = gn_shape_key(GNOP_RTK, params->batch, params->n_sat,
                               params->n_epochs,
                               a_fixed_in.buf != NULL ? 1ull : 0ull);
            uint64_t m = params->n_sat - 1u;
            uint64_t step = cacheline_step_u64(3u * sizeof(float));
            step = lcm_u64(step, cacheline_step_u64(4u * sizeof(float)));
            if (a_float_out.buf != NULL || a_fixed_out.buf != NULL ||
                w_test_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64(m * sizeof(float)));
            }
            if (q_a_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64(m * m * sizeof(float)));
            }
            if (fault_idx_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64(sizeof(uint32_t)));
            }
            double frac = hetero_choose_frac(ctx, GNOP_RTK, key, init_f,
                                             &is_probe, &force_int);
            g_n = choose_aligned_split(params->batch, frac, step, force_int);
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
        if (g_n > 0u) {
            bm_status wst = wait_cb_sc(cb, sc, info != NULL, &gpu_ts_ns);
            g_ns = (double)(bm_cpu_now_ns() - g0);
            memcpy(&gstat, sc->_sh[SH_STAT].contents, sizeof gstat);
            [ctx->pool recycle:sc];
            gst = wst != BM_OK ? wst : flags_to_status(gstat.status_flags);
        }
        bm_status final_st = merge_err(gst, cst);
        if (final_st != BM_OK) return final_st;

        if (eff == BM_GNSS_HETERO) {
            double wall_ns = (double)(bm_cpu_now_ns() - wall0);
            hetero_record(ctx, GNOP_RTK, key, g_n, params->batch - g_n, g_ns,
                          c_ns, wall_ns, init_f);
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
