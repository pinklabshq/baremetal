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

#include <baremetal/timing.h>
#include <baremetal/ts.h>

#define TS_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range helpers from src/cpu_ts.c
TS_HIDDEN uint32_t bm_ts_pcores(void);
TS_HIDDEN bm_status bm_ts_cpu_mp_range(
    const float *series_a, const float *series_b, float *profile_out,
    uint32_t *index_out, float *left_profile_out, float *right_profile_out,
    const bm_ts_mp_params *params, uint32_t b0, uint32_t b1,
    double *motif_min_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out);
TS_HIDDEN bm_status bm_ts_cpu_pelt_range(
    const float *series, uint32_t *cp_out, uint32_t *n_cp_out, float *cost_out,
    const bm_ts_pelt_params *params, uint32_t b0, uint32_t b1,
    double *tot_cost_out, uint64_t *tot_cps_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out);
TS_HIDDEN bm_status bm_ts_cpu_ls_range(
    const float *times, const float *values, const float *weights,
    const float *freqs, float *power_out, float *peak_freq_out,
    float *peak_power_out, float *fap_out, const bm_ts_ls_params *params,
    uint32_t b0, uint32_t b1, double *sum_peak_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out);
TS_HIDDEN bm_status bm_ts_cpu_dmd_range(
    const float *snapshots, float *eig_re_out, float *eig_im_out,
    float *rate_re_out, float *rate_im_out, float *amp_out,
    float *forecast_out, float *recon_out, const bm_ts_dmd_params *params,
    uint32_t b0, uint32_t b1, double *max_rad_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out);
TS_HIDDEN bm_status bm_ts_cpu_ets_range(
    const float *series, const float *init_states, float *params_out,
    float *sse_out, float *aicc_out, float *forecast_out, float *var_out,
    float *resid_out, float *states_out, const bm_ts_ets_params *params,
    uint32_t b0, uint32_t b1, double *tot_sse_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out);
TS_HIDDEN bm_status bm_ts_cpu_acf_stl_range(
    const float *series_x, const float *series_y, float *acf_out,
    float *pacf_out, float *ccf_out, float *trend_out, float *seasonal_out,
    float *remainder_out, const bm_ts_acf_stl_params *params, uint32_t b0,
    uint32_t b1, double *lag1_sum_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out);

#define TS_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define TS_POOL_KEEP 8u
#define TS_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define TS_TG 256u
#define TS_SUM_BYTES ((size_t)BM_TS_SUMMARY_WORDS * sizeof(uint32_t))
#define TS_ST_NONFINITE 1u
#define TS_ST_RANGE 2u

#define TS_HETERO_CAL_CALLS 3u
#define TS_HETERO_WINDOW 64u
#define TS_HETERO_ALONE_TICK 32u
#define TS_HETERO_MIN_FRAC 0.05
#define TS_HETERO_MAX_FRAC 0.97
#define TS_HETERO_HYSTERESIS 0.02
#define TS_HETERO_RATE_ALPHA 0.50
#define TS_HETERO_SNAP_RATIO 1.25
#define TS_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_ts_mode m)
{
    return m >= BM_TS_AUTO && m <= BM_TS_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

// Device match, 4-byte offset alignment, buffer bounds, and 32-bit offset guard.
static inline int check_range(id<MTLDevice> dev, id<MTLBuffer> buf, size_t off,
                              size_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct ts_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} ts_mtl_range;

static inline int mtl_ranges_overlap(ts_mtl_range a, ts_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const ts_mtl_range *outs, size_t n_outs,
                              const ts_mtl_range *ins, size_t n_ins)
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
    if (x <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < x && p <= (1u << 30)) p <<= 1u;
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
    if ((f & TS_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & TS_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

// Shared host/device structs (layout-verified via _Static_assert)
typedef struct TsSsq {
    float sc;
    float ss;
} TsSsq;

typedef struct TsStatHost {
    uint32_t status_flags;
    uint32_t count;
    float total;
    float aux;
    TsSsq ssq;
    float peak;
    float extra;
} TsStatHost;

_Static_assert(sizeof(TsSsq) == 8u, "TsSsq layout");
_Static_assert(sizeof(TsStatHost) == 32u, "TsStatHost layout");

typedef struct TsMpP {
    uint32_t b_start, b_end, na, nb;
    uint32_t la, lb, m, excl;
    uint32_t self_join, has_left, has_right, has_sum;
    uint32_t tile_i, n_tiles_i, n_strips_d, pad0;
} TsMpP;

typedef struct TsPeltP {
    uint32_t b_start, b_end, len, cost;
    uint32_t min_seg, max_cps, has_cp, has_cost;
    float penalty, vfloor;
    uint32_t has_sum, pad0;
} TsPeltP;

typedef struct TsLsP {
    uint32_t b_start, b_end, len, n_freqs;
    uint32_t norm, algo, oversample, shared_t;
    uint32_t has_w, has_pf, has_pp, has_fap;
    uint32_t m_fft, has_sum, pad0, pad1;
} TsLsP;

typedef struct TsDmdP {
    uint32_t b_start, b_end, dim, len;
    uint32_t rank, horizon, mode, delay_l;
    uint32_t de, k_cols, m_cols, p_dim;
    float dt, sv_tol;
    uint32_t has_rr, has_ri;
    uint32_t has_amp, has_fc, has_rc, has_sum;
} TsDmdP;

typedef struct TsEtsP {
    uint32_t b_start, b_end, len, horizon;
    uint32_t season_len, model, optimize, grid_size;
    uint32_t nm_iters, has_init, has_hp, has_aicc;
    uint32_t has_fc, has_var, has_res, has_st;
    float alpha, beta, gamma, phi;
    uint32_t has_sum, pad0, pad1, pad2;
} TsEtsP;

typedef struct TsAcfStlP {
    uint32_t b_start, b_end, len, max_lag;
    uint32_t unbiased, period, t_win, s_win;
    uint32_t deg, n_in, n_out, has_y;
    uint32_t has_acf, has_pacf, has_ccf, has_tr;
    uint32_t has_se, has_re, has_sum, pad0;
} TsAcfStlP;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal Shading Language Source (MTLMathModeSafe)
// Part 1: Double-Float Library, Common Helpers, Op 1 (STOMP MP), Op 2 (PELT)
// ---------------------------------------------------------------------------

static NSString *ts_metal_source_part1(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint ST_NONFINITE = 1u;\n"
        "constant uint ST_RANGE = 2u;\n"
        "constant float PI_F = 3.14159265358979323846f;\n"
        "constant float TWO_PI_HI = 6.283185482025146484375f;\n"
        "constant float TWO_PI_LO = -1.7484555314695172e-7f;\n"
        "constant float INV_TWO_PI = 0.15915494309189533577f;\n"
        "\n"
        "struct TsSsq { float sc; float ss; };\n"
        "struct TsStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint count;\n"
        "    float total;\n"
        "    float aux;\n"
        "    TsSsq ssq;\n"
        "    float peak;\n"
        "    float extra;\n"
        "};\n"
        "struct TsMpP {\n"
        "    uint b_start, b_end, na, nb;\n"
        "    uint la, lb, m, excl;\n"
        "    uint self_join, has_left, has_right, has_sum;\n"
        "    uint tile_i, n_tiles_i, n_strips_d, pad0;\n"
        "};\n"
        "struct TsPeltP {\n"
        "    uint b_start, b_end, len, cost;\n"
        "    uint min_seg, max_cps, has_cp, has_cost;\n"
        "    float penalty, vfloor;\n"
        "    uint has_sum, pad0;\n"
        "};\n"
        "struct TsLsP {\n"
        "    uint b_start, b_end, len, n_freqs;\n"
        "    uint norm, algo, oversample, shared_t;\n"
        "    uint has_w, has_pf, has_pp, has_fap;\n"
        "    uint m_fft, has_sum, pad0, pad1;\n"
        "};\n"
        "struct TsDmdP {\n"
        "    uint b_start, b_end, dim, len;\n"
        "    uint rank, horizon, mode, delay_l;\n"
        "    uint de, k_cols, m_cols, p_dim;\n"
        "    float dt, sv_tol;\n"
        "    uint has_rr, has_ri;\n"
        "    uint has_amp, has_fc, has_rc, has_sum;\n"
        "};\n"
        "struct TsEtsP {\n"
        "    uint b_start, b_end, len, horizon;\n"
        "    uint season_len, model, optimize, grid_size;\n"
        "    uint nm_iters, has_init, has_hp, has_aicc;\n"
        "    uint has_fc, has_var, has_res, has_st;\n"
        "    float alpha, beta, gamma, phi;\n"
        "    uint has_sum, pad0, pad1, pad2;\n"
        "};\n"
        "struct TsAcfStlP {\n"
        "    uint b_start, b_end, len, max_lag;\n"
        "    uint unbiased, period, t_win, s_win;\n"
        "    uint deg, n_in, n_out, has_y;\n"
        "    uint has_acf, has_pacf, has_ccf, has_tr;\n"
        "    uint has_se, has_re, has_sum, pad0;\n"
        "};\n"
        "\n"
        "static inline void set_st(device TsStat *st, uint bits) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bits, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "static inline TsSsq ssq_add(TsSsq a, float x) {\n"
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
        "\n"
        "static inline TsSsq ssq_merge(TsSsq a, TsSsq b) {\n"
        "    if (b.sc == 0.0f || !isfinite(b.sc)) return a;\n"
        "    if (a.sc == 0.0f || !isfinite(a.sc)) return b;\n"
        "    if (b.sc > a.sc) {\n"
        "        float r = a.sc / b.sc;\n"
        "        return TsSsq{b.sc, fma(a.ss, r * r, b.ss)};\n"
        "    }\n"
        "    float r = b.sc / a.sc;\n"
        "    return TsSsq{a.sc, fma(b.ss, r * r, a.ss)};\n"
        "}\n"
        "\n"
        "static inline void write_summary_words(device uint *sum_out, uint sf,\n"
        "                                       float w0, float w1, float w2,\n"
        "                                       uint count, uint aux_u) {\n"
        "    float st_f = ((sf & ST_NONFINITE) != 0u) ? 1.0f\n"
        "                 : (((sf & ST_RANGE) != 0u) ? 2.0f : 0.0f);\n"
        "    sum_out[0] = as_type<uint>(sf == 0u ? w0 : 0.0f);\n"
        "    sum_out[1] = as_type<uint>(sf == 0u ? w1 : 0.0f);\n"
        "    sum_out[2] = as_type<uint>(sf == 0u ? w2 : 0.0f);\n"
        "    sum_out[3] = as_type<uint>(st_f);\n"
        "    sum_out[4] = (sf == 0u) ? count : 0u;\n"
        "    sum_out[5] = sf;\n"
        "    sum_out[6] = (sf == 0u) ? aux_u : 0u;\n"
        "    sum_out[7] = 0u;\n"
        "}\n"
        "\n"
        "// Double-float (hi, lo) arithmetic under MTLMathModeSafe\n"
        "static inline float2 df_make(float a) { return float2(a, 0.0f); }\n"
        "static inline float2 df_quick_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float e = b - (s - a);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float bb = s - a;\n"
        "    float e = (a - (s - bb)) + (b - bb);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 df_two_prod(float a, float b) {\n"
        "    float p = a * b;\n"
        "    float e = fma(a, b, -p);\n"
        "    return float2(p, e);\n"
        "}\n"
        "static inline float2 df_add(float2 a, float2 b) {\n"
        "    float2 s = df_two_sum(a.x, b.x);\n"
        "    float2 t = df_two_sum(a.y, b.y);\n"
        "    s.y += t.x;\n"
        "    s = df_quick_two_sum(s.x, s.y);\n"
        "    s.y += t.y;\n"
        "    return df_quick_two_sum(s.x, s.y);\n"
        "}\n"
        "static inline float2 df_sub(float2 a, float2 b) {\n"
        "    return df_add(a, float2(-b.x, -b.y));\n"
        "}\n"
        "static inline float2 df_mul(float2 a, float2 b) {\n"
        "    float2 p = df_two_prod(a.x, b.x);\n"
        "    p.y = fma(a.x, b.y, fma(a.y, b.x, p.y));\n"
        "    return df_quick_two_sum(p.x, p.y);\n"
        "}\n"
        "static inline float2 df_div(float2 a, float2 b) {\n"
        "    float q1 = a.x / b.x;\n"
        "    float2 r = df_sub(a, df_mul(b, df_make(q1)));\n"
        "    float q2 = r.x / b.x;\n"
        "    return df_quick_two_sum(q1, q2);\n"
        "}\n"
        "static inline bool df_lt(float2 a, float2 b) {\n"
        "    return (a.x < b.x) || (a.x == b.x && a.y < b.y);\n"
        "}\n"
        "static inline bool df_eq(float2 a, float2 b) {\n"
        "    return (a.x == b.x && a.y == b.y);\n"
        "}\n"
        "\n"
        "kernel void ts_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                        constant uint &count [[buffer(1)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    uint base = gid * 4u;\n"
        "    for (uint k = 0u; k < 4u && base + k < count; k++) buf[base + k] = 0u;\n"
        "}\n"
        "\n"
        "kernel void ts_fill_u64(device ulong *buf [[buffer(0)]],\n"
        "                        constant uint &count [[buffer(1)]],\n"
        "                        constant ulong &val [[buffer(2)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < count) buf[gid] = val;\n"
        "}\n"
        "\n"
        "// ---- Op 1: Exact Z-Normalized Matrix Profile (STOMP / SCAMP) ----\n"
        "static inline ulong mp_pack_key(float corr, uint idx) {\n"
        "    uint bits = as_type<uint>(corr);\n"
        "    uint ord = ((bits & 0x80000000u) != 0u) ? ~bits : (bits | 0x80000000u);\n"
        "    return (ulong(ord) << 32) | ulong(0xFFFFFFFFu - idx);\n"
        "}\n"
        "static inline uint mp_unpack_idx(ulong key) {\n"
        "    return 0xFFFFFFFFu - uint(key & 0xFFFFFFFFull);\n"
        "}\n"
        "\n"
        "// Per-series finiteness check, exact df2 mean, and power-of-two scale.\n"
        "// meta_out[b] = float4(gmean_hi, gmean_lo, scale, inv_scale)\n"
        "kernel void ts_mp_scale(device const float *x [[buffer(0)]],\n"
        "                        device float4 *meta_out [[buffer(1)]],\n"
        "                        device TsStat *st [[buffer(2)]],\n"
        "                        constant uint4 &dims [[buffer(3)]],\n"
        "                        uint b_rel [[threadgroup_position_in_grid]],\n"
        "                        uint tid [[thread_position_in_threadgroup]]) {\n"
        "    const uint b = dims.x + b_rel;\n"
        "    const uint n = dims.z;\n"
        "    if (b >= dims.y) return;\n"
        "    device const float *xb = x + (ulong)b * (ulong)n;\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    uint bad = 0u;\n"
        "    for (uint i = tid; i < n; i += 256u) {\n"
        "        float v = xb[i];\n"
        "        if (!isfinite(v)) bad = 1u;\n"
        "        else acc = df_add(acc, df_make(v));\n"
        "    }\n"
        "    threadgroup float2 sh_s[256];\n"
        "    threadgroup uint sh_bad[256];\n"
        "    sh_s[tid] = acc; sh_bad[tid] = bad;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_s[tid] = df_add(sh_s[tid], sh_s[tid + s]);\n"
        "            sh_bad[tid] |= sh_bad[tid + s];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (sh_bad[0] != 0u) {\n"
        "        if (tid == 0u) { set_st(st, ST_NONFINITE); meta_out[b_rel] = float4(0.0f); }\n"
        "        return;\n"
        "    }\n"
        "    float2 gmean = df_div(sh_s[0], df_make(float(n)));\n"
        "    float ma = 0.0f;\n"
        "    for (uint i = tid; i < n; i += 256u) {\n"
        "        float2 d = df_sub(df_make(xb[i]), gmean);\n"
        "        ma = max(ma, fabs(d.x));\n"
        "    }\n"
        "    threadgroup float sh_m[256];\n"
        "    sh_m[tid] = ma;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) sh_m[tid] = max(sh_m[tid], sh_m[tid + s]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float scale = 1.0f, inv_scale = 1.0f;\n"
        "        if (sh_m[0] > 0.0f) {\n"
        "            int ex = 0;\n"
        "            (void)frexp(sh_m[0], ex);\n"
        "            scale = ldexp(1.0f, -ex);\n"
        "            inv_scale = ldexp(1.0f, ex);\n"
        "        }\n"
        "        meta_out[b_rel] = float4(gmean.x, gmean.y, scale, inv_scale);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Precompute per-subsequence mu_s, inv_norm, df, dg, flat_flag.\n"
        "// stats_out[i] = float4(df, dg, inv_norm, mu_s); flat_out[i] = 0 or 1\n"
        "kernel void ts_mp_precompute(device const float *x [[buffer(0)]],\n"
        "                             device const float4 *meta [[buffer(1)]],\n"
        "                             device float4 *stats_out [[buffer(2)]],\n"
        "                             device uchar *flat_out [[buffer(3)]],\n"
        "                             device float *x_scaled_out [[buffer(4)]],\n"
        "                             device TsStat *st [[buffer(5)]],\n"
        "                             constant uint4 &dims [[buffer(6)]],\n"
        "                             uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint b_rel = gid.y;\n"
        "    const uint i = gid.x;\n"
        "    const uint b = dims.x + b_rel;\n"
        "    const uint n = dims.z;\n"
        "    const uint m = dims.w;\n"
        "    const uint L = n - m + 1u;\n"
        "    if (b >= dims.y) return;\n"
        "    float4 mt = meta[b_rel];\n"
        "    float2 gmean = float2(mt.x, mt.y);\n"
        "    float scale = mt.z, inv_scale = mt.w;\n"
        "    device const float *xb = x + (ulong)b * (ulong)n;\n"
        "    device float *xs = x_scaled_out + (ulong)b_rel * (ulong)n;\n"
        "    if (i < n) {\n"
        "        float2 d = df_sub(df_make(xb[i]), gmean);\n"
        "        xs[i] = (d.x + d.y) * scale;\n"
        "    }\n"
        "    if (i >= L) return;\n"
        "    float2 s1 = float2(0.0f, 0.0f);\n"
        "    for (uint k = 0u; k < m; k++) {\n"
        "        float2 d = df_sub(df_make(xb[i + k]), gmean);\n"
        "        s1 = df_add(s1, float2(d.x * scale, d.y * scale));\n"
        "    }\n"
        "    float2 mu_s = df_div(s1, df_make(float(m)));\n"
        "    float2 ss = float2(0.0f, 0.0f);\n"
        "    for (uint k = 0u; k < m; k++) {\n"
        "        float2 d = df_sub(df_make(xb[i + k]), gmean);\n"
        "        float2 dk = df_sub(float2(d.x * scale, d.y * scale), mu_s);\n"
        "        ss = df_add(ss, df_mul(dk, dk));\n"
        "    }\n"
        "    float ss_f = max(ss.x + ss.y, 0.0f);\n"
        "    float mu_raw = gmean.x + mu_s.x * inv_scale;\n"
        "    float sig_raw = sqrt(ss_f / float(m)) * inv_scale;\n"
        "    uchar is_flat = (ss_f <= 0.0f || sig_raw <= 1e-7f * fabs(mu_raw)) ? 1u : 0u;\n"
        "    float inv_norm = (is_flat != 0u) ? 0.0f : (1.0f / sqrt(ss_f));\n"
        "    float df_v = 0.0f, dg_v = 0.0f;\n"
        "    if (i + 1u < L) {\n"
        "        float2 d0 = df_sub(df_make(xb[i]), gmean);\n"
        "        float2 d1 = df_sub(df_make(xb[i + m]), gmean);\n"
        "        float x0 = (d0.x + d0.y) * scale;\n"
        "        float x1 = (d1.x + d1.y) * scale;\n"
        "        float2 s1_next = df_add(s1, df_sub(float2(d1.x * scale, d1.y * scale),\n"
        "                                           float2(d0.x * scale, d0.y * scale)));\n"
        "        float2 mu1 = df_div(s1_next, df_make(float(m)));\n"
        "        df_v = 0.5f * (x1 - x0);\n"
        "        dg_v = (x1 - mu1.x) + (x0 - mu_s.x);\n"
        "    }\n"
        "    ulong off = (ulong)b_rel * (ulong)L + (ulong)i;\n"
        "    stats_out[off] = float4(df_v, dg_v, inv_norm, mu_s.x);\n"
        "    flat_out[off] = is_flat;\n"
        "}\n"
        "\n"
        "static inline float mp_exact_corr_scaled(device const float *xa, uint i, float ma, float inva,\n"
        "                                         device const float *xb, uint j, float mb, float invb,\n"
        "                                         uint m) {\n"
        "    float acc = 0.0f;\n"
        "    float sm = sqrt(float(m));\n"
        "    for (uint k = 0u; k < m; k++) {\n"
        "        float za = (xa[i + k] - ma) * (inva * sm);\n"
        "        float zb = (xb[j + k] - mb) * (invb * sm);\n"
        "        float d = za - zb;\n"
        "        acc = fma(d, d, acc);\n"
        "    }\n"
        "    float c = 1.0f - acc / (2.0f * float(m));\n"
        "    return clamp(c, -1.0f, 1.0f);\n"
        "}\n"
        "\n"
        "// 128 threads (4 simdgroups x 32) = 512 diagonals per TG, TILE_I = 512 in 4x128 sub-blocks.\n"
        "// Zero threadgroup barriers inside the 128-step inner loop!\n"
        "kernel void ts_mp_scamp_self(device const float *xs [[buffer(0)]],\n"
        "                             device const float4 *stats [[buffer(1)]],\n"
        "                             device const uchar *flat [[buffer(2)]],\n"
        "                             device atomic_ulong *left_best [[buffer(3)]],\n"
        "                             device atomic_ulong *right_best [[buffer(4)]],\n"
        "                             device TsStat *st [[buffer(5)]],\n"
        "                             constant TsMpP &p [[buffer(6)]],\n"
        "                             uint3 tg_pos [[threadgroup_position_in_grid]],\n"
        "                             uint tid [[thread_index_in_threadgroup]],\n"
        "                             uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "                             uint sg_tid [[thread_index_in_simdgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint b_rel = tg_pos.z;\n"
        "    const uint b = p.b_start + b_rel;\n"
        "    if (b >= p.b_end) return;\n"
        "    const uint la = p.la, m = p.m;\n"
        "    const uint d0 = p.excl + 1u + tg_pos.x * 512u;\n"
        "    const uint i_tile0 = tg_pos.y * p.tile_i;\n"
        "    if (d0 >= la || i_tile0 + d0 >= la) return;\n"
        "\n"
        "    device const float *xb = xs + (ulong)b_rel * (ulong)p.na;\n"
        "    device const float4 *sb = stats + (ulong)b_rel * (ulong)la;\n"
        "    device const uchar *fb = flat + (ulong)b_rel * (ulong)la;\n"
        "    device atomic_ulong *lb_b = left_best + (ulong)b_rel * (ulong)la;\n"
        "    device atomic_ulong *rb_b = right_best + (ulong)b_rel * (ulong)la;\n"
        "\n"
        "    // Initial exact centered covariance at i = i_tile0 for 4 diagonals per thread\n"
        "    const uint d_sg = d0 + sg_id * 128u;\n"
        "    uint d_arr[4];\n"
        "    float cov[4];\n"
        "    float ma0 = sb[i_tile0].w;\n"
        "    for (uint k = 0u; k < 4u; k++) {\n"
        "        uint d = d_sg + sg_tid + k * 32u;\n"
        "        d_arr[k] = d;\n"
        "        float c0 = 0.0f;\n"
        "        if (i_tile0 + d < la) {\n"
        "            float mb0 = sb[i_tile0 + d].w;\n"
        "            float2 acc = float2(0.0f, 0.0f);\n"
        "            for (uint t = 0u; t < m; t++) {\n"
        "                float da = xb[i_tile0 + t] - ma0;\n"
        "                float db = xb[i_tile0 + d + t] - mb0;\n"
        "                acc = df_add(acc, df_two_prod(da, db));\n"
        "            }\n"
        "            c0 = acc.x + acc.y;\n"
        "        }\n"
        "        cov[k] = c0;\n"
        "    }\n"
        "\n"
        "    threadgroup float4 sh_a[128];\n"
        "    threadgroup uchar sh_fa[128];\n"
        "    threadgroup float4 sh_b[640];\n"
        "    threadgroup uchar sh_fb[640];\n"
        "    threadgroup float sh_cval[4][256];\n"
        "    threadgroup uint sh_cidx[4][256];\n"
        "    threadgroup float sh_rval[4][128];\n"
        "    threadgroup uint sh_ridx[4][128];\n"
        "\n"
        "    const uint i_tile_end = min(i_tile0 + p.tile_i, la - d0);\n"
        "    for (uint i0 = i_tile0; i0 < i_tile_end; i0 += 128u) {\n"
        "        const uint steps = min(128u, i_tile_end - i0);\n"
        "        const uint j_base = i0 + d0;\n"
        "        if (tid < steps) {\n"
        "            sh_a[tid] = sb[i0 + tid];\n"
        "            sh_fa[tid] = fb[i0 + tid];\n"
        "        }\n"
        "        for (uint idx = tid; idx < steps + 512u; idx += 128u) {\n"
        "            uint j = j_base + idx;\n"
        "            if (j < la) { sh_b[idx] = sb[j]; sh_fb[idx] = fb[j]; }\n"
        "            else { sh_b[idx] = float4(0.0f); sh_fb[idx] = 0u; }\n"
        "        }\n"
        "        for (uint idx = sg_tid; idx < 256u; idx += 32u) {\n"
        "            sh_cval[sg_id][idx] = -2.0f;\n"
        "            sh_cidx[sg_id][idx] = 0xFFFFFFFFu;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        const uint b_sg_off = sg_id * 128u;\n"
        "        for (uint s = 0u; s < steps; s++) {\n"
        "            const uint i = i0 + s;\n"
        "            float4 sa = sh_a[s];\n"
        "            uchar fa = sh_fa[s];\n"
        "            float r_best = -2.0f;\n"
        "            uint r_idx = 0xFFFFFFFFu;\n"
        "            for (uint k = 0u; k < 4u; k++) {\n"
        "                uint d = d_arr[k];\n"
        "                uint j = i + d;\n"
        "                if (j < la) {\n"
        "                    uint b_loc = s + b_sg_off + sg_tid + k * 32u;\n"
        "                    float4 sbi = sh_b[b_loc];\n"
        "                    uchar fbi = sh_fb[b_loc];\n"
        "                    float c;\n"
        "                    if (fa != 0u || fbi != 0u) {\n"
        "                        c = (fa != 0u && fbi != 0u) ? 1.0f : 0.5f;\n"
        "                    } else {\n"
        "                        c = clamp((cov[k] * sa.z) * sbi.z, -1.0f, 1.0f);\n"
        "                        if (c >= 0.99995f) {\n"
        "                            c = mp_exact_corr_scaled(xb, i, sa.w, sa.z, xb, j, sbi.w, sbi.z, m);\n"
        "                        }\n"
        "                    }\n"
        "                    if (c > r_best || (c == r_best && j < r_idx)) {\n"
        "                        r_best = c; r_idx = j;\n"
        "                    }\n"
        "                    uint cloc = s + sg_tid + k * 32u;\n"
        "                    float prev_c = sh_cval[sg_id][cloc];\n"
        "                    uint prev_i = sh_cidx[sg_id][cloc];\n"
        "                    if (c > prev_c || (c == prev_c && i < prev_i)) {\n"
        "                        sh_cval[sg_id][cloc] = c;\n"
        "                        sh_cidx[sg_id][cloc] = i;\n"
        "                    }\n"
        "                    cov[k] = fma(sa.x, sbi.y, fma(sa.y, sbi.x, cov[k]));\n"
        "                }\n"
        "            }\n"
        "            // 5-op butterfly simd reduction for row i\n"
        "            for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "                float oc = simd_shuffle_xor(r_best, off);\n"
        "                uint oi = simd_shuffle_xor(r_idx, off);\n"
        "                if (oc > r_best || (oc == r_best && oi < r_idx)) {\n"
        "                    r_best = oc; r_idx = oi;\n"
        "                }\n"
        "            }\n"
        "            if (sg_tid == 0u) {\n"
        "                sh_rval[sg_id][s] = r_best;\n"
        "                sh_ridx[sg_id][s] = r_idx;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // Flush 128 rows (1 atomic per row across all 4 simdgroups)\n"
        "        if (tid < steps) {\n"
        "            float bc = -2.0f; uint bi = 0xFFFFFFFFu;\n"
        "            for (uint sg = 0u; sg < 4u; sg++) {\n"
        "                float c = sh_rval[sg][tid]; uint ii = sh_ridx[sg][tid];\n"
        "                if (ii != 0xFFFFFFFFu && (c > bc || (c == bc && ii < bi))) {\n"
        "                    bc = c; bi = ii;\n"
        "                }\n"
        "            }\n"
        "            if (bi != 0xFFFFFFFFu) {\n"
        "                atomic_max_explicit(&rb_b[i0 + tid], mp_pack_key(bc, bi),\n"
        "                                    memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "        // Flush 256 columns per simdgroup\n"
        "        for (uint idx = sg_tid; idx < steps + 128u; idx += 32u) {\n"
        "            uint j = j_base + sg_id * 128u + idx;\n"
        "            uint ii = sh_cidx[sg_id][idx];\n"
        "            if (j < la && ii != 0xFFFFFFFFu) {\n"
        "                atomic_max_explicit(&lb_b[j], mp_pack_key(sh_cval[sg_id][idx], ii),\n"
        "                                    memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// AB-join SCAMP kernel (128 threads = 4 simdgroups, row-only updates)\n"
        "kernel void ts_mp_scamp_ab(device const float *xa [[buffer(0)]],\n"
        "                           device const float *xb [[buffer(1)]],\n"
        "                           device const float4 *sa_buf [[buffer(2)]],\n"
        "                           device const float4 *sb_buf [[buffer(3)]],\n"
        "                           device const uchar *fa_buf [[buffer(4)]],\n"
        "                           device const uchar *fb_buf [[buffer(5)]],\n"
        "                           device atomic_ulong *left_best [[buffer(6)]],\n"
        "                           device atomic_ulong *right_best [[buffer(7)]],\n"
        "                           device TsStat *st [[buffer(8)]],\n"
        "                           constant TsMpP &p [[buffer(9)]],\n"
        "                           uint3 tg_pos [[threadgroup_position_in_grid]],\n"
        "                           uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint b_rel = tg_pos.z;\n"
        "    if (p.b_start + b_rel >= p.b_end) return;\n"
        "    const uint la = p.la, lb = p.lb, m = p.m;\n"
        "    const int d_min = -(int(la) - 1);\n"
        "    const int d = d_min + int(tg_pos.x * 128u + tid);\n"
        "    if (d > int(lb) - 1) return;\n"
        "    const uint i_start = (d < 0) ? uint(-d) : 0u;\n"
        "    const uint j_start = (d > 0) ? uint(d) : 0u;\n"
        "    const uint max_steps = min(la - i_start, lb - j_start);\n"
        "    const uint s0 = tg_pos.y * p.tile_i;\n"
        "    if (s0 >= max_steps) return;\n"
        "    const uint s1 = min(s0 + p.tile_i, max_steps);\n"
        "\n"
        "    device const float *xab = xa + (ulong)b_rel * (ulong)p.na;\n"
        "    device const float *xbb = xb + (ulong)b_rel * (ulong)p.nb;\n"
        "    device const float4 *sab = sa_buf + (ulong)b_rel * (ulong)la;\n"
        "    device const float4 *sbb = sb_buf + (ulong)b_rel * (ulong)lb;\n"
        "    device const uchar *fab = fa_buf + (ulong)b_rel * (ulong)la;\n"
        "    device const uchar *fbb = fb_buf + (ulong)b_rel * (ulong)lb;\n"
        "    device atomic_ulong *lb_b = left_best + (ulong)b_rel * (ulong)la;\n"
        "    device atomic_ulong *rb_b = right_best + (ulong)b_rel * (ulong)la;\n"
        "\n"
        "    float cov = 0.0f;\n"
        "    {\n"
        "        uint i = i_start + s0, j = j_start + s0;\n"
        "        float ma0 = sab[i].w, mb0 = sbb[j].w;\n"
        "        float2 acc = float2(0.0f, 0.0f);\n"
        "        for (uint t = 0u; t < m; t++) {\n"
        "            acc = df_add(acc, df_two_prod(xab[i + t] - ma0, xbb[j + t] - mb0));\n"
        "        }\n"
        "        cov = acc.x + acc.y;\n"
        "    }\n"
        "    for (uint s = s0; s < s1; s++) {\n"
        "        uint i = i_start + s, j = j_start + s;\n"
        "        float4 sa = sab[i], sbi = sbb[j];\n"
        "        uchar fa = fab[i], fbi = fbb[j];\n"
        "        float c;\n"
        "        if (fa != 0u || fbi != 0u) c = (fa != 0u && fbi != 0u) ? 1.0f : 0.5f;\n"
        "        else {\n"
        "            c = clamp((cov * sa.z) * sbi.z, -1.0f, 1.0f);\n"
        "            if (c >= 0.99995f) c = mp_exact_corr_scaled(xab, i, sa.w, sa.z, xbb, j, sbi.w, sbi.z, m);\n"
        "        }\n"
        "        ulong key = mp_pack_key(c, j);\n"
        "        if (j < i) atomic_max_explicit(&lb_b[i], key, memory_order_relaxed);\n"
        "        else atomic_max_explicit(&rb_b[i], key, memory_order_relaxed);\n"
        "        cov = fma(sa.x, sbi.y, fma(sa.y, sbi.x, cov));\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float mp_exact_dist_df(device const float *xa, uint i, float4 sa, uchar fa,\n"
        "                                     device const float *xb, uint j, float4 sb, uchar fb,\n"
        "                                     uint m) {\n"
        "    if (fa != 0u && fb != 0u) return 0.0f;\n"
        "    if (fa != 0u || fb != 0u) return sqrt(float(m));\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    float sm = sqrt(float(m));\n"
        "    float ka = sa.z * sm, kb = sb.z * sm;\n"
        "    for (uint t = 0u; t < m; t++) {\n"
        "        float za = (xa[i + t] - sa.w) * ka;\n"
        "        float zb = (xb[j + t] - sb.w) * kb;\n"
        "        float d = za - zb;\n"
        "        acc = df_add(acc, df_two_prod(d, d));\n"
        "    }\n"
        "    return sqrt(max(acc.x + acc.y, 0.0f));\n"
        "}\n"
        "\n"
        "kernel void ts_mp_finalize(device const float *xa [[buffer(0)]],\n"
        "                           device const float *xb [[buffer(1)]],\n"
        "                           device const float4 *sa_buf [[buffer(2)]],\n"
        "                           device const float4 *sb_buf [[buffer(3)]],\n"
        "                           device const uchar *fa_buf [[buffer(4)]],\n"
        "                           device const uchar *fb_buf [[buffer(5)]],\n"
        "                           device const ulong *left_best [[buffer(6)]],\n"
        "                           device const ulong *right_best [[buffer(7)]],\n"
        "                           device float *prof_out [[buffer(8)]],\n"
        "                           device uint *idx_out [[buffer(9)]],\n"
        "                           device float *left_out [[buffer(10)]],\n"
        "                           device float *right_out [[buffer(11)]],\n"
        "                           device TsStat *st [[buffer(12)]],\n"
        "                           constant TsMpP &p [[buffer(13)]],\n"
        "                           uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint b_rel = gid.y, i = gid.x;\n"
        "    const uint b = p.b_start + b_rel;\n"
        "    if (b >= p.b_end || i >= p.la) return;\n"
        "    const uint la = p.la, lb = p.lb, m = p.m;\n"
        "    const float max_d = 2.0f * sqrt(float(m));\n"
        "    ulong loc = (ulong)b_rel * (ulong)la + (ulong)i;\n"
        "    ulong out_off = (ulong)b * (ulong)la + (ulong)i;\n"
        "    ulong lk = left_best[loc], rk = right_best[loc];\n"
        "    uint li = (lk == 0ull) ? 0xFFFFFFFFu : mp_unpack_idx(lk);\n"
        "    uint ri = (rk == 0ull) ? 0xFFFFFFFFu : mp_unpack_idx(rk);\n"
        "    ulong bk = (rk > lk) ? rk : lk;\n"
        "    uint bi = (bk == 0ull) ? 0xFFFFFFFFu : mp_unpack_idx(bk);\n"
        "    device const float *xab = xa + (ulong)b_rel * (ulong)p.na;\n"
        "    device const float *xbb = (p.self_join != 0u) ? xab : (xb + (ulong)b_rel * (ulong)p.nb);\n"
        "    device const float4 *sab = sa_buf + (ulong)b_rel * (ulong)la;\n"
        "    device const float4 *sbb = (p.self_join != 0u) ? sab : (sb_buf + (ulong)b_rel * (ulong)lb);\n"
        "    device const uchar *fab = fa_buf + (ulong)b_rel * (ulong)la;\n"
        "    device const uchar *fbb = (p.self_join != 0u) ? fab : (fb_buf + (ulong)b_rel * (ulong)lb);\n"
        "    float4 sai = sab[i]; uchar fai = fab[i];\n"
        "    prof_out[out_off] = (bi < lb) ? mp_exact_dist_df(xab, i, sai, fai, xbb, bi, sbb[bi], fbb[bi], m) : max_d;\n"
        "    idx_out[out_off] = bi;\n"
        "    if (p.has_left != 0u) {\n"
        "        left_out[out_off] = (li < lb) ? mp_exact_dist_df(xab, i, sai, fai, xbb, li, sbb[li], fbb[li], m) : max_d;\n"
        "    }\n"
        "    if (p.has_right != 0u) {\n"
        "        right_out[out_off] = (ri < lb) ? mp_exact_dist_df(xab, i, sai, fai, xbb, ri, sbb[ri], fbb[ri], m) : max_d;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ts_mp_summary(device const float *prof_out [[buffer(0)]],\n"
        "                          device TsStat *st [[buffer(1)]],\n"
        "                          device uint *sum_out [[buffer(2)]],\n"
        "                          constant TsMpP &p [[buffer(3)]],\n"
        "                          uint tid [[thread_position_in_threadgroup]]) {\n"
        "    uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    const ulong n_el = (ulong)(p.b_end - p.b_start) * (ulong)p.la;\n"
        "    const ulong base = (ulong)p.b_start * (ulong)p.la;\n"
        "    TsSsq acc = {0.0f, 0.0f};\n"
        "    float pk = 0.0f, mn = FLT_MAX;\n"
        "    if (sf == 0u) {\n"
        "        for (ulong i = tid; i < n_el; i += 256ull) {\n"
        "            float v = prof_out[base + i];\n"
        "            if (isfinite(v)) { acc = ssq_add(acc, v); pk = max(pk, fabs(v)); mn = min(mn, v); }\n"
        "        }\n"
        "    }\n"
        "    threadgroup TsSsq sh_s[256]; threadgroup float sh_p[256], sh_m[256];\n"
        "    sh_s[tid] = acc; sh_p[tid] = pk; sh_m[tid] = mn;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_s[tid] = ssq_merge(sh_s[tid], sh_s[tid + s]);\n"
        "            sh_p[tid] = max(sh_p[tid], sh_p[tid + s]);\n"
        "            sh_m[tid] = min(sh_m[tid], sh_m[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->ssq = sh_s[0]; st->peak = sh_p[0];\n"
        "        st->total = (sh_m[0] < 0.5f * FLT_MAX) ? sh_m[0] : 0.0f;\n"
        "        float rms = (n_el > 0ull && sh_s[0].sc > 0.0f)\n"
        "            ? (sh_s[0].sc * sqrt(sh_s[0].ss / float(n_el))) : 0.0f;\n"
        "        if (p.has_sum != 0u) {\n"
        "            write_summary_words(sum_out, sf, st->total, rms, sh_p[0], p.b_end - p.b_start, p.la);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Op 2: Batched Exact Delayed-Prune PELT (df2 Prefix Sums + 32T Simdgroup Solve) ----\n"
        "kernel void ts_pelt_prefix(device const float *series [[buffer(0)]],\n"
        "                           device float2 *pfx1 [[buffer(1)]],\n"
        "                           device float2 *pfx2 [[buffer(2)]],\n"
        "                           device TsStat *st [[buffer(3)]],\n"
        "                           constant TsPeltP &p [[buffer(4)]],\n"
        "                           uint b_rel [[threadgroup_position_in_grid]],\n"
        "                           uint tid [[thread_position_in_threadgroup]]) {\n"
        "    const uint b = p.b_start + b_rel;\n"
        "    if (b >= p.b_end) return;\n"
        "    const uint n = p.len;\n"
        "    device const float *y = series + (ulong)b * (ulong)n;\n"
        "    uint sf_loc = 0u;\n"
        "    float2 sum_y = float2(0.0f, 0.0f);\n"
        "    for (uint i = tid; i < n; i += 256u) {\n"
        "        float v = y[i];\n"
        "        if (!isfinite(v)) sf_loc |= ST_NONFINITE;\n"
        "        else {\n"
        "            if (p.cost == 2u && v < 0.0f) sf_loc |= ST_RANGE;\n"
        "            sum_y = df_add(sum_y, df_make(v));\n"
        "        }\n"
        "    }\n"
        "    threadgroup uint sh_sf[256];\n"
        "    threadgroup float2 sh_a[256], sh_b[256];\n"
        "    sh_sf[tid] = sf_loc; sh_a[tid] = sum_y;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_sf[tid] |= sh_sf[tid + s];\n"
        "            sh_a[tid] = df_add(sh_a[tid], sh_a[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (sh_sf[0] != 0u) {\n"
        "        if (tid == 0u) set_st(st, sh_sf[0]);\n"
        "        return;\n"
        "    }\n"
        "    float2 shift = (p.cost == 2u) ? float2(0.0f, 0.0f) : df_div(sh_a[0], df_make(float(n)));\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint chunk = (n + 255u) / 256u;\n"
        "    const uint i0 = tid * chunk;\n"
        "    const uint i1 = min(i0 + chunk, n);\n"
        "    float2 c1 = float2(0.0f, 0.0f), c2 = float2(0.0f, 0.0f);\n"
        "    for (uint i = i0; i < i1; i++) {\n"
        "        float2 d = df_sub(df_make(y[i]), shift);\n"
        "        c1 = df_add(c1, d);\n"
        "        c2 = df_add(c2, df_mul(d, d));\n"
        "    }\n"
        "    sh_a[tid] = c1; sh_b[tid] = c2;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Exclusive prefix scan over 256 chunk totals\n"
        "    if (tid == 0u) {\n"
        "        float2 r1 = float2(0.0f, 0.0f), r2 = float2(0.0f, 0.0f);\n"
        "        for (uint k = 0u; k < 256u; k++) {\n"
        "            float2 t1 = sh_a[k], t2 = sh_b[k];\n"
        "            sh_a[k] = r1; sh_b[k] = r2;\n"
        "            r1 = df_add(r1, t1); r2 = df_add(r2, t2);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    device float2 *o1 = pfx1 + (ulong)b_rel * (ulong)(n + 1u);\n"
        "    device float2 *o2 = pfx2 + (ulong)b_rel * (ulong)(n + 1u);\n"
        "    if (tid == 0u) { o1[0] = float2(0.0f, 0.0f); o2[0] = float2(0.0f, 0.0f); }\n"
        "    float2 r1 = sh_a[tid], r2 = sh_b[tid];\n"
        "    for (uint i = i0; i < i1; i++) {\n"
        "        float2 d = df_sub(df_make(y[i]), shift);\n"
        "        r1 = df_add(r1, d);\n"
        "        r2 = df_add(r2, df_mul(d, d));\n"
        "        o1[i + 1u] = r1;\n"
        "        o2[i + 1u] = r2;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float pelt_cost_fast(uint model, float2 p1t, float2 p1s,\n"
        "                                   float2 p2t, float2 p2s, uint seg_n, float vfloor) {\n"
        "    float dn = float(seg_n);\n"
        "    float2 ds1 = df_sub(p1t, p1s);\n"
        "    float inv = 1.0f / dn;\n"
        "    if (model <= 1u) {\n"
        "        float2 ds2 = df_sub(p2t, p2s);\n"
        "        float2 inv_df = float2(inv, fma(-dn, inv, 1.0f) * inv);\n"
        "        float2 ms = df_mul(df_mul(ds1, ds1), inv_df);\n"
        "        float2 sse_df = df_sub(ds2, ms);\n"
        "        float sse = max(sse_df.x + sse_df.y, 0.0f);\n"
        "        if (model == 0u) return sse;\n"
        "        return dn * log(sse * inv + vfloor);\n"
        "    }\n"
        "    float s1 = ds1.x + ds1.y;\n"
        "    if (s1 <= 0.0f) return 0.0f;\n"
        "    return 2.0f * s1 * (1.0f - log(s1 * inv));\n"
        "}\n"
        "\n"
        "// 1 simdgroup (32 threads) per series: zero threadgroup barriers, single-pass cached SRAM + simd_ballot compaction!\n"
        "kernel void ts_pelt_solve(device const float2 *pfx1 [[buffer(0)]],\n"
        "                          device const float2 *pfx2 [[buffer(1)]],\n"
        "                          device float2 *F_ws [[buffer(2)]],\n"
        "                          device uint *prev_ws [[buffer(3)]],\n"
        "                          device uint *act_ws [[buffer(4)]],\n"
        "                          device uint *kill_ws [[buffer(5)]],\n"
        "                          device uint *cp_out [[buffer(6)]],\n"
        "                          device uint *n_cp_out [[buffer(7)]],\n"
        "                          device float *cost_out [[buffer(8)]],\n"
        "                          device float *cost_tmp [[buffer(9)]],\n"
        "                          device TsStat *st [[buffer(10)]],\n"
        "                          constant TsPeltP &p [[buffer(11)]],\n"
        "                          uint b_rel [[threadgroup_position_in_grid]],\n"
        "                          uint lid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint b = p.b_start + b_rel;\n"
        "    if (b >= p.b_end) return;\n"
        "    const uint n = p.len, min_seg = p.min_seg;\n"
        "    const ulong n1 = (ulong)(n + 1u);\n"
        "    device const float2 *o1 = pfx1 + (ulong)b_rel * n1;\n"
        "    device const float2 *o2 = pfx2 + (ulong)b_rel * n1;\n"
        "    device float2 *F = F_ws + (ulong)b_rel * n1;\n"
        "    device uint *prev = prev_ws + (ulong)b_rel * n1;\n"
        "    device uint *g_act = act_ws + (ulong)b_rel * n1;\n"
        "    device uint *g_kill = kill_ws + (ulong)b_rel * n1;\n"
        "\n"
        "    // 16 KiB SRAM active list + single-pass cached candidate costs (up to 2048 active)\n"
        "    const bool use_smem = (n <= 4096u);\n"
        "    threadgroup ushort sh_act[2048];\n"
        "    threadgroup ushort sh_kill[2048];\n"
        "    threadgroup float sh_val[2048];\n"
        "\n"
        "    if (lid == 0u) {\n"
        "        F[0] = float2(-p.penalty, 0.0f);\n"
        "        prev[0] = 0u;\n"
        "        if (use_smem) { sh_act[0] = 0u; sh_kill[0] = ushort(n + 2u); }\n"
        "        else { g_act[0] = 0u; g_kill[0] = n + 2u; }\n"
        "    }\n"
        "    for (uint t = 1u + lid; t < min_seg; t += 32u) {\n"
        "        F[t] = float2(FLT_MAX, 0.0f);\n"
        "        prev[t] = 0u;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint n_act = 1u;\n"
        "    bool sm_live = use_smem;\n"
        "    for (uint t = min_seg; t <= n; t++) {\n"
        "        if (t >= 2u * min_seg) {\n"
        "            uint s_new = t - min_seg;\n"
        "            if (F[s_new].x < 0.5f * FLT_MAX) {\n"
        "                if (sm_live && n_act >= 2048u) {\n"
        "                    for (uint k = lid; k < n_act; k += 32u) {\n"
        "                        g_act[k] = uint(sh_act[k]);\n"
        "                        g_kill[k] = uint(sh_kill[k]);\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                    sm_live = false;\n"
        "                }\n"
        "                if (lid == 0u) {\n"
        "                    if (sm_live) { sh_act[n_act] = ushort(s_new); sh_kill[n_act] = ushort(n + 2u); }\n"
        "                    else { g_act[n_act] = s_new; g_kill[n_act] = n + 2u; }\n"
        "                }\n"
        "                n_act++;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "        float2 p1t = o1[t], p2t = o2[t];\n"
        "        float best_v = FLT_MAX;\n"
        "        uint best_s = 0u;\n"
        "        float cached_v = FLT_MAX;\n"
        "        uint cached_s = 0u, cached_k = 0u;\n"
        "        if (n_act <= 32u) {\n"
        "            if (lid < n_act) {\n"
        "                cached_s = sm_live ? uint(sh_act[lid]) : g_act[lid];\n"
        "                cached_k = sm_live ? uint(sh_kill[lid]) : g_kill[lid];\n"
        "                float c = pelt_cost_fast(p.cost, p1t, o1[cached_s], p2t, o2[cached_s], t - cached_s, p.vfloor);\n"
        "                cached_v = (F[cached_s].x + F[cached_s].y) + c;\n"
        "                best_v = cached_v; best_s = cached_s;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint k = lid; k < n_act; k += 32u) {\n"
        "                uint s = sm_live ? uint(sh_act[k]) : g_act[k];\n"
        "                float c = pelt_cost_fast(p.cost, p1t, o1[s], p2t, o2[s], t - s, p.vfloor);\n"
        "                float v = (F[s].x + F[s].y) + c;\n"
        "                if (k < 2048u) sh_val[k] = v;\n"
        "                if (v < best_v || (v == best_v && s < best_s)) {\n"
        "                    best_v = v; best_s = s;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
        "            float ov = simd_shuffle_xor(best_v, off);\n"
        "            uint os = simd_shuffle_xor(best_s, off);\n"
        "            if (ov < best_v || (ov == best_v && os < best_s)) {\n"
        "                best_v = ov; best_s = os;\n"
        "            }\n"
        "        }\n"
        "        float ft = best_v + p.penalty;\n"
        "        if (lid == 0u) { F[t] = float2(ft, 0.0f); prev[t] = best_s; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "\n"
        "        float thresh = ft + 1e-5f * (1.0f + fabs(ft));\n"
        "        uint next_t = t + 1u;\n"
        "        uint kill_t = t + min_seg;\n"
        "        uint wr = 0u;\n"
        "        if (n_act <= 32u) {\n"
        "            bool alive = false;\n"
        "            if (lid < n_act) {\n"
        "                if (cached_v >= thresh && kill_t < cached_k) cached_k = kill_t;\n"
        "                alive = (cached_k > next_t);\n"
        "            }\n"
        "            ulong mask = (ulong)(simd_vote::vote_t)simd_ballot(alive);\n"
        "            uint lo_mask = uint(mask & 0xFFFFFFFFull);\n"
        "            uint rank = popcount(lo_mask & ((1u << lid) - 1u));\n"
        "            if (alive) {\n"
        "                if (sm_live) { sh_act[rank] = ushort(cached_s); sh_kill[rank] = ushort(cached_k); }\n"
        "                else { g_act[rank] = cached_s; g_kill[rank] = cached_k; }\n"
        "            }\n"
        "            wr = popcount(lo_mask);\n"
        "        } else {\n"
        "            for (uint base = 0u; base < n_act; base += 32u) {\n"
        "                uint k = base + lid;\n"
        "                bool alive = false;\n"
        "                uint s = 0u, kt = 0u;\n"
        "                if (k < n_act) {\n"
        "                    s = sm_live ? uint(sh_act[k]) : g_act[k];\n"
        "                    kt = sm_live ? uint(sh_kill[k]) : g_kill[k];\n"
        "                    float v = (k < 2048u) ? sh_val[k]\n"
        "                        : ((F[s].x + F[s].y) + pelt_cost_fast(p.cost, p1t, o1[s], p2t, o2[s], t - s, p.vfloor));\n"
        "                    if (v >= thresh && kill_t < kt) kt = kill_t;\n"
        "                    alive = (kt > next_t);\n"
        "                }\n"
        "                ulong mask = (ulong)(simd_vote::vote_t)simd_ballot(alive);\n"
        "                uint lo_mask = uint(mask & 0xFFFFFFFFull);\n"
        "                uint rank = popcount(lo_mask & ((1u << lid) - 1u));\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "                if (alive) {\n"
        "                    if (sm_live) { sh_act[wr + rank] = ushort(s); sh_kill[wr + rank] = ushort(kt); }\n"
        "                    else { g_act[wr + rank] = s; g_kill[wr + rank] = kt; }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "                wr += popcount(lo_mask);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "        n_act = wr;\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        uint cnt = 0u, cur_t = n;\n"
        "        while (cur_t > 0u) {\n"
        "            uint pr = prev[cur_t];\n"
        "            if (pr == 0u) break;\n"
        "            g_act[cnt++] = pr;\n"
        "            cur_t = pr;\n"
        "        }\n"
        "        float fc = F[n].x + F[n].y;\n"
        "        if (!isfinite(fc)) { set_st(st, ST_RANGE); return; }\n"
        "        if (p.has_cp != 0u && cnt > p.max_cps) { set_st(st, ST_RANGE); return; }\n"
        "        n_cp_out[b] = cnt;\n"
        "        if (p.has_cp != 0u) {\n"
        "            device uint *co = cp_out + (ulong)b * (ulong)p.max_cps;\n"
        "            for (uint i = 0u; i < cnt; i++) co[i] = g_act[cnt - 1u - i];\n"
        "            for (uint i = cnt; i < p.max_cps; i++) co[i] = 0u;\n"
        "        }\n"
        "        if (p.has_cost != 0u) cost_out[b] = fc;\n"
        "        cost_tmp[b_rel] = fc;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ts_pelt_summary(device const float *cost_tmp [[buffer(0)]],\n"
        "                            device const uint *n_cp_out [[buffer(1)]],\n"
        "                            device TsStat *st [[buffer(2)]],\n"
        "                            device uint *sum_out [[buffer(3)]],\n"
        "                            constant TsPeltP &p [[buffer(4)]],\n"
        "                            uint tid [[thread_position_in_threadgroup]]) {\n"
        "    uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    const uint span = p.b_end - p.b_start;\n"
        "    float tc = 0.0f, pk = 0.0f; uint tk = 0u; TsSsq acc = {0.0f, 0.0f};\n"
        "    if (sf == 0u) {\n"
        "        for (uint i = tid; i < span; i += 256u) {\n"
        "            float v = cost_tmp[i];\n"
        "            if (isfinite(v)) { tc += v; acc = ssq_add(acc, v); pk = max(pk, fabs(v)); }\n"
        "            tk += n_cp_out[p.b_start + i];\n"
        "        }\n"
        "    }\n"
        "    threadgroup float sh_t[256], sh_p[256]; threadgroup uint sh_k[256];\n"
        "    threadgroup TsSsq sh_s[256];\n"
        "    sh_t[tid] = tc; sh_p[tid] = pk; sh_k[tid] = tk; sh_s[tid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_t[tid] += sh_t[tid + s]; sh_p[tid] = max(sh_p[tid], sh_p[tid + s]);\n"
        "            sh_k[tid] += sh_k[tid + s]; sh_s[tid] = ssq_merge(sh_s[tid], sh_s[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->total = sh_t[0]; st->ssq = sh_s[0]; st->peak = sh_p[0];\n"
        "        atomic_store_explicit(&st->count, sh_k[0], memory_order_relaxed);\n"
        "        float rms = (span > 0u && sh_s[0].sc > 0.0f)\n"
        "            ? (sh_s[0].sc * sqrt(sh_s[0].ss / float(span))) : 0.0f;\n"
        "        if (p.has_sum != 0u) {\n"
        "            write_summary_words(sum_out, sf, sh_t[0], rms, sh_p[0], span, sh_k[0]);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Part 2: Op 3 (Lomb-Scargle Direct + FFT + Baluev) & Op 4 (Single-CB DMD/SSA)
// ---------------------------------------------------------------------------

static NSString *ts_metal_source_part2(void)
{
    static const char src[] =
        "// ---- Op 3: Unevenly-Sampled Lomb-Scargle Periodogram ----\n"
        "static inline float gpu_lgamma(float x) {\n"
        "    // Lanczos approximation (g = 7, 9-term, accurate to ~1e-7 in f32)\n"
        "    const float c[9] = {\n"
        "        0.99999999999980993f, 676.5203681218851f, -1259.1392167224028f,\n"
        "        771.32342877765313f, -176.61502916214059f, 12.507343278686905f,\n"
        "        -0.13857109526572012f, 9.9843695780195716e-6f, 1.5056327351493116e-7f\n"
        "    };\n"
        "    float z = x - 1.0f;\n"
        "    float a = c[0];\n"
        "    for (int i = 1; i < 9; i++) a += c[i] / (z + float(i));\n"
        "    float t = z + 7.5f;\n"
        "    return 0.91893853320467274f + (z + 0.5f) * log(t) - t + log(a);\n"
        "}\n"
        "\n"
        "static inline float ls_power_f(float C, float S, float YC, float YS,\n"
        "                               float CC, float CS, uint norm) {\n"
        "    float SS = 1.0f - CC;\n"
        "    float hCC = CC, hSS = SS, hCS = CS;\n"
        "    if (norm == 0u) {\n"
        "        hCC = fma(-C, C, hCC);\n"
        "        hSS = fma(-S, S, hSS);\n"
        "        hCS = fma(-C, S, hCS);\n"
        "    }\n"
        "    float th = 0.5f * atan2(2.0f * hCS, hCC - hSS);\n"
        "    float st, ct;\n"
        "    st = sincos(th, ct);\n"
        "    float lam1 = ct * ct * hCC + 2.0f * ct * st * hCS + st * st * hSS;\n"
        "    float lam2 = st * st * hCC - 2.0f * ct * st * hCS + ct * ct * hSS;\n"
        "    float u1 = fma(ct, YC, st * YS);\n"
        "    float u2 = fma(-st, YC, ct * YS);\n"
        "    float p = 0.0f;\n"
        "    if (lam1 > 1e-7f) p += (u1 * u1) / lam1;\n"
        "    if (lam2 > 1e-7f) p += (u2 * u2) / lam2;\n"
        "    if (!isfinite(p) || p < 0.0f) p = 0.0f;\n"
        "    if (p > 1.0f) p = 1.0f;\n"
        "    return p;\n"
        "}\n"
        "\n"
        "kernel void ts_ls_check_freqs(device const float *freqs [[buffer(0)]],\n"
        "                              device float4 *fmeta_out [[buffer(1)]],\n"
        "                              device TsStat *st [[buffer(2)]],\n"
        "                              constant TsLsP &p [[buffer(3)]],\n"
        "                              uint tid [[thread_position_in_threadgroup]]) {\n"
        "    uint bad = 0u;\n"
        "    float wmax = 0.0f;\n"
        "    for (uint k = tid; k < p.n_freqs; k += 256u) {\n"
        "        float v = freqs[k];\n"
        "        if (!isfinite(v)) bad = 1u;\n"
        "        else wmax = max(wmax, fabs(v));\n"
        "    }\n"
        "    threadgroup uint sh_b[256]; threadgroup float sh_w[256];\n"
        "    sh_b[tid] = bad; sh_w[tid] = wmax;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) { sh_b[tid] |= sh_b[tid + s]; sh_w[tid] = max(sh_w[tid], sh_w[tid + s]); }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (sh_b[0] != 0u) { set_st(st, ST_NONFINITE); fmeta_out[0] = float4(0.0f); return; }\n"
        "        float w0 = 0.0f, dw = 0.0f, uflag = 0.0f;\n"
        "        if (p.n_freqs >= 4u) {\n"
        "            w0 = freqs[0]; dw = freqs[1] - w0;\n"
        "            if (dw > 0.0f && w0 >= 0.0f) {\n"
        "                float tol = 1e-4f * dw;\n"
        "                bool ok = true;\n"
        "                for (uint k = 2u; k < p.n_freqs; k++) {\n"
        "                    float pred = fma(float(k), dw, w0);\n"
        "                    if (fabs(freqs[k] - pred) > tol * (1.0f + float(k) * 1e-3f)) { ok = false; break; }\n"
        "                }\n"
        "                if (ok) uflag = 1.0f;\n"
        "            }\n"
        "        }\n"
        "        fmeta_out[0] = float4(sh_w[0] * INV_TWO_PI, w0, dw, uflag);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Per-series validation (NONFINITE > RANGE), normalization, centered ts, var_t\n"
        "// bmeta_out[b_rel] = float4(var_t, is_flat, 0, 0)\n"
        "kernel void ts_ls_prep(device const float *times [[buffer(0)]],\n"
        "                       device const float *values [[buffer(1)]],\n"
        "                       device const float *weights [[buffer(2)]],\n"
        "                       device float *ts_out [[buffer(3)]],\n"
        "                       device float *yn_out [[buffer(4)]],\n"
        "                       device float *wn_out [[buffer(5)]],\n"
        "                       device float4 *bmeta_out [[buffer(6)]],\n"
        "                       device TsStat *st [[buffer(7)]],\n"
        "                       constant TsLsP &p [[buffer(8)]],\n"
        "                       uint b_rel [[threadgroup_position_in_grid]],\n"
        "                       uint tid [[thread_position_in_threadgroup]]) {\n"
        "    const uint b = p.b_start + b_rel;\n"
        "    if (b >= p.b_end) return;\n"
        "    const uint n = p.len;\n"
        "    device const float *tb = (p.shared_t != 0u) ? times : (times + (ulong)b * (ulong)n);\n"
        "    device const float *yb = values + (ulong)b * (ulong)n;\n"
        "    device const float *wb = (p.has_w != 0u) ? (weights + (ulong)b * (ulong)n) : nullptr;\n"
        "    uint sf_loc = 0u;\n"
        "    float2 wsum = float2(0.0f, 0.0f);\n"
        "    for (uint i = tid; i < n; i += 256u) {\n"
        "        float ti = tb[i], yi = yb[i];\n"
        "        if (!isfinite(ti) || !isfinite(yi)) sf_loc |= ST_NONFINITE;\n"
        "        if (p.has_w != 0u) {\n"
        "            float wi = wb[i];\n"
        "            if (!isfinite(wi)) sf_loc |= ST_NONFINITE;\n"
        "            else if (wi < 0.0f) sf_loc |= ST_RANGE;\n"
        "            else wsum = df_add(wsum, df_make(wi));\n"
        "        }\n"
        "    }\n"
        "    threadgroup uint sh_sf[256]; threadgroup float2 sh_a[256], sh_b[256];\n"
        "    sh_sf[tid] = sf_loc; sh_a[tid] = wsum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_sf[tid] |= sh_sf[tid + s];\n"
        "            sh_a[tid] = df_add(sh_a[tid], sh_a[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float2 W = (p.has_w != 0u) ? sh_a[0] : df_make(float(n));\n"
        "    uint sf_all = sh_sf[0];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (p.has_w != 0u && !(W.x + W.y > 0.0f)) sf_all |= ST_RANGE;\n"
        "    if (sf_all != 0u) {\n"
        "        if (tid == 0u) { set_st(st, sf_all); bmeta_out[b_rel] = float4(0.0f, 1.0f, 0.0f, 0.0f); }\n"
        "        return;\n"
        "    }\n"
        "    float2 tm = float2(0.0f, 0.0f), ym = float2(0.0f, 0.0f);\n"
        "    device float *w_dst = wn_out + (ulong)b_rel * (ulong)n;\n"
        "    for (uint i = tid; i < n; i += 256u) {\n"
        "        float wi = (p.has_w != 0u) ? wb[i] : 1.0f;\n"
        "        float2 wn = df_div(df_make(wi), W);\n"
        "        w_dst[i] = wn.x + wn.y;\n"
        "        tm = df_add(tm, df_mul(wn, df_make(tb[i])));\n"
        "        ym = df_add(ym, df_mul(wn, df_make(yb[i])));\n"
        "    }\n"
        "    sh_a[tid] = tm; sh_b[tid] = ym;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_a[tid] = df_add(sh_a[tid], sh_a[tid + s]);\n"
        "            sh_b[tid] = df_add(sh_b[tid], sh_b[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float2 t_mean = sh_a[0], y_mean = sh_b[0];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    device float *t_dst = ts_out + (ulong)b_rel * (ulong)n;\n"
        "    device float *y_dst = yn_out + (ulong)b_rel * (ulong)n;\n"
        "    float2 vt = float2(0.0f, 0.0f);\n"
        "    float ymax = 0.0f;\n"
        "    for (uint i = tid; i < n; i += 256u) {\n"
        "        float2 dt = df_sub(df_make(tb[i]), t_mean);\n"
        "        float2 dy = df_sub(df_make(yb[i]), y_mean);\n"
        "        float dtf = dt.x + dt.y, dyf = dy.x + dy.y;\n"
        "        t_dst[i] = dtf;\n"
        "        y_dst[i] = dyf;\n"
        "        vt = df_add(vt, df_mul(df_make(w_dst[i]), df_mul(dt, dt)));\n"
        "        ymax = max(ymax, fabs(dyf));\n"
        "    }\n"
        "    threadgroup float sh_ym[256];\n"
        "    sh_a[tid] = vt; sh_ym[tid] = ymax;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_a[tid] = df_add(sh_a[tid], sh_a[tid + s]);\n"
        "            sh_ym[tid] = max(sh_ym[tid], sh_ym[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float var_t = max(sh_a[0].x + sh_a[0].y, 0.0f);\n"
        "    float ym_all = sh_ym[0];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 yys = float2(0.0f, 0.0f);\n"
        "    if (ym_all > 0.0f) {\n"
        "        for (uint i = tid; i < n; i += 256u) {\n"
        "            float r = y_dst[i] / ym_all;\n"
        "            yys = df_add(yys, df_make(w_dst[i] * r * r));\n"
        "        }\n"
        "    }\n"
        "    sh_a[tid] = yys;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) sh_a[tid] = df_add(sh_a[tid], sh_a[tid + s]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float sig_y = (ym_all > 0.0f) ? (ym_all * sqrt(max(sh_a[0].x + sh_a[0].y, 0.0f))) : 0.0f;\n"
        "    bool flat = !(sig_y > 0.0f) || sig_y <= 1e-7f * fabs(y_mean.x);\n"
        "    if (!flat) {\n"
        "        for (uint i = tid; i < n; i += 256u) y_dst[i] = y_dst[i] / sig_y;\n"
        "    } else {\n"
        "        for (uint i = tid; i < n; i += 256u) y_dst[i] = 0.0f;\n"
        "    }\n"
        "    if (tid == 0u) bmeta_out[b_rel] = float4(var_t, flat ? 1.0f : 0.0f, 0.0f, 0.0f);\n"
        "}\n"
        "\n"
        "static inline float ts_fast_sincos(float om, float t, thread float &c_out) {\n"
        "    float2 ph_df = df_two_prod(om, t);\n"
        "    if (fabs(ph_df.x) < 65536.0f) {\n"
        "        const float INV_PIO2 = 0.6366197723675814f;\n"
        "        const float PIO2_0 = 1.5703125f;\n"
        "        const float PIO2_1 = 4.8375129699707031e-4f;\n"
        "        const float PIO2_2 = 7.549789948768648e-8f;\n"
        "        float kf = rint(ph_df.x * INV_PIO2);\n"
        "        float r = fma(-kf, PIO2_0, ph_df.x) + ph_df.y;\n"
        "        r = fma(-kf, PIO2_1, r);\n"
        "        r = fma(-kf, PIO2_2, r);\n"
        "        float r2 = r * r;\n"
        "        float sp = fma(r2, 2.75573192e-6f, -1.98412698e-4f);\n"
        "        sp = fma(r2, sp, 8.33333333e-3f);\n"
        "        sp = fma(r2, sp, -1.66666667e-1f);\n"
        "        float sv0 = fma(r * r2, sp, r);\n"
        "        float cp = fma(r2, -2.75573192e-7f, 2.48015873e-5f);\n"
        "        cp = fma(r2, cp, -1.38888889e-3f);\n"
        "        cp = fma(r2, cp, 4.16666667e-2f);\n"
        "        cp = fma(r2, cp, -0.5f);\n"
        "        float cv0 = fma(r2, cp, 1.0f);\n"
        "        int q = int(kf) & 3;\n"
        "        bool sw = (q & 1) != 0;\n"
        "        float sv = sw ? cv0 : sv0;\n"
        "        float cv = sw ? sv0 : cv0;\n"
        "        if ((q & 2) != 0) sv = -sv;\n"
        "        if (((q + 1) & 2) != 0) cv = -cv;\n"
        "        c_out = cv;\n"
        "        return sv;\n"
        "    }\n"
        "    float kr = rint(ph_df.x * INV_TWO_PI);\n"
        "    float rem = fma(-kr, TWO_PI_LO, fma(-kr, TWO_PI_HI, ph_df.x) + ph_df.y);\n"
        "    return sincos(rem, c_out);\n"
        "}\n"
        "\n"
        "// Zero-materialization SRAM-tiled direct Lomb-Scargle: 256 freqs/TG, 256 samples/tile\n"
        "kernel void ts_ls_direct(device const float *ts_in [[buffer(0)]],\n"
        "                         device const float *yn_in [[buffer(1)]],\n"
        "                         device const float *wn_in [[buffer(2)]],\n"
        "                         device const float *freqs [[buffer(3)]],\n"
        "                         device const float4 *bmeta [[buffer(4)]],\n"
        "                         device float *power_out [[buffer(5)]],\n"
        "                         device TsStat *st [[buffer(6)]],\n"
        "                         constant TsLsP &p [[buffer(7)]],\n"
        "                         uint2 tg_pos [[threadgroup_position_in_grid]],\n"
        "                         uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint b_rel = tg_pos.y;\n"
        "    const uint b = p.b_start + b_rel;\n"
        "    const uint k = tg_pos.x * 256u + tid;\n"
        "    if (b >= p.b_end) return;\n"
        "    const bool active = (k < p.n_freqs);\n"
        "    if (bmeta[b_rel].y != 0.0f) {\n"
        "        if (active) power_out[(ulong)b * (ulong)p.n_freqs + (ulong)k] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    const float om = active ? freqs[k] : 0.0f;\n"
        "    const uint n = p.len;\n"
        "    device const float *tb = ts_in + (ulong)b_rel * (ulong)n;\n"
        "    device const float *yb = yn_in + (ulong)b_rel * (ulong)n;\n"
        "    device const float *wb = wn_in + (ulong)b_rel * (ulong)n;\n"
        "    threadgroup float sh_t[256], sh_wy[256], sh_w[256];\n"
        "    float C = 0.0f, S = 0.0f, YC = 0.0f, YS = 0.0f, CC = 0.0f, CS = 0.0f;\n"
        "    for (uint i0 = 0u; i0 < n; i0 += 256u) {\n"
        "        uint cnt = min(256u, n - i0);\n"
        "        if (tid < cnt) {\n"
        "            float wi = wb[i0 + tid];\n"
        "            sh_t[tid] = tb[i0 + tid];\n"
        "            sh_w[tid] = wi;\n"
        "            sh_wy[tid] = wi * yb[i0 + tid];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (active) {\n"
        "            for (uint s = 0u; s < cnt; s++) {\n"
        "                float cv;\n"
        "                float sv = ts_fast_sincos(om, sh_t[s], cv);\n"
        "                float wi = sh_w[s], wy = sh_wy[s];\n"
        "                C = fma(wi, cv, C);\n"
        "                S = fma(wi, sv, S);\n"
        "                YC = fma(wy, cv, YC);\n"
        "                YS = fma(wy, sv, YS);\n"
        "                CC = fma(wi * cv, cv, CC);\n"
        "                CS = fma(wi * cv, sv, CS);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (active) {\n"
        "        power_out[(ulong)b * (ulong)p.n_freqs + (ulong)k] =\n"
        "            ls_power_f(C, S, YC, YS, CC, CS, p.norm);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ts_ls_shared_basis(device const float *ts_in [[buffer(0)]],\n"
        "                               device const float *freqs [[buffer(1)]],\n"
        "                               device float *c_mat [[buffer(2)]],\n"
        "                               device float *s_mat [[buffer(3)]],\n"
        "                               device float4 *f_stat [[buffer(4)]],\n"
        "                               device TsStat *st [[buffer(5)]],\n"
        "                               constant TsLsP &p [[buffer(6)]],\n"
        "                               uint k [[threadgroup_position_in_grid]],\n"
        "                               uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (k >= p.n_freqs) return;\n"
        "    const uint n = p.len;\n"
        "    const float om = freqs[k];\n"
        "    device float *cr = c_mat + (ulong)k * (ulong)n;\n"
        "    device float *sr = s_mat + (ulong)k * (ulong)n;\n"
        "    float lc = 0.0f, ls = 0.0f, lcc = 0.0f, lcs = 0.0f;\n"
        "    for (uint i = tid; i < n; i += 128u) {\n"
        "        float cv;\n"
        "        float sv = ts_fast_sincos(om, ts_in[i], cv);\n"
        "        cr[i] = cv;\n"
        "        sr[i] = sv;\n"
        "        lc += cv; ls += sv;\n"
        "        lcc = fma(cv, cv, lcc);\n"
        "        lcs = fma(cv, sv, lcs);\n"
        "    }\n"
        "    threadgroup float sh_c[128], sh_s[128], sh_cc[128], sh_cs[128];\n"
        "    sh_c[tid] = lc; sh_s[tid] = ls; sh_cc[tid] = lcc; sh_cs[tid] = lcs;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 64u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_c[tid] += sh_c[tid + s];\n"
        "            sh_s[tid] += sh_s[tid + s];\n"
        "            sh_cc[tid] += sh_cc[tid + s];\n"
        "            sh_cs[tid] += sh_cs[tid + s];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float inv_n = 1.0f / float(n);\n"
        "        f_stat[k] = float4(sh_c[0] * inv_n, sh_s[0] * inv_n,\n"
        "                           sh_cc[0] * inv_n, sh_cs[0] * inv_n);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pure simdgroup_matrix<float, 8, 8> SHARED_TIMES Lomb-Scargle GEMM (64x32 tile, 256 threads)\n"
        "kernel void ts_ls_shared_gemm(device const float *yn_in [[buffer(0)]],\n"
        "                              device const float *c_mat [[buffer(1)]],\n"
        "                              device const float *s_mat [[buffer(2)]],\n"
        "                              device const float4 *f_stat [[buffer(3)]],\n"
        "                              device const float4 *bmeta [[buffer(4)]],\n"
        "                              device float *power_out [[buffer(5)]],\n"
        "                              device TsStat *st [[buffer(6)]],\n"
        "                              constant TsLsP &p [[buffer(7)]],\n"
        "                              uint2 tg_pos [[threadgroup_position_in_grid]],\n"
        "                              uint tid [[thread_index_in_threadgroup]],\n"
        "                              uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint f0 = tg_pos.x * 32u;\n"
        "    const uint b_rel0 = tg_pos.y * 64u;\n"
        "    const uint span = p.b_end - p.b_start;\n"
        "    if (f0 >= p.n_freqs || b_rel0 >= span) return;\n"
        "    const uint n = p.len;\n"
        "    const float inv_n = 1.0f / float(n);\n"
        "    const uint LD = 36u;\n"
        "\n"
        "    alignas(16) threadgroup float sh_y[64u * 36u];\n"
        "    alignas(16) threadgroup float sh_c[32u * 36u];\n"
        "    alignas(16) threadgroup float sh_s[32u * 36u];\n"
        "    threadgroup float4 sh_fs[32];\n"
        "    if (tid < 32u) {\n"
        "        uint fk = f0 + tid;\n"
        "        sh_fs[tid] = (fk < p.n_freqs) ? f_stat[fk] : float4(0.0f);\n"
        "    }\n"
        "\n"
        "    simdgroup_matrix<float, 8, 8> yc_m[2][2], ys_m[2][2];\n"
        "    for (uint r = 0u; r < 2u; r++) {\n"
        "        for (uint c = 0u; c < 2u; c++) {\n"
        "            yc_m[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "            ys_m[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "        }\n"
        "    }\n"
        "    const uint sg_r = (sg_id >> 1u) * 16u;\n"
        "    const uint sg_c = (sg_id & 1u) * 16u;\n"
        "    const uint r_cs = tid >> 3u;\n"
        "    const uint c4_cs = (tid & 7u) << 2u;\n"
        "    const uint fk_cs = f0 + r_cs;\n"
        "    const bool n_vec = ((n & 3u) == 0u);\n"
        "\n"
        "    for (uint i0 = 0u; i0 < n; i0 += 32u) {\n"
        "        const uint cnt = min(32u, n - i0);\n"
        "        const bool full = (cnt == 32u) && n_vec;\n"
        "        // Load sh_y[64][32] (2 float4s per thread = 2048 floats)\n"
        "        for (uint p2 = 0u; p2 < 2u; p2++) {\n"
        "            uint ry = p2 * 32u + r_cs;\n"
        "            uint br = b_rel0 + ry;\n"
        "            if (full && br < span && bmeta[br].y == 0.0f) {\n"
        "                float4 v4 = *(device const float4 *)(yn_in + (ulong)br * (ulong)n + (ulong)(i0 + c4_cs)) * inv_n;\n"
        "                *(threadgroup float4 *)(sh_y + ry * LD + c4_cs) = v4;\n"
        "            } else {\n"
        "                bool ok = (br < span && bmeta[br].y == 0.0f);\n"
        "                for (uint d = 0u; d < 4u; d++) {\n"
        "                    uint s = c4_cs + d;\n"
        "                    sh_y[ry * LD + s] = (ok && s < cnt) ? (yn_in[(ulong)br * (ulong)n + (ulong)(i0 + s)] * inv_n) : 0.0f;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        // Load sh_c[32][32] and sh_s[32][32] (1 float4 each per thread)\n"
        "        if (full && fk_cs < p.n_freqs) {\n"
        "            ulong fi = (ulong)fk_cs * (ulong)n + (ulong)(i0 + c4_cs);\n"
        "            *(threadgroup float4 *)(sh_c + r_cs * LD + c4_cs) = *(device const float4 *)(c_mat + fi);\n"
        "            *(threadgroup float4 *)(sh_s + r_cs * LD + c4_cs) = *(device const float4 *)(s_mat + fi);\n"
        "        } else {\n"
        "            bool ok = (fk_cs < p.n_freqs);\n"
        "            for (uint d = 0u; d < 4u; d++) {\n"
        "                uint s = c4_cs + d;\n"
        "                ulong fi = (ulong)fk_cs * (ulong)n + (ulong)(i0 + s);\n"
        "                sh_c[r_cs * LD + s] = (ok && s < cnt) ? c_mat[fi] : 0.0f;\n"
        "                sh_s[r_cs * LD + s] = (ok && s < cnt) ? s_mat[fi] : 0.0f;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        for (uint ks = 0u; ks < 32u; ks += 8u) {\n"
        "            simdgroup_matrix<float, 8, 8> ma0, ma1, mc0, mc1, ms0, ms1;\n"
        "            simdgroup_load(ma0, sh_y + (sg_r + 0u) * LD + ks, LD);\n"
        "            simdgroup_load(ma1, sh_y + (sg_r + 8u) * LD + ks, LD);\n"
        "            simdgroup_load(mc0, sh_c + (sg_c + 0u) * LD + ks, LD, ulong2(0u, 0u), true);\n"
        "            simdgroup_load(mc1, sh_c + (sg_c + 8u) * LD + ks, LD, ulong2(0u, 0u), true);\n"
        "            simdgroup_load(ms0, sh_s + (sg_c + 0u) * LD + ks, LD, ulong2(0u, 0u), true);\n"
        "            simdgroup_load(ms1, sh_s + (sg_c + 8u) * LD + ks, LD, ulong2(0u, 0u), true);\n"
        "            simdgroup_multiply_accumulate(yc_m[0][0], ma0, mc0, yc_m[0][0]);\n"
        "            simdgroup_multiply_accumulate(yc_m[0][1], ma0, mc1, yc_m[0][1]);\n"
        "            simdgroup_multiply_accumulate(yc_m[1][0], ma1, mc0, yc_m[1][0]);\n"
        "            simdgroup_multiply_accumulate(yc_m[1][1], ma1, mc1, yc_m[1][1]);\n"
        "            simdgroup_multiply_accumulate(ys_m[0][0], ma0, ms0, ys_m[0][0]);\n"
        "            simdgroup_multiply_accumulate(ys_m[0][1], ma0, ms1, ys_m[0][1]);\n"
        "            simdgroup_multiply_accumulate(ys_m[1][0], ma1, ms0, ys_m[1][0]);\n"
        "            simdgroup_multiply_accumulate(ys_m[1][1], ma1, ms1, ys_m[1][1]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // Store yc_m -> sh_y[64*32] and ys_m -> sh_c+sh_s (2048 floats in sh_y + 2048 in sh_c/sh_s)\n"
        "    for (uint r = 0u; r < 2u; r++) {\n"
        "        for (uint c = 0u; c < 2u; c++) {\n"
        "            simdgroup_store(yc_m[r][c], sh_y + (sg_r + r * 8u) * 32u + (sg_c + c * 8u), 32u);\n"
        "        }\n"
        "    }\n"
        "    // Reuse sh_c[0..1023] for rows 0..31 of ys and sh_s[0..1023] for rows 32..63 of ys\n"
        "    threadgroup float *ys_dst = (sg_r < 32u) ? (sh_c + sg_r * 32u) : (sh_s + (sg_r - 32u) * 32u);\n"
        "    for (uint r = 0u; r < 2u; r++) {\n"
        "        for (uint c = 0u; c < 2u; c++) {\n"
        "            simdgroup_store(ys_m[r][c], ys_dst + (r * 8u) * 32u + (sg_c + c * 8u), 32u);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint idx = tid; idx < 2048u; idx += 256u) {\n"
        "        uint r = idx >> 5u, c = idx & 31u;\n"
        "        uint br = b_rel0 + r, fk = f0 + c;\n"
        "        if (br < span && fk < p.n_freqs) {\n"
        "            float4 fs = sh_fs[c];\n"
        "            float ys_v = (r < 32u) ? sh_c[r * 32u + c] : sh_s[(r - 32u) * 32u + c];\n"
        "            float pv = (bmeta[br].y != 0.0f) ? 0.0f\n"
        "                : ls_power_f(fs.x, fs.y, sh_y[idx], ys_v, fs.z, fs.w, p.norm);\n"
        "            power_out[(ulong)(p.b_start + br) * (ulong)p.n_freqs + (ulong)fk] = pv;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused zero-materialization SHARED_TIMES simdgroup_matrix Lomb-Scargle:\n"
        "// 128 threads (4 simdgroups) compute a 32-series x 32-freq output tile using\n"
        "// G16 simdgroup_matrix<float, 8, 8> MMA with on-the-fly trig in 14 KiB SRAM.\n"
        "kernel void ts_ls_direct_shared(device const float *ts_in [[buffer(0)]],\n"
        "                                device const float *yn_in [[buffer(1)]],\n"
        "                                device const float *freqs [[buffer(2)]],\n"
        "                                device const float4 *bmeta [[buffer(3)]],\n"
        "                                device float *power_out [[buffer(4)]],\n"
        "                                device TsStat *st [[buffer(5)]],\n"
        "                                constant TsLsP &p [[buffer(6)]],\n"
        "                                uint2 tg_pos [[threadgroup_position_in_grid]],\n"
        "                                uint tid [[thread_index_in_threadgroup]],\n"
        "                                uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint f0 = tg_pos.x * 32u;\n"
        "    const uint b_rel0 = tg_pos.y * 32u;\n"
        "    const uint span = p.b_end - p.b_start;\n"
        "    if (f0 >= p.n_freqs || b_rel0 >= span) return;\n"
        "    const uint n = p.len;\n"
        "    const float inv_n = 1.0f / float(n);\n"
        "\n"
        "    threadgroup float sh_y[1024];\n"
        "    threadgroup float sh_c[1024];\n"
        "    threadgroup float sh_s[1024];\n"
        "    threadgroup float sh_t[32];\n"
        "    threadgroup float sh_f[32];\n"
        "    threadgroup float sh_red[4][128];\n"
        "    if (tid < 32u) {\n"
        "        uint fk = f0 + tid;\n"
        "        sh_f[tid] = (fk < p.n_freqs) ? freqs[fk] : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    const uint f_loc = tid & 31u;\n"
        "    const uint q_idx = tid >> 5u;\n"
        "    const float om = sh_f[f_loc];\n"
        "    float loc_c = 0.0f, loc_s = 0.0f, loc_cc = 0.0f, loc_cs = 0.0f;\n"
        "\n"
        "    simdgroup_matrix<float, 8, 8> yc_m[2][2], ys_m[2][2];\n"
        "    for (uint r = 0u; r < 2u; r++) {\n"
        "        for (uint c = 0u; c < 2u; c++) {\n"
        "            yc_m[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "            ys_m[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "        }\n"
        "    }\n"
        "    const uint sg_r = (sg_id >> 1u) * 16u;\n"
        "    const uint sg_c = (sg_id & 1u) * 16u;\n"
        "\n"
        "    for (uint i0 = 0u; i0 < n; i0 += 32u) {\n"
        "        const uint cnt = min(32u, n - i0);\n"
        "        if (tid < 32u) sh_t[tid] = (tid < cnt) ? ts_in[i0 + tid] : 0.0f;\n"
        "        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "            uint r = idx >> 5u, s = idx & 31u;\n"
        "            uint br = b_rel0 + r;\n"
        "            float v = 0.0f;\n"
        "            if (br < span && s < cnt && bmeta[br].y == 0.0f) {\n"
        "                v = yn_in[(ulong)br * (ulong)n + (ulong)(i0 + s)] * inv_n;\n"
        "            }\n"
        "            sh_y[idx] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        const uint s_beg = q_idx * 8u;\n"
        "        for (uint s = s_beg; s < s_beg + 8u; s++) {\n"
        "            float cv = 0.0f, sv = 0.0f;\n"
        "            if (s < cnt) {\n"
        "                sv = ts_fast_sincos(om, sh_t[s], cv);\n"
        "                loc_c += cv; loc_s += sv;\n"
        "                loc_cc = fma(cv, cv, loc_cc);\n"
        "                loc_cs = fma(cv, sv, loc_cs);\n"
        "            }\n"
        "            sh_c[s * 32u + f_loc] = cv;\n"
        "            sh_s[s * 32u + f_loc] = sv;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        for (uint ks = 0u; ks < 32u; ks += 8u) {\n"
        "            simdgroup_matrix<float, 8, 8> ma0, ma1, mc0, mc1, ms0, ms1;\n"
        "            simdgroup_load(ma0, sh_y + (sg_r + 0u) * 32u + ks, 32u);\n"
        "            simdgroup_load(ma1, sh_y + (sg_r + 8u) * 32u + ks, 32u);\n"
        "            simdgroup_load(mc0, sh_c + ks * 32u + (sg_c + 0u), 32u);\n"
        "            simdgroup_load(mc1, sh_c + ks * 32u + (sg_c + 8u), 32u);\n"
        "            simdgroup_load(ms0, sh_s + ks * 32u + (sg_c + 0u), 32u);\n"
        "            simdgroup_load(ms1, sh_s + ks * 32u + (sg_c + 8u), 32u);\n"
        "            simdgroup_multiply_accumulate(yc_m[0][0], ma0, mc0, yc_m[0][0]);\n"
        "            simdgroup_multiply_accumulate(yc_m[0][1], ma0, mc1, yc_m[0][1]);\n"
        "            simdgroup_multiply_accumulate(yc_m[1][0], ma1, mc0, yc_m[1][0]);\n"
        "            simdgroup_multiply_accumulate(yc_m[1][1], ma1, mc1, yc_m[1][1]);\n"
        "            simdgroup_multiply_accumulate(ys_m[0][0], ma0, ms0, ys_m[0][0]);\n"
        "            simdgroup_multiply_accumulate(ys_m[0][1], ma0, ms1, ys_m[0][1]);\n"
        "            simdgroup_multiply_accumulate(ys_m[1][0], ma1, ms0, ys_m[1][0]);\n"
        "            simdgroup_multiply_accumulate(ys_m[1][1], ma1, ms1, ys_m[1][1]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    sh_red[0][tid] = loc_c;\n"
        "    sh_red[1][tid] = loc_s;\n"
        "    sh_red[2][tid] = loc_cc;\n"
        "    sh_red[3][tid] = loc_cs;\n"
        "    for (uint r = 0u; r < 2u; r++) {\n"
        "        for (uint c = 0u; c < 2u; c++) {\n"
        "            simdgroup_store(yc_m[r][c], sh_c + (sg_r + r * 8u) * 32u + (sg_c + c * 8u), 32u);\n"
        "            simdgroup_store(ys_m[r][c], sh_s + (sg_r + r * 8u) * 32u + (sg_c + c * 8u), 32u);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    if (tid < 32u) {\n"
        "        sh_red[0][tid] = (sh_red[0][tid] + sh_red[0][tid + 32u] + sh_red[0][tid + 64u] + sh_red[0][tid + 96u]) * inv_n;\n"
        "        sh_red[1][tid] = (sh_red[1][tid] + sh_red[1][tid + 32u] + sh_red[1][tid + 64u] + sh_red[1][tid + 96u]) * inv_n;\n"
        "        sh_red[2][tid] = (sh_red[2][tid] + sh_red[2][tid + 32u] + sh_red[2][tid + 64u] + sh_red[2][tid + 96u]) * inv_n;\n"
        "        sh_red[3][tid] = (sh_red[3][tid] + sh_red[3][tid + 32u] + sh_red[3][tid + 64u] + sh_red[3][tid + 96u]) * inv_n;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "        uint r = idx >> 5u, c = idx & 31u;\n"
        "        uint br = b_rel0 + r, fk = f0 + c;\n"
        "        if (br < span && fk < p.n_freqs) {\n"
        "            float pv = (bmeta[br].y != 0.0f) ? 0.0f\n"
        "                : ls_power_f(sh_red[0][c], sh_red[1][c], sh_c[idx], sh_s[idx],\n"
        "                             sh_red[2][c], sh_red[3][c], p.norm);\n"
        "            power_out[(ulong)(p.b_start + br) * (ulong)p.n_freqs + (ulong)fk] = pv;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Press-Rybicki 6-point Lagrange extirpolation into 3 complex FFT grids\n"
        "kernel void ts_ls_fft_extirp(device const float *ts_in [[buffer(0)]],\n"
        "                             device const float *yn_in [[buffer(1)]],\n"
        "                             device const float *wn_in [[buffer(2)]],\n"
        "                             device const float4 *fmeta [[buffer(3)]],\n"
        "                             device const float4 *bmeta [[buffer(4)]],\n"
        "                             device float2 *g_yc [[buffer(5)]],\n"
        "                             device float2 *g_c1 [[buffer(6)]],\n"
        "                             device float2 *g_c2 [[buffer(7)]],\n"
        "                             device TsStat *st [[buffer(8)]],\n"
        "                             constant TsLsP &p [[buffer(9)]],\n"
        "                             uint b_rel [[threadgroup_position_in_grid]],\n"
        "                             uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (p.b_start + b_rel >= p.b_end || bmeta[b_rel].y != 0.0f) return;\n"
        "    if (tid != 0u) return;\n"
        "    const uint n = p.len, M = p.m_fft, mask = M - 1u;\n"
        "    const float w0 = fmeta[0].y, dw = fmeta[0].z;\n"
        "    const float inv_dt = float(M) * dw * INV_TWO_PI;\n"
        "    device const float *tb = ts_in + (ulong)b_rel * (ulong)n;\n"
        "    device const float *yb = yn_in + (ulong)b_rel * (ulong)n;\n"
        "    device const float *wb = wn_in + (ulong)b_rel * (ulong)n;\n"
        "    device float2 *oyc = g_yc + (ulong)b_rel * (ulong)M;\n"
        "    device float2 *oc1 = g_c1 + (ulong)b_rel * (ulong)M;\n"
        "    device float2 *oc2 = g_c2 + (ulong)b_rel * (ulong)M;\n"
        "    const float inv_den[6] = {-1.0f/120.0f, 1.0f/24.0f, -1.0f/12.0f, 1.0f/12.0f, -1.0f/24.0f, 1.0f/120.0f};\n"
        "    for (uint i = 0u; i < n; i++) {\n"
        "        float ti = tb[i], wi = wb[i], wy = wi * yb[i];\n"
        "        float s0, c0;\n"
        "        s0 = sincos(w0 * ti, c0);\n"
        "        float u = fmod(ti * inv_dt, float(M));\n"
        "        if (u < 0.0f) u += float(M);\n"
        "        int j0 = int(floor(u)) - 2;\n"
        "        float d = u - float(j0 + 2);\n"
        "        if (fabs(d) < 1e-6f) {\n"
        "            uint idx = uint(j0 + 2) & mask;\n"
        "            oyc[idx] += float2(wy * c0, wy * s0);\n"
        "            if (p.norm == 0u) oc1[idx] += float2(wi * c0, wi * s0);\n"
        "        } else {\n"
        "            float dx[6] = {d+2.0f, d+1.0f, d, d-1.0f, d-2.0f, d-3.0f};\n"
        "            float prod = dx[0]*dx[1]*dx[2]*dx[3]*dx[4]*dx[5];\n"
        "            for (int m = 0; m < 6; m++) {\n"
        "                float w = (prod / dx[m]) * inv_den[m];\n"
        "                uint idx = uint(j0 + m) & mask;\n"
        "                oyc[idx] += float2(wy * c0 * w, wy * s0 * w);\n"
        "                if (p.norm == 0u) oc1[idx] += float2(wi * c0 * w, wi * s0 * w);\n"
        "            }\n"
        "        }\n"
        "        float c20 = c0 * c0 - s0 * s0, s20 = 2.0f * c0 * s0;\n"
        "        float u2 = fmod(2.0f * u, float(M));\n"
        "        if (u2 < 0.0f) u2 += float(M);\n"
        "        int j2 = int(floor(u2)) - 2;\n"
        "        float d2 = u2 - float(j2 + 2);\n"
        "        if (fabs(d2) < 1e-6f) {\n"
        "            uint idx = uint(j2 + 2) & mask;\n"
        "            oc2[idx] += float2(wi * c20, wi * s20);\n"
        "        } else {\n"
        "            float dx[6] = {d2+2.0f, d2+1.0f, d2, d2-1.0f, d2-2.0f, d2-3.0f};\n"
        "            float prod = dx[0]*dx[1]*dx[2]*dx[3]*dx[4]*dx[5];\n"
        "            for (int m = 0; m < 6; m++) {\n"
        "                float w = (prod / dx[m]) * inv_den[m];\n"
        "                uint idx = uint(j2 + m) & mask;\n"
        "                oc2[idx] += float2(wi * c20 * w, wi * s20 * w);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Parallel batched radix-2 C2C FFT stage (used by Lomb-Scargle FFT and large-lag ACF)\n"
        "kernel void ts_fft_bitrev(device const float2 *src [[buffer(0)]],\n"
        "                          device float2 *dst [[buffer(1)]],\n"
        "                          constant uint4 &fp [[buffer(2)]],\n"
        "                          uint2 gid [[thread_position_in_grid]]) {\n"
        "    const uint M = fp.x, logM = fp.y, n_batch = fp.z;\n"
        "    if (gid.y >= n_batch || gid.x >= M) return;\n"
        "    uint rev = reverse_bits(gid.x) >> (32u - logM);\n"
        "    ulong base = (ulong)gid.y * (ulong)M;\n"
        "    dst[base + rev] = src[base + gid.x];\n"
        "}\n"
        "\n"
        "kernel void ts_fft_stage(device float2 *buf [[buffer(0)]],\n"
        "                         constant uint4 &sp [[buffer(1)]],\n"
        "                         uint2 gid [[thread_position_in_grid]]) {\n"
        "    const uint M = sp.x, half_len = sp.y, n_batch = sp.z;\n"
        "    const float sign = (sp.w != 0u) ? 1.0f : -1.0f;\n"
        "    const uint half_M = M >> 1u;\n"
        "    if (gid.y >= n_batch || gid.x >= half_M) return;\n"
        "    uint len = half_len << 1u;\n"
        "    uint grp = gid.x / half_len;\n"
        "    uint j = gid.x % half_len;\n"
        "    ulong base = (ulong)gid.y * (ulong)M;\n"
        "    ulong u = base + (ulong)(grp * len + j);\n"
        "    ulong v = u + (ulong)half_len;\n"
        "    float ang = sign * (2.0f * PI_F * float(j) / float(len));\n"
        "    float wi, wr;\n"
        "    wi = sincos(ang, wr);\n"
        "    float2 a = buf[u], b = buf[v];\n"
        "    float2 t = float2(fma(b.x, wr, -b.y * wi), fma(b.x, wi, b.y * wr));\n"
        "    buf[u] = a + t;\n"
        "    buf[v] = a - t;\n"
        "}\n"
        "\n"
        "kernel void ts_ls_fft_eval(device const float2 *g_yc [[buffer(0)]],\n"
        "                           device const float2 *g_c1 [[buffer(1)]],\n"
        "                           device const float2 *g_c2 [[buffer(2)]],\n"
        "                           device const float4 *bmeta [[buffer(3)]],\n"
        "                           device float *power_out [[buffer(4)]],\n"
        "                           device TsStat *st [[buffer(5)]],\n"
        "                           constant TsLsP &p [[buffer(6)]],\n"
        "                           uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint b_rel = gid.y, k = gid.x;\n"
        "    const uint b = p.b_start + b_rel;\n"
        "    if (b >= p.b_end || k >= p.n_freqs) return;\n"
        "    ulong out_i = (ulong)b * (ulong)p.n_freqs + (ulong)k;\n"
        "    if (bmeta[b_rel].y != 0.0f) { power_out[out_i] = 0.0f; return; }\n"
        "    ulong gi = (ulong)b_rel * (ulong)p.m_fft + (ulong)k;\n"
        "    float2 yc = g_yc[gi], c1 = (p.norm == 0u) ? g_c1[gi] : float2(0.0f), c2 = g_c2[gi];\n"
        "    power_out[out_i] = ls_power_f(c1.x, c1.y, yc.x, yc.y, 0.5f * (1.0f + c2.x), 0.5f * c2.y, p.norm);\n"
        "}\n"
        "\n"
        "static inline float gpu_log1p(float x) {\n"
        "    if (fabs(x) < 1e-3f) {\n"
        "        return x * fma(x, fma(x, fma(x, -0.25f, 1.0f / 3.0f), -0.5f), 1.0f);\n"
        "    }\n"
        "    return log(1.0f + x);\n"
        "}\n"
        "\n"
        "static inline float gpu_expm1(float x) {\n"
        "    if (fabs(x) < 1e-3f) {\n"
        "        return x * fma(x, fma(x, fma(x, 1.0f / 24.0f, 1.0f / 6.0f), 0.5f), 1.0f);\n"
        "    }\n"
        "    return exp(x) - 1.0f;\n"
        "}\n"
        "\n"
        "kernel void ts_ls_peak_fap(device const float *power_out [[buffer(0)]],\n"
        "                           device const float *freqs [[buffer(1)]],\n"
        "                           device const float4 *fmeta [[buffer(2)]],\n"
        "                           device const float4 *bmeta [[buffer(3)]],\n"
        "                           device float *pf_out [[buffer(4)]],\n"
        "                           device float *pp_out [[buffer(5)]],\n"
        "                           device float *fap_out [[buffer(6)]],\n"
        "                           device float *pp_tmp [[buffer(7)]],\n"
        "                           device TsStat *st [[buffer(8)]],\n"
        "                           constant TsLsP &p [[buffer(9)]],\n"
        "                           uint b_rel [[threadgroup_position_in_grid]],\n"
        "                           uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint b = p.b_start + b_rel;\n"
        "    if (b >= p.b_end) return;\n"
        "    device const float *pb = power_out + (ulong)b * (ulong)p.n_freqs;\n"
        "    float bp = -1.0f; uint bk = 0u;\n"
        "    for (uint k = tid; k < p.n_freqs; k += 256u) {\n"
        "        float v = pb[k];\n"
        "        if (v > bp || (v == bp && k < bk)) { bp = v; bk = k; }\n"
        "    }\n"
        "    threadgroup float sh_p[256]; threadgroup uint sh_k[256];\n"
        "    sh_p[tid] = bp; sh_k[tid] = bk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            float op = sh_p[tid + s]; uint ok = sh_k[tid + s];\n"
        "            if (op > sh_p[tid] || (op == sh_p[tid] && ok < sh_k[tid])) {\n"
        "                sh_p[tid] = op; sh_k[tid] = ok;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float z = max(sh_p[0], 0.0f);\n"
        "        pp_tmp[b_rel] = z;\n"
        "        if (p.has_pf != 0u) pf_out[b] = freqs[sh_k[0]];\n"
        "        if (p.has_pp != 0u) pp_out[b] = z;\n"
        "        if (p.has_fap != 0u) {\n"
        "            float fap = 1.0f;\n"
        "            if (z >= 1.0f) fap = 0.0f;\n"
        "            else if (z > 0.0f) {\n"
        "                float nu = (p.norm == 0u) ? float(p.len - 3u) : float(p.len - 2u);\n"
        "                if (nu <= 1.0f) fap = 1.0f - z;\n"
        "                else {\n"
        "                    float l1mz = gpu_log1p(-z);\n"
        "                    float lp = 0.5f * nu * l1mz;\n"
        "                    float ps = (lp < -87.0f) ? 0.0f : exp(lp);\n"
        "                    float W = fmeta[0].x * sqrt(4.0f * PI_F * max(bmeta[b_rel].x, 0.0f));\n"
        "                    float lgr = gpu_lgamma(0.5f * nu) - gpu_lgamma(0.5f * (nu - 1.0f));\n"
        "                    float tau = 0.0f;\n"
        "                    if (W > 0.0f) {\n"
        "                        float lt = log(W) + lgr + 0.5f * log(z) + 0.5f * (nu - 1.0f) * l1mz;\n"
        "                        tau = (lt < -87.0f) ? 0.0f : exp(lt);\n"
        "                    }\n"
        "                    if (ps >= 1.0f) fap = 1.0f;\n"
        "                    else {\n"
        "                        float expo = gpu_log1p(-ps) - tau;\n"
        "                        fap = (expo < -85.0f) ? 1.0f : clamp(-gpu_expm1(expo), 0.0f, 1.0f);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            fap_out[b] = fap;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ts_ls_summary(device const float *power_out [[buffer(0)]],\n"
        "                          device const float *pp_tmp [[buffer(1)]],\n"
        "                          device TsStat *st [[buffer(2)]],\n"
        "                          device uint *sum_out [[buffer(3)]],\n"
        "                          constant TsLsP &p [[buffer(4)]],\n"
        "                          uint tid [[thread_position_in_threadgroup]]) {\n"
        "    uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    const uint span = p.b_end - p.b_start;\n"
        "    const ulong n_el = (ulong)span * (ulong)p.n_freqs;\n"
        "    const ulong base = (ulong)p.b_start * (ulong)p.n_freqs;\n"
        "    TsSsq acc = {0.0f, 0.0f}; float pk = 0.0f, sp = 0.0f;\n"
        "    if (sf == 0u) {\n"
        "        for (ulong i = tid; i < n_el; i += 256ull) {\n"
        "            float v = power_out[base + i];\n"
        "            if (isfinite(v)) { acc = ssq_add(acc, v); pk = max(pk, fabs(v)); }\n"
        "        }\n"
        "        for (uint b = tid; b < span; b += 256u) sp += pp_tmp[b];\n"
        "    }\n"
        "    threadgroup TsSsq sh_s[256]; threadgroup float sh_p[256], sh_sp[256];\n"
        "    sh_s[tid] = acc; sh_p[tid] = pk; sh_sp[tid] = sp;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_s[tid] = ssq_merge(sh_s[tid], sh_s[tid + s]);\n"
        "            sh_p[tid] = max(sh_p[tid], sh_p[tid + s]);\n"
        "            sh_sp[tid] += sh_sp[tid + s];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->total = sh_sp[0]; st->ssq = sh_s[0]; st->peak = sh_p[0];\n"
        "        float rms = (n_el > 0ull && sh_s[0].sc > 0.0f)\n"
        "            ? (sh_s[0].sc * sqrt(sh_s[0].ss / float(n_el))) : 0.0f;\n"
        "        if (p.has_sum != 0u) {\n"
        "            write_summary_words(sum_out, sf, (span > 0u) ? (sh_sp[0] / float(span)) : 0.0f,\n"
        "                                rms, sh_p[0], span, p.n_freqs);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Op 4: Single-CB Batched Exact DMD & Hankel SSA ----\n"
        "// Stage 1 (128 threads/series): validate, scale, assemble X/Xp, parallel Householder LQ -> L, Yq\n"
        "kernel void ts_dmd_prep_qr(device const float *snaps [[buffer(0)]],\n"
        "                           device float *X_ws [[buffer(1)]],\n"
        "                           device float *Xp_ws [[buffer(2)]],\n"
        "                           device float *U_ws [[buffer(3)]],\n"
        "                           device float *Yq_ws [[buffer(4)]],\n"
        "                           device float *xfl_ws [[buffer(5)]],\n"
        "                           device float4 *meta_ws [[buffer(6)]],\n"
        "                           device TsStat *st [[buffer(7)]],\n"
        "                           constant TsDmdP &p [[buffer(8)]],\n"
        "                           uint b_rel [[threadgroup_position_in_grid]],\n"
        "                           uint tid [[thread_position_in_threadgroup]]) {\n"
        "    const uint b = p.b_start + b_rel;\n"
        "    if (b >= p.b_end) return;\n"
        "    const uint D = p.dim, T = p.len;\n"
        "    const uint De = p.de, M = p.m_cols, P = p.p_dim;\n"
        "    device const float *Y = snaps + (ulong)b * (ulong)(D * T);\n"
        "    uint bad = 0u; float ma = 0.0f;\n"
        "    for (uint i = tid; i < D * T; i += 128u) {\n"
        "        float v = Y[i];\n"
        "        if (!isfinite(v)) bad = 1u;\n"
        "        else ma = max(ma, fabs(v));\n"
        "    }\n"
        "    threadgroup uint sh_b[128]; threadgroup float sh_m[128];\n"
        "    sh_b[tid] = bad; sh_m[tid] = ma;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 64u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) { sh_b[tid] |= sh_b[tid + s]; sh_m[tid] = max(sh_m[tid], sh_m[tid + s]); }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (sh_b[0] != 0u) {\n"
        "        if (tid == 0u) { set_st(st, ST_NONFINITE); meta_ws[b_rel] = float4(0.0f); }\n"
        "        return;\n"
        "    }\n"
        "    float sc = 1.0f, inv_sc = 1.0f;\n"
        "    bool is_zero = (sh_m[0] == 0.0f);\n"
        "    if (!is_zero) {\n"
        "        int ex = 0; (void)frexp(sh_m[0], ex);\n"
        "        sc = ldexp(1.0f, -ex); inv_sc = ldexp(1.0f, ex);\n"
        "    }\n"
        "    if (tid == 0u) meta_ws[b_rel] = float4(sc, inv_sc, is_zero ? 1.0f : 0.0f, 0.0f);\n"
        "    if (is_zero) return;\n"
        "\n"
        "    device float *X = X_ws + (ulong)b_rel * (ulong)(De * M);\n"
        "    device float *Xp = Xp_ws + (ulong)b_rel * (ulong)(De * M);\n"
        "    device float *U = U_ws + (ulong)b_rel * (ulong)(De * P);\n"
        "    device float *Yq = Yq_ws + (ulong)b_rel * (ulong)(De * P);\n"
        "    device float *xf = xfl_ws + (ulong)b_rel * (ulong)(2u * De);\n"
        "    device float *xl = xf + De;\n"
        "    for (uint idx = tid; idx < De * M; idx += 128u) {\n"
        "        uint row = idx / M, t = idx % M;\n"
        "        uint l = row / D, d = row % D;\n"
        "        X[idx] = Y[(ulong)d * (ulong)T + (ulong)(t + l)] * sc;\n"
        "        Xp[idx] = Y[(ulong)d * (ulong)T + (ulong)(t + 1u + l)] * sc;\n"
        "    }\n"
        "    for (uint row = tid; row < De; row += 128u) {\n"
        "        uint l = row / D, d = row % D;\n"
        "        xf[row] = Y[(ulong)d * (ulong)T + (ulong)l] * sc;\n"
        "        xl[row] = Y[(ulong)d * (ulong)T + (ulong)(M + l)] * sc;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "\n"
        "    if (De > M) {\n"
        "        for (uint idx = tid; idx < De * M; idx += 128u) {\n"
        "            U[idx] = X[idx]; Yq[idx] = Xp[idx];\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    // Parallel Householder LQ of X [De, M] & simultaneous right-apply to Xp [De, M]\n"
        "    threadgroup float sh_dot[128];\n"
        "    threadgroup float sh_hv[512];\n"
        "    const bool hv_sm = (M <= 512u);\n"
        "    for (uint k = 0u; k < De; k++) {\n"
        "        float cmax = 0.0f;\n"
        "        for (uint j = k + tid; j < M; j += 128u) cmax = max(cmax, fabs(X[(ulong)k * M + j]));\n"
        "        sh_m[tid] = cmax;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint s = 64u; s > 0u; s >>= 1u) {\n"
        "            if (tid < s) sh_m[tid] = max(sh_m[tid], sh_m[tid + s]);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float cm = sh_m[0];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (cm == 0.0f) continue;\n"
        "        float ss = 0.0f;\n"
        "        for (uint j = k + tid; j < M; j += 128u) {\n"
        "            float v = X[(ulong)k * M + j] / cm;\n"
        "            if (hv_sm) sh_hv[j] = v;\n"
        "            else X[(ulong)k * M + j] = v;\n"
        "            ss = fma(v, v, ss);\n"
        "        }\n"
        "        sh_dot[tid] = ss;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "        for (uint s = 64u; s > 0u; s >>= 1u) {\n"
        "            if (tid < s) sh_dot[tid] += sh_dot[tid + s];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float nm = sqrt(sh_dot[0]);\n"
        "        float xkk = hv_sm ? sh_hv[k] : X[(ulong)k * M + k];\n"
        "        float sig = (xkk >= 0.0f) ? nm : -nm;\n"
        "        float v0 = xkk + sig;\n"
        "        float beta = 1.0f / (sig * v0);\n"
        "        // Barrier prevents thread 0 from overwriting sh_hv[k]/X[k,k] before other threads read xkk!\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "        if (tid == 0u) {\n"
        "            if (hv_sm) sh_hv[k] = v0;\n"
        "            else X[(ulong)k * M + k] = v0;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "        const uint nx_rows = De - k - 1u;\n"
        "        const uint tot_rows = nx_rows + De;\n"
        "        for (uint r = tid; r < tot_rows; r += 128u) {\n"
        "            device float *row_p = (r < nx_rows)\n"
        "                ? (X + (ulong)(k + 1u + r) * (ulong)M)\n"
        "                : (Xp + (ulong)(r - nx_rows) * (ulong)M);\n"
        "            float dot = 0.0f;\n"
        "            if (hv_sm) {\n"
        "                for (uint j = k; j < M; j++) dot = fma(row_p[j], sh_hv[j], dot);\n"
        "                dot *= beta;\n"
        "                for (uint j = k; j < M; j++) row_p[j] = fma(-dot, sh_hv[j], row_p[j]);\n"
        "            } else {\n"
        "                device const float *vk = X + (ulong)k * (ulong)M;\n"
        "                for (uint j = k; j < M; j++) dot = fma(row_p[j], vk[j], dot);\n"
        "                dot *= beta;\n"
        "                for (uint j = k; j < M; j++) row_p[j] = fma(-dot, vk[j], row_p[j]);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        if (tid == 0u) X[(ulong)k * M + k] = -sig * cm;\n"
        "        for (uint j = k + 1u + tid; j < M; j += 128u) X[(ulong)k * M + j] = 0.0f;\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "    }\n"
        "    // Extract lower-triangular L -> U [De, De] and Yq = Xp[:, 0..De-1] [De, De]\n"
        "    for (uint idx = tid; idx < De * De; idx += 128u) {\n"
        "        uint i = idx / De, j = idx % De;\n"
        "        U[idx] = (j <= i) ? X[(ulong)i * M + j] : 0.0f;\n"
        "        Yq[idx] = Xp[(ulong)i * M + j];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Stage 2 (128 threads/series): Parallel cyclic One-Sided Jacobi SVD on U [De, P] -> U, S, V, Fr, Atil\n"
        "kernel void ts_dmd_svd_atil(device float *U_ws [[buffer(0)]],\n"
        "                            device const float *Yq_ws [[buffer(1)]],\n"
        "                            device float *V_ws [[buffer(2)]],\n"
        "                            device float *S_ws [[buffer(3)]],\n"
        "                            device float *Fr_ws [[buffer(4)]],\n"
        "                            device float *Atil_ws [[buffer(5)]],\n"
        "                            device float4 *meta_ws [[buffer(6)]],\n"
        "                            device TsStat *st [[buffer(7)]],\n"
        "                            constant TsDmdP &p [[buffer(8)]],\n"
        "                            uint b_rel [[threadgroup_position_in_grid]],\n"
        "                            uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (p.b_start + b_rel >= p.b_end || meta_ws[b_rel].z != 0.0f) return;\n"
        "    const uint De = p.de, P = p.p_dim, r_req = p.rank;\n"
        "    device float *U = U_ws + (ulong)b_rel * (ulong)(De * P);\n"
        "    device const float *Yq = Yq_ws + (ulong)b_rel * (ulong)(De * P);\n"
        "    device float *V = V_ws + (ulong)b_rel * (ulong)(P * P);\n"
        "    device float *S = S_ws + (ulong)b_rel * (ulong)P;\n"
        "    device float *Fr = Fr_ws + (ulong)b_rel * (ulong)(De * r_req);\n"
        "    device float *Atil = Atil_ws + (ulong)b_rel * (ulong)(r_req * r_req);\n"
        "\n"
        "    for (uint idx = tid; idx < P * P; idx += 128u) {\n"
        "        uint i = idx / P, j = idx % P;\n"
        "        V[idx] = (i == j) ? 1.0f : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "\n"
        "    // Parallel tournament cyclic pairing of P_even = (P + 1) & ~1u columns\n"
        "    const uint Pe = (P + 1u) & ~1u;\n"
        "    const uint half_p = Pe >> 1u;\n"
        "    threadgroup uint sh_top[128], sh_bot[128];\n"
        "    threadgroup uint sh_conv[128];\n"
        "    for (uint i = tid; i < half_p; i += 128u) {\n"
        "        sh_top[i] = i;\n"
        "        sh_bot[i] = Pe - 1u - i;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint sw = 0u; sw < 24u; sw++) {\n"
        "        uint rotated = 0u;\n"
        "        for (uint step = 0u; step < Pe - 1u; step++) {\n"
        "            for (uint pair = tid; pair < half_p; pair += 128u) {\n"
        "                uint a = sh_top[pair], b_col = sh_bot[pair];\n"
        "                if (a < P && b_col < P) {\n"
        "                    uint col_p = min(a, b_col), col_q = max(a, b_col);\n"
        "                    float app = 0.0f, aqq = 0.0f, apq = 0.0f;\n"
        "                    for (uint i = 0u; i < De; i++) {\n"
        "                        float vp = U[i * P + col_p], vq = U[i * P + col_q];\n"
        "                        app = fma(vp, vp, app);\n"
        "                        aqq = fma(vq, vq, aqq);\n"
        "                        apq = fma(vp, vq, apq);\n"
        "                    }\n"
        "                    float sc = sqrt(app) * sqrt(aqq);\n"
        "                    if (sc > 0.0f && fabs(apq) > 1e-6f * sc) {\n"
        "                        rotated = 1u;\n"
        "                        float tau = (aqq - app) / (2.0f * apq);\n"
        "                        float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(fma(tau, tau, 1.0f))))\n"
        "                                                : (-1.0f / (-tau + sqrt(fma(tau, tau, 1.0f))));\n"
        "                        float c = 1.0f / sqrt(fma(t, t, 1.0f));\n"
        "                        float s = t * c;\n"
        "                        for (uint i = 0u; i < De; i++) {\n"
        "                            float vp = U[i * P + col_p], vq = U[i * P + col_q];\n"
        "                            U[i * P + col_p] = fma(c, vp, -s * vq);\n"
        "                            U[i * P + col_q] = fma(s, vp, c * vq);\n"
        "                        }\n"
        "                        for (uint i = 0u; i < P; i++) {\n"
        "                            float vp = V[i * P + col_p], vq = V[i * P + col_q];\n"
        "                            V[i * P + col_p] = fma(c, vp, -s * vq);\n"
        "                            V[i * P + col_q] = fma(s, vp, c * vq);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            if (tid == 0u && half_p > 1u) {\n"
        "                uint saved_b0 = sh_bot[0];\n"
        "                uint saved_tl = sh_top[half_p - 1u];\n"
        "                for (uint i = half_p - 1u; i >= 2u; i--) sh_top[i] = sh_top[i - 1u];\n"
        "                sh_top[1] = saved_b0;\n"
        "                for (uint i = 0u; i + 1u < half_p; i++) sh_bot[i] = sh_bot[i + 1u];\n"
        "                sh_bot[half_p - 1u] = saved_tl;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        sh_conv[tid] = rotated;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint s = 64u; s > 0u; s >>= 1u) {\n"
        "            if (tid < s) sh_conv[tid] |= sh_conv[tid + s];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        uint conv = sh_conv[0];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (conv == 0u) break;\n"
        "    }\n"
        "\n"
        "    // Normalize columns -> singular values S[j] & U[:, j]\n"
        "    for (uint j = tid; j < P; j += 128u) {\n"
        "        float ma = 0.0f;\n"
        "        for (uint i = 0u; i < De; i++) ma = max(ma, fabs(U[i * P + j]));\n"
        "        float nj = 0.0f;\n"
        "        if (ma > 0.0f) {\n"
        "            float ss = 0.0f;\n"
        "            for (uint i = 0u; i < De; i++) { float r = U[i * P + j] / ma; ss = fma(r, r, ss); }\n"
        "            nj = ma * sqrt(ss);\n"
        "            for (uint i = 0u; i < De; i++) U[i * P + j] /= nj;\n"
        "        }\n"
        "        S[j] = nj;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "\n"
        "    // Deterministic descending sort of singular values on thread 0 + parallel permute\n"
        "    threadgroup uint sh_perm[256];\n"
        "    if (tid == 0u) {\n"
        "        for (uint i = 0u; i < P; i++) sh_perm[i] = i;\n"
        "        for (uint i = 0u; i < P; i++) {\n"
        "            uint best = i;\n"
        "            for (uint j = i + 1u; j < P; j++) {\n"
        "                if (S[sh_perm[j]] > S[sh_perm[best]]) best = j;\n"
        "            }\n"
        "            uint tmp = sh_perm[i]; sh_perm[i] = sh_perm[best]; sh_perm[best] = tmp;\n"
        "        }\n"
        "        float thresh = p.sv_tol * S[sh_perm[0]];\n"
        "        uint r_eff = 0u;\n"
        "        for (uint k = 0u; k < r_req && k < P; k++) {\n"
        "            float sk = S[sh_perm[k]];\n"
        "            if (sk > thresh && sk > 0.0f) r_eff++;\n"
        "            else break;\n"
        "        }\n"
        "        meta_ws[b_rel].w = float(r_eff);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "    uint r_eff = uint(meta_ws[b_rel].w);\n"
        "    if (r_eff == 0u) return;\n"
        "\n"
        "    // Reorder first r_eff columns in Fr = Yq * V_r * Sigma_r^{-1} (direct / S[pj]!)\n"
        "    for (uint idx = tid; idx < De * r_eff; idx += 128u) {\n"
        "        uint i = idx / r_eff, j = idx % r_eff;\n"
        "        uint pj = sh_perm[j];\n"
        "        float s = 0.0f;\n"
        "        for (uint k = 0u; k < P; k++) s = fma(Yq[i * P + k], V[k * P + pj], s);\n"
        "        Fr[idx] = s / S[pj];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    // Atil = U_r^T * Fr [r_eff, r_eff]\n"
        "    for (uint idx = tid; idx < r_eff * r_eff; idx += 128u) {\n"
        "        uint i = idx / r_eff, j = idx % r_eff;\n"
        "        uint pi = sh_perm[i];\n"
        "        float s = 0.0f;\n"
        "        for (uint k = 0u; k < De; k++) s = fma(U[k * P + pi], Fr[k * r_eff + j], s);\n"
        "        Atil[idx] = s;\n"
        "    }\n"
        "    // Store compact sorted U_r into V[0..De*r_eff-1]? No, V is P*P; store sh_perm into S[0..r_eff-1] as bits!\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    for (uint j = tid; j < r_eff; j += 128u) S[j] = as_type<float>(sh_perm[j]);\n"
        "}\n"
        "\n"
        "// Fast 1-simdgroup (32 threads) SRAM-resident Jacobi SVD when De <= 64 && P <= 64\n"
        "kernel void ts_dmd_svd_atil_sram(device float *U_ws [[buffer(0)]],\n"
        "                                 device const float *Yq_ws [[buffer(1)]],\n"
        "                                 device float *V_ws [[buffer(2)]],\n"
        "                                 device float *S_ws [[buffer(3)]],\n"
        "                                 device float *Fr_ws [[buffer(4)]],\n"
        "                                 device float *Atil_ws [[buffer(5)]],\n"
        "                                 device float4 *meta_ws [[buffer(6)]],\n"
        "                                 device TsStat *st [[buffer(7)]],\n"
        "                                 constant TsDmdP &p [[buffer(8)]],\n"
        "                                 uint b_rel [[threadgroup_position_in_grid]],\n"
        "                                 uint lid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (p.b_start + b_rel >= p.b_end || meta_ws[b_rel].z != 0.0f) return;\n"
        "    const uint De = p.de, P = p.p_dim, r_req = p.rank;\n"
        "    device float *U = U_ws + (ulong)b_rel * (ulong)(De * P);\n"
        "    device const float *Yq = Yq_ws + (ulong)b_rel * (ulong)(De * P);\n"
        "    device float *Vt = V_ws + (ulong)b_rel * (ulong)(P * P);\n"
        "    device float *S = S_ws + (ulong)b_rel * (ulong)P;\n"
        "    device float *Fr = Fr_ws + (ulong)b_rel * (ulong)(De * r_req);\n"
        "    device float *Atil = Atil_ws + (ulong)b_rel * (ulong)(r_req * r_req);\n"
        "\n"
        "    threadgroup float sh_Ut[4096];\n"
        "    for (uint idx = lid; idx < De * P; idx += 32u) {\n"
        "        uint i = idx / P, j = idx % P;\n"
        "        sh_Ut[j * De + i] = U[idx];\n"
        "    }\n"
        "    for (uint idx = lid; idx < P * P; idx += 32u) {\n"
        "        uint i = idx / P, j = idx % P;\n"
        "        Vt[idx] = (i == j) ? 1.0f : 0.0f;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "\n"
        "    const uint Pe = (P + 1u) & ~1u;\n"
        "    const uint half_p = Pe >> 1u;\n"
        "    uint top_c = (lid < half_p) ? lid : Pe;\n"
        "    uint bot_c = (lid < half_p) ? (Pe - 1u - lid) : Pe;\n"
        "\n"
        "    // Compute peak column energy once to skip nullspace-on-nullspace noise rotations\n"
        "    float loc_mx = 0.0f;\n"
        "    for (uint j = lid; j < P; j += 32u) {\n"
        "        threadgroup const float *uj = sh_Ut + j * De;\n"
        "        float s2 = 0.0f;\n"
        "        for (uint i = 0u; i < De; i++) s2 = fma(uj[i], uj[i], s2);\n"
        "        loc_mx = max(loc_mx, s2);\n"
        "    }\n"
        "    const float null_cut = 1e-12f * simd_max(loc_mx);\n"
        "\n"
        "    for (uint sw = 0u; sw < 24u; sw++) {\n"
        "        bool rotated = false;\n"
        "        for (uint step = 0u; step < Pe - 1u; step++) {\n"
        "            if (lid < half_p && top_c < P && bot_c < P) {\n"
        "                uint col_p = min(top_c, bot_c), col_q = max(top_c, bot_c);\n"
        "                threadgroup float *up = sh_Ut + col_p * De;\n"
        "                threadgroup float *uq = sh_Ut + col_q * De;\n"
        "                float app = 0.0f, aqq = 0.0f, apq = 0.0f;\n"
        "                for (uint i = 0u; i < De; i++) {\n"
        "                    float vp = up[i], vq = uq[i];\n"
        "                    app = fma(vp, vp, app);\n"
        "                    aqq = fma(vq, vq, aqq);\n"
        "                    apq = fma(vp, vq, apq);\n"
        "                }\n"
        "                float sc = sqrt(app) * sqrt(aqq);\n"
        "                if (sc > null_cut && fabs(apq) > 1e-6f * sc) {\n"
        "                    rotated = true;\n"
        "                    float tau = (aqq - app) / (2.0f * apq);\n"
        "                    float t = (tau >= 0.0f) ? (1.0f / (tau + sqrt(fma(tau, tau, 1.0f))))\n"
        "                                            : (-1.0f / (-tau + sqrt(fma(tau, tau, 1.0f))));\n"
        "                    float c = 1.0f / sqrt(fma(t, t, 1.0f));\n"
        "                    float s = t * c;\n"
        "                    for (uint i = 0u; i < De; i++) {\n"
        "                        float vp = up[i], vq = uq[i];\n"
        "                        up[i] = fma(c, vp, -s * vq);\n"
        "                        uq[i] = fma(s, vp, c * vq);\n"
        "                    }\n"
        "                    device float *vp_row = Vt + col_p * P;\n"
        "                    device float *vq_row = Vt + col_q * P;\n"
        "                    for (uint i = 0u; i < P; i++) {\n"
        "                        float vp = vp_row[i], vq = vq_row[i];\n"
        "                        vp_row[i] = fma(c, vp, -s * vq);\n"
        "                        vq_row[i] = fma(s, vp, c * vq);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "            uint b0_v = simd_broadcast(bot_c, 0u);\n"
        "            uint tl_v = simd_broadcast(top_c, ushort(half_p - 1u));\n"
        "            uint t_pr = simd_shuffle_up(top_c, 1u);\n"
        "            uint b_nx = simd_shuffle_down(bot_c, 1u);\n"
        "            if (half_p > 1u && lid < half_p) {\n"
        "                uint nt = (lid == 0u) ? top_c : ((lid == 1u) ? b0_v : t_pr);\n"
        "                uint nb = (lid + 1u < half_p) ? b_nx : tl_v;\n"
        "                top_c = nt; bot_c = nb;\n"
        "            }\n"
        "        }\n"
        "        if (!simd_any(rotated)) break;\n"
        "    }\n"
        "\n"
        "    for (uint j = lid; j < P; j += 32u) {\n"
        "        threadgroup float *uj = sh_Ut + j * De;\n"
        "        float ma = 0.0f;\n"
        "        for (uint i = 0u; i < De; i++) ma = max(ma, fabs(uj[i]));\n"
        "        float nj = 0.0f;\n"
        "        if (ma > 0.0f) {\n"
        "            float ss = 0.0f;\n"
        "            for (uint i = 0u; i < De; i++) { float r = uj[i] / ma; ss = fma(r, r, ss); }\n"
        "            nj = ma * sqrt(ss);\n"
        "            for (uint i = 0u; i < De; i++) { float v = uj[i] / nj; uj[i] = v; U[i * P + j] = v; }\n"
        "        } else {\n"
        "            for (uint i = 0u; i < De; i++) U[i * P + j] = 0.0f;\n"
        "        }\n"
        "        S[j] = nj;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "\n"
        "    threadgroup uint sh_perm[64];\n"
        "    if (lid == 0u) {\n"
        "        for (uint i = 0u; i < P; i++) sh_perm[i] = i;\n"
        "        for (uint i = 0u; i < P; i++) {\n"
        "            uint best = i;\n"
        "            for (uint j = i + 1u; j < P; j++) {\n"
        "                if (S[sh_perm[j]] > S[sh_perm[best]]) best = j;\n"
        "            }\n"
        "            uint tmp = sh_perm[i]; sh_perm[i] = sh_perm[best]; sh_perm[best] = tmp;\n"
        "        }\n"
        "        float thresh = p.sv_tol * S[sh_perm[0]];\n"
        "        uint r_eff = 0u;\n"
        "        for (uint k = 0u; k < r_req && k < P; k++) {\n"
        "            float sk = S[sh_perm[k]];\n"
        "            if (sk > thresh && sk > 0.0f) r_eff++;\n"
        "            else break;\n"
        "        }\n"
        "        meta_ws[b_rel].w = float(r_eff);\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "    uint r_eff = uint(meta_ws[b_rel].w);\n"
        "    if (r_eff == 0u) return;\n"
        "\n"
        "    for (uint idx = lid; idx < De * r_eff; idx += 32u) {\n"
        "        uint i = idx / r_eff, j = idx % r_eff;\n"
        "        uint pj = sh_perm[j];\n"
        "        device const float *vr = Vt + pj * P;\n"
        "        device const float *yr = Yq + i * P;\n"
        "        float s = 0.0f;\n"
        "        for (uint k = 0u; k < P; k++) s = fma(yr[k], vr[k], s);\n"
        "        Fr[idx] = s / S[pj];\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "    for (uint idx = lid; idx < r_eff * r_eff; idx += 32u) {\n"
        "        uint i = idx / r_eff, j = idx % r_eff;\n"
        "        uint pi = sh_perm[i];\n"
        "        threadgroup const float *ui = sh_Ut + pi * De;\n"
        "        float s = 0.0f;\n"
        "        for (uint k = 0u; k < De; k++) s = fma(ui[k], Fr[k * r_eff + j], s);\n"
        "        Atil[idx] = s;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "    for (uint j = lid; j < r_eff; j += 32u) S[j] = as_type<float>(sh_perm[j]);\n"
        "}\n"
        "\n"
        "// Stage 3: Francis double-shift Real Schur on Atil [r_eff, r_eff] + Forecast + Optional Recon\n"
        "kernel void ts_dmd_schur_fc(device const float *snaps [[buffer(0)]],\n"
        "                            device const float *U_ws [[buffer(1)]],\n"
        "                            device const float *S_perm [[buffer(2)]],\n"
        "                            device const float *Fr_ws [[buffer(3)]],\n"
        "                            device const float *Atil_ws [[buffer(4)]],\n"
        "                            device const float *xfl_ws [[buffer(5)]],\n"
        "                            device const float4 *meta_ws [[buffer(6)]],\n"
        "                            device float *schur_ws [[buffer(7)]],\n"
        "                            device float *eig_re_out [[buffer(8)]],\n"
        "                            device float *eig_im_out [[buffer(9)]],\n"
        "                            device float *rate_re_out [[buffer(10)]],\n"
        "                            device float *rate_im_out [[buffer(11)]],\n"
        "                            device float *amp_out [[buffer(12)]],\n"
        "                            device float *fc_out [[buffer(13)]],\n"
        "                            device float *rc_out [[buffer(14)]],\n"
        "                            device TsStat *st [[buffer(15)]],\n"
        "                            constant TsDmdP &p [[buffer(16)]],\n"
        "                            uint b_rel [[threadgroup_position_in_grid]],\n"
        "                            uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint b = p.b_start + b_rel;\n"
        "    if (b >= p.b_end) return;\n"
        "    const uint D = p.dim, T = p.len, r_req = p.rank, H = p.horizon;\n"
        "    const uint De = p.de, P = p.p_dim, L_del = p.delay_l, K_cols = p.k_cols;\n"
        "    float4 mt = meta_ws[b_rel];\n"
        "    float sc = mt.x, inv_sc = mt.y;\n"
        "    uint r_eff = (mt.z != 0.0f) ? 0u : uint(mt.w);\n"
        "\n"
        "    device float *ero = eig_re_out + (ulong)b * r_req;\n"
        "    device float *eio = eig_im_out + (ulong)b * r_req;\n"
        "    device float *rro = rate_re_out + (ulong)b * r_req;\n"
        "    device float *rio = rate_im_out + (ulong)b * r_req;\n"
        "    device float *amo = amp_out + (ulong)b * r_req;\n"
        "    device float *fco = fc_out + (ulong)b * (ulong)(D * H);\n"
        "    device float *rco = rc_out + (ulong)b * (ulong)(D * T);\n"
        "\n"
        "    if (r_eff == 0u) {\n"
        "        for (uint k = tid; k < r_req; k += 64u) {\n"
        "            ero[k] = 0.0f; eio[k] = 0.0f;\n"
        "            if (p.has_rr != 0u) rro[k] = 0.0f;\n"
        "            if (p.has_ri != 0u) rio[k] = 0.0f;\n"
        "            if (p.has_amp != 0u) amo[k] = 0.0f;\n"
        "        }\n"
        "        if (p.has_fc != 0u && H > 0u) for (uint i = tid; i < D * H; i += 64u) fco[i] = 0.0f;\n"
        "        if (p.has_rc != 0u) for (uint i = tid; i < D * T; i += 64u) rco[i] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // schur_ws per batch: 6 * r_req * r_req floats (Hm, Z, Wr, Wi, Ar, Ai)\n"
        "    const ulong r2 = (ulong)r_req * (ulong)r_req;\n"
        "    device float *Hm = schur_ws + (ulong)b_rel * 6ull * r2;\n"
        "    device float *Z = Hm + r2;\n"
        "    device float *Wr = Z + r2;\n"
        "    device float *Wi = Wr + r2;\n"
        "    device float *Ar = Wi + r2;\n"
        "    device float *Ai = Ar + r2;\n"
        "    device const float *U = U_ws + (ulong)b_rel * (ulong)(De * P);\n"
        "    device const float *Sp = S_perm + (ulong)b_rel * (ulong)P;\n"
        "    device const float *Fr = Fr_ws + (ulong)b_rel * (ulong)(De * r_req);\n"
        "    device const float *Atil = Atil_ws + (ulong)b_rel * r2;\n"
        "    device const float *xf = xfl_ws + (ulong)b_rel * (ulong)(2u * De);\n"
        "    device const float *xl = xf + De;\n"
        "\n"
        "    // Thread 0 performs Hessenberg + Francis QR Real Schur on r_eff x r_eff\n"
        "    if (tid == 0u) {\n"
        "        const uint n = r_eff;\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            for (uint j = 0u; j < n; j++) {\n"
        "                Hm[i * n + j] = Atil[i * n + j];\n"
        "                Z[i * n + j] = (i == j) ? 1.0f : 0.0f;\n"
        "            }\n"
        "        }\n"
        "        float hv[128];\n"
        "        for (uint k = 0u; k + 2u < n; k++) {\n"
        "            float cmax = 0.0f;\n"
        "            for (uint i = k + 1u; i < n; i++) cmax = max(cmax, fabs(Hm[i * n + k]));\n"
        "            if (cmax == 0.0f) continue;\n"
        "            float ss = 0.0f;\n"
        "            for (uint i = k + 1u; i < n; i++) { hv[i] = Hm[i * n + k] / cmax; ss = fma(hv[i], hv[i], ss); }\n"
        "            float nm = sqrt(ss);\n"
        "            float sig = (hv[k + 1u] >= 0.0f) ? nm : -nm;\n"
        "            hv[k + 1u] += sig;\n"
        "            float beta = 1.0f / (sig * hv[k + 1u]);\n"
        "            for (uint j = k; j < n; j++) {\n"
        "                float dot = 0.0f;\n"
        "                for (uint i = k + 1u; i < n; i++) dot = fma(hv[i], Hm[i * n + j], dot);\n"
        "                dot *= beta;\n"
        "                for (uint i = k + 1u; i < n; i++) Hm[i * n + j] = fma(-dot, hv[i], Hm[i * n + j]);\n"
        "            }\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float dot = 0.0f;\n"
        "                for (uint j = k + 1u; j < n; j++) dot = fma(Hm[i * n + j], hv[j], dot);\n"
        "                dot *= beta;\n"
        "                for (uint j = k + 1u; j < n; j++) Hm[i * n + j] = fma(-dot, hv[j], Hm[i * n + j]);\n"
        "            }\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float dot = 0.0f;\n"
        "                for (uint j = k + 1u; j < n; j++) dot = fma(Z[i * n + j], hv[j], dot);\n"
        "                dot *= beta;\n"
        "                for (uint j = k + 1u; j < n; j++) Z[i * n + j] = fma(-dot, hv[j], Z[i * n + j]);\n"
        "            }\n"
        "            for (uint i = k + 2u; i < n; i++) Hm[i * n + k] = 0.0f;\n"
        "        }\n"
        "\n"
        "        float norm_h = 0.0f;\n"
        "        for (uint i = 0u; i < n; i++)\n"
        "            for (uint j = (i > 0u ? i - 1u : 0u); j < n; j++) norm_h += fabs(Hm[i * n + j]);\n"
        "        float er[128], ei[128];\n"
        "        int hi = int(n) - 1, iter = 0, total_iter = 0, max_tot = int(60u * n + 100u);\n"
        "        const float eps = 1.1920929e-7f;\n"
        "        while (hi >= 0 && total_iter < max_tot) {\n"
        "            if (hi == 0) { er[0] = Hm[0]; ei[0] = 0.0f; break; }\n"
        "            int lo = hi;\n"
        "            while (lo > 0) {\n"
        "                float s = fabs(Hm[(lo - 1) * n + (lo - 1)]) + fabs(Hm[lo * n + lo]);\n"
        "                if (s == 0.0f) s = norm_h;\n"
        "                if (fabs(Hm[lo * n + (lo - 1)]) <= eps * s) { Hm[lo * n + (lo - 1)] = 0.0f; break; }\n"
        "                lo--;\n"
        "            }\n"
        "            if (lo == hi) { er[hi] = Hm[hi * n + hi]; ei[hi] = 0.0f; hi--; iter = 0; continue; }\n"
        "            if (lo == hi - 1) {\n"
        "                float a = Hm[(hi - 1) * n + (hi - 1)], b0 = Hm[(hi - 1) * n + hi];\n"
        "                float c = Hm[hi * n + (hi - 1)], d = Hm[hi * n + hi];\n"
        "                float tr = 0.5f * (a + d), df = 0.5f * (a - d);\n"
        "                float disc = fma(df, df, b0 * c);\n"
        "                if (disc >= 0.0f) { float sq = sqrt(disc); er[hi - 1] = tr + sq; ei[hi - 1] = 0.0f; er[hi] = tr - sq; ei[hi] = 0.0f; }\n"
        "                else { float sq = sqrt(-disc); er[hi - 1] = tr; ei[hi - 1] = sq; er[hi] = tr; ei[hi] = -sq; }\n"
        "                hi -= 2; iter = 0; continue;\n"
        "            }\n"
        "            iter++; total_iter++;\n"
        "            float h11 = Hm[(hi - 1) * n + (hi - 1)], h12 = Hm[(hi - 1) * n + hi];\n"
        "            float h21 = Hm[hi * n + (hi - 1)], h22 = Hm[hi * n + hi];\n"
        "            float s_sh, t_sh;\n"
        "            if (iter % 10 == 0) {\n"
        "                float ex = fabs(Hm[hi * n + (hi - 1)]) + fabs(Hm[(hi - 1) * n + (hi - 2)]);\n"
        "                s_sh = 1.5f * ex; t_sh = ex * ex;\n"
        "            } else { s_sh = h11 + h22; t_sh = fma(h11, h22, -h12 * h21); }\n"
        "            float x = fma(Hm[lo * n + lo], Hm[lo * n + lo] - s_sh, fma(Hm[lo * n + (lo + 1)], Hm[(lo + 1) * n + lo], t_sh));\n"
        "            float y = Hm[(lo + 1) * n + lo] * (Hm[lo * n + lo] + Hm[(lo + 1) * n + (lo + 1)] - s_sh);\n"
        "            float z = Hm[(lo + 1) * n + lo] * Hm[(lo + 2) * n + (lo + 1)];\n"
        "            for (int k = lo; k <= hi - 1; k++) {\n"
        "                bool last = (k == hi - 1);\n"
        "                if (k > lo) { x = Hm[k * n + (k - 1)]; y = Hm[(k + 1) * n + (k - 1)]; z = last ? 0.0f : Hm[(k + 2) * n + (k - 1)]; }\n"
        "                float sc3 = fabs(x) + fabs(y) + fabs(z);\n"
        "                if (sc3 == 0.0f) continue;\n"
        "                x /= sc3; y /= sc3; z /= sc3;\n"
        "                float nm = sqrt(fma(x, x, fma(y, y, z * z)));\n"
        "                if (x < 0.0f) nm = -nm;\n"
        "                float v0 = x + nm, v1 = y, v2 = z;\n"
        "                float bh = 1.0f / (nm * v0);\n"
        "                if (k > lo) { Hm[k * n + (k - 1)] = -nm * sc3; Hm[(k + 1) * n + (k - 1)] = 0.0f; if (!last) Hm[(k + 2) * n + (k - 1)] = 0.0f; }\n"
        "                int j0 = (k > lo) ? k : lo;\n"
        "                for (int j = j0; j < int(n); j++) {\n"
        "                    float dot = fma(v0, Hm[k * n + j], fma(v1, Hm[(k + 1) * n + j], last ? 0.0f : v2 * Hm[(k + 2) * n + j])) * bh;\n"
        "                    Hm[k * n + j] -= dot * v0; Hm[(k + 1) * n + j] -= dot * v1; if (!last) Hm[(k + 2) * n + j] -= dot * v2;\n"
        "                }\n"
        "                int imax = (k + 3 < hi) ? (k + 3) : hi;\n"
        "                for (int i = 0; i <= imax; i++) {\n"
        "                    float dot = fma(Hm[i * n + k], v0, fma(Hm[i * n + (k + 1)], v1, last ? 0.0f : Hm[i * n + (k + 2)] * v2)) * bh;\n"
        "                    Hm[i * n + k] -= dot * v0; Hm[i * n + (k + 1)] -= dot * v1; if (!last) Hm[i * n + (k + 2)] -= dot * v2;\n"
        "                }\n"
        "                for (int i = 0; i < int(n); i++) {\n"
        "                    float dot = fma(Z[i * n + k], v0, fma(Z[i * n + (k + 1)], v1, last ? 0.0f : Z[i * n + (k + 2)] * v2)) * bh;\n"
        "                    Z[i * n + k] -= dot * v0; Z[i * n + (k + 1)] -= dot * v1; if (!last) Z[i * n + (k + 2)] -= dot * v2;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        while (hi >= 0) { er[hi] = Hm[hi * n + hi]; ei[hi] = 0.0f; hi--; }\n"
        "\n"
        "        float amps[128];\n"
        "        if (p.has_amp != 0u) {\n"
        "            float vr[128], vi[128];\n"
        "            uint k = 0u;\n"
        "            while (k < n) {\n"
        "                bool cplx = (k + 1u < n && fabs(ei[k]) > 0.0f);\n"
        "                float lr = er[k], li = ei[k];\n"
        "                for (uint i = 0u; i < n; i++) { vr[i] = 0.0f; vi[i] = 0.0f; }\n"
        "                if (!cplx) {\n"
        "                    vr[k] = 1.0f;\n"
        "                    for (int i = int(k) - 1; i >= 0; ) {\n"
        "                        if (i > 0 && fabs(Hm[i * n + (i - 1)]) > 1e-6f * (fabs(Hm[i * n + i]) + fabs(Hm[(i - 1) * n + (i - 1)]) + 1e-20f)) {\n"
        "                            float r0 = 0.0f, r1 = 0.0f;\n"
        "                            for (uint j = uint(i + 1); j <= k; j++) { r0 -= Hm[(i - 1) * n + j] * vr[j]; r1 -= Hm[i * n + j] * vr[j]; }\n"
        "                            float a00 = Hm[(i - 1) * n + (i - 1)] - lr, a01 = Hm[(i - 1) * n + i];\n"
        "                            float a10 = Hm[i * n + (i - 1)], a11 = Hm[i * n + i] - lr;\n"
        "                            float det = fma(a00, a11, -a01 * a10);\n"
        "                            if (fabs(det) < 1e-18f) det = (det >= 0.0f ? 1e-18f : -1e-18f);\n"
        "                            vr[i - 1] = (a11 * r0 - a01 * r1) / det;\n"
        "                            vr[i] = (-a10 * r0 + a00 * r1) / det;\n"
        "                            i -= 2;\n"
        "                        } else {\n"
        "                            float rhs = 0.0f;\n"
        "                            for (uint j = uint(i + 1); j <= k; j++) rhs -= Hm[i * n + j] * vr[j];\n"
        "                            float d = Hm[i * n + i] - lr;\n"
        "                            if (fabs(d) < 1e-10f) d = (d >= 0.0f ? 1e-10f : -1e-10f);\n"
        "                            vr[i] = rhs / d; i -= 1;\n"
        "                        }\n"
        "                    }\n"
        "                    float nrm = 0.0f;\n"
        "                    for (uint i = 0u; i < n; i++) {\n"
        "                        float sr = 0.0f;\n"
        "                        for (uint j = 0u; j <= k; j++) sr = fma(Z[i * n + j], vr[j], sr);\n"
        "                        Wr[i * n + k] = sr; Wi[i * n + k] = 0.0f; nrm = fma(sr, sr, nrm);\n"
        "                    }\n"
        "                    nrm = sqrt(nrm);\n"
        "                    if (nrm > 0.0f) for (uint i = 0u; i < n; i++) Wr[i * n + k] /= nrm;\n"
        "                    k += 1u;\n"
        "                } else {\n"
        "                    float a = Hm[k * n + k], b0 = Hm[k * n + (k + 1u)];\n"
        "                    float c = Hm[(k + 1u) * n + k], d = Hm[(k + 1u) * n + (k + 1u)];\n"
        "                    if (fabs(b0) >= fabs(c)) { vr[k] = b0; vr[k + 1u] = lr - a; vi[k + 1u] = li; }\n"
        "                    else { vr[k] = lr - d; vi[k] = li; vr[k + 1u] = c; }\n"
        "                    for (int i = int(k) - 1; i >= 0; ) {\n"
        "                        if (i > 0 && fabs(Hm[i * n + (i - 1)]) > 1e-6f * (fabs(Hm[i * n + i]) + fabs(Hm[(i - 1) * n + (i - 1)]) + 1e-20f)) {\n"
        "                            float r0r = 0.0f, r0i = 0.0f, r1r = 0.0f, r1i = 0.0f;\n"
        "                            for (uint j = uint(i + 1); j <= k + 1u; j++) {\n"
        "                                float t0 = Hm[(i - 1) * n + j], t1 = Hm[i * n + j];\n"
        "                                r0r -= t0 * vr[j]; r0i -= t0 * vi[j];\n"
        "                                r1r -= t1 * vr[j]; r1i -= t1 * vi[j];\n"
        "                            }\n"
        "                            float a00 = Hm[(i - 1) * n + (i - 1)] - lr, a01 = Hm[(i - 1) * n + i];\n"
        "                            float a10 = Hm[i * n + (i - 1)], a11 = Hm[i * n + i] - lr;\n"
        "                            float dr = fma(a00, a11, -li * li) - a01 * a10;\n"
        "                            float di = -li * (a00 + a11);\n"
        "                            float den = fma(dr, dr, di * di);\n"
        "                            if (den < 1e-20f) den = 1e-20f;\n"
        "                            float n0r = fma(a11, r0r, fma(li, r0i, -a01 * r1r));\n"
        "                            float n0i = fma(a11, r0i, fma(-li, r0r, -a01 * r1i));\n"
        "                            float n1r = fma(-a10, r0r, fma(a00, r1r, li * r1i));\n"
        "                            float n1i = fma(-a10, r0i, fma(a00, r1i, -li * r1r));\n"
        "                            vr[i - 1] = fma(n0r, dr, n0i * di) / den;\n"
        "                            vi[i - 1] = fma(n0i, dr, -n0r * di) / den;\n"
        "                            vr[i] = fma(n1r, dr, n1i * di) / den;\n"
        "                            vi[i] = fma(n1i, dr, -n1r * di) / den;\n"
        "                            i -= 2;\n"
        "                        } else {\n"
        "                            float rr = 0.0f, ri = 0.0f;\n"
        "                            for (uint j = uint(i + 1); j <= k + 1u; j++) { rr -= Hm[i * n + j] * vr[j]; ri -= Hm[i * n + j] * vi[j]; }\n"
        "                            float dr = Hm[i * n + i] - lr, di = -li;\n"
        "                            float den = fma(dr, dr, di * di);\n"
        "                            if (den < 1e-20f) den = 1e-20f;\n"
        "                            vr[i] = (rr * dr + ri * di) / den;\n"
        "                            vi[i] = (ri * dr - rr * di) / den;\n"
        "                            i -= 1;\n"
        "                        }\n"
        "                    }\n"
        "                    float nrm = 0.0f;\n"
        "                    for (uint i = 0u; i < n; i++) {\n"
        "                        float sr = 0.0f, si = 0.0f;\n"
        "                        for (uint j = 0u; j <= k + 1u; j++) { sr = fma(Z[i * n + j], vr[j], sr); si = fma(Z[i * n + j], vi[j], si); }\n"
        "                        Wr[i * n + k] = sr; Wi[i * n + k] = si;\n"
        "                        Wr[i * n + (k + 1u)] = sr; Wi[i * n + (k + 1u)] = -si;\n"
        "                        nrm = fma(sr, sr, fma(si, si, nrm));\n"
        "                    }\n"
        "                    nrm = sqrt(nrm);\n"
        "                    if (nrm > 0.0f) for (uint i = 0u; i < n; i++) {\n"
        "                        Wr[i * n + k] /= nrm; Wi[i * n + k] /= nrm;\n"
        "                        Wr[i * n + (k + 1u)] /= nrm; Wi[i * n + (k + 1u)] /= nrm;\n"
        "                    }\n"
        "                    k += 2u;\n"
        "                }\n"
        "            }\n"
        "            float br[128], bi[128];\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                uint pi = as_type<uint>(Sp[i]);\n"
        "                float s = 0.0f;\n"
        "                for (uint j = 0u; j < De; j++) s = fma(U[j * P + pi], xf[j], s);\n"
        "                br[i] = s * inv_sc; bi[i] = 0.0f;\n"
        "                for (uint j = 0u; j < n; j++) { Ar[i * n + j] = Wr[i * n + j]; Ai[i * n + j] = Wi[i * n + j]; }\n"
        "            }\n"
        "            for (uint kk = 0u; kk < n; kk++) {\n"
        "                uint piv = kk;\n"
        "                float best = Ar[kk * n + kk] * Ar[kk * n + kk] + Ai[kk * n + kk] * Ai[kk * n + kk];\n"
        "                for (uint i = kk + 1u; i < n; i++) {\n"
        "                    float v = Ar[i * n + kk] * Ar[i * n + kk] + Ai[i * n + kk] * Ai[i * n + kk];\n"
        "                    if (v > best) { best = v; piv = i; }\n"
        "                }\n"
        "                if (piv != kk) {\n"
        "                    for (uint j = kk; j < n; j++) {\n"
        "                        float tr = Ar[kk * n + j]; Ar[kk * n + j] = Ar[piv * n + j]; Ar[piv * n + j] = tr;\n"
        "                        float ti = Ai[kk * n + j]; Ai[kk * n + j] = Ai[piv * n + j]; Ai[piv * n + j] = ti;\n"
        "                    }\n"
        "                    float tr = br[kk]; br[kk] = br[piv]; br[piv] = tr;\n"
        "                    float ti = bi[kk]; bi[kk] = bi[piv]; bi[piv] = ti;\n"
        "                }\n"
        "                float pr = Ar[kk * n + kk], pv = Ai[kk * n + kk];\n"
        "                float den = fma(pr, pr, pv * pv);\n"
        "                if (den < 1e-18f) { Ar[kk * n + kk] += 1e-5f; pr = Ar[kk * n + kk]; den = fma(pr, pr, pv * pv); }\n"
        "                for (uint i = kk + 1u; i < n; i++) {\n"
        "                    float xr = Ar[i * n + kk], xi = Ai[i * n + kk];\n"
        "                    float fr = (xr * pr + xi * pv) / den, fi = (xi * pr - xr * pv) / den;\n"
        "                    for (uint j = kk + 1u; j < n; j++) {\n"
        "                        Ar[i * n + j] -= (fr * Ar[kk * n + j] - fi * Ai[kk * n + j]);\n"
        "                        Ai[i * n + j] -= (fr * Ai[kk * n + j] + fi * Ar[kk * n + j]);\n"
        "                    }\n"
        "                    br[i] -= (fr * br[kk] - fi * bi[kk]);\n"
        "                    bi[i] -= (fr * bi[kk] + fi * br[kk]);\n"
        "                }\n"
        "            }\n"
        "            for (int i = int(n) - 1; i >= 0; i--) {\n"
        "                float sr = br[i], si = bi[i];\n"
        "                for (uint j = uint(i + 1); j < n; j++) {\n"
        "                    sr -= (Ar[i * n + j] * br[j] - Ai[i * n + j] * bi[j]);\n"
        "                    si -= (Ar[i * n + j] * bi[j] + Ai[i * n + j] * br[j]);\n"
        "                }\n"
        "                float pr = Ar[i * n + i], pv = Ai[i * n + i];\n"
        "                float den = fma(pr, pr, pv * pv);\n"
        "                if (den < 1e-18f) { br[i] = 0.0f; bi[i] = 0.0f; }\n"
        "                else { br[i] = (sr * pr + si * pv) / den; bi[i] = (si * pr - sr * pv) / den; }\n"
        "            }\n"
        "            for (uint i = 0u; i < n; i++) amps[i] = length(float2(br[i], bi[i]));\n"
        "        }\n"
        "\n"
        "        // Canonical deterministic ordering\n"
        "        uint ord[128];\n"
        "        for (uint i = 0u; i < n; i++) ord[i] = i;\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            uint best = i;\n"
        "            for (uint j = i + 1u; j < n; j++) {\n"
        "                uint a = ord[j], b0 = ord[best];\n"
        "                float ma = er[a] * er[a] + ei[a] * ei[a];\n"
        "                float mb = er[b0] * er[b0] + ei[b0] * ei[b0];\n"
        "                bool bet = false;\n"
        "                if (ma > mb + 1e-6f * (ma + mb + 1.0f)) bet = true;\n"
        "                else if (fabs(ma - mb) <= 1e-6f * (ma + mb + 1.0f)) {\n"
        "                    if (er[a] > er[b0] + 1e-6f) bet = true;\n"
        "                    else if (fabs(er[a] - er[b0]) <= 1e-6f && ei[a] > ei[b0]) bet = true;\n"
        "                }\n"
        "                if (bet) best = j;\n"
        "            }\n"
        "            uint t = ord[i]; ord[i] = ord[best]; ord[best] = t;\n"
        "        }\n"
        "        for (uint k = 0u; k < r_req; k++) {\n"
        "            float lr = (k < n) ? er[ord[k]] : 0.0f;\n"
        "            float li = (k < n) ? ei[ord[k]] : 0.0f;\n"
        "            float rad = length(float2(lr, li));\n"
        "            ero[k] = lr; eio[k] = li;\n"
        "            if (p.has_rr != 0u) rro[k] = (k < n && rad > 1e-25f) ? (log(rad) / p.dt) : 0.0f;\n"
        "            if (p.has_ri != 0u) rio[k] = (k < n && rad > 1e-25f) ? (atan2(li, lr) / p.dt) : 0.0f;\n"
        "            if (p.has_amp != 0u) amo[k] = (k < n) ? amps[ord[k]] : 0.0f;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "\n"
        "    // Parallel Koopman H-step forecast across 64 threads\n"
        "    if (p.has_fc != 0u && H > 0u) {\n"
        "        threadgroup float sh_z[128], sh_zn[128];\n"
        "        for (uint i = tid; i < r_eff; i += 64u) {\n"
        "            uint pi = as_type<uint>(Sp[i]);\n"
        "            float s = 0.0f;\n"
        "            for (uint k = 0u; k < De; k++) s = fma(U[k * P + pi], xl[k], s);\n"
        "            sh_z[i] = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        const uint base_row = (L_del - 1u) * D;\n"
        "        for (uint h = 0u; h < H; h++) {\n"
        "            if (h > 0u) {\n"
        "                for (uint i = tid; i < r_eff; i += 64u) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint j = 0u; j < r_eff; j++) s = fma(Atil[i * r_eff + j], sh_z[j], s);\n"
        "                    sh_zn[i] = s;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint i = tid; i < r_eff; i += 64u) sh_z[i] = sh_zn[i];\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            for (uint d = tid; d < D; d += 64u) {\n"
        "                uint row = base_row + d;\n"
        "                float s = 0.0f;\n"
        "                for (uint j = 0u; j < r_eff; j++) s = fma(Fr[row * r_eff + j], sh_z[j], s);\n"
        "                float val = s * inv_sc;\n"
        "                if (!isfinite(val)) set_st(st, ST_RANGE);\n"
        "                fco[(ulong)d * H + h] = val;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Optional rank-r POD / Hankel-SSA trajectory reconstruction\n"
        "    if (p.has_rc != 0u) {\n"
        "        device const float *Y = snaps + (ulong)b * (ulong)(D * T);\n"
        "        for (uint idx = tid; idx < D * T; idx += 64u) {\n"
        "            uint d = idx / T, t = idx % T;\n"
        "            uint l_lo = (t + 1u > K_cols) ? (t + 1u - K_cols) : 0u;\n"
        "            uint l_hi = (t < L_del) ? t : (L_del - 1u);\n"
        "            float acc = 0.0f;\n"
        "            for (uint l = l_lo; l <= l_hi; l++) {\n"
        "                uint c = t - l;\n"
        "                uint row = l * D + d;\n"
        "                float s = 0.0f;\n"
        "                for (uint i = 0u; i < r_eff; i++) {\n"
        "                    uint pi = as_type<uint>(Sp[i]);\n"
        "                    float zc = 0.0f;\n"
        "                    for (uint ll = 0u; ll < L_del; ll++)\n"
        "                        for (uint dd = 0u; dd < D; dd++)\n"
        "                            zc = fma(U[(ll * D + dd) * P + pi], Y[(ulong)dd * T + (c + ll)] * sc, zc);\n"
        "                    s = fma(U[row * P + pi], zc, s);\n"
        "                }\n"
        "                acc += s * inv_sc;\n"
        "            }\n"
        "            rco[idx] = acc / float(l_hi - l_lo + 1u);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fast 32-thread SRAM Francis Real Schur + Koopman Forecast when r_req <= 32 && has_amp == 0\n"
        "kernel void ts_dmd_schur_fc_sram(device const float *snaps [[buffer(0)]],\n"
        "                                 device const float *U_ws [[buffer(1)]],\n"
        "                                 device const float *S_perm [[buffer(2)]],\n"
        "                                 device const float *Fr_ws [[buffer(3)]],\n"
        "                                 device const float *Atil_ws [[buffer(4)]],\n"
        "                                 device const float *xfl_ws [[buffer(5)]],\n"
        "                                 device const float4 *meta_ws [[buffer(6)]],\n"
        "                                 device float *eig_re_out [[buffer(7)]],\n"
        "                                 device float *eig_im_out [[buffer(8)]],\n"
        "                                 device float *rate_re_out [[buffer(9)]],\n"
        "                                 device float *rate_im_out [[buffer(10)]],\n"
        "                                 device float *fc_out [[buffer(11)]],\n"
        "                                 device float *rc_out [[buffer(12)]],\n"
        "                                 device TsStat *st [[buffer(13)]],\n"
        "                                 constant TsDmdP &p [[buffer(14)]],\n"
        "                                 uint b_rel [[threadgroup_position_in_grid]],\n"
        "                                 uint lid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint b = p.b_start + b_rel;\n"
        "    if (b >= p.b_end) return;\n"
        "    const uint D = p.dim, T = p.len, r_req = p.rank, H = p.horizon;\n"
        "    const uint De = p.de, P = p.p_dim, L_del = p.delay_l, K_cols = p.k_cols;\n"
        "    float4 mt = meta_ws[b_rel];\n"
        "    float sc = mt.x, inv_sc = mt.y;\n"
        "    uint r_eff = (mt.z != 0.0f) ? 0u : uint(mt.w);\n"
        "    device float *ero = eig_re_out + (ulong)b * r_req;\n"
        "    device float *eio = eig_im_out + (ulong)b * r_req;\n"
        "    device float *rro = rate_re_out + (ulong)b * r_req;\n"
        "    device float *rio = rate_im_out + (ulong)b * r_req;\n"
        "    device float *fco = fc_out + (ulong)b * (ulong)(D * H);\n"
        "    device float *rco = rc_out + (ulong)b * (ulong)(D * T);\n"
        "    if (r_eff == 0u) {\n"
        "        for (uint k = lid; k < r_req; k += 32u) {\n"
        "            ero[k] = 0.0f; eio[k] = 0.0f;\n"
        "            if (p.has_rr != 0u) rro[k] = 0.0f;\n"
        "            if (p.has_ri != 0u) rio[k] = 0.0f;\n"
        "        }\n"
        "        if (p.has_fc != 0u && H > 0u) for (uint i = lid; i < D * H; i += 32u) fco[i] = 0.0f;\n"
        "        if (p.has_rc != 0u) for (uint i = lid; i < D * T; i += 32u) rco[i] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    const ulong r2 = (ulong)r_req * (ulong)r_req;\n"
        "    device const float *U = U_ws + (ulong)b_rel * (ulong)(De * P);\n"
        "    device const float *Sp = S_perm + (ulong)b_rel * (ulong)P;\n"
        "    device const float *Fr = Fr_ws + (ulong)b_rel * (ulong)(De * r_req);\n"
        "    device const float *Atil = Atil_ws + (ulong)b_rel * r2;\n"
        "    device const float *xl = xfl_ws + (ulong)b_rel * (ulong)(2u * De) + De;\n"
        "\n"
        "    threadgroup float Hm[1024];\n"
        "    threadgroup float sh_z[32], sh_zn[32];\n"
        "    const uint n = r_eff;\n"
        "    for (uint idx = lid; idx < n * n; idx += 32u) Hm[idx] = Atil[idx];\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float hv[32], er[32], ei[32];\n"
        "        for (uint k = 0u; k + 2u < n; k++) {\n"
        "            float cmax = 0.0f;\n"
        "            for (uint i = k + 1u; i < n; i++) cmax = max(cmax, fabs(Hm[i * n + k]));\n"
        "            if (cmax == 0.0f) continue;\n"
        "            float ss = 0.0f;\n"
        "            for (uint i = k + 1u; i < n; i++) { hv[i] = Hm[i * n + k] / cmax; ss = fma(hv[i], hv[i], ss); }\n"
        "            float nm = sqrt(ss);\n"
        "            float sig = (hv[k + 1u] >= 0.0f) ? nm : -nm;\n"
        "            hv[k + 1u] += sig;\n"
        "            float beta = 1.0f / (sig * hv[k + 1u]);\n"
        "            for (uint j = k; j < n; j++) {\n"
        "                float dot = 0.0f;\n"
        "                for (uint i = k + 1u; i < n; i++) dot = fma(hv[i], Hm[i * n + j], dot);\n"
        "                dot *= beta;\n"
        "                for (uint i = k + 1u; i < n; i++) Hm[i * n + j] = fma(-dot, hv[i], Hm[i * n + j]);\n"
        "            }\n"
        "            for (uint i = 0u; i < n; i++) {\n"
        "                float dot = 0.0f;\n"
        "                for (uint j = k + 1u; j < n; j++) dot = fma(Hm[i * n + j], hv[j], dot);\n"
        "                dot *= beta;\n"
        "                for (uint j = k + 1u; j < n; j++) Hm[i * n + j] = fma(-dot, hv[j], Hm[i * n + j]);\n"
        "            }\n"
        "            for (uint i = k + 2u; i < n; i++) Hm[i * n + k] = 0.0f;\n"
        "        }\n"
        "        float norm_h = 0.0f;\n"
        "        for (uint i = 0u; i < n; i++)\n"
        "            for (uint j = (i > 0u ? i - 1u : 0u); j < n; j++) norm_h += fabs(Hm[i * n + j]);\n"
        "        int hi = int(n) - 1, iter = 0, total_iter = 0, max_tot = int(60u * n + 100u);\n"
        "        const float eps = 1.1920929e-7f;\n"
        "        while (hi >= 0 && total_iter < max_tot) {\n"
        "            if (hi == 0) { er[0] = Hm[0]; ei[0] = 0.0f; break; }\n"
        "            int lo = hi;\n"
        "            while (lo > 0) {\n"
        "                float s = fabs(Hm[(lo - 1) * n + (lo - 1)]) + fabs(Hm[lo * n + lo]);\n"
        "                if (s == 0.0f) s = norm_h;\n"
        "                if (fabs(Hm[lo * n + (lo - 1)]) <= eps * s) { Hm[lo * n + (lo - 1)] = 0.0f; break; }\n"
        "                lo--;\n"
        "            }\n"
        "            if (lo == hi) { er[hi] = Hm[hi * n + hi]; ei[hi] = 0.0f; hi--; iter = 0; continue; }\n"
        "            if (lo == hi - 1) {\n"
        "                float a = Hm[(hi - 1) * n + (hi - 1)], b0 = Hm[(hi - 1) * n + hi];\n"
        "                float c = Hm[hi * n + (hi - 1)], d = Hm[hi * n + hi];\n"
        "                float tr = 0.5f * (a + d), df = 0.5f * (a - d);\n"
        "                float disc = fma(df, df, b0 * c);\n"
        "                if (disc >= 0.0f) { float sq = sqrt(disc); er[hi - 1] = tr + sq; ei[hi - 1] = 0.0f; er[hi] = tr - sq; ei[hi] = 0.0f; }\n"
        "                else { float sq = sqrt(-disc); er[hi - 1] = tr; ei[hi - 1] = sq; er[hi] = tr; ei[hi] = -sq; }\n"
        "                hi -= 2; iter = 0; continue;\n"
        "            }\n"
        "            iter++; total_iter++;\n"
        "            float h11 = Hm[(hi - 1) * n + (hi - 1)], h12 = Hm[(hi - 1) * n + hi];\n"
        "            float h21 = Hm[hi * n + (hi - 1)], h22 = Hm[hi * n + hi];\n"
        "            float s_sh, t_sh;\n"
        "            if (iter % 10 == 0) {\n"
        "                float ex = fabs(Hm[hi * n + (hi - 1)]) + fabs(Hm[(hi - 1) * n + (hi - 2)]);\n"
        "                s_sh = 1.5f * ex; t_sh = ex * ex;\n"
        "            } else { s_sh = h11 + h22; t_sh = fma(h11, h22, -h12 * h21); }\n"
        "            float x = fma(Hm[lo * n + lo], Hm[lo * n + lo] - s_sh, fma(Hm[lo * n + (lo + 1)], Hm[(lo + 1) * n + lo], t_sh));\n"
        "            float y = Hm[(lo + 1) * n + lo] * (Hm[lo * n + lo] + Hm[(lo + 1) * n + (lo + 1)] - s_sh);\n"
        "            float z = Hm[(lo + 1) * n + lo] * Hm[(lo + 2) * n + (lo + 1)];\n"
        "            for (int k = lo; k <= hi - 1; k++) {\n"
        "                bool last = (k == hi - 1);\n"
        "                if (k > lo) { x = Hm[k * n + (k - 1)]; y = Hm[(k + 1) * n + (k - 1)]; z = last ? 0.0f : Hm[(k + 2) * n + (k - 1)]; }\n"
        "                float sc3 = fabs(x) + fabs(y) + fabs(z);\n"
        "                if (sc3 == 0.0f) continue;\n"
        "                x /= sc3; y /= sc3; z /= sc3;\n"
        "                float nm = sqrt(fma(x, x, fma(y, y, z * z)));\n"
        "                if (x < 0.0f) nm = -nm;\n"
        "                float v0 = x + nm, v1 = y, v2 = z;\n"
        "                float bh = 1.0f / (nm * v0);\n"
        "                if (k > lo) { Hm[k * n + (k - 1)] = -nm * sc3; Hm[(k + 1) * n + (k - 1)] = 0.0f; if (!last) Hm[(k + 2) * n + (k - 1)] = 0.0f; }\n"
        "                int j0 = (k > lo) ? k : lo;\n"
        "                for (int j = j0; j < int(n); j++) {\n"
        "                    float dot = fma(v0, Hm[k * n + j], fma(v1, Hm[(k + 1) * n + j], last ? 0.0f : v2 * Hm[(k + 2) * n + j])) * bh;\n"
        "                    Hm[k * n + j] -= dot * v0; Hm[(k + 1) * n + j] -= dot * v1; if (!last) Hm[(k + 2) * n + j] -= dot * v2;\n"
        "                }\n"
        "                int imax = (k + 3 < hi) ? (k + 3) : hi;\n"
        "                for (int i = 0; i <= imax; i++) {\n"
        "                    float dot = fma(Hm[i * n + k], v0, fma(Hm[i * n + (k + 1)], v1, last ? 0.0f : Hm[i * n + (k + 2)] * v2)) * bh;\n"
        "                    Hm[i * n + k] -= dot * v0; Hm[i * n + (k + 1)] -= dot * v1; if (!last) Hm[i * n + (k + 2)] -= dot * v2;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        while (hi >= 0) { er[hi] = Hm[hi * n + hi]; ei[hi] = 0.0f; hi--; }\n"
        "        uint ord[32];\n"
        "        for (uint i = 0u; i < n; i++) ord[i] = i;\n"
        "        for (uint i = 0u; i < n; i++) {\n"
        "            uint best = i;\n"
        "            for (uint j = i + 1u; j < n; j++) {\n"
        "                uint a = ord[j], b0 = ord[best];\n"
        "                float ma = er[a] * er[a] + ei[a] * ei[a];\n"
        "                float mb = er[b0] * er[b0] + ei[b0] * ei[b0];\n"
        "                bool bet = false;\n"
        "                if (ma > mb + 1e-6f * (ma + mb + 1.0f)) bet = true;\n"
        "                else if (fabs(ma - mb) <= 1e-6f * (ma + mb + 1.0f)) {\n"
        "                    if (er[a] > er[b0] + 1e-6f) bet = true;\n"
        "                    else if (fabs(er[a] - er[b0]) <= 1e-6f && ei[a] > ei[b0]) bet = true;\n"
        "                }\n"
        "                if (bet) best = j;\n"
        "            }\n"
        "            uint t = ord[i]; ord[i] = ord[best]; ord[best] = t;\n"
        "        }\n"
        "        for (uint k = 0u; k < r_req; k++) {\n"
        "            float lr = (k < n) ? er[ord[k]] : 0.0f;\n"
        "            float li = (k < n) ? ei[ord[k]] : 0.0f;\n"
        "            float rad = length(float2(lr, li));\n"
        "            ero[k] = lr; eio[k] = li;\n"
        "            if (p.has_rr != 0u) rro[k] = (k < n && rad > 1e-25f) ? (log(rad) / p.dt) : 0.0f;\n"
        "            if (p.has_ri != 0u) rio[k] = (k < n && rad > 1e-25f) ? (atan2(li, lr) / p.dt) : 0.0f;\n"
        "        }\n"
        "    }\n"
        "    if (p.has_fc != 0u && H > 0u) {\n"
        "        if (lid < r_eff) {\n"
        "            uint pi = as_type<uint>(Sp[lid]);\n"
        "            float s = 0.0f;\n"
        "            for (uint k = 0u; k < De; k++) s = fma(U[k * P + pi], xl[k], s);\n"
        "            sh_z[lid] = s;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        const uint base_row = (L_del - 1u) * D;\n"
        "        for (uint h = 0u; h < H; h++) {\n"
        "            if (h > 0u) {\n"
        "                if (lid < r_eff) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint j = 0u; j < r_eff; j++) s = fma(Atil[lid * r_eff + j], sh_z[j], s);\n"
        "                    sh_zn[lid] = s;\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (lid < r_eff) sh_z[lid] = sh_zn[lid];\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            for (uint d = lid; d < D; d += 32u) {\n"
        "                uint row = base_row + d;\n"
        "                float s = 0.0f;\n"
        "                for (uint j = 0u; j < r_eff; j++) s = fma(Fr[row * r_eff + j], sh_z[j], s);\n"
        "                float val = s * inv_sc;\n"
        "                if (!isfinite(val)) set_st(st, ST_RANGE);\n"
        "                fco[(ulong)d * H + h] = val;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (p.has_rc != 0u) {\n"
        "        device const float *Y = snaps + (ulong)b * (ulong)(D * T);\n"
        "        for (uint idx = lid; idx < D * T; idx += 32u) {\n"
        "            uint d = idx / T, t = idx % T;\n"
        "            uint l_lo = (t + 1u > K_cols) ? (t + 1u - K_cols) : 0u;\n"
        "            uint l_hi = (t < L_del) ? t : (L_del - 1u);\n"
        "            float acc = 0.0f;\n"
        "            for (uint l = l_lo; l <= l_hi; l++) {\n"
        "                uint c = t - l;\n"
        "                uint row = l * D + d;\n"
        "                float s = 0.0f;\n"
        "                for (uint i = 0u; i < r_eff; i++) {\n"
        "                    uint pi = as_type<uint>(Sp[i]);\n"
        "                    float zc = 0.0f;\n"
        "                    for (uint ll = 0u; ll < L_del; ll++)\n"
        "                        for (uint dd = 0u; dd < D; dd++)\n"
        "                            zc = fma(U[(ll * D + dd) * P + pi], Y[(ulong)dd * T + (c + ll)] * sc, zc);\n"
        "                    s = fma(U[row * P + pi], zc, s);\n"
        "                }\n"
        "                acc += s * inv_sc;\n"
        "            }\n"
        "            rco[idx] = acc / float(l_hi - l_lo + 1u);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ts_dmd_summary(device const float *er [[buffer(0)]],\n"
        "                           device const float *ei [[buffer(1)]],\n"
        "                           device TsStat *st [[buffer(2)]],\n"
        "                           device uint *sum_out [[buffer(3)]],\n"
        "                           constant TsDmdP &p [[buffer(4)]],\n"
        "                           uint tid [[thread_position_in_threadgroup]]) {\n"
        "    uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    const uint span = p.b_end - p.b_start;\n"
        "    const ulong n_el = (ulong)span * (ulong)p.rank;\n"
        "    const ulong base = (ulong)p.b_start * (ulong)p.rank;\n"
        "    TsSsq acc = {0.0f, 0.0f}; float pk = 0.0f;\n"
        "    if (sf == 0u) {\n"
        "        for (ulong i = tid; i < n_el; i += 256ull) {\n"
        "            float rad = length(float2(er[base + i], ei[base + i]));\n"
        "            if (isfinite(rad)) { acc = ssq_add(acc, rad); pk = max(pk, rad); }\n"
        "        }\n"
        "    }\n"
        "    threadgroup TsSsq sh_s[256]; threadgroup float sh_p[256];\n"
        "    sh_s[tid] = acc; sh_p[tid] = pk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_s[tid] = ssq_merge(sh_s[tid], sh_s[tid + s]);\n"
        "            sh_p[tid] = max(sh_p[tid], sh_p[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->total = sh_p[0]; st->ssq = sh_s[0]; st->peak = sh_p[0];\n"
        "        float rms = (n_el > 0ull && sh_s[0].sc > 0.0f)\n"
        "            ? (sh_s[0].sc * sqrt(sh_s[0].ss / float(n_el))) : 0.0f;\n"
        "        if (p.has_sum != 0u) {\n"
        "            write_summary_words(sum_out, sf, sh_p[0], rms, sh_p[0], span, p.rank);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Part 3: Op 5 (Batched State-Space ETS) & Op 6 (ACF / PACF / CCF / STL)
// ---------------------------------------------------------------------------

static NSString *ts_metal_source_part3(void)
{
    static const char src[] =
        "// ---- Op 5: Batched State-Space ETS (Holt-Winters) ----\n"
        "static inline float gpu_halton(uint idx, uint base) {\n"
        "    float f = 1.0f, r = 0.0f;\n"
        "    uint i = idx;\n"
        "    while (i > 0u) {\n"
        "        f /= float(base);\n"
        "        r = fma(f, float(i % base), r);\n"
        "        i /= base;\n"
        "    }\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline float4 gpu_ets_cand(uint model, uint g) {\n"
        "    const bool ht = (model >= 1u);\n"
        "    const bool hd = (model == 2u || model == 4u || model == 5u);\n"
        "    const bool hs = (model >= 3u);\n"
        "    const float seeds[8][4] = {\n"
        "        {0.20f, 0.05f, 0.10f, 0.98f}, {0.35f, 0.08f, 0.15f, 0.95f},\n"
        "        {0.50f, 0.10f, 0.20f, 1.00f}, {0.15f, 0.02f, 0.05f, 0.90f},\n"
        "        {0.70f, 0.15f, 0.10f, 0.97f}, {0.10f, 0.01f, 0.25f, 0.99f},\n"
        "        {0.85f, 0.20f, 0.05f, 0.85f}, {0.40f, 0.20f, 0.30f, 0.92f},\n"
        "    };\n"
        "    float a, b, ga, ph;\n"
        "    if (g < 8u) {\n"
        "        a = seeds[g][0];\n"
        "        b = ht ? min(seeds[g][1], a * 0.95f) : 0.0f;\n"
        "        ga = hs ? min(seeds[g][2], (1.0f - a) * 0.95f) : 0.0f;\n"
        "        ph = hd ? seeds[g][3] : (ht ? 1.0f : 0.0f);\n"
        "    } else {\n"
        "        uint k = g - 7u;\n"
        "        a = 0.04f + 0.92f * gpu_halton(k, 2u);\n"
        "        b = ht ? (a * 0.95f * gpu_halton(k, 3u)) : 0.0f;\n"
        "        ga = hs ? ((1.0f - a) * 0.95f * gpu_halton(k, 5u)) : 0.0f;\n"
        "        ph = hd ? (0.80f + 0.20f * gpu_halton(k, 7u)) : (ht ? 1.0f : 0.0f);\n"
        "    }\n"
        "    return float4(a, b, ga, ph);\n"
        "}\n"
        "\n"
        "static inline float4 gpu_ets_clamp(uint model, float4 hp) {\n"
        "    const bool ht = (model >= 1u);\n"
        "    const bool hd = (model == 2u || model == 4u || model == 5u);\n"
        "    const bool hs = (model >= 3u);\n"
        "    hp.x = clamp(hp.x, 1e-4f, 0.999f);\n"
        "    if (!ht) { hp.y = 0.0f; hp.w = 0.0f; }\n"
        "    else {\n"
        "        hp.y = clamp(hp.y, 0.0f, hp.x);\n"
        "        hp.w = hd ? clamp(hp.w, 0.50f, 1.0f) : 1.0f;\n"
        "    }\n"
        "    hp.z = hs ? clamp(hp.z, 0.0f, 1.0f - hp.x) : 0.0f;\n"
        "    return hp;\n"
        "}\n"
        "\n"
        "static inline bool gpu_ets_eval(device const float *y_dev, threadgroup const float *y_sm,\n"
        "                                bool use_sm, uint T, uint m, uint model,\n"
        "                                float l0, float b0, threadgroup const float *s0,\n"
        "                                float4 hp, thread float &sse_out,\n"
        "                                thread float &l_end, thread float &b_end,\n"
        "                                thread float *s_end, device float *res_out, bool wr_res) {\n"
        "    const bool ht = (model >= 1u), hs = (model >= 3u), ms = (model == 5u);\n"
        "    float sring[64];\n"
        "    if (hs) for (uint k = 0u; k < m; k++) sring[k] = s0[k];\n"
        "    float lv = l0, bv = ht ? b0 : 0.0f;\n"
        "    float2 sse = float2(0.0f, 0.0f);\n"
        "    uint sidx = 0u;\n"
        "    for (uint t = 0u; t < T; t++) {\n"
        "        float yt = use_sm ? y_sm[t] : y_dev[t];\n"
        "        float lt = ht ? fma(hp.w, bv, lv) : lv;\n"
        "        if (ms) {\n"
        "            float stm = sring[sidx];\n"
        "            if (!(stm > 1e-12f) || !(lt > 1e-12f)) return false;\n"
        "            float e = yt - lt * stm;\n"
        "            sse = df_add(sse, df_two_prod(e, e));\n"
        "            if (wr_res) res_out[t] = e;\n"
        "            float es = e / stm;\n"
        "            lv = fma(hp.x, es, lt);\n"
        "            bv = fma(hp.y, es, hp.w * bv);\n"
        "            float ns = fma(hp.z, e / lt, stm);\n"
        "            if (!(ns > 1e-12f) || !isfinite(lv) || !isfinite(bv) || !isfinite(ns)) return false;\n"
        "            sring[sidx] = ns;\n"
        "            sidx = (sidx + 1u == m) ? 0u : (sidx + 1u);\n"
        "        } else if (hs) {\n"
        "            float stm = sring[sidx];\n"
        "            float e = yt - (lt + stm);\n"
        "            sse = df_add(sse, df_two_prod(e, e));\n"
        "            if (wr_res) res_out[t] = e;\n"
        "            lv = fma(hp.x, e, lt);\n"
        "            bv = fma(hp.y, e, hp.w * bv);\n"
        "            sring[sidx] = fma(hp.z, e, stm);\n"
        "            sidx = (sidx + 1u == m) ? 0u : (sidx + 1u);\n"
        "        } else {\n"
        "            float e = yt - lt;\n"
        "            sse = df_add(sse, df_two_prod(e, e));\n"
        "            if (wr_res) res_out[t] = e;\n"
        "            lv = fma(hp.x, e, lt);\n"
        "            if (ht) bv = fma(hp.y, e, hp.w * bv);\n"
        "        }\n"
        "    }\n"
        "    float sf_v = sse.x + sse.y;\n"
        "    if (!isfinite(sf_v)) return false;\n"
        "    sse_out = sf_v; l_end = lv; b_end = bv;\n"
        "    if (hs) for (uint k = 0u; k < m; k++) s_end[k] = sring[(sidx + k) % m];\n"
        "    return true;\n"
        "}\n"
        "\n"
        "// 128 threads/series: broadcast SRAM series (T <= 4096) + 128-way parallel grid search!\n"
        "kernel void ts_ets_solve(device const float *series [[buffer(0)]],\n"
        "                         device const float *init_st [[buffer(1)]],\n"
        "                         device float *hp_out [[buffer(2)]],\n"
        "                         device float *sse_out [[buffer(3)]],\n"
        "                         device float *aicc_out [[buffer(4)]],\n"
        "                         device float *fc_out [[buffer(5)]],\n"
        "                         device float *var_out [[buffer(6)]],\n"
        "                         device float *res_out [[buffer(7)]],\n"
        "                         device float *st_out [[buffer(8)]],\n"
        "                         device TsStat *st [[buffer(9)]],\n"
        "                         constant TsEtsP &p [[buffer(10)]],\n"
        "                         uint b_rel [[threadgroup_position_in_grid]],\n"
        "                         uint tid [[thread_position_in_threadgroup]]) {\n"
        "    const uint b = p.b_start + b_rel;\n"
        "    if (b >= p.b_end) return;\n"
        "    const uint T = p.len, H = p.horizon, model = p.model;\n"
        "    const bool ht = (model >= 1u), hs = (model >= 3u), ms = (model == 5u);\n"
        "    const bool hd = (model == 2u || model == 4u || model == 5u);\n"
        "    const uint m = hs ? p.season_len : 1u;\n"
        "    const uint st_str = 2u + m;\n"
        "    device const float *yb = series + (ulong)b * (ulong)T;\n"
        "    device const float *ib = (p.has_init != 0u) ? (init_st + (ulong)b * (ulong)st_str) : nullptr;\n"
        "\n"
        "    threadgroup float sh_y[4096];\n"
        "    const bool use_sm = (T <= 4096u);\n"
        "    uint sf_loc = 0u;\n"
        "    for (uint t = tid; t < T; t += 128u) {\n"
        "        float v = yb[t];\n"
        "        if (!isfinite(v)) sf_loc |= ST_NONFINITE;\n"
        "        else if (ms && !(v > 0.0f)) sf_loc |= ST_RANGE;\n"
        "        if (use_sm) sh_y[t] = v;\n"
        "    }\n"
        "    if (p.has_init != 0u) {\n"
        "        for (uint i = tid; i < st_str; i += 128u) {\n"
        "            if (!isfinite(ib[i])) sf_loc |= ST_NONFINITE;\n"
        "        }\n"
        "    }\n"
        "    threadgroup uint sh_sf[128];\n"
        "    sh_sf[tid] = sf_loc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 64u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) sh_sf[tid] |= sh_sf[tid + s];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (sh_sf[0] != 0u) {\n"
        "        if (tid == 0u) set_st(st, sh_sf[0]);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // Initial state computation on thread 0 into threadgroup SRAM\n"
        "    threadgroup float sh_l0, sh_b0;\n"
        "    threadgroup float sh_s0[64];\n"
        "    threadgroup uint sh_bad_init;\n"
        "    if (tid == 0u) sh_bad_init = 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float l0 = 0.0f, b0 = 0.0f;\n"
        "        if (p.has_init != 0u) {\n"
        "            l0 = ib[0]; b0 = ht ? ib[1] : 0.0f;\n"
        "            if (hs) {\n"
        "                for (uint k = 0u; k < m; k++) {\n"
        "                    sh_s0[k] = ib[2u + k];\n"
        "                    if (ms && !(sh_s0[k] > 0.0f)) sh_bad_init = 1u;\n"
        "                }\n"
        "                if (ms && !(l0 + b0 > 0.0f)) sh_bad_init = 1u;\n"
        "            } else sh_s0[0] = 0.0f;\n"
        "        } else if (!hs) {\n"
        "            sh_s0[0] = 0.0f;\n"
        "            if (!ht) { l0 = yb[0]; b0 = 0.0f; }\n"
        "            else { b0 = yb[1] - yb[0]; l0 = yb[0] - b0; }\n"
        "        } else {\n"
        "            float m0 = 0.0f, m1 = 0.0f;\n"
        "            for (uint k = 0u; k < m; k++) { m0 += yb[k]; m1 += yb[m + k]; }\n"
        "            m0 /= float(m); m1 /= float(m);\n"
        "            b0 = (m1 - m0) / float(m);\n"
        "            l0 = m0 - b0 * 0.5f * float(m + 1u);\n"
        "            if (!ms) {\n"
        "                float sm = 0.0f;\n"
        "                for (uint k = 0u; k < m; k++) {\n"
        "                    sh_s0[k] = yb[k] - (l0 + b0 * float(k + 1u));\n"
        "                    sm += sh_s0[k];\n"
        "                }\n"
        "                sm /= float(m);\n"
        "                for (uint k = 0u; k < m; k++) sh_s0[k] -= sm;\n"
        "                l0 += sm;\n"
        "            } else {\n"
        "                if (!(l0 + b0 > 0.0f)) { b0 = 0.0f; l0 = m0; }\n"
        "                float ss = 0.0f;\n"
        "                for (uint k = 0u; k < m; k++) {\n"
        "                    float base = l0 + b0 * float(k + 1u);\n"
        "                    if (!(base > 1e-12f)) base = m0;\n"
        "                    sh_s0[k] = yb[k] / base; ss += sh_s0[k];\n"
        "                }\n"
        "                float sm = ss / float(m);\n"
        "                if (!(sm > 0.0f)) sh_bad_init = 1u;\n"
        "                else {\n"
        "                    for (uint k = 0u; k < m; k++) sh_s0[k] /= sm;\n"
        "                    l0 *= sm; b0 *= sm;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        sh_l0 = l0; sh_b0 = b0;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sh_bad_init != 0u) {\n"
        "        if (tid == 0u) set_st(st, ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    float l0 = sh_l0, b0 = sh_b0;\n"
        "    float best_sse = FLT_MAX;\n"
        "    float4 best_hp = float4(p.alpha, ht ? p.beta : 0.0f, hs ? p.gamma : 0.0f,\n"
        "                            ht ? (hd ? (p.phi > 0.0f ? p.phi : 1.0f) : 1.0f) : 0.0f);\n"
        "    uint best_g = 0xFFFFFFFFu;\n"
        "    float dummy_l = 0.0f, dummy_b = 0.0f, dummy_s[64];\n"
        "\n"
        "    if (p.optimize != 0u) {\n"
        "        const uint G = (p.grid_size > 0u) ? p.grid_size : 128u;\n"
        "        for (uint g = tid; g < G; g += 128u) {\n"
        "            float4 hp = gpu_ets_cand(model, g);\n"
        "            float sd = FLT_MAX;\n"
        "            if (gpu_ets_eval(yb, sh_y, use_sm, T, m, model, l0, b0, sh_s0,\n"
        "                             hp, sd, dummy_l, dummy_b, dummy_s, nullptr, false)) {\n"
        "                if (sd < best_sse || (sd == best_sse && g < best_g)) {\n"
        "                    best_sse = sd; best_hp = hp; best_g = g;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup float sh_best[128];\n"
        "        threadgroup uint sh_bg[128];\n"
        "        threadgroup float4 sh_bhp[128];\n"
        "        sh_best[tid] = best_sse; sh_bg[tid] = best_g; sh_bhp[tid] = best_hp;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint s = 64u; s > 0u; s >>= 1u) {\n"
        "            if (tid < s) {\n"
        "                float os = sh_best[tid + s]; uint og = sh_bg[tid + s];\n"
        "                if (os < sh_best[tid] || (os == sh_best[tid] && og < sh_bg[tid])) {\n"
        "                    sh_best[tid] = os; sh_bg[tid] = og; sh_bhp[tid] = sh_bhp[tid + s];\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (tid != 0u) return;\n"
        "        best_sse = sh_best[0]; best_hp = sh_bhp[0];\n"
        "        if (!(best_sse < 0.5f * FLT_MAX)) { set_st(st, ST_RANGE); return; }\n"
        "        // Optional Nelder-Mead simplex polish on thread 0\n"
        "        if (p.nm_iters > 0u) {\n"
        "            uint dim_opt = 1u + (ht ? 1u : 0u) + (hs ? 1u : 0u) + (hd ? 1u : 0u);\n"
        "            uint active[4]; uint na = 0u;\n"
        "            active[na++] = 0u;\n"
        "            if (ht) active[na++] = 1u;\n"
        "            if (hs) active[na++] = 2u;\n"
        "            if (hd) active[na++] = 3u;\n"
        "            float step[4] = {0.06f, 0.03f, 0.05f, 0.03f};\n"
        "            float4 simp[5]; float fval[5];\n"
        "            simp[0] = best_hp; fval[0] = best_sse;\n"
        "            for (uint i = 0u; i < dim_opt; i++) {\n"
        "                float4 pt = best_hp;\n"
        "                uint idx = active[i];\n"
        "                if (idx == 0u) pt.x += step[0]; else if (idx == 1u) pt.y += step[1];\n"
        "                else if (idx == 2u) pt.z += step[2]; else pt.w += step[3];\n"
        "                pt = gpu_ets_clamp(model, pt);\n"
        "                float fv = FLT_MAX;\n"
        "                if (!gpu_ets_eval(yb, sh_y, use_sm, T, m, model, l0, b0, sh_s0, pt, fv, dummy_l, dummy_b, dummy_s, nullptr, false)) fv = FLT_MAX;\n"
        "                simp[i + 1u] = pt; fval[i + 1u] = fv;\n"
        "            }\n"
        "            for (uint it = 0u; it < p.nm_iters; it++) {\n"
        "                for (uint i = 0u; i <= dim_opt; i++) {\n"
        "                    uint bi = i;\n"
        "                    for (uint j = i + 1u; j <= dim_opt; j++) if (fval[j] < fval[bi]) bi = j;\n"
        "                    if (bi != i) {\n"
        "                        float tf = fval[i]; fval[i] = fval[bi]; fval[bi] = tf;\n"
        "                        float4 tp = simp[i]; simp[i] = simp[bi]; simp[bi] = tp;\n"
        "                    }\n"
        "                }\n"
        "                float4 cent = float4(0.0f);\n"
        "                for (uint i = 0u; i < dim_opt; i++) cent += simp[i];\n"
        "                cent /= float(dim_opt);\n"
        "                float4 xr = gpu_ets_clamp(model, cent + (cent - simp[dim_opt]));\n"
        "                float fr = FLT_MAX;\n"
        "                (void)gpu_ets_eval(yb, sh_y, use_sm, T, m, model, l0, b0, sh_s0, xr, fr, dummy_l, dummy_b, dummy_s, nullptr, false);\n"
        "                if (fr < fval[0]) {\n"
        "                    float4 xe = gpu_ets_clamp(model, cent + 2.0f * (xr - cent));\n"
        "                    float fe = FLT_MAX;\n"
        "                    (void)gpu_ets_eval(yb, sh_y, use_sm, T, m, model, l0, b0, sh_s0, xe, fe, dummy_l, dummy_b, dummy_s, nullptr, false);\n"
        "                    if (fe < fr) { simp[dim_opt] = xe; fval[dim_opt] = fe; }\n"
        "                    else { simp[dim_opt] = xr; fval[dim_opt] = fr; }\n"
        "                } else if (fr < fval[dim_opt - 1u]) {\n"
        "                    simp[dim_opt] = xr; fval[dim_opt] = fr;\n"
        "                } else {\n"
        "                    float4 xc = gpu_ets_clamp(model, cent + 0.5f * (simp[dim_opt] - cent));\n"
        "                    float fc = FLT_MAX;\n"
        "                    (void)gpu_ets_eval(yb, sh_y, use_sm, T, m, model, l0, b0, sh_s0, xc, fc, dummy_l, dummy_b, dummy_s, nullptr, false);\n"
        "                    if (fc < fval[dim_opt]) { simp[dim_opt] = xc; fval[dim_opt] = fc; }\n"
        "                    else {\n"
        "                        for (uint i = 1u; i <= dim_opt; i++) {\n"
        "                            simp[i] = gpu_ets_clamp(model, simp[0] + 0.5f * (simp[i] - simp[0]));\n"
        "                            float fv = FLT_MAX;\n"
        "                            (void)gpu_ets_eval(yb, sh_y, use_sm, T, m, model, l0, b0, sh_s0, simp[i], fv, dummy_l, dummy_b, dummy_s, nullptr, false);\n"
        "                            fval[i] = fv;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            for (uint i = 0u; i <= dim_opt; i++) {\n"
        "                if (fval[i] < best_sse) { best_sse = fval[i]; best_hp = simp[i]; }\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        if (tid != 0u) return;\n"
        "    }\n"
        "\n"
        "    // Final exact pass emitting residuals, final states, forecasts & variances\n"
        "    float l_end = 0.0f, b_end = 0.0f, s_end[64];\n"
        "    for (uint k = 0u; k < 64u; k++) s_end[k] = 0.0f;\n"
        "    device float *ro = (p.has_res != 0u) ? (res_out + (ulong)b * (ulong)T) : nullptr;\n"
        "    if (!gpu_ets_eval(yb, sh_y, use_sm, T, m, model, l0, b0, sh_s0, best_hp,\n"
        "                      best_sse, l_end, b_end, s_end, ro, p.has_res != 0u)) {\n"
        "        set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    sse_out[b] = best_sse;\n"
        "    if (p.has_hp != 0u) {\n"
        "        hp_out[4u * b + 0u] = best_hp.x; hp_out[4u * b + 1u] = best_hp.y;\n"
        "        hp_out[4u * b + 2u] = best_hp.z; hp_out[4u * b + 3u] = best_hp.w;\n"
        "    }\n"
        "    if (p.has_aicc != 0u) {\n"
        "        uint k_par = 2u + (ht ? 2u : 0u) + (hd ? 1u : 0u) + (hs ? (m + 1u) : 0u);\n"
        "        float sig2 = max(best_sse / float(T), 1e-30f);\n"
        "        float aic = float(T) * log(sig2) + 2.0f * float(k_par);\n"
        "        float den = (T > k_par + 1u) ? float(T - k_par - 1u) : 1.0f;\n"
        "        aicc_out[b] = aic + (2.0f * float(k_par) * float(k_par + 1u)) / den;\n"
        "    }\n"
        "    if (p.has_st != 0u) {\n"
        "        device float *so = st_out + (ulong)b * (ulong)st_str;\n"
        "        so[0] = l_end; so[1] = b_end;\n"
        "        for (uint k = 0u; k < m; k++) so[2u + k] = s_end[k];\n"
        "    }\n"
        "    float sig2_mle = best_sse / float(T);\n"
        "    float phi_sum = 0.0f, phi_pow = 1.0f, c2_sum = 0.0f;\n"
        "    device float *fco = (p.has_fc != 0u) ? (fc_out + (ulong)b * (ulong)H) : nullptr;\n"
        "    device float *vao = (p.has_var != 0u) ? (var_out + (ulong)b * (ulong)H) : nullptr;\n"
        "    for (uint h = 1u; h <= H; h++) {\n"
        "        if (ht) { phi_pow *= best_hp.w; phi_sum += phi_pow; }\n"
        "        float base = fma(phi_sum, b_end, l_end);\n"
        "        float fv = ms ? (base * s_end[(h - 1u) % m]) : (hs ? (base + s_end[(h - 1u) % m]) : base);\n"
        "        if (!isfinite(fv)) { set_st(st, ST_RANGE); return; }\n"
        "        if (p.has_fc != 0u) fco[h - 1u] = fv;\n"
        "        if (p.has_var != 0u) {\n"
        "            float vh = sig2_mle * (1.0f + c2_sum);\n"
        "            if (!isfinite(vh)) { set_st(st, ST_RANGE); return; }\n"
        "            vao[h - 1u] = vh;\n"
        "            float cj = best_hp.x + (ht ? best_hp.y * phi_sum : 0.0f) + ((hs && (h % m == 0u)) ? best_hp.z : 0.0f);\n"
        "            c2_sum = fma(cj, cj, c2_sum);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ts_ets_summary(device const float *sse_out [[buffer(0)]],\n"
        "                           device const float *fc_out [[buffer(1)]],\n"
        "                           device TsStat *st [[buffer(2)]],\n"
        "                           device uint *sum_out [[buffer(3)]],\n"
        "                           constant TsEtsP &p [[buffer(4)]],\n"
        "                           uint tid [[thread_position_in_threadgroup]]) {\n"
        "    uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    const uint span = p.b_end - p.b_start;\n"
        "    const ulong cnt = (p.horizon > 0u && p.has_fc != 0u) ? ((ulong)span * (ulong)p.horizon) : (ulong)span;\n"
        "    float ts = 0.0f, pk = 0.0f; TsSsq acc = {0.0f, 0.0f};\n"
        "    if (sf == 0u) {\n"
        "        for (uint i = tid; i < span; i += 256u) ts += sse_out[p.b_start + i];\n"
        "        if (p.horizon > 0u && p.has_fc != 0u) {\n"
        "            ulong base = (ulong)p.b_start * (ulong)p.horizon;\n"
        "            for (ulong i = tid; i < cnt; i += 256ull) {\n"
        "                float v = fc_out[base + i];\n"
        "                if (isfinite(v)) { acc = ssq_add(acc, v); pk = max(pk, fabs(v)); }\n"
        "            }\n"
        "        } else {\n"
        "            for (uint i = tid; i < span; i += 256u) {\n"
        "                float v = sse_out[p.b_start + i];\n"
        "                if (isfinite(v)) { acc = ssq_add(acc, v); pk = max(pk, fabs(v)); }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float sh_t[256], sh_p[256]; threadgroup TsSsq sh_s[256];\n"
        "    sh_t[tid] = ts; sh_p[tid] = pk; sh_s[tid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_t[tid] += sh_t[tid + s]; sh_p[tid] = max(sh_p[tid], sh_p[tid + s]);\n"
        "            sh_s[tid] = ssq_merge(sh_s[tid], sh_s[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->total = sh_t[0]; st->ssq = sh_s[0]; st->peak = sh_p[0];\n"
        "        float rms = (cnt > 0ull && sh_s[0].sc > 0.0f)\n"
        "            ? (sh_s[0].sc * sqrt(sh_s[0].ss / float(cnt))) : 0.0f;\n"
        "        if (p.has_sum != 0u) {\n"
        "            write_summary_words(sum_out, sf, sh_t[0], rms, sh_p[0], span, p.horizon);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Op 6: Batched Multi-Lag ACF, Durbin-Levinson PACF, CCF & Robust STL ----\n"
        "kernel void ts_acf_ccf_pacf(device const float *sx [[buffer(0)]],\n"
        "                            device const float *sy [[buffer(1)]],\n"
        "                            device float *xc_ws [[buffer(2)]],\n"
        "                            device float *yc_ws [[buffer(3)]],\n"
        "                            device float *rb_ws [[buffer(4)]],\n"
        "                            device float *acf_out [[buffer(5)]],\n"
        "                            device float *pacf_out [[buffer(6)]],\n"
        "                            device float *ccf_out [[buffer(7)]],\n"
        "                            device float *lag1_tmp [[buffer(8)]],\n"
        "                            device TsStat *st [[buffer(9)]],\n"
        "                            constant TsAcfStlP &p [[buffer(10)]],\n"
        "                            uint b_rel [[threadgroup_position_in_grid]],\n"
        "                            uint tid [[thread_position_in_threadgroup]]) {\n"
        "    const uint b = p.b_start + b_rel;\n"
        "    if (b >= p.b_end) return;\n"
        "    const uint n = p.len, L = p.max_lag;\n"
        "    device const float *xb = sx + (ulong)b * (ulong)n;\n"
        "    device const float *yb = (p.has_y != 0u) ? (sy + (ulong)b * (ulong)n) : nullptr;\n"
        "    device float *xc = xc_ws + (ulong)b_rel * (ulong)n;\n"
        "    device float *yc = yc_ws + (ulong)b_rel * (ulong)n;\n"
        "    device float *rb = rb_ws + (ulong)b_rel * (ulong)(L + 1u);\n"
        "\n"
        "    uint bad = 0u;\n"
        "    float2 mx = float2(0.0f, 0.0f), my = float2(0.0f, 0.0f);\n"
        "    for (uint i = tid; i < n; i += 256u) {\n"
        "        float vx = xb[i];\n"
        "        if (!isfinite(vx)) bad = 1u;\n"
        "        else mx = df_add(mx, df_make(vx));\n"
        "        if (p.has_y != 0u) {\n"
        "            float vy = yb[i];\n"
        "            if (!isfinite(vy)) bad = 1u;\n"
        "            else my = df_add(my, df_make(vy));\n"
        "        }\n"
        "    }\n"
        "    threadgroup uint sh_b[256]; threadgroup float2 sh_a[256], sh_c[256];\n"
        "    sh_b[tid] = bad; sh_a[tid] = mx; sh_c[tid] = my;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_b[tid] |= sh_b[tid + s];\n"
        "            sh_a[tid] = df_add(sh_a[tid], sh_a[tid + s]);\n"
        "            sh_c[tid] = df_add(sh_c[tid], sh_c[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (sh_b[0] != 0u) { if (tid == 0u) set_st(st, ST_NONFINITE); return; }\n"
        "    if (p.has_acf == 0u && p.has_pacf == 0u && p.has_ccf == 0u) return;\n"
        "\n"
        "    float2 mean_x = df_div(sh_a[0], df_make(float(n)));\n"
        "    float2 mean_y = df_div(sh_c[0], df_make(float(n)));\n"
        "    float xmax = 0.0f, ymax = 0.0f;\n"
        "    threadgroup float sh_x[2048];\n"
        "    const bool sm_x = (n <= 2048u);\n"
        "    for (uint i = tid; i < n; i += 256u) {\n"
        "        float2 dx = df_sub(df_make(xb[i]), mean_x);\n"
        "        float dxf = dx.x + dx.y;\n"
        "        xc[i] = dxf;\n"
        "        if (sm_x) sh_x[i] = dxf;\n"
        "        xmax = max(xmax, fabs(dxf));\n"
        "        if (p.has_ccf != 0u && p.has_y != 0u) {\n"
        "            float2 dy = df_sub(df_make(yb[i]), mean_y);\n"
        "            float dyf = dy.x + dy.y;\n"
        "            yc[i] = dyf; ymax = max(ymax, fabs(dyf));\n"
        "        }\n"
        "    }\n"
        "    threadgroup float sh_mx[256], sh_my[256];\n"
        "    sh_mx[tid] = xmax; sh_my[tid] = ymax;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) { sh_mx[tid] = max(sh_mx[tid], sh_mx[tid + s]); sh_my[tid] = max(sh_my[tid], sh_my[tid + s]); }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float xm = sh_mx[0], ym = sh_my[0];\n"
        "    float2 ssx = float2(0.0f, 0.0f), ssy = float2(0.0f, 0.0f);\n"
        "    if (xm > 0.0f) for (uint i = tid; i < n; i += 256u) { float r = (sm_x ? sh_x[i] : xc[i]) / xm; ssx = df_add(ssx, df_two_prod(r, r)); }\n"
        "    if (p.has_ccf != 0u && p.has_y != 0u && ym > 0.0f) for (uint i = tid; i < n; i += 256u) { float r = yc[i] / ym; ssy = df_add(ssy, df_two_prod(r, r)); }\n"
        "    sh_a[tid] = ssx; sh_c[tid] = ssy;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) { sh_a[tid] = df_add(sh_a[tid], sh_a[tid + s]); sh_c[tid] = df_add(sh_c[tid], sh_c[tid + s]); }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float nx = (xm > 0.0f) ? (xm * sqrt(max(sh_a[0].x + sh_a[0].y, 0.0f))) : 0.0f;\n"
        "    float ny = (ym > 0.0f) ? (ym * sqrt(max(sh_c[0].x + sh_c[0].y, 0.0f))) : 0.0f;\n"
        "    bool flat_x = !(nx > 0.0f) || nx <= 1e-7f * sqrt(float(n)) * fabs(mean_x.x);\n"
        "    bool flat_y = !(ny > 0.0f) || ny <= 1e-7f * sqrt(float(n)) * fabs(mean_y.x);\n"
        "    if (!flat_x) {\n"
        "        for (uint i = tid; i < n; i += 256u) {\n"
        "            float v = (sm_x ? sh_x[i] : xc[i]) / nx;\n"
        "            xc[i] = v; if (sm_x) sh_x[i] = v;\n"
        "        }\n"
        "    }\n"
        "    if (p.has_ccf != 0u && p.has_y != 0u && !flat_y) {\n"
        "        for (uint i = tid; i < n; i += 256u) yc[i] = yc[i] / ny;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "\n"
        "    if (p.has_acf != 0u || p.has_pacf != 0u) {\n"
        "        for (uint k = tid; k <= L; k += 256u) {\n"
        "            float rk = 0.0f;\n"
        "            if (k == 0u) rk = 1.0f;\n"
        "            else if (!flat_x) {\n"
        "                uint lim = n - k;\n"
        "                float s = 0.0f;\n"
        "                if (sm_x) { for (uint i = 0u; i < lim; i++) s = fma(sh_x[i], sh_x[i + k], s); }\n"
        "                else { for (uint i = 0u; i < lim; i++) s = fma(xc[i], xc[i + k], s); }\n"
        "                rk = clamp(s, -1.0f, 1.0f);\n"
        "            }\n"
        "            rb[k] = rk;\n"
        "            if (p.has_acf != 0u) {\n"
        "                float vo = (p.unbiased != 0u && k > 0u) ? (rk * (float(n) / float(n - k))) : rk;\n"
        "                acf_out[(ulong)b * (ulong)(L + 1u) + (ulong)k] = vo;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        if (tid == 0u) lag1_tmp[b_rel] = (L >= 1u) ? rb[1] : 1.0f;\n"
        "        if (p.has_pacf != 0u && tid == 0u) {\n"
        "            // Exact double-float Durbin-Levinson on biased PSD rb[0..L]\n"
        "            device float *po = pacf_out + (ulong)b * (ulong)(L + 1u);\n"
        "            po[0] = 1.0f;\n"
        "            float2 v_err = float2(1.0f, 0.0f);\n"
        "            bool stop = false;\n"
        "            // Reuse xc/yc tail or local/threadgroup phi arrays (up to L <= 1024 in SRAM; else device)\n"
        "            for (uint k = 1u; k <= L; k++) {\n"
        "                if (stop || (v_err.x + v_err.y) <= 1e-10f) { po[k] = 0.0f; stop = true; continue; }\n"
        "                float2 num = df_make(rb[k]);\n"
        "                for (uint j = 1u; j < k; j++) num = df_sub(num, df_two_prod(xc[j], rb[k - j]));\n"
        "                float2 kap_df = df_div(num, v_err);\n"
        "                float kap = clamp(kap_df.x + kap_df.y, -1.0f + 1e-7f, 1.0f - 1e-7f);\n"
        "                po[k] = kap;\n"
        "                for (uint j = 1u; j < k; j++) yc[j] = fma(-kap, xc[k - j], xc[j]);\n"
        "                yc[k] = kap;\n"
        "                for (uint j = 1u; j <= k; j++) xc[j] = yc[j];\n"
        "                v_err = df_mul(v_err, df_sub(df_make(1.0f), df_two_prod(kap, kap)));\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    // Wait: if CCF also needed xc/yc, compute CCF BEFORE PACF overwrites xc/yc!\n"
        "}\n"
        "\n"
        "kernel void ts_ccf_only(device const float *sx [[buffer(0)]],\n"
        "                        device const float *sy [[buffer(1)]],\n"
        "                        device float *xc_ws [[buffer(2)]],\n"
        "                        device float *yc_ws [[buffer(3)]],\n"
        "                        device float *ccf_out [[buffer(4)]],\n"
        "                        device TsStat *st [[buffer(5)]],\n"
        "                        constant TsAcfStlP &p [[buffer(6)]],\n"
        "                        uint b_rel [[threadgroup_position_in_grid]],\n"
        "                        uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint b = p.b_start + b_rel;\n"
        "    if (b >= p.b_end) return;\n"
        "    const uint n = p.len, L = p.max_lag;\n"
        "    device const float *xb = sx + (ulong)b * (ulong)n;\n"
        "    device const float *yb = sy + (ulong)b * (ulong)n;\n"
        "    device float *xc = xc_ws + (ulong)b_rel * (ulong)n;\n"
        "    device float *yc = yc_ws + (ulong)b_rel * (ulong)n;\n"
        "    float2 mx = float2(0.0f), my = float2(0.0f);\n"
        "    for (uint i = tid; i < n; i += 256u) { mx = df_add(mx, df_make(xb[i])); my = df_add(my, df_make(yb[i])); }\n"
        "    threadgroup float2 sa[256], sb[256];\n"
        "    sa[tid] = mx; sb[tid] = my;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) { sa[tid] = df_add(sa[tid], sa[tid + s]); sb[tid] = df_add(sb[tid], sb[tid + s]); }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float2 mxf = df_div(sa[0], df_make(float(n))), myf = df_div(sb[0], df_make(float(n)));\n"
        "    float xm = 0.0f, ym = 0.0f;\n"
        "    for (uint i = tid; i < n; i += 256u) {\n"
        "        float dx = df_sub(df_make(xb[i]), mxf).x, dy = df_sub(df_make(yb[i]), myf).x;\n"
        "        xc[i] = dx; yc[i] = dy; xm = max(xm, fabs(dx)); ym = max(ym, fabs(dy));\n"
        "    }\n"
        "    threadgroup float sxm[256], sym[256];\n"
        "    sxm[tid] = xm; sym[tid] = ym;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) { sxm[tid] = max(sxm[tid], sxm[tid + s]); sym[tid] = max(sym[tid], sym[tid + s]); }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    xm = sxm[0]; ym = sym[0];\n"
        "    float2 ssx = float2(0.0f), ssy = float2(0.0f);\n"
        "    if (xm > 0.0f) for (uint i = tid; i < n; i += 256u) { float r = xc[i] / xm; ssx = df_add(ssx, df_two_prod(r, r)); }\n"
        "    if (ym > 0.0f) for (uint i = tid; i < n; i += 256u) { float r = yc[i] / ym; ssy = df_add(ssy, df_two_prod(r, r)); }\n"
        "    sa[tid] = ssx; sb[tid] = ssy;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) { sa[tid] = df_add(sa[tid], sa[tid + s]); sb[tid] = df_add(sb[tid], sb[tid + s]); }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float nx = (xm > 0.0f) ? (xm * sqrt(max(sa[0].x + sa[0].y, 0.0f))) : 0.0f;\n"
        "    float ny = (ym > 0.0f) ? (ym * sqrt(max(sb[0].x + sb[0].y, 0.0f))) : 0.0f;\n"
        "    bool fl = !(nx > 0.0f) || !(ny > 0.0f) || nx <= 1e-7f * sqrt(float(n)) * fabs(mxf.x) || ny <= 1e-7f * sqrt(float(n)) * fabs(myf.x);\n"
        "    if (!fl) for (uint i = tid; i < n; i += 256u) { xc[i] /= nx; yc[i] /= ny; }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    const uint l2 = 2u * L + 1u;\n"
        "    device float *co = ccf_out + (ulong)b * (ulong)l2;\n"
        "    for (uint idx = tid; idx < l2; idx += 256u) {\n"
        "        if (fl) { co[idx] = 0.0f; continue; }\n"
        "        int k = int(idx) - int(L);\n"
        "        uint ak = uint(k >= 0 ? k : -k);\n"
        "        uint lim = n - ak;\n"
        "        float s = 0.0f;\n"
        "        if (k >= 0) for (uint i = 0u; i < lim; i++) s = fma(xc[i], yc[i + ak], s);\n"
        "        else for (uint i = 0u; i < lim; i++) s = fma(xc[i + ak], yc[i], s);\n"
        "        if (p.unbiased != 0u && ak > 0u) s *= float(n) / float(n - ak);\n"
        "        co[idx] = s;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Parallel 256-thread Loess point helper\n"
        "static inline float gpu_loess_pt(device const float *y, device const float *rho,\n"
        "                                 bool has_rho, uint n, uint stride, uint base_off,\n"
        "                                 uint t, uint win, uint deg) {\n"
        "    uint w = min(win, n);\n"
        "    uint hw = w >> 1u;\n"
        "    uint lo, hi;\n"
        "    if (w >= n) { lo = 0u; hi = n - 1u; }\n"
        "    else if (t < hw) { lo = 0u; hi = w - 1u; }\n"
        "    else if (t + hw >= n) { hi = n - 1u; lo = n - w; }\n"
        "    else { lo = t - hw; hi = t + hw; }\n"
        "    float h = float(max(t - lo, hi - t) + 1u);\n"
        "    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f, m4 = 0.0f;\n"
        "    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;\n"
        "    for (uint j = lo; j <= hi; j++) {\n"
        "        float x = (float(j) - float(t)) / h;\n"
        "        float ax = fabs(x);\n"
        "        float t3 = 1.0f - ax * ax * ax;\n"
        "        float wj = (t3 > 0.0f) ? (t3 * t3 * t3) : 0.0f;\n"
        "        uint idx = base_off + j * stride;\n"
        "        if (has_rho) wj *= rho[idx];\n"
        "        if (wj <= 0.0f) continue;\n"
        "        float yj = y[idx];\n"
        "        m0 += wj; b0 = fma(wj, yj, b0);\n"
        "        if (deg >= 1u) {\n"
        "            float wx = wj * x, wx2 = wx * x;\n"
        "            m1 += wx; m2 += wx2; b1 = fma(wx, yj, b1);\n"
        "            if (deg >= 2u) { m3 = fma(wx2, x, m3); m4 = fma(wx2, x * x, m4); b2 = fma(wx2, yj, b2); }\n"
        "        }\n"
        "    }\n"
        "    if (!(m0 > 1e-25f)) return y[base_off + t * stride];\n"
        "    if (deg == 0u) return b0 / m0;\n"
        "    if (deg == 1u) {\n"
        "        float det = fma(m0, m2, -m1 * m1);\n"
        "        return (fabs(det) > 1e-6f * m0 * m2) ? ((m2 * b0 - m1 * b1) / det) : (b0 / m0);\n"
        "    }\n"
        "    float c00 = fma(m2, m4, -m3 * m3);\n"
        "    float c01 = -(fma(m1, m4, -m2 * m3));\n"
        "    float c02 = fma(m1, m3, -m2 * m2);\n"
        "    float det = fma(m0, c00, fma(m1, c01, m2 * c02));\n"
        "    float scd = m0 * m2 * m4;\n"
        "    if (scd > 0.0f && fabs(det) > 1e-6f * scd) return (c00 * b0 + c01 * b1 + c02 * b2) / det;\n"
        "    float d1 = fma(m0, m2, -m1 * m1);\n"
        "    return (fabs(d1) > 1e-6f * m0 * m2) ? ((m2 * b0 - m1 * b1) / d1) : (b0 / m0);\n"
        "}\n"
        "\n"
        "static inline float gpu_ma_padded_pt(device const float *src, uint n, uint m,\n"
        "                                     uint win, uint deg, uint t) {\n"
        "    uint hl = win >> 1u, hr = win - 1u - hl;\n"
        "    float sum = 0.0f;\n"
        "    for (int off = -int(hl); off <= int(hr); off++) {\n"
        "        int idx = int(t) + off;\n"
        "        float val;\n"
        "        if (idx >= 0 && idx < int(n)) val = src[idx];\n"
        "        else if (idx < 0) {\n"
        "            int i1 = idx + int(m), i2 = idx + 2 * int(m), i3 = idx + 3 * int(m);\n"
        "            while (i1 < 0) { i1 += int(m); i2 += int(m); i3 += int(m); }\n"
        "            if (deg >= 2u && i3 < int(n)) val = 3.0f * src[i1] - 3.0f * src[i2] + src[i3];\n"
        "            else if (deg >= 1u && i2 < int(n)) val = 2.0f * src[i1] - src[i2];\n"
        "            else val = src[i1 < int(n) ? i1 : 0];\n"
        "        } else {\n"
        "            int i1 = idx - int(m), i2 = idx - 2 * int(m), i3 = idx - 3 * int(m);\n"
        "            while (i1 >= int(n)) { i1 -= int(m); i2 -= int(m); i3 -= int(m); }\n"
        "            if (deg >= 2u && i3 >= 0) val = 3.0f * src[i1] - 3.0f * src[i2] + src[i3];\n"
        "            else if (deg >= 1u && i2 >= 0) val = 2.0f * src[i1] - src[i2];\n"
        "            else val = src[i1 >= 0 ? i1 : int(n - 1u)];\n"
        "        }\n"
        "        sum += val;\n"
        "    }\n"
        "    return sum / float(win);\n"
        "}\n"
        "\n"
        "static inline float gpu_loess_pt_sm(threadgroup const float *y, threadgroup const float *rho,\n"
        "                                    bool has_rho, uint n, uint stride, uint base_off,\n"
        "                                    uint t, uint win, uint deg) {\n"
        "    uint w = min(win, n);\n"
        "    uint hw = w >> 1u;\n"
        "    uint lo, hi;\n"
        "    if (w >= n) { lo = 0u; hi = n - 1u; }\n"
        "    else if (t < hw) { lo = 0u; hi = w - 1u; }\n"
        "    else if (t + hw >= n) { hi = n - 1u; lo = n - w; }\n"
        "    else { lo = t - hw; hi = t + hw; }\n"
        "    float h = float(max(t - lo, hi - t) + 1u);\n"
        "    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f, m4 = 0.0f;\n"
        "    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;\n"
        "    for (uint j = lo; j <= hi; j++) {\n"
        "        float x = (float(j) - float(t)) / h;\n"
        "        float ax = fabs(x);\n"
        "        float t3 = 1.0f - ax * ax * ax;\n"
        "        float wj = (t3 > 0.0f) ? (t3 * t3 * t3) : 0.0f;\n"
        "        uint idx = base_off + j * stride;\n"
        "        if (has_rho) wj *= rho[idx];\n"
        "        if (wj <= 0.0f) continue;\n"
        "        float yj = y[idx];\n"
        "        m0 += wj; b0 = fma(wj, yj, b0);\n"
        "        if (deg >= 1u) {\n"
        "            float wx = wj * x, wx2 = wx * x;\n"
        "            m1 += wx; m2 += wx2; b1 = fma(wx, yj, b1);\n"
        "            if (deg >= 2u) { m3 = fma(wx2, x, m3); m4 = fma(wx2, x * x, m4); b2 = fma(wx2, yj, b2); }\n"
        "        }\n"
        "    }\n"
        "    if (!(m0 > 1e-25f)) return y[base_off + t * stride];\n"
        "    if (deg == 0u) return b0 / m0;\n"
        "    if (deg == 1u) {\n"
        "        float det = fma(m0, m2, -m1 * m1);\n"
        "        return (fabs(det) > 1e-6f * m0 * m2) ? ((m2 * b0 - m1 * b1) / det) : (b0 / m0);\n"
        "    }\n"
        "    float c00 = fma(m2, m4, -m3 * m3);\n"
        "    float c01 = -(fma(m1, m4, -m2 * m3));\n"
        "    float c02 = fma(m1, m3, -m2 * m2);\n"
        "    float det = fma(m0, c00, fma(m1, c01, m2 * c02));\n"
        "    float scd = m0 * m2 * m4;\n"
        "    if (scd > 0.0f && fabs(det) > 1e-6f * scd) return (c00 * b0 + c01 * b1 + c02 * b2) / det;\n"
        "    float d1 = fma(m0, m2, -m1 * m1);\n"
        "    return (fabs(d1) > 1e-6f * m0 * m2) ? ((m2 * b0 - m1 * b1) / d1) : (b0 / m0);\n"
        "}\n"
        "\n"
        "static inline float gpu_ma_padded_pt_sm(threadgroup const float *src, uint n, uint m,\n"
        "                                        uint win, uint deg, uint t) {\n"
        "    uint hl = win >> 1u, hr = win - 1u - hl;\n"
        "    float sum = 0.0f;\n"
        "    for (int off = -int(hl); off <= int(hr); off++) {\n"
        "        int idx = int(t) + off;\n"
        "        float val;\n"
        "        if (idx >= 0 && idx < int(n)) val = src[idx];\n"
        "        else if (idx < 0) {\n"
        "            int i1 = idx + int(m), i2 = idx + 2 * int(m), i3 = idx + 3 * int(m);\n"
        "            while (i1 < 0) { i1 += int(m); i2 += int(m); i3 += int(m); }\n"
        "            if (deg >= 2u && i3 < int(n)) val = 3.0f * src[i1] - 3.0f * src[i2] + src[i3];\n"
        "            else if (deg >= 1u && i2 < int(n)) val = 2.0f * src[i1] - src[i2];\n"
        "            else val = src[i1 < int(n) ? i1 : 0];\n"
        "        } else {\n"
        "            int i1 = idx - int(m), i2 = idx - 2 * int(m), i3 = idx - 3 * int(m);\n"
        "            while (i1 >= int(n)) { i1 -= int(m); i2 -= int(m); i3 -= int(m); }\n"
        "            if (deg >= 2u && i3 >= 0) val = 3.0f * src[i1] - 3.0f * src[i2] + src[i3];\n"
        "            else if (deg >= 1u && i2 >= 0) val = 2.0f * src[i1] - src[i2];\n"
        "            else val = src[i1 >= 0 ? i1 : int(n - 1u)];\n"
        "        }\n"
        "        sum += val;\n"
        "    }\n"
        "    return sum / float(win);\n"
        "}\n"
        "\n"
        "// 256 threads/series: SRAM-cached parallel STL Loess + padded MA + unified bisquare median!\n"
        "kernel void ts_stl_solve(device const float *sx [[buffer(0)]],\n"
        "                         device float *stl_ws [[buffer(1)]],\n"
        "                         device float *tr_out [[buffer(2)]],\n"
        "                         device float *se_out [[buffer(3)]],\n"
        "                         device float *re_out [[buffer(4)]],\n"
        "                         device TsStat *st [[buffer(5)]],\n"
        "                         constant TsAcfStlP &p [[buffer(6)]],\n"
        "                         uint b_rel [[threadgroup_position_in_grid]],\n"
        "                         uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint b = p.b_start + b_rel;\n"
        "    if (b >= p.b_end) return;\n"
        "    const uint n = p.len, per = p.period, deg = p.deg;\n"
        "    device const float *Y = sx + (ulong)b * (ulong)n;\n"
        "    device float *base = stl_ws + (ulong)b_rel * 6ull * (ulong)n;\n"
        "    device float *T_a = base;\n"
        "    device float *S_a = base + n;\n"
        "    device float *rho = base + 2u * n;\n"
        "    device float *t0 = base + 3u * n;\n"
        "    device float *t1 = base + 4u * n;\n"
        "    device float *t2 = base + 5u * n;\n"
        "\n"
        "    const bool use_sm = (n <= 2048u);\n"
        "    threadgroup float sh_a[2048];\n"
        "    threadgroup float sh_r[2048];\n"
        "    threadgroup float sh_s[256];\n"
        "    threadgroup uint sh_cnt[256];\n"
        "    threadgroup uint sh_cnt2[256];\n"
        "\n"
        "    for (uint i = tid; i < n; i += 256u) {\n"
        "        T_a[i] = 0.0f; S_a[i] = 0.0f;\n"
        "        if (use_sm) sh_r[i] = 1.0f;\n"
        "        else rho[i] = 1.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint out_it = 0u; out_it <= p.n_out; out_it++) {\n"
        "        for (uint in_it = 0u; in_it < p.n_in; in_it++) {\n"
        "            if (per >= 2u) {\n"
        "                for (uint i = tid; i < n; i += 256u) {\n"
        "                    float v = Y[i] - T_a[i];\n"
        "                    if (use_sm) sh_a[i] = v;\n"
        "                    else t1[i] = v;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                for (uint i = tid; i < n; i += 256u) {\n"
        "                    uint ph = i % per, c = i / per;\n"
        "                    uint cnt = (n - 1u - ph) / per + 1u;\n"
        "                    t0[i] = use_sm\n"
        "                        ? gpu_loess_pt_sm(sh_a, sh_r, true, cnt, per, ph, c, p.s_win, deg)\n"
        "                        : gpu_loess_pt(t1, rho, true, cnt, per, ph, c, p.s_win, deg);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device);\n"
        "                if (use_sm) {\n"
        "                    for (uint i = tid; i < n; i += 256u) sh_a[i] = t0[i];\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    for (uint i = tid; i < n; i += 256u) t1[i] = gpu_ma_padded_pt_sm(sh_a, n, per, per, deg, i);\n"
        "                    threadgroup_barrier(mem_flags::mem_device);\n"
        "                    for (uint i = tid; i < n; i += 256u) sh_a[i] = t1[i];\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    for (uint i = tid; i < n; i += 256u) t2[i] = gpu_ma_padded_pt_sm(sh_a, n, per, per, deg, i);\n"
        "                    threadgroup_barrier(mem_flags::mem_device);\n"
        "                    for (uint i = tid; i < n; i += 256u) sh_a[i] = t2[i];\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    for (uint i = tid; i < n; i += 256u) t1[i] = gpu_ma_padded_pt_sm(sh_a, n, per, 3u, deg, i);\n"
        "                    threadgroup_barrier(mem_flags::mem_device);\n"
        "                    for (uint i = tid; i < n; i += 256u) sh_a[i] = t1[i];\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                } else {\n"
        "                    for (uint i = tid; i < n; i += 256u) t1[i] = gpu_ma_padded_pt(t0, n, per, per, deg, i);\n"
        "                    threadgroup_barrier(mem_flags::mem_device);\n"
        "                    for (uint i = tid; i < n; i += 256u) t2[i] = gpu_ma_padded_pt(t1, n, per, per, deg, i);\n"
        "                    threadgroup_barrier(mem_flags::mem_device);\n"
        "                    for (uint i = tid; i < n; i += 256u) t1[i] = gpu_ma_padded_pt(t2, n, per, 3u, deg, i);\n"
        "                    threadgroup_barrier(mem_flags::mem_device);\n"
        "                }\n"
        "                uint lp_win = max(per | 1u, 3u);\n"
        "                float sm = 0.0f;\n"
        "                for (uint i = tid; i < n; i += 256u) {\n"
        "                    float lp = use_sm\n"
        "                        ? gpu_loess_pt_sm(sh_a, sh_r, false, n, 1u, 0u, i, lp_win, deg)\n"
        "                        : gpu_loess_pt(t1, nullptr, false, n, 1u, 0u, i, lp_win, deg);\n"
        "                    float sv = t0[i] - lp;\n"
        "                    S_a[i] = sv; sm += sv;\n"
        "                }\n"
        "                sh_s[tid] = sm;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "                for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "                    if (tid < s) sh_s[tid] += sh_s[tid + s];\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "                float smean = sh_s[0] / float(n);\n"
        "                for (uint i = tid; i < n; i += 256u) {\n"
        "                    float sv = S_a[i] - smean;\n"
        "                    S_a[i] = sv;\n"
        "                    if (use_sm) sh_a[i] = Y[i] - sv;\n"
        "                    else t0[i] = Y[i] - sv;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            } else {\n"
        "                for (uint i = tid; i < n; i += 256u) {\n"
        "                    S_a[i] = 0.0f;\n"
        "                    if (use_sm) sh_a[i] = Y[i];\n"
        "                    else t0[i] = Y[i];\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            for (uint i = tid; i < n; i += 256u) {\n"
        "                T_a[i] = use_sm\n"
        "                    ? gpu_loess_pt_sm(sh_a, sh_r, true, n, 1u, 0u, i, p.t_win, deg)\n"
        "                    : gpu_loess_pt(t0, rho, true, n, 1u, 0u, i, p.t_win, deg);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "        if (out_it < p.n_out) {\n"
        "            float rmax = 0.0f;\n"
        "            for (uint i = tid; i < n; i += 256u) {\n"
        "                float ar = fabs(Y[i] - T_a[i] - S_a[i]);\n"
        "                if (use_sm) sh_a[i] = ar;\n"
        "                else t0[i] = ar;\n"
        "                rmax = max(rmax, ar);\n"
        "            }\n"
        "            sh_s[tid] = rmax;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "            for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "                if (tid < s) sh_s[tid] = max(sh_s[tid], sh_s[tid + s]);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            // Unified parallel binary-search median for BOTH odd and even n in 1 pass!\n"
        "            float hi_h = sh_s[0], lo_h = 0.0f;\n"
        "            float hi_l = sh_s[0], lo_l = 0.0f;\n"
        "            uint k_hi = n / 2u, k_lo = (n - 1u) / 2u;\n"
        "            bool even_n = (k_lo != k_hi);\n"
        "            for (uint bs = 0u; bs < 25u; bs++) {\n"
        "                float mh = 0.5f * lo_h + 0.5f * hi_h;\n"
        "                float ml = 0.5f * lo_l + 0.5f * hi_l;\n"
        "                uint ch = 0u, cl = 0u;\n"
        "                for (uint i = tid; i < n; i += 256u) {\n"
        "                    float v = use_sm ? sh_a[i] : t0[i];\n"
        "                    if (v <= mh) ch++;\n"
        "                    if (even_n && v <= ml) cl++;\n"
        "                }\n"
        "                sh_cnt[tid] = ch;\n"
        "                if (even_n) sh_cnt2[tid] = cl;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "                    if (tid < s) {\n"
        "                        sh_cnt[tid] += sh_cnt[tid + s];\n"
        "                        if (even_n) sh_cnt2[tid] += sh_cnt2[tid + s];\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "                if (sh_cnt[0] > k_hi) hi_h = mh; else lo_h = mh;\n"
        "                if (even_n) { if (sh_cnt2[0] > k_lo) hi_l = ml; else lo_l = ml; }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            float med = even_n ? (0.25f * (lo_h + hi_h + lo_l + hi_l))\n"
        "                               : (0.5f * lo_h + 0.5f * hi_h);\n"
        "            float h6 = 6.0f * med;\n"
        "            for (uint i = tid; i < n; i += 256u) {\n"
        "                float rv;\n"
        "                if (h6 > 1e-12f) {\n"
        "                    float u = (use_sm ? sh_a[i] : t0[i]) / h6;\n"
        "                    rv = (u >= 1.0f) ? 0.0f : ((1.0f - u * u) * (1.0f - u * u));\n"
        "                } else rv = 1.0f;\n"
        "                if (use_sm) sh_r[i] = rv;\n"
        "                else rho[i] = rv;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    ulong boff = (ulong)b * (ulong)n;\n"
        "    for (uint i = tid; i < n; i += 256u) {\n"
        "        float tf = T_a[i], sf_v = S_a[i], rf = Y[i] - tf - sf_v;\n"
        "        if (p.has_tr != 0u) tr_out[boff + i] = tf;\n"
        "        if (p.has_se != 0u) se_out[boff + i] = sf_v;\n"
        "        if (p.has_re != 0u) re_out[boff + i] = rf;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void ts_acf_stl_summary(device const float *acf_out [[buffer(0)]],\n"
        "                               device const float *tr_out [[buffer(1)]],\n"
        "                               device const float *lag1_tmp [[buffer(2)]],\n"
        "                               device TsStat *st [[buffer(3)]],\n"
        "                               device uint *sum_out [[buffer(4)]],\n"
        "                               constant TsAcfStlP &p [[buffer(5)]],\n"
        "                               uint tid [[thread_position_in_threadgroup]]) {\n"
        "    uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    const uint span = p.b_end - p.b_start;\n"
        "    float ls = 0.0f, pk = 0.0f; TsSsq acc = {0.0f, 0.0f};\n"
        "    ulong cnt = 0ull;\n"
        "    if (sf == 0u) {\n"
        "        if (p.has_acf != 0u || p.has_pacf != 0u) {\n"
        "            for (uint i = tid; i < span; i += 256u) ls += lag1_tmp[i];\n"
        "        }\n"
        "        if (p.has_acf != 0u) {\n"
        "            cnt = (ulong)span * (ulong)(p.max_lag + 1u);\n"
        "            ulong base = (ulong)p.b_start * (ulong)(p.max_lag + 1u);\n"
        "            for (ulong i = tid; i < cnt; i += 256ull) {\n"
        "                float v = acf_out[base + i];\n"
        "                if (isfinite(v)) { acc = ssq_add(acc, v); pk = max(pk, fabs(v)); }\n"
        "            }\n"
        "        } else if (p.has_tr != 0u) {\n"
        "            cnt = (ulong)span * (ulong)p.len;\n"
        "            ulong base = (ulong)p.b_start * (ulong)p.len;\n"
        "            for (ulong i = tid; i < cnt; i += 256ull) {\n"
        "                float v = tr_out[base + i];\n"
        "                if (isfinite(v)) { acc = ssq_add(acc, v); pk = max(pk, fabs(v)); }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float sh_l[256], sh_p[256]; threadgroup TsSsq sh_s[256];\n"
        "    sh_l[tid] = ls; sh_p[tid] = pk; sh_s[tid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_l[tid] += sh_l[tid + s]; sh_p[tid] = max(sh_p[tid], sh_p[tid + s]);\n"
        "            sh_s[tid] = ssq_merge(sh_s[tid], sh_s[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->total = sh_l[0]; st->ssq = sh_s[0]; st->peak = sh_p[0];\n"
        "        float rms = (cnt > 0ull && sh_s[0].sc > 0.0f)\n"
        "            ? (sh_s[0].sc * sqrt(sh_s[0].ss / float(cnt))) : 0.0f;\n"
        "        if (p.has_sum != 0u) {\n"
        "            write_summary_words(sum_out, sf, (span > 0u) ? (sh_l[0] / float(span)) : 0.0f,\n"
        "                                rms, sh_p[0], span, p.max_lag + 1u);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Runtime MSL Pipeline Cache (ARC-Safe Teardown & Simdgroup-32 Guard)
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_FILL_U64,
    K_MP_SCALE,
    K_MP_PRECOMPUTE,
    K_MP_SCAMP_SELF,
    K_MP_SCAMP_AB,
    K_MP_FINALIZE,
    K_MP_SUMMARY,
    K_PELT_PREFIX,
    K_PELT_SOLVE,
    K_PELT_SUMMARY,
    K_LS_CHECK_FREQS,
    K_LS_PREP,
    K_LS_DIRECT,
    K_LS_DIRECT_SHARED,
    K_LS_SHARED_BASIS,
    K_LS_SHARED_GEMM,
    K_LS_FFT_EXTIRP,
    K_FFT_BITREV,
    K_FFT_STAGE,
    K_LS_FFT_EVAL,
    K_LS_PEAK_FAP,
    K_LS_SUMMARY,
    K_DMD_PREP_QR,
    K_DMD_SVD_ATIL,
    K_DMD_SVD_ATIL_SRAM,
    K_DMD_SCHUR_FC,
    K_DMD_SCHUR_FC_SRAM,
    K_DMD_SUMMARY,
    K_ETS_SOLVE,
    K_ETS_SUMMARY,
    K_ACF_CCF_PACF,
    K_CCF_ONLY,
    K_STL_SOLVE,
    K_ACF_STL_SUMMARY,
    K_COUNT
};

static const char *const k_ts_names[K_COUNT] = {
    "ts_zero_u32",       "ts_fill_u64",      "ts_mp_scale",
    "ts_mp_precompute",  "ts_mp_scamp_self", "ts_mp_scamp_ab",
    "ts_mp_finalize",    "ts_mp_summary",    "ts_pelt_prefix",
    "ts_pelt_solve",     "ts_pelt_summary",  "ts_ls_check_freqs",
    "ts_ls_prep",        "ts_ls_direct",     "ts_ls_direct_shared",
    "ts_ls_shared_basis", "ts_ls_shared_gemm",
    "ts_ls_fft_extirp",  "ts_fft_bitrev",    "ts_fft_stage",
    "ts_ls_fft_eval",    "ts_ls_peak_fap",   "ts_ls_summary",
    "ts_dmd_prep_qr",    "ts_dmd_svd_atil",  "ts_dmd_svd_atil_sram",
    "ts_dmd_schur_fc",   "ts_dmd_schur_fc_sram", "ts_dmd_summary",
    "ts_ets_solve",      "ts_ets_summary",   "ts_acf_ccf_pacf",
    "ts_ccf_only",       "ts_stl_solve",     "ts_acf_stl_summary",
};

typedef struct ts_gpu_cache {
    __strong id<MTLDevice> dev;
    __strong id<MTLLibrary> lib;
    __strong id<MTLComputePipelineState> pso[K_COUNT];
    struct ts_gpu_cache *next;
} ts_gpu_cache;

static pthread_mutex_t g_ts_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static ts_gpu_cache *g_ts_cache_head = NULL;

static void clear_ts_cache(ts_gpu_cache *c)
{
    if (c == NULL) return;
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
    c->lib = nil;
    c->dev = nil;
}

static ts_gpu_cache *get_ts_gpu_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_ts_cache_lock);
    for (ts_gpu_cache *p = g_ts_cache_head; p != NULL; p = p->next) {
        if (p->dev == dev) {
            pthread_mutex_unlock(&g_ts_cache_lock);
            return p;
        }
    }
    NSString *src = [[ts_metal_source_part1()
        stringByAppendingString:ts_metal_source_part2()]
        stringByAppendingString:ts_metal_source_part3()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_1;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile ts Metal library");
        pthread_mutex_unlock(&g_ts_cache_lock);
        return NULL;
    }
    ts_gpu_cache *node = (ts_gpu_cache *)calloc(1u, sizeof(ts_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msz, "out of memory allocating ts GPU cache");
        pthread_mutex_unlock(&g_ts_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;
    int ok = 1;
    for (int i = 0; i < K_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:k_ts_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            set_msg(msg, msz, "missing ts Metal kernel function");
            ok = 0;
            break;
        }
        node->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (node->pso[i] == nil) {
            set_msg(msg, msz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "failed to build ts compute pipeline");
            ok = 0;
            break;
        }
    }
    if (!ok) {
        clear_ts_cache(node);
        free(node);
        pthread_mutex_unlock(&g_ts_cache_lock);
        return NULL;
    }
    node->next = g_ts_cache_head;
    g_ts_cache_head = node;
    pthread_mutex_unlock(&g_ts_cache_lock);
    return node;
}

static inline int pso_fits(const ts_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k] != nil && c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

static inline int pso_fits_sg32(const ts_gpu_cache *c, int k, uint32_t tg)
{
    return pso_fits(c, k, tg) && c->pso[k].threadExecutionWidth == 32u;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, 4 GiB Cap)
// ---------------------------------------------------------------------------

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
    SC_DUMMY,
    SC_PRIV_COUNT
};

enum {
    SH_STAT = 0,
    SH_AUX0,
    SH_COUNT
};

typedef struct ts_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} ts_need;

@interface BmTsScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmTsScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

@interface BmTsScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmTsScratch *> *_free;
}
- (BmTsScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmTsScratch *)sc;
@end

@implementation BmTsScratchPool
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
- (BmTsScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmTsScratch *picked = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmTsScratch *cand = _free[i];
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
    BmTsScratch *sc = [[BmTsScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = ev;
    sc.doneSig = 0ull;
    return sc;
}
- (void)recycle:(BmTsScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < TS_POOL_KEEP) {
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

static int sc_prepare(BmTsScratch *sc, id<MTLDevice> dev, const ts_need *need)
{
    size_t total = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > TS_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > TS_SCRATCH_MAX_TOTAL - total) return 0;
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

// ---------------------------------------------------------------------------
// Adaptive Shape-Keyed HETERO Tracker & Context Lifecycle
// ---------------------------------------------------------------------------

enum {
    TOP_MP = 0,
    TOP_PELT = 1,
    TOP_LS = 2,
    TOP_DMD = 3,
    TOP_ETS = 4,
    TOP_ACF_STL = 5,
    TOP_COUNT = 6
};

#define TS_HETERO_SLOTS 8u

typedef struct ts_hetero_track {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double frac;
} ts_hetero_track;

struct bm_gpu_ts {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    ts_gpu_cache *cache;
    BmTsScratchPool *pool;
    bm_ts_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    ts_hetero_track tracks[TOP_COUNT][TS_HETERO_SLOTS];
    uint32_t next_evict[TOP_COUNT];
};

static pthread_mutex_t g_ts_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static ts_gpu_cache *lazy_cache_build(bm_gpu_ts *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    ts_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_ts_build_lock);
    if (c->cache == NULL) {
        ts_gpu_cache *built = get_ts_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    ts_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_ts_build_lock);
    return out;
}

static ts_gpu_cache *lazy_cache_get(const bm_gpu_ts *ctx_in)
{
    return lazy_cache_build((bm_gpu_ts *)ctx_in, NULL, 0u);
}

static inline uint64_t ts_shape_key(uint32_t op, uint64_t a, uint64_t b,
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

static ts_hetero_track *hetero_find_locked(bm_gpu_ts *ctx, uint32_t op,
                                           uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < TS_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % TS_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    ts_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

static double hetero_choose_frac(bm_gpu_ts *ctx, uint32_t op, uint64_t key,
                                 double init_frac, int *is_probe_out)
{
    *is_probe_out = 0;
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return (double)ov;
    }
    ts_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    double f = tr->frac;
    if (tr->calls == 0u) {
        *is_probe_out = 1;
        f = init_frac;
    } else if (tr->calls == 1u) {
        *is_probe_out = 2;
        f = 1.0;
    } else if (tr->calls < TS_HETERO_CAL_CALLS) {
        *is_probe_out = 1;
        if (f <= 0.0 || f >= 1.0) f = init_frac;
    } else if (tr->recal != 0u) {
        *is_probe_out = 1;
        if (f <= 0.0) f = TS_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = init_frac;
    } else if (tr->calls == TS_HETERO_ALONE_TICK) {
        *is_probe_out = 2;
        f = 1.0;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_ts *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    ts_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    tr->calls++;
    tr->recal = ((tr->calls & (TS_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;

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
                               : (1.0 - TS_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     TS_HETERO_RATE_ALPHA * r;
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
                               : (1.0 - TS_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     TS_HETERO_RATE_ALPHA * r;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }

    // Only update split rates when both sides' actual execution times were measured
    // (on probe / info calls where gpu_ns > 0). Never substitute wall_ns for gpu_ns
    // when CPU ran concurrently, or a slow CPU slice would masquerade as slow GPU.
    if (!(g_ns > 0.0 && c_ns > 0.0)) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    double oh = (double)TS_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns > oh ? (g_ns - 0.5 * oh) : g_ns;
        double gr = (double)g_items / eff_g;
        if (tr->calls <= TS_HETERO_CAL_CALLS || tr->gpu_rate <= 0.0 ||
            gr > tr->gpu_rate * TS_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * TS_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - TS_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           TS_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->calls <= TS_HETERO_CAL_CALLS || tr->cpu_rate <= 0.0 ||
            cr > tr->cpu_rate * TS_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * TS_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - TS_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           TS_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < TS_HETERO_MIN_FRAC) nf = 0.0;
        else if (nf > TS_HETERO_MAX_FRAC) nf = 1.0;
        if (tr->gpu_alone_ns > 0.0 && nf >= 0.5 && wall_ns > tr->gpu_alone_ns * 1.01) nf = 1.0;
        if (tr->calls <= TS_HETERO_CAL_CALLS ||
            fabs(nf - tr->frac) >= TS_HETERO_HYSTERESIS || tr->frac <= 0.0 ||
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
    // Exact discrete makespan minimizer over {0, step, 2*step, ..., max_k*step, total}
    const double inv_g = 1.0 / frac;
    const double inv_c = 1.0 / (1.0 - frac);
    uint32_t best_g = total;
    double best_t = (double)total * inv_g;
    double t_cpu = (double)total * inv_c;
    if (t_cpu < best_t) { best_t = t_cpu; best_g = 0u; }
    uint64_t k_est = (uint64_t)((frac * (double)total) / (double)step);
    uint64_t k_lo = (k_est > 1ull) ? (k_est - 1ull) : 1ull;
    uint64_t k_hi = (k_est + 2ull < max_k) ? (k_est + 2ull) : max_k;
    for (uint64_t k = k_lo; k <= k_hi; k++) {
        uint32_t g = (uint32_t)(k * step);
        double tg = (double)g * inv_g;
        double tc = (double)(total - g) * inv_c;
        double tm = tg > tc ? tg : tc;
        if (tm < best_t) { best_t = tm; best_g = g; }
    }
    return best_g;
}

bm_status bm_gpu_ts_create(void *device, void *queue, bm_ts_mode mode,
                           bm_gpu_ts **out, char *message, size_t message_size)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_ts_mode");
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
        BmTsScratchPool *pool = [[BmTsScratchPool alloc] init];
        if (pool == nil) {
            set_msg(message, message_size, "failed to create scratch pool");
            return BM_ERR_MEMORY;
        }
        bm_gpu_ts *ctx = (bm_gpu_ts *)calloc(1u, sizeof(bm_gpu_ts));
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
    if (mode != BM_TS_CPU && mode != BM_TS_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_ts_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_ts_free(bm_gpu_ts *ctx)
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

bm_status bm_gpu_ts_set_split(bm_gpu_ts *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

static inline int any_private_bufs(const bm_ts_buf *bufs, size_t count)
{
    for (size_t i = 0u; i < count; i++) {
        if (bufs[i].buf != NULL &&
            is_private_buf((__bridge id<MTLBuffer>)bufs[i].buf)) {
            return 1;
        }
    }
    return 0;
}

static inline bm_status validate_sync_mode_bufs(bm_gpu_ts *ctx,
                                                const bm_ts_buf *all,
                                                size_t count, int *has_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    int hp = any_private_bufs(all, count);
    if (hp && (ctx->mode == BM_TS_CPU || ctx->mode == BM_TS_HETERO)) {
        return BM_ERR_ARG;
    }
    if (has_priv_out != NULL) *has_priv_out = hp;
    return BM_OK;
}

static inline void *shared_ptr(bm_ts_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (uint8_t *)mb.contents + b.off;
}

static bm_status wait_cb_sc(id<MTLCommandBuffer> cb, BmTsScratch *sc,
                            int want_gpu_ts, double *gpu_ns_out)
{
    const uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sc.doneSig) {
        if (bm_cpu_now_ns() - t0 > TS_GPU_SPIN_TIMEOUT_NS) {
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
                         const ts_gpu_cache *c, id<MTLBuffer> buf, size_t off,
                         uint32_t count)
{
    if (count == 0u) return;
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&count length:sizeof(count) atIndex:1];
    uint32_t n4 = div_up(count, 4u);
    uint32_t tg = n4 < TS_TG ? n4 : TS_TG;
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n4, tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void enc_fill_u64(id<MTLComputeCommandEncoder> enc,
                         const ts_gpu_cache *c, id<MTLBuffer> buf, size_t off,
                         uint32_t count, uint64_t val)
{
    if (count == 0u) return;
    [enc setComputePipelineState:c->pso[K_FILL_U64]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&count length:sizeof(count) atIndex:1];
    [enc setBytes:&val length:sizeof(val) atIndex:2];
    uint32_t tg = count < TS_TG ? count : TS_TG;
    [enc dispatchThreadgroups:MTLSizeMake(div_up(count, tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void enc_fft_batched(id<MTLComputeCommandEncoder> enc,
                            const ts_gpu_cache *c, id<MTLBuffer> src,
                            id<MTLBuffer> dst, uint32_t M, uint32_t n_batch,
                            uint32_t sign_pos)
{
    uint32_t logM = 0u;
    for (uint32_t t = M; t > 1u; t >>= 1u) logM++;
    uint32_t fp[4] = {M, logM, n_batch, 0u};
    [enc setComputePipelineState:c->pso[K_FFT_BITREV]];
    [enc setBuffer:src offset:0u atIndex:0];
    [enc setBuffer:dst offset:0u atIndex:1];
    [enc setBytes:fp length:sizeof(fp) atIndex:2];
    uint32_t tg_b = M < TS_TG ? M : TS_TG;
    [enc dispatchThreadgroups:MTLSizeMake(div_up(M, tg_b), n_batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_b, 1u, 1u)];

    uint32_t half_M = M >> 1u;
    uint32_t tg_s = half_M < TS_TG ? half_M : TS_TG;
    [enc setComputePipelineState:c->pso[K_FFT_STAGE]];
    [enc setBuffer:dst offset:0u atIndex:0];
    for (uint32_t half_len = 1u; half_len < M; half_len <<= 1u) {
        uint32_t sp[4] = {M, half_len, n_batch, sign_pos};
        [enc setBytes:sp length:sizeof(sp) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(half_M, tg_s), n_batch, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_s, 1u, 1u)];
    }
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
// Composable Single-Command-Buffer Metal _encode Implementations (Ops 1-3)
// ---------------------------------------------------------------------------

// 1. Matrix Profile _encode
static bm_status encode_mp_internal(
    bm_gpu_ts *ctx, id<MTLCommandBuffer> cb, bm_ts_buf series_a,
    bm_ts_buf series_b, bm_ts_buf profile_out, bm_ts_buf index_out,
    bm_ts_buf left_out, bm_ts_buf right_out, bm_ts_buf summary,
    const bm_ts_mp_params *params, uint32_t b_start, uint32_t b_end,
    int want_summary, BmTsScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_ts_mp_params_check(params);
    if (st != BM_OK) return st;
    if (series_b.buf == NULL && params->len_b != 0u &&
        params->len_b != params->len_a) {
        return BM_ERR_RANGE;
    }

    const uint32_t B = params->batch;
    const int self_join = (series_b.buf == NULL);
    const uint32_t na = params->len_a;
    const uint32_t nb = self_join ? na : (params->len_b == 0u ? na : params->len_b);
    const uint32_t m = params->window;
    const uint32_t la = na - m + 1u, lb = nb - m + 1u;
    const uint32_t excl =
        self_join ? (((params->flags & BM_TS_MP_FLAG_EXACT_EXCL) != 0u ||
                      params->excl_zone != 0u)
                         ? params->excl_zone
                         : (m / 4u))
                  : 0u;

    id<MTLBuffer> a_b = (__bridge id<MTLBuffer>)series_a.buf;
    id<MTLBuffer> b_b = (__bridge id<MTLBuffer>)series_b.buf;
    id<MTLBuffer> po_b = (__bridge id<MTLBuffer>)profile_out.buf;
    id<MTLBuffer> io_b = (__bridge id<MTLBuffer>)index_out.buf;
    id<MTLBuffer> lo_b = (__bridge id<MTLBuffer>)left_out.buf;
    id<MTLBuffer> ro_b = (__bridge id<MTLBuffer>)right_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t a_len = (size_t)B * na * 4u;
    const size_t b_len = self_join ? 0u : (size_t)B * nb * 4u;
    const size_t out_len = (size_t)B * la * 4u;

    if (!check_range(ctx->dev, a_b, series_a.off, a_len) ||
        !check_range(ctx->dev, po_b, profile_out.off, out_len) ||
        !check_range(ctx->dev, io_b, index_out.off, out_len)) {
        return BM_ERR_ARG;
    }
    if (!self_join && !check_range(ctx->dev, b_b, series_b.off, b_len)) return BM_ERR_ARG;
    if (lo_b != nil && !check_range(ctx->dev, lo_b, left_out.off, out_len)) return BM_ERR_ARG;
    if (ro_b != nil && !check_range(ctx->dev, ro_b, right_out.off, out_len)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, TS_SUM_BYTES)) return BM_ERR_ARG;

    ts_mtl_range outs[5] = {
        {po_b, profile_out.off, out_len},
        {io_b, index_out.off, out_len},
        {lo_b, left_out.off, lo_b != nil ? out_len : 0u},
        {ro_b, right_out.off, ro_b != nil ? out_len : 0u},
        {sm_b, summary.off, sm_b != nil ? TS_SUM_BYTES : 0u},
    };
    ts_mtl_range ins[2] = {
        {a_b, series_a.off, a_len},
        {b_b, series_b.off, b_len},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;

    const ts_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, TS_TG) || !pso_fits(c, K_FILL_U64, TS_TG) ||
        !pso_fits(c, K_MP_SCALE, TS_TG) || !pso_fits(c, K_MP_PRECOMPUTE, TS_TG) ||
        !pso_fits_sg32(c, K_MP_SCAMP_SELF, 128u) ||
        !pso_fits(c, K_MP_SCAMP_AB, 128u) ||
        !pso_fits(c, K_MP_FINALIZE, TS_TG) || !pso_fits(c, K_MP_SUMMARY, TS_TG)) {
        return BM_ERR_METAL;
    }

    const uint32_t span = b_end - b_start;
    ts_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(TsStatHost);
    need.priv[SC_0] = (size_t)span * 16u;               // meta_a
    need.priv[SC_1] = (size_t)span * la * 16u;          // stats_a
    need.priv[SC_2] = (size_t)span * la;                // flat_a
    need.priv[SC_3] = (size_t)span * na * 4u;           // x_scaled_a
    need.priv[SC_4] = (size_t)span * la * 8u;           // left_best
    need.priv[SC_5] = (size_t)span * la * 8u;           // right_best
    if (!self_join) {
        need.priv[SC_6] = (size_t)span * 16u;           // meta_b
        need.priv[SC_7] = (size_t)span * lb * 16u;      // stats_b
        need.priv[SC_8] = (size_t)span * lb;            // flat_b
        need.priv[SC_9] = (size_t)span * nb * 4u;       // x_scaled_b
    }
    need.priv[SC_DUMMY] = 64u;

    BmTsScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_MEMORY;
    }

    // All validation and scratch pre-allocation complete: open compute encoder
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(TsStatHost) / 4u));
    enc_fill_u64(enc, c, sc->_priv[SC_4], 0u, span * la, 0ull);
    enc_fill_u64(enc, c, sc->_priv[SC_5], 0u, span * la, 0ull);

    uint32_t da[4] = {b_start, b_end, na, m};
    [enc setComputePipelineState:c->pso[K_MP_SCALE]];
    [enc setBuffer:a_b offset:series_a.off atIndex:0];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2];
    [enc setBytes:da length:sizeof(da) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];

    if (!self_join) {
        uint32_t db[4] = {b_start, b_end, nb, m};
        [enc setBuffer:b_b offset:series_b.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2];
        [enc setBytes:db length:sizeof(db) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];
    }

    [enc setComputePipelineState:c->pso[K_MP_PRECOMPUTE]];
    [enc setBuffer:a_b offset:series_a.off atIndex:0];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:4];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:5];
    [enc setBytes:da length:sizeof(da) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(na, TS_TG), span, 1u)
        threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];

    if (!self_join) {
        uint32_t db[4] = {b_start, b_end, nb, m};
        [enc setBuffer:b_b offset:series_b.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:4];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:5];
        [enc setBytes:db length:sizeof(db) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(nb, TS_TG), span, 1u)
            threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];
    }

    const uint32_t tile_i = 512u;
    TsMpP mp = {
        b_start, b_end, na, nb, la, lb, m, excl, (uint32_t)self_join,
        lo_b != nil ? 1u : 0u, ro_b != nil ? 1u : 0u, sm_b != nil ? 1u : 0u,
        tile_i, 1u, 1u, 0u
    };

    if (self_join) {
        if (la > excl + 1u) {
            uint32_t n_diags = la - (excl + 1u);
            uint32_t n_strips_d = div_up(n_diags, 512u);
            uint32_t n_tiles_i = div_up(n_diags, tile_i);
            mp.n_tiles_i = n_tiles_i;
            mp.n_strips_d = n_strips_d;
            [enc setComputePipelineState:c->pso[K_MP_SCAMP_SELF]];
            [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:4];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:5];
            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_strips_d, n_tiles_i, span)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
    } else {
        uint32_t n_diags = la + lb - 1u;
        uint32_t n_strips_d = div_up(n_diags, 128u);
        uint32_t max_len = la < lb ? la : lb;
        uint32_t n_tiles_i = div_up(max_len, tile_i);
        mp.n_tiles_i = n_tiles_i;
        mp.n_strips_d = n_strips_d;
        [enc setComputePipelineState:c->pso[K_MP_SCAMP_AB]];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:6];
        [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:7];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:8];
        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(n_strips_d, n_tiles_i, span)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    [enc setComputePipelineState:c->pso[K_MP_FINALIZE]];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:0];
    [enc setBuffer:self_join ? sc->_priv[SC_3] : sc->_priv[SC_9] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:2];
    [enc setBuffer:self_join ? sc->_priv[SC_1] : sc->_priv[SC_7] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:4];
    [enc setBuffer:self_join ? sc->_priv[SC_2] : sc->_priv[SC_8] offset:0u atIndex:5];
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:6];
    [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:7];
    [enc setBuffer:po_b offset:profile_out.off atIndex:8];
    [enc setBuffer:io_b offset:index_out.off atIndex:9];
    [enc setBuffer:lo_b != nil ? lo_b : dum offset:lo_b != nil ? left_out.off : 0u atIndex:10];
    [enc setBuffer:ro_b != nil ? ro_b : dum offset:ro_b != nil ? right_out.off : 0u atIndex:11];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:12];
    [enc setBytes:&mp length:sizeof(mp) atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(la, TS_TG), span, 1u)
        threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];

    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_MP_SUMMARY]];
        [enc setBuffer:po_b offset:profile_out.off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:1];
        [enc setBuffer:sm_b != nil ? sm_b : dum offset:sm_b != nil ? summary.off : 0u atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];
    }

    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_ts_matrix_profile_f32_encode(
    bm_gpu_ts *ctx, void *cb, bm_ts_buf series_a, bm_ts_buf series_b,
    bm_ts_buf profile_out, bm_ts_buf index_out, bm_ts_buf left_profile_out,
    bm_ts_buf right_profile_out, bm_ts_buf summary,
    const bm_ts_mp_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_mp_internal(ctx, (__bridge id<MTLCommandBuffer>)cb,
                                  series_a, series_b, profile_out, index_out,
                                  left_profile_out, right_profile_out, summary,
                                  params, 0u, params->batch,
                                  summary.buf != NULL ? 1 : 0, NULL);
    }
}

// 2. Exact PELT _encode
static bm_status encode_pelt_internal(
    bm_gpu_ts *ctx, id<MTLCommandBuffer> cb, bm_ts_buf series, bm_ts_buf cp_out,
    bm_ts_buf n_cp_out, bm_ts_buf cost_out, bm_ts_buf summary,
    const bm_ts_pelt_params *params, uint32_t b_start, uint32_t b_end,
    int want_summary, BmTsScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_ts_pelt_params_check(params);
    if (st != BM_OK) return st;
    if (cp_out.buf != NULL && params->max_cps == 0u) return BM_ERR_ARG;

    const uint32_t B = params->batch, N = params->len, mc = params->max_cps;
    id<MTLBuffer> s_b = (__bridge id<MTLBuffer>)series.buf;
    id<MTLBuffer> cp_b = (__bridge id<MTLBuffer>)cp_out.buf;
    id<MTLBuffer> nc_b = (__bridge id<MTLBuffer>)n_cp_out.buf;
    id<MTLBuffer> co_b = (__bridge id<MTLBuffer>)cost_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t s_len = (size_t)B * N * 4u;
    const size_t cp_len = cp_b != nil ? (size_t)B * mc * 4u : 0u;
    const size_t b4_len = (size_t)B * 4u;
    if (!check_range(ctx->dev, s_b, series.off, s_len) ||
        !check_range(ctx->dev, nc_b, n_cp_out.off, b4_len)) {
        return BM_ERR_ARG;
    }
    if (cp_b != nil && !check_range(ctx->dev, cp_b, cp_out.off, cp_len)) return BM_ERR_ARG;
    if (co_b != nil && !check_range(ctx->dev, co_b, cost_out.off, b4_len)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, TS_SUM_BYTES)) return BM_ERR_ARG;

    ts_mtl_range outs[4] = {
        {cp_b, cp_out.off, cp_len},
        {nc_b, n_cp_out.off, b4_len},
        {co_b, cost_out.off, co_b != nil ? b4_len : 0u},
        {sm_b, summary.off, sm_b != nil ? TS_SUM_BYTES : 0u},
    };
    ts_mtl_range ins[1] = {{s_b, series.off, s_len}};
    if (check_mtl_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;

    const ts_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, TS_TG) || !pso_fits(c, K_PELT_PREFIX, TS_TG) ||
        !pso_fits_sg32(c, K_PELT_SOLVE, 32u) || !pso_fits(c, K_PELT_SUMMARY, TS_TG)) {
        return BM_ERR_METAL;
    }

    const uint32_t span = b_end - b_start;
    const size_t n1 = (size_t)span * (size_t)(N + 1u);
    ts_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(TsStatHost);
    need.priv[SC_0] = n1 * 8u;         // pfx1 (float2)
    need.priv[SC_1] = n1 * 8u;         // pfx2 (float2)
    need.priv[SC_2] = n1 * 8u;         // F_ws (float2)
    need.priv[SC_3] = n1 * 4u;         // prev_ws
    need.priv[SC_4] = n1 * 4u;         // act_ws (also backtrack buf)
    need.priv[SC_5] = n1 * 4u;         // kill_ws
    need.priv[SC_6] = (size_t)span * 4u; // cost_tmp
    need.priv[SC_DUMMY] = 64u;

    BmTsScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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
    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(TsStatHost) / 4u));

    TsPeltP pp = {
        b_start, b_end, N, (uint32_t)params->cost, params->min_seg_len, mc,
        cp_b != nil ? 1u : 0u, co_b != nil ? 1u : 0u, params->penalty,
        params->var_floor > 0.0f ? params->var_floor : 1e-6f,
        sm_b != nil ? 1u : 0u, 0u
    };

    [enc setComputePipelineState:c->pso[K_PELT_PREFIX]];
    [enc setBuffer:s_b offset:series.off atIndex:0];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:2];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3];
    [enc setBytes:&pp length:sizeof(pp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    [enc setComputePipelineState:c->pso[K_PELT_SOLVE]];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:5];
    [enc setBuffer:cp_b != nil ? cp_b : dum offset:cp_b != nil ? cp_out.off : 0u atIndex:6];
    [enc setBuffer:nc_b offset:n_cp_out.off atIndex:7];
    [enc setBuffer:co_b != nil ? co_b : dum offset:co_b != nil ? cost_out.off : 0u atIndex:8];
    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:9];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:10];
    [enc setBytes:&pp length:sizeof(pp) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_PELT_SUMMARY]];
        [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:0];
        [enc setBuffer:nc_b offset:n_cp_out.off atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2];
        [enc setBuffer:sm_b != nil ? sm_b : dum offset:sm_b != nil ? summary.off : 0u atIndex:3];
        [enc setBytes:&pp length:sizeof(pp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];
    }

    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_ts_pelt_f32_encode(bm_gpu_ts *ctx, void *cb, bm_ts_buf series,
                                    bm_ts_buf cp_out, bm_ts_buf n_cp_out,
                                    bm_ts_buf cost_out, bm_ts_buf summary,
                                    const bm_ts_pelt_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_pelt_internal(ctx, (__bridge id<MTLCommandBuffer>)cb,
                                    series, cp_out, n_cp_out, cost_out, summary,
                                    params, 0u, params->batch,
                                    summary.buf != NULL ? 1 : 0, NULL);
    }
}

// 3. Lomb-Scargle _encode
static bm_status encode_ls_internal(
    bm_gpu_ts *ctx, id<MTLCommandBuffer> cb, bm_ts_buf times, bm_ts_buf values,
    bm_ts_buf weights, bm_ts_buf freqs, bm_ts_buf power_out,
    bm_ts_buf peak_freq_out, bm_ts_buf peak_power_out, bm_ts_buf fap_out,
    bm_ts_buf summary, const bm_ts_ls_params *params, uint32_t b_start,
    uint32_t b_end, int want_summary, BmTsScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_ts_ls_params_check(params);
    if (st != BM_OK) return st;

    const uint32_t B = params->batch, N = params->len, F = params->n_freqs;
    const int shared_t = (params->flags & BM_TS_LS_FLAG_SHARED_TIMES) != 0u;
    id<MTLBuffer> t_b = (__bridge id<MTLBuffer>)times.buf;
    id<MTLBuffer> v_b = (__bridge id<MTLBuffer>)values.buf;
    id<MTLBuffer> w_b = (__bridge id<MTLBuffer>)weights.buf;
    id<MTLBuffer> f_b = (__bridge id<MTLBuffer>)freqs.buf;
    id<MTLBuffer> p_b = (__bridge id<MTLBuffer>)power_out.buf;
    id<MTLBuffer> pf_b = (__bridge id<MTLBuffer>)peak_freq_out.buf;
    id<MTLBuffer> pp_b = (__bridge id<MTLBuffer>)peak_power_out.buf;
    id<MTLBuffer> fp_b = (__bridge id<MTLBuffer>)fap_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t t_len = (size_t)(shared_t ? 1u : B) * N * 4u;
    const size_t v_len = (size_t)B * N * 4u;
    const size_t f_len = (size_t)F * 4u;
    const size_t p_len = (size_t)B * F * 4u;
    const size_t b_len = (size_t)B * 4u;
    if (!check_range(ctx->dev, t_b, times.off, t_len) ||
        !check_range(ctx->dev, v_b, values.off, v_len) ||
        !check_range(ctx->dev, f_b, freqs.off, f_len) ||
        !check_range(ctx->dev, p_b, power_out.off, p_len)) {
        return BM_ERR_ARG;
    }
    if (w_b != nil && !check_range(ctx->dev, w_b, weights.off, v_len)) return BM_ERR_ARG;
    if (pf_b != nil && !check_range(ctx->dev, pf_b, peak_freq_out.off, b_len)) return BM_ERR_ARG;
    if (pp_b != nil && !check_range(ctx->dev, pp_b, peak_power_out.off, b_len)) return BM_ERR_ARG;
    if (fp_b != nil && !check_range(ctx->dev, fp_b, fap_out.off, b_len)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, TS_SUM_BYTES)) return BM_ERR_ARG;

    ts_mtl_range outs[5] = {
        {p_b, power_out.off, p_len},
        {pf_b, peak_freq_out.off, pf_b != nil ? b_len : 0u},
        {pp_b, peak_power_out.off, pp_b != nil ? b_len : 0u},
        {fp_b, fap_out.off, fp_b != nil ? b_len : 0u},
        {sm_b, summary.off, sm_b != nil ? TS_SUM_BYTES : 0u},
    };
    ts_mtl_range ins[4] = {
        {t_b, times.off, t_len},
        {v_b, values.off, v_len},
        {w_b, weights.off, w_b != nil ? v_len : 0u},
        {f_b, freqs.off, f_len},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 4u)) return BM_ERR_ARG;

    const ts_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, TS_TG) || !pso_fits(c, K_LS_CHECK_FREQS, TS_TG) ||
        !pso_fits(c, K_LS_PREP, TS_TG) || !pso_fits(c, K_LS_DIRECT, TS_TG) ||
        !pso_fits(c, K_LS_FFT_EXTIRP, 1u) || !pso_fits(c, K_FFT_BITREV, TS_TG) ||
        !pso_fits(c, K_FFT_STAGE, TS_TG) || !pso_fits(c, K_LS_FFT_EVAL, TS_TG) ||
        !pso_fits(c, K_LS_PEAK_FAP, TS_TG) || !pso_fits(c, K_LS_SUMMARY, TS_TG)) {
        return BM_ERR_METAL;
    }

    // Use FFT fast path on GPU only when explicitly requested (BM_TS_LS_ALGO_FFT)
    // and host can verify uniform grid OR wait — on private freqs we check if
    // algo == FFT and freqs is shared uniform; on private freqs, always safe to
    // use exact direct tiled unless shared freqs confirmed uniform!
    int use_fft = 0;
    uint32_t m_fft = 0u;
    if (params->algo == BM_TS_LS_ALGO_FFT && !is_private_buf(f_b) && F >= 4u) {
        const float *fp = (const float *)((const uint8_t *)f_b.contents + freqs.off);
        if (isfinite(fp[0]) && isfinite(fp[1])) {
            double w0 = fp[0], dw = (double)fp[1] - w0;
            if (dw > 0.0 && w0 >= 0.0) {
                int uok = 1;
                double tol = 1e-4 * dw;
                for (uint32_t k = 2u; k < F; k++) {
                    if (!isfinite(fp[k]) ||
                        fabs((double)fp[k] - (w0 + (double)k * dw)) >
                            tol * (1.0 + (double)k * 1e-3)) {
                        uok = 0;
                        break;
                    }
                }
                if (uok) {
                    uint32_t os = params->oversample > 0u ? params->oversample : 4u;
                    uint64_t need_m = (uint64_t)os * (uint64_t)F * 4ull;
                    if (need_m <= 131072ull) {
                        m_fft = next_pow2_u32((uint32_t)(need_m < 64ull ? 64ull : need_m));
                        if (m_fft >= 4u * F && m_fft <= 131072u) use_fft = 1;
                    }
                }
            }
        }
    }

    const uint32_t span = b_end - b_start;
    const int use_shared_2stage =
        (!use_fft && shared_t && w_b == nil && span >= 48u &&
         (uint64_t)F * (uint64_t)N * 8ull <= (64ull << 20) &&
         pso_fits_sg32(c, K_LS_SHARED_GEMM, 256u));
    ts_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(TsStatHost);
    need.priv[SC_0] = (size_t)span * N * 4u; // ts
    need.priv[SC_1] = (size_t)span * N * 4u; // yn
    need.priv[SC_2] = (size_t)span * N * 4u; // wn
    need.priv[SC_3] = 64u;                   // fmeta
    need.priv[SC_4] = (size_t)span * 16u;    // bmeta
    need.priv[SC_5] = (size_t)span * 4u;     // pp_tmp
    if (use_fft) {
        size_t fb = (size_t)span * m_fft * 8u;
        need.priv[SC_6] = fb;  // g_yc
        need.priv[SC_7] = fb;  // g_c1
        need.priv[SC_8] = fb;  // g_c2
        need.priv[SC_9] = fb;  // fft_yc
        need.priv[SC_10] = fb; // fft_c1
        need.priv[SC_11] = fb; // fft_c2
    } else if (use_shared_2stage) {
        need.priv[SC_6] = (size_t)F * N * 4u; // c_mat
        need.priv[SC_7] = (size_t)F * N * 4u; // s_mat
        need.priv[SC_8] = (size_t)F * 16u;    // f_stat
    }
    need.priv[SC_DUMMY] = 64u;

    BmTsScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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
    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(TsStatHost) / 4u));

    TsLsP lp = {
        b_start, b_end, N, F, (uint32_t)params->norm, (uint32_t)params->algo,
        params->oversample > 0u ? params->oversample : 4u, (uint32_t)shared_t,
        w_b != nil ? 1u : 0u, pf_b != nil ? 1u : 0u, pp_b != nil ? 1u : 0u,
        fp_b != nil ? 1u : 0u, m_fft, sm_b != nil ? 1u : 0u, 0u, 0u
    };

    [enc setComputePipelineState:c->pso[K_LS_CHECK_FREQS]];
    [enc setBuffer:f_b offset:freqs.off atIndex:0];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:1];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2];
    [enc setBytes:&lp length:sizeof(lp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    [enc setComputePipelineState:c->pso[K_LS_PREP]];
    [enc setBuffer:t_b offset:times.off atIndex:0];
    [enc setBuffer:v_b offset:values.off atIndex:1];
    [enc setBuffer:w_b != nil ? w_b : dum offset:w_b != nil ? weights.off : 0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:5];
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:6];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:7];
    [enc setBytes:&lp length:sizeof(lp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];

    if (use_fft) {
        uint32_t f_u32 = span * m_fft * 2u;
        enc_zero_u32(enc, c, sc->_priv[SC_6], 0u, f_u32);
        if (params->norm == BM_TS_LS_GENERALIZED) {
            enc_zero_u32(enc, c, sc->_priv[SC_7], 0u, f_u32);
        }
        enc_zero_u32(enc, c, sc->_priv[SC_8], 0u, f_u32);

        [enc setComputePipelineState:c->pso[K_LS_FFT_EXTIRP]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:6];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:7];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:8];
        [enc setBytes:&lp length:sizeof(lp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

        enc_fft_batched(enc, c, sc->_priv[SC_6], sc->_priv[SC_9], m_fft, span, 1u);
        if (params->norm == BM_TS_LS_GENERALIZED) {
            enc_fft_batched(enc, c, sc->_priv[SC_7], sc->_priv[SC_10], m_fft, span, 1u);
        }
        enc_fft_batched(enc, c, sc->_priv[SC_8], sc->_priv[SC_11], m_fft, span, 1u);

        [enc setComputePipelineState:c->pso[K_LS_FFT_EVAL]];
        [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_10] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_11] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:3];
        [enc setBuffer:p_b offset:power_out.off atIndex:4];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:5];
        [enc setBytes:&lp length:sizeof(lp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(F, TS_TG), span, 1u)
            threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];
    } else if (use_shared_2stage) {
        [enc setComputePipelineState:c->pso[K_LS_SHARED_BASIS]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:f_b offset:freqs.off atIndex:1];
        [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:4];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:5];
        [enc setBytes:&lp length:sizeof(lp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(F, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_LS_SHARED_GEMM]];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:4];
        [enc setBuffer:p_b offset:power_out.off atIndex:5];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:6];
        [enc setBytes:&lp length:sizeof(lp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(F, 32u), div_up(span, 64u), 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    } else if (shared_t && w_b == nil && span >= 8u &&
               pso_fits_sg32(c, K_LS_DIRECT_SHARED, 128u)) {
        [enc setComputePipelineState:c->pso[K_LS_DIRECT_SHARED]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
        [enc setBuffer:f_b offset:freqs.off atIndex:2];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:3];
        [enc setBuffer:p_b offset:power_out.off atIndex:4];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:5];
        [enc setBytes:&lp length:sizeof(lp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(F, 32u), div_up(span, 32u), 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso[K_LS_DIRECT]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:2];
        [enc setBuffer:f_b offset:freqs.off atIndex:3];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:4];
        [enc setBuffer:p_b offset:power_out.off atIndex:5];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:6];
        [enc setBytes:&lp length:sizeof(lp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(F, TS_TG), span, 1u)
            threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];
    }

    if (pf_b != nil || pp_b != nil || fp_b != nil || want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_LS_PEAK_FAP]];
        [enc setBuffer:p_b offset:power_out.off atIndex:0];
        [enc setBuffer:f_b offset:freqs.off atIndex:1];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:3];
        [enc setBuffer:pf_b != nil ? pf_b : dum offset:pf_b != nil ? peak_freq_out.off : 0u atIndex:4];
        [enc setBuffer:pp_b != nil ? pp_b : dum offset:pp_b != nil ? peak_power_out.off : 0u atIndex:5];
        [enc setBuffer:fp_b != nil ? fp_b : dum offset:fp_b != nil ? fap_out.off : 0u atIndex:6];
        [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:7];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:8];
        [enc setBytes:&lp length:sizeof(lp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];
    }

    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_LS_SUMMARY]];
        [enc setBuffer:p_b offset:power_out.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2];
        [enc setBuffer:sm_b != nil ? sm_b : dum offset:sm_b != nil ? summary.off : 0u atIndex:3];
        [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];
    }

    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_ts_lomb_scargle_f32_encode(
    bm_gpu_ts *ctx, void *cb, bm_ts_buf times, bm_ts_buf values,
    bm_ts_buf weights, bm_ts_buf freqs, bm_ts_buf power_out,
    bm_ts_buf peak_freq_out, bm_ts_buf peak_power_out, bm_ts_buf fap_out,
    bm_ts_buf summary, const bm_ts_ls_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_ls_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, times, values, weights,
            freqs, power_out, peak_freq_out, peak_power_out, fap_out, summary,
            params, 0u, params->batch, summary.buf != NULL ? 1 : 0, NULL);
    }
}

// 4. DMD & Hankel SSA _encode
static bm_status encode_dmd_internal(
    bm_gpu_ts *ctx, id<MTLCommandBuffer> cb, bm_ts_buf snapshots,
    bm_ts_buf eig_re_out, bm_ts_buf eig_im_out, bm_ts_buf rate_re_out,
    bm_ts_buf rate_im_out, bm_ts_buf amp_out, bm_ts_buf forecast_out,
    bm_ts_buf recon_out, bm_ts_buf summary, const bm_ts_dmd_params *params,
    uint32_t b_start, uint32_t b_end, int want_summary, BmTsScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_ts_dmd_params_check(params);
    if (st != BM_OK) return st;
    if (params->horizon > 0u && forecast_out.buf == NULL) return BM_ERR_ARG;

    const uint32_t B = params->batch, D = params->dim, T = params->len;
    const uint32_t r = params->rank, H = params->horizon;
    const uint32_t delay_l = (params->mode == BM_TS_DMD_HANKEL_SSA) ? params->delay_len : 1u;
    const uint32_t De = D * delay_l;
    const uint32_t K_cols = T - delay_l + 1u;
    const uint32_t M = K_cols - 1u;
    const uint32_t P = De < M ? De : M;

    id<MTLBuffer> s_b = (__bridge id<MTLBuffer>)snapshots.buf;
    id<MTLBuffer> er_b = (__bridge id<MTLBuffer>)eig_re_out.buf;
    id<MTLBuffer> ei_b = (__bridge id<MTLBuffer>)eig_im_out.buf;
    id<MTLBuffer> rr_b = (__bridge id<MTLBuffer>)rate_re_out.buf;
    id<MTLBuffer> ri_b = (__bridge id<MTLBuffer>)rate_im_out.buf;
    id<MTLBuffer> am_b = (__bridge id<MTLBuffer>)amp_out.buf;
    id<MTLBuffer> fc_b = (__bridge id<MTLBuffer>)forecast_out.buf;
    id<MTLBuffer> rc_b = (__bridge id<MTLBuffer>)recon_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t in_len = (size_t)B * D * T * 4u;
    const size_t r_len = (size_t)B * r * 4u;
    const size_t fc_len = (fc_b != nil && H > 0u) ? (size_t)B * D * H * 4u : 0u;
    const size_t rc_len = rc_b != nil ? in_len : 0u;
    if (!check_range(ctx->dev, s_b, snapshots.off, in_len) ||
        !check_range(ctx->dev, er_b, eig_re_out.off, r_len) ||
        !check_range(ctx->dev, ei_b, eig_im_out.off, r_len)) {
        return BM_ERR_ARG;
    }
    if (rr_b != nil && !check_range(ctx->dev, rr_b, rate_re_out.off, r_len)) return BM_ERR_ARG;
    if (ri_b != nil && !check_range(ctx->dev, ri_b, rate_im_out.off, r_len)) return BM_ERR_ARG;
    if (am_b != nil && !check_range(ctx->dev, am_b, amp_out.off, r_len)) return BM_ERR_ARG;
    if (fc_b != nil && H > 0u && !check_range(ctx->dev, fc_b, forecast_out.off, fc_len)) return BM_ERR_ARG;
    if (rc_b != nil && !check_range(ctx->dev, rc_b, recon_out.off, rc_len)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, TS_SUM_BYTES)) return BM_ERR_ARG;

    ts_mtl_range outs[8] = {
        {er_b, eig_re_out.off, r_len},
        {ei_b, eig_im_out.off, r_len},
        {rr_b, rate_re_out.off, rr_b != nil ? r_len : 0u},
        {ri_b, rate_im_out.off, ri_b != nil ? r_len : 0u},
        {am_b, amp_out.off, am_b != nil ? r_len : 0u},
        {fc_b, forecast_out.off, fc_len},
        {rc_b, recon_out.off, rc_len},
        {sm_b, summary.off, sm_b != nil ? TS_SUM_BYTES : 0u},
    };
    ts_mtl_range ins[1] = {{s_b, snapshots.off, in_len}};
    if (check_mtl_overlaps(outs, 8u, ins, 1u)) return BM_ERR_ARG;

    const ts_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, TS_TG) || !pso_fits(c, K_DMD_PREP_QR, 128u) ||
        !pso_fits(c, K_DMD_SVD_ATIL, 128u) || !pso_fits(c, K_DMD_SCHUR_FC, 64u) ||
        !pso_fits(c, K_DMD_SUMMARY, TS_TG)) {
        return BM_ERR_METAL;
    }

    const uint32_t span = b_end - b_start;
    ts_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(TsStatHost);
    need.priv[SC_0] = (size_t)span * De * M * 4u;         // X_ws
    need.priv[SC_1] = (size_t)span * De * M * 4u;         // Xp_ws
    need.priv[SC_2] = (size_t)span * De * P * 4u;         // U_ws
    need.priv[SC_3] = (size_t)span * De * P * 4u;         // Yq_ws
    need.priv[SC_4] = (size_t)span * 2u * De * 4u;        // xfl_ws
    need.priv[SC_5] = (size_t)span * 16u;                 // meta_ws
    need.priv[SC_6] = (size_t)span * P * P * 4u;          // V_ws
    need.priv[SC_7] = (size_t)span * P * 4u;              // S_ws
    need.priv[SC_8] = (size_t)span * De * r * 4u;         // Fr_ws
    need.priv[SC_9] = (size_t)span * r * r * 4u;          // Atil_ws
    need.priv[SC_10] = (size_t)span * 6u * r * r * 4u;    // schur_ws
    need.priv[SC_DUMMY] = 64u;

    BmTsScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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
    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(TsStatHost) / 4u));

    TsDmdP dp = {
        b_start, b_end, D, T, r, H, (uint32_t)params->mode, delay_l,
        De, K_cols, M, P,
        params->dt > 0.0f ? params->dt : 1.0f,
        params->sv_tol > 0.0f ? params->sv_tol : 1e-6f,
        rr_b != nil ? 1u : 0u, ri_b != nil ? 1u : 0u,
        am_b != nil ? 1u : 0u, (fc_b != nil && H > 0u) ? 1u : 0u,
        rc_b != nil ? 1u : 0u, sm_b != nil ? 1u : 0u
    };

    [enc setComputePipelineState:c->pso[K_DMD_PREP_QR]];
    [enc setBuffer:s_b offset:snapshots.off atIndex:0];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:5];
    [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:6];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:7];
    [enc setBytes:&dp length:sizeof(dp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (De <= 64u && P <= 64u && pso_fits_sg32(c, K_DMD_SVD_ATIL_SRAM, 32u)) {
        [enc setComputePipelineState:c->pso[K_DMD_SVD_ATIL_SRAM]];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:6];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:7];
        [enc setBytes:&dp length:sizeof(dp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso[K_DMD_SVD_ATIL]];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:6];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:7];
        [enc setBytes:&dp length:sizeof(dp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    if (r <= 32u && am_b == nil && pso_fits_sg32(c, K_DMD_SCHUR_FC_SRAM, 32u)) {
        [enc setComputePipelineState:c->pso[K_DMD_SCHUR_FC_SRAM]];
        [enc setBuffer:s_b offset:snapshots.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:6];
        [enc setBuffer:er_b offset:eig_re_out.off atIndex:7];
        [enc setBuffer:ei_b offset:eig_im_out.off atIndex:8];
        [enc setBuffer:rr_b != nil ? rr_b : dum offset:rr_b != nil ? rate_re_out.off : 0u atIndex:9];
        [enc setBuffer:ri_b != nil ? ri_b : dum offset:ri_b != nil ? rate_im_out.off : 0u atIndex:10];
        [enc setBuffer:(fc_b != nil && H > 0u) ? fc_b : dum offset:(fc_b != nil && H > 0u) ? forecast_out.off : 0u atIndex:11];
        [enc setBuffer:rc_b != nil ? rc_b : dum offset:rc_b != nil ? recon_out.off : 0u atIndex:12];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:13];
        [enc setBytes:&dp length:sizeof(dp) atIndex:14];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso[K_DMD_SCHUR_FC]];
        [enc setBuffer:s_b offset:snapshots.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:6];
        [enc setBuffer:sc->_priv[SC_10] offset:0u atIndex:7];
        [enc setBuffer:er_b offset:eig_re_out.off atIndex:8];
        [enc setBuffer:ei_b offset:eig_im_out.off atIndex:9];
        [enc setBuffer:rr_b != nil ? rr_b : dum offset:rr_b != nil ? rate_re_out.off : 0u atIndex:10];
        [enc setBuffer:ri_b != nil ? ri_b : dum offset:ri_b != nil ? rate_im_out.off : 0u atIndex:11];
        [enc setBuffer:am_b != nil ? am_b : dum offset:am_b != nil ? amp_out.off : 0u atIndex:12];
        [enc setBuffer:(fc_b != nil && H > 0u) ? fc_b : dum offset:(fc_b != nil && H > 0u) ? forecast_out.off : 0u atIndex:13];
        [enc setBuffer:rc_b != nil ? rc_b : dum offset:rc_b != nil ? recon_out.off : 0u atIndex:14];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:15];
        [enc setBytes:&dp length:sizeof(dp) atIndex:16];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_DMD_SUMMARY]];
        [enc setBuffer:er_b offset:eig_re_out.off atIndex:0];
        [enc setBuffer:ei_b offset:eig_im_out.off atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2];
        [enc setBuffer:sm_b != nil ? sm_b : dum offset:sm_b != nil ? summary.off : 0u atIndex:3];
        [enc setBytes:&dp length:sizeof(dp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];
    }

    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_ts_dmd_f32_encode(bm_gpu_ts *ctx, void *cb,
                                   bm_ts_buf snapshots, bm_ts_buf eig_re_out,
                                   bm_ts_buf eig_im_out, bm_ts_buf rate_re_out,
                                   bm_ts_buf rate_im_out, bm_ts_buf amp_out,
                                   bm_ts_buf forecast_out, bm_ts_buf recon_out,
                                   bm_ts_buf summary,
                                   const bm_ts_dmd_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_dmd_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, snapshots, eig_re_out,
            eig_im_out, rate_re_out, rate_im_out, amp_out, forecast_out,
            recon_out, summary, params, 0u, params->batch,
            summary.buf != NULL ? 1 : 0, NULL);
    }
}

// 5. Batched State-Space ETS _encode
static bm_status encode_ets_internal(
    bm_gpu_ts *ctx, id<MTLCommandBuffer> cb, bm_ts_buf series,
    bm_ts_buf init_states, bm_ts_buf params_out, bm_ts_buf sse_out,
    bm_ts_buf aicc_out, bm_ts_buf forecast_out, bm_ts_buf var_out,
    bm_ts_buf resid_out, bm_ts_buf states_out, bm_ts_buf summary,
    const bm_ts_ets_params *params, uint32_t b_start, uint32_t b_end,
    int want_summary, BmTsScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_ts_ets_params_check(params);
    if (st != BM_OK) return st;
    if (params->horizon > 0u && forecast_out.buf == NULL) return BM_ERR_ARG;

    const uint32_t B = params->batch, T = params->len, H = params->horizon;
    const uint32_t m = (params->model >= BM_TS_ETS_AAA) ? params->season_len : 1u;
    const uint32_t st_str = 2u + m;

    id<MTLBuffer> y_b = (__bridge id<MTLBuffer>)series.buf;
    id<MTLBuffer> in_b = (__bridge id<MTLBuffer>)init_states.buf;
    id<MTLBuffer> hp_b = (__bridge id<MTLBuffer>)params_out.buf;
    id<MTLBuffer> ss_b = (__bridge id<MTLBuffer>)sse_out.buf;
    id<MTLBuffer> ai_b = (__bridge id<MTLBuffer>)aicc_out.buf;
    id<MTLBuffer> fc_b = (__bridge id<MTLBuffer>)forecast_out.buf;
    id<MTLBuffer> va_b = (__bridge id<MTLBuffer>)var_out.buf;
    id<MTLBuffer> re_b = (__bridge id<MTLBuffer>)resid_out.buf;
    id<MTLBuffer> so_b = (__bridge id<MTLBuffer>)states_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t y_len = (size_t)B * T * 4u;
    const size_t st_len = (size_t)B * st_str * 4u;
    const size_t hp_len = (size_t)B * 4u * 4u;
    const size_t b_len = (size_t)B * 4u;
    const size_t h_len = H > 0u ? (size_t)B * H * 4u : 0u;
    if (!check_range(ctx->dev, y_b, series.off, y_len) ||
        !check_range(ctx->dev, ss_b, sse_out.off, b_len)) {
        return BM_ERR_ARG;
    }
    if (in_b != nil && !check_range(ctx->dev, in_b, init_states.off, st_len)) return BM_ERR_ARG;
    if (hp_b != nil && !check_range(ctx->dev, hp_b, params_out.off, hp_len)) return BM_ERR_ARG;
    if (ai_b != nil && !check_range(ctx->dev, ai_b, aicc_out.off, b_len)) return BM_ERR_ARG;
    if (fc_b != nil && H > 0u && !check_range(ctx->dev, fc_b, forecast_out.off, h_len)) return BM_ERR_ARG;
    if (va_b != nil && H > 0u && !check_range(ctx->dev, va_b, var_out.off, h_len)) return BM_ERR_ARG;
    if (re_b != nil && !check_range(ctx->dev, re_b, resid_out.off, y_len)) return BM_ERR_ARG;
    if (so_b != nil && !check_range(ctx->dev, so_b, states_out.off, st_len)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, TS_SUM_BYTES)) return BM_ERR_ARG;

    ts_mtl_range outs[8] = {
        {hp_b, params_out.off, hp_b != nil ? hp_len : 0u},
        {ss_b, sse_out.off, b_len},
        {ai_b, aicc_out.off, ai_b != nil ? b_len : 0u},
        {fc_b, forecast_out.off, (fc_b != nil && H > 0u) ? h_len : 0u},
        {va_b, var_out.off, (va_b != nil && H > 0u) ? h_len : 0u},
        {re_b, resid_out.off, re_b != nil ? y_len : 0u},
        {so_b, states_out.off, so_b != nil ? st_len : 0u},
        {sm_b, summary.off, sm_b != nil ? TS_SUM_BYTES : 0u},
    };
    ts_mtl_range ins[2] = {
        {y_b, series.off, y_len},
        {in_b, init_states.off, in_b != nil ? st_len : 0u},
    };
    if (check_mtl_overlaps(outs, 8u, ins, 2u)) return BM_ERR_ARG;

    const ts_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, TS_TG) || !pso_fits(c, K_ETS_SOLVE, 128u) ||
        !pso_fits(c, K_ETS_SUMMARY, TS_TG)) {
        return BM_ERR_METAL;
    }

    const uint32_t span = b_end - b_start;
    ts_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(TsStatHost);
    need.priv[SC_DUMMY] = 64u;

    BmTsScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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
    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(TsStatHost) / 4u));

    TsEtsP ep = {
        b_start, b_end, T, H, m, (uint32_t)params->model, params->optimize,
        params->grid_size > 0u ? params->grid_size : 128u, params->nm_iters,
        in_b != nil ? 1u : 0u, hp_b != nil ? 1u : 0u, ai_b != nil ? 1u : 0u,
        (fc_b != nil && H > 0u) ? 1u : 0u, (va_b != nil && H > 0u) ? 1u : 0u,
        re_b != nil ? 1u : 0u, so_b != nil ? 1u : 0u,
        params->alpha, params->beta, params->gamma, params->phi,
        sm_b != nil ? 1u : 0u, 0u, 0u, 0u
    };

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    [enc setComputePipelineState:c->pso[K_ETS_SOLVE]];
    [enc setBuffer:y_b offset:series.off atIndex:0];
    [enc setBuffer:in_b != nil ? in_b : dum offset:in_b != nil ? init_states.off : 0u atIndex:1];
    [enc setBuffer:hp_b != nil ? hp_b : dum offset:hp_b != nil ? params_out.off : 0u atIndex:2];
    [enc setBuffer:ss_b offset:sse_out.off atIndex:3];
    [enc setBuffer:ai_b != nil ? ai_b : dum offset:ai_b != nil ? aicc_out.off : 0u atIndex:4];
    [enc setBuffer:(fc_b != nil && H > 0u) ? fc_b : dum offset:(fc_b != nil && H > 0u) ? forecast_out.off : 0u atIndex:5];
    [enc setBuffer:(va_b != nil && H > 0u) ? va_b : dum offset:(va_b != nil && H > 0u) ? var_out.off : 0u atIndex:6];
    [enc setBuffer:re_b != nil ? re_b : dum offset:re_b != nil ? resid_out.off : 0u atIndex:7];
    [enc setBuffer:so_b != nil ? so_b : dum offset:so_b != nil ? states_out.off : 0u atIndex:8];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:9];
    [enc setBytes:&ep length:sizeof(ep) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_ETS_SUMMARY]];
        [enc setBuffer:ss_b offset:sse_out.off atIndex:0];
        [enc setBuffer:(fc_b != nil && H > 0u) ? fc_b : dum offset:(fc_b != nil && H > 0u) ? forecast_out.off : 0u atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2];
        [enc setBuffer:sm_b != nil ? sm_b : dum offset:sm_b != nil ? summary.off : 0u atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];
    }

    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_ts_ets_f32_encode(bm_gpu_ts *ctx, void *cb, bm_ts_buf series,
                                   bm_ts_buf init_states, bm_ts_buf params_out,
                                   bm_ts_buf sse_out, bm_ts_buf aicc_out,
                                   bm_ts_buf forecast_out, bm_ts_buf var_out,
                                   bm_ts_buf resid_out, bm_ts_buf states_out,
                                   bm_ts_buf summary,
                                   const bm_ts_ets_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_ets_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, series, init_states,
            params_out, sse_out, aicc_out, forecast_out, var_out, resid_out,
            states_out, summary, params, 0u, params->batch,
            summary.buf != NULL ? 1 : 0, NULL);
    }
}

// 6. ACF / PACF / CCF / STL _encode
static uint32_t resolve_stl_twin(const bm_ts_acf_stl_params *p)
{
    uint32_t s_win = p->seasonal_window > 0u ? p->seasonal_window : 7u;
    if (p->trend_window > 0u) return p->trend_window;
    if (p->period >= 2u) {
        double tw = ceil(1.5 * (double)p->period / (1.0 - 1.5 / (double)s_win));
        uint32_t t = (uint32_t)tw;
        if ((t & 1u) == 0u) t++;
        return t < 3u ? 3u : t;
    }
    uint32_t t = (p->len >= 21u) ? 21u : ((p->len - 1u) | 1u);
    return t < 3u ? 3u : t;
}

static bm_status encode_acf_stl_internal(
    bm_gpu_ts *ctx, id<MTLCommandBuffer> cb, bm_ts_buf series_x,
    bm_ts_buf series_y, bm_ts_buf acf_out, bm_ts_buf pacf_out,
    bm_ts_buf ccf_out, bm_ts_buf trend_out, bm_ts_buf seasonal_out,
    bm_ts_buf remainder_out, bm_ts_buf summary,
    const bm_ts_acf_stl_params *params, uint32_t b_start, uint32_t b_end,
    int want_summary, BmTsScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = bm_ts_acf_stl_params_check(params);
    if (st != BM_OK) return st;
    if (acf_out.buf == NULL && pacf_out.buf == NULL && ccf_out.buf == NULL &&
        trend_out.buf == NULL && seasonal_out.buf == NULL &&
        remainder_out.buf == NULL) {
        return BM_ERR_ARG;
    }
    if (ccf_out.buf != NULL && series_y.buf == NULL) return BM_ERR_ARG;

    const uint32_t B = params->batch, N = params->len, L = params->max_lag;
    id<MTLBuffer> x_b = (__bridge id<MTLBuffer>)series_x.buf;
    id<MTLBuffer> y_b = (__bridge id<MTLBuffer>)series_y.buf;
    id<MTLBuffer> ac_b = (__bridge id<MTLBuffer>)acf_out.buf;
    id<MTLBuffer> pa_b = (__bridge id<MTLBuffer>)pacf_out.buf;
    id<MTLBuffer> cc_b = (__bridge id<MTLBuffer>)ccf_out.buf;
    id<MTLBuffer> tr_b = (__bridge id<MTLBuffer>)trend_out.buf;
    id<MTLBuffer> se_b = (__bridge id<MTLBuffer>)seasonal_out.buf;
    id<MTLBuffer> re_b = (__bridge id<MTLBuffer>)remainder_out.buf;
    id<MTLBuffer> sm_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t x_len = (size_t)B * N * 4u;
    const size_t a_len = (size_t)B * (L + 1u) * 4u;
    const size_t c_len = (size_t)B * (2u * L + 1u) * 4u;
    if (!check_range(ctx->dev, x_b, series_x.off, x_len)) return BM_ERR_ARG;
    if (y_b != nil && !check_range(ctx->dev, y_b, series_y.off, x_len)) return BM_ERR_ARG;
    if (ac_b != nil && !check_range(ctx->dev, ac_b, acf_out.off, a_len)) return BM_ERR_ARG;
    if (pa_b != nil && !check_range(ctx->dev, pa_b, pacf_out.off, a_len)) return BM_ERR_ARG;
    if (cc_b != nil && !check_range(ctx->dev, cc_b, ccf_out.off, c_len)) return BM_ERR_ARG;
    if (tr_b != nil && !check_range(ctx->dev, tr_b, trend_out.off, x_len)) return BM_ERR_ARG;
    if (se_b != nil && !check_range(ctx->dev, se_b, seasonal_out.off, x_len)) return BM_ERR_ARG;
    if (re_b != nil && !check_range(ctx->dev, re_b, remainder_out.off, x_len)) return BM_ERR_ARG;
    if (sm_b != nil && !check_range(ctx->dev, sm_b, summary.off, TS_SUM_BYTES)) return BM_ERR_ARG;

    ts_mtl_range outs[7] = {
        {ac_b, acf_out.off, ac_b != nil ? a_len : 0u},
        {pa_b, pacf_out.off, pa_b != nil ? a_len : 0u},
        {cc_b, ccf_out.off, cc_b != nil ? c_len : 0u},
        {tr_b, trend_out.off, tr_b != nil ? x_len : 0u},
        {se_b, seasonal_out.off, se_b != nil ? x_len : 0u},
        {re_b, remainder_out.off, re_b != nil ? x_len : 0u},
        {sm_b, summary.off, sm_b != nil ? TS_SUM_BYTES : 0u},
    };
    ts_mtl_range ins[2] = {
        {x_b, series_x.off, x_len},
        {y_b, series_y.off, y_b != nil ? x_len : 0u},
    };
    if (check_mtl_overlaps(outs, 7u, ins, 2u)) return BM_ERR_ARG;

    const ts_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, TS_TG) || !pso_fits(c, K_ACF_CCF_PACF, TS_TG) ||
        !pso_fits(c, K_CCF_ONLY, TS_TG) || !pso_fits(c, K_STL_SOLVE, TS_TG) ||
        !pso_fits(c, K_ACF_STL_SUMMARY, TS_TG)) {
        return BM_ERR_METAL;
    }

    const int need_stl = (tr_b != nil || se_b != nil || re_b != nil);
    const uint32_t span = b_end - b_start;
    ts_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(TsStatHost);
    need.priv[SC_0] = (size_t)span * N * 4u;          // xc_ws
    need.priv[SC_1] = (size_t)span * N * 4u;          // yc_ws
    need.priv[SC_2] = (size_t)span * (L + 1u) * 4u;   // rb_ws
    need.priv[SC_3] = (size_t)span * 4u;              // lag1_tmp
    if (need_stl) {
        need.priv[SC_4] = (size_t)span * 6u * N * 4u; // stl_ws
    }
    need.priv[SC_DUMMY] = 64u;

    BmTsScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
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
    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, (uint32_t)(sizeof(TsStatHost) / 4u));
    enc_zero_u32(enc, c, sc->_priv[SC_3], 0u, span);

    TsAcfStlP ap = {
        b_start, b_end, N, L, params->unbiased, params->period,
        resolve_stl_twin(params),
        params->seasonal_window > 0u ? params->seasonal_window : 7u,
        params->loess_degree,
        params->inner_iters > 0u ? params->inner_iters : 2u,
        params->outer_iters, y_b != nil ? 1u : 0u,
        ac_b != nil ? 1u : 0u, pa_b != nil ? 1u : 0u, cc_b != nil ? 1u : 0u,
        tr_b != nil ? 1u : 0u, se_b != nil ? 1u : 0u, re_b != nil ? 1u : 0u,
        sm_b != nil ? 1u : 0u, 0u
    };

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    // Always run ts_acf_ccf_pacf first: validates finiteness of x (& y if given) + ACF/PACF
    [enc setComputePipelineState:c->pso[K_ACF_CCF_PACF]];
    [enc setBuffer:x_b offset:series_x.off atIndex:0];
    [enc setBuffer:y_b != nil ? y_b : dum offset:y_b != nil ? series_y.off : 0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:4];
    [enc setBuffer:ac_b != nil ? ac_b : dum offset:ac_b != nil ? acf_out.off : 0u atIndex:5];
    [enc setBuffer:pa_b != nil ? pa_b : dum offset:pa_b != nil ? pacf_out.off : 0u atIndex:6];
    [enc setBuffer:cc_b != nil ? cc_b : dum offset:cc_b != nil ? ccf_out.off : 0u atIndex:7];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:8];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:9];
    [enc setBytes:&ap length:sizeof(ap) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];

    if (cc_b != nil && y_b != nil) {
        [enc setComputePipelineState:c->pso[K_CCF_ONLY]];
        [enc setBuffer:x_b offset:series_x.off atIndex:0];
        [enc setBuffer:y_b offset:series_y.off atIndex:1];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:3];
        [enc setBuffer:cc_b offset:ccf_out.off atIndex:4];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:5];
        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];
    }

    if (need_stl) {
        [enc setComputePipelineState:c->pso[K_STL_SOLVE]];
        [enc setBuffer:x_b offset:series_x.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:1];
        [enc setBuffer:tr_b != nil ? tr_b : dum offset:tr_b != nil ? trend_out.off : 0u atIndex:2];
        [enc setBuffer:se_b != nil ? se_b : dum offset:se_b != nil ? seasonal_out.off : 0u atIndex:3];
        [enc setBuffer:re_b != nil ? re_b : dum offset:re_b != nil ? remainder_out.off : 0u atIndex:4];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:5];
        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(span, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];
    }

    if (want_summary || sm_b != nil) {
        [enc setComputePipelineState:c->pso[K_ACF_STL_SUMMARY]];
        [enc setBuffer:ac_b != nil ? ac_b : dum offset:ac_b != nil ? acf_out.off : 0u atIndex:0];
        [enc setBuffer:tr_b != nil ? tr_b : dum offset:tr_b != nil ? trend_out.off : 0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:2];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3];
        [enc setBuffer:sm_b != nil ? sm_b : dum offset:sm_b != nil ? summary.off : 0u atIndex:4];
        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TS_TG, 1u, 1u)];
    }

    [enc endEncoding];
    sc.doneSig = sc.doneSig + 1ull;
    [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_ts_acf_stl_f32_encode(
    bm_gpu_ts *ctx, void *cb, bm_ts_buf series_x, bm_ts_buf series_y,
    bm_ts_buf acf_out, bm_ts_buf pacf_out, bm_ts_buf ccf_out,
    bm_ts_buf trend_out, bm_ts_buf seasonal_out, bm_ts_buf remainder_out,
    bm_ts_buf summary, const bm_ts_acf_stl_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_acf_stl_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, series_x, series_y, acf_out,
            pacf_out, ccf_out, trend_out, seasonal_out, remainder_out, summary,
            params, 0u, params->batch, summary.buf != NULL ? 1 : 0, NULL);
    }
}

// ---------------------------------------------------------------------------
// Synchronous Whole-Machine Operations (AUTO / GPU / CPU / HETERO)
// ---------------------------------------------------------------------------

// 1. Synchronous Matrix Profile (STOMP / SCAMP)
bm_status bm_gpu_ts_matrix_profile_f32(
    bm_gpu_ts *ctx, bm_ts_buf series_a, bm_ts_buf series_b,
    bm_ts_buf profile_out, bm_ts_buf index_out, bm_ts_buf left_profile_out,
    bm_ts_buf right_profile_out, const bm_ts_mp_params *params,
    bm_ts_info *info)
{
    @autoreleasepool {
        bm_status st = bm_ts_mp_params_check(params);
        if (st != BM_OK) return st;
        if (series_b.buf == NULL && params->len_b != 0u &&
            params->len_b != params->len_a) {
            return BM_ERR_RANGE;
        }
        bm_ts_buf all[6] = {series_a, series_b, profile_out, index_out,
                            left_profile_out, right_profile_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 6u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t B = params->batch;
        const int self_join = (series_b.buf == NULL);
        const uint32_t na = params->len_a;
        const uint32_t nb = self_join ? na : (params->len_b == 0u ? na : params->len_b);
        const uint32_t la = na - params->window + 1u;
        const size_t a_len = (size_t)B * na * 4u;
        const size_t b_len = self_join ? 0u : (size_t)B * nb * 4u;
        const size_t o_len = (size_t)B * la * 4u;

        // check_range on ALL required AND optional active buffers BEFORE CPU branch
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)series_a.buf, series_a.off, a_len) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)profile_out.buf, profile_out.off, o_len) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)index_out.buf, index_out.off, o_len)) {
            return BM_ERR_ARG;
        }
        if (!self_join &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)series_b.buf, series_b.off, b_len)) {
            return BM_ERR_ARG;
        }
        if (left_profile_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)left_profile_out.buf,
                         left_profile_out.off, o_len)) {
            return BM_ERR_ARG;
        }
        if (right_profile_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)right_profile_out.buf,
                         right_profile_out.off, o_len)) {
            return BM_ERR_ARG;
        }

        bm_ts_mode eff = ctx->mode;
        if (eff == BM_TS_AUTO) {
            if (has_priv) eff = BM_TS_GPU;
            else eff = ((uint64_t)B * la * la >= 2097152ull) ? BM_TS_GPU : BM_TS_CPU;
        }
        if (eff == BM_TS_CPU) {
            return bm_cpu_ts_matrix_profile_f32(
                (const float *)shared_ptr(series_a),
                (const float *)shared_ptr(series_b),
                (float *)shared_ptr(profile_out),
                (uint32_t *)shared_ptr(index_out),
                (float *)shared_ptr(left_profile_out),
                (float *)shared_ptr(right_profile_out), params, info);
        }

        const uint64_t key = ts_shape_key(TOP_MP, B, na, nb, params->window);
        uint32_t split = B;
        int is_probe = 0;
        if (eff == BM_TS_HETERO) {
            double frac = hetero_choose_frac(ctx, TOP_MP, key, 0.85, &is_probe);
            uint64_t step = cacheline_step_u64((uint64_t)la * 4ull);
            int force_int = (is_probe == 1) || (ctx->split_override > 0.0f);
            split = choose_aligned_split(B, frac, step, force_int);
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_ts_matrix_profile_f32(
                (const float *)shared_ptr(series_a),
                (const float *)shared_ptr(series_b),
                (float *)shared_ptr(profile_out),
                (uint32_t *)shared_ptr(index_out),
                (float *)shared_ptr(left_profile_out),
                (float *)shared_ptr(right_profile_out), params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_TS_HETERO) {
                hetero_record(ctx, TOP_MP, key, 0u, B, 0.0, (double)dt, (double)dt, 0.80);
            }
            return st;
        }

        const int gpu_only = (split == B);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTsScratch *sc = nil;
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_mp_internal(ctx, cb, series_a, series_b, profile_out,
                                index_out, left_profile_out, right_profile_out,
                                (bm_ts_buf){NULL, 0u}, params, 0u, split,
                                info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_min = DBL_MAX, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t cpu_ns = 0ull;
        if (!gpu_only) {
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_ts_cpu_mp_range(
                (const float *)shared_ptr(series_a),
                (const float *)shared_ptr(series_b),
                (float *)shared_ptr(profile_out),
                (uint32_t *)shared_ptr(index_out),
                (float *)shared_ptr(left_profile_out),
                (float *)shared_ptr(right_profile_out), params, split, B,
                &c_min, &c_sc, &c_ss, &c_pk);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, (info != NULL || is_probe != 0), &gpu_ns);
        TsStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) return wst;
        bm_status fin = merge_err(flags_to_status(hs.status_flags), cst);
        if (fin != BM_OK) return fin;

        uint64_t wall_ns = bm_cpu_now_ns() - wall0;
        if (eff == BM_TS_HETERO) {
            hetero_record(ctx, TOP_MP, key, split, B - split, gpu_ns,
                          (double)cpu_ns, (double)wall_ns, 0.85);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->aux_count = la;
            info->total_value = (!gpu_only && c_min < (double)hs.total) ? c_min : (double)hs.total;
            info->gpu_ns = gpu_ns;
            double m_sc = 0.0, m_ss = 0.0;
            merge_ssq_host((double)hs.ssq.sc, (double)hs.ssq.ss, c_sc, c_ss, &m_sc, &m_ss);
            uint64_t cnt = (uint64_t)B * la;
            info->output_rms = (cnt > 0ull && m_sc > 0.0) ? (m_sc * sqrt(m_ss / (double)cnt)) : 0.0;
            info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        }
        return BM_OK;
    }
}

// 2. Synchronous Exact PELT Multi-Changepoint Detection
bm_status bm_gpu_ts_pelt_f32(bm_gpu_ts *ctx, bm_ts_buf series, bm_ts_buf cp_out,
                             bm_ts_buf n_cp_out, bm_ts_buf cost_out,
                             const bm_ts_pelt_params *params, bm_ts_info *info)
{
    @autoreleasepool {
        bm_status st = bm_ts_pelt_params_check(params);
        if (st != BM_OK) return st;
        if (cp_out.buf != NULL && params->max_cps == 0u) return BM_ERR_ARG;
        bm_ts_buf all[4] = {series, cp_out, n_cp_out, cost_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 4u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t B = params->batch, N = params->len, mc = params->max_cps;
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)series.buf, series.off, (size_t)B * N * 4u) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)n_cp_out.buf, n_cp_out.off, (size_t)B * 4u)) {
            return BM_ERR_ARG;
        }
        if (cp_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)cp_out.buf, cp_out.off, (size_t)B * mc * 4u)) {
            return BM_ERR_ARG;
        }
        if (cost_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)cost_out.buf, cost_out.off, (size_t)B * 4u)) {
            return BM_ERR_ARG;
        }

        bm_ts_mode eff = ctx->mode;
        if (eff == BM_TS_AUTO) {
            if (has_priv) eff = BM_TS_GPU;
            else eff = ((uint64_t)B * N >= 65536ull && B >= 16u) ? BM_TS_GPU : BM_TS_CPU;
        }
        if (eff == BM_TS_CPU) {
            return bm_cpu_ts_pelt_f32((const float *)shared_ptr(series),
                                      (uint32_t *)shared_ptr(cp_out),
                                      (uint32_t *)shared_ptr(n_cp_out),
                                      (float *)shared_ptr(cost_out), params, info);
        }

        const uint64_t key = ts_shape_key(TOP_PELT, B, N, (uint64_t)params->cost, params->min_seg_len);
        uint32_t split = B;
        int is_probe = 0;
        if (eff == BM_TS_HETERO) {
            double frac = hetero_choose_frac(ctx, TOP_PELT, key, 0.80, &is_probe);
            uint64_t step = cacheline_step_u64(4ull); // 32 items for n_cp_out/cost_out
            if (cp_out.buf != NULL) step = lcm_u64(step, cacheline_step_u64((uint64_t)mc * 4ull));
            int force_int = (is_probe == 1) || (ctx->split_override > 0.0f);
            split = choose_aligned_split(B, frac, step, force_int);
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_ts_pelt_f32((const float *)shared_ptr(series),
                                    (uint32_t *)shared_ptr(cp_out),
                                    (uint32_t *)shared_ptr(n_cp_out),
                                    (float *)shared_ptr(cost_out), params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_TS_HETERO) {
                hetero_record(ctx, TOP_PELT, key, 0u, B, 0.0, (double)dt, (double)dt, 0.72);
            }
            return st;
        }

        const int gpu_only = (split == B);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTsScratch *sc = nil;
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_pelt_internal(ctx, cb, series, cp_out, n_cp_out, cost_out,
                                  (bm_ts_buf){NULL, 0u}, params, 0u, split,
                                  info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t c_cps = 0ull, cpu_ns = 0ull;
        if (!gpu_only) {
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_ts_cpu_pelt_range(
                (const float *)shared_ptr(series),
                (uint32_t *)shared_ptr(cp_out),
                (uint32_t *)shared_ptr(n_cp_out),
                (float *)shared_ptr(cost_out), params, split, B, &c_tot, &c_cps,
                &c_sc, &c_ss, &c_pk);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, (info != NULL || is_probe != 0), &gpu_ns);
        TsStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) return wst;
        bm_status fin = merge_err(flags_to_status(hs.status_flags), cst);
        if (fin != BM_OK) return fin;

        uint64_t wall_ns = bm_cpu_now_ns() - wall0;
        if (eff == BM_TS_HETERO) {
            hetero_record(ctx, TOP_PELT, key, split, B - split, gpu_ns,
                          (double)cpu_ns, (double)wall_ns, 0.80);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            uint64_t tk = (uint64_t)hs.count + c_cps;
            info->aux_count = (uint32_t)(tk > UINT32_MAX ? UINT32_MAX : tk);
            info->total_value = (double)hs.total + c_tot;
            info->gpu_ns = gpu_ns;
            double m_sc = 0.0, m_ss = 0.0;
            merge_ssq_host((double)hs.ssq.sc, (double)hs.ssq.ss, c_sc, c_ss, &m_sc, &m_ss);
            info->output_rms = (B > 0u && m_sc > 0.0) ? (m_sc * sqrt(m_ss / (double)B)) : 0.0;
            info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        }
        return BM_OK;
    }
}

// 3. Synchronous Lomb-Scargle Periodogram
bm_status bm_gpu_ts_lomb_scargle_f32(
    bm_gpu_ts *ctx, bm_ts_buf times, bm_ts_buf values, bm_ts_buf weights,
    bm_ts_buf freqs, bm_ts_buf power_out, bm_ts_buf peak_freq_out,
    bm_ts_buf peak_power_out, bm_ts_buf fap_out, const bm_ts_ls_params *params,
    bm_ts_info *info)
{
    @autoreleasepool {
        bm_status st = bm_ts_ls_params_check(params);
        if (st != BM_OK) return st;
        bm_ts_buf all[8] = {times, values, weights, freqs, power_out,
                            peak_freq_out, peak_power_out, fap_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 8u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t B = params->batch, N = params->len, F = params->n_freqs;
        const int shared_t = (params->flags & BM_TS_LS_FLAG_SHARED_TIMES) != 0u;
        const size_t t_len = (size_t)(shared_t ? 1u : B) * N * 4u;
        const size_t v_len = (size_t)B * N * 4u;
        const size_t p_len = (size_t)B * F * 4u;
        const size_t b_len = (size_t)B * 4u;
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)times.buf, times.off, t_len) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)values.buf, values.off, v_len) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)freqs.buf, freqs.off, (size_t)F * 4u) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)power_out.buf, power_out.off, p_len)) {
            return BM_ERR_ARG;
        }
        if (weights.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)weights.buf, weights.off, v_len)) {
            return BM_ERR_ARG;
        }
        if (peak_freq_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)peak_freq_out.buf, peak_freq_out.off, b_len)) {
            return BM_ERR_ARG;
        }
        if (peak_power_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)peak_power_out.buf, peak_power_out.off, b_len)) {
            return BM_ERR_ARG;
        }
        if (fap_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)fap_out.buf, fap_out.off, b_len)) {
            return BM_ERR_ARG;
        }

        bm_ts_mode eff = ctx->mode;
        if (eff == BM_TS_AUTO) {
            if (has_priv) eff = BM_TS_GPU;
            else eff = ((uint64_t)B * N * F >= 524288ull) ? BM_TS_GPU : BM_TS_CPU;
        }
        if (eff == BM_TS_CPU) {
            return bm_cpu_ts_lomb_scargle_f32(
                (const float *)shared_ptr(times),
                (const float *)shared_ptr(values),
                (const float *)shared_ptr(weights),
                (const float *)shared_ptr(freqs),
                (float *)shared_ptr(power_out),
                (float *)shared_ptr(peak_freq_out),
                (float *)shared_ptr(peak_power_out),
                (float *)shared_ptr(fap_out), params, info);
        }

        const uint64_t key = ts_shape_key(TOP_LS, B, N, F, (uint64_t)params->norm | ((uint64_t)params->algo << 4));
        uint32_t split = B;
        int is_probe = 0;
        if (eff == BM_TS_HETERO) {
            double frac = hetero_choose_frac(ctx, TOP_LS, key, 0.88, &is_probe);
            uint64_t step = cacheline_step_u64((uint64_t)F * 4ull);
            if (peak_freq_out.buf != NULL || peak_power_out.buf != NULL || fap_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64(4ull));
            }
            int force_int = (is_probe == 1) || (ctx->split_override > 0.0f);
            split = choose_aligned_split(B, frac, step, force_int);
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_ts_lomb_scargle_f32(
                (const float *)shared_ptr(times),
                (const float *)shared_ptr(values),
                (const float *)shared_ptr(weights),
                (const float *)shared_ptr(freqs),
                (float *)shared_ptr(power_out),
                (float *)shared_ptr(peak_freq_out),
                (float *)shared_ptr(peak_power_out),
                (float *)shared_ptr(fap_out), params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_TS_HETERO) {
                hetero_record(ctx, TOP_LS, key, 0u, B, 0.0, (double)dt, (double)dt, 0.85);
            }
            return st;
        }

        const int gpu_only = (split == B);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTsScratch *sc = nil;
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_ls_internal(ctx, cb, times, values, weights, freqs,
                                power_out, peak_freq_out, peak_power_out,
                                fap_out, (bm_ts_buf){NULL, 0u}, params, 0u,
                                split, info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_sp = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t cpu_ns = 0ull;
        if (!gpu_only) {
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_ts_cpu_ls_range(
                (const float *)shared_ptr(times),
                (const float *)shared_ptr(values),
                (const float *)shared_ptr(weights),
                (const float *)shared_ptr(freqs),
                (float *)shared_ptr(power_out),
                (float *)shared_ptr(peak_freq_out),
                (float *)shared_ptr(peak_power_out),
                (float *)shared_ptr(fap_out), params, split, B, &c_sp, &c_sc,
                &c_ss, &c_pk);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, (info != NULL || is_probe != 0), &gpu_ns);
        TsStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) return wst;
        bm_status fin = merge_err(flags_to_status(hs.status_flags), cst);
        if (fin != BM_OK) return fin;

        uint64_t wall_ns = bm_cpu_now_ns() - wall0;
        if (eff == BM_TS_HETERO) {
            hetero_record(ctx, TOP_LS, key, split, B - split, gpu_ns,
                          (double)cpu_ns, (double)wall_ns, 0.88);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->aux_count = F;
            info->total_value = ((double)hs.total + c_sp) / (double)B;
            info->gpu_ns = gpu_ns;
            double m_sc = 0.0, m_ss = 0.0;
            merge_ssq_host((double)hs.ssq.sc, (double)hs.ssq.ss, c_sc, c_ss, &m_sc, &m_ss);
            uint64_t cnt = (uint64_t)B * F;
            info->output_rms = (cnt > 0ull && m_sc > 0.0) ? (m_sc * sqrt(m_ss / (double)cnt)) : 0.0;
            info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        }
        return BM_OK;
    }
}

// 4. Synchronous Batched Exact DMD & Hankel SSA
bm_status bm_gpu_ts_dmd_f32(bm_gpu_ts *ctx, bm_ts_buf snapshots,
                            bm_ts_buf eig_re_out, bm_ts_buf eig_im_out,
                            bm_ts_buf rate_re_out, bm_ts_buf rate_im_out,
                            bm_ts_buf amp_out, bm_ts_buf forecast_out,
                            bm_ts_buf recon_out, const bm_ts_dmd_params *params,
                            bm_ts_info *info)
{
    @autoreleasepool {
        bm_status st = bm_ts_dmd_params_check(params);
        if (st != BM_OK) return st;
        if (params->horizon > 0u && forecast_out.buf == NULL) return BM_ERR_ARG;
        bm_ts_buf all[8] = {snapshots, eig_re_out, eig_im_out, rate_re_out,
                            rate_im_out, amp_out, forecast_out, recon_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 8u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t B = params->batch, D = params->dim, T = params->len;
        const uint32_t r = params->rank, H = params->horizon;
        const size_t in_len = (size_t)B * D * T * 4u;
        const size_t r_len = (size_t)B * r * 4u;
        const size_t fc_len = H > 0u ? (size_t)B * D * H * 4u : 0u;
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)snapshots.buf, snapshots.off, in_len) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)eig_re_out.buf, eig_re_out.off, r_len) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)eig_im_out.buf, eig_im_out.off, r_len)) {
            return BM_ERR_ARG;
        }
        if (rate_re_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)rate_re_out.buf, rate_re_out.off, r_len)) {
            return BM_ERR_ARG;
        }
        if (rate_im_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)rate_im_out.buf, rate_im_out.off, r_len)) {
            return BM_ERR_ARG;
        }
        if (amp_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)amp_out.buf, amp_out.off, r_len)) {
            return BM_ERR_ARG;
        }
        if (forecast_out.buf != NULL && H > 0u &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)forecast_out.buf, forecast_out.off, fc_len)) {
            return BM_ERR_ARG;
        }
        if (recon_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)recon_out.buf, recon_out.off, in_len)) {
            return BM_ERR_ARG;
        }

        bm_ts_mode eff = ctx->mode;
        if (eff == BM_TS_AUTO) {
            if (has_priv) eff = BM_TS_GPU;
            else eff = (B >= 16u && (uint64_t)B * D * D * T >= 1048576ull) ? BM_TS_GPU : BM_TS_CPU;
        }
        if (eff == BM_TS_CPU) {
            return bm_cpu_ts_dmd_f32(
                (const float *)shared_ptr(snapshots),
                (float *)shared_ptr(eig_re_out), (float *)shared_ptr(eig_im_out),
                (float *)shared_ptr(rate_re_out), (float *)shared_ptr(rate_im_out),
                (float *)shared_ptr(amp_out), (float *)shared_ptr(forecast_out),
                (float *)shared_ptr(recon_out), params, info);
        }

        const uint64_t key = ts_shape_key(TOP_DMD, B, D, T, r | ((uint64_t)params->delay_len << 16));
        uint32_t split = B;
        int is_probe = 0;
        if (eff == BM_TS_HETERO) {
            double frac = hetero_choose_frac(ctx, TOP_DMD, key, 0.80, &is_probe);
            uint64_t step = cacheline_step_u64((uint64_t)r * 4ull);
            if (forecast_out.buf != NULL && H > 0u) {
                step = lcm_u64(step, cacheline_step_u64((uint64_t)D * H * 4ull));
            }
            if (recon_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64((uint64_t)D * T * 4ull));
            }
            int force_int = (is_probe == 1) || (ctx->split_override > 0.0f);
            split = choose_aligned_split(B, frac, step, force_int);
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_ts_dmd_f32(
                (const float *)shared_ptr(snapshots),
                (float *)shared_ptr(eig_re_out), (float *)shared_ptr(eig_im_out),
                (float *)shared_ptr(rate_re_out), (float *)shared_ptr(rate_im_out),
                (float *)shared_ptr(amp_out), (float *)shared_ptr(forecast_out),
                (float *)shared_ptr(recon_out), params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_TS_HETERO) {
                hetero_record(ctx, TOP_DMD, key, 0u, B, 0.0, (double)dt, (double)dt, 0.72);
            }
            return st;
        }

        const int gpu_only = (split == B);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTsScratch *sc = nil;
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_dmd_internal(ctx, cb, snapshots, eig_re_out, eig_im_out,
                                 rate_re_out, rate_im_out, amp_out, forecast_out,
                                 recon_out, (bm_ts_buf){NULL, 0u}, params, 0u,
                                 split, info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_mr = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t cpu_ns = 0ull;
        if (!gpu_only) {
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_ts_cpu_dmd_range(
                (const float *)shared_ptr(snapshots),
                (float *)shared_ptr(eig_re_out), (float *)shared_ptr(eig_im_out),
                (float *)shared_ptr(rate_re_out), (float *)shared_ptr(rate_im_out),
                (float *)shared_ptr(amp_out), (float *)shared_ptr(forecast_out),
                (float *)shared_ptr(recon_out), params, split, B, &c_mr, &c_sc,
                &c_ss, &c_pk);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, (info != NULL || is_probe != 0), &gpu_ns);
        TsStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) return wst;
        bm_status fin = merge_err(flags_to_status(hs.status_flags), cst);
        if (fin != BM_OK) return fin;

        uint64_t wall_ns = bm_cpu_now_ns() - wall0;
        if (eff == BM_TS_HETERO) {
            hetero_record(ctx, TOP_DMD, key, split, B - split, gpu_ns,
                          (double)cpu_ns, (double)wall_ns, 0.80);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->aux_count = r;
            info->total_value = (double)hs.total > c_mr ? (double)hs.total : c_mr;
            info->gpu_ns = gpu_ns;
            double m_sc = 0.0, m_ss = 0.0;
            merge_ssq_host((double)hs.ssq.sc, (double)hs.ssq.ss, c_sc, c_ss, &m_sc, &m_ss);
            uint64_t cnt = (uint64_t)B * r;
            info->output_rms = (cnt > 0ull && m_sc > 0.0) ? (m_sc * sqrt(m_ss / (double)cnt)) : 0.0;
            info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        }
        return BM_OK;
    }
}

// 5. Synchronous Batched State-Space ETS
bm_status bm_gpu_ts_ets_f32(bm_gpu_ts *ctx, bm_ts_buf series,
                            bm_ts_buf init_states, bm_ts_buf params_out,
                            bm_ts_buf sse_out, bm_ts_buf aicc_out,
                            bm_ts_buf forecast_out, bm_ts_buf var_out,
                            bm_ts_buf resid_out, bm_ts_buf states_out,
                            const bm_ts_ets_params *params, bm_ts_info *info)
{
    @autoreleasepool {
        bm_status st = bm_ts_ets_params_check(params);
        if (st != BM_OK) return st;
        if (params->horizon > 0u && forecast_out.buf == NULL) return BM_ERR_ARG;
        bm_ts_buf all[9] = {series, init_states, params_out, sse_out, aicc_out,
                            forecast_out, var_out, resid_out, states_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 9u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t B = params->batch, T = params->len, H = params->horizon;
        const uint32_t m = (params->model >= BM_TS_ETS_AAA) ? params->season_len : 1u;
        const uint32_t st_str = 2u + m;
        const size_t y_len = (size_t)B * T * 4u;
        const size_t st_len = (size_t)B * st_str * 4u;
        const size_t b_len = (size_t)B * 4u;
        const size_t h_len = H > 0u ? (size_t)B * H * 4u : 0u;

        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)series.buf, series.off, y_len) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)sse_out.buf, sse_out.off, b_len)) {
            return BM_ERR_ARG;
        }
        if (init_states.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)init_states.buf, init_states.off, st_len)) {
            return BM_ERR_ARG;
        }
        if (params_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)params_out.buf, params_out.off, (size_t)B * 16u)) {
            return BM_ERR_ARG;
        }
        if (aicc_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)aicc_out.buf, aicc_out.off, b_len)) {
            return BM_ERR_ARG;
        }
        if (forecast_out.buf != NULL && H > 0u &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)forecast_out.buf, forecast_out.off, h_len)) {
            return BM_ERR_ARG;
        }
        if (var_out.buf != NULL && H > 0u &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)var_out.buf, var_out.off, h_len)) {
            return BM_ERR_ARG;
        }
        if (resid_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)resid_out.buf, resid_out.off, y_len)) {
            return BM_ERR_ARG;
        }
        if (states_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)states_out.buf, states_out.off, st_len)) {
            return BM_ERR_ARG;
        }

        bm_ts_mode eff = ctx->mode;
        if (eff == BM_TS_AUTO) {
            if (has_priv) eff = BM_TS_GPU;
            else {
                uint64_t g = params->optimize ? (params->grid_size ? params->grid_size : 128u) : 1u;
                eff = ((uint64_t)B * T * g >= 524288ull && B >= 16u) ? BM_TS_GPU : BM_TS_CPU;
            }
        }
        if (eff == BM_TS_CPU) {
            return bm_cpu_ts_ets_f32(
                (const float *)shared_ptr(series),
                (const float *)shared_ptr(init_states),
                (float *)shared_ptr(params_out), (float *)shared_ptr(sse_out),
                (float *)shared_ptr(aicc_out), (float *)shared_ptr(forecast_out),
                (float *)shared_ptr(var_out), (float *)shared_ptr(resid_out),
                (float *)shared_ptr(states_out), params, info);
        }

        const uint64_t key = ts_shape_key(TOP_ETS, B, T, (uint64_t)params->model | ((uint64_t)m << 8),
                                          params->optimize ? (params->grid_size ? params->grid_size : 128u) : 0u);
        uint32_t split = B;
        int is_probe = 0;
        if (eff == BM_TS_HETERO) {
            double frac = hetero_choose_frac(ctx, TOP_ETS, key, 0.90, &is_probe);
            uint64_t step = cacheline_step_u64(4ull); // sse_out
            if (params_out.buf != NULL) step = lcm_u64(step, cacheline_step_u64(16ull));
            if (forecast_out.buf != NULL && H > 0u) step = lcm_u64(step, cacheline_step_u64((uint64_t)H * 4ull));
            if (resid_out.buf != NULL) step = lcm_u64(step, cacheline_step_u64((uint64_t)T * 4ull));
            if (states_out.buf != NULL) step = lcm_u64(step, cacheline_step_u64((uint64_t)st_str * 4ull));
            int force_int = (is_probe == 1) || (ctx->split_override > 0.0f);
            split = choose_aligned_split(B, frac, step, force_int);
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_ts_ets_f32(
                (const float *)shared_ptr(series),
                (const float *)shared_ptr(init_states),
                (float *)shared_ptr(params_out), (float *)shared_ptr(sse_out),
                (float *)shared_ptr(aicc_out), (float *)shared_ptr(forecast_out),
                (float *)shared_ptr(var_out), (float *)shared_ptr(resid_out),
                (float *)shared_ptr(states_out), params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_TS_HETERO) {
                hetero_record(ctx, TOP_ETS, key, 0u, B, 0.0, (double)dt, (double)dt, 0.80);
            }
            return st;
        }

        const int gpu_only = (split == B);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTsScratch *sc = nil;
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_ets_internal(ctx, cb, series, init_states, params_out,
                                 sse_out, aicc_out, forecast_out, var_out,
                                 resid_out, states_out, (bm_ts_buf){NULL, 0u},
                                 params, 0u, split, info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t cpu_ns = 0ull;
        if (!gpu_only) {
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_ts_cpu_ets_range(
                (const float *)shared_ptr(series),
                (const float *)shared_ptr(init_states),
                (float *)shared_ptr(params_out), (float *)shared_ptr(sse_out),
                (float *)shared_ptr(aicc_out), (float *)shared_ptr(forecast_out),
                (float *)shared_ptr(var_out), (float *)shared_ptr(resid_out),
                (float *)shared_ptr(states_out), params, split, B, &c_tot,
                &c_sc, &c_ss, &c_pk);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, (info != NULL || is_probe != 0), &gpu_ns);
        TsStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) return wst;
        bm_status fin = merge_err(flags_to_status(hs.status_flags), cst);
        if (fin != BM_OK) return fin;

        uint64_t wall_ns = bm_cpu_now_ns() - wall0;
        if (eff == BM_TS_HETERO) {
            hetero_record(ctx, TOP_ETS, key, split, B - split, gpu_ns,
                          (double)cpu_ns, (double)wall_ns, 0.90);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->iters_used = params->optimize ? (params->grid_size ? params->grid_size : 128u) : 1u;
            info->total_value = (double)hs.total + c_tot;
            info->gpu_ns = gpu_ns;
            double m_sc = 0.0, m_ss = 0.0;
            merge_ssq_host((double)hs.ssq.sc, (double)hs.ssq.ss, c_sc, c_ss, &m_sc, &m_ss);
            uint64_t cnt = (H > 0u) ? (uint64_t)B * H : (uint64_t)B;
            info->output_rms = (cnt > 0ull && m_sc > 0.0) ? (m_sc * sqrt(m_ss / (double)cnt)) : 0.0;
            info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        }
        return BM_OK;
    }
}

// 6. Synchronous Multi-Lag ACF, PACF, CCF & Robust STL
bm_status bm_gpu_ts_acf_stl_f32(bm_gpu_ts *ctx, bm_ts_buf series_x,
                                bm_ts_buf series_y, bm_ts_buf acf_out,
                                bm_ts_buf pacf_out, bm_ts_buf ccf_out,
                                bm_ts_buf trend_out, bm_ts_buf seasonal_out,
                                bm_ts_buf remainder_out,
                                const bm_ts_acf_stl_params *params,
                                bm_ts_info *info)
{
    @autoreleasepool {
        bm_status st = bm_ts_acf_stl_params_check(params);
        if (st != BM_OK) return st;
        if (acf_out.buf == NULL && pacf_out.buf == NULL && ccf_out.buf == NULL &&
            trend_out.buf == NULL && seasonal_out.buf == NULL &&
            remainder_out.buf == NULL) {
            return BM_ERR_ARG;
        }
        if (ccf_out.buf != NULL && series_y.buf == NULL) return BM_ERR_ARG;

        bm_ts_buf all[8] = {series_x, series_y, acf_out, pacf_out, ccf_out,
                            trend_out, seasonal_out, remainder_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 8u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t B = params->batch, N = params->len, L = params->max_lag;
        const size_t x_len = (size_t)B * N * 4u;
        const size_t a_len = (size_t)B * (L + 1u) * 4u;
        const size_t c_len = (size_t)B * (2u * L + 1u) * 4u;
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)series_x.buf, series_x.off, x_len)) {
            return BM_ERR_ARG;
        }
        if (series_y.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)series_y.buf, series_y.off, x_len)) {
            return BM_ERR_ARG;
        }
        if (acf_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)acf_out.buf, acf_out.off, a_len)) {
            return BM_ERR_ARG;
        }
        if (pacf_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)pacf_out.buf, pacf_out.off, a_len)) {
            return BM_ERR_ARG;
        }
        if (ccf_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)ccf_out.buf, ccf_out.off, c_len)) {
            return BM_ERR_ARG;
        }
        if (trend_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)trend_out.buf, trend_out.off, x_len)) {
            return BM_ERR_ARG;
        }
        if (seasonal_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)seasonal_out.buf, seasonal_out.off, x_len)) {
            return BM_ERR_ARG;
        }
        if (remainder_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)remainder_out.buf, remainder_out.off, x_len)) {
            return BM_ERR_ARG;
        }

        bm_ts_mode eff = ctx->mode;
        if (eff == BM_TS_AUTO) {
            if (has_priv) eff = BM_TS_GPU;
            else eff = ((uint64_t)B * N >= 65536ull && B >= 16u) ? BM_TS_GPU : BM_TS_CPU;
        }
        if (eff == BM_TS_CPU) {
            return bm_cpu_ts_acf_stl_f32(
                (const float *)shared_ptr(series_x),
                (const float *)shared_ptr(series_y),
                (float *)shared_ptr(acf_out), (float *)shared_ptr(pacf_out),
                (float *)shared_ptr(ccf_out), (float *)shared_ptr(trend_out),
                (float *)shared_ptr(seasonal_out),
                (float *)shared_ptr(remainder_out), params, info);
        }

        const uint64_t key = ts_shape_key(TOP_ACF_STL, B, N, L,
                                          (uint64_t)params->period | ((uint64_t)params->outer_iters << 16));
        uint32_t split = B;
        int is_probe = 0;
        if (eff == BM_TS_HETERO) {
            double frac = hetero_choose_frac(ctx, TOP_ACF_STL, key, 0.82, &is_probe);
            uint64_t step = 1ull;
            if (acf_out.buf != NULL || pacf_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64((uint64_t)(L + 1u) * 4ull));
            }
            if (ccf_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64((uint64_t)(2u * L + 1u) * 4ull));
            }
            if (trend_out.buf != NULL || seasonal_out.buf != NULL || remainder_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64((uint64_t)N * 4ull));
            }
            int force_int = (is_probe == 1) || (ctx->split_override > 0.0f);
            split = choose_aligned_split(B, frac, step, force_int);
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_ts_acf_stl_f32(
                (const float *)shared_ptr(series_x),
                (const float *)shared_ptr(series_y),
                (float *)shared_ptr(acf_out), (float *)shared_ptr(pacf_out),
                (float *)shared_ptr(ccf_out), (float *)shared_ptr(trend_out),
                (float *)shared_ptr(seasonal_out),
                (float *)shared_ptr(remainder_out), params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_TS_HETERO) {
                hetero_record(ctx, TOP_ACF_STL, key, 0u, B, 0.0, (double)dt, (double)dt, 0.78);
            }
            return st;
        }

        const int gpu_only = (split == B);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmTsScratch *sc = nil;
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_acf_stl_internal(
            ctx, cb, series_x, series_y, acf_out, pacf_out, ccf_out, trend_out,
            seasonal_out, remainder_out, (bm_ts_buf){NULL, 0u}, params, 0u,
            split, info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_ls = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t cpu_ns = 0ull;
        if (!gpu_only) {
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_ts_cpu_acf_stl_range(
                (const float *)shared_ptr(series_x),
                (const float *)shared_ptr(series_y),
                (float *)shared_ptr(acf_out), (float *)shared_ptr(pacf_out),
                (float *)shared_ptr(ccf_out), (float *)shared_ptr(trend_out),
                (float *)shared_ptr(seasonal_out),
                (float *)shared_ptr(remainder_out), params, split, B, &c_ls,
                &c_sc, &c_ss, &c_pk);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, (info != NULL || is_probe != 0), &gpu_ns);
        TsStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) return wst;
        bm_status fin = merge_err(flags_to_status(hs.status_flags), cst);
        if (fin != BM_OK) return fin;

        uint64_t wall_ns = bm_cpu_now_ns() - wall0;
        if (eff == BM_TS_HETERO) {
            hetero_record(ctx, TOP_ACF_STL, key, split, B - split, gpu_ns,
                          (double)cpu_ns, (double)wall_ns, 0.82);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->aux_count = L + 1u;
            info->total_value = ((double)hs.total + c_ls) / (double)B;
            info->gpu_ns = gpu_ns;
            double m_sc = 0.0, m_ss = 0.0;
            merge_ssq_host((double)hs.ssq.sc, (double)hs.ssq.ss, c_sc, c_ss, &m_sc, &m_ss);
            uint64_t cnt = acf_out.buf != NULL ? (uint64_t)B * (L + 1u) : (uint64_t)B * N;
            info->output_rms = (cnt > 0ull && m_sc > 0.0) ? (m_sc * sqrt(m_ss / (double)cnt)) : 0.0;
            info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        }
        return BM_OK;
    }
}
