// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <baremetal/fin.h>
#include <baremetal/timing.h>

// Hidden CPU range-sliced helpers from src/cpu_fin.c for zero-copy HETERO
extern void bm_cpu_fin_bsm_greeks_range_f32(
    uint32_t total_n, uint32_t i0, uint32_t i1, const float *spot,
    const float *strike, const float *rate, const float *div_yield,
    const float *vol, const float *maturity, const uint8_t *is_put, float *out,
    uint32_t threads);

extern void bm_cpu_fin_implied_vol_range_f32(
    const bm_fin_iv_desc *desc, uint32_t i0, uint32_t i1, const float *price,
    const float *spot, const float *strike, const float *rate,
    const float *div_yield, const float *maturity, const uint8_t *is_put,
    float *iv_out, uint8_t *status_out, uint32_t threads);

extern bm_status bm_cpu_fin_pde_1d_range_f32(
    const bm_fin_pde1d_desc *desc, uint32_t b0, uint32_t b1,
    const bm_fin_pde1d_contract *contracts, float *price_out, float *delta_out,
    float *gamma_out, uint32_t threads);

extern bm_status bm_cpu_fin_heston_adi_range_f32(
    const bm_fin_heston_desc *desc, uint32_t b0, uint32_t b1,
    const bm_fin_heston_contract *contracts, float *price_out,
    uint32_t threads);

extern bm_status bm_cpu_fin_portfolio_var_scen_range_f32(
    const bm_fin_var_desc *desc, uint32_t s0, uint32_t s1, const float *chol_l,
    const float *mu, const float *delta, const float *gamma,
    const bm_fin_var_option *options, float *pnl_out, uint32_t hist11_out[2048],
    double *sum_pnl_out, double *sum_sq_out, uint32_t threads);

extern bm_status bm_cpu_fin_portfolio_var_finalize_f32(
    uint32_t n_scen, float alpha, const float *pnl, const uint32_t hist11[2048],
    double sum_pnl, float summary_out[4], uint32_t threads);

#define FIN_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define FIN_MAX_SCRATCH_BYTES ((size_t)2u << 30)

#define FIN_HETERO_CAL_CALLS 6u
#define FIN_HETERO_RATE_WEIGHT 0.25
#define FIN_HETERO_SNAP_RATIO 1.35
#define FIN_HETERO_OH_CAP_NS 2000000ull
#define FIN_HETERO_MIN_FRAC 0.15
#define FIN_HETERO_MAX_FRAC 0.96
#define FIN_HETERO_HYSTERESIS 0.015

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int is_buf_private(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int valid_mode(bm_fin_mode m)
{
    return m >= BM_FIN_AUTO && m <= BM_FIN_HETERO;
}

static inline int mul_ovf_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int check_buf_slice_align(id<MTLBuffer> buf, size_t off,
                                        size_t bytes, size_t align_mask)
{
    if (buf == nil || (off & align_mask) != 0u) {
        return 0;
    }
    if (off > buf.length || bytes > buf.length - off) {
        return 0;
    }
    return 1;
}

typedef struct mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} mtl_range;

static inline int mtl_ranges_overlap(mtl_range a, mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u) {
        return 0;
    }
    if (a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) {
        return (b.off - a.off) < a.len;
    }
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const mtl_range *outs, size_t n_outs,
                              const mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0u) {
            continue;
        }
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (mtl_ranges_overlap(outs[i], outs[j])) {
                return 1;
            }
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (mtl_ranges_overlap(outs[i], ins[j])) {
                return 1;
            }
        }
    }
    return 0;
}

static inline int check_tg_fit(id<MTLComputePipelineState> pso, uint32_t want)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= want;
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

static uint64_t cacheline_step_u64(uint64_t item_bytes)
{
    uint64_t r = item_bytes & 127ull;
    if (r == 0ull) {
        return 1ull;
    }
    return 128ull / gcd_u64(r, 128ull);
}

static uint64_t host_uptime_ns(void)
{
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return (s > 0.0) ? (uint64_t)(s * 1e9) : 0ull;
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
    return h;
}

// ---------------------------------------------------------------------------
// GPU Parameter Structs (Exact Host <-> MSL Layout)
// ---------------------------------------------------------------------------

typedef struct BsmP {
    uint32_t total_n;
    uint32_t i_start;
    uint32_t i_end;
    uint32_t has_div;
    uint32_t has_put;
} BsmP;

typedef struct IvP {
    uint32_t i_start;
    uint32_t i_end;
    uint32_t max_iters;
    uint32_t has_div;
    uint32_t has_put;
    uint32_t has_status;
    float tol;
    float vol_min;
    float vol_max;
} IvP;

typedef struct Pde1dP {
    uint32_t b_start;
    uint32_t b_end;
    uint32_t n_s;
    uint32_t n_t;
    uint32_t has_delta;
    uint32_t has_gamma;
} Pde1dP;

typedef struct HestonP {
    uint32_t b_start;
    uint32_t b_end;
    uint32_t n_s;
    uint32_t n_v;
    uint32_t n_t;
    uint32_t step_idx;
    float theta_cn;
    uint32_t pad0;
} HestonP;

typedef struct LsmP {
    uint32_t n_paths;
    uint32_t n_steps;
    uint32_t step_idx;
    uint32_t is_put;
    uint32_t anti;
    uint32_t n_tg;
    uint32_t seed_lo;
    uint32_t seed_hi;
    float spot;
    float strike;
    float inv_strike;
    float dt;
    float df;
    float mu_dt;
    float sig_dt;
    float pad0;
} LsmP;

typedef struct VarOptPreGpu {
    uint32_t asset_idx;
    uint32_t is_put;
    float position;
    float spot_dfq;
    float log_s_over_k;
    float drift_t;
    float inv_vst;
    float vst;
    float kd;
    float base_price;
} VarOptPreGpu;

typedef struct VarP {
    uint32_t n_scen;
    uint32_t s_start;
    uint32_t s_end;
    uint32_t n_assets;
    uint32_t n_options;
    uint32_t anti;
    uint32_t has_mu;
    uint32_t has_gamma;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t n_tg;
    uint32_t k_var;
    float alpha;
    uint32_t pad0;
} VarP;

// ---------------------------------------------------------------------------
// Metal Shading Language Source (Compiled at Runtime with MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *fin_metal_source(void)
{
    static const char src_part1[] =
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "#define FIN_INV_SQRT2   0.70710678118654752440f\n"
        "#define FIN_INV_SQRT2PI 0.39894228040143267794f\n"
        "#define FIN_INV_SQRTPI  0.56418958354775628695f\n"
        "#define FIN_SQRT2PI     2.50662827463100050242f\n"
        "\n"
        "struct BsmP {\n"
        "    uint total_n; uint i_start; uint i_end; uint has_div; uint has_put;\n"
        "};\n"
        "struct IvP {\n"
        "    uint i_start; uint i_end; uint max_iters; uint has_div; uint has_put;\n"
        "    uint has_status; float tol; float vol_min; float vol_max;\n"
        "};\n"
        "struct Pde1dContract {\n"
        "    float spot; float strike; float rate; float div_yield;\n"
        "    float vol; float maturity; float barrier; float s_min; float s_max;\n"
        "    uint is_put; uint exercise; uint barrier_type;\n"
        "};\n"
        "struct Pde1dP {\n"
        "    uint b_start; uint b_end; uint n_s; uint n_t; uint has_delta; uint has_gamma;\n"
        "};\n"
        "struct HestonContract {\n"
        "    float spot; float strike; float rate; float div_yield;\n"
        "    float v0; float kappa; float eta; float sigma_v;\n"
        "    float rho; float maturity; float v_max; float s_span;\n"
        "    uint is_put; uint exercise; uint pad0; uint pad1;\n"
        "};\n"
        "struct HestonP {\n"
        "    uint b_start; uint b_end; uint n_s; uint n_v; uint n_t;\n"
        "    uint step_idx; float theta_cn; uint pad0;\n"
        "};\n"
        "struct LsmP {\n"
        "    uint n_paths; uint n_steps; uint step_idx; uint is_put;\n"
        "    uint anti; uint n_tg; uint seed_lo; uint seed_hi;\n"
        "    float spot; float strike; float inv_strike; float dt;\n"
        "    float df; float mu_dt; float sig_dt; float pad0;\n"
        "};\n"
        "struct VarOption {\n"
        "    uint asset_idx; uint is_put; float position; float spot;\n"
        "    float strike; float rate; float div_yield; float vol;\n"
        "    float maturity; float base_price;\n"
        "};\n"
        "struct VarOptPre {\n"
        "    uint asset_idx; uint is_put; float position; float spot_dfq;\n"
        "    float log_s_over_k; float drift_t; float inv_vst; float vst;\n"
        "    float kd; float base_price;\n"
        "};\n"
        "struct VarP {\n"
        "    uint n_scen; uint s_start; uint s_end; uint n_assets;\n"
        "    uint n_options; uint anti; uint has_mu; uint has_gamma;\n"
        "    uint seed_lo; uint seed_hi; uint n_tg; uint k_var;\n"
        "    float alpha; uint pad0;\n"
        "};\n"
        "\n"
        "// ---- Baremetal <= 1 ULP math primitives (DAZ/FTZ-safe, CPU == GPU) ----\n"
        "static inline void two_sum_f1(float a, float b, thread float &s, thread float &e) {\n"
        "    float sum = a + b;\n"
        "    float v = sum - a;\n"
        "    s = sum;\n"
        "    e = (a - (sum - v)) + (b - v);\n"
        "}\n"
        "static inline float2 df_two_sum(float2 a, float2 b) {\n"
        "    float s = a.x + b.x;\n"
        "    float v = s - a.x;\n"
        "    float e = (a.x - (s - v)) + (b.x - v) + a.y + b.y;\n"
        "    float hi = s + e;\n"
        "    float lo = e - (hi - s);\n"
        "    return float2(hi, lo);\n"
        "}\n"
        "static inline float2 df_from_u32(uint v) {\n"
        "    return df_two_sum(float2(float(v & 0xffff0000u), 0.0f),\n"
        "                      float2(float(v & 0x0000ffffu), 0.0f));\n"
        "}\n"
        "static inline float2 df_mul(float2 a, float2 b) {\n"
        "    float p = a.x * b.x;\n"
        "    float e = fma(a.x, b.x, -p) + a.x * b.y + a.y * b.x;\n"
        "    float hi = p + e;\n"
        "    float lo = e - (hi - p);\n"
        "    return float2(hi, lo);\n"
        "}\n"
        "static inline float2 df_sub(float2 a, float2 b) {\n"
        "    return df_two_sum(a, float2(-b.x, -b.y));\n"
        "}\n"
        "static inline float2 df_div(float2 a, float2 b) {\n"
        "    float q1 = a.x / b.x;\n"
        "    float2 r = df_sub(a, df_mul(float2(q1, 0.0f), b));\n"
        "    float q2 = r.x / b.x;\n"
        "    return df_two_sum(float2(q1, 0.0f), float2(q2, 0.0f));\n"
        "}\n"
        "static inline float2 df_sqrt(float2 a) {\n"
        "    if (a.x <= 0.0f) return float2(0.0f, 0.0f);\n"
        "    float x0 = precise::sqrt(a.x);\n"
        "    float2 x = float2(x0, 0.0f);\n"
        "    float2 r = df_sub(a, df_mul(x, x));\n"
        "    float dx = r.x / (2.0f * x0);\n"
        "    return df_two_sum(x, float2(dx, 0.0f));\n"
        "}\n"
        "static inline float2 simd_two_sum(float2 v) {\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float oh = simd_shuffle_down(v.x, off);\n"
        "        float ol = simd_shuffle_down(v.y, off);\n"
        "        v = df_two_sum(v, float2(oh, ol));\n"
        "    }\n"
        "    return v;\n"
        "}\n"
        "\n"
        "static inline float fin_exp_norm(float x) {\n"
        "    float k = rint(x * 1.4426950408889634f);\n"
        "    float r = fma(-k, 0.693145751953125f, x);\n"
        "    r = fma(-k, 1.428606765330187045e-6f, r);\n"
        "    float r2 = r * r;\n"
        "    float p23 = fma(0x1.5554dep-3f, r, 0x1.000000p-1f);\n"
        "    float p45 = fma(0x1.120b66p-7f, r, 0x1.5554b8p-5f);\n"
        "    float poly = fma(r2, fma(r2, fma(0x1.6d7580p-10f, r2, p45), p23), r);\n"
        "    float s = as_type<float>((int(k) + 127) << 23);\n"
        "    return fma(poly, s, s);\n"
        "}\n"
        "static inline float fin_exp(float x) {\n"
        "    uint xi = as_type<uint>(x);\n"
        "    uint ax = xi & 0x7fffffffu;\n"
        "    if (ax < 0x42ad47aeu) return fin_exp_norm(x);\n"
        "    if (ax > 0x7f800000u) return x;\n"
        "    if (x >= 88.72283935546875f) return INFINITY;\n"
        "    if (x <= -87.3365478515625f) return 0.0f;\n"
        "    float k = rint(x * 1.4426950408889634f);\n"
        "    float r = fma(-k, 0.693145751953125f, x);\n"
        "    r = fma(-k, 1.428606765330187045e-6f, r);\n"
        "    float r2 = r * r;\n"
        "    float p23 = fma(0x1.5554dep-3f, r, 0x1.000000p-1f);\n"
        "    float p45 = fma(0x1.120b66p-7f, r, 0x1.5554b8p-5f);\n"
        "    float poly = fma(r2, fma(r2, fma(0x1.6d7580p-10f, r2, p45), p23), r);\n"
        "    int ki = int(k);\n"
        "    int k1 = ki >> 1; int k2 = ki - k1;\n"
        "    float s1 = as_type<float>((k1 + 127) << 23);\n"
        "    float s2 = as_type<float>((k2 + 127) << 23);\n"
        "    return fma(poly, s1, s1) * s2;\n"
        "}\n"
        "static inline float fin_log(float x) {\n"
        "    uint xi = as_type<uint>(x);\n"
        "    uint ax = xi & 0x7fffffffu;\n"
        "    if (ax == 0u) return -INFINITY;\n"
        "    if (ax > 0x7f800000u) return x;\n"
        "    if ((xi & 0x80000000u) != 0u) return NAN;\n"
        "    if (xi == 0x7f800000u) return INFINITY;\n"
        "    int e_bias = 0;\n"
        "    if (xi < 0x00800000u) {\n"
        "        uint sh = clz(xi) - 8u;\n"
        "        xi = ((xi << sh) & 0x007fffffu) | 0x3f800000u;\n"
        "        e_bias = -126 - int(sh);\n"
        "    }\n"
        "    uint tmp = xi - 0x3f3504f3u;\n"
        "    int e = (as_type<int>(tmp) >> 23) + e_bias;\n"
        "    float m = as_type<float>((tmp & 0x007fffffu) + 0x3f3504f3u);\n"
        "    float r = m - 1.0f;\n"
        "    float r2 = r * r; float r4 = r2 * r2; float r8 = r4 * r4;\n"
        "    float p0 = fma(0x1.555548p-2f, r, -0x1.fffffep-2f);\n"
        "    float p1 = fma(0x1.99a7b6p-3f, r, -0x1.0001f8p-2f);\n"
        "    float p2 = fma(0x1.22463ep-3f, r, -0x1.548f8cp-3f);\n"
        "    float p3 = fma(0x1.088b42p-3f, r, -0x1.0bb94cp-3f);\n"
        "    float poly = r2 * fma(r8, -0x1.4a4e3cp-4f, fma(r4, fma(r2, p3, p2), fma(r2, p1, p0)));\n"
        "    float ef = float(e);\n"
        "    float lo = fma(ef, 1.428606765330187045e-6f, poly);\n"
        "    float s, err;\n"
        "    two_sum_f1(ef * 0.693145751953125f, r, s, err);\n"
        "    return s + (err + lo);\n"
        "}\n"
        "static inline float fin_norm_cdf(float x) {\n"
        "    if (!isfinite(x)) return isnan(x) ? x : (x > 0.0f ? 1.0f : 0.0f);\n"
        "    float a = fabs(x) * FIN_INV_SQRT2;\n"
        "    if (a <= 0.92f) {\n"
        "        float u = a * a; float u2 = u * u; float u4 = u2 * u2;\n"
        "        float p01 = fma(0x1.ce2e24p-4f, u, -0x1.812744p-2f);\n"
        "        float p23 = fma(0x1.54df1cp-8f, u, -0x1.b810e8p-6f);\n"
        "        float p45 = fma(0x1.5f958ep-14f, u, -0x1.ab1074p-11f);\n"
        "        float pu = fma(u4, p45, fma(u2, p23, p01));\n"
        "        float erf_a = fma(a, fma(u, pu, 0x1.06eba8p-3f), a);\n"
        "        return (x >= 0.0f) ? fma(0.5f, erf_a, 0.5f) : fma(-0.5f, erf_a, 0.5f);\n"
        "    }\n"
        "    if (a < 4.0f) {\n"
        "        float t = a - 2.0f; float t2 = t * t; float t4 = t2 * t2;\n"
        "        float q01 = fma(-0x1.ac325cp-2f, t, -0x1.5d6ccap+0f);\n"
        "        float q23 = fma(-0x1.0dc22ap-6f, t, 0x1.385108p-4f);\n"
        "        float q45 = fma(-0x1.80730cp-11f, t, 0x1.d40a0ap-9f);\n"
        "        float q67 = fma(-0x1.4d8b60p-16f, t, 0x1.1bd014p-13f);\n"
        "        float ql = fma(t4, fma(t4, 0x1.b93140p-20f, fma(t2, q67, q45)), fma(t2, q23, q01));\n"
        "        float a2_hi = a * a; float a2_lo = fma(a, a, -a2_hi);\n"
        "        float ex = fin_exp_norm(ql - a2_hi);\n"
        "        float erfc_a = fma(-ex, a2_lo, ex);\n"
        "        return (x >= 0.0f) ? fma(-0.5f, erfc_a, 1.0f) : (0.5f * erfc_a);\n"
        "    }\n"
        "    if (a < 9.30f) {\n"
        "        float cf = a + 3.0f / a;\n"
        "        cf = a + 2.5f / cf; cf = a + 2.0f / cf;\n"
        "        cf = a + 1.5f / cf; cf = a + 1.0f / cf; cf = a + 0.5f / cf;\n"
        "        float a2_hi = a * a; float a2_lo = fma(a, a, -a2_hi);\n"
        "        float ex = fin_exp_norm(-a2_hi);\n"
        "        ex = fma(-ex, a2_lo, ex);\n"
        "        float erfc_a = (FIN_INV_SQRTPI * ex) / cf;\n"
        "        return (x >= 0.0f) ? fma(-0.5f, erfc_a, 1.0f) : (0.5f * erfc_a);\n"
        "    }\n"
        "    return (x >= 0.0f) ? 1.0f : 0.0f;\n"
        "}\n"
        "\n"
        "// ---- Philox4x32-10 + Box-Muller (bit-exact with CPU) ----\n"
        "static inline float bm_log_f1(float x) {\n"
        "    uint xi = as_type<uint>(x);\n"
        "    uint tmp = xi - 0x3f3504f3u;\n"
        "    int e = as_type<int>(tmp) >> 23;\n"
        "    float m = as_type<float>((tmp & 0x007fffffu) + 0x3f3504f3u);\n"
        "    float r = m - 1.0f; float r2 = r * r; float r4 = r2 * r2; float r8 = r4 * r4;\n"
        "    float p0 = fma(0x1.555548p-2f, r, -0x1.fffffep-2f);\n"
        "    float p1 = fma(0x1.99a7b6p-3f, r, -0x1.0001f8p-2f);\n"
        "    float p2 = fma(0x1.22463ep-3f, r, -0x1.548f8cp-3f);\n"
        "    float p3 = fma(0x1.088b42p-3f, r, -0x1.0bb94cp-3f);\n"
        "    float poly = r2 * fma(r8, -0x1.4a4e3cp-4f, fma(r4, fma(r2, p3, p2), fma(r2, p1, p0)));\n"
        "    float ef = float(e);\n"
        "    float lo = fma(ef, 1.428606765330187045e-6f, poly);\n"
        "    return fma(ef, 0.693145751953125f, r + lo);\n"
        "}\n"
        "static inline void bm_sincospi2(float u, thread float &sn, thread float &cs) {\n"
        "    float u4 = u * 4.0f;\n"
        "    float qf = rint(u4);\n"
        "    uint q = uint(int(qf));\n"
        "    float t = u4 - qf; float t2 = t * t; float t4 = t2 * t2;\n"
        "    float s01 = fma(t2, -0x1.4abbcep-1f, 0x1.921fb6p+0f);\n"
        "    float s23 = fma(t2, -0x1.32ca9ep-8f, 0x1.466bbap-4f);\n"
        "    float sr = t * fma(t4, fma(t4, 0x1.4bc87ap-13f, s23), s01);\n"
        "    float c01 = fma(t2, 0x1.03c1f0p-2f, -0x1.3bd3ccp+0f);\n"
        "    float c23 = fma(t2, 0x1.e1ece8p-11f, -0x1.55d3c2p-6f);\n"
        "    float cr = fma(t2, fma(t4, fma(t4, -0x1.a20280p-16f, c23), c01), 1.0f);\n"
        "    bool sw = (q & 1u) != 0u;\n"
        "    uint s_neg = (q & 2u) << 30;\n"
        "    uint c_neg = ((q + 1u) & 2u) << 30;\n"
        "    sn = as_type<float>(as_type<uint>(sw ? cr : sr) ^ s_neg);\n"
        "    cs = as_type<float>(as_type<uint>(sw ? sr : cr) ^ c_neg);\n"
        "}\n"
        "static inline float4 philox_normals4(uint c0, uint c1, uint tag, uint k0, uint k1) {\n"
        "    uint c2 = tag, c3 = 0u;\n"
        "    for (int s = 0; s < 10; s++) {\n"
        "        ulong p0 = ulong(0xD2511F53u) * ulong(c0);\n"
        "        ulong p1 = ulong(0xCD9E8D57u) * ulong(c2);\n"
        "        uint n0 = uint(p1 >> 32) ^ c1 ^ k0;\n"
        "        uint n1 = uint(p1);\n"
        "        uint n2 = uint(p0 >> 32) ^ c3 ^ k1;\n"
        "        uint n3 = uint(p0);\n"
        "        c0 = n0; c1 = n1; c2 = n2; c3 = n3;\n"
        "        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;\n"
        "    }\n"
        "    float u0 = fma(float(c0 >> 9), 0x1.0p-23f, 0x1.0p-24f);\n"
        "    float u1 = fma(float(c1 >> 9), 0x1.0p-23f, 0x1.0p-24f);\n"
        "    float u2 = fma(float(c2 >> 9), 0x1.0p-23f, 0x1.0p-24f);\n"
        "    float u3 = fma(float(c3 >> 9), 0x1.0p-23f, 0x1.0p-24f);\n"
        "    float r0 = precise::sqrt(-2.0f * bm_log_f1(u0));\n"
        "    float r1 = precise::sqrt(-2.0f * bm_log_f1(u2));\n"
        "    float s0, cs0, s1, cs1;\n"
        "    bm_sincospi2(u1, s0, cs0);\n"
        "    bm_sincospi2(u3, s1, cs1);\n"
        "    return float4(r0 * cs0, r0 * s0, r1 * cs1, r1 * s1);\n"
        "}\n"
        "static inline uint float_order_key(float x) {\n"
        "    uint b = as_type<uint>(x);\n"
        "    if (b == 0x80000000u) b = 0u;\n"
        "    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);\n"
        "}\n"
        "static inline float order_key_to_float(uint k) {\n"
        "    uint b = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;\n"
        "    return as_type<float>(b);\n"
        "}\n"
        "\n"
        "// ---- Pillar 1A: Batched BSM + 5 Exact Greeks (128B scalar coalesced) ----\n"
        "kernel void fin_bsm_greeks(\n"
        "    device const float *spot [[buffer(0)]],\n"
        "    device const float *strike [[buffer(1)]],\n"
        "    device const float *rate [[buffer(2)]],\n"
        "    device const float *div_y [[buffer(3)]],\n"
        "    device const float *vol_b [[buffer(4)]],\n"
        "    device const float *mat_b [[buffer(5)]],\n"
        "    device const uchar *put_b [[buffer(6)]],\n"
        "    device float *out [[buffer(7)]],\n"
        "    constant BsmP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint i = P.i_start + gid;\n"
        "    if (i >= P.i_end) return;\n"
        "    ulong N = ulong(P.total_n);\n"
        "    float s = spot[i], k = strike[i], r = rate[i];\n"
        "    float q = P.has_div ? div_y[i] : 0.0f;\n"
        "    float v = vol_b[i], t = mat_b[i];\n"
        "    if (!isfinite(s) || !isfinite(k) || !isfinite(r) || !isfinite(q) ||\n"
        "        !isfinite(v) || !isfinite(t) || !(s > 0.0f) || !(k > 0.0f) ||\n"
        "        !(v > 0.0f) || !(t > 0.0f)) {\n"
        "        out[i] = NAN; out[N + i] = NAN; out[2ul * N + i] = NAN;\n"
        "        out[3ul * N + i] = NAN; out[4ul * N + i] = NAN; out[5ul * N + i] = NAN;\n"
        "        return;\n"
        "    }\n"
        "    float sqrt_t = precise::sqrt(t);\n"
        "    float vst = v * sqrt_t;\n"
        "    float d1 = fma(r - q + 0.5f * v * v, t, fin_log(s) - fin_log(k)) / vst;\n"
        "    float d2 = d1 - vst;\n"
        "    float df_q = fin_exp(-q * t);\n"
        "    float df_r = fin_exp(-r * t);\n"
        "    float sd = s * df_q;\n"
        "    float kd = k * df_r;\n"
        "    float pdf1 = FIN_INV_SQRT2PI * fin_exp(-0.5f * d1 * d1);\n"
        "    float sd_pdf1 = sd * pdf1;\n"
        "    float gam = (df_q * pdf1) / (s * vst);\n"
        "    float veg = sd_pdf1 * sqrt_t;\n"
        "    float theta_core = -(sd_pdf1 * v) / (2.0f * sqrt_t);\n"
        "    bool put = P.has_put ? (put_b[i] != 0u) : false;\n"
        "    float sd1 = put ? -d1 : d1;\n"
        "    float sd2 = put ? -d2 : d2;\n"
        "    float n1 = fin_norm_cdf(sd1);\n"
        "    float n2 = fin_norm_cdf(sd2);\n"
        "    float sdn1 = sd * n1;\n"
        "    float kdn2 = kd * n2;\n"
        "    float pr = put ? (kdn2 - sdn1) : (sdn1 - kdn2);\n"
        "    float dl = put ? (-df_q * n1) : (df_q * n1);\n"
        "    float adj = q * sdn1 - r * kdn2;\n"
        "    float th = put ? (theta_core - adj) : (theta_core + adj);\n"
        "    float rh = put ? (-kdn2 * t) : (kdn2 * t);\n"
        "    out[i] = pr;\n"
        "    out[N + i] = dl;\n"
        "    out[2ul * N + i] = gam;\n"
        "    out[3ul * N + i] = veg;\n"
        "    out[4ul * N + i] = th;\n"
        "    out[5ul * N + i] = rh;\n"
        "}\n"
        "\n"
        "// ---- Pillar 1B: Safeguarded Halley / Log-Price Implied Volatility ----\n"
        "static inline void bsm_otm_g(float sd, float kd, float x, float sqrt_t,\n"
        "                             float vol, bool otm_put, thread float &po,\n"
        "                             thread float &vo, thread float &d12) {\n"
        "    float vst = vol * sqrt_t;\n"
        "    float d1 = x / vst + 0.5f * vst;\n"
        "    float d2 = d1 - vst;\n"
        "    float pdf1 = FIN_INV_SQRT2PI * fin_exp(-0.5f * d1 * d1);\n"
        "    vo = sd * pdf1 * sqrt_t;\n"
        "    d12 = d1 * d2;\n"
        "    if (otm_put) {\n"
        "        po = max(fma(kd, fin_norm_cdf(-d2), -sd * fin_norm_cdf(-d1)), 0.0f);\n"
        "    } else {\n"
        "        po = max(fma(sd, fin_norm_cdf(d1), -kd * fin_norm_cdf(d2)), 0.0f);\n"
        "    }\n"
        "}\n"
        "kernel void fin_implied_vol(\n"
        "    device const float *price_b [[buffer(0)]],\n"
        "    device const float *spot_b [[buffer(1)]],\n"
        "    device const float *strike_b [[buffer(2)]],\n"
        "    device const float *rate_b [[buffer(3)]],\n"
        "    device const float *div_b [[buffer(4)]],\n"
        "    device const float *mat_b [[buffer(5)]],\n"
        "    device const uchar *put_b [[buffer(6)]],\n"
        "    device float *iv_out [[buffer(7)]],\n"
        "    device uchar *status_out [[buffer(8)]],\n"
        "    constant IvP &P [[buffer(9)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint i = P.i_start + gid;\n"
        "    if (i >= P.i_end) return;\n"
        "    float pr = price_b[i], s = spot_b[i], k = strike_b[i], r = rate_b[i];\n"
        "    float q = P.has_div ? div_b[i] : 0.0f;\n"
        "    float t = mat_b[i];\n"
        "    bool put = P.has_put ? (put_b[i] != 0u) : false;\n"
        "    if (!isfinite(pr) || !isfinite(s) || !isfinite(k) || !isfinite(r) ||\n"
        "        !isfinite(q) || !isfinite(t)) {\n"
        "        iv_out[i] = NAN;\n"
        "        if (P.has_status) status_out[i] = 2u;\n"
        "        return;\n"
        "    }\n"
        "    if (!(s > 0.0f) || !(k > 0.0f) || !(t > 0.0f) || pr < 0.0f) {\n"
        "        iv_out[i] = 0.0f;\n"
        "        if (P.has_status) status_out[i] = 1u;\n"
        "        return;\n"
        "    }\n"
        "    float sd = s * fin_exp(-q * t);\n"
        "    float kd = k * fin_exp(-r * t);\n"
        "    if (!isfinite(sd) || !isfinite(kd) || !(sd > 0.0f) || !(kd > 0.0f)) {\n"
        "        iv_out[i] = 0.0f;\n"
        "        if (P.has_status) status_out[i] = 1u;\n"
        "        return;\n"
        "    }\n"
        "    float intr = put ? max(kd - sd, 0.0f) : max(sd - kd, 0.0f);\n"
        "    float up = put ? kd : sd;\n"
        "    float tv = pr - intr;\n"
        "    if (!(tv > 0.0f) || !(pr < up)) {\n"
        "        iv_out[i] = 0.0f;\n"
        "        if (P.has_status) status_out[i] = 1u;\n"
        "        return;\n"
        "    }\n"
        "    float sc = max(sd, kd);\n"
        "    float tol_abs = P.tol * max(sc, 1e-30f);\n"
        "    float tol_it = min(tol_abs, max(P.tol * tv, 1e-7f * sc));\n"
        "    bool otm_put = (sd > kd);\n"
        "    float x = fin_log(sd) - fin_log(kd);\n"
        "    float sqrt_t = precise::sqrt(t);\n"
        "    float p_lo, v_lo, d_lo;\n"
        "    bsm_otm_g(sd, kd, x, sqrt_t, P.vol_min, otm_put, p_lo, v_lo, d_lo);\n"
        "    if (tv < p_lo) {\n"
        "        if (p_lo - tv <= tol_abs) { iv_out[i] = P.vol_min; if (P.has_status) status_out[i] = 0u; }\n"
        "        else { iv_out[i] = 0.0f; if (P.has_status) status_out[i] = 1u; }\n"
        "        return;\n"
        "    }\n"
        "    float p_hi, v_hi, d_hi;\n"
        "    bsm_otm_g(sd, kd, x, sqrt_t, P.vol_max, otm_put, p_hi, v_hi, d_hi);\n"
        "    if (tv > p_hi) {\n"
        "        if (tv - p_hi <= tol_abs) { iv_out[i] = P.vol_max; if (P.has_status) status_out[i] = 0u; }\n"
        "        else { iv_out[i] = 0.0f; if (P.has_status) status_out[i] = 1u; }\n"
        "        return;\n"
        "    }\n"
        "    float lo = P.vol_min, hi = P.vol_max;\n"
        "    float ax = fabs(x);\n"
        "    float sig_mid = clamp(precise::sqrt((2.0f * ax) / t), lo, hi);\n"
        "    bool use_log = false; float log_tgt = 0.0f;\n"
        "    float sigma = 0.5f * (lo + hi);\n"
        "    if (ax > 1e-4f && sig_mid > lo && sig_mid < hi) {\n"
        "        float pi, vi, di;\n"
        "        bsm_otm_g(sd, kd, x, sqrt_t, sig_mid, otm_put, pi, vi, di);\n"
        "        if (pi < tv) {\n"
        "            lo = sig_mid;\n"
        "            float bg = (FIN_SQRT2PI / sqrt_t) * (tv / sc);\n"
        "            sigma = max(sig_mid, bg);\n"
        "            if (!(sigma > lo && sigma < hi)) sigma = 0.5f * (lo + hi);\n"
        "        } else {\n"
        "            hi = sig_mid;\n"
        "            use_log = true; log_tgt = fin_log(tv);\n"
        "            float lr = max(2.0f * (fin_log(sc) - log_tgt), 0.5f);\n"
        "            float g0 = ax / (sqrt_t * precise::sqrt(lr));\n"
        "            sigma = (g0 > lo && g0 < hi) ? g0 : (0.5f * (lo + hi));\n"
        "        }\n"
        "    } else {\n"
        "        float bg = (FIN_SQRT2PI / sqrt_t) * (tv / sc);\n"
        "        sigma = (bg > lo && bg < hi) ? bg : (0.5f * (lo + hi));\n"
        "        if (tv < 1e-3f * sc && ax > 0.1f) { use_log = true; log_tgt = fin_log(tv); }\n"
        "    }\n"
        "    for (uint it = 0u; it < P.max_iters; it++) {\n"
        "        float p, vg, d12;\n"
        "        bsm_otm_g(sd, kd, x, sqrt_t, sigma, otm_put, p, vg, d12);\n"
        "        float diff = p - tv;\n"
        "        if (diff < 0.0f) lo = max(lo, sigma); else hi = min(hi, sigma);\n"
        "        if (fabs(diff) <= tol_it || (hi - lo) <= 1e-6f * max(1.0f, sigma)) break;\n"
        "        float ds;\n"
        "        if (use_log && p > 1e-36f && vg > 1e-36f) {\n"
        "            float g = fin_log(p) - log_tgt;\n"
        "            float gp = vg / p;\n"
        "            float h = g / gp;\n"
        "            float denom = 1.0f - 0.5f * h * ((d12 / sigma) - gp);\n"
        "            ds = (denom > 0.25f && denom < 4.0f) ? (-h / denom) : (-h);\n"
        "        } else if (vg > 1e-36f) {\n"
        "            float h = diff / vg;\n"
        "            float denom = 1.0f - 0.5f * h * (d12 / sigma);\n"
        "            ds = (denom > 0.25f && denom < 4.0f) ? (-h / denom) : (-h);\n"
        "        } else {\n"
        "            ds = 0.5f * (lo + hi) - sigma;\n"
        "        }\n"
        "        float cand = sigma + ds;\n"
        "        if (!isfinite(cand) || !(cand > lo && cand < hi)) cand = 0.5f * (lo + hi);\n"
        "        float mv = fabs(cand - sigma);\n"
        "        sigma = cand;\n"
        "        if (mv <= 1e-7f * max(1.0f, sigma) && fabs(diff) <= tol_abs) break;\n"
        "    }\n"
        "    iv_out[i] = sigma;\n"
        "    if (P.has_status) status_out[i] = 0u;\n"
        "}\n"
        "\n"
        "// ---- Shared 32-thread SIMDgroup Parallel Block-Thomas + PCR Solver ----\n"
        "// Solves tridiagonal system of length m >= 64 stored in tg_a/tg_b/tg_c/tg_r\n"
        "// (overwriting tg_a/tg_c/tg_r and storing solution into tg_x[0..m-1]).\n"
        "static inline void sg_tridiag_solve_tg(\n"
        "    uint m, uint sid,\n"
        "    threadgroup float *tg_a, threadgroup float *tg_b,\n"
        "    threadgroup float *tg_c, threadgroup float *tg_r,\n"
        "    threadgroup float *tg_x) {\n"
        "    uint i0 = (sid * m) >> 5;\n"
        "    uint i1 = ((sid + 1u) * m) >> 5;\n"
        "    // Forward elimination inside [i0, i1)\n"
        "    float inv0 = 1.0f / tg_b[i0];\n"
        "    float ap = tg_a[i0] * inv0;\n"
        "    float cp = tg_c[i0] * inv0;\n"
        "    float rp = tg_r[i0] * inv0;\n"
        "    tg_a[i0] = ap; tg_c[i0] = cp; tg_r[i0] = rp;\n"
        "    for (uint i = i0 + 1u; i < i1; i++) {\n"
        "        float ai = tg_a[i];\n"
        "        float invd = 1.0f / (tg_b[i] - ai * cp);\n"
        "        ap = (-ai * ap) * invd;\n"
        "        cp = tg_c[i] * invd;\n"
        "        rp = (tg_r[i] - ai * rp) * invd;\n"
        "        tg_a[i] = ap; tg_c[i] = cp; tg_r[i] = rp;\n"
        "    }\n"
        "    float a_last = ap, c_last = cp, r_last = rp;\n"
        "    // Backward elimination on [i0, i1 - 2] (requires len >= 2, i.e. m >= 64)\n"
        "    float aa = tg_a[i1 - 2u];\n"
        "    float ww = tg_c[i1 - 2u];\n"
        "    float rr = tg_r[i1 - 2u];\n"
        "    for (uint k = i1 - 2u; k > i0; k--) {\n"
        "        uint p = k - 1u;\n"
        "        float c_p = tg_c[p];\n"
        "        aa = tg_a[p] - c_p * aa;\n"
        "        ww = -c_p * ww;\n"
        "        rr = tg_r[p] - c_p * rr;\n"
        "        tg_a[p] = aa; tg_c[p] = ww; tg_r[p] = rr;\n"
        "    }\n"
        "    // Interface 32x32 tridiagonal system\n"
        "    float na = simd_shuffle_down(aa, 1u);\n"
        "    float nw = simd_shuffle_down(ww, 1u);\n"
        "    float nr = simd_shuffle_down(rr, 1u);\n"
        "    float A_if = a_last;\n"
        "    float B_if = (sid < 31u) ? (1.0f - c_last * na) : 1.0f;\n"
        "    float C_if = (sid < 31u) ? (-c_last * nw) : 0.0f;\n"
        "    float R_if = (sid < 31u) ? (r_last - c_last * nr) : r_last;\n"
        "    for (uint off = 1u; off < 32u; off <<= 1u) {\n"
        "        float al = simd_shuffle_up(A_if, off);\n"
        "        float bl = simd_shuffle_up(B_if, off);\n"
        "        float cl = simd_shuffle_up(C_if, off);\n"
        "        float rl = simd_shuffle_up(R_if, off);\n"
        "        float ar = simd_shuffle_down(A_if, off);\n"
        "        float br = simd_shuffle_down(B_if, off);\n"
        "        float cr = simd_shuffle_down(C_if, off);\n"
        "        float rr2 = simd_shuffle_down(R_if, off);\n"
        "        float k1 = (sid >= off) ? (A_if / bl) : 0.0f;\n"
        "        float k2 = (sid + off < 32u) ? (C_if / br) : 0.0f;\n"
        "        float nA = (sid >= off) ? (-k1 * al) : 0.0f;\n"
        "        float nC = (sid + off < 32u) ? (-k2 * cr) : 0.0f;\n"
        "        float nB = B_if - ((sid >= off) ? (k1 * cl) : 0.0f)\n"
        "                        - ((sid + off < 32u) ? (k2 * ar) : 0.0f);\n"
        "        float nR = R_if - ((sid >= off) ? (k1 * rl) : 0.0f)\n"
        "                        - ((sid + off < 32u) ? (k2 * rr2) : 0.0f);\n"
        "        A_if = nA; B_if = nB; C_if = nC; R_if = nR;\n"
        "    }\n"
        "    float X_self = R_if / B_if;\n"
        "    float X_left = simd_shuffle_up(X_self, 1u);\n"
        "    if (sid == 0u) X_left = 0.0f;\n"
        "    tg_x[i1 - 1u] = X_self;\n"
        "    for (uint i = i0; i + 1u < i1; i++) {\n"
        "        tg_x[i] = tg_r[i] - tg_a[i] * X_left - tg_c[i] * X_self;\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Pillar 2: Batched 1D CN + Rannacher PDE (TG-Resident <= 1024) ----\n"
        "static inline void pde1d_bc_g(Pde1dContract c, float s_lo, float s_hi,\n"
        "                              float tau, thread float &bc_lo, thread float &bc_hi) {\n"
        "    float df_r = fin_exp(-c.rate * tau);\n"
        "    float df_q = fin_exp(-c.div_yield * tau);\n"
        "    if (c.barrier_type == 1u || c.is_put == 0u) {\n"
        "        bc_lo = 0.0f;\n"
        "    } else {\n"
        "        float a = max(c.strike * df_r - s_lo * df_q, 0.0f);\n"
        "        if (c.exercise == 1u) a = max(a, max(c.strike - s_lo, 0.0f));\n"
        "        bc_lo = a;\n"
        "    }\n"
        "    if (c.barrier_type == 2u || c.is_put != 0u) {\n"
        "        bc_hi = 0.0f;\n"
        "    } else {\n"
        "        float a = max(s_hi * df_q - c.strike * df_r, 0.0f);\n"
        "        if (c.exercise == 1u) a = max(a, max(s_hi - c.strike, 0.0f));\n"
        "        bc_hi = a;\n"
        "    }\n"
        "}\n"
        "kernel void fin_pde1d_sg(\n"
        "    device const Pde1dContract *contracts [[buffer(0)]],\n"
        "    device float *price_out [[buffer(1)]],\n"
        "    device float *delta_out [[buffer(2)]],\n"
        "    device float *gamma_out [[buffer(3)]],\n"
        "    constant Pde1dP &P [[buffer(4)]],\n"
        "    threadgroup float *tg_mem [[threadgroup(0)]],\n"
        "    uint tgp [[threadgroup_position_in_grid]],\n"
        "    uint sid [[thread_index_in_simdgroup]]) {\n"
        "    uint b = P.b_start + tgp;\n"
        "    if (b >= P.b_end) return;\n"
        "    Pde1dContract c = contracts[b];\n"
        "    if ((c.barrier_type == 1u && c.spot <= c.barrier) ||\n"
        "        (c.barrier_type == 2u && c.spot >= c.barrier)) {\n"
        "        if (sid == 0u) {\n"
        "            price_out[b] = 0.0f;\n"
        "            if (P.has_delta) delta_out[b] = 0.0f;\n"
        "            if (P.has_gamma) gamma_out[b] = 0.0f;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    const uint ns = P.n_s;\n"
        "    const uint m = ns - 2u;\n"
        "    // Dynamic TG SRAM: 7 * ns * 4 B (7 KiB @ 256, 14 KiB @ 512, 28 KiB @ 1024)\n"
        "    threadgroup float *tg_V = tg_mem;\n"
        "    threadgroup float *tg_pay = tg_V + ns;\n"
        "    threadgroup float *tg_a = tg_pay + ns;\n"
        "    threadgroup float *tg_b = tg_a + ns;\n"
        "    threadgroup float *tg_c = tg_b + ns;\n"
        "    threadgroup float *tg_r = tg_c + ns;\n"
        "    threadgroup float *tg_rhs0 = tg_r + ns;\n"
        "\n"
        "    float x0 = fin_log(c.spot), xk = fin_log(c.strike);\n"
        "    float mu = c.rate - c.div_yield - 0.5f * c.vol * c.vol;\n"
        "    float w = max(5.5f * c.vol * precise::sqrt(c.maturity), 0.5f);\n"
        "    float xlo = min(x0, xk) - w - max(-mu * c.maturity, 0.0f);\n"
        "    float xhi = max(x0, xk) + w + max(mu * c.maturity, 0.0f);\n"
        "    if (c.s_min > 0.0f) xlo = fin_log(c.s_min);\n"
        "    if (c.s_max > 0.0f) xhi = fin_log(c.s_max);\n"
        "    if (c.barrier_type == 1u) xlo = fin_log(c.barrier);\n"
        "    else if (c.barrier_type == 2u) xhi = fin_log(c.barrier);\n"
        "    float dx = (xhi - xlo) / float(ns - 1u);\n"
        "    float inv_dx = 1.0f / dx;\n"
        "    float dt = c.maturity / float(P.n_t);\n"
        "    float alpha = 0.5f * c.vol * c.vol * inv_dx * inv_dx;\n"
        "    float beta = 0.5f * mu * inv_dx;\n"
        "    float l_op, d_op, u_op;\n"
        "    if (fabs(beta) <= alpha) {\n"
        "        l_op = alpha - beta; d_op = -2.0f * alpha - c.rate; u_op = alpha + beta;\n"
        "    } else if (mu >= 0.0f) {\n"
        "        l_op = alpha; u_op = alpha + mu * inv_dx; d_op = -2.0f * alpha - mu * inv_dx - c.rate;\n"
        "    } else {\n"
        "        l_op = alpha - mu * inv_dx; u_op = alpha; d_op = -2.0f * alpha + mu * inv_dx - c.rate;\n"
        "    }\n"
        "    float s_lo = fin_exp(xlo), s_hi = fin_exp(xhi);\n"
        "    for (uint i = sid; i < ns; i += 32u) {\n"
        "        float si = fin_exp(xlo + float(i) * dx);\n"
        "        float p = c.is_put ? max(c.strike - si, 0.0f) : max(si - c.strike, 0.0f);\n"
        "        if (i == 0u && c.barrier_type == 1u) p = 0.0f;\n"
        "        if (i + 1u == ns && c.barrier_type == 2u) p = 0.0f;\n"
        "        tg_pay[i] = p; tg_V[i] = p;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint total_steps = P.n_t + 1u;\n"
        "    float tau = 0.0f;\n"
        "    for (uint st = 0u; st < total_steps; st++) {\n"
        "        bool is_ran = (st < 2u);\n"
        "        float sdt = is_ran ? (0.5f * dt) : dt;\n"
        "        float th = is_ran ? 1.0f : 0.5f;\n"
        "        tau += sdt;\n"
        "        float a = -th * sdt * l_op;\n"
        "        float bd = 1.0f - th * sdt * d_op;\n"
        "        float cu = -th * sdt * u_op;\n"
        "        float bc_lo, bc_hi;\n"
        "        pde1d_bc_g(c, s_lo, s_hi, tau, bc_lo, bc_hi);\n"
        "        float w_ex = is_ran ? 0.0f : ((1.0f - th) * sdt);\n"
        "        float ra = w_ex * l_op;\n"
        "        float rr = 1.0f - w_ex * c.rate;\n"
        "        float rc = w_ex * u_op;\n"
        "        for (uint k = sid; k < m; k += 32u) {\n"
        "            float vc = tg_V[k + 1u];\n"
        "            float rv = is_ran ? vc\n"
        "                              : fma(rr, vc, fma(ra, tg_V[k] - vc, rc * (tg_V[k + 2u] - vc)));\n"
        "            if (k == 0u) rv -= a * bc_lo;\n"
        "            if (k + 1u == m) rv -= cu * bc_hi;\n"
        "            tg_rhs0[k] = rv;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sid == 0u) { tg_V[0] = bc_lo; tg_V[ns - 1u] = bc_hi; }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (m < 64u) {\n"
        "            if (sid == 0u) {\n"
        "                if (c.exercise == 1u && c.barrier_type == 0u) {\n"
        "                    if (c.is_put) {\n"
        "                        tg_b[m - 1u] = bd; tg_r[m - 1u] = tg_rhs0[m - 1u];\n"
        "                        for (uint k = m - 1u; k > 0u; k--) {\n"
        "                            float mult = cu / tg_b[k];\n"
        "                            tg_b[k - 1u] = bd - mult * a;\n"
        "                            tg_r[k - 1u] = tg_rhs0[k - 1u] - mult * tg_r[k];\n"
        "                        }\n"
        "                        float pv = max(tg_pay[1], tg_r[0] / tg_b[0]);\n"
        "                        tg_V[1] = pv;\n"
        "                        for (uint k = 1u; k < m; k++) {\n"
        "                            pv = max(tg_pay[k + 1u], (tg_r[k] - a * pv) / tg_b[k]);\n"
        "                            tg_V[k + 1u] = pv;\n"
        "                        }\n"
        "                    } else {\n"
        "                        tg_b[0] = bd; tg_r[0] = tg_rhs0[0];\n"
        "                        for (uint k = 1u; k < m; k++) {\n"
        "                            float mult = a / tg_b[k - 1u];\n"
        "                            tg_b[k] = bd - mult * cu;\n"
        "                            tg_r[k] = tg_rhs0[k] - mult * tg_r[k - 1u];\n"
        "                        }\n"
        "                        float nv = max(tg_pay[m], tg_r[m - 1u] / tg_b[m - 1u]);\n"
        "                        tg_V[m] = nv;\n"
        "                        for (uint k = m - 1u; k > 0u; k--) {\n"
        "                            nv = max(tg_pay[k], (tg_r[k - 1u] - cu * nv) / tg_b[k - 1u]);\n"
        "                            tg_V[k] = nv;\n"
        "                        }\n"
        "                    }\n"
        "                } else if (c.exercise == 1u) {\n"
        "                    for (int hit = 0; hit < 16; hit++) {\n"
        "                        bool ch = false; float pc = 0.0f, pr2 = 0.0f;\n"
        "                        for (uint k = 0u; k < m; k++) {\n"
        "                            float vl = tg_V[k], vr = tg_V[k + 2u];\n"
        "                            float rk_full = tg_rhs0[k] + (k == 0u ? a * bc_lo : 0.0f) + (k + 1u == m ? cu * bc_hi : 0.0f);\n"
        "                            bool act = fma(a, vl, fma(bd, tg_pay[k + 1u], cu * vr)) > rk_full;\n"
        "                            float ak = act ? 0.0f : a, bk = act ? 1.0f : bd, ck = act ? 0.0f : cu;\n"
        "                            float rk = act ? tg_pay[k + 1u] : tg_rhs0[k];\n"
        "                            float invd = 1.0f / (bk - ak * pc);\n"
        "                            pc = ck * invd; pr2 = (rk - ak * pr2) * invd;\n"
        "                            tg_c[k] = pc; tg_r[k] = pr2;\n"
        "                        }\n"
        "                        float nv = tg_r[m - 1u];\n"
        "                        if (fabs(nv - tg_V[m]) > 1e-6f * max(1.0f, fabs(nv))) ch = true;\n"
        "                        tg_V[m] = nv;\n"
        "                        for (uint k = m - 1u; k > 0u; k--) {\n"
        "                            nv = tg_r[k - 1u] - tg_c[k - 1u] * nv;\n"
        "                            if (fabs(nv - tg_V[k]) > 1e-6f * max(1.0f, fabs(nv))) ch = true;\n"
        "                            tg_V[k] = nv;\n"
        "                        }\n"
        "                        if (!ch) break;\n"
        "                    }\n"
        "                } else {\n"
        "                    float pc = 0.0f, pr2 = 0.0f;\n"
        "                    for (uint k = 0u; k < m; k++) {\n"
        "                        float invd = 1.0f / (bd - a * pc);\n"
        "                        pc = cu * invd; pr2 = (tg_rhs0[k] - a * pr2) * invd;\n"
        "                        tg_c[k] = pc; tg_r[k] = pr2;\n"
        "                    }\n"
        "                    float nv = tg_r[m - 1u]; tg_V[m] = nv;\n"
        "                    for (uint k = m - 1u; k > 0u; k--) {\n"
        "                        nv = tg_r[k - 1u] - tg_c[k - 1u] * nv; tg_V[k] = nv;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        } else if (c.exercise == 0u) {\n"
        "            for (uint k = sid; k < m; k += 32u) {\n"
        "                tg_a[k] = (k == 0u) ? 0.0f : a;\n"
        "                tg_b[k] = bd;\n"
        "                tg_c[k] = (k + 1u == m) ? 0.0f : cu;\n"
        "                tg_r[k] = tg_rhs0[k];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            sg_tridiag_solve_tg(m, sid, tg_a, tg_b, tg_c, tg_r, tg_V + 1);\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        } else {\n"
        "            // Exact parallel Howard Policy Iteration (1 solve/step when free boundary holds)\n"
        "            uint prev_act = 0u;\n"
        "            for (int hit = 0; hit < 16; hit++) {\n"
        "                uint cur_act = 0u;\n"
        "                uint bit = 1u;\n"
        "                for (uint k = sid; k < m; k += 32u) {\n"
        "                    float vl = tg_V[k], vr = tg_V[k + 2u];\n"
        "                    float rk_full = tg_rhs0[k] + (k == 0u ? a * bc_lo : 0.0f)\n"
        "                                               + (k + 1u == m ? cu * bc_hi : 0.0f);\n"
        "                    bool act = fma(a, vl, fma(bd, tg_pay[k + 1u], cu * vr)) > rk_full;\n"
        "                    if (act) cur_act |= bit;\n"
        "                    bit <<= 1u;\n"
        "                }\n"
        "                if (hit > 0 && !simd_any(cur_act != prev_act)) break;\n"
        "                prev_act = cur_act;\n"
        "                bit = 1u;\n"
        "                for (uint k = sid; k < m; k += 32u) {\n"
        "                    bool act = (cur_act & bit) != 0u;\n"
        "                    bit <<= 1u;\n"
        "                    tg_a[k] = (act || k == 0u) ? 0.0f : a;\n"
        "                    tg_b[k] = act ? 1.0f : bd;\n"
        "                    tg_c[k] = (act || k + 1u == m) ? 0.0f : cu;\n"
        "                    tg_r[k] = act ? tg_pay[k + 1u] : tg_rhs0[k];\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                sg_tridiag_solve_tg(m, sid, tg_a, tg_b, tg_c, tg_r, tg_b);\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint k = sid; k < m; k += 32u) {\n"
        "                    tg_V[k + 1u] = tg_b[k];\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    if (sid == 0u) {\n"
        "        float u_pos = (x0 - xlo) * inv_dx;\n"
        "        int idx = int(clamp(floor(u_pos), 0.0f, float(ns - 2u)));\n"
        "        float t = clamp(u_pos - float(idx), 0.0f, 1.0f);\n"
        "        float val, dv_dx, d2v_dx2;\n"
        "        if (idx >= 1 && idx <= int(ns) - 3) {\n"
        "            float y0 = tg_V[idx - 1], y1 = tg_V[idx], y2 = tg_V[idx + 1], y3 = tg_V[idx + 2];\n"
        "            val = (-t * (t - 1.0f) * (t - 2.0f) * (1.0f / 6.0f)) * y0\n"
        "                + ((t + 1.0f) * (t - 1.0f) * (t - 2.0f) * 0.5f) * y1\n"
        "                + (-(t + 1.0f) * t * (t - 2.0f) * 0.5f) * y2\n"
        "                + ((t + 1.0f) * t * (t - 1.0f) * (1.0f / 6.0f)) * y3;\n"
        "            dv_dx = (-(3.0f * t * t - 6.0f * t + 2.0f) * (1.0f / 6.0f) * y0\n"
        "                   +  (3.0f * t * t - 4.0f * t - 1.0f) * 0.5f * y1\n"
        "                   -  (3.0f * t * t - 2.0f * t - 2.0f) * 0.5f * y2\n"
        "                   +  (3.0f * t * t - 1.0f) * (1.0f / 6.0f) * y3) * inv_dx;\n"
        "            d2v_dx2 = (-(t - 1.0f) * y0 + (3.0f * t - 2.0f) * y1\n"
        "                      - (3.0f * t - 1.0f) * y2 + t * y3) * inv_dx * inv_dx;\n"
        "        } else {\n"
        "            float y1 = tg_V[idx], y2 = tg_V[idx + 1];\n"
        "            val = fma(t, y2 - y1, y1);\n"
        "            dv_dx = (y2 - y1) * inv_dx;\n"
        "            d2v_dx2 = ((idx == 0) ? (tg_V[2] - 2.0f * tg_V[1] + tg_V[0])\n"
        "                                  : (tg_V[ns - 1u] - 2.0f * tg_V[ns - 2u] + tg_V[ns - 3u])) * inv_dx * inv_dx;\n"
        "        }\n"
        "        price_out[b] = val;\n"
        "        if (P.has_delta) delta_out[b] = dv_dx / c.spot;\n"
        "        if (P.has_gamma) gamma_out[b] = (d2v_dx2 - dv_dx) / (c.spot * c.spot);\n"
        "    }\n"
        "}\n"
        "\n"
        "// General 1D PDE kernel for n_s in (1024, 4096] using device scratch\n"
        "kernel void fin_pde1d_gen(\n"
        "    device const Pde1dContract *contracts [[buffer(0)]],\n"
        "    device float *price_out [[buffer(1)]],\n"
        "    device float *delta_out [[buffer(2)]],\n"
        "    device float *gamma_out [[buffer(3)]],\n"
        "    device float *scratch [[buffer(4)]],\n"
        "    constant Pde1dP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint b = P.b_start + gid;\n"
        "    if (b >= P.b_end) return;\n"
        "    Pde1dContract c = contracts[b];\n"
        "    if ((c.barrier_type == 1u && c.spot <= c.barrier) ||\n"
        "        (c.barrier_type == 2u && c.spot >= c.barrier)) {\n"
        "        price_out[b] = 0.0f;\n"
        "        if (P.has_delta) delta_out[b] = 0.0f;\n"
        "        if (P.has_gamma) gamma_out[b] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    const uint ns = P.n_s, m = ns - 2u;\n"
        "    ulong base = ulong(gid) * 5ul * ulong(ns);\n"
        "    device float *V = scratch + base;\n"
        "    device float *pay = V + ns;\n"
        "    device float *rhs = pay + ns;\n"
        "    device float *cp = rhs + ns;\n"
        "    device float *ib = cp + ns;\n"
        "    float x0 = fin_log(c.spot), xk = fin_log(c.strike);\n"
        "    float mu = c.rate - c.div_yield - 0.5f * c.vol * c.vol;\n"
        "    float w = max(5.5f * c.vol * precise::sqrt(c.maturity), 0.5f);\n"
        "    float xlo = min(x0, xk) - w - max(-mu * c.maturity, 0.0f);\n"
        "    float xhi = max(x0, xk) + w + max(mu * c.maturity, 0.0f);\n"
        "    if (c.s_min > 0.0f) xlo = fin_log(c.s_min);\n"
        "    if (c.s_max > 0.0f) xhi = fin_log(c.s_max);\n"
        "    if (c.barrier_type == 1u) xlo = fin_log(c.barrier);\n"
        "    else if (c.barrier_type == 2u) xhi = fin_log(c.barrier);\n"
        "    float dx = (xhi - xlo) / float(ns - 1u), inv_dx = 1.0f / dx;\n"
        "    float dt = c.maturity / float(P.n_t);\n"
        "    float alpha = 0.5f * c.vol * c.vol * inv_dx * inv_dx, beta = 0.5f * mu * inv_dx;\n"
        "    float l_op, d_op, u_op;\n"
        "    if (fabs(beta) <= alpha) { l_op = alpha - beta; d_op = -2.0f * alpha - c.rate; u_op = alpha + beta; }\n"
        "    else if (mu >= 0.0f) { l_op = alpha; u_op = alpha + mu * inv_dx; d_op = -2.0f * alpha - mu * inv_dx - c.rate; }\n"
        "    else { l_op = alpha - mu * inv_dx; u_op = alpha; d_op = -2.0f * alpha + mu * inv_dx - c.rate; }\n"
        "    float s_lo = fin_exp(xlo), s_hi = fin_exp(xhi);\n"
        "    for (uint i = 0u; i < ns; i++) {\n"
        "        float si = fin_exp(xlo + float(i) * dx);\n"
        "        float p = c.is_put ? max(c.strike - si, 0.0f) : max(si - c.strike, 0.0f);\n"
        "        if (i == 0u && c.barrier_type == 1u) p = 0.0f;\n"
        "        if (i + 1u == ns && c.barrier_type == 2u) p = 0.0f;\n"
        "        pay[i] = p; V[i] = p;\n"
        "    }\n"
        "    float tau = 0.0f;\n"
        "    for (uint st = 0u; st < P.n_t + 1u; st++) {\n"
        "        bool is_ran = (st < 2u);\n"
        "        float sdt = is_ran ? (0.5f * dt) : dt, th = is_ran ? 1.0f : 0.5f;\n"
        "        tau += sdt;\n"
        "        float a = -th * sdt * l_op, bd = 1.0f - th * sdt * d_op, cu = -th * sdt * u_op;\n"
        "        float bc_lo, bc_hi; pde1d_bc_g(c, s_lo, s_hi, tau, bc_lo, bc_hi);\n"
        "        if (is_ran) { for (uint k = 0u; k < m; k++) rhs[k] = V[k + 1u]; }\n"
        "        else {\n"
        "            float w_ex = (1.0f - th) * sdt, ra = w_ex * l_op, rr = 1.0f - w_ex * c.rate, rc = w_ex * u_op;\n"
        "            for (uint k = 0u; k < m; k++) { float vc = V[k + 1u]; rhs[k] = fma(rr, vc, fma(ra, V[k] - vc, rc * (V[k + 2u] - vc))); }\n"
        "        }\n"
        "        rhs[0] -= a * bc_lo; rhs[m - 1u] -= cu * bc_hi;\n"
        "        V[0] = bc_lo; V[ns - 1u] = bc_hi;\n"
        "        if (c.exercise == 1u && c.barrier_type == 0u) {\n"
        "            if (c.is_put) {\n"
        "                ib[m - 1u] = bd; cp[m - 1u] = rhs[m - 1u];\n"
        "                for (uint k = m - 1u; k > 0u; k--) { float mu2 = cu / ib[k]; ib[k - 1u] = bd - mu2 * a; cp[k - 1u] = rhs[k - 1u] - mu2 * cp[k]; }\n"
        "                float pv = max(pay[1], cp[0] / ib[0]); V[1] = pv;\n"
        "                for (uint k = 1u; k < m; k++) { pv = max(pay[k + 1u], (cp[k] - a * pv) / ib[k]); V[k + 1u] = pv; }\n"
        "            } else {\n"
        "                ib[0] = bd; cp[0] = rhs[0];\n"
        "                for (uint k = 1u; k < m; k++) { float mu2 = a / ib[k - 1u]; ib[k] = bd - mu2 * cu; cp[k] = rhs[k] - mu2 * cp[k - 1u]; }\n"
        "                float nv = max(pay[m], cp[m - 1u] / ib[m - 1u]); V[m] = nv;\n"
        "                for (uint k = m - 1u; k > 0u; k--) { nv = max(pay[k], (cp[k - 1u] - cu * nv) / ib[k - 1u]); V[k] = nv; }\n"
        "            }\n"
        "        } else if (c.exercise == 1u) {\n"
        "            for (int hit = 0; hit < 16; hit++) {\n"
        "                bool ch = false; float pc = 0.0f, pr2 = 0.0f;\n"
        "                for (uint k = 0u; k < m; k++) {\n"
        "                    float rk_full = rhs[k] + (k == 0u ? a * bc_lo : 0.0f) + (k + 1u == m ? cu * bc_hi : 0.0f);\n"
        "                    bool act = fma(a, V[k], fma(bd, pay[k + 1u], cu * V[k + 2u])) > rk_full;\n"
        "                    float ak = act ? 0.0f : a, bk = act ? 1.0f : bd, ck = act ? 0.0f : cu, rk = act ? pay[k + 1u] : rhs[k];\n"
        "                    float invd = 1.0f / (bk - ak * pc); pc = ck * invd; pr2 = (rk - ak * pr2) * invd;\n"
        "                    cp[k] = pc; ib[k] = pr2;\n"
        "                }\n"
        "                float nv = ib[m - 1u]; if (fabs(nv - V[m]) > 1e-6f * max(1.0f, fabs(nv))) ch = true; V[m] = nv;\n"
        "                for (uint k = m - 1u; k > 0u; k--) { nv = ib[k - 1u] - cp[k - 1u] * nv; if (fabs(nv - V[k]) > 1e-6f * max(1.0f, fabs(nv))) ch = true; V[k] = nv; }\n"
        "                if (!ch) break;\n"
        "            }\n"
        "        } else {\n"
        "            float pc = 0.0f, pr2 = 0.0f;\n"
        "            for (uint k = 0u; k < m; k++) { float invd = 1.0f / (bd - a * pc); pc = cu * invd; pr2 = (rhs[k] - a * pr2) * invd; cp[k] = pc; ib[k] = pr2; }\n"
        "            float nv = ib[m - 1u]; V[m] = nv;\n"
        "            for (uint k = m - 1u; k > 0u; k--) { nv = ib[k - 1u] - cp[k - 1u] * nv; V[k] = nv; }\n"
        "        }\n"
        "    }\n"
        "    float u_pos = (x0 - xlo) * inv_dx;\n"
        "    int idx = int(clamp(floor(u_pos), 0.0f, float(ns - 2u)));\n"
        "    float t = clamp(u_pos - float(idx), 0.0f, 1.0f);\n"
        "    float val, dv_dx, d2v_dx2;\n"
        "    if (idx >= 1 && idx <= int(ns) - 3) {\n"
        "        float y0 = V[idx - 1], y1 = V[idx], y2 = V[idx + 1], y3 = V[idx + 2];\n"
        "        val = (-t * (t - 1.0f) * (t - 2.0f) * (1.0f / 6.0f)) * y0 + ((t + 1.0f) * (t - 1.0f) * (t - 2.0f) * 0.5f) * y1\n"
        "            + (-(t + 1.0f) * t * (t - 2.0f) * 0.5f) * y2 + ((t + 1.0f) * t * (t - 1.0f) * (1.0f / 6.0f)) * y3;\n"
        "        dv_dx = (-(3.0f * t * t - 6.0f * t + 2.0f) * (1.0f / 6.0f) * y0 + (3.0f * t * t - 4.0f * t - 1.0f) * 0.5f * y1\n"
        "               - (3.0f * t * t - 2.0f * t - 2.0f) * 0.5f * y2 + (3.0f * t * t - 1.0f) * (1.0f / 6.0f) * y3) * inv_dx;\n"
        "        d2v_dx2 = (-(t - 1.0f) * y0 + (3.0f * t - 2.0f) * y1 - (3.0f * t - 1.0f) * y2 + t * y3) * inv_dx * inv_dx;\n"
        "    } else {\n"
        "        float y1 = V[idx], y2 = V[idx + 1];\n"
        "        val = fma(t, y2 - y1, y1); dv_dx = (y2 - y1) * inv_dx;\n"
        "        d2v_dx2 = ((idx == 0) ? (V[2] - 2.0f * V[1] + V[0]) : (V[ns - 1u] - 2.0f * V[ns - 2u] + V[ns - 3u])) * inv_dx * inv_dx;\n"
        "    }\n"
        "    price_out[b] = val;\n"
        "    if (P.has_delta) delta_out[b] = dv_dx / c.spot;\n"
        "    if (P.has_gamma) gamma_out[b] = (d2v_dx2 - dv_dx) / (c.spot * c.spot);\n"
        "}\n";

    static const char src_part2[] =
        "\n"
        "// ---- Pillar 3: 2D Heston Stochastic-Volatility Craig-Sneyd ADI ----\n"
        "// Per-contract metadata layout in heston_meta (per contract b):\n"
        "//   xg[ns], pay[ns], dx1m[ns], dx10[ns], dx1p[ns], dx2m[ns], dx20[ns], dx2p[ns]\n"
        "//   vg[nv], dv1m[nv], dv10[nv], dv1p[nv], dv2m[nv], dv20[nv], dv2p[nv]\n"
        "//   lv[nv], dv[nv], uv[nv], tv_cp_r[nv], tv_ib_r[nv], tv_cp[nv], tv_ib[nv]\n"
        "//   A1_l[ns*nv], A1_d[ns*nv], A1_u[ns*nv]\n"
        "static inline ulong heston_meta_stride(uint ns, uint nv) {\n"
        "    return 8ul * ulong(ns) + 14ul * ulong(nv) + 3ul * ulong(ns) * ulong(nv);\n"
        "}\n"
        "static inline void heston_bc_g(HestonContract c, float s_lo, float s_hi,\n"
        "                               float tau, thread float &bc_lo, thread float &bc_hi) {\n"
        "    float df_r = fin_exp(-c.rate * tau);\n"
        "    float df_q = fin_exp(-c.div_yield * tau);\n"
        "    if (c.is_put) {\n"
        "        float a = max(c.strike * df_r - s_lo * df_q, 0.0f);\n"
        "        if (c.exercise == 1u) a = max(a, max(c.strike - s_lo, 0.0f));\n"
        "        bc_lo = a; bc_hi = 0.0f;\n"
        "    } else {\n"
        "        float a = max(s_hi * df_q - c.strike * df_r, 0.0f);\n"
        "        if (c.exercise == 1u) a = max(a, max(s_hi - c.strike, 0.0f));\n"
        "        bc_lo = 0.0f; bc_hi = a;\n"
        "    }\n"
        "}\n"
        "kernel void fin_heston_init(\n"
        "    device const HestonContract *contracts [[buffer(0)]],\n"
        "    device float *meta [[buffer(1)]],\n"
        "    device float *V_all [[buffer(2)]],\n"
        "    device float *lam_all [[buffer(3)]],\n"
        "    constant HestonP &P [[buffer(4)]],\n"
        "    uint tgp [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    uint b = P.b_start + tgp;\n"
        "    if (b >= P.b_end) return;\n"
        "    HestonContract c = contracts[b];\n"
        "    const uint ns = P.n_s, nv = P.n_v;\n"
        "    const ulong grid = ulong(ns) * ulong(nv);\n"
        "    device float *mb = meta + ulong(tgp) * heston_meta_stride(ns, nv);\n"
        "    device float *xg = mb; mb += ns;\n"
        "    device float *pay = mb; mb += ns;\n"
        "    device float *dx1m = mb; mb += ns;\n"
        "    device float *dx10 = mb; mb += ns;\n"
        "    device float *dx1p = mb; mb += ns;\n"
        "    device float *dx2m = mb; mb += ns;\n"
        "    device float *dx20 = mb; mb += ns;\n"
        "    device float *dx2p = mb; mb += ns;\n"
        "    device float *vg = mb; mb += nv;\n"
        "    device float *dv1m = mb; mb += nv;\n"
        "    device float *dv10 = mb; mb += nv;\n"
        "    device float *dv1p = mb; mb += nv;\n"
        "    device float *dv2m = mb; mb += nv;\n"
        "    device float *dv20 = mb; mb += nv;\n"
        "    device float *dv2p = mb; mb += nv;\n"
        "    device float *lv_a = mb; mb += nv;\n"
        "    device float *dv_a = mb; mb += nv;\n"
        "    device float *uv_a = mb; mb += nv;\n"
        "    device float *tv_cp_r = mb; mb += nv;\n"
        "    device float *tv_ib_r = mb; mb += nv;\n"
        "    device float *tv_cp = mb; mb += nv;\n"
        "    device float *tv_ib = mb; mb += nv;\n"
        "    device float *A1_l = mb; mb += grid;\n"
        "    device float *A1_d = mb; mb += grid;\n"
        "    device float *A1_u = mb;\n"
        "\n"
        "    float x0 = fin_log(c.spot), xk = fin_log(c.strike);\n"
        "    float v_ref = max(c.v0, c.eta);\n"
        "    float sig_rt = precise::sqrt(v_ref * c.maturity);\n"
        "    float w = (c.s_span > 0.0f) ? c.s_span : max(4.5f * sig_rt + 1.5f * c.sigma_v * precise::sqrt(c.maturity), 2.5f);\n"
        "    float x_min = min(x0, xk) - w, x_max = max(x0, xk) + w;\n"
        "    float dx_c = max(0.25f, 0.4f * sig_rt);\n"
        "    float vmax = (c.v_max > 0.0f) ? c.v_max : max(max(10.0f * c.v0, 10.0f * c.eta), 5.0f);\n"
        "    float dv_c = max(max(vmax / 50.0f, min(c.v0, c.eta)), 1e-3f * vmax);\n"
        "    float xi_lo = asinh((x_min - xk) / dx_c);\n"
        "    float xi_hi = asinh((x_max - xk) / dx_c);\n"
        "    float u_v = asinh(vmax / dv_c);\n"
        "\n"
        "    for (uint i = lid; i < ns; i += 128u) {\n"
        "        float fr = float(i) / float(ns - 1u);\n"
        "        float xv = xk + dx_c * sinh(xi_lo + (xi_hi - xi_lo) * fr);\n"
        "        xg[i] = xv;\n"
        "        float si = fin_exp(xv);\n"
        "        pay[i] = c.is_put ? max(c.strike - si, 0.0f) : max(si - c.strike, 0.0f);\n"
        "    }\n"
        "    for (uint j = lid; j < nv; j += 128u) {\n"
        "        float fr = float(j) / float(nv - 1u);\n"
        "        vg[j] = (j == 0u) ? 0.0f : (dv_c * sinh(u_v * fr));\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    for (uint i = lid; i < ns; i += 128u) {\n"
        "        if (i == 0u) {\n"
        "            dx1m[0] = 0.0f; dx10[0] = -1.0f / (xg[1] - xg[0]); dx1p[0] = 1.0f / (xg[1] - xg[0]);\n"
        "            dx2m[0] = 0.0f; dx20[0] = 0.0f; dx2p[0] = 0.0f;\n"
        "        } else if (i + 1u == ns) {\n"
        "            dx1m[i] = 0.0f; dx10[i] = 0.0f; dx1p[i] = 0.0f;\n"
        "            dx2m[i] = 0.0f; dx20[i] = 0.0f; dx2p[i] = 0.0f;\n"
        "        } else {\n"
        "            float hm = xg[i] - xg[i - 1u], hp = xg[i + 1u] - xg[i], hs = hm + hp;\n"
        "            dx1m[i] = -hp / (hm * hs); dx10[i] = (hp - hm) / (hm * hp); dx1p[i] = hm / (hp * hs);\n"
        "            dx2m[i] = 2.0f / (hm * hs); dx20[i] = -2.0f / (hm * hp); dx2p[i] = 2.0f / (hp * hs);\n"
        "        }\n"
        "    }\n"
        "    for (uint j = lid; j < nv; j += 128u) {\n"
        "        if (j == 0u) {\n"
        "            float ih = 1.0f / (vg[1] - vg[0]);\n"
        "            dv1m[0] = 0.0f; dv10[0] = -ih; dv1p[0] = ih;\n"
        "            dv2m[0] = 0.0f; dv20[0] = 0.0f; dv2p[0] = 0.0f;\n"
        "            float dr = c.kappa * c.eta;\n"
        "            lv_a[0] = 0.0f; dv_a[0] = -dr * ih - 0.5f * c.rate; uv_a[0] = dr * ih;\n"
        "        } else if (j + 1u == nv) {\n"
        "            dv1m[j] = 0.0f; dv10[j] = 0.0f; dv1p[j] = 0.0f;\n"
        "            dv2m[j] = 0.0f; dv20[j] = 0.0f; dv2p[j] = 0.0f;\n"
        "            lv_a[j] = 0.0f; dv_a[j] = -0.5f * c.rate; uv_a[j] = 0.0f;\n"
        "        } else {\n"
        "            float hm = vg[j] - vg[j - 1u], hp = vg[j + 1u] - vg[j], hs = hm + hp;\n"
        "            float d1m = -hp / (hm * hs), d10 = (hp - hm) / (hm * hp), d1p = hm / (hp * hs);\n"
        "            float d2m = 2.0f / (hm * hs), d20 = -2.0f / (hm * hp), d2p = 2.0f / (hp * hs);\n"
        "            dv1m[j] = d1m; dv10[j] = d10; dv1p[j] = d1p;\n"
        "            dv2m[j] = d2m; dv20[j] = d20; dv2p[j] = d2p;\n"
        "            float vj = vg[j];\n"
        "            float df = 0.5f * c.sigma_v * c.sigma_v * vj;\n"
        "            float dr = c.kappa * (c.eta - vj);\n"
        "            float lv = df * d2m + dr * d1m;\n"
        "            float dv = df * d20 + dr * d10 - 0.5f * c.rate;\n"
        "            float uv = df * d2p + dr * d1p;\n"
        "            if (lv < 0.0f || uv < 0.0f) {\n"
        "                if (dr >= 0.0f) { float ih = 1.0f / hp; lv = df * d2m; dv = df * d20 - dr * ih - 0.5f * c.rate; uv = df * d2p + dr * ih; }\n"
        "                else { float ih = 1.0f / hm; lv = df * d2m - dr * ih; dv = df * d20 + dr * ih - 0.5f * c.rate; uv = df * d2p; }\n"
        "            }\n"
        "            lv_a[j] = lv; dv_a[j] = dv; uv_a[j] = uv;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    if (lid == 0u) {\n"
        "        float dt = c.maturity / float(P.n_t);\n"
        "        for (int mode = 0; mode < 2; mode++) {\n"
        "            float wv = (mode == 0) ? (0.5f * dt) : (P.theta_cn * dt);\n"
        "            device float *cpv = (mode == 0) ? tv_cp_r : tv_cp;\n"
        "            device float *ibv = (mode == 0) ? tv_ib_r : tv_ib;\n"
        "            float pc = 0.0f;\n"
        "            for (uint j = 0u; j < nv; j++) {\n"
        "                float av = -wv * lv_a[j], bv = 1.0f - wv * dv_a[j], cv = -wv * uv_a[j];\n"
        "                float invd = 1.0f / (bv - av * pc);\n"
        "                ibv[j] = invd; pc = cv * invd; cpv[j] = pc;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    device float *V = V_all + ulong(tgp) * grid;\n"
        "    device float *lam = lam_all + ulong(tgp) * grid;\n"
        "    for (ulong ij = lid; ij < grid; ij += 128ul) {\n"
        "        uint j = uint(ij / ulong(ns));\n"
        "        uint i = uint(ij - ulong(j) * ulong(ns));\n"
        "        V[ij] = pay[i];\n"
        "        if (c.exercise == 1u) lam[ij] = 0.0f;\n"
        "        if (i > 0u && i + 1u < ns) {\n"
        "            float vj = vg[j];\n"
        "            float df = 0.5f * vj, dr = c.rate - c.div_yield - 0.5f * vj;\n"
        "            float lx = df * dx2m[i] + dr * dx1m[i];\n"
        "            float dx = df * dx20[i] + dr * dx10[i] - 0.5f * c.rate;\n"
        "            float ux = df * dx2p[i] + dr * dx1p[i];\n"
        "            if (lx < 0.0f || ux < 0.0f) {\n"
        "                if (dr >= 0.0f) { float ih = 1.0f / (xg[i + 1u] - xg[i]); lx = df * dx2m[i]; dx = df * dx20[i] - dr * ih - 0.5f * c.rate; ux = df * dx2p[i] + dr * ih; }\n"
        "                else { float ih = 1.0f / (xg[i] - xg[i - 1u]); lx = df * dx2m[i] - dr * ih; dx = df * dx20[i] + dr * ih - 0.5f * c.rate; ux = df * dx2p[i]; }\n"
        "            }\n"
        "            A1_l[ij] = lx; A1_d[ij] = dx; A1_u[ij] = ux;\n"
        "        } else {\n"
        "            A1_l[ij] = 0.0f; A1_d[ij] = 0.0f; A1_u[ij] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Phase 1: Fused Explicit Predictor + x-sweep 1 (1 simdgroup = 32 threads per row (b, j))\n"
        "kernel void fin_heston_pred_x1(\n"
        "    device const HestonContract *contracts [[buffer(0)]],\n"
        "    device const float *meta [[buffer(1)]],\n"
        "    device const float *V_all [[buffer(2)]],\n"
        "    device const float *lam_all [[buffer(3)]],\n"
        "    device float *Y0b_all [[buffer(4)]],\n"
        "    device float *Y1_all [[buffer(5)]],\n"
        "    device float *A2V_all [[buffer(6)]],\n"
        "    constant HestonP &P [[buffer(7)]],\n"
        "    threadgroup float *tg_mem [[threadgroup(0)]],\n"
        "    uint2 tgp [[threadgroup_position_in_grid]],\n"
        "    uint sid [[thread_index_in_simdgroup]]) {\n"
        "    uint b_loc = tgp.y;\n"
        "    uint b = P.b_start + b_loc;\n"
        "    uint j = tgp.x;\n"
        "    if (b >= P.b_end || j >= P.n_v) return;\n"
        "    const uint ns = P.n_s, nv = P.n_v, m = ns - 2u;\n"
        "    const ulong grid = ulong(ns) * ulong(nv);\n"
        "    HestonContract c = contracts[b];\n"
        "    device const float *mb = meta + ulong(b_loc) * heston_meta_stride(ns, nv);\n"
        "    device const float *xg = mb; mb += 2u * ns;\n"
        "    device const float *dx1m = mb; mb += ns;\n"
        "    device const float *dx10 = mb; mb += ns;\n"
        "    device const float *dx1p = mb; mb += 4u * ns;\n"
        "    device const float *vg = mb; mb += nv;\n"
        "    device const float *dv1m = mb; mb += nv;\n"
        "    device const float *dv10 = mb; mb += nv;\n"
        "    device const float *dv1p = mb; mb += 4u * nv;\n"
        "    device const float *lv_a = mb; mb += nv;\n"
        "    device const float *dv_a = mb; mb += nv;\n"
        "    device const float *uv_a = mb; mb += 5u * nv;\n"
        "    device const float *A1_l = mb; mb += grid;\n"
        "    device const float *A1_d = mb; mb += grid;\n"
        "    device const float *A1_u = mb;\n"
        "\n"
        "    const bool is_ran = (P.step_idx < 2u);\n"
        "    const float dt = c.maturity / float(P.n_t);\n"
        "    const float sdt = is_ran ? (0.5f * dt) : dt;\n"
        "    const float th = is_ran ? 1.0f : P.theta_cn;\n"
        "    const float w_th = th * sdt;\n"
        "    const float tau = (P.step_idx < 2u) ? (float(P.step_idx + 1u) * 0.5f * dt)\n"
        "                                        : (float(P.step_idx) * dt);\n"
        "    float bc_lo, bc_hi;\n"
        "    heston_bc_g(c, fin_exp(xg[0]), fin_exp(xg[ns - 1u]), tau, bc_lo, bc_hi);\n"
        "\n"
        "    device const float *V = V_all + ulong(b_loc) * grid;\n"
        "    device const float *lam = lam_all + ulong(b_loc) * grid;\n"
        "    device float *Y0b = Y0b_all + ulong(b_loc) * grid;\n"
        "    device float *Y1 = Y1_all + ulong(b_loc) * grid;\n"
        "    device float *A2V = A2V_all + ulong(b_loc) * grid;\n"
        "    const ulong row = ulong(j) * ulong(ns);\n"
        "    const ulong row_m = (j > 0u) ? (ulong(j - 1u) * ulong(ns)) : 0ul;\n"
        "    const ulong row_p = (j + 1u < nv) ? (ulong(j + 1u) * ulong(ns)) : row;\n"
        "    const float m_c = c.rho * c.sigma_v * vg[j];\n"
        "    const bool has_a0 = (j > 0u && j + 1u < nv && m_c != 0.0f);\n"
        "    const float lvj = lv_a[j], dvj = dv_a[j], uvj = uv_a[j];\n"
        "    const float dvm = dv1m[j], dv0 = dv10[j], dvp = dv1p[j];\n"
        "\n"
        "    threadgroup float *tg_a = tg_mem;\n"
        "    threadgroup float *tg_b = tg_a + ns;\n"
        "    threadgroup float *tg_c = tg_b + ns;\n"
        "    threadgroup float *tg_r = tg_c + ns;\n"
        "    threadgroup float *tg_x = tg_r + ns;\n"
        "\n"
        "    for (uint k = sid; k < m; k += 32u) {\n"
        "        uint i = k + 1u;\n"
        "        ulong ij = row + i;\n"
        "        float vc = V[ij], vl = V[ij - 1ul], vr = V[ij + 1ul];\n"
        "        float al = A1_l[ij], ad = A1_d[ij], au = A1_u[ij];\n"
        "        float a1v = fma(al, vl, fma(ad, vc, au * vr));\n"
        "        float a2v = dvj * vc;\n"
        "        if (j > 0u) a2v = fma(lvj, V[row_m + i], a2v);\n"
        "        if (j + 1u < nv) a2v = fma(uvj, V[row_p + i], a2v);\n"
        "        float a0v = 0.0f;\n"
        "        if (has_a0) {\n"
        "            float xm = dx1m[i], x0c = dx10[i], xp = dx1p[i];\n"
        "            float vxm = xm * V[row_m + i - 1ul] + x0c * V[row_m + i] + xp * V[row_m + i + 1ul];\n"
        "            float vx0 = xm * vl + x0c * vc + xp * vr;\n"
        "            float vxp = xm * V[row_p + i - 1ul] + x0c * V[row_p + i] + xp * V[row_p + i + 1ul];\n"
        "            a0v = m_c * (dvm * vxm + dv0 * vx0 + dvp * vxp);\n"
        "        }\n"
        "        float lamt = (c.exercise == 1u) ? (sdt * lam[ij]) : 0.0f;\n"
        "        float y0 = vc + sdt * (a0v + a1v + a2v) + lamt;\n"
        "        Y0b[ij] = y0 - 0.5f * sdt * a0v - w_th * a1v;\n"
        "        A2V[ij] = a2v;\n"
        "        float rx = y0 - w_th * a1v;\n"
        "        float ax = -w_th * al, bx = 1.0f - w_th * ad, cx = -w_th * au;\n"
        "        if (k == 0u) { rx -= ax * bc_lo; ax = 0.0f; }\n"
        "        if (k + 1u == m) { rx -= cx * bc_hi; cx = 0.0f; }\n"
        "        tg_a[k] = ax; tg_b[k] = bx; tg_c[k] = cx; tg_r[k] = rx;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (m < 64u) {\n"
        "        if (sid == 0u) {\n"
        "            float pc = 0.0f, pr = 0.0f;\n"
        "            for (uint k = 0u; k < m; k++) {\n"
        "                float invd = 1.0f / (tg_b[k] - tg_a[k] * pc);\n"
        "                pc = tg_c[k] * invd; pr = (tg_r[k] - tg_a[k] * pr) * invd;\n"
        "                tg_c[k] = pc; tg_r[k] = pr;\n"
        "            }\n"
        "            float nv2 = tg_r[m - 1u]; tg_x[m - 1u] = nv2;\n"
        "            for (uint k = m - 1u; k > 0u; k--) { nv2 = tg_r[k - 1u] - tg_c[k - 1u] * nv2; tg_x[k - 1u] = nv2; }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else {\n"
        "        sg_tridiag_solve_tg(m, sid, tg_a, tg_b, tg_c, tg_r, tg_x);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (sid == 0u) { Y1[row] = bc_lo; Y1[row + ns - 1u] = bc_hi; }\n"
        "    for (uint k = sid; k < m; k += 32u) {\n"
        "        ulong ij = row + k + 1u;\n"
        "        Y1[ij] = tg_x[k] - w_th * A2V[ij];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Phase 2 & Phase 4: Coalesced 32-column-per-SIMDgroup v-sweep\n"
        "// final_out == 0 -> write Y2 (Phase 2); final_out == 1 -> write V (+ American IT update)\n"
        "kernel void fin_heston_vsweep(\n"
        "    device const HestonContract *contracts [[buffer(0)]],\n"
        "    device const float *meta [[buffer(1)]],\n"
        "    device const float *Y1_all [[buffer(2)]],\n"
        "    device float *out_all [[buffer(3)]],\n"
        "    device float *lam_all [[buffer(4)]],\n"
        "    constant HestonP &P [[buffer(5)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint b_loc = gid.y;\n"
        "    uint b = P.b_start + b_loc;\n"
        "    uint i = gid.x;\n"
        "    const uint ns = P.n_s, nv = P.n_v;\n"
        "    if (b >= P.b_end || i >= ns) return;\n"
        "    const ulong grid = ulong(ns) * ulong(nv);\n"
        "    HestonContract c = contracts[b];\n"
        "    device const float *mb = meta + ulong(b_loc) * heston_meta_stride(ns, nv);\n"
        "    device const float *xg = mb; mb += ns;\n"
        "    device const float *pay = mb; mb += 7u * ns + 7u * nv;\n"
        "    device const float *lv_a = mb; mb += 3u * nv;\n"
        "    device const float *tv_cp_r = mb; mb += nv;\n"
        "    device const float *tv_ib_r = mb; mb += nv;\n"
        "    device const float *tv_cp = mb; mb += nv;\n"
        "    device const float *tv_ib = mb;\n"
        "\n"
        "    const bool is_ran = (P.step_idx < 2u);\n"
        "    const float dt = c.maturity / float(P.n_t);\n"
        "    const float sdt = is_ran ? (0.5f * dt) : dt;\n"
        "    const float th = is_ran ? 1.0f : P.theta_cn;\n"
        "    const float w_th = th * sdt;\n"
        "    const float tau = (P.step_idx < 2u) ? (float(P.step_idx + 1u) * 0.5f * dt)\n"
        "                                        : (float(P.step_idx) * dt);\n"
        "    float bc_lo, bc_hi;\n"
        "    heston_bc_g(c, fin_exp(xg[0]), fin_exp(xg[ns - 1u]), tau, bc_lo, bc_hi);\n"
        "    device const float *Y1 = Y1_all + ulong(b_loc) * grid;\n"
        "    device float *O = out_all + ulong(b_loc) * grid;\n"
        "    device float *lam = lam_all + ulong(b_loc) * grid;\n"
        "    const bool do_am = (P.pad0 != 0u && c.exercise == 1u);\n"
        "\n"
        "    if (i == 0u || i + 1u == ns) {\n"
        "        float bv = (i == 0u) ? bc_lo : bc_hi;\n"
        "        for (uint j = 0u; j < nv; j++) O[ulong(j) * ns + i] = bv;\n"
        "        return;\n"
        "    }\n"
        "    device const float *cpv = is_ran ? tv_cp_r : tv_cp;\n"
        "    device const float *ibv = is_ran ? tv_ib_r : tv_ib;\n"
        "    float y = Y1[i] * ibv[0];\n"
        "    O[i] = y;\n"
        "    for (uint j = 1u; j < nv; j++) {\n"
        "        float av = -w_th * lv_a[j];\n"
        "        y = (Y1[ulong(j) * ns + i] - av * y) * ibv[j];\n"
        "        O[ulong(j) * ns + i] = y;\n"
        "    }\n"
        "    if (!do_am) {\n"
        "        for (uint j = nv - 1u; j > 0u; j--) {\n"
        "            y = O[ulong(j - 1u) * ns + i] - cpv[j - 1u] * y;\n"
        "            O[ulong(j - 1u) * ns + i] = y;\n"
        "        }\n"
        "    } else {\n"
        "        float g = pay[i];\n"
        "        float inv_sdt = 1.0f / sdt;\n"
        "        // Last row nv - 1\n"
        "        {\n"
        "            ulong ij = ulong(nv - 1u) * ns + i;\n"
        "            float l_old = lam[ij];\n"
        "            float v_cand = y - sdt * l_old;\n"
        "            if (g > v_cand) { O[ij] = g; lam[ij] = max(0.0f, l_old + (g - y) * inv_sdt); }\n"
        "            else { O[ij] = v_cand; lam[ij] = 0.0f; }\n"
        "        }\n"
        "        for (uint j = nv - 1u; j > 0u; j--) {\n"
        "            ulong ij = ulong(j - 1u) * ns + i;\n"
        "            y = O[ij] - cpv[j - 1u] * y;\n"
        "            float l_old = lam[ij];\n"
        "            float v_cand = y - sdt * l_old;\n"
        "            if (g > v_cand) { O[ij] = g; lam[ij] = max(0.0f, l_old + (g - y) * inv_sdt); }\n"
        "            else { O[ij] = v_cand; lam[ij] = 0.0f; }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Phase 3: Mixed-derivative corrector + fused x-sweep 2 (Craig-Sneyd)\n"
        "kernel void fin_heston_corr_x2(\n"
        "    device const HestonContract *contracts [[buffer(0)]],\n"
        "    device const float *meta [[buffer(1)]],\n"
        "    device const float *Y0b_all [[buffer(2)]],\n"
        "    device const float *Y2_all [[buffer(3)]],\n"
        "    device const float *A2V_all [[buffer(4)]],\n"
        "    device float *Y1_all [[buffer(5)]],\n"
        "    constant HestonP &P [[buffer(6)]],\n"
        "    threadgroup float *tg_mem [[threadgroup(0)]],\n"
        "    uint2 tgp [[threadgroup_position_in_grid]],\n"
        "    uint sid [[thread_index_in_simdgroup]]) {\n"
        "    uint b_loc = tgp.y;\n"
        "    uint b = P.b_start + b_loc;\n"
        "    uint j = tgp.x;\n"
        "    if (b >= P.b_end || j >= P.n_v) return;\n"
        "    const uint ns = P.n_s, nv = P.n_v, m = ns - 2u;\n"
        "    const ulong grid = ulong(ns) * ulong(nv);\n"
        "    HestonContract c = contracts[b];\n"
        "    device const float *mb = meta + ulong(b_loc) * heston_meta_stride(ns, nv);\n"
        "    device const float *xg = mb; mb += 2u * ns;\n"
        "    device const float *dx1m = mb; mb += ns;\n"
        "    device const float *dx10 = mb; mb += ns;\n"
        "    device const float *dx1p = mb; mb += 4u * ns;\n"
        "    device const float *vg = mb; mb += nv;\n"
        "    device const float *dv1m = mb; mb += nv;\n"
        "    device const float *dv10 = mb; mb += nv;\n"
        "    device const float *dv1p = mb; mb += 11u * nv;\n"
        "    device const float *A1_l = mb; mb += grid;\n"
        "    device const float *A1_d = mb; mb += grid;\n"
        "    device const float *A1_u = mb;\n"
        "\n"
        "    const float dt = c.maturity / float(P.n_t);\n"
        "    const float w_th = P.theta_cn * dt;\n"
        "    const float tau = float(P.step_idx) * dt;\n"
        "    float bc_lo, bc_hi;\n"
        "    heston_bc_g(c, fin_exp(xg[0]), fin_exp(xg[ns - 1u]), tau, bc_lo, bc_hi);\n"
        "\n"
        "    device const float *Y0b = Y0b_all + ulong(b_loc) * grid;\n"
        "    device const float *Y2 = Y2_all + ulong(b_loc) * grid;\n"
        "    device const float *A2V = A2V_all + ulong(b_loc) * grid;\n"
        "    device float *Y1 = Y1_all + ulong(b_loc) * grid;\n"
        "    const ulong row = ulong(j) * ulong(ns);\n"
        "    const ulong row_m = (j > 0u) ? (ulong(j - 1u) * ulong(ns)) : 0ul;\n"
        "    const ulong row_p = (j + 1u < nv) ? (ulong(j + 1u) * ulong(ns)) : row;\n"
        "    const float m_c = c.rho * c.sigma_v * vg[j];\n"
        "    const bool has_a0 = (j > 0u && j + 1u < nv && m_c != 0.0f);\n"
        "    const float dvm = dv1m[j], dv0 = dv10[j], dvp = dv1p[j];\n"
        "\n"
        "    threadgroup float *tg_a = tg_mem;\n"
        "    threadgroup float *tg_b = tg_a + ns;\n"
        "    threadgroup float *tg_c = tg_b + ns;\n"
        "    threadgroup float *tg_r = tg_c + ns;\n"
        "    threadgroup float *tg_x = tg_r + ns;\n"
        "\n"
        "    for (uint k = sid; k < m; k += 32u) {\n"
        "        uint i = k + 1u;\n"
        "        ulong ij = row + i;\n"
        "        float a0y2 = 0.0f;\n"
        "        if (has_a0) {\n"
        "            float xm = dx1m[i], x0c = dx10[i], xp = dx1p[i];\n"
        "            float vxm = xm * Y2[row_m + i - 1ul] + x0c * Y2[row_m + i] + xp * Y2[row_m + i + 1ul];\n"
        "            float vx0 = xm * Y2[ij - 1ul] + x0c * Y2[ij] + xp * Y2[ij + 1ul];\n"
        "            float vxp = xm * Y2[row_p + i - 1ul] + x0c * Y2[row_p + i] + xp * Y2[row_p + i + 1ul];\n"
        "            a0y2 = m_c * (dvm * vxm + dv0 * vx0 + dvp * vxp);\n"
        "        }\n"
        "        float rx = fma(0.5f * dt, a0y2, Y0b[ij]);\n"
        "        float ax = -w_th * A1_l[ij], bx = 1.0f - w_th * A1_d[ij], cx = -w_th * A1_u[ij];\n"
        "        if (k == 0u) { rx -= ax * bc_lo; ax = 0.0f; }\n"
        "        if (k + 1u == m) { rx -= cx * bc_hi; cx = 0.0f; }\n"
        "        tg_a[k] = ax; tg_b[k] = bx; tg_c[k] = cx; tg_r[k] = rx;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (m < 64u) {\n"
        "        if (sid == 0u) {\n"
        "            float pc = 0.0f, pr = 0.0f;\n"
        "            for (uint k = 0u; k < m; k++) {\n"
        "                float invd = 1.0f / (tg_b[k] - tg_a[k] * pc);\n"
        "                pc = tg_c[k] * invd; pr = (tg_r[k] - tg_a[k] * pr) * invd;\n"
        "                tg_c[k] = pc; tg_r[k] = pr;\n"
        "            }\n"
        "            float nv2 = tg_r[m - 1u]; tg_x[m - 1u] = nv2;\n"
        "            for (uint k = m - 1u; k > 0u; k--) { nv2 = tg_r[k - 1u] - tg_c[k - 1u] * nv2; tg_x[k - 1u] = nv2; }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else {\n"
        "        sg_tridiag_solve_tg(m, sid, tg_a, tg_b, tg_c, tg_r, tg_x);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (sid == 0u) { Y1[row] = bc_lo; Y1[row + ns - 1u] = bc_hi; }\n"
        "    for (uint k = sid; k < m; k += 32u) {\n"
        "        ulong ij = row + k + 1u;\n"
        "        Y1[ij] = tg_x[k] - w_th * A2V[ij];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fin_heston_interp(\n"
        "    device const HestonContract *contracts [[buffer(0)]],\n"
        "    device const float *meta [[buffer(1)]],\n"
        "    device const float *V_all [[buffer(2)]],\n"
        "    device float *price_out [[buffer(3)]],\n"
        "    constant HestonP &P [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint b = P.b_start + gid;\n"
        "    if (b >= P.b_end) return;\n"
        "    const uint ns = P.n_s, nv = P.n_v;\n"
        "    const ulong grid = ulong(ns) * ulong(nv);\n"
        "    HestonContract c = contracts[b];\n"
        "    device const float *mb = meta + ulong(gid) * heston_meta_stride(ns, nv);\n"
        "    device const float *xg = mb;\n"
        "    device const float *vg = mb + 8u * ns;\n"
        "    device const float *V = V_all + ulong(gid) * grid;\n"
        "    float x0 = fin_log(c.spot);\n"
        "    uint ix = 0u;\n"
        "    while (ix + 2u < ns && xg[ix + 1u] < x0) ix++;\n"
        "    uint iv = 0u;\n"
        "    while (iv + 2u < nv && vg[iv + 1u] < c.v0) iv++;\n"
        "    float tx = clamp((x0 - xg[ix]) / (xg[ix + 1u] - xg[ix]), 0.0f, 1.0f);\n"
        "    float tv = clamp((c.v0 - vg[iv]) / (vg[iv + 1u] - vg[iv]), 0.0f, 1.0f);\n"
        "    float v00 = V[ulong(iv) * ns + ix], v10 = V[ulong(iv) * ns + ix + 1u];\n"
        "    float v01 = V[ulong(iv + 1u) * ns + ix], v11 = V[ulong(iv + 1u) * ns + ix + 1u];\n"
        "    float a0 = fma(tx, v10 - v00, v00), a1 = fma(tx, v11 - v01, v01);\n"
        "    price_out[b] = fma(tv, a1 - a0, a0);\n"
        "}\n"
        "\n"
        "// ---- Pillar 4: Longstaff-Schwartz American/Bermudan Monte Carlo ----\n"
        "kernel void fin_lsm_gen_paths(\n"
        "    device float *paths [[buffer(0)]],\n"
        "    device float *cf [[buffer(1)]],\n"
        "    device uint *ex_step [[buffer(2)]],\n"
        "    constant LsmP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint n_work = P.anti ? (P.n_paths >> 1) : P.n_paths;\n"
        "    if (gid >= n_work) return;\n"
        "    uint half_p = P.n_paths >> 1;\n"
        "    uint tag = P.anti ? 0x4C534D30u : 0x4C534D31u;\n"
        "    uint n_blk = (P.n_steps + 3u) >> 2;\n"
        "    float lp = 0.0f, ln = 0.0f;\n"
        "    for (uint tb = 0u; tb < n_blk; tb++) {\n"
        "        float4 z = philox_normals4(gid, tb, tag, P.seed_lo, P.seed_hi);\n"
        "        uint t_base = tb << 2;\n"
        "        for (uint k = 0u; k < 4u; k++) {\n"
        "            uint t = t_base + k;\n"
        "            if (t >= P.n_steps) break;\n"
        "            float zk = (k == 0u) ? z.x : ((k == 1u) ? z.y : ((k == 2u) ? z.z : z.w));\n"
        "            lp = fma(P.sig_dt, zk, lp + P.mu_dt);\n"
        "            float sp = P.spot * fin_exp(lp);\n"
        "            paths[ulong(t) * ulong(P.n_paths) + gid] = sp;\n"
        "            if (P.anti) {\n"
        "                ln = fma(-P.sig_dt, zk, ln + P.mu_dt);\n"
        "                float sn = P.spot * fin_exp(ln);\n"
        "                paths[ulong(t) * ulong(P.n_paths) + half_p + gid] = sn;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float sp_e = paths[ulong(P.n_steps - 1u) * ulong(P.n_paths) + gid];\n"
        "    float hp = P.is_put ? max(P.strike - sp_e, 0.0f) : max(sp_e - P.strike, 0.0f);\n"
        "    cf[gid] = hp; ex_step[gid] = (hp > 0.0f) ? P.n_steps : 0u;\n"
        "    if (P.anti) {\n"
        "        float sn_e = paths[ulong(P.n_steps - 1u) * ulong(P.n_paths) + half_p + gid];\n"
        "        float hn = P.is_put ? max(P.strike - sn_e, 0.0f) : max(sn_e - P.strike, 0.0f);\n"
        "        cf[half_p + gid] = hn; ex_step[half_p + gid] = (hn > 0.0f) ? P.n_steps : 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 15 float2 slots per TG: 0..9 = sym 4x4 G, 10..13 = rhs[4], 14.x = itm_count\n"
        "kernel void fin_lsm_accum(\n"
        "    device const float *paths [[buffer(0)]],\n"
        "    device const float *cf [[buffer(1)]],\n"
        "    device float2 *partials [[buffer(2)]],\n"
        "    constant LsmP &P [[buffer(3)]],\n"
        "    uint tgp [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sid [[thread_index_in_simdgroup]]) {\n"
        "    device const float *s_row = paths + ulong(P.step_idx) * ulong(P.n_paths);\n"
        "    uint stride = P.n_tg * 256u;\n"
        "    float2 g0 = float2(0.0f), g1 = float2(0.0f), g2 = float2(0.0f), g3 = float2(0.0f);\n"
        "    float2 g4 = float2(0.0f), g5 = float2(0.0f), g6 = float2(0.0f), g7 = float2(0.0f);\n"
        "    float2 g8 = float2(0.0f), g9 = float2(0.0f);\n"
        "    float2 r0 = float2(0.0f), r1 = float2(0.0f), r2 = float2(0.0f), r3 = float2(0.0f);\n"
        "    float itm_f = 0.0f;\n"
        "    for (uint p = tgp * 256u + lid; p < P.n_paths; p += stride) {\n"
        "        float s = s_row[p];\n"
        "        float h = P.is_put ? (P.strike - s) : (s - P.strike);\n"
        "        if (h > 0.0f) {\n"
        "            float x = min(s * P.inv_strike, 16.0f);\n"
        "            float x2 = x * x;\n"
        "            float b1 = 1.0f - x;\n"
        "            float b2 = fma(0.5f, x2, fma(-2.0f, x, 1.0f));\n"
        "            float b3 = fma(-(1.0f / 6.0f) * x, x2, fma(1.5f, x2, fma(-3.0f, x, 1.0f)));\n"
        "            float y = P.df * cf[p];\n"
        "            g0 = df_two_sum(g0, float2(1.0f, 0.0f));\n"
        "            g1 = df_two_sum(g1, float2(b1, 0.0f));\n"
        "            g2 = df_two_sum(g2, float2(b2, 0.0f));\n"
        "            g3 = df_two_sum(g3, float2(b3, 0.0f));\n"
        "            g4 = df_two_sum(g4, float2(b1 * b1, 0.0f));\n"
        "            g5 = df_two_sum(g5, float2(b1 * b2, 0.0f));\n"
        "            g6 = df_two_sum(g6, float2(b1 * b3, 0.0f));\n"
        "            g7 = df_two_sum(g7, float2(b2 * b2, 0.0f));\n"
        "            g8 = df_two_sum(g8, float2(b2 * b3, 0.0f));\n"
        "            g9 = df_two_sum(g9, float2(b3 * b3, 0.0f));\n"
        "            r0 = df_two_sum(r0, float2(y, 0.0f));\n"
        "            r1 = df_two_sum(r1, float2(b1 * y, 0.0f));\n"
        "            r2 = df_two_sum(r2, float2(b2 * y, 0.0f));\n"
        "            r3 = df_two_sum(r3, float2(b3 * y, 0.0f));\n"
        "            itm_f += 1.0f;\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 tg_s[15 * 8];\n"
        "    float2 vals[15] = {g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, r0, r1, r2, r3, float2(itm_f, 0.0f)};\n"
        "    for (uint q = 0u; q < 15u; q++) {\n"
        "        float2 v = simd_two_sum(vals[q]);\n"
        "        if (sid == 0u) tg_s[q * 8u + sg] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        for (uint q = 0u; q < 15u; q++) {\n"
        "            float2 v = (sid < 8u) ? tg_s[q * 8u + sid] : float2(0.0f);\n"
        "            v = simd_two_sum(v);\n"
        "            if (sid == 0u) partials[ulong(tgp) * 15ul + q] = v;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fin_lsm_solve4(\n"
        "    device const float2 *partials [[buffer(0)]],\n"
        "    device float *beta_out [[buffer(1)]],\n"
        "    constant LsmP &P [[buffer(2)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sid [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 tg_s[15 * 8];\n"
        "    threadgroup float2 tot[15];\n"
        "    for (uint q = 0u; q < 15u; q++) {\n"
        "        float2 acc = float2(0.0f);\n"
        "        for (uint i = lid; i < P.n_tg; i += 256u) {\n"
        "            acc = df_two_sum(acc, partials[ulong(i) * 15ul + q]);\n"
        "        }\n"
        "        acc = simd_two_sum(acc);\n"
        "        if (sid == 0u) tg_s[q * 8u + sg] = acc;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        for (uint q = 0u; q < 15u; q++) {\n"
        "            float2 v = (sid < 8u) ? tg_s[q * 8u + sid] : float2(0.0f);\n"
        "            v = simd_two_sum(v);\n"
        "            if (sid == 0u) tot[q] = v;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float itm = tot[14].x + tot[14].y;\n"
        "        if (itm <= 0.5f) {\n"
        "            beta_out[0] = 0.0f; beta_out[1] = 0.0f; beta_out[2] = 0.0f; beta_out[3] = 0.0f; beta_out[4] = 0.0f;\n"
        "            return;\n"
        "        }\n"
        "        float2 A[4][4];\n"
        "        A[0][0] = tot[0]; A[0][1] = tot[1]; A[0][2] = tot[2]; A[0][3] = tot[3];\n"
        "        A[1][0] = tot[1]; A[1][1] = tot[4]; A[1][2] = tot[5]; A[1][3] = tot[6];\n"
        "        A[2][0] = tot[2]; A[2][1] = tot[5]; A[2][2] = tot[7]; A[2][3] = tot[8];\n"
        "        A[3][0] = tot[3]; A[3][1] = tot[6]; A[3][2] = tot[8]; A[3][3] = tot[9];\n"
        "        float tr = (A[0][0].x + A[1][1].x + A[2][2].x + A[3][3].x) * 0.25f;\n"
        "        float reg = 1e-6f * tr + 1e-10f;\n"
        "        for (int i = 0; i < 4; i++) A[i][i] = df_two_sum(A[i][i], float2(reg, 0.0f));\n"
        "        float2 L[4][4];\n"
        "        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) L[i][j] = float2(0.0f);\n"
        "        for (int i = 0; i < 4; i++) {\n"
        "            for (int j = 0; j <= i; j++) {\n"
        "                float2 sm = A[i][j];\n"
        "                for (int k = 0; k < j; k++) sm = df_sub(sm, df_mul(L[i][k], L[j][k]));\n"
        "                if (i == j) {\n"
        "                    if (!(sm.x > 1e-30f)) sm = float2(1e-30f, 0.0f);\n"
        "                    L[i][j] = df_sqrt(sm);\n"
        "                } else {\n"
        "                    L[i][j] = df_div(sm, L[j][j]);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float2 y[4];\n"
        "        for (int i = 0; i < 4; i++) {\n"
        "            float2 sm = tot[10 + i];\n"
        "            for (int k = 0; k < i; k++) sm = df_sub(sm, df_mul(L[i][k], y[k]));\n"
        "            y[i] = df_div(sm, L[i][i]);\n"
        "        }\n"
        "        float2 xv[4];\n"
        "        for (int i = 3; i >= 0; i--) {\n"
        "            float2 sm = y[i];\n"
        "            for (int k = i + 1; k < 4; k++) sm = df_sub(sm, df_mul(L[k][i], xv[k]));\n"
        "            xv[i] = df_div(sm, L[i][i]);\n"
        "        }\n"
        "        for (int i = 0; i < 4; i++) {\n"
        "            float fv = xv[i].x + xv[i].y;\n"
        "            beta_out[i] = isfinite(fv) ? fv : 0.0f;\n"
        "        }\n"
        "        beta_out[4] = 1.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fin_lsm_update(\n"
        "    device const float *paths [[buffer(0)]],\n"
        "    device const float *beta [[buffer(1)]],\n"
        "    device float *cf [[buffer(2)]],\n"
        "    device uint *ex_step [[buffer(3)]],\n"
        "    constant LsmP &P [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_paths) return;\n"
        "    float y = P.df * cf[gid];\n"
        "    if (beta[4] > 0.5f) {\n"
        "        float s = paths[ulong(P.step_idx) * ulong(P.n_paths) + gid];\n"
        "        float h = P.is_put ? (P.strike - s) : (s - P.strike);\n"
        "        if (h > 0.0f) {\n"
        "            float x = min(s * P.inv_strike, 16.0f);\n"
        "            float x2 = x * x;\n"
        "            float b1 = 1.0f - x;\n"
        "            float b2 = fma(0.5f, x2, fma(-2.0f, x, 1.0f));\n"
        "            float b3 = fma(-(1.0f / 6.0f) * x, x2, fma(1.5f, x2, fma(-3.0f, x, 1.0f)));\n"
        "            float cont = fma(beta[3], b3, fma(beta[2], b2, fma(beta[1], b1, beta[0])));\n"
        "            if (h >= cont) { cf[gid] = h; ex_step[gid] = P.step_idx + 1u; return; }\n"
        "        }\n"
        "    }\n"
        "    cf[gid] = y;\n"
        "}\n"
        "\n"
        "kernel void fin_lsm_discount(\n"
        "    device float *cf [[buffer(0)]],\n"
        "    constant LsmP &P [[buffer(1)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_paths) return;\n"
        "    cf[gid] *= P.df;\n"
        "}\n"
        "\n"
        "// Final pass 1: reduce sum(val), sum(pair_val^2), ex_cnt, sum_ex_t\n"
        "kernel void fin_lsm_final_p1(\n"
        "    device const float *cf [[buffer(0)]],\n"
        "    device const uint *ex_step [[buffer(1)]],\n"
        "    device float2 *partials [[buffer(2)]],\n"
        "    constant LsmP &P [[buffer(3)]],\n"
        "    uint tgp [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sid [[thread_index_in_simdgroup]]) {\n"
        "    uint n_work = P.anti ? (P.n_paths >> 1) : P.n_paths;\n"
        "    uint half_p = P.n_paths >> 1;\n"
        "    uint stride = P.n_tg * 256u;\n"
        "    float2 sv = float2(0.0f), sv2 = float2(0.0f), sec = float2(0.0f), set = float2(0.0f);\n"
        "    for (uint i = tgp * 256u + lid; i < n_work; i += stride) {\n"
        "        float v0 = P.df * cf[i];\n"
        "        uint e0 = ex_step[i];\n"
        "        if (P.anti) {\n"
        "            float v1 = P.df * cf[half_p + i];\n"
        "            uint e1 = ex_step[half_p + i];\n"
        "            float avg = 0.5f * (v0 + v1);\n"
        "            sv = df_two_sum(sv, float2(v0 + v1, 0.0f));\n"
        "            sv2 = df_two_sum(sv2, float2(avg * avg, 0.0f));\n"
        "            float ec = (e0 > 0u ? 1.0f : 0.0f) + (e1 > 0u ? 1.0f : 0.0f);\n"
        "            float et = (float(e0) + float(e1)) * P.dt;\n"
        "            sec = df_two_sum(sec, float2(ec, 0.0f));\n"
        "            set = df_two_sum(set, float2(et, 0.0f));\n"
        "        } else {\n"
        "            sv = df_two_sum(sv, float2(v0, 0.0f));\n"
        "            sv2 = df_two_sum(sv2, float2(v0 * v0, 0.0f));\n"
        "            if (e0 > 0u) {\n"
        "                sec = df_two_sum(sec, float2(1.0f, 0.0f));\n"
        "                set = df_two_sum(set, float2(float(e0) * P.dt, 0.0f));\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 tg_s[4 * 8];\n"
        "    float2 vs[4] = {sv, sv2, sec, set};\n"
        "    for (uint q = 0u; q < 4u; q++) {\n"
        "        float2 v = simd_two_sum(vs[q]);\n"
        "        if (sid == 0u) tg_s[q * 8u + sg] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        for (uint q = 0u; q < 4u; q++) {\n"
        "            float2 v = (sid < 8u) ? tg_s[q * 8u + sid] : float2(0.0f);\n"
        "            v = simd_two_sum(v);\n"
        "            if (sid == 0u) partials[ulong(tgp) * 4ul + q] = v;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void fin_lsm_final_p2(\n"
        "    device const float2 *partials [[buffer(0)]],\n"
        "    device float *summary_out [[buffer(1)]],\n"
        "    constant LsmP &P [[buffer(2)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sid [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 tg_s[4 * 8];\n"
        "    threadgroup float2 tot[4];\n"
        "    for (uint q = 0u; q < 4u; q++) {\n"
        "        float2 acc = float2(0.0f);\n"
        "        for (uint i = lid; i < P.n_tg; i += 256u) acc = df_two_sum(acc, partials[ulong(i) * 4ul + q]);\n"
        "        acc = simd_two_sum(acc);\n"
        "        if (sid == 0u) tg_s[q * 8u + sg] = acc;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        for (uint q = 0u; q < 4u; q++) {\n"
        "            float2 v = (sid < 8u) ? tg_s[q * 8u + sid] : float2(0.0f);\n"
        "            v = simd_two_sum(v);\n"
        "            if (sid == 0u) tot[q] = v;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 n_paths_df = df_from_u32(P.n_paths);\n"
        "        float2 mean_v = df_div(tot[0], n_paths_df);\n"
        "        uint n_w = P.anti ? (P.n_paths >> 1) : P.n_paths;\n"
        "        float2 ex2 = df_div(tot[1], df_from_u32(n_w));\n"
        "        float2 var_v = df_sub(ex2, df_mul(mean_v, mean_v));\n"
        "        float2 se2 = (n_w > 1u) ? df_div(var_v, df_from_u32(n_w - 1u)) : float2(0.0f);\n"
        "        float se = precise::sqrt(max(0.0f, se2.x + se2.y));\n"
        "        float imm = P.is_put ? max(P.strike - P.spot, 0.0f) : max(P.spot - P.strike, 0.0f);\n"
        "        float mv = mean_v.x + mean_v.y;\n"
        "        float ec = tot[2].x + tot[2].y;\n"
        "        float2 ec_rate = df_div(tot[2], n_paths_df);\n"
        "        float2 et_mean = (ec > 0.5f) ? df_div(tot[3], tot[2]) : float2(0.0f);\n"
        "        summary_out[0] = max(imm, mv);\n"
        "        summary_out[1] = se;\n"
        "        summary_out[2] = ec_rate.x + ec_rate.y;\n"
        "        summary_out[3] = et_mean.x + et_mean.y;\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Pillar 5: Zero-Materialization Correlated Portfolio VaR / CVaR ----\n"
        "// Pre-transpose chol_l[M, M] -> LT[M_pad32, M_pad32] and precompute options.\n"
        "kernel void fin_var_prep(\n"
        "    device const float *chol_l [[buffer(0)]],\n"
        "    device const VarOption *opts [[buffer(1)]],\n"
        "    device float *LT [[buffer(2)]],\n"
        "    device VarOptPre *opt_pre [[buffer(3)]],\n"
        "    device atomic_uint *hist11 [[buffer(4)]],\n"
        "    device float2 *sum_out [[buffer(5)]],\n"
        "    constant VarP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint mp = (P.n_assets + 31u) & ~31u;\n"
        "    uint tot_lt = mp * mp;\n"
        "    if (gid < tot_lt) {\n"
        "        uint r = gid / mp, c = gid - r * mp;\n"
        "        // LT[r, c] = L[c, r] when r <= c < M (lower-triangular L)\n"
        "        float v = (r <= c && c < P.n_assets) ? chol_l[c * P.n_assets + r] : 0.0f;\n"
        "        LT[gid] = v;\n"
        "    }\n"
        "    if (gid < P.n_options) {\n"
        "        VarOption o = opts[gid];\n"
        "        float vst = o.vol * precise::sqrt(o.maturity);\n"
        "        VarOptPre pr;\n"
        "        pr.asset_idx = o.asset_idx;\n"
        "        pr.is_put = o.is_put;\n"
        "        pr.position = o.position;\n"
        "        pr.spot_dfq = o.spot * fin_exp(-o.div_yield * o.maturity);\n"
        "        pr.log_s_over_k = fin_log(o.spot) - fin_log(o.strike);\n"
        "        pr.drift_t = (o.rate - o.div_yield + 0.5f * o.vol * o.vol) * o.maturity;\n"
        "        pr.inv_vst = 1.0f / vst;\n"
        "        pr.vst = vst;\n"
        "        pr.kd = o.strike * fin_exp(-o.rate * o.maturity);\n"
        "        pr.base_price = o.base_price;\n"
        "        opt_pre[gid] = pr;\n"
        "    }\n"
        "    if (gid < 2048u) {\n"
        "        atomic_store_explicit(&hist11[gid], 0u, memory_order_relaxed);\n"
        "    }\n"
        "    if (gid < 2u) {\n"
        "        sum_out[gid] = float2(0.0f, 0.0f);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Zero-materialization simdgroup_matrix<float,8,8> scenario engine for M <= 128\n"
        "// 128 threads = 4 simdgroups, 32 scenarios/tile, TG SRAM = 28.5 KiB (G+Z+hist+pnl)\n"
        "kernel void fin_var_scen_mma128(\n"
        "    device const float *LT [[buffer(0)]],\n"
        "    device const float *mu [[buffer(1)]],\n"
        "    device const float *delta [[buffer(2)]],\n"
        "    device const float *gamma [[buffer(3)]],\n"
        "    device const VarOptPre *opts [[buffer(4)]],\n"
        "    device float *pnl_out [[buffer(5)]],\n"
        "    device atomic_uint *g_hist11 [[buffer(6)]],\n"
        "    device float2 *tg_sums [[buffer(7)]],\n"
        "    constant VarP &P [[buffer(8)]],\n"
        "    uint tgp [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sid [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float G_tg[32 * 128];\n"
        "    threadgroup float Z_blk[32 * 32];\n"
        "    threadgroup float tg_pnl[4 * 32];\n"
        "    threadgroup atomic_uint tg_h[2048];\n"
        "\n"
        "    for (uint b = lid; b < 2048u; b += 128u) {\n"
        "        atomic_store_explicit(&tg_h[b], 0u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    const uint M = P.n_assets;\n"
        "    const uint mp = (M + 31u) & ~31u;\n"
        "    const uint K = P.n_options;\n"
        "    const uint n_q = (M + 3u) >> 2;\n"
        "    const uint half_s = P.n_scen >> 1;\n"
        "    const uint tag = P.anti ? 0x56415230u : 0x56415231u;\n"
        "    const uint tot_cnt = P.s_end - P.s_start;\n"
        "    const uint n_tiles = (tot_cnt + 31u) >> 5;\n"
        "    float2 acc_sum = float2(0.0f), acc_sq = float2(0.0f);\n"
        "\n"
        "    for (uint tile = tgp; tile < n_tiles; tile += P.n_tg) {\n"
        "        uint base_s = P.s_start + (tile << 5);\n"
        "        // 1. Generate G[32][mp] into TG SRAM (zero DRAM)\n"
        "        uint total_quads = 32u * (mp >> 2);\n"
        "        for (uint w = lid; w < total_quads; w += 128u) {\n"
        "            uint q = w % (mp >> 2);\n"
        "            uint sl = w / (mp >> 2);\n"
        "            uint s_abs = base_s + sl;\n"
        "            uint off = sl * mp + (q << 2);\n"
        "            if (s_abs < P.s_end && q < n_q) {\n"
        "                uint pair = (P.anti && s_abs >= half_s) ? (s_abs - half_s) : s_abs;\n"
        "                float sgn = (P.anti && s_abs >= half_s) ? -1.0f : 1.0f;\n"
        "                float4 z = philox_normals4(pair, q, tag, P.seed_lo, P.seed_hi) * sgn;\n"
        "                uint base_a = q << 2;\n"
        "                G_tg[off + 0u] = (base_a + 0u < M) ? z.x : 0.0f;\n"
        "                G_tg[off + 1u] = (base_a + 1u < M) ? z.y : 0.0f;\n"
        "                G_tg[off + 2u] = (base_a + 2u < M) ? z.z : 0.0f;\n"
        "                G_tg[off + 3u] = (base_a + 3u < M) ? z.w : 0.0f;\n"
        "            } else {\n"
        "                G_tg[off + 0u] = 0.0f; G_tg[off + 1u] = 0.0f;\n"
        "                G_tg[off + 2u] = 0.0f; G_tg[off + 3u] = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        float my_pnl = 0.0f;\n"
        "        for (uint i0 = 0u; i0 < M; i0 += 32u) {\n"
        "            simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "            simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "            simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "            simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "            uint k_lim = min(i0 + 32u, mp);\n"
        "            for (uint kk = 0u; kk < k_lim; kk += 8u) {\n"
        "                simdgroup_float8x8 a, b0, b1, b2, b3;\n"
        "                simdgroup_load(a, G_tg + (sg * 8u) * mp + kk, mp);\n"
        "                simdgroup_load(b0, LT + ulong(kk) * mp + i0, mp);\n"
        "                simdgroup_load(b1, LT + ulong(kk) * mp + i0 + 8u, mp);\n"
        "                simdgroup_load(b2, LT + ulong(kk) * mp + i0 + 16u, mp);\n"
        "                simdgroup_load(b3, LT + ulong(kk) * mp + i0 + 24u, mp);\n"
        "                simdgroup_multiply_accumulate(c0, a, b0, c0);\n"
        "                simdgroup_multiply_accumulate(c1, a, b1, c1);\n"
        "                simdgroup_multiply_accumulate(c2, a, b2, c2);\n"
        "                simdgroup_multiply_accumulate(c3, a, b3, c3);\n"
        "            }\n"
        "            simdgroup_store(c0, Z_blk + (sg * 8u) * 32u + 0u, 32u);\n"
        "            simdgroup_store(c1, Z_blk + (sg * 8u) * 32u + 8u, 32u);\n"
        "            simdgroup_store(c2, Z_blk + (sg * 8u) * 32u + 16u, 32u);\n"
        "            simdgroup_store(c3, Z_blk + (sg * 8u) * 32u + 24u, 32u);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "            uint s_abs = base_s + sid;\n"
        "            if (s_abs < P.s_end) {\n"
        "                uint a_lo = i0 + sg * 8u;\n"
        "                uint a_hi = min(a_lo + 8u, M);\n"
        "                for (uint ai = a_lo; ai < a_hi; ai++) {\n"
        "                    float ri = Z_blk[sid * 32u + (ai - i0)] + (P.has_mu ? mu[ai] : 0.0f);\n"
        "                    my_pnl = fma(delta[ai], ri, my_pnl);\n"
        "                    if (P.has_gamma) my_pnl = fma(0.5f * gamma[ai], ri * ri, my_pnl);\n"
        "                }\n"
        "                for (uint k = 0u; k < K; k++) {\n"
        "                    uint aidx = opts[k].asset_idx;\n"
        "                    if (aidx >= a_lo && aidx < a_hi) {\n"
        "                        VarOptPre o = opts[k];\n"
        "                        float ra = Z_blk[sid * 32u + (aidx - i0)] + (P.has_mu ? mu[aidx] : 0.0f);\n"
        "                        float sd = o.spot_dfq * fin_exp(ra);\n"
        "                        float d1 = (o.log_s_over_k + ra + o.drift_t) * o.inv_vst;\n"
        "                        float d2 = d1 - o.vst;\n"
        "                        float val = (o.is_put == 0u)\n"
        "                            ? fma(sd, fin_norm_cdf(d1), -o.kd * fin_norm_cdf(d2))\n"
        "                            : fma(o.kd, fin_norm_cdf(-d2), -sd * fin_norm_cdf(-d1));\n"
        "                        my_pnl = fma(o.position, val - o.base_price, my_pnl);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        tg_pnl[sg * 32u + sid] = my_pnl;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint s_abs = base_s + sid;\n"
        "            if (s_abs < P.s_end) {\n"
        "                float pv = (tg_pnl[sid] + tg_pnl[32u + sid]) + (tg_pnl[64u + sid] + tg_pnl[96u + sid]);\n"
        "                pnl_out[s_abs] = pv;\n"
        "                acc_sum = df_two_sum(acc_sum, float2(pv, 0.0f));\n"
        "                acc_sq = df_two_sum(acc_sq, float2(pv * pv, 0.0f));\n"
        "                uint key = float_order_key(-pv);\n"
        "                atomic_fetch_add_explicit(&tg_h[key >> 21], 1u, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Flush TG histogram & compensated sums\n"
        "    for (uint b = lid; b < 2048u; b += 128u) {\n"
        "        uint c = atomic_load_explicit(&tg_h[b], memory_order_relaxed);\n"
        "        if (c > 0u) atomic_fetch_add_explicit(&g_hist11[b], c, memory_order_relaxed);\n"
        "    }\n"
        "    if (sg == 0u) {\n"
        "        float2 ts = simd_two_sum(acc_sum);\n"
        "        float2 tq = simd_two_sum(acc_sq);\n"
        "        if (sid == 0u) {\n"
        "            tg_sums[ulong(tgp) * 2ul + 0ul] = ts;\n"
        "            tg_sums[ulong(tgp) * 2ul + 1ul] = tq;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// General zero-materialization MMA kernel for M in (128, 256] (16 scen/tile, 64 threads)\n"
        "kernel void fin_var_scen_mma256(\n"
        "    device const float *LT [[buffer(0)]],\n"
        "    device const float *mu [[buffer(1)]],\n"
        "    device const float *delta [[buffer(2)]],\n"
        "    device const float *gamma [[buffer(3)]],\n"
        "    device const VarOptPre *opts [[buffer(4)]],\n"
        "    device float *pnl_out [[buffer(5)]],\n"
        "    device atomic_uint *g_hist11 [[buffer(6)]],\n"
        "    device float2 *tg_sums [[buffer(7)]],\n"
        "    constant VarP &P [[buffer(8)]],\n"
        "    uint tgp [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sid [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float G_tg[16 * 256];\n"
        "    threadgroup float Z_blk[16 * 32];\n"
        "    threadgroup float tg_pnl[4 * 16];\n"
        "    threadgroup atomic_uint tg_h[2048];\n"
        "\n"
        "    for (uint b = lid; b < 2048u; b += 64u) {\n"
        "        atomic_store_explicit(&tg_h[b], 0u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    const uint M = P.n_assets;\n"
        "    const uint mp = (M + 31u) & ~31u;\n"
        "    const uint K = P.n_options;\n"
        "    const uint n_q = (M + 3u) >> 2;\n"
        "    const uint half_s = P.n_scen >> 1;\n"
        "    const uint tag = P.anti ? 0x56415230u : 0x56415231u;\n"
        "    const uint tot_cnt = P.s_end - P.s_start;\n"
        "    const uint n_tiles = (tot_cnt + 15u) >> 4;\n"
        "    float2 acc_sum = float2(0.0f), acc_sq = float2(0.0f);\n"
        "\n"
        "    for (uint tile = tgp; tile < n_tiles; tile += P.n_tg) {\n"
        "        uint base_s = P.s_start + (tile << 4);\n"
        "        uint total_quads = 16u * (mp >> 2);\n"
        "        for (uint w = lid; w < total_quads; w += 64u) {\n"
        "            uint q = w % (mp >> 2);\n"
        "            uint sl = w / (mp >> 2);\n"
        "            uint s_abs = base_s + sl;\n"
        "            uint off = sl * mp + (q << 2);\n"
        "            if (s_abs < P.s_end && q < n_q) {\n"
        "                uint pair = (P.anti && s_abs >= half_s) ? (s_abs - half_s) : s_abs;\n"
        "                float sgn = (P.anti && s_abs >= half_s) ? -1.0f : 1.0f;\n"
        "                float4 z = philox_normals4(pair, q, tag, P.seed_lo, P.seed_hi) * sgn;\n"
        "                uint base_a = q << 2;\n"
        "                G_tg[off + 0u] = (base_a + 0u < M) ? z.x : 0.0f;\n"
        "                G_tg[off + 1u] = (base_a + 1u < M) ? z.y : 0.0f;\n"
        "                G_tg[off + 2u] = (base_a + 2u < M) ? z.z : 0.0f;\n"
        "                G_tg[off + 3u] = (base_a + 3u < M) ? z.w : 0.0f;\n"
        "            } else {\n"
        "                G_tg[off + 0u] = 0.0f; G_tg[off + 1u] = 0.0f;\n"
        "                G_tg[off + 2u] = 0.0f; G_tg[off + 3u] = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float my_pnl = 0.0f;\n"
        "        for (uint i0 = 0u; i0 < M; i0 += 32u) {\n"
        "            simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "            simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "            simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "            simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "            uint k_lim = min(i0 + 32u, mp);\n"
        "            for (uint kk = 0u; kk < k_lim; kk += 8u) {\n"
        "                simdgroup_float8x8 a, b0, b1, b2, b3;\n"
        "                simdgroup_load(a, G_tg + (sg * 8u) * mp + kk, mp);\n"
        "                simdgroup_load(b0, LT + ulong(kk) * mp + i0, mp);\n"
        "                simdgroup_load(b1, LT + ulong(kk) * mp + i0 + 8u, mp);\n"
        "                simdgroup_load(b2, LT + ulong(kk) * mp + i0 + 16u, mp);\n"
        "                simdgroup_load(b3, LT + ulong(kk) * mp + i0 + 24u, mp);\n"
        "                simdgroup_multiply_accumulate(c0, a, b0, c0);\n"
        "                simdgroup_multiply_accumulate(c1, a, b1, c1);\n"
        "                simdgroup_multiply_accumulate(c2, a, b2, c2);\n"
        "                simdgroup_multiply_accumulate(c3, a, b3, c3);\n"
        "            }\n"
        "            simdgroup_store(c0, Z_blk + (sg * 8u) * 32u + 0u, 32u);\n"
        "            simdgroup_store(c1, Z_blk + (sg * 8u) * 32u + 8u, 32u);\n"
        "            simdgroup_store(c2, Z_blk + (sg * 8u) * 32u + 16u, 32u);\n"
        "            simdgroup_store(c3, Z_blk + (sg * 8u) * 32u + 24u, 32u);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint sl = lid & 15u;\n"
        "            uint grp = lid >> 4; // 0..3\n"
        "            uint s_abs = base_s + sl;\n"
        "            if (s_abs < P.s_end) {\n"
        "                uint a_lo = i0 + grp * 8u, a_hi = min(a_lo + 8u, M);\n"
        "                for (uint ai = a_lo; ai < a_hi; ai++) {\n"
        "                    float ri = Z_blk[sl * 32u + (ai - i0)] + (P.has_mu ? mu[ai] : 0.0f);\n"
        "                    my_pnl = fma(delta[ai], ri, my_pnl);\n"
        "                    if (P.has_gamma) my_pnl = fma(0.5f * gamma[ai], ri * ri, my_pnl);\n"
        "                }\n"
        "                for (uint k = 0u; k < K; k++) {\n"
        "                    uint aidx = opts[k].asset_idx;\n"
        "                    if (aidx >= a_lo && aidx < a_hi) {\n"
        "                        VarOptPre o = opts[k];\n"
        "                        float ra = Z_blk[sl * 32u + (aidx - i0)] + (P.has_mu ? mu[aidx] : 0.0f);\n"
        "                        float sd = o.spot_dfq * fin_exp(ra);\n"
        "                        float d1 = (o.log_s_over_k + ra + o.drift_t) * o.inv_vst;\n"
        "                        float d2 = d1 - o.vst;\n"
        "                        float val = (o.is_put == 0u)\n"
        "                            ? fma(sd, fin_norm_cdf(d1), -o.kd * fin_norm_cdf(d2))\n"
        "                            : fma(o.kd, fin_norm_cdf(-d2), -sd * fin_norm_cdf(-d1));\n"
        "                        my_pnl = fma(o.position, val - o.base_price, my_pnl);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        tg_pnl[(lid >> 4) * 16u + (lid & 15u)] = my_pnl;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < 16u) {\n"
        "            uint s_abs = base_s + lid;\n"
        "            if (s_abs < P.s_end) {\n"
        "                float pv = (tg_pnl[lid] + tg_pnl[16u + lid]) + (tg_pnl[32u + lid] + tg_pnl[48u + lid]);\n"
        "                pnl_out[s_abs] = pv;\n"
        "                acc_sum = df_two_sum(acc_sum, float2(pv, 0.0f));\n"
        "                acc_sq = df_two_sum(acc_sq, float2(pv * pv, 0.0f));\n"
        "                uint key = float_order_key(-pv);\n"
        "                atomic_fetch_add_explicit(&tg_h[key >> 21], 1u, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint b = lid; b < 2048u; b += 64u) {\n"
        "        uint c = atomic_load_explicit(&tg_h[b], memory_order_relaxed);\n"
        "        if (c > 0u) atomic_fetch_add_explicit(&g_hist11[b], c, memory_order_relaxed);\n"
        "    }\n"
        "    if (sg == 0u) {\n"
        "        float2 ts = simd_two_sum(acc_sum);\n"
        "        float2 tq = simd_two_sum(acc_sq);\n"
        "        if (sid == 0u) {\n"
        "            tg_sums[ulong(tgp) * 2ul + 0ul] = ts;\n"
        "            tg_sums[ulong(tgp) * 2ul + 1ul] = tq;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// VaR Pass 1b: reduce tg_sums -> meta_buf & locate MSB bucket b0\n"
        "// meta_u32[0]=b0, [1]=cum0, [2]=b1, [3]=cum1, [4]=gt_cnt_lo, [5]=gt_cnt_hi\n"
        "// meta_f2[0]=sum_pnl, [1]=mean_pnl, [2]=gt_sum_p2, [3]=sq_centered_p2, [4]=gt_sum_p3\n"
        "kernel void fin_var_find_b0(\n"
        "    device const uint *g_hist11 [[buffer(0)]],\n"
        "    device const float2 *tg_sums [[buffer(1)]],\n"
        "    device uint *meta_u [[buffer(2)]],\n"
        "    device float2 *meta_f [[buffer(3)]],\n"
        "    device atomic_uint *g_hmid [[buffer(4)]],\n"
        "    constant VarP &P [[buffer(5)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sid [[thread_index_in_simdgroup]]) {\n"
        "    for (uint b = lid; b < 2048u; b += 256u) {\n"
        "        atomic_store_explicit(&g_hmid[b], 0u, memory_order_relaxed);\n"
        "    }\n"
        "    float2 s_p = float2(0.0f);\n"
        "    for (uint i = lid; i < P.n_tg; i += 256u) s_p = df_two_sum(s_p, tg_sums[ulong(i) * 2ul]);\n"
        "    s_p = simd_two_sum(s_p);\n"
        "    threadgroup float2 tgs[8];\n"
        "    if (sid == 0u) tgs[sg] = s_p;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float2 v = (sid < 8u) ? tgs[sid] : float2(0.0f);\n"
        "        v = simd_two_sum(v);\n"
        "        if (sid == 0u) {\n"
        "            meta_f[0] = v;\n"
        "            meta_f[1] = df_div(v, df_from_u32(P.n_scen));\n"
        "            uint cum = 0u, b0 = 2047u;\n"
        "            for (uint b = 0u; b < 2048u; b++) {\n"
        "                uint c = g_hist11[b];\n"
        "                if (cum + c > P.k_var) { b0 = b; break; }\n"
        "                cum += c;\n"
        "            }\n"
        "            meta_u[0] = b0;\n"
        "            meta_u[1] = cum;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// VaR Pass 2: 11-bit middle histogram + gt_sum/gt_cnt + centered variance\n"
        "kernel void fin_var_pass2(\n"
        "    device const float *pnl [[buffer(0)]],\n"
        "    device const uint *meta_u [[buffer(1)]],\n"
        "    device const float2 *meta_f [[buffer(2)]],\n"
        "    device atomic_uint *g_hmid [[buffer(3)]],\n"
        "    device float2 *p2_out [[buffer(4)]],\n"
        "    constant VarP &P [[buffer(5)]],\n"
        "    uint tgp [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sid [[thread_index_in_simdgroup]]) {\n"
        "    uint b0 = meta_u[0];\n"
        "    float mp = meta_f[1].x + meta_f[1].y;\n"
        "    uint stride = P.n_tg * 256u;\n"
        "    float2 gt_s = float2(0.0f), sq_c = float2(0.0f);\n"
        "    float gt_cf = 0.0f;\n"
        "    for (uint s = tgp * 256u + lid; s < P.n_scen; s += stride) {\n"
        "        float pv = pnl[s];\n"
        "        float dp = pv - mp;\n"
        "        sq_c = df_two_sum(sq_c, float2(dp * dp, 0.0f));\n"
        "        float loss = -pv;\n"
        "        uint key = float_order_key(loss);\n"
        "        uint hb = key >> 21;\n"
        "        if (hb > b0) {\n"
        "            gt_s = df_two_sum(gt_s, float2(loss, 0.0f));\n"
        "            gt_cf += 1.0f;\n"
        "        } else if (hb == b0) {\n"
        "            atomic_fetch_add_explicit(&g_hmid[(key >> 10) & 2047u], 1u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 tgs[3 * 8];\n"
        "    float2 vs[3] = {gt_s, sq_c, float2(gt_cf, 0.0f)};\n"
        "    for (uint q = 0u; q < 3u; q++) {\n"
        "        float2 v = simd_two_sum(vs[q]);\n"
        "        if (sid == 0u) tgs[q * 8u + sg] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        for (uint q = 0u; q < 3u; q++) {\n"
        "            float2 v = (sid < 8u) ? tgs[q * 8u + sid] : float2(0.0f);\n"
        "            v = simd_two_sum(v);\n"
        "            if (sid == 0u) p2_out[ulong(tgp) * 3ul + q] = v;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fin_var_find_b1(\n"
        "    device const uint *g_hmid [[buffer(0)]],\n"
        "    device const float2 *p2_out [[buffer(1)]],\n"
        "    device uint *meta_u [[buffer(2)]],\n"
        "    device float2 *meta_f [[buffer(3)]],\n"
        "    device atomic_uint *g_hlo [[buffer(4)]],\n"
        "    constant VarP &P [[buffer(5)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sid [[thread_index_in_simdgroup]]) {\n"
        "    for (uint b = lid; b < 1024u; b += 256u) {\n"
        "        atomic_store_explicit(&g_hlo[b], 0u, memory_order_relaxed);\n"
        "    }\n"
        "    float2 a0 = float2(0.0f), a1 = float2(0.0f), a2 = float2(0.0f);\n"
        "    for (uint i = lid; i < P.n_tg; i += 256u) {\n"
        "        a0 = df_two_sum(a0, p2_out[ulong(i) * 3ul + 0ul]);\n"
        "        a1 = df_two_sum(a1, p2_out[ulong(i) * 3ul + 1ul]);\n"
        "        a2 = df_two_sum(a2, p2_out[ulong(i) * 3ul + 2ul]);\n"
        "    }\n"
        "    threadgroup float2 tgs[3 * 8];\n"
        "    float2 vs[3] = {a0, a1, a2};\n"
        "    for (uint q = 0u; q < 3u; q++) {\n"
        "        float2 v = simd_two_sum(vs[q]);\n"
        "        if (sid == 0u) tgs[q * 8u + sg] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float2 tot[3];\n"
        "        for (uint q = 0u; q < 3u; q++) {\n"
        "            float2 v = (sid < 8u) ? tgs[q * 8u + sid] : float2(0.0f);\n"
        "            tot[q] = simd_two_sum(v);\n"
        "        }\n"
        "        if (sid == 0u) {\n"
        "            meta_f[2] = tot[0]; // gt_sum p2\n"
        "            meta_f[3] = tot[1]; // sq_c\n"
        "            meta_f[4] = tot[2]; // gt_cnt p2\n"
        "            uint cum = meta_u[1], b1 = 2047u;\n"
        "            for (uint b = 0u; b < 2048u; b++) {\n"
        "                uint c = g_hmid[b];\n"
        "                if (cum + c > P.k_var) { b1 = b; break; }\n"
        "                cum += c;\n"
        "            }\n"
        "            meta_u[2] = b1;\n"
        "            meta_u[3] = cum;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fin_var_pass3(\n"
        "    device const float *pnl [[buffer(0)]],\n"
        "    device const uint *meta_u [[buffer(1)]],\n"
        "    device atomic_uint *g_hlo [[buffer(2)]],\n"
        "    device float2 *p3_out [[buffer(3)]],\n"
        "    constant VarP &P [[buffer(4)]],\n"
        "    uint tgp [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sid [[thread_index_in_simdgroup]]) {\n"
        "    uint b0 = meta_u[0], b1 = meta_u[2];\n"
        "    uint stride = P.n_tg * 256u;\n"
        "    float2 gt_s = float2(0.0f);\n"
        "    float gt_cf = 0.0f;\n"
        "    for (uint s = tgp * 256u + lid; s < P.n_scen; s += stride) {\n"
        "        float loss = -pnl[s];\n"
        "        uint key = float_order_key(loss);\n"
        "        if ((key >> 21) == b0) {\n"
        "            uint mb = (key >> 10) & 2047u;\n"
        "            if (mb > b1) {\n"
        "                gt_s = df_two_sum(gt_s, float2(loss, 0.0f));\n"
        "                gt_cf += 1.0f;\n"
        "            } else if (mb == b1) {\n"
        "                atomic_fetch_add_explicit(&g_hlo[key & 1023u], 1u, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 tgs[2 * 8];\n"
        "    float2 v0 = simd_two_sum(gt_s);\n"
        "    float2 v1 = simd_two_sum(float2(gt_cf, 0.0f));\n"
        "    if (sid == 0u) { tgs[sg] = v0; tgs[8u + sg] = v1; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float2 r0 = simd_two_sum((sid < 8u) ? tgs[sid] : float2(0.0f));\n"
        "        float2 r1 = simd_two_sum((sid < 8u) ? tgs[8u + sid] : float2(0.0f));\n"
        "        if (sid == 0u) {\n"
        "            p3_out[ulong(tgp) * 2ul + 0ul] = r0;\n"
        "            p3_out[ulong(tgp) * 2ul + 1ul] = r1;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fin_var_finalize(\n"
        "    device const uint *g_hlo [[buffer(0)]],\n"
        "    device const float2 *p3_out [[buffer(1)]],\n"
        "    device const uint *meta_u [[buffer(2)]],\n"
        "    device const float2 *meta_f [[buffer(3)]],\n"
        "    device float *summary_out [[buffer(4)]],\n"
        "    constant VarP &P [[buffer(5)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sid [[thread_index_in_simdgroup]]) {\n"
        "    float2 a0 = float2(0.0f), a1 = float2(0.0f);\n"
        "    for (uint i = lid; i < P.n_tg; i += 256u) {\n"
        "        a0 = df_two_sum(a0, p3_out[ulong(i) * 2ul + 0ul]);\n"
        "        a1 = df_two_sum(a1, p3_out[ulong(i) * 2ul + 1ul]);\n"
        "    }\n"
        "    threadgroup float2 tgs[2 * 8];\n"
        "    float2 v0 = simd_two_sum(a0), v1 = simd_two_sum(a1);\n"
        "    if (sid == 0u) { tgs[sg] = v0; tgs[8u + sg] = v1; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float2 r0 = simd_two_sum((sid < 8u) ? tgs[sid] : float2(0.0f));\n"
        "        float2 r1 = simd_two_sum((sid < 8u) ? tgs[8u + sid] : float2(0.0f));\n"
        "        if (sid == 0u) {\n"
        "            uint b0 = meta_u[0], b1 = meta_u[2], cum = meta_u[3];\n"
        "            uint b2 = 1023u;\n"
        "            for (uint b = 0u; b < 1024u; b++) {\n"
        "                uint c = g_hlo[b];\n"
        "                if (cum + c > P.k_var) { b2 = b; break; }\n"
        "                cum += c;\n"
        "            }\n"
        "            float2 gt_sum = df_two_sum(meta_f[2], r0);\n"
        "            float2 gt_cnt = df_two_sum(meta_f[4], r1);\n"
        "            for (uint b = b2 + 1u; b < 1024u; b++) {\n"
        "                uint c = g_hlo[b];\n"
        "                if (c > 0u) {\n"
        "                    float lv = order_key_to_float((b0 << 21) | (b1 << 10) | b);\n"
        "                    float2 cd = df_from_u32(c);\n"
        "                    gt_sum = df_two_sum(gt_sum, df_mul(cd, float2(lv, 0.0f)));\n"
        "                    gt_cnt = df_two_sum(gt_cnt, cd);\n"
        "                }\n"
        "            }\n"
        "            float var_val = order_key_to_float((b0 << 21) | (b1 << 10) | b2);\n"
        "            float2 tail_cnt = df_from_u32(P.n_scen - P.k_var);\n"
        "            float2 eq_cnt = df_sub(tail_cnt, gt_cnt);\n"
        "            if (eq_cnt.x + eq_cnt.y < 0.0f) eq_cnt = float2(0.0f);\n"
        "            float2 cvar_num = df_two_sum(gt_sum, df_mul(eq_cnt, float2(var_val, 0.0f)));\n"
        "            float2 cvar_v = df_div(cvar_num, tail_cnt);\n"
        "            float cvar_f = max(var_val, cvar_v.x + cvar_v.y);\n"
        "            float mean_f = meta_f[1].x + meta_f[1].y;\n"
        "            float2 std2 = (P.n_scen > 1u) ? df_div(meta_f[3], df_from_u32(P.n_scen - 1u)) : float2(0.0f);\n"
        "            float std_f = precise::sqrt(max(0.0f, std2.x + std2.y));\n"
        "            summary_out[0] = var_val;\n"
        "            summary_out[1] = cvar_f;\n"
        "            summary_out[2] = mean_f;\n"
        "            summary_out[3] = std_f;\n"
        "        }\n"
        "    }\n"
        "}\n";

    NSMutableString *s = [NSMutableString stringWithUTF8String:src_part1];
    [s appendString:[NSString stringWithUTF8String:src_part2]];
    return s;
}

// ---------------------------------------------------------------------------
// Per-Device Compiled Pipeline Cache (with ARC Cleanup on Partial Failure)
// ---------------------------------------------------------------------------

typedef struct fin_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> dummy_ro; // 64 B read-only placeholder; NEVER bound writable
    id<MTLComputePipelineState> bsm_greeks;
    id<MTLComputePipelineState> implied_vol;
    id<MTLComputePipelineState> pde1d_sg;
    id<MTLComputePipelineState> pde1d_gen;
    id<MTLComputePipelineState> heston_init;
    id<MTLComputePipelineState> heston_pred_x1;
    id<MTLComputePipelineState> heston_vsweep;
    id<MTLComputePipelineState> heston_corr_x2;
    id<MTLComputePipelineState> heston_interp;
    id<MTLComputePipelineState> lsm_gen_paths;
    id<MTLComputePipelineState> lsm_accum;
    id<MTLComputePipelineState> lsm_solve4;
    id<MTLComputePipelineState> lsm_update;
    id<MTLComputePipelineState> lsm_discount;
    id<MTLComputePipelineState> lsm_final_p1;
    id<MTLComputePipelineState> lsm_final_p2;
    id<MTLComputePipelineState> var_prep;
    id<MTLComputePipelineState> var_scen_mma128;
    id<MTLComputePipelineState> var_scen_mma256;
    id<MTLComputePipelineState> var_find_b0;
    id<MTLComputePipelineState> var_pass2;
    id<MTLComputePipelineState> var_find_b1;
    id<MTLComputePipelineState> var_pass3;
    id<MTLComputePipelineState> var_finalize;
    struct fin_gpu_cache *next;
} fin_gpu_cache;

static pthread_mutex_t g_fin_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static fin_gpu_cache *g_fin_caches = NULL;

static void clear_fin_cache(fin_gpu_cache *c)
{
    if (c == NULL) {
        return;
    }
    c->var_finalize = nil;
    c->var_pass3 = nil;
    c->var_find_b1 = nil;
    c->var_pass2 = nil;
    c->var_find_b0 = nil;
    c->var_scen_mma256 = nil;
    c->var_scen_mma128 = nil;
    c->var_prep = nil;
    c->lsm_final_p2 = nil;
    c->lsm_final_p1 = nil;
    c->lsm_discount = nil;
    c->lsm_update = nil;
    c->lsm_solve4 = nil;
    c->lsm_accum = nil;
    c->lsm_gen_paths = nil;
    c->heston_interp = nil;
    c->heston_corr_x2 = nil;
    c->heston_vsweep = nil;
    c->heston_pred_x1 = nil;
    c->heston_init = nil;
    c->pde1d_gen = nil;
    c->pde1d_sg = nil;
    c->implied_vol = nil;
    c->bsm_greeks = nil;
    c->dummy_ro = nil;
    c->lib = nil;
    c->dev = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        set_msg(msg, msg_sz, "missing Metal kernel function");
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        if (err != nil) {
            set_msg(msg, msg_sz, err.localizedDescription.UTF8String);
        } else {
            set_msg(msg, msg_sz, "failed to create Metal compute pipeline");
        }
        return nil;
    }
    return pso;
}

static bm_status get_or_build_cache(id<MTLDevice> dev, fin_gpu_cache **out,
                                    char *msg, size_t msg_sz)
{
    pthread_mutex_lock(&g_fin_cache_lock);
    for (fin_gpu_cache *it = g_fin_caches; it != NULL; it = it->next) {
        if (it->dev == dev) {
            *out = it;
            pthread_mutex_unlock(&g_fin_cache_lock);
            return BM_OK;
        }
    }
    pthread_mutex_unlock(&g_fin_cache_lock);

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:fin_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (err != nil) {
            set_msg(msg, msg_sz, err.localizedDescription.UTF8String);
        } else {
            set_msg(msg, msg_sz, "Metal shader compilation failed");
        }
        return BM_ERR_METAL;
    }

    fin_gpu_cache *c = (fin_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msg_sz, "out of host memory for GPU cache");
        return BM_ERR_MEMORY;
    }
    c->dev = dev;
    c->lib = lib;
    c->dummy_ro = [dev newBufferWithLength:64u
                                   options:MTLResourceStorageModePrivate];
    c->bsm_greeks = make_pso(dev, lib, @"fin_bsm_greeks", msg, msg_sz);
    c->implied_vol = make_pso(dev, lib, @"fin_implied_vol", msg, msg_sz);
    c->pde1d_sg = make_pso(dev, lib, @"fin_pde1d_sg", msg, msg_sz);
    c->pde1d_gen = make_pso(dev, lib, @"fin_pde1d_gen", msg, msg_sz);
    c->heston_init = make_pso(dev, lib, @"fin_heston_init", msg, msg_sz);
    c->heston_pred_x1 = make_pso(dev, lib, @"fin_heston_pred_x1", msg, msg_sz);
    c->heston_vsweep = make_pso(dev, lib, @"fin_heston_vsweep", msg, msg_sz);
    c->heston_corr_x2 = make_pso(dev, lib, @"fin_heston_corr_x2", msg, msg_sz);
    c->heston_interp = make_pso(dev, lib, @"fin_heston_interp", msg, msg_sz);
    c->lsm_gen_paths = make_pso(dev, lib, @"fin_lsm_gen_paths", msg, msg_sz);
    c->lsm_accum = make_pso(dev, lib, @"fin_lsm_accum", msg, msg_sz);
    c->lsm_solve4 = make_pso(dev, lib, @"fin_lsm_solve4", msg, msg_sz);
    c->lsm_update = make_pso(dev, lib, @"fin_lsm_update", msg, msg_sz);
    c->lsm_discount = make_pso(dev, lib, @"fin_lsm_discount", msg, msg_sz);
    c->lsm_final_p1 = make_pso(dev, lib, @"fin_lsm_final_p1", msg, msg_sz);
    c->lsm_final_p2 = make_pso(dev, lib, @"fin_lsm_final_p2", msg, msg_sz);
    c->var_prep = make_pso(dev, lib, @"fin_var_prep", msg, msg_sz);
    c->var_scen_mma128 =
        make_pso(dev, lib, @"fin_var_scen_mma128", msg, msg_sz);
    c->var_scen_mma256 =
        make_pso(dev, lib, @"fin_var_scen_mma256", msg, msg_sz);
    c->var_find_b0 = make_pso(dev, lib, @"fin_var_find_b0", msg, msg_sz);
    c->var_pass2 = make_pso(dev, lib, @"fin_var_pass2", msg, msg_sz);
    c->var_find_b1 = make_pso(dev, lib, @"fin_var_find_b1", msg, msg_sz);
    c->var_pass3 = make_pso(dev, lib, @"fin_var_pass3", msg, msg_sz);
    c->var_finalize = make_pso(dev, lib, @"fin_var_finalize", msg, msg_sz);

    if (c->dummy_ro == nil || c->bsm_greeks == nil || c->implied_vol == nil ||
        c->pde1d_sg == nil || c->pde1d_gen == nil || c->heston_init == nil ||
        c->heston_pred_x1 == nil || c->heston_vsweep == nil ||
        c->heston_corr_x2 == nil || c->heston_interp == nil ||
        c->lsm_gen_paths == nil || c->lsm_accum == nil ||
        c->lsm_solve4 == nil || c->lsm_update == nil ||
        c->lsm_discount == nil || c->lsm_final_p1 == nil ||
        c->lsm_final_p2 == nil || c->var_prep == nil ||
        c->var_scen_mma128 == nil || c->var_scen_mma256 == nil ||
        c->var_find_b0 == nil || c->var_pass2 == nil || c->var_find_b1 == nil ||
        c->var_pass3 == nil || c->var_finalize == nil) {
        clear_fin_cache(c);
        free(c);
        return BM_ERR_METAL;
    }

    pthread_mutex_lock(&g_fin_cache_lock);
    for (fin_gpu_cache *it = g_fin_caches; it != NULL; it = it->next) {
        if (it->dev == dev) {
            *out = it;
            pthread_mutex_unlock(&g_fin_cache_lock);
            clear_fin_cache(c);
            free(c);
            return BM_OK;
        }
    }
    c->next = g_fin_caches;
    g_fin_caches = c;
    *out = c;
    pthread_mutex_unlock(&g_fin_cache_lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers!)
// ---------------------------------------------------------------------------

#define FIN_PRIV_SLOTS 12
#define FIN_SHARED_SLOTS 3

enum {
    FIN_SC_WR_SINK = 0, // per-slot writable placeholder (never shared dummy_ro!)
    FIN_SC_PDE_GEN = 1,
    FIN_SC_H_META = 2,
    FIN_SC_H_V = 3,
    FIN_SC_H_Y0B = 4,
    FIN_SC_H_Y1 = 5,
    FIN_SC_H_Y2 = 6,
    FIN_SC_H_A2V = 7,
    FIN_SC_H_LAM = 8,
    FIN_SC_LSM_PATHS = 9,
    FIN_SC_LSM_AUX = 10, // packs cf, ex_step, partials, beta (or var scratch)
    FIN_SC_VAR_PNL = 11,
};

enum {
    FIN_SH_VAR_HIST = 0,
    FIN_SH_VAR_SUMS = 1,
    FIN_SH_VAR_PNL = 2,
};

@interface BmFinScratch : NSObject {
  @public
    id<MTLBuffer> _priv[FIN_PRIV_SLOTS];
    id<MTLBuffer> _shared[FIN_SHARED_SLOTS];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmFinScratch
@end

static int ensure_priv(BmFinScratch *sc, id<MTLDevice> dev, int slot,
                       size_t bytes)
{
    if (bytes > FIN_MAX_SCRATCH_BYTES) {
        return 0;
    }
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_priv[slot] == nil || sc->_priv[slot].length < need) {
        sc->_priv[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModePrivate];
    }
    return sc->_priv[slot] != nil;
}

static int ensure_shared(BmFinScratch *sc, id<MTLDevice> dev, int slot,
                         size_t bytes)
{
    if (bytes > FIN_MAX_SCRATCH_BYTES) {
        return 0;
    }
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_shared[slot] == nil || sc->_shared[slot].length < need) {
        sc->_shared[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModeShared];
    }
    return sc->_shared[slot] != nil;
}

@interface BmFinScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmFinScratch *> *_slots;
}
- (BmFinScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmFinScratch *)sc;
@end

@implementation BmFinScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmFinScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmFinScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmFinScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmFinScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}
- (void)recycle:(BmFinScratch *)sc
{
    if (sc == nil) {
        return;
    }
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) {
        [_slots addObject:sc];
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle, Sync, & Shape-Key-Aware Adaptive Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    FIN_OP_BSM = 0,
    FIN_OP_IV = 1,
    FIN_OP_PDE1D = 2,
    FIN_OP_HESTON = 3,
    FIN_OP_VAR = 4,
    FIN_OP_COUNT = 5
};

typedef struct fin_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t early_streak;
    uint32_t recal;
    uint32_t analytical_pending;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} fin_hetero_state;

struct bm_gpu_fin {
    bm_fin_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    fin_gpu_cache *cache;
    BmFinScratch *sync_scratch;
    BmFinScratchPool *encode_pool;
    float user_split_frac;
    fin_hetero_state hetero[FIN_OP_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_fin *ctx, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + FIN_GPU_SPIN_TIMEOUT_NS;
    while (ctx->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_fin *ctx,
                                        id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        pthread_mutex_unlock(&ctx->lock);
        [cb waitUntilCompleted];
        pthread_mutex_lock(&ctx->lock);
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        if (gpu_ns_out != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime;
            const CFTimeInterval ge = cb.GPUEndTime;
            *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
        return BM_OK;
    }
    const uint64_t sig = ++ctx->signal;
    [cb encodeSignalEvent:ctx->event value:sig];
    [cb commit];
    pthread_mutex_unlock(&ctx->lock);
    bm_status st = wait_event_spin(ctx, sig);
    pthread_mutex_lock(&ctx->lock);
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return st;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) {
        return;
    }
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * FIN_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = FIN_HETERO_RATE_WEIGHT * cur +
                (1.0 - FIN_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > FIN_HETERO_OH_CAP_NS) {
        return;
    }
    if (*slot <= 0.0 || (double)ns * FIN_HETERO_SNAP_RATIO < *slot) {
        *slot = (double)ns;
    } else {
        *slot = FIN_HETERO_RATE_WEIGHT * (double)ns +
                (1.0 - FIN_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_fin *ctx, int op, uint64_t key)
{
    if (ctx->user_split_frac > 0.0f) {
        return 0;
    }
    fin_hetero_state *tr = &ctx->hetero[op];
    return (tr->key != key || tr->calls < FIN_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_fin *ctx, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (ctx->user_split_frac > 0.0f) {
        double f = (double)ctx->user_split_frac;
        if (f < 0.001) {
            f = 0.001;
        }
        if (f > 0.999) {
            f = 0.999;
        }
        return f;
    }
    fin_hetero_state *tr = &ctx->hetero[op];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->early_streak = 0u;
        tr->recal = 0u;
        tr->analytical_pending = 0u;
        tr->gpu_frac = init_frac;
        tr->gpu_rate = 0.0;
        tr->cpu_rate = 0.0;
        tr->gpu_launch_ns = 0.0;
    }
    if (tr->analytical_pending != 0u && tr->gpu_rate > 0.0 &&
        tr->cpu_rate > 0.0 && total_work > 0.0) {
        tr->analytical_pending = 0u;
        const double denom = tr->gpu_rate + tr->cpu_rate;
        double f = (tr->gpu_rate / denom) *
                   (1.0 - (tr->cpu_rate * tr->gpu_launch_ns) / total_work);
        if (f <= 0.0) {
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < FIN_HETERO_MIN_FRAC) {
            f = FIN_HETERO_MIN_FRAC;
        }
        if (f > FIN_HETERO_MAX_FRAC) {
            f = FIN_HETERO_MAX_FRAC;
        }
        if (fabs(f - tr->gpu_frac) > FIN_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    return tr->gpu_frac;
}

static void hetero_record(bm_gpu_fin *ctx, int op, uint64_t key,
                          double gpu_work, double cpu_work,
                          uint64_t commit_uptime_ns, id<MTLCommandBuffer> cb,
                          uint64_t cpu_dur_ns, uint64_t gpu_wall_ns,
                          int used_wait_ts, int gpu_early)
{
    if (ctx->user_split_frac > 0.0f) {
        return;
    }
    fin_hetero_state *tr = &ctx->hetero[op];
    if (tr->key != key) {
        return;
    }
    const uint32_t prev_calls = tr->calls++;
    if (prev_calls == 0u) {
        return;
    }
    update_rate(&tr->cpu_rate, cpu_work, cpu_dur_ns);
    const double total_work = gpu_work + cpu_work;
    if (used_wait_ts) {
        tr->recal = 0u;
        tr->early_streak = 0u;
        const uint64_t gs = host_sec_ns(cb.GPUStartTime);
        const uint64_t ge = host_sec_ns(cb.GPUEndTime);
        if (ge > gs && gs > 0ull) {
            update_rate(&tr->gpu_rate, gpu_work, ge - gs);
            const uint64_t launch_ns =
                (gs > commit_uptime_ns) ? (gs - commit_uptime_ns) : 0ull;
            if (launch_ns > 0ull) {
                update_latency(&tr->gpu_launch_ns, launch_ns);
            }
            tr->analytical_pending = 1u;
        }
    } else if (gpu_early) {
        tr->early_streak++;
        if (tr->gpu_frac < FIN_HETERO_MAX_FRAC - 0.002) {
            double step = 0.25 * (1.0 - tr->gpu_frac);
            if (step < 0.005) {
                step = 0.005;
            }
            if (step > 0.04) {
                step = 0.04;
            }
            double nf = tr->gpu_frac + step;
            if (nf > FIN_HETERO_MAX_FRAC) {
                nf = FIN_HETERO_MAX_FRAC;
            }
            tr->gpu_frac = nf;
        }
    } else if (gpu_wall_ns > 0ull && cpu_dur_ns > 0ull) {
        tr->early_streak = 0u;
        const double diff = (double)gpu_wall_ns - (double)cpu_dur_ns;
        const double scale =
            (double)(gpu_wall_ns > cpu_dur_ns ? gpu_wall_ns : cpu_dur_ns);
        if (tr->gpu_frac <= FIN_HETERO_MIN_FRAC + 1e-6 && tr->cpu_rate > 0.0 &&
            (double)gpu_wall_ns > (total_work / tr->cpu_rate) * 1.03) {
            tr->gpu_frac = 0.0;
        } else if (scale > 0.0 && diff > 0.04 * scale) {
            double rem = 1.0 - tr->gpu_frac;
            if (rem < 0.015) {
                rem = 0.015;
            }
            double step = -0.35 * rem * (diff / scale);
            if (step < -0.06) {
                step = -0.06;
            }
            double nf = tr->gpu_frac + step;
            if (nf < FIN_HETERO_MIN_FRAC) {
                nf = FIN_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = nf;
        }
    }
}

// Strict 128B cache-line-disjoint 1D & multi-plane split planner
typedef struct fin_split {
    int can_split;
    uint32_t g0, g1;
    uint32_t c0, c1;
    int has_seams;
    uint32_t seam_a0, seam_a1;
    uint32_t seam_b0, seam_b1;
} fin_split;

static fin_split plan_1d_split(uint32_t total, uint64_t elem_bytes,
                               uint32_t planes, double frac)
{
    fin_split sp;
    memset(&sp, 0, sizeof sp);
    if (total < 2u || frac <= 0.0 || frac >= 1.0 || elem_bytes == 0ull) {
        return sp;
    }
    const uint64_t step = cacheline_step_u64(elem_bytes);
    const uint64_t plane_bytes = elem_bytes * (uint64_t)total;
    if (planes <= 1u || (plane_bytes & 127ull) == 0ull) {
        if ((uint64_t)total < 2ull * step) {
            return sp;
        }
        const uint64_t max_gpu = (((uint64_t)total - step) / step) * step;
        if (max_gpu < step) {
            return sp;
        }
        uint64_t raw = (uint64_t)llround(frac * (double)total);
        uint64_t g = ((raw + step / 2ull) / step) * step;
        if (g < step) {
            g = step;
        }
        if (g > max_gpu) {
            g = max_gpu;
        }
        sp.can_split = 1;
        sp.g0 = 0u;
        sp.g1 = (uint32_t)g;
        sp.c0 = (uint32_t)g;
        sp.c1 = total;
        return sp;
    }
    // Multi-plane odd-length output: guard [0, guard) and [g, g + guard) so
    // inter-plane boundary cache lines (end of plane k + start of plane k+1)
    // and intra-plane split seam are strictly 128B disjoint!
    const uint64_t guard = (128ull + elem_bytes - 1ull) / elem_bytes;
    if ((uint64_t)total < 4ull * guard) {
        return sp;
    }
    const uint32_t g_lo = (uint32_t)guard;
    const uint32_t avail = total - 2u * g_lo;
    uint32_t g_cnt = (uint32_t)llround(frac * (double)avail);
    if (g_cnt < g_lo) {
        g_cnt = g_lo;
    }
    if (g_cnt > avail - g_lo) {
        g_cnt = avail - g_lo;
    }
    const uint32_t g_end = g_lo + g_cnt;
    sp.can_split = 1;
    sp.has_seams = 1;
    sp.g0 = g_lo;
    sp.g1 = g_end;
    sp.c0 = g_end + g_lo;
    sp.c1 = total;
    sp.seam_a0 = 0u;
    sp.seam_a1 = g_lo;
    sp.seam_b0 = g_end;
    sp.seam_b1 = g_end + g_lo;
    return sp;
}

// ---------------------------------------------------------------------------
// Lifecycle: Create / Free / Set Split
// ---------------------------------------------------------------------------

bm_status bm_gpu_fin_create(void *device, void *queue, bm_fin_mode mode,
                            bm_gpu_fin **out, char *message,
                            size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_fin_create");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "command queue does not belong to device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) {
            dev = q.device;
        }
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
        }
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size,
                        "failed to create Metal command queue");
                return BM_ERR_METAL;
            }
        }
        fin_gpu_cache *cache = NULL;
        bm_status st = get_or_build_cache(dev, &cache, message, message_size);
        if (st != BM_OK) {
            return st;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmFinScratch *sync_sc = [[BmFinScratch alloc] init];
        BmFinScratchPool *pool = [[BmFinScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal sync resources");
            return BM_ERR_METAL;
        }
        bm_gpu_fin *ctx = (bm_gpu_fin *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "out of host memory");
            return BM_ERR_MEMORY;
        }
        ctx->mode = mode;
        ctx->dev = dev;
        ctx->queue = q;
        ctx->event = ev;
        ctx->signal = 0ull;
        ctx->cache = cache;
        ctx->sync_scratch = sync_sc;
        ctx->encode_pool = pool;
        ctx->user_split_frac = 0.0f;
        pthread_mutex_init(&ctx->lock, NULL);
        *out = ctx;
    }
    return BM_OK;
}

void bm_gpu_fin_free(bm_gpu_fin *ctx)
{
    if (ctx == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->encode_pool = nil;
        ctx->sync_scratch = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_fin_set_split(bm_gpu_fin *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac)) {
        return BM_ERR_ARG;
    }
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Scratch Layout Helpers (Shared by Sync & Composable _encode)
// ---------------------------------------------------------------------------

static inline size_t align256_sz(size_t v)
{
    return (v + 255u) & ~(size_t)255u;
}

static inline size_t heston_meta_stride_host(uint32_t ns, uint32_t nv)
{
    return 8u * (size_t)ns + 14u * (size_t)nv +
           3u * (size_t)ns * (size_t)nv;
}

typedef struct lsm_aux_layout {
    size_t off_cf;
    size_t off_ex;
    size_t off_part;
    size_t off_beta;
    size_t total_bytes;
    uint32_t n_tg;
} lsm_aux_layout;

static int compute_lsm_aux_layout(uint32_t n_paths, lsm_aux_layout *L)
{
    uint32_t n_tg = (n_paths + 1023u) / 1024u;
    if (n_tg < 1u) {
        n_tg = 1u;
    }
    if (n_tg > 256u) {
        n_tg = 256u;
    }
    L->n_tg = n_tg;
    size_t cf_b = (size_t)n_paths * sizeof(float);
    size_t ex_b = (size_t)n_paths * sizeof(uint32_t);
    // Max of accum partials (15 * float2) and final partials (4 * float2)
    size_t part_b = (size_t)n_tg * 15u * 2u * sizeof(float);
    size_t beta_b = 16u * sizeof(float);
    L->off_cf = 0u;
    L->off_ex = align256_sz(cf_b);
    L->off_part = L->off_ex + align256_sz(ex_b);
    L->off_beta = L->off_part + align256_sz(part_b);
    L->total_bytes = L->off_beta + align256_sz(beta_b);
    return L->total_bytes <= FIN_MAX_SCRATCH_BYTES;
}

typedef struct var_aux_layout {
    size_t off_lt;
    size_t off_opt;
    size_t off_hist11;
    size_t off_hmid;
    size_t off_hlo;
    size_t off_sums;
    size_t off_meta_u;
    size_t off_meta_f;
    size_t total_bytes;
    uint32_t n_tg_scen;
    uint32_t n_tg_red;
    uint32_t mp;
} var_aux_layout;

static int compute_var_aux_layout(uint32_t n_scen, uint32_t n_assets,
                                  uint32_t n_options, var_aux_layout *L)
{
    uint32_t mp = (n_assets + 31u) & ~31u;
    uint32_t tile_s = (n_assets <= 128u) ? 32u : 16u;
    uint32_t n_tiles = (n_scen + tile_s - 1u) / tile_s;
    uint32_t n_tg_s = n_tiles;
    if (n_tg_s < 1u) {
        n_tg_s = 1u;
    }
    if (n_tg_s > 256u) {
        n_tg_s = 256u;
    }
    uint32_t n_tg_r = (n_scen + 1023u) / 1024u;
    if (n_tg_r < 1u) {
        n_tg_r = 1u;
    }
    if (n_tg_r > 256u) {
        n_tg_r = 256u;
    }
    uint32_t max_tg = (n_tg_s > n_tg_r) ? n_tg_s : n_tg_r;

    L->mp = mp;
    L->n_tg_scen = n_tg_s;
    L->n_tg_red = n_tg_r;
    size_t lt_b = (size_t)mp * (size_t)mp * sizeof(float);
    size_t opt_b =
        (size_t)(n_options > 0u ? n_options : 1u) * sizeof(VarOptPreGpu);
    size_t h11_b = 2048u * sizeof(uint32_t);
    size_t hlo_b = 1024u * sizeof(uint32_t);
    // Reused across tg_sums (2*f2), p2_out (3*f2), p3_out (2*f2) -> size to max!
    size_t sums_b = (size_t)max_tg * 3u * 2u * sizeof(float);
    size_t mu_b = 16u * sizeof(uint32_t);
    size_t mf_b = 16u * 2u * sizeof(float);

    size_t cur = 0u;
    L->off_lt = cur; cur += align256_sz(lt_b);
    L->off_opt = cur; cur += align256_sz(opt_b);
    L->off_hist11 = cur; cur += align256_sz(h11_b);
    L->off_hmid = cur; cur += align256_sz(h11_b);
    L->off_hlo = cur; cur += align256_sz(hlo_b);
    L->off_sums = cur; cur += align256_sz(sums_b);
    L->off_meta_u = cur; cur += align256_sz(mu_b);
    L->off_meta_f = cur; cur += align256_sz(mf_b);
    L->total_bytes = cur;
    return L->total_bytes <= FIN_MAX_SCRATCH_BYTES;
}

// ---------------------------------------------------------------------------
// Internal GPU Range Encoders (Pre-Validated, Scratch Pre-Allocated!)
// ---------------------------------------------------------------------------

static bm_status encode_bsm_range(
    fin_gpu_cache *cache, id<MTLCommandBuffer> cb, uint32_t total_n,
    uint32_t i0, uint32_t i1, id<MTLBuffer> spot_b, size_t spot_o,
    id<MTLBuffer> strike_b, size_t strike_o, id<MTLBuffer> rate_b,
    size_t rate_o, id<MTLBuffer> div_b, size_t div_o, id<MTLBuffer> vol_b,
    size_t vol_o, id<MTLBuffer> mat_b, size_t mat_o, id<MTLBuffer> put_b,
    size_t put_o, id<MTLBuffer> out_b, size_t out_o)
{
    if (i1 <= i0) {
        return BM_OK;
    }
    const uint32_t tg = 256u;
    if (!check_tg_fit(cache->bsm_greeks, tg)) {
        return BM_ERR_UNSUPPORTED;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    BsmP P = {
        .total_n = total_n,
        .i_start = i0,
        .i_end = i1,
        .has_div = div_b != nil ? 1u : 0u,
        .has_put = put_b != nil ? 1u : 0u,
    };
    [enc setComputePipelineState:cache->bsm_greeks];
    [enc setBuffer:spot_b offset:spot_o atIndex:0];
    [enc setBuffer:strike_b offset:strike_o atIndex:1];
    [enc setBuffer:rate_b offset:rate_o atIndex:2];
    [enc setBuffer:(div_b != nil ? div_b : cache->dummy_ro)
            offset:(div_b != nil ? div_o : 0u)
           atIndex:3];
    [enc setBuffer:vol_b offset:vol_o atIndex:4];
    [enc setBuffer:mat_b offset:mat_o atIndex:5];
    [enc setBuffer:(put_b != nil ? put_b : cache->dummy_ro)
            offset:(put_b != nil ? put_o : 0u)
           atIndex:6];
    [enc setBuffer:out_b offset:out_o atIndex:7];
    [enc setBytes:&P length:sizeof P atIndex:8];
    const uint32_t cnt = i1 - i0;
    const uint32_t ntg = (cnt + tg - 1u) / tg;
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_iv_range(
    fin_gpu_cache *cache, BmFinScratch *sc, id<MTLCommandBuffer> cb,
    const bm_fin_iv_desc *desc, uint32_t i0, uint32_t i1,
    id<MTLBuffer> price_b, size_t price_o, id<MTLBuffer> spot_b, size_t spot_o,
    id<MTLBuffer> strike_b, size_t strike_o, id<MTLBuffer> rate_b,
    size_t rate_o, id<MTLBuffer> div_b, size_t div_o, id<MTLBuffer> mat_b,
    size_t mat_o, id<MTLBuffer> put_b, size_t put_o, id<MTLBuffer> iv_b,
    size_t iv_o, id<MTLBuffer> st_b, size_t st_o)
{
    if (i1 <= i0) {
        return BM_OK;
    }
    const uint32_t tg = 256u;
    if (!check_tg_fit(cache->implied_vol, tg)) {
        return BM_ERR_UNSUPPORTED;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    IvP P = {
        .i_start = i0,
        .i_end = i1,
        .max_iters = desc->max_iters == 0u ? 32u : desc->max_iters,
        .has_div = div_b != nil ? 1u : 0u,
        .has_put = put_b != nil ? 1u : 0u,
        .has_status = st_b != nil ? 1u : 0u,
        .tol = desc->tol == 0.0f ? 1e-6f : desc->tol,
        .vol_min = desc->vol_min == 0.0f ? 1e-4f : desc->vol_min,
        .vol_max = desc->vol_max == 0.0f ? 10.0f : desc->vol_max,
    };
    [enc setComputePipelineState:cache->implied_vol];
    [enc setBuffer:price_b offset:price_o atIndex:0];
    [enc setBuffer:spot_b offset:spot_o atIndex:1];
    [enc setBuffer:strike_b offset:strike_o atIndex:2];
    [enc setBuffer:rate_b offset:rate_o atIndex:3];
    [enc setBuffer:(div_b != nil ? div_b : cache->dummy_ro)
            offset:(div_b != nil ? div_o : 0u)
           atIndex:4];
    [enc setBuffer:mat_b offset:mat_o atIndex:5];
    [enc setBuffer:(put_b != nil ? put_b : cache->dummy_ro)
            offset:(put_b != nil ? put_o : 0u)
           atIndex:6];
    [enc setBuffer:iv_b offset:iv_o atIndex:7];
    [enc setBuffer:(st_b != nil ? st_b : sc->_priv[FIN_SC_WR_SINK])
            offset:(st_b != nil ? st_o : 0u)
           atIndex:8];
    [enc setBytes:&P length:sizeof P atIndex:9];
    const uint32_t cnt = i1 - i0;
    const uint32_t ntg = (cnt + tg - 1u) / tg;
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_pde1d_range(
    fin_gpu_cache *cache, BmFinScratch *sc, id<MTLCommandBuffer> cb,
    const bm_fin_pde1d_desc *desc, uint32_t b0, uint32_t b1,
    id<MTLBuffer> c_b, size_t c_o, id<MTLBuffer> pr_b, size_t pr_o,
    id<MTLBuffer> dl_b, size_t dl_o, id<MTLBuffer> gm_b, size_t gm_o)
{
    if (b1 <= b0) {
        return BM_OK;
    }
    const uint32_t cnt = b1 - b0;
    const int use_sg = (desc->n_s <= 1024u);
    if (use_sg) {
        if (!check_tg_fit(cache->pde1d_sg, 32u)) {
            return BM_ERR_UNSUPPORTED;
        }
    } else {
        if (!check_tg_fit(cache->pde1d_gen, 64u)) {
            return BM_ERR_UNSUPPORTED;
        }
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    Pde1dP P = {
        .b_start = b0,
        .b_end = b1,
        .n_s = desc->n_s,
        .n_t = desc->n_t,
        .has_delta = dl_b != nil ? 1u : 0u,
        .has_gamma = gm_b != nil ? 1u : 0u,
    };
    if (use_sg) {
        size_t tg_b = (7u * (size_t)desc->n_s * sizeof(float) + 15u) & ~(size_t)15u;
        [enc setComputePipelineState:cache->pde1d_sg];
        [enc setBuffer:c_b offset:c_o atIndex:0];
        [enc setBuffer:pr_b offset:pr_o atIndex:1];
        [enc setBuffer:(dl_b != nil ? dl_b : sc->_priv[FIN_SC_WR_SINK])
                offset:(dl_b != nil ? dl_o : 0u)
               atIndex:2];
        [enc setBuffer:(gm_b != nil ? gm_b : sc->_priv[FIN_SC_WR_SINK])
                offset:(gm_b != nil ? gm_o : 0u)
               atIndex:3];
        [enc setBytes:&P length:sizeof P atIndex:4];
        [enc setThreadgroupMemoryLength:tg_b atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    } else {
        const uint32_t tg = 64u;
        [enc setComputePipelineState:cache->pde1d_gen];
        [enc setBuffer:c_b offset:c_o atIndex:0];
        [enc setBuffer:pr_b offset:pr_o atIndex:1];
        [enc setBuffer:(dl_b != nil ? dl_b : sc->_priv[FIN_SC_WR_SINK])
                offset:(dl_b != nil ? dl_o : 0u)
               atIndex:2];
        [enc setBuffer:(gm_b != nil ? gm_b : sc->_priv[FIN_SC_WR_SINK])
                offset:(gm_b != nil ? gm_o : 0u)
               atIndex:3];
        [enc setBuffer:sc->_priv[FIN_SC_PDE_GEN] offset:0u atIndex:4];
        [enc setBytes:&P length:sizeof P atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((cnt + tg - 1u) / tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_heston_range(
    fin_gpu_cache *cache, BmFinScratch *sc, id<MTLCommandBuffer> cb,
    const bm_fin_heston_desc *desc, uint32_t b0, uint32_t b1,
    id<MTLBuffer> c_b, size_t c_o, id<MTLBuffer> pr_b, size_t pr_o)
{
    if (b1 <= b0) {
        return BM_OK;
    }
    const uint32_t cnt = b1 - b0;
    const uint32_t ns = desc->n_s, nv = desc->n_v;
    if (!check_tg_fit(cache->heston_init, 128u) ||
        !check_tg_fit(cache->heston_pred_x1, 32u) ||
        !check_tg_fit(cache->heston_vsweep, 32u) ||
        !check_tg_fit(cache->heston_corr_x2, 32u) ||
        !check_tg_fit(cache->heston_interp, 64u)) {
        return BM_ERR_UNSUPPORTED;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    HestonP P = {
        .b_start = b0,
        .b_end = b1,
        .n_s = ns,
        .n_v = nv,
        .n_t = desc->n_t,
        .step_idx = 0u,
        .theta_cn = desc->theta == 0.0f ? 0.5f : desc->theta,
        .pad0 = 0u,
    };
    const size_t tg_x_b =
        (5u * (size_t)ns * sizeof(float) + 15u) & ~(size_t)15u;
    const uint32_t v_tgx = (ns + 31u) / 32u;

    // 1. Setup grids, stencils, initial V and lambda
    [enc setComputePipelineState:cache->heston_init];
    [enc setBuffer:c_b offset:c_o atIndex:0];
    [enc setBuffer:sc->_priv[FIN_SC_H_META] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[FIN_SC_H_V] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[FIN_SC_H_LAM] offset:0u atIndex:3];
    [enc setBytes:&P length:sizeof P atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    // 2. 2 Rannacher half-steps + (n_t - 1) Craig-Sneyd ADI steps in ONE encoder
    const uint32_t total_steps = desc->n_t + 1u;
    for (uint32_t st = 0u; st < total_steps; st++) {
        P.step_idx = st;
        const int is_ran = (st < 2u);

        // Phase 1: Predictor + x-sweep 1
        P.pad0 = 0u;
        [enc setComputePipelineState:cache->heston_pred_x1];
        [enc setBuffer:c_b offset:c_o atIndex:0];
        [enc setBuffer:sc->_priv[FIN_SC_H_META] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[FIN_SC_H_V] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[FIN_SC_H_LAM] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[FIN_SC_H_Y0B] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[FIN_SC_H_Y1] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[FIN_SC_H_A2V] offset:0u atIndex:6];
        [enc setBytes:&P length:sizeof P atIndex:7];
        [enc setThreadgroupMemoryLength:tg_x_b atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(nv, cnt, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

        if (is_ran) {
            // Rannacher implicit v-sweep -> directly into V (+ American IT)
            P.pad0 = 1u;
            [enc setComputePipelineState:cache->heston_vsweep];
            [enc setBuffer:c_b offset:c_o atIndex:0];
            [enc setBuffer:sc->_priv[FIN_SC_H_META] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[FIN_SC_H_Y1] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[FIN_SC_H_V] offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[FIN_SC_H_LAM] offset:0u atIndex:4];
            [enc setBytes:&P length:sizeof P atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(v_tgx, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        } else {
            // Phase 2: v-sweep 1 -> Y2
            P.pad0 = 0u;
            [enc setComputePipelineState:cache->heston_vsweep];
            [enc setBuffer:c_b offset:c_o atIndex:0];
            [enc setBuffer:sc->_priv[FIN_SC_H_META] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[FIN_SC_H_Y1] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[FIN_SC_H_Y2] offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[FIN_SC_H_LAM] offset:0u atIndex:4];
            [enc setBytes:&P length:sizeof P atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(v_tgx, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

            // Phase 3: Mixed corrector + x-sweep 2 -> Y1
            [enc setComputePipelineState:cache->heston_corr_x2];
            [enc setBuffer:c_b offset:c_o atIndex:0];
            [enc setBuffer:sc->_priv[FIN_SC_H_META] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[FIN_SC_H_Y0B] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[FIN_SC_H_Y2] offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[FIN_SC_H_A2V] offset:0u atIndex:4];
            [enc setBuffer:sc->_priv[FIN_SC_H_Y1] offset:0u atIndex:5];
            [enc setBytes:&P length:sizeof P atIndex:6];
            [enc setThreadgroupMemoryLength:tg_x_b atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(nv, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

            // Phase 4: v-sweep 2 -> V (+ American IT)
            P.pad0 = 1u;
            [enc setComputePipelineState:cache->heston_vsweep];
            [enc setBuffer:c_b offset:c_o atIndex:0];
            [enc setBuffer:sc->_priv[FIN_SC_H_META] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[FIN_SC_H_Y1] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[FIN_SC_H_V] offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[FIN_SC_H_LAM] offset:0u atIndex:4];
            [enc setBytes:&P length:sizeof P atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(v_tgx, cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        }
    }

    // 3. Final interpolation at (ln(spot), v0)
    [enc setComputePipelineState:cache->heston_interp];
    [enc setBuffer:c_b offset:c_o atIndex:0];
    [enc setBuffer:sc->_priv[FIN_SC_H_META] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[FIN_SC_H_V] offset:0u atIndex:2];
    [enc setBuffer:pr_b offset:pr_o atIndex:3];
    [enc setBytes:&P length:sizeof P atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((cnt + 63u) / 64u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_lsm_full(
    fin_gpu_cache *cache, BmFinScratch *sc, id<MTLCommandBuffer> cb,
    const bm_fin_lsm_desc *desc, const lsm_aux_layout *L,
    id<MTLBuffer> sum_b, size_t sum_o)
{
    if (!check_tg_fit(cache->lsm_gen_paths, 256u) ||
        !check_tg_fit(cache->lsm_accum, 256u) ||
        !check_tg_fit(cache->lsm_solve4, 256u) ||
        !check_tg_fit(cache->lsm_update, 256u) ||
        !check_tg_fit(cache->lsm_discount, 256u) ||
        !check_tg_fit(cache->lsm_final_p1, 256u) ||
        !check_tg_fit(cache->lsm_final_p2, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    const float dt = desc->maturity / (float)desc->n_steps;
    const float df = expf(-desc->rate * dt);
    const float mu_dt =
        (desc->rate - desc->div_yield - 0.5f * desc->vol * desc->vol) * dt;
    const float sig_dt = desc->vol * sqrtf(dt);
    const uint32_t anti = (desc->flags & BM_FIN_LSM_ANTITHETIC) != 0u ? 1u : 0u;
    const uint32_t stride =
        desc->exercise_stride == 0u ? 1u : desc->exercise_stride;

    LsmP P = {
        .n_paths = desc->n_paths,
        .n_steps = desc->n_steps,
        .step_idx = 0u,
        .is_put = desc->is_put,
        .anti = anti,
        .n_tg = L->n_tg,
        .seed_lo = (uint32_t)desc->seed,
        .seed_hi = (uint32_t)(desc->seed >> 32),
        .spot = desc->spot,
        .strike = desc->strike,
        .inv_strike = 1.0f / desc->strike,
        .dt = dt,
        .df = df,
        .mu_dt = mu_dt,
        .sig_dt = sig_dt,
        .pad0 = 0.0f,
    };

    id<MTLBuffer> b_paths = sc->_priv[FIN_SC_LSM_PATHS];
    id<MTLBuffer> b_aux = sc->_priv[FIN_SC_LSM_AUX];

    // 1. Forward antithetic GBM path generation
    uint32_t n_work = anti ? (desc->n_paths >> 1) : desc->n_paths;
    [enc setComputePipelineState:cache->lsm_gen_paths];
    [enc setBuffer:b_paths offset:0u atIndex:0];
    [enc setBuffer:b_aux offset:L->off_cf atIndex:1];
    [enc setBuffer:b_aux offset:L->off_ex atIndex:2];
    [enc setBytes:&P length:sizeof P atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((n_work + 255u) / 256u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // 2. Backward dynamic programming inside the same encoder
    uint32_t upd_tg = (desc->n_paths + 255u) / 256u;
    for (uint32_t t = desc->n_steps - 1u; t > 0u; t--) {
        uint32_t step_idx = t - 1u;
        P.step_idx = step_idx;
        if (((step_idx + 1u) % stride) != 0u) {
            [enc setComputePipelineState:cache->lsm_discount];
            [enc setBuffer:b_aux offset:L->off_cf atIndex:0];
            [enc setBytes:&P length:sizeof P atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(upd_tg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            continue;
        }
        [enc setComputePipelineState:cache->lsm_accum];
        [enc setBuffer:b_paths offset:0u atIndex:0];
        [enc setBuffer:b_aux offset:L->off_cf atIndex:1];
        [enc setBuffer:b_aux offset:L->off_part atIndex:2];
        [enc setBytes:&P length:sizeof P atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(L->n_tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:cache->lsm_solve4];
        [enc setBuffer:b_aux offset:L->off_part atIndex:0];
        [enc setBuffer:b_aux offset:L->off_beta atIndex:1];
        [enc setBytes:&P length:sizeof P atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:cache->lsm_update];
        [enc setBuffer:b_paths offset:0u atIndex:0];
        [enc setBuffer:b_aux offset:L->off_beta atIndex:1];
        [enc setBuffer:b_aux offset:L->off_cf atIndex:2];
        [enc setBuffer:b_aux offset:L->off_ex atIndex:3];
        [enc setBytes:&P length:sizeof P atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(upd_tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    // 3. Final compensated statistics
    [enc setComputePipelineState:cache->lsm_final_p1];
    [enc setBuffer:b_aux offset:L->off_cf atIndex:0];
    [enc setBuffer:b_aux offset:L->off_ex atIndex:1];
    [enc setBuffer:b_aux offset:L->off_part atIndex:2];
    [enc setBytes:&P length:sizeof P atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(L->n_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:cache->lsm_final_p2];
    [enc setBuffer:b_aux offset:L->off_part atIndex:0];
    [enc setBuffer:sum_b offset:sum_o atIndex:1];
    [enc setBytes:&P length:sizeof P atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_var_scen_range(
    fin_gpu_cache *cache, id<MTLCommandBuffer> cb, const bm_fin_var_desc *desc,
    const var_aux_layout *L, uint32_t s0, uint32_t s1, id<MTLBuffer> chol_b,
    size_t chol_o, id<MTLBuffer> mu_b, size_t mu_o, id<MTLBuffer> del_b,
    size_t del_o, id<MTLBuffer> gam_b, size_t gam_o, id<MTLBuffer> opt_b,
    size_t opt_o, id<MTLBuffer> pnl_b, size_t pnl_o, id<MTLBuffer> aux_b,
    id<MTLBuffer> hist_out_b, size_t hist_out_o, id<MTLBuffer> sums_out_b,
    size_t sums_out_o, int run_gpu_finalize, id<MTLBuffer> sum_b, size_t sum_o)
{
    id<MTLComputePipelineState> scen_pso =
        (desc->n_assets <= 128u) ? cache->var_scen_mma128
                                 : cache->var_scen_mma256;
    const uint32_t scen_tg = (desc->n_assets <= 128u) ? 128u : 64u;
    if (!check_tg_fit(cache->var_prep, 256u) ||
        !check_tg_fit(scen_pso, scen_tg) ||
        (run_gpu_finalize && (!check_tg_fit(cache->var_find_b0, 256u) ||
                              !check_tg_fit(cache->var_pass2, 256u) ||
                              !check_tg_fit(cache->var_find_b1, 256u) ||
                              !check_tg_fit(cache->var_pass3, 256u) ||
                              !check_tg_fit(cache->var_finalize, 256u)))) {
        return BM_ERR_UNSUPPORTED;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    uint32_t k_var =
        (uint32_t)floor((double)desc->alpha * (double)(desc->n_scen - 1u));
    if (k_var >= desc->n_scen) {
        k_var = desc->n_scen - 1u;
    }
    VarP P = {
        .n_scen = desc->n_scen,
        .s_start = s0,
        .s_end = s1,
        .n_assets = desc->n_assets,
        .n_options = desc->n_options,
        .anti = (desc->flags & BM_FIN_VAR_ANTITHETIC) != 0u ? 1u : 0u,
        .has_mu = mu_b != nil ? 1u : 0u,
        .has_gamma = gam_b != nil ? 1u : 0u,
        .seed_lo = (uint32_t)desc->seed,
        .seed_hi = (uint32_t)(desc->seed >> 32),
        .n_tg = L->n_tg_scen,
        .k_var = k_var,
        .alpha = desc->alpha,
        .pad0 = 0u,
    };

    // 1. Prep LT, precomputed options, zero hist11
    uint32_t prep_n = L->mp * L->mp;
    if (desc->n_options > prep_n) {
        prep_n = desc->n_options;
    }
    if (2048u > prep_n) {
        prep_n = 2048u;
    }
    [enc setComputePipelineState:cache->var_prep];
    [enc setBuffer:chol_b offset:chol_o atIndex:0];
    [enc setBuffer:(opt_b != nil ? opt_b : cache->dummy_ro)
            offset:(opt_b != nil ? opt_o : 0u)
           atIndex:1];
    [enc setBuffer:aux_b offset:L->off_lt atIndex:2];
    [enc setBuffer:aux_b offset:L->off_opt atIndex:3];
    [enc setBuffer:hist_out_b offset:hist_out_o atIndex:4];
    [enc setBuffer:sums_out_b offset:sums_out_o atIndex:5];
    [enc setBytes:&P length:sizeof P atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((prep_n + 255u) / 256u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // 2. Zero-materialization MMA scenario evaluation
    if (s1 > s0) {
        [enc setComputePipelineState:scen_pso];
        [enc setBuffer:aux_b offset:L->off_lt atIndex:0];
        [enc setBuffer:(mu_b != nil ? mu_b : cache->dummy_ro)
                offset:(mu_b != nil ? mu_o : 0u)
               atIndex:1];
        [enc setBuffer:del_b offset:del_o atIndex:2];
        [enc setBuffer:(gam_b != nil ? gam_b : cache->dummy_ro)
                offset:(gam_b != nil ? gam_o : 0u)
               atIndex:3];
        [enc setBuffer:aux_b offset:L->off_opt atIndex:4];
        [enc setBuffer:pnl_b offset:pnl_o atIndex:5];
        [enc setBuffer:hist_out_b offset:hist_out_o atIndex:6];
        [enc setBuffer:sums_out_b offset:sums_out_o atIndex:7];
        [enc setBytes:&P length:sizeof P atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(L->n_tg_scen, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(scen_tg, 1u, 1u)];
    }

    // 3. Exact 3-pass GPU radix histogram selection + compensated CVaR
    if (run_gpu_finalize) {
        // Pass 1b: reduce n_tg_scen sums -> b0
        P.n_tg = L->n_tg_scen;
        [enc setComputePipelineState:cache->var_find_b0];
        [enc setBuffer:hist_out_b offset:hist_out_o atIndex:0];
        [enc setBuffer:sums_out_b offset:sums_out_o atIndex:1];
        [enc setBuffer:aux_b offset:L->off_meta_u atIndex:2];
        [enc setBuffer:aux_b offset:L->off_meta_f atIndex:3];
        [enc setBuffer:aux_b offset:L->off_hmid atIndex:4];
        [enc setBytes:&P length:sizeof P atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // Pass 2: middle 11-bit histogram + gt_sum + centered variance
        P.n_tg = L->n_tg_red;
        [enc setComputePipelineState:cache->var_pass2];
        [enc setBuffer:pnl_b offset:pnl_o atIndex:0];
        [enc setBuffer:aux_b offset:L->off_meta_u atIndex:1];
        [enc setBuffer:aux_b offset:L->off_meta_f atIndex:2];
        [enc setBuffer:aux_b offset:L->off_hmid atIndex:3];
        [enc setBuffer:sums_out_b offset:sums_out_o atIndex:4];
        [enc setBytes:&P length:sizeof P atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(L->n_tg_red, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // Pass 2b: reduce p2_out -> b1
        [enc setComputePipelineState:cache->var_find_b1];
        [enc setBuffer:aux_b offset:L->off_hmid atIndex:0];
        [enc setBuffer:sums_out_b offset:sums_out_o atIndex:1];
        [enc setBuffer:aux_b offset:L->off_meta_u atIndex:2];
        [enc setBuffer:aux_b offset:L->off_meta_f atIndex:3];
        [enc setBuffer:aux_b offset:L->off_hlo atIndex:4];
        [enc setBytes:&P length:sizeof P atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // Pass 3: low 10-bit histogram + gt_sum
        [enc setComputePipelineState:cache->var_pass3];
        [enc setBuffer:pnl_b offset:pnl_o atIndex:0];
        [enc setBuffer:aux_b offset:L->off_meta_u atIndex:1];
        [enc setBuffer:aux_b offset:L->off_hlo atIndex:2];
        [enc setBuffer:sums_out_b offset:sums_out_o atIndex:3];
        [enc setBytes:&P length:sizeof P atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(L->n_tg_red, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // Pass 3b: finalize exact VaR, CVaR, mean, std
        [enc setComputePipelineState:cache->var_finalize];
        [enc setBuffer:aux_b offset:L->off_hlo atIndex:0];
        [enc setBuffer:sums_out_b offset:sums_out_o atIndex:1];
        [enc setBuffer:aux_b offset:L->off_meta_u atIndex:2];
        [enc setBuffer:aux_b offset:L->off_meta_f atIndex:3];
        [enc setBuffer:sum_b offset:sum_o atIndex:4];
        [enc setBytes:&P length:sizeof P atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Composable Zero-Wait Single-Command-Buffer Metal Encoders (_encode)
// ---------------------------------------------------------------------------

bm_status bm_gpu_fin_bsm_greeks_f32_encode(
    bm_gpu_fin *ctx, void *cb_ptr, const bm_fin_bsm_desc *desc, void *spot_buf,
    size_t spot_off, void *strike_buf, size_t strike_off, void *rate_buf,
    size_t rate_off, void *div_buf, size_t div_off, void *vol_buf,
    size_t vol_off, void *mat_buf, size_t mat_off, void *is_put_buf,
    size_t is_put_off, void *out_buf, size_t out_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_fin_bsm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> sp = (__bridge id<MTLBuffer>)spot_buf;
        id<MTLBuffer> sk = (__bridge id<MTLBuffer>)strike_buf;
        id<MTLBuffer> rt = (__bridge id<MTLBuffer>)rate_buf;
        id<MTLBuffer> dv = (__bridge id<MTLBuffer>)div_buf;
        id<MTLBuffer> vl = (__bridge id<MTLBuffer>)vol_buf;
        id<MTLBuffer> mt = (__bridge id<MTLBuffer>)mat_buf;
        id<MTLBuffer> pt = (__bridge id<MTLBuffer>)is_put_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        const size_t n = (size_t)desc->n;
        const size_t fb = n * sizeof(float);
        const size_t out_b = bm_fin_bsm_out_bytes(desc->n);
        if (!check_buf_slice_align(sp, spot_off, fb, 3u) ||
            !check_buf_slice_align(sk, strike_off, fb, 3u) ||
            !check_buf_slice_align(rt, rate_off, fb, 3u) ||
            (dv != nil && !check_buf_slice_align(dv, div_off, fb, 3u)) ||
            !check_buf_slice_align(vl, vol_off, fb, 3u) ||
            !check_buf_slice_align(mt, mat_off, fb, 3u) ||
            (pt != nil && !check_buf_slice_align(pt, is_put_off, n, 0u)) ||
            !check_buf_slice_align(ob, out_off, out_b, 3u)) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[1] = {{ob, out_off, out_b}};
        const mtl_range ins[7] = {
            {sp, spot_off, fb},
            {sk, strike_off, fb},
            {rt, rate_off, fb},
            {dv, div_off, dv ? fb : 0u},
            {vl, vol_off, fb},
            {mt, mat_off, fb},
            {pt, is_put_off, pt ? n : 0u},
        };
        if (check_mtl_overlaps(outs, 1u, ins, 7u)) {
            return BM_ERR_ARG;
        }
        return encode_bsm_range(ctx->cache, cb, desc->n, 0u, desc->n, sp,
                                spot_off, sk, strike_off, rt, rate_off, dv,
                                div_off, vl, vol_off, mt, mat_off, pt,
                                is_put_off, ob, out_off);
    }
}

bm_status bm_gpu_fin_implied_vol_f32_encode(
    bm_gpu_fin *ctx, void *cb_ptr, const bm_fin_iv_desc *desc, void *price_buf,
    size_t price_off, void *spot_buf, size_t spot_off, void *strike_buf,
    size_t strike_off, void *rate_buf, size_t rate_off, void *div_buf,
    size_t div_off, void *mat_buf, size_t mat_off, void *is_put_buf,
    size_t is_put_off, void *iv_out_buf, size_t iv_out_off,
    void *status_out_buf, size_t status_out_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_fin_iv_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> pr = (__bridge id<MTLBuffer>)price_buf;
        id<MTLBuffer> sp = (__bridge id<MTLBuffer>)spot_buf;
        id<MTLBuffer> sk = (__bridge id<MTLBuffer>)strike_buf;
        id<MTLBuffer> rt = (__bridge id<MTLBuffer>)rate_buf;
        id<MTLBuffer> dv = (__bridge id<MTLBuffer>)div_buf;
        id<MTLBuffer> mt = (__bridge id<MTLBuffer>)mat_buf;
        id<MTLBuffer> pt = (__bridge id<MTLBuffer>)is_put_buf;
        id<MTLBuffer> iv = (__bridge id<MTLBuffer>)iv_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)status_out_buf;
        const size_t n = (size_t)desc->n;
        const size_t fb = n * sizeof(float);
        if (!check_buf_slice_align(pr, price_off, fb, 3u) ||
            !check_buf_slice_align(sp, spot_off, fb, 3u) ||
            !check_buf_slice_align(sk, strike_off, fb, 3u) ||
            !check_buf_slice_align(rt, rate_off, fb, 3u) ||
            (dv != nil && !check_buf_slice_align(dv, div_off, fb, 3u)) ||
            !check_buf_slice_align(mt, mat_off, fb, 3u) ||
            (pt != nil && !check_buf_slice_align(pt, is_put_off, n, 0u)) ||
            !check_buf_slice_align(iv, iv_out_off, fb, 3u) ||
            (sb != nil && !check_buf_slice_align(sb, status_out_off, n, 0u))) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[2] = {
            {iv, iv_out_off, fb},
            {sb, status_out_off, sb ? n : 0u},
        };
        const mtl_range ins[7] = {
            {pr, price_off, fb},
            {sp, spot_off, fb},
            {sk, strike_off, fb},
            {rt, rate_off, fb},
            {dv, div_off, dv ? fb : 0u},
            {mt, mat_off, fb},
            {pt, is_put_off, pt ? n : 0u},
        };
        if (check_mtl_overlaps(outs, 2u, ins, 7u)) {
            return BM_ERR_ARG;
        }
        BmFinScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil || !ensure_priv(sc, ctx->dev, FIN_SC_WR_SINK, 64u)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        bm_status rc = encode_iv_range(
            ctx->cache, sc, cb, desc, 0u, desc->n, pr, price_off, sp, spot_off,
            sk, strike_off, rt, rate_off, dv, div_off, mt, mat_off, pt,
            is_put_off, iv, iv_out_off, sb, status_out_off);
        if (rc == BM_OK) {
            uint64_t sig = ++sc.doneSig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return rc;
    }
}

bm_status bm_gpu_fin_pde_1d_f32_encode(
    bm_gpu_fin *ctx, void *cb_ptr, const bm_fin_pde1d_desc *desc,
    void *contracts_buf, size_t contracts_off, void *price_out_buf,
    size_t price_out_off, void *delta_out_buf, size_t delta_out_off,
    void *gamma_out_buf, size_t gamma_out_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_fin_pde1d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> cb_in = (__bridge id<MTLBuffer>)contracts_buf;
        id<MTLBuffer> pr = (__bridge id<MTLBuffer>)price_out_buf;
        id<MTLBuffer> dl = (__bridge id<MTLBuffer>)delta_out_buf;
        id<MTLBuffer> gm = (__bridge id<MTLBuffer>)gamma_out_buf;
        const size_t B = (size_t)desc->batch;
        const size_t c_bytes = B * sizeof(bm_fin_pde1d_contract);
        const size_t o_bytes = B * sizeof(float);
        if (!check_buf_slice_align(cb_in, contracts_off, c_bytes, 3u) ||
            !check_buf_slice_align(pr, price_out_off, o_bytes, 3u) ||
            (dl != nil &&
             !check_buf_slice_align(dl, delta_out_off, o_bytes, 3u)) ||
            (gm != nil &&
             !check_buf_slice_align(gm, gamma_out_off, o_bytes, 3u))) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[3] = {
            {pr, price_out_off, o_bytes},
            {dl, delta_out_off, dl ? o_bytes : 0u},
            {gm, gamma_out_off, gm ? o_bytes : 0u},
        };
        const mtl_range ins[1] = {{cb_in, contracts_off, c_bytes}};
        if (check_mtl_overlaps(outs, 3u, ins, 1u)) {
            return BM_ERR_ARG;
        }
        BmFinScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil || !ensure_priv(sc, ctx->dev, FIN_SC_WR_SINK, 64u)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        if (desc->n_s > 1024u) {
            size_t need = 0u;
            if (mul_ovf_sz(B, 5u * (size_t)desc->n_s * sizeof(float), &need) ||
                !ensure_priv(sc, ctx->dev, FIN_SC_PDE_GEN, need)) {
                [ctx->encode_pool recycle:sc];
                return BM_ERR_MEMORY;
            }
        }
        bm_status rc = encode_pde1d_range(
            ctx->cache, sc, cb, desc, 0u, desc->batch, cb_in, contracts_off, pr,
            price_out_off, dl, delta_out_off, gm, gamma_out_off);
        if (rc == BM_OK) {
            uint64_t sig = ++sc.doneSig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return rc;
    }
}

bm_status bm_gpu_fin_heston_adi_f32_encode(
    bm_gpu_fin *ctx, void *cb_ptr, const bm_fin_heston_desc *desc,
    void *contracts_buf, size_t contracts_off, void *price_out_buf,
    size_t price_out_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_fin_heston_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> cb_in = (__bridge id<MTLBuffer>)contracts_buf;
        id<MTLBuffer> pr = (__bridge id<MTLBuffer>)price_out_buf;
        const size_t B = (size_t)desc->batch;
        const size_t c_bytes = B * sizeof(bm_fin_heston_contract);
        const size_t o_bytes = B * sizeof(float);
        if (!check_buf_slice_align(cb_in, contracts_off, c_bytes, 3u) ||
            !check_buf_slice_align(pr, price_out_off, o_bytes, 3u)) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[1] = {{pr, price_out_off, o_bytes}};
        const mtl_range ins[1] = {{cb_in, contracts_off, c_bytes}};
        if (check_mtl_overlaps(outs, 1u, ins, 1u)) {
            return BM_ERR_ARG;
        }
        size_t grid_b = 0u, meta_b = 0u;
        if (mul_ovf_sz(B, (size_t)desc->n_s * (size_t)desc->n_v * sizeof(float),
                       &grid_b) ||
            mul_ovf_sz(B, heston_meta_stride_host(desc->n_s, desc->n_v) *
                              sizeof(float),
                       &meta_b)) {
            return BM_ERR_RANGE;
        }
        BmFinScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil || !ensure_priv(sc, ctx->dev, FIN_SC_H_META, meta_b) ||
            !ensure_priv(sc, ctx->dev, FIN_SC_H_V, grid_b) ||
            !ensure_priv(sc, ctx->dev, FIN_SC_H_Y0B, grid_b) ||
            !ensure_priv(sc, ctx->dev, FIN_SC_H_Y1, grid_b) ||
            !ensure_priv(sc, ctx->dev, FIN_SC_H_Y2, grid_b) ||
            !ensure_priv(sc, ctx->dev, FIN_SC_H_A2V, grid_b) ||
            !ensure_priv(sc, ctx->dev, FIN_SC_H_LAM, grid_b)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        bm_status rc = encode_heston_range(ctx->cache, sc, cb, desc, 0u,
                                           desc->batch, cb_in, contracts_off,
                                           pr, price_out_off);
        if (rc == BM_OK) {
            uint64_t sig = ++sc.doneSig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return rc;
    }
}

bm_status bm_gpu_fin_lsm_american_f32_encode(
    bm_gpu_fin *ctx, void *cb_ptr, const bm_fin_lsm_desc *desc,
    void *summary_out_buf, size_t summary_out_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_fin_lsm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_out_buf;
        const size_t s_bytes =
            (size_t)BM_FIN_LSM_SUMMARY_FLOATS * sizeof(float);
        if (!check_buf_slice_align(sb, summary_out_off, s_bytes, 3u)) {
            return BM_ERR_ARG;
        }
        lsm_aux_layout L;
        size_t paths_b =
            (size_t)desc->n_paths * (size_t)desc->n_steps * sizeof(float);
        if (!compute_lsm_aux_layout(desc->n_paths, &L)) {
            return BM_ERR_RANGE;
        }
        BmFinScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil ||
            !ensure_priv(sc, ctx->dev, FIN_SC_LSM_PATHS, paths_b) ||
            !ensure_priv(sc, ctx->dev, FIN_SC_LSM_AUX, L.total_bytes)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        bm_status rc = encode_lsm_full(ctx->cache, sc, cb, desc, &L, sb,
                                       summary_out_off);
        if (rc == BM_OK) {
            uint64_t sig = ++sc.doneSig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return rc;
    }
}

bm_status bm_gpu_fin_portfolio_var_f32_encode(
    bm_gpu_fin *ctx, void *cb_ptr, const bm_fin_var_desc *desc,
    void *chol_l_buf, size_t chol_l_off, void *mu_buf, size_t mu_off,
    void *delta_buf, size_t delta_off, void *gamma_buf, size_t gamma_off,
    void *options_buf, size_t options_off, void *pnl_out_buf,
    size_t pnl_out_off, void *summary_out_buf, size_t summary_out_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_fin_var_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> ch = (__bridge id<MTLBuffer>)chol_l_buf;
        id<MTLBuffer> mu = (__bridge id<MTLBuffer>)mu_buf;
        id<MTLBuffer> dl = (__bridge id<MTLBuffer>)delta_buf;
        id<MTLBuffer> gm = (__bridge id<MTLBuffer>)gamma_buf;
        id<MTLBuffer> op = (__bridge id<MTLBuffer>)options_buf;
        id<MTLBuffer> pn = (__bridge id<MTLBuffer>)pnl_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_out_buf;
        const size_t M = (size_t)desc->n_assets;
        const size_t N = (size_t)desc->n_scen;
        const size_t ch_b = M * M * sizeof(float);
        const size_t m_b = M * sizeof(float);
        const size_t op_b =
            (size_t)desc->n_options * sizeof(bm_fin_var_option);
        const size_t pn_b = N * sizeof(float);
        const size_t sm_b = (size_t)BM_FIN_VAR_SUMMARY_FLOATS * sizeof(float);
        if (!check_buf_slice_align(ch, chol_l_off, ch_b, 3u) ||
            (mu != nil && !check_buf_slice_align(mu, mu_off, m_b, 3u)) ||
            !check_buf_slice_align(dl, delta_off, m_b, 3u) ||
            (gm != nil && !check_buf_slice_align(gm, gamma_off, m_b, 3u)) ||
            (desc->n_options > 0u &&
             !check_buf_slice_align(op, options_off, op_b, 3u)) ||
            (pn != nil && !check_buf_slice_align(pn, pnl_out_off, pn_b, 3u)) ||
            !check_buf_slice_align(sm, summary_out_off, sm_b, 3u)) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[2] = {
            {pn, pnl_out_off, pn ? pn_b : 0u},
            {sm, summary_out_off, sm_b},
        };
        const mtl_range ins[5] = {
            {ch, chol_l_off, ch_b},
            {mu, mu_off, mu ? m_b : 0u},
            {dl, delta_off, m_b},
            {gm, gamma_off, gm ? m_b : 0u},
            {op, options_off, desc->n_options ? op_b : 0u},
        };
        if (check_mtl_overlaps(outs, 2u, ins, 5u)) {
            return BM_ERR_ARG;
        }
        var_aux_layout L;
        if (!compute_var_aux_layout(desc->n_scen, desc->n_assets,
                                    desc->n_options, &L)) {
            return BM_ERR_RANGE;
        }
        BmFinScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil ||
            !ensure_priv(sc, ctx->dev, FIN_SC_LSM_AUX, L.total_bytes) ||
            (pn == nil && !ensure_priv(sc, ctx->dev, FIN_SC_VAR_PNL, pn_b))) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }
        id<MTLBuffer> pnl_use = pn != nil ? pn : sc->_priv[FIN_SC_VAR_PNL];
        size_t pnl_use_off = pn != nil ? pnl_out_off : 0u;
        id<MTLBuffer> aux_b = sc->_priv[FIN_SC_LSM_AUX];
        bm_status rc = encode_var_scen_range(
            ctx->cache, cb, desc, &L, 0u, desc->n_scen, ch, chol_l_off, mu,
            mu_off, dl, delta_off, gm, gamma_off,
            desc->n_options ? op : nil, options_off, pnl_use, pnl_use_off,
            aux_b, aux_b, L.off_hist11, aux_b, L.off_sums, 1, sm,
            summary_out_off);
        if (rc == BM_OK) {
            uint64_t sig = ++sc.doneSig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return rc;
    }
}

// ---------------------------------------------------------------------------
// Synchronous Whole-Machine Operations (AUTO / GPU / CPU / HETERO)
// ---------------------------------------------------------------------------

static bm_fin_mode resolve_exec_mode(bm_fin_mode configured, int any_priv,
                                     uint64_t work, uint64_t gpu_min,
                                     uint64_t hetero_min)
{
    if (configured == BM_FIN_GPU) {
        return BM_FIN_GPU;
    }
    if (configured == BM_FIN_CPU) {
        return BM_FIN_CPU;
    }
    if (configured == BM_FIN_HETERO) {
        return BM_FIN_HETERO;
    }
    // BM_FIN_AUTO: private buffers ALWAYS run on GPU (even N=1 / B=1!)
    if (any_priv) {
        return BM_FIN_GPU;
    }
    if (work >= hetero_min) {
        return BM_FIN_HETERO;
    }
    if (work >= gpu_min) {
        return BM_FIN_GPU;
    }
    return BM_FIN_CPU;
}

static bm_status wait_hetero_cb_locked(bm_gpu_fin *ctx, id<MTLCommandBuffer> cb,
                                       uint64_t sig, int cal_wait,
                                       uint64_t t_commit_cpu,
                                       uint64_t *gpu_wall_out,
                                       int *gpu_early_out, double *gpu_ns_out)
{
    if (cal_wait) {
        [cb waitUntilCompleted];
        uint64_t t_done = bm_cpu_now_ns();
        *gpu_wall_out = t_done - t_commit_cpu;
        *gpu_early_out = 0;
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        if (gpu_ns_out != NULL) {
            CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
            *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
        return BM_OK;
    }
    *gpu_early_out = (ctx->event.signaledValue >= sig) ? 1 : 0;
    bm_status st = wait_event_spin(ctx, sig);
    uint64_t t_done = bm_cpu_now_ns();
    *gpu_wall_out = t_done - t_commit_cpu;
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return st;
}

// ---- 1A. Synchronous BSM + 5 Greeks ----

bm_status bm_gpu_fin_bsm_greeks_f32(
    bm_gpu_fin *ctx, const bm_fin_bsm_desc *desc, void *spot_buf,
    void *strike_buf, void *rate_buf, void *div_buf, void *vol_buf,
    void *mat_buf, void *is_put_buf, void *out_buf, const bm_fin_params *params,
    bm_fin_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_fin_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_fin_bsm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> sp = (__bridge id<MTLBuffer>)spot_buf;
        id<MTLBuffer> sk = (__bridge id<MTLBuffer>)strike_buf;
        id<MTLBuffer> rt = (__bridge id<MTLBuffer>)rate_buf;
        id<MTLBuffer> dv = (__bridge id<MTLBuffer>)div_buf;
        id<MTLBuffer> vl = (__bridge id<MTLBuffer>)vol_buf;
        id<MTLBuffer> mt = (__bridge id<MTLBuffer>)mat_buf;
        id<MTLBuffer> pt = (__bridge id<MTLBuffer>)is_put_buf;
        id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
        const size_t n = (size_t)desc->n;
        const size_t fb = n * sizeof(float);
        const size_t out_b = bm_fin_bsm_out_bytes(desc->n);
        if (!check_buf_slice_align(sp, 0u, fb, 3u) ||
            !check_buf_slice_align(sk, 0u, fb, 3u) ||
            !check_buf_slice_align(rt, 0u, fb, 3u) ||
            (dv != nil && !check_buf_slice_align(dv, 0u, fb, 3u)) ||
            !check_buf_slice_align(vl, 0u, fb, 3u) ||
            !check_buf_slice_align(mt, 0u, fb, 3u) ||
            (pt != nil && !check_buf_slice_align(pt, 0u, n, 0u)) ||
            !check_buf_slice_align(ob, 0u, out_b, 3u)) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[1] = {{ob, 0u, out_b}};
        const mtl_range ins[7] = {
            {sp, 0u, fb},           {sk, 0u, fb},
            {rt, 0u, fb},           {dv, 0u, dv ? fb : 0u},
            {vl, 0u, fb},           {mt, 0u, fb},
            {pt, 0u, pt ? n : 0u},
        };
        if (check_mtl_overlaps(outs, 1u, ins, 7u)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_buf_private(sp) || is_buf_private(sk) ||
                             is_buf_private(rt) || is_buf_private(dv) ||
                             is_buf_private(vl) || is_buf_private(mt) ||
                             is_buf_private(pt) || is_buf_private(ob);
        if ((ctx->mode == BM_FIN_CPU || ctx->mode == BM_FIN_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t bytes_in =
            (uint64_t)(5u + (dv != nil ? 1u : 0u)) * fb + (pt != nil ? n : 0u);
        const uint64_t bytes_out = (uint64_t)out_b;
        const uint32_t req = params ? params->threads : 0u;
        const bm_fin_mode eff =
            resolve_exec_mode(ctx->mode, any_priv, (uint64_t)desc->n,
                              32768ull, 262144ull);

        if (eff == BM_FIN_CPU) {
            bm_cpu_fin_bsm_greeks_range_f32(
                desc->n, 0u, desc->n, (const float *)sp.contents,
                (const float *)sk.contents, (const float *)rt.contents,
                dv ? (const float *)dv.contents : NULL,
                (const float *)vl.contents, (const float *)mt.contents,
                pt ? (const uint8_t *)pt.contents : NULL, (float *)ob.contents,
                req);
            if (info) {
                info->gpu_ns = 0.0;
                info->bytes_in = bytes_in;
                info->bytes_out = bytes_out;
            }
            return BM_OK;
        }

        pthread_mutex_lock(&ctx->lock);
        double gpu_ns = 0.0;
        bm_status rc = BM_OK;

        if (eff == BM_FIN_HETERO) {
            const uint64_t key =
                mix_key(desc->n, dv != nil ? 1u : 0u, pt != nil ? 1u : 0u, 1u);
            const double frac = hetero_choose_frac(
                ctx, FIN_OP_BSM, key, (double)desc->n, 0.72);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                bm_cpu_fin_bsm_greeks_range_f32(
                    desc->n, 0u, desc->n, (const float *)sp.contents,
                    (const float *)sk.contents, (const float *)rt.contents,
                    dv ? (const float *)dv.contents : NULL,
                    (const float *)vl.contents, (const float *)mt.contents,
                    pt ? (const uint8_t *)pt.contents : NULL,
                    (float *)ob.contents, req);
                if (info) {
                    info->gpu_ns = 0.0;
                    info->bytes_in = bytes_in;
                    info->bytes_out = bytes_out;
                }
                return BM_OK;
            }
            fin_split split =
                plan_1d_split(desc->n, sizeof(float), BM_FIN_BSM_COMPONENTS,
                              frac);
            if (split.can_split) {
                const int cal_wait =
                    want_hetero_cal_wait(ctx, FIN_OP_BSM, key) ||
                    (info != NULL);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                rc = encode_bsm_range(ctx->cache, cb, desc->n, split.g0,
                                      split.g1, sp, 0u, sk, 0u, rt, 0u, dv, 0u,
                                      vl, 0u, mt, 0u, pt, 0u, ob, 0u);
                if (rc != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return rc;
                }
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                uint64_t t_up = host_uptime_ns();
                uint64_t t_c0 = bm_cpu_now_ns();
                [cb commit];

                bm_cpu_fin_bsm_greeks_range_f32(
                    desc->n, split.c0, split.c1, (const float *)sp.contents,
                    (const float *)sk.contents, (const float *)rt.contents,
                    dv ? (const float *)dv.contents : NULL,
                    (const float *)vl.contents, (const float *)mt.contents,
                    pt ? (const uint8_t *)pt.contents : NULL,
                    (float *)ob.contents, req);
                uint64_t cpu_dur = bm_cpu_now_ns() - t_c0;

                uint64_t gpu_wall = 0ull;
                int gpu_early = 0;
                rc = wait_hetero_cb_locked(ctx, cb, sig, cal_wait, t_c0,
                                           &gpu_wall, &gpu_early,
                                           info ? &gpu_ns : NULL);
                if (rc == BM_OK && split.has_seams) {
                    bm_cpu_fin_bsm_greeks_range_f32(
                        desc->n, split.seam_a0, split.seam_a1,
                        (const float *)sp.contents, (const float *)sk.contents,
                        (const float *)rt.contents,
                        dv ? (const float *)dv.contents : NULL,
                        (const float *)vl.contents, (const float *)mt.contents,
                        pt ? (const uint8_t *)pt.contents : NULL,
                        (float *)ob.contents, 1u);
                    bm_cpu_fin_bsm_greeks_range_f32(
                        desc->n, split.seam_b0, split.seam_b1,
                        (const float *)sp.contents, (const float *)sk.contents,
                        (const float *)rt.contents,
                        dv ? (const float *)dv.contents : NULL,
                        (const float *)vl.contents, (const float *)mt.contents,
                        pt ? (const uint8_t *)pt.contents : NULL,
                        (float *)ob.contents, 1u);
                }
                if (rc == BM_OK) {
                    hetero_record(ctx, FIN_OP_BSM, key,
                                  (double)(split.g1 - split.g0),
                                  (double)(split.c1 - split.c0), t_up, cb,
                                  cpu_dur, gpu_wall, cal_wait, gpu_early);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (rc == BM_OK && info) {
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = bytes_in;
                    info->bytes_out = bytes_out;
                }
                return rc;
            }
        }

        // Pure GPU fallback / BM_FIN_GPU
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        rc = encode_bsm_range(ctx->cache, cb, desc->n, 0u, desc->n, sp, 0u, sk,
                              0u, rt, 0u, dv, 0u, vl, 0u, mt, 0u, pt, 0u, ob,
                              0u);
        if (rc == BM_OK) {
            rc = commit_and_wait_locked(ctx, cb, info != NULL,
                                        info ? &gpu_ns : NULL);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (rc == BM_OK && info) {
            info->gpu_ns = gpu_ns;
            info->bytes_in = bytes_in;
            info->bytes_out = bytes_out;
        }
        return rc;
    }
}

// ---- 1B. Synchronous Implied Volatility ----

bm_status bm_gpu_fin_implied_vol_f32(
    bm_gpu_fin *ctx, const bm_fin_iv_desc *desc, void *price_buf,
    void *spot_buf, void *strike_buf, void *rate_buf, void *div_buf,
    void *mat_buf, void *is_put_buf, void *iv_out_buf, void *status_out_buf,
    const bm_fin_params *params, bm_fin_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_fin_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_fin_iv_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> pr = (__bridge id<MTLBuffer>)price_buf;
        id<MTLBuffer> sp = (__bridge id<MTLBuffer>)spot_buf;
        id<MTLBuffer> sk = (__bridge id<MTLBuffer>)strike_buf;
        id<MTLBuffer> rt = (__bridge id<MTLBuffer>)rate_buf;
        id<MTLBuffer> dv = (__bridge id<MTLBuffer>)div_buf;
        id<MTLBuffer> mt = (__bridge id<MTLBuffer>)mat_buf;
        id<MTLBuffer> pt = (__bridge id<MTLBuffer>)is_put_buf;
        id<MTLBuffer> iv = (__bridge id<MTLBuffer>)iv_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)status_out_buf;
        const size_t n = (size_t)desc->n;
        const size_t fb = n * sizeof(float);
        if (!check_buf_slice_align(pr, 0u, fb, 3u) ||
            !check_buf_slice_align(sp, 0u, fb, 3u) ||
            !check_buf_slice_align(sk, 0u, fb, 3u) ||
            !check_buf_slice_align(rt, 0u, fb, 3u) ||
            (dv != nil && !check_buf_slice_align(dv, 0u, fb, 3u)) ||
            !check_buf_slice_align(mt, 0u, fb, 3u) ||
            (pt != nil && !check_buf_slice_align(pt, 0u, n, 0u)) ||
            !check_buf_slice_align(iv, 0u, fb, 3u) ||
            (sb != nil && !check_buf_slice_align(sb, 0u, n, 0u))) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[2] = {
            {iv, 0u, fb},
            {sb, 0u, sb ? n : 0u},
        };
        const mtl_range ins[7] = {
            {pr, 0u, fb}, {sp, 0u, fb}, {sk, 0u, fb},
            {rt, 0u, fb}, {dv, 0u, dv ? fb : 0u},
            {mt, 0u, fb}, {pt, 0u, pt ? n : 0u},
        };
        if (check_mtl_overlaps(outs, 2u, ins, 7u)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_buf_private(pr) || is_buf_private(sp) ||
                             is_buf_private(sk) || is_buf_private(rt) ||
                             is_buf_private(dv) || is_buf_private(mt) ||
                             is_buf_private(pt) || is_buf_private(iv) ||
                             is_buf_private(sb);
        if ((ctx->mode == BM_FIN_CPU || ctx->mode == BM_FIN_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t bytes_in =
            (uint64_t)(5u + (dv != nil ? 1u : 0u)) * fb + (pt != nil ? n : 0u);
        const uint64_t bytes_out = (uint64_t)fb + (sb != nil ? n : 0u);
        const uint32_t req = params ? params->threads : 0u;
        const bm_fin_mode eff = resolve_exec_mode(
            ctx->mode, any_priv, (uint64_t)desc->n, 4096ull, 262144ull);

        if (eff == BM_FIN_CPU) {
            bm_cpu_fin_implied_vol_range_f32(
                desc, 0u, desc->n, (const float *)pr.contents,
                (const float *)sp.contents, (const float *)sk.contents,
                (const float *)rt.contents,
                dv ? (const float *)dv.contents : NULL,
                (const float *)mt.contents,
                pt ? (const uint8_t *)pt.contents : NULL, (float *)iv.contents,
                sb ? (uint8_t *)sb.contents : NULL, req);
            if (info) {
                info->gpu_ns = 0.0;
                info->bytes_in = bytes_in;
                info->bytes_out = bytes_out;
            }
            return BM_OK;
        }

        pthread_mutex_lock(&ctx->lock);
        if (!ensure_priv(ctx->sync_scratch, ctx->dev, FIN_SC_WR_SINK, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        double gpu_ns = 0.0;
        bm_status rc = BM_OK;

        if (eff == BM_FIN_HETERO) {
            const uint64_t key =
                mix_key(desc->n, sb != nil ? 1u : 0u, desc->max_iters, 2u);
            const double frac = hetero_choose_frac(
                ctx, FIN_OP_IV, key, (double)desc->n, 0.78);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                bm_cpu_fin_implied_vol_range_f32(
                    desc, 0u, desc->n, (const float *)pr.contents,
                    (const float *)sp.contents, (const float *)sk.contents,
                    (const float *)rt.contents,
                    dv ? (const float *)dv.contents : NULL,
                    (const float *)mt.contents,
                    pt ? (const uint8_t *)pt.contents : NULL,
                    (float *)iv.contents, sb ? (uint8_t *)sb.contents : NULL,
                    req);
                if (info) {
                    info->gpu_ns = 0.0;
                    info->bytes_in = bytes_in;
                    info->bytes_out = bytes_out;
                }
                return BM_OK;
            }
            // If status_out (1B/elem) is active, step = 128 elems (128B aligned
            // for both status_out and float iv_out!). Otherwise step = 32 elems.
            const uint64_t elem_b = (sb != nil) ? 1ull : sizeof(float);
            fin_split split = plan_1d_split(desc->n, elem_b, 1u, frac);
            if (split.can_split) {
                const int cal_wait =
                    want_hetero_cal_wait(ctx, FIN_OP_IV, key) || (info != NULL);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                rc = encode_iv_range(ctx->cache, ctx->sync_scratch, cb, desc,
                                     split.g0, split.g1, pr, 0u, sp, 0u, sk, 0u,
                                     rt, 0u, dv, 0u, mt, 0u, pt, 0u, iv, 0u, sb,
                                     0u);
                if (rc != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return rc;
                }
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                uint64_t t_up = host_uptime_ns();
                uint64_t t_c0 = bm_cpu_now_ns();
                [cb commit];

                bm_cpu_fin_implied_vol_range_f32(
                    desc, split.c0, split.c1, (const float *)pr.contents,
                    (const float *)sp.contents, (const float *)sk.contents,
                    (const float *)rt.contents,
                    dv ? (const float *)dv.contents : NULL,
                    (const float *)mt.contents,
                    pt ? (const uint8_t *)pt.contents : NULL,
                    (float *)iv.contents, sb ? (uint8_t *)sb.contents : NULL,
                    req);
                uint64_t cpu_dur = bm_cpu_now_ns() - t_c0;
                uint64_t gpu_wall = 0ull;
                int gpu_early = 0;
                rc = wait_hetero_cb_locked(ctx, cb, sig, cal_wait, t_c0,
                                           &gpu_wall, &gpu_early,
                                           info ? &gpu_ns : NULL);
                if (rc == BM_OK) {
                    hetero_record(ctx, FIN_OP_IV, key,
                                  (double)(split.g1 - split.g0),
                                  (double)(split.c1 - split.c0), t_up, cb,
                                  cpu_dur, gpu_wall, cal_wait, gpu_early);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (rc == BM_OK && info) {
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = bytes_in;
                    info->bytes_out = bytes_out;
                }
                return rc;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        rc = encode_iv_range(ctx->cache, ctx->sync_scratch, cb, desc, 0u,
                             desc->n, pr, 0u, sp, 0u, sk, 0u, rt, 0u, dv, 0u,
                             mt, 0u, pt, 0u, iv, 0u, sb, 0u);
        if (rc == BM_OK) {
            rc = commit_and_wait_locked(ctx, cb, info != NULL,
                                        info ? &gpu_ns : NULL);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (rc == BM_OK && info) {
            info->gpu_ns = gpu_ns;
            info->bytes_in = bytes_in;
            info->bytes_out = bytes_out;
        }
        return rc;
    }
}

// ---- 2. Synchronous 1D Crank-Nicolson & Rannacher PDE ----

bm_status bm_gpu_fin_pde_1d_f32(
    bm_gpu_fin *ctx, const bm_fin_pde1d_desc *desc, void *contracts_buf,
    void *price_out_buf, void *delta_out_buf, void *gamma_out_buf,
    const bm_fin_params *params, bm_fin_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_fin_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_fin_pde1d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> cb_in = (__bridge id<MTLBuffer>)contracts_buf;
        id<MTLBuffer> pr = (__bridge id<MTLBuffer>)price_out_buf;
        id<MTLBuffer> dl = (__bridge id<MTLBuffer>)delta_out_buf;
        id<MTLBuffer> gm = (__bridge id<MTLBuffer>)gamma_out_buf;
        const size_t B = (size_t)desc->batch;
        const size_t c_bytes = B * sizeof(bm_fin_pde1d_contract);
        const size_t o_bytes = B * sizeof(float);
        if (!check_buf_slice_align(cb_in, 0u, c_bytes, 3u) ||
            !check_buf_slice_align(pr, 0u, o_bytes, 3u) ||
            (dl != nil && !check_buf_slice_align(dl, 0u, o_bytes, 3u)) ||
            (gm != nil && !check_buf_slice_align(gm, 0u, o_bytes, 3u))) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[3] = {
            {pr, 0u, o_bytes},
            {dl, 0u, dl ? o_bytes : 0u},
            {gm, 0u, gm ? o_bytes : 0u},
        };
        const mtl_range ins[1] = {{cb_in, 0u, c_bytes}};
        if (check_mtl_overlaps(outs, 3u, ins, 1u)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_buf_private(cb_in) || is_buf_private(pr) ||
                             is_buf_private(dl) || is_buf_private(gm);
        if ((ctx->mode == BM_FIN_CPU || ctx->mode == BM_FIN_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        // Shared-buffer validation parity across CPU / shared-GPU / HETERO
        if (!is_buf_private(cb_in)) {
            const bm_fin_pde1d_contract *cs =
                (const bm_fin_pde1d_contract *)cb_in.contents;
            for (uint32_t b = 0u; b < desc->batch; b++) {
                st = bm_fin_pde1d_contract_check(&cs[b], desc->n_s, desc->n_t);
                if (st != BM_OK) {
                    return st;
                }
            }
        }
        const uint64_t bytes_in = (uint64_t)c_bytes;
        const uint64_t bytes_out =
            (uint64_t)o_bytes * (1ull + (dl ? 1ull : 0ull) + (gm ? 1ull : 0ull));
        const uint32_t req = params ? params->threads : 0u;
        const uint64_t work =
            (uint64_t)desc->batch * (uint64_t)desc->n_s * (uint64_t)desc->n_t;
        const bm_fin_mode eff =
            resolve_exec_mode(ctx->mode, any_priv, work, 200000ull, 20000000ull);

        if (eff == BM_FIN_CPU) {
            st = bm_cpu_fin_pde_1d_range_f32(
                desc, 0u, desc->batch,
                (const bm_fin_pde1d_contract *)cb_in.contents,
                (float *)pr.contents, dl ? (float *)dl.contents : NULL,
                gm ? (float *)gm.contents : NULL, req);
            if (st == BM_OK && info) {
                info->gpu_ns = 0.0;
                info->bytes_in = bytes_in;
                info->bytes_out = bytes_out;
            }
            return st;
        }

        pthread_mutex_lock(&ctx->lock);
        if (!ensure_priv(ctx->sync_scratch, ctx->dev, FIN_SC_WR_SINK, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        if (desc->n_s > 1024u) {
            size_t need = 0u;
            if (mul_ovf_sz(B, 5u * (size_t)desc->n_s * sizeof(float), &need) ||
                !ensure_priv(ctx->sync_scratch, ctx->dev, FIN_SC_PDE_GEN,
                             need)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
        }
        double gpu_ns = 0.0;
        bm_status rc = BM_OK;

        if (eff == BM_FIN_HETERO) {
            const uint64_t key =
                mix_key(desc->batch, desc->n_s, desc->n_t, 3u);
            const double frac = hetero_choose_frac(
                ctx, FIN_OP_PDE1D, key, (double)desc->batch, 0.85);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                rc = bm_cpu_fin_pde_1d_range_f32(
                    desc, 0u, desc->batch,
                    (const bm_fin_pde1d_contract *)cb_in.contents,
                    (float *)pr.contents, dl ? (float *)dl.contents : NULL,
                    gm ? (float *)gm.contents : NULL, req);
                if (rc == BM_OK && info) {
                    info->gpu_ns = 0.0;
                    info->bytes_in = bytes_in;
                    info->bytes_out = bytes_out;
                }
                return rc;
            }
            fin_split split =
                plan_1d_split(desc->batch, sizeof(float), 1u, frac);
            if (split.can_split) {
                const int cal_wait =
                    want_hetero_cal_wait(ctx, FIN_OP_PDE1D, key) ||
                    (info != NULL);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                rc = encode_pde1d_range(ctx->cache, ctx->sync_scratch, cb, desc,
                                        split.g0, split.g1, cb_in, 0u, pr, 0u,
                                        dl, 0u, gm, 0u);
                if (rc != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return rc;
                }
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                uint64_t t_up = host_uptime_ns();
                uint64_t t_c0 = bm_cpu_now_ns();
                [cb commit];

                bm_status cpu_rc = bm_cpu_fin_pde_1d_range_f32(
                    desc, split.c0, split.c1,
                    (const bm_fin_pde1d_contract *)cb_in.contents,
                    (float *)pr.contents, dl ? (float *)dl.contents : NULL,
                    gm ? (float *)gm.contents : NULL, req);
                uint64_t cpu_dur = bm_cpu_now_ns() - t_c0;
                uint64_t gpu_wall = 0ull;
                int gpu_early = 0;
                rc = wait_hetero_cb_locked(ctx, cb, sig, cal_wait, t_c0,
                                           &gpu_wall, &gpu_early,
                                           info ? &gpu_ns : NULL);
                if (rc == BM_OK) {
                    rc = cpu_rc;
                }
                if (rc == BM_OK) {
                    hetero_record(ctx, FIN_OP_PDE1D, key,
                                  (double)(split.g1 - split.g0),
                                  (double)(split.c1 - split.c0), t_up, cb,
                                  cpu_dur, gpu_wall, cal_wait, gpu_early);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (rc == BM_OK && info) {
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = bytes_in;
                    info->bytes_out = bytes_out;
                }
                return rc;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        rc = encode_pde1d_range(ctx->cache, ctx->sync_scratch, cb, desc, 0u,
                                desc->batch, cb_in, 0u, pr, 0u, dl, 0u, gm, 0u);
        if (rc == BM_OK) {
            rc = commit_and_wait_locked(ctx, cb, info != NULL,
                                        info ? &gpu_ns : NULL);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (rc == BM_OK && info) {
            info->gpu_ns = gpu_ns;
            info->bytes_in = bytes_in;
            info->bytes_out = bytes_out;
        }
        return rc;
    }
}

// ---- 3. Synchronous 2D Heston Stochastic-Volatility Craig-Sneyd ADI ----

bm_status bm_gpu_fin_heston_adi_f32(
    bm_gpu_fin *ctx, const bm_fin_heston_desc *desc, void *contracts_buf,
    void *price_out_buf, const bm_fin_params *params, bm_fin_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_fin_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_fin_heston_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> cb_in = (__bridge id<MTLBuffer>)contracts_buf;
        id<MTLBuffer> pr = (__bridge id<MTLBuffer>)price_out_buf;
        const size_t B = (size_t)desc->batch;
        const size_t c_bytes = B * sizeof(bm_fin_heston_contract);
        const size_t o_bytes = B * sizeof(float);
        if (!check_buf_slice_align(cb_in, 0u, c_bytes, 3u) ||
            !check_buf_slice_align(pr, 0u, o_bytes, 3u)) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[1] = {{pr, 0u, o_bytes}};
        const mtl_range ins[1] = {{cb_in, 0u, c_bytes}};
        if (check_mtl_overlaps(outs, 1u, ins, 1u)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_buf_private(cb_in) || is_buf_private(pr);
        if ((ctx->mode == BM_FIN_CPU || ctx->mode == BM_FIN_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        if (!is_buf_private(cb_in)) {
            const bm_fin_heston_contract *cs =
                (const bm_fin_heston_contract *)cb_in.contents;
            for (uint32_t b = 0u; b < desc->batch; b++) {
                st = bm_fin_heston_contract_check(&cs[b], desc);
                if (st != BM_OK) {
                    return st;
                }
            }
        }
        const uint64_t bytes_in = (uint64_t)c_bytes;
        const uint64_t bytes_out = (uint64_t)o_bytes;
        const uint32_t req = params ? params->threads : 0u;
        const uint64_t work = (uint64_t)desc->batch * (uint64_t)desc->n_s *
                              (uint64_t)desc->n_v * (uint64_t)desc->n_t;
        const bm_fin_mode eff = resolve_exec_mode(
            ctx->mode, any_priv, work, 100000ull, 100000000ull);

        if (eff == BM_FIN_CPU) {
            st = bm_cpu_fin_heston_adi_range_f32(
                desc, 0u, desc->batch,
                (const bm_fin_heston_contract *)cb_in.contents,
                (float *)pr.contents, req);
            if (st == BM_OK && info) {
                info->gpu_ns = 0.0;
                info->bytes_in = bytes_in;
                info->bytes_out = bytes_out;
            }
            return st;
        }

        size_t grid_b = 0u, meta_b = 0u;
        if (mul_ovf_sz(B, (size_t)desc->n_s * (size_t)desc->n_v * sizeof(float),
                       &grid_b) ||
            mul_ovf_sz(B, heston_meta_stride_host(desc->n_s, desc->n_v) *
                              sizeof(float),
                       &meta_b)) {
            return BM_ERR_RANGE;
        }

        pthread_mutex_lock(&ctx->lock);
        BmFinScratch *sc = ctx->sync_scratch;
        if (!ensure_priv(sc, ctx->dev, FIN_SC_H_META, meta_b) ||
            !ensure_priv(sc, ctx->dev, FIN_SC_H_V, grid_b) ||
            !ensure_priv(sc, ctx->dev, FIN_SC_H_Y0B, grid_b) ||
            !ensure_priv(sc, ctx->dev, FIN_SC_H_Y1, grid_b) ||
            !ensure_priv(sc, ctx->dev, FIN_SC_H_Y2, grid_b) ||
            !ensure_priv(sc, ctx->dev, FIN_SC_H_A2V, grid_b) ||
            !ensure_priv(sc, ctx->dev, FIN_SC_H_LAM, grid_b)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        double gpu_ns = 0.0;
        bm_status rc = BM_OK;

        if (eff == BM_FIN_HETERO) {
            const uint64_t key = mix_key(desc->batch, desc->n_s, desc->n_v,
                                         (uint64_t)desc->n_t | (4ull << 32));
            const double frac = hetero_choose_frac(
                ctx, FIN_OP_HESTON, key, (double)desc->batch, 0.85);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                rc = bm_cpu_fin_heston_adi_range_f32(
                    desc, 0u, desc->batch,
                    (const bm_fin_heston_contract *)cb_in.contents,
                    (float *)pr.contents, req);
                if (rc == BM_OK && info) {
                    info->gpu_ns = 0.0;
                    info->bytes_in = bytes_in;
                    info->bytes_out = bytes_out;
                }
                return rc;
            }
            fin_split split =
                plan_1d_split(desc->batch, sizeof(float), 1u, frac);
            if (split.can_split) {
                const int cal_wait =
                    want_hetero_cal_wait(ctx, FIN_OP_HESTON, key) ||
                    (info != NULL);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                rc = encode_heston_range(ctx->cache, sc, cb, desc, split.g0,
                                         split.g1, cb_in, 0u, pr, 0u);
                if (rc != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return rc;
                }
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                uint64_t t_up = host_uptime_ns();
                uint64_t t_c0 = bm_cpu_now_ns();
                [cb commit];

                bm_status cpu_rc = bm_cpu_fin_heston_adi_range_f32(
                    desc, split.c0, split.c1,
                    (const bm_fin_heston_contract *)cb_in.contents,
                    (float *)pr.contents, req);
                uint64_t cpu_dur = bm_cpu_now_ns() - t_c0;
                uint64_t gpu_wall = 0ull;
                int gpu_early = 0;
                rc = wait_hetero_cb_locked(ctx, cb, sig, cal_wait, t_c0,
                                           &gpu_wall, &gpu_early,
                                           info ? &gpu_ns : NULL);
                if (rc == BM_OK) {
                    rc = cpu_rc;
                }
                if (rc == BM_OK) {
                    hetero_record(ctx, FIN_OP_HESTON, key,
                                  (double)(split.g1 - split.g0),
                                  (double)(split.c1 - split.c0), t_up, cb,
                                  cpu_dur, gpu_wall, cal_wait, gpu_early);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (rc == BM_OK && info) {
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = bytes_in;
                    info->bytes_out = bytes_out;
                }
                return rc;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        rc = encode_heston_range(ctx->cache, sc, cb, desc, 0u, desc->batch,
                                 cb_in, 0u, pr, 0u);
        if (rc == BM_OK) {
            rc = commit_and_wait_locked(ctx, cb, info != NULL,
                                        info ? &gpu_ns : NULL);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (rc == BM_OK && info) {
            info->gpu_ns = gpu_ns;
            info->bytes_in = bytes_in;
            info->bytes_out = bytes_out;
        }
        return rc;
    }
}

// ---- 4. Synchronous Longstaff-Schwartz American/Bermudan Monte Carlo ----

bm_status bm_gpu_fin_lsm_american_f32(bm_gpu_fin *ctx,
                                      const bm_fin_lsm_desc *desc,
                                      void *summary_out_buf,
                                      const bm_fin_params *params,
                                      bm_fin_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_fin_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_fin_lsm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_out_buf;
        const size_t s_bytes =
            (size_t)BM_FIN_LSM_SUMMARY_FLOATS * sizeof(float);
        if (!check_buf_slice_align(sb, 0u, s_bytes, 3u)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_buf_private(sb);
        if ((ctx->mode == BM_FIN_CPU || ctx->mode == BM_FIN_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t bytes_in = 0ull;
        const uint64_t bytes_out = (uint64_t)s_bytes;
        const uint64_t work = (uint64_t)desc->n_paths * (uint64_t)desc->n_steps;
        const bm_fin_mode eff =
            (ctx->mode == BM_FIN_HETERO)
                ? BM_FIN_GPU
                : resolve_exec_mode(ctx->mode, any_priv, work, 250000ull,
                                    UINT64_MAX);

        if (eff == BM_FIN_CPU) {
            st = bm_cpu_fin_lsm_american_f32(desc, (float *)sb.contents,
                                             params);
            if (st == BM_OK && info) {
                info->gpu_ns = 0.0;
                info->bytes_in = bytes_in;
                info->bytes_out = bytes_out;
            }
            return st;
        }

        lsm_aux_layout L;
        size_t paths_b =
            (size_t)desc->n_paths * (size_t)desc->n_steps * sizeof(float);
        if (!compute_lsm_aux_layout(desc->n_paths, &L)) {
            return BM_ERR_RANGE;
        }

        pthread_mutex_lock(&ctx->lock);
        BmFinScratch *sc = ctx->sync_scratch;
        if (!ensure_priv(sc, ctx->dev, FIN_SC_LSM_PATHS, paths_b) ||
            !ensure_priv(sc, ctx->dev, FIN_SC_LSM_AUX, L.total_bytes)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        double gpu_ns = 0.0;
        bm_status rc = encode_lsm_full(ctx->cache, sc, cb, desc, &L, sb, 0u);
        if (rc == BM_OK) {
            rc = commit_and_wait_locked(ctx, cb, info != NULL,
                                        info ? &gpu_ns : NULL);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (rc == BM_OK && info) {
            info->gpu_ns = gpu_ns;
            info->bytes_in = bytes_in;
            info->bytes_out = bytes_out;
        }
        return rc;
    }
}

// ---- 5. Synchronous Correlated Portfolio VaR / CVaR ----

bm_status bm_gpu_fin_portfolio_var_f32(
    bm_gpu_fin *ctx, const bm_fin_var_desc *desc, void *chol_l_buf,
    void *mu_buf, void *delta_buf, void *gamma_buf, void *options_buf,
    void *pnl_out_buf, void *summary_out_buf, const bm_fin_params *params,
    bm_fin_info *info)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_fin_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_fin_var_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> ch = (__bridge id<MTLBuffer>)chol_l_buf;
        id<MTLBuffer> mu = (__bridge id<MTLBuffer>)mu_buf;
        id<MTLBuffer> dl = (__bridge id<MTLBuffer>)delta_buf;
        id<MTLBuffer> gm = (__bridge id<MTLBuffer>)gamma_buf;
        id<MTLBuffer> op = (__bridge id<MTLBuffer>)options_buf;
        id<MTLBuffer> pn = (__bridge id<MTLBuffer>)pnl_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_out_buf;
        const size_t M = (size_t)desc->n_assets;
        const size_t N = (size_t)desc->n_scen;
        const size_t ch_b = M * M * sizeof(float);
        const size_t m_b = M * sizeof(float);
        const size_t op_b =
            (size_t)desc->n_options * sizeof(bm_fin_var_option);
        const size_t pn_b = N * sizeof(float);
        const size_t sm_b = (size_t)BM_FIN_VAR_SUMMARY_FLOATS * sizeof(float);
        if (!check_buf_slice_align(ch, 0u, ch_b, 3u) ||
            (mu != nil && !check_buf_slice_align(mu, 0u, m_b, 3u)) ||
            !check_buf_slice_align(dl, 0u, m_b, 3u) ||
            (gm != nil && !check_buf_slice_align(gm, 0u, m_b, 3u)) ||
            (desc->n_options > 0u &&
             !check_buf_slice_align(op, 0u, op_b, 3u)) ||
            (pn != nil && !check_buf_slice_align(pn, 0u, pn_b, 3u)) ||
            !check_buf_slice_align(sm, 0u, sm_b, 3u)) {
            return BM_ERR_ARG;
        }
        const mtl_range outs[2] = {
            {pn, 0u, pn ? pn_b : 0u},
            {sm, 0u, sm_b},
        };
        const mtl_range ins[5] = {
            {ch, 0u, ch_b},
            {mu, 0u, mu ? m_b : 0u},
            {dl, 0u, m_b},
            {gm, 0u, gm ? m_b : 0u},
            {op, 0u, desc->n_options ? op_b : 0u},
        };
        if (check_mtl_overlaps(outs, 2u, ins, 5u)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_buf_private(ch) || is_buf_private(mu) ||
                             is_buf_private(dl) || is_buf_private(gm) ||
                             (desc->n_options > 0u && is_buf_private(op)) ||
                             is_buf_private(pn) || is_buf_private(sm);
        if ((ctx->mode == BM_FIN_CPU || ctx->mode == BM_FIN_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        // Shared-buffer validation parity across CPU / shared-GPU / HETERO
        if (!is_buf_private(ch)) {
            const float *L = (const float *)ch.contents;
            for (size_t i = 0u; i < M; i++) {
                for (size_t j = 0u; j <= i; j++) {
                    if (!isfinite(L[i * M + j])) {
                        return BM_ERR_NONFINITE;
                    }
                }
            }
        }
        if (!is_buf_private(dl)) {
            const float *dv = (const float *)dl.contents;
            for (size_t i = 0u; i < M; i++) {
                if (!isfinite(dv[i])) {
                    return BM_ERR_NONFINITE;
                }
            }
        }
        if (mu != nil && !is_buf_private(mu)) {
            const float *mv = (const float *)mu.contents;
            for (size_t i = 0u; i < M; i++) {
                if (!isfinite(mv[i])) {
                    return BM_ERR_NONFINITE;
                }
            }
        }
        if (gm != nil && !is_buf_private(gm)) {
            const float *gv = (const float *)gm.contents;
            for (size_t i = 0u; i < M; i++) {
                if (!isfinite(gv[i])) {
                    return BM_ERR_NONFINITE;
                }
            }
        }
        if (desc->n_options > 0u && !is_buf_private(op)) {
            const bm_fin_var_option *ov =
                (const bm_fin_var_option *)op.contents;
            for (uint32_t k = 0u; k < desc->n_options; k++) {
                st = bm_fin_var_option_check(&ov[k], desc->n_assets);
                if (st != BM_OK) {
                    return st;
                }
            }
        }

        const uint64_t bytes_in =
            (uint64_t)ch_b + m_b + (mu ? m_b : 0u) + (gm ? m_b : 0u) +
            (desc->n_options ? op_b : 0u);
        const uint64_t bytes_out = (uint64_t)sm_b + (pn ? pn_b : 0u);
        const uint32_t req = params ? params->threads : 0u;
        const uint64_t work = (uint64_t)desc->n_scen * (uint64_t)desc->n_assets;
        const bm_fin_mode eff = resolve_exec_mode(
            ctx->mode, any_priv, work, 262144ull, 8388608ull);

        if (eff == BM_FIN_CPU) {
            st = bm_cpu_fin_portfolio_var_f32(
                desc, (const float *)ch.contents,
                mu ? (const float *)mu.contents : NULL,
                (const float *)dl.contents,
                gm ? (const float *)gm.contents : NULL,
                desc->n_options ? (const bm_fin_var_option *)op.contents : NULL,
                pn ? (float *)pn.contents : NULL, (float *)sm.contents, params);
            if (st == BM_OK && info) {
                info->gpu_ns = 0.0;
                info->bytes_in = bytes_in;
                info->bytes_out = bytes_out;
            }
            return st;
        }

        var_aux_layout L_full;
        if (!compute_var_aux_layout(desc->n_scen, desc->n_assets,
                                    desc->n_options, &L_full)) {
            return BM_ERR_RANGE;
        }

        pthread_mutex_lock(&ctx->lock);
        BmFinScratch *sc = ctx->sync_scratch;
        if (!ensure_priv(sc, ctx->dev, FIN_SC_LSM_AUX, L_full.total_bytes)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        double gpu_ns = 0.0;
        bm_status rc = BM_OK;

        if (eff == BM_FIN_HETERO) {
            const uint64_t key =
                mix_key(desc->n_scen, desc->n_assets, desc->n_options, 5u);
            const double frac = hetero_choose_frac(
                ctx, FIN_OP_VAR, key, (double)desc->n_scen, 0.78);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                rc = bm_cpu_fin_portfolio_var_f32(
                    desc, (const float *)ch.contents,
                    mu ? (const float *)mu.contents : NULL,
                    (const float *)dl.contents,
                    gm ? (const float *)gm.contents : NULL,
                    desc->n_options ? (const bm_fin_var_option *)op.contents
                                    : NULL,
                    pn ? (float *)pn.contents : NULL, (float *)sm.contents,
                    params);
                if (rc == BM_OK && info) {
                    info->gpu_ns = 0.0;
                    info->bytes_in = bytes_in;
                    info->bytes_out = bytes_out;
                }
                return rc;
            }
            fin_split split =
                plan_1d_split(desc->n_scen, sizeof(float), 1u, frac);
            if (split.can_split) {
                var_aux_layout L_g;
                if (!compute_var_aux_layout(split.g1 - split.g0, desc->n_assets,
                                            desc->n_options, &L_g)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_RANGE;
                }
                const size_t sh_hist_b = 2048u * sizeof(uint32_t);
                const size_t sh_sums_b =
                    (size_t)L_g.n_tg_scen * 2u * 2u * sizeof(float);
                if (!ensure_priv(sc, ctx->dev, FIN_SC_LSM_AUX,
                                 L_g.total_bytes > L_full.total_bytes
                                     ? L_g.total_bytes
                                     : L_full.total_bytes) ||
                    !ensure_shared(sc, ctx->dev, FIN_SH_VAR_HIST, sh_hist_b) ||
                    !ensure_shared(sc, ctx->dev, FIN_SH_VAR_SUMS, sh_sums_b) ||
                    (pn == nil &&
                     !ensure_shared(sc, ctx->dev, FIN_SH_VAR_PNL, pn_b))) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLBuffer> pnl_use =
                    pn != nil ? pn : sc->_shared[FIN_SH_VAR_PNL];
                id<MTLBuffer> sh_hist = sc->_shared[FIN_SH_VAR_HIST];
                id<MTLBuffer> sh_sums = sc->_shared[FIN_SH_VAR_SUMS];

                const int cal_wait =
                    want_hetero_cal_wait(ctx, FIN_OP_VAR, key) ||
                    (info != NULL);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                rc = encode_var_scen_range(
                    ctx->cache, cb, desc, &L_g, split.g0, split.g1, ch, 0u, mu,
                    0u, dl, 0u, gm, 0u, desc->n_options ? op : nil, 0u,
                    pnl_use, 0u, sc->_priv[FIN_SC_LSM_AUX], sh_hist, 0u,
                    sh_sums, 0u, 0, nil, 0u);
                if (rc != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return rc;
                }
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                uint64_t t_up = host_uptime_ns();
                uint64_t t_c0 = bm_cpu_now_ns();
                [cb commit];

                uint32_t cpu_hist[2048];
                double cpu_sum = 0.0, cpu_sq = 0.0;
                bm_status cpu_rc = bm_cpu_fin_portfolio_var_scen_range_f32(
                    desc, split.c0, split.c1, (const float *)ch.contents,
                    mu ? (const float *)mu.contents : NULL,
                    (const float *)dl.contents,
                    gm ? (const float *)gm.contents : NULL,
                    desc->n_options ? (const bm_fin_var_option *)op.contents
                                    : NULL,
                    (float *)pnl_use.contents, cpu_hist, &cpu_sum, &cpu_sq,
                    req);
                uint64_t cpu_dur = bm_cpu_now_ns() - t_c0;

                uint64_t gpu_wall = 0ull;
                int gpu_early = 0;
                rc = wait_hetero_cb_locked(ctx, cb, sig, cal_wait, t_c0,
                                           &gpu_wall, &gpu_early,
                                           info ? &gpu_ns : NULL);
                if (rc == BM_OK) {
                    rc = cpu_rc;
                }
                if (rc == BM_OK) {
                    hetero_record(ctx, FIN_OP_VAR, key,
                                  (double)(split.g1 - split.g0),
                                  (double)(split.c1 - split.c0), t_up, cb,
                                  cpu_dur, gpu_wall, cal_wait, gpu_early);
                    const uint32_t *gh = (const uint32_t *)sh_hist.contents;
                    const float *gs = (const float *)sh_sums.contents;
                    double tot_sum = cpu_sum;
                    for (uint32_t tg_i = 0u; tg_i < L_g.n_tg_scen; tg_i++) {
                        // tg_sums[tg_i * 2 + 0] is float2(hi, lo)
                        tot_sum += (double)gs[tg_i * 4u + 0u] +
                                   (double)gs[tg_i * 4u + 1u];
                    }
                    for (uint32_t b = 0u; b < 2048u; b++) {
                        cpu_hist[b] += gh[b];
                    }
                    rc = bm_cpu_fin_portfolio_var_finalize_f32(
                        desc->n_scen, desc->alpha,
                        (const float *)pnl_use.contents, cpu_hist, tot_sum,
                        (float *)sm.contents, req);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (rc == BM_OK && info) {
                    info->gpu_ns = gpu_ns;
                    info->bytes_in = bytes_in;
                    info->bytes_out = bytes_out;
                }
                return rc;
            }
        }

        // Pure GPU path (handles MTLStorageModePrivate cleanly, including N=2, M=1)
        if (pn == nil && !ensure_priv(sc, ctx->dev, FIN_SC_VAR_PNL, pn_b)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLBuffer> pnl_use = pn != nil ? pn : sc->_priv[FIN_SC_VAR_PNL];
        id<MTLBuffer> aux_b = sc->_priv[FIN_SC_LSM_AUX];
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        rc = encode_var_scen_range(
            ctx->cache, cb, desc, &L_full, 0u, desc->n_scen, ch, 0u, mu, 0u,
            dl, 0u, gm, 0u, desc->n_options ? op : nil, 0u, pnl_use, 0u, aux_b,
            aux_b, L_full.off_hist11, aux_b, L_full.off_sums, 1, sm, 0u);
        if (rc == BM_OK) {
            rc = commit_and_wait_locked(ctx, cb, info != NULL,
                                        info ? &gpu_ns : NULL);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (rc == BM_OK && info) {
            info->gpu_ns = gpu_ns;
            info->bytes_in = bytes_in;
            info->bytes_out = bytes_out;
        }
        return rc;
    }
}
