// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/ode.h>
#include <baremetal/timing.h>

// Hidden CPU range-slice workers from src/cpu_ode.c for BM_ODE_HETERO.
__attribute__((visibility("hidden"))) bm_status bm_cpu_ode_rk45_range(
    const float *y0, const float *sys_params, const float *mlp_weights,
    float *y1_out, uint32_t *steps_out, uint32_t *rejects_out,
    uint32_t *status_out, const bm_ode_rk45_params *params, uint32_t b_start,
    uint32_t b_end, uint64_t *steps_sum_out, uint64_t *rejects_sum_out,
    uint32_t *conv_sum_out, uint32_t *max_sum_out);

__attribute__((visibility("hidden"))) bm_status bm_cpu_ode_stiff_range(
    const float *y0, const float *sys_params, float *y1_out,
    uint32_t *steps_out, uint32_t *rejects_out, uint32_t *status_out,
    const bm_ode_stiff_params *params, uint32_t b_start, uint32_t b_end,
    uint64_t *steps_sum_out, uint64_t *rejects_sum_out, uint32_t *conv_sum_out,
    uint32_t *max_sum_out);

__attribute__((visibility("hidden"))) bm_status bm_cpu_ode_adjoint_range(
    const float *z0, const float *target, const float *weights, float *z1_out,
    float *dz0_out, double *dweights_sum_f64, double *loss_sum_f64,
    const bm_ode_adjoint_params *params, uint32_t b_start, uint32_t b_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_ode_sde_range(
    const float *x0, const float *sys_params, float *x_out,
    double *sum_dx_f64, double *sum_dxdx_f64, const bm_ode_sde_params *params,
    uint32_t p_start, uint32_t p_end);

#define ODE_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define ODE_HETERO_CAL_CALLS 4u
#define ODE_HETERO_RATE_WEIGHT 0.5
#define ODE_HETERO_SNAP_RATIO 1.15
#define ODE_HETERO_OH_CAP_NS 80000ull
#define ODE_HETERO_HYSTERESIS 0.02
#define ODE_HETERO_MIN_FRAC 0.08
#define ODE_HETERO_MAX_FRAC 0.96
#define ODE_AUTO_GPU_MIN_BATCH 128u
#define ODE_MAX_STATE_VAL 1.0e12f
#define ODE_MAX_PARAM_VAL 1.0e9f

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_ode_mode m)
{
    return m >= BM_ODE_AUTO && m <= BM_ODE_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int mul_ov_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need,
                              size_t align)
{
    if (buf == nil || (off % align) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) return 0;
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static inline int bufs_partial_overlap(id<MTLBuffer> a, size_t a_off,
                                       id<MTLBuffer> b, size_t b_off,
                                       size_t len)
{
    if (a == nil || b == nil || len == 0u) return 0;
    if (a == b && a_off == b_off) return 0;
    return bufs_overlap(a, a_off, len, b, b_off, len);
}

static inline int check_tg_fit(id<MTLComputePipelineState> pso, uint32_t tg)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= tg;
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

static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    uint64_t g = gcd_u64(stride_bytes & 127ull, 128ull);
    return g > 0ull ? (128ull / g) : 128ull;
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) return a > b ? a : b;
    return (a / gcd_u64(a, b)) * b;
}

static inline uint64_t shape_key_ode(uint32_t a, uint32_t b, uint32_t c,
                                     uint32_t d)
{
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)c * 0x94D049BB133111EBull;
    h ^= (uint64_t)d * 0xD6E8FEB86659FD93ull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

// ---------------------------------------------------------------------------
// Host / MSL Layout-Matched Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_ode_rk45_p {
    uint32_t b_start;
    uint32_t b_count;
    uint32_t dim;
    uint32_t method;
    uint32_t system;
    uint32_t mlp_hidden;
    uint32_t max_steps;
    uint32_t shared_p;
    uint32_t has_steps;
    uint32_t has_rej;
    uint32_t has_stat;
    uint32_t pad0;
    float t0;
    float t1;
    float h_init;
    float h_min;
    float h_max;
    float rtol;
    float atol;
    float pad1;
} gpu_ode_rk45_p;

typedef struct gpu_ode_stiff_p {
    uint32_t b_start;
    uint32_t b_count;
    uint32_t dim;
    uint32_t method;
    uint32_t system;
    uint32_t max_steps;
    uint32_t newton_iters;
    uint32_t use_fd;
    uint32_t shared_p;
    uint32_t has_steps;
    uint32_t has_rej;
    uint32_t has_stat;
    float t0;
    float t1;
    float h_init;
    float h_min;
    float h_max;
    float rtol;
    float atol;
    float pad0;
} gpu_ode_stiff_p;

typedef struct gpu_ode_adj_p {
    uint32_t b_start;
    uint32_t b_count;
    uint32_t total_batch;
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t n_steps;
    uint32_t scheme;
    uint32_t has_dz0;
    uint32_t n_tgs;
    uint32_t n_params;
    uint32_t has_loss;
    uint32_t has_sum;
    float t0;
    float t1;
    float dt;
    float pad0;
} gpu_ode_adj_p;

typedef struct gpu_ode_sde_p {
    uint32_t p_start;
    uint32_t p_count;
    uint32_t total_paths;
    uint32_t dim;
    uint32_t n_steps;
    uint32_t scheme;
    uint32_t system;
    uint32_t anti;
    uint32_t has_xout;
    uint32_t has_cov;
    uint32_t has_sum;
    uint32_t n_tgs;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t write_stats; // 1 = write mean/cov/summary, 0 = write partial float2
    uint32_t pad0;
    float t0;
    float t1;
    float dt;
    float sdt;
} gpu_ode_sde_p;

typedef struct gpu_ode_sum_p {
    uint32_t mode; // 0 = rk45/stiff counters
    uint32_t b_count;
    uint32_t pad0;
    uint32_t pad1;
} gpu_ode_sum_p;

// ---------------------------------------------------------------------------
// Runtime-Compiled MSL Source (MTLMathModeSafe, Zero Apple Compute Deps)
// ---------------------------------------------------------------------------

static NSString *ode_metal_source_part1(void)
{
    return @
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "#define ODE_MAX_STATE_VAL 1.0e12f\n"
        "#define ODE_MAX_PARAM_VAL 1.0e9f\n"
        "#define ODE_MIN_PIVOT     1.0e-12f\n"
        "#define ODE_MIN_R2        1.0e-18f\n"
        "#define ODE_STAT_OK       0u\n"
        "#define ODE_STAT_MAX      1u\n"
        "#define ODE_STAT_UFLOW    2u\n"
        "#define ODE_STAT_NF       3u\n"
        "#define ODE_STAT_SING     4u\n"
        "\n"
        "struct Rk45P {\n"
        "    uint b_start; uint b_count; uint dim; uint method;\n"
        "    uint system; uint mlp_hidden; uint max_steps; uint shared_p;\n"
        "    uint has_steps; uint has_rej; uint has_stat; uint pad0;\n"
        "    float t0; float t1; float h_init; float h_min;\n"
        "    float h_max; float rtol; float atol; float pad1;\n"
        "};\n"
        "struct StiffP {\n"
        "    uint b_start; uint b_count; uint dim; uint method;\n"
        "    uint system; uint max_steps; uint newton_iters; uint use_fd;\n"
        "    uint shared_p; uint has_steps; uint has_rej; uint has_stat;\n"
        "    float t0; float t1; float h_init; float h_min;\n"
        "    float h_max; float rtol; float atol; float pad0;\n"
        "};\n"
        "struct AdjP {\n"
        "    uint b_start; uint b_count; uint total_batch; uint dim;\n"
        "    uint hidden_dim; uint n_steps; uint scheme; uint has_dz0;\n"
        "    uint n_tgs; uint n_params; uint has_loss; uint has_sum;\n"
        "    float t0; float t1; float dt; float pad0;\n"
        "};\n"
        "struct SdeP {\n"
        "    uint p_start; uint p_count; uint total_paths; uint dim;\n"
        "    uint n_steps; uint scheme; uint system; uint anti;\n"
        "    uint has_xout; uint has_cov; uint has_sum; uint n_tgs;\n"
        "    uint seed_lo; uint seed_hi; uint write_stats; uint pad0;\n"
        "    float t0; float t1; float dt; float sdt;\n"
        "};\n"
        "struct SumP {\n"
        "    uint mode; uint b_count; uint pad0; uint pad1;\n"
        "};\n"
        "\n"
        "// ---- 48-bit Knuth TwoSum & Exact u32 Conversion ----\n"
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
        "static inline float2 simd_two_sum(float2 v) {\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float oh = simd_shuffle_down(v.x, off);\n"
        "        float ol = simd_shuffle_down(v.y, off);\n"
        "        v = df_two_sum(v, float2(oh, ol));\n"
        "    }\n"
        "    return v;\n"
        "}\n"
        "\n"
        "// ---- Baremetal <= 1 ULP Math (Bit-Identical with CPU) ----\n"
        "static inline float ode_exp_norm(float x) {\n"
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
        "static inline float ode_exp(float x) {\n"
        "    uint xi = as_type<uint>(x);\n"
        "    uint ax = xi & 0x7fffffffu;\n"
        "    if (ax < 0x42ad47aeu) return ode_exp_norm(x);\n"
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
        "static inline float ode_log(float x) {\n"
        "    uint xi = as_type<uint>(x);\n"
        "    uint tmp = xi - 0x3f3504f3u;\n"
        "    int e = as_type<int>(tmp) >> 23;\n"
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
        "    return fma(ef, 0.693145751953125f, r + lo);\n"
        "}\n"
        "static inline float ode_pow_pos(float base, float exp_p) {\n"
        "    return ode_exp(exp_p * ode_log(base));\n"
        "}\n"
        "static inline float ode_tanh(float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax > 9.0f) return x > 0.0f ? 1.0f : -1.0f;\n"
        "    if (ax < 1.0e-4f) return x - (x * x * x) * (1.0f / 3.0f);\n"
        "    float e2 = ode_exp_norm(-2.0f * ax);\n"
        "    float t = (1.0f - e2) / (1.0f + e2);\n"
        "    return x < 0.0f ? -t : t;\n"
        "}\n"
        "static inline void ode_sincospi2(float u, thread float &sn, thread float &cs) {\n"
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
        "static inline float4 ode_philox_normals4(uint c0, uint c1, uint tag, uint k0, uint k1) {\n"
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
        "    float r0 = precise::sqrt(-2.0f * ode_log(u0));\n"
        "    float r1 = precise::sqrt(-2.0f * ode_log(u2));\n"
        "    float s0, cs0, s1, cs1;\n"
        "    ode_sincospi2(u1, s0, cs0);\n"
        "    ode_sincospi2(u3, s1, cs1);\n"
        "    return float4(r0 * cs0, r0 * s0, r1 * cs1, r1 * s1);\n"
        "}\n"
        "static inline void record_err(device atomic_uint *err_buf, uint code) {\n"
        "    if (code == 0u) return;\n"
        "    uint cur = atomic_load_explicit(err_buf, memory_order_relaxed);\n"
        "    for (;;) {\n"
        "        uint nxt = (cur == 1u || code == 1u) ? 1u : 2u;\n"
        "        if (nxt == cur) return;\n"
        "        if (atomic_compare_exchange_weak_explicit(err_buf, &cur, nxt,\n"
        "                memory_order_relaxed, memory_order_relaxed)) return;\n"
        "    }\n"
        "}\n"
        "kernel void ode_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                         constant uint &count [[buffer(1)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < count) buf[gid] = 0u;\n"
        "}\n"
        "kernel void ode_finalize_summary_f32(\n"
        "    device const uint *err_buf [[buffer(0)]],\n"
        "    device const uint *cnt_buf [[buffer(1)]],\n"
        "    device float *sum_out [[buffer(2)]],\n"
        "    constant SumP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u) return;\n"
        "    uint ec = err_buf[0];\n"
        "    float2 s_acc = df_from_u32(cnt_buf[0]);\n"
        "    float2 s_rej = df_from_u32(cnt_buf[1]);\n"
        "    float2 s_cnv = df_from_u32(cnt_buf[2]);\n"
        "    sum_out[0] = s_acc.x;\n"
        "    sum_out[1] = s_rej.x;\n"
        "    sum_out[2] = s_cnv.x;\n"
        "    sum_out[3] = (ec == 1u) ? 1.0f : ((ec == 2u) ? 2.0f : 0.0f);\n"
        "}\n"
        "\n"
        "// ---- Pillar 1: Adaptive Explicit DOPRI5 / Tsit5 Kernels ----\n"
        "constant float DP_C[7] = {0.0f, 0.2f, 0.3f, 0.8f, 8.0f/9.0f, 1.0f, 1.0f};\n"
        "constant float DP_A[7][6] = {\n"
        "    {0,0,0,0,0,0},\n"
        "    {1.0f/5.0f,0,0,0,0,0},\n"
        "    {3.0f/40.0f, 9.0f/40.0f,0,0,0,0},\n"
        "    {44.0f/45.0f, -56.0f/15.0f, 32.0f/9.0f,0,0,0},\n"
        "    {19372.0f/6561.0f, -25360.0f/2187.0f, 64448.0f/6561.0f, -212.0f/729.0f,0,0},\n"
        "    {9017.0f/3168.0f, -355.0f/33.0f, 46732.0f/5247.0f, 49.0f/176.0f, -5103.0f/18656.0f,0},\n"
        "    {35.0f/384.0f, 0.0f, 500.0f/1113.0f, 125.0f/192.0f, -2187.0f/6784.0f, 11.0f/84.0f}\n"
        "};\n"
        "constant float DP_E[7] = {71.0f/57600.0f, 0.0f, -71.0f/16695.0f, 71.0f/1920.0f,\n"
        "                          -17253.0f/339200.0f, 22.0f/525.0f, -1.0f/40.0f};\n"
        "constant float TS_C[7] = {0.0f, 0.161f, 0.327f, 0.9f, 0.9800255409045097f, 1.0f, 1.0f};\n"
        "constant float TS_A[7][6] = {\n"
        "    {0,0,0,0,0,0},\n"
        "    {0.161f,0,0,0,0,0},\n"
        "    {-0.008480655492356989f, 0.335480655492357f,0,0,0,0},\n"
        "    {2.8971530571054935f, -6.359448489975075f, 4.3622954328695815f,0,0,0},\n"
        "    {5.325864828439257f, -11.748883564062828f, 7.4955393428898365f, -0.09249506636175525f,0,0},\n"
        "    {5.86145544294642f, -12.92096931784711f, 8.159367898576159f, -0.071584973281401f, -0.028269050394068383f,0},\n"
        "    {0.09646076681806523f, 0.01f, 0.4798896504144996f, 1.379008574103742f, -3.290069515436081f, 2.324710524099774f}\n"
        "};\n"
        "constant float TS_E[7] = {0.001780011052226f, 0.000816434459657f, -0.007880878010262f,\n"
        "                          0.144711007173263f, -0.582357165452555f, 0.458082105929187f, -1.0f/66.0f};\n"
        "\n"
        "static inline float choose_h0(float t0, float t1, float hi, float hmin, float hmax) {\n"
        "    float sp = fabs(t1 - t0);\n"
        "    float h = (hi > 0.0f) ? hi : (0.01f * sp);\n"
        "    return clamp(h, hmin, min(hmax, sp));\n"
        "}\n"
        "static inline uint check_rk45_sys_p(uint sys, float4 p) {\n"
        "    if (sys == 5u) return 0u;\n"
        "    if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z) || !isfinite(p.w)) return 1u;\n"
        "    if (fabs(p.x) > ODE_MAX_PARAM_VAL || fabs(p.y) > ODE_MAX_PARAM_VAL ||\n"
        "        fabs(p.z) > ODE_MAX_PARAM_VAL || fabs(p.w) > ODE_MAX_PARAM_VAL) return 2u;\n"
        "    if (sys == 0u && (p.x < 0.0f || p.y < 0.0f || p.z < 0.0f || p.w < 0.0f)) return 2u;\n"
        "    if (sys == 1u && (p.x <= 0.0f || p.y < 0.0f || p.z < 0.0f || p.w < 0.0f)) return 2u;\n"
        "    if (sys == 2u && (p.x < 0.0f || p.z < 0.0f)) return 2u;\n"
        "    if (sys == 3u && (p.z < 1.0e-6f || !isfinite(1.0f / p.z))) return 2u;\n"
        "    if (sys == 4u && (p.x < 0.0f || p.y < 0.0f || p.z < 0.0f || p.w < 0.0f)) return 2u;\n"
        "    return 0u;\n"
        "}\n"
        "static inline uint eval_kepler4(float4 y, float4 p, thread float4 &dy) {\n"
        "    float r2 = fma(y.x, y.x, fma(y.y, y.y, p.y * p.y));\n"
        "    if (!isfinite(r2)) return 1u;\n"
        "    if (r2 < ODE_MIN_R2) return 2u;\n"
        "    float inv_r = 1.0f / precise::sqrt(r2);\n"
        "    float inv_r2 = inv_r * inv_r;\n"
        "    float fac = -p.x * inv_r2 * inv_r;\n"
        "    if (p.z != 0.0f) fac *= fma(1.5f * p.z, inv_r2, 1.0f);\n"
        "    dy = float4(y.z, y.w, fma(fac, y.x, -p.w * y.z), fma(fac, y.y, -p.w * y.w));\n"
        "    return 0u;\n"
        "}\n"
        "kernel void ode_rk45_kepler4_f32(\n"
        "    device const float *y0_buf [[buffer(0)]],\n"
        "    device const float *sp_buf [[buffer(1)]],\n"
        "    device float *y1_buf [[buffer(2)]],\n"
        "    device uint *steps_buf [[buffer(3)]],\n"
        "    device uint *rej_buf [[buffer(4)]],\n"
        "    device uint *stat_buf [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]],\n"
        "    device atomic_uint *cnt_buf [[buffer(7)]],\n"
        "    constant Rk45P &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint n_acc = 0u, n_rej = 0u, stat = ODE_STAT_NF;\n"
        "    bool active = (gid < P.b_count);\n"
        "    if (active) {\n"
        "        uint b = P.b_start + gid;\n"
        "        uint sp_i = P.shared_p ? 0u : (b * 4u);\n"
        "        float4 p = float4(sp_buf[sp_i], sp_buf[sp_i+1u], sp_buf[sp_i+2u], sp_buf[sp_i+3u]);\n"
        "        ulong yo = ulong(b) * 4ul;\n"
        "        float4 y = float4(y0_buf[yo], y0_buf[yo+1ul], y0_buf[yo+2ul], y0_buf[yo+3ul]);\n"
        "        uint init_bad = check_rk45_sys_p(1u, p);\n"
        "        if (init_bad == 0u && !all(isfinite(y))) init_bad = 1u;\n"
        "        if (init_bad == 0u && any(fabs(y) > ODE_MAX_STATE_VAL)) init_bad = 2u;\n"
        "        float4 k0 = float4(0.0f), k1, k2, k3, k4, k5, k6;\n"
        "        if (init_bad == 0u) {\n"
        "            uint rc = eval_kepler4(y, p, k0);\n"
        "            if (rc != 0u || !all(isfinite(k0))) init_bad = (rc == 2u) ? 2u : 1u;\n"
        "        }\n"
        "        if (init_bad != 0u) {\n"
        "            record_err(err_buf, init_bad);\n"
        "            stat = (init_bad == 1u) ? ODE_STAT_NF : ODE_STAT_SING;\n"
        "            if (P.has_steps) steps_buf[b] = 0u;\n"
        "            if (P.has_rej) rej_buf[b] = 0u;\n"
        "            if (P.has_stat) stat_buf[b] = stat;\n"
        "        } else {\n"
        "            float dir = (P.t1 >= P.t0) ? 1.0f : -1.0f;\n"
        "            float t = P.t0;\n"
        "            float h = choose_h0(P.t0, P.t1, P.h_init, P.h_min, P.h_max);\n"
        "            float err_prev = 1.0e-4f;\n"
        "            bool prev_rej = false;\n"
        "            stat = ODE_STAT_OK;\n"
        "            const bool tsit = (P.method == 1u);\n"
        "            while (dir * (P.t1 - t) > 0.0f) {\n"
        "                if (n_acc + n_rej >= P.max_steps) { stat = ODE_STAT_MAX; break; }\n"
        "                float rem = dir * (P.t1 - t);\n"
        "                bool last = (h >= rem);\n"
        "                float hs = last ? rem : h;\n"
        "                float dh = dir * hs;\n"
        "                uint bad = 0u;\n"
        "                float4 yt;\n"
        "                if (!tsit) {\n"
        "                    yt = y + dh * (DP_A[1][0] * k0);\n"
        "                    bad = eval_kepler4(yt, p, k1);\n"
        "                    if (bad == 0u) { yt = y + dh * (DP_A[2][0]*k0 + DP_A[2][1]*k1); bad = eval_kepler4(yt, p, k2); }\n"
        "                    if (bad == 0u) { yt = y + dh * (DP_A[3][0]*k0 + DP_A[3][1]*k1 + DP_A[3][2]*k2); bad = eval_kepler4(yt, p, k3); }\n"
        "                    if (bad == 0u) { yt = y + dh * (DP_A[4][0]*k0 + DP_A[4][1]*k1 + DP_A[4][2]*k2 + DP_A[4][3]*k3); bad = eval_kepler4(yt, p, k4); }\n"
        "                    if (bad == 0u) { yt = y + dh * (DP_A[5][0]*k0 + DP_A[5][1]*k1 + DP_A[5][2]*k2 + DP_A[5][3]*k3 + DP_A[5][4]*k4); bad = eval_kepler4(yt, p, k5); }\n"
        "                    if (bad == 0u) { yt = y + dh * (DP_A[6][0]*k0 + DP_A[6][2]*k2 + DP_A[6][3]*k3 + DP_A[6][4]*k4 + DP_A[6][5]*k5); bad = eval_kepler4(yt, p, k6); }\n"
        "                } else {\n"
        "                    yt = y + dh * (TS_A[1][0] * k0);\n"
        "                    bad = eval_kepler4(yt, p, k1);\n"
        "                    if (bad == 0u) { yt = y + dh * (TS_A[2][0]*k0 + TS_A[2][1]*k1); bad = eval_kepler4(yt, p, k2); }\n"
        "                    if (bad == 0u) { yt = y + dh * (TS_A[3][0]*k0 + TS_A[3][1]*k1 + TS_A[3][2]*k2); bad = eval_kepler4(yt, p, k3); }\n"
        "                    if (bad == 0u) { yt = y + dh * (TS_A[4][0]*k0 + TS_A[4][1]*k1 + TS_A[4][2]*k2 + TS_A[4][3]*k3); bad = eval_kepler4(yt, p, k4); }\n"
        "                    if (bad == 0u) { yt = y + dh * (TS_A[5][0]*k0 + TS_A[5][1]*k1 + TS_A[5][2]*k2 + TS_A[5][3]*k3 + TS_A[5][4]*k4); bad = eval_kepler4(yt, p, k5); }\n"
        "                    if (bad == 0u) { yt = y + dh * (TS_A[6][0]*k0 + TS_A[6][1]*k1 + TS_A[6][2]*k2 + TS_A[6][3]*k3 + TS_A[6][4]*k4 + TS_A[6][5]*k5); bad = eval_kepler4(yt, p, k6); }\n"
        "                }\n"
        "                if (bad == 0u && (!all(isfinite(yt)) || !all(isfinite(k6)))) bad = 1u;\n"
        "                if (bad == 0u && any(fabs(yt) > ODE_MAX_STATE_VAL)) bad = 2u;\n"
        "                if (bad == 1u) { stat = ODE_STAT_NF; record_err(err_buf, 1u); break; }\n"
        "                if (bad == 2u) {\n"
        "                    n_rej++; float hn = hs * 0.25f;\n"
        "                    if (hn < P.h_min) { stat = ODE_STAT_SING; record_err(err_buf, 2u); break; }\n"
        "                    h = hn; prev_rej = true; continue;\n"
        "                }\n"
        "                float4 ev = (!tsit)\n"
        "                    ? (dh * (DP_E[0]*k0 + DP_E[2]*k2 + DP_E[3]*k3 + DP_E[4]*k4 + DP_E[5]*k5 + DP_E[6]*k6))\n"
        "                    : (dh * (TS_E[0]*k0 + TS_E[1]*k1 + TS_E[2]*k2 + TS_E[3]*k3 + TS_E[4]*k4 + TS_E[5]*k5 + TS_E[6]*k6));\n"
        "                float4 sc = fma(P.rtol, max(fabs(y), fabs(yt)), P.atol);\n"
        "                float4 rr = ev / sc;\n"
        "                float err2 = dot(rr, rr);\n"
        "                if (!isfinite(err2)) { stat = ODE_STAT_NF; record_err(err_buf, 1u); break; }\n"
        "                float err = precise::sqrt(err2 * 0.25f);\n"
        "                if (err <= 1.0f) {\n"
        "                    t = last ? P.t1 : (t + dh);\n"
        "                    y = yt; k0 = k6; n_acc++;\n"
        "                    if (last) break;\n"
        "                    float em = max(err, 1.0e-4f);\n"
        "                    float fac = clamp(0.9f * ode_pow_pos(em, -0.14f) * ode_pow_pos(err_prev, 0.08f), 0.2f, 5.0f);\n"
        "                    if (prev_rej && fac > 1.0f) fac = 1.0f;\n"
        "                    h = clamp(hs * fac, P.h_min, P.h_max);\n"
        "                    err_prev = em; prev_rej = false;\n"
        "                } else {\n"
        "                    n_rej++;\n"
        "                    float fac = clamp(0.9f * ode_pow_pos(err, -0.2f), 0.2f, 0.9f);\n"
        "                    float hn = hs * fac;\n"
        "                    if (hn < P.h_min && rem > P.h_min) { stat = ODE_STAT_UFLOW; record_err(err_buf, 2u); break; }\n"
        "                    h = max(hn, P.h_min); prev_rej = true;\n"
        "                }\n"
        "            }\n"
        "            y1_buf[yo] = y.x; y1_buf[yo+1ul] = y.y; y1_buf[yo+2ul] = y.z; y1_buf[yo+3ul] = y.w;\n"
        "            if (P.has_steps) steps_buf[b] = n_acc;\n"
        "            if (P.has_rej) rej_buf[b] = n_rej;\n"
        "            if (P.has_stat) stat_buf[b] = stat;\n"
        "        }\n"
        "    }\n"
        "    uint sa = simd_sum(active ? n_acc : 0u), sr = simd_sum(active ? n_rej : 0u);\n"
        "    uint sc_ok = simd_sum((active && stat == ODE_STAT_OK) ? 1u : 0u);\n"
        "    uint sc_mx = simd_sum((active && stat == ODE_STAT_MAX) ? 1u : 0u);\n"
        "    if (simd_is_first()) {\n"
        "        atomic_fetch_add_explicit(&cnt_buf[0], sa, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(&cnt_buf[1], sr, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(&cnt_buf[2], sc_ok, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(&cnt_buf[3], sc_mx, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "static inline float3 eval_lorenz3(float3 y, float4 p) {\n"
        "    return float3(p.x * (y.y - y.x), fma(y.x, p.y - y.z, -y.y),\n"
        "                  fma(y.x, y.y, fma(-p.z, y.z, p.w)));\n"
        "}\n"
        "kernel void ode_rk45_lorenz3_f32(\n"
        "    device const float *y0_buf [[buffer(0)]],\n"
        "    device const float *sp_buf [[buffer(1)]],\n"
        "    device float *y1_buf [[buffer(2)]],\n"
        "    device uint *steps_buf [[buffer(3)]],\n"
        "    device uint *rej_buf [[buffer(4)]],\n"
        "    device uint *stat_buf [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]],\n"
        "    device atomic_uint *cnt_buf [[buffer(7)]],\n"
        "    constant Rk45P &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint n_acc = 0u, n_rej = 0u, stat = ODE_STAT_NF;\n"
        "    bool active = (gid < P.b_count);\n"
        "    if (active) {\n"
        "        uint b = P.b_start + gid;\n"
        "        uint sp_i = P.shared_p ? 0u : (b * 4u);\n"
        "        float4 p = float4(sp_buf[sp_i], sp_buf[sp_i+1u], sp_buf[sp_i+2u], sp_buf[sp_i+3u]);\n"
        "        ulong yo = ulong(b) * 3ul;\n"
        "        float3 y = float3(y0_buf[yo], y0_buf[yo+1ul], y0_buf[yo+2ul]);\n"
        "        uint init_bad = check_rk45_sys_p(2u, p);\n"
        "        if (init_bad == 0u && !all(isfinite(y))) init_bad = 1u;\n"
        "        if (init_bad == 0u && any(fabs(y) > ODE_MAX_STATE_VAL)) init_bad = 2u;\n"
        "        float3 k0 = eval_lorenz3(y, p), k1, k2, k3, k4, k5, k6;\n"
        "        if (init_bad == 0u && !all(isfinite(k0))) init_bad = 1u;\n"
        "        if (init_bad != 0u) {\n"
        "            record_err(err_buf, init_bad);\n"
        "            stat = (init_bad == 1u) ? ODE_STAT_NF : ODE_STAT_SING;\n"
        "            if (P.has_steps) steps_buf[b] = 0u;\n"
        "            if (P.has_rej) rej_buf[b] = 0u;\n"
        "            if (P.has_stat) stat_buf[b] = stat;\n"
        "        } else {\n"
        "            float dir = (P.t1 >= P.t0) ? 1.0f : -1.0f;\n"
        "            float t = P.t0;\n"
        "            float h = choose_h0(P.t0, P.t1, P.h_init, P.h_min, P.h_max);\n"
        "            float err_prev = 1.0e-4f;\n"
        "            bool prev_rej = false;\n"
        "            stat = ODE_STAT_OK;\n"
        "            const bool tsit = (P.method == 1u);\n"
        "            while (dir * (P.t1 - t) > 0.0f) {\n"
        "                if (n_acc + n_rej >= P.max_steps) { stat = ODE_STAT_MAX; break; }\n"
        "                float rem = dir * (P.t1 - t);\n"
        "                bool last = (h >= rem);\n"
        "                float hs = last ? rem : h;\n"
        "                float dh = dir * hs;\n"
        "                float3 yt;\n"
        "                if (!tsit) {\n"
        "                    yt = y + dh * (DP_A[1][0]*k0); k1 = eval_lorenz3(yt, p);\n"
        "                    yt = y + dh * (DP_A[2][0]*k0 + DP_A[2][1]*k1); k2 = eval_lorenz3(yt, p);\n"
        "                    yt = y + dh * (DP_A[3][0]*k0 + DP_A[3][1]*k1 + DP_A[3][2]*k2); k3 = eval_lorenz3(yt, p);\n"
        "                    yt = y + dh * (DP_A[4][0]*k0 + DP_A[4][1]*k1 + DP_A[4][2]*k2 + DP_A[4][3]*k3); k4 = eval_lorenz3(yt, p);\n"
        "                    yt = y + dh * (DP_A[5][0]*k0 + DP_A[5][1]*k1 + DP_A[5][2]*k2 + DP_A[5][3]*k3 + DP_A[5][4]*k4); k5 = eval_lorenz3(yt, p);\n"
        "                    yt = y + dh * (DP_A[6][0]*k0 + DP_A[6][2]*k2 + DP_A[6][3]*k3 + DP_A[6][4]*k4 + DP_A[6][5]*k5); k6 = eval_lorenz3(yt, p);\n"
        "                } else {\n"
        "                    yt = y + dh * (TS_A[1][0]*k0); k1 = eval_lorenz3(yt, p);\n"
        "                    yt = y + dh * (TS_A[2][0]*k0 + TS_A[2][1]*k1); k2 = eval_lorenz3(yt, p);\n"
        "                    yt = y + dh * (TS_A[3][0]*k0 + TS_A[3][1]*k1 + TS_A[3][2]*k2); k3 = eval_lorenz3(yt, p);\n"
        "                    yt = y + dh * (TS_A[4][0]*k0 + TS_A[4][1]*k1 + TS_A[4][2]*k2 + TS_A[4][3]*k3); k4 = eval_lorenz3(yt, p);\n"
        "                    yt = y + dh * (TS_A[5][0]*k0 + TS_A[5][1]*k1 + TS_A[5][2]*k2 + TS_A[5][3]*k3 + TS_A[5][4]*k4); k5 = eval_lorenz3(yt, p);\n"
        "                    yt = y + dh * (TS_A[6][0]*k0 + TS_A[6][1]*k1 + TS_A[6][2]*k2 + TS_A[6][3]*k3 + TS_A[6][4]*k4 + TS_A[6][5]*k5); k6 = eval_lorenz3(yt, p);\n"
        "                }\n"
        "                if (!all(isfinite(yt)) || !all(isfinite(k6))) { stat = ODE_STAT_NF; record_err(err_buf, 1u); break; }\n"
        "                if (any(fabs(yt) > ODE_MAX_STATE_VAL)) {\n"
        "                    n_rej++; float hn = hs * 0.25f;\n"
        "                    if (hn < P.h_min) { stat = ODE_STAT_SING; record_err(err_buf, 2u); break; }\n"
        "                    h = hn; prev_rej = true; continue;\n"
        "                }\n"
        "                float3 ev = (!tsit)\n"
        "                    ? (dh * (DP_E[0]*k0 + DP_E[2]*k2 + DP_E[3]*k3 + DP_E[4]*k4 + DP_E[5]*k5 + DP_E[6]*k6))\n"
        "                    : (dh * (TS_E[0]*k0 + TS_E[1]*k1 + TS_E[2]*k2 + TS_E[3]*k3 + TS_E[4]*k4 + TS_E[5]*k5 + TS_E[6]*k6));\n"
        "                float3 sc = fma(P.rtol, max(fabs(y), fabs(yt)), P.atol);\n"
        "                float3 rr = ev / sc;\n"
        "                float err2 = dot(rr, rr);\n"
        "                if (!isfinite(err2)) { stat = ODE_STAT_NF; record_err(err_buf, 1u); break; }\n"
        "                float err = precise::sqrt(err2 * (1.0f / 3.0f));\n"
        "                if (err <= 1.0f) {\n"
        "                    t = last ? P.t1 : (t + dh);\n"
        "                    y = yt; k0 = k6; n_acc++;\n"
        "                    if (last) break;\n"
        "                    float em = max(err, 1.0e-4f);\n"
        "                    float fac = clamp(0.9f * ode_pow_pos(em, -0.14f) * ode_pow_pos(err_prev, 0.08f), 0.2f, 5.0f);\n"
        "                    if (prev_rej && fac > 1.0f) fac = 1.0f;\n"
        "                    h = clamp(hs * fac, P.h_min, P.h_max);\n"
        "                    err_prev = em; prev_rej = false;\n"
        "                } else {\n"
        "                    n_rej++;\n"
        "                    float fac = clamp(0.9f * ode_pow_pos(err, -0.2f), 0.2f, 0.9f);\n"
        "                    float hn = hs * fac;\n"
        "                    if (hn < P.h_min && rem > P.h_min) { stat = ODE_STAT_UFLOW; record_err(err_buf, 2u); break; }\n"
        "                    h = max(hn, P.h_min); prev_rej = true;\n"
        "                }\n"
        "            }\n"
        "            y1_buf[yo] = y.x; y1_buf[yo+1ul] = y.y; y1_buf[yo+2ul] = y.z;\n"
        "            if (P.has_steps) steps_buf[b] = n_acc;\n"
        "            if (P.has_rej) rej_buf[b] = n_rej;\n"
        "            if (P.has_stat) stat_buf[b] = stat;\n"
        "        }\n"
        "    }\n"
        "    uint sa = simd_sum(active ? n_acc : 0u), sr = simd_sum(active ? n_rej : 0u);\n"
        "    uint sc_ok = simd_sum((active && stat == ODE_STAT_OK) ? 1u : 0u);\n"
        "    uint sc_mx = simd_sum((active && stat == ODE_STAT_MAX) ? 1u : 0u);\n"
        "    if (simd_is_first()) {\n"
        "        atomic_fetch_add_explicit(&cnt_buf[0], sa, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(&cnt_buf[1], sr, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(&cnt_buf[2], sc_ok, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(&cnt_buf[3], sc_mx, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "static inline uint eval_rk45_gen(uint sys, uint D, uint H, float t,\n"
        "                                 thread const float *y, float4 p,\n"
        "                                 device const float *w, thread float *dy) {\n"
        "    if (sys == 0u) {\n"
        "        uint m = D >> 1; float w2 = p.x*p.x, kc = p.y, d2 = 2.0f*p.z, dec = p.w;\n"
        "        for (uint j = 0u; j < m; j++) {\n"
        "            float q = y[2u*j], v = y[2u*j+1u], cpl = 0.0f;\n"
        "            if (kc != 0.0f && m > 1u) {\n"
        "                if (j > 0u) cpl += y[2u*(j-1u)] - q;\n"
        "                if (j + 1u < m) cpl += y[2u*(j+1u)] - q;\n"
        "            }\n"
        "            dy[2u*j] = v - dec * q;\n"
        "            dy[2u*j+1u] = fma(-w2, q, fma(-d2, v, kc * cpl));\n"
        "        }\n"
        "        return 0u;\n"
        "    } else if (sys == 1u) {\n"
        "        float eps2 = p.y * p.y;\n"
        "        if (D == 4u) {\n"
        "            float4 dv;\n"
        "            uint rc = eval_kepler4(float4(y[0],y[1],y[2],y[3]), p, dv);\n"
        "            dy[0]=dv.x; dy[1]=dv.y; dy[2]=dv.z; dy[3]=dv.w; return rc;\n"
        "        }\n"
        "        float x=y[0], yy=y[1], z=y[2], vx=y[3], vy=y[4], vz=y[5];\n"
        "        float r2 = x*x + yy*yy + z*z + eps2;\n"
        "        if (!isfinite(r2)) return 1u;\n"
        "        if (r2 < ODE_MIN_R2) return 2u;\n"
        "        float ir = 1.0f / precise::sqrt(r2), ir2 = ir*ir;\n"
        "        float fac = -p.x * ir2 * ir;\n"
        "        float jxy = 1.0f, jz = 1.0f;\n"
        "        if (p.z != 0.0f) {\n"
        "            float zr2 = (z*z) * ir2; float c = 1.5f * p.z * ir2;\n"
        "            jxy = 1.0f + c * (1.0f - 5.0f * zr2);\n"
        "            jz  = 1.0f + c * (3.0f - 5.0f * zr2);\n"
        "        }\n"
        "        dy[0]=vx; dy[1]=vy; dy[2]=vz;\n"
        "        dy[3]=fac*jxy*x - p.w*vx; dy[4]=fac*jxy*yy - p.w*vy; dy[5]=fac*jz*z - p.w*vz;\n"
        "        return 0u;\n"
        "    } else if (sys == 2u) {\n"
        "        float3 dv = eval_lorenz3(float3(y[0],y[1],y[2]), p);\n"
        "        dy[0]=dv.x; dy[1]=dv.y; dy[2]=dv.z; return 0u;\n"
        "    } else if (sys == 3u) {\n"
        "        float v = y[0], ww = y[1];\n"
        "        dy[0] = v - (v*v*v)*(1.0f/3.0f) - ww + p.w;\n"
        "        dy[1] = (v + p.x - p.y * ww) / p.z;\n"
        "        return 0u;\n"
        "    } else if (sys == 4u) {\n"
        "        float x = y[0], yy = y[1];\n"
        "        dy[0] = p.x * x - p.y * x * yy;\n"
        "        dy[1] = p.w * x * yy - p.z * yy;\n"
        "        return 0u;\n"
        "    } else {\n"
        "        device const float *w1 = w;\n"
        "        device const float *wt = w1 + ulong(H) * D;\n"
        "        device const float *b1 = wt + H;\n"
        "        device const float *w2 = b1 + H;\n"
        "        device const float *b2 = w2 + ulong(D) * H;\n"
        "        float ha[32];\n"
        "        for (uint j = 0u; j < H; j++) {\n"
        "            float acc = fma(wt[j], t, b1[j]);\n"
        "            device const float *row = w1 + ulong(j) * D;\n"
        "            for (uint c = 0u; c < D; c++) acc = fma(row[c], y[c], acc);\n"
        "            ha[j] = ode_tanh(acc);\n"
        "        }\n"
        "        for (uint i = 0u; i < D; i++) {\n"
        "            float acc = b2[i];\n"
        "            device const float *row = w2 + ulong(i) * H;\n"
        "            for (uint j = 0u; j < H; j++) acc = fma(row[j], ha[j], acc);\n"
        "            dy[i] = acc;\n"
        "        }\n"
        "        return 0u;\n"
        "    }\n"
        "}\n"
        "kernel void ode_rk45_gen_f32(\n"
        "    device const float *y0_buf [[buffer(0)]],\n"
        "    device const float *sp_buf [[buffer(1)]],\n"
        "    device const float *w_buf [[buffer(2)]],\n"
        "    device float *y1_buf [[buffer(3)]],\n"
        "    device uint *steps_buf [[buffer(4)]],\n"
        "    device uint *rej_buf [[buffer(5)]],\n"
        "    device uint *stat_buf [[buffer(6)]],\n"
        "    device atomic_uint *err_buf [[buffer(7)]],\n"
        "    device atomic_uint *cnt_buf [[buffer(8)]],\n"
        "    constant Rk45P &P [[buffer(9)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint n_acc = 0u, n_rej = 0u, stat = ODE_STAT_NF;\n"
        "    bool active = (gid < P.b_count);\n"
        "    if (active) {\n"
        "        uint b = P.b_start + gid;\n"
        "        uint D = P.dim;\n"
        "        float4 p = float4(0.0f);\n"
        "        uint init_bad = 0u;\n"
        "        if (P.system != 5u) {\n"
        "            uint sp_i = P.shared_p ? 0u : (b * 4u);\n"
        "            p = float4(sp_buf[sp_i], sp_buf[sp_i+1u], sp_buf[sp_i+2u], sp_buf[sp_i+3u]);\n"
        "            init_bad = check_rk45_sys_p(P.system, p);\n"
        "        } else {\n"
        "            uint nw = 2u * P.mlp_hidden * D + 2u * P.mlp_hidden + D;\n"
        "            for (uint i = 0u; i < nw; i++) {\n"
        "                float wi = w_buf[i];\n"
        "                if (!isfinite(wi)) { init_bad = 1u; break; }\n"
        "                if (fabs(wi) > ODE_MAX_PARAM_VAL) init_bad = 2u;\n"
        "            }\n"
        "        }\n"
        "        float y[32], yt[32], ynew[32], k[7][32];\n"
        "        ulong yo = ulong(b) * ulong(D);\n"
        "        if (init_bad == 0u) {\n"
        "            for (uint i = 0u; i < D; i++) {\n"
        "                y[i] = y0_buf[yo + i];\n"
        "                if (!isfinite(y[i])) { init_bad = 1u; break; }\n"
        "                if (fabs(y[i]) > ODE_MAX_STATE_VAL) init_bad = 2u;\n"
        "            }\n"
        "        }\n"
        "        if (init_bad == 0u) {\n"
        "            uint rc0 = eval_rk45_gen(P.system, D, P.mlp_hidden, P.t0, y, p, w_buf, k[0]);\n"
        "            if (rc0 != 0u) init_bad = rc0;\n"
        "            else {\n"
        "                for (uint i = 0u; i < D; i++) { if (!isfinite(k[0][i])) { init_bad = 1u; break; } }\n"
        "            }\n"
        "        }\n"
        "        if (init_bad != 0u) {\n"
        "            record_err(err_buf, init_bad);\n"
        "            stat = (init_bad == 1u) ? ODE_STAT_NF : ODE_STAT_SING;\n"
        "            if (P.has_steps) steps_buf[b] = 0u;\n"
        "            if (P.has_rej) rej_buf[b] = 0u;\n"
        "            if (P.has_stat) stat_buf[b] = stat;\n"
        "        } else {\n"
        "            float dir = (P.t1 >= P.t0) ? 1.0f : -1.0f;\n"
        "            float t = P.t0;\n"
        "            float h = choose_h0(P.t0, P.t1, P.h_init, P.h_min, P.h_max);\n"
        "            float err_prev = 1.0e-4f;\n"
        "            bool prev_rej = false;\n"
        "            stat = ODE_STAT_OK;\n"
        "            const bool tsit = (P.method == 1u);\n"
        "            const float inv_d = 1.0f / float(D);\n"
        "            while (dir * (P.t1 - t) > 0.0f) {\n"
        "                if (n_acc + n_rej >= P.max_steps) { stat = ODE_STAT_MAX; break; }\n"
        "                float rem = dir * (P.t1 - t);\n"
        "                bool last = (h >= rem);\n"
        "                float hs = last ? rem : h;\n"
        "                float dh = dir * hs;\n"
        "                uint bad = 0u;\n"
        "                for (uint s = 1u; s < 7u; s++) {\n"
        "                    for (uint i = 0u; i < D; i++) {\n"
        "                        float acc = 0.0f;\n"
        "                        for (uint j = 0u; j < s; j++) {\n"
        "                            float aij = tsit ? TS_A[s][j] : DP_A[s][j];\n"
        "                            if (aij != 0.0f) acc = fma(aij, k[j][i], acc);\n"
        "                        }\n"
        "                        yt[i] = fma(dh, acc, y[i]);\n"
        "                        if (!isfinite(yt[i])) { bad = 1u; break; }\n"
        "                        if (fabs(yt[i]) > ODE_MAX_STATE_VAL) bad = (bad == 1u) ? 1u : 2u;\n"
        "                    }\n"
        "                    if (bad != 0u) break;\n"
        "                    float cs = tsit ? TS_C[s] : DP_C[s];\n"
        "                    float ts = (s == 6u && last) ? P.t1 : fma(cs, dh, t);\n"
        "                    bad = eval_rk45_gen(P.system, D, P.mlp_hidden, ts, yt, p, w_buf, k[s]);\n"
        "                    if (bad != 0u) break;\n"
        "                    for (uint i = 0u; i < D; i++) { if (!isfinite(k[s][i])) { bad = 1u; break; } }\n"
        "                    if (bad != 0u) break;\n"
        "                    if (s == 6u) { for (uint i = 0u; i < D; i++) ynew[i] = yt[i]; }\n"
        "                }\n"
        "                if (bad == 1u) { stat = ODE_STAT_NF; record_err(err_buf, 1u); break; }\n"
        "                if (bad == 2u) {\n"
        "                    n_rej++; float hn = hs * 0.25f;\n"
        "                    if (hn < P.h_min) { stat = ODE_STAT_SING; record_err(err_buf, 2u); break; }\n"
        "                    h = hn; prev_rej = true; continue;\n"
        "                }\n"
        "                float err2 = 0.0f;\n"
        "                for (uint i = 0u; i < D; i++) {\n"
        "                    float ei = 0.0f;\n"
        "                    for (uint j = 0u; j < 7u; j++) {\n"
        "                        float ej = tsit ? TS_E[j] : DP_E[j];\n"
        "                        if (ej != 0.0f) ei = fma(ej, k[j][i], ei);\n"
        "                    }\n"
        "                    ei *= dh;\n"
        "                    float sc = fma(P.rtol, max(fabs(y[i]), fabs(ynew[i])), P.atol);\n"
        "                    float r = ei / sc;\n"
        "                    err2 = fma(r, r, err2);\n"
        "                }\n"
        "                if (!isfinite(err2)) { stat = ODE_STAT_NF; record_err(err_buf, 1u); break; }\n"
        "                float err = precise::sqrt(err2 * inv_d);\n"
        "                if (err <= 1.0f) {\n"
        "                    t = last ? P.t1 : (t + dh);\n"
        "                    for (uint i = 0u; i < D; i++) { y[i] = ynew[i]; k[0][i] = k[6][i]; }\n"
        "                    n_acc++;\n"
        "                    if (last) break;\n"
        "                    float em = max(err, 1.0e-4f);\n"
        "                    float fac = clamp(0.9f * ode_pow_pos(em, -0.14f) * ode_pow_pos(err_prev, 0.08f), 0.2f, 5.0f);\n"
        "                    if (prev_rej && fac > 1.0f) fac = 1.0f;\n"
        "                    h = clamp(hs * fac, P.h_min, P.h_max);\n"
        "                    err_prev = em; prev_rej = false;\n"
        "                } else {\n"
        "                    n_rej++;\n"
        "                    float fac = clamp(0.9f * ode_pow_pos(err, -0.2f), 0.2f, 0.9f);\n"
        "                    float hn = hs * fac;\n"
        "                    if (hn < P.h_min && rem > P.h_min) { stat = ODE_STAT_UFLOW; record_err(err_buf, 2u); break; }\n"
        "                    h = max(hn, P.h_min); prev_rej = true;\n"
        "                }\n"
        "            }\n"
        "            for (uint i = 0u; i < D; i++) y1_buf[yo + i] = y[i];\n"
        "            if (P.has_steps) steps_buf[b] = n_acc;\n"
        "            if (P.has_rej) rej_buf[b] = n_rej;\n"
        "            if (P.has_stat) stat_buf[b] = stat;\n"
        "        }\n"
        "    }\n"
        "    uint sa = simd_sum(active ? n_acc : 0u), sr = simd_sum(active ? n_rej : 0u);\n"
        "    uint sc_ok = simd_sum((active && stat == ODE_STAT_OK) ? 1u : 0u);\n"
        "    uint sc_mx = simd_sum((active && stat == ODE_STAT_MAX) ? 1u : 0u);\n"
        "    if (simd_is_first()) {\n"
        "        atomic_fetch_add_explicit(&cnt_buf[0], sa, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(&cnt_buf[1], sr, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(&cnt_buf[2], sc_ok, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(&cnt_buf[3], sc_mx, memory_order_relaxed);\n"
        "    }\n"
        "}\n";
}

static NSString *ode_metal_source_part2(void)
{
    return @
        "\n"
        "// ---- Pillar 2: Batched Stiff Implicit ROS4 & SDIRK34 Kernels ----\n"
        "constant float ROS4_GAM  = 0.5728160624821349f;\n"
        "constant float ROS4_A21  = 0.8728805505791732f;\n"
        "constant float ROS4_A31  = 1.9720830308888724f;\n"
        "constant float ROS4_A32  = 1.8033558460910550f;\n"
        "constant float ROS4_GC21 = -1.2707097969391163f;\n"
        "constant float ROS4_GC31 = 0.4461973096456187f;\n"
        "constant float ROS4_GC32 = 1.9706910157504160f;\n"
        "constant float ROS4_GC41 = -0.6689412265712331f;\n"
        "constant float ROS4_GC42 = -0.1675660883592675f;\n"
        "constant float ROS4_GC43 = -0.4644151073362930f;\n"
        "constant float ROS4_M[4] = {1.9774068847011890f, 1.2256166485277937f,\n"
        "                            0.1509176638499386f, 0.7923798986815752f};\n"
        "constant float ROS4_E[4] = {0.2177464135953893f, 0.2419884699642180f,\n"
        "                            -0.1255971949000476f, 0.7923798986815752f};\n"
        "constant float SDIRK_GAM = 0.4358665215084590f;\n"
        "constant float SDIRK_A21 = 0.2820667392457704f;\n"
        "constant float SDIRK_B1  = 1.2084966491760107f;\n"
        "constant float SDIRK_B2  = -0.6443631706844699f;\n"
        "constant float SDIRK_B3  = 0.4358665215084590f;\n"
        "constant float SDIRK_E1  = 0.2858665215084596f;\n"
        "constant float SDIRK_E2  = -0.5717330430169188f;\n"
        "constant float SDIRK_E3  = 0.2858665215084590f;\n"
        "\n"
        "static inline uint check_stiff_sys_p(uint sys, float4 p) {\n"
        "    if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z) || !isfinite(p.w)) return 1u;\n"
        "    if (fabs(p.x) > ODE_MAX_PARAM_VAL || fabs(p.y) > ODE_MAX_PARAM_VAL ||\n"
        "        fabs(p.z) > ODE_MAX_PARAM_VAL || fabs(p.w) > ODE_MAX_PARAM_VAL) return 2u;\n"
        "    if (sys == 0u && (p.x < 0.0f || p.y < 0.0f || p.z < 0.0f)) return 2u;\n"
        "    if (sys == 1u && (p.x <= 0.0f || p.x > 1.0e6f)) return 2u;\n"
        "    if (sys == 2u && (p.x < 1.0e-4f || p.x > 1.0e5f || p.y < 0.0f || p.z < 0.0f)) return 2u;\n"
        "    if (sys == 3u && (p.x < 0.0f || p.x > 1.0e6f || p.y < 0.0f || p.y > 1.0e7f || p.z < 0.0f || p.z > 1.0e6f)) return 2u;\n"
        "    return 0u;\n"
        "}\n"
        "static inline void stiff_rhs_small(uint sys, uint D, thread const float *y,\n"
        "                                   float4 p, thread float *f) {\n"
        "    if (sys == 0u) {\n"
        "        float y0 = y[0], y1 = y[1], y2 = y[2];\n"
        "        float r1 = p.x * y0, r2 = p.y * y1 * y1, r3 = p.z * y1 * y2;\n"
        "        f[0] = -r1 + r3; f[1] = r1 - r3 - r2; f[2] = r2;\n"
        "    } else if (sys == 1u) {\n"
        "        float y0 = y[0], y1 = y[1];\n"
        "        f[0] = y1; f[1] = p.x * ((1.0f - y0 * y0) * y1 - y0);\n"
        "    } else if (sys == 2u) {\n"
        "        float y0 = y[0], y1 = y[1], y2 = y[2], inv_s = 1.0f / p.x;\n"
        "        f[0] = p.x * (y1 - y0 * y1 + y0 - p.z * y0 * y0);\n"
        "        f[1] = inv_s * (-y1 - y0 * y1 + y2);\n"
        "        f[2] = p.y * (y0 - y2);\n"
        "    } else {\n"
        "        float ad = p.x, lam = p.y, bnl = p.z, frc = p.w;\n"
        "        float inv_d = 1.0f / float(D);\n"
        "        float gmf = (D > 2u) ? (0.25f * ad * inv_d) : 0.0f;\n"
        "        float ys = 0.0f;\n"
        "        if (gmf != 0.0f) { for (uint j = 0u; j < D; j++) ys += y[j]; }\n"
        "        for (uint i = 0u; i < D; i++) {\n"
        "            float r = float(i + 1u) * inv_d;\n"
        "            float di = lam * r * r, yi = y[i];\n"
        "            float lap = -2.0f * yi;\n"
        "            if (i > 0u) lap += y[i - 1u];\n"
        "            if (i + 1u < D) lap += y[i + 1u];\n"
        "            float v = -di * yi + ad * lap - gmf * ys - bnl * yi * yi * yi;\n"
        "            if (i == 0u) v += frc;\n"
        "            f[i] = v;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "static inline void stiff_jac_small(uint sys, uint D, bool use_fd,\n"
        "                                   thread const float *y, float4 p, thread float *J) {\n"
        "    if (use_fd) {\n"
        "        float yp[4], ym[4], fp[4], fm[4];\n"
        "        for (uint i = 0u; i < D; i++) { yp[i] = y[i]; ym[i] = y[i]; }\n"
        "        for (uint j = 0u; j < D; j++) {\n"
        "            float eps = 3.4526698e-4f * max(fabs(y[j]), 1.0f);\n"
        "            yp[j] = y[j] + eps; ym[j] = y[j] - eps;\n"
        "            stiff_rhs_small(sys, D, yp, p, fp);\n"
        "            stiff_rhs_small(sys, D, ym, p, fm);\n"
        "            float inv2e = 0.5f / eps;\n"
        "            for (uint i = 0u; i < D; i++) J[i * D + j] = (fp[i] - fm[i]) * inv2e;\n"
        "            yp[j] = y[j]; ym[j] = y[j];\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    for (uint i = 0u; i < D * D; i++) J[i] = 0.0f;\n"
        "    if (sys == 0u) {\n"
        "        float y1 = y[1], y2 = y[2];\n"
        "        J[0] = -p.x; J[1] = p.z * y2; J[2] = p.z * y1;\n"
        "        J[3] = p.x; J[4] = -p.z * y2 - 2.0f * p.y * y1; J[5] = -p.z * y1;\n"
        "        J[6] = 0.0f; J[7] = 2.0f * p.y * y1; J[8] = 0.0f;\n"
        "    } else if (sys == 1u) {\n"
        "        float y0 = y[0], y1 = y[1];\n"
        "        J[0] = 0.0f; J[1] = 1.0f;\n"
        "        J[2] = p.x * (-2.0f * y0 * y1 - 1.0f); J[3] = p.x * (1.0f - y0 * y0);\n"
        "    } else if (sys == 2u) {\n"
        "        float y0 = y[0], y1 = y[1], inv_s = 1.0f / p.x;\n"
        "        J[0] = p.x * (-y1 + 1.0f - 2.0f * p.z * y0); J[1] = p.x * (1.0f - y0); J[2] = 0.0f;\n"
        "        J[3] = -inv_s * y1; J[4] = inv_s * (-1.0f - y0); J[5] = inv_s;\n"
        "        J[6] = p.y; J[7] = 0.0f; J[8] = -p.y;\n"
        "    } else {\n"
        "        float ad = p.x, lam = p.y, bnl = p.z, inv_d = 1.0f / float(D);\n"
        "        float gmf = (D > 2u) ? (0.25f * ad * inv_d) : 0.0f;\n"
        "        for (uint i = 0u; i < D; i++) {\n"
        "            float r = float(i + 1u) * inv_d, di = lam * r * r;\n"
        "            for (uint j = 0u; j < D; j++) J[i * D + j] = -gmf;\n"
        "            J[i * D + i] += -di - 2.0f * ad - 3.0f * bnl * y[i] * y[i];\n"
        "            if (i > 0u) J[i * D + (i - 1u)] += ad;\n"
        "            if (i + 1u < D) J[i * D + (i + 1u)] += ad;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "static inline uint lu_factor_small(uint D, thread float *M, thread uint *piv) {\n"
        "    for (uint i = 0u; i < D; i++) piv[i] = i;\n"
        "    for (uint k = 0u; k < D; k++) {\n"
        "        uint pr = k; float mx = -1.0f;\n"
        "        for (uint r = k; r < D; r++) {\n"
        "            float v = M[r * D + k];\n"
        "            if (!isfinite(v)) return 1u;\n"
        "            float av = fabs(v);\n"
        "            if (av > mx) { mx = av; pr = r; }\n"
        "        }\n"
        "        if (!isfinite(mx)) return 1u;\n"
        "        if (mx <= ODE_MIN_PIVOT) return 2u;\n"
        "        if (pr != k) {\n"
        "            uint tp = piv[k]; piv[k] = piv[pr]; piv[pr] = tp;\n"
        "            for (uint c = 0u; c < D; c++) {\n"
        "                float tmp = M[k * D + c]; M[k * D + c] = M[pr * D + c]; M[pr * D + c] = tmp;\n"
        "            }\n"
        "        }\n"
        "        float inv_p = 1.0f / M[k * D + k];\n"
        "        if (!isfinite(inv_p)) return 1u;\n"
        "        for (uint r = k + 1u; r < D; r++) {\n"
        "            float mult = M[r * D + k] * inv_p;\n"
        "            M[r * D + k] = mult;\n"
        "            for (uint c = k + 1u; c < D; c++) {\n"
        "                M[r * D + c] = fma(-mult, M[k * D + c], M[r * D + c]);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    return 0u;\n"
        "}\n"
        "static inline uint lu_solve_small(uint D, thread const float *LU,\n"
        "                                  thread const uint *piv, thread const float *rhs,\n"
        "                                  thread float *x) {\n"
        "    for (uint i = 0u; i < D; i++) x[i] = rhs[piv[i]];\n"
        "    for (uint i = 1u; i < D; i++) {\n"
        "        float s = x[i];\n"
        "        for (uint j = 0u; j < i; j++) s = fma(-LU[i * D + j], x[j], s);\n"
        "        x[i] = s;\n"
        "    }\n"
        "    for (int i = int(D) - 1; i >= 0; i--) {\n"
        "        float s = x[i];\n"
        "        for (uint j = uint(i) + 1u; j < D; j++) s = fma(-LU[uint(i) * D + j], x[j], s);\n"
        "        float v = s / LU[uint(i) * D + uint(i)];\n"
        "        if (!isfinite(v)) return 1u;\n"
        "        x[i] = v;\n"
        "    }\n"
        "    return 0u;\n"
        "}\n"
        "kernel void ode_stiff_small_f32(\n"
        "    device const float *y0_buf [[buffer(0)]],\n"
        "    device const float *sp_buf [[buffer(1)]],\n"
        "    device float *y1_buf [[buffer(2)]],\n"
        "    device uint *steps_buf [[buffer(3)]],\n"
        "    device uint *rej_buf [[buffer(4)]],\n"
        "    device uint *stat_buf [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]],\n"
        "    device atomic_uint *cnt_buf [[buffer(7)]],\n"
        "    constant StiffP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint n_acc = 0u, n_rej = 0u, stat = ODE_STAT_NF;\n"
        "    bool active = (gid < P.b_count);\n"
        "    if (active) {\n"
        "        uint b = P.b_start + gid;\n"
        "        uint D = P.dim;\n"
        "        uint sp_i = P.shared_p ? 0u : (b * 4u);\n"
        "        float4 p = float4(sp_buf[sp_i], sp_buf[sp_i+1u], sp_buf[sp_i+2u], sp_buf[sp_i+3u]);\n"
        "        uint pc = check_stiff_sys_p(P.system, p);\n"
        "        float y[4], J[16], M[16], f0[4], ys[4], rhs[4], ynew[4], u[4][4];\n"
        "        uint piv[4];\n"
        "        ulong yo = ulong(b) * ulong(D);\n"
        "        uint init_bad = pc;\n"
        "        if (init_bad == 0u) {\n"
        "            for (uint i = 0u; i < D; i++) {\n"
        "                y[i] = y0_buf[yo + i];\n"
        "                if (!isfinite(y[i])) { init_bad = 1u; break; }\n"
        "                if (fabs(y[i]) > ODE_MAX_STATE_VAL) init_bad = 2u;\n"
        "            }\n"
        "        }\n"
        "        if (init_bad != 0u) {\n"
        "            record_err(err_buf, init_bad);\n"
        "            stat = (init_bad == 1u) ? ODE_STAT_NF : ODE_STAT_SING;\n"
        "            if (P.has_steps) steps_buf[b] = 0u;\n"
        "            if (P.has_rej) rej_buf[b] = 0u;\n"
        "            if (P.has_stat) stat_buf[b] = stat;\n"
        "        } else {\n"
        "            float dir = (P.t1 >= P.t0) ? 1.0f : -1.0f;\n"
        "            float t = P.t0;\n"
        "            float h = choose_h0(P.t0, P.t1, P.h_init, P.h_min, P.h_max);\n"
        "            float inv_d = 1.0f / float(D);\n"
        "            uint max_nw = (P.newton_iters == 0u) ? 6u : P.newton_iters;\n"
        "            bool prev_rej = false;\n"
        "            stat = ODE_STAT_OK;\n"
        "            while (dir * (P.t1 - t) > 0.0f) {\n"
        "                if (n_acc + n_rej >= P.max_steps) { stat = ODE_STAT_MAX; break; }\n"
        "                float rem = dir * (P.t1 - t);\n"
        "                bool last = (h >= rem);\n"
        "                float hs = last ? rem : h;\n"
        "                float dh = dir * hs;\n"
        "                stiff_jac_small(P.system, D, P.use_fd != 0u, y, p, J);\n"
        "                float gam = (P.method == 1u) ? SDIRK_GAM : ROS4_GAM;\n"
        "                float gh = gam * dh;\n"
        "                bool bad_j = false;\n"
        "                for (uint i = 0u; i < D; i++) {\n"
        "                    for (uint j = 0u; j < D; j++) {\n"
        "                        float v = ((i == j) ? 1.0f : 0.0f) - gh * J[i * D + j];\n"
        "                        if (!isfinite(v)) bad_j = true;\n"
        "                        M[i * D + j] = v;\n"
        "                    }\n"
        "                }\n"
        "                if (bad_j) { stat = ODE_STAT_NF; record_err(err_buf, 1u); break; }\n"
        "                uint lrc = lu_factor_small(D, M, piv);\n"
        "                if (lrc == 1u) { stat = ODE_STAT_NF; record_err(err_buf, 1u); break; }\n"
        "                if (lrc == 2u) {\n"
        "                    n_rej++; float hn = hs * 0.5f;\n"
        "                    if (hn < P.h_min) { stat = ODE_STAT_SING; record_err(err_buf, 2u); break; }\n"
        "                    h = hn; prev_rej = true; continue;\n"
        "                }\n"
        "                float err2 = 0.0f;\n"
        "                uint sbad = 0u;\n"
        "                if (P.method == 0u) {\n"
        "                    stiff_rhs_small(P.system, D, y, p, f0);\n"
        "                    for (uint i = 0u; i < D; i++) rhs[i] = gh * f0[i];\n"
        "                    if (lu_solve_small(D, M, piv, rhs, u[0]) != 0u) sbad = 1u;\n"
        "                    if (sbad == 0u) {\n"
        "                        for (uint i = 0u; i < D; i++) {\n"
        "                            ys[i] = fma(ROS4_A21, u[0][i], y[i]);\n"
        "                            if (!isfinite(ys[i])) sbad = 1u;\n"
        "                        }\n"
        "                    }\n"
        "                    if (sbad == 0u) {\n"
        "                        stiff_rhs_small(P.system, D, ys, p, f0);\n"
        "                        for (uint i = 0u; i < D; i++) rhs[i] = fma(ROS4_GC21, u[0][i], gh * f0[i]);\n"
        "                        if (lu_solve_small(D, M, piv, rhs, u[1]) != 0u) sbad = 1u;\n"
        "                    }\n"
        "                    if (sbad == 0u) {\n"
        "                        for (uint i = 0u; i < D; i++) {\n"
        "                            ys[i] = fma(ROS4_A32, u[1][i], fma(ROS4_A31, u[0][i], y[i]));\n"
        "                            if (!isfinite(ys[i])) sbad = 1u;\n"
        "                        }\n"
        "                    }\n"
        "                    if (sbad == 0u) {\n"
        "                        stiff_rhs_small(P.system, D, ys, p, f0);\n"
        "                        for (uint i = 0u; i < D; i++) {\n"
        "                            rhs[i] = fma(ROS4_GC32, u[1][i], fma(ROS4_GC31, u[0][i], gh * f0[i]));\n"
        "                        }\n"
        "                        if (lu_solve_small(D, M, piv, rhs, u[2]) != 0u) sbad = 1u;\n"
        "                    }\n"
        "                    if (sbad == 0u) {\n"
        "                        for (uint i = 0u; i < D; i++) {\n"
        "                            rhs[i] = fma(ROS4_GC43, u[2][i], fma(ROS4_GC42, u[1][i],\n"
        "                                         fma(ROS4_GC41, u[0][i], gh * f0[i])));\n"
        "                        }\n"
        "                        if (lu_solve_small(D, M, piv, rhs, u[3]) != 0u) sbad = 1u;\n"
        "                    }\n"
        "                    if (sbad == 0u) {\n"
        "                        for (uint i = 0u; i < D; i++) {\n"
        "                            float dy = fma(ROS4_M[3], u[3][i], fma(ROS4_M[2], u[2][i],\n"
        "                                           fma(ROS4_M[1], u[1][i], ROS4_M[0] * u[0][i])));\n"
        "                            float ei = fma(ROS4_E[3], u[3][i], fma(ROS4_E[2], u[2][i],\n"
        "                                           fma(ROS4_E[1], u[1][i], ROS4_E[0] * u[0][i])));\n"
        "                            ynew[i] = y[i] + dy;\n"
        "                            if (!isfinite(ynew[i]) || !isfinite(ei)) { sbad = 1u; break; }\n"
        "                            if (fabs(ynew[i]) > ODE_MAX_STATE_VAL) sbad = 2u;\n"
        "                            float sc = fma(P.rtol, max(fabs(y[i]), fabs(ynew[i])), P.atol);\n"
        "                            float r = ei / sc;\n"
        "                            err2 = fma(r, r, err2);\n"
        "                        }\n"
        "                    }\n"
        "                } else {\n"
        "                    float ks[3][4], base[4], dz[4];\n"
        "                    for (uint s = 0u; s < 3u && sbad == 0u; s++) {\n"
        "                        for (uint i = 0u; i < D; i++) {\n"
        "                            float bi = y[i];\n"
        "                            if (s == 1u) bi = fma(dh * SDIRK_A21, ks[0][i], bi);\n"
        "                            else if (s == 2u) bi = fma(dh * SDIRK_B2, ks[1][i], fma(dh * SDIRK_B1, ks[0][i], bi));\n"
        "                            base[i] = bi; ys[i] = bi;\n"
        "                        }\n"
        "                        bool conv = false; float prev_nd = 1.0e30f;\n"
        "                        for (uint it = 0u; it < max_nw; it++) {\n"
        "                            stiff_rhs_small(P.system, D, ys, p, f0);\n"
        "                            for (uint i = 0u; i < D; i++) {\n"
        "                                rhs[i] = fma(gh, f0[i], base[i]) - ys[i];\n"
        "                                if (!isfinite(rhs[i])) { sbad = 1u; break; }\n"
        "                            }\n"
        "                            if (sbad != 0u) break;\n"
        "                            if (lu_solve_small(D, M, piv, rhs, dz) != 0u) { sbad = 1u; break; }\n"
        "                            float nd2 = 0.0f;\n"
        "                            for (uint i = 0u; i < D; i++) {\n"
        "                                ys[i] += dz[i];\n"
        "                                if (!isfinite(ys[i])) { sbad = 1u; break; }\n"
        "                                float sc = fma(P.rtol, max(fabs(y[i]), fabs(ys[i])), P.atol);\n"
        "                                float r = dz[i] / sc;\n"
        "                                nd2 = fma(r, r, nd2);\n"
        "                            }\n"
        "                            if (sbad != 0u) break;\n"
        "                            float nd = precise::sqrt(nd2 * inv_d);\n"
        "                            if (nd <= 0.1f) { conv = true; break; }\n"
        "                            if (it > 0u && nd > 2.0f * prev_nd) break;\n"
        "                            prev_nd = nd;\n"
        "                        }\n"
        "                        if (sbad != 0u) break;\n"
        "                        if (!conv) { sbad = 2u; break; }\n"
        "                        stiff_rhs_small(P.system, D, ys, p, ks[s]);\n"
        "                        for (uint i = 0u; i < D; i++) { if (!isfinite(ks[s][i])) { sbad = 1u; break; } }\n"
        "                    }\n"
        "                    if (sbad == 0u) {\n"
        "                        for (uint i = 0u; i < D; i++) {\n"
        "                            float dy = dh * fma(SDIRK_B3, ks[2][i], fma(SDIRK_B2, ks[1][i], SDIRK_B1 * ks[0][i]));\n"
        "                            float ei = dh * fma(SDIRK_E3, ks[2][i], fma(SDIRK_E2, ks[1][i], SDIRK_E1 * ks[0][i]));\n"
        "                            ynew[i] = y[i] + dy;\n"
        "                            if (!isfinite(ynew[i]) || !isfinite(ei)) { sbad = 1u; break; }\n"
        "                            if (fabs(ynew[i]) > ODE_MAX_STATE_VAL) sbad = 2u;\n"
        "                            float sc = fma(P.rtol, max(fabs(y[i]), fabs(ynew[i])), P.atol);\n"
        "                            float r = ei / sc;\n"
        "                            err2 = fma(r, r, err2);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                if (sbad == 1u || !isfinite(err2)) { stat = ODE_STAT_NF; record_err(err_buf, 1u); break; }\n"
        "                if (sbad == 2u) {\n"
        "                    n_rej++; float hn = hs * 0.5f;\n"
        "                    if (hn < P.h_min && rem > P.h_min) { stat = ODE_STAT_UFLOW; record_err(err_buf, 2u); break; }\n"
        "                    h = max(hn, P.h_min); prev_rej = true; continue;\n"
        "                }\n"
        "                float err = precise::sqrt(err2 * inv_d);\n"
        "                float oe = (P.method == 1u) ? (-1.0f / 3.0f) : -0.25f;\n"
        "                if (err <= 1.0f) {\n"
        "                    t = last ? P.t1 : (t + dh);\n"
        "                    for (uint i = 0u; i < D; i++) y[i] = ynew[i];\n"
        "                    n_acc++;\n"
        "                    if (last) break;\n"
        "                    float em = max(err, 1.0e-4f);\n"
        "                    float fac = clamp(0.9f * ode_pow_pos(em, oe), 0.2f, 5.0f);\n"
        "                    if (prev_rej && fac > 1.0f) fac = 1.0f;\n"
        "                    h = clamp(hs * fac, P.h_min, P.h_max);\n"
        "                    prev_rej = false;\n"
        "                } else {\n"
        "                    n_rej++;\n"
        "                    float fac = clamp(0.9f * ode_pow_pos(err, oe), 0.2f, 0.8f);\n"
        "                    float hn = hs * fac;\n"
        "                    if (hn < P.h_min && rem > P.h_min) { stat = ODE_STAT_UFLOW; record_err(err_buf, 2u); break; }\n"
        "                    h = max(hn, P.h_min); prev_rej = true;\n"
        "                }\n"
        "            }\n"
        "            for (uint i = 0u; i < D; i++) y1_buf[yo + i] = y[i];\n"
        "            if (P.has_steps) steps_buf[b] = n_acc;\n"
        "            if (P.has_rej) rej_buf[b] = n_rej;\n"
        "            if (P.has_stat) stat_buf[b] = stat;\n"
        "        }\n"
        "    }\n"
        "    uint sa = simd_sum(active ? n_acc : 0u);\n"
        "    uint sr = simd_sum(active ? n_rej : 0u);\n"
        "    uint sc_ok = simd_sum((active && stat == ODE_STAT_OK) ? 1u : 0u);\n"
        "    uint sc_mx = simd_sum((active && stat == ODE_STAT_MAX) ? 1u : 0u);\n"
        "    if (simd_is_first()) {\n"
        "        atomic_fetch_add_explicit(&cnt_buf[0], sa, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(&cnt_buf[1], sr, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(&cnt_buf[2], sc_ok, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(&cnt_buf[3], sc_mx, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Register-resident simdgroup-parallel stiff CHAIN solver (D in 5..16, 2 trajs/SG,\n"
        "// and D in 17..32, 1 traj/SG) with 0 B TG RAM and uniform simd_shuffle LU.\n"
        "static inline float sub_sg_max(float v, bool half16) {\n"
        "    if (!half16) return simd_max(v);\n"
        "    v = max(v, simd_shuffle_xor(v, 8u));\n"
        "    v = max(v, simd_shuffle_xor(v, 4u));\n"
        "    v = max(v, simd_shuffle_xor(v, 2u));\n"
        "    v = max(v, simd_shuffle_xor(v, 1u));\n"
        "    return v;\n"
        "}\n"
        "static inline float sub_sg_sum(float v, bool half16) {\n"
        "    if (!half16) return simd_sum(v);\n"
        "    v += simd_shuffle_xor(v, 8u);\n"
        "    v += simd_shuffle_xor(v, 4u);\n"
        "    v += simd_shuffle_xor(v, 2u);\n"
        "    v += simd_shuffle_xor(v, 1u);\n"
        "    return v;\n"
        "}\n"
        "static inline uint sub_sg_ballot(bool pred, uint base, bool half16) {\n"
        "    uint m = uint(simd_vote::vote_t(simd_ballot(pred)));\n"
        "    return half16 ? ((m >> base) & 0xffffu) : m;\n"
        "}\n"
        "static inline float chain_rhs_row(uint r, uint D, float yr, float4 p,\n"
        "                                  uint base, bool half16) {\n"
        "    float ad = p.x, lam = p.y, bnl = p.z, frc = p.w;\n"
        "    float inv_d = 1.0f / float(D);\n"
        "    float gmf = (D > 2u) ? (0.25f * ad * inv_d) : 0.0f;\n"
        "    float ysum = sub_sg_sum(r < D ? yr : 0.0f, half16);\n"
        "    float y_prev = simd_shuffle(yr, base + ((r > 0u) ? (r - 1u) : 0u));\n"
        "    float y_next = simd_shuffle(yr, base + ((r + 1u < D) ? (r + 1u) : (D - 1u)));\n"
        "    if (r >= D) return 0.0f;\n"
        "    float rr = float(r + 1u) * inv_d;\n"
        "    float di = lam * rr * rr;\n"
        "    float lap = -2.0f * yr + ((r > 0u) ? y_prev : 0.0f) + ((r + 1u < D) ? y_next : 0.0f);\n"
        "    float v = -di * yr + ad * lap - gmf * ysum - bnl * yr * yr * yr;\n"
        "    if (r == 0u) v += frc;\n"
        "    return v;\n"
        "}\n"
        "template <uint MAXD, bool HALF16>\n"
        "static inline void stiff_chain_sg_impl(\n"
        "    device const float *y0_buf, device const float *sp_buf,\n"
        "    device float *y1_buf, device uint *steps_buf, device uint *rej_buf,\n"
        "    device uint *stat_buf, device atomic_uint *err_buf,\n"
        "    device atomic_uint *cnt_buf, constant StiffP &P,\n"
        "    uint sg_global, uint sgl) {\n"
        "    const uint base = HALF16 ? (sgl & 16u) : 0u;\n"
        "    const uint r = HALF16 ? (sgl & 15u) : sgl;\n"
        "    const uint local_t = HALF16 ? (sg_global * 2u + (sgl >> 4)) : sg_global;\n"
        "    const bool valid_t = (local_t < P.b_count);\n"
        "    const uint b = P.b_start + (valid_t ? local_t : 0u);\n"
        "    const uint D = P.dim;\n"
        "    const ulong yo = ulong(b) * ulong(D);\n"
        "    const uint sp_i = P.shared_p ? 0u : (b * 4u);\n"
        "    float4 p = valid_t ? float4(sp_buf[sp_i], sp_buf[sp_i+1u], sp_buf[sp_i+2u], sp_buf[sp_i+3u]) : float4(0.0f);\n"
        "    uint init_bad = valid_t ? check_stiff_sys_p(3u, p) : 0u;\n"
        "    float yr = (valid_t && r < D) ? y0_buf[yo + r] : 0.0f;\n"
        "    uint nf_y0 = sub_sg_ballot(valid_t && r < D && !isfinite(yr), base, HALF16);\n"
        "    uint ov_y0 = sub_sg_ballot(valid_t && r < D && fabs(yr) > ODE_MAX_STATE_VAL, base, HALF16);\n"
        "    if (nf_y0 != 0u) init_bad = 1u;\n"
        "    else if (ov_y0 != 0u && init_bad == 0u) init_bad = 2u;\n"
        "    bool traj_active = valid_t && (init_bad == 0u);\n"
        "    uint n_acc = 0u, n_rej = 0u;\n"
        "    uint stat = (init_bad == 1u) ? ODE_STAT_NF : ((init_bad == 2u) ? ODE_STAT_SING : ODE_STAT_OK);\n"
        "    if (valid_t && init_bad != 0u && r == 0u) {\n"
        "        record_err(err_buf, init_bad);\n"
        "        if (P.has_steps) steps_buf[b] = 0u;\n"
        "        if (P.has_rej) rej_buf[b] = 0u;\n"
        "        if (P.has_stat) stat_buf[b] = stat;\n"
        "    }\n"
        "    float dir = (P.t1 >= P.t0) ? 1.0f : -1.0f;\n"
        "    float t = P.t0;\n"
        "    float h = choose_h0(P.t0, P.t1, P.h_init, P.h_min, P.h_max);\n"
        "    float inv_d = 1.0f / float(D);\n"
        "    uint max_nw = (P.newton_iters == 0u) ? 6u : P.newton_iters;\n"
        "    bool prev_rej = false;\n"
        "    float row[MAXD];\n"
        "    uint piv_row[MAXD];\n"
        "    while (simd_any(traj_active)) {\n"
        "        if (traj_active && (dir * (P.t1 - t) <= 0.0f)) traj_active = false;\n"
        "        if (traj_active && (n_acc + n_rej >= P.max_steps)) { stat = ODE_STAT_MAX; traj_active = false; }\n"
        "        if (!simd_any(traj_active)) break;\n"
        "        float rem = traj_active ? (dir * (P.t1 - t)) : 0.0f;\n"
        "        bool last = traj_active && (h >= rem);\n"
        "        float hs = last ? rem : h;\n"
        "        float dh = traj_active ? (dir * hs) : 0.0f;\n"
        "        float gam = (P.method == 1u) ? SDIRK_GAM : ROS4_GAM;\n"
        "        float gh = gam * dh;\n"
        "        // Build row r of M = I - gh * J in registers\n"
        "        if (P.use_fd == 0u) {\n"
        "            float ad = p.x, lam = p.y, bnl = p.z;\n"
        "            float gmf = (D > 2u) ? (0.25f * ad * inv_d) : 0.0f;\n"
        "            float rr = float(r + 1u) * inv_d;\n"
        "            float di = lam * rr * rr;\n"
        "            for (uint c = 0u; c < D; c++) {\n"
        "                float jrc = -gmf;\n"
        "                if (c == r) jrc += -di - 2.0f * ad - 3.0f * bnl * yr * yr;\n"
        "                if (c + 1u == r) jrc += ad;\n"
        "                if (c == r + 1u) jrc += ad;\n"
        "                row[c] = (c == r ? 1.0f : 0.0f) - gh * jrc;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint c = 0u; c < D; c++) {\n"
        "                float yc = simd_shuffle(yr, base + c);\n"
        "                float eps = 3.4526698e-4f * max(fabs(yc), 1.0f);\n"
        "                float yp = (r == c) ? (yr + eps) : yr;\n"
        "                float ym = (r == c) ? (yr - eps) : yr;\n"
        "                float fp = chain_rhs_row(r, D, yp, p, base, HALF16);\n"
        "                float fm = chain_rhs_row(r, D, ym, p, base, HALF16);\n"
        "                float jrc = (fp - fm) * (0.5f / eps);\n"
        "                row[c] = (c == r ? 1.0f : 0.0f) - gh * jrc;\n"
        "            }\n"
        "        }\n"
        "        // Implicit-permutation uniform simd_shuffle pivoted LU factorization\n"
        "        bool row_used = false;\n"
        "        uint my_rank = MAXD;\n"
        "        uint lu_err = 0u;\n"
        "        for (uint k = 0u; k < D; k++) {\n"
        "            float rk = (r < D) ? row[k] : 0.0f;\n"
        "            uint nf_k = sub_sg_ballot(traj_active && r < D && !isfinite(rk), base, HALF16);\n"
        "            float cand = (traj_active && r < D && !row_used && isfinite(rk)) ? fabs(rk) : -1.0f;\n"
        "            float mx = sub_sg_max(cand, HALF16);\n"
        "            uint m_piv = sub_sg_ballot(traj_active && r < D && !row_used && cand == mx && mx >= 0.0f, base, HALF16);\n"
        "            uint pv = (m_piv != 0u) ? ctz(m_piv) : 0u;\n"
        "            piv_row[k] = pv;\n"
        "            float piv_v = simd_shuffle(rk, base + pv);\n"
        "            if (traj_active && lu_err == 0u) {\n"
        "                if (nf_k != 0u || !isfinite(piv_v)) lu_err = 1u;\n"
        "                else if (fabs(piv_v) <= ODE_MIN_PIVOT) lu_err = 2u;\n"
        "            }\n"
        "            float inv_p = (traj_active && lu_err == 0u) ? (1.0f / piv_v) : 0.0f;\n"
        "            if (r == pv) { row_used = true; my_rank = k; }\n"
        "            bool elim = (traj_active && lu_err == 0u && r < D && !row_used);\n"
        "            float lrk = elim ? (row[k] * inv_p) : 0.0f;\n"
        "            if (elim) row[k] = lrk;\n"
        "            for (uint c = k + 1u; c < D; c++) {\n"
        "                float pc = simd_shuffle((r < D) ? row[c] : 0.0f, base + pv);\n"
        "                if (elim) row[c] = fma(-lrk, pc, row[c]);\n"
        "            }\n"
        "        }\n"
        "        if (traj_active && lu_err == 1u) {\n"
        "            stat = ODE_STAT_NF; if (r == 0u) record_err(err_buf, 1u); traj_active = false;\n"
        "        } else if (traj_active && lu_err == 2u) {\n"
        "            n_rej++; float hn = hs * 0.5f;\n"
        "            if (hn < P.h_min) { stat = ODE_STAT_SING; if (r == 0u) record_err(err_buf, 2u); traj_active = false; }\n"
        "            else { h = hn; prev_rej = true; }\n"
        "        }\n"
        "        bool step_ok = traj_active && (lu_err == 0u);\n"
        "        float ynew_r = yr, err_r = 0.0f;\n"
        "        uint sbad = 0u;\n"
        "        if (P.method == 0u) {\n"
        "            // 4-stage ROS4 solves reusing register LU\n"
        "            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;\n"
        "            float f_st = chain_rhs_row(r, D, yr, p, base, HALF16);\n"
        "            for (uint st = 0u; st < 4u; st++) {\n"
        "                if (st == 1u) f_st = chain_rhs_row(r, D, fma(ROS4_A21, u0, yr), p, base, HALF16);\n"
        "                else if (st == 2u) f_st = chain_rhs_row(r, D, fma(ROS4_A32, u1, fma(ROS4_A31, u0, yr)), p, base, HALF16);\n"
        "                float val = gh * f_st;\n"
        "                if (st == 1u) val = fma(ROS4_GC21, u0, val);\n"
        "                else if (st == 2u) val = fma(ROS4_GC32, u1, fma(ROS4_GC31, u0, val));\n"
        "                else if (st == 3u) val = fma(ROS4_GC43, u2, fma(ROS4_GC42, u1, fma(ROS4_GC41, u0, val)));\n"
        "                // Forward sub L y = P val\n"
        "                for (uint k = 0u; k < D; k++) {\n"
        "                    float yp = simd_shuffle(val, base + piv_row[k]);\n"
        "                    if (step_ok && r < D && my_rank > k) val = fma(-row[k], yp, val);\n"
        "                }\n"
        "                // Back sub U x = y\n"
        "                float xr = 0.0f;\n"
        "                for (int k = int(D) - 1; k >= 0; k--) {\n"
        "                    uint pv = piv_row[k];\n"
        "                    float up = simd_shuffle((r < D) ? row[k] : 1.0f, base + pv);\n"
        "                    float yp = simd_shuffle(val, base + pv);\n"
        "                    float xk = step_ok ? (yp / up) : 0.0f;\n"
        "                    if (r == uint(k)) xr = xk;\n"
        "                    if (step_ok && r < D && my_rank < uint(k)) val = fma(-row[k], xk, val);\n"
        "                }\n"
        "                if (st == 0u) u0 = xr; else if (st == 1u) u1 = xr;\n"
        "                else if (st == 2u) u2 = xr; else u3 = xr;\n"
        "            }\n"
        "            float dy = fma(ROS4_M[3], u3, fma(ROS4_M[2], u2, fma(ROS4_M[1], u1, ROS4_M[0] * u0)));\n"
        "            err_r    = fma(ROS4_E[3], u3, fma(ROS4_E[2], u2, fma(ROS4_E[1], u1, ROS4_E[0] * u0)));\n"
        "            ynew_r   = yr + dy;\n"
        "        } else {\n"
        "            // 3-stage SDIRK34 with simplified Newton\n"
        "            float ks0 = 0.0f, ks1 = 0.0f, ks2 = 0.0f;\n"
        "            bool nw_ok = step_ok;\n"
        "            for (uint st = 0u; st < 3u; st++) {\n"
        "                float base_r = yr;\n"
        "                if (st == 1u) base_r = fma(dh * SDIRK_A21, ks0, base_r);\n"
        "                else if (st == 2u) base_r = fma(dh * SDIRK_B2, ks1, fma(dh * SDIRK_B1, ks0, base_r));\n"
        "                float ys_r = base_r;\n"
        "                bool conv = !nw_ok;\n"
        "                float prev_nd = 1.0e30f;\n"
        "                for (uint it = 0u; it < max_nw; it++) {\n"
        "                    if (!simd_any(nw_ok && !conv)) break;\n"
        "                    float f_st = chain_rhs_row(r, D, ys_r, p, base, HALF16);\n"
        "                    float val = fma(gh, f_st, base_r) - ys_r;\n"
        "                    for (uint k = 0u; k < D; k++) {\n"
        "                        float yp = simd_shuffle(val, base + piv_row[k]);\n"
        "                        if (nw_ok && !conv && r < D && my_rank > k) val = fma(-row[k], yp, val);\n"
        "                    }\n"
        "                    float dz_r = 0.0f;\n"
        "                    for (int k = int(D) - 1; k >= 0; k--) {\n"
        "                        uint pv = piv_row[k];\n"
        "                        float up = simd_shuffle((r < D) ? row[k] : 1.0f, base + pv);\n"
        "                        float yp = simd_shuffle(val, base + pv);\n"
        "                        float xk = (nw_ok && !conv) ? (yp / up) : 0.0f;\n"
        "                        if (r == uint(k)) dz_r = xk;\n"
        "                        if (nw_ok && !conv && r < D && my_rank < uint(k)) val = fma(-row[k], xk, val);\n"
        "                    }\n"
        "                    if (nw_ok && !conv) ys_r += dz_r;\n"
        "                    uint nf_it = sub_sg_ballot(nw_ok && !conv && r < D && !isfinite(ys_r), base, HALF16);\n"
        "                    float sc = fma(P.rtol, max(fabs(yr), fabs(ys_r)), P.atol);\n"
        "                    float rr = (nw_ok && !conv && r < D) ? (dz_r / sc) : 0.0f;\n"
        "                    float nd2 = sub_sg_sum(rr * rr, HALF16);\n"
        "                    if (nw_ok && !conv) {\n"
        "                        if (nf_it != 0u || !isfinite(nd2)) { sbad = 1u; nw_ok = false; conv = true; }\n"
        "                        else {\n"
        "                            float nd = precise::sqrt(nd2 * inv_d);\n"
        "                            if (nd <= 0.1f) conv = true;\n"
        "                            else if (it > 0u && nd > 2.0f * prev_nd) { sbad = 2u; nw_ok = false; conv = true; }\n"
        "                            prev_nd = nd;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                if (nw_ok && !conv) { sbad = 2u; nw_ok = false; }\n"
        "                float fk = chain_rhs_row(r, D, ys_r, p, base, HALF16);\n"
        "                if (st == 0u) ks0 = fk; else if (st == 1u) ks1 = fk; else ks2 = fk;\n"
        "            }\n"
        "            float dy = dh * fma(SDIRK_B3, ks2, fma(SDIRK_B2, ks1, SDIRK_B1 * ks0));\n"
        "            err_r    = dh * fma(SDIRK_E3, ks2, fma(SDIRK_E2, ks1, SDIRK_E1 * ks0));\n"
        "            ynew_r   = yr + dy;\n"
        "        }\n"
        "        uint nf_yn = sub_sg_ballot(step_ok && r < D && (!isfinite(ynew_r) || !isfinite(err_r)), base, HALF16);\n"
        "        uint ov_yn = sub_sg_ballot(step_ok && r < D && fabs(ynew_r) > ODE_MAX_STATE_VAL, base, HALF16);\n"
        "        float sc = fma(P.rtol, max(fabs(yr), fabs(ynew_r)), P.atol);\n"
        "        float dr = (step_ok && r < D) ? (err_r / sc) : 0.0f;\n"
        "        float err2 = sub_sg_sum(dr * dr, HALF16);\n"
        "        if (step_ok) {\n"
        "            if (sbad == 1u || nf_yn != 0u || !isfinite(err2)) {\n"
        "                stat = ODE_STAT_NF; if (r == 0u) record_err(err_buf, 1u); traj_active = false;\n"
        "            } else if (sbad == 2u || ov_yn != 0u) {\n"
        "                n_rej++; float hn = hs * 0.5f;\n"
        "                if (hn < P.h_min && rem > P.h_min) { stat = ODE_STAT_UFLOW; if (r == 0u) record_err(err_buf, 2u); traj_active = false; }\n"
        "                else { h = max(hn, P.h_min); prev_rej = true; }\n"
        "            } else {\n"
        "                float err = precise::sqrt(err2 * inv_d);\n"
        "                float oe = (P.method == 1u) ? (-1.0f / 3.0f) : -0.25f;\n"
        "                if (err <= 1.0f) {\n"
        "                    t = last ? P.t1 : (t + dh);\n"
        "                    yr = ynew_r; n_acc++;\n"
        "                    if (last) { traj_active = false; }\n"
        "                    else {\n"
        "                        float em = max(err, 1.0e-4f);\n"
        "                        float fac = clamp(0.9f * ode_pow_pos(em, oe), 0.2f, 5.0f);\n"
        "                        if (prev_rej && fac > 1.0f) fac = 1.0f;\n"
        "                        h = clamp(hs * fac, P.h_min, P.h_max);\n"
        "                        prev_rej = false;\n"
        "                    }\n"
        "                } else {\n"
        "                    n_rej++;\n"
        "                    float fac = clamp(0.9f * ode_pow_pos(err, oe), 0.2f, 0.8f);\n"
        "                    float hn = hs * fac;\n"
        "                    if (hn < P.h_min && rem > P.h_min) { stat = ODE_STAT_UFLOW; if (r == 0u) record_err(err_buf, 2u); traj_active = false; }\n"
        "                    else { h = max(hn, P.h_min); prev_rej = true; }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (valid_t && init_bad == 0u) {\n"
        "        if (r < D) y1_buf[yo + r] = yr;\n"
        "        if (r == 0u) {\n"
        "            if (P.has_steps) steps_buf[b] = n_acc;\n"
        "            if (P.has_rej) rej_buf[b] = n_rej;\n"
        "            if (P.has_stat) stat_buf[b] = stat;\n"
        "            atomic_fetch_add_explicit(&cnt_buf[0], n_acc, memory_order_relaxed);\n"
        "            atomic_fetch_add_explicit(&cnt_buf[1], n_rej, memory_order_relaxed);\n"
        "            if (stat == ODE_STAT_OK) atomic_fetch_add_explicit(&cnt_buf[2], 1u, memory_order_relaxed);\n"
        "            else if (stat == ODE_STAT_MAX) atomic_fetch_add_explicit(&cnt_buf[3], 1u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void ode_stiff_sg16_f32(\n"
        "    device const float *y0_buf [[buffer(0)]], device const float *sp_buf [[buffer(1)]],\n"
        "    device float *y1_buf [[buffer(2)]], device uint *steps_buf [[buffer(3)]],\n"
        "    device uint *rej_buf [[buffer(4)]], device uint *stat_buf [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]], device atomic_uint *cnt_buf [[buffer(7)]],\n"
        "    constant StiffP &P [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {\n"
        "    stiff_chain_sg_impl<16u, true>(y0_buf, sp_buf, y1_buf, steps_buf, rej_buf, stat_buf,\n"
        "                                   err_buf, cnt_buf, P, tgid * nsg + sgid, sgl);\n"
        "}\n"
        "kernel void ode_stiff_sg32_f32(\n"
        "    device const float *y0_buf [[buffer(0)]], device const float *sp_buf [[buffer(1)]],\n"
        "    device float *y1_buf [[buffer(2)]], device uint *steps_buf [[buffer(3)]],\n"
        "    device uint *rej_buf [[buffer(4)]], device uint *stat_buf [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]], device atomic_uint *cnt_buf [[buffer(7)]],\n"
        "    constant StiffP &P [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {\n"
        "    stiff_chain_sg_impl<32u, false>(y0_buf, sp_buf, y1_buf, steps_buf, rej_buf, stat_buf,\n"
        "                                    err_buf, cnt_buf, P, tgid * nsg + sgid, sgl);\n"
        "}\n";
}

static NSString *ode_metal_source_part3(void)
{
    return @
        "\n"
        "// ---- Pillar 3: O(1)-Memory Continuous Adjoint Neural-ODE Kernels ----\n"
        "template <uint BM, uint STRIDE>\n"
        "static inline void sgm_mm_nt(threadgroup const float *X, device const float *W,\n"
        "                             threadgroup float *Y, uint K, uint N,\n"
        "                             uint sgid) {\n"
        "    // Y[BM, N] = X[BM, K] * W[N, K]^T; K, N multiples of 8.\n"
        "    for (uint n0 = sgid * 8u; n0 < N; n0 += 32u) {\n"
        "        simdgroup_float8x8 acc[BM / 8u];\n"
        "        for (uint mb = 0u; mb < BM / 8u; mb++) acc[mb] = simdgroup_float8x8(0.0f);\n"
        "        for (uint k0 = 0u; k0 < K; k0 += 8u) {\n"
        "            simdgroup_float8x8 wb;\n"
        "            simdgroup_load(wb, W + ulong(n0) * K + k0, K, ulong2(0, 0), true);\n"
        "            for (uint mb = 0u; mb < BM / 8u; mb++) {\n"
        "                simdgroup_float8x8 xa;\n"
        "                simdgroup_load(xa, X + (mb * 8u) * STRIDE + k0, STRIDE);\n"
        "                simdgroup_multiply_accumulate(acc[mb], xa, wb, acc[mb]);\n"
        "            }\n"
        "        }\n"
        "        for (uint mb = 0u; mb < BM / 8u; mb++) {\n"
        "            simdgroup_store(acc[mb], Y + (mb * 8u) * STRIDE + n0, STRIDE);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "template <uint BM, uint STRIDE>\n"
        "static inline void sgm_mm_nn(threadgroup const float *X, device const float *W,\n"
        "                             threadgroup float *Y, uint K, uint N,\n"
        "                             uint sgid) {\n"
        "    // Y[BM, N] = X[BM, K] * W[K, N]; K, N multiples of 8.\n"
        "    for (uint n0 = sgid * 8u; n0 < N; n0 += 32u) {\n"
        "        simdgroup_float8x8 acc[BM / 8u];\n"
        "        for (uint mb = 0u; mb < BM / 8u; mb++) acc[mb] = simdgroup_float8x8(0.0f);\n"
        "        for (uint k0 = 0u; k0 < K; k0 += 8u) {\n"
        "            simdgroup_float8x8 wb;\n"
        "            simdgroup_load(wb, W + ulong(k0) * N + n0, N, ulong2(0, 0), false);\n"
        "            for (uint mb = 0u; mb < BM / 8u; mb++) {\n"
        "                simdgroup_float8x8 xa;\n"
        "                simdgroup_load(xa, X + (mb * 8u) * STRIDE + k0, STRIDE);\n"
        "                simdgroup_multiply_accumulate(acc[mb], xa, wb, acc[mb]);\n"
        "            }\n"
        "        }\n"
        "        for (uint mb = 0u; mb < BM / 8u; mb++) {\n"
        "            simdgroup_store(acc[mb], Y + (mb * 8u) * STRIDE + n0, STRIDE);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "template <uint BM, uint STRIDE>\n"
        "static inline void sgm_grad_tn_acc(threadgroup const float *A, threadgroup const float *B,\n"
        "                                   threadgroup float *scratch8x8,\n"
        "                                   device float2 *G_part, uint M, uint N,\n"
        "                                   float w_scale, uint sgid, uint sgl) {\n"
        "    // G_part[M, N] += w_scale * (A[BM, M]^T * B[BM, N]) via 48-bit TwoSum.\n"
        "    const uint total_tiles = (M / 8u) * (N / 8u);\n"
        "    const uint nt = N / 8u;\n"
        "    threadgroup float *my_tile = scratch8x8 + sgid * 64u;\n"
        "    for (uint ti = sgid; ti < total_tiles; ti += 4u) {\n"
        "        uint m0 = (ti / nt) * 8u;\n"
        "        uint n0 = (ti % nt) * 8u;\n"
        "        simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);\n"
        "        for (uint k0 = 0u; k0 < BM; k0 += 8u) {\n"
        "            simdgroup_float8x8 ma, mb;\n"
        "            simdgroup_load(ma, A + k0 * STRIDE + m0, STRIDE, ulong2(0, 0), true);\n"
        "            simdgroup_load(mb, B + k0 * STRIDE + n0, STRIDE, ulong2(0, 0), false);\n"
        "            simdgroup_multiply_accumulate(acc, ma, mb, acc);\n"
        "        }\n"
        "        simdgroup_store(acc, my_tile, 8u);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint e = sgl; e < 64u; e += 32u) {\n"
        "            uint rr = e >> 3;\n"
        "            uint cc = e & 7u;\n"
        "            ulong idx = ulong(m0 + rr) * ulong(N) + ulong(n0 + cc);\n"
        "            float dv = w_scale * my_tile[e];\n"
        "            G_part[idx] = df_two_sum(G_part[idx], float2(dv, 0.0f));\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "template <uint BM, uint STRIDE>\n"
        "static inline void adjoint_sgm_impl(\n"
        "    device const float *z0_buf, device const float *tgt_buf,\n"
        "    device const float *w_buf, device float *z1_buf, device float *dz0_buf,\n"
        "    device float2 *part_dw, device float2 *part_loss,\n"
        "    device atomic_uint *err_buf, constant AdjP &P,\n"
        "    uint tgid, uint lid, uint sgid, uint sgl,\n"
        "    threadgroup float *tg_z, threadgroup float *tg_h,\n"
        "    threadgroup float *tg_a, threadgroup float *tg_tmp,\n"
        "    threadgroup float *tg_sg4, threadgroup float2 *tg_l) {\n"
        "    const uint D = P.dim, H = P.hidden_dim, N = P.n_steps;\n"
        "    const uint np = P.n_params;\n"
        "    const float dt = P.dt, h_bwd = -dt;\n"
        "    const float inv_bd = 1.0f / (float(P.total_batch) * float(D));\n"
        "    device const float *w1 = w_buf;\n"
        "    device const float *wt = w1 + ulong(H) * D;\n"
        "    device const float *b1 = wt + H;\n"
        "    device const float *w2 = b1 + H;\n"
        "    device const float *b2 = w2 + ulong(D) * H;\n"
        "    device float2 *my_dw = part_dw + ulong(tgid) * ulong(np);\n"
        "    device float2 *dw1 = my_dw;\n"
        "    device float2 *dwt = dw1 + ulong(H) * D;\n"
        "    device float2 *db1 = dwt + H;\n"
        "    device float2 *dw2 = db1 + H;\n"
        "    device float2 *db2 = dw2 + ulong(D) * H;\n"
        "    for (uint i = lid; i < np; i += 128u) my_dw[i] = float2(0.0f, 0.0f);\n"
        "    // Validate weights once per TG\n"
        "    for (uint i = lid; i < np; i += 128u) {\n"
        "        float wi = w_buf[i];\n"
        "        if (!isfinite(wi)) record_err(err_buf, 1u);\n"
        "        else if (fabs(wi) > ODE_MAX_PARAM_VAL) record_err(err_buf, 2u);\n"
        "    }\n"
        "    float2 loss_acc = float2(0.0f, 0.0f);\n"
        "    const uint n_tiles = (P.b_count + BM - 1u) / BM;\n"
        "    const uint elems_z = BM * D;\n"
        "    const uint elems_h = BM * H;\n"
        "    for (uint tile = tgid; tile < n_tiles; tile += P.n_tgs) {\n"
        "        const uint b0 = P.b_start + tile * BM;\n"
        "        const uint valid_m = min(BM, P.b_start + P.b_count - b0);\n"
        "        float z_cur[16], z_acc[16], a_cur[16], a_acc[16];\n"
        "        uint idx_i = 0u;\n"
        "        for (uint e = lid; e < elems_z; e += 128u, idx_i++) {\n"
        "            uint m = e / D, d = e % D;\n"
        "            float zv = 0.0f;\n"
        "            if (m < valid_m) {\n"
        "                zv = z0_buf[ulong(b0 + m) * D + d];\n"
        "                float tv = tgt_buf[ulong(b0 + m) * D + d];\n"
        "                if (!isfinite(zv) || !isfinite(tv)) record_err(err_buf, 1u);\n"
        "                else if (fabs(zv) > ODE_MAX_STATE_VAL || fabs(tv) > ODE_MAX_STATE_VAL) record_err(err_buf, 2u);\n"
        "            }\n"
        "            z_cur[idx_i] = zv;\n"
        "        }\n"
        "        // Forward O(1)-memory pass\n"
        "        for (uint st = 0u; st < N; st++) {\n"
        "            float t_base = fma(float(st), dt, P.t0);\n"
        "            uint n_stg = (P.scheme == 0u) ? 4u : 2u;\n"
        "            for (uint k = 0u; k < idx_i; k++) z_acc[k] = 0.0f;\n"
        "            for (uint s = 0u; s < n_stg; s++) {\n"
        "                float t_s = (s == 0u) ? t_base : ((s == 3u) ? (t_base + dt) : (t_base + 0.5f * dt));\n"
        "                for (uint k = 0u, e = lid; e < elems_z; e += 128u, k++) {\n"
        "                    uint m = e / D, d = e % D;\n"
        "                    float zs = (s == 0u) ? z_cur[k] : ((s == 3u) ? fma(dt, tg_tmp[m * STRIDE + d], z_cur[k])\n"
        "                                                                  : fma(0.5f * dt, tg_tmp[m * STRIDE + d], z_cur[k]));\n"
        "                    tg_z[m * STRIDE + d] = zs;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                sgm_mm_nt<BM, STRIDE>(tg_z, w1, tg_h, D, H, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint e = lid; e < elems_h; e += 128u) {\n"
        "                    uint m = e / H, j = e % H;\n"
        "                    tg_h[m * STRIDE + j] = ode_tanh(tg_h[m * STRIDE + j] + fma(wt[j], t_s, b1[j]));\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                sgm_mm_nt<BM, STRIDE>(tg_h, w2, tg_tmp, H, D, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float w_rk = (P.scheme == 0u) ? ((s == 0u || s == 3u) ? (dt / 6.0f) : (dt / 3.0f))\n"
        "                                              : ((s == 1u) ? dt : 0.0f);\n"
        "                for (uint k = 0u, e = lid; e < elems_z; e += 128u, k++) {\n"
        "                    uint m = e / D, d = e % D;\n"
        "                    float fz = tg_tmp[m * STRIDE + d] + b2[d];\n"
        "                    tg_tmp[m * STRIDE + d] = fz;\n"
        "                    if (w_rk != 0.0f) z_acc[k] = fma(w_rk, fz, z_acc[k]);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            for (uint k = 0u; k < idx_i; k++) z_cur[k] += z_acc[k];\n"
        "        }\n"
        "        // Terminal output, loss & initial adjoint a(t1)\n"
        "        for (uint k = 0u, e = lid; e < elems_z; e += 128u, k++) {\n"
        "            uint m = e / D, d = e % D;\n"
        "            float av = 0.0f;\n"
        "            if (m < valid_m) {\n"
        "                float zf = z_cur[k];\n"
        "                if (!isfinite(zf)) record_err(err_buf, 1u);\n"
        "                else if (fabs(zf) > ODE_MAX_STATE_VAL) record_err(err_buf, 2u);\n"
        "                z1_buf[ulong(b0 + m) * D + d] = zf;\n"
        "                float diff = zf - tgt_buf[ulong(b0 + m) * D + d];\n"
        "                loss_acc = df_two_sum(loss_acc, float2(0.5f * diff * diff, 0.0f));\n"
        "                av = diff * inv_bd;\n"
        "            }\n"
        "            a_cur[k] = av;\n"
        "        }\n"
        "        // Backward augmented adjoint pass (O(1) activation memory)\n"
        "        for (int st = int(N) - 1; st >= 0; st--) {\n"
        "            float t_hi  = fma(float(st + 1), dt, P.t0);\n"
        "            float t_mid = fma(float(st) + 0.5f, dt, P.t0);\n"
        "            float t_lo  = fma(float(st), dt, P.t0);\n"
        "            uint n_stg = (P.scheme == 0u) ? 4u : 2u;\n"
        "            for (uint k = 0u; k < idx_i; k++) { z_acc[k] = 0.0f; a_acc[k] = 0.0f; }\n"
        "            for (uint s = 0u; s < n_stg; s++) {\n"
        "                float t_s = (s == 0u) ? t_hi : ((s == 3u) ? t_lo : t_mid);\n"
        "                float w_g = (P.scheme == 0u) ? ((s == 0u || s == 3u) ? (dt / 6.0f) : (dt / 3.0f))\n"
        "                                             : ((s == 1u) ? dt : 0.0f);\n"
        "                float w_rk = (P.scheme == 0u) ? ((s == 0u || s == 3u) ? (h_bwd / 6.0f) : (h_bwd / 3.0f))\n"
        "                                              : ((s == 1u) ? h_bwd : 0.0f);\n"
        "                for (uint k = 0u, e = lid; e < elems_z; e += 128u, k++) {\n"
        "                    uint m = e / D, d = e % D;\n"
        "                    float zs = (s == 0u) ? z_cur[k] : ((s == 3u) ? fma(h_bwd, tg_tmp[m * STRIDE + d], z_cur[k])\n"
        "                                                                  : fma(0.5f * h_bwd, tg_tmp[m * STRIDE + d], z_cur[k]));\n"
        "                    float as_v = (s == 0u) ? a_cur[k] : ((s == 3u) ? fma(h_bwd, tg_h[m * STRIDE + d], a_cur[k])\n"
        "                                                                    : fma(0.5f * h_bwd, tg_h[m * STRIDE + d], a_cur[k]));\n"
        "                    tg_z[m * STRIDE + d] = (m < valid_m) ? zs : 0.0f;\n"
        "                    tg_a[m * STRIDE + d] = (m < valid_m) ? as_v : 0.0f;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                // 1) h = tanh(z * W1^T + wt*t + b1)\n"
        "                sgm_mm_nt<BM, STRIDE>(tg_z, w1, tg_h, D, H, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint e = lid; e < elems_h; e += 128u) {\n"
        "                    uint m = e / H, j = e % H;\n"
        "                    tg_h[m * STRIDE + j] = (m < valid_m) ? ode_tanh(tg_h[m * STRIDE + j] + fma(wt[j], t_s, b1[j])) : 0.0f;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                // 2) dW2 += w_g * (a^T * h), db2 += w_g * sum(a)\n"
        "                if (w_g != 0.0f) {\n"
        "                    sgm_grad_tn_acc<BM, STRIDE>(tg_a, tg_h, tg_sg4, dw2, D, H, w_g, sgid, sgl);\n"
        "                    for (uint d = lid; d < D; d += 128u) {\n"
        "                        float s_a = 0.0f;\n"
        "                        for (uint m = 0u; m < valid_m; m++) s_a += tg_a[m * STRIDE + d];\n"
        "                        db2[d] = df_two_sum(db2[d], float2(w_g * s_a, 0.0f));\n"
        "                    }\n"
        "                }\n"
        "                // 3) fz = h * W2^T + b2 -> accumulate into z_acc and keep in registers\n"
        "                sgm_mm_nt<BM, STRIDE>(tg_h, w2, tg_tmp, H, D, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float fz_reg[16];\n"
        "                for (uint k = 0u, e = lid; e < elems_z; e += 128u, k++) {\n"
        "                    uint m = e / D, d = e % D;\n"
        "                    float fz = tg_tmp[m * STRIDE + d] + b2[d];\n"
        "                    fz_reg[k] = fz;\n"
        "                    if (w_rk != 0.0f) z_acc[k] = fma(w_rk, fz, z_acc[k]);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                // 4) du = (a * W2) * (1 - h^2) into tg_tmp\n"
        "                sgm_mm_nn<BM, STRIDE>(tg_a, w2, tg_tmp, D, H, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint e = lid; e < elems_h; e += 128u) {\n"
        "                    uint m = e / H, j = e % H;\n"
        "                    float hv = tg_h[m * STRIDE + j];\n"
        "                    tg_tmp[m * STRIDE + j] = (m < valid_m) ? (tg_tmp[m * STRIDE + j] * (1.0f - hv * hv)) : 0.0f;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                // 5) dW1 += w_g * (du^T * z), db1/dwt += w_g * sum(du)\n"
        "                if (w_g != 0.0f) {\n"
        "                    sgm_grad_tn_acc<BM, STRIDE>(tg_tmp, tg_z, tg_sg4, dw1, H, D, w_g, sgid, sgl);\n"
        "                    for (uint j = lid; j < H; j += 128u) {\n"
        "                        float s_u = 0.0f;\n"
        "                        for (uint m = 0u; m < valid_m; m++) s_u += tg_tmp[m * STRIDE + j];\n"
        "                        db1[j] = df_two_sum(db1[j], float2(w_g * s_u, 0.0f));\n"
        "                        dwt[j] = df_two_sum(dwt[j], float2((w_g * t_s) * s_u, 0.0f));\n"
        "                    }\n"
        "                }\n"
        "                // 6) fa = -(du * W1) into tg_h (and store fz_reg into tg_tmp for next stage)\n"
        "                sgm_mm_nn<BM, STRIDE>(tg_tmp, w1, tg_h, H, D, sgid);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint k = 0u, e = lid; e < elems_z; e += 128u, k++) {\n"
        "                    uint m = e / D, d = e % D;\n"
        "                    float fa = -tg_h[m * STRIDE + d];\n"
        "                    tg_h[m * STRIDE + d] = fa;\n"
        "                    tg_tmp[m * STRIDE + d] = fz_reg[k];\n"
        "                    if (w_rk != 0.0f) a_acc[k] = fma(w_rk, fa, a_acc[k]);\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            for (uint k = 0u; k < idx_i; k++) {\n"
        "                z_cur[k] += z_acc[k];\n"
        "                a_cur[k] += a_acc[k];\n"
        "            }\n"
        "        }\n"
        "        // Write dz0 = a(t0)\n"
        "        for (uint k = 0u, e = lid; e < elems_z; e += 128u, k++) {\n"
        "            uint m = e / D, d = e % D;\n"
        "            if (m < valid_m) {\n"
        "                if (!isfinite(a_cur[k])) record_err(err_buf, 1u);\n"
        "                if (P.has_dz0) dz0_buf[ulong(b0 + m) * D + d] = a_cur[k];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    // Reduce loss_acc across 128 threads (4 simdgroups) in 48-bit TwoSum\n"
        "    if (lid < 4u) tg_l[lid] = float2(0.0f, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float2 sl = simd_two_sum(loss_acc);\n"
        "    if (sgl == 0u) tg_l[sgid] = sl;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 tot = df_two_sum(df_two_sum(tg_l[0], tg_l[1]), df_two_sum(tg_l[2], tg_l[3]));\n"
        "        part_loss[tgid] = tot;\n"
        "    }\n"
        "}\n"
        "kernel void ode_adjoint_sgm64_f32(\n"
        "    device const float *z0_buf [[buffer(0)]], device const float *tgt_buf [[buffer(1)]],\n"
        "    device const float *w_buf [[buffer(2)]], device float *z1_buf [[buffer(3)]],\n"
        "    device float *dz0_buf [[buffer(4)]], device float2 *part_dw [[buffer(5)]],\n"
        "    device float2 *part_loss [[buffer(6)]], device atomic_uint *err_buf [[buffer(7)]],\n"
        "    constant AdjP &P [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]], uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float tg_z[16 * 64], tg_h[16 * 64], tg_a[16 * 64], tg_tmp[16 * 64], tg_sg4[4 * 64];\n"
        "    threadgroup float2 tg_l[4];\n"
        "    adjoint_sgm_impl<16u, 64u>(z0_buf, tgt_buf, w_buf, z1_buf, dz0_buf, part_dw,\n"
        "                               part_loss, err_buf, P, tgid, lid, sgid, sgl,\n"
        "                               tg_z, tg_h, tg_a, tg_tmp, tg_sg4, tg_l);\n"
        "}\n"
        "kernel void ode_adjoint_sgm128_f32(\n"
        "    device const float *z0_buf [[buffer(0)]], device const float *tgt_buf [[buffer(1)]],\n"
        "    device const float *w_buf [[buffer(2)]], device float *z1_buf [[buffer(3)]],\n"
        "    device float *dz0_buf [[buffer(4)]], device float2 *part_dw [[buffer(5)]],\n"
        "    device float2 *part_loss [[buffer(6)]], device atomic_uint *err_buf [[buffer(7)]],\n"
        "    constant AdjP &P [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]], uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float tg_z[8 * 128], tg_h[8 * 128], tg_a[8 * 128], tg_tmp[8 * 128], tg_sg4[4 * 64];\n"
        "    threadgroup float2 tg_l[4];\n"
        "    adjoint_sgm_impl<8u, 128u>(z0_buf, tgt_buf, w_buf, z1_buf, dz0_buf, part_dw,\n"
        "                               part_loss, err_buf, P, tgid, lid, sgid, sgl,\n"
        "                               tg_z, tg_h, tg_a, tg_tmp, tg_sg4, tg_l);\n"
        "}\n"
        "\n"
        "// General arbitrary (D <= 256, H <= 256) O(1)-memory Neural-ODE Adjoint kernel\n"
        "// (1 TG per subset of samples, zero TG limit, exact 48-bit TwoSum partials).\n"
        "static inline void adj_gen_fwd(uint D, uint H, float t, thread const float *z,\n"
        "                               device const float *w1, device const float *wt,\n"
        "                               device const float *b1, device const float *w2,\n"
        "                               device const float *b2, thread float *ha, thread float *fz) {\n"
        "    for (uint j = 0u; j < H; j++) {\n"
        "        float acc = fma(wt[j], t, b1[j]);\n"
        "        device const float *row = w1 + ulong(j) * D;\n"
        "        for (uint c = 0u; c < D; c++) acc = fma(row[c], z[c], acc);\n"
        "        ha[j] = ode_tanh(acc);\n"
        "    }\n"
        "    for (uint i = 0u; i < D; i++) {\n"
        "        float acc = b2[i];\n"
        "        device const float *row = w2 + ulong(i) * H;\n"
        "        for (uint j = 0u; j < H; j++) acc = fma(row[j], ha[j], acc);\n"
        "        fz[i] = acc;\n"
        "    }\n"
        "}\n"
        "static inline void adj_gen_aug(\n"
        "    uint D, uint H, float t, float wg, thread const float *z, thread const float *a,\n"
        "    device const float *w1, device const float *wt, device const float *b1,\n"
        "    device const float *w2, device const float *b2,\n"
        "    thread float *ha, thread float *du, thread float *fz, thread float *fa,\n"
        "    device float2 *dw1, device float2 *dwt, device float2 *db1,\n"
        "    device float2 *dw2, device float2 *db2) {\n"
        "    adj_gen_fwd(D, H, t, z, w1, wt, b1, w2, b2, ha, fz);\n"
        "    for (uint j = 0u; j < H; j++) {\n"
        "        float s = 0.0f;\n"
        "        for (uint i = 0u; i < D; i++) s = fma(w2[ulong(i) * H + j], a[i], s);\n"
        "        du[j] = s * (1.0f - ha[j] * ha[j]);\n"
        "    }\n"
        "    for (uint i = 0u; i < D; i++) {\n"
        "        float s = 0.0f;\n"
        "        for (uint j = 0u; j < H; j++) s = fma(w1[ulong(j) * D + i], du[j], s);\n"
        "        fa[i] = -s;\n"
        "    }\n"
        "    if (wg != 0.0f) {\n"
        "        for (uint i = 0u; i < D; i++) {\n"
        "            float ai = wg * a[i];\n"
        "            db2[i] = df_two_sum(db2[i], float2(ai, 0.0f));\n"
        "            device float2 *row = dw2 + ulong(i) * H;\n"
        "            for (uint j = 0u; j < H; j++) row[j] = df_two_sum(row[j], float2(ai * ha[j], 0.0f));\n"
        "        }\n"
        "        float wgt = wg * t;\n"
        "        for (uint j = 0u; j < H; j++) {\n"
        "            float dj = du[j];\n"
        "            db1[j] = df_two_sum(db1[j], float2(wg * dj, 0.0f));\n"
        "            dwt[j] = df_two_sum(dwt[j], float2(wgt * dj, 0.0f));\n"
        "            float sdj = wg * dj;\n"
        "            device float2 *row = dw1 + ulong(j) * D;\n"
        "            for (uint i = 0u; i < D; i++) row[i] = df_two_sum(row[i], float2(sdj * z[i], 0.0f));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void ode_adjoint_gen_f32(\n"
        "    device const float *z0_buf [[buffer(0)]], device const float *tgt_buf [[buffer(1)]],\n"
        "    device const float *w_buf [[buffer(2)]], device float *z1_buf [[buffer(3)]],\n"
        "    device float *dz0_buf [[buffer(4)]], device float2 *part_dw [[buffer(5)]],\n"
        "    device float2 *part_loss [[buffer(6)]], device atomic_uint *err_buf [[buffer(7)]],\n"
        "    constant AdjP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_tgs) return;\n"
        "    const uint D = P.dim, H = P.hidden_dim, N = P.n_steps, np = P.n_params;\n"
        "    const float dt = P.dt, h_bwd = -dt;\n"
        "    const float inv_bd = 1.0f / (float(P.total_batch) * float(D));\n"
        "    device const float *w1 = w_buf;\n"
        "    device const float *wt = w1 + ulong(H) * D;\n"
        "    device const float *b1 = wt + H;\n"
        "    device const float *w2 = b1 + H;\n"
        "    device const float *b2 = w2 + ulong(D) * H;\n"
        "    device float2 *my_dw = part_dw + ulong(gid) * ulong(np);\n"
        "    device float2 *dw1 = my_dw;\n"
        "    device float2 *dwt = dw1 + ulong(H) * D;\n"
        "    device float2 *db1 = dwt + H;\n"
        "    device float2 *dw2 = db1 + H;\n"
        "    device float2 *db2 = dw2 + ulong(D) * H;\n"
        "    for (uint i = 0u; i < np; i++) my_dw[i] = float2(0.0f, 0.0f);\n"
        "    if (gid == 0u) {\n"
        "        for (uint i = 0u; i < np; i++) {\n"
        "            float wi = w_buf[i];\n"
        "            if (!isfinite(wi)) record_err(err_buf, 1u);\n"
        "            else if (fabs(wi) > ODE_MAX_PARAM_VAL) record_err(err_buf, 2u);\n"
        "        }\n"
        "    }\n"
        "    float z[256], a[256], zt[256], at[256], kz1[256], kz2[256], kz3[256], kz4[256];\n"
        "    float ka1[256], ka2[256], ka3[256], ka4[256], ha[256], du[256];\n"
        "    float2 loss_acc = float2(0.0f, 0.0f);\n"
        "    for (uint local_b = gid; local_b < P.b_count; local_b += P.n_tgs) {\n"
        "        uint b = P.b_start + local_b;\n"
        "        ulong bo = ulong(b) * D;\n"
        "        uint bad = 0u;\n"
        "        for (uint i = 0u; i < D; i++) {\n"
        "            z[i] = z0_buf[bo + i];\n"
        "            float tv = tgt_buf[bo + i];\n"
        "            if (!isfinite(z[i]) || !isfinite(tv)) { bad = 1u; break; }\n"
        "            if (fabs(z[i]) > ODE_MAX_STATE_VAL || fabs(tv) > ODE_MAX_STATE_VAL) bad = 2u;\n"
        "        }\n"
        "        if (bad != 0u) { record_err(err_buf, bad); continue; }\n"
        "        for (uint st = 0u; st < N; st++) {\n"
        "            float t = fma(float(st), dt, P.t0);\n"
        "            if (P.scheme == 0u) {\n"
        "                adj_gen_fwd(D, H, t, z, w1, wt, b1, w2, b2, ha, kz1);\n"
        "                for (uint i = 0u; i < D; i++) zt[i] = fma(0.5f * dt, kz1[i], z[i]);\n"
        "                adj_gen_fwd(D, H, t + 0.5f * dt, zt, w1, wt, b1, w2, b2, ha, kz2);\n"
        "                for (uint i = 0u; i < D; i++) zt[i] = fma(0.5f * dt, kz2[i], z[i]);\n"
        "                adj_gen_fwd(D, H, t + 0.5f * dt, zt, w1, wt, b1, w2, b2, ha, kz3);\n"
        "                for (uint i = 0u; i < D; i++) zt[i] = fma(dt, kz3[i], z[i]);\n"
        "                adj_gen_fwd(D, H, t + dt, zt, w1, wt, b1, w2, b2, ha, kz4);\n"
        "                float dt6 = dt * (1.0f / 6.0f);\n"
        "                for (uint i = 0u; i < D; i++) z[i] = fma(dt6, kz1[i] + 2.0f * (kz2[i] + kz3[i]) + kz4[i], z[i]);\n"
        "            } else {\n"
        "                adj_gen_fwd(D, H, t, z, w1, wt, b1, w2, b2, ha, kz1);\n"
        "                for (uint i = 0u; i < D; i++) zt[i] = fma(0.5f * dt, kz1[i], z[i]);\n"
        "                adj_gen_fwd(D, H, t + 0.5f * dt, zt, w1, wt, b1, w2, b2, ha, kz2);\n"
        "                for (uint i = 0u; i < D; i++) z[i] = fma(dt, kz2[i], z[i]);\n"
        "            }\n"
        "        }\n"
        "        for (uint i = 0u; i < D; i++) {\n"
        "            if (!isfinite(z[i])) { bad = 1u; break; }\n"
        "            if (fabs(z[i]) > ODE_MAX_STATE_VAL) bad = 2u;\n"
        "        }\n"
        "        if (bad != 0u) { record_err(err_buf, bad); continue; }\n"
        "        for (uint i = 0u; i < D; i++) {\n"
        "            z1_buf[bo + i] = z[i];\n"
        "            float diff = z[i] - tgt_buf[bo + i];\n"
        "            loss_acc = df_two_sum(loss_acc, float2(0.5f * diff * diff, 0.0f));\n"
        "            a[i] = diff * inv_bd;\n"
        "        }\n"
        "        for (int st = int(N) - 1; st >= 0; st--) {\n"
        "            float t_hi = fma(float(st + 1), dt, P.t0);\n"
        "            float t_mid = fma(float(st) + 0.5f, dt, P.t0);\n"
        "            float t_lo = fma(float(st), dt, P.t0);\n"
        "            if (P.scheme == 0u) {\n"
        "                float dt6 = dt * (1.0f / 6.0f), dt3 = dt * (1.0f / 3.0f), hb6 = h_bwd * (1.0f / 6.0f);\n"
        "                adj_gen_aug(D, H, t_hi, dt6, z, a, w1, wt, b1, w2, b2, ha, du, kz1, ka1, dw1, dwt, db1, dw2, db2);\n"
        "                for (uint i = 0u; i < D; i++) { zt[i] = fma(0.5f*h_bwd, kz1[i], z[i]); at[i] = fma(0.5f*h_bwd, ka1[i], a[i]); }\n"
        "                adj_gen_aug(D, H, t_mid, dt3, zt, at, w1, wt, b1, w2, b2, ha, du, kz2, ka2, dw1, dwt, db1, dw2, db2);\n"
        "                for (uint i = 0u; i < D; i++) { zt[i] = fma(0.5f*h_bwd, kz2[i], z[i]); at[i] = fma(0.5f*h_bwd, ka2[i], a[i]); }\n"
        "                adj_gen_aug(D, H, t_mid, dt3, zt, at, w1, wt, b1, w2, b2, ha, du, kz3, ka3, dw1, dwt, db1, dw2, db2);\n"
        "                for (uint i = 0u; i < D; i++) { zt[i] = fma(h_bwd, kz3[i], z[i]); at[i] = fma(h_bwd, ka3[i], a[i]); }\n"
        "                adj_gen_aug(D, H, t_lo, dt6, zt, at, w1, wt, b1, w2, b2, ha, du, kz4, ka4, dw1, dwt, db1, dw2, db2);\n"
        "                for (uint i = 0u; i < D; i++) {\n"
        "                    z[i] = fma(hb6, kz1[i] + 2.0f * (kz2[i] + kz3[i]) + kz4[i], z[i]);\n"
        "                    a[i] = fma(hb6, ka1[i] + 2.0f * (ka2[i] + ka3[i]) + ka4[i], a[i]);\n"
        "                }\n"
        "            } else {\n"
        "                adj_gen_aug(D, H, t_hi, 0.0f, z, a, w1, wt, b1, w2, b2, ha, du, kz1, ka1, dw1, dwt, db1, dw2, db2);\n"
        "                for (uint i = 0u; i < D; i++) { zt[i] = fma(0.5f*h_bwd, kz1[i], z[i]); at[i] = fma(0.5f*h_bwd, ka1[i], a[i]); }\n"
        "                adj_gen_aug(D, H, t_mid, dt, zt, at, w1, wt, b1, w2, b2, ha, du, kz2, ka2, dw1, dwt, db1, dw2, db2);\n"
        "                for (uint i = 0u; i < D; i++) { z[i] = fma(h_bwd, kz2[i], z[i]); a[i] = fma(h_bwd, ka2[i], a[i]); }\n"
        "            }\n"
        "        }\n"
        "        for (uint i = 0u; i < D; i++) {\n"
        "            if (!isfinite(a[i])) record_err(err_buf, 1u);\n"
        "            if (P.has_dz0) dz0_buf[bo + i] = a[i];\n"
        "        }\n"
        "    }\n"
        "    part_loss[gid] = loss_acc;\n"
        "}\n"
        "kernel void ode_adjoint_reduce_f32(\n"
        "    device const float2 *part_dw [[buffer(0)]],\n"
        "    device const float2 *part_loss [[buffer(1)]],\n"
        "    device const uint *err_buf [[buffer(2)]],\n"
        "    device float *dw_out [[buffer(3)]],\n"
        "    device float *loss_out [[buffer(4)]],\n"
        "    device float *sum_out [[buffer(5)]],\n"
        "    constant AdjP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < P.n_params) {\n"
        "        float2 acc = float2(0.0f, 0.0f);\n"
        "        for (uint t = 0u; t < P.n_tgs; t++) {\n"
        "            acc = df_two_sum(acc, part_dw[ulong(t) * P.n_params + gid]);\n"
        "        }\n"
        "        dw_out[gid] = acc.x;\n"
        "    }\n"
        "    if (gid == 0u) {\n"
        "        float2 lsum = float2(0.0f, 0.0f);\n"
        "        for (uint t = 0u; t < P.n_tgs; t++) lsum = df_two_sum(lsum, part_loss[t]);\n"
        "        float2 b_df = df_from_u32(P.total_batch);\n"
        "        float2 d_df = df_from_u32(P.dim);\n"
        "        float2 bd_df = df_mul(b_df, d_df);\n"
        "        float2 mean_l = df_div(lsum, bd_df);\n"
        "        if (P.has_loss) loss_out[0] = mean_l.x;\n"
        "        if (P.has_sum) {\n"
        "            uint ec = err_buf[0];\n"
        "            if (ec == 0u && !isfinite(mean_l.x)) ec = 1u;\n"
        "            sum_out[0] = mean_l.x;\n"
        "            sum_out[1] = lsum.x;\n"
        "            sum_out[2] = b_df.x;\n"
        "            sum_out[3] = (ec == 1u) ? 1.0f : ((ec == 2u) ? 2.0f : 0.0f);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Pillar 4: Zero-Materialization Antithetic Milstein / EM SDE Kernels ----\n"
        "static inline uint check_sde_sys_p(uint sys, float4 p) {\n"
        "    if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z) || !isfinite(p.w)) return 1u;\n"
        "    if (fabs(p.x) > ODE_MAX_PARAM_VAL || fabs(p.y) > ODE_MAX_PARAM_VAL ||\n"
        "        fabs(p.z) > ODE_MAX_PARAM_VAL || fabs(p.w) > ODE_MAX_PARAM_VAL) return 2u;\n"
        "    if (sys == 0u && (p.y < 0.0f || p.z < 0.0f)) return 2u;\n"
        "    if (sys == 1u && (p.x <= 0.0f || p.z < 0.0f || p.w < 0.0f)) return 2u;\n"
        "    if (sys == 2u && (p.x <= 0.0f || p.y <= 0.0f || p.z < 0.0f || p.w < 0.0f)) return 2u;\n"
        "    if (sys == 3u && (p.y < 1.0e-6f || p.z < 0.0f || p.w < 0.0f || !isfinite(1.0f / p.y))) return 2u;\n"
        "    if (sys == 4u && (p.x <= 0.0f || p.y < p.x || p.w < 1.0e-6f || !isfinite(1.0f / p.w))) return 2u;\n"
        "    return 0u;\n"
        "}\n"
        "static inline void sde_step_one(uint sys, uint scheme, uint D, float t,\n"
        "                                float dt, float sdt, float4 p,\n"
        "                                thread float *x, thread const float *z) {\n"
        "    float inv_d = 1.0f / float(D);\n"
        "    if (sys == 0u) {\n"
        "        float mean_x = 0.0f;\n"
        "        if (p.z != 0.0f) { for (uint d = 0u; d < D; d++) mean_x += x[d]; mean_x *= inv_d; }\n"
        "        float hs2 = 0.5f * p.y * p.y;\n"
        "        for (uint d = 0u; d < D; d++) {\n"
        "            float xi = x[d], dw = sdt * z[d];\n"
        "            float drift = p.x * xi + p.z * (mean_x - xi);\n"
        "            float xn = fma(drift, dt, xi) + p.y * xi * dw;\n"
        "            if (scheme == 1u) xn = fma(hs2 * xi, fma(dw, dw, -dt), xn);\n"
        "            x[d] = xn;\n"
        "        }\n"
        "    } else if (sys == 1u) {\n"
        "        float xp[16];\n"
        "        if (p.w != 0.0f) { for (uint d = 0u; d < D; d++) xp[d] = x[d]; }\n"
        "        for (uint d = 0u; d < D; d++) {\n"
        "            float xi = x[d];\n"
        "            float cpl = (p.w != 0.0f) ? (xp[(d + 1u) % D] - xi) : 0.0f;\n"
        "            x[d] = fma(p.x * (p.y - xi) + p.w * cpl, dt, xi) + p.z * sdt * z[d];\n"
        "        }\n"
        "    } else if (sys == 2u) {\n"
        "        float mean_x = 0.0f;\n"
        "        if (p.w != 0.0f) { for (uint d = 0u; d < D; d++) mean_x += max(x[d], 0.0f); mean_x *= inv_d; }\n"
        "        float qs2 = 0.25f * p.z * p.z;\n"
        "        for (uint d = 0u; d < D; d++) {\n"
        "            float xp = max(x[d], 0.0f), dw = sdt * z[d];\n"
        "            float drift = p.x * (p.y - xp) + p.w * (mean_x - xp);\n"
        "            float xn = fma(drift, dt, x[d]) + p.z * precise::sqrt(xp) * dw;\n"
        "            if (scheme == 1u) xn = fma(qs2, fma(dw, dw, -dt), xn);\n"
        "            x[d] = max(xn, 0.0f);\n"
        "        }\n"
        "    } else if (sys == 3u) {\n"
        "        float xp[16];\n"
        "        if (p.w != 0.0f) { for (uint d = 0u; d < D; d++) xp[d] = x[d]; }\n"
        "        float a2 = p.x * p.x, inv_g = 1.0f / p.y;\n"
        "        for (uint d = 0u; d < D; d++) {\n"
        "            float xi = x[d], cpl = 0.0f;\n"
        "            if (p.w != 0.0f && D > 1u) cpl = xp[(d + 1u) % D] + xp[(d + D - 1u) % D] - 2.0f * xi;\n"
        "            float drift = -inv_g * xi * (xi * xi - a2) + p.w * cpl;\n"
        "            x[d] = fma(drift, dt, xi) + p.z * sdt * z[d];\n"
        "        }\n"
        "    } else {\n"
        "        float sr = clamp(1.0f - t, 0.0f, 1.0f);\n"
        "        float beta = p.x + (p.y - p.x) * sr;\n"
        "        float int_b = p.x * sr + 0.5f * (p.y - p.x) * sr * sr;\n"
        "        float abar = ode_exp(-int_b);\n"
        "        float vt = max(abar * p.w * p.w + (1.0f - abar), 1.0e-4f);\n"
        "        float inv_v = 1.0f / vt;\n"
        "        float mt = precise::sqrt(abar) * p.z;\n"
        "        float gs = precise::sqrt(beta) * sdt;\n"
        "        for (uint d = 0u; d < D; d++) {\n"
        "            float xi = x[d];\n"
        "            float score = -(xi - mt) * inv_v;\n"
        "            x[d] = fma(0.5f * beta * xi + beta * score, dt, xi) + gs * z[d];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "template <uint MAXD>\n"
        "static inline void ode_sde_impl(\n"
        "    device const float *x0_buf, device const float *sp_buf,\n"
        "    device float *x_out, device float2 *part_dx, device float2 *part_dxdx,\n"
        "    device atomic_uint *err_buf, constant SdeP &P,\n"
        "    uint tgid, uint lid, uint sgid, uint sgl,\n"
        "    threadgroup float2 *tg_r) {\n"
        "    const uint D = P.dim;\n"
        "    float4 sp = float4(sp_buf[0], sp_buf[1], sp_buf[2], sp_buf[3]);\n"
        "    uint init_bad = check_sde_sys_p(P.system, sp);\n"
        "    float x0[MAXD];\n"
        "    for (uint d = 0u; d < D; d++) {\n"
        "        x0[d] = x0_buf[d];\n"
        "        if (!isfinite(x0[d])) init_bad = 1u;\n"
        "        else if (fabs(x0[d]) > ODE_MAX_STATE_VAL && init_bad == 0u) init_bad = 2u;\n"
        "    }\n"
        "    if (init_bad != 0u && tgid == 0u && lid == 0u) record_err(err_buf, init_bad);\n"
        "    float2 s_dx[MAXD];\n"
        "    float2 s_dxdx[MAXD * MAXD];\n"
        "    for (uint d = 0u; d < D; d++) s_dx[d] = float2(0.0f, 0.0f);\n"
        "    const bool need_cov = (P.has_cov != 0u || P.write_stats == 0u);\n"
        "    const uint n_cov = need_cov ? (D * D) : 1u;\n"
        "    for (uint k = 0u; k < n_cov; k++) s_dxdx[k] = float2(0.0f, 0.0f);\n"
        "    const bool anti = (P.anti != 0u);\n"
        "    const uint n_grp = anti ? (P.p_count >> 1) : P.p_count;\n"
        "    const uint base_g = anti ? (P.p_start >> 1) : P.p_start;\n"
        "    const uint stride = P.n_tgs * 256u;\n"
        "    const uint n_ch = (D + 3u) >> 2;\n"
        "    if (init_bad == 0u) {\n"
        "        for (uint u = tgid * 256u + lid; u < n_grp; u += stride) {\n"
        "            uint g_idx = base_g + u;\n"
        "            float xp[MAXD], xm[MAXD], zp[MAXD], zm[MAXD];\n"
        "            for (uint d = 0u; d < D; d++) { xp[d] = x0[d]; if (anti) xm[d] = x0[d]; }\n"
        "            for (uint st = 0u; st < P.n_steps; st++) {\n"
        "                float t = fma(float(st), P.dt, P.t0);\n"
        "                for (uint ch = 0u; ch < n_ch; ch++) {\n"
        "                    float4 n4 = ode_philox_normals4(g_idx, st, ch, P.seed_lo, P.seed_hi);\n"
        "                    uint b4 = ch * 4u;\n"
        "                    if (b4 + 0u < D) { zp[b4+0u] = n4.x; if (anti) zm[b4+0u] = -n4.x; }\n"
        "                    if (b4 + 1u < D) { zp[b4+1u] = n4.y; if (anti) zm[b4+1u] = -n4.y; }\n"
        "                    if (b4 + 2u < D) { zp[b4+2u] = n4.z; if (anti) zm[b4+2u] = -n4.z; }\n"
        "                    if (b4 + 3u < D) { zp[b4+3u] = n4.w; if (anti) zm[b4+3u] = -n4.w; }\n"
        "                }\n"
        "                sde_step_one(P.system, P.scheme, D, t, P.dt, P.sdt, sp, xp, zp);\n"
        "                if (anti) sde_step_one(P.system, P.scheme, D, t, P.dt, P.sdt, sp, xm, zm);\n"
        "            }\n"
        "            uint bad = 0u;\n"
        "            for (uint d = 0u; d < D; d++) {\n"
        "                if (!isfinite(xp[d]) || (anti && !isfinite(xm[d]))) { bad = 1u; break; }\n"
        "                if (fabs(xp[d]) > ODE_MAX_STATE_VAL || (anti && fabs(xm[d]) > ODE_MAX_STATE_VAL)) bad = 2u;\n"
        "            }\n"
        "            if (bad != 0u) { record_err(err_buf, bad); continue; }\n"
        "            uint pid0 = anti ? (g_idx * 2u) : g_idx;\n"
        "            float dxp[MAXD];\n"
        "            for (uint d = 0u; d < D; d++) {\n"
        "                if (P.has_xout) x_out[ulong(pid0) * D + d] = xp[d];\n"
        "                dxp[d] = xp[d] - x0[d];\n"
        "                s_dx[d] = df_two_sum(s_dx[d], float2(dxp[d], 0.0f));\n"
        "            }\n"
        "            if (need_cov) {\n"
        "                for (uint a = 0u; a < D; a++) {\n"
        "                    for (uint b = 0u; b < D; b++) {\n"
        "                        float p_ab = dxp[a] * dxp[b];\n"
        "                        float e_ab = fma(dxp[a], dxp[b], -p_ab);\n"
        "                        s_dxdx[a * D + b] = df_two_sum(s_dxdx[a * D + b], float2(p_ab, e_ab));\n"
        "                    }\n"
        "                }\n"
        "            } else {\n"
        "                float p0 = dxp[0] * dxp[0];\n"
        "                float e0 = fma(dxp[0], dxp[0], -p0);\n"
        "                s_dxdx[0] = df_two_sum(s_dxdx[0], float2(p0, e0));\n"
        "            }\n"
        "            if (anti) {\n"
        "                uint pid1 = pid0 + 1u;\n"
        "                float dxm[MAXD];\n"
        "                for (uint d = 0u; d < D; d++) {\n"
        "                    if (P.has_xout) x_out[ulong(pid1) * D + d] = xm[d];\n"
        "                    dxm[d] = xm[d] - x0[d];\n"
        "                    s_dx[d] = df_two_sum(s_dx[d], float2(dxm[d], 0.0f));\n"
        "                }\n"
        "                if (need_cov) {\n"
        "                    for (uint a = 0u; a < D; a++) {\n"
        "                        for (uint b = 0u; b < D; b++) {\n"
        "                            float p_ab = dxm[a] * dxm[b];\n"
        "                            float e_ab = fma(dxm[a], dxm[b], -p_ab);\n"
        "                            s_dxdx[a * D + b] = df_two_sum(s_dxdx[a * D + b], float2(p_ab, e_ab));\n"
        "                        }\n"
        "                    }\n"
        "                } else {\n"
        "                    float p0 = dxm[0] * dxm[0];\n"
        "                    float e0 = fma(dxm[0], dxm[0], -p0);\n"
        "                    s_dxdx[0] = df_two_sum(s_dxdx[0], float2(p0, e0));\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint d = 0u; d < D; d++) {\n"
        "        if (lid < 8u) tg_r[lid] = float2(0.0f, 0.0f);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 sv = simd_two_sum(s_dx[d]);\n"
        "        if (sgl == 0u) tg_r[sgid] = sv;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 0u) {\n"
        "            float2 tot = float2(0.0f, 0.0f);\n"
        "            for (uint s = 0u; s < 8u; s++) tot = df_two_sum(tot, tg_r[s]);\n"
        "            part_dx[ulong(tgid) * D + d] = tot;\n"
        "        }\n"
        "    }\n"
        "    for (uint k = 0u; k < n_cov; k++) {\n"
        "        if (lid < 8u) tg_r[lid] = float2(0.0f, 0.0f);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float2 sv = simd_two_sum(s_dxdx[k]);\n"
        "        if (sgl == 0u) tg_r[sgid] = sv;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 0u) {\n"
        "            float2 tot = float2(0.0f, 0.0f);\n"
        "            for (uint s = 0u; s < 8u; s++) tot = df_two_sum(tot, tg_r[s]);\n"
        "            part_dxdx[ulong(tgid) * ulong(D * D) + k] = tot;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void ode_sde_d4_f32(\n"
        "    device const float *x0_buf [[buffer(0)]], device const float *sp_buf [[buffer(1)]],\n"
        "    device float *x_out [[buffer(2)]], device float2 *part_dx [[buffer(3)]],\n"
        "    device float2 *part_dxdx [[buffer(4)]], device atomic_uint *err_buf [[buffer(5)]],\n"
        "    constant SdeP &P [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 tg_r[8];\n"
        "    ode_sde_impl<4u>(x0_buf, sp_buf, x_out, part_dx, part_dxdx, err_buf, P, tgid, lid, sgid, sgl, tg_r);\n"
        "}\n"
        "kernel void ode_sde_f32(\n"
        "    device const float *x0_buf [[buffer(0)]], device const float *sp_buf [[buffer(1)]],\n"
        "    device float *x_out [[buffer(2)]], device float2 *part_dx [[buffer(3)]],\n"
        "    device float2 *part_dxdx [[buffer(4)]], device atomic_uint *err_buf [[buffer(5)]],\n"
        "    constant SdeP &P [[buffer(6)]], uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 tg_r[8];\n"
        "    ode_sde_impl<16u>(x0_buf, sp_buf, x_out, part_dx, part_dxdx, err_buf, P, tgid, lid, sgid, sgl, tg_r);\n"
        "}\n"
        "kernel void ode_sde_reduce_f32(\n"
        "    device const float *x0_buf [[buffer(0)]],\n"
        "    device const float2 *part_dx [[buffer(1)]],\n"
        "    device const float2 *part_dxdx [[buffer(2)]],\n"
        "    device const uint *err_buf [[buffer(3)]],\n"
        "    device float *mean_out [[buffer(4)]],\n"
        "    device float *cov_out [[buffer(5)]],\n"
        "    device float *sum_out [[buffer(6)]],\n"
        "    device float2 *hetero_dx_out [[buffer(7)]],\n"
        "    device float2 *hetero_dxdx_out [[buffer(8)]],\n"
        "    constant SdeP &P [[buffer(9)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u) return;\n"
        "    const uint D = P.dim;\n"
        "    float2 gdx[16];\n"
        "    for (uint d = 0u; d < D; d++) {\n"
        "        float2 acc = float2(0.0f, 0.0f);\n"
        "        for (uint t = 0u; t < P.n_tgs; t++) acc = df_two_sum(acc, part_dx[ulong(t) * D + d]);\n"
        "        gdx[d] = acc;\n"
        "    }\n"
        "    if (P.write_stats == 0u) {\n"
        "        for (uint d = 0u; d < D; d++) hetero_dx_out[d] = gdx[d];\n"
        "        for (uint k = 0u; k < D * D; k++) {\n"
        "            float2 acc = float2(0.0f, 0.0f);\n"
        "            for (uint t = 0u; t < P.n_tgs; t++) acc = df_two_sum(acc, part_dxdx[ulong(t) * ulong(D * D) + k]);\n"
        "            hetero_dxdx_out[k] = acc;\n"
        "        }\n"
        "        if (P.has_sum) {\n"
        "            uint ec = err_buf[0];\n"
        "            sum_out[0] = 0.0f; sum_out[1] = 0.0f; sum_out[2] = df_from_u32(P.p_count).x;\n"
        "            sum_out[3] = (ec == 1u) ? 1.0f : ((ec == 2u) ? 2.0f : 0.0f);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    float2 n_df = df_from_u32(P.total_paths);\n"
        "    float2 mdx[16];\n"
        "    for (uint d = 0u; d < D; d++) {\n"
        "        mdx[d] = df_div(gdx[d], n_df);\n"
        "        float2 m_tot = df_two_sum(float2(x0_buf[d], 0.0f), mdx[d]);\n"
        "        mean_out[d] = m_tot.x;\n"
        "    }\n"
        "    float var0 = 0.0f;\n"
        "    if (P.has_cov) {\n"
        "        for (uint a = 0u; a < D; a++) {\n"
        "            for (uint b = 0u; b < D; b++) {\n"
        "                float2 acc = float2(0.0f, 0.0f);\n"
        "                uint k = a * D + b;\n"
        "                for (uint t = 0u; t < P.n_tgs; t++) acc = df_two_sum(acc, part_dxdx[ulong(t) * ulong(D * D) + k]);\n"
        "                float2 cv = df_sub(df_div(acc, n_df), df_mul(mdx[a], mdx[b]));\n"
        "                float cval = (a == b && cv.x < 0.0f) ? 0.0f : cv.x;\n"
        "                cov_out[k] = cval;\n"
        "                if (a == 0u && b == 0u) var0 = cval;\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        float2 acc = float2(0.0f, 0.0f);\n"
        "        for (uint t = 0u; t < P.n_tgs; t++) acc = df_two_sum(acc, part_dxdx[ulong(t) * ulong(D * D)]);\n"
        "        float2 cv = df_sub(df_div(acc, n_df), df_mul(mdx[0], mdx[0]));\n"
        "        var0 = (cv.x < 0.0f) ? 0.0f : cv.x;\n"
        "    }\n"
        "    if (P.has_sum) {\n"
        "        uint ec = err_buf[0];\n"
        "        sum_out[0] = mean_out[0];\n"
        "        sum_out[1] = var0;\n"
        "        sum_out[2] = n_df.x;\n"
        "        sum_out[3] = (ec == 1u) ? 1.0f : ((ec == 2u) ? 2.0f : 0.0f);\n"
        "    }\n"
        "}\n";
}

static NSString *ode_metal_source(void)
{
    return [NSString stringWithFormat:@"%@%@%@", ode_metal_source_part1(),
                                      ode_metal_source_part2(),
                                      ode_metal_source_part3()];
}

// ---------------------------------------------------------------------------
// Per-Device Shader & Pipeline Cache (ARC-Safe Partial Cleanup)
// ---------------------------------------------------------------------------

typedef struct ode_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> finalize_summary;
    id<MTLComputePipelineState> rk45_kepler4;
    id<MTLComputePipelineState> rk45_lorenz3;
    id<MTLComputePipelineState> rk45_gen;
    id<MTLComputePipelineState> stiff_small;
    id<MTLComputePipelineState> stiff_sg16;
    id<MTLComputePipelineState> stiff_sg32;
    id<MTLComputePipelineState> adj_sgm64;
    id<MTLComputePipelineState> adj_sgm128;
    id<MTLComputePipelineState> adj_gen;
    id<MTLComputePipelineState> adj_reduce;
    id<MTLComputePipelineState> sde_d4;
    id<MTLComputePipelineState> sde_gen;
    id<MTLComputePipelineState> sde_reduce;
    struct ode_gpu_cache *next;
} ode_gpu_cache;

static pthread_mutex_t g_ode_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static ode_gpu_cache *g_ode_cache_head = NULL;

static void clear_ode_cache(ode_gpu_cache *n)
{
    n->dev = nil;
    n->lib = nil;
    n->ro_dummy = nil;
    n->zero_u32 = nil;
    n->finalize_summary = nil;
    n->rk45_kepler4 = nil;
    n->rk45_lorenz3 = nil;
    n->rk45_gen = nil;
    n->stiff_small = nil;
    n->stiff_sg16 = nil;
    n->stiff_sg32 = nil;
    n->adj_sgm64 = nil;
    n->adj_sgm128 = nil;
    n->adj_gen = nil;
    n->adj_reduce = nil;
    n->sde_d4 = nil;
    n->sde_gen = nil;
    n->sde_reduce = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg != NULL && msz > 0u && msg[0] == '\0') {
            snprintf(msg, msz, "missing Metal kernel %s", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msz > 0u && msg[0] == '\0') {
        snprintf(msg, msz, "PSO build failed for %s: %s", name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static ode_gpu_cache *get_ode_gpu_cache(id<MTLDevice> dev, char *msg,
                                        size_t msz)
{
    pthread_mutex_lock(&g_ode_cache_lock);
    for (ode_gpu_cache *c = g_ode_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_ode_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:ode_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_ode_cache_lock);
        return NULL;
    }
    ode_gpu_cache *n = (ode_gpu_cache *)calloc(1u, sizeof(ode_gpu_cache));
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating ode GPU cache");
        pthread_mutex_unlock(&g_ode_cache_lock);
        return NULL;
    }
    n->dev = dev;
    n->lib = lib;
    n->ro_dummy = [dev newBufferWithLength:256u
                                   options:MTLResourceStorageModeShared];
    if (n->ro_dummy != nil) memset(n->ro_dummy.contents, 0, 256u);
    n->zero_u32 = make_pso(dev, lib, @"ode_zero_u32", msg, msz);
    n->finalize_summary =
        make_pso(dev, lib, @"ode_finalize_summary_f32", msg, msz);
    n->rk45_kepler4 = make_pso(dev, lib, @"ode_rk45_kepler4_f32", msg, msz);
    n->rk45_lorenz3 = make_pso(dev, lib, @"ode_rk45_lorenz3_f32", msg, msz);
    n->rk45_gen = make_pso(dev, lib, @"ode_rk45_gen_f32", msg, msz);
    n->stiff_small = make_pso(dev, lib, @"ode_stiff_small_f32", msg, msz);
    n->stiff_sg16 = make_pso(dev, lib, @"ode_stiff_sg16_f32", msg, msz);
    n->stiff_sg32 = make_pso(dev, lib, @"ode_stiff_sg32_f32", msg, msz);
    n->adj_sgm64 = make_pso(dev, lib, @"ode_adjoint_sgm64_f32", msg, msz);
    n->adj_sgm128 = make_pso(dev, lib, @"ode_adjoint_sgm128_f32", msg, msz);
    n->adj_gen = make_pso(dev, lib, @"ode_adjoint_gen_f32", msg, msz);
    n->adj_reduce = make_pso(dev, lib, @"ode_adjoint_reduce_f32", msg, msz);
    n->sde_d4 = make_pso(dev, lib, @"ode_sde_d4_f32", msg, msz);
    n->sde_gen = make_pso(dev, lib, @"ode_sde_f32", msg, msz);
    n->sde_reduce = make_pso(dev, lib, @"ode_sde_reduce_f32", msg, msz);

    const int ok = (n->ro_dummy != nil && n->zero_u32 != nil &&
                    n->finalize_summary != nil && n->rk45_kepler4 != nil &&
                    n->rk45_lorenz3 != nil && n->rk45_gen != nil &&
                    n->stiff_small != nil && n->stiff_sg16 != nil &&
                    n->stiff_sg32 != nil && n->adj_sgm64 != nil &&
                    n->adj_sgm128 != nil && n->adj_gen != nil &&
                    n->adj_reduce != nil && n->sde_d4 != nil &&
                    n->sde_gen != nil && n->sde_reduce != nil);
    if (!ok) {
        clear_ode_cache(n);
        free(n);
        pthread_mutex_unlock(&g_ode_cache_lock);
        return NULL;
    }
    n->next = g_ode_cache_head;
    g_ode_cache_head = n;
    pthread_mutex_unlock(&g_ode_cache_lock);
    return n;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    ODE_SC_PRIV_ERR = 0,   // uint32 err_flag[1]
    ODE_SC_PRIV_CNT = 1,   // uint32 cnt[4] (acc, rej, ok, max)
    ODE_SC_PRIV_PART1 = 2, // adjoint part_dw OR sde part_dx
    ODE_SC_PRIV_PART2 = 3, // adjoint part_loss OR sde part_dxdx
    ODE_SC_PRIV_SINK = 4,  // private writable sink when optional output is nil
    ODE_SC_PRIV_COUNT = 5
};

enum {
    ODE_SC_SH_STAT = 0, // summary_out[4] + cnt[4] sync readback
    ODE_SC_SH_HDX = 1,  // hetero SDE partial float2 dx[16]
    ODE_SC_SH_HDX2 = 2, // hetero SDE partial float2 dxdx[256]
    ODE_SC_SH_COUNT = 3
};

@interface BmOdeScratch : NSObject {
  @public
    id<MTLBuffer> _priv[ODE_SC_PRIV_COUNT];
    id<MTLBuffer> _sh[ODE_SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmOdeScratch
- (void)dealloc
{
    for (int i = 0; i < ODE_SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < ODE_SC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmOdeScratch *sc, id<MTLDevice> dev, int slot,
                       size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_priv[slot] == nil || sc->_priv[slot].length < need) {
        sc->_priv[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModePrivate];
    }
    return sc->_priv[slot] != nil;
}

static int ensure_sh(BmOdeScratch *sc, id<MTLDevice> dev, int slot,
                     size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_sh[slot] == nil || sc->_sh[slot].length < need) {
        sc->_sh[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModeShared];
    }
    return sc->_sh[slot] != nil;
}

@interface BmOdeScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmOdeScratch *> *_slots;
}
- (BmOdeScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmOdeScratch *)sc;
@end

@implementation BmOdeScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc { pthread_mutex_destroy(&_lock); }
- (BmOdeScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmOdeScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmOdeScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmOdeScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmOdeScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle Lifecycle & Shape-Key-Aware Adaptive Hetero Engine
// ---------------------------------------------------------------------------

enum {
    ODE_OP_RK45 = 0,
    ODE_OP_STIFF = 1,
    ODE_OP_ADJOINT = 2,
    ODE_OP_SDE = 3,
    ODE_OP_COUNT = 4
};

typedef struct ode_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} ode_hetero_state;

struct bm_gpu_ode {
    bm_ode_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    ode_gpu_cache *cache;
    BmOdeScratch *sync_scratch;
    BmOdeScratchPool *encode_pool;
    float user_split_frac;
    ode_hetero_state hetero[ODE_OP_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_ode *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + ODE_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_ode *eng,
                                        id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
        if (gpu_ns_out != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime;
            const CFTimeInterval ge = cb.GPUEndTime;
            *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
        return BM_OK;
    }
    const uint64_t sig = ++eng->signal;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(eng, sig);
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return st;
}

static bm_status summary_err_to_status(float err_code)
{
    if (err_code == 1.0f) return BM_ERR_NONFINITE;
    if (err_code == 2.0f) return BM_ERR_RANGE;
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * ODE_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = ODE_HETERO_RATE_WEIGHT * cur +
                (1.0 - ODE_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > ODE_HETERO_OH_CAP_NS) ns = ODE_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_ode *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    ode_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < ODE_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_ode *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    ode_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (f <= 0.0) {
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < ODE_HETERO_MIN_FRAC) f = ODE_HETERO_MIN_FRAC;
        if (f > ODE_HETERO_MAX_FRAC) f = ODE_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= ODE_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
        return tr->gpu_frac;
    }
    return tr->gpu_frac > 0.0 ? tr->gpu_frac : init_frac;
}

static uint64_t measure_gpu_launch_ns(id<MTLCommandBuffer> cb, uint64_t wall,
                                      uint64_t gns, uint64_t cpu_ns)
{
    if (wall > cpu_ns + 5000ull && wall > gns) return wall - gns;
    if (cb.GPUStartTime > cb.kernelStartTime && cb.kernelStartTime > 0.0) {
        const double d = (cb.GPUStartTime - cb.kernelStartTime) * 1e9;
        if (d > 0.0 && d < (double)ODE_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 20000ull;
}

static void hetero_record(bm_gpu_ode *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    ode_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
    update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
    if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
}

static uint64_t f64_to_u64_nearest(double v)
{
    if (!isfinite(v) || v <= 0.0) return 0ull;
    return (uint64_t)(v + 0.5);
}

static uint32_t compute_aligned_gpu_count(uint32_t total, uint64_t align,
                                          double frac)
{
    if (align == 0ull) align = 1ull;
    if ((uint64_t)total < 2ull * align) return total;
    const uint64_t max_gpu = (((uint64_t)total - align) / align) * align;
    if (max_gpu < align) return total;
    uint64_t g = f64_to_u64_nearest((double)total * frac);
    g = ((g + align / 2ull) / align) * align;
    if (g < align) g = align;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

static bm_ode_mode resolve_mode(bm_gpu_ode *eng, int any_priv, uint32_t work)
{
    if (eng->mode == BM_ODE_CPU) return BM_ODE_CPU;
    if (eng->mode == BM_ODE_GPU) return BM_ODE_GPU;
    if (eng->mode == BM_ODE_HETERO) return BM_ODE_HETERO;
    // BM_ODE_AUTO: private buffers ALWAYS run on GPU (including work = 1!).
    if (any_priv) return BM_ODE_GPU;
    if (work < ODE_AUTO_GPU_MIN_BATCH) return BM_ODE_CPU;
    return BM_ODE_GPU;
}

bm_status bm_gpu_ode_create(void *device, void *queue, bm_ode_mode mode,
                            bm_gpu_ode **out, char *message,
                            size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_ode_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "queue.device does not match device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) dev = q.device;
        if (dev == nil) dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "failed to create MTLCommandQueue");
            return BM_ERR_METAL;
        }
        ode_gpu_cache *cache = get_ode_gpu_cache(dev, message, message_size);
        if (cache == NULL) return BM_ERR_METAL;

        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmOdeScratch *sync_sc = [[BmOdeScratch alloc] init];
        BmOdeScratchPool *pool = [[BmOdeScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_ode *eng = (bm_gpu_ode *)calloc(1u, sizeof(bm_gpu_ode));
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->signal = 0ull;
        eng->cache = cache;
        eng->sync_scratch = sync_sc;
        eng->encode_pool = pool;
        eng->user_split_frac = 0.0f;
        pthread_mutex_init(&eng->lock, NULL);
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_ode_free(bm_gpu_ode *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_ode_set_split(bm_gpu_ode *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) memset(ctx->hetero, 0, sizeof ctx->hetero);
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Single-CB Encoding Helpers (Pre-Alloc & TG-Fit Before Encode)
// ---------------------------------------------------------------------------

static void encode_zero_u32_in(id<MTLComputeCommandEncoder> enc,
                               ode_gpu_cache *c, id<MTLBuffer> buf,
                               uint32_t count)
{
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:buf offset:0u atIndex:0u];
    [enc setBytes:&count length:sizeof count atIndex:1u];
    uint32_t tg = count < 64u ? (count > 0u ? count : 1u) : 64u;
    [enc dispatchThreads:MTLSizeMake(count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_finalize_summary_in(id<MTLComputeCommandEncoder> enc,
                                       ode_gpu_cache *c, id<MTLBuffer> err_buf,
                                       id<MTLBuffer> cnt_buf,
                                       id<MTLBuffer> sum_buf, size_t sum_off,
                                       uint32_t b_count)
{
    gpu_ode_sum_p sp = {0u, b_count, 0u, 0u};
    [enc setComputePipelineState:c->finalize_summary];
    [enc setBuffer:err_buf offset:0u atIndex:0u];
    [enc setBuffer:cnt_buf offset:0u atIndex:1u];
    [enc setBuffer:sum_buf offset:sum_off atIndex:2u];
    [enc setBytes:&sp length:sizeof sp atIndex:3u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static bm_status encode_rk45_sc(
    bm_gpu_ode *eng, id<MTLCommandBuffer> cb, BmOdeScratch *sc,
    id<MTLBuffer> y0_buf, size_t y0_off, id<MTLBuffer> sp_buf, size_t sp_off,
    id<MTLBuffer> w_buf, size_t w_off, id<MTLBuffer> y1_buf, size_t y1_off,
    id<MTLBuffer> steps_buf, size_t steps_off, id<MTLBuffer> rej_buf,
    size_t rej_off, id<MTLBuffer> stat_buf, size_t stat_off,
    id<MTLBuffer> sum_buf, size_t sum_off, const bm_ode_rk45_params *params,
    uint32_t b_start, uint32_t b_count)
{
    ode_gpu_cache *c = eng->cache;
    const int is_kep4 =
        (params->system == BM_ODE_SYS_KEPLER && params->dim == 4u);
    const int is_lor3 =
        (params->system == BM_ODE_SYS_LORENZ && params->dim == 3u);
    id<MTLComputePipelineState> pso =
        is_kep4 ? c->rk45_kepler4 : (is_lor3 ? c->rk45_lorenz3 : c->rk45_gen);
    const uint32_t tg = 64u;
    if (!check_tg_fit(c->zero_u32, 4u) || !check_tg_fit(pso, tg) ||
        (sum_buf != nil && !check_tg_fit(c->finalize_summary, 1u))) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, eng->dev, ODE_SC_PRIV_ERR, 16u) ||
        !ensure_priv(sc, eng->dev, ODE_SC_PRIV_CNT, 64u) ||
        !ensure_priv(sc, eng->dev, ODE_SC_PRIV_SINK, 64u)) {
        return BM_ERR_MEMORY;
    }
    gpu_ode_rk45_p rp = {
        b_start,
        b_count,
        params->dim,
        (uint32_t)params->method,
        (uint32_t)params->system,
        params->mlp_hidden,
        params->max_steps,
        (params->flags & BM_ODE_FLAG_SHARED_PARAMS) ? 1u : 0u,
        steps_buf != nil ? 1u : 0u,
        rej_buf != nil ? 1u : 0u,
        stat_buf != nil ? 1u : 0u,
        0u,
        params->t0,
        params->t1,
        params->h_init,
        params->h_min,
        params->h_max,
        params->rtol,
        params->atol,
        0.0f};
    id<MTLBuffer> sink = sc->_priv[ODE_SC_PRIV_SINK];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_zero_u32_in(enc, c, sc->_priv[ODE_SC_PRIV_ERR], 1u);
    encode_zero_u32_in(enc, c, sc->_priv[ODE_SC_PRIV_CNT], 4u);
    [enc setComputePipelineState:pso];
    if (is_kep4 || is_lor3) {
        [enc setBuffer:y0_buf offset:y0_off atIndex:0u];
        [enc setBuffer:sp_buf offset:sp_off atIndex:1u];
        [enc setBuffer:y1_buf offset:y1_off atIndex:2u];
        [enc setBuffer:(steps_buf != nil ? steps_buf : sink)
                offset:(steps_buf != nil ? steps_off : 0u)
               atIndex:3u];
        [enc setBuffer:(rej_buf != nil ? rej_buf : sink)
                offset:(rej_buf != nil ? rej_off : 0u)
               atIndex:4u];
        [enc setBuffer:(stat_buf != nil ? stat_buf : sink)
                offset:(stat_buf != nil ? stat_off : 0u)
               atIndex:5u];
        [enc setBuffer:sc->_priv[ODE_SC_PRIV_ERR] offset:0u atIndex:6u];
        [enc setBuffer:sc->_priv[ODE_SC_PRIV_CNT] offset:0u atIndex:7u];
        [enc setBytes:&rp length:sizeof rp atIndex:8u];
    } else {
        [enc setBuffer:y0_buf offset:y0_off atIndex:0u];
        [enc setBuffer:(sp_buf != nil ? sp_buf : c->ro_dummy)
                offset:(sp_buf != nil ? sp_off : 0u)
               atIndex:1u];
        [enc setBuffer:(w_buf != nil ? w_buf : c->ro_dummy)
                offset:(w_buf != nil ? w_off : 0u)
               atIndex:2u];
        [enc setBuffer:y1_buf offset:y1_off atIndex:3u];
        [enc setBuffer:(steps_buf != nil ? steps_buf : sink)
                offset:(steps_buf != nil ? steps_off : 0u)
               atIndex:4u];
        [enc setBuffer:(rej_buf != nil ? rej_buf : sink)
                offset:(rej_buf != nil ? rej_off : 0u)
               atIndex:5u];
        [enc setBuffer:(stat_buf != nil ? stat_buf : sink)
                offset:(stat_buf != nil ? stat_off : 0u)
               atIndex:6u];
        [enc setBuffer:sc->_priv[ODE_SC_PRIV_ERR] offset:0u atIndex:7u];
        [enc setBuffer:sc->_priv[ODE_SC_PRIV_CNT] offset:0u atIndex:8u];
        [enc setBytes:&rp length:sizeof rp atIndex:9u];
    }
    uint32_t tgs = (b_count + tg - 1u) / tg;
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    if (sum_buf != nil) {
        encode_finalize_summary_in(enc, c, sc->_priv[ODE_SC_PRIV_ERR],
                                   sc->_priv[ODE_SC_PRIV_CNT], sum_buf, sum_off,
                                   b_count);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_stiff_sc(
    bm_gpu_ode *eng, id<MTLCommandBuffer> cb, BmOdeScratch *sc,
    id<MTLBuffer> y0_buf, size_t y0_off, id<MTLBuffer> sp_buf, size_t sp_off,
    id<MTLBuffer> y1_buf, size_t y1_off, id<MTLBuffer> steps_buf,
    size_t steps_off, id<MTLBuffer> rej_buf, size_t rej_off,
    id<MTLBuffer> stat_buf, size_t stat_off, id<MTLBuffer> sum_buf,
    size_t sum_off, const bm_ode_stiff_params *params, uint32_t b_start,
    uint32_t b_count)
{
    ode_gpu_cache *c = eng->cache;
    const int is_small = (params->dim <= 4u);
    const int is_sg16 = (!is_small && params->dim <= 16u);
    id<MTLComputePipelineState> pso =
        is_small ? c->stiff_small : (is_sg16 ? c->stiff_sg16 : c->stiff_sg32);
    const uint32_t tg = is_small ? 64u : 64u; // 2 simdgroups/TG for sg16/sg32
    if (!check_tg_fit(c->zero_u32, 4u) || !check_tg_fit(pso, tg) ||
        (sum_buf != nil && !check_tg_fit(c->finalize_summary, 1u))) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, eng->dev, ODE_SC_PRIV_ERR, 16u) ||
        !ensure_priv(sc, eng->dev, ODE_SC_PRIV_CNT, 64u) ||
        !ensure_priv(sc, eng->dev, ODE_SC_PRIV_SINK, 64u)) {
        return BM_ERR_MEMORY;
    }
    gpu_ode_stiff_p sp = {
        b_start,
        b_count,
        params->dim,
        (uint32_t)params->method,
        (uint32_t)params->system,
        params->max_steps,
        params->newton_iters,
        (params->flags & BM_ODE_FLAG_FD_JACOBIAN) ? 1u : 0u,
        (params->flags & BM_ODE_FLAG_SHARED_PARAMS) ? 1u : 0u,
        steps_buf != nil ? 1u : 0u,
        rej_buf != nil ? 1u : 0u,
        stat_buf != nil ? 1u : 0u,
        params->t0,
        params->t1,
        params->h_init,
        params->h_min,
        params->h_max,
        params->rtol,
        params->atol,
        0.0f};
    id<MTLBuffer> sink = sc->_priv[ODE_SC_PRIV_SINK];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_zero_u32_in(enc, c, sc->_priv[ODE_SC_PRIV_ERR], 1u);
    encode_zero_u32_in(enc, c, sc->_priv[ODE_SC_PRIV_CNT], 4u);
    [enc setComputePipelineState:pso];
    [enc setBuffer:y0_buf offset:y0_off atIndex:0u];
    [enc setBuffer:sp_buf offset:sp_off atIndex:1u];
    [enc setBuffer:y1_buf offset:y1_off atIndex:2u];
    [enc setBuffer:(steps_buf != nil ? steps_buf : sink)
            offset:(steps_buf != nil ? steps_off : 0u)
           atIndex:3u];
    [enc setBuffer:(rej_buf != nil ? rej_buf : sink)
            offset:(rej_buf != nil ? rej_off : 0u)
           atIndex:4u];
    [enc setBuffer:(stat_buf != nil ? stat_buf : sink)
            offset:(stat_buf != nil ? stat_off : 0u)
           atIndex:5u];
    [enc setBuffer:sc->_priv[ODE_SC_PRIV_ERR] offset:0u atIndex:6u];
    [enc setBuffer:sc->_priv[ODE_SC_PRIV_CNT] offset:0u atIndex:7u];
    [enc setBytes:&sp length:sizeof sp atIndex:8u];
    uint32_t tgs = is_small ? ((b_count + tg - 1u) / tg)
                            : (is_sg16 ? ((b_count + 3u) / 4u)
                                       : ((b_count + 1u) / 2u));
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    if (sum_buf != nil) {
        encode_finalize_summary_in(enc, c, sc->_priv[ODE_SC_PRIV_ERR],
                                   sc->_priv[ODE_SC_PRIV_CNT], sum_buf, sum_off,
                                   b_count);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_adjoint_sc(
    bm_gpu_ode *eng, id<MTLCommandBuffer> cb, BmOdeScratch *sc,
    id<MTLBuffer> z0_buf, size_t z0_off, id<MTLBuffer> tgt_buf, size_t tgt_off,
    id<MTLBuffer> w_buf, size_t w_off, id<MTLBuffer> z1_buf, size_t z1_off,
    id<MTLBuffer> dz0_buf, size_t dz0_off, id<MTLBuffer> dw_buf, size_t dw_off,
    id<MTLBuffer> loss_buf, size_t loss_off, id<MTLBuffer> sum_buf,
    size_t sum_off, const bm_ode_adjoint_params *params, uint32_t b_start,
    uint32_t b_count)
{
    ode_gpu_cache *c = eng->cache;
    const uint32_t D = params->dim;
    const uint32_t H = params->hidden_dim;
    const size_t np = bm_ode_mlp_weight_count(D, H);
    if (np == 0u || np > UINT32_MAX) return BM_ERR_RANGE;

    const int use_sgm64 =
        ((D & 7u) == 0u && (H & 7u) == 0u && D <= 64u && H <= 64u);
    const int use_sgm128 =
        (!use_sgm64 && (D & 7u) == 0u && (H & 7u) == 0u && D <= 128u &&
         H <= 128u);
    id<MTLComputePipelineState> pso =
        use_sgm64 ? c->adj_sgm64 : (use_sgm128 ? c->adj_sgm128 : c->adj_gen);
    const uint32_t tg = (use_sgm64 || use_sgm128) ? 128u : 32u;
    const uint32_t red_tg = 64u;
    if (!check_tg_fit(c->zero_u32, 1u) || !check_tg_fit(pso, tg) ||
        !check_tg_fit(c->adj_reduce, red_tg)) {
        return BM_ERR_UNSUPPORTED;
    }

    uint32_t n_tgs = 1u;
    if (use_sgm64) {
        uint32_t nt = (b_count + 15u) / 16u;
        n_tgs = nt < 64u ? nt : 64u;
    } else if (use_sgm128) {
        uint32_t nt = (b_count + 7u) / 8u;
        n_tgs = nt < 40u ? nt : 40u;
    } else {
        n_tgs = b_count < 64u ? b_count : 64u;
    }
    if (n_tgs == 0u) n_tgs = 1u;

    size_t part_dw_bytes = 0u, part_l_bytes = 0u;
    if (mul_ov_sz((size_t)n_tgs * np, 2u * sizeof(float), &part_dw_bytes) ||
        mul_ov_sz((size_t)n_tgs, 2u * sizeof(float), &part_l_bytes)) {
        return BM_ERR_RANGE;
    }
    if (!ensure_priv(sc, eng->dev, ODE_SC_PRIV_ERR, 16u) ||
        !ensure_priv(sc, eng->dev, ODE_SC_PRIV_PART1, part_dw_bytes) ||
        !ensure_priv(sc, eng->dev, ODE_SC_PRIV_PART2, part_l_bytes) ||
        !ensure_priv(sc, eng->dev, ODE_SC_PRIV_SINK, 64u)) {
        return BM_ERR_MEMORY;
    }

    gpu_ode_adj_p ap = {
        b_start,
        b_count,
        params->batch,
        D,
        H,
        params->n_steps,
        (uint32_t)params->scheme,
        dz0_buf != nil ? 1u : 0u,
        n_tgs,
        (uint32_t)np,
        loss_buf != nil ? 1u : 0u,
        sum_buf != nil ? 1u : 0u,
        params->t0,
        params->t1,
        (params->t1 - params->t0) / (float)params->n_steps,
        0.0f};
    id<MTLBuffer> sink = sc->_priv[ODE_SC_PRIV_SINK];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_zero_u32_in(enc, c, sc->_priv[ODE_SC_PRIV_ERR], 1u);

    [enc setComputePipelineState:pso];
    [enc setBuffer:z0_buf offset:z0_off atIndex:0u];
    [enc setBuffer:tgt_buf offset:tgt_off atIndex:1u];
    [enc setBuffer:w_buf offset:w_off atIndex:2u];
    [enc setBuffer:z1_buf offset:z1_off atIndex:3u];
    [enc setBuffer:(dz0_buf != nil ? dz0_buf : sink)
            offset:(dz0_buf != nil ? dz0_off : 0u)
           atIndex:4u];
    [enc setBuffer:sc->_priv[ODE_SC_PRIV_PART1] offset:0u atIndex:5u];
    [enc setBuffer:sc->_priv[ODE_SC_PRIV_PART2] offset:0u atIndex:6u];
    [enc setBuffer:sc->_priv[ODE_SC_PRIV_ERR] offset:0u atIndex:7u];
    [enc setBytes:&ap length:sizeof ap atIndex:8u];
    if (use_sgm64 || use_sgm128) {
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    } else {
        uint32_t g_tgs = (n_tgs + tg - 1u) / tg;
        [enc dispatchThreadgroups:MTLSizeMake(g_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    }

    [enc setComputePipelineState:c->adj_reduce];
    [enc setBuffer:sc->_priv[ODE_SC_PRIV_PART1] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[ODE_SC_PRIV_PART2] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[ODE_SC_PRIV_ERR] offset:0u atIndex:2u];
    [enc setBuffer:dw_buf offset:dw_off atIndex:3u];
    [enc setBuffer:(loss_buf != nil ? loss_buf : sink)
            offset:(loss_buf != nil ? loss_off : 0u)
           atIndex:4u];
    [enc setBuffer:(sum_buf != nil ? sum_buf : sink)
            offset:(sum_buf != nil ? sum_off : 0u)
           atIndex:5u];
    [enc setBytes:&ap length:sizeof ap atIndex:6u];
    uint32_t red_tgs = ((uint32_t)np + red_tg - 1u) / red_tg;
    [enc dispatchThreadgroups:MTLSizeMake(red_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(red_tg, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_sde_sc(
    bm_gpu_ode *eng, id<MTLCommandBuffer> cb, BmOdeScratch *sc,
    id<MTLBuffer> x0_buf, size_t x0_off, id<MTLBuffer> sp_buf, size_t sp_off,
    id<MTLBuffer> x_out_buf, size_t x_out_off, id<MTLBuffer> mean_buf,
    size_t mean_off, id<MTLBuffer> cov_buf, size_t cov_off,
    id<MTLBuffer> sum_buf, size_t sum_off, id<MTLBuffer> hdx_buf,
    id<MTLBuffer> hdxdx_buf, const bm_ode_sde_params *params, uint32_t p_start,
    uint32_t p_count, uint32_t write_stats)
{
    ode_gpu_cache *c = eng->cache;
    const uint32_t D = params->dim;
    id<MTLComputePipelineState> pso = (D <= 4u) ? c->sde_d4 : c->sde_gen;
    const uint32_t tg = 256u;
    if (!check_tg_fit(c->zero_u32, 1u) || !check_tg_fit(pso, tg) ||
        !check_tg_fit(c->sde_reduce, 1u)) {
        return BM_ERR_UNSUPPORTED;
    }
    const int anti = (params->flags & BM_ODE_FLAG_ANTITHETIC) != 0u;
    const uint32_t n_grp = anti ? (p_count >> 1) : p_count;
    uint32_t n_tgs = (n_grp + tg - 1u) / tg;
    if (n_tgs == 0u) n_tgs = 1u;
    if (n_tgs > 256u) n_tgs = 256u;

    const size_t dx_bytes = (size_t)n_tgs * D * 2u * sizeof(float);
    const size_t dxdx_bytes = (size_t)n_tgs * D * D * 2u * sizeof(float);
    if (!ensure_priv(sc, eng->dev, ODE_SC_PRIV_ERR, 16u) ||
        !ensure_priv(sc, eng->dev, ODE_SC_PRIV_PART1, dx_bytes) ||
        !ensure_priv(sc, eng->dev, ODE_SC_PRIV_PART2, dxdx_bytes) ||
        !ensure_priv(sc, eng->dev, ODE_SC_PRIV_SINK, 64u)) {
        return BM_ERR_MEMORY;
    }

    const float dt = (params->t1 - params->t0) / (float)params->n_steps;
    gpu_ode_sde_p sp = {p_start,
                        p_count,
                        params->n_paths,
                        D,
                        params->n_steps,
                        (uint32_t)params->scheme,
                        (uint32_t)params->system,
                        anti ? 1u : 0u,
                        x_out_buf != nil ? 1u : 0u,
                        cov_buf != nil ? 1u : 0u,
                        sum_buf != nil ? 1u : 0u,
                        n_tgs,
                        (uint32_t)params->seed,
                        (uint32_t)(params->seed >> 32),
                        write_stats,
                        0u,
                        params->t0,
                        params->t1,
                        dt,
                        sqrtf(dt)};
    id<MTLBuffer> sink = sc->_priv[ODE_SC_PRIV_SINK];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_zero_u32_in(enc, c, sc->_priv[ODE_SC_PRIV_ERR], 1u);

    [enc setComputePipelineState:pso];
    [enc setBuffer:x0_buf offset:x0_off atIndex:0u];
    [enc setBuffer:sp_buf offset:sp_off atIndex:1u];
    [enc setBuffer:(x_out_buf != nil ? x_out_buf : sink)
            offset:(x_out_buf != nil ? x_out_off : 0u)
           atIndex:2u];
    [enc setBuffer:sc->_priv[ODE_SC_PRIV_PART1] offset:0u atIndex:3u];
    [enc setBuffer:sc->_priv[ODE_SC_PRIV_PART2] offset:0u atIndex:4u];
    [enc setBuffer:sc->_priv[ODE_SC_PRIV_ERR] offset:0u atIndex:5u];
    [enc setBytes:&sp length:sizeof sp atIndex:6u];
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];

    [enc setComputePipelineState:c->sde_reduce];
    [enc setBuffer:x0_buf offset:x0_off atIndex:0u];
    [enc setBuffer:sc->_priv[ODE_SC_PRIV_PART1] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[ODE_SC_PRIV_PART2] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[ODE_SC_PRIV_ERR] offset:0u atIndex:3u];
    [enc setBuffer:(mean_buf != nil ? mean_buf : sink)
            offset:(mean_buf != nil ? mean_off : 0u)
           atIndex:4u];
    [enc setBuffer:(cov_buf != nil ? cov_buf : sink)
            offset:(cov_buf != nil ? cov_off : 0u)
           atIndex:5u];
    [enc setBuffer:(sum_buf != nil ? sum_buf : sink)
            offset:(sum_buf != nil ? sum_off : 0u)
           atIndex:6u];
    [enc setBuffer:(hdx_buf != nil ? hdx_buf : sink) offset:0u atIndex:7u];
    [enc setBuffer:(hdxdx_buf != nil ? hdxdx_buf : sink) offset:0u atIndex:8u];
    [enc setBytes:&sp length:sizeof sp atIndex:9u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB Metal _encode APIs (Zero Completion Handlers)
// ---------------------------------------------------------------------------

static inline bm_status check_m_x_n_overlaps(
    id<MTLBuffer> const *outs, const size_t *out_offs, const size_t *out_lens,
    int n_out, id<MTLBuffer> const *ins, const size_t *in_offs,
    const size_t *in_lens, int n_in)
{
    for (int i = 0; i < n_out; i++) {
        for (int j = i + 1; j < n_out; j++) {
            if (bufs_overlap(outs[i], out_offs[i], out_lens[i], outs[j],
                             out_offs[j], out_lens[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < n_in; k++) {
            if (bufs_overlap(outs[i], out_offs[i], out_lens[i], ins[k],
                             in_offs[k], in_lens[k])) {
                return BM_ERR_ARG;
            }
        }
    }
    return BM_OK;
}

bm_status bm_gpu_ode_rk45_f32_encode(
    bm_gpu_ode *ctx, void *cb_ptr, void *y0_ptr, size_t y0_off, void *sp_ptr,
    size_t sp_off, void *w_ptr, size_t w_off, void *y1_ptr, size_t y1_off,
    void *steps_ptr, size_t steps_off, void *rej_ptr, size_t rej_off,
    void *stat_ptr, size_t stat_off, void *sum_ptr, size_t sum_off,
    const bm_ode_rk45_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_ode_rk45_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> y0_buf = (__bridge id<MTLBuffer>)y0_ptr;
        id<MTLBuffer> sp_buf = (__bridge id<MTLBuffer>)sp_ptr;
        id<MTLBuffer> w_buf = (__bridge id<MTLBuffer>)w_ptr;
        id<MTLBuffer> y1_buf = (__bridge id<MTLBuffer>)y1_ptr;
        id<MTLBuffer> steps_buf = (__bridge id<MTLBuffer>)steps_ptr;
        id<MTLBuffer> rej_buf = (__bridge id<MTLBuffer>)rej_ptr;
        id<MTLBuffer> stat_buf = (__bridge id<MTLBuffer>)stat_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const size_t B = (size_t)params->batch;
        const size_t D = (size_t)params->dim;
        const int is_mlp = (params->system == BM_ODE_SYS_MLP_FLOW);
        const int shared_p = (params->flags & BM_ODE_FLAG_SHARED_PARAMS) != 0u;
        size_t y_b = 0u, u_b = 0u, sp_b = 0u, w_b = 0u;
        const size_t sum_b = BM_ODE_SUMMARY_FLOATS * sizeof(float);
        if (mul_ov_sz(B * D, sizeof(float), &y_b) ||
            mul_ov_sz(B, sizeof(uint32_t), &u_b)) {
            return BM_ERR_RANGE;
        }
        if (!is_mlp) {
            if (mul_ov_sz(shared_p ? 4u : B * 4u, sizeof(float), &sp_b)) {
                return BM_ERR_RANGE;
            }
        } else {
            size_t wc = bm_ode_mlp_weight_count(params->dim, params->mlp_hidden);
            if (wc == 0u || mul_ov_sz(wc, sizeof(float), &w_b)) {
                return BM_ERR_RANGE;
            }
        }
        if (!check_range(y0_buf, y0_off, y_b, 4u) ||
            (!is_mlp && !check_range(sp_buf, sp_off, sp_b, 4u)) ||
            (is_mlp && !check_range(w_buf, w_off, w_b, 4u)) ||
            !check_range(y1_buf, y1_off, y_b, 4u) ||
            (steps_buf != nil && !check_range(steps_buf, steps_off, u_b, 4u)) ||
            (rej_buf != nil && !check_range(rej_buf, rej_off, u_b, 4u)) ||
            (stat_buf != nil && !check_range(stat_buf, stat_off, u_b, 4u)) ||
            (sum_buf != nil && !check_range(sum_buf, sum_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_partial_overlap(y1_buf, y1_off, y0_buf, y0_off, y_b)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[5] = {y1_buf, steps_buf, rej_buf, stat_buf, sum_buf};
        size_t o_offs[5] = {y1_off, steps_off, rej_off, stat_off, sum_off};
        size_t o_lens[5] = {y_b, steps_buf != nil ? u_b : 0u,
                            rej_buf != nil ? u_b : 0u,
                            stat_buf != nil ? u_b : 0u,
                            sum_buf != nil ? sum_b : 0u};
        id<MTLBuffer> ins[2] = {is_mlp ? nil : sp_buf, is_mlp ? w_buf : nil};
        size_t i_offs[2] = {sp_off, w_off};
        size_t i_lens[2] = {sp_b, w_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 5, ins, i_offs, i_lens,
                                  2);
        if (st != BM_OK) return st;
        for (int i = 1; i < 5; i++) {
            if (bufs_overlap(outs[i], o_offs[i], o_lens[i], y0_buf, y0_off,
                             y_b)) {
                return BM_ERR_ARG;
            }
        }

        BmOdeScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_rk45_sc(ctx, cb, sc, y0_buf, y0_off, sp_buf, sp_off, w_buf,
                            w_off, y1_buf, y1_off, steps_buf, steps_off,
                            rej_buf, rej_off, stat_buf, stat_off, sum_buf,
                            sum_off, params, 0u, params->batch);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_ode_stiff_f32_encode(
    bm_gpu_ode *ctx, void *cb_ptr, void *y0_ptr, size_t y0_off, void *sp_ptr,
    size_t sp_off, void *y1_ptr, size_t y1_off, void *steps_ptr,
    size_t steps_off, void *rej_ptr, size_t rej_off, void *stat_ptr,
    size_t stat_off, void *sum_ptr, size_t sum_off,
    const bm_ode_stiff_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_ode_stiff_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> y0_buf = (__bridge id<MTLBuffer>)y0_ptr;
        id<MTLBuffer> sp_buf = (__bridge id<MTLBuffer>)sp_ptr;
        id<MTLBuffer> y1_buf = (__bridge id<MTLBuffer>)y1_ptr;
        id<MTLBuffer> steps_buf = (__bridge id<MTLBuffer>)steps_ptr;
        id<MTLBuffer> rej_buf = (__bridge id<MTLBuffer>)rej_ptr;
        id<MTLBuffer> stat_buf = (__bridge id<MTLBuffer>)stat_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const size_t B = (size_t)params->batch;
        const size_t D = (size_t)params->dim;
        const int shared_p = (params->flags & BM_ODE_FLAG_SHARED_PARAMS) != 0u;
        size_t y_b = 0u, u_b = 0u, sp_b = 0u;
        const size_t sum_b = BM_ODE_SUMMARY_FLOATS * sizeof(float);
        if (mul_ov_sz(B * D, sizeof(float), &y_b) ||
            mul_ov_sz(B, sizeof(uint32_t), &u_b) ||
            mul_ov_sz(shared_p ? 4u : B * 4u, sizeof(float), &sp_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(y0_buf, y0_off, y_b, 4u) ||
            !check_range(sp_buf, sp_off, sp_b, 4u) ||
            !check_range(y1_buf, y1_off, y_b, 4u) ||
            (steps_buf != nil && !check_range(steps_buf, steps_off, u_b, 4u)) ||
            (rej_buf != nil && !check_range(rej_buf, rej_off, u_b, 4u)) ||
            (stat_buf != nil && !check_range(stat_buf, stat_off, u_b, 4u)) ||
            (sum_buf != nil && !check_range(sum_buf, sum_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_partial_overlap(y1_buf, y1_off, y0_buf, y0_off, y_b)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[5] = {y1_buf, steps_buf, rej_buf, stat_buf, sum_buf};
        size_t o_offs[5] = {y1_off, steps_off, rej_off, stat_off, sum_off};
        size_t o_lens[5] = {y_b, steps_buf != nil ? u_b : 0u,
                            rej_buf != nil ? u_b : 0u,
                            stat_buf != nil ? u_b : 0u,
                            sum_buf != nil ? sum_b : 0u};
        id<MTLBuffer> ins[1] = {sp_buf};
        size_t i_offs[1] = {sp_off}, i_lens[1] = {sp_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 5, ins, i_offs, i_lens,
                                  1);
        if (st != BM_OK) return st;
        for (int i = 1; i < 5; i++) {
            if (bufs_overlap(outs[i], o_offs[i], o_lens[i], y0_buf, y0_off,
                             y_b)) {
                return BM_ERR_ARG;
            }
        }

        BmOdeScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_stiff_sc(ctx, cb, sc, y0_buf, y0_off, sp_buf, sp_off,
                             y1_buf, y1_off, steps_buf, steps_off, rej_buf,
                             rej_off, stat_buf, stat_off, sum_buf, sum_off,
                             params, 0u, params->batch);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_ode_adjoint_f32_encode(
    bm_gpu_ode *ctx, void *cb_ptr, void *z0_ptr, size_t z0_off, void *tgt_ptr,
    size_t tgt_off, void *w_ptr, size_t w_off, void *z1_ptr, size_t z1_off,
    void *dz0_ptr, size_t dz0_off, void *dw_ptr, size_t dw_off, void *loss_ptr,
    size_t loss_off, void *sum_ptr, size_t sum_off,
    const bm_ode_adjoint_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_ode_adjoint_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> z0_buf = (__bridge id<MTLBuffer>)z0_ptr;
        id<MTLBuffer> tgt_buf = (__bridge id<MTLBuffer>)tgt_ptr;
        id<MTLBuffer> w_buf = (__bridge id<MTLBuffer>)w_ptr;
        id<MTLBuffer> z1_buf = (__bridge id<MTLBuffer>)z1_ptr;
        id<MTLBuffer> dz0_buf = (__bridge id<MTLBuffer>)dz0_ptr;
        id<MTLBuffer> dw_buf = (__bridge id<MTLBuffer>)dw_ptr;
        id<MTLBuffer> loss_buf = (__bridge id<MTLBuffer>)loss_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const size_t B = (size_t)params->batch;
        const size_t D = (size_t)params->dim;
        const size_t np = bm_ode_mlp_weight_count(params->dim, params->hidden_dim);
        size_t z_b = 0u, w_b = 0u;
        const size_t l_b = sizeof(float);
        const size_t sum_b = BM_ODE_SUMMARY_FLOATS * sizeof(float);
        if (np == 0u || mul_ov_sz(B * D, sizeof(float), &z_b) ||
            mul_ov_sz(np, sizeof(float), &w_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(z0_buf, z0_off, z_b, 4u) ||
            !check_range(tgt_buf, tgt_off, z_b, 4u) ||
            !check_range(w_buf, w_off, w_b, 4u) ||
            !check_range(z1_buf, z1_off, z_b, 4u) ||
            (dz0_buf != nil && !check_range(dz0_buf, dz0_off, z_b, 4u)) ||
            !check_range(dw_buf, dw_off, w_b, 4u) ||
            (loss_buf != nil && !check_range(loss_buf, loss_off, l_b, 4u)) ||
            (sum_buf != nil && !check_range(sum_buf, sum_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[5] = {z1_buf, dz0_buf, dw_buf, loss_buf, sum_buf};
        size_t o_offs[5] = {z1_off, dz0_off, dw_off, loss_off, sum_off};
        size_t o_lens[5] = {z_b, dz0_buf != nil ? z_b : 0u, w_b,
                            loss_buf != nil ? l_b : 0u,
                            sum_buf != nil ? sum_b : 0u};
        id<MTLBuffer> ins[3] = {z0_buf, tgt_buf, w_buf};
        size_t i_offs[3] = {z0_off, tgt_off, w_off};
        size_t i_lens[3] = {z_b, z_b, w_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 5, ins, i_offs, i_lens,
                                  3);
        if (st != BM_OK) return st;

        BmOdeScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_adjoint_sc(ctx, cb, sc, z0_buf, z0_off, tgt_buf, tgt_off,
                               w_buf, w_off, z1_buf, z1_off, dz0_buf, dz0_off,
                               dw_buf, dw_off, loss_buf, loss_off, sum_buf,
                               sum_off, params, 0u, params->batch);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_ode_sde_f32_encode(
    bm_gpu_ode *ctx, void *cb_ptr, void *x0_ptr, size_t x0_off, void *sp_ptr,
    size_t sp_off, void *x_out_ptr, size_t x_out_off, void *mean_ptr,
    size_t mean_off, void *cov_ptr, size_t cov_off, void *sum_ptr,
    size_t sum_off, const bm_ode_sde_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_ode_sde_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> x0_buf = (__bridge id<MTLBuffer>)x0_ptr;
        id<MTLBuffer> sp_buf = (__bridge id<MTLBuffer>)sp_ptr;
        id<MTLBuffer> x_out_buf = (__bridge id<MTLBuffer>)x_out_ptr;
        id<MTLBuffer> mean_buf = (__bridge id<MTLBuffer>)mean_ptr;
        id<MTLBuffer> cov_buf = (__bridge id<MTLBuffer>)cov_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const size_t N = (size_t)params->n_paths;
        const size_t D = (size_t)params->dim;
        size_t x_b = 0u;
        const size_t m_b = D * sizeof(float);
        const size_t c_b = D * D * sizeof(float);
        const size_t sp_b = 4u * sizeof(float);
        const size_t sum_b = BM_ODE_SUMMARY_FLOATS * sizeof(float);
        if (x_out_buf != nil && mul_ov_sz(N * D, sizeof(float), &x_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(x0_buf, x0_off, m_b, 4u) ||
            !check_range(sp_buf, sp_off, sp_b, 4u) ||
            (x_out_buf != nil && !check_range(x_out_buf, x_out_off, x_b, 4u)) ||
            !check_range(mean_buf, mean_off, m_b, 4u) ||
            (cov_buf != nil && !check_range(cov_buf, cov_off, c_b, 4u)) ||
            (sum_buf != nil && !check_range(sum_buf, sum_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[4] = {x_out_buf, mean_buf, cov_buf, sum_buf};
        size_t o_offs[4] = {x_out_off, mean_off, cov_off, sum_off};
        size_t o_lens[4] = {x_out_buf != nil ? x_b : 0u, m_b,
                            cov_buf != nil ? c_b : 0u,
                            sum_buf != nil ? sum_b : 0u};
        id<MTLBuffer> ins[2] = {x0_buf, sp_buf};
        size_t i_offs[2] = {x0_off, sp_off};
        size_t i_lens[2] = {m_b, sp_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 4, ins, i_offs, i_lens,
                                  2);
        if (st != BM_OK) return st;

        BmOdeScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_sde_sc(ctx, cb, sc, x0_buf, x0_off, sp_buf, sp_off,
                           x_out_buf, x_out_off, mean_buf, mean_off, cov_buf,
                           cov_off, sum_buf, sum_off, nil, nil, params, 0u,
                           params->n_paths, 1u);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

// ---------------------------------------------------------------------------
// Public Synchronous GPU / AUTO / CPU / Whole-Machine HETERO Entry Points
// ---------------------------------------------------------------------------

bm_status bm_gpu_ode_rk45_f32(bm_gpu_ode *ctx, void *y0_ptr, void *sp_ptr,
                              void *w_ptr, void *y1_ptr, void *steps_ptr,
                              void *rej_ptr, void *stat_ptr,
                              const bm_ode_rk45_params *params,
                              bm_ode_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_ode_rk45_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> y0_buf = (__bridge id<MTLBuffer>)y0_ptr;
        id<MTLBuffer> sp_buf = (__bridge id<MTLBuffer>)sp_ptr;
        id<MTLBuffer> w_buf = (__bridge id<MTLBuffer>)w_ptr;
        id<MTLBuffer> y1_buf = (__bridge id<MTLBuffer>)y1_ptr;
        id<MTLBuffer> steps_buf = (__bridge id<MTLBuffer>)steps_ptr;
        id<MTLBuffer> rej_buf = (__bridge id<MTLBuffer>)rej_ptr;
        id<MTLBuffer> stat_buf = (__bridge id<MTLBuffer>)stat_ptr;

        const size_t B = (size_t)params->batch;
        const size_t D = (size_t)params->dim;
        const int is_mlp = (params->system == BM_ODE_SYS_MLP_FLOW);
        const int shared_p = (params->flags & BM_ODE_FLAG_SHARED_PARAMS) != 0u;
        size_t y_b = 0u, u_b = 0u, sp_b = 0u, w_b = 0u;
        if (mul_ov_sz(B * D, sizeof(float), &y_b) ||
            mul_ov_sz(B, sizeof(uint32_t), &u_b)) {
            return BM_ERR_RANGE;
        }
        if (!is_mlp) {
            if (mul_ov_sz(shared_p ? 4u : B * 4u, sizeof(float), &sp_b)) {
                return BM_ERR_RANGE;
            }
        } else {
            size_t wc = bm_ode_mlp_weight_count(params->dim, params->mlp_hidden);
            if (wc == 0u || mul_ov_sz(wc, sizeof(float), &w_b)) {
                return BM_ERR_RANGE;
            }
        }
        if (!check_range(y0_buf, 0u, y_b, 4u) ||
            (!is_mlp && !check_range(sp_buf, 0u, sp_b, 4u)) ||
            (is_mlp && !check_range(w_buf, 0u, w_b, 4u)) ||
            !check_range(y1_buf, 0u, y_b, 4u) ||
            (steps_buf != nil && !check_range(steps_buf, 0u, u_b, 4u)) ||
            (rej_buf != nil && !check_range(rej_buf, 0u, u_b, 4u)) ||
            (stat_buf != nil && !check_range(stat_buf, 0u, u_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[4] = {y1_buf, steps_buf, rej_buf, stat_buf};
        size_t o_offs[4] = {0u, 0u, 0u, 0u};
        size_t o_lens[4] = {y_b, steps_buf != nil ? u_b : 0u,
                            rej_buf != nil ? u_b : 0u,
                            stat_buf != nil ? u_b : 0u};
        id<MTLBuffer> ins[2] = {is_mlp ? nil : sp_buf, is_mlp ? w_buf : nil};
        size_t i_offs[2] = {0u, 0u};
        size_t i_lens[2] = {sp_b, w_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 4, ins, i_offs, i_lens,
                                  2);
        if (st != BM_OK) return st;
        for (int i = 1; i < 4; i++) {
            if (bufs_overlap(outs[i], 0u, o_lens[i], y0_buf, 0u, y_b)) {
                return BM_ERR_ARG;
            }
        }

        const int any_priv =
            is_private_buf(y0_buf) || (!is_mlp && is_private_buf(sp_buf)) ||
            (is_mlp && is_private_buf(w_buf)) || is_private_buf(y1_buf) ||
            (steps_buf != nil && is_private_buf(steps_buf)) ||
            (rej_buf != nil && is_private_buf(rej_buf)) ||
            (stat_buf != nil && is_private_buf(stat_buf));
        if ((ctx->mode == BM_ODE_CPU || ctx->mode == BM_ODE_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const bm_ode_mode eff = resolve_mode(ctx, any_priv, params->batch);
        if (eff == BM_ODE_CPU) {
            return bm_cpu_ode_rk45_f32(
                (const float *)y0_buf.contents,
                !is_mlp ? (const float *)sp_buf.contents : NULL,
                is_mlp ? (const float *)w_buf.contents : NULL,
                (float *)y1_buf.contents,
                steps_buf != nil ? (uint32_t *)steps_buf.contents : NULL,
                rej_buf != nil ? (uint32_t *)rej_buf.contents : NULL,
                stat_buf != nil ? (uint32_t *)stat_buf.contents : NULL, params,
                info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmOdeScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, ODE_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        if (eff == BM_ODE_HETERO) {
            uint64_t align = cacheline_step_u64(D * 4ull);
            if (steps_buf != nil || rej_buf != nil || stat_buf != nil) {
                align = lcm_u64(align, 32ull);
            }
            const uint64_t key =
                shape_key_ode(params->batch, params->dim,
                              (uint32_t)params->system, (uint32_t)params->method);
            const int cal_wait = want_hetero_cal_wait(ctx, ODE_OP_RK45, key);
            const double frac = hetero_choose_frac(
                ctx, ODE_OP_RK45, key, (double)params->batch, 0.78);
            if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_ode_rk45_f32(
                    (const float *)y0_buf.contents,
                    !is_mlp ? (const float *)sp_buf.contents : NULL,
                    is_mlp ? (const float *)w_buf.contents : NULL,
                    (float *)y1_buf.contents,
                    steps_buf != nil ? (uint32_t *)steps_buf.contents : NULL,
                    rej_buf != nil ? (uint32_t *)rej_buf.contents : NULL,
                    stat_buf != nil ? (uint32_t *)stat_buf.contents : NULL,
                    params, info);
            }
            const uint32_t g =
                compute_aligned_gpu_count(params->batch, align, frac);
            if (g > 0u && g < params->batch) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_rk45_sc(ctx, cb, sc, y0_buf, 0u, sp_buf, 0u, w_buf,
                                    0u, y1_buf, 0u, steps_buf, 0u, rej_buf, 0u,
                                    stat_buf, 0u, sc->_sh[ODE_SC_SH_STAT], 0u,
                                    params, 0u, g);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_wait = (cal_wait || info != NULL);
                uint64_t sig = 0ull;
                if (!need_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                uint64_t css = 0ull, crs = 0ull;
                uint32_t ccs = 0u, cms = 0u;
                bm_status cst = bm_cpu_ode_rk45_range(
                    (const float *)y0_buf.contents,
                    !is_mlp ? (const float *)sp_buf.contents : NULL,
                    is_mlp ? (const float *)w_buf.contents : NULL,
                    (float *)y1_buf.contents,
                    steps_buf != nil ? (uint32_t *)steps_buf.contents : NULL,
                    rej_buf != nil ? (uint32_t *)rej_buf.contents : NULL,
                    stat_buf != nil ? (uint32_t *)stat_buf.contents : NULL,
                    params, g, params->batch, &css, &crs, &ccs, &cms);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall = bm_cpu_now_ns() - t_wall0;
                uint64_t gss = 0ull, grs = 0ull;
                uint32_t gcs = 0u;
                if (gst == BM_OK) {
                    const float *stat =
                        (const float *)sc->_sh[ODE_SC_SH_STAT].contents;
                    gst = summary_err_to_status(stat[3]);
                    gss = f64_to_u64_nearest((double)stat[0]);
                    grs = f64_to_u64_nearest((double)stat[1]);
                    gcs = (uint32_t)f64_to_u64_nearest((double)stat[2]);
                }
                bm_status fst = merge_err(gst, cst);
                if (cal_wait && fst == BM_OK && gpu_ns > 0.0) {
                    uint64_t lns = measure_gpu_launch_ns(
                        cb, wall, (uint64_t)gpu_ns, cpu_ns);
                    hetero_record(ctx, ODE_OP_RK45, key, (double)g,
                                  (double)(params->batch - g),
                                  (uint64_t)gpu_ns, cpu_ns, lns);
                }
                if (fst == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_batch = g;
                    info->cpu_batch = params->batch - g;
                    info->total_steps = gss + css;
                    info->total_rejects = grs + crs;
                    info->converged_count = gcs + ccs;
                    info->max_steps_count = (g >= gcs ? (g - gcs) : 0u) + cms;
                    info->gpu_ns = gpu_ns;
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_rk45_sc(ctx, cb, sc, y0_buf, 0u, sp_buf, 0u, w_buf, 0u,
                            y1_buf, 0u, steps_buf, 0u, rej_buf, 0u, stat_buf,
                            0u, sc->_sh[ODE_SC_SH_STAT], 0u, params, 0u,
                            params->batch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        uint64_t gss = 0ull, grs = 0ull;
        uint32_t gcs = 0u;
        if (st == BM_OK) {
            const float *stat = (const float *)sc->_sh[ODE_SC_SH_STAT].contents;
            st = summary_err_to_status(stat[3]);
            gss = f64_to_u64_nearest((double)stat[0]);
            grs = f64_to_u64_nearest((double)stat[1]);
            gcs = (uint32_t)f64_to_u64_nearest((double)stat[2]);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_batch = params->batch;
            info->total_steps = gss;
            info->total_rejects = grs;
            info->converged_count = gcs;
            info->max_steps_count =
                params->batch >= gcs ? (params->batch - gcs) : 0u;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_ode_stiff_f32(bm_gpu_ode *ctx, void *y0_ptr, void *sp_ptr,
                               void *y1_ptr, void *steps_ptr, void *rej_ptr,
                               void *stat_ptr,
                               const bm_ode_stiff_params *params,
                               bm_ode_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_ode_stiff_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> y0_buf = (__bridge id<MTLBuffer>)y0_ptr;
        id<MTLBuffer> sp_buf = (__bridge id<MTLBuffer>)sp_ptr;
        id<MTLBuffer> y1_buf = (__bridge id<MTLBuffer>)y1_ptr;
        id<MTLBuffer> steps_buf = (__bridge id<MTLBuffer>)steps_ptr;
        id<MTLBuffer> rej_buf = (__bridge id<MTLBuffer>)rej_ptr;
        id<MTLBuffer> stat_buf = (__bridge id<MTLBuffer>)stat_ptr;

        const size_t B = (size_t)params->batch;
        const size_t D = (size_t)params->dim;
        const int shared_p = (params->flags & BM_ODE_FLAG_SHARED_PARAMS) != 0u;
        size_t y_b = 0u, u_b = 0u, sp_b = 0u;
        if (mul_ov_sz(B * D, sizeof(float), &y_b) ||
            mul_ov_sz(B, sizeof(uint32_t), &u_b) ||
            mul_ov_sz(shared_p ? 4u : B * 4u, sizeof(float), &sp_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(y0_buf, 0u, y_b, 4u) ||
            !check_range(sp_buf, 0u, sp_b, 4u) ||
            !check_range(y1_buf, 0u, y_b, 4u) ||
            (steps_buf != nil && !check_range(steps_buf, 0u, u_b, 4u)) ||
            (rej_buf != nil && !check_range(rej_buf, 0u, u_b, 4u)) ||
            (stat_buf != nil && !check_range(stat_buf, 0u, u_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[4] = {y1_buf, steps_buf, rej_buf, stat_buf};
        size_t o_offs[4] = {0u, 0u, 0u, 0u};
        size_t o_lens[4] = {y_b, steps_buf != nil ? u_b : 0u,
                            rej_buf != nil ? u_b : 0u,
                            stat_buf != nil ? u_b : 0u};
        id<MTLBuffer> ins[1] = {sp_buf};
        size_t i_offs[1] = {0u}, i_lens[1] = {sp_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 4, ins, i_offs, i_lens,
                                  1);
        if (st != BM_OK) return st;
        for (int i = 1; i < 4; i++) {
            if (bufs_overlap(outs[i], 0u, o_lens[i], y0_buf, 0u, y_b)) {
                return BM_ERR_ARG;
            }
        }

        const int any_priv =
            is_private_buf(y0_buf) || is_private_buf(sp_buf) ||
            is_private_buf(y1_buf) ||
            (steps_buf != nil && is_private_buf(steps_buf)) ||
            (rej_buf != nil && is_private_buf(rej_buf)) ||
            (stat_buf != nil && is_private_buf(stat_buf));
        if ((ctx->mode == BM_ODE_CPU || ctx->mode == BM_ODE_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const bm_ode_mode eff = resolve_mode(ctx, any_priv, params->batch);
        if (eff == BM_ODE_CPU) {
            return bm_cpu_ode_stiff_f32(
                (const float *)y0_buf.contents, (const float *)sp_buf.contents,
                (float *)y1_buf.contents,
                steps_buf != nil ? (uint32_t *)steps_buf.contents : NULL,
                rej_buf != nil ? (uint32_t *)rej_buf.contents : NULL,
                stat_buf != nil ? (uint32_t *)stat_buf.contents : NULL, params,
                info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmOdeScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, ODE_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        if (eff == BM_ODE_HETERO) {
            uint64_t align = cacheline_step_u64(D * 4ull);
            if (steps_buf != nil || rej_buf != nil || stat_buf != nil) {
                align = lcm_u64(align, 32ull);
            }
            const uint64_t key =
                shape_key_ode(params->batch, params->dim,
                              (uint32_t)params->system, (uint32_t)params->method);
            const int cal_wait = want_hetero_cal_wait(ctx, ODE_OP_STIFF, key);
            const double frac = hetero_choose_frac(
                ctx, ODE_OP_STIFF, key, (double)params->batch, 0.80);
            if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_ode_stiff_f32(
                    (const float *)y0_buf.contents,
                    (const float *)sp_buf.contents, (float *)y1_buf.contents,
                    steps_buf != nil ? (uint32_t *)steps_buf.contents : NULL,
                    rej_buf != nil ? (uint32_t *)rej_buf.contents : NULL,
                    stat_buf != nil ? (uint32_t *)stat_buf.contents : NULL,
                    params, info);
            }
            const uint32_t g =
                compute_aligned_gpu_count(params->batch, align, frac);
            if (g > 0u && g < params->batch) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_stiff_sc(ctx, cb, sc, y0_buf, 0u, sp_buf, 0u,
                                     y1_buf, 0u, steps_buf, 0u, rej_buf, 0u,
                                     stat_buf, 0u, sc->_sh[ODE_SC_SH_STAT], 0u,
                                     params, 0u, g);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_wait = (cal_wait || info != NULL);
                uint64_t sig = 0ull;
                if (!need_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                uint64_t css = 0ull, crs = 0ull;
                uint32_t ccs = 0u, cms = 0u;
                bm_status cst = bm_cpu_ode_stiff_range(
                    (const float *)y0_buf.contents,
                    (const float *)sp_buf.contents, (float *)y1_buf.contents,
                    steps_buf != nil ? (uint32_t *)steps_buf.contents : NULL,
                    rej_buf != nil ? (uint32_t *)rej_buf.contents : NULL,
                    stat_buf != nil ? (uint32_t *)stat_buf.contents : NULL,
                    params, g, params->batch, &css, &crs, &ccs, &cms);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall = bm_cpu_now_ns() - t_wall0;
                uint64_t gss = 0ull, grs = 0ull;
                uint32_t gcs = 0u;
                if (gst == BM_OK) {
                    const float *stat =
                        (const float *)sc->_sh[ODE_SC_SH_STAT].contents;
                    gst = summary_err_to_status(stat[3]);
                    gss = f64_to_u64_nearest((double)stat[0]);
                    grs = f64_to_u64_nearest((double)stat[1]);
                    gcs = (uint32_t)f64_to_u64_nearest((double)stat[2]);
                }
                bm_status fst = merge_err(gst, cst);
                if (cal_wait && fst == BM_OK && gpu_ns > 0.0) {
                    uint64_t lns = measure_gpu_launch_ns(
                        cb, wall, (uint64_t)gpu_ns, cpu_ns);
                    hetero_record(ctx, ODE_OP_STIFF, key, (double)g,
                                  (double)(params->batch - g),
                                  (uint64_t)gpu_ns, cpu_ns, lns);
                }
                if (fst == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_batch = g;
                    info->cpu_batch = params->batch - g;
                    info->total_steps = gss + css;
                    info->total_rejects = grs + crs;
                    info->converged_count = gcs + ccs;
                    info->max_steps_count = (g >= gcs ? (g - gcs) : 0u) + cms;
                    info->gpu_ns = gpu_ns;
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_stiff_sc(ctx, cb, sc, y0_buf, 0u, sp_buf, 0u, y1_buf, 0u,
                             steps_buf, 0u, rej_buf, 0u, stat_buf, 0u,
                             sc->_sh[ODE_SC_SH_STAT], 0u, params, 0u,
                             params->batch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        uint64_t gss = 0ull, grs = 0ull;
        uint32_t gcs = 0u;
        if (st == BM_OK) {
            const float *stat = (const float *)sc->_sh[ODE_SC_SH_STAT].contents;
            st = summary_err_to_status(stat[3]);
            gss = f64_to_u64_nearest((double)stat[0]);
            grs = f64_to_u64_nearest((double)stat[1]);
            gcs = (uint32_t)f64_to_u64_nearest((double)stat[2]);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_batch = params->batch;
            info->total_steps = gss;
            info->total_rejects = grs;
            info->converged_count = gcs;
            info->max_steps_count =
                params->batch >= gcs ? (params->batch - gcs) : 0u;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_ode_adjoint_f32(bm_gpu_ode *ctx, void *z0_ptr, void *tgt_ptr,
                                 void *w_ptr, void *z1_ptr, void *dz0_ptr,
                                 void *dw_ptr, void *loss_ptr,
                                 const bm_ode_adjoint_params *params,
                                 bm_ode_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_ode_adjoint_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> z0_buf = (__bridge id<MTLBuffer>)z0_ptr;
        id<MTLBuffer> tgt_buf = (__bridge id<MTLBuffer>)tgt_ptr;
        id<MTLBuffer> w_buf = (__bridge id<MTLBuffer>)w_ptr;
        id<MTLBuffer> z1_buf = (__bridge id<MTLBuffer>)z1_ptr;
        id<MTLBuffer> dz0_buf = (__bridge id<MTLBuffer>)dz0_ptr;
        id<MTLBuffer> dw_buf = (__bridge id<MTLBuffer>)dw_ptr;
        id<MTLBuffer> loss_buf = (__bridge id<MTLBuffer>)loss_ptr;

        const size_t B = (size_t)params->batch;
        const size_t D = (size_t)params->dim;
        const size_t np =
            bm_ode_mlp_weight_count(params->dim, params->hidden_dim);
        size_t z_b = 0u, w_b = 0u;
        const size_t l_b = sizeof(float);
        if (np == 0u || mul_ov_sz(B * D, sizeof(float), &z_b) ||
            mul_ov_sz(np, sizeof(float), &w_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(z0_buf, 0u, z_b, 4u) ||
            !check_range(tgt_buf, 0u, z_b, 4u) ||
            !check_range(w_buf, 0u, w_b, 4u) ||
            !check_range(z1_buf, 0u, z_b, 4u) ||
            (dz0_buf != nil && !check_range(dz0_buf, 0u, z_b, 4u)) ||
            !check_range(dw_buf, 0u, w_b, 4u) ||
            (loss_buf != nil && !check_range(loss_buf, 0u, l_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[4] = {z1_buf, dz0_buf, dw_buf, loss_buf};
        size_t o_offs[4] = {0u, 0u, 0u, 0u};
        size_t o_lens[4] = {z_b, dz0_buf != nil ? z_b : 0u, w_b,
                            loss_buf != nil ? l_b : 0u};
        id<MTLBuffer> ins[3] = {z0_buf, tgt_buf, w_buf};
        size_t i_offs[3] = {0u, 0u, 0u};
        size_t i_lens[3] = {z_b, z_b, w_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 4, ins, i_offs, i_lens,
                                  3);
        if (st != BM_OK) return st;

        const int any_priv =
            is_private_buf(z0_buf) || is_private_buf(tgt_buf) ||
            is_private_buf(w_buf) || is_private_buf(z1_buf) ||
            (dz0_buf != nil && is_private_buf(dz0_buf)) ||
            is_private_buf(dw_buf) ||
            (loss_buf != nil && is_private_buf(loss_buf));
        if ((ctx->mode == BM_ODE_CPU || ctx->mode == BM_ODE_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const bm_ode_mode eff = resolve_mode(ctx, any_priv, params->batch);
        if (eff == BM_ODE_CPU) {
            return bm_cpu_ode_adjoint_f32(
                (const float *)z0_buf.contents, (const float *)tgt_buf.contents,
                (const float *)w_buf.contents, (float *)z1_buf.contents,
                dz0_buf != nil ? (float *)dz0_buf.contents : NULL,
                (float *)dw_buf.contents,
                loss_buf != nil ? (float *)loss_buf.contents : NULL, params,
                info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmOdeScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, ODE_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        if (eff == BM_ODE_HETERO) {
            uint64_t align = cacheline_step_u64(D * 4ull);
            const uint64_t key =
                shape_key_ode(params->batch, params->dim, params->hidden_dim,
                              params->n_steps);
            const int cal_wait = want_hetero_cal_wait(ctx, ODE_OP_ADJOINT, key);
            const double frac = hetero_choose_frac(
                ctx, ODE_OP_ADJOINT, key, (double)params->batch, 0.85);
            if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_ode_adjoint_f32(
                    (const float *)z0_buf.contents,
                    (const float *)tgt_buf.contents,
                    (const float *)w_buf.contents, (float *)z1_buf.contents,
                    dz0_buf != nil ? (float *)dz0_buf.contents : NULL,
                    (float *)dw_buf.contents,
                    loss_buf != nil ? (float *)loss_buf.contents : NULL, params,
                    info);
            }
            const uint32_t g =
                compute_aligned_gpu_count(params->batch, align, frac);
            if (g > 0u && g < params->batch) {
                // Pre-allocate host scratch BEFORE creating/encoding CB!
                double *cpu_dw64 = (double *)malloc(np * sizeof(double));
                if (cpu_dw64 == NULL) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    free(cpu_dw64);
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_adjoint_sc(
                    ctx, cb, sc, z0_buf, 0u, tgt_buf, 0u, w_buf, 0u, z1_buf,
                    0u, dz0_buf, 0u, dw_buf, 0u, nil, 0u,
                    sc->_sh[ODE_SC_SH_STAT], 0u, params, 0u, g);
                if (st != BM_OK) {
                    free(cpu_dw64);
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_wait = (cal_wait || info != NULL);
                uint64_t sig = 0ull;
                if (!need_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                double cpu_lsum = 0.0;
                bm_status cst = bm_cpu_ode_adjoint_range(
                    (const float *)z0_buf.contents,
                    (const float *)tgt_buf.contents,
                    (const float *)w_buf.contents, (float *)z1_buf.contents,
                    dz0_buf != nil ? (float *)dz0_buf.contents : NULL,
                    cpu_dw64, &cpu_lsum, params, g, params->batch);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall = bm_cpu_now_ns() - t_wall0;
                double gpu_mean_l = 0.0;
                if (gst == BM_OK) {
                    const float *stat =
                        (const float *)sc->_sh[ODE_SC_SH_STAT].contents;
                    gst = summary_err_to_status(stat[3]);
                    gpu_mean_l = (double)stat[0];
                }
                bm_status fst = merge_err(gst, cst);
                if (fst == BM_OK) {
                    float *dw_out = (float *)dw_buf.contents;
                    for (size_t k = 0u; k < np; k++) {
                        dw_out[k] = (float)((double)dw_out[k] + cpu_dw64[k]);
                    }
                    double tot_l = gpu_mean_l + cpu_lsum;
                    if (loss_buf != nil) {
                        *((float *)loss_buf.contents) = (float)tot_l;
                    }
                    if (cal_wait && gpu_ns > 0.0) {
                        uint64_t lns = measure_gpu_launch_ns(
                            cb, wall, (uint64_t)gpu_ns, cpu_ns);
                        hetero_record(ctx, ODE_OP_ADJOINT, key, (double)g,
                                      (double)(params->batch - g),
                                      (uint64_t)gpu_ns, cpu_ns, lns);
                    }
                    if (info != NULL) {
                        memset(info, 0, sizeof *info);
                        info->gpu_batch = g;
                        info->cpu_batch = params->batch - g;
                        info->mean_loss = tot_l;
                        info->gpu_ns = gpu_ns;
                    }
                }
                free(cpu_dw64);
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_adjoint_sc(ctx, cb, sc, z0_buf, 0u, tgt_buf, 0u, w_buf, 0u,
                               z1_buf, 0u, dz0_buf, 0u, dw_buf, 0u, loss_buf,
                               0u, sc->_sh[ODE_SC_SH_STAT], 0u, params, 0u,
                               params->batch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        double mean_l = 0.0;
        if (st == BM_OK) {
            const float *stat = (const float *)sc->_sh[ODE_SC_SH_STAT].contents;
            st = summary_err_to_status(stat[3]);
            mean_l = (double)stat[0];
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_batch = params->batch;
            info->mean_loss = mean_l;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_ode_sde_f32(bm_gpu_ode *ctx, void *x0_ptr, void *sp_ptr,
                             void *x_out_ptr, void *mean_ptr, void *cov_ptr,
                             const bm_ode_sde_params *params,
                             bm_ode_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_ode_sde_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> x0_buf = (__bridge id<MTLBuffer>)x0_ptr;
        id<MTLBuffer> sp_buf = (__bridge id<MTLBuffer>)sp_ptr;
        id<MTLBuffer> x_out_buf = (__bridge id<MTLBuffer>)x_out_ptr;
        id<MTLBuffer> mean_buf = (__bridge id<MTLBuffer>)mean_ptr;
        id<MTLBuffer> cov_buf = (__bridge id<MTLBuffer>)cov_ptr;

        const size_t N = (size_t)params->n_paths;
        const size_t D = (size_t)params->dim;
        size_t x_b = 0u;
        const size_t m_b = D * sizeof(float);
        const size_t c_b = D * D * sizeof(float);
        const size_t sp_b = 4u * sizeof(float);
        if (x_out_buf != nil && mul_ov_sz(N * D, sizeof(float), &x_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(x0_buf, 0u, m_b, 4u) ||
            !check_range(sp_buf, 0u, sp_b, 4u) ||
            (x_out_buf != nil && !check_range(x_out_buf, 0u, x_b, 4u)) ||
            !check_range(mean_buf, 0u, m_b, 4u) ||
            (cov_buf != nil && !check_range(cov_buf, 0u, c_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[3] = {x_out_buf, mean_buf, cov_buf};
        size_t o_offs[3] = {0u, 0u, 0u};
        size_t o_lens[3] = {x_out_buf != nil ? x_b : 0u, m_b,
                            cov_buf != nil ? c_b : 0u};
        id<MTLBuffer> ins[2] = {x0_buf, sp_buf};
        size_t i_offs[2] = {0u, 0u};
        size_t i_lens[2] = {m_b, sp_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 3, ins, i_offs, i_lens,
                                  2);
        if (st != BM_OK) return st;

        const int any_priv =
            is_private_buf(x0_buf) || is_private_buf(sp_buf) ||
            (x_out_buf != nil && is_private_buf(x_out_buf)) ||
            is_private_buf(mean_buf) ||
            (cov_buf != nil && is_private_buf(cov_buf));
        if ((ctx->mode == BM_ODE_CPU || ctx->mode == BM_ODE_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const bm_ode_mode eff = resolve_mode(ctx, any_priv, params->n_paths);
        if (eff == BM_ODE_CPU) {
            return bm_cpu_ode_sde_f32(
                (const float *)x0_buf.contents, (const float *)sp_buf.contents,
                x_out_buf != nil ? (float *)x_out_buf.contents : NULL,
                (float *)mean_buf.contents,
                cov_buf != nil ? (float *)cov_buf.contents : NULL, params,
                info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmOdeScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, ODE_SC_SH_STAT, 64u) ||
            !ensure_sh(sc, ctx->dev, ODE_SC_SH_HDX,
                       BM_ODE_SDE_MAX_DIM * 2u * sizeof(float)) ||
            !ensure_sh(sc, ctx->dev, ODE_SC_SH_HDX2,
                       BM_ODE_SDE_MAX_DIM * BM_ODE_SDE_MAX_DIM * 2u *
                           sizeof(float))) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        if (eff == BM_ODE_HETERO) {
            const int anti = (params->flags & BM_ODE_FLAG_ANTITHETIC) != 0u;
            uint64_t align = anti ? 2ull : 1ull;
            if (x_out_buf != nil) {
                align = lcm_u64(align, cacheline_step_u64(D * 4ull));
            }
            const uint64_t key =
                shape_key_ode(params->n_paths, params->dim, params->n_steps,
                              (uint32_t)params->system * 8u +
                                  (uint32_t)params->scheme * 2u +
                                  (uint32_t)anti);
            const int cal_wait = want_hetero_cal_wait(ctx, ODE_OP_SDE, key);
            const double frac = hetero_choose_frac(
                ctx, ODE_OP_SDE, key, (double)params->n_paths, 0.72);
            if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_ode_sde_f32(
                    (const float *)x0_buf.contents,
                    (const float *)sp_buf.contents,
                    x_out_buf != nil ? (float *)x_out_buf.contents : NULL,
                    (float *)mean_buf.contents,
                    cov_buf != nil ? (float *)cov_buf.contents : NULL, params,
                    info);
            }
            const uint32_t g =
                compute_aligned_gpu_count(params->n_paths, align, frac);
            if (g > 0u && g < params->n_paths) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_sde_sc(ctx, cb, sc, x0_buf, 0u, sp_buf, 0u,
                                   x_out_buf, 0u, nil, 0u, nil, 0u,
                                   sc->_sh[ODE_SC_SH_STAT], 0u,
                                   sc->_sh[ODE_SC_SH_HDX],
                                   sc->_sh[ODE_SC_SH_HDX2], params, 0u, g, 0u);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_wait = (cal_wait || info != NULL);
                uint64_t sig = 0ull;
                if (!need_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                double cpu_dx[BM_ODE_SDE_MAX_DIM];
                double cpu_dxdx[BM_ODE_SDE_MAX_DIM * BM_ODE_SDE_MAX_DIM];
                bm_status cst = bm_cpu_ode_sde_range(
                    (const float *)x0_buf.contents,
                    (const float *)sp_buf.contents,
                    x_out_buf != nil ? (float *)x_out_buf.contents : NULL,
                    cpu_dx, cpu_dxdx, params, g, params->n_paths);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall = bm_cpu_now_ns() - t_wall0;
                if (gst == BM_OK) {
                    const float *stat =
                        (const float *)sc->_sh[ODE_SC_SH_STAT].contents;
                    gst = summary_err_to_status(stat[3]);
                }
                bm_status fst = merge_err(gst, cst);
                if (fst == BM_OK) {
                    const float *x0 = (const float *)x0_buf.contents;
                    const float *hdx =
                        (const float *)sc->_sh[ODE_SC_SH_HDX].contents;
                    const float *hdxdx =
                        (const float *)sc->_sh[ODE_SC_SH_HDX2].contents;
                    float *mean_out = (float *)mean_buf.contents;
                    const double inv_n = 1.0 / (double)params->n_paths;
                    double mdx[BM_ODE_SDE_MAX_DIM];
                    for (uint32_t d = 0u; d < params->dim; d++) {
                        double tot = (double)hdx[2u * d] +
                                     (double)hdx[2u * d + 1u] + cpu_dx[d];
                        mdx[d] = tot * inv_n;
                        mean_out[d] = (float)((double)x0[d] + mdx[d]);
                    }
                    if (cov_buf != nil) {
                        float *cov_out = (float *)cov_buf.contents;
                        for (uint32_t a = 0u; a < params->dim; a++) {
                            for (uint32_t b = 0u; b < params->dim; b++) {
                                uint32_t k = a * params->dim + b;
                                double tot = (double)hdxdx[2u * k] +
                                             (double)hdxdx[2u * k + 1u] +
                                             cpu_dxdx[k];
                                double cv = tot * inv_n - mdx[a] * mdx[b];
                                if (a == b && cv < 0.0) cv = 0.0;
                                cov_out[k] = (float)cv;
                            }
                        }
                    }
                    if (cal_wait && gpu_ns > 0.0) {
                        uint64_t lns = measure_gpu_launch_ns(
                            cb, wall, (uint64_t)gpu_ns, cpu_ns);
                        hetero_record(ctx, ODE_OP_SDE, key, (double)g,
                                      (double)(params->n_paths - g),
                                      (uint64_t)gpu_ns, cpu_ns, lns);
                    }
                    if (info != NULL) {
                        memset(info, 0, sizeof *info);
                        info->gpu_batch = g;
                        info->cpu_batch = params->n_paths - g;
                        info->gpu_ns = gpu_ns;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_sde_sc(ctx, cb, sc, x0_buf, 0u, sp_buf, 0u, x_out_buf, 0u,
                           mean_buf, 0u, cov_buf, 0u, sc->_sh[ODE_SC_SH_STAT],
                           0u, nil, nil, params, 0u, params->n_paths, 1u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const float *stat = (const float *)sc->_sh[ODE_SC_SH_STAT].contents;
            st = summary_err_to_status(stat[3]);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_batch = params->n_paths;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}
